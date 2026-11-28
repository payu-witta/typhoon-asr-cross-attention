"""Dual-engine fusion from cache. Nothing here runs an encoder.

rescore(lp, text)      CTC log-likelihood of `text` under the CTC posteriors (torch ctc_loss),
                       normalized per character. Lets us compare the RT hypothesis and the CTC
                       greedy hypothesis under one acoustic model.
select(...)            pick RT unless CTC beats it by `margin` nats/char (RT has the stronger
                       decoder; CTC only wins when RT clearly disagrees with the acoustics).
transplant(...)        carry τ-splice keyword spans from the CTC greedy string into another
                       hypothesis (RT or fused) by character alignment, so biasing and the
                       better base text compose.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F


def rescore(tok, lp: np.ndarray, text: str) -> float:
    ids = tok.sp.encode(text.strip())
    if not ids:
        return float("-inf")
    L = torch.as_tensor(lp.astype(np.float32))[:, None, :]          # [T,1,V+1]
    tgt = torch.tensor(ids)[None]
    nll = F.ctc_loss(L, tgt, torch.tensor([L.shape[0]]), torch.tensor([len(ids)]),
                     blank=tok.blank, reduction="sum", zero_infinity=True)
    n = max(1, len(text.replace(" ", "")))
    return -float(nll) / n


def select(tok, lp, ctc_text: str, tdt_text: str, margin: float = 0.3) -> tuple[str, dict]:
    sc, sr = rescore(tok, lp, ctc_text), rescore(tok, lp, tdt_text)
    pick = "ctc" if sc - sr > margin else "rt"
    return (ctc_text if pick == "ctc" else tdt_text), {"ll_ctc": sc, "ll_tdt": sr, "pick": pick}


def _align(a: str, b: str) -> list[int | None]:
    """For each char index in a, the aligned index in b (None if deleted). Levenshtein backtrace."""
    n, m = len(a), len(b)
    D = np.zeros((n + 1, m + 1), dtype=np.int32)
    D[:, 0] = np.arange(n + 1); D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        ai = a[i - 1]
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (ai != b[j - 1]))
    i, j, out = n, m, [None] * n
    while i > 0 and j > 0:
        if D[i, j] == D[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            out[i - 1] = j - 1; i -= 1; j -= 1
        elif D[i, j] == D[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return out


_FOLLOW = set("ะัาำิีึืฺุู็่้๊๋์ํๅ")      # Thai marks / vowels that attach to the preceding consonant
_LEAD = set("เแโใไ")                      # Thai vowels written before their consonant


def _is_lat(c: str) -> bool:
    return c.isascii() and c.isalpha()


def _snap(target: str, s: int, e: int, kw: str, level: int, variants=None) -> tuple[int, int]:
    """Keep the replaced span [s,e) from leaving pieces of the old word behind.
    level 1: never cut a Latin word; never strand Thai marks/vowels at either edge.
    level 2: also move an edge by up to 3 characters when the replaced text then sounds closer
    to the keyword (asr.xsim sound key over both scripts; variants = an asr.xsim.Variants)."""
    n = len(target)
    if level >= 1 and e > s:
        while s > 0 and _is_lat(target[s - 1]) and _is_lat(target[s]):
            s -= 1
        while e < n and _is_lat(target[e - 1]) and _is_lat(target[e]):
            e += 1
        while e < n and target[e] in _FOLLOW:
            e += 1
        while s > 0 and target[s] in _FOLLOW:
            s -= 1
        if s > 0 and target[s - 1] in _LEAD:
            s -= 1
    if level >= 2 and e > s:
        from asr import xsim
        V = variants or xsim.Variants()
        key = lambda a, b: xsim.sound_similarity(V, kw, target[a:b])
        best, bs = key(s, e), (s, e)
        for s2 in range(s, max(-1, s - 4), -1):
            for e2 in range(e, min(n, e + 3) + 1):
                if (s2, e2) != (s, e) and " " not in target[s2:s] + target[e:e2] and key(s2, e2) > best + 1e-9:
                    best, bs = key(s2, e2), (s2, e2)
        s, e = bs
    return s, e


def transplant(tok, emit: list[tuple[int, str]], boosted: list[dict], target: str, snap: int = 0, variants=None) -> str:
    """emit: CTC greedy (frame, piece) list; boosted: [{keyword,t0,t1}] accepted spans;
    target: the hypothesis to edit. Each span → char span in CTC greedy string → aligned
    char span in target → replaced by the keyword; a span the base text dropped entirely is
    inserted after the nearest aligned character. snap: edge clean-up level (_snap). v4 snaps
    the final output only (level 2); verifier features use snap 0, as in training."""
    if not boosted:
        return target
    chars, frames = [], []
    for t, pc in emit:
        for ch in pc.replace("▁", " "):
            chars.append(ch); frames.append(t)
    src = "".join(chars)
    if not src.strip():
        return target
    al = _align(src, target)
    edits = []
    for b in sorted(boosted, key=lambda x: x["t0"]):
        idx = [i for i, f in enumerate(frames) if b["t0"] <= f <= b["t1"]]
        if not idx:
            continue
        tj = [al[i] for i in idx if al[i] is not None]
        if tj:
            s, e = min(tj), max(tj) + 1
            if snap:
                s, e = _snap(target, s, e, b["keyword"], snap, variants)
        else:
            # base text dropped the whole word: insert after the nearest aligned char to the left
            left = [al[i] for i in range(idx[0]) if al[i] is not None]
            s = e = (left[-1] + 1) if left else 0
        edits.append((s, e, b["keyword"]))
    out, pos = [], 0
    for s, e, kw in sorted(edits):
        if s < pos:
            continue
        out.append(target[pos:s]); out.append(kw); pos = e
    out.append(target[pos:])
    return "".join(out)


# ---------------------------------------------------------------- loop guard + region fusion
import re as _re

_LOOP = _re.compile(r"(.{1,12}?)(?:\s*\1){3,}")   # a 1–12 char unit repeated ≥4 times in a row


def has_loop(text: str) -> bool:
    """RNN-T decoders sometimes lock into a repetition loop; CTC greedy cannot."""
    t = text.replace(" ", "")
    return bool(_LOOP.search(t))


def loop_guard(ctc_text: str, tdt_text: str) -> tuple[str, bool]:
    """Fall back to CTC text when RT shows a loop that CTC does not."""
    if has_loop(tdt_text) and not has_loop(ctc_text):
        return ctc_text, True
    return tdt_text, False


def _regions(a: str, b: str):
    """Disagreement regions between a and b as (a_start, a_end, b_start, b_end) via difflib."""
    import difflib
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return [(i1, i2, j1, j2) for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal"]


_LAT = _re.compile(r"[A-Za-z]")


def region_fusion(tok, lp, ctc_text: str, tdt_text: str, margin: float = 0.1, max_regions: int = 12,
                  protect_latin: bool = True) -> tuple[str, int]:
    """Start from RT text; for each disagreement region try swapping in CTC's version and keep
    it if the CTC log-likelihood of the whole sentence improves by > margin nats/char.
    protect_latin: never swap a region where either side contains Latin script — the CTC
    posteriors are a poor judge of script choice (they prefer CTC's own transliterations),
    and RT's Latin spellings are the better ones on contextasr-bench."""
    regs = _regions(tdt_text, ctc_text)
    if not regs or len(regs) > max_regions:
        return tdt_text, 0
    cur = tdt_text; swapped = 0; base_ll = rescore(tok, lp, cur)
    # process right-to-left so earlier indices stay valid
    for (i1, i2, j1, j2) in reversed(regs):
        if protect_latin and (_LAT.search(cur[i1:i2]) or _LAT.search(ctc_text[j1:j2])):
            continue
        cand = cur[:i1] + ctc_text[j1:j2] + cur[i2:]
        ll = rescore(tok, lp, cand)
        if ll - base_ll > margin:
            cur, base_ll, swapped = cand, ll, swapped + 1
    return cur, swapped
