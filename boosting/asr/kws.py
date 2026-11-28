"""Keyword spotting + τ-splice on cached CTC posteriors.

Ported from the model card's kws_spot.py / word_boost.py (same algorithm, same τ
semantics) so it runs on cache/<bench>/ctc_lp/*.npy without the model, except for
the tokenizer (a sentencepiece model extracted once from the .nemo).

  score(kw) = max over end frames of (Viterbi path through the keyword's
  tokenization lattice − per-frame filler) / n_chars.   Accept if ≥ τ.
"""
from __future__ import annotations
import os, tarfile, tempfile
import numba
import numpy as np

NEG = -1e9


class Tokenizer:
    """Sentencepiece model + piece→ids map, loaded from the CTC .nemo tarball."""

    def __init__(self, nemo_path: str | None = None, model_file: str | None = None):
        """model_file: a sentencepiece .model to use directly (tests); otherwise the one inside the
        engine's .nemo, extracted once to <cache_root>/tokenizer.model."""
        import sentencepiece as spm
        if model_file is None:
            from asr.engines import nemo_path as _nemo_path, cache_root
            nemo_path = nemo_path or _nemo_path()
            os.makedirs(cache_root(), exist_ok=True)
            model_file = os.path.join(cache_root(), "tokenizer.model")
            if not os.path.exists(model_file):
                with tarfile.open(nemo_path) as tf:
                    mem = [m for m in tf.getmembers() if m.name.endswith(".model")][0]
                    tmp = f"{model_file}.{os.getpid()}"                 # atomic: parallel shards may race here
                    open(tmp, "wb").write(tf.extractfile(mem).read()); os.replace(tmp, model_file)
        self.sp = spm.SentencePieceProcessor(model_file=model_file)
        self.piece_ids: dict[str, tuple] = {}      # casefolded surface -> all ids (any case, ▁ or bare)
        for i in range(self.sp.get_piece_size()):
            p = self.sp.id_to_piece(i).lstrip("▁").casefold()
            if p:
                self.piece_ids[p] = self.piece_ids.get(p, ()) + (i,)
        self.blank = self.sp.get_piece_size()
        self.charset = {c for p in self.piece_ids for c in p}

    def normalize_kw(self, kw: str) -> str:
        """SPM normalization (NFKC), casefold, then DROP characters the vocab cannot
        emit (@, digits, punctuation): they become free transitions in the lattice
        and the listed spelling is still what gets spliced."""
        k = "".join(self.sp.encode(kw, out_type=str)).replace("▁", "").casefold()
        return "".join(c for c in k if c in self.charset)

    def greedy_frames(self, lp: np.ndarray) -> list[tuple[int, str]]:
        ids = lp.argmax(axis=1)
        emit, prev = [], -1
        for t, i in enumerate(ids):
            if i != prev and i != self.blank:
                pc = self.sp.id_to_piece(int(i))
                if not (pc.startswith("<") and pc.endswith(">")):
                    emit.append((t, pc))
            prev = i
        return emit

    @staticmethod
    def detok(pieces: list[str]) -> str:
        return "".join(pieces).replace("▁", " ").strip()


def build_lattice(keyword: str, piece_ids: dict[str, tuple]):
    K = len(keyword)
    edges = [[] for _ in range(K)]
    for u in range(K):
        for v in range(u + 1, K + 1):
            pids = piece_ids.get(keyword[u:v])
            if pids is not None:
                edges[u].append((v, pids))
    reach = [False] * (K + 1); reach[0] = True
    for u in range(K):
        if reach[u]:
            for v, _ in edges[u]:
                reach[v] = True
    return edges, reach[K]


def spot(logp: np.ndarray, edges, K: int, blank: int, max_gap: int | None = 6, skip_pen: float | None = None,
         sub_pen: float | None = None, edit_budget: int | None = None):
    """Token-passing Viterbi; returns (best normalized score, t_start, t_end, worst-piece margin).
    skip_pen: if set, a keyword char may be skipped (no frame consumed) at this penalty —
    an epsilon edge, applied after the consuming edges each frame. The DP itself is _spot_nb (numba)."""
    T = logp.shape[0]
    filler = logp.max(axis=1)
    # precompute per-edge per-frame emission: max over pids − filler
    edge_list = [(u, v, pids) for u in range(K) for v, pids in edges[u]]
    em = np.empty((len(edge_list), T), dtype=np.float32)
    for k, (u, v, pids) in enumerate(edge_list):
        em[k] = logp[:, list(pids)].max(axis=1) - filler
    eu = np.array([u for u, _, _ in edge_list], dtype=np.int64); ev = np.array([v for _, v, _ in edge_list], dtype=np.int64)
    blank_col = (logp[:, blank] - filler).astype(np.float32)
    sc, t0, t1, mn = _spot_nb(em, eu, ev, blank_col, K, -1 if max_gap is None else max_gap,
                              np.nan if skip_pen is None else skip_pen, np.nan if sub_pen is None else sub_pen,
                              10 ** 6 if edit_budget is None else edit_budget)
    return (sc, t0, t1, mn)


@numba.njit(cache=True)
def _spot_nb(em, eu, ev, blank_col, K, max_gap, skip_pen, sub_pen, B):
    E, T = em.shape
    cur = np.full(K + 1, NEG); cur[0] = 0.0
    start = np.full(K + 1, -1, dtype=np.int64)
    last = np.full(K + 1, -1, dtype=np.int64)     # edge index of the last consumed edge, -1 = none
    gap = np.zeros(K + 1, dtype=np.int64)
    mn = np.zeros(K + 1)                          # worst single-edge margin along the path
    ed = np.zeros(K + 1, dtype=np.int64)          # edits (skips + substitutions) used on the path
    b_sc, b_t0, b_t1, b_mn = NEG, -1, -1, 0.0
    for t in range(T):
        if max_gap >= 0:
            for u in range(1, K + 1):
                if gap[u] > max_gap:
                    cur[u] = NEG
        nxt = cur.copy(); nstart = start.copy(); nlast = last.copy(); nmn = mn.copy(); ned = ed.copy()
        nxt[1:] = NEG                      # staying in a state pays max(blank, repeat); a free stay would let a
                                           # keyword hop over up to max_gap frames of other tokens for nothing
        ngap = gap + 1; ngap[0] = 0
        if nxt[0] < 0.0:
            nxt[0] = 0.0; nstart[0] = t; nlast[0] = -1; nmn[0] = 0.0; ned[0] = 0
        for k in range(E):
            u = eu[k]; v = ev[k]
            if cur[u] <= NEG / 2 and u != 0:
                continue
            base = cur[u] if u > 0 else max(cur[0], 0.0)
            s0 = start[u] if u > 0 else (start[0] if cur[0] > 0 else t)
            sc = base + em[k, t]
            if sc > nxt[v]:
                nxt[v] = sc; nstart[v] = s0; nlast[v] = k; ngap[v] = 0
                nmn[v] = min(mn[u] if u > 0 else 0.0, em[k, t])
                ned[v] = ed[u] if u > 0 else 0
        if not np.isnan(sub_pen):          # substitution: consume this frame as char u+1 at a flat penalty
            for u in range(1, K):
                if cur[u] > NEG / 2 and ed[u] < B:
                    sc = cur[u] + sub_pen
                    if sc > nxt[u + 1]:
                        nxt[u + 1] = sc; nstart[u + 1] = start[u]; nlast[u + 1] = -1; ngap[u + 1] = 0
                        nmn[u + 1] = min(mn[u], sub_pen); ned[u + 1] = ed[u] + 1
        for u in range(1, K + 1):
            if cur[u] > NEG / 2:
                rep = em[last[u], t] if last[u] >= 0 else NEG
                sc = cur[u] + max(blank_col[t], rep)
                if sc > nxt[u]:
                    nxt[u] = sc; nstart[u] = start[u]; nlast[u] = last[u]; ned[u] = ed[u]
                    nmn[u] = min(mn[u], sc - cur[u])                     # a hop over another token is a bad piece
        if not np.isnan(skip_pen):         # epsilon skips, left to right within the frame
            for u in range(1, K):          # never skip the first char (needs a real start)
                if nxt[u] > NEG / 2 and ned[u] < B and nxt[u] + skip_pen > nxt[u + 1]:
                    nxt[u + 1] = nxt[u] + skip_pen; nstart[u + 1] = nstart[u]; nlast[u + 1] = nlast[u]
                    ngap[u + 1] = ngap[u]; nmn[u + 1] = min(nmn[u], skip_pen); ned[u + 1] = ned[u] + 1
        cur = nxt; start = nstart; last = nlast; gap = ngap; mn = nmn; ed = ned
        if cur[K] > NEG / 2:
            norm = cur[K] / max(1, K)
            if norm > b_sc:
                b_sc, b_t0, b_t1, b_mn = norm, start[K], t, mn[K]
            cur[K] = NEG
    return b_sc, b_t0, b_t1, b_mn


def compile_kw(tok, surface: str):
    """Keyword -> (K, eu, ev, pidmat) or None; cached on the tokenizer (lists repeat across utterances).
    pidmat [E, P]: each edge's piece ids, padded by repeating the first."""
    cache = tok.__dict__.setdefault("_kw_cache", {})
    if surface in cache:
        return cache[surface]
    k = tok.normalize_kw(surface.replace(" ", ""))
    res = None
    if k:
        edges, ok = build_lattice(k, tok.piece_ids)
        if ok:
            el = [(u, v, pids) for u in range(len(k)) for v, pids in edges[u]]
            P = max(len(p) for _, _, p in el)
            res = (len(k), np.array([u for u, _, _ in el], dtype=np.int64), np.array([v for _, v, _ in el], dtype=np.int64),
                   np.array([list(p) + [p[0]] * (P - len(p)) for _, _, p in el], dtype=np.int64))
    cache[surface] = res
    return res


def _spot_one(tok, lp, surface, max_gap, skip_pen, sub_pen=None, budget_div=None, lpn=None):
    """lpn: optional (lp − per-frame max, blank column) computed once per utterance."""
    c = compile_kw(tok, surface)
    if c is None:
        return None
    K, eu, ev, pidmat = c
    if lpn is None:
        lpn = norm_lp(tok, lp)
    L, blank_col = lpn
    em = np.ascontiguousarray(L[:, pidmat].max(axis=2).T)         # [E, T]
    B = max(1, K // budget_div) if budget_div else 10 ** 6
    sc, t0, t1, mn = _spot_nb(em, eu, ev, blank_col, K, -1 if max_gap is None else max_gap,
                              np.nan if skip_pen is None else skip_pen, np.nan if sub_pen is None else sub_pen, B)
    return {"score": float(sc), "t0": int(t0), "t1": int(t1), "min": float(mn)}


def norm_lp(tok, lp):
    lp = lp.astype(np.float32)
    L = lp - lp.max(axis=1, keepdims=True)
    return L, np.ascontiguousarray(L[:, tok.blank])


def spot_keywords(tok: Tokenizer, lp: np.ndarray, keywords: list[str], max_gap: int = 6,
                  skip_pen_latin: float | None = None, use_aliases=False,
                  skip_pen_thai: float | None = None, sub_pen_latin: float | None = None,
                  budget_div: int | None = None, alias_fn=None) -> list[dict]:
    """Score every keyword on one utterance's posteriors. lp may be fp16.
    skip_pen_latin: enable char-skip edges (at this penalty) for Latin-bearing keywords only.
    use_aliases: also score Thai-script transliteration aliases of Latin-bearing keywords
    (asr/translit.py) and keep the best-scoring surface; the listed form is still what is spliced."""
    import re
    lpn = norm_lp(tok, lp)
    out = []
    for kw in keywords:
        is_lat = bool(re.search(r"[A-Za-z]", kw))
        sp_ = skip_pen_latin if is_lat else skip_pen_thai
        best = _spot_one(tok, lp, kw, max_gap, sp_, sub_pen_latin if is_lat else None, budget_div if is_lat else None, lpn)
        via = None
        if (use_aliases or alias_fn) and is_lat:
            if alias_fn is None:
                from asr.translit import aliases as alias_fn
            for al in alias_fn(kw):
                r = _spot_one(tok, lp, al, max_gap, skip_pen_thai, None, budget_div, lpn)
                if r and (best is None or r["score"] > best["score"]):
                    best, via = r, al
        if best is None:
            out.append({"keyword": kw, "score": None, "t0": -1, "t1": -1, "min": None}); continue
        out.append({"keyword": kw, **best, "via": via})
    return out


def splice(tok: Tokenizer, lp: np.ndarray, spots: list[dict], tau: float | dict, greedy_emit=None,
           min_gap: float | None = None, short_pen: float = 0.0, short_len: int = 6) -> dict:
    """Accept spots with score ≥ τ (τ may be {'thai': x, 'latin': y}); resolve
    overlaps by score; splice accepted keywords into the greedy emissions by frame span."""
    import re
    lat = re.compile(r"[A-Za-z]")
    emit = greedy_emit if greedy_emit is not None else tok.greedy_frames(lp)
    cands = []
    for s in spots:
        if s["score"] is None:
            continue
        th = tau if isinstance(tau, (int, float)) else (tau["latin"] if lat.search(s["keyword"]) else tau["thai"])
        K = len(tok.normalize_kw(s["keyword"].replace(" ", "")))
        if short_pen and K < short_len:          # short keywords carry little evidence: be stricter
            th = th + short_pen * (short_len - K)
        if min_gap is not None and s.get("min") is not None and s["min"] < min_gap:
            continue
        if s["score"] >= th:
            # priority = evidence above threshold × length: a long entity that clears τ
            # beats a short substring of itself (พรเพ็ญ vs รัตนาภรณ์ จันทร์เพ็ญ)
            pri = (s["score"] - th) * max(1, K)
            cands.append((pri, s["score"], s["t0"], s["t1"], s["keyword"]))
    taken = []
    for _, sc, s_, e_, kw in sorted(cands, reverse=True):
        if all(e_ < ts or s_ > te for _, ts, te, _ in taken):
            taken.append((sc, s_, e_, kw))
    pieces, k = [], 0
    for sc, s_, e_, kw in sorted(taken, key=lambda x: x[1]):
        while k < len(emit) and emit[k][0] < s_:
            pieces.append(emit[k][1]); k += 1
        pieces.append("▁" + kw)
        while k < len(emit) and emit[k][0] <= e_:
            k += 1
    pieces += [p for _, p in emit[k:]]
    return {"text": tok.detok(pieces), "boosted": [{"keyword": kw, "score": round(sc, 3), "t0": t0, "t1": t1}
                                                    for sc, t0, t1, kw in taken]}
