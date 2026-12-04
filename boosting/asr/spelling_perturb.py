from __future__ import annotations
import re
import numpy as np
from asr import xsim

_LAT_RE = re.compile(r"[A-Za-z]")
_TONE_MARKS = ["่", "้", "๊", "๋"]
_ALL_MARKS = set("่้๊๋็ํ")
_THAI_CONS = list("กขคฆงจฉชซฌญฎฏฐฑฒณดตถทธนบปผฝพฟภมยรลวศษสหฬอฮ")

_HOMOPHONE_GROUPS = [
    ["ร", "ล", "ฬ"],
    ["ศ", "ษ", "ซ", "ส"],
    ["ฎ", "ด"],
    ["ฏ", "ต"],
    ["ฑ", "ฒ", "ธ", "ท"],
    ["ฐ", "ถ"],
    ["ณ", "น"],
    ["ภ", "พ"],
    ["ฆ", "ค", "ฅ"],
    ["ฌ", "ช"],
    ["ญ", "ย"]
]

_HOMOPHONE_MAP = {}
for _grp in _HOMOPHONE_GROUPS:
    for _ch in _grp:
        _HOMOPHONE_MAP[_ch] = [c for c in _grp if c != _ch]

_VOWEL_SWAPS = {
    "า": ["ั"],
    "ั": ["า"],
    "ี": ["ิ"],
    "ิ": ["ี"],
    "ู": ["ุ"],
    "ุ": ["ู"]
}


def encode_kw_ids(kw: str, sp, alias_fn=None, max_len: int = 24, sample_bpe: bool = False, alpha: float = 0.25) -> list[int]:
    s = kw.strip()
    if sample_bpe:
        ids = sp.encode(s, out_type=int, enable_sampling=True, alpha=alpha, nbest_size=-1)
    else:
        ids = sp.encode(s, out_type=int)
    if alias_fn is not None and _LAT_RE.search(s):
        als = alias_fn(s)
        if als:
            al = als[0]
            if sample_bpe:
                al_ids = sp.encode(al, out_type=int, enable_sampling=True, alpha=alpha, nbest_size=-1)
            else:
                al_ids = sp.encode(al, out_type=int)
            ids = ids + [2] + al_ids
    return ids[:max_len]


def perturb_surface_positive(kw: str, rng: np.random.Generator, alias_fn=None) -> str:
    if _LAT_RE.search(kw) and alias_fn is not None and rng.random() < 0.35:
        als = alias_fn(kw)
        if als:
            kw = str(als[int(rng.integers(0, min(2, len(als))))])
    chars = list(kw)
    out = []
    i = 0
    while i < len(chars):
        c = chars[i]
        if c in _HOMOPHONE_MAP and rng.random() < 0.25:
            alts = _HOMOPHONE_MAP[c]
            out.append(alts[int(rng.integers(0, len(alts)))])
            i += 1
            continue
        if c in _ALL_MARKS and rng.random() < 0.35:
            if c in _TONE_MARKS and rng.random() < 0.4:
                out.append(_TONE_MARKS[int(rng.integers(0, len(_TONE_MARKS)))])
            i += 1
            continue
        if c in _VOWEL_SWAPS and rng.random() < 0.15:
            alts = _VOWEL_SWAPS[c]
            out.append(alts[int(rng.integers(0, len(alts)))])
            i += 1
            continue
        out.append(c)
        i += 1
    res = "".join(out).strip()
    return res if res else kw


def perturb_positive_ids(kw: str, sp, rng: np.random.Generator, alias_fn=None, max_len: int = 24) -> list[int]:
    surf = perturb_surface_positive(kw, rng, alias_fn=alias_fn)
    use_samp = bool(rng.random() < 0.6)
    return encode_kw_ids(surf, sp, alias_fn=alias_fn, max_len=max_len, sample_bpe=use_samp, alpha=0.25)


def perturb_confusable_negative(kw: str, rng: np.random.Generator) -> str:
    base_phon = xsim.phon(xsim.norm(kw))
    chars = list(kw)
    thai_pos = [i for i, c in enumerate(chars) if "ก" <= c <= "ฮ"]
    lat_pos = [i for i, c in enumerate(chars) if c.isascii() and c.isalpha()]
    cand_pos = thai_pos if thai_pos else lat_pos
    if not cand_pos:
        return kw
    n_edits = min(len(cand_pos), max(2, len(cand_pos) // 3))
    chosen = rng.choice(cand_pos, size=n_edits, replace=False)
    for idx in chosen:
        c = chars[idx]
        if "ก" <= c <= "ฮ":
            homos = set(_HOMOPHONE_MAP.get(c, [])) | {c}
            pool = [x for x in _THAI_CONS if x not in homos]
            chars[idx] = pool[int(rng.integers(0, len(pool)))]
        else:
            pool = [x for x in "bcdfghjklmnpqrstvwxz" if x != c.lower()]
            chars[idx] = pool[int(rng.integers(0, len(pool)))]
    out = "".join(chars)
    if xsim.phon(xsim.norm(out)) == base_phon:
        idx = cand_pos[0]
        if "ก" <= chars[idx] <= "ฮ":
            chars[idx] = "ม" if chars[idx] != "ม" else "ก"
        else:
            chars[idx] = "z" if chars[idx].lower() != "z" else "b"
        out = "".join(chars)
    return out
