"""v4 verifier evidence: how close the base-text span a keyword would replace is to the keyword.

Many correct keywords are rejected by the v3 verifier because the base text already says the
word in another spelling or script (นุ้ย / Nui, LVMH / แอลวีเอ็มเอช, คาซาน่า / คาซานาห์): the
whole-sentence log-likelihood of the listed form is then poor even though the audio matches.
These features compare the replaced span with the keyword over spelling variants in both scripts
(Latin words -> Thai aliases from the transliterator), as written and as a rough sound key.
"""
from __future__ import annotations
import re
from rapidfuzz.distance import Levenshtein

_LAT = re.compile(r"[A-Za-z]")
_PH = str.maketrans({"ร": "ล", "ฬ": "ล", "ศ": "ส", "ษ": "ส", "ซ": "ส", "ฎ": "ด", "ฏ": "ต", "ฑ": "ท", "ฒ": "ท", "ธ": "ท",
                     "ฐ": "ถ", "ณ": "น", "ภ": "พ", "ฆ": "ค", "ฅ": "ค", "ฌ": "ช", "ญ": "ย", "ฦ": "ล", "ฤ": "ล"})
_SILENT = re.compile(r"[ก-ฮ][ิุ]?์")             # karan-silenced letter(s)
_MARKS = re.compile(r"[่้๊๋็ํ]")
N_EXTRA = 8


def norm(t: str) -> str:
    return re.sub(r"[\s\-\.\'’]", "", t.lower())


def phon(s: str) -> str:
    """Rough sound key of a Thai string: drop silent letters and tone marks; merge same-sound consonants."""
    return _MARKS.sub("", _SILENT.sub("", s)).translate(_PH)


def span_of(base: str, edited: str) -> str:
    """The part of base that the splice replaced."""
    ops = [o for o in Levenshtein.opcodes(base, edited) if o.tag != "equal"]
    if not ops:
        return ""
    return base[min(o.src_start for o in ops):max(o.src_end for o in ops)]


class Variants:
    """Spelling variants of a string: itself + Thai aliases of its Latin words (alias_fn, the
    pipeline's nn+rule transliteration), normalized; memoized."""
    def __init__(self, alias_fn=None):
        if alias_fn is None:
            from asr.translit_nn import Transliterator
            from asr.translit import aliases as rule_aliases
            T = Transliterator()
            alias_fn = lambda e: list(dict.fromkeys(T.aliases(e) + rule_aliases(e)[:2]))
        self.alias_fn, self.memo = alias_fn, {}

    def __call__(self, s: str) -> list[str]:
        if s not in self.memo:
            v = [s]
            if _LAT.search(s):
                try:
                    v += self.alias_fn(s)
                except Exception:
                    pass
            self.memo[s] = list(dict.fromkeys(norm(x) for x in v if x.strip()))
        return self.memo[s]


def sound_similarity(V: Variants, kw: str, seg: str) -> float:
    """Best similarity between the sound keys of kw's and seg's variants (0 when seg is blank)."""
    if not seg.strip():
        return 0.0
    a, b = {phon(x) for x in V(kw)}, {phon(x) for x in V(seg)}
    return max((1 - Levenshtein.normalized_distance(x, y) for x in a for y in b if x or y), default=0.0)


def measure(V: Variants, kw: str, base: str, edited: str, ctc_text: str) -> dict:
    """Raw evidence for one candidate (kw spliced into base gives edited)."""
    sp = span_of(base, edited)
    kv = V(kw)
    d = {"span": sp, "span_lat": bool(_LAT.search(sp)), "span_len": len(norm(sp)),
         "in_ctc": any(v in norm(ctc_text) for v in kv), "in_base": any(v in norm(base) for v in kv)}
    if sp.strip():
        sv = V(sp)
        d["sim"] = max(1 - Levenshtein.normalized_distance(x, y) for x in kv for y in sv)
        d["sim_direct"] = 1 - Levenshtein.normalized_distance(norm(kw), norm(sp))
        d["sim_phon"] = sound_similarity(V, kw, sp)
    else:
        d["sim"] = d["sim_direct"] = d["sim_phon"] = 0.0
    return d


def vector(d: dict, lat: bool, K: int) -> list[float]:
    """The N_EXTRA features appended to asr.verify.features for the v4 verifier."""
    sim, direct = d.get("sim", 0.0), d.get("sim_direct", 0.0)
    return [sim, direct, sim - direct, float(d.get("span_lat", False) != lat), min(d.get("span_len", 0), 40) / max(1, K),
            float(d.get("in_base", False)), float(d.get("in_ctc", False)), d.get("sim_phon", 0.0)]
