"""The two scoring modes of the report.

raw   : whitespace removed on both sides, nothing else; character error rate per utterance (per code point), macro-averaged.
norm. : both sides mapped to the fairasr canonical form (NFC, sara am, punctuation; spoken numbers versus digits unified
        only when exactly one side uses digits; loanword spellings unified by table; colloquial particle aliases such as
        มั้ย -> ไหม), then CER per utterance capped at 100 %, macro-averaged.

    from normalization.canonical import Scorer
    s = Scorer()
    s.cer_raw(ref, hyp)      # per-utterance, uncapped
    s.cer_norm(ref, hyp)     # per-utterance, capped at 1.0
"""
from __future__ import annotations
import functools, os, re
import editdistance
import fairasr.canonical as _fc
from fairasr.canonical import tokenize as _tok
from fairasr.loanwords import LoanwordTable
from fairasr.vendor.norm import normalize as _norm

_fc.segment = functools.lru_cache(maxsize=None)(_fc.segment)   # one segmentation pass per distinct text
HERE = os.path.dirname(os.path.abspath(__file__))
DIG = re.compile(r"[0-9๐-๙]")


def load_aliases(path: str = f"{HERE}/aliases_spelling.tsv") -> dict[str, str]:
    al = {}
    for l in open(path, encoding="utf-8"):
        if l.startswith("#") or not l.strip():
            continue
        variant, canon = l.rstrip("\n").split("\t")[:2]
        al[variant.casefold()] = canon
    return al


def apply_aliases(toks: list[str], al: dict[str, str]) -> list[str]:
    """Replace listed variants (one token or a two-token span) by their canonical spelling."""
    out, i = [], 0
    while i < len(toks):
        two = (toks[i] + toks[i + 1]).casefold() if i + 1 < len(toks) else None
        if two in al:
            out.append(al[two]); i += 2; continue
        one = toks[i].casefold()
        out.append(al.get(one, toks[i])); i += 1
    return out


class Scorer:
    def __init__(self):
        self.table = LoanwordTable()
        self.aliases = load_aliases()

    @staticmethod
    def raw_tokens(text: str) -> list[str]:
        """Whitespace removed, nothing else: one token per character (the frozen protocol of the Typhoon ASR reports)."""
        return list("".join(text.split()))

    def norm_tokens(self, text: str, numbers: bool) -> list[str]:
        toks = _fc.segment(_norm(text))
        if numbers:
            toks = _fc.N.canonicalize_tokens(toks)
        toks = self.table.apply(apply_aliases(toks, self.aliases))
        return _tok(" ".join(toks))

    def cer_raw(self, ref: str, hyp: str) -> float | None:
        rt, ht = self.raw_tokens(ref), self.raw_tokens(hyp or "")
        return editdistance.eval(ht, rt) / len(rt) if rt else None

    def cer_norm(self, ref: str, hyp: str) -> float | None:
        numbers = bool(DIG.search(ref)) != bool(DIG.search(hyp or ""))   # unify numbers only on a convention mismatch
        rt, ht = self.norm_tokens(ref, numbers), self.norm_tokens(hyp or "", numbers)
        return min(1.0, editdistance.eval(ht, rt) / len(rt)) if rt else None

    def macro(self, pairs) -> dict:
        """pairs: iterable of (ref, hyp). Returns macro CER in % for both modes and the utterance count."""
        raw, norm = [], []
        for ref, hyp in pairs:
            a, b = self.cer_raw(ref, hyp), self.cer_norm(ref, hyp)
            if a is not None:
                raw.append(a); norm.append(b)
        return {"n": len(raw), "raw": 100 * sum(raw) / len(raw), "norm": 100 * sum(norm) / len(norm)}
