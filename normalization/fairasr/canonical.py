"""The canonical form: one deterministic string per text, the same function for reference and
hypothesis, after which CER is measured once.

    normalize (vendored thai-contextasr-bench rules: NFC, zero-width strip, ํา->ำ, เเ->แ, Thai digits ->
              Arabic, canonical mark order, ๆ expansion, ASCII casefold, whitespace collapse)
    -> khammoon monomorpheme segmentation
    -> numbers:   runs of number words -> one digit string            (fairasr.numbers)
    -> loanwords: Thai transliterations -> Latin headword by lookup    (fairasr.loanwords)
    -> scoring tokens: Thai per codepoint, Latin/digit runs per word; punctuation and whitespace
       are boundaries and dropped (vendored tok.py)

Stages can be switched off to measure what each convention costs: canonical(text, stage="norm")
stops after normalisation, "numbers" after numbers, "loanwords" (default) is the full form.
"""
from __future__ import annotations
import functools

from .vendor.norm import normalize
from .vendor.tok import tokenize
from . import numbers as N
from .loanwords import LoanwordTable

STAGES = ("frozen", "norm", "numbers", "loanwords")


@functools.lru_cache(maxsize=1)
def _segmenter():
    from khammoon import Segmenter
    return Segmenter()


@functools.lru_cache(maxsize=1)
def _table():
    return LoanwordTable()


def segment(text: str) -> list[str]:
    return _segmenter()(text) if text else []


def canonical_tokens(text: str, stage: str = "loanwords", table: LoanwordTable | None = None) -> list[str]:
    """Scoring tokens of the canonical form of `text` at the given stage."""
    if stage == "frozen":
        return list("".join(text.split()))
    t = normalize(text)
    if stage == "norm":
        return tokenize(t)
    toks = segment(t)
    toks = N.canonicalize_tokens(toks)
    if stage != "loanwords":
        return tokenize(" ".join(toks))   # token boundaries become spaces, which tok.py drops; Latin words stay whole
    toks = (table or _table()).apply(toks)   # Latin words and listed Thai variants -> primary Thai form
    return tokenize(" ".join(toks))


def canonical_text(text: str, stage: str = "loanwords", table: LoanwordTable | None = None) -> str:
    """Human-readable canonical string (what the scorer compares, joined)."""
    return "".join(canonical_tokens(text, stage, table))
