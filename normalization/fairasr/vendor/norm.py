# Vendored from wayu-ai/thai-contextasr-bench scorer (Apache-2.0), unchanged.
"""Thai text canonicalization, applied to BOTH sides before any comparison.

Built with the
same invariant: canonicalize encoding artifacts only — NEVER erase pronunciation-level
differences (tone marks, vowel length are REAL errors and must survive normalization).

Why this exists: visually identical Thai strings often differ in bytes —
ำ typed as ํ+า, tone mark typed before the vowel instead of after, เเ vs แ,
zero-width characters pasted from the web, Thai vs Arabic digits.
"""

from __future__ import annotations

import re
import unicodedata

# Combining marks, ordered canonically within a consonant cluster:
# above/below vowel -> nikhahit/yamakkan -> tone mark -> phinthu/thanthakhat.
_VOWELS = set("ัิีึืุู็")
_NASAL = set("ํ๎")
_TONES = set("่้๊๋")
_SILENCERS = set("ฺ์")
_COMBINING = _VOWELS | _NASAL | _TONES | _SILENCERS
_PRIORITY = {
    **{c: 0 for c in _VOWELS},
    **{c: 1 for c in _NASAL},
    **{c: 2 for c in _TONES},
    **{c: 3 for c in _SILENCERS},
}

_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍﻿­"), None)
_THAI_DIGITS = {ord("๐") + i: str(i) for i in range(10)}
_WS = re.compile(r"\s+")
_THAI_LETTER = re.compile(r"[ก-ฮะ-๎]")


def _reorder_marks(text: str) -> str:
    """Stable-sort each run of combining marks into canonical order.

    Unicode NFC does not fix tone-before-vowel typing (Thai above-vowels have
    combining class 0), so we do it explicitly.
    """
    out: list[str] = []
    run: list[str] = []
    for ch in text:
        if ch in _COMBINING:
            run.append(ch)
        else:
            if run:
                run.sort(key=_PRIORITY.__getitem__)
                out.extend(run)
                run = []
            out.append(ch)
    if run:
        run.sort(key=_PRIORITY.__getitem__)
        out.extend(run)
    return "".join(out)


_LEAD_VOWELS = set("เแโใไ")
_DEP_VOWELS = set("ะัาำิีึืุูๅ็")
_TONES_KARAN = set("่้๊๋์ํ")
_CONS = set("กขฃคฅฆงจฉชซฌญฎฏฐฑฒณดตถทธนบปผฝพฟภมยรลวศษสหฬอฮ")
_CLUSTER_SECOND = set("รลว")


_CLUSTER_FIRST = set("กขคจตทปพผส")


def _last_syllable_start(out: list[str], j: int) -> int:
    """Start index of the final Thai word ending at out[j-1] (word-bounded ๆ
    expansion: Thai reduplication targets the preceding word — เด็กๆ→เด็กเด็ก,
    never the whole spaceless phrase). Handles เ-ือ/-อ vowels (เรื่อย, ร้อน),
    true initial clusters only (จริง but not ยลับ), and the common สำ- second
    syllable (สำคัญ). Longer multi-syllable reduplication is approximated by its
    final syllable (documented limitation)."""
    i = j
    while i > 0 and out[i - 1] in _TONES_KARAN:
        i -= 1
    if i > 0 and out[i - 1] in _CONS:
        i -= 1
    # vowel/tone body incl. อ acting as a vowel (ร้อน, เรื่อย, เพื่อน)
    while i > 0 and (out[i - 1] in _DEP_VOWELS or out[i - 1] in _TONES_KARAN
                     or out[i - 1] == "อ"):
        i -= 1
    if i > 0 and out[i - 1] in _CONS:
        i -= 1
        if (i > 0 and out[i] in _CLUSTER_SECOND and out[i - 1] in _CLUSTER_FIRST):
            i -= 1
    if i > 0 and out[i - 1] in _LEAD_VOWELS:
        i -= 1
    # common closed second syllable: consonant + ำ prefix (สำคัญ → สำ|คัญ)
    if i > 1 and out[i - 1] == "ำ" and out[i - 2] in _CONS:
        i -= 2
    return i if i < j else j


def _expand_yamok(text: str) -> str:
    """Expand ๆ by repeating the preceding WORD (last syllable), so 'ต่างๆ' and
    'ต่างต่าง' compare equal. The previous whole-run expansion doubled entire
    spaceless phrases (found 2026-07-26 via TTS spot-check) — word-bounded now."""
    out: list[str] = []
    for ch in text:
        if ch == "ๆ":
            j = len(out)
            while j > 0 and out[j - 1] == " ":
                j -= 1
            i = _last_syllable_start(out, j)
            out.extend(out[i:j])
        else:
            out.append(ch)
    return "".join(out)


def normalize(text: str) -> str:
    """Canonicalize for comparison: NFC, zero-width strip, ำ/แ composition,
    Thai→Arabic digits, canonical mark order, ๆ expansion, casefold (ASCII),
    whitespace collapse."""
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_ZERO_WIDTH)
    text = text.replace("ํา", "ำ").replace("เเ", "แ")
    text = text.translate(_THAI_DIGITS)
    text = _reorder_marks(text)
    text = _expand_yamok(text)
    text = text.casefold()
    return _WS.sub(" ", text).strip()


def despace(text: str) -> str:
    """Space-free view: Thai has no word spaces, and ASRs insert/omit spaces
    unpredictably around mixed script — never let whitespace decide a verdict."""
    return _WS.sub("", text)
