# Vendored from wayu-ai/thai-contextasr-bench scorer (Apache-2.0), unchanged.
"""Scoring tokenizer: Thai → one token per character, Latin/digit runs → one token
per word. This is the GigaSpeechBench hotword_wer.py convention (char tokens for
Unicode-Lo scripts, word tokens for Latin) adapted to Thai — WITHOUT their THA
normalizer, which strips all non-Thai characters and would delete the Latin-script
entities under test.

Input is expected to be `common.norm.normalize`d already (casefolded, digits
unified); punctuation and whitespace become token boundaries and are dropped.
Thai combining marks count as characters (codepoint-level CER, the common Thai
convention) — the normalizer has already put them in canonical order.
"""

from __future__ import annotations

import re

_THAI = re.compile(r"[฀-๿]")
_WORDCHAR = re.compile(r"[a-z0-9]")  # normalize() casefolds; digits unified to Arabic


def tokenize(text: str) -> list[str]:
    """Normalized text → scoring tokens (Thai chars + Latin/digit words)."""
    tokens: list[str] = []
    word: list[str] = []
    for ch in text:
        if _THAI.match(ch):
            if word:
                tokens.append("".join(word))
                word = []
            tokens.append(ch)
        elif _WORDCHAR.match(ch):
            word.append(ch)
        else:  # space, punctuation, other scripts' symbols: boundary, dropped
            if word:
                tokens.append("".join(word))
                word = []
    if word:
        tokens.append("".join(word))
    return tokens


def token_str(tokens: list[str]) -> str:
    """Joined form for substring checks. Latin word tokens are joined bare —
    matching on this string must go through the same function on both sides."""
    return "".join(tokens)
