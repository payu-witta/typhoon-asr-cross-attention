"""Canonical loanwords and names: both scripts collapse to ONE Thai spelling per headword.

Canonical direction is Thai script: a Latin word with a known Thai transliteration becomes the
headword's *primary* Thai form, and every listed Thai variant spelling of that headword becomes the
same primary form. `Facebook`, `เฟซบุ๊ก` and `เฟสบุ๊ค` all read `เฟซบุ๊ก`. Scoring stays
character-level on both sides, so a misspelt transliteration costs one character, not a word, and a
transliteration the table does not know is still compared character by character.

All replacement is token-bounded on khammoon tokens (a Latin token run of <= 3 words, or a Thai token
run of <= 3 tokens that equals a listed variant as a whole), never inside a longer token, so native
Thai words are untouched (รางวัล is never partly rewritten because วัล is some alias).

Table: data/loanwords.tsv, rows thai_form<TAB>headword<TAB>source[<TAB>freq]. The primary form of a
headword is the form from the most trusted source (dict > entity > attested > translit), the most
frequent in the benchmark corpora on a tie (freq column, scripts/add_freq.py), shortest after that.
"""
from __future__ import annotations
import csv, os, re

_LAT = re.compile(r"[A-Za-z]")
DEFAULT_TABLE = os.path.join(os.path.dirname(__file__), "data", "loanwords.tsv")
PRIORITY = {"dict": 0, "entity": 1, "attested": 2, "translit": 3}
MAX_SPAN = 3


def despace(s: str) -> str:
    return re.sub(r"\s+", "", s)


class LoanwordTable:
    def __init__(self, path: str | None = DEFAULT_TABLE):
        forms: dict[str, list[tuple]] = {}
        self.headword: dict[str, str] = {}
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for row in csv.reader(f, delimiter="\t"):
                    if not row or row[0].startswith("#") or len(row) < 2:
                        continue
                    th, hw = despace(row[0]).casefold(), row[1].casefold().strip()
                    src = row[2] if len(row) > 2 else "translit"
                    freq = int(row[3]) if len(row) > 3 and row[3].isdigit() else 0
                    self.headword[th] = hw
                    forms.setdefault(hw, []).append((PRIORITY.get(src, 9), -freq, len(th), th))
        self.primary: dict[str, str] = {hw: min(v)[3] for hw, v in forms.items()}
        self.variant: dict[str, str] = {th: self.primary[hw] for th, hw in self.headword.items() if th != self.primary[hw]}

    def __len__(self):
        return len(self.headword)

    def apply(self, tokens: list[str]) -> list[str]:
        """Latin word runs -> primary Thai form; Thai token runs equal to a listed variant -> primary form."""
        out, i, n = [], 0, len(tokens)
        while i < n:
            t = tokens[i]
            if t.isspace():
                out.append(t); i += 1; continue
            latin = bool(_LAT.search(t))
            best, j, parts = None, i, []
            while j < n and len(parts) < MAX_SPAN:
                if tokens[j].isspace():
                    j += 1; continue
                if bool(_LAT.search(tokens[j])) != latin:
                    break
                parts.append(tokens[j].casefold()); j += 1
                key = " ".join(parts) if latin else "".join(parts)
                hit = self.primary.get(key) if latin else self.variant.get(key)
                if hit:
                    best = (j, hit)
            if best:
                out.append(best[1]); i = best[0]
            else:
                out.append(t.casefold() if latin else t); i += 1
        return out
