"""Canonical numbers: every spoken number becomes one Arabic-digit string, on both sides.

Works on a khammoon token list (monomorphemes), so number words are matched as whole tokens and
never inside another word. A lone number word that is not part of a longer run is converted too
("หก ล้ม" -> "6 ล้ม" on both sides), which is harmless for a symmetric comparison and keeps the
rule deterministic.

Rule for a maximal run of number-word tokens:
  - if the run contains a unit word (สิบ ร้อย พัน หมื่น แสน ล้าน) and parses as a Thai cardinal
    (ยี่สิบเอ็ด -> 21, สองร้อยห้าสิบ -> 250, ร้อยเอ็ด -> 101, ล้านห้าแสน -> 1500000) it becomes
    that number
  - otherwise the digits are concatenated (ศูนย์แปดหนึ่ง -> 081; สองสาม -> 23), unit words in a
    non-parsing run contribute nothing
Arabic digit tokens are kept as they are (Thai digits were already mapped by thainorm).
"""
from __future__ import annotations

DIGITS = {"ศูนย์": 0, "หนึ่ง": 1, "นึง": 1, "เอ็ด": 1, "สอง": 2, "สาม": 3, "สี่": 4, "ห้า": 5,
          "หก": 6, "เจ็ด": 7, "แปด": 8, "เก้า": 9}
UNITS = {"สิบ": 10, "ร้อย": 100, "พัน": 1000, "หมื่น": 10_000, "แสน": 100_000}
MILLION = "ล้าน"
SPECIAL = {"ยี่": 2}
NUMBER_WORDS = set(DIGITS) | set(UNITS) | set(SPECIAL) | {MILLION}


def is_number_word(tok: str) -> bool:
    return tok in NUMBER_WORDS


def parse_cardinal(run: list[str]) -> int | None:
    """Thai cardinal reading of a run of number words; None if it is not a well-formed cardinal."""
    total, current, digit = 0, 0, None          # digit = pending multiplier for the next unit
    prev = None
    for t in run:
        if t == MILLION:
            group = current + (digit or 0)
            total += (group if group else 1) * 1_000_000
            current, digit = 0, None
        elif t in UNITS:
            current += (digit if digit is not None else 1) * UNITS[t]
            digit = None
        elif t in SPECIAL:                       # ยี่ only as the twenty- prefix
            if digit is not None:
                return None
            digit = SPECIAL[t]
        else:                                    # a digit word
            if t == "เอ็ด" and prev not in UNITS and prev != MILLION:
                return None                      # เอ็ด only follows a unit (สิบเอ็ด, ร้อยเอ็ด)
            if t == "ยี่":
                return None
            if digit is not None:
                return None                      # two digit words in a row is not a cardinal
            digit = DIGITS[t]
        prev = t
    if prev in SPECIAL:                          # dangling ยี่
        return None
    return total + current + (digit or 0)


def digits_concat(run: list[str]) -> str:
    return "".join(str(DIGITS[t]) if t in DIGITS else str(SPECIAL[t]) if t in SPECIAL else "" for t in run)


def canonical_number(run: list[str]) -> str:
    if any(t in UNITS or t == MILLION for t in run):
        v = parse_cardinal(run)
        if v is not None:
            return str(v)
    out = digits_concat(run)
    return out if out else "".join(run)


def canonicalize_tokens(tokens: list[str]) -> list[str]:
    """Replace every maximal run of number-word tokens (whitespace inside a run is allowed) by one
    digit-string token."""
    out, i, n = [], 0, len(tokens)
    while i < n:
        if is_number_word(tokens[i]):
            run, j = [tokens[i]], i + 1
            while j < n:
                if is_number_word(tokens[j]):
                    run.append(tokens[j]); j += 1
                elif tokens[j].isspace() and j + 1 < n and is_number_word(tokens[j + 1]):
                    j += 1
                else:
                    break
            out.append(canonical_number(run))
            i = j
        else:
            out.append(tokens[i]); i += 1
    return out
