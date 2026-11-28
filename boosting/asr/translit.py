"""Crude, dependency-free Latin -> Thai alias generation for keyword spotting.

The aliases only need to land *near* how the CTC model would spell a Thai-pronounced
Latin entity: the lattice spotter tolerates a skipped char, and the LISTED form is what
gets spliced, so alias spelling never reaches the output.

  aliases("SCB FIRST")   -> ["เอสซีบีเฟิร์ส", ...]
  aliases("Warorot")     -> ["วาโรรอท", ...]
"""
from __future__ import annotations
import re

LETTER = {"a": "เอ", "b": "บี", "c": "ซี", "d": "ดี", "e": "อี", "f": "เอฟ", "g": "จี", "h": "เอช",
          "i": "ไอ", "j": "เจ", "k": "เค", "l": "แอล", "m": "เอ็ม", "n": "เอ็น", "o": "โอ", "p": "พี",
          "q": "คิว", "r": "อาร์", "s": "เอส", "t": "ที", "u": "ยู", "v": "วี", "w": "ดับเบิลยู",
          "x": "เอ็กซ์", "y": "วาย", "z": "แซด"}
DIGIT = {"0": "ศูนย์", "1": "หนึ่ง", "2": "สอง", "3": "สาม", "4": "สี่", "5": "ห้า", "6": "หก",
         "7": "เจ็ด", "8": "แปด", "9": "เก้า"}
# onset consonants (longest first)
ONSET = [("sch", "ช"), ("sh", "ช"), ("ch", "ช"), ("th", "ท"), ("ph", "ฟ"), ("wh", "ว"), ("kn", "น"), ("kh", "ค"),
         ("wr", "ร"), ("qu", "คว"), ("ck", "ค"), ("gh", "ก"),
         ("b", "บ"), ("c", "ค"), ("d", "ด"), ("f", "ฟ"), ("g", "ก"), ("h", "ฮ"), ("j", "จ"), ("k", "ค"),
         ("l", "ล"), ("m", "ม"), ("n", "น"), ("p", "พ"), ("q", "ค"), ("r", "ร"), ("s", "ส"), ("t", "ท"),
         ("v", "ว"), ("w", "ว"), ("x", "ซ"), ("y", "ย"), ("z", "ซ")]
# coda consonants
CODA = [("ck", "ก"), ("ng", "ง"), ("nk", "งค์"), ("sh", "ช"), ("ch", "ช"), ("th", "ธ"), ("x", "กซ์"),
        ("b", "บ"), ("c", "ก"), ("d", "ด"), ("f", "ฟ"), ("g", "ก"), ("k", "ก"), ("l", "ล"), ("m", "ม"),
        ("n", "น"), ("p", "ป"), ("r", "ร์"), ("s", "ส"), ("t", "ต"), ("v", "ฟ"), ("z", "ส")]
# vowels: (pattern, (with-coda form, open form)); C = consonant placeholder
VOWEL = [("ar", ("าร์", "าร์")), ("or", ("อร์", "อร์")), ("er", ("เอร์", "เอร์")), ("ir", ("เอร์", "เอร์")), ("ur", ("เอร์", "เอร์")),
         ("ee", ("ี", "ี")), ("ea", ("ี", "ี")), ("oo", ("ู", "ู")), ("ou", ("า", "าว")), ("ow", ("า", "าว")),
         ("ai", ("เ", "เ")), ("ay", ("เ", "เ")), ("ei", ("เ", "เ")), ("ey", ("เ", "เ")),
         ("oa", ("โ", "โ")), ("oe", ("โ", "โ")), ("au", ("อ", "อ")), ("aw", ("อ", "อ")), ("oi", ("อย", "อย")), ("oy", ("อย", "อย")),
         ("ie", ("ี", "ี")), ("ue", ("ู", "ู")), ("ui", ("ู", "ู")), ("eu", ("ิว", "ิว")),
         ("a", ("ั", "า")), ("e", ("เ็", "เ")), ("i", ("ิ", "ิ")), ("o", ("อ", "โ")), ("u", ("ั", "ู")), ("y", ("ี", "ี"))]
_LEAD = {"เ", "แ", "โ", "ไ", "ใ"}


def _match(s, i, table):
    for pat, val in table:
        if s.startswith(pat, i):
            return pat, val
    return None, None


def _syllables(word: str) -> list[tuple[str, str, str]]:
    """Greedy (onset, vowel, coda) split of a lowercase Latin word."""
    out, i, n = [], 0, len(word)
    while i < n:
        on, ov = _match(word, i, ONSET)
        if on:
            i += len(on)
        vp, vv = _match(word, i, VOWEL)
        if vp:
            i += len(vp)
        cp, cv = None, None
        if i < n:
            # coda only if followed by consonant/end (a following vowel starts the next onset)
            cp, cv = _match(word, i, CODA)
            if cp and i + len(cp) < n and _match(word, i + len(cp), VOWEL)[0] and not _match(word, i + len(cp), ONSET)[0]:
                cp, cv = None, None  # let it be the next onset
            if cp and i + len(cp) < n and _match(word, i + len(cp), VOWEL)[0]:
                cp, cv = None, None
            if cp:
                i += len(cp)
        if not on and not vp and not cp:
            i += 1; continue
        out.append((ov or "", vv, cv or ""))
    return out


def _render(syl) -> str:
    on, vv, coda = syl
    on = on or "อ"
    if vv is None:
        return on + coda
    form = vv[0] if coda else vv[1]
    if form and form[0] in _LEAD:
        s = form[0] + on + form[1:]
    else:
        s = on + form
    return s + coda


def word_to_thai(w: str) -> list[str]:
    w = w.lower()
    if len(w) > 2 and w.endswith("e") and w[-2] not in "aeiou":   # silent final e: line -> lin
        w = w[:-1]
    if w.isdigit():
        return ["".join(DIGIT[c] for c in w)]
    if not re.fullmatch(r"[a-z]+", w):
        return ["".join(LETTER.get(c, DIGIT.get(c, "")) for c in w)]
    out = []
    if len(w) <= 4 and not re.search(r"[aeiou]", w[1:]):      # consonant cluster acronym: SCB, KKP, ATM
        out.append("".join(LETTER[c] for c in w))
    try:
        out.append("".join(_render(s) for s in _syllables(w)))
    except Exception:
        pass
    if len(w) <= 3 and w.isalpha() and w.isupper() is False:
        pass
    return [o for o in dict.fromkeys(out) if o]


def aliases(entry: str, max_alias: int = 4) -> list[str]:
    """Thai-script aliases of a mixed-script list entry (Thai parts kept verbatim)."""
    if not re.search(r"[A-Za-z0-9]", entry):
        return []
    parts = re.findall(r"[A-Za-z]+|[0-9]+|[^A-Za-z0-9\s]+|\s+", entry)
    variants = [""]
    for p in parts:
        if re.fullmatch(r"[A-Za-z]+", p):
            opts = word_to_thai(p)
            if p.isupper() and (len(p) <= 3 or not re.search(r"[AEIOU]", p[1:])):   # spelled-out acronym first
                opts = ["".join(LETTER[c] for c in p.lower())] + [o for o in opts if o != "".join(LETTER[c] for c in p.lower())]
        elif re.fullmatch(r"[0-9]+", p):
            opts = ["".join(DIGIT[c] for c in p)]
        elif p.isspace():
            opts = [""]
        else:
            opts = [""]                                            # punctuation dropped
        variants = [v + o for v in variants for o in opts][:max_alias]
    return [v for v in dict.fromkeys(variants) if v and v != entry.replace(" ", "")]


if __name__ == "__main__":
    import sys
    for e in sys.argv[1:] or ["SCB FIRST", "Warorot", "Grab", "CardX TOYOTA PLATINUM", "Money Thunder", "Khlong Toei", "Wealth4U", "Bangkok Bank", "Line"]:
        print(e, "->", aliases(e))
