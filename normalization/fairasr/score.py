"""Score hypothesis files under the canonical form.

  fairasr-score hyps.jsonl [more.jsonl ...] [--stages frozen norm numbers loanwords] [--out table.json]

Input: one JSON object per line with "ref" and "hyp" (and optionally "audio_id"/"utt_id").
Output per file and stage: macro CER (mean of per-utterance CER, the Typhoon reports' convention),
macro_cap (per-utterance CER capped at 100 %, so one repetition loop cannot dominate a mean),
micro CER (total edits / total reference tokens), n, and the number of utterances over 100 %.
"""
from __future__ import annotations
import argparse, json, os, sys

import editdistance

from .canonical import canonical_tokens, STAGES
from .loanwords import LoanwordTable


def score_pairs(pairs, stage: str, table: LoanwordTable | None = None) -> dict:
    cers, D, R, per = [], 0, 0, []
    for uid, ref, hyp in pairs:
        rt = canonical_tokens(ref, stage, table)
        ht = canonical_tokens(hyp, stage, table)
        if not rt:
            continue
        d = editdistance.eval(ht, rt)
        cers.append(d / len(rt)); D += d; R += len(rt)
        per.append({"id": uid, "cer": d / len(rt), "edits": d, "len": len(rt)})
    n = len(cers)
    return {"macro": 100 * sum(cers) / n, "macro_cap": 100 * sum(min(c, 1.0) for c in cers) / n,
            "micro": 100 * D / R, "n": n, "n_over_100": sum(c > 1.0 for c in cers), "per_utt": per}


def read_pairs(path: str):
    out = []
    with open(path, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                r = json.loads(l)
                out.append((r.get("audio_id") or r.get("utt_id") or "", r["ref"], r.get("hyp") or r.get("text") or ""))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hyps", nargs="+")
    ap.add_argument("--stages", nargs="+", default=list(STAGES), choices=STAGES)
    ap.add_argument("--table", default=None, help="loanword table (default: the bundled data/loanwords.tsv)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--per-utt", action="store_true", help="keep per-utterance CERs in --out")
    a = ap.parse_args(argv)
    table = LoanwordTable(a.table) if a.table else None
    rows = []
    hdr = f"{'file':44} " + " ".join(f"{s:>10}" for s in a.stages) + f" | {'cap':>7} {'micro':>7} {'>100%':>5}"
    print(hdr, flush=True)
    for p in a.hyps:
        pairs = read_pairs(p)
        res = {s: score_pairs(pairs, s, table) for s in a.stages}
        last = res[a.stages[-1]]
        print(f"{os.path.basename(p)[:44]:44} " + " ".join(f"{res[s]['macro']:10.2f}" for s in a.stages)
              + f" | {last['macro_cap']:7.2f} {last['micro']:7.2f} {last['n_over_100']:5d}", flush=True)
        if not a.per_utt:
            for s in res:
                res[s].pop("per_utt", None)
        rows.append({"file": p, **res})
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
