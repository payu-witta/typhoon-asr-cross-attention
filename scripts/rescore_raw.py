"""Recompute only the raw (uncapped and capped) CER of every file in results/scores/hyps_scores.json; fast, no segmentation.
    python scripts/rescore_raw.py
"""
import gzip, json, os, sys
import editdistance
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from normalization.score import contextasr_refs, opn

out_path = f"{ROOT}/results/scores/hyps_scores.json"
rows = json.load(open(out_path))
refs = contextasr_refs(None)
raw_tok = lambda t: "".join(t.split())
for r in rows:
    raw, rawc = [], []
    for l in opn(f"{ROOT}/{r['file']}"):
        x = json.loads(l)
        if "utt_id" in x:
            if x["utt_id"] not in refs:
                continue
            ref, hyp = refs[x["utt_id"]], x.get("text") or ""
        else:
            ref, hyp = x["ref"], x.get("hyp") or ""
        rt, ht = raw_tok(ref), raw_tok(hyp)
        if rt:
            c = editdistance.eval(ht, rt) / len(rt); raw.append(c); rawc.append(min(1.0, c))
    r["raw"], r["raw_capped"] = 100 * sum(raw) / len(raw), 100 * sum(rawc) / len(rawc)
json.dump(rows, open(out_path, "w"), indent=1)
print("raw rescored for", len(rows), "files")
