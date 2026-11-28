"""Re-score every hypothesis file under results/hyps in both modes and write results/scores/hyps_scores.json.
Plain benchmarks and the five LOTUSDIS microphones go through normalization.score (raw, raw capped, norm.);
contextasr files are scored with the benchmark's own scorer (eval/score_contextasr.py) and with the norm. mode
against the benchmark text. Runs the files in parallel processes.

    python scripts/score_all.py [--workers 8]
"""
from __future__ import annotations
import argparse, glob, gzip, json, os, sys
from concurrent.futures import ProcessPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def score_file(args):
    path, refs = args
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    from normalization.canonical import Scorer
    S = Scorer()
    raw, rawc, norm = [], [], []
    for l in (gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")):
        r = json.loads(l)
        if refs is None:
            ref, hyp = r["ref"], r.get("hyp") or ""
        else:
            if r["utt_id"] not in refs:
                continue
            ref, hyp = refs[r["utt_id"]], r.get("text") or ""
        a, b = S.cer_raw(ref, hyp), S.cer_norm(ref, hyp)
        if a is not None:
            raw.append(a); rawc.append(min(1.0, a)); norm.append(b)
    rel = os.path.relpath(path, ROOT)
    return {"file": rel, "n": len(raw), "raw": 100 * sum(raw) / len(raw), "raw_capped": 100 * sum(rawc) / len(rawc), "norm": 100 * sum(norm) / len(norm)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--annotations", default=None)
    a = ap.parse_args()
    from normalization.score import contextasr_refs
    refs = contextasr_refs(a.annotations)
    jobs = [(p, None) for p in sorted(glob.glob(f"{ROOT}/results/hyps/*/*.jsonl*"))]
    jobs += [(p, refs) for p in sorted(glob.glob(f"{ROOT}/results/hyps/contextasr/*/*.jsonl*"))]
    out_path = f"{ROOT}/results/scores/hyps_scores.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = {r["file"]: r for r in json.load(open(out_path))} if os.path.exists(out_path) else {}
    jobs = [j for j in jobs if os.path.relpath(j[0], ROOT) not in done]
    print(f"{len(jobs)} files to score, {len(done)} already done", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(score_file, jobs):
            done[r["file"]] = r
            print(f"{r['file']:80s} n={r['n']:5d} raw {r['raw']:7.2f} capped {r['raw_capped']:6.2f} norm. {r['norm']:6.2f}", flush=True)
            json.dump(sorted(done.values(), key=lambda x: x["file"]), open(out_path, "w"), indent=1)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
