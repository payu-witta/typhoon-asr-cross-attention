"""Score a system on wayu-ai/thai-contextasr-bench with the benchmark's own frozen scorer (CER, entity recall,
distractor fire rate = P(FA)). The benchmark files are fetched from the Hugging Face Hub on first use.

    python eval/score_contextasr.py results/hyps/contextasr/typhoon-asr-edge-keyword-boosting --out metrics.json

The directory holds one {"utt_id", "condition", "text"} file per condition (none.jsonl, bias@50.jsonl, ...).
"""
from __future__ import annotations
import argparse, glob, gzip, json, os, subprocess, sys, tempfile


def bench_root() -> str:
    from huggingface_hub import snapshot_download
    return snapshot_download("wayu-ai/thai-contextasr-bench", repo_type="dataset",
                             allow_patterns=["data/utterances.jsonl", "data/bias_lists.jsonl.gz", "scorer/*", "scripts/check_hyps.py"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("system_dir")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root = bench_root()
    rows = []
    for f in sorted(glob.glob(f"{a.system_dir}/*.jsonl*")):
        rows += [json.loads(l) for l in (gzip.open(f, "rt", encoding="utf-8") if f.endswith(".gz") else open(f, encoding="utf-8"))]
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tmp:
        for r in rows:
            tmp.write(json.dumps({"utt_id": r["utt_id"], "condition": r["condition"], "text": r.get("text") or ""}, ensure_ascii=False) + "\n")
    out = a.out or f"{a.system_dir.rstrip('/')}.metrics.json"
    env = dict(os.environ, PYTHONPATH=f"{root}/scorer")
    subprocess.run([sys.executable, f"{root}/scorer/score.py", "--annotations", f"{root}/data/utterances.jsonl",
                    "--lists", f"{root}/data/bias_lists.jsonl.gz", "--hyps", tmp.name, "--out", out], check=True, env=env)
    m = json.load(open(out))
    for cond, v in m.items():
        fire = v.get("distractor_fire_rate")
        print(f"{cond:9s} n={v['n_utts']:5d}  CER {100*v['cer']:6.2f}  recall {100*v['entity_recall']:5.1f}"
              + (f"  P(FA) {100*fire:.2f}%" if fire is not None else ""))
    os.unlink(tmp.name)


if __name__ == "__main__":
    main()
