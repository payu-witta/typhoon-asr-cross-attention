"""Score hypothesis files in both modes of the report (raw and norm., macro CER in %).

    python -m normalization.score results/hyps/gigaspeech2-typhoon/*.jsonl
    python -m normalization.score --lotusdis results/hyps/lotusdis-*/typhoon-asr-edge.jsonl      # five microphones, pooled
    python -m normalization.score --contextasr results/hyps/contextasr/<system>/bias@50.jsonl    # against the benchmark text

Plain files hold {"id", "ref", "hyp"} per line. contextasr files hold {"utt_id", "condition", "text"}; their references
are read from the benchmark's utterances.jsonl (--annotations, default: the Hugging Face dataset wayu-ai/thai-contextasr-bench).
"""
from __future__ import annotations
import argparse, glob, gzip, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from normalization.canonical import Scorer  # noqa: E402


def opn(path):
    return gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")


def read_plain(path):
    for l in opn(path):
        r = json.loads(l)
        yield r["ref"], r.get("hyp") or ""


def contextasr_refs(annotations: str | None) -> dict[str, str]:
    if annotations is None:
        from huggingface_hub import hf_hub_download
        annotations = hf_hub_download("wayu-ai/thai-contextasr-bench", "data/utterances.jsonl", repo_type="dataset")
    return {r["utt_id"]: r["text"] for r in map(json.loads, open(annotations, encoding="utf-8"))}


def read_ctx(path, refs):
    for l in opn(path):
        r = json.loads(l)
        if r["utt_id"] in refs:
            yield refs[r["utt_id"]], r.get("text") or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--lotusdis", action="store_true", help="treat the files as the five microphones of one system and pool them")
    ap.add_argument("--contextasr", action="store_true")
    ap.add_argument("--annotations", default=None)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    files = [f for pat in a.files for f in sorted(glob.glob(pat))]
    S = Scorer()
    refs = contextasr_refs(a.annotations) if a.contextasr else None
    rows = []
    for f in files:
        r = S.macro(read_ctx(f, refs) if a.contextasr else read_plain(f))
        r["file"] = f
        rows.append(r)
        if not a.lotusdis:
            print(f"{f:70s} n={r['n']:5d}  raw {r['raw']:6.2f}  norm. {r['norm']:6.2f}", flush=True)
    if a.lotusdis:
        pooled = {"n": sum(r["n"] for r in rows), "raw": sum(r["raw"] for r in rows) / len(rows), "norm": sum(r["norm"] for r in rows) / len(rows)}
        for r in rows:
            print(f"{r['file']:70s} n={r['n']:5d}  raw {r['raw']:6.2f}  norm. {r['norm']:6.2f}")
        print(f"{'pooled (mean of the per-microphone macro CERs)':70s} n={pooled['n']:5d}  raw {pooled['raw']:6.2f}  norm. {pooled['norm']:6.2f}")
        rows.append({"file": "pooled", **pooled})
    if a.json:
        print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
