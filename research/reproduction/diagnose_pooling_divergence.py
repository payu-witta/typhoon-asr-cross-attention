from __future__ import annotations
import argparse
import glob
import gzip
import json
import math
import os
import sys

STAGES = ("ctc_text", "tdt_text", "base", "spots", "candidates", "boosted", "text")


def open_jsonl(path: str):
    return gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")


def load_jsonl(path: str) -> list[dict]:
    with open_jsonl(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_hyps_dir(hyp_dir: str) -> dict[str, dict[str, str]]:
    out = {}
    for p in sorted(glob.glob(os.path.join(hyp_dir, "*.jsonl*"))):
        for r in load_jsonl(p):
            cond = r["condition"]
            out.setdefault(cond, {})[r["utt_id"]] = r.get("text") or ""
    return out


def load_trace(path: str) -> dict[tuple[str, str], dict]:
    out = {}
    for r in load_jsonl(path):
        cond = r.get("condition", "default")
        out[(r["utt_id"], cond)] = r
    return out


def values_equal(a, b, tol: float) -> bool:
    if type(a) != type(b) and not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
        return False
    if isinstance(a, float) or isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return True
        return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=tol)
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return False
        return all(values_equal(a[k], b[k], tol) for k in a)
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(values_equal(x, y, tol) for x, y in zip(a, b))
    return a == b


def compare_hyps(ref_dir: str, cand_dir: str, max_examples: int = 5) -> dict:
    ref = load_hyps_dir(ref_dir)
    cand = load_hyps_dir(cand_dir)
    conds = sorted(set(ref) | set(cand))
    by_cond = {}
    for cond in conds:
        rm = ref.get(cond, {})
        cm = cand.get(cond, {})
        shared = sorted(set(rm) & set(cm))
        missing = sorted(set(rm) - set(cm))
        extra = sorted(set(cm) - set(rm))
        diffs = []
        exact = 0
        for uid in shared:
            if rm[uid] == cm[uid]:
                exact += 1
            else:
                diffs.append({"utt_id": uid, "ref": rm[uid], "cand": cm[uid]})
        by_cond[cond] = {
            "ref_n": len(rm),
            "cand_n": len(cm),
            "shared_n": len(shared),
            "missing_n": len(missing),
            "extra_n": len(extra),
            "exact_n": exact,
            "diff_n": len(diffs),
            "exact_rate": (exact / len(shared)) if shared else None,
            "missing_sample": missing[:max_examples],
            "extra_sample": extra[:max_examples],
            "diff_sample": diffs[:max_examples]
        }

    base_cond = "none" if "none" in by_cond else None
    earliest_layer = "none"
    if base_cond and by_cond[base_cond]["diff_n"] > 0:
        earliest_layer = "base_decoding_or_fusion"
    elif any(v["diff_n"] > 0 or v["missing_n"] > 0 for v in by_cond.values()):
        earliest_layer = "keyword_boosting_post_base"
    elif conds:
        earliest_layer = "exact_match"

    return {"mode": "hyps", "earliest_layer": earliest_layer, "conditions": by_cond}


def compare_trace_vs_hyps(ref_dir: str, trace_path: str, max_examples: int = 5) -> dict:
    ref = load_hyps_dir(ref_dir)
    trace = load_trace(trace_path)
    none_ref = ref.get("none", {})

    stage_counts = {"base_vs_none": 0, "post_base_text": 0, "exact_match": 0, "missing_ref": 0}
    examples = {"base_vs_none": [], "post_base_text": []}
    by_cond = {}

    for (uid, cond), rec in sorted(trace.items()):
        c_stat = by_cond.setdefault(cond, {"n": 0, "exact_n": 0, "base_diff_n": 0, "post_base_diff_n": 0})
        c_stat["n"] += 1
        ref_cond = ref.get(cond, {})
        if uid not in ref_cond:
            stage_counts["missing_ref"] += 1
            continue

        cand_text = rec.get("text") or ""
        cand_base = rec.get("base")
        base_ok = True
        if cand_base is not None and uid in none_ref:
            base_ok = (cand_base == none_ref[uid])

        text_ok = (cand_text == ref_cond[uid])
        if not base_ok:
            stage_counts["base_vs_none"] += 1
            c_stat["base_diff_n"] += 1
            if len(examples["base_vs_none"]) < max_examples:
                examples["base_vs_none"].append({"utt_id": uid, "condition": cond, "ref_none": none_ref[uid], "cand_base": cand_base})
        elif not text_ok:
            stage_counts["post_base_text"] += 1
            c_stat["post_base_diff_n"] += 1
            if len(examples["post_base_text"]) < max_examples:
                examples["post_base_text"].append({"utt_id": uid, "condition": cond, "ref": ref_cond[uid], "cand": cand_text})
        else:
            stage_counts["exact_match"] += 1
            c_stat["exact_n"] += 1

    earliest = "exact_match"
    if stage_counts["base_vs_none"] > 0:
        earliest = "base"
    elif stage_counts["post_base_text"] > 0:
        earliest = "post_base_text"

    return {
        "mode": "trace_vs_hyps",
        "earliest_stage": earliest,
        "summary": stage_counts,
        "conditions": by_cond,
        "examples": examples
    }


def compare_traces(ref_trace_path: str, cand_trace_path: str, stages: tuple[str, ...] = STAGES, tol: float = 1e-6, max_examples: int = 5) -> dict:
    ref = load_trace(ref_trace_path)
    cand = load_trace(cand_trace_path)
    shared = sorted(set(ref) & set(cand))
    missing = sorted(set(ref) - set(cand))
    extra = sorted(set(cand) - set(ref))

    per_stage = {s: {"compared": 0, "match": 0, "diff": 0} for s in stages}
    earliest_counts = {s: 0 for s in stages}
    earliest_counts["exact_match"] = 0
    examples = {s: [] for s in stages}

    for key in shared:
        rr, cr = ref[key], cand[key]
        first_diff = None
        for s in stages:
            if s not in rr or s not in cr:
                continue
            per_stage[s]["compared"] += 1
            if values_equal(rr[s], cr[s], tol):
                per_stage[s]["match"] += 1
            else:
                per_stage[s]["diff"] += 1
                if first_diff is None:
                    first_diff = s
                    if len(examples[s]) < max_examples:
                        examples[s].append({"utt_id": key[0], "condition": key[1], "ref": rr[s], "cand": cr[s]})
        earliest_counts[first_diff or "exact_match"] += 1

    earliest_stage = "exact_match"
    for s in stages:
        if per_stage[s]["diff"] > 0:
            earliest_stage = s
            break

    return {
        "mode": "trace_vs_trace",
        "earliest_stage": earliest_stage,
        "shared_n": len(shared),
        "missing_n": len(missing),
        "extra_n": len(extra),
        "per_stage": per_stage,
        "earliest_counts": earliest_counts,
        "examples": {k: v for k, v in examples.items() if v}
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-dir", default=None, help="bundled hypothesis directory")
    ap.add_argument("--cand-dir", default=None, help="fresh hypothesis directory")
    ap.add_argument("--ref-trace", default=None, help="reference stage-trace JSONL(.gz)")
    ap.add_argument("--cand-trace", default=None, help="candidate stage-trace JSONL(.gz)")
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--max-examples", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    results = {}
    if args.ref_dir and args.cand_dir:
        results["hyps"] = compare_hyps(args.ref_dir, args.cand_dir, args.max_examples)
    if args.ref_dir and args.cand_trace:
        results["trace_vs_hyps"] = compare_trace_vs_hyps(args.ref_dir, args.cand_trace, args.max_examples)
    if args.ref_trace and args.cand_trace:
        stages = tuple(s.strip() for s in args.stages.split(",") if s.strip())
        results["trace_vs_trace"] = compare_traces(args.ref_trace, args.cand_trace, stages, args.tol, args.max_examples)

    if not results:
        ap.error("provide (--ref-dir and --cand-dir), (--ref-dir and --cand-trace), or (--ref-trace and --cand-trace)")

    payload = json.dumps(results, ensure_ascii=False, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(payload + "\n")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
