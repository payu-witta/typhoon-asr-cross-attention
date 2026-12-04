from __future__ import annotations
import argparse
import gzip
import hashlib
import importlib.metadata
import json
import os
import random
import re
import sys
import time
import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BOOST_DIR = os.path.join(REPO_ROOT, "boosting")
if BOOST_DIR not in sys.path:
    sys.path.insert(0, BOOST_DIR)

_LAT = re.compile(r"[A-Za-z]")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: str, expected_sha256: str) -> tuple[list[str], str]:
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(f"manifest sha256 mismatch: expected {expected_sha256}, got {actual}")
    with open(path, encoding="utf-8") as f:
        ids = [line.strip() for line in f if line.strip()]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate utt_id in manifest {path}")
    return ids, actual


def atomic_write_text(path: str, text: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def set_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pkg_versions() -> dict[str, str | None]:
    pkgs = ["torch", "nemo_toolkit", "numba", "librosa", "soundfile", "rapidfuzz", "sentencepiece", "huggingface_hub", "numpy"]
    out = {}
    for p in pkgs:
        try:
            out[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            out[p] = None
    return out


def trace_resolve(cands: list[dict], theta: float, theta_latin: float | None = None) -> tuple[list[dict], list[dict]]:
    from asr.verify import resolve
    th = lambda c: theta_latin if (theta_latin is not None and _LAT.search(c["keyword"])) else theta
    passed = [c for c in cands if c["p"] >= th(c)]
    taken = []
    blockers = {}
    for c in sorted(passed, key=lambda c: -c["p"]):
        blocker = next((t for t in taken if not (c["t1"] < t["t0"] or c["t0"] > t["t1"])), None)
        if blocker is None:
            taken.append(c)
        else:
            blockers[c["idx"]] = {
                "keyword": blocker["keyword"],
                "p": float(blocker["p"]),
                "t0": int(blocker["t0"]),
                "t1": int(blocker["t1"])
            }
    taken_sorted = sorted(taken, key=lambda c: c["t0"])
    ref_acc = resolve([{"keyword": c["keyword"], "p": c["p"], "t0": c["t0"], "t1": c["t1"]} for c in cands], theta, theta_latin)
    if [(c["keyword"], c["p"], c["t0"], c["t1"]) for c in taken_sorted] != [(c["keyword"], c["p"], c["t0"], c["t1"]) for c in ref_acc]:
        raise AssertionError("trace_resolve mismatch against asr.verify.resolve")
    taken_ids = {c["idx"] for c in taken_sorted}
    per_cand = []
    for c in cands:
        t_used = float(th(c))
        ok_th = bool(c["p"] >= t_used)
        surv = c["idx"] in taken_ids
        per_cand.append({
            "theta_used": t_used,
            "passed_threshold": ok_th,
            "survived_resolve": surv,
            "resolve_blocker": blockers.get(c["idx"]) if (ok_th and not surv) else None,
            "in_boosted": surv
        })
    boosted = [{"keyword": a["keyword"], "score": round(a["p"], 3), "t0": int(a["t0"]), "t1": int(a["t1"])} for a in taken_sorted]
    return per_cand, boosted


def eval_utterance_rich(booster, lp: np.ndarray, ctc_text: str, tdt_text: str | None, base: str, kws: list[str] | None, enc: np.ndarray | None, utt_id: str, cond: str) -> dict:
    from asr.fusion import rescore, transplant
    from asr.verify import extra_features, features, loose_ok
    from asr import xsim
    from rapidfuzz.distance import Levenshtein

    tok = booster.tok
    cfg = booster.cfg
    lp = lp.astype(np.float32)
    emit = tok.greedy_frames(lp)
    emit_out = [[int(t), str(pc)] for t, pc in emit]
    if cond == "none" or not kws:
        return {
            "utt_id": utt_id,
            "condition": cond,
            "ctc_text": ctc_text,
            "tdt_text": tdt_text,
            "base": base,
            "text": base,
            "emit": emit_out,
            "spots": [],
            "loose_eval": [],
            "boosted": []
        }

    sp = booster.spots(lp, kws)
    spots_out = []
    cands = []
    for s in sp:
        kw = s["keyword"]
        is_lat = bool(_LAT.search(kw))
        K = len(tok.normalize_kw(kw.replace(" ", "")))
        ok = loose_ok(s["score"], s["min"], K)
        gate = "loose" if ok else ("uncompiled" if s["score"] is None else "rejected")
        spots_out.append({
            "keyword": kw,
            "is_latin": is_lat,
            "K": int(K),
            "via": s.get("via"),
            "score": None if s["score"] is None else float(s["score"]),
            "min": None if s["min"] is None else float(s["min"]),
            "t0": int(s["t0"]),
            "t1": int(s["t1"]),
            "gate": gate
        })
        if ok:
            e = transplant(tok, emit, [{"keyword": kw, "t0": s["t0"], "t1": s["t1"]}], base, snap=0)
            cands.append((s, K, is_lat, e))

    if not cands:
        return {
            "utt_id": utt_id,
            "condition": cond,
            "ctc_text": ctc_text,
            "tdt_text": tdt_text,
            "base": base,
            "text": base,
            "emit": emit_out,
            "spots": spots_out,
            "loose_eval": [],
            "boosted": []
        }

    texts = [base] + [t for t in dict.fromkeys(e for _, _, _, e in cands) if t != base]
    ll_t = dict(zip(texts, booster.scorer.logliks(enc, texts)))
    ll_c = {t: rescore(tok, lp, t) * max(1, len(t.replace(" ", ""))) for t in texts}
    nchg = [Levenshtein.distance(base, e) for _, _, _, e in cands]
    dtdt_list = [float(ll_t[e] - ll_t[base]) for _, _, _, e in cands]
    dctc_list = [float(ll_c[e] - ll_c[base]) for _, _, _, e in cands]
    X_base = [features(s["score"], s["min"], K, is_lat, dtdt, dctc, e != base, n)
              for (s, K, is_lat, e), dtdt, dctc, n in zip(cands, dtdt_list, dctc_list, nchg)]
    if booster.verifier.kind in ("v4", "v5"):
        X_base = [x + xsim.vector(xsim.measure(booster.variants, s["keyword"], base, e, ctc_text), is_lat, K)
                  for x, (s, K, is_lat, e) in zip(X_base, cands)]
    ex_list = None
    if booster.verifier.kind == "v5":
        rows = [{"k": s["keyword"], "s": s["score"], "m": s["min"], "K": K, "t0": s["t0"], "t1": s["t1"], "nchg": n}
                for (s, K, _, _), n in zip(cands, nchg)]
        ex_list = extra_features(tok, lp, emit, base, ctc_text, rows)
        X_55 = [x + ex for x, ex in zip(X_base, ex_list)]
    else:
        X_55 = X_base

    X_arr = np.atleast_2d(np.asarray(X_55, dtype=float))
    raw_logits = booster.verifier.model.raw(X_arr)
    probs = 1.0 / (1.0 + np.exp(-raw_logits))
    ref_probs = booster.verifier.prob(X_arr)
    if not np.allclose(probs, ref_probs, atol=1e-15, rtol=0.0):
        raise AssertionError("raw_logit probability mismatch against Verifier.prob")

    theta = cfg.get("theta", booster.verifier.theta)
    theta_latin = cfg.get("theta_latin", booster.verifier.theta_latin)
    cand_objs = [{"idx": i, "keyword": s["keyword"], "p": float(probs[i]), "t0": int(s["t0"]), "t1": int(s["t1"])}
                 for i, (s, _, _, _) in enumerate(cands)]
    res_info, boosted = trace_resolve(cand_objs, theta, theta_latin)

    loose_eval = []
    for i, ((s, K, is_lat, _), n, dtdt, dctc, feat, ri) in enumerate(zip(cands, nchg, dtdt_list, dctc_list, X_55, res_info)):
        ex = ex_list[i] if ex_list is not None else [0.0] * 11
        loose_eval.append({
            "keyword": s["keyword"],
            "is_latin": is_lat,
            "K": int(K),
            "via": s.get("via"),
            "score": float(s["score"]),
            "min": float(s["min"]),
            "t0": int(s["t0"]),
            "t1": int(s["t1"]),
            "nchg": int(n),
            "dtdt": dtdt,
            "dctc": dctc,
            "raw_logit": float(raw_logits[i]),
            "p": float(probs[i]),
            "theta_used": ri["theta_used"],
            "passed_threshold": ri["passed_threshold"],
            "survived_resolve": ri["survived_resolve"],
            "resolve_blocker": ri["resolve_blocker"],
            "in_boosted": ri["in_boosted"],
            "ov_count": int(ex[6]),
            "s_ov": float(ex[7]),
            "rank": int(ex[9]),
            "n_rows": int(ex[10]),
            "features_55": [float(v) for v in feat]
        })

    text = transplant(tok, emit, boosted, base, snap=cfg.get("snap", 0), variants=getattr(booster, "variants", None))
    return {
        "utt_id": utt_id,
        "condition": cond,
        "ctc_text": ctc_text,
        "tdt_text": tdt_text,
        "base": base,
        "text": text,
        "emit": emit_out,
        "spots": spots_out,
        "loose_eval": loose_eval,
        "boosted": boosted
    }


def resolve_assets(verifier_src: str, cache_dir: str):
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    model_repo = os.environ.get("TYPHOON_ASR_MODEL", "typhoon-ai/typhoon-asr-edge")
    bench_repo = "wayu-ai/thai-contextasr-bench"
    api = HfApi()
    try:
        model_sha = api.model_info(model_repo).sha
    except Exception:
        model_sha = None
    try:
        bench_sha = api.dataset_info(bench_repo).sha
    except Exception:
        bench_sha = None
    nemo_file = hf_hub_download(model_repo, "typhoon_asr_edge.nemo")
    translit_file = hf_hub_download(model_repo, "keyword_boosting/translit_nn.pt")
    hub_verifier = hf_hub_download(model_repo, "keyword_boosting/verifier_v5.json")
    local_verifier = os.path.join(BOOST_DIR, "verifiers", "typhoon-asr-edge.json")
    verifier_file = hub_verifier if verifier_src == "hub" else local_verifier
    bench_dir = snapshot_download(bench_repo, repo_type="dataset")
    tok_path = os.path.join(cache_dir, "tokenizer.model")
    if not os.path.exists(tok_path):
        raise FileNotFoundError(f"missing tokenizer.model in cache_dir: {tok_path}")
    return {
        "model_repo": model_repo,
        "model_sha": model_sha,
        "bench_repo": bench_repo,
        "bench_sha": bench_sha,
        "nemo_file": nemo_file,
        "translit_file": translit_file,
        "verifier_file": verifier_file,
        "hub_verifier": hub_verifier,
        "local_verifier": local_verifier,
        "bench_dir": bench_dir,
        "tok_path": tok_path
    }


def load_bias_for_manifest(bench_dir: str, wanted_ids: list[str], cond: str) -> tuple[dict[str, list[str]], str, str]:
    utts_path = os.path.join(bench_dir, "data", "utterances.jsonl")
    bias_path = os.path.join(bench_dir, "data", "bias_lists.jsonl.gz")
    wanted = set(wanted_ids)
    bias = {}
    if cond != "none":
        with gzip.open(bias_path, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["condition"] == cond and r["utt_id"] in wanted:
                    bias[r["utt_id"]] = r["entries"]
        if cond == "bias@50":
            for uid in wanted_ids:
                assert len(bias.get(uid, [])) > 0, f"missing or empty bias@50 list for {uid}"
    return bias, utts_path, bias_path


def verify_parity(records: list[dict], ref_hyps_dir: str, cond: str) -> dict:
    none_path = os.path.join(ref_hyps_dir, "none.jsonl")
    cond_path = os.path.join(ref_hyps_dir, f"{cond}.jsonl")
    m1_none = {r["utt_id"]: r["text"] for r in (json.loads(l) for l in open(none_path, encoding="utf-8"))}
    m1_cond = {r["utt_id"]: r["text"] for r in (json.loads(l) for l in open(cond_path, encoding="utf-8"))}
    base_diffs = []
    text_diffs = []
    for rec in records:
        uid = rec["utt_id"]
        if rec["base"] != m1_none[uid]:
            base_diffs.append({"utt_id": uid, "trace_base": rec["base"], "m1_none": m1_none[uid]})
        if rec["text"] != m1_cond[uid]:
            text_diffs.append({"utt_id": uid, "trace_text": rec["text"], "m1_text": m1_cond[uid]})
    n = len(records)
    return {
        "n_utts": n,
        "condition": cond,
        "ref_hyps_dir": ref_hyps_dir,
        "base_exact_match": n - len(base_diffs),
        "text_exact_match": n - len(text_diffs),
        "exact_100pct": (len(base_diffs) == 0 and len(text_diffs) == 0),
        "base_diffs": base_diffs[:20],
        "text_diffs": text_diffs[:20]
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-manifest", required=True)
    ap.add_argument("--expected-manifest-sha256", required=True)
    ap.add_argument("--condition", default="bias@50")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--verifier", choices=["local", "hub"], default="local")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ref-hyps-dir", default=None)
    ap.add_argument("--assert-parity", action="store_true")
    a = ap.parse_args()

    t_start = time.perf_counter()
    ids, manifest_sha = load_manifest(a.ids_manifest, a.expected_manifest_sha256)
    if a.limit is not None:
        ids = ids[:a.limit]

    set_seeds(a.seed)
    assets = resolve_assets(a.verifier, a.cache_dir)
    os.environ["TYPHOON_VERIFIER"] = assets["verifier_file"]
    os.environ["TRANSLIT_NN"] = assets["translit_file"]

    from asr import engines
    from asr.kws import Tokenizer
    from asr.pipeline import Booster, DEFAULT

    cfg = dict(DEFAULT)
    bias, utts_path, bias_path = load_bias_for_manifest(assets["bench_dir"], ids, a.condition)
    tok = Tokenizer(model_file=assets["tok_path"])

    t_load0 = time.perf_counter()
    eng = engines.load(threads=a.threads, beam=cfg["beam"], ctc_weight=cfg["ctc_weight"], device=a.device)
    booster = Booster.build(cfg, tok, eng.m)
    t_load_s = time.perf_counter() - t_load0

    ac_dir = os.path.join(a.cache_dir, "acoustics")
    hyps_dir = os.path.join(a.out_dir, "hyps")
    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs(hyps_dir, exist_ok=True)

    records = []
    hyp_lines = []
    trace_lines = []
    t_replay0 = time.perf_counter()
    for idx, uid in enumerate(ids, 1):
        ac_meta = json.load(open(os.path.join(ac_dir, f"{uid}.json"), encoding="utf-8"))
        arr = np.load(os.path.join(ac_dir, f"{uid}.npz"))
        lp = arr["lp"]
        enc = arr["enc"]
        kws = bias.get(uid, [])
        t0 = time.perf_counter()
        rec = eval_utterance_rich(booster, lp, ac_meta["ctc_text"], ac_meta["tdt_text"], ac_meta["base"], kws, enc, uid, a.condition)
        if a.device == "cuda":
            torch.cuda.synchronize()
        rec["t_boost_s"] = round(time.perf_counter() - t0, 4)
        records.append(rec)
        trace_lines.append(json.dumps(rec, ensure_ascii=False, allow_nan=False))
        hyp_lines.append(json.dumps({"utt_id": uid, "condition": a.condition, "text": rec["text"]}, ensure_ascii=False, allow_nan=False))
        if idx % 100 == 0 or idx == len(ids):
            print(f"rich_trace {a.condition}: {idx}/{len(ids)} elapsed={time.perf_counter() - t_replay0:.1f}s", flush=True)

    cond_slug = a.condition.replace("@", "")
    trace_path = os.path.join(a.out_dir, f"rich_trace_{cond_slug}.jsonl")
    hyp_path = os.path.join(hyps_dir, f"{a.condition}.jsonl")
    atomic_write_text(trace_path, "\n".join(trace_lines) + "\n")
    atomic_write_text(hyp_path, "\n".join(hyp_lines) + "\n")

    parity = None
    if a.ref_hyps_dir:
        parity = verify_parity(records, a.ref_hyps_dir, a.condition)
        atomic_write_text(os.path.join(a.out_dir, "parity_check.json"), json.dumps(parity, indent=2, ensure_ascii=False))
        print(f"parity {a.condition}: base={parity['base_exact_match']}/{parity['n_utts']} text={parity['text_exact_match']}/{parity['n_utts']}", flush=True)
        if a.assert_parity and not parity["exact_100pct"]:
            raise AssertionError(f"parity check failed: {parity}")

    total_s = time.perf_counter() - t_start
    meta = {
        "args": vars(a),
        "cfg": cfg,
        "manifest": {
            "path": a.ids_manifest,
            "sha256": manifest_sha,
            "n_utts": len(ids)
        },
        "packages": pkg_versions(),
        "python": sys.version,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "hf": {
            "model_repo": assets["model_repo"],
            "model_sha": assets["model_sha"],
            "bench_repo": assets["bench_repo"],
            "bench_sha": assets["bench_sha"]
        },
        "sha256": {
            "nemo": sha256_file(assets["nemo_file"]),
            "translit_nn": sha256_file(assets["translit_file"]),
            "verifier_used": sha256_file(assets["verifier_file"]),
            "utterances_jsonl": sha256_file(utts_path),
            "bias_lists_gz": sha256_file(bias_path),
            "rich_trace": sha256_file(trace_path),
            "hyps": sha256_file(hyp_path)
        },
        "timing_s": {
            "load_s": round(t_load_s, 3),
            "replay_s": round(time.perf_counter() - t_replay0, 3),
            "total_s": round(total_s, 3)
        },
        "parity_exact_100pct": parity["exact_100pct"] if parity else None
    }
    atomic_write_text(os.path.join(a.out_dir, "run_meta.json"), json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"done total_s={total_s:.1f} trace_sha256={meta['sha256']['rich_trace']}", flush=True)


if __name__ == "__main__":
    main()
