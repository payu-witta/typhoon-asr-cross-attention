from __future__ import annotations
import argparse
import gzip
import hashlib
import importlib.metadata
import json
import os
import random
import sys
import tarfile
import time
import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BOOST_DIR = os.path.join(REPO_ROOT, "boosting")
if BOOST_DIR not in sys.path:
    sys.path.insert(0, BOOST_DIR)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: str, text: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def atomic_savez(path: str, **arrays):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def extract_tokenizer(nemo_file: str, out_path: str) -> str:
    if os.path.exists(out_path):
        return out_path
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with tarfile.open(nemo_file) as tf:
        mem = [m for m in tf.getmembers() if m.name.endswith(".model")][0]
        tmp = f"{out_path}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            f.write(tf.extractfile(mem).read())
        os.replace(tmp, out_path)
    return out_path


def pkg_versions() -> dict[str, str | None]:
    pkgs = ["torch", "nemo_toolkit", "numba", "librosa", "soundfile", "rapidfuzz", "sentencepiece", "huggingface_hub", "numpy"]
    out = {}
    for p in pkgs:
        try:
            out[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            out[p] = None
    return out


def set_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_assets(verifier_src: str):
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
        "bench_dir": bench_dir
    }


def load_bench(bench_dir: str, limit: int | None):
    utts_path = os.path.join(bench_dir, "data", "utterances.jsonl")
    bias_path = os.path.join(bench_dir, "data", "bias_lists.jsonl.gz")
    with open(utts_path, encoding="utf-8") as f:
        utts = [json.loads(line) for line in f]
    if limit is not None:
        utts = utts[:limit]
    wanted = {u["utt_id"] for u in utts}
    bias = {}
    with gzip.open(bias_path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["utt_id"] in wanted:
                bias[(r["utt_id"], r["condition"])] = r["entries"]
    return utts, bias, utts_path, bias_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--conditions", default="none,bias@50")
    ap.add_argument("--verifier", choices=["hub", "local"], default="hub")
    ap.add_argument("--cache-dir", default=".work/acoustics")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    set_seeds(a.seed)
    assets = resolve_assets(a.verifier)
    os.environ["TYPHOON_VERIFIER"] = assets["verifier_file"]
    os.environ["TRANSLIT_NN"] = assets["translit_file"]

    from asr import engines
    from asr.kws import Tokenizer
    from asr.pipeline import Booster, DEFAULT, Pipeline

    cfg = dict(DEFAULT)
    utts, bias, utts_path, bias_path = load_bench(assets["bench_dir"], a.limit)
    tok_path = extract_tokenizer(assets["nemo_file"], os.path.join(a.cache_dir, "tokenizer.model"))
    tok = Tokenizer(model_file=tok_path)

    t_load0 = time.perf_counter()
    eng = engines.load(threads=a.threads, beam=cfg["beam"], ctc_weight=cfg["ctc_weight"], device=a.device)
    booster = Booster.build(cfg, tok, eng.m)
    t_load_s = time.perf_counter() - t_load0

    os.makedirs(a.out_dir, exist_ok=True)
    hyps_dir = os.path.join(a.out_dir, "hyps")
    os.makedirs(hyps_dir, exist_ok=True)
    ac_dir = os.path.join(a.cache_dir, "acoustics")
    os.makedirs(ac_dir, exist_ok=True)

    meta = {
        "args": vars(a),
        "cfg": cfg,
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
            "verifier_hub": sha256_file(assets["hub_verifier"]),
            "verifier_local": sha256_file(assets["local_verifier"]),
            "utterances_jsonl": sha256_file(utts_path),
            "bias_lists_gz": sha256_file(bias_path)
        },
        "n_utts": len(utts),
        "load_s": round(t_load_s, 3)
    }
    atomic_write_text(os.path.join(a.out_dir, "run_meta.json"), json.dumps(meta, indent=2, ensure_ascii=False))

    conds = [c.strip() for c in a.conditions.split(",") if c.strip()]
    if "bias@50" in conds:
        for u in utts:
            assert len(bias.get((u["utt_id"], "bias@50"), [])) > 0, f"missing or empty bias@50 list for {u['utt_id']}"

    todo = []
    for u in utts:
        uid = u["utt_id"]
        if not (os.path.exists(os.path.join(ac_dir, f"{uid}.npz")) and os.path.exists(os.path.join(ac_dir, f"{uid}.json"))):
            todo.append(u)

    print(f"acoustics: total={len(utts)} cached={len(utts) - len(todo)} todo={len(todo)} device={a.device} bs={a.batch_size}", flush=True)
    t_ac_start = time.perf_counter()
    for i in range(0, len(todo), a.batch_size):
        batch = todo[i:i + a.batch_size]
        t_wav0 = time.perf_counter()
        wavs = [Pipeline.load_audio(os.path.join(assets["bench_dir"], u["wav"])) for u in batch]
        t_inf0 = time.perf_counter()
        res = eng.transcribe(wavs, tdt=True, keep_enc=True)
        if a.device == "cuda":
            torch.cuda.synchronize()
        dt_inf = (time.perf_counter() - t_inf0) / len(batch)
        dt_wav = (t_inf0 - t_wav0) / len(batch)
        for j, (u, (lp, ctc_text, tdt_text)) in enumerate(zip(batch, res)):
            uid = u["utt_id"]
            enc = eng.last_enc[j]
            base = booster.base_text(lp, ctc_text, tdt_text)
            atomic_savez(os.path.join(ac_dir, f"{uid}.npz"), lp=lp.astype(np.float32), enc=enc.astype(np.float32))
            ac_meta = {
                "utt_id": uid,
                "ctc_text": ctc_text,
                "tdt_text": tdt_text,
                "base": base,
                "t_wav_s": round(dt_wav, 4),
                "t_acoustics_s": round(dt_inf, 4),
                "lp_shape": list(lp.shape),
                "enc_shape": list(enc.shape)
            }
            atomic_write_text(os.path.join(ac_dir, f"{uid}.json"), json.dumps(ac_meta, ensure_ascii=False))
        done_n = min(i + len(batch), len(todo))
        if done_n % 50 == 0 or done_n == len(todo):
            print(f"acoustics progress: {done_n}/{len(todo)} elapsed={time.perf_counter() - t_ac_start:.1f}s", flush=True)

    trace_rows = []
    for cond in conds:
        c_dir = os.path.join(a.cache_dir, "boost", cond)
        os.makedirs(c_dir, exist_ok=True)
        hyp_lines = []
        t_c0 = time.perf_counter()
        for idx, u in enumerate(utts, 1):
            uid = u["utt_id"]
            c_path = os.path.join(c_dir, f"{uid}.json")
            if os.path.exists(c_path):
                rec = json.load(open(c_path, encoding="utf-8"))
            else:
                ac_meta = json.load(open(os.path.join(ac_dir, f"{uid}.json"), encoding="utf-8"))
                if cond == "none":
                    rec = {
                        "utt_id": uid,
                        "condition": cond,
                        "ctc_text": ac_meta["ctc_text"],
                        "tdt_text": ac_meta["tdt_text"],
                        "base": ac_meta["base"],
                        "n_spots": 0,
                        "n_loose": 0,
                        "loose_candidates": [],
                        "accepted": [],
                        "boosted": [],
                        "text": ac_meta["base"],
                        "t_acoustics_s": ac_meta["t_acoustics_s"],
                        "t_boost_s": 0.0
                    }
                else:
                    kws = bias.get((uid, cond), [])
                    if cond == "bias@50":
                        assert len(kws) > 0, f"empty bias@50 keyword list for {uid}"
                    arr = np.load(os.path.join(ac_dir, f"{uid}.npz"))
                    lp = arr["lp"]
                    enc = arr["enc"]
                    t0 = time.perf_counter()
                    out = booster.boost(lp, ac_meta["ctc_text"], ac_meta["tdt_text"], kws, enc=enc, base=ac_meta["base"])
                    if a.device == "cuda":
                        torch.cuda.synchronize()
                    dt_b = time.perf_counter() - t0
                    loose_cands = [c for c in out["candidates"] if c["gate"] == "loose"]
                    rec = {
                        "utt_id": uid,
                        "condition": cond,
                        "ctc_text": out["ctc_text"],
                        "tdt_text": out["tdt_text"],
                        "base": out["base"],
                        "n_spots": len(out["candidates"]),
                        "n_loose": len(loose_cands),
                        "loose_candidates": loose_cands,
                        "accepted": out["boosted"],
                        "boosted": out["boosted"],
                        "text": out["text"],
                        "t_acoustics_s": ac_meta["t_acoustics_s"],
                        "t_boost_s": round(dt_b, 4)
                    }
                atomic_write_text(c_path, json.dumps(rec, ensure_ascii=False))
            hyp_lines.append(json.dumps({"utt_id": uid, "condition": cond, "text": rec["text"]}, ensure_ascii=False))
            trace_rows.append(json.dumps(rec, ensure_ascii=False))
            if idx % 100 == 0 or idx == len(utts):
                print(f"condition {cond}: {idx}/{len(utts)} elapsed={time.perf_counter() - t_c0:.1f}s", flush=True)
        atomic_write_text(os.path.join(hyps_dir, f"{cond}.jsonl"), "\n".join(hyp_lines) + "\n")
    atomic_write_text(os.path.join(a.out_dir, "stage_trace.jsonl"), "\n".join(trace_rows) + "\n")
    print("done", flush=True)


if __name__ == "__main__":
    main()
