from __future__ import annotations
import argparse
import json
import os
import sys
import time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (ROOT, os.path.join(ROOT, "boosting"), SCRIPT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from asr.cross_attn_verifier import SpanCrossAttentionVerifier, load_ctc_head_weights
from research import paths as _paths
from train_span_verifier import build_kw_id_cache, build_span_batch, load_all_enc, make_cached_alias_fn, train_and_predict
from evaluate_oof import EvalContext, default_bench_dir

CACHE_OUT = str(_paths.CHECKPOINTS_DIR)


def measure_ens3_cpu_latency(ckpt_dir: str, w_ctc: torch.Tensor, eval_df, encs, sp, alias_fn, kw_cache) -> dict:
    by_utt = {}
    for _, r in eval_df.iterrows():
        by_utt.setdefault(r["id_utt_id"], []).append({
            "uid": r["id_utt_id"],
            "kw": str(r["id_keyword"]),
            "t0": int(r["id_t0"]),
            "t1": int(r["id_t1"]),
            "y": 0.0,
            "w": 1.0
        })
    utt_batches = [build_span_batch(rows, encs, sp, alias_fn, kw_cache, w=4, jitter=0, rng=None, perturb=False)[:5] for rows in by_utt.values()]

    ckpt_paths = [
        os.path.join(ckpt_dir, "outer_fold_0.pt"),
        os.path.join(ckpt_dir, "outer_fold_0_s2027.pt"),
        os.path.join(ckpt_dir, "outer_fold_0_s2028.pt")
    ]
    models = []
    for cp in ckpt_paths:
        m = SpanCrossAttentionVerifier(w_ctc, d_enc=256, d_model=128, n_heads=4, max_span=96, max_kw=48)
        m.load_state_dict(torch.load(cp, map_location="cpu"))
        m.eval()
        models.append(m)

    with torch.no_grad():
        for enc_t, role_t, enc_m, kw_t, kw_m in utt_batches[:3]:
            _ = models[0](enc_t, role_t, enc_m, kw_t, kw_m)

    single_ms = []
    with torch.no_grad():
        for m in models:
            t0 = time.time()
            for enc_t, role_t, enc_m, kw_t, kw_m in utt_batches:
                _ = m(enc_t, role_t, enc_m, kw_t, kw_m)
            single_ms.append(1000.0 * (time.time() - t0) / max(1, len(utt_batches)))

    with torch.no_grad():
        t0 = time.time()
        for enc_t, role_t, enc_m, kw_t, kw_m in utt_batches:
            _ = sum(m(enc_t, role_t, enc_m, kw_t, kw_m) for m in models) / 3.0
        ens_ms = 1000.0 * (time.time() - t0) / max(1, len(utt_batches))

    return {
        "n_utts_with_cands": len(utt_batches),
        "n_cands": len(eval_df),
        "single_seed_cpu_ms_per_utt": [round(x, 3) for x in single_ms],
        "single_seed_mean_cpu_ms_per_utt": round(float(np.mean(single_ms)), 3),
        "ens3_cpu_ms_per_utt": round(ens_ms, 3),
        "params_per_seed": int(sum(p.numel() for p in models[0].parameters() if p.requires_grad)),
        "params_ens3": int(3 * sum(p.numel() for p in models[0].parameters() if p.requires_grad))
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="2027,2028")
    ap.add_argument("--epochs", type=int, default=16)
    a = ap.parse_args()

    seeds = [int(s.strip()) for s in a.seeds.split(",") if s.strip()]
    os.makedirs(CACHE_OUT, exist_ok=True)
    ckpt_dir = os.path.join(CACHE_OUT, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", dev, "Seeds:", seeds, flush=True)
    t_all = time.time()

    bench_dir = default_bench_dir()
    ctx = EvalContext(bench_dir)
    df = ctx.df_cand
    encs = load_all_enc(ctx.utt_order)
    w_ctc, _ = load_ctc_head_weights()
    alias_fn = make_cached_alias_fn(ctx)
    kw_cache = build_kw_id_cache(ctx, alias_fn)
    N = len(df)

    seed_times = {}
    for seed in seeds:
        ts = time.time()
        print(f"\n=== Training seed={seed} ===", flush=True)
        outer_oof = np.zeros(N, dtype=np.float64)
        inner_oof = np.zeros((5, N), dtype=np.float64)
        src_scores = np.zeros(N, dtype=np.float64)

        for k in range(5):
            tk = time.time()
            tr_df = df[df["id_outer_fold"] != k]
            va_mask = (df["id_outer_fold"] == k).to_numpy()
            va_scores, model_k = train_and_predict(tr_df, df[va_mask], w_ctc, encs, ctx.tok.sp, alias_fn, kw_cache, dev, epochs=a.epochs, seed=seed + k)
            outer_oof[va_mask] = va_scores
            torch.save({name: t.cpu() for name, t in model_k.state_dict().items()}, os.path.join(ckpt_dir, f"outer_fold_{k}_s{seed}.pt"))

            for j in range(5):
                if j == k:
                    continue
                in_tr = df[(df["id_outer_fold"] != k) & (df["id_outer_fold"] != j)]
                in_va_mask = (df["id_outer_fold"] == j).to_numpy()
                in_sc, _ = train_and_predict(in_tr, df[in_va_mask], w_ctc, encs, ctx.tok.sp, alias_fn, kw_cache, dev, epochs=a.epochs, seed=seed + 10 * k + j)
                inner_oof[k, in_va_mask] = in_sc
            print(f"  seed={seed} outer fold {k} done in {time.time()-tk:.1f}s", flush=True)

        tr_d1 = df[df["ref_source_corpus"].isin(["real_c", "synth_b"])]
        va_d1_mask = (df["ref_source_corpus"] == "real_a").to_numpy()
        src_scores[va_d1_mask], mdl_d1 = train_and_predict(tr_d1, df[va_d1_mask], w_ctc, encs, ctx.tok.sp, alias_fn, kw_cache, dev, epochs=a.epochs, seed=seed + 101)
        torch.save({name: t.cpu() for name, t in mdl_d1.state_dict().items()}, os.path.join(ckpt_dir, f"src_dir1_s{seed}.pt"))

        tr_d2 = df[df["ref_source_corpus"].isin(["real_a", "synth_b"])]
        va_d2_mask = (df["ref_source_corpus"] == "real_c").to_numpy()
        src_scores[va_d2_mask], mdl_d2 = train_and_predict(tr_d2, df[va_d2_mask], w_ctc, encs, ctx.tok.sp, alias_fn, kw_cache, dev, epochs=a.epochs, seed=seed + 102)
        torch.save({name: t.cpu() for name, t in mdl_d2.state_dict().items()}, os.path.join(ckpt_dir, f"src_dir2_s{seed}.pt"))

        src_inner_d1 = np.zeros(N, dtype=np.float64)
        tr_m1 = df["ref_source_corpus"].isin(["real_c", "synth_b"]).to_numpy()
        for jf in sorted(df.loc[tr_m1, "id_outer_fold"].unique()):
            itr = df[tr_m1 & (df["id_outer_fold"] != jf).to_numpy()]
            iva_m = tr_m1 & (df["id_outer_fold"] == jf).to_numpy()
            sc, _ = train_and_predict(itr, df[iva_m], w_ctc, encs, ctx.tok.sp, alias_fn, kw_cache, dev, epochs=a.epochs, seed=seed + 201 + int(jf))
            src_inner_d1[iva_m] = sc

        src_inner_d2 = np.zeros(N, dtype=np.float64)
        tr_m2 = df["ref_source_corpus"].isin(["real_a", "synth_b"]).to_numpy()
        for jf in sorted(df.loc[tr_m2, "id_outer_fold"].unique()):
            itr = df[tr_m2 & (df["id_outer_fold"] != jf).to_numpy()]
            iva_m = tr_m2 & (df["id_outer_fold"] == jf).to_numpy()
            sc, _ = train_and_predict(itr, df[iva_m], w_ctc, encs, ctx.tok.sp, alias_fn, kw_cache, dev, epochs=a.epochs, seed=seed + 221 + int(jf))
            src_inner_d2[iva_m] = sc

        npz_path = os.path.join(CACHE_OUT, f"c2_raw_scores_s{seed}.npz")
        np.savez(npz_path, outer_oof=outer_oof, inner_oof=inner_oof, src_scores=src_scores, src_inner_d1=src_inner_d1, src_inner_d2=src_inner_d2)
        seed_times[str(seed)] = round(time.time() - ts, 2)
        print(f"Saved {npz_path} in {seed_times[str(seed)]}s", flush=True)

    f0_df = df[df["id_outer_fold"] == 0]
    lat = measure_ens3_cpu_latency(ckpt_dir, w_ctc, f0_df, encs, ctx.tok.sp, alias_fn, kw_cache)
    lat["seed_gpu_elapsed_s"] = seed_times
    lat["total_elapsed_s"] = round(time.time() - t_all, 2)
    lat_path = os.path.join(CACHE_OUT, "c2_ens3_latency.json")
    with open(lat_path, "w", encoding="utf-8") as f:
        json.dump(lat, f, indent=2)
    print(f"Saved {lat_path}: {json.dumps(lat)}", flush=True)


if __name__ == "__main__":
    main()
