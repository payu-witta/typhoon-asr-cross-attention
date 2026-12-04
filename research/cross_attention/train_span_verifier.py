from __future__ import annotations
import argparse
import json
import os
import re
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (ROOT, os.path.join(ROOT, "boosting"), SCRIPT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from asr.cross_attn_verifier import SpanCrossAttentionVerifier, load_ctc_head_weights
from asr.pipeline import make_alias_fn
from asr.spelling_perturb import encode_kw_ids, perturb_positive_ids
from research import paths as _paths
from evaluate_oof import EvalContext, default_bench_dir

ACOUSTICS_DIR = str(_paths.ACOUSTICS_CACHE / "acoustics")
CACHE_OUT = str(_paths.CHECKPOINTS_DIR)
LAT_RE = re.compile(r"[A-Za-z]")


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_all_enc(utt_order: list[str]) -> dict[str, np.ndarray]:
    encs = {}
    for uid in utt_order:
        npz = np.load(os.path.join(ACOUSTICS_DIR, f"{uid}.npz"))
        encs[uid] = npz["enc"].astype(np.float32)
    return encs


def make_cached_alias_fn(ctx: EvalContext):
    from asr.translit import aliases as rule_aliases
    cache_path = os.path.join(CACHE_OUT, "alias_cache.json")
    os.makedirs(CACHE_OUT, exist_ok=True)
    cache = json.load(open(cache_path, encoding="utf-8")) if os.path.exists(cache_path) else {}
    base_fn = make_alias_fn("nn+rule")
    needed = set(str(k) for k in ctx.df_cand["id_keyword"].unique())
    added = 0
    for k in sorted(needed):
        if k not in cache:
            cache[k] = base_fn(k) if LAT_RE.search(k) else []
            added += 1
    if added > 0:
        tmp = f"{cache_path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False)
        os.replace(tmp, cache_path)
    def fn(k: str) -> list[str]:
        if k in cache:
            return cache[k]
        return rule_aliases(k)[:2] if LAT_RE.search(k) else []
    return fn


def build_kw_id_cache(ctx: EvalContext, alias_fn) -> dict[str, list[int]]:
    cache = {}
    for k in ctx.df_cand["id_keyword"].unique():
        ks = str(k)
        cache[ks] = encode_kw_ids(ks, ctx.tok.sp, alias_fn=alias_fn, max_len=48) or [0]
    return cache


def pad_2d_int(seqs: list[list[int]], pad_val: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    B = len(seqs)
    L = max(1, max(len(s) for s in seqs))
    arr = torch.full((B, L), pad_val, dtype=torch.long)
    mask = torch.zeros((B, L), dtype=torch.bool)
    for i, s in enumerate(seqs):
        if s:
            arr[i, :len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, :len(s)] = True
    return arr, mask


def build_span_batch(rows: list[dict], encs: dict[str, np.ndarray], sp, alias_fn, kw_cache: dict[str, list[int]], w: int = 4, jitter: int = 0, rng=None, perturb: bool = False):
    B = len(rows)
    spans, roles, kw_seqs, labels, weights = [], [], [], [], []
    for r in rows:
        enc = encs[r["uid"]]
        T = enc.shape[0]
        t0 = int(r["t0"])
        t1 = int(r["t1"])
        if jitter > 0 and rng is not None:
            dt0 = int(rng.integers(-jitter, jitter + 1))
            dt1 = int(rng.integers(-jitter, jitter + 1))
            t0 = max(0, min(T - 1, t0 + dt0))
            t1 = max(t0, min(T - 1, t1 + dt1))
        a = max(0, t0 - w)
        b = min(T, t1 + w + 1)
        sp_enc = enc[a:b]
        if sp_enc.shape[0] > 96:
            sp_enc = sp_enc[:96]
            b = a + 96
        rl = np.ones(b - a, dtype=np.int64)
        rl[:max(0, t0 - a)] = 0
        rl[min(b - a, t1 - a + 1):] = 2
        spans.append(sp_enc)
        roles.append(rl)
        if perturb and r["y"] > 0.5 and rng is not None and rng.random() < 0.5:
            kids = perturb_positive_ids(r["kw"], sp, rng, alias_fn=alias_fn, max_len=48) or [0]
        else:
            kids = kw_cache[r["kw"]]
        kw_seqs.append(kids)
        labels.append(float(r["y"]))
        weights.append(float(r["w"]))

    Lf = max(s.shape[0] for s in spans)
    enc_t = torch.zeros((B, Lf, 256), dtype=torch.float32)
    role_t = torch.ones((B, Lf), dtype=torch.long)
    enc_m = torch.zeros((B, Lf), dtype=torch.bool)
    for i, (s, rl) in enumerate(zip(spans, roles)):
        n = s.shape[0]
        enc_t[i, :n] = torch.from_numpy(s)
        role_t[i, :n] = torch.from_numpy(rl)
        enc_m[i, :n] = True
    kw_t, kw_m = pad_2d_int(kw_seqs)
    return enc_t, role_t, enc_m, kw_t, kw_m, torch.tensor(labels, dtype=torch.float32), torch.tensor(weights, dtype=torch.float32)


def make_rows_from_df(df_sub: pd.DataFrame) -> list[dict]:
    pos = df_sub[df_sub["ref_is_in_win"]]
    neg = df_sub[df_sub["ref_is_scored_distractor"]]
    rows = []
    for _, r in pos.iterrows():
        w_r = 3.0 if r["ref_split"] == "real" else 1.0
        rows.append({"uid": r["id_utt_id"], "kw": str(r["id_keyword"]), "t0": int(r["id_t0"]), "t1": int(r["id_t1"]), "y": 1.0, "w": w_r})
    for _, r in neg.iterrows():
        w_r = 2.0 if r["ref_split"] == "real" else 1.0
        rows.append({"uid": r["id_utt_id"], "kw": str(r["id_keyword"]), "t0": int(r["id_t0"]), "t1": int(r["id_t1"]), "y": 0.0, "w": w_r})
    return rows


def train_and_predict(train_df: pd.DataFrame, eval_df: pd.DataFrame, w_ctc: torch.Tensor, encs: dict[str, np.ndarray], sp, alias_fn, kw_cache: dict[str, list[int]], dev: torch.device, epochs: int = 16, seed: int = 2026):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    rows = make_rows_from_df(train_df)
    model = SpanCrossAttentionVerifier(w_ctc, d_enc=256, d_model=128, n_heads=4, max_span=96, max_kw=48).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-2)
    bs = 256
    steps = epochs * max(1, len(rows) // bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps))

    for _ in range(epochs):
        model.train()
        idx = rng.permutation(len(rows))
        for i in range(0, len(rows), bs):
            batch = [rows[j] for j in idx[i:i + bs]]
            enc_t, role_t, enc_m, kw_t, kw_m, y_t, w_t = build_span_batch(batch, encs, sp, alias_fn, kw_cache, w=4, jitter=1, rng=rng, perturb=True)
            logits = model(enc_t.to(dev), role_t.to(dev), enc_m.to(dev), kw_t.to(dev), kw_m.to(dev))
            y_sm = y_t.to(dev) * 0.96 + 0.02
            w_dev = w_t.to(dev)
            loss_v = F.binary_cross_entropy_with_logits(logits, y_sm, reduction="none")
            loss = (loss_v * w_dev).sum() / w_dev.sum().clamp(min=1.0)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

    model.eval()
    eval_rows = [{"uid": r["id_utt_id"], "kw": str(r["id_keyword"]), "t0": int(r["id_t0"]), "t1": int(r["id_t1"]), "y": 0.0, "w": 1.0} for _, r in eval_df.iterrows()]
    preds = []
    with torch.no_grad():
        for i in range(0, len(eval_rows), 256):
            batch = eval_rows[i:i + 256]
            enc_t, role_t, enc_m, kw_t, kw_m, _, _ = build_span_batch(batch, encs, sp, alias_fn, kw_cache, w=4, jitter=0, rng=None, perturb=False)
            logits = model(enc_t.to(dev), role_t.to(dev), enc_m.to(dev), kw_t.to(dev), kw_m.to(dev))
            preds.append(logits.cpu().numpy())
    return np.concatenate(preds, axis=0), model


def measure_latency(model: SpanCrossAttentionVerifier, eval_df: pd.DataFrame, encs: dict[str, np.ndarray], sp, alias_fn, kw_cache: dict[str, list[int]], dev: torch.device) -> dict:
    by_utt = {}
    for _, r in eval_df.iterrows():
        by_utt.setdefault(r["id_utt_id"], []).append({"uid": r["id_utt_id"], "kw": str(r["id_keyword"]), "t0": int(r["id_t0"]), "t1": int(r["id_t1"]), "y": 0.0, "w": 1.0})
    utt_batches = [build_span_batch(rows, encs, sp, alias_fn, kw_cache, w=4, jitter=0, rng=None, perturb=False)[:5] for rows in by_utt.values()]

    model_gpu = model.to(dev).eval()
    with torch.no_grad():
        for enc_t, role_t, enc_m, kw_t, kw_m in utt_batches[:5]:
            _ = model_gpu(enc_t.to(dev), role_t.to(dev), enc_m.to(dev), kw_t.to(dev), kw_m.to(dev))
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for enc_t, role_t, enc_m, kw_t, kw_m in utt_batches:
            _ = model_gpu(enc_t.to(dev), role_t.to(dev), enc_m.to(dev), kw_t.to(dev), kw_m.to(dev))
        if dev.type == "cuda":
            torch.cuda.synchronize()
        gpu_ms = 1000.0 * (time.time() - t0) / max(1, len(utt_batches))

    model_cpu = model.cpu().eval()
    with torch.no_grad():
        t0 = time.time()
        for enc_t, role_t, enc_m, kw_t, kw_m in utt_batches:
            _ = model_cpu(enc_t, role_t, enc_m, kw_t, kw_m)
        cpu_ms = 1000.0 * (time.time() - t0) / max(1, len(utt_batches))
    return {
        "n_utts_with_cands": len(utt_batches),
        "n_cands": len(eval_df),
        "gpu_ms_per_utt": round(gpu_ms, 3),
        "cpu_ms_per_utt": round(cpu_ms, 3),
        "trainable_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--src-inner-only", action="store_true")
    a = ap.parse_args()

    os.makedirs(CACHE_OUT, exist_ok=True)
    ckpt_dir = os.path.join(CACHE_OUT, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", dev, flush=True)
    t_start = time.time()

    bench_dir = default_bench_dir()
    ctx = EvalContext(bench_dir)
    df = ctx.df_cand
    encs = load_all_enc(ctx.utt_order)
    w_ctc, _ = load_ctc_head_weights()
    alias_fn = make_cached_alias_fn(ctx)
    kw_cache = build_kw_id_cache(ctx, alias_fn)

    N = len(df)
    if a.src_inner_only:
        npz_path = os.path.join(CACHE_OUT, "c2_cv5_raw_scores.npz")
        old = dict(np.load(npz_path))
        for tag, tr_srcs, s_off in [("src_inner_d1", ["real_c", "synth_b"], 200), ("src_inner_d2", ["real_a", "synth_b"], 300)]:
            arr = np.zeros(N, dtype=np.float64)
            tr_m = df["ref_source_corpus"].isin(tr_srcs).to_numpy()
            df_tr = df[tr_m]
            for jf in sorted(df_tr["id_outer_fold"].unique()):
                itr = df_tr[df_tr["id_outer_fold"] != jf]
                iva_m = tr_m & (df["id_outer_fold"] == jf).to_numpy()
                sc, _ = train_and_predict(itr, df[iva_m], w_ctc, encs, ctx.tok.sp, alias_fn, kw_cache, dev, epochs=a.epochs, seed=a.seed + s_off + int(jf))
                arr[iva_m] = sc
            old[tag] = arr
            print(f"Computed {tag} in {time.time()-t_start:.1f}s", flush=True)
        np.savez(npz_path, **old)
        print(f"Updated {npz_path} with src_inner_d1/d2 in {time.time()-t_start:.1f}s", flush=True)
        return

    outer_oof = np.zeros(N, dtype=np.float64)
    inner_oof = np.zeros((5, N), dtype=np.float64)
    latency_stats = None

    for k in range(5):
        tk = time.time()
        tr_df = df[df["id_outer_fold"] != k]
        va_mask = (df["id_outer_fold"] == k).to_numpy()
        va_df = df[va_mask]
        va_scores, model_k = train_and_predict(tr_df, va_df, w_ctc, encs, ctx.tok.sp, alias_fn, kw_cache, dev, epochs=a.epochs, seed=a.seed + k)
        outer_oof[va_mask] = va_scores
        torch.save({name: t.cpu() for name, t in model_k.state_dict().items()}, os.path.join(ckpt_dir, f"outer_fold_{k}.pt"))
        if k == 0:
            latency_stats = measure_latency(model_k, va_df, encs, ctx.tok.sp, alias_fn, kw_cache, dev)

        for j in range(5):
            if j == k:
                continue
            in_tr = df[(df["id_outer_fold"] != k) & (df["id_outer_fold"] != j)]
            in_va_mask = (df["id_outer_fold"] == j).to_numpy()
            in_va = df[in_va_mask]
            in_sc, _ = train_and_predict(in_tr, in_va, w_ctc, encs, ctx.tok.sp, alias_fn, kw_cache, dev, epochs=a.epochs, seed=a.seed + 10 * k + j)
            inner_oof[k, in_va_mask] = in_sc
        print(f"Outer fold {k} done in {time.time()-tk:.1f}s", flush=True)

    tsrc = time.time()
    src_scores = np.zeros(N, dtype=np.float64)
    tr_d1 = df[df["ref_source_corpus"].isin(["real_c", "synth_b"])]
    va_d1_mask = (df["ref_source_corpus"] == "real_a").to_numpy()
    src_scores[va_d1_mask], mdl_d1 = train_and_predict(tr_d1, df[va_d1_mask], w_ctc, encs, ctx.tok.sp, alias_fn, kw_cache, dev, epochs=a.epochs, seed=a.seed + 101)
    torch.save({name: t.cpu() for name, t in mdl_d1.state_dict().items()}, os.path.join(ckpt_dir, "src_dir1.pt"))

    tr_d2 = df[df["ref_source_corpus"].isin(["real_a", "synth_b"])]
    va_d2_mask = (df["ref_source_corpus"] == "real_c").to_numpy()
    src_scores[va_d2_mask], mdl_d2 = train_and_predict(tr_d2, df[va_d2_mask], w_ctc, encs, ctx.tok.sp, alias_fn, kw_cache, dev, epochs=a.epochs, seed=a.seed + 102)
    torch.save({name: t.cpu() for name, t in mdl_d2.state_dict().items()}, os.path.join(ckpt_dir, "src_dir2.pt"))
    print(f"Source-held-out done in {time.time()-tsrc:.1f}s", flush=True)

    f0_tr = df[df["id_outer_fold"] != 0]
    f0_va_mask = (df["id_outer_fold"] == 0).to_numpy()
    f0_va = df[f0_va_mask]
    fold0_seed2027_scores, _ = train_and_predict(f0_tr, f0_va, w_ctc, encs, ctx.tok.sp, alias_fn, kw_cache, dev, epochs=a.epochs, seed=2027)
    s2026 = outer_oof[f0_va_mask]
    s2027 = fold0_seed2027_scores
    corr_pearson = float(np.corrcoef(s2026, s2027)[0, 1])
    print(f"Fold 0 seed=2026 vs 2027 pearson_r={corr_pearson:.4f}", flush=True)

    npz_path = os.path.join(CACHE_OUT, "c2_cv5_raw_scores.npz")
    np.savez(npz_path, outer_oof=outer_oof, inner_oof=inner_oof, src_scores=src_scores, fold0_seed2027_scores=fold0_seed2027_scores)
    lat_path = os.path.join(CACHE_OUT, "c2_latency_stats.json")
    with open(lat_path, "w", encoding="utf-8") as f:
        json.dump({"latency": latency_stats, "fold0_seed2026_vs_2027_pearson": corr_pearson, "total_gpu_elapsed_s": round(time.time() - t_start, 2)}, f, indent=2)
    print(f"Saved {npz_path} and {lat_path} in {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
