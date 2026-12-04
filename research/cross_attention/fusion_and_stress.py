from __future__ import annotations
import gzip
import json
import math
import os
import re
import sys
import time
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (ROOT, os.path.join(ROOT, "boosting"), SCRIPT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from asr.cross_attn_verifier import SpanCrossAttentionVerifier, load_ctc_head_weights
from asr.spelling_perturb import encode_kw_ids
from research import paths as _paths
from evaluate_oof import (
    EvalContext,
    aggregate_fast_subset,
    atomic_write_bytes,
    candidate_ranking_curve,
    default_bench_dir,
    evaluate_oof_predictions,
    sha256_file
)
from eval_single_seed import (
    fit_v5_c2_combiner,
    score_v5_c2_combiner,
    select_inner_thresholds,
    select_v5_c2_hyperparams_inner
)
from train_span_verifier import make_cached_alias_fn

ACOUSTICS_DIR = str(_paths.ACOUSTICS_CACHE / "acoustics")
CACHE_OUT = str(_paths.CHECKPOINTS_DIR)
SHARED_DIR = str(_paths.ARTIFACTS_DIR)
SPLITS_DIR = str(_paths.SPLITS_DIR)
WORKERS_OUT = str(_paths.ARTIFACTS_DIR / "cross_attention")
HYP_ROOT = os.path.join(WORKERS_OUT, "headline_hyps")
TRACE_ROOT = str(_paths.SECONDARY_TRACES_DIR)
LAT_RE = re.compile(r"[A-Za-z]")


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def clip_logit(z: np.ndarray, bound: float = 20.0) -> np.ndarray:
    return np.clip(np.asarray(z, dtype=np.float64), -bound, bound)


def np_shrink_budget(b_real: int, b_ov: int, scale: float = 0.5) -> tuple[int, int]:
    sr = int(math.floor(scale * math.sqrt(max(1, b_real)))) if scale > 0 else 0
    so = int(math.floor(scale * math.sqrt(max(1, b_ov)))) if scale > 0 else 0
    return max(0, b_real - sr), max(0, b_ov - so)


def get_fext_clean_cols(df: pd.DataFrame) -> list[str]:
    forbidden = ("ref_", "split", "source_corpus", "domain", "entity_free", "utt_id", "wav", "sample_rate")
    cols = []
    for c in df.columns:
        if not c.startswith("feat_") or c in ("feat_v5_p", "feat_cohort_n_spots_valid"):
            continue
        if any(t in c for t in forbidden):
            raise ValueError(f"forbidden column: {c}")
        cols.append(c)
    return cols


def build_b3_inv_matrix(df: pd.DataFrame, z_c2: np.ndarray) -> np.ndarray:
    is_lat = df["feat_is_latin"].to_numpy(dtype=np.float64)
    K = np.maximum(1.0, df["feat_K"].to_numpy(dtype=np.float64))
    has_via = df["feat_has_via"].to_numpy(dtype=np.float64)
    nchg = df["feat_nchg"].to_numpy(dtype=np.float64)
    len_nk = np.maximum(1.0, df["feat_v5_41"].to_numpy(dtype=np.float64))
    dur = np.maximum(1.0, df["feat_v5_35"].to_numpy(dtype=np.float64))
    has_ov = df["feat_has_ov"].to_numpy(dtype=np.float64)
    s_ov_gap = np.where(has_ov > 0.5, np.clip(df["feat_score"].to_numpy(dtype=np.float64) - df["feat_s_ov"].to_numpy(dtype=np.float64), -5.0, 10.0), 0.0)
    ov_zm = np.where(has_ov > 0.5, np.clip(df["feat_ov_z_margin"].to_numpy(dtype=np.float64), -10.0, 20.0), 0.0)

    return np.column_stack([
        is_lat,
        np.log1p(K),
        (K <= 4.0).astype(np.float64),
        has_via,
        (nchg == 0.0).astype(np.float64),
        np.clip(nchg / len_nk, 0.0, 3.0),
        df["feat_span_ctc_entropy_mean"].to_numpy(dtype=np.float64),
        df["feat_span_ctc_entropy_min"].to_numpy(dtype=np.float64),
        df["feat_span_top2_margin_mean"].to_numpy(dtype=np.float64),
        df["feat_span_top2_margin_min"].to_numpy(dtype=np.float64),
        df["feat_span_nonblank_prob_mean"].to_numpy(dtype=np.float64),
        df["feat_utt_ctc_entropy_mean"].to_numpy(dtype=np.float64),
        df["feat_utt_blank_frac"].to_numpy(dtype=np.float64),
        df["feat_span_entropy_vs_utt"].to_numpy(dtype=np.float64),
        np.log1p(dur),
        np.clip(dur / K, 0.0, 3.0),
        df["feat_score"].to_numpy(dtype=np.float64),
        df["feat_min"].to_numpy(dtype=np.float64),
        np.clip(df["feat_dtdt"].to_numpy(dtype=np.float64) / K, -25.0, 5.0),
        np.clip(df["feat_dctc"].to_numpy(dtype=np.float64) / K, -25.0, 5.0),
        df["feat_v5_51"].to_numpy(dtype=np.float64),
        df["feat_v5_52"].to_numpy(dtype=np.float64),
        np.clip(df["feat_v5_54"].to_numpy(dtype=np.float64), -12.0, 2.0),
        has_ov,
        df["feat_ov_max_p"].to_numpy(dtype=np.float64),
        s_ov_gap,
        ov_zm,
        z_c2
    ])


def fit_additive_llr(z: np.ndarray, X_raw: np.ndarray, y: np.ndarray, w: np.ndarray, reg_b: float = 2.0, fa_neg_mask: np.ndarray | None = None, neg_upweight: float = 2.0, top_push_weight: float = 0.5, top_push_tau: float = 1.0) -> dict:
    z_mu = float(np.average(z, weights=w))
    z_sd = float(max(1.0, math.sqrt(np.average((z - z_mu) ** 2, weights=w))))
    zn = (z - z_mu) / z_sd

    ws = w / max(1e-12, float(w.sum()))
    sc_mu = (X_raw * ws[:, None]).sum(axis=0)
    sc_sd = np.sqrt(((X_raw - sc_mu) ** 2 * ws[:, None]).sum(axis=0))
    sc_sd = np.where(sc_sd < 1e-6, 1.0, sc_sd)
    Phi = np.clip((X_raw - sc_mu) / sc_sd, -8.0, 8.0)
    d = Phi.shape[1]

    w_eff = w.copy()
    if fa_neg_mask is not None and neg_upweight != 1.0:
        w_eff = np.where((y < 0.5) & fa_neg_mask, w_eff * neg_upweight, w_eff)
    wn = w_eff / max(1e-12, float(w_eff.mean()))

    th0 = np.zeros(2 + d, dtype=np.float64)
    th0[0] = math.log(max(0.1, z_sd))
    pos_idx = np.where(y > 0.5)[0]
    neg_idx = np.where((y < 0.5) & fa_neg_mask)[0] if fa_neg_mask is not None else np.where(y < 0.5)[0]
    if top_push_weight > 0.0 and len(neg_idx) > 600:
        neg_idx = neg_idx[np.argsort(-z[neg_idx])[:600]]
    n_samples = len(y)

    def loss_and_grad(th):
        a0, b0, wb = th[0], th[1], th[2:]
        th_u = np.tanh(0.5 * a0)
        a = np.exp(2.0 * th_u)
        logit = a * zn + b0 + Phi @ wb
        nll = np.sum(wn * (np.logaddexp(0.0, logit) - y * logit)) / n_samples
        p = sigmoid(logit)
        d_logit = wn * (p - y) / n_samples
        loss = nll + 0.5 * reg_b * float(np.sum(wb ** 2)) / n_samples

        if top_push_weight > 0.0 and len(pos_idx) > 0 and len(neg_idx) > 0:
            zp = logit[pos_idx][:, None]
            zneg = logit[neg_idx][None, :]
            diff = (zneg - zp) / top_push_tau
            w_pair = wn[pos_idx][:, None] * wn[neg_idx][None, :]
            w_pair_sum = max(1e-12, float(w_pair.sum()))
            loss += top_push_weight * float(np.sum(w_pair * np.logaddexp(0.0, diff))) / w_pair_sum
            sig_d = sigmoid(diff) * (w_pair / (w_pair_sum * top_push_tau)) * top_push_weight
            np.add.at(d_logit, pos_idx, -sig_d.sum(axis=1))
            np.add.at(d_logit, neg_idx, sig_d.sum(axis=0))

        g_b0 = float(np.sum(d_logit))
        g_wb = Phi.T @ d_logit + (reg_b / n_samples) * wb
        g_a0 = float(np.sum(d_logit * (a * zn) * (1.0 - th_u ** 2)))
        return float(loss), np.concatenate([[g_a0, g_b0], g_wb])

    res = minimize(loss_and_grad, th0, jac=True, method="L-BFGS-B", options={"maxiter": 400, "ftol": 1e-12, "gtol": 1e-8})
    return {
        "z_mu": z_mu, "z_sd": z_sd, "sc_mu": sc_mu, "sc_sd": sc_sd,
        "a0": float(res.x[0]), "b0": float(res.x[1]), "wb": res.x[2:], "n_params": len(res.x)
    }


def predict_additive_llr(mdl: dict, z: np.ndarray, X_raw: np.ndarray) -> np.ndarray:
    zn = (z - mdl["z_mu"]) / mdl["z_sd"]
    Phi = np.clip((X_raw - mdl["sc_mu"]) / mdl["sc_sd"], -8.0, 8.0)
    a = math.exp(2.0 * math.tanh(0.5 * mdl["a0"]))
    return clip_logit(a * zn + mdl["b0"] + Phi @ mdl["wb"])


def select_threshold_1d(df_inner: pd.DataFrame, inner_scores: np.ndarray, ctx: EvalContext, budget_real: int, budget_ov: int) -> tuple[float, dict]:
    inner_folds = set(df_inner["id_outer_fold"].unique())
    all_inner_uids = [u for u in ctx.utt_order if ctx.utt_meta[u]["fold"] in inner_folds]
    is_neg = (~df_inner["ref_is_gold_listed"].to_numpy(dtype=bool)) & df_inner["ref_is_scored_distractor"].to_numpy(dtype=bool)
    neg_s = np.sort(inner_scores[is_neg])[::-1]
    pts = set()
    if len(neg_s):
        hi = float(max(inner_scores.max() + 1e-4, neg_s[0] + 1e-4))
        pts.add(hi)
        for idx in range(min(50, len(neg_s))):
            pts.add(float(neg_s[idx]) - 1e-5)
    for q in np.linspace(0.5, 0.99, 20):
        pts.add(float(np.quantile(inner_scores, q)))
    grid = sorted(pts, reverse=True)

    by_utt = {}
    kws = df_inner["id_keyword"].astype(str).tolist()
    t0s = df_inner["id_t0"].to_numpy(dtype=int)
    t1s = df_inner["id_t1"].to_numpy(dtype=int)
    for i, uid in enumerate(df_inner["id_utt_id"].tolist()):
        by_utt.setdefault(uid, []).append((float(inner_scores[i]), kws[i], int(t0s[i]), int(t1s[i])))
    for uid in by_utt:
        by_utt[uid].sort(key=lambda x: -x[0])

    count_cache = {}
    best = None
    best_th = 0.0
    for th in grid:
        rh = rf = oh = of = 0
        for uid in all_inner_uids:
            cands = by_utt.get(uid)
            if not cands:
                c = ctx.fast_utt_counts(uid, ctx.utt_meta[uid]["base_text"])
            else:
                passed = [x for x in cands if x[0] >= th]
                if not passed:
                    c = ctx.fast_utt_counts(uid, ctx.utt_meta[uid]["base_text"])
                else:
                    taken = []
                    for sc, kw, t0, t1 in passed:
                        if all(t1 < tt0 or t0 > tt1 for _, tt0, tt1, _ in taken):
                            taken.append((kw, t0, t1, sc))
                    acc = sorted(taken, key=lambda x: x[1])
                    key = (uid, tuple((k, t0, t1) for k, t0, t1, _ in acc))
                    c = count_cache.get(key)
                    if c is None:
                        b_list = [{"keyword": k, "p": float(sigmoid(np.array([sc]))[0]), "t0": t0, "t1": t1} for k, t0, t1, sc in acc]
                        hyp = ctx.transplant_cached(uid, b_list)
                        c = ctx.fast_utt_counts(uid, hyp)
                        count_cache[key] = c
            oh += c["gold_hits"]
            of += c["fa"]
            if ctx.utt_meta[uid]["split"] == "real":
                rh += c["gold_hits"]
                rf += c["fa"]
        if rf <= budget_real and of <= budget_ov:
            key_m = (rh, oh, -of, -rf, th)
            if best is None or key_m > best[0]:
                best = (key_m, {"real_hits": rh, "real_fa": rf, "overall_hits": oh, "overall_fa": of})
                best_th = float(th)
        if rf > budget_real + 8 and of > budget_ov + 12 and best is not None:
            break
    if best is None:
        return 0.0, {"real_hits": 0, "real_fa": 0, "overall_hits": 0, "overall_fa": 0}
    return best_th, best[1]


def save_headline_method(name: str, df_pred: pd.DataFrame, fold_models: dict, ctx: EvalContext, ref_map: dict, extra: dict | None = None) -> dict:
    run_dir = os.path.join(HYP_ROOT, name)
    os.makedirs(run_dir, exist_ok=True)
    hyp_path = os.path.join(run_dir, "bias@50.jsonl")
    pred_path = os.path.join(run_dir, "oof_preds.parquet")
    rep_path = os.path.join(run_dir, "eval_report.json")
    df_pred.to_parquet(pred_path, index=False)
    rep, _ = evaluate_oof_predictions(df_pred, ctx, out_hyps_path=hyp_path, ref_hyps_map=ref_map, include_norm_cer=True)
    rep["method"] = name
    rep["oof_preds_sha256"] = sha256_file(pred_path)
    rep["hyps_sha256"] = sha256_file(hyp_path)
    if extra:
        rep.update(extra)
    atomic_write_bytes(rep_path, (json.dumps(rep, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    rl = rep["metrics"]["slices"]["real"]
    ov = rep["metrics"]["slices"]["overall"]
    pt = rep["pauc"]["transcript_sweep"]["real"]["pauc"]
    print(f"[{name:24s}] real={rl['counts']['gold'][0]}/{rl['counts']['gold'][1]} ({100*rl['entity_recall']:.2f}%) FA={rl['counts']['fired'][0]} | ov={ov['counts']['gold'][0]}/{ov['counts']['gold'][1]} FA={ov['counts']['fired'][0]} CER={100*ov['cer']:.2f}% | tr_pAUC={pt['pauc@0.001']:.4f}", flush=True)
    return rep


def compute_acoustic_frame_stats(lp: np.ndarray, emit: list, blank_id: int) -> dict:
    lp = np.asarray(lp, dtype=np.float32)
    T = int(lp.shape[0])
    p = np.exp(lp)
    safe_lp = np.where(np.isfinite(lp) & (lp > -50.0), lp, 0.0)
    ent = -np.sum(p * safe_lp, axis=1)
    top2 = np.partition(lp, -2, axis=1)
    margin = top2[:, -1] - top2[:, -2]
    max_lp = lp.max(axis=1)
    blank_argmax = (lp.argmax(axis=1) == blank_id)
    nonblank_prob = np.clip(1.0 - np.exp(lp[:, blank_id]), 0.0, 1.0)
    utt_feats = {
        "feat_utt_T": float(T),
        "feat_utt_ctc_entropy_mean": float(ent.mean()),
        "feat_utt_ctc_entropy_std": float(ent.std()),
        "feat_utt_max_lp_mean": float(max_lp.mean()),
        "feat_utt_blank_frac": float(blank_argmax.mean()),
        "feat_utt_nonblank_rate": float(len(emit) / max(1, T))
    }
    return {"T": T, "ent": ent, "margin": margin, "max_lp": max_lp, "nonblank_prob": nonblank_prob, "utt": utt_feats}


def compute_candidate_acoustic_features(ac: dict, t0: int, t1: int) -> dict:
    T = ac["T"]
    a = max(0, min(T - 1, int(t0)))
    b = max(a, min(T - 1, int(t1)))
    sp = slice(a, b + 1)
    ent_sp = ac["ent"][sp]
    mar_sp = ac["margin"][sp]
    nb_sp = ac["nonblank_prob"][sp]
    mlp_sp = ac["max_lp"][sp]
    ent_mean = float(ent_sp.mean())
    mlp_mean = float(mlp_sp.mean())
    rel_pos = 0.5 * (a + b) / (T - 1) if T > 1 else 0.0
    rel_dur = (b - a + 1) / max(1, T)
    return {
        "feat_span_ctc_entropy_mean": ent_mean,
        "feat_span_ctc_entropy_max": float(ent_sp.max()),
        "feat_span_ctc_entropy_min": float(ent_sp.min()),
        "feat_span_top2_margin_mean": float(mar_sp.mean()),
        "feat_span_top2_margin_min": float(mar_sp.min()),
        "feat_span_nonblank_prob_mean": float(nb_sp.mean()),
        **ac["utt"],
        "feat_span_rel_pos": float(rel_pos),
        "feat_span_rel_dur": float(rel_dur),
        "feat_span_entropy_vs_utt": ent_mean - ac["utt"]["feat_utt_ctc_entropy_mean"],
        "feat_span_maxlp_vs_utt": mlp_mean - ac["utt"]["feat_utt_max_lp_mean"]
    }


def compute_cohort_features(c: dict, loose_eval: list[dict], valid_spot_scores: list[float], p_ranks: list[int], idx: int) -> dict:
    n_loose = len(loose_eval)
    scores_s = np.array([float(x["score"]) for x in loose_eval], dtype=float)
    zs = np.array([float(x["raw_logit"]) for x in loose_eval], dtype=float)
    s_mean, s_std, s_max = float(scores_s.mean()), float(scores_s.std()), float(scores_s.max())
    z_mean, z_std, z_max = float(zs.mean()), float(zs.std()), float(zs.max())
    sc, zc = float(c["score"]), float(c["raw_logit"])
    s_z = (sc - s_mean) / s_std if s_std > 1e-8 else 0.0
    z_z = (zc - z_mean) / z_std if z_std > 1e-8 else 0.0

    t0, t1 = int(c["t0"]), int(c["t1"])
    ov = [x for j, x in enumerate(loose_eval) if j != idx and not (int(x["t1"]) < t0 or int(x["t0"]) > t1)]
    has_ov = 1 if ov else 0
    ov_max_p = max((float(x["p"]) for x in ov), default=0.0)
    ov_max_z = max((float(x["raw_logit"]) for x in ov), default=-20.0)
    ov_z_margin = zc - ov_max_z
    ov_strong = sum(1 for x in ov if float(x["score"]) >= -1.8)
    ov_weak = sum(1 for x in ov if float(x["score"]) < -1.8)
    ov_p_ge_015 = sum(1 for x in ov if float(x["p"]) >= 0.15)
    if valid_spot_scores:
        sp_arr = np.array(valid_spot_scores, dtype=float)
        sp_med = float(np.median(sp_arr))
        sp_p90 = float(np.percentile(sp_arr, 90))
    else:
        sp_med = sc
        sp_p90 = sc
    return {
        "feat_cohort_n_loose": int(n_loose),
        "feat_cohort_n_spots_valid": int(len(valid_spot_scores)),
        "feat_cohort_s_mean": s_mean,
        "feat_cohort_s_std": s_std,
        "feat_cohort_s_max": s_max,
        "feat_cohort_s_z": float(s_z),
        "feat_cohort_s_gap_best": float(sc - s_max),
        "feat_cohort_z_mean": z_mean,
        "feat_cohort_z_std": z_std,
        "feat_cohort_z_max": z_max,
        "feat_cohort_z_z": float(z_z),
        "feat_cohort_z_gap_best": float(zc - z_max),
        "feat_cohort_p_rank": int(p_ranks[idx]),
        "feat_has_ov": int(has_ov),
        "feat_ov_max_p": float(ov_max_p),
        "feat_ov_max_z": float(ov_max_z),
        "feat_ov_z_margin": float(ov_z_margin),
        "feat_ov_strong_count": int(ov_strong),
        "feat_ov_weak_count": int(ov_weak),
        "feat_ov_p_ge_015_count": int(ov_p_ge_015),
        "feat_spot_s_median": sp_med,
        "feat_spot_s_p90": sp_p90,
        "feat_spot_s_minus_p90": float(sc - sp_p90)
    }


def score_c2_from_checkpoints(df_sec: pd.DataFrame, w_ctc: torch.Tensor, ctx: EvalContext, alias_fn) -> np.ndarray:
    ckpt_dir = os.path.join(CACHE_OUT, "checkpoints")
    encs = {}
    for uid in df_sec["id_utt_id"].unique():
        encs[uid] = np.load(os.path.join(ACOUSTICS_DIR, f"{uid}.npz"))["enc"].astype(np.float32)

    kw_cache = {}
    for k in df_sec["id_keyword"].unique():
        ks = str(k)
        kw_cache[ks] = encode_kw_ids(ks, ctx.tok.sp, alias_fn=alias_fn, max_len=48) or [0]

    scores = np.zeros(len(df_sec), dtype=np.float64)
    for k in range(5):
        m_k = (df_sec["id_outer_fold"] == k).to_numpy()
        if not m_k.any():
            continue
        model = SpanCrossAttentionVerifier(w_ctc, d_enc=256, d_model=128, n_heads=4, max_span=96, max_kw=48)
        sd = torch.load(os.path.join(ckpt_dir, f"outer_fold_{k}.pt"), map_location="cpu")
        model.load_state_dict(sd)
        model.eval()
        sub = df_sec[m_k]
        idxs = np.where(m_k)[0]
        preds = []
        with torch.no_grad():
            for i in range(0, len(sub), 128):
                chunk = sub.iloc[i:i + 128]
                B = len(chunk)
                spans, roles, kw_seqs = [], [], []
                for _, r in chunk.iterrows():
                    enc = encs[r["id_utt_id"]]
                    T = enc.shape[0]
                    t0, t1 = int(r["id_t0"]), int(r["id_t1"])
                    a, b = max(0, t0 - 4), min(T, t1 + 5)
                    sp_e = enc[a:b]
                    if sp_e.shape[0] > 96:
                        sp_e = sp_e[:96]
                        b = a + 96
                    rl = np.ones(b - a, dtype=np.int64)
                    rl[:max(0, t0 - a)] = 0
                    rl[min(b - a, t1 - a + 1):] = 2
                    spans.append(sp_e)
                    roles.append(rl)
                    kw_seqs.append(kw_cache[str(r["id_keyword"])])
                Lf = max(s.shape[0] for s in spans)
                Lk = max(len(s) for s in kw_seqs)
                enc_t = torch.zeros((B, Lf, 256), dtype=torch.float32)
                role_t = torch.ones((B, Lf), dtype=torch.long)
                enc_m = torch.zeros((B, Lf), dtype=torch.bool)
                kw_t = torch.zeros((B, Lk), dtype=torch.long)
                kw_m = torch.zeros((B, Lk), dtype=torch.bool)
                for j, (s, rl, ks) in enumerate(zip(spans, roles, kw_seqs)):
                    enc_t[j, :s.shape[0]] = torch.from_numpy(s)
                    role_t[j, :s.shape[0]] = torch.from_numpy(rl)
                    enc_m[j, :s.shape[0]] = True
                    kw_t[j, :len(ks)] = torch.tensor(ks, dtype=torch.long)
                    kw_m[j, :len(ks)] = True
                logits = model(enc_t, role_t, enc_m, kw_t, kw_m)
                preds.append(logits.numpy())
        scores[idxs] = np.concatenate(preds, axis=0)
    return scores


def build_secondary_cand_df(trace_files: list[str], manifest_path: str, ctx: EvalContext) -> tuple[pd.DataFrame, dict]:
    mf = json.load(open(manifest_path, encoding="utf-8"))["utt_assignments"]
    traces = {}
    for tf in trace_files:
        with open(tf, encoding="utf-8") as f:
            for l in f:
                if l.strip():
                    r = json.loads(l)
                    traces[r["utt_id"]] = r

    rows = []
    for uid in ctx.utt_order:
        if uid not in traces:
            continue
        tr = traces[uid]
        le = tr.get("loose_eval", [])
        if not le:
            continue
        ac_npz = np.load(os.path.join(ACOUSTICS_DIR, f"{uid}.npz"))
        emit = [(int(fr), str(pc)) for fr, pc in tr["emit"]]
        ac = compute_acoustic_frame_stats(ac_npz["lp"], emit, ctx.tok.blank)
        valid_spot_scores = [float(sp["score"]) for sp in tr.get("spots", []) if sp.get("score") is not None and sp.get("gate") != "uncompiled"]
        p_order = sorted(range(len(le)), key=lambda j: -float(le[j]["p"]))
        p_ranks = [0] * len(le)
        for rk, j in enumerate(p_order, start=1):
            p_ranks[j] = rk
        fold = int(mf[uid]["fold"])
        for c_idx, c in enumerate(le):
            f55 = c["features_55"]
            f55_dict = {f"feat_v5_{k:02d}": float(f55[k]) for k in range(55)}
            ac_feats = compute_candidate_acoustic_features(ac, int(c["t0"]), int(c["t1"]))
            coh_feats = compute_cohort_features(c, le, valid_spot_scores, p_ranks, c_idx)
            rows.append({
                "id_utt_id": uid,
                "id_cand_idx": int(c_idx),
                "id_keyword": str(c["keyword"]),
                "id_t0": int(c["t0"]),
                "id_t1": int(c["t1"]),
                "id_outer_fold": fold,
                "feat_v5_raw_logit": float(c["raw_logit"]),
                "feat_v5_p": float(c["p"]),
                **f55_dict,
                "feat_is_latin": int(bool(c["is_latin"])),
                "feat_K": int(c["K"]),
                "feat_has_via": int(bool(c.get("via"))),
                "feat_score": float(c["score"]),
                "feat_min": float(c["min"]),
                "feat_nchg": int(c["nchg"]),
                "feat_dtdt": float(c["dtdt"]),
                "feat_dctc": float(c["dctc"]),
                "feat_ov_count": int(c["ov_count"]),
                "feat_s_ov": float(c["s_ov"]),
                "feat_rank": int(c["rank"]),
                "feat_n_rows": int(c["n_rows"]),
                **ac_feats,
                **coh_feats
            })
    return pd.DataFrame(rows), traces


def eval_secondary_condition(cond: str, trace_files: list[str], ctx: EvalContext, w_ctc: torch.Tensor, alias_fn, method_specs: dict) -> dict:
    manifest_path = os.path.join(SPLITS_DIR, "cv5_manifest.json")
    df_sec, traces = build_secondary_cand_df(trace_files, manifest_path, ctx)
    real_uids = [u for u in ctx.utt_order if u in traces]
    c2_sec = score_c2_from_checkpoints(df_sec, w_ctc, ctx, alias_fn)

    lists_sec = {}
    with gzip.open(ctx.lists_path, "rt", encoding="utf-8") as f:
        for l in f:
            if l.strip():
                r = json.loads(l)
                if r["condition"] == cond and r["utt_id"] in traces:
                    lists_sec[r["utt_id"]] = r

    def eval_scores(sec_scores: np.ndarray, sec_th_t: np.ndarray, sec_th_l: np.ndarray) -> dict:
        by_u = {}
        for i, u in enumerate(df_sec["id_utt_id"].tolist()):
            by_u.setdefault(u, []).append(i)
        kws = df_sec["id_keyword"].tolist()
        t0s = df_sec["id_t0"].to_numpy(dtype=int)
        t1s = df_sec["id_t1"].to_numpy(dtype=int)
        is_lat = df_sec["feat_is_latin"].to_numpy(dtype=int)

        sc_list = []
        for u in real_uids:
            tr = traces[u]
            idxs = by_u.get(u, [])
            if not idxs:
                hyp = tr["base"]
            else:
                passed = [
                    {"keyword": kws[i], "p": float(sec_scores[i]), "t0": int(t0s[i]), "t1": int(t1s[i])}
                    for i in idxs
                    if sec_scores[i] >= (sec_th_l[i] if is_lat[i] else sec_th_t[i])
                ]
                if not passed:
                    hyp = tr["base"]
                else:
                    taken = []
                    for c in sorted(passed, key=lambda x: -x["p"]):
                        if all(c["t1"] < t["t0"] or c["t0"] > t["t1"] for t in taken):
                            taken.append(c)
                    acc = sorted(taken, key=lambda x: x["t0"])
                    emit = [(int(fr), str(pc)) for fr, pc in tr["emit"]]
                    b_list = [{"keyword": a["keyword"], "score": round(a["p"], 3), "t0": a["t0"], "t1": a["t1"]} for a in acc]
                    hyp = ctx.transplant(ctx.tok, emit, b_list, tr["base"], snap=2, variants=ctx.variants)
            ann = ctx.utts[u]
            lr = lists_sec.get(u) or {}
            gl = lr.get("gold_listed") or {}
            entries = lr.get("entries") or []
            gold = [ctx.sc_metrics.Entity(forms=ctx.sc_score.entity_forms(e), listed_form=gl.get(e["span_text"])) for e in ann["entities"]]
            listed_set = set(entries)
            bias = list(gold) if cond.startswith("bias") else []
            gold_vals = set(gl.values())
            bias += [ctx.sc_metrics.Entity(forms=[s]) for s in listed_set if s not in gold_vals]
            sc_list.append(ctx.sc_metrics.score_utterance(ann["text"], hyp, gold, bias))
        agg = ctx.sc_metrics.aggregate(sc_list)
        agg["n_utts"] = len(sc_list)
        return agg

    out = {}
    out["v5_clean"] = eval_scores(df_sec["feat_v5_p"].to_numpy(dtype=float), np.full(len(df_sec), 0.60), np.full(len(df_sec), 0.30))
    print(f"sec [{cond:6s}] {'v5_clean':24s}: hits={out['v5_clean']['counts']['gold']} fa={out['v5_clean']['counts']['fired']} cer={100*out['v5_clean']['cer']:.2f}%", flush=True)

    folds_sec = df_sec["id_outer_fold"].to_numpy(dtype=int)
    for mname, spec in method_specs.items():
        s_vec = np.zeros(len(df_sec), dtype=float)
        tt_vec = np.zeros(len(df_sec), dtype=float)
        tl_vec = np.zeros(len(df_sec), dtype=float)
        for k in range(5):
            mk = folds_sec == k
            if not mk.any():
                continue
            pred_fn, th_t, th_l = spec[k]
            s_vec[mk] = pred_fn(df_sec[mk], c2_sec[mk])
            tt_vec[mk] = th_t
            tl_vec[mk] = th_l
        out[mname] = eval_scores(s_vec, tt_vec, tl_vec)
        print(f"sec [{cond:6s}] {mname:24s}: hits={out[mname]['counts']['gold']} fa={out[mname]['counts']['fired']} cer={100*out[mname]['cer']:.2f}%", flush=True)
    return out


def run_source_held_out_op(df: pd.DataFrame, raw: dict, ctx: EvalContext, count_cache: dict) -> dict:
    v5_hyps = {r["utt_id"]: r["text"] for r in map(json.loads, open(os.path.join(SHARED_DIR, "baselines", "hyps", "v5_clean", "bias@50.jsonl"), encoding="utf-8"))}
    v5_fa = {u: ctx.fast_utt_counts(u, v5_hyps[u])["fa"] for u in ctx.utt_order}
    src_scores = raw["src_scores"]
    has_src_inner = ("src_inner_d1" in raw.files) and ("src_inner_d2" in raw.files)
    if not has_src_inner:
        return {"available": False, "note": "src_inner_d1/d2 missing"}

    out = {"available": True}
    configs = [
        ("dir1_to_real_a", ["real_c", "synth_b"], "real_a", raw["src_inner_d1"]),
        ("dir2_to_real_c", ["real_a", "synth_b"], "real_c", raw["src_inner_d2"])
    ]
    for dname, tr_srcs, ev_src, inner_c2_full in configs:
        tr_m = df["ref_source_corpus"].isin(tr_srcs).to_numpy()
        ev_m = (df["ref_source_corpus"] == ev_src).to_numpy()
        df_tr = df[tr_m].copy()
        df_ev = df[ev_m].copy()
        inner_c2_tr = inner_c2_full[tr_m]
        te_c2 = src_scores[ev_m]

        tr_uids = [u for u in ctx.utt_order if ctx.utt_meta[u]["source_corpus"] in tr_srcs]
        ev_uids = [u for u in ctx.utt_order if ctx.utt_meta[u]["source_corpus"] == ev_src]
        b_real = sum(v5_fa[u] for u in tr_uids if ctx.utt_meta[u]["split"] == "real")
        b_ov = sum(v5_fa[u] for u in tr_uids)

        v5_ev_agg = aggregate_fast_subset(v5_hyps, ev_uids, ctx)
        dir_res = {"v5_clean": {"hits": v5_ev_agg["gold_hits"], "total": v5_ev_agg["gold_total"], "recall": v5_ev_agg["entity_recall"], "fa": v5_ev_agg["fa"], "dist_total": v5_ev_agg["distractors_total"]}}

        C_best, rw_best = select_v5_c2_hyperparams_inner(df_tr, inner_c2_tr, ctx)
        inner_comb = np.zeros(len(df_tr), dtype=float)
        for jf in sorted(df_tr["id_outer_fold"].unique()):
            itr = (df_tr["id_outer_fold"] != jf).to_numpy()
            iva = (df_tr["id_outer_fold"] == jf).to_numpy()
            lr_j = fit_v5_c2_combiner(df_tr[itr], inner_c2_tr[itr], C_best, rw_best)
            inner_comb[iva] = score_v5_c2_combiner(lr_j, df_tr[iva], inner_c2_tr[iva])
        lr_full = fit_v5_c2_combiner(df_tr, inner_c2_tr, C_best, rw_best)
        te_comb = score_v5_c2_combiner(lr_full, df_ev, te_c2)

        for tag, np_scale in [("v5_plus_c2", 0.0), ("v5_plus_c2_np", 0.5)]:
            br, bo = np_shrink_budget(b_real, b_ov, np_scale)
            tt, tl, _ = select_inner_thresholds(df_tr, inner_comb, ctx, br, bo, count_cache)
            by_u = {}
            kws = df_ev["id_keyword"].astype(str).tolist()
            t0s = df_ev["id_t0"].to_numpy(dtype=int)
            t1s = df_ev["id_t1"].to_numpy(dtype=int)
            lats = df_ev["feat_is_latin"].to_numpy(dtype=int)
            for i, u in enumerate(df_ev["id_utt_id"].tolist()):
                by_u.setdefault(u, []).append(i)
            hyps_ev = {}
            for u in ev_uids:
                idxs = by_u.get(u, [])
                passed = [
                    {"keyword": kws[i], "p": float(sigmoid(np.array([te_comb[i]]))[0]), "t0": int(t0s[i]), "t1": int(t1s[i])}
                    for i in idxs if te_comb[i] >= (tl if lats[i] else tt)
                ]
                if not passed:
                    hyps_ev[u] = ctx.utt_meta[u]["base_text"]
                else:
                    taken = []
                    for c in sorted(passed, key=lambda x: -x["p"]):
                        if all(c["t1"] < t["t0"] or c["t0"] > t["t1"] for t in taken):
                            taken.append(c)
                    hyps_ev[u] = ctx.transplant_cached(u, sorted(taken, key=lambda x: x["t0"]))
            agg = aggregate_fast_subset(hyps_ev, ev_uids, ctx)
            dir_res[tag] = {"hits": agg["gold_hits"], "total": agg["gold_total"], "recall": agg["entity_recall"], "fa": agg["fa"], "dist_total": agg["distractors_total"], "theta_thai": tt, "theta_latin": tl}
        out[dname] = dir_res
        print(f"src_op {dname}: " + " | ".join(f"{k}={v['hits']}/{v['total']} (FA={v['fa']})" for k, v in dir_res.items()), flush=True)
    return out


def main():
    t0 = time.time()
    os.makedirs(HYP_ROOT, exist_ok=True)
    bench_dir = default_bench_dir()
    ctx = EvalContext(bench_dir)
    df = ctx.df_cand
    raw = np.load(os.path.join(CACHE_OUT, "c2_cv5_raw_scores.npz"))
    outer_oof = raw["outer_oof"]
    inner_oof = raw["inner_oof"]

    baselines = json.load(open(os.path.join(SHARED_DIR, "baselines", "baselines_summary.json"), encoding="utf-8"))
    budgets = baselines["budgets_by_outer_fold"]
    ref_map = {n: {r["utt_id"]: r["text"] for r in map(json.loads, open(os.path.join(SHARED_DIR, f"baselines/hyps/{n}/bias@50.jsonl"), encoding="utf-8"))} for n in ["v5_clean", "global_2p", "platt_1d"]}

    count_cache = {}
    fold_specs = {m: {} for m in ["v5_plus_c2", "v5_plus_c2_np", "gbdt55_plus_c2", "gbdt55_plus_c2_np", "B3_inv_plus_c2_np", "A2_hnm_fext_plus_c2_np"]}
    combo_summary = {}

    s_v5c2 = np.zeros(len(df), dtype=float)
    tt_1x, tl_1x = np.zeros(len(df), dtype=float), np.zeros(len(df), dtype=float)
    tt_np, tl_np = np.zeros(len(df), dtype=float), np.zeros(len(df), dtype=float)
    for k in range(5):
        tr_m = (df["id_outer_fold"] != k).to_numpy()
        va_m = (df["id_outer_fold"] == k).to_numpy()
        df_tr = df[tr_m]
        C_b, rw_b = select_v5_c2_hyperparams_inner(df_tr, inner_oof[k, tr_m], ctx)
        inner_comb = np.zeros(len(df_tr), dtype=float)
        for jf in sorted(df_tr["id_outer_fold"].unique()):
            itr = (df_tr["id_outer_fold"] != jf).to_numpy()
            iva = (df_tr["id_outer_fold"] == jf).to_numpy()
            lr_j = fit_v5_c2_combiner(df_tr[itr], inner_oof[k, tr_m][itr], C_b, rw_b)
            inner_comb[iva] = score_v5_c2_combiner(lr_j, df_tr[iva], inner_oof[k, tr_m][iva])
        lr_full = fit_v5_c2_combiner(df_tr, inner_oof[k, tr_m], C_b, rw_b)
        s_v5c2[va_m] = score_v5_c2_combiner(lr_full, df[va_m], outer_oof[va_m])

        br, bo = int(budgets[str(k)]["real_fa"]), int(budgets[str(k)]["overall_fa"])
        t1, l1, _ = select_inner_thresholds(df_tr, inner_comb, ctx, br, bo, count_cache)
        br_np, bo_np = np_shrink_budget(br, bo, 0.5)
        tn, ln, _ = select_inner_thresholds(df_tr, inner_comb, ctx, br_np, bo_np, count_cache)
        tt_1x[va_m], tl_1x[va_m] = t1, l1
        tt_np[va_m], tl_np[va_m] = tn, ln
        fold_specs["v5_plus_c2"][k] = (lambda d, z, m=lr_full: score_v5_c2_combiner(m, d, z), t1, l1)
        fold_specs["v5_plus_c2_np"][k] = (lambda d, z, m=lr_full: score_v5_c2_combiner(m, d, z), tn, ln)

    df_v5c2_np = pd.DataFrame({"id_utt_id": df["id_utt_id"], "id_cand_idx": df["id_cand_idx"], "score_oof": s_v5c2, "theta_thai": tt_np, "theta_latin": tl_np})
    rep_v5c2_np = save_headline_method("v5_plus_c2_np", df_v5c2_np, fold_specs["v5_plus_c2_np"], ctx, ref_map, {"np_ucb_scale": 0.5})
    combo_summary["v5_plus_c2_np"] = rep_v5c2_np["metrics"]["slices"]["real"]

    f55_cols = [f"feat_v5_{i:02d}" for i in range(55)]
    s_gb = np.zeros(len(df), dtype=float)
    tt_gb_np, tl_gb_np = np.zeros(len(df), dtype=float), np.zeros(len(df), dtype=float)
    for k in range(5):
        tr_m = (df["id_outer_fold"] != k).to_numpy()
        va_m = (df["id_outer_fold"] == k).to_numpy()
        df_tr = df[tr_m]
        inner_sc = np.zeros(len(df_tr), dtype=float)
        for jf in [f for f in range(5) if f != k]:
            itr = (df_tr["id_outer_fold"] != jf).to_numpy()
            iva = (df_tr["id_outer_fold"] == jf).to_numpy()
            fm = itr & (df_tr["ref_is_in_win"] | df_tr["ref_is_scored_distractor"]).to_numpy()
            clf_j = HistGradientBoostingClassifier(max_iter=200, max_depth=4, min_samples_leaf=20, l2_regularization=1.0, random_state=2026 + 10 * k + jf)
            clf_j.fit(np.column_stack([df_tr.loc[fm, f55_cols].to_numpy(dtype=float), inner_oof[k, tr_m][fm]]), df_tr.loc[fm, "ref_is_in_win"].astype(int).to_numpy())
            p_iva = np.clip(clf_j.predict_proba(np.column_stack([df_tr.loc[iva, f55_cols].to_numpy(dtype=float), inner_oof[k, tr_m][iva]]))[:, 1], 1e-6, 1.0 - 1e-6)
            inner_sc[iva] = np.log(p_iva / (1.0 - p_iva))
        fm_full = (df_tr["ref_is_in_win"] | df_tr["ref_is_scored_distractor"]).to_numpy()
        clf_f = HistGradientBoostingClassifier(max_iter=200, max_depth=4, min_samples_leaf=20, l2_regularization=1.0, random_state=2026 + k)
        clf_f.fit(np.column_stack([df_tr.loc[fm_full, f55_cols].to_numpy(dtype=float), inner_oof[k, tr_m][fm_full]]), df_tr.loc[fm_full, "ref_is_in_win"].astype(int).to_numpy())
        p_va = np.clip(clf_f.predict_proba(np.column_stack([df.loc[va_m, f55_cols].to_numpy(dtype=float), outer_oof[va_m]]))[:, 1], 1e-6, 1.0 - 1e-6)
        s_gb[va_m] = np.log(p_va / (1.0 - p_va))

        br, bo = int(budgets[str(k)]["real_fa"]), int(budgets[str(k)]["overall_fa"])
        t1, l1, _ = select_inner_thresholds(df_tr, inner_sc, ctx, br, bo, count_cache)
        br_np, bo_np = np_shrink_budget(br, bo, 0.5)
        tn, ln, _ = select_inner_thresholds(df_tr, inner_sc, ctx, br_np, bo_np, count_cache)
        tt_gb_np[va_m], tl_gb_np[va_m] = tn, ln

        def mk_gb_pred(m, cols=f55_cols):
            def fn(d, z):
                p = np.clip(m.predict_proba(np.column_stack([d[cols].to_numpy(dtype=float), z]))[:, 1], 1e-6, 1.0 - 1e-6)
                return np.log(p / (1.0 - p))
            return fn
        fold_specs["gbdt55_plus_c2"][k] = (mk_gb_pred(clf_f), t1, l1)
        fold_specs["gbdt55_plus_c2_np"][k] = (mk_gb_pred(clf_f), tn, ln)

    df_gb_np = pd.DataFrame({"id_utt_id": df["id_utt_id"], "id_cand_idx": df["id_cand_idx"], "score_oof": s_gb, "theta_thai": tt_gb_np, "theta_latin": tl_gb_np})
    rep_gb_np = save_headline_method("gbdt55_plus_c2_np", df_gb_np, fold_specs["gbdt55_plus_c2_np"], ctx, ref_map, {"np_ucb_scale": 0.5})
    combo_summary["gbdt55_plus_c2_np"] = rep_gb_np["metrics"]["slices"]["real"]

    b3_cfgs = [
        {"regime": "real_only", "rb": 2.0, "nu": 2.0, "tp": 0.5},
        {"regime": "real_only", "rb": 10.0, "nu": 2.0, "tp": 0.5},
        {"regime": "real_w4", "rb": 2.0, "nu": 2.0, "tp": 0.5},
        {"regime": "real_w4", "rb": 10.0, "nu": 2.0, "tp": 0.5}
    ]
    s_b3 = np.zeros(len(df), dtype=float)
    th_b3 = np.zeros(len(df), dtype=float)
    for k in range(5):
        tr_m = (df["id_outer_fold"] != k).to_numpy()
        va_m = (df["id_outer_fold"] == k).to_numpy()
        df_tr = df[tr_m]
        best_cfg, best_in_s, best_pauc = None, None, -1.0
        for cfg in b3_cfgs:
            in_sc = np.zeros(len(df_tr), dtype=float)
            for jf in [f for f in range(5) if f != k]:
                itr = (df_tr["id_outer_fold"] != jf).to_numpy()
                iva = (df_tr["id_outer_fold"] == jf).to_numpy()
                sub_tr = df_tr[itr]
                clean = (~sub_tr["ref_is_ambiguous"].to_numpy(dtype=bool)) & (~sub_tr["ref_is_wrong_span"].to_numpy(dtype=bool))
                if cfg["regime"] == "real_only":
                    m_fit = clean & (sub_tr["ref_split"].to_numpy() == "real")
                    w_fit = np.ones(int(m_fit.sum()), dtype=np.float64)
                else:
                    m_fit = clean
                    w_fit = np.where(sub_tr.loc[m_fit, "ref_split"].to_numpy() == "real", 4.0, 1.0)
                X_fit = build_b3_inv_matrix(sub_tr[m_fit], inner_oof[k, tr_m][itr][m_fit])
                z_fit = sub_tr.loc[m_fit, "feat_v5_raw_logit"].to_numpy(dtype=np.float64)
                y_fit = sub_tr.loc[m_fit, "ref_y_primary"].to_numpy(dtype=np.float64)
                fa_m = sub_tr.loc[m_fit, "ref_y_fa_neg"].to_numpy(dtype=bool)
                mdl = fit_additive_llr(z_fit, X_fit, y_fit, w_fit, reg_b=cfg["rb"], fa_neg_mask=fa_m, neg_upweight=cfg["nu"], top_push_weight=cfg["tp"])
                X_va = build_b3_inv_matrix(df_tr[iva], inner_oof[k, tr_m][iva])
                in_sc[iva] = predict_additive_llr(mdl, df_tr.loc[iva, "feat_v5_raw_logit"].to_numpy(dtype=np.float64), X_va)
            sub_rl = df_tr[df_tr["ref_split"] == "real"][["id_utt_id", "id_cand_idx", "ref_is_in_win", "ref_matched_mention_idx", "ref_is_scored_distractor"]].copy()
            sub_rl["score_oof"] = in_sc[df_tr["ref_split"].to_numpy() == "real"]
            rl_uids = [u for u in ctx.utt_order if ctx.utt_meta[u]["fold"] != k and ctx.utt_meta[u]["split"] == "real"]
            _, p_cand = candidate_ranking_curve(sub_rl, sum(len(ctx.utt_meta[u]["gold_ents"]) for u in rl_uids), sum(len(ctx.utt_meta[u]["dist_forms_list"]) for u in rl_uids))
            if p_cand["pauc@0.001"] > best_pauc:
                best_pauc = p_cand["pauc@0.001"]
                best_cfg = cfg
                best_in_s = in_sc

        br_np, bo_np = np_shrink_budget(int(budgets[str(k)]["real_fa"]), int(budgets[str(k)]["overall_fa"]), 0.5)
        th_1d, _ = select_threshold_1d(df_tr, best_in_s, ctx, br_np, bo_np)
        clean_f = (~df_tr["ref_is_ambiguous"].to_numpy(dtype=bool)) & (~df_tr["ref_is_wrong_span"].to_numpy(dtype=bool))
        if best_cfg["regime"] == "real_only":
            mf = clean_f & (df_tr["ref_split"].to_numpy() == "real")
            wf = np.ones(int(mf.sum()), dtype=np.float64)
        else:
            mf = clean_f
            wf = np.where(df_tr.loc[mf, "ref_split"].to_numpy() == "real", 4.0, 1.0)
        mdl_f = fit_additive_llr(df_tr.loc[mf, "feat_v5_raw_logit"].to_numpy(dtype=np.float64), build_b3_inv_matrix(df_tr[mf], inner_oof[k, tr_m][mf]), df_tr.loc[mf, "ref_y_primary"].to_numpy(dtype=np.float64), wf, reg_b=best_cfg["rb"], fa_neg_mask=df_tr.loc[mf, "ref_y_fa_neg"].to_numpy(dtype=bool), neg_upweight=best_cfg["nu"], top_push_weight=best_cfg["tp"])
        s_b3[va_m] = predict_additive_llr(mdl_f, df.loc[va_m, "feat_v5_raw_logit"].to_numpy(dtype=np.float64), build_b3_inv_matrix(df[va_m], outer_oof[va_m]))
        th_b3[va_m] = th_1d
        fold_specs["B3_inv_plus_c2_np"][k] = (lambda d, z, m=mdl_f: predict_additive_llr(m, d["feat_v5_raw_logit"].to_numpy(dtype=np.float64), build_b3_inv_matrix(d, z)), th_1d, th_1d)

    df_b3 = pd.DataFrame({"id_utt_id": df["id_utt_id"], "id_cand_idx": df["id_cand_idx"], "score_oof": s_b3, "theta_thai": th_b3, "theta_latin": th_b3})
    rep_b3 = save_headline_method("B3_inv_plus_c2_np", df_b3, fold_specs["B3_inv_plus_c2_np"], ctx, ref_map, {"np_ucb_scale": 0.5, "n_b3_features": 28})
    combo_summary["B3_inv_plus_c2_np"] = rep_b3["metrics"]["slices"]["real"]

    fext_clean = get_fext_clean_cols(df)
    assert len(fext_clean) == 106, f"expected 106 fext_clean cols, got {len(fext_clean)}"
    s_a2 = np.zeros(len(df), dtype=float)
    tt_a2, tl_a2 = np.zeros(len(df), dtype=float), np.zeros(len(df), dtype=float)
    for k in range(5):
        tr_m = (df["id_outer_fold"] != k).to_numpy()
        va_m = (df["id_outer_fold"] == k).to_numpy()
        df_tr = df[tr_m]

        def fit_a2_sub(sub_df: pd.DataFrame, z_c2_sub: np.ndarray):
            mask = (~sub_df["ref_is_ambiguous"].to_numpy(dtype=bool)) & (~sub_df["ref_is_wrong_span"].to_numpy(dtype=bool))
            s2 = sub_df[mask]
            z2 = z_c2_sub[mask]
            X = np.column_stack([s2[fext_clean].to_numpy(dtype=np.float32), z2.astype(np.float32)])
            y = s2["ref_y_primary"].to_numpy(dtype=int)
            w = np.where(s2["ref_split"].to_numpy() == "real", 4.0, 1.0)
            p_v5 = s2["feat_v5_p"].to_numpy(dtype=float)
            hn = (~s2["ref_is_gold_listed"].to_numpy(dtype=bool)) & (p_v5 >= 0.05)
            hp = (s2["ref_split"].to_numpy() == "real") & s2["ref_y_primary"].to_numpy(dtype=bool) & (p_v5 < 0.60)
            w = np.where(hn, w * 2.0, w)
            w = np.where(hp, w * 2.0, w)
            clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=5.0, random_state=2026)
            clf.fit(X, y, sample_weight=w)
            return clf

        in_sc = np.zeros(len(df_tr), dtype=float)
        for jf in [f for f in range(5) if f != k]:
            itr = (df_tr["id_outer_fold"] != jf).to_numpy()
            iva = (df_tr["id_outer_fold"] == jf).to_numpy()
            clf_j = fit_a2_sub(df_tr[itr], inner_oof[k, tr_m][itr])
            in_sc[iva] = clf_j.decision_function(np.column_stack([df_tr.loc[iva, fext_clean].to_numpy(dtype=np.float32), inner_oof[k, tr_m][iva].astype(np.float32)]))
        br_np, bo_np = np_shrink_budget(int(budgets[str(k)]["real_fa"]), int(budgets[str(k)]["overall_fa"]), 0.5)
        tn, ln, _ = select_inner_thresholds(df_tr, in_sc, ctx, br_np, bo_np, count_cache)
        clf_f = fit_a2_sub(df_tr, inner_oof[k, tr_m])
        s_a2[va_m] = clf_f.decision_function(np.column_stack([df.loc[va_m, fext_clean].to_numpy(dtype=np.float32), outer_oof[va_m].astype(np.float32)]))
        tt_a2[va_m], tl_a2[va_m] = tn, ln
        fold_specs["A2_hnm_fext_plus_c2_np"][k] = (lambda d, z, m=clf_f, cols=fext_clean: m.decision_function(np.column_stack([d[cols].to_numpy(dtype=np.float32), z.astype(np.float32)])), tn, ln)

    df_a2 = pd.DataFrame({"id_utt_id": df["id_utt_id"], "id_cand_idx": df["id_cand_idx"], "score_oof": s_a2, "theta_thai": tt_a2, "theta_latin": tl_a2})
    rep_a2 = save_headline_method("A2_hnm_fext_plus_c2_np", df_a2, fold_specs["A2_hnm_fext_plus_c2_np"], ctx, ref_map, {"np_ucb_scale": 0.5, "n_fext_clean": len(fext_clean)})
    combo_summary["A2_hnm_fext_plus_c2_np"] = rep_a2["metrics"]["slices"]["real"]

    print("\n=== Running True Secondary List Stress Tests (bias@0, dis@50) ===", flush=True)
    w_ctc, _ = load_ctc_head_weights()
    alias_fn = make_cached_alias_fn(ctx)
    sec_res = {}
    for cond in ("bias@0", "dis@50"):
        tag = cond.replace("@", "")
        files = [os.path.join(TRACE_ROOT, f"{tag}_real_a/rich_trace_{tag}.jsonl"), os.path.join(TRACE_ROOT, f"{tag}_real_c/rich_trace_{tag}.jsonl")]
        sec_res[cond] = eval_secondary_condition(cond, files, ctx, w_ctc, alias_fn, fold_specs)

    print("\n=== Running Source-Held-Out Operating Points ===", flush=True)
    src_op = run_source_held_out_op(df, raw, ctx, count_cache)

    out_json = os.path.join(WORKERS_OUT, "wsc_stress_and_combos.json")
    atomic_write_bytes(out_json, (json.dumps({"elapsed_s": round(time.time() - t0, 2), "combos": combo_summary, "secondary_lists": sec_res, "source_held_out_op": src_op}, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    print(f"Saved {out_json} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
