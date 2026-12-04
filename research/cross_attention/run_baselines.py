from __future__ import annotations
import argparse
import json
import math
import os
import sys
import time
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from research import paths as _paths
import evaluate_oof as ev


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def fit_l2_logreg_1d(z_raw: np.ndarray, y: np.ndarray, c_l2: float = 1.0, max_iter: int = 60, tol: float = 1e-10) -> dict:
    mu = float(z_raw.mean())
    sd = float(z_raw.std())
    if sd < 1e-8:
        sd = 1.0
    X = np.column_stack([np.ones(len(z_raw), dtype=float), (z_raw - mu) / sd])
    w = np.zeros(2, dtype=float)
    reg = np.diag([0.0, 1.0 / c_l2])
    grad_norm = float("inf")
    for _ in range(max_iter):
        p = sigmoid(X @ w)
        g = X.T @ (p - y) + reg @ w
        grad_norm = float(np.linalg.norm(g))
        if grad_norm < tol:
            break
        wt = np.clip(p * (1.0 - p), 1e-12, 0.25)
        H = (X * wt[:, None]).T @ X + reg
        w -= np.linalg.solve(H, g)
    return {"w": [float(w[0]), float(w[1])], "mu": mu, "sd": sd, "grad_norm": grad_norm, "c_l2": c_l2}


def pred_l2_logreg_1d(z_raw: np.ndarray, model: dict) -> np.ndarray:
    if len(z_raw) == 0:
        return np.zeros(0, dtype=float)
    x1 = (z_raw - float(model["mu"])) / float(model["sd"])
    w = model["w"]
    return sigmoid(float(w[0]) + float(w[1]) * x1)


def prepare_uid_groups(df_sub: pd.DataFrame, uid_subset: list[str], score_col: np.ndarray, ctx: ev.EvalContext) -> dict:
    by_uid = {}
    for pos, uid in enumerate(df_sub["id_utt_id"].tolist()):
        by_uid.setdefault(uid, []).append(pos)
    kws = df_sub["id_keyword"].tolist()
    t0s = df_sub["id_t0"].to_numpy(dtype=int)
    t1s = df_sub["id_t1"].to_numpy(dtype=int)
    is_lat = df_sub["feat_is_latin"].to_numpy(dtype=int)

    empty_uids, thai_uids, lat_uids, mix_uids = [], [], [], []
    cand_map = {}
    for uid in uid_subset:
        idxs = by_uid.get(uid)
        if not idxs:
            empty_uids.append(uid)
            continue
        cands = [
            {"keyword": kws[i], "p": float(score_col[i]), "t0": int(t0s[i]), "t1": int(t1s[i]), "is_lat": int(is_lat[i])}
            for i in idxs
        ]
        cand_map[uid] = cands
        has_th = any(c["is_lat"] == 0 for c in cands)
        has_la = any(c["is_lat"] == 1 for c in cands)
        if has_th and has_la:
            mix_uids.append(uid)
        elif has_th:
            thai_uids.append(uid)
        else:
            lat_uids.append(uid)

    empty_vec = np.zeros(4, dtype=np.int64)
    for uid in empty_uids:
        c = ctx.fast_utt_counts(uid, ctx.utt_meta[uid]["base_text"])
        is_r = 1 if ctx.utt_meta[uid]["split"] == "real" else 0
        empty_vec += np.array([is_r * c["gold_hits"], is_r * c["fa"], c["gold_hits"], c["fa"]], dtype=np.int64)

    return {
        "empty_vec": empty_vec,
        "thai_uids": thai_uids,
        "lat_uids": lat_uids,
        "mix_uids": mix_uids,
        "cand_map": cand_map
    }


def eval_uid_subset_fast(uids: list[str], cand_map: dict, th_thai: float, th_latin: float, ctx: ev.EvalContext) -> np.ndarray:
    vec = np.zeros(4, dtype=np.int64)
    for uid in uids:
        passed = [
            c for c in cand_map[uid]
            if c["p"] >= (th_latin if c["is_lat"] else th_thai)
        ]
        if not passed:
            hyp = ctx.utt_meta[uid]["base_text"]
        else:
            taken = []
            for c in sorted(passed, key=lambda x: -x["p"]):
                if all(c["t1"] < t["t0"] or c["t0"] > t["t1"] for t in taken):
                    taken.append(c)
            acc = sorted(taken, key=lambda x: x["t0"])
            hyp = ctx.transplant_cached(uid, acc)
        cnt = ctx.fast_utt_counts(uid, hyp)
        is_r = 1 if ctx.utt_meta[uid]["split"] == "real" else 0
        vec += np.array([is_r * cnt["gold_hits"], is_r * cnt["fa"], cnt["gold_hits"], cnt["fa"]], dtype=np.int64)
    return vec


def select_best_1d(grid_vals: list[float], pair_fn, df_sub: pd.DataFrame, uid_subset: list[str], score_col: np.ndarray, ctx: ev.EvalContext, budget_real_fa: int, budget_overall_fa: int, ref_val: float = 0.0) -> tuple[float, dict]:
    grp = prepare_uid_groups(df_sub, uid_subset, score_col, ctx)
    rows = []
    for val in grid_vals:
        th_t, th_l = pair_fn(val)
        v = grp["empty_vec"].copy()
        v += eval_uid_subset_fast(grp["thai_uids"], grp["cand_map"], th_t, th_l, ctx)
        v += eval_uid_subset_fast(grp["lat_uids"], grp["cand_map"], th_t, th_l, ctx)
        v += eval_uid_subset_fast(grp["mix_uids"], grp["cand_map"], th_t, th_l, ctx)
        rl_h, rl_fa, ov_h, ov_fa = int(v[0]), int(v[1]), int(v[2]), int(v[3])
        feasible = (rl_fa <= budget_real_fa) and (ov_fa <= budget_overall_fa)
        rows.append((feasible, rl_h, ov_h, -(rl_fa + ov_fa), -abs(val - ref_val), val, rl_fa, ov_fa, th_t, th_l))
    feas_rows = [r for r in rows if r[0]]
    pool = feas_rows if feas_rows else rows
    if feas_rows:
        best = max(pool, key=lambda r: (r[1], r[2], r[3], r[4]))
    else:
        best = max(pool, key=lambda r: (-max(0, r[6] - budget_real_fa) - max(0, r[7] - budget_overall_fa), r[1], r[2]))
    return float(best[5]), {
        "feasible": bool(best[0]),
        "real_hits": int(best[1]),
        "real_fa": int(best[6]),
        "overall_hits": int(best[2]),
        "overall_fa": int(best[7]),
        "theta_thai": float(best[8]),
        "theta_latin": float(best[9])
    }


def select_best_2d(th_t_grid: list[float], th_l_grid: list[float], df_sub: pd.DataFrame, uid_subset: list[str], score_col: np.ndarray, ctx: ev.EvalContext, budget_real_fa: int, budget_overall_fa: int, ref_t: float, ref_l: float, fine_half: float, fine_step: float) -> tuple[float, float, dict]:
    grp = prepare_uid_groups(df_sub, uid_subset, score_col, ctx)
    thai_cache = {}
    lat_cache = {}

    def get_th(tt):
        if tt not in thai_cache:
            thai_cache[tt] = eval_uid_subset_fast(grp["thai_uids"], grp["cand_map"], tt, 1e9, ctx)
        return thai_cache[tt]

    def get_la(tl):
        if tl not in lat_cache:
            lat_cache[tl] = eval_uid_subset_fast(grp["lat_uids"], grp["cand_map"], 1e9, tl, ctx)
        return lat_cache[tl]

    def eval_pair(tt, tl):
        v = grp["empty_vec"] + get_th(tt) + get_la(tl) + eval_uid_subset_fast(grp["mix_uids"], grp["cand_map"], tt, tl, ctx)
        rl_h, rl_fa, ov_h, ov_fa = int(v[0]), int(v[1]), int(v[2]), int(v[3])
        feasible = (rl_fa <= budget_real_fa) and (ov_fa <= budget_overall_fa)
        dist_ref = abs(tt - ref_t) + abs(tl - ref_l)
        return (feasible, rl_h, ov_h, -(rl_fa + ov_fa), -dist_ref, tt, tl, rl_fa, ov_fa)

    coarse = [eval_pair(tt, tl) for tt in th_t_grid for tl in th_l_grid]
    feas_c = [r for r in coarse if r[0]]
    pool_c = feas_c if feas_c else coarse
    top_c = sorted(pool_c, key=lambda r: (r[1], r[2], r[3], r[4]), reverse=True)[:3]

    fine_t = set()
    fine_l = set()
    n_steps = int(round(fine_half / fine_step))
    for _, _, _, _, _, tt0, tl0, _, _ in top_c:
        for k in range(-n_steps, n_steps + 1):
            fine_t.add(round(tt0 + k * fine_step, 5))
            fine_l.add(round(tl0 + k * fine_step, 5))

    all_rows = coarse + [eval_pair(tt, tl) for tt in sorted(fine_t) for tl in sorted(fine_l)]
    feas = [r for r in all_rows if r[0]]
    if feas:
        best = max(feas, key=lambda r: (r[1], r[2], r[3], r[4]))
    else:
        best = max(all_rows, key=lambda r: (-max(0, r[7] - budget_real_fa) - max(0, r[8] - budget_overall_fa), r[1], r[2]))

    return float(best[5]), float(best[6]), {
        "feasible": bool(best[0]),
        "real_hits": int(best[1]),
        "real_fa": int(best[7]),
        "overall_hits": int(best[2]),
        "overall_fa": int(best[8]),
        "theta_thai": float(best[5]),
        "theta_latin": float(best[6])
    }


def make_pred_df(df_cand: pd.DataFrame, score_oof: np.ndarray, theta_thai: np.ndarray, theta_latin: np.ndarray) -> pd.DataFrame:
    is_lat = df_cand["feat_is_latin"].to_numpy(dtype=int) == 1
    th_app = np.where(is_lat, theta_latin, theta_thai)
    return pd.DataFrame({
        "id_utt_id": df_cand["id_utt_id"],
        "id_cand_idx": df_cand["id_cand_idx"],
        "id_keyword": df_cand["id_keyword"],
        "id_outer_fold": df_cand["id_outer_fold"],
        "score_oof": score_oof.astype(float),
        "theta_thai": theta_thai.astype(float),
        "theta_latin": theta_latin.astype(float),
        "theta_applied": th_app.astype(float)
    })


def save_baseline_artifacts(name: str, df_pred: pd.DataFrame, report: dict, fold_params: list[dict], out_dir: str) -> dict:
    sub_dir = os.path.join(out_dir, name)
    os.makedirs(sub_dir, exist_ok=True)
    pred_path = os.path.join(sub_dir, "oof_preds.parquet")
    tmp = f"{pred_path}.{os.getpid()}.tmp"
    df_pred.to_parquet(tmp, index=False)
    os.replace(tmp, pred_path)
    rep_path = os.path.join(sub_dir, "eval_report.json")
    full_rep = {"baseline": name, "fold_params": fold_params, **report}
    ev.atomic_write_bytes(rep_path, (json.dumps(full_rep, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return {
        "oof_preds_parquet": pred_path,
        "oof_preds_sha256": ev.sha256_file(pred_path),
        "eval_report_json": rep_path,
        "eval_report_sha256": ev.sha256_file(rep_path),
        "hyps_path": os.path.join(out_dir, "hyps", name, "bias@50.jsonl"),
        "hyps_sha256": ev.sha256_file(os.path.join(out_dir, "hyps", name, "bias@50.jsonl"))
    }


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand-parquet", default=str(_paths.ARTIFACTS_DIR / "canonical_candidates.parquet"))
    ap.add_argument("--utt-parquet", default=str(_paths.ARTIFACTS_DIR / "utterance_index.parquet"))
    ap.add_argument("--rich-trace", default=str(_paths.ARTIFACTS_DIR / "rich_trace_bias50.jsonl"))
    ap.add_argument("--manifest", default=str(_paths.SPLITS_DIR / "grouped_cv5_manifest.json"))
    ap.add_argument("--cache-dir", default=str(_paths.ACOUSTICS_CACHE))
    ap.add_argument("--ref-hyps-bias50", default=str(_paths.ARTIFACTS_DIR / "repro_hyps/bias@50.jsonl"))
    ap.add_argument("--out-dir", default=str(_paths.ARTIFACTS_DIR / "baselines"))
    a = ap.parse_args()

    bench_dir = ev.default_bench_dir()
    ctx = ev.EvalContext(bench_dir, a.cand_parquet, a.utt_parquet, a.rich_trace, a.manifest, a.cache_dir)
    df_cand = ctx.df_cand
    folds = df_cand["id_outer_fold"].to_numpy(dtype=int)
    raw_z = df_cand["feat_v5_raw_logit"].to_numpy(dtype=float)
    v5_p = df_cand["feat_v5_p"].to_numpy(dtype=float)
    is_lat = df_cand["feat_is_latin"].to_numpy(dtype=int) == 1

    y_train_vec = np.where(df_cand["ref_y_primary"].to_numpy(dtype=bool), 1.0, 0.0)
    train_valid_mask = (df_cand["ref_y_primary"].to_numpy(dtype=bool)) | (~df_cand["ref_is_gold_listed"].to_numpy(dtype=bool) & ~df_cand["ref_is_ambiguous"].to_numpy(dtype=bool))

    v5_th_t = np.full(len(df_cand), 0.60, dtype=float)
    v5_th_l = np.full(len(df_cand), 0.30, dtype=float)
    df_v5 = make_pred_df(df_cand, v5_p, v5_th_t, v5_th_l)
    v5_hyps_path = os.path.join(a.out_dir, "hyps", "v5_clean", "bias@50.jsonl")
    v5_report, v5_hyps = ev.evaluate_oof_predictions(df_v5, ctx, out_hyps_path=v5_hyps_path, include_norm_cer=True)

    m1_hyps = {r["utt_id"]: r["text"] for r in map(json.loads, open(a.ref_hyps_bias50, encoding="utf-8"))}
    m1_eq = sum(1 for u in ctx.utt_order if v5_hyps[u] == m1_hyps[u])
    ov_v5 = v5_report["metrics"]["slices"]["overall"]
    rl_v5 = v5_report["metrics"]["slices"]["real"]
    assert m1_eq == 2062, f"V5 parity failed: {m1_eq}/2062"
    assert ov_v5["counts"]["gold"] == [2492, 2771], f"unexpected V5 overall gold: {ov_v5['counts']['gold']}"
    assert rl_v5["counts"]["gold"] == [345, 439], f"unexpected V5 real gold: {rl_v5['counts']['gold']}"
    assert ov_v5["counts"]["fired"] == [33, 103071], f"unexpected V5 FA: {ov_v5['counts']['fired']}"
    print(f"VERIFIED 100% V5 replay parity: m1_eq={m1_eq}/2062, gold=2492/2771, real=345/439, fa=33/103071", flush=True)

    v5_utt_fa = {u: ctx.fast_utt_counts(u, v5_hyps[u])["fa"] for u in ctx.utt_order}
    budgets = {}
    for f in range(5):
        ot_uids = [u for u in ctx.utt_order if ctx.utt_meta[u]["fold"] != f]
        budgets[f] = {
            "real_fa": sum(v5_utt_fa[u] for u in ot_uids if ctx.utt_meta[u]["split"] == "real"),
            "overall_fa": sum(v5_utt_fa[u] for u in ot_uids)
        }

    g1_th_t = np.zeros(len(df_cand), dtype=float)
    g1_th_l = np.zeros(len(df_cand), dtype=float)
    g1_params = []
    d_grid = sorted(set([0.0] + [round(-4.0 + 0.05 * i, 4) for i in range(121)]))
    for f in range(5):
        tr_mask = folds != f
        te_mask = folds == f
        ot_uids = [u for u in ctx.utt_order if ctx.utt_meta[u]["fold"] != f]
        best_d, info = select_best_1d(
            d_grid, lambda d: (ev.Z0_THAI + d, ev.Z0_LATIN + d),
            df_cand[tr_mask], ot_uids, raw_z[tr_mask], ctx,
            budgets[f]["real_fa"], budgets[f]["overall_fa"], ref_val=0.0
        )
        g1_th_t[te_mask] = ev.Z0_THAI + best_d
        g1_th_l[te_mask] = ev.Z0_LATIN + best_d
        g1_params.append({"fold": f, "d": best_d, **budgets[f], "inner_oof": info})
    df_g1 = make_pred_df(df_cand, raw_z, g1_th_t, g1_th_l)

    g2_th_t = np.zeros(len(df_cand), dtype=float)
    g2_th_l = np.zeros(len(df_cand), dtype=float)
    g2_params = []
    tt_coarse = sorted(set([round(ev.Z0_THAI, 5)] + [round(-2.5 + 0.1 * i, 4) for i in range(46)]))
    tl_coarse = sorted(set([round(ev.Z0_LATIN, 5)] + [round(-3.0 + 0.1 * i, 4) for i in range(46)]))
    for f in range(5):
        tr_mask = folds != f
        te_mask = folds == f
        ot_uids = [u for u in ctx.utt_order if ctx.utt_meta[u]["fold"] != f]
        bt, bl, info = select_best_2d(
            tt_coarse, tl_coarse,
            df_cand[tr_mask], ot_uids, raw_z[tr_mask], ctx,
            budgets[f]["real_fa"], budgets[f]["overall_fa"], ev.Z0_THAI, ev.Z0_LATIN,
            fine_half=0.15, fine_step=0.025
        )
        g2_th_t[te_mask] = bt
        g2_th_l[te_mask] = bl
        g2_params.append({"fold": f, "theta_thai": bt, "theta_latin": bl, **budgets[f], "inner_oof": info})
    df_g2 = make_pred_df(df_cand, raw_z, g2_th_t, g2_th_l)

    g2_hyps_path = os.path.join(a.out_dir, "hyps", "global_2p", "bias@50.jsonl")
    ref_map_v5 = {"v5_clean": v5_hyps}
    g2_report, g2_hyps = ev.evaluate_oof_predictions(df_g2, ctx, out_hyps_path=g2_hyps_path, ref_hyps_map=ref_map_v5, include_norm_cer=True)
    ref_map_both = {"v5_clean": v5_hyps, "global_2p": g2_hyps}
    v5_report["bootstrap_vs"] = {"global_2p": ev.paired_cluster_bootstrap(v5_hyps, g2_hyps, ctx)}
    g2_report["bootstrap_vs"]["global_2p"] = ev.paired_cluster_bootstrap(g2_hyps, g2_hyps, ctx)

    g1_report, _ = ev.evaluate_oof_predictions(df_g1, ctx, out_hyps_path=os.path.join(a.out_dir, "hyps", "global_1p", "bias@50.jsonl"), ref_hyps_map=ref_map_both, include_norm_cer=True)

    p1_scores = np.zeros(len(df_cand), dtype=float)
    p1_th = np.zeros(len(df_cand), dtype=float)
    p1_params = []
    p_grid_1d = [round(0.05 + 0.01 * i, 4) for i in range(91)]
    for f in range(5):
        inner_scores = np.zeros(len(df_cand), dtype=float)
        inner_folds = [k for k in range(5) if k != f]
        for k in inner_folds:
            fit_mask = (folds != f) & (folds != k) & train_valid_mask
            val_mask = folds == k
            m_k = fit_l2_logreg_1d(raw_z[fit_mask], y_train_vec[fit_mask], c_l2=1.0)
            inner_scores[val_mask] = pred_l2_logreg_1d(raw_z[val_mask], m_k)
        tr_mask = folds != f
        te_mask = folds == f
        ot_uids = [u for u in ctx.utt_order if ctx.utt_meta[u]["fold"] != f]
        b_th, info_c = select_best_1d(
            p_grid_1d, lambda th: (th, th),
            df_cand[tr_mask], ot_uids, inner_scores[tr_mask], ctx,
            budgets[f]["real_fa"], budgets[f]["overall_fa"], ref_val=0.5
        )
        fine_grid = sorted(set([round(b_th + 0.0025 * j, 5) for j in range(-10, 11) if 0.01 <= b_th + 0.0025 * j <= 0.99]))
        b_th, info = select_best_1d(
            fine_grid, lambda th: (th, th),
            df_cand[tr_mask], ot_uids, inner_scores[tr_mask], ctx,
            budgets[f]["real_fa"], budgets[f]["overall_fa"], ref_val=0.5
        )
        full_fit = tr_mask & train_valid_mask
        m_full = fit_l2_logreg_1d(raw_z[full_fit], y_train_vec[full_fit], c_l2=1.0)
        p1_scores[te_mask] = pred_l2_logreg_1d(raw_z[te_mask], m_full)
        p1_th[te_mask] = b_th
        p1_params.append({"fold": f, "theta": b_th, "model": m_full, **budgets[f], "inner_oof": info})
    df_p1 = make_pred_df(df_cand, p1_scores, p1_th, p1_th)
    p1_report, _ = ev.evaluate_oof_predictions(df_p1, ctx, out_hyps_path=os.path.join(a.out_dir, "hyps", "platt_1d", "bias@50.jsonl"), ref_hyps_map=ref_map_both, include_norm_cer=True)

    ps_scores = np.zeros(len(df_cand), dtype=float)
    ps_th_t = np.zeros(len(df_cand), dtype=float)
    ps_th_l = np.zeros(len(df_cand), dtype=float)
    ps_params = []
    p_grid_2d = [round(0.05 + 0.05 * i, 4) for i in range(19)]
    for f in range(5):
        inner_scores = np.zeros(len(df_cand), dtype=float)
        inner_folds = [k for k in range(5) if k != f]
        for k in inner_folds:
            fit_th = (folds != f) & (folds != k) & train_valid_mask & (~is_lat)
            fit_la = (folds != f) & (folds != k) & train_valid_mask & is_lat
            val_th = (folds == k) & (~is_lat)
            val_la = (folds == k) & is_lat
            m_th_k = fit_l2_logreg_1d(raw_z[fit_th], y_train_vec[fit_th], c_l2=1.0)
            m_la_k = fit_l2_logreg_1d(raw_z[fit_la], y_train_vec[fit_la], c_l2=1.0)
            inner_scores[val_th] = pred_l2_logreg_1d(raw_z[val_th], m_th_k)
            inner_scores[val_la] = pred_l2_logreg_1d(raw_z[val_la], m_la_k)
        tr_mask = folds != f
        te_mask = folds == f
        ot_uids = [u for u in ctx.utt_order if ctx.utt_meta[u]["fold"] != f]
        bt, bl, info = select_best_2d(
            p_grid_2d, p_grid_2d,
            df_cand[tr_mask], ot_uids, inner_scores[tr_mask], ctx,
            budgets[f]["real_fa"], budgets[f]["overall_fa"], 0.60, 0.30,
            fine_half=0.05, fine_step=0.01
        )
        m_th_f = fit_l2_logreg_1d(raw_z[tr_mask & train_valid_mask & (~is_lat)], y_train_vec[tr_mask & train_valid_mask & (~is_lat)], c_l2=1.0)
        m_la_f = fit_l2_logreg_1d(raw_z[tr_mask & train_valid_mask & is_lat], y_train_vec[tr_mask & train_valid_mask & is_lat], c_l2=1.0)
        te_th = te_mask & (~is_lat)
        te_la = te_mask & is_lat
        ps_scores[te_th] = pred_l2_logreg_1d(raw_z[te_th], m_th_f)
        ps_scores[te_la] = pred_l2_logreg_1d(raw_z[te_la], m_la_f)
        ps_th_t[te_mask] = bt
        ps_th_l[te_mask] = bl
        ps_params.append({"fold": f, "theta_thai": bt, "theta_latin": bl, "model_thai": m_th_f, "model_latin": m_la_f, **budgets[f], "inner_oof": info})
    df_ps = make_pred_df(df_cand, ps_scores, ps_th_t, ps_th_l)
    ps_report, _ = ev.evaluate_oof_predictions(df_ps, ctx, out_hyps_path=os.path.join(a.out_dir, "hyps", "platt_script", "bias@50.jsonl"), ref_hyps_map=ref_map_both, include_norm_cer=True)

    summary = {
        "version": "m3a_baselines_v1",
        "elapsed_s": round(time.time() - t0, 2),
        "v5_parity": {"m1_exact_text_match": f"{m1_eq}/2062", "overall_gold": ov_v5["counts"]["gold"], "real_gold": rl_v5["counts"]["gold"], "overall_fa": ov_v5["counts"]["fired"]},
        "budgets_by_outer_fold": budgets,
        "baselines": {}
    }
    for name, df_b, rep_b, fp in [
        ("v5_clean", df_v5, v5_report, [{"fold": f, "theta_thai": 0.60, "theta_latin": 0.30} for f in range(5)]),
        ("global_1p", df_g1, g1_report, g1_params),
        ("global_2p", df_g2, g2_report, g2_params),
        ("platt_1d", df_p1, p1_report, p1_params),
        ("platt_script", df_ps, ps_report, ps_params)
    ]:
        art = save_baseline_artifacts(name, df_b, rep_b, fp, a.out_dir)
        s = rep_b["metrics"]["slices"]
        summary["baselines"][name] = {
            "artifacts": art,
            "fold_params": fp,
            "overall": s["overall"],
            "real": s["real"],
            "real_thai": s["real_thai"],
            "real_latin": s["real_latin"],
            "real_a": s["real_a"],
            "real_c": s["real_c"],
            "synth": s["synth"],
            "entity_free": s["entity_free"],
            "seen_real": s["seen_real"],
            "unseen_real": s["unseen_real"],
            "normalization_score": rep_b["metrics"].get("normalization_score"),
            "pauc_candidate": {
                "overall": rep_b["pauc"]["candidate_ranking"]["overall"]["pauc"],
                "real": rep_b["pauc"]["candidate_ranking"]["real"]["pauc"]
            },
            "pauc_transcript": {
                "overall": rep_b["pauc"]["transcript_sweep"]["overall"]["pauc"],
                "real": rep_b["pauc"]["transcript_sweep"]["real"]["pauc"]
            },
            "bootstrap_vs": rep_b.get("bootstrap_vs")
        }
        ov = s["overall"]
        rl = s["real"]
        print(
            f"[{name:12s}] overall={ov['counts']['gold'][0]}/{ov['counts']['gold'][1]} FA={ov['counts']['fired'][0]} CER={100*ov['cer']:.2f}% | "
            f"real={rl['counts']['gold'][0]}/{rl['counts']['gold'][1]} ({100*rl['entity_recall']:.1f}%) FA={rl['counts']['fired'][0]} CER={100*rl['cer']:.2f}%",
            flush=True
        )

    sum_path = os.path.join(a.out_dir, "baselines_summary.json")
    ev.atomic_write_bytes(sum_path, (json.dumps(summary, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    print(f"wrote {sum_path} sha256={ev.sha256_file(sum_path)} elapsed={summary['elapsed_s']}s")


if __name__ == "__main__":
    main()
