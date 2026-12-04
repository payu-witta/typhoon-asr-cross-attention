from __future__ import annotations
import json
import math
import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeRegressor
from scipy.optimize import minimize

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (REPO_ROOT, SCRIPT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from research import paths as _paths
import evaluate_oof as ev

SHARED_DIR = str(_paths.ARTIFACTS_DIR)
F55_COLS = [f"feat_v5_{k:02d}" for k in range(55)]
OUT_BASE = str(_paths.ARTIFACTS_DIR / "gbdt_retraining")
HEADLINE_DIR = os.path.join(OUT_BASE, "headline_hyps")


def get_fext_cols(df: pd.DataFrame, include_list_count: bool = False) -> list[str]:
    forbidden = ("ref_", "split", "source_corpus", "domain", "entity_free", "utt_id", "wav", "sample_rate")
    cols = []
    for c in df.columns:
        if not c.startswith("feat_") or c == "feat_v5_p":
            continue
        if not include_list_count and c == "feat_cohort_n_spots_valid":
            continue
        if any(t in c for t in forbidden):
            raise ValueError(f"forbidden column in features: {c}")
        cols.append(c)
    return cols


def get_f55_qmf_cols(df: pd.DataFrame) -> list[str]:
    excluded = {
        "feat_v5_p",
        "feat_n_rows",
        "feat_ov_count",
        "feat_rank",
        "feat_ov_strong_count",
        "feat_ov_weak_count",
        "feat_ov_p_ge_015_count",
        "feat_spot_s_median",
        "feat_spot_s_p90",
        "feat_spot_s_minus_p90"
    }
    cols = []
    for c in df.columns:
        if not c.startswith("feat_"):
            continue
        if c.startswith("feat_cohort_") or c in excluded:
            continue
        cols.append(c)
    assert_feat_only(cols)
    return cols


def assert_feat_only(cols: list[str]):
    forbidden = ("ref_", "split", "source_corpus", "domain", "entity_free", "utt_id", "wav", "sample_rate")
    for c in cols:
        if not c.startswith("feat_") or any(t in c for t in forbidden):
            raise ValueError(f"invalid inference feature: {c}")


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def v5_clean_budgets(ctx: ev.EvalContext) -> dict[int, dict[str, int]]:
    v5_hyps = {
        r["utt_id"]: r["text"]
        for r in map(json.loads, open(os.path.join(SHARED_DIR, "baselines/hyps/v5_clean/bias@50.jsonl"), encoding="utf-8"))
    }
    v5_fa = {u: ctx.fast_utt_counts(u, v5_hyps[u])["fa"] for u in ctx.utt_order}
    budgets = {}
    for f in range(5):
        ot = [u for u in ctx.utt_order if ctx.utt_meta[u]["fold"] != f]
        budgets[f] = {
            "real_fa": sum(v5_fa[u] for u in ot if ctx.utt_meta[u]["split"] == "real"),
            "overall_fa": sum(v5_fa[u] for u in ot)
        }
    return budgets


def prepare_uid_groups(df_sub: pd.DataFrame, uid_subset: list[str], scores: np.ndarray, ctx: ev.EvalContext) -> dict:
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
            {"keyword": kws[i], "p": float(scores[i]), "t0": int(t0s[i]), "t1": int(t1s[i]), "is_lat": int(is_lat[i])}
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
        passed = [c for c in cand_map[uid] if c["p"] >= (th_latin if c["is_lat"] else th_thai)]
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


def _tail_threshold_grid(scores: np.ndarray, is_neg: np.ndarray, max_points: int = 24) -> list[float]:
    if len(scores) == 0:
        return [0.0]
    neg_s = np.sort(scores[is_neg])[::-1]
    pts = set()
    if len(neg_s) > 0:
        hi = float(max(scores.max() + 1e-4, neg_s[0] + 1e-4))
        pts.add(hi)
        top_n = min(len(neg_s), 55)
        for v in np.linspace(0, top_n - 1, min(14, top_n), dtype=int):
            pts.add(float(neg_s[v]) - 1e-6)
        q_lo = float(neg_s[min(len(neg_s) - 1, min(65, len(neg_s) - 1))])
        for x in np.linspace(q_lo, hi, 10):
            pts.add(float(x))
    for q in np.linspace(0.75, 0.99, 6):
        pts.add(float(np.quantile(scores, q)))
    arr = sorted(pts)
    if len(arr) > max_points:
        idxs = np.linspace(0, len(arr) - 1, max_points, dtype=int)
        arr = [arr[i] for i in sorted(set(idxs))]
    return [float(x) for x in arr]


def select_threshold_2d_multi_budget(
    df_sub: pd.DataFrame,
    uid_subset: list[str],
    scores: np.ndarray,
    ctx: ev.EvalContext,
    budget_pairs: dict[str, tuple[int, int]],
    th_mode: str = "script2p"
) -> dict[str, dict]:
    is_neg = (~df_sub["ref_is_gold_listed"].to_numpy(dtype=bool)) & (df_sub["ref_is_scored_distractor"].to_numpy(dtype=bool))
    is_lat = df_sub["feat_is_latin"].to_numpy(dtype=int) == 1
    grp = prepare_uid_groups(df_sub, uid_subset, scores, ctx)
    max_b_real = max(b[0] for b in budget_pairs.values())
    max_b_ov = max(b[1] for b in budget_pairs.values())

    if th_mode == "single":
        grid_1d = _tail_threshold_grid(scores, is_neg, max_points=60)
        evals = []
        for th in sorted(grid_1d, reverse=True):
            v = grp["empty_vec"].copy()
            v += eval_uid_subset_fast(grp["thai_uids"], grp["cand_map"], th, th, ctx)
            v += eval_uid_subset_fast(grp["lat_uids"], grp["cand_map"], th, th, ctx)
            v += eval_uid_subset_fast(grp["mix_uids"], grp["cand_map"], th, th, ctx)
            evals.append((th, th, int(v[0]), int(v[1]), int(v[2]), int(v[3])))
            if int(v[1]) > max_b_real + 8 and int(v[3]) > max_b_ov + 12:
                break
    else:
        th_t_grid = sorted(_tail_threshold_grid(scores[~is_lat], is_neg[~is_lat], max_points=22), reverse=True)
        th_l_grid = sorted(_tail_threshold_grid(scores[is_lat], is_neg[is_lat], max_points=18), reverse=True)
        thai_cache = {}
        lat_cache = {}
        evals = []
        for tt in th_t_grid:
            vt_part = eval_uid_subset_fast(grp["thai_uids"], grp["cand_map"], tt, 1e9, ctx)
            thai_cache[tt] = vt_part
            vt = grp["empty_vec"] + vt_part
            if evals and int(vt[1]) > max_b_real + 4 and int(vt[3]) > max_b_ov + 8:
                break
            for tl in th_l_grid:
                if tl not in lat_cache:
                    lat_cache[tl] = eval_uid_subset_fast(grp["lat_uids"], grp["cand_map"], 1e9, tl, ctx)
                v_base = vt + lat_cache[tl]
                if evals and int(v_base[1]) > max_b_real + 4 and int(v_base[3]) > max_b_ov + 8:
                    break
                v = v_base + eval_uid_subset_fast(grp["mix_uids"], grp["cand_map"], tt, tl, ctx)
                evals.append((tt, tl, int(v[0]), int(v[1]), int(v[2]), int(v[3])))

    out = {}
    for bname, (b_real, b_ov) in budget_pairs.items():
        feas = [r for r in evals if r[3] <= b_real and r[5] <= b_ov]
        if feas:
            best = max(feas, key=lambda r: (r[2], r[4], -(r[3] + r[5]), r[0] + r[1]))
            feasible = True
        else:
            best = max(evals, key=lambda r: (-max(0, r[3] - b_real) - max(0, r[5] - b_ov), r[2], r[4], r[0] + r[1]))
            feasible = False
        if th_mode == "script2p":
            tt0, tl0 = best[0], best[1]
            t_idx = sorted(thai_cache)
            l_idx = sorted(lat_cache)
            i_t = t_idx.index(tt0)
            i_l = l_idx.index(tl0)
            t_lo = t_idx[max(0, i_t - 1)]
            t_hi = t_idx[min(len(t_idx) - 1, i_t + 1)]
            l_lo = l_idx[max(0, i_l - 1)]
            l_hi = l_idx[min(len(l_idx) - 1, i_l + 1)]
            fine_t = np.linspace(t_lo, t_hi, 7)
            fine_l = np.linspace(l_lo, l_hi, 7)
            fine_evals = list(evals)
            for ft in fine_t:
                ft = float(ft)
                vt = grp["empty_vec"] + eval_uid_subset_fast(grp["thai_uids"], grp["cand_map"], ft, 1e9, ctx)
                for fl in fine_l:
                    fl = float(fl)
                    v = vt + eval_uid_subset_fast(grp["lat_uids"], grp["cand_map"], 1e9, fl, ctx) + eval_uid_subset_fast(grp["mix_uids"], grp["cand_map"], ft, fl, ctx)
                    fine_evals.append((ft, fl, int(v[0]), int(v[1]), int(v[2]), int(v[3])))
            feas_f = [r for r in fine_evals if r[3] <= b_real and r[5] <= b_ov]
            if feas_f:
                best = max(feas_f, key=lambda r: (r[2], r[4], -(r[3] + r[5]), r[0] + r[1]))
                feasible = True
        out[bname] = {
            "feasible": feasible,
            "theta_thai": float(best[0]),
            "theta_latin": float(best[1]),
            "real_hits": int(best[2]),
            "real_fa": int(best[3]),
            "overall_hits": int(best[4]),
            "overall_fa": int(best[5])
        }
    return out


def candidate_pauc_real(df_sub: pd.DataFrame, scores: np.ndarray) -> float:
    sub = df_sub[df_sub["ref_split"] == "real"].copy()
    sub["score_oof"] = scores[df_sub["ref_split"].to_numpy() == "real"]
    n_slots = int(sub["id_utt_id"].nunique() * 50)
    _, pauc = ev.candidate_ranking_curve(sub, int(sub["ref_is_in_win"].sum()) or 1, max(1, n_slots))
    return float(pauc["pauc@0.001"])


def fit_l2_logreg_features(X_raw: np.ndarray, y: np.ndarray, w: np.ndarray, c_l2: float = 1.0, init_logits: np.ndarray | None = None, max_iter: int = 200, tol: float = 1e-7) -> dict:
    mu = X_raw.mean(axis=0)
    sd = X_raw.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    X = np.hstack([np.ones((len(X_raw), 1), dtype=float), (X_raw - mu) / sd])
    wt_vec = np.asarray(w, dtype=float)
    z0 = np.zeros(len(X_raw), dtype=float) if init_logits is None else np.asarray(init_logits, dtype=float)
    lam = 1.0 / max(1e-8, float(c_l2))

    def obj_grad(beta):
        z = z0 + X @ beta
        loss_vec = np.logaddexp(0.0, z) - y * z
        val = float(np.sum(wt_vec * loss_vec)) + 0.5 * lam * float(np.sum(beta[1:] ** 2))
        p = sigmoid(z)
        g = X.T @ (wt_vec * (p - y))
        g[1:] += lam * beta[1:]
        return val, g

    res = minimize(obj_grad, np.zeros(X.shape[1], dtype=float), jac=True, method="L-BFGS-B", options={"maxiter": 400, "ftol": 0.0, "gtol": 1e-8})
    beta = res.x
    _, g_final = obj_grad(beta)
    return {"beta": beta.tolist(), "mu": mu.tolist(), "sd": sd.tolist(), "grad_norm": float(np.linalg.norm(g_final)), "c_l2": c_l2}


def pred_l2_logreg_features(X_raw: np.ndarray, model: dict, init_logits: np.ndarray | None = None) -> np.ndarray:
    mu = np.asarray(model["mu"], dtype=float)
    sd = np.asarray(model["sd"], dtype=float)
    beta = np.asarray(model["beta"], dtype=float)
    X = np.hstack([np.ones((len(X_raw), 1), dtype=float), (X_raw - mu) / sd])
    z0 = np.zeros(len(X_raw), dtype=float) if init_logits is None else np.asarray(init_logits, dtype=float)
    return z0 + X @ beta


def fit_residual_gbdt(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    init_logits: np.ndarray,
    n_trees: int = 40,
    lr: float = 0.08,
    max_depth: int = 2,
    min_samples_leaf: int = 20,
    l2_leaf: float = 10.0,
    seed: int = 2026,
    pauc_alpha: float = 0.0,
    pauc_top_k: int = 60,
    pauc_tau: float = 0.5
) -> dict:
    z = np.asarray(init_logits, dtype=float).copy()
    w = np.asarray(w, dtype=float)
    y = np.asarray(y, dtype=float)
    pos_idx = np.where(y > 0.5)[0]
    neg_idx = np.where(y <= 0.5)[0]
    trees = []
    for m in range(n_trees):
        p = sigmoid(z)
        g = w * (p - y)
        h = np.clip(w * p * (1.0 - p), 1e-8, None)

        if pauc_alpha > 0.0 and len(pos_idx) > 0 and len(neg_idx) > 0:
            k_neg = min(pauc_top_k, len(neg_idx))
            top_neg_rel = np.argpartition(z[neg_idx], -k_neg)[-k_neg:]
            hard_neg = neg_idx[top_neg_rel]
            diff = (z[pos_idx][:, None] - z[hard_neg][None, :]) / pauc_tau
            sig = sigmoid(-diff)
            pair_w = w[pos_idx][:, None] * sig
            scale = pauc_alpha / (max(1e-8, w[pos_idx].sum()) * k_neg * pauc_tau)
            g_pos = -scale * pair_w.sum(axis=1)
            g_neg = scale * pair_w.sum(axis=0)
            h_pair = (sig * (1.0 - sig)) * (scale / pauc_tau) * w[pos_idx][:, None]
            g[pos_idx] += g_pos
            g[hard_neg] += g_neg
            h[pos_idx] += h_pair.sum(axis=1)
            h[hard_neg] += h_pair.sum(axis=0)

        target = -g / h
        tr = DecisionTreeRegressor(max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=seed + m)
        tr.fit(X, target, sample_weight=h)
        leaf_ids = tr.apply(X)
        leaf_vals = {}
        for lid in np.unique(leaf_ids):
            mask = leaf_ids == lid
            val = -float(g[mask].sum()) / (float(h[mask].sum()) + l2_leaf)
            leaf_vals[int(lid)] = float(np.clip(lr * val, -0.5, 0.5))
        for lid, val in leaf_vals.items():
            z[leaf_ids == lid] += val
        tr.tree_.value[:, 0, 0] = 0.0
        for lid, val in leaf_vals.items():
            tr.tree_.value[lid, 0, 0] = val
        trees.append(tr)

    return {"trees": trees, "n_trees": len(trees), "lr": lr, "max_depth": max_depth, "l2_leaf": l2_leaf, "pauc_alpha": pauc_alpha}


def pred_residual_gbdt(X: np.ndarray, model: dict, init_logits: np.ndarray) -> np.ndarray:
    z = np.asarray(init_logits, dtype=float).copy()
    for tr in model["trees"]:
        z += tr.predict(X)
    return z


def make_pred_df(df_cand: pd.DataFrame, score_oof: np.ndarray, th_thai: np.ndarray, th_latin: np.ndarray) -> pd.DataFrame:
    is_lat = df_cand["feat_is_latin"].to_numpy(dtype=int) == 1
    th_app = np.where(is_lat, th_latin, th_thai)
    return pd.DataFrame({
        "id_utt_id": df_cand["id_utt_id"],
        "id_cand_idx": df_cand["id_cand_idx"],
        "id_keyword": df_cand["id_keyword"],
        "id_outer_fold": df_cand["id_outer_fold"],
        "score_oof": np.asarray(score_oof, dtype=float),
        "theta_thai": np.asarray(th_thai, dtype=float),
        "theta_latin": np.asarray(th_latin, dtype=float),
        "theta_applied": th_app.astype(float)
    })


def run_nested_cv5_experiment(
    name: str,
    df_cand: pd.DataFrame,
    ctx: ev.EvalContext,
    budgets_by_fold: dict[int, dict[str, int]],
    fit_fn,
    pred_fn,
    configs: list[dict],
    th_mode: str = "script2p",
    np_ucb_scale: float = 0.0,
    save_headline: bool = True,
    skip_existing: bool = False
) -> dict:
    run_dir = os.path.join(HEADLINE_DIR, name) if save_headline else os.path.join(OUT_BASE, "ablations", name)
    rep_path = os.path.join(run_dir, "eval_report.json")
    if skip_existing and os.path.exists(rep_path):
        print(f"[{name:24s}] cached -> skipping", flush=True)
        return json.load(open(rep_path, encoding="utf-8"))
    t0 = time.time()
    folds = df_cand["id_outer_fold"].to_numpy(dtype=int)
    oof_scores = np.zeros(len(df_cand), dtype=float)
    th_t_map = {b: np.zeros(len(df_cand), dtype=float) for b in ("0.5x", "1.0x", "1.25x", "1.5x")}
    th_l_map = {b: np.zeros(len(df_cand), dtype=float) for b in ("0.5x", "1.0x", "1.25x", "1.5x")}
    fold_logs = []

    for f in range(5):
        tr_mask = folds != f
        te_mask = folds == f
        df_tr = df_cand[tr_mask].reset_index(drop=True)
        df_te = df_cand[te_mask].reset_index(drop=True)

        best_cfg = None
        best_inner_oof = None
        best_inner_metric = (-1.0, -1.0)
        for cfg in configs:
            inner_scores = np.zeros(len(df_tr), dtype=float)
            tr_folds = df_tr["id_outer_fold"].to_numpy(dtype=int)
            for k in sorted(set(tr_folds)):
                sub_tr = df_tr[tr_folds != k].reset_index(drop=True)
                sub_val = df_tr[tr_folds == k].reset_index(drop=True)
                m_k = fit_fn(sub_tr, cfg)
                inner_scores[tr_folds == k] = pred_fn(m_k, sub_val, cfg)
            if len(configs) == 1:
                best_cfg = cfg
                best_inner_oof = inner_scores
                break
            metric_pauc = candidate_pauc_real(df_tr, inner_scores)
            real_pos = df_tr["ref_split"].eq("real") & df_tr["ref_y_primary"]
            real_neg = df_tr["ref_split"].eq("real") & (~df_tr["ref_is_gold_listed"])
            gap = float(inner_scores[real_pos].mean() - inner_scores[real_neg].mean()) if real_pos.any() and real_neg.any() else 0.0
            key = (round(metric_pauc, 6), round(gap, 6))
            if key > best_inner_metric:
                best_inner_metric = key
                best_cfg = cfg
                best_inner_oof = inner_scores

        b_real_1x = budgets_by_fold[f]["real_fa"]
        b_ov_1x = budgets_by_fold[f]["overall_fa"]
        np_real_shrink = int(math.floor(np_ucb_scale * math.sqrt(max(1, b_real_1x)))) if np_ucb_scale > 0 else 0
        np_ov_shrink = int(math.floor(np_ucb_scale * math.sqrt(max(1, b_ov_1x)))) if np_ucb_scale > 0 else 0
        budget_pairs = {
            "0.5x": (max(0, int(round(0.5 * b_real_1x)) - np_real_shrink), max(0, int(round(0.5 * b_ov_1x)) - np_ov_shrink)),
            "1.0x": (max(0, b_real_1x - np_real_shrink), max(0, b_ov_1x - np_ov_shrink)),
            "1.25x": (max(0, int(round(1.25 * b_real_1x)) - np_real_shrink), max(0, int(round(1.25 * b_ov_1x)) - np_ov_shrink)),
            "1.5x": (max(0, int(round(1.5 * b_real_1x)) - np_real_shrink), max(0, int(round(1.5 * b_ov_1x)) - np_ov_shrink))
        }
        ot_uids = [u for u in ctx.utt_order if ctx.utt_meta[u]["fold"] != f]
        sel = select_threshold_2d_multi_budget(df_tr, ot_uids, best_inner_oof, ctx, budget_pairs, th_mode=th_mode)

        m_full = fit_fn(df_tr, best_cfg)
        oof_scores[te_mask] = pred_fn(m_full, df_te, best_cfg)
        for bname, sdict in sel.items():
            th_t_map[bname][te_mask] = sdict["theta_thai"]
            th_l_map[bname][te_mask] = sdict["theta_latin"]
        fold_logs.append({"fold": f, "cfg": best_cfg, "inner_pauc": best_inner_metric[0], "thresholds": sel})

    df_pred_1x = make_pred_df(df_cand, oof_scores, th_t_map["1.0x"], th_l_map["1.0x"])
    ref_map = {}
    for ref_name in ("v5_clean", "global_2p", "platt_1d"):
        hp = os.path.join(SHARED_DIR, f"baselines/hyps/{ref_name}/bias@50.jsonl")
        if os.path.exists(hp):
            ref_map[ref_name] = {r["utt_id"]: r["text"] for r in map(json.loads, open(hp, encoding="utf-8"))}

    hyps_path = os.path.join(HEADLINE_DIR, name, "bias@50.jsonl") if save_headline else None
    report_1x, _ = ev.evaluate_oof_predictions(df_pred_1x, ctx, out_hyps_path=hyps_path, ref_hyps_map=ref_map, include_norm_cer=save_headline)

    frontier = {}
    for bname in ("0.5x", "1.0x", "1.25x", "1.5x"):
        df_b = make_pred_df(df_cand, oof_scores, th_t_map[bname], th_l_map[bname])
        aligned_b = ev.align_predictions(df_b, ctx)
        hyps_b = ev.decode_aligned_predictions(aligned_b, ctx)
        rl_uids = [u for u in ctx.utt_order if ctx.utt_meta[u]["split"] == "real"]
        m_ov = ev.aggregate_fast_subset(hyps_b, ctx.utt_order, ctx)
        m_rl = ev.aggregate_fast_subset(hyps_b, rl_uids, ctx)
        frontier[bname] = {
            "real_hits": m_rl["gold_hits"],
            "real_recall": m_rl["entity_recall"],
            "real_fa": m_rl["fa"],
            "overall_hits": m_ov["gold_hits"],
            "overall_recall": m_ov["entity_recall"],
            "overall_fa": m_ov["fa"]
        }

    run_dir = os.path.join(HEADLINE_DIR, name) if save_headline else os.path.join(OUT_BASE, "ablations", name)
    os.makedirs(run_dir, exist_ok=True)
    pred_path = os.path.join(run_dir, "oof_preds.parquet")
    tmp_p = f"{pred_path}.{os.getpid()}.tmp"
    df_pred_1x.to_parquet(tmp_p, index=False)
    os.replace(tmp_p, pred_path)

    full_rep = {
        **report_1x,
        "method": name,
        "th_mode": th_mode,
        "np_ucb_scale": np_ucb_scale,
        "elapsed_s": round(time.time() - t0, 2),
        "fold_logs": fold_logs,
        "budget_frontier": frontier,
        "oof_preds_sha256": ev.sha256_file(pred_path),
        "hyps_sha256": ev.sha256_file(hyps_path) if hyps_path else None
    }
    rep_path = os.path.join(run_dir, "eval_report.json")
    ev.atomic_write_bytes(rep_path, (json.dumps(full_rep, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))

    ov = report_1x["metrics"]["slices"]["overall"]
    rl = report_1x["metrics"]["slices"]["real"]
    rth = report_1x["metrics"]["slices"]["real_thai"]
    rla = report_1x["metrics"]["slices"]["real_latin"]
    pt = report_1x["pauc"]["transcript_sweep"]["real"]["pauc"]
    print(
        f"[{name:24s}] real={rl['counts']['gold'][0]}/{rl['counts']['gold'][1]} ({100*rl['entity_recall']:.2f}%) "
        f"[Th {rth['gold_hits']}/{rth['n_gold']}, La {rla['gold_hits']}/{rla['n_gold']}] FA={rl['counts']['fired'][0]} | "
        f"ov={ov['counts']['gold'][0]}/{ov['counts']['gold'][1]} FA={ov['counts']['fired'][0]} CER={100*ov['cer']:.2f}% | "
        f"pAUC_rl@1e-3={pt['pauc@0.001']:.4f} ({full_rep['elapsed_s']:.1f}s)",
        flush=True
    )
    return full_rep
