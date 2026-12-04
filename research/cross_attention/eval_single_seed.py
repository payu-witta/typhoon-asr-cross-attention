from __future__ import annotations
import argparse
import json
import math
import os
import re
import sys
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (ROOT, os.path.join(ROOT, "boosting"), SCRIPT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from research import paths as _paths
from evaluate_oof import (
    EvalContext,
    aggregate_fast_subset,
    candidate_ranking_curve,
    decode_aligned_predictions,
    default_bench_dir,
    evaluate_oof_predictions
)

CACHE_OUT = str(_paths.CHECKPOINTS_DIR)
SHARED_DIR = str(_paths.ARTIFACTS_DIR)
WORKERS_OUT = str(_paths.ARTIFACTS_DIR / "cross_attention")
LAT_RE = re.compile(r"[A-Za-z]")


def make_fast_utt_table(df_sub: pd.DataFrame, scores: np.ndarray, ctx: EvalContext):
    is_lat = df_sub["id_keyword"].astype(str).apply(lambda s: bool(LAT_RE.search(s))).to_numpy(dtype=bool)
    uids = df_sub["id_utt_id"].tolist()
    kws = df_sub["id_keyword"].astype(str).tolist()
    t0s = df_sub["id_t0"].to_numpy(dtype=int)
    t1s = df_sub["id_t1"].to_numpy(dtype=int)

    by_utt = {}
    for i, uid in enumerate(uids):
        by_utt.setdefault(uid, []).append((float(scores[i]), bool(is_lat[i]), kws[i], int(t0s[i]), int(t1s[i])))
    for uid in by_utt:
        by_utt[uid].sort(key=lambda x: -x[0])

    inner_uids = sorted(set(ctx.utt_order) & set(df_sub["id_utt_id"].unique()))
    return by_utt, inner_uids


def eval_threshold_pair(th_thai: float, th_lat: float, by_utt: dict, uid_list: list[str], ctx: EvalContext, count_cache: dict) -> dict:
    gh = gt = fa = dt = 0
    r_gh = r_gt = r_fa = r_dt = 0
    for uid in uid_list:
        cands = by_utt.get(uid)
        if not cands:
            c = ctx.fast_utt_counts(uid, ctx.utt_meta[uid]["base_text"])
        else:
            passed = [x for x in cands if x[0] >= (th_lat if x[1] else th_thai)]
            if not passed:
                c = ctx.fast_utt_counts(uid, ctx.utt_meta[uid]["base_text"])
            else:
                taken = []
                for sc, _, kw, t0, t1 in passed:
                    if all(t1 < tt0 or t0 > tt1 for _, tt0, tt1, _ in taken):
                        taken.append((kw, t0, t1, sc))
                acc = sorted(taken, key=lambda x: x[1])
                key = (uid, tuple((k, t0, t1) for k, t0, t1, _ in acc))
                c = count_cache.get(key)
                if c is None:
                    b_list = [{"keyword": k, "p": max(1e-4, min(0.999, 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, sc)))))), "t0": t0, "t1": t1} for k, t0, t1, sc in acc]
                    hyp = ctx.transplant_cached(uid, b_list)
                    c = ctx.fast_utt_counts(uid, hyp)
                    count_cache[key] = c
        gh += c["gold_hits"]
        gt += c["gold_total"]
        fa += c["fa"]
        dt += c["dist_total"]
        if ctx.utt_meta[uid]["split"] == "real":
            r_gh += c["gold_hits"]
            r_gt += c["gold_total"]
            r_fa += c["fa"]
            r_dt += c["dist_total"]
    return {
        "real_hits": r_gh,
        "real_total": r_gt,
        "real_fa": r_fa,
        "overall_hits": gh,
        "overall_total": gt,
        "overall_fa": fa
    }


def select_inner_thresholds(df_inner: pd.DataFrame, inner_scores: np.ndarray, ctx: EvalContext, budget_real: int, budget_overall: int, count_cache: dict) -> tuple[float, float, dict]:
    by_utt, inner_uids = make_fast_utt_table(df_inner, inner_scores, ctx)
    inner_folds = set(df_inner["id_outer_fold"].unique())
    all_inner_uids = [u for u in ctx.utt_order if ctx.utt_meta[u]["fold"] in inner_folds]

    is_lat = df_inner["id_keyword"].astype(str).apply(lambda s: bool(LAT_RE.search(s))).to_numpy(dtype=bool)
    is_dist = df_inner["ref_is_scored_distractor"].to_numpy(dtype=bool)
    is_pos = df_inner["ref_is_in_win"].to_numpy(dtype=bool)

    def make_grid(mask_scr: np.ndarray) -> list[float]:
        sc_pos = inner_scores[mask_scr & is_pos]
        sc_dist = np.sort(inner_scores[mask_scr & is_dist])[::-1]
        pts = set()
        if len(sc_dist):
            for idx in range(min(40, len(sc_dist))):
                pts.add(float(sc_dist[idx]) + 1e-6)
                pts.add(float(sc_dist[idx]) - 1e-6)
        if len(sc_pos):
            for q in np.linspace(0.05, 0.95, 25):
                pts.add(float(np.quantile(sc_pos, q)))
        pts.add(0.0)
        pts.add(float(inner_scores[mask_scr].max()) + 1.0 if mask_scr.any() else 1.0)
        vals = sorted(pts)
        thinned = [vals[0]]
        for v in vals[1:]:
            if v - thinned[-1] > 0.015:
                thinned.append(v)
        return thinned

    th_grid = make_grid(~is_lat)
    la_grid = make_grid(is_lat)

    best = None
    best_pair = (0.0, 0.0)

    coarse_th = [th_grid[i] for i in np.linspace(0, len(th_grid) - 1, min(22, len(th_grid)), dtype=int)]
    coarse_la = [la_grid[i] for i in np.linspace(0, len(la_grid) - 1, min(18, len(la_grid)), dtype=int)]

    def is_better(m_cur, p_cur, m_best, p_best):
        key_cur = (m_cur["real_hits"], m_cur["overall_hits"], -m_cur["overall_fa"], -m_cur["real_fa"], -(abs(p_cur[0]) + abs(p_cur[1])))
        key_best = (m_best["real_hits"], m_best["overall_hits"], -m_best["overall_fa"], -m_best["real_fa"], -(abs(p_best[0]) + abs(p_best[1])))
        return key_cur > key_best

    for tt in coarse_th:
        for tl in coarse_la:
            m = eval_threshold_pair(tt, tl, by_utt, all_inner_uids, ctx, count_cache)
            if m["real_fa"] <= budget_real and m["overall_fa"] <= budget_overall:
                if best is None or is_better(m, (tt, tl), best, best_pair):
                    best = m
                    best_pair = (tt, tl)

    if best is None:
        for tt in coarse_th:
            for tl in coarse_la:
                m = eval_threshold_pair(tt, tl, by_utt, all_inner_uids, ctx, count_cache)
                key_cur = (-m["real_fa"], -m["overall_fa"], m["real_hits"], m["overall_hits"])
                if best is None or key_cur > (-best["real_fa"], -best["overall_fa"], best["real_hits"], best["overall_hits"]):
                    best = m
                    best_pair = (tt, tl)
        return best_pair[0], best_pair[1], best

    tt_cur, tl_cur = best_pair
    for _ in range(2):
        for tt in th_grid:
            m = eval_threshold_pair(tt, tl_cur, by_utt, all_inner_uids, ctx, count_cache)
            if m["real_fa"] <= budget_real and m["overall_fa"] <= budget_overall:
                if is_better(m, (tt, tl_cur), best, best_pair):
                    best = m
                    best_pair = (tt, tl_cur)
        tt_cur = best_pair[0]
        for tl in la_grid:
            m = eval_threshold_pair(tt_cur, tl, by_utt, all_inner_uids, ctx, count_cache)
            if m["real_fa"] <= budget_real and m["overall_fa"] <= budget_overall:
                if is_better(m, (tt_cur, tl), best, best_pair):
                    best = m
                    best_pair = (tt_cur, tl)
        tl_cur = best_pair[1]

    return float(best_pair[0]), float(best_pair[1]), best


def fit_v5_c2_combiner(df_tr: pd.DataFrame, z_c2_tr: np.ndarray, C: float, real_w: float) -> LogisticRegression:
    mask = (df_tr["ref_is_in_win"] | df_tr["ref_is_scored_distractor"]).to_numpy()
    zv5 = df_tr.loc[mask, "feat_v5_raw_logit"].to_numpy(dtype=float)
    zc2 = z_c2_tr[mask]
    lat = df_tr.loc[mask, "feat_is_latin"].to_numpy(dtype=float)
    X = np.column_stack([zv5, zc2, lat, zv5 * lat, zc2 * lat])
    y = df_tr.loc[mask, "ref_is_in_win"].astype(int).to_numpy()
    sw = np.where(df_tr.loc[mask, "ref_split"].to_numpy() == "real", real_w, 1.0)
    lr = LogisticRegression(C=C, max_iter=500)
    lr.fit(X, y, sample_weight=sw)
    return lr


def score_v5_c2_combiner(lr: LogisticRegression, df_ev: pd.DataFrame, z_c2_ev: np.ndarray) -> np.ndarray:
    zv5 = df_ev["feat_v5_raw_logit"].to_numpy(dtype=float)
    lat = df_ev["feat_is_latin"].to_numpy(dtype=float)
    X = np.column_stack([zv5, z_c2_ev, lat, zv5 * lat, z_c2_ev * lat])
    return lr.decision_function(X)


def select_v5_c2_hyperparams_inner(df_outer_tr: pd.DataFrame, inner_c2_vec: np.ndarray, ctx: EvalContext) -> tuple[float, float]:
    outer_tr_folds = sorted(df_outer_tr["id_outer_fold"].unique())
    best_cfg = (0.25, 3.0)
    best_score = -1.0
    for C in [0.05, 0.1, 0.25, 0.5, 1.0]:
        for real_w in [1.0, 2.0, 3.0]:
            oof_in = np.zeros(len(df_outer_tr), dtype=float)
            for jf in outer_tr_folds:
                tr_m = (df_outer_tr["id_outer_fold"] != jf).to_numpy()
                va_m = (df_outer_tr["id_outer_fold"] == jf).to_numpy()
                lr = fit_v5_c2_combiner(df_outer_tr[tr_m], inner_c2_vec[tr_m], C, real_w)
                oof_in[va_m] = score_v5_c2_combiner(lr, df_outer_tr[va_m], inner_c2_vec[va_m])
            sub = df_outer_tr[["id_utt_id", "id_cand_idx", "ref_is_in_win", "ref_matched_mention_idx", "ref_is_scored_distractor", "ref_split"]].copy()
            sub["score_oof"] = oof_in
            sub_real = sub[sub["ref_split"] == "real"]
            rl_uids = [u for u in ctx.utt_order if ctx.utt_meta[u]["fold"] in outer_tr_folds and ctx.utt_meta[u]["split"] == "real"]
            rl_gold = sum(len(ctx.utt_meta[u]["gold_ents"]) for u in rl_uids)
            rl_dist = sum(len(ctx.utt_meta[u]["dist_forms_list"]) for u in rl_uids)
            _, pauc = candidate_ranking_curve(sub_real, rl_gold, rl_dist)
            sc = pauc["pauc@0.001"] + 0.5 * pauc["pauc@0.002"]
            if sc > best_score:
                best_score = sc
                best_cfg = (C, real_w)
    return best_cfg


def run_gbdt_cv5(df: pd.DataFrame, inner_oof: np.ndarray, outer_oof: np.ndarray, ctx: EvalContext, budgets: dict, use_c2: bool, count_cache: dict) -> pd.DataFrame:
    v5_cols = [f"feat_v5_{i:02d}" for i in range(55)]
    out_scores = np.zeros(len(df), dtype=float)
    th_thai_col = np.zeros(len(df), dtype=float)
    th_lat_col = np.zeros(len(df), dtype=float)

    for k in range(5):
        tr_m = (df["id_outer_fold"] != k).to_numpy()
        va_m = (df["id_outer_fold"] == k).to_numpy()
        df_tr = df[tr_m]
        inner_folds = [f for f in range(5) if f != k]
        inner_scores = np.zeros(len(df_tr), dtype=float)

        for jf in inner_folds:
            itr_m = (df_tr["id_outer_fold"] != jf).to_numpy()
            iva_m = (df_tr["id_outer_fold"] == jf).to_numpy()
            fit_mask = itr_m & (df_tr["ref_is_in_win"] | df_tr["ref_is_scored_distractor"]).to_numpy()
            X_itr = df_tr.loc[fit_mask, v5_cols].to_numpy(dtype=float)
            if use_c2:
                X_itr = np.column_stack([X_itr, inner_oof[k, tr_m][fit_mask]])
            y_itr = df_tr.loc[fit_mask, "ref_is_in_win"].astype(int).to_numpy()
            clf = HistGradientBoostingClassifier(max_iter=200, max_depth=4, min_samples_leaf=20, l2_regularization=1.0, random_state=2026 + 10 * k + jf)
            clf.fit(X_itr, y_itr)
            X_iva = df_tr.loc[iva_m, v5_cols].to_numpy(dtype=float)
            if use_c2:
                X_iva = np.column_stack([X_iva, inner_oof[k, tr_m][iva_m]])
            p_iva = np.clip(clf.predict_proba(X_iva)[:, 1], 1e-6, 1.0 - 1e-6)
            inner_scores[iva_m] = np.log(p_iva / (1.0 - p_iva))

        b_real = int(budgets[str(k)]["real_fa"])
        b_ov = int(budgets[str(k)]["overall_fa"])
        tt, tl, _ = select_inner_thresholds(df_tr, inner_scores, ctx, b_real, b_ov, count_cache)

        fit_full = (df_tr["ref_is_in_win"] | df_tr["ref_is_scored_distractor"]).to_numpy()
        X_full = df_tr.loc[fit_full, v5_cols].to_numpy(dtype=float)
        if use_c2:
            X_full = np.column_stack([X_full, inner_oof[k, tr_m][fit_full]])
        y_full = df_tr.loc[fit_full, "ref_is_in_win"].astype(int).to_numpy()
        clf_full = HistGradientBoostingClassifier(max_iter=200, max_depth=4, min_samples_leaf=20, l2_regularization=1.0, random_state=2026 + k)
        clf_full.fit(X_full, y_full)

        X_va = df.loc[va_m, v5_cols].to_numpy(dtype=float)
        if use_c2:
            X_va = np.column_stack([X_va, outer_oof[va_m]])
        p_va = np.clip(clf_full.predict_proba(X_va)[:, 1], 1e-6, 1.0 - 1e-6)
        out_scores[va_m] = np.log(p_va / (1.0 - p_va))
        th_thai_col[va_m] = tt
        th_lat_col[va_m] = tl

    return pd.DataFrame({
        "id_utt_id": df["id_utt_id"],
        "id_cand_idx": df["id_cand_idx"],
        "score_oof": out_scores,
        "theta_thai": th_thai_col,
        "theta_latin": th_lat_col
    })


def run_source_heldout(df: pd.DataFrame, src_scores: np.ndarray, ctx: EvalContext) -> dict:
    v5_hyps = {r["utt_id"]: r["text"] for r in map(json.loads, open(os.path.join(SHARED_DIR, "baselines", "hyps", "v5_clean", "bias@50.jsonl"), encoding="utf-8"))}

    res = {}
    for name, ev_src in [("dir1_to_real_a", "real_a"), ("dir2_to_real_c", "real_c")]:
        ev_m = (df["ref_source_corpus"] == ev_src).to_numpy()
        df_ev = df[ev_m]
        ev_uids = [u for u in ctx.utt_order if ctx.utt_meta[u]["source_corpus"] == ev_src]
        v5_ev_m = aggregate_fast_subset(v5_hyps, ev_uids, ctx)

        ev_sub = df_ev[["id_utt_id", "id_cand_idx", "ref_is_in_win", "ref_matched_mention_idx", "ref_is_scored_distractor", "ref_split"]].copy()
        ev_sub["score_oof"] = src_scores[ev_m]
        ev_gold = sum(len(ctx.utt_meta[u]["gold_ents"]) for u in ev_uids)
        ev_dist = sum(len(ctx.utt_meta[u]["dist_forms_list"]) for u in ev_uids)
        _, c2_pauc = candidate_ranking_curve(ev_sub, ev_gold, ev_dist)

        v5_sub = ev_sub.copy()
        v5_sub["score_oof"] = df_ev["feat_v5_raw_logit"].to_numpy(dtype=float)
        _, v5_pauc = candidate_ranking_curve(v5_sub, ev_gold, ev_dist)

        blend_sub = ev_sub.copy()
        blend_sub["score_oof"] = df_ev["feat_v5_raw_logit"].to_numpy(dtype=float) + src_scores[ev_m]
        _, blend_pauc = candidate_ranking_curve(blend_sub, ev_gold, ev_dist)

        res[name] = {
            "n_ev_utts": len(ev_uids),
            "ev_gold": ev_gold,
            "v5_ev_recall": v5_ev_m["entity_recall"],
            "v5_ev_fa": v5_ev_m["fa"],
            "v5_cand_pauc": v5_pauc,
            "c2_standalone_cand_pauc": c2_pauc,
            "v5_plus_1x_c2_cand_pauc": blend_pauc
        }
    return res


def main():
    os.makedirs(WORKERS_OUT, exist_ok=True)
    bench_dir = default_bench_dir()
    ctx = EvalContext(bench_dir)
    df = ctx.df_cand

    raw = np.load(os.path.join(CACHE_OUT, "c2_cv5_raw_scores.npz"))
    outer_oof = raw["outer_oof"]
    inner_oof = raw["inner_oof"]
    src_scores = raw["src_scores"]

    baselines = json.load(open(os.path.join(SHARED_DIR, "baselines", "baselines_summary.json"), encoding="utf-8"))
    budgets = baselines["budgets_by_outer_fold"]

    ref_map = {}
    for name in ["v5_clean", "global_2p", "platt_1d"]:
        hp = os.path.join(SHARED_DIR, "baselines", "hyps", name, "bias@50.jsonl")
        ref_map[name] = {r["utt_id"]: r["text"] for r in map(json.loads, open(hp, encoding="utf-8"))}

    count_cache = {}
    summary = {}

    print("=== 1. Evaluating c2_standalone (5-fold nested CV) ===", flush=True)
    th_thai = np.zeros(len(df), dtype=float)
    th_lat = np.zeros(len(df), dtype=float)
    fold_params_c2 = []
    for k in range(5):
        tr_m = (df["id_outer_fold"] != k).to_numpy()
        va_m = (df["id_outer_fold"] == k).to_numpy()
        tt, tl, m_in = select_inner_thresholds(df[tr_m], inner_oof[k, tr_m], ctx, int(budgets[str(k)]["real_fa"]), int(budgets[str(k)]["overall_fa"]), count_cache)
        th_thai[va_m] = tt
        th_lat[va_m] = tl
        fold_params_c2.append({"fold": k, "theta_thai": tt, "theta_latin": tl, "inner": m_in})
    df_c2 = pd.DataFrame({"id_utt_id": df["id_utt_id"], "id_cand_idx": df["id_cand_idx"], "score_oof": outer_oof, "theta_thai": th_thai, "theta_latin": th_lat})
    df_c2.to_parquet(os.path.join(WORKERS_OUT, "c2_standalone_oof_preds.parquet"), index=False)
    rep_c2, _ = evaluate_oof_predictions(df_c2, ctx, out_hyps_path=os.path.join(WORKERS_OUT, "headline_hyps", "c2_standalone", "bias@50.jsonl"), ref_hyps_map=ref_map, include_norm_cer=True)
    rep_c2["fold_params"] = fold_params_c2
    with open(os.path.join(WORKERS_OUT, "c2_standalone_eval.json"), "w", encoding="utf-8") as f:
        json.dump(rep_c2, f, indent=2, ensure_ascii=False)
    summary["c2_standalone"] = {
        "real_hits": rep_c2["metrics"]["slices"]["real"]["counts"]["gold"],
        "real_recall": rep_c2["metrics"]["slices"]["real"]["entity_recall"],
        "real_fa": rep_c2["metrics"]["slices"]["real"]["counts"]["fired"],
        "overall_hits": rep_c2["metrics"]["slices"]["overall"]["counts"]["gold"],
        "overall_fa": rep_c2["metrics"]["slices"]["overall"]["counts"]["fired"],
        "real_pauc_cand": rep_c2["pauc"]["candidate_ranking"]["real"]["pauc"],
        "real_pauc_tr": rep_c2["pauc"]["transcript_sweep"]["real"]["pauc"]
    }
    print("c2_standalone:", json.dumps(summary["c2_standalone"], indent=2), flush=True)

    print("\n=== 2. Evaluating v5_plus_c2 (5-fold nested CV) ===", flush=True)
    v5c2_scores = np.zeros(len(df), dtype=float)
    v5c2_inner_oof = np.zeros((5, len(df)), dtype=float)
    th_thai2 = np.zeros(len(df), dtype=float)
    th_lat2 = np.zeros(len(df), dtype=float)
    fold_params_v5c2 = []
    for k in range(5):
        tr_m = (df["id_outer_fold"] != k).to_numpy()
        va_m = (df["id_outer_fold"] == k).to_numpy()
        df_tr = df[tr_m]
        C_best, rw_best = select_v5_c2_hyperparams_inner(df_tr, inner_oof[k, tr_m], ctx)

        inner_comb = np.zeros(len(df_tr), dtype=float)
        for jf in sorted(df_tr["id_outer_fold"].unique()):
            itr_m = (df_tr["id_outer_fold"] != jf).to_numpy()
            iva_m = (df_tr["id_outer_fold"] == jf).to_numpy()
            lr_j = fit_v5_c2_combiner(df_tr[itr_m], inner_oof[k, tr_m][itr_m], C_best, rw_best)
            inner_comb[iva_m] = score_v5_c2_combiner(lr_j, df_tr[iva_m], inner_oof[k, tr_m][iva_m])
        v5c2_inner_oof[k, tr_m] = inner_comb

        tt, tl, m_in = select_inner_thresholds(df_tr, inner_comb, ctx, int(budgets[str(k)]["real_fa"]), int(budgets[str(k)]["overall_fa"]), count_cache)
        lr_full = fit_v5_c2_combiner(df_tr, inner_oof[k, tr_m], C_best, rw_best)
        v5c2_scores[va_m] = score_v5_c2_combiner(lr_full, df[va_m], outer_oof[va_m])
        th_thai2[va_m] = tt
        th_lat2[va_m] = tl
        fold_params_v5c2.append({"fold": k, "C": C_best, "real_w": rw_best, "coef": [float(x) for x in lr_full.coef_[0]], "intercept": float(lr_full.intercept_[0]), "theta_thai": tt, "theta_latin": tl, "inner": m_in})

    df_v5c2 = pd.DataFrame({"id_utt_id": df["id_utt_id"], "id_cand_idx": df["id_cand_idx"], "score_oof": v5c2_scores, "theta_thai": th_thai2, "theta_latin": th_lat2})
    df_v5c2.to_parquet(os.path.join(WORKERS_OUT, "v5_plus_c2_oof_preds.parquet"), index=False)
    rep_v5c2, hyps_v5c2 = evaluate_oof_predictions(df_v5c2, ctx, out_hyps_path=os.path.join(WORKERS_OUT, "headline_hyps", "v5_plus_c2", "bias@50.jsonl"), ref_hyps_map=ref_map, include_norm_cer=True)
    rep_v5c2["fold_params"] = fold_params_v5c2
    with open(os.path.join(WORKERS_OUT, "v5_plus_c2_eval.json"), "w", encoding="utf-8") as f:
        json.dump(rep_v5c2, f, indent=2, ensure_ascii=False)
    summary["v5_plus_c2"] = {
        "real_hits": rep_v5c2["metrics"]["slices"]["real"]["counts"]["gold"],
        "real_recall": rep_v5c2["metrics"]["slices"]["real"]["entity_recall"],
        "real_fa": rep_v5c2["metrics"]["slices"]["real"]["counts"]["fired"],
        "real_thai_recall": rep_v5c2["metrics"]["slices"]["real_thai"]["entity_recall"],
        "real_latin_recall": rep_v5c2["metrics"]["slices"]["real_latin"]["entity_recall"],
        "overall_hits": rep_v5c2["metrics"]["slices"]["overall"]["counts"]["gold"],
        "overall_fa": rep_v5c2["metrics"]["slices"]["overall"]["counts"]["fired"],
        "real_pauc_cand": rep_v5c2["pauc"]["candidate_ranking"]["real"]["pauc"],
        "real_pauc_tr": rep_v5c2["pauc"]["transcript_sweep"]["real"]["pauc"],
        "bootstrap_vs_v5": rep_v5c2["bootstrap_vs"]["v5_clean"]["deltas"]["real_recall"],
        "bootstrap_vs_g2": rep_v5c2["bootstrap_vs"]["global_2p"]["deltas"]["real_recall"],
        "bootstrap_vs_p1": rep_v5c2["bootstrap_vs"]["platt_1d"]["deltas"]["real_recall"]
    }
    print("v5_plus_c2:", json.dumps(summary["v5_plus_c2"], indent=2), flush=True)

    print("\n=== 3. FA Budget Sweep on v5_plus_c2 ({0.5x, 1.0x, 1.25x, 1.5x}) ===", flush=True)
    sweep_res = {}
    for mult in [0.5, 1.0, 1.25, 1.5]:
        tt_s = np.zeros(len(df), dtype=float)
        tl_s = np.zeros(len(df), dtype=float)
        for k in range(5):
            tr_m = (df["id_outer_fold"] != k).to_numpy()
            va_m = (df["id_outer_fold"] == k).to_numpy()
            b_r = int(math.floor(int(budgets[str(k)]["real_fa"]) * mult))
            b_o = int(math.floor(int(budgets[str(k)]["overall_fa"]) * mult))
            tt, tl, _ = select_inner_thresholds(df[tr_m], v5c2_inner_oof[k, tr_m], ctx, b_r, b_o, count_cache)
            tt_s[va_m] = tt
            tl_s[va_m] = tl
        df_sw = pd.DataFrame({"id_utt_id": df["id_utt_id"], "id_cand_idx": df["id_cand_idx"], "score_oof": v5c2_scores, "theta_thai": tt_s, "theta_latin": tl_s})
        rep_sw, _ = evaluate_oof_predictions(df_sw, ctx, out_hyps_path=None, ref_hyps_map=None, include_norm_cer=False)
        sweep_res[f"{mult}x"] = {
            "real_hits": rep_sw["metrics"]["slices"]["real"]["counts"]["gold"],
            "real_recall": rep_sw["metrics"]["slices"]["real"]["entity_recall"],
            "real_fa": rep_sw["metrics"]["slices"]["real"]["counts"]["fired"],
            "overall_hits": rep_sw["metrics"]["slices"]["overall"]["counts"]["gold"],
            "overall_fa": rep_sw["metrics"]["slices"]["overall"]["counts"]["fired"]
        }
    summary["fa_sweep_v5_plus_c2"] = sweep_res
    print("FA sweep:", json.dumps(sweep_res, indent=2), flush=True)

    print("\n=== 4. Stage 2 GBDT Ablation (gbdt_55 vs gbdt_55_plus_c2) ===", flush=True)
    df_g55 = run_gbdt_cv5(df, inner_oof, outer_oof, ctx, budgets, use_c2=False, count_cache=count_cache)
    rep_g55, hyps_g55 = evaluate_oof_predictions(df_g55, ctx, out_hyps_path=None, ref_hyps_map=ref_map, include_norm_cer=False)

    df_g55c2 = run_gbdt_cv5(df, inner_oof, outer_oof, ctx, budgets, use_c2=True, count_cache=count_cache)
    ref_map_g55 = dict(ref_map)
    ref_map_g55["gbdt_55_only"] = hyps_g55
    rep_g55c2, _ = evaluate_oof_predictions(df_g55c2, ctx, out_hyps_path=os.path.join(WORKERS_OUT, "headline_hyps", "gbdt55_plus_c2", "bias@50.jsonl"), ref_hyps_map=ref_map_g55, include_norm_cer=True)
    df_g55c2.to_parquet(os.path.join(WORKERS_OUT, "gbdt55_plus_c2_oof_preds.parquet"), index=False)
    with open(os.path.join(WORKERS_OUT, "gbdt55_plus_c2_eval.json"), "w", encoding="utf-8") as f:
        json.dump(rep_g55c2, f, indent=2, ensure_ascii=False)

    summary["gbdt_ablation"] = {
        "gbdt_55_only": {
            "real_hits": rep_g55["metrics"]["slices"]["real"]["counts"]["gold"],
            "real_recall": rep_g55["metrics"]["slices"]["real"]["entity_recall"],
            "real_fa": rep_g55["metrics"]["slices"]["real"]["counts"]["fired"],
            "overall_hits": rep_g55["metrics"]["slices"]["overall"]["counts"]["gold"],
            "overall_fa": rep_g55["metrics"]["slices"]["overall"]["counts"]["fired"],
            "real_pauc_cand": rep_g55["pauc"]["candidate_ranking"]["real"]["pauc"],
            "real_pauc_tr": rep_g55["pauc"]["transcript_sweep"]["real"]["pauc"]
        },
        "gbdt_55_plus_c2": {
            "real_hits": rep_g55c2["metrics"]["slices"]["real"]["counts"]["gold"],
            "real_recall": rep_g55c2["metrics"]["slices"]["real"]["entity_recall"],
            "real_fa": rep_g55c2["metrics"]["slices"]["real"]["counts"]["fired"],
            "overall_hits": rep_g55c2["metrics"]["slices"]["overall"]["counts"]["gold"],
            "overall_fa": rep_g55c2["metrics"]["slices"]["overall"]["counts"]["fired"],
            "real_pauc_cand": rep_g55c2["pauc"]["candidate_ranking"]["real"]["pauc"],
            "real_pauc_tr": rep_g55c2["pauc"]["transcript_sweep"]["real"]["pauc"],
            "bootstrap_vs_g2": rep_g55c2["bootstrap_vs"]["global_2p"]["deltas"]["real_recall"],
            "bootstrap_vs_p1": rep_g55c2["bootstrap_vs"]["platt_1d"]["deltas"]["real_recall"],
            "bootstrap_vs_g55": rep_g55c2["bootstrap_vs"]["gbdt_55_only"]["deltas"]["real_recall"]
        }
    }
    print("GBDT ablation:", json.dumps(summary["gbdt_ablation"], indent=2), flush=True)

    print("\n=== 5. Source-Held-Out Check (real_a <-> real_c) ===", flush=True)
    src_res = run_source_heldout(df, src_scores, ctx)
    summary["source_held_out"] = src_res
    print("Source-held-out:", json.dumps(src_res, indent=2), flush=True)

    with open(os.path.join(WORKERS_OUT, "cv5_c2_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\nSaved full CV5 evaluation summary.", flush=True)


if __name__ == "__main__":
    main()
