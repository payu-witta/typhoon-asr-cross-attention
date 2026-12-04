from __future__ import annotations
import gzip
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import numpy as np
import pandas as pd
import torch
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
    ENV_SCORER_PY,
    EvalContext,
    REPO_ROOT,
    aggregate_fast_subset,
    atomic_write_bytes,
    candidate_ranking_curve,
    compute_curve_pauc,
    default_bench_dir,
    evaluate_oof_predictions,
    sha256_file
)
from eval_single_seed import fit_v5_c2_combiner, score_v5_c2_combiner
from train_span_verifier import make_cached_alias_fn
from fusion_and_stress import (
    build_b3_inv_matrix,
    build_secondary_cand_df,
    fit_additive_llr,
    np_shrink_budget,
    predict_additive_llr,
    sigmoid
)

ACOUSTICS_DIR = str(_paths.ACOUSTICS_CACHE / "acoustics")
CACHE_OUT = str(_paths.CHECKPOINTS_DIR)
SHARED_DIR = str(_paths.ARTIFACTS_DIR)
SPLITS_DIR = str(_paths.SPLITS_DIR)
WORKERS_OUT = str(_paths.ARTIFACTS_DIR / "cross_attention")
SANITY_CV5_DIR = os.path.join(WORKERS_OUT, "sanity_hyps", "cv5")
SANITY_SRC_DIR = os.path.join(WORKERS_OUT, "sanity_hyps", "source_heldout")
TRACE_ROOT = str(_paths.SECONDARY_TRACES_DIR)
LAT_RE = re.compile(r"[A-Za-z]")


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
    return cols


def load_all_seed_scores(cache_dir: str) -> dict[int, dict]:
    s26 = np.load(os.path.join(cache_dir, "c2_cv5_raw_scores.npz"))
    s27 = np.load(os.path.join(cache_dir, "c2_raw_scores_s2027.npz"))
    s28 = np.load(os.path.join(cache_dir, "c2_raw_scores_s2028.npz"))
    return {
        2026: {k: s26[k] for k in s26.files},
        2027: {k: s27[k] for k in s27.files},
        2028: {k: s28[k] for k in s28.files}
    }


def select_thresholds_on_uids(df_sub: pd.DataFrame, uid_list: list[str], scores: np.ndarray, ctx: EvalContext, budget_real: int, budget_ov: int, mode: str = "script2p", count_cache: dict | None = None) -> tuple[float, float, dict]:
    if count_cache is None:
        count_cache = {}
    is_lat = df_sub["id_keyword"].astype(str).apply(lambda s: bool(LAT_RE.search(s))).to_numpy(dtype=bool)
    is_dist = df_sub["ref_is_scored_distractor"].to_numpy(dtype=bool)
    is_pos = df_sub["ref_is_in_win"].to_numpy(dtype=bool)

    by_utt = {}
    uids_col = df_sub["id_utt_id"].tolist()
    kws = df_sub["id_keyword"].astype(str).tolist()
    t0s = df_sub["id_t0"].to_numpy(dtype=int)
    t1s = df_sub["id_t1"].to_numpy(dtype=int)
    for i, u in enumerate(uids_col):
        by_utt.setdefault(u, []).append((float(scores[i]), bool(is_lat[i]), kws[i], int(t0s[i]), int(t1s[i])))
    for u in by_utt:
        by_utt[u].sort(key=lambda x: -x[0])

    def eval_pair(tt: float, tl: float) -> dict:
        gh = gt = fa = r_gh = r_gt = r_fa = 0
        for uid in uid_list:
            cands = by_utt.get(uid)
            if not cands:
                c = ctx.fast_utt_counts(uid, ctx.utt_meta[uid]["base_text"])
            else:
                passed = [x for x in cands if x[0] >= (tl if x[1] else tt)]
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
                        b_list = [{"keyword": k, "p": float(sigmoid(np.array([sc]))[0]), "t0": t0, "t1": t1} for k, t0, t1, sc in acc]
                        hyp = ctx.transplant_cached(uid, b_list)
                        c = ctx.fast_utt_counts(uid, hyp)
                        count_cache[key] = c
            gh += c["gold_hits"]
            gt += c["gold_total"]
            fa += c["fa"]
            if ctx.utt_meta[uid]["split"] == "real":
                r_gh += c["gold_hits"]
                r_gt += c["gold_total"]
                r_fa += c["fa"]
        return {"real_hits": r_gh, "real_total": r_gt, "real_fa": r_fa, "overall_hits": gh, "overall_total": gt, "overall_fa": fa}

    def make_grid(mask_scr: np.ndarray) -> list[float]:
        sc_pos = scores[mask_scr & is_pos]
        sc_dist = np.sort(scores[mask_scr & is_dist])[::-1]
        pts = set()
        if len(sc_dist):
            for idx in range(min(45, len(sc_dist))):
                pts.add(float(sc_dist[idx]) + 1e-5)
                pts.add(float(sc_dist[idx]) - 1e-5)
        if len(sc_pos):
            for q in np.linspace(0.05, 0.95, 25):
                pts.add(float(np.quantile(sc_pos, q)))
        pts.add(0.0)
        if mask_scr.any():
            pts.add(float(scores[mask_scr].max()) + 1.0)
        vals = sorted(pts)
        thinned = [vals[0]]
        for v in vals[1:]:
            if v - thinned[-1] > 0.015:
                thinned.append(v)
        return thinned

    if mode == "single":
        g1 = make_grid(np.ones(len(df_sub), dtype=bool))
        best = None
        best_th = 0.0
        for th in sorted(g1, reverse=True):
            m = eval_pair(th, th)
            if m["real_fa"] <= budget_real and m["overall_fa"] <= budget_ov:
                k = (m["real_hits"], m["overall_hits"], -m["overall_fa"], -m["real_fa"], -abs(th))
                if best is None or k > best[0]:
                    best = (k, m)
                    best_th = float(th)
        if best is None:
            for th in sorted(g1, reverse=True):
                m = eval_pair(th, th)
                k = (-m["real_fa"], -m["overall_fa"], m["real_hits"], m["overall_hits"])
                if best is None or k > best[0]:
                    best = (k, m)
                    best_th = float(th)
        return best_th, best_th, best[1]

    th_grid = make_grid(~is_lat)
    la_grid = make_grid(is_lat)
    c_th = [th_grid[i] for i in np.linspace(0, len(th_grid) - 1, min(22, len(th_grid)), dtype=int)]
    c_la = [la_grid[i] for i in np.linspace(0, len(la_grid) - 1, min(18, len(la_grid)), dtype=int)]

    def rank_key(m, tt, tl):
        return (m["real_hits"], m["overall_hits"], -m["overall_fa"], -m["real_fa"], -(abs(tt) + abs(tl)))

    best = None
    best_pair = (0.0, 0.0)
    for tt in c_th:
        for tl in c_la:
            m = eval_pair(tt, tl)
            if m["real_fa"] <= budget_real and m["overall_fa"] <= budget_ov:
                if best is None or rank_key(m, tt, tl) > rank_key(best, best_pair[0], best_pair[1]):
                    best = m
                    best_pair = (tt, tl)

    if best is None:
        for tt in c_th:
            for tl in c_la:
                m = eval_pair(tt, tl)
                if best is None or (-m["real_fa"], -m["overall_fa"], m["real_hits"], m["overall_hits"]) > (-best["real_fa"], -best["overall_fa"], best["real_hits"], best["overall_hits"]):
                    best = m
                    best_pair = (tt, tl)
        return float(best_pair[0]), float(best_pair[1]), best

    tt_cur, tl_cur = best_pair
    for _ in range(2):
        for tt in th_grid:
            m = eval_pair(tt, tl_cur)
            if m["real_fa"] <= budget_real and m["overall_fa"] <= budget_ov:
                if rank_key(m, tt, tl_cur) > rank_key(best, best_pair[0], best_pair[1]):
                    best = m
                    best_pair = (tt, tl_cur)
        tt_cur = best_pair[0]
        for tl in la_grid:
            m = eval_pair(tt_cur, tl)
            if m["real_fa"] <= budget_real and m["overall_fa"] <= budget_ov:
                if rank_key(m, tt_cur, tl) > rank_key(best, best_pair[0], best_pair[1]):
                    best = m
                    best_pair = (tt_cur, tl)
        tl_cur = best_pair[1]
    return float(best_pair[0]), float(best_pair[1]), best


def select_v5_c2_hp(df_tr: pd.DataFrame, tr_uids: list[str], inner_c2_vec: np.ndarray, ctx: EvalContext) -> tuple[float, float]:
    folds = sorted(df_tr["id_outer_fold"].unique())
    best_cfg = (0.25, 3.0)
    best_sc = -1.0
    rl_uids = [u for u in tr_uids if ctx.utt_meta[u]["split"] == "real"]
    rl_gold = sum(len(ctx.utt_meta[u]["gold_ents"]) for u in rl_uids)
    rl_dist = sum(len(ctx.utt_meta[u]["dist_forms_list"]) for u in rl_uids)
    for C in [0.05, 0.1, 0.25, 0.5, 1.0]:
        for real_w in [1.0, 2.0, 3.0]:
            oof_in = np.zeros(len(df_tr), dtype=float)
            for jf in folds:
                tm = (df_tr["id_outer_fold"] != jf).to_numpy()
                vm = (df_tr["id_outer_fold"] == jf).to_numpy()
                lr = fit_v5_c2_combiner(df_tr[tm], inner_c2_vec[tm], C, real_w)
                oof_in[vm] = score_v5_c2_combiner(lr, df_tr[vm], inner_c2_vec[vm])
            sub = df_tr[["id_utt_id", "id_cand_idx", "ref_is_in_win", "ref_matched_mention_idx", "ref_is_scored_distractor", "ref_split"]].copy()
            sub["score_oof"] = oof_in
            sub_rl = sub[sub["ref_split"] == "real"]
            _, pauc = candidate_ranking_curve(sub_rl, rl_gold, rl_dist)
            sc = pauc["pauc@0.001"] + 0.5 * pauc["pauc@0.002"]
            if sc > best_sc:
                best_sc = sc
                best_cfg = (C, real_w)
    return best_cfg


def run_cv5_method(name: str, df: pd.DataFrame, outer_c2: np.ndarray, inner_c2: np.ndarray, ctx: EvalContext, budgets: dict, ref_map: dict, kind: str, np_scale: float = 0.0, save_hyps: bool = True, count_cache: dict | None = None) -> tuple[dict, dict]:
    if count_cache is None:
        count_cache = {}
    scores = np.zeros(len(df), dtype=float)
    th_t = np.zeros(len(df), dtype=float)
    th_l = np.zeros(len(df), dtype=float)
    fold_models = {}
    f55_cols = [f"feat_v5_{i:02d}" for i in range(55)]

    for k in range(5):
        tr_m = (df["id_outer_fold"] != k).to_numpy()
        va_m = (df["id_outer_fold"] == k).to_numpy()
        df_tr = df[tr_m]
        tr_uids = [u for u in ctx.utt_order if ctx.utt_meta[u]["fold"] != k]
        br, bo = np_shrink_budget(int(budgets[str(k)]["real_fa"]), int(budgets[str(k)]["overall_fa"]), np_scale)

        if kind == "c2_standalone":
            inner_sc = inner_c2[k, tr_m]
            scores[va_m] = outer_c2[va_m]
            tt, tl, _ = select_thresholds_on_uids(df_tr, tr_uids, inner_sc, ctx, br, bo, "script2p", count_cache)
            th_t[va_m], th_l[va_m] = tt, tl
            fold_models[k] = (lambda d, z: z, tt, tl)
        elif kind == "v5_plus_c2":
            C_b, rw_b = select_v5_c2_hp(df_tr, tr_uids, inner_c2[k, tr_m], ctx)
            inner_sc = np.zeros(len(df_tr), dtype=float)
            for jf in [f for f in range(5) if f != k]:
                itr = (df_tr["id_outer_fold"] != jf).to_numpy()
                iva = (df_tr["id_outer_fold"] == jf).to_numpy()
                lr_j = fit_v5_c2_combiner(df_tr[itr], inner_c2[k, tr_m][itr], C_b, rw_b)
                inner_sc[iva] = score_v5_c2_combiner(lr_j, df_tr[iva], inner_c2[k, tr_m][iva])
            lr_f = fit_v5_c2_combiner(df_tr, inner_c2[k, tr_m], C_b, rw_b)
            scores[va_m] = score_v5_c2_combiner(lr_f, df[va_m], outer_c2[va_m])
            tt, tl, _ = select_thresholds_on_uids(df_tr, tr_uids, inner_sc, ctx, br, bo, "script2p", count_cache)
            th_t[va_m], th_l[va_m] = tt, tl
            fold_models[k] = (lambda d, z, m=lr_f: score_v5_c2_combiner(m, d, z), tt, tl)
        elif kind == "gbdt55_plus_c2":
            inner_sc = np.zeros(len(df_tr), dtype=float)
            for jf in [f for f in range(5) if f != k]:
                itr = (df_tr["id_outer_fold"] != jf).to_numpy()
                iva = (df_tr["id_outer_fold"] == jf).to_numpy()
                fm = itr & (df_tr["ref_is_in_win"] | df_tr["ref_is_scored_distractor"]).to_numpy()
                clf_j = HistGradientBoostingClassifier(max_iter=200, max_depth=4, min_samples_leaf=20, l2_regularization=1.0, random_state=2026 + 10 * k + jf)
                clf_j.fit(np.column_stack([df_tr.loc[fm, f55_cols].to_numpy(dtype=float), inner_c2[k, tr_m][fm]]), df_tr.loc[fm, "ref_is_in_win"].astype(int).to_numpy())
                p_i = np.clip(clf_j.predict_proba(np.column_stack([df_tr.loc[iva, f55_cols].to_numpy(dtype=float), inner_c2[k, tr_m][iva]]))[:, 1], 1e-6, 1.0 - 1e-6)
                inner_sc[iva] = np.log(p_i / (1.0 - p_i))
            fm_f = (df_tr["ref_is_in_win"] | df_tr["ref_is_scored_distractor"]).to_numpy()
            clf_f = HistGradientBoostingClassifier(max_iter=200, max_depth=4, min_samples_leaf=20, l2_regularization=1.0, random_state=2026 + k)
            clf_f.fit(np.column_stack([df_tr.loc[fm_f, f55_cols].to_numpy(dtype=float), inner_c2[k, tr_m][fm_f]]), df_tr.loc[fm_f, "ref_is_in_win"].astype(int).to_numpy())
            p_v = np.clip(clf_f.predict_proba(np.column_stack([df.loc[va_m, f55_cols].to_numpy(dtype=float), outer_c2[va_m]]))[:, 1], 1e-6, 1.0 - 1e-6)
            scores[va_m] = np.log(p_v / (1.0 - p_v))
            tt, tl, _ = select_thresholds_on_uids(df_tr, tr_uids, inner_sc, ctx, br, bo, "script2p", count_cache)
            th_t[va_m], th_l[va_m] = tt, tl

            def mk_gb(m, cols=f55_cols):
                def fn(d, z):
                    p = np.clip(m.predict_proba(np.column_stack([d[cols].to_numpy(dtype=float), z]))[:, 1], 1e-6, 1.0 - 1e-6)
                    return np.log(p / (1.0 - p))
                return fn
            fold_models[k] = (mk_gb(clf_f), tt, tl)
        elif kind == "B3_inv_plus_c2":
            b3_cfgs = [
                {"regime": "real_only", "rb": 2.0, "nu": 2.0, "tp": 0.5},
                {"regime": "real_only", "rb": 10.0, "nu": 2.0, "tp": 0.5},
                {"regime": "real_w4", "rb": 2.0, "nu": 2.0, "tp": 0.5},
                {"regime": "real_w4", "rb": 10.0, "nu": 2.0, "tp": 0.5}
            ]
            rl_uids = [u for u in tr_uids if ctx.utt_meta[u]["split"] == "real"]
            rl_gold = sum(len(ctx.utt_meta[u]["gold_ents"]) for u in rl_uids)
            rl_dist = sum(len(ctx.utt_meta[u]["dist_forms_list"]) for u in rl_uids)
            best_cfg, best_in, best_pauc = None, None, -1.0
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
                    mdl = fit_additive_llr(
                        sub_tr.loc[m_fit, "feat_v5_raw_logit"].to_numpy(dtype=np.float64),
                        build_b3_inv_matrix(sub_tr[m_fit], inner_c2[k, tr_m][itr][m_fit]),
                        sub_tr.loc[m_fit, "ref_y_primary"].to_numpy(dtype=np.float64),
                        w_fit,
                        reg_b=cfg["rb"],
                        fa_neg_mask=sub_tr.loc[m_fit, "ref_y_fa_neg"].to_numpy(dtype=bool),
                        neg_upweight=cfg["nu"],
                        top_push_weight=cfg["tp"]
                    )
                    in_sc[iva] = predict_additive_llr(mdl, df_tr.loc[iva, "feat_v5_raw_logit"].to_numpy(dtype=np.float64), build_b3_inv_matrix(df_tr[iva], inner_c2[k, tr_m][iva]))
                sub_rl = df_tr[df_tr["ref_split"] == "real"][["id_utt_id", "id_cand_idx", "ref_is_in_win", "ref_matched_mention_idx", "ref_is_scored_distractor"]].copy()
                sub_rl["score_oof"] = in_sc[df_tr["ref_split"].to_numpy() == "real"]
                _, pc = candidate_ranking_curve(sub_rl, rl_gold, rl_dist)
                if pc["pauc@0.001"] > best_pauc:
                    best_pauc = pc["pauc@0.001"]
                    best_cfg = cfg
                    best_in = in_sc
            th1d, _, _ = select_thresholds_on_uids(df_tr, tr_uids, best_in, ctx, br, bo, "single", count_cache)
            clean_f = (~df_tr["ref_is_ambiguous"].to_numpy(dtype=bool)) & (~df_tr["ref_is_wrong_span"].to_numpy(dtype=bool))
            if best_cfg["regime"] == "real_only":
                mf = clean_f & (df_tr["ref_split"].to_numpy() == "real")
                wf = np.ones(int(mf.sum()), dtype=np.float64)
            else:
                mf = clean_f
                wf = np.where(df_tr.loc[mf, "ref_split"].to_numpy() == "real", 4.0, 1.0)
            mdl_f = fit_additive_llr(
                df_tr.loc[mf, "feat_v5_raw_logit"].to_numpy(dtype=np.float64),
                build_b3_inv_matrix(df_tr[mf], inner_c2[k, tr_m][mf]),
                df_tr.loc[mf, "ref_y_primary"].to_numpy(dtype=np.float64),
                wf,
                reg_b=best_cfg["rb"],
                fa_neg_mask=df_tr.loc[mf, "ref_y_fa_neg"].to_numpy(dtype=bool),
                neg_upweight=best_cfg["nu"],
                top_push_weight=best_cfg["tp"]
            )
            scores[va_m] = predict_additive_llr(mdl_f, df.loc[va_m, "feat_v5_raw_logit"].to_numpy(dtype=np.float64), build_b3_inv_matrix(df[va_m], outer_c2[va_m]))
            th_t[va_m], th_l[va_m] = th1d, th1d
            fold_models[k] = (lambda d, z, m=mdl_f: predict_additive_llr(m, d["feat_v5_raw_logit"].to_numpy(dtype=np.float64), build_b3_inv_matrix(d, z)), th1d, th1d)

    df_pred = pd.DataFrame({"id_utt_id": df["id_utt_id"], "id_cand_idx": df["id_cand_idx"], "score_oof": scores, "theta_thai": th_t, "theta_latin": th_l})
    run_dir = os.path.join(SANITY_CV5_DIR, name)
    os.makedirs(run_dir, exist_ok=True)
    pred_path = os.path.join(run_dir, "oof_preds.parquet")
    hyp_path = os.path.join(run_dir, "bias@50.jsonl") if save_hyps else None
    rep_path = os.path.join(run_dir, "eval_report.json")
    if os.path.exists(rep_path) and os.path.exists(pred_path) and (hyp_path is None or os.path.exists(hyp_path)):
        old_df = pd.read_parquet(pred_path)
        if len(old_df) == len(df_pred) and np.allclose(old_df["score_oof"].to_numpy(), scores, atol=1e-7) and np.allclose(old_df["theta_thai"].to_numpy(), th_t, atol=1e-7) and np.allclose(old_df["theta_latin"].to_numpy(), th_l, atol=1e-7):
            rep = json.load(open(rep_path, encoding="utf-8"))
            rl = rep["metrics"]["slices"]["real"]
            ov = rep["metrics"]["slices"]["overall"]
            pt = rep["pauc"]["transcript_sweep"]["real"]["pauc"]
            print(f"CV5 [{name:26s}] (cached) real={rl['counts']['gold'][0]}/439 ({100*rl['entity_recall']:.2f}%) FA={rl['counts']['fired'][0]} | ov={ov['counts']['gold'][0]}/2771 FA={ov['counts']['fired'][0]} CER={100*ov['cer']:.2f}% | tr_pAUC={pt['pauc@0.001']:.4f}", flush=True)
            return rep, fold_models
    df_pred.to_parquet(pred_path, index=False)
    rep, _ = evaluate_oof_predictions(df_pred, ctx, out_hyps_path=hyp_path, ref_hyps_map=ref_map, include_norm_cer=True)
    rep["method"] = name
    rep["oof_preds_sha256"] = sha256_file(pred_path)
    if hyp_path:
        rep["hyps_sha256"] = sha256_file(hyp_path)
    atomic_write_bytes(rep_path, (json.dumps(rep, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    rl = rep["metrics"]["slices"]["real"]
    ov = rep["metrics"]["slices"]["overall"]
    pt = rep["pauc"]["transcript_sweep"]["real"]["pauc"]
    print(f"CV5 [{name:26s}] real={rl['counts']['gold'][0]}/439 ({100*rl['entity_recall']:.2f}%) FA={rl['counts']['fired'][0]} | ov={ov['counts']['gold'][0]}/2771 FA={ov['counts']['fired'][0]} CER={100*ov['cer']:.2f}% | tr_pAUC={pt['pauc@0.001']:.4f}", flush=True)
    return rep, fold_models


def score_c2_ens3_from_checkpoints(df_sec: pd.DataFrame, w_ctc: torch.Tensor, ctx: EvalContext, alias_fn) -> np.ndarray:
    ckpt_dir = os.path.join(CACHE_OUT, "checkpoints")
    encs = {uid: np.load(os.path.join(ACOUSTICS_DIR, f"{uid}.npz"))["enc"].astype(np.float32) for uid in df_sec["id_utt_id"].unique()}
    kw_cache = {str(k): encode_kw_ids(str(k), ctx.tok.sp, alias_fn=alias_fn, max_len=48) or [0] for k in df_sec["id_keyword"].unique()}
    suffixes = ["", "_s2027", "_s2028"]
    scores = np.zeros(len(df_sec), dtype=np.float64)

    for k in range(5):
        m_k = (df_sec["id_outer_fold"] == k).to_numpy()
        if not m_k.any():
            continue
        models = []
        for sfx in suffixes:
            m = SpanCrossAttentionVerifier(w_ctc, d_enc=256, d_model=128, n_heads=4, max_span=96, max_kw=48)
            m.load_state_dict(torch.load(os.path.join(ckpt_dir, f"outer_fold_{k}{sfx}.pt"), map_location="cpu"))
            m.eval()
            models.append(m)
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
                logits = sum(m(enc_t, role_t, enc_m, kw_t, kw_m) for m in models) / 3.0
                preds.append(logits.numpy())
        scores[idxs] = np.concatenate(preds, axis=0)
    return scores


def eval_secondary_ens3(ctx: EvalContext, w_ctc: torch.Tensor, alias_fn, specs: dict) -> dict:
    manifest_path = os.path.join(SPLITS_DIR, "cv5_manifest.json")
    out_all = {}
    for cond in ("bias@0", "dis@50"):
        tag = cond.replace("@", "")
        files = [os.path.join(TRACE_ROOT, f"{tag}_real_a/rich_trace_{tag}.jsonl"), os.path.join(TRACE_ROOT, f"{tag}_real_c/rich_trace_{tag}.jsonl")]
        df_sec, traces = build_secondary_cand_df(files, manifest_path, ctx)
        real_uids = [u for u in ctx.utt_order if u in traces]
        c2_ens3 = score_c2_ens3_from_checkpoints(df_sec, w_ctc, ctx, alias_fn)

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
                    passed = [{"keyword": kws[i], "p": float(sec_scores[i]), "t0": int(t0s[i]), "t1": int(t1s[i])} for i in idxs if sec_scores[i] >= (sec_th_l[i] if is_lat[i] else sec_th_t[i])]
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

        cond_res = {}
        cond_res["v5_clean"] = eval_scores(df_sec["feat_v5_p"].to_numpy(dtype=float), np.full(len(df_sec), 0.60), np.full(len(df_sec), 0.30))
        print(f"sec [{cond:6s}] {'v5_clean':26s}: hits={cond_res['v5_clean']['counts']['gold']} fa={cond_res['v5_clean']['counts']['fired']} cer={100*cond_res['v5_clean']['cer']:.2f}%", flush=True)
        folds_sec = df_sec["id_outer_fold"].to_numpy(dtype=int)
        for mname, sp in specs.items():
            sv, tt, tl = np.zeros(len(df_sec)), np.zeros(len(df_sec)), np.zeros(len(df_sec))
            for k in range(5):
                mk = folds_sec == k
                if not mk.any():
                    continue
                fn, th_t, th_l = sp[k]
                sv[mk] = fn(df_sec[mk], c2_ens3[mk])
                tt[mk] = th_t
                tl[mk] = th_l
            cond_res[mname] = eval_scores(sv, tt, tl)
            print(f"sec [{cond:6s}] {mname:26s}: hits={cond_res[mname]['counts']['gold']} fa={cond_res[mname]['counts']['fired']} cer={100*cond_res[mname]['cer']:.2f}%", flush=True)
        out_all[cond] = cond_res
    return out_all


def compute_norm_cer_real682(hyps_by_uid: dict[str, str], real_uids: list[str], ctx: EvalContext) -> dict:
    if not os.path.exists(ENV_SCORER_PY):
        return {"available": False}
    tmp_dir = tempfile.mkdtemp(prefix="m3a_src_norm_")
    try:
        hyp_path = os.path.join(tmp_dir, "hyps.jsonl")
        lines = [json.dumps({"utt_id": uid, "condition": "bias@50", "text": hyps_by_uid[uid]}, ensure_ascii=False) for uid in real_uids]
        with open(hyp_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        code = (
            "import json, sys\n"
            f"sys.path.insert(0, {REPO_ROOT!r})\n"
            f"sys.path.insert(0, {os.path.join(REPO_ROOT, 'normalization')!r})\n"
            "from normalization.canonical import Scorer\n"
            f"refs = {{r['utt_id']: r['text'] for r in map(json.loads, open({ctx.ann_path!r}, encoding='utf-8'))}}\n"
            f"hyps = {{r['utt_id']: r.get('text') or '' for r in map(json.loads, open({hyp_path!r}, encoding='utf-8'))}}\n"
            "S = Scorer()\n"
            "out = {}\n"
            "for uid, h in hyps.items():\n"
            "    raw, norm = S.cer_raw(refs[uid], h), S.cer_norm(refs[uid], h)\n"
            "    if raw is not None:\n"
            "        out[uid] = [float(raw), float(norm)]\n"
            "print(json.dumps(out))\n"
        )
        proc = subprocess.run([ENV_SCORER_PY, "-c", code], check=True, capture_output=True, text=True)
        per_utt = json.loads(proc.stdout)
        slices = {
            "real_682": real_uids,
            "real_a": [u for u in real_uids if ctx.utt_meta[u]["source_corpus"] == "real_a"],
            "real_c": [u for u in real_uids if ctx.utt_meta[u]["source_corpus"] == "real_c"],
            "entity_free": [u for u in real_uids if ctx.utt_meta[u]["entity_free"]]
        }
        res = {"available": True}
        for nm, ul in slices.items():
            rw = [per_utt[u][0] for u in ul if u in per_utt]
            nmv = [per_utt[u][1] for u in ul if u in per_utt]
            res[nm] = {"n": len(rw), "raw_cer_pct": 100.0 * sum(rw) / len(rw), "norm_cer_pct": 100.0 * sum(nmv) / len(nmv)}
        return res
    finally:
        for fn in os.listdir(tmp_dir):
            os.remove(os.path.join(tmp_dir, fn))
        os.rmdir(tmp_dir)


def eval_source_subset_metrics(hyps: dict[str, str], df_sub: pd.DataFrame, scores: np.ndarray, th_t: np.ndarray, th_l: np.ndarray, uid_list: list[str], ctx: EvalContext, deep_47_pairs: list[tuple[str, int]]) -> dict:
    sc_list = [ctx.full_utt_score(u, hyps[u]) for u in uid_list]
    agg = ctx.sc_metrics.aggregate(sc_list)
    fast = aggregate_fast_subset(hyps, uid_list, ctx)
    agg["n_utts"] = len(uid_list)
    agg.update({
        "thai_hits": fast["thai_hits"],
        "thai_total": fast["thai_total"],
        "thai_recall": fast["thai_recall"],
        "latin_hits": fast["latin_hits"],
        "latin_total": fast["latin_total"],
        "latin_recall": fast["latin_recall"]
    })
    ef_uids = [u for u in uid_list if ctx.utt_meta[u]["entity_free"]]
    agg["entity_free_fa"] = sum(ctx.fast_utt_counts(u, hyps[u])["fa"] for u in ef_uids)

    sub_tmp = df_sub[["id_utt_id", "id_cand_idx", "ref_is_in_win", "ref_matched_mention_idx", "ref_is_scored_distractor"]].copy()
    sub_tmp["score_oof"] = scores
    tot_g = sum(len(ctx.utt_meta[u]["gold_ents"]) for u in uid_list)
    tot_d = sum(len(ctx.utt_meta[u]["dist_forms_list"]) for u in uid_list)
    _, cand_pauc = candidate_ranking_curve(sub_tmp, tot_g, tot_d)

    is_lat = df_sub["id_keyword"].astype(str).apply(lambda s: bool(LAT_RE.search(s))).to_numpy(dtype=bool)
    th_eff = np.where(is_lat, th_l, th_t)
    sc_use, th_use = scores.copy(), th_eff.copy()
    if len(sc_use) and sc_use.min() >= 0.0 and sc_use.max() <= 1.0 and th_use.min() > 0.0 and th_use.max() < 1.0:
        sc_use = np.log(np.clip(sc_use, 1e-12, 1.0 - 1e-12) / (1.0 - np.clip(sc_use, 1e-12, 1.0 - 1e-12)))
        th_use = np.log(np.clip(th_use, 1e-12, 1.0 - 1e-12) / (1.0 - np.clip(th_use, 1e-12, 1.0 - 1e-12)))
    margins = sc_use - th_use
    dm = np.sort(margins[df_sub["ref_is_scored_distractor"].to_numpy(dtype=bool)])[::-1]
    shifts = sorted(set([0.0] + [float(x) for x in dm[:140:2]] + [float(np.quantile(margins, q)) for q in np.linspace(0.55, 1.0, 22)] + [float(margins.max()) + 1.0]), reverse=True)

    by_u = {}
    kws = df_sub["id_keyword"].astype(str).tolist()
    t0s = df_sub["id_t0"].to_numpy(dtype=int)
    t1s = df_sub["id_t1"].to_numpy(dtype=int)
    for i, u in enumerate(df_sub["id_utt_id"].tolist()):
        by_u.setdefault(u, []).append(i)

    pts = []
    for sh in shifts:
        hyps_s = {}
        for u in uid_list:
            idxs = by_u.get(u, [])
            passed = [{"keyword": kws[i], "p": float(sc_use[i]), "t0": int(t0s[i]), "t1": int(t1s[i])} for i in idxs if sc_use[i] >= th_use[i] + sh]
            if not passed:
                hyps_s[u] = ctx.utt_meta[u]["base_text"]
            else:
                taken = []
                for c in sorted(passed, key=lambda x: -x["p"]):
                    if all(c["t1"] < t["t0"] or c["t0"] > t["t1"] for t in taken):
                        taken.append(c)
                hyps_s[u] = ctx.transplant_cached(u, sorted(taken, key=lambda x: x["t0"]))
        ms = aggregate_fast_subset(hyps_s, uid_list, ctx)
        fpr = float(ms["distractor_fire_rate"] or 0.0)
        rec = float(ms["entity_recall"] or 0.0)
        pts.append((fpr, rec))
        if fpr >= 0.0024 and sh <= 0.0:
            break
    pts.reverse()
    tr_pauc = compute_curve_pauc(pts)

    uid_set = set(uid_list)
    d_sub = [(u, mi) for u, mi in deep_47_pairs if u in uid_set]
    d_hits = 0
    for u, mi in d_sub:
        hs = ctx.sc_norm.despace(ctx.sc_tok.token_str(ctx.sc_tok.tokenize(ctx.sc_norm.normalize(hyps[u]))))
        if any(f in hs for f in ctx.utt_meta[u]["gold_forms_list"][mi]):
            d_hits += 1

    agg["cand_pauc"] = cand_pauc
    agg["transcript_pauc"] = tr_pauc
    agg["deep47_hits"] = d_hits
    agg["deep47_total"] = len(d_sub)
    return agg


def run_bidirectional_source_heldout(df: pd.DataFrame, seed_data: dict, ctx: EvalContext, deep_47_pairs: list[tuple[str, int]], count_cache: dict) -> dict:
    os.makedirs(SANITY_SRC_DIR, exist_ok=True)
    real_uids = [u for u in ctx.utt_order if ctx.utt_meta[u]["split"] == "real"]
    v5_hyps = {r["utt_id"]: r["text"] for r in map(json.loads, open(os.path.join(SHARED_DIR, "baselines", "hyps", "v5_clean", "bias@50.jsonl"), encoding="utf-8"))}
    v5_fa = {u: ctx.fast_utt_counts(u, v5_hyps[u])["fa"] for u in ctx.utt_order}
    f55_cols = [f"feat_v5_{i:02d}" for i in range(55)]
    f55_qmf_cols = get_f55_qmf_cols(df)

    ens3_src = (seed_data[2026]["src_scores"] + seed_data[2027]["src_scores"] + seed_data[2028]["src_scores"]) / 3.0
    ens3_d1_in = (seed_data[2026]["src_inner_d1"] + seed_data[2027]["src_inner_d1"] + seed_data[2028]["src_inner_d1"]) / 3.0
    ens3_d2_in = (seed_data[2026]["src_inner_d2"] + seed_data[2027]["src_inner_d2"] + seed_data[2028]["src_inner_d2"]) / 3.0

    src_c2_map = {
        "s2026": (seed_data[2026]["src_scores"], seed_data[2026]["src_inner_d1"], seed_data[2026]["src_inner_d2"]),
        "s2027": (seed_data[2027]["src_scores"], seed_data[2027]["src_inner_d1"], seed_data[2027]["src_inner_d2"]),
        "s2028": (seed_data[2028]["src_scores"], seed_data[2028]["src_inner_d1"], seed_data[2028]["src_inner_d2"]),
        "ens3": (ens3_src, ens3_d1_in, ens3_d2_in)
    }

    dirs = [
        ("dir1", ["real_c", "synth_b"], "real_a"),
        ("dir2", ["real_a", "synth_b"], "real_c")
    ]

    methods_to_run = [
        ("v5_clean_src", "v5_clean", 0.0, None),
        ("global_2p_src", "global_2p", 0.0, None),
        ("platt_1d_src", "platt_1d", 0.0, None),
        ("B3_inv_lowfpr_src", "B3_inv", 0.0, None),
        ("A2_inlist_hnm_hgb_f55_qmf_src", "A2_qmf", 0.0, None),
        ("A2_np_ucb_hgb_f55_qmf_src", "A2_qmf", 0.5, None)
    ]
    for skey in ("s2026", "s2027", "s2028", "ens3"):
        methods_to_run.append((f"v5_plus_c2_src_{skey}", "v5_plus_c2", 0.0, skey))
        methods_to_run.append((f"gbdt55_plus_c2_np_src_{skey}", "gbdt55_plus_c2", 0.5, skey))
        methods_to_run.append((f"B3_inv_plus_c2_np_src_{skey}", "B3_inv_plus_c2", 0.5, skey))

    results = {}
    for mname, kind, np_scale, skey in methods_to_run:
        t0 = time.time()
        all_parts = []
        hyps_682 = {}
        dir_params = {}
        dir_scores = {}

        for dname, tr_srcs, ev_src in dirs:
            tr_m = df["ref_source_corpus"].isin(tr_srcs).to_numpy()
            ev_m = (df["ref_source_corpus"] == ev_src).to_numpy()
            df_tr = df[tr_m].reset_index(drop=True)
            df_ev = df[ev_m].reset_index(drop=True)
            tr_uids = [u for u in ctx.utt_order if ctx.utt_meta[u]["source_corpus"] in tr_srcs]
            ev_uids = [u for u in ctx.utt_order if ctx.utt_meta[u]["source_corpus"] == ev_src]
            b_real_raw = sum(v5_fa[u] for u in tr_uids if ctx.utt_meta[u]["split"] == "real")
            b_ov_raw = sum(v5_fa[u] for u in tr_uids)
            b_real, b_ov = np_shrink_budget(b_real_raw, b_ov_raw, np_scale)
            rl_tr_uids = [u for u in tr_uids if ctx.utt_meta[u]["split"] == "real"]
            rl_tr_gold = sum(len(ctx.utt_meta[u]["gold_ents"]) for u in rl_tr_uids)
            rl_tr_dist = sum(len(ctx.utt_meta[u]["dist_forms_list"]) for u in rl_tr_uids)

            if kind == "v5_clean":
                ev_sc = df_ev["feat_v5_p"].to_numpy(dtype=float)
                tt, tl = 0.60, 0.30
                params_info = {"theta_thai": tt, "theta_latin": tl}
            elif kind == "global_2p":
                in_sc = df_tr["feat_v5_raw_logit"].to_numpy(dtype=float)
                ev_sc = df_ev["feat_v5_raw_logit"].to_numpy(dtype=float)
                tt, tl, _ = select_thresholds_on_uids(df_tr, tr_uids, in_sc, ctx, b_real, b_ov, "script2p", count_cache)
                params_info = {"theta_thai": tt, "theta_latin": tl}
            elif kind == "platt_1d":
                in_sc = np.zeros(len(df_tr), dtype=float)
                for jf in sorted(df_tr["id_outer_fold"].unique()):
                    itr = (df_tr["id_outer_fold"] != jf).to_numpy()
                    iva = (df_tr["id_outer_fold"] == jf).to_numpy()
                    fm = itr & (df_tr["ref_is_in_win"] | df_tr["ref_is_scored_distractor"]).to_numpy()
                    lr = LogisticRegression(C=1.0, max_iter=500)
                    lr.fit(df_tr.loc[fm, ["feat_v5_raw_logit"]].to_numpy(dtype=float), df_tr.loc[fm, "ref_is_in_win"].astype(int).to_numpy())
                    p = np.clip(lr.predict_proba(df_tr.loc[iva, ["feat_v5_raw_logit"]].to_numpy(dtype=float))[:, 1], 1e-6, 1.0 - 1e-6)
                    in_sc[iva] = np.log(p / (1.0 - p))
                th1d, _, _ = select_thresholds_on_uids(df_tr, tr_uids, in_sc, ctx, b_real, b_ov, "single", count_cache)
                tt = tl = th1d
                fm_f = (df_tr["ref_is_in_win"] | df_tr["ref_is_scored_distractor"]).to_numpy()
                lr_f = LogisticRegression(C=1.0, max_iter=500)
                lr_f.fit(df_tr.loc[fm_f, ["feat_v5_raw_logit"]].to_numpy(dtype=float), df_tr.loc[fm_f, "ref_is_in_win"].astype(int).to_numpy())
                p_ev = np.clip(lr_f.predict_proba(df_ev[["feat_v5_raw_logit"]].to_numpy(dtype=float))[:, 1], 1e-6, 1.0 - 1e-6)
                ev_sc = np.log(p_ev / (1.0 - p_ev))
                params_info = {"coef": float(lr_f.coef_[0][0]), "intercept": float(lr_f.intercept_[0]), "theta": th1d}
            elif kind == "B3_inv":
                zeros_tr = np.zeros(len(df_tr), dtype=float)
                zeros_ev = np.zeros(len(df_ev), dtype=float)
                b3_cfgs = [
                    {"regime": "real_only", "rb": 2.0, "nu": 2.0, "tp": 0.5},
                    {"regime": "real_only", "rb": 10.0, "nu": 2.0, "tp": 0.5},
                    {"regime": "real_w4", "rb": 2.0, "nu": 2.0, "tp": 0.5},
                    {"regime": "real_w4", "rb": 10.0, "nu": 2.0, "tp": 0.5}
                ]
                best_cfg, best_in, best_pauc = None, None, -1.0
                for cfg in b3_cfgs:
                    in_sc = np.zeros(len(df_tr), dtype=float)
                    for jf in sorted(df_tr["id_outer_fold"].unique()):
                        itr = (df_tr["id_outer_fold"] != jf).to_numpy()
                        iva = (df_tr["id_outer_fold"] == jf).to_numpy()
                        sub_tr = df_tr[itr]
                        clean = (~sub_tr["ref_is_ambiguous"].to_numpy(dtype=bool)) & (~sub_tr["ref_is_wrong_span"].to_numpy(dtype=bool))
                        if cfg["regime"] == "real_only":
                            mf = clean & (sub_tr["ref_split"].to_numpy() == "real")
                            wf = np.ones(int(mf.sum()), dtype=np.float64)
                        else:
                            mf = clean
                            wf = np.where(sub_tr.loc[mf, "ref_split"].to_numpy() == "real", 4.0, 1.0)
                        X_tr = build_b3_inv_matrix(sub_tr[mf], zeros_tr[itr][mf])[:, :-1]
                        mdl = fit_additive_llr(sub_tr.loc[mf, "feat_v5_raw_logit"].to_numpy(dtype=np.float64), X_tr, sub_tr.loc[mf, "ref_y_primary"].to_numpy(dtype=np.float64), wf, reg_b=cfg["rb"], fa_neg_mask=sub_tr.loc[mf, "ref_y_fa_neg"].to_numpy(dtype=bool), neg_upweight=cfg["nu"], top_push_weight=cfg["tp"])
                        in_sc[iva] = predict_additive_llr(mdl, df_tr.loc[iva, "feat_v5_raw_logit"].to_numpy(dtype=np.float64), build_b3_inv_matrix(df_tr[iva], zeros_tr[iva])[:, :-1])
                    sub_rl = df_tr[df_tr["ref_split"] == "real"][["id_utt_id", "id_cand_idx", "ref_is_in_win", "ref_matched_mention_idx", "ref_is_scored_distractor"]].copy()
                    sub_rl["score_oof"] = in_sc[df_tr["ref_split"].to_numpy() == "real"]
                    _, pc = candidate_ranking_curve(sub_rl, rl_tr_gold, rl_tr_dist)
                    if pc["pauc@0.001"] > best_pauc:
                        best_pauc = pc["pauc@0.001"]
                        best_cfg = cfg
                        best_in = in_sc
                th1d, _, _ = select_thresholds_on_uids(df_tr, tr_uids, best_in, ctx, b_real, b_ov, "single", count_cache)
                tt = tl = th1d
                clean_f = (~df_tr["ref_is_ambiguous"].to_numpy(dtype=bool)) & (~df_tr["ref_is_wrong_span"].to_numpy(dtype=bool))
                if best_cfg["regime"] == "real_only":
                    mf = clean_f & (df_tr["ref_split"].to_numpy() == "real")
                    wf = np.ones(int(mf.sum()), dtype=np.float64)
                else:
                    mf = clean_f
                    wf = np.where(df_tr.loc[mf, "ref_split"].to_numpy() == "real", 4.0, 1.0)
                mdl_f = fit_additive_llr(df_tr.loc[mf, "feat_v5_raw_logit"].to_numpy(dtype=np.float64), build_b3_inv_matrix(df_tr[mf], zeros_tr[mf])[:, :-1], df_tr.loc[mf, "ref_y_primary"].to_numpy(dtype=np.float64), wf, reg_b=best_cfg["rb"], fa_neg_mask=df_tr.loc[mf, "ref_y_fa_neg"].to_numpy(dtype=bool), neg_upweight=best_cfg["nu"], top_push_weight=best_cfg["tp"])
                ev_sc = predict_additive_llr(mdl_f, df_ev["feat_v5_raw_logit"].to_numpy(dtype=np.float64), build_b3_inv_matrix(df_ev, zeros_ev)[:, :-1])
                params_info = {"cfg": best_cfg, "theta": th1d}
            elif kind == "A2_qmf":
                a2_cfgs = [{"wr": wr, "whn": whn} for wr in (4.0, 8.0) for whn in (2.0, 4.0)]
                best_cfg, best_in, best_pauc = None, None, -1.0
                for cfg in a2_cfgs:
                    in_sc = np.zeros(len(df_tr), dtype=float)
                    for jf in sorted(df_tr["id_outer_fold"].unique()):
                        itr = (df_tr["id_outer_fold"] != jf).to_numpy()
                        iva = (df_tr["id_outer_fold"] == jf).to_numpy()
                        s2 = df_tr[itr & (~df_tr["ref_is_ambiguous"].to_numpy(dtype=bool))]
                        w = np.where(s2["ref_split"].to_numpy() == "real", cfg["wr"], 1.0)
                        p_v5 = s2["feat_v5_p"].to_numpy(dtype=float)
                        hn = (~s2["ref_is_gold_listed"].to_numpy(dtype=bool)) & (p_v5 >= 0.05)
                        hp = (s2["ref_split"].to_numpy() == "real") & s2["ref_y_primary"].to_numpy(dtype=bool) & (p_v5 < 0.60)
                        w = np.where(hn, w * cfg["whn"], w)
                        w = np.where(hp, w * 2.0, w)
                        clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=5.0, random_state=2026)
                        clf.fit(s2[f55_qmf_cols].to_numpy(dtype=np.float32), s2["ref_y_primary"].to_numpy(dtype=int), sample_weight=w)
                        in_sc[iva] = clf.decision_function(df_tr.loc[iva, f55_qmf_cols].to_numpy(dtype=np.float32))
                    sub_rl = df_tr[df_tr["ref_split"] == "real"][["id_utt_id", "id_cand_idx", "ref_is_in_win", "ref_matched_mention_idx", "ref_is_scored_distractor"]].copy()
                    sub_rl["score_oof"] = in_sc[df_tr["ref_split"].to_numpy() == "real"]
                    _, pc = candidate_ranking_curve(sub_rl, rl_tr_gold, rl_tr_dist)
                    if pc["pauc@0.001"] > best_pauc:
                        best_pauc = pc["pauc@0.001"]
                        best_cfg = cfg
                        best_in = in_sc
                tt, tl, _ = select_thresholds_on_uids(df_tr, tr_uids, best_in, ctx, b_real, b_ov, "script2p", count_cache)
                s_f = df_tr[~df_tr["ref_is_ambiguous"].to_numpy(dtype=bool)]
                w_f = np.where(s_f["ref_split"].to_numpy() == "real", best_cfg["wr"], 1.0)
                p_v5 = s_f["feat_v5_p"].to_numpy(dtype=float)
                w_f = np.where((~s_f["ref_is_gold_listed"].to_numpy(dtype=bool)) & (p_v5 >= 0.05), w_f * best_cfg["whn"], w_f)
                w_f = np.where((s_f["ref_split"].to_numpy() == "real") & s_f["ref_y_primary"].to_numpy(dtype=bool) & (p_v5 < 0.60), w_f * 2.0, w_f)
                clf_f = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=5.0, random_state=2026)
                clf_f.fit(s_f[f55_qmf_cols].to_numpy(dtype=np.float32), s_f["ref_y_primary"].to_numpy(dtype=int), sample_weight=w_f)
                ev_sc = clf_f.decision_function(df_ev[f55_qmf_cols].to_numpy(dtype=np.float32))
                params_info = {"cfg": best_cfg, "theta_thai": tt, "theta_latin": tl}
            else:
                src_ev_full, src_d1_in, src_d2_in = src_c2_map[skey]
                in_c2 = (src_d1_in if dname == "dir1" else src_d2_in)[tr_m]
                ev_c2 = src_ev_full[ev_m]
                if kind == "v5_plus_c2":
                    C_b, rw_b = select_v5_c2_hp(df_tr, tr_uids, in_c2, ctx)
                    in_sc = np.zeros(len(df_tr), dtype=float)
                    for jf in sorted(df_tr["id_outer_fold"].unique()):
                        itr = (df_tr["id_outer_fold"] != jf).to_numpy()
                        iva = (df_tr["id_outer_fold"] == jf).to_numpy()
                        lr_j = fit_v5_c2_combiner(df_tr[itr], in_c2[itr], C_b, rw_b)
                        in_sc[iva] = score_v5_c2_combiner(lr_j, df_tr[iva], in_c2[iva])
                    tt, tl, _ = select_thresholds_on_uids(df_tr, tr_uids, in_sc, ctx, b_real, b_ov, "script2p", count_cache)
                    lr_f = fit_v5_c2_combiner(df_tr, in_c2, C_b, rw_b)
                    ev_sc = score_v5_c2_combiner(lr_f, df_ev, ev_c2)
                    params_info = {"C": C_b, "real_w": rw_b, "theta_thai": tt, "theta_latin": tl}
                elif kind == "gbdt55_plus_c2":
                    in_sc = np.zeros(len(df_tr), dtype=float)
                    for jf in sorted(df_tr["id_outer_fold"].unique()):
                        itr = (df_tr["id_outer_fold"] != jf).to_numpy()
                        iva = (df_tr["id_outer_fold"] == jf).to_numpy()
                        fm = itr & (df_tr["ref_is_in_win"] | df_tr["ref_is_scored_distractor"]).to_numpy()
                        clf_j = HistGradientBoostingClassifier(max_iter=200, max_depth=4, min_samples_leaf=20, l2_regularization=1.0, random_state=2026 + int(jf))
                        clf_j.fit(np.column_stack([df_tr.loc[fm, f55_cols].to_numpy(dtype=float), in_c2[fm]]), df_tr.loc[fm, "ref_is_in_win"].astype(int).to_numpy())
                        p_i = np.clip(clf_j.predict_proba(np.column_stack([df_tr.loc[iva, f55_cols].to_numpy(dtype=float), in_c2[iva]]))[:, 1], 1e-6, 1.0 - 1e-6)
                        in_sc[iva] = np.log(p_i / (1.0 - p_i))
                    tt, tl, _ = select_thresholds_on_uids(df_tr, tr_uids, in_sc, ctx, b_real, b_ov, "script2p", count_cache)
                    fm_f = (df_tr["ref_is_in_win"] | df_tr["ref_is_scored_distractor"]).to_numpy()
                    clf_f = HistGradientBoostingClassifier(max_iter=200, max_depth=4, min_samples_leaf=20, l2_regularization=1.0, random_state=2026)
                    clf_f.fit(np.column_stack([df_tr.loc[fm_f, f55_cols].to_numpy(dtype=float), in_c2[fm_f]]), df_tr.loc[fm_f, "ref_is_in_win"].astype(int).to_numpy())
                    p_ev = np.clip(clf_f.predict_proba(np.column_stack([df_ev[f55_cols].to_numpy(dtype=float), ev_c2]))[:, 1], 1e-6, 1.0 - 1e-6)
                    ev_sc = np.log(p_ev / (1.0 - p_ev))
                    params_info = {"theta_thai": tt, "theta_latin": tl}
                elif kind == "B3_inv_plus_c2":
                    b3_cfgs = [
                        {"regime": "real_only", "rb": 2.0, "nu": 2.0, "tp": 0.5},
                        {"regime": "real_only", "rb": 10.0, "nu": 2.0, "tp": 0.5},
                        {"regime": "real_w4", "rb": 2.0, "nu": 2.0, "tp": 0.5},
                        {"regime": "real_w4", "rb": 10.0, "nu": 2.0, "tp": 0.5}
                    ]
                    best_cfg, best_in, best_pauc = None, None, -1.0
                    for cfg in b3_cfgs:
                        in_sc = np.zeros(len(df_tr), dtype=float)
                        for jf in sorted(df_tr["id_outer_fold"].unique()):
                            itr = (df_tr["id_outer_fold"] != jf).to_numpy()
                            iva = (df_tr["id_outer_fold"] == jf).to_numpy()
                            sub_tr = df_tr[itr]
                            clean = (~sub_tr["ref_is_ambiguous"].to_numpy(dtype=bool)) & (~sub_tr["ref_is_wrong_span"].to_numpy(dtype=bool))
                            if cfg["regime"] == "real_only":
                                mf = clean & (sub_tr["ref_split"].to_numpy() == "real")
                                wf = np.ones(int(mf.sum()), dtype=np.float64)
                            else:
                                mf = clean
                                wf = np.where(sub_tr.loc[mf, "ref_split"].to_numpy() == "real", 4.0, 1.0)
                            mdl = fit_additive_llr(sub_tr.loc[mf, "feat_v5_raw_logit"].to_numpy(dtype=np.float64), build_b3_inv_matrix(sub_tr[mf], in_c2[itr][mf]), sub_tr.loc[mf, "ref_y_primary"].to_numpy(dtype=np.float64), wf, reg_b=cfg["rb"], fa_neg_mask=sub_tr.loc[mf, "ref_y_fa_neg"].to_numpy(dtype=bool), neg_upweight=cfg["nu"], top_push_weight=cfg["tp"])
                            in_sc[iva] = predict_additive_llr(mdl, df_tr.loc[iva, "feat_v5_raw_logit"].to_numpy(dtype=np.float64), build_b3_inv_matrix(df_tr[iva], in_c2[iva]))
                        sub_rl = df_tr[df_tr["ref_split"] == "real"][["id_utt_id", "id_cand_idx", "ref_is_in_win", "ref_matched_mention_idx", "ref_is_scored_distractor"]].copy()
                        sub_rl["score_oof"] = in_sc[df_tr["ref_split"].to_numpy() == "real"]
                        _, pc = candidate_ranking_curve(sub_rl, rl_tr_gold, rl_tr_dist)
                        if pc["pauc@0.001"] > best_pauc:
                            best_pauc = pc["pauc@0.001"]
                            best_cfg = cfg
                            best_in = in_sc
                    th1d, _, _ = select_thresholds_on_uids(df_tr, tr_uids, best_in, ctx, b_real, b_ov, "single", count_cache)
                    tt = tl = th1d
                    clean_f = (~df_tr["ref_is_ambiguous"].to_numpy(dtype=bool)) & (~df_tr["ref_is_wrong_span"].to_numpy(dtype=bool))
                    if best_cfg["regime"] == "real_only":
                        mf = clean_f & (df_tr["ref_split"].to_numpy() == "real")
                        wf = np.ones(int(mf.sum()), dtype=np.float64)
                    else:
                        mf = clean_f
                        wf = np.where(df_tr.loc[mf, "ref_split"].to_numpy() == "real", 4.0, 1.0)
                    mdl_f = fit_additive_llr(df_tr.loc[mf, "feat_v5_raw_logit"].to_numpy(dtype=np.float64), build_b3_inv_matrix(df_tr[mf], in_c2[mf]), df_tr.loc[mf, "ref_y_primary"].to_numpy(dtype=np.float64), wf, reg_b=best_cfg["rb"], fa_neg_mask=df_tr.loc[mf, "ref_y_fa_neg"].to_numpy(dtype=bool), neg_upweight=best_cfg["nu"], top_push_weight=best_cfg["tp"])
                    ev_sc = predict_additive_llr(mdl_f, df_ev["feat_v5_raw_logit"].to_numpy(dtype=np.float64), build_b3_inv_matrix(df_ev, ev_c2))
                    params_info = {"cfg": best_cfg, "theta": th1d}

            is_lat_ev = df_ev["id_keyword"].astype(str).apply(lambda s: bool(LAT_RE.search(s))).to_numpy(dtype=bool)
            by_u = {}
            kws = df_ev["id_keyword"].astype(str).tolist()
            t0s = df_ev["id_t0"].to_numpy(dtype=int)
            t1s = df_ev["id_t1"].to_numpy(dtype=int)
            for i, u in enumerate(df_ev["id_utt_id"].tolist()):
                by_u.setdefault(u, []).append(i)
            for u in ev_uids:
                idxs = by_u.get(u, [])
                passed = [{"keyword": kws[i], "p": float(sigmoid(np.array([ev_sc[i]]))[0]) if kind != "v5_clean" else float(ev_sc[i]), "t0": int(t0s[i]), "t1": int(t1s[i])} for i in idxs if ev_sc[i] >= (tl if is_lat_ev[i] else tt)]
                if not passed:
                    hyps_682[u] = ctx.utt_meta[u]["base_text"]
                else:
                    taken = []
                    for c in sorted(passed, key=lambda x: -x["p"]):
                        if all(c["t1"] < t["t0"] or c["t0"] > t["t1"] for t in taken):
                            taken.append(c)
                    hyps_682[u] = ctx.transplant_cached(u, sorted(taken, key=lambda x: x["t0"]))

            part = pd.DataFrame({
                "id_utt_id": df_ev["id_utt_id"],
                "id_cand_idx": df_ev["id_cand_idx"],
                "score_oof": ev_sc,
                "theta_thai": np.full(len(df_ev), tt, dtype=float),
                "theta_latin": np.full(len(df_ev), tl, dtype=float),
                "src_direction": dname
            })
            all_parts.append(part)
            dir_params[dname] = {"b_real_eff": b_real, "b_ov_eff": b_ov, **params_info}
            dir_scores[dname] = (ev_uids, df_ev, ev_sc, np.full(len(df_ev), tt), np.full(len(df_ev), tl))

        df_real682 = pd.concat(all_parts, ignore_index=True)
        df_cand_real = df[df["ref_split"] == "real"][["id_utt_id", "id_cand_idx"]].copy()
        df_real682 = df_cand_real.merge(df_real682, on=["id_utt_id", "id_cand_idx"], how="left", validate="one_to_one")
        df_ev_all = df[df["ref_split"] == "real"].reset_index(drop=True)

        m_dir1 = eval_source_subset_metrics(hyps_682, dir_scores["dir1"][1], dir_scores["dir1"][2], dir_scores["dir1"][3], dir_scores["dir1"][4], dir_scores["dir1"][0], ctx, deep_47_pairs)
        m_dir2 = eval_source_subset_metrics(hyps_682, dir_scores["dir2"][1], dir_scores["dir2"][2], dir_scores["dir2"][3], dir_scores["dir2"][4], dir_scores["dir2"][0], ctx, deep_47_pairs)
        m_pool = eval_source_subset_metrics(hyps_682, df_ev_all, df_real682["score_oof"].to_numpy(dtype=float), df_real682["theta_thai"].to_numpy(dtype=float), df_real682["theta_latin"].to_numpy(dtype=float), real_uids, ctx, deep_47_pairs)
        norm_cer = compute_norm_cer_real682(hyps_682, real_uids, ctx)

        out_dir = os.path.join(SANITY_SRC_DIR, mname)
        os.makedirs(out_dir, exist_ok=True)
        hyp_path = os.path.join(out_dir, "bias@50_real682.jsonl")
        pred_path = os.path.join(out_dir, "oof_preds_real682.parquet")
        rep_path = os.path.join(out_dir, "eval_source_report.json")
        lines = [json.dumps({"utt_id": u, "condition": "bias@50", "text": hyps_682[u]}, ensure_ascii=False) for u in real_uids]
        atomic_write_bytes(hyp_path, ("\n".join(lines) + "\n").encode("utf-8"))
        df_real682.to_parquet(pred_path, index=False)

        rep = {
            "method": mname,
            "np_ucb_scale": np_scale,
            "real_a_dir1": m_dir1,
            "real_c_dir2": m_dir2,
            "pooled_real_682": m_pool,
            "normalization_score": norm_cer,
            "dir_params": dir_params,
            "elapsed_s": round(time.time() - t0, 2),
            "hyps_sha256": sha256_file(hyp_path),
            "oof_preds_sha256": sha256_file(pred_path)
        }
        atomic_write_bytes(rep_path, (json.dumps(rep, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
        results[mname] = {
            "real_a": {"hits": m_dir1["counts"]["gold"][0], "total": m_dir1["counts"]["gold"][1], "recall": m_dir1["entity_recall"], "fa": m_dir1["counts"]["fired"][0], "tr_pauc": m_dir1["transcript_pauc"]["pauc@0.001"]},
            "real_c": {"hits": m_dir2["counts"]["gold"][0], "total": m_dir2["counts"]["gold"][1], "recall": m_dir2["entity_recall"], "fa": m_dir2["counts"]["fired"][0], "tr_pauc": m_dir2["transcript_pauc"]["pauc@0.001"]},
            "pooled_682": {"hits": m_pool["counts"]["gold"][0], "total": m_pool["counts"]["gold"][1], "recall": m_pool["entity_recall"], "thai_recall": m_pool["thai_recall"], "latin_recall": m_pool["latin_recall"], "fa": m_pool["counts"]["fired"][0], "ef_fa": m_pool["entity_free_fa"], "cand_pauc": m_pool["cand_pauc"]["pauc@0.001"], "tr_pauc": m_pool["transcript_pauc"]["pauc@0.001"], "deep47": m_pool["deep47_hits"], "norm_cer": norm_cer.get("real_682", {}).get("norm_cer_pct")},
            "hyps_sha256": rep["hyps_sha256"],
            "oof_preds_sha256": rep["oof_preds_sha256"]
        }
        print(f"SRC [{mname:30s}] ra={m_dir1['counts']['gold'][0]}/256(FA={m_dir1['counts']['fired'][0]}) rc={m_dir2['counts']['gold'][0]}/183(FA={m_dir2['counts']['fired'][0]}) | pool={m_pool['counts']['gold'][0]}/439({100*m_pool['entity_recall']:.2f}%) FA={m_pool['counts']['fired'][0]} tr_pAUC={m_pool['transcript_pauc']['pauc@0.001']:.4f}", flush=True)
    return results


def main():
    t0 = time.time()
    bench_dir = default_bench_dir()
    ctx = EvalContext(bench_dir)
    df = ctx.df_cand
    seeds = load_all_seed_scores(CACHE_OUT)

    baselines = json.load(open(os.path.join(SHARED_DIR, "baselines", "baselines_summary.json"), encoding="utf-8"))
    budgets = baselines["budgets_by_outer_fold"]
    ref_map = {n: {r["utt_id"]: r["text"] for r in map(json.loads, open(os.path.join(SHARED_DIR, f"baselines/hyps/{n}/bias@50.jsonl"), encoding="utf-8"))} for n in ["v5_clean", "global_2p", "platt_1d"]}

    deep_47_pairs = []
    v5_hyps = ref_map["v5_clean"]
    for u in ctx.utt_order:
        if ctx.utt_meta[u]["split"] != "real":
            continue
        m = ctx.utt_meta[u]
        hs = ctx.sc_norm.despace(ctx.sc_tok.token_str(ctx.sc_tok.tokenize(ctx.sc_norm.normalize(v5_hyps[u]))))
        for mi, forms in enumerate(m["gold_forms_list"]):
            if not any(f in hs for f in forms):
                c_m = df[(df["id_utt_id"] == u) & (df["ref_matched_mention_idx"] == mi) & df["ref_is_in_win"]]
                if len(c_m) and float(c_m["feat_v5_p"].max()) < 0.10:
                    deep_47_pairs.append((u, mi))

    outer_ens3 = (seeds[2026]["outer_oof"] + seeds[2027]["outer_oof"] + seeds[2028]["outer_oof"]) / 3.0
    inner_ens3 = (seeds[2026]["inner_oof"] + seeds[2027]["inner_oof"] + seeds[2028]["inner_oof"]) / 3.0

    count_cache = {}
    cv5_res = {}
    ens3_specs = {}

    print("=== 2A. 3-Seed CV5 Ensemble & Per-Seed Variance ===", flush=True)
    for mname, kind, np_scale in [
        ("c2_standalone_ens3", "c2_standalone", 0.0),
        ("v5_plus_c2_ens3", "v5_plus_c2", 0.0),
        ("gbdt55_plus_c2_np_ens3", "gbdt55_plus_c2", 0.5),
        ("B3_inv_plus_c2_np_ens3", "B3_inv_plus_c2", 0.5)
    ]:
        rep, specs = run_cv5_method(mname, df, outer_ens3, inner_ens3, ctx, budgets, ref_map, kind, np_scale=np_scale, count_cache=count_cache)
        cv5_res[mname] = rep
        if kind != "c2_standalone":
            ens3_specs[mname] = specs

    for mbase, kind, np_scale in [
        ("v5_plus_c2", "v5_plus_c2", 0.0),
        ("gbdt55_plus_c2_np", "gbdt55_plus_c2", 0.5),
        ("B3_inv_plus_c2_np", "B3_inv_plus_c2", 0.5)
    ]:
        for s in (2027, 2028):
            mname = f"{mbase}_s{s}"
            rep, _ = run_cv5_method(mname, df, seeds[s]["outer_oof"], seeds[s]["inner_oof"], ctx, budgets, ref_map, kind, np_scale=np_scale, count_cache=count_cache)
            cv5_res[mname] = rep

    seed_stats = {}
    s26_paths = {
        "v5_plus_c2": os.path.join(WORKERS_OUT, "v5_plus_c2_eval.json"),
        "gbdt55_plus_c2_np": os.path.join(WORKERS_OUT, "headline_hyps", "gbdt55_plus_c2_np", "eval_report.json"),
        "B3_inv_plus_c2_np": os.path.join(WORKERS_OUT, "headline_hyps", "B3_inv_plus_c2_np", "eval_report.json")
    }
    for mbase, p26 in s26_paths.items():
        r26 = json.load(open(p26, encoding="utf-8"))
        reps = {2026: r26, 2027: cv5_res[f"{mbase}_s2027"], 2028: cv5_res[f"{mbase}_s2028"]}
        recs = [100.0 * reps[s]["metrics"]["slices"]["real"]["entity_recall"] for s in (2026, 2027, 2028)]
        fas = [reps[s]["metrics"]["slices"]["real"]["counts"]["fired"][0] for s in (2026, 2027, 2028)]
        trp = [reps[s]["pauc"]["transcript_sweep"]["real"]["pauc"]["pauc@0.001"] for s in (2026, 2027, 2028)]
        seed_stats[mbase] = {
            "real_recall_pct_by_seed": {str(s): round(recs[i], 3) for i, s in enumerate((2026, 2027, 2028))},
            "real_recall_mean_sd": [round(float(np.mean(recs)), 3), round(float(np.std(recs, ddof=1)), 3)],
            "real_recall_min_max": [round(float(min(recs)), 3), round(float(max(recs)), 3)],
            "real_fa_by_seed": {str(s): int(fas[i]) for i, s in enumerate((2026, 2027, 2028))},
            "tr_pauc_by_seed": {str(s): round(trp[i], 4) for i, s in enumerate((2026, 2027, 2028))},
            "tr_pauc_mean_sd": [round(float(np.mean(trp)), 4), round(float(np.std(trp, ddof=1)), 4)]
        }

    print("\n=== 2A-Secondary. True bias@0 and dis@50 (ens3) ===", flush=True)
    w_ctc, _ = load_ctc_head_weights()
    alias_fn = make_cached_alias_fn(ctx)
    sec_ens3 = eval_secondary_ens3(ctx, w_ctc, alias_fn, ens3_specs)

    print("\n=== 2B. Bidirectional Source-Held-Out (real_a <-> real_c) ===", flush=True)
    src_res = run_bidirectional_source_heldout(df, seeds, ctx, deep_47_pairs, count_cache)

    compact_cv5 = {}
    for m, rep in cv5_res.items():
        sl = rep["metrics"]["slices"]
        compact_cv5[m] = {
            "real_hits": sl["real"]["counts"]["gold"][0],
            "real_recall": sl["real"]["entity_recall"],
            "real_thai_recall": sl["real_thai"]["entity_recall"],
            "real_latin_recall": sl["real_latin"]["entity_recall"],
            "unseen_real_recall": sl["unseen_real"]["entity_recall"],
            "real_fa": sl["real"]["counts"]["fired"][0],
            "overall_hits": sl["overall"]["counts"]["gold"][0],
            "overall_fa": sl["overall"]["counts"]["fired"][0],
            "overall_cer": sl["overall"]["cer"],
            "real_b_cer": sl["real"]["b_cer"],
            "real_u_cer": sl["real"]["u_cer"],
            "ef_fa": sl["entity_free"]["counts"]["fired"][0],
            "ef_norm_cer": rep["metrics"]["normalization_score"]["entity_free"]["norm_cer_pct"],
            "cand_pauc": rep["pauc"]["candidate_ranking"]["real"]["pauc"],
            "tr_pauc": rep["pauc"]["transcript_sweep"]["real"]["pauc"],
            "hyps_sha256": rep.get("hyps_sha256"),
            "oof_preds_sha256": rep.get("oof_preds_sha256")
        }

    summary = {
        "elapsed_s": round(time.time() - t0, 2),
        "n_deep47": len(deep_47_pairs),
        "cv5": compact_cv5,
        "seed_variance_3seed": seed_stats,
        "secondary_lists_ens3": sec_ens3,
        "source_heldout": src_res
    }
    sum_path = os.path.join(WORKERS_OUT, "wsc_sanity_check_summary.json")
    atomic_write_bytes(sum_path, (json.dumps(summary, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    print(f"\nSaved {sum_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
