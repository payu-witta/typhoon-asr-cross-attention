from __future__ import annotations
import json
import math
import os
import sys
import time
import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
from research import paths as _paths
import evaluate_oof as ev

ARTIFACTS_DIR = str(_paths.ARTIFACTS_DIR)

FA_BUDGETS_BY_FOLD = {
    0: {"real": 16, "overall": 26},
    1: {"real": 15, "overall": 27},
    2: {"real": 17, "overall": 30},
    3: {"real": 14, "overall": 26},
    4: {"real": 14, "overall": 23}
}

BASE_HYPS = {
    "v5_clean": f"{ARTIFACTS_DIR}/baselines/hyps/v5_clean/bias@50.jsonl",
    "global_2p": f"{ARTIFACTS_DIR}/baselines/hyps/global_2p/bias@50.jsonl",
    "platt_1d": f"{ARTIFACTS_DIR}/baselines/hyps/platt_1d/bias@50.jsonl"
}


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def clip_logit(z: np.ndarray, bound: float = 20.0) -> np.ndarray:
    return np.clip(np.asarray(z, dtype=np.float64), -bound, bound)


def load_ref_hyps() -> dict[str, dict[str, str]]:
    out = {}
    for k, p in BASE_HYPS.items():
        if os.path.exists(p):
            out[k] = {r["utt_id"]: r["text"] for r in map(json.loads, open(p, encoding="utf-8"))}
    return out


def compute_cohort_features(df: pd.DataFrame, fit_mask: np.ndarray | None = None, prior_m: float = 3.0) -> pd.DataFrame:
    z = df["feat_v5_raw_logit"].to_numpy(dtype=np.float64)
    s = df["feat_score"].to_numpy(dtype=np.float64)
    t0 = df["id_t0"].to_numpy(dtype=np.int64)
    t1 = df["id_t1"].to_numpy(dtype=np.int64)
    uids = df["id_utt_id"].to_numpy()
    p90 = df["feat_spot_s_p90"].to_numpy(dtype=np.float64)
    med = df["feat_spot_s_median"].to_numpy(dtype=np.float64)

    if fit_mask is not None and fit_mask.any():
        mu0 = float(np.mean(z[fit_mask]))
        sd0 = float(max(1.0, np.std(z[fit_mask])))
    else:
        mu0 = float(np.mean(z))
        sd0 = float(max(1.0, np.std(z)))

    n = len(df)
    loo_nonov_n = np.zeros(n, dtype=np.float64)
    loo_nonov_z_norm = np.zeros(n, dtype=np.float64)
    loo_nonov_z_asnorm = np.zeros(n, dtype=np.float64)
    loo_z_gap_best = np.zeros(n, dtype=np.float64)
    ov_z_margin = np.zeros(n, dtype=np.float64)
    ov_s_margin = np.zeros(n, dtype=np.float64)

    by_utt = {}
    for idx, uid in enumerate(uids):
        by_utt.setdefault(uid, []).append(idx)

    for idxs in by_utt.values():
        m = len(idxs)
        if m == 1:
            i = idxs[0]
            loo_nonov_n[i] = 0.0
            loo_nonov_z_norm[i] = (z[i] - mu0) / sd0
            loo_nonov_z_asnorm[i] = z[i] - mu0
            loo_z_gap_best[i] = 0.0
            ov_z_margin[i] = 0.0
            ov_s_margin[i] = 0.0
            continue
        ia = np.asarray(idxs, dtype=np.int64)
        zu = z[ia]
        su = s[ia]
        t0u = t0[ia]
        t1u = t1[ia]
        for pos, i in enumerate(ia):
            other = np.arange(m) != pos
            ov_mask = other & (t1u >= t0[i]) & (t0u <= t1[i])
            nonov_mask = other & (~ov_mask)

            loo_z_gap_best[i] = float(np.clip(z[i] - np.max(zu[other]), -10.0, 10.0))

            if ov_mask.any():
                ov_z_margin[i] = float(np.clip(z[i] - np.max(zu[ov_mask]), -10.0, 15.0))
                ov_s_margin[i] = float(np.clip(s[i] - np.max(su[ov_mask]), -5.0, 8.0))

            k_nonov = int(nonov_mask.sum())
            loo_nonov_n[i] = float(k_nonov)
            if k_nonov == 0:
                loo_nonov_z_norm[i] = (z[i] - mu0) / sd0
                loo_nonov_z_asnorm[i] = z[i] - mu0
            else:
                zn = zu[nonov_mask]
                mu_hat = (zn.sum() + prior_m * mu0) / (k_nonov + prior_m)
                ss = float(np.sum((zn - mu_hat) ** 2))
                sd_hat = math.sqrt((ss + prior_m * (sd0 ** 2)) / (k_nonov + prior_m))
                loo_nonov_z_norm[i] = (z[i] - mu_hat) / max(1.0, sd_hat)
                top_k = np.sort(zn)[-min(3, k_nonov):]
                loo_nonov_z_asnorm[i] = float(np.clip(z[i] - np.mean(top_k), -10.0, 15.0))

    spot_spread = np.maximum(0.25, p90 - med)
    return pd.DataFrame({
        "coh_loo_nonov_z_norm": np.clip(loo_nonov_z_norm, -6.0, 6.0),
        "coh_loo_nonov_z_asnorm": np.clip(loo_nonov_z_asnorm, -10.0, 15.0),
        "coh_loo_z_gap_best": loo_z_gap_best,
        "coh_ov_z_margin": ov_z_margin,
        "coh_ov_s_margin": ov_s_margin,
        "coh_spot_s_minus_p90": np.clip(df["feat_spot_s_minus_p90"].to_numpy(dtype=np.float64), -4.0, 6.0),
        "coh_spot_s_z": np.clip((s - med) / spot_spread, -4.0, 8.0),
        "coh_has_nonov": (loo_nonov_n > 0).astype(np.float64)
    }, index=df.index)


def build_feature_groups(df: pd.DataFrame, coh: pd.DataFrame | None = None) -> dict[str, tuple[np.ndarray, list[str]]]:
    is_lat = df["feat_is_latin"].to_numpy(dtype=np.float64)
    K = np.maximum(1.0, df["feat_K"].to_numpy(dtype=np.float64))
    has_via = df["feat_has_via"].to_numpy(dtype=np.float64)
    nchg = df["feat_nchg"].to_numpy(dtype=np.float64)
    len_nk = np.maximum(1.0, df["feat_v5_41"].to_numpy(dtype=np.float64))

    kw_X = np.column_stack([
        is_lat,
        np.log1p(K),
        (K <= 4.0).astype(np.float64),
        has_via,
        (nchg == 0.0).astype(np.float64),
        np.clip(nchg / len_nk, 0.0, 3.0)
    ])
    kw_names = ["is_lat", "log1p_K", "K_le_4", "has_via", "nchg_0", "nchg_ratio"]

    dur = np.maximum(1.0, df["feat_v5_35"].to_numpy(dtype=np.float64))
    qmf_X = np.column_stack([
        df["feat_span_ctc_entropy_mean"].to_numpy(dtype=np.float64),
        df["feat_span_ctc_entropy_min"].to_numpy(dtype=np.float64),
        df["feat_span_top2_margin_mean"].to_numpy(dtype=np.float64),
        df["feat_span_top2_margin_min"].to_numpy(dtype=np.float64),
        df["feat_span_nonblank_prob_mean"].to_numpy(dtype=np.float64),
        df["feat_utt_ctc_entropy_mean"].to_numpy(dtype=np.float64),
        df["feat_utt_blank_frac"].to_numpy(dtype=np.float64),
        df["feat_span_entropy_vs_utt"].to_numpy(dtype=np.float64),
        np.log1p(dur),
        np.clip(dur / K, 0.0, 3.0)
    ])
    qmf_names = [
        "span_ent_mean", "span_ent_min", "span_t2m_mean", "span_t2m_min",
        "span_nb_prob", "utt_ent_mean", "utt_blank_frac", "span_ent_vs_utt",
        "log1p_dur", "dur_per_K"
    ]

    agree_X = np.column_stack([
        df["feat_score"].to_numpy(dtype=np.float64),
        df["feat_min"].to_numpy(dtype=np.float64),
        np.clip(df["feat_dtdt"].to_numpy(dtype=np.float64) / K, -25.0, 5.0),
        np.clip(df["feat_dctc"].to_numpy(dtype=np.float64) / K, -25.0, 5.0),
        df["feat_v5_51"].to_numpy(dtype=np.float64),
        df["feat_v5_52"].to_numpy(dtype=np.float64),
        np.clip(df["feat_v5_54"].to_numpy(dtype=np.float64), -12.0, 2.0)
    ])
    agree_names = ["score", "min", "dtdt_per_K", "dctc_per_K", "xsim_base", "xsim_ctc", "m_minus_s"]

    has_ov = df["feat_has_ov"].to_numpy(dtype=np.float64)
    s_ov_gap = np.where(has_ov > 0.5, np.clip(df["feat_score"].to_numpy(dtype=np.float64) - df["feat_s_ov"].to_numpy(dtype=np.float64), -5.0, 10.0), 0.0)
    ov_zm = np.where(has_ov > 0.5, np.clip(df["feat_ov_z_margin"].to_numpy(dtype=np.float64), -10.0, 20.0), 0.0)
    comp_X = np.column_stack([
        has_ov,
        np.log1p(df["feat_ov_count"].to_numpy(dtype=np.float64)),
        df["feat_ov_max_p"].to_numpy(dtype=np.float64),
        s_ov_gap,
        ov_zm,
        np.log1p(df["feat_n_rows"].to_numpy(dtype=np.float64))
    ])
    comp_names = ["has_ov", "log1p_ov_cnt", "ov_max_p", "s_ov_gap", "ov_z_margin", "log1p_n_rows"]
    comp_inv_X = np.column_stack([has_ov, df["feat_ov_max_p"].to_numpy(dtype=np.float64), s_ov_gap, ov_zm])
    comp_inv_names = ["has_ov", "ov_max_p", "s_ov_gap", "ov_z_margin"]

    out = {
        "kw": (kw_X, kw_names),
        "qmf": (qmf_X, qmf_names),
        "agree": (agree_X, agree_names),
        "comp": (comp_X, comp_names),
        "comp_inv": (comp_inv_X, comp_inv_names)
    }
    if coh is not None:
        coh_names = list(coh.columns)
        out["coh"] = (coh[coh_names].to_numpy(dtype=np.float64), coh_names)
    return out


def concat_groups(groups: dict[str, tuple[np.ndarray, list[str]]], keys: list[str]) -> tuple[np.ndarray, list[str]]:
    if not keys:
        n = next(iter(groups.values()))[0].shape[0]
        return np.zeros((n, 0), dtype=np.float64), []
    Xs = [groups[k][0] for k in keys]
    names = [n for k in keys for n in groups[k][1]]
    return np.hstack(Xs), names


def make_train_weights(df_tr: pd.DataFrame, regime: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    clean = (~df_tr["ref_is_ambiguous"].to_numpy(dtype=bool)) & (~df_tr["ref_is_wrong_span"].to_numpy(dtype=bool))
    is_real = df_tr["ref_split"].to_numpy() == "real"
    y = df_tr["ref_y_primary"].to_numpy(dtype=np.float64)
    if regime == "all_unweighted":
        mask = clean
        w = np.ones(len(df_tr), dtype=np.float64)
    elif regime == "real_only":
        mask = clean & is_real
        w = np.ones(len(df_tr), dtype=np.float64)
    elif regime.startswith("real_w"):
        rw = float(regime.split("real_w")[1])
        mask = clean
        w = np.where(is_real, rw, 1.0)
    else:
        raise ValueError(f"unknown regime: {regime}")
    return mask, y[mask], w[mask]


class Standardizer:
    def __init__(self):
        self.mu = None
        self.sd = None

    def fit(self, X: np.ndarray, w: np.ndarray | None = None) -> Standardizer:
        if X.shape[1] == 0:
            self.mu = np.zeros(0, dtype=np.float64)
            self.sd = np.ones(0, dtype=np.float64)
            return self
        if w is None:
            self.mu = X.mean(axis=0)
            self.sd = X.std(axis=0)
        else:
            ws = w / max(1e-12, w.sum())
            self.mu = (X * ws[:, None]).sum(axis=0)
            var = ((X - self.mu) ** 2 * ws[:, None]).sum(axis=0)
            self.sd = np.sqrt(var)
        self.sd = np.where(self.sd < 1e-6, 1.0, self.sd)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if X.shape[1] == 0:
            return X
        return np.clip((X - self.mu) / self.sd, -8.0, 8.0)


def fit_llr_calibrator(z: np.ndarray, X_raw: np.ndarray, y: np.ndarray, w: np.ndarray, mode: str = "affine", reg_b: float = 1.0, reg_a: float = 10.0, fa_neg_mask: np.ndarray | None = None, neg_upweight: float = 1.0, top_push_weight: float = 0.0, top_push_tau: float = 1.0) -> dict:
    from scipy.optimize import minimize

    z_mu = float(np.average(z, weights=w))
    z_sd = float(max(1.0, math.sqrt(np.average((z - z_mu) ** 2, weights=w))))
    zn = (z - z_mu) / z_sd

    scaler = Standardizer().fit(X_raw, w)
    Phi = scaler.transform(X_raw)
    d = Phi.shape[1]

    w_eff = w.copy()
    if fa_neg_mask is not None and neg_upweight != 1.0:
        w_eff = np.where((y < 0.5) & fa_neg_mask, w_eff * neg_upweight, w_eff)
    w_mean = max(1e-12, float(w_eff.mean()))
    wn = w_eff / w_mean

    if mode == "additive":
        theta0 = np.zeros(2 + d, dtype=np.float64)
        theta0[0] = math.log(max(0.1, z_sd))
    elif mode == "affine":
        theta0 = np.zeros(2 + 2 * d, dtype=np.float64)
        theta0[0] = math.log(max(0.1, z_sd))
    else:
        raise ValueError(f"unknown mode: {mode}")

    pos_idx = np.where(y > 0.5)[0]
    if fa_neg_mask is not None:
        neg_idx = np.where((y < 0.5) & fa_neg_mask)[0]
    else:
        neg_idx = np.where(y < 0.5)[0]
    if top_push_weight > 0.0 and len(neg_idx) > 600:
        neg_order = np.argsort(-z[neg_idx])[:600]
        neg_idx = neg_idx[neg_order]

    n_samples = len(y)

    def unpack(th):
        a0 = th[0]
        b0 = th[1]
        wb = th[2:2 + d]
        wa = th[2 + d:] if mode == "affine" else None
        return a0, b0, wb, wa

    def loss_and_grad(th):
        a0, b0, wb, wa = unpack(th)
        u = a0 + (Phi @ wa if wa is not None else 0.0)
        th_u = np.tanh(0.5 * u)
        log_a = 2.0 * th_u
        a = np.exp(log_a)
        dlog_a_du = 1.0 - th_u ** 2

        logit = a * zn + b0 + (Phi @ wb if d > 0 else 0.0)
        sp = np.logaddexp(0.0, logit)
        nll = np.sum(wn * (sp - y * logit)) / n_samples
        p = sigmoid(logit)
        d_logit = wn * (p - y) / n_samples

        loss = nll + 0.5 * reg_b * float(np.sum(wb ** 2)) / n_samples
        if wa is not None:
            loss += 0.5 * reg_a * float(np.sum(wa ** 2)) / n_samples

        if top_push_weight > 0.0 and len(pos_idx) > 0 and len(neg_idx) > 0:
            zp = logit[pos_idx][:, None]
            zneg = logit[neg_idx][None, :]
            diff = (zneg - zp) / top_push_tau
            w_pair = (wn[pos_idx][:, None] * wn[neg_idx][None, :])
            w_pair_sum = max(1e-12, float(w_pair.sum()))
            tp_mat = np.logaddexp(0.0, diff)
            loss += top_push_weight * float(np.sum(w_pair * tp_mat)) / w_pair_sum
            sig_d = sigmoid(diff) * (w_pair / (w_pair_sum * top_push_tau)) * top_push_weight
            np.add.at(d_logit, pos_idx, -sig_d.sum(axis=1))
            np.add.at(d_logit, neg_idx, sig_d.sum(axis=0))

        g_b0 = float(np.sum(d_logit))
        g_wb = (Phi.T @ d_logit + (reg_b / n_samples) * wb) if d > 0 else np.zeros(0, dtype=np.float64)
        d_u = d_logit * (a * zn) * dlog_a_du
        g_a0 = float(np.sum(d_u))
        if wa is not None:
            g_wa = Phi.T @ d_u + (reg_a / n_samples) * wa
            grad = np.concatenate([[g_a0, g_b0], g_wb, g_wa])
        else:
            grad = np.concatenate([[g_a0, g_b0], g_wb])
        return float(loss), grad

    res = minimize(loss_and_grad, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 400, "ftol": 1e-12, "gtol": 1e-8})
    a0, b0, wb, wa = unpack(res.x)
    return {
        "mode": mode,
        "z_mu": z_mu,
        "z_sd": z_sd,
        "sc_mu": scaler.mu,
        "sc_sd": scaler.sd,
        "a0": float(a0),
        "b0": float(b0),
        "wb": wb,
        "wa": wa,
        "n_params": int(len(res.x)),
        "converged": bool(res.success)
    }


def predict_llr_calibrator(model: dict, z: np.ndarray, X_raw: np.ndarray) -> np.ndarray:
    zn = (z - model["z_mu"]) / model["z_sd"]
    d = len(model["sc_mu"])
    if d > 0:
        Phi = np.clip((X_raw - model["sc_mu"]) / model["sc_sd"], -8.0, 8.0)
        b = model["b0"] + Phi @ model["wb"]
        if model["mode"] == "affine":
            u = model["a0"] + Phi @ model["wa"]
        else:
            u = np.full(len(z), model["a0"], dtype=np.float64)
    else:
        b = np.full(len(z), model["b0"], dtype=np.float64)
        u = np.full(len(z), model["a0"], dtype=np.float64)
    a = np.exp(2.0 * np.tanh(0.5 * u))
    return clip_logit(a * zn + b)


def eval_threshold_fast(uid_list: list[str], by_utt_cands: dict[str, tuple[np.ndarray, list[str], np.ndarray, np.ndarray]], scores: np.ndarray, is_real_utt: dict[str, bool], ctx: ev.EvalContext, theta: float) -> tuple[int, int, int, int]:
    rl_hits = rl_fa = ov_hits = ov_fa = 0
    for uid in uid_list:
        c_idxs, kws, t0s, t1s = by_utt_cands.get(uid, (None, None, None, None))
        if c_idxs is None:
            hyp = ctx.utt_meta[uid]["base_text"]
        else:
            sc = scores[c_idxs]
            mask = sc >= theta
            if not mask.any():
                hyp = ctx.utt_meta[uid]["base_text"]
            else:
                sel = np.where(mask)[0]
                order = sel[np.argsort(-sc[sel], kind="mergesort")]
                taken = []
                for pos in order:
                    a0, a1 = int(t0s[pos]), int(t1s[pos])
                    if all(a1 < t["t0"] or a0 > t["t1"] for t in taken):
                        taken.append({"keyword": kws[pos], "p": float(sc[pos]), "t0": a0, "t1": a1})
                acc = sorted(taken, key=lambda x: x["t0"])
                hyp = ctx.transplant_cached(uid, acc)
        c = ctx.fast_utt_counts(uid, hyp)
        ov_hits += c["gold_hits"]
        ov_fa += c["fa"]
        if is_real_utt[uid]:
            rl_hits += c["gold_hits"]
            rl_fa += c["fa"]
    return rl_hits, rl_fa, ov_hits, ov_fa


def select_threshold_1d(uid_list: list[str], df_sub: pd.DataFrame, scores_sub: np.ndarray, ctx: ev.EvalContext, max_real_fa: int, max_overall_fa: int) -> dict:
    kws = df_sub["id_keyword"].tolist()
    t0s = df_sub["id_t0"].to_numpy(dtype=np.int64)
    t1s = df_sub["id_t1"].to_numpy(dtype=np.int64)
    uids = df_sub["id_utt_id"].tolist()
    tmp = {}
    for pos, uid in enumerate(uids):
        tmp.setdefault(uid, []).append(pos)

    utt_items = []
    base_rh = base_rfa = base_oh = base_ofa = 0
    for uid in uid_list:
        is_rl = (ctx.utt_meta[uid]["split"] == "real")
        bc = ctx.fast_utt_counts(uid, ctx.utt_meta[uid]["base_text"])
        b_gh, b_fa = bc["gold_hits"], bc["fa"]
        base_oh += b_gh
        base_ofa += b_fa
        if is_rl:
            base_rh += b_gh
            base_rfa += b_fa
        pos_list = tmp.get(uid)
        if pos_list:
            pa = np.asarray(pos_list, dtype=np.int64)
            sc = scores_sub[pa]
            order = np.argsort(-sc, kind="mergesort")
            utt_items.append((uid, is_rl, b_gh, b_fa, sc[order], [kws[p] for p in pa[order]], t0s[pa[order]], t1s[pa[order]]))

    dist_mask = df_sub["ref_is_scored_distractor"].to_numpy(dtype=bool)
    dist_scores = np.sort(scores_sub[dist_mask])[::-1]
    top_dist = dist_scores[:min(120, len(dist_scores))]
    gold_mask = df_sub["ref_y_primary"].to_numpy(dtype=bool)
    gold_near = scores_sub[gold_mask]
    lo_b = float(top_dist[min(len(top_dist) - 1, 80)]) - 0.5 if len(top_dist) else -4.0
    hi_b = float(top_dist[0]) + 0.2 if len(top_dist) else 4.0
    gold_in = gold_near[(gold_near >= lo_b) & (gold_near <= hi_b)]
    grid = np.unique(np.concatenate([
        np.linspace(lo_b, hi_b, 81),
        top_dist[:80] + 1e-5,
        top_dist[:80] - 1e-5,
        gold_in - 1e-5
    ]))
    grid = np.sort(grid)[::-1]

    active_items = [it for it in utt_items if it[4][0] >= float(grid[-1])]
    acc_cache = {}
    best_feas = []
    best_feas_key = None
    best_infeas = None

    for th in grid:
        th_f = float(th)
        rh, rfa, oh, ofa = base_rh, base_rfa, base_oh, base_ofa
        for uid, is_rl, b_gh, b_fa, sc_ord, k_ord, t0_ord, t1_ord in active_items:
            if sc_ord[0] < th_f:
                continue
            taken = []
            for pos in range(len(sc_ord)):
                if sc_ord[pos] < th_f:
                    break
                a0, a1 = int(t0_ord[pos]), int(t1_ord[pos])
                if all(a1 < t["t0"] or a0 > t["t1"] for t in taken):
                    taken.append({"keyword": k_ord[pos], "p": float(sc_ord[pos]), "t0": a0, "t1": a1})
            acc = sorted(taken, key=lambda x: x["t0"])
            ckey = (uid, tuple((a["keyword"], a["t0"], a["t1"]) for a in acc))
            cnt = acc_cache.get(ckey)
            if cnt is None:
                hyp = ctx.transplant_cached(uid, acc)
                c = ctx.fast_utt_counts(uid, hyp)
                cnt = (c["gold_hits"], c["fa"])
                acc_cache[ckey] = cnt
            d_gh = cnt[0] - b_gh
            d_fa = cnt[1] - b_fa
            oh += d_gh
            ofa += d_fa
            if is_rl:
                rh += d_gh
                rfa += d_fa

        feasible = (rfa <= max_real_fa) and (ofa <= max_overall_fa)
        if feasible:
            key = (rh, oh, -rfa, -ofa)
            if best_feas_key is None or key > best_feas_key:
                best_feas_key = key
                best_feas = [{"feasible": True, "theta": th_f, "real_hits": rh, "real_fa": rfa, "overall_hits": oh, "overall_fa": ofa}]
            elif key == best_feas_key:
                best_feas.append({"feasible": True, "theta": th_f, "real_hits": rh, "real_fa": rfa, "overall_hits": oh, "overall_fa": ofa})
        else:
            excess = max(0, rfa - max_real_fa) + max(0, ofa - max_overall_fa)
            key = (-excess, rh, oh, -rfa, -ofa)
            if best_infeas is None or key > best_infeas[0]:
                best_infeas = (key, {"feasible": False, "theta": th_f, "real_hits": rh, "real_fa": rfa, "overall_hits": oh, "overall_fa": ofa})
        if rfa > max_real_fa + 25 and ofa > max_overall_fa + 35:
            break

    if best_feas:
        thetas = [r["theta"] for r in best_feas]
        mid_th = 0.5 * (min(thetas) + max(thetas))
        res = dict(best_feas[0])
        res["theta"] = float(mid_th)
        return res
    return best_infeas[1]


def eval_threshold_2d(uid_list: list[str], by_utt_cands: dict[str, tuple[np.ndarray, list[str], np.ndarray, np.ndarray, np.ndarray]], scores: np.ndarray, is_real_utt: dict[str, bool], ctx: ev.EvalContext, th_thai: float, th_lat: float) -> tuple[int, int, int, int]:
    rl_hits = rl_fa = ov_hits = ov_fa = 0
    for uid in uid_list:
        c_idxs, kws, t0s, t1s, is_lat = by_utt_cands.get(uid, (None, None, None, None, None))
        if c_idxs is None:
            hyp = ctx.utt_meta[uid]["base_text"]
        else:
            sc = scores[c_idxs]
            th = np.where(is_lat, th_lat, th_thai)
            mask = sc >= th
            if not mask.any():
                hyp = ctx.utt_meta[uid]["base_text"]
            else:
                sel = np.where(mask)[0]
                order = sel[np.argsort(-sc[sel], kind="mergesort")]
                taken = []
                for pos in order:
                    a0, a1 = int(t0s[pos]), int(t1s[pos])
                    if all(a1 < t["t0"] or a0 > t["t1"] for t in taken):
                        taken.append({"keyword": kws[pos], "p": float(sc[pos]), "t0": a0, "t1": a1})
                acc = sorted(taken, key=lambda x: x["t0"])
                hyp = ctx.transplant_cached(uid, acc)
        c = ctx.fast_utt_counts(uid, hyp)
        ov_hits += c["gold_hits"]
        ov_fa += c["fa"]
        if is_real_utt[uid]:
            rl_hits += c["gold_hits"]
            rl_fa += c["fa"]
    return rl_hits, rl_fa, ov_hits, ov_fa
