from __future__ import annotations
import argparse
import json
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import gbdt_common as wc


def valid_label_mask(df: pd.DataFrame, label_col: str) -> np.ndarray:
    amb = df["ref_is_ambiguous"].to_numpy(dtype=bool)
    if label_col == "ref_y_primary":
        return ~amb
    return ~amb


def hgb_fit(df_tr: pd.DataFrame, cfg: dict) -> dict:
    cols = cfg["cols"]
    wc.assert_feat_only(cols)
    mask = valid_label_mask(df_tr, cfg["label_col"])
    if cfg.get("split_filter") == "real":
        mask = mask & (df_tr["ref_split"].to_numpy() == "real")
    elif cfg.get("split_filter") == "synth":
        mask = mask & (df_tr["ref_split"].to_numpy() == "synth")

    sub = df_tr[mask]
    X = sub[cols].to_numpy(dtype=np.float32)
    y = sub[cfg["label_col"]].to_numpy(dtype=int)

    w = np.ones(len(sub), dtype=float)
    w_real = float(cfg.get("w_real", 1.0))
    if w_real != 1.0:
        w = np.where(sub["ref_split"].to_numpy() == "real", w_real, 1.0)
    w_fa = float(cfg.get("w_fa", 1.0))
    if w_fa != 1.0:
        w = np.where(sub["ref_y_fa_neg"].to_numpy(dtype=bool), w * w_fa, w)
    if cfg.get("hnm_hpm"):
        p_v5 = sub["feat_v5_p"].to_numpy(dtype=float)
        hn = (~sub["ref_is_gold_listed"].to_numpy(dtype=bool)) & (p_v5 >= float(cfg.get("hn_thresh", 0.05)))
        hp = (sub["ref_split"].to_numpy() == "real") & sub["ref_y_primary"].to_numpy(dtype=bool) & (p_v5 < float(cfg.get("hp_thresh", 0.60)))
        w = np.where(hn, w * float(cfg.get("w_hn", 3.0)), w)
        w = np.where(hp, w * float(cfg.get("w_hp", 2.0)), w)

    clf = HistGradientBoostingClassifier(
        max_iter=int(cfg.get("max_iter", 150)),
        learning_rate=float(cfg.get("lr", 0.06)),
        max_leaf_nodes=int(cfg.get("max_leaf_nodes", 15)),
        min_samples_leaf=int(cfg.get("min_samples_leaf", 20)),
        l2_regularization=float(cfg.get("l2", 3.0)),
        random_state=2026
    )
    clf.fit(X, y, sample_weight=w)
    return {"clf": clf, "cols": cols}


def hgb_pred(m: dict, df_sub: pd.DataFrame, cfg: dict) -> np.ndarray:
    X = df_sub[m["cols"]].to_numpy(dtype=np.float32)
    return m["clf"].decision_function(X).astype(float)


def res_lin_fit(df_tr: pd.DataFrame, cfg: dict) -> dict:
    cols = cfg["cols"]
    wc.assert_feat_only(cols)
    mask = valid_label_mask(df_tr, cfg["label_col"])
    sub = df_tr[mask]
    X = sub[cols].to_numpy(dtype=float)
    y = sub[cfg["label_col"]].to_numpy(dtype=float)
    z0 = sub["feat_v5_raw_logit"].to_numpy(dtype=float)
    w = np.where(sub["ref_split"].to_numpy() == "real", float(cfg.get("w_real", 4.0)), 1.0)
    if float(cfg.get("w_fa", 1.0)) != 1.0:
        w = np.where(sub["ref_y_fa_neg"].to_numpy(dtype=bool), w * float(cfg["w_fa"]), w)
    if cfg.get("hnm_hpm"):
        p_v5 = sub["feat_v5_p"].to_numpy(dtype=float)
        hn = (~sub["ref_is_gold_listed"].to_numpy(dtype=bool)) & (p_v5 >= 0.05)
        hp = (sub["ref_split"].to_numpy() == "real") & sub["ref_y_primary"].to_numpy(dtype=bool) & (p_v5 < 0.60)
        w = np.where(hn, w * float(cfg.get("w_hn", 3.0)), w)
        w = np.where(hp, w * float(cfg.get("w_hp", 2.0)), w)
    m = wc.fit_l2_logreg_features(X, y, w, c_l2=float(cfg.get("c_l2", 1.0)), init_logits=z0)
    return {"model": m, "cols": cols}


def res_lin_pred(m: dict, df_sub: pd.DataFrame, cfg: dict) -> np.ndarray:
    X = df_sub[m["cols"]].to_numpy(dtype=float)
    z0 = df_sub["feat_v5_raw_logit"].to_numpy(dtype=float)
    return wc.pred_l2_logreg_features(X, m["model"], init_logits=z0)


def res_gbdt_fit(df_tr: pd.DataFrame, cfg: dict) -> dict:
    cols = cfg["cols"]
    wc.assert_feat_only(cols)
    mask = valid_label_mask(df_tr, cfg["label_col"])
    sub = df_tr[mask]
    X = sub[cols].to_numpy(dtype=np.float32)
    y = sub[cfg["label_col"]].to_numpy(dtype=float)
    z0 = sub["feat_v5_raw_logit"].to_numpy(dtype=float)
    w = np.where(sub["ref_split"].to_numpy() == "real", float(cfg.get("w_real", 4.0)), 1.0)
    if float(cfg.get("w_fa", 1.0)) != 1.0:
        w = np.where(sub["ref_y_fa_neg"].to_numpy(dtype=bool), w * float(cfg["w_fa"]), w)
    if cfg.get("hnm_hpm"):
        p_v5 = sub["feat_v5_p"].to_numpy(dtype=float)
        hn = (~sub["ref_is_gold_listed"].to_numpy(dtype=bool)) & (p_v5 >= float(cfg.get("hn_thresh", 0.05)))
        hp = (sub["ref_split"].to_numpy() == "real") & sub["ref_y_primary"].to_numpy(dtype=bool) & (p_v5 < float(cfg.get("hp_thresh", 0.60)))
        w = np.where(hn, w * float(cfg.get("w_hn", 3.0)), w)
        w = np.where(hp, w * float(cfg.get("w_hp", 2.0)), w)
    m = wc.fit_residual_gbdt(
        X, y, w, z0,
        n_trees=int(cfg.get("n_trees", 40)),
        lr=float(cfg.get("lr", 0.08)),
        max_depth=int(cfg.get("max_depth", 2)),
        min_samples_leaf=int(cfg.get("min_samples_leaf", 25)),
        l2_leaf=float(cfg.get("l2_leaf", 15.0)),
        seed=2026,
        pauc_alpha=float(cfg.get("pauc_alpha", 0.0)),
        pauc_top_k=int(cfg.get("pauc_top_k", 60)),
        pauc_tau=float(cfg.get("pauc_tau", 0.5))
    )
    return {"model": m, "cols": cols}


def res_gbdt_pred(m: dict, df_sub: pd.DataFrame, cfg: dict) -> np.ndarray:
    X = df_sub[m["cols"]].to_numpy(dtype=np.float32)
    z0 = df_sub["feat_v5_raw_logit"].to_numpy(dtype=float)
    return wc.pred_residual_gbdt(X, m["model"], init_logits=z0)


class ResNetHead(nn.Module):
    def __init__(self, d_in: int, hidden: int = 32):
        super().__init__()
        self.lin = nn.Linear(d_in, 1)
        self.mlp = nn.Sequential(nn.Linear(d_in, hidden), nn.SiLU(), nn.Dropout(0.2), nn.Linear(hidden, 1)) if hidden > 0 else None
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)
        if self.mlp is not None:
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x):
        out = self.lin(x)
        if self.mlp is not None:
            out = out + 0.5 * self.mlp(x)
        return out.squeeze(-1)


def pauc_net_fit(df_tr: pd.DataFrame, cfg: dict) -> dict:
    cols = cfg["cols"]
    wc.assert_feat_only(cols)
    mask = valid_label_mask(df_tr, cfg["label_col"])
    sub = df_tr[mask]
    X_raw = sub[cols].to_numpy(dtype=np.float32)
    mu = X_raw.mean(axis=0)
    sd = np.where(X_raw.std(axis=0) < 1e-6, 1.0, X_raw.std(axis=0))
    X = torch.tensor((X_raw - mu) / sd, dtype=torch.float32)
    y = torch.tensor(sub[cfg["label_col"]].to_numpy(dtype=np.float32), dtype=torch.float32)
    z0 = torch.tensor(sub["feat_v5_raw_logit"].to_numpy(dtype=np.float32), dtype=torch.float32)
    is_real = sub["ref_split"].to_numpy() == "real"
    w_np = np.where(is_real, float(cfg.get("w_real", 4.0)), 1.0).astype(np.float32)
    if float(cfg.get("w_fa", 1.0)) != 1.0:
        w_np = np.where(sub["ref_y_fa_neg"].to_numpy(dtype=bool), w_np * float(cfg["w_fa"]), w_np)
    w = torch.tensor(w_np, dtype=torch.float32)

    pos_idx = torch.where(y > 0.5)[0]
    neg_idx = torch.where(y < 0.5)[0]
    torch.manual_seed(2026)
    net = ResNetHead(X.shape[1], hidden=int(cfg.get("hidden", 32)))
    opt = torch.optim.AdamW(net.parameters(), lr=float(cfg.get("lr", 0.02)), weight_decay=float(cfg.get("wd", 0.05)))
    bce = nn.BCEWithLogitsLoss(reduction="none")
    alpha = float(cfg.get("pauc_alpha", 2.0))
    top_k = min(int(cfg.get("pauc_top_k", 80)), len(neg_idx))
    tau = float(cfg.get("pauc_tau", 0.5))

    net.train()
    for _ in range(int(cfg.get("epochs", 120))):
        opt.zero_grad()
        z = z0 + net(X)
        loss_bce = (w * bce(z, y)).sum() / w.sum()
        _, top_rel = torch.topk(z[neg_idx].detach(), k=top_k)
        hard_neg = neg_idx[top_rel]
        diff = (z[pos_idx][:, None] - z[hard_neg][None, :]) / tau
        pw = w[pos_idx][:, None]
        loss_pauc = (pw * torch.nn.functional.softplus(-diff)).sum() / (pw.sum() * top_k)
        loss = loss_bce + alpha * loss_pauc
        loss.backward()
        opt.step()

    net.eval()
    return {"net": net, "mu": mu, "sd": sd, "cols": cols}


def pauc_net_pred(m: dict, df_sub: pd.DataFrame, cfg: dict) -> np.ndarray:
    X_raw = df_sub[m["cols"]].to_numpy(dtype=np.float32)
    X = torch.tensor((X_raw - m["mu"]) / m["sd"], dtype=torch.float32)
    z0 = df_sub["feat_v5_raw_logit"].to_numpy(dtype=float)
    with torch.no_grad():
        dz = m["net"](X).numpy().astype(float)
    return z0 + dz


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="A0,A1,A2,A3")
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args()
    want = {s.strip() for s in a.steps.split(",") if s.strip()}
    sk = a.skip_existing

    bench_dir = wc.ev.default_bench_dir()
    ctx = wc.ev.EvalContext(bench_dir)
    df_cand = ctx.df_cand
    budgets = wc.v5_clean_budgets(ctx)
    f55 = wc.F55_COLS
    f55_qmf = wc.get_f55_qmf_cols(df_cand)
    fext = wc.get_fext_cols(df_cand, include_list_count=False)
    print(f"loaded context: n_cand={len(df_cand)} f55={len(f55)} f55_qmf={len(f55_qmf)} fext_clean={len(fext)}", flush=True)

    results = {}

    if "A0" in want:
        results["A0_synth_only"] = wc.run_nested_cv5_experiment(
            "A0_synth_only", df_cand, ctx, budgets, hgb_fit, hgb_pred,
            [{"cols": f55, "label_col": "ref_y_primary", "split_filter": "synth", "max_leaf_nodes": 15, "min_samples_leaf": 20, "l2": 3.0, "max_iter": 150}],
            save_headline=True, skip_existing=sk
        )
        results["A0_real_only"] = wc.run_nested_cv5_experiment(
            "A0_real_only", df_cand, ctx, budgets, hgb_fit, hgb_pred,
            [
                {"cols": f55, "label_col": "ref_y_primary", "split_filter": "real", "max_leaf_nodes": ml, "min_samples_leaf": 15, "l2": l2, "max_iter": 120}
                for ml in (7, 15) for l2 in (2.0, 8.0)
            ],
            save_headline=True, skip_existing=sk
        )
        results["A0_all_unweighted"] = wc.run_nested_cv5_experiment(
            "A0_all_unweighted", df_cand, ctx, budgets, hgb_fit, hgb_pred,
            [
                {"cols": f55, "label_col": "ref_y_primary", "split_filter": None, "w_real": 1.0, "max_leaf_nodes": 15, "min_samples_leaf": msl, "l2": l2, "max_iter": 150}
                for msl in (20, 35) for l2 in (2.0, 8.0)
            ],
            save_headline=True, skip_existing=sk
        )
        results["A0_real_weighted"] = wc.run_nested_cv5_experiment(
            "A0_real_weighted", df_cand, ctx, budgets, hgb_fit, hgb_pred,
            [
                {"cols": f55, "label_col": "ref_y_primary", "split_filter": None, "w_real": wr, "max_leaf_nodes": 15, "min_samples_leaf": 20, "l2": 5.0, "max_iter": 150}
                for wr in (2.0, 4.0, 8.0, 16.0)
            ],
            save_headline=True, skip_existing=sk
        )
        results["A0_lbl_strict"] = wc.run_nested_cv5_experiment(
            "A0_lbl_strict", df_cand, ctx, budgets, hgb_fit, hgb_pred,
            [
                {"cols": f55, "label_col": "ref_y_strict_gain", "split_filter": None, "w_real": wr, "max_leaf_nodes": 15, "min_samples_leaf": 20, "l2": 5.0, "max_iter": 150}
                for wr in (4.0, 8.0)
            ],
            save_headline=False, skip_existing=sk
        )

    if "A1" in want or "A1_clean" in want:
        if "A1" in want:
            results["A1_v5_res_linear_f55"] = wc.run_nested_cv5_experiment(
                "A1_v5_res_linear_f55", df_cand, ctx, budgets, res_lin_fit, res_lin_pred,
                [{"cols": f55, "label_col": "ref_y_primary", "w_real": wr, "c_l2": c} for wr in (2.0, 4.0, 8.0) for c in (0.1, 1.0)],
                save_headline=True, skip_existing=sk
            )
            results["A1_v5_res_gbdt_f55"] = wc.run_nested_cv5_experiment(
                "A1_v5_res_gbdt_f55", df_cand, ctx, budgets, res_gbdt_fit, res_gbdt_pred,
                [
                    {"cols": f55, "label_col": "ref_y_primary", "w_real": wr, "n_trees": nt, "lr": 0.08, "max_depth": 2, "min_samples_leaf": 25, "l2_leaf": 25.0}
                    for wr in (2.0, 4.0, 8.0) for nt in (25, 50)
                ],
                save_headline=True, skip_existing=sk
            )
        results["A1_v5_res_linear_fext_clean"] = wc.run_nested_cv5_experiment(
            "A1_v5_res_linear_fext_clean", df_cand, ctx, budgets, res_lin_fit, res_lin_pred,
            [{"cols": fext, "label_col": "ref_y_primary", "w_real": wr, "c_l2": c} for wr in (2.0, 4.0) for c in (0.1, 1.0)],
            save_headline=True, skip_existing=sk
        )
        results["A1_v5_res_gbdt_fext_clean"] = wc.run_nested_cv5_experiment(
            "A1_v5_res_gbdt_fext_clean", df_cand, ctx, budgets, res_gbdt_fit, res_gbdt_pred,
            [
                {"cols": fext, "label_col": "ref_y_primary", "w_real": wr, "n_trees": nt, "lr": 0.08, "max_depth": 2, "min_samples_leaf": 25, "l2_leaf": 25.0}
                for wr in (4.0, 8.0) for nt in (30, 60)
            ],
            save_headline=True, skip_existing=sk
        )
        results["A1_real_weighted_fext_clean"] = wc.run_nested_cv5_experiment(
            "A1_real_weighted_fext_clean", df_cand, ctx, budgets, hgb_fit, hgb_pred,
            [
                {"cols": fext, "label_col": "ref_y_primary", "split_filter": None, "w_real": wr, "max_leaf_nodes": 15, "min_samples_leaf": 20, "l2": 5.0, "max_iter": 150}
                for wr in (2.0, 4.0, 8.0)
            ],
            save_headline=True, skip_existing=sk
        )

    if "A2" in want:
        results["A2_inlist_hnm_gbdt_fext"] = wc.run_nested_cv5_experiment(
            "A2_inlist_hnm_gbdt_fext", df_cand, ctx, budgets, res_gbdt_fit, res_gbdt_pred,
            [
                {"cols": fext, "label_col": "ref_y_primary", "w_real": wr, "n_trees": 50, "lr": 0.08, "max_depth": 2, "min_samples_leaf": 25, "l2_leaf": 25.0, "hnm_hpm": True, "w_hn": whn, "w_hp": 2.0}
                for wr in (4.0, 8.0) for whn in (2.0, 4.0)
            ],
            save_headline=True, skip_existing=sk
        )
        results["A2_inlist_hnm_hgb_fext"] = wc.run_nested_cv5_experiment(
            "A2_inlist_hnm_hgb_fext", df_cand, ctx, budgets, hgb_fit, hgb_pred,
            [
                {"cols": fext, "label_col": "ref_y_primary", "split_filter": None, "w_real": wr, "max_leaf_nodes": 15, "min_samples_leaf": 20, "l2": 5.0, "max_iter": 150, "hnm_hpm": True, "w_hn": whn, "w_hp": 2.0}
                for wr in (4.0, 8.0) for whn in (2.0, 4.0)
            ],
            save_headline=True, skip_existing=sk
        )

    if "A2_v2" in want:
        results["A2_inlist_hnm_hgb_f55"] = wc.run_nested_cv5_experiment(
            "A2_inlist_hnm_hgb_f55", df_cand, ctx, budgets, hgb_fit, hgb_pred,
            [
                {"cols": f55, "label_col": "ref_y_primary", "split_filter": None, "w_real": wr, "max_leaf_nodes": 15, "min_samples_leaf": 20, "l2": 5.0, "max_iter": 150, "hnm_hpm": True, "w_hn": whn, "w_hp": 2.0}
                for wr in (4.0, 8.0) for whn in (2.0, 4.0)
            ],
            save_headline=True, skip_existing=sk
        )
        results["A2_inlist_hnm_hgb_f55_qmf"] = wc.run_nested_cv5_experiment(
            "A2_inlist_hnm_hgb_f55_qmf", df_cand, ctx, budgets, hgb_fit, hgb_pred,
            [
                {"cols": f55_qmf, "label_col": "ref_y_primary", "split_filter": None, "w_real": wr, "max_leaf_nodes": 15, "min_samples_leaf": 20, "l2": 5.0, "max_iter": 150, "hnm_hpm": True, "w_hn": whn, "w_hp": 2.0}
                for wr in (4.0, 8.0) for whn in (2.0, 4.0)
            ],
            save_headline=True, skip_existing=sk
        )
        results["A2_np_ucb_hgb_f55_qmf"] = wc.run_nested_cv5_experiment(
            "A2_np_ucb_hgb_f55_qmf", df_cand, ctx, budgets, hgb_fit, hgb_pred,
            [
                {"cols": f55_qmf, "label_col": "ref_y_primary", "split_filter": None, "w_real": wr, "max_leaf_nodes": 15, "min_samples_leaf": 20, "l2": 5.0, "max_iter": 150, "hnm_hpm": True, "w_hn": 2.0, "w_hp": 2.0}
                for wr in (4.0, 8.0)
            ],
            np_ucb_scale=0.5, save_headline=True, skip_existing=sk
        )

    if "A3" in want:
        results["A3_cost_sensitive_fext"] = wc.run_nested_cv5_experiment(
            "A3_cost_sensitive_fext", df_cand, ctx, budgets, hgb_fit, hgb_pred,
            [
                {"cols": fext, "label_col": "ref_y_primary", "split_filter": None, "w_real": wr, "w_fa": wfa, "max_leaf_nodes": 15, "min_samples_leaf": 20, "l2": 5.0, "max_iter": 150}
                for wr in (4.0, 8.0) for wfa in (2.0, 5.0)
            ],
            save_headline=True, skip_existing=sk
        )
        results["A3_pauc_toppush_gbdt"] = wc.run_nested_cv5_experiment(
            "A3_pauc_toppush_gbdt", df_cand, ctx, budgets, res_gbdt_fit, res_gbdt_pred,
            [
                {"cols": fext, "label_col": "ref_y_primary", "w_real": wr, "w_fa": 2.0, "n_trees": 50, "lr": 0.08, "max_depth": 2, "min_samples_leaf": 25, "l2_leaf": 25.0, "pauc_alpha": pa, "pauc_top_k": 80, "pauc_tau": 0.5}
                for wr in (4.0, 8.0) for pa in (1.0, 3.0)
            ],
            save_headline=True, skip_existing=sk
        )
        results["A3_pauc_toppush_net"] = wc.run_nested_cv5_experiment(
            "A3_pauc_toppush_net", df_cand, ctx, budgets, pauc_net_fit, pauc_net_pred,
            [
                {"cols": fext, "label_col": "ref_y_primary", "w_real": wr, "w_fa": 2.0, "hidden": hd, "wd": 0.1, "lr": 0.02, "epochs": 100, "pauc_alpha": 2.0, "pauc_top_k": 80, "pauc_tau": 0.5}
                for wr in (4.0, 8.0) for hd in (0, 32)
            ],
            save_headline=True, skip_existing=sk
        )
        results["A3_np_ucb_hgb"] = wc.run_nested_cv5_experiment(
            "A3_np_ucb_hgb", df_cand, ctx, budgets, hgb_fit, hgb_pred,
            [
                {"cols": fext, "label_col": "ref_y_primary", "split_filter": None, "w_real": wr, "max_leaf_nodes": 15, "min_samples_leaf": 20, "l2": 5.0, "max_iter": 150}
                for wr in (2.0, 4.0, 8.0)
            ],
            np_ucb_scale=0.5, save_headline=True, skip_existing=sk
        )

    sum_path = os.path.join(wc.OUT_BASE, "ws_a_experiments_summary.json")
    compact = json.load(open(sum_path, encoding="utf-8")).get("methods", {}) if os.path.exists(sum_path) else {}
    for k, rep in results.items():
        s = rep["metrics"]["slices"]
        compact[k] = {
            "elapsed_s": rep["elapsed_s"],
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
            "normalization_score": rep["metrics"].get("normalization_score"),
            "pauc_candidate": {"real": rep["pauc"]["candidate_ranking"]["real"]["pauc"], "overall": rep["pauc"]["candidate_ranking"]["overall"]["pauc"]},
            "pauc_transcript": {"real": rep["pauc"]["transcript_sweep"]["real"]["pauc"], "overall": rep["pauc"]["transcript_sweep"]["overall"]["pauc"]},
            "budget_frontier": rep["budget_frontier"],
            "bootstrap_vs": rep["bootstrap_vs"],
            "hyps_sha256": rep["hyps_sha256"],
            "oof_preds_sha256": rep["oof_preds_sha256"]
        }
    wc.ev.atomic_write_bytes(sum_path, (json.dumps({"elapsed_s": round(time.time() - t0, 2), "methods": compact}, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    print(f"wrote {sum_path} total_elapsed={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
