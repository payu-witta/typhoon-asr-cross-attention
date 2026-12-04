from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SUMMARY_PATH = REPO_ROOT / "research" / "results" / "verified_summary.json"
FIG_DIR = REPO_ROOT / "assets" / "figures"

NAVY = "#1B365D"
TEAL = "#0D9488"
AMBER = "#D97706"
CRIMSON = "#DC2626"
SLATE = "#64748B"
PURPLE = "#6D28D9"
LIGHT_BG = "#F8FAFC"
BORDER = "#CBD5E1"


def set_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#94A3B8",
        "axes.linewidth": 0.9,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#0F172A",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 240,
        "savefig.bbox": "tight"
    })


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="both", linestyle="--", linewidth=0.6, alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)


def draw_box(ax, x, y, w, h, title, body, fc="#F8FAFC", ec="#475569", title_color="#0F172A", lw=1.3):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.02", facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(patch)
    if body:
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=8.0, color="#334155", linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=title_color)


def draw_arrow(ax, x0, y0, x1, y1, color="#475569", lw=1.4, rad=0.0):
    arr = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>,head_length=6,head_width=3.5",
                          connectionstyle=f"arc3,rad={rad}", color=color, linewidth=lw)
    ax.add_patch(arr)


def plot_architecture():
    fig, ax = plt.subplots(figsize=(13.2, 5.4))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    ax.text(0.50, 0.96, "SpanCrossAttentionVerifier over Frozen Typhoon ASR Edge (549K Trainable Params, 3.74 ms/utt CPU)",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color=NAVY)

    frozen_bg = FancyBboxPatch((0.015, 0.13), 0.255, 0.76, boxstyle="round,pad=0.01,rounding_size=0.02",
                               facecolor="#F1F5F9", edgecolor="#94A3B8", linestyle="--", linewidth=1.1)
    ax.add_patch(frozen_bg)
    ax.text(0.1425, 0.865, "Frozen Upstream (33M)", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#475569")

    draw_box(ax, 0.032, 0.63, 0.22, 0.18, "FastConformer Encoder", "16 layers, 80 ms/frame\nPre-CTC enc [T, 256]", fc="white", ec=SLATE)
    draw_box(ax, 0.032, 0.39, 0.22, 0.18, "CTC Spotter + TDT Base", "Candidate spans [t0, t1]\n55-feature V5 logit z_V5", fc="white", ec=SLATE)
    draw_box(ax, 0.032, 0.16, 0.22, 0.18, "Frozen CTC Embeddings", "Normalized W_ctc [2048, 256]\n+ Thai spelling perturbations", fc="white", ec=SLATE)

    ca_bg = FancyBboxPatch((0.295, 0.13), 0.445, 0.76, boxstyle="round,pad=0.01,rounding_size=0.02",
                           facecolor="#F0FDFA", edgecolor=TEAL, linewidth=1.4)
    ax.add_patch(ca_bg)
    ax.text(0.5175, 0.865, "Trainable Acoustic-Keyword Cross-Attention (549K Params)", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#0F766E")

    draw_box(ax, 0.315, 0.59, 0.185, 0.21, "Acoustic Span Branch", "Window [t0-4, t1+4]\nRole emb (L / in / R)\nConv1D(k=3) + 1L TF", fc="white", ec=TEAL, title_color="#0F766E")
    draw_box(ax, 0.315, 0.17, 0.185, 0.21, "Keyword Token Branch", "BPE + Latin->Thai alias\nLinear proj + pos emb\n1L Transformer (d=128)", fc="white", ec=TEAL, title_color="#0F766E")

    draw_box(ax, 0.535, 0.54, 0.185, 0.26, "Bidirectional\nCross-Attention", "4-head K->A + A->K\nAttention pooling\n-> pk, pa (256-dim)", fc="#CCFBF1", ec=TEAL, title_color="#115E59", lw=1.5)
    draw_box(ax, 0.535, 0.17, 0.185, 0.26, "Alignment Geometry\n(5 Scalars)", "tok_max mean / min\nin-span frame mean\nmonotonic slope, len ratio", fc="white", ec=TEAL, title_color="#0F766E")

    fuse_bg = FancyBboxPatch((0.765, 0.13), 0.220, 0.76, boxstyle="round,pad=0.01,rounding_size=0.02",
                             facecolor="#EFF6FF", edgecolor=NAVY, linewidth=1.4)
    ax.add_patch(fuse_bg)
    ax.text(0.875, 0.865, "Calibrated Fusion", ha="center", va="center", fontsize=9.2, fontweight="bold", color=NAVY)

    draw_box(ax, 0.785, 0.60, 0.180, 0.20, "MLP Scorer Head", "261 -> 64 -> 1\n3-seed ensemble z_CA\n(10.42 ms/utt CPU)", fc="white", ec=NAVY, title_color=NAVY)
    draw_box(ax, 0.785, 0.37, 0.180, 0.18, "List-Invariant Fusion", "Additive LLR: z_V5 + z_CA\n+ 28 QMF features\n(0 cohort list-size feats)", fc="#DBEAFE", ec=NAVY, title_color=NAVY, lw=1.4)
    draw_box(ax, 0.785, 0.16, 0.180, 0.16, "NP-UCB Threshold", "Shrink FA budget 0.5*sqrt(B)\n-> resolve & transplant", fc="white", ec=NAVY, title_color=NAVY)

    draw_arrow(ax, 0.142, 0.63, 0.142, 0.575, color=SLATE)
    draw_arrow(ax, 0.252, 0.72, 0.315, 0.72, color=TEAL, lw=1.6)
    draw_arrow(ax, 0.252, 0.25, 0.315, 0.25, color=TEAL, lw=1.6)
    draw_arrow(ax, 0.500, 0.70, 0.535, 0.69, color=TEAL, lw=1.5)
    draw_arrow(ax, 0.500, 0.29, 0.535, 0.62, color=TEAL, lw=1.5)
    draw_arrow(ax, 0.500, 0.64, 0.535, 0.34, color=TEAL, lw=1.2)
    draw_arrow(ax, 0.500, 0.25, 0.535, 0.26, color=TEAL, lw=1.2)
    draw_arrow(ax, 0.720, 0.67, 0.785, 0.70, color=NAVY, lw=1.6)
    draw_arrow(ax, 0.720, 0.30, 0.785, 0.64, color=NAVY, lw=1.3)
    draw_arrow(ax, 0.875, 0.60, 0.875, 0.555, color=NAVY, lw=1.6)
    draw_arrow(ax, 0.875, 0.37, 0.875, 0.325, color=NAVY, lw=1.6)

    ax.plot([0.252, 0.282, 0.282, 0.752, 0.752], [0.48, 0.48, 0.045, 0.045, 0.46], color=AMBER, linewidth=1.6, zorder=4)
    draw_arrow(ax, 0.752, 0.46, 0.785, 0.46, color=AMBER, lw=1.6)
    ax.text(0.517, 0.045, "Bypass path: frozen V5 logit z_V5 + 28 list-invariant acoustic quality features",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color="#B45309",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFBEB", edgecolor="#F59E0B", linewidth=0.9), zorder=5)

    out = FIG_DIR / "architecture.png"
    fig.savefig(out)
    plt.close(fig)
    print("Saved", out)


def plot_bottleneck_and_rivals(data: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6), gridspec_kw={"width_ratios": [1.05, 1.0]})

    sa = data["bottleneck_analysis"]["stage_attribution_eval"]
    labels = ["Total Gap\n(Synth - Real)", "Stage 2 Verifier\nRejection", "Stage 1 Initial\nSpotting", "Other Stages\n(Overlap / Splice)"]
    vals = [sa["gap_pp"], sa["verifier_contribution_pp"], sa["spotting_contribution_pp"], sa["other_stages_pp"]]
    colors = [NAVY, CRIMSON, AMBER, SLATE]
    y_pos = np.arange(len(labels))
    bars = ax1.barh(y_pos, vals, color=colors, height=0.56, edgecolor="none", alpha=0.92)
    ax1.axvline(0, color="#334155", linewidth=0.9)

    ax1.errorbar(sa["gap_pp"], 0, xerr=[[sa["gap_pp"] - sa["gap_ci95"][0]], [sa["gap_ci95"][1] - sa["gap_pp"]]],
                 fmt="none", ecolor="#0F172A", elinewidth=1.4, capsize=4)
    ax1.errorbar(sa["verifier_contribution_pp"], 1, xerr=[[sa["verifier_contribution_pp"] - sa["verifier_ci95"][0]], [sa["verifier_ci95"][1] - sa["verifier_contribution_pp"]]],
                 fmt="none", ecolor="#0F172A", elinewidth=1.4, capsize=4)

    annots = [
        f"+{sa['gap_pp']:.2f} pp (92.6% vs 76.7%)",
        f"+{sa['verifier_contribution_pp']:.2f} pp (73.9% of gap)",
        f"+{sa['spotting_contribution_pp']:.2f} pp (28.9% of gap)",
        f"{sa['other_stages_pp']:.2f} pp"
    ]
    for i, (v, txt) in enumerate(zip(vals, annots)):
        x_txt = max(v, 0) + (6.8 if i == 0 else 6.1 if i == 1 else 0.6)
        if i == 0:
            x_txt = sa["gap_ci95"][1] + 0.5
        elif i == 1:
            x_txt = sa["verifier_ci95"][1] + 0.5
        ax1.text(x_txt, i, txt, va="center", ha="left", fontsize=8.7, fontweight="bold" if i == 1 else "normal",
                 color=CRIMSON if i == 1 else "#1E293B")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9.2)
    ax1.invert_yaxis()
    ax1.set_xlim(-3.0, 35.5)
    ax1.set_xlabel("Contribution to Synthetic-Minus-Real Recall Gap (pp)")
    ax1.set_title("(a) Stage Attribution of Recall Gap (n = 933 Utts)")
    style_ax(ax1)

    cr = data["bottleneck_analysis"]["causal_rival_suppression_2x2"]
    f22 = cr["factorial_2x2_recall_pct"]
    conds = ["Unrelated\nMatched", "Non-Overlap\nStrong Rival", "Overlap\nWeak Rival", "Overlap\nStrong Rival"]
    rec_vals = [f22["unrelated_matched"], f22["nonoverlap_high"], f22["overlap_weak"], f22["overlap_high"]]
    c_bars = [TEAL, "#3B82F6", "#60A5FA", CRIMSON]
    x_pos = np.arange(len(conds))
    ax2.bar(x_pos, rec_vals, width=0.56, color=c_bars, alpha=0.92)
    for i, v in enumerate(rec_vals):
        ax2.text(i, v + 0.8, f"{v:.2f}%", ha="center", va="bottom", fontsize=9.2,
                 fontweight="bold" if i == 3 else "normal", color=CRIMSON if i == 3 else "#1E293B")

    ax2.annotate("-13.57 pp (2x2)\n-14.58 pp primary\n(112 vs 0 flips)",
                 xy=(3, 86.2), xytext=(3.0, 95.8),
                 ha="center", va="center", fontsize=8.4, fontweight="bold", color=CRIMSON,
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor=CRIMSON, linewidth=0.9),
                 arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.2))

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(conds, fontsize=9.0)
    ax2.set_ylim(70, 103.5)
    ax2.set_ylabel("Target Entity Recall (%)")
    ax2.set_title("(b) Controlled L=51 Causal Rival Suppression (n = 678)")
    style_ax(ax2)

    fig.tight_layout(w_pad=2.5)
    out = FIG_DIR / "bottleneck_and_rivals.png"
    fig.savefig(out)
    plt.close(fig)
    print("Saved", out)


def plot_cv5_results(data: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9), gridspec_kw={"width_ratios": [1.18, 1.0]})
    sys_by_key = {s["key"]: s for s in data["grouped_cv5"]["systems"]}

    plot_specs = [
        ("v5_clean", "Typhoon V5 (Clean)", SLATE, "--", "s"),
        ("platt_1d", "Score Calibration (Platt-1D)", "#3B82F6", "-.", "^"),
        ("A2_inlist_hnm_hgb_f55_qmf", "Retrained GBDT + Acoustic QMF", AMBER, ":", "D"),
        ("v5_plus_c2_ens3", "V5 + Cross-Attention (3-Seed)", PURPLE, "-", "o"),
        ("B3_inv_plus_c2_np_ens3", "Calibrated Cross-Attn + NP (3-Seed)", TEAL, "-", "*")
    ]

    for key, label, color, ls, marker in plot_specs:
        s = sys_by_key[key]
        fr = s["matched_fa_frontier"]
        pts = sorted([(v["fa"], v["recall_pct"]) for v in fr.values()], key=lambda x: x[0])
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        lw = 2.6 if key == "B3_inv_plus_c2_np_ens3" else 1.7
        ax1.plot(xs, ys, linestyle=ls, color=color, linewidth=lw, alpha=0.88, label=label)
        ms = 12 if marker == "*" else 7.5
        ax1.plot(s["real_fa"], s["real_recall_pct"], marker=marker, markersize=ms, color=color,
                 markeredgecolor="white", markeredgewidth=0.9, zorder=5)

    s_best = sys_by_key["B3_inv_plus_c2_np_ens3"]
    s_platt = sys_by_key["platt_1d"]
    ax1.annotate("", xy=(17, s_best["real_recall_pct"] - 0.25), xytext=(17, s_platt["real_recall_pct"] + 0.25),
                 arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1.5))
    ax1.text(16.4, 83.7,
             "+6.38 pp (p < 0.0001)\nat matched FA = 17", ha="right", va="center", fontsize=8.3, fontweight="bold", color=NAVY,
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#EFF6FF", edgecolor=NAVY, linewidth=0.8))

    ax1.set_xlim(7.2, 26.2)
    ax1.set_ylim(73.5, 89.5)
    ax1.set_xlabel("Real-Speech False Alarms (count out of 34,095 distractor slots)")
    ax1.set_ylabel("Real-Speech Entity Recall (%, n = 439)")
    ax1.set_title("(a) Grouped 5-Fold CV Recall vs FA Frontier (Exploratory)")
    ax1.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.94, edgecolor=BORDER)
    style_ax(ax1)

    bar_keys = [
        ("v5_clean", "V5\nClean", SLATE),
        ("platt_1d", "Platt-1D", "#3B82F6"),
        ("A2_inlist_hnm_hgb_f55_qmf", "GBDT+\nQMF", AMBER),
        ("v5_plus_c2_ens3", "V5+CA\n(3-Seed)", PURPLE),
        ("B3_inv_plus_c2_np_ens3", "Calib CA\n+NP (3-Seed)", TEAL)
    ]
    x = np.arange(len(bar_keys))
    w = 0.26
    thai_r = [sys_by_key[k]["thai_recall_pct"] for k, _, _ in bar_keys]
    unseen_r = [sys_by_key[k]["unseen_recall_pct"] for k, _, _ in bar_keys]
    deep_pct = [100.0 * sys_by_key[k]["deep_misses_recovered"] / 47.0 for k, _, _ in bar_keys]
    deep_cnt = [sys_by_key[k]["deep_misses_recovered"] for k, _, _ in bar_keys]

    ax2.bar(x - w, thai_r, width=w, color=NAVY, label="Real Thai Recall (%)")
    ax2.bar(x, unseen_r, width=w, color=TEAL, label="Unseen Real Recall (%)")
    ax2.bar(x + w, deep_pct, width=w, color=CRIMSON, alpha=0.88, label="Deep Misses Recovered (%/47)")

    for i in range(len(bar_keys)):
        ax2.text(x[i] - w, thai_r[i] + 1.0, f"{thai_r[i]:.1f}", ha="center", va="bottom", fontsize=7.6, color=NAVY, fontweight="bold" if i == 4 else "normal")
        ax2.text(x[i], unseen_r[i] + 1.0, f"{unseen_r[i]:.1f}", ha="center", va="bottom", fontsize=7.6, color="#0F766E", fontweight="bold" if i == 4 else "normal")
        ax2.text(x[i] + w, deep_pct[i] + 1.0, f"{deep_cnt[i]}/47", ha="center", va="bottom", fontsize=7.6, color=CRIMSON, fontweight="bold" if i >= 3 else "normal")

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl, _ in bar_keys], fontsize=8.6)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Recall / Recovery Rate (%)")
    ax2.set_title("(b) Subgroup Gains and Deep-Miss Recovery (p_V5 < 0.10)")
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.94, edgecolor=BORDER)
    style_ax(ax2)

    fig.tight_layout(w_pad=2.2)
    out = FIG_DIR / "cv5_recall_fa_frontier.png"
    fig.savefig(out)
    plt.close(fig)
    print("Saved", out)


def plot_cross_corpus_dissociation(data: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9), gridspec_kw={"width_ratios": [1.05, 1.05]})
    src_by_key = {s["key"]: s for s in data["bidirectional_source_heldout"]["systems"]}

    keys_a = [
        ("v5_clean_src", "Typhoon V5 (Clean)", SLATE, "s", (0.35, -0.55)),
        ("platt_1d_src", "Platt-1D", "#3B82F6", "^", (-0.15, 0.55)),
        ("A2_np_ucb_hgb_f55_qmf_src", "Retrained GBDT + QMF", AMBER, "D", (0.30, -0.50)),
        ("gbdt55_plus_c2_np_src_ens3", "GBDT-55 + CA + NP", CRIMSON, "X", (0.35, 0.40)),
        ("B3_inv_plus_c2_np_src_ens3", "Calib CA + NP (3-Seed)", TEAL, "*", (-0.25, 0.55)),
        ("v5_plus_c2_src_ens3", "V5 + Cross-Attn (3-Seed)", PURPLE, "o", (-0.55, 0.55))
    ]

    for key, label, color, marker, (dx, dy) in keys_a:
        s = src_by_key[key]
        ms = 13 if marker == "*" else 9
        ax1.scatter(s["pooled_fa"], s["pooled_recall_pct"], s=ms * 11, color=color, marker=marker,
                    edgecolors="white", linewidths=0.9, zorder=5, label=label)
        ha = "right" if dx < 0 else "left"
        ax1.text(s["pooled_fa"] + dx, s["pooled_recall_pct"] + dy, f"{label}\n({s['pooled_recall_pct']:.2f}%, FA={s['pooled_fa']})",
                 fontsize=7.9, ha=ha, va="center", color=color if key in ("v5_plus_c2_src_ens3", "B3_inv_plus_c2_np_src_ens3") else "#1E293B",
                 fontweight="bold" if key == "v5_plus_c2_src_ens3" else "normal")

    ax1.axhline(src_by_key["v5_clean_src"]["pooled_recall_pct"], color=SLATE, linestyle=":", linewidth=1.0, alpha=0.6)
    ax1.set_xlim(13.5, 25.0)
    ax1.set_ylim(77.3, 85.2)
    ax1.set_xlabel("Pooled Real False Alarms (count / 34,095 slots)")
    ax1.set_ylabel("Pooled Zero-Same-Corpus Real Recall (%)")
    ax1.set_title("(a) Bidirectional Transfer: Pooled Operating Point")
    style_ax(ax1)

    keys_b = [
        ("v5_clean_src", "V5\nClean", SLATE),
        ("platt_1d_src", "Platt-1D", "#3B82F6"),
        ("A2_np_ucb_hgb_f55_qmf_src", "GBDT+\nQMF", AMBER),
        ("v5_plus_c2_src_ens3", "V5+CA\n(3-Seed)", PURPLE),
        ("B3_inv_plus_c2_np_src_ens3", "Calib CA\n+NP", TEAL),
        ("gbdt55_plus_c2_np_src_ens3", "GBDT-55\n+CA+NP", CRIMSON)
    ]
    x = np.arange(len(keys_b))
    w = 0.34
    d1_pauc = [100.0 * src_by_key[k]["dir1_tr_pauc_001"] for k, _, _ in keys_b]
    d1_rec = [src_by_key[k]["dir1_recall_pct"] for k, _, _ in keys_b]

    ax2.bar(x - w / 2, d1_pauc, width=w, color=NAVY, alpha=0.92, label="Dir1 Ranking: tr_pAUC@0.001 (x100)")
    ax2.bar(x + w / 2, d1_rec, width=w, color=TEAL, alpha=0.85, label="Dir1 Operating Recall (%)")

    ax2.bar(x[5] - w / 2, d1_pauc[5], width=w, color=CRIMSON, alpha=0.95)
    ax2.bar(x[5] + w / 2, d1_rec[5], width=w, color="#F87171", alpha=0.95)

    for i in range(len(keys_b)):
        ax2.text(x[i] - w / 2, d1_pauc[i] + 0.45, f"{d1_pauc[i]:.1f}", ha="center", va="bottom", fontsize=7.6,
                 color=CRIMSON if i == 5 else NAVY, fontweight="bold" if i in (4, 5) else "normal")
        ax2.text(x[i] + w / 2, d1_rec[i] + 0.45, f"{d1_rec[i]:.1f}", ha="center", va="bottom", fontsize=7.6,
                 color=CRIMSON if i == 5 else "#0F766E")

    ax2.annotate("Ranking preserved (81.8)\nOnly threshold offset (FA=1)",
                 xy=(4 - w / 2, 82.6), xytext=(3.05, 86.2),
                 ha="center", va="center", fontsize=7.8, fontweight="bold", color="#0F766E",
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#F0FDFA", edgecolor=TEAL, linewidth=0.8),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.1))
    ax2.annotate("True GBDT\nranking overfit",
                 xy=(5 - w / 2, 78.3), xytext=(4.85, 83.2),
                 ha="center", va="center", fontsize=7.8, fontweight="bold", color=CRIMSON,
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor=CRIMSON, linewidth=0.8),
                 arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.1))

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl, _ in keys_b], fontsize=8.4)
    ax2.set_ylim(70, 89.2)
    ax2.set_ylabel("Score / Recall (%) on Held-Out real_a (n = 256)")
    ax2.set_title("(b) Hard Transfer (real_c -> real_a): Ranking vs Threshold")
    ax2.legend(loc="lower left", fontsize=7.9, frameon=True, facecolor="white", framealpha=0.94, edgecolor=BORDER)
    style_ax(ax2)

    fig.tight_layout(w_pad=2.2)
    out = FIG_DIR / "cross_corpus_dissociation.png"
    fig.savefig(out)
    plt.close(fig)
    print("Saved", out)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    set_style()
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    plot_architecture()
    plot_bottleneck_and_rivals(data)
    plot_cv5_results(data)
    plot_cross_corpus_dissociation(data)


if __name__ == "__main__":
    main()
