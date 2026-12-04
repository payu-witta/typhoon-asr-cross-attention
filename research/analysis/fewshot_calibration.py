from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import math
import os
import random
import sys
import time
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BOOST_DIR = os.path.join(REPO_ROOT, "boosting")
if BOOST_DIR not in sys.path:
    sys.path.insert(0, BOOST_DIR)

DOMAINS_NAMED = ["Retail", "Finance", "Medical", "Legal"]
DOMAINS_ALL = ["Retail", "Finance", "Medical", "Legal", "None"]
Z0_THAI = math.log(0.6 / 0.4)
Z0_LATIN = math.log(0.3 / 0.7)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: str, expected_sha256: str) -> tuple[list[str], str]:
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(f"manifest sha256 mismatch: expected {expected_sha256}, got {actual}")
    with open(path, encoding="utf-8") as f:
        ids = [line.strip() for line in f if line.strip()]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate utt_id in manifest {path}")
    return ids, actual


def atomic_write_text(path: str, text: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def default_scorer_dir() -> str:
    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    pat = os.path.join(hf_home, "hub", "datasets--wayu-ai--thai-contextasr-bench", "snapshots")
    snaps = sorted(os.listdir(pat))
    return os.path.join(pat, snaps[-1], "scorer")


def load_scorer_modules(scorer_dir: str | None = None):
    sd = scorer_dir or default_scorer_dir()
    if sd not in sys.path:
        sys.path.insert(0, sd)
    import metrics as sc_metrics
    import norm as sc_norm
    import score as sc_score
    import tok as sc_tok
    return sc_norm, sc_tok, sc_metrics, sc_score


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def extract_6d_feature(c: dict) -> list[float]:
    ov = 1.0 if c["ov_count"] > 0 else 0.0
    margin = float(np.clip(c["score"] - c["s_ov"], -5.0, 5.0)) if c["ov_count"] > 0 else 0.0
    return [1.0, float(c["raw_logit"]), 1.0 if c["is_latin"] else 0.0, math.log1p(c["K"]), ov, ov * margin]


def fit_l2_logreg(X_raw: np.ndarray, y: np.ndarray, c_l2: float = 1.0, max_iter: int = 50, tol: float = 1e-10) -> dict:
    mu = X_raw[:, 1:].mean(axis=0)
    sd = X_raw[:, 1:].std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    X = np.empty_like(X_raw, dtype=float)
    X[:, 0] = 1.0
    X[:, 1:] = (X_raw[:, 1:] - mu) / sd

    w = np.zeros(X.shape[1], dtype=float)
    reg = np.diag([0.0] + [1.0 / c_l2] * (X.shape[1] - 1))
    grad_norm = float("inf")
    for _ in range(max_iter):
        z = X @ w
        p = sigmoid(z)
        g = X.T @ (p - y) + reg @ w
        grad_norm = float(np.linalg.norm(g))
        if grad_norm < tol:
            break
        wt = np.clip(p * (1.0 - p), 1e-12, 0.25)
        H = (X * wt[:, None]).T @ X + reg
        step = np.linalg.solve(H, g)
        w -= step
    return {
        "w": [float(v) for v in w],
        "mu": [float(v) for v in mu],
        "sd": [float(v) for v in sd],
        "grad_norm": grad_norm,
        "c_l2": c_l2
    }


def score_l2_logreg(X_raw: np.ndarray, model: dict) -> np.ndarray:
    if len(X_raw) == 0:
        return np.zeros(0, dtype=float)
    mu = np.array(model["mu"], dtype=float)
    sd = np.array(model["sd"], dtype=float)
    w = np.array(model["w"], dtype=float)
    X = np.empty_like(X_raw, dtype=float)
    X[:, 0] = 1.0
    X[:, 1:] = (X_raw[:, 1:] - mu) / sd
    return X @ w


def make_5shot_draws(ids: list[str], utts: dict[str, dict], n_draws: int = 50, k_shot: int = 5, seed: int = 2026) -> dict:
    rng = random.Random(seed)
    draws = {}
    for dom in DOMAINS_ALL:
        pool = [uid for uid in ids if (utts[uid].get("domain") or "None") == dom]
        draws[dom] = [rng.sample(pool, k_shot) for _ in range(n_draws)]
    return draws


def eval_boundary_on_utts(uid_list: list[str], trace_by_utt: dict, z_by_utt: dict, z_thresh_fn, tok, variants, transplant_cache: dict, eval_cache: dict, scorer_ctx: dict, utt_res_cache: dict | None = None, cache_tag=None) -> tuple[int, int, int, int]:
    from asr.fusion import transplant
    from asr.verify import resolve
    hits_sum, gold_sum, fa_sum, dist_sum = 0, 0, 0, 0
    for uid in uid_list:
        if utt_res_cache is not None and cache_tag is not None:
            ckey = (uid, cache_tag)
            if ckey in utt_res_cache:
                h, g, f, d = utt_res_cache[ckey]
                hits_sum += h; gold_sum += g; fa_sum += f; dist_sum += d
                continue
        tr = trace_by_utt[uid]
        le = tr["loose_eval"]
        if not le:
            hyp_text = tr["base"]
        else:
            zv = z_by_utt[uid]
            cands = []
            for i, c in enumerate(le):
                thr = z_thresh_fn(c)
                p_eff = float(sigmoid(np.array([zv[i] - thr]))[0])
                cands.append({"keyword": c["keyword"], "p": p_eff, "t0": int(c["t0"]), "t1": int(c["t1"])})
            acc = resolve(cands, 0.5, 0.5)
            boosted = tuple((a["keyword"], a["t0"], a["t1"]) for a in acc)
            tkey = (uid, boosted)
            if tkey not in transplant_cache:
                if not acc:
                    transplant_cache[tkey] = tr["base"]
                else:
                    emit = [(int(fr), str(pc)) for fr, pc in tr["emit"]]
                    b_list = [{"keyword": a["keyword"], "score": round(a["p"], 3), "t0": a["t0"], "t1": a["t1"]} for a in acc]
                    transplant_cache[tkey] = transplant(tok, emit, b_list, tr["base"], snap=2, variants=variants)
            hyp_text = transplant_cache[tkey]
        ekey = (uid, hyp_text)
        if ekey not in eval_cache:
            ctx = scorer_ctx[uid]
            hyp_str = ctx["despace"](ctx["token_str"](ctx["tokenize"](ctx["normalize"](hyp_text))))
            h = sum(1 for forms in ctx["gold_forms_list"] if any(f in hyp_str for f in forms))
            f = sum(1 for forms in ctx["dist_forms_list"] if any(f in hyp_str for f in forms) and not any(f in ctx["ref_str"] for f in forms))
            eval_cache[ekey] = (h, len(ctx["gold_forms_list"]), f, len(ctx["dist_forms_list"]))
        h, g, f, d = eval_cache[ekey]
        if utt_res_cache is not None and cache_tag is not None:
            utt_res_cache[(uid, cache_tag)] = (h, g, f, d)
        hits_sum += h
        gold_sum += g
        fa_sum += f
        dist_sum += d
    return hits_sum, gold_sum, fa_sum, dist_sum


def select_5shot_delta(shot_uids: list[str], trace_by_utt: dict, z_by_utt: dict, base_thresh_fn, cand_labels_by_utt: dict, eval_fn, delta_grid: list[float]) -> tuple[float, str]:
    n_gold_loose = 0
    n_missed_gold_loose_d0 = 0
    for uid in shot_uids:
        le = trace_by_utt[uid]["loose_eval"]
        zv = z_by_utt[uid]
        labs = cand_labels_by_utt[uid]
        for i, c in enumerate(le):
            if labs[i] == 1:
                n_gold_loose += 1
                if zv[i] < base_thresh_fn(c):
                    n_missed_gold_loose_d0 += 1

    _, _, fa_d0, _ = eval_fn(shot_uids, 0.0)
    if n_gold_loose == 0:
        return 0.0, "no_gold_loose"
    if n_missed_gold_loose_d0 == 0 and fa_d0 == 0:
        return 0.0, "all_gold_loose_hit_and_zero_fa"

    rows = []
    for d in delta_grid:
        hits, _, fa, _ = eval_fn(shot_uids, d)
        rows.append((d, hits, fa))
    feas = [r for r in rows if r[2] <= 0]
    if feas:
        best = max(feas, key=lambda r: (r[1], -r[2], -abs(r[0])))
        return best[0], "tuned_zero_fa"
    best = max(rows, key=lambda r: (-r[2], r[1], -abs(r[0])))
    return best[0], "tuned_min_fa"


def summarize_draws(draw_vals: list[dict], metric_key: str = "recall") -> dict:
    vals = np.array([d[metric_key] for d in draw_vals if d[metric_key] is not None], dtype=float)
    fas = np.array([d["fa_rate"] for d in draw_vals], dtype=float)
    return {
        "n_draws": len(draw_vals),
        "recall_mean": round(float(vals.mean()), 6),
        "recall_sd": round(float(vals.std(ddof=1)), 6),
        "recall_median": round(float(np.median(vals)), 6),
        "recall_p05": round(float(np.quantile(vals, 0.05)), 6),
        "recall_p95": round(float(np.quantile(vals, 0.95)), 6),
        "fa_rate_mean": round(float(fas.mean()), 8),
        "fa_rate_sd": round(float(fas.std(ddof=1)), 8),
        "fa_rate_median": round(float(np.median(fas)), 8),
        "fa_rate_p05": round(float(np.quantile(fas, 0.05)), 8),
        "fa_rate_p95": round(float(np.quantile(fas, 0.95)), 8)
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-manifest", required=True)
    ap.add_argument("--expected-manifest-sha256", required=True)
    ap.add_argument("--rich-trace", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--verifier", choices=["local", "hub"], default="local")
    ap.add_argument("--apply-frozen", default=None)
    ap.add_argument("--n-draws", type=int, default=50)
    ap.add_argument("--k-shot", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    t_start = time.perf_counter()
    ids, manifest_sha = load_manifest(a.ids_manifest, a.expected_manifest_sha256)
    wanted = set(ids)

    from huggingface_hub import hf_hub_download, snapshot_download
    bench_dir = snapshot_download("wayu-ai/thai-contextasr-bench", repo_type="dataset")
    model_repo = os.environ.get("TYPHOON_ASR_MODEL", "typhoon-ai/typhoon-asr-edge")
    translit_file = hf_hub_download(model_repo, "keyword_boosting/translit_nn.pt")

    sc_norm, sc_tok, sc_metrics, sc_score = load_scorer_modules(os.path.join(bench_dir, "scorer"))

    utts = {}
    with open(os.path.join(bench_dir, "data", "utterances.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["utt_id"] in wanted:
                utts[r["utt_id"]] = r

    lists_b50 = {}
    with gzip.open(os.path.join(bench_dir, "data", "bias_lists.jsonl.gz"), "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["utt_id"] in wanted and r["condition"] == "bias@50":
                lists_b50[r["utt_id"]] = r

    trace_by_utt = {}
    with open(a.rich_trace, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["utt_id"] in wanted:
                trace_by_utt[r["utt_id"]] = r
    assert len(trace_by_utt) == len(ids)

    scorer_ctx = {}
    cand_labels_by_utt = {}
    cand_feats_by_utt = {}
    z_v5_by_utt = {}
    for uid in ids:
        ann = utts[uid]
        lr = lists_b50[uid]
        gl = lr.get("gold_listed", {})
        gold = [sc_metrics.Entity(forms=sc_score.entity_forms(e), listed_form=gl.get(e["span_text"])) for e in ann["entities"]]
        gold_vals = set(gl.values())
        bias = list(gold) + [sc_metrics.Entity(forms=[s]) for s in set(lr["entries"]) if s not in gold_vals]
        ref_str = sc_norm.despace(sc_tok.token_str(sc_tok.tokenize(sc_norm.normalize(ann["text"]))))
        gold_forms_list = [e.norm_forms() for e in gold]
        gold_form_strs = [f for forms in gold_forms_list for f in forms]
        dist_forms_list = []
        for e in bias[len(gold):]:
            forms = [f for f in e.norm_forms() if not any(f in g or g in f for g in gold_form_strs)]
            if forms:
                dist_forms_list.append(forms)
        scorer_ctx[uid] = {
            "normalize": sc_norm.normalize,
            "despace": sc_norm.despace,
            "tokenize": sc_tok.tokenize,
            "token_str": sc_tok.token_str,
            "ref_str": ref_str,
            "gold_forms_list": gold_forms_list,
            "dist_forms_list": dist_forms_list
        }

        labs = []
        feats = []
        zv = []
        for c in trace_by_utt[uid]["loose_eval"]:
            kw = c["keyword"]
            if kw in gold_vals:
                labs.append(1)
            else:
                forms = [f for f in sc_metrics.Entity(forms=[kw]).norm_forms() if not any(f in g or g in f for g in gold_form_strs)]
                if forms and not any(f in ref_str for f in forms):
                    labs.append(0)
                else:
                    labs.append(-1)
            feats.append(extract_6d_feature(c))
            zv.append(float(c["raw_logit"]))
        cand_labels_by_utt[uid] = labs
        cand_feats_by_utt[uid] = np.array(feats, dtype=float) if feats else np.zeros((0, 6), dtype=float)
        z_v5_by_utt[uid] = np.array(zv, dtype=float)

    os.environ["TRANSLIT_NN"] = translit_file
    from asr.kws import Tokenizer
    from asr.pipeline import make_alias_fn
    from asr.xsim import Variants

    tok = Tokenizer(model_file=os.path.join(a.cache_dir, "tokenizer.model"))
    variants = Variants(make_alias_fn("nn+rule"))
    transplant_cache = {}
    eval_cache = {}
    delta_grid = [round(-2.0 + 0.1 * i, 1) for i in range(41)]
    os.makedirs(a.out_dir, exist_ok=True)

    dom_uids = {dom: [uid for uid in ids if (utts[uid].get("domain") or "None") == dom] for dom in DOMAINS_ALL}

    if a.apply_frozen:
        frozen = json.load(open(a.apply_frozen, encoding="utf-8"))
        pooled_models = frozen["pooled_models"]
        draw_params = frozen["draw_params"]
    else:
        draws = make_5shot_draws(ids, utts, n_draws=a.n_draws, k_shot=a.k_shot, seed=a.seed)
        draws_path = os.path.join(a.out_dir, "rq2_5shot_draws.json")
        atomic_write_text(draws_path, json.dumps({"seed": a.seed, "n_draws": a.n_draws, "k_shot": a.k_shot, "manifest_sha256": manifest_sha, "draws": draws}, indent=2))

        pooled_models = {}
        tau_grid = [round(4.0 - 0.05 * i, 2) for i in range(161)]
        for dom in DOMAINS_ALL:
            other_uids = [uid for uid in ids if (utts[uid].get("domain") or "None") != dom]
            X_rows, y_rows = [], []
            for uid in other_uids:
                for feat, lab in zip(cand_feats_by_utt[uid], cand_labels_by_utt[uid]):
                    if lab in (0, 1):
                        X_rows.append(feat)
                        y_rows.append(float(lab))
            model = fit_l2_logreg(np.array(X_rows, dtype=float), np.array(y_rows, dtype=float), c_l2=1.0)
            assert model["grad_norm"] < 1e-8, (dom, model["grad_norm"])
            z_pool_other = {uid: score_l2_logreg(cand_feats_by_utt[uid], model) for uid in other_uids}
            _, _, v5_other_fa, _ = eval_boundary_on_utts(other_uids, trace_by_utt, z_v5_by_utt, lambda c: Z0_LATIN if c["is_latin"] else Z0_THAI, tok, variants, transplant_cache, eval_cache, scorer_ctx)
            best_tau = None
            for tau in tau_grid:
                h, _, fa, _ = eval_boundary_on_utts(other_uids, trace_by_utt, z_pool_other, lambda c, t=tau: t, tok, variants, transplant_cache, eval_cache, scorer_ctx)
                if fa <= v5_other_fa:
                    cand = (h, -fa, -abs(tau), tau)
                    if best_tau is None or cand > best_tau:
                        best_tau = cand
                elif fa > max(100, v5_other_fa * 5):
                    break
            model["tau_pool"] = best_tau[3]
            model["other_fa_budget"] = v5_other_fa
            model["other_hits_at_tau"] = best_tau[0]
            model["other_fa_at_tau"] = -best_tau[1]
            pooled_models[dom] = model
            print(f"pooled_fit -({dom:7s}): grad={model['grad_norm']:.2e} tau_pool={model['tau_pool']:.2f} other_hits={best_tau[0]} other_fa={-best_tau[1]}/{v5_other_fa}", flush=True)

        draw_params = {dom: [] for dom in DOMAINS_ALL}
        for dom in DOMAINS_ALL:
            model = pooled_models[dom]
            tau_pool = model["tau_pool"]
            z_pool_dom = {uid: score_l2_logreg(cand_feats_by_utt[uid], model) for uid in dom_uids[dom]}
            for r_idx, shot_uids in enumerate(draws[dom]):
                d_indep, r_indep = select_5shot_delta(
                    shot_uids, trace_by_utt, z_v5_by_utt, lambda c: Z0_LATIN if c["is_latin"] else Z0_THAI,
                    cand_labels_by_utt, lambda u_sub, d: eval_boundary_on_utts(u_sub, trace_by_utt, z_v5_by_utt, lambda c, dd=d: (Z0_LATIN if c["is_latin"] else Z0_THAI) + dd, tok, variants, transplant_cache, eval_cache, scorer_ctx),
                    delta_grid
                )
                d_pool, r_pool = select_5shot_delta(
                    shot_uids, trace_by_utt, z_pool_dom, lambda c, tp=tau_pool: tp,
                    cand_labels_by_utt, lambda u_sub, d: eval_boundary_on_utts(u_sub, trace_by_utt, z_pool_dom, lambda c, dd=d, tp=tau_pool: tp + dd, tok, variants, transplant_cache, eval_cache, scorer_ctx),
                    delta_grid
                )
                draw_params[dom].append({
                    "draw": r_idx,
                    "shot_uids": shot_uids,
                    "indep_delta": d_indep,
                    "indep_reason": r_indep,
                    "pooled_delta": d_pool,
                    "pooled_reason": r_pool
                })

        frozen_out = {
            "manifest_sha256_dev": manifest_sha,
            "seed": a.seed,
            "n_draws": a.n_draws,
            "k_shot": a.k_shot,
            "pooled_models": pooled_models,
            "draw_params": draw_params
        }
        atomic_write_text(os.path.join(a.out_dir, "frozen_rq2_models.json"), json.dumps(frozen_out, indent=2))

    draw_metrics_rows = []
    by_dom_method = {dom: {"v5": [], "indep_5shot": [], "pooled_5shot": []} for dom in DOMAINS_ALL}
    agg_named = {m: [] for m in ("v5", "indep_5shot", "pooled_5shot")}
    agg_full = {m: [] for m in ("v5", "indep_5shot", "pooled_5shot")}

    z_pool_by_dom = {
        dom: {uid: score_l2_logreg(cand_feats_by_utt[uid], pooled_models[dom]) for uid in dom_uids[dom]}
        for dom in DOMAINS_ALL
    }
    utt_res_cache = {}

    for r_idx in range(a.n_draws):
        acc_named = {m: [0, 0, 0, 0] for m in ("v5", "indep_5shot", "pooled_5shot")}
        acc_full = {m: [0, 0, 0, 0] for m in ("v5", "indep_5shot", "pooled_5shot")}
        for dom in DOMAINS_ALL:
            dp = draw_params[dom][r_idx]
            shot_set = set(dp["shot_uids"]) if not a.apply_frozen else set()
            eval_uids = [uid for uid in dom_uids[dom] if uid not in shot_set]
            tau_pool = pooled_models[dom]["tau_pool"]

            res_v5 = eval_boundary_on_utts(eval_uids, trace_by_utt, z_v5_by_utt, lambda c: Z0_LATIN if c["is_latin"] else Z0_THAI, tok, variants, transplant_cache, eval_cache, scorer_ctx, utt_res_cache, ("v5", 0.0))
            res_ind = eval_boundary_on_utts(eval_uids, trace_by_utt, z_v5_by_utt, lambda c, d=dp["indep_delta"]: (Z0_LATIN if c["is_latin"] else Z0_THAI) + d, tok, variants, transplant_cache, eval_cache, scorer_ctx, utt_res_cache, ("indep", dp["indep_delta"]))
            res_poo = eval_boundary_on_utts(eval_uids, trace_by_utt, z_pool_by_dom[dom], lambda c, d=dp["pooled_delta"], tp=tau_pool: tp + d, tok, variants, transplant_cache, eval_cache, scorer_ctx, utt_res_cache, ("pooled", dom, dp["pooled_delta"]))

            for m_name, (h, g, f, dt) in [("v5", res_v5), ("indep_5shot", res_ind), ("pooled_5shot", res_poo)]:
                row = {
                    "draw": r_idx,
                    "domain": dom,
                    "method": m_name,
                    "n_eval_utts": len(eval_uids),
                    "gold_recalled": h,
                    "gold_total": g,
                    "recall": h / g if g else None,
                    "fa": f,
                    "dist_total": dt,
                    "fa_rate": f / dt if dt else 0.0
                }
                by_dom_method[dom][m_name].append(row)
                draw_metrics_rows.append(row)
                for k_i, val in enumerate((h, g, f, dt)):
                    acc_full[m_name][k_i] += val
                    if dom in DOMAINS_NAMED:
                        acc_named[m_name][k_i] += val

        for m_name in ("v5", "indep_5shot", "pooled_5shot"):
            hn, gn, fn, dn = acc_named[m_name]
            agg_named[m_name].append({"draw": r_idx, "gold_recalled": hn, "gold_total": gn, "recall": hn / gn, "fa": fn, "dist_total": dn, "fa_rate": fn / dn})
            hf, gf, ff, df = acc_full[m_name]
            agg_full[m_name].append({"draw": r_idx, "gold_recalled": hf, "gold_total": gf, "recall": hf / gf, "fa": ff, "dist_total": df, "fa_rate": ff / df})

    atomic_write_text(os.path.join(a.out_dir, "draw_metrics.jsonl"), "\n".join(json.dumps(r) for r in draw_metrics_rows) + "\n")

    per_domain_summary = {}
    for dom in DOMAINS_ALL:
        ind_rows = by_dom_method[dom]["indep_5shot"]
        poo_rows = by_dom_method[dom]["pooled_5shot"]
        wins = sum(1 for a_r, b_r in zip(poo_rows, ind_rows) if a_r["recall"] > b_r["recall"])
        ties = sum(1 for a_r, b_r in zip(poo_rows, ind_rows) if a_r["recall"] == b_r["recall"])
        losses = sum(1 for a_r, b_r in zip(poo_rows, ind_rows) if a_r["recall"] < b_r["recall"])
        fb_ind = {}
        fb_poo = {}
        for dp in draw_params[dom]:
            fb_ind[dp["indep_reason"]] = fb_ind.get(dp["indep_reason"], 0) + 1
            fb_poo[dp["pooled_reason"]] = fb_poo.get(dp["pooled_reason"], 0) + 1
        per_domain_summary[dom] = {
            "n_domain_utts": len(dom_uids[dom]),
            "v5": summarize_draws(by_dom_method[dom]["v5"]),
            "indep_5shot": summarize_draws(ind_rows),
            "pooled_5shot": summarize_draws(poo_rows),
            "pooled_vs_indep_win_tie_loss": [wins, ties, losses],
            "indep_reason_counts": fb_ind,
            "pooled_reason_counts": fb_poo
        }

    summary = {
        "manifest_sha256": manifest_sha,
        "mode": "apply_frozen" if a.apply_frozen else "dev_fit",
        "n_draws": a.n_draws,
        "k_shot": a.k_shot,
        "seed": a.seed,
        "sparse_domain_disclosure": "Legal has 32 dev utterances (69 gold mentions, 0 V5 false alarms).",
        "per_domain": per_domain_summary,
        "agg_4_named_domains": {m: summarize_draws(agg_named[m]) for m in ("v5", "indep_5shot", "pooled_5shot")},
        "agg_5_strata_full": {m: summarize_draws(agg_full[m]) for m in ("v5", "indep_5shot", "pooled_5shot")},
        "agg_4_named_pooled_vs_indep_win_tie_loss": [
            sum(1 for a_r, b_r in zip(agg_named["pooled_5shot"], agg_named["indep_5shot"]) if a_r["recall"] > b_r["recall"]),
            sum(1 for a_r, b_r in zip(agg_named["pooled_5shot"], agg_named["indep_5shot"]) if a_r["recall"] == b_r["recall"]),
            sum(1 for a_r, b_r in zip(agg_named["pooled_5shot"], agg_named["indep_5shot"]) if a_r["recall"] < b_r["recall"])
        ],
        "agg_5_full_pooled_vs_indep_win_tie_loss": [
            sum(1 for a_r, b_r in zip(agg_full["pooled_5shot"], agg_full["indep_5shot"]) if a_r["recall"] > b_r["recall"]),
            sum(1 for a_r, b_r in zip(agg_full["pooled_5shot"], agg_full["indep_5shot"]) if a_r["recall"] == b_r["recall"]),
            sum(1 for a_r, b_r in zip(agg_full["pooled_5shot"], agg_full["indep_5shot"]) if a_r["recall"] < b_r["recall"])
        ],
        "timing_s": round(time.perf_counter() - t_start, 2)
    }
    if not a.apply_frozen:
        summary["draws_sha256"] = sha256_file(os.path.join(a.out_dir, "rq2_5shot_draws.json"))
    atomic_write_text(os.path.join(a.out_dir, "summary.json"), json.dumps(summary, indent=2))
    print(f"rq2_calibration done in {summary['timing_s']}s", flush=True)


if __name__ == "__main__":
    main()
