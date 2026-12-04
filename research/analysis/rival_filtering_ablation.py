from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BOOST_DIR = os.path.join(REPO_ROOT, "boosting")
if BOOST_DIR not in sys.path:
    sys.path.insert(0, BOOST_DIR)

_LAT = re.compile(r"[A-Za-z]")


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


def make_stratified_folds(dev_ids: list[str], utts: dict[str, dict], k: int = 5, seed: int = 2026) -> list[list[str]]:
    rng = random.Random(seed)
    folds = [[] for _ in range(k)]
    for sp in ("real", "synth"):
        group = [uid for uid in dev_ids if utts[uid]["split"] == sp]
        rng.shuffle(group)
        for idx, uid in enumerate(group):
            folds[idx % k].append(uid)
    return folds


def recompute_family_a_probs(verifier, loose_eval: list[dict], tau_rival: float, ov_only: bool) -> np.ndarray:
    n = len(loose_eval)
    if n == 0:
        return np.zeros(0, dtype=float)
    X = np.array([c["features_55"] for c in loose_eval], dtype=float)
    s = np.array([c["score"] for c in loose_eval], dtype=float)
    t0 = np.array([c["t0"] for c in loose_eval], dtype=int)
    t1 = np.array([c["t1"] for c in loose_eval], dtype=int)
    p1 = np.array([c["p"] for c in loose_eval], dtype=float)
    X_eff = X.copy()
    for i in range(n):
        keep = [j for j in range(n) if j == i or p1[j] >= tau_rival]
        ov = [j for j in keep if j != i and not (t1[j] < t0[i] or t0[j] > t1[i])]
        s_ov = max((s[j] for j in ov), default=-20.0)
        X_eff[i, 41] = float(len(ov))
        X_eff[i, 42] = float(s_ov)
        X_eff[i, 43] = float(s[i] - s_ov)
        if not ov_only:
            ss = sorted(s[j] for j in keep)
            X_eff[i, 44] = float(len(keep) - ss.index(s[i]))
            X_eff[i, 45] = float(len(keep))
    return sigmoid(verifier.model.raw(X_eff))


def compute_family_b_probs(loose_eval: list[dict], mode: str, threshold_val: float, bonus: float) -> np.ndarray:
    n = len(loose_eval)
    if n == 0:
        return np.zeros(0, dtype=float)
    z = np.array([c["raw_logit"] for c in loose_eval], dtype=float)
    s = np.array([c["score"] for c in loose_eval], dtype=float)
    t0 = np.array([c["t0"] for c in loose_eval], dtype=int)
    t1 = np.array([c["t1"] for c in loose_eval], dtype=int)
    p1 = np.array([c["p"] for c in loose_eval], dtype=float)
    z_eff = z.copy()
    for i in range(n):
        if loose_eval[i]["ov_count"] <= 0:
            continue
        if mode == "prob":
            max_ov_p = max((p1[j] for j in range(n) if j != i and not (t1[j] < t0[i] or t0[j] > t1[i])), default=0.0)
            if max_ov_p < threshold_val:
                z_eff[i] += bonus
        elif mode == "margin":
            if (s[i] - loose_eval[i]["s_ov"]) >= threshold_val:
                z_eff[i] += bonus
    return sigmoid(z_eff)


def compute_family_c_probs(loose_eval: list[dict], z_iso: np.ndarray, tau_rival: float, w: float) -> np.ndarray:
    n = len(loose_eval)
    if n == 0:
        return np.zeros(0, dtype=float)
    z = np.array([c["raw_logit"] for c in loose_eval], dtype=float)
    t0 = np.array([c["t0"] for c in loose_eval], dtype=int)
    t1 = np.array([c["t1"] for c in loose_eval], dtype=int)
    p1 = np.array([c["p"] for c in loose_eval], dtype=float)
    z_eff = z.copy()
    for i in range(n):
        if loose_eval[i]["ov_count"] <= 0:
            continue
        max_ov_p = max((p1[j] for j in range(n) if j != i and not (t1[j] < t0[i] or t0[j] > t1[i])), default=0.0)
        if max_ov_p < tau_rival:
            z_eff[i] = (1.0 - w) * z[i] + w * z_iso[i]
    return sigmoid(z_eff)


def build_rule_specs() -> dict[str, list[dict]]:
    specs = {
        "v5_clean": [{"family": "v5_clean", "theta_thai": 0.60, "theta_latin": 0.30, "complexity": 0}],
        "global_1p": [
            {"family": "global_1p", "d": round(d, 2), "theta_thai": round(0.60 + d, 2), "theta_latin": round(0.30 + d, 2), "complexity": 1}
            for d in [round(-0.30 + 0.01 * i, 2) for i in range(61)]
        ],
        "global_2p": [
            {"family": "global_2p", "theta_thai": round(0.10 + 0.02 * i, 2), "theta_latin": round(0.10 + 0.02 * j, 2), "complexity": 2}
            for i in range(41) for j in range(41)
        ],
        "A_full_shipped": [
            {"family": "A_full_shipped", "tau_rival": tr, "theta_thai": 0.60, "theta_latin": 0.30, "complexity": 1}
            for tr in [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
        ],
        "A_ov_only_shipped": [
            {"family": "A_ov_only_shipped", "tau_rival": tr, "theta_thai": 0.60, "theta_latin": 0.30, "complexity": 1}
            for tr in [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
        ],
        "A_full_1p": [
            {"family": "A_full_1p", "tau_rival": tr, "d": round(d, 2), "theta_thai": round(0.60 + d, 2), "theta_latin": round(0.30 + d, 2), "complexity": 2}
            for tr in [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
            for d in [round(-0.20 + 0.01 * i, 2) for i in range(41)]
        ],
        "A_ov_only_1p": [
            {"family": "A_ov_only_1p", "tau_rival": tr, "d": round(d, 2), "theta_thai": round(0.60 + d, 2), "theta_latin": round(0.30 + d, 2), "complexity": 2}
            for tr in [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
            for d in [round(-0.20 + 0.01 * i, 2) for i in range(41)]
        ],
        "B_prob": [
            {"family": "B_prob", "tau_rival": tr, "bonus": b, "theta_thai": 0.60, "theta_latin": 0.30, "complexity": 2}
            for tr in [0.10, 0.20, 0.30]
            for b in [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
        ],
        "B_margin": [
            {"family": "B_margin", "m": m, "bonus": b, "theta_thai": 0.60, "theta_latin": 0.30, "complexity": 2}
            for m in [-1.5, -1.0, -0.5, 0.0]
            for b in [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
        ],
        "C_iso": [
            {"family": "C_iso", "tau_rival": tr, "w": w, "theta_thai": 0.60, "theta_latin": 0.30, "complexity": 2}
            for tr in [0.10, 0.20, 0.30, 0.50]
            for w in [0.25, 0.5, 0.75, 1.0]
        ]
    }
    return specs


def param_penalty(spec: dict) -> float:
    fam = spec["family"]
    if fam == "v5_clean":
        return 0.0
    if fam == "global_1p":
        return abs(spec["d"])
    if fam == "global_2p":
        return math.hypot(spec["theta_thai"] - 0.60, spec["theta_latin"] - 0.30)
    if fam in ("A_full_shipped", "A_ov_only_shipped"):
        return spec["tau_rival"]
    if fam in ("A_full_1p", "A_ov_only_1p"):
        return abs(spec["d"]) + 0.01 * spec["tau_rival"]
    if fam == "B_prob":
        return spec["bonus"] + 0.01 * spec["tau_rival"]
    if fam == "B_margin":
        return spec["bonus"] + 0.01 * abs(spec["m"])
    if fam == "C_iso":
        return spec["w"] + 0.01 * spec["tau_rival"]
    return 0.0


def decode_rule_on_utts(uid_list: list[str], trace_by_utt: dict, probs_by_key: dict, spec: dict, tok, variants, transplant_cache: dict, eval_cache: dict, scorer_ctx: dict) -> tuple[list[tuple[int, int]], dict[str, str]]:
    from asr.fusion import transplant
    from asr.verify import resolve
    fam = spec["family"]
    if fam in ("v5_clean", "global_1p", "global_2p"):
        pkey = ("v5", None)
    elif fam in ("A_full_shipped", "A_full_1p"):
        pkey = ("A_full", spec["tau_rival"])
    elif fam in ("A_ov_only_shipped", "A_ov_only_1p"):
        pkey = ("A_ov_only", spec["tau_rival"])
    elif fam == "B_prob":
        pkey = ("B_prob", (spec["tau_rival"], spec["bonus"]))
    elif fam == "B_margin":
        pkey = ("B_margin", (spec["m"], spec["bonus"]))
    elif fam == "C_iso":
        pkey = ("C_iso", (spec["tau_rival"], spec["w"]))
    else:
        raise ValueError(fam)

    p_map = probs_by_key[pkey]
    th_t, th_l = spec["theta_thai"], spec["theta_latin"]
    per_utt_hf = []
    hyps = {}
    for uid in uid_list:
        tr = trace_by_utt[uid]
        le = tr["loose_eval"]
        if not le:
            hyp_text = tr["base"]
        else:
            probs = p_map[uid]
            cands = [{"keyword": c["keyword"], "p": float(probs[i]), "t0": int(c["t0"]), "t1": int(c["t1"])} for i, c in enumerate(le)]
            acc = resolve(cands, th_t, th_l)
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
        hyps[uid] = hyp_text
        ekey = (uid, hyp_text)
        if ekey not in eval_cache:
            ctx = scorer_ctx[uid]
            hyp_str = ctx["despace"](ctx["token_str"](ctx["tokenize"](ctx["normalize"](hyp_text))))
            hits = sum(1 for forms in ctx["gold_forms_list"] if any(f in hyp_str for f in forms))
            fires = sum(1 for forms in ctx["dist_forms_list"] if any(f in hyp_str for f in forms) and not any(f in ctx["ref_str"] for f in forms))
            eval_cache[ekey] = (hits, fires)
        per_utt_hf.append(eval_cache[ekey])
    return per_utt_hf, hyps


def select_best_in_indices(specs: list[dict], hf_by_sp: list[list[tuple[int, int]]], indices: list[int], fa_budget: int) -> tuple[dict, int, int]:
    feasible = []
    all_res = []
    for sp, hf in zip(specs, hf_by_sp):
        hits = sum(hf[i][0] for i in indices)
        fa = sum(hf[i][1] for i in indices)
        row = (sp, hits, fa)
        all_res.append(row)
        if fa <= fa_budget:
            feasible.append(row)
    pool = feasible if feasible else all_res
    if feasible:
        return max(pool, key=lambda r: (r[1], -r[2], -param_penalty(r[0])))
    return max(pool, key=lambda r: (-r[2], r[1], -param_penalty(r[0])))


def paired_utt_bootstrap_hyps(uid_list: list[str], hyps_a: dict[str, str], hyps_b: dict[str, str], utt_score_fn, sc_metrics, n_draws: int = 10000, seed: int = 2026) -> dict:
    scores_a = [utt_score_fn(uid, hyps_a[uid]) for uid in uid_list]
    scores_b = [utt_score_fn(uid, hyps_b[uid]) for uid in uid_list]

    def stats_pair(sa, sb):
        ga = sum(u.gold_recalled for u in sa) / sum(u.gold_total for u in sa)
        gb = sum(u.gold_recalled for u in sb) / sum(u.gold_total for u in sb)
        fa = sum(u.distractors_fired for u in sa) / sum(u.distractors_total for u in sa)
        fb = sum(u.distractors_fired for u in sb) / sum(u.distractors_total for u in sb)
        return ga - gb, fa - fb, ga, gb, fa, fb

    pt = stats_pair(scores_a, scores_b)
    rng = random.Random(seed)
    n = len(uid_list)
    d_rec, d_fa = [], []
    for _ in range(n_draws):
        idx = [rng.randrange(n) for _ in range(n)]
        sa = [scores_a[i] for i in idx]
        sb = [scores_b[i] for i in idx]
        dr, df, *_ = stats_pair(sa, sb)
        d_rec.append(dr)
        d_fa.append(df)
    d_rec.sort()
    d_fa.sort()
    return {
        "n_utts": n,
        "delta_recall": {"point": round(pt[0], 6), "ci95": [round(d_rec[int(0.025 * n_draws)], 6), round(d_rec[int(0.975 * n_draws)], 6)]},
        "delta_fa_rate": {"point": round(pt[1], 8), "ci95": [round(d_fa[int(0.025 * n_draws)], 8), round(d_fa[int(0.975 * n_draws)], 8)]},
        "recall_a": round(pt[2], 6),
        "recall_b": round(pt[3], 6),
        "fa_rate_a": round(pt[4], 8),
        "fa_rate_b": round(pt[5], 8)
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
    ap.add_argument("--select-family", default=None)
    ap.add_argument("--bootstrap-draws", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    t_start = time.perf_counter()
    ids, manifest_sha = load_manifest(a.ids_manifest, a.expected_manifest_sha256)
    wanted = set(ids)

    from huggingface_hub import hf_hub_download, snapshot_download
    bench_dir = snapshot_download("wayu-ai/thai-contextasr-bench", repo_type="dataset")
    model_repo = os.environ.get("TYPHOON_ASR_MODEL", "typhoon-ai/typhoon-asr-edge")
    translit_file = hf_hub_download(model_repo, "keyword_boosting/translit_nn.pt")
    hub_verifier = hf_hub_download(model_repo, "keyword_boosting/verifier_v5.json")
    local_verifier = os.path.join(BOOST_DIR, "verifiers", "typhoon-asr-edge.json")
    verifier_file = hub_verifier if a.verifier == "hub" else local_verifier
    os.environ["TYPHOON_VERIFIER"] = verifier_file
    os.environ["TRANSLIT_NN"] = translit_file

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
    gold_obj_by_utt = {}
    bias_obj_by_utt = {}
    for uid in ids:
        ann = utts[uid]
        lr = lists_b50[uid]
        gl = lr.get("gold_listed", {})
        gold = [sc_metrics.Entity(forms=sc_score.entity_forms(e), listed_form=gl.get(e["span_text"])) for e in ann["entities"]]
        gold_vals = set(gl.values())
        bias = list(gold) + [sc_metrics.Entity(forms=[s]) for s in set(lr["entries"]) if s not in gold_vals]
        gold_obj_by_utt[uid] = gold
        bias_obj_by_utt[uid] = bias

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

    from asr.kws import Tokenizer
    from asr.pipeline import make_alias_fn
    from asr.verify import Verifier
    from asr.xsim import Variants

    tok = Tokenizer(model_file=os.path.join(a.cache_dir, "tokenizer.model"))
    variants = Variants(make_alias_fn("nn+rule"))
    verifier = Verifier(verifier_file)

    specs_by_family = build_rule_specs()
    if a.apply_frozen:
        frozen = json.load(open(a.apply_frozen, encoding="utf-8"))
        needed_specs = [frozen["v5_clean"], frozen["global_1p"], frozen["global_2p"], frozen["rq1_selected"]]
    else:
        needed_specs = [sp for lst in specs_by_family.values() for sp in lst]

    probs_by_key = {}
    probs_by_key[("v5", None)] = {uid: np.array([c["p"] for c in trace_by_utt[uid]["loose_eval"]], dtype=float) for uid in ids}

    needed_a_full = sorted({sp["tau_rival"] for sp in needed_specs if sp["family"] in ("A_full_shipped", "A_full_1p")})
    for tr_val in needed_a_full:
        probs_by_key[("A_full", tr_val)] = {uid: recompute_family_a_probs(verifier, trace_by_utt[uid]["loose_eval"], tr_val, False) for uid in ids}

    needed_a_ov = sorted({sp["tau_rival"] for sp in needed_specs if sp["family"] in ("A_ov_only_shipped", "A_ov_only_1p")})
    for tr_val in needed_a_ov:
        probs_by_key[("A_ov_only", tr_val)] = {uid: recompute_family_a_probs(verifier, trace_by_utt[uid]["loose_eval"], tr_val, True) for uid in ids}

    needed_bp = sorted({(sp["tau_rival"], sp["bonus"]) for sp in needed_specs if sp["family"] == "B_prob"})
    for tr_val, bon in needed_bp:
        probs_by_key[("B_prob", (tr_val, bon))] = {uid: compute_family_b_probs(trace_by_utt[uid]["loose_eval"], "prob", tr_val, bon) for uid in ids}

    needed_bm = sorted({(sp["m"], sp["bonus"]) for sp in needed_specs if sp["family"] == "B_margin"})
    for m_val, bon in needed_bm:
        probs_by_key[("B_margin", (m_val, bon))] = {uid: compute_family_b_probs(trace_by_utt[uid]["loose_eval"], "margin", m_val, bon) for uid in ids}

    needed_c = sorted({(sp["tau_rival"], sp["w"]) for sp in needed_specs if sp["family"] == "C_iso"})
    if needed_c:
        z_iso_by_utt = {}
        for uid in ids:
            le = trace_by_utt[uid]["loose_eval"]
            if not le:
                z_iso_by_utt[uid] = np.zeros(0, dtype=float)
            else:
                X_iso = np.array([c["features_55"] for c in le], dtype=float)
                s = np.array([c["score"] for c in le], dtype=float)
                X_iso[:, 41] = 0.0
                X_iso[:, 42] = -20.0
                X_iso[:, 43] = s + 20.0
                X_iso[:, 44] = 1.0
                X_iso[:, 45] = 1.0
                z_iso_by_utt[uid] = verifier.model.raw(X_iso)
        for tr_val, w_val in needed_c:
            probs_by_key[("C_iso", (tr_val, w_val))] = {uid: compute_family_c_probs(trace_by_utt[uid]["loose_eval"], z_iso_by_utt[uid], tr_val, w_val) for uid in ids}

    transplant_cache = {}
    eval_cache = {}
    os.makedirs(a.out_dir, exist_ok=True)

    def eval_spec(sp: dict, uid_sub: list[str] | None = None):
        sub = uid_sub if uid_sub is not None else ids
        hf, _ = decode_rule_on_utts(sub, trace_by_utt, probs_by_key, sp, tok, variants, transplant_cache, eval_cache, scorer_ctx)
        return hf

    def utt_score_fn(uid: str, hyp_text: str):
        return sc_metrics.score_utterance(utts[uid]["text"], hyp_text, gold_obj_by_utt[uid], bias_obj_by_utt[uid])

    v5_hf = eval_spec(specs_by_family["v5_clean"][0])
    v5_hits = sum(h for h, _ in v5_hf)
    v5_fa = sum(f for _, f in v5_hf)
    gold_total = sum(len(gold_obj_by_utt[uid]) for uid in ids)
    dist_total = sum(len(scorer_ctx[uid]["dist_forms_list"]) for uid in ids)
    print(f"v5_clean: gold={v5_hits}/{gold_total} ({100*v5_hits/gold_total:.2f}%) FA={v5_fa}/{dist_total} ({100*v5_fa/dist_total:.4f}%)", flush=True)

    if a.apply_frozen:
        frozen = json.load(open(a.apply_frozen, encoding="utf-8"))
        out_specs = {
            "v5_clean": frozen["v5_clean"],
            "global_1p": frozen["global_1p"],
            "global_2p": frozen["global_2p"],
            "rq1_selected": frozen["rq1_selected"]
        }
        hyps_by_name = {}
        metrics_by_name = {}
        for name, sp in out_specs.items():
            hf, hyps = decode_rule_on_utts(ids, trace_by_utt, probs_by_key, sp, tok, variants, transplant_cache, eval_cache, scorer_ctx)
            hyps_by_name[name] = hyps
            hpath = os.path.join(a.out_dir, "hyps", name, "bias@50.jsonl")
            atomic_write_text(hpath, "\n".join(json.dumps({"utt_id": uid, "condition": "bias@50", "text": hyps[uid]}, ensure_ascii=False) for uid in ids) + "\n")
            agg = sc_metrics.aggregate([utt_score_fn(uid, hyps[uid]) for uid in ids])
            agg["n_utts"] = len(ids)
            metrics_by_name[name] = {"spec": sp, "metrics": agg, "hyps_sha256": sha256_file(hpath)}
        summary = {
            "manifest_sha256": manifest_sha,
            "mode": "apply_frozen",
            "systems": metrics_by_name,
            "paired_rq1_vs_global_2p": paired_utt_bootstrap_hyps(ids, hyps_by_name["rq1_selected"], hyps_by_name["global_2p"], utt_score_fn, sc_metrics, a.bootstrap_draws, a.seed),
            "paired_rq1_vs_global_1p": paired_utt_bootstrap_hyps(ids, hyps_by_name["rq1_selected"], hyps_by_name["global_1p"], utt_score_fn, sc_metrics, a.bootstrap_draws, a.seed),
            "paired_rq1_vs_v5_clean": paired_utt_bootstrap_hyps(ids, hyps_by_name["rq1_selected"], hyps_by_name["v5_clean"], utt_score_fn, sc_metrics, a.bootstrap_draws, a.seed),
            "timing_s": round(time.perf_counter() - t_start, 2)
        }
        atomic_write_text(os.path.join(a.out_dir, "summary.json"), json.dumps(summary, indent=2, ensure_ascii=False))
        return

    all_trials = []
    full_best = {}
    hf_by_family = {}
    all_idx = list(range(len(ids)))
    for fam, specs in specs_by_family.items():
        hf_list = [eval_spec(sp, ids) for sp in specs]
        hf_by_family[fam] = hf_list
        best_sp, best_hits, best_fa = select_best_in_indices(specs, hf_list, all_idx, v5_fa)
        full_best[fam] = {
            "best_spec": best_sp,
            "gold_recalled": best_hits,
            "gold_total": gold_total,
            "recall": round(best_hits / gold_total, 6),
            "fa": best_fa,
            "dist_total": dist_total,
            "fa_rate": round(best_fa / dist_total, 8),
            "delta_hits_vs_v5": best_hits - v5_hits,
            "delta_fa_vs_v5": best_fa - v5_fa
        }
        for sp, hf in zip(specs, hf_list):
            h_sum = sum(h for h, _ in hf)
            f_sum = sum(f for _, f in hf)
            all_trials.append({"family": fam, "spec": sp, "gold_recalled": h_sum, "fa": f_sum, "feasible_dev": f_sum <= v5_fa})
        print(f"full_dev {fam:18s}: hits={best_hits}/{gold_total} ({best_hits - v5_hits:+d}) FA={best_fa}/{dist_total} ({best_fa - v5_fa:+d}) spec={best_sp}", flush=True)

    folds = make_stratified_folds(ids, utts, k=5, seed=a.seed)
    idx_by_uid = {uid: i for i, uid in enumerate(ids)}
    fold_indices = [[idx_by_uid[u] for u in fl] for fl in folds]
    v5_fold_fa = [sum(v5_hf[i][1] for i in fl_idx) for fl_idx in fold_indices]

    cv5_results = {}
    oof_hyps_by_fam = {}
    for fam, specs in specs_by_family.items():
        hf_list = hf_by_family[fam]
        oof_hits, oof_fa = 0, 0
        fold_logs = []
        oof_hyps = {}
        for f_idx in range(5):
            val_uids = folds[f_idx]
            tr_idx = [i for j, fl_idx in enumerate(fold_indices) if j != f_idx for i in fl_idx]
            tr_fa_budget = sum(v5_fold_fa[j] for j in range(5) if j != f_idx)
            best_sp, tr_hits, tr_fa = select_best_in_indices(specs, hf_list, tr_idx, tr_fa_budget)
            val_hf, val_hyps = decode_rule_on_utts(val_uids, trace_by_utt, probs_by_key, best_sp, tok, variants, transplant_cache, eval_cache, scorer_ctx)
            vh = sum(h for h, _ in val_hf)
            vf = sum(f for _, f in val_hf)
            oof_hits += vh
            oof_fa += vf
            oof_hyps.update(val_hyps)
            fold_logs.append({"fold": f_idx, "selected": best_sp, "train_hits": tr_hits, "train_fa": tr_fa, "train_fa_budget": tr_fa_budget, "val_hits": vh, "val_fa": vf})
        oof_hyps_by_fam[fam] = oof_hyps
        cv5_results[fam] = {
            "oof_gold_recalled": oof_hits,
            "oof_recall": round(oof_hits / gold_total, 6),
            "oof_fa": oof_fa,
            "oof_fa_rate": round(oof_fa / dist_total, 8),
            "delta_oof_hits_vs_v5": oof_hits - v5_hits,
            "delta_oof_fa_vs_v5": oof_fa - v5_fa,
            "folds": fold_logs
        }
        print(f"cv5_oof  {fam:18s}: hits={oof_hits}/{gold_total} ({oof_hits - v5_hits:+d}) FA={oof_fa}/{dist_total} ({oof_fa - v5_fa:+d})", flush=True)

    rival_fams = ["A_full_shipped", "A_ov_only_shipped", "A_full_1p", "A_ov_only_1p", "B_prob", "B_margin", "C_iso"]
    if a.select_family:
        chosen_fam = a.select_family
    else:
        g2_oof_fa = cv5_results["global_2p"]["oof_fa"]
        chosen_fam = max(
            rival_fams,
            key=lambda f: (
                cv5_results[f]["oof_fa"] <= max(v5_fa, g2_oof_fa) and full_best[f]["fa"] <= v5_fa,
                cv5_results[f]["oof_gold_recalled"],
                -cv5_results[f]["oof_fa"],
                full_best[f]["gold_recalled"],
                -full_best[f]["best_spec"]["complexity"]
            )
        )

    out_specs = {
        "v5_clean": full_best["v5_clean"]["best_spec"],
        "global_1p": full_best["global_1p"]["best_spec"],
        "global_2p": full_best["global_2p"]["best_spec"],
        "rq1_selected": full_best[chosen_fam]["best_spec"]
    }
    hyps_by_name = {}
    systems = {}
    for name, sp in out_specs.items():
        hf, hyps = decode_rule_on_utts(ids, trace_by_utt, probs_by_key, sp, tok, variants, transplant_cache, eval_cache, scorer_ctx)
        hyps_by_name[name] = hyps
        hpath = os.path.join(a.out_dir, "hyps", name, "bias@50.jsonl")
        atomic_write_text(hpath, "\n".join(json.dumps({"utt_id": uid, "condition": "bias@50", "text": hyps[uid]}, ensure_ascii=False) for uid in ids) + "\n")
        agg = sc_metrics.aggregate([utt_score_fn(uid, hyps[uid]) for uid in ids])
        agg["n_utts"] = len(ids)
        systems[name] = {"spec": sp, "metrics": agg, "hyps_sha256": sha256_file(hpath)}

    frozen_spec = {
        "manifest_sha256_dev": manifest_sha,
        "selected_family": chosen_fam,
        "v5_clean": out_specs["v5_clean"],
        "global_1p": out_specs["global_1p"],
        "global_2p": out_specs["global_2p"],
        "rq1_selected": out_specs["rq1_selected"]
    }
    atomic_write_text(os.path.join(a.out_dir, "frozen_intervention_spec.json"), json.dumps(frozen_spec, indent=2))
    atomic_write_text(os.path.join(a.out_dir, "all_trials.json"), json.dumps(all_trials, indent=2))
    atomic_write_text(os.path.join(a.out_dir, "cv5_results.json"), json.dumps(cv5_results, indent=2))

    summary = {
        "manifest_sha256": manifest_sha,
        "selected_family": chosen_fam,
        "v5_fa_budget": v5_fa,
        "full_dev_best_by_family": full_best,
        "cv5_summary_by_family": {k: {kk: vv for kk, vv in v.items() if kk != "folds"} for k, v in cv5_results.items()},
        "systems": systems,
        "paired_dev_rq1_vs_global_2p": paired_utt_bootstrap_hyps(ids, hyps_by_name["rq1_selected"], hyps_by_name["global_2p"], utt_score_fn, sc_metrics, a.bootstrap_draws, a.seed),
        "paired_dev_rq1_vs_global_1p": paired_utt_bootstrap_hyps(ids, hyps_by_name["rq1_selected"], hyps_by_name["global_1p"], utt_score_fn, sc_metrics, a.bootstrap_draws, a.seed),
        "paired_dev_rq1_vs_v5_clean": paired_utt_bootstrap_hyps(ids, hyps_by_name["rq1_selected"], hyps_by_name["v5_clean"], utt_score_fn, sc_metrics, a.bootstrap_draws, a.seed),
        "paired_cv5_oof_rq1_vs_global_2p": paired_utt_bootstrap_hyps(ids, oof_hyps_by_fam[chosen_fam], oof_hyps_by_fam["global_2p"], utt_score_fn, sc_metrics, a.bootstrap_draws, a.seed),
        "paired_cv5_oof_rq1_vs_global_1p": paired_utt_bootstrap_hyps(ids, oof_hyps_by_fam[chosen_fam], oof_hyps_by_fam["global_1p"], utt_score_fn, sc_metrics, a.bootstrap_draws, a.seed),
        "paired_cv5_oof_rq1_vs_v5_clean": paired_utt_bootstrap_hyps(ids, oof_hyps_by_fam[chosen_fam], oof_hyps_by_fam["v5_clean"], utt_score_fn, sc_metrics, a.bootstrap_draws, a.seed),
        "timing_s": round(time.perf_counter() - t_start, 2)
    }
    atomic_write_text(os.path.join(a.out_dir, "summary.json"), json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"rq1_intervention done in {summary['timing_s']}s | selected={chosen_fam} -> {out_specs['rq1_selected']}", flush=True)


if __name__ == "__main__":
    main()
