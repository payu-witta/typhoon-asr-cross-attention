from __future__ import annotations
import argparse
import gzip
import hashlib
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

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from research import paths as _paths
BOOST_DIR = os.path.join(REPO_ROOT, "boosting")
if BOOST_DIR not in sys.path:
    sys.path.insert(0, BOOST_DIR)

PAUC_BOUNDS = (0.0005, 0.001, 0.002)
BOOTSTRAP_B = 10000
BOOTSTRAP_SEED = 2026
Z0_THAI = math.log(0.6 / 0.4)
Z0_LATIN = math.log(0.3 / 0.7)
LAT_RE = re.compile(r"[A-Za-z]")
ENV_SCORER_PY = _paths.SCORER_PYTHON


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(path: str, data: bytes):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def default_bench_dir() -> str:
    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    pat = os.path.join(hf_home, "hub", "datasets--wayu-ai--thai-contextasr-bench", "snapshots")
    snaps = sorted(os.listdir(pat))
    return os.path.join(pat, snaps[-1])


def load_scorer(scorer_dir: str):
    if scorer_dir not in sys.path:
        sys.path.insert(0, scorer_dir)
    import metrics as sc_metrics
    import norm as sc_norm
    import score as sc_score
    import tok as sc_tok
    return sc_norm, sc_tok, sc_metrics, sc_score


class EvalContext:
    def __init__(
        self,
        bench_dir: str,
        cand_parquet: str = str(_paths.ARTIFACTS_DIR / "canonical_candidates.parquet"),
        utt_parquet: str = str(_paths.ARTIFACTS_DIR / "utterance_index.parquet"),
        rich_trace_path: str = str(_paths.ARTIFACTS_DIR / "rich_trace_bias50.jsonl"),
        manifest_path: str = str(_paths.SPLITS_DIR / "grouped_cv5_manifest.json"),
        cache_dir: str = str(_paths.ACOUSTICS_CACHE),
        translit_nn: str | None = None
    ):
        self.bench_dir = bench_dir
        self.sc_norm, self.sc_tok, self.sc_metrics, self.sc_score = load_scorer(os.path.join(bench_dir, "scorer"))
        if translit_nn:
            os.environ["TRANSLIT_NN"] = translit_nn
        else:
            from huggingface_hub import hf_hub_download
            os.environ["TRANSLIT_NN"] = hf_hub_download(os.environ.get("TYPHOON_ASR_MODEL", "typhoon-ai/typhoon-asr-edge"), "keyword_boosting/translit_nn.pt")

        from asr.fusion import transplant
        from asr.kws import Tokenizer
        from asr.pipeline import make_alias_fn
        from asr.verify import resolve
        from asr.xsim import Variants

        self.transplant = transplant
        self.resolve = resolve
        self.tok = Tokenizer(model_file=os.path.join(cache_dir, "tokenizer.model"))
        self.variants = Variants(make_alias_fn("nn+rule"))

        self.df_cand = pd.read_parquet(cand_parquet)
        self.df_utt = pd.read_parquet(utt_parquet)
        self.manifest = json.load(open(manifest_path, encoding="utf-8"))

        self.ann_path = os.path.join(bench_dir, "data", "utterances.jsonl")
        self.lists_path = os.path.join(bench_dir, "data", "bias_lists.jsonl.gz")
        self.utts = {}
        self.utt_order = []
        with open(self.ann_path, encoding="utf-8") as f:
            for l in f:
                if not l.strip():
                    continue
                r = json.loads(l)
                self.utts[r["utt_id"]] = r
                self.utt_order.append(r["utt_id"])

        self.lists_b50 = {}
        with gzip.open(self.lists_path, "rt", encoding="utf-8") as f:
            for l in f:
                if not l.strip():
                    continue
                r = json.loads(l)
                if r["condition"] == "bias@50":
                    self.lists_b50[r["utt_id"]] = r

        self.traces = {}
        with open(rich_trace_path, encoding="utf-8") as f:
            for l in f:
                if not l.strip():
                    continue
                r = json.loads(l)
                self.traces[r["utt_id"]] = r

        by_fold = {}
        assign = self.manifest["utt_assignments"]
        for uid, a in assign.items():
            fold = int(a["fold"])
            gl = self.lists_b50[uid].get("gold_listed") or {}
            norms = set()
            for e in self.utts[uid]["entities"]:
                kw = gl.get(e["span_text"])
                if kw:
                    norms.add(self.sc_norm.despace(self.sc_tok.token_str(self.sc_tok.tokenize(self.sc_norm.normalize(kw)))))
            by_fold.setdefault(fold, set()).update(norms)
        self.outer_train_seen = {}
        for fold in range(int(self.manifest["n_folds"])):
            s = set()
            for f2, vals in by_fold.items():
                if f2 != fold:
                    s.update(vals)
            self.outer_train_seen[fold] = s

        self.utt_meta = {}
        self.cand_idx_by_utt = {}
        self.transplant_cache = {}
        self.fast_eval_cache = {}
        self.full_score_cache = {}

        for uid in self.utt_order:
            ann = self.utts[uid]
            lr = self.lists_b50[uid]
            tr = self.traces[uid]
            mf = assign[uid]
            fold = int(mf["fold"])
            gl = lr.get("gold_listed") or {}
            gold_vals = set(gl.values())
            entities = ann.get("entities", [])
            gold_ents = [self.sc_metrics.Entity(forms=self.sc_score.entity_forms(e), listed_form=gl.get(e["span_text"])) for e in entities]
            bias_list = list(gold_ents) + [self.sc_metrics.Entity(forms=[s]) for s in set(lr.get("entries") or []) if s not in gold_vals]

            ref_str = self.sc_norm.despace(self.sc_tok.token_str(self.sc_tok.tokenize(self.sc_norm.normalize(ann["text"]))))
            gold_forms_list = [e.norm_forms() for e in gold_ents]
            gold_form_strs = [f for forms in gold_forms_list for f in forms]
            gold_listed_norm = [
                self.sc_norm.despace(self.sc_tok.token_str(self.sc_tok.tokenize(self.sc_norm.normalize(gl[e["span_text"]])))) if e["span_text"] in gl else None
                for e in entities
            ]
            gold_scripts = [
                "latin" if LAT_RE.search(gl.get(e["span_text"]) or (e.get("form_latin") or e["span_text"])) else "thai"
                for e in entities
            ]
            gold_seen = [
                bool(kn and kn in self.outer_train_seen[fold])
                for kn in gold_listed_norm
            ]
            dist_forms_list = []
            for e in bias_list[len(gold_ents):]:
                forms = [f for f in e.norm_forms() if not any(f in g or g in f for g in gold_form_strs)]
                if forms:
                    dist_forms_list.append(forms)

            emit = [(int(fr), str(pc)) for fr, pc in tr["emit"]]
            self.utt_meta[uid] = {
                "ref_text": ann["text"],
                "base_text": tr["base"],
                "emit": emit,
                "split": str(mf["split"]),
                "source_corpus": str(mf["source_corpus"]),
                "entity_free": bool(ann["entity_free"]),
                "fold": fold,
                "group_id": str(mf["group_id"]),
                "gold_ents": gold_ents,
                "bias_list": bias_list,
                "ref_str": ref_str,
                "gold_forms_list": gold_forms_list,
                "gold_listed_norm": gold_listed_norm,
                "gold_scripts": gold_scripts,
                "gold_seen": gold_seen,
                "dist_forms_list": dist_forms_list
            }
            self.transplant_cache[(uid, ())] = tr["base"]

        for uid, grp in self.df_cand.groupby("id_utt_id", sort=False):
            self.cand_idx_by_utt[uid] = grp["id_cand_idx"].to_numpy(dtype=np.int64)

        self.total_official_dist_overall = sum(len(self.utt_meta[u]["dist_forms_list"]) for u in self.utt_order)
        self.total_official_dist_real = sum(len(self.utt_meta[u]["dist_forms_list"]) for u in self.utt_order if self.utt_meta[u]["split"] == "real")
        self.total_gold_overall = sum(len(self.utt_meta[u]["gold_ents"]) for u in self.utt_order)
        self.total_gold_real = sum(len(self.utt_meta[u]["gold_ents"]) for u in self.utt_order if self.utt_meta[u]["split"] == "real")

    def transplant_cached(self, uid: str, accepted: list[dict]) -> str:
        key = (uid, tuple((a["keyword"], int(a["t0"]), int(a["t1"])) for a in accepted))
        res = self.transplant_cache.get(key)
        if res is not None:
            return res
        m = self.utt_meta[uid]
        if not accepted:
            res = m["base_text"]
        else:
            b_list = [{"keyword": a["keyword"], "score": round(float(a["p"]), 3), "t0": int(a["t0"]), "t1": int(a["t1"])} for a in accepted]
            res = self.transplant(self.tok, m["emit"], b_list, m["base_text"], snap=2, variants=self.variants)
        self.transplant_cache[key] = res
        return res

    def fast_utt_counts(self, uid: str, hyp_text: str) -> dict:
        key = (uid, hyp_text)
        cached = self.fast_eval_cache.get(key)
        if cached is not None:
            return cached
        m = self.utt_meta[uid]
        hyp_str = self.sc_norm.despace(self.sc_tok.token_str(self.sc_tok.tokenize(self.sc_norm.normalize(hyp_text))))
        th_h = th_tot = lat_h = lat_tot = 0
        seen_h = seen_tot = uns_h = uns_tot = 0
        th_comp = th_exp = lat_comp = lat_exp = 0
        recalled = 0
        for forms, kn, scr, is_seen in zip(m["gold_forms_list"], m["gold_listed_norm"], m["gold_scripts"], m["gold_seen"]):
            hit = any(f in hyp_str for f in forms)
            comp = bool(hit and kn is not None and kn in hyp_str)
            if scr == "thai":
                th_tot += 1
                if hit:
                    th_h += 1
                if kn is not None:
                    th_exp += 1
                    if comp:
                        th_comp += 1
            else:
                lat_tot += 1
                if hit:
                    lat_h += 1
                if kn is not None:
                    lat_exp += 1
                    if comp:
                        lat_comp += 1
            if is_seen:
                seen_tot += 1
                if hit:
                    seen_h += 1
            else:
                uns_tot += 1
                if hit:
                    uns_h += 1
            if hit:
                recalled += 1
        fa = sum(1 for forms in m["dist_forms_list"] if any(f in hyp_str for f in forms) and not any(f in m["ref_str"] for f in forms))
        res = {
            "gold_hits": recalled,
            "gold_total": len(m["gold_forms_list"]),
            "fa": fa,
            "dist_total": len(m["dist_forms_list"]),
            "thai_hits": th_h,
            "thai_total": th_tot,
            "latin_hits": lat_h,
            "latin_total": lat_tot,
            "thai_comp": th_comp,
            "thai_exp": th_exp,
            "latin_comp": lat_comp,
            "latin_exp": lat_exp,
            "seen_hits": seen_h,
            "seen_total": seen_tot,
            "unseen_hits": uns_h,
            "unseen_total": uns_tot
        }
        self.fast_eval_cache[key] = res
        return res

    def full_utt_score(self, uid: str, hyp_text: str):
        key = (uid, hyp_text)
        sc = self.full_score_cache.get(key)
        if sc is None:
            m = self.utt_meta[uid]
            sc = self.sc_metrics.score_utterance(m["ref_text"], hyp_text, m["gold_ents"], m["bias_list"])
            self.full_score_cache[key] = sc
        return sc


def resolve_cand_thresholds(df_preds: pd.DataFrame) -> np.ndarray:
    if "theta_applied" in df_preds.columns:
        th = df_preds["theta_applied"].to_numpy(dtype=float)
    elif "theta_thai" in df_preds.columns and "theta_latin" in df_preds.columns:
        is_lat = df_preds["id_keyword"].astype(str).apply(lambda s: bool(LAT_RE.search(s))).to_numpy(dtype=bool)
        th = np.where(is_lat, df_preds["theta_latin"].to_numpy(dtype=float), df_preds["theta_thai"].to_numpy(dtype=float))
    else:
        raise ValueError("df_preds must contain 'theta_applied' or both 'theta_thai' and 'theta_latin'")
    if np.isnan(th).any() or np.isinf(th).any():
        raise ValueError("NaN or Inf in threshold column")
    return th


def align_predictions(df_preds: pd.DataFrame, ctx: EvalContext) -> pd.DataFrame:
    req = {"id_utt_id", "id_cand_idx", "score_oof"}
    missing = req - set(df_preds.columns)
    if missing:
        raise ValueError(f"df_preds missing columns: {sorted(missing)}")
    scores = df_preds["score_oof"].to_numpy(dtype=float)
    if np.isnan(scores).any() or np.isinf(scores).any():
        raise ValueError("NaN or Inf found in score_oof")
    base_keys = ctx.df_cand[["id_utt_id", "id_cand_idx", "id_keyword", "id_t0", "id_t1", "id_outer_fold", "id_group_id"]].copy()
    merged = base_keys.merge(df_preds, on=["id_utt_id", "id_cand_idx"], how="left", validate="one_to_one", suffixes=("", "_pred"))
    if merged["score_oof"].isna().any():
        n_miss = int(merged["score_oof"].isna().sum())
        raise ValueError(f"df_preds missing {n_miss} canonical candidates")
    if "id_keyword_pred" in merged.columns:
        merged["id_keyword"] = merged["id_keyword"]
    merged["theta_eff"] = resolve_cand_thresholds(merged)
    merged["margin_oof"] = merged["score_oof"].to_numpy(dtype=float) - merged["theta_eff"].to_numpy(dtype=float)
    return merged


def decode_aligned_predictions(merged: pd.DataFrame, ctx: EvalContext, shift: float = 0.0, out_hyps_path: str | None = None) -> dict[str, str]:
    hyps = {}
    scores = merged["score_oof"].to_numpy(dtype=float)
    thetas = merged["theta_eff"].to_numpy(dtype=float) + float(shift)
    kws = merged["id_keyword"].tolist()
    t0s = merged["id_t0"].to_numpy(dtype=int)
    t1s = merged["id_t1"].to_numpy(dtype=int)
    uids = merged["id_utt_id"].tolist()

    by_utt_idx = {}
    for row_i, uid in enumerate(uids):
        by_utt_idx.setdefault(uid, []).append(row_i)

    for uid in ctx.utt_order:
        idxs = by_utt_idx.get(uid)
        if not idxs:
            hyps[uid] = ctx.utt_meta[uid]["base_text"]
            continue
        passed = [
            {"keyword": kws[i], "p": float(scores[i]), "t0": int(t0s[i]), "t1": int(t1s[i]), "th": float(thetas[i])}
            for i in idxs
            if scores[i] >= thetas[i]
        ]
        if not passed:
            hyps[uid] = ctx.utt_meta[uid]["base_text"]
            continue
        taken = []
        for c in sorted(passed, key=lambda x: -x["p"]):
            if all(c["t1"] < t["t0"] or c["t0"] > t["t1"] for t in taken):
                taken.append(c)
        acc = sorted(taken, key=lambda x: x["t0"])
        hyps[uid] = ctx.transplant_cached(uid, acc)

    if out_hyps_path:
        lines = [json.dumps({"utt_id": uid, "condition": "bias@50", "text": hyps[uid]}, ensure_ascii=False) for uid in ctx.utt_order]
        atomic_write_bytes(out_hyps_path, ("\n".join(lines) + "\n").encode("utf-8"))
    return hyps


def aggregate_fast_subset(hyps_by_uid: dict[str, str], uid_list: list[str], ctx: EvalContext) -> dict:
    gh = gt = fa = dt = th = tt = lh = lt = tc = te = lc = le = sh = st = uh = ut = 0
    for uid in uid_list:
        c = ctx.fast_utt_counts(uid, hyps_by_uid[uid])
        gh += c["gold_hits"]
        gt += c["gold_total"]
        fa += c["fa"]
        dt += c["dist_total"]
        th += c["thai_hits"]
        tt += c["thai_total"]
        lh += c["latin_hits"]
        lt += c["latin_total"]
        tc += c["thai_comp"]
        te += c["thai_exp"]
        lc += c["latin_comp"]
        le += c["latin_exp"]
        sh += c["seen_hits"]
        st += c["seen_total"]
        uh += c["unseen_hits"]
        ut += c["unseen_total"]
    return {
        "n_utts": len(uid_list),
        "gold_hits": gh,
        "gold_total": gt,
        "entity_recall": gh / gt if gt else None,
        "fa": fa,
        "distractors_total": dt,
        "distractor_fire_rate": fa / dt if dt else None,
        "thai_hits": th,
        "thai_total": tt,
        "thai_recall": th / tt if tt else None,
        "latin_hits": lh,
        "latin_total": lt,
        "latin_recall": lh / lt if lt else None,
        "thai_compliance": tc / te if te else None,
        "latin_compliance": lc / le if le else None,
        "seen_hits": sh,
        "seen_total": st,
        "seen_recall": sh / st if st else None,
        "unseen_hits": uh,
        "unseen_total": ut,
        "unseen_recall": uh / ut if ut else None
    }


def compute_norm_cer_slices(hyps_by_uid: dict[str, str], ctx: EvalContext) -> dict:
    if not os.path.exists(ENV_SCORER_PY):
        return {"available": False}
    tmp_dir = tempfile.mkdtemp(prefix="m3a_norm_cer_")
    try:
        hyp_path = os.path.join(tmp_dir, "hyps.jsonl")
        lines = [json.dumps({"utt_id": uid, "condition": "bias@50", "text": hyps_by_uid[uid]}, ensure_ascii=False) for uid in ctx.utt_order]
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
            "for uid, ref in refs.items():\n"
            "    raw, norm = S.cer_raw(ref, hyps[uid]), S.cer_norm(ref, hyps[uid])\n"
            "    if raw is not None:\n"
            "        out[uid] = [float(raw), float(norm)]\n"
            "print(json.dumps(out))\n"
        )
        proc = subprocess.run([ENV_SCORER_PY, "-c", code], check=True, capture_output=True, text=True)
        per_utt = json.loads(proc.stdout)
        slices = {
            "overall": ctx.utt_order,
            "real": [u for u in ctx.utt_order if ctx.utt_meta[u]["split"] == "real"],
            "real_a": [u for u in ctx.utt_order if ctx.utt_meta[u]["source_corpus"] == "real_a"],
            "real_c": [u for u in ctx.utt_order if ctx.utt_meta[u]["source_corpus"] == "real_c"],
            "synth": [u for u in ctx.utt_order if ctx.utt_meta[u]["split"] == "synth"],
            "entity_free": [u for u in ctx.utt_order if ctx.utt_meta[u]["entity_free"]]
        }
        res = {"available": True}
        for name, uids in slices.items():
            raws = [per_utt[u][0] for u in uids if u in per_utt]
            norms = [per_utt[u][1] for u in uids if u in per_utt]
            res[name] = {
                "n": len(raws),
                "raw_cer_pct": 100.0 * sum(raws) / len(raws) if raws else None,
                "norm_cer_pct": 100.0 * sum(norms) / len(norms) if norms else None
            }
        return res
    finally:
        for fn in os.listdir(tmp_dir):
            os.remove(os.path.join(tmp_dir, fn))
        os.rmdir(tmp_dir)


def compute_slice_metrics(hyps_by_uid: dict[str, str], ctx: EvalContext, include_norm_cer: bool = True) -> dict:
    slices = {
        "overall": ctx.utt_order,
        "real": [u for u in ctx.utt_order if ctx.utt_meta[u]["split"] == "real"],
        "real_a": [u for u in ctx.utt_order if ctx.utt_meta[u]["source_corpus"] == "real_a"],
        "real_c": [u for u in ctx.utt_order if ctx.utt_meta[u]["source_corpus"] == "real_c"],
        "synth": [u for u in ctx.utt_order if ctx.utt_meta[u]["split"] == "synth"],
        "entity_free": [u for u in ctx.utt_order if ctx.utt_meta[u]["entity_free"]]
    }
    base_ef_scores = [ctx.full_utt_score(u, ctx.utt_meta[u]["base_text"]) for u in slices["entity_free"]]
    base_ef_cer = ctx.sc_metrics.aggregate(base_ef_scores)["cer"]

    out = {"slices": {}}
    for name, uids in slices.items():
        full_scores = [ctx.full_utt_score(u, hyps_by_uid[u]) for u in uids]
        agg = ctx.sc_metrics.aggregate(full_scores)
        fast = aggregate_fast_subset(hyps_by_uid, uids, ctx)
        agg["n_utts"] = len(uids)
        agg.update({
            "thai_hits": fast["thai_hits"],
            "thai_total": fast["thai_total"],
            "thai_recall": fast["thai_recall"],
            "latin_hits": fast["latin_hits"],
            "latin_total": fast["latin_total"],
            "latin_recall": fast["latin_recall"],
            "thai_compliance": fast["thai_compliance"],
            "latin_compliance": fast["latin_compliance"],
            "seen_hits": fast["seen_hits"],
            "seen_total": fast["seen_total"],
            "seen_recall": fast["seen_recall"],
            "unseen_hits": fast["unseen_hits"],
            "unseen_total": fast["unseen_total"],
            "unseen_recall": fast["unseen_recall"]
        })
        if name == "entity_free":
            agg["base_cer"] = base_ef_cer
            agg["delta_cer_vs_base"] = agg["cer"] - base_ef_cer
        out["slices"][name] = agg

    real_m = out["slices"]["real"]
    ov_m = out["slices"]["overall"]
    out["slices"]["real_thai"] = {
        "n_gold": real_m["thai_total"],
        "gold_hits": real_m["thai_hits"],
        "entity_recall": real_m["thai_recall"],
        "script_compliance": real_m["thai_compliance"]
    }
    out["slices"]["real_latin"] = {
        "n_gold": real_m["latin_total"],
        "gold_hits": real_m["latin_hits"],
        "entity_recall": real_m["latin_recall"],
        "script_compliance": real_m["latin_compliance"]
    }
    out["slices"]["seen_overall"] = {
        "n_gold": ov_m["seen_total"],
        "gold_hits": ov_m["seen_hits"],
        "entity_recall": ov_m["seen_recall"]
    }
    out["slices"]["unseen_overall"] = {
        "n_gold": ov_m["unseen_total"],
        "gold_hits": ov_m["unseen_hits"],
        "entity_recall": ov_m["unseen_recall"]
    }
    out["slices"]["seen_real"] = {
        "n_gold": real_m["seen_total"],
        "gold_hits": real_m["seen_hits"],
        "entity_recall": real_m["seen_recall"]
    }
    out["slices"]["unseen_real"] = {
        "n_gold": real_m["unseen_total"],
        "gold_hits": real_m["unseen_hits"],
        "entity_recall": real_m["unseen_recall"]
    }
    if include_norm_cer:
        out["normalization_score"] = compute_norm_cer_slices(hyps_by_uid, ctx)
    return out


def compute_curve_pauc(points: list[tuple[float, float]], bounds: tuple[float, ...] = PAUC_BOUNDS) -> dict:
    if not points:
        return {str(b): 0.0 for b in bounds}
    by_x = {}
    for x, y in points:
        by_x[x] = max(by_x.get(x, -1.0), y)
    xs = sorted(by_x)
    ys = []
    cur = 0.0
    for x in xs:
        if by_x[x] > cur:
            cur = by_x[x]
        ys.append(cur)
    if xs[0] > 0.0:
        xs = [0.0] + xs
        ys = [ys[0]] + ys

    res = {}
    for b in bounds:
        px = []
        py = []
        for i, x in enumerate(xs):
            if x <= b:
                px.append(x)
                py.append(ys[i])
            else:
                if i > 0:
                    x0, x1 = xs[i - 1], x
                    y0, y1 = ys[i - 1], ys[i]
                    yb = y0 + (y1 - y0) * ((b - x0) / max(1e-15, x1 - x0))
                    px.append(b)
                    py.append(yb)
                break
        if px[-1] < b:
            px.append(b)
            py.append(py[-1])
        area = 0.0
        for i in range(1, len(px)):
            area += 0.5 * (py[i - 1] + py[i]) * (px[i] - px[i - 1])
        res[f"pauc@{b}"] = float(area / b)
    return res


def candidate_ranking_curve(df_sub: pd.DataFrame, total_gold: int, total_dist_slots: int) -> tuple[list[dict], dict]:
    scores = df_sub["score_oof"].to_numpy(dtype=float)
    in_win = df_sub["ref_is_in_win"].to_numpy(dtype=bool)
    dist = df_sub["ref_is_scored_distractor"].to_numpy(dtype=bool)
    uids = df_sub["id_utt_id"].tolist()
    ment_idxs = df_sub["ref_matched_mention_idx"].to_numpy(dtype=int)

    order = np.argsort(-scores, kind="mergesort")
    seen_mentions = set()
    fa = 0
    curve = [{"fa": 0, "hits": 0, "fpr": 0.0, "recall": 0.0}]
    i = 0
    n = len(order)
    while i < n:
        s_val = scores[order[i]]
        j = i
        while j < n and scores[order[j]] == s_val:
            k = order[j]
            if in_win[k] and ment_idxs[k] >= 0:
                seen_mentions.add((uids[k], int(ment_idxs[k])))
            if dist[k]:
                fa += 1
            j += 1
        curve.append({
            "score": float(s_val),
            "fa": int(fa),
            "hits": len(seen_mentions),
            "fpr": fa / total_dist_slots if total_dist_slots else 0.0,
            "recall": len(seen_mentions) / total_gold if total_gold else 0.0
        })
        i = j
    pts = [(r["fpr"], r["recall"]) for r in curve]
    pauc = compute_curve_pauc(pts)
    return curve, pauc


def _to_logit_space_for_sweep(aligned: pd.DataFrame) -> pd.DataFrame:
    s = aligned["score_oof"].to_numpy(dtype=float)
    th = aligned["theta_eff"].to_numpy(dtype=float)
    if s.min() >= 0.0 and s.max() <= 1.0 and th.min() > 0.0 and th.max() < 1.0:
        out = aligned.copy()
        sc = np.clip(s, 1e-12, 1.0 - 1e-12)
        tc = np.clip(th, 1e-12, 1.0 - 1e-12)
        out["score_oof"] = np.log(sc / (1.0 - sc))
        out["theta_eff"] = np.log(tc / (1.0 - tc))
        out["margin_oof"] = out["score_oof"] - out["theta_eff"]
        return out
    return aligned


def transcript_sweep_curve(aligned: pd.DataFrame, ctx: EvalContext) -> dict:
    sw = _to_logit_space_for_sweep(aligned)
    margins = np.sort(sw["margin_oof"].to_numpy(dtype=float))
    dist_mask = ctx.df_cand["ref_is_scored_distractor"].to_numpy(dtype=bool)
    dist_margins = np.sort(sw["margin_oof"].to_numpy(dtype=float)[dist_mask])[::-1]
    top_dist = [float(x) for x in dist_margins[:240:2]]
    q_hi = [float(np.quantile(margins, q)) for q in np.linspace(0.75, 1.0, 26)]
    q_lo = [float(np.quantile(margins, q)) for q in np.linspace(0.50, 0.72, 6)]
    shifts = sorted(set([0.0] + top_dist + q_hi + q_lo + [float(margins.max()) + 1.0]), reverse=True)
    real_uids = [u for u in ctx.utt_order if ctx.utt_meta[u]["split"] == "real"]
    ov_curve = []
    real_curve = []
    for sh in shifts:
        hyps = decode_aligned_predictions(sw, ctx, shift=sh)
        m_ov = aggregate_fast_subset(hyps, ctx.utt_order, ctx)
        m_rl = aggregate_fast_subset(hyps, real_uids, ctx)
        ov_fpr = float(m_ov["distractor_fire_rate"] or 0.0)
        rl_fpr = float(m_rl["distractor_fire_rate"] or 0.0)
        ov_curve.append({
            "shift": float(sh),
            "fa": int(m_ov["fa"]),
            "hits": int(m_ov["gold_hits"]),
            "fpr": ov_fpr,
            "recall": float(m_ov["entity_recall"] or 0.0)
        })
        real_curve.append({
            "shift": float(sh),
            "fa": int(m_rl["fa"]),
            "hits": int(m_rl["gold_hits"]),
            "fpr": rl_fpr,
            "recall": float(m_rl["entity_recall"] or 0.0)
        })
        if ov_fpr >= 0.0022 and rl_fpr >= 0.0022 and sh <= 0.0:
            break
    ov_curve.reverse()
    real_curve.reverse()
    return {
        "overall": {
            "pauc": compute_curve_pauc([(r["fpr"], r["recall"]) for r in ov_curve]),
            "curve": ov_curve
        },
        "real": {
            "pauc": compute_curve_pauc([(r["fpr"], r["recall"]) for r in real_curve]),
            "curve": real_curve
        }
    }


def compute_pauc_and_curves(aligned: pd.DataFrame, ctx: EvalContext) -> dict:
    df_meta = aligned.merge(ctx.df_cand[["id_utt_id", "id_cand_idx", "ref_is_in_win", "ref_matched_mention_idx", "ref_is_scored_distractor", "ref_split"]], on=["id_utt_id", "id_cand_idx"], how="left")
    ov_curve, ov_pauc = candidate_ranking_curve(df_meta, ctx.total_gold_overall, ctx.total_official_dist_overall)
    df_real = df_meta[df_meta["ref_split"] == "real"]
    rl_curve, rl_pauc = candidate_ranking_curve(df_real, ctx.total_gold_real, ctx.total_official_dist_real)
    tr_sweep = transcript_sweep_curve(aligned, ctx)
    return {
        "candidate_ranking": {
            "overall": {"pauc": ov_pauc, "n_points": len(ov_curve), "curve_sample": ov_curve[::max(1, len(ov_curve) // 100)]},
            "real": {"pauc": rl_pauc, "n_points": len(rl_curve), "curve_sample": rl_curve[::max(1, len(rl_curve) // 100)]}
        },
        "transcript_sweep": tr_sweep
    }


def _utt_metric_vec(uid: str, hyp_text: str, ctx: EvalContext) -> np.ndarray:
    f = ctx.fast_utt_counts(uid, hyp_text)
    s = ctx.full_utt_score(uid, hyp_text)
    m = ctx.utt_meta[uid]
    is_real = 1.0 if m["split"] == "real" else 0.0
    is_real_a = 1.0 if m["source_corpus"] == "real_a" else 0.0
    is_real_c = 1.0 if m["source_corpus"] == "real_c" else 0.0
    is_ef = 1.0 if m["entity_free"] else 0.0
    return np.array([
        float(f["gold_hits"]), float(f["gold_total"]), float(f["fa"]), float(f["dist_total"]),
        float(s.overall.err()), float(s.overall.ref),
        is_real * f["gold_hits"], is_real * f["gold_total"], is_real * f["fa"], is_real * f["dist_total"],
        is_real * s.overall.err(), is_real * s.overall.ref,
        is_real * f["thai_hits"], is_real * f["thai_total"], is_real * f["latin_hits"], is_real * f["latin_total"],
        is_real_a * f["gold_hits"], is_real_a * f["gold_total"], is_real_c * f["gold_hits"], is_real_c * f["gold_total"],
        is_ef * f["fa"]
    ], dtype=np.float64)


def _ratios_from_totals(tot: np.ndarray) -> dict[str, np.ndarray]:
    def safe_div(a, b):
        return np.where(b > 0, a / np.where(b > 0, b, 1.0), 0.0)

    return {
        "overall_hits": tot[:, 0],
        "overall_recall": safe_div(tot[:, 0], tot[:, 1]),
        "overall_fa": tot[:, 2],
        "overall_fpr": safe_div(tot[:, 2], tot[:, 3]),
        "overall_cer": safe_div(tot[:, 4], tot[:, 5]),
        "real_hits": tot[:, 6],
        "real_recall": safe_div(tot[:, 6], tot[:, 7]),
        "real_fa": tot[:, 8],
        "real_fpr": safe_div(tot[:, 8], tot[:, 9]),
        "real_cer": safe_div(tot[:, 10], tot[:, 11]),
        "real_thai_hits": tot[:, 12],
        "real_thai_recall": safe_div(tot[:, 12], tot[:, 13]),
        "real_latin_hits": tot[:, 14],
        "real_latin_recall": safe_div(tot[:, 14], tot[:, 15]),
        "real_a_recall": safe_div(tot[:, 16], tot[:, 17]),
        "real_c_recall": safe_div(tot[:, 18], tot[:, 19]),
        "entity_free_fa": tot[:, 20]
    }


def paired_cluster_bootstrap(sys_hyps: dict[str, str], ref_hyps: dict[str, str], ctx: EvalContext, n_boot: int = BOOTSTRAP_B, seed: int = BOOTSTRAP_SEED) -> dict:
    groups = {}
    for uid in ctx.utt_order:
        gid = ctx.utt_meta[uid]["group_id"]
        groups.setdefault(gid, []).append(uid)
    g_names = sorted(groups)
    G = len(g_names)
    mat_sys = np.zeros((G, 21), dtype=np.float64)
    mat_ref = np.zeros((G, 21), dtype=np.float64)
    for gi, gid in enumerate(g_names):
        for uid in groups[gid]:
            mat_sys[gi] += _utt_metric_vec(uid, sys_hyps[uid], ctx)
            mat_ref[gi] += _utt_metric_vec(uid, ref_hyps[uid], ctx)

    point_sys = _ratios_from_totals(mat_sys.sum(axis=0)[None, :])
    point_ref = _ratios_from_totals(mat_ref.sum(axis=0)[None, :])

    rng = np.random.default_rng(seed)
    probs = np.full(G, 1.0 / G, dtype=np.float64)
    tot_sys = np.zeros((n_boot, 21), dtype=np.float64)
    tot_ref = np.zeros((n_boot, 21), dtype=np.float64)
    batch = 2000
    for start in range(0, n_boot, batch):
        m = min(batch, n_boot - start)
        w = rng.multinomial(G, probs, size=m).astype(np.float64)
        tot_sys[start:start + m] = w @ mat_sys
        tot_ref[start:start + m] = w @ mat_ref

    b_sys = _ratios_from_totals(tot_sys)
    b_ref = _ratios_from_totals(tot_ref)

    out = {"n_groups": G, "n_boot": n_boot, "seed": seed, "deltas": {}}
    for k in point_sys:
        d_pt = float(point_sys[k][0] - point_ref[k][0])
        d_boot = b_sys[k] - b_ref[k]
        lo, hi = float(np.percentile(d_boot, 2.5)), float(np.percentile(d_boot, 97.5))
        p_pos = float(np.mean(d_boot <= 0.0))
        p_neg = float(np.mean(d_boot >= 0.0))
        p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
        out["deltas"][k] = {
            "sys": float(point_sys[k][0]),
            "ref": float(point_ref[k][0]),
            "delta": d_pt,
            "ci95": [lo, hi],
            "p_two_sided": p_two
        }
    return out


def evaluate_oof_predictions(df_preds: pd.DataFrame, ctx: EvalContext, out_hyps_path: str | None = None, ref_hyps_map: dict[str, dict[str, str]] | None = None, include_norm_cer: bool = True) -> dict:
    t0 = time.time()
    aligned = align_predictions(df_preds, ctx)
    hyps = decode_aligned_predictions(aligned, ctx, shift=0.0, out_hyps_path=out_hyps_path)
    metrics = compute_slice_metrics(hyps, ctx, include_norm_cer=include_norm_cer)
    pauc = compute_pauc_and_curves(aligned, ctx)
    boot = {}
    if ref_hyps_map:
        for ref_name, ref_hyps in ref_hyps_map.items():
            boot[ref_name] = paired_cluster_bootstrap(hyps, ref_hyps, ctx)
    return {
        "metrics": metrics,
        "pauc": pauc,
        "bootstrap_vs": boot,
        "elapsed_s": round(time.time() - t0, 2)
    }, hyps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-hyps", default=None)
    ap.add_argument("--cand-parquet", default=str(_paths.ARTIFACTS_DIR / "canonical_candidates.parquet"))
    ap.add_argument("--utt-parquet", default=str(_paths.ARTIFACTS_DIR / "utterance_index.parquet"))
    ap.add_argument("--rich-trace", default=str(_paths.ARTIFACTS_DIR / "rich_trace_bias50.jsonl"))
    ap.add_argument("--manifest", default=str(_paths.SPLITS_DIR / "grouped_cv5_manifest.json"))
    ap.add_argument("--cache-dir", default=str(_paths.ACOUSTICS_CACHE))
    ap.add_argument("--v5-hyps", default=str(_paths.ARTIFACTS_DIR / "baselines/hyps/v5_clean/bias@50.jsonl"))
    ap.add_argument("--global2p-hyps", default=str(_paths.ARTIFACTS_DIR / "baselines/hyps/global_2p/bias@50.jsonl"))
    ap.add_argument("--platt1d-hyps", default=str(_paths.ARTIFACTS_DIR / "baselines/hyps/platt_1d/bias@50.jsonl"))
    ap.add_argument("--skip-norm-cer", action="store_true")
    a = ap.parse_args()

    bench_dir = default_bench_dir()
    ctx = EvalContext(bench_dir, a.cand_parquet, a.utt_parquet, a.rich_trace, a.manifest, a.cache_dir)
    df_preds = pd.read_csv(a.preds) if a.preds.endswith(".csv") else pd.read_parquet(a.preds)
    ref_map = {}
    for name, hp in [("v5_clean", a.v5_hyps), ("global_2p", a.global2p_hyps), ("platt_1d", a.platt1d_hyps)]:
        if hp and os.path.exists(hp):
            ref_map[name] = {r["utt_id"]: r["text"] for r in map(json.loads, open(hp, encoding="utf-8"))}
    report, _ = evaluate_oof_predictions(df_preds, ctx, out_hyps_path=a.out_hyps, ref_hyps_map=ref_map, include_norm_cer=not a.skip_norm_cer)
    atomic_write_bytes(a.out_json, (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    ov = report["metrics"]["slices"]["overall"]
    rl = report["metrics"]["slices"]["real"]
    print(f"overall hits={ov['counts']['gold'][0]}/{ov['counts']['gold'][1]} fa={ov['counts']['fired'][0]}/{ov['counts']['fired'][1]} cer={100*ov['cer']:.2f}% | real hits={rl['counts']['gold'][0]}/{rl['counts']['gold'][1]} fa={rl['counts']['fired'][0]}/{rl['counts']['fired'][1]} cer={100*rl['cer']:.2f}%")


if __name__ == "__main__":
    main()
