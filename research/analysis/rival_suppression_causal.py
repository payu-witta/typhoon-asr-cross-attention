from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import os
import random
import re
import sys
import time
import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BOOST_DIR = os.path.join(REPO_ROOT, "boosting")
if BOOST_DIR not in sys.path:
    sys.path.insert(0, BOOST_DIR)

_LAT = re.compile(r"[A-Za-z]")
_WORKER_STATE = {}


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


def load_scorer_fns(scorer_dir: str | None = None):
    sd = scorer_dir or default_scorer_dir()
    if sd not in sys.path:
        sys.path.insert(0, sd)
    from norm import despace, normalize
    from tok import token_str, tokenize
    return normalize, despace, tokenize, token_str


def entity_forms(e: dict) -> list[str]:
    return [f for f in [e.get("form_th"), e.get("form_latin"), *(e.get("form_th_alt") or []), *(e.get("latin_alts") or [])] if f]


def norm_forms(e: dict, normalize, tokenize, token_str) -> list[str]:
    seen, out = set(), []
    for f in entity_forms(e):
        s = token_str(tokenize(normalize(f)))
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def char_align(a: str, b: str) -> list[int | None]:
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ai = a[i - 1]
        row, prev = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (ai != b[j - 1]))
    i, j, out = n, m, [None] * n
    while i > 0 and j > 0:
        if dp[i][j] == dp[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            out[i - 1] = j - 1
            i -= 1
            j -= 1
        elif dp[i][j] == dp[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return out


def locate_entity_spans(ref_text: str, entities: list[dict]) -> list[tuple[int, int] | None]:
    taken = set()
    spans = []
    for e in entities:
        if "char_start" in e and "char_end" in e:
            s, t = int(e["char_start"]), int(e["char_end"])
            taken.update(range(s, t))
            spans.append((s, t))
            continue
        sp = e.get("span_text") or ""
        found = None
        if sp:
            pos = 0
            while True:
                idx = ref_text.find(sp, pos)
                if idx < 0:
                    break
                rng = set(range(idx, idx + len(sp)))
                if not (rng & taken):
                    found = (idx, idx + len(sp))
                    taken.update(rng)
                    break
                pos = idx + 1
        spans.append(found)
    return spans


def mention_frame_window(ref_span: tuple[int, int] | None, align_map: list[int | None], ctc_frames: list[int], ref_text: str, ctc_str: str) -> tuple[int, int] | None:
    if ref_span is None or not ctc_frames:
        return None
    s, e = ref_span
    if s >= e or e > len(align_map):
        return None

    def is_anchor(i: int) -> bool:
        j = align_map[i]
        if j is None:
            return False
        return (not ref_text[i].isspace()) and ref_text[i].casefold() == ctc_str[j].casefold()

    inside = [align_map[i] for i in range(s, e) if is_anchor(i)]
    left = [align_map[i] for i in range(0, s) if is_anchor(i)]
    right = [align_map[i] for i in range(e, len(align_map)) if is_anchor(i)]
    if not inside and not left and not right:
        return None
    t0 = ctc_frames[align_map[s]] if is_anchor(s) else (ctc_frames[left[-1]] if left else (ctc_frames[inside[0]] if inside else 0))
    t1 = ctc_frames[align_map[e - 1]] if is_anchor(e - 1) else (ctc_frames[right[0]] if right else (ctc_frames[inside[-1]] if inside else ctc_frames[-1]))
    return (min(t0, t1), max(t0, t1))


def overlaps(a0: int, a1: int, b0: int, b1: int, margin: int = 0) -> bool:
    return a0 <= b1 + margin and a1 >= b0 - margin


def filter_unspoken_distractors(entries: list[str], gold_form_strs: list[str], ref_str: str, normalize, despace, tokenize, token_str) -> list[str]:
    seen = set()
    out = []
    for kw in entries:
        if kw in seen:
            continue
        nf = despace(token_str(tokenize(normalize(kw))))
        if not nf:
            continue
        if any(nf in g or g in nf for g in gold_form_strs):
            continue
        if nf in ref_str:
            continue
        seen.add(kw)
        out.append(kw)
    return out


def _init_spot_worker(tok_path: str, alias_map: dict[str, list[str]], ac_dir: str, rival_dir: str):
    from asr.kws import Tokenizer
    _WORKER_STATE["tok"] = Tokenizer(model_file=tok_path)
    _WORKER_STATE["alias_map"] = alias_map
    _WORKER_STATE["ac_dir"] = ac_dir
    _WORKER_STATE["rival_dir"] = rival_dir


def _spot_one_utt(task: tuple[str, list[str]]) -> tuple[str, int]:
    from asr.kws import spot_keywords
    from asr.pipeline import DEFAULT
    from asr.verify import loose_ok
    uid, pool = task
    out_path = os.path.join(_WORKER_STATE["rival_dir"], f"{uid}.json")
    if os.path.exists(out_path):
        return uid, 0
    tok = _WORKER_STATE["tok"]
    alias_map = _WORKER_STATE["alias_map"]
    lp = np.load(os.path.join(_WORKER_STATE["ac_dir"], f"{uid}.npz"))["lp"]
    sp = spot_keywords(
        tok, lp, pool, max_gap=DEFAULT["max_gap"],
        skip_pen_latin=DEFAULT["skip_pen_latin"], skip_pen_thai=DEFAULT["skip_pen_thai"],
        alias_fn=lambda kw: alias_map[kw]
    )
    rows = []
    for s in sp:
        kw = s["keyword"]
        K = len(tok.normalize_kw(kw.replace(" ", "")))
        is_lat = bool(_LAT.search(kw))
        ok = loose_ok(s["score"], s["min"], K)
        gate = "loose" if ok else ("uncompiled" if s["score"] is None else "rejected")
        rows.append({
            "keyword": kw,
            "is_latin": is_lat,
            "K": int(K),
            "via": s.get("via"),
            "score": None if s["score"] is None else float(s["score"]),
            "min": None if s["min"] is None else float(s["min"]),
            "t0": int(s["t0"]),
            "t1": int(s["t1"]),
            "gate": gate
        })
    atomic_write_text(out_path, json.dumps({"utt_id": uid, "spots": rows}, ensure_ascii=False))
    return uid, len(rows)


def select_controlled_arms(kw: dict, pool_spots: list[dict], bias50_set: set[str], tau_high: float, tau_weak: float) -> dict | None:
    rejected = [r for r in pool_spots if r["gate"] == "rejected" and not overlaps(r["t0"], r["t1"], kw["t0"], kw["t1"])]
    rejected_sorted = sorted(rejected, key=lambda r: (0 if r["keyword"] in bias50_set else 1, r["keyword"]))
    if len(rejected_sorted) < 50:
        return None
    loose_ov = [r for r in pool_spots if r["gate"] == "loose" and overlaps(r["t0"], r["t1"], kw["t0"], kw["t1"])]
    loose_no = [r for r in pool_spots if r["gate"] == "loose" and not overlaps(r["t0"], r["t1"], kw["t0"], kw["t1"])]

    ov_high_cands = [r for r in loose_ov if r["score"] >= tau_high]
    if not ov_high_cands:
        return None
    ov_high = min(ov_high_cands, key=lambda r: (-r["score"], r["keyword"]))

    bg49 = rejected_sorted[:49]
    bg49_kws = {r["keyword"] for r in bg49}
    unrel_pool = [r for r in rejected_sorted if r["keyword"] not in bg49_kws]
    unrel = min(unrel_pool, key=lambda r: (r["is_latin"] != ov_high["is_latin"], abs(r["K"] - ov_high["K"]), r["keyword"]))

    no_high_cands = [r for r in loose_no if r["score"] >= tau_high]
    no_high = min(no_high_cands, key=lambda r: (abs(r["score"] - ov_high["score"]), r["is_latin"] != ov_high["is_latin"], abs(r["K"] - ov_high["K"]), r["keyword"])) if no_high_cands else None

    ov_weak_cands = [r for r in loose_ov if -3.0 <= r["score"] < tau_weak]
    ov_weak = min(ov_weak_cands, key=lambda r: (abs(r["score"] - (-2.5)), r["keyword"])) if ov_weak_cands else None

    return {
        "bg49": bg49,
        "overlap_high": ov_high,
        "unrelated_matched": unrel,
        "nonoverlap_high": no_high,
        "overlap_weak": ov_weak
    }


class UtteranceCachedScorer:
    def __init__(self, scorer, enc):
        self.scorer = scorer
        self.enc = enc
        self.cache = {}

    def logliks(self, enc, texts: list[str]) -> list[float]:
        missing = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if missing:
            vals = self.scorer.logliks(self.enc, missing)
            for t, v in zip(missing, vals):
                self.cache[t] = float(v)
        return [self.cache[t] for t in texts]


def eval_arm_with_booster(booster, tok, lp, emit, base, ctc_text, enc, cached_scorer, sp_51, target_kw, target_norm_forms, despace, normalize, tokenize, token_str):
    from asr.fusion import transplant
    orig_scorer = booster.scorer
    booster.scorer = cached_scorer
    report = []
    try:
        acc = booster.verify(sp_51, lp, emit, base, enc, report=report, ctc_text=ctc_text)
    finally:
        booster.scorer = orig_scorer
    text = transplant(tok, emit, acc, base, snap=booster.cfg.get("snap", 0), variants=getattr(booster, "variants", None))
    hyp_str = despace(token_str(tokenize(normalize(text))))
    hit = any(f in hyp_str for f in target_norm_forms)
    t_rep = next((r for r in report if r["keyword"] == target_kw), None)
    p = float(t_rep["p"]) if (t_rep and t_rep["p"] is not None) else None
    is_lat = bool(_LAT.search(target_kw))
    theta_used = float(booster.cfg.get("theta_latin", booster.verifier.theta_latin) if is_lat else booster.cfg.get("theta", booster.verifier.theta))
    passed_th = (p is not None) and (p >= theta_used)
    in_boosted = any(a["keyword"] == target_kw for a in acc)
    blockers = [a for a in acc if a["keyword"] != target_kw]
    return {
        "hit": bool(hit),
        "p": p,
        "passed_threshold": bool(passed_th),
        "in_boosted": bool(in_boosted),
        "overlap_loss": bool(passed_th and not in_boosted),
        "replacement_loss": bool(in_boosted and not hit),
        "accepted": acc,
        "other_accepted": blockers,
        "text": text
    }


def paired_utt_bootstrap(rows: list[dict], contrast_fn, n_draws: int = 10000, seed: int = 2026) -> dict:
    by_utt = {}
    for r in rows:
        by_utt.setdefault(r["utt_id"], []).append(r)
    utts = sorted(by_utt.keys())
    if not utts:
        return {"n_targets": 0, "n_utts": 0}
    pt = contrast_fn(rows)
    rng = random.Random(seed)
    draws = []
    for _ in range(n_draws):
        samp = []
        for _ in range(len(utts)):
            samp.extend(by_utt[utts[rng.randrange(len(utts))]])
        draws.append(contrast_fn(samp))
    out = {"n_targets": len(rows), "n_utts": len(utts)}
    for k, v in pt.items():
        vals = sorted(d[k] for d in draws)
        out[k] = {
            "point": round(float(v), 6),
            "ci95": [round(float(vals[int(0.025 * len(vals))]), 6), round(float(vals[int(0.975 * len(vals))]), 6)]
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-manifest", required=True)
    ap.add_argument("--expected-manifest-sha256", required=True)
    ap.add_argument("--rich-trace", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--rival-cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tau-high", type=float, default=-1.5)
    ap.add_argument("--tau-weak", type=float, default=-2.0)
    ap.add_argument("--stage", choices=["spot", "inspect", "run", "all"], default="all")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--verifier", choices=["local", "hub"], default="local")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bootstrap-draws", type=int, default=10000)
    a = ap.parse_args()

    t_start = time.perf_counter()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)

    dev_ids, manifest_sha = load_manifest(a.ids_manifest, a.expected_manifest_sha256)
    wanted = set(dev_ids)

    from huggingface_hub import hf_hub_download, snapshot_download
    bench_dir = snapshot_download("wayu-ai/thai-contextasr-bench", repo_type="dataset")
    model_repo = os.environ.get("TYPHOON_ASR_MODEL", "typhoon-ai/typhoon-asr-edge")
    translit_file = hf_hub_download(model_repo, "keyword_boosting/translit_nn.pt")
    hub_verifier = hf_hub_download(model_repo, "keyword_boosting/verifier_v5.json")
    local_verifier = os.path.join(BOOST_DIR, "verifiers", "typhoon-asr-edge.json")
    os.environ["TYPHOON_VERIFIER"] = hub_verifier if a.verifier == "hub" else local_verifier
    os.environ["TRANSLIT_NN"] = translit_file

    normalize, despace, tokenize, token_str = load_scorer_fns(os.path.join(bench_dir, "scorer"))

    utts = {}
    with open(os.path.join(bench_dir, "data", "utterances.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["utt_id"] in wanted:
                utts[r["utt_id"]] = r

    lists_by_utt = {}
    with gzip.open(os.path.join(bench_dir, "data", "bias_lists.jsonl.gz"), "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["utt_id"] in wanted and r["condition"] in ("bias@50", "dis@50", "bias@500"):
                lists_by_utt.setdefault(r["utt_id"], {})[r["condition"]] = r

    trace_by_utt = {}
    with open(a.rich_trace, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["utt_id"] in wanted:
                trace_by_utt[r["utt_id"]] = r

    eb_ids = [uid for uid in dev_ids if utts[uid].get("entities")]
    pools = {}
    for uid in eb_ids:
        u = utts[uid]
        gold_forms = [nf for e in u["entities"] for nf in norm_forms(e, normalize, tokenize, token_str)]
        ref_str = despace(token_str(tokenize(normalize(u["text"]))))
        lmap = lists_by_utt[uid]
        combined = lmap["bias@50"]["entries"] + lmap["dis@50"]["entries"] + lmap["bias@500"]["entries"]
        pools[uid] = filter_unspoken_distractors(combined, gold_forms, ref_str, normalize, despace, tokenize, token_str)

    os.makedirs(a.rival_cache_dir, exist_ok=True)
    os.makedirs(a.out_dir, exist_ok=True)
    tok_path = os.path.join(a.cache_dir, "tokenizer.model")
    ac_dir = os.path.join(a.cache_dir, "acoustics")

    if a.stage in ("spot", "inspect", "run", "all"):
        todo = [(uid, pools[uid]) for uid in eb_ids if not os.path.exists(os.path.join(a.rival_cache_dir, f"{uid}.json"))]
        print(f"rival_spot: eb_utts={len(eb_ids)} todo={len(todo)} workers={a.workers}", flush=True)
        if todo:
            from asr.pipeline import make_alias_fn
            alias_fn = make_alias_fn("nn+rule")
            unique_lat = sorted({kw for _, pool in todo for kw in pool if _LAT.search(kw)})
            alias_map = {kw: alias_fn(kw) for kw in unique_lat}
            t_sp0 = time.perf_counter()
            with ProcessPoolExecutor(max_workers=a.workers, initializer=_init_spot_worker, initargs=(tok_path, alias_map, ac_dir, a.rival_cache_dir)) as ex:
                for done_i, _ in enumerate(ex.map(_spot_one_utt, todo, chunksize=8), 1):
                    if done_i % 100 == 0 or done_i == len(todo):
                        print(f"rival_spot progress: {done_i}/{len(todo)} elapsed={time.perf_counter() - t_sp0:.1f}s", flush=True)
        if a.stage == "spot":
            return

    total_gold = 0
    inelig = {"missing_gold_listed": 0, "failed_loose": 0, "missing_win": 0, "wrong_span": 0, "lt50_rejected": 0}
    eligible = []
    ov_scores = []

    for uid in eb_ids:
        u = utts[uid]
        tr = trace_by_utt[uid]
        b50_row = lists_by_utt[uid]["bias@50"]
        gold_listed = b50_row.get("gold_listed", {})
        bias50_set = set(b50_row["entries"])
        spots_by_kw = {s["keyword"]: s for s in tr["spots"]}
        pool_spots = json.load(open(os.path.join(a.rival_cache_dir, f"{uid}.json"), encoding="utf-8"))["spots"]

        ctc_chars, ctc_frames = [], []
        for fr, pc in tr["emit"]:
            for ch in str(pc).replace("\u2581", " "):
                ctc_chars.append(ch)
                ctc_frames.append(int(fr))
        ctc_str = "".join(ctc_chars)
        align_map = char_align(u["text"], ctc_str) if ctc_str else []
        ref_spans = locate_entity_spans(u["text"], u["entities"])

        for m_idx, e in enumerate(u["entities"]):
            total_gold += 1
            kw = gold_listed.get(e["span_text"])
            if not kw or kw not in spots_by_kw:
                inelig["missing_gold_listed"] += 1
                continue
            sp_kw = spots_by_kw[kw]
            if sp_kw["gate"] != "loose":
                inelig["failed_loose"] += 1
                continue
            win = mention_frame_window(ref_spans[m_idx], align_map, ctc_frames, u["text"], ctc_str)
            if win is None:
                inelig["missing_win"] += 1
                continue
            if not overlaps(sp_kw["t0"], sp_kw["t1"], win[0], win[1], margin=5):
                inelig["wrong_span"] += 1
                continue
            rej = [r for r in pool_spots if r["gate"] == "rejected" and not overlaps(r["t0"], r["t1"], sp_kw["t0"], sp_kw["t1"])]
            if len(rej) < 50:
                inelig["lt50_rejected"] += 1
                continue
            loose_ov = [r for r in pool_spots if r["gate"] == "loose" and overlaps(r["t0"], r["t1"], sp_kw["t0"], sp_kw["t1"])]
            for r in loose_ov:
                ov_scores.append(r["score"])
            arms = select_controlled_arms(sp_kw, pool_spots, bias50_set, a.tau_high, a.tau_weak)
            eligible.append({
                "utt_id": uid,
                "mention_idx": m_idx,
                "split": u["split"],
                "entity": e,
                "kw_spot": sp_kw,
                "bias50_set": bias50_set,
                "arms": arms
            })

    ov_scores_arr = np.array(ov_scores, dtype=float)
    elig_with_arms = [x for x in eligible if x["arms"] is not None]
    elig_2x2 = [x for x in elig_with_arms if x["arms"]["nonoverlap_high"] is not None and x["arms"]["overlap_weak"] is not None]
    elig_log = {
        "manifest_sha256": manifest_sha,
        "n_dev_utts": len(dev_ids),
        "n_eb_utts": len(eb_ids),
        "total_gold_mentions": total_gold,
        "ineligible_counts": inelig,
        "n_eligible_stage1": len(eligible),
        "tau_high": a.tau_high,
        "tau_weak": a.tau_weak,
        "n_primary_pair": len(elig_with_arms),
        "n_2x2_all4": len(elig_2x2),
        "n_ov_loose_instances": len(ov_scores),
        "ov_loose_score_quantiles": {q: round(float(np.quantile(ov_scores_arr, float(q))), 4) for q in ["0.0", "0.1", "0.25", "0.5", "0.75", "0.9", "1.0"]} if len(ov_scores) else {},
        "n_primary_by_split": {s: sum(1 for x in elig_with_arms if x["split"] == s) for s in ("real", "synth")},
        "n_primary_by_script": {
            "thai": sum(1 for x in elig_with_arms if not x["kw_spot"]["is_latin"]),
            "latin": sum(1 for x in elig_with_arms if x["kw_spot"]["is_latin"])
        }
    }
    atomic_write_text(os.path.join(a.out_dir, "elig_log.json"), json.dumps(elig_log, indent=2))
    print("elig_log:", json.dumps(elig_log), flush=True)
    if a.stage == "inspect":
        return

    from asr import engines
    from asr.kws import Tokenizer
    from asr.pipeline import Booster, DEFAULT

    cfg = dict(DEFAULT)
    tok = Tokenizer(model_file=tok_path)
    eng = engines.load(threads=a.threads, beam=cfg["beam"], ctc_weight=cfg["ctc_weight"], device=a.device)
    booster = Booster.build(cfg, tok, eng.m)
    real_scorer = booster.scorer

    by_utt = {}
    for x in elig_with_arms:
        by_utt.setdefault(x["utt_id"], []).append(x)

    trials_out = []
    t_gpu0 = time.perf_counter()
    for uidx, (uid, items) in enumerate(sorted(by_utt.items()), 1):
        tr = trace_by_utt[uid]
        arr = np.load(os.path.join(ac_dir, f"{uid}.npz"))
        lp, enc = arr["lp"], arr["enc"]
        emit = [(int(fr), str(pc)) for fr, pc in tr["emit"]]
        cached_scorer = UtteranceCachedScorer(real_scorer, enc)
        for item in items:
            kw_sp = item["kw_spot"]
            t_nf = norm_forms(item["entity"], normalize, tokenize, token_str)
            arms = item["arms"]
            bg_spots = [{k: r[k] for k in ("keyword", "score", "t0", "t1", "min", "via")} for r in arms["bg49"]]
            kw_entry = {k: kw_sp[k] for k in ("keyword", "score", "t0", "t1", "min", "via")}
            arm_res = {}
            for arm_name in ("overlap_high", "unrelated_matched", "nonoverlap_high", "overlap_weak"):
                r = arms[arm_name]
                if r is None:
                    continue
                r_entry = {k: r[k] for k in ("keyword", "score", "t0", "t1", "min", "via")}
                sp_51 = bg_spots + [kw_entry, r_entry]
                res = eval_arm_with_booster(
                    booster, tok, lp, emit, tr["base"], tr["ctc_text"], enc, cached_scorer,
                    sp_51, kw_sp["keyword"], t_nf, despace, normalize, tokenize, token_str
                )
                arm_res[arm_name] = {
                    "rival_keyword": r["keyword"],
                    "rival_score": r["score"],
                    "rival_is_latin": r["is_latin"],
                    "rival_K": r["K"],
                    "rival_t0": r["t0"],
                    "rival_t1": r["t1"],
                    "hit": res["hit"],
                    "p": res["p"],
                    "passed_threshold": res["passed_threshold"],
                    "in_boosted": res["in_boosted"],
                    "overlap_loss": res["overlap_loss"],
                    "replacement_loss": res["replacement_loss"]
                }
            trials_out.append({
                "utt_id": uid,
                "mention_idx": item["mention_idx"],
                "split": item["split"],
                "target_keyword": kw_sp["keyword"],
                "target_is_latin": kw_sp["is_latin"],
                "target_score": kw_sp["score"],
                "target_t0": kw_sp["t0"],
                "target_t1": kw_sp["t1"],
                "arms": arm_res
            })
        if uidx % 50 == 0 or uidx == len(by_utt):
            print(f"gpu_mech: {uidx}/{len(by_utt)} utts elapsed={time.perf_counter() - t_gpu0:.1f}s", flush=True)

    trials_path = os.path.join(a.out_dir, "trials.jsonl")
    atomic_write_text(trials_path, "\n".join(json.dumps(r, ensure_ascii=False) for r in trials_out) + "\n")

    def pair_contrast(arm_a, arm_b):
        def fn(rows):
            n = len(rows)
            pa = sum(r["arms"][arm_a]["p"] for r in rows) / n
            pb = sum(r["arms"][arm_b]["p"] for r in rows) / n
            ha = sum(int(r["arms"][arm_a]["hit"]) for r in rows) / n
            hb = sum(int(r["arms"][arm_b]["hit"]) for r in rows) / n
            return {"delta_p": pa - pb, "delta_hit": ha - hb, "p_a": pa, "p_b": pb, "hit_a": ha, "hit_b": hb}
        return fn

    def transition_counts(rows, arm_a, arm_b):
        return {
            "hit_both": sum(1 for r in rows if r["arms"][arm_a]["hit"] and r["arms"][arm_b]["hit"]),
            "hit_a_only": sum(1 for r in rows if r["arms"][arm_a]["hit"] and not r["arms"][arm_b]["hit"]),
            "hit_b_only": sum(1 for r in rows if not r["arms"][arm_a]["hit"] and r["arms"][arm_b]["hit"]),
            "miss_both": sum(1 for r in rows if not r["arms"][arm_a]["hit"] and not r["arms"][arm_b]["hit"]),
            "th_a_only": sum(1 for r in rows if r["arms"][arm_a]["passed_threshold"] and not r["arms"][arm_b]["passed_threshold"]),
            "th_b_only": sum(1 for r in rows if not r["arms"][arm_a]["passed_threshold"] and r["arms"][arm_b]["passed_threshold"]),
            "overlap_loss_a": sum(1 for r in rows if r["arms"][arm_a]["overlap_loss"]),
            "overlap_loss_b": sum(1 for r in rows if r["arms"][arm_b]["overlap_loss"]),
            "replacement_loss_a": sum(1 for r in rows if r["arms"][arm_a]["replacement_loss"]),
            "replacement_loss_b": sum(1 for r in rows if r["arms"][arm_b]["replacement_loss"])
        }

    rows_2x2 = [r for r in trials_out if "nonoverlap_high" in r["arms"] and "overlap_weak" in r["arms"]]
    summary = {
        "elig_log": elig_log,
        "primary_unrelated_minus_overlap_high": paired_utt_bootstrap(trials_out, pair_contrast("unrelated_matched", "overlap_high"), a.bootstrap_draws, 2026),
        "primary_transitions_unrelated_vs_overlap_high": transition_counts(trials_out, "unrelated_matched", "overlap_high"),
        "by_split": {
            s: paired_utt_bootstrap([r for r in trials_out if r["split"] == s], pair_contrast("unrelated_matched", "overlap_high"), a.bootstrap_draws, 2026)
            for s in ("real", "synth")
        },
        "by_script": {
            "thai": paired_utt_bootstrap([r for r in trials_out if not r["target_is_latin"]], pair_contrast("unrelated_matched", "overlap_high"), a.bootstrap_draws, 2026),
            "latin": paired_utt_bootstrap([r for r in trials_out if r["target_is_latin"]], pair_contrast("unrelated_matched", "overlap_high"), a.bootstrap_draws, 2026)
        },
        "factorial_2x2": {
            "nonoverlap_high_minus_overlap_high": paired_utt_bootstrap(rows_2x2, pair_contrast("nonoverlap_high", "overlap_high"), a.bootstrap_draws, 2026),
            "overlap_weak_minus_overlap_high": paired_utt_bootstrap(rows_2x2, pair_contrast("overlap_weak", "overlap_high"), a.bootstrap_draws, 2026),
            "unrelated_minus_nonoverlap_high": paired_utt_bootstrap(rows_2x2, pair_contrast("unrelated_matched", "nonoverlap_high"), a.bootstrap_draws, 2026)
        },
        "timing_s": {"total_s": round(time.perf_counter() - t_start, 2), "gpu_eval_s": round(time.perf_counter() - t_gpu0, 2)},
        "sha256": {"trials": sha256_file(trials_path)}
    }
    atomic_write_text(os.path.join(a.out_dir, "summary.json"), json.dumps(summary, indent=2, ensure_ascii=False))
    print("rq1_mechanism done:", json.dumps(summary["primary_unrelated_minus_overlap_high"]), flush=True)


if __name__ == "__main__":
    main()
