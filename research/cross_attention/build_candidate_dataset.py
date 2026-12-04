from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import os
import re
import sys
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

LAT_RE = re.compile(r"[A-Za-z]")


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


def extract_ctc_char_frames(row: dict) -> list[tuple[str, int]]:
    if row.get("ctc_char_frames") is not None:
        return [(str(ch), int(fr)) for ch, fr in row["ctc_char_frames"]]
    out = []
    for fr, pc in row.get("emit", []):
        for ch in str(pc).replace("\u2581", " "):
            out.append((ch, int(fr)))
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


def mention_frame_window(ref_span: tuple[int, int] | None, align_map: list[int | None], ctc_frames: list[int], ref_text: str | None = None, ctc_str: str | None = None) -> tuple[int, int] | None:
    if ref_span is None or not ctc_frames:
        return None
    s, e = ref_span
    if s >= e or e > len(align_map):
        return None

    def is_anchor(i: int) -> bool:
        j = align_map[i]
        if j is None:
            return False
        if ref_text is not None and ctc_str is not None:
            return (not ref_text[i].isspace()) and ref_text[i].casefold() == ctc_str[j].casefold()
        return True

    inside = [align_map[i] for i in range(s, e) if is_anchor(i)]
    left = [align_map[i] for i in range(0, s) if is_anchor(i)]
    right = [align_map[i] for i in range(e, len(align_map)) if is_anchor(i)]
    if not inside and not left and not right:
        return None
    t0 = ctc_frames[align_map[s]] if is_anchor(s) else (ctc_frames[left[-1]] if left else (ctc_frames[inside[0]] if inside else 0))
    t1 = ctc_frames[align_map[e - 1]] if is_anchor(e - 1) else (ctc_frames[right[0]] if right else (ctc_frames[inside[-1]] if inside else ctc_frames[-1]))
    return (min(t0, t1), max(t0, t1))


def overlaps_window(t0: int, t1: int, win: tuple[int, int], margin: int = 5) -> bool:
    return t0 <= win[1] + margin and t1 >= win[0] - margin


def compute_acoustic_frame_stats(lp: np.ndarray, emit: list, blank_id: int) -> dict:
    lp = np.asarray(lp, dtype=np.float32)
    T = int(lp.shape[0])
    # clamp -inf so exp(lp) * lp avoids NaN
    p = np.exp(lp)
    safe_lp = np.where(np.isfinite(lp) & (lp > -50.0), lp, 0.0)
    ent = -np.sum(p * safe_lp, axis=1)
    top2 = np.partition(lp, -2, axis=1)
    margin = top2[:, -1] - top2[:, -2]
    max_lp = lp.max(axis=1)
    blank_argmax = (lp.argmax(axis=1) == blank_id)
    nonblank_prob = np.clip(1.0 - np.exp(lp[:, blank_id]), 0.0, 1.0)
    utt_feats = {
        "feat_utt_T": float(T),
        "feat_utt_ctc_entropy_mean": float(ent.mean()),
        "feat_utt_ctc_entropy_std": float(ent.std()),
        "feat_utt_max_lp_mean": float(max_lp.mean()),
        "feat_utt_blank_frac": float(blank_argmax.mean()),
        "feat_utt_nonblank_rate": float(len(emit) / max(1, T))
    }
    return {
        "T": T,
        "ent": ent,
        "margin": margin,
        "max_lp": max_lp,
        "nonblank_prob": nonblank_prob,
        "utt": utt_feats
    }


def compute_candidate_acoustic_features(ac: dict, t0: int, t1: int) -> dict:
    T = ac["T"]
    a = max(0, min(T - 1, int(t0)))
    b = max(a, min(T - 1, int(t1)))
    sp = slice(a, b + 1)
    ent_sp = ac["ent"][sp]
    mar_sp = ac["margin"][sp]
    nb_sp = ac["nonblank_prob"][sp]
    mlp_sp = ac["max_lp"][sp]
    ent_mean = float(ent_sp.mean())
    mlp_mean = float(mlp_sp.mean())
    rel_pos = 0.5 * (a + b) / (T - 1) if T > 1 else 0.0
    rel_dur = (b - a + 1) / max(1, T)
    return {
        "feat_span_ctc_entropy_mean": ent_mean,
        "feat_span_ctc_entropy_max": float(ent_sp.max()),
        "feat_span_ctc_entropy_min": float(ent_sp.min()),
        "feat_span_top2_margin_mean": float(mar_sp.mean()),
        "feat_span_top2_margin_min": float(mar_sp.min()),
        "feat_span_nonblank_prob_mean": float(nb_sp.mean()),
        **ac["utt"],
        "feat_span_rel_pos": float(rel_pos),
        "feat_span_rel_dur": float(rel_dur),
        "feat_span_entropy_vs_utt": ent_mean - ac["utt"]["feat_utt_ctc_entropy_mean"],
        "feat_span_maxlp_vs_utt": mlp_mean - ac["utt"]["feat_utt_max_lp_mean"]
    }


def compute_cohort_features(c: dict, loose_eval: list[dict], valid_spot_scores: list[float], p_ranks: list[int], idx: int) -> dict:
    n_loose = len(loose_eval)
    scores_s = np.array([float(x["score"]) for x in loose_eval], dtype=float)
    zs = np.array([float(x["raw_logit"]) for x in loose_eval], dtype=float)
    s_mean = float(scores_s.mean())
    s_std = float(scores_s.std())
    s_max = float(scores_s.max())
    z_mean = float(zs.mean())
    z_std = float(zs.std())
    z_max = float(zs.max())

    sc = float(c["score"])
    zc = float(c["raw_logit"])
    s_z = (sc - s_mean) / s_std if s_std > 1e-8 else 0.0
    z_z = (zc - z_mean) / z_std if z_std > 1e-8 else 0.0

    t0, t1 = int(c["t0"]), int(c["t1"])
    ov = [x for j, x in enumerate(loose_eval) if j != idx and not (int(x["t1"]) < t0 or int(x["t0"]) > t1)]
    has_ov = 1 if ov else 0
    ov_max_p = max((float(x["p"]) for x in ov), default=0.0)
    ov_max_z = max((float(x["raw_logit"]) for x in ov), default=-20.0)
    ov_z_margin = zc - ov_max_z
    ov_strong = sum(1 for x in ov if float(x["score"]) >= -1.8)
    ov_weak = sum(1 for x in ov if float(x["score"]) < -1.8)
    ov_p_ge_015 = sum(1 for x in ov if float(x["p"]) >= 0.15)

    if valid_spot_scores:
        sp_arr = np.array(valid_spot_scores, dtype=float)
        sp_med = float(np.median(sp_arr))
        sp_p90 = float(np.percentile(sp_arr, 90))
    else:
        sp_med = sc
        sp_p90 = sc

    return {
        "feat_cohort_n_loose": int(n_loose),
        "feat_cohort_n_spots_valid": int(len(valid_spot_scores)),
        "feat_cohort_s_mean": s_mean,
        "feat_cohort_s_std": s_std,
        "feat_cohort_s_max": s_max,
        "feat_cohort_s_z": float(s_z),
        "feat_cohort_s_gap_best": float(sc - s_max),
        "feat_cohort_z_mean": z_mean,
        "feat_cohort_z_std": z_std,
        "feat_cohort_z_max": z_max,
        "feat_cohort_z_z": float(z_z),
        "feat_cohort_z_gap_best": float(zc - z_max),
        "feat_cohort_p_rank": int(p_ranks[idx]),
        "feat_has_ov": int(has_ov),
        "feat_ov_max_p": float(ov_max_p),
        "feat_ov_max_z": float(ov_max_z),
        "feat_ov_z_margin": float(ov_z_margin),
        "feat_ov_strong_count": int(ov_strong),
        "feat_ov_weak_count": int(ov_weak),
        "feat_ov_p_ge_015_count": int(ov_p_ge_015),
        "feat_spot_s_median": sp_med,
        "feat_spot_s_p90": sp_p90,
        "feat_spot_s_minus_p90": float(sc - sp_p90)
    }


def match_candidate_to_gold(c: dict, entities: list[dict], gold_listed: dict[str, str], gold_forms_list: list[list[str]], mention_wins: list[tuple[int, int] | None], base_hits: list[bool], sc_metrics, margin: int = 5) -> dict:
    kw = c["keyword"]
    t0, t1 = int(c["t0"]), int(c["t1"])
    gold_vals = set(gold_listed.values())
    m_idxs = [i for i, e in enumerate(entities) if gold_listed.get(e["span_text"]) == kw]
    if kw in gold_vals and m_idxs:
        if len(m_idxs) == 1:
            idx = m_idxs[0]
            e = entities[idx]
            win = mention_wins[idx]
            scr = "latin" if LAT_RE.search(kw or (e.get("form_latin") or e["span_text"])) else "thai"
            if win is None:
                return {
                    "ref_is_gold_listed": True,
                    "ref_matched_mention_idx": int(idx),
                    "ref_is_in_win": False,
                    "ref_is_wrong_span": False,
                    "ref_is_ambiguous": True,
                    "ref_ambiguous_reason": "win_unaligned",
                    "ref_entity_span_text": e["span_text"],
                    "ref_entity_script": scr,
                    "ref_is_base_hit": bool(base_hits[idx])
                }
            in_win = overlaps_window(t0, t1, win, margin)
            return {
                "ref_is_gold_listed": True,
                "ref_matched_mention_idx": int(idx),
                "ref_is_in_win": bool(in_win),
                "ref_is_wrong_span": bool(not in_win),
                "ref_is_ambiguous": False,
                "ref_ambiguous_reason": None,
                "ref_entity_span_text": e["span_text"],
                "ref_entity_script": scr,
                "ref_is_base_hit": bool(base_hits[idx])
            }
        ov_idxs = [i for i in m_idxs if mention_wins[i] is not None and overlaps_window(t0, t1, mention_wins[i], margin)]
        any_none = any(mention_wins[i] is None for i in m_idxs)
        if len(ov_idxs) == 1 and not any_none:
            idx = ov_idxs[0]
            e = entities[idx]
            scr = "latin" if LAT_RE.search(kw or (e.get("form_latin") or e["span_text"])) else "thai"
            return {
                "ref_is_gold_listed": True,
                "ref_matched_mention_idx": int(idx),
                "ref_is_in_win": True,
                "ref_is_wrong_span": False,
                "ref_is_ambiguous": False,
                "ref_ambiguous_reason": None,
                "ref_entity_span_text": e["span_text"],
                "ref_entity_script": scr,
                "ref_is_base_hit": bool(base_hits[idx])
            }
        if any_none and not ov_idxs:
            return {
                "ref_is_gold_listed": True,
                "ref_matched_mention_idx": -1,
                "ref_is_in_win": False,
                "ref_is_wrong_span": False,
                "ref_is_ambiguous": True,
                "ref_ambiguous_reason": "repeated_kw_unaligned",
                "ref_entity_span_text": None,
                "ref_entity_script": "latin" if LAT_RE.search(kw) else "thai",
                "ref_is_base_hit": any(base_hits[i] for i in m_idxs)
            }
        if len(ov_idxs) > 1:
            idx = ov_idxs[0]
            e = entities[idx]
            scr = "latin" if LAT_RE.search(kw or (e.get("form_latin") or e["span_text"])) else "thai"
            return {
                "ref_is_gold_listed": True,
                "ref_matched_mention_idx": int(idx),
                "ref_is_in_win": True,
                "ref_is_wrong_span": False,
                "ref_is_ambiguous": True,
                "ref_ambiguous_reason": "repeated_kw_overlapping_window",
                "ref_entity_span_text": e["span_text"],
                "ref_entity_script": scr,
                "ref_is_base_hit": any(base_hits[i] for i in ov_idxs)
            }
        return {
            "ref_is_gold_listed": True,
            "ref_matched_mention_idx": -1,
            "ref_is_in_win": False,
            "ref_is_wrong_span": True,
            "ref_is_ambiguous": False,
            "ref_ambiguous_reason": None,
            "ref_entity_span_text": entities[m_idxs[0]]["span_text"],
            "ref_entity_script": "latin" if LAT_RE.search(kw) else "thai",
            "ref_is_base_hit": any(base_hits[i] for i in m_idxs)
        }

    c_forms = set(sc_metrics.Entity(forms=[kw]).norm_forms())
    alt_idxs = [i for i, fs in enumerate(gold_forms_list) if c_forms & set(fs)]
    if alt_idxs:
        idx = alt_idxs[0]
        e = entities[idx]
        win = mention_wins[idx]
        in_win = win is not None and overlaps_window(t0, t1, win, margin)
        scr = "latin" if LAT_RE.search(kw) else "thai"
        return {
            "ref_is_gold_listed": False,
            "ref_matched_mention_idx": int(idx),
            "ref_is_in_win": bool(in_win),
            "ref_is_wrong_span": bool(win is not None and not in_win),
            "ref_is_ambiguous": True,
            "ref_ambiguous_reason": "alt_form_match",
            "ref_entity_span_text": e["span_text"],
            "ref_entity_script": scr,
            "ref_is_base_hit": bool(base_hits[idx])
        }

    return {
        "ref_is_gold_listed": False,
        "ref_matched_mention_idx": -1,
        "ref_is_in_win": False,
        "ref_is_wrong_span": False,
        "ref_is_ambiguous": False,
        "ref_ambiguous_reason": None,
        "ref_entity_span_text": None,
        "ref_entity_script": None,
        "ref_is_base_hit": False
    }


def is_scored_distractor(kw: str, gold_vals: set[str], gold_form_strs: list[str], ref_str: str, sc_metrics) -> tuple[bool, bool, bool]:
    if kw in gold_vals:
        return False, False, False
    c_forms = sc_metrics.Entity(forms=[kw]).norm_forms()
    noncoll = [f for f in c_forms if not any(f in g or g in f for g in gold_form_strs)]
    if not noncoll:
        return False, True, False
    if any(f in ref_str for f in noncoll):
        return False, False, True
    return True, False, False


def build_outer_train_seen_keywords(manifest: dict, utts: dict[str, dict], lists_b50: dict[str, dict], sc_norm, sc_tok) -> dict[int, set[str]]:
    by_fold = {}
    for uid, a in manifest["utt_assignments"].items():
        f = int(a["fold"])
        gl = (lists_b50[uid].get("gold_listed") or {})
        norms = set()
        for e in utts[uid]["entities"]:
            kw = gl.get(e["span_text"])
            if kw:
                norms.add(sc_norm.despace(sc_tok.token_str(sc_tok.tokenize(sc_norm.normalize(kw)))))
        by_fold.setdefault(f, set()).update(norms)
    train_seen = {}
    for f in range(int(manifest["n_folds"])):
        s = set()
        for f2, vals in by_fold.items():
            if f2 != f:
                s.update(vals)
        train_seen[f] = s
    return train_seen


def validate_no_feature_leakage(df: pd.DataFrame):
    feat_cols = [c for c in df.columns if c.startswith("feat_")]
    forbidden_substrings = ("ref_", "split", "source_corpus", "domain", "entity_free", "utt_id", "wav", "sample_rate")
    for c in feat_cols:
        for tok in forbidden_substrings:
            if tok in c:
                raise ValueError(f"forbidden token {tok!r} in feature column {c}")
        vals = df[c].to_numpy(dtype=float)
        if np.isnan(vals).any() or np.isinf(vals).any():
            raise ValueError(f"NaN or Inf found in feature column {c}")


def main():
    t_start = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--rich-trace", default=str(_paths.ARTIFACTS_DIR / "rich_trace_bias50.jsonl"))
    ap.add_argument("--manifest", default=str(_paths.SPLITS_DIR / "grouped_cv5_manifest.json"))
    ap.add_argument("--cache-dir", default=str(_paths.ACOUSTICS_CACHE))
    ap.add_argument("--out-dir", default=str(_paths.ARTIFACTS_DIR))
    ap.add_argument("--bench-dir", default=None)
    ap.add_argument("--translit-nn", default=None)
    ap.add_argument("--margin", type=int, default=5)
    a = ap.parse_args()

    bench_dir = a.bench_dir or default_bench_dir()
    sc_norm, sc_tok, sc_metrics, sc_score = load_scorer(os.path.join(bench_dir, "scorer"))

    if a.translit_nn:
        os.environ["TRANSLIT_NN"] = a.translit_nn
    else:
        from huggingface_hub import hf_hub_download
        os.environ["TRANSLIT_NN"] = hf_hub_download(os.environ.get("TYPHOON_ASR_MODEL", "typhoon-ai/typhoon-asr-edge"), "keyword_boosting/translit_nn.pt")

    from asr.fusion import transplant
    from asr.kws import Tokenizer
    from asr.pipeline import make_alias_fn
    from asr.xsim import Variants

    tok = Tokenizer(model_file=os.path.join(a.cache_dir, "tokenizer.model"))
    variants = Variants(make_alias_fn("nn+rule"))

    ann_path = os.path.join(bench_dir, "data", "utterances.jsonl")
    lists_path = os.path.join(bench_dir, "data", "bias_lists.jsonl.gz")
    utt_order = []
    utts = {}
    with open(ann_path, encoding="utf-8") as f:
        for l in f:
            if not l.strip():
                continue
            r = json.loads(l)
            utt_order.append(r["utt_id"])
            utts[r["utt_id"]] = r

    lists_b50 = {}
    with gzip.open(lists_path, "rt", encoding="utf-8") as f:
        for l in f:
            if not l.strip():
                continue
            r = json.loads(l)
            if r["condition"] == "bias@50":
                lists_b50[r["utt_id"]] = r

    manifest = json.load(open(a.manifest, encoding="utf-8"))
    assign = manifest["utt_assignments"]
    train_seen = build_outer_train_seen_keywords(manifest, utts, lists_b50, sc_norm, sc_tok)

    traces = {}
    with open(a.rich_trace, encoding="utf-8") as f:
        for l in f:
            if not l.strip():
                continue
            r = json.loads(l)
            traces[r["utt_id"]] = r
    assert len(traces) == len(utt_order) == 2062

    cand_rows = []
    utt_rows = []
    edge_counts = {
        "n_utts": 0,
        "n_candidates": 0,
        "n_multi_mention_gold_kw": 0,
        "n_alt_form_cands": 0,
        "n_ambiguous_cands": 0,
        "ambiguous_reasons": {},
        "n_wrong_span_cands": 0,
        "n_base_hit_cands": 0,
        "n_base_damaging_cands": 0,
        "n_in_win_cands": 0,
        "n_gold_listed_cands": 0,
        "n_distractor_cands": 0,
        "n_shadowed_distractor_cands": 0,
        "n_in_ref_distractor_cands": 0,
        "n_scored_distractor_cands": 0,
        "n_solo_is_fa_cands": 0,
        "n_solo_delta_gold_pos_cands": 0,
        "n_y_primary": 0,
        "n_y_strict_gain": 0,
        "n_y_fa_neg": 0,
        "n_ov_cands": 0,
        "total_official_distractor_slots": 0,
        "total_scored_distractor_slots": 0,
        "v5_official_gold_hits": 0,
        "v5_official_real_gold_hits": 0,
        "v5_official_fa": 0,
        "unseen_gold_mentions_by_fold": {str(f): 0 for f in range(5)}
    }

    for i_u, uid in enumerate(utt_order):
        ann = utts[uid]
        lr = lists_b50[uid]
        tr = traces[uid]
        mf = assign[uid]
        fold = int(mf["fold"])
        group_id = str(mf["group_id"])
        ref_split = str(mf["split"])
        ref_source_corpus = str(mf["source_corpus"])
        ref_source_sub = "-".join(uid.split("-")[:2])
        ref_domain = str(ann.get("domain") or "None")
        ref_entity_free = bool(ann["entity_free"])

        npz_path = os.path.join(a.cache_dir, "acoustics", f"{uid}.npz")
        ac_npz = np.load(npz_path)
        emit = [(int(fr), str(pc)) for fr, pc in tr["emit"]]
        ac = compute_acoustic_frame_stats(ac_npz["lp"], emit, tok.blank)

        entities = ann.get("entities", [])
        gl = lr.get("gold_listed") or {}
        gold_vals = set(gl.values())
        gold_ents = [sc_metrics.Entity(forms=sc_score.entity_forms(e), listed_form=gl.get(e["span_text"])) for e in entities]
        gold_forms_list = [e.norm_forms() for e in gold_ents]
        gold_form_strs = [f for forms in gold_forms_list for f in forms]
        entries = lr.get("entries") or []
        bias_list = list(gold_ents) + [sc_metrics.Entity(forms=[s]) for s in set(entries) if s not in gold_vals]

        ref_text = ann["text"]
        base_text = tr["base"]
        v5_text = tr["text"]
        ref_str = sc_norm.despace(sc_tok.token_str(sc_tok.tokenize(sc_norm.normalize(ref_text))))
        base_str = sc_norm.despace(sc_tok.token_str(sc_tok.tokenize(sc_norm.normalize(base_text))))
        base_hits = [any(f in base_str for f in forms) for forms in gold_forms_list]

        base_sc = sc_metrics.score_utterance(ref_text, base_text, gold_ents, bias_list)
        v5_sc = sc_metrics.score_utterance(ref_text, v5_text, gold_ents, bias_list)

        n_gold_thai = sum(1 for e in entities if not LAT_RE.search(gl.get(e["span_text"]) or (e.get("form_latin") or e["span_text"])))
        n_gold_latin = len(entities) - n_gold_thai
        if ref_split == "real":
            for e in entities:
                kw_g = gl.get(e["span_text"])
                kn = sc_norm.despace(sc_tok.token_str(sc_tok.tokenize(sc_norm.normalize(kw_g)))) if kw_g else ""
                if not kn or kn not in train_seen[fold]:
                    edge_counts["unseen_gold_mentions_by_fold"][str(fold)] += 1

        n_scored_dist_slots = sum(
            1 for kw_e in set(entries)
            if is_scored_distractor(kw_e, gold_vals, gold_form_strs, ref_str, sc_metrics)[0]
        )
        edge_counts["n_utts"] += 1
        edge_counts["total_official_distractor_slots"] += v5_sc.distractors_total
        edge_counts["total_scored_distractor_slots"] += n_scored_dist_slots
        edge_counts["v5_official_gold_hits"] += v5_sc.gold_recalled
        if ref_split == "real":
            edge_counts["v5_official_real_gold_hits"] += v5_sc.gold_recalled
        edge_counts["v5_official_fa"] += v5_sc.distractors_fired

        kw_counts = {}
        for e in entities:
            k = gl.get(e["span_text"])
            if k:
                kw_counts[k] = kw_counts.get(k, 0) + 1
        if any(v > 1 for v in kw_counts.values()):
            edge_counts["n_multi_mention_gold_kw"] += 1

        ctc_cf = extract_ctc_char_frames(tr)
        ctc_str = "".join(ch for ch, _ in ctc_cf)
        ctc_frames = [fr for _, fr in ctc_cf]
        align_map = char_align(ref_text, ctc_str) if ctc_cf else []
        ref_spans = locate_entity_spans(ref_text, entities)
        mention_wins = [mention_frame_window(ref_spans[idx], align_map, ctc_frames, ref_text, ctc_str) if ctc_cf else None for idx in range(len(entities))]

        valid_spot_scores = [float(sp["score"]) for sp in tr.get("spots", []) if sp.get("score") is not None and sp.get("gate") != "uncompiled"]
        loose_eval = tr.get("loose_eval", [])
        if valid_spot_scores:
            sp_arr = np.array(valid_spot_scores, dtype=float)
            sp_med = float(np.median(sp_arr))
            sp_p90 = float(np.percentile(sp_arr, 90))
        else:
            sp_med = 0.0
            sp_p90 = 0.0

        utt_rows.append({
            "id_utt_id": uid,
            "id_outer_fold": fold,
            "id_group_id": group_id,
            **ac["utt"],
            "feat_cohort_n_loose": int(len(loose_eval)),
            "feat_cohort_n_spots_valid": int(len(valid_spot_scores)),
            "feat_spot_s_median": sp_med,
            "feat_spot_s_p90": sp_p90,
            "ref_split": ref_split,
            "ref_source_corpus": ref_source_corpus,
            "ref_source_sub": ref_source_sub,
            "ref_domain": ref_domain,
            "ref_entity_free": ref_entity_free,
            "ref_text": ref_text,
            "ref_base_text": base_text,
            "ref_v5_text": v5_text,
            "ref_n_gold": int(len(entities)),
            "ref_n_gold_thai": int(n_gold_thai),
            "ref_n_gold_latin": int(n_gold_latin),
            "ref_n_distractors_total": int(v5_sc.distractors_total),
            "ref_n_scored_distractor_slots": int(n_scored_dist_slots),
            "ref_base_gold_hits": int(base_sc.gold_recalled),
            "ref_base_fa": int(base_sc.distractors_fired),
            "ref_v5_gold_hits": int(v5_sc.gold_recalled),
            "ref_v5_fa": int(v5_sc.distractors_fired)
        })

        p_order = sorted(range(len(loose_eval)), key=lambda j: -float(loose_eval[j]["p"]))
        p_ranks = [0] * len(loose_eval)
        for rk, j in enumerate(p_order, start=1):
            p_ranks[j] = rk

        solo_cache = {base_text: base_sc}
        for c_idx, c in enumerate(loose_eval):
            f55 = c["features_55"]
            assert len(f55) == 55
            f55_dict = {f"feat_v5_{k:02d}": float(f55[k]) for k in range(55)}

            ac_feats = compute_candidate_acoustic_features(ac, int(c["t0"]), int(c["t1"]))
            coh_feats = compute_cohort_features(c, loose_eval, valid_spot_scores, p_ranks, c_idx)

            m_info = match_candidate_to_gold(c, entities, gl, gold_forms_list, mention_wins, base_hits, sc_metrics, a.margin)
            scored_d, is_shadowed, is_in_ref = is_scored_distractor(c["keyword"], gold_vals, gold_form_strs, ref_str, sc_metrics)

            kw_norm = sc_norm.despace(sc_tok.token_str(sc_tok.tokenize(sc_norm.normalize(c["keyword"]))))
            unseen_outer = bool(kw_norm not in train_seen[fold])

            b_item = [{"keyword": c["keyword"], "score": round(float(c["p"]), 3), "t0": int(c["t0"]), "t1": int(c["t1"])}]
            hyp_solo = transplant(tok, emit, b_item, base_text, snap=2, variants=variants)
            if hyp_solo not in solo_cache:
                solo_cache[hyp_solo] = sc_metrics.score_utterance(ref_text, hyp_solo, gold_ents, bias_list)
            solo_sc = solo_cache[hyp_solo]

            delta_hits = int(solo_sc.gold_recalled - base_sc.gold_recalled)
            solo_is_fa = bool(solo_sc.distractors_fired > base_sc.distractors_fired)
            delta_errs = int(solo_sc.overall.err() - base_sc.overall.err())
            damages_base = bool(delta_hits < 0)

            y_primary = bool(m_info["ref_is_in_win"] and not damages_base and not solo_is_fa)
            y_strict_gain = bool(m_info["ref_is_in_win"] and delta_hits > 0 and not solo_is_fa)
            y_fa_neg = bool((not m_info["ref_is_gold_listed"]) and solo_is_fa)

            edge_counts["n_candidates"] += 1
            if m_info["ref_is_gold_listed"]:
                edge_counts["n_gold_listed_cands"] += 1
            else:
                edge_counts["n_distractor_cands"] += 1
            if is_shadowed:
                edge_counts["n_shadowed_distractor_cands"] += 1
            if is_in_ref:
                edge_counts["n_in_ref_distractor_cands"] += 1
            if scored_d:
                edge_counts["n_scored_distractor_cands"] += 1
            if m_info["ref_is_in_win"]:
                edge_counts["n_in_win_cands"] += 1
            if m_info["ref_is_wrong_span"]:
                edge_counts["n_wrong_span_cands"] += 1
            if m_info["ref_is_base_hit"]:
                edge_counts["n_base_hit_cands"] += 1
            if damages_base:
                edge_counts["n_base_damaging_cands"] += 1
            if m_info["ref_is_ambiguous"]:
                edge_counts["n_ambiguous_cands"] += 1
                rsn = m_info["ref_ambiguous_reason"] or "unknown"
                edge_counts["ambiguous_reasons"][rsn] = edge_counts["ambiguous_reasons"].get(rsn, 0) + 1
                if rsn == "alt_form_match":
                    edge_counts["n_alt_form_cands"] += 1
            if solo_is_fa:
                edge_counts["n_solo_is_fa_cands"] += 1
            if delta_hits > 0:
                edge_counts["n_solo_delta_gold_pos_cands"] += 1
            if y_primary:
                edge_counts["n_y_primary"] += 1
            if y_strict_gain:
                edge_counts["n_y_strict_gain"] += 1
            if y_fa_neg:
                edge_counts["n_y_fa_neg"] += 1
            if int(c["ov_count"]) > 0:
                edge_counts["n_ov_cands"] += 1

            cand_rows.append({
                "id_utt_id": uid,
                "id_cand_idx": int(c_idx),
                "id_keyword": str(c["keyword"]),
                "id_via": c.get("via"),
                "id_t0": int(c["t0"]),
                "id_t1": int(c["t1"]),
                "id_outer_fold": fold,
                "id_group_id": group_id,
                "feat_v5_raw_logit": float(c["raw_logit"]),
                "feat_v5_p": float(c["p"]),
                **f55_dict,
                "feat_is_latin": int(bool(c["is_latin"])),
                "feat_K": int(c["K"]),
                "feat_has_via": int(bool(c.get("via"))),
                "feat_score": float(c["score"]),
                "feat_min": float(c["min"]),
                "feat_nchg": int(c["nchg"]),
                "feat_dtdt": float(c["dtdt"]),
                "feat_dctc": float(c["dctc"]),
                "feat_ov_count": int(c["ov_count"]),
                "feat_s_ov": float(c["s_ov"]),
                "feat_rank": int(c["rank"]),
                "feat_n_rows": int(c["n_rows"]),
                **ac_feats,
                **coh_feats,
                "ref_split": ref_split,
                "ref_source_corpus": ref_source_corpus,
                "ref_source_sub": ref_source_sub,
                "ref_domain": ref_domain,
                "ref_entity_free": ref_entity_free,
                **m_info,
                "ref_is_unseen_in_outer_train": unseen_outer,
                "ref_is_scored_distractor": bool(scored_d),
                "ref_solo_delta_gold_hits": delta_hits,
                "ref_solo_is_fa": solo_is_fa,
                "ref_solo_delta_cer_errs": delta_errs,
                "ref_solo_damages_base": damages_base,
                "ref_y_primary": y_primary,
                "ref_y_strict_gain": y_strict_gain,
                "ref_y_fa_neg": y_fa_neg
            })

        if (i_u + 1) % 400 == 0:
            print(f"processed {i_u + 1}/{len(utt_order)} utts ({time.time() - t_start:.1f}s)", flush=True)

    df_cand = pd.DataFrame(cand_rows)
    df_utt = pd.DataFrame(utt_rows)
    validate_no_feature_leakage(df_cand)
    validate_no_feature_leakage(df_utt)

    os.makedirs(a.out_dir, exist_ok=True)
    cand_path = os.path.join(a.out_dir, "canonical_candidates.parquet")
    utt_path = os.path.join(a.out_dir, "utterance_index.parquet")
    schema_path = os.path.join(a.out_dir, "canonical_schema.json")

    tmp_c = f"{cand_path}.{os.getpid()}.tmp"
    df_cand.to_parquet(tmp_c, index=False)
    os.replace(tmp_c, cand_path)

    tmp_u = f"{utt_path}.{os.getpid()}.tmp"
    df_utt.to_parquet(tmp_u, index=False)
    os.replace(tmp_u, utt_path)

    id_cols = [c for c in df_cand.columns if c.startswith("id_")]
    feat_cols = [c for c in df_cand.columns if c.startswith("feat_")]
    ref_cols = [c for c in df_cand.columns if c.startswith("ref_")]

    schema = {
        "version": "m3a_canonical_v1",
        "margin_frames": int(a.margin),
        "inputs": {
            "rich_trace_path": a.rich_trace,
            "rich_trace_sha256": sha256_file(a.rich_trace),
            "manifest_path": a.manifest,
            "manifest_sha256": sha256_file(a.manifest),
            "utterances_sha256": sha256_file(ann_path),
            "bias_lists_sha256": sha256_file(lists_path)
        },
        "outputs": {
            "canonical_candidates_parquet": {"path": cand_path, "sha256": sha256_file(cand_path), "rows": int(len(df_cand)), "cols": int(len(df_cand.columns))},
            "utterance_index_parquet": {"path": utt_path, "sha256": sha256_file(utt_path), "rows": int(len(df_utt)), "cols": int(len(df_utt.columns))}
        },
        "prohibited_inference_columns": {
            "id_cols": id_cols,
            "ref_cols": ref_cols,
            "note": "Only feat_* columns are permitted at inference/scoring time; zero split, source_corpus, domain, entity_free, utt_id, wav, or sample_rate features allowed."
        },
        "columns": {
            "id_cols": id_cols,
            "feat_cols": feat_cols,
            "ref_cols": ref_cols,
            "utterance_index_cols": list(df_utt.columns),
            "dtypes": {c: str(t) for c, t in df_cand.dtypes.items()}
        },
        "edge_case_counts": edge_counts,
        "elapsed_s": round(time.time() - t_start, 2)
    }
    atomic_write_bytes(schema_path, (json.dumps(schema, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    print(f"built canonical dataset in {time.time() - t_start:.1f}s: cand_rows={len(df_cand)} feat_cols={len(feat_cols)} v5_hits={edge_counts['v5_official_gold_hits']} real_hits={edge_counts['v5_official_real_gold_hits']} fa={edge_counts['v5_official_fa']}/{edge_counts['total_official_distractor_slots']}")


if __name__ == "__main__":
    main()
