from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import os
import random
import re
import sys

MISS_STAGES = ("M_base_damaged", "M_ambiguous", "M_spotting", "M_verifier", "M_overlap", "M_replacement")
LAT_RE = re.compile(r"[A-Za-z]")


def default_scorer_dir() -> str:
    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    pat = os.path.join(hf_home, "hub", "datasets--wayu-ai--thai-contextasr-bench", "snapshots")
    if os.path.isdir(pat):
        snaps = sorted(os.listdir(pat))
        if snaps:
            cand = os.path.join(pat, snaps[-1], "scorer")
            if os.path.isdir(cand):
                return cand
    raise FileNotFoundError("cannot locate wayu-ai/thai-contextasr-bench scorer/, pass --scorer-dir")


def load_scorer_fns(scorer_dir: str | None = None):
    sd = scorer_dir or default_scorer_dir()
    if sd not in sys.path:
        sys.path.insert(0, sd)
    from norm import despace, normalize
    from tok import token_str, tokenize
    return normalize, despace, tokenize, token_str


def load_jsonl(path: str) -> list[dict]:
    opn = gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")
    with opn as f:
        return [json.loads(line) for line in f if line.strip()]


def load_manifest(path: str, expected_sha256: str | None = None) -> list[str]:
    raw = open(path, "rb").read()
    got = hashlib.sha256(raw).hexdigest()
    if expected_sha256 and got != expected_sha256:
        raise ValueError(f"manifest SHA-256 mismatch for {path}: got {got}, expected {expected_sha256}")
    return [line.strip() for line in raw.decode("utf-8").splitlines() if line.strip()]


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


def overlaps_window(t0: int, t1: int, win: tuple[int, int], margin: int) -> bool:
    return t0 <= win[1] + margin and t1 >= win[0] - margin


def classify_single_candidate(kw: str, spots_by_kw: dict[str, list[dict]], loose_by_kw: dict[str, list[dict]], boosted_kws: set[str], win: tuple[int, int] | None, margin: int) -> tuple[str, str | None]:
    loose_cands = loose_by_kw.get(kw, [])
    if not loose_cands:
        return "M_spotting", "M_spotting_no_loose"
    if win is None:
        return "M_ambiguous", None
    in_win = [c for c in loose_cands if overlaps_window(int(c["t0"]), int(c["t1"]), win, margin)]
    if not in_win:
        return "M_spotting", "M_spotting_wrong_span"
    passed = [c for c in in_win if c.get("passed_threshold")]
    if not passed:
        return "M_verifier", None
    survived = [c for c in passed if c.get("survived_resolve")]
    if not survived:
        return "M_overlap", None
    if any(c.get("in_boosted") or (kw in boosted_kws) for c in survived):
        return "M_replacement", None
    return "M_overlap", None


def attribute_utterance(utt: dict, list_row: dict | None, trace_row: dict, normalize, despace, tokenize, token_str, margin: int = 5) -> list[dict]:
    entities = utt.get("entities", [])
    if not entities:
        return []
    hyp_str = despace(token_str(tokenize(normalize(trace_row.get("text") or ""))))
    base_str = despace(token_str(tokenize(normalize(trace_row.get("base") or ""))))
    gold_listed = (list_row or {}).get("gold_listed") or {}
    entries = (list_row or {}).get("entries") or []
    entry_set = set(entries)

    ctc_cf = extract_ctc_char_frames(trace_row)
    ctc_str = "".join(ch for ch, _ in ctc_cf)
    ctc_frames = [fr for _, fr in ctc_cf]
    align_map = char_align(utt["text"], ctc_str) if ctc_cf else []
    ref_spans = locate_entity_spans(utt["text"], entities)

    spots_by_kw = {}
    for sp in trace_row.get("spots", []):
        spots_by_kw.setdefault(sp["keyword"], []).append(sp)
    loose_by_kw = {}
    for lc in trace_row.get("loose_eval", []):
        loose_by_kw.setdefault(lc["keyword"], []).append(lc)
    boosted_kws = {b["keyword"] for b in trace_row.get("boosted", [])}

    kw_counts = {}
    for e in entities:
        kw = gold_listed.get(e["span_text"])
        if kw:
            kw_counts[kw] = kw_counts.get(kw, 0) + 1

    norm_entries = [(ent, token_str(tokenize(normalize(ent)))) for ent in entries]
    out = []
    for idx, e in enumerate(entities):
        nf = norm_forms(e, normalize, tokenize, token_str)
        nf_set = set(nf)
        final_hit = any(f in hyp_str for f in nf)
        base_hit = any(f in base_str for f in nf)
        kw = gold_listed.get(e["span_text"])
        win = mention_frame_window(ref_spans[idx], align_map, ctc_frames, utt["text"], ctc_str) if ctc_cf else None

        is_latin = bool(LAT_RE.search(kw or (e.get("form_latin") or e["span_text"])))
        meta = {
            "utt_id": utt["utt_id"],
            "split": utt["split"],
            "domain": utt.get("domain"),
            "source_prefix": utt["utt_id"].split("-", 1)[0],
            "mention_idx": idx,
            "span_text": e["span_text"],
            "kw": kw,
            "is_latin": is_latin,
            "char_len": len((kw or e["span_text"]).replace(" ", "")),
            "base_hit": base_hit,
            "final_hit": final_hit
        }

        if final_hit:
            if kw and kw in boosted_kws:
                sub = "H_via_boost"
            elif base_hit:
                sub = "H_via_base_only"
            else:
                sub = "H_via_other_rewrite"
            out.append({**meta, "category": "H_final", "sub_category": sub})
            continue

        if base_hit:
            out.append({**meta, "category": "M_base_damaged", "sub_category": None})
            continue

        if not kw or kw not in entry_set:
            out.append({**meta, "category": "M_ambiguous", "sub_category": "missing_gold_listed"})
            continue

        matching_entries = [ent for ent, nent in norm_entries if nent in nf_set]
        distinct_matching = list(dict.fromkeys(matching_entries))
        if len(distinct_matching) > 1:
            stages = {classify_single_candidate(ent, spots_by_kw, loose_by_kw, boosted_kws, win, margin) for ent in distinct_matching}
            if len(stages) > 1:
                out.append({**meta, "category": "M_ambiguous", "sub_category": "conflicting_matching_entries"})
                continue

        if kw_counts.get(kw, 0) > 1 and loose_by_kw.get(kw):
            other_wins = [
                mention_frame_window(ref_spans[j], align_map, ctc_frames, utt["text"], ctc_str) if ctc_cf else None
                for j, e2 in enumerate(entities)
                if j != idx and gold_listed.get(e2["span_text"]) == kw
            ]
            if win is None or any(ow is None for ow in other_wins):
                out.append({**meta, "category": "M_ambiguous", "sub_category": "repeated_kw_unaligned"})
                continue
            for lc in loose_by_kw.get(kw, []):
                if overlaps_window(int(lc["t0"]), int(lc["t1"]), win, margin) and any(overlaps_window(int(lc["t0"]), int(lc["t1"]), ow, margin) for ow in other_wins):
                    out.append({**meta, "category": "M_ambiguous", "sub_category": "repeated_kw_overlapping_window"})
                    break
            else:
                cat, sub = classify_single_candidate(kw, spots_by_kw, loose_by_kw, boosted_kws, win, margin)
                out.append({**meta, "category": cat, "sub_category": sub})
            continue

        cat, sub = classify_single_candidate(kw, spots_by_kw, loose_by_kw, boosted_kws, win, margin)
        out.append({**meta, "category": cat, "sub_category": sub})
    return out


def summarize_records(records: list[dict]) -> dict:
    n = len(records)
    h_final = sum(1 for r in records if r["category"] == "H_final")
    h_sub = {k: sum(1 for r in records if r["category"] == "H_final" and r["sub_category"] == k) for k in ("H_via_boost", "H_via_base_only", "H_via_other_rewrite")}
    m_counts = {k: sum(1 for r in records if r["category"] == k) for k in MISS_STAGES}
    m_sp_no_loose = sum(1 for r in records if r["sub_category"] == "M_spotting_no_loose")
    m_sp_wrong_span = sum(1 for r in records if r["sub_category"] == "M_spotting_wrong_span")
    if h_final + sum(m_counts.values()) != n:
        raise AssertionError("accounting identity failed")
    rates = {k: (m_counts[k] / n if n else 0.0) for k in MISS_STAGES}
    return {
        "n_gold": n,
        "H_final": h_final,
        "recall": (h_final / n if n else 0.0),
        "H_sub": h_sub,
        "M": m_counts,
        "M_spotting_no_loose": m_sp_no_loose,
        "M_spotting_wrong_span": m_sp_wrong_span,
        "rates": rates
    }


def compute_rq3_metrics(records: list[dict]) -> dict:
    by_split = {sp: summarize_records([r for r in records if r["split"] == sp]) for sp in ("real", "synth")}
    overall = summarize_records(records)
    real, synth = by_split["real"], by_split["synth"]
    delta_gap = synth["recall"] - real["recall"]
    c_k = {k: real["rates"][k] - synth["rates"][k] for k in MISS_STAGES}
    if abs(sum(c_k.values()) - delta_gap) > 1e-12:
        raise AssertionError(f"gap decomposition failed: {sum(c_k.values())} vs {delta_gap}")

    d_rq3 = c_k["M_spotting"] - 0.5 * delta_gap
    n_r, n_s = real["n_gold"], synth["n_gold"]
    r_sp_r_high = (real["M"]["M_spotting"] + real["M"]["M_ambiguous"]) / n_r if n_r else 0.0
    r_sp_s_low = synth["rates"]["M_spotting"]
    r_sp_r_low = real["rates"]["M_spotting"]
    r_sp_s_high = (synth["M"]["M_spotting"] + synth["M"]["M_ambiguous"]) / n_s if n_s else 0.0
    d_amb_high = (r_sp_r_high - r_sp_s_low) - 0.5 * delta_gap
    d_amb_low = (r_sp_r_low - r_sp_s_high) - 0.5 * delta_gap

    r_nl_r = real["M_spotting_no_loose"] / n_r if n_r else 0.0
    r_nl_s = synth["M_spotting_no_loose"] / n_s if n_s else 0.0
    c_sp_no_loose = r_nl_r - r_nl_s
    d_no_loose = c_sp_no_loose - 0.5 * delta_gap

    return {
        "overall": overall,
        "real": real,
        "synth": synth,
        "delta_gap": delta_gap,
        "C_k": c_k,
        "D_RQ3": d_rq3,
        "D_RQ3_amb_low": d_amb_low,
        "D_RQ3_amb_high": d_amb_high,
        "C_spotting_no_loose": c_sp_no_loose,
        "D_RQ3_no_loose_only": d_no_loose
    }


def stratified_bootstrap(records: list[dict], utts: list[dict] | None = None, n_draws: int = 10000, seed: int = 2026) -> dict:
    by_utt = {"real": {}, "synth": {}}
    if utts is not None:
        for u in utts:
            by_utt[u["split"]][u["utt_id"]] = []
    for r in records:
        by_utt[r["split"]].setdefault(r["utt_id"], []).append(r)

    real_utts = list(by_utt["real"].values())
    synth_utts = list(by_utt["synth"].values())

    def agg_utts(utt_groups):
        n = sum(len(g) for g in utt_groups)
        h = sum(1 for g in utt_groups for r in g if r["category"] == "H_final")
        mc = {k: sum(1 for g in utt_groups for r in g if r["category"] == k) for k in MISS_STAGES}
        nl = sum(1 for g in utt_groups for r in g if r["sub_category"] == "M_spotting_no_loose")
        return n, h, mc, nl

    rng = random.Random(seed)
    gaps, ds, d_nls = [], [], []
    c_ks = {k: [] for k in MISS_STAGES}
    valid_draws = 0
    for _ in range(n_draws):
        sr = [real_utts[rng.randrange(len(real_utts))] for _ in real_utts]
        ss = [synth_utts[rng.randrange(len(synth_utts))] for _ in synth_utts]
        nr, hr, mcr, nlr = agg_utts(sr)
        ns, hs, mcs, nls = agg_utts(ss)
        if nr == 0 or ns == 0:
            continue
        valid_draws += 1
        gap = (hs / ns) - (hr / nr)
        gaps.append(gap)
        for k in MISS_STAGES:
            c_ks[k].append((mcr[k] / nr) - (mcs[k] / ns))
        c_sp = c_ks["M_spotting"][-1]
        ds.append(c_sp - 0.5 * gap)
        d_nls.append(((nlr / nr) - (nls / ns)) - 0.5 * gap)

    def ci95(vals):
        s = sorted(vals)
        return [s[int(0.025 * len(s))], s[int(0.975 * len(s))]]

    return {
        "n_draws": n_draws,
        "valid_draws": valid_draws,
        "n_utts_real": len(real_utts),
        "n_utts_synth": len(synth_utts),
        "seed": seed,
        "delta_gap_ci95": ci95(gaps),
        "C_k_ci95": {k: ci95(c_ks[k]) for k in MISS_STAGES},
        "C_spotting_ci95": ci95(c_ks["M_spotting"]),
        "D_RQ3_ci95": ci95(ds),
        "D_RQ3_no_loose_only_ci95": ci95(d_nls)
    }


def subgroup_breakdown(records: list[dict]) -> dict:
    def bucket_len(k: int) -> str:
        if k <= 4:
            return "1-4"
        if k <= 8:
            return "5-8"
        if k <= 14:
            return "9-14"
        return "15+"

    groups = {
        "script": lambda r: "latin" if r["is_latin"] else "thai",
        "length": lambda r: bucket_len(r["char_len"]),
        "source_prefix": lambda r: r["source_prefix"],
        "domain": lambda r: str(r["domain"])
    }
    out = {}
    for gname, fn in groups.items():
        buckets = {}
        for r in records:
            buckets.setdefault(fn(r), []).append(r)
        out[gname] = {k: summarize_records(v) for k, v in sorted(buckets.items())}
    return out


def rq3_verdict(pt: dict, ci: dict) -> str:
    if pt["delta_gap"] <= 0:
        return "unsupported_nonpositive_gap"
    if pt["D_RQ3_amb_low"] <= 0 <= pt["D_RQ3_amb_high"]:
        return "inconclusive_ambiguous_bounds_straddle_zero"
    if ci["D_RQ3_ci95"][0] > 0 and ci["delta_gap_ci95"][0] > 0:
        return "supported"
    if ci["D_RQ3_ci95"][1] < 0:
        return "evidence_against"
    return "unresolved_insufficient_precision"


def run_attribution(utts: list[dict], list_map: dict[str, dict], trace_map: dict[str, dict], normalize, despace, tokenize, token_str, margin: int = 5, n_draws: int = 10000, seed: int = 2026) -> dict:
    records = []
    for u in utts:
        uid = u["utt_id"]
        if uid not in trace_map:
            raise KeyError(f"missing trace row for {uid}")
        records.extend(attribute_utterance(u, list_map.get(uid), trace_map[uid], normalize, despace, tokenize, token_str, margin))
    pt = compute_rq3_metrics(records)
    ci = stratified_bootstrap(records, utts=utts, n_draws=n_draws, seed=seed)
    ci_eb = stratified_bootstrap(records, utts=None, n_draws=n_draws, seed=seed)
    return {
        "point": pt,
        "bootstrap": ci,
        "bootstrap_entity_bearing_only": ci_eb,
        "verdict": rq3_verdict(pt, ci),
        "subgroups": subgroup_breakdown(records),
        "records": records
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--lists", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--ids-manifest", required=True)
    ap.add_argument("--expected-manifest-sha256", default=None)
    ap.add_argument("--condition", default="bias@50")
    ap.add_argument("--scorer-dir", default=None)
    ap.add_argument("--margin", type=int, default=5)
    ap.add_argument("--n-draws", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", required=True)
    ap.add_argument("--records-out", default=None)
    args = ap.parse_args(argv)

    normalize, despace, tokenize, token_str = load_scorer_fns(args.scorer_dir)
    ids = load_manifest(args.ids_manifest, args.expected_manifest_sha256)
    id_set = set(ids)

    utts = [u for u in load_jsonl(args.annotations) if u["utt_id"] in id_set]
    list_map = {r["utt_id"]: r for r in load_jsonl(args.lists) if r["utt_id"] in id_set and r["condition"] == args.condition}
    trace_map = {r["utt_id"]: r for r in load_jsonl(args.trace) if r["utt_id"] in id_set and r["condition"] == args.condition}

    res = run_attribution(utts, list_map, trace_map, normalize, despace, tokenize, token_str, args.margin, args.n_draws, args.seed)
    summary = {k: res[k] for k in ("verdict", "point", "bootstrap", "bootstrap_entity_bearing_only", "subgroups")}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    if args.records_out:
        with open(args.records_out, "w", encoding="utf-8") as f:
            for r in res["records"]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"verdict": res["verdict"], "delta_gap": res["point"]["delta_gap"], "D_RQ3": res["point"]["D_RQ3"], "D_RQ3_ci95": res["bootstrap"]["D_RQ3_ci95"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
