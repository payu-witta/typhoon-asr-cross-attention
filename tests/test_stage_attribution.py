import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research/analysis"))
import stage_attribution as rq3  # noqa: E402


def norm_id(s: str) -> str:
    return s.lower()


def tok_id(s: str) -> list[str]:
    return [c for c in s if not c.isspace()]


def tok_str(ts: list[str]) -> str:
    return "".join(ts)


def desp_id(s: str) -> str:
    return "".join(s.split())


def make_utt(uid, split, text, entities, domain=None):
    return {"utt_id": uid, "split": split, "domain": domain, "text": text, "entities": entities}


def make_ent(span_text, form_th=None, form_latin=None, alts=None):
    return {"span_text": span_text, "form_th": form_th or span_text, "form_latin": form_latin, "form_th_alt": alts or []}


def test_every_attribution_category_and_accounting():
    utts = [
        make_utt("a-1", "real", "hello alpha beta gamma delta", [
            make_ent("alpha"),
            make_ent("beta"),
            make_ent("gamma"),
            make_ent("delta")
        ]),
        make_utt("a-2", "real", "word eps zeta", [
            make_ent("eps"),
            make_ent("zeta")
        ]),
        make_utt("b-1", "synth", "test eta theta iota kappa", [
            make_ent("eta"),
            make_ent("theta"),
            make_ent("iota"),
            make_ent("kappa")
        ]),
        make_utt("b-2", "synth", "repeat rep and rep end", [
            make_ent("rep"),
            make_ent("rep")
        ])
    ]
    lists = {
        "a-1": {"utt_id": "a-1", "condition": "bias@50", "entries": ["alpha", "beta", "gamma", "delta"], "gold_listed": {"alpha": "alpha", "beta": "beta", "gamma": "gamma", "delta": "delta"}},
        "a-2": {"utt_id": "a-2", "condition": "bias@50", "entries": ["eps"], "gold_listed": {"eps": "eps"}},
        "b-1": {"utt_id": "b-1", "condition": "bias@50", "entries": ["eta", "theta", "iota", "kappa"], "gold_listed": {"eta": "eta", "theta": "theta", "iota": "iota", "kappa": "kappa"}},
        "b-2": {"utt_id": "b-2", "condition": "bias@50", "entries": ["rep"], "gold_listed": {"rep": "rep"}}
    }
    cf_a1 = [(c, i) for i, c in enumerate(utts[0]["text"])]
    cf_a2 = [(c, i) for i, c in enumerate(utts[1]["text"])]
    cf_b1 = [(c, i) for i, c in enumerate(utts[2]["text"])]
    cf_b2 = [(c, i) for i, c in enumerate(utts[3]["text"])]

    traces = {
        "a-1": {
            "utt_id": "a-1", "condition": "bias@50",
            "ctc_char_frames": cf_a1,
            "base": "hello xx beta xx delta",
            "text": "hello alpha beta gamma xx",
            "spots": [],
            "loose_eval": [],
            "boosted": [{"keyword": "alpha", "score": 0.9, "t0": 6, "t1": 10}]
        },
        "a-2": {
            "utt_id": "a-2", "condition": "bias@50",
            "ctc_char_frames": cf_a2,
            "base": "word xx yy",
            "text": "word xx yy",
            "spots": [{"keyword": "eps", "gate": "loose", "t0": 25, "t1": 28}],
            "loose_eval": [{"keyword": "eps", "t0": 25, "t1": 28, "passed_threshold": True, "survived_resolve": True, "in_boosted": False}],
            "boosted": []
        },
        "b-1": {
            "utt_id": "b-1", "condition": "bias@50",
            "ctc_char_frames": cf_b1,
            "base": "test xx yy zz ww",
            "text": "test xx yy zz ww",
            "spots": [{"keyword": "eta", "gate": "rejected", "t0": 5, "t1": 7}],
            "loose_eval": [
                {"keyword": "theta", "t0": 9, "t1": 13, "passed_threshold": False, "survived_resolve": False, "in_boosted": False},
                {"keyword": "iota", "t0": 15, "t1": 18, "passed_threshold": True, "survived_resolve": False, "in_boosted": False},
                {"keyword": "kappa", "t0": 20, "t1": 24, "passed_threshold": True, "survived_resolve": True, "in_boosted": True}
            ],
            "boosted": [{"keyword": "kappa", "score": 0.95, "t0": 20, "t1": 24}]
        },
        "b-2": {
            "utt_id": "b-2", "condition": "bias@50",
            "ctc_char_frames": cf_b2,
            "base": "repeat rep and xx end",
            "text": "repeat rep and xx end",
            "spots": [],
            "loose_eval": [],
            "boosted": []
        }
    }

    res = rq3.run_attribution(utts, lists, traces, norm_id, desp_id, tok_id, tok_str, margin=5, n_draws=200, seed=2026)
    recs = {(r["utt_id"], r["mention_idx"]): r for r in res["records"]}
    assert (recs[("a-1", 0)]["category"], recs[("a-1", 0)]["sub_category"]) == ("H_final", "H_via_boost")
    assert (recs[("a-1", 1)]["category"], recs[("a-1", 1)]["sub_category"]) == ("H_final", "H_via_base_only")
    assert (recs[("a-1", 2)]["category"], recs[("a-1", 2)]["sub_category"]) == ("H_final", "H_via_other_rewrite")
    assert recs[("a-1", 3)]["category"] == "M_base_damaged"
    assert (recs[("a-2", 0)]["category"], recs[("a-2", 0)]["sub_category"]) == ("M_spotting", "M_spotting_wrong_span")
    assert recs[("a-2", 1)]["category"] == "M_ambiguous"
    assert (recs[("b-1", 0)]["category"], recs[("b-1", 0)]["sub_category"]) == ("M_spotting", "M_spotting_no_loose")
    assert recs[("b-1", 1)]["category"] == "M_verifier"
    assert recs[("b-1", 2)]["category"] == "M_overlap"
    assert recs[("b-1", 3)]["category"] == "M_replacement"

    pt = res["point"]
    for sp in ("real", "synth", "overall"):
        s = pt[sp]
        assert s["H_final"] + sum(s["M"].values()) == s["n_gold"]
    assert abs(sum(pt["C_k"].values()) - pt["delta_gap"]) < 1e-12
    assert pt["D_RQ3_amb_low"] <= pt["D_RQ3"] <= pt["D_RQ3_amb_high"]


def test_repeated_entity_ambiguous_and_emit_support():
    utts = [
        make_utt("a-10", "real", "foo bar foo", [make_ent("foo"), make_ent("foo")]),
        make_utt("a-11", "real", "entity free real", []),
        make_utt("b-10", "synth", "foo bar", [make_ent("foo")]),
        make_utt("b-11", "synth", "entity free synth", [])
    ]
    lists = {
        "a-10": {"utt_id": "a-10", "condition": "bias@50", "entries": ["foo"], "gold_listed": {"foo": "foo"}},
        "a-11": {"utt_id": "a-11", "condition": "bias@50", "entries": ["other"], "gold_listed": {}},
        "b-10": {"utt_id": "b-10", "condition": "bias@50", "entries": ["foo"], "gold_listed": {"foo": "foo"}},
        "b-11": {"utt_id": "b-11", "condition": "bias@50", "entries": ["other"], "gold_listed": {}}
    }
    traces = {
        "a-10": {
            "utt_id": "a-10", "condition": "bias@50",
            "emit": [[0, "\u2581foo"], [4, "\u2581bar"], [8, "\u2581foo"]],
            "base": "xx bar yy",
            "text": "xx bar yy",
            "spots": [{"keyword": "foo", "gate": "loose", "t0": 0, "t1": 9}],
            "loose_eval": [{"keyword": "foo", "t0": 0, "t1": 9, "passed_threshold": False, "survived_resolve": False, "in_boosted": False}],
            "boosted": []
        },
        "a-11": {"utt_id": "a-11", "condition": "bias@50", "emit": [[0, "\u2581entity"]], "base": "entity free real", "text": "entity free real", "spots": [], "loose_eval": [], "boosted": []},
        "b-10": {
            "utt_id": "b-10", "condition": "bias@50",
            "emit": [[0, "\u2581foo"], [4, "\u2581bar"]],
            "base": "xx bar",
            "text": "foo bar",
            "spots": [{"keyword": "foo", "gate": "loose", "t0": 0, "t1": 2}],
            "loose_eval": [{"keyword": "foo", "t0": 0, "t1": 2, "passed_threshold": True, "survived_resolve": True, "in_boosted": True}],
            "boosted": [{"keyword": "foo", "score": 0.9, "t0": 0, "t1": 2}]
        },
        "b-11": {"utt_id": "b-11", "condition": "bias@50", "emit": [[0, "\u2581entity"]], "base": "entity free synth", "text": "entity free synth", "spots": [], "loose_eval": [], "boosted": []}
    }
    res = rq3.run_attribution(utts, lists, traces, norm_id, desp_id, tok_id, tok_str, margin=2, n_draws=100, seed=2026)
    recs = res["records"]
    assert recs[0]["category"] == "M_ambiguous" and recs[1]["category"] == "M_ambiguous"
    assert recs[2]["category"] == "H_final"
    assert res["point"]["D_RQ3_amb_low"] <= res["point"]["D_RQ3"] <= res["point"]["D_RQ3_amb_high"]
    assert res["bootstrap"]["n_utts_real"] == 2 and res["bootstrap"]["n_utts_synth"] == 2
    assert set(res["bootstrap"]["C_k_ci95"]) == set(rq3.MISS_STAGES)


def test_manifest_sha_check(tmp_path):
    p = tmp_path / "ids.txt"
    p.write_text("u1\nu2\n", encoding="utf-8")
    good = hashlib.sha256(p.read_bytes()).hexdigest()
    assert rq3.load_manifest(str(p), good) == ["u1", "u2"]
    try:
        rq3.load_manifest(str(p), "0" * 64)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_cli_with_official_scorer_and_aliases(tmp_path):
    try:
        sd = rq3.default_scorer_dir()
    except FileNotFoundError:
        return
    ann = tmp_path / "ann.jsonl"
    lst = tmp_path / "lst.jsonl"
    trc = tmp_path / "trc.jsonl"
    man = tmp_path / "ids.txt"
    out = tmp_path / "out.json"
    rec = tmp_path / "rec.jsonl"

    ann.write_text(
        json.dumps({"utt_id": "a-1", "split": "real", "domain": "Retail", "text": "ไป Central World กัน", "entities": [{"span_text": "Central World", "form_th": "เซ็นทรัลเวิลด์", "form_latin": "Central World"}]}, ensure_ascii=False) + "\n" +
        json.dumps({"utt_id": "b-1", "split": "synth", "domain": "Retail", "text": "ซื้อที่ Lotus วันนี้", "entities": [{"span_text": "Lotus", "form_th": "โลตัส", "form_latin": "Lotus"}]}, ensure_ascii=False) + "\n",
        encoding="utf-8"
    )
    lst.write_text(
        json.dumps({"utt_id": "a-1", "condition": "bias@50", "entries": ["Central World"], "gold_listed": {"Central World": "Central World"}}, ensure_ascii=False) + "\n" +
        json.dumps({"utt_id": "b-1", "condition": "bias@50", "entries": ["Lotus"], "gold_listed": {"Lotus": "Lotus"}}, ensure_ascii=False) + "\n",
        encoding="utf-8"
    )
    trc.write_text(
        json.dumps({"utt_id": "a-1", "condition": "bias@50", "emit": [[0, "\u2581ไป"], [5, "\u2581เซ็นทรัล"], [15, "\u2581กัน"]], "base": "ไปเซ็นทรัลกัน", "text": "ไปเซ็นทรัลกัน", "spots": [{"keyword": "Central World", "via": "เซ็นทรัลเวิลด์", "gate": "rejected", "t0": -1, "t1": -1}], "loose_eval": [], "boosted": []}, ensure_ascii=False) + "\n" +
        json.dumps({"utt_id": "b-1", "condition": "bias@50", "emit": [[0, "\u2581ซื้อที่"], [6, "\u2581โลตัส"], [12, "\u2581วันนี้"]], "base": "ซื้อที่โลตัสวันนี้", "text": "ซื้อที่Lotusวันนี้", "spots": [], "loose_eval": [{"keyword": "Lotus", "t0": 6, "t1": 10, "passed_threshold": True, "survived_resolve": True, "in_boosted": True}], "boosted": [{"keyword": "Lotus", "score": 0.95, "t0": 6, "t1": 10}]}, ensure_ascii=False) + "\n",
        encoding="utf-8"
    )
    man.write_text("a-1\nb-1\n", encoding="utf-8")

    rc = rq3.main([
        "--annotations", str(ann), "--lists", str(lst), "--trace", str(trc),
        "--ids-manifest", str(man), "--scorer-dir", sd, "--n-draws", "100",
        "--out", str(out), "--records-out", str(rec)
    ])
    assert rc == 0
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["point"]["real"]["M"]["M_spotting"] == 1
    assert res["point"]["synth"]["H_final"] == 1
    assert res["verdict"] == "supported"


def test_exact_anchor_window_avoids_substitution_misalignment():
    ref = "prefix ABC tail"
    ctc_cf = [(ch, i) for i, ch in enumerate("prefixxyz uvw tail")]
    al = rq3.char_align(ref, "".join(c for c, _ in ctc_cf))
    frames = [f for _, f in ctc_cf]
    win = rq3.mention_frame_window((7, 10), al, frames, ref, "".join(c for c, _ in ctc_cf))
    assert win is not None
    assert rq3.overlaps_window(6, 8, win, margin=0)
