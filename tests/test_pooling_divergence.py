import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research/reproduction"))
import diagnose_pooling_divergence as dd  # noqa: E402


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def test_compare_hyps_identifies_base_vs_boosting(tmp_path):
    ref = tmp_path / "ref"
    cand = tmp_path / "cand"
    ref.mkdir()
    cand.mkdir()

    write_jsonl(ref / "none.jsonl", [{"utt_id": "u1", "condition": "none", "text": "ab"}, {"utt_id": "u2", "condition": "none", "text": "cd"}])
    write_jsonl(ref / "bias@50.jsonl", [{"utt_id": "u1", "condition": "bias@50", "text": "aX"}, {"utt_id": "u2", "condition": "bias@50", "text": "cd"}])

    write_jsonl(cand / "none.jsonl", [{"utt_id": "u1", "condition": "none", "text": "ab"}, {"utt_id": "u2", "condition": "none", "text": "cd"}])
    write_jsonl(cand / "bias@50.jsonl", [{"utt_id": "u1", "condition": "bias@50", "text": "ab"}, {"utt_id": "u2", "condition": "bias@50", "text": "cd"}])

    res = dd.compare_hyps(str(ref), str(cand))
    assert res["earliest_layer"] == "keyword_boosting_post_base"
    assert res["conditions"]["none"]["diff_n"] == 0
    assert res["conditions"]["bias@50"]["diff_n"] == 1

    write_jsonl(cand / "none.jsonl", [{"utt_id": "u1", "condition": "none", "text": "zz"}, {"utt_id": "u2", "condition": "none", "text": "cd"}])
    res2 = dd.compare_hyps(str(ref), str(cand))
    assert res2["earliest_layer"] == "base_decoding_or_fusion"


def test_compare_traces_pinpoints_earliest_stage(tmp_path):
    ref_p = tmp_path / "ref_trace.jsonl"
    cand_p = tmp_path / "cand_trace.jsonl"

    write_jsonl(ref_p, [
        {"utt_id": "u1", "condition": "bias@50", "ctc_text": "c1", "tdt_text": "t1", "base": "b1", "boosted": [{"keyword": "K", "score": 0.9}], "text": "K"},
        {"utt_id": "u2", "condition": "bias@50", "ctc_text": "c2", "tdt_text": "t2", "base": "b2", "boosted": [], "text": "b2"}
    ])
    write_jsonl(cand_p, [
        {"utt_id": "u1", "condition": "bias@50", "ctc_text": "c1", "tdt_text": "t1", "base": "b1", "boosted": [], "text": "b1"},
        {"utt_id": "u2", "condition": "bias@50", "ctc_text": "c2", "tdt_text": "t2_diff", "base": "b2", "boosted": [], "text": "b2"}
    ])

    res = dd.compare_traces(str(ref_p), str(cand_p))
    assert res["earliest_stage"] == "tdt_text"
    assert res["earliest_counts"]["tdt_text"] == 1
    assert res["earliest_counts"]["boosted"] == 1
    assert res["per_stage"]["ctc_text"]["diff"] == 0


def test_compare_trace_vs_hyps(tmp_path):
    ref = tmp_path / "ref"
    ref.mkdir()
    write_jsonl(ref / "none.jsonl", [{"utt_id": "u1", "condition": "none", "text": "base1"}, {"utt_id": "u2", "condition": "none", "text": "base2"}])
    write_jsonl(ref / "bias@50.jsonl", [{"utt_id": "u1", "condition": "bias@50", "text": "boost1"}, {"utt_id": "u2", "condition": "bias@50", "text": "base2"}])

    trace_p = tmp_path / "cand_trace.jsonl"
    write_jsonl(trace_p, [
        {"utt_id": "u1", "condition": "bias@50", "base": "base1", "text": "base1"},
        {"utt_id": "u2", "condition": "bias@50", "base": "base2", "text": "base2"}
    ])

    res = dd.compare_trace_vs_hyps(str(ref), str(trace_p))
    assert res["earliest_stage"] == "post_base_text"
    assert res["summary"]["exact_match"] == 1
    assert res["summary"]["post_base_text"] == 1
