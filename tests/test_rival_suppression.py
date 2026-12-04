import os
import sys
import tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "boosting"))
sys.path.insert(0, os.path.join(ROOT, "research/analysis"))

import rival_suppression_causal as rm


def test_load_manifest_enforces_sha256():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "ids.txt")
        with open(p, "w", encoding="utf-8") as f:
            f.write("a-1\na-2\n")
        h = rm.sha256_file(p)
        ids, got = rm.load_manifest(p, h)
        assert ids == ["a-1", "a-2"] and got == h
        failed = False
        try:
            rm.load_manifest(p, "f" * 64)
        except ValueError:
            failed = True
        assert failed


def test_filter_unspoken_distractors_excludes_gold_and_ref():
    norm = lambda s: s.strip().lower()
    tok = lambda s: list(s)
    tstr = lambda ts: "".join(ts)
    desp = lambda s: s.replace(" ", "")
    entries = ["John", "Johnny", "Smith", "ตลาด", "xyz", "สมชาย"]
    gold_forms = ["john"]
    ref_str = "johnไปตลาด"
    out = rm.filter_unspoken_distractors(entries, gold_forms, ref_str, norm, desp, tok, tstr)
    assert out == ["Smith", "xyz", "สมชาย"]


def test_select_controlled_arms_fixed_49_and_disjoint():
    kw = {"keyword": "Target", "is_latin": True, "K": 6, "via": None, "score": -0.5, "min": -1.0, "t0": 10, "t1": 15, "gate": "loose"}
    pool = []
    for i in range(55):
        pool.append({"keyword": f"rej_{i:02d}", "is_latin": i % 2 == 0, "K": 4 + (i % 5), "via": None, "score": -4.0, "min": -8.0, "t0": 30 + i, "t1": 31 + i, "gate": "rejected"})
    pool.append({"keyword": "ov_hi", "is_latin": True, "K": 5, "via": None, "score": -1.1, "min": -2.0, "t0": 12, "t1": 16, "gate": "loose"})
    pool.append({"keyword": "ov_wk", "is_latin": False, "K": 5, "via": None, "score": -2.4, "min": -4.0, "t0": 11, "t1": 14, "gate": "loose"})
    pool.append({"keyword": "no_hi", "is_latin": True, "K": 5, "via": None, "score": -1.2, "min": -2.0, "t0": 1, "t1": 4, "gate": "loose"})

    arms = rm.select_controlled_arms(kw, pool, bias50_set={"rej_00"}, tau_high=-1.5, tau_weak=-2.0)
    assert arms is not None
    assert len(arms["bg49"]) == 49
    bg_kws = {r["keyword"] for r in arms["bg49"]}
    assert arms["overlap_high"]["keyword"] == "ov_hi"
    assert arms["unrelated_matched"]["keyword"] not in bg_kws
    assert arms["unrelated_matched"]["is_latin"] is True
    assert arms["nonoverlap_high"]["keyword"] == "no_hi"
    assert arms["overlap_weak"]["keyword"] == "ov_wk"


def test_utterance_cached_scorer_caches_by_text():
    calls = []

    class FakeScorer:
        def logliks(self, enc, texts):
            calls.append(list(texts))
            return [-float(len(t)) for t in texts]

    cs = rm.UtteranceCachedScorer(FakeScorer(), np.zeros((4, 4)))
    v1 = cs.logliks(None, ["a", "bb", "a"])
    v2 = cs.logliks(None, ["a", "bb", "ccc"])
    assert v1 == [-1.0, -2.0, -1.0]
    assert v2 == [-1.0, -2.0, -3.0]
    assert calls == [["a", "bb"], ["ccc"]]


if __name__ == "__main__":
    test_load_manifest_enforces_sha256()
    test_filter_unspoken_distractors_excludes_gold_and_ref()
    test_select_controlled_arms_fixed_49_and_disjoint()
    test_utterance_cached_scorer_caches_by_text()
    print("test_rival_suppression: 4/4 passed")
