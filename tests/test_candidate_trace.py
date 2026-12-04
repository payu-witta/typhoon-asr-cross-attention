import json
import os
import sys
import tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "boosting"))
sys.path.insert(0, os.path.join(ROOT, "research/reproduction"))

import extract_candidate_trace as ert
from asr.kws import Tokenizer
from asr.pipeline import Booster, DEFAULT
from asr.verify import Verifier


class DummyScorer:
    def logliks(self, enc, texts):
        return [-float(len(t)) for t in texts]


def _make_tok(tmp_dir):
    import sentencepiece as spm
    txt = os.path.join(tmp_dir, "train.txt")
    with open(txt, "w", encoding="utf-8") as f:
        for _ in range(10):
            f.write("สมชาย ไป ตลาด บางกระปิ John Warorot คลองเตย\n")
    pref = os.path.join(tmp_dir, "sp")
    spm.SentencePieceTrainer.train(
        input=txt, model_prefix=pref, vocab_size=60, model_type="bpe",
        character_coverage=1.0, hard_vocab_limit=False, minloglevel=2
    )
    return Tokenizer(model_file=pref + ".model")


def test_load_manifest_enforces_sha256():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "ids.txt")
        with open(p, "w", encoding="utf-8") as f:
            f.write("u-1\nu-2\n")
        h = ert.sha256_file(p)
        ids, got = ert.load_manifest(p, h)
        assert ids == ["u-1", "u-2"] and got == h
        raised = False
        try:
            ert.load_manifest(p, "0" * 64)
        except ValueError as ex:
            raised = "sha256 mismatch" in str(ex)
        assert raised


def test_trace_resolve_matches_verify_resolve():
    cands = [
        {"idx": 0, "keyword": "A", "p": 0.90, "t0": 2, "t1": 6},
        {"idx": 1, "keyword": "B", "p": 0.80, "t0": 4, "t1": 8},
        {"idx": 2, "keyword": "C", "p": 0.70, "t0": 10, "t1": 12},
        {"idx": 3, "keyword": "D", "p": 0.25, "t0": 14, "t1": 16}
    ]
    per_cand, boosted = ert.trace_resolve(cands, theta=0.6, theta_latin=0.3)
    assert [b["keyword"] for b in boosted] == ["A", "C"]
    assert per_cand[0]["survived_resolve"] and per_cand[0]["resolve_blocker"] is None
    assert not per_cand[1]["survived_resolve"] and per_cand[1]["resolve_blocker"]["keyword"] == "A"
    assert per_cand[2]["survived_resolve"] and per_cand[2]["resolve_blocker"] is None
    assert not per_cand[3]["passed_threshold"] and per_cand[3]["resolve_blocker"] is None


def test_eval_utterance_rich_matches_booster_boost():
    with tempfile.TemporaryDirectory() as d:
        tok = _make_tok(d)
        v_path = os.path.join(ROOT, "boosting", "verifiers", "typhoon-asr-edge.json")
        verifier = Verifier(v_path)
        cfg = dict(DEFAULT, aliases=None)
        booster = Booster(cfg, tok, alias_fn=None, verifier=verifier, scorer=DummyScorer())

        T = 20
        V1 = tok.blank + 1
        lp = np.full((T, V1), -8.0, dtype=np.float32)
        lp[:, tok.blank] = -0.1
        ids = tok.sp.encode("สมชาย ไป ตลาด")
        for idx, pid in enumerate(ids[:6]):
            t = 2 + idx * 2
            lp[t, pid] = -0.05
            lp[t, tok.blank] = -5.0
        ctc_text = tok.detok([pc for _, pc in tok.greedy_frames(lp)])
        base = ctc_text
        kws = ["สมชาย", "ตลาด", "ไม่มีในคลิป", "@@@"]

        b_out = booster.boost(lp, ctc_text, base, kws, enc=np.zeros((T, 8), dtype=np.float32), base=base)
        r_out = ert.eval_utterance_rich(booster, lp, ctc_text, base, base, kws, np.zeros((T, 8), dtype=np.float32), "u-test", "bias@50")

        assert r_out["text"] == b_out["text"]
        assert r_out["base"] == b_out["base"]
        assert r_out["boosted"] == b_out["boosted"]
        assert len(r_out["spots"]) == len(kws)
        assert r_out["spots"][-1]["gate"] == "uncompiled"
        for le in r_out["loose_eval"]:
            assert len(le["features_55"]) == 55
            assert abs(1.0 / (1.0 + np.exp(-le["raw_logit"])) - le["p"]) < 1e-12
        json.dumps(r_out, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    test_load_manifest_enforces_sha256()
    test_trace_resolve_matches_verify_resolve()
    test_eval_utterance_rich_matches_booster_boost()
    print("test_candidate_trace: 3/3 passed")
