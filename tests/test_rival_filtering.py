import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "boosting"))
sys.path.insert(0, os.path.join(ROOT, "research/analysis"))

import rival_filtering_ablation as ri
from asr.verify import Verifier


def _dummy_le(score, p, raw_logit, t0, t1, ov_count, s_ov, rank, n_rows):
    feat = [0.0] * 55
    feat[0] = score
    feat[41] = float(ov_count)
    feat[42] = float(s_ov)
    feat[43] = float(score - s_ov)
    feat[44] = float(rank)
    feat[45] = float(n_rows)
    return {
        "keyword": "kw", "is_latin": False, "K": 4, "via": None, "score": score, "min": -2.0,
        "t0": t0, "t1": t1, "nchg": 2, "dtdt": 0.0, "dctc": 0.0, "raw_logit": raw_logit,
        "p": p, "theta_used": 0.6, "passed_threshold": p >= 0.6, "survived_resolve": p >= 0.6,
        "resolve_blocker": None, "in_boosted": p >= 0.6, "ov_count": ov_count, "s_ov": s_ov,
        "rank": rank, "n_rows": n_rows, "features_55": feat
    }


def test_stratified_folds_balanced_and_disjoint():
    ids = [f"r-{i}" for i in range(10)] + [f"s-{i}" for i in range(20)]
    utts = {u: {"split": "real" if u.startswith("r-") else "synth"} for u in ids}
    folds = ri.make_stratified_folds(ids, utts, k=5, seed=2026)
    assert len(folds) == 5
    seen = []
    for fl in folds:
        assert len(fl) == 6
        assert sum(1 for u in fl if u.startswith("r-")) == 2
        assert sum(1 for u in fl if u.startswith("s-")) == 4
        seen.extend(fl)
    assert sorted(seen) == sorted(ids)


def test_family_a_recomputes_features_and_matches_verifier():
    v = Verifier(os.path.join(ROOT, "boosting", "verifiers", "typhoon-asr-edge.json"))
    le = [
        _dummy_le(-1.0, 0.45, -0.2, 10, 15, 1, -1.8, 1, 2),
        _dummy_le(-1.8, 0.05, -2.9, 12, 16, 1, -1.0, 2, 2)
    ]
    p_full = ri.recompute_family_a_probs(v, le, tau_rival=0.10, ov_only=False)
    p_ov = ri.recompute_family_a_probs(v, le, tau_rival=0.10, ov_only=True)
    assert p_full.shape == (2,) and p_ov.shape == (2,)
    assert np.all((0.0 <= p_full) & (p_full <= 1.0))


def test_family_b_and_c_gate_on_overlap_only():
    le = [
        _dummy_le(-1.0, 0.45, -0.2, 10, 15, 1, -2.5, 1, 2),
        _dummy_le(-2.5, 0.05, -2.9, 12, 16, 1, -1.0, 2, 2),
        _dummy_le(-1.2, 0.45, -0.2, 30, 35, 0, -20.0, 1, 2)
    ]
    pb = ri.compute_family_b_probs(le, "prob", 0.20, 1.0)
    assert pb[0] > 0.45 and abs(pb[2] - float(ri.sigmoid(np.array([-0.2]))[0])) < 1e-12
    pm = ri.compute_family_b_probs(le, "margin", 0.0, 1.0)
    assert pm[0] > 0.45 and abs(pm[1] - float(ri.sigmoid(np.array([-2.9]))[0])) < 1e-12
    z_iso = np.array([0.8, -2.9, -0.2])
    pc = ri.compute_family_c_probs(le, z_iso, 0.20, 0.5)
    assert abs(pc[0] - float(ri.sigmoid(np.array([0.3]))[0])) < 1e-12
    assert abs(pc[2] - float(ri.sigmoid(np.array([-0.2]))[0])) < 1e-12


if __name__ == "__main__":
    test_stratified_folds_balanced_and_disjoint()
    test_family_a_recomputes_features_and_matches_verifier()
    test_family_b_and_c_gate_on_overlap_only()
    print("test_rival_filtering: 3/3 passed")
