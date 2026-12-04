import os
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CA_DIR = os.path.join(ROOT, "research", "cross_attention")
for p in (ROOT, os.path.join(ROOT, "boosting"), CA_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import condition_calibration as cc
import evaluate_oof as ev
import fusion_and_stress as fs
import gbdt_common as gc


def test_pauc_scale_invariance():
    df1 = pd.DataFrame({
        "id_utt_id": [f"u{i}" for i in range(6)],
        "score_oof": [3.0, 1.5, 0.5, 0.2, -0.5, -2.0],
        "ref_is_in_win": [True, True, False, False, False, False],
        "ref_is_scored_distractor": [False, False, True, True, True, True],
        "ref_matched_mention_idx": [0, 0, -1, -1, -1, -1]
    })
    df2 = df1.copy()
    df2["score_oof"] = df1["score_oof"] * 5.0 + 10.0
    _, p1 = ev.candidate_ranking_curve(df1, total_gold=2, total_dist_slots=10)
    _, p2 = ev.candidate_ranking_curve(df2, total_gold=2, total_dist_slots=10)
    assert abs(p1["pauc@0.001"] - p2["pauc@0.001"]) < 1e-9
    assert p1["pauc@0.001"] > 0.99


def test_banned_list_count_feature_excluded():
    df = pd.DataFrame({
        "feat_v5_00": [0.1],
        "feat_v5_p": [0.5],
        "feat_cohort_n_spots_valid": [51.0],
        "feat_qmf_ctc_ent_mean": [0.2],
        "ref_is_gold": [1]
    })
    cols = gc.get_fext_cols(df)
    assert "feat_cohort_n_spots_valid" not in cols
    assert "feat_v5_p" not in cols
    assert "ref_is_gold" not in cols
    assert "feat_v5_00" in cols and "feat_qmf_ctc_ent_mean" in cols


def test_np_shrink_budget_monotonic():
    r1, o1 = fs.np_shrink_budget(19, 33, scale=0.5)
    assert r1 == 17 and o1 == 31
    assert fs.np_shrink_budget(0, 0, scale=0.5) == (0, 0)


def test_additive_llr_fit_and_predict():
    rng = np.random.default_rng(42)
    n = 120
    X = rng.normal(size=(n, 4))
    z = rng.normal(size=n)
    y = ((z + 0.8 * X[:, 0]) > 0.0).astype(int)
    w = np.ones(n, dtype=np.float64)
    mdl = fs.fit_additive_llr(z, X, y, w, reg_b=2.0)
    preds = fs.predict_additive_llr(mdl, z, X)
    assert preds.shape == (n,) and np.isfinite(preds).all()
    assert np.mean((preds > 0) == (y == 1)) > 0.80


def test_condition_calibration_imports_and_sigmoid():
    out = cc.sigmoid(np.array([-100.0, 0.0, 100.0]))
    assert np.isfinite(out).all() and abs(float(out[1]) - 0.5) < 1e-9


if __name__ == "__main__":
    test_pauc_scale_invariance()
    test_banned_list_count_feature_excluded()
    test_np_shrink_budget_monotonic()
    test_additive_llr_fit_and_predict()
    test_condition_calibration_imports_and_sigmoid()
    print("test_cross_attention_eval: 5/5 passed")
