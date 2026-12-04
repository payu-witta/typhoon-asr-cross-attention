import numpy as np
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "boosting"))
sys.path.insert(0, os.path.join(ROOT, "research/analysis"))

import fewshot_calibration as rq2


def test_fit_l2_logreg_converges_and_separates():
    rng = np.random.default_rng(0)
    n = 200
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.binomial(1, 0.3, size=n)
    x3 = rng.uniform(1.0, 3.0, size=n)
    x4 = rng.binomial(1, 0.4, size=n)
    x5 = x4 * rng.uniform(-2.0, 2.0, size=n)
    X = np.column_stack([np.ones(n), x1, x2, x3, x4, x5])
    y = (x1 + 0.5 * x2 - 0.3 * x4 > 0.0).astype(float)
    model = rq2.fit_l2_logreg(X, y, c_l2=1.0)
    assert model["grad_norm"] < 1e-8
    z = rq2.score_l2_logreg(X, model)
    acc = float(((z >= 0.0) == (y == 1.0)).mean())
    assert acc > 0.9


def test_make_5shot_draws_deterministic_and_disjoint():
    ids = [f"{d}-{i}" for d in rq2.DOMAINS_ALL for i in range(12)]
    utts = {u: {"domain": u.split("-")[0]} for u in ids}
    d1 = rq2.make_5shot_draws(ids, utts, n_draws=10, k_shot=5, seed=2026)
    d2 = rq2.make_5shot_draws(ids, utts, n_draws=10, k_shot=5, seed=2026)
    assert d1 == d2
    for dom in rq2.DOMAINS_ALL:
        assert len(d1[dom]) == 10
        for s in d1[dom]:
            assert len(s) == 5 and len(set(s)) == 5
            assert all(utts[u]["domain"] == dom for u in s)


def test_select_5shot_delta_fallbacks():
    trace = {
        "u0": {"loose_eval": []},
        "u1": {"loose_eval": [{"keyword": "a", "is_latin": False, "raw_logit": 1.0}]}
    }
    z_map = {"u0": np.zeros(0), "u1": np.array([1.0])}
    labs = {"u0": [], "u1": [1]}
    d0, r0 = rq2.select_5shot_delta(["u0"], trace, z_map, lambda c: rq2.Z0_THAI, labs, lambda u, d: (0, 0, 0, 0), [-1.0, 0.0, 1.0])
    assert d0 == 0.0 and r0 == "no_gold_loose"
    d1, r1 = rq2.select_5shot_delta(["u1"], trace, z_map, lambda c: rq2.Z0_THAI, labs, lambda u, d: (1, 1, 0, 0), [-1.0, 0.0, 1.0])
    assert d1 == 0.0 and r1 == "all_gold_loose_hit_and_zero_fa"


if __name__ == "__main__":
    test_fit_l2_logreg_converges_and_separates()
    test_make_5shot_draws_deterministic_and_disjoint()
    test_select_5shot_delta_fallbacks()
    print("test_fewshot_calibration: 3/3 passed")
