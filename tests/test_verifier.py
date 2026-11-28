"""The released verifiers load and behave as gradient-boosted classifiers (no model needed)."""
import glob, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "boosting"))
from asr.verify import Verifier, features, resolve, N_FEATURES, N_EXTRA  # noqa: E402
from asr.xsim import vector  # noqa: E402


def test_released_verifiers_load():
    for p in glob.glob(f"{ROOT}/boosting/verifiers/*.json"):
        v = Verifier(p)
        assert v.kind == "v5" and v.n_features == N_FEATURES + 8 + N_EXTRA == 55, p
        assert 0 < v.theta <= 1 and 0 < v.theta_latin <= 1
        X = np.zeros((3, 55)); X[1, 0] = -0.6
        p_ = v.prob(X)
        assert p_.shape == (3,) and np.all((0 <= p_) & (p_ <= 1))


def test_feature_layout():
    x = features(-0.64, -4.57, 8, False, -5.5, -4.6, True, 2) + vector({}, False, 8)
    assert len(x) == N_FEATURES + 8


def test_resolve_keeps_best_non_overlapping():
    c = [{"keyword": "a", "p": 0.9, "t0": 1, "t1": 4}, {"keyword": "b", "p": 0.8, "t0": 3, "t1": 6}, {"keyword": "c", "p": 0.7, "t0": 8, "t1": 9}]
    acc = resolve(c, 0.6)
    assert [a["keyword"] for a in acc] == ["a", "c"]
