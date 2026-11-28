"""Keyword-splice verifier: CTC spotter evidence + whole-sentence second opinions.

A spotter candidate that passes loose gates (τ ≥ −3, floor ≥ −11) is spliced alone into the
base text; the change in whole-sentence log-likelihood under the TDT head (dtdt) and the CTC
head (dctc) joins the spotter's own numbers in features(). Two verifiers exist, both fitted on
an internal keyword-boosting benchmark (banking domain, synthetic speech):
  v4  gradient-boosted trees over features() + asr.xsim (35 features)
  v5  the same plus 20 span-and-list-context features (extra_features(), 55 in all) -- the released verifiers
      (verifiers/<model>.json, 300 trees, fitted on the internal banking benchmark)
Both are plain JSON read by this module alone (no pickle, no scikit-learn at run time).
Accepted candidates are resolved by probability over overlapping frame spans.
"""
from __future__ import annotations
import json, os, re
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))


def default_path(kind: str = "v5") -> str:
    """The verifier of the selected model: boosting/verifiers/<model>.json (shipped for typhoon-asr-edge,
    typhoon-asr-edge-streaming and typhoon-asr-realtime-ctc); for another model, the file next to it on the Hub
    (keyword_boosting/verifier_<kind>.json) or $TYPHOON_VERIFIER."""
    if os.environ.get("TYPHOON_VERIFIER"):
        return os.environ["TYPHOON_VERIFIER"]
    from asr.engines import model_tag, hub_file
    local = os.path.join(os.path.dirname(_HERE), "verifiers", f"{model_tag()}.json")
    if os.path.exists(local):
        return local
    p = hub_file(f"keyword_boosting/verifier_{kind}.json")
    if p is None:
        raise FileNotFoundError(f"no verifier for {model_tag()}: set TYPHOON_VERIFIER")
    return p


LOOSE_TAU, LOOSE_FLOOR, FLOOR_PER_CHAR = -3.0, -11.0, 0.05
_LAT = re.compile(r"[A-Za-z]")


def features(s: float, m: float, K: int, lat: bool, dtdt: float, dctc: float, changed: bool, nchg: int) -> list[float]:
    """nchg: character edit distance between the base text and the text with this keyword spliced in."""
    K = max(1, K); fl = m + FLOOR_PER_CHAR * K; L = float(lat); c = max(1, nchg)
    x = [s, fl, min(K, 30), max(0, 6 - K), dtdt / K, dctc / K, dtdt, dctc, float(changed),
         min(nchg, 40), nchg / K, dtdt / c, dctc / c]
    return x + [L] + [L * v for v in x]          # script-specific slopes


N_FEATURES = 27


def loose_ok(s: float | None, m: float | None, K: int) -> bool:
    return s is not None and s >= LOOSE_TAU and m + FLOOR_PER_CHAR * K >= LOOSE_FLOOR


class Trees:
    """Binary gradient-boosted trees (sklearn HistGradientBoosting exported as plain arrays):
    raw score = baseline + Σ leaf values; p = sigmoid(raw). A sample goes left when
    x[feature] <= threshold (NaN goes where the training data's missing values went)."""

    def __init__(self, d: dict):
        self.baseline = float(d["baseline"])
        self.trees = [{k: np.asarray(v) for k, v in t.items()} for t in d["trees"]]

    def raw(self, X: np.ndarray) -> np.ndarray:
        out = np.full(len(X), self.baseline)
        for t in self.trees:
            feat, thr, left, right, leaf, val, miss = (t["feat"], t["thr"], t["left"], t["right"], t["leaf"], t["value"], t["miss_left"])
            for i, x in enumerate(X):
                n = 0
                while not leaf[n]:
                    v = x[feat[n]]
                    n = (left[n] if miss[n] else right[n]) if np.isnan(v) else (left[n] if v <= thr[n] else right[n])
                out[i] += val[n]
        return out


class Verifier:
    def __init__(self, path: str | None = None, kind: str = "v5"):
        path = path or default_path(kind)
        d = json.load(open(path))
        self.kind = d.get("kind", "v3")
        if self.kind in ("v4", "v5"):
            self.model = Trees(d)
            self.n_features = int(d["n_features"])
        else:
            self.mu, self.sd = np.array(d["mu"]), np.array(d["sd"])
            self.w, self.b = np.array(d["w"]), d["b"]
            self.n_features = len(self.w)
        self.theta = d.get("theta", 0.5)
        self.theta_latin = d.get("theta_latin", self.theta)     # v3: 0.5 Thai / 0.3 Latin; v4: 0.4 / 0.3 (dev halves)

    def prob(self, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if X.shape[1] != self.n_features:
            raise ValueError(f"verifier expects {self.n_features} features, got {X.shape[1]}")
        if self.kind in ("v4", "v5"):
            return 1 / (1 + np.exp(-self.model.raw(X)))
        X = (X - self.mu) / self.sd
        return 1 / (1 + np.exp(-(X @ self.w + self.b)))


def resolve(cands: list[dict], theta: float, theta_latin: float | None = None) -> list[dict]:
    """cands: [{keyword, p, t0, t1}] -> accepted, non-overlapping, highest p first."""
    th = lambda c: theta_latin if (theta_latin is not None and _LAT.search(c["keyword"])) else theta
    taken = []
    for c in sorted((c for c in cands if c["p"] >= th(c)), key=lambda c: -c["p"]):
        if all(c["t1"] < t["t0"] or c["t0"] > t["t1"] for t in taken):
            taken.append(c)
    return sorted(taken, key=lambda c: c["t0"])


N_EXTRA = 20
_DIG = re.compile(r"[0-9]")


def extra_features(tok, lp: np.ndarray, emit, base: str, ctc_text: str, rows: list[dict]) -> list[list[float]]:
    """The 20 v5 features of every candidate in `rows` ({k, s, m, K, t0, t1, nchg}), computed over the candidates of
    the list being applied (in-list competition depends on which keywords are in the list)."""
    from rapidfuzz import fuzz
    from asr.xsim import norm
    T = lp.shape[0]
    am = lp.argmax(1); mx = lp.max(1)
    blank = am == tok.blank
    nb = norm(base)
    ctc = norm("".join(pc for _, pc in emit).replace("\u2581", " ")) if emit else norm(ctc_text)
    ss = sorted(r["s"] for r in rows)
    out = []
    for r in rows:
        t0, t1 = max(0, r["t0"]), min(T - 1, r["t1"]); n = t1 - t0 + 1
        sp = slice(t0, t1 + 1)
        k = r["k"]; nk = norm(k); K = max(1, r["K"])
        ov = [o for o in rows if o is not r and not (o["t1"] < t0 or o["t0"] > t1)]
        s_ov = max((o["s"] for o in ov), default=-20.0)
        rank = len(rows) - ss.index(r["s"])
        pieces = tok.sp.encode(k.replace(" ", ""), out_type=str)
        out.append([
            n, n / K,
            float(mx[sp].mean()), float(mx[sp].min()),
            float(blank[sp].mean()),
            float((~blank[sp]).sum()) / K,
            len(ov), s_ov, r["s"] - s_ov, rank, len(rows),
            len(nk), len(pieces), len(k.split()),
            len(_DIG.findall(k)) / max(1, len(nk)), len(_LAT.findall(k)) / max(1, len(nk)),
            fuzz.partial_ratio(nk, nb) / 100 if nk and nb else 0.0,
            fuzz.partial_ratio(nk, ctc) / 100 if nk and ctc else 0.0,
            r.get("nchg", 0) / max(1, len(nk)),
            r["m"] - r["s"],
        ])
    return out
