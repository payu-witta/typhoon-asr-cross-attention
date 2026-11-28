"""Typhoon Keyword Boosting, Python reference: audio (+ optional keyword list) -> text, CPU only.

  python -m asr.pipeline clip.wav --keywords "ต้นสรชัย,Khlong Toei"            # typhoon-ai/typhoon-asr-edge
  TYPHOON_ASR_MODEL=typhoon-ai/typhoon-asr-edge-streaming python -m asr.pipeline clip.wav --mode 0.96s --keywords ...

Two layers:
  Pipeline  audio -> engine (encoder, TDT beam, CTC posteriors) -> Booster
  Booster   everything after the acoustic model, from the CTC posteriors and the encoder output: base text, keyword
            search, verification, replacement.

DEFAULT (v5, the released setting of the report): base text = TDT beam-8 N-best rescored with + 1.0 x CTC
log-likelihood, loop-guarded, Thai-script disagreement regions swapped for CTC greedy when CTC likelihood improves by
> 0.1 nats/char. Lattice keyword search on the CTC posteriors (Thai and Latin char-skip edges at -5, Latin -> Thai
aliases for Latin entries). Candidates passing the gates (s >= -3, lowest piece + 0.05 K >= -11) are each spliced alone
into the base text and re-scored by both heads over the whole sentence; with cross-script evidence about the span they
would replace (asr/xsim.py) and span-and-list context (asr/verify.extra_features) a gradient-boosted verifier
(verifiers/<model>.json, 55 features; thresholds 0.6 Thai / 0.3 Latin for typhoon-asr-edge) accepts them; overlaps are
resolved by probability; accepted keywords are written into the base text with boundary snapping (asr/fusion._snap).
V4 is the earlier 35-feature verifier; V2 (fixed gates, no verifier) remains for comparison.
"""
from __future__ import annotations
import argparse, json, re
import numpy as np
import soundfile as sf
from asr import engines
from asr.kws import Tokenizer, spot_keywords, splice
from asr.fusion import transplant, loop_guard, region_fusion, rescore

V1 = dict(tau=-2.0, tau_latin=-1.5, min_gap=-7.0, floor_per_char=0.05, skip_pen_latin=-5.0, max_gap=6,
          short_pen=0.75, short_len=6, base="fused", fusion_margin=0.1)
V2 = dict(V1, skip_pen_thai=-5.0, aliases="nn+rule")
V3 = dict(V2, beam=8, ctc_weight=1.0, verify=True, verifier="v3", snap=0)
V4 = dict(V3, verifier="v4", snap=2)
V5 = dict(V4, verifier="v5")
DEFAULT = V5
_LAT = re.compile(r"[A-Za-z]")


def base_name(cfg: dict) -> str | None:
    """Name of the base-text decoding of a configuration: 'beam8ctc1' for beam 8 + 1.0·CTC N-best rescoring,
    None for greedy TDT."""
    beam, w = cfg.get("beam", 1), cfg.get("ctc_weight", 0.0)
    if beam <= 1:
        return None
    return f"beam{beam}ctc{w:g}" if w > 0 else f"beam{beam}"


def make_alias_fn(kind: str | None):
    """Latin entry -> Thai-script aliases: 'rule', 'nn', or 'nn+rule' (the transliterator's top
    spellings plus the first two rule-based ones)."""
    if not kind:
        return None
    from asr.translit import aliases as rule_aliases
    if kind == "rule":
        return rule_aliases
    from asr.translit_nn import Transliterator
    T = Transliterator()
    if kind == "nn":
        return T.aliases
    return lambda e: list(dict.fromkeys(T.aliases(e) + rule_aliases(e)[:2]))


class Booster:
    """Base text + keyword biasing on one utterance's cached outputs (CTC log-posteriors, the
    engine's CTC greedy and TDT texts, the encoder output for the verifier).

    tok: asr.kws.Tokenizer; alias_fn: entry -> aliases (make_alias_fn) or None;
    verifier: asr.verify.Verifier (cfg verify=True); scorer: has logliks(enc, texts) -> list[float]
    (asr.tdt_score.TDTScorer, or a lookup in tests)."""

    def __init__(self, cfg: dict, tok: Tokenizer, alias_fn=None, verifier=None, scorer=None):
        self.cfg = dict(cfg); self.tok = tok; self.alias_fn = alias_fn
        self.verifier, self.scorer = verifier, scorer
        if self.cfg.get("verify"):
            assert verifier is not None and scorer is not None, "verify=True needs a verifier and a scorer"
            if verifier.kind in ("v4", "v5"):
                from asr.xsim import Variants
                self.variants = Variants(alias_fn)
        elif self.cfg.get("snap"):
            from asr.xsim import Variants
            self.variants = Variants(alias_fn)

    @classmethod
    def build(cls, cfg: dict, tok: Tokenizer, model=None) -> "Booster":
        """The real thing: transliterator aliases, the configured verifier, TDT scoring on `model`."""
        verifier = scorer = None
        if cfg.get("verify"):
            from asr.verify import Verifier
            from asr.tdt_score import TDTScorer
            verifier, scorer = Verifier(kind=cfg.get("verifier", "v5")), TDTScorer(model)
        return cls(cfg, tok, make_alias_fn(cfg.get("aliases")), verifier, scorer)

    def base_text(self, lp: np.ndarray, ctc_text: str, tdt_text: str | None) -> str:
        c = self.cfg
        if c.get("base") == "fused" and tdt_text is not None:
            base, _ = loop_guard(ctc_text, tdt_text)
            base, _ = region_fusion(self.tok, lp, ctc_text, base, margin=c.get("fusion_margin", 0.1))
            return base
        if c.get("base") == "tdt" and tdt_text is not None:
            return tdt_text
        return ctc_text

    def spots(self, lp: np.ndarray, keywords: list[str]) -> list[dict]:
        c = self.cfg
        return spot_keywords(self.tok, lp, keywords, max_gap=c["max_gap"], skip_pen_latin=c["skip_pen_latin"],
                             skip_pen_thai=c.get("skip_pen_thai"), alias_fn=self.alias_fn)

    def boost(self, lp: np.ndarray, ctc_text: str, tdt_text: str | None, keywords: list[str] | None,
              enc: np.ndarray | None = None, base: str | None = None) -> dict:
        """-> {text, base, ctc_text, tdt_text, boosted, candidates}. base: a precomputed base text
        (bench caches); enc: encoder output [T, D], required when verifying."""
        c = self.cfg
        lp = lp.astype(np.float32)
        base = base if base is not None else self.base_text(lp, ctc_text, tdt_text)
        out = {"text": base, "base": base, "ctc_text": ctc_text, "tdt_text": tdt_text, "boosted": [], "candidates": []}
        if not keywords:
            return out
        sp = self.spots(lp, keywords)
        emit = self.tok.greedy_frames(lp)
        if self.verifier is not None:
            out["boosted"] = self.verify(sp, lp, emit, base, enc, out["candidates"], ctc_text)
            out["text"] = transplant(self.tok, emit, out["boosted"], base, snap=c.get("snap", 0), variants=getattr(self, "variants", None))
            return out
        for s in sp:
            if s["min"] is not None:
                s["min"] += c["floor_per_char"] * len(self.tok.normalize_kw(s["keyword"].replace(" ", "")))
        r = splice(self.tok, lp, sp, {"thai": c["tau"], "latin": c.get("tau_latin", c["tau"])}, greedy_emit=emit,
                   min_gap=c["min_gap"], short_pen=c.get("short_pen", 0.0), short_len=c.get("short_len", 6))
        out["boosted"] = r["boosted"]
        out["text"] = transplant(self.tok, emit, r["boosted"], base) if base != ctc_text else r["text"]
        return out

    def verify(self, sp, lp, emit, base, enc, report: list | None = None, ctc_text: str = "") -> list[dict]:
        """Spotter candidates -> accepted keyword spans. report: if given, receives every spotted
        keyword with its spot score, alias used and verifier probability (None when it failed the
        loose gates) — for inspection / demos."""
        from asr.verify import features, loose_ok, resolve
        from rapidfuzz.distance import Levenshtein
        cands = []
        for s in sp:
            K = len(self.tok.normalize_kw(s["keyword"].replace(" ", "")))
            if loose_ok(s["score"], s["min"], K):
                e = transplant(self.tok, emit, [{"keyword": s["keyword"], "t0": s["t0"], "t1": s["t1"]}], base, snap=0)
                cands.append((s, K, e))
        if report is not None:
            ok = {id(s) for s, _, _ in cands}
            report += [{"keyword": s["keyword"], "spot": s["score"], "via": s.get("via"), "p": None,
                        "gate": "loose" if id(s) in ok else "rejected"} for s in sp]
        if not cands:
            return []
        texts = [base] + [t for t in dict.fromkeys(e for _, _, e in cands) if t != base]
        ll_t = dict(zip(texts, self.scorer.logliks(enc, texts)))
        ll_c = {t: rescore(self.tok, lp, t) * max(1, len(t.replace(" ", ""))) for t in texts}
        nchg = [Levenshtein.distance(base, e) for _, _, e in cands]
        X = [features(s["score"], s["min"], K, bool(_LAT.search(s["keyword"])), ll_t[e] - ll_t[base],
                      ll_c[e] - ll_c[base], e != base, n) for (s, K, e), n in zip(cands, nchg)]
        if self.verifier.kind in ("v4", "v5"):
            from asr import xsim
            X = [x + xsim.vector(xsim.measure(self.variants, s["keyword"], base, e, ctc_text), bool(_LAT.search(s["keyword"])), K)
                 for x, (s, K, e) in zip(X, cands)]
        if self.verifier.kind == "v5":
            from asr.verify import extra_features
            rows = [{"k": s["keyword"], "s": s["score"], "m": s["min"], "K": K, "t0": s["t0"], "t1": s["t1"], "nchg": n}
                    for (s, K, e), n in zip(cands, nchg)]
            X = [x + ex for x, ex in zip(X, extra_features(self.tok, lp, emit, base, ctc_text, rows))]
        p = self.verifier.prob(X)
        if report is not None:
            P = {id(s): float(pi) for (s, _, _), pi in zip(cands, p)}
            for r, s in zip(report[-len(sp):], sp):
                r["p"] = P.get(id(s))
        acc = resolve([{"keyword": s["keyword"], "p": float(pi), "t0": s["t0"], "t1": s["t1"]}
                       for (s, _, _), pi in zip(cands, p)],
                      self.cfg.get("theta", self.verifier.theta), self.cfg.get("theta_latin", self.verifier.theta_latin))
        return [{"keyword": a["keyword"], "score": round(a["p"], 3), "t0": a["t0"], "t1": a["t1"]} for a in acc]


class Pipeline:
    def __init__(self, cfg: dict = DEFAULT, threads: int = 1):
        self.cfg = dict(cfg)
        self.eng = engines.load(threads=threads, beam=self.cfg.get("beam", 1), ctc_weight=self.cfg.get("ctc_weight", 0.0),
                                att_context=self.cfg.get("att_context"))
        self.tok = Tokenizer()
        self.booster = Booster.build(self.cfg, self.tok, self.eng.m)

    @staticmethod
    def load_audio(path: str) -> np.ndarray:
        wav, sr = sf.read(path, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != engines.SR:
            import librosa
            wav = librosa.resample(wav, orig_sr=sr, target_sr=engines.SR, res_type="soxr_vhq")
        return wav

    def transcribe(self, wav: np.ndarray, keywords: list[str] | None = None) -> dict:
        c = self.cfg
        lp, ctc_text, tdt_text = self.eng.transcribe([wav], tdt=c.get("base") in ("tdt", "fused"), keep_enc=bool(self.booster.scorer))[0]
        enc = self.eng.last_enc[0] if self.booster.scorer else None
        return self.booster.boost(lp, ctc_text, tdt_text, keywords, enc=enc)


if __name__ == "__main__":
    MODES = {"0.96s": [130, 12], "0.48s": [70, 6], "full": [-1, -1]}
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", nargs="+"); ap.add_argument("--keywords", default="", help="comma-separated keyword list")
    ap.add_argument("--keywords-file", default=None, help="one keyword per line")
    ap.add_argument("--mode", choices=list(MODES), default=None, help="streaming checkpoint: look-ahead mode")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--v4", action="store_true", help="the earlier 35-feature verifier")
    ap.add_argument("--v2", action="store_true", help="fixed gates, greedy TDT, no verifier")
    a = ap.parse_args()
    kws = [k.strip() for k in a.keywords.split(",") if k.strip()]
    if a.keywords_file:
        kws += [l.strip() for l in open(a.keywords_file, encoding="utf-8") if l.strip()]
    cfg = dict(V2 if a.v2 else V4 if a.v4 else DEFAULT)
    if a.mode:
        cfg["att_context"] = MODES[a.mode]
    p = Pipeline(cfg=cfg, threads=a.threads)
    for f in a.audio:
        r = p.transcribe(p.load_audio(f), kws)
        print(json.dumps({"file": f, **r}, ensure_ascii=False) if a.json else f"{f}\t{r['text']}")
