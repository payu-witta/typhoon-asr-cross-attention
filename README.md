# Typhoon ASR Cross-Attention

**Acoustic-Keyword Span Cross-Attention Verification for Real Thai Speech Keyword Boosting**

This repository is a research fork of [Typhoon ASR Edge](https://arxiv.org/abs/2611.39339) (Typhoon, SCB DataX, 2026) investigating why offline 33M-parameter decode-time keyword boosting underperforms on real Thai speech relative to synthetic speech, and introducing a lightweight **549K-parameter neural span cross-attention verifier** (`SpanCrossAttentionVerifier`) that operates directly on frozen pre-CTC encoder representations.

All upstream model code, inference utilities, normalization tools, bundled hypotheses, and Apache-2.0 licensing are preserved intact. See [UPSTREAM_README.md](UPSTREAM_README.md) for the original Typhoon ASR Edge documentation.

---

> **TL;DR:** Our acoustic–keyword cross-attention approach improves Typhoon ASR Edge’s entity recall on real Thai speech from **78.59% to 87.02%**, with fewer false alarms under grouped cross-validation.

---

## Key Takeaways (Two-Minute Summary)

1. **Clean Baseline Reproduction & Context-Pooling Diagnosis:** Independent fresh inference of offline 33M `typhoon-ai/typhoon-asr-edge` on all `2,062` utterances of `wayu-ai/thai-contextasr-bench` achieves **`89.93%` entity recall** (`2,492/2,771`, `4.783%` norm. CER, `0.0320%` P(FA)) under clean per-condition decoding, compared to `87.80%` (`2,433/2,771`, `4.851%` norm. CER) in the bundled `bias@50.jsonl`. We isolate and reproduce the exact cause to 16-digit parity: the bundled output pooled `bias@50` and `dis@50` loose candidates together inside `asr.verify.extra_features()`.
2. **Error & Bottleneck Analysis:** Under clean decoding, real Thai speech trails synthetic speech by **`15.84 pp`** (`76.73%` vs `92.57%` on `n = 933` held-out diagnostic utterances). Reference-aligned stage attribution proves that **Stage 2 verifier rejection accounts for `73.9%` (`+11.71 pp`) of the gap** (`76.0%` of all misses reach the verifier). In controlled fixed-size (`L = 51`) 2x2 factorial experiments, introducing a single temporally overlapping high-scoring unspoken rival causally drops target recall by **`14.58 pp`** (`112` vs `0` asymmetric flips).
3. **Acoustic-Keyword Cross-Attention Verification:** Rather than retraining tree models on hand-crafted summary statistics, **`SpanCrossAttentionVerifier`** (`boosting/asr/cross_attn_verifier.py`, `549K` trainable parameters, `3.74 ms/utt` single-seed CPU, `10.42 ms/utt` 3-seed CPU) attends directly between frozen FastConformer encoder frames (`enc [T, 256]`) and frozen CTC token embeddings (`W_ctc`), trained with Thai homophone, tone, vowel, and BPE-dropout perturbations (`boosting/asr/spelling_perturb.py`).
4. **Headline Exploratory Gains (Grouped 5-Fold CV & Zero-Same-Corpus Transfer):**
   - **Multi-source grouped 5-fold CV** (`G = 1,742` session/text clusters, zero leakage, `86.8%` unseen real entities, official `env-scorer`): **Calibrated Cross-Attention + NP-UCB (3-Seed)** lifts real-speech entity recall from **`78.59%`** (clean V5) and **`80.64%`** (nested-CV Platt-1D) to **`87.02%` (`382/439`, Thai `88.22%`, unseen `85.83%`)** at **matched real false alarms (`17` vs `17` Platt-1D, `-2` vs V5 `19`)**, reducing real normalized CER from `9.588%` to **`9.300%`** (`p = 0.0002`), improving low-FPR transcript `pAUC@0.001` from `0.7619` to **`0.8583`**, and recovering **`24/47` deep verifier misses** (`p_V5 < 0.10`, where all threshold/Platt baselines recover `0/47`).
   - **Bidirectional zero-same-corpus transfer** (training on one real source + synthetic and testing on a completely unseen real recording source): **V5 + Cross-Attention (3-Seed)** (5 fusion weights, zero acoustic-quality features) delivers the strongest operating-point transfer at **`83.37%` pooled** (`+4.78 pp` vs V5 `p < 0.0001`, `+3.64 pp` vs Platt-1D `p = 0.0076`, `+2.73 pp` vs Retrained GBDT `p = 0.0344`). **Calibrated Cross-Attention + NP** preserves cross-corpus ranking in both directions (`tr_pAUC = 0.8175` / `0.8713`), whereas **55-feature GBDT fusion genuinely overfits cross-corpus ranking** (`0.7688` vs `0.8137` V5, `-5.47 pp` on `real_a`, `p = 0.0254`).

> **Evidence Qualification:** All verifier training and cross-attention results are **exploratory / cross-validated** across the `2,062` utterances of `wayu-ai/thai-contextasr-bench` under strict leak-free cluster-grouped CV and bidirectional source-held-out splits. Because no untouched external real-speech holdout remains inside `thai-contextasr-bench`, formal confirmatory testing requires a fresh external real Thai benchmark (Section 7).

---

## 1. Motivation: Why Real Thai Keyword Boosting Fails

Under clean `bias@50` decoding on `wayu-ai/thai-contextasr-bench`, Typhoon ASR Edge achieves `92.07%` entity recall on synthetic utterances (`n = 1,380`) but drops to **`78.59%`** on real Thai utterances (`n = 682`). Two controlled diagnostic studies pinpoint the bottleneck:

- **Stage 2 Verifier Rejection Dominates (`73.9%` of the gap):** Evaluating reference-aligned mention windows on `933` held-out utterances (`research/analysis/stage_attribution.py`) decomposes the `+15.84 pp` synthetic-minus-real gap into **`+11.71 pp` (`73.9%`, 95% CI `[+6.12, +17.54]`) from Stage 2 verifier rejection** versus `+4.58 pp` (`28.9%`) from Stage 1 initial spotting and `-0.45 pp` from overlap/replacement stages. Overall, `76.0%` of missed entities already pass Stage 1 spotting and reach the verifier.
- **Overlapping Rivals Causally Suppress Spoken Targets (`-14.58 pp`):** In fixed-size (`L = 51`) controlled lists with identical cached acoustics (`research/analysis/rival_suppression_causal.py`), replacing an unrelated distractor with a single temporally overlapping high-scoring unspoken rival (`s_r >= -1.8`) lowers V5 target probability by `0.1742` and recall by **`14.58 pp`** (`97.14%` -> `82.55%`, `112` vs `0` asymmetric flips across `n = 768` targets). A 2x2 factorial control (`n = 678`) confirms that both temporal overlap and rival score strength are required.

![Stage attribution and causal rival suppression](assets/figures/bottleneck_and_rivals.png)

Simple decode-time rival filtering (`research/analysis/rival_filtering_ablation.py`) failed to beat 2-parameter global threshold tuning on real speech, and hand-crafted Stage 2 GBDT features discard sub-phonetic frame structure before verification. This motivated moving acoustic-keyword verification directly onto the frozen pre-CTC encoder states.

---

## 2. Method and Architecture

![SpanCrossAttentionVerifier architecture](assets/figures/architecture.png)

### Acoustic-Keyword Span Cross-Attention (`boosting/asr/cross_attn_verifier.py`)
Given a frozen 33M FastConformer encoder output `enc [T, 256]` and a CTC-spotted candidate span `[t0, t1]` for keyword `k`:

1. **Acoustic Span Branch:** Extracts padded window `[t0 - 4, t1 + 4]` (80 ms/frame), adds 3-way span role embeddings (left context, inside span, right context) and learned positional embeddings, projects `256 -> 128`, and applies a local `Conv1D(kernel=3)` residual block plus a 1-layer Transformer encoder.
2. **Keyword Token Branch:** Encodes `k` with the frozen SentencePiece BPE tokenizer (appending the top neural/rule Thai transliteration alias for Latin keywords), looks up **frozen normalized CTC classifier weights** `W_ctc[:2048, 256]`, projects `256 -> 128`, and applies a 1-layer Transformer encoder.
3. **Bidirectional Cross-Attention & Alignment Geometry:** Applies 4-head keyword-to-acoustic (`K->A`) and acoustic-to-keyword (`A->K`) cross-attention with learned attention pooling (`pk`, `pa`, 256-dim total), concatenated with **5 explicit alignment geometry scalars**: mean and minimum per-token max cosine similarity inside the span, mean in-span frame-to-keyword similarity, monotonic expected-position slope across keyword tokens (normalized per valid sample length for exact `bs=1` batch invariance), and log span-to-token length ratio. An MLP (`261 -> 64 -> 1`) outputs the cross-attention verification logit `z_CA`.
4. **Thai Spelling Perturbation Regularization (`boosting/asr/spelling_perturb.py`):** During training, positive keywords undergo Thai homophone consonant swaps (`ร/ล/ฬ`, `ศ/ษ/ซ/ส`, `ฎ/ด`, etc.), tone-mark drops/swaps, vowel-length swaps, Latin-to-Thai alias sampling, and SentencePiece BPE dropout (`alpha = 0.25`) so the scorer generalizes to unseen real entities (`86.8%` unseen across CV folds).

### List-Invariant Calibrated Fusion and Neyman-Pearson FA Control
We fuse `z_CA` (averaged over 3 independent seeds `{2026, 2027, 2028}`) with the frozen V5 logit `z_V5` in two deliberately low-degree-of-freedom forms:

- **Calibrated Cross-Attention + NP-UCB (3-Seed):** Additive log-likelihood-ratio calibration (`z' = a * z_V5 + b_0 + w^T x + w_CA * z_CA`) using 28 strictly **list-size-invariant** acoustic quality and agreement features (CTC entropy, blank ratio, confidence, span stats, zero cohort list-count features), paired with conservative Neyman-Pearson upper-confidence-bound (NP-UCB) false-alarm budget shrinkage (`B_eff = B - floor(0.5 * sqrt(B))`) selected strictly inside inner CV folds.
- **V5 + Cross-Attention (3-Seed):** A 5-parameter logistic combiner over `(z_V5, z_CA, script, interaction)` with zero acoustic-quality features, maximizing threshold portability across unseen recording channels.

**Design discipline & negative controls:**
- **Banned list-length artifact:** Early diagnostics uncovered that candidate-cohort spot count (`feat_cohort_n_spots_valid == 50 + n_gold_listed`) leaks whether an utterance is entity-free (`AUROC = 0.9929`) and collapses under `bias@0`. All cohort count features are permanently banned.
- **Encoder-level CTC adapter negative control (`EncoderContextCTCAdapter`):** Conditioning the full encoder before CTC decoding degraded entity-free CER by `+1.26 pp` on Fold 0 with negligible Stage 1 gain (`0-1/6` misses) and was stopped early.

---

## 3. Empirical Evaluation

All metrics below are computed by the official `wayu-ai/thai-contextasr-bench` scorer and `normalization.canonical.Scorer` (`kaldialign=False`, deterministic pure-Python alignment DP). Full machine-readable summaries live in [research/results/verified_summary.json](research/results/verified_summary.json).

### 3.1 Baseline Reproduction (`n = 2,062`, `2,771` Gold Mentions)

| Condition | Recall (%) | Gold Hits | Real Recall (%) | Synth Recall (%) | Norm. CER (%) | P(FA) (%) |
|---|---:|---:|---:|---:|---:|---:|
| `none` (published target) | 32.7 | - | - | - | 6.65 | - |
| `none` (clean fresh run) | 32.77 | 908 / 2,771 | - | - | 6.651 | - |
| `bias@50` (bundled JSONL) | 87.80 | 2,433 / 2,771 | - | - | 4.851 | 0.0262 (27) |
| `bias@50` (clean per-condition) | **89.93** | **2,492 / 2,771** | 78.59 (345/439) | 92.07 (2,147/2,332) | **4.783** | 0.0320 (33) |
| `bias@50` (pooled `b50+dis50` control) | 87.80 | 2,433 / 2,771 | - | - | 4.849 | 0.0262 (27) |

### 3.2 Multi-Source Grouped 5-Fold CV (`G = 1,742` Clusters, `439` Real Gold, Exploratory)

Splits (`research/splits/grouped_cv5_manifest.json`) group all recording sessions and exact-text duplicates with zero cross-fold leakage (`86.8%` of real gold mentions unseen in training folds). Single-seed SD across `{2026, 2027, 2028}` is `0.35-0.46 pp`.

| System (Official Scorer) | Real Recall (/439) | Thai Rec | Unseen Rec | Real FA (Ov / EF) | Real NormCER | `tr_pAUC@1e-3` | Deep Misses (/47) | True `dis@50` FA (/34,094) | CPU Overhead |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Typhoon V5 (Clean) | 78.59% (345) | 77.34% | 76.90% | 19 (33 / 14) | 9.588% | 0.7619 | 0 / 47 | 33 | 0 ms |
| Global Threshold Tuning | 80.41% (353) | 80.06% | 78.74% | 19 (35 / 14) | 9.523% | 0.7697 | 0 / 47 | 33 | 0 ms |
| Score Calibration (Platt-1D) | 80.64% (354) | 80.06% | 79.00% | 17 (33 / 11) | 9.492% | 0.7720 | 0 / 47 | 32 | 0.001 ms |
| List-Invariant Calibration | 80.64% (354) | 80.36% | 79.00% | 17 (27 / 9) | 9.463% | 0.7916 | 2 / 47 | 26 | 0.002 ms |
| Retrained GBDT + Acoustic QMF | 83.83% (368) | 85.20% | 82.94% | 21 (33 / 12) | 9.426% | 0.8030 | 13 / 47 | 34 | 0.027 ms |
| V5 + Cross-Attention (3-Seed) | 85.88% (377) | 87.31% | 84.78% | 18 (32 / 15) | 9.427% | 0.8430 | 20 / 47 | 37 (`27` w/ NP) | 10.42 ms |
| GBDT-55 + Cross-Attention + NP (3-Seed) | 86.10% (378) | 87.01% | 85.04% | **13** (29 / 8) | 9.314% | 0.8510 | 23 / 47 | **26** | 10.45 ms |
| **Calibrated Cross-Attention + NP (3-Seed)** | **87.02% (382)** | **88.22%** | **85.83%** | 17 (30 / 8) | **9.300%** | **0.8583** | **24 / 47** | 29 | 10.42 ms |

Paired cluster-bootstrap tests (`G = 1,742, B = 10,000, seed = 2026`): **Calibrated Cross-Attention + NP (3-Seed)** beats Typhoon V5 (Clean) by **`+8.43 pp`** (`[+5.34, +11.81]`, `p < 0.0001`, `-0.288 pp` NormCER `p = 0.0002`), Platt-1D by **`+6.38 pp`** (`[+3.19, +9.86]`, `p < 0.0001`, `0` extra real FA, `-0.191 pp` NormCER `p = 0.0012`), and Retrained GBDT + Acoustic QMF by **`+3.19 pp`** (`[+0.90, +5.67]`, `p = 0.0080`, `-4` real FA).

![Grouped 5-fold CV recall vs FA frontier and deep-miss recovery](assets/figures/cv5_recall_fa_frontier.png)

### 3.3 Bidirectional Zero-Same-Corpus Transfer (`real_a <-> real_c`, Exploratory)

To stress-test generalization under recording-source shift, we train every model strictly on one real corpus plus synthetic speech (`dir1`: `real_c + synth_b -> real_a`, `256` gold, and `dir2`: `real_a + synth_b -> real_c`, `183` gold) with zero same-corpus real utterances in training or inner calibration:

| System (Zero Same-Corpus Training) | Dir1 `real_a` Rec (FA) | Dir1 `tr_pAUC` | Dir2 `real_c` Rec (FA) | Dir2 `tr_pAUC` | Pooled `real_682` Rec (FA) | Real NormCER |
|---|---:|---:|---:|---:|---:|---:|
| Typhoon V5 (Clean) | 76.56% (2) | 0.8137 | 81.42% (17) | 0.7753 | 78.59% (19) | 9.588% |
| Global Threshold Tuning | 79.69% (2) | 0.8227 | 79.23% (15) | 0.7564 | 79.50% (17) | 9.493% |
| Score Calibration (Platt-1D) | 78.91% (1) | 0.8231 | 80.87% (15) | 0.7814 | 79.73% (16) | 9.497% |
| Retrained GBDT + Acoustic QMF | 80.08% (3) | 0.8229 | 81.42% (18) | 0.7667 | 80.64% (21) | 9.403% |
| **V5 + Cross-Attention (3-Seed)** | 78.12% (5) | 0.8086 | **90.71% (15)** | 0.8622 | **83.37% (20)** | 9.520% |
| **Calibrated Cross-Attention + NP (3-Seed)** | 75.78% (1) | **0.8175** | 89.07% (16) | 0.8713 | 81.32% (17) | 9.442% |
| GBDT-55 + Cross-Attention + NP (3-Seed) | 74.22% (2) | 0.7688 | 90.71% (17) | **0.8760** | 81.09% (19) | 9.421% |

![Bidirectional cross-corpus dissociation](assets/figures/cross_corpus_dissociation.png)

**Scientific insight from cross-corpus dissociation:**
- **5-weight V5 + Cross-Attention (3-Seed)** transfers its operating point cleanly across unseen corpora (`+4.78 pp` vs V5 `p < 0.0001`, `+3.64 pp` vs Platt-1D `p = 0.0076`, `+2.73 pp` vs Retrained GBDT `p = 0.0344`).
- **Calibrated Cross-Attention + NP (3-Seed)** preserves strong **ranking** in both directions (`dir1` `0.8175` vs `0.8137` V5, matched-FA `FA<=5: 209/256` at `4` FA, `dir2` `0.8713`), losing `dir1` operating recall solely because calibrating a 1D threshold on entity-free-heavy `real_c` shifts the `real_a` cutoff overly conservative (`1` FA).
- **GBDT-55 + Cross-Attention** genuinely overfits `dir1` ranking (`tr_pAUC = 0.7688`, `-5.47 pp` vs Global Threshold Tuning, `p = 0.0254`), and **pure Stage 2 Retrained GBDT** stalls on `real_c` (`+0.00 pp` vs V5). Low-degree-of-freedom parametric fusion over neural cross-attention scores is substantially more domain-robust than refitting high-capacity trees.

---

## 4. Repository Structure (Upstream vs Our Contributions)

| Path | Origin | Description |
|---|---|---|
| `boosting/asr/engines.py`, `tdt_score.py` | Upstream + minimal patch | Minimal fp32 CUDA placement support (`12` lines touched total) |
| `boosting/asr/cross_attn_verifier.py` | **New (Ours)** | `SpanCrossAttentionVerifier` (549K params), `EncoderContextCTCAdapter` (negative control), CTC weight loader |
| `boosting/asr/spelling_perturb.py` | **New (Ours)** | Thai homophone/tone/vowel, BPE-dropout, and confusable-negative perturbation engine |
| `research/reproduction/` | **New (Ours)** | Clean fresh inference (`reproduce_contextasr.py`), candidate trace extraction, pooling divergence diagnosis |
| `research/analysis/` | **New (Ours)** | Stage attribution, 2x2 causal rival suppression, rival filtering ablation, 5-shot cross-domain calibration |
| `research/cross_attention/` | **New (Ours)** | Canonical candidate builder, scale-invariant OOF evaluator, baselines, GBDT retraining, LLR calibration, multi-seed cross-attention training and cross-corpus evaluation |
| `research/splits/` | **New (Ours)** | Immutable leak-free split manifests (`grouped_cv5_manifest.json`, `source_splits.json`, `diagnostic_split_manifest.json`) |
| `research/results/` | **New (Ours)** | Consolidated verified metrics (`verified_summary.json`) and deterministic figure generator (`generate_figures.py`) |
| `assets/figures/` | **New (Ours)** | Publication figures generated directly from `verified_summary.json` |
| `tests/` | Upstream + **New (Ours)** | Upstream tests preserved plus unit tests for cross-attention batch invariance, stage attribution, causal controls, and OOF evaluation |
| `inference/`, `normalization/`, `eval/`, `results/`, `scripts/` | Upstream (Untouched) | Original Typhoon ASR Edge release artifacts (see [UPSTREAM_README.md](UPSTREAM_README.md)) |

---

## 5. Quick Start and Reproducibility

Run all unit tests (no model download required for core tests):

```bash
# Core cross-attention verifier, batch invariance, and spelling perturbations
python tests/test_cross_attn_verifier.py

# Upstream normalization & verifier tests + stage attribution tests
PYTHONPATH=.:normalization pytest -q tests/test_verifier.py tests/test_normalization.py tests/test_stage_attribution.py tests/test_pooling_divergence.py

# OOF evaluator, NP-UCB budget, and feature-leakage guard tests
python tests/test_cross_attention_eval.py

# Regenerate all figures from verified_summary.json
python research/results/generate_figures.py
```

For full end-to-end reproduction (caching acoustics from `wayu-ai/thai-contextasr-bench`, reproducing clean `bias@50`, running bottleneck analyses, and training/evaluating the 3-seed `SpanCrossAttentionVerifier` ensembles), follow [research/README.md](research/README.md).

---

## 6. Limitations and Future Work

**Known limitations:**
- **Exploratory status:** All `2,062` utterances of `wayu-ai/thai-contextasr-bench` were used for grouped CV and source-held-out evaluation. No untouched confirmatory test set remains inside that benchmark.
- **Stage 1 spotting ceiling:** Neither Stage 2 retraining nor span cross-attention recovers entities rejected before Stage 2 (`0/22` `spot_gate_rejected` real misses).
- **Sparse false alarms:** With `~34k` real `bias@50` distractor slots, empirical FA reduction (`17` vs `19` V5, `29` vs `33` `dis@50`) is positive, but formally proving `<= +0.010 pp` noninferiority at 80% power requires `~150k-250k` fresh real distractor slots.
- **Single-corpus threshold calibration & numeric precision:** Calibrating 28 acoustic-quality weights on one homogeneous corpus shifts the 1D operating threshold conservatively on an unseen recording channel (`real_c -> real_a`), even while ranking stays strong. On GPU, masked-attention fp32 reductions showed `2.43e-5` `bs=1` vs `bs=25` variance on one seed (CPU `bs=1` vs `bs=25` passes `<= 2.38e-6` across all 3 seeds with zero decision flips).

**Recommended next step (External Confirmatory Evaluation):**
- Construct an independent, contamination-audited real Thai evaluation and multi-source training benchmark: `1,200-1,500` entity-annotated `bias@50` evaluation utterances (`>= 40` speakers, `>= 3` recording sources), `3,000-5,000` transcript-only `dis@50` utterances (`150k-250k` distractor slots, zero entity annotation needed), and `1,500-2,500` multi-source training utterances spanning `>= 4-6` distinct recording channels.
- Freeze **Calibrated Cross-Attention + NP (3-Seed)** and **V5 + Cross-Attention + NP (3-Seed)** as co-primary candidates and evaluate exactly once against clean V5, Platt-1D, and Retrained GBDT + Acoustic QMF under the official scorer.

---

## 7. Attribution, License, and Citation

This work builds directly upon **Typhoon ASR Edge** (`typhoon-ai/typhoon-asr-edge`) and `wayu-ai/thai-contextasr-bench` by the Typhoon team at SCB DataX. Code remains under **Apache-2.0** (see [LICENSE](LICENSE)). Model weights remain under CC-BY-SA-4.0 on Hugging Face.

If you use the upstream model or benchmark, please cite the original Typhoon ASR Edge report:

```bibtex
@misc{typhoonasredge2026,
  title         = {Typhoon ASR Edge: A 33M-Parameter Thai Speech Recognition Model with Decode-Time Keyword Boosting},
  author        = {Sirichotedumrong, Warit and Na-Thalang, Adisai and Wani, Shah Faisal and Samutsin, Tanawin and Sripaisarnmongkol, Sittipong},
  year          = {2026},
  eprint        = {2611.39339},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2611.39339}
}
```
