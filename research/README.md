# Reproduction Guide (`research/`)

This guide documents the end-to-end commands to reproduce every stage of our study on `wayu-ai/thai-contextasr-bench` using offline 33M `typhoon-ai/typhoon-asr-edge`.

## Environment Setup

We separate **inference/training** (`env-infer`) from **official scoring** (`env-scorer`) so official metrics use deterministic pure-Python alignment (`kaldialign=False`), matching upstream bundled score tables to `0.00e+00`.

- **Inference / training environment (`env-infer`):** Python 3.12, PyTorch with CUDA (tested on `torch 2.15.0+cu132`, `nemo-toolkit 3.0.0`, `scikit-learn 1.9.1`, `scipy 1.18.1`, `pandas`, `pyarrow`, `soundfile`, `rapidfuzz`, `huggingface-hub`).
- **Official scorer environment (`env-scorer`):** Python 3.12 with `numpy`, `editdistance`, `rapidfuzz`, `soundfile`, `huggingface-hub`, `pytest`, and `khammoon-segmenter` (`kaldialign` intentionally omitted).
- **Path configuration (`research/paths.py`):** All working caches and intermediate artifacts default to `.work/` inside the repository and can be redirected with environment variables:
  ```bash
  export HF_HOME=/path/to/hf-cache
  export TYPHOON_WORK_DIR=/path/to/work-dir
  export TYPHOON_SCORER_PYTHON=/path/to/env-scorer/bin/python
  export OMP_NUM_THREADS=1
  ```

## Stage 1: Baseline Reproduction and Context-Pooling Diagnosis

1. Run clean per-condition fresh inference (`none`, `bias@50`) and cache frozen encoder outputs (`enc [T, 256]`) and CTC log-posteriors (`lp [T, 2049]`):
   ```bash
   python research/reproduction/reproduce_contextasr.py \
     --device cuda --batch-size 1 --conditions none,bias@50 \
     --cache-dir "$TYPHOON_WORK_DIR/acoustics" \
     --out-dir "$TYPHOON_WORK_DIR/artifacts/repro_hyps"
   ```
2. Extract candidate-level traces (including 55-feature vectors, spans, and V5 probabilities) with 100% decode parity:
   ```bash
   python research/reproduction/extract_candidate_trace.py \
     --cache-dir "$TYPHOON_WORK_DIR/acoustics" \
     --ref-hyps-dir "$TYPHOON_WORK_DIR/artifacts/repro_hyps/hyps" \
     --out-jsonl "$TYPHOON_WORK_DIR/artifacts/rich_trace_bias50.jsonl"
   ```
3. Diagnose bundled vs clean hypothesis divergence stage by stage:
   ```bash
   python research/reproduction/diagnose_pooling_divergence.py --help
   ```

## Stage 2: Error Attribution and Causal Bottleneck Analysis

Uses the clean diagnostic split manifests under `research/splits/diagnostic_*.txt`:

- **Synthetic-to-real stage attribution (`73.9%` Stage 2 verifier rejection):**
  ```bash
  python research/analysis/stage_attribution.py --help
  ```
- **Controlled `L = 51` 2x2 factorial overlapping-rival causal experiment (`-14.58 pp` suppression):**
  ```bash
  python research/analysis/rival_suppression_causal.py --help
  ```
- **Decode-time rival-filtering ablation & 5-shot cross-domain calibration:**
  ```bash
  python research/analysis/rival_filtering_ablation.py --help
  python research/analysis/fewshot_calibration.py --help
  ```

## Stage 3: Acoustic-Keyword Cross-Attention Verification and Baselines

Uses the immutable cluster-grouped 5-fold CV manifest (`research/splits/grouped_cv5_manifest.json`, `G = 1,742` clusters, zero session/text overlap) and disjoint source manifest (`research/splits/source_splits.json`):

1. Build the leakage-free canonical candidate dataset (`9,240` candidates, strictly separating inference `feat_*` columns from reference `ref_*` columns and excluding banned list-count artifacts):
   ```bash
   python research/cross_attention/build_candidate_dataset.py
   ```
2. Run nested-CV baselines (`Typhoon V5`, `Global Threshold Tuning`, `Score Calibration (Platt-1D)`):
   ```bash
   python research/cross_attention/run_baselines.py
   ```
3. Run Stage 2 zero-neural comparators (`Retrained GBDT + Acoustic QMF` and `List-Invariant Calibration`):
   ```bash
   python research/cross_attention/gbdt_retraining.py --steps A0,A1,A2,A3,A2_v2
   ```
4. Train `SpanCrossAttentionVerifier` (`549K` params) across grouped 5-fold CV and bidirectional source-held-out splits (3 independent seeds `{2026, 2027, 2028}`, ~22 min total on a single RTX 4060 8 GB GPU):
   ```bash
   python research/cross_attention/train_span_verifier.py --seed 2026 --epochs 16
   python research/cross_attention/train_span_verifier.py --src-inner-only
   python research/cross_attention/train_multiseed.py
   ```
5. Evaluate calibrated fusion, NP-UCB FA control, 3-seed ensembling, bidirectional cross-corpus transfer, and secondary lists (`bias@0`, `dis@50`):
   ```bash
   python research/cross_attention/eval_single_seed.py
   python research/cross_attention/fusion_and_stress.py
   python research/cross_attention/eval_multiseed_transfer.py
   ```

## Stage 4: Verified Metrics and Figures

All verified official `env-scorer` results are consolidated in `research/results/verified_summary.json`. Regenerate all four figures in `assets/figures/`:

```bash
python research/results/generate_figures.py
```

## Internal-to-Publication Naming Map

For direct traceability between script identifiers in `research/cross_attention/` and publication names in the main `README.md`:

| Publication Name | Script / Summary Key |
|---|---|
| Typhoon V5 (Clean) | `v5_clean` |
| Global Threshold Tuning | `global_2p` |
| Score Calibration (Platt-1D) | `platt_1d` |
| List-Invariant Calibration | `B3_inv_lowfpr` |
| Retrained GBDT + Acoustic QMF | `A2_inlist_hnm_hgb_f55_qmf` / `A2_np_ucb_hgb_f55_qmf` |
| V5 + Cross-Attention (3-Seed) | `v5_plus_c2_ens3` / `v5_plus_c2_src_ens3` |
| GBDT-55 + Cross-Attention + NP (3-Seed) | `gbdt55_plus_c2_np_ens3` / `gbdt55_plus_c2_np_src_ens3` |
| Calibrated Cross-Attention + NP (3-Seed) | `B3_inv_plus_c2_np_ens3` / `B3_inv_plus_c2_np_src_ens3` |
