# Typhoon ASR Edge

Companion repository of the technical report [*Typhoon ASR Edge: A 33M-Parameter Thai Speech Recognition Model with
Decode-Time Keyword Boosting*](https://arxiv.org/abs/2611.39339) (Typhoon, SCB DataX, 2026; arXiv:2611.39339). It holds the Python inference code, the reference
implementation of Typhoon Keyword Boosting, the convention-fair scoring code, and every system output behind the
report's result tables, so that each number can be re-scored.

- Paper: [arXiv:2611.39339](https://arxiv.org/abs/2611.39339)
- Models: [typhoon-ai/typhoon-asr-edge](https://huggingface.co/typhoon-ai/typhoon-asr-edge) (offline, 33M) and
  [typhoon-ai/typhoon-asr-edge-streaming](https://huggingface.co/typhoon-ai/typhoon-asr-edge-streaming)
  (0.96 s / 0.48 s look-ahead and full-context modes in one checkpoint), CC-BY-SA-4.0
- CPU inference engine (Rust) with the same keyword boosting: https://github.com/pongib/typhoon-asr-inference
- Keyword benchmark: [wayu-ai/thai-contextasr-bench](https://huggingface.co/datasets/wayu-ai/thai-contextasr-bench)
- Website: https://opentyphoon.ai

## Contents

| directory | what |
|---|---|
| `inference/` | `transcribe.py`: NeMo inference for both checkpoints (greedy TDT or CTC head, streaming modes) |
| `boosting/` | Typhoon Keyword Boosting in Python: search on the CTC posteriors, two-head verification, replacement; the released verifiers |
| `normalization/` | the *norm.* scoring mode: fairasr canonical form plus colloquial spelling aliases, and a CER scorer |
| `eval/` | wrapper for the thai-contextasr-bench scorer |
| `results/` | hypotheses of every system on every benchmark (`hyps/`), per-file scores (`scores/`), rebuilt tables (`tables/`) |
| `scripts/` | re-scoring and table building |

## Quick start

```
pip install -r inference/requirements.txt
python inference/transcribe.py clip.wav                                             # Typhoon ASR Edge, greedy TDT
python inference/transcribe.py --model typhoon-ai/typhoon-asr-edge-streaming --mode 0.48s clip.wav

cd boosting && pip install -r requirements.txt
python -m asr.pipeline clip.wav --keywords "ต้นสรชัย,Khlong Toei"                     # with a keyword list

pip install -r normalization/requirements.txt
python -m normalization.score results/hyps/gigaspeech2-typhoon/*.jsonl              # raw and norm. CER
```

## Headline results

Macro CER in %, raw (whitespace removed only) / norm. (canonical form, see `normalization/`; the report's tables use norm.).
LOTUSDIS is the mean over the three close microphones of the test set. Full tables with every baseline: `results/tables/README.md`.

| model | params | gigaspeech2-typhoon | TVSpeech | LOTUSDIS (close mics) |
|---|---|---|---|---|
| Typhoon ASR Edge | 33M | 7.00 / 6.63 | 8.85 / 7.38 | 34.71 / 31.58 |
| Typhoon ASR Edge Streaming, 0.96 s look-ahead | 33M | 8.01 / 7.64 | 10.36 / 8.72 | 33.23 / 30.42 |
| Typhoon ASR Edge Streaming, 0.48 s look-ahead | 33M | 8.96 / 8.61 | 11.58 / 9.84 | 34.84 / 32.12 |
| Typhoon ASR Real-time | 115M | 6.89 / 5.50 | 9.92 / 7.23 | 32.50 / 29.32 |
| Typhoon Whisper Large V3 | 1.55B | 4.69 / 4.51 | 6.32 / 4.74 | 32.76 / 26.41 |

Keyword boosting on thai-contextasr-bench (bias@50: the spoken entities plus 50 unspoken distractors); recall and P(FA) from the benchmark scorer, CER normalized as in the report:

| system | CER | entity recall | P(FA) per distractor |
|---|---|---|---|
| Typhoon ASR Edge, no list | 6.65 | 32.7 % | – |
| Typhoon ASR Edge + Typhoon Keyword Boosting | 4.85 | 87.8 % | 0.03 % |
| Gemini 3.5 Transcribe + custom vocabulary | 2.76 | 90.6 % | 0.01 % |
| Azure AI Speech + phrase list | 4.65 | 56.4 % | 0.01 % |

## Model files on the Hub

Each model repository holds the NeMo checkpoint, the tokenizer, the released keyword-boosting verifier
(`keyword_boosting/verifier_v5.json`) and the transliterator weights (`keyword_boosting/translit_nn.pt`) that
`boosting/` loads by default, reference transcripts for parity checks (`eval/`), and `training_config.json`.

## Licence and citation

Code: Apache-2.0. Model weights: CC-BY-SA-4.0 (see the model cards). `normalization/fairasr` is vendored under its own
Apache-2.0 licence; the thai-contextasr-bench scorer is downloaded from the benchmark repository at run time.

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
