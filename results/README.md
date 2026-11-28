# Results

Every number in the report's result tables can be re-scored from the files here. `tables/README.md` holds the
rebuilt tables and `tables/all_scores.json` the same numbers as JSON; `scores/` holds the per-file scores.

## hyps/

One file per benchmark and system, exactly the outputs the tables were computed from.

| directory | benchmark | format |
|---|---|---|
| `gigaspeech2-typhoon/` | typhoon-ai/gigaspeech2-typhoon test, 1,000 utterances | `{"id", "ref", "hyp"}` per line |
| `tvspeech/` | typhoon-ai/TVSpeech, 570 utterances | same |
| `lotusdis-{lav123,con123,jbl,bt3m,bt10m}/` | nectec/LOTUSDIS test, 5,516 turns per microphone | same |
| `contextasr/<system>/<condition>.jsonl` | wayu-ai/thai-contextasr-bench, 2,062 utterances | `{"utt_id", "condition", "text"}` (the benchmark scorer's format) |

Systems are named after their public model or service; the suffix gives the decoding setting (look-ahead, number
format, prompt route). Typhoon ASR Edge and Typhoon ASR Edge Streaming outputs in `gigaspeech2-typhoon/`, `tvspeech/`
and `lotusdis-*/` are greedy TDT decodes; the `*-keyword-boosting` outputs in `contextasr/` come from the Python
reference in `boosting/` (beam-8 base text, verifier v5). Nemotron-3.5-Transcribe is decoded with its Thai context
prompt plus a fixed list of 50 unrelated Thai words that anchors the output language. `manifest.json` lists every file
with its utterance count and checksum.

## Re-scoring

```
python scripts/score_all.py                 # raw and norm. CER of every file -> scores/hyps_scores.json
python eval/score_contextasr.py results/hyps/contextasr/typhoon-asr-edge-keyword-boosting   # benchmark scorer
python scripts/make_tables.py               # -> tables/
```
