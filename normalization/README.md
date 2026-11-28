# Convention-fair scoring (the report's *norm.* columns)

Thai ASR systems disagree on conventions that are not errors: `สองร้อย` versus `200`, `Facebook` versus `เฟซบุ๊ก`,
`มั้ย` versus `ไหม`, `ทํางาน` (ํ + า) versus `ทำงาน`. The report scores every system twice:

- **raw**: whitespace removed on both sides, nothing else (the frozen protocol of the Typhoon ASR reports); macro CER,
  per-utterance CER uncapped.
- **norm.**: both sides mapped to one canonical form, then macro CER with per-utterance CER capped at 100 %.
  The canonical form is `fairasr` (vendored here, Apache-2.0): NFC, sara am, punctuation and zero-width characters;
  spoken Thai numbers and digits unified only when exactly one side uses digits; Latin loanwords and listed Thai
  variant spellings mapped to one Thai form (`fairasr/data/loanwords.tsv`); plus the colloquial spelling aliases of
  `aliases_spelling.tsv` (`มั้ย` → `ไหม`, `อ่ะ` → `อะ`, ...). Segmentation uses the khammoon monomorpheme segmenter.

```
pip install -r requirements.txt
python -m normalization.score results/hyps/gigaspeech2-typhoon/*.jsonl
python -m normalization.score --lotusdis results/hyps/lotusdis-*/typhoon-asr-edge.jsonl
python -m normalization.score --contextasr results/hyps/contextasr/typhoon-asr-edge-keyword-boosting/bias@50.jsonl
```

`canonical.Scorer` exposes `cer_raw(ref, hyp)` and `cer_norm(ref, hyp)` for use in other code. Scoring is
deterministic; `scripts/score_all.py` re-scores every file under `results/hyps/` and `scripts/make_tables.py` rebuilds
the tables.
