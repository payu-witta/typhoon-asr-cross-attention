# Typhoon Keyword Boosting, Python reference implementation

Decode-time keyword boosting for a hybrid TDT + CTC FastConformer (Typhoon ASR Edge). Given a keyword list, the
pipeline (1) searches the CTC posteriors for each listed keyword, (2) verifies every candidate by re-scoring the
edited sentence under both heads with a gradient-boosted classifier, and (3) writes the accepted keywords into the
transcript. Section 4 of the technical report describes the three stages; this directory is the implementation the
report's Tables 7 and 8 were produced with (run on GPU there, CPU here).

```
pip install -r requirements.txt
cd boosting
python -m asr.pipeline clip.wav --keywords "ต้นสรชัย,Khlong Toei"
python -m asr.pipeline clip.wav --keywords-file names.txt --json          # candidates, scores and spans
TYPHOON_ASR_MODEL=typhoon-ai/typhoon-asr-edge-streaming python -m asr.pipeline clip.wav --mode 0.96s --keywords ...
```

The model (`typhoon-ai/typhoon-asr-edge` by default), its verifier (`verifiers/<model>.json`, or
`keyword_boosting/verifier_v5.json` of the model repo) and the transliterator weights
(`keyword_boosting/translit_nn.pt` of the model repo) are fetched from the Hugging Face Hub on first use.
`TYPHOON_ASR_MODEL` may also be a local `.nemo`; then set `TYPHOON_VERIFIER` and `TRANSLIT_NN` to local files.

| file | stage |
|---|---|
| `asr/engines.py` | the acoustic model: one encoder pass, TDT head (base text, beam 8 rescored with the CTC head), CTC log-posteriors |
| `asr/kws.py` | search: keyword pieces aligned on the CTC posteriors, gates on the average and the lowest piece score |
| `asr/translit.py`, `asr/translit_nn.py` | Thai spellings of Latin-script keywords (rule-based and a character-level transliterator) |
| `asr/verify.py` | verification: 55 features (likelihood changes under both heads, cross-script similarity, span and list context), gradient-boosted trees, thresholds, overlap resolution |
| `asr/xsim.py` | cross-script similarity of the replaced span and the keyword (sound keys over both scripts) |
| `asr/fusion.py` | replacement: frame span to characters through the greedy CTC string, Levenshtein alignment to the base text, boundary snapping; loop guard and CTC region fusion for the base text |
| `asr/tdt_score.py` | whole-sentence log-likelihood under the transducer head |
| `asr/pipeline.py` | the configurations (V2 fixed gates, V4 35-feature verifier, V5 released) and the command line |
| `verifiers/` | the released verifiers for typhoon-asr-edge (θ 0.6 Thai / 0.3 Latin), typhoon-asr-edge-streaming (0.6 / 0.2) and typhoon-asr-realtime with a CTC head (0.4 / 0.2) |

Search parameters: at most 6 frames per piece, one skipped character at a penalty of −5, gates s ≥ −3 and
m_min + 0.05 K ≥ −11. The verifier is fitted on an internal banking-domain benchmark; it never saw
thai-contextasr-bench. For a CPU inference engine with the same stages see the Rust engine linked from the top-level
README.
