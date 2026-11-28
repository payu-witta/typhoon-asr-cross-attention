"""Build results/tables/*.md and results/tables/all_scores.json from results/scores/ (written by scripts/score_all.py
and eval/score_contextasr.py). Every number in the report's result tables is reproduced here from the files in
results/hyps/.

    python scripts/make_tables.py
"""
from __future__ import annotations
import glob, json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = {r["file"]: r for r in json.load(open(f"{ROOT}/results/scores/hyps_scores.json"))}
MICS = ["lav123", "con123", "jbl", "bt3m", "bt10m"]

OFFLINE = [  # (system, params)
    ("gemini-3.5-transcribe", "-"), ("azure-ai-speech", "-"), ("typhoon-whisper-large-v3", "1.55B"),
    ("pathumma-whisper-large-v3", "1.55B"), ("thonburian-whisper-large-v3", "1.55B"), ("whisper-large-v3", "1.55B"),
    ("thonburian-whisper-medium", "769M"), ("qwen3-asr-1.7b", "1.7B"), ("nemotron-3.5-transcribe-30b-thai-prompt", "34B"),
    ("rumble-2-flash-words", "0.5B"), ("rumble-2-flash-digits", "0.5B"), ("typhoon-asr-realtime", "115M"),
    ("typhoon-asr-edge", "33M"), ("typhoon-asr-edge-streaming-full-context", "33M"),
]
STREAMING = [  # (system, params, look-ahead)
    ("typhoon-asr-edge-streaming-0.48s", "33M", "0.48 s"), ("typhoon-asr-edge-streaming-0.96s", "33M", "0.96 s"),
    ("typhoon-asr-streaming-0.6b-0.48s", "0.6B", "0.48 s"), ("typhoon-asr-streaming-0.6b-1.0s", "0.6B", "1.0 s"),
    ("openthai2.0-asr-streaming-0.48s", "0.64B", "0.48 s"), ("openthai2.0-asr-streaming-1.0s", "0.64B", "1.0 s"),
]
LOTUS_EXTRA = [("qwen3-asr-0.6b", "0.6B")]
CTX = [  # (system, route, params)
    ("typhoon-asr-edge-keyword-boosting", "decode-time", "33M"),
    ("typhoon-asr-edge-streaming-0.96s-keyword-boosting", "decode-time", "33M"),
    ("typhoon-asr-realtime-ctc-keyword-boosting", "decode-time", "115M + CTC head"),
    ("rumble-2-flash-prompt", "prompt", "0.5B"), ("qwen3-asr-1.7b-prompt", "prompt", "1.7B"),
    ("qwen3-asr-1.7b-keyword-lora-prompt", "prompt", "1.7B"), ("nemotron-3.5-transcribe-30b-prompt", "prompt", "34B"),
    ("azure-ai-speech-phrase-list", "service", "-"), ("gemini-3.5-transcribe-custom-vocabulary", "service", "-"),
]


def cell(system, bench, key):
    r = S.get(f"results/hyps/{bench}/{system}.jsonl")
    return None if r is None else r[key]


def lotus(system, key, mics=MICS):
    v = [cell(system, f"lotusdis-{m}", key) for m in mics]
    return None if any(x is None for x in v) else sum(v) / len(v)


CLOSE = ["lav123", "con123", "jbl"]   # the close microphones reported in the report's tables


def f(x):
    return "-" if x is None else f"{x:.2f}"


def plain_row(system, raw_key="raw"):
    """raw_key: 'raw_capped' reports the uncapped raw CER except on gigaspeech2-typhoon (Gemini's one repetition loop)."""
    return [f(cell(system, "gigaspeech2-typhoon", raw_key)), f(cell(system, "gigaspeech2-typhoon", "norm")),
            f(cell(system, "tvspeech", "raw")), f(cell(system, "tvspeech", "norm")),
            f(lotus(system, "raw", CLOSE)), f(lotus(system, "norm", CLOSE)), f(lotus(system, "raw")), f(lotus(system, "norm"))]


out = {}
lines = ["# Results reproduced from results/hyps/", "",
         "Macro CER in %. **raw** = whitespace removed only, per-utterance CER uncapped (the frozen protocol of the Typhoon ASR reports);",
         "**norm.** = fairasr canonical form (numbers, loanword spellings, colloquial particles) with per-utterance CER capped at 100 %.",
         "LOTUSDIS (close mics) = mean over the lapel, conference and speakerphone channels (the report's setting); LOTUSDIS (all 5) adds the",
         "two Bluetooth channels at 3 m and 10 m (5,516 turns per channel). Gemini's raw CER on gigaspeech2-typhoon is",
         "reported capped (one repetition loop); the uncapped value is in all_scores.json.", ""]
lines += ["## Offline transcription (Table 5 of the report)", "",
          "| model | params | gigaspeech2-typhoon raw | norm. | TVSpeech raw | norm. | LOTUSDIS (close mics) raw | norm. | LOTUSDIS (all 5) raw | norm. |", "|---|---|---|---|---|---|---|---|---|---|"]
for sysname, params in OFFLINE:
    key = "raw_capped" if sysname == "gemini-3.5-transcribe" else "raw"
    row = plain_row(sysname, key)
    lines.append(f"| {sysname} | {params} | " + " | ".join(row) + " |")
    out[sysname] = {"gigaspeech2-typhoon": {"raw": cell(sysname, "gigaspeech2-typhoon", "raw"), "raw_capped": cell(sysname, "gigaspeech2-typhoon", "raw_capped"), "norm": cell(sysname, "gigaspeech2-typhoon", "norm")},
                    "tvspeech": {"raw": cell(sysname, "tvspeech", "raw"), "raw_capped": cell(sysname, "tvspeech", "raw_capped"), "norm": cell(sysname, "tvspeech", "norm")},
                    "lotusdis": {"raw": lotus(sysname, "raw"), "norm": lotus(sysname, "norm"), "close_mics_raw": lotus(sysname, "raw", CLOSE), "close_mics_norm": lotus(sysname, "norm", CLOSE),
                                 "per_microphone": {m: {"raw": cell(sysname, f"lotusdis-{m}", "raw"), "norm": cell(sysname, f"lotusdis-{m}", "norm")} for m in MICS}}}
lines += ["", "## Streaming transcription (Table 6)", "",
          "| model | params | look-ahead | gigaspeech2-typhoon raw | norm. | TVSpeech raw | norm. | LOTUSDIS (close mics) raw | norm. | LOTUSDIS (all 5) raw | norm. |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for sysname, params, la in STREAMING:
    lines.append(f"| {sysname} | {params} | {la} | " + " | ".join(plain_row(sysname)) + " |")
    out[sysname] = {"gigaspeech2-typhoon": {"raw": cell(sysname, "gigaspeech2-typhoon", "raw"), "norm": cell(sysname, "gigaspeech2-typhoon", "norm")},
                    "tvspeech": {"raw": cell(sysname, "tvspeech", "raw"), "norm": cell(sysname, "tvspeech", "norm")},
                    "lotusdis": {"raw": lotus(sysname, "raw"), "norm": lotus(sysname, "norm"), "close_mics_raw": lotus(sysname, "raw", CLOSE), "close_mics_norm": lotus(sysname, "norm", CLOSE),
                                 "per_microphone": {m: {"raw": cell(sysname, f"lotusdis-{m}", "raw"), "norm": cell(sysname, f"lotusdis-{m}", "norm")} for m in MICS}}}
lines += ["", "## LOTUSDIS per microphone (Table 11)", "",
          "| model | " + " | ".join(f"{m} raw | norm." for m in MICS) + " |", "|---|" + "---|---|" * 5]
for sysname, _ in OFFLINE + [(s, p) for s, p, _ in STREAMING] + LOTUS_EXTRA:
    v = [cell(sysname, f"lotusdis-{m}", k) for m in MICS for k in ("raw", "norm")]
    if all(x is None for x in v):
        continue
    lines.append(f"| {sysname} | " + " | ".join(f(x) for x in v) + " |")
    out.setdefault(sysname, {}).setdefault("lotusdis", {})["per_microphone"] = {m: {"raw": cell(sysname, f"lotusdis-{m}", "raw"), "norm": cell(sysname, f"lotusdis-{m}", "norm")} for m in MICS}

# contextasr: benchmark scorer + norm.
lines += ["", "## Keyword boosting on thai-contextasr-bench (Tables 7 and 8)", "",
          "CER, entity recall and P(FA) (% of unspoken distractors that appear in the transcript) from the benchmark's own scorer;",
          "norm. = canonical CER against the benchmark text. P(FA) is per condition.", "",
          "| system | route | params | none CER | norm. | recall | bias@50 CER | norm. | recall | P(FA) | bias@500 CER | recall | P(FA) | dis@50 CER | P(FA) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for sysname, route, params in CTX:
    p = f"{ROOT}/results/scores/contextasr_{sysname}.json"
    if not os.path.exists(p):
        continue
    m = json.load(open(p))
    g = lambda c, k: (None if c not in m or m[c].get(k) is None else 100 * m[c][k])
    n = lambda c: S.get(f"results/hyps/contextasr/{sysname}/{c}.jsonl", {}).get("norm")
    pct = lambda x: "-" if x is None else f"{x:.1f}"
    cells = [f(g("none", "cer")), f(n("none")), pct(g("none", "entity_recall")),
             f(g("bias@50", "cer")), f(n("bias@50")), pct(g("bias@50", "entity_recall")), f(g("bias@50", "distractor_fire_rate")),
             f(g("bias@500", "cer")), pct(g("bias@500", "entity_recall")), f(g("bias@500", "distractor_fire_rate")),
             f(g("dis@50", "cer")), f(g("dis@50", "distractor_fire_rate"))]
    lines.append(f"| {sysname} | {route} | {params} | " + " | ".join(cells) + " |")
    out[sysname] = {c: {"cer": g(c, "cer"), "entity_recall": g(c, "entity_recall"), "p_fa": g(c, "distractor_fire_rate"), "norm": n(c), "n": m[c]["n_utts"]} for c in m}
os.makedirs(f"{ROOT}/results/tables", exist_ok=True)
open(f"{ROOT}/results/tables/README.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
json.dump(out, open(f"{ROOT}/results/tables/all_scores.json", "w"), indent=1, ensure_ascii=False)
print("\n".join(lines))
