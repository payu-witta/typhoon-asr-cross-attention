# Results reproduced from results/hyps/

Macro CER in %. **raw** = whitespace removed only, per-utterance CER uncapped (the frozen protocol of the Typhoon ASR reports);
**norm.** = fairasr canonical form (numbers, loanword spellings, colloquial particles) with per-utterance CER capped at 100 %.
LOTUSDIS (close mics) = mean over the lapel, conference and speakerphone channels (the report's setting); LOTUSDIS (all 5) adds the
two Bluetooth channels at 3 m and 10 m (5,516 turns per channel). Gemini's raw CER on gigaspeech2-typhoon is
reported capped (one repetition loop); the uncapped value is in all_scores.json.

## Offline transcription (Table 5 of the report)

| model | params | gigaspeech2-typhoon raw | norm. | TVSpeech raw | norm. | LOTUSDIS (close mics) raw | norm. | LOTUSDIS (all 5) raw | norm. |
|---|---|---|---|---|---|---|---|---|---|
| gemini-3.5-transcribe | - | 7.30 | 4.95 | 9.89 | 5.06 | 27.64 | 23.24 | 43.07 | 39.53 |
| azure-ai-speech | - | 7.71 | 5.48 | 11.63 | 7.10 | 28.82 | 25.15 | 44.58 | 41.72 |
| typhoon-whisper-large-v3 | 1.55B | 4.69 | 4.51 | 6.32 | 4.74 | 32.76 | 26.41 | 61.46 | 45.18 |
| pathumma-whisper-large-v3 | 1.55B | 5.84 | 4.77 | 10.36 | 7.03 | 31.78 | 24.43 | 64.89 | 42.23 |
| thonburian-whisper-large-v3 | 1.55B | 15.78 | 6.43 | 14.91 | 11.22 | 40.41 | 25.26 | 58.06 | 42.58 |
| whisper-large-v3 | 1.55B | 13.39 | 9.41 | 19.59 | 14.86 | 44.93 | 31.98 | 65.60 | 50.48 |
| thonburian-whisper-medium | 769M | 17.07 | 7.80 | 15.31 | 11.49 | 44.96 | 26.74 | 66.04 | 43.60 |
| qwen3-asr-1.7b | 1.7B | 6.09 | 5.35 | 10.26 | 7.70 | 27.23 | 24.09 | 43.75 | 41.19 |
| nemotron-3.5-transcribe-30b-thai-prompt | 34B | 15.07 | 10.71 | 77.04 | 44.26 | 55.44 | 36.71 | 91.24 | 55.91 |
| rumble-2-flash-words | 0.5B | 8.01 | 7.13 | 10.73 | 9.04 | 46.38 | 42.57 | 64.90 | 61.95 |
| rumble-2-flash-digits | 0.5B | 9.69 | 7.29 | 13.97 | 9.75 | 53.55 | 48.79 | 69.51 | 66.08 |
| typhoon-asr-realtime | 115M | 6.89 | 5.50 | 9.92 | 7.23 | 32.50 | 29.32 | 49.49 | 47.07 |
| typhoon-asr-edge | 33M | 7.00 | 6.63 | 8.85 | 7.38 | 34.71 | 31.58 | 51.94 | 49.33 |
| typhoon-asr-edge-streaming-full-context | 33M | 6.85 | 6.44 | 9.03 | 7.51 | 32.18 | 29.31 | 50.98 | 48.89 |

## Streaming transcription (Table 6)

| model | params | look-ahead | gigaspeech2-typhoon raw | norm. | TVSpeech raw | norm. | LOTUSDIS (close mics) raw | norm. | LOTUSDIS (all 5) raw | norm. |
|---|---|---|---|---|---|---|---|---|---|---|
| typhoon-asr-edge-streaming-0.48s | 33M | 0.48 s | 8.96 | 8.61 | 11.58 | 9.84 | 34.84 | 32.12 | 53.64 | 51.61 |
| typhoon-asr-edge-streaming-0.96s | 33M | 0.96 s | 8.01 | 7.64 | 10.36 | 8.72 | 33.23 | 30.42 | 52.17 | 50.09 |
| typhoon-asr-streaming-0.6b-0.48s | 0.6B | 0.48 s | 8.01 | 6.66 | 12.23 | 9.97 | 32.78 | 29.69 | 49.38 | 46.96 |
| typhoon-asr-streaming-0.6b-1.0s | 0.6B | 1.0 s | 8.00 | 6.63 | 12.12 | 9.88 | 32.57 | 29.50 | 49.01 | 46.61 |
| openthai2.0-asr-streaming-0.48s | 0.64B | 0.48 s | 9.68 | 6.67 | 16.20 | 10.14 | 24.77 | 21.81 | 37.84 | 35.15 |
| openthai2.0-asr-streaming-1.0s | 0.64B | 1.0 s | 9.74 | 6.78 | 15.89 | 9.75 | 24.59 | 21.58 | 37.61 | 34.90 |

## LOTUSDIS per microphone (Table 11)

| model | lav123 raw | norm. | con123 raw | norm. | jbl raw | norm. | bt3m raw | norm. | bt10m raw | norm. |
|---|---|---|---|---|---|---|---|---|---|---|
| gemini-3.5-transcribe | 27.05 | 22.71 | 25.77 | 21.10 | 30.09 | 25.93 | 68.70 | 66.59 | 63.72 | 61.34 |
| azure-ai-speech | 28.11 | 24.31 | 26.83 | 23.16 | 31.52 | 27.97 | 69.49 | 68.00 | 66.94 | 65.16 |
| typhoon-whisper-large-v3 | 29.68 | 25.52 | 29.02 | 22.99 | 39.58 | 30.71 | 110.77 | 75.36 | 98.25 | 71.35 |
| pathumma-whisper-large-v3 | 27.20 | 23.39 | 26.28 | 22.32 | 41.87 | 27.59 | 127.92 | 71.24 | 101.17 | 66.58 |
| thonburian-whisper-large-v3 | 36.26 | 24.63 | 39.55 | 22.59 | 45.41 | 28.56 | 84.15 | 70.69 | 84.92 | 66.40 |
| whisper-large-v3 | 44.13 | 30.80 | 41.33 | 28.37 | 49.35 | 36.76 | 96.78 | 79.78 | 96.41 | 76.70 |
| thonburian-whisper-medium | 41.07 | 26.37 | 38.79 | 23.83 | 55.03 | 30.03 | 101.34 | 70.77 | 93.96 | 66.98 |
| qwen3-asr-1.7b | 26.80 | 23.58 | 25.19 | 22.01 | 29.71 | 26.66 | 70.12 | 68.50 | 66.95 | 65.20 |
| nemotron-3.5-transcribe-30b-thai-prompt | 54.77 | 36.07 | 39.50 | 30.96 | 72.07 | 43.10 | 157.40 | 86.25 | 132.45 | 83.18 |
| rumble-2-flash-words | 50.15 | 46.07 | 33.86 | 30.67 | 55.13 | 50.97 | 94.80 | 92.77 | 90.56 | 89.29 |
| rumble-2-flash-digits | 53.02 | 48.18 | 49.86 | 44.99 | 57.78 | 53.20 | 95.34 | 93.66 | 91.53 | 90.38 |
| typhoon-asr-realtime | 31.77 | 28.64 | 29.66 | 26.42 | 36.07 | 32.91 | 76.75 | 75.48 | 73.19 | 71.93 |
| typhoon-asr-edge | 34.41 | 31.19 | 31.12 | 27.87 | 38.60 | 35.69 | 79.24 | 77.53 | 76.36 | 74.37 |
| typhoon-asr-edge-streaming-full-context | 31.86 | 28.91 | 28.69 | 25.74 | 35.98 | 33.28 | 80.96 | 80.10 | 77.43 | 76.40 |
| typhoon-asr-edge-streaming-0.48s | 34.33 | 31.65 | 31.01 | 28.08 | 39.17 | 36.64 | 83.77 | 82.83 | 79.94 | 78.84 |
| typhoon-asr-edge-streaming-0.96s | 32.84 | 29.98 | 29.59 | 26.66 | 37.27 | 34.62 | 82.41 | 81.53 | 78.74 | 77.67 |
| typhoon-asr-streaming-0.6b-0.48s | 32.13 | 29.04 | 30.32 | 27.11 | 35.90 | 32.93 | 76.37 | 74.92 | 72.17 | 70.78 |
| typhoon-asr-streaming-0.6b-1.0s | 31.92 | 28.90 | 30.11 | 26.89 | 35.69 | 32.72 | 75.59 | 74.21 | 71.76 | 70.33 |
| openthai2.0-asr-streaming-0.48s | 24.21 | 21.38 | 22.49 | 19.42 | 27.60 | 24.64 | 58.87 | 56.62 | 56.02 | 53.68 |
| openthai2.0-asr-streaming-1.0s | 24.10 | 21.16 | 22.32 | 19.25 | 27.36 | 24.33 | 58.24 | 56.20 | 56.05 | 53.58 |
| qwen3-asr-0.6b | 28.45 | 25.68 | 26.73 | 23.86 | 32.34 | 29.52 | 76.90 | 74.75 | 73.97 | 72.10 |

## Keyword boosting on thai-contextasr-bench (Tables 7 and 8)

CER, entity recall and P(FA) (% of unspoken distractors that appear in the transcript) from the benchmark's own scorer;
norm. = canonical CER against the benchmark text. P(FA) is per condition.

| system | route | params | none CER | norm. | recall | bias@50 CER | norm. | recall | P(FA) | bias@500 CER | recall | P(FA) | dis@50 CER | P(FA) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| typhoon-asr-edge-keyword-boosting | decode-time | 33M | 6.19 | 6.65 | 32.7 | 4.37 | 4.85 | 87.8 | 0.03 | 4.77 | 80.2 | 0.01 | 6.20 | 0.02 |
| typhoon-asr-edge-streaming-0.96s-keyword-boosting | decode-time | 33M | 6.60 | 7.07 | 31.6 | 4.81 | 5.29 | 87.8 | 0.05 | - | - | - | - | - |
| typhoon-asr-realtime-ctc-keyword-boosting | decode-time | 115M + CTC head | 6.12 | 6.59 | 32.0 | 4.45 | 4.85 | 86.4 | 0.07 | - | - | - | 6.20 | 0.07 |
| rumble-2-flash-prompt | prompt | 0.5B | 7.40 | 7.63 | 31.3 | 7.98 | 8.23 | 32.4 | 0.02 | 61.34 | 16.6 | 0.02 | 8.14 | 0.01 |
| qwen3-asr-1.7b-prompt | prompt | 1.7B | 5.19 | 5.89 | 39.1 | 6.87 | 6.18 | 52.3 | 0.43 | 5.74 | 41.1 | 0.01 | 5.70 | 0.05 |
| qwen3-asr-1.7b-keyword-lora-prompt | prompt | 1.7B | 5.11 | 5.28 | 44.1 | 4.30 | 4.32 | 64.0 | 0.01 | 4.98 | 48.3 | 0.00 | 5.15 | 0.01 |
| nemotron-3.5-transcribe-30b-prompt | prompt | 34B | 10.57 | 12.75 | 43.6 | 5.24 | 5.86 | 75.4 | 0.15 | 1076.64 | 37.0 | 19.40 | 7.26 | 0.18 |
| azure-ai-speech-phrase-list | service | - | 4.72 | 5.02 | 45.3 | 4.45 | 4.65 | 56.4 | 0.01 | 4.48 | 55.4 | 0.01 | - | - |
| gemini-3.5-transcribe-custom-vocabulary | service | - | 3.08 | 3.57 | 65.7 | 2.38 | 2.76 | 90.6 | 0.01 | 2.70 | 82.1 | 0.01 | 3.31 | 0.02 |
