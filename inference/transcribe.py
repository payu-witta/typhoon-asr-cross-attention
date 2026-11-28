"""Transcribe audio with Typhoon ASR Edge (offline) or Typhoon ASR Edge Streaming (three look-ahead modes) in NeMo.

    python inference/transcribe.py clip.wav [more.wav ...]
    python inference/transcribe.py --model typhoon-ai/typhoon-asr-edge-streaming --mode 0.96s clip.wav
    python inference/transcribe.py --model /path/to/typhoon_asr_edge.nemo --json clip.wav

Greedy TDT decoding (the setting of the report's Tables 5 and 6). --head ctc decodes the auxiliary CTC head instead.
Audio is read with soundfile and resampled to 16 kHz mono. Models are fetched from the Hugging Face Hub on first use.
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
import soundfile as sf

MODES = {"0.96s": [130, 12], "0.48s": [70, 6], "full": [-1, -1]}


def nemo_file(model: str) -> str:
    if model.endswith(".nemo"):
        return model
    from huggingface_hub import hf_hub_download, list_repo_files
    fn = [f for f in list_repo_files(model) if f.endswith(".nemo")][0]
    return hf_hub_download(model, fn)


def load_model(model: str, head: str = "tdt", mode: str | None = None, device: str = "cpu", threads: int = 4):
    import torch
    from omegaconf import open_dict
    from nemo.collections.asr.models import ASRModel
    torch.set_num_threads(threads)
    m = ASRModel.restore_from(nemo_file(model), map_location=device).eval()
    if mode is not None:                                  # streaming checkpoint: pick the attention context
        m.encoder.set_default_att_context_size(MODES[mode])
    dc = m.cfg.decoding
    with open_dict(dc):
        dc.strategy = "greedy_batch"
    m.change_decoding_strategy(dc, decoder_type="rnnt" if head == "tdt" else "ctc", verbose=False)
    return m


def load_audio(path: str, sr: int = 16000) -> np.ndarray:
    wav, fs = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if fs != sr:
        import torch, torchaudio
        wav = torchaudio.functional.resample(torch.from_numpy(wav), fs, sr).numpy()
    return wav


def transcribe(m, paths: list[str], batch_size: int = 8) -> list[str]:
    out = []
    for i in range(0, len(paths), batch_size):
        wavs = [load_audio(p) for p in paths[i:i + batch_size]]
        hyps = m.transcribe(wavs, batch_size=len(wavs), verbose=False)
        if isinstance(hyps, tuple):
            hyps = hyps[0]
        out += [h.text if hasattr(h, "text") else str(h) for h in hyps]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", nargs="+")
    ap.add_argument("--model", default="typhoon-ai/typhoon-asr-edge", help="Hub id or a local .nemo")
    ap.add_argument("--mode", choices=list(MODES), default=None, help="streaming checkpoint only: look-ahead mode (default: the checkpoint's own, 0.96s)")
    ap.add_argument("--head", choices=["tdt", "ctc"], default="tdt")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    m = load_model(a.model, a.head, a.mode, a.device, a.threads)
    for path, text in zip(a.audio, transcribe(m, a.audio, a.batch_size)):
        print(json.dumps({"file": path, "text": text}, ensure_ascii=False) if a.json else f"{path}\t{text}")


if __name__ == "__main__":
    main()
