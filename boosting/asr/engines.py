"""The acoustic model behind Typhoon Keyword Boosting: a NeMo hybrid TDT + CTC FastConformer
(typhoon-ai/typhoon-asr-edge, 33M) with two heads on one encoder:
    TDT transducer (durations 0-4)  -> tdt_text (the base hypothesis)
    aux CTC head (BPE-2048 + blank) -> frame log-posteriors (80 ms) for keyword spotting
One encoder pass per utterance feeds both heads.

Model selection: TYPHOON_ASR_MODEL = a Hugging Face repo id (default typhoon-ai/typhoon-asr-edge) or a local .nemo.
Any NeMo hybrid transducer + CTC checkpoint with the same tokenizer family works; the verifier must then be refitted.
Models are fetched from the Hub on first use ($HF_HOME, $HF_TOKEN as usual).
"""
from __future__ import annotations
import os
import re
import numpy as np
import torch
from omegaconf import open_dict

DEFAULT_MODEL = "typhoon-ai/typhoon-asr-edge"
MODEL = os.environ.get("TYPHOON_ASR_MODEL", DEFAULT_MODEL)
FRAME_S = 0.08          # encoder frame rate (8x subsampling @ 10 ms)
SR = 16000
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def model_tag(repo: str = MODEL) -> str:
    """A file-system slug of the model: typhoon-asr-edge, typhoon-asr-edge-streaming, ..."""
    name = os.path.basename(repo)[:-5] if repo.endswith(".nemo") else repo.split("/")[-1]
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def cache_root() -> str:
    return f"{ROOT}/cache_{model_tag()}"


def nemo_path(repo: str = MODEL) -> str:
    """Path of the .nemo file: a local checkpoint as given, or the one .nemo of a Hub repo."""
    if repo.endswith(".nemo"):
        return repo
    from huggingface_hub import hf_hub_download, list_repo_files
    fn = [f for f in list_repo_files(repo) if f.endswith(".nemo")][0]
    return hf_hub_download(repo, fn)


def hub_file(name: str, repo: str = MODEL) -> str | None:
    """A companion file of the model repo (keyword_boosting/verifier_v5.json, keyword_boosting/translit_nn.pt), or None
    when the model is a local .nemo."""
    if repo.endswith(".nemo"):
        return None
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, name)


def load_hybrid(device: str = "cpu", threads: int = 1, beam: int = 1, nbest: bool = False, att_context=None):
    """beam > 1: TDT decoding with batched label-looping beam search (malsd_batch); nbest keeps all beams.
    att_context: for the streaming checkpoint, the attention context to decode with ([130, 12], [70, 6] or [-1, -1])."""
    torch.set_num_threads(threads)
    from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel
    m = EncDecHybridRNNTCTCBPEModel.restore_from(nemo_path(), map_location=device).to(device).eval()
    if att_context is not None:
        m.encoder.set_default_att_context_size(list(att_context))
    dc = m.cfg.decoding
    with open_dict(dc):
        dc.strategy = "greedy_batch"
    m.change_decoding_strategy(dc, decoder_type="rnnt", verbose=False)
    if beam > 1:                         # the saved config has no beam block; NeMo fills it in on the first change
        dc = m.cfg.decoding
        with open_dict(dc):
            dc.strategy = "malsd_batch"
            dc.beam.beam_size = beam
            dc.beam.return_best_hypothesis = not nbest
        m.change_decoding_strategy(dc, decoder_type="rnnt", verbose=False)
    return m


class HybridEngine:
    def __init__(self, m, ctc_weight: float = 0.0):
        """ctc_weight > 0 (model loaded with nbest=True): pick the TDT beam hypothesis maximising
        TDT score + ctc_weight * CTC log-likelihood (joint rescoring with the model's own CTC head)."""
        self.m = m
        self.ctc_weight = ctc_weight
        self.sp = m.tokenizer.tokenizer
        self.blank = self.sp.get_piece_size()

    @torch.no_grad()
    def encode(self, wavs: list[np.ndarray]):
        dev = next(self.m.parameters()).device
        lens = torch.tensor([len(w) for w in wavs], device=dev); x = torch.zeros(len(wavs), int(lens.max()), dtype=torch.float32, device=dev)
        for i, w in enumerate(wavs):
            x[i, : len(w)] = torch.as_tensor(w, dtype=torch.float32, device=dev)
        feat, fl = self.m.preprocessor(input_signal=x, length=lens)
        return self.m.encoder(audio_signal=feat, length=fl)          # (B, D, T), (B,)

    @torch.no_grad()
    def tdt_texts(self, enc, enc_len, lps=None) -> list[str]:
        """lps: per-utterance CTC log-probs, required for joint N-best rescoring."""
        hyps = self.m.decoding.rnnt_decoder_predictions_tensor(encoder_output=enc, encoded_lengths=enc_len,
                                                               return_hypotheses=self.ctc_weight > 0)
        if isinstance(hyps, tuple):
            hyps = hyps[0]
        if self.ctc_weight <= 0:
            return [h.text if hasattr(h, "text") else str(h) for h in hyps]
        out = []
        for i, h in enumerate(hyps):
            nb = h.n_best_hypotheses if hasattr(h, "n_best_hypotheses") else h
            out.append(max(nb, key=lambda x: float(x.score) + self.ctc_weight * self.ctc_loglik(lps[i], x.text)).text)
        return out

    def ctc_loglik(self, lp: np.ndarray, text: str) -> float:
        """Total CTC log-likelihood of text (nats)."""
        import torch.nn.functional as F
        ids = self.sp.encode(text.strip())
        if not ids:
            return float("-inf")
        L = torch.as_tensor(lp)[:, None, :]
        return -float(F.ctc_loss(L, torch.tensor([ids]), torch.tensor([L.shape[0]]), torch.tensor([len(ids)]),
                                 blank=self.blank, reduction="sum", zero_infinity=True))

    @torch.no_grad()
    def transcribe(self, wavs: list[np.ndarray], tdt: bool = True, keep_enc: bool = False):
        """Returns per wav: (ctc_logprobs [T,V+1] np.float32, ctc_text, tdt_text | None).
        keep_enc: also leave the encoder outputs ([T, D] each) in self.last_enc."""
        enc, enc_len = self.encode(wavs)
        if keep_enc:
            self.last_enc = [enc[i, :, : int(enc_len[i])].T.float().cpu().numpy() for i in range(len(wavs))]
        lp = self.ctc_head(enc)                                     # log-softmax, blank = V
        lps = [lp[i, : int(enc_len[i])].float().cpu().numpy() for i in range(len(wavs))]
        tdts = self.tdt_texts(enc, enc_len, lps) if tdt else [None] * len(wavs)
        return [(l, self.ctc_greedy_text(l), t) for l, t in zip(lps, tdts)]

    def ctc_head(self, enc):
        return self.m.ctc_decoder(encoder_output=enc)

    def ctc_logprobs(self, wavs: list[np.ndarray]) -> list[np.ndarray]:
        return [r[0] for r in self.transcribe(wavs, tdt=False)]

    def ctc_greedy_text(self, lp: np.ndarray) -> str:
        ids = lp.argmax(axis=1)
        out, prev = [], -1
        for i in ids:
            if i != prev and i != self.blank:
                out.append(int(i))
            prev = i
        return self.sp.decode(out)


def load(threads: int = 1, beam: int = 1, ctc_weight: float = 0.0, att_context=None, device: str = "cpu") -> HybridEngine:
    return HybridEngine(load_hybrid(device=device, threads=threads, beam=beam, nbest=ctc_weight > 0, att_context=att_context), ctc_weight)
