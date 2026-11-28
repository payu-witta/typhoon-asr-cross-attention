"""Learned Latin -> Thai transliteration (char-level Transformer) for alias generation.

Training data (no benchmark annotations involved):
  pythainlp/thai-romanization-dataset  647k Thai words/names -> RTGS romanization (reversed)
  wannaphong/thai-english-transliteration-dictionary  3.9k English loanwords -> Thai (×20)

  python -m asr.translit_nn train  [--epochs 3] [--device mps|cpu]
  python -m asr.translit_nn predict Warorot "Khlong Toei" KBank      # beam-5 aliases
"""
from __future__ import annotations
import argparse, glob, json, math, os, random, time
import torch, torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.environ.get("TRANSLIT_NN", f"{ROOT}/models/translit_nn.pt")   # local weights, else keyword_boosting/translit_nn.pt of the model repo


def weights_path() -> str:
    if os.path.exists(MODEL):
        return MODEL
    from asr.engines import hub_file
    p = hub_file("keyword_boosting/translit_nn.pt")
    if p is None:
        raise FileNotFoundError("translit_nn.pt: set TRANSLIT_NN to the transliterator weights (keyword_boosting/translit_nn.pt of the model repo)")
    return p
PAD, BOS, EOS = 0, 1, 2
MAXS, MAXT = 40, 40


def _hub(repo, fn):
    from huggingface_hub import hf_hub_download
    tok = None
    env = f"{ROOT}/.env"
    if os.path.exists(env):
        for l in open(env):
            if l.startswith("HF_TOKEN="):
                tok = l.strip().split("=", 1)[1]
    return hf_hub_download(repo, fn, repo_type="dataset", token=tok)


def load_pairs() -> list[tuple[str, str]]:
    import pandas as pd
    pairs = []
    d2 = pd.read_parquet(_hub("pythainlp/thai-romanization-dataset", "data/train-00000-of-00001.parquet"))
    for w, r in zip(d2.word, d2.romanization):
        w, r = str(w).strip(), str(r).strip().lower()
        ws, rs = w.split(), r.split()
        if len(ws) == len(rs):
            pairs += list(zip(rs, ws))
        elif len(w) <= MAXT and len(r) <= MAXS:
            pairs.append((r, w))
    d1 = pd.read_csv(_hub("wannaphong/thai-english-transliteration-dictionary", "data.csv"))
    loan = [(str(e).strip().lower(), str(t).strip()) for t, e in zip(d1.th, d1.en)]
    pairs += loan * 20
    pairs = [(s, t) for s, t in pairs if 0 < len(s) <= MAXS and 0 < len(t) <= MAXT]
    random.Random(0).shuffle(pairs)
    return pairs


class Vocab:
    def __init__(self, strings):
        chars = sorted({c for s in strings for c in s})
        self.itos = ["<pad>", "<bos>", "<eos>"] + chars
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    def enc(self, s, bos=False):
        ids = [self.stoi.get(c, PAD) for c in s]
        return ([BOS] if bos else []) + ids + [EOS]

    def dec(self, ids):
        return "".join(self.itos[i] for i in ids if i > 2)


class Translit(nn.Module):
    def __init__(self, ns, nt, d=256, h=4, L=3, ff=512, drop=0.1):
        super().__init__()
        self.se = nn.Embedding(ns, d, padding_idx=PAD); self.te = nn.Embedding(nt, d, padding_idx=PAD)
        self.pos = nn.Embedding(64, d)
        self.tf = nn.Transformer(d, h, L, L, ff, drop, batch_first=True)
        self.tf.encoder.enable_nested_tensor = False     # nested-tensor fast path is missing on MPS
        self.out = nn.Linear(d, nt); self.d = d

    def _emb(self, e, x):
        p = torch.arange(x.shape[1], device=x.device)[None]
        return e(x) * math.sqrt(self.d) + self.pos(p)

    def forward(self, src, tgt_in):
        sm = src == PAD; tm = tgt_in == PAD
        cm = self.tf.generate_square_subsequent_mask(tgt_in.shape[1], device=src.device)
        h = self.tf(self._emb(self.se, src), self._emb(self.te, tgt_in), tgt_mask=cm,
                    src_key_padding_mask=sm, tgt_key_padding_mask=tm, memory_key_padding_mask=sm)
        return self.out(h)

    @torch.no_grad()
    def beam(self, src, k=5, maxlen=MAXT):
        """src: [1,S]. Returns list of (ids, logprob) best-first."""
        sm = src == PAD
        mem = self.tf.encoder(self._emb(self.se, src), src_key_padding_mask=sm)
        beams = [([BOS], 0.0)]; done = []
        for _ in range(maxlen):
            cand = []
            for ids, lp in beams:
                t = torch.tensor([ids], device=src.device)
                cm = self.tf.generate_square_subsequent_mask(t.shape[1], device=src.device)
                h = self.tf.decoder(self._emb(self.te, t), mem, tgt_mask=cm, memory_key_padding_mask=sm)
                logp = torch.log_softmax(self.out(h[0, -1]), -1)
                top = torch.topk(logp, k)
                for v, i in zip(top.values.tolist(), top.indices.tolist()):
                    cand.append((ids + [i], lp + v))
            cand.sort(key=lambda x: -x[1]); beams = []
            for ids, lp in cand:
                (done if ids[-1] == EOS else beams).append((ids, lp))
                if len(beams) >= k:
                    break
            if not beams or len(done) >= 2 * k:
                break
        done.sort(key=lambda x: -x[1])
        return done[:k] if done else beams[:k]


def _batches(pairs, sv, tv, bs, device):
    for i in range(0, len(pairs), bs):
        chunk = pairs[i:i + bs]
        S = max(len(s) + 1 for s, _ in chunk); T = max(len(t) + 2 for _, t in chunk)
        src = torch.full((len(chunk), S), PAD); tgt = torch.full((len(chunk), T), PAD)
        for j, (s, t) in enumerate(chunk):
            a = sv.enc(s); b = tv.enc(t, bos=True)
            src[j, :len(a)] = torch.tensor(a); tgt[j, :len(b)] = torch.tensor(b)
        yield src.to(device), tgt.to(device)


def train(a):
    dev = a.device if (a.device != "mps" or torch.backends.mps.is_available()) else "cpu"
    torch.set_num_threads(a.threads)
    pairs = load_pairs(); n_val = 5000
    val, tr = pairs[:n_val], pairs[n_val:]
    sv = Vocab([s for s, _ in pairs]); tv = Vocab([t for _, t in pairs])
    print(f"pairs {len(tr)} train / {n_val} val · src vocab {len(sv.itos)} · tgt vocab {len(tv.itos)} · device {dev}", flush=True)
    m = Translit(len(sv.itos), len(tv.itos)).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * math.ceil(len(tr) / a.bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05)
    lossf = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.05)
    step, t0 = 0, time.time()
    for ep in range(a.epochs):
        random.Random(ep).shuffle(tr); m.train()
        for src, tgt in _batches(tr, sv, tv, a.bs, dev):
            logits = m(src, tgt[:, :-1]); loss = lossf(logits.reshape(-1, logits.shape[-1]), tgt[:, 1:].reshape(-1))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step(); step += 1
            if step % 200 == 0:
                print(f"ep {ep} step {step}/{steps} loss {loss.item():.3f} {(time.time()-t0)/60:.1f} min", flush=True)
            if step % 2000 == 0:
                torch.save({"state": {k: v.cpu() for k, v in m.state_dict().items()}, "sv": sv.itos, "tv": tv.itos}, MODEL)
        torch.save({"state": {k: v.cpu() for k, v in m.state_dict().items()}, "sv": sv.itos, "tv": tv.itos}, MODEL)
        # validate on a CPU copy (beam search on MPS lacks ops)
        mc = Translit(len(sv.itos), len(tv.itos)); mc.load_state_dict({k: v.cpu() for k, v in m.state_dict().items()}); mc.eval(); ex = 0
        with torch.no_grad():
            for i in range(0, 300):
                s, t = val[i]; src = torch.tensor([sv.enc(s)])
                out = mc.beam(src, k=1)[0][0]; ex += tv.dec(out) == t
        print(f"== epoch {ep} val exact@1 {ex/300:.3f} (saved {MODEL})", flush=True)
    print("done")


class Transliterator:
    def __init__(self, path=None, device="cpu"):
        ck = torch.load(path or weights_path(), map_location=device)
        self.sv, self.tv = Vocab([]), Vocab([]); self.sv.itos, self.tv.itos = ck["sv"], ck["tv"]
        self.sv.stoi = {c: i for i, c in enumerate(self.sv.itos)}; self.tv.stoi = {c: i for i, c in enumerate(self.tv.itos)}
        self.m = Translit(len(self.sv.itos), len(self.tv.itos)).to(device).eval(); self.m.load_state_dict(ck["state"]); self.dev = device
        self._cache = {}

    def word(self, w: str, k=5) -> list[str]:
        w = w.lower()
        if (w, k) not in self._cache:
            src = torch.tensor([self.sv.enc(w)], device=self.dev)
            self._cache[(w, k)] = [self.tv.dec(ids) for ids, _ in self.m.beam(src, k=k)]
        return self._cache[(w, k)]

    def aliases(self, entry: str, k=3, max_alias=6) -> list[str]:
        """Thai-script aliases for a mixed-script entry: each Latin word → top-k Thai spellings, joined."""
        import re
        parts = re.findall(r"[A-Za-z]+|[0-9]+|[^A-Za-z0-9\s]+|\s+", entry)
        variants = [""]
        for p in parts:
            if re.fullmatch(r"[A-Za-z]+", p):
                opts = self.word(p, k) or [p]
            elif re.fullmatch(r"[0-9]+", p):
                from asr.translit import DIGIT
                opts = ["".join(DIGIT[c] for c in p)]
            else:
                opts = [""]
            variants = [v + o for v in variants for o in opts][:max_alias]
        return [v for v in dict.fromkeys(variants) if v and v != entry.replace(" ", "")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--epochs", type=int, default=2); t.add_argument("--bs", type=int, default=256)
    t.add_argument("--lr", type=float, default=1e-3); t.add_argument("--device", default="mps"); t.add_argument("--threads", type=int, default=8)
    p = sub.add_parser("predict"); p.add_argument("words", nargs="+"); p.add_argument("--k", type=int, default=5)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a)
    else:
        T = Transliterator()
        for w in a.words:
            print(w, "->", T.aliases(w, k=a.k))
