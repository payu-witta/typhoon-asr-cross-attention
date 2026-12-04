"""TDT log-likelihood of a text given cached encoder output: log P(text | audio) under the
hybrid model's transducer head. A second acoustic opinion (with the prediction network's
internal LM) for keyword splices proposed by the CTC spotter.

NeMo's TDT loss is GPU-only, so the forward algorithm is here (numba, CPU):
  tokens and durations are normalised separately (as in TDT greedy decoding);
  alpha[t,u] = lse( alpha[t-d,u]   + blank(t-d,u)     + dur(t-d,u,d)     for d >= 1,
                    alpha[t-d,u-1] + tok(t-d,u-1,y_u) + dur(t-d,u-1,d)   for d >= 0 )
  log P = lse_d>=1( alpha[T-d,U] + blank(T-d,U) + dur(T-d,U,d) )
"""
from __future__ import annotations
import numba, numpy as np, torch

NEG = -1e30


@numba.njit(cache=True)
def _lse(a, b):
    if a < b:
        a, b = b, a
    if b <= NEG / 2:
        return a
    return a + np.log1p(np.exp(b - a))


@numba.njit(cache=True)
def _forward(blank, tok, dur, durs):
    """blank [T,U+1], tok [T,U] (log p of y_{u+1} at (t,u)), dur [T,U+1,D] -> log P."""
    T, U1 = blank.shape
    U = U1 - 1
    A = np.full((T, U1), NEG)
    A[0, 0] = 0.0
    for t in range(T):
        for u in range(U1):
            if t == 0 and u == 0:
                continue
            acc = NEG
            for k in range(durs.shape[0]):
                d = durs[k]
                s = t - d
                if s < 0:
                    continue
                if d >= 1 and A[s, u] > NEG / 2:
                    acc = _lse(acc, A[s, u] + blank[s, u] + dur[s, u, k])
                if u >= 1 and A[s, u - 1] > NEG / 2:
                    acc = _lse(acc, A[s, u - 1] + tok[s, u - 1] + dur[s, u - 1, k])
            A[t, u] = acc
    fin = NEG
    for k in range(durs.shape[0]):
        d = durs[k]
        if d >= 1 and T - d >= 0 and A[T - d, U] > NEG / 2:
            fin = _lse(fin, A[T - d, U] + blank[T - d, U] + dur[T - d, U, k])
    return fin


@numba.njit(cache=True)
def _forward_rnnt(blank, tok):
    """Standard RNN-T: a token keeps t, a blank advances t by one."""
    T, U1 = blank.shape
    U = U1 - 1
    A = np.full((T, U1), NEG)
    A[0, 0] = 0.0
    for t in range(T):
        for u in range(U1):
            if t == 0 and u == 0:
                continue
            acc = NEG
            if t >= 1 and A[t - 1, u] > NEG / 2:
                acc = _lse(acc, A[t - 1, u] + blank[t - 1, u])
            if u >= 1 and A[t, u - 1] > NEG / 2:
                acc = _lse(acc, A[t, u - 1] + tok[t, u - 1])
            A[t, u] = acc
    return A[T - 1, U] + blank[T - 1, U]


class TDTScorer:
    """Transducer log-likelihood; TDT when the model has durations, plain RNN-T otherwise."""

    def __init__(self, model):
        self.m = model
        d = model.cfg.model_defaults.get("tdt_durations") if "model_defaults" in model.cfg else None
        self.durs = np.array(list(d), dtype=np.int64) if d else None
        self.nd = len(self.durs) if d else 0
        self.sp = model.tokenizer.tokenizer
        self.blank = self.sp.get_piece_size()

    @torch.no_grad()
    def logliks(self, enc: np.ndarray, texts: list[str]) -> list[float]:
        """enc: [T, D] encoder output of one utterance; texts: hypotheses to score."""
        dev = next(self.m.parameters()).device
        f = self.m.joint.project_encoder(torch.as_tensor(enc, dtype=torch.float32, device=dev)[None])    # [1,T,H]
        out = []
        for text in texts:
            ids = self.sp.encode(text.strip())
            y = torch.tensor([ids], dtype=torch.long, device=dev)
            g, _ = self.m.decoder.predict(y if ids else None, state=None, add_sos=True, batch_size=1)  # [1,U+1,H]
            g = self.m.joint.project_prednet(g)
            logits = self.m.joint.joint_net(f[:, :, None, :] + g[:, None, :, :])[0]              # [T,U+1,V+1+D]
            lt = torch.log_softmax(logits[..., : -self.nd] if self.nd else logits, -1)
            U = len(ids)
            blank = lt[:, :, self.blank].cpu().numpy().astype(np.float64)
            tok = (lt[:, torch.arange(U, device=dev), torch.tensor(ids, dtype=torch.long, device=dev)].cpu().numpy().astype(np.float64)
                   if U else np.zeros((lt.shape[0], 0)))
            if self.nd:
                ld = torch.log_softmax(logits[..., -self.nd:], -1)
                out.append(float(_forward(blank, tok, ld.cpu().numpy().astype(np.float64), self.durs)))
            else:
                out.append(float(_forward_rnnt(blank, tok)))
        return out
