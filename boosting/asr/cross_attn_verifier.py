from __future__ import annotations
import glob
import io
import os
import tarfile
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load_ctc_head_weights(nemo_path: str | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    if nemo_path is None:
        hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
        matches = sorted(glob.glob(os.path.join(hf_home, "hub", "models--typhoon-ai--typhoon-asr-edge", "snapshots", "*", "typhoon_asr_edge.nemo")))
        if not matches:
            raise FileNotFoundError("typhoon_asr_edge.nemo not found in HF_HOME")
        nemo_path = matches[-1]
    with tarfile.open(nemo_path) as tf:
        ckpt_bytes = tf.extractfile("./model_weights.ckpt").read()
    sd = torch.load(io.BytesIO(ckpt_bytes), map_location="cpu")
    w = sd["ctc_decoder.decoder_layers.0.weight"].squeeze(-1).float()
    b = sd["ctc_decoder.decoder_layers.0.bias"].float()
    return w, b


def unadapted_enc_cosine_score(enc_span: np.ndarray, w_ctc: np.ndarray, kw_ids: list[int]) -> float:
    if len(enc_span) == 0 or not kw_ids:
        return 0.0
    valid = [i for i in kw_ids if 0 <= i < w_ctc.shape[0] and i != 2]
    if not valid:
        return 0.0
    e = enc_span.astype(np.float32)
    e_norm = e / np.maximum(1e-6, np.linalg.norm(e, axis=1, keepdims=True))
    k = w_ctc[valid].astype(np.float32)
    k_norm = k / np.maximum(1e-6, np.linalg.norm(k, axis=1, keepdims=True))
    sim = e_norm @ k_norm.T
    return float(sim.max(axis=0).mean())


class SpanCrossAttentionVerifier(nn.Module):
    def __init__(self, w_ctc: torch.Tensor, d_enc: int = 256, d_model: int = 128, n_heads: int = 4, max_span: int = 96, max_kw: int = 48):
        super().__init__()
        self.register_buffer("kw_emb_frozen", F.normalize(w_ctc[:2048], dim=-1))
        self.enc_proj = nn.Sequential(nn.Linear(d_enc, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.role_emb = nn.Embedding(3, d_model)
        self.enc_pos = nn.Parameter(torch.randn(1, max_span, d_model) * 0.02)
        self.enc_conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=256, dropout=0.1, activation="gelu", batch_first=True)
        self.enc_tf = nn.TransformerEncoder(enc_layer, num_layers=1)

        self.kw_proj = nn.Sequential(nn.Linear(d_enc, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.kw_pos = nn.Parameter(torch.randn(1, max_kw, d_model) * 0.02)
        kw_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=256, dropout=0.1, activation="gelu", batch_first=True)
        self.kw_tf = nn.TransformerEncoder(kw_layer, num_layers=1)

        self.k2a_attn = nn.MultiheadAttention(d_model, n_heads, dropout=0.1, batch_first=True)
        self.k2a_norm = nn.LayerNorm(d_model)
        self.a2k_attn = nn.MultiheadAttention(d_model, n_heads, dropout=0.1, batch_first=True)
        self.a2k_norm = nn.LayerNorm(d_model)

        self.kw_pool = nn.Linear(d_model, 1)
        self.enc_pool = nn.Linear(d_model, 1)
        self.head = nn.Sequential(
            nn.Linear(d_model * 2 + 5, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1)
        )
        self.d_model = d_model

    def forward(self, enc_span: torch.Tensor, role_ids: torch.Tensor, enc_mask: torch.Tensor, kw_ids: torch.Tensor, kw_mask: torch.Tensor) -> torch.Tensor:
        B, Lf, _ = enc_span.shape
        if Lf > self.enc_pos.shape[1]:
            Lf = self.enc_pos.shape[1]
            enc_span = enc_span[:, :Lf]
            role_ids = role_ids[:, :Lf]
            enc_mask = enc_mask[:, :Lf]
        Lk = min(kw_ids.shape[1], self.kw_pos.shape[1])
        kw_ids = kw_ids[:, :Lk]
        kw_mask = kw_mask[:, :Lk]

        m_f = enc_mask.unsqueeze(-1).float()
        ha = (self.enc_proj(enc_span) + self.role_emb(role_ids) + self.enc_pos[:, :Lf, :]) * m_f
        ha = (ha + F.gelu(self.enc_conv(ha.transpose(1, 2)).transpose(1, 2))) * m_f
        ha = self.enc_tf(ha, src_key_padding_mask=~enc_mask) * m_f

        hk = self.kw_proj(self.kw_emb_frozen[kw_ids.clamp(max=2047)]) + self.kw_pos[:, :Lk, :]
        hk = self.kw_tf(hk, src_key_padding_mask=~kw_mask) * kw_mask.unsqueeze(-1).float()

        k2a, _ = self.k2a_attn(hk, ha, ha, key_padding_mask=~enc_mask)
        zk = self.k2a_norm(hk + k2a)
        a2k, _ = self.a2k_attn(ha, hk, hk, key_padding_mask=~kw_mask)
        za = self.a2k_norm(ha + a2k)

        ha_n = F.normalize(ha, dim=-1)
        hk_n = F.normalize(hk, dim=-1)
        sim = torch.bmm(ha_n, hk_n.transpose(1, 2))
        in_mask = (role_ids == 1) & enc_mask
        sim_masked = sim.masked_fill(~in_mask.unsqueeze(-1), -1.0)
        tok_max = sim_masked.max(dim=1).values
        tok_max = tok_max.masked_fill(~kw_mask, 0.0)
        kw_len = kw_mask.sum(dim=1).clamp(min=1).float()
        tok_max_mean = tok_max.sum(dim=1) / kw_len
        tok_max_min = tok_max.masked_fill(~kw_mask, 1.0).min(dim=1).values

        # normalize per sample so padded batches match bs=1 exactly
        enc_lens = (enc_mask.sum(dim=1).clamp(min=2).float() - 1.0).view(B, 1, 1)
        pos_grid = torch.arange(Lf, device=enc_span.device, dtype=torch.float32).view(1, Lf, 1) / enc_lens
        sim_w = torch.softmax(sim.masked_fill(~enc_mask.unsqueeze(-1), -1e4) * 8.0, dim=1) * enc_mask.unsqueeze(-1).float()
        exp_pos = (sim_w * pos_grid).sum(dim=1)
        if Lk > 1:
            diffs = exp_pos[:, 1:] - exp_pos[:, :-1]
            pair_mask = kw_mask[:, 1:] & kw_mask[:, :-1]
            mono_mean = (diffs * pair_mask.float()).sum(dim=1) / pair_mask.sum(dim=1).clamp(min=1).float()
        else:
            mono_mean = torch.zeros(B, device=enc_span.device)

        in_len = in_mask.sum(dim=1).clamp(min=1).float()
        frm_max = sim.masked_fill(~kw_mask.unsqueeze(1), -1.0).max(dim=2).values
        frm_in_mean = (frm_max * in_mask.float()).sum(dim=1) / in_len
        len_ratio = torch.log1p(in_len) - torch.log1p(kw_len)

        kw_att = torch.softmax(self.kw_pool(zk).squeeze(-1).masked_fill(~kw_mask, -1e4), dim=-1).unsqueeze(-1)
        pk = (zk * kw_att).sum(dim=1)
        enc_att = torch.softmax(self.enc_pool(za).squeeze(-1).masked_fill(~in_mask, -1e4), dim=-1).unsqueeze(-1)
        pa = (za * enc_att).sum(dim=1)

        feats = torch.cat([pk, pa, tok_max_mean.unsqueeze(-1), tok_max_min.unsqueeze(-1), frm_in_mean.unsqueeze(-1), mono_mean.unsqueeze(-1), len_ratio.unsqueeze(-1)], dim=-1)
        return self.head(feats).squeeze(-1)


class EncoderContextCTCAdapter(nn.Module):
    def __init__(self, w_ctc: torch.Tensor, b_ctc: torch.Tensor, d_enc: int = 256, d_ctx: int = 128, max_kw_len: int = 48):
        super().__init__()
        self.register_buffer("w_ctc", w_ctc.clone())
        self.register_buffer("b_ctc", b_ctc.clone())
        self.register_buffer("kw_emb_frozen", F.normalize(w_ctc[:2048], dim=-1))
        self.kw_proj = nn.Sequential(nn.Linear(d_enc, d_ctx), nn.LayerNorm(d_ctx), nn.GELU())
        self.kw_pos = nn.Parameter(torch.randn(1, max_kw_len, d_ctx) * 0.02)
        self.kw_gru = nn.GRU(d_ctx, d_ctx // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.kw_pool = nn.Linear(d_ctx, 1)
        self.null_ctx = nn.Parameter(torch.zeros(1, 1, d_ctx))
        self.q_proj = nn.Linear(d_enc, d_ctx)
        self.k_proj = nn.Linear(d_ctx, d_ctx)
        self.v_proj = nn.Linear(d_ctx, d_ctx)
        self.out_proj = nn.Linear(d_ctx, d_enc)
        self.gate_net = nn.Linear(d_enc + d_ctx, 1)
        nn.init.constant_(self.gate_net.bias, -2.0)
        self.g_scale = nn.Parameter(torch.tensor(0.1))
        self.d_ctx = d_ctx

    def encode_keywords(self, kw_ids: torch.Tensor, kw_mask: torch.Tensor) -> torch.Tensor:
        B, M, L = kw_ids.shape
        L = min(L, self.kw_pos.shape[1])
        kw_ids = kw_ids[:, :, :L]
        kw_mask = kw_mask[:, :, :L]
        x = self.kw_emb_frozen[kw_ids.clamp(max=2047)]
        x = self.kw_proj(x) + self.kw_pos[:, :L, :].unsqueeze(1)
        x_flat = x.view(B * M, L, self.d_ctx)
        h, _ = self.kw_gru(x_flat)
        m_flat = kw_mask.view(B * M, L)
        att_logits = self.kw_pool(h).squeeze(-1).masked_fill(~m_flat, -1e4)
        att_w = torch.softmax(att_logits, dim=-1).unsqueeze(-1)
        pooled = (h * att_w).sum(dim=1) * m_flat.any(dim=1, keepdim=True).float()
        return pooled.view(B, M, self.d_ctx)

    def forward(self, enc: torch.Tensor, enc_mask: torch.Tensor, kw_ids: torch.Tensor, kw_mask: torch.Tensor, list_mask: torch.Tensor):
        B, T, _ = enc.shape
        kw_vecs = self.encode_keywords(kw_ids, kw_mask)
        null_tok = self.null_ctx.expand(B, 1, self.d_ctx)
        kv = torch.cat([null_tok, kw_vecs], dim=1)
        kv_mask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=enc.device), list_mask], dim=1)

        q = self.q_proj(enc)
        k = self.k_proj(kv)
        v = self.v_proj(kv)
        scores = torch.bmm(q, k.transpose(1, 2)) / (self.d_ctx ** 0.5)
        scores = scores.masked_fill(~kv_mask.unsqueeze(1), -1e4)
        attn = torch.softmax(scores, dim=-1)
        null_weight = attn[:, :, 0:1]
        v_masked = v.clone()
        v_masked[:, 0, :] = 0.0
        ctx = torch.bmm(attn, v_masked)
        gate = torch.sigmoid(self.gate_net(torch.cat([enc, ctx], dim=-1))) * (1.0 - null_weight)
        delta = torch.tanh(self.g_scale) * gate * self.out_proj(ctx)
        delta = delta * enc_mask.unsqueeze(-1).float()
        enc_prime = enc + delta
        lp_prime = F.log_softmax(F.linear(enc_prime, self.w_ctc, self.b_ctc), dim=-1)
        return lp_prime, delta, null_weight.squeeze(-1)
