import os
import sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "boosting"))

from asr.cross_attn_verifier import EncoderContextCTCAdapter, SpanCrossAttentionVerifier, unadapted_enc_cosine_score
from asr.spelling_perturb import perturb_confusable_negative, perturb_surface_positive
from asr import xsim


def test_spelling_perturb_determinism_and_contrast():
    rng1 = np.random.default_rng(123)
    rng2 = np.random.default_rng(123)
    s1 = perturb_surface_positive("ธนาคารกรุงไทย", rng1)
    s2 = perturb_surface_positive("ธนาคารกรุงไทย", rng2)
    assert s1 == s2 and len(s1) > 0

    neg = perturb_confusable_negative("ธนาคารกรุงไทย", np.random.default_rng(7))
    assert xsim.phon(xsim.norm(neg)) != xsim.phon(xsim.norm("ธนาคารกรุงไทย"))


def test_span_cross_attention_verifier_shapes_and_batch_invariance():
    torch.manual_seed(0)
    w_ctc = torch.randn(2049, 256)
    m = SpanCrossAttentionVerifier(w_ctc, d_enc=256, d_model=128, n_heads=4, max_span=96, max_kw=48)
    n_params = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert 500_000 < n_params < 600_000
    m.eval()

    enc_b = torch.zeros(2, 18, 256)
    enc_b[0, :14] = torch.randn(14, 256)
    enc_b[1, :7] = torch.randn(7, 256)
    role_b = torch.ones(2, 18, dtype=torch.long)
    role_b[0, :2] = 0
    role_b[0, 11:14] = 2
    role_b[1, :1] = 0
    role_b[1, 5:7] = 2
    mask_b = torch.zeros(2, 18, dtype=torch.bool)
    mask_b[0, :14] = True
    mask_b[1, :7] = True
    kw_b = torch.randint(0, 2048, (2, 11))
    kw_mb = torch.zeros(2, 11, dtype=torch.bool)
    kw_mb[0, :9] = True
    kw_mb[1, :4] = True

    with torch.no_grad():
        out_b2 = m(enc_b, role_b, mask_b, kw_b, kw_mb)
        assert out_b2.shape == (2,) and torch.isfinite(out_b2).all()

        enc_pad = enc_b.clone()
        enc_pad[1, 7:] = 99.0
        kw_pad = kw_b.clone()
        kw_pad[1, 4:] = 1999
        out_pad = m(enc_pad, role_b, mask_b, kw_pad, kw_mb)
        assert torch.allclose(out_b2, out_pad, atol=1e-5)

        out_s0 = m(enc_b[0:1, :14], role_b[0:1, :14], mask_b[0:1, :14], kw_b[0:1, :9], kw_mb[0:1, :9])
        out_s1 = m(enc_b[1:2, :7], role_b[1:2, :7], mask_b[1:2, :7], kw_b[1:2, :4], kw_mb[1:2, :4])
        assert abs(float(out_b2[0] - out_s0[0])) < 1e-5
        assert abs(float(out_b2[1] - out_s1[0])) < 1e-5


def test_encoder_context_ctc_adapter_negative_control():
    torch.manual_seed(0)
    w_ctc = torch.randn(2049, 256)
    b_ctc = torch.randn(2049)
    m = EncoderContextCTCAdapter(w_ctc, b_ctc, d_enc=256, d_ctx=64, max_kw_len=16)
    assert sum(p.numel() for p in m.parameters() if p.requires_grad) < 1_000_000
    m.eval()

    enc = torch.randn(2, 10, 256)
    enc_m = torch.ones(2, 10, dtype=torch.bool)
    enc_m[1, 7:] = False
    kw_ids = torch.randint(0, 2048, (2, 4, 6))
    kw_m = torch.ones(2, 4, 6, dtype=torch.bool)
    kw_m[1, 3, :] = False
    list_m = torch.ones(2, 4, dtype=torch.bool)
    list_m[1, 3] = False
    with torch.no_grad():
        lp, delta, nw = m(enc, enc_m, kw_ids, kw_m, list_m)
    assert lp.shape == (2, 10, 2049) and torch.isfinite(lp).all()
    assert torch.allclose(delta[1, 7:], torch.zeros_like(delta[1, 7:]))


def test_unadapted_cosine_prefers_matching_tokens():
    w = np.eye(2049, 256, dtype=np.float32)
    enc_span = np.vstack([w[3], w[5], w[7]])
    assert unadapted_enc_cosine_score(enc_span, w, [3, 5, 7]) > 0.99
    assert unadapted_enc_cosine_score(enc_span, w, [10, 11, 12]) < 0.01


if __name__ == "__main__":
    test_spelling_perturb_determinism_and_contrast()
    test_span_cross_attention_verifier_shapes_and_batch_invariance()
    test_encoder_context_ctc_adapter_negative_control()
    test_unadapted_cosine_prefers_matching_tokens()
    print("test_cross_attn_verifier: 4/4 passed")
