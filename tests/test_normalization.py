"""Behaviour of the two scoring modes on hand-made pairs (no model needed): python -m pytest tests/"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from normalization.canonical import Scorer

S = Scorer()


def test_raw_is_whitespace_only():
    assert S.cer_raw("สวัสดี ครับ", "สวัสดีครับ") == 0.0
    assert S.cer_raw("สวัสดีครับ", "สวัสดีคับ") > 0.0


def test_norm_unifies_conventions_but_keeps_errors():
    assert S.cer_norm("ใช่มั้ย", "ใช่ไหม") == 0.0                      # colloquial particle alias
    assert S.cer_norm("ราคาสองร้อยบาท", "ราคา 200 บาท") == 0.0           # spoken number versus digits
    assert S.cer_norm("ขาว", "ข้าว") > 0.0                                # a tone mark is a real error


def test_norm_is_capped():
    assert S.cer_norm("สั้น", "ยาวมากมากมากมากมากมากมากมาก") == 1.0
    assert S.cer_raw("สั้น", "ยาวมากมากมากมากมากมากมากมาก") > 1.0


def test_macro():
    r = S.macro([("สวัสดีครับ", "สวัสดีครับ"), ("ใช่มั้ย", "ใช่ไหม")])
    assert r["n"] == 2 and r["norm"] == 0.0 and r["raw"] > 0.0
