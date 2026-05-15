"""Faz 2a unit tests — tokenizer load + round-trip + chat template.

CPU-only; no GPU required.
"""
from __future__ import annotations

import pytest

from mind.data.tokenizer import (
    REQUIRED_SPECIALS,
    apply_chat,
    decode,
    encode,
    load_tokenizer,
    vocab_info,
)


# Same sentences as scripts/verify_tokenizer.py — keep them in sync if changed.
TR = "Merhaba dünya, bugün hava nasıl? Türkçe karakterler: ç, ş, ğ, ü, ö, ı."
EN = "Hello world, the quick brown fox jumps over 3 lazy dogs. Numbers: 42, 3.14."


def test_tokenizer_loads():
    tok = load_tokenizer()
    assert tok is not None
    # Singleton: subsequent calls return the same instance.
    assert load_tokenizer() is tok


def test_vocab_fits_under_model_slot():
    from mind.config import MODEL
    info = vocab_info()
    assert info["vocab_size_total"] <= MODEL.vocab_size


def test_required_special_tokens_present():
    info = vocab_info()
    specials = info["specials"]
    unk_id = info["unk_token_id"]
    for t in REQUIRED_SPECIALS:
        tid = specials.get(t)
        assert tid is not None, f"special {t!r} missing entirely"
        if t != "<unk>":
            assert tid != unk_id, f"special {t!r} collapses to <unk>"


@pytest.mark.parametrize("text", [TR, EN])
def test_round_trip_preserves_text(text):
    ids = encode(text, add_bos=False)
    decoded = decode(ids, skip_special_tokens=True).strip()
    assert decoded == text.strip(), f"round-trip changed: {decoded!r} != {text!r}"


def test_bos_token_added_when_requested():
    tok = load_tokenizer()
    ids = encode("test", add_bos=True)
    assert ids[0] == tok.bos_token_id
    ids_no = encode("test", add_bos=False)
    assert ids_no[0] != tok.bos_token_id or ids_no == ids[1:]  # second form: bos may legitimately appear


def test_chat_template_renders_tags_in_order():
    messages = [
        {"role": "system", "content": "Sistemsin."},
        {"role": "user", "content": "Selam."},
        {"role": "assistant", "content": "Merhaba."},
    ]
    rendered = apply_chat(messages, add_generation_prompt=False)
    # Order matters: system → user → assistant.
    assert rendered.index("<|system|>") < rendered.index("<|user|>") < rendered.index("<|assistant|>")
    assert rendered.count("<|end|>") == 3


def test_chat_template_generation_prompt_trailing():
    messages = [{"role": "user", "content": "Selam."}]
    plain = apply_chat(messages, add_generation_prompt=False)
    with_prompt = apply_chat(messages, add_generation_prompt=True)
    assert with_prompt.endswith("<|assistant|>\n")
    assert not plain.endswith("<|assistant|>\n")
