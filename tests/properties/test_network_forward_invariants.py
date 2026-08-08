"""MindNetwork forward invariants (plan section 5.0 invariant #11).

Property tests assert that the concrete ``MindNetwork`` preserves the
expected forward-contract shape, stays numerically finite under random
inputs, and produces a strictly round-trippable ``state_dict`` across
the canonical composition path. These are the backstop invariants the
Phase 3 implementation must satisfy; they are intentionally written
before the implementation exists (TDD red phase).
"""

from __future__ import annotations

import pytest
import torch
from evolutionai.config.model import ModelConfig
from evolutionai.model.builder import ModelBuilder
from hypothesis import given, settings
from hypothesis import strategies as st


def _cold_model_config() -> ModelConfig:
    """Small ``ModelConfig`` for fast property sweeps (plan section 6 phase 3).

    ``dim == n_heads * head_dim`` so the axis factories in
    ``evolutionai.model.registry`` resolve without dim-mismatch errors.
    Two layers keep the forward pass under a second even on CPU, while
    still exercising the ``blocks`` / ``transitions`` / ``final_transition``
    machinery end-to-end.
    """

    return ModelConfig(
        dim=32,
        n_heads=4,
        head_dim=8,
        n_layers=2,
        vocab_size=128,
        max_seq_len=64,
        position_kind="rope",
        attention_kind="softmax",
        ffn_kind="swiglu",
        norm_kind="pre_rms",
        cross_kind="none",
        factorized_emb_rank=0,
    )


def _build_network(config: ModelConfig) -> torch.nn.Module:
    """Construct a ``MindNetwork`` through the composition-root builder.

    Going through ``ModelBuilder.build`` (rather than instantiating
    ``MindNetwork`` directly) is the only legitimate path mandated by
    plan section 3.8 — concrete instantiation lives in the composition
    root, not in property tests.
    """

    return ModelBuilder().build(config)


@pytest.mark.properties
@given(batch=st.integers(min_value=1, max_value=4), seq=st.integers(min_value=4, max_value=16))
@settings(max_examples=10, deadline=None)
def test_mind_network_forward_preserves_shape(batch: int, seq: int) -> None:
    """Forward must return ``(batch, seq, vocab_size)`` logits for any input shape."""

    torch.manual_seed(0)
    config = _cold_model_config()
    assert seq <= config.max_seq_len, (
        f"sequence length {seq} exceeds max_seq_len {config.max_seq_len}"
    )

    network = _build_network(config)
    tokens = torch.randint(0, config.vocab_size, (batch, seq), dtype=torch.long)
    logits = network(tokens)

    assert logits.shape == (batch, seq, config.vocab_size), (
        f"forward shape mismatch: expected {(batch, seq, config.vocab_size)}, "
        f"got {tuple(logits.shape)}"
    )
    assert torch.isfinite(logits).all(), (
        "logits contain non-finite values (NaN or Inf) for in-range tokens"
    )


@pytest.mark.properties
@given(batch=st.integers(min_value=1, max_value=4), seq=st.integers(min_value=4, max_value=16))
@settings(max_examples=10, deadline=None)
def test_mind_network_forward_finite_for_randn_inputs(batch: int, seq: int) -> None:
    """Forward must be numerically finite across a fuzz of (batch, seq) shapes."""

    torch.manual_seed(0)
    config = _cold_model_config()
    assert seq <= config.max_seq_len, (
        f"sequence length {seq} exceeds max_seq_len {config.max_seq_len}"
    )

    network = _build_network(config)
    tokens = torch.randint(0, config.vocab_size, (batch, seq), dtype=torch.long)
    logits = network(tokens)

    assert torch.isfinite(logits).all(), (
        f"forward produced non-finite logits for batch={batch} seq={seq}"
    )


@pytest.mark.properties
@given(batch=st.integers(min_value=1, max_value=4), seq=st.integers(min_value=4, max_value=16))
@settings(max_examples=10, deadline=None)
def test_mind_network_state_dict_round_trip_under_fuzz(batch: int, seq: int) -> None:
    """Two networks built from the same seed/config must strict-load each other's state.

    This is the per-instance companion to invariant #6 (capture -> rebuild
    -> strict load byte-exact); it asserts that under any (batch, seq)
    shape, two independently constructed networks carry matching
    parameter buffers.
    """

    torch.manual_seed(0)
    config = _cold_model_config()
    assert seq <= config.max_seq_len, (
        f"sequence length {seq} exceeds max_seq_len {config.max_seq_len}"
    )

    net1 = _build_network(config)
    net2 = _build_network(config)

    reference_tokens = torch.randint(0, config.vocab_size, (batch, seq), dtype=torch.long)
    expected_logits = net1(reference_tokens)

    result = net2.load_state_dict(net1.state_dict(), strict=True)
    assert not result.missing_keys, f"missing keys after strict load: {result.missing_keys}"
    assert not result.unexpected_keys, (
        f"unexpected keys after strict load: {result.unexpected_keys}"
    )

    actual_logits = net2(reference_tokens)
    assert torch.allclose(actual_logits, expected_logits, atol=1e-6), (
        f"state-dict round trip is not byte-exact under fuzz (batch={batch}, seq={seq})"
    )

    del reference_tokens, expected_logits, actual_logits, result
