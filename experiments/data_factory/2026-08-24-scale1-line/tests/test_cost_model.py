"""The analytic cost family, checked against hand-computed values.

Protocol phase B requires the analytic cost model to match a hand-computed
FLOP count for two known block types. The hand computation is written out in
each test so the expectation is auditable rather than a number someone once
printed.
"""
from __future__ import annotations

import pytest

from scale1_line.cost_model import (
    BYTES_PER_ELEMENT,
    SPARSE_ATTENDED_FRACTION,
    KVGrowthClass,
    attention_flops_per_token,
    build,
    decompose_memory,
    ffn_flops_per_token,
    kv_growth_class,
    state_bytes_per_token,
)

# The scale-1 anchor: dim 192, 3 heads of 64, sequence 256.
DIM = 192
N_HEADS = 3
HEAD_DIM = 64
SEQ_LEN = 256
INNER = N_HEADS * HEAD_DIM  # 192


def test_softmax_attention_matches_the_hand_computation():
    # projections: 4 matmuls of dim x inner, 2 FLOPs each
    #            = 4 * 2 * 192 * 192            = 294,912
    # map:         2 matmuls of inner x seq_len, 2 FLOPs each
    #            = 2 * 2 * 192 * 256            = 196,608
    expected = 4 * 2 * DIM * INNER + 2 * 2 * INNER * SEQ_LEN
    assert expected == 491_520
    assert attention_flops_per_token(
        attention_kind="softmax",
        dim=DIM,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
        seq_len=SEQ_LEN,
    ) == pytest.approx(expected)


def test_a_constant_state_block_has_no_sequence_term():
    """A mamba-family block's cost per token does not depend on how long the
    context is. That is the whole point of recording the growth class."""
    short = attention_flops_per_token(
        attention_kind="mamba2",
        dim=DIM,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
        seq_len=256,
    )
    long = attention_flops_per_token(
        attention_kind="mamba2",
        dim=DIM,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
        seq_len=8192,
    )
    assert short == long
    # projections + one state touch per token: 294,912 + 2 * 192
    assert short == pytest.approx(4 * 2 * DIM * INNER + 2 * INNER)


def test_softmax_cost_grows_with_context_and_mamba_does_not():
    def cost(kind: str, seq_len: int) -> float:
        return attention_flops_per_token(
            attention_kind=kind,
            dim=DIM,
            n_heads=N_HEADS,
            head_dim=HEAD_DIM,
            seq_len=seq_len,
        )

    assert cost("softmax", 8192) > cost("softmax", 256)
    assert cost("mamba", 8192) == cost("mamba", 256)


def test_differential_attention_doubles_its_map_and_its_cache():
    single = attention_flops_per_token(
        attention_kind="softmax",
        dim=DIM,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
        seq_len=SEQ_LEN,
    )
    doubled = attention_flops_per_token(
        attention_kind="differential",
        dim=DIM,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
        seq_len=SEQ_LEN,
    )
    projection = 4 * 2 * DIM * INNER
    assert doubled - projection == pytest.approx(2 * (single - projection))
    assert state_bytes_per_token(
        attention_kind="differential", n_heads=N_HEADS, head_dim=HEAD_DIM, depth=1
    ) == 2 * state_bytes_per_token(
        attention_kind="softmax", n_heads=N_HEADS, head_dim=HEAD_DIM, depth=1
    )


def test_sparse_attention_attends_to_a_recorded_fraction():
    dense = attention_flops_per_token(
        attention_kind="softmax",
        dim=DIM,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
        seq_len=SEQ_LEN,
    )
    sparse = attention_flops_per_token(
        attention_kind="sparse",
        dim=DIM,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
        seq_len=SEQ_LEN,
    )
    projection = 4 * 2 * DIM * INNER
    assert sparse - projection == pytest.approx(
        SPARSE_ATTENDED_FRACTION * (dense - projection)
    )


def test_a_gated_ffn_matches_the_hand_computation():
    # swiglu: 3 projections of dim x hidden, 2 FLOPs each, hidden = 192 * 3
    # = 3 * 2 * 192 * 576 = 663,552
    expected = 3 * 2 * DIM * (DIM * 3)
    assert expected == 663_552
    assert ffn_flops_per_token(
        ffn_kind="swiglu", dim=DIM, hidden_mult=3.0
    ) == pytest.approx(expected)
    # vanilla has two projections, not three.
    assert ffn_flops_per_token(
        ffn_kind="vanilla", dim=DIM, hidden_mult=3.0
    ) == pytest.approx(2 * 2 * DIM * (DIM * 3))


def test_the_growth_class_is_recorded_per_family():
    assert kv_growth_class("softmax") is KVGrowthClass.LINEAR_IN_CONTEXT
    assert kv_growth_class("mamba3") is KVGrowthClass.CONSTANT
    assert kv_growth_class("gdn") is KVGrowthClass.CONSTANT
    assert kv_growth_class("sparse") is KVGrowthClass.SUBLINEAR_IN_CONTEXT


def test_an_unknown_attention_kind_raises_rather_than_defaulting():
    """Defaulting would understate the serving cost of exactly the blocks we
    know least about."""
    with pytest.raises(ValueError, match="unknown attention kind"):
        kv_growth_class("something_new")


def test_a_constant_state_block_adds_no_bytes_per_token():
    assert (
        state_bytes_per_token(
            attention_kind="mamba", n_heads=N_HEADS, head_dim=HEAD_DIM, depth=4
        )
        == 0
    )
    cached = state_bytes_per_token(
        attention_kind="softmax", n_heads=N_HEADS, head_dim=HEAD_DIM, depth=4
    )
    assert cached == 2 * INNER * BYTES_PER_ELEMENT * 4


def test_the_whole_family_builds_from_a_spec_alone():
    """Available at PROPOSAL stage -- before a single step is spent."""
    model = build(
        attention_kind="softmax",
        ffn_kind="swiglu",
        dim=DIM,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
        ffn_hidden_mult=3.0,
        depth=2,
        seq_len=SEQ_LEN,
        trainable_params=2_509_263,
    )
    assert model.flops_per_token == pytest.approx(2 * (491_520 + 663_552))
    assert model.attention_flops_per_token == pytest.approx(2 * 491_520)
    assert model.ffn_flops_per_token == pytest.approx(2 * 663_552)
    assert model.kv_growth_class == "linear_in_context"
    assert model.parameter_bytes == 2_509_263 * BYTES_PER_ELEMENT
    assert model.model_is_analytic is True
    assert set(model.as_row_block()) == {
        "flops_per_token",
        "attention_flops_per_token",
        "ffn_flops_per_token",
        "state_bytes_per_token",
        "kv_growth_class",
        "parameter_bytes",
        "model_is_analytic",
    }


def test_two_blocks_with_equal_parameters_can_differ_enormously_in_serving_cost():
    """The distinction the current data cannot see at all (protocol 5.D)."""
    common = dict(
        ffn_kind="swiglu",
        dim=DIM,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
        ffn_hidden_mult=3.0,
        depth=1,
        seq_len=8192,
        trainable_params=1_000_000,
    )
    cached = build(attention_kind="softmax", **common)
    recurrent = build(attention_kind="mamba2", **common)
    assert cached.parameter_bytes == recurrent.parameter_bytes
    assert cached.state_bytes_per_token > 0
    assert recurrent.state_bytes_per_token == 0
    assert cached.flops_per_token > recurrent.flops_per_token


def test_memory_decomposes_into_three_parts():
    decomposed = decompose_memory(
        peak_reserved_bytes=1_000,
        parameter_bytes=400,
        optimizer_state_bytes=300,
    )
    assert decomposed["activation_bytes"] == 300
    assert decomposed["decomposition_inconsistent"] is False


def test_an_impossible_decomposition_is_flagged_not_hidden():
    decomposed = decompose_memory(
        peak_reserved_bytes=100, parameter_bytes=400, optimizer_state_bytes=300
    )
    assert decomposed["activation_bytes"] == 0
    assert decomposed["decomposition_inconsistent"] is True
