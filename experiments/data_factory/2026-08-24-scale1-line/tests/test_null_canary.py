"""The null canary: does the instrument read zero on a zero input?

Protocol phase B requires the canary to read zero on a synthetic fixture. It
is also exercised on the REAL device against the library's own mask wrapper,
because the property that makes it inert -- the wrapper short-circuiting to
the base branch at gate zero -- is a property of that wrapper, not of this
line's arithmetic, and a synthetic stand-in could not test it.
"""
from __future__ import annotations

import pytest

from scale1_line.null_canary import (
    CANARY_CANDIDATE_ID,
    EXPECTED_DROP,
    INERT_GATE_VALUE,
    CanaryFailure,
    build,
    check,
    enforce,
    island_parameters,
)

CLEAN = dict(
    event_index=3,
    base_loss_series=[3.0, 2.9, 2.8],
    grown_loss_series=[3.0, 2.9, 2.8],
    measured_drop=0.0,
    island_parameter_count=0,
    gate_value=0.0,
)


def test_an_inert_dock_reads_exactly_zero():
    reading = check(**CLEAN)
    assert reading.passed
    assert reading.measured_drop == EXPECTED_DROP
    assert reading.series_identical
    assert enforce(reading) is reading


def test_a_nonzero_drop_fails_loudly():
    reading = check(**{**CLEAN, "measured_drop": 1e-12})
    assert not reading.passed
    assert "not exactly" in reading.detail
    with pytest.raises(CanaryFailure, match="must not continue"):
        enforce(reading)


def test_a_drifting_series_fails_even_if_the_drop_rounds_to_zero():
    """The series check catches misalignment the scalar drop can hide."""
    reading = check(
        **{
            **CLEAN,
            "grown_loss_series": [3.0, 2.8, 2.9],
            "measured_drop": 0.0,
        }
    )
    assert not reading.passed
    assert "not identical" in reading.detail


def test_a_misaligned_length_fails():
    reading = check(**{**CLEAN, "grown_loss_series": [3.0, 2.9]})
    assert not reading.passed


def test_an_unmeasurable_drop_fails_rather_than_passing_quietly():
    for value in (None, float("nan"), float("inf")):
        reading = check(**{**CLEAN, "measured_drop": value})
        assert not reading.passed
        assert "not a finite number" in reading.detail


def test_any_trainable_parameter_fails_the_check():
    """If the optimizer would receive anything, the block is not inert."""
    reading = check(**{**CLEAN, "island_parameter_count": 1})
    assert not reading.passed
    assert "must contribute none" in reading.detail


def test_an_open_gate_fails_the_check():
    reading = check(**{**CLEAN, "gate_value": 1e-4})
    assert not reading.passed
    assert "not the inert" in reading.detail


def test_a_failed_reading_is_still_recordable_before_it_raises():
    """The reading is the most useful row the factory can produce here; losing
    it to the exception that reports it would be a poor trade."""
    reading = check(**{**CLEAN, "measured_drop": 0.5})
    block = reading.as_event_block()
    assert block["candidate_id"] == CANARY_CANDIDATE_ID
    assert block["passed"] is False
    assert block["measured_drop"] == 0.5
    assert block["expected_drop"] == EXPECTED_DROP
    with pytest.raises(CanaryFailure):
        enforce(reading)


# --------------------------------------------------------------------------
# The real wrapper, on the real device
# --------------------------------------------------------------------------

torch = pytest.importorskip("torch")


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="protocol H13: the inert-dock property belongs to the real wrapper on the real device",
)
def test_the_real_wrapper_is_inert_at_gate_zero():
    """The property the canary rests on: at gate zero the library's own mask
    wrapper skips the added branch entirely, so the grown forward IS the base
    forward -- bit for bit, not approximately."""
    from evolutionai.model.block import Block
    from evolutionai.model.wrappers.masked_block import MaskedBlock

    torch.manual_seed(0)
    dim = 64
    spec = dict(
        dim=dim,
        n_heads=2,
        head_dim=32,
        position="rope",
        attention="softmax",
        ffn="swiglu",
        norm="pre_rms",
        cross="none",
    )
    base_block = Block(**spec).cuda()
    inert_block = Block(**spec).cuda()

    wrapper = build(base_block, inert_block, MaskedBlock)

    # Nothing for an optimizer to receive.
    assert island_parameters(wrapper) == []
    # `gate_effective_value()` is the library's own reader; the private
    # `_mask_val` it caches is not a contract.
    assert wrapper.gate_effective_value() == INERT_GATE_VALUE

    x = torch.randn(2, 16, dim, device="cuda")
    with torch.no_grad():
        base_out = base_block(x)
        grown_out = wrapper(x)
    assert torch.equal(base_out, grown_out), (
        "the inert dock changed the forward; the canary would not be measuring "
        "a zero input"
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="protocol H13: real device",
)
def test_an_inert_dock_produces_an_identical_loss_series_and_a_zero_drop():
    """End to end on the device: dock the canary, run a few forward passes on
    common batches, and confirm the drop the line would record is exactly zero."""
    from evolutionai.model.block import Block
    from evolutionai.model.wrappers.masked_block import MaskedBlock

    from scale1_line.features import raw_loss_drop

    torch.manual_seed(1)
    dim = 64
    spec = dict(
        dim=dim,
        n_heads=2,
        head_dim=32,
        position="rope",
        attention="softmax",
        ffn="swiglu",
        norm="pre_rms",
        cross="none",
    )
    base_block = Block(**spec).cuda()
    wrapper = build(base_block, Block(**spec).cuda(), MaskedBlock)

    base_series: list[float] = []
    grown_series: list[float] = []
    for step in range(6):
        # The same batch to both arms -- common random numbers, which is the
        # whole reason a level shift cancels.
        torch.manual_seed(100 + step)
        x = torch.randn(2, 16, dim, device="cuda")
        with torch.no_grad():
            base_series.append(float(base_block(x).square().mean()))
            grown_series.append(float(wrapper(x).square().mean()))

    reading = check(
        event_index=0,
        base_loss_series=base_series,
        grown_loss_series=grown_series,
        measured_drop=raw_loss_drop(base_series, grown_series),
        island_parameter_count=len(island_parameters(wrapper)),
        gate_value=wrapper.gate_effective_value(),
    )
    assert reading.passed, reading.detail
    assert enforce(reading).measured_drop == 0.0
