"""Plan §B1 -- ``BatchPlan`` frozen dataclass tests (value-object contract).

The dataclass is the public surface that ``apply_batch_plan`` and any
``BatchPlan``-aware consumer (checkpoint, resume, telemetry) reads.
Frozen=True + 5 required fields means: callers MUST build the value via
``build_batch_plan`` (or any helper that derives all 5 from policy), not
half-populate and patch later. These tests pin that contract.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, is_dataclass

import pytest

from evolutionai.core.types.records import BatchPlan


@pytest.mark.unit
def test_batch_plan_is_a_frozen_dataclass() -> None:
    plan = BatchPlan(
        micro_batch=4,
        accum_steps=8,
        seq_len=2048,
        target_tokens_per_step=65536,
        effective_tokens=65536,
    )

    assert is_dataclass(plan)
    assert type(plan).__dataclass_params__.frozen is True


@pytest.mark.unit
def test_batch_plan_field_names_are_exactly_five() -> None:
    """Public surface must stay at 5 fields. Adding a field is a contract
    change visible to checkpoint / run_state readers; consumers that
    construct from tuples will silently break. Pin the names + order so
    the breakage is loud (missing field) not silent (offset drift)."""

    names = [f.name for f in fields(BatchPlan)]
    assert names == [
        "micro_batch",
        "accum_steps",
        "seq_len",
        "target_tokens_per_step",
        "effective_tokens",
    ]


@pytest.mark.unit
def test_batch_plan_mutation_raises_frozen_instance_error() -> None:
    plan = BatchPlan(
        micro_batch=4,
        accum_steps=2,
        seq_len=128,
        target_tokens_per_step=1024,
        effective_tokens=1024,
    )

    with pytest.raises(FrozenInstanceError):
        plan.accum_steps = 99  # type: ignore[misc]


@pytest.mark.unit
def test_batch_plan_equality_is_value_based() -> None:
    a = BatchPlan(
        micro_batch=4,
        accum_steps=2,
        seq_len=128,
        target_tokens_per_step=1024,
        effective_tokens=1024,
    )
    b = BatchPlan(
        micro_batch=4,
        accum_steps=2,
        seq_len=128,
        target_tokens_per_step=1024,
        effective_tokens=1024,
    )

    assert a == b
    assert hash(a) == hash(b)


@pytest.mark.unit
def test_batch_plan_distinguishes_when_one_field_differs() -> None:
    base = dict(
        micro_batch=4,
        accum_steps=2,
        seq_len=128,
        target_tokens_per_step=1024,
        effective_tokens=1024,
    )

    for changed in base:
        other = dict(base)
        other[changed] = base[changed] + 1
        assert BatchPlan(**base) != BatchPlan(**other), (
            f"BatchPlan equality failed to distinguish on field {changed!r}"
        )