"""Plan §B1 -- ``evolutionai.training.batch_policy`` math helper tests.

The helper is pure math: given (target_tokens, micro_batch, seq_len) it
derives a ``BatchPlan`` whose effective tokens meet or exceed the target.
No CUDA, no subprocess, no globals. The tests pin:

- exact divisibility:     micro * accum * seq == target
- non-divisible target:   micro * accum * seq >= target  (ceil, never round down)
- boundary:               target < micro * seq            -> accum = 1 (back-compat)
- invariants:             accum >= 1; all outputs positive
- validation:             non-positive inputs raise immediately
"""

from __future__ import annotations

import pytest

from evolutionai.core.types.records import BatchPlan
from evolutionai.training.batch_policy import (
    build_batch_plan,
    derive_accum_steps,
    effective_tokens,
)


@pytest.mark.unit
def test_effective_tokens_is_product_of_three_inputs() -> None:
    assert effective_tokens(micro_batch=4, accum_steps=8, seq_len=2048) == 4 * 8 * 2048
    assert effective_tokens(micro_batch=1, accum_steps=1, seq_len=1) == 1
    assert effective_tokens(micro_batch=32, accum_steps=4, seq_len=512) == 65536


@pytest.mark.unit
@pytest.mark.parametrize(
    ("micro", "accum", "seq"),
    [(0, 1, 128), (1, 0, 128), (1, 1, 0), (-1, 1, 128), (1, -1, 128), (1, 1, -128)],
)
def test_effective_tokens_rejects_non_positive_inputs(
    micro: int, accum: int, seq: int
) -> None:
    with pytest.raises(ValueError):
        effective_tokens(micro_batch=micro, accum_steps=accum, seq_len=seq)


@pytest.mark.unit
def test_derive_accum_steps_exact_divisibility() -> None:
    """target == micro * seq * K  =>  accum = K (no headroom)."""

    assert derive_accum_steps(target_tokens=65536, micro_batch=32, seq_len=2048) == 1
    assert derive_accum_steps(target_tokens=131072, micro_batch=32, seq_len=2048) == 2
    assert derive_accum_steps(target_tokens=524288, micro_batch=32, seq_len=2048) == 8


@pytest.mark.unit
def test_derive_accum_steps_rounds_up_never_down() -> None:
    """target not exactly divisible => ceil, not floor.

    With target=100_000, micro=32, seq=2048:
        micro * seq = 65536.  ceil(100000 / 65536) = 2  (effective = 131072).
    If the helper floored, accum would be 1 and effective would fall below
    target -- silently violating the campaign contract.
    """

    accum = derive_accum_steps(target_tokens=100_000, micro_batch=32, seq_len=2048)
    assert accum == 2
    assert effective_tokens(32, accum, 2048) >= 100_000


@pytest.mark.unit
def test_derive_accum_steps_target_below_micro_seq_floors_to_one() -> None:
    """When the campaign target is smaller than a single micro-batch's tokens,
    the helper must still produce a valid plan (accum = 1, no divide-by-zero
    or 0 round-up).  Plan §B1 rule: ``accum_steps = max(1, ceil(...))``."""

    accum = derive_accum_steps(target_tokens=1024, micro_batch=32, seq_len=2048)
    assert accum == 1
    assert effective_tokens(32, accum, 2048) == 65536


@pytest.mark.unit
def test_derive_accum_steps_is_pure_deterministic() -> None:
    args = (100_000, 32, 2048)
    a = derive_accum_steps(*args)
    b = derive_accum_steps(*args)
    assert a == b


@pytest.mark.unit
@pytest.mark.parametrize(
    ("target", "micro", "seq"),
    [(0, 32, 2048), (-1, 32, 2048), (65536, 0, 2048), (65536, 32, 0)],
)
def test_derive_accum_steps_rejects_invalid_inputs(
    target: int, micro: int, seq: int
) -> None:
    with pytest.raises(ValueError):
        derive_accum_steps(target_tokens=target, micro_batch=micro, seq_len=seq)


@pytest.mark.unit
def test_build_batch_plan_returns_frozen_batch_plan_instance() -> None:
    plan = build_batch_plan(target_tokens=65536, micro_batch=32, seq_len=2048)

    assert isinstance(plan, BatchPlan)


@pytest.mark.unit
def test_build_batch_plan_fields_are_consistent() -> None:
    """The 5 fields of the returned plan must be self-consistent:

    - effective_tokens = micro_batch * accum_steps * seq_len
    - accum_steps = derive_accum_steps(target, micro, seq)
    - target_tokens_per_step is preserved verbatim (policy may overshoot)
    """

    plan = build_batch_plan(
        target_tokens=100_000, micro_batch=32, seq_len=2048
    )

    assert plan.micro_batch == 32
    assert plan.seq_len == 2048
    assert plan.target_tokens_per_step == 100_000
    assert plan.accum_steps == 2
    assert plan.effective_tokens == 32 * 2 * 2048
    assert plan.effective_tokens >= plan.target_tokens_per_step


@pytest.mark.unit
def test_build_batch_plan_invariant_effective_meets_or_exceeds_target() -> None:
    """Property-style invariant: for any positive input triple, the resulting
    ``effective_tokens`` must be >= ``target_tokens_per_step``.  This is
    the campaign contract (ceil, not round-down)."""

    for target in (1, 1024, 65536, 100_000, 1_000_000):
        for micro in (1, 4, 32, 64):
            for seq in (128, 512, 2048):
                plan = build_batch_plan(
                    target_tokens=target, micro_batch=micro, seq_len=seq
                )
                assert plan.effective_tokens >= plan.target_tokens_per_step, (
                    f"effective_tokens ({plan.effective_tokens}) below target "
                    f"({plan.target_tokens_per_step}) for "
                    f"target={target} micro={micro} seq={seq}"
                )


@pytest.mark.unit
def test_build_batch_plan_is_pure_deterministic() -> None:
    a = build_batch_plan(target_tokens=100_000, micro_batch=32, seq_len=2048)
    b = build_batch_plan(target_tokens=100_000, micro_batch=32, seq_len=2048)

    assert a == b


@pytest.mark.unit
def test_build_batch_plan_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        build_batch_plan(target_tokens=0, micro_batch=32, seq_len=2048)
    with pytest.raises(ValueError):
        build_batch_plan(target_tokens=65536, micro_batch=0, seq_len=2048)
    with pytest.raises(ValueError):
        build_batch_plan(target_tokens=65536, micro_batch=32, seq_len=0)