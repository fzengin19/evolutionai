"""Test the ``scripts._reprobe`` helper directly.

The helper is invoked from ``scripts/grow.py`` after every committed
growth so the next round's micro-batch stays inside the grown model's
real VRAM budget. It is deliberately pure:

* takes a planner callable that returns a typed ``ProbeVerdict``;
* binary-searches the largest micro-batch that fits;
* wraps the picked micro-batch in a fresh ``BatchPlan``;
* is OOM-safe: an all-OOM *verdict* range returns ``None`` and warns;
* §10.b: a planner that *raises* a non-OOM error surfaces a loud
  :class:`PlannerError` (it is NOT disguised as OOM).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import pytest

from evolutionai.core.types.records import BatchPlan

from scripts._reprobe import (
    PlannerError,
    ProbeVerdict,
    ProbeVerdictKind,
    reprobe_max_batch,
)


@dataclass
class FakePlanner:
    """Return FITS for batch <= ``max_ok`` and OOM above."""

    max_ok: int
    raise_at: set[int] = field(default_factory=set)

    def __call__(self, net: object, micro_batch: int) -> ProbeVerdict:
        del net
        if micro_batch in self.raise_at:
            raise RuntimeError(f"fake OOM at batch {micro_batch}")
        kind = (
            ProbeVerdictKind.FITS
            if micro_batch <= self.max_ok
            else ProbeVerdictKind.OOM
        )
        return ProbeVerdict(kind=kind, reason=f"batch={micro_batch}")


class _DummyNet:
    pass


def _base_plan(
    micro_batch: int = 8,
    target: int = 32,
    seq_len: int = 4,
) -> BatchPlan:
    return BatchPlan.build(
        target_tokens=target,
        micro_batch=micro_batch,
        seq_len=seq_len,
        accum_steps=math.ceil(target / (micro_batch * seq_len)),
    )


def test_reprobe_picks_largest_fitting_micro_batch() -> None:
    """Given: planner says 16 fits, 32 OOMs. Then: pick 16."""
    plan = _base_plan(micro_batch=4, target=64, seq_len=4)
    new_plan = reprobe_max_batch(
        net=_DummyNet(),
        current_plan=plan,
        planner=FakePlanner(max_ok=16),
        micro_batch_high=64,
        seq_len=4,
    )
    assert new_plan is not None
    assert new_plan.micro_batch == 16
    assert new_plan.target_tokens_per_step == 64
    assert new_plan.effective_tokens == 64


def test_reprobe_shrinks_when_planner_rejects_current_micro() -> None:
    """Given: current micro=32 no longer fits. Then: shrink to max fit."""
    seq_len = 4
    target = 32 * seq_len
    plan = _base_plan(micro_batch=32, target=target, seq_len=seq_len)
    new_plan = reprobe_max_batch(
        net=_DummyNet(),
        current_plan=plan,
        planner=FakePlanner(max_ok=8),
        min_micro_batch=1,
        micro_batch_high=64,
        seq_len=seq_len,
    )
    assert new_plan is not None
    assert new_plan.micro_batch == 8
    assert new_plan.target_tokens_per_step == target
    assert new_plan.accum_steps == math.ceil(target / (8 * seq_len))
    assert new_plan.effective_tokens >= target


def test_reprobe_preserves_effective_token_budget() -> None:
    """Given: target 48 and micro=8. Then: accum=2 and effective=64."""
    plan = _base_plan(micro_batch=4, target=48, seq_len=4)
    new_plan = reprobe_max_batch(
        net=_DummyNet(),
        current_plan=plan,
        planner=FakePlanner(max_ok=8),
        micro_batch_high=64,
        seq_len=4,
    )
    assert new_plan is not None
    assert new_plan.micro_batch == 8
    assert new_plan.target_tokens_per_step == 48
    assert new_plan.accum_steps == 2
    assert new_plan.effective_tokens == 64


def test_reprobe_returns_none_when_all_candidates_oom() -> None:
    """Given: every probe OOMs. Then: return None and warn."""
    plan = _base_plan(micro_batch=4, target=32, seq_len=4)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        new_plan = reprobe_max_batch(
            net=_DummyNet(),
            current_plan=plan,
            planner=FakePlanner(max_ok=0),
            micro_batch_high=8,
            seq_len=4,
        )
    assert new_plan is None
    assert any("OOM" in str(w.message) or "oom" in str(w.message)
               for w in caught), caught


def test_reprobe_raises_planner_error_on_non_oom_exception() -> None:
    """§10.b: a planner that RAISES a non-OOM error surfaces a loud
    ``PlannerError`` -- it is NOT disguised as OOM and does NOT return
    ``None``. (The post-commit closure is responsible for catching this
    and keeping the previous plan; the pure helper just raises.)
    """
    plan = _base_plan(micro_batch=4, target=32, seq_len=4)
    planner = FakePlanner(max_ok=8, raise_at={1, 2, 3, 4, 5, 6, 7, 8})
    # Assert the LOUD message contract, not just the exception type.
    with pytest.raises(PlannerError, match=r"micro_batch=.*RuntimeError"):
        reprobe_max_batch(
            net=_DummyNet(),
            current_plan=plan,
            planner=planner,
            micro_batch_high=8,
            seq_len=4,
        )


def test_reprobe_does_not_swallow_keyboard_interrupt() -> None:
    """§10.b: control-flow exceptions propagate untouched (not wrapped)."""

    def _interrupting_planner(net: object, micro_batch: int) -> ProbeVerdict:
        del net, micro_batch
        raise KeyboardInterrupt

    plan = _base_plan(micro_batch=4, target=32, seq_len=4)
    with pytest.raises(KeyboardInterrupt):
        reprobe_max_batch(
            net=_DummyNet(),
            current_plan=plan,
            planner=_interrupting_planner,
            micro_batch_high=8,
            seq_len=4,
        )


def test_reprobe_clamps_min_micro_batch_below_1() -> None:
    """The helper never returns ``micro_batch == 0``."""
    plan = _base_plan(micro_batch=8, target=32, seq_len=4)
    new_plan = reprobe_max_batch(
        net=_DummyNet(),
        current_plan=plan,
        planner=FakePlanner(max_ok=8),
        min_micro_batch=0,
        micro_batch_high=64,
        seq_len=4,
    )
    assert new_plan is not None
    assert new_plan.micro_batch >= 1


def test_reprobe_respects_explicit_min_micro_batch_floor() -> None:
    """Given an explicit floor, the helper never shrinks below it."""
    plan = _base_plan(micro_batch=32, target=128, seq_len=4)
    new_plan = reprobe_max_batch(
        net=_DummyNet(),
        current_plan=plan,
        planner=FakePlanner(max_ok=20),
        min_micro_batch=16,
        micro_batch_high=64,
        seq_len=4,
    )
    assert new_plan is not None
    assert new_plan.micro_batch >= 16
    assert new_plan.micro_batch == 20


def test_reprobe_single_candidate_range_fit() -> None:
    plan = _base_plan(micro_batch=4, target=16, seq_len=4)
    new_plan = reprobe_max_batch(
        net=_DummyNet(),
        current_plan=plan,
        planner=FakePlanner(max_ok=1),
        min_micro_batch=1,
        micro_batch_high=1,
        seq_len=4,
    )
    assert new_plan is not None
    assert new_plan.micro_batch == 1
    assert new_plan.accum_steps == 4


def test_reprobe_single_candidate_range_oom() -> None:
    plan = _base_plan(micro_batch=4, target=16, seq_len=4)
    new_plan = reprobe_max_batch(
        net=_DummyNet(),
        current_plan=plan,
        planner=FakePlanner(max_ok=0),
        min_micro_batch=1,
        micro_batch_high=1,
        seq_len=4,
    )
    assert new_plan is None


def test_reprobe_uses_probe_verdict_value_object() -> None:
    verdict = FakePlanner(max_ok=4)(_DummyNet(), 4)
    assert isinstance(verdict, ProbeVerdict)
    assert verdict.fits


def test_reprobe_rejects_invalid_seq_len() -> None:
    plan = _base_plan(micro_batch=4, target=16, seq_len=4)
    with pytest.raises(ValueError):
        reprobe_max_batch(
            net=_DummyNet(),
            current_plan=plan,
            planner=FakePlanner(max_ok=4),
            micro_batch_high=4,
            seq_len=0,
        )


def test_reprobe_rejects_invalid_micro_batch_high() -> None:
    plan = _base_plan(micro_batch=4, target=16, seq_len=4)
    with pytest.raises(ValueError):
        reprobe_max_batch(
            net=_DummyNet(),
            current_plan=plan,
            planner=FakePlanner(max_ok=4),
            micro_batch_high=0,
            seq_len=4,
        )


def test_reprobe_rejects_min_above_high() -> None:
    plan = _base_plan(micro_batch=4, target=16, seq_len=4)
    with pytest.raises(ValueError):
        reprobe_max_batch(
            net=_DummyNet(),
            current_plan=plan,
            planner=FakePlanner(max_ok=4),
            min_micro_batch=16,
            micro_batch_high=8,
            seq_len=4,
        )
