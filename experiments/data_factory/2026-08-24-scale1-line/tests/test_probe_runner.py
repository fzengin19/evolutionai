"""One probe: dock, measure, restore -- and the restore happening no matter what.

Protocol sections 4.1, 6 and 8.7. The properties worth testing are the ones
that would corrupt a whole campaign if they were wrong: that the base is put
back even when a probe raises, that the base arm is measured once per rung
rather than once per candidate, and that an unbuildable candidate is recorded
as data rather than propagated as an error.
"""
from __future__ import annotations

import math

import pytest

from scale1_line.probe_runner import (
    BaseArm,
    ProbeRunner,
    ProbeStatus,
    rung_index,
)
from scale1_line.row_contract import RANKING_RUNGS


class _Handle:
    """A dock handle shaped like the real one."""

    def __init__(self, *, identity=True, alive=True) -> None:
        self._identity = identity
        self._alive = alive
        self.undocked = False

    def identity_preserved(self) -> bool:
        return self._identity

    def island_parameters(self):
        return [_Param(0.5 if self._alive else 0.0)]

    def layer_parameters(self):
        return [self.island_parameters()]

    def gate_value(self) -> float:
        return 1e-4

    def undock(self) -> None:
        self.undocked = True


class _Param:
    def __init__(self, value: float) -> None:
        self.grad = _Grad(value)


class _Grad:
    def __init__(self, value: float) -> None:
        self._value = value

    def detach(self):
        return self

    def float(self):
        return self

    def pow(self, _):
        return self

    def sum(self):
        return self

    def item(self) -> float:
        return self._value

    def numel(self) -> int:
        return 1


class _Snapshot:
    def __init__(self, tag: str) -> None:
        self.tag = tag


class _Snap:
    def __init__(self, loss: float, lr: float = 1e-4) -> None:
        self.loss = loss
        self.lr = lr


class _Clock:
    def __init__(self) -> None:
        self._t = 0.0

    def __call__(self) -> float:
        self._t += 0.01
        return self._t


class Harness:
    """Records what the runner did, so ordering can be asserted."""

    def __init__(self, *, dock_raises=False, steps_run=None) -> None:
        self.calls: list[str] = []
        self.restored: list[_Snapshot] = []
        self.base_measurements = 0
        self.dock_raises = dock_raises
        self.steps_run = steps_run
        self.handle: _Handle | None = None
        self.fingerprint = "base_aaa"

    def capture(self):
        self.calls.append("capture")
        return _Snapshot("snap")

    def restore(self, snapshot):
        self.calls.append("restore")
        self.restored.append(snapshot)

    def dock(self, spec):
        self.calls.append("dock")
        if self.dock_raises:
            raise ValueError("this spec cannot be built at this dim")
        self.handle = _Handle()
        return self.handle

    def run_steps(self, *, steps, crn_seed, on_progress):
        self.calls.append("run_steps")
        actual = steps if self.steps_run is None else self.steps_run
        for index in range(actual):
            on_progress(_Snap(loss=3.0 - 0.01 * index))

    def base_forward(self, *, steps, crn_seed):
        self.base_measurements += 1
        self.calls.append("base_forward")
        return [3.0 - 0.005 * index for index in range(steps)]

    def base_fingerprint(self) -> str:
        return self.fingerprint

    def runner(self, **overrides) -> ProbeRunner:
        kwargs = dict(
            dock=self.dock,
            capture=self.capture,
            restore=self.restore,
            run_steps=self.run_steps,
            base_forward=self.base_forward,
            base_fingerprint=self.base_fingerprint,
            clock=_Clock(),
        )
        kwargs.update(overrides)
        return ProbeRunner(**kwargs)


def _probe(runner, *, candidate_id="cand_0", horizon=50, crn_seed=11):
    return runner.probe(
        candidate_id=candidate_id,
        spec={"depth": 1},
        horizon=horizon,
        crn_seed=crn_seed,
        tokens_per_step=32_768,
    )


def test_a_completed_probe_carries_both_arms_and_its_series():
    harness = Harness()
    result = _probe(harness.runner(), horizon=50)
    assert result.probe_status == ProbeStatus.COMPLETED
    assert len(result.base_loss_series) == 50
    assert len(result.series) == 50
    result.series.assert_aligned()


def test_the_base_is_restored_after_every_probe():
    harness = Harness()
    _probe(harness.runner())
    assert harness.calls[-1] == "restore"
    assert len(harness.restored) == 1


def test_the_base_is_restored_even_when_the_probe_raises():
    """A probe that damaged the chain it was measuring would corrupt every
    event after it."""
    harness = Harness()

    def exploding(*, steps, crn_seed, on_progress):
        harness.calls.append("run_steps")
        raise RuntimeError("CUDA out of memory")

    with pytest.raises(RuntimeError, match="out of memory"):
        _probe(harness.runner(run_steps=exploding))
    assert "restore" in harness.calls
    assert harness.handle is not None and harness.handle.undocked


def test_an_unbuildable_candidate_is_data_not_an_error():
    """How often the generator produces unbuildable blocks is itself a
    finding."""
    harness = Harness(dock_raises=True)
    result = _probe(harness.runner())
    assert result.probe_status == ProbeStatus.CONSTRUCT_FAILED
    assert result.constructed is False
    assert "cannot be built" in result.detail
    assert harness.calls[-1] == "restore"


def test_a_short_probe_is_marked_failed_rather_than_passed_off_as_complete():
    harness = Harness(steps_run=30)
    result = _probe(harness.runner(), horizon=50)
    assert result.probe_status == ProbeStatus.FAILED
    assert "30 of 50" in result.detail


def test_the_base_arm_is_measured_once_per_rung_not_once_per_candidate():
    """It is a property of the base state, the rung and the seed -- not of the
    candidate. Recomputing it per candidate would multiply the event's cost by
    the cohort size for an identical answer."""
    harness = Harness()
    runner = harness.runner()
    for index in range(8):
        _probe(runner, candidate_id=f"cand_{index}", horizon=50, crn_seed=11)
    assert harness.base_measurements == 1


def test_a_different_rung_or_seed_or_base_measures_a_new_arm():
    harness = Harness()
    runner = harness.runner()
    _probe(runner, horizon=50, crn_seed=11)
    _probe(runner, horizon=125, crn_seed=11)
    _probe(runner, horizon=50, crn_seed=12)
    harness.fingerprint = "base_bbb"
    _probe(runner, horizon=50, crn_seed=11)
    assert harness.base_measurements == 4


def test_the_arm_cache_keys_on_all_three_parts():
    arm = BaseArm()
    calls = {"n": 0}

    def measure():
        calls["n"] += 1
        return [1.0, 2.0]

    for _ in range(3):
        arm.get_or_measure(
            base_fingerprint="a", horizon=50, crn_seed=1, measure=measure
        )
    assert calls["n"] == 1
    arm.get_or_measure(base_fingerprint="b", horizon=50, crn_seed=1, measure=measure)
    assert calls["n"] == 2
    assert len(arm) == 2


def test_the_probe_block_carries_what_the_tooling_reads():
    harness = Harness()
    block = _probe(harness.runner(), horizon=50).as_probe_block()
    assert block["probe_status"] == ProbeStatus.COMPLETED
    assert block["steps_requested"] == 50
    assert len(block["crn_grown_loss_series"]) == 50
    assert len(block["crn_base_loss_series"]) == 50
    assert len(block["island_layer_grad_rms_series"]) == 50
    assert block["attached_loss_source"] == "island_only_optimizer"


def test_features_derive_from_the_stored_series():
    harness = Harness()
    result = _probe(harness.runner(), horizon=50)
    features = result.features()
    assert "loss_drop_vs_base_last_window" in features
    assert features["island_grad_alive_ratio"] == pytest.approx(1.0)


def test_a_construct_failure_derives_no_features_rather_than_zeros():
    harness = Harness(dock_raises=True)
    assert _probe(harness.runner()).features() == {}


def test_a_healthy_probe_reads_healthy():
    harness = Harness()
    result = _probe(harness.runner(), horizon=50)
    verdict = result.health(spike_bound=0.5)
    assert not verdict.hard_broken
    assert not verdict.quarantined


def test_an_unbuildable_candidate_reads_hard_broken():
    harness = Harness(dock_raises=True)
    verdict = _probe(harness.runner()).health(spike_bound=0.5)
    assert verdict.hard_broken
    assert verdict.as_row_blocks()["broken"]["construct_fail"] is True


def test_the_cost_summary_comes_from_the_probes_own_clock():
    harness = Harness()
    cost = _probe(harness.runner(), horizon=50).cost
    assert cost["step_time_mean_seconds"] is not None
    assert cost["throughput_tokens_per_second"] > 0


def test_the_rung_seed_pairs_candidates_within_a_rung_and_separates_rungs():
    """Every candidate at a rung sees the same text; every rung sees different
    text. That pairing is the whole basis of the drop."""
    rungs = [int(rung) for rung in RANKING_RUNGS]
    assert rung_index(50, rungs) == 0
    assert rung_index(1_000, rungs) == 3
    with pytest.raises(ValueError, match="is not one of the rungs"):
        rung_index(3_000, rungs)


def test_the_dock_time_loss_is_the_base_arms_first_reading():
    harness = Harness()
    result = _probe(harness.runner(), horizon=50)
    assert result.dock_time_loss == pytest.approx(result.base_loss_series[0])


def test_an_identity_violation_is_recorded_and_reads_hard_broken():
    harness = Harness()

    def dock_without_identity(spec):
        harness.calls.append("dock")
        harness.handle = _Handle(identity=False)
        return harness.handle

    result = _probe(harness.runner(dock=dock_without_identity))
    assert result.identity_preserved is False
    verdict = result.health(spike_bound=0.5)
    assert verdict.hard_broken
    assert verdict.as_row_blocks()["broken"]["identity_fail"] is True
