"""One probe: dock, measure, restore -- and the restore happening no matter what.

Protocol sections 4.1, 6 and 8.7. The properties worth testing are the ones
that would corrupt a whole campaign if they were wrong: that the base is put
back even when a probe raises, that the base arm is measured once per rung
rather than once per candidate, and that an unbuildable candidate is recorded
as data rather than propagated as an error.
"""
from __future__ import annotations

import math
import pathlib
import tempfile

import pytest

from scale1_line.capability_probe import SetScore
from scale1_line.probe_runner import (
    BaseArm,
    ProbeRunner,
    ProbeStatus,
    rung_index,
)
from scale1_line.row_contract import RANKING_RUNGS, Horizon, MeasurementStatus
from scale1_line.side_store import SideStore

#: The fixed diagnostic batch of section 9.6. A sentinel rather than real
#: tokens: what these tests check is that it REACHES the sampler, which is the
#: wiring that decides whether the activation series is comparable at all.
_DIAGNOSTIC_BATCH = ("diagnostic-batch", 900000000)


def _fresh_store() -> SideStore:
    """A real store on a real filesystem -- H13, and it exercises the packing."""
    return SideStore(pathlib.Path(tempfile.mkdtemp()) / "store")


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

    def __init__(
        self, *, dock_raises=False, steps_run=None, sample_is_empty=False
    ) -> None:
        self.calls: list[str] = []
        self.restored: list[_Snapshot] = []
        self.base_measurements = 0
        self.dock_raises = dock_raises
        self.steps_run = steps_run
        self.sample_is_empty = sample_is_empty
        self.handle: _Handle | None = None
        self.fingerprint = "base_aaa"
        self.sampled_batches: list[object] = []
        self.store = _fresh_store()
        self.memory_reads = 0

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

    def run_steps(self, *, steps, crn_seed, on_progress, pre_projection_observer):
        self.calls.append("run_steps")
        self.pre_projection_observer = pre_projection_observer
        actual = steps if self.steps_run is None else self.steps_run
        for index in range(actual):
            on_progress(_Snap(loss=3.0 - 0.01 * index))

    def base_forward(self, *, steps, crn_seed):
        self.base_measurements += 1
        self.calls.append("base_forward")
        return [3.0 - 0.005 * index for index in range(steps)]

    def base_fingerprint(self) -> str:
        return self.fingerprint

    def activation_sample(self, handle, batch):
        """A block that shrinks its input a little -- a plausible reading."""
        self.calls.append("activation_sample")
        self.sampled_batches.append(batch)
        if self.sample_is_empty:
            return None
        block_input = [[1.0, 0.0], [0.0, 1.0]]
        block_output = [[0.9, 0.1], [0.1, 0.9]]
        return block_input, block_output

    def score_capability(self, *, handle, set_names):
        self.calls.append("score_capability")
        return [
            SetScore(
                name=name,
                n_pairs=24,
                n_scored=24,
                accuracy=0.6,
                chance_baseline=0.5,
                standard_error=0.1,
                delta_vs_base=0.02,
                adequately_powered=False,
            )
            for name in set_names
        ]

    def read_memory(self):
        self.calls.append("read_memory")
        # A distinct, increasing reading per call, so a test can tell the four
        # section 6.4 moments apart by their VALUES. A constant would let a
        # reordered trace pass.
        self.memory_reads += 1
        return {
            "allocated_bytes": 1_000_000 * self.memory_reads,
            "peak_reserved_bytes": 6_000_000_000,
            "parameter_bytes": 400_000_000,
            "optimizer_state_bytes": 800_000_000,
        }

    def runner(self, **overrides) -> ProbeRunner:
        kwargs = dict(
            dock=self.dock,
            capture=self.capture,
            restore=self.restore,
            run_steps=self.run_steps,
            base_forward=self.base_forward,
            base_fingerprint=self.base_fingerprint,
            activation_sample=self.activation_sample,
            diagnostic_batch=_DIAGNOSTIC_BATCH,
            score_capability=self.score_capability,
            read_memory=self.read_memory,
            side_store=self.store,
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
    # The last call that TOUCHES THE BASE. The section 6.4 trace reads memory
    # after the restore -- deliberately, since only then does the difference
    # from `before_dock` mean "what this probe failed to give back" -- and
    # that read changes nothing.
    touching = [call for call in harness.calls if call != "read_memory"]
    assert touching[-1] == "restore"
    assert len(harness.restored) == 1


def test_the_runner_forwards_the_pre_projection_observer():
    """E4 collects nothing unless this hook is handed down.

    Asserted because the failure is silent: without the observer the gate's
    pre-projection series is simply empty, every row still validates, and the
    run looks complete -- the shape of defect this line keeps producing.
    """
    harness = Harness()
    _probe(harness.runner())
    assert getattr(harness, "pre_projection_observer", None) is not None, (
        "the probe runner did not pass the pre-projection observer to run_steps"
    )
    assert callable(harness.pre_projection_observer)


def test_the_base_is_restored_even_when_the_probe_raises():
    """A probe that damaged the chain it was measuring would corrupt every
    event after it."""
    harness = Harness()

    def exploding(*, steps, crn_seed, on_progress, pre_projection_observer):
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
    # The last call that TOUCHES THE BASE. The section 6.4 trace reads memory
    # after the restore -- deliberately, since only then does the difference
    # from `before_dock` mean "what this probe failed to give back" -- and
    # that read changes nothing.
    touching = [call for call in harness.calls if call != "read_memory"]
    assert touching[-1] == "restore"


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


# --------------------------------------------------------------------------
# The three families that can only be read while the candidate is docked.
#
# Every test below fails if the measurement is removed while the bookkeeping
# stays -- which is the failure this line keeps producing and the only reason
# these are separate tests rather than assertions inside the ones above.
# --------------------------------------------------------------------------


def test_the_representation_is_read_while_the_candidate_is_still_docked():
    """Ordering, not presence. After `restore` the block is gone, so a reading
    taken afterwards would describe the BASE and quietly look like a valid
    measurement of the candidate."""
    harness = Harness()
    result = _probe(harness.runner(), horizon=50)

    assert result.representation["status"] == MeasurementStatus.MEASURED.value
    order = harness.calls
    assert order.index("activation_sample") < order.index("restore")
    assert order.index("read_memory") < order.index("restore")
    # The LAST sample, not the first. Step 0 of the section 9.6 schedule is a
    # deliberate dock-time reading; the family's headline is the one taken
    # after the probe, and only that one is what this test is about.
    last_sample = len(order) - 1 - order[::-1].index("activation_sample")
    assert order.index("run_steps") < last_sample, (
        "the representation must describe the block AFTER its probe, not at dock time"
    )


def test_a_completed_probe_carries_a_real_representation_reading():
    harness = Harness()
    result = _probe(harness.runner(), horizon=50)

    block = result.representation
    assert block["sample_size"] > 0 and block["output_dimension"] > 0
    assert block["input_output_cosine"] is not None
    assert block["relative_residual_norm"] is not None
    assert block["effective_rank"] is not None


def test_an_empty_activation_sample_is_recorded_as_unmeasurable_not_as_zero():
    """A handle that cannot produce a sample yields a REASON, never a block of
    zeros that reads like a pass-through block."""
    harness = Harness(sample_is_empty=True)
    result = _probe(harness.runner(), horizon=50)

    block = result.representation
    assert block["status"] == MeasurementStatus.NOT_MEASURABLE.value
    assert block["reason"]
    assert block["sample_size"] is None


def test_the_capability_suite_follows_the_horizon_and_not_the_caller():
    """N50 schedules no sets; N125 schedules the four Turkish ones."""
    harness = Harness()

    screen = _probe(harness.runner(), horizon=int(Horizon.N50))
    assert screen.capability["status"] == MeasurementStatus.NOT_SCHEDULED.value
    assert "score_capability" not in harness.calls

    harness = Harness()
    deeper = _probe(harness.runner(), horizon=int(Horizon.N125))
    assert deeper.capability["status"] == MeasurementStatus.MEASURED.value
    assert "score_capability" in harness.calls
    scored = deeper.capability["sets"]
    for name in ("makulluk_tr", "dunya_bilgisi_tr", "tutarlilik_tr", "winograd_tr"):
        assert name in scored, f"{name} is scheduled at N125 and was not scored"
    assert "pooled_tr" in scored, (
        "the pooled score is the primary Turkish signal and must never be "
        "absent while its four diagnostics are present"
    )


def test_the_large_capability_sets_join_only_at_the_deep_horizons():
    harness = Harness()
    at_125 = _probe(harness.runner(), horizon=int(Horizon.N125))
    assert "blimp" not in at_125.capability["sets"]

    harness = Harness()
    at_400 = _probe(harness.runner(), horizon=int(Horizon.N400))
    assert "blimp" in at_400.capability["sets"]
    assert "turblimp" in at_400.capability["sets"]


def test_a_scorer_that_fails_is_recorded_as_unmeasurable_with_its_reason():
    harness = Harness()

    def failing_scorer(*, handle, set_names):
        raise RuntimeError("the pair set is missing from disk")

    result = _probe(
        harness.runner(score_capability=failing_scorer), horizon=int(Horizon.N125)
    )
    block = result.capability
    assert block["status"] == MeasurementStatus.NOT_MEASURABLE.value
    assert "missing from disk" in block["reason"]
    assert block["sets"] == {}


def test_an_unbuildable_candidate_reports_both_families_honestly():
    """Not scheduled BEATS not measurable: at N50 nobody is scored, so an
    unbuildable candidate's capability block reads not_scheduled like every
    other N50 row, while its representation says it could not be sampled."""
    harness = Harness(dock_raises=True)
    result = _probe(harness.runner(), horizon=int(Horizon.N50))

    assert result.capability["status"] == MeasurementStatus.NOT_SCHEDULED.value
    assert result.representation["status"] == MeasurementStatus.NOT_MEASURABLE.value
    assert "did not construct" in result.representation["reason"]


def test_the_memory_peak_is_split_rather_than_recorded_as_one_number():
    """One opaque peak cannot separate a block that is expensive to HOLD from
    one that is expensive to RUN."""
    harness = Harness()
    result = _probe(harness.runner(), horizon=50)

    memory = result.memory
    assert memory is not None
    assert memory["activation_bytes"] == (
        memory["peak_reserved_bytes"]
        - memory["parameter_bytes"]
        - memory["optimizer_state_bytes"]
    )
    assert memory["decomposition_inconsistent"] is False


def test_a_memory_reader_that_cannot_answer_yields_no_block_rather_than_zeros():
    harness = Harness()

    def failing_reader():
        raise RuntimeError("no CUDA context in this scope")

    result = _probe(harness.runner(read_memory=failing_reader), horizon=50)
    assert result.memory is None, (
        "a memory block of zeros would read as a free block, which is the "
        "opposite of what an unanswerable reader means"
    )


def test_identity_deviation_separates_a_measured_zero_from_nobody_looking():
    """L7. The boolean is a verdict; the magnitude is the measurement.

    Two candidates can both report `identity_preserved=True` while one sat on
    the tolerance edge and the other was exact. The distance between them is
    the entire content of "function-preserving", and the boolean destroys it.

    The second half matters just as much: a dock that CANNOT report a deviation
    must not produce a block that reads like a measured zero. `max_abs = 0.0`
    means the dock was proved exact; an absent block means nobody looked.
    """
    from scale1_line.probe_runner import _identity_deviation
    from scale1_line.row_contract import MeasurementStatus

    class _Reporting:
        def identity_deviation(self):
            return {
                "max_abs": 3.5e-7,
                "mean_abs": 1.1e-8,
                "relative": 4.2e-9,
                "tolerance": 1e-6,
            }

    class _Exact:
        def identity_deviation(self):
            return {"max_abs": 0.0, "mean_abs": 0.0, "relative": 0.0, "tolerance": 1e-6}

    class _Silent:
        pass

    class _Raising:
        def identity_deviation(self):
            raise RuntimeError("the snapshot is gone")

    edge = _identity_deviation(_Reporting())
    assert edge["status"] == MeasurementStatus.MEASURED.value
    assert edge["max_abs"] == 3.5e-7
    assert edge["tolerance"] == 1e-6

    exact = _identity_deviation(_Exact())
    assert exact["status"] == MeasurementStatus.MEASURED.value
    assert exact["max_abs"] == 0.0

    # The distinction the boolean cannot express: both of the above would have
    # reported identity_preserved=True.
    assert edge["max_abs"] != exact["max_abs"]

    for handle in (_Silent(), _Raising()):
        absent = _identity_deviation(handle)
        assert absent["status"] == MeasurementStatus.NOT_MEASURABLE.value
        assert absent["reason"], (
            "an unmeasurable deviation must say why, or a reader cannot tell "
            "it apart from a dock that measured zero"
        )
        assert "max_abs" not in absent, (
            "an absent measurement must not carry a number that reads as one"
        )


def test_the_probe_block_carries_the_identity_measurement_not_just_the_verdict():
    """A measurement that never reaches the row was not collected."""
    harness = Harness()
    result = _probe(harness.runner())
    block = result.as_probe_block()
    assert "identity_preserved" in block
    assert "identity_deviation" in block, (
        "the deviation is measured and then dropped before the row, which is "
        "this line's recurring defect"
    )


def test_large_capability_pairs_reach_a_real_store_through_the_runner():
    """The wire-through, not just the split.

    `as_row_block` is tested on its own, but a delegation that never happens
    produces a row saying "no side store was supplied" for every candidate --
    which validates, reads as a deliberate configuration, and loses the
    largest per-pair family in the line.
    """
    import pathlib
    import tempfile

    from scale1_line.capability_probe import PairRecord
    from scale1_line.side_store import SideStore

    store = SideStore(pathlib.Path(tempfile.mkdtemp()) / "store")
    harness = Harness()
    runner = harness.runner(side_store=store)

    records = [
        PairRecord(index=0, good_score=-1.0, bad_score=-2.0, margin=1.0, correct=True),
        PairRecord(index=1, good_score=-3.0, bad_score=-1.0, margin=-2.0, correct=False),
    ]
    reference = runner.store_large_pairs("blimp", records)

    assert reference["schema_id"] == "capability_pairs/blimp"
    assert store.get(reference) == [record.as_dict() for record in records], (
        "the records did not survive the round trip through the store"
    )


def test_a_runner_without_a_store_says_so_instead_of_going_quiet():
    from scale1_line.capability_probe import PairRecord
    from scale1_line.row_contract import MeasurementStatus

    harness = Harness()
    runner = harness.runner(side_store=None)
    reference = runner.store_large_pairs(
        "blimp",
        [PairRecord(index=0, good_score=-1.0, bad_score=-2.0, margin=1.0, correct=True)],
    )
    assert reference["status"] == MeasurementStatus.NOT_MEASURABLE.value
    assert reference["reason"]


def test_the_activation_matrices_reach_the_store_through_a_real_probe():
    """L5's consumption test. The family produced matrices; this is the proof
    something CONSUMES them.

    Three separate claims, because a pass on any one alone is the line's
    recurring defect in a new place: the schedule ran, the bytes landed, and
    the bytes are the ones the sampler produced.
    """
    from scale1_line.capture_schedule import capture_steps

    harness = Harness()
    result = _probe(harness.runner(), horizon=50)

    captures = result.representation["captures"]
    assert [point["step_index"] for point in captures] == list(capture_steps(50)), (
        "the pre-registered schedule did not run inside the probe"
    )
    assert all(
        point["status"] == MeasurementStatus.MEASURED.value for point in captures
    )

    read_back = harness.store.get_matrix(captures[0]["output"])
    for got_row, want_row in zip(read_back, [[0.9, 0.1], [0.1, 0.9]], strict=True):
        assert got_row == pytest.approx(want_row, rel=1e-6), (
            "the stored bytes are not the sample the block produced"
        )


def test_the_dock_time_picture_is_taken_before_the_first_update():
    """Step 0 is the baseline every later capture is a displacement from, and
    it cannot come from the per-step callback -- that fires only after a step
    has already changed the block."""
    harness = Harness()
    result = _probe(harness.runner(), horizon=50)

    first = result.representation["captures"][0]
    assert first["step_index"] == 0
    assert harness.calls.index("activation_sample") < harness.calls.index("run_steps")


def test_the_diagnostic_batch_reaches_the_sampler_rather_than_the_training_text():
    harness = Harness()
    _probe(harness.runner(), horizon=50)
    assert harness.sampled_batches, "the sampler was never called"
    assert all(batch is _DIAGNOSTIC_BATCH for batch in harness.sampled_batches), (
        "a sample read on drifting text moves for two reasons at once"
    )


def test_an_unbuildable_candidate_carries_an_empty_capture_list_not_a_missing_one():
    """No dock, no pictures. The list is empty and present: absent would read
    as a family that never had a schedule."""
    harness = Harness(dock_raises=True)
    result = _probe(harness.runner(), horizon=50)
    assert result.representation["captures"] == []
    assert result.representation["status"] == MeasurementStatus.NOT_MEASURABLE.value


def test_the_headline_cosine_is_recomputable_from_the_stored_bytes():
    """The auditor invariant. A row's cosine that cannot be checked against
    the matrices the same row points at is a number taken on trust.

    The three scalars are read off the FINAL capture's own sample, so an
    auditor holding nothing but the store and the row can recompute them.
    """
    from scale1_line.representation_probe import measure as measure_representation

    harness = Harness()
    result = _probe(harness.runner(), horizon=50)

    final = result.representation["captures"][-1]
    recomputed = measure_representation(
        harness.store.get_matrix(final["input"]),
        harness.store.get_matrix(final["output"]),
    ).as_row_block()

    for key in ("input_output_cosine", "relative_residual_norm", "effective_rank"):
        assert recomputed[key] == pytest.approx(
            result.representation[key], rel=1e-5
        ), f"{key} in the row cannot be reproduced from the stored sample"


def test_a_family_whose_every_capture_failed_still_takes_its_own_reading():
    """Two losses, not one. A capture path that broke must not also silence
    the three scalars, which need no store to be computed."""
    harness = Harness()
    result = _probe(harness.runner(side_store=None), horizon=50)

    assert result.representation["status"] == MeasurementStatus.MEASURED.value
    assert result.representation["input_output_cosine"] is not None
    assert all(
        point["status"] == MeasurementStatus.NOT_MEASURABLE.value
        for point in result.representation["captures"]
    )


# --- L10: the memory trace -------------------------------------------------


def test_the_trace_visits_the_four_moments_in_the_order_that_defines_them():
    """`before_dock` after the dock would turn "the cost of holding this
    candidate" into its negative, and every row would still validate."""
    from scale1_line.cost_model import MEMORY_TRACE_POINTS

    harness = Harness()
    result = _probe(harness.runner(), horizon=50)
    points = result.memory_trace["points"]

    assert tuple(p["point"] for p in points) == MEMORY_TRACE_POINTS
    readings = [p["allocated_bytes"] for p in points]
    assert readings == sorted(readings), (
        "the readings are out of order, so the trace was not taken at the "
        "moments it names"
    )


def test_the_baseline_is_read_after_the_snapshot_so_the_candidate_is_not_billed_for_it():
    """The snapshot's own copies belong to the instrument, not to the
    candidate -- the same rule section 6.3 applies to step time."""
    harness = Harness()
    _probe(harness.runner(), horizon=50)
    assert harness.calls.index("capture") < harness.calls.index("read_memory")


def test_the_last_point_is_read_after_the_base_is_back():
    """Only after the restore does the difference from `before_dock` mean
    "what this probe failed to give back"."""
    harness = Harness()
    _probe(harness.runner(), horizon=50)
    assert harness.calls[-1] == "read_memory"
    assert harness.calls.index("restore") < len(harness.calls) - 1


def test_an_unbuildable_candidate_still_carries_the_two_points_that_bracket_it():
    """A dock that raised partway can still have left bytes behind, and that
    leak would otherwise be filed under a candidate the row records as a
    harmless failure."""
    harness = Harness(dock_raises=True)
    result = _probe(harness.runner(), horizon=50)
    points = {p["point"]: p for p in result.memory_trace["points"]}

    assert points["before_dock"]["status"] == MeasurementStatus.MEASURED.value
    assert points["after_restore"]["status"] == MeasurementStatus.MEASURED.value
    for name in ("after_dock", "peak"):
        assert points[name]["status"] == MeasurementStatus.NOT_MEASURABLE.value
        assert points[name]["reason"]


def test_the_per_step_memory_series_is_absent_as_non_finite_not_as_zero():
    """A zero there would read as a probe that used no memory, which is not a
    thing that happens."""
    import math

    harness = Harness()
    result = _probe(harness.runner(), horizon=50)
    assert len(result.series.allocated_bytes) == 50
    assert all(math.isnan(value) for value in result.series.allocated_bytes)

    harness = Harness()
    counter = iter(range(1, 1_000))
    result = _probe(
        harness.runner(read_allocated_bytes=lambda: float(next(counter))), horizon=50
    )
    assert result.series.allocated_bytes[:3] == [1.0, 2.0, 3.0]


# --- L12: the chunk journal ------------------------------------------------


def test_a_real_probe_seals_the_chunks_it_made_durable():
    """The consumption test. A journal nothing seals is a journal nothing has.

    The runner probes 50 steps against a chunk size of 50, so this is the N50
    case section 6.7 names: exactly one chunk, flushed at completion.
    """
    harness = Harness()
    result = _probe(harness.runner(), horizon=50)

    seal = result.chunk_seal
    assert seal["status"] == MeasurementStatus.MEASURED.value
    assert seal["steps_covered"] == 50
    assert [c["step_start"] for c in seal["chunks"]] == [0]
    assert [c["step_end"] for c in seal["chunks"]] == [50]

    payload = harness.store.get({"digest": seal["chunks"][0]["digest"]})
    assert payload["candidate_id"] == "cand_0"
    assert len(payload["series"]["crn_grown_loss_series"]) == 50


def test_a_probe_that_died_still_sealed_what_it_had():
    """The whole argument of section 9.6: the steps already measured cost real
    GPU time and can never be re-measured, so an exception must not take them."""
    harness = Harness()

    def exploding_run(*, steps, crn_seed, on_progress, pre_projection_observer):
        harness.calls.append("run_steps")
        for index in range(37):
            on_progress(_Snap(loss=3.0 - 0.01 * index))
        raise RuntimeError("the device fell over")

    runner = harness.runner(run_steps=exploding_run)
    with pytest.raises(RuntimeError, match="fell over"):
        _probe(runner, horizon=50)

    # The chunks are in the store even though no row was ever built, which is
    # exactly the case the journal exists for.
    entries = list(harness.store.root.rglob("*.json.z"))
    chunks = [
        payload
        for payload in (harness.store.get({"digest": path.stem.split(".")[0]})
                        for path in entries)
        if isinstance(payload, dict) and payload.get("chunk_index") is not None
    ]
    assert chunks, "a probe died and took 37 steps of measurement with it"
    assert max(c["step_end"] for c in chunks) == 37


def test_a_runner_without_a_store_reports_an_unsealed_probe_rather_than_lying():
    harness = Harness()
    result = _probe(harness.runner(side_store=None), horizon=50)
    assert result.chunk_seal["status"] == MeasurementStatus.NOT_MEASURABLE.value
    assert "side store" in result.chunk_seal["reason"]
