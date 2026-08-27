"""The per-step series, including the ordering assumption they rest on.

Protocol section 6. The gradient series can only be gathered if the train
loop's progress hook fires while `.grad` tensors are still populated. That is
a property of the LIBRARY, not of this line's arithmetic, so it is verified on
the real device rather than assumed -- if the loop ever zeroes gradients
before the hook, this fails loudly instead of silently recording zeros.
"""
from __future__ import annotations

import math

import pytest

from scale1_line.step_series import (
    StepSeries,
    StepSeriesCollector,
    summarize_cost,
)


class _Snapshot:
    def __init__(self, step: int, loss: float, lr: float) -> None:
        self.step = step
        self.loss = loss
        self.lr = lr


class _FakeClock:
    def __init__(self, ticks) -> None:
        self._ticks = list(ticks)
        self._index = 0

    def __call__(self) -> float:
        value = self._ticks[min(self._index, len(self._ticks) - 1)]
        self._index += 1
        return value


def _collector(**overrides):
    defaults = dict(
        island_parameters=lambda: [],
        layer_parameters=lambda: [[], []],
        gate_value=lambda: 0.5,
        optimizer_metrics=lambda: {"xz_rel_dist": 0.25, "current_lr": 3e-4},
        clock=_FakeClock([0.0, 1.0, 3.0, 6.0, 10.0]),
    )
    defaults.update(overrides)
    return StepSeriesCollector(**defaults)


def test_every_series_gains_exactly_one_entry_per_step():
    collector = _collector()
    collector.start()
    for step in range(3):
        collector(_Snapshot(step, loss=3.0 - step, lr=1e-4))
    collector.series.assert_aligned()
    assert len(collector.series) == 3
    assert collector.series.loss == [3.0, 2.0, 1.0]
    assert collector.series.gate_value == [0.5, 0.5, 0.5]


def test_a_ragged_series_is_refused_rather_than_stored():
    """An offline reader joining step 40 of the loss to step 39 of the gradient
    would produce plausible, wrong features."""
    series = StepSeries(loss=[1.0, 2.0], learning_rate=[1e-4])
    with pytest.raises(ValueError, match="misaligned"):
        series.assert_aligned()


def test_an_unreadable_scalar_is_unmeasurable_not_zero():
    """Zero would read as a dead gradient, which is a real finding this must
    not manufacture."""

    def broken_gate():
        raise RuntimeError("the gate is not readable right now")

    collector = _collector(gate_value=broken_gate)
    collector.start()
    collector(_Snapshot(0, loss=1.0, lr=1e-4))
    assert math.isnan(collector.series.gate_value[0])


def test_a_probe_survives_a_failed_telemetry_read():
    """Trading a whole candidate's data for one missing scalar would be a poor
    exchange."""

    def broken_metrics():
        raise AttributeError("no state metrics on this optimizer")

    collector = _collector(optimizer_metrics=broken_metrics)
    collector.start()
    for step in range(4):
        collector(_Snapshot(step, loss=1.0, lr=1e-4))
    collector.series.assert_aligned()
    assert all(math.isnan(v) for v in collector.series.optimizer_relative_distance)


def test_a_missing_optimizer_metric_is_recorded_as_absent():
    collector = _collector(optimizer_metrics=None)
    collector.start()
    collector(_Snapshot(0, loss=1.0, lr=1e-4))
    assert math.isnan(collector.series.optimizer_relative_distance[0])


def test_a_parameter_group_with_no_gradient_reads_unmeasurable():
    collector = _collector(island_parameters=lambda: [])
    collector.start()
    collector(_Snapshot(0, loss=1.0, lr=1e-4))
    assert math.isnan(collector.series.island_grad_rms[0])


#: The names the offline tooling reads. A stored row stays readable by it only
#: while every one of these survives, so they are asserted as a REQUIRED SUBSET
#: rather than an exact set: the block is expected to grow, and it did when the
#: engine window (protocol section 2.5) started reporting what each step did.
#: Removing or renaming one of these, however, silently breaks a reader.
TOOLING_SERIES_NAMES = {
    "crn_grown_loss_series",
    "island_layer_grad_rms_series",
    "island_grad_rms_series",
    "gate_value_series",
    "xz_rel_dist_series",
    "lr_series",
    "step_time_series",
}

#: Added with the engine window. Present so that a future edit which quietly
#: drops one fails here instead of producing rows that are missing the only
#: evidence distinguishing a discarded step from a genuine zero loss.
ENGINE_OBSERVATION_SERIES_NAMES = {
    "loss_status_series",
    "step_abort_reason_series",
    "window_tokens_series",
    "grad_pre_clip_norm_series",
    "grad_clipped_series",
    "grad_finite_series",
    "grad_observation_reason_series",
    "gate_pre_projection_series",
    # Added with L1 and L3. Listed here so a later edit that drops one fails a
    # test instead of quietly shipping rows without it.
    "observer_seconds_series",
    "lr_source_series",
}


def test_the_probe_block_uses_the_names_the_tooling_reads():
    collector = _collector()
    collector.start()
    collector(_Snapshot(0, loss=1.0, lr=1e-4))
    block = collector.series.as_probe_block()
    missing = TOOLING_SERIES_NAMES - set(block)
    assert not missing, f"the offline tooling reads these and they are gone: {missing}"
    missing_engine = ENGINE_OBSERVATION_SERIES_NAMES - set(block)
    assert not missing_engine, (
        "the engine window's observations never reach the probe block: "
        f"{missing_engine}"
    )
    assert len(block["island_layer_grad_rms_series"]) == len(
        block["crn_grown_loss_series"]
    )


def test_a_step_with_no_engine_observation_is_not_recorded_as_a_clean_step():
    """The optimistic default is the dangerous one.

    A snapshot carrying no `extras` means the engine said nothing about the
    step. Reading that as "committed" would put a confident, unearned
    measurement into the row; the whole point of protocol section 2.5 is that
    an unmeasured step must say so.
    """
    from scale1_line.step_series import NO_ENGINE_OBSERVATION, STEP_DISCARDED

    collector = _collector()
    collector.start()
    collector(_Snapshot(0, loss=0.0, lr=1e-4))

    assert collector.series.loss_status == [STEP_DISCARDED]
    assert collector.series.step_abort_reason == [NO_ENGINE_OBSERVATION]
    assert collector.series.measured_steps() == 0


def test_a_discarded_step_is_distinguishable_from_a_genuine_zero_loss():
    """E1, stated as the thing a reader must be able to do.

    Both steps below report a loss of exactly 0.0. One is a real measurement
    and one is an abort. Before the engine window they were the same byte.
    """
    from scale1_line.step_series import STEP_DISCARDED, STEP_MEASURED

    class _WithExtras(_Snapshot):
        def __init__(self, step, loss, lr, extras) -> None:
            super().__init__(step, loss, lr)
            self.extras = extras

    collector = _collector()
    collector.start()
    collector(
        _WithExtras(
            0, 0.0, 1e-4,
            {"step_committed": 1.0, "window_tokens": 4096.0, "grad_pre_clip_norm": 0.5},
        )
    )
    collector(
        _WithExtras(
            1, 0.0, 1e-4,
            {"step_committed": 0.0, "step_abort_reason": "the window loss was non-finite"},
        )
    )

    assert collector.series.loss == [0.0, 0.0], "both steps report the same loss"
    assert collector.series.loss_status == [STEP_MEASURED, STEP_DISCARDED]
    assert collector.series.step_abort_reason[1] == "the window loss was non-finite"
    assert collector.series.window_tokens[0] == 4096.0
    assert collector.series.grad_pre_clip_norm[0] == 0.5
    assert collector.series.measured_steps() == 1
    collector.series.assert_aligned()


def test_step_time_std_catches_an_unstable_kernel_that_the_mean_hides():
    steady = StepSeries(step_seconds=[1.0, 1.0, 1.0, 1.0])
    jittery = StepSeries(step_seconds=[0.1, 1.9, 0.1, 1.9])
    steady_cost = summarize_cost(steady, tokens_per_step=32_768)
    jittery_cost = summarize_cost(jittery, tokens_per_step=32_768)
    assert steady_cost["step_time_mean_seconds"] == pytest.approx(
        jittery_cost["step_time_mean_seconds"]
    )
    assert jittery_cost["step_time_std_seconds"] > steady_cost["step_time_std_seconds"]


def test_throughput_is_derived_from_the_probes_own_clock():
    series = StepSeries(step_seconds=[0.5, 0.5])
    cost = summarize_cost(series, tokens_per_step=32_768)
    assert cost["throughput_tokens_per_second"] == pytest.approx(65_536.0)


def test_an_empty_probe_reports_nulls_rather_than_dividing():
    cost = summarize_cost(StepSeries(), tokens_per_step=32_768)
    assert cost["step_time_mean_seconds"] is None
    assert cost["throughput_tokens_per_second"] is None


# --------------------------------------------------------------------------
# The library ordering the gradient series depends on
# --------------------------------------------------------------------------

torch = pytest.importorskip("torch")


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="protocol H13: this is a property of the real loop on the real device",
)
def test_gradients_are_still_live_when_the_progress_hook_fires():
    """The assumption the whole gradient series rests on.

    The loop zeroes gradients at the start of an effective step and calls the
    progress hook after `optimizer.step()`. If that ever changes, this fails
    rather than the series quietly filling with zeros.
    """
    from evolutionai.data.corpus import MemmapCorpus
    from evolutionai.model.network import MindNetwork
    from evolutionai.orchestration.wiring import build_train_loop
    from evolutionai.training.grad_guard import NaNGuardImpl
    from evolutionai.training.losses import CrossEntropyLoss
    from evolutionai.training.optimizer.adamw import AdamWFactory
    from evolutionai.training.schedule.wsd import Wsd

    from pathlib import Path

    dev_tokens = Path(__file__).resolve().parents[4] / "data" / "dev.bin"
    if not dev_tokens.exists():
        pytest.skip(f"real token corpus not present at {dev_tokens}")

    torch.manual_seed(0)
    vocab, seq_len = 26_112, 64
    net = MindNetwork(
        dim=32,
        vocab_size=vocab,
        max_seq_len=seq_len,
        n_blocks=2,
        position_kind="rope",
        attention_kind="softmax",
        ffn_kind="swiglu",
        norm_kind="pre_rms",
        cross_kind="none",
        n_heads=2,
        head_dim=16,
    ).cuda()
    corpus = MemmapCorpus(dev_tokens, vocab_size=vocab)
    corpus.set_seq_len(seq_len)
    corpus.set_batch_size(2)

    optimizer = AdamWFactory().build(net, lr=1e-4, new_params=None)
    loop = build_train_loop(
        net=net,
        corpus=corpus,
        optimizer=optimizer,
        schedule=Wsd(max_lr=1e-4, warmup=1, total_steps=16),
        loss_fn=CrossEntropyLoss(),
        grad_guard=NaNGuardImpl(),
        device="cuda",
    )

    # The last block's parameters stand in for the island here: what is being
    # tested is the loop's ordering, not which subset the dock selects.
    island = list(net.blocks[-1].parameters())
    collector = StepSeriesCollector(
        island_parameters=lambda: island,
        layer_parameters=lambda: [island],
        gate_value=lambda: 0.0,
        optimizer_metrics=None,
    )
    collector.start()
    loop.run_segment(steps=3, on_progress=collector)
    corpus.close()

    collector.series.assert_aligned()
    assert len(collector.series) == 3
    assert all(
        math.isfinite(value) and value > 0.0
        for value in collector.series.island_grad_rms
    ), (
        "the gradient series read nothing -- the loop's progress hook now "
        "fires after gradients are cleared, and the per-layer credit-"
        "assignment family would have been silently all zeros"
    )
    # L2 on the production path. The unit tests prove the arithmetic against
    # hand-checkable numbers; this proves the family MEASURES when a real
    # optimizer is moving real weights. A weight-dynamics series that is
    # correct in isolation and identically zero in a real probe would look
    # like a finding about the candidates rather than a defect in the
    # instrument -- which is exactly how this line's earlier defects hid.
    assert all(
        math.isfinite(value) and value > 0.0
        for value in collector.series.island_weight_norm
    ), "the island reports no weights at all during real training"
    assert any(
        math.isfinite(value) and value > 0.0
        for value in collector.series.island_update_norm
    ), (
        "no step moved the weights, so either the optimizer did nothing or "
        "the snapshot is aliasing the live tensors"
    )
    assert collector.series.island_distance_from_init[-1] >= (
        collector.series.island_distance_from_init[0]
    ), "distance from dock time went backwards, which it cannot do here"
    assert all(math.isfinite(value) for value in collector.series.loss)
    assert all(t >= 0.0 for t in collector.series.step_seconds)


def test_the_applied_rate_beats_the_hooks_confident_zero():
    """L1. On the schedule-free path the hook reports 0.0 for the whole segment.

    That is not a gap, it is a wrong number, and a wrong number is worse than a
    missing one: a reader has no way to distrust it. The optimizer's own
    reading is the eta actually applied, so it wins wherever it exists -- and
    the row records WHICH instrument spoke.
    """
    from scale1_line.step_series import LR_FROM_OPTIMIZER

    collector = _collector(
        optimizer_metrics=lambda: {"xz_rel_dist": 0.1, "current_lr": 7e-4}
    )
    collector.start()
    collector(_Snapshot(0, loss=1.0, lr=0.0))

    assert collector.series.learning_rate == [7e-4]
    assert collector.series.lr_source == [LR_FROM_OPTIMIZER]


def test_the_hook_is_used_when_the_optimizer_reports_no_rate():
    """The scheduled path, where the hook IS authoritative."""
    from scale1_line.step_series import LR_FROM_HOOK, LR_UNAVAILABLE

    collector = _collector(optimizer_metrics=lambda: {"xz_rel_dist": 0.1})
    collector.start()
    collector(_Snapshot(0, loss=1.0, lr=1e-4))
    assert collector.series.learning_rate == [1e-4]
    assert collector.series.lr_source == [LR_FROM_HOOK]

    silent = _collector(optimizer_metrics=None)
    silent.start()
    silent(_Snapshot(0, loss=1.0, lr=float("nan")))
    assert silent.series.lr_source == [LR_UNAVAILABLE]
    assert math.isnan(silent.series.learning_rate[0])


def test_the_optimizer_is_asked_exactly_once_per_step():
    """L1. The accessor costs a host sync; two questions would pay twice.

    Counted rather than reasoned about, because the cheap way to write this
    feature is one call per number and nothing would visibly break.
    """
    calls = []

    def metrics():
        calls.append(1)
        return {"xz_rel_dist": 0.25, "current_lr": 3e-4}

    collector = _collector(optimizer_metrics=metrics)
    collector.start()
    for step in range(5):
        collector(_Snapshot(step, loss=1.0, lr=1e-4))

    assert len(calls) == 5, (
        f"the optimizer was asked {len(calls)} times over 5 steps; both the "
        "distance and the learning rate must come out of one reading"
    )


def test_the_step_clock_stops_charging_the_candidate_for_the_instrument():
    """L3. Observer cost must not land in the candidate's step time.

    The clock ticks 0,1,2,3,... so each callback appears to take one tick and
    each gap one tick. Billed correctly, the step is the GAP; billed the old
    way it was the gap plus the previous callback.
    """
    collector = _collector(clock=_FakeClock([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
    collector.start()
    collector(_Snapshot(0, loss=1.0, lr=1e-4))
    collector(_Snapshot(1, loss=1.0, lr=1e-4))

    # Exact values, not "greater than zero". Every callback consumes two ticks
    # and every gap one, so a correctly billed step is 1.0 EVERY time. Bill it
    # the old way -- from the start of the previous callback -- and the second
    # step reads 3.0, because it absorbed the whole of callback one. A test
    # that only asserted "positive" would stay green through that regression,
    # which is the same as not testing it.
    assert collector.series.step_seconds == [1.0, 1.0], (
        "the step is being charged for the instrument that watched the "
        "previous step"
    )
    assert collector.series.observer_seconds == [1.0, 1.0]
    collector.series.assert_aligned()


def test_a_scheduled_capture_is_billed_to_the_instrument_not_to_the_candidate():
    """L5's cost lands where L3 put every other observer cost.

    The section 9.6 pictures are expensive -- a forward pass on the diagnostic
    batch -- and they happen on some steps and not others. Billed to the
    candidate, they would make every capture step look slow, and step time is
    a FEATURE: the predictor would learn to read the schedule off the step
    clock. The exact numbers below are the point. Each callback consumes two
    ticks, the capture consumes two more, and every gap one; billed correctly
    the step is 1.0 on both steps whether or not a picture was taken.
    """
    captured: list[int] = []
    clock = _FakeClock([float(tick) for tick in range(20)])

    def capture(step_index: int) -> None:
        captured.append(step_index)
        clock()  # the picture costs a tick, which is the whole point

    collector = _collector(clock=clock, scheduled_capture=capture)
    collector.start()
    collector(_Snapshot(0, loss=1.0, lr=1e-4))
    collector(_Snapshot(1, loss=1.0, lr=1e-4))

    assert captured == [1, 2], (
        "the capture must be told which step just COMPLETED, so step 0 stays "
        "the runner's dock-time reading"
    )
    # The discriminating pair. A callback without a capture reads one tick of
    # observer time; with one it reads two, and the extra tick lands HERE and
    # not in `step_seconds`, which stays 1.0 on both steps. Run this same
    # capture from a second callback chained after the collector and the tick
    # moves into the next step instead -- which is L3's bug, restored by a
    # feature that looks unrelated to it.
    assert collector.series.observer_seconds == [2.0, 2.0], (
        "the capture is not being billed to the instrument"
    )
    assert collector.series.step_seconds == [1.0, 1.0], (
        "the candidate is being charged for the picture taken of it"
    )


def test_a_chunk_flush_is_billed_to_the_instrument_not_to_the_candidate():
    """L12's cost lands where L3 and L5 put every other observer cost.

    A chunk flush writes fifty steps of twenty-three series to the store, so
    it is the most expensive thing the observer does -- and it happens on some
    steps and not others. Billed to the candidate it would make every chunk
    boundary look like a slow step, and step time is a FEATURE: the predictor
    would learn to read the chunk size off the step clock.
    """
    clock = _FakeClock([float(tick) for tick in range(20)])

    class _Journal:
        def __init__(self):
            self.seen = []

        def observe(self, series, step_count):
            self.seen.append(step_count)
            clock()  # the flush costs a tick, which is the whole point

    journal = _Journal()
    collector = _collector(clock=clock, chunk_journal=journal)
    collector.start()
    collector(_Snapshot(0, loss=1.0, lr=1e-4))
    collector(_Snapshot(1, loss=1.0, lr=1e-4))

    assert journal.seen == [1, 2], "the journal must be told the completed step"
    assert collector.series.observer_seconds == [2.0, 2.0], (
        "the flush is not being billed to the instrument"
    )
    assert collector.series.step_seconds == [1.0, 1.0], (
        "the candidate is being charged for the write that made its own "
        "measurements durable"
    )


# --- L2: weight and update dynamics ---------------------------------------
# Protocol section 5.E promised these and nothing measured them. They are the
# answer to "did this block MOVE", which loss stops answering once a chain is
# deep enough that everything improves a little.

torch = pytest.importorskip("torch")


def _param(values):
    return torch.nn.Parameter(torch.tensor(values, dtype=torch.float32))


def test_weight_dynamics_measure_the_motion_they_claim_to():
    """Exact arithmetic on a hand-checkable island, not "greater than zero"."""
    param = _param([3.0, 4.0])  # norm 5.0
    collector = _collector(island_parameters=lambda: [param])
    collector.start()

    param.data = torch.tensor([3.0, 4.0 + 2.0])  # moves by exactly 2.0
    collector(_Snapshot(0, loss=1.0, lr=1e-4))

    series = collector.series
    assert series.island_weight_norm[0] == pytest.approx(math.sqrt(9.0 + 36.0))
    assert series.island_update_norm[0] == pytest.approx(2.0)
    assert series.island_distance_from_init[0] == pytest.approx(2.0), (
        "the first step is measured against dock time, not against nothing"
    )
    assert series.update_to_weight_ratio[0] == pytest.approx(
        2.0 / math.sqrt(45.0)
    )

    param.data = torch.tensor([3.0, 6.0 + 1.0])  # moves by 1.0 more
    collector(_Snapshot(1, loss=1.0, lr=1e-4))
    assert series.island_update_norm[1] == pytest.approx(1.0)
    assert series.island_distance_from_init[1] == pytest.approx(3.0), (
        "distance from init must accumulate, not reset to the last step"
    )
    series.assert_aligned()


def test_the_previous_weights_are_copied_and_not_aliased():
    """The bug this guards against produces a clean, plausible, wrong series.

    If the snapshot held REFERENCES to the live tensors, every update would
    measure exactly 0.0 -- and a probe reporting "this block never moved" for
    every candidate looks like a finding, not like a defect.
    """
    param = _param([1.0, 0.0])
    collector = _collector(island_parameters=lambda: [param])
    collector.start()
    for step in range(3):
        param.data = param.data + torch.tensor([1.0, 0.0])
        collector(_Snapshot(step, loss=1.0, lr=1e-4))

    assert collector.series.island_update_norm == pytest.approx([1.0, 1.0, 1.0])
    assert collector.series.island_distance_from_init == pytest.approx(
        [1.0, 2.0, 3.0]
    )


def test_a_dock_that_rebuilt_its_parameter_list_is_not_given_a_number():
    """A changed parameter count is a finding, not something to average over.

    Comparing mismatched tensors and reporting a plausible distance would hide
    a dock that rebuilt itself mid-probe.
    """
    params = [_param([1.0]), _param([2.0])]
    collector = _collector(island_parameters=lambda: params)
    collector.start()
    params.pop()
    collector(_Snapshot(0, loss=1.0, lr=1e-4))

    assert math.isnan(collector.series.island_update_norm[0])
    assert math.isnan(collector.series.island_distance_from_init[0])


def test_a_weightless_island_gets_no_ratio_rather_than_a_zero():
    """A zero-norm island is a question with no answer, not an answer of zero."""
    param = _param([0.0, 0.0])
    collector = _collector(island_parameters=lambda: [param])
    collector.start()
    collector(_Snapshot(0, loss=1.0, lr=1e-4))

    assert collector.series.island_weight_norm[0] == 0.0
    assert math.isnan(collector.series.update_to_weight_ratio[0]), (
        "a ratio over a zero denominator was reported as a measurement"
    )
