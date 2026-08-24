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
        optimizer_distance=lambda: 0.25,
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

    def broken_distance():
        raise AttributeError("no state metrics on this optimizer")

    collector = _collector(optimizer_distance=broken_distance)
    collector.start()
    for step in range(4):
        collector(_Snapshot(step, loss=1.0, lr=1e-4))
    collector.series.assert_aligned()
    assert all(math.isnan(v) for v in collector.series.optimizer_relative_distance)


def test_a_missing_optimizer_metric_is_recorded_as_absent():
    collector = _collector(optimizer_distance=None)
    collector.start()
    collector(_Snapshot(0, loss=1.0, lr=1e-4))
    assert math.isnan(collector.series.optimizer_relative_distance[0])


def test_a_parameter_group_with_no_gradient_reads_unmeasurable():
    collector = _collector(island_parameters=lambda: [])
    collector.start()
    collector(_Snapshot(0, loss=1.0, lr=1e-4))
    assert math.isnan(collector.series.island_grad_rms[0])


def test_the_probe_block_uses_the_names_the_tooling_reads():
    collector = _collector()
    collector.start()
    collector(_Snapshot(0, loss=1.0, lr=1e-4))
    block = collector.series.as_probe_block()
    assert set(block) == {
        "crn_grown_loss_series",
        "island_layer_grad_rms_series",
        "island_grad_rms_series",
        "gate_value_series",
        "xz_rel_dist_series",
        "lr_series",
        "step_time_series",
    }
    assert len(block["island_layer_grad_rms_series"]) == len(
        block["crn_grown_loss_series"]
    )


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
        optimizer_distance=None,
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
    assert all(math.isfinite(value) for value in collector.series.loss)
    assert all(t >= 0.0 for t in collector.series.step_seconds)
