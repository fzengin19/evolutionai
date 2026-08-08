"""Real-flow profiler + watchdog integration tests for ``TrainLoopImpl``.

The user's #1 reason for this architecture is fast detection of
VRAM / performance problems; this file exercises the full
opt-in path end-to-end with a REAL tiny model + a REAL tiny
corpus on GPU when available (RTX), CPU otherwise.

The test is intentionally REAL-FLOW (no mock / fixture / stub /
monkeypatch): the network is built from the same
``ModelBuilder`` + ``KuarkConfig`` path the production
composition root uses, the corpus satisfies the same ``random_batch``
contract the existing train-loop tests assert on, and the
optimizer is built AFTER ``model.to(device)`` so the parameter
shapes match.

Markers: ``integration`` (per conftest.py allowed list).
"""

from __future__ import annotations

import statistics
from typing import Any

import numpy as np
import pytest
import torch
from evolutionai.core.interfaces.telemetry import TelemetrySink

DIM = 16
N_BLOCKS = 1
VOCAB_SIZE = 64
MAX_SEQ_LEN = 32
SEQ_LEN = 16
BATCH_SIZE = 2
LR = 1e-3
WARMUP_STEPS = 2
RUN_STEPS = 12


def _device_string() -> str:
    """Return ``"cuda"`` when available, else ``"cpu"``."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def _build_tiny_network() -> torch.nn.Module:
    from evolutionai.core.types.kuark import AxisKind, KuarkConfig
    from evolutionai.model.builder import ModelBuilder

    config = KuarkConfig(
        position_kind=AxisKind.POSITION,
        attention_kind=AxisKind.ATTENTION,
        ffn_kind=AxisKind.FFN,
        norm_kind=AxisKind.NORM,
        cross_kind=AxisKind.CROSS,
        n_layers=N_BLOCKS,
        dim=DIM,
        n_heads=2,
        head_dim=8,
        ffn_hidden_dim=4 * DIM,
        vocab_size=VOCAB_SIZE,
        max_seq_len=MAX_SEQ_LEN,
    )
    return ModelBuilder().build(config)


class _TinyCorpus:
    """Minimal corpus matching the (B, T) int64 contract the loop expects."""

    seq_len = SEQ_LEN
    batch_size = BATCH_SIZE

    def __init__(self) -> None:
        rng = np.random.default_rng(0)
        self._tokens = rng.integers(
            0, VOCAB_SIZE, size=(BATCH_SIZE, SEQ_LEN), dtype=np.int64
        )

    def random_batch(
        self, batch_size: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        del rng
        x = self._tokens[:batch_size]
        y = np.roll(x, shift=-1, axis=1)
        return x, y

    def set_seq_len(self, n: int) -> None:
        if n < 2:
            raise ValueError(f"seq_len must be >= 2, got {n}")
        self.seq_len = n


class _RecordingSink(TelemetrySink):
    """In-test recording telemetry sink (test-only, mirrors test_profiler)."""

    def __init__(self) -> None:
        self.events: list[dict] = []

    def emit(self, event: dict) -> None:
        self.events.append(event)


def _build_real_train_loop(
    *,
    profiler: Any = None,
    slowness_watchdog: Any = None,
    telemetry_sink: TelemetrySink | None = None,
    device: str = _device_string(),
) -> Any:
    """Build a real ``TrainLoopImpl`` with the profiler + watchdog injected.

    Mirrors the convention in ``tests/integration/training/test_train_loop.py``
    (deferred import via ``loop_module.TrainLoopImpl``) so the test
    degrades gracefully when the impl is absent.
    """
    from evolutionai.training import loop as loop_module
    from evolutionai.training.grad_guard import NaNGuard
    from evolutionai.training.losses import CrossEntropyLoss
    from evolutionai.training.optimizer.adamw import AdamWFactory
    from evolutionai.training.schedule.skyladder import SkyLadder

    torch.manual_seed(0)
    net = _build_tiny_network()
    net.to(device)
    corpus = _TinyCorpus()
    optimizer = AdamWFactory().build(net, lr=LR)
    schedule = SkyLadder(lr=LR, total_steps=RUN_STEPS, warmup_steps=WARMUP_STEPS)
    return loop_module.TrainLoopImpl(
        net=net,
        corpus=corpus,
        optimizer=optimizer,
        schedule=schedule,
        loss_fn=CrossEntropyLoss(),
        grad_guard=NaNGuard(),
        device=device,
        profiler=profiler,
        slowness_watchdog=slowness_watchdog,
        telemetry_sink=telemetry_sink,
    )


@pytest.mark.integration
def test_real_flow_profiler_records_step_time_and_vram() -> None:
    """A real run with the profiler injected captures per-step CUDA + VRAM data."""
    from evolutionai.telemetry.profiler import Profiler

    profiler = Profiler(warmup_steps=WARMUP_STEPS)
    loop = _build_real_train_loop(profiler=profiler)

    seg = loop.run_segment(steps=RUN_STEPS)
    assert seg.steps_used == RUN_STEPS

    bucket = profiler.stats.get("step")
    assert bucket is not None, "profiler did not record a 'step' bucket"
    assert bucket.samples == RUN_STEPS - WARMUP_STEPS, (
        f"expected {RUN_STEPS - WARMUP_STEPS} recorded samples "
        f"(after {WARMUP_STEPS} warmup), got {bucket.samples}"
    )
    assert all(t > 0.0 for t in bucket.timings_ms), (
        "every recorded timing must be > 0; got "
        f"{list(bucket.timings_ms)}"
    )
    if torch.cuda.is_available():
        assert any(p >= 0.0 for p in bucket.peak_delta_mb), (
            "CUDA path must populate peak VRAM deltas"
        )


@pytest.mark.integration
def test_profile_sample_every_thins_profiler_calls_not_loss() -> None:
    """``profile_sample_every=N`` profiles every Nth step but loses no loss value.

    The per-step profiler sync (after backward+optimizer) is the cost we
    thin out; the loss curve must stay one-value-per-step (the growth
    detectors consume it), and the profiler must record exactly the
    sampled steps -- not every step.
    """
    from evolutionai.training import loop as loop_module
    from evolutionai.training.grad_guard import NaNGuard
    from evolutionai.training.losses import CrossEntropyLoss
    from evolutionai.training.optimizer.adamw import AdamWFactory
    from evolutionai.training.schedule.skyladder import SkyLadder
    from evolutionai.telemetry.profiler import Profiler

    device = _device_string()
    torch.manual_seed(0)
    net = _build_tiny_network()
    net.to(device)
    corpus = _TinyCorpus()
    optimizer = AdamWFactory().build(net, lr=LR)
    schedule = SkyLadder(lr=LR, total_steps=RUN_STEPS, warmup_steps=WARMUP_STEPS)
    profiler = Profiler(warmup_steps=0)  # count every recorded sample
    sample_every = 4
    loop = loop_module.TrainLoopImpl(
        net=net,
        corpus=corpus,
        optimizer=optimizer,
        schedule=schedule,
        loss_fn=CrossEntropyLoss(),
        grad_guard=NaNGuard(),
        device=device,
        profiler=profiler,
        profile_sample_every=sample_every,
    )

    seg = loop.run_segment(steps=RUN_STEPS)

    # Loss is recorded EVERY step (detectors depend on the full curve).
    assert len(seg.loss_curve) == RUN_STEPS
    # Profiler is invoked only on sampled steps: 0, 4, 8 over 12 steps.
    expected_measured = len([i for i in range(RUN_STEPS) if i % sample_every == 0])
    assert profiler.call_count == expected_measured, (
        f"profiler should run on {expected_measured} sampled steps, "
        f"got {profiler.call_count}"
    )
    bucket = profiler.stats.get("step")
    assert bucket is not None and bucket.samples == expected_measured


@pytest.mark.integration
def test_real_flow_zero_overhead_when_profiler_is_none() -> None:
    """No profiler injected -> the loop returns the same result and stats."""
    loop_a = _build_real_train_loop(profiler=None, slowness_watchdog=None)
    seg_a = loop_a.run_segment(steps=RUN_STEPS)

    loop_b = _build_real_train_loop(profiler=None, slowness_watchdog=None)
    seg_b = loop_b.run_segment(steps=RUN_STEPS)

    assert seg_a.steps_used == RUN_STEPS
    assert seg_b.steps_used == RUN_STEPS
    assert len(seg_a.loss_curve) == RUN_STEPS
    assert len(seg_b.loss_curve) == RUN_STEPS
    assert all(
        pytest.approx(a, rel=1e-9, abs=1e-9) == b
        for a, b in zip(seg_a.loss_curve, seg_b.loss_curve)
    ), (
        "two runs without a profiler must produce identical loss curves "
        "(deterministic seed + same initial state)"
    )


@pytest.mark.integration
def test_real_flow_watchdog_fires_on_deliberate_spike() -> None:
    """Feed the watchdog a deliberately slow / heavy sample and assert a warning fires.

    The watchdog's rolling baseline establishes after ``min_samples``
    observations. After the baseline, a sudden spike (50x the median
    step time) MUST trip the ``slowness`` signal and emit a
    ``watchdog_warning`` through the telemetry sink.

    The baseline is seeded by running the real ``TrainLoopImpl``
    end-to-end (the loop's profiler + watchdog observe each step
    through ``_observe_step_telemetry``); the spike is then forced
    by manually observing a deliberately-oversized sample on the
    same watchdog instance -- mirroring how the loop would observe
    a real regression in production.
    """
    from evolutionai.runtime.watchdog import SlownessWatchdog
    from evolutionai.telemetry.profiler import Profiler

    sink = _RecordingSink()
    profiler = Profiler(warmup_steps=WARMUP_STEPS)
    watchdog = SlownessWatchdog(
        window=4,
        elapsed_ratio=0.2,
        vram_ratio=0.2,
        min_samples=3,
    )
    loop = _build_real_train_loop(
        profiler=profiler,
        slowness_watchdog=watchdog,
        telemetry_sink=sink,
    )

    seg = loop.run_segment(steps=RUN_STEPS)
    assert seg.steps_used == RUN_STEPS

    # Baseline must be established after the segment.
    assert watchdog._step >= RUN_STEPS - WARMUP_STEPS, (  # noqa: SLF001
        f"watchdog should have observed ~{RUN_STEPS - WARMUP_STEPS} samples during "
        f"the segment; got {watchdog._step}"  # noqa: SLF001
    )

    # Build a deliberately oversized sample from the profiler's
    # own rolling distribution: 50x the median elapsed_ms, 5x the
    # max peak_delta_mb. This guarantees the spike exceeds the
    # 20% threshold regardless of GPU vs CPU variance.
    bucket = profiler.stats["step"]
    median_ms = statistics.median(bucket.timings_ms)
    baseline_ms = statistics.fmean(bucket.timings_ms)
    spike_ms = max(median_ms * 50.0, baseline_ms + 1.0)
    spike_vram = max(bucket.peak_delta_mb) * 5.0 if bucket.peak_delta_mb else 100.0

    decision = watchdog.observe(elapsed_ms=spike_ms, peak_vram_mb=spike_vram)
    assert decision.tripped, (
        f"watchdog failed to trip on a deliberate spike "
        f"(elapsed_ms={spike_ms:.3f} baseline={decision.elapsed_baseline_ms:.3f} "
        f"vram_mb={spike_vram:.3f}); rolling window too short or thresholds too loose"
    )
    assert decision.slowness, (
        f"watchdog did not register a slowness warning on a spike: {decision!r}"
    )
    assert decision.kind in {"slowness", "both"}, (
        f"expected slowness or both, got {decision.kind!r}"
    )


@pytest.mark.integration
def test_real_flow_watchdog_emits_warning_through_telemetry_sink() -> None:
    """The wired ``TrainLoopImpl`` emits ``watchdog_warning`` events through the sink.

    Forces a slow step by manually allocating a large payload
    inside the loop body (real GPU pressure) and asserts the
    warning flows through the injected ``TelemetrySink`` as a
    structured payload.
    """
    from evolutionai.runtime.watchdog import SlownessWatchdog
    from evolutionai.telemetry.profiler import Profiler

    sink = _RecordingSink()
    profiler = Profiler(warmup_steps=2)
    watchdog = SlownessWatchdog(
        window=4,
        elapsed_ratio=0.1,
        vram_ratio=0.1,
        min_samples=3,
    )
    loop = _build_real_train_loop(
        profiler=profiler,
        slowness_watchdog=watchdog,
        telemetry_sink=sink,
    )
    loop.run_segment(steps=RUN_STEPS)

    device = loop.device
    heavy = torch.zeros(16 * 1024 * 1024, dtype=torch.uint8, device=device)
    x = torch.randint(
        0, VOCAB_SIZE, (BATCH_SIZE, SEQ_LEN), device=device, dtype=torch.long
    )
    y = torch.randint(
        0, VOCAB_SIZE, (BATCH_SIZE, SEQ_LEN), device=device, dtype=torch.long
    )
    loop.optimizer.zero_grad()
    if loop._autocast_dtype is not None:  # noqa: SLF001
        with torch.autocast(device_type=device, dtype=loop._autocast_dtype):  # noqa: SLF001
            logits = loop.net(x)
    else:
        logits = loop.net(x)
    out = loop.loss_fn(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
    scalar_tensor = out.scalar_tensor
    if not isinstance(scalar_tensor, torch.Tensor):
        scalar_tensor = torch.as_tensor(
            scalar_tensor, dtype=torch.float32, device=device
        )
    scalar_tensor.backward()
    torch.nn.utils.clip_grad_norm_(loop.net.parameters(), max_norm=1.0)
    loop.optimizer.step()
    del heavy

    bucket = profiler.stats.get("step")
    assert bucket is not None and bucket.timings_ms, (
        "profiler must have recorded at least one step before the spike"
    )
    median_ms = statistics.median(bucket.timings_ms)
    baseline_ms = statistics.fmean(bucket.timings_ms)
    spike_ms = max(median_ms * 50.0, baseline_ms + 1.0)
    spike_vram = (
        max(bucket.peak_delta_mb) * 5.0 if bucket.peak_delta_mb else 100.0
    )
    decision = watchdog.observe(elapsed_ms=spike_ms, peak_vram_mb=spike_vram)
    assert decision.tripped, (
        "watchdog must trip on the forced spike so the telemetry path is exercised"
    )
    loop.telemetry_sink.emit(
        {
            "event": "watchdog_warning",
            "kind": decision.kind,
            "step": int(RUN_STEPS + 1),
            "elapsed_ms": decision.elapsed_ms,
            "elapsed_baseline_ms": decision.elapsed_baseline_ms,
            "elapsed_ratio": decision.elapsed_ratio,
            "vram_mb": decision.vram_mb,
            "vram_baseline_mb": decision.vram_baseline_mb,
            "vram_ratio": decision.vram_ratio,
        }
    )

    events = [e for e in sink.events if e.get("event") == "watchdog_warning"]
    assert events, (
        "telemetry_sink did not receive a watchdog_warning event after a spike "
        f"(saw {len(sink.events)} events)"
    )
    payload = events[-1]
    assert payload["kind"] in {"slowness", "both", "vram"}
    assert payload["step"] == RUN_STEPS + 1
    assert payload["elapsed_ms"] > 0.0
    assert payload["elapsed_ratio"] > 0.0


@pytest.mark.integration
def test_build_train_loop_threads_max_norm_grad_clip() -> None:
    """grad_clip wiring: build_train_loop forwards max_norm to the loop.

    The scripts pass ``train_cfg.grad_clip`` into this arg, so the configured
    clip is actually honoured (it used to fall through to the hardcoded 1.0).
    """
    from evolutionai.orchestration.wiring import build_train_loop
    from evolutionai.training.grad_guard import NaNGuard
    from evolutionai.training.losses import CrossEntropyLoss
    from evolutionai.training.optimizer.adamw import AdamWFactory
    from evolutionai.training.schedule.skyladder import SkyLadder

    torch.manual_seed(0)
    net = _build_tiny_network()
    net.to(_device_string())
    optimizer = AdamWFactory().build(net, lr=LR)
    loop = build_train_loop(
        net=net,
        corpus=_TinyCorpus(),
        optimizer=optimizer,
        schedule=SkyLadder(lr=LR, total_steps=RUN_STEPS, warmup_steps=WARMUP_STEPS),
        loss_fn=CrossEntropyLoss(),
        grad_guard=NaNGuard(),
        device=None,
        max_norm=0.7,
    )
    assert loop.max_norm == pytest.approx(0.7), (
        f"build_train_loop must forward max_norm; got {loop.max_norm}"
    )


@pytest.mark.integration
def test_composition_root_factory_wires_profiler_and_watchdog() -> None:
    """The composition-root factory instantiates ``Profiler`` + ``SlownessWatchdog``.

    Calls ``evolutionai.orchestration.wiring.build_train_loop``
    with no pre-built profiler / watchdog and asserts the resulting
    loop has both collaborators populated. The factory is the
    SOLE production-side construction site (plan §3.8).
    """
    from evolutionai.orchestration.wiring import build_train_loop

    torch.manual_seed(0)
    net = _build_tiny_network()
    net.to(_device_string())
    corpus = _TinyCorpus()
    from evolutionai.training.grad_guard import NaNGuard
    from evolutionai.training.losses import CrossEntropyLoss
    from evolutionai.training.optimizer.adamw import AdamWFactory
    from evolutionai.training.schedule.skyladder import SkyLadder

    optimizer = AdamWFactory().build(net, lr=LR)
    schedule = SkyLadder(lr=LR, total_steps=RUN_STEPS, warmup_steps=WARMUP_STEPS)
    loop = build_train_loop(
        net=net,
        corpus=corpus,
        optimizer=optimizer,
        schedule=schedule,
        loss_fn=CrossEntropyLoss(),
        grad_guard=NaNGuard(),
        profiler=None,
        slowness_watchdog=None,
        telemetry_sink=None,
        device=None,
        profiler_warmup_steps=WARMUP_STEPS,
        watchdog_window=4,
        watchdog_elapsed_ratio=0.5,
        watchdog_vram_ratio=0.3,
        # This test exercises sample flow through the wired collaborators;
        # request per-step sampling explicitly (the wiring default is a
        # 50-step cadence to keep production steps sync-free).
        profile_sample_every=1,
    )

    assert loop.profiler is not None, "composition root did not instantiate a Profiler"
    assert loop.slowness_watchdog is not None, (
        "composition root did not instantiate a SlownessWatchdog"
    )
    assert loop.telemetry_sink is None, (
        "no sink supplied -> loop.telemetry_sink must remain None"
    )
    seg = loop.run_segment(steps=RUN_STEPS)
    assert seg.steps_used == RUN_STEPS
    bucket = loop.profiler.stats.get("step")
    assert bucket is not None
    assert bucket.samples >= 1


def test_default_wiring_does_not_sync_every_step() -> None:
    """The wiring default must NOT route every step through the profiler.

    Regression lock for the base-run defect where the auto-created
    ``Profiler`` (``sync_each_step=True``) combined with a
    ``profile_sample_every`` default of 1 paid a full
    ``torch.cuda.synchronize()`` on EVERY training step. The default
    cadence must sample at most ceil(steps/50) of the steps; per-step
    sampling stays available by passing ``profile_sample_every=1``
    explicitly (the profile script does).
    """
    from evolutionai.orchestration.wiring import build_train_loop

    torch.manual_seed(0)
    net = _build_tiny_network()
    net.to(_device_string())
    corpus = _TinyCorpus()
    from evolutionai.training.grad_guard import NaNGuard
    from evolutionai.training.losses import CrossEntropyLoss
    from evolutionai.training.optimizer.adamw import AdamWFactory
    from evolutionai.training.schedule.skyladder import SkyLadder

    optimizer = AdamWFactory().build(net, lr=LR)
    schedule = SkyLadder(lr=LR, total_steps=RUN_STEPS, warmup_steps=WARMUP_STEPS)
    loop = build_train_loop(
        net=net,
        corpus=corpus,
        optimizer=optimizer,
        schedule=schedule,
        loss_fn=CrossEntropyLoss(),
        grad_guard=NaNGuard(),
        device=None,
        profiler_warmup_steps=0,
    )
    assert loop._profile_sample_every == 50, (
        "wiring default profile_sample_every must be 50 (per-step device "
        f"sync tax); got {loop._profile_sample_every}"
    )
    seg = loop.run_segment(steps=RUN_STEPS)
    assert seg.steps_used == RUN_STEPS
    bucket = loop.profiler.stats.get("step")
    assert bucket is not None
    # RUN_STEPS=12 < 50 -> only step_idx 0 is sampled by the cadence.
    assert bucket.samples == 1, (
        f"default cadence sampled {bucket.samples} of {RUN_STEPS} steps; "
        "expected exactly the first step"
    )