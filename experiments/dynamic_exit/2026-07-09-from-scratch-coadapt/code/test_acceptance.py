"""Acceptance tests for the isolated co-adaptive exit experiment."""
# ruff: noqa: E402

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

CODE_DIR = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[4]
for path in (REPO, CODE_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from coadaptive_network import (
    INITIAL_EXPLORATION_FLOOR,
    MAX_PONDER_LAMBDA,
    CoAdaptiveExitNetwork,
)
from evolutionai.config.base_run import BASE_RUN_SPEC
from evolutionai.core.types.progress import ProgressSnapshot
from evolutionai.core.types.records import SegmentResult
from evolutionai.data.corpus import ShuffledSinglePassCorpus
from reference_driver import ReferenceStepCheckpointDriver, bind_runtime
from runner import (
    ADDED_GATE_PARAMS,
    EXPECTED_PARAMS,
    ExperimentTelemetry,
    experiment_spec,
)


class _TokenBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, base_taps: tuple) -> torch.Tensor:
        del base_taps
        return x + torch.tanh(self.proj(x))


class _NoCross(nn.Module):
    def forward(self, x: torch.Tensor, prior: tuple) -> torch.Tensor:
        del prior
        return x


class _TinyNetwork(nn.Module):
    def __init__(self, *, vocab: int = 31, dim: int = 8) -> None:
        super().__init__()
        self.n_layers = 16
        self.dim = dim
        self.embed = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList([_TokenBlock(dim) for _ in range(16)])
        self.cross_connections = nn.ModuleList([_NoCross() for _ in range(16)])
        self.final_transition = nn.Identity()
        self.final_norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)


class _FakeLoop:
    def __init__(self) -> None:
        self.offsets: list[int] = []

    def set_step_offset(self, offset: int) -> None:
        self.offsets.append(offset)

    def rng_state(self) -> dict:
        return {}

    def run_segment(self, *, steps: int, on_progress, on_val, stop_flag):
        del on_val, stop_flag
        on_progress(
            ProgressSnapshot(
                step=steps,
                loss=1.0,
                val_loss=None,
                lr=0.01,
            )
        )
        return SegmentResult(
            closing_loss=1.0,
            steps_used=steps,
            loss_curve=(1.0,),
            extras={},
        )


class _FakeStore:
    def __init__(self) -> None:
        self.saved_steps: list[int] = []

    def save(self, *, path, net, optim, scaler, step, extra):
        del path, net, optim, scaler, extra
        self.saved_steps.append(step)


class _ScheduleRecorder:
    def __init__(self) -> None:
        self.steps: list[int] = []

    def set_training_step(self, step: int) -> None:
        self.steps.append(step)


class _TelemetryRecorder:
    def __init__(self) -> None:
        self.events: list[dict] = []

    def emit(self, event: dict) -> None:
        self.events.append(event)


@pytest.mark.unit
def test_schedule_delays_the_compute_penalty() -> None:
    assert CoAdaptiveExitNetwork.schedule_at(0) == (
        INITIAL_EXPLORATION_FLOOR,
        0.0,
    )
    assert CoAdaptiveExitNetwork.schedule_at(2_000) == (0.0, 0.0)
    assert CoAdaptiveExitNetwork.schedule_at(5_000) == (
        0.0,
        MAX_PONDER_LAMBDA,
    )


@pytest.mark.unit
def test_spec_preserves_effective_batch_and_adds_only_two_gates() -> None:
    spec = experiment_spec()
    assert spec.micro_batch == 64
    assert spec.accum_steps == 2
    assert spec.micro_batch * spec.accum_steps == (
        BASE_RUN_SPEC.micro_batch * BASE_RUN_SPEC.accum_steps
    )
    assert ADDED_GATE_PARAMS == 898
    assert EXPECTED_PARAMS == BASE_RUN_SPEC.expected_param_count + 898
    assert spec.expected_param_count == EXPECTED_PARAMS


@pytest.mark.unit
def test_historical_validation_is_read_from_the_backup() -> None:
    values = ExperimentTelemetry._load_historical_val()
    assert values[1_000] == pytest.approx(4.469377815723419)
    assert values[20_000] > 0.0


@pytest.mark.properties
def test_soft_recurrence_is_causal_and_gate_receives_gradient() -> None:
    torch.manual_seed(7)
    module = CoAdaptiveExitNetwork(_TinyNetwork())
    module.train()
    tokens = torch.randint(0, 31, (2, 12))
    changed = tokens.clone()
    changed[:, 8:] = torch.randint(0, 31, changed[:, 8:].shape)

    first = module(tokens)
    second = module(changed)
    torch.testing.assert_close(first[:, :8], second[:, :8])

    first.square().mean().backward()
    assert module.gate_a.proj.weight.grad is not None
    assert module.gate_b.proj.weight.grad is not None
    assert torch.count_nonzero(module.gate_a.proj.weight.grad) > 0
    assert torch.count_nonzero(module.gate_b.proj.weight.grad) > 0


@pytest.mark.properties
def test_micro_batch_partition_consumes_the_same_sampler_slice(
    tmp_path: Path,
) -> None:
    data = np.arange(40_000, dtype=np.uint16) % 257
    path = tmp_path / "tokens.bin"
    data.tofile(path)
    whole = ShuffledSinglePassCorpus(path, vocab_size=257, seed=42)
    split = ShuffledSinglePassCorpus(path, vocab_size=257, seed=42)
    whole.set_seq_len(32)
    split.set_seq_len(32)
    rng = np.random.default_rng(0)

    whole_x, whole_y = whole.random_batch(128, rng)
    first_x, first_y = split.random_batch(64, rng)
    second_x, second_y = split.random_batch(64, rng)

    np.testing.assert_array_equal(whole_x, np.concatenate([first_x, second_x]))
    np.testing.assert_array_equal(whole_y, np.concatenate([first_y, second_y]))
    assert whole.get_sampler_state() == split.get_sampler_state()


@pytest.mark.unit
def test_checkpoint_driver_lands_on_historical_steps(tmp_path: Path) -> None:
    loop = _FakeLoop()
    store = _FakeStore()
    module = _ScheduleRecorder()
    telemetry = _TelemetryRecorder()
    bind_runtime(module, telemetry)
    driver = ReferenceStepCheckpointDriver(
        loop=loop,
        store=store,
        net=object(),
        optimizer=object(),
        ckpt_dir=tmp_path,
        extra_fn=lambda step: {"step": step},
    )

    result = driver.run(total_steps=6_000)

    assert result.steps_used == 6_000
    assert store.saved_steps == [2_931, 5_862]
    assert loop.offsets == [0, 2_931, 5_862]
    assert module.steps == [2_931, 5_862, 6_000]
    assert [event["step"] for event in telemetry.events] == [2_931, 5_862]
