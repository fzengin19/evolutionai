"""Arm-C gateless growth integration tests.

The suite drives the real growth controller for detector and rollback
behavior, then drives ``KosuADriver._build_growth_session`` to verify the
new natural-detector wrapper seam at its actual construction site.
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from evolutionai.core.types.records import SegmentResult
from evolutionai.core.types.records_growth import GrowthRunConfig
from evolutionai.data.corpus import MemmapCorpus
from evolutionai.growth.snapshot import StateStoreImpl
from evolutionai.growth.saturation_detector import SlopeSaturationDetector
from evolutionai.model.network import MindNetwork
from evolutionai.mutation.integration.mask_ramp import MaskRampIntegration
from evolutionai.orchestration import wiring
from evolutionai.training.optimizer.adamw import AdamWFactory

_REPO_ROOT = Path(__file__).resolve().parents[3]
_ARM_C_CODE = (
    _REPO_ROOT
    / "experiments"
    / "growth_selection"
    / "2026-08-12-gateless-residual-growth"
    / "code"
)
_TOURNAMENT_CODE = (
    _REPO_ROOT
    / "experiments"
    / "growth_tournament"
    / "2026-07-30-live-tournament"
    / "code"
)
for _path in (_ARM_C_CODE, _TOURNAMENT_CODE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from gateless_residual_block import GatelessResidualMaskedBlock  # noqa: E402
from relative_slowdown_detector import (  # noqa: E402
    GateAwareNaturalTrigger,
    RelativeSlowdownDetector,
)
from round_logger import RoundLogger  # noqa: E402
from run_kosu_a import (  # noqa: E402
    TINY_SPEC,
    KosuADriver,
    build_run_a_base_spec,
)

_DIM = 32
_VOCAB_SIZE = 64
_SEQ_LEN = 8
_N_HEADS = 4
_HEAD_DIM = _DIM // _N_HEADS
_BATCH = 2


class _StubTrainLoop:
    """Minimal loop driver; the controller still owns every growth round."""

    def __init__(self) -> None:
        self.segments = 0
        self.island_start_idx = -1

    def run_segment(
        self,
        *,
        steps: int,
        on_progress: Any = None,
        on_val: Any = None,
        stop_flag: Any = None,
    ) -> SegmentResult:
        self.segments += 1
        return SegmentResult(
            closing_loss=0.5,
            steps_used=int(steps),
            loss_curve=(0.5,) * int(steps),
            extras={},
        )

    def set_island_start_idx(self, idx: int) -> None:
        self.island_start_idx = int(idx)


class _SequenceEvaluator:
    def __init__(self, values: list[float]) -> None:
        self._values = iter(values)
        self.calls = 0

    def evaluate(self, net: Any, corpus: Any = None, *, steps: int = 1) -> float:
        self.calls += 1
        return float(next(self._values))


def _small_net() -> MindNetwork:
    block = {
        "position": "rope",
        "attention": "softmax",
        "ffn": "swiglu",
        "norm": "pre_rms",
        "cross": "none",
    }
    return MindNetwork(
        dim=_DIM,
        vocab_size=_VOCAB_SIZE,
        max_seq_len=_SEQ_LEN,
        n_blocks=2,
        block_specs=(dict(block), dict(block)),
        cross_specs=({"cross": "none"}, {"cross": "none"}),
        n_heads=_N_HEADS,
        head_dim=_HEAD_DIM,
    )


def _gateless_factory(**kwargs: object) -> GatelessResidualMaskedBlock:
    return GatelessResidualMaskedBlock(**kwargs)


def _controller(
    *,
    net: MindNetwork,
    detector: Any,
    evaluator: Any,
    config: GrowthRunConfig,
) -> Any:
    return wiring.build_growth_controller(
        net=net,
        train_loop=_StubTrainLoop(),  # type: ignore[arg-type]
        optimizer_factory=AdamWFactory(),
        state_store=StateStoreImpl(step=0),
        integration=MaskRampIntegration(
            state_transfer=None,
            eps=0.5,
            min_mask_step=0.5,
        ),
        token_batch_fn=lambda seed: torch.randint(
            0, _VOCAB_SIZE, (_BATCH, _SEQ_LEN)
        ),
        config=config,
        detector=detector,
        evaluator=evaluator,
        val_steps=1,
        auto_wire_freeze_controller=False,
        masked_block_factory=_gateless_factory,
    )


@pytest.mark.integration
def test_direct_relative_slowdown_detector_reaches_second_commit() -> None:
    """SPEC 5: direct RelativeSlowdownDetector has no post-commit gate deadlock."""
    net = _small_net()
    initial_blocks = len(net.blocks)
    detector = RelativeSlowdownDetector(
        ratio_threshold=0.5,
        smoothing=1,
        grad_cv_fn=lambda: 0.1,
        grad_live_fn=lambda: 2,
    )
    evaluator = _SequenceEvaluator([10.0, 9.0, 8.5, 8.4])
    controller = _controller(
        net=net,
        detector=detector,
        evaluator=evaluator,
        config=GrowthRunConfig(
            max_rounds=4,
            train_steps_per_round=1,
            integrate_max_steps=1,
            lr=1e-3,
            regression_rollback_enabled=False,
            recipe_cycle=("warm", "warm"),
        ),
    )

    report = controller.run(stop_flag=lambda: False)

    assert controller._detector is detector
    assert report.commits == 2, (
        f"the direct detector must reach the second commit; got {report}"
    )
    assert report.rollbacks == 0
    assert len(net.blocks) == initial_blocks + 2
    assert all(
        isinstance(block, GatelessResidualMaskedBlock)
        for block in net.blocks[-2:]
    )


@pytest.mark.integration
def test_regression_rollback_is_independent_of_gateless_mask_state() -> None:
    """SPEC 6: a val-loss regression rolls arm C back without a gate verdict."""
    net = _small_net()
    initial_blocks = len(net.blocks)
    initial_embed = net.embed.weight.detach().clone()
    tokens = torch.randint(0, _VOCAB_SIZE, (1, _SEQ_LEN))
    with torch.no_grad():
        initial_output = net(tokens).detach().clone()

    # Calls: round-1 history, round-2 history, pre-grow, post-integrate.
    # The detector fires on the flat two-point history; only the final value
    # regresses, forcing the production regression comparison and restore.
    evaluator = _SequenceEvaluator([0.1, 0.1, 0.1, 1.0])
    controller = _controller(
        net=net,
        detector=SlopeSaturationDetector(
            min_history=2,
            window=2,
            slope_threshold=1.0,
        ),
        evaluator=evaluator,
        config=GrowthRunConfig(
            max_rounds=2,
            train_steps_per_round=1,
            integrate_max_steps=1,
            lr=1e-3,
            regression_rollback_enabled=True,
            regression_margin=0.0,
            val_regression_eps=1.0,
            recipe_cycle=("warm",),
        ),
    )

    report = controller.run(stop_flag=lambda: False)

    assert report.commits == 0
    assert report.rollbacks == 1
    assert len(net.blocks) == initial_blocks
    assert torch.equal(net.embed.weight, initial_embed)
    with torch.no_grad():
        restored_output = net(tokens)
    assert torch.equal(restored_output, initial_output), (
        "regression rollback must restore arm C byte-exactly without reading a gate"
    )


def _tiny_base_spec() -> Any:
    base_spec = build_run_a_base_spec(TINY_SPEC)
    net = wiring.build_base_network(base_spec)
    return dataclasses.replace(
        base_spec,
        expected_param_count=sum(param.numel() for param in net.parameters()),
    )


def _dev_corpus(base_spec: Any) -> MemmapCorpus:
    corpus = MemmapCorpus(
        _REPO_ROOT / "data" / "dev.bin",
        vocab_size=int(base_spec.vocab_size),
    )
    corpus.set_seq_len(int(base_spec.seq_len))
    corpus.batch_size = int(base_spec.micro_batch)
    return corpus


def _build_trigger_driver(
    run_dir: Path,
    *,
    wrap_natural_detector: Any = None,
) -> tuple[KosuADriver, Any]:
    """Drive the production trigger construction and return its live session."""
    run_dir.mkdir(parents=True, exist_ok=True)
    spec = dataclasses.replace(
        TINY_SPEC,
        base_scale=1.0,
        growth_events=0,
        max_rounds_cap=0,
    )
    driver = KosuADriver(
        run_dir=run_dir,
        spec=spec,
        device="cpu",
        base_runner=lambda: None,
        restore_base=lambda session: None,
        corpus_factory=lambda base_spec: (
            _dev_corpus(base_spec),
            _dev_corpus(base_spec),
        ),
        probe_corpus_factory=_dev_corpus,
        wrap_natural_detector=wrap_natural_detector,
    )
    driver.base_spec = _tiny_base_spec()
    session = driver._build_growth_session(replay_specs=[])
    return driver, session


@pytest.mark.integration
def test_wrap_natural_detector_default_preserves_gate_aware_trigger(
    tmp_path: Path,
) -> None:
    """SPEC 7: omitting the seam retains the production gate-aware wrapper."""
    driver, session = _build_trigger_driver(tmp_path / "default")

    assert isinstance(driver._trigger, RoundLogger)
    assert session.growth_controller._detector is driver._trigger
    assert isinstance(driver._trigger._wrapped, GateAwareNaturalTrigger)


@pytest.mark.integration
def test_identity_natural_detector_wrap_bypasses_gate_aware_trigger(
    tmp_path: Path,
) -> None:
    """SPEC 7 companion: arm C's identity wrap installs the real detector."""
    wrapped: list[RelativeSlowdownDetector] = []

    def identity(
        natural: RelativeSlowdownDetector,
    ) -> RelativeSlowdownDetector:
        wrapped.append(natural)
        return natural

    driver, session = _build_trigger_driver(
        tmp_path / "identity",
        wrap_natural_detector=identity,
    )

    assert len(wrapped) == 1
    assert isinstance(driver._trigger, RoundLogger)
    assert session.growth_controller._detector is driver._trigger
    assert driver._trigger._wrapped is wrapped[0]
    assert isinstance(driver._trigger._wrapped, RelativeSlowdownDetector)
    assert not isinstance(driver._trigger._wrapped, GateAwareNaturalTrigger)
