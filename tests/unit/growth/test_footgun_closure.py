"""10b footgun-closure unit tests.

Caveat (10b-mechanical-done): these tests pin that a
``SlopeSaturationDetector`` built without an ``Evaluator`` is
IMPOSSIBLE -- the ``GrowthControllerImpl`` guard raises
``ValueError``. Without the guard, the controller silently
falls back to the train ``seg.closing_loss`` (the classic
"plato == LR artefact" trap); the guard makes the failure
explicit at construction time.

The trivial step-budget detector (``StepBudgetSaturationDetector``)
is fine with the train fallback because it does not look at
the loss value itself (it counts entries), so the train-vs-val
distinction is moot.
"""

from __future__ import annotations

import pytest

from evolutionai.growth.growth_controller import GrowthControllerImpl
from evolutionai.growth.saturation_detector import (
    SlopeSaturationDetector,
    StepBudgetSaturationDetector,
)
from evolutionai.mutation.integration.mask_ramp import MaskRampIntegration
from evolutionai.training.optimizer.adamw import AdamWFactory


class _StubTrainLoop:
    def __init__(self) -> None:
        self._step_count = 0

    def run_segment(self, *, steps, on_progress=None,
                    on_val=None, stop_flag=None):
        from evolutionai.core.types.records import SegmentResult
        self._step_count += 1
        return SegmentResult(
            closing_loss=0.0,
            steps_used=int(steps),
            loss_curve=(0.0,) * int(steps),
            extras={},
        )


def _make_net():
    from evolutionai.model.network import MindNetwork
    block_specs = (
        {
            "position": "rope",
            "attention": "softmax",
            "ffn": "swiglu",
            "norm": "pre_rms",
            "cross": "none",
        },
        {
            "position": "rope",
            "attention": "softmax",
            "ffn": "swiglu",
            "norm": "pre_rms",
            "cross": "none",
        },
    )
    cross_specs = ({"cross": "none"}, {"cross": "none"})
    return MindNetwork(
        dim=32, vocab_size=64, max_seq_len=8, n_blocks=2,
        block_specs=block_specs, cross_specs=cross_specs,
        n_heads=4, head_dim=8,
    )


def test_per_round_reseed_offset_advances_with_round() -> None:
    """M3: each round reseeds with ``seed + live_round_index``, so per-round
    stochasticity is DISTINCT.

    The previous code passed a loop-invariant ``rounds`` snapshot, so every
    round reseeded to the same state (identical per-round stochasticity).
    """
    from evolutionai.core.types.records_growth import GrowthRunConfig

    seeds_seen: list[int] = []

    def recording_token_fn(seed: int):
        seeds_seen.append(int(seed))
        return None

    class _NeverGrow:
        def should_grow(self, *, history) -> bool:
            return False

    net = _make_net()
    controller = GrowthControllerImpl(
        net=net,
        train_loop=_StubTrainLoop(),
        optimizer_factory=AdamWFactory(),
        state_store=None,
        integration=MaskRampIntegration(
            state_transfer=None, eps=0.5, min_mask_step=0.5,
        ),
        token_batch_fn=recording_token_fn,
        detector=_NeverGrow(),
        config=GrowthRunConfig(seed=100, max_rounds=3),
        evaluator=None,
    )
    controller.run(stop_flag=lambda: False)
    assert seeds_seen == [100, 101, 102], (
        f"per-round reseed offset must advance with the round index "
        f"(distinct per round), got {seeds_seen}"
    )


def test_slope_detector_without_evaluator_raises() -> None:
    """The 10b footgun-closure: a ``SlopeSaturationDetector``
    built without an ``Evaluator`` (which would silently fall
    back to the train ``seg.closing_loss``) is REJECTED at
    construction time.
    """
    net = _make_net()
    with pytest.raises(ValueError) as excinfo:
        GrowthControllerImpl(
            net=net,
            train_loop=_StubTrainLoop(),
            optimizer_factory=AdamWFactory(),
            state_store=None,
            integration=MaskRampIntegration(
                state_transfer=None, eps=0.5, min_mask_step=0.5,
            ),
            token_batch_fn=lambda seed: None,
            detector=SlopeSaturationDetector(),
            evaluator=None,
        )
    assert "SlopeSaturationDetector" in str(excinfo.value)
    assert "Evaluator" in str(excinfo.value)


def test_step_budget_detector_without_evaluator_is_fine() -> None:
    """The trivial step-budget detector does not look at the
    loss value (it counts entries), so the train fallback is
    semantically fine -- the controller does NOT raise.
    """
    net = _make_net()
    # No raise; construct successfully.
    controller = GrowthControllerImpl(
        net=net,
        train_loop=_StubTrainLoop(),
        optimizer_factory=AdamWFactory(),
        state_store=None,
        integration=MaskRampIntegration(
            state_transfer=None, eps=0.5, min_mask_step=0.5,
        ),
        token_batch_fn=lambda seed: None,
        detector=StepBudgetSaturationDetector(every_n_steps=1),
        evaluator=None,
    )
    assert controller is not None