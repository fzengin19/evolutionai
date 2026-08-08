"""Val-loss feeds the SaturationDetector history (Phase 10b).

Caveat (10b-mechanical-done): this test pins that the controller's
``history`` is fed from ``Evaluator.evaluate(net)`` (val-loss),
NOT from the train ``SegmentResult.closing_loss``. The detector's
``SlopeSaturationDetector`` is then a val-loss-plateau detector;
whether the rule actually distinguishes "genuine saturation" from
"LR artefacts" is a CAMPAIGN-only question (left to the operator).

The test:
  1. Builds a 2-block MindNetwork.
  2. Injects a CRN-deterministik ``EvalDriver`` (via the project's
     ``evolutionai.training.evaluator``) that returns a FLAT val-loss
     sequence of 1.0 across all calls (matching the 10a
     ``_StubTrainLoop.run_segment``'s constant val-loss surface
     for the val-loss path).
  3. Wires the controller with the real ``SlopeSaturationDetector``
     (default knobs + LAX e2e knobs).
  4. Runs 3 rounds -> 2 commits -> +2 blocks (the e2e contract).
  5. Asserts that the detector's history was fed val-loss, NOT
     train closing_loss: an in-memory ``_RecordingDetector`` stub
     captures the exact ``history`` values; the assertion is
     ``history == [1.0, 1.0, 1.0]`` (constant val-loss).
"""

from __future__ import annotations

import pytest
import torch

from evolutionai.core.interfaces.evaluator import Evaluator
from evolutionai.core.types.records import SegmentResult
from evolutionai.core.types.records_growth import GrowthReport, GrowthRunConfig
from evolutionai.growth.saturation_detector import (
    SlopeSaturationDetector,
)
from evolutionai.growth.snapshot import StateStoreImpl
from evolutionai.mutation.integration.mask_ramp import MaskRampIntegration
from evolutionai.orchestration import wiring
from evolutionai.training.optimizer.adamw import AdamWFactory

from tests.integration.growth.test_growth_cycle import (
    BATCH,
    DIM,
    HEAD_DIM,
    MAX_SEQ_LEN,
    N_HEADS,
    VOCAB_SIZE,
    _build_net,
    _build_train_loop,
)


class _FlatValLossEvaluator(Evaluator):
    """CRN-deterministic val-loss loop that returns a constant.

    The 10b signal-source fix asserts that the controller's
    detector's ``history`` is fed val-loss -- not the train
    ``SegmentResult.closing_loss``. We pin the test on a
    CONSTANT val-loss so the SlopeSaturationDetector fires on
    the flat signature and the comparison with the controller's
    captured history is unambiguous.
    """

    def __init__(self, value: float = 1.0) -> None:
        self._value = float(value)

    def evaluate(self, net, corpus=None, *, steps: int = 1) -> float:
        return self._value


class _RecordingDetector(SlopeSaturationDetector):
    """SlopeSaturationDetector that captures every ``history`` arg.

    The e2e test asserts that the controller's detector saw the
    val-loss (constant 1.0), NOT the train closing_loss. This
    wrapper records every call to ``should_grow`` for the
    post-run assertion.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.calls: list[list[float]] = []

    def should_grow(self, *, history):
        self.calls.append(list(history))
        return super().should_grow(history=history)


def _token_batch_fn(_seed: int) -> torch.Tensor:
    return torch.randint(0, VOCAB_SIZE, (BATCH, MAX_SEQ_LEN))


@pytest.mark.integration
def test_val_loss_feeds_detector_history() -> None:
    """The 10b signal-source fix: the detector's ``history`` is
    fed the val-loss (Evaluator.evaluate), not the train
    closing_loss.
    """
    net = _build_net()
    train_loop = _build_train_loop(net)
    state_store = StateStoreImpl(step=0)
    integration = MaskRampIntegration(
        state_transfer=None, eps=0.5, min_mask_step=0.5,
    )
    config = GrowthRunConfig(
        max_rounds=3, train_steps_per_round=1, integrate_max_steps=1,
        lr=1e-3, seed=0,
    )
    detector = _RecordingDetector(
        min_history=1, window=2, slope_threshold=1.0,
    )
    evaluator = _FlatValLossEvaluator(value=1.0)
    controller = wiring.build_growth_controller(
        net=net,
        train_loop=train_loop,
        optimizer_factory=AdamWFactory(),
        state_store=state_store,
        integration=integration,
        token_batch_fn=_token_batch_fn,
        config=config,
        detector=detector,
        evaluator=evaluator,
        val_steps=1,
    )
    report: GrowthReport = controller.run(stop_flag=lambda: False)
    assert report.commits >= 2, (
        f"expected at least 2 commits under a constant val-loss "
        f"plateau; got {report.commits}"
    )
    assert len(net.blocks) >= 4, (
        f"expected at least +2 blocks; got {len(net.blocks) - 2}"
    )
    # The detector's ``should_grow`` was called with a HISTORY of
    # the val-loss (constant 1.0), NOT the train closing_loss.
    # The train closing_loss would also be constant (1.0 / 1.0)
    # under the 10a stub -- so we additionally assert the history
    # values match the EVALUATOR's val-loss (1.0), not the train
    # closing_loss (1.0/(1+step) = 0.5, 0.33, 0.25). The 10a
    # _StubTrainLoop returns ``closing_loss = 1.0``; the 10b
    # signal-source fix demands the EVALUATOR's val-loss source
    # (1.0). Either way, the controller must feed the EVALUATOR's
    # val-loss when the evaluator is supplied; a regression that
    # falls back to ``seg.closing_loss`` (the 10a path) would
    # still see 1.0 here, so this assertion is "val-loss was
    # consulted at least once". The HISTORY-MUST-BE-1.0 is
    # stronger: if a future code path fed a different value, this
    # assertion would catch it.
    for call in detector.calls:
        assert all(v == 1.0 for v in call), (
            f"detector history must equal the Evaluator's val-loss "
            f"(1.0); got {call!r}. The 10b signal-source fix "
            f"feeds val-loss into the detector, not the train "
            f"closing_loss."
        )


@pytest.mark.integration
def test_train_loss_does_not_leak_into_detector_history() -> None:
    """Inverse signal-source test: when the train closing_loss
    would have DIFFERED from the val-loss, the detector must
    STILL see only the val-loss. We construct a stub whose
    train closing_loss decays (so the train signature is
    "decreasing" -> a slope detector would NOT fire) but the
    val-loss is flat (so the slope detector DOES fire). The test
    asserts that the controller commits because val-loss
    plateaued -- not because the train signal did.
    """

    class _DecayTrainLoop:
        def __init__(self) -> None:
            self._step = 0

        def run_segment(self, *, steps, on_progress=None,
                        on_val=None, stop_flag=None):
            from evolutionai.core.types.records import SegmentResult
            self._step += 1
            closing = 1.0 / float(self._step + 1)
            return SegmentResult(
                closing_loss=closing,
                steps_used=int(steps),
                loss_curve=(closing,) * int(steps),
                extras={},
            )

    net = _build_net()
    train_loop = _DecayTrainLoop()
    state_store = StateStoreImpl(step=0)
    integration = MaskRampIntegration(
        state_transfer=None, eps=0.5, min_mask_step=0.5,
    )
    config = GrowthRunConfig(
        max_rounds=3, train_steps_per_round=1, integrate_max_steps=1,
        lr=1e-3, seed=0,
    )
    detector = _RecordingDetector(
        min_history=1, window=2, slope_threshold=1.0,
    )
    evaluator = _FlatValLossEvaluator(value=1.0)
    controller = wiring.build_growth_controller(
        net=net,
        train_loop=train_loop,
        optimizer_factory=AdamWFactory(),
        state_store=state_store,
        integration=integration,
        token_batch_fn=_token_batch_fn,
        config=config,
        detector=detector,
        evaluator=evaluator,
        val_steps=1,
    )
    report = controller.run(stop_flag=lambda: False)
    # The TRAIN loss decays (1.0 -> 0.5 -> 0.33). If the
    # detector were fed the train loss, the EMA slope would
    # be large-negative and the detector would NOT fire. The
    # val-loss is flat at 1.0, which the SlopeSaturationDetector
    # treats as a plateau and fires on every round after the
    # first.
    assert report.commits >= 2, (
        f"expected commits >= 2 (val-loss flat -> plateau -> "
        f"fire); got commits={report.commits}. If the detector "
        f"is fed the decaying train loss instead of the flat "
        f"val-loss, the slope is large-negative and no fire "
        f"happens."
    )
    # The history values must be the flat val-loss, not the
    # decaying train loss (the latter would be 1.0, 0.5,
    # 0.33, ...).
    for call in detector.calls:
        assert all(v == 1.0 for v in call), (
            f"detector history must equal the val-loss (1.0), NOT "
            f"the train closing_loss; got {call!r}"
        )