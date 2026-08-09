"""SaturationDetector implementations (Phase 10a + 10b).

Phase 10a shipped a trivial step-budget trigger
(``StepBudgetSaturationDetector``) that fired every N training
steps regardless of ``val_loss`` trajectory. The 10a controller
defaulted to this detector; Phase 10b replaces it with a real
val-loss-plateau detector that distinguishes "genuine
saturation" (val_loss flattens while train_loss still drops)
from "learning-rate artefact" (train_loss plateau, val_loss
still dropping). The real "is the effective LR still in the
working zone" signal lands in 10d via the deferred ``lr_stable``
hook -- the 10b detector calls the hook but treats the AdamW
default (``lr_stable = lambda: True``) as the working
assumption. A production campaign would wire a real effective-LR
probe there.

Caveat (10b-mechanical-done): "the detector fires on the
documented rule" is testable; "the rule actually distinguishes
genuine saturation from LR artefacts" is a CAMPAIGN-only
question. The 10b unit tests pin the firing rule's MECHANICS
(monotonically-decreasing -> no fire; flat -> fire; same input
-> same verdict; ``lr_stable = False`` -> no fire even on a
plateau). Whether the EMA-slope threshold is the right knob
for the campaign is left to the campaign operator.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from evolutionai.core.interfaces.growth import SaturationDetector


class StepBudgetSaturationDetector(SaturationDetector):
    """Fires ``True`` after ``every_n_steps`` training steps.

    Phase 10a placeholder; retained for backwards compatibility with
    the 10a controller test (the trivial trigger is the right
    surface for the 10a controller's mechanical plumbing tests).
    Phase 10b prefers ``SlopeSaturationDetector``; the wiring
    factory's default is the slope variant, the step-budget
    variant is opt-in via ``detector=StepBudgetSaturationDetector(...)``.
    """

    def __init__(self, every_n_steps: int = 1) -> None:
        if every_n_steps < 1:
            raise ValueError(
                f"every_n_steps must be >= 1; got {every_n_steps}"
            )
        self._every_n_steps = int(every_n_steps)

    def should_grow(self, *, history: Sequence[float]) -> bool:
        return len(history) >= self._every_n_steps


class NeverGrowSaturationDetector(SaturationDetector):
    """Never fires, regardless of history.

    The mirror case of ``StepBudgetSaturationDetector``: useful to
    injected wherever a caller needs to run the real training loop
    with growth structurally impossible (e.g. a no-growth control
    run proving the driver holds/stops safely with zero commits).
    """

    def should_grow(self, *, history: Sequence[float]) -> bool:
        return False


class SlopeSaturationDetector(SaturationDetector):
    """Phase 10b real (val-loss-plateau) SaturationDetector.

    Decision rule (10b-mechanical-done): a growth fires when BOTH
    of the following hold:

      (a) the EMA-smoothed slope of the last ``window`` entries in
          ``history`` has ``|slope| < slope_threshold`` (the val-loss
          is essentially flat), AND
      (b) ``lr_stable()`` returns True (the optimiser is still in
          the working LR zone; a frozen / diverged LR would make
          the slope artefactually flat).

    CRN-determinism: the slope computation is a pure function of
    the input ``history`` and the EMA state seeded by the
    constructor's ``ema_alpha``; the same ``history`` always
    produces the same ``should_grow`` decision.

    Caveat (campaign-only): whether the EMA slope + threshold
    knobs are the right shape for "genuine saturation" is left to
    the campaign operator. The detector's job is to fire on the
    DOCUMENTED rule; whether the rule is the right one is a
    production-time question.
    """

    def __init__(
        self,
        *,
        window: int = 5,
        ema_alpha: float = 0.3,
        slope_threshold: float = 1e-3,
        min_history: int = 5,
        lr_stable: Callable[[], bool] | None = None,
    ) -> None:
        if window < 1:
            raise ValueError(
                f"SlopeSaturationDetector window must be >= 1; got {window}"
            )
        if not 0.0 < ema_alpha <= 1.0:
            raise ValueError(
                f"SlopeSaturationDetector ema_alpha must be in (0, 1]; "
                f"got {ema_alpha}"
            )
        if slope_threshold < 0.0:
            raise ValueError(
                f"SlopeSaturationDetector slope_threshold must be >= 0; "
                f"got {slope_threshold}"
            )
        if min_history < 1:
            raise ValueError(
                f"SlopeSaturationDetector min_history must be >= 1; "
                f"got {min_history}"
            )
        self._window = int(window)
        self._ema_alpha = float(ema_alpha)
        self._slope_threshold = float(slope_threshold)
        self._min_history = int(min_history)
        # Default ``lr_stable = True`` for the AdamW iskele -- a
        # constant LR is always in the working zone. The 10d hook
        # replaces this with a real effective-LR probe.
        self._lr_stable: Callable[[], bool] = (
            lr_stable if lr_stable is not None else (lambda: True)
        )

    def should_grow(self, *, history: Sequence[float]) -> bool:
        if len(history) < self._min_history:
            return False
        # If the deferred hook says the LR is not stable, we
        # refuse to fire even on a flat slope (an LR artefact
        # would produce the same shape; distinguishing them needs
        # the real probe).
        if not self._lr_stable():
            return False
        # Use the most-recent ``window`` entries for the slope
        # estimate.
        recent = list(history[-self._window:])
        if len(recent) < 2:
            return False
        # EMA of the slope estimate between consecutive entries.
        # We use the standard EMA ``y_t = a*x_t + (1-a)*y_{t-1}`` on
        # the first-difference of ``recent``. The slope magnitude
        # is the absolute value of the EMA. A perfectly flat
        # history yields an EMA of zero (well below any positive
        # threshold).
        slope = 0.0
        ema = 0.0
        for i in range(1, len(recent)):
            diff = recent[i] - recent[i - 1]
            ema = self._ema_alpha * diff + (1.0 - self._ema_alpha) * ema
        slope = abs(ema)
        return slope < self._slope_threshold