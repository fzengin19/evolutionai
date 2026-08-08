"""MASK_RAMP integration strategy (plan section 3.4 — baseline).

Default baseline: slowly unfreeze a freshly inserted block by ramping
its mask from 0.0 to 1.0 across the integration window. The mask
multiplier is applied through ``MaskedBlock.set_mask`` so the residual
contribution grows linearly; this preserves the function-preserving
contract (plan §5.0 invariant #2) at step 0 and converges the block
to its full effect by the end of the window.

The strategy drives an injected ``TrainLoop`` (the abstract ABC from
``core.interfaces``, never the concrete ``training.loop.TrainLoop`` —
plan §3.4 layer rule). It does NOT rewrite the step loop; it calls
``run_segment`` with ``steps=1`` so the per-step cadence stays under
the trainer's sole ownership (plan §3.7 ownership rule).
"""

from __future__ import annotations

from evolutionai.core.interfaces.integration import IntegrationStrategy
from evolutionai.core.interfaces.model import Network
from evolutionai.core.interfaces.optimizer import OptimizerStateTransfer
from evolutionai.core.interfaces.trainer import TrainLoop
from evolutionai.core.types.descriptors import MutationHandle
from evolutionai.core.types.records import IntegrationReport
from evolutionai.mutation.integration._helpers import (
    extract_new_params,
    register_new_params,
)

__all__ = ["MaskRampIntegration"]


class MaskRampIntegration(IntegrationStrategy):
    """Baseline integration: ramp the new block's mask from 0.0 to 1.0.

    Args:
        eps: convergence tolerance. Integration succeeds as soon as the
            trainer reports ``closing_loss <= baseline_loss * (1 + eps)``.
        min_mask_step: minimum mask increment per step (default 1e-3)
            so even very short windows make observable progress.
    """

    def __init__(
        self,
        state_transfer: OptimizerStateTransfer | None = None,
        eps: float = 0.01,
        min_mask_step: float = 1e-3,
    ) -> None:
        if eps < 0.0:
            raise ValueError(f"MaskRampIntegration eps must be >= 0; got {eps}")
        if min_mask_step <= 0.0:
            raise ValueError(
                f"MaskRampIntegration min_mask_step must be > 0; got {min_mask_step}"
            )
        self._state_transfer: OptimizerStateTransfer = state_transfer
        self._eps = float(eps)
        self._min_mask_step = float(min_mask_step)

    def integrate(
        self,
        net: Network,
        handle: MutationHandle,
        optimizer: object,  # torch.optim.Optimizer — kept as object to avoid import
        trainer: TrainLoop,
        baseline_loss: float,
        *,
        max_steps: int,
    ) -> IntegrationReport:
        """Drive the mask ramp by calling ``trainer.run_segment(steps=1)``.

        Each step applies a linear mask increment toward 1.0; early-exits
        as soon as ``closing_loss <= baseline_loss * (1 + eps)``. Never
        rewrites the step loop — only configures it.

        Plan section A.7 B2: the freshly-inserted block's parameters
        MUST be registered with the live optimizer (at base lr) so the
        ramp's forward+backward drives gradient into the new params and
        ``optimizer.step()`` updates them.
        """
        new_params = extract_new_params(handle)
        if new_params:
            base_lr = float(optimizer.param_groups[0].get("lr", 0.0)) if (
                hasattr(optimizer, "param_groups") and optimizer.param_groups
            ) else 0.0
            register_new_params(optimizer, new_params, lr=base_lr)
        # ``state_transfer`` is optional: when None, the strategy still
        # drives the trainer but skips seeding the new params' Adam
        # state. Without this guard a default-constructed strategy
        # (e.g. ``MaskRampIntegration()`` with no transfer) would
        # crash on the first integrate() call -- the B3 footgun.
        if self._state_transfer is not None:
            self._state_transfer.transfer(optimizer, net, handle)

        if max_steps <= 0:
            raise ValueError(f"MaskRampIntegration max_steps must be > 0; got {max_steps}")

        if not hasattr(handle.wrapped, "set_mask"):
            raise TypeError(
                f"MaskRampIntegration requires the mutation handle's wrapped module to "
                f"expose set_mask; got {type(handle.wrapped).__name__}"
            )

        threshold = float(baseline_loss) * (1.0 + self._eps)
        mask_increment = max(self._min_mask_step, 1.0 / float(max_steps))

        wrapped = handle.wrapped
        wrapped.set_mask(0.0)
        current_mask = 0.0
        closing_loss: float | None = None
        steps_used = 0

        for step_idx in range(int(max_steps)):
            current_mask = min(1.0, current_mask + mask_increment)
            wrapped.set_mask(current_mask)

            segment = trainer.run_segment(steps=1)
            steps_used += 1
            closing_loss = float(segment.closing_loss)

            if closing_loss <= threshold:
                return IntegrationReport(
                    steps_used=steps_used,
                    final_loss=closing_loss,
                    converged=True,
                    reason=f"loss {closing_loss:.4f} <= baseline*eps threshold "
                    f"{threshold:.4f} at step {steps_used}",
                )

        assert closing_loss is not None
        return IntegrationReport(
            steps_used=steps_used,
            final_loss=closing_loss,
            converged=False,
            reason=f"mask ramp exhausted {steps_used}/{max_steps} steps; "
            f"ending loss {closing_loss:.4f} > threshold {threshold:.4f}",
        )