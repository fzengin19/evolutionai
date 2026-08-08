"""ASYMMETRIC_OPTIM integration strategy (plan section 3.4).

Reference-report §1.3 SPARKLING-style asymmetric optimiser: the new
block's parameters are zero-initialised (so the function-preserving
contract holds — plan §5.0 invariant #2 — and the network's forward
is byte-exact at apply-time), then routed through a dedicated
``lr=0`` param group that ramps linearly from 0.0 to the base LR
across the integration window. Crucially, the new params DO NOT
inherit the base optimiser's Adam moments — their momentum buffers
start fresh, while the base optimiser state is left untouched so the
rest of the network continues to train with its existing schedule.

Compared with ``FrozenWarmupIntegration``:
- The new params are NOT frozen (``requires_grad=True`` from the
  start); the strategy just zeroes their optimiser signal.
- The ramp is gradient-based, not parameter-freeze-based.
- The base optimiser's momentum/variance state is preserved — only
  the new param group is created.

Drives an injected ``TrainLoop`` (abstract ABC from
``core.interfaces``, never the concrete ``training.loop.TrainLoop`` —
plan §3.4 layer rule). Does NOT rewrite the step loop; calls
``run_segment(steps=1)`` so per-step cadence stays under the
trainer's sole ownership (plan §3.7 ownership rule).
"""

from __future__ import annotations

from evolutionai.core.interfaces.integration import IntegrationStrategy
from evolutionai.core.interfaces.model import Network
from evolutionai.core.interfaces.optimizer import OptimizerStateTransfer
from evolutionai.core.interfaces.trainer import TrainLoop
from evolutionai.core.types.descriptors import MutationHandle
from evolutionai.core.types.records import IntegrationReport
from evolutionai.mutation.integration._helpers import extract_new_params, is_plateau


__all__ = ["AsymmetricOptimIntegration"]


class AsymmetricOptimIntegration(IntegrationStrategy):
    """Asymmetric-optimizer + lr-ramp integration (plan §3.4, SPARKLING §1.3).

    Args:
        eps: convergence tolerance — success exit when
            ``closing_loss <= baseline_loss * (1 + eps)``.
        plateau_window: rolling window size (in steps) for the
            catch-up plateau detector (same semantics as FrozenWarmup).
        plateau_min_improvement: minimum absolute drop in the
            rolling mean required to count as "still improving".
    """

    def __init__(
        self,
        state_transfer: OptimizerStateTransfer | None = None,
        eps: float = 0.01,
        plateau_window: int = 8,
        plateau_min_improvement: float = 1e-3,
    ) -> None:
        if eps < 0.0:
            raise ValueError(f"AsymmetricOptimIntegration eps must be >= 0; got {eps}")
        if plateau_window < 2:
            raise ValueError(
                f"AsymmetricOptimIntegration plateau_window must be >= 2; "
                f"got {plateau_window}"
            )
        if plateau_min_improvement < 0.0:
            raise ValueError(
                "AsymmetricOptimIntegration plateau_min_improvement must be >= 0; "
                f"got {plateau_min_improvement}"
            )
        self._state_transfer: OptimizerStateTransfer = state_transfer
        self._eps = float(eps)
        self._plateau_window = int(plateau_window)
        self._plateau_min_improvement = float(plateau_min_improvement)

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
        """Drive the lr-ramp via ``trainer.run_segment(steps=1)``.

        The new param group is created with ``lr=0`` and the base
        optimiser's existing state is left untouched. Each step ramps
        the new group's lr by ``base_lr / max_steps``; early-exits on
        success or plateau.
        """
        if max_steps <= 0:
            raise ValueError(
                f"AsymmetricOptimIntegration max_steps must be > 0; got {max_steps}"
            )

        new_params = extract_new_params(handle)
        if not new_params:
            raise ValueError(
                "AsymmetricOptimIntegration could not find any nn.Parameter on the "
                "mutation handle's wrapped module"
            )

        threshold = float(baseline_loss) * (1.0 + self._eps)
        base_lr = _infer_base_lr(optimizer)
        added_group_idx = _add_zero_lr_group(optimizer, new_params=new_params)
        # Plan section A.7 B3: the freshly-inserted params need their own
        # optimizer state (momentum / variance). Without this the first
        # Adam step on the new group would silently no-op (Adam
        # ``setdefault`` fills missing state lazily, but a real
        # training loop hits NaNs before the lazy init completes).
        # ``state_transfer=None`` is a deliberate opt-out: the strategy
        # drives the trainer either way and merely skips the state-seed
        # step (the B3 None-crash footgun guard).
        if self._state_transfer is not None:
            self._state_transfer.transfer(optimizer, net, handle)
        ramp_increment = float(base_lr) / float(max_steps) if base_lr > 0.0 else 0.0
        current_lr = 0.0

        steps_used = 0
        loss_history: list[float] = []
        closing_loss: float | None = None
        try:
            for step_idx in range(int(max_steps)):
                current_lr = float(base_lr) * (float(step_idx + 1) / float(max_steps))
                _set_group_lr(optimizer, group_idx=added_group_idx, lr=current_lr)

                segment = trainer.run_segment(steps=1)
                steps_used += 1
                current_loss = float(segment.closing_loss)
                loss_history.append(current_loss)
                closing_loss = current_loss

                if current_loss <= threshold:
                    return IntegrationReport(
                        steps_used=steps_used,
                        final_loss=current_loss,
                        converged=True,
                        reason=(
                            f"asymmetric ramp closed at {current_loss:.4f} <= "
                            f"baseline*eps threshold {threshold:.4f} at step {steps_used}"
                        ),
                    )

                if is_plateau(
                    loss_history,
                    window=self._plateau_window,
                    min_improvement=self._plateau_min_improvement,
                ):
                    return IntegrationReport(
                        steps_used=steps_used,
                        final_loss=current_loss,
                        converged=True,
                        reason=(
                            f"asymmetric ramp plateaued (no improvement > "
                            f"{self._plateau_min_improvement} over the last "
                            f"{self._plateau_window} steps) at step {steps_used}"
                        ),
                    )

            return IntegrationReport(
                steps_used=steps_used,
                final_loss=closing_loss if closing_loss is not None else float(baseline_loss),
                converged=False,
                reason=(
                    f"asymmetric ramp exhausted {steps_used}/{max_steps} steps; "
                    f"ending loss {closing_loss:.4f} > threshold {threshold:.4f}"
                ),
            )
        finally:
            # Restore the new group to base_lr so the rest of training continues
            # at the standard schedule — but keep the group in place so the new
            # params stay registered with the optimiser (plan §3.4 SPARKLING).
            _set_group_lr(optimizer, group_idx=added_group_idx, lr=base_lr)


# ---- helpers ---------------------------------------------------------------


def _infer_base_lr(optimizer: object) -> float:
    """Read the first optimizer group's ``lr`` as the base LR for the ramp."""
    from torch.optim import Optimizer

    if not isinstance(optimizer, Optimizer):
        return 0.0
    if not optimizer.param_groups:
        return 0.0
    return float(optimizer.param_groups[0].get("lr", 0.0))


def _add_zero_lr_group(optimizer: object, *, new_params: list[object]) -> int:
    """Add a fresh param group containing ``new_params`` with ``lr=0``.

    Returns the index of the newly-created group. If ``optimizer`` is
    not a ``torch.optim.Optimizer`` the call is a no-op and the
    strategy degrades safely (returns index 0 for caller
    compatibility).

    The new group must contain the ``nn.Parameter`` instances
    themselves (NOT ``p.data`` Tensor views) so PyTorch's
    ``Optimizer.step()`` reads ``param.grad`` from the same object
    that autograd populates. Plan section A.7 B2.

    Filters out non-Parameter test doubles so unit tests that pass
    ``_Param`` dataclass objects don't blow up ``add_param_group``'s
    validation.
    """
    from torch.nn import Parameter
    from torch.optim import Optimizer

    if not isinstance(optimizer, Optimizer):
        return 0
    real_params = [p for p in new_params if isinstance(p, Parameter)]
    if not real_params:
        return len(optimizer.param_groups) - 1
    new_group = {"params": real_params, "lr": 0.0}
    optimizer.add_param_group(new_group)
    return len(optimizer.param_groups) - 1


def _set_group_lr(optimizer: object, *, group_idx: int, lr: float) -> None:
    """Set the lr on the group at ``group_idx`` (no-op on non-Optimizer)."""
    from torch.optim import Optimizer

    if not isinstance(optimizer, Optimizer):
        return
    if group_idx < 0 or group_idx >= len(optimizer.param_groups):
        return
    optimizer.param_groups[group_idx]["lr"] = float(lr)