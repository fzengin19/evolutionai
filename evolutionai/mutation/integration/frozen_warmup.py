"""FROZEN_WARMUP integration strategy (plan section 3.4).

Three-phase dynamic unfreeze:

1. **WARMUP**: keep the new block's parameters frozen
   (``requires_grad=False``) for ``warmup_steps`` so the optimiser
   and scheduler stabilise around the new topology.
2. **CATCH-UP**: unfreeze the new params and run with an elevated
   learning rate multiplier (``high_lr_mult``, default 2.5x) until
   either (a) ``closing_loss <= baseline_loss * (1 + eps)`` — early
   success exit — or (b) the catch-up loss curve plateaus (the
   rolling mean stops improving) — early plateau exit. Both exits
   count as ``converged=True``; the strategy adapts its budget.
3. **RETURN**: restore ``requires_grad=True`` on every new param
   and reset the learning rate multiplier to 1.0 so the rest of the
   training run continues at the standard schedule.

The strategy drives an injected ``TrainLoop`` (abstract ABC from
``core.interfaces``, never the concrete ``training.loop.TrainLoop`` —
plan §3.4 layer rule). It does NOT rewrite the step loop; it calls
``run_segment(steps=1)`` so the per-step cadence stays under the
trainer's sole ownership (plan §3.7 ownership rule).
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
    is_plateau,
    register_new_params,
)

__all__ = ["FrozenWarmupIntegration"]


class FrozenWarmupIntegration(IntegrationStrategy):
    """Three-phase frozen-warmup integration (plan §3.4).

    Args:
        warmup_steps: how many steps to keep the new params frozen
            before unfreezing (default 4).
        high_lr_mult: learning-rate multiplier applied to the new
            params during the catch-up phase (default 2.5; plan §3.4
            recommends 2-3x).
        eps: convergence tolerance — success exit when
            ``closing_loss <= baseline_loss * (1 + eps)``.
        plateau_window: rolling window size (in steps) used to
            detect a plateau in the catch-up phase.
        plateau_min_improvement: minimum absolute drop in the
            rolling mean required to count as "still improving".
            A window where the best-to-worst span is smaller than
            this value is treated as plateaued.
    """

    def __init__(
        self,
        state_transfer: OptimizerStateTransfer | None = None,
        warmup_steps: int = 4,
        high_lr_mult: float = 2.5,
        eps: float = 0.01,
        plateau_window: int = 8,
        plateau_min_improvement: float = 1e-3,
    ) -> None:
        if warmup_steps < 0:
            raise ValueError(
                f"FrozenWarmupIntegration warmup_steps must be >= 0; got {warmup_steps}"
            )
        if high_lr_mult < 1.0:
            raise ValueError(
                f"FrozenWarmupIntegration high_lr_mult must be >= 1.0; got {high_lr_mult}"
            )
        if eps < 0.0:
            raise ValueError(f"FrozenWarmupIntegration eps must be >= 0; got {eps}")
        if plateau_window < 2:
            raise ValueError(
                f"FrozenWarmupIntegration plateau_window must be >= 2; "
                f"got {plateau_window}"
            )
        if plateau_min_improvement < 0.0:
            raise ValueError(
                "FrozenWarmupIntegration plateau_min_improvement must be >= 0; "
                f"got {plateau_min_improvement}"
            )
        self._state_transfer: OptimizerStateTransfer = state_transfer
        self._warmup_steps = int(warmup_steps)
        self._high_lr_mult = float(high_lr_mult)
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
        """Drive the three-phase warmup via ``trainer.run_segment(steps=1)``."""

        if max_steps <= 0:
            raise ValueError(
                f"FrozenWarmupIntegration max_steps must be > 0; got {max_steps}"
            )

        new_params = extract_new_params(handle)
        if not new_params:
            raise ValueError(
                "FrozenWarmupIntegration could not find any nn.Parameter on the "
                "mutation handle's wrapped module to freeze / unfreeze"
            )

        # Plan section A.7 B2: the dock MUST hand the freshly-inserted
        # parameters to the live optimizer. Without this, optimizer.step()
        # iterates only the registered param_groups and silently skips
        # the new block's tensors, so the new block is left at its
        # ``init.init()`` values forever.
        base_lr = float(optimizer.param_groups[0].get("lr", 0.0)) if (
            hasattr(optimizer, "param_groups") and optimizer.param_groups
        ) else 0.0
        register_new_params(optimizer, new_params, lr=base_lr)
        # Plan section A.7 B3: seed the new group's optimizer state
        # (momentum / variance / step). Without this the first Adam
        # step on the freshly-inserted params would NaN (Adam
        # ``setdefault`` fills missing state lazily but on the first
        # ``step()`` the missing exp_avg_sq is treated as zero and
        # the denom becomes ``eps`` -- which IS a no-op rather than a
        # NaN -- but the trainable signal only re-engages on the
        # SECOND step. The transfer call below makes the first step
        # the meaningful one. ``state_transfer=None`` is a deliberate
        # opt-out: the strategy drives the trainer either way and
        # merely skips the state-seed step.
        if self._state_transfer is not None:
            self._state_transfer.transfer(optimizer, net, handle)

        threshold = float(baseline_loss) * (1.0 + self._eps)
        steps_used = 0
        loss_history: list[float] = []
        target_param_ids = {id(p) for p in new_params}

        # ---- Phase 1: WARMUP (frozen) --------------------------------------
        for param in new_params:
            param.requires_grad_(False)
        try:
            warmup_budget = min(self._warmup_steps, max_steps)
            for _ in range(warmup_budget):
                if steps_used >= max_steps:
                    break
                segment = trainer.run_segment(steps=1)
                steps_used += 1
                loss_history.append(float(segment.closing_loss))

            # ---- Phase 2: CATCH-UP (unfrozen, high-LR) -------------------
            for param in new_params:
                param.requires_grad_(True)
            _set_lr_mult(
                optimizer,
                target_param_ids=target_param_ids,
                mult=self._high_lr_mult,
            )

            catchup_steps = max_steps - steps_used
            for _step_idx in range(catchup_steps):
                if steps_used >= max_steps:
                    break
                segment = trainer.run_segment(steps=1)
                steps_used += 1
                current_loss = float(segment.closing_loss)
                loss_history.append(current_loss)

                # Early success: loss <= threshold
                if current_loss <= threshold:
                    return IntegrationReport(
                        steps_used=steps_used,
                        final_loss=current_loss,
                        converged=True,
                        reason=(
                            f"catch-up closed at {current_loss:.4f} <= "
                            f"baseline*eps threshold {threshold:.4f} at step {steps_used}"
                        ),
                    )

                # Early plateau: rolling mean has not improved enough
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
                            f"catch-up plateaued (no improvement > "
                            f"{self._plateau_min_improvement} over the last "
                            f"{self._plateau_window} steps) at step {steps_used}"
                        ),
                    )

            # ---- Phase 3: exhausted budget -------------------------------
            return IntegrationReport(
                steps_used=steps_used,
                final_loss=loss_history[-1] if loss_history else float(baseline_loss),
                converged=False,
                reason=(
                    f"warmup+catch-up exhausted {steps_used}/{max_steps} steps; "
                    f"ending loss {loss_history[-1]:.4f} > threshold {threshold:.4f}"
                ),
            )
        finally:
            # Single owner of cleanup: idempotent restoration regardless
            # of which exit path (success, plateau, exhausted, or
            # exception) the integration took.
            for param in new_params:
                param.requires_grad_(True)
            _set_lr_mult(optimizer, target_param_ids=target_param_ids, mult=1.0)


# ---- helpers ---------------------------------------------------------------


def _set_lr_mult(optimizer: object, *, target_param_ids: set[int], mult: float) -> None:
    """Multiply ``lr`` by ``mult`` on optimizer groups whose params are ALL targets.

    Skips any group that mixes target params with pre-existing base
    params — multiplying the entire group's lr would silently scale the
    base network's schedule too, which contradicts the strategy's
    docstring promise ("the rest of the network continues to train at
    its standard schedule"). For mixed groups, callers should add the
    new params to a dedicated ``param_group`` themselves
    (``AsymmetricOptimIntegration`` does this proactively; for the
    frozen-warmup variant the trade-off is "subtle no-op" rather than
    "shape the optimiser topology").

    If ``optimizer`` is not a ``torch.optim.Optimizer`` (e.g. a custom
    wrapper in tests) the call is a no-op — the strategy still drives
    the trainer, it just can't adjust the learning rate schedule.
    """
    from torch.optim import Optimizer

    if not isinstance(optimizer, Optimizer):
        return
    for group in optimizer.param_groups:
        group_params = list(group.get("params", []))
        group_ids = {id(p) for p in group_params}
        if not group_ids:
            continue
        # Skip mixed groups: target params must be the *entire* group
        # for the LR multiplier to apply. Partial overlaps are skipped
        # to protect the base network's schedule.
        if not target_param_ids or group_ids <= target_param_ids:
            group["lr"] = float(group.get("lr", 0.0)) * float(mult)