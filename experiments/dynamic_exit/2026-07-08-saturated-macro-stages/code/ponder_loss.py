"""Ponder-regularized cross-entropy for the dynamic_exit arm.

Injected into the production ``TrainLoop`` through the ``loss_fn`` seam of
``build_train_loop`` (the ``LossFn`` policy is an ABC -- SUBCLASS/INJECT, no
engine change). The staged network's forward exposes the expected extra
pass count of the last batch via ``consume_ponder_cost()``; this loss adds
``ponder_lambda`` times that expectation to the CE objective so the model
cannot buy quality by blindly using every pass.

The returned ``LossOutput`` stays in DEFERRED mode (``scalar=None``): no
eager ``.item()`` on the training hot path. The ponder term also flows into
``extras`` as a tensor for telemetry consumers that want it.

Evaluation must use a PLAIN ``CrossEntropyLoss`` -- validation loss is CE
only; the ponder term is a training-objective component, not a quality
metric.
"""
from __future__ import annotations

from torch import Tensor

from evolutionai.core.types import LossOutput
from evolutionai.training.losses import CrossEntropyLoss

PONDER_LAMBDA_DEFAULT = 0.02


class PonderCrossEntropyLoss(CrossEntropyLoss):
    """CE + lambda * E[extra stage passes] read from the staged network."""

    def __init__(self, staged_net, *, ponder_lambda: float = PONDER_LAMBDA_DEFAULT,
                 **kwargs) -> None:
        super().__init__(**kwargs)
        self._staged = staged_net
        self.ponder_lambda = float(ponder_lambda)

    def forward(
        self,
        logits_or_hidden: Tensor,
        targets: Tensor,
        *,
        lm_head_weight: Tensor | None = None,
    ) -> LossOutput:
        out = super().forward(
            logits_or_hidden, targets, lm_head_weight=lm_head_weight
        )
        ponder = self._staged.consume_ponder_cost()
        if ponder is None or self.ponder_lambda == 0.0:
            return out
        scalar_tensor = out.scalar_tensor + self.ponder_lambda * ponder
        extras = {**(out.extras or {}), "ponder_expected_extra_passes": ponder}
        if out.token_count_tensor is not None:
            # Fused/deferred CE path: keep the token count as a device tensor
            # (no hot-path sync).
            return LossOutput(
                scalar_tensor=scalar_tensor,
                extras=extras,
                token_count_tensor=out.token_count_tensor,
            )
        # Plain-CE path already materialized its float shadows eagerly.
        return LossOutput(
            scalar_tensor=scalar_tensor,
            extras=extras,
            token_count=out.token_count,
        )
