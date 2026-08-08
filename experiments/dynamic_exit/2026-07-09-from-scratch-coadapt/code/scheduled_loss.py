"""Cross-entropy with the co-adaptive gate's delayed tiny compute penalty."""

from __future__ import annotations

from evolutionai.core.types import LossOutput
from evolutionai.training.losses import CrossEntropyLoss
from torch import Tensor


class ScheduledPonderCrossEntropy(CrossEntropyLoss):
    """Plain validation CE; training CE plus the module-owned schedule."""

    def __init__(self, module, **kwargs) -> None:
        super().__init__(**kwargs)
        self._module = module

    def forward(
        self,
        logits_or_hidden: Tensor,
        targets: Tensor,
        *,
        lm_head_weight: Tensor | None = None,
    ) -> LossOutput:
        output = super().forward(logits_or_hidden, targets, lm_head_weight=lm_head_weight)
        ponder = self._module.consume_ponder_cost()
        if ponder is None or not self._module.training:
            return output
        scalar_tensor = output.scalar_tensor + self._module.ponder_lambda.to(ponder) * ponder
        extras = {
            **(output.extras or {}),
            "ponder_expected_extra_passes": ponder,
            "ponder_lambda": self._module.ponder_lambda,
        }
        if output.token_count_tensor is not None:
            return LossOutput(
                scalar_tensor=scalar_tensor,
                extras=extras,
                token_count_tensor=output.token_count_tensor,
            )
        return LossOutput(
            scalar_tensor=scalar_tensor,
            extras=extras,
            token_count=output.token_count,
        )
