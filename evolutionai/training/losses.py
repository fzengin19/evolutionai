"""Loss functions used by TrainLoop and Probe (plan section 3.6)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch.nn.functional as F
from torch import Tensor

from evolutionai.core.types import LossOutput
from evolutionai.core.types import LossOutput as _LossOutput


def _liger_fused_linear_cross_entropy():
    """Lazy import of LigerFusedLinearCrossEntropyLoss (optional dep)."""
    from liger_kernel.transformers.fused_linear_cross_entropy import (
        LigerFusedLinearCrossEntropyLoss,
    )

    return LigerFusedLinearCrossEntropyLoss


class LossFn(ABC):
    """Swappable per-token loss contract (plan section 3.6).

    Concrete impls: ``CrossEntropyLoss`` (default), label-smooth, focal.
    The forward contract returns a :class:`LossOutput` whose
    ``scalar_tensor`` feeds ``backward()`` and whose ``scalar`` /
    ``per_token`` feed telemetry and the running aggregator.
    """

    @abstractmethod
    def forward(self, logits: Tensor, targets: Tensor) -> LossOutput:
        raise NotImplementedError("LossFn.forward is a contract stub")


class CrossEntropyLoss(LossFn):
    """Cross-entropy over ``(B, V)`` logits and ``(B,)`` targets.

    ``reduction`` mirrors :func:`torch.nn.functional.cross_entropy`
    (``mean`` / ``sum`` / ``none``); ``ignore_index`` mirrors the same
    argument and is used by packed-sequence losses to mask padding
    tokens. ``per_token`` always reports the mean over non-ignored
    targets so downstream telemetry stays on a comparable scale.
    """

    _VALID_REDUCTIONS = ("mean", "sum", "none")

    def __init__(
        self,
        *,
        reduction: str = "mean",
        ignore_index: int = -100,
    ) -> None:
        if reduction not in self._VALID_REDUCTIONS:
            raise ValueError(
                f"CrossEntropyLoss: reduction must be one of {self._VALID_REDUCTIONS}, got {reduction!r}"
            )
        self.reduction = reduction
        self.ignore_index = ignore_index

    def forward(
        self,
        logits_or_hidden: Tensor,
        targets: Tensor,
        *,
        lm_head_weight: Tensor | None = None,
    ) -> LossOutput:
        """Cross-entropy loss.

        Default path (no ``lm_head_weight``): ``logits_or_hidden`` is the
        pre-computed ``(B*T, V)`` logits, computed via
        ``F.cross_entropy(reduction="none", ignore_index=...)``. The
        non-ignored mask drives both ``scalar`` and ``per_token``.

        Fast path (``lm_head_weight`` given): ``logits_or_hidden`` is the
        hidden state ``(B*T, D)`` BEFORE the ``lm_head`` matmul; the loss
        uses :class:`LigerFusedLinearCrossEntropyLoss`, which keeps the
        full ``(B*T, V)`` logits on-chip only as long as needed for the
        softmax + CE step (massive VRAM win on ``V=26112``). The
        resulting scalar is the per-token mean over non-ignored targets
        (matches the default path byte-for-byte within fp tolerance).
        """
        if lm_head_weight is None:
            # M1: upcast logits to fp32 so the log-softmax / log-sum-exp over
            # V classes accumulates in fp32. Under bf16 autocast the forward
            # produces bf16 logits; a bf16 CE reduction over V=26112 loses
            # precision. ``.float()`` is a no-op when the logits are already
            # fp32 (CPU / fp32 runs), so this only costs on the bf16 path --
            # and the production VRAM-lean path uses the fused Liger branch
            # below, which reduces in fp32 internally.
            per_token_raw = F.cross_entropy(
                logits_or_hidden.float(),
                targets,
                reduction="none",
                ignore_index=self.ignore_index,
            )
            return self._build_output(per_token_raw, targets)

        flce_cls = _liger_fused_linear_cross_entropy()
        flce = flce_cls(
            ignore_index=self.ignore_index,
            reduction="mean",
        )
        hidden = logits_or_hidden.view(-1, logits_or_hidden.shape[-1])
        target_flat = targets.view(-1)
        scalar_tensor = flce(
            lm_head_weight,
            hidden,
            target_flat,
        )
        # Hot-path sync budget: no eager ``.item()`` here — that stalls
        # the CPU between forward and backward on EVERY micro-step. The
        # float shadows materialize lazily at the reader's cadence; the
        # token count stays a device tensor for the train loop.
        return _LossOutput(
            scalar_tensor=scalar_tensor,
            extras={},
            token_count_tensor=(target_flat != self.ignore_index).sum(),
        )

    def __call__(
        self,
        logits_or_hidden: Tensor,
        targets: Tensor,
        *,
        lm_head_weight: Tensor | None = None,
    ) -> LossOutput:
        return self.forward(
            logits_or_hidden, targets, lm_head_weight=lm_head_weight
        )

    def _build_output(self, per_token_raw: Tensor, targets: Tensor) -> LossOutput:
        mask = targets != self.ignore_index
        token_count = int(mask.sum())
        safe_denominator = mask.sum().clamp_min(1)
        if mask.any():
            per_token_mean = per_token_raw[mask].sum() / safe_denominator
        else:
            per_token_mean = per_token_raw.sum() * 0.0

        per_token_value = float(per_token_mean.detach().item())

        if self.reduction == "sum":
            if mask.any():
                scalar_tensor = per_token_raw[mask].sum()
            else:
                scalar_tensor = per_token_raw.sum() * 0.0
            scalar_value = float(scalar_tensor.detach().item())
        else:
            scalar_tensor = per_token_mean
            scalar_value = per_token_value

        return _LossOutput(
            scalar_tensor=scalar_tensor,
            scalar=scalar_value,
            per_token=per_token_value,
            extras={},
            token_count=token_count,
        )


class LossAggregator:
    """Running-mean accumulator for per-step scalar losses.

    State lives in two scalars (``count`` and ``total``) so the
    aggregator survives serialization and avoids drift from float
    summation order across very long segments.
    """

    def __init__(self) -> None:
        self._count: int = 0
        self._total: float = 0.0

    def add(self, value: float) -> None:
        self._count += 1
        self._total += float(value)

    def mean(self) -> float:
        if self._count == 0:
            return 0.0
        return self._total / self._count

    def reset(self) -> None:
        self._count = 0
        self._total = 0.0


__all__ = ["LossFn", "CrossEntropyLoss", "LossAggregator"]
