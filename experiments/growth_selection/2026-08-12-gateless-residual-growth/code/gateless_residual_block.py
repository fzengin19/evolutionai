"""Gateless additive-residual growth block (2026-08-12 experiment, arm C).

Removes MaskedBlock's scalar gate entirely. output = base_out +
residual_proj(new_out), where residual_proj is a wrapper-owned,
zero-initialized nn.Linear(dim, dim, bias=False). At dock time
residual_proj(new_out) == 0 exactly (not gate_init=1e-4's
approximation) -- byte-exact identity, proven in §4's function-
preservation test.

Why the projection lives on the WRAPPER, not inside LegoBlockImpl:
LegoBlockImpl is spec-driven, multi-layer, and reused by every growth
mechanism in this codebase (arms A/B, production Kosu A, other growth
experiments). Zero-initializing LegoBlockImpl's OWN last layer would
mean editing a shared production class for one experiment's semantics,
and would silence gradient to every INTERNAL Lego layer at step 0 (a
naive "zero the whole Lego" mistake this SPEC deliberately avoids --
see the module docstring's worked proof below). A separate, wrapper-
owned zero-init projection AFTER LegoBlockImpl's full (non-zero,
randomly-initialized) output achieves the same dock-time identity
guarantee without touching LegoBlockImpl, and every one of
LegoBlockImpl's OWN internal layers gets a normal, non-vanishing
gradient from step 0 (only residual_proj's own weight starts at
zero; d(loss)/d(residual_proj) is nonzero from the first backward
pass -- it is not a dead parameter, it is a LEARNING parameter that
happens to start at the identity-preserving value).
"""
from __future__ import annotations

from collections.abc import Iterator, Sequence

import torch
import torch.nn as nn
from torch import Tensor

from evolutionai.model.wrappers.masked_block import MaskedBlock, _call_new

__all__ = ["GatelessResidualMaskedBlock"]


class GatelessResidualMaskedBlock(MaskedBlock):
    """MaskedBlock variant with no scalar gate: output = base_out + P(new_out).

    Always constructs the parent with ``learnable_gate=False``
    regardless of what the caller passes -- ``_append_lego``
    (``growth_controller.py:895-899``) always calls
    ``masked_block_factory(..., learnable_gate=True)`` (matching
    every OTHER call site's kwarg shape, per the DI seam's contract of
    forwarding identical kwargs), but arm C's whole point is that this
    block never has a learnable gate. Silently overriding, rather than
    raising on the mismatched kwarg, keeps the factory a drop-in
    substitute at the exact call shape the seam already guarantees --
    do not change `_append_lego`'s call site for this experiment.
    """

    def __init__(self, base: nn.Module, new: nn.Module, **kwargs: object) -> None:
        kwargs.pop("learnable_gate", None)
        kwargs.pop("gate_init", None)
        super().__init__(base, new, learnable_gate=False)
        dim = self._infer_dim(new)
        self.residual_proj = nn.Linear(dim, dim, bias=False)
        with torch.no_grad():
            self.residual_proj.weight.zero_()

    @staticmethod
    def _infer_dim(new: nn.Module) -> int:
        """Resolve the block's hidden dim from the new (Lego) branch.

        LegoBlockImpl exposes ``dim`` as a plain attribute (constructed
        with ``dim=int(self._net.dim)`` at every call site -- confirmed
        ``growth_controller.py:895-899``'s `_append_lego` construction).
        Fail loudly (AttributeError) rather than guess a wrong
        dimension silently if this attribute is ever renamed.
        """
        return int(new.dim)

    @property
    def trainable_island(self) -> Iterator[nn.Parameter]:
        """Wrapper-level trainable-island extension.

        ``trainable_param_ids`` (``evolutionai/growth/trainable_window.py``)
        consults ``new.trainable_island`` for the Lego's OWN parameters.
        The wrapper's own ``residual_proj`` lives on the wrapper, not on
        ``new``, so without this property the projection would be
        excluded from the trainable island and silently frozen by
        ``apply_trainable_window`` when ``trainable_top_level=False`` is
        set (the production setting). Yielding ``residual_proj.weight``
        here opts the wrapper into the additive seam so the projection
        stays a live, learning parameter through every commit.
        """
        yield self.residual_proj.weight

    def forward(self, x: Tensor, base_taps: Sequence[Tensor] = ()) -> Tensor:
        """Run both branches without consulting the parent's mask fast paths.

        ``MaskedBlock.forward`` returns ``base(x)`` immediately when its
        non-learnable mask is zero. Arm C deliberately keeps that mask inert,
        so inheriting the parent method would make both the Lego branch and
        ``residual_proj`` unreachable forever.
        """
        base_out = self.base(x)
        new_out = _call_new(self.new, x, base_taps)
        return self.blend(base_out, new_out)

    def blend(self, base_out: torch.Tensor, new_out: torch.Tensor) -> torch.Tensor:
        # Deliberately NO straight-through term here. A version of this
        # method once added ``(new_out - new_out.detach())`` to give the
        # Lego's own layers a full, unthrottled gradient from step 0 --
        # mathematically valid (identity-preserving in the forward pass)
        # but it silently turns arm C into a hybrid of arm C's "remove
        # the gate" question and arm B's already-separately-tested
        # "decouple the Lego's gradient from the blend mechanism"
        # question, confounding the two. Arm C's whole point is to
        # isolate ONE variable (no scalar gate at all); it is REQUIRED,
        # not a bug, that LegoBlockImpl's internal layers see EXACTLY
        # ZERO gradient at step 0 (residual_proj's zero weight is the
        # only thing standing between new_out and the loss) and only
        # start receiving gradient once residual_proj's own weight has
        # taken at least one optimizer step away from exact zero -- see
        # SPEC_gateless_residual_growth_block.md §3.1 and test items
        # 3a/3b for the proof and the regression tests that pin this.
        return base_out + self.residual_proj(new_out)
