"""Warm-init for atom-swap mutations.

Without this, a swapped block starts with fully random weights and competes
against the base's thousands of pretrained steps over a short probe — the
mutation almost always loses on absolute loss regardless of merit.

Warm-init copies every shape-compatible learnable parameter from the base
block into the new one *by path name*. This works generically because all
norm strategies in the project use the same submodule layout
(`strategy.attn`, `strategy.ffn`, plus norm sub-layers): an attention
swap reuses `strategy.ffn` and the norm layers; an ffn swap reuses
`strategy.attn` and the norm layers; etc.

What we deliberately do NOT copy:
  - Buffers (rope's cos_cache, kerple's dist matrix) — these are recomputed
    from scratch in the new module's __init__ and are not learnable.
  - Parameters present only in `new` (gate_proj when going vanilla→swiglu,
    differential's lambda_param, etc.) — left at their random init.
  - Parameters whose shape doesn't match — left at their random init.

DeepNorm special-case: DeepNormStrategy.__init__ multiplies attn/ffn Linear
weights by `self.beta` as part of its init contract. A generic name-copy
from a non-deep base would overwrite that scaling. We re-apply beta after
the copy so the deep strategy's init invariant is preserved.

This function only touches `new` — `base` and the MSG mask=0 byte-exact
contract are unaffected.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn

from mind.model.norm.deep import DeepNormStrategy


@dataclass
class WarmInitReport:
    """Diagnostic record returned by `warm_init` for unit tests / debugging."""
    copied: list[str] = field(default_factory=list)
    skipped_shape: list[str] = field(default_factory=list)
    new_only: list[str] = field(default_factory=list)
    post_hook: str | None = None        # e.g. "deepnorm_beta_rescale"


def warm_init(base: nn.Module, new: nn.Module) -> WarmInitReport:
    """Copy shape-matched named_parameters from `base` into `new`.

    Returns a WarmInitReport so callers (and tests) can verify exactly which
    paths got copied vs. skipped.
    """
    report = WarmInitReport()

    base_params = dict(base.named_parameters())
    with torch.no_grad():
        for name, p_new in new.named_parameters():
            p_base = base_params.get(name)
            if p_base is None:
                report.new_only.append(name)
                continue
            if p_base.shape != p_new.shape:
                report.skipped_shape.append(
                    f"{name} base={tuple(p_base.shape)} new={tuple(p_new.shape)}"
                )
                continue
            p_new.data.copy_(p_base.data.to(p_new.dtype))
            report.copied.append(name)

        # DeepNorm contract: attn/ffn Linear weights must be scaled by beta.
        # Re-apply that scaling after the generic copy, otherwise the new
        # strategy's init invariant is broken and training diverges.
        strategy = getattr(new, "strategy", None)
        if isinstance(strategy, DeepNormStrategy):
            beta = float(strategy.beta)
            for m in list(strategy.attn.modules()) + list(strategy.ffn.modules()):
                if isinstance(m, nn.Linear):
                    m.weight.mul_(beta)
            report.post_hook = "deepnorm_beta_rescale"

    return report
