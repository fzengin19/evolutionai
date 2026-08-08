"""Symmetry-breaking init (plan section 3.4, SPARKLING-style escape).

A new block initialised with ``FunctionPreservingInit`` alone is at a
**dead fixed-point**: every ``nn.Linear`` weight is exactly zero, so
``new(x) = x`` for any input. The block's residual contribution is
``x + 0 + 0 = x`` (zero contribution), which is exactly what the
function-preserving contract demands at apply-time (plan section
5.0 invariant #2). But the moment the integration strategy starts
ramping the mask, the gradient with respect to the new block's
parameters is identically zero: ``d new(x) / d Linear = 0`` for every
``nn.Linear`` whose weights are all-zero. The optimizer's ``step()``
sees no gradient, applies no update, and the new block is **stuck
at its init values forever** -- the plan section A.7 B2 placebo bug.

``SymmetryBreakInit`` escapes this fixed-point by:

1. Running ``FunctionPreservingInit`` (zeros every Linear weight +
   bias) so the new block's residual contribution is exactly zero
   at apply-time and the function-preserving invariant still holds.
2. Adding a tiny Gaussian perturbation (std = 1e-3) to the
   *input-side* projections only. Input-side projections are the
   ``nn.Linear`` sub-modules whose ``out_features`` is NOT the
   block's residual dim: ``attention.qkv`` (dim -> 3*inner_dim),
   ``ffn.w1`` (dim -> hidden), ``ffn.w2`` (dim -> hidden). The
   output projections -- ``attention.out`` (inner_dim -> dim) and
   ``ffn.w3`` (hidden -> dim), structurally identified by
   ``out_features == block.dim`` -- are LEFT AT EXACTLY ZERO so
   the new block's residual contribution stays at zero and the
   function-preserving contract holds byte-exact at apply-time.

The input-side noise is small enough (std=1e-3) that the forward
output is dominated by the zero output projections, but large
enough to break the gradient-symmetry: ``d loss / d Linear.weight``
is now non-zero for every new param, so the optimizer's first
``step()`` updates every one of them.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from evolutionai.core.interfaces.mutation import InitStrategy
from evolutionai.mutation.init.function_preserving import FunctionPreservingInit

__all__ = ["SymmetryBreakInit"]


_PERTURB_STD = 1e-3


class SymmetryBreakInit(InitStrategy):
    """Function-preserving init + tiny noise on input-side projections (plan §3.4).

    Composes two steps:

    1. ``FunctionPreservingInit`` -- zeros every ``nn.Linear`` weight
       + bias in the new module so the block's residual contribution
       is exactly zero at apply-time (plan §5.0 invariant #2).
    2. Symmetry break -- adds a small Gaussian perturbation
       (std = 1e-3) to the input-side projections only. Output
       projections (``out_features == block.dim``) stay at zero so
       the function-preserving contract is preserved byte-exact.

    The std is bounded to 1e-3 to keep the perturbation small enough
    that the first forward pass through the new block remains
    numerically close to identity (the block's residual contribution
    is still dominated by the zero output projections), but large
    enough to break the linear-layer gradient symmetry that would
    otherwise leave the new block's parameters stuck at their init
    values (the B2 placebo bug).
    """

    def __init__(self, *, perturb_std: float = _PERTURB_STD) -> None:
        if perturb_std < 0.0:
            raise ValueError(
                f"SymmetryBreakInit perturb_std must be >= 0; got {perturb_std}"
            )
        self._perturb_std = float(perturb_std)

    def init(self, new_module: nn.Module, *, context: object) -> None:
        """Apply FPI then add small noise to input-side projections."""
        FunctionPreservingInit().init(new_module, context=context)
        if self._perturb_std == 0.0:
            return
        block_dim = _resolve_block_dim(new_module)
        if block_dim is None:
            raise TypeError(
                f"SymmetryBreakInit cannot resolve the block dim from "
                f"{type(new_module).__name__}; expected a MaskedBlock or "
                "Block that exposes a .dim attribute"
            )
        target = _resolve_new_branch(new_module)
        with torch.no_grad():
            for module in target.modules():
                if not isinstance(module, nn.Linear):
                    continue
                if module.out_features == block_dim:
                    # Output projection -- leave at exactly zero so
                    # the new block's residual contribution stays
                    # zero and the function-preserving contract
                    # holds byte-exact.
                    continue
                module.weight.add_(
                    torch.randn_like(module.weight) * self._perturb_std
                )
                if module.bias is not None:
                    module.bias.add_(
                        torch.randn_like(module.bias) * self._perturb_std
                    )


def _resolve_block_dim(new_module: nn.Module) -> int | None:
    """Read the residual dim from a MaskedBlock or Block.

    ``MaskedBlock`` carries the block dim on its ``.new`` branch (a
    ``Block``). A bare ``Block`` carries it on ``.dim``. Returns
    ``None`` if neither source exposes a usable dim -- callers should
    raise a ``TypeError`` in that case (the init cannot proceed
    without the dim to identify output projections).
    """
    candidate: object = new_module
    if hasattr(candidate, "new") and isinstance(getattr(candidate, "new"), nn.Module):
        candidate = getattr(candidate, "new")
    dim_attr = getattr(candidate, "dim", None)
    if isinstance(dim_attr, int):
        return int(dim_attr)
    return None


def _resolve_new_branch(new_module: nn.Module) -> nn.Module:
    """Return the new-branch subtree of a MaskedBlock (or the module itself).

    SBI only perturbs the new branch -- the base branch is either
    an ``IdentityBlock`` (no Linears) or a pre-existing Block that
    the FPI already zeroed. Walking the entire wrapper would also
    perturb the base, which is unnecessary and, in the test fixture
    case where ``base=core`` and ``new=core`` are the SAME Block,
    would double the perturbation.
    """
    new_attr = getattr(new_module, "new", None)
    if isinstance(new_attr, nn.Module):
        return new_attr
    return new_module
