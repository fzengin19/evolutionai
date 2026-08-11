"""Decoupled-gradient ``MaskedBlock`` variant (2026-08-11 experiment).

Hypothesis under test (user-proposed, converged with two root-cause
councils' C4/C16/C10 family): ``MaskedBlock.blend()``'s
``output = (1-m)*base_out + m*new_out`` uses the SAME scalar ``m`` for
two different roles:

  (a) how much the docked block's output influences the loss
      (the legitimate "admission" role -- an unproven Lego SHOULD
      influence the prediction little), and
  (b) how much gradient reaches the docked block's OWN parameters
      (chain rule: ``d(output)/d(new_out) == m``, so
      ``d(L)/d(new_params) == m * d(L)/d(new_out) * d(new_out)/d(new_params)``).

A small ``m`` throttling role (b) is not a necessary consequence of
throttling role (a) -- it is a side effect of using one number for
both. If the docked block's own learning is starved by a small gate,
its marginal contribution to the loss can stay artificially low,
which keeps the gate from opening, which keeps the block starved: a
bootstrapping coupling, not necessarily evidence the block's true
achievable contribution is low. This is a known failure mode in
gated-residual / highway architectures (the same conflation the
original 2015 Highway Networks formulation has).

``DecoupledGradientMaskedBlock`` breaks the coupling with a standard
straight-through-style rescaling: the FORWARD value is unchanged
(byte-identical up to float non-associativity -- see the docstring on
``blend()`` below), but the BACKWARD gradient reaching ``new_out``'s
own upstream parameters is scaled by a fixed ``grad_scale`` (default
``1.0`` -- full, un-throttled gradient) instead of by the live gate
value ``m``. The gate's OWN gradient (``d(L)/dm``) is provably
unchanged in value (see the proof below) -- only the Lego's own
learning-rate-via-gating is affected, not the admission signal itself.

This file is EXPERIMENT-ONLY code (per this project's A/B lane
convention, PLAN_EVOLUTIONAI_REBUILD.md §3.9-A): it subclasses the
production ``MaskedBlock`` and is injected via the
``masked_block_factory`` DI seam added to ``GrowthControllerImpl`` /
``build_growth_controller`` / ``build_graph``
(``SPEC_growth_controller_masked_block_factory_seam.md``, this same
experiment folder). It is NEVER imported by ``evolutionai/``, and it
never monkeypatches any ``evolutionai`` symbol -- the seam is the only
integration point.
"""
from __future__ import annotations

import torch

from evolutionai.model.wrappers.masked_block import MaskedBlock

__all__ = ["DecoupledGradientMaskedBlock"]


class DecoupledGradientMaskedBlock(MaskedBlock):
    """``MaskedBlock`` whose ``new`` branch gets a fixed gradient scale.

    Forward value: identical to the parent class's
    ``(1-m)*base_out + m*new_out`` (see ``blend()``'s docstring for
    the exact algebraic proof -- the two expressions are numerically
    equal; they may differ at the last float32 ULP from a different
    op ordering, which is immaterial to this experiment's purpose).

    Backward: ``d(output)/d(new_out) == grad_scale`` (a fixed
    constant), NOT ``m``. The gate's own gradient,
    ``d(output)/dm == new_out.detach() - base_out`` (same VALUE as
    the parent class's ``new_out - base_out``), is unaffected --
    this change touches ONLY how much gradient reaches the Lego's
    own parameters, not the gate's own admission signal.

    ``grad_scale=1.0`` (the default) is the primary experiment arm:
    the Lego gets full, un-throttled gradient into its own weights
    regardless of how open the gate currently is. Other values let a
    follow-up sweep test intermediate points if the binary 1.0-vs-
    coupled comparison is not conclusive on its own.
    """

    def __init__(self, *args: object, grad_scale: float = 1.0, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self._grad_scale = float(grad_scale)

    def blend(self, base_out: torch.Tensor, new_out: torch.Tensor) -> torch.Tensor:
        """Decoupled blend for the learnable-gate (docked-Lego) case.

        A docked Lego always has ``learnable_gate=True``
        (``growth_controller.py``'s ``_append_lego``), so the parent
        class's ``not self._learnable_gate`` fast paths (mask exactly
        0.0 or 1.0, the non-learnable buffer case) never apply here --
        delegate to the parent unchanged for that case (defensive,
        not expected to be exercised by this experiment's driver).

        Algebra (all in the parameter's own dtype, matching the
        parent's ``m = self.mask.to(base_out.dtype)``):

            new_out_eff = g*new_out + (m - g)*new_out.detach()

        Forward VALUE (detach does not change values, only blocks
        gradient, so ``new_out.detach() == new_out`` numerically):

            new_out_eff == g*new_out + m*new_out - g*new_out
                        == m*new_out

            output = (1-m)*base_out + new_out_eff == (1-m)*base_out + m*new_out

        -- identical to the parent's ``blend()`` return value.

        Backward, w.r.t. new_out's own upstream parameters (the
        detached term contributes exactly zero gradient):

            d(new_out_eff)/d(new_out) == g   (constant, independent of m)

        Backward, w.r.t. ``self.mask`` (only the ``(m - g)`` factor
        depends on ``m``; ``new_out.detach()`` is a plain tensor here,
        contributing its VALUE, not further gradient):

            d(new_out_eff)/dm == new_out.detach()
            d(output)/dm == -base_out + new_out.detach()

        -- same VALUE as the parent's ``d(output)/dm == new_out -
        base_out`` (``new_out`` and ``new_out.detach()`` share the
        same forward values). The gate's own gradient signal is
        provably untouched by this change.
        """
        if not self._learnable_gate:
            return super().blend(base_out, new_out)
        m = self.mask.to(base_out.dtype)
        g = float(self._grad_scale)
        new_out_eff = g * new_out + (m - g) * new_out.detach()
        return (1.0 - m) * base_out + new_out_eff
