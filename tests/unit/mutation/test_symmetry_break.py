"""SymmetryBreakInit unit tests (plan section 3.4, A.7 B2 fix).

The init must (a) run FunctionPreservingInit first (zeros every
Linear so the function-preserving contract holds at apply-time),
(b) add a small Gaussian perturbation to the input-side projections
only, (c) leave the output projections (structurally identified by
``out_features == block.dim``) at exactly zero.

If any of these is wrong, the B2 placebo bug class is back: a
freshly-inserted block would either (i) break the function-preserving
invariant (output projections perturbed -> non-zero residual at
apply-time) or (ii) be stuck at zero gradients (input projections
not perturbed -> optimizer.step() updates nothing).
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from evolutionai.core.types.records import InitContext
from evolutionai.model.block import Block
from evolutionai.model.registry import AxisRegistry
from evolutionai.model.wrappers.masked_block import MaskedBlock
from evolutionai.model.wrappers.identity_block import IdentityBlock
from evolutionai.mutation.init.function_preserving import FunctionPreservingInit
from evolutionai.mutation.init.symmetry_break import SymmetryBreakInit


def _new_masked_block() -> MaskedBlock:
    """Build a MaskedBlock with IdentityBlock base + real Block new branch."""
    reg = AxisRegistry.default()
    core = Block(
        dim=16,
        n_heads=2,
        head_dim=8,
        position="rope",
        attention="softmax",
        ffn="swiglu",
        norm="pre_rms",
        cross="none",
        registry=reg,
    )
    return MaskedBlock(base=IdentityBlock(dim=16), new=core)


@pytest.mark.unit
def test_symmetry_break_init_leaves_output_projections_exactly_zero() -> None:
    """Output projections (out_features == dim) must stay at zero after SBI.

    This is the structural mechanism that preserves the function-
    preserving invariant #2 (plan section 5.0): a non-zero output
    projection would produce a non-zero residual contribution at
    apply-time, breaking byte-exact identity.
    """
    mb = _new_masked_block()
    SymmetryBreakInit().init(mb, context=InitContext(target_idx=0, descriptor_kind="depth_add", extra=None))
    new_branch = mb.new
    assert isinstance(new_branch, Block)
    # attention.out: inner_dim -> dim
    assert torch.all(new_branch.attention.out.weight == 0).item(), (
        "attention.out.weight must be exactly zero after SBI; "
        "the output projection stays at zero to preserve the "
        "function-preserving invariant #2"
    )
    # ffn.w3: hidden_dim -> dim
    assert torch.all(new_branch.ffn.w3.weight == 0).item(), (
        "ffn.w3.weight must be exactly zero after SBI; the FFN "
        "down-projection is an output projection"
    )


@pytest.mark.unit
def test_symmetry_break_init_perturbs_input_projections() -> None:
    """Input projections (out_features != dim) must be non-zero after SBI.

    Pre-fix (FunctionPreservingInit alone) every Linear weight is
    exactly zero, so the gradient w.r.t. the new block is identically
    zero and the optimizer's step() updates nothing. SBI breaks the
    symmetry on the input-side projections so a non-trivial gradient
    flows once the mask ramp starts.
    """
    mb = _new_masked_block()
    SymmetryBreakInit().init(mb, context=InitContext(target_idx=0, descriptor_kind="depth_add", extra=None))
    new_branch = mb.new
    assert isinstance(new_branch, Block)
    # attention.qkv: dim -> 3*inner_dim (out_features != dim)
    assert torch.any(new_branch.attention.qkv.weight != 0).item(), (
        "attention.qkv.weight must be perturbed by SBI; without "
        "this the input projection stays at zero and the new block "
        "receives no gradient (B2 placebo bug class)"
    )
    # ffn.w1, ffn.w2: dim -> hidden_dim (out_features != dim)
    assert torch.any(new_branch.ffn.w1.weight != 0).item(), (
        "ffn.w1.weight must be perturbed by SBI"
    )
    assert torch.any(new_branch.ffn.w2.weight != 0).item(), (
        "ffn.w2.weight must be perturbed by SBI"
    )


@pytest.mark.unit
def test_symmetry_break_init_perturbation_is_small() -> None:
    """SBI's perturbation must be small enough to keep the forward numerically near-identity.

    The function-preserving contract is about byte-exact at apply-time
    (which the mask=0 routing guarantees), but the perturbation's
    std must still be bounded -- otherwise the first forward through
    the new branch (once the mask ramps) would produce a large
    output that destabilises the loss. Std=1e-3 is the plan-specified
    upper bound; the test asserts the empirical std is at most 5e-3
    (room for RNG variance, but well below the byte-exact #2 break
    point of 1e-2+).
    """
    mb = _new_masked_block()
    SymmetryBreakInit().init(mb, context=InitContext(target_idx=0, descriptor_kind="depth_add", extra=None))
    new_branch = mb.new
    assert isinstance(new_branch, Block)
    qkv_weight = new_branch.attention.qkv.weight
    empirical_std = qkv_weight.std().item()
    assert empirical_std <= 5e-3, (
        f"qkv.weight std after SBI is {empirical_std:.6f}; expected "
        f"<= 5e-3 (plan-specified bound 1e-3, with RNG tolerance). A "
        f"larger std risks breaking the function-preserving invariant "
        f"or destabilising the loss on first ramp step"
    )
    assert empirical_std > 0.0, (
        f"qkv.weight std after SBI is {empirical_std:.6f}; the "
        f"perturbation is missing entirely (B2 regression: input "
        f"projections at zero, no gradient flow)"
    )


@pytest.mark.unit
def test_symmetry_break_init_with_zero_std_is_pure_fpi() -> None:
    """``SymmetryBreakInit(perturb_std=0.0)`` reduces to FunctionPreservingInit.

    Useful for tests that want the symmetry break disabled while
    keeping the same init strategy object (so a single test
    parameter is enough to flip the behaviour).
    """
    mb_sbi_zero = _new_masked_block()
    SymmetryBreakInit(perturb_std=0.0).init(mb_sbi_zero, context=InitContext(target_idx=0, descriptor_kind="depth_add", extra=None))

    mb_fpi = _new_masked_block()
    FunctionPreservingInit().init(mb_fpi, context=InitContext(target_idx=0, descriptor_kind="depth_add", extra=None))

    for m_sbi, m_fpi in zip(
        mb_sbi_zero.new.modules(), mb_fpi.new.modules(), strict=False
    ):
        if isinstance(m_sbi, nn.Linear) and isinstance(m_fpi, nn.Linear):
            assert torch.equal(m_sbi.weight, m_fpi.weight), (
                "SBI(perturb_std=0.0) must produce the same weights as FPI"
            )
            if m_sbi.bias is not None and m_fpi.bias is not None:
                assert torch.equal(m_sbi.bias, m_fpi.bias), (
                    "SBI(perturb_std=0.0) must produce the same bias as FPI"
                )


@pytest.mark.unit
def test_symmetry_break_init_rejects_negative_std() -> None:
    """``perturb_std < 0`` is a configuration error."""
    with pytest.raises(ValueError):
        SymmetryBreakInit(perturb_std=-1e-3)


@pytest.mark.unit
def test_symmetry_break_init_preserves_mask_at_zero() -> None:
    """SBI must not move the mask off zero (it is an init, not a ramp)."""
    mb = _new_masked_block()
    assert mb._mask_val == 0.0
    SymmetryBreakInit().init(mb, context=InitContext(target_idx=0, descriptor_kind="depth_add", extra=None))
    assert mb._mask_val == 0.0, (
        "SBI must leave the mask at 0; the mask ramp is the integration "
        "strategy's job, not the init's"
    )


@pytest.mark.unit
def test_symmetry_break_init_preserves_function_preserving_invariant() -> None:
    """``net(x)`` is byte-exact identical pre- and post-init at mask=0.

    The function-preserving invariant #2 (plan section 5.0) requires
    that a newly-inserted block contributes zero residual at
    apply-time. SBI's perturbation on the input-side projections is
    invisible to the residual stream (output projections stay at
    zero), so the wrapped block still computes ``identity(x)`` at
    mask=0 -- even with noise on the input projections internally.
    """
    mb = _new_masked_block()
    SymmetryBreakInit().init(mb, context=InitContext(target_idx=0, descriptor_kind="depth_add", extra=None))
    mb.eval()
    x = torch.randn(2, 8, 16)
    with torch.no_grad():
        out = mb(x)
    assert torch.equal(out, x), (
        "SymmetryBreakInit broke the function-preserving invariant #2: "
        "the wrapped block does not compute identity(x) at mask=0. "
        "The input-side perturbation leaked into the residual stream "
        "-- the output projections were perturbed, or the mask moved "
        "off zero"
    )
