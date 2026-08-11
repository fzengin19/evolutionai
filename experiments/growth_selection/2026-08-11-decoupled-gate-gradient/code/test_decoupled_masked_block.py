"""Correctness proof for ``DecoupledGradientMaskedBlock`` (2026-08-11).

Verifies, with real tensors and real autograd (not just the algebra in
the module docstring):

1. Forward value matches the parent ``MaskedBlock.blend()`` exactly
   (within float32 tolerance).
2. Gradient into the ``new`` branch's own parameters is scaled by
   ``grad_scale`` (not by the live gate value ``m``) -- the actual
   defect this class exists to fix.
3. The gate's own gradient (``d(loss)/d(mask)``) is numerically
   UNCHANGED versus the parent class -- proves the decoupling touches
   only the Lego's own learning path, not the admission signal.
4. ``grad_scale=1.0`` case: gradient into ``new``'s parameters is
   IDENTICAL whether the gate is near 0 or near 1 (the whole point).

CPU-only (no CUDA needed): both classes are plain ``nn.Module``
wrappers around a ``nn.Linear``, no scale-builder / corpus / GPU
dependency.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evolutionai.model.wrappers.masked_block import MaskedBlock  # noqa: E402

from decoupled_masked_block import DecoupledGradientMaskedBlock  # noqa: E402


def _make_pair(gate_init: float, grad_scale: float = 1.0):
    """Two blocks sharing IDENTICAL base/new weights and gate value."""
    # ``base`` is a single shared module instance (not re-seeded/
    # duplicated) -- both wrappers below reference the SAME object, so
    # its own init draw is irrelevant to reproducibility. ``new_a``/
    # ``new_b`` must start with IDENTICAL weights: reseed identically
    # immediately before each construction (not once before both, which
    # would give them DIFFERENT draws from the shared RNG stream).
    torch.manual_seed(0)
    base = nn.Linear(4, 4, bias=False)
    torch.manual_seed(1)
    new_a = nn.Linear(4, 4, bias=False)
    torch.manual_seed(1)
    new_b = nn.Linear(4, 4, bias=False)
    for p_a, p_b in zip(new_a.parameters(), new_b.parameters(), strict=True):
        assert torch.equal(p_a, p_b), "new branches must start identical"

    coupled = MaskedBlock(base=base, new=new_a, learnable_gate=True)
    decoupled = DecoupledGradientMaskedBlock(
        base=base, new=new_b, learnable_gate=True, grad_scale=grad_scale,
    )
    with torch.no_grad():
        coupled.mask.fill_(gate_init)
        decoupled.mask.fill_(gate_init)
    return coupled, decoupled


def test_forward_value_matches_parent_at_various_gate_values() -> None:
    x = torch.randn(3, 4)
    for gate_init in (0.0001, 0.1, 0.357, 0.5, 0.9, 1.0):
        coupled, decoupled = _make_pair(gate_init)
        out_c = coupled.blend(coupled.base(x), coupled.new(x))
        out_d = decoupled.blend(decoupled.base(x), decoupled.new(x))
        assert torch.allclose(out_c, out_d, atol=1e-6), (
            f"FORWARD MISMATCH at gate={gate_init}: coupled={out_c!r} "
            f"decoupled={out_d!r}. The decoupled blend must reproduce "
            f"the parent's forward value -- this is not the property "
            f"under test, it must simply hold."
        )


def test_new_branch_gradient_is_scaled_by_grad_scale_not_by_gate() -> None:
    """The actual defect under test: gradient into new's OWN params."""
    x = torch.randn(3, 4)
    for gate_init in (0.0001, 0.05, 0.357):
        coupled, decoupled = _make_pair(gate_init, grad_scale=1.0)
        out_c = coupled.blend(coupled.base(x), coupled.new(x))
        out_d = decoupled.blend(decoupled.base(x), decoupled.new(x))
        out_c.sum().backward()
        out_d.sum().backward()
        w_c = next(coupled.new.parameters())
        w_d = next(decoupled.new.parameters())
        # Coupled: gradient into new's weight is scaled by the (tiny)
        # gate value -- near-zero at low gate_init.
        assert w_c.grad.abs().sum().item() < w_d.grad.abs().sum().item(), (
            f"at gate={gate_init}: coupled new-branch gradient sum "
            f"{w_c.grad.abs().sum().item()!r} should be SMALLER than "
            f"decoupled's {w_d.grad.abs().sum().item()!r} (grad_scale=1.0 "
            f"gives the Lego full gradient regardless of how small the "
            f"gate is; the coupled path throttles it by the gate value)."
        )
        # Ratio check: coupled's gradient norm should be close to
        # gate_init * decoupled's gradient norm (both branches see the
        # same upstream d(loss)/d(new_out) since new_a/new_b started
        # identical and base/new forward passes are otherwise the same
        # shape).
        ratio = w_c.grad.norm().item() / w_d.grad.norm().item()
        assert abs(ratio - gate_init) < 1e-3, (
            f"at gate={gate_init}: expected coupled/decoupled gradient "
            f"norm ratio ~= gate_init ({gate_init}), got {ratio!r}. The "
            f"coupled path's gradient into new's params should scale "
            f"linearly with the gate value; the decoupled path's should "
            f"not."
        )


def test_gate_own_gradient_is_unchanged() -> None:
    """d(loss)/d(mask) must be the SAME value in both classes."""
    x = torch.randn(3, 4)
    for gate_init in (0.0001, 0.1, 0.357, 0.5):
        coupled, decoupled = _make_pair(gate_init, grad_scale=1.0)
        out_c = coupled.blend(coupled.base(x), coupled.new(x))
        out_d = decoupled.blend(decoupled.base(x), decoupled.new(x))
        out_c.sum().backward()
        out_d.sum().backward()
        assert coupled.mask.grad is not None
        assert decoupled.mask.grad is not None
        assert torch.allclose(
            coupled.mask.grad, decoupled.mask.grad, atol=1e-5,
        ), (
            f"at gate={gate_init}: gate's own gradient DIFFERS between "
            f"coupled ({coupled.mask.grad!r}) and decoupled "
            f"({decoupled.mask.grad!r}) -- the decoupling must leave "
            f"the gate's own admission signal untouched, per the "
            f"module docstring's algebraic proof. A mismatch here "
            f"means the decoupling trick is wrong, not just that the "
            f"Lego's gradient changed."
        )


def test_grad_scale_one_gives_gate_independent_new_branch_gradient() -> None:
    """The headline property: with grad_scale=1.0, the Lego's own
    gradient magnitude does NOT depend on how open the gate is."""
    x = torch.randn(3, 4)
    grads = []
    for gate_init in (0.0001, 0.1, 0.5, 0.9):
        torch.manual_seed(1)
        base = nn.Linear(4, 4, bias=False)
        torch.manual_seed(1)
        new = nn.Linear(4, 4, bias=False)
        block = DecoupledGradientMaskedBlock(
            base=base, new=new, learnable_gate=True, grad_scale=1.0,
        )
        with torch.no_grad():
            block.mask.fill_(gate_init)
        out = block.blend(block.base(x), block.new(x))
        out.sum().backward()
        grads.append(next(block.new.parameters()).grad.clone())
    for g in grads[1:]:
        assert torch.allclose(grads[0], g, atol=1e-5), (
            f"grad_scale=1.0 should make the new branch's own gradient "
            f"INDEPENDENT of the gate value; got varying gradients "
            f"across gate_init in (0.0001, 0.1, 0.5, 0.9): {grads!r}."
        )


if __name__ == "__main__":
    test_forward_value_matches_parent_at_various_gate_values()
    test_new_branch_gradient_is_scaled_by_grad_scale_not_by_gate()
    test_gate_own_gradient_is_unchanged()
    test_grad_scale_one_gives_gate_independent_new_branch_gradient()
    print("ALL DECOUPLED-BLOCK CORRECTNESS CHECKS PASSED")
