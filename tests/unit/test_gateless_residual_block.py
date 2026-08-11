"""Arm-C gateless residual wrapper behavioral tests.

These tests exercise the experiment implementation through real
``IdentityBlock`` and ``LegoBlockImpl`` modules. They deliberately do not
mock either branch: the contract is exact forward preservation plus live
first-step gradients through both the wrapper projection and the Lego's
internal layers.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from evolutionai.config.growth import resolve_lego_preset
from evolutionai.model.lego.block import LegoBlockImpl
from evolutionai.model.lego.spec import build_lego_spec
from evolutionai.model.wrappers.identity_block import IdentityBlock
from evolutionai.model.wrappers.masked_block import MaskedBlock

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ARM_C_CODE = (
    _REPO_ROOT
    / "experiments"
    / "growth_selection"
    / "2026-08-12-gateless-residual-growth"
    / "code"
)
if str(_ARM_C_CODE) not in sys.path:
    sys.path.insert(0, str(_ARM_C_CODE))

from gateless_residual_block import GatelessResidualMaskedBlock  # noqa: E402

_DIM = 32
_N_HEADS = 4
_HEAD_DIM = _DIM // _N_HEADS
_SEQ_LEN = 8


def _real_wrapper(
    *, learnable_gate: bool = True,
) -> tuple[GatelessResidualMaskedBlock, IdentityBlock, LegoBlockImpl]:
    """Build the real branch pair required by the arm-C specification."""
    torch.manual_seed(41)
    spec = build_lego_spec(resolve_lego_preset("dev"))
    new = LegoBlockImpl(
        spec,
        dim=_DIM,
        n_heads=_N_HEADS,
        head_dim=_HEAD_DIM,
    )
    base = IdentityBlock(dim=_DIM)
    wrapped = GatelessResidualMaskedBlock(
        base=base,
        new=new,
        learnable_gate=learnable_gate,
    )
    return wrapped, base, new


@pytest.mark.unit
def test_gateless_residual_is_exact_identity_and_projects_new_branch() -> None:
    """SPEC 1: zero projection is exact, and P consumes ``new_out``."""
    wrapped, base, new = _real_wrapper()
    wrapped.eval()
    x = torch.randn(2, _SEQ_LEN, _DIM)

    with torch.no_grad():
        base_out = base(x)
        dock_output = wrapped(x, (x,))

    assert torch.equal(dock_output, base_out), (
        "zero-initialized residual_proj must preserve the base output exactly"
    )
    assert torch.count_nonzero(wrapped.residual_proj.weight).item() == 0

    # Move only P away from the dock value and compare against the explicit
    # arm-C equation. This companion assertion distinguishes P(new_out) from
    # the wrong P(base_out), which the zero-initialized identity assertion
    # alone cannot distinguish.
    with torch.no_grad():
        wrapped.residual_proj.weight.copy_(0.125 * torch.eye(_DIM))
        new_out = new(x, (x,))
        expected = base_out + wrapped.residual_proj(new_out)
        projected_output = wrapped(x, (x,))

    assert torch.equal(projected_output, expected), (
        "the residual projection must consume the Lego branch, not base_out"
    )


@pytest.mark.unit
def test_zero_mask_fast_path_cannot_bypass_gateless_forward() -> None:
    """SPEC 1b: pin the inherited ``_mask_val == 0.0`` regression.

    If ``GatelessResidualMaskedBlock`` ever stops overriding ``forward()``
    and relies on ``MaskedBlock.forward()``'s inherited ``_mask_val == 0.0``
    fast-path, this test goes from pass to fail -- that IS the bug this test
    exists to catch.
    """
    wrapped, _base, _new = _real_wrapper()
    assert wrapped._mask_val == 0.0

    x = torch.randn(2, _SEQ_LEN, _DIM)
    output = wrapped(x, (x,))
    output.square().mean().backward()

    assert wrapped.residual_proj.weight.grad is not None, (
        "the zero-mask parent fast path bypassed residual_proj"
    )


@pytest.mark.unit
def test_residual_projection_has_nonzero_gradient_at_dock_time() -> None:
    """SPEC 2: the zero-initialized projection is a live parameter."""
    wrapped, _base, _new = _real_wrapper()
    x = torch.randn(2, _SEQ_LEN, _DIM)
    output = wrapped(x, (x,))
    output.square().mean().backward()

    grad = wrapped.residual_proj.weight.grad
    assert grad is not None
    assert torch.count_nonzero(grad).item() > 0, (
        "residual_proj must receive a nonzero gradient on the first backward"
    )


@pytest.mark.unit
def test_lego_parameters_have_exactly_zero_gradient_at_dock_time() -> None:
    """SPEC 3a: at dock time (residual_proj.weight still exactly zero),
    every LegoBlockImpl parameter must receive EXACTLY ZERO gradient --
    this is a REQUIRED, mathematically inherent property of ``y =
    base_out + W @ new_out`` with ``W`` exactly zero (``d(loss)/
    d(new_out) = d(loss)/dy @ W.T = 0``), not a defect to route around.
    A nonzero gradient here means residual_proj is not actually zero,
    or something (e.g. an unauthorized straight-through term) is
    bypassing it -- either way the identity claim in the first test is
    probably also silently broken. See
    SPEC_gateless_residual_growth_block.md §3.1/§4 item 3a.
    """
    wrapped, _base, new = _real_wrapper()
    assert torch.count_nonzero(wrapped.residual_proj.weight).item() == 0

    x = torch.randn(2, _SEQ_LEN, _DIM)
    output = wrapped(x, (x,))
    output.square().mean().backward()

    parameters = list(new.named_parameters())
    assert parameters, "the real LegoBlockImpl must have trainable parameters"
    nonzero = [
        name
        for name, param in parameters
        if param.grad is not None and torch.count_nonzero(param.grad).item() > 0
    ]
    assert not nonzero, (
        f"Lego parameters with a NONZERO gradient at dock time (should be "
        f"impossible given residual_proj.weight is exactly zero): {nonzero}. "
        f"This means either residual_proj is not exactly zero, or gradient "
        f"is reaching new_out through a path other than residual_proj -- "
        f"do NOT add a straight-through term to force this to pass; that "
        f"changes what arm C tests (see SPEC §3.1's corrected docstring)."
    )


@pytest.mark.unit
def test_lego_parameters_receive_gradient_from_step_1_onward() -> None:
    """SPEC 3b: once residual_proj.weight has taken one optimizer step
    away from exact zero, LegoBlockImpl's internal layers DO receive a
    live, nonzero gradient on the next backward pass -- the "gradient
    unlocks after the projection's own first move" property this
    design deliberately relies on (Fixup/ReZero-style zero-init
    residual behavior), proven here with a real optimizer step, not
    just algebra.
    """
    wrapped, _base, new = _real_wrapper()
    x = torch.randn(2, _SEQ_LEN, _DIM)

    # Step 0: dock-time forward/backward, then apply ONE real optimizer
    # step to residual_proj.weight alone (plain SGD is sufficient --
    # this test only needs the projection to move measurably off zero,
    # not to reproduce SF-NorMuon's specific dynamics).
    output = wrapped(x, (x,))
    output.square().mean().backward()
    optim = torch.optim.SGD([wrapped.residual_proj.weight], lr=0.5)
    optim.step()
    assert torch.count_nonzero(wrapped.residual_proj.weight).item() > 0, (
        "residual_proj.weight must have moved off exact zero after one "
        "optimizer step -- if this fails, item 3a's premise (that a "
        "SUBSEQUENT step should unlock gradient) cannot be tested"
    )
    optim.zero_grad()
    for p in new.parameters():
        p.grad = None

    # Step 1: a second forward/backward through the SAME wrapper, now
    # with residual_proj.weight measurably nonzero.
    output2 = wrapped(x, (x,))
    output2.square().mean().backward()

    # ``self.exit`` (LegoBlockImpl's optional ExitGate submodule) is
    # ALWAYS constructed for checkpoint-shape stability across presets
    # (`evolutionai/model/lego/block.py:121`) but structurally
    # disconnected from the forward computation whenever
    # `spec.exit_gate=False` (`block.py:181-182`: `self.exit.run(...)`
    # is only called inside `if self.spec.exit_gate:`). LegoBlockImpl's
    # OWN `trainable_island` property already excludes these params for
    # exactly this reason (`block.py:237-238`: `if self.spec.exit_gate:
    # for p in self.exit.parameters(): ...`) -- this is a pre-existing
    # property of LegoBlockImpl, unrelated to arm C's design, not
    # something to route around with a different init scheme. The
    # `resolve_lego_preset("dev")` preset this test uses has
    # `exit_gate=False`, so `self.exit`'s parameters (e.g. `exit.alpha`)
    # never receive a gradient regardless of how many optimizer steps
    # pass -- exclude them from this assertion, matching the codebase's
    # own established convention.
    parameters = [
        (name, param)
        for name, param in new.named_parameters()
        if not name.startswith("exit.")
    ]
    assert parameters, "the real LegoBlockImpl must have non-exit trainable parameters"
    missing = [name for name, param in parameters if param.grad is None]
    zero = [
        name
        for name, param in parameters
        if param.grad is not None and torch.count_nonzero(param.grad).item() == 0
    ]
    assert not missing, f"Lego parameters without gradients after step 1: {missing}"
    assert not zero, f"Lego parameters with all-zero gradients after step 1: {zero}"


@pytest.mark.unit
def test_factory_call_shape_keeps_masked_block_compatibility_and_inert_mask() -> None:
    """SPEC 4: consume the production factory kwargs but allocate no gate."""
    _unused, base, new = _real_wrapper(learnable_gate=True)
    calls: list[dict[str, object]] = []

    def factory(**kwargs: object) -> GatelessResidualMaskedBlock:
        calls.append(kwargs)
        return GatelessResidualMaskedBlock(**kwargs)

    wrapped = factory(base=base, new=new, learnable_gate=True)

    assert len(calls) == 1
    assert calls[0]["base"] is base
    assert calls[0]["new"] is new
    assert calls[0]["learnable_gate"] is True
    assert isinstance(wrapped, MaskedBlock)
    assert wrapped._learnable_gate is False
    assert isinstance(wrapped.mask, torch.Tensor)
    assert not isinstance(wrapped.mask, nn.Parameter)
    assert dict(wrapped.named_buffers())["mask"] is wrapped.mask
    assert all(param is not wrapped.mask for param in wrapped.parameters())


@pytest.mark.unit
def test_residual_proj_is_in_trainable_island_extension() -> None:
    """The wrapper's ``residual_proj`` is its own trainable island.

    ``trainable_param_ids`` (evolutionai/growth/trainable_window.py)
    consults ``new.trainable_island`` for the Lego's own params but
    cannot see the wrapper's terminal projection through that
    iterator. The wrapper exposes a ``trainable_island`` property so
    the projection lands in the active param-group rather than being
    silently frozen by ``apply_trainable_window`` when the
    production ``trainable_top_level=False`` setting is in effect.

    Mutation to make this test FAIL: drop the ``trainable_island``
    property on ``GatelessResidualMaskedBlock`` -- the projection
    is then silently excluded from the island and dropped from the
    optimizer after the first commit.
    """
    wrapped, _base, _new = _real_wrapper()
    island_params = list(wrapped.trainable_island)

    assert len(island_params) == 1
    assert island_params[0] is wrapped.residual_proj.weight
    assert island_params[0].requires_grad is True


@pytest.mark.unit
def test_residual_proj_survives_production_trainable_window_freeze() -> None:
    """The post-commit freeze does NOT freeze ``residual_proj``.

    End-to-end check of the post-commit cleanup path: build the
    same wrapper shape the production ``_append_lego`` produces,
    run ``apply_trainable_window`` with ``include_top_level=False``
    (the production setting), and verify ``residual_proj.weight``
    still has ``requires_grad=True`` afterward. Without the
    ``trainable_island`` extension the projection would be frozen
    and silent -- the gate-arms (arms A/B) never checked this
    because their projection doesn't exist.

    Mutation to make this test FAIL: drop the ``trainable_island``
    property on ``GatelessResidualMaskedBlock`` (or remove the
    wrapper-island branch in ``trainable_param_ids``). Either
    mutation causes ``residual_proj.weight.requires_grad`` to flip
    to False after the post-commit cleanup.
    """
    from evolutionai.growth.trainable_window import apply_trainable_window

    wrapped, _base, new = _real_wrapper()
    # Build a 2-block MindNetwork so the trainable-window logic has
    # at least one frozen prefix to compute (n=1, frozen_count = 1).
    from evolutionai.model.network import MindNetwork

    block = {
        "position": "rope",
        "attention": "softmax",
        "ffn": "swiglu",
        "norm": "pre_rms",
        "cross": "none",
    }
    net = MindNetwork(
        dim=_DIM,
        vocab_size=16,
        max_seq_len=_SEQ_LEN,
        n_blocks=2,
        block_specs=(dict(block), dict(block)),
        cross_specs=({"cross": "none"}, {"cross": "none"}),
        n_heads=_N_HEADS,
        head_dim=_HEAD_DIM,
    )
    # Append the gateless wrapper as the newest block.
    net.blocks.append(wrapped)
    # Sanity: the projection starts trainable.
    assert wrapped.residual_proj.weight.requires_grad is True
    # Run the production post-commit cleanup.
    apply_trainable_window(net, optim=None, n=1, include_top_level=False)
    # The Lego's trainable island (new.trainable_island) is still
    # trainable, and the wrapper's projection must be too.
    assert wrapped.residual_proj.weight.requires_grad is True, (
        "residual_proj must stay in the active trainable island after "
        "the post-commit freeze; otherwise it is permanently frozen "
        "and the experiment silently never updates the projection."
    )
    # Cross-check: the Lego's own params also stay trainable.
    new_params = list(new.parameters())
    assert any(p.requires_grad for p in new_params), (
        "LegoBlockImpl's own params must remain trainable in the active island"
    )
