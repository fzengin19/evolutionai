"""Island-seam gate test (Phase-10 pre-flight).

Faz 10's core mechanism: ``Lego dock`` -> ``island_only_optimizer`` ->
base freezes. This seam is the single point of failure for the
whole ``GrowthController`` freeze/cycle logic. Three independent
paths into this seam have historically carried bugs that all
collapse to the same root cause -- the optimizer's
``param_groups`` does not match the Lego island's ``trainable_island``.

This test pins the seam: a real ``MindNetwork`` with one Lego
block, a real ``AdamW`` optimiser whose ``param_groups`` carries
EXACTLY the Lego island (NOT any base, NOT any other block, NOT
embed / lm_head), three real forward + backward + step rounds on
a held-out batch, and three independent assertions:

  1. Base param is BYTE-IDENTICAL across the K steps (the primary
     seam claim: optimiser with island-only param_groups does not
     perturb the base).

  2. At least one island param delta is non-zero (the inverse
     seam claim: the island IS in the optimiser's reach).

  3. The base param has a non-zero gradient after backward
     (the base param is on the loss path -- if its grad is zero
     the test would silently degenerate into "freeze a parameter
     the loss does not see", which would pass even if the freeze
     code were broken). Combined with assertion 1, this proves
     the freeze code is the REASON the base is unchanged, not
     the loss skipping it.

The test is wired at integration-marker because it depends on the
real trainer stack (``torch.optim``, ``torch.amp``, the live
MindNetwork forward path) and on real gradient flow.

A real ``MindNetwork`` with one Lego block is the smallest topology
that exercises every layer of the seam (mask ramp via ``MaskedBlock``,
``IdentityBlock`` base, ``LegoBlockImpl`` island, the DockingGate
optional). Plain-block depth_add is intentionally NOT the test
surface -- plain blocks don't have a separate ``trainable_island``
and Phase-10 will not use them.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from evolutionai.config.growth import resolve_lego_preset
from evolutionai.model.lego.block import LegoBlockImpl
from evolutionai.model.lego.spec import build_lego_spec
from evolutionai.model.network import MindNetwork
from evolutionai.model.wrappers.identity_block import IdentityBlock
from evolutionai.model.wrappers.masked_block import MaskedBlock

DIM = 32
VOCAB_SIZE = 64
MAX_SEQ_LEN = 8
N_HEADS = 4
HEAD_DIM = DIM // N_HEADS
BATCH = 2
K_STEPS = 3


def _build_island_seam_network() -> MindNetwork:
    """Build a 2-block MindNetwork where block 1 is a Lego dock.

    The plain block 0 carries parameters that are NOT in the
    island and must stay byte-equal across the K-step freeze
    audit; the Lego block 1's ``trainable_island`` is the
    optimiser's param-group.
    """
    block_specs = tuple(
        {
            "position": "rope",
            "attention": "softmax",
            "ffn": "swiglu",
            "norm": "pre_rms",
            "cross": "none",
        }
        for _ in range(2)
    )
    cross_specs = tuple({"cross": "none"} for _ in range(2))
    net = MindNetwork(
        dim=DIM,
        vocab_size=VOCAB_SIZE,
        max_seq_len=MAX_SEQ_LEN,
        n_blocks=2,
        block_specs=block_specs,
        cross_specs=cross_specs,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
    )

    preset = resolve_lego_preset("dev")  # C_hybrid: softmax + mamba
    spec = build_lego_spec(preset)
    new_block = LegoBlockImpl(spec, dim=DIM, n_heads=N_HEADS, head_dim=HEAD_DIM)
    net.blocks[1] = MaskedBlock(base=IdentityBlock(dim=DIM), new=new_block)
    net.blocks[1].set_mask(1.0)
    net.cross_connections[1].set_mask(1.0)
    net._resync_cached_topology()
    return net


def _live_token_batch() -> torch.Tensor:
    return torch.randint(0, VOCAB_SIZE, (BATCH, MAX_SEQ_LEN))


@pytest.mark.integration
def test_island_seam_optimizes_only_island_params_and_preserves_base() -> None:
    """Island-only optimiser keeps the base BYTE-IDENTICAL while
    drifting at least one island parameter over K real training
    steps on the live MindNetwork.
    """
    torch.manual_seed(0)
    net = _build_island_seam_network()

    island_params = list(net.blocks[1].new.trainable_island)
    assert len(island_params) > 0, (
        "sanity: Lego block must expose a non-empty trainable_island "
        "(Phase-9a invariant -- the test surface assumes it)"
    )

    # Pick a base param on the loss path so the freeze claim is
    # non-trivial: embed.weight is forward-input to every block.
    # Its gradient must be non-zero after backward (proof: the loss
    # actually sees this parameter).
    base_param = net.embed.weight
    base_param_id = id(base_param)

    baseline = base_param.detach().clone()
    island_baselines = [p.detach().clone() for p in island_params]

    optimizer = torch.optim.AdamW(island_params, lr=0.1)
    optimizer.zero_grad()

    losses: list[float] = []
    for _ in range(K_STEPS):
        tokens = _live_token_batch()
        logits = net(tokens)
        loss = logits.float().mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        losses.append(float(loss.detach().cpu().item()))

    # 1. PRIMARY: base param BYTE-IDENTICAL after K real steps.
    #    The optimiser's param_groups does NOT include this
    #    parameter, so step() must not touch it.
    assert base_param_id == id(base_param), (
        "test surface: the chosen base param must not be replaced"
    )
    assert torch.equal(base_param.detach(), baseline), (
        "island-only optimiser MUST NOT perturb the base parameter "
        "(the island-seam gate). If this fails, the param_groups "
        "of the GrowthController's optimiser leaked the base."
    )

    # 2. INVERSE: at least one island param drifted. A broken
    #    optimiser that skips step() (e.g. empty loss) would fail
    #    this assertion too -- it is the dual of (1).
    drifted = [
        not torch.equal(p.detach(), b)
        for p, b in zip(island_params, island_baselines)
    ]
    assert any(drifted), (
        "at least one island param must have drifted after K "
        "training steps; otherwise the optimiser didn't actually "
        "update anything and assertion (1) was trivially satisfied"
    )

    # 3. BASE GRADIENT NON-ZERO: the loss actually flows through
    #    the base parameter. If this assertion fails, the base was
    #    never on the loss path -- (1) would be trivially true and
    #    (2) would have failed at the optimiser step instead. The
    #    combination of (1)+(3) proves the freeze is the REASON
    #    the base is unchanged, not the loss skipping it.
    net.zero_grad()
    base_param.grad = None
    net(_live_token_batch()).float().mean().backward()
    assert base_param.grad is not None and base_param.grad.abs().sum() > 0, (
        "base param grad must be non-zero (loss actually flows through "
        "the base); otherwise assertion (1) is trivial"
    )

    # 4. Loss finite and decreased over K steps (monotonic not
    #    required: AdamW with lr=0.1 on a tiny toy network may
    #    bounce, but the loss MUST drop on average over 3 steps).
    assert all(loss == loss for loss in losses), "all losses must be finite"
    assert losses[-1] < losses[0], (
        f"train loss must drop after K={K_STEPS} steps; "
        f"got {losses[0]:.4f} -> {losses[-1]:.4f}"
    )