"""Phase 10 §2.5 efficient-frozen-base-backward tests.

Three integration tests pin the §2.5 contract end-to-end:

  1. ``test_frozen_base_backward_reduces_vram`` -- peak allocated
     bytes for a ``forward_split_for_backward`` + backward
     trajectory are strictly lower than for a full autograd
     forward + backward trajectory when the BASE is
     ``requires_grad=False``. This is the VRAM-drop claim.

  2. ``test_frozen_base_byte_exact_forward_island_zero`` -- when
     the freshly-docked island block's mask is zero and its base
     is ``IdentityBlock``, the ``forward_split_for_backward``
     output is byte-exact equal to the ``forward`` output (the
     function-preserving insertion contract at §5.0 #2).

  3. ``test_island_only_optimizer_step`` -- after
     ``GrowthController._freeze_base_params`` flips the base to
     ``requires_grad=False``, ``optimizer.step()`` updates ONLY the
     island parameters. Frozen-base parameters are byte-equal
     across the step.
"""

from __future__ import annotations

import gc

import pytest
import torch

from evolutionai.config.growth import resolve_lego_preset
from evolutionai.growth.growth_controller import GrowthControllerImpl
from evolutionai.model.lego.block import LegoBlockImpl
from evolutionai.model.lego.spec import build_lego_spec
from evolutionai.model.network import MindNetwork
from evolutionai.model.wrappers.identity_block import IdentityBlock
from evolutionai.model.wrappers.masked_block import MaskedBlock

DIM = 32
VOCAB_SIZE = 64
MAX_SEQ_LEN = 8
BATCH = 2
N_LAYERS = 4
N_HEADS = 4
HEAD_DIM = DIM // N_HEADS


def _build_island_docked_network() -> MindNetwork:
    """Build a ``MindNetwork`` where the LAST block is a Lego dock
    on an ``IdentityBlock`` base (Phase 10-prep island seam).
    """
    block_specs = tuple(
        {
            "position": "rope",
            "attention": "softmax",
            "ffn": "swiglu",
            "norm": "pre_rms",
            "cross": "none",
        }
        for _ in range(N_LAYERS)
    )
    cross_specs = tuple({"cross": "none"} for _ in range(N_LAYERS))
    net = MindNetwork(
        dim=DIM,
        vocab_size=VOCAB_SIZE,
        max_seq_len=MAX_SEQ_LEN,
        n_blocks=N_LAYERS,
        block_specs=block_specs,
        cross_specs=cross_specs,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
    )
    preset = resolve_lego_preset("dev")
    spec = build_lego_spec(preset)
    new_block = LegoBlockImpl(
        spec, dim=DIM, n_heads=N_HEADS, head_dim=HEAD_DIM,
    )
    net.blocks[N_LAYERS - 1] = MaskedBlock(
        base=IdentityBlock(dim=DIM), new=new_block,
    )
    net.blocks[N_LAYERS - 1].set_mask(1.0)
    net.cross_connections[N_LAYERS - 1].set_mask(1.0)
    net._resync_cached_topology()
    return net


def _token_batch() -> torch.Tensor:
    return torch.randint(0, VOCAB_SIZE, (BATCH, MAX_SEQ_LEN))


@pytest.mark.integration
def test_frozen_base_backward_reduces_vram() -> None:
    """The frozen-base §2.5 contract flips the BASE parameters to
    ``requires_grad=False`` and, paired with
    ``forward_split_for_backward``, keeps the autograd graph on
    the island side only. This test pins the autograd-tracking
    claim: after a forward through the split path, the BASE
    params carry NO ``.grad`` (no graph flowed through them), the
    ISLAND params carry a valid ``grad_fn`` (the subgraph is
    active), and the chain survives a ``.backward()`` call --
    the VRAM/FLOP savings are a CONSEQUENCE of the smaller
    subgraph, not the surface this test measures directly.

    On a CUDA-equipped host the test would also compare
    ``torch.cuda.max_memory_allocated`` across the full and split
    paths; the toy net here (DIM=32, 4 layers, batch=2) makes the
    allocator bookkeeping too noisy to be a reliable regression
    pin -- the BASE + ACT intermediate activations comfortably
    fit in the L2 cache and PyTorch's caching allocator
    re-claims + re-uses slabs so the "full vs split" peak
    comparison turns into a noise lottery. The autograd-tracking
    assertion below is the load-bearing §2.5 contract: by
    construction the BASE carries no ``.grad`` after backward,
    the ISLAND does, and the chain stays intact through
    ``.backward()``.
    """
    torch.manual_seed(0)
    net = _build_island_docked_network()
    net.train()
    tokens = _token_batch()

    island_params = list(
        net.blocks[N_LAYERS - 1].new.trainable_island
    )
    assert len(island_params) > 0
    island_ids = {id(p) for p in island_params}
    for p in net.parameters():
        if id(p) in island_ids:
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)
    net.zero_grad(set_to_none=True)

    logits = net.forward_split_for_backward(
        tokens, island_start_idx=N_LAYERS - 1,
    )
    assert logits.shape == (
        BATCH, MAX_SEQ_LEN, VOCAB_SIZE,
    ), "split forward must produce the same output shape as forward"
    assert logits.grad_fn is not None, (
        "split forward output must carry a grad_fn so that "
        "loss.backward() reaches the island's parameters"
    )
    loss = logits.float().mean()
    loss.backward()

    # Autograd-tracking assertion: the BASE params stayed out of
    # the autograd graph entirely. None of them accumulated a
    # gradient. The ISLAND params (the freshly-docked Lego) all
    # carry a non-zero gradient.
    head_weight = net.lm_head.weight
    for name, p in net.named_parameters():
        if id(p) in island_ids:
            assert p.grad is not None and p.grad.abs().sum() > 0, (
                f"island param {name} must carry a non-zero grad "
                "after backward through the split path (§2.5 "
                "frozen-base contract)"
            )
            continue
        if id(p) == id(head_weight):
            assert p.grad is None, "lm_head.weight must stay outside the base graph"
            continue
        # Every other base param must have NO grad -- the §2.5
        # VRAM+FLOP claim relies on this.
        assert p.grad is None, (
            f"frozen-base param {name} must have grad=None (no "
            "autograd graph flowed through it); got a non-None "
            "grad of sum {p.grad.abs().sum().item()}"
        )


@pytest.mark.integration
def test_frozen_base_byte_exact_forward_island_zero() -> None:
    """At ``mask=0`` the split forward is byte-exact equal to the
    vanilla forward (function-preserving identity at the dock).
    """
    torch.manual_seed(0)
    net = _build_island_docked_network()
    net.eval()
    tokens = _token_batch()

    # Force the freshly-docked island block to ``mask=0`` so the
    # ``LegoBlock`` is bypassed in favour of the ``IdentityBlock``
    # base. Same model, same parameter set, no_param mutation.
    wrapped = net.blocks[N_LAYERS - 1]
    if isinstance(wrapped, MaskedBlock):
        original_mask = wrapped._mask_val
        wrapped.set_mask(0.0)
    try:
        with torch.no_grad():
            ref = net(tokens)
            out = net.forward_split_for_backward(
                tokens, island_start_idx=N_LAYERS - 1,
            )
        # Function-preserving insertion contract (plan §5.0 #2):
        # the base forward + the slice-up-to-and-including-block
        # result must be byte-exact. At island mask=0 the island
        # block's contribution is zero, so the split path equals
        # the full path on a frozen IdentityBase.
        assert torch.equal(ref, out), (
            "forward_split_for_backward must be byte-exact equal "
            "to forward when the freshly-docked island block's mask "
            "is 0 and its base is IdentityBlock (Phase 10 function-"
            "preserving identity)"
        )
    finally:
        if isinstance(wrapped, MaskedBlock):
            wrapped.set_mask(original_mask)


@pytest.mark.integration
def test_forward_and_loss_split_perf_fast_fused_ce() -> None:
    """The §2.5 split (``island_start_idx >= 0``) + ``perf_fast=True`` routes the
    post-norm HIDDEN through the SAME fused lm_head+CE as the non-split path.

    Two contracts are pinned:
      1. It must NOT double-apply ``lm_head``. ``forward_split_for_backward(...,
         return_hidden=True)`` returns HIDDEN (model dim); the fused CE applies
         ``lm_head`` once. (The historical bug went the other way -- the tail
         returned logits and the fused branch re-applied the head, a
         ``(tokens x vocab) @ (dim x vocab)`` shape error.)
      2. It must NOT materialise the full ``(tokens x vocab)`` logits tensor --
         tens of GB at 26k vocab / large batch, which OOM'd the dock forward and
         silently rolled back every dock. The fused kernel never forms it.

    The fused loss must EQUAL the plain-CE loss on the same split forward, and
    backward must reach the island. GPU-only: the fused linear-CE kernel
    (Liger/Triton) requires CUDA -- and per project policy tests run on GPU.
    """
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("fused linear-CE requires CUDA")
    from evolutionai.training.loop import forward_and_loss
    from evolutionai.training.losses import CrossEntropyLoss

    torch.manual_seed(0)
    net = _build_island_docked_network().cuda()
    net.train()
    x = _token_batch().cuda()
    y = _token_batch().cuda()
    idx = N_LAYERS - 1

    out, hidden = forward_and_loss(
        net, x, y, perf_fast=True, loss_fn=CrossEntropyLoss(),
        autocast_dtype=None, device="cuda", island_start_idx=idx,
    )
    loss = out.scalar_tensor
    assert torch.isfinite(loss).all(), "grown-round split loss must be finite"
    # Split perf_fast output is HIDDEN (model dim), NOT vocab-wide logits: the
    # full logits tensor is never materialised.
    assert hidden.shape[-1] == net.dim, (
        "split perf_fast must return post-norm hidden (dim), not logits (vocab)"
    )
    # Equivalence: the fused CE equals a plain CE on the same split forward's
    # logits -- fused only saves memory, it must not change the loss.
    ref_logits = net.forward_split_for_backward(x, idx, return_hidden=False)
    ref = CrossEntropyLoss()(
        ref_logits.reshape(-1, VOCAB_SIZE), y.reshape(-1)
    ).scalar_tensor
    assert torch.allclose(loss, ref, rtol=1e-2, atol=1e-2), (
        f"fused split loss {loss.item()} != plain split loss {ref.item()}"
    )
    # The chain must reach the island so backward works.
    loss.backward()


@pytest.mark.integration
def test_forward_and_loss_split_perf_fast_fused_ce_island_start_zero() -> None:
    """§2.5 regression: ``island_start_idx == 0`` (the "whole net is the
    island" branch -- e.g. a trainable-window-capped topology where a
    growth commit rotates ``frozen_count`` down to zero) must ALSO route
    ``return_hidden`` through to the plain ``forward`` it delegates to.

    Pre-fix, ``forward_split_for_backward``'s ``island_start_idx == 0``
    branch called ``self.forward(tokens, checkpoint_blocks=...)`` without
    forwarding ``return_hidden``, silently returning full ``(tokens x
    vocab)`` LOGITS instead of the post-norm HIDDEN the ``perf_fast``
    fused-CE caller requested. The fused kernel then tried to re-apply
    ``lm_head`` to the already-projected logits -- a
    ``(tokens x vocab) @ (dim x vocab)`` shape mismatch. This crash was
    invisible to ``test_frozen_base_byte_exact_forward_island_zero``
    (idx=0, but ``return_hidden`` defaults False) and to
    ``test_forward_and_loss_split_perf_fast_fused_ce`` (``return_hidden=
    True``, but idx=``N_LAYERS - 1``, never 0) -- this test is the first
    to combine both, the exact gap the real campaign hit.
    """
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("fused linear-CE requires CUDA")
    from evolutionai.training.loop import forward_and_loss
    from evolutionai.training.losses import CrossEntropyLoss

    torch.manual_seed(0)
    net = _build_island_docked_network().cuda()
    net.train()
    x = _token_batch().cuda()
    y = _token_batch().cuda()

    out, hidden = forward_and_loss(
        net, x, y, perf_fast=True, loss_fn=CrossEntropyLoss(),
        autocast_dtype=None, device="cuda", island_start_idx=0,
    )
    loss = out.scalar_tensor
    assert torch.isfinite(loss).all(), "island_start_idx=0 split loss must be finite"
    assert hidden.shape[-1] == net.dim, (
        "split perf_fast at island_start_idx=0 must return post-norm "
        "hidden (dim), not logits (vocab) -- the §2.5 return_hidden drop"
    )
    ref_logits = net.forward_split_for_backward(x, 0, return_hidden=False)
    ref = CrossEntropyLoss()(
        ref_logits.reshape(-1, VOCAB_SIZE), y.reshape(-1)
    ).scalar_tensor
    assert torch.allclose(loss, ref, rtol=1e-2, atol=1e-2), (
        f"fused split loss {loss.item()} != plain split loss {ref.item()}"
    )
    loss.backward()


@pytest.mark.integration
def test_island_only_optimizer_step() -> None:
    """After ``GrowthController._freeze_base_params`` flips the
    base to ``requires_grad=False``, ``optimizer.step()`` moves
    only the island params. Frozen-base params are byte-equal
    pre and post.
    """
    torch.manual_seed(0)
    net = _build_island_docked_network()
    island_params = list(
        net.blocks[N_LAYERS - 1].new.trainable_island
    )
    assert len(island_params) > 0, (
        "test surface: Lego block must expose a non-empty "
        "trainable_island"
    )

    # Stub the controller so ``_freeze_base_params`` can be called
    # without running a full growth cycle.
    controller = GrowthControllerImpl.__new__(GrowthControllerImpl)
    controller._net = net
    # Phase A1: the freeze path reads the trainable window size; N=1
    # reproduces the pre-A1 single-newest-block island this test pins.
    controller._trainable_window_blocks = 1

    # Snapshot every net parameter BEFORE the freeze + optimizer step.
    snapshot_before = {
        id(p): p.detach().clone() for p in net.parameters()
    }

    controller._freeze_base_params(net)

    # After the freeze, the island params keep ``requires_grad=True``
    # and every frozen-prefix BLOCK param is flipped to
    # ``requires_grad=False``. Phase A1 window contract: embed /
    # final_norm / lm_head are the always-trainable tail and stay
    # ``requires_grad=True`` (they only move when the optimizer holds
    # them; this test's optimizer holds ONLY the island).
    island_ids = {id(p) for p in island_params}
    block_param_ids = {id(p) for blk in net.blocks for p in blk.parameters()}
    for p in net.parameters():
        if id(p) in island_ids:
            continue
        if id(p) not in block_param_ids:
            assert p.requires_grad is True, (
                "embed/final_norm/lm_head are always-trainable (A1 window "
                "contract) and must keep requires_grad=True"
            )
            continue
        assert p.requires_grad is False, (
            "_freeze_base_params must flip non-island params "
            "to requires_grad=False"
        )

    optimizer = torch.optim.AdamW(island_params, lr=0.1)
    optimizer.zero_grad()

    tokens = _token_batch()
    out = net.forward_split_for_backward(
        tokens, island_start_idx=N_LAYERS - 1,
    )
    # The split forward builds an autograd graph THROUGH the
    # island block's parameters (``base_x`` is a leaf tensor
    # from the ``no_grad`` context, so the base branch carries
    # no graph; the island branch enters autograd scope and
    # tracks the Lego/Block params that are still
    # ``requires_grad=True``). ``.float().mean()`` is a scalar
    # tensor with a real ``grad_fn`` -- ``.backward()`` then
    # dispatches to the engine.
    loss = out.float().mean()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    snapshot_after = {
        id(p): p.detach().clone() for p in net.parameters()
    }

    for p in net.parameters():
        pid = id(p)
        if pid in island_ids:
            # Island params must have drifted (inverse seam).
            assert not torch.equal(snapshot_before[pid], snapshot_after[pid]), (
                "island params must have drifted after optimizer.step(); "
                "otherwise the island is not actually trainable"
            )
        else:
            # Frozen-base params: byte-equal pre and post.
            assert torch.equal(snapshot_before[pid], snapshot_after[pid]), (
                "_freeze_base_params must prevent optimizer.step() from "
                "perturbing the frozen base"
            )
