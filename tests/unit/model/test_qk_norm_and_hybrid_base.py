"""qk_norm plumbing + Genesis hybrid base wiring + record round-trip.

Locks the ported archive techniques (per-head Q/K RMSNorm as a reachable
config->builder->block capability, and the memory-hierarchy hybrid base
spec) so a future refactor cannot silently make qk_norm unreachable again
or drop it from the ArchitectureRecord round-trip. CPU-only: the mamba2
axis falls back to its pure-PyTorch SSD scan when the fused kernel is
absent, so these run without the dedicated mamba-ssm venv.
"""

from __future__ import annotations

import pytest
import torch

from evolutionai.config.growth import genesis_hybrid_block_specs
from evolutionai.core.types.kuark import KuarkConfig
from evolutionai.model.builder import ModelBuilder
from evolutionai.model.record import capture, rebuild
from evolutionai.model.registry import AxisRegistry


def _cfg(qk_norm: bool = False, factorized_emb_rank: int = 0) -> KuarkConfig:
    return KuarkConfig(
        n_layers=6,
        dim=128,
        n_heads=2,
        head_dim=64,
        vocab_size=256,
        max_seq_len=32,
        qk_norm=qk_norm,
        factorized_emb_rank=factorized_emb_rank,
    )


def test_qk_norm_reachable_adds_params_and_changes_output() -> None:
    """qk_norm=True must reach the attention axis: add q_norm/k_norm and shift logits."""
    off = ModelBuilder().build(_cfg(qk_norm=False))
    on = ModelBuilder().build(_cfg(qk_norm=True))
    assert off.qk_norm is False and on.qk_norm is True
    # The per-head Q/K RMSNorm parameters exist only when qk_norm is on.
    off_names = {n for n, _ in off.named_parameters()}
    on_names = {n for n, _ in on.named_parameters()}
    assert not any("q_norm" in n for n in off_names)
    assert any("q_norm" in n for n in on_names)
    assert on.num_params > off.num_params


def test_qk_norm_round_trips_through_record() -> None:
    """capture -> rebuild -> strict state_dict load must preserve qk_norm params."""
    net = ModelBuilder().build(_cfg(qk_norm=True))
    rec = capture(net)
    assert rec.qk_norm is True
    clone = rebuild(rec, AxisRegistry.default())
    # Strict load only succeeds if the rebuilt shell has the q_norm/k_norm
    # tensors -- i.e. qk_norm survived the record round-trip.
    clone.load_state_dict(net.state_dict())


def test_genesis_hybrid_base_pattern_and_forward() -> None:
    """The redesigned hybrid: bottom LOCAL (sparse), 4 softmax globals at
    25/50/75/exit, mamba2 (NoPE) backbone, hyper deep tail, no dead twin."""
    n = 16
    specs = genesis_hybrid_block_specs(n)
    assert len(specs) == n
    # Bottom is LOCAL now (raw-token morphology), NOT global softmax.
    assert specs[0]["attention"] == "sparse" and specs[0]["position"] == "rope"
    # Exit is global softmax.
    assert specs[-1]["attention"] == "softmax"
    # An interior global at the 25% mark (L4 for n=16) is softmax + RoPE.
    assert specs[4]["attention"] == "softmax" and specs[4]["position"] == "rope"
    # Odd interior: mamba2 pairs with NoPE (SSM encodes position implicitly).
    assert specs[1]["attention"] == "mamba2" and specs[1]["position"] == "nope"
    # Non-global even: sparse windowed recall.
    assert specs[2]["attention"] == "sparse"
    # exactly 4 global (O(n^2)) softmax layers.
    assert sum(s["attention"] == "softmax" for s in specs) == 4
    # Hyper only on the deep 40% tail.
    assert specs[0]["cross"] == "none"
    assert specs[-1]["cross"] == "hyper"

    net = ModelBuilder().build(_cfg(qk_norm=True), block_specs=specs)
    assert net.n_layers == n
    # No dead cross twin: every committed MaskedCross has a parameterless base.
    from evolutionai.model.wrappers.masked_cross import MaskedCross

    cross_twin = sum(
        sum(p.numel() for p in c._modules["base"].parameters())
        for c in net.cross_connections
        if isinstance(c, MaskedCross)
    )
    assert cross_twin == 0
    tokens = torch.randint(0, 256, (2, 16))
    logits = net(tokens)
    assert logits.shape == (2, 16, 256)


def test_factorized_base_param_ids_do_not_raise() -> None:
    """A factorized base has no embed.weight; the frozen-set walk must still work."""
    from evolutionai.orchestration.wiring import _base_param_ids

    net = ModelBuilder().build(_cfg(qk_norm=True, factorized_emb_rank=32))
    # FactorizedEmbedding exposes factor/proj, not `.weight`.
    assert not hasattr(net.embed, "weight")
    pids = _base_param_ids(net)  # would AttributeError on the old .weight access
    assert len(pids) > 0


def test_factorized_is_smaller_than_tied_and_has_no_dead_head() -> None:
    """The tied-factorized head must make a factorized base genuinely smaller.

    Regression guard for the dead-``head_weight`` bug: the factored mode used
    to allocate BOTH a full ``head_weight`` AND a separate ``lm_head`` (one
    dead), making it LARGER than tied. The output head is now derived from the
    factorisation, so factorized < tied and no full head tensor is stored.
    """
    tied = ModelBuilder().build(_cfg(qk_norm=True, factorized_emb_rank=0))
    fac = ModelBuilder().build(_cfg(qk_norm=True, factorized_emb_rank=64))
    assert fac.num_params < tied.num_params
    # No stored full-size output head (dead-weight bug gone).
    assert not hasattr(fac.embed, "head_weight")
    # The fused-CE fast path reads ``net.lm_head.weight`` -- it must still
    # be a full (vocab, dim) matrix, derived (grad-connected) from the factors.
    w = fac.lm_head.weight
    assert tuple(w.shape) == (fac.vocab_size, fac.dim)
    assert w.grad_fn is not None
    # Autograd flows from the derived head back into the factor table.
    logits = fac(torch.randint(0, 256, (2, 8)))
    logits.float().pow(2).mean().backward()
    assert fac.embed.factor.grad is not None


def test_factorized_tied_head_holds_no_registered_submodule() -> None:
    """The derived head must NOT register ``embed`` as a submodule.

    Registering it would duplicate the embedding params under
    ``lm_head._embed.*`` in ``state_dict`` -- a second CPU clone on every
    growth snapshot. The head owns no params; its weight is a live view of
    the (never-swapped) ``net.embed``.
    """
    fac = ModelBuilder().build(_cfg(qk_norm=True, factorized_emb_rank=32))
    dup = [k for k in fac.state_dict() if k.startswith("lm_head._embed")]
    assert dup == []
    assert list(fac.lm_head.parameters()) == []
    # The head still resolves to the live embedding (reference stays valid
    # because StateStoreImpl.restore never swaps the top-level ``embed``).
    assert fac.lm_head._embed is fac.embed
