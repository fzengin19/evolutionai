"""Unit tests for ``EmbeddingAwareNormuonFactory`` (Phase 11d
Stage 2 ARM B).

Real-flow tests, NO mocks of the optimizer or the
network. The acceptance covers all three policies
plus the byte-equality regression against the
``NormuonFactory`` baseline.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from evolutionai.training.optimizer.embedding_aware_normuon import (
    EmbeddingAwareNormuonFactory,
)
from evolutionai.training.optimizer.normuon import NormuonFactory


class _NetWithEmbed(nn.Module):
    """An embed + a hidden Linear. The embed is a
    sparse-lookup table (vocab, dim); the hidden is
    a (in, out) Linear."""

    def __init__(
        self, vocab: int = 8, dim: int = 4, hidden: int = 4,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.fc1 = nn.Linear(dim, hidden)


def _set_grads(net: nn.Module, embed: torch.Tensor, fc1: torch.Tensor) -> None:
    net.embed.weight.grad = embed.clone()
    net.fc1.weight.grad = fc1.clone()


@pytest.mark.unit
def test_orthogonalize_policy_is_byte_identical_to_normuon_factory() -> None:
    """CONTROL arm: the ``orthogonalize`` policy
    produces BYTE-IDENTICAL per-param updates to
    ``NormuonFactory`` on the same grads (the
    regression check that proves the hidden
    GROUP-A path is untouched).
    """
    torch.manual_seed(0)
    net_a = _NetWithEmbed()
    net_b = _NetWithEmbed()
    for p_a, p_b in zip(net_a.parameters(), net_b.parameters()):
        p_b.data.copy_(p_a.data)
    factory_norm = NormuonFactory()
    factory_ortho = EmbeddingAwareNormuonFactory(
        embed_params={id(net_b.embed.weight)},
        embed_policy="orthogonalize",
    )
    g_embed = torch.randn_like(net_a.embed.weight)
    g_fc1 = torch.randn_like(net_a.fc1.weight)
    _set_grads(net_a, g_embed, g_fc1)
    _set_grads(net_b, g_embed, g_fc1)
    opt_norm = factory_norm.build(net_a, lr=0.02)
    opt_ortho = factory_ortho.build(net_b, lr=0.02)
    embed_before_a = net_a.embed.weight.data.clone()
    embed_before_b = net_b.embed.weight.data.clone()
    fc1_before_a = net_a.fc1.weight.data.clone()
    fc1_before_b = net_b.fc1.weight.data.clone()
    opt_norm.step()
    opt_ortho.step()
    assert torch.equal(
        net_a.embed.weight.data - embed_before_a,
        net_b.embed.weight.data - embed_before_b,
    ), "embed update must be byte-identical between NorMuonFactory and orthogonalize policy"
    assert torch.equal(
        net_a.fc1.weight.data - fc1_before_a,
        net_b.fc1.weight.data - fc1_before_b,
    ), "hidden GROUP-A update must be byte-identical between NorMuonFactory and orthogonalize policy"


@pytest.mark.unit
def test_adam_route_skips_orthogonalization_for_embed() -> None:
    """``adam_route`` policy: the embed is NOT
    orthogonalized (its update is the per-element
    AdamW path -- no Newton-Schulz), AND the
    zero-grad rows are NOT updated (the AdamW
    ``m_t`` and ``v_t`` buffers for those rows
    remain zero so the per-element step is zero).
    Hidden matrices still go through NS.
    """
    torch.manual_seed(0)
    net = _NetWithEmbed()
    factory = EmbeddingAwareNormuonFactory(
        embed_params={id(net.embed.weight)},
        embed_policy="adam_route",
    )
    opt = factory.build(net, lr=0.02)
    g_embed = torch.zeros_like(net.embed.weight)
    # Zero-grad on ODD indices; non-zero on EVEN indices.
    # (The assertion loops below check odd = zero, even
    # = non-zero.)
    g_embed[::2] = torch.randn_like(g_embed[::2])
    net.embed.weight.grad = g_embed
    # Set the hidden weight grad (the Linear's weight
    # is the only 2D ``fc1`` param; ``fc1.bias`` is 1D
    # and we let it be None -- the AdamW 1D branch on
    # bias has no embedded-grad here).
    net.fc1.weight.grad = torch.randn_like(net.fc1.weight)
    embed_before = net.embed.weight.data.clone()
    fc1_before = net.fc1.weight.data.clone()
    opt.step()
    # Odd indices are zero-grad -> the AdamW per-element
    # path is a no-op (m_t and v_t stay zero for these
    # rows, so the per-element step is zero).
    for i in range(1, net.embed.weight.shape[0], 2):
        assert torch.equal(
            net.embed.weight.data[i], embed_before[i],
        ), f"embed row {i} (zero grad) must NOT be updated; "
        f"adam_route per-element path on a zero-grad row "
        f"is a no-op"
    # Even indices are non-zero -> the per-element path
    # DID update them.
    for i in range(0, net.embed.weight.shape[0], 2):
        assert not torch.equal(
            net.embed.weight.data[i], embed_before[i],
        ), f"embed row {i} (non-zero grad) MUST be updated; "
        f"adam_route skipped the row"
    assert not torch.equal(net.fc1.weight.data, fc1_before), (
        "hidden GROUP-A must be updated by the 2D NS "
        "path even when embed is adam_routed"
    )


@pytest.mark.unit
def test_scaled_policy_scales_embed_lr_only() -> None:
    """``scaled`` policy: the embed stays in the 2D
    NorMuon NS path but its effective ``lr`` is
    multiplied by ``embed_lr_mult``. The hidden
    GROUP-A is unchanged (its ``lr`` is the
    factory's base ``lr``).
    """
    torch.manual_seed(0)
    net = _NetWithEmbed()
    factory_1x = EmbeddingAwareNormuonFactory(
        embed_params={id(net.embed.weight)},
        embed_policy="scaled", embed_lr_mult=1.0,
    )
    opt_1x = factory_1x.build(net, lr=0.02)
    embed_1x_before = net.embed.weight.data.clone()
    fc1_1x_before = net.fc1.weight.data.clone()
    g_embed = torch.randn_like(net.embed.weight)
    g_fc1 = torch.randn_like(net.fc1.weight)
    net.embed.weight.grad = g_embed.clone()
    net.fc1.weight.grad = g_fc1.clone()
    opt_1x.step()
    embed_1x_update = net.embed.weight.data - embed_1x_before
    torch.manual_seed(0)
    net2 = _NetWithEmbed()
    factory_2x = EmbeddingAwareNormuonFactory(
        embed_params={id(net2.embed.weight)},
        embed_policy="scaled", embed_lr_mult=2.0,
    )
    opt_2x = factory_2x.build(net2, lr=0.02)
    embed_2x_before = net2.embed.weight.data.clone()
    fc1_2x_before = net2.fc1.weight.data.clone()
    net2.embed.weight.grad = g_embed.clone()
    net2.fc1.weight.grad = g_fc1.clone()
    opt_2x.step()
    embed_2x_update = net2.embed.weight.data - embed_2x_before
    norm_1x = float(embed_1x_update.abs().mean())
    norm_2x = float(embed_2x_update.abs().mean())
    ratio = norm_2x / max(norm_1x, 1e-12)
    assert ratio > 1.5, (
        f"embed update magnitude must scale with "
        f"embed_lr_mult: ratio={ratio:.3f} (1x={norm_1x:.6f}, "
        f"2x={norm_2x:.6f}); the scaled policy failed"
    )
    assert ratio < 2.5, (
        f"embed update magnitude must scale ~2x with "
        f"embed_lr_mult=2.0: ratio={ratio:.3f}; a much "
        f"larger ratio indicates the scale factor was "
        f"double-applied somewhere"
    )
    norm_fc1_1x = float(
        (net.fc1.weight.data - fc1_1x_before).abs().mean()
    )
    norm_fc1_2x = float(
        (net2.fc1.weight.data - fc1_2x_before).abs().mean()
    )
    ratio_fc1 = norm_fc1_2x / max(norm_fc1_1x, 1e-12)
    assert 0.5 < ratio_fc1 < 2.0, (
        f"hidden GROUP-A update magnitude must be "
        f"~unchanged between 1x and 2x runs: ratio="
        f"{ratio_fc1:.3f} (1x={norm_fc1_1x:.6f}, "
        f"2x={norm_fc1_2x:.6f}); the scaled policy "
        f"must NOT touch the hidden"
    )


@pytest.mark.unit
def test_island_seam_byte_frozen_holds_under_all_three_policies() -> None:
    """The base params (block-0 + embed + lm_head
    in the wiring; the embed here is the base embed
    we mark as ``in_embed`` for routing) are NOT
    updated by ``step()`` under ANY of the three
    policies. The ``new_params`` island-seam contract
    is preserved end-to-end.
    """
    for policy in ("orthogonalize", "adam_route", "scaled"):
        torch.manual_seed(0)
        net = _NetWithEmbed()
        factory = EmbeddingAwareNormuonFactory(
            embed_params={id(net.embed.weight)},
            embed_policy=policy,
        )
        opt = factory.build(
            net, lr=0.02, new_params={id(net.fc1.weight)},
        )
        net.embed.weight.grad = torch.ones_like(net.embed.weight)
        embed_before = net.embed.weight.data.clone()
        opt.step()
        assert torch.equal(
            net.embed.weight.data, embed_before,
        ), (
            f"[policy={policy}] base embed MUST be "
            f"byte-equal after step() (island-seam); the "
            f"embed-aware routing must NOT override the "
            f"new_params byte-frozen contract"
        )


@pytest.mark.unit
def test_embed_params_intersection_with_new_params_is_empty() -> None:
    """Property test: ``embed_params`` and ``new_params``
    are disjoint sets. A user who passes a non-disjoint set
    is asking the factory to do TWO conflicting things
    (the embed is a base param OR a fresh island
    island-only param) -- we test the factory's
    ``build()`` for the case the caller's id()s
    OVERLAP: the island-seam takes precedence (the
    embed goes to GROUP-C, no routing).
    """
    torch.manual_seed(0)
    net = _NetWithEmbed()
    factory = EmbeddingAwareNormuonFactory(
        embed_params={id(net.embed.weight)},
        embed_policy="adam_route",
    )
    opt = factory.build(
        net, lr=0.02,
        new_params={id(net.embed.weight), id(net.fc1.weight)},
    )
    in_groups = {
        id(p) for g in opt.param_groups for p in g["params"]
    }
    assert len(in_groups) == 2
    for g in opt.param_groups:
        assert len(g["embed_params"]) == 0


@pytest.mark.unit
def test_empty_embed_params_falls_through_to_noruemon_factory() -> None:
    """When ``embed_params`` is empty (default), the
    factory behaves identically to ``NormuonFactory``:
    every param goes through the 2D NS path with no
    policy mutation. The hidden GROUP-A is byte-
    identical to ``NormuonFactory`` AND the embed
    is byte-identical to ``NormuonFactory``.
    """
    torch.manual_seed(0)
    net_a = _NetWithEmbed()
    net_b = _NetWithEmbed()
    for p_a, p_b in zip(net_a.parameters(), net_b.parameters()):
        p_b.data.copy_(p_a.data)
    factory_a = NormuonFactory()
    factory_b = EmbeddingAwareNormuonFactory(embed_params=set())
    opt_a = factory_a.build(net_a, lr=0.02)
    opt_b = factory_b.build(net_b, lr=0.02)
    net_a.embed.weight.grad = torch.randn_like(net_a.embed.weight)
    net_b.embed.weight.grad = net_a.embed.weight.grad.clone()
    net_a.fc1.weight.grad = torch.randn_like(net_a.fc1.weight)
    net_b.fc1.weight.grad = net_a.fc1.weight.grad.clone()
    before_a = {n: p.data.clone() for n, p in net_a.named_parameters()}
    before_b = {n: p.data.clone() for n, p in net_b.named_parameters()}
    opt_a.step()
    opt_b.step()
    for n in before_a.keys():
        assert torch.equal(
            net_a.state_dict()[n] - before_a[n],
            net_b.state_dict()[n] - before_b[n],
        ), (
            f"[param={n}] update must be byte-identical "
            f"between NorMuonFactory and the embed-aware "
            f"factory with empty embed_params (fallthrough)"
        )