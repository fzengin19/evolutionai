"""Embedding-aware NorMuon factory (Phase 11d Stage 2 ARM B).

The LR-fusion Arm B experiment compares THREE
embedding-treatment policies against the
embedding-blind ``NorMuonFactory`` baseline (Arm A).
Standard Muon practice (Bernstein 2024) routes
embeddings + output heads to AdamW, NOT to the
Newton-Schulz orthogonalizer, because embeddings
are sparse lookup tables -- only the rows
corresponding to the batch's token ids receive a
gradient, and orthogonalizing zero-padded rows is
noise. The ``experiments/lr_fusion/2026-06-27-per-matrix-scale/code/scale_study.py``
measurement (commit a6d70bd) confirms:
  - NorMuon flattens per-matrix scale to
    P_hat / sqrt(m*n) = 1.0 EXACTLY for every 2D
    matrix (uniform 0.2 * eta applied update) -- so
    per-matrix autonomous scale is a dead knob.
  - The embed / hidden grad-RMS ratio diverges from
    0.59 to 1.62 across 150 steps -- embed grad-scale
    DOES differ from hidden over training.

This module implements three selectable policies
for the embedding (and tied output head):

  - ``"orthogonalize"`` (CONTROL) -- the embedding
    goes through the SAME 2D NorMuon NS path as the
    hidden matrices. Byte-identical updates to
    ``NorMuonFactory`` on the same grads (the
    regression check). The lr_fusion harness uses
    this as arm A so the Stage 2 comparison is
    against the embedding-blind baseline.

  - ``"adam_route"`` -- the embedding goes through
    the 1D-style AdamW path (per-element adaptive
    m_t / v_t), NOT Newton-Schulz, even though the
    embedding is 2D. Routing by MEMBERSHIP in
    ``embed_params`` (NOT by ``g.ndim``). Standard
    Muon practice.

  - ``"scaled"`` -- the embedding stays in the 2D
    NorMuon NS path but its effective ``lr`` is
    multiplied by ``embed_lr_mult`` (a config float,
    default 1.0). Achieved via a second param-group
    with ``lr *= mult`` -- the inner ``group["lr"]``
    read in the update path makes the scaled
    multiplier effective at step time.

The hidden matrices are unaffected: the factory
builds a single ``_EmbedAwareImpl`` whose hidden
GROUP-A path is byte-identical to ``_NormuonImpl``
on the same grads (the policy hook only re-routes
the embed GROUP-B; GROUP-A's dispatch is untouched).

Architecture contract:
  - ``embed_params: set[int]`` -- id()s of the embed
    + tied output head params (analogous to the
    existing ``new_params`` island-seam set). When
    empty, the factory behaves as
    ``NormuonFactory`` (the embedding-blind
    baseline).
  - ``new_params: set[int] | None`` -- existing
    island-seam parameter. A param in BOTH
    ``new_params`` and ``embed_params`` goes to the
    island GROUP-C (it is the only group being
    optimised); the embed-aware routing does NOT
    apply during the island window.

Resume contract (Phase 11a invariants):
  - The factory does NOT introduce new
    ``optim.state_dict()`` keys beyond what
    ``NorMuonFactory`` already carries. ``embed_params``
    lives as a factory instance attribute (NOT in
    ``state[p]``); a stale checkpoint's id()s would
    not match the live param's id()s anyway -- the
    factory rebuild at resume reconstructs the
    routing from the wiring's ``embed_params``
    argument. ``snapshot.py``'s ``state_dict()``
    shape-guard (commit f2ec5b1) handles tensor
    shape mismatch; the embed-aware factory's
    state is byte-compatible with the plain
    ``_NormuonImpl`` state for hidden matrices.

Caveat (mechanical-done, NOT a quality claim): this
module implements the A/B machinery only -- it
does NOT claim ``adam_route`` or ``scaled`` beats
``orthogonalize`` for the EvolutionAI profile.
Whether the embed-treatment policy actually
matters (and which one wins) is a campaign / A/B
question for the lr_fusion harness.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.optim import Optimizer

from evolutionai.core.interfaces.model import Network
from evolutionai.core.interfaces.optimizer import OptimizerFactory
from evolutionai.training.optimizer._ns_iter import (
    NS_STEPS,
    expand_rows,
    newton_schulz,
    rms_matched_scale,
)


_EMBED_POLICIES: frozenset[str] = frozenset(
    {"orthogonalize", "adam_route", "scaled"},
)


def _validate_embed_policy(embed_policy: str) -> str:
    if embed_policy not in _EMBED_POLICIES:
        raise ValueError(
            f"embed_policy must be one of {sorted(_EMBED_POLICIES)}; "
            f"got {embed_policy!r}"
        )
    return embed_policy


class _EmbedAwareImpl(Optimizer):
    """Embedding-aware NorMuon implementation.

    Single optimizer with internal routing:
      GROUP-A (hidden 2D, NOT in ``embed_params``) --
        standard 2D NorMuon NS path. Byte-identical
        to ``_NormuonImpl`` on the same grads.
      GROUP-B (embed + tied head, in ``embed_params``,
        NOT in ``new_params``) -- routed by the
        factory's ``embed_policy`` (orthogonalize /
        adam_route / scaled).
      GROUP-C (``new_params`` island-seam) -- the
        island-only group; embed-aware routing does
        NOT apply (the island-seam contract takes
        precedence; a fresh block's embedding
        treatment is irrelevant during the integrate
        window).

    The factory builds this optimizer with every
    ``id(p)`` either in GROUP-A, GROUP-B, or GROUP-C.
    Per-param ``state[p]`` mirrors ``_NormuonImpl``
    exactly: ``momentum_buffer`` (2D path) or
    ``exp_avg_sq`` (1D path). No new state keys.
    """

    def __init__(
        self,
        params,
        *,
        embed_params: set[int],
        embed_policy: str,
        embed_lr_mult: float = 1.0,
        lr: float = 0.02,
        momentum: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        ns_steps: int = NS_STEPS,
    ) -> None:
        defaults = dict(
            lr=float(lr),
            momentum=float(momentum),
            betas=betas,
            eps=float(eps),
            weight_decay=float(weight_decay),
            ns_steps=int(ns_steps),
            embed_params=frozenset(int(i) for i in embed_params),
            embed_policy=_validate_embed_policy(embed_policy),
            embed_lr_mult=float(embed_lr_mult),
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            ns_steps = int(group["ns_steps"])
            embed_params = group["embed_params"]
            embed_policy = group["embed_policy"]
            embed_lr_mult = float(group["embed_lr_mult"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if wd != 0:
                    g = g.add(p, alpha=wd)
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                buf = state["momentum_buffer"]
                buf.mul_(beta1).add_(g)
                # Routing: ``adam_route`` always goes
                # through the 1D-style AdamW path (even
                # for 2D embeds); ``orthogonalize`` /
                # ``scaled`` keep the 2D NS path. The
                # hidden GROUP-A is always orthogonal
                # (its ``id(p)`` is NOT in
                # ``embed_params``).
                use_adam_route = (
                    embed_policy == "adam_route"
                    and id(p) in embed_params
                )
                use_orthogonal = (
                    embed_policy == "orthogonalize"
                    or (embed_policy == "scaled" and id(p) not in embed_params)
                    or (id(p) not in embed_params)
                )
                # For ``scaled``: the embed stays in the
                # 2D NS path but its effective lr is
                # multiplied by ``embed_lr_mult``.
                effective_lr = lr
                if (
                    embed_policy == "scaled"
                    and id(p) in embed_params
                ):
                    effective_lr = lr * embed_lr_mult
                if g.ndim == 2 and not use_adam_route:
                    # 2D NorMuon inner (RMS-matched scale +
                    # Nesterov lookahead; the canonical rule
                    # shared with normuon.py, plan F0-4a/b).
                    g_eff = g.add(buf, alpha=beta1)
                    update = newton_schulz(g_eff, steps=ns_steps)
                    scale = rms_matched_scale(update, effective_lr)
                    p.add_(update, alpha=-scale)
                else:
                    # 1D SF-AdamW-like inner (also used
                    # for ``adam_route`` on 2D embeds).
                    if "exp_avg_sq" not in state:
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg_sq.mul_(beta2).addcmul_(
                        buf, buf, value=1.0 - beta2,
                    )
                    denom = exp_avg_sq.sqrt().add_(eps)
                    p.addcdiv_(buf, denom, value=-effective_lr)
        return loss


class EmbeddingAwareNormuonFactory(OptimizerFactory):
    """Embedding-aware NorMuon factory.

    Args:
        embed_params: ``set[int]`` of ``id(p)`` values
            for the embedding + tied head params that
            receive the embed-specific policy. When
            empty (default), the factory behaves
            identically to ``NorMuonFactory`` -- the
            embedding goes through the standard 2D NS
            path with no scaling.
        embed_policy: one of ``"orthogonalize"`` (CONTROL
            -- byte-identical to ``NorMuonFactory``),
            ``"adam_route"`` (1D-style AdamW path, no
            NS), ``"scaled"`` (2D NS path with
            ``embed_lr_mult`` multiplier on the embed).
        embed_lr_mult: float (default 1.0); used only
            by ``"scaled"``. Per-group ``lr *= mult``
            makes the embed's effective update scale
            linearly with this factor.

    The factory honours the SAME island-seam contract
    as ``NorMuonFactory`` (10d): when ``new_params``
    is supplied, only those params are in
    ``param_groups``; base params are byte-frozen.
    """

    def __init__(
        self,
        *,
        embed_params: set[int] | None = None,
        embed_policy: str = "orthogonalize",
        embed_lr_mult: float = 1.0,
    ) -> None:
        _validate_embed_policy(embed_policy)
        self._embed_params: frozenset[int] = frozenset(
            int(i) for i in (embed_params or set())
        )
        self._embed_policy: str = embed_policy
        self._embed_lr_mult: float = float(embed_lr_mult)

    def build(
        self,
        net: Network,
        lr: float,
        *,
        new_params: set | None = None,
        weight_decay: float = 0.0,
    ) -> Optimizer:
        if new_params is not None and len(new_params) > 0:
            new = [
                p for p in net.parameters()
                if id(p) in set(new_params)
            ]
            return _EmbedAwareImpl(
                new, lr=float(lr),
                embed_params=set(),
                embed_policy=self._embed_policy,
                embed_lr_mult=self._embed_lr_mult,
                weight_decay=float(weight_decay),
            )
        # The default path: every param goes through
        # the optimizer; routing is internal via
        # ``id(p) in embed_params``.
        return _EmbedAwareImpl(
            list(net.parameters()), lr=float(lr),
            embed_params=set(self._embed_params),
            embed_policy=self._embed_policy,
            embed_lr_mult=self._embed_lr_mult,
            weight_decay=float(weight_decay),
        )