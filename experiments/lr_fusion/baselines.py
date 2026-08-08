"""LR-fusion harness -- swept-LR baseline runner (no hardcode).

Given an ``OptimizerFactory`` and a grid of learning
rates, ``run_swept_lr`` trains a small REAL net
(real forward / backward / step, NO mocks of the
optimizer or the network) for K steps under CRN --
the same seed produces byte-identical data order
and byte-identical init for every LR. The output is
a ``SweptBaseline`` whose ``best_lr`` is the lr that
produced the lowest terminal loss.

Why CRN-matters: the baseline runner is
deterministic ONLY when every LR / arm run seeds the
torch global RNG AND the per-step token generator
identically. ``run_swept_lr`` does that by calling
``torch.manual_seed(seed)`` before each net
construction and instantiating a ``torch.Generator``
keyed on ``seed`` for the data sequence.

Why NO hardcoded lr: the whole point of the baseline
is to honestly sweep a grid the campaign operator
supplies. A baseline that hardcodes lr=0.02 is not a
baseline -- it is a self-fulfilling prophecy that
favors whichever optimizer the orchestrator chose to
test at that lr. The harness is a *machine*, not a
decision-maker (mirrors the ``ab_harness`` discipline).

Why a small REAL net: the harness proves the
optimizer step path runs end-to-end on the real
``MindNetwork`` + ``MaskedBlock`` topology with the
real forward/backward. A toy test that mocks the
optimizer would prove the recorder works, not the
optimizer -- and the goal of the harness is to
compare optimizers, not recorders.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from evolutionai.core.interfaces.optimizer import OptimizerFactory
from evolutionai.model.network import MindNetwork
from experiments.lr_fusion.trajectory import build_factory_optimizer
from experiments.lr_fusion.verdict import (
    SweptBaseline,
    SweptBaselineRow,
)


# Default swept-LR grid (overridable by the caller). The
# default is a wide coverage band -- the campaign
# operator may tighten it for production runs. None
# of these values are tied to a specific optimizer; the
# grid is honest across all ``OptimizerFactory``
# implementations.
DEFAULT_LR_GRID: tuple[float, ...] = (1e-4, 5e-4, 1e-3, 5e-3, 1e-2)


def _build_small_net(*, seed: int) -> MindNetwork:
    """Build a real MindNetwork with 2 blocks (same shape
    as the tests/integration real-flow suite). The
    caller seeds ``torch.manual_seed`` BEFORE calling
    this so the construction is CRN-deterministic.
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
    return MindNetwork(
        dim=32,
        vocab_size=64,
        max_seq_len=8,
        n_blocks=2,
        block_specs=block_specs,
        cross_specs=cross_specs,
        n_heads=4,
        head_dim=8,
    )


def _train_one_lr(
    *,
    factory: OptimizerFactory,
    lr: float,
    n_steps: int,
    seed: int,
    vocab_size: int,
    max_seq_len: int,
    batch_size: int,
) -> tuple[float, list[float]]:
    """Train one net + optimizer for ``n_steps`` under
    CRN (the same ``seed`` produces byte-identical
    init + byte-identical data order).

    Returns ``(terminal_loss, full_loss_curve)``.
    """
    torch.manual_seed(int(seed))
    net = _build_small_net(seed=int(seed))
    optimizer = build_factory_optimizer(
        factory, net=net, lr=float(lr),
    )
    # Per-step data generator seeded deterministically
    # off the run seed so the same seed produces the
    # same token sequence for every LR.
    gen = torch.Generator().manual_seed(int(seed))
    loss_curve: list[float] = []
    for step_idx in range(int(n_steps)):
        net.zero_grad()
        tokens = torch.randint(
            0, int(vocab_size), (int(batch_size), int(max_seq_len)),
            generator=gen,
        )
        targets = torch.randint(
            0, int(vocab_size), (int(batch_size), int(max_seq_len)),
            generator=gen,
        )
        logits = net(tokens)
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
        )
        loss.backward()
        optimizer.step()
        loss_curve.append(float(loss.detach().item()))
    terminal = float(loss_curve[-1]) if loss_curve else float("nan")
    return terminal, loss_curve


def run_swept_lr(
    factory: OptimizerFactory,
    *,
    arm_name: str,
    lr_grid: tuple[float, ...] = DEFAULT_LR_GRID,
    n_steps: int = 20,
    seed: int = 0,
    vocab_size: int = 64,
    max_seq_len: int = 8,
    batch_size: int = 4,
) -> SweptBaseline:
    """Run the swept-LR baseline for one arm.

    Args:
        factory: the ``OptimizerFactory`` to evaluate.
        arm_name: human-readable label (e.g. ``"NorMuon"``).
        lr_grid: the grid of learning rates to try. The
            caller supplies this (the harness does NOT
            hardcode any lr).
        n_steps: per-LR training step count.
        seed: CRN seed.
        vocab_size / max_seq_len / batch_size: synthetic
            data shape.

    Returns:
        A ``SweptBaseline`` whose ``best_lr`` is the lr
        in ``lr_grid`` that produced the lowest
        ``terminal loss`` for this arm + seed + n_steps.
    """
    rows: list[SweptBaselineRow] = []
    best_lr = float("nan")
    best_loss = float("inf")
    for lr in lr_grid:
        terminal, _curve = _train_one_lr(
            factory=factory,
            lr=float(lr),
            n_steps=int(n_steps),
            seed=int(seed),
            vocab_size=int(vocab_size),
            max_seq_len=int(max_seq_len),
            batch_size=int(batch_size),
        )
        rows.append(SweptBaselineRow(lr=float(lr), loss=float(terminal)))
        if terminal < best_loss:
            best_loss = float(terminal)
            best_lr = float(lr)
    return SweptBaseline(
        arm_name=str(arm_name),
        rows=tuple(rows),
        best_lr=float(best_lr),
        best_loss=float(best_loss),
    )