"""LR-fusion harness -- CRN-paired arm comparison.

Given two ``OptimizerFactory`` instances + their
respective best-LRs (selected by the swept-LR baseline
runner), ``run_paired_crn`` trains two REAL nets in
parallel under common random numbers -- the same
``seed`` produces byte-identical init AND byte-identical
data order for both arms at every step. The per-step
loss DELTA ``loss_a_i - loss_b_i`` is the paired
observation; the harness feeds the K-long delta array
into ``experiments.ab_harness.statistics.paired_bootstrap_ci``
and forwards the (mean, ci_low, ci_high) into the
verdict dataclass.

CRN pairing (mirrors ``ab_harness`` discipline):
  - For each step index ``i``: ``torch.manual_seed(seed)``
    is called BEFORE constructing each arm's net
    (initial weights match byte-exactly) AND
    ``torch.Generator().manual_seed(seed)`` produces
    the i-th token tensor (data order matches byte-
    exactly across the two arms).
  - The harness NEVER collapses the K-step run to a
    single delta -- the bootstrap needs the K-paired
    observations to produce a meaningful CI. The
    per-step paired delta array is the load-bearing
    payload.

Why ``paired_bootstrap_ci`` from ``ab_harness.statistics``
(not a local re-implementation): the ab_harness unit
test ``test_no_evolutionai_imports_in_statistics`` is
the existing audit that ``statistics.py`` stays
``evolutionai``-free. Reimplementing the bootstrap here
would lose that audit and double the maintenance
surface; the right way is to reuse the existing
primitive.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from evolutionai.core.interfaces.optimizer import OptimizerFactory
from experiments.ab_harness.statistics import paired_bootstrap_ci
from experiments.lr_fusion.baselines import _build_small_net
from experiments.lr_fusion.trajectory import (
    TrajectoryRecorder,
    build_factory_optimizer,
)


# Default bootstrap size. The ab_harness driver uses
# ``DEFAULT_BOOTSTRAP_N = 2000``; we match that for
# consistency (the CI precision is the same across the
# two harnesses).
DEFAULT_BOOTSTRAP_N: int = 2000
DEFAULT_ALPHA: float = 0.05


def _run_one_arm_paired(
    *,
    factory: OptimizerFactory,
    lr: float,
    n_steps: int,
    seed: int,
    vocab_size: int,
    max_seq_len: int,
    batch_size: int,
    recorder: TrajectoryRecorder,
) -> list[float]:
    """Train one arm for ``n_steps`` under CRN (the
    caller seeds ``torch.manual_seed`` BEFORE calling
    this so construction is byte-deterministic). Records
    per-step ``(loss, per_group_attrs)`` into ``recorder``.
    """
    torch.manual_seed(int(seed))
    net = _build_small_net(seed=int(seed))
    optimizer = build_factory_optimizer(
        factory, net=net, lr=float(lr),
    )
    gen = torch.Generator().manual_seed(int(seed))
    losses: list[float] = []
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
        loss_val = float(loss.detach().item())
        losses.append(loss_val)
        recorder.record(
            step_idx=step_idx, loss=loss_val,
            optimizer=optimizer,
        )
    return losses


def run_paired_crn(
    *,
    factory_a: OptimizerFactory,
    lr_a: float,
    factory_b: OptimizerFactory,
    lr_b: float,
    n_steps: int = 20,
    seed: int = 0,
    vocab_size: int = 64,
    max_seq_len: int = 8,
    batch_size: int = 4,
    bootstrap_n: int = DEFAULT_BOOTSTRAP_N,
    alpha: float = DEFAULT_ALPHA,
) -> tuple[list[float], list[float], list[float], tuple]:
    """Run two arms under CRN and return
    ``(losses_a, losses_b, deltas, ci_record)``.

    ``deltas[i] = losses_a[i] - losses_b[i]`` (K-long).
    ``ci_record`` is the ab_harness ``_LocalPairedStats``
    NamedTuple (NOT the production ``PairedStats`` --
    the harness driver converts to ``PairedStats`` if
    it ever needs the public type; for now the local
    form is enough to build the ``LrFusionVerdict``).

    The seed parameter is the single source of CRN
    randomness: ``_run_one_arm_paired`` calls
    ``torch.manual_seed(seed)`` AND seeds the data
    generator with ``seed`` BEFORE constructing the
    arm's net. The same ``seed`` therefore yields
    byte-identical init + byte-identical data for
    BOTH arms at every step.
    """
    recorder_a = TrajectoryRecorder()
    recorder_b = TrajectoryRecorder()
    losses_a = _run_one_arm_paired(
        factory=factory_a, lr=float(lr_a),
        n_steps=int(n_steps), seed=int(seed),
        vocab_size=int(vocab_size), max_seq_len=int(max_seq_len),
        batch_size=int(batch_size),
        recorder=recorder_a,
    )
    losses_b = _run_one_arm_paired(
        factory=factory_b, lr=float(lr_b),
        n_steps=int(n_steps), seed=int(seed),
        vocab_size=int(vocab_size), max_seq_len=int(max_seq_len),
        batch_size=int(batch_size),
        recorder=recorder_b,
    )
    deltas = [losses_a[i] - losses_b[i] for i in range(int(n_steps))]
    ci_record = paired_bootstrap_ci(
        deltas,
        n_resamples=int(bootstrap_n),
        alpha=float(alpha),
        seed=int(seed),
    )
    return losses_a, losses_b, deltas, ci_record, recorder_a, recorder_b