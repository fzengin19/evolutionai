"""A2 -- real paired-CRN A/B (candidate vs frozen base), the WINNER-selection
comparison that replaces the random-token ``run_ab_probe``.

For one candidate: dock + freeze + island-train it (the real commit path), then
evaluate on a SET of fixed, held-out CRN batches -- scoring EACH batch through
the frozen base (mask=0, static) AND the grown net (real gate). The paired
per-batch delta (`base_loss - grown_loss`, positive = grown better) feeds
``ab_harness.statistics.paired_bootstrap_ci`` (the sealed pure-lane CI). "Material
improvement" = the CI lower bound clears the material margin -- part 1 of the
three-part winner gate (M-winner). Real corpus + real TrainLoop + real fixed
eval, never random tokens.

CPU-mechanism-testable at a few steps; the real selection runs on the GPU in a
paused window at Phase-2 fidelity.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inject import dock_freeze_island  # noqa: E402
from probe import (  # noqa: E402
    CPU_PROBE_BATCH,
    DATA_DIR,
    TRAIN_BIN_NAME,
    _crn_batch,
    _crn_loss,
    resolve_perf_fast,
)

from evolutionai.config.base_run import BASE_RUN_SPEC, BaseRunSpec  # noqa: E402
from evolutionai.data.corpus import MemmapCorpus  # noqa: E402
from evolutionai.training.grad_guard import NaNGuard  # noqa: E402
from evolutionai.training.loop import TrainLoopImpl  # noqa: E402
from evolutionai.training.losses import CrossEntropyLoss  # noqa: E402
from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory  # noqa: E402

# Pure sealed-lane stats (no evolutionai import inside it).
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.ab_harness.statistics import paired_bootstrap_ci  # noqa: E402


def real_ab(
    candidate, base_net, *, n_train: int, spec: BaseRunSpec = BASE_RUN_SPEC,
    device: str = "cpu", n_eval: int = 8, batch_size: int | None = None,
    crn_seed: int = 0, material_margin: float = 0.01, boot_seed: int = 0,
) -> dict:
    """Train ``candidate``'s island ``n_train`` steps, then A/B it vs the frozen
    base over ``n_eval`` held-out CRN batches. Mutates ``base_net`` in place.

    Same device-derived batch/perf policy as the probe: GPU uses spec.micro_batch
    + fused CE, CPU uses a tiny batch + the plain path (so the A/B is measured in
    the same regime as the calibration sweep, never a mismatched one)."""
    perf_fast = resolve_perf_fast(device, spec)
    if batch_size is None:
        batch_size = int(spec.micro_batch) if device == "cuda" else CPU_PROBE_BATCH
    loss_fn = CrossEntropyLoss()
    island, _ctrl = dock_freeze_island(candidate, base_net, spec)
    optim = SFNorMuonFactory().build(
        base_net, lr=float(spec.lr),
        new_params={id(p) for p in island}, weight_decay=float(spec.weight_decay),
    )
    corpus = MemmapCorpus(DATA_DIR / TRAIN_BIN_NAME, vocab_size=int(spec.vocab_size))
    corpus.set_seq_len(int(spec.seq_len))
    corpus.batch_size = int(batch_size)
    loop = TrainLoopImpl(
        net=base_net, corpus=corpus, optimizer=optim, schedule=None,
        loss_fn=loss_fn, grad_guard=NaNGuard(), device=device,
        island_start_idx=len(base_net.blocks) - 1, perf_fast=perf_fast,
        checkpoint_blocks=False,
    )
    for _ in range(int(n_train)):
        loop.run_segment(steps=1)

    # Held-out paired CRN eval: distinct seeds from the single training-CRN batch.
    deltas: list[float] = []
    for j in range(int(n_eval)):
        cx, cy = _crn_batch(corpus, int(crn_seed) + 10_000 + j, device)
        base_l = _crn_loss(base_net, cx, cy, mask=0.0,      # static reference
                           perf_fast=perf_fast, loss_fn=loss_fn)
        grown_l = _crn_loss(base_net, cx, cy, mask=None,    # real gate
                            perf_fast=perf_fast, loss_fn=loss_fn)
        deltas.append(base_l - grown_l)                    # +ve = grown better

    stats = paired_bootstrap_ci(deltas, seed=int(boot_seed))
    material = bool(stats.ci_low > float(material_margin))
    return {
        "deltas": deltas, "n_eval": int(n_eval),
        "mean_delta": float(stats.mean_delta),
        "ci_low": float(stats.ci_low), "ci_high": float(stats.ci_high),
        "p_value": float(stats.p_value),
        "material_margin": float(material_margin),
        "material_improvement": material,
    }
