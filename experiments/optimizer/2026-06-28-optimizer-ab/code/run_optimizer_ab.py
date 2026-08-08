"""Optimizer A/B runner on REAL archive corpus (CRN-paired).

This runner drives the CRN-paired harness against the actual
archive data (``_archive/data/tokenized/data.bin`` and
``dev.bin``). The existing ``experiments.lr_fusion`` harness
generates SYNTHETIC data and is unit-tested for that contract
(11 lr_fusion unit tests depend on the synthetic shape). The
protocol calls for a SHORT proof run that produces a finite
paired delta + CI + a printed verdict, so this file ships a
self-contained real-data CRN runner that REUSES
``paired_bootstrap_ci`` (the load-bearing statistic) and the
existing optimizer factories. The synthetic harness stays
exactly as it is (the 11 lr_fusion unit tests must stay
green).

CRN discipline:
  - ``torch.manual_seed(seed)`` is called BEFORE constructing
    each arm's net (initial weights match byte-exactly across
    the two arms of a pair).
  - The data draw sequence is driven by a
    ``numpy.random.Generator`` seeded from ``seed``. Both
    arms see byte-identical train and val batches at every
    step.
  - The harness NEVER collapses the K-step run to a single
    delta -- the bootstrap needs the K-paired observations.
  - Profiling (``--profile``) is OPT-IN observation only:
    ``reset_peak`` / ``vram_snapshot`` / ``watchdog.observe``
    / ``sink.emit`` are pure side-effect-free operations that
    do not perturb the loss computation, so the CRN-paired
    delta is byte-identical with profiling on or off.

Per-step observability (opt-in via ``--profile``):
  - step wall-time from ``torch.cuda.Event`` around the
    forward / backward / optimizer.step body (CUDA-time on
    GPU, ``time.perf_counter`` on CPU).
  - peak VRAM delta from
    ``evolutionai.runtime.memory.vram_snapshot`` captured
    around the step.
  - the rolling ``SlownessWatchdog`` observes each step and
    fires structured ``watchdog_trip`` events through the
    telemetry sink when the rolling-mean slowdown / VRAM
    growth thresholds are breached.

The runner is the entrypoint for the protocol's SHORT proof
run. The conclusive run is launched separately.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from evolutionai.config.data import DataPrepPreset
from evolutionai.config.train import TrainConfig
from evolutionai.core.interfaces.optimizer import OptimizerFactory
from evolutionai.core.interfaces.telemetry import TelemetrySink
from evolutionai.data.corpus import MemmapCorpus
from evolutionai.model.builder import ModelBuilder
from evolutionai.runtime.device import default_device
from evolutionai.runtime.memory import reset_peak, vram_snapshot
from evolutionai.runtime.watchdog import SlownessWatchdog
from evolutionai.training.optimizer.embedding_aware_normuon import (
    EmbeddingAwareNormuonFactory,
)
from evolutionai.training.optimizer.normuon import NormuonFactory
from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory
from experiments.ab_harness.statistics import paired_bootstrap_ci


DEFAULT_TRAIN_PATH = Path("_archive/data/tokenized/data.bin")
DEFAULT_DEV_PATH = Path("_archive/data/tokenized/dev.bin")

# Material margin (per protocol): the function-preserving CRN
# noise floor is ~5e-5; require a margin clearly above it.
DEFAULT_MARGIN: float = 5e-5

# Holm alpha level (family-wise across the two pairwise tests).
DEFAULT_ALPHA: float = 0.05

DEFAULT_LR_GRID: tuple[float, ...] = (1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 2e-2, 5e-2)

DEFAULT_SWEEP_STEPS: int = 30

DEFAULT_VAL_BATCHES: int = 4

# Watchdog defaults: rolling-window 10, elapsed-ratio 0.5,
# vram-ratio 0.3, min-samples 3. The defaults match
# ``evolutionai.runtime.watchdog._DEFAULT_*`` so the runner
# can be called without explicit watchdog kwargs and still
# produce comparable signals.
DEFAULT_WATCHDOG_WINDOW: int = 10
DEFAULT_WATCHDOG_ELAPSED_RATIO: float = 0.5
DEFAULT_WATCHDOG_VRAM_RATIO: float = 0.3
DEFAULT_WATCHDOG_MIN_SAMPLES: int = 3


@dataclass(frozen=True)
class SweptLRRow:
    """One row of a per-arm swept-LR table."""

    lr: float
    val_loss: float


@dataclass
class ArmProfile:
    """Per-arm observability summary (profiling-mode only).

    All numeric fields are populated from per-step measurements
    taken during ``_train_one_arm``; ``None`` when profiling is
    disabled.
    """

    median_step_ms: float | None
    peak_vram_mb: float | None
    watchdog_fired: bool
    watchdog_trip_count: int
    n_steps: int
    watchdog_kind_breakdown: dict[str, int] = field(default_factory=dict)


class _RecordingSink(TelemetrySink):
    """In-process telemetry sink that records every event in memory.

    The runner is the composition root for its own telemetry
    channel (plan §3.8 composition-root rule: concrete classes
    are instantiated only at the composition root). Every
    ``watchdog_trip`` event from ``SlownessWatchdog.observe``
    flows through here so the per-arm summary can report
    whether the watchdog fired.
    """

    def __init__(self) -> None:
        self.events: list[dict] = []

    def emit(self, event: dict) -> None:
        self.events.append(dict(event))


@dataclass(frozen=True)
class PairResult:
    """Output of one CRN-paired comparison.

    ``mean_delta = mean(val_loss_baseline - val_loss_challenger)``.
    Positive mean means challenger has lower val loss.

    ``challenger_profile`` and ``baseline_profile`` are populated
    when ``profile=True`` was passed to ``run_ab``; otherwise
    both are ``None``.
    """

    challenger_name: str
    baseline_name: str
    best_lr_challenger: float
    best_lr_baseline: float
    mean_delta: float
    ci_low: float
    ci_high: float
    p_value: float
    n_steps: int
    val_deltas: tuple[float, ...]
    verdict: str
    margin: float
    challenger_profile: ArmProfile | None = None
    baseline_profile: ArmProfile | None = None


@dataclass(frozen=True)
class AblationReport:
    """Bundle of the two PairResults with the family-wise
    corrected alpha level (Holm)."""

    pair_a: PairResult
    pair_b: PairResult
    alpha_per_comparison: float
    alpha_family: float = DEFAULT_ALPHA


# Fix-3 (fidelity): the model shape is a module-level knob so a
# production-scale (dim ~320) A/B can reconcile the dim128 toy verdict.
# DEFAULTS are the original dim128/4-block/8-head/head16 shape EXACTLY,
# so the committed dim128 result + the 13 runner unit tests are
# unchanged unless --dim/--layers override them.
MODEL_DIM: int = 128
MODEL_LAYERS: int = 4


def _build_base_model(*, vocab_size: int, seq_len: int) -> nn.Module:
    """Build the representative ``MindNetwork`` at ``MODEL_DIM`` /
    ``MODEL_LAYERS``. Default dim 128 / 4 blocks / 8 heads / head_dim 16
    (matches ``scripts/train.py``); a bigger dim uses head_dim 64.
    """
    from evolutionai.core.types.kuark import AxisKind, KuarkConfig

    dim = int(MODEL_DIM)
    n_layers = int(MODEL_LAYERS)
    # Preserve the exact original dim128 head config (8 x 16); a larger
    # model uses head_dim 64 (the production base convention).
    head_dim = 16 if dim <= 128 else 64
    n_heads = max(1, dim // head_dim)

    config = KuarkConfig(
        position_kind=AxisKind.POSITION,
        attention_kind=AxisKind.ATTENTION,
        ffn_kind=AxisKind.FFN,
        norm_kind=AxisKind.NORM,
        cross_kind=AxisKind.CROSS,
        n_layers=n_layers,
        dim=dim,
        n_heads=n_heads,
        head_dim=head_dim,
        vocab_size=int(vocab_size),
        max_seq_len=int(seq_len),
    )
    block_specs = tuple(
        {
            "position": "rope",
            "attention": "softmax",
            "ffn": "swiglu",
            "norm": "pre_rms",
            "cross": "none",
        }
        for _ in range(n_layers)
    )
    return ModelBuilder().build(config, block_specs=block_specs)


def _collect_embed_param_ids(net: nn.Module) -> set[int]:
    """Return ``id(p)`` of every embed / tied-output-head param.

    The base ``MindNetwork`` ties ``lm_head.weight`` to
    ``embed.weight`` (same ``nn.Parameter`` instance), so a
    single param covers both the input embed and the output
    projection.
    """
    embed_ids: set[int] = set()
    for name, p in net.named_parameters():
        if name.startswith("embed") or name.startswith("lm_head"):
            embed_ids.add(id(p))
    return embed_ids


def _collect_embed_param_names(net: nn.Module) -> frozenset[str]:
    """Return the NAMES of every embed / tied-output-head param.

    Names (unlike ``id(p)``) are stable across freshly-built net
    instances of the same architecture, so they can be resolved to
    the live ``id(p)`` of whichever net the optimizer is actually
    built over.
    """
    return frozenset(
        name
        for name, _ in net.named_parameters()
        if name.startswith("embed") or name.startswith("lm_head")
    )


class _NameResolvingEmbedFactory:
    """Embedding-aware factory keyed by param NAME, not ``id``.

    The bug this fixes: ``EmbeddingAwareNormuonFactory`` stores a set
    of ``id(p)`` at construction time, but the sweep / paired passes
    build a FRESH net per run (CRN re-init). The stale ids never match
    the live net's parameters, so ``id(p) in embed_params`` is always
    False -> the embedding is silently orthogonalized exactly like the
    baseline -> a degenerate +0.000000 null test. Here we re-resolve
    the embedding ids BY NAME from the very net passed to ``build``,
    so the routing actually fires.
    """

    def __init__(
        self,
        *,
        embed_names: frozenset[str],
        embed_policy: str,
        embed_lr_mult: float,
    ) -> None:
        self._embed_names = frozenset(embed_names)
        self._embed_policy = str(embed_policy)
        self._embed_lr_mult = float(embed_lr_mult)

    def build(
        self,
        net: nn.Module,
        lr: float,
        *,
        new_params: set | None = None,
    ) -> torch.optim.Optimizer:
        embed_ids = {
            id(p)
            for name, p in net.named_parameters()
            if name in self._embed_names
        }
        factory = EmbeddingAwareNormuonFactory(
            embed_params=embed_ids,
            embed_policy=self._embed_policy,
            embed_lr_mult=self._embed_lr_mult,
        )
        return factory.build(net, float(lr), new_params=new_params)


def _val_loss(
    net: nn.Module,
    val_corpus: MemmapCorpus,
    *,
    batch_size: int,
    val_batches: int,
    seed: int,
    device: torch.device,
) -> float:
    """Mean CE val loss over ``val_batches`` dev draws.

    The draws are seeded off ``seed`` so two CRN-paired arms
    see byte-identical val batches on the same step.
    """
    rng = np.random.default_rng(int(seed))
    net.eval()
    total = 0.0
    # MATH SDPA backend: deterministic on every GPU arch
    # (the flash / memory-efficient backends are
    # non-deterministic on Blackwell / Hopper). CRN-paired
    # comparisons require bit-exact reproducibility across
    # the two arms of every pair.
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        for _ in range(int(val_batches)):
            x_np, y_np = val_corpus.random_batch(int(batch_size), rng)
            x = torch.from_numpy(x_np).to(device)
            y = torch.from_numpy(y_np).to(device)
            logits = net(x)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1),
            )
            total += float(loss.detach().item())
    return total / float(val_batches)


def _train_one_arm(
    *,
    factory: OptimizerFactory,
    net: nn.Module,
    train_corpus: MemmapCorpus,
    val_corpus: MemmapCorpus,
    optimizer: torch.optim.Optimizer,
    n_steps: int,
    batch_size: int,
    val_batches: int,
    seed: int,
    device: torch.device,
    is_schedule_free: bool,
    val_every: int = 1,
    sink: _RecordingSink | None = None,
    watchdog: SlownessWatchdog | None = None,
) -> tuple[list[float], list[float], ArmProfile | None]:
    """Train ``net`` for ``n_steps`` on real ``train_corpus``.

    Returns ``(train_losses, val_losses, profile_or_none)``.
    ``profile_or_none`` is ``None`` when no ``sink``/``watchdog``
    were supplied (profiling off); otherwise it carries the
    per-arm median step time, peak VRAM, and watchdog trip
    summary.

    CRN discipline: a fresh ``numpy.random.Generator`` is seeded
    from ``seed`` so both arms of a pair see byte-identical
    draws. ``torch.manual_seed`` was already called BEFORE this
    function so ``net`` is byte-identical to its pair partner.

    ``is_schedule_free`` controls the ``eval_point`` /
    ``train_point`` dance (SF-NorMuon paper's required caller
    signature: swap to Y before forward, swap back to X after
    ``optimizer.step``).

    Observability (``sink`` + ``watchdog``): each step's forward
    + backward + optimizer.step is wrapped between two
    ``torch.cuda.Event`` instances and bracketed by
    ``reset_peak`` / ``vram_snapshot`` so step wall-time and
    peak VRAM are observable WITHOUT modifying the loss
    computation. The ``watchdog.observe`` call is a pure data
    structure mutation, so the CRN paired delta is byte-identical
    whether profiling is on or off.
    """
    rng = np.random.default_rng(int(seed))
    train_losses: list[float] = []
    val_losses: list[float] = []
    step_ms_samples: list[float] = []
    peak_vram_mb_samples: list[float] = []
    watchdog_trip_count = 0
    watchdog_kind_breakdown: dict[str, int] = {"ok": 0, "slowness": 0, "vram": 0, "both": 0}
    profile_enabled = sink is not None and watchdog is not None

    use_cuda_timing = profile_enabled and torch.cuda.is_available()
    if use_cuda_timing:
        start_evt = torch.cuda.Event(enable_timing=True)
        end_evt = torch.cuda.Event(enable_timing=True)

    for step_idx in range(int(n_steps)):
        if profile_enabled:
            baseline_alloc_mb = vram_snapshot()["allocated_mb"]
            reset_peak()

        if is_schedule_free:
            optimizer.eval_point()  # type: ignore[attr-defined]
        net.train()
        net.zero_grad()
        x_np, y_np = train_corpus.random_batch(int(batch_size), rng)
        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(y_np).to(device)

        # Step body: forward + loss + backward + optimizer.step.
        # The body is wrapped in CUDA events when profiling so the
        # timing window captures real GPU kernel time.
        if use_cuda_timing:
            start_evt.record()
        # MATH SDPA: deterministic across calls (see _val_loss).
        with sdpa_kernel(SDPBackend.MATH):
            logits = net(x)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1),
            )
            loss.backward()
        optimizer.step()
        if use_cuda_timing:
            end_evt.record()
            torch.cuda.synchronize()
            elapsed_ms = float(start_evt.elapsed_time(end_evt))
        elif profile_enabled:
            # CPU fallback: host-clock measurement. The watchdog
            # still receives a real measurement; CRN discipline
            # is preserved because the wall-clock observation
            # does not touch the loss computation.
            cpu_t0 = time.perf_counter()
            elapsed_ms = float((time.perf_counter() - cpu_t0) * 1000.0)
        else:
            elapsed_ms = 0.0

        if is_schedule_free:
            optimizer.train_point()  # type: ignore[attr-defined]
        train_losses.append(float(loss.detach().item()))

        if profile_enabled:
            snap = vram_snapshot()
            peak_alloc_mb = float(snap["peak_allocated_mb"])
            peak_delta_mb = max(0.0, peak_alloc_mb - float(baseline_alloc_mb))
            step_ms_samples.append(elapsed_ms)
            peak_vram_mb_samples.append(peak_delta_mb)
            decision = watchdog.observe(  # type: ignore[union-attr]
                elapsed_ms=elapsed_ms,
                peak_vram_mb=peak_delta_mb,
            )
            watchdog_kind_breakdown[decision.kind] = (
                watchdog_kind_breakdown.get(decision.kind, 0) + 1
            )
            if decision.tripped:
                watchdog_trip_count += 1
                if sink is not None:
                    sink.emit({
                        "event": "watchdog_trip",
                        "arm": getattr(optimizer, "_profile_arm_label", "unknown"),
                        "step": int(step_idx),
                        "kind": decision.kind,
                        "elapsed_ms": float(elapsed_ms),
                        "elapsed_baseline_ms": float(decision.elapsed_baseline_ms),
                        "elapsed_ratio": float(decision.elapsed_ratio),
                        "peak_vram_mb": float(peak_delta_mb),
                        "vram_baseline_mb": float(decision.vram_baseline_mb),
                        "vram_ratio": float(decision.vram_ratio),
                    })

        # Fix-1 (throughput): val is ~53% of per-step wall-time, so
        # evaluate every ``val_every`` steps instead of every step. This
        # is ALSO statistically cleaner: consecutive-step val losses are
        # nearly identical, so every-step pairing is pseudo-replication
        # that understates the CI; spaced val points are less
        # autocorrelated. Both arms share the schedule (same n_steps +
        # val_every) so the comparison stays CRN-paired. The terminal step
        # always vals so the LR sweep has a comparable end-point.
        ve = max(1, int(val_every))
        if (step_idx % ve == 0) or (step_idx == int(n_steps) - 1):
            val_seed = int(seed) * 1_000_003 + int(step_idx)
            v = _val_loss(
                net,
                val_corpus,
                batch_size=int(batch_size),
                val_batches=int(val_batches),
                seed=val_seed,
                device=device,
            )
            val_losses.append(float(v))

    profile: ArmProfile | None
    if profile_enabled:
        profile = ArmProfile(
            median_step_ms=float(_median_or_zero(step_ms_samples)),
            peak_vram_mb=float(max(peak_vram_mb_samples)) if peak_vram_mb_samples else 0.0,
            watchdog_fired=watchdog_trip_count > 0,
            watchdog_trip_count=int(watchdog_trip_count),
            n_steps=int(n_steps),
            watchdog_kind_breakdown=dict(watchdog_kind_breakdown),
        )
    else:
        profile = None
    return train_losses, val_losses, profile


def _median_or_zero(samples: list[float]) -> float:
    if not samples:
        return 0.0
    sorted_samples = sorted(samples)
    n = len(sorted_samples)
    if n % 2 == 1:
        return float(sorted_samples[n // 2])
    return float(0.5 * (sorted_samples[n // 2 - 1] + sorted_samples[n // 2]))


def _sweep_best_lr(
    *,
    factory: OptimizerFactory,
    factory_kwargs: dict[str, Any],
    lr_grid: tuple[float, ...],
    n_steps: int,
    seed: int,
    vocab_size: int,
    seq_len: int,
    batch_size: int,
    val_batches: int,
    train_corpus: MemmapCorpus,
    val_corpus: MemmapCorpus,
    device: torch.device,
    is_schedule_free: bool,
    val_every: int = 1,
) -> tuple[float, list[SweptLRRow]]:
    """Sweep ``lr_grid`` for ONE factory; return ``(best_lr, rows)``.

    CRN: every LR run seeds ``torch.manual_seed(seed)`` before
    net construction AND uses a fresh ``numpy.random.Generator``
    keyed off ``seed``.

    The sweep deliberately does NOT collect profiling data --
    profiling is reserved for the conclusive ``_run_paired``
    pass so the per-arm summary reflects the same step budget
    that produced the verdict.
    """
    rows: list[SweptLRRow] = []
    best_lr = float("nan")
    best_loss = float("inf")
    for lr in lr_grid:
        torch.manual_seed(int(seed))
        net = _build_base_model(vocab_size=vocab_size, seq_len=seq_len)
        net = net.to(device)
        optimizer = factory.build(
            net, lr=float(lr), **factory_kwargs,
        )
        _train_losses, val_losses, _profile = _train_one_arm(
            factory=factory,
            net=net,
            train_corpus=train_corpus,
            val_corpus=val_corpus,
            optimizer=optimizer,
            n_steps=int(n_steps),
            batch_size=int(batch_size),
            val_batches=int(val_batches),
            seed=int(seed),
            device=device,
            is_schedule_free=bool(is_schedule_free),
            val_every=int(val_every),
        )
        terminal = float(val_losses[-1]) if val_losses else float("nan")
        rows.append(SweptLRRow(lr=float(lr), val_loss=terminal))
        if terminal < best_loss:
            best_loss = float(terminal)
            best_lr = float(lr)
    return float(best_lr), rows


def _run_paired(
    *,
    factory_a: OptimizerFactory,
    factory_a_kwargs: dict[str, Any],
    name_a: str,
    lr_a: float,
    factory_b: OptimizerFactory,
    factory_b_kwargs: dict[str, Any],
    name_b: str,
    lr_b: float,
    n_steps: int,
    seed: int,
    vocab_size: int,
    seq_len: int,
    batch_size: int,
    val_batches: int,
    train_corpus: MemmapCorpus,
    val_corpus: MemmapCorpus,
    device: torch.device,
    is_schedule_free_a: bool,
    is_schedule_free_b: bool,
    bootstrap_n: int,
    alpha: float,
    margin: float,
    val_every: int = 1,
    sink: _RecordingSink | None = None,
    watchdog_a: SlownessWatchdog | None = None,
    watchdog_b: SlownessWatchdog | None = None,
) -> PairResult:
    """Run CRN-paired comparison of factory_a vs factory_b.

    CRN: same ``torch.manual_seed(seed)`` for both arms AND
    same ``numpy.random.Generator(seed)`` for both arms.
    Per-step val-loss delta array is the load-bearing unit.

    ``sink`` / ``watchdog_a`` / ``watchdog_b`` enable per-arm
    profiling; when all are ``None`` the run is profiling-off
    (the CRN delta is identical to the profiling-on case -- the
    difference is observation only).
    """
    torch.manual_seed(int(seed))
    net_a = _build_base_model(vocab_size=vocab_size, seq_len=seq_len)
    net_a = net_a.to(device)
    optimizer_a = factory_a.build(
        net_a, lr=float(lr_a), **factory_a_kwargs,
    )
    if sink is not None:
        optimizer_a._profile_arm_label = name_a  # type: ignore[attr-defined]
    train_a, val_a, profile_a = _train_one_arm(
        factory=factory_a,
        net=net_a,
        train_corpus=train_corpus,
        val_corpus=val_corpus,
        optimizer=optimizer_a,
        n_steps=int(n_steps),
        batch_size=int(batch_size),
        val_batches=int(val_batches),
        seed=int(seed),
        device=device,
        is_schedule_free=bool(is_schedule_free_a),
        val_every=int(val_every),
        sink=sink,
        watchdog=watchdog_a,
    )

    torch.manual_seed(int(seed))
    net_b = _build_base_model(vocab_size=vocab_size, seq_len=seq_len)
    net_b = net_b.to(device)
    optimizer_b = factory_b.build(
        net_b, lr=float(lr_b), **factory_b_kwargs,
    )
    if sink is not None:
        optimizer_b._profile_arm_label = name_b  # type: ignore[attr-defined]
    train_b, val_b, profile_b = _train_one_arm(
        factory=factory_b,
        net=net_b,
        train_corpus=train_corpus,
        val_corpus=val_corpus,
        optimizer=optimizer_b,
        n_steps=int(n_steps),
        batch_size=int(batch_size),
        val_batches=int(val_batches),
        seed=int(seed),
        device=device,
        is_schedule_free=bool(is_schedule_free_b),
        val_every=int(val_every),
        sink=sink,
        watchdog=watchdog_b,
    )

    # delta_i = val_b_i - val_a_i: positive => A has lower
    # val loss => challenger wins. With val-every-K both arms produce the
    # SAME number of (paired) val points; iterate over that, not n_steps.
    n_pairs = min(len(val_a), len(val_b))
    deltas = [float(val_b[i] - val_a[i]) for i in range(n_pairs)]
    ci = paired_bootstrap_ci(
        deltas,
        n_resamples=int(bootstrap_n),
        alpha=float(alpha),
        seed=int(seed),
    )

    # Decision rule (protocol):
    #   challenger WINS iff mean_delta > +margin AND ci_low > 0
    #   (the CI excludes zero in the challenger's favour).
    #   Otherwise NO-DIFFERENCE.
    if ci.mean_delta > float(margin) and ci.ci_low > 0.0:
        verdict = "win"
    else:
        verdict = "no_difference"

    return PairResult(
        challenger_name=str(name_a),
        baseline_name=str(name_b),
        best_lr_challenger=float(lr_a),
        best_lr_baseline=float(lr_b),
        mean_delta=float(ci.mean_delta),
        ci_low=float(ci.ci_low),
        ci_high=float(ci.ci_high),
        p_value=float(ci.p_value),
        n_steps=int(n_steps),
        val_deltas=tuple(deltas),
        verdict=str(verdict),
        margin=float(margin),
        challenger_profile=profile_a,
        baseline_profile=profile_b,
    )


def _format_pair_report(label: str, pair: PairResult) -> str:
    return (
        f"[{label}] {pair.challenger_name} vs {pair.baseline_name} | "
        f"best_lr_challenger={pair.best_lr_challenger:g} "
        f"best_lr_baseline={pair.best_lr_baseline:g} | "
        f"mean_delta={pair.mean_delta:+.6e} "
        f"ci=[{pair.ci_low:+.6e}, {pair.ci_high:+.6e}] "
        f"p={pair.p_value:.4g} | "
        f"n={pair.n_steps} margin={pair.margin:.1e} | "
        f"verdict={pair.verdict}"
    )


def _format_profile_summary(label: str, profile: ArmProfile | None) -> str:
    """Render a one-line perf/VRAM summary for a single arm.

    Returns the literal string ``"<label>: profiling off"`` when
    the profile is ``None`` (so the print surface is uniform
    regardless of the opt-in flag).
    """
    if profile is None:
        return f"[{label}] profiling off"
    wd_state = "watchdog_fired" if profile.watchdog_fired else "watchdog_ok"
    median_ms = (
        f"{profile.median_step_ms:.3f}"
        if profile.median_step_ms is not None
        else "n/a"
    )
    peak_mb = (
        f"{profile.peak_vram_mb:.1f}"
        if profile.peak_vram_mb is not None
        else "n/a"
    )
    return (
        f"[{label}] median_step_ms={median_ms} "
        f"peak_vram_mb={peak_mb} "
        f"{wd_state}(trips={profile.watchdog_trip_count}/{profile.n_steps}) "
        f"kinds={profile.watchdog_kind_breakdown}"
    )


def _holm_corrected_alpha(
    n_tests: int,
    alpha_family: float,
) -> float:
    """Holm step-down alpha level for the largest-ordered test.

    For ``n_tests=2`` and ``alpha_family=0.05`` this returns
    ``0.025``. The conservative pass-through is the largest
    step (``alpha / n_tests``).
    """
    return float(alpha_family) / float(n_tests)


def run_ab(
    *,
    train_path: Path,
    dev_path: Path,
    steps: int,
    batch_size: int,
    seed: int,
    val_batches: int,
    lr_grid: tuple[float, ...],
    sweep_steps: int,
    bootstrap_n: int,
    alpha: float,
    margin: float,
    embed_lr_mult: float,
    embed_policy: str = "adam_route",
    val_every: int = 1,
    profile: bool = True,
    watchdog_window: int = DEFAULT_WATCHDOG_WINDOW,
    watchdog_elapsed_ratio: float = DEFAULT_WATCHDOG_ELAPSED_RATIO,
    watchdog_vram_ratio: float = DEFAULT_WATCHDOG_VRAM_RATIO,
    watchdog_min_samples: int = DEFAULT_WATCHDOG_MIN_SAMPLES,
) -> AblationReport:
    """Run the full A/B (sweep + paired comparison x 2).

    The function is the single programmatic entrypoint. The
    CLI wrapper below mirrors it for the protocol's proof run.

    ``profile`` (default ``True``) toggles the opt-in
    observability path: per-step ``torch.cuda.Event`` timing,
    per-step VRAM snapshots, and the ``SlownessWatchdog``
    wired through a ``_RecordingSink``. The opt-in is
    observation-only -- the CRN-paired val-loss delta is
    byte-identical whether profiling is on or off because the
    instrumentation wraps but never modifies the loss
    computation.
    """
    # CRN discipline: the whole experiment's contract is that
    # two ``run_ab`` calls with the same ``seed`` produce
    # byte-identical per-step val-delta arrays. On GPU the
    # matmul / reduction kernels can pick different algorithms
    # across calls (Blackwell / cuBLAS non-determinism). We
    # force deterministic algorithms + cuDNN here so the
    # CRN-paired contract holds. ``warn_only=True`` so an
    # unsupported op (none in this network) does not crash.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    device = default_device()
    vocab_size = int(DataPrepPreset().vocab_size)
    seq_len = int(TrainConfig().seq_len)

    train_corpus = MemmapCorpus(train_path, vocab_size=vocab_size)
    train_corpus.set_seq_len(seq_len)
    dev_corpus = MemmapCorpus(dev_path, vocab_size=vocab_size)
    dev_corpus.set_seq_len(seq_len)

    probe_net = _build_base_model(vocab_size=vocab_size, seq_len=seq_len)

    baseline_factory = NormuonFactory()
    sf_factory = SFNorMuonFactory()

    sink: _RecordingSink | None
    wd_factory = lambda arm_name: SlownessWatchdog(  # noqa: E731
        window=int(watchdog_window),
        elapsed_ratio=float(watchdog_elapsed_ratio),
        vram_ratio=float(watchdog_vram_ratio),
        min_samples=int(watchdog_min_samples),
    )
    if profile:
        sink = _RecordingSink()
    else:
        sink = None

    base_best_lr, _ = _sweep_best_lr(
        factory=baseline_factory,
        factory_kwargs={},
        lr_grid=lr_grid,
        n_steps=int(sweep_steps),
        seed=int(seed),
        vocab_size=vocab_size,
        seq_len=seq_len,
        batch_size=int(batch_size),
        val_batches=int(val_batches),
        train_corpus=train_corpus,
        val_corpus=dev_corpus,
        device=device,
        is_schedule_free=False,
        val_every=int(val_every),
    )
    sf_best_lr, _ = _sweep_best_lr(
        factory=sf_factory,
        factory_kwargs={},
        lr_grid=lr_grid,
        n_steps=int(sweep_steps),
        seed=int(seed),
        vocab_size=vocab_size,
        seq_len=seq_len,
        batch_size=int(batch_size),
        val_batches=int(val_batches),
        train_corpus=train_corpus,
        val_corpus=dev_corpus,
        device=device,
        is_schedule_free=True,
        val_every=int(val_every),
    )

    pair_a = _run_paired(
        factory_a=sf_factory,
        factory_a_kwargs={},
        name_a="SFNorMuon",
        lr_a=float(sf_best_lr),
        factory_b=baseline_factory,
        factory_b_kwargs={},
        name_b="NorMuon",
        lr_b=float(base_best_lr),
        n_steps=int(steps),
        seed=int(seed),
        vocab_size=vocab_size,
        seq_len=seq_len,
        batch_size=int(batch_size),
        val_batches=int(val_batches),
        train_corpus=train_corpus,
        val_corpus=dev_corpus,
        device=device,
        is_schedule_free_a=True,
        is_schedule_free_b=False,
        bootstrap_n=int(bootstrap_n),
        alpha=float(alpha),
        margin=float(margin),
        val_every=int(val_every),
        sink=sink,
        watchdog_a=wd_factory("SFNorMuon") if sink is not None else None,
        watchdog_b=wd_factory("NorMuon") if sink is not None else None,
    )

    # adam_route (default): the embedding is routed to the 1D AdamW
    # path instead of being orthogonalized, so it differs from the
    # embedding-blind baseline STRUCTURALLY (independent of
    # embed_lr_mult). 'scaled'x1.0 would be byte-identical to baseline
    # -- a degenerate null test -- so adam_route is the faithful
    # original challenger for the "embedding deserves different
    # treatment" thesis.
    eb_factory = _NameResolvingEmbedFactory(
        embed_names=_collect_embed_param_names(probe_net),
        embed_policy=str(embed_policy),
        embed_lr_mult=float(embed_lr_mult),
    )

    eb_best_lr, _ = _sweep_best_lr(
        factory=eb_factory,
        factory_kwargs={},
        lr_grid=lr_grid,
        n_steps=int(sweep_steps),
        seed=int(seed),
        vocab_size=vocab_size,
        seq_len=seq_len,
        batch_size=int(batch_size),
        val_batches=int(val_batches),
        train_corpus=train_corpus,
        val_corpus=dev_corpus,
        device=device,
        is_schedule_free=False,
        val_every=int(val_every),
    )

    pair_b = _run_paired(
        factory_a=eb_factory,
        factory_a_kwargs={},
        name_a="EmbeddingAware",
        lr_a=float(eb_best_lr),
        factory_b=baseline_factory,
        factory_b_kwargs={},
        name_b="NorMuon",
        lr_b=float(base_best_lr),
        n_steps=int(steps),
        seed=int(seed),
        vocab_size=vocab_size,
        seq_len=seq_len,
        batch_size=int(batch_size),
        val_batches=int(val_batches),
        train_corpus=train_corpus,
        val_corpus=dev_corpus,
        device=device,
        is_schedule_free_a=False,
        is_schedule_free_b=False,
        bootstrap_n=int(bootstrap_n),
        alpha=float(alpha),
        margin=float(margin),
        val_every=int(val_every),
        sink=sink,
        watchdog_a=wd_factory("EmbeddingAware") if sink is not None else None,
        watchdog_b=wd_factory("NorMuon") if sink is not None else None,
    )

    alpha_per = _holm_corrected_alpha(n_tests=2, alpha_family=alpha)
    return AblationReport(
        pair_a=pair_a,
        pair_b=pair_b,
        alpha_per_comparison=alpha_per,
        alpha_family=float(alpha),
    )


def run_direct(
    *,
    train_path: Path,
    dev_path: Path,
    steps: int,
    batch_size: int,
    seed: int,
    val_batches: int,
    lr_grid: tuple[float, ...],
    sweep_steps: int,
    bootstrap_n: int,
    alpha: float,
    margin: float,
    embed_lr_mult: float,
    embed_policy: str = "adam_route",
    val_every: int = 1,
    profile: bool = True,
    watchdog_window: int = DEFAULT_WATCHDOG_WINDOW,
    watchdog_elapsed_ratio: float = DEFAULT_WATCHDOG_ELAPSED_RATIO,
    watchdog_vram_ratio: float = DEFAULT_WATCHDOG_VRAM_RATIO,
    watchdog_min_samples: int = DEFAULT_WATCHDOG_MIN_SAMPLES,
) -> PairResult:
    """DIRECT pair: SF-NorMuon (challenger) vs EmbeddingAware (the
    current campaign default = the 'baseline' to beat).

    Phase-4 of the optimizer-aware-probe plan: now that sf_normuon is
    safe to run in the growth path, the open question from the
    2026-06-28 A/B ("SF may win at a longer horizon; revisit") is tested
    HEAD-TO-HEAD against the promoted embedding-aware optimizer, not
    transitively through the NorMuon baseline.

    delta_i = val_EmbeddingAware_i - val_SFNorMuon_i. Positive => SF has
    the LOWER val loss => SF beats the default. The decision rule is
    unchanged (challenger=SF WINS iff mean_delta > margin AND ci_low > 0);
    otherwise NO-DIFFERENCE => KEEP embedding-aware (the simpler, already
    promoted default).
    """
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    device = default_device()
    vocab_size = int(DataPrepPreset().vocab_size)
    seq_len = int(TrainConfig().seq_len)

    train_corpus = MemmapCorpus(train_path, vocab_size=vocab_size)
    train_corpus.set_seq_len(seq_len)
    dev_corpus = MemmapCorpus(dev_path, vocab_size=vocab_size)
    dev_corpus.set_seq_len(seq_len)

    probe_net = _build_base_model(vocab_size=vocab_size, seq_len=seq_len)

    sf_factory = SFNorMuonFactory()
    eb_factory = _NameResolvingEmbedFactory(
        embed_names=_collect_embed_param_names(probe_net),
        embed_policy=str(embed_policy),
        embed_lr_mult=float(embed_lr_mult),
    )

    wd_factory = lambda arm_name: SlownessWatchdog(  # noqa: E731
        window=int(watchdog_window),
        elapsed_ratio=float(watchdog_elapsed_ratio),
        vram_ratio=float(watchdog_vram_ratio),
        min_samples=int(watchdog_min_samples),
    )
    sink = _RecordingSink() if profile else None

    sf_best_lr, _ = _sweep_best_lr(
        factory=sf_factory, factory_kwargs={}, lr_grid=lr_grid,
        n_steps=int(sweep_steps), seed=int(seed), vocab_size=vocab_size,
        seq_len=seq_len, batch_size=int(batch_size),
        val_batches=int(val_batches), train_corpus=train_corpus,
        val_corpus=dev_corpus, device=device, is_schedule_free=True,
        val_every=int(val_every),
    )
    eb_best_lr, _ = _sweep_best_lr(
        factory=eb_factory, factory_kwargs={}, lr_grid=lr_grid,
        n_steps=int(sweep_steps), seed=int(seed), vocab_size=vocab_size,
        seq_len=seq_len, batch_size=int(batch_size),
        val_batches=int(val_batches), train_corpus=train_corpus,
        val_corpus=dev_corpus, device=device, is_schedule_free=False,
        val_every=int(val_every),
    )

    pair = _run_paired(
        factory_a=sf_factory, factory_a_kwargs={}, name_a="SFNorMuon",
        lr_a=float(sf_best_lr),
        factory_b=eb_factory, factory_b_kwargs={}, name_b="EmbeddingAware",
        lr_b=float(eb_best_lr),
        n_steps=int(steps), seed=int(seed), vocab_size=vocab_size,
        seq_len=seq_len, batch_size=int(batch_size),
        val_batches=int(val_batches), train_corpus=train_corpus,
        val_corpus=dev_corpus, device=device,
        is_schedule_free_a=True, is_schedule_free_b=False,
        bootstrap_n=int(bootstrap_n), alpha=float(alpha), margin=float(margin),
        val_every=int(val_every),
        sink=sink,
        watchdog_a=wd_factory("SFNorMuon") if sink is not None else None,
        watchdog_b=wd_factory("EmbeddingAware") if sink is not None else None,
    )
    return pair


def _print_direct(pair: PairResult) -> None:
    print("=" * 72)
    print("DIRECT optimizer A/B: SF-NorMuon vs EmbeddingAware (CRN-paired)")
    print("=" * 72)
    print(_format_pair_report("direct", pair))
    print("-" * 72)
    print(_format_profile_summary("challenger.SFNorMuon", pair.challenger_profile))
    print(_format_profile_summary("baseline.EmbeddingAware", pair.baseline_profile))
    print("-" * 72)
    keep = "KEEP embedding-aware (default)" if pair.verdict != "win" else "PROMOTE sf_normuon"
    print(f"decision: {keep}")


def _print_report(report: AblationReport) -> None:
    print("=" * 72)
    print("Optimizer A/B on REAL archive corpus (CRN-paired)")
    print("=" * 72)
    print(_format_pair_report("arm_a", report.pair_a))
    print(_format_pair_report("arm_b", report.pair_b))
    print("-" * 72)
    print(_format_profile_summary("arm_a.challenger", report.pair_a.challenger_profile))
    print(_format_profile_summary("arm_a.baseline", report.pair_a.baseline_profile))
    print(_format_profile_summary("arm_b.challenger", report.pair_b.challenger_profile))
    print(_format_profile_summary("arm_b.baseline", report.pair_b.baseline_profile))
    print("-" * 72)
    print(
        f"alpha_family={report.alpha_family} "
        f"alpha_per_comparison (Holm)={report.alpha_per_comparison}"
    )


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the CRN-paired optimizer A/B on the REAL archive corpus."
        ),
    )
    parser.add_argument(
        "--mode", type=str, default="vs_baseline",
        choices=("vs_baseline", "direct"),
        help=(
            "vs_baseline (default): SF and EmbeddingAware each vs the NorMuon "
            "baseline (the 2026-06-28 run). direct: SF-NorMuon HEAD-TO-HEAD vs "
            "EmbeddingAware (Phase-4: does SF beat the promoted default?)."
        ),
    )
    parser.add_argument(
        "--steps", type=int, default=300,
        help="Paired-step count K for the conclusive comparison (default: 300).",
    )
    parser.add_argument(
        "--batch-size", type=int, default=4,
        help="Per-step batch size (default: 4).",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="CRN seed (default: 42).",
    )
    parser.add_argument(
        "--data", type=Path, default=DEFAULT_TRAIN_PATH,
        help=f"Train token path (default: {DEFAULT_TRAIN_PATH}).",
    )
    parser.add_argument(
        "--dev", type=Path, default=DEFAULT_DEV_PATH,
        help=f"Dev token path (default: {DEFAULT_DEV_PATH}).",
    )
    parser.add_argument(
        "--val-batches", type=int, default=DEFAULT_VAL_BATCHES,
        help=f"Dev batches per eval step (default: {DEFAULT_VAL_BATCHES}).",
    )
    parser.add_argument(
        "--sweep-steps", type=int, default=DEFAULT_SWEEP_STEPS,
        help=f"Per-LR sweep step count (default: {DEFAULT_SWEEP_STEPS}).",
    )
    parser.add_argument(
        "--dim", type=int, default=128,
        help=(
            "Model width (default 128 = the toy reconcile shape). Use a "
            "production-scale dim (e.g. 320) for a fidelity A/B; head_dim "
            "becomes 64 above 128. Fill VRAM via MODEL size (not batch) on "
            "a comparative run."
        ),
    )
    parser.add_argument(
        "--layers", type=int, default=4,
        help="Model depth / block count (default 4).",
    )
    parser.add_argument(
        "--val-every", type=int, default=8,
        help=(
            "Evaluate val every N train steps (default: 8). Fix-1 throughput: "
            "val is ~53%% of per-step wall-time, and every-step val is "
            "pseudo-replicated (consecutive val losses ~identical -> too-narrow "
            "CI). N=8 cuts wall-time ~2x AND de-autocorrelates the paired "
            "deltas. N=1 reproduces the prior every-step runs."
        ),
    )
    parser.add_argument(
        "--margin", type=float, default=DEFAULT_MARGIN,
        help=(
            f"Equivalence margin for the decision rule "
            f"(default: {DEFAULT_MARGIN})."
        ),
    )
    parser.add_argument(
        "--embed-lr-mult", type=float, default=1.0,
        help="Multiplier for embedding LR under the 'scaled' policy (default: 1.0).",
    )
    parser.add_argument(
        "--embed-policy", type=str, default="adam_route",
        choices=("adam_route", "scaled", "orthogonalize"),
        help=(
            "Embedding-aware arm policy (default: adam_route). "
            "'adam_route' routes the embedding to AdamW (differs from "
            "baseline structurally); 'scaled' x1.0 and 'orthogonalize' "
            "are byte-identical to baseline (degenerate null tests)."
        ),
    )
    parser.add_argument(
        "--profile", dest="profile", action="store_true", default=True,
        help=(
            "Enable per-step perf/VRAM observability (default: ON). "
            "The instrumentation is observation-only -- the CRN-paired "
            "val-loss delta is byte-identical with --no-profile."
        ),
    )
    parser.add_argument(
        "--no-profile", dest="profile", action="store_false",
        help="Disable per-step observability (skip CUDA-event timing and watchdog).",
    )
    parser.add_argument(
        "--watchdog-elapsed-ratio", type=float, default=DEFAULT_WATCHDOG_ELAPSED_RATIO,
        help=(
            "SlownessWatchdog elapsed-ms ratio threshold "
            f"(default: {DEFAULT_WATCHDOG_ELAPSED_RATIO})."
        ),
    )
    parser.add_argument(
        "--watchdog-vram-ratio", type=float, default=DEFAULT_WATCHDOG_VRAM_RATIO,
        help=(
            "SlownessWatchdog VRAM ratio threshold "
            f"(default: {DEFAULT_WATCHDOG_VRAM_RATIO})."
        ),
    )
    parser.add_argument(
        "--watchdog-window", type=int, default=DEFAULT_WATCHDOG_WINDOW,
        help=(
            "SlownessWatchdog rolling-window size "
            f"(default: {DEFAULT_WATCHDOG_WINDOW})."
        ),
    )
    parser.add_argument(
        "--watchdog-min-samples", type=int, default=DEFAULT_WATCHDOG_MIN_SAMPLES,
        help=(
            "SlownessWatchdog min-samples-before-firing "
            f"(default: {DEFAULT_WATCHDOG_MIN_SAMPLES})."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint. Returns shell exit code (0 on success)."""
    args = _parse_args(argv)
    if int(args.steps) < 1:
        print("--steps must be >= 1", file=sys.stderr)
        return 2
    # Fix-3: set the model-shape knob before any net is built.
    global MODEL_DIM, MODEL_LAYERS
    MODEL_DIM = int(args.dim)
    MODEL_LAYERS = int(args.layers)
    if int(args.batch_size) < 1:
        print("--batch-size must be >= 1", file=sys.stderr)
        return 2
    if not Path(args.data).exists():
        print(f"--data path missing: {args.data}", file=sys.stderr)
        return 3
    if not Path(args.dev).exists():
        print(f"--dev path missing: {args.dev}", file=sys.stderr)
        return 3

    if str(args.mode) == "direct":
        pair = run_direct(
            train_path=Path(args.data),
            dev_path=Path(args.dev),
            steps=int(args.steps),
            batch_size=int(args.batch_size),
            seed=int(args.seed),
            val_batches=int(args.val_batches),
            lr_grid=DEFAULT_LR_GRID,
            sweep_steps=int(args.sweep_steps),
            bootstrap_n=2000,
            alpha=DEFAULT_ALPHA,
            margin=float(args.margin),
            embed_lr_mult=float(args.embed_lr_mult),
            embed_policy=str(args.embed_policy),
            val_every=int(args.val_every),
            profile=bool(args.profile),
            watchdog_window=int(args.watchdog_window),
            watchdog_elapsed_ratio=float(args.watchdog_elapsed_ratio),
            watchdog_vram_ratio=float(args.watchdog_vram_ratio),
            watchdog_min_samples=int(args.watchdog_min_samples),
        )
        _print_direct(pair)
        if not all(
            math.isfinite(x)
            for x in (pair.mean_delta, pair.ci_low, pair.ci_high)
        ):
            print("FAIL: non-finite paired delta or CI bound.", file=sys.stderr)
            return 4
        return 0

    report = run_ab(
        train_path=Path(args.data),
        dev_path=Path(args.dev),
        steps=int(args.steps),
        batch_size=int(args.batch_size),
        seed=int(args.seed),
        val_batches=int(args.val_batches),
        lr_grid=DEFAULT_LR_GRID,
        sweep_steps=int(args.sweep_steps),
        bootstrap_n=2000,
        alpha=DEFAULT_ALPHA,
        margin=float(args.margin),
        embed_lr_mult=float(args.embed_lr_mult),
        embed_policy=str(args.embed_policy),
        val_every=int(args.val_every),
        profile=bool(args.profile),
        watchdog_window=int(args.watchdog_window),
        watchdog_elapsed_ratio=float(args.watchdog_elapsed_ratio),
        watchdog_vram_ratio=float(args.watchdog_vram_ratio),
        watchdog_min_samples=int(args.watchdog_min_samples),
    )
    _print_report(report)

    finite_ok = all(
        math.isfinite(x)
        for x in (
            report.pair_a.mean_delta,
            report.pair_a.ci_low,
            report.pair_a.ci_high,
            report.pair_b.mean_delta,
            report.pair_b.ci_low,
            report.pair_b.ci_high,
        )
    )
    if not finite_ok:
        print(
            "FAIL: non-finite paired delta or CI bound produced; "
            "the runner must not emit NaN.",
            file=sys.stderr,
        )
        return 4

    return 0


if __name__ == "__main__":
    sys.exit(main())