#!/usr/bin/env python3
"""Real end-to-end long-horizon growth entrypoint on the tokenized corpus.

Mirrors :mod:`scripts.train` wiring pattern (build the real
:class:`MindNetwork`, open the real :class:`MemmapCorpus` on
``data/data.bin`` + ``data/dev.bin``, build the optimizer AFTER
``model.to(device)``, wire loss + schedule + grad-guard, build the
:class:`TrainLoopImpl`) but routes the wired ``TrainLoop`` through
:func:`evolutionai.orchestration.wiring.build_graph` so the long-
horizon engine (WARM -> GROW -> DONE) drives the long run.

The script is the production growth entrypoint that the optimizer
campaigns target. The growth pieces (GrowthController, EngineSM,
FreezeController, SaturationDetector, ConsolidationSampler,
snapshot/rollback, lineage) live under ``evolutionai/growth/`` and
are wired by the composition root (:mod:`evolutionai.orchestration.wiring`).

Device resolution goes through
:func:`evolutionai.runtime.device.default_device` so the script honours
``EVOL_DEVICE`` and CUDA availability in one place; no module outside
the composition root carries a ``torch.device("cuda")`` literal.

CLI::

    python3 scripts/grow.py --rounds 5 --warm-steps 100 --grow-steps 50 \\
        --batch-size 4 --optimizer embedding_aware \\
        --data ./data --dev ./data/dev.bin \\
        --checkpoint-dir ./growth_ckpts --resume ./growth_ckpts/run.pkl

If the data files are missing, the script exits non-zero with a
clear instruction to run ``scripts/prepare_data.py`` first; the
script does NOT silently fall back to a synthetic corpus.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import signal
import sys
import threading
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import torch
from typing import Any, Callable, TextIO

# Lazy module-level handle for line-buffered JSONL telemetry; the
# harness reads JSONL, not stdout, to avoid BrokenPipeError on a closed
# pipe (plan §3 Stage 0).
_telemetry_file_handle: TextIO | None = None
_telemetry_jsonl_path: Path | None = None

DATA_DIR = Path("data")
TRAIN_BIN_NAME = "data.bin"
DEV_BIN_NAME = "dev.bin"
DEFAULT_CKPT_DIR = Path("./growth_ckpts")
DEFAULT_RUN_STATE_NAME = "run_state.pkl"
DEFAULT_NET_CKPT_NAME = "ckpt.pt"

DEFAULT_PRESET = "cold"
DEFAULT_ROUNDS = 3
DEFAULT_WARM_STEPS = 100
DEFAULT_GROW_STEPS = 50
DEFAULT_BATCH_SIZE = 4
DEFAULT_SEED = 42
DEFAULT_VAL_STEPS = 4
DEFAULT_OPTIMIZER = "embedding_aware"
DEFAULT_EMBED_POLICY = "adam_route"
DEFAULT_EVAL_EVERY = 25

# Real base model shape -- mirrors ``scripts/train.py`` (dim 128, 4 blocks,
# 8 heads, head_dim 16). The growth engine mutates ``blocks`` upward so the
# base shape stays fixed across rounds.
BASE_DIM = 128
BASE_N_BLOCKS = 4
BASE_N_HEADS = 8
BASE_HEAD_DIM = 16

# The growth engine's ``token_batch_fn`` (built by ``build_graph``) hard-codes
# ``vocab_size`` + ``seq_len`` + ``batch_size`` from ``config["model"]``;
# these MUST match the corpora + the ``MindNetwork`` we build here.
MIN_RUN_STEPS = 1

OPTIMIZER_CHOICES: tuple[str, ...] = (
    "embedding_aware",
    "normuon",
    "sf_normuon",
    "adamw",
)
EMBED_POLICY_CHOICES: tuple[str, ...] = (
    "orthogonalize",
    "adam_route",
    "scaled",
)


@dataclass
class GrowArgs:
    """Parsed CLI arguments for the grow script."""

    data: Path = DATA_DIR
    dev: Path = DATA_DIR / DEV_BIN_NAME
    rounds: int = DEFAULT_ROUNDS
    warm_steps: int = DEFAULT_WARM_STEPS
    grow_steps: int = DEFAULT_GROW_STEPS
    batch_size: int = DEFAULT_BATCH_SIZE
    seed: int = DEFAULT_SEED
    optimizer: str = DEFAULT_OPTIMIZER
    embed_policy: str = DEFAULT_EMBED_POLICY
    checkpoint_dir: Path = DEFAULT_CKPT_DIR
    resume: Path | None = None
    preset: str = DEFAULT_PRESET
    val_steps: int = DEFAULT_VAL_STEPS
    eval_every: int = DEFAULT_EVAL_EVERY
    perf_fast: bool = False
    deterministic: bool = False
    dim: int = BASE_DIM
    layers: int = BASE_N_BLOCKS
    telemetry_jsonl: Path | None = None


def parse_args(argv: list[str] | None = None) -> GrowArgs:
    """Parse command-line arguments into a :class:`GrowArgs`."""
    parser = argparse.ArgumentParser(
        description="Run the long-horizon growth engine on the tokenized corpus.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_DIR,
        help=(
            "Path to the train data.bin OR the directory holding data.bin "
            f"(default: {DATA_DIR})."
        ),
    )
    parser.add_argument(
        "--dev",
        type=Path,
        default=DATA_DIR / DEV_BIN_NAME,
        help=f"Path to the dev data.bin (default: {DATA_DIR / DEV_BIN_NAME}).",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=DEFAULT_ROUNDS,
        help=(
            "Number of growth rounds (engine ``max_rounds``; default: "
            f"{DEFAULT_ROUNDS})."
        ),
    )
    parser.add_argument(
        "--warm-steps",
        type=int,
        default=DEFAULT_WARM_STEPS,
        help=(
            "Number of pre-training optimizer steps in the WARM phase "
            f"(default: {DEFAULT_WARM_STEPS})."
        ),
    )
    parser.add_argument(
        "--grow-steps",
        type=int,
        default=DEFAULT_GROW_STEPS,
        help=(
            "Number of optimizer steps the controller drives per growth round "
            f"(default: {DEFAULT_GROW_STEPS})."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Per-step batch size (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=BASE_DIM,
        help=(
            "Base model embedding dimension (head_dim is LOCKED at 64, "
            "so ``dim`` MUST be divisible by 64; ``n_heads = dim // 64``). "
            "Stage-2 target: 320 (n_heads=5). Default mirrors "
            f"BASE_DIM={BASE_DIM}."
        ),
    )
    parser.add_argument(
        "--layers",
        type=int,
        default=BASE_N_BLOCKS,
        help=(
            "Base model block count (must be >= 1). Stage-2 target: "
            "4 (start) to 6 (end) across the growth rounds. Default "
            f"mirrors BASE_N_BLOCKS={BASE_N_BLOCKS}."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"RNG seed for the corpus sampler (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default=DEFAULT_OPTIMIZER,
        choices=OPTIMIZER_CHOICES,
        help=(
            "Optimizer factory to wire into the engine. ``embedding_aware`` "
            "is the campaign winner (arm B of the lr_fusion study); it routes "
            "the embed through the AdamW path (``embed_policy=adam_route`` by "
            "default). ``normuon`` is the embedding-blind baseline (arm A); "
            "``sf_normuon`` is schedule-free; ``adamw`` is the 10a fallback. "
            f"Default: {DEFAULT_OPTIMIZER}."
        ),
    )
    parser.add_argument(
        "--embed-policy",
        type=str,
        default=DEFAULT_EMBED_POLICY,
        choices=EMBED_POLICY_CHOICES,
        help=(
            "Embedding routing policy (Phase 11d Stage 2 ARM B). Only used "
            "when ``--optimizer embedding_aware``. ``orthogonalize`` is the "
            "embedding-blind baseline (byte-identical to NorMuon on the "
            "embed); ``adam_route`` is the campaign winner (embed goes through "
            "the 1D AdamW path); ``scaled`` keeps the 2D NS path with an "
            "``embed_lr_mult`` multiplier. Default: ``adam_route``."
        ),
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=DEFAULT_CKPT_DIR,
        help=(
            "Directory for run_state + closing net checkpoints (default: "
            f"{DEFAULT_CKPT_DIR})."
        ),
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help=(
            "Optional ``run_state.pkl`` path produced by a previous run. When "
            "supplied, the script restores the engine's CRN state and "
            "continues from the paused round."
        ),
    )
    parser.add_argument(
        "--preset",
        type=str,
        default=DEFAULT_PRESET,
        choices=("cold", "warm", "dev"),
        help=(
            "Train preset (Layer 1 config; plan §3.9-B). One of cold / warm / "
            f"dev (default: {DEFAULT_PRESET})."
        ),
    )
    parser.add_argument(
        "--val-steps",
        type=int,
        default=DEFAULT_VAL_STEPS,
        help=(
            "Number of val batches per ``EvalDriver.evaluate`` call "
            f"(default: {DEFAULT_VAL_STEPS})."
        ),
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=DEFAULT_EVAL_EVERY,
        help=(
            "Periodic dev evaluation interval in optimizer steps inside the "
            "WARM phase ``TrainLoopImpl`` (default: "
            f"{DEFAULT_EVAL_EVERY})."
        ),
    )
    parser.add_argument(
        "--perf-fast",
        action="store_true",
        help=(
            "Enable the opt-in fused-CE + activation-checkpointing path "
            "(TrainConfig.perf_fast). Cuts peak VRAM massively (no full "
            "(B*T,V) logits), which lets a larger --batch-size fill the GPU "
            "as the network grows. Loss is identical to within fp tolerance."
        ),
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help=(
            "Opt into best-effort determinism (cudnn.deterministic + "
            "use_deterministic_algorithms + seeded RNGs) for the whole "
            "campaign. OFF by default because it costs throughput; the "
            "CRN/A-B harness pins determinism where it is mandatory."
        ),
    )
    parser.add_argument(
        "--telemetry-jsonl",
        type=Path,
        default=None,
        help=(
            "Optional path to a line-buffered JSONL file. When set, every "
            "_emit_progress event is appended (one JSON object per line, "
            "flushed per write) in addition to stdout. The parent directory "
            "must already exist. Default: stdout only."
        ),
    )
    parsed = parser.parse_args(argv)
    return GrowArgs(
        data=Path(parsed.data),
        dev=Path(parsed.dev),
        rounds=int(parsed.rounds),
        warm_steps=int(parsed.warm_steps),
        grow_steps=int(parsed.grow_steps),
        batch_size=int(parsed.batch_size),
        seed=int(parsed.seed),
        optimizer=str(parsed.optimizer),
        embed_policy=str(parsed.embed_policy),
        checkpoint_dir=Path(parsed.checkpoint_dir),
        resume=(Path(parsed.resume) if parsed.resume is not None else None),
        preset=str(parsed.preset),
        val_steps=int(parsed.val_steps),
        eval_every=int(parsed.eval_every),
        perf_fast=bool(parsed.perf_fast),
        deterministic=bool(parsed.deterministic),
        dim=int(parsed.dim),
        layers=int(parsed.layers),
        telemetry_jsonl=(Path(parsed.telemetry_jsonl) if parsed.telemetry_jsonl is not None else None),
    )


def _resolve_corpus_paths(args: GrowArgs) -> tuple[Path, Path]:
    """Resolve the train + dev binary paths.

    The ``--data`` argument accepts either a directory (then
    ``TRAIN_BIN_NAME`` is appended) or a direct file path; ``--dev``
    must be a file path. Raises ``FileNotFoundError`` with a clear
    instruction to run ``scripts/prepare_data.py`` when either file
    is missing. The caller MUST treat the exception as a hard exit.
    """
    train_path = (
        args.data / TRAIN_BIN_NAME if args.data.is_dir() else args.data
    )
    dev_path = args.dev
    missing = [str(p) for p in (train_path, dev_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "data file(s) missing on disk: "
            + ", ".join(missing)
            + ". Run scripts/prepare_data.py first (e.g. "
            "PYTHONPATH=. python3 scripts/prepare_data.py --target-tokens 10000000 "
            "--dev-tokens 500000) to produce data.bin and dev.bin."
        )
    return train_path, dev_path


def _build_model(
    vocab_size: int,
    seq_len: int,
    dim: int = BASE_DIM,
    n_layers: int = BASE_N_BLOCKS,
) -> "torch.nn.Module":
    """Construct the ONE base ``MindNetwork`` (no variants).

    There is a SINGLE base architecture in this project: the frozen
    ``BASE_RUN_SPEC`` hybrid (Genesis memory-hierarchy, qk_norm ON,
    ffn_mult=2, factorized embedding rank 192, fresh-build init policy),
    built through the SAME shared function the long-run launcher uses
    (``orchestration.wiring.build_base_network``) so nothing can drift.
    Only the runtime sizing (``--dim`` / ``--layers``) is overridden;
    ``head_dim`` is LOCKED at 64 and ``n_heads = dim // 64``.
    """
    from dataclasses import replace

    from evolutionai.config.base_run import BASE_RUN_SPEC
    from evolutionai.orchestration.wiring import build_base_network

    spec = replace(
        BASE_RUN_SPEC,
        dim=int(dim),
        n_layers=int(n_layers),
        n_heads=int(dim) // 64,
        vocab_size=int(vocab_size),
        seq_len=int(seq_len),
    )
    net: torch.nn.Module = build_base_network(spec)
    return net


def _build_optimizer_factory(
    args: GrowArgs, embed_param_ids: frozenset[int],
):
    """Build the ``OptimizerFactory`` selected by ``--optimizer``.

    ``embedding_aware`` is the campaign winner -- arm B of the
    lr_fusion study -- with ``embed_policy=adam_route`` by default
    (standard Muon practice: embeddings are routed through AdamW
    rather than the Newton-Schulz orthogonalizer).

    ``normuon`` is the embedding-blind baseline (arm A);
    ``sf_normuon`` is schedule-free; ``adamw`` is the 10a/10b/10c
    fallback. The factory class is selected here (NOT in the
    composition root) because ``scripts/*.py`` is the CLI surface,
    not the composition root -- the composition root itself only
    honours the explicit ``optimizer_factory=...`` argument.
    """
    if args.optimizer == "embedding_aware":
        from evolutionai.training.optimizer.embedding_aware_normuon import (
            EmbeddingAwareNormuonFactory,
        )
        return EmbeddingAwareNormuonFactory(
            embed_params=set(embed_param_ids),
            embed_policy=args.embed_policy,
            embed_lr_mult=1.0,
        )
    if args.optimizer == "normuon":
        from evolutionai.training.optimizer.normuon import NormuonFactory

        return NormuonFactory()
    if args.optimizer == "sf_normuon":
        from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory

        return SFNorMuonFactory()
    # ``adamw`` is the explicit fallback for the A/B campaign
    # (the 10a/10b/10c path).
    from evolutionai.training.optimizer.adamw import AdamWFactory

    return AdamWFactory()


def _emit_progress(event: dict) -> None:
    """Best-effort structured stdout logger for the grow run.

    Output is a single JSON line per event so it is easy to parse
    from CI logs and does not collide with the human-readable
    banner printed by :func:`main`.

    When ``args.telemetry_jsonl`` is set, the same JSON line is ALSO
    appended to that file (line-buffered, flushed per write) so an
    external harness can parse per-step telemetry without depending
    on stdout.

    §10.b: telemetry MUST NEVER raise. Inside the post-commit closure a
    raised emit (e.g. ``BrokenPipeError`` on a closed stdout) would escape
    into the growth controller's swallowing ``except`` and false-roll-back
    a valid growth commit. So every failure mode -- serialization AND the
    print/flush I/O itself -- is swallowed.
    """
    line: str | None
    try:
        line = json.dumps(event, sort_keys=True)
    except Exception:
        line = None
        try:
            print(f"grow-event: {event!r}", flush=True)
        except Exception:
            pass

    if line is not None:
        try:
            print(line, flush=True)
        except Exception:
            pass

    # Mirror to the JSONL telemetry file when one is configured. The
    # file is opened lazily on the first event (avoids creating an
    # empty file when no events are emitted) and closed in ``main``'s
    # finally block. All I/O failures are swallowed so telemetry can
    # never abort the run.
    global _telemetry_file_handle
    if line is not None and _telemetry_jsonl_path is not None:
        if _telemetry_file_handle is None:
            try:
                _telemetry_file_handle = open(
                    _telemetry_jsonl_path, "a", buffering=1,
                )
            except OSError:
                _telemetry_file_handle = None
        if _telemetry_file_handle is not None:
            try:
                _telemetry_file_handle.write(line + "\n")
                _telemetry_file_handle.flush()
            except Exception:
                pass


DEFAULT_PROBE_TIMEOUT_S = 120.0
"""§10.b: wall-clock ceiling for ONE candidate probe. A single
fwd/bwd/step is sub-second even on a grown model; a probe that blows past
this is treated as a stuck/too-big candidate (a controlled OOM verdict,
NOT a PlannerError) so an unattended campaign never deadlocks on it."""


class _ProbeTimeout(Exception):
    """Raised by the SIGALRM handler when a single probe overruns."""


def _alarm_usable() -> bool:
    """SIGALRM-based timeout works only on the main thread of a POSIX host."""
    return (
        hasattr(signal, "SIGALRM")
        and threading.current_thread() is threading.main_thread()
    )


def _run_probe_with_timeout(
    planner: "Callable[[Any, int], Any]",
    net: Any,
    micro_batch: int,
    timeout_s: float,
) -> tuple[Any, bool]:
    """Run ``planner(net, micro_batch)`` under a wall-clock ceiling.

    Returns ``(verdict, timed_out)``. On timeout the candidate is reported
    as a controlled OOM verdict (``reason="probe_timeout"``) -- a slow
    probe means "treat as too big / shrink", which is a resource symptom,
    NOT a programming bug, so it must NOT become a ``PlannerError``. A
    real planner error (non-OOM exception) still propagates untouched so
    ``_reprobe`` surfaces it loudly.
    """
    from scripts._reprobe import ProbeVerdict, ProbeVerdictKind

    if timeout_s <= 0 or not _alarm_usable():
        return planner(net, micro_batch), False

    def _handler(signum: int, frame: Any) -> None:
        del signum, frame
        raise _ProbeTimeout

    # §10.b round-4 QA (A-M2): if arming the alarm itself fails (rare),
    # fall back to an un-timed probe rather than leaving a half-armed
    # timer or a NameError on ``old`` in the finally.
    try:
        old = signal.signal(signal.SIGALRM, _handler)
        signal.setitimer(signal.ITIMER_REAL, float(timeout_s))
    except (ValueError, OSError):
        return planner(net, micro_batch), False
    try:
        return planner(net, micro_batch), False
    except _ProbeTimeout:
        return (
            ProbeVerdict(
                kind=ProbeVerdictKind.OOM, reason="probe_timeout",
            ),
            True,
        )
    finally:
        try:
            signal.setitimer(signal.ITIMER_REAL, 0)
        finally:
            signal.signal(signal.SIGALRM, old)


def _embed_param_ids(net: "torch.nn.Module") -> frozenset[int]:
    """Return ``id(p)`` for the live embed + lm_head parameters.

    The ``EmbeddingAwareNormuonFactory`` partitions parameters into
    GROUP-A (hidden 2D matrices) and GROUP-B (embed + tied head,
    in ``embed_params``) so the embed can be routed through the
    AdamW path (``adam_route``) while the hidden matrices stay on
    the NorMuon NS path.

    Iterates ``parameters()`` rather than reading ``.weight`` so a
    factorized base works too: a ``FactorizedEmbedding`` has no
    ``.weight`` (its params are ``factor`` / ``proj``) and the tied
    factorized head OWNS no params (its weight is derived), so the
    embed group is exactly ``embed.parameters()``. For the plain
    tied base ``embed.weight`` and ``lm_head.weight`` are the same
    tensor, so the set collapses to the same single id as before.
    """
    pids: set[int] = set()
    for p in net.embed.parameters():
        pids.add(id(p))
    for p in net.lm_head.parameters():
        pids.add(id(p))
    return frozenset(pids)


_closure_session_ref: dict = {}
"""Plan §A wiring: the live ``RunSession`` is injected here AFTER
``build_graph`` returns so the post-commit re-probe closure sees
the real train_loop + corpora + growth controller. The dict shape
(single global key) is intentional: ``scripts/grow.py`` runs one
session per process; concurrent sessions are out of scope."""


def _fit_plan_via_engine(
    *,
    net: Any,
    optimizer_factory: Any,
    seq_len: int,
    perf_fast: bool,
    device: str,
    micro_batch_high: int,
    target_tokens: int | None,
) -> Any:
    """ONE call into the central autofit engine (autofit plan FA-1/FA-3).

    grow.py owns NO probe of its own anymore: the engine composes the
    probe loss step from the SAME forward + bf16 policy the live
    loop uses, measures with the REAL optimizer state resident, and is
    probe-pure (weights / RNG / live optimizer state untouched -- locked
    by ``tests/integration/test_autofit_engine.py``). The VRAM target is
    the runtime safe default (``runtime.autofit.TARGET_VRAM_GB``) -- there
    is deliberately NO CLI flag for it (FA-2, No Knob Creep).
    """
    from evolutionai.orchestration import wiring

    return wiring.autofit_batch_plan(
        net,
        optimizer_factory=optimizer_factory,
        seq_len=int(seq_len),
        perf_fast=bool(perf_fast),
        device=str(device),
        target_tokens=(None if target_tokens is None else int(target_tokens)),
        micro_batch_high=int(micro_batch_high),
    )


def _make_reprobe_closure(
    *,
    micro_batch_high: int,
    seq_len: int,
    device: str,
    min_micro_batch: int = 1,
    perf_fast: bool = False,
    optimizer_factory: Any = None,
    probe_timeout_s: float = DEFAULT_PROBE_TIMEOUT_S,
    planner: "Callable[[Any, int], Any] | None" = None,
) -> "Callable[[Any], Any]":
    """Plan §A / Phase 10.a: wire the post-commit dynamic re-probe.

    Returns a closure suitable for
    ``build_graph(..., batch_plan_fn=...)``. The closure is invoked
    AFTER every committed growth (the growth controller exposes the
    hook at ``_commits += 1`` and ignores the closure's return value),
    so the side-effect must happen INSIDE the closure: re-fit the
    grown model in-process, build a fresh ``BatchPlan`` preserving the
    effective token budget, and call ``apply_batch_plan`` so the
    train loop + both corpora + growth controller advance in lock-step
    with partial rollback on failure (plan §C contract).

    Autofit plan FA-3 (growth policy): the DEFAULT path is ONE call to
    the central engine (``wiring.autofit_batch_plan``) with the current
    plan's ``target_tokens_per_step`` preserved -- grow.py assembles no
    probe of its own. The VRAM target is the runtime safe default; no
    CLI flag (FA-2).

    OOM-safe: an engine that cannot fit anything (RuntimeError) or a
    probe that reports OOM on every candidate preserves the previous
    plan (no ``apply_batch_plan`` call) and emits a warning -- the run
    MUST NOT crash because the re-fit itself was unsafe.

    ``planner`` is the TEST seam: injecting a fake planner routes
    through ``scripts._reprobe.reprobe_max_batch`` (per-candidate
    verdicts + wall-clock timeout), CPU-safe, no CUDA dependency.
    """
    from evolutionai.training.batch_policy import apply_batch_plan
    from scripts._reprobe import (
        PlannerError,
        reprobe_max_batch,
    )

    base_planner = planner

    def _timed_planner(net: Any, micro_batch: int) -> Any:
        # §10.b: time each candidate, enforce a wall-clock ceiling, and
        # emit one structured telemetry line so a long campaign can
        # explain why a batch plan changed (and spot fragmentation via
        # the reserved-vs-allocated gap).
        t0 = time.perf_counter()
        verdict, timed_out = _run_probe_with_timeout(
            base_planner, net, int(micro_batch), float(probe_timeout_s),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _emit_progress(
            {
                "event": "probe_telemetry",
                "micro_batch": int(micro_batch),
                "verdict": verdict.kind.value,
                "peak_reserved_gb": verdict.peak_reserved_gb,
                "peak_allocated_gb": verdict.peak_allocated_gb,
                "elapsed_ms": round(elapsed_ms, 1),
                "reason": verdict.reason
                or ("probe_timeout" if timed_out else ""),
            }
        )
        return verdict

    active_planner = _timed_planner

    def _closure(net: Any) -> Any:
        # Autofit/VRAM-fill is a CUDA concept: on CPU the engine would
        # return the minimal plan (it never probes), which would clobber
        # the seeded CLI plan. Gate on the RUN device, not
        # ``cuda.is_available()`` -- a CPU run on a GPU box
        # (EVOL_DEVICE=cpu) still has CUDA available. Only skip when
        # using the DEFAULT engine path (``planner is None``); a test that
        # injects a FAKE ``planner`` controls its own verdicts and MUST run
        # on CPU. On a real CPU run keep the seed plan -- no probe, no
        # apply. (GPU runs fill VRAM.)
        if planner is None and (
            str(device) == "cpu" or not torch.cuda.is_available()
        ):
            return None
        # §10.b: the closure OWNS the loud behaviour. The growth
        # controller calls this hook INSIDE its round ``try/except``
        # (growth_controller.py:491-499); any exception that escapes is
        # silently swallowed AND triggers a false rollback of the
        # just-committed growth. So a planner programming bug must be
        # caught HERE -- logged loudly + emitted as telemetry -- and the
        # previous (safe) plan kept. Nothing may escape into the
        # controller.
        # Outer firewall: NOTHING -- planner error, a ValueError/TypeError
        # from plan resolution, an apply_batch_plan fault, even a telemetry
        # I/O error -- may escape into the controller's swallowing
        # ``except`` (which would false-roll-back the commit). On any
        # failure we keep the previous (safe) plan and return None.
        try:
            current = _current_batch_plan_or_default(
                net=net,
                seq_len=int(seq_len),
            )
            if planner is None:
                # FA-3 growth policy: ONE engine call, effective token
                # budget preserved. An engine that cannot fit even
                # micro_batch=1 on the GROWN net raises RuntimeError --
                # OOM-safety demands we keep the previous plan and warn
                # (the run must not crash mid-campaign).
                t0 = time.perf_counter()
                try:
                    new_plan = _fit_plan_via_engine(
                        net=net,
                        optimizer_factory=optimizer_factory,
                        seq_len=int(seq_len),
                        perf_fast=bool(perf_fast),
                        device=str(device),
                        micro_batch_high=int(micro_batch_high),
                        target_tokens=int(current.target_tokens_per_step),
                    )
                except RuntimeError as exc:
                    _emit_progress(
                        {
                            "event": "probe_planner_error",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    warnings.warn(
                        f"post-commit re-fit found no fitting plan; "
                        f"keeping previous plan: {exc}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    return None
                _emit_progress(
                    {
                        "event": "probe_telemetry",
                        "micro_batch": int(new_plan.micro_batch),
                        "verdict": "fits",
                        "elapsed_ms": round(
                            (time.perf_counter() - t0) * 1000.0, 1,
                        ),
                        "reason": "autofit_engine",
                    }
                )
            else:
                try:
                    new_plan = reprobe_max_batch(
                        net=net,
                        current_plan=current,
                        planner=active_planner,
                        micro_batch_high=int(micro_batch_high),
                        seq_len=int(seq_len),
                        min_micro_batch=int(min_micro_batch),
                    )
                except PlannerError as exc:
                    _emit_progress(
                        {
                            "event": "probe_planner_error",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    warnings.warn(
                        f"re-probe planner error; keeping previous plan: {exc}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    return None
            if new_plan is None:
                return None

            session = _closure_session_ref.get("session")
            if session is None:
                _emit_progress({"event": "reprobe_session_missing"})
                return None

            apply_batch_plan(
                plan=new_plan,
                train_loop=session.train_loop,
                train_corpus=session.train_corpus,
                val_corpus=session.val_corpus,
                growth_controller=session.growth_controller,
            )
            # ``apply_batch_plan`` owns the ``_active_batch_plan`` write
            # (Invariant #2) -- no direct assignment here.
            return new_plan
        except Exception as exc:  # noqa: BLE001 -- controller firewall
            _emit_progress(
                {
                    "event": "reprobe_closure_error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            warnings.warn(
                f"re-probe closure error; keeping previous plan: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            return None

    return _closure


def _seed_initial_batch_plan(
    *,
    session: Any,
    batch_size: int,
    seq_len: int,
) -> "BatchPlan":
    """Seed the campaign token budget before the first post-commit re-probe."""
    from evolutionai.training.batch_policy import build_batch_plan

    plan = build_batch_plan(
        target_tokens=int(batch_size) * int(seq_len),
        micro_batch=int(batch_size),
        seq_len=int(seq_len),
    )
    session.growth_controller._active_batch_plan = plan  # noqa: SLF001
    return plan


def _current_batch_plan_or_default(
    *,
    net: Any,
    seq_len: int,
) -> "BatchPlan":
    """Pick the previous plan (controller's _active_batch_plan) or a default.

    Falls back to a fresh ``BatchPlan`` with micro_batch=1 when the
    controller has no plan (the very first re-probe on a non-resumed
    run). The default's micro_batch is intentionally the lowest
    viable so the helper's binary search widens upward instead of
    starting OOM at the high end.
    """
    from evolutionai.core.types.records import BatchPlan

    ctrl = _closure_session_ref.get("session")
    if ctrl is not None:
        existing = getattr(ctrl.growth_controller, "_active_batch_plan", None)
        if existing is not None:
            return existing
    micro = 1
    return BatchPlan.build(
        target_tokens=micro * int(seq_len),
        micro_batch=micro,
        seq_len=int(seq_len),
        accum_steps=1,
    )


def _save_run_state_checkpoint(
    session: "RunSession", path: Path,
) -> Path:
    """Capture + pickle the engine's run-level state to ``path``.

    Uses :class:`RunStateCheckpoint` for the byte-exact
    ``net`` + ``optim`` capture (Phase 8 ``StateStoreImpl``) plus
    the run-level metadata (recipe position, detector history,
    evaluator counter, round counter, warm_steps_done, catalog
    hash) so a fresh process can resume the run from the same
    point. Phase A1 (SPEC v2 T5): the catalog hash captured at
    base build time is threaded into every save; the live
    ``compute_catalog_hash()`` is asserted equal at every growth
    commit, and a checkpoint without a hash is a hard load-time
    error (no silent adoption).
    """
    from evolutionai.model.catalog import compute_catalog_hash
    from evolutionai.orchestration.run_state import RunStateCheckpoint

    snapshot = session.state_store.capture(session.net, session.optimizer)
    detector_history = list(session.growth_controller._history)  # noqa: SLF001
    # §10.b: deliberately DO NOT persist ``state_after_warm``.
    # ``EngineSM.resume`` reads it via ``.get("state_after_warm",
    # STATE_GROW)`` and the post-warm working phase is ALWAYS GROW (warm
    # always transitions to GROW; DONE is a later terminal state, not the
    # after-warm state). A checkpoint is saved only after ``run()``
    # returns, i.e. with the live state == DONE -- persisting that literal
    # value would make resume re-enter DONE and skip the remaining growth
    # rounds. The GROW default is the correct, byte-exact resume target.
    gc = session.growth_controller
    growth_report_dict = {
        # ``warm_steps_done`` (NOT "rounds": the old key name held the
        # warm-step count, which is misleading -- growth rounds live in the
        # top-level ``RunStateCheckpoint.round`` field).
        "warm_steps_done": int(session.state_machine.warm_steps_done),
        "growth_commits": int(getattr(gc, "_commits", 0)),
        "growth_rollbacks": int(getattr(gc, "_rollbacks", 0)),
        "final_loss": float(getattr(gc, "_final_loss", float("nan"))),
    }
    batch_plan = getattr(session.growth_controller, "_active_batch_plan", None)
    ckpt = RunStateCheckpoint(
        snapshot=snapshot,
        round=int(session.growth_controller._round),  # noqa: SLF001
        recipe_call_count=int(session.recipe._call_count),  # noqa: SLF001
        detector_history=detector_history,
        growth_report=growth_report_dict,
        warm_steps_done=int(session.state_machine.warm_steps_done),
        evaluator_call_count=int(
            session.evaluator._call_count,  # noqa: SLF001
        ),
        batch_plan=batch_plan,
        catalog_hash=compute_catalog_hash(),
    )
    ckpt.save(path)
    return path


def _restore_run_state_checkpoint(
    session: "RunSession", path: Path,
) -> None:
    """Restore ``session`` from a ``RunStateCheckpoint`` pickle.

    Restores the live ``net`` + ``optim`` byte-exactly via
    :class:`StateStoreImpl` + re-injects the run-level metadata
    (recipe position, detector history, evaluator counter,
    warm_steps_done) into the live controllers so the next
    ``run()`` continues from the paused point.
    """
    from evolutionai.orchestration.run_state import RunStateCheckpoint

    loaded = RunStateCheckpoint.load(path)
    session.state_store.restore(
        session.net, session.optimizer, loaded.snapshot,
        optim_factory=session.optimizer_factory,
    )
    session.recipe._call_count = int(  # noqa: SLF001
        loaded.recipe_call_count,
    )
    session.growth_controller._history = list(  # noqa: SLF001
        loaded.detector_history,
    )
    session.evaluator._call_count = int(  # noqa: SLF001
        loaded.evaluator_call_count,
    )
    # §10.b: go through the ONE resume contract (EngineSM.resume) instead
    # of poking ``_warm_steps_done`` directly, so the script restore and
    # the byte-exact resume test share the same path (it also restores
    # the post-warm phase + growth report from ``state_after_warm``).
    session.state_machine.resume(loaded)
    # §10.b round-4 QA (C-1/C-2): restore the growth controller's own
    # counters. ``_round`` is load-bearing -- the run loop is bounded by
    # ``while self._round < max_rounds`` (growth_controller.py:321) AND the
    # per-round CRN seed is ``seed + self._round``, so restoring ``_round``
    # gives BOTH the correct remaining-round count (N - k, with max_rounds
    # left at the original N -- NOT reduced, which would double-subtract)
    # AND byte-exact seed continuation. ``_commits`` / ``_rollbacks`` /
    # ``_final_loss`` are restored so mid-run telemetry is not stale.
    gc = session.growth_controller
    report = dict(loaded.growth_report or {})
    gc._round = int(loaded.round)  # noqa: SLF001
    gc._commits = int(report.get("growth_commits", 0))  # noqa: SLF001
    gc._rollbacks = int(report.get("growth_rollbacks", 0))  # noqa: SLF001
    gc._final_loss = float(report.get("final_loss", float("nan")))  # noqa: SLF001
    # Plan §C: re-apply the latest ``BatchPlan`` so a paused-then-
    # resumed run continues with the same effective batch the live
    # run had chosen (accum_steps + micro-batch + corpus size).
    # ``apply_batch_plan`` propagates to train_loop, both corpora,
    # and growth_controller in lock-step with partial-rollback.
    if loaded.batch_plan is not None:
        from evolutionai.training.batch_policy import apply_batch_plan

        apply_batch_plan(
            plan=loaded.batch_plan,
            train_loop=session.train_loop,
            train_corpus=session.train_corpus,
            val_corpus=session.val_corpus,
            growth_controller=session.growth_controller,
        )
        # ``apply_batch_plan`` owns the ``_active_batch_plan`` write
        # (Invariant #2) -- no direct assignment here.


def main(argv: list[str] | None = None) -> int:
    """Run the long-horizon growth engine on the tokenized corpus.

    Returns the shell exit code. Mirrors :func:`scripts.train.main`:
    argparse -> resolve data paths -> resolve device -> build model
    + move to device -> build optimizer AFTER ``.to(device)`` ->
    open corpora -> build schedule + loss + grad-guard -> build
    real ``TrainLoopImpl`` via ``build_train_loop`` -> call
    ``build_graph`` with the wired ``TrainLoop`` -> optionally
    restore from a ``RunStateCheckpoint`` -> drive ``session.run``
    -> save closing ``RunStateCheckpoint``.
    """
    args = parse_args(argv)

    # ---- CLI arg validation ----
    if args.rounds < 0:
        print(f"--rounds must be >= 0, got {args.rounds}", file=sys.stderr)
        return 2
    if args.warm_steps < 0:
        print(f"--warm-steps must be >= 0, got {args.warm_steps}", file=sys.stderr)
        return 2
    if args.grow_steps < 1:
        print(f"--grow-steps must be >= 1, got {args.grow_steps}", file=sys.stderr)
        return 2
    if args.batch_size < 1:
        print(
            f"--batch-size must be >= 1, got {args.batch_size}", file=sys.stderr,
        )
        return 2
    if args.val_steps < 1:
        print(
            f"--val-steps must be >= 1, got {args.val_steps}", file=sys.stderr,
        )
        return 2
    if args.eval_every < 1:
        print(
            f"--eval-every must be >= 1, got {args.eval_every}", file=sys.stderr,
        )
        return 2
    if args.dim % 64 != 0:
        print(
            f"--dim must be divisible by 64 (head_dim=64 LOCKED; "
            f"got {args.dim}).",
            file=sys.stderr,
        )
        return 2
    if args.dim < 64:
        print(
            f"--dim must be >= 64 (head_dim=64 LOCKED; got {args.dim}).",
            file=sys.stderr,
        )
        return 2
    if args.layers < 1:
        print(
            f"--layers must be >= 1, got {args.layers}", file=sys.stderr,
        )
        return 2
    if args.telemetry_jsonl is not None:
        parent = args.telemetry_jsonl.parent
        if str(parent) and not parent.is_dir():
            print(
                f"--telemetry-jsonl parent directory does not exist: {parent}",
                file=sys.stderr,
            )
            return 2
    # NOTE: sf_normuon was blocked here in §10.b because the AdamW-based
    # probe under-counted its state. The probe now builds the REAL
    # optimizer_factory (full-net) and measures a resident two-step peak,
    # so the sf_normuon footprint is measured correctly -- the block is
    # removed (see docs/plans/2026-06-29-optimizer-aware-probe-plan.md +
    # the Phase-0 measurement under experiments/optimizer_probe/).


    # Activate the module-level JSONL telemetry path; the handle is
    # closed in the finally block below so every exit path flushes.
    global _telemetry_jsonl_path
    _telemetry_jsonl_path = args.telemetry_jsonl
    try:
        # ---- resolve data paths ----
        try:
            train_path, dev_path = _resolve_corpus_paths(args)
        except FileNotFoundError as exc:
            print(f"scripts/grow.py: {exc}", file=sys.stderr)
            return 3

        # ---- resolve device + train preset + data preset ----
        from evolutionai.runtime.device import default_device

        device = default_device()

        # §10.b: make allocator config explicit BEFORE the first CUDA
        # allocation (the torch caching allocator reads its env policy on
        # first use). Opt-in best-effort determinism is OFF by default
        # (it costs throughput); enable it only with --deterministic.
        from evolutionai.runtime.memory import configure_allocator

        configure_allocator()
        if args.deterministic:
            from evolutionai.runtime.determinism import set_best_effort_determinism

            set_best_effort_determinism(args.seed)

        from evolutionai.config.presets import resolve_train
        from evolutionai.config.data import DataPrepPreset

        train_cfg = resolve_train(args.preset)
        data_cfg = DataPrepPreset()
        vocab_size = int(data_cfg.vocab_size)
        seq_len = int(train_cfg.seq_len)

        # ---- model + move to device BEFORE optimizer (NorMuon / AdamW
        # initialisation depends on the device the parameters live on). ----
        torch.manual_seed(args.seed)
        net = _build_model(
            vocab_size=vocab_size,
            seq_len=seq_len,
            dim=int(args.dim),
            n_layers=int(args.layers),
        )
        net = net.to(device)

        # ---- optimizer factory ----
        embed_pids = _embed_param_ids(net)
        optimizer_factory = _build_optimizer_factory(
            args=args, embed_param_ids=embed_pids,
        )

        # ---- LR schedule (Wsd; default ``TrainConfig.schedule_kind``) ----
        from evolutionai.training.schedule.wsd import Wsd

        # ``grow_steps`` is the per-round optimizer-step budget; the
        # total schedule horizon is ``warm_steps + rounds * grow_steps``
        # so the warmup / decay fractions stay meaningful across the
        # full long-horizon run. The growth engine itself does NOT
        # consume the schedule (the engine has its own ``lr`` knob
        # on ``GrowthRunConfig``); the schedule is consumed by the
        # ``TrainLoopImpl`` it drives in the WARM phase and the
        # integrate ramp.
        horizon = max(args.warm_steps + args.rounds * args.grow_steps, MIN_RUN_STEPS)
        plateau_end = max(1, horizon * 8 // 10)
        warmup = int(min(int(train_cfg.warmup_steps), plateau_end))
        # sf_normuon is schedule-free: no LR clobber in loop.py.
        schedule = (
            None
            if args.optimizer == "sf_normuon"
            else Wsd(
                max_lr=float(train_cfg.lr),
                warmup=warmup,
                total_steps=int(horizon),
            )
        )

        # ---- loss + NaN gradient guard ----
        from evolutionai.training.losses import CrossEntropyLoss
        from evolutionai.training.grad_guard import NaNGuard

        loss_fn = CrossEntropyLoss()
        grad_guard = NaNGuard()

        # ---- corpora ----
        from evolutionai.data.corpus import MemmapCorpus

        train_corpus = MemmapCorpus(train_path, vocab_size=vocab_size)
        train_corpus.set_seq_len(seq_len)
        train_corpus.batch_size = int(args.batch_size)

        val_corpus = MemmapCorpus(dev_path, vocab_size=vocab_size)
        val_corpus.set_seq_len(seq_len)
        val_corpus.batch_size = int(args.batch_size)

        # ---- build the live ``TrainLoopImpl`` BEFORE calling ``build_graph`` ----
        # ``build_graph`` requires a pre-built ``TrainLoop`` (the composition
        # root refuses to instantiate one without an explicit corpus --
        # the vertical slice must not couple the test surface to a
        # production data path). We honour that contract here by building
        # the ``TrainLoopImpl`` via the composition-root factory
        # ``build_train_loop``.
        #
        # NOTE on optimizer identity: ``build_graph`` builds
        # ``session.optimizer`` independently via
        # ``optimizer_factory.build(net, lr=growth_config.lr, new_params=None)``
        # and the ``GrowthControllerImpl._refresh_optimizer`` mutates the
        # controller's optimiser ``param_groups``/``state``/``defaults`` in
        # place after every commit. The live training step
        # (``TrainLoopImpl.run_segment`` -> ``self.optimizer.step()``) reads
        # ``self.optimizer.param_groups`` on every step, so the loop's
        # optimiser MUST be the SAME Python object that the engine
        # refreshes -- otherwise the loop would carry stale Adam moments
        # across rounds.
        #
        # We satisfy this by passing a temporary placeholder optimiser to
        # ``build_train_loop`` (so the constructor signature is honoured --
        # it requires a non-None ``optimizer`` argument), then SWAPPING
        # ``train_loop.optimizer = session.optimizer`` immediately after
        # ``build_graph`` returns. The placeholder is discarded; the loop
        # then points at the exact object the engine owns.
        from evolutionai.orchestration.wiring import build_train_loop
        from evolutionai.training.batch_policy import build_batch_plan

        placeholder_optim = torch.optim.SGD(net.parameters(), lr=0.0)
        accum_steps = build_batch_plan(
            target_tokens=int(args.batch_size) * int(train_cfg.seq_len),
            micro_batch=int(args.batch_size),
            seq_len=int(train_cfg.seq_len),
        ).accum_steps
        train_loop = build_train_loop(
            net=net,
            corpus=train_corpus,
            optimizer=placeholder_optim,
            schedule=schedule,
            loss_fn=loss_fn,
            grad_guard=grad_guard,
            device=str(device),
            val_corpus=val_corpus,
            eval_every=int(args.eval_every),
            perf_fast=bool(args.perf_fast),
            amp_dtype="bf16",  # Blackwell bf16 autocast (no GradScaler); config default
            max_norm=float(train_cfg.grad_clip),  # wire the configured grad clip
            accum_steps=accum_steps,
            # Sample the profiler every 16th step in the long campaign: the
            # per-step CUDA sync the profiler does (after backward+optimizer)
            # blocks the next iteration's data prep from overlapping. The
            # slowness watchdog still gets a sample every 16 steps -- enough for
            # gross-regression detection on a multi-thousand-step run.
            profile_sample_every=16,
        )

        # ---- wire the engine ----
        # ``build_graph`` requires a ``config`` dict with the schema:
        #   model, growth, freeze, consolidation, warm_steps.
        # ``batch_size`` lives on the model block so the engine's
        # ``token_batch_fn`` (used for the function-preserving identity
        # check) pulls the same batch size as the live trainer.
        config = {
            "model": {
                "dim": int(args.dim),
                "vocab_size": int(vocab_size),
                "max_seq_len": int(seq_len),
                "n_blocks": int(args.layers),
                "n_heads": int(args.dim) // 64,
                "head_dim": 64,
                "batch_size": int(args.batch_size),
            },
            "growth": {
                "max_rounds": int(args.rounds),
                "train_steps_per_round": int(args.grow_steps),
                "integrate_max_steps": max(1, int(args.grow_steps)),
                "lr": float(train_cfg.lr),
                "weight_decay": float(train_cfg.weight_decay),
                "seed": int(args.seed),
                "min_history": 2,
                "window": 2,
                "slope_threshold": 1.0,
                "regression_margin": 0.05,
                "val_regression_eps": 1.0,
            },
            "freeze": {"thaw_steps": 2},
            "consolidation": {
                "ratio": 0.01,
                "min_samples": 2,
                "seed": int(args.seed),
            },
            "warm_steps": int(args.warm_steps),
        }

        # ``embed_aware_factory_kwargs`` is forwarded to the factory
        # constructor on the wiring's resume rebuild; for the non-
        # embed-aware factories the wiring swallows the kwargs (the
        # ``TypeError`` is caught -- no rebuild). When the user picks
        # ``--optimizer embedding_aware`` the kwargs shape MUST
        # match ``EmbeddingAwareNormuonFactory.__init__``.
        embed_aware_factory_kwargs: dict | None = None
        if args.optimizer == "embedding_aware":
            embed_aware_factory_kwargs = {
                "embed_params": set(embed_pids),
                "embed_policy": args.embed_policy,
                "embed_lr_mult": 1.0,
            }

        from evolutionai.orchestration.wiring import build_graph

        micro_batch_high = max(int(args.batch_size) * 4, 256)
        _reprobe_closure = _make_reprobe_closure(
            micro_batch_high=micro_batch_high,
            seq_len=int(train_cfg.seq_len),
            device=str(device),
            min_micro_batch=1,
            # The engine probes with the SAME perf_fast + bf16 policy the
            # live train loop uses, and with this REAL factory (full-net,
            # lr=0, resident two-step peak) so the measurement matches
            # production.
            perf_fast=bool(args.perf_fast),
            optimizer_factory=optimizer_factory,
        )

        # F11-1 (faz11-12 plan §1): persist a resumable
        # ``RunStateCheckpoint`` at EVERY round boundary so a crash or
        # stop mid-growth loses at most one round (previously the state
        # was saved only after ``session.run()`` returned). The closure
        # resolves the live session lazily through
        # ``_closure_session_ref`` -- the session does not exist yet at
        # build time (same pattern as the re-probe closure above).
        # Disabled when no checkpoint dir was given.
        _round_ckpt_closure = None
        if args.checkpoint_dir != Path(""):
            _round_state_path = args.checkpoint_dir / DEFAULT_RUN_STATE_NAME

            def _save_round_checkpoint(round_index: int) -> None:
                live = _closure_session_ref.get("session")
                if live is None:
                    return
                args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
                _save_run_state_checkpoint(
                    session=live, path=_round_state_path,
                )
                _emit_progress(
                    {
                        "event": "checkpoint",
                        "path": str(_round_state_path),
                        "round": int(round_index),
                        "kind": "round_boundary",
                    }
                )

            _round_ckpt_closure = _save_round_checkpoint

        session = build_graph(
            config=config,
            train_loop=train_loop,
            corpus=train_corpus,
            val_corpus=val_corpus,
            metadata={"run_id": str(int(time.time()))},
            optimizer_factory=optimizer_factory,
            embed_aware_factory_kwargs=embed_aware_factory_kwargs,
            batch_plan_fn=_reprobe_closure,
            on_round_end=_round_ckpt_closure,
        )
        _closure_session_ref["session"] = session

        # ``build_graph`` builds its OWN ``session.net`` (the instance the
        # GrowthController docks / freezes / rolls back). The pre-built
        # ``train_loop`` was created around a SEPARATE placeholder net, so the
        # warm/grow phases would otherwise train one model while growth mutated
        # another. Re-point the loop at ``session.net`` (and its optimizer) so a
        # SINGLE model is trained AND grown. ``grad_guard.attach`` is a no-op
        # (clip reads ``self.net`` live), so no re-attach is required, but we do it
        # for the id-tracking bookkeeping.
        # ``build_graph`` constructs ``session.net`` on CPU; move it to the run
        # device IN-PLACE (so the optimizer's param references, built on the same
        # objects, stay valid -- only ``.data`` migrates) before any forward.
        session.net.to(device)
        train_loop.net = session.net
        train_loop.optimizer = session.optimizer
        if hasattr(train_loop.grad_guard, "attach"):
            try:
                train_loop.grad_guard.attach(session.net)
            except Exception:
                pass
        # Mechanical invariant: ONE model is trained AND grown. If a future edit
        # drops the net re-point, this fires immediately (and the end-to-end
        # tests/integration/test_grow_script.py run exercises it).
        assert train_loop.net is session.net, (
            "grow.py: train_loop must train the same net build_graph grows "
            "(single-model invariant)"
        )
        placeholder_optim = None  # noqa: F841 -- placeholder is now GC-eligible
        _seed_initial_batch_plan(
            session=session,
            batch_size=int(args.batch_size),
            seq_len=int(train_cfg.seq_len),
        )
        # FA-3 growth policy: FILL AT START. Before round 1 the engine
        # picks the largest micro-batch that fits (pure fill, accum=1) so
        # the first step already uses the GPU instead of the CLI default
        # ``--batch-size`` (on dim320 that default is 20x slower). CPU
        # runs (tests / EVOL_DEVICE=cpu) keep the seeded CLI plan. An
        # unfittable configuration at LAUNCH is an INVALID run (FA-4):
        # loud exit, never a silent shrink.
        if str(device) != "cpu" and torch.cuda.is_available():
            from evolutionai.training.batch_policy import apply_batch_plan

            try:
                _fill_plan = _fit_plan_via_engine(
                    net=session.net,
                    optimizer_factory=optimizer_factory,
                    seq_len=int(train_cfg.seq_len),
                    perf_fast=bool(args.perf_fast),
                    device=str(device),
                    micro_batch_high=micro_batch_high,
                    target_tokens=None,
                )
            except RuntimeError as exc:
                print(
                    f"grow.py: initial VRAM fill found no fitting plan -- "
                    f"invalid run (autofit plan FA-4): {exc}",
                    file=sys.stderr,
                )
                return 4
            apply_batch_plan(
                plan=_fill_plan,
                train_loop=session.train_loop,
                train_corpus=session.train_corpus,
                val_corpus=session.val_corpus,
                growth_controller=session.growth_controller,
            )
            _emit_progress(
                {
                    "event": "initial_fill",
                    "micro_batch": int(_fill_plan.micro_batch),
                    "accum_steps": int(_fill_plan.accum_steps),
                    "target_tokens_per_step": int(
                        _fill_plan.target_tokens_per_step
                    ),
                }
            )

        _emit_progress(
            {
                "event": "start",
                "device": str(device),
                "preset": args.preset,
                "vocab_size": int(vocab_size),
                "seq_len": int(seq_len),
                "batch_size": int(args.batch_size),
                "rounds": int(args.rounds),
                "warm_steps": int(args.warm_steps),
                "grow_steps": int(args.grow_steps),
                "val_steps": int(args.val_steps),
                "optimizer": args.optimizer,
                "embed_policy": args.embed_policy,
                "data_dir": str(args.data),
                "train_path": str(train_path),
                "dev_path": str(dev_path),
                "initial_n_blocks": int(len(session.net.blocks)),
            }
        )

        # ---- resume ----
        if args.resume is not None:
            if not args.resume.exists():
                print(
                    f"--resume path does not exist: {args.resume}", file=sys.stderr,
                )
                return 3
            _restore_run_state_checkpoint(session=session, path=args.resume)
            _emit_progress(
                {
                    "event": "resumed",
                    "ckpt": str(args.resume),
                    "round": int(session.growth_controller._round),  # noqa: SLF001
                    "warm_steps_done": int(
                        session.state_machine.warm_steps_done,
                    ),
                }
            )

        # ---- drive the engine ----
        val_history: list[float] = []
        # Graceful-stop channel (faz11-12 plan D-B): the same
        # ``<checkpoint_dir>/STOP`` sentinel the base runner honours.
        # ``EngineSM`` consults the flag between warm steps and between
        # growth rounds; combined with the F11-1 round-boundary
        # checkpoint the stopped run resumes with ``--resume``.
        if args.checkpoint_dir != Path(""):
            from evolutionai.runtime.stop_sentinel import StopSentinel

            _stop_sentinel = StopSentinel(args.checkpoint_dir)
            if _stop_sentinel.clear_stale():
                _emit_progress(
                    {
                        "event": "stale_stop_sentinel_cleared",
                        "path": str(_stop_sentinel.path),
                    }
                )
            _stop_seen = {"emitted": False}

            def stop_flag() -> bool:
                if _stop_sentinel.requested():
                    if not _stop_seen["emitted"]:
                        _stop_seen["emitted"] = True
                        _emit_progress(
                            {"event": "stop_requested", "source": "sentinel"}
                        )
                    return True
                return False
        else:
            stop_flag = lambda: False  # noqa: E731 -- no run dir, no channel

        def _on_val(val_loss: float) -> None:
            try:
                v = float(val_loss)
            except (TypeError, ValueError):
                return
            val_history.append(v)
            _emit_progress({"event": "val", "val_loss": v})

        t0 = time.perf_counter()
        try:
            report = session.run(stop_flag=stop_flag)
        except Exception as exc:
            print(f"scripts/grow.py: session.run raised: {exc!r}", file=sys.stderr)
            return 4
        elapsed = time.perf_counter() - t0

        # ---- closing checkpoint ----
        if args.checkpoint_dir != Path(""):
            args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            run_state_path = args.checkpoint_dir / DEFAULT_RUN_STATE_NAME
            try:
                _save_run_state_checkpoint(
                    session=session, path=run_state_path,
                )
                _emit_progress(
                    {"event": "checkpoint", "path": str(run_state_path)},
                )
            except Exception as exc:
                print(
                    f"scripts/grow.py: run_state checkpoint save failed: "
                    f"{exc!r}",
                    file=sys.stderr,
                )
                return 5

        _emit_progress(
            {
                "event": "done",
                "state": str(report.state),
                "warm_steps": int(report.warm_steps),
                "commits": int(report.growth_report.get("commits", 0)),
                "rollbacks": int(report.growth_report.get("rollbacks", 0)),
                "final_block_count": int(
                    report.growth_report.get("final_block_count", 0),
                ),
                "final_loss": float(report.growth_report.get("final_loss", float("nan"))),
                "val_evals": int(len(val_history)),
                "val_first": float(val_history[0]) if val_history else None,
                "val_last": float(val_history[-1]) if val_history else None,
                "elapsed_sec": float(elapsed),
                "peak_vram_mb": (
                    # reserved (not allocated): the caching allocator's high-water
                    # mark, which tracks what nvidia-smi reports for this process
                    # far better than allocated (the value to size a fill-the-GPU
                    # batch against).
                    round(torch.cuda.max_memory_reserved() / 1e6, 1)
                    if torch.cuda.is_available()
                    else 0.0
                ),
            }
        )
        return 0
    finally:
        global _telemetry_file_handle
        if _telemetry_file_handle is not None:
            try:
                _telemetry_file_handle.close()
            except Exception:
                pass
            _telemetry_file_handle = None
        _telemetry_jsonl_path = None


if __name__ == "__main__":
    sys.exit(main())
