#!/usr/bin/env python3
"""Real end-to-end training entrypoint on the tokenized corpus.

Wires the project's :class:`MindNetwork` together with the :class:`MemmapCorpus`
produced by ``scripts/prepare_data.py``, the default NorMuon optimizer, a
warmup-stable-decay learning-rate schedule, cross-entropy loss, and the NaN
gradient guard through the composition root
(:func:`evolutionai.orchestration.wiring.build_train_loop`). The optimizer is
built AFTER ``model.to(device)`` so its initialisation matches the device the
parameters live on (an optimizer built on CPU parameters and then re-bound to
GPU parameters would compute the wrong step size on the NorMuon 2D path).

The script is the production training entrypoint that the optimizer
campaigns target; ``scripts/run_profile.py`` remains the per-step
profiling tool and only feeds a synthetic corpus.

Device resolution goes through :func:`evolutionai.runtime.device.default_device`
so the script honours ``EVOL_DEVICE`` and CUDA availability in one place; no
module outside the composition root carries a ``torch.device("cuda")`` literal.

CLI::

    python3 scripts/train.py --steps 1000 --batch-size 4 \
        --eval-every 50 --ckpt-dir ./checkpoints --resume ./checkpoints/ckpt.pt

If ``data/data.bin`` (or the override ``--data-dir``) is missing, the script
exits non-zero with a clear instruction to run ``scripts/prepare_data.py``
first; the script does NOT silently fall back to a synthetic corpus.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import torch

# Lazy module-level handle for line-buffered JSONL telemetry; the
# harness reads JSONL, not stdout, to avoid BrokenPipeError on a closed
# pipe (plan §3 Stage 0).
_telemetry_file_handle: TextIO | None = None
_telemetry_jsonl_path: Path | None = None

DATA_DIR = Path("data")
TRAIN_BIN_NAME = "data.bin"
DEV_BIN_NAME = "dev.bin"
DEFAULT_CKPT_NAME = "ckpt.pt"

DEFAULT_PRESET = "cold"
DEFAULT_STEPS = 1000
DEFAULT_BATCH_SIZE = 4
DEFAULT_EVAL_EVERY = 50
DEFAULT_VAL_STEPS = 4
DEFAULT_SEED = 42
DEFAULT_OPTIMIZER = "normuon"

MIN_RUN_STEPS = 1

OPTIMIZER_CHOICES: tuple[str, ...] = (
    "embedding_aware",
    "normuon",
    "sf_normuon",
    "adamw",
)

# Real base model shape -- mirrors ``scripts/grow.py`` (dim 128, 4 blocks,
# 8 heads, head_dim 16). The ``--dim`` / ``--layers`` CLI flags default
# to these values so the cold-shape CLI behaviour is preserved. ``head_dim``
# is LOCKED at 64 (the Stage-2 head_dim) and ``n_heads`` is derived as
# ``dim // 64``; callers MUST pass ``dim % 64 == 0``.
BASE_DIM = 128
BASE_N_BLOCKS = 4


@dataclass
class TrainArgs:
    """Parsed CLI arguments for the train script."""

    steps: int = DEFAULT_STEPS
    batch_size: int = DEFAULT_BATCH_SIZE
    eval_every: int = DEFAULT_EVAL_EVERY
    ckpt_dir: Path = Path("./checkpoints")
    resume: Path | None = None
    data_dir: Path = DATA_DIR
    preset: str = DEFAULT_PRESET
    seed: int = DEFAULT_SEED
    val_steps: int = DEFAULT_VAL_STEPS
    perf_fast: bool = False
    dev: Path | None = None
    optimizer: str = DEFAULT_OPTIMIZER
    dim: int = BASE_DIM
    layers: int = BASE_N_BLOCKS
    telemetry_jsonl: Path | None = None


def parse_args(argv: list[str] | None = None) -> TrainArgs:
    """Parse command-line arguments into a :class:`TrainArgs`."""
    parser = argparse.ArgumentParser(
        description="Train the MindNetwork on the tokenized corpus.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_STEPS,
        help=f"Number of optimizer steps to run (default: {DEFAULT_STEPS}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Per-step batch size (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=DEFAULT_EVAL_EVERY,
        help=(
            "Periodic dev evaluation interval in steps; the loop also evaluates "
            f"on the LAST step of the run (default: {DEFAULT_EVAL_EVERY})."
        ),
    )
    parser.add_argument(
        "--ckpt-dir",
        type=Path,
        default=Path("./checkpoints"),
        help="Directory for periodic + closing checkpoints (default: ./checkpoints).",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Optional checkpoint path to restore before training starts.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help=f"Directory holding data.bin / dev.bin (default: {DATA_DIR}).",
    )
    parser.add_argument(
        "--dev",
        type=Path,
        default=None,
        help=(
            "Optional explicit path to the dev data.bin (overrides the "
            f"``{DEV_BIN_NAME}`` lookup under ``--data-dir``)."
        ),
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default=DEFAULT_OPTIMIZER,
        choices=OPTIMIZER_CHOICES,
        help=(
            "Optimizer factory to wire into the trainer. ``normuon`` is the "
            "default embedding-blind baseline (arm A of the lr_fusion study); "
            "``sf_normuon`` is schedule-free (the campaign winner -- plan §6); "
            "``embedding_aware`` is arm B (embed routed through AdamW); "
            "``adamw`` is the 10a/10b/10c fallback. "
            f"Default: {DEFAULT_OPTIMIZER}."
        ),
    )
    parser.add_argument(
        "--preset",
        type=str,
        default=DEFAULT_PRESET,
        choices=("cold", "warm", "dev"),
        help=(
            "Train preset (Layer 1 config; plan §3.9-B). One of cold / warm / dev "
            f"(default: {DEFAULT_PRESET})."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"RNG seed for the corpus sampler (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--val-steps",
        type=int,
        default=DEFAULT_VAL_STEPS,
        help=f"Number of dev batches per eval (default: {DEFAULT_VAL_STEPS}).",
    )
    parser.add_argument(
        "--perf-fast",
        action="store_true",
        default=False,
        help=(
            "Enable flag-controlled fast paths: Liger fused linear CE, "
            "activation checkpointing, and the Liger RMSNorm kernel where "
            "wired. Default off keeps training + A/B harness byte-identical."
        ),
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
    return TrainArgs(
        steps=int(parsed.steps),
        batch_size=int(parsed.batch_size),
        eval_every=int(parsed.eval_every),
        ckpt_dir=Path(parsed.ckpt_dir),
        resume=(Path(parsed.resume) if parsed.resume is not None else None),
        data_dir=Path(parsed.data_dir),
        dev=(Path(parsed.dev) if parsed.dev is not None else None),
        preset=str(parsed.preset),
        seed=int(parsed.seed),
        val_steps=int(parsed.val_steps),
        perf_fast=bool(parsed.perf_fast),
        optimizer=str(parsed.optimizer),
        dim=int(parsed.dim),
        layers=int(parsed.layers),
        telemetry_jsonl=(Path(parsed.telemetry_jsonl) if parsed.telemetry_jsonl is not None else None),
    )


def _resolve_corpus_paths(args: TrainArgs) -> tuple[Path, Path]:
    """Resolve the train + dev binary paths under ``--data-dir``.

    Returns the resolved paths; raises ``FileNotFoundError`` with an
    instruction to run ``scripts/prepare_data.py`` when either file is
    missing. The caller MUST treat the exception as a hard exit (no
    silent fallback to a synthetic corpus).

    ``--dev`` overrides the dev-path lookup so the harness and any caller
    that has the dev file at a non-default location does not need to
    copy it under ``--data-dir`` (Stage-0 Pareto harness; plan §3).
    """
    train_path = args.data_dir / TRAIN_BIN_NAME
    dev_path = args.dev if args.dev is not None else args.data_dir / DEV_BIN_NAME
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

    The single base architecture is the frozen ``BASE_RUN_SPEC`` hybrid
    (Genesis memory-hierarchy, qk_norm ON, ffn_mult=2, factorized
    embedding rank 192, fresh-build init policy), built through the SAME
    shared function as scripts/train_base.py and scripts/grow.py
    (``orchestration.wiring.build_base_network``). Only the runtime
    sizing (``--dim`` / ``--layers``) is overridden; ``head_dim`` is
    LOCKED at 64 and ``n_heads = dim // 64``.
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


def _emit_progress(event: dict) -> None:
    """Best-effort structured stdout logger for the train run.

    Output is a single JSON line per event so it is easy to parse from
    CI logs and does not collide with the human-readable banner
    printed by :func:`main`. The function intentionally uses
    ``print`` (not the logging package) so it works the same when
    the script is invoked under ``subprocess`` from the integration
    test (the test reads stdout to verify start vs end val-loss).

    When ``args.telemetry_jsonl`` is set, the same JSON line is ALSO
    appended to that file (line-buffered, flushed per write) so an
    external harness can parse per-step telemetry without depending
    on stdout.
    """
    line: str | None
    try:
        line = json.dumps(event, sort_keys=True)
    except (TypeError, ValueError):
        line = None
        print(f"train-event: {event!r}", flush=True)

    if line is not None:
        print(line, flush=True)

    # Mirror to the JSONL telemetry file when one is configured. The
    # file is opened lazily on the first event (avoids creating an
    # empty file when no events are emitted) and closed in ``main``'s
    # finally block. All I/O failures are swallowed so telemetry can
    # never abort the training loop.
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


class _JsonlTelemetrySink:
    """TelemetrySink adapter: loop events land on the SAME stdout/JSONL
    stream as every other train event (plan F0-6: per-block grad RMS +
    optimizer state metrics ride the existing telemetry channel).

    Duck-typed to the ``TelemetrySink`` contract (a single ``emit``);
    the script is the composition root, so wiring it here is legal.
    """

    def emit(self, event: dict) -> None:
        _emit_progress(dict(event))


def _save_checkpoint(
    store: "AtomicCheckpointStore",
    path: Path,
    net: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    extra: dict,
) -> Path:
    """Persist model + optimizer + step to ``path``.

    The ``AtomicCheckpointStore`` writes to a temp file, ``fsync``-s,
    then atomically renames into place; a crash mid-write never
    leaves a partial destination file (plan §3.6 invariant #5).
    """
    return store.save(path=path, net=net, optim=optimizer, scaler=None,
                       step=int(step), extra=dict(extra))


def main(argv: list[str] | None = None) -> int:
    """Train on the tokenized corpus; returns shell exit code."""
    args = parse_args(argv)

    if args.steps < 0:
        print(f"--steps must be >= 0, got {args.steps}", file=sys.stderr)
        return 2
    if args.batch_size < 1:
        print(f"--batch-size must be >= 1, got {args.batch_size}", file=sys.stderr)
        return 2
    if args.eval_every < 1:
        print(f"--eval-every must be >= 1, got {args.eval_every}", file=sys.stderr)
        return 2
    if args.val_steps < 1:
        print(f"--val-steps must be >= 1, got {args.val_steps}", file=sys.stderr)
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

    # Activate the module-level JSONL telemetry path; the handle is
    # closed in the finally block below so every exit path flushes.
    global _telemetry_jsonl_path
    _telemetry_jsonl_path = args.telemetry_jsonl
    try:
        try:
            train_path, dev_path = _resolve_corpus_paths(args)
        except FileNotFoundError as exc:
            print(f"scripts/train.py: {exc}", file=sys.stderr)
            return 3

        # Resolve the active device once; the model, optimizer, and the
        # runtime batches all live on it. The composition root does NOT
        # re-resolve (the call below is the single source of truth).
        from evolutionai.runtime.device import default_device

        device = default_device()

        # Resolve the train preset (Layer 1 config; plan §3.9-B).
        from evolutionai.config.presets import resolve_train
        from evolutionai.config.data import DataPrepPreset

        train_cfg = resolve_train(args.preset)
        data_cfg = DataPrepPreset()
        vocab_size = int(data_cfg.vocab_size)
        seq_len = int(train_cfg.seq_len)

        # Build model + move it to device BEFORE building the optimizer:
        # the NorMuon 2D path scales updates by sqrt(max(1, fan_out/fan_in))
        # and would compute the wrong step size if the parameters were on
        # a different device than the optimizer expects.
        torch.manual_seed(args.seed)
        net = _build_model(
            vocab_size=vocab_size,
            seq_len=seq_len,
            dim=int(args.dim),
            n_layers=int(args.layers),
        )
        net = net.to(device)

        # Build the optimizer AFTER model.to(device). ``--optimizer`` selects
        # the factory (plan §3.6 + §6); ``sf_normuon`` pairs with
        # ``schedule=None`` below (mirrors ``scripts/grow.py``).
        if args.optimizer == "sf_normuon":
            from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory

            optimizer_factory = SFNorMuonFactory()
        elif args.optimizer == "adamw":
            from evolutionai.training.optimizer.adamw import AdamWFactory

            optimizer_factory = AdamWFactory()
        elif args.optimizer == "embedding_aware":
            from evolutionai.training.optimizer.embedding_aware_normuon import (
                EmbeddingAwareNormuonFactory,
            )
            from evolutionai.training.optimizer.normuon import NormuonFactory as _NF

            embed_pids = {
                id(p)
                for n, p in net.named_parameters()
                if ("embed" in n) or ("lm_head" in n)
            }
            optimizer_factory = EmbeddingAwareNormuonFactory(
                embed_params=embed_pids,
                embed_policy="adam_route",
                embed_lr_mult=1.0,
            )
            del _NF
        else:  # normuon
            from evolutionai.training.optimizer.normuon import NormuonFactory

            optimizer_factory = NormuonFactory()

        optimizer = optimizer_factory.build(
            net, lr=float(train_cfg.lr), new_params=None,
            weight_decay=float(train_cfg.weight_decay),
        )

        # LR schedule: Wsd (the default ``TrainConfig.schedule_kind``).
        # ``total_steps`` is the full optimizer-step budget; warmup is a
        # small fraction so the early gradient signal is not muted by an
        # over-aggressive peak LR. ``sf_normuon`` is schedule-free: no LR
        # clobber in ``TrainLoopImpl`` (Stage-P wiring).
        from evolutionai.training.schedule.wsd import Wsd

        total_steps = max(args.steps, MIN_RUN_STEPS)
        plateau_end = max(1, total_steps * 8 // 10)
        warmup = int(min(train_cfg.warmup_steps, plateau_end))
        schedule = (
            None
            if args.optimizer == "sf_normuon"
            else Wsd(
                max_lr=float(train_cfg.lr),
                warmup=warmup,
                total_steps=int(total_steps),
            )
        )

        # Loss + NaN gradient guard.
        from evolutionai.training.losses import CrossEntropyLoss
        from evolutionai.training.grad_guard import NaNGuard

        loss_fn = CrossEntropyLoss()
        grad_guard = NaNGuard()

        # Build the read-only training and held-out corpora.
        from evolutionai.data.corpus import MemmapCorpus

        train_corpus = MemmapCorpus(train_path, vocab_size=vocab_size)
        train_corpus.set_seq_len(seq_len)
        train_corpus.batch_size = int(args.batch_size)

        val_corpus = MemmapCorpus(dev_path, vocab_size=vocab_size)
        val_corpus.set_seq_len(seq_len)
        val_corpus.batch_size = int(args.batch_size)

        # FIXED-PLAN policy (autofit plan FA-3): train.py is the DEV
        # entrypoint -- ``--batch-size`` keeps its plain meaning and no
        # VRAM probe runs here. The plan still goes through the central
        # batch math (``build_batch_plan`` below). Serious runs are
        # scripts/train_base.py by definition (FILL policy through
        # ``wiring.autofit_batch_plan``).

        # Optional resume: restore model + optimizer + step from a previous run.
        # The RNG payload (torch CPU/CUDA + the loop's sampler) is applied
        # AFTER the loop is built below, so the continuation is byte-exact.
        start_step = 0
        restored_extra: dict = {}
        if args.resume is not None:
            if not args.resume.exists():
                print(f"--resume path does not exist: {args.resume}", file=sys.stderr)
                return 3
            from evolutionai.training.checkpoint import AtomicCheckpointStore

            store = AtomicCheckpointStore()
            restored = store.load(path=args.resume, net=net, optim=optimizer, scaler=None)
            start_step = int(restored.get("step", 0))
            restored_extra = dict(restored.get("extra", {}) or {})
            _emit_progress(
                {
                    "event": "resumed",
                    "ckpt": str(args.resume),
                    "step": int(start_step),
                }
            )

        # Composition root: build the wired TrainLoopImpl. The factory
        # honours the eval_every plumbing + the val_corpus injection so
        # the periodic dev evaluation is the loop's own contract, not a
        # post-hoc callback bolted on.
        from evolutionai.orchestration.wiring import build_train_loop
        from evolutionai.training.batch_policy import build_batch_plan

        accum_steps = build_batch_plan(
            target_tokens=int(args.batch_size) * int(train_cfg.seq_len),
            micro_batch=int(args.batch_size),
            seq_len=int(train_cfg.seq_len),
        ).accum_steps

        loop = build_train_loop(
            net=net,
            corpus=train_corpus,
            optimizer=optimizer,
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
            telemetry_sink=_JsonlTelemetrySink(),
        )

        # Byte-exact resume (plan F0-3): re-arm torch CPU/CUDA RNG and the
        # loop's batch-sampler RNG from the checkpoint payload so the
        # continuation draws the exact same batch sequence.
        from evolutionai.training.periodic_checkpoint import PeriodicCheckpointDriver

        if restored_extra:
            PeriodicCheckpointDriver.apply_rng(restored_extra, loop)

        _emit_progress(
            {
                "event": "start",
                "device": str(device),
                "preset": args.preset,
                "vocab_size": int(vocab_size),
                "seq_len": int(seq_len),
                "batch_size": int(args.batch_size),
                "steps": int(args.steps),
                "eval_every": int(args.eval_every),
                "data_dir": str(args.data_dir),
                "train_path": str(train_path),
                "dev_path": str(dev_path),
            }
        )

        # Telemetry hooks: log every progress snapshot to stdout and
        # forward dev-loss events to the same channel. The hooks wrap
        # ``_emit_progress`` in a ``try`` so a downstream logging
        # regression cannot kill the training loop. On resume the val
        # history continues from the checkpointed one.
        val_history: list[float] = [
            float(v) for v in restored_extra.get("val_history", []) or []
        ]

        def _on_progress(snap: "object") -> None:
            try:
                _emit_progress(
                    {
                        "event": "step",
                        "step": int(getattr(snap, "step", -1)),
                        "loss": float(getattr(snap, "loss", float("nan"))),
                        "lr": float(getattr(snap, "lr", 0.0)),
                    }
                )
            except (AttributeError, TypeError, ValueError):
                pass

        def _on_val(val_loss: float) -> None:
            try:
                v = float(val_loss)
            except (TypeError, ValueError):
                return
            val_history.append(v)
            _emit_progress({"event": "val", "val_loss": v})

        # Drive the run through the wall-clock periodic checkpoint driver
        # (plan F0-3): ``run_segment`` is called in slices sized from the
        # measured sec/step so an atomic checkpoint lands every
        # SAVE_INTERVAL_S (1800 s spec constant, not a flag) with K=2
        # rotation. The checkpoint payload carries the RNG states + the
        # run metadata below so a resume is byte-exact.
        from evolutionai.training.checkpoint import AtomicCheckpointStore

        tokens_per_step = (
            int(args.batch_size) * int(train_cfg.seq_len) * int(accum_steps)
        )

        def _ckpt_extra(step: int) -> dict:
            return {
                "preset": args.preset,
                "vocab_size": int(vocab_size),
                "seq_len": int(seq_len),
                "batch_size": int(args.batch_size),
                "eval_every": int(args.eval_every),
                "device": str(device),
                "accum_steps": int(accum_steps),
                "target_tokens_per_step": int(tokens_per_step),
                "consumed_tokens": int(step) * int(tokens_per_step),
                "val_history": [float(v) for v in val_history],
            }

        def _on_saved(path: Path, step: int) -> None:
            _emit_progress(
                {
                    "event": "checkpoint",
                    "path": str(path),
                    "step": int(step),
                    "kind": "periodic",
                }
            )

        args.ckpt_dir.mkdir(parents=True, exist_ok=True)
        driver = PeriodicCheckpointDriver(
            loop=loop,
            store=AtomicCheckpointStore(),
            net=net,
            optimizer=optimizer,
            ckpt_dir=args.ckpt_dir,
            extra_fn=_ckpt_extra,
            on_saved=_on_saved,
        )

        # ``steps`` is the number of optimizer steps AFTER the resumed
        # position; the loop owns the step counter.
        run_steps = max(int(args.steps) - start_step, 0)
        if run_steps == 0:
            _emit_progress({"event": "noop", "reason": "already at requested step"})
        else:
            t0 = time.perf_counter()
            seg = driver.run(
                total_steps=run_steps,
                start_step=start_step,
                on_progress=_on_progress,
                on_val=_on_val,
            )
            elapsed = time.perf_counter() - t0
            if not math.isfinite(seg.closing_loss):
                print(
                    f"scripts/train.py: closing_loss is non-finite ({seg.closing_loss!r}); aborting",
                    file=sys.stderr,
                )
                return 4

        # Closing checkpoint (always written when steps > 0). Carries the
        # same runtime payload (RNG included) as the periodic saves so a
        # follow-up run resuming from it is also byte-exact.
        if int(args.steps) > 0:
            store = AtomicCheckpointStore()
            ckpt_path = args.ckpt_dir / DEFAULT_CKPT_NAME
            _save_checkpoint(
                store=store,
                path=ckpt_path,
                net=net,
                optimizer=optimizer,
                step=int(start_step + run_steps),
                extra=driver.runtime_extra(int(start_step + run_steps)),
            )
            _emit_progress({"event": "checkpoint", "path": str(ckpt_path)})

        _emit_progress(
            {
                "event": "done",
                "steps_used": int(run_steps),
                "closing_loss": float(seg.closing_loss) if int(args.steps) > 0 else 0.0,
                "val_evals": int(len(val_history)),
                "val_first": float(val_history[0]) if val_history else None,
                "val_last": float(val_history[-1]) if val_history else None,
                "elapsed_sec": float(elapsed) if int(args.steps) > 0 else 0.0,
            }
        )
    finally:
        global _telemetry_file_handle
        if _telemetry_file_handle is not None:
            try:
                _telemetry_file_handle.close()
            except Exception:
                pass
            _telemetry_file_handle = None
        _telemetry_jsonl_path = None
    return 0


if __name__ == "__main__":
    sys.exit(main())
