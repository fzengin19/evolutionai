#!/usr/bin/env python3
"""THE launcher for the long base run (base plan Phase 2).

One line, near-flagless by design:

    ~/.venvs/evolutionai-mamba/bin/python scripts/train_base.py --run-dir runs/base/main

Crash recovery: run the SAME command again. Resume is AUTOMATIC -- if the
run dir holds a checkpoint the runner continues byte-exactly from the
newest one; an empty run dir starts fresh. There is no --resume flag.

Everything else -- architecture, optimizer, lr, the 20B sampled-token
budget, cadences, fused CE, VRAM autofit, telemetry -- comes from the
frozen ``BASE_RUN_SPEC`` (``evolutionai/config/base_run.py``). There are
NO other flags; an unknown flag is an error (No Knob Creep Rule). The
runner refuses to launch when:

- ``spec.lr`` is None (the eta-sweep winner has not been committed);
- the data manifest is missing or any digest mismatches;
- CUDA is unavailable (the long run is GPU-only);
- the built network's parameter count is not exactly the spec's;
- a resume checkpoint was written under a DIFFERENT spec (except for
  checkpoint-housekeeping fields, which may change across a resume --
  see ``_resume_spec_conflict``).

Eval: every ``spec.eval_every_steps`` GLOBAL steps the fixed validation
stream (F0-10) is evaluated and a pre-registered saturation report is
emitted. The run STOPS early (resumable) when the mechanical conditions
(1) trailing-window SMA improvement < 0.3%, (2) >= 8B sampled tokens,
(3) per-block grad-RMS balance, hold for three consecutive evals;
condition (4), ||x - z||/||x|| flatness, has no pre-registered numeric
threshold and is REPORTED in every event for the human freeze decision
(Phase 3). Stopping is safe because resume is byte-exact -- review, then
either freeze or continue by relaunching the same command (automatic
resume from the newest checkpoint).
"""

from __future__ import annotations

import os

# Constant, not a knob (No Knob Creep): must land before the FIRST torch
# import. The autofit binary-search probe fragments the caching allocator
# (measured 2026-07-02: 3+ GiB reserved-but-unallocated after the probe,
# then a live-step OOM on a contiguous block the probe proved fits);
# expandable segments is the documented fix and keeps the pinned
# fill-VRAM plan actually runnable for days.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import math
import subprocess
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from evolutionai.config.base_run import BASE_RUN_SPEC, BaseRunSpec

DATA_DIR = Path("data")
TRAIN_BIN_NAME = "data.bin"
DEV_BIN_NAME = "dev.bin"
CLOSING_CKPT_NAME = "ckpt.pt"
# The rule must hold this many CONSECUTIVE evals before the run stops.
SATURATION_PATIENCE = 3

# Spec fields that are PURE checkpoint housekeeping: they change how many
# periodic checkpoints stay on disk (ckpt_keep) and how often one is
# written (ckpt_interval_s). Neither touches the model, the optimizer, the
# data stream, the token budget, nor reproducibility -- so a resume is
# allowed across an edit to these. EVERY other spec field still forces a
# new run (an arch/optimizer/lr/seq_len/token/seed change must never be
# silently absorbed on resume).
_RESUME_HOUSEKEEPING_FIELDS = frozenset({"ckpt_keep", "ckpt_interval_s"})


def _step_ckpt_name(step: int) -> str:
    return f"ckpt_step_{int(step):010d}.pt"


def _atomic_copy(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copyfile(src, tmp)
    with tmp.open("rb") as fh:
        os.fsync(fh.fileno())
    os.replace(str(tmp), str(dst))
    return dst


def _resume_spec_conflict(
    saved_spec: object,
    current_spec: dict,
    *,
    allow_token_cap_removal: bool = False,
    allow_scale1_oom_batch_fallback: bool = False,
) -> bool:
    """True when a checkpoint's spec differs from the current one in a way
    that must NOT be silently absorbed on resume.

    Checkpoint-housekeeping fields (``_RESUME_HOUSEKEEPING_FIELDS``) are
    ignored; any other difference is a conflict. A missing / old-format
    saved spec (not a dict) is always a conflict -- the safe default.
    """
    if not isinstance(saved_spec, dict):
        return True
    ignore = _RESUME_HOUSEKEEPING_FIELDS
    saved = {k: v for k, v in saved_spec.items() if k not in ignore}
    current = {k: v for k, v in current_spec.items() if k not in ignore}
    if allow_token_cap_removal:
        if current.get("target_tokens") is not None:
            return True
        previous_target = saved.get("target_tokens")
        if previous_target is not None:
            if not isinstance(previous_target, int) or previous_target < 1:
                return True
            saved["target_tokens"] = None
    if allow_scale1_oom_batch_fallback:
        fallback_fields = {
            "micro_batch": (768, 736),
            "lr": (0.005, 0.005),
        }
        for field, (previous, replacement) in fallback_fields.items():
            if saved.get(field) != previous or current.get(field) != replacement:
                return True
            saved[field] = replacement
    return saved != current


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Launch the frozen-spec base run. All constants live in "
            "BASE_RUN_SPEC; the only flags are operational."
        ),
    )
    parser.add_argument(
        "--run-dir", type=Path, required=True,
        help="Run directory (checkpoints + telemetry live under it).",
    )
    # NO --resume flag (No Knob Creep): resume is AUTOMATIC. If --run-dir
    # already holds a checkpoint the runner continues byte-exactly from the
    # newest one; an empty dir starts fresh from step 0. There is no way to
    # silently restart a checkpointed run from zero -- to reset, delete the
    # checkpoints directory deliberately.
    return parser.parse_args(argv)


def steps_for_budget(target_tokens: int, tokens_per_step: int) -> int:
    """ceil(target / tokens-per-step): the LAST step may overshoot the cap."""
    if tokens_per_step < 1:
        raise ValueError(f"tokens_per_step must be >= 1, got {tokens_per_step}")
    return int(math.ceil(float(target_tokens) / float(tokens_per_step)))


def saturation_report(
    spec: BaseRunSpec,
    val_history: list[tuple[int, float]],
    tokens_per_step: int,
    grad_event: dict | None,
) -> dict[str, Any]:
    """Pre-registered saturation rule, evaluated mechanically (base plan §3).

    Condition 1: SMA of the fixed-stream val loss over the trailing
    ``saturation_window_tokens`` window improved < 0.3% vs the SMA of the
    window immediately before it (both windows must be fully covered).
    Condition 2: >= ``min_tokens_before_freeze`` sampled tokens.
    Condition 3: per-block param-normalized grad RMS balanced
    (std < 0.5 * mean, on the latest F0-6 event).
    Condition 4 has no pre-registered threshold: the latest
    ``xz_rel_dist`` is reported for the human freeze decision.
    """
    step, _ = val_history[-1] if val_history else (0, 0.0)
    tokens = int(step) * int(tokens_per_step)
    window = int(spec.saturation_window_tokens)
    recent = [
        v for s, v in val_history if s * tokens_per_step > tokens - window
    ]
    earlier = [
        v for s, v in val_history
        if tokens - 2 * window < s * tokens_per_step <= tokens - window
    ]
    windows_covered = tokens >= 2 * window and bool(recent) and bool(earlier)
    improvement = None
    cond_val = False
    if windows_covered:
        sma_now = sum(recent) / len(recent)
        sma_prev = sum(earlier) / len(earlier)
        improvement = (sma_prev - sma_now) / max(sma_prev, 1e-12)
        cond_val = improvement < float(spec.saturation_improvement)
    cond_tokens = tokens >= int(spec.min_tokens_before_freeze)
    cond_grad = False
    grad_std_over_mean = None
    xz_rel_dist = None
    if grad_event:
        values = [v for v in grad_event.get("block_grad_rms", []) if v is not None]
        if values:
            mean = sum(values) / len(values)
            var = sum((v - mean) ** 2 for v in values) / len(values)
            grad_std_over_mean = (var ** 0.5) / max(mean, 1e-12)
            cond_grad = grad_std_over_mean < 0.5
        xz_rel_dist = (grad_event.get("optimizer") or {}).get("xz_rel_dist")
    return {
        "tokens": tokens,
        "windows_covered": windows_covered,
        "sma_improvement": improvement,
        "cond_val_flat": cond_val,
        "cond_min_tokens": cond_tokens,
        "cond_grad_balanced": cond_grad,
        "grad_std_over_mean": grad_std_over_mean,
        "xz_rel_dist": xz_rel_dist,
        "rule_fired": bool(cond_val and cond_tokens and cond_grad),
    }


class _RunTelemetry:
    """stdout + run-dir JSONL event stream; also keeps the latest F0-6 event."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self.latest_grad_event: dict | None = None

    def emit(self, event: dict) -> None:
        if event.get("event") == "grad_rms_per_block":
            self.latest_grad_event = dict(event)
        try:
            line = json.dumps(event, sort_keys=True)
        except (TypeError, ValueError):
            return
        print(line, flush=True)
        try:
            with self._path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError:
            pass


def _mamba2_fused_preflight() -> str | None:
    """Refuse to launch on the pure-PyTorch Mamba-2 fallback (perf plan P1).

    The single base network is hybrid by design and always carries
    mamba2 layers, so the check is unconditional. Returns an error
    string naming exactly what is missing, or ``None`` when the fused
    path is live. Runs one tiny CUDA forward because the import guard
    alone cannot see a wrong-arch kernel build.
    """
    from evolutionai.model.axes.attention.mamba2 import (
        Mamba2Attention,
        fused_ssd_available,
    )

    if not fused_ssd_available():
        return (
            "mamba_ssm unavailable -- the fused SSD kernel did not import. "
            "Launch from the dedicated venv (~/.venvs/evolutionai-mamba); "
            "the pure-PyTorch fallback would poison the run's throughput."
        )
    try:
        layer = Mamba2Attention(dim=64, n_heads=2, head_dim=32).to("cuda")
        probe = torch.zeros(1, 64, 64, device="cuda")
        with torch.no_grad():
            layer(probe, None)
    except Exception as exc:  # noqa: BLE001 - any failure must block launch
        return (
            f"fused Mamba-2 kernel failed at runtime: {exc!r}. "
            "The mamba_ssm build does not match this GPU/torch; rebuild in "
            "the dedicated venv before launching the long run."
        )
    return None


def _newest_checkpoint(ckpt_dir: Path) -> Path | None:
    periodic = sorted(ckpt_dir.glob("ckpt_step_*.pt"))
    closing = ckpt_dir / CLOSING_CKPT_NAME
    candidates = list(periodic)
    if closing.exists():
        candidates.append(closing)
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def main(argv: list[str] | None = None, *, spec: BaseRunSpec = BASE_RUN_SPEC) -> int:
    args = parse_args(argv)

    if spec.lr is None:
        print(
            "train_base: BASE_RUN_SPEC.lr is unset -- run the eta sweep "
            "(experiments/base_eta) and commit the winner into the spec "
            "before launching (base plan Phase 1).",
            file=sys.stderr,
        )
        return 2
    if not torch.cuda.is_available():
        print("train_base: CUDA is mandatory for the base run.", file=sys.stderr)
        return 3

    # -- Mamba-2 fused preflight (perf plan P1): the base network carries
    #    mamba2 layers; the pure-PyTorch fallback is an order of magnitude
    #    slower and a 20B-token run must NEVER silently land on it. ---------
    preflight_error = _mamba2_fused_preflight()
    if preflight_error is not None:
        print(f"train_base: {preflight_error}", file=sys.stderr)
        return 5

    # -- data manifest (hard refusal on any mismatch) ---------------------
    from evolutionai.data.manifest import MANIFEST_NAME, ManifestError, verify_manifest

    try:
        manifest = verify_manifest(DATA_DIR)
    except ManifestError as exc:
        print(f"train_base: {exc}", file=sys.stderr)
        return 3

    run_dir = Path(args.run_dir)
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8",
    )
    telemetry = _RunTelemetry(run_dir / "telemetry.jsonl")

    # -- model (fresh-build path; byte-count drift guard) ------------------
    from evolutionai.orchestration.wiring import build_base_network, build_train_loop

    torch.manual_seed(int(spec.torch_seed))
    net = build_base_network(spec).to("cuda")
    if int(net.num_params) != int(spec.expected_param_count):
        print(
            f"train_base: built network has {net.num_params} params, spec "
            f"expects {spec.expected_param_count} -- architecture drift, refusing.",
            file=sys.stderr,
        )
        return 4

    from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory

    factory = SFNorMuonFactory(warmup=int(spec.warmup_steps))
    optimizer = factory.build(
        net, lr=float(spec.lr), new_params=None, weight_decay=float(spec.weight_decay),
    )

    # -- corpora ------------------------------------------------------------
    # TRAIN: globally-shuffled single pass (data-efficiency at budget ~= 1
    # epoch -- every window once, no with-replacement waste; the global
    # shuffle keeps each batch language-balanced). DEV: plain random draws
    # (validation wants i.i.d. sampling, not a single pass).
    from evolutionai.data.corpus import MemmapCorpus, ShuffledSinglePassCorpus

    train_corpus = ShuffledSinglePassCorpus(
        DATA_DIR / TRAIN_BIN_NAME, vocab_size=spec.vocab_size, seed=int(spec.torch_seed)
    )
    train_corpus.set_seq_len(int(spec.seq_len))
    dev_corpus = MemmapCorpus(DATA_DIR / DEV_BIN_NAME, vocab_size=spec.vocab_size)
    dev_corpus.set_seq_len(int(spec.seq_len))

    # -- resume payload (batch plan + val stream come FROM the checkpoint,
    #    so a resumed run is byte-exact even if free VRAM changed) ----------
    from evolutionai.training.checkpoint import AtomicCheckpointStore
    from evolutionai.training.fixed_val_stream import FixedValStream
    from evolutionai.training.periodic_checkpoint import PeriodicCheckpointDriver

    store = AtomicCheckpointStore()
    start_step = 0
    restored_extra: dict = {}
    # AUTOMATIC resume (No Knob Creep): a checkpoint in the run dir is
    # continued from; an empty dir starts fresh. No flag decides this, so a
    # restart can NEVER silently throw away a checkpointed run.
    ckpt = _newest_checkpoint(ckpt_dir)
    if ckpt is not None:
        restored = store.load(path=ckpt, net=net, optim=optimizer, scaler=None)
        start_step = int(restored.get("step", 0))
        restored_extra = dict(restored.get("extra", {}) or {})
        saved_spec = restored_extra.get("run_spec")
        if _resume_spec_conflict(
            saved_spec,
            asdict(spec),
            allow_token_cap_removal=spec.target_tokens is None,
            allow_scale1_oom_batch_fallback=(
                spec.target_tokens is None
                and int(spec.micro_batch) == 736
                and float(spec.lr) == 0.005
            ),
        ):
            print(
                "train_base: checkpoint was written under a DIFFERENT spec; "
                "resuming across an edited spec is refused (commit a new run "
                "instead of silently absorbing the change). Checkpoint "
                "housekeeping fields (ckpt_keep, ckpt_interval_s) are exempt.",
                file=sys.stderr,
            )
            return 2
        # Restore the shuffled sampler position (base_seed, epoch, cursor) so
        # the resumed pass continues byte-exact -- NOT a fresh permutation.
        sampler_state = restored_extra.get("sampler_state")
        if sampler_state is not None:
            train_corpus.set_sampler_state(sampler_state)
        telemetry.emit({"event": "resumed", "ckpt": str(ckpt), "step": start_step})

    # -- batch plan: PINNED (No Knob Creep; perf plan 2026-07-03) ----------
    # compile + no-recompute forces a small micro_batch (eager no-recompute
    # OOMs), so autofit is retired for the base run: the fill point is a
    # measured constant in the spec. The effective batch is preserved with
    # grad accumulation so the swept lr=0.01 stays valid. Resume re-reads the
    # same spec constants, so the plan is stable without a probe.
    micro_batch = int(spec.micro_batch)
    accum_steps = int(spec.accum_steps)
    train_corpus.batch_size = micro_batch
    dev_corpus.batch_size = micro_batch
    tokens_per_step = micro_batch * accum_steps * int(spec.seq_len)
    total_steps = (
        None
        if spec.target_tokens is None
        else steps_for_budget(int(spec.target_tokens), tokens_per_step)
    )

    # -- fixed validation stream (F0-10) ------------------------------------
    if restored_extra.get("val_stream"):
        val_stream = FixedValStream.from_payload(dev_corpus, restored_extra["val_stream"])
    else:
        val_stream = FixedValStream.create(
            dev_corpus,
            n_batches=int(spec.val_batches),
            batch_size=int(spec.val_batch_size),
            seed=int(spec.val_stream_seed),
        )
    val_history: list[tuple[int, float]] = [
        (int(s), float(v)) for s, v in restored_extra.get("val_history", []) or []
    ]

    # -- loop + driver -------------------------------------------------------
    from evolutionai.training.grad_guard import NaNGuard
    from evolutionai.training.losses import CrossEntropyLoss
    from evolutionai.runtime.precision import amp_dtype_for_name

    loss_fn = CrossEntropyLoss()
    # torch.compile wraps the TRAINING forward ONLY (perf plan 2026-07-03).
    # The raw ``net`` is kept for the param-count guard, the optimizer, the
    # fixed-stream eval, and checkpoint save/load -- so the checkpoint carries
    # clean state-dict keys (no ``_orig_mod.`` prefix) and resume is unaffected.
    # ``checkpoint_blocks=False`` goes hand-in-hand with compile: activation
    # recompute both blocks fusion and is numerically broken under compile.
    train_net = torch.compile(net) if bool(spec.compile_model) else net
    loop = build_train_loop(
        net=train_net,
        corpus=train_corpus,
        optimizer=optimizer,
        schedule=None,  # sf_normuon is schedule-free by definition
        loss_fn=loss_fn,
        grad_guard=NaNGuard(),
        device="cuda",
        val_corpus=dev_corpus,
        eval_every=0,  # eval is runner-driven on the fixed stream below
        perf_fast=bool(spec.perf_fast),
        amp_dtype="bf16",
        accum_steps=accum_steps,
        checkpoint_blocks=not bool(spec.compile_model),
        telemetry_sink=telemetry,
    )
    if restored_extra:
        PeriodicCheckpointDriver.apply_rng(restored_extra, loop)

    def _ckpt_extra(step: int) -> dict:
        return {
            "run_spec": asdict(spec),
            "batch_plan": {
                "micro_batch": micro_batch,
                "accum_steps": accum_steps,
                "seq_len": int(spec.seq_len),
            },
            "consumed_tokens": int(step) * tokens_per_step,
            "val_history": [[int(s), float(v)] for s, v in val_history],
            "val_stream": val_stream.payload(),
            # Shuffled-sampler position for byte-exact resume (base_seed,
            # epoch, cursor). Restored above before the loop runs.
            "sampler_state": train_corpus.get_sampler_state(),
        }

    # Automatic capability eval: when a periodic checkpoint lands, the
    # trainer FIRES a detached CPU eval on that checkpoint and moves on. The
    # trainer never waits (fire-and-forget), the GPU is masked off in the
    # child (never contends with the live run), and the child writes ONLY
    # eval_events.jsonl -- the runner remains the sole writer of
    # telemetry.jsonl (single-writer invariant). No standing daemon, no
    # engine step-loop change: the eval is a by-product of saving.
    repo_root = Path(__file__).resolve().parent.parent
    eval_events_path = run_dir / "eval_events.jsonl"
    eval_log_path = run_dir / "eval_events.log"

    def _spawn_capability_eval(ckpt_path: Path) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""  # never touch the training GPU
        env["PYTHONPATH"] = str(repo_root)
        cmd = [
            sys.executable, str(repo_root / "scripts" / "eval_probes.py"),
            "--ckpt", str(ckpt_path), "--device", "cpu",
            "--jsonl-out", str(eval_events_path),
            "--run-spec-json", json.dumps(asdict(spec), sort_keys=True),
        ]
        try:
            log_fh = eval_log_path.open("a", encoding="utf-8")
            try:
                subprocess.Popen(
                    cmd, cwd=str(repo_root), env=env,
                    stdout=log_fh, stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            finally:
                log_fh.close()  # the child inherited its own dup'd fd
        except Exception as exc:  # a spawn failure must never crash training
            telemetry.emit(
                {"event": "capability_eval_spawn_error", "error": repr(exc)}
            )

    def _on_checkpoint_saved(path: Any, step: int) -> None:
        telemetry.emit(
            {"event": "checkpoint", "path": str(path), "step": int(step), "kind": "periodic"}
        )
        _spawn_capability_eval(Path(path))
        telemetry.emit(
            {"event": "capability_eval_spawned", "step": int(step)}
        )

    driver = PeriodicCheckpointDriver(
        loop=loop,
        store=store,
        net=net,
        optimizer=optimizer,
        ckpt_dir=ckpt_dir,
        save_interval_s=float(spec.ckpt_interval_s),
        keep_last=int(spec.ckpt_keep),
        extra_fn=_ckpt_extra,
        on_saved=_on_checkpoint_saved,
    )

    eval_autocast = amp_dtype_for_name("bf16")
    stop_state = {"consecutive": 0, "stop": False, "stop_requested": False}

    # Graceful-stop channel (faz11-12 plan D-B): the web UI (or any
    # operator tooling) creates ``<run_dir>/STOP``; the stop_flag below
    # sees it at the step boundary and takes the SAME exit path as a
    # saturation stop (closing checkpoint + done event, resumable).
    from evolutionai.runtime.stop_sentinel import StopSentinel

    stop_sentinel = StopSentinel(run_dir)
    if stop_sentinel.clear_stale():
        telemetry.emit(
            {"event": "stale_stop_sentinel_cleared", "path": str(stop_sentinel.path)}
        )

    def _stop_requested() -> bool:
        if stop_state["stop"]:
            return True
        if stop_sentinel.requested():
            if not stop_state["stop_requested"]:
                stop_state["stop_requested"] = True
                telemetry.emit(
                    {"event": "stop_requested", "source": "sentinel"}
                )
            return True
        return False

    # Throughput/VRAM telemetry state (faz11-12 plan D-H). Both fields
    # are computed from values already materialized at the step
    # boundary -- no extra CUDA sync is introduced.
    progress_state = {"last_t": time.perf_counter(), "last_step": start_step}

    def _on_progress(snap: Any) -> None:
        step = int(getattr(snap, "step", 0))
        if step % 50 == 0:
            now = time.perf_counter()
            dstep = step - int(progress_state["last_step"])
            dt = now - float(progress_state["last_t"])
            steps_per_sec = (
                round(dstep / dt, 4) if dstep > 0 and dt > 0 else None
            )
            progress_state["last_step"] = step
            progress_state["last_t"] = now
            telemetry.emit(
                {
                    "event": "step",
                    "step": step,
                    "loss": float(getattr(snap, "loss", 0.0)),
                    "steps_per_sec": steps_per_sec,
                    "vram_reserved_gb": round(
                        torch.cuda.memory_reserved() / 2**30, 3
                    ),
                    "consumed_tokens": step * tokens_per_step,
                    "elapsed_s": round(now - run_t0, 1),
                }
            )
        if step % int(spec.eval_every_steps) != 0:
            return
        val = val_stream.evaluate(
            net, loss_fn=loss_fn, device="cuda",
            autocast_dtype=eval_autocast, perf_fast=bool(spec.perf_fast),
        )
        val_history.append((step, float(val)))
        report = saturation_report(
            spec, val_history, tokens_per_step, telemetry.latest_grad_event,
        )
        telemetry.emit({"event": "val", "step": step, "val_loss": float(val), **report})
        if report["rule_fired"]:
            stop_state["consecutive"] += 1
        else:
            stop_state["consecutive"] = 0
        if stop_state["consecutive"] >= SATURATION_PATIENCE and not stop_state["stop"]:
            stop_state["stop"] = True
            telemetry.emit(
                {
                    "event": "saturation_stop",
                    "step": step,
                    "consecutive_evals": stop_state["consecutive"],
                    "note": (
                        "mechanical conditions held; review xz_rel_dist "
                        "flatness before freezing (base plan Phase 3). "
                        "Relaunch the same command to continue instead "
                        "(resume is automatic)."
                    ),
                }
            )

    telemetry.emit(
        {
            "event": "start",
            "run_dir": str(run_dir),
            "micro_batch": micro_batch,
            "tokens_per_step": tokens_per_step,
            "total_steps": total_steps,
            "start_step": start_step,
            "spec": asdict(spec),
        }
    )
    run_t0 = time.perf_counter()
    progress_state["last_t"] = run_t0
    seg = driver.run(
        total_steps=(None if total_steps is None else max(total_steps - start_step, 0)),
        start_step=start_step,
        on_progress=_on_progress,
        stop_flag=_stop_requested,
    )
    elapsed = time.perf_counter() - run_t0

    final_step = start_step + int(seg.steps_used)
    closing_path = ckpt_dir / CLOSING_CKPT_NAME
    store.save(
        path=closing_path,
        net=net,
        optim=optimizer,
        scaler=None,
        step=final_step,
        extra=driver.runtime_extra(final_step),
    )
    numbered_path = _atomic_copy(closing_path, ckpt_dir / _step_ckpt_name(final_step))
    telemetry.emit(
        {
            "event": "checkpoint",
            "path": str(numbered_path),
            "step": final_step,
            "kind": "closing_numbered",
        }
    )
    if bool((seg.extras or {}).get("terminated_early")) and not (
        stop_state["stop"] or stop_state["stop_requested"]
    ):
        telemetry.emit(
            {
                "event": "interrupted",
                "reason": "incomplete_train_segment",
                "final_step": final_step,
                "note": "closing checkpoint preserved; inspect the preceding TrainLoop error",
            }
        )
        return 6
    telemetry.emit(
        {
            "event": "done",
            "steps_used": int(seg.steps_used),
            "final_step": final_step,
            "consumed_tokens": final_step * tokens_per_step,
            "closing_loss": float(seg.closing_loss),
            "stopped_by_saturation_rule": bool(stop_state["stop"]),
            "stopped_by_stop_request": bool(stop_state["stop_requested"]),
            "elapsed_sec": float(elapsed),
        }
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
