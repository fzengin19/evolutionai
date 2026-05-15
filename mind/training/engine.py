"""Vanilla (no-evolution) training engine for V0 — Faz 3.

This is the Faz 3 single-state loop: forward → loss → backward → clip → step,
with periodic validation and atomic checkpoints. The full 6-state state
machine (STEADY/EVALUATING/BRANCHING/SELECTING/COMMITTING/SETTLING) arrives
in Faz 6 when tournaments turn on.

Engine is fully driven by a `TrainConfig` dataclass and a `progress` callback
so the web layer can poll status and stop early.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch.nn import functional as F


# --- Faz 0 GEÇİCİ instrumentation (PLAN_FREEZE_AND_PERF.md) -------------------
# Donma teşhisi için step süresi histogramı + outlier event log.
# 15 dk veri topladıktan sonra bu blok ve `_freeze_*` çağrıları kaldırılacak.
_FREEZE_LOG_PATH = Path("/tmp/freeze_log.jsonl")
_FREEZE_CALIBRATION_STEPS = 50
_FREEZE_BUCKETS_MS = [50, 100, 200, 300, 500, 1000, 2000, 5000]  # right edges


def _freeze_init() -> dict:
    _FREEZE_LOG_PATH.unlink(missing_ok=True)
    return {
        "baselines": [],
        "threshold_stutter_s": None,  # set after calibration
        "threshold_hang_s": None,
        "buckets": [0] * (len(_FREEZE_BUCKETS_MS) + 1),
        "last_dump_step": 0,
    }


def _freeze_bucket_index(dt_ms: float) -> int:
    for i, edge in enumerate(_FREEZE_BUCKETS_MS):
        if dt_ms < edge:
            return i
    return len(_FREEZE_BUCKETS_MS)


def _freeze_observe(state: dict, *, step: int, step_dt: float,
                    val_ran: bool, ckpt_saved: bool, phase: str) -> None:
    state["buckets"][_freeze_bucket_index(step_dt * 1000)] += 1
    if step < _FREEZE_CALIBRATION_STEPS:
        # Skip val and ckpt steps during calibration to get clean training baseline
        if not val_ran and not ckpt_saved:
            state["baselines"].append(step_dt)
        if step == _FREEZE_CALIBRATION_STEPS - 1 and state["baselines"]:
            sorted_b = sorted(state["baselines"])
            median = sorted_b[len(sorted_b) // 2]
            state["threshold_stutter_s"] = median + 0.030  # +30 ms = compositor frame
            state["threshold_hang_s"] = median * 2.0       # 2× = real hang
            _freeze_write_event({
                "kind": "calibration",
                "step": step + 1,
                "baseline_median_ms": round(median * 1000, 2),
                "samples": len(sorted_b),
                "thresh_stutter_ms": round(state["threshold_stutter_s"] * 1000, 2),
                "thresh_hang_ms": round(state["threshold_hang_s"] * 1000, 2),
            })
        return
    thresh_s = state["threshold_stutter_s"]
    thresh_h = state["threshold_hang_s"]
    if thresh_s is None:
        return
    if step_dt > thresh_s:
        kind = "hang" if step_dt > thresh_h else "stutter"
        _freeze_write_event({
            "kind": kind,
            "step": step + 1,
            "step_dt_ms": round(step_dt * 1000, 2),
            "val_ran": val_ran,
            "ckpt_saved": ckpt_saved,
            "phase": phase,
            "ts": round(time.time(), 3),
        })
    # Periodic histogram dump (every 500 steps)
    if step - state["last_dump_step"] >= 500:
        _freeze_write_event({
            "kind": "histogram",
            "step": step + 1,
            "buckets_ms_right_edges": [*_FREEZE_BUCKETS_MS, "inf"],
            "counts": state["buckets"],
        })
        state["last_dump_step"] = step


def _freeze_write_event(ev: dict) -> None:
    try:
        with _FREEZE_LOG_PATH.open("a") as f:
            f.write(json.dumps(ev) + "\n")
    except Exception:
        pass  # never let logging kill training
# --- /Faz 0 instrumentation --------------------------------------------------

from mind.signals.collector import LayerSignalCollector
from mind.evolution.arena_log import truncate_jsonl_to_tournament_index
from mind.training.checkpoint import (
    load_checkpoint,
    load_optimizer_from_payload,
    load_sm_state,
    preload_model,
    save_checkpoint,
    save_metrics_sidecar,
)
from mind.training.optimizer import (
    build_optimizer,
    collect_kerple_parameters,
    count_optimizer_params,
    regularize_kerple_parameters,
)
from mind.training.precision import PrecisionContext
from mind.training.scheduler import WSDSchedule, apply_lr
from mind.training.skyladder import (
    SkyLadderState,
    apply_ramp,
    should_ramp_now,
)
from mind.training.state_machine import (
    EngineSMState,
    active_blacklist,
    active_commit_cooldown,
    active_micro_cooldown,
    arm_watchdog,
    record_family_try,
    record_commit_cooldown,
    record_winner,
    should_evaluate,
    tick_watchdog,
    transition,
)


@dataclass
class EngineConfig:
    total_steps: int = 5000
    batch_size: int = 64
    seq_len: int = 256
    peak_lr: float = 3e-4
    warmup_steps: int = 1500
    decay_steps: int = 0        # 0 → 15% of total_steps
    min_lr: float = 1e-5
    # Post-commit LR damping — kicks in when a tournament COMMIT rebuilds
    # the AdamW optimizer. The (m, v) state has zero per-param adaptive
    # history for the first ~10-20 steps; damping cushions raw-gradient
    # tracking until the optimizer recalibrates. damp_window=0 disables.
    post_commit_damp_window: int = 100
    post_commit_damp_factor: float = 0.85
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    val_every: int = 100        # run validation every N steps (0 = never)
    val_batches: int = 8        # how many batches per validation pass
    ckpt_every: int = 1000      # save checkpoint every N steps (0 = only at end)
    log_every: int = 10         # emit progress callback every N steps
    seed: int = 42
    run_name: str = "v0_genesis"


@dataclass
class EngineProgress:
    cfg: dict[str, Any]
    step: int = 0
    phase: str = "starting"           # starting | training | validating | checkpoint | stopped | done | error | evaluating
    error: str = ""
    started_at: float = 0.0
    lr: float = 0.0
    train_loss: float = float("nan")
    val_loss: float = float("nan")
    grad_norm: float = 0.0
    grad_scale: float = 0.0
    underflow_skipped: int = 0
    tokens_per_sec: float = 0.0
    history: list[dict[str, float]] = field(default_factory=list)  # [{step, loss, val_loss, lr}]
    ckpt_path: str = ""
    last_val_step: int = -1
    # Faz 6: SM snapshot — empty {} in vanilla runs, populated only when
    # enable_evolution=True. UI uses it to surface plato_reason / phase / count.
    sm: dict[str, Any] = field(default_factory=dict)
    # Live parameter count. cfg["model_params"] is the INITIAL count; this field
    # tracks the current count as commits add/remove parameters (depth_add,
    # width grows, etc). Updated by the engine immediately after each commit
    # and after watchdog rollbacks. UI shows this so the user can watch the
    # model "grow" as evolution progresses.
    current_model_params: int = 0

    def elapsed_s(self) -> float:
        return max(0.0, time.time() - self.started_at) if self.started_at else 0.0

    def eta_s(self, total_steps: int) -> float:
        if self.step <= 0 or total_steps <= self.step:
            return 0.0
        rate = self.step / max(1e-6, self.elapsed_s())
        return (total_steps - self.step) / rate if rate > 0 else 0.0

    def as_dict(self, total_steps: int) -> dict[str, Any]:
        return {
            "cfg": self.cfg,
            "step": self.step,
            "total_steps": total_steps,
            "pct": round(100.0 * self.step / total_steps, 2) if total_steps else 0.0,
            "phase": self.phase,
            "error": self.error,
            "started_at": self.started_at,
            "elapsed_s": round(self.elapsed_s(), 1),
            "eta_s": round(self.eta_s(total_steps), 1),
            "lr": self.lr,
            "train_loss": _safe_float(self.train_loss),
            "val_loss": _safe_float(self.val_loss),
            "grad_norm": self.grad_norm,
            "grad_scale": self.grad_scale,
            "underflow_skipped": self.underflow_skipped,
            "tokens_per_sec": round(self.tokens_per_sec, 1),
            "history": list(self.history[-200:]),  # cap UI payload
            "ckpt_path": self.ckpt_path,
            "last_val_step": self.last_val_step,
            "sm": dict(self.sm),
            "current_model_params": self.current_model_params,
        }


def _safe_float(x: float) -> float:
    if x != x:   # NaN
        return float("nan")
    return float(x)


ProgressCallback = Callable[[EngineProgress], None] | None
StopFlag = threading.Event | None


def _batch_to_device(arrs: tuple[np.ndarray, np.ndarray], device: str) -> tuple[torch.Tensor, torch.Tensor]:
    inp = torch.from_numpy(arrs[0]).to(device, non_blocking=True)
    tgt = torch.from_numpy(arrs[1]).to(device, non_blocking=True)
    return inp, tgt


def _draw_train_batch(
    step: int,
    train_corpus,
    train_bucket_corpora: dict | None,
    batch_size: int,
    rng: np.random.Generator,
):
    """Pick the corpus to sample from this step and return its random batch.

    Faz 8/11 wire: when `train_bucket_corpora` is provided, the season-mix
    (mind.evolution.season.season_mix) decides which bucket dominates this
    step. A single bucket is drawn per step weighted by the mix vector; this
    keeps batches uncontaminated (all tokens from one source) while still
    rotating across the curriculum over time. Falls back to the legacy single
    `train_corpus` when no bucket dict is supplied.
    """
    if not train_bucket_corpora:
        return train_corpus.random_batch(batch_size, rng)
    from mind.evolution.season import season_mix
    names = list(train_bucket_corpora.keys())
    weights = season_mix(step, names)
    probs = np.array([weights.get(n, 0.0) for n in names], dtype=np.float64)
    total = probs.sum()
    if total <= 0:
        return train_corpus.random_batch(batch_size, rng)
    probs = probs / total
    pick = names[int(rng.choice(len(names), p=probs))]
    return train_bucket_corpora[pick].random_batch(batch_size, rng)


def _eval_loss(model, val_corpus, batch_size, val_batches, device, rng_seed):
    """Run `val_batches` fixed-seed batches; return mean cross-entropy.

    NB: We keep logits in fp16 — F.cross_entropy is numerically stable on
    fp16 inputs in modern PyTorch (it computes log-softmax in fp32 internally).
    Casting logits.float() explicitly would double VRAM for the (B*S, vocab)
    tensor and trigger OOM on 8 GB at batch=64, seq=256.
    """
    model.eval()
    rng = np.random.default_rng(rng_seed)
    losses = []
    with torch.no_grad():
        with torch.amp.autocast(device, dtype=torch.float16):
            for _ in range(val_batches):
                inp, tgt = _batch_to_device(val_corpus.random_batch(batch_size, rng), device)
                logits = model(inp)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    tgt.reshape(-1),
                )
                losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def _load_skyladder_state_from_extra(extra: dict) -> SkyLadderState:
    saved = extra.get("skyladder_state")
    if isinstance(saved, dict):
        return SkyLadderState.from_dict(saved)

    # Backward-compatible recovery for old checkpoints that only have the
    # history sidecar embedded. We cannot know commits_at_level exactly, but
    # preserving the current rung prevents resume from re-running old ramps.
    state = SkyLadderState()
    for row in extra.get("history", []) or []:
        event = row.get("skyladder") if isinstance(row, dict) else None
        if not isinstance(event, dict):
            continue
        if event.get("event") != "skyladder_ramp":
            continue
        state.current_level = int(event.get("to_level", state.current_level))
        state.commits_at_level = 0
        state.last_ramp_step = int(event.get("step", state.last_ramp_step))
    return state


def _checkpoint_extra(progress: EngineProgress, sm_state: EngineSMState, skyladder_state) -> dict:
    extra = {
        "history": progress.history,
        "cfg": progress.cfg,
        "sm_state": sm_state.to_dict(),
    }
    if skyladder_state is not None:
        extra["skyladder_state"] = skyladder_state.to_dict()
    return extra


def _trim_evolution_logs_for_resume(arena_log_path: Path | None, next_tournament_id: int) -> None:
    if arena_log_path is None:
        return
    import mind.config as _cfgmod

    arena_path = Path(arena_log_path)
    truncate_jsonl_to_tournament_index(arena_path, next_tournament_id)
    triage_path = arena_path.parent / _cfgmod.SELECTION.triage.triage_log_filename
    truncate_jsonl_to_tournament_index(triage_path, next_tournament_id)


def train(
    model: torch.nn.Module,
    train_corpus,
    val_corpus,
    cfg: EngineConfig,
    ckpt_dir: Path,
    cb: ProgressCallback = None,
    stop_flag: StopFlag = None,
    *,
    bucket_corpora: dict | None = None,
    train_bucket_corpora: dict | None = None,
    sm_state: EngineSMState | None = None,
    arena_log_path: Path | None = None,
    enable_evolution: bool = False,
    evolution_progress_cb: Callable[[dict], None] | None = None,
    resume_ckpt_path: Path | str | None = None,
) -> EngineProgress:
    """Run training loop. Mutates `model` in place; returns final progress.

    Evolution mode (`enable_evolution=True`):
      - At each log_every tick, the engine asks the SM whether a tournament
        should fire (plato detector signal).
      - On fire: pause main loop, call `orchestrator.run_tournament`, handle
        the outcome (rebind optim if COMMIT, transition SM, append arena log).
      - `bucket_corpora` is required when evolution is on — passed to the
        orchestrator for probe-time per-bucket eval. The main loop still uses
        the single `val_corpus` for its own validation history.
    """
    if enable_evolution and bucket_corpora is None:
        raise ValueError("enable_evolution=True requires bucket_corpora dict")
    if sm_state is None:
        sm_state = EngineSMState()
    # Faz 12: keep the pre-commit snapshot alive across the watchdog window
    # so a real model rollback is possible if val_loss regresses. Engine-local
    # because the snapshot is heavy (model weights + optim) and not part of
    # serialized SM state — checkpoint resume clears any in-flight watch.
    last_commit_snapshot = None
    # Faz 13: per-layer signals + SkyLadder ramp run only in evolution mode.
    # Smoke runs (single-state V0) skip both — no plato, no curriculum.
    signal_collector: LayerSignalCollector | None = None
    skyladder_state: SkyLadderState | None = SkyLadderState() if enable_evolution else None
    if enable_evolution:
        from mind.server import signals_live, skyladder_live
        signals_live.clear()
    device = next(model.parameters()).device.type
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    # Two-phase checkpoint loading: load model first (rebuilds cross-connections
    # for topology mutations), THEN build optimizer on the updated architecture,
    # THEN load optimizer state. This avoids parameter-group size mismatches.
    _ckpt_payload: dict | None = None
    start_step = 0
    if resume_ckpt_path is not None:
        _ckpt_payload = preload_model(resume_ckpt_path, model, map_location=device)
        start_step = int(_ckpt_payload.get("step", 0))
        extra = _ckpt_payload.get("extra", {})
        if "sm_state" in extra:
            sm_state = load_sm_state(extra)
        if enable_evolution:
            skyladder_state = _load_skyladder_state_from_extra(extra)
            _trim_evolution_logs_for_resume(arena_log_path, sm_state.tournament_index)

    import mind.config as _cfgmod
    optim = build_optimizer(
        model,
        lr=cfg.peak_lr,
        weight_decay=cfg.weight_decay,
    )
    kerple_params = collect_kerple_parameters(model)
    sched = WSDSchedule(
        peak_lr=cfg.peak_lr,
        total_steps=cfg.total_steps,
        warmup_steps=cfg.warmup_steps,
        decay_steps=cfg.decay_steps,
        min_lr=cfg.min_lr,
        post_commit_damp_window=cfg.post_commit_damp_window,
        post_commit_damp_factor=cfg.post_commit_damp_factor,
    )
    # Engine-local — set on each tournament COMMIT, drives WSD damping.
    # Not serialized to SM state: a few hundred residual damping steps
    # across a checkpoint resume aren't worth checkpoint schema changes.
    last_commit_step: int | None = None
    precision = PrecisionContext(device=device, dtype="fp16")

    if _ckpt_payload is not None:
        load_optimizer_from_payload(_ckpt_payload, optim, precision.scaler)
        extra = _ckpt_payload.get("extra", {})
        del _ckpt_payload  # free ~200MB RAM

    if enable_evolution:
        # Hooks must be attached AFTER checkpoint preload: architecture restore
        # may replace model.blocks, so pre-restore hooks would point at stale modules.
        signal_collector = LayerSignalCollector(model)
        signal_collector.start()
        from mind.server import skyladder_live
        skyladder_live.update_state(skyladder_state)

    _initial_params = sum(p.numel() for p in model.parameters())
    progress = EngineProgress(
        cfg={
            **{k: getattr(cfg, k) for k in cfg.__dataclass_fields__},
            "model_params": _initial_params,
            "optimizer_groups": count_optimizer_params(optim),
        },
        started_at=time.time(),
        phase="training",
        current_model_params=_initial_params,
    )
    if cb:
        cb(progress)

    model.train()
    step_t0 = time.time()
    last_log_step = 0

    if resume_ckpt_path is not None:
        progress.history = extra.get("history", [])
        progress.step = start_step

    # --- Faz 0 freeze instrumentation ---
    _freeze_state = _freeze_init()
    _freeze_last_t = time.perf_counter()
    _freeze_val_ran = False
    _freeze_ckpt_saved = False
    # ------------------------------------

    for step in range(start_step, cfg.total_steps):
        if stop_flag is not None and stop_flag.is_set():
            progress.phase = "stopped"
            break

        # Faz 0 freeze-instrumentation: reset per-step flags
        _freeze_val_ran = False
        _freeze_ckpt_saved = False

        # ---- LR schedule ----
        # `lr_at_with_damping` falls back to plain `lr_at` when last_commit_step
        # is None or the damping window has elapsed; no overhead on non-commit
        # paths beyond a single subtraction + branch.
        lr = sched.lr_at_with_damping(step, last_commit_step)
        apply_lr(optim, lr)

        # ---- One training step ----
        # Fast path: keep tensors on GPU, defer .item() syncs to log_every cadence.
        inp, tgt = _batch_to_device(
            _draw_train_batch(step, train_corpus, train_bucket_corpora, cfg.batch_size, rng),
            device,
        )
        optim.zero_grad(set_to_none=True)
        with precision.autocast():
            logits = model(inp)
            # Keep logits in fp16; cross_entropy is fp16-stable in PyTorch 2.x
            # (log-softmax computed in fp32 internally). Explicit .float() here
            # would allocate a 1.7 GB copy at b=64,s=256 and OOM the 8 GB GPU.
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                tgt.reshape(-1),
            )
        # No explicit nan_inf_check here — GradScaler skips inf/NaN steps
        # natively (skipped_steps counter surfaces them at emit time).

        precision.scale_loss(loss).backward()
        precision.scaler.unscale_(optim)
        grad_norm_clipped = torch.nn.utils.clip_grad_norm_(
            model.parameters(), cfg.grad_clip
        )
        precision.scaler.step(optim)
        precision.scaler.update()
        clamp_interval = max(1, int(_cfgmod.SELECTION.kerple_clamp_interval_steps))
        if (step + 1) % clamp_interval == 0:
            regularize_kerple_parameters(
                kerple_params,
                lr=lr,
                weight_decay=_cfgmod.SELECTION.kerple_weight_decay,
                interval_steps=clamp_interval,
                min_value=_cfgmod.SELECTION.kerple_log_min,
                max_value=_cfgmod.SELECTION.kerple_log_max,
            )
        precision.underflow.observe(step, precision.scaler)

        # Per-step: only update cheap, no-sync fields.
        progress.step = step + 1
        progress.lr = lr
        progress.underflow_skipped = precision.underflow.skipped_steps
        # Stash tensors for later (no GPU sync).
        last_loss_t = loss.detach()
        last_gnorm_t = grad_norm_clipped.detach()

        # ---- Validation ----
        if cfg.val_every > 0 and (step + 1) % cfg.val_every == 0:
            _freeze_val_ran = True
            # Force sync of the latest train loss BEFORE entering eval so the
            # UI sees the most recent training value, not a stale one.
            progress.train_loss = float(last_loss_t.item())
            progress.grad_norm = float(last_gnorm_t.item())
            progress.grad_scale = float(precision.scaler.get_scale())
            progress.phase = "validating"
            if cb:
                cb(progress)
            # Faz 13.A: snapshot per-layer signals BEFORE eval. Hooks fire on
            # forward, so eval would otherwise pollute the entropy/saturation
            # buffers with val activations. grad_norm reads from `param.grad`
            # which is still populated from this step's backward (zero_grad
            # only fires at the START of the next iteration).
            if signal_collector is not None:
                snap = signal_collector.snapshot(progress.step)
                from mind.server import signals_live
                signals_live.update(snap)
                # Gate the hooks across eval — _eval_loss does val_batches
                # forwards that would otherwise mix into the next training
                # window's buffer. Reset clears any residue, _enabled keeps
                # the val passes from re-filling it.
                signal_collector.reset()
                signal_collector._enabled = False
            progress.val_loss = _eval_loss(
                model, val_corpus, cfg.batch_size, cfg.val_batches, device,
                rng_seed=cfg.seed + 1,
            )
            if signal_collector is not None:
                signal_collector._enabled = True
            progress.last_val_step = progress.step
            progress.phase = "training"

            # ---- Watchdog tick (Faz 7 + Faz 12 real rollback) ----
            # If a commit is being watched and val_loss has just landed, check
            # for slow-onset regression. On trigger we now perform a *real*
            # model rollback using the snapshot stashed by the orchestrator at
            # COMMIT time (Faz 12). The action is also blacklisted and the
            # cooldown blocks new tournaments for a stabilising window.
            if (
                enable_evolution
                and sm_state.watchdog is not None
                and np.isfinite(progress.val_loss)
            ):
                decision = tick_watchdog(
                    sm_state,
                    current_val_loss=float(progress.val_loss),
                    current_step=progress.step,
                )
                # Triggered but no snapshot stashed (e.g. checkpoint resume
                # left watchdog state in place but engine-local snapshot is
                # fresh None) → blacklist+cooldown still apply via the SM
                # mutation in tick_watchdog; we just skip the model rollback.
                if (
                    decision is not None
                    and decision.trigger
                    and last_commit_snapshot is not None
                ):
                    from mind.evolution.snapshot import restore_model_only
                    # Restore model only — the post-COMMIT optim references
                    # potentially wider params, so loading the pre-commit optim
                    # state into it would shape-mismatch on width mutations.
                    restore_model_only(model, last_commit_snapshot)
                    optim = build_optimizer(
                        model,
                        lr=cfg.peak_lr,
                        weight_decay=cfg.weight_decay,
                    )
                    optim.load_state_dict(last_commit_snapshot.optim_state)
                    kerple_params = collect_kerple_parameters(model)
                    if (
                        precision.scaler is not None
                        and last_commit_snapshot.scaler_state is not None
                    ):
                        precision.scaler.load_state_dict(
                            last_commit_snapshot.scaler_state
                        )
                    last_commit_snapshot = None
                    # Rollback may have shrunk params back; re-count.
                    progress.current_model_params = sum(p.numel() for p in model.parameters())
                # Window expired cleanly (state.watchdog cleared by tick)
                # without a trigger → free the snapshot reference.
                elif sm_state.watchdog is None:
                    last_commit_snapshot = None

        # ---- Progress emit (single sync point per log_every steps) ----
        if (step + 1) % cfg.log_every == 0 or step == 0:
            progress.train_loss = float(last_loss_t.item())
            progress.grad_norm = float(last_gnorm_t.item())
            progress.grad_scale = float(precision.scaler.get_scale())
            # Also surface any NaN that slipped through (scaler should have caught it).
            if progress.train_loss != progress.train_loss:    # NaN
                progress.phase = "error"
                progress.error = f"train_loss is NaN at step {progress.step}"
                if cb:
                    cb(progress)
                return progress

            tps = (progress.step - last_log_step) * cfg.batch_size * cfg.seq_len / max(
                1e-6, time.time() - step_t0
            )
            progress.tokens_per_sec = tps
            step_t0 = time.time()
            last_log_step = progress.step
            progress.history.append({
                "step": progress.step,
                "loss": progress.train_loss,
                "val_loss": progress.val_loss,
                "lr": progress.lr,
            })
            if cb:
                cb(progress)

            # Keep the SM snapshot fresh on every emit (cheap dict copy).
            if enable_evolution:
                progress.sm = sm_state.to_dict()

            # ---- Evolution hook: plato → tournament -----------------------
            if enable_evolution and sm_state.phase == "STEADY":
                sig = should_evaluate(
                    sm_state,
                    current_step=progress.step,
                    history=progress.history,
                    scheduler_phase=sched.phase_at(step),
                )
                sm_state.last_plato_reason = sig.reason
                if sig.fired:
                    # Faz 13.A: SkyLadder gets first dibs on the plato signal —
                    # if it's time to graduate to the next curriculum level we
                    # ramp instead of mutating. Mutation pool is unconstrained
                    # by curriculum; we just don't want to do BOTH on one tick
                    # because a ramp invalidates any in-flight tournament.
                    ramp_dec = should_ramp_now(
                        skyladder_state,
                        plato_detected=True,
                        tournament_active=False,
                        current_step=progress.step,
                    )
                    if ramp_dec.ramp:
                        from mind.server import skyladder_live
                        event = apply_ramp(
                            skyladder_state, model,
                            current_step=progress.step, decision=ramp_dec,
                        )
                        skyladder_live.update_state(skyladder_state)
                        skyladder_live.record_ramp(event)
                        progress.history.append({
                            "step": progress.step, "skyladder": event,
                        })
                        if cb:
                            cb(progress)
                        # Drop plato for this tick; next plato lands after we
                        # have stabilised at the new sequence length.
                        continue
                    # Lazy import to avoid heavy module load when evolution is off.
                    # Resolve SELECTION at call time (not import time) so tests
                    # that monkey-patch `mind.config.SELECTION` actually affect
                    # the tournament probe length.
                    import mind.config as _cfgmod
                    transition(sm_state, "EVALUATING")
                    progress.phase = "evaluating"
                    progress.sm = sm_state.to_dict()
                    if cb:
                        cb(progress)
                    transition(sm_state, "BRANCHING")
                    progress.sm = sm_state.to_dict()
                    pre_event_val = float(progress.val_loss) if np.isfinite(progress.val_loss) else 0.0
                    active_cfg = _cfgmod.SELECTION
                    mutation_blacklist = active_blacklist(sm_state, progress.step)
                    mutation_blacklist |= active_micro_cooldown(
                        sm_state,
                        sm_state.tournament_index,
                        active_cfg,
                    )
                    mutation_blacklist |= active_commit_cooldown(
                        sm_state,
                        sm_state.tournament_index,
                        active_cfg,
                    )
                    common_kwargs = dict(
                        model=model,
                        train_corpus=train_corpus,
                        bucket_corpora=bucket_corpora,
                        optim=optim,
                        scaler=precision.scaler,
                        tournament_id=sm_state.tournament_index,
                        pre_event_val_loss=pre_event_val,
                        pre_event_bucket_loss=None,
                        arena_log_path=arena_log_path,
                        rng_seed=cfg.seed + sm_state.tournament_index,
                        recent_winners=sm_state.recent_winners,
                        family_try_counts=sm_state.family_try_counts,
                        progress_cb=evolution_progress_cb,
                        cfg=active_cfg,
                        blacklist=mutation_blacklist,
                    )
                    if active_cfg.triage.enabled:
                        from mind.evolution.triage import run_triaged_tournament
                        triage_log_path = (
                            (Path(arena_log_path).parent / active_cfg.triage.triage_log_filename)
                            if arena_log_path is not None else None
                        )
                        outcome = run_triaged_tournament(
                            **common_kwargs,
                            triage_log_path=triage_log_path,
                        )
                    else:
                        from mind.evolution.orchestrator import run_tournament
                        outcome = run_tournament(**common_kwargs)
                    transition(sm_state, "SELECTING")
                    if outcome.verdict.winner_idx is not None:
                        transition(sm_state, "COMMITTING")
                        # Rebind optim — old refs are dead after absorb.
                        if outcome.new_optim is not None:
                            optim = outcome.new_optim
                            kerple_params = collect_kerple_parameters(model)
                            # Fresh AdamW: (m, v) state is zero → kick off
                            # post-commit damping window so the WSD scheduler
                            # softens LR for ~100 steps while adaptive scaling
                            # recalibrates.
                            last_commit_step = progress.step
                        for cand in outcome.candidates:
                            record_family_try(sm_state, cand.action)
                        record_commit_cooldown(
                            sm_state,
                            outcome.verdict.winner_action,
                            sm_state.tournament_index,
                        )
                        # Faz 7: arm watchdog on the absorbed action.
                        arm_watchdog(
                            sm_state,
                            pre_commit_val_loss=pre_event_val,
                            commit_step=progress.step,
                            commit_action=outcome.verdict.winner_action,
                        )
                        # Faz 12: stash the pre-commit snapshot so the
                        # watchdog can perform a real model rollback if the
                        # commit slow-regresses. Cleared by the tick handler
                        # on trigger or clean window expiry. Sequential
                        # commits within one watchdog window overwrite this
                        # (only the most recent commit is watched — mirrors
                        # Faz 7 watchdog state replacement).
                        last_commit_snapshot = outcome.pre_commit_snapshot
                        # Re-count params: commits like depth_add / width grows
                        # change the parameter count. UI strip reads this.
                        progress.current_model_params = sum(p.numel() for p in model.parameters())
                        # Faz 13.A: count commits at the current SkyLadder
                        # level — `commits_to_unlock_next` gates the next ramp.
                        skyladder_state.commits_at_level += 1
                        from mind.server import skyladder_live
                        skyladder_live.update_state(skyladder_state)
                    transition(sm_state, "SETTLING")
                    record_winner(sm_state, outcome.verdict.winner_action, step=progress.step)
                    transition(sm_state, "STEADY")
                    progress.phase = "training"
                    progress.sm = sm_state.to_dict()
                    if cb:
                        cb(progress)

        # ---- Checkpoint ----
        if cfg.ckpt_every > 0 and (step + 1) % cfg.ckpt_every == 0:
            _freeze_ckpt_saved = True
            progress.phase = "checkpoint"
            if cb:
                cb(progress)
            ckpt_path = ckpt_dir / f"ckpt_step_{progress.step:06d}.pt"
            save_checkpoint(
                ckpt_path, model, optim, precision.scaler, progress.step,
                extra=_checkpoint_extra(progress, sm_state, skyladder_state),
            )
            save_metrics_sidecar(ckpt_path, {"history": progress.history})
            progress.ckpt_path = str(ckpt_path)
            progress.phase = "training"

        # --- Faz 0 freeze observation (end of step) ---
        _freeze_now = time.perf_counter()
        _freeze_observe(
            _freeze_state,
            step=step,
            step_dt=_freeze_now - _freeze_last_t,
            val_ran=_freeze_val_ran,
            ckpt_saved=_freeze_ckpt_saved,
            phase=progress.phase,
        )
        _freeze_last_t = _freeze_now

    # ---- Final checkpoint + done/stopped ----
    if progress.phase != "error":
        final_phase = "done" if progress.phase != "stopped" else "stopped"
        progress.phase = "checkpoint"
        if cb:
            cb(progress)
        final_path = ckpt_dir / f"ckpt_step_{progress.step:06d}.pt"
        save_checkpoint(
            final_path, model, optim, precision.scaler, progress.step,
            extra=_checkpoint_extra(progress, sm_state, skyladder_state),
        )
        save_metrics_sidecar(final_path, {"history": progress.history})
        progress.ckpt_path = str(final_path)
        progress.phase = final_phase

    if cb:
        cb(progress)
    # Faz 13.A: detach forward hooks so a follow-up run starts clean. The
    # signals_live snapshot is left visible so the UI keeps the last reading
    # after training stops (clear() flips active flags only on next train).
    if signal_collector is not None:
        signal_collector.stop()
    return progress
