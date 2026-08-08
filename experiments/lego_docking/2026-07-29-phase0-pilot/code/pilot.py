"""Phase-0 feasibility/power pilot -- runner.

Per (genome, arm, seed, regime) cell the runner:

  1. Loads the BASE checkpoint fresh after verifying the frozen protocol SHA.
  2. Applies the arm's modification:
       - ``zero_port``: dock a ``NoDockingGateLego`` at the end.
       - ``incumbent``: dock the standard ``LegoBlockImpl`` at the end.
       - ``widen_match``: replace the last base block's ``new`` branch
         with a widened Block whose trainable params match the genome.
         Emits a censored row with ``reason: widen_match_infeasible`` when
         no width lands inside the 1% tolerance band.
       - ``continued_base``: no modification; just continue training the
         base. Cached per (regime, seed): genome-independent.
  3. Freezes according to the regime:
       - ``island``: only the new block / widened block + its LayerScale
         gate are trainable. Everything else is ``requires_grad=False``.
       - ``joint``: all params are trainable (the unfrozen regime).
  4. Builds a Schedule-Free NorMuon optimiser (the engine's standard
     factory). ``new_params`` is supplied on the island arm so the
     factory returns a single island-only param-group; on joint it
     optimises the full net.
  5. Trains ``N_STEPS`` one-step segments via the existing ``TrainLoopImpl``.
     The joint regime is driven by the sibling ``joint_trainer`` adapter because
     the production ``probe`` entry point is island-hardwired.
  6. Evaluates with ``_fixed_validation`` over the persisted fixed val
     stream (40 batches, exactly the campaign evaluator).

The realised FLOPs formula is computed from LIVE module shapes. For each
executed token, ``forward_macs`` is the sum of ``in*out`` for every live
Linear/Conv1d plus ``4*dim*seq_len`` for each live attention block. A forward
pass costs ``2*forward_macs`` FLOPs. Joint training adds ``4*forward_macs``
for the full backward. Island training adds ``4*island_backward_macs`` for
the trainable new branch and the final head input-gradient path; the frozen
prefix is forward-only. Thus
``train_flops = completed_steps*batch*seq*(2*forward_macs +
4*backward_macs)`` and inference is ``eval_batches*eval_batch*seq*
2*forward_macs``. This records actual completed steps and actual shapes.

Resumability: ``_atomic_append`` uses append-only writes plus fsync, and a
completion marker is written only after every planned cell exists. The runner skips cells
whose ``(genome_id, arm, seed, regime)`` key already exists in the
output file -- so re-running the command on a partial result picks up
exactly where it left off.

CRN pairing uses separate streams: a parameter-init torch seed and an
independent ``np.random.default_rng(int(seed))`` data stream are rebuilt before
every arm. The data stream is therefore byte-identical within a seed even when
the arm module shapes differ.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
SURROGATE_CODE = (
    REPO
    / "experiments"
    / "growth_surrogate"
    / "2026-07-06-probe-discrimination"
    / "code"
)
for _p in (str(HERE), str(REPO), str(SURROGATE_CODE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from arms import (  # noqa: E402
    GenomeSpec,
    arm_trainable_param_counts,
    build_widen_match,
    dock_incumbent,
    dock_zero_port,
    install_widen_match,
)
from evolutionai.config.base_run import BaseRunSpec  # noqa: E402
from evolutionai.data.corpus import MemmapCorpus  # noqa: E402
from evolutionai.model.block import Block  # noqa: E402
from evolutionai.model.wrappers.masked_block import MaskedBlock  # noqa: E402
from evolutionai.training.checkpoint import AtomicCheckpointStore  # noqa: E402
from evolutionai.training.fixed_val_stream import FixedValStream  # noqa: E402
from evolutionai.training.grad_guard import NaNGuard  # noqa: E402
from evolutionai.training.loop import TrainLoopImpl, per_block_grad_rms  # noqa: E402
from evolutionai.training.losses import CrossEntropyLoss  # noqa: E402
from evolutionai.training.optimizer.sf_normuon import (  # noqa: E402
    NEW_BLOCK_WARMUP_STEPS,
    SFNorMuonFactory,
)
from genomes import (  # noqa: E402
    build_genome_manifest,
)
from inject import dock_freeze_island, make_controller  # noqa: E402
from joint_trainer import train_joint  # noqa: E402
from post_integration_runner import _fixed_validation  # noqa: E402
from scale_planner import _base_spec_for  # noqa: E402
from scale_profile import resolve_scale  # noqa: E402

sys.path.insert(0, str(REPO))

# ---- Pre-registered constants ------------------------------------------------

# Frozen protocol says 1000 steps per arm (matches the campaign's
# post-integration window). ``CPU_PROBE_BATCH`` is the campaign's CPU
# dry-run batch (mechanism only); GPU path uses spec.micro_batch.
N_STEPS = 1000
EVAL_BATCHES = 40
ARMS: tuple[str, ...] = ("zero_port", "incumbent", "widen_match", "continued_base")
REGIMES: tuple[str, ...] = ("island", "joint")
DATA_DIR = REPO / "data"
DEV_BIN_NAME = "dev.bin"
TRAIN_BIN_NAME = "data.bin"
PROTOCOL_REL = (
    "experiments/growth_surrogate/2026-07-06-probe-discrimination/"
    "results/scale_1/probe_campaign_20260717/paired_outcomes/protocol.json"
)
PARAMETER_SEED_OFFSET = 1_000_003
DONE_SUFFIX = ".done"


class _RecordingNaNGuard(NaNGuard):
    """Record the engine guard's non-finite sentinel for censoring."""

    def __init__(self) -> None:
        super().__init__()
        self.nonfinite_seen = False

    def clip(self, params: Any, max_norm: float) -> float:
        value = float(super().clip(params, max_norm))
        if value < 0.0:
            self.nonfinite_seen = True
        return value


# ---- Realised FLOPs (documented formula) ------------------------------------

def _linear_shape_macs(mod: nn.Module) -> int:
    """MACs per token for a Linear / Conv1d module (in * out)."""
    if isinstance(mod, nn.Linear):
        return int(mod.in_features) * int(mod.out_features)
    if isinstance(mod, nn.Conv1d):
        return (
            int(mod.in_channels)
            * int(mod.out_channels)
            * int(mod.kernel_size[0])
        )
    return 0


def _module_shape_macs(module: nn.Module, *, dim: int, seq_len: int) -> int:
    """Count MACs for the realized modules below ``module``."""
    linear_macs = sum(_linear_shape_macs(child) for child in module.modules())
    attention_blocks = sum(
        1 for child in module.modules()
        if isinstance(child, Block) and getattr(child, "attention", None) is not None
    )
    return int(linear_macs) + int(attention_blocks) * 4 * int(dim) * int(seq_len)


def _network_forward_macs(net: Any, *, dim: int, seq_len: int) -> int:
    """Count all module branches actually run by the live network."""
    return _module_shape_macs(net, dim=dim, seq_len=seq_len)


def _island_backward_macs(net: Any, *, dim: int, seq_len: int) -> int:
    """Count the new branch plus the final input-gradient path for island mode."""
    last = net.blocks[-1]
    new_branch = last.new if isinstance(last, MaskedBlock) else last
    macs = _module_shape_macs(new_branch, dim=dim, seq_len=seq_len)
    for name in ("final_norm", "lm_head"):
        tail = getattr(net, name, None)
        if isinstance(tail, nn.Module):
            macs += _module_shape_macs(tail, dim=dim, seq_len=seq_len)
    return int(macs)


def compute_realized_flops(net: Any, *, batch_size: int, seq_len: int,
                            vocab_size: int, n_steps: int,
                            eval_batches: int, eval_batch_size: int,
                            regime: str = "joint", arm: str = "incumbent",
                            ) -> tuple[int, int]:
    """Return ``(train_flops, inference_flops)`` for the LIVE network.

    Formula (realised, not hand-waved):

      forward_macs = realized Linear/Conv1d MACs + attention MACs
      forward_flops = 2 * forward_macs
      backward_macs = forward_macs                 (joint)
                       island branch + final head (island)
      train_flops = completed_steps * batch * seq *
                    (forward_flops + 4 * backward_macs)
      inference_flops = eval_batches * eval_batch * seq * forward_flops

    ``continued_base`` is fully trainable even when the requested regime is
    ``island`` and therefore uses the joint backward term. Embedding gathers
    have no multiply-accumulate shape term.
    """
    dim = int(net.dim)
    forward_macs = _network_forward_macs(net, dim=dim, seq_len=int(seq_len))
    full_backward = str(regime) == "joint" or str(arm) == "continued_base"
    backward_macs = (
        forward_macs
        if full_backward
        else _island_backward_macs(net, dim=dim, seq_len=int(seq_len))
    )
    forward_flops = 2 * int(forward_macs)
    train_flops = int(n_steps) * int(batch_size) * int(seq_len) * (
        forward_flops + 4 * int(backward_macs)
    )
    inference_flops = int(eval_batches) * int(eval_batch_size) * int(seq_len) * forward_flops
    return int(train_flops), int(inference_flops)


# ---- Trainable-set helpers -------------------------------------------------

def _freeze_island_only(net: Any, island_params: list[nn.Parameter]) -> None:
    """Freeze every parameter not in ``island_params`` (identity-by-id).

    Mirrors the strict-island contract enforced by ``inject.dock_freeze_island``:
    base / cross / norm / lm_head all flip to ``requires_grad=False``;
    the island params stay ``requires_grad=True``. ``p.grad = None``
    clears any stale autograd state so the optimiser sees a clean
    island-only param set.
    """
    island_ids = {id(p) for p in island_params}
    for p in net.parameters():
        if id(p) in island_ids:
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)
            p.grad = None


def _unfreeze_all(net: Any) -> None:
    """Joint regime: every parameter trainable. ``p.grad`` is cleared."""
    for p in net.parameters():
        p.requires_grad_(True)
        p.grad = None


# ---- Atomic write ----------------------------------------------------------

def _atomic_append(path: Path, record: dict) -> None:
    """Append one JSON record without replacing existing result bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
    encoded = payload.encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        offset = 0
        while offset < len(encoded):
            offset += os.write(fd, encoded[offset:])
        os.fsync(fd)
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _existing_cells(path: Path) -> set[tuple[str, str, int, str]]:
    """Return the set of ``(genome_id, arm, seed, regime)`` cells already written."""
    if not path.is_file():
        return set()
    keys: set[tuple[str, str, int, str]] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            keys.add((
                str(rec.get("genome_id", "")),
                str(rec.get("arm", "")),
                int(rec.get("seed", -1)),
                str(rec.get("regime", "")),
            ))
    return keys


def _existing_rows(path: Path) -> list[dict]:
    """Read existing rows for resumable, genome-independent control reuse."""
    if not path.is_file():
        return []
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(dict(json.loads(line)))
    return rows


def _done_path(path: Path) -> Path:
    return Path(str(path) + DONE_SUFFIX)


def _refuse_overwrite(path: Path) -> None:
    """Refuse a completed result identified by its completion marker."""
    marker = _done_path(Path(path))
    if marker.is_file():
        raise SystemExit(
            f"refusing to overwrite completed result file: {path}"
        )


def _write_completion_marker(path: Path, *, planned_cells: int) -> None:
    """Publish completion only after every planned cell has been appended."""
    marker = _done_path(path)
    if marker.exists():
        raise SystemExit(f"completion marker already exists: {marker}")
    marker.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {"record_count": int(planned_cells), "result_path": str(path)},
        sort_keys=True,
    ) + "\n"
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{marker.name}.", suffix=".tmp", dir=str(marker.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        Path(temp_name).replace(marker)
    finally:
        temp_path = Path(temp_name)
        if temp_path.exists():
            temp_path.unlink()


# ---- Per-cell trainer ------------------------------------------------------

@dataclass
class CellTrainResult:
    """One trained cell's outcome: row dict + diagnostics."""
    row: dict
    train_wall_seconds: float
    eval_wall_seconds: float
    peak_vram_bytes: int | None


def _make_optimizer(net: Any, *, spec: BaseRunSpec, regime: str,
                     arm: str, island_params: list[nn.Parameter] | None) -> Any:
    """Build a Schedule-Free NorMuon optimiser for the cell's regime.

    ``island`` arm: ``new_params`` is the island's id-set (so the
    factory builds a single island-only param-group; the base stays
    in the optimiser only as a frozen, untracked tensor). The
    NEW_BLOCK_WARMUP_STEPS warmup is the engine's standard island policy.

    ``joint`` arm: ``new_params=None`` -> factory optimises the FULL net.
    No warmup ramp (``warmup=0``) per the engine's STANDARD POLICY
    (full-net builds don't ramp; the campaign's committed eta 0.005 is
    swept without one).
    """
    if regime == "island" and arm != "continued_base" and island_params:
        new_ids = {id(p) for p in island_params}
        factory = SFNorMuonFactory(warmup=NEW_BLOCK_WARMUP_STEPS)
        return factory.build(
            net, lr=float(spec.lr), new_params=new_ids,
            weight_decay=float(spec.weight_decay),
        )
    factory = SFNorMuonFactory(
        warmup=(int(spec.warmup_steps) if arm == "continued_base" else 0)
    )
    return factory.build(
        net, lr=float(spec.lr), new_params=None,
        weight_decay=float(spec.weight_decay),
    )


def _parameter_seed(seed: int) -> int:
    """Derive the independent parameter-init stream from the cell seed."""
    return int(seed) + int(PARAMETER_SEED_OFFSET)


def _set_seed(seed: int) -> None:
    """Seed only the parameter-init / model-side torch stream."""
    seed = _parameter_seed(int(seed))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def crn_batch_indices(
    corpus: Any, *, seed: int, steps: int, batch_size: int,
) -> list[np.ndarray]:
    """Materialize the data-order stream used by every arm for an assertion."""
    rng = np.random.default_rng(int(seed))
    output: list[np.ndarray] = []
    for _ in range(int(steps)):
        starts = rng.integers(
            0, int(corpus.max_window_start()) + 1, size=int(batch_size),
        )
        output.append(np.asarray(starts, dtype=np.int64).copy())
    return output


def _arm_counts(genome: GenomeSpec, spec: BaseRunSpec) -> dict[str, int | None]:
    """Return the three per-genome budget counts required by C3."""
    measured = arm_trainable_param_counts(
        genome,
        dim=int(spec.dim),
        n_heads=int(spec.n_heads),
        head_dim=int(spec.head_dim),
    )
    counts: dict[str, int | None] = {}
    for key, value in measured.items():
        counts[str(key)] = int(value)
    return counts


def _count(counts: dict[str, int | None], key: str) -> int:
    """Read a required budget count, failing instead of serializing null."""
    value = counts.get(key)
    if value is None:
        raise ValueError(f"missing trainable parameter count: {key}")
    return int(value)


def _censor_row(
    *, genome: GenomeSpec, arm: str, seed: int, regime: str,
    counts: dict[str, int | None], start_ce: float | None,
    reason: str,
) -> dict:
    """Build a loss-free censored row for any failed/non-finite cell."""
    requested_count = counts.get(arm)
    if requested_count is None:
        requested_count = counts.get("continued_base")
    if requested_count is None:
        requested_count = counts.get("incumbent")
    if requested_count is None:
        raise ValueError("censored row has no trainable parameter count")
    incumbent_count = counts.get("incumbent")
    if incumbent_count is None:
        raise ValueError("censored row has no incumbent parameter count")
    return {
        "record_type": "pilot_cell",
        "genome_id": genome.genome_id,
        "architecture_hash": genome.architecture_hash,
        "arm": arm,
        "seed": int(seed),
        "regime": regime,
        "n_ports": int(genome.n_ports),
        "trainable_param_count": int(requested_count),
        "incumbent_trainable_param_count": int(incumbent_count),
        "zero_port_trainable_param_count": _count(counts, "zero_port"),
        "widen_match_trainable_param_count": counts.get("widen_match"),
        "widen_target_trainable_param_count": int(incumbent_count),
        "widened_trainable_param_count": None,
        "val_ce": None,
        "per_batch_val_losses": None,
        "start_ce": (float(start_ce) if start_ce is not None else None),
        "relative_drop": None,
        "train_flops": 0,
        "inference_flops": 0,
        "wall_seconds": 0.0,
        "train_wall_seconds": 0.0,
        "eval_wall_seconds": 0.0,
        "peak_vram_bytes": None,
        "gate_rms": None,
        "island_grad_rms_series": None,
        "blend_mask_series": None,
        "status": "censored",
        "censor_reason": str(reason),
    }


def _read_gate_value(block: Any) -> float | None:
    """The newest MaskedBlock's learnable LayerScale gate scalar."""
    accessor = getattr(block, "gate_raw_value", None)
    if not callable(accessor):
        return None
    try:
        return float(accessor())
    except Exception:
        return None


def _train_one_arm(
    *,
    base_ckpt: Path,
    spec: BaseRunSpec,
    genome: GenomeSpec,
    arm: str,
    regime: str,
    seed: int,
    device: str,
    batch_size: int,
    eval_batch_size: int,
) -> CellTrainResult:
    """Run one cell: load base -> apply arm -> train -> evaluate."""
    if device != "cuda" or not torch.cuda.is_available():
        raise SystemExit("GPU-mandatory")
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm!r}")
    if regime not in REGIMES:
        raise ValueError(f"unknown regime: {regime!r}")

    _set_seed(int(seed))
    counts = _arm_counts(genome, spec)
    net, extra = _load_base(base_ckpt, spec, device=device)
    counts["continued_base"] = int(sum(param.numel() for param in net.parameters()))
    val_corpus = MemmapCorpus(DATA_DIR / DEV_BIN_NAME, vocab_size=int(spec.vocab_size))
    val_corpus.set_seq_len(int(spec.seq_len))
    val_stream = FixedValStream.from_payload(val_corpus, extra["val_stream"])

    _, start_mean = _fixed_validation(
        net, val_stream=val_stream, device=device, spec=spec,
        batch_count=EVAL_BATCHES,
    )

    # Compute the widening feasibility once for every arm so every row carries
    # the three C3 budget fields, while only the widening arm installs it.
    widen_result = build_widen_match(genome, base_net=net, tol_frac=0.01)
    if widen_result.censor_reason is None:
        counts["widen_match"] = int(widen_result.widened_trainable_param_count)
    else:
        counts["widen_match"] = None

    island: list[nn.Parameter]
    if arm == "zero_port":
        ctrl = make_controller(net, spec, seed=int(seed))
        island = dock_zero_port(genome, base_net=net, spec=spec, ctrl=ctrl)
    elif arm == "incumbent":
        if regime == "island":
            # This is the frozen current regime's canonical entry point;
            # ``dock_freeze_island`` owns the engine append + strict-freeze
            # ceremony. Joint mode deliberately skips its freeze and uses the
            # same append path through the experiment adapter below.
            island, _ctrl = dock_freeze_island(genome, net, spec)
        else:
            ctrl = make_controller(net, spec, seed=int(seed))
            island = dock_incumbent(genome, base_net=net, spec=spec, ctrl=ctrl)
    elif arm == "widen_match":
        if widen_result.censor_reason is not None or widen_result.block is None:
            return CellTrainResult(
                row=_censor_row(
                    genome=genome, arm=arm, seed=seed, regime=regime,
                    counts=counts, start_ce=float(start_mean),
                    reason="widen_match_infeasible",
                ),
                train_wall_seconds=0.0,
                eval_wall_seconds=0.0,
                peak_vram_bytes=None,
            )
        island = install_widen_match(net, widen_result.block)
    else:
        island = list(net.parameters())

    if regime == "island" and arm != "continued_base":
        _freeze_island_only(net, island)
    else:
        _unfreeze_all(net)

    optim = _make_optimizer(
        net, spec=spec, regime=regime, arm=arm,
        island_params=(island if arm != "continued_base" else None),
    )
    if arm == "continued_base":
        # Match the existing continued-base control: restore the checkpoint's
        # optimizer state before taking the continuation window.
        AtomicCheckpointStore().load(
            path=base_ckpt, net=net, optim=optim, scaler=None,
        )

    train_corpus = MemmapCorpus(DATA_DIR / TRAIN_BIN_NAME, vocab_size=int(spec.vocab_size))
    train_corpus.set_seq_len(int(spec.seq_len))
    train_corpus.set_batch_size(int(batch_size))
    loss_fn = CrossEntropyLoss()
    grad_guard = _RecordingNaNGuard()
    perf_fast = bool(device == "cuda" and getattr(spec, "perf_fast", False))
    mask_exists = arm in ("zero_port", "incumbent", "widen_match")

    def read_mask() -> float | None:
        if not mask_exists or not isinstance(net.blocks[-1], MaskedBlock):
            return None
        return float(net.blocks[-1].gate_raw_value())

    _cuda = True
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    grad_rms_series: list[float | None] = []
    mask_series: list[float] | None = [] if mask_exists else None
    completed_steps = 0
    final_status = "completed"
    if regime == "joint":
        joint = train_joint(
            net=net, corpus=train_corpus, optimizer=optim, loss_fn=loss_fn,
            grad_guard=grad_guard, device=device, steps=N_STEPS,
            data_seed=int(seed), perf_fast=perf_fast,
            mask_reader=read_mask if mask_exists else None,
        )
        completed_steps = int(joint.steps_completed)
        final_status = str(joint.status)
        grad_rms_series = list(joint.island_grad_rms_series)
        mask_series = joint.blend_mask_series
        if grad_guard.nonfinite_seen and final_status == "completed":
            final_status = "non_finite_training"
    else:
        loop = TrainLoopImpl(
            net=net, corpus=train_corpus, optimizer=optim, schedule=None,
            loss_fn=loss_fn, grad_guard=grad_guard, device=device,
            island_start_idx=(
                -1 if arm == "continued_base" else len(net.blocks) - 1
            ),
            perf_fast=perf_fast,
            checkpoint_blocks=(arm == "continued_base"),
        )
        # Fresh data-order stream, deliberately separate from the torch init
        # stream seeded above.
        loop._rng = np.random.default_rng(int(seed))
        for _step_index in range(N_STEPS):
            try:
                segment = loop.run_segment(steps=1)
            except Exception as exc:
                final_status = f"failed: {type(exc).__name__}: {exc}"
                break
            if int(segment.steps_used) != 1:
                final_status = "incomplete_segment"
                break
            completed_steps += 1
            if grad_guard.nonfinite_seen:
                final_status = "non_finite_training"
                break
            rms, _counts = per_block_grad_rms(net.blocks)
            grad_rms_series.append(rms[-1] if rms else None)
            if mask_series is not None:
                value = read_mask()
                if value is None or not math.isfinite(float(value)):
                    final_status = "non_finite_blend_mask"
                    break
                mask_series.append(float(value))
    torch.cuda.synchronize()
    train_wall = time.perf_counter() - t0

    t1 = time.perf_counter()
    end_losses: list[float] | None = None
    end_mean: float | None = None
    if final_status == "completed":
        try:
            end_losses, end_mean = _fixed_validation(
                net, val_stream=val_stream, device=device, spec=spec,
                batch_count=EVAL_BATCHES,
            )
            if not all(math.isfinite(float(value)) for value in end_losses):
                final_status = "non_finite_post_train"
                end_losses = None
                end_mean = None
        except FloatingPointError:
            final_status = "non_finite_post_train"
        except Exception as exc:
            final_status = f"validation_failed: {type(exc).__name__}: {exc}"
    eval_wall = time.perf_counter() - t1

    peak_bytes = int(torch.cuda.max_memory_reserved())
    trainable_count = int(sum(param.numel() for param in net.parameters()
                               if param.requires_grad))
    train_flops, infer_flops = compute_realized_flops(
        net, batch_size=int(batch_size), seq_len=int(spec.seq_len),
        vocab_size=int(spec.vocab_size), n_steps=completed_steps,
        eval_batches=(EVAL_BATCHES if end_mean is not None else 0),
        eval_batch_size=int(eval_batch_size), regime=regime, arm=arm,
    )
    if final_status != "completed":
        row = _censor_row(
            genome=genome, arm=arm, seed=seed, regime=regime,
            counts=counts, start_ce=float(start_mean), reason=final_status,
        )
        row.update({
            "trainable_param_count": int(trainable_count),
            "widen_match_trainable_param_count": counts.get("widen_match"),
            "widened_trainable_param_count": (
                counts.get("widen_match") if arm == "widen_match" else None
            ),
            "train_flops": int(train_flops),
            "inference_flops": int(infer_flops),
            "wall_seconds": float(train_wall + eval_wall),
            "train_wall_seconds": float(train_wall),
            "eval_wall_seconds": float(eval_wall),
            "peak_vram_bytes": int(peak_bytes),
            "island_grad_rms_series": [
                float(value) if value is not None else None
                for value in grad_rms_series
            ],
            "blend_mask_series": (
                [float(value) for value in mask_series]
                if mask_series is not None else None
            ),
        })
        return CellTrainResult(
            row=row, train_wall_seconds=train_wall,
            eval_wall_seconds=eval_wall, peak_vram_bytes=peak_bytes,
        )

    if end_mean is None or end_losses is None:
        raise RuntimeError("completed cell has no finite validation result")
    relative_drop = float(start_mean - end_mean) / float(start_mean)
    row = {
        "record_type": "pilot_cell",
        "genome_id": genome.genome_id,
        "architecture_hash": genome.architecture_hash,
        "arm": arm,
        "seed": int(seed),
        "regime": regime,
        "n_ports": int(genome.n_ports),
        # Training configuration MUST travel with every row. Without it a
        # result cannot be audited: a run at the wrong batch size produces
        # numbers that look fine in isolation and are silently worthless.
        "train_batch_size": int(batch_size),
        "protocol_train_batch_size": int(_frozen_protocol()["training_batch_size"]),
        "n_steps_planned": int(N_STEPS),
        "steps_completed": int(completed_steps),
        "eval_batch_count": int(EVAL_BATCHES),
        # Gradient checkpointing recomputes activations (an extra forward per
        # step) but compute_realized_flops() has no recompute term, so
        # train_flops is understated wherever this is True. Recorded so the
        # cost axis stays interpretable instead of silently wrong.
        "grad_checkpointing": bool(arm == "continued_base" and regime == "island"),
        "trainable_param_count": int(trainable_count),
        "incumbent_trainable_param_count": _count(counts, "incumbent"),
        "zero_port_trainable_param_count": _count(counts, "zero_port"),
        "widen_match_trainable_param_count": counts.get("widen_match"),
        "widen_target_trainable_param_count": _count(counts, "incumbent"),
        "widened_trainable_param_count": (
            _count(counts, "widen_match") if arm == "widen_match" else None
        ),
        "val_ce": float(end_mean),
        "per_batch_val_losses": [float(value) for value in end_losses],
        "start_ce": float(start_mean),
        "relative_drop": relative_drop,
        "train_flops": int(train_flops),
        "inference_flops": int(infer_flops),
        "wall_seconds": float(train_wall + eval_wall),
        "train_wall_seconds": float(train_wall),
        "eval_wall_seconds": float(eval_wall),
        "peak_vram_bytes": int(peak_bytes),
        "gate_rms": (
            _read_gate_value(net.blocks[-1]) if arm == "incumbent" else None
        ),
        "island_grad_rms_series": [
            float(value) if value is not None else None
            for value in grad_rms_series
        ],
        "blend_mask_series": (
            [float(value) for value in mask_series]
            if mask_series is not None else None
        ),
        "status": "completed",
        "censor_reason": None,
    }
    return CellTrainResult(
        row=row, train_wall_seconds=train_wall,
        eval_wall_seconds=eval_wall, peak_vram_bytes=peak_bytes,
    )


def _load_base(ckpt: Path, spec: BaseRunSpec, *, device: str) -> tuple[Any, dict]:
    """Load the frozen base through the existing experiment API."""
    from base_loader import load_base as _load_base_impl

    return _load_base_impl(ckpt, spec, device=device)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frozen_protocol() -> dict:
    path = REPO / PROTOCOL_REL
    payload = json.loads(path.read_text(encoding="utf-8"))
    protocol = payload.get("protocol")
    if not isinstance(protocol, dict):
        raise ValueError(f"frozen protocol has no protocol object: {path}")
    result = dict(protocol)
    result["base_checkpoint_path"] = payload.get("base_checkpoint_path")
    return result


def verify_base_checkpoint(base_ckpt: Path) -> str:
    """Verify the supplied checkpoint against the frozen protocol digest."""
    path = Path(base_ckpt)
    if not path.is_file():
        raise FileNotFoundError(path)
    expected = str(_frozen_protocol()["base_checkpoint_sha256"])
    actual = _sha256(path)
    if actual != expected:
        raise ValueError(
            f"base checkpoint SHA does not match frozen protocol: {path}"
        )
    return actual


def default_base_checkpoint() -> Path:
    """Resolve the protocol-pinned checkpoint from its frozen relative path."""
    from base_loader import resolve_base_ckpt

    protocol = _frozen_protocol()
    frozen_path = Path(str(protocol["base_checkpoint_path"]))
    expected = REPO / frozen_path
    resolved = resolve_base_ckpt(expected.parent)
    if resolved != expected:
        raise ValueError(
            f"resolved base checkpoint {resolved} is not the protocol-pinned {expected}"
        )
    return resolved


def _retag_cached_control(
    row: dict, *, genome: GenomeSpec,
    counts: dict[str, int | None], spec: BaseRunSpec,
) -> dict:
    """Reuse a continued-base result while restoring genome-local metadata."""
    copied = dict(row)
    copied.update({
        "genome_id": genome.genome_id,
        "architecture_hash": genome.architecture_hash,
        "n_ports": int(genome.n_ports),
        "trainable_param_count": _count(counts, "continued_base"),
        "incumbent_trainable_param_count": _count(counts, "incumbent"),
        "zero_port_trainable_param_count": _count(counts, "zero_port"),
        "widen_match_trainable_param_count": counts.get("widen_match"),
        "widen_target_trainable_param_count": _count(counts, "incumbent"),
        "widened_trainable_param_count": None,
    })
    return copied


# ---- Top-level runner ------------------------------------------------------

def run(
    *,
    out_path: Path,
    regime: str,
    seeds: list[int],
    genomes: list[GenomeSpec] | None,
    base_ckpt: Path,
    spec: BaseRunSpec,
    batch_size: int,
    eval_batch_size: int,
    device: str,
    _publish_completion_marker: bool = True,
) -> int:
    """Run the pilot; append rows to ``out_path``; return exit code."""
    if device != "cuda" or not torch.cuda.is_available():
        raise SystemExit("GPU-mandatory")
    if regime not in REGIMES:
        raise ValueError(f"regime must be one of {REGIMES}; got {regime!r}")
    out_path = Path(out_path)
    verify_base_checkpoint(Path(base_ckpt))
    _refuse_overwrite(out_path)

    # Build / load the genome manifest first.
    results_dir = out_path.parent
    if genomes is None:
        manifest, genomes = build_genome_manifest(
            base_spec=spec, results_dir=results_dir,
        )

    existing = _existing_cells(out_path)
    existing_rows = _existing_rows(out_path)
    control_cache: dict[tuple[int, str], dict] = {}
    widen_count_cache: dict[str, int | None] = {}
    for row in existing_rows:
        genome_id = str(row.get("genome_id", ""))
        if str(row.get("arm")) == "widen_match":
            value = row.get("widen_match_trainable_param_count")
            widen_count_cache[genome_id] = (
                int(value) if value is not None else None
            )
        if str(row.get("arm")) != "continued_base":
            continue
        key = (int(row.get("seed", -1)), str(row.get("regime", "")))
        control_cache.setdefault(key, row)
    written = 0
    skipped = 0
    failed = 0
    for genome in genomes:
        for seed in seeds:
            for arm in ARMS:
                cell_key = (
                    genome.genome_id, arm, int(seed), regime,
                )
                if cell_key in existing:
                    skipped += 1
                    continue
                try:
                    counts = _arm_counts(genome, spec)
                    counts["continued_base"] = int(spec.expected_param_count)
                    if genome.genome_id in widen_count_cache:
                        counts["widen_match"] = widen_count_cache[genome.genome_id]
                    if arm == "continued_base":
                        cache_key = (int(seed), regime)
                        cached = control_cache.get(cache_key)
                        if cached is not None:
                            row = _retag_cached_control(
                                cached, genome=genome, counts=counts, spec=spec,
                            )
                            result = CellTrainResult(
                                row=row,
                                train_wall_seconds=float(cached.get("train_wall_seconds", 0.0)),
                                eval_wall_seconds=float(cached.get("eval_wall_seconds", 0.0)),
                                peak_vram_bytes=cached.get("peak_vram_bytes"),
                            )
                        else:
                            result = _train_one_arm(
                                base_ckpt=base_ckpt, spec=spec, genome=genome,
                                arm=arm, regime=regime, seed=int(seed),
                                device=device, batch_size=batch_size,
                                eval_batch_size=eval_batch_size,
                            )
                            control_cache[cache_key] = dict(result.row)
                    else:
                        result = _train_one_arm(
                            base_ckpt=base_ckpt, spec=spec, genome=genome,
                            arm=arm, regime=regime, seed=int(seed),
                            device=device, batch_size=batch_size,
                            eval_batch_size=eval_batch_size,
                        )
                    if arm == "widen_match":
                        value = result.row.get("widen_match_trainable_param_count")
                        widen_count_cache[genome.genome_id] = (
                            int(value) if value is not None else None
                        )
                except Exception as exc:
                    failed += 1
                    try:
                        fallback_counts = _arm_counts(genome, spec)
                        fallback_counts["continued_base"] = int(spec.expected_param_count)
                        fallback_counts["widen_match"] = widen_count_cache.get(
                            genome.genome_id
                        )
                        censor = _censor_row(
                            genome=genome, arm=arm, seed=int(seed), regime=regime,
                            counts=fallback_counts, start_ce=None,
                            reason=f"exception: {type(exc).__name__}: {exc}",
                        )
                        _atomic_append(out_path, censor)
                        existing.add(cell_key)
                        written += 1
                    except Exception as append_exc:
                        print(
                            f"[pilot] FAILED to censor cell={cell_key}: "
                            f"{type(append_exc).__name__}: {append_exc}",
                            file=sys.stderr,
                        )
                    print(
                        f"[pilot] FAILED cell={cell_key}: "
                        f"{type(exc).__name__}: {exc}", file=sys.stderr
                    )
                    continue
                _atomic_append(out_path, result.row)
                existing.add(cell_key)
                written += 1
                print(
                    f"[pilot] wrote cell=({genome.genome_id}, {arm}, "
                    f"seed={seed}, regime={regime}) -> "
                    f"val_ce={result.row.get('val_ce')}",
                    flush=True,
                )
    print(
        f"[pilot] regime={regime} seeds={seeds} genomes={len(genomes)} "
        f"arms={ARMS} -> written={written} skipped={skipped} failed={failed}"
    )
    planned_keys = {
        (genome.genome_id, arm, int(seed), regime)
        for genome in genomes
        for seed in seeds
        for arm in ARMS
    }
    planned_cells = len(planned_keys)
    if _publish_completion_marker and planned_keys.issubset(existing):
        _write_completion_marker(out_path, planned_cells=planned_cells)
    return 0 if failed == 0 else 1


def _spec_from_entry(entry: Any, base_spec: BaseRunSpec) -> Any:
    """Reconstruct a ``LegoSpec`` from a manifest entry."""
    from evolutionai.core.interfaces.lego import GATE_PLASTIC, LegoSpec
    return LegoSpec(
        name=str(entry.genome_id),
        layers=tuple(_layers_from_attention_sequence(entry)),
        hyper_ports=tuple(int(p) for p in entry.hyper_ports),
        gate_type=GATE_PLASTIC,
        exit_gate=False,
        exit_gate_max_iters=2,
        extras={"ffn_hidden_mult": (
            float(entry.ffn_hidden_mult_sequence[0])
            if entry.ffn_hidden_mult_sequence else 3.0
        )},
    )


def _layers_from_attention_sequence(entry: Any) -> tuple[dict, ...]:
    """Materialise the inner-layer dict list from a manifest entry."""
    n = len(entry.attention_sequence)
    layers = []
    for i in range(n):
        mult = (
            float(entry.ffn_hidden_mult_sequence[i])
            if i < len(entry.ffn_hidden_mult_sequence) else 3.0
        )
        layers.append({
            "position": entry.position_sequence[i]
                if i < len(entry.position_sequence) else "rope",
            "attention": entry.attention_sequence[i],
            "ffn": entry.ffn_kind_sequence[i]
                if i < len(entry.ffn_kind_sequence) else "swiglu",
            "norm": entry.norm_sequence[i]
                if i < len(entry.norm_sequence) else "pre_rms",
            "cross": "none",
            "ffn_hidden_mult": mult,
        })
    return tuple(layers)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", choices=REGIMES, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--out", dest="out_path", type=Path, required=True)
    parser.add_argument("--base-checkpoint", dest="base_ckpt", type=Path,
                        required=False)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    if args.device != "cuda" or not torch.cuda.is_available():
        raise SystemExit("GPU-mandatory")

    required_tokens = (f"{len(ARMS)}arm", f"{len(args.seeds)}seed")
    if not all(token in args.out_path.name for token in required_tokens):
        raise SystemExit(
            "result filename must include arm and seed counts: "
            f"{required_tokens}"
        )

    profile = resolve_scale(args.scale)
    spec = _base_spec_for(profile)

    base_ckpt = args.base_ckpt or default_base_checkpoint()
    verify_base_checkpoint(base_ckpt)

    # The default MUST come from the frozen protocol. The previous default,
    # `profile.lego_depth_range[0] + 8`, evaluated to 9 on scale_1 -- a
    # placeholder with no meaning. A run at batch 9 trains on 14x fewer
    # tokens per step than the campaign it must be comparable to: the blend
    # mask never opens (8e-5 vs the campaign's 0.0195 at the same horizon),
    # CE does not move (relative_drop 1.8e-06), and 27 different
    # architectures return the same loss to four decimals. The numbers look
    # clean and mean nothing.
    if args.batch_size is None:
        args.batch_size = int(_frozen_protocol()["training_batch_size"])

    return run(
        out_path=args.out_path,
        regime=args.regime,
        seeds=list(args.seeds),
        genomes=None,
        base_ckpt=base_ckpt,
        spec=spec,
        batch_size=int(args.batch_size),
        eval_batch_size=int(args.eval_batch_size),
        device=args.device,
    )


if __name__ == "__main__":
    raise SystemExit(main())
