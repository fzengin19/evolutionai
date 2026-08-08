"""Deterministic fixed-anchor retention suite (Phase B, roadmap section 8).

A candidate that grows the base must not silently degrade the base's own behaviour
on a small, FIXED, deterministic control set. The anchor suite reuses the base
checkpoint's already-persisted ``FixedValStream`` DEFINITION (seed + start indices)
and takes its FIRST ``ANCHOR_BATCH_COUNT`` batches -- no new random validation data
is ever drawn. The base anchor losses are computed ONCE per base snapshot and
cached against a fingerprint; the grown candidate is scored at the predeclared
checkpoints (N50 and each deeper reached horizon), never per step.

This module is import-clean of ``evolutionai`` AND ``torch``: it owns the plan,
the fingerprint, the atomic resume-safe cache, and the delta math. The caller
supplies a ``scorer(x, y) -> float`` closure (built with the real net + loss) and
a ``batch_provider(start_row) -> (x, y)`` (the corpus), so the mechanism is
testable synthetically and the numeric contract is provable without a GPU.

Sign contract (TESTED): ``loss_delta = candidate_loss - base_loss``. A POSITIVE
delta means the grown candidate is WORSE than the frozen base on that anchor
(retention loss); ``worst_loss_delta = max(loss_deltas)`` is the single worst
anchor; ``improved_anchor_fraction`` is the share of anchors the candidate helps.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

# The anchor suite is 8 of the 40 persisted fixed-val batches, NOT all 40: 8 is a
# reliable fixed comparison against the base at a fraction of the per-candidate
# campaign cost the full val stream would add at every reached horizon.
ANCHOR_BATCH_COUNT = 8
ANCHOR_PLAN_ID = "fixed_val_first8"
ANCHOR_PLAN_VERSION = "1"
ANCHOR_SCHEMA_VERSION = "anchor_observation_1"


def _finite_float(value: Any, *, what: str) -> float:
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"anchor {what} is not finite: {value!r}")
    return f


@dataclass(frozen=True)
class AnchorPlan:
    """The fingerprinted, deterministic anchor batch plan for ONE base snapshot."""

    anchor_plan_id: str
    anchor_plan_version: str
    anchor_schema_version: str
    base_checkpoint_sha256: str
    corpus_id: str
    tokenizer_id: str
    fixed_stream_seed: int
    seq_len: int
    batch_size: int
    anchor_batch_count: int
    start_indices: tuple[tuple[int, ...], ...]
    fingerprint: str

    @property
    def start_rows(self) -> tuple[tuple[int, ...], ...]:
        return self.start_indices


def _fingerprint(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                           allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_anchor_plan(
    val_stream_payload: dict[str, Any],
    *,
    base_checkpoint_sha256: str,
    corpus_id: str,
    tokenizer_id: str,
    anchor_batch_count: int = ANCHOR_BATCH_COUNT,
) -> AnchorPlan:
    """Build the anchor plan from a checkpoint's persisted fixed-val stream payload
    (``FixedValStream.payload()``). Takes the FIRST ``anchor_batch_count`` start
    rows. The fingerprint binds base SHA, corpus, tokenizer, seed, the selected
    start indices, geometry, and the schema/version -- any change flips it."""
    seed = int(val_stream_payload["seed"])
    seq_len = int(val_stream_payload["seq_len"])
    batch_size = int(val_stream_payload["batch_size"])
    starts = val_stream_payload["starts"]
    if len(starts) < anchor_batch_count:
        raise ValueError(
            f"fixed-val stream has {len(starts)} batches < "
            f"{anchor_batch_count} anchor batches requested")
    selected = tuple(tuple(int(i) for i in row) for row in starts[:anchor_batch_count])
    fp = _fingerprint({
        "anchor_plan_id": ANCHOR_PLAN_ID,
        "anchor_plan_version": ANCHOR_PLAN_VERSION,
        "anchor_schema_version": ANCHOR_SCHEMA_VERSION,
        "base_checkpoint_sha256": str(base_checkpoint_sha256),
        "corpus_id": str(corpus_id),
        "tokenizer_id": str(tokenizer_id),
        "fixed_stream_seed": seed,
        "seq_len": seq_len,
        "batch_size": batch_size,
        "anchor_batch_count": int(anchor_batch_count),
        "start_indices": [list(row) for row in selected],
    })
    return AnchorPlan(
        anchor_plan_id=ANCHOR_PLAN_ID, anchor_plan_version=ANCHOR_PLAN_VERSION,
        anchor_schema_version=ANCHOR_SCHEMA_VERSION,
        base_checkpoint_sha256=str(base_checkpoint_sha256), corpus_id=str(corpus_id),
        tokenizer_id=str(tokenizer_id), fixed_stream_seed=seed, seq_len=seq_len,
        batch_size=batch_size, anchor_batch_count=int(anchor_batch_count),
        start_indices=selected, fingerprint=fp)


def evaluate_anchor_losses(
    plan: AnchorPlan,
    batch_provider: Callable[[Sequence[int]], Any],
    scorer: Callable[[Any, Any], float],
) -> list[float]:
    """Scalar loss per anchor batch. ``batch_provider(start_row) -> (x, y)`` rebuilds
    the fixed batch from the memmap (byte-identical to the persisted stream);
    ``scorer(x, y) -> float`` runs the net under no_grad. Only finite scalars are
    returned -- a non-finite anchor loss is a hard error, never a silent NaN."""
    losses: list[float] = []
    for row in plan.start_indices:
        x, y = batch_provider(list(row))
        losses.append(_finite_float(scorer(x, y), what="loss"))
    if len(losses) != plan.anchor_batch_count:
        raise ValueError(
            f"scored {len(losses)} anchors, expected {plan.anchor_batch_count}")
    return losses


def candidate_anchor_losses(
    plan: AnchorPlan,
    batch_provider: Callable[[Sequence[int]], Any],
    scorer: Callable[[Any, Any], float],
) -> list[float] | None:
    """Candidate scoring with a DELIBERATE distinction between divergence and
    infrastructure failure -- three outcomes:

      * a full finite list  -> MEASURED (the candidate retained/degraded normally);
      * ``None``            -> the candidate produced a NON-FINITE anchor loss, i.e.
                               it diverged -- the ``diverge`` case the probe labels;
      * an exception PROPAGATES -> an INFRASTRUCTURE error (CUDA OOM, a data read
                               fault, a code bug) on an otherwise-clean candidate.

    Infrastructure errors are intentionally NOT caught here: a clean candidate that
    hit OOM must STOP the campaign, never be mislabeled "diverged". Only a genuine
    non-finite score maps to None. The BASE anchor losses use the strict
    ``evaluate_anchor_losses`` (a non-finite base loss is a hard error)."""
    losses: list[float] = []
    for row in plan.start_indices:
        x, y = batch_provider(list(row))   # infrastructure errors propagate -> stop
        value = float(scorer(x, y))        # (OOM / data fault / bug) -- never swallowed
        if not math.isfinite(value):
            return None                     # genuine candidate divergence
        losses.append(value)
    return losses if len(losses) == plan.anchor_batch_count else None


# -- resume-safe base-loss cache -------------------------------------------------

def base_cache_path(results_dir: Path | str, scale_path_id: str, base_sha: str) -> Path:
    """Cache path derived from ``scale_path_id`` + base SHA (NOT hardcoded to
    scale_1): one cache file per base snapshot, isolated per scale."""
    return (Path(results_dir) / str(scale_path_id) / "anchor_base_cache"
            / f"{str(base_sha)[:16]}.json")


def load_base_losses(cache_path: Path | str, plan: AnchorPlan) -> list[float] | None:
    """Load cached base anchor losses IF the cache matches this plan. A torn or
    missing cache returns None (safe to recompute). A cache whose fingerprint or
    base SHA does NOT match is an explicit error -- never silently reused."""
    cache_path = Path(cache_path)
    if not cache_path.exists():
        return None
    try:
        blob = json.loads(cache_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None  # torn write -> recompute
    if (blob.get("anchor_fingerprint") != plan.fingerprint
            or blob.get("base_checkpoint_sha256") != plan.base_checkpoint_sha256):
        raise ValueError(
            f"anchor base cache at {cache_path} does not match the current plan "
            f"(fingerprint/base SHA mismatch) -- refusing to reuse a stale cache")
    losses = blob.get("base_losses")
    if not isinstance(losses, list) or len(losses) != plan.anchor_batch_count:
        return None
    return [_finite_float(v, what="cached base loss") for v in losses]


def store_base_losses_atomic(
    cache_path: Path | str, plan: AnchorPlan, base_losses: Sequence[float]
) -> None:
    """Persist base anchor losses via temp-file + os.replace (atomic, resume-safe):
    a crash mid-write never leaves a half-file the loader would trust."""
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    blob = {
        "anchor_plan_id": plan.anchor_plan_id,
        "anchor_plan_version": plan.anchor_plan_version,
        "anchor_schema_version": plan.anchor_schema_version,
        "anchor_fingerprint": plan.fingerprint,
        "base_checkpoint_sha256": plan.base_checkpoint_sha256,
        "n_anchors": plan.anchor_batch_count,
        "base_losses": [_finite_float(v, what="base loss") for v in base_losses],
    }
    tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
    tmp.write_text(json.dumps(blob, allow_nan=False, indent=2), encoding="utf-8")
    os.replace(tmp, cache_path)


# -- typed anchor observation ----------------------------------------------------

def not_measured_diverged_observation(
    plan: AnchorPlan, horizon: int, *, reason: str
) -> dict[str, Any]:
    """The typed block for a SCHEDULED horizon (N50+) where the candidate diverged,
    so the anchor suite was attempted but produced a non-finite loss. Retention
    scalars are null, but the plan fingerprint is recorded (the suite WAS scheduled)
    -- distinct from the N20 not_scheduled placeholder, so a real campaign can never
    silently drop retention at a scheduled horizon."""
    return {
        "anchor_plan_id": plan.anchor_plan_id,
        "anchor_plan_version": plan.anchor_plan_version,
        "anchor_fingerprint": plan.fingerprint,
        "base_checkpoint_sha256": plan.base_checkpoint_sha256,
        "horizon": int(horizon),
        "status": "not_measured_diverged",
        "n_anchors": plan.anchor_batch_count,
        "base_losses": None, "candidate_losses": None, "loss_deltas": None,
        "mean_loss_delta": None, "worst_loss_delta": None,
        "improved_anchor_fraction": None, "measurement_origin": None,
        "evaluated_at_stage": None, "diverged_reason": str(reason),
    }


def anchor_observation(
    plan: AnchorPlan,
    base_losses: Sequence[float],
    candidate_losses: Sequence[float],
    *,
    horizon: int,
    evaluated_at_stage: str,
) -> dict[str, Any]:
    """Build the typed ``anchor_observation`` block for one measured horizon. The
    row is self-sufficient: it carries the per-anchor scalar losses AND the derived
    mean/worst/improved summaries, so offline retention analysis needs no cache
    join. Never carries a tensor. Sign contract: positive delta = candidate worse."""
    base = [_finite_float(v, what="base loss") for v in base_losses]
    cand = [_finite_float(v, what="candidate loss") for v in candidate_losses]
    if len(base) != len(cand) or len(cand) != plan.anchor_batch_count:
        raise ValueError(
            f"anchor length mismatch: base={len(base)} candidate={len(cand)} "
            f"plan={plan.anchor_batch_count}")
    deltas = [c - b for c, b in zip(cand, base)]
    mean_delta = sum(deltas) / len(deltas)
    worst_delta = max(deltas)
    improved_fraction = sum(1 for d in deltas if d < 0) / len(deltas)
    return {
        "anchor_plan_id": plan.anchor_plan_id,
        "anchor_plan_version": plan.anchor_plan_version,
        "anchor_fingerprint": plan.fingerprint,
        "base_checkpoint_sha256": plan.base_checkpoint_sha256,
        "horizon": int(horizon),
        "status": "measured",
        "n_anchors": plan.anchor_batch_count,
        "base_losses": base,
        "candidate_losses": cand,
        "loss_deltas": deltas,
        "mean_loss_delta": mean_delta,
        "worst_loss_delta": worst_delta,
        "improved_anchor_fraction": improved_fraction,
        "measurement_origin": "measured",
        "evaluated_at_stage": str(evaluated_at_stage),
    }
