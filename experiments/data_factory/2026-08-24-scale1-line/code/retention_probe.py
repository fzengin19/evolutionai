"""The fixed-anchor retention suite. Monitoring only -- it never gates anything.

Protocol sections 5.B and 8.5. Every candidate is scored on the SAME eight
batches at every horizon it reaches, so a retention delta is comparable across
candidates, across horizons and across events.

Two facts the row must carry so the sign is never misread:

* a POSITIVE delta means the grown candidate is WORSE than the frozen base on
  the control set. Higher is not better here.
* the base losses are computed once per snapshot and cached against a
  FINGERPRINT of the plan. If the plan changes, the cache misses rather than
  silently returning deltas measured against different text.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from .preregistration import ANCHOR_BATCH_COUNT
from .row_contract import ANCHOR_HORIZONS, AnchorStatus

ANCHOR_PLAN_ID = "scale1_line_anchor_plan"
ANCHOR_PLAN_VERSION = 1


@dataclass(frozen=True)
class AnchorPlan:
    """Which batches the suite scores, as indices -- never as tensors.

    Taken from the FIRST `ANCHOR_BATCH_COUNT` batches of the base checkpoint's
    persisted validation stream definition, which is an exact interface match:
    that definition is already a list of window starts.
    """

    starts: tuple[tuple[int, ...], ...]
    seq_len: int
    plan_id: str = ANCHOR_PLAN_ID
    version: int = ANCHOR_PLAN_VERSION

    @property
    def n_anchors(self) -> int:
        return len(self.starts)

    @property
    def fingerprint(self) -> str:
        """Identifies the plan by its content, so a changed plan cannot reuse
        a cached base measurement."""
        payload = json.dumps(
            {
                "plan_id": self.plan_id,
                "version": self.version,
                "seq_len": self.seq_len,
                "starts": [list(row) for row in self.starts],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def plan_from_validation_stream(payload: dict[str, Any]) -> AnchorPlan:
    """Build the plan from a persisted `FixedValStream` definition."""
    starts = payload.get("starts")
    if not starts:
        raise ValueError("validation stream payload carries no window starts")
    taken = [tuple(int(index) for index in row) for row in starts[:ANCHOR_BATCH_COUNT]]
    if len(taken) < ANCHOR_BATCH_COUNT:
        raise ValueError(
            f"the validation stream holds {len(taken)} batches, fewer than the "
            f"{ANCHOR_BATCH_COUNT} the anchor suite requires"
        )
    return AnchorPlan(starts=tuple(taken), seq_len=int(payload["seq_len"]))


class BaseAnchorCache:
    """Base losses, computed once per snapshot and keyed by plan and snapshot.

    Keyed by BOTH, because either changing invalidates the measurement: a new
    base is a different model, and a new plan is different text.
    """

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], tuple[float, ...]] = {}

    def get_or_compute(
        self,
        *,
        plan: AnchorPlan,
        base_checkpoint_sha256: str,
        compute: Callable[[], Sequence[float]],
    ) -> tuple[float, ...]:
        key = (plan.fingerprint, str(base_checkpoint_sha256))
        if key not in self._entries:
            self._entries[key] = tuple(float(value) for value in compute())
        return self._entries[key]

    def __len__(self) -> int:
        return len(self._entries)


def observe(
    *,
    plan: AnchorPlan,
    base_losses: Sequence[float],
    candidate_losses: Sequence[float] | None,
    horizon: int,
    base_checkpoint_sha256: str,
    diverged: bool = False,
) -> dict[str, Any]:
    """The anchor block for one candidate at one horizon.

    `candidate_losses=None` with `diverged=True` records an attempted-but-
    unmeasurable suite. That is a different fact from 'not scheduled', and the
    row contract enforces the difference: a real collection may never leave a
    scheduled horizon unmeasured.
    """
    scheduled = int(horizon) in ANCHOR_HORIZONS
    block: dict[str, Any] = {
        "anchor_plan_id": plan.plan_id,
        "anchor_plan_version": plan.version,
        "anchor_fingerprint": plan.fingerprint,
        "base_checkpoint_sha256": str(base_checkpoint_sha256),
        "horizon": int(horizon),
        "n_anchors": plan.n_anchors,
        "measurement_origin": "line_retention_probe",
        "evaluated_at_stage": int(horizon),
        "base_losses": None,
        "candidate_losses": None,
        "loss_deltas": None,
        "mean_loss_delta": None,
        "worst_loss_delta": None,
        "improved_anchor_fraction": None,
        "status": AnchorStatus.NOT_SCHEDULED.value,
    }
    if not scheduled:
        return block

    if candidate_losses is None or diverged:
        block["status"] = AnchorStatus.NOT_MEASURED_DIVERGED.value
        block["base_losses"] = [float(value) for value in base_losses]
        return block

    base = [float(value) for value in base_losses]
    candidate = [float(value) for value in candidate_losses]
    if len(base) != len(candidate):
        raise ValueError(
            f"anchor arms must be aligned, got {len(base)} base and "
            f"{len(candidate)} candidate losses"
        )
    # POSITIVE means the candidate is WORSE than the base. Stated in the
    # subtraction order itself so no caller has to remember the convention.
    deltas = [cand - ref for ref, cand in zip(base, candidate)]
    block.update(
        {
            "status": AnchorStatus.MEASURED.value,
            "base_losses": base,
            "candidate_losses": candidate,
            "loss_deltas": deltas,
            "mean_loss_delta": sum(deltas) / len(deltas),
            "worst_loss_delta": max(deltas),
            "improved_anchor_fraction": sum(1 for d in deltas if d < 0) / len(deltas),
        }
    )
    return block
