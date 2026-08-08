"""Phase 10.a reprobe helper.

Invoked from ``scripts/grow.py`` AFTER every committed growth so the
next round's micro-batch stays inside the grown model's real VRAM
budget (plan §A: a VRAM re-probe per growth stage).

Design choices:

* **Pure** -- takes a ``planner`` callable instead of touching CUDA
  itself, so tests inject a ``FakePlanner`` and the real caller wires
  a CUDA probe. Keeps the wiring boundary clean (composition root
  does not import script-level helpers).
* **OOM-safe** -- every probe that reports an OOM *verdict* returns
  ``None`` (caller keeps the previous plan) and emits a warning. A
  planner that *raises* a non-OOM error surfaces a loud
  :class:`PlannerError` instead of being disguised as OOM; the caller
  (the post-commit closure) catches it, logs it, keeps the previous
  plan, and continues. The growth run must never crash -- nor silently
  roll back a commit -- because the reprobe itself was unsafe.
* **Effective-token-preserving** -- the picked micro-batch is wrapped
  in a fresh ``BatchPlan`` via :func:`BatchPlan.build` with the SAME
  ``target_tokens_per_step`` as the previous plan; the helper never
  silently mutates only ``accum_steps`` (plan §C contract).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol


class PlannerError(RuntimeError):
    """A planner raised a NON-OOM exception (a real programming bug).

    §10.b hardening: OOM is signalled by a returned
    ``ProbeVerdict(kind=OOM)`` (the shrink path); a non-OOM failure
    is signalled by raising this. The helper deliberately does NOT
    disguise a programming bug as OOM. The caller (the post-commit
    closure in ``scripts/grow.py``) catches this, emits a loud log
    + telemetry, keeps the previous plan, and continues -- it MUST
    NOT let it escape into the growth controller, whose round
    ``try/except`` would silently roll back a valid growth commit.
    """


class _Net(Protocol):
    """Structural minimum; the planner decides how it inspects the net."""


class ProbeVerdictKind(StrEnum):
    """Typed outcome of a micro-batch memory probe."""

    FITS = "fits"
    OOM = "oom"


@dataclass(frozen=True)
class ProbeVerdict:
    """Memory-probe outcome for one candidate micro-batch.

    ``peak_reserved_gb`` drives the fit DECISION (it tracks the caching
    allocator's high-water mark, i.e. what ``nvidia-smi`` reports).
    ``peak_allocated_gb`` is §10.b telemetry only -- the gap between the
    two is the fragmentation/headroom signal a long campaign needs to
    diagnose why a batch plan changed.
    """

    kind: ProbeVerdictKind
    peak_reserved_gb: float | None = None
    peak_allocated_gb: float | None = None
    reason: str = ""

    @property
    def fits(self) -> bool:
        """Whether this candidate fits the current memory budget."""
        return self.kind is ProbeVerdictKind.FITS


class ProbePlanner(Protocol):
    """Return a typed verdict for one candidate micro-batch.

    A candidate that does not fit must be reported as
    ``ProbeVerdict(kind=OOM)`` -- the planner is expected to catch a
    real CUDA OOM itself and translate it to that verdict. If the
    planner RAISES, the helper treats it as a non-OOM programming bug
    and surfaces :class:`PlannerError` (it is not retried or disguised).
    """

    def __call__(self, net: _Net, micro_batch: int) -> ProbeVerdict: ...


def reprobe_max_batch(
    *,
    net: _Net,
    current_plan: "BatchPlan",
    planner: ProbePlanner,
    micro_batch_high: int,
    seq_len: int,
    min_micro_batch: int = 1,
) -> "BatchPlan | None":
    """Binary-search the largest micro-batch the planner accepts on ``net``.

    The default search range is shrink-friendly: ``[1, micro_batch_high]``.
    A caller may pass ``min_micro_batch`` to forbid shrinking below an
    explicit floor, but the current plan's micro-batch is NOT an implicit
    lower bound.

    Returns a fresh :class:`BatchPlan` with the picked micro-batch and
    the previous plan's ``target_tokens_per_step`` (ceil -- never
    round-down). Returns ``None`` if every candidate reports an OOM
    verdict; the caller should keep the previous plan and emit a
    warning.

    OOM vs error (§10.b): a candidate that does not fit must come back
    as ``ProbeVerdict(kind=OOM)`` (the shrink path). If the planner
    RAISES instead, the failure is a non-OOM programming bug and
    propagates as :class:`PlannerError` -- it is NOT disguised as OOM.

    Raises ``ValueError`` on invalid inputs (``seq_len <= 0``,
    ``micro_batch_high <= 0``, or ``min_micro_batch > micro_batch_high``);
    raises :class:`PlannerError` if the planner raises a non-OOM error.
    """
    from evolutionai.core.types.records import BatchPlan

    if seq_len <= 0:
        raise ValueError(
            f"reprobe_max_batch: seq_len must be positive, got {seq_len}"
        )
    if micro_batch_high <= 0:
        raise ValueError(
            f"reprobe_max_batch: micro_batch_high must be positive, "
            f"got {micro_batch_high}"
        )

    target = current_plan.target_tokens_per_step
    low = max(1, int(min_micro_batch))
    high = int(micro_batch_high)

    if low > high:
        raise ValueError(
            f"reprobe_max_batch: min_micro_batch ({low}) must be <= "
            f"micro_batch_high ({high})"
        )

    best = _binary_search_largest_fit(
        net=net, planner=planner, low=low, high=high,
    )

    if best is None:
        warnings.warn(
            f"reprobe_max_batch: all candidates OOM'd "
            f"(range [{low}, {high}]) -- caller keeps the previous plan "
            f"(micro_batch={current_plan.micro_batch})",
            RuntimeWarning,
            stacklevel=2,
        )
        return None

    accum = max(1, math.ceil(target / (best * seq_len)))
    return BatchPlan.build(
        target_tokens=target,
        micro_batch=best,
        seq_len=seq_len,
        accum_steps=accum,
    )


def _binary_search_largest_fit(
    *,
    net: _Net,
    planner: ProbePlanner,
    low: int,
    high: int,
) -> "int | None":
    """Return the largest ``b in [low, high]`` the planner accepts, or ``None``.

    A candidate that does not fit must come back as an OOM verdict; a
    single accepted value is sufficient (the monotonicity assumption --
    a larger batch needs at least as much memory as a smaller one --
    holds for a real probe but is verified here by the planner's
    contract).

    §10.b: a planner that RAISES a non-OOM exception is a programming
    bug, not a failed candidate. ``KeyboardInterrupt`` / ``SystemExit``
    propagate untouched; any other exception is wrapped in
    :class:`PlannerError` and raised loudly (never disguised as OOM).
    """
    accepted: int | None = None
    lo, hi = low, high
    while lo <= hi:
        mid = (lo + hi) // 2
        try:
            verdict = planner(net, mid)
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            raise PlannerError(
                f"reprobe_max_batch: planner raised at micro_batch={mid} "
                f"({type(exc).__name__}: {exc})"
            ) from exc

        if verdict.fits:
            accepted = mid
            lo = mid + 1
        else:
            hi = mid - 1

    return accepted
