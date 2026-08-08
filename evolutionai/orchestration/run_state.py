"""RunStateCheckpoint: persist + restore the long-horizon growth
controller so a paused run can RESUME on a fresh process
(plan §8 vertical slice Phase 11a).

Composition-root contract: this module owns the I/O path. The
concrete serialization format is pickle (the
``ArchitectureRecord`` and ``Snapshot`` value objects are
dataclasses with pickle support; we deliberately do NOT use a
text format because the snapshot's ``optim_state`` is a deeply
nested dict that ``json`` cannot round-trip).

Layering contract: the checkpoint sits ABOVE the
``StateStoreImpl`` capture/restore path. ``StateStoreImpl``
already handles ``net_state + optim_state + scaler_state +
rng_state + arch_record`` byte-exact; the checkpoint extends
that to RUN-LEVEL metadata (round counter, recipe position,
detector history, growth report, warm-step count, evaluator
call count) so a paused run can resume from the same point.

Resume contract: a checkpoint saved at round ``k`` of ``N``
restores:
  1. The live ``net`` + ``optim`` byte-exactly (Phase 8
     structural-delete rebuild via ``StateStoreImpl.restore``).
  2. The ``Recipe`` position (so the next ``next()`` returns
     the same LegoSpec as the unpaused run).
  3. The ``SaturationDetector`` history (so the next
     ``should_grow(history=...)`` decision is identical).
  4. The ``Evaluator`` call-count (so the next
     ``evaluate(...)`` uses the same CRN seed offset).
  5. The growth controller's own counters (round, commits,
     rollbacks, final_loss).

The test surface (``test_resume_byte_exact``) verifies the
end-to-end resume contract: an N-round run paused at round
``k`` + resumed to ``N`` produces a byte-equal terminal
network to a single uninterrupted N-round run. Determinism
is enforced by the upstream ``SlopeSaturationDetector`` +
``EvalDriver`` + ``AlternatingLegoRecipe`` CRN chain.
"""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evolutionai.core.types.records import BatchPlan, Snapshot
from evolutionai.runtime.atomic_io import atomic_write


@dataclass
class RunStateCheckpoint:
    """Persistable snapshot of the run-level controller state.

    The ``snapshot`` field is a Phase 8 ``Snapshot`` (carries
    net/optim/scaler/RNG/arch_record byte-exact via
    ``StateStoreImpl.capture``). The remaining fields are
    RUN-LEVEL metadata that ``StateStoreImpl`` does not know
    about -- they are required to make the next round's
    behaviour identical to the unpaused run's behaviour.

    Attributes:
        snapshot: the Phase 8 ``Snapshot`` (byte-exact
            net+optim+RNG+arch_record).
        round: number of rounds COMPLETED before this
            checkpoint was captured (0 at warm-up start;
            ``N`` after a successful N-round run).
        recipe_call_count: ``AlternatingLegoRecipe._call_count``
            at checkpoint time. The recipe's
            ``preset_for_step(step_idx)`` uses
            ``step_idx % len(cycle)``; restoring the counter
            restores the next-spec deterministically.
        detector_history: the val-loss history the
            ``SlopeSaturationDetector`` had observed up to
            the checkpoint.
        growth_report: ``GrowthReport.__dict__`` at
            checkpoint time -- restores ``commits`` /
            ``rollbacks`` / ``final_loss`` /
            ``final_block_count`` / ``rounds`` so the resumed
            run's counters match the unpaused run's.
        warm_steps_done: how many ``TrainLoop.run_segment``
            steps the WARM phase has consumed (the state
            machine reads this to resume mid-warm).
        evaluator_call_count: ``EvalDriver._call_count`` at
            checkpoint time. The CRN seed for the next
            ``evaluate(net)`` is ``self._seed + call_count``;
            restoring the counter restores the CRN.
        batch_plan: latest ``BatchPlan`` the live run applied
            (plan §C). ``None`` for legacy checkpoints or
            before any post-commit re-probe happened; the
            resume path treats ``None`` as "keep step-0
            accum_steps, no corpus batch mutation".
    """

    snapshot: Snapshot
    round: int = 0
    recipe_call_count: int = 0
    detector_history: list[float] = field(default_factory=list)
    growth_report: dict[str, Any] = field(default_factory=dict)
    warm_steps_done: int = 0
    evaluator_call_count: int = 0
    batch_plan: BatchPlan | None = None
    # Phase A1 (SPEC v2 T5): the engine's catalog hash captured at
    # base build time. ``None`` (legacy checkpoint / in-memory
    # construction) fails ``validate`` -- a checkpoint WITHOUT a
    # catalog hash is a hard error at LOAD time ("missing hash in an
    # existing run-state = hard error with a clear message, no
    # silent adoption"). The GrowthController asserts the live
    # ``compute_catalog_hash()`` equals this value at every commit.
    catalog_hash: str | None = None

    def validate(self) -> None:
        """Reject a structurally invalid checkpoint at the load boundary
        (§10.b hardening).

        A long-horizon resume must fail LOUDLY here -- before any live
        train-loop / corpus / state-machine object is mutated -- rather
        than silently restoring a corrupt counter or an inconsistent
        ``BatchPlan`` that would then drive a campaign off the rails.

        ``detector_history`` is required to be a sequence of FINITE
        floats: the ``SlopeSaturationDetector`` fits a slope over the
        history, so a NaN/inf would poison every downstream growth
        decision. (If a future detector deliberately tolerates
        non-finite sentinels, relax this check and document the
        sentinel here.)

        ``catalog_hash`` (Phase A1 / SPEC v2 T5): an empty / missing
        value fails loudly with a clear message -- a checkpoint
        saved without a catalog hash cannot be resumed against the
        current engine, so the resume path aborts instead of
        silently adopting the new catalog.

        Raises:
            ValueError: with a precise field message on any violation.
        """
        for name in (
            "round",
            "recipe_call_count",
            "warm_steps_done",
            "evaluator_call_count",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(
                    f"RunStateCheckpoint.validate: {name} must be an int, "
                    f"got {type(value).__name__}"
                )
            if value < 0:
                raise ValueError(
                    f"RunStateCheckpoint.validate: {name} must be >= 0, "
                    f"got {value}"
                )

        # Phase A1 (SPEC v2 T5): the catalog hash must be a non-empty
        # string. ``None`` (the dataclass default) and ``""`` both
        # fail -- a checkpoint saved without the hash cannot be
        # resumed against the current engine.
        catalog_hash = self.catalog_hash
        if not isinstance(catalog_hash, str):
            raise ValueError(
                f"RunStateCheckpoint.validate: catalog_hash must be a "
                f"str (Phase A1 / SPEC v2 T5), got {type(catalog_hash).__name__}"
            )
        if not catalog_hash:
            raise ValueError(
                "RunStateCheckpoint.validate: catalog_hash is empty "
                "(Phase A1 / SPEC v2 T5 -- 'missing hash in an existing "
                "run-state = hard error with a clear message, no silent "
                "adoption'). The engine's catalog (lego kinds + axis "
                "registry + generator version) must be captured at base "
                "build time and threaded into every save."
            )

        history = self.detector_history
        if not isinstance(history, (list, tuple)):
            raise ValueError(
                "RunStateCheckpoint.validate: detector_history must be a "
                f"list-like sequence, got {type(history).__name__}"
            )
        for i, h in enumerate(history):
            if isinstance(h, bool) or not isinstance(h, (int, float)):
                raise ValueError(
                    f"RunStateCheckpoint.validate: detector_history[{i}] "
                    f"must be a real number, got {type(h).__name__}"
                )
            if not math.isfinite(float(h)):
                raise ValueError(
                    f"RunStateCheckpoint.validate: detector_history[{i}] "
                    f"must be finite, got {h!r}"
                )

        plan = self.batch_plan
        if plan is not None:
            if not isinstance(plan, BatchPlan):
                raise ValueError(
                    "RunStateCheckpoint.validate: batch_plan must be a "
                    f"BatchPlan or None, got {type(plan).__name__}"
                )
            fields = {
                "micro_batch": plan.micro_batch,
                "accum_steps": plan.accum_steps,
                "seq_len": plan.seq_len,
                "target_tokens_per_step": plan.target_tokens_per_step,
                "effective_tokens": plan.effective_tokens,
            }
            for fname, fval in fields.items():
                if not isinstance(fval, int) or isinstance(fval, bool):
                    raise ValueError(
                        f"RunStateCheckpoint.validate: batch_plan.{fname} "
                        f"must be an int, got {type(fval).__name__}"
                    )
                if fval < 1:
                    raise ValueError(
                        f"RunStateCheckpoint.validate: batch_plan.{fname} "
                        f"must be >= 1, got {fval}"
                    )
            expected = plan.micro_batch * plan.accum_steps * plan.seq_len
            if plan.effective_tokens != expected:
                raise ValueError(
                    "RunStateCheckpoint.validate: batch_plan.effective_tokens "
                    f"({plan.effective_tokens}) must equal micro_batch * "
                    f"accum_steps * seq_len ({expected})"
                )

        # §10.b round-4 QA (C-6): ``growth_report`` is restored into live
        # controller counters and read by ``EngineSM.resume``; reject a
        # non-dict, and a non-int for the integer counters if present.
        # ``final_loss`` is intentionally NOT finiteness-checked -- NaN is a
        # legitimate initial value.
        report = self.growth_report
        if not isinstance(report, dict):
            raise ValueError(
                "RunStateCheckpoint.validate: growth_report must be a dict, "
                f"got {type(report).__name__}"
            )
        for key in ("warm_steps_done", "growth_commits", "growth_rollbacks"):
            if key in report:
                value = report[key]
                if not isinstance(value, int) or isinstance(value, bool):
                    raise ValueError(
                        f"RunStateCheckpoint.validate: growth_report[{key!r}] "
                        f"must be an int, got {type(value).__name__}"
                    )
                if value < 0:
                    raise ValueError(
                        f"RunStateCheckpoint.validate: growth_report[{key!r}] "
                        f"must be >= 0, got {value}"
                    )

    def save(self, path: str | Path) -> None:
        """Serialize to ``path`` via pickle. The parent directory
        is created if missing. The format is deliberately
        opaque (pickle); the resume path is paired with the
        save path (a fresh ``build_graph`` + ``load`` in the
        same code revision).

        The write is ATOMIC + DURABLE (the shared ``atomic_write``
        helper: tmp file -> fsync(file) -> replace -> fsync(parent
        dir)): this checkpoint is saved at every round boundary of a
        live run, so a crash mid-write must never corrupt the previous
        good checkpoint.
        """
        # Atomic + durable via the shared helper: temp -> fsync(file) -> replace ->
        # fsync(parent dir). The previous version fsynced NOTHING (not the file, not
        # the dir), so a crash could lose this round-boundary checkpoint entirely.
        with atomic_write(Path(path)) as fh:
            pickle.dump(self, fh)

    @classmethod
    def load(cls, path: str | Path) -> RunStateCheckpoint:
        """Load from ``path`` (the inverse of ``save``).
        Raises ``FileNotFoundError`` if the file does not
        exist; the resume path is responsible for catching
        that and starting from scratch instead.
        """
        with Path(path).open("rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, cls):
            raise TypeError(
                f"RunStateCheckpoint.load: expected "
                f"{cls.__name__}; got {type(obj).__name__}"
            )
        # §10.b: reject a structurally invalid checkpoint HERE, before
        # the caller touches any live train-loop / corpus / state-machine.
        obj.validate()
        return obj
