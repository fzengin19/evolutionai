"""Plan §C -- ``RunStateCheckpoint.batch_plan`` field + round-trip.

The growth engine can mutate the per-round micro-batch (``BatchPlan``)
after a successful commit (plan §C). The resume path must therefore
persist and re-apply the latest ``BatchPlan`` so a paused-then-resumed
run continues with the same effective batch the live run would have
chosen. This test pins the field presence, default, and pickle
round-trip semantics.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from evolutionai.core.types.records import BatchPlan, Snapshot
from evolutionai.orchestration.run_state import RunStateCheckpoint


def _empty_snapshot() -> Snapshot:
    return Snapshot(step=0, net_state={}, optim_state={})


@pytest.mark.unit
def test_run_state_checkpoint_default_batch_plan_is_none() -> None:
    """A freshly-constructed checkpoint has ``batch_plan == None`` so
    legacy pre-§C checkpoints (pickled before this field existed) load
    cleanly via ``getattr(loaded, "batch_plan", None)`` semantics.

    The ``None`` default is load-bearing for forward compatibility:
    older pickles do NOT contain the field, and a missing-attribute
    read would ``AttributeError`` on a strict dataclass.
    """

    ckpt = RunStateCheckpoint(snapshot=_empty_snapshot(), catalog_hash="a" * 64)

    assert hasattr(ckpt, "batch_plan")
    assert ckpt.batch_plan is None


@pytest.mark.unit
def test_run_state_checkpoint_accepts_batch_plan_kwarg() -> None:
    plan = BatchPlan(
        micro_batch=16,
        accum_steps=4,
        seq_len=2048,
        target_tokens_per_step=131072,
        effective_tokens=131072,
    )

    ckpt = RunStateCheckpoint(snapshot=_empty_snapshot(), catalog_hash="a" * 64, batch_plan=plan)

    assert ckpt.batch_plan is plan


@pytest.mark.unit
def test_run_state_checkpoint_pickle_round_trip_preserves_batch_plan(
    tmp_path: Path,
) -> None:
    """The batch plan must survive pickle round-trip byte-exactly:
    ``frozen=True`` dataclasses are picklable but the resume path must
    read an equivalent plan after a fresh-process load."""

    plan = BatchPlan(
        micro_batch=8,
        accum_steps=2,
        seq_len=512,
        target_tokens_per_step=8192,
        effective_tokens=8192,
    )
    ckpt = RunStateCheckpoint(snapshot=_empty_snapshot(), catalog_hash="a" * 64, batch_plan=plan)
    path = tmp_path / "run_state.pkl"
    ckpt.save(path)

    loaded = RunStateCheckpoint.load(path)

    assert loaded.batch_plan == plan


@pytest.mark.unit
def test_run_state_checkpoint_pickle_round_trip_with_none_batch_plan(
    tmp_path: Path,
) -> None:
    """A checkpoint with ``batch_plan=None`` (e.g. captured before any
    post-commit re-probe happened) must load with ``None`` intact, not
    with a synthetic empty plan."""

    ckpt = RunStateCheckpoint(snapshot=_empty_snapshot(), catalog_hash="a" * 64)
    path = tmp_path / "run_state.pkl"
    ckpt.save(path)

    loaded = RunStateCheckpoint.load(path)

    assert loaded.batch_plan is None


# --- §10.b: load-boundary validation -------------------------------------


@pytest.mark.unit
def test_load_rejects_corrupt_micro_batch_zero(tmp_path: Path) -> None:
    """A ``batch_plan`` with ``micro_batch=0`` is rejected at the load
    boundary, before any live train-loop / corpus state is touched."""
    bad = BatchPlan(
        micro_batch=0,
        accum_steps=1,
        seq_len=4,
        target_tokens_per_step=4,
        effective_tokens=0,
    )
    ckpt = RunStateCheckpoint(snapshot=_empty_snapshot(), catalog_hash="a" * 64, batch_plan=bad)
    path = tmp_path / "run_state.pkl"
    ckpt.save(path)

    with pytest.raises(ValueError, match="micro_batch"):
        RunStateCheckpoint.load(path)


@pytest.mark.unit
def test_load_rejects_effective_tokens_mismatch(tmp_path: Path) -> None:
    """``effective_tokens`` must equal micro_batch * accum_steps * seq_len."""
    bad = BatchPlan(
        micro_batch=8,
        accum_steps=2,
        seq_len=4,
        target_tokens_per_step=64,
        effective_tokens=999,  # != 8 * 2 * 4 == 64
    )
    ckpt = RunStateCheckpoint(snapshot=_empty_snapshot(), catalog_hash="a" * 64, batch_plan=bad)
    path = tmp_path / "run_state.pkl"
    ckpt.save(path)

    with pytest.raises(ValueError, match="effective_tokens"):
        RunStateCheckpoint.load(path)


@pytest.mark.unit
def test_load_rejects_negative_counter(tmp_path: Path) -> None:
    """A negative run-level counter is rejected at load."""
    ckpt = RunStateCheckpoint(snapshot=_empty_snapshot(), catalog_hash="a" * 64, round=-1)
    path = tmp_path / "run_state.pkl"
    ckpt.save(path)

    with pytest.raises(ValueError, match="round"):
        RunStateCheckpoint.load(path)


@pytest.mark.unit
def test_load_rejects_non_finite_detector_history(tmp_path: Path) -> None:
    """A NaN/inf in ``detector_history`` would poison the slope detector;
    reject it at the load boundary."""
    ckpt = RunStateCheckpoint(
        snapshot=_empty_snapshot(),
        catalog_hash="a" * 64,
        detector_history=[0.5, float("nan"), 0.4],
    )
    path = tmp_path / "run_state.pkl"
    ckpt.save(path)

    with pytest.raises(ValueError, match="detector_history"):
        RunStateCheckpoint.load(path)


@pytest.mark.unit
def test_load_accepts_valid_checkpoint_with_full_state(tmp_path: Path) -> None:
    """A fully-populated, consistent checkpoint passes validation."""
    plan = BatchPlan(
        micro_batch=8,
        accum_steps=2,
        seq_len=4,
        target_tokens_per_step=64,
        effective_tokens=64,
    )
    ckpt = RunStateCheckpoint(
        snapshot=_empty_snapshot(),
        catalog_hash="a" * 64,
        round=3,
        recipe_call_count=5,
        detector_history=[0.5, 0.45, 0.4],
        warm_steps_done=10,
        evaluator_call_count=2,
        batch_plan=plan,
    )
    path = tmp_path / "run_state.pkl"
    ckpt.save(path)

    loaded = RunStateCheckpoint.load(path)

    assert loaded.batch_plan == plan
    assert loaded.round == 3

def test_save_is_atomic_overwrite_leaves_no_tmp(tmp_path: Path) -> None:
    """F11-1: ``save`` is called at every ROUND boundary of a live run,
    so it must atomically replace the previous checkpoint (tmp +
    os.replace) and never leave a partial ``.tmp`` behind.
    """
    path = tmp_path / "run_state.pkl"
    RunStateCheckpoint(snapshot=_empty_snapshot(), catalog_hash="a" * 64, round=1).save(path)
    RunStateCheckpoint(snapshot=_empty_snapshot(), catalog_hash="a" * 64, round=2).save(path)
    assert not (tmp_path / "run_state.pkl.tmp").exists()
    assert RunStateCheckpoint.load(path).round == 2
