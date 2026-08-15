"""SS3 acceptance: ``TournamentRecorder.record_full_features`` emits a
SECOND row shape (``row_kind: full_features``) to the SAME jsonl file
as ``record_candidate``. Additive only -- the existing ``candidate``
rows are byte-identical, the existing shape / contract is unchanged.

Tier: torch-free (the recorder module does NOT import torch).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_TOURNAMENT_CODE = (
    Path(__file__).resolve().parents[3]
    / "growth_tournament"
    / "2026-07-30-live-tournament"
    / "code"
)
_PROJECT_ROOT = str(Path(__file__).resolve().parents[5])
for _p in (_PROJECT_ROOT, str(_TOURNAMENT_CODE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from recorder import TournamentRecorder  # noqa: E402


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


# ---------------------------------------------------------------------------
# Test 1: record_full_features writes a second row shape to the same file.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_record_full_features_writes_second_row_shape(tmp_path):
    """A full-features row written via ``record_full_features`` lands in
    the SAME ``tournament_event_0000.jsonl`` file as the existing
    ``candidate`` rows, with ``row_kind == "full_features"``."""
    rec = TournamentRecorder(out_dir=tmp_path, event_index=0)
    rec.record_candidate(
        candidate_idx=0,
        candidate_id="cand_0",
        spec=None,
        raw_drops_per_rung=[0.1],
        tel={"construct_error": None},
        health_flags={},
        hard_broken=False,
        quarantined=False,
        objective_broken_reason="clean",
        survived=True,
        winner=True,
        degraded=False,
    )
    # Simulate a full-feature row produced by build_full_feature_row.
    full_row = {
        "row_kind": "full_features",
        "builder_id": "full_feature_row_1",
        "selection_null_reason": "phase_3_gated_no_train_holdout_split",
        "candidate_idx": 0,
        "features.loss_drop_vs_base_last": 0.69,
        "features.gradient_summary.median": 0.5,
        "candidate_genome.depth": 1,
        "selection_context.selection_reason": None,
        "probe.crn_base_loss_series": [3.0] * 20,
    }
    rec.record_full_features(candidate_idx=0, features=full_row)
    rec.finalize(
        rungs_planned=[1],
        rungs_actually_run=[1],
        candidates_probed=1,
        survivor_indices=[0],
        winner_index=0,
        winner_spec=None,
        fallback=None,
        budget_seconds=float("inf"),
        degraded=False,
    )
    rows = _read_jsonl(rec.path)
    assert len(rows) == 3, (
        f"expected 1 candidate + 1 full_features + 1 summary = 3 rows; "
        f"got {len(rows)}"
    )
    row_kinds = [r["row_kind"] for r in rows]
    assert row_kinds == ["candidate", "full_features", "summary"], (
        f"row kinds must be in this order; got {row_kinds}"
    )
    ff_row = rows[1]
    assert ff_row["row_kind"] == "full_features"
    assert ff_row["features.loss_drop_vs_base_last"] == pytest.approx(0.69)
    assert ff_row["candidate_genome.depth"] == 1
    assert ff_row["selection_context.selection_reason"] is None
    assert ff_row["probe.crn_base_loss_series"] == [3.0] * 20


# ---------------------------------------------------------------------------
# Test 2: existing record_candidate row shape is BYTE-IDENTICAL (no
# accidental field rename / removal by the SS3 patch).
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_record_candidate_row_shape_unchanged(tmp_path):
    """The existing ``candidate`` row's key set MUST be unchanged after
    SS3 lands (the SPEC's "purely additive" discipline)."""
    rec = TournamentRecorder(out_dir=tmp_path, event_index=0)
    rec.record_candidate(
        candidate_idx=0,
        candidate_id="cand_0",
        spec=None,
        raw_drops_per_rung=[0.1, 0.2],
        tel={"construct_error": None},
        tel_per_rung=[{"construct_error": None}],
        health_verdicts=[{"hard_broken": False, "quarantined": False,
                          "flags": {}, "reason": "clean"}],
        health_flags={},
        hard_broken=False,
        quarantined=False,
        objective_broken_reason="clean",
        survived=True,
        winner=True,
        degraded=False,
    )
    rec.finalize(
        rungs_planned=[1, 1],
        rungs_actually_run=[1, 1],
        candidates_probed=1,
        survivor_indices=[0],
        winner_index=0,
        winner_spec=None,
        fallback=None,
        budget_seconds=10.0,
        degraded=False,
    )
    rows = _read_jsonl(rec.path)
    cand = rows[0]
    expected_keys = {
        "row_kind", "candidate_idx", "candidate_id", "spec",
        "raw_drops_per_rung", "loss_drop_vs_base_last_window",
        "tel", "tel_per_rung", "health_verdicts", "health_flags",
        "hard_broken", "quarantined", "objective_broken_reason",
        "survived", "winner", "degraded",
    }
    assert set(cand.keys()) == expected_keys, (
        f"existing candidate row keys changed: "
        f"missing={expected_keys - set(cand.keys())} "
        f"extra={set(cand.keys()) - expected_keys}"
    )
    assert cand["row_kind"] == "candidate"


# ---------------------------------------------------------------------------
# Test 3: record_full_features with no features is a no-op row (still writes
# a line) -- the JSONL row count stays consistent, downstream parsers
# don't choke on a missing record_full_features call.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_record_full_features_no_candidate_call_still_writes(tmp_path):
    """When ``record_full_features`` is called WITHOUT any prior
    ``record_candidate`` call, the recorder still writes the full_features
    row -- the file's row count includes it (no orphan skip)."""
    rec = TournamentRecorder(out_dir=tmp_path, event_index=0)
    rec.record_full_features(
        candidate_idx=7,
        features={"row_kind": "full_features", "features.x": 1.0},
    )
    rec.finalize(
        rungs_planned=[],
        rungs_actually_run=[],
        candidates_probed=0,
        survivor_indices=[],
        winner_index=None,
        winner_spec=None,
        fallback="rotation",
        budget_seconds=float("inf"),
        degraded=True,
    )
    rows = _read_jsonl(rec.path)
    assert len(rows) == 2
    assert rows[0]["row_kind"] == "full_features"
    assert rows[0]["candidate_idx"] == 7
    assert rows[1]["row_kind"] == "summary"
    assert rows[1]["fallback"] == "rotation"
    assert rows[1]["degraded"] is True


# ---------------------------------------------------------------------------
# Test 4: record_full_features coerces non-finite floats to None so the
# JSONL ``allow_nan=False`` contract holds (the recorder's own
# _safe_float does this for ``record_candidate``; the new method must too).
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_record_full_features_coerces_nonfinite_to_none(tmp_path):
    rec = TournamentRecorder(out_dir=tmp_path, event_index=0)
    rec.record_full_features(
        candidate_idx=0,
        features={
            "row_kind": "full_features",
            "features.loss_drop_vs_base_last": float("inf"),
            "features.gradient_summary.median": float("nan"),
        },
    )
    rec.finalize(
        rungs_planned=[], rungs_actually_run=[], candidates_probed=0,
        survivor_indices=[], winner_index=None, winner_spec=None,
        fallback=None, budget_seconds=float("inf"), degraded=False,
    )
    rows = _read_jsonl(rec.path)
    ff = rows[0]
    assert ff["features.loss_drop_vs_base_last"] is None
    assert ff["features.gradient_summary.median"] is None
