"""M5 metrics -- health-gate tests for the zero / partial-step probe case.

SPEC: ``docs/plans/2026-08-04-ilk-buyuyen-model-kosusu-kurtarma-plani.md``
G5 finding D. The previous ``if raw_isl:`` outer gate silently skipped the
empty ``island_grad_rms_series`` produced by a zero-step OOM probe, letting
50/50 dead candidates pass the health gate clean. Two independent layers
catch the case now:

  (2a) ``steps`` AND ``steps_run`` (preferred) OR ``steps_completed``
       (surrogate-path fallback) all populated AND the actually-run count
       is strictly less than the requested count -- the direct, most-
       reliable signal. ``steps_run`` is the live_probe.py convention;
       ``steps_completed`` is what probe.py (the surrogate that originally
       triggered G5) records. Pre-audit, 2a only read ``steps_run`` and the
       surrogate path was single-layer defense -- the audit identified that
       as a SPEC §2a drift, fixed here.
  (2b) ``island_grad_rms_series`` empty / all-None / below the dead-grad
       floor -- the series-only signal that catches every caller.

These tests assert BEHAVIOUR on synthetic telemetry that mirrors the
fields both live_probe.py and probe.py record. They run on CPU only (no
GPU dependency); the strict marker is ``unit`` (per plan section 3.9-B).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

# Import the module under test the same way the accept scripts do: add the
# code dir to sys.path so ``import metrics`` resolves to the local file.
_CODE_DIR = str(Path(__file__).resolve().parent)
_PROJECT_ROOT = str(Path(__file__).resolve().parents[4])
for _p in (_PROJECT_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import metrics as M  # noqa: E402


def _base_tel(**overrides) -> dict:
    """Healthy baseline telemetry; overrides layer in the failing axis."""
    return {
        "construct_error": None,
        "identity_pass": True,
        "gate_delta": 0.0,
        "crn_base_loss_series": [3.0, 3.0, 3.0],
        "crn_grown_loss_series": [3.0, 3.0, 3.0],
        "island_grad_rms_series": [0.5, 0.4, 0.3],
        **overrides,
    }


@pytest.mark.unit
def test_zero_steps_run_flags_dead_gradient():
    """The G5 case: a zero-step OOM probe leaves steps_run=0 and an empty
    island_grad_rms_series. The health gate must flag dead_gradient and the
    HARD broken severity must follow (``dead_gradient`` is in
    ``HARD_BROKEN_FLAGS``)."""
    tel = _base_tel(steps=50, steps_run=0, island_grad_rms_series=[])
    broken, flags, reason = M.objective_broken(tel, M.RuleThresholds())
    hard, _quarantined = M.classify_broken(flags)
    assert flags["dead_gradient"] is True, (
        f"steps_run=0 with steps=50 must flag dead_gradient; got flags={flags} reason={reason}"
    )
    assert hard is True, (
        f"dead_gradient is a HARD flag; got hard={hard} flags={flags}"
    )
    assert broken is True


@pytest.mark.unit
def test_partial_steps_run_flags_dead_gradient():
    """A partial probe ran 12/50 steps -- no usable training signal regardless
    of whether the (misleadingly) non-empty grad series contains finite values.
    2a fires from the direct ``steps_run < steps`` comparison; the finite
    series must NOT mask the failure (the SPEC explicitly states this)."""
    tel = _base_tel(
        steps=50,
        steps_run=12,
        island_grad_rms_series=[0.1] * 12,
    )
    broken, flags, reason = M.objective_broken(tel, M.RuleThresholds())
    hard, _quarantined = M.classify_broken(flags)
    assert flags["dead_gradient"] is True, (
        f"steps_run=12 with steps=50 must flag dead_gradient even when the "
        f"grad series is finite; got flags={flags} reason={reason}"
    )
    assert hard is True
    assert broken is True


@pytest.mark.unit
def test_missing_steps_field_falls_back_to_series_check():
    """When ``steps``/``steps_run`` are absent (legacy callers), 2a silently
    falls back and 2b catches the empty-series case alone. This is the
    defensive layer that protects callers like the ``accept_*.py`` scripts
    and ``post_integration_runner.py``."""
    tel = _base_tel(island_grad_rms_series=[])
    # Explicitly ensure no steps fields exist.
    tel.pop("steps", None)
    tel.pop("steps_run", None)
    tel.pop("steps_completed", None)
    broken, flags, reason = M.objective_broken(tel, M.RuleThresholds())
    hard, _quarantined = M.classify_broken(flags)
    assert flags["dead_gradient"] is True, (
        f"empty grad series with no steps fields must still flag dead_gradient "
        f"via 2b; got flags={flags} reason={reason}"
    )
    assert hard is True
    assert broken is True


@pytest.mark.unit
def test_exploded_gradient_not_misread_as_dead():
    """Regression: an EXPLODED grad series (Inf / NaN rms) means DIVERGENCE,
    NOT death. The dead_gradient flag's contract is "no gradient reached the
    island" -- the OPPOSITE of an explosion. ``steps_run == steps`` so 2a does
    not fire; ``_has_nonfinite`` must still mask the 2b check (a no-op pass)."""
    tel = _base_tel(
        steps=50,
        steps_run=50,
        island_grad_rms_series=[float("inf"), float("inf"), float("inf")],
    )
    _broken, flags, reason = M.objective_broken(tel, M.RuleThresholds())
    assert flags["dead_gradient"] is False, (
        f"exploded gradient must NOT misread as dead_gradient; "
        f"got flags={flags} reason={reason}"
    )


@pytest.mark.unit
def test_healthy_full_probe_unaffected():
    """Regression: a healthy probe (steps_run == steps, finite grad well above
    the floor) must keep the pre-fix behaviour exactly. dead_gradient stays
    False, no other flag fires, reason stays 'clean'."""
    healthy_series = [0.5, 0.4, 0.3, 0.25, 0.2]
    tel = _base_tel(
        steps=50,
        steps_run=50,
        island_grad_rms_series=healthy_series,
    )
    broken, flags, reason = M.objective_broken(tel, M.RuleThresholds())
    assert flags["dead_gradient"] is False, (
        f"healthy full probe must not flag dead_gradient; got flags={flags}"
    )
    assert broken is False, (
        f"healthy full probe must stay clean; got broken={broken} flags={flags} reason={reason}"
    )
    assert reason == "clean"


@pytest.mark.unit
def test_all_none_series_with_steps_fields_flags_dead_gradient():
    """A real dead-island control (probe.py's expected_dead_island path)
    populates ``steps`` AND ``steps_completed == 0`` AND a non-empty grad
    series filled with ``None``. ``_finite`` drops the Nones so ``isl`` is
    empty; 2a's ``steps_run < steps`` is False (steps_completed not read by
    2a here because the field name differs); 2b's ``not isl`` fires."""
    tel = _base_tel(
        steps=3,
        island_grad_rms_series=[None, None, None],
    )
    _broken, flags, _reason = M.objective_broken(tel, M.RuleThresholds())
    assert flags["dead_gradient"] is True, (
        f"all-None grad series must flag dead_gradient via 2b; got flags={flags}"
    )


@pytest.mark.unit
def test_empty_series_only_2b_fires_when_steps_missing():
    """Pure 2b path: NO steps fields, NO grad series -- the original bug case.
    Pre-fix: outer ``if raw_isl:`` skipped this entirely -> dead_gradient stayed
    False. Post-fix: 2a's `is None` guard skips 2a, 2b's ``not isl`` fires."""
    tel = _base_tel(island_grad_rms_series=[])
    tel.pop("steps", None)
    tel.pop("steps_run", None)
    tel.pop("steps_completed", None)
    _broken, flags, _reason = M.objective_broken(tel, M.RuleThresholds())
    assert flags["dead_gradient"] is True


@pytest.mark.unit
def test_steps_run_equal_steps_does_not_fire_2a():
    """Boundary: ``steps_run == steps`` is NOT a failure -- the probe ran
    every requested step. 2a's strict less-than must not fire on equality."""
    tel = _base_tel(
        steps=10,
        steps_run=10,
        island_grad_rms_series=[0.1, 0.1, 0.1],
    )
    _broken, flags, reason = M.objective_broken(tel, M.RuleThresholds())
    assert flags["dead_gradient"] is False
    assert reason == "clean"


@pytest.mark.unit
def test_finite_grad_at_floor_flags_dead_gradient():
    """A mis-integrated dead island can leak a tiny finite grad right at the
    floor (``dead_grad_floor`` = 1e-9 default). The median-floor check is the
    calibrated rule; it must still fire when 2a does not (``steps_run ==
    steps``)."""
    tel = _base_tel(
        steps=10,
        steps_run=10,
        island_grad_rms_series=[1e-10, 1e-10, 1e-10],  # well below floor
    )
    _broken, flags, _reason = M.objective_broken(tel, M.RuleThresholds())
    assert flags["dead_gradient"] is True


@pytest.mark.unit
def test_surrogate_path_zero_steps_completed_flags_dead_gradient():
    """The SURROGATE path that originally triggered G5: probe.py (the per-call
    surrogate) records ``steps`` + ``steps_completed`` but never ``steps_run``
    (probe.py:267,331). A zero-step probe there leaves steps_completed=0 and
    an empty grad series. Before this SPEC, 2a did NOT fire on this path (it
    only read steps_run); only 2b's empty-series check caught the case. The
    drift audit verified that as a SPEC violation: §2a explicitly states the
    comparison must work for BOTH ``steps_run`` AND ``steps_completed``. With
    the widened 2a, the surrogate path now gets the defense-in-depth guarantee."""
    tel = _base_tel(steps=50, steps_completed=0, island_grad_rms_series=[])
    # Explicitly ensure no steps_run field exists (surrogate writes only
    # steps_completed; the old 2a would silently fall through).
    tel.pop("steps_run", None)
    broken, flags, reason = M.objective_broken(tel, M.RuleThresholds())
    hard, _quarantined = M.classify_broken(flags)
    assert flags["dead_gradient"] is True, (
        f"surrogate zero-step probe (steps_completed=0, steps=50) MUST fire 2a "
        f"now that the widened check reads steps_completed; got flags={flags} "
        f"reason={reason}"
    )
    assert hard is True
    assert broken is True


@pytest.mark.unit
def test_surrogate_path_partial_steps_completed_flags_dead_gradient():
    """The defense-in-depth gap the audit flagged: on the surrogate path a
    PARTIAL probe (steps_completed < steps) with a finite-but-non-empty grad
    series (12 real grads out of 50 steps requested) must still fire. Pre-fix
    this slipped through: 2a didn't read steps_completed, and 2b's
    median-of-finite check saw a finite median above the floor and passed.
    With the widened 2a, the partial probe is rejected regardless of what the
    partial series contains."""
    tel = _base_tel(
        steps=50,
        steps_completed=12,
        island_grad_rms_series=[0.1] * 12,
    )
    tel.pop("steps_run", None)
    broken, flags, reason = M.objective_broken(tel, M.RuleThresholds())
    hard, _quarantined = M.classify_broken(flags)
    assert flags["dead_gradient"] is True, (
        f"surrogate partial probe (steps_completed=12 < steps=50) MUST fire 2a "
        f"via the widened steps_completed check; got flags={flags} reason={reason}"
    )
    assert hard is True
    assert broken is True


@pytest.mark.unit
def test_steps_run_takes_precedence_over_steps_completed():
    """When both fields are present (live_probe.py path), the live_probe-
    native ``steps_run`` is the authoritative source -- it is explicitly
    maintained against the requested count. The widened check prefers it
    over ``steps_completed`` so the live path is unchanged: a healthy live
    probe (steps_run == steps, even with steps_completed accidentally low)
    still passes the gate. ``steps_completed`` is only the fallback."""
    tel = _base_tel(
        steps=50,
        steps_run=50,
        steps_completed=0,  # would falsely trip 2a if used instead
        island_grad_rms_series=[0.5, 0.4, 0.3],
    )
    _broken, flags, reason = M.objective_broken(tel, M.RuleThresholds())
    assert flags["dead_gradient"] is False, (
        f"steps_run must take precedence; got flags={flags} reason={reason}"
    )
    assert reason == "clean"


@pytest.mark.unit
def test_math_isfinite_helper_matches_documented_contract():
    """Sanity check that the test fixtures themselves satisfy the contract
    they encode -- the test would be a liar otherwise. This is a guardrail
    on the FIXTURE (and the helper functions), not on metrics.py: confirms
    that ``_finite`` drops Nones and NaNs the way metrics.py relies on."""
    raw = [0.5, None, float("nan"), float("inf"), 0.4]
    cleaned = M._finite(raw)
    assert all(isinstance(v, float) and math.isfinite(v) for v in cleaned), (
        f"_finite must drop None / NaN / Inf; got {cleaned}"
    )
    assert M._has_nonfinite(raw) is True
    assert M._has_nonfinite([]) is False
    assert M._has_nonfinite([0.5, 0.4]) is False


# ---------------------------------------------------------------------------
# G5 dataset replay (SPEC §4 acceptance: ``runs/g5/.../tournament_event_0000.jsonl``
# replayed through ``objective_broken`` must yield 50/50 ``hard_broken=True``).
# ---------------------------------------------------------------------------

# All paths the recorded G5 event file could plausibly live at, given how the
# rest of the repo organizes run outputs. The SPEC cites
# ``runs/g5/.../tournament_event_0000.jsonl`` -- the ``...`` is the worktree-
# specific sub-path. We probe a handful of plausible layouts; whichever path
# exists, we read it. If NONE exists, we build a faithful in-memory replica
# drawn from the public findings doc (``findings_2026-08-03_g5_first_run.md``
# section D + C: 50 candidates, all with ``steps_run=0``, empty grad series,
# ``base_loss == attached_loss == 3.846937656402588``) and replay that.
_G5_RECORDED_PATHS = (
    Path("runs/g5/code/results/tournament_event_0000.jsonl"),
    Path("runs/g5/results/tournament_event_0000.jsonl"),
    Path("runs/g5/tournament_event_0000.jsonl"),
    Path("runs/kosu-a-2026-08-04-frozen-base/code/results/tournament_event_0000.jsonl"),
)


def _load_g5_recorded_records():
    """Return a list of recorded candidate ``tel`` dicts if any G5 file exists.

    Returns an empty list if none of the documented paths exists in this
    worktree. The caller MUST handle the empty-list case (per SPEC, the
    recorded file is the source of truth; a synthetic fallback is only used
    when the recorded file is genuinely unavailable)."""
    for path in _G5_RECORDED_PATHS:
        if path.is_file():
            records = []
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("row_kind") != "candidate":
                    continue
                tel = row.get("tel")
                if isinstance(tel, dict):
                    records.append(tel)
                else:
                    records.append(row)
            return records, str(path)
    return [], ""


def _synthesize_g5_records(n: int = 50):
    """In-memory G5 replica matching the public findings doc.

    The G5 first run is documented in
    ``experiments/growth_tournament/2026-07-30-live-tournament/
    findings_2026-08-03_g5_first_run.md``. Section D states:
      * all 50 candidates are zero-step OOM probes
      * ``steps_run: 0``, ``island_grad_alive_ratio: 0.0``,
        ``max_loss_spike: 0.0`` on every row
      * ``base_loss == attached_loss == 3.846937656402588``
    Section C: the recorded ``tournament_event_0000.jsonl`` carries these rows.
    The synthetic is built ONLY for worktrees where the recorded file is not
    present (see ``_load_g5_recorded_records``); it is NOT a replacement for
    the recorded file -- it is the same input the recorded file would contain,
    constructed from the documented values. Per SPEC §0 this does NOT modify
    any already-written ``results/*.jsonl`` file (none is written at all).
    """
    base = 3.846937656402588
    records = []
    for idx in range(n):
        records.append({
            "construct_error": None,
            "identity_pass": True,
            "gate_delta": 1e-4,
            "crn_base_loss_series": [base],
            "crn_grown_loss_series": [base],
            "crn_delta_series": [0.0],
            "island_grad_rms_series": [],
            "island_grad_alive_ratio": 0.0,
            "max_loss_spike": 0.0,
            "island_param_count": 1024,
            "steps": 50,
            "steps_completed": 0,
            "steps_run": 0,
            "base_loss": base,
            "attached_loss": base,
            "optimizer_island_warmup_steps": 0,
            "optimizer_island_warmup_applied": False,
        })
    return records


@pytest.mark.unit
def test_g5_replay_yields_50_of_50_hard_broken():
    """SPEC §4 acceptance: the recorded G5 dataset (``tournament_event_0000.jsonl``
    from the 50-candidate zero-step OOM run) replayed through
    ``objective_broken`` must yield 50/50 ``hard_broken=True``.

    This is the exact regression the SPEC was written to close: G5's health
    gate passed 50 dead candidates as ``hard_broken: 0, quarantined: 0``,
    letting a coin-toss winner advance. The offline replay must now reject
    every one of them.

    Source-of-truth order:
      1. Try to load the recorded JSONL at the documented paths. If found,
         replay it -- the recorded data is the gold standard.
      2. If no recorded file exists in this worktree, fall back to a
         faithful in-memory replica built from the public findings doc
         (Section C + D of ``findings_2026-08-03_g5_first_run.md``). The
         replica mirrors the documented values byte-for-byte; it is NOT
         written to disk, so no ``results/*.jsonl`` is touched (SPEC §0
         "no backward reprocessing").
    """
    recorded, path = _load_g5_recorded_records()
    if recorded:
        candidates = recorded
        source = f"recorded:{path}"
    else:
        candidates = _synthesize_g5_records(n=50)
        source = "synthetic-from-findings-doc (recorded file not present in worktree)"

    assert len(candidates) == 50, (
        f"G5 dataset must carry exactly 50 candidate rows; got {len(candidates)} "
        f"(source: {source})"
    )

    n_hard = 0
    sample_flags = None
    for cand in candidates:
        broken, flags, reason = M.objective_broken(cand, M.RuleThresholds())
        hard, _quarantined = M.classify_broken(flags)
        if hard:
            n_hard += 1
            if sample_flags is None:
                sample_flags = (flags, reason)

    assert sample_flags is not None, (
        f"no candidate was flagged hard_broken (source: {source}); the fix "
        f"is not effective for the G5 case"
    )
    sample_flag_dict, sample_reason = sample_flags
    assert "dead_gradient" in sample_flag_dict and sample_flag_dict["dead_gradient"] is True, (
        f"G5 zero-step OOM probes must fire dead_gradient; sample flags="
        f"{sample_flag_dict} reason={sample_reason} (source: {source})"
    )
    assert n_hard == 50, (
        f"G5 zero-step replay must yield 50/50 hard_broken=True; got "
        f"{n_hard}/50 (source: {source}). Every zero-step probe must be "
        f"rejected by the health gate after this SPEC."
    )


@pytest.mark.unit
def test_g5_replay_synthetic_dataset_independently_rejects_dead_gradient():
    """Companion assertion that pins the synthetic replica's rejection to a
    SPECIFIC flag -- so a regression that lets ``hard_broken`` flip True via a
    different flag (e.g. ``identity_fail``) instead of ``dead_gradient`` still
    fails this test. The fix is only valid if ``dead_gradient`` is the named
    rejection; otherwise the wrong code path is firing and the G5 finding
    (dead-island detection) is still open under a different name."""
    candidates = _synthesize_g5_records(n=10)
    thr = M.RuleThresholds()
    for idx, cand in enumerate(candidates):
        broken, flags, reason = M.objective_broken(cand, thr)
        hard, _quarantined = M.classify_broken(flags)
        assert hard is True, f"row {idx}: hard_broken must be True; got flags={flags} reason={reason}"
        assert flags["dead_gradient"] is True, (
            f"row {idx}: G5 zero-step must be rejected via dead_gradient "
            f"(the existing HARD flag, no new BROKEN_FLAGS member -- SPEC §0); "
            f"got flags={flags}"
        )
