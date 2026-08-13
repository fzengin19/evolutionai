"""Tests for the G5 measurement harness (SPEC §5).

The test plan is the audit's scope: T1..T12. The fixtures all
use the production ``RelativeSlowdownDetector`` and
``NaturalOrBackstopTrigger``; the test driver wraps the OUTER
trigger (SPEC R1-2) so the wrapper exercises the same seams
the harness exercises.

A test that cannot be made to fail by breaking what it claims to
check is not a test -- per SPEC step 5. Each test below uses
the smallest meaningful BREAK and the test plan names the
mutation that must turn it red.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

# Path bootstrap.
_THIS = Path(__file__).resolve().parent
_REPO = _THIS.parents[3]
_SURROGATE = (
    _THIS.parents[2] / "growth_surrogate" / "2026-07-06-probe-discrimination" / "code"
)
for _p in (str(_REPO), str(_THIS), str(_SURROGATE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_kosu_a  # noqa: E402
from run_kosu_a import (  # noqa: E402
    RUN_A_SPEC,
    TINY_SPEC,
    KosuADriver,
    _KosuASpec,
    build_run_a_base_spec,
    resolve_base_tokens_per_step,
)

from evolutionai.core.interfaces.growth import SaturationDetector  # noqa: E402
from relative_slowdown_detector import (  # noqa: E402
    DEFAULT_RATIO_THRESHOLD,
    DEFAULT_SMOOTHING,
    GateAwareNaturalTrigger,
    NaturalOrBackstopTrigger,
    RelativeSlowdownDetector,
)

from round_logger import RoundLogger, _classify_reason_code, _json_safe  # noqa: E402
from recorder import TournamentRecorder  # noqa: E402
import g5_measurement  # noqa: E402


def test_non_positive_current_drop_never_fires_growth() -> None:
    """A worsening validation window is a refusal, never saturation."""
    detector = RelativeSlowdownDetector(
        smoothing=1,
        grad_cv_fn=lambda: 0.1,
        grad_live_fn=lambda: 2,
    )
    assert detector.should_grow(history=[3.0, 2.0, 2.2]) is False
    assert detector.latest["fired"] is False
    assert detector.latest["current_drop"] < 0.0
    assert detector.latest["ratio"] < 0.0
    assert "non-positive" in detector.latest["reason"]
    assert detector.should_grow(history=[3.0, 2.0, 2.2]) is False
    assert detector.latest["nonpositive_streak"] == 2


def test_non_finite_loss_signal_never_fires_growth() -> None:
    """NaN/Inf validation evidence is a refusal, never saturation."""
    detector = RelativeSlowdownDetector(
        smoothing=1,
        grad_cv_fn=lambda: 0.1,
        grad_live_fn=lambda: 2,
    )
    assert detector.should_grow(
        history=[3.0, 2.0, float("nan")]
    ) is False
    assert detector.latest["fired"] is False
    assert detector.latest["reason"].startswith("non-finite loss signal")


def test_new_segment_resets_nonpositive_streak() -> None:
    """A committed Lego starts health accounting from zero."""
    detector = RelativeSlowdownDetector(
        smoothing=1,
        grad_cv_fn=lambda: 0.1,
        grad_live_fn=lambda: 2,
    )
    detector.should_grow(history=[3.0, 2.0, 2.2])
    detector.should_grow(history=[3.0, 2.0, 2.2])
    assert detector.latest["nonpositive_streak"] == 2

    detector.note_growth_event(3)
    detector.should_grow(history=[3.0, 2.0, 1.0, 0.0, -1.0, -0.8])
    assert detector.latest["nonpositive_streak"] == 1


def test_unknown_live_gradient_count_refuses_growth() -> None:
    """A gradient CV without a live-block count is not evidence."""
    detector = RelativeSlowdownDetector(
        smoothing=2,
        grad_cv_fn=lambda: 0.1,
        grad_live_fn=None,
    )
    assert detector.should_grow(history=[3.0, 2.0, 1.0, 0.9, 0.8]) is False


def test_gate_inspection_error_is_not_sticky() -> None:
    """A transient gate API error must not poison later closed-gate rows."""
    calls = [0]

    def inspect_gate() -> bool:
        calls[0] += 1
        if calls[0] == 1:
            raise RuntimeError("transient")
        return False

    natural = RelativeSlowdownDetector(
        smoothing=1,
        grad_cv_fn=lambda: 0.1,
        grad_live_fn=lambda: 2,
    )
    trigger = GateAwareNaturalTrigger(
        natural,
        gate_open_fn=inspect_gate,
        clock=lambda: 0.0,
    )
    trigger.note_growth_event(history_length=1)
    history = [3.0, 2.0, 1.0, 0.9]
    assert trigger.should_grow(history=history) is False
    assert "inspection failed" in natural.latest["reason"]
    assert trigger.should_grow(history=history) is False
    assert natural.latest["reason"] == "newest Lego gate is not terminally open"


def test_strict_round_logger_stops_on_missing_telemetry(tmp_path: Path) -> None:
    """Production strict logging cannot turn a missing verdict into nulls."""

    class BrokenNatural:
        @property
        def latest(self):
            raise RuntimeError("broken telemetry")

    class BrokenOuter(SaturationDetector):
        natural = BrokenNatural()
        last_trigger = None

        def should_grow(self, *, history):
            return True

        def note_growth_event(self, history_length):
            del history_length

    logger = RoundLogger(
        BrokenOuter(),
        run_dir=tmp_path,
        strict_io=True,
    )
    with pytest.raises(RuntimeError, match="telemetry extraction"):
        logger.should_grow(history=[3.0, 2.0])


def test_gate_aware_trigger_blocks_next_lego_until_terminal_open() -> None:
    """A saturated loss curve cannot bypass a closed newest Lego gate."""
    state = {"open": False}
    natural = RelativeSlowdownDetector(
        smoothing=1,
        grad_cv_fn=lambda: 0.1,
        grad_live_fn=lambda: 2,
    )
    trigger = GateAwareNaturalTrigger(
        natural,
        gate_open_fn=lambda: state["open"],
        clock=lambda: 0.0,
    )
    trigger.note_growth_event(history_length=1)
    history = [3.0, 2.0, 1.0, 0.99, 0.98]
    assert trigger.should_grow(history=history) is False
    assert trigger.gate_ready is False
    assert "terminally open" in natural.latest["reason"]
    state["open"] = True
    # One exact 1.0 observation is not enough: admission requires the
    # terminal value to survive the confirmation window.
    assert trigger.should_grow(history=history) is False
    assert trigger.gate_ready is False
    assert trigger.should_grow(history=history) is False
    assert trigger.gate_ready is False
    assert trigger.should_grow(history=history) is False
    assert trigger.gate_ready is True
    # Confirmation itself starts a fresh saturation segment. Supply the
    # first post-open reference/current pair before expecting a fire.
    history.extend([0.0, -0.9, -1.0])
    assert trigger.should_grow(history=history) is True
    assert trigger.gate_ready is True
    assert natural.latest["gate_ready"] is True
    assert natural.latest["gate_open_streak"] >= 3
    assert trigger.last_trigger == "natural"
    state["open"] = False
    assert trigger.should_grow(history=history) is False
    assert trigger.gate_ready is False
    assert natural.latest["reason"] == "newest Lego gate is not terminally open"


def test_gate_closed_keeps_health_telemetry_current() -> None:
    """A closed gate blocks admission but does not hide worsening loss."""
    natural = RelativeSlowdownDetector(
        smoothing=1,
        grad_cv_fn=lambda: 0.1,
        grad_live_fn=lambda: 2,
    )
    trigger = GateAwareNaturalTrigger(
        natural,
        gate_open_fn=lambda: False,
        clock=lambda: 0.0,
    )
    trigger.note_growth_event(history_length=1)
    history = [3.0, 2.0, 1.0, 1.2]
    assert trigger.should_grow(history=history) is False
    assert trigger.should_grow(history=history) is False
    assert natural.latest["nonpositive_streak"] == 2
    assert trigger.gate_ready is False


# ---------------------------------------------------------------------------
# Gate diagnostics (Faz 6): the trigger publishes a per-round snapshot of WHY
# the newest gate is still closed. Observation only -- the admission decision
# must be bit-identical with and without it.
# ---------------------------------------------------------------------------
def _gate_script(states: list[bool]):
    """A gate_open_fn replaying ``states`` then holding the last value."""
    calls = {"i": 0}

    def _open() -> bool:
        idx = calls["i"]
        calls["i"] = idx + 1
        return states[idx] if idx < len(states) else states[-1]

    return _open


def _run_gate_rounds(trigger, histories: list[list[float]]) -> list[bool]:
    trigger.note_growth_event(history_length=1)
    return [trigger.should_grow(history=h) for h in histories]


# A saturating val curve: one big drop, then drops that halve. Feeding it
# one point per round is what lets a CONFIRMED gate actually fire, so the
# parity check below compares a decision list containing both verdicts.
_SATURATING_VAL_CURVE = [
    3.0, 2.0, 1.5, 1.25, 1.125, 1.0625, 1.03125, 1.015625, 1.007812,
    1.003906, 1.001953, 1.000976, 1.000488, 1.000244,
]


def test_gate_diagnostics_do_not_change_the_admission_decision() -> None:
    """Diagnostics-blind parity: the snapshot never moves the verdict.

    The SAME scripted gate/history drives two triggers -- one with
    ``gate_diagnostics_fn``, one without. Decisions, gate_ready and the
    streak must match round for round. The injected payload claims the
    gate is open from round 1, so a leak would confirm admission three
    rounds early and fire three rounds early.

    Mutation to make this test FAIL: let the diagnostics result feed the
    decision, e.g. ``gate_open = bool(gate_diagnostics["open"])`` after
    the diagnostics block in ``GateAwareNaturalTrigger.should_grow``.
    """
    states = [False, False, False] + [True] * 9
    histories = [_SATURATING_VAL_CURVE[: 4 + r] for r in range(10)]

    plain_natural = RelativeSlowdownDetector(
        smoothing=1, grad_cv_fn=lambda: 0.1, grad_live_fn=lambda: 2,
    )
    plain = GateAwareNaturalTrigger(
        plain_natural,
        gate_open_fn=_gate_script(states),
        clock=lambda: 0.0,
    )
    observed_natural = RelativeSlowdownDetector(
        smoothing=1, grad_cv_fn=lambda: 0.1, grad_live_fn=lambda: 2,
    )
    observed = GateAwareNaturalTrigger(
        observed_natural,
        gate_open_fn=_gate_script(states),
        clock=lambda: 0.0,
        # A payload that would flip the verdict if it were ever consulted.
        gate_diagnostics_fn=lambda: {"open": True, "reason": "evaluated"},
    )
    plain_decisions = _run_gate_rounds(plain, histories)
    observed_decisions = _run_gate_rounds(observed, histories)
    # Guard against a vacuous pass: the scenario must reach BOTH verdicts.
    assert True in plain_decisions and False in plain_decisions
    assert plain_decisions == observed_decisions, (
        f"diagnostics changed the decision: plain={plain_decisions} "
        f"observed={observed_decisions}"
    )
    assert plain.gate_ready == observed.gate_ready
    assert plain.gate_open_streak == observed.gate_open_streak
    assert plain.last_trigger == observed.last_trigger
    # Every published field except the new one is untouched as well.
    plain_latest = plain_natural.latest
    observed_latest = observed_natural.latest
    assert plain_latest.get("gate_diagnostics") is None
    assert {k: v for k, v in observed_latest.items() if k != "gate_diagnostics"} == {
        k: v for k, v in plain_latest.items() if k != "gate_diagnostics"
    }



def test_gate_diagnostics_are_published_while_blocked_and_when_ready() -> None:
    """The snapshot reaches ``latest`` on BOTH gate verdict paths.

    Mutation to make this test FAIL: drop the
    ``gate_diagnostics=gate_diagnostics`` argument from either
    ``record_gate_blocked`` or ``record_gate_ready``.
    """
    snapshot = {"open": False, "reason": "evaluated", "step": 0}
    natural = RelativeSlowdownDetector(
        smoothing=1, grad_cv_fn=lambda: 0.1, grad_live_fn=lambda: 2,
    )
    trigger = GateAwareNaturalTrigger(
        natural,
        gate_open_fn=_gate_script([False, True, True, True]),
        clock=lambda: 0.0,
        gate_diagnostics_fn=lambda: dict(snapshot),
    )
    trigger.note_growth_event(history_length=1)
    history = [3.0, 2.0, 1.0, 0.99, 0.98]
    # Round 1: gate closed -> record_gate_blocked path.
    assert trigger.should_grow(history=history) is False
    assert trigger.gate_ready is False
    assert natural.latest["gate_diagnostics"] == snapshot
    # Rounds 2-4: gate open long enough to confirm -> record_gate_ready path.
    snapshot["step"] = 42
    snapshot["open"] = True
    for _ in range(3):
        trigger.should_grow(history=history)
    assert trigger.gate_ready is True
    assert natural.latest["gate_ready"] is True
    assert natural.latest["gate_diagnostics"] == {
        "open": True, "reason": "evaluated", "step": 42,
    }


def test_failing_gate_diagnostics_are_captured_not_raised() -> None:
    """A broken diagnostics source is reported, never fatal to the decision.

    Mutation to make this test FAIL: remove the ``try/except`` around
    ``self._gate_diagnostics_fn()`` (the exception escapes ``should_grow``).
    """
    def _boom() -> dict:
        raise RuntimeError("probe exploded")

    natural = RelativeSlowdownDetector(
        smoothing=1, grad_cv_fn=lambda: 0.1, grad_live_fn=lambda: 2,
    )
    trigger = GateAwareNaturalTrigger(
        natural,
        gate_open_fn=lambda: False,
        clock=lambda: 0.0,
        gate_diagnostics_fn=_boom,
    )
    trigger.note_growth_event(history_length=1)
    history = [3.0, 2.0, 1.0, 0.99, 0.98]
    assert trigger.should_grow(history=history) is False
    # The gate verdict itself is the real one, not an error state.
    assert trigger.gate_ready is False
    assert trigger.gate_open_streak == 0
    assert natural.latest["reason"] == "newest Lego gate is not terminally open"
    assert natural.latest["gate_diagnostics"] == {
        "error": "RuntimeError('probe exploded')"
    }


def test_gate_diagnostics_cannot_overwrite_the_verdict_keys() -> None:
    """A diagnostics payload reusing verdict key names stays quarantined.

    ``record_gate_blocked``/``record_gate_ready`` store the payload under
    ONE nested key. A flattened ``**gate_diagnostics`` merge would let the
    snapshot below rewrite the published verdict; this test is the proof
    that it cannot.

    Mutation to make this test FAIL: replace
    ``latest["gate_diagnostics"] = gate_diagnostics`` with
    ``latest.update(gate_diagnostics or {})`` in ``record_gate_blocked``.
    """
    hijack = {"gate_ready": "hijacked", "reason": "hijacked"}
    natural = RelativeSlowdownDetector(
        smoothing=1, grad_cv_fn=lambda: 0.1, grad_live_fn=lambda: 2,
    )
    trigger = GateAwareNaturalTrigger(
        natural,
        gate_open_fn=lambda: False,
        clock=lambda: 0.0,
        gate_diagnostics_fn=lambda: dict(hijack),
    )
    trigger.note_growth_event(history_length=1)
    assert trigger.should_grow(history=[3.0, 2.0, 1.0, 0.99, 0.98]) is False
    latest = natural.latest
    assert latest["gate_ready"] is False
    assert latest["reason"] == "newest Lego gate is not terminally open"
    assert latest["gate_diagnostics"]["gate_ready"] == "hijacked"
    assert latest["gate_diagnostics"]["reason"] == "hijacked"


def test_round_log_row_carries_the_gate_diagnostics_object(
    tmp_path: Path,
) -> None:
    """The per-round JSONL row is where the snapshot is actually read.

    Mutation to make this test FAIL: delete the ``"gate_diagnostics"``
    pull from ``RoundLogger.should_grow``'s row dict (the key vanishes),
    or pull ``latest.get("gate_ready")`` into it (the value diverges).
    """
    natural = RelativeSlowdownDetector(
        smoothing=1, grad_cv_fn=lambda: 0.1, grad_live_fn=lambda: 2,
    )
    trigger = GateAwareNaturalTrigger(
        natural,
        gate_open_fn=lambda: False,
        clock=lambda: 0.0,
        gate_diagnostics_fn=lambda: {
            "open": False,
            "reason": "evaluated",
            "raw_value": 1e-4,
            "step": 0,
            "m_norm": 0.0,
            "v_norm": None,
        },
    )
    wrapper = RoundLogger(trigger, run_dir=tmp_path)
    wrapper.note_growth_event(history_length=1)
    wrapper.should_grow(history=[3.0, 2.0, 1.0, 0.99, 0.98])
    rows = _read_round_log(tmp_path)
    assert len(rows) == 1
    assert rows[0]["gate_diagnostics"] == {
        "open": False,
        "reason": "evaluated",
        "raw_value": 1e-4,
        "step": 0.0,
        "m_norm": 0.0,
        "v_norm": None,
    }


def test_round_log_row_gate_diagnostics_defaults_to_null(
    tmp_path: Path,
) -> None:
    """Without a diagnostics source the column is null, like every other
    optional field.

    Mutation to make this test FAIL: default the pull to ``{}`` instead of
    ``None`` in ``RoundLogger.should_grow``'s row dict.
    """
    natural = RelativeSlowdownDetector(
        smoothing=1, grad_cv_fn=lambda: 0.1, grad_live_fn=lambda: 2,
    )
    trigger = GateAwareNaturalTrigger(
        natural,
        gate_open_fn=lambda: False,
        clock=lambda: 0.0,
    )
    wrapper = RoundLogger(trigger, run_dir=tmp_path)
    wrapper.note_growth_event(history_length=1)
    wrapper.should_grow(history=[3.0, 2.0, 1.0, 0.99, 0.98])
    rows = _read_round_log(tmp_path)
    assert len(rows) == 1
    assert "gate_diagnostics" in rows[0]
    assert rows[0]["gate_diagnostics"] is None



# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_natural_trigger(
    *,
    history: list[float] | None = None,
    clock: "() -> float" | None = None,
    interval_seconds: float = 1e9,
    smoothing: int = DEFAULT_SMOOTHING,
) -> NaturalOrBackstopTrigger:
    """Build a NaturalOrBackstopTrigger with an injected clock and
    no gradients (the grad clauses will refuse-by-unmeasurable).
    """
    inner = RelativeSlowdownDetector(
        ratio_threshold=DEFAULT_RATIO_THRESHOLD,
        smoothing=smoothing,
        grad_cv_fn=None,
        grad_live_fn=None,
    )
    clk = clock if clock is not None else (lambda: 0.0)
    return NaturalOrBackstopTrigger(
        inner,
        interval_seconds=interval_seconds,
        clock=clk,
    )


def _make_stub_detector(fired_sequence: list[bool]) -> SaturationDetector:
    """A minimal SaturationDetector that returns a scripted sequence
    of decisions. The wrapper only forwards; this stub lets us
    test decision-transparency without a real detector.
    """
    state = {"i": 0}

    class _Stub(SaturationDetector):
        def should_grow(self, *, history):
            idx = state["i"]
            state["i"] = idx + 1
            return fired_sequence[idx] if idx < len(fired_sequence) else False

        def note_growth_event(self, history_length: int) -> None:
            return None

    return _Stub()


def _read_round_log(run_dir: Path) -> list[dict]:
    path = run_dir / "round_log.jsonl"
    if not path.exists():
        return []
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


# ===========================================================================
# T1: wrapper is decision-transparent
# ===========================================================================
def test_t1_wrapper_returns_bit_identical_decisions(tmp_path: Path) -> None:
    """T1 -- the wrapper forwards ``should_grow`` unchanged.

    Drives a scripted history through the same stub detector with
    and without the wrapper, asserting bit-identical decisions.

    Mutation to make this test FAIL: change the wrapper to
    return ``not self._wrapped.should_grow(...)`` (return its own
    boolean). The lists then diverge from the first round.
    """
    detector = _make_stub_detector([False, False, True, False, True])
    history = [3.0, 2.8, 2.7, 2.5, 2.4, 2.0, 1.5, 1.0]
    without = [detector.should_grow(history=history) for _ in range(8)]
    # Build a fresh stub so the scripted sequence replays.
    detector2 = _make_stub_detector([False, False, True, False, True])
    wrapper = RoundLogger(detector2, run_dir=tmp_path)
    with_wrapper = [wrapper.should_grow(history=history) for _ in range(8)]
    assert without == with_wrapper, (
        f"T1: wrapper must be decision-transparent; without={without} "
        f"with={with_wrapper}"
    )


# ===========================================================================
# T2: round_index_in_segment resets on note_growth_event;
#     segment_index increments.
# ===========================================================================
def test_t2_round_index_in_segment_resets_on_note_growth_event(
    tmp_path: Path,
) -> None:
    """T2 -- the round counter resets on a growth event and
    segment_index increments.

    Drives 5 decisions, then a growth event, then 3 more.
    Asserts the second block's first ``round_index_in_segment``
    is 0 and ``segment_index`` is 1.

    Mutation to make this test FAIL: delete the
    ``self._round_index_in_segment = 0`` line in
    ``note_growth_event`` (the counter never resets).
    """
    trigger = _make_natural_trigger()
    wrapper = RoundLogger(trigger, run_dir=tmp_path)
    history = [3.0, 2.9, 2.8, 2.7, 2.6, 2.5, 2.4, 2.3, 2.2, 2.1]
    for _ in range(5):
        wrapper.should_grow(history=history)
    wrapper.note_growth_event(history_length=len(history))
    for _ in range(3):
        wrapper.should_grow(history=history)
    rows = _read_round_log(tmp_path)
    assert len(rows) == 8
    # First 5 rows: segment 0, indices 0..4.
    for i in range(5):
        assert rows[i]["round_index_in_segment"] == i
        assert rows[i]["segment_index"] == 0
    # Next 3 rows: segment 1, indices 0..2.
    for i in range(3):
        assert rows[5 + i]["round_index_in_segment"] == i
        assert rows[5 + i]["segment_index"] == 1
    # round_index_global is monotonic across segments.
    assert [r["round_index_global"] for r in rows] == list(range(8))


# ===========================================================================
# T3: reason is stored verbatim.
# ===========================================================================
def test_t3_reason_is_stored_verbatim(tmp_path: Path) -> None:
    """T3 -- the ``reason`` column is the detector's verbatim text.

    Drives the REAL ``RelativeSlowdownDetector`` into its
    ``insufficient_drops`` branch and asserts the wrapper's
    ``reason`` column is identical to ``inner.latest()['reason']``.

    Mutation to make this test FAIL: apply any ``.split()``,
    ``.lower()`` or truncation to ``reason_text`` before
    writing the row.
    """
    inner = RelativeSlowdownDetector(
        grad_cv_fn=None,
        grad_live_fn=None,
    )
    wrapper = RoundLogger(inner, run_dir=tmp_path)
    history = [3.0, 2.9]
    wrapper.should_grow(history=history)
    rows = _read_round_log(tmp_path)
    assert len(rows) == 1
    expected = inner.latest["reason"]
    assert rows[0]["reason"] == expected, (
        f"T3: reason must be verbatim; expected={expected!r} "
        f"got={rows[0]['reason']!r}"
    )
    assert rows[0]["reason_code"] == "insufficient_drops"


# ===========================================================================
# T3b: prefix table maps all FIVE codes correctly (SPEC R1-8).
# ===========================================================================
def test_t3b_prefix_table_drives_real_detector_into_all_five_branches(
    tmp_path: Path,
) -> None:
    """T3b -- drives the REAL ``RelativeSlowdownDetector`` into each
    of its four refusal branches (``:236, 254, 268, 276``) and its
    fire branch (``:288``) and asserts ``reason_code`` is the
    expected stable enum.

    Each branch is reached by a different history shape:
      - insufficient_drops: history has fewer than 2*smoothing
        drops in the current segment (the warmup case).
      - reference_not_positive: history is flat or rising
        (deltas <= 0).
      - still_improving: ratio > threshold.
      - grad_imbalance: ratio <= threshold but gradient
        balance fails.
      - fired: all conditions met.

    The first three refusal branches are reachable without a
    gradient clause (``grad_cv_fn=None``). The grad_imbalance
    branch requires a mocked ``grad_cv_fn`` that returns a
    value above DEFAULT_GRAD_CV_MAX.

    Mutation to make this test FAIL: reword any reason string
    in ``relative_slowdown_detector``, or drop the
    ``insufficient_drops`` branch from the prefix table.
    """
    # ---- branch 1: insufficient_drops (the warmup case) ----
    inner = RelativeSlowdownDetector(
        grad_cv_fn=lambda: 0.1,
        grad_live_fn=lambda: 2,
    )
    wrapper = RoundLogger(inner, run_dir=tmp_path)
    wrapper.should_grow(history=[3.0])
    rows = _read_round_log(tmp_path)
    assert rows[-1]["reason_code"] == "insufficient_drops", (
        f"T3b: insufficient_drops branch failed; got "
        f"{rows[-1]['reason_code']!r}"
    )
    # ---- branch 2: reference_not_positive (flat/rising history) ----
    # Need 2*smoothing=4 drops and a non-positive opening.
    inner = RelativeSlowdownDetector(grad_cv_fn=lambda: 0.1,
                                     grad_live_fn=lambda: 2)
    wrapper = RoundLogger(inner, run_dir=tmp_path)
    # 5 values give 4 drops. The opening 2 drops are [0.0, 0.0]
    # from values [3.0, 3.0, 3.0, 3.0]. So reference = 0.0 which
    # triggers the ``reference_not_positive`` branch.
    wrapper.should_grow(history=[3.0, 3.0, 3.0, 3.0, 3.0])
    rows = _read_round_log(tmp_path)
    assert rows[-1]["reason_code"] == "reference_not_positive", (
        f"T3b: reference_not_positive branch failed; got "
        f"{rows[-1]['reason_code']!r} reason={rows[-1]['reason']!r}"
    )
    # ---- branch 3: still_improving (ratio > threshold) ----
    inner = RelativeSlowdownDetector(
        ratio_threshold=DEFAULT_RATIO_THRESHOLD,
        smoothing=2,
        grad_cv_fn=lambda: 0.1,
        grad_live_fn=lambda: 2,
    )
    wrapper = RoundLogger(inner, run_dir=tmp_path)
    # Opening drops: 1.0, 1.0 -> reference 1.0
    # Recent drops: 0.6, 0.6 -> current 0.6
    # ratio = 0.6 > 0.30
    wrapper.should_grow(history=[3.0, 2.0, 1.0, 0.4, -0.2])
    rows = _read_round_log(tmp_path)
    assert rows[-1]["reason_code"] == "still_improving", (
        f"T3b: still_improving branch failed; got "
        f"{rows[-1]['reason_code']!r} reason={rows[-1]['reason']!r}"
    )
    # ---- branch 4: grad_imbalance (ratio <= threshold but cv too high) ----
    inner = RelativeSlowdownDetector(
        ratio_threshold=DEFAULT_RATIO_THRESHOLD,
        smoothing=2,
        grad_cv_fn=lambda: 1.0,  # well above DEFAULT_GRAD_CV_MAX (0.5)
        grad_live_fn=lambda: 2,
    )
    wrapper = RoundLogger(inner, run_dir=tmp_path)
    # Opening drops: 1.0, 1.0 -> reference 1.0
    # Recent drops: 0.1, 0.1 -> current 0.1
    # ratio = 0.1 <= 0.30, but grad_cv = 1.0 >= 0.5
    wrapper.should_grow(history=[3.0, 2.0, 1.0, 0.9, 0.8])
    rows = _read_round_log(tmp_path)
    assert rows[-1]["reason_code"] == "grad_imbalance", (
        f"T3b: grad_imbalance branch failed; got "
        f"{rows[-1]['reason_code']!r} reason={rows[-1]['reason']!r}"
    )
    # ---- branch 5: fired ----
    inner = RelativeSlowdownDetector(
        ratio_threshold=DEFAULT_RATIO_THRESHOLD,
        smoothing=2,
        grad_cv_fn=lambda: 0.1,
        grad_live_fn=lambda: 2,
    )
    wrapper = RoundLogger(inner, run_dir=tmp_path)
    # Opening drops: 1.0, 1.0 -> reference 1.0
    # Recent drops: 0.1, 0.1 -> current 0.1
    # ratio = 0.1 <= 0.30, grad_cv = 0.1 < 0.5 -> fires
    wrapper.should_grow(history=[3.0, 2.0, 1.0, 0.9, 0.8])
    rows = _read_round_log(tmp_path)
    assert rows[-1]["reason_code"] == "fired", (
        f"T3b: fired branch failed; got {rows[-1]['reason_code']!r} "
        f"reason={rows[-1]['reason']!r}"
    )


# ===========================================================================
# T3c: last_trigger is captured per round and distinguishes the
#      natural-vs-backstop split (SPEC R1-3).
# ===========================================================================
def test_t3c_last_trigger_captured_per_round(tmp_path: Path) -> None:
    """T3c -- ``last_trigger`` distinguishes natural / backstop / None.

    Drives a ``NaturalOrBackstopTrigger`` with an injected clock
    so the backstop fires after a known interval. Asserts the
    wrapper's ``last_trigger`` column records the right value at
    every round.

    Mutation to make this test FAIL: read ``last_trigger`` once
    at the end of the run instead of per round -- the
    per-round column would be ``None`` for the natural rounds
    AFTER the first backstop fires.
    """
    # The wrapper's own clock is ``time.perf_counter`` (default) so
    # the iterator is only consumed by the OUTER trigger's
    # ``should_grow`` -> ``elapsed()`` -> ``_clock()``. The constructor
    # consumes the first value (segment_started_at); the natural round
    # short-circuits before reading the clock, then rounds 1/2 consume
    # the remaining values.
    fake_times = iter([0.0, 1.0, 3.0])
    clock = lambda: next(fake_times)  # noqa: E731
    inner = RelativeSlowdownDetector(
        grad_cv_fn=lambda: 0.1,
        grad_live_fn=lambda: 2,
    )
    trigger = NaturalOrBackstopTrigger(
        inner,
        interval_seconds=2.0,
        clock=clock,
    )
    wrapper = RoundLogger(trigger, run_dir=tmp_path)
    history_natural = [3.0, 2.0, 1.0, 0.9, 0.8]
    history_short = [3.0, 2.5, 2.0]
    # Round 0: the real inner detector fires naturally.
    wrapper.should_grow(history=history_natural)
    # Round 1: inner refuses; elapsed = 1.0, backstop does not fire.
    wrapper.should_grow(history=history_short)
    # Round 2: inner refuses; elapsed = 3.0 > 2.0, backstop fires.
    wrapper.should_grow(history=history_short)
    rows = _read_round_log(tmp_path)
    assert rows[0]["last_trigger"] == "natural"
    assert rows[0]["should_grow"] is True
    assert rows[1]["last_trigger"] is None
    assert rows[2]["last_trigger"] == "backstop"


# ===========================================================================
# T3d: wrapper reads telemetry via ``.natural.latest()`` (SPEC R1-2).
# ===========================================================================
def test_t3d_wrapper_works_on_natural_or_backstop_trigger(tmp_path: Path) -> None:
    """T3d -- the wrapper works when passed a
    ``NaturalOrBackstopTrigger`` (which has no ``latest``).

    The OUTER trigger exposes ``.natural`` and ``.last_trigger``
    but not ``.latest``. The wrapper must read telemetry via
    ``wrapped.natural.latest()``.

    Mutation to make this test FAIL: replace
    ``self._wrapped.natural`` with ``self._wrapped`` in the
    wrapper (call ``latest()`` on the OUTER trigger). The OUTER
    has no ``latest`` (only ``.natural`` has it), so the row
    would carry ``None`` for ``reason`` / ``ratio`` / etc.
    """
    inner = RelativeSlowdownDetector(grad_cv_fn=lambda: 0.1,
                                     grad_live_fn=lambda: 2)
    trigger = NaturalOrBackstopTrigger(
        inner,
        interval_seconds=1e9,
        clock=lambda: 0.0,
    )
    wrapper = RoundLogger(trigger, run_dir=tmp_path)
    # The OUTER object must NOT have a ``latest`` attribute.
    assert not hasattr(trigger, "latest"), (
        "T3d precondition: the OUTER trigger must not expose "
        "``.latest``; the wrapper must read it via ``.natural``."
    )
    # The OUTER object MUST have ``.natural`` and ``.last_trigger``.
    assert hasattr(trigger, "natural")
    assert hasattr(trigger, "last_trigger")
    wrapper.should_grow(history=[3.0, 2.5, 2.0])
    rows = _read_round_log(tmp_path)
    assert len(rows) == 1
    # The row's ``reason`` must be the INNER detector's reason,
    # not ``None`` (which would be the case if the wrapper
    # called ``.latest()`` on the OUTER).
    expected = inner.latest["reason"]
    assert rows[0]["reason"] == expected, (
        f"T3d: wrapper must read telemetry via ``.natural.latest()``; "
        f"expected reason={expected!r} got={rows[0]['reason']!r}"
    )


# ===========================================================================
# T4: one row per should_grow call (no batching, no drops).
# ===========================================================================
def test_t4_one_row_per_should_grow_call(tmp_path: Path) -> None:
    """T4 -- the count of rows equals the count of ``should_grow``
    calls.

    Drives 12 calls and asserts exactly 12 rows.
    """
    inner = RelativeSlowdownDetector(grad_cv_fn=lambda: 0.1,
                                     grad_live_fn=lambda: 2)
    wrapper = RoundLogger(inner, run_dir=tmp_path)
    history = [3.0, 2.5, 2.0, 1.5, 1.0, 0.5, 0.0, -0.5]
    rounds = 12
    for _ in range(rounds):
        wrapper.should_grow(history=history)
    rows = _read_round_log(tmp_path)
    assert len(rows) == rounds, (
        f"T4: one row per call expected; got {len(rows)} rows for "
        f"{rounds} calls"
    )


def test_round_logger_resume_hydrates_counters(tmp_path: Path) -> None:
    """Resuming a run must not duplicate round indices or reset timing."""
    first = RoundLogger(
        RelativeSlowdownDetector(grad_cv_fn=lambda: 0.1, grad_live_fn=lambda: 2),
        run_dir=tmp_path,
    )
    first.should_grow(history=[3.0, 2.5])
    first.close()

    resumed = RoundLogger(
        RelativeSlowdownDetector(grad_cv_fn=lambda: 0.1, grad_live_fn=lambda: 2),
        run_dir=tmp_path,
    )
    resumed.should_grow(history=[3.0, 2.5, 2.0])
    rows = _read_round_log(tmp_path)
    assert [row["round_index_global"] for row in rows] == [0, 1]
    assert rows[1]["round_index_in_segment"] == 1
    assert rows[1]["wall_clock_s"] >= rows[0]["wall_clock_s"]


def test_round_logger_resume_repairs_partial_tail(tmp_path: Path) -> None:
    """A crash-truncated final JSONL row must not poison strict resume."""
    path = tmp_path / "round_log.jsonl"
    path.write_text(
        json.dumps({
            "round_index_global": 0,
            "round_index_in_segment": 0,
            "segment_index": 0,
            "wall_clock_s": 1.0,
        }) + "\n" + '{"round_index_global": 1',
        encoding="utf-8",
    )
    resumed = RoundLogger(
        RelativeSlowdownDetector(grad_cv_fn=lambda: 0.1, grad_live_fn=lambda: 2),
        run_dir=tmp_path,
        strict_io=True,
    )
    resumed.should_grow(history=[3.0, 2.5])
    rows = _read_round_log(tmp_path)
    assert [row["round_index_global"] for row in rows] == [0, 1]
    assert resumed.write_failure_count == 0


# ===========================================================================
# T5: logging failure does not propagate.
# ===========================================================================
def test_t5_logging_failure_does_not_propagate(tmp_path: Path) -> None:
    """T5 -- a logging failure is caught and counted; the run
    completes and the wrapper reports the failure count.

    We force the failure by making the log file UNWRITABLE
    after the wrapper is constructed. The wrapper's
    ``should_grow`` must still return the wrapped detector's
    decision and the failure count must increment.

    Mutation to make this test FAIL: let the exception
    escape from ``_write_row`` -- ``should_grow`` itself
    raises and the count never appears.
    """
    inner = RelativeSlowdownDetector(grad_cv_fn=lambda: 0.1,
                                     grad_live_fn=lambda: 2)
    wrapper = RoundLogger(inner, run_dir=tmp_path)
    # Drive one round cleanly (creates the log file).
    wrapper.should_grow(history=[3.0, 2.5])
    assert wrapper.write_failure_count == 0
    # Force the log file to be UNWRITABLE. We patch the
    # ``open`` builtin inside ``_write_row`` so the file
    # write raises.
    wrapper._path = tmp_path / "nonexistent_dir" / "round_log.jsonl"
    # The wrapper must NOT raise on the next call.
    decision = wrapper.should_grow(history=[3.0, 2.4, 2.0])
    assert isinstance(decision, bool)
    assert wrapper.write_failure_count >= 1, (
        f"T5: a logging failure must be counted; got "
        f"write_failure_count={wrapper.write_failure_count}"
    )


# ===========================================================================
# T6: NaN / +/-Inf rows are written with nulls and the row is not lost
#     (SPEC R1-9).
# ===========================================================================
def test_t6_non_finite_floats_become_null_and_row_survives(
    tmp_path: Path,
) -> None:
    """T6 -- a row whose ``ratio`` is NaN / +/-Inf is written with
    that field as ``None`` and the row is NOT lost.

    The wrapper's pre-coercion converts ``NaN``/``+/-Inf`` to
    ``None``. Without it, ``allow_nan=False`` would raise and
    the row would be dropped.

    We use a stub detector whose ``latest`` carries non-finite
    values but whose ``should_grow`` does NOT overwrite them
    (the real ``RelativeSlowdownDetector`` would overwrite on
    every call -- that would defeat the point of the test).

    Mutation to make this test FAIL: remove the pre-coercion,
    leaving ``allow_nan=False`` to raise. The row would be
    silently dropped under the swallow-and-continue rule.
    """
    nan_latest = {
        "fired": False,
        "reason": "still improving: ratio nan > 0.30",
        "reference_drop": float("nan"),
        "current_drop": float("inf"),
        "ratio": float("nan"),
        "grad_cv": float("-inf"),
        "grad_live_blocks": None,
    }

    class _NanStub(SaturationDetector):
        def should_grow(self, *, history):
            return False

        @property
        def latest(self):
            return dict(nan_latest)

    wrapper = RoundLogger(_NanStub(), run_dir=tmp_path)
    history = [3.0, 2.5, 2.0]
    wrapper.should_grow(history=history)
    rows = _read_round_log(tmp_path)
    assert len(rows) == 1, (
        f"T6: the row must survive; got {len(rows)} rows"
    )
    # The row's numeric fields are all None.
    row = rows[0]
    assert "_serialisation_error" not in row, (
        "T6: non-finite detector telemetry must be pre-coerced, not "
        "written through the serialisation-error fallback"
    )
    assert row["ratio"] is None
    assert row["reference_drop"] is None
    assert row["current_drop"] is None
    assert row["grad_cv"] is None
    # The reason text is preserved verbatim.
    assert row["reason"] == "still improving: ratio nan > 0.30"


# ===========================================================================
# T7: G5 spec differs from production spec in exactly two fields.
# ===========================================================================
def test_t7_g5_spec_differs_from_production_in_exactly_two_fields() -> None:
    """T7 -- the G5 spec is the production spec with EXACTLY two
    fields changed: ``growth_events`` and ``total_ceiling_seconds``.

    Mutation to make this test FAIL: change a third field in
    ``build_g5_spec`` -- the diff count goes to 3.
    """
    g5 = g5_measurement.build_g5_spec(RUN_A_SPEC)
    diff = []
    for field in dataclasses.fields(RUN_A_SPEC):
        gv = getattr(g5, field.name)
        pv = getattr(RUN_A_SPEC, field.name)
        if gv != pv:
            diff.append((field.name, pv, gv))
    assert len(diff) == 2, (
        f"T7: G5 spec must change EXACTLY two fields; got "
        f"{len(diff)} differences: {diff}"
    )
    diff_names = {d[0] for d in diff}
    assert diff_names == {"growth_events", "total_ceiling_seconds"}, (
        f"T7: the two changed fields must be 'growth_events' and "
        f"'total_ceiling_seconds'; got {diff_names}"
    )
    # And the values are the prescribed values.
    assert g5.growth_events == 2
    assert g5.total_ceiling_seconds == 4 * 3600.0


# ===========================================================================
# T8: tokens-per-round follows the spec (SPEC R1-5).
# ===========================================================================
def test_t8_tokens_per_round_follows_spec(tmp_path: Path) -> None:
    """T8 -- ``tokens_per_round`` is
    ``spec.train_steps_per_round * resolve_base_tokens_per_step(spec)``.

    Drives the summary with a spec whose ``base_micro_batch``
    differs and asserts the number changes accordingly.

    Mutation to make this test FAIL: hardcode 128 or 1.64M in
    the summary, or bypass ``resolve_base_tokens_per_step``.
    """
    spec_a = dataclasses.replace(
        TINY_SPEC,
        base_micro_batch=2,
        base_seq_len=4,
    )
    spec_b = dataclasses.replace(
        TINY_SPEC,
        base_micro_batch=4,
        base_seq_len=4,
    )
    a = int(
        spec_a.train_steps_per_round * resolve_base_tokens_per_step(spec_a)
    )
    b = int(
        spec_b.train_steps_per_round * resolve_base_tokens_per_step(spec_b)
    )
    assert a != b, (
        "T8: tokens_per_round must depend on base_micro_batch; "
        "both specs produced the same value"
    )
    # The summary's ``tokens_per_round`` field uses the same formula.
    empty_run = tmp_path / "empty"
    empty_run.mkdir(parents=True, exist_ok=True)
    summary = g5_measurement.compute_g5_summary(empty_run, spec=spec_a)
    assert summary["tokens_per_round"] == a, (
        f"T8: summary must use the helper; got {summary['tokens_per_round']} "
        f"expected {a}"
    )


# ===========================================================================
# T8b: the first round of each segment is excluded from the per-segment
#      rate and surfaced as ``boundary_round_seconds`` (SPEC R1-10).
# ===========================================================================
def test_t8b_first_round_excluded_as_boundary(tmp_path: Path) -> None:
    """T8b -- the boundary round is reported separately.

    Writes a synthetic round log with two segments, each
    starting with a slow boundary round followed by fast
    rounds. Asserts the per-segment rate excludes the boundary
    and reports its seconds.

    Mutation to make this test FAIL: include the boundary
    round in the per-segment rate (no exclusion).
    """
    # Write a hand-crafted round log with two segments.
    rows = []
    # Segment 0: boundary round 100s, then four 10s rounds.
    rows.append({
        "round_index_global": 0,
        "round_index_in_segment": 0,
        "segment_index": 0,
        "val_loss": 3.0,
        "drop": 0.1,
        "should_grow": True,
        "reason": "ratio 0.10 <= 0.30",
        "reason_code": "fired",
        "last_trigger": "natural",
        "reference_drop": 1.0,
        "current_drop": 0.1,
        "ratio": 0.1,
        "grad_cv": 0.1,
        "grad_live_blocks": 2,
        "wall_clock_s": 0.0,
        "round_seconds": 100.0,
        "peak_vram_reserved_bytes": 1_000,
    })
    for i in range(1, 5):
        rows.append({
            "round_index_global": i,
            "round_index_in_segment": i,
            "segment_index": 0,
            "val_loss": 3.0 - 0.1 * i,
            "drop": 0.1,
            "should_grow": False,
            "reason": "still improving: ratio 0.5 > 0.30",
            "reason_code": "still_improving",
            "last_trigger": None,
            "reference_drop": 1.0,
            "current_drop": 0.5,
            "ratio": 0.5,
            "grad_cv": 0.1,
            "grad_live_blocks": 2,
            "wall_clock_s": float(100 + 10 * i),
            "round_seconds": 10.0,
            "peak_vram_reserved_bytes": 1_000,
        })
    # Segment 1: same pattern.
    rows.append({
        "round_index_global": 5,
        "round_index_in_segment": 0,
        "segment_index": 1,
        "val_loss": 2.5,
        "drop": 0.1,
        "should_grow": True,
        "reason": "ratio 0.10 <= 0.30",
        "reason_code": "fired",
        "last_trigger": "natural",
        "reference_drop": 1.0,
        "current_drop": 0.1,
        "ratio": 0.1,
        "grad_cv": 0.1,
        "grad_live_blocks": 2,
        "wall_clock_s": 200.0,
        "round_seconds": 50.0,
        "peak_vram_reserved_bytes": 1_000,
    })
    for i in range(1, 5):
        rows.append({
            "round_index_global": 5 + i,
            "round_index_in_segment": i,
            "segment_index": 1,
            "val_loss": 2.5 - 0.1 * i,
            "drop": 0.1,
            "should_grow": False,
            "reason": "still improving: ratio 0.5 > 0.30",
            "reason_code": "still_improving",
            "last_trigger": None,
            "reference_drop": 1.0,
            "current_drop": 0.5,
            "ratio": 0.5,
            "grad_cv": 0.1,
            "grad_live_blocks": 2,
            "wall_clock_s": float(200 + 50 + 10 * i),
            "round_seconds": 10.0,
            "peak_vram_reserved_bytes": 1_000,
        })
    log_path = tmp_path / "round_log.jsonl"
    with log_path.open("w") as fh:
        for row in rows:
            fh.write(
                json.dumps(_json_safe(row), allow_nan=False) + "\n"
            )
    spec = dataclasses.replace(
        TINY_SPEC,
        base_micro_batch=3,
        base_seq_len=4,
    )
    summary = g5_measurement.compute_g5_summary(tmp_path, spec=spec)
    per_seg = summary["round_drops"]["per_segment"]
    expected_tokens = (
        spec.train_steps_per_round * resolve_base_tokens_per_step(spec)
    )
    # Segment 0: rate excludes the 100s boundary and reports it.
    seg0 = per_seg["0"]
    assert seg0["round_count"] == 4, (
        f"T8b: boundary round must be excluded; got "
        f"round_count={seg0['round_count']}"
    )
    assert seg0["boundary_round_seconds"] == 100.0, (
        f"T8b: boundary round_seconds must be reported; got "
        f"{seg0['boundary_round_seconds']}"
    )
    assert seg0["tokens_per_second"] == pytest.approx(expected_tokens / 10.0)
    # Segment 1: same.
    seg1 = per_seg["1"]
    assert seg1["round_count"] == 4
    assert seg1["boundary_round_seconds"] == 50.0
    assert seg1["tokens_per_second"] == pytest.approx(expected_tokens / 10.0)
    assert summary["tokens_per_second"]["overall"] == pytest.approx(
        expected_tokens / 10.0
    )


# ===========================================================================
# T9: offline ratio recomputation for smoothing in {1, 2, 3}.
# ===========================================================================
def test_t9_offline_ratio_recomputation_reproduces_detector_at_smoothing_2(
    tmp_path: Path,
) -> None:
    """T9 -- the offline ``smoothing=2`` ratio reproduces the
    detector's own ratio on the same series.

    Drives a synthetic val_loss series through the REAL
    ``RelativeSlowdownDetector`` with ``smoothing=2`` and
    asserts the wrapper's offline trajectory point matches
    the detector's own ``latest()['ratio']``.

    Mutation to make this test FAIL: change the offline formula
    (e.g. compute on the wrong window).
    """
    history = [3.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.02]
    inner = RelativeSlowdownDetector(
        smoothing=2,
        grad_cv_fn=lambda: 0.1,
        grad_live_fn=lambda: 2,
    )
    wrapper = RoundLogger(inner, run_dir=tmp_path)
    for h in [history[:i] for i in range(1, len(history) + 1)]:
        wrapper.should_grow(history=h)
    rows = _read_round_log(tmp_path)
    # The last row carries the detector's CURRENT ratio.
    expected_ratio = inner.latest["ratio"]
    assert expected_ratio is not None
    last_row = rows[-1]
    # The recomputed trajectory in the summary must include the
    # matching point as its last entry.
    summary = g5_measurement.compute_g5_summary(tmp_path, spec=dataclasses.replace(
        TINY_SPEC,
        growth_events=2,
        total_ceiling_seconds=14400.0,
    ))
    # The trajectory is per-segment; we only had one segment.
    seg0 = summary["round_drops"]["per_segment"]["0"]
    trajectory = seg0["ratio_trajectory_recomputed"]
    assert trajectory[-1] is not None
    assert abs(trajectory[-1] - expected_ratio) < 1e-9, (
        f"T9: offline ratio at smoothing=2 must match detector's "
        f"own ratio; offline={trajectory[-1]} detector={expected_ratio}"
    )
    # Also assert the boundary round is excluded (no boundary
    # in this single-segment test, so no exclusion).
    assert last_row["ratio"] == expected_ratio
    assert set(seg0["ratio_trajectories"]) == {"1", "2", "3"}
    assert seg0["ratio_trajectories"]["2"] == trajectory


def test_summary_reports_base_throughput_from_existing_telemetry(
    tmp_path: Path,
) -> None:
    """The base rate is read from the driver's completed telemetry row."""
    spec = dataclasses.replace(
        TINY_SPEC,
        growth_events=2,
        total_ceiling_seconds=14400.0,
    )
    (tmp_path / "telemetry.jsonl").write_text(
        json.dumps({
            "event": "done",
            "consumed_tokens": 1000,
            "elapsed_sec": 2.0,
        }) + "\n",
        encoding="utf-8",
    )
    summary = g5_measurement.compute_g5_summary(tmp_path, spec=spec)
    assert summary["tokens_per_second"]["base"] == 500.0
    assert summary["tokens_per_second"]["overall"] == "unmeasured"


def test_natural_trigger_cross_check_reports_both_sides_on_disagreement(
    tmp_path: Path,
) -> None:
    """A row/event trigger mismatch is surfaced as inconsistent."""
    round_row = {
        "round_index_global": 0,
        "round_index_in_segment": 0,
        "segment_index": 0,
        "val_loss": 1.0,
        "drop": 1.0,
        "should_grow": True,
        "reason": "ratio 0.1 <= 0.30 and gradient cv 0.1 < 0.5",
        "reason_code": "fired",
        "last_trigger": "natural",
        "reference_drop": 1.0,
        "current_drop": 0.1,
        "ratio": 0.1,
        "grad_cv": 0.1,
        "grad_live_blocks": 2,
        "wall_clock_s": 0.0,
        "round_seconds": 1.0,
        "peak_vram_reserved_bytes": None,
    }
    (tmp_path / "round_log.jsonl").write_text(
        json.dumps(round_row) + "\n", encoding="utf-8",
    )
    (tmp_path / "event_log.jsonl").write_text(
        json.dumps({"trigger": "backstop"}) + "\n", encoding="utf-8",
    )
    summary = g5_measurement.compute_g5_summary(
        tmp_path, spec=g5_measurement.build_g5_spec(RUN_A_SPEC),
    )
    natural = summary["natural_trigger"]
    assert natural["cross_check"] == "inconsistent"
    assert natural["n_natural"] == 1
    assert natural["n_backstop"] == 0
    assert natural["event_n_natural"] == 0
    assert natural["event_n_backstop"] == 1


def test_natural_trigger_histogram_uses_stable_reason_code(tmp_path: Path) -> None:
    """Formatted detector reasons aggregate through ``reason_code``."""
    inner = RelativeSlowdownDetector(
        smoothing=2,
        grad_cv_fn=lambda: 0.1,
        grad_live_fn=lambda: 2,
    )
    wrapper = RoundLogger(inner, run_dir=tmp_path)
    # Both calls take the real ``still_improving`` branch, but their
    # formatted ratios differ. The rows therefore prove that the
    # summary groups by the stable code rather than by ``reason``.
    wrapper.should_grow(history=[3.0, 2.0, 1.0, 0.4, -0.2])
    wrapper.should_grow(history=[3.0, 2.0, 1.0, 0.5, 0.0])
    rows = _read_round_log(tmp_path)
    assert rows[0]["reason"] != rows[1]["reason"]
    assert {row["reason_code"] for row in rows} == {"still_improving"}
    stats = g5_measurement._natural_trigger_stats(
        rows, records=[], event_log_present=False,
    )
    assert stats["code_histogram"]["still_improving"] == 2
    assert all(
        reason not in stats["code_histogram"]
        for reason in (rows[0]["reason"], rows[1]["reason"])
    )


def test_tournament_summary_surfaces_budget_truncation(tmp_path: Path) -> None:
    """Tournament truncation is reported via the explicit deadline
    signal recorded by the tournament recipe.

    The previous version of this fixture only set the
    ``degraded`` flag and asserted ``budget_truncated is True``;
    that was wrong because ``degraded`` is also set by
    candidate-generation errors and post-ladder finalisation.
    The explicit deadline signal is the source of truth.
    """
    results = tmp_path / "results"
    results.mkdir()
    (results / "tournament_event_0000.jsonl").write_text(
        json.dumps({
            "row_kind": "summary",
            "wall_clock_seconds": 12.5,
            "budget_seconds": 10.0,  # deadline fired (12.5 >= 10.0)
            "budget_expired": True,
            "degraded": True,
            "rungs_planned": [50, 10, 3],
            "rungs_actually_run": [50, 10],
            "peak_vram_bytes": 123,
        }) + "\n",
        encoding="utf-8",
    )
    summary = g5_measurement.compute_g5_summary(
        tmp_path, spec=g5_measurement.build_g5_spec(RUN_A_SPEC),
    )
    event = summary["tournament"]["events"][0]
    assert event["wall_clock_seconds"] == 12.5
    assert event["budget_truncated"] is True
    assert event["rungs_actually_run"] == [50, 10]


def test_tournament_budget_truncation_distinguishes_deadline_from_generator_error(
    tmp_path: Path,
) -> None:
    """``degraded=True`` from a candidate-generation error is NOT
    reported as budget truncation.

    The previous heuristic used ``degraded`` as the truncation
    signal, which falsely flagged any degraded run as a budget
    truncation. The new deadline signal correctly classifies a
    short, generator-failed run as NOT truncated.
    """
    results = tmp_path / "results"
    results.mkdir()
    (results / "tournament_event_0000.jsonl").write_text(
        json.dumps({
            "row_kind": "summary",
            "wall_clock_seconds": 0.5,  # generator error -> fast exit
            "budget_seconds": 1800.0,  # deadline NOT fired
            "budget_expired": False,
            "degraded": True,  # but the run was still degraded
            "rungs_planned": [50, 10, 3],
            "rungs_actually_run": [0, 0, 0],
            "peak_vram_bytes": 0,
        }) + "\n",
        encoding="utf-8",
    )
    summary = g5_measurement.compute_g5_summary(
        tmp_path, spec=g5_measurement.build_g5_spec(RUN_A_SPEC),
    )
    event = summary["tournament"]["events"][0]
    assert event["degraded"] is True
    assert event["budget_truncated"] is False, (
        "generator-error degradation must NOT be reported as budget "
        f"truncation; got {event['budget_truncated']!r}"
    )


def test_tournament_budget_truncation_unmeasured_when_deadline_missing(
    tmp_path: Path,
) -> None:
    """Missing the explicit deadline signal makes truncation
    ``"unmeasured"``, not a guess from elapsed time or incomplete rungs.
    """
    results = tmp_path / "results"
    results.mkdir()
    (results / "tournament_event_0000.jsonl").write_text(
        json.dumps({
            "row_kind": "summary",
            "wall_clock_seconds": 12.5,
            "budget_seconds": 10.0,
            # No ``budget_expired`` -> deadline result unavailable.
            "degraded": True,
            "rungs_planned": [50, 10, 3],
            "rungs_actually_run": [50, 10],
        }) + "\n",
        encoding="utf-8",
    )
    summary = g5_measurement.compute_g5_summary(
        tmp_path, spec=g5_measurement.build_g5_spec(RUN_A_SPEC),
    )
    event = summary["tournament"]["events"][0]
    assert event["budget_truncated"] == "unmeasured"
    assert "_why_budget_truncated" in event


def test_tournament_recorder_persists_explicit_deadline_signal(
    tmp_path: Path,
) -> None:
    """The recorder writes the recipe's exact deadline result."""
    recorder = TournamentRecorder(tmp_path / "results", event_index=0)
    recorder.finalize(
        rungs_planned=[10],
        rungs_actually_run=[10],
        candidates_probed=1,
        survivor_indices=[0],
        winner_index=0,
        fallback=None,
        budget_seconds=10.0,
        degraded=True,
        budget_expired=False,
    )
    rows = [
        json.loads(line)
        for line in recorder.path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert rows[-1]["budget_expired"] is False


def test_cli_accepts_only_the_run_directory_flag() -> None:
    """G5's public CLI has the single required ``--run-dir`` flag."""
    args = g5_measurement._parse_args(["--run-dir", "/tmp/g5"])
    assert vars(args) == {"run_dir": Path("/tmp/g5")}


def test_cli_module_dispatches_to_argument_parser() -> None:
    """The real module command dispatches instead of only importing.

    An invalid flag is deliberate: argparse exits before any GPU run,
    while a module without its ``__main__`` dispatch would import and
    return success. This exercises the documented ``python -m`` entry
    point without starting a measurement.

    Mutation to make this test FAIL: delete the module's
    ``__main__`` dispatch.
    """
    result = subprocess.run(
        [sys.executable, "-m", "g5_measurement", "--not-a-g5-flag"],
        cwd=_THIS,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2, (
        "the module command must dispatch to argparse; "
        f"returncode={result.returncode}, stderr={result.stderr!r}"
    )
    assert "usage:" in result.stderr


def test_round_logger_resets_cuda_peak_window_per_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each logged round reads a fresh CUDA high-water window.

    The fake CUDA API makes the reset ordering observable without a GPU:
    construction seeds the first growth window, then each logged row
    reads one peak and resets before the next round.

    Mutation to make this test FAIL: remove the constructor reset or
    remove the per-row ``reset_peak_memory_stats`` call.
    """
    peaks = iter([101, 202])
    resets: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "max_memory_reserved",
        lambda: next(peaks),
    )
    monkeypatch.setattr(
        torch.cuda,
        "reset_peak_memory_stats",
        lambda: resets.append("reset"),
    )
    inner = RelativeSlowdownDetector(
        grad_cv_fn=lambda: 0.1,
        grad_live_fn=lambda: 2,
    )
    wrapper = RoundLogger(inner, run_dir=tmp_path)
    wrapper.should_grow(history=[3.0, 2.5])
    wrapper.should_grow(history=[3.0, 2.5, 2.0])
    rows = _read_round_log(tmp_path)
    assert [row["peak_vram_reserved_bytes"] for row in rows] == [101, 202]
    assert len(resets) == 3, (
        "one reset must seed the first round and one reset must close "
        "each logged round"
    )


def test_run_g5_rejects_existing_run_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``run_g5`` refuses a reused run directory because the
    production driver resumes from ``event_log.jsonl`` and the
    controller counters advance without touching the wrapper.

    Mutation to make this test FAIL: remove the
    ``_detect_reusable_run_state`` check in ``run_g5`` and let the
    driver resume; the wrapper's segment_index would start at 1
    and the round count would diverge from the driver's view.
    """
    run_dir = tmp_path / "resume"
    run_dir.mkdir()
    # Drop one of the resumable files and assert the harness
    # refuses. ``event_log.jsonl`` is the most direct case: the
    # driver reads it to compute ``n_done`` at line :2217.
    (run_dir / "event_log.jsonl").write_text(
        json.dumps({"outcome": "committed", "winner_spec": {}}) + "\n",
        encoding="utf-8",
    )
    constructed = False

    class _UnexpectedDriver:
        def __init__(self, **_kwargs):
            nonlocal constructed
            constructed = True

        def _build_growth_session(self, *args, **kwargs):
            return None

        def run(self):
            return {}

    monkeypatch.setattr(g5_measurement, "KosuADriver", _UnexpectedDriver)
    with pytest.raises(RuntimeError, match="run directory already contains"):
        g5_measurement.run_g5(run_dir, spec=g5_measurement.build_g5_spec(RUN_A_SPEC))
    assert constructed is False, "the driver must not be built for a reused run"


def test_run_g5_rejects_existing_round_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pre-existing ``round_log.jsonl`` is also a rejected run
    state -- the wrapper would append to a stale file and the
    per-round indices would not match the controller's view.
    """
    run_dir = tmp_path / "resume"
    run_dir.mkdir()
    (run_dir / "round_log.jsonl").write_text(
        json.dumps({"round_index_global": 0}) + "\n",
        encoding="utf-8",
    )
    constructed = False

    class _UnexpectedDriver:
        def __init__(self, **_kwargs):
            nonlocal constructed
            constructed = True

        def _build_growth_session(self, *args, **kwargs):
            return None

        def run(self):
            return {}

    monkeypatch.setattr(g5_measurement, "KosuADriver", _UnexpectedDriver)
    with pytest.raises(RuntimeError, match="run directory already contains"):
        g5_measurement.run_g5(run_dir, spec=g5_measurement.build_g5_spec(RUN_A_SPEC))
    assert constructed is False, "the driver must not be built for a reused run"


def test_run_g5_accepts_clean_directory(tmp_path: Path) -> None:
    """An EMPTY run directory is the only state ``run_g5`` accepts.

    We do NOT actually run the driver here (that needs CUDA +
    corpus). We only assert the rejection path does NOT fire on
    a clean directory: the harness goes on to call the driver,
    which fails for an unrelated reason (no CUDA) and we observe
    the failure mode is NOT ``RuntimeError("run directory already")``.
    """
    run_dir = tmp_path / "fresh"
    run_dir.mkdir()
    # ``_detect_reusable_run_state`` returns [] for a clean dir.
    assert g5_measurement._detect_reusable_run_state(
        run_dir, RUN_A_SPEC,
    ) == []


def test_unmeasured_per_segment_carries_why_siblings(tmp_path: Path) -> None:
    """When the base phase ran but no round rows exist, the
    ``per_segment`` and ``boundary_round_seconds`` fields are
    ``"unmeasured"`` AND each carries a sibling ``_why_...``
    field. This was finding 6 in the review.

    Mutation to make this test FAIL: drop the
    ``_why_per_segment`` / ``_why_boundary_round_seconds``
    assignments in the empty-rows branch of
    ``compute_g5_summary``.
    """
    empty = tmp_path / "empty_with_base"
    empty.mkdir()
    # A completed base phase with a finite throughput row.
    (empty / "telemetry.jsonl").write_text(
        json.dumps({
            "event": "done",
            "consumed_tokens": 1000,
            "elapsed_sec": 2.0,
        }) + "\n",
        encoding="utf-8",
    )
    summary = g5_measurement.compute_g5_summary(
        empty, spec=g5_measurement.build_g5_spec(RUN_A_SPEC),
    )
    tps = summary["tokens_per_second"]
    assert tps["base"] == 500.0
    assert tps["overall"] == "unmeasured"
    assert tps["per_segment"] == "unmeasured"
    assert tps["boundary_round_seconds"] == "unmeasured"
    assert "_why_per_segment" in tps, (
        "MEDIUM 6: every nested 'unmeasured' must carry a sibling "
        "_why field; missing _why_per_segment"
    )
    assert "_why_boundary_round_seconds" in tps, (
        "MEDIUM 6: missing _why_boundary_round_seconds"
    )


def test_tournament_partial_event_file_emits_unmeasured_entry(
    tmp_path: Path,
) -> None:
    """A tournament event file that contains no ``summary`` row is
    still listed -- as an entry with every field ``"unmeasured"``
    and a ``_why`` sibling -- not silently dropped. Finding 5 in
    the review.

    Mutation to make this test FAIL: revert to the
    ``if not summary: continue`` branch in ``_tournament_stats``.
    """
    results = tmp_path / "results"
    results.mkdir()
    # A valid file.
    (results / "tournament_event_0000.jsonl").write_text(
        json.dumps({"row_kind": "summary", "wall_clock_seconds": 5.0,
                    "budget_seconds": 1800.0, "degraded": False,
                    "rungs_planned": [10], "rungs_actually_run": [10],
                    "peak_vram_bytes": 100}) + "\n",
        encoding="utf-8",
    )
    # A partial file (no summary row, only candidate rows).
    (results / "tournament_event_0001.jsonl").write_text(
        json.dumps({"row_kind": "candidate", "candidate_idx": 0,
                    "degraded": False}) + "\n",
        encoding="utf-8",
    )
    summary = g5_measurement.compute_g5_summary(
        tmp_path, spec=g5_measurement.build_g5_spec(RUN_A_SPEC),
    )
    events = summary["tournament"]["events"]
    assert len(events) == 2, (
        f"every discovered event file must produce an entry; got {len(events)} "
        f"events for 2 files"
    )
    partial = events[1]
    assert partial["file"] == "tournament_event_0001.jsonl"
    assert partial["budget_truncated"] == "unmeasured"
    assert "_why_budget_truncated" in partial
    assert partial["wall_clock_seconds"] == "unmeasured"


# ===========================================================================
# T10: unanswerable question yields "unmeasured" + "_why", never a
#      fabricated number or a verdict string.
# ===========================================================================
def test_t10_unmeasured_carries_why_and_no_verdict(tmp_path: Path) -> None:
    """T10 -- when the run produced no data, fields are
    ``"unmeasured"`` with a sibling ``"_why"`` field giving the
    mechanical cause. The summary never carries a verdict string.

    Mutation to make this test FAIL: emit ``0`` or ``"PASS"``
    instead of ``"unmeasured"``.
    """
    empty_run = tmp_path / "empty"
    empty_run.mkdir(parents=True, exist_ok=True)
    spec = g5_measurement.build_g5_spec(RUN_A_SPEC)
    summary = g5_measurement.compute_g5_summary(empty_run, spec=spec)
    # No round log -> the per-segment fields are "unmeasured".
    assert summary["tokens_per_second"] == "unmeasured", (
        f"T10: empty run must yield 'unmeasured'; got "
        f"{summary['tokens_per_second']!r}"
    )
    assert summary["round_drops"] == "unmeasured"
    assert summary["natural_trigger"] == "unmeasured"
    assert summary["vram"] == "unmeasured"
    assert isinstance(summary["tournament"], dict), (
        "T10: an unmeasured tournament must retain its explanation object"
    )
    assert summary["tournament"]["events"] == "unmeasured"
    required_whys = {
        "_why_tokens_per_second",
        "_why_round_drops",
        "_why_natural_trigger",
        "_why_vram",
        "_why_measurement_overhead",
    }
    assert required_whys <= summary.keys()
    assert summary["tournament"]["_why_events"]
    assert summary["tournament"]["_why"]

    # A recorder file can exist while one or more event fields are
    # absent. Every such field must carry its own mechanical reason;
    # a generic event-level explanation is not enough to diagnose the
    # missing measurement.
    partial_run = tmp_path / "partial"
    results = partial_run / "results"
    results.mkdir(parents=True)
    (results / "tournament_event_0000.jsonl").write_text(
        json.dumps({"row_kind": "summary"}) + "\n",
        encoding="utf-8",
    )
    partial = g5_measurement.compute_g5_summary(partial_run, spec=spec)
    partial_event = partial["tournament"]["events"][0]
    for field, value in partial_event.items():
        if value == "unmeasured":
            assert f"_why_{field}" in partial_event, (
                f"T10: unmeasured tournament field {field!r} lacks "
                f"its sibling _why_{field}"
            )
    verdict_strings = ("PASS", "FAIL", "ADOPT", "NOT_ADOPTED")
    def _walk(obj: object) -> bool:
        if isinstance(obj, str):
            for v in verdict_strings:
                if obj == v:
                    return True
            return False
        if isinstance(obj, dict):
            return any(_walk(v) for v in obj.values())
        if isinstance(obj, list):
            return any(_walk(v) for v in obj)
        return False
    assert not _walk(summary), (
        f"T10: summary must not contain a verdict string; got {summary}"
    )


# ===========================================================================
# T11: TINY_SPEC end-to-end produces ``round_log.jsonl`` and
#      ``g5_summary.json`` that are valid JSON with matching counts.
# ===========================================================================
@pytest.mark.gpu
def test_t11_tiny_end_to_end_produces_valid_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T11 -- CUDA tiny end-to-end: the public harness runs, the
    round log is produced, the summary is produced, and the
    round count matches the rounds actually run.

    Uses the driver's base-phase seams so the tiny growth path can
    run on CUDA without launching the production base job; the
    growth controller, logger, and summary still use the public
    ``run_g5`` entry point.

    Mutation to make this test FAIL: drop the wrapper
    installation in ``_install_round_logger`` -- the round
    log is empty.
    """
    spec = TINY_SPEC
    run_dir = tmp_path / "g5_tiny"
    run_dir.mkdir(parents=True, exist_ok=True)
    # Build the tiny base spec so the driver can run.
    base_spec = build_run_a_base_spec(spec)
    if base_spec.expected_param_count is None:
        from evolutionai.orchestration.wiring import build_base_network

        net = build_base_network(base_spec)
        built = int(sum(p.numel() for p in net.parameters()))
        base_spec = dataclasses.replace(
            base_spec, expected_param_count=built,
        )
    if not torch.cuda.is_available():
        pytest.skip("T11 requires a CUDA runner")
    driver = KosuADriver(
        run_dir=run_dir,
        spec=spec,
        device="cuda",
        base_runner=lambda: None,
        restore_base=lambda _session: None,
    )
    driver.base_spec = base_spec
    completed_round_indices: list[int] = []
    original_on_round_end = driver._on_round_end

    def count_round(round_index: int) -> None:
        original_on_round_end(round_index)
        completed_round_indices.append(int(round_index))

    driver._on_round_end = count_round
    monkeypatch.setattr(g5_measurement, "KosuADriver", lambda **_kwargs: driver)
    summary = g5_measurement.run_g5(run_dir, spec=spec, device="cuda")
    final_wrapper = getattr(driver, "_g5_round_logger", None)
    assert final_wrapper is not None, (
        "T11: wrapper must be installed by the harness"
    )
    assert driver._trigger is final_wrapper
    assert driver._session.growth_controller._detector is final_wrapper
    # The round log exists and is valid JSONL.
    log_path = run_dir / "round_log.jsonl"
    assert log_path.exists(), (
        "T11: round_log.jsonl must exist after the run"
    )
    rows = _read_round_log(run_dir)
    assert len(rows) == len(completed_round_indices), (
        f"T11: logged {len(rows)} rows but driver completed "
        f"{len(completed_round_indices)} rounds"
    )
    assert [row["round_index_global"] for row in rows] == list(
        range(len(completed_round_indices))
    ), "T11: logged global round order must match the driver's round callbacks"
    # The summary is produced by the public harness and is valid JSON.
    out_path = run_dir / "g5_summary.json"
    assert out_path.exists()
    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    assert summary == parsed, (
        "T11: the public harness return value and persisted summary must "
        "describe the same run"
    )
    assert parsed["_provenance"]["n_round_rows"] == len(rows)
    # The summary's tokens_per_round matches the helper.
    expected_tpr = (
        spec.train_steps_per_round * resolve_base_tokens_per_step(spec)
    )
    assert parsed["tokens_per_round"] == int(expected_tpr), (
        f"T11: tokens_per_round must follow the helper; got "
        f"{parsed['tokens_per_round']} expected {expected_tpr}"
    )


# ===========================================================================
# T12: only the scoped engine seams are modified in this change.
# ===========================================================================
def test_t12_engine_unchanged() -> None:
    """T12 -- the change set touches only the approved engine seams.

    Computed via ``git diff --name-only <merge-base>..HEAD``:
    engine paths outside the typed error, controller, state-machine, and
    wiring seams fail the test; production scripts remain untouched.

    Mutation to make this test FAIL: rename a file under
    ``evolutionai/`` -- the diff includes that path.
    """
    import subprocess

    repo = _REPO
    # ``git merge-base HEAD main`` is the objective ref inside
    # the worktree.
    result = subprocess.run(
        ["git", "merge-base", "HEAD", "main"],
        capture_output=True, text=True, cwd=str(repo), check=True,
    )
    merge_base = result.stdout.strip()
    diff_proc = subprocess.run(
        ["git", "diff", "--name-only", merge_base, "HEAD"],
        capture_output=True, text=True, cwd=str(repo), check=True,
    )
    allowed_engine = {
        "evolutionai/core/errors.py",
        "evolutionai/growth/growth_controller.py",
        "evolutionai/orchestration/state_machine.py",
        "evolutionai/orchestration/wiring.py",
        # SPEC_faz6_gate_diagnostic_telemetry.md §3.1: a deliberate, one
        # method addition (`_SFNorMuonImpl.param_diagnostics`) reusing the
        # existing state_metrics() cadence/host-sync contract -- not an
        # accidental widening of the engine surface.
        "evolutionai/training/optimizer/sf_normuon.py",
        # SPEC_gateless_residual_growth_block.md §3.1: a deliberate,
        # generic extension to `trainable_param_ids` so a wrapper
        # subclass's OWN `trainable_island` property (not just
        # `new.trainable_island`) can opt its own parameters into the
        # trainable set -- reusable by any future wrapper with this
        # shape, not experiment-specific branching.
        "evolutionai/growth/trainable_window.py",
    }
    changed = [
        line for line in diff_proc.stdout.splitlines()
        if (line.startswith("evolutionai/") and line not in allowed_engine)
        or line.startswith("scripts/")
    ]
    assert not changed, (
        f"T12: only the approved engine seams may change; got: {changed}"
    )


# ===========================================================================
# T13: non-finite value persists as JSON ``null`` through ``main()``.
# ===========================================================================
def test_t13_main_persists_non_finite_as_null_through_argv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T13 -- ``main()`` (driven through ``argv``) does not raise
    when the summary carries a non-finite value AND the persisted
    field is the JSON ``null`` token, not ``NaN``/``Infinity``.

    The defect lives in ``main()``'s redundant re-serialise, which
    would call ``json.dumps(raw_summary, allow_nan=False)`` and
    raise ``ValueError`` on the NaN. We exercise ``main()``'s
    real code path by:

      * monkeypatching ``KosuADriver`` so no CUDA work happens
        (``main()`` hardcodes ``device="cuda"``; the SPEC asks us
        NOT to change that, so the seam is the module attribute);
      * monkeypatching ``compute_g5_summary`` to return a summary
        with a NaN in the SPEC-named field
        ``round_drops.per_segment["0"].stdev``.

    The real ``run_g5`` is then called by ``main()``: it sanitises
    via ``_json_safe`` (NaN -> ``None``), writes the file, and
    returns the sanitised dict. ``main()`` reports the path.
    ``rc == 0`` and the persisted field is ``None`` (= JSON
    ``null``).

    Mutation to make this test FAIL: revert the DEFECT 1 fix in
    production ``run_g5`` -- replace the ``sanitized =
    _json_safe(summary) ... return sanitized`` block with a write
    of the raw ``summary`` and a ``return summary``. The real
    production code then attempts ``json.dumps(raw_summary,
    allow_nan=False)`` and raises ``ValueError`` on the NaN. The
    exception propagates out of ``main()``; the test fails on
    that raised ``ValueError`` (not via an assertion), but the
    test does demonstrate the broken invariant: production
    serialisation cannot handle a non-finite summary.
    """
    run_dir = tmp_path / "t13"
    run_dir.mkdir(parents=True, exist_ok=True)

    class _NoopDriver:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def _build_growth_session(self, *args: Any, **kwargs: Any):
            return None

        def run(self) -> dict:
            return {}

    def _compute_with_nan(
        target_run_dir: Path, *, spec: Any, **_: Any,
    ) -> dict:
        return {
            "round_drops": {
                "per_segment": {
                    "0": {
                        "stdev": float("nan"),
                        "mean": 0.1,
                        "count": 5,
                    },
                },
            },
            "tokens_per_round": 12,
        }

    monkeypatch.setattr(g5_measurement, "KosuADriver", _NoopDriver)
    monkeypatch.setattr(
        g5_measurement, "compute_g5_summary", _compute_with_nan,
    )
    rc = g5_measurement.main(["--run-dir", str(run_dir)])
    assert rc == 0, (
        f"T13: main() must return 0 even with a non-finite summary "
        f"value; got rc={rc}"
    )
    parsed = json.loads(
        (run_dir / "g5_summary.json").read_text(encoding="utf-8")
    )
    # The SPEC-named field persists as JSON ``null``.
    assert parsed["round_drops"]["per_segment"]["0"]["stdev"] is None, (
        "T13: a non-finite summary field must persist as JSON null; "
        f"got {parsed['round_drops']['per_segment']['0']['stdev']!r}"
    )
    # The file must not contain a ``NaN``/``Infinity`` token (a
    # tell-tale of the unsanitised write).
    raw_text = (run_dir / "g5_summary.json").read_text(encoding="utf-8")
    for token in ("NaN", "Infinity", "-Infinity"):
        assert token not in raw_text, (
            f"T13: persisted file must not contain {token!r}; the "
            "summary must have been pre-coerced through _json_safe"
        )


# ===========================================================================
# T14: ``g5_summary.json`` is written exactly once per run.
# ===========================================================================
def test_t14_main_writes_g5_summary_exactly_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T14 -- across one ``main()`` invocation the file
    ``g5_summary.json`` is written EXACTLY ONCE.

    A second write (same policy or not) is the defect; we count
    writes to that filename, not bytes, so a "rewrite" that
    produces identical bytes still trips the test.

    The stub stands in for ``run_g5`` at the module seam; the
    real ``run_g5`` is what does the write today, and the fix
    moved that ownership fully into ``run_g5`` so ``main()`` has
    no reason to touch the file again.

    Mutation to make this test FAIL: re-introduce the redundant
    second write in ``main()`` (any policy). The count becomes 2.
    """
    run_dir = tmp_path / "t14"
    run_dir.mkdir(parents=True, exist_ok=True)

    def _stub_run_g5(
        target_run_dir: Path, *, spec: Any, device: str = "cpu",
    ) -> dict:
        target_run_dir.mkdir(parents=True, exist_ok=True)
        summary = {"tokens_per_round": 12, "_provenance": {"ok": True}}
        sanitized = _json_safe(summary)
        out_path = target_run_dir / "g5_summary.json"
        out_path.write_text(
            json.dumps(sanitized, sort_keys=True, indent=2, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        return sanitized

    monkeypatch.setattr(g5_measurement, "run_g5", _stub_run_g5)

    write_calls: list[str] = []
    original_write_text = Path.write_text

    def _counting_write_text(self, *args, **kwargs):
        if self.name == "g5_summary.json":
            write_calls.append(str(self))
        return original_write_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", _counting_write_text)
    rc = g5_measurement.main(["--run-dir", str(run_dir)])
    assert rc == 0, f"T14: main() must return 0; got rc={rc}"
    assert len(write_calls) == 1, (
        f"T14: g5_summary.json must be written exactly once; got "
        f"{len(write_calls)} writes: {write_calls}"
    )


# ===========================================================================
# T15: ``run_g5``'s return value equals the persisted file, and a
#      tuple-valued field is a list in both.
# ===========================================================================
def test_t15_run_g5_return_matches_file_and_tuples_become_lists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T15 -- ``run_g5`` returns the SAME object that is persisted
    to ``g5_summary.json``, AND every tuple-valued field is a
    ``list`` in BOTH the return and the file (the file and the
    return both go through the same ``_json_safe`` pass).

    We inject a tuple-valued field by mocking
    ``compute_g5_summary`` to return a dict that contains a
    tuple-of-tuples. The shape mirrors ``_KosuASpec.tournament_
    rung_plan`` (``tuple[tuple[int, int], ...]``) -- the field
    that produced the T11 assertion diff in the real GPU run.

    Mutation to make this test FAIL: change ``run_g5`` to
    ``return summary`` (the raw, unsanitised dict). The file is
    the JSON-roundtripped sanitised form, so
    ``return_summary == parsed_file`` is false -- the
    tuple-vs-list mismatch on the named field breaks the
    equality, and ``isinstance(returned, list)`` is also false.
    """
    run_dir = tmp_path / "t15"
    run_dir.mkdir(parents=True, exist_ok=True)

    class _NoopDriver:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def _build_growth_session(self, *args: Any, **kwargs: Any):
            return None

        def run(self) -> dict:
            return {}

    monkeypatch.setattr(g5_measurement, "KosuADriver", _NoopDriver)

    def _stub_compute_g5_summary(
        target_run_dir: Path, *, spec: Any, **_: Any,
    ) -> dict:
        # The tuple-of-tuples mirrors the production spec's
        # ``tournament_rung_plan`` shape. ``intended`` and
        # ``engine_received`` are the two keys the SPEC cites.
        return {
            "intended": ((50, 50), (10, 125), (3, 400)),
            "engine_received": ((50, 50), (10, 125)),
            "tokens_per_round": 12,
            "round_drops": "unmeasured",
        }

    monkeypatch.setattr(
        g5_measurement, "compute_g5_summary", _stub_compute_g5_summary,
    )
    summary = g5_measurement.run_g5(
        run_dir, spec=g5_measurement.build_g5_spec(RUN_A_SPEC), device="cpu",
    )
    parsed = json.loads(
        (run_dir / "g5_summary.json").read_text(encoding="utf-8")
    )
    # Return value is the same object as the persisted file.
    assert summary == parsed, (
        f"T15: run_g5 return value must equal the persisted file; "
        f"return={summary!r} file={parsed!r}"
    )
    # Every tuple-valued field is a list in BOTH the return and the file.
    for key in ("intended", "engine_received"):
        assert isinstance(summary[key], list), (
            f"T15: returned {key!r} must be a list; got "
            f"{type(summary[key]).__name__}"
        )
        assert isinstance(parsed[key], list), (
            f"T15: persisted {key!r} must be a list; got "
            f"{type(parsed[key]).__name__}"
        )


# ===========================================================================
# T16: RoundLogger survives a bare RelativeSlowdownDetector (FIX 1).
# ===========================================================================
def test_t16_round_logger_handles_bare_detector_via_identity_wrap(
    tmp_path: Path,
) -> None:
    """RoundLogger tolerates a bare ``RelativeSlowdownDetector`` wrap.

    Arm-C's ``wrap_natural_detector=lambda natural: natural`` seam
    passes the bare detector straight through. The RoundLogger
    wrapper must NOT raise ``AttributeError`` on ``.natural``,
    ``.last_trigger``, or ``.elapsed`` -- a production failure was
    triggering ``_gating_trigger_snapshot`` to crash at the first
    growth event because the bare detector has none of those
    attributes.

    Mutation to make this test FAIL: revert the
    ``getattr(...)``-with-default fix in ``RoundLogger.natural`` /
    ``.last_trigger`` / ``.elapsed`` to the original direct
    attribute access. The first call to any of the three properties
    raises ``AttributeError`` and the test fails.
    """
    inner = RelativeSlowdownDetector(
        grad_cv_fn=lambda: 0.1,
        grad_live_fn=lambda: 2,
    )
    wrapper = RoundLogger(inner, run_dir=tmp_path, strict_io=True)

    # The three properties must all return without raising.
    assert wrapper.natural is inner
    assert wrapper.last_trigger is None
    assert isinstance(wrapper.elapsed(), float)
    # The wrapper's ``should_grow`` delegation must still work too.
    assert wrapper.should_grow(history=[3.0, 2.0]) is False
    # And the snapshotters the driver relies on at event time must
    # also work without crashing against a bare detector.
    snapshot = {
        "natural_latest": dict(wrapper.natural.latest),
        "last_trigger": wrapper.last_trigger,
        "elapsed": float(wrapper.elapsed()),
    }
    assert snapshot["natural_latest"]["fired"] is False
    assert snapshot["last_trigger"] is None
    assert snapshot["elapsed"] == 0.0


def test_shadow_metrics_fn_lands_in_row_and_never_touches_decision(tmp_path: Path) -> None:
    """`[SHADOW 2026-08-13]` The observation-only side channel: when set,
    its dict appears under the row's "shadow" key; when unset, the row is
    byte-identical to before (no "shadow" key at all); and a throwing
    shadow fn in compatibility mode records the error in-row without
    changing the decision or dropping the row.

    Mutation to make this test FAIL: merge shadow keys at top level,
    consult the fn before the decision, or drop the row on shadow failure.
    """
    inner = RelativeSlowdownDetector(grad_cv_fn=lambda: 0.1, grad_live_fn=lambda: 2)
    # 1) unset -> no "shadow" key (byte-identical legacy row shape).
    wrapper = RoundLogger(inner, run_dir=tmp_path)
    wrapper.should_grow(history=[3.0, 2.0, 1.0, 0.9, 0.8])
    rows = _read_round_log(tmp_path)
    assert "shadow" not in rows[-1]
    # 2) set -> dict lands under "shadow", decision fields unchanged.
    calls: list[int] = []

    def shadow_fn():
        calls.append(1)
        return {"grad_rms_per_block": [0.5], "residual_proj_norms": {"1": 4.2}}

    inner2 = RelativeSlowdownDetector(grad_cv_fn=lambda: 0.1, grad_live_fn=lambda: 2)
    wrapper2 = RoundLogger(
        inner2, run_dir=tmp_path / "b", shadow_metrics_fn=shadow_fn
    )
    decision = wrapper2.should_grow(history=[3.0, 2.0, 1.0, 0.9, 0.8])
    rows2 = _read_round_log(tmp_path / "b")
    assert rows2[-1]["shadow"] == {
        "grad_rms_per_block": [0.5],
        "residual_proj_norms": {"1": 4.2},
    }
    assert calls == [1]
    # The decision and its fields match the shadow-less wrapper's row.
    assert rows2[-1]["should_grow"] == decision == rows[-1]["should_grow"]
    assert rows2[-1]["reason_code"] == rows[-1]["reason_code"]
    # 3) throwing shadow fn (compatibility mode) -> error recorded in-row,
    # row still written, decision fields intact.
    def bad_fn():
        raise ValueError("boom")

    inner3 = RelativeSlowdownDetector(grad_cv_fn=lambda: 0.1, grad_live_fn=lambda: 2)
    wrapper3 = RoundLogger(
        inner3, run_dir=tmp_path / "c", shadow_metrics_fn=bad_fn
    )
    wrapper3.should_grow(history=[3.0, 2.0, 1.0, 0.9, 0.8])
    rows3 = _read_round_log(tmp_path / "c")
    assert "boom" in rows3[-1]["shadow"]["error"]
    assert rows3[-1]["reason_code"] == rows[-1]["reason_code"]
    # 4) strict mode -> shadow failure stops the run.
    inner4 = RelativeSlowdownDetector(grad_cv_fn=lambda: 0.1, grad_live_fn=lambda: 2)
    wrapper4 = RoundLogger(
        inner4, run_dir=tmp_path / "d", strict_io=True, shadow_metrics_fn=bad_fn
    )
    with pytest.raises(RuntimeError, match="shadow metrics"):
        wrapper4.should_grow(history=[3.0, 2.0, 1.0, 0.9, 0.8])
