"""Deterministic replay tests for StallGrowTrigger against REAL v9 data
(PLAN_STALL_GROW_TRIGGER.md rev2, section 5.2).

The fixture is a trimmed slice of the real kosu_a_full_feature_scale05_v9
campaign's round_log.jsonl -- growth segment 2 (global rounds 82..600),
the 490-round plateau watch that the retired composite trigger could
only fire on at round 571 with a barely-positive drop (+0.000012) and
that a true plateau would have locked forever.

The pinned fire round (306) is the regression: if the rule's timing
shifts without an intentional, reviewed constant change, this test goes
red. Regenerate the expectation ONLY with:

    python3 replay_stall_grow_trigger.py \
        --round-log <v9>/round_log.jsonl --output <v9>/results/stall_grow_replay.json

and a documented reason in the commit message.
"""
from __future__ import annotations

import json
from pathlib import Path

from replay_stall_grow_trigger import _mean_grad_rms, replay_round_log

_FIXTURE = Path(__file__).parent / "fixtures" / "v9_segment2_round_log.json"


def test_v9_segment2_fixture_fires_at_round_306():
    result = replay_round_log(_FIXTURE)
    assert result["fire_rounds_global"] == [306], (
        "the pinned v9 segment-2 fire round moved; this is only legal "
        f"with a deliberate, documented rule change. Got "
        f"{result['fire_rounds_global']}"
    )
    fire = result["fires"][0]
    # A healthy-gradient stall fire, not the dead-reference grace path.
    assert fire["grace_fired"] is False
    assert "loss stalled" in fire["reason"]
    assert fire["ratio"] < 0.10
    # Gradient was measurably alive at the fire round (real telemetry).
    assert fire["grad_cv"] < 0.5
    assert fire["grad_rms"] > 0


def test_replay_accepts_jsonl_and_reports_rounds():
    tmp = _FIXTURE.with_suffix(".jsonl.tmp")
    rows = json.loads(_FIXTURE.read_text())
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows[:40]))
    try:
        result = replay_round_log(tmp)
    finally:
        tmp.unlink(missing_ok=True)
    assert result["rounds_replayed"] == 40  # every fixture row has val_loss
    assert result["fire_rounds_global"] == []  # too short to fire


def test_mean_grad_rms_handles_missing_and_partial_shadow():
    assert _mean_grad_rms(None) is None
    assert _mean_grad_rms({}) is None
    value = _mean_grad_rms({"grad_rms_per_block": [None, 4e-4]})
    assert value == 4e-4
