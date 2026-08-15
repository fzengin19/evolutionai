"""SS1a acceptance: per-candidate isolation in ``random_legos.generate()``.

Tests that:
  * a candidate stream whose count_fn raises on every Nth attempt still
    returns ``len(accepted) >= target_candidates`` (assuming enough non-raising
    attempts exist within ``max_attempts``);
  * the new ``rejected_construction`` list carries the skipped ones with their
    type+message reason;
  * NO exception escapes ``generate()`` even when EVERY attempt raises
    (the structural fix for the silent-rotation bug -- one candidate's
    failure can NEVER abort the whole batch again).

Tier: requires ``torch`` via ``evolutionai.core.interfaces.lego``. The
test command in the SPEC runs in ``evoenv`` (which has torch); this
test file is intentionally NOT in the torch-free sandbox (mirrors the
existing ``accept_random_legos.py`` / ``accept_grown_base.py`` pattern
-- both require the project's real environment).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_CODE_DIR = str(Path(__file__).resolve().parent)
_PROJECT_ROOT = str(Path(__file__).resolve().parents[4])
_SURROGATE_CODE = (
    Path(__file__).resolve().parents[2]
    / "2026-07-06-probe-discrimination"
    / "code"
)
for _p in (_PROJECT_ROOT, str(_SURROGATE_CODE), _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import random_legos as RL  # noqa: E402


def _all_pass_count(spec, base_spec):
    """The DEFAULT count_fn behaviour: every candidate constructs + counts."""
    return 5_000_000


def _raise_every_nth(n: int):
    """Build a count_fn that raises on every Nth attempt, succeeds otherwise
    with a param count inside the budget. The raise is what the SPEC says
    was killing the batch before SS1a (missing optional dep ``fla`` for
    ``attention="gdn"`` candidates)."""
    state = {"calls": 0}

    def _count(spec, base_spec):
        state["calls"] += 1
        if state["calls"] % n == 0:
            raise ImportError(
                "flash-linear-attention not importable (mocked SS1a reproduction)"
            )
        return 5_000_000

    return _count


def _always_raise(spec, base_spec):
    raise ImportError("nothing builds (mocked SS1a reproduction)")


# ---------------------------------------------------------------------------
# SS1a acceptance (1): partial-failure case (every 3rd attempt raises).
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_generate_isolates_per_candidate_construction_failures():
    """Every 3rd attempt raises; the other attempts succeed. The batch
    MUST still fill to ``target_candidates`` (one bad candidate's failure
    is isolated, the batch continues) AND the rejected ones land in
    ``rejected_construction`` with their reason. NO exception escapes."""
    count_fn = _raise_every_nth(3)
    cfg = RL.GeneratorConfig(target_candidates=20, max_attempts=400, seed=0)
    result = RL.generate(cfg, count_fn=count_fn)
    assert len(result["accepted"]) >= 20, (
        f"with 1-in-3 failure rate, accepted must reach target_candidates; "
        f"got {len(result['accepted'])} accepted (target=20, "
        f"rejected_construction={len(result['rejected_construction'])})"
    )
    assert len(result["rejected_construction"]) > 0, (
        "rejected_construction log must record the skipped candidates"
    )
    for entry in result["rejected_construction"]:
        assert entry["reject_reason"] == "construction_fail", (
            f"rejected_construction entries must carry reject_reason=construction_fail; "
            f"got {entry['reject_reason']!r}"
        )
        assert entry["reason"].startswith("ImportError:") or "ImportError" in entry["reason"], (
            f"rejected_construction entry must record the type+message; "
            f"got reason={entry['reason']!r}"
        )
        # Per-candidate metadata must be present (architecture, depth, etc.) so
        # the skip log is auditable -- not just a bare exception name.
        assert "depth" in entry, "skip log must carry candidate metadata (depth)"
        assert "architecture_hash" in entry, (
            "skip log must carry candidate metadata (architecture_hash)"
        )


# ---------------------------------------------------------------------------
# SS1a acceptance (2): all-failure case (every attempt raises). NO escape.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_generate_does_not_escape_when_every_attempt_raises():
    """If EVERY attempt raises, ``generate()`` still returns a result dict
    (zero accepted, full skip log) and does NOT raise. This is the
    structural fix for the silent-rotation bug: the previous behaviour
    aborted the whole 50-candidate batch on the FIRST failure."""
    cfg = RL.GeneratorConfig(target_candidates=10, max_attempts=50, seed=0)
    result = RL.generate(cfg, count_fn=_always_raise)
    assert len(result["accepted"]) == 0
    assert len(result["rejected_construction"]) == cfg.max_attempts, (
        f"all {cfg.max_attempts} attempts must be logged as rejected_construction; "
        f"got {len(result['rejected_construction'])}"
    )
    for entry in result["rejected_construction"]:
        assert entry["reject_reason"] == "construction_fail"


# ---------------------------------------------------------------------------
# SS1a acceptance (3): backward compatibility -- the new key is always
# present even when no candidate fails to construct.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_generate_result_always_has_rejected_construction_key():
    """``rejected_construction`` is an always-present key in the return dict
    (parallel to ``accepted`` / ``rejects``); empty list when nothing
    raises. The downstream consumer (tournament_recipe.py) relies on the
    key being present, not on .get(..., default)."""
    cfg = RL.GeneratorConfig(target_candidates=10, max_attempts=200, seed=0)
    result = RL.generate(cfg, count_fn=_all_pass_count)
    assert "rejected_construction" in result, (
        "rejected_construction key must be present in every generate() return; "
        f"keys={list(result.keys())}"
    )
    assert result["rejected_construction"] == []
    # Existing keys unchanged.
    assert "accepted" in result
    assert "rejects" in result


# ---------------------------------------------------------------------------
# SS1a acceptance (4): max_attempts ceiling is REUSED unchanged -- the new
# behaviour must not add a new knob. A candidate that ALWAYS raises still
# terminates within ``max_attempts`` (no infinite loop).
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_generate_uses_existing_max_attempts_ceiling_not_new_knob():
    """With ``max_attempts=20`` and every attempt raising, the loop MUST
    terminate after exactly 20 attempts (not 1, not 21, not infinite).
    No new knob is introduced: this is the SAME ``max_attempts`` that
    pre-existed as the outer-loop ceiling, reused for the skip path."""
    cfg = RL.GeneratorConfig(target_candidates=10, max_attempts=20, seed=0)
    result = RL.generate(cfg, count_fn=_always_raise)
    assert len(result["rejected_construction"]) == 20, (
        f"loop must terminate after exactly max_attempts=20; "
        f"got {len(result['rejected_construction'])} rejections"
    )
    assert result["attempts"] == 20, (
        f"attempts counter must equal max_attempts when every attempt raises; "
        f"got {result['attempts']}"
    )
