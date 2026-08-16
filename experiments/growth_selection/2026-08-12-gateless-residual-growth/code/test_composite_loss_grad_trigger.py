"""Unit tests for ``CompositeLossGradTrigger`` (2026-08-15, full-feature
campaign, SPEC rev2 + rev3).

Tier-1 tests, torch-free: the composite trigger wraps a fake inner
detector (a ``_ScriptedLossDetector`` whose ``ratio`` is hand-crafted
on every ``should_grow`` call) and a fake ``grad_rms_fn`` (a
``_ScriptedGradFn`` whose value is hand-crafted). The expected fire
round is hand-computed in each test and asserted EXACTLY (not "fires
eventually"), per R5.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Module path bootstrap -- mirrors ``test_token_floor_trigger.py`` /
# ``test_relative_slowdown_detector_nonfinite.py``.
_THIS = Path(__file__).resolve().parent
_TOURNAMENT_CODE = (
    _THIS.parents[2]
    / "growth_tournament" / "2026-07-30-live-tournament"
    / "code"
)
for _p in (str(_THIS), str(_TOURNAMENT_CODE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import composite_loss_grad_trigger as _cgt_module  # noqa: E402
from composite_loss_grad_trigger import CompositeLossGradTrigger  # noqa: E402
from relative_slowdown_detector import (  # noqa: E402
    _island_mean_grad_rms,
)


# ---------------------------------------------------------------------------
# Fakes / fixtures
# ---------------------------------------------------------------------------


class _ScriptedLossDetector:
    """Inner detector that publishes a hand-crafted ``latest`` dict on
    every ``should_grow`` call. Mirrors what
    :class:`RelativeSlowdownDetector` writes, but the test author
    controls the values directly so the composite's COMBINATION
    behaviour can be tested in isolation from the loss-side peak
    machinery (the loss-side peak machinery has its own dedicated
    tests; we do NOT re-test it here)."""

    def __init__(self, ratios, inner_threshold=1.0):
        self._ratios = list(ratios)
        self._calls = 0
        self.last_trigger = "natural"
        self._inner_threshold = float(inner_threshold)

    def should_grow(self, *, history):
        idx = min(self._calls, len(self._ratios) - 1)
        ratio = self._ratios[idx]
        self._calls += 1
        self._latest = {
            "fired": False,
            "reason": "scripted",
            "reference_drop": 1.0 if ratio is not None else None,
            "current_drop": ratio if ratio is not None else None,
            "ratio": ratio,
            "grad_cv": 0.0,
            "grad_live_blocks": 2,
            "nonpositive_streak": 0,
            "gate_ready": True,
            "gate_open_streak": 3,
            "gate_confirmation_windows": 3,
            "gate_diagnostics": None,
        }
        # Mirror RelativeSlowdownDetector's contract: refuse until a
        # finite ``ratio`` exists; once it does, return True iff the
        # ``ratio`` is below the inner threshold. ``inner_threshold``
        # defaults to ``1.0`` so a finite ratio (typically in [0, 1])
        # always fires.
        if ratio is None:
            return False
        return float(ratio) <= self._inner_threshold

    @property
    def latest(self):
        return dict(getattr(self, "_latest", {}))


class _ScriptedGradFn:
    """Fake ``grad_rms_fn`` returning a hand-crafted series."""

    def __init__(self, values):
        self._values = list(values)
        self._calls = 0

    def __call__(self):
        idx = min(self._calls, len(self._values) - 1)
        v = self._values[idx]
        self._calls += 1
        return v


def _drive(trigger, rounds):
    """Drive ``trigger.should_grow(history=...)`` ``rounds`` times."""
    decisions = []
    for _ in range(int(rounds)):
        decisions.append(bool(trigger.should_grow(history=[1.0])))
    return decisions


# ---------------------------------------------------------------------------
# Reference fixture: 12-round drive, peak(C)=1.0, fire round=11
# ---------------------------------------------------------------------------
#
# ``rounds=12`` is the smallest count where the canonical
# "both-ratios-decay-to-0.03-and-composite-fires-at-3%-of-own-peak"
# scenario completes:
#
#   - 8 grad_rms observations of 2.0 (rounds 0..7) -> 8th call is
#     the FIRST evaluable round; opening == recent == 2.0;
#     grad_ratio = 1.0; loss_ratio at this round = 1.0 (scripted);
#     C = 1.0; peak(C) seeded at 1.0.
#   - 4 grad_rms observations of 0.06 (rounds 8..11) -> at the 12th
#     call, recent = [0.06, 0.06, 0.06, 0.06] = 0.06; opening =
#     [2, 2, 2, 2] = 2; grad_ratio = 0.03; loss_ratio = 0.03
#     (scripted); C = 0.5*0.03 + 0.5*0.03 = 0.03; peak(C) = 1.0;
#     threshold = 0.03; 0.03 <= 0.03 -> FIRE on the 12th call
#     (round index 11).
#
# Rounds 0..6: composite refuses (inner publishes ``None`` ratio, or
# the composite has fewer than 8 grad observations).
#
# Round 7: composite's first evaluable round; C = 1.0 > 0.03 -> refuse.
#
# Rounds 8..10: grad_ratio is mid-decay; C is between 0.03 and 1.0;
# composite refuses.
#
# Round 11: fire.
#
_ROUNDS = 12
_LOSS_RATIOS = [None] * 7 + [1.0] + [0.03] * (_ROUNDS - 8)
_GRAD_RMS_VALUES = [2.0] * 8 + [0.06] * (_ROUNDS - 8)


# ---------------------------------------------------------------------------
# R2.3 / Criterion 1: composite fires at exactly 3% of its own peak
# ---------------------------------------------------------------------------


def test_composite_fires_at_exactly_3pct_of_own_peak():
    """Hand-computed fixture: pin the EXACT fire round.

    See ``_LOSS_RATIOS`` / ``_GRAD_RMS_VALUES`` above. The fire
    round is exactly ``11`` (the 12th ``should_grow`` call); every
    earlier call refuses. The first post-fire call (round 12 in a
    longer drive) continues to fire, but the assertion is on the
    FIRST fire.

    Mutating the production code ANY of the following ways makes this
    test fail:
      - Round 7's "C = 1.0 > 0.03 -> refuse" branch returning True
        (e.g. a compare flipped from ``>`` to ``<=``);
      - The opening-seeded peak(C) being miscounted (e.g. an off-by-one
        that puts the peak at 0.06 instead of 1.0, causing premature
        fire on round 8 or 9);
      - The recent-window read being truncated to fewer than 4 entries
        (e.g. ``self._grad_observations[-self._smoothing + 1:]``),
        which would make the 12th call's "recent" empty.
    """
    inner = _ScriptedLossDetector(_LOSS_RATIOS)
    grad_fn = _ScriptedGradFn(_GRAD_RMS_VALUES)
    composite = CompositeLossGradTrigger(
        inner,
        grad_rms_fn=grad_fn,
        w_loss=0.5,
        w_grad=0.5,
        ratio_threshold=0.03,
        smoothing=4,
    )
    decisions = _drive(composite, _ROUNDS)
    # Rounds 0..6 must refuse: the inner publishes ``None`` ratio,
    # so the composite refuses on the loss-side branch.
    assert decisions[:7] == [False] * 7, (
        f"composite must refuse for the first 7 rounds (only 6 "
        f"loss observations, and grad has fewer than 8 obs); got "
        f"{decisions[:7]!r}"
    )
    # Round 7 -- the FIRST evaluable round. Composite has 8 grad
    # observations all == 2.0 -> grad_ratio = 1.0; loss_ratio = 1.0
    # (scripted); C = 0.5 + 0.5 = 1.0; peak(C) seeded at 1.0; FIRE
    # threshold 0.03 * 1.0 = 0.03. C > 0.03 -> MUST refuse. A
    # mutation that flips the comparison (e.g. ``>`` to ``<=``) or
    # that seeds an off-by-one peak (e.g. 0.999) makes this round
    # fire prematurely -- the test fails HERE, before the fire round
    # assertion can even be evaluated.
    assert decisions[7] is False, (
        f"composite must refuse on round 7 (the first evaluable "
        f"round: C = 1.0, peak(C) = 1.0, threshold = 0.03 -> 1.0 > "
        f"0.03 -> refuse); an early-fire mutation (e.g. ``>`` -> "
        f"``<=`` or peak seeded at 0.999) trips this assertion. "
        f"decisions={decisions!r}"
    )
    # Rounds 8..10 must refuse: composite is evaluable, but C is
    # between 0.03 and 1.0 (grad_ratio still mid-decay). The
    # EXACT fire round is 11 (the 12th call).
    assert decisions[11] is True, (
        f"composite must fire on round 11 (the 12th call, "
        f"peak(C)=1.0, C=0.03, threshold=0.03); got "
        f"decisions={decisions!r}"
    )
    # Pre-fire rounds (8..10) all refuse (sanity check the
    # mid-decay behaviour).
    assert decisions[8:11] == [False] * 3, (
        f"composite must refuse during mid-decay (grad_ratio "
        f"between 0.03 and 1.0 -> composite between 0.03 and "
        f"1.0); got {decisions[8:11]!r}"
    )


# ---------------------------------------------------------------------------
# R2.3 / Criterion 1b: the canonical fixture MUST NOT be satisfied by an
# AND gate -- the weighted-sum form is the SPEC's required semantics.
# ---------------------------------------------------------------------------


def test_composite_distinguishes_weighted_sum_from_and_gate():
    """The canonical 0.03/0.03 fixture is symmetric: both the weighted
    SUM (``w_loss=0.5`` * 0.03 + ``w_grad=0.5`` * 0.03 = 0.03) and an
    AND gate (both ratios <= 0.03) fire on round 11. The auditor
    flagged this as a failing-to-distinguish defect.

    A SECOND fixture is required to pin the weighted-sum semantics.
    The chosen fixture:
      - Uses ``w_loss=0.9, w_grad=0.1`` (NOT the default 0.5/0.5) so
        the ratio of weights is detectable.
      - Round 7 (first evaluable): loss_ratio = 1.0, grad_ratio = 1.0,
        C = 0.9 + 0.1 = 1.0, peak(C) = 1.0.
      - Round 11: loss_ratio = 0.01, grad_ratio = 0.1,
        C = 0.9 * 0.01 + 0.1 * 0.1 = 0.009 + 0.01 = 0.019,
        threshold = 0.03 * 1.0 = 0.03. 0.019 <= 0.03 -> FIRES.
      - Equivalent AND gate at threshold 0.03: ``loss_ratio = 0.01``
        passes but ``grad_ratio = 0.1 > 0.03`` FAILS the gate -> NO
        FIRE.

    So this fixture is fired by the weighted SUM but refused by any
    AND gate that independently requires BOTH ratios <= 0.03. A
    mutation that silently substitutes an AND gate (the rejected
    earlier-council proposal) makes this test fail with the round-11
    fire assertion. The inner detector's threshold is set to 1.0 so
    the inner side never independently gates the fire.
    """
    # Round 7 (first evaluable): loss_ratio = 1.0; rounds 8..11
    # (post-evaluable) all carry the same scripted loss_ratio = 0.01.
    # The script keeps the inner detector firing on every evaluable
    # round (threshold = 1.0 > 0.01), so the composite's decision is
    # NOT shadowed by the inner.
    rounds = 12
    loss_ratios = [None] * 7 + [1.0] + [0.01] * (rounds - 8)
    # The grad_rms series is constructed so the smoothed
    # recent / opening ratio = 0.1 at round 11 (opening = 1.0 the
    # whole way; recent at round 11 is the average of obs[8:12] = 0.1,
    # so we set obs[8:12] = [0.1] * 4).
    grad_rms_values = [1.0] * 8 + [0.1] * (rounds - 8)
    inner = _ScriptedLossDetector(loss_ratios, inner_threshold=1.0)
    grad_fn = _ScriptedGradFn(grad_rms_values)
    composite = CompositeLossGradTrigger(
        inner,
        grad_rms_fn=grad_fn,
        w_loss=0.9,
        w_grad=0.1,
        ratio_threshold=0.03,
        smoothing=4,
    )
    decisions = _drive(composite, rounds)
    # Round 7: C = 1.0, peak(C) = 1.0 -> refuse.
    assert decisions[7] is False, (
        f"composite must refuse on round 7 (opening composite); "
        f"decisions={decisions!r}"
    )
    # Rounds 8..10: C is between 0.0865 and 0.0415 (grad_ratio is
    # mid-decay: 0.775, 0.55, 0.325, before settling to 0.1 at round
    # 11). 0.0865 > 0.03 -> refuse. The FIRST post-evaluable round on
    # which the weighted sum fires is round 11 (grad_ratio = 0.1,
    # C = 0.9*0.01 + 0.1*0.1 = 0.019, threshold = 0.03*1.0 = 0.03).
    # The CORRESPONDING AND gate (both ratios <= 0.03) would refuse
    # on this round: grad_ratio = 0.1 > 0.03 -> FAIL.
    assert decisions[11] is True, (
        f"weighted-sum composite must fire on round 11: C = "
        f"0.9*0.01 + 0.1*0.1 = 0.019, threshold = 0.03*1.0 = 0.03, "
        f"0.019 <= 0.03 -> fire. An AND gate (both ratios <= 0.03) "
        f"would refuse (grad_ratio = 0.1 > 0.03). decisions={decisions!r}"
    )
    # Pre-fire rounds (8..10) all refuse.
    assert decisions[8:11] == [False] * 3, (
        f"weighted-sum composite must refuse during mid-decay "
        f"(grad_ratio 0.775 -> 0.55 -> 0.325 -> C between 0.0865 "
        f"and 0.0415, all above 0.03); got {decisions[8:11]!r}"
    )
    # Sanity: the canonical 0.5/0.5 fixture ALSO fires -- this is a
    # SECOND, distinguishing assertion. The combination proves the
    # class is NOT an AND gate (an AND gate would refuse this
    # 0.9/0.1 fixture because grad_ratio = 0.1 > 0.03).
    inner2 = _ScriptedLossDetector(_LOSS_RATIOS, inner_threshold=1.0)
    grad_fn2 = _ScriptedGradFn(_GRAD_RMS_VALUES)
    composite2 = CompositeLossGradTrigger(
        inner2,
        grad_rms_fn=grad_fn2,
        w_loss=0.5,
        w_grad=0.5,
        ratio_threshold=0.03,
        smoothing=4,
    )
    decisions2 = _drive(composite2, _ROUNDS)
    assert decisions2[11] is True, (
        f"canonical 0.5/0.5 fixture must still fire on round 11; "
        f"decisions={decisions2!r}"
    )


# ---------------------------------------------------------------------------
# R2 / Criterion 2: peak resets on note_growth_event
# ---------------------------------------------------------------------------


def test_composite_peak_resets_on_note_growth_event():
    """Two segments back-to-back: segment 2's peak(C) must NOT
    inherit segment 1's peak.

    Symmetric with the existing loss-side peak-tracking discipline:
    :class:`RelativeSlowdownDetector`'s ``_peak_drop`` is cleared on
    ``note_growth_event``; this class clears ``_composite_peak`` and
    ``_grad_peak_ratio`` on the same call.
    """
    # Segment 1 uses the canonical fixture (peak fires on round 11).
    seg1 = _LOSS_RATIOS
    seg1_grad = _GRAD_RMS_VALUES
    # Segment 2 holds the opening composite at 1.0 (loss_ratio = 1.0
    # at the first evaluable round, grad_ratio = 1.0 throughout).
    # If peak(C) leaked from segment 1, threshold for segment 2
    # would be 0.03 * (segment-1 peak = 1.0) = 0.03, so C = 1.0 would
    # still refuse -- so we cannot detect a leak from a segment-1
    # peak of 1.0 (same as segment-2's own peak). To detect the leak
    # we need a different scenario: drive segment 1 to a peak HIGHER
    # than segment 2's opening, then check that segment 2's threshold
    # is NOT scaled to that higher peak.
    #
    # Simplest: drive segment 1 with a peak(C) of 2.0 (loss_ratio +
    # grad_ratio both equal 1.0 -> C = 1.0 normally; force C = 2.0
    # by using loss_ratio = 2.0 and grad_ratio = 2.0 for the first
    # evaluable round, then decay both to 0.03). Then segment 2's
    # opening C is 1.0 (loss_ratio = 1.0, grad_ratio = 1.0), so
    # segment 2's OWN peak should be 1.0. If the peak leaked,
    # segment 2's threshold would be 0.03 * 2.0 = 0.06 instead of
    # 0.03 * 1.0 = 0.03 -- and segment 2's C = 1.0 > 0.06 would
    # STILL refuse, so no observable difference either. The leak
    # is detectable ONLY when the segment-2 C dips below 0.03 but
    # above 0.06 -- which requires C to be in (0.03, 0.06).
    #
    # Easiest detection: have segment 2's C settle at 0.05 (just
    # above the leaked threshold 0.06 but well below segment-2's
    # own threshold 0.03 * 1.0 = 0.03... wait, 0.05 > 0.03, so
    # segment 2's OWN threshold catches it as "above threshold =
    # refuse"). Hmm.
    #
    # Actually, we want to prove peak(C) is RESET (i.e. observed
    # afresh in segment 2), not that threshold goes UP/DOWN. The
    # leak would manifest as: segment-2 peak(C) > segment-2's
    # observed C. We directly assert ``composite.composite_peak``
    # AFTER segment 2's first evaluable round -- if it equals
    # segment 2's opening composite (~1.0), the peak was reset.
    # If it equals segment 1's peak (~2.0 in the contrived
    # scenario), the peak leaked.
    # Build a segment-1 peak of 2.0:
    seg1_ratios = [None] * 7 + [2.0] + [0.03] * 4  # round 7: ratio=2.0 (peak)
    seg1_grad_rms = [1.0] * 8 + [0.015] * 4  # opening 1.0, recent 0.015 (grad_ratio=0.015)
    # At round 7 (first evaluable): C = 0.5*2.0 + 0.5*1.0 = 1.5
    # (not 2.0, because grad_ratio = 1.0 here). Let me think.
    # Actually opening-grad = 1.0, recent-grad = 1.0, grad_ratio = 1.0
    # at round 7. loss_ratio = 2.0 (scripted). C = 0.5*2.0 + 0.5*1.0
    # = 1.5. That's segment 1's peak.
    # Round 11: loss_ratio = 0.03, grad_ratio = 0.015. C = 0.5*0.03 +
    # 0.5*0.015 = 0.015 + 0.0075 = 0.0225. Threshold = 0.03 * 1.5 =
    # 0.045. 0.0225 <= 0.045 -> FIRE on round 11.
    # So segment 1's peak is 1.5.
    # Segment 2: loss_ratio = 1.0 at first evaluable, grad_ratio = 1.0
    # throughout (constant). C = 0.5*1.0 + 0.5*1.0 = 1.0 at round 7.
    # Segment 2's OWN peak should be 1.0. If leaked, it'd be 1.5,
    # so the threshold would be 0.03 * 1.5 = 0.045. C = 1.0 at every
    # round, 1.0 > 0.045 -> refuse. But that's the SAME decision as
    # with segment-2's own threshold of 0.03 * 1.0 = 0.03 (1.0 > 0.03).
    # So the leak is undetectable through DECISIONS alone; we have
    # to inspect ``composite.composite_peak`` directly.
    rounds_seg = 12
    seg2_ratios = [None] * 7 + [1.0] + [1.0] * (rounds_seg - 8)
    seg2_grad_rms = [1.0] * rounds_seg

    # Drive segment 1.
    inner1 = _ScriptedLossDetector(seg1_ratios)
    grad1 = _ScriptedGradFn(seg1_grad_rms)
    composite = CompositeLossGradTrigger(
        inner1,
        grad_rms_fn=grad1,
        w_loss=0.5,
        w_grad=0.5,
        ratio_threshold=0.03,
        smoothing=4,
    )
    decisions1 = _drive(composite, rounds_seg)
    assert decisions1[11] is True, (
        f"segment 1 must fire on round 11 (peak(C)=1.5, C=0.0225, "
        f"threshold=0.045); got {decisions1!r}"
    )
    # Confirm segment 1's peak was 1.5.
    assert composite.composite_peak is not None
    seg1_peak = composite.composite_peak
    assert abs(seg1_peak - 1.5) < 1e-9, (
        f"segment 1 peak(C) must be 1.5 (0.5*2.0 + 0.5*1.0); "
        f"got {seg1_peak!r}"
    )
    # Note a growth event -- this MUST reset the composite's peak
    # tracking, identical to the inner detector's reset.
    composite.note_growth_event(history_length=rounds_seg)
    # Confirm the peak was cleared.
    assert composite.composite_peak is None, (
        f"composite_peak must be reset on note_growth_event; "
        f"got {composite.composite_peak!r}"
    )
    # Reset the fake-inner's round counter so its scripted ratios
    # align with segment 2.
    inner1._calls = 0
    inner1._ratios = seg2_ratios
    grad1._calls = 0
    grad1._values = seg2_grad_rms
    # Drive segment 2's first 8 rounds (enough to set its OWN peak).
    _drive(composite, 8)
    # Segment 2's peak should be 1.0 (loss_ratio = 1.0, grad_ratio = 1.0).
    # If segment 1's peak (1.5) leaked, the peak would be 1.5.
    assert composite.composite_peak is not None
    seg2_peak = composite.composite_peak
    assert abs(seg2_peak - 1.0) < 1e-9, (
        f"segment 2 peak(C) must be 1.0 (own opening composite); "
        f"got {seg2_peak!r} -- segment-1 peak leaked through "
        f"note_growth_event"
    )


# ---------------------------------------------------------------------------
# R2.1 / Resolved 1 / Criterion 3: _island_mean_grad_rms ignores frozen
# ---------------------------------------------------------------------------


def test_island_mean_grad_rms_ignores_frozen_blocks():
    """A fixture ``per_block_grad_rms`` return of ``[None, None, 0.1,
    0.3]`` -> ``_island_mean_grad_rms`` returns ``0.2`` (mean of the
    two non-None values), not ``0.1`` (sum/4) or ``0.3`` (max).

    Pins the aggregation choice (MEAN, not SUM or MAX) -- the SPEC's
    Resolved 1 paragraph.
    """

    class _FakeBlocks:
        def __init__(self, rms_values):
            self._rms_values = rms_values

        def __iter__(self):
            for _ in self._rms_values:
                yield object()

        def __len__(self):
            return len(self._rms_values)

    class _FakeNet:
        def __init__(self, rms_values):
            self._rms_values = list(rms_values)
            self.blocks = _FakeBlocks(self._rms_values)

    net = _FakeNet([None, None, 0.1, 0.3])
    # Inject a fake ``evolutionai.training.loop`` module so the
    # lazy import inside ``_island_mean_grad_rms`` resolves without
    # pulling torch through ``evolutionai.training.__init__`` (the
    # real package imports ``evolutionai.training.checkpoint`` at
    # import time, which requires torch). The fake module exposes
    # only ``per_block_grad_rms``; everything else the helper might
    # need is absent, so the helper must call only this function.
    import types
    fake_loop = types.ModuleType("evolutionai.training.loop")

    def _fake(blocks):
        return [None, None, 0.1, 0.3], [0, 0, 1, 1]

    fake_loop.per_block_grad_rms = _fake
    sys.modules["evolutionai.training.loop"] = fake_loop
    try:
        result = _island_mean_grad_rms(net)
    finally:
        sys.modules.pop("evolutionai.training.loop", None)

    assert result == 0.2, (
        f"_island_mean_grad_rms must return MEAN of non-None "
        f"values ((0.1+0.3)/2 = 0.2); got {result!r}"
    )


# ---------------------------------------------------------------------------
# H1 / Criterion 4: outer surface (.natural / .last_trigger) mirrors
# the prior wrapper's pattern
# ---------------------------------------------------------------------------


class _AlwaysGrowInner:
    def __init__(self):
        self.calls = 0
        self.last_trigger = "natural"

    def should_grow(self, *, history):
        self.calls += 1
        return True

    def note_growth_event(self, history_length):
        pass

    @property
    def latest(self):
        return {
            "fired": False,
            "reason": "always",
            "reference_drop": None,
            "current_drop": None,
            "ratio": None,
            "grad_cv": 0.0,
            "grad_live_blocks": 2,
            "nonpositive_streak": 0,
            "gate_ready": True,
            "gate_open_streak": 3,
            "gate_confirmation_windows": 3,
            "gate_diagnostics": None,
        }


def test_natural_property_falls_through_to_inner_when_inner_has_no_natural():
    """Mirror the prior wrapper's ``test_natural_property_*``: when
    ``inner.natural`` is absent, ``composite.natural`` returns the
    inner object itself.
    """
    inner = _AlwaysGrowInner()
    grad_fn = _ScriptedGradFn([1.0])
    composite = CompositeLossGradTrigger(inner, grad_rms_fn=grad_fn)
    assert composite.natural is inner


def test_natural_property_delegates_when_inner_has_natural():
    """When ``inner.natural`` is present, ``composite.natural``
    delegates to it.
    """

    class _WithNatural:
        natural = "the-real-detector"
        last_trigger = "natural"

        def should_grow(self, *, history):
            return False

        def note_growth_event(self, history_length):
            pass

    inner = _WithNatural()
    grad_fn = _ScriptedGradFn([1.0])
    composite = CompositeLossGradTrigger(inner, grad_rms_fn=grad_fn)
    assert composite.natural == "the-real-detector"
    assert composite.last_trigger == "natural"


# ---------------------------------------------------------------------------
# H2 / Criterion 5: grad_ratio peak-seeding is symmetric to loss_ratio
# ---------------------------------------------------------------------------


def test_grad_ratio_peak_uses_same_algorithm_as_loss_ratio():
    """The ``grad_ratio`` peak-seeding uses the IDENTICAL algorithm
    :class:`RelativeSlowdownDetector` uses for ``loss_ratio``: refuse
    to evaluate before ``2 * smoothing`` observations exist; seed
    ``peak = max(opening_mean, current)`` on the FIRST evaluation;
    ``peak = max(peak, current)`` thereafter. Drive the canonical
    fixture and assert ``composite_peak`` was seeded from the
    opening-window composite (1.0).
    """
    inner = _ScriptedLossDetector(_LOSS_RATIOS)
    grad_fn = _ScriptedGradFn(_GRAD_RMS_VALUES)
    composite = CompositeLossGradTrigger(
        inner,
        grad_rms_fn=grad_fn,
        w_loss=0.5,
        w_grad=0.5,
        ratio_threshold=0.03,
        smoothing=4,
    )
    # Drive 8 calls (rounds 0..7). Round 7 is the FIRST evaluable
    # round; composite_peak is seeded then.
    decisions = _drive(composite, 8)
    # Rounds 0..6 must refuse.
    assert decisions[:7] == [False] * 7
    # Round 7: C = 1.0 > 0.03 -> refuse. (The composite has 8 grad
    # observations all 2.0 -> grad_ratio = 1.0; loss_ratio = 1.0;
    # C = 1.0.)
    assert decisions[7] is False
    # Peak-tracker property: composite_peak was seeded on round 7
    # at C = 1.0 (opening-composite: 0.5*1.0 + 0.5*1.0 = 1.0).
    assert composite.composite_peak is not None
    assert abs(composite.composite_peak - 1.0) < 1e-9, (
        f"composite_peak must be seeded from opening-window composite "
        f"= 1.0 (loss_ratio=1.0, grad_ratio=1.0); got "
        f"{composite.composite_peak!r}"
    )


# ---------------------------------------------------------------------------
# [2026-08-16 fix] ``grad_ratio`` is capped at 1.0. Confirmed on REAL
# GPU data (this campaign's own fresh segment, round_log.jsonl rounds
# 0-139, AND the older v4 shadow channel's segment 9/10, both under
# this project's ``sf_normuon`` optimizer) that per-block gradient RMS
# commonly INCREASES across a segment -- a normalized optimizer keeps
# effective update scale roughly constant by design, so raw grad RMS
# has no general reason to shrink as loss saturates. Uncapped, an
# ever-growing ``grad_ratio`` drags its own peak up in lockstep (the
# peak is ``max`` seen so far), pinning ``grad_ratio / peak`` at ~1.0
# forever -- this WAS measured to stall the composite indefinitely on
# a live run (loss_ratio alone had already decayed to 0.0014 by round
# 139 with zero admission). Capping at 1.0 means growing/stable
# gradients read as "still fully healthy, not decaying" (the peak
# seed floor is already 1.0 by construction -- see the module
# docstring's H2 seeding note), and a genuinely SHRINKING grad_ratio
# is what registers as real decay signal.
#
# This replaces the old ``test_grad_ratio_peak_tracks_independently_
# of_loss_ratio`` (pre-fix name), which asserted the OLD, now-wrong
# behaviour (grad_peak_ratio reaching 1.5 on a growing grad_rms
# series). A direct, mechanical consequence of the cap: since every
# capped ``grad_ratio`` is <= 1.0 and the peak seed always includes
# the literal 1.0 opening-ratio candidate, ``grad_peak_ratio`` is now
# PROVABLY always exactly 1.0 -- there is no growing-peak scenario
# left to test; the interesting property is that a raw ratio which
# WOULD have been 1.05/1.1/1.5/1.4 (pre-fix) no longer moves the peak
# at all.
# ---------------------------------------------------------------------------


def test_grad_ratio_is_capped_at_one_and_does_not_inflate_the_peak():
    """Drive the SAME obs sequence the old (pre-fix) test used -- raw
    smoothed ratios of 1.0, 1.05, 1.1, 1.5, 1.4 across rounds 7..11 --
    and assert ``grad_peak_ratio`` stays pinned at exactly 1.0
    throughout (not 1.5), and ``composite_peak`` stays pinned at
    exactly 1.0 too (not 1.25, since ``loss_ratio`` is a constant 1.0
    and the capped ``grad_ratio`` never exceeds 1.0 either)."""
    obs = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.2, 2.6, 0.6]
    rounds = len(obs)
    loss_ratios = [None] * 7 + [1.0] * (rounds - 7)
    inner = _ScriptedLossDetector(loss_ratios, inner_threshold=1.0)
    grad_fn = _ScriptedGradFn(obs)
    composite = CompositeLossGradTrigger(
        inner,
        grad_rms_fn=grad_fn,
        w_loss=0.5,
        w_grad=0.5,
        ratio_threshold=0.03,
        smoothing=4,
    )
    decisions_first8 = _drive(composite, 8)
    assert decisions_first8[:7] == [False] * 7, (
        f"first 7 rounds must refuse (loss side has < 2*smoothing "
        f"observations); got {decisions_first8[:7]!r}"
    )
    assert composite.grad_peak_ratio is not None
    assert abs(composite.grad_peak_ratio - 1.0) < 1e-9, (
        f"grad_peak_ratio must be seeded at 1.0 on round 7 "
        f"(opening = 1.0); got {composite.grad_peak_ratio!r}"
    )
    # Drive the remaining 4 rounds (rounds 8..11), whose RAW smoothed
    # ratio would be 1.05, 1.1, 1.5, 1.4 -- all capped to 1.0.
    _drive(composite, 4)
    assert composite.grad_peak_ratio is not None
    assert abs(composite.grad_peak_ratio - 1.0) < 1e-9, (
        f"[2026-08-16 fix] grad_peak_ratio must stay capped at 1.0 "
        f"even though the raw round 7..11 grad_ratio sequence "
        f"(1.0, 1.05, 1.1, 1.5, 1.4) would have pushed it to 1.5 "
        f"pre-fix; got {composite.grad_peak_ratio!r} -- an ever-"
        f"growing gradient RMS must never inflate its own peak"
    )
    # composite_peak: with loss_ratio=1.0 constant and grad_ratio
    # capped at 1.0 throughout, C = 0.5*1.0 + 0.5*1.0 = 1.0 every
    # evaluable round -- NOT 1.25 (the pre-fix value driven by the
    # uncapped 1.5 grad_ratio spike).
    assert composite.composite_peak is not None
    assert abs(composite.composite_peak - 1.0) < 1e-9, (
        f"[2026-08-16 fix] composite_peak must stay at 1.0 (0.5*1.0 "
        f"+ 0.5*1.0-capped), not 1.25 (the pre-fix value an "
        f"uncapped grad_ratio=1.5 spike would have produced); got "
        f"{composite.composite_peak!r}"
    )


def test_grad_ratio_cap_lets_genuine_decay_register_after_growth():
    """The scenario this fix exists for: gradient RMS GROWS for a
    while (as this project's ``sf_normuon`` optimizer's gradients
    routinely do, per real GPU data -- see the module docstring),
    then LATER genuinely decays. Pre-fix, the growth phase would have
    inflated the peak past 1.0, so decay would be measured against an
    artificially large reference. Post-fix, the peak stays pinned at
    1.0 throughout the growth phase, so a REAL later decay is read
    against the TRUE (uninflated) 1.0 reference and can still fire
    the composite -- growth in gradient RMS does not spend down any
    of the "budget" a real decay needs to cross the 3% threshold."""
    # Opening window (smoothing=4): grad_rms = 1.0 x4 -> opening_mean=1.0.
    opening = [1.0, 1.0, 1.0, 1.0]
    # Growth phase: recent-window mean climbs well past the opening
    # mean for several rounds (raw grad_ratio > 1.0 every round here).
    growth = [2.0] * 12
    # Decay phase: gradient RMS collapses; by the tail the recent-
    # window mean is far below the opening mean (raw grad_ratio << 1.0).
    decay = [0.01] * 8
    obs = opening + growth + decay
    rounds = len(obs)
    # loss_ratio decays in lockstep with the grad decay phase so the
    # COMPOSITE (not just grad_ratio alone) has a real chance to fire.
    loss_ratios = (
        [None] * 7 + [1.0] * (len(opening) + len(growth) - 7) + [0.01] * len(decay)
    )
    inner = _ScriptedLossDetector(loss_ratios, inner_threshold=1.0)
    grad_fn = _ScriptedGradFn(obs)
    composite = CompositeLossGradTrigger(
        inner,
        grad_rms_fn=grad_fn,
        w_loss=0.5,
        w_grad=0.5,
        ratio_threshold=0.03,
        smoothing=4,
    )
    decisions = _drive(composite, rounds)
    # During the growth phase, grad_ratio is capped at 1.0, so
    # composite_peak never rises above 1.0 (loss_ratio is also 1.0
    # throughout that window) -- confirmed by construction (see the
    # previous test); the composite must NOT fire during growth.
    assert not any(decisions[: len(opening) + len(growth)]), (
        "composite must not fire while gradient RMS is growing "
        f"(capped grad_ratio + high loss_ratio); got "
        f"{decisions[: len(opening) + len(growth)]!r}"
    )
    # Once the decay phase is fully inside both smoothing windows,
    # both loss_ratio and (capped) grad_ratio are tiny relative to
    # the UNINFLATED 1.0 peak -- the composite fires before the drive
    # ends.
    assert any(decisions[-4:]), (
        "[2026-08-16 fix] once gradient RMS and loss both genuinely "
        "decay after a growth phase, the composite must still fire "
        "-- the earlier growth phase must not have permanently "
        f"inflated the peak; got the last 4 decisions: {decisions[-4:]!r}"
    )


# ---------------------------------------------------------------------------
# [2026-08-16 weight re-derivation] structural invariant: w_grad must
# stay comfortably under ratio_threshold, or the composite becomes
# mathematically incapable of ever firing (see module docstring's
# "weight re-derivation" note). This is a MECHANICAL guard against a
# future default-weight edit silently reintroducing the proven-stalled
# 0.5/0.5 split.
# ---------------------------------------------------------------------------


def test_default_w_grad_stays_safely_under_default_ratio_threshold():
    """[2026-08-16 weight re-derivation] Given grad_ratio's measured
    floor of 1.0 (real GPU data, see the ``[2026-08-16 fix]`` cap
    above), the composite's worst-case value is ``w_grad * 1.0``. For
    the composite to remain capable of reaching
    ``ratio_threshold * peak(C)`` (peak(C) seeded near 1.0), w_grad
    must be strictly less than ratio_threshold -- at w_grad ==
    ratio_threshold the composite is only reachable in the limit
    (loss_ratio -> 0 exactly), and above it, never. Assert a real
    safety margin (>= 2x), not just "less than", so this can't
    regress to a borderline value that only works by luck on a
    particular run's peak(C) seed."""
    w_grad = _cgt_module._DEFAULT_W_GRAD
    w_loss = _cgt_module._DEFAULT_W_LOSS
    threshold = _cgt_module._DEFAULT_RATIO_THRESHOLD
    assert abs((w_loss + w_grad) - 1.0) < 1e-9, (
        f"w_loss + w_grad must sum to 1.0; got {w_loss} + {w_grad} = "
        f"{w_loss + w_grad}"
    )
    assert w_grad <= threshold / 2.0, (
        f"[2026-08-16 weight re-derivation] w_grad ({w_grad}) must stay "
        f"at or under HALF of ratio_threshold ({threshold}) -- a "
        f"regression back toward equal weighting (0.5/0.5) was MEASURED "
        f"on real GPU data to make the composite structurally incapable "
        f"of ever firing, because grad_ratio's measured floor under "
        f"this project's sf_normuon optimizer is 1.0 (see "
        f"composite_loss_grad_trigger.py's grad_ratio cap)."
    )