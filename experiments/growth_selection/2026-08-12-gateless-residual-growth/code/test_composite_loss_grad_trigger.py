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
# Reference fixture: 12-round drive.
# `[2026-08-16 multiplicative redesign]` The composite formula is now
# ``C = w_loss * loss_ratio * (1 + w_grad * grad_ratio)`` (was the
# weighted SUM). Every hand-computed value below is re-derived for the
# NEW formula -- values differ from this fixture's pre-fix history.
# ---------------------------------------------------------------------------
#
#   - 8 grad_rms observations of 2.0 (rounds 0..7) -> 8th call is
#     the FIRST evaluable round; opening == recent == 2.0;
#     grad_ratio = 1.0 (capped, trivially -- raw ratio is already
#     exactly 1.0); loss_ratio at this round = 1.0 (scripted);
#     C = 0.5 * 1.0 * (1 + 0.5*1.0) = 0.75; peak(C) seeded at 0.75.
#   - 4 grad_rms observations of 0.06 (rounds 8..11) -> the smoothed
#     recent/opening ratio decays across these 4 calls (0.7575, 0.515,
#     0.2725, 0.03 -- the recent WINDOW only fully fills with 0.06
#     values by the 12th call); loss_ratio = 0.03 (scripted) from
#     round 8 onward. Because ``C`` is now MULTIPLICATIVE, it drops
#     BELOW ``ratio_threshold * peak(C)`` (= 0.03 * 0.75 = 0.0225)
#     immediately at round 8 (C = 0.5*0.03*(1+0.5*0.7575) =
#     0.0206..., already <= 0.0225) and stays fired every round after
#     (C only decreases further as grad_ratio keeps decaying toward
#     0.03). This is a STRUCTURAL property of the multiplicative form
#     (see module docstring): once loss_ratio crosses its own
#     decay threshold, a healthy-but-decaying grad_ratio cannot pull
#     it back above the line the way an additive floor could.
#
# Rounds 0..6: composite refuses (inner publishes ``None`` ratio, or
# the composite has fewer than 8 grad observations).
#
# Round 7: composite's first evaluable round; C = 0.75 > 0.0225 ->
# refuse (peak(C) is ALSO seeded here, at 0.75).
#
# Rounds 8..11: fire (C <= 0.0225 every round from here on).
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
    round is exactly ``8`` (the 9th ``should_grow`` call) under the
    multiplicative formula; every earlier call refuses, and every
    round from 8 onward continues to fire (C only decreases further).

    Mutating the production code ANY of the following ways makes this
    test fail:
      - Round 7's "C = 0.75 > 0.0225 -> refuse" branch returning True
        (e.g. a compare flipped from ``>`` to ``<=``);
      - The opening-seeded peak(C) being miscounted (e.g. an off-by-one
        that puts the peak at something smaller than 0.75, causing
        premature fire on an earlier round);
      - The recent-window read being truncated to fewer than 4 entries
        (e.g. ``self._grad_observations[-self._smoothing + 1:]``),
        which would make a later call's "recent" empty.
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
    # (scripted); C = 0.5*1.0*(1+0.5*1.0) = 0.75; peak(C) seeded at
    # 0.75; FIRE threshold 0.03 * 0.75 = 0.0225. C > 0.0225 -> MUST
    # refuse. A mutation that flips the comparison (e.g. ``>`` to
    # ``<=``) or that seeds an off-by-one peak makes this round fire
    # prematurely -- the test fails HERE, before the fire round
    # assertion can even be evaluated.
    assert decisions[7] is False, (
        f"composite must refuse on round 7 (the first evaluable "
        f"round: C = 0.75, peak(C) = 0.75, threshold = 0.0225 -> "
        f"0.75 > 0.0225 -> refuse); an early-fire mutation (e.g. "
        f"``>`` -> ``<=`` or a miscounted peak) trips this "
        f"assertion. decisions={decisions!r}"
    )
    # Rounds 8..11 must all fire: C = 0.5*0.03*(1+0.5*grad_ratio),
    # and grad_ratio (0.7575 -> 0.515 -> 0.2725 -> 0.03) only ever
    # DECREASES from round 8 onward, so C only decreases too -- every
    # value is already <= the 0.0225 threshold at round 8.
    assert decisions[8:] == [True] * 4, (
        f"composite must fire on EVERY round from 8 onward under the "
        f"multiplicative formula (C = 0.0207, 0.0189, 0.0170, 0.0152 "
        f"across rounds 8..11, all <= threshold 0.0225); got "
        f"decisions[8:]={decisions[8:]!r}"
    )


# ---------------------------------------------------------------------------
# R2.3 / Criterion 1b: the canonical fixture MUST NOT be satisfied by an
# AND gate -- the weighted-sum form is the SPEC's required semantics.
# ---------------------------------------------------------------------------


def test_composite_distinguishes_multiplicative_modulation_from_and_gate():
    """[2026-08-16 multiplicative redesign, renamed from `..._weighted_
    sum_from_and_gate`] The composite must NOT collapse into an AND
    gate (both ratios independently <= ratio_threshold) -- the
    earlier council's AND-gate proposal was already falsified this
    session (R2.3) and must not silently reappear.

    Fixture (``w_loss=0.9, w_grad=0.1``, so the weights are
    detectable, not the 1.0/1.0 default):
      - Round 7 (first evaluable): loss_ratio = 1.0, grad_ratio = 1.0,
        C = 0.9*1.0*(1+0.1*1.0) = 0.99; peak(C) = 0.99.
      - Round 8: loss_ratio = 0.01 (scripted from here on), grad_ratio
        = 0.775 (mid-decay -- opening=1.0, recent window still mixes
        3 old 1.0 observations with 1 new 0.1 observation),
        C = 0.9*0.01*(1+0.1*0.775) = 0.0097, threshold =
        0.03*0.99 = 0.0297. 0.0097 <= 0.0297 -> FIRES immediately.
      - An AND gate at threshold 0.03 would REFUSE this same round:
        grad_ratio = 0.775 > 0.03 fails the gate, even though
        loss_ratio = 0.01 <= 0.03 passes it.

    So this fixture is fired by the multiplicative composite while a
    naive AND gate (independently requiring both ratios <= threshold)
    would still be refusing -- grad_ratio doesn't even need to decay
    NEAR the threshold for the composite to fire, because it only
    MODULATES the (already-satisfied) loss-side decay, it does not
    gate it. A mutation that silently substitutes an AND gate makes
    this test fail at the round-8 fire assertion. The inner
    detector's threshold is set to 1.0 so the inner side never
    independently gates the fire.
    """
    rounds = 12
    loss_ratios = [None] * 7 + [1.0] + [0.01] * (rounds - 8)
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
    # Round 7: C = 0.99, peak(C) = 0.99, threshold = 0.0297 -> refuse.
    assert decisions[7] is False, (
        f"composite must refuse on round 7 (opening composite); "
        f"decisions={decisions!r}"
    )
    # Round 8 onward: fires immediately and stays fired (C only
    # decreases as grad_ratio keeps decaying toward 0.1).
    assert decisions[8:] == [True] * 4, (
        f"multiplicative composite must fire from round 8 onward: "
        f"C = 0.9*0.01*(1+0.1*grad_ratio), grad_ratio = 0.775 at "
        f"round 8 already gives C=0.0097 <= threshold=0.0297. An AND "
        f"gate (grad_ratio <= 0.03 required independently) would "
        f"still be refusing at round 8 (0.775 > 0.03). "
        f"decisions[8:]={decisions[8:]!r}"
    )
    # Sanity: the canonical 0.5/0.5 fixture ALSO fires (from round 8,
    # per the canonical-fixture test) -- a SECOND, distinguishing
    # assertion that the class is not an AND gate under a different
    # weighting either.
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
    assert decisions2[8] is True, (
        f"canonical 0.5/0.5 fixture must also fire from round 8; "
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
    # `[2026-08-16 multiplicative redesign]` C = w_loss*loss_ratio*
    # (1+w_grad*grad_ratio). At round 7 (first evaluable): opening-
    # grad = recent-grad = 1.0 -> grad_ratio = 1.0; loss_ratio = 2.0
    # (scripted). C = 0.5*2.0*(1+0.5*1.0) = 1.5 -- segment 1's peak
    # (coincidentally the SAME numeric value the old additive formula
    # gave here, since 0.5*2.0+0.5*1.0 = 0.5*2.0*(1+0.5*1.0) = 1.5 --
    # not true in general, just at this specific point).
    seg1_ratios = [None] * 7 + [2.0] + [0.03] * 4  # round 7: ratio=2.0 (peak)
    seg1_grad_rms = [1.0] * 8 + [0.015] * 4  # opening 1.0, recent 0.015 (grad_ratio=0.015)
    # Round 8 (first post-evaluable round -- fires immediately under
    # the multiplicative form, unlike the additive form's round-11
    # fire): loss_ratio = 0.03, grad_ratio mid-decay (opening=1.0,
    # recent = mean of 3 remaining 1.0s + 1 new 0.015 = 0.75375).
    # C = 0.5*0.03*(1+0.5*0.75375) = 0.02065... <= threshold
    # 0.03*1.5 = 0.045 -> FIRE on round 8 (and every round after,
    # since C only keeps decreasing as grad_ratio decays further
    # toward 0.015).
    #
    # Segment 2: loss_ratio = 1.0 at first evaluable, grad_ratio = 1.0
    # throughout (constant). C = 0.5*1.0*(1+0.5*1.0) = 0.75 at round
    # 7. Segment 2's OWN peak should be 0.75. If segment 1's peak
    # (1.5) leaked, ``composite.composite_peak`` would read 1.5
    # instead -- that's the property this test inspects directly
    # (a "did it fire" comparison alone can't distinguish the two,
    # since segment 2's C stays flat at 0.75 either way -- above
    # BOTH its own threshold 0.0225 and a leaked threshold 0.045).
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
    assert decisions1[8] is True, (
        f"segment 1 must fire on round 8 (peak(C)=1.5, "
        f"C=0.5*0.03*(1+0.5*0.75375)=0.020653125, threshold=0.045); "
        f"got {decisions1!r}"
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
    # Segment 2's peak should be 0.75 (0.5*1.0*(1+0.5*1.0)).
    # If segment 1's peak (1.5) leaked, the peak would be 1.5.
    assert composite.composite_peak is not None
    seg2_peak = composite.composite_peak
    assert abs(seg2_peak - 0.75) < 1e-9, (
        f"segment 2 peak(C) must be 0.75 (own opening composite); "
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
    opening-window composite (0.75, under the multiplicative formula
    -- [2026-08-16 multiplicative redesign]).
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
    # Round 7: C = 0.75 > 0.0225 -> refuse. (The composite has 8 grad
    # observations all 2.0 -> grad_ratio = 1.0; loss_ratio = 1.0;
    # C = 0.5*1.0*(1+0.5*1.0) = 0.75.)
    assert decisions[7] is False
    # Peak-tracker property: composite_peak was seeded on round 7
    # at C = 0.75 (opening-composite: 0.5*1.0*(1+0.5*1.0)).
    assert composite.composite_peak is not None
    assert abs(composite.composite_peak - 0.75) < 1e-9, (
        f"composite_peak must be seeded from opening-window composite "
        f"= 0.75 (loss_ratio=1.0, grad_ratio=1.0, multiplicative "
        f"formula); got {composite.composite_peak!r}"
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
    exactly 0.75 too (``[2026-08-16 multiplicative redesign]``:
    0.5*1.0*(1+0.5*1.0), since ``loss_ratio`` is a constant 1.0 and
    the capped ``grad_ratio`` never exceeds 1.0 either)."""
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
    # capped at 1.0 throughout, C = 0.5*1.0*(1+0.5*1.0) = 0.75 every
    # evaluable round -- NOT the larger value an uncapped grad_ratio
    # spike (raw peak 1.5) would have produced.
    assert composite.composite_peak is not None
    assert abs(composite.composite_peak - 0.75) < 1e-9, (
        f"[2026-08-16 fix] composite_peak must stay at 0.75 "
        f"(0.5*1.0*(1+0.5*1.0-capped)), not a larger value driven "
        f"by an uncapped grad_ratio spike; got "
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
# [2026-08-16 multiplicative redesign] structural invariant: under the
# multiplicative composite, w_loss must stay strictly positive (a
# required scale, not an optional weighted-sum term -- w_loss=0
# collapses composite AND composite_peak to 0 identically, firing
# trivially on the first evaluable round). w_grad has NO comparable
# upper bound -- unlike the replaced additive SUM form, ANY
# non-negative w_grad is safe (never creates an unreachable floor).
# This is a MECHANICAL guard against a future default-weight edit
# reintroducing a w_loss<=0 degenerate default, and a live replay
# proving the defaults actually fire on a genuinely decaying
# trajectory (not just a static assertion on the numbers).
# ---------------------------------------------------------------------------


def test_default_weights_are_valid_and_fire_on_a_decaying_trajectory():
    """[2026-08-16 multiplicative redesign] ``w_loss`` must be
    strictly positive (the required-positive-scale constructor
    invariant); ``w_grad`` must be non-negative. Then, replaying the
    DEFAULT weights against a scripted trajectory where loss_ratio
    decays to a tiny value while grad_ratio stays PINNED at its 1.0
    cap the entire time (the worst case measured on real GPU data --
    gradient RMS that never decays) must still fire: this is exactly
    the property the additive form was PROVEN to lack (see the module
    docstring's "multiplicative redesign" note) and the multiplicative
    form is guaranteed to have (C -> 0 as loss_ratio -> 0, regardless
    of grad_ratio, whenever w_loss > 0)."""
    w_grad = _cgt_module._DEFAULT_W_GRAD
    w_loss = _cgt_module._DEFAULT_W_LOSS
    threshold = _cgt_module._DEFAULT_RATIO_THRESHOLD
    assert w_loss > 0.0, (
        f"w_loss must be strictly positive (required scale on the "
        f"multiplicative composite); got {w_loss!r}"
    )
    assert w_grad >= 0.0, f"w_grad must be non-negative; got {w_grad!r}"

    # Worst case: grad_rms grows forever (never decays) -- grad_ratio
    # stays pinned at its 1.0 cap for the entire drive. loss_ratio
    # decays smoothly to a tiny value. If the composite can fire even
    # here, it can fire under any real trajectory (a genuinely
    # decaying grad_ratio only ACCELERATES firing relative to this).
    rounds = 20
    loss_ratios = [None] * 7 + [1.0] + [
        max(0.001, 1.0 * (0.5 ** i)) for i in range(1, rounds - 7)
    ]
    grad_rms_growing = [float(2 + i) for i in range(rounds)]  # monotone growth
    inner = _ScriptedLossDetector(loss_ratios, inner_threshold=1.0)
    grad_fn = _ScriptedGradFn(grad_rms_growing)
    composite = CompositeLossGradTrigger(
        inner,
        grad_rms_fn=grad_fn,
        w_loss=w_loss,
        w_grad=w_grad,
        ratio_threshold=threshold,
        smoothing=4,
    )
    decisions = _drive(composite, rounds)
    assert any(decisions), (
        f"[2026-08-16 multiplicative redesign] the DEFAULT weights "
        f"(w_loss={w_loss}, w_grad={w_grad}) must fire at some point "
        f"even in the worst case (grad_ratio permanently pinned at "
        f"its 1.0 cap, never decaying) once loss_ratio has decayed "
        f"enough -- this is exactly the property the replaced "
        f"additive form was PROVEN (on real GPU data) to lack; got "
        f"decisions={decisions!r}"
    )