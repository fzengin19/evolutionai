"""When the expensive pictures are taken (pre-registration section 9.6).

The per-step series are recorded at every step of every probe; nothing here
touches them. This module governs only the captures whose per-step cost would
be paid in the candidate's own step time: activation samples, weight and
gradient direction sketches, token-level diagnostics on the fixed batch.

The schedule is `0, 1, 2, 4, 8, 16, ...` plus the final step. Powers of two
because a freshly docked block does most of its adapting in the first tens of
steps, so a uniform grid either misses that or pays for it everywhere.

One property matters more than the shape: **the schedule cannot depend on the
candidate.** It does not open for promising candidates, does not close for
broken ones, and does not vary by lane or stratum. Telemetry that appears only
where the outcome is good manufactures missingness correlated with the
outcome, and missingness correlated with the outcome is indistinguishable in
the data from a real effect. That is H5's failure in a new place, which is why
this function takes a horizon and nothing else -- there is no argument it
could be passed that would let it behave differently for one candidate.
"""
from __future__ import annotations


#: How many token positions one activation sample carries (protocol section
#: 6.3, pre-registration section 9.6).
#:
#: 256 and not a smaller number, for a reason the row contract can check: the
#: effective rank of a `dim`-wide output is capped at the number of rows in
#: the sample. At scale_1 `dim` is 192, so a 128-row sample would report a
#: BOUND as though it were a measurement -- a number that looks like a
#: reading, is produced by a working sampler, and is wrong.
#:
#: It lives beside the schedule rather than in the sampler because a geometry
#: that lives only where the sample is taken can shrink after the data is
#: seen, and a shrunk sample does not look like tampering. `preregistration`
#: re-exports it; the definition is here and there is only one.
ACTIVATION_SAMPLE_ROWS = 256


def capture_steps(horizon: int) -> tuple[int, ...]:
    """The capture points for a probe of `horizon` steps, ascending, unique.

    Step 0 is post-dock and pre-first-update: the block before any gradient
    has touched it, which is the baseline every later point is a displacement
    from. The final step is always included, and when it is itself a power of
    two the two entries collapse to one capture rather than two.

    Raises:
        ValueError: if the horizon is not positive. A probe of zero steps has
            no final step, and silently returning `(0,)` would record a dock
            snapshot as though a probe had run.
    """
    steps = int(horizon)
    if steps < 1:
        raise ValueError(f"a probe horizon must be at least 1 step, got {steps}")
    points = {0, steps}
    power = 1
    while power < steps:
        points.add(power)
        power *= 2
    return tuple(sorted(points))


__all__ = ["capture_steps", "ACTIVATION_SAMPLE_ROWS"]
