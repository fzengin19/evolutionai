"""Gateless additive-residual growth block debug run (2026-08-12, arm C).

Drives the REAL ``KosuADriver`` end-to-end training loop at
``scale_1`` -- same spec shape as the already-completed baseline arm
(``experiments/growth_tournament/2026-07-30-live-tournament/code/
run_kosu_a_scale1_debug.py``, arm A / "coupled") and the
decoupled-gradient arm-B sibling (``run_kosu_a_decoupled_gradient_debug.py``)
-- with TWO differences:

  1. The docked Lego's ``MaskedBlock`` wrapper is replaced, via the
     ``masked_block_factory`` DI seam
     (``SPEC_growth_controller_masked_block_factory_seam.md``, this same
     experiment folder), with ``GatelessResidualMaskedBlock``
     (``gateless_residual_block.py``, this same folder), removing the
     scalar gate entirely. The wrapper still satisfies the
     ``isinstance(blk, MaskedBlock)`` check in
     ``evolutionai/model/network.py`` (it subclasses MaskedBlock), so
     the network wiring is unchanged.

  2. The natural detector is used DIRECTLY (no ``GateAwareNaturalTrigger``
     wrapper) via the new ``wrap_natural_detector`` seam on
     ``KosuADriver.__init__``. The gate wrapper is incompatible with a
     gateless block: it consults the Lego's scalar gate, which arm C's
     block does not have, and would refuse to admit any growth event
     after the first commit (deadlock, not a null result). The
     identity wrap ``lambda natural: natural`` keeps the real
     ``RelativeSlowdownDetector`` (with its live ``grad_cv_fn`` /
     ``grad_live_fn`` closures correctly bound to ``self._session``)
     as the trigger, exactly as the canonical spec intends.

WHY this run exists: arms A and B both use ``MaskedBlock``'s
multiplicative scalar gate. Arm A's gate rises to ~0.357 then declines
smoothly to 0.296 (150 rounds); arm B's gate passes that peak and
plateaus around 0.35 (where it was stopped). The two prior arms both
measure a phenomenon that the gate has the structural capacity to
THROTTLE: gradient into the docked Lego, and output contribution,
both pass through the same scalar ``m``. Arm C sidesteps the whole
class of question: with no scalar gate, there is no scalar gate to
rise, saturate, throttle gradient, or get "stuck". The gate-free
design is essentially the question, "does removing the gate concept
entirely, rather than tuning what flows through it, sidestep the
phenomenon altogether?" -- see the SPEC's §0 for the full council
derivation and §1 for the verified preconditions.

The forward guarantee ``output = base_out + P(new_out) == base_out``
exactly at dock time (because ``P``'s weights are zero-initialized,
not gate_init=1e-4's approximation) is a byte-exact identity, verified
in ``test_gateless_residual_block.py``. The Lego's own internal layers
each get a normal, non-vanishing gradient from step 0 (only the
WRAPPER's terminal projection starts at zero; only its gradient passes
through the gate-free path).

Everything else (real ``RelativeSlowdownDetector``, real RUN_A_SPEC
rollback thresholds, ``growth_events=2``, no forced/permissive
overrides) is IDENTICAL to arm B -- see that script's module
docstring for the full reasoning, not repeated here.

Usage: python run_kosu_a_gateless_debug.py --run-dir <dir>

Prerequisite: ``SPEC_growth_controller_masked_block_factory_seam.md``
must be merged first (the ``masked_block_factory`` constructor
parameter on ``KosuADriver`` does not exist before that). The
``wrap_natural_detector`` constructor parameter added this session
(for arm C, see ``SPEC_gateless_residual_growth_block.md`` §3.2) must
also be present.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

# The baseline arm's driver + spec live in the SIBLING growth_tournament
# experiment folder -- reused, not duplicated (its RUN_A_SPEC-derived
# SCALE1_DEBUG_SPEC is the exact comparison baseline this arm needs).
# The parents index (parents[3]) reaches
# ``experiments/growth_tournament/2026-07-30-live-tournament/code``
# from ``experiments/growth_selection/2026-08-12-gateless-residual-growth/code``:
# [0] = code/, [1] = 2026-08-12-gateless-residual-growth/,
# [2] = growth_selection/, [3] = experiments/. Reusing the EXACT
# pattern already established in the arm-B sibling this session,
# ``run_kosu_a_decoupled_gradient_debug.py``.
_GROWTH_TOURNAMENT_CODE_DIR = (
    Path(__file__).resolve().parents[3]
    / "growth_tournament" / "2026-07-30-live-tournament" / "code"
)
if str(_GROWTH_TOURNAMENT_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_GROWTH_TOURNAMENT_CODE_DIR))

from run_kosu_a_scale1_debug import SCALE1_DEBUG_SPEC  # noqa: E402
from run_kosu_a import KosuADriver  # noqa: E402
from relative_slowdown_detector import RelativeSlowdownDetector  # noqa: E402

from gateless_residual_block import GatelessResidualMaskedBlock  # noqa: E402

# Same spec as the baseline (coupled) arm and the decoupled arm -- the
# only reliable comparison is "three arms sharing one spec shape".
# ``debug_ckpt_round_interval=10`` is inherited from SCALE1_DEBUG_SPEC
# (already sized per the Faz-6 intermediate-checkpoint rationale) so
# THIS arm has the intermediate checkpoints arms A and B already
# captured. Retrospective diff of weight tensors between checkpoints
# is the protocol the second root-cause council recommended for arms
# A and B -- reusing it for arm C costs zero extra code.
GATELESS_DEBUG_SPEC = dataclasses.replace(
    SCALE1_DEBUG_SPEC,
    # No spec-level override is needed: SCALE1_DEBUG_SPEC already has
    # ``debug_ckpt_round_interval=10`` (set by the baseline arm itself
    # for exactly this comparison purpose). ``dataclasses.replace`` is
    # called so a future arm-C-only knob has a single insertion point.
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", type=Path, required=True)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    def _factory(**kwargs: object) -> GatelessResidualMaskedBlock:
        # The seam's contract is "forward identical kwargs from
        # ``_append_lego``"; this wrapper silently consumes
        # ``learnable_gate=True`` (the only kwarg it receives,
        # per ``growth_controller.py:915``) and substitutes
        # ``learnable_gate=False`` itself. ``kwargs.pop`` removes it so
        # the parent MaskWrapper does not see the learnable_gate path
        # either (defence in depth).
        return GatelessResidualMaskedBlock(**kwargs)

    # Identity wrap: use the real, correctly-wired
    # ``RelativeSlowdownDetector`` directly as the trigger. This
    # bypasses the production ``GateAwareNaturalTrigger`` barrier,
    # which would deadlock arm C (no scalar gate -> gate never
    # opens -> ``GateAwareNaturalTrigger`` permanently blocks new
    # admits). ``__class__``-level isinstance check holds because
    # we pass the same RelativeSlowdownDetector straight through.
    def _wrap_natural(detector: RelativeSlowdownDetector) -> RelativeSlowdownDetector:
        return detector

    driver = KosuADriver(
        run_dir=args.run_dir,
        spec=GATELESS_DEBUG_SPEC,
        device="cuda",
        masked_block_factory=_factory,
        wrap_natural_detector=_wrap_natural,
    )
    record = driver.run()
    print(json.dumps(record, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
