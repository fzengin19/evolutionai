"""Decoupled-gradient gate-debug run (2026-08-11 experiment, arm B).

Drives the REAL ``KosuADriver`` end-to-end training loop at
``scale_1`` -- same spec shape as the already-completed baseline arm
(``experiments/growth_tournament/2026-07-30-live-tournament/code/
run_kosu_a_scale1_debug.py``, arm A / "coupled") -- with exactly ONE
difference: the docked Lego's ``MaskedBlock`` wrapper is replaced,
via the ``masked_block_factory`` DI seam
(``SPEC_growth_controller_masked_block_factory_seam.md``, this same
experiment folder), with ``DecoupledGradientMaskedBlock``
(``decoupled_masked_block.py``, this same folder).

WHY this run exists: the baseline (coupled) arm reproduced a smooth,
monotonic gate decline (peak 0.357 at round 36, down to 0.296 by
round 180, run stopped there) -- consistent with the "declining
marginal contribution" hypothesis (two root-cause councils' C4/C16/
C10 family). A user-proposed refinement: the SAME scalar gate throttles
BOTH the docked block's output influence AND the gradient reaching
its own parameters, so the block may never get a fair chance to prove
a higher marginal value -- a bootstrapping/gradient-starvation
artifact of the COUPLING, not necessarily a true landscape property.

This run tests that refinement directly: ``grad_scale=1.0`` gives the
Lego FULL gradient into its own parameters regardless of how small the
gate currently is, while the gate's own admission signal
(``d(loss)/d(mask)``) is mathematically unchanged (proven in
``decoupled_masked_block.py``'s docstring and verified with real
autograd in ``test_decoupled_masked_block.py``). If the gate's decline
slows, reverses, or the gate reaches a materially higher plateau under
this arm versus the coupled baseline, that supports the gradient-
starvation hypothesis. If the decline is materially unchanged, that
argues against it (the marginal-contribution decline is closer to a
true landscape property, or a different mechanism like C_drift/C10
dominates).

Unlike the baseline arm, this run turns ON the newly-merged
intermediate-checkpoint infrastructure
(``debug_ckpt_round_interval``, `SPEC_faz6_intermediate_checkpoint_
and_graceful_stop.md``) -- the baseline run had NO intermediate
checkpoints (a real gap the two councils flagged), so this arm
collects them from the start.

Everything else (real ``GateAwareNaturalTrigger``, real RUN_A_SPEC
rollback thresholds, ``growth_events=2``, no forced/permissive
overrides) is IDENTICAL to the baseline arm -- see that script's
module docstring for the full reasoning, not repeated here.

Usage: python run_kosu_a_decoupled_gradient_debug.py --run-dir <dir>

Prerequisite: ``SPEC_growth_controller_masked_block_factory_seam.md``
must be merged first (the ``masked_block_factory`` constructor
parameter on ``KosuADriver`` does not exist before that).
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
_GROWTH_TOURNAMENT_CODE_DIR = (
    Path(__file__).resolve().parents[2]
    / "growth_tournament" / "2026-07-30-live-tournament" / "code"
)
if str(_GROWTH_TOURNAMENT_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_GROWTH_TOURNAMENT_CODE_DIR))

from run_kosu_a_scale1_debug import SCALE1_DEBUG_SPEC  # noqa: E402
from run_kosu_a import KosuADriver  # noqa: E402

from decoupled_masked_block import DecoupledGradientMaskedBlock  # noqa: E402

# Same spec as the baseline (coupled) arm -- debug_ckpt_round_interval
# turned ON (10 rounds, per the newly-merged checkpoint SPEC's own
# sizing rationale) so THIS arm has the intermediate checkpoints the
# baseline arm was missing. Nothing else differs from SCALE1_DEBUG_SPEC.
DECOUPLED_DEBUG_SPEC = dataclasses.replace(
    SCALE1_DEBUG_SPEC,
    debug_ckpt_round_interval=10,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument(
        "--grad-scale", type=float, default=1.0,
        help=(
            "Fixed gradient scale into the Lego's own parameters, "
            "independent of the live gate value. 1.0 (default) is the "
            "primary experiment arm: full/un-throttled gradient."
        ),
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    def _factory(**kwargs: object) -> DecoupledGradientMaskedBlock:
        return DecoupledGradientMaskedBlock(grad_scale=args.grad_scale, **kwargs)

    driver = KosuADriver(
        run_dir=args.run_dir,
        spec=DECOUPLED_DEBUG_SPEC,
        device="cuda",
        masked_block_factory=_factory,
    )
    record = driver.run()
    print(json.dumps(record, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
