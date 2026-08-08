"""M2 acceptance -- pure CPU, no model build, no GPU.

Proves the catalog is well-formed and the controls are real:
  (A) registry lock -- VALID_AXES equals the LIVE axis registry (no drift, so
      "mirrors the registry" is verified, not assumed);
  (B) the space is finite and ~dozens; counts printed;
  (C) every reasonable spec + every non-construct-fail control spec has only
      known-valid axes; the construct_fail control is correctly INVALID;
  (D) every control carries a valid, failure-typed pathology tag.
"""
from __future__ import annotations

import sys
from pathlib import Path

for _p in (str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from legos import (  # noqa: E402
    CONTROL_PATHOLOGIES, VALID_AXES, all_candidates, control_candidates,
    reasonable_candidates, spec_axes_valid,
)

from evolutionai.model.registry import AxisRegistry  # noqa: E402


def main() -> int:
    # (A) registry lock
    reg_ok = True
    for axis, expected in VALID_AXES.items():
        live = frozenset(getattr(AxisRegistry, axis)().kinds())
        same = live == expected
        reg_ok = reg_ok and same
        if not same:
            print(f"  registry DRIFT {axis}: live={sorted(live)} vs VALID_AXES={sorted(expected)}")
    print(f"(A) registry lock (VALID_AXES == live) : {'PASS' if reg_ok else 'FAIL'}")

    reasonable = reasonable_candidates()
    controls = control_candidates()
    cands = all_candidates()
    print(f"\n# catalog: {len(reasonable)} reasonable + {len(controls)} controls "
          f"= {len(cands)} total")
    for c in cands:
        tag = f"  [{c.pathology}]" if c.pathology else ""
        print(f"    {c.kind:<12} {c.name:<28} layers={len(c.spec.layers)}"
              f" attn={[l['attention'] for l in c.spec.layers]}{tag}")

    # (B) finite, ~dozens
    ok_size = 5 <= len(cands) <= 200
    print(f"\n(B) finite ~dozens (5..200)            : {'PASS' if ok_size else 'FAIL'}  ({len(cands)})")

    # (C) axis validity: reasonable + non-construct-fail controls valid; construct_fail invalid
    bad = []
    for c in cands:
        valid, why = spec_axes_valid(c.spec)
        if c.pathology == "construct_fail":
            if valid:
                bad.append(f"{c.name} should be INVALID but validated")
        elif not valid:
            bad.append(f"{c.name} invalid axis: {why}")
    print(f"(C) axis validity (+ construct_fail bad): {'PASS' if not bad else 'FAIL'}")
    for b in bad:
        print(f"      {b}")

    # (D) controls tagged with a valid failure-type pathology
    mistag = [c.name for c in controls if c.pathology not in CONTROL_PATHOLOGIES]
    have_all_types = {c.pathology for c in controls} == CONTROL_PATHOLOGIES
    print(f"(D) controls tagged + all 4 types       : "
          f"{'PASS' if not mistag and have_all_types else 'FAIL'}")
    for m in mistag:
        print(f"      untagged/badtag: {m}")

    allok = reg_ok and ok_size and not bad and not mistag and have_all_types
    print(f"\nM2 ACCEPTANCE: {'GREEN' if allok else 'RED'}")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
