"""M3 acceptance -- offline CPU, no training step (never touches GPU/live loop).

Docks candidates onto a FRESH base each time (independence) and proves the
commit-path-parity + control behaviour:
  (A) reasonable candidates: identity_pass=True, commit_parity=True (base frozen,
      island trainable), gate_delta ~0 (function-preserving), no construct error;
  (B) construct_fail control: docking raises -> construct_error set;
  (C) non_fp_init control: gate_delta EXCEEDS every reasonable candidate's --
      i.e. the REAL commit-time break (gate_delta_fail), NOT identity_pass.

Key finding this test locks in: the mask=0 identity check is BLIND to the new
block's init (mask=0 discards the new branch, so passthrough holds regardless),
so non_fp_init still passes it. The real function-preservation break shows up in
`gate_delta` at the learnable 1e-4 gate -- exactly the "commit-gate initial
delta" metric the reviewer asked for. Reasonable (function-preserving) legos
give gate_delta ~0 because a zero-init block outputs its input even at the gate;
a perturbed block does not.
"""
from __future__ import annotations

import sys
from pathlib import Path

for _p in (str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from base_loader import load_base, resolve_base_ckpt  # noqa: E402
from inject import dock_and_check  # noqa: E402
from legos import Candidate, control_candidates, reasonable_candidates  # noqa: E402
import reference_assets as RA  # noqa: E402

CKPT_DIR = RA.resolve_reference_checkpoint().parent

# Representative reasonable subset (loading the 57M base per candidate is CPU-slow).
_WANT = {"softmax_d1", "mamba2_d1", "preset_warm_B_ctx"}


def _tested() -> list[Candidate]:
    reasonable = [c for c in reasonable_candidates() if c.name in _WANT]
    return reasonable + control_candidates()


def main() -> int:
    ckpt = resolve_base_ckpt(CKPT_DIR)
    print(f"# base: {ckpt.name}\n")
    rows = []
    for c in _tested():
        net, _ = load_base(ckpt)            # FRESH base per candidate
        r = dock_and_check(c, net)
        rows.append((c, r))
        gd = "-" if r.gate_delta is None else f"{r.gate_delta:.4f}"
        print(f"  {c.kind:<12}{c.name:<24} id_pass={str(r.identity_pass):<5} "
              f"gate_delta={gd:<8} parity={str(r.commit_parity):<5} "
              f"topo={str(r.topology_ok):<5} island={r.n_island} err={r.construct_error}")

    def by(name):
        return next(r for c, r in rows if c.name == name)

    reasonable = [(c, r) for c, r in rows if c.kind == "reasonable"]
    r_deltas = [r.gate_delta for _, r in reasonable if r.gate_delta is not None]
    ok_reasonable = all(
        r.identity_pass and r.commit_parity and r.topology_ok
        and r.construct_error is None
        and (r.gate_delta is not None and r.gate_delta < 1e-3)  # function-preserving
        for _, r in reasonable
    )
    ok_construct = by("control_construct_fail").construct_error is not None
    nonfp_delta = by("control_non_fp_init").gate_delta
    ok_sep = (nonfp_delta is not None and r_deltas and nonfp_delta > max(r_deltas))

    print(f"\n(A) reasonable id+parity+gate~0 : {'PASS' if ok_reasonable else 'FAIL'}")
    print(f"(B) construct_fail -> error     : {'PASS' if ok_construct else 'FAIL'}")
    print(f"(C) non_fp gate_delta separates : {'PASS' if ok_sep else 'FAIL'}"
          + (f"  (non_fp {nonfp_delta:.4f} > reasonable max {max(r_deltas):.4f})"
             if r_deltas and nonfp_delta is not None else ""))
    allok = ok_reasonable and ok_construct and ok_sep
    print(f"\nM3 ACCEPTANCE: {'GREEN' if allok else 'RED'}")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
