"""M4 acceptance -- CPU MECHANISM test (few steps; never touches the GPU).

Proves the probe pipeline is correct (the real fidelity sweep is M7/GPU):
  (A) reasonable candidate: telemetry populated + finite; the frozen base's CRN
      loss is CONSTANT across steps (static reference); island grad is non-zero;
  (B) candidate independence / determinism: probing the SAME candidate twice on
      a freshly-loaded base yields BYTE-IDENTICAL telemetry;
  (C) divergent control: perturbed island -> grown CRN loss is rejected by the
      current safety split (sustained ``diverge`` or transient ``loss_spike``).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

for _p in (str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import metrics as M  # noqa: E402
from base_loader import load_base, resolve_base_ckpt  # noqa: E402
from legos import control_candidates, reasonable_candidates  # noqa: E402
from probe import probe  # noqa: E402
import reference_assets as RA  # noqa: E402

CKPT_DIR = RA.resolve_reference_checkpoint().parent
N_STEPS = 3


def _run(cand, ckpt):
    torch.manual_seed(0)
    net, _ = load_base(ckpt)
    return probe(cand, net, n_steps=N_STEPS, batch_size=4, crn_seed=0)


def _finite_series(xs):
    return all(x is not None and math.isfinite(x) for x in xs)


def main() -> int:
    ckpt = resolve_base_ckpt(CKPT_DIR)
    print(f"# base: {ckpt.name}  ({N_STEPS} steps/probe, CPU)\n")

    reasonable = next(c for c in reasonable_candidates() if c.name == "softmax_d1")
    divergent = next(c for c in control_candidates() if c.pathology == "divergent")
    dead = next(c for c in control_candidates() if c.pathology == "dead_island")

    t1 = _run(reasonable, ckpt)
    t2 = _run(reasonable, ckpt)     # independence: fresh base, same candidate
    td = _run(divergent, ckpt)
    tdead = _run(dead, ckpt)        # REAL dead-island (not synthetic)

    # (A) mechanism
    base_series = t1["crn_base_loss_series"]
    ok_len = all(len(t1[k]) == N_STEPS for k in
                 ("crn_base_loss_series", "crn_grown_loss_series", "island_grad_rms_series"))
    ok_finite = _finite_series(t1["crn_grown_loss_series"]) and _finite_series(base_series)
    ok_const = len(set(base_series)) == 1                      # static base reference
    ok_grad = _finite_series(t1["island_grad_rms_series"]) and any(
        g > 0 for g in t1["island_grad_rms_series"])
    ok_a = ok_len and ok_finite and ok_const and ok_grad
    print(f"  reasonable base_loss={base_series[0]:.4f} (const={ok_const}) "
          f"grown={[round(x,4) for x in t1['crn_grown_loss_series']]}")
    print(f"  island_grad_rms={[f'{g:.2e}' for g in t1['island_grad_rms_series']]}")
    print(f"(A) mechanism populated+finite+const-base+grad : {'PASS' if ok_a else 'FAIL'}")

    # (B) independence / determinism -- compare the DETERMINISTIC telemetry only;
    # measured cost fields (step_time, peak_vram) are wall-clock and vary by run,
    # so they are excluded (the model computation must still be byte-identical).
    def _det(t):
        d = {k: v for k, v in t.items() if k != "cost"}
        c = dict(t.get("cost", {}))
        c.pop("step_time", None)
        c.pop("peak_vram", None)
        d["cost_det"] = c
        return d
    ok_b = _det(t1) == _det(t2)
    print(f"(B) candidate independence (det. telemetry)    : {'PASS' if ok_b else 'FAIL'}")
    if not ok_b:
        d1, d2 = _det(t1), _det(t2)
        for k in d1:
            if d1[k] != d2[k]:
                print(f"      differ: {k}")

    # (C) the known-bad control must be rejected. A short CPU probe can heal
    # after its first shock, so the current contract records that as the
    # quarantine-level ``loss_spike`` rather than falsely calling it sustained
    # ``diverge``.
    brk, flags, reason = M.objective_broken(td, M.RuleThresholds())
    ok_c = brk and (flags["diverge"] or flags["loss_spike"])
    print(f"  divergent grown={[round(x,3) for x in td['crn_grown_loss_series']]} "
          f"base={td['crn_base_loss_series'][0]:.3f}")
    print(f"(C) divergent -> objective safety reject        : {'PASS' if ok_c else 'FAIL'}  ({reason})")

    # (D) REAL dead-island -> dead_gradient (frozen island -> no grad recorded)
    dbrk, dflags, dreason = M.objective_broken(tdead, M.RuleThresholds())
    ok_d = dbrk and dflags["dead_gradient"]
    print(f"  dead_island island_grad_rms={tdead['island_grad_rms_series']}")
    print(f"(D) REAL dead_island -> dead_gradient          : {'PASS' if ok_d else 'FAIL'}  ({dreason})")

    # (E) cost vector present + CPU-measurable fields populated
    cost = t1.get("cost", {})
    ok_e = (cost.get("trainable_param_count", 0) > 0
            and cost.get("step_time", 0) > 0
            and "peak_vram" in cost and "optimizer_state_bytes" in cost)
    print(f"  cost: params={cost.get('trainable_param_count')} "
          f"step_time={cost.get('step_time', 0):.3f}s optim_bytes={cost.get('optimizer_state_bytes')}")
    print(f"(E) cost vector populated        : {'PASS' if ok_e else 'FAIL'}")

    allok = ok_a and ok_b and ok_c and ok_d and ok_e
    print(f"\nM4 ACCEPTANCE: {'GREEN' if allok else 'RED'}")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
