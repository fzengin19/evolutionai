"""Acceptance checks for the isolated gate-dose pilot.

The checks are CPU-only and do not load a checkpoint.  They lock the parts of
the pilot that must stay deterministic and isolated from the main dataset.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from gate_dose import (  # noqa: E402
    PILOT_POLICIES,
    GateDosePolicy,
    apply_gate_policy,
    choose_fixed_candidates,
    parse_policy_ids,
    parse_pilot_horizons,
    policy_manifest,
)


class _FakeGate:
    def __init__(self) -> None:
        self.value = 1e-4

    def set_mask(self, value: float) -> None:
        self.value = float(value)

    def gate_raw_value(self) -> float:
        return self.value


class _FakeNet:
    def __init__(self) -> None:
        self.blocks = [_FakeGate()]


def _check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    return bool(ok)


def main() -> int:
    checks: list[bool] = []

    # A: the policy set is explicit, finite, and bounded.
    ids = [p.policy_id for p in PILOT_POLICIES]
    checks.append(_check(
        "A policies are exactly current/0.10/0.20 and bounded",
        ids == ["current", "gate_0p10", "gate_0p20"]
        and PILOT_POLICIES[0].gate_value is None
        and all(p.gate_value is None or 0.0 <= p.gate_value <= 1.0
                for p in PILOT_POLICIES),
    ))

    # B: override is applied to the live learnable gate and is observable.
    net = _FakeNet()
    current = apply_gate_policy(net, GateDosePolicy("current", None))
    ten = apply_gate_policy(net, GateDosePolicy("gate_0p10", 0.10))
    checks.append(_check(
        "B current is unchanged and override sets the live gate",
        current is None and ten == 0.10 and abs(net.blocks[-1].gate_raw_value() - 0.10) < 1e-12,
    ))

    # C: fixed candidate membership is independent of result values and resumes.
    candidates = [type("C", (), {"candidate_id": f"c{i}"})() for i in range(20)]
    first = choose_fixed_candidates(candidates, count=12, seed=17)
    second = choose_fixed_candidates(candidates, count=12, seed=17)
    other = choose_fixed_candidates(candidates, count=12, seed=18)
    checks.append(_check(
        "C fixed candidate draw is deterministic and seed-bound",
        first == second and len(first) == 12 and first != other and len(set(first)) == 12,
    ))

    # D: the manifest contains the policy/candidate contract and is strict JSON.
    manifest = policy_manifest(
        pilot_id="gate_dose_test", seed=17,
        candidate_ids=first, horizons=(50, 400), policies=PILOT_POLICIES,
    )
    encoded = json.dumps(manifest, sort_keys=True, allow_nan=False)
    checks.append(_check(
        "D manifest is strict JSON and records all policies/horizons",
        json.loads(encoded)["candidate_ids"] == first
        and json.loads(encoded)["horizons"] == [50, 400]
        and [p["policy_id"] for p in json.loads(encoded)["policies"]] == ids,
    ))

    # E: candidate membership is content-addressable for audit/replay.
    digest = hashlib.sha256("\n".join(first).encode()).hexdigest()
    checks.append(_check(
        "E candidate manifest has a stable membership digest",
        manifest["candidate_manifest_sha256"] == digest,
    ))

    # F: the extension is explicit; arbitrary horizon knobs are refused.
    extension_ok = False
    rejected = False
    try:
        extension_ok = parse_pilot_horizons("1000") == (1000,)
        parse_pilot_horizons("50,125,400")
    except ValueError:
        rejected = True
    checks.append(_check(
        "F only primary horizons or N1000 extension are accepted",
        extension_ok and rejected,
    ))

    # G: a fresh confirmation cohort can explicitly spend budget on current only.
    current_only = parse_policy_ids("current")
    all_policies = parse_policy_ids("current,gate_0p10,gate_0p20")
    policy_rejected = False
    try:
        parse_policy_ids("current,current")
    except ValueError:
        policy_rejected = True
    checks.append(_check(
        "G policy subset is explicit and duplicate-safe",
        [p.policy_id for p in current_only] == ["current"]
        and tuple(p.policy_id for p in all_policies) == tuple(ids)
        and policy_rejected,
    ))

    failed = sum(not item for item in checks)
    print(f"gate-dose pilot acceptance: {'PASS' if not failed else 'FAIL'} "
          f"({len(checks) - failed}/{len(checks)})")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
