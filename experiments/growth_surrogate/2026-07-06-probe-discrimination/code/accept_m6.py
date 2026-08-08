"""M6 acceptance -- pure CPU, writes to a scratch file (never the real results).

  (A) a valid sample appends and round-trips (json re-parses, equal);
  (B) invalid samples are REJECTED before touching the file (missing key, bad
      enum, wrong type);
  (C) concurrent writers serialise: N threads each append -> exactly N valid,
      non-interleaved lines (the flock single-writer guarantee).
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
from pathlib import Path

for _p in (str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import log as L  # noqa: E402


def make_valid(i: int = 0) -> dict:
    return {
        "git_sha": "abc123", "rule_threshold_version": "provisional-0",
        "schema_version": L.SCHEMA_VERSION,
        "base_snapshot_id": "ckpt_step_141000", "base_ckpt_path": "runs/base/main/x.pt",
        "base_ckpt_sha256": "deadbeef", "base_tokens": 4.6e9, "base_step": 141000,
        "corpus_id": "data.bin", "sampler_seed": 42,
        "batch_plan": {"micro_batch": 128, "accum": 1, "seq_len": 256},
        "optimizer": {"name": "sf_normuon", "lr": 0.01, "warmup_steps": 2000,
                      "weight_decay": 0.05},
        "precision": "bf16", "device": "cuda", "crn_seed": 0,
        "campaign_round": 0, "lego_spec": {"name": f"softmax_d1_{i}", "layers": []},
        "probe": {"steps": 100, "gate_delta": 0.0}, "broken": {"diverge": False},
        "objective_broken": False, "stage_eliminated": None, "outcome": "survived",
        "dry_run": True,
    }


def main() -> int:
    tmp = Path(tempfile.mkdtemp()) / "samples.jsonl"

    # (A) valid append round-trips
    s = make_valid()
    L.append_sample(tmp, s)
    lines = tmp.read_text().splitlines()
    ok_a = len(lines) == 1 and json.loads(lines[0]) == s
    print(f"(A) valid append round-trips    : {'PASS' if ok_a else 'FAIL'}")

    # (B) invalid rejected
    bad_cases = [
        ("missing key", {k: v for k, v in make_valid().items() if k != "outcome"}),
        ("bad outcome", {**make_valid(), "outcome": "banana"}),
        ("non-bool dry_run", {**make_valid(), "dry_run": "yes"}),
        ("probe not dict", {**make_valid(), "probe": 5}),
    ]
    ok_b = True
    for label, bad in bad_cases:
        try:
            L.append_sample(tmp, bad)
            ok_b = False
            print(f"    NOT rejected: {label}")
        except ValueError:
            pass
    after = len(tmp.read_text().splitlines())
    ok_b = ok_b and after == 1  # no bad line landed
    print(f"(B) invalid samples rejected     : {'PASS' if ok_b else 'FAIL'}")

    # (C) concurrent writers serialise
    tmp2 = Path(tempfile.mkdtemp()) / "samples.jsonl"
    N = 20
    def worker(i: int) -> None:
        L.append_sample(tmp2, make_valid(i))
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(N)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    rows = tmp2.read_text().splitlines()
    parsed = 0
    for ln in rows:
        try:
            json.loads(ln)
            parsed += 1
        except ValueError:
            pass
    ok_c = len(rows) == N and parsed == N
    print(f"(C) {N} concurrent writers serialise: {'PASS' if ok_c else 'FAIL'}"
          f"  ({parsed}/{len(rows)} lines valid)")

    # (D) campaign schema v2: extra fields required; a v2 sample missing one is
    # rejected; a v1 sample must NOT need them (back-compat).
    def full_cost():
        return {"trainable_param_count": 100, "step_time": 0.1,
                "optimizer_state_bytes": 1200, "optimizer_state_origin": "measured",
                "cost_budget_id": "cpu", "peak_vram": None, "flops_per_token": None,
                "tokens_to_target_improvement": None}

    def campaign(i=0):
        s = make_valid(i)
        s["schema_version"] = L.SCHEMA_VERSION_CAMPAIGN
        s.update({"generation_id": 0, "parent_snapshot_id": "ckpt_step_0",
                  "freeze_policy": "freeze_below_all", "trainable_window_k": 1,
                  "cost": full_cost(),
                  "saturation_rule_version": "v0", "winner_selection_version": "v0",
                  "predictor_version": "none"})
        return s
    tmp3 = Path(tempfile.mkdtemp()) / "samples.jsonl"
    v2_ok, why_v2 = L.validate(campaign())
    bad_v2 = {k: v for k, v in campaign().items() if k != "freeze_policy"}
    v2_bad_rejected = not L.validate(bad_v2)[0]
    v1_still_ok = L.validate(make_valid())[0]  # v1 must not need campaign keys
    L.append_sample(tmp3, campaign())
    ok_d = v2_ok and v2_bad_rejected and v1_still_ok and len(tmp3.read_text().splitlines()) == 1
    print(f"(D) campaign schema v2 + back-compat: {'PASS' if ok_d else 'FAIL'}"
          f"  (v2_ok={v2_ok} v2_missing_rejected={v2_bad_rejected} v1_ok={v1_still_ok})")

    # (E) nested cost validation: a v2 sample whose cost drops a required key, or
    # carries a bad origin / non-numeric field, is REJECTED (not just "is a dict").
    def cost_variant(**over):
        s = campaign(); s["cost"] = {**full_cost(), **over}; return s
    drop_key = campaign(); drop_key["cost"] = {k: v for k, v in full_cost().items()
                                               if k != "optimizer_state_bytes"}
    drop_budget = campaign(); drop_budget["cost"] = {k: v for k, v in full_cost().items()
                                                     if k != "cost_budget_id"}
    e_cases = [
        ("missing cost key", drop_key),
        ("missing cost_budget_id", drop_budget),
        ("empty cost_budget_id", cost_variant(cost_budget_id="")),
        ("non-str cost_budget_id", cost_variant(cost_budget_id=5)),
        ("bad origin", cost_variant(optimizer_state_origin="guessed")),
        ("non-numeric step_time", cost_variant(step_time="fast")),
        ("param_count not int", cost_variant(trainable_param_count=1.5)),
    ]
    ok_e = all(not L.validate(bad)[0] for _lbl, bad in e_cases)
    # ...and a fully-valid None-bearing cost (CPU: peak_vram None) still passes.
    ok_e = ok_e and L.validate(cost_variant(peak_vram=None))[0]
    print(f"(E) nested cost validation           : {'PASS' if ok_e else 'FAIL'}")

    allok = ok_a and ok_b and ok_c and ok_d and ok_e
    print(f"\nM6 ACCEPTANCE: {'GREEN' if allok else 'RED'}")
    _ = why_v2
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
