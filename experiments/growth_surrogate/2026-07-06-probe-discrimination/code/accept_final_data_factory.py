"""Acceptance checks for the final growth-predictor data-factory contract.

This is a CPU-only, read-only acceptance lane.  It checks the exact target
frontiers, the canonical ladder, robust train-only scaling, and the
fit/confirmatory disposition split on a small synthetic fixture.  It does not
rewrite a dataset or run a probe.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

for _p in (str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import campaign_schema as CS  # noqa: E402
import autonomous_data_loop as AD  # noqa: E402
import final_data_factory_audit as FA  # noqa: E402
import predictor_dataset as PD  # noqa: E402


def _check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    return ok


def _row(candidate_id: str, horizon: int, *, confirmatory: bool = False,
         value: float = 0.1, family: str = "base-a") -> dict:
    tiers = {50: 0, 125: 1, 400: 2, 1000: 3}
    row = {
        "candidate_id": candidate_id,
        "N": horizon,
        "tier": tiers[horizon],
        "dataset_schema_version": CS.DATASET_SCHEMA_VERSION,
        "selection_context": {
            "source": "acceptance",
            "excluded_from_fit": confirmatory,
            "confirmatory_cohort_member": confirmatory,
            "selection_reason": "outcome_blind_audit" if confirmatory else "initial_generation",
            "selection_policy_id": "acceptance",
            "candidate_pool_size": 20,
            "eligible_pool_size": 20,
            "source_quota": 20,
            "audit_quota": 0,
            "selection_probability": None,
            "probability_origin": "unavailable",
            "predictor_bundle_id": None,
            "predicted_rank": None,
            "prediction_uncertainty": None,
            "selected_for_horizon": horizon,
            "decision_input_horizon": None,
            "decision_id": f"{candidate_id}:h{horizon}",
        },
        "base_ckpt_sha256": family + "-sha",
        "corpus_id": "corpus-a",
        "git_sha": "git-a",
        "scale": 1,
        "scale_path_id": "scale_1",
        "generator_seed": 7,
        "candidate_genome": {
            "architecture_hash": f"arch-{candidate_id}",
            "layers": ["attention"],
            "depth": 2,
            "lego_param_frac": 0.1,
        },
        "base_context": {"scale": 1, "base_param_count": 8_896_146},
        "features": {
            "loss_drop_vs_base_last": value,
            "loss_drop_vs_base_last_window": value * 0.8,
            "max_loss_spike": 0.001,
            "late_slope": -0.01,
            "cost_step_time": 1.0,
        },
        "cost": {"step_time": 1.0},
        "broken": {
            "construct_fail": False,
            "identity_fail": False,
            "gate_delta_fail": False,
            "diverge": False,
            "dead_gradient": False,
            "loss_spike": False,
        },
        "observation_context": {
            "stage_value": horizon,
            "stage": f"after_n{horizon}",
        },
        "anchor_observation": {
            "anchor_plan_id": "acceptance-anchor",
            "anchor_plan_version": "1",
            "anchor_fingerprint": "anchor-sha",
            "base_checkpoint_sha256": family + "-sha",
            "horizon": horizon,
            "status": "measured",
            "n_anchors": 1,
            "base_losses": [1.0],
            "candidate_losses": [1.0 + value],
            "loss_deltas": [value],
            "mean_loss_delta": value,
            "worst_loss_delta": value,
            "improved_anchor_fraction": 0.0,
            "measurement_origin": "acceptance",
            "evaluated_at_stage": horizon,
        },
        "hard_broken": False,
        "quarantined": False,
        "objective_broken": False,
        "recovery": {"criterion_id": "acceptance", "recovered": True},
    }
    return row


def main() -> int:
    checks: list[bool] = []

    checks.append(_check(
        "A canonical ladder is scale-invariant",
        FA.CANONICAL_LADDER == (50, 125, 400, 1000)
        and FA.EARLY_SUMMARY_HORIZON == 50
        and tuple(FA.SPR.PROBE_LADDER_RULE.value) == FA.CANONICAL_LADDER,
        f"ladder={FA.CANONICAL_LADDER}"))

    expected = {
        "quality_n400_loss_improvement": (CS.ObservationStage.AFTER_N50,
                                           CS.ObservationStage.AFTER_N400),
        "retention_n400_anchor_mean_loss_delta": (CS.ObservationStage.AFTER_N125,
                                                   CS.ObservationStage.AFTER_N400),
        "stability_n50_max_loss_spike": (CS.ObservationStage.PROPOSAL,
                                          CS.ObservationStage.AFTER_N50),
        "cost_n50_step_time": (CS.ObservationStage.PROPOSAL,
                                CS.ObservationStage.AFTER_N50),
    }
    checks.append(_check(
        "B exact four target frontiers are registry-bound",
        FA.primary_target_frontiers() == expected,
        f"frontiers={FA.primary_target_frontiers()}"))

    # A 20-row synthetic frontier fixture catches same-window labels and future
    # telemetry being admitted to a feature view.
    rows = []
    for i in range(10):
        rows.extend([
            _row(f"c{i}", 50, value=0.01 + i * 0.001),
            _row(f"c{i}", 125, value=0.02 + i * 0.001),
            _row(f"c{i}", 400, value=0.04 + i * 0.001),
        ])
    rows.extend([_row(f"a{i}", 400, confirmatory=True, value=0.05 + i * 0.001)
                 for i in range(10)])
    examples = PD.build_examples(
        rows,
        feature_stage=CS.ObservationStage.AFTER_N50,
        target_name="quality_n400_loss_improvement",
        cohort="fit",
    )
    keys = set(examples[0].features) if examples else set()
    checks.append(_check(
        "C frontier blocks later horizons and confirmatory rows",
        len(examples) == 10
        and not any(k.startswith(("n125__", "n400__", "n1000__")) for k in keys),
        f"examples={len(examples)} features={len(keys)}"))

    train = [1.0, 1.1, 0.9, 1.05]
    held_out = [100.0]
    state = FA.fit_robust_scaler(train)
    transformed = FA.apply_robust_scaler(held_out, state)
    checks.append(_check(
        "D robust scaler is fit on training values only",
        state.median < 2.0 and state.mad > 0.0 and transformed[0] > 50.0,
        f"median={state.median:.3f} mad={state.mad:.3f}"))

    dispositions = FA.disposition_counts(rows)
    checks.append(_check(
        "E confirmatory disposition is non-fit",
        dispositions["fit_eligible"] == 30
        and dispositions["external_audit_eligible"] == 10,
        f"dispositions={dispositions}"))

    quarantine_fixture = [
        {"candidate_id": "clean", "objective_broken": False,
         "quarantined": False, "features": {}, "generator_metadata": {}},
        {"candidate_id": "shock", "objective_broken": True,
         "quarantined": True, "features": {}, "generator_metadata": {}},
    ]
    final_plan = AD.promotion_plan_for(
        1, order=[], rows_by_tier={0: quarantine_fixture},
        ladder=((0, 50), (1, 125)), promote_k={0: None, 1: 3}, seed=0,
        strata_by_tier={1: {"top": 1, "random": 1, "bottom": 1}},
        birth_ids=(), rescue_enabled=False)
    checks.append(_check(
        "F final campaign disables additive rescue budget",
        not final_plan.rescue and final_plan.rescue_quota == 0,
        f"promoted={final_plan.promoted}"))

    with tempfile.TemporaryDirectory() as tmp:
        complete_path = Path(tmp) / "complete.json"
        complete_path.write_text(json.dumps({
            "stopped_early": False,
            "ladder": [[0, 50], [1, 125]],
            "rows_per_tier": {"0": 20, "1": 4},
        }))
        partial_path = Path(tmp) / "partial.json"
        partial_path.write_text(json.dumps({
            "stopped_early": True,
            "ladder": [[0, 50], [1, 125]],
            "rows_per_tier": {"0": 20},
        }))
        checks.append(_check(
            "G auto mode advances past complete manifests",
            AD._generation_complete(complete_path)
            and not AD._generation_complete(partial_path),
            "complete is preserved; partial is resumable"))

    ok = all(checks)
    print(f"\n{'FINAL DATA FACTORY: GREEN' if ok else 'FINAL DATA FACTORY: FAILURES'} "
          f"({sum(checks)}/{len(checks)})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
