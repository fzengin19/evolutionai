"""Data-factory contract acceptance.

Proves the infrastructure needed before scale-1 collection:

  (A) the target registry is typed, unique, and contains the declared 20 targets
      (7 quality, 6 probe-time retention, 4 stability, 3 cost);
  (B) stage-specific feature views cannot see later probe horizons;
  (C) promotion counts scale from the historical 200 -> 40 -> 15 ladder;
  (D) rich campaign rows are structurally validated before durable append;
  (E) a real collection run requires an explicit calibrated threshold artifact
      that is provenance-bound to the selected base and calibration telemetry;
  (F) the frozen reference checkpoint is resolved by fingerprint after relocation;
  (G) the command entry point is plan-only unless execution is explicit.
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

for _p in (str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import autonomous_data_loop as ADL  # noqa: E402
import campaign_schema as CS  # noqa: E402
import metrics as M  # noqa: E402
import predictor_dataset as PD  # noqa: E402
import reference_assets as RA  # noqa: E402
import scale_profile as SPR  # noqa: E402


def _row(candidate_id: str, n_steps: int, loss_drop: float) -> dict:
    tier = {50: 0, 125: 1, 400: 2, 1000: 3}[n_steps]
    row = {
        "git_sha": "abc1234",
        "base_snapshot_id": "ckpt_step_0000000001",
        "base_ckpt_path": "runs/base/scale_1/checkpoints/ckpt_step_0000000001.pt",
        "base_ckpt_sha256": "0" * 64,
        "base_tokens": 123,
        "base_step": 1,
        "corpus_id": "data.bin",
        "sampler_seed": 42,
        "batch_plan": {"micro_batch": 4, "accum": 1, "seq_len": 256},
        "optimizer": {"name": "sf_normuon", "lr": 0.01},
        "precision": "bf16",
        "device": "cuda",
        "crn_seed": 0,
        **SPR.resolve_scale(1).metadata_fields(island_params=400_000),
        "candidate_id": candidate_id,
        "architecture_hash": "feedface",
        "candidate_source": "random",
        "generator_seed": 7,
        "generation_id": 0,
        "tier": tier,
        "N": n_steps,
        "lego_spec": {
            "name": candidate_id,
            "layers": [{
                "position": "rope",
                "attention": "softmax",
                "ffn": "swiglu",
                "norm": "pre_rms",
                "cross": "none",
                "ffn_hidden_mult": 3.0,
            }],
            "hyper_ports": [2],
            "gate_type": "plastic",
        },
        "generator_metadata": {
            "generator_version": "1",
            "depth": 1,
            "attention_sequence": ["softmax"],
            "position_sequence": ["rope"],
            "ffn_kind_sequence": ["swiglu"],
            "ffn_hidden_mult_sequence": [3.0],
            "norm_sequence": ["pre_rms"],
            "hyper_ports": [2],
            "trainable_param_count": 400_000,
        },
        "probe": {
            "steps": n_steps,
            "base_loss": 3.0,
            "crn_grown_loss_series": [3.0 - loss_drop],
            "island_layer_grad_rms_series": [[1e-4]],
            "crn_delta_series": [-loss_drop],
            "cost": {
                "trainable_param_count": 400_000,
                "step_time": 1.0,
                "peak_vram": 2.0,
                "optimizer_state_bytes": 6_400_000,
            },
        },
        "features": {
            "loss_drop_vs_base_last": loss_drop,
            "loss_drop_vs_base_last_window": loss_drop * 0.8,
            "late_slope": -loss_drop / max(n_steps, 1),
            "max_loss_spike": 0.0,
            "time_to_recover_attached": 0,
            "dead_gradient": False,
        },
        "cost": {
            "trainable_param_count": 400_000,
            "step_time": 1.0,
            "peak_vram": 2.0,
            "optimizer_state_bytes": 6_400_000,
        },
        "broken": {
            "construct_fail": False,
            "identity_fail": False,
            "gate_delta_fail": False,
            "diverge": False,
            "dead_gradient": False,
            "loss_spike": False,
        },
        "objective_broken": False,
        "hard_broken": False,
        "quarantined": False,
        "recovery": {"criterion_id": M.RECOVERY_CRITERION_ID, "recovered": None},
        "outcome": "probed",
        "promoted_to_next_tier": None,
        "promotion_reason": None,
        # Synthetic schema fixture (no anchor infra): mark dry_run so a scheduled
        # horizon may carry a not_scheduled anchor block (a real collection may not).
        "dry_run": True,
    }
    return CS.enrich_row(
        row,
        selection_policy_id="coverage_bootstrap",
        candidate_pool_size=200,
        source_quota=140,
    )


def main() -> int:
    # (A) Target registry -------------------------------------------------------------
    names = [spec.name for spec in CS.TARGET_SPECS]
    retention = [s for s in CS.TARGET_SPECS if s.group == "retention"]
    n1000 = CS.TARGET_BY_NAME.get("quality_n1000_loss_improvement")
    ok_a = (
        len(names) == 20
        and len(names) == len(set(names))
        and all(spec.label_stage > spec.earliest_feature_stage for spec in CS.TARGET_SPECS)
        and {spec.group for spec in CS.TARGET_SPECS}
        == {"quality", "retention", "stability", "cost"}
        # probe-time retention targets are NOT post_integration / forgetting
        and len(retention) == 6
        and all(s.label_stage != CS.ObservationStage.POST_INTEGRATION for s in retention)
        and n1000 is not None
        and n1000.earliest_feature_stage == CS.ObservationStage.AFTER_N400
        and n1000.label_stage == CS.ObservationStage.AFTER_N1000
        and n1000.horizon == 1000
        and n1000.source_path == "features.loss_drop_vs_base_last_window"
        and n1000.higher_is_better is True
        and bool(json.dumps(CS.target_registry_dicts()))
    )
    print(f"(A) typed 20-target registry + N1000 target: {'PASS' if ok_a else 'FAIL'}")

    # (B) Stage leakage ---------------------------------------------------------------
    rows = [_row("cand-a", 50, 0.01), _row("cand-a", 125, 0.02),
            _row("cand-a", 400, 0.05)]
    examples = PD.build_examples(
        rows,
        feature_stage=CS.ObservationStage.AFTER_N50,
        target_name="quality_n125_loss_improvement",
    )
    keys = set(examples[0].features) if examples else set()
    leaked = any(k.startswith(("n125__", "n400__", "n1000__")) for k in keys)
    ok_b = len(examples) == 1 and examples[0].target == 0.02 and not leaked
    print(f"(B) stage view blocks future telemetry    : {'PASS' if ok_b else 'FAIL'}"
          f"  (features={len(keys)}, leaked={leaked})")

    # (B2) N1000 target is sourced from the final-window label while the input
    # view stops at N400. This is the contract used by the confirmation track.
    rows_n1000 = [_row("cand-n1000", 400, 0.05),
                  _row("cand-n1000", 1000, 0.08)]
    examples_n1000 = PD.build_examples(
        rows_n1000,
        feature_stage=CS.ObservationStage.AFTER_N400,
        target_name="quality_n1000_loss_improvement",
    )
    keys_n1000 = set(examples_n1000[0].features) if examples_n1000 else set()
    leaked_n1000 = any(k.startswith("n1000__") for k in keys_n1000)
    ok_b2 = (len(examples_n1000) == 1
             and examples_n1000[0].target == 0.064
             and not leaked_n1000)
    print(f"(B2) N400 view -> N1000 final-window target: {'PASS' if ok_b2 else 'FAIL'}"
          f"  (features={len(keys_n1000)}, leaked={leaked_n1000})")

    # (C) Promotion scaling (LADDER-2 strata totals) ------------------------------------
    p200 = CS.promotion_counts(200)
    p1000 = CS.promotion_counts(1_000)
    s500 = CS.strata_counts(500)
    ok_c = (p200 == {0: None, 1: 80, 2: 16, 3: 3}
            and p1000 == {0: None, 1: 400, 2: 80, 3: 3}
            and s500 == {1: {"top": 120, "random": 50, "bottom": 30},
                         2: {"top": 20, "random": 10, "bottom": 10},
                         3: {"top": 1, "random": 1, "bottom": 1}})
    print(f"(C) proportional deep-label quotas        : {'PASS' if ok_c else 'FAIL'}"
          f"  (200={p200}, 1000={p1000})")

    # (D) Rich row validation ---------------------------------------------------------
    good = _row("cand-b", 50, 0.02)
    ok_good, _ = CS.validate_row(good)
    bad = json.loads(json.dumps(good))
    del bad["selection_context"]["selection_policy_id"]
    ok_bad, why_bad = CS.validate_row(bad)
    ok_d = ok_good and not ok_bad and "selection_policy_id" in why_bad
    print(f"(D) rich row schema gate                  : {'PASS' if ok_d else 'FAIL'}"
          f"  (bad_reason={why_bad!r})")

    # (E) Threshold source ------------------------------------------------------------
    refused = False
    try:
        ADL.resolve_thresholds(
            dry_run=False,
            thresholds_path=None,
            scale_profile=SPR.resolve_scale(1),
        )
    except ValueError:
        refused = True
    threshold_dir = Path(tempfile.mkdtemp())
    threshold_path = threshold_dir / "thresholds.json"
    threshold_path.write_text(json.dumps({
        "version": "scale_1-calibration-N50",
        "gate_delta_eps": 1e-3,
        "diverge_margin": 0.05,
        "spike_bound": 1.0,
        "dead_grad_floor": 1e-9,
        "slope_min_effect": 1e-3,
    }), encoding="utf-8")
    loaded = ADL.resolve_thresholds(
        dry_run=False,
        thresholds_path=threshold_path,
        scale_profile=SPR.resolve_scale(1),
    )
    telemetry_path = threshold_dir / "calibration.jsonl"
    telemetry_path.write_text('{"candidate_name":"x"}\n', encoding="utf-8")
    checkpoint_sha = "a" * 64
    qualified_path = threshold_dir / "qualified_thresholds.json"
    qualified_path.write_text(json.dumps({
        "version": "scale_1-calibration-N50",
        "calibration": {
            "schema_version": ADL.CALIBRATION_SCHEMA_VERSION,
            "qualified": True,
            "scale_path_id": "scale_1",
            "base_ckpt_sha256": checkpoint_sha,
            "telemetry_path": str(telemetry_path),
            "telemetry_sha256": hashlib.sha256(telemetry_path.read_bytes()).hexdigest(),
        },
    }), encoding="utf-8")
    provenance_ok = True
    try:
        ADL._validate_threshold_provenance(
            qualified_path, SPR.resolve_scale(1), checkpoint_sha)
    except ValueError:
        provenance_ok = False
    rejected_stale = False
    try:
        ADL._validate_threshold_provenance(
            threshold_path, SPR.resolve_scale(1), checkpoint_sha)
    except ValueError:
        rejected_stale = True
    ok_e = (refused and loaded.version == "scale_1-calibration-N50"
            and provenance_ok and rejected_stale)
    print(f"(E) calibrated thresholds required        : {'PASS' if ok_e else 'FAIL'}"
          f"  (bound={provenance_ok}, stale_rejected={rejected_stale})")

    # (F) Relocated reference asset ---------------------------------------------------
    root = Path(tempfile.mkdtemp())
    moved = root / "runs/base/reference-backup/checkpoints/ckpt.pt"
    moved.parent.mkdir(parents=True)
    moved.write_bytes(b"immutable-reference")
    digest = hashlib.sha256(moved.read_bytes()).hexdigest()
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({
        "reference_checkpoints": {
            "ckpt.pt": {
                "path": "runs/base/main/checkpoints/ckpt.pt",
                "size_bytes": moved.stat().st_size,
                "sha256": digest,
            }
        }
    }), encoding="utf-8")
    resolved = RA.resolve_reference_checkpoint(
        manifest_path=manifest,
        repo_root=root,
        checkpoint_name="ckpt.pt",
    )
    ok_f = resolved == moved
    print(f"(F) fingerprinted reference relocation    : {'PASS' if ok_f else 'FAIL'}"
          f"  ({resolved})")

    ok_g = ADL.main(["--scale", "1", "--target-candidates", "500"]) == 0
    print(f"(G) command defaults to plan-only          : {'PASS' if ok_g else 'FAIL'}")

    all_ok = ok_a and ok_b and ok_c and ok_d and ok_e and ok_f and ok_g
    print(f"\nDATA FACTORY CONTRACTS: {'GREEN' if all_ok else 'RED'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
