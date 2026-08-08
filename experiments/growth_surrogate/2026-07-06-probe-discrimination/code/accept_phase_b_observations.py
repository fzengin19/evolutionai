"""Phase B (richer observations) acceptance -- CPU, no GPU campaign.

Proves the Phase B contracts WITHOUT the 57M reference checkpoint or a GPU:

  A anchor fingerprint binds the plan; one start-index change flips it;
  B base anchor cache is written once and reloaded for the same plan;
  C a fingerprint / base-SHA mismatch is refused, never silently reused;
  D a torn / missing cache recomputes safely (returns None);
  E anchor delta sign (positive == candidate worse), mean, worst, improved fraction;
  F N20 anchor is not_scheduled; N50/N200/N400 accept a measured block;
  G a measured anchor block carries no tensor and is strict-JSON serialisable;
  H raw trajectory series are preserved (+ real-probe gate scalar is recorded);
  H4 N1000-style checkpoint continuation reaches the same state as one run;
  I gradient / optimizer / gate summaries are deterministic, null-safe, finite-only;
  J JSON serialisation refuses NaN/Inf (allow_nan hard guard);
  K N200/N400 audit quota is >= 20% of the deep-label budget;
  L audit membership is drawn outcome-blind and is identical on resume;
  M audit probability + confirmatory/excluded flags are correct;
  N selection reason is typed and horizon-correct;
  O seed fields are distinct -- a missing seed is not filled from the generator seed;
  P registry marks raw series storage_only and identity/selection fields ineligible;
  Q after_n20 / after_n50 feature views cannot see later-horizon telemetry;
  R anchor retention targets are NOT post_integration / forgetting;
  S a legacy v3 row is read-only adapted; the immutable file is untouched;
  T the immutable 455-row dataset SHA-256 is unchanged (start == end);
  U resume: anchor cache round-trips, a row appends durably, audit draw repeats.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path

for _p in (str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import anchor_suite as AS  # noqa: E402
import campaign_schema as CS  # noqa: E402
import feature_registry as FR  # noqa: E402
import log as L  # noqa: E402
import metrics as M  # noqa: E402
import predictor_dataset as PD  # noqa: E402
import promotion_policy as PP  # noqa: E402
from gate_dose import GateDosePolicy  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
IMMUTABLE_DATASET = RESULTS / "autonomous_growth_dataset.jsonl"
SEED0_SHA256 = "aef05748beb4fa15f41305fd2ca3dd35188b6d43b598a52d66e8416d25702cea"


def _check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    return bool(ok)


def _val_payload():
    return {"seed": 0, "seq_len": 256, "batch_size": 8,
            "starts": [[i * 100 + j for j in range(8)] for i in range(40)]}


def _has_no_tensor(obj) -> bool:
    if isinstance(obj, dict):
        return all(_has_no_tensor(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(_has_no_tensor(v) for v in obj)
    return isinstance(obj, (int, float, str, bool)) or obj is None


def _raw_row(cid, N, *, loss_drop=0.02, anchor_obs=None, reason=None, extra=None,
             **enrich):
    row = {
        "N": N, "candidate_id": cid, "architecture_hash": "feedface",
        "candidate_source": "random", "scale": 1, "reference_scale": 10,
        "scale_path_id": "scale_1", "validation_status": "measured",
        "built_param_count": 8_896_146, "arch": {"dim": 192, "n_layers": 7},
        "generator_seed": 7, "crn_seed": 0, "vocab_size": 26112,
        "base_snapshot_id": "ckpt_step_0000000001", "base_ckpt_sha256": "0" * 64,
        "lego_spec": {"name": cid, "layers": [{"attention": "softmax"}],
                      "hyper_ports": [2], "gate_type": "plastic"},
        "generator_metadata": {"generator_version": "1", "depth": 1,
                               "attention_sequence": ["softmax"],
                               "ffn_kind_sequence": ["swiglu"],
                               "norm_sequence": ["pre_rms"],
                               "trainable_param_count": 400_000},
        "features": {"loss_drop_vs_base_last": loss_drop, "late_slope": -0.001,
                     "max_loss_spike": 0.0},
        "cost": {"trainable_param_count": 400_000, "step_time": 1.0},
    }
    row.update(extra or {})
    # Schema-v5 severity split defaults, derived from the (possibly overridden)
    # broken flags so an extra={"broken": {... diverge: True}} stays consistent.
    row.setdefault("broken", dict.fromkeys(M.BROKEN_FLAGS, False))
    row["broken"].setdefault("loss_spike", False)
    hard, quarantined = M.classify_broken(row["broken"])
    row.setdefault("objective_broken", hard or quarantined)
    row.setdefault("hard_broken", hard)
    row.setdefault("quarantined", quarantined)
    row.setdefault("recovery",
                   {"criterion_id": M.RECOVERY_CRITERION_ID, "recovered": None})
    return CS.enrich_row(
        row, selection_policy_id="successive_halving_with_audit_1",
        candidate_pool_size=200, source_quota=140, selection_reason=reason,
        anchor_observation=anchor_obs, **enrich)


def main() -> int:  # noqa: PLR0915
    start_sha = hashlib.sha256(IMMUTABLE_DATASET.read_bytes()).hexdigest()
    checks = []

    # ---- anchor plan + fingerprint (A) ----
    plan = AS.build_anchor_plan(_val_payload(), base_checkpoint_sha256="a" * 64,
                                corpus_id="dev.bin", tokenizer_id="vocab26112")
    p2 = _val_payload()
    p2["starts"][0][0] += 1
    plan2 = AS.build_anchor_plan(p2, base_checkpoint_sha256="a" * 64,
                                 corpus_id="dev.bin", tokenizer_id="vocab26112")
    checks.append(_check(
        "A fingerprint binds plan; one start-index change flips it",
        plan.anchor_batch_count == 8 and plan.fingerprint != plan2.fingerprint
        and AS.build_anchor_plan(_val_payload(), base_checkpoint_sha256="a" * 64,
                                 corpus_id="dev.bin",
                                 tokenizer_id="vocab26112").fingerprint == plan.fingerprint))

    # ---- base cache write-once + reload (B), mismatch refused (C), torn (D) ----
    tmp = Path(tempfile.mkdtemp())
    cache = AS.base_cache_path(tmp, "scale_1", "a" * 64)
    base_losses = [3.0 + 0.01 * i for i in range(8)]
    assert AS.load_base_losses(cache, plan) is None
    AS.store_base_losses_atomic(cache, plan, base_losses)
    reloaded = AS.load_base_losses(cache, plan)
    checks.append(_check("B base cache written once + reloaded for same plan",
                         reloaded == base_losses and cache.exists()))
    mismatch_refused = False
    try:
        AS.load_base_losses(cache, plan2)  # different fingerprint
    except ValueError:
        mismatch_refused = True
    checks.append(_check("C fingerprint / base-SHA mismatch refused", mismatch_refused))
    cache.write_text('{"anchor_fingerprint": "x"', encoding="utf-8")  # torn
    checks.append(_check("D torn/missing cache recomputes safely (None)",
                         AS.load_base_losses(cache, plan) is None))

    # ---- delta sign / mean / worst / improved (E) ----
    cand = [3.1, 2.9, 3.0, 3.2, 3.0, 3.0, 2.8, 3.5]  # base is 3.0..3.07
    base8 = [3.0] * 8
    obs = AS.anchor_observation(plan, base8, cand, horizon=50,
                                evaluated_at_stage="after_n50")
    deltas = [c - b for c, b in zip(cand, base8)]
    checks.append(_check(
        "E delta sign (positive==worse) + mean/worst/improved correct",
        obs["loss_deltas"] == deltas
        and abs(obs["mean_loss_delta"] - sum(deltas) / 8) < 1e-12
        and obs["worst_loss_delta"] == max(deltas)
        and abs(obs["improved_anchor_fraction"] - 0.25) < 1e-12
        and obs["status"] == "measured",
        f"worst={obs['worst_loss_delta']} improved={obs['improved_anchor_fraction']}"))

    # ---- candidate scoring: divergence != infrastructure error (E2) ----
    # finite -> measured list; non-finite -> None (diverged); an exception must
    # PROPAGATE (an OOM/data fault on a clean candidate must stop, not be mislabeled).
    def _prov(row):
        return (row, row)  # batch provider echo; the scorers below ignore x/y

    fin = AS.candidate_anchor_losses(plan, _prov, lambda x, y: 3.0)
    nan_none = AS.candidate_anchor_losses(plan, _prov, lambda x, y: float("nan"))
    infra_raised = False
    try:
        AS.candidate_anchor_losses(
            plan, _prov, lambda x, y: (_ for _ in ()).throw(RuntimeError("simulated OOM")))
    except RuntimeError:
        infra_raised = True
    checks.append(_check(
        "E2 finite->measured; non-finite->None(diverged); infra error PROPAGATES",
        fin == [3.0] * 8 and nan_none is None and infra_raised))

    # ---- N20 not_scheduled vs N50 measured accepted (F) + no tensor / JSON (G) ----
    row_n20 = _raw_row("cand-a", 20, reason=CS.SelectionReason.INITIAL_GENERATION)
    ok20, why20 = CS.validate_row(row_n20)
    row_n50 = _raw_row("cand-a", 50, anchor_obs=obs, reason=CS.SelectionReason.SAFETY_PASS,
                       selected_for_horizon=50, decision_input_horizon=20)
    ok50, why50 = CS.validate_row(row_n50)
    checks.append(_check(
        "F N20 not_scheduled; N50 measured block validates",
        ok20 and row_n20["anchor_observation"]["status"] == "not_scheduled"
        and ok50 and row_n50["anchor_observation"]["status"] == "measured",
        f"why20={why20!r} why50={why50!r}"))
    json_ok = True
    try:
        json.dumps(row_n50["anchor_observation"], allow_nan=False)
    except ValueError:
        json_ok = False
    checks.append(_check("G measured anchor block carries no tensor + JSON-clean",
                         _has_no_tensor(row_n50["anchor_observation"]) and json_ok))

    # ---- raw series preserved + summaries (H part 1) ----
    tel = {
        "crn_base_loss_series": [3.0, 3.0], "crn_grown_loss_series": [3.0, 2.9],
        "crn_delta_series": [0.0, -0.1], "island_grad_rms_series": [0.1, 0.2, 0.15, 0.12],
        "xz_rel_dist_series": [0.5, 0.4, 0.3, 0.2], "gate_value_series": [0.0, 0.3, 0.6, 1.0],
        "optimizer_lr_series": [0.001, 0.002, 0.003, 0.004],
        "cost": {"trainable_param_count": 1_000_000, "step_time": 0.01},
    }
    f1 = M.all_features(tel)
    f2 = M.all_features(dict(tel))
    checks.append(_check(
        "H raw series retained + gradient/optimizer/gate summaries present",
        "gradient_summary" in f1 and "gate_summary" in f1
        and f1["gate_summary"]["final"] == 1.0 and f1 == f2
        and tel["gate_value_series"] == [0.0, 0.3, 0.6, 1.0]))

    # ---- real-probe gate scalar recorded (H2, tiny CPU base -- no checkpoint/GPU) ----
    repo_root = Path(__file__).resolve().parents[4]
    data_bin = repo_root / "data" / "data.bin"
    if not data_bin.exists():
        print("  [SKIP] H2 real-probe gate scalar -- data/data.bin absent")
    else:
        import dataclasses as _dc
        cwd0 = os.getcwd()
        try:
            os.chdir(repo_root)
            import random_legos as RL
            from legos import Candidate
            from probe import probe as _probe
            from evolutionai.config.base_run import BASE_RUN_SPEC
            from evolutionai.orchestration.wiring import build_base_network
            tiny = _dc.replace(BASE_RUN_SPEC, dim=64, n_layers=2, n_heads=1,
                               head_dim=64, ffn_mult=3, factorized_emb_rank=0, seq_len=64)
            cfg = RL.config_for_scale(
                dim=64, depth_range=(1, 1), hyper_port_range=(1, 1), n_base_blocks=2,
                lego_param_min=1_000, lego_param_max=3_000_000, target_candidates=1,
                max_attempts=400, seed=0)
            gen = RL.generate(cfg, base_spec=tiny)
            gc = gen["accepted"][0]
            base = build_base_network(tiny)
            tel_real = _probe(Candidate(gc.candidate_id, "reasonable", gc.spec), base,
                              n_steps=2, spec=tiny, device="cpu", batch_size=2)
            gseries = tel_real["gate_value_series"]
            lrseries = tel_real["optimizer_lr_series"]
            gate_ok = (len(gseries) == 2 and _has_no_tensor(gseries)
                       and all(v is None or (isinstance(v, float) and math.isfinite(v))
                               for v in gseries)
                       and any(isinstance(v, float) for v in gseries)
                       and len(lrseries) == 2)
            checks.append(_check(
                "H2 real probe records finite gate + LR series (tiny CPU base)",
                gate_ok, f"gate={gseries} lr={lrseries}"))
            base_high = build_base_network(tiny)
            tel_high = _probe(
                Candidate(gc.candidate_id, "reasonable", gc.spec), base_high,
                n_steps=2, spec=tiny, device="cpu", batch_size=2,
                gate_policy=GateDosePolicy("gate_0p10", 0.10),
                measure_output_contribution=True,
            )
            high_ok = (
                tel_high.get("gate_policy_id") == "gate_0p10"
                and abs(float(tel_high.get("gate_override")) - 0.10) < 1e-6
                and isinstance(tel_high.get("output_contribution_initial"), dict)
                and isinstance(tel_high.get("output_contribution_final"), dict)
            )
            checks.append(_check(
                "H3 gate override + output contribution measured (tiny CPU base)",
                high_ok,
                f"override={tel_high.get('gate_override')}",
            ))
            import torch

            def _state_equal(left, right):
                return left.keys() == right.keys() and all(
                    torch.equal(left[key], right[key]) for key in left
                )

            source_path = Path(tempfile.mkdtemp()) / "n1000-style-source.pt"
            resumed_path = source_path.with_name("n1000-style-resumed.pt")
            direct_path = source_path.with_name("n1000-style-direct.pt")
            torch.manual_seed(321)
            source_base = build_base_network(tiny)
            tel_source = _probe(
                Candidate(gc.candidate_id, "reasonable", gc.spec), source_base,
                n_steps=2, spec=tiny, device="cpu", batch_size=2,
                checkpoint_path=source_path,
            )
            torch.manual_seed(321)
            resumed_base = build_base_network(tiny)
            tel_resumed = _probe(
                Candidate(gc.candidate_id, "reasonable", gc.spec), resumed_base,
                n_steps=4, spec=tiny, device="cpu", batch_size=2,
                resume_checkpoint_path=source_path,
                checkpoint_path=resumed_path,
            )
            torch.manual_seed(321)
            direct_base = build_base_network(tiny)
            tel_direct = _probe(
                Candidate(gc.candidate_id, "reasonable", gc.spec), direct_base,
                n_steps=4, spec=tiny, device="cpu", batch_size=2,
                checkpoint_path=direct_path,
            )
            resumed_payload = torch.load(resumed_path, map_location="cpu", weights_only=False)
            direct_payload = torch.load(direct_path, map_location="cpu", weights_only=False)
            continuation_ok = (
                tel_source.get("checkpoint_format_version") == 1
                and tel_resumed.get("probe_status") == "continued"
                and tel_resumed.get("continuation_from_step") == 2
                and tel_resumed.get("steps_completed") == 2
                and tel_direct.get("steps_completed") == 4
                and _state_equal(resumed_payload["state_dict"], direct_payload["state_dict"])
            )
            checks.append(_check(
                "H4 resumable probe reaches byte-identical target state",
                continuation_ok,
                f"from={tel_resumed.get('continuation_from_step')} "
                f"completed={tel_resumed.get('steps_completed')}",
            ))
        except Exception as exc:  # noqa: BLE001
            checks.append(_check("H2 real probe records gate scalar", False, repr(exc)))
        finally:
            os.chdir(cwd0)

    # ---- summaries deterministic, null-safe, finite-only (I) ----
    poisoned = [1.0, float("nan"), None, float("inf"), 2.0, 3.0, 4.0, 5.0]
    ss = M.series_summary(poisoned, with_log10_range=True)
    gs = M.gate_summary([None, float("nan"), 0.5, 1.0])
    all_finite = all(v is None or (isinstance(v, (int, float)) and math.isfinite(v))
                     for v in {**ss, **gs}.values())
    checks.append(_check(
        "I summaries null-safe + finite-only + deterministic",
        all_finite and ss["max"] == 5.0 and abs(ss["finite_ratio"] - 5 / 8) < 1e-9
        and M.series_summary(poisoned, with_log10_range=True) == ss))

    # ---- diverge vs dead_gradient separation (I2 regression guard) ----
    # Immediate divergence (loss AND grad non-finite from step 1) must flag diverge
    # but NOT dead_gradient (an exploded grad is not a missing grad); a genuine
    # no-gradient island must flag dead_gradient but NOT diverge.
    thr = M.RuleThresholds()
    inf_tel = {"crn_base_loss_series": [3.0, 3.0],
               "crn_grown_loss_series": [float("inf"), float("inf")],
               "island_grad_rms_series": [float("inf"), float("inf")]}
    nan_tel = {"crn_base_loss_series": [3.0], "crn_grown_loss_series": [float("nan")],
               "island_grad_rms_series": [float("nan")]}
    dead_tel = {"crn_base_loss_series": [3.0, 3.0], "crn_grown_loss_series": [3.0, 3.0],
                "island_grad_rms_series": [None, None]}
    brk_i, fl_i, _ = M.objective_broken(inf_tel, thr)
    brk_n, fl_n, _ = M.objective_broken(nan_tel, thr)
    brk_d, fl_d, _ = M.objective_broken(dead_tel, thr)
    checks.append(_check(
        "I2 diverge vs dead_gradient separated (Inf/NaN->diverge only; no-grad->dead only)",
        brk_i and fl_i["diverge"] and not fl_i["dead_gradient"]
        and brk_n and fl_n["diverge"] and not fl_n["dead_gradient"]
        and brk_d and fl_d["dead_gradient"] and not fl_d["diverge"]))

    # ---- JSON nulls NaN/Inf instead of crashing the append (J) ----
    # A diverged candidate's RAW probe series legitimately carry NaN/Inf (the
    # in-memory diverge signal). The durable write must null them, not abort.
    jpath = Path(tempfile.mkdtemp()) / "x.jsonl"
    L.append_row(jpath, {"probe": {"crn_grown_loss_series": [3.0, float("nan"),
                                                             float("inf")]},
                         "objective_broken": True})
    jtxt = jpath.read_text(encoding="utf-8")
    jrow = json.loads(jtxt)
    checks.append(_check(
        "J durable JSON nulls NaN/Inf (no crash, no NaN token, diverge kept)",
        "NaN" not in jtxt and "Infinity" not in jtxt
        and jrow["probe"]["crn_grown_loss_series"] == [3.0, None, None]
        and jrow["objective_broken"] is True))

    # ---- audit quota + determinism + probability + reason (K, L, M, N) ----
    prev = [{"candidate_id": f"c{i:03d}", "objective_broken": False,
             "features": {"loss_improvement_per_mparam": 1.0 / (i + 1),
                          "improvement_acceleration": 0.0, "island_grad_alive_ratio": 1.0,
                          "max_loss_spike_pct": 0.0},
             "generator_metadata": {"attention_sequence": ["softmax"],
                                    "ffn_kind_sequence": ["swiglu"],
                                    "norm_sequence": ["pre_rms"]}} for i in range(50)]
    def _composite(rows):
        return {r["candidate_id"]: float(r["features"]["loss_improvement_per_mparam"])
                for r in rows}

    def _sig(r):
        md = r["generator_metadata"]
        return (tuple(md["attention_sequence"]), tuple(md["ffn_kind_sequence"]),
                tuple(md["norm_sequence"]))

    # max_per_signature high here so the audit/ranked *quota* is isolated from the
    # per-signature diversity cap (the cap itself is covered by accept_autonomous_loop).
    plan200 = PP.build_promotion_plan(prev, 40, horizon=200, decision_input_horizon=50,
                                      seed=3, composite_fn=_composite, signature_fn=_sig,
                                      max_per_signature=50)
    plan200b = PP.build_promotion_plan(prev, 40, horizon=200, decision_input_horizon=50,
                                       seed=3, composite_fn=_composite, signature_fn=_sig,
                                       max_per_signature=50)
    plan400 = PP.build_promotion_plan(prev, 15, horizon=400, decision_input_horizon=200,
                                      seed=3, composite_fn=_composite, signature_fn=_sig,
                                      max_per_signature=50)
    checks.append(_check(
        "K N200/N400 audit quota >= 20% of budget",
        plan200.audit_quota >= math.ceil(0.20 * 40)
        and plan400.audit_quota >= math.ceil(0.20 * 15)
        and len(plan200.promoted) == 40 and len(plan400.promoted) == 15,
        f"audit200={plan200.audit_quota} audit400={plan400.audit_quota}"))
    checks.append(_check(
        "L audit membership outcome-blind + identical on resume",
        plan200.audit == plan200b.audit and len(plan200.audit) > 0
        and set(plan200.audit).issubset({r["candidate_id"] for r in prev})))
    a_cid = plan200.audit[0]
    r_cid = plan200.ranked[0]
    da, dr = plan200.decisions[a_cid], plan200.decisions[r_cid]
    checks.append(_check(
        "M audit probability + confirmatory/excluded flags",
        da.is_audit and abs(da.selection_probability - len(plan200.audit) / 50) < 1e-12
        and da.selection_reason == "outcome_blind_audit"
        and (not dr.is_audit) and dr.selection_reason == "ranked_promotion"
        and dr.selection_probability is None))
    plan_safety = PP.build_promotion_plan(prev, None, horizon=50, decision_input_horizon=20,
                                          seed=3, composite_fn=_composite, signature_fn=_sig)
    checks.append(_check(
        "N selection reason typed + horizon-correct",
        all(d.selection_reason == "safety_pass" for d in plan_safety.decisions.values())
        and da.decision_input_horizon == 50 and plan400.decisions[plan400.audit[0]]
        .decision_input_horizon == 200))

    # ---- distinct seeds (O) ----
    ctx = row_n50["base_context"]["seed_provenance"]
    checks.append(_check(
        "O seed fields distinct; missing seed not filled from generator seed",
        ctx["generator_seed"]["value"] == 7
        and ctx["base_training_seed"]["value"] is None
        and ctx["base_training_seed"]["availability"] == "unavailable"
        and ctx["fold_assignment_seed"]["availability"] == "not_applicable_at_collection"))

    # ---- registry (P) ----
    raw = FR.FEATURE_BY_NAME["probe.island_grad_rms_series"]
    sel = FR.FEATURE_BY_NAME["selection_context.selection_reason"]
    checks.append(_check(
        "P registry: raw series storage_only + identities ineligible",
        raw.storage_only and not raw.predictor_eligible and not sel.predictor_eligible
        and not FR.predictor_eligible_key("genome__generator_seed")
        and not FR.predictor_eligible_key("base__base_ckpt_sha256")
        and FR.predictor_eligible_key("n50__features__late_slope")))

    # ---- stage leakage (Q) + retention target from anchor ----
    rows_q = [_raw_row("cq", 50, loss_drop=0.01),
              _raw_row("cq", 125, loss_drop=0.02, anchor_obs=obs),
              _raw_row("cq", 400, loss_drop=0.05)]
    ex20 = PD.build_examples(rows_q, feature_stage=CS.ObservationStage.AFTER_N50,
                             target_name="quality_n125_loss_improvement")
    leaked = any(k.startswith(("n125__", "n400__", "n1000__")) for k in
                 (ex20[0].features if ex20 else {}))
    ex_ret = PD.build_examples(rows_q, feature_stage=CS.ObservationStage.AFTER_N50,
                               target_name="retention_n125_anchor_mean_loss_delta")
    checks.append(_check(
        "Q after_n50 view blocks later telemetry; retention label from anchor",
        len(ex20) == 1 and ex20[0].target == 0.02 and not leaked
        and len(ex_ret) == 1 and abs(ex_ret[0].target - obs["mean_loss_delta"]) < 1e-12,
        f"leaked={leaked}"))

    # ---- retention not forgetting (R) ----
    ret = [s for s in CS.TARGET_SPECS if s.group == "retention"]
    checks.append(_check(
        "R retention targets are not post_integration / forgetting",
        len(ret) == 6 and all(s.group != "forgetting" for s in CS.TARGET_SPECS)
        and all(s.label_stage != CS.ObservationStage.POST_INTEGRATION for s in ret)
        and all(s.source_path.startswith("anchor_observation.") for s in ret)
        and not any(s.group == "forgetting" for s in CS.TARGET_SPECS)))

    # ---- legacy v3 read-only + immutable file untouched (S) ----
    legacy = {"dataset_schema_version": 3, "candidate_id": "old", "N": 50}
    adapted = CS.adapt_legacy_row(legacy)
    real_legacy = json.loads(IMMUTABLE_DATASET.read_text(encoding="utf-8").splitlines()[0])
    adapted_real = CS.adapt_legacy_row(real_legacy)
    checks.append(_check(
        "S legacy v3 row read-only adapted; immutable file untouched",
        adapted.get("_legacy_adapted_read_only") is True and "N" in adapted
        and legacy.get("_legacy_adapted_read_only") is None      # input not mutated
        and adapted_real.get("_legacy_schema_version") == real_legacy.get(
            "dataset_schema_version")
        and hashlib.sha256(IMMUTABLE_DATASET.read_bytes()).hexdigest() == start_sha))

    # ---- immutable dataset SHA (T) ----
    checks.append(_check(
        "T immutable 455-row dataset SHA-256 unchanged",
        start_sha == SEED0_SHA256
        and hashlib.sha256(IMMUTABLE_DATASET.read_bytes()).hexdigest() == SEED0_SHA256,
        f"{start_sha[:16]}..."))

    # ---- resume: row append durable + anchor cache round-trip (U) ----
    tmp_ds = Path(tempfile.mkdtemp()) / "sub" / "rows.jsonl"
    L.append_row(tmp_ds, row_n50)
    back = json.loads(tmp_ds.read_text(encoding="utf-8").splitlines()[0])
    cache2 = AS.base_cache_path(Path(tempfile.mkdtemp()), "scale_1", "b" * 64)
    plan_b = AS.build_anchor_plan(_val_payload(), base_checkpoint_sha256="b" * 64,
                                  corpus_id="dev.bin", tokenizer_id="vocab26112")
    AS.store_base_losses_atomic(cache2, plan_b, base_losses)
    checks.append(_check(
        "U resume: row append durable + anchor cache round-trips + audit repeats",
        back["candidate_id"] == "cand-a"
        and AS.load_base_losses(cache2, plan_b) == base_losses
        and plan200.audit == plan200b.audit))

    # ---- P1a: confirmatory audit cohort is EXCLUDED from the fit set (V) ----
    aud_rows = [_raw_row("aud", 50),
                _raw_row("aud", 125, anchor_obs=obs, selected_for_horizon=125,
                         decision_input_horizon=50, confirmatory_cohort_member=True,
                         excluded_from_fit=True,
                         reason=CS.SelectionReason.OUTCOME_BLIND_AUDIT)]
    fit_rows = [_raw_row("keep", 50),
                _raw_row("keep", 125, anchor_obs=obs, selected_for_horizon=125,
                         decision_input_horizon=50)]
    both = aud_rows + fit_rows
    fit_ex = PD.build_examples(both, feature_stage=CS.ObservationStage.AFTER_N50,
                               target_name="retention_n125_anchor_mean_loss_delta",
                               cohort="fit")
    conf_ex = PD.build_examples(both, feature_stage=CS.ObservationStage.AFTER_N50,
                                target_name="retention_n125_anchor_mean_loss_delta",
                                cohort="confirmatory")
    fit_ids = {e.candidate_id for e in fit_ex}
    conf_ids = {e.candidate_id for e in conf_ex}
    checks.append(_check(
        "V confirmatory audit cohort excluded from fit, isolated in confirmatory",
        "aud" not in fit_ids and "keep" in fit_ids
        and conf_ids == {"aud"}))

    # ---- P1b: scheduled horizon must be measured/diverged, never silent skip (W) ----
    div_block = AS.not_measured_diverged_observation(plan, 50, reason="diverged")
    _diverged = {"construct_fail": False, "identity_fail": False,
                 "gate_delta_fail": False, "diverge": True, "dead_gradient": False}
    row_div = _raw_row("dv", 50, anchor_obs=div_block, selected_for_horizon=50,
                       decision_input_horizon=20, extra={"broken": _diverged})
    ok_div, _wd = CS.validate_row(row_div)              # diverged + diverge flag -> ok
    # not_measured_diverged WITHOUT broken.diverge=True must FAIL (label consistency)
    row_div_bad = _raw_row("dvb", 50, anchor_obs=div_block, selected_for_horizon=50,
                           decision_input_horizon=20)
    ok_div_bad, why_db = CS.validate_row(row_div_bad)
    row_ns_real = _raw_row("ns", 50, selected_for_horizon=50, decision_input_horizon=20)
    ok_ns_real, why_ns = CS.validate_row(row_ns_real)           # not_scheduled real -> FAIL
    row_ns_dry = _raw_row("nsd", 50, selected_for_horizon=50, decision_input_horizon=20,
                          extra={"dry_run": True})
    ok_ns_dry, _wy = CS.validate_row(row_ns_dry)               # not_scheduled dry -> ok
    checks.append(_check(
        "W diverged needs broken.diverge; not_scheduled fails real, ok dry",
        ok_div and row_div["anchor_observation"]["status"] == "not_measured_diverged"
        and not ok_div_bad and "diverge" in why_db
        and not ok_ns_real and "not_scheduled" in why_ns and ok_ns_dry,
        f"why_db={why_db!r}"))

    # ---- P2: registry is a real allowlist (default-deny), not a substring block (X) ----
    inj = [_raw_row("inj", 50, extra={"features": {"loss_drop_vs_base_last": 0.01,
                                                   "late_slope": -0.001,
                                                   "secret_unregistered": 42}}),
           _raw_row("inj", 125, anchor_obs=obs, selected_for_horizon=125,
                    decision_input_horizon=50)]
    inj_ex = PD.build_examples(inj, feature_stage=CS.ObservationStage.AFTER_N50,
                               target_name="retention_n125_anchor_mean_loss_delta",
                               cohort="all")
    inj_keys = set(inj_ex[0].features) if inj_ex else set()
    checks.append(_check(
        "X registry allowlist admits registered leaves, denies unregistered/identity",
        FR.allowed_flat_key("n50__features__late_slope")
        and FR.allowed_flat_key("n50__features__gradient_summary__median")
        and FR.allowed_flat_key("base__fixed_base_val_loss__value")
        and FR.allowed_flat_key("genome__depth") and FR.allowed_flat_key("base__scale")
        and FR.allowed_flat_key("genome__layers__0__attention")       # narrow list pattern
        # a NEW scalar under a REGISTERED container must be DENIED (the reviewer's cases)
        and not FR.allowed_flat_key("n50__features__gradient_summary__secret_unregistered")
        and not FR.allowed_flat_key("base__fixed_base_val_loss__secret_unregistered")
        and not FR.allowed_flat_key("genome__layers__0__secret_subfield")
        and not FR.allowed_flat_key("n50__features__secret_unregistered")
        and not FR.allowed_flat_key("genome__architecture_hash")
        and not FR.allowed_flat_key("base__seed_provenance__generator_seed__value")
        and any("late_slope" in k for k in inj_keys)
        and not any("secret_unregistered" in k for k in inj_keys)))

    ok = all(checks)
    print(f"\nPHASE B OBSERVATIONS: {'GREEN' if ok else 'RED'} ({sum(checks)}/{len(checks)})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
