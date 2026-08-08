"""Autonomous-loop acceptance.

  (A) select_promotions: excludes objective-broken, honours top-k + the
      per-signature diversity cap;
  (B) promotion is COST-NORMALIZED: ranked by per-mparam improvement, not raw
      loss (a cheap-efficient candidate outranks an expensive one);
  (C) REAL loop (CPU, tiny): a resume re-run adds ZERO rows (keyed by
      candidate_id/tier/N), and each sample carries candidate_id + features + cost
      + generator_metadata;
  (D) POWER-LOSS: an uncaught crash on the 2nd candidate leaves the 1st candidate
      already DURABLE on disk (the buffer-then-flush writer left 0 -> this test
      fails on the old code, passes on the immediate-append writer), and a restart
      completes to the full row set with NO duplicate (cid,tier,N) keys;
  (E) a torn trailing line (a partial write from a crash mid-append) is dropped on
      resume instead of raising;
  (F) MULTI-TIER crash: a crash mid-tier-1 (the overnight's representative failure)
      leaves tier-0 fully durable, and resume recomputes tier-1 eligibility from the
      complete tier-0 rows and completes both tiers with no dup + intact promotions.

Bounded by construction: C-F test the WRITER / RESUME / CRASH logic, so the probe
is mocked with canned clean telemetry (the real probe is covered by accept_m4).
This keeps the whole suite to a few seconds instead of loading the 57M base ~24x.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

for _p in (str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import autonomous_data_loop as A  # noqa: E402
from phase1_gonogo import RESULTS  # noqa: E402


def _row(cid, broken, per_mparam, accel=0.0, alive=1.0, spike=0.0, sig=("softmax",)):
    return {"candidate_id": cid, "objective_broken": broken,
            "features": {"loss_improvement_per_mparam": per_mparam,
                         "improvement_acceleration": accel,
                         "island_grad_alive_ratio": alive,
                         "max_loss_spike_pct": spike},
            "generator_metadata": {"attention_sequence": list(sig),
                                   "ffn_kind_sequence": ["swiglu"],
                                   "norm_sequence": ["pre_rms"]}}


def main() -> int:
    # Defensive hygiene: these sub-tests reuse fixed temp filenames in the shared
    # results/ dir, so a PREVIOUS interrupted run (e.g. killed mid-tier) can leave a
    # `_accept_*` orphan that perturbs this run's resume logic. Sweep them first so a
    # crash in one run never causes a false RED in the next.
    for stale in RESULTS.glob("_accept_*"):
        stale.unlink(missing_ok=True)

    # (A) safety filter + top-k + diversity cap
    rows = [
        _row("broken1", True, 9.0),                       # excluded (broken)
        _row("a", False, 5.0, sig=("softmax",)),
        _row("b", False, 4.0, sig=("softmax",)),
        _row("c", False, 3.0, sig=("softmax",)),          # 3rd same-sig -> capped out
        _row("d", False, 2.0, sig=("mamba2",)),
    ]
    promoted = A.select_promotions(rows, k=4, max_per_signature=2)
    ok_a = ("broken1" not in promoted and len(promoted) <= 4
            and promoted.count("a") == 1
            and sum(1 for x in promoted if x in ("a", "b", "c")) <= 2   # cap
            and "d" in promoted)
    print(f"(A) safety filter + top-k + diversity cap : {'PASS' if ok_a else 'FAIL'}"
          f"  (promoted={promoted})")

    # (B) cost-normalized: high per-mparam beats low per-mparam
    b_rows = [_row("cheap_efficient", False, 0.50, sig=("softmax",)),
              _row("expensive_weak", False, 0.05, sig=("mamba",))]
    sc = A.composite_scores(b_rows)
    ok_b = sc["cheap_efficient"] > sc["expensive_weak"]
    print(f"(B) cost-normalized ranking          : {'PASS' if ok_b else 'FAIL'}")

    # -------- durability tests (C-F) --------
    # These test the WRITER / RESUME / CRASH logic, not the probe. Loading the real
    # 57M base ~24x made this unbounded (>180s); the probe is already covered by
    # accept_m4. So mock _evaluate with CANNED clean telemetry and _sha256 with a
    # constant -> the loop still exercises append/resume/promotion end-to-end but
    # runs in seconds. Restored at the end.
    real_eval_orig, real_sha_orig = A._evaluate, A._sha256

    def _canned_evaluate(cand, ckpt, N, spec, device, batch, **_kwargs):
        tel = {"construct_error": None, "identity_pass": True, "gate_delta": 1e-6,
               "steps": N, "crn_seed": 0, "base_loss": 3.0, "attached_loss": 3.0,
               "attached_loss_source": "canned",
               "crn_base_loss_series": [3.0, 3.0], "crn_grown_loss_series": [3.0, 2.99],
               "crn_delta_series": [0.0, 0.01], "island_grad_rms_series": [0.1, 0.1],
               "island_layer_grad_rms_series": [[0.1], [0.1]],
               "cost": {"trainable_param_count": 1_000_000, "step_time": 0.01}}
        return tel, {"consumed_tokens": 1000, "step": 10}

    A._evaluate = _canned_evaluate
    A._sha256 = lambda *a, **k: "canned_sha256"

    # (C) REAL loop resume-safe (CPU, tiny)
    out_name = "_accept_loop_dataset.jsonl"
    man_name = "_accept_loop_manifest.json"
    (RESULTS / out_name).unlink(missing_ok=True)
    (RESULTS / man_name).unlink(missing_ok=True)
    kw = dict(target_candidates=2, max_attempts=60, seed=3, ladder=((0, 2),),
              device="cpu", out_name=out_name, manifest_name=man_name, dry_run=True)
    A.run(**kw)
    n1 = len((RESULTS / out_name).read_text().splitlines())
    A.run(**kw)   # resume: must add nothing
    n2 = len((RESULTS / out_name).read_text().splitlines())
    sample = json.loads((RESULTS / out_name).read_text().splitlines()[0])
    has_fields = all(k in sample for k in
                     ("candidate_id", "features", "cost", "generator_metadata",
                      "tier", "N", "architecture_hash", "promoted_to_next_tier"))
    ok_c = n1 > 0 and n1 == n2 and has_fields
    print(f"(C) real loop resume-safe + fields   : {'PASS' if ok_c else 'FAIL'}"
          f"  (rows run1={n1} run2={n2}, fields={has_fields})")
    # Rich scale metadata (item 3): every sample carries the full resolved block, and
    # the profile-declared island_warmup agrees with the optimizer-actual provenance.
    scale_ok = (all(k in sample for k in
                    ("scale", "reference_scale", "validation_status", "scale_path_id",
                     "target_param_count", "built_param_count",
                     "built_param_scale_vs_reference", "arch", "cost_budget_id",
                     "island_warmup", "rule_ids", "lego_budget_intended",
                     "lego_param_frac"))
                and sample["scale"] == 10 and sample["arch"]["dim"] == 448
                and sample["island_warmup"] == sample["island_optimizer_warmup"])
    print(f"    rich scale metadata + warmup match : {'PASS' if scale_ok else 'FAIL'}")
    ok_c = ok_c and scale_ok
    full_keys = {(json.loads(l)["candidate_id"], json.loads(l)["tier"], json.loads(l)["N"])
                 for l in (RESULTS / out_name).read_text().splitlines()}
    (RESULTS / out_name).unlink(missing_ok=True)
    (RESULTS / man_name).unlink(missing_ok=True)

    # (D) POWER-LOSS: crash on the 2nd candidate; the 1st must already be durable.
    d_out = "_accept_crash_dataset.jsonl"
    d_man = "_accept_crash_manifest.json"
    (RESULTS / d_out).unlink(missing_ok=True)
    (RESULTS / d_man).unlink(missing_ok=True)
    dkw = dict(target_candidates=2, max_attempts=60, seed=3, ladder=((0, 2),),
               device="cpu", out_name=d_out, manifest_name=d_man, dry_run=True)
    real_eval = A._evaluate
    calls = {"n": 0}

    def _crash_on_2nd(*a, **k):
        calls["n"] += 1
        if calls["n"] >= 2:
            raise RuntimeError("simulated power loss mid-tier")
        return real_eval(*a, **k)

    A._evaluate = _crash_on_2nd   # experiment patches experiment (evolutionai untouched)
    crashed = False
    try:
        A.run(**dkw)
    except RuntimeError:
        crashed = True
    finally:
        A._evaluate = real_eval
    durable_after_crash = len((RESULTS / d_out).read_text().splitlines()) \
        if (RESULTS / d_out).exists() else 0
    # Resume from the partial file -> must complete without duplicating the 1st row.
    A.run(**dkw)
    resumed_lines = (RESULTS / d_out).read_text().splitlines()
    resumed_keys = [(json.loads(l)["candidate_id"], json.loads(l)["tier"],
                     json.loads(l)["N"]) for l in resumed_lines]
    no_dups = len(resumed_keys) == len(set(resumed_keys))
    completed = set(resumed_keys) == full_keys
    ok_d = crashed and durable_after_crash == 1 and no_dups and completed
    print(f"(D) power-loss durable + resume no-dup: {'PASS' if ok_d else 'FAIL'}"
          f"  (durable_after_crash={durable_after_crash}, dups={not no_dups}, "
          f"completed={completed})")

    # (E) torn trailing line is dropped on resume (not a crash).
    with (RESULTS / d_out).open("a", encoding="utf-8") as fh:
        fh.write('{"candidate_id": "torn", "tier": 0, "N": 2, ')  # no newline, truncated
    try:
        done_e, _, _ = A._read_dataset(RESULTS / d_out)
        torn_ok = ("torn", 0, 2) not in done_e and len(done_e) == len(full_keys)
    except Exception:  # noqa: BLE001 -- any raise here is the failure we guard against
        torn_ok = False
    print(f"(E) torn trailing line tolerated     : {'PASS' if torn_ok else 'FAIL'}")
    (RESULTS / d_out).unlink(missing_ok=True)
    (RESULTS / d_man).unlink(missing_ok=True)

    # (F) MULTI-TIER crash: the overnight is 4 tiers; the representative failure is
    # a crash MID-tier-1, where resume must recompute tier-1 eligibility from the
    # COMPLETE tier-0 rows on disk. Crash on the 3rd _evaluate (the 1st tier-1
    # candidate) -> tier-0 fully durable (2 rows), tier-1 in flight. Resume must
    # complete BOTH tiers with no dup and the manifest's tier-0 promotions intact.
    m_out, m_man = "_accept_multitier_dataset.jsonl", "_accept_multitier_manifest.json"
    (RESULTS / m_out).unlink(missing_ok=True)
    (RESULTS / m_man).unlink(missing_ok=True)
    mkw = dict(target_candidates=2, max_attempts=60, seed=3, ladder=((0, 2), (1, 2)),
               device="cpu", out_name=m_out, manifest_name=m_man, dry_run=True)
    mcalls = {"n": 0}

    def _crash_mid_tier1(*a, **k):
        mcalls["n"] += 1
        if mcalls["n"] == 3:   # 1st tier-1 candidate (tier-0's 2 already durable)
            raise RuntimeError("simulated power loss mid-tier-1")
        return real_eval(*a, **k)

    A._evaluate = _crash_mid_tier1
    m_crashed = False
    try:
        A.run(**mkw)
    except RuntimeError:
        m_crashed = True
    finally:
        A._evaluate = real_eval
    durable_mid = len((RESULTS / m_out).read_text().splitlines())
    A.run(**mkw)   # resume: finishes tier-1 from the complete tier-0 rows
    m_lines = (RESULTS / m_out).read_text().splitlines()
    m_keys = [(json.loads(l)["candidate_id"], json.loads(l)["tier"], json.loads(l)["N"])
              for l in m_lines]
    man = json.loads((RESULTS / m_man).read_text())
    t0_rows = [k for k in m_keys if k[1] == 0]
    t1_rows = [k for k in m_keys if k[1] == 1]
    ok_f = (m_crashed and durable_mid == 2                     # tier-0 durable at crash
            and len(m_keys) == len(set(m_keys))               # no dups across tiers
            and len(t0_rows) == 2 and len(t1_rows) == 2       # both tiers completed
            and len(man["promotions_per_tier"]["0"]) == 2)    # manifest promotions intact
    print(f"(F) multi-tier crash resume          : {'PASS' if ok_f else 'FAIL'}"
          f"  (durable_mid={durable_mid}, t0={len(t0_rows)}, t1={len(t1_rows)})")
    (RESULTS / m_out).unlink(missing_ok=True)
    (RESULTS / m_man).unlink(missing_ok=True)

    # (G) QUARANTINE + RESCUE: 3 candidates -- clean / gate-shocked (soft) /
    # hard-diverged. The shocked one must be QUARANTINED at tier-0 (not a
    # loser), drawn into the tier-1 rescue lane with reason=quarantine_rescue
    # and a logged inclusion probability; the hard one must stay a loser and
    # never reach tier-1.
    g_out, g_man = "_accept_rescue_dataset.jsonl", "_accept_rescue_manifest.json"
    (RESULTS / g_out).unlink(missing_ok=True)
    (RESULTS / g_man).unlink(missing_ok=True)
    roles: dict[str, str] = {}

    def _role_evaluate(cand, ckpt, N, spec, device, batch, **_kwargs):
        if cand.name not in roles:
            roles[cand.name] = ("clean", "shock", "hard")[len(roles) % 3]
        role = roles[cand.name]
        tel, extra = _canned_evaluate(cand, ckpt, N, spec, device, batch)
        if role == "shock":
            # gate shock ABOVE the default eps (1e-3) but a healthy loss trace:
            # grown recovers to below base -> quarantined, rescue-eligible.
            tel["gate_delta"] = 5e-3
            tel["crn_grown_loss_series"] = [3.2, 3.05, 2.99, 2.98]
            tel["crn_base_loss_series"] = [3.0, 3.0, 3.0, 3.0]
            tel["crn_delta_series"] = [0.2, 0.05, -0.01, -0.02]
            tel["island_grad_rms_series"] = [0.1, 0.1, 0.1, 0.1]
            tel["island_layer_grad_rms_series"] = [[0.1]] * 4
        elif role == "hard":
            tel["crn_grown_loss_series"] = [3.0, float("nan")]
        return tel, extra

    A._evaluate = _role_evaluate
    gkw = dict(target_candidates=3, max_attempts=90, seed=3,
               ladder=((0, 2), (1, 4)),
               device="cpu", out_name=g_out, manifest_name=g_man, dry_run=True,
               rescue_enabled=True)
    A.run(**gkw)
    g_rows = [json.loads(l) for l in (RESULTS / g_out).read_text().splitlines()]
    by_role = {roles.get(r["candidate_id"]): r for r in g_rows if r["tier"] == 0}
    t1_rows = [r for r in g_rows if r["tier"] == 1]
    t1_by_role = {roles.get(r["candidate_id"]): r for r in t1_rows}
    shock0 = by_role.get("shock", {})
    hard0 = by_role.get("hard", {})
    rescue_row = t1_by_role.get("shock", {})
    sel = rescue_row.get("selection_context", {})
    ok_g = (shock0.get("quarantined") is True
            and shock0.get("hard_broken") is False
            and shock0.get("outcome") == "quarantined_shock"
            and shock0.get("objective_broken") is True
            and hard0.get("hard_broken") is True
            and hard0.get("outcome") == "loser_objective"
            and "shock" in t1_by_role and "clean" in t1_by_role
            and "hard" not in t1_by_role
            and sel.get("selection_reason") == "quarantine_rescue"
            and sel.get("selection_probability") == 1.0
            and rescue_row.get("recovery", {}).get("recovered") is True)
    print(f"(G) quarantine + rescue lane          : {'PASS' if ok_g else 'FAIL'}"
          f"  (tier1_roles={sorted(k for k in t1_by_role if k)}, "
          f"rescue_reason={sel.get('selection_reason')})")
    man_g = json.loads((RESULTS / g_man).read_text())
    membership = man_g.get("audit_membership_per_tier", {}).get("1", {})
    ok_g2 = (membership.get("rescue") == [shock0.get("candidate_id")]
             and membership.get("rescue_pool_size") == 1
             and "horizon_threshold_stats" in man_g)
    print(f"    rescue membership + horizon stats in manifest: "
          f"{'PASS' if ok_g2 else 'FAIL'}")
    ok_g = ok_g and ok_g2

    # (H) GENERATION ISOLATION: a second generation (distinct seed) appends to
    # the SAME dataset; its promotion pools must contain only its own rows, and
    # reusing the SAME seed under a new generation id must be refused.
    A.run(**{**gkw, "seed": 4, "generation_id": 1,
             "manifest_name": "_accept_rescue_manifest_gen1.json"})
    h_rows = [json.loads(l) for l in (RESULTS / g_out).read_text().splitlines()]
    gen1_rows = [r for r in h_rows if r.get("generation_id") == 1]
    gen1_t1 = [r for r in gen1_rows if r["tier"] == 1]
    gen0_ids = {r["candidate_id"] for r in h_rows if r.get("generation_id") == 0}
    cross_leak = any(r["candidate_id"] in gen0_ids for r in gen1_rows)
    seed_reuse_refused = False
    try:
        A.run(**{**gkw, "generation_id": 2})   # same seed 3 as generation 0
    except ValueError:
        seed_reuse_refused = True
    ok_h = (len(gen1_rows) > 0 and len(gen1_t1) > 0 and not cross_leak
            and seed_reuse_refused)
    print(f"(H) generation isolation + seed-reuse guard: {'PASS' if ok_h else 'FAIL'}"
          f"  (gen1_rows={len(gen1_rows)}, leak={cross_leak}, "
          f"reuse_refused={seed_reuse_refused})")
    (RESULTS / g_out).unlink(missing_ok=True)
    (RESULTS / g_man).unlink(missing_ok=True)
    (RESULTS / "_accept_rescue_manifest_gen1.json").unlink(missing_ok=True)

    A._evaluate, A._sha256 = real_eval_orig, real_sha_orig   # restore the real probe

    allok = ok_a and ok_b and ok_c and ok_d and torn_ok and ok_f and ok_g and ok_h
    print(f"\nAUTONOMOUS LOOP ACCEPTANCE: {'GREEN' if allok else 'RED'}")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
