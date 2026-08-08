"""LADDER-2 acceptance -- plan docs/plans/2026-07-13-ladder2-data-protocol.md §7.

  (A) ladder [50,125,400,1000] + stratified quotas resolve deterministically
      (same rows + seed => byte-identical membership across a rebuild);
  (B) the bottom stratum is truly the COMPOSITE TAIL, the random stratum is
      outcome-blind, and the birth stream is fixed at generation birth;
  (C) a birth member lost to quarantine is LEDGERED attrition, never silent;
  (D) the N1000 checkpoint path: _evaluate saves the grown net, stamps
      path+sha256 into telemetry, and the file round-trips (GPU);
  (E) git_sha is pinned at process start -- mutating the sha helper afterwards
      cannot change what rows are stamped with;
  (F) enriched rows carrying the new stream reasons validate under schema v7,
      and the registry ids stay in lockstep across modules.

Run from the repo root.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

for _p in (str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

import autonomous_data_loop as ADL  # noqa: E402
import campaign_schema as CS  # noqa: E402
import phase1_gonogo as PG  # noqa: E402
import promotion_policy as PP  # noqa: E402
import feature_registry as FR  # noqa: E402
import scale_profile as SPR  # noqa: E402
from base_loader import resolve_base_ckpt  # noqa: E402
from legos import Candidate, _layer, _pos_for  # noqa: E402
from train_scaled_base import scaled_spec  # noqa: E402

from evolutionai.core.interfaces.lego import GATE_PLASTIC, LegoSpec  # noqa: E402


def _rows(n: int) -> list[dict]:
    return [{"candidate_id": f"c{i:03d}", "objective_broken": i % 10 == 9,
             "features": {"loss_improvement_per_mparam": float(i)},
             "generator_metadata": {"attention_sequence": [f"a{i}"]}}
            for i in range(n)]


def _comp(rows):
    return {r["candidate_id"]: float(
        (r.get("features") or {}).get("loss_improvement_per_mparam") or 0.0)
        for r in rows}


def main() -> int:
    ok_all = True

    def check(label: str, ok: bool, note: str = "") -> None:
        nonlocal ok_all
        ok_all = ok_all and ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f" -- {note}" if note else ""))

    # (A) ladder + deterministic stratified membership -----------------------------
    ladder_ok = ADL.TIERS == ((0, 50), (1, 125), (2, 400), (3, 1000))
    strata = CS.strata_counts(500)
    rows = _rows(100)
    birth = PP.birth_audit_draw([r["candidate_id"] for r in rows],
                                CS.BIRTH_AUDIT_K, seed=11)
    kw = dict(horizon=125, decision_input_horizon=50, seed=11,
              composite_fn=_comp, signature_fn=lambda r: (r["candidate_id"],),
              strata={"top": 24, "random": 10, "bottom": 6}, birth_ids=birth)
    p1 = PP.build_promotion_plan(rows, None, **kw)
    p2 = PP.build_promotion_plan(list(reversed(rows)), None, **kw)
    check("A ladder [50,125,400,1000] + quotas 120/50/30, 20/10/10, 1/1/1",
          ladder_ok and strata == {1: {"top": 120, "random": 50, "bottom": 30},
                                   2: {"top": 20, "random": 10, "bottom": 10},
                                   3: {"top": 1, "random": 1, "bottom": 1}})
    check("A stratified membership deterministic (row order irrelevant)",
          p1.promoted == p2.promoted and len(set(p1.promoted)) == len(p1.promoted))

    # (B) bottom = composite tail; random outcome-blind; birth fixed at birth ------
    scores = _comp([r for r in rows if not r["objective_broken"]])
    non_taken = [c for c in sorted(scores, key=lambda c: scores[c])
                 if c not in set(p1.audit) | set(p1.ranked)]
    bottom_ok = sorted(p1.bottom) == sorted(non_taken[:6])
    # outcome-blind: the audit draw must not depend on the composite at all --
    # doubling every score must reproduce the identical audit membership.
    rows_boost = [dict(r, features={"loss_improvement_per_mparam":
                                    2000.0 + float(i)})
                  for i, r in enumerate(rows)]
    p3 = PP.build_promotion_plan(rows_boost, None, **kw)
    reasons = {c: p1.decisions[c].selection_reason for c in p1.promoted}
    check("B bottom stratum == composite tail", bottom_ok)
    check("B random stratum outcome-blind (score-invariant membership)",
          p1.audit == p3.audit)
    check("B birth members carry birth_random_audit + confirmatory flag",
          all(reasons[c] == "birth_random_audit" and p1.decisions[c].is_audit
              for c in p1.birth))

    # (C) birth attrition ledgered, never silent ------------------------------------
    victim = birth[0]
    rows_q = [dict(r, objective_broken=(r["candidate_id"] == victim
                                        or r["objective_broken"]))
              for r in rows]
    p4 = PP.build_promotion_plan(rows_q, None, **kw)
    check("C quarantined birth member -> ledgered attrition, not silent",
          victim in p4.birth_attrition and victim not in p4.promoted
          and "birth_attrition" in p4.membership())

    # (D) N1000 checkpoint save + sha round-trip (GPU, campaign _evaluate path) ----
    if not torch.cuda.is_available():
        print("CUDA yok -- bu accept GPU-zorunlu (proje kurali).")
        return 1
    profile = SPR.resolve_scale(1)
    _resolved, spec = scaled_spec(1)
    ckpt = resolve_base_ckpt(ADL._resolve_ckpt_dir(profile, None))  # noqa: SLF001
    cand = Candidate("ladder2_ckpt_probe", "reasonable",
                     LegoSpec(name="ladder2_ckpt_probe",
                              layers=(_layer("softmax", _pos_for("softmax")),),
                              gate_type=GATE_PLASTIC))
    tmp = Path(tempfile.mkdtemp()) / "n1000_probe.pt"
    batch = SPR.probe_micro_batch_for(profile.scale)
    tel, _extra = PG._evaluate(cand, ckpt, 5, spec, "cuda", batch,  # noqa: SLF001
                               checkpoint_path=tmp)
    saved = tmp.is_file() and tel.get("checkpoint_path") == str(tmp)
    sha_ok = saved and PG._sha256(tmp) == tel.get("checkpoint_sha256")  # noqa: SLF001
    payload = torch.load(tmp, map_location="cpu", weights_only=False) if saved else {}
    check("D checkpoint saved + sha256 stamped + state_dict round-trips",
          bool(saved and sha_ok and payload.get("candidate_id") == cand.name
               and isinstance(payload.get("state_dict"), dict)
               and len(payload["state_dict"]) > 0),
          f"keys={len(payload.get('state_dict', {}))}")

    # (E) git_sha pinned at process start -------------------------------------------
    pinned = PG._GIT_SHA_AT_START  # noqa: SLF001
    original = PG._git_sha  # noqa: SLF001
    try:
        PG._git_sha = lambda: "poisoned"  # noqa: SLF001
        prov = PG._provenance(ckpt, {}, spec, "cuda", batch_size=batch,  # noqa: SLF001
                              perf_fast=True, sha256="0" * 64)
    finally:
        PG._git_sha = original  # noqa: SLF001
    check("E row git_sha == process-start pin (mid-run mutation cannot leak)",
          prov["git_sha"] == pinned and prov["git_sha"] != "poisoned",
          f"pin={pinned}")

    # (F) schema v7 accepts the new stream reasons + registry lockstep --------------
    import accept_data_factory_contracts as DF
    ok_reasons = True
    for reason in ("bottom_audit", "birth_random_audit"):
        row = DF._row("cand-l2", 125, 0.02)  # noqa: SLF001
        row["selection_context"]["selection_reason"] = reason
        ok, why = CS.validate_row(row)
        ok_reasons = ok_reasons and ok
    stamp = DF._row("cand-l3", 50, 0.01)["observation_context"]  # noqa: SLF001
    check("F schema v7 validates bottom/birth stream reasons", ok_reasons)
    check("F feature-registry id lockstep (row stamp == registry module)",
          stamp["feature_registry_id"] == FR.FEATURE_REGISTRY_ID,
          f"{stamp['feature_registry_id']} == {FR.FEATURE_REGISTRY_ID}")

    print(f"\nLADDER-2 ACCEPTANCE: {'GREEN' if ok_all else 'RED'}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
