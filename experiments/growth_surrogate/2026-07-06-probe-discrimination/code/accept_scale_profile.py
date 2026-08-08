"""ScaleProfile resolver + planner acceptance (CPU; anchors build nothing, no training).
Runs from repo root without a manual PYTHONPATH.

  (A) `scale` is the source of truth: resolve_scale is deterministic; to_dict ->
      from_dict RE-RESOLVES from `scale` (a hand-edited resolved value cannot survive);
      to_dict emits the rich block; a non-positive scale raises cleanly;
  (B) AIRTIGHT anchors: resolve_scale(10) / (1) reproduce the frozen measured arch +
      built count field-by-field, validation_status="validated", NO search;
  (C) the scale-1 planner produces a sane smaller config (built count matches the anchor,
      ~0.155x reference with a DIRECT tied embedding as the dominant floor) and a
      buildable Lego budget;
  (D) the committed seed-0 dataset is NOT mutated (predates the scale fields);
  (E) the rich scale metadata block carries every required numeric field;
  (F) scaled-base training uses reference tokens-per-parameter, not the absolute
      20B scale-10 cap.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

for _p in (str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import scale_planner as SP  # noqa: E402
import scale_profile as SPR  # noqa: E402

from evolutionai.training.optimizer.sf_normuon import NEW_BLOCK_WARMUP_STEPS  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
DATASET = RESULTS / "autonomous_growth_dataset.jsonl"


def main() -> int:
    # (A) `scale` is the source of truth ----------------------------------------------
    p1a, p1b = SPR.resolve_scale(1), SPR.resolve_scale(1)
    ok_det = p1a == p1b
    rt = all(SPR.ScaleProfile.from_dict(json.loads(json.dumps(p.to_dict()))) == p
             for p in (SPR.resolve_scale(10), SPR.resolve_scale(1)))
    tampered = p1a.to_dict()
    tampered["arch"]["dim"] = 9999          # hand-edit a resolved value...
    tampered["built_param_count"] = 42
    reresolved = SPR.ScaleProfile.from_dict(tampered)   # ...must be ignored
    ok_truth = reresolved.arch.dim == p1a.arch.dim and reresolved == p1a
    emits = all(k in p1a.to_dict() for k in
                ("target_param_scale_vs_reference", "built_param_scale_vs_reference",
                 "rule_ids", "lego_budget_intended", "scale_path_id"))
    raised = False
    for bad in (0, -3, float("inf"), "x"):
        try:
            SPR.resolve_scale(bad)
        except SPR.UnsupportedScaleError:
            raised = True
        else:
            raised = False
            break
    ok_a = ok_det and rt and ok_truth and emits and raised
    print(f"(A) scale source-of-truth             : {'PASS' if ok_a else 'FAIL'}"
          f"  (det={ok_det}, reresolve={rt}, tamper_ignored={ok_truth}, "
          f"emits={emits}, nonpos_raises={raised})")

    # (B) AIRTIGHT anchors (no search) ------------------------------------------------
    s10, s1 = SPR.resolve_scale(10), SPR.resolve_scale(1)
    ok_b = (s10.arch == SPR.ArchTarget(dim=448, n_layers=16, n_heads=7, head_dim=64,
                                       ffn_mult=3, factorized_emb_rank=320, seq_len=256)
            and s10.built_param_count == 57_364_307 and s10.validation_status == "validated"
            and s10.scale_path_id == "scale_10" and SPR.is_reference(s10.scale)
            and abs(s10.built_param_scale_vs_reference - 1.0) < 1e-9
            and s1.arch == SPR.ArchTarget(dim=192, n_layers=7, n_heads=3, head_dim=64,
                                          ffn_mult=3, factorized_emb_rank=0, seq_len=256)
            and s1.built_param_count == 8_896_146 and s1.validation_status == "validated"
            and s1.scale_path_id == "scale_1" and not SPR.is_reference(s1.scale)
            and s1.probe_ladder == (50, 125, 400, 1_000) and s1.island_warmup == 200)
    print(f"(B) anchors reproduce measured tables : {'PASS' if ok_b else 'FAIL'}"
          f"  (s10 built {s10.built_param_count:,}, s1 built {s1.built_param_count:,})")

    # (C) scale-1 planner: sane smaller config + buildable budget ---------------------
    bc = SP.plan_base_config(s1)
    lb = SP.plan_lego_budget(s1, bc["built_param_count"])
    bd = bc["param_breakdown"]
    ok_c = (bc["built_param_count"] == 8_896_146
            and bc["built_param_count"] < s10.built_param_count
            and 0.14 < bc["built_param_scale_vs_reference"] < 0.17
            and 0 < bd["body"] < bd["embedding_like"] < bc["built_param_count"]
            and lb["floor_raised"] is True
            and lb["effective_min_lego_params"] == lb["buildable_min_depth1"]
            and lb["depth_range_honored"] is True
            and lb["effective_min_lego_params"] < lb["effective_max_lego_params"]
            and len(lb["attention_pool"]) >= 7 and len(lb["ffn_pool"]) == 4
            and len(lb["norm_pool"]) == 4
            and lb["candidate_mix_policy"]["random_least_seen_min_frac"] >= 0.70
            and s1.island_warmup == NEW_BLOCK_WARMUP_STEPS)
    print(f"(C) scale-1 sane config + buildable budget: {'PASS' if ok_c else 'FAIL'}"
          f"  (built={bc['built_param_count']:,}, "
          f"lego {lb['effective_min_lego_params']:,}..{lb['effective_max_lego_params']:,})")

    # (D) committed seed-0 dataset NOT mutated ----------------------------------------
    ok_d = True
    if DATASET.exists():
        lines = [ln for ln in DATASET.read_text().splitlines() if ln.strip()]
        first = json.loads(lines[0])
        ok_d = "scale" not in first and "scale_profile_id" not in first and len(lines) == 455
        print(f"(D) seed-0 dataset not mutated        : {'PASS' if ok_d else 'FAIL'}"
              f"  (rows={len(lines)})")
    else:
        ok_d = False
        print("(D) seed-0 dataset not mutated        : FAIL  (dataset missing)")

    # (E) rich scale metadata block ---------------------------------------------------
    md = s1.metadata_fields(island_params=1_000_000)
    ok_e = all(k in md for k in ("scale", "reference_scale", "validation_status",
               "scale_path_id", "target_param_count", "built_param_count",
               "target_param_scale_vs_reference", "built_param_scale_vs_reference",
               "cost_budget_id", "island_warmup", "rule_ids", "lego_budget_intended",
               "lego_param_frac"))
    print(f"(E) rich scale metadata block         : {'PASS' if ok_e else 'FAIL'}"
          f"  (scale={md.get('scale')}, status={md.get('validation_status')})")

    # (F) scale-aware base training budget -------------------------------------------
    budget = SPR.training_budget_for(s1)
    ok_f = (790_000_000 <= budget.target_tokens <= 810_000_000
            and budget.min_tokens_before_freeze == round(budget.target_tokens * 0.60)
            and budget.saturation_window_tokens == round(budget.target_tokens * 0.20)
            and budget.target_tokens < 1_000_000_000)
    print(f"(F) scale-aware base token budget     : {'PASS' if ok_f else 'FAIL'}"
          f"  (target={budget.target_tokens:,}, min={budget.min_tokens_before_freeze:,}, "
          f"window={budget.saturation_window_tokens:,})")

    allok = ok_a and ok_b and ok_c and ok_d and ok_e and ok_f
    print(f"\nSCALE PROFILE ACCEPTANCE: {'GREEN' if allok else 'RED'}")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
