"""Arbitrary numeric-scale acceptance (CPU; builds small nets to search, no training).
Runs from repo root without a manual PYTHONPATH. Proves the numeric `scale` design:

  (A) scale 5 / 20 / 2.5 resolve as "measured" via a REAL param-targeted search: built
      count near target, DIRECT-tied (rank 0), integer-legal arch, unique scale_path_ids;
  (B) the chosen arch is a WIDTH/DEPTH local optimum -- rank is fixed at 0 (direct tied)
      and never searched; no +/-1 step on n_heads / n_layers is strictly closer to target;
  (C) BOTH ratios are stored: target and built differ where the embedding floor bites
      (scale 2.5 built ratio > target ratio), and the report never claims just the target;
  (D) scale 10.5 is NOT the reference: scale_10p5 paths, never runs/base/main;
  (E) the loop derives unique, isolated output + checkpoint paths per numeric scale;
      the cross-scale arch guard still fires on a dim448 base_spec;
  (F) the generic launcher builds spec.expected_param_count = the MEASURED built count,
      and REFUSES the reference (scale == 10).
"""
from __future__ import annotations

import dataclasses as dc
import sys
from pathlib import Path

for _p in (str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import autonomous_data_loop as ADL  # noqa: E402
import reference_assets as RA  # noqa: E402
import scale_profile as SPR  # noqa: E402
import train_scaled_base as TSB  # noqa: E402

from evolutionai.config.base_run import BASE_RUN_SPEC  # noqa: E402
from evolutionai.orchestration.wiring import build_base_network  # noqa: E402


def _count(h, l) -> int | None:
    """Built count for a DIRECT-tied (rank 0) candidate; only width/depth vary."""
    if h < 1 or l < 1:
        return None
    spec = dc.replace(BASE_RUN_SPEC, dim=h * 64, n_layers=l, n_heads=h, head_dim=64,
                      ffn_mult=3, factorized_emb_rank=SPR.DIRECT_EMB_RANK, seq_len=256)
    return int(sum(p.numel() for p in build_base_network(spec).parameters()))


def _check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    return ok


def main() -> int:
    checks: list[bool] = []
    p5 = SPR.resolve_scale(5)
    p20 = SPR.resolve_scale(20)
    p25 = SPR.resolve_scale(2.5)

    # (A) planned resolution via real search -----------------------------------------
    checks.append(_check(
        "A scale 5/20/2.5 resolve measured, direct-tied (rank 0), integer-legal, unique",
        all(p.validation_status == "measured" for p in (p5, p20, p25))
        and all(p.arch.factorized_emb_rank == 0 for p in (p5, p20, p25))
        and all(p.arch.dim % 64 == 0 and p.arch.dim > 0 for p in (p5, p20, p25))
        and all(p.built_param_count > 0 for p in (p5, p20, p25))
        and len({p5.scale_path_id, p20.scale_path_id, p25.scale_path_id}) == 3
        and (p5.scale_path_id, p20.scale_path_id, p25.scale_path_id)
        == ("scale_5", "scale_20", "scale_2p5"),
        f"s5 dim{p5.arch.dim}/L{p5.arch.n_layers}/rank{p5.arch.factorized_emb_rank} "
        f"built{p5.built_param_count:,}; s20 built{p20.built_param_count:,}"))

    # (B) coordinate-wise (width/depth-only) local optimality of the chosen arch ------
    a, tgt = p5.arch, p5.target_param_count
    chosen = _count(a.n_heads, a.n_layers)
    chosen_err = abs(chosen - tgt)
    neighbors = [(a.n_heads + dh, a.n_layers + dl)
                 for dh, dl in ((-1, 0), (1, 0), (0, -1), (0, 1))]
    strictly_closer = []
    for h, l in neighbors:
        c = _count(h, l)
        if c is not None and abs(c - tgt) < chosen_err:
            strictly_closer.append((h, l, c))
    checks.append(_check(
        "B chosen arch is a width/depth local optimum, rank fixed 0 (no closer neighbor)",
        not strictly_closer and a.factorized_emb_rank == 0,
        f"chosen err={chosen_err:,}; closer neighbors={strictly_closer}"))

    # (C) both target + built ratios stored; width/depth granularity makes them differ -
    checks.append(_check(
        "C target vs built ratios both stored (differ where the embedding floor bites)",
        abs(p20.built_param_scale_vs_reference - 2.0) < 0.02
        and abs(p20.target_param_scale_vs_reference - 2.0) < 0.001
        and p25.built_param_scale_vs_reference > p25.target_param_scale_vs_reference
        and p25.target_param_count != p25.built_param_count,
        f"s2.5 target={p25.target_param_scale_vs_reference:.3f}x built="
        f"{p25.built_param_scale_vs_reference:.3f}x; s20 built="
        f"{p20.built_param_scale_vs_reference:.3f}x"))

    # (D) scale 10.5 is NOT the reference --------------------------------------------
    p105 = SPR.resolve_scale(10.5)
    o105, _m = ADL._resolve_out_names(p105, None, None)
    c105 = str(ADL._resolve_ckpt_dir(p105, None))
    checks.append(_check(
        "D scale 10.5 is not the reference (scale_10p5 paths, never runs/base/main)",
        p105.scale_path_id == "scale_10p5" and not SPR.is_reference(p105.scale)
        and o105 == "scale_10p5/dataset.jsonl" and "runs/base/main" not in c105
        and c105 == "runs/base/scale_10p5/checkpoints",
        f"path_id={p105.scale_path_id} out={o105} ckpt={c105}"))

    # (E) loop paths unique + isolated; arch guard fires -----------------------------
    o5, _ = ADL._resolve_out_names(p5, None, None)
    oref, _ = ADL._resolve_out_names(SPR.resolve_scale(10), None, None)
    c5 = str(ADL._resolve_ckpt_dir(p5, None))
    cref = str(ADL._resolve_ckpt_dir(SPR.resolve_scale(10), None))
    raised = False
    try:
        ADL.resolve_generation(p5, base_spec=BASE_RUN_SPEC, target_candidates=1, max_attempts=20)
    except ValueError:
        raised = True
    checks.append(_check(
        "E loop paths unique + isolated; guard fires on dim448 spec",
        o5 == "scale_5/dataset.jsonl" and oref == "autonomous_growth_dataset.jsonl"
        and c5 == "runs/base/scale_5/checkpoints"
        and Path(cref) == RA.resolve_reference_checkpoint().parent
        and o5 != oref and raised,
        f"s5=({o5}, {c5}) ref=({oref}, {cref}) guard={raised}"))

    # (F) generic launcher: expected_param_count = built AND passes the REAL guard
    # (train_base checks net.num_params, so rebuild + assert that exact count matches --
    # not just the stored sum(p.numel())); reference refused. -------------------------
    prof, spec = TSB.scaled_spec(5)
    guard_count = int(build_base_network(spec).num_params)
    refused = TSB.main(["--scale", "10"])
    checks.append(_check(
        "F launcher: net.num_params == expected == built count; refuses reference",
        guard_count == spec.expected_param_count == prof.built_param_count
        == p5.built_param_count and refused == 2,
        f"num_params={guard_count:,} expected={spec.expected_param_count:,} "
        f"refuse_ref_rc={refused}"))

    # (G) a sub-1 scale still resolves (no crash): the log-linear seed asks for 1 layer,
    # but the genesis base needs >= 2, so the search floors depth and returns the
    # smallest buildable direct-tied base -- measured, rank 0, >= 2 layers. --------------
    p_tiny = SPR.resolve_scale(0.1)
    checks.append(_check(
        "G sub-1 scale resolves to a buildable direct-tied base (no crash)",
        p_tiny.validation_status == "measured" and p_tiny.arch.factorized_emb_rank == 0
        and p_tiny.arch.n_layers >= 2 and p_tiny.built_param_count > 0
        and p_tiny.scale_path_id == "scale_0p1",
        f"scale 0.1 -> dim{p_tiny.arch.dim}/L{p_tiny.arch.n_layers}/rank"
        f"{p_tiny.arch.factorized_emb_rank} built{p_tiny.built_param_count:,}"))

    ok = all(checks)
    print(f"\n{'ALL PASS' if ok else 'FAILURES PRESENT'} ({sum(checks)}/{len(checks)})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
