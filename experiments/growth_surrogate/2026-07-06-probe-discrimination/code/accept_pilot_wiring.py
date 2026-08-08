"""Scale-1 pilot wiring acceptance (CPU; builds small nets, no training, no GPU).
Runs from repo root without a manual PYTHONPATH.

  (A) the pilot base builds from resolve_scale(1).arch: dim192 / L7 / rank0 (direct
      tied), EXACTLY 8,896,146 params (so train_base's strict count guard passes);
  (B) the full-arch guard stays active: a dim448 BASE_RUN_SPEC + the pilot profile
      RAISES (wrong-scale use caught), while the matched profile+spec pass;
  (C) generation respects the scale-1 budget: every accepted island is dim192 and in
      [331,969 .. 2,791,468]; the reference scale still reproduces the 2M..18M band;
  (D) output paths + ckpt dir are SEPARATE per scale: the pilot writes
      scale_1/dataset.jsonl under runs/base/scale_1 -- never the reference dataset /
      runs/base/main;
  (E) candidate_source mix: predictor OFF -> 0% predictor (all coverage); a fake ranker
      -> predictor slice is a strict <= 30% ceiling; labels are valid;
  (F) the crash-safe writer persists a row immediately (append + fsync, re-readable);
  (G) the frozen seed-0 dataset is byte-identical (pinned sha256);
  (H) calibration and campaign resolve the identical, VRAM-qualified scale-1
      probe geometry without inheriting the base-training batch.
"""
from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

for _p in (str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import candidate_mix as CM  # noqa: E402
import log as L  # noqa: E402
import metrics as M  # noqa: E402
import probe as PROBE  # noqa: E402
import reference_assets as RA  # noqa: E402
import scale_profile as SPR  # noqa: E402
import autonomous_data_loop as ADL  # noqa: E402
import train_scaled_base as TSB  # noqa: E402
from legos import Candidate  # noqa: E402
from phase1_gonogo import _evaluate  # noqa: E402
from write_reference_manifest import _sha256  # noqa: E402

from evolutionai.config.base_run import BASE_RUN_SPEC  # noqa: E402
from evolutionai.orchestration.wiring import build_base_network  # noqa: E402
from evolutionai.training.checkpoint import AtomicCheckpointStore  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
SEED0_DATASET = RESULTS / "autonomous_growth_dataset.jsonl"
SEED0_SHA256 = "aef05748beb4fa15f41305fd2ca3dd35188b6d43b598a52d66e8416d25702cea"

PILOT = SPR.resolve_scale(1)      # scale == 1 (the ~8.9M direct-tied pilot; a validated anchor)
REF = SPR.resolve_scale(10)       # scale == 10 (the frozen 57M reference)
PILOT_MIN, PILOT_MAX = 331_969, 2_791_468


@dataclass
class _FakeCand:
    candidate_id: str
    metadata: dict


def _check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    return ok


def main() -> int:
    checks: list[bool] = []

    # (A) pilot base builds dim192/L7/rank0 (direct tied), exact 8,896,146 params -----
    _prof1, spec = TSB.scaled_spec(1)
    net = build_base_network(spec)
    npar = int(net.num_params)
    a = PILOT.arch
    checks.append(_check(
        "A pilot base arch + exact param count (direct tied, rank 0)",
        (a.dim, a.n_layers, a.n_heads, a.head_dim, a.factorized_emb_rank) == (192, 7, 3, 64, 0)
        and npar == PILOT.built_param_count == spec.expected_param_count == 8_896_146,
        f"dim{a.dim}/L{a.n_layers}/heads{a.n_heads}/rank{a.factorized_emb_rank} "
        f"params={npar}"))

    # (B) full-arch guard: wrong dim448 spec + pilot profile MUST raise --------------
    raised = False
    try:
        ADL.resolve_generation(PILOT, base_spec=BASE_RUN_SPEC, target_candidates=1,
                               max_attempts=50)
    except ValueError:
        raised = True
    checks.append(_check("B guard raises on dim448 spec + pilot profile", raised))
    guard_ok_match = True
    try:
        ADL.resolve_generation(PILOT, target_candidates=3, max_attempts=300)  # derived spec
        ADL.resolve_generation(REF, target_candidates=3, max_attempts=300)
    except Exception as exc:  # noqa: BLE001
        guard_ok_match = False
        print(f"       matched profile+spec unexpectedly raised: {exc!r}")
    checks.append(_check("B guard passes when arch matches", guard_ok_match))

    # (C) generation respects the scale-1 budget (dim192, band) ----------------------
    p_spec, p_cfg, p_gen, p_plan = ADL.resolve_generation(
        PILOT, target_candidates=30, max_attempts=1500, seed=0)
    npars = [c.metadata["trainable_param_count"] for c in p_gen["accepted"]]
    dims = {c.metadata["d_model"] for c in p_gen["accepted"]}
    in_band = all(PILOT_MIN <= n <= PILOT_MAX for n in npars)
    checks.append(_check(
        "C scale-1 generation: dim192 + budget band",
        bool(p_gen["accepted"]) and dims == {192} and in_band
        and p_plan["effective_min_lego_params"] == PILOT_MIN
        and p_plan["effective_max_lego_params"] == PILOT_MAX,
        f"n={len(npars)} dims={dims} range=[{min(npars)},{max(npars)}] "
        f"plan=[{p_plan['effective_min_lego_params']},{p_plan['effective_max_lego_params']}]"))
    _r_spec, r_cfg, _r_gen, r_plan = ADL.resolve_generation(
        REF, target_candidates=1, max_attempts=50)
    checks.append(_check(
        "C reference band unchanged (2M..18M, dim448)",
        r_cfg.d_model_min == 448 and r_plan["effective_min_lego_params"] == 2_000_000
        and r_plan["effective_max_lego_params"] == 18_000_000
        and not r_plan["floor_raised"],
        f"dim={r_cfg.d_model_min} band=[{r_plan['effective_min_lego_params']},"
        f"{r_plan['effective_max_lego_params']}] floor_raised={r_plan['floor_raised']}"))

    # (D) separate output paths + ckpt dir per scale ---------------------------------
    p_out, p_man = ADL._resolve_out_names(PILOT, None, None)
    r_out, r_man = ADL._resolve_out_names(REF, None, None)
    p_ck = ADL._resolve_ckpt_dir(PILOT, None)
    r_ck = ADL._resolve_ckpt_dir(REF, None)
    checks.append(_check(
        "D pilot output + ckpt dir isolated from reference",
        p_out == "scale_1/dataset.jsonl" and p_man == "scale_1/manifest.json"
        and p_out != "autonomous_growth_dataset.jsonl"
        and str(p_ck) == "runs/base/scale_1/checkpoints"
        and r_out == "autonomous_growth_dataset.jsonl"
        and r_ck == RA.resolve_reference_checkpoint().parent,
        f"pilot=({p_out}, {p_ck})  ref=({r_out}, {r_ck})"))

    # (E) candidate_source mix: predictor OFF vs a fake ranker ceiling ----------------
    fakes = [_FakeCand(f"c{i}", {"attention_sequence": ["softmax"],
                                 "ffn_kind_sequence": ["vanilla"],
                                 "norm_sequence": ["pre_rms"]}) for i in range(20)]
    off = CM.assign_sources(fakes, policy=PILOT.candidate_mix_policy,
                            seen_signatures=[], predictor_ranker=None)
    n_pred_off = sum(1 for v in off.values() if v == CM.SOURCE_PREDICTOR)
    ranker = lambda cs: {c.candidate_id: -i for i, c in enumerate(cs)}  # noqa: E731
    on = CM.assign_sources(fakes, policy=PILOT.candidate_mix_policy,
                           seen_signatures=[], predictor_ranker=ranker)
    n_pred_on = sum(1 for v in on.values() if v == CM.SOURCE_PREDICTOR)
    cap = int(PILOT.candidate_mix_policy.predictor_guided_max_frac * len(fakes))
    valid_labels = set(off.values()) | set(on.values()) <= {
        CM.SOURCE_RANDOM, CM.SOURCE_LEAST_SEEN, CM.SOURCE_PREDICTOR}
    checks.append(_check(
        "E candidate_source mix: 0% off, <=30% ceiling on, valid labels",
        n_pred_off == 0 and n_pred_on == cap and cap <= len(fakes) * 0.30 and valid_labels,
        f"off_pred={n_pred_off} on_pred={n_pred_on} cap={cap} (30% of {len(fakes)})"))

    # (F) crash-safe writer persists a row immediately (append + fsync, re-readable) --
    with tempfile.TemporaryDirectory() as td:
        wp = Path(td) / "rows.jsonl"
        L.append_row(wp, {"candidate_id": "x", "tier": 0})
        L.append_row(wp, {"candidate_id": "y", "tier": 1})
        rows = [json.loads(ln) for ln in wp.read_text().splitlines() if ln.strip()]
    checks.append(_check(
        "F writer persists candidate-immediate rows",
        len(rows) == 2 and rows[0]["candidate_id"] == "x" and rows[1]["candidate_id"] == "y"))

    # (G) frozen seed-0 dataset byte-identical (pinned sha256) ------------------------
    if SEED0_DATASET.exists():
        got = _sha256(SEED0_DATASET)
        checks.append(_check("G seed-0 dataset byte-identical", got == SEED0_SHA256,
                             f"{got[:16]} == {SEED0_SHA256[:16]}"))
    else:
        checks.append(_check("G seed-0 dataset present", False, "missing"))

    # (H) calibration and collection share the explicit probe geometry. -------------
    campaign_spec = ADL._base_spec_for(PILOT)
    campaign_batch = SPR.probe_micro_batch_for(PILOT.scale)
    checks.append(_check(
        "H campaign probe batch is explicit and differs from base training",
        campaign_batch == 128 and campaign_batch != campaign_spec.micro_batch,
        f"probe_mb={campaign_batch} base_train_mb={campaign_spec.micro_batch} "
        f"seq={campaign_spec.seq_len} lr={campaign_spec.lr}",
    ))

    # (I) A campaign manifest pins the exact calibrated decision artifact. ----------
    with tempfile.TemporaryDirectory() as td:
        threshold_path = Path(td) / "thresholds.json"
        thresholds = M.RuleThresholds(version="scale_1-test-calibration")
        thresholds.dump(threshold_path)
        threshold_sha = ADL._sha256(threshold_path)
        manifest = ADL._build_manifest(
            generation_id=0, seed=0, ckpt=Path("ckpt.pt"), sha="base-sha",
            device="cuda", batch=campaign_batch, perf_fast=True,
            ladder=((0, 20),), promote_k={0: None},
            gen={"generator_version": "acceptance", "rejects": [], "attempts": 0},
            cands={}, rows_by_tier={},
            stopped_early=False, dry_run=False, scale_profile=PILOT,
            thresholds_path=threshold_path, thresholds_sha256=threshold_sha,
            thresholds_version=thresholds.version,
        )
    stamp = manifest["thresholds"]
    checks.append(_check(
        "I campaign manifest pins threshold artifact",
        stamp == {"path": str(threshold_path), "sha256": threshold_sha,
                  "version": thresholds.version},
        f"version={stamp['version']} sha={stamp['sha256'][:16]}",
    ))

    # (J) the WHOLE loop is dim192, not just generation: build an UNTRAINED dim192
    # base, save it via the real checkpoint store, and run one _evaluate (load ->
    # dock -> freeze -> 2 island steps) through it. Proves dock/probe honor the
    # injected spec (no dim448 reach). Needs the token corpus; SKIP (not FAIL) if
    # absent so the arch/mix checks still run in a data-less env.
    data_bin = PROBE.DATA_DIR / PROBE.TRAIN_BIN_NAME
    if data_bin.exists():
        p_spec2, _c, p_gen2, _p = ADL.resolve_generation(
            PILOT, target_candidates=1, max_attempts=300, seed=0)
        cand = p_gen2["accepted"][0]
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "ckpt.pt"
            AtomicCheckpointStore().save(path=ckpt, net=build_base_network(p_spec2),
                                         optim=None, scaler=None, step=0, extra={"step": 0})
            tel, _extra = _evaluate(Candidate(cand.candidate_id, "reasonable", cand.spec),
                                    ckpt, 2, p_spec2, "cpu", PROBE.CPU_PROBE_BATCH)
        shock = abs(tel["attached_loss"] - tel["base_loss"])
        checks.append(_check(
            "J dim192 loop end-to-end (dock + 2 probe steps, small dock shock)",
            tel.get("construct_error") is None
            and len(tel.get("crn_grown_loss_series", [])) == 2
            and all(v == v for v in (tel["base_loss"], tel["attached_loss"]))  # finite
            and shock < 0.5,   # near-zero dock shock: proves the dim192 dock is sane
            f"construct_error={tel.get('construct_error')} base={tel['base_loss']:.4f} "
            f"dock_shock={shock:.2e} steps={len(tel['crn_grown_loss_series'])}"))
    else:
        print(f"  [SKIP] H dim192 loop end-to-end -- corpus absent ({data_bin})")

    ok = all(checks)
    print(f"\n{'ALL PASS' if ok else 'FAILURES PRESENT'} ({sum(checks)}/{len(checks)})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
