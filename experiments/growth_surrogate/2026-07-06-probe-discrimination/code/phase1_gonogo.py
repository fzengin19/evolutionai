"""M7 -- Phase-1 falsification driver (GO / NO-GO).

Orchestrates M1..M6: for each candidate x each probe length N, dock (M3
signals) + probe (M4 CRN series) -> features/objective flags (M5) -> a logged
sample (M6). Then the verdict: the SMALLEST N at which EVERY known-bad control
is flagged while NO reasonable candidate is -> GO at that derived fidelity;
else NO-GO (the short probe cannot discriminate at this scale -> fall back to
longer paired-CRN A/B).

DEFAULTS ARE A CPU DRY-RUN (tiny N, a candidate subset) to prove the
orchestration end-to-end without touching the GPU / live training. The REAL
Phase-1 / Phase-1b sweep (full candidate set, N in {50,100,200,400}) runs on the
GPU in a user-triggered training pause -- pass ``ladder`` + ``full=True`` then.
Its data (dry_run stamped from ``dry_run``) is discarded for the predictor.
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import log as L  # noqa: E402
import metrics as M  # noqa: E402
import reference_assets as RA  # noqa: E402
from base_loader import load_base, resolve_base_ckpt  # noqa: E402
from evolutionai.config.base_run import BASE_RUN_SPEC  # noqa: E402
from evolutionai.training.optimizer.sf_normuon import (  # noqa: E402
    NEW_BLOCK_WARMUP_STEPS,
)
from gate_dose import GateDosePolicy  # noqa: E402
from inject import dock_and_check  # noqa: E402
from legos import all_candidates  # noqa: E402
from probe import CPU_PROBE_BATCH, probe, resolve_perf_fast  # noqa: E402

CKPT_DIR = RA.resolve_reference_checkpoint().parent
RESULTS = Path(__file__).resolve().parent.parent / "results"
_DRY_SUBSET = {"softmax_d1", "mamba2_d1"}  # + all controls


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


# Captured ONCE at process start (LADDER-2 provenance fix): the row's git_sha
# claims which code PRODUCED it, so commits made while a campaign is running
# must never leak into its rows (Gen-0 carried 7 different shas this way).
_GIT_SHA_AT_START = _git_sha()


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    """Real streaming SHA-256 of the base checkpoint (computed ONCE per run, not
    per candidate). Honest content hash -- not a name:size fingerprint."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _mamba2_fused_preflight() -> str | None:
    """None if the fused Mamba-2 SSD kernel is live on CUDA; else a message. The
    base + the mamba2 candidates carry mamba2 layers; the pure-PyTorch fallback
    is an order of magnitude slower and would poison every timing measurement,
    exactly as train_base.py refuses it for the long run."""
    from evolutionai.model.axes.attention.mamba2 import (
        Mamba2Attention,
        fused_ssd_available,
    )

    if not fused_ssd_available():
        return (
            "mamba_ssm unavailable -- the fused SSD kernel did not import. Launch "
            "the GPU sweep from the dedicated venv (~/.venvs/evolutionai-mamba); "
            "the pure-PyTorch fallback would poison every step_time / peak_vram."
        )
    try:
        layer = Mamba2Attention(dim=64, n_heads=2, head_dim=32).to("cuda")
        with torch.no_grad():
            layer(torch.zeros(1, 64, 64, device="cuda"), None)
    except Exception as exc:  # noqa: BLE001 - any failure must block the sweep
        return (
            f"fused Mamba-2 kernel failed at runtime: {exc!r}. Rebuild mamba_ssm "
            "in ~/.venvs/evolutionai-mamba before the GPU sweep."
        )
    return None


def _provenance(ckpt: Path, extra: dict, spec, device: str, *, batch_size: int,
                perf_fast: bool, sha256: str) -> dict:
    return {
        "git_sha": _GIT_SHA_AT_START, "base_snapshot_id": ckpt.stem,
        "base_ckpt_path": str(ckpt), "base_ckpt_sha256": sha256,
        "base_tokens": extra.get("consumed_tokens"), "base_step": extra.get("step"),
        "corpus_id": "data.bin", "sampler_seed": int(spec.torch_seed),
        # batch_plan reflects the ACTUAL batch this sweep used (spec.micro_batch on
        # GPU, a tiny CPU batch on the dry-run) -- NOT a blind spec echo that would
        # lie about a CPU run. accum is 1: the probe trains one micro-batch/step.
        "batch_plan": {"micro_batch": int(batch_size),
                       "accum": 1, "seq_len": int(spec.seq_len)},
        "optimizer": {"name": spec.optimizer, "lr": float(spec.lr),
                      "warmup_steps": int(spec.warmup_steps),
                      "weight_decay": float(spec.weight_decay)},
        "precision": "bf16", "device": str(device), "crn_seed": 0,
        # Honest, top-level "how it was measured" fields (also echoed in
        # probe.run_config for probed candidates; here for construct_fail too):
        "actual_batch_size": int(batch_size),
        "perf_fast": bool(perf_fast),
        "island_optimizer_warmup": int(NEW_BLOCK_WARMUP_STEPS),
    }


def _evaluate(cand, ckpt, n_steps: int, spec, device: str, batch_size: int,
              *, anchor_scorer=None, checkpoint_path=None,
              gate_policy: GateDosePolicy | None = None,
              measure_output_contribution: bool = False,
              resume_checkpoint_path=None,
              net_loader=None):
    """Full telemetry for one candidate at one probe length. Fresh base per dock
    (independence). construct_fail candidates never reach the probe.

    ``anchor_scorer`` (Phase B, optional) is a ``net -> list[float]`` callable the
    campaign driver injects at anchor horizons: after the island trains, it scores
    the GROWN net over the fixed anchor batches, and the per-anchor scalar losses
    are stashed under ``anchor_candidate_losses`` for the driver to turn into the
    typed retention observation. Never runs for construct_fail candidates.

    ``checkpoint_path`` (LADDER-2 N1000 tier, optional): after the probe, the
    complete resumable state is saved there and the path + content sha256 are
    stamped into the telemetry. ``resume_checkpoint_path`` restores that state
    and runs only the remaining steps up to ``n_steps``.

    ``net_loader`` (Depth-2 Part 2, optional): a zero-arg ``() -> (net, extra)``
    callable used for both the construct-check net and the fresh probe net.
    When ``None`` (default), the two direct ``load_base`` calls below remain
    unchanged. The depth-2 grown path supplies a loader wrapping
    ``grown_base_builder.load_grown_base`` so the factory probes a SECOND lego
    on top of a committed lego (DEPTH2_PART2_SPEC item 2)."""
    if net_loader is None:
        # Keep the shipped bare-base path as the original direct calls.
        net_a, extra = load_base(ckpt, spec, device=device)
        probe_spec = spec
    else:
        net_a, extra = net_loader()
        from grown_base_source import derive_probe_spec

        probe_spec = derive_probe_spec(spec, net_a, extra)
    r = dock_and_check(cand, net_a)
    tel: dict = {"construct_error": r.construct_error,
                 "identity_pass": r.identity_pass, "gate_delta": r.gate_delta}
    if r.construct_error is None:
        if net_loader is None:
            net_b, _ = load_base(ckpt, spec, device=device)
        else:
            net_b, _ = net_loader()
        tel.update(probe(cand, net_b, n_steps=n_steps, spec=probe_spec,
                         batch_size=int(batch_size), device=device,
                         gate_policy=gate_policy,
                         measure_output_contribution=measure_output_contribution,
                         checkpoint_path=checkpoint_path,
                         resume_checkpoint_path=resume_checkpoint_path,
                         checkpoint_metadata={
                             "base_ckpt": str(ckpt),
                             "base_ckpt_sha256": _sha256(ckpt),
                             "base_snapshot_id": ckpt.stem,
                         }))
        if anchor_scorer is not None:
            tel["anchor_candidate_losses"] = anchor_scorer(net_b)
    return tel, extra


def _thresholds_for_n(calibrate, thr_global, buffered, N, ckpt, thr_dir):
    """Return ``(thr, version_str, cal_error)`` for probe length ``N``.

    calibrate=True: derive from THIS N's buffered controls vs reasonables, DUMP a
    versioned JSON, and RELOAD it (proving the file round-trips) so the samples are
    scored with the persisted calibration, not the in-memory object. If an axis
    does not separate, calibrate_thresholds raises -> that is a legitimate
    'this N cannot discriminate' finding: fall back to provisional for scoring but
    mark the version UNCALIBRATED so no sample masquerades as calibrated.
    """
    if not calibrate:
        return thr_global, thr_global.version, None
    ctrl = [t for (c, t, e) in buffered if c.kind == "control_bad"]
    rea = [t for (c, t, e) in buffered if c.kind == "reasonable"]
    version = f"phase1b-{ckpt.stem}-N{int(N)}"
    try:
        derived = M.calibrate_thresholds(ctrl, rea, version=version)
        dump_path = thr_dir / f"thresholds_{version}.json"
        derived.dump(dump_path)
        reloaded = M.RuleThresholds.load(dump_path)   # score with the RELOADED file
        return reloaded, reloaded.version, None
    except ValueError as exc:
        return M.RuleThresholds(), f"uncalibrated-N{int(N)}", str(exc)


def run(ladder=(3,), full: bool = False, out_name: str = "dryrun_samples.jsonl",
        *, device: str = "cpu", dry_run: bool = True,
        thresholds_path: str | None = None, calibrate: bool = False,
        thresholds_out: str | None = None) -> int:
    spec = BASE_RUN_SPEC

    # --- threshold source guard --------------------------------------------
    # A REAL run (dry_run=False) needs calibrated thresholds. Two legal sources:
    #   calibrate=True   -> THIS run derives + dumps them from its own controls;
    #   thresholds_path  -> a previously-calibrated versioned file.
    # Provisional defaults are dry-run only.
    if thresholds_path is not None and calibrate:
        raise ValueError("pass EITHER thresholds_path (reuse) OR calibrate=True "
                         "(derive) -- not both")
    thr_global = None
    if thresholds_path is not None:
        thr_global = M.RuleThresholds.load(Path(thresholds_path))
    elif not calibrate:
        thr_global = M.RuleThresholds()  # provisional
        if not dry_run:
            raise ValueError("real run (dry_run=False) requires calibrated "
                             "thresholds: pass thresholds_path or calibrate=True")

    # --- GPU preflight: fused Mamba-2 must be live or every timing is a lie --
    if device == "cuda":
        err = _mamba2_fused_preflight()
        if err is not None:
            print(f"phase1_gonogo: {err}", file=sys.stderr)
            return 5

    perf_fast = resolve_perf_fast(device, spec)
    batch = int(spec.micro_batch) if device == "cuda" else CPU_PROBE_BATCH

    ckpt = resolve_base_ckpt(CKPT_DIR)
    sha = _sha256(ckpt)  # real content hash, ONCE per run
    cands = all_candidates()
    if not full:
        cands = [c for c in cands if c.kind == "control_bad" or c.name in _DRY_SUBSET]
    RESULTS.mkdir(parents=True, exist_ok=True)
    thr_dir = Path(thresholds_out) if thresholds_out else RESULTS
    thr_dir.mkdir(parents=True, exist_ok=True)
    out = RESULTS / out_name
    # Re-run behaviour: a DRY-RUN overwrites its own file (idempotent, no count
    # inflation); a FULL / CALIBRATE run APPENDS (the accumulating real dataset).
    if not full and not calibrate:
        out.unlink(missing_ok=True)
    mode = "CALIBRATE" if calibrate else ("FULL" if full else "DRY-RUN")
    print(f"# Phase-1 {mode}  base={ckpt.name}  ladder={list(ladder)}  "
          f"candidates={len(cands)}  device={device} batch={batch} "
          f"perf_fast={perf_fast}\n")

    grid: dict[tuple[str, int], tuple[str, bool, str]] = {}
    table: list[str] = []
    thr_versions: dict[int, str] = {}
    extra_last: dict = {}
    for N in ladder:
        # PASS 1: collect telemetry for every candidate at this N (fresh base per
        # dock -- independence). Buffer so calibration can see all controls first.
        buffered: list = []
        for c in cands:
            tel, extra = _evaluate(c, ckpt, N, spec, device, batch)
            buffered.append((c, tel, extra))
            extra_last = extra
        # thresholds for THIS N (calibrate -> dump+reload, else fixed).
        thr_N, ver_str, cal_error = _thresholds_for_n(
            calibrate, thr_global, buffered, N, ckpt, thr_dir)
        thr_versions[N] = ver_str
        if cal_error:
            print(f"  [N={N}] calibration could not separate: {cal_error}")
        # PASS 2: score every buffered candidate with thr_N + log the sample.
        for c, tel, extra in buffered:
            brk, flags, reason = M.objective_broken(tel, thr_N)
            grid[(c.name, N)] = (c.kind, brk, reason)
            table.append(f"| {N} | {c.kind} | {c.name} | {brk} | {reason} |")
            sample = {
                **_provenance(ckpt, extra, spec, device, batch_size=batch,
                              perf_fast=perf_fast, sha256=sha),
                "schema_version": L.SCHEMA_VERSION,
                "rule_threshold_version": ver_str, "campaign_round": 0,
                "lego_spec": {"name": c.name, "kind": c.kind, "pathology": c.pathology,
                              "layers": [dict(x) for x in c.spec.layers]},
                "probe": tel, "broken": flags, "objective_broken": brk,
                # Derived trajectory + cost-normalized features (raw series stay in
                # `probe` as the source of truth; formulas can change without a
                # re-probe). Section 9.1/9.2.
                "features": M.all_features(tel, broken=flags),
                "stage_eliminated": "short" if brk else None,
                "outcome": "loser_objective" if brk else "survived",
                "dry_run": bool(dry_run),
            }
            if cal_error:
                sample["calibration_error"] = cal_error
            L.append_sample(out, sample)
            print(f"  N={N:<4}{c.kind:<12}{c.name:<24} broken={str(brk):<5} {reason}")

    # verdict: smallest N with all controls flagged AND no reasonable flagged
    print()
    derived = None
    sep_lines: list[str] = []
    for N in sorted(ladder):
        controls = [b for (nm, nn), (k, b, r) in grid.items() if nn == N and k == "control_bad"]
        reasonables = [b for (nm, nn), (k, b, r) in grid.items() if nn == N and k == "reasonable"]
        ok = bool(controls) and all(controls) and not any(reasonables)
        line = (f"N={N}: controls_flagged={sum(controls)}/{len(controls)}  "
                f"reasonable_flagged={sum(reasonables)}/{len(reasonables)}  "
                f"[thr={thr_versions.get(N)}] -> {'separates' if ok else 'no'}")
        print(f"  {line}")
        sep_lines.append(line)
        if ok and derived is None:
            derived = N
    verdict = f"GO at N={derived}" if derived else "NO-GO (short probe does not separate)"
    print(f"\nPhase-1 VERDICT: {verdict}   (-> {out})")

    # Write the verdict + table to a file (protocol: the verdict is a durable
    # artifact). DRY-RUN -> results/dryrun_verdict.md; FULL/CALIBRATE ->
    # results/phase1b_verdict.md.
    vpath = RESULTS / ("phase1b_verdict.md" if (full or calibrate) else "dryrun_verdict.md")
    header = ("# Phase-1b verdict" if (full or calibrate) else "# Phase-1 DRY-RUN verdict")
    vpath.write_text(
        f"{header}\n\n"
        f"- base: `{ckpt.name}` (step {extra_last.get('step')}, "
        f"~{(extra_last.get('consumed_tokens') or 0)/1e9:.2f}B tok, sha256 {sha[:16]}...)\n"
        f"- mode: {mode} | device: {device} | batch: {batch} | perf_fast: {perf_fast} | "
        f"island_warmup: {NEW_BLOCK_WARMUP_STEPS}\n"
        f"- ladder: {list(ladder)} | thresholds: "
        f"{ {n: thr_versions[n] for n in sorted(thr_versions)} }\n"
        f"- **VERDICT: {verdict}**\n\n"
        "| N | kind | candidate | broken | reason |\n|---|---|---|---|---|\n"
        + "\n".join(table) + "\n\n"
        + "\n".join(f"- {ln}" for ln in sep_lines) + "\n",
        encoding="utf-8",
    )
    print(f"# verdict written -> {vpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
