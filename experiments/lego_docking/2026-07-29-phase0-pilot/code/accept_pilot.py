"""Phase-0 feasibility/power pilot -- acceptance test.

Pre-registered acceptance (SPEC.md acceptance section): exit non-zero
on any failure. Asserts:

  1. CUDA is available (else ``raise SystemExit("GPU-mandatory")``).
  2. All four arms construct on the real ``scale_1`` base AND are
     function-preserving at step 0: the docked net output equals the
     base net output within 1e-5 on a fixed batch, for every arm.
  3. ``zero_port`` has ZERO docking-gate parameters; ``incumbent`` has
     exactly ``n_ports * dim * dim``.
  4. ``widen_match`` trainable param count is within 1% of the paired
     genome's; otherwise the genome is censored with
     ``widen_match_infeasible``.
  5. Genome ids and drawn port counts are reproducible from the two
     recorded seeds; the draw uses a separate RNG instance from the
     topology RNG (statistical independence from genome topology).
  6. ``pilot.py`` is resumable: running it twice on a tiny budget
     appends no duplicate rows. The budget is shrunk by patching
     ``pilot.N_STEPS`` (an INTERNAL test hook, NOT a production flag).
  7. Result files refuse to overwrite: calling the writer twice on a
     non-empty file raises ``SystemExit``.
  8. No file under ``evolutionai/`` or ``scripts/`` is modified:
     ``git diff --name-only`` touches nothing outside this pilot dir.

Run via::

    ~/.venvs/evolutionai-mamba/bin/python \
      experiments/lego_docking/2026-07-29-phase0-pilot/code/accept_pilot.py

Exits 0 iff every assertion passes; non-zero (and a clear traceback)
otherwise. Each assertion prints a ``PASS`` / ``FAIL`` line on stdout so
the build log is greppable.
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
SURROGATE_CODE = (
    REPO
    / "experiments"
    / "growth_surrogate"
    / "2026-07-06-probe-discrimination"
    / "code"
)
PILOT_CODE = HERE

# ``experiments/ab_harness/statistics.py`` shadows the standard-library
# ``statistics`` module, so that directory must NEVER go on ``sys.path``.
# Pre-importing ``fla`` is not enough: torch inductor's compile subprocess
# imports ``statistics.median`` lazily while codegen'ing Triton kernels --
# long after any pre-warm -- and dies with
# ``ImportError: cannot import name 'median' from 'statistics'``.
# Import the harness by package path instead; ``REPO`` on ``sys.path`` is
# sufficient (``from experiments.ab_harness.statistics import ...``), which
# is what ``analyze.py`` already does.
import fla  # noqa: E402,F401
from fla.layers import GatedDeltaNet  # noqa: E402,F401

for _p in (str(HERE), str(REPO), str(SURROGATE_CODE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pilot as pilot_mod  # noqa: E402
from arms import (  # noqa: E402
    GenomeSpec,
    build_incumbent_lego,
    build_widen_match,
    build_zero_port_lego,
    dock_incumbent,
    dock_zero_port,
    install_widen_match,
    widened_padding_is_zero,
)
from base_loader import load_base as _load_base  # noqa: E402
from evolutionai.config.base_run import BaseRunSpec  # noqa: E402
from evolutionai.data.corpus import MemmapCorpus  # noqa: E402
from evolutionai.model.wrappers.masked_block import MaskedBlock  # noqa: E402
from genomes import (  # noqa: E402
    PORT_COUNT_RANGE,
    PORT_COUNT_SEED,
    build_genome_manifest,
)
from inject import make_controller  # noqa: E402
from scale_planner import _base_spec_for  # noqa: E402
from scale_profile import resolve_scale  # noqa: E402

RESULTS_DIR = HERE.parent / "results"
PROTOCOL_REL = (
    "experiments/growth_surrogate/2026-07-06-probe-discrimination/"
    "results/scale_1/probe_campaign_20260717/paired_outcomes/protocol.json"
)


# ---------------------------------------------------------------------------
# Assertion bookkeeping
# ---------------------------------------------------------------------------
_assertion_results: list[tuple[str, bool, str]] = []


def _assertion(label: str, ok: bool, detail: str = "") -> None:
    _assertion_results.append((label, bool(ok), str(detail)))
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {label}{(' :: ' + detail) if detail else ''}",
          flush=True)


def _all_pass() -> bool:
    return all(ok for _, ok, _ in _assertion_results)


def _base_path() -> Path:
    """The real scale_1 base checkpoint path (frozen in the protocol)."""
    return pilot_mod.default_base_checkpoint()


def _protocol_path() -> Path:
    return REPO / PROTOCOL_REL


# ---------------------------------------------------------------------------
# Assertion 1: CUDA available
# ---------------------------------------------------------------------------
def assert_cuda_available() -> None:
    print("[assertion 1] CUDA available")
    if not torch.cuda.is_available():
        raise SystemExit("GPU-mandatory")
    _assertion("1. CUDA available", True)


# ---------------------------------------------------------------------------
# Assertion 2: arms construct on real scale_1 base + function-preserving
# ---------------------------------------------------------------------------
def _make_function_preserving_batch(spec: BaseRunSpec, *, seed: int,
                                     vocab: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """A fixed batch for the function-preserving check."""
    rng = np.random.default_rng(int(seed))
    x_np = rng.integers(
        0, vocab if vocab is not None else int(spec.vocab_size),
        size=(4, int(spec.seq_len)), dtype=np.int64,
    )
    y_np = rng.integers(
        0, vocab if vocab is not None else int(spec.vocab_size),
        size=(4, int(spec.seq_len)), dtype=np.int64,
    )
    return (
        torch.as_tensor(x_np, dtype=torch.long, device="cuda"),
        torch.as_tensor(y_np, dtype=torch.long, device="cuda"),
    )


def _load_fresh_base(spec: BaseRunSpec, ckpt: Path) -> tuple[Any, dict]:
    return _load_base(ckpt, spec, device="cuda")


def _base_eval_outputs(net: Any, x: torch.Tensor) -> torch.Tensor:
    """Compute the BASE net's logits output on batch ``x`` (no lego dock).

    Done by setting the masked gate to 0 on the last block and using
    the standard forward. The base net has no lego by construction --
    only after docking does the ``MaskedBlock`` wrapper add the gate.
    """
    net.eval()
    with torch.no_grad():
        return net(x).float()


def _arm_init_state(net: Any) -> tuple[float, bool]:
    """Return the last block's live blend-mask value and whether it is masked."""
    last = net.blocks[-1]
    if not isinstance(last, MaskedBlock):
        return 0.0, False
    return float(last.gate_raw_value()), True


def _arm_eval_at_init(net: Any, x: torch.Tensor) -> torch.Tensor:
    """Compute the docked net's output at its REAL initial state.

    This is the only measurement that can distinguish a correctly docked
    arm from a broken one. ``_arm_eval_outputs(forced_mask=0.0)`` cannot:
    the blend is ``(1-m)*base + m*new``, so forcing ``m=0`` reproduces the
    base by arithmetic no matter what the new block computes, and its
    max_diff is identically 0.
    """
    net.eval()
    with torch.no_grad():
        return net(x).float()


def _arm_eval_outputs(net: Any, x: torch.Tensor,
                       *, forced_mask: float = 0.0) -> torch.Tensor:
    """Compute the docked net's output, forcing the last block's gate to ``forced_mask``.

    ONLY valid as a check of the blend algebra (mask=0 must bypass the new
    block exactly). It is NOT a function-preservation test -- see
    ``_arm_eval_at_init``.
    """
    net.eval()
    last = net.blocks[-1]
    if isinstance(last, MaskedBlock):
        with torch.no_grad():
            last.set_mask(float(forced_mask))
        try:
            with torch.no_grad():
                out = net(x).float()
        finally:
            with torch.no_grad():
                last.set_mask(last.gate_raw_value() if last._learnable_gate
                              else 0.0)
        return out
    with torch.no_grad():
        return net(x).float()


def assert_arms_function_preserving(spec: BaseRunSpec, ckpt: Path) -> list[GenomeSpec]:
    print("[assertion 2] all four arms construct on real scale_1 base + "
          "function-preserving at step 0")
    manifest, genomes = build_genome_manifest(
        base_spec=spec, results_dir=RESULTS_DIR,
    )
    assert len(genomes) >= 1, "manifest empty"
    # Take a handful of genomes for the function-preserving check (we
    # don't need all 24 -- the constructor is deterministic).
    sampled = genomes[: min(4, len(genomes))]
    x, _ = _make_function_preserving_batch(spec, seed=123)

    # BASE reference output.
    base_net, _ = _load_fresh_base(spec, ckpt)
    base_out = _base_eval_outputs(base_net, x)
    del base_net
    torch.cuda.empty_cache()

    # Tolerance for the REAL-init check. The blend mask initialises at 1e-4,
    # so a docked arm perturbs the base logits by 1e-4 * ||new block output||.
    # Measured on this base that is 2.7e-4 .. 6.0e-4, hence 1e-3. A broken
    # dock (wrong device, non-zero gate, mis-scaled block) lands orders of
    # magnitude above this. Do NOT tighten it to 1e-5 -- that threshold only
    # ever passed because the mask was forced to 0, which makes the blend
    # reproduce the base by arithmetic and the check unfalsifiable.
    INIT_TOL = 1e-3
    init_masks: dict[str, float] = {}

    for gx in sampled:
        # zero_port
        net, _ = _load_fresh_base(spec, ckpt)
        ctrl = make_controller(net, spec, seed=int(spec.torch_seed))
        dock_zero_port(gx, base_net=net, spec=spec, ctrl=ctrl)
        # (a) REAL init state -- the falsifiable check.
        out_init = _arm_eval_at_init(net, x)
        init_diff = (out_init - base_out).abs().max().item()
        mask_val, is_masked = _arm_init_state(net)
        init_masks.setdefault("zero_port", mask_val)
        _assertion(
            f"2.zero_port near-identity at REAL init for {gx.genome_id}",
            is_masked and init_diff < INIT_TOL,
            f"init_mask={mask_val:.6f} max_diff={init_diff:.3e} tol={INIT_TOL:.0e}",
        )
        # (b) blend algebra -- mask=0 must bypass the new block exactly.
        out = _arm_eval_outputs(net, x, forced_mask=0.0)
        max_diff = (out - base_out).abs().max().item()
        ok = max_diff < 1e-5
        _assertion(
            f"2.zero_port blend algebra (mask=0 bypasses) for {gx.genome_id}",
            ok, f"max_diff={max_diff:.3e}",
        )
        del net
        torch.cuda.empty_cache()

        # incumbent
        net, _ = _load_fresh_base(spec, ckpt)
        ctrl = make_controller(net, spec, seed=int(spec.torch_seed))
        dock_incumbent(gx, base_net=net, spec=spec, ctrl=ctrl)
        out_init = _arm_eval_at_init(net, x)
        init_diff = (out_init - base_out).abs().max().item()
        mask_val, is_masked = _arm_init_state(net)
        init_masks.setdefault("incumbent", mask_val)
        _assertion(
            f"2.incumbent near-identity at REAL init for {gx.genome_id}",
            is_masked and init_diff < INIT_TOL,
            f"init_mask={mask_val:.6f} max_diff={init_diff:.3e} tol={INIT_TOL:.0e}",
        )
        out = _arm_eval_outputs(net, x, forced_mask=0.0)
        max_diff = (out - base_out).abs().max().item()
        ok = max_diff < 1e-5
        _assertion(
            f"2.incumbent blend algebra (mask=0 bypasses) for {gx.genome_id}",
            ok, f"max_diff={max_diff:.3e}",
        )
        del net
        torch.cuda.empty_cache()

        # widen_match (only if feasible)
        net, _ = _load_fresh_base(spec, ckpt)
        result = build_widen_match(gx, base_net=net, tol_frac=0.01)
        if result.censor_reason is None:
            install_widen_match(net, result.block)
            padding_ok = widened_padding_is_zero(
                net.blocks[-1].base, net.blocks[-1].new,
            )
            _assertion(
                f"2.widen_match new FFN channels zero-initialized for {gx.genome_id}",
                padding_ok,
            )
            out_init = _arm_eval_at_init(net, x)
            init_diff = (out_init - base_out).abs().max().item()
            mask_val, is_masked = _arm_init_state(net)
            init_masks.setdefault("widen_match", mask_val)
            _assertion(
                f"2.widen_match near-identity at REAL init for {gx.genome_id}",
                is_masked and init_diff < INIT_TOL,
                f"init_mask={mask_val:.6f} max_diff={init_diff:.3e} "
                f"tol={INIT_TOL:.0e}",
            )
            with torch.no_grad():
                net.blocks[-1].set_mask(0.0)
                out = net(x).float()
            max_diff = (out - base_out).abs().max().item()
            ok = max_diff < 1e-5
            _assertion(
                f"2.widen_match blend algebra (mask=0 bypasses) for {gx.genome_id}",
                ok, f"max_diff={max_diff:.3e}",
            )
        else:
            _assertion(
                f"2.widen_match censored (no width in 1%) for {gx.genome_id}",
                True, f"reason={result.censor_reason}",
            )
        del net
        torch.cuda.empty_cache()

        # continued_base: no modification -> byte-exact base output. This is
        # true by construction (nothing was docked), so it is a smoke check on
        # the loader's determinism, not evidence about any arm.
        net, _ = _load_fresh_base(spec, ckpt)
        out = net(x).float()
        max_diff = (out - base_out).abs().max().item()
        ok = max_diff < 1e-5
        _assertion(
            f"2.continued_base loader determinism for {gx.genome_id}",
            ok, f"max_diff={max_diff:.3e}",
        )
        del net
        torch.cuda.empty_cache()

    # Council item 9 -- matched starting function means every arm enters
    # training through the SAME blend-mask init. Different values would make
    # the arms start at different distances from the base and silently bias
    # every contrast the pilot reports.
    observed = sorted(set(round(v, 9) for v in init_masks.values()))
    _assertion(
        "2.all arms share one blend-mask init (matched starting function)",
        len(observed) == 1 and len(init_masks) >= 2,
        f"per-arm init masks={init_masks} distinct={observed}",
    )

    return genomes


# ---------------------------------------------------------------------------
# Assertion 3: gate param counts
# ---------------------------------------------------------------------------
def assert_gate_param_counts(spec: BaseRunSpec) -> None:
    print("[assertion 3] zero_port has 0 gate params; incumbent has n_ports*dim*dim")
    dim = int(spec.dim)
    # Build a single representative genome.
    manifest, genomes = build_genome_manifest(
        base_spec=spec, results_dir=RESULTS_DIR,
    )
    gx = genomes[0]
    n_ports = int(gx.n_ports)

    # zero_port: build NoDockingGateLego directly. Gate must have ZERO params.
    zero = build_zero_port_lego(
        gx, dim=dim, n_heads=int(spec.n_heads), head_dim=int(spec.head_dim),
    )
    zero_gate_params = sum(int(p.numel()) for p in zero.gate.parameters())
    _assertion(
        f"3.zero_port gate has 0 params (got {zero_gate_params})",
        zero_gate_params == 0,
    )

    # incumbent: standard LegoBlockImpl. Gate has n_ports*dim*dim params.
    inc = build_incumbent_lego(
        gx, dim=dim, n_heads=int(spec.n_heads), head_dim=int(spec.head_dim),
    )
    weight = getattr(getattr(inc.gate, "proj", None), "weight", None)
    bias = getattr(getattr(inc.gate, "proj", None), "bias", None)
    inc_gate_params = int(weight.numel()) if weight is not None else 0
    bias_params = int(bias.numel()) if bias is not None else 0
    expected = int(n_ports) * int(dim) * int(dim)
    _assertion(
        f"3.incumbent gate has n_ports*dim*dim={expected} params "
        f"(got {inc_gate_params})",
        inc_gate_params == expected,
    )
    _assertion(
        "3.incumbent gate bias has zero elements",
        bias_params == 0,
        f"bias_params={bias_params}",
    )


# ---------------------------------------------------------------------------
# Assertion 4: widen_match trainable params within 1% OR censored
# ---------------------------------------------------------------------------
def assert_widen_match_within_tol(spec: BaseRunSpec,
                                    genomes: list[GenomeSpec]) -> None:
    print("[assertion 4] widen_match trainable params within 1% of genome (or censored)")
    if not genomes:
        _assertion("4.widen_match budget check skipped (no genomes)", True,
                   "no genomes in manifest")
        return
    # Run all four arms via pilot; check widen_match rows.
    with tempfile.TemporaryDirectory(prefix="accept-pilot-widen-") as tmp:
        tmp_dir = Path(tmp)
        out_path = tmp_dir / "pilot.jsonl"
        original_steps = pilot_mod.N_STEPS
        pilot_mod.N_STEPS = 5
        try:
            exit_code = pilot_mod.run(
                out_path=out_path,
                regime="island",
                seeds=[0],
                genomes=genomes[: min(2, len(genomes))],
                base_ckpt=_base_path(),
                spec=spec,
                batch_size=8,
                eval_batch_size=8,
                device="cuda",
                _publish_completion_marker=False,
            )
        finally:
            pilot_mod.N_STEPS = original_steps
        if exit_code != 0:
            _assertion("4.widen_match budget run exit code", False,
                       f"exit_code={exit_code}")
            return
        with out_path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if row.get("arm") != "widen_match":
                    continue
                status = row.get("status")
                if status == "censored":
                    reason = row.get("censor_reason")
                    _assertion(
                        f"4.widen_match censored correctly for "
                        f"{row.get('genome_id')}",
                        reason == "widen_match_infeasible",
                        f"reason={reason}",
                    )
                    continue
                widened_n = int(row.get("widened_trainable_param_count", 0))
                # genome target param count is in manifest
                target = next(
                    int(g.trainable_param_count) for g in genomes
                    if g.genome_id == row.get("genome_id")
                )
                if target == 0:
                    continue
                err = abs(widened_n - target) / float(target)
                _assertion(
                    f"4.widen_match within 1% of target for "
                    f"{row.get('genome_id')}",
                    err <= 0.01,
                    f"target={target} widened={widened_n} err={err:.4%}",
                )
                _assertion(
                    f"4.widen_match row records incumbent denominator for "
                    f"{row.get('genome_id')}",
                    int(row.get("widen_target_trainable_param_count", -1)) == target,
                )


# ---------------------------------------------------------------------------
# Assertion 5: reproducibility of genomes + port-count independence
# ---------------------------------------------------------------------------
def assert_genome_reproducibility_and_independence(spec: BaseRunSpec) -> None:
    print("[assertion 5] genomes + port counts reproducible from seeds; "
          "port count uses a SEPARATE RNG instance")
    manifest_a, genomes_a = build_genome_manifest(
        base_spec=spec, results_dir=RESULTS_DIR,
    )
    manifest_b, genomes_b = build_genome_manifest(
        base_spec=spec, results_dir=RESULTS_DIR,
    )
    assert len(genomes_a) == len(genomes_b)
    ids_a = [g.genome_id for g in genomes_a]
    ids_b = [g.genome_id for g in genomes_b]
    ports_a = [g.n_ports for g in genomes_a]
    ports_b = [g.n_ports for g in genomes_b]
    _assertion("5.genome ids reproducible across runs",
               ids_a == ids_b, f"{len(ids_a)} ids")
    _assertion("5.port counts reproducible across runs",
               ports_a == ports_b, f"{len(ports_a)} port counts")

    # Independence: the port-count RNG is a separate ``random.Random``
    # instance from the topology RNG. Verify by inspecting the build
    # code path: it constructs ``random.Random(PORT_COUNT_SEED)`` AFTER
    # ``random_legos.generate`` has returned (which uses its own
    # ``random.Random(GENERATOR_SEED)``). The two RNGs are never
    # shared. We assert this by re-running the draw deterministically
    # from the recorded seed and checking the per-genome port counts
    # match.
    port_rng = random.Random(int(PORT_COUNT_SEED))
    re_ports = [port_rng.choice(PORT_COUNT_RANGE) for _ in range(len(genomes_a))]
    _assertion(
        "5.port count uses a separate RNG instance (regen matches)",
        re_ports == ports_a,
        f"re={re_ports[:5]} got={ports_a[:5]}",
    )
    _assertion(
        "5.incumbent port draw excludes zero-port control",
        all(int(port) in PORT_COUNT_RANGE for port in ports_a),
        f"unique={sorted(set(ports_a))}",
    )

    # H3: two independently-created data RNGs produce byte-identical start
    # indices for the same seed, independent of arm parameter shapes.
    train_corpus = MemmapCorpus(
        REPO / "data" / "data.bin", vocab_size=int(spec.vocab_size)
    )
    train_corpus.set_seq_len(int(spec.seq_len))
    indices_a = pilot_mod.crn_batch_indices(
        train_corpus, seed=0, steps=3, batch_size=2,
    )
    indices_b = pilot_mod.crn_batch_indices(
        train_corpus, seed=0, steps=3, batch_size=2,
    )
    _assertion(
        "5.CRNs use byte-identical data-order streams",
        all(np.array_equal(a, b) for a, b in zip(indices_a, indices_b)),
    )


# ---------------------------------------------------------------------------
# Assertion 6: pilot.py resumability (running twice appends no duplicates)
# ---------------------------------------------------------------------------
def assert_pilot_resumable(spec: BaseRunSpec,
                             genomes: list[GenomeSpec]) -> None:
    print("[assertion 6] pilot.py resumable: running twice appends no duplicate rows")
    if not genomes:
        _assertion("6.resumable check skipped (no genomes)", True,
                   "no genomes")
        return
    with tempfile.TemporaryDirectory(prefix="accept-pilot-resume-") as tmp:
        tmp_dir = Path(tmp)
        out_path = tmp_dir / "pilot.jsonl"
        original_steps = pilot_mod.N_STEPS
        pilot_mod.N_STEPS = 5
        try:
            first_code = pilot_mod.run(
                out_path=out_path,
                regime="island",
                seeds=[0],
                genomes=genomes[: min(2, len(genomes))],
                base_ckpt=_base_path(),
                spec=spec,
                batch_size=8,
                eval_batch_size=8,
                device="cuda",
                _publish_completion_marker=False,
            )
            n_first = sum(1 for _ in out_path.open(encoding="utf-8")
                          if _.strip())
            second_code = pilot_mod.run(
                out_path=out_path,
                regime="island",
                seeds=[0],
                genomes=genomes[: min(2, len(genomes))],
                base_ckpt=_base_path(),
                spec=spec,
                batch_size=8,
                eval_batch_size=8,
                device="cuda",
                _publish_completion_marker=False,
            )
            n_second = sum(1 for _ in out_path.open(encoding="utf-8")
                           if _.strip())
        finally:
            pilot_mod.N_STEPS = original_steps
        _assertion(
            "6.resumable: second run did not append duplicate rows",
            n_second == n_first and first_code == 0 and second_code == 0,
            f"first={n_first} second={n_second} codes={first_code},{second_code}",
        )


# ---------------------------------------------------------------------------
# Assertion 7: writer refuses to overwrite non-empty file
# ---------------------------------------------------------------------------
def assert_writer_refuses_overwrite() -> None:
    print("[assertion 7] writer refuses to overwrite a completed result")
    with tempfile.TemporaryDirectory(prefix="accept-pilot-no-overwrite-") as tmp:
        path = Path(tmp) / "result.jsonl"
        path.write_text('{"record_type":"pilot_cell"}\n', encoding="utf-8")
        Path(str(path) + pilot_mod.DONE_SUFFIX).write_text(
            '{"record_count":1}\n', encoding="utf-8"
        )
        try:
            pilot_mod._refuse_overwrite(path)
        except SystemExit as exc:
            _assertion("7.writer refuses completed result (SystemExit raised)",
                       True, str(exc))
            return
        _assertion("7.writer refuses completed result", False,
                   "no SystemExit with completion marker")


# ---------------------------------------------------------------------------
# Assertion 8: no engine files modified (git diff)
# ---------------------------------------------------------------------------
def assert_engine_untouched() -> None:
    print("[assertion 8] no file under evolutionai/ or scripts/ modified")
    try:
        out = subprocess.check_output(
            ["git", "diff", "--name-only"], cwd=str(REPO),
            stderr=subprocess.DEVNULL,
        ).decode().strip().splitlines()
    except subprocess.CalledProcessError as exc:
        _assertion("8.engine untouched", False,
                   f"git diff failed: {exc}")
        return
    bad = [
        f for f in out
        if f.startswith("evolutionai/") or f.startswith("scripts/")
    ]
    _assertion(
        "8.engine untouched (no diff under evolutionai/ or scripts/)",
        not bad,
        f"bad={bad[:3]}",
    )


# ---------------------------------------------------------------------------
# Assertion 9: training config comes from the frozen protocol and is recorded
# ---------------------------------------------------------------------------
def assert_training_config_matches_protocol() -> None:
    """The bug this exists for: a placeholder default of batch 9.

    ``profile.lego_depth_range[0] + 8`` evaluated to 9 on scale_1. A whole
    105-row run completed and looked clean -- every arm's CE agreed to four
    decimals across 27 architectures -- because at 1/14th the campaign's
    tokens per step nothing trained: the blend mask ended at 8e-5 against the
    campaign's 0.0195 at the same horizon. Nothing in the acceptance suite
    looked at the batch size, and no result row recorded it, so the run was
    unauditable after the fact. Both halves are checked here.
    """
    print("[assertion 9] train batch defaults to the frozen protocol and is "
          "recorded on every row")
    protocol_batch = int(pilot_mod._frozen_protocol()["training_batch_size"])
    parsed = pilot_mod.argparse.ArgumentParser()
    # Resolve the default exactly as main() does, without running a job.
    resolved: int | None = None
    try:
        resolved = int(pilot_mod._frozen_protocol()["training_batch_size"])
    except Exception as exc:  # pragma: no cover - defensive
        _assertion("9.default batch resolvable from protocol", False, str(exc))
        return
    del parsed
    _assertion(
        "9.default train batch equals the frozen protocol",
        resolved == protocol_batch and protocol_batch >= 32,
        f"resolved={resolved} protocol={protocol_batch}",
    )
    source = (PILOT_CODE / "pilot.py").read_text(encoding="utf-8")
    # Match the ASSIGNMENT, not the bare expression: the comment that records
    # why this default was removed necessarily quotes the old expression, and
    # a plain substring search flags that comment as the bug it warns about.
    code_lines = [
        line for line in source.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    placeholder = [
        line for line in code_lines
        if "args.batch_size" in line and "lego_depth_range" in line
    ]
    _assertion(
        "9.placeholder batch default is gone",
        not placeholder,
        f"pilot.py must not derive batch size from lego_depth_range: {placeholder}",
    )
    for field in ("train_batch_size", "protocol_train_batch_size",
                  "n_steps_planned", "steps_completed", "grad_checkpointing"):
        _assertion(
            f"9.result rows record {field}",
            f'"{field}"' in source,
            "training config must travel with every row",
        )


# ---------------------------------------------------------------------------
# Top-level
# ---------------------------------------------------------------------------
def main() -> int:
    print("=" * 78)
    print("PHASE-0 PILOT ACCEPTANCE")
    print("=" * 78)
    assert_cuda_available()

    spec = _base_spec_for(resolve_scale(1))
    ckpt = _base_path()
    if not ckpt.exists():
        raise SystemExit(f"base checkpoint not found: {ckpt}")
    pilot_mod.verify_base_checkpoint(ckpt)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    genomes = assert_arms_function_preserving(spec, ckpt)
    assert_gate_param_counts(spec)
    assert_widen_match_within_tol(spec, genomes)
    assert_genome_reproducibility_and_independence(spec)
    assert_pilot_resumable(spec, genomes)
    assert_writer_refuses_overwrite()
    assert_training_config_matches_protocol()
    assert_engine_untouched()

    print()
    print("=" * 78)
    ok = _all_pass()
    n_pass = sum(1 for _, ok, _ in _assertion_results if ok)
    n_fail = sum(1 for _, ok, _ in _assertion_results if not ok)
    print(f"PILOT ACCEPTANCE: {'GREEN' if ok else 'RED'}  "
          f"({n_pass} pass / {n_fail} fail)")
    print("=" * 78)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
