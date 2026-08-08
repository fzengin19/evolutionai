"""Base-run spec + launcher tests (base plan F0-8).

Locks: spec immutability; spec constants == the module constants they
mirror; the launcher and grow.py build byte-identical architectures
through the one shared build function; the rank-192 param count; the
token-budget -> steps math; the launch refusals (unset lr, bad manifest);
the two-flags-only CLI; the pre-registered saturation report; the data
manifest write/verify/tamper cycle; and a tiny GPU end-to-end run with
resume through the real launcher.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from evolutionai.config.base_run import BASE_RUN_SPEC
from evolutionai.data.manifest import ManifestError, verify_manifest, write_manifest
from evolutionai.orchestration.wiring import build_base_network

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _load_script(name: str):
    path = PROJECT_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_script_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[f"_script_{name}"] = module
    spec.loader.exec_module(module)
    return module


# -- mamba2 fused preflight (perf plan P1) -------------------------------


@pytest.mark.integration
def test_mamba2_fused_preflight_passes_on_gpu() -> None:
    """On the target GPU env the fused preflight must report ready.

    The launcher refuses to start a mamba2-bearing base run on the
    pure-PyTorch fallback; this locks the happy path in the actual
    environment the long run uses (fused mamba_ssm + CUDA). The
    refusal message contract is covered by the helper's docstring;
    simulating a missing kernel would require patching production
    symbols, which the repo forbids.
    """
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA required: preflight is a GPU contract")
    from evolutionai.model.axes.attention.mamba2 import fused_ssd_available

    if not fused_ssd_available():
        pytest.skip("mamba_ssm not installed in this env; fused leg elsewhere")
    module = _load_script("train_base")
    assert module._mamba2_fused_preflight() is None


# -- spec ---------------------------------------------------------------


@pytest.mark.integration
def test_spec_is_immutable() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        BASE_RUN_SPEC.dim = 512  # type: ignore[misc]


@pytest.mark.integration
def test_spec_mirrors_the_module_constants() -> None:
    """The spec's recorded constants must equal the code-site constants."""
    from evolutionai.model.axes.attention import sparse
    from evolutionai.training import fixed_val_stream as fvs
    from evolutionai.training import loop as loop_mod
    from evolutionai.training import periodic_checkpoint as pc

    assert BASE_RUN_SPEC.sparse_window == sparse.WINDOW
    assert BASE_RUN_SPEC.sparse_anchor_period == sparse.ANCHOR_PERIOD
    assert BASE_RUN_SPEC.val_batches == fvs.VAL_BATCHES
    assert BASE_RUN_SPEC.val_batch_size == fvs.VAL_BATCH_SIZE
    assert BASE_RUN_SPEC.val_stream_seed == fvs.VAL_STREAM_SEED
    assert BASE_RUN_SPEC.ckpt_interval_s == pc.SAVE_INTERVAL_S
    assert BASE_RUN_SPEC.ckpt_keep == pc.KEEP_LAST
    assert BASE_RUN_SPEC.grad_telemetry_every == loop_mod.GRAD_TELEMETRY_EVERY
    assert BASE_RUN_SPEC.n_heads * BASE_RUN_SPEC.head_dim == BASE_RUN_SPEC.dim


@pytest.mark.integration
def test_full_spec_param_count_is_pinned() -> None:
    """dim448 / 16L / rank320 full-active builds to exactly 57,364,307 params."""
    net = build_base_network(BASE_RUN_SPEC)
    assert int(net.num_params) == 57_364_307 == BASE_RUN_SPEC.expected_param_count


@pytest.mark.integration
def test_launcher_and_grow_build_byte_identical_networks() -> None:
    """grow.py's hybrid path goes through the SAME shared build function."""
    grow = _load_script("grow")
    small = replace(
        BASE_RUN_SPEC, dim=128, n_layers=6, n_heads=2,
        vocab_size=256, seq_len=64, expected_param_count=0,
    )
    torch.manual_seed(7)
    ours = build_base_network(small)
    torch.manual_seed(7)
    theirs = grow._build_model(vocab_size=256, seq_len=64, dim=128, n_layers=6)
    a, b = ours.state_dict(), theirs.state_dict()
    assert a.keys() == b.keys()
    for key in a:
        assert torch.equal(a[key], b[key]), key


# -- steps math ----------------------------------------------------------


@pytest.mark.integration
def test_steps_for_budget_math() -> None:
    tb = _load_script("train_base")
    assert tb.steps_for_budget(100, 10) == 10
    assert tb.steps_for_budget(101, 10) == 11  # ceil: last step may overshoot
    assert tb.steps_for_budget(1, 10) == 1
    with pytest.raises(ValueError):
        tb.steps_for_budget(100, 0)


# -- manifest --------------------------------------------------------------


@pytest.mark.integration
def test_manifest_round_trip_and_tamper_detection(tmp_path) -> None:
    data = tmp_path / "data.bin"
    data.write_bytes(np.arange(5000, dtype=np.uint16).tobytes())
    dev = tmp_path / "dev.bin"
    dev.write_bytes(np.arange(1000, dtype=np.uint16).tobytes())
    write_manifest(
        tmp_path,
        files={"train_bin": data, "dev_bin": dev},
        meta={"note": "test corpus"},
    )
    payload = verify_manifest(tmp_path)
    assert set(payload["files"]) == {"train_bin", "dev_bin"}
    # Tamper: flip bytes -> verification must hard-fail.
    raw = bytearray(data.read_bytes())
    raw[100] ^= 0xFF
    data.write_bytes(bytes(raw))
    with pytest.raises(ManifestError, match="digest mismatch"):
        verify_manifest(tmp_path)


@pytest.mark.integration
def test_manifest_missing_is_refused(tmp_path) -> None:
    with pytest.raises(ManifestError, match="refuses to start"):
        verify_manifest(tmp_path)


@pytest.mark.integration
def test_manifest_pins_files_in_subdirectories(tmp_path) -> None:
    """Regression: tokenizer_assets/tokenizer.model must resolve on verify."""
    sub = tmp_path / "tokenizer_assets"
    sub.mkdir()
    model = sub / "tokenizer.model"
    model.write_bytes(b"spm-model-bytes")
    data = tmp_path / "data.bin"
    data.write_bytes(b"\x00\x01" * 100)
    write_manifest(tmp_path, files={"train_bin": data, "tokenizer_model": model})
    payload = verify_manifest(tmp_path)
    assert payload["files"]["tokenizer_model"]["path"] == "tokenizer_assets/tokenizer.model"
    with pytest.raises(ManifestError, match="outside"):
        write_manifest(tmp_path, files={"rogue": Path("/etc/hostname")})


# -- CLI ----------------------------------------------------------------------


@pytest.mark.integration
def test_cli_accepts_only_run_dir() -> None:
    tb = _load_script("train_base")
    args = tb.parse_args(["--run-dir", "runs/base/main"])
    assert args.run_dir == Path("runs/base/main")
    with pytest.raises(SystemExit):
        tb.parse_args([])  # --run-dir is required
    # No --resume flag exists: resume is automatic (No Knob Creep).
    for forbidden in (
        ["--resume"], ["--lr", "0.1"], ["--steps", "5"], ["--batch-size", "4"],
    ):
        with pytest.raises(SystemExit):
            tb.parse_args(["--run-dir", "r", *forbidden])


@pytest.mark.integration
def test_resume_spec_conflict_exempts_checkpoint_housekeeping() -> None:
    """Resume is allowed across a checkpoint-housekeeping edit (ckpt_keep /
    ckpt_interval_s) but still refused for any run-defining change."""
    tb = _load_script("train_base")
    base = dataclasses.asdict(BASE_RUN_SPEC)

    # identical spec -> no conflict, resume proceeds
    assert tb._resume_spec_conflict(dict(base), dict(base)) is False

    # ONLY checkpoint-housekeeping differs -> no conflict (the real scenario:
    # ckpt_keep 2 -> 0 to keep every checkpoint; a longer save interval too)
    saved = {**base, "ckpt_keep": 2, "ckpt_interval_s": 1800.0}
    current = {**base, "ckpt_keep": 0, "ckpt_interval_s": 5400.0}
    assert tb._resume_spec_conflict(saved, current) is False

    # a run-defining change STILL refuses, each on its own
    for field, bad in (("lr", 0.02), ("seq_len", 512), ("dim", 384),
                       ("weight_decay", 0.1), ("torch_seed", 7)):
        assert tb._resume_spec_conflict({**base, field: bad}, dict(base)) is True

    # housekeeping-exempt does NOT rescue a real change ridden alongside it
    assert tb._resume_spec_conflict(
        {**base, "ckpt_keep": 2, "lr": 0.02}, {**base, "ckpt_keep": 0}
    ) is True

    # A deliberate finite-cap -> unbounded continuation is the one allowed
    # run-policy transition. It must be opt-in and must not permit arbitrary
    # target changes or an unbounded checkpoint of unknown provenance.
    unbounded = {**base, "target_tokens": None}
    assert tb._resume_spec_conflict(dict(base), unbounded) is True
    assert tb._resume_spec_conflict(
        dict(base), unbounded, allow_token_cap_removal=True
    ) is False
    assert tb._resume_spec_conflict(
        {**base, "target_tokens": base["target_tokens"] * 2},
        unbounded,
        allow_token_cap_removal=True,
    ) is False
    assert tb._resume_spec_conflict(
        {**base, "target_tokens": None},
        unbounded,
        allow_token_cap_removal=True,
    ) is False

    scale1_saved = {
        **base,
        "target_tokens": None,
        "micro_batch": 768,
        "lr": 0.005,
    }
    scale1_fallback = {**scale1_saved, "micro_batch": 736}
    assert tb._resume_spec_conflict(scale1_saved, scale1_fallback) is True
    assert tb._resume_spec_conflict(
        scale1_saved,
        scale1_fallback,
        allow_scale1_oom_batch_fallback=True,
    ) is False
    assert tb._resume_spec_conflict(
        scale1_saved,
        {**scale1_fallback, "lr": 0.004},
        allow_scale1_oom_batch_fallback=True,
    ) is True

    # a missing / old-format saved spec is always a conflict (safe default)
    assert tb._resume_spec_conflict(None, dict(base)) is True
    assert tb._resume_spec_conflict("not-a-dict", dict(base)) is True


@pytest.mark.integration
def test_closing_checkpoint_copy_uses_numbered_step_name(tmp_path) -> None:
    tb = _load_script("train_base")
    closing = tmp_path / "ckpt.pt"
    closing.write_bytes(b"checkpoint-bytes")

    numbered = tmp_path / tb._step_ckpt_name(157204)
    out = tb._atomic_copy(closing, numbered)

    assert out == numbered
    assert numbered.name == "ckpt_step_0000157204.pt"
    assert numbered.read_bytes() == closing.read_bytes()


@pytest.mark.integration
def test_launch_refused_while_lr_unset(tmp_path) -> None:
    """The spec ships with lr=None until the eta-sweep winner is committed."""
    tb = _load_script("train_base")
    if BASE_RUN_SPEC.lr is not None:
        pytest.skip("eta-sweep winner already committed; refusal path is historical")
    assert tb.main(["--run-dir", str(tmp_path / "run")]) == 2


# -- saturation rule -----------------------------------------------------------


@pytest.mark.integration
def test_saturation_report_conditions() -> None:
    tb = _load_script("train_base")
    spec = replace(
        BASE_RUN_SPEC,
        min_tokens_before_freeze=800,
        saturation_window_tokens=200,
        saturation_improvement=0.003,
    )
    tokens_per_step = 10
    balanced = {"block_grad_rms": [1.0, 1.1, 0.9], "optimizer": {"xz_rel_dist": 0.01}}
    lopsided = {"block_grad_rms": [1.0, 5.0, 0.1], "optimizer": {"xz_rel_dist": 0.5}}
    flat = [(s, 2.0) for s in range(10, 101, 10)]  # 1000 tokens, no movement
    improving = [(s, 3.0 - 0.02 * s) for s in range(10, 101, 10)]

    fired = tb.saturation_report(spec, flat, tokens_per_step, balanced)
    assert fired["cond_val_flat"] and fired["cond_min_tokens"] and fired["cond_grad_balanced"]
    assert fired["rule_fired"] is True
    assert fired["xz_rel_dist"] == 0.01

    assert tb.saturation_report(spec, improving, tokens_per_step, balanced)["rule_fired"] is False
    assert tb.saturation_report(spec, flat, tokens_per_step, lopsided)["rule_fired"] is False
    early = [(s, 2.0) for s in range(10, 61, 10)]  # only 600 tokens consumed
    rep = tb.saturation_report(spec, early, tokens_per_step, balanced)
    assert rep["cond_min_tokens"] is False and rep["rule_fired"] is False
    assert tb.saturation_report(spec, [], tokens_per_step, None)["rule_fired"] is False


# -- tiny GPU end-to-end through the real launcher -----------------------------


@pytest.mark.integration
def test_end_to_end_tiny_run_and_resume(tmp_path, monkeypatch) -> None:
    if not torch.cuda.is_available():
        pytest.skip("GPU mandatory for the launcher end-to-end")
    tb = _load_script("train_base")
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rng = np.random.default_rng(0)
    (data_dir / "data.bin").write_bytes(
        rng.integers(0, 256, size=60_000).astype(np.uint16).tobytes()
    )
    (data_dir / "dev.bin").write_bytes(
        rng.integers(0, 256, size=20_000).astype(np.uint16).tobytes()
    )
    write_manifest(
        data_dir,
        files={"train_bin": data_dir / "data.bin", "dev_bin": data_dir / "dev.bin"},
        meta={"note": "tiny e2e corpus"},
    )
    tiny = replace(
        BASE_RUN_SPEC,
        dim=64, n_layers=2, n_heads=1, vocab_size=256, seq_len=32,
        factorized_emb_rank=16, lr=0.02, expected_param_count=0,
        target_tokens=2_000, min_tokens_before_freeze=1_000_000,
        saturation_window_tokens=500, eval_every_steps=5,
        autofit_target_vram_gb=2.0, autofit_micro_batch_high=4,
        ckpt_interval_s=0.0, val_batches=3, val_batch_size=2,
        # Tiny pinned batch: mb4 x accum2 x seq32 = 256 tok/step -> 8 steps
        # for the 2000-token budget, so a val event (every 5) fires. Exercises
        # the pinned-batch + grad-accum + compile production path end to end.
        micro_batch=4, accum_steps=2,
    )
    # expected_param_count=0 would refuse; measure the real count first.
    torch.manual_seed(tiny.torch_seed)
    tiny = replace(tiny, expected_param_count=int(build_base_network(tiny).num_params))

    run_dir = tmp_path / "run"
    assert tb.main(["--run-dir", str(run_dir)], spec=tiny) == 0
    telemetry = (run_dir / "telemetry.jsonl").read_text().splitlines()
    events = [json.loads(line) for line in telemetry]
    kinds = [e["event"] for e in events]
    assert "start" in kinds and "done" in kinds and "val" in kinds
    done = next(e for e in events if e["event"] == "done")
    assert done["consumed_tokens"] >= tiny.target_tokens
    closing_ckpt = run_dir / "checkpoints" / "ckpt.pt"
    numbered_ckpt = run_dir / "checkpoints" / f"ckpt_step_{int(done['final_step']):010d}.pt"
    assert closing_ckpt.exists()
    assert numbered_ckpt.exists()
    assert closing_ckpt.read_bytes() == numbered_ckpt.read_bytes()
    assert (run_dir / "manifest.json").exists()

    # Relaunch the SAME command against the SAME spec: resume is AUTOMATIC
    # (checkpoint present) -> already at target -> 0 extra steps.
    assert tb.main(["--run-dir", str(run_dir)], spec=tiny) == 0
    # Relaunch against an EDITED spec: the auto-detected checkpoint was
    # written under a different spec -> refused (never silently restarts).
    edited = replace(tiny, target_tokens=tiny.target_tokens * 2)
    assert tb.main(["--run-dir", str(run_dir)], spec=edited) == 2
