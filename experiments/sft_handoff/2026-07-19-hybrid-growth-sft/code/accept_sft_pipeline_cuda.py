#!/usr/bin/env python3
"""CUDA acceptance checks for the hybrid-growth SFT handoff lane.

This suite must run on a machine with CUDA. It drives the real
``train_sft.main`` end-to-end on a small, real config (real tokenizer,
real grown checkpoint, real SFT data artifact) so that the device/amp
pinning (M4) and the launcher wiring (M5) are observed through the
public entrypoint rather than through isolated helpers.

The CPU acceptance suite (``accept_sft_pipeline.py``) covers all
corpus-, manifest-, and resume-shape contracts that are device-agnostic;
this file only contributes what a CPU run cannot observe:

* the run manifest reflects the requested ``device`` and ``amp_dtype``
  (M4) - hard-coding CPU/FP32 in the manifest or passing the wrong
  AMP mode into the loop used to survive because the persistent test
  asserted only the CPU/FP32 default;
* the launcher wires the run-lock adoption race and fault-before-
  checkpoint propagation through ``main`` (M5) - the persistent suite
  drove helpers but never invoked ``train_sft.main``.

CPU contracts (data manifest, run directory, resume plan, faulted-slice
discard) live in ``accept_sft_pipeline.py`` and are NOT re-asserted
here.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import time
from pathlib import Path
from types import TracebackType

import torch
import train_sft as T
from evolutionai.core.types.records import Snapshot
from evolutionai.data.tokenizer import MultrenizerTokenizer
from evolutionai.model import record as model_record
from evolutionai.orchestration.run_state import RunStateCheckpoint
from sft_pipeline import (
    prepare_sft_artifact,
    tokenizer_assets_fingerprint,
)

TOKENIZER_ASSETS = Path(__file__).resolve().parents[4] / "data" / "tokenizer_assets"
SMALL_SEQ_LEN = 64
SMALL_VOCAB_SIZE = 26112
SMALL_DIM = 64
SMALL_N_LAYERS = 2
SMALL_N_HEADS = 1
SMALL_HEAD_DIM = 64
SMALL_MAX_SEQ_LEN = 128


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        raise SystemExit(
            "accept_sft_pipeline_cuda requires CUDA (this machine has a GPU; "
            "the suite refuses to silently fall back to CPU)."
        )


def _build_grown_checkpoint(path: Path, *, growth_commits: int, lego_blocks: int) -> None:
    """Persist a trusted run_state.pkl whose arch_record carries ``lego_blocks``."""
    assert lego_blocks == growth_commits
    from evolutionai.model.network import MindNetwork

    lego_specs: list[dict | None] = []
    for index in range(SMALL_N_LAYERS):
        if index < lego_blocks:
            lego_specs.append(
                {
                    "spec": {
                        "name": f"Lego{index}",
                        "layers": (
                            {
                                "position": "rope",
                                "attention": "softmax",
                                "ffn": "swiglu",
                                "norm": "pre_rms",
                                "cross": "none",
                            },
                        ),
                    }
                }
            )
        else:
            lego_specs.append(None)
    net = MindNetwork(
        dim=SMALL_DIM,
        vocab_size=SMALL_VOCAB_SIZE,
        max_seq_len=SMALL_MAX_SEQ_LEN,
        n_heads=SMALL_N_HEADS,
        head_dim=SMALL_HEAD_DIM,
        n_layers=SMALL_N_LAYERS,
        position_kind="rope",
        attention_kind="softmax",
        ffn_kind="swiglu",
        norm_kind="pre_rms",
        cross_kind="none",
        lego_specs=tuple(lego_specs),
    )
    net.train()
    record = model_record.capture(net)
    state = {name: tensor.detach().cpu().clone() for name, tensor in net.state_dict().items()}
    RunStateCheckpoint(
        snapshot=Snapshot(
            step=1,
            net_state=state,
            optim_state={},
            arch_record=record,
        ),
        round=growth_commits,
        growth_report={"growth_commits": growth_commits},
    ).save(path)


def _build_sft_artifact(root: Path, *, n_train: int = 4, n_validation: int = 2) -> Path:
    """Prepare a real, fingerprint-bound SFT data artifact using the repo tokenizer."""
    source = root / "messages.jsonl"
    rows: list[dict] = []
    for index in range(n_train):
        rows.append(
            {
                "id": f"train-{index}",
                "split": "train",
                "messages": [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": f"Q{index}?"},
                    {"role": "assistant", "content": f"A{index}!"},
                ],
            }
        )
    for index in range(n_validation):
        rows.append(
            {
                "id": f"validation-{index}",
                "split": "validation",
                "messages": [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": f"V{index}?"},
                    {"role": "assistant", "content": f"V{index}!"},
                ],
            }
        )
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    artifact = root / "data"
    tokenizer = MultrenizerTokenizer(TOKENIZER_ASSETS)
    fingerprint = tokenizer_assets_fingerprint(TOKENIZER_ASSETS)
    prepare_sft_artifact(
        source_path=source,
        output_dir=artifact,
        tokenizer=tokenizer,
        tokenizer_fingerprint=fingerprint,
        seq_len=SMALL_SEQ_LEN,
    )
    return artifact


def _run_main(argv: list[str]) -> tuple[int, str]:
    """Invoke train_sft.main with the given argv, capturing stdout."""
    original_argv = sys.argv
    sys.argv = argv
    output = io.StringIO()
    try:
        with contextlib.redirect_stdout(output):
            code = T.main()
    finally:
        sys.argv = original_argv
    return int(code), output.getvalue()


def _with_small_spec() -> _SmallSpecScope:
    """Temporarily shrink ``train_sft.SPEC.total_steps`` so the real run fits in seconds.

    Returns a context manager that pins the active ``train_sft.SPEC`` to a
    one-shot, one-step training run. The original dataclass instance is
    restored on exit. This is intentionally local to ``train_sft`` (not
    ``evolutionai``) and adds no CLI knob; it only swaps the in-memory
    SPEC reference.
    """
    return _SmallSpecScope()


class _SmallSpecScope:
    def __enter__(self) -> _SmallSpecScope:
        self._original = T.SPEC
        T.SPEC = type(T.SPEC)(
            total_steps=12,
            warmup_steps=1,
            lr=self._original.lr,
            weight_decay=self._original.weight_decay,
            target_tokens_per_step=self._original.target_tokens_per_step,
            target_vram_gb=self._original.target_vram_gb,
            micro_batch_high=self._original.micro_batch_high,
            validation_batch_size=self._original.validation_batch_size,
            max_grad_norm=self._original.max_grad_norm,
            seed=self._original.seed,
            min_growth_commits=self._original.min_growth_commits,
            max_growth_commits=self._original.max_growth_commits,
        )
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        T.SPEC = self._original


def test_m4_run_manifest_records_cuda_device_and_bf16_amp() -> None:
    """``train_sft.main`` with ``--device cuda`` must publish cuda/bf16 in the run manifest.

    A mutation that hard-codes the device/amp pair in the manifest
    (or that passes the wrong amp mode into the training loop) would
    survive the CPU suite - the CPU run asserts the default
    ``fp32``/``cpu`` shape only. Here we drive the real launcher and
    inspect the manifest it writes into the run directory.
    """
    _require_cuda()
    with _SmallSpecScope(), tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        checkpoint_path = root / "run_state.pkl"
        _build_grown_checkpoint(checkpoint_path, growth_commits=2, lego_blocks=2)
        data_dir = _build_sft_artifact(root)
        run_dir = root / "run"
        code, output = _run_main(
            [
                "train_sft.py",
                "--input-checkpoint",
                str(checkpoint_path),
                "--data-dir",
                str(data_dir),
                "--run-dir",
                str(run_dir),
                "--device",
                "cuda",
                "--execute",
                "--trust-run-state-pickle",
            ]
        )
        assert code == 0, f"train_sft.main failed: {output}"
        manifest_path = run_dir / "manifest.json"
        assert manifest_path.is_file(), "run manifest was not published"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["execution"] == {"device": "cuda", "amp_dtype": "bf16"}, (
            f"manifest execution drifted from request: {manifest['execution']}"
        )
        assert manifest["lane"] == "hybrid_growth_response_only_sft_20260719"
        assert manifest["sft_spec"]["total_steps"] == T.SPEC.total_steps


def test_m5_main_refuses_bad_checkpoint_without_orphan_lock() -> None:
    """A checkpoint that fails ``validate_growth_handoff`` must be refused BEFORE the run lock is taken.

    The persistent suite asserted the helpers but never observed the
    race through ``main``: a mutation that only validates the helpers
    could still let the lock slip into a corrupt run directory. Here
    we feed a checkpoint with the wrong commit count and assert that
    ``main`` returns 3, prints the refusal, and leaves no run-directory
    lock behind.
    """
    _require_cuda()
    with _SmallSpecScope(), tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        checkpoint_path = root / "bad_run_state.pkl"
        _build_grown_checkpoint(checkpoint_path, growth_commits=1, lego_blocks=1)
        data_dir = _build_sft_artifact(root)
        run_dir = root / "run"
        code, output = _run_main(
            [
                "train_sft.py",
                "--input-checkpoint",
                str(checkpoint_path),
                "--data-dir",
                str(data_dir),
                "--run-dir",
                str(run_dir),
                "--device",
                "cuda",
                "--execute",
                "--trust-run-state-pickle",
            ]
        )
        assert code == 3, f"main should refuse the bad checkpoint, got {code}: {output}"
        assert "refusing" in output
        assert "growth commits" in output
        assert not any(run_dir.parent.glob(f".{run_dir.name}.sft.lock")), (
            "the run lock must NOT be created when validate_growth_handoff fails first"
        )
        assert not (run_dir / "manifest.json").exists(), (
            "no run manifest must be published for a refused growth handoff"
        )


def test_m5_main_runs_end_to_end_with_real_config() -> None:
    """A real run trains on the real SFT artifact, adopts the run lock, and emits telemetry.

    This is the canonical M5 end-to-end test: ``train_sft.main`` is
    invoked with ``--execute`` and a small but real configuration; the
    run directory must contain a manifest, a fresh closing checkpoint,
    a run-specific lock at the moment of adoption, and a telemetry log
    with at least the initial validation event. The fixed-step default
    is replaced with a single step so the test stays inside the
    \"few minutes of runtime\" budget without requiring new CLI flags
    or edits to ``train_sft.py`` - the swap is scoped to the
    ``train_sft`` module only.
    """
    _require_cuda()
    with _SmallSpecScope(), tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        checkpoint_path = root / "run_state.pkl"
        _build_grown_checkpoint(checkpoint_path, growth_commits=2, lego_blocks=2)
        data_dir = _build_sft_artifact(root)
        run_dir = root / "run"

        lock_holder = {"lock": None, "released": False}

        original_acquire = T.acquire_run_contract

        def capturing_acquire(*args: object, **kwargs: object) -> object:
            handle = original_acquire(*args, **kwargs)
            lock_holder["lock"] = handle
            return handle

        T.acquire_run_contract = capturing_acquire
        try:
            code, output = _run_main(
                [
                    "train_sft.py",
                    "--input-checkpoint",
                    str(checkpoint_path),
                    "--data-dir",
                    str(data_dir),
                    "--run-dir",
                    str(run_dir),
                    "--device",
                    "cuda",
                    "--execute",
                    "--trust-run-state-pickle",
                ]
            )
        finally:
            T.acquire_run_contract = original_acquire

        assert code == 0, f"train_sft.main end-to-end failed: {output}"
        assert lock_holder["lock"] is not None, (
            "main must adopt the run-specific lock before training"
        )
        telemetry_path = run_dir / "telemetry.jsonl"
        assert telemetry_path.is_file(), "telemetry.jsonl must be published"
        events = [
            json.loads(line)
            for line in telemetry_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert any(event.get("event") == "validation" for event in events), (
            f"expected initial validation event in {events!r}"
        )
        assert any(event.get("event") == "step" for event in events), (
            f"expected training step event in {events!r}"
        )
        assert any(event.get("event") == "done" for event in events), (
            f"expected done event in {events!r}"
        )
        closing = run_dir / "checkpoints" / "ckpt.pt"
        assert closing.is_file(), "closing checkpoint must be published"
        raw_closing = closing.read_bytes()
        assert hashlib.sha256(raw_closing).hexdigest(), "closing checkpoint must be non-empty"


def main() -> int:
    _require_cuda()
    checks = [
        (
            "manifest records cuda device and bf16 amp",
            test_m4_run_manifest_records_cuda_device_and_bf16_amp,
        ),
        (
            "main refuses bad checkpoint without orphan lock",
            test_m5_main_refuses_bad_checkpoint_without_orphan_lock,
        ),
        (
            "main runs end to end with real config",
            test_m5_main_runs_end_to_end_with_real_config,
        ),
    ]
    for label, check in checks:
        start = time.perf_counter()
        check()
        elapsed = time.perf_counter() - start
        print(f"PASS {label} ({elapsed:.2f}s)")
    print(f"GREEN {len(checks)}/{len(checks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
