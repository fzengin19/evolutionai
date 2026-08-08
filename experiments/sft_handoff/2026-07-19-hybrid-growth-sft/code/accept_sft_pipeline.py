#!/usr/bin/env python3
"""CPU acceptance checks for the hybrid-growth SFT handoff lane."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import sft_pipeline as S
import torch
import train_sft as T
from evolutionai.core.types.kuark import KuarkConfig
from evolutionai.core.types.records import Snapshot
from evolutionai.model import record as model_record
from evolutionai.model.builder import ModelBuilder
from evolutionai.orchestration.run_state import RunStateCheckpoint
from sft_pipeline import (
    IGNORE_INDEX,
    SFTArrayCorpus,
    acquire_run_lock,
    batch_plan_from_extra,
    encode_conversation,
    inspect_checkpoint_path,
    load_model_for_sft,
    prepare_sft_artifact,
    select_resume_checkpoint,
    validate_growth_handoff,
    validate_segment_completion,
    validate_sft_artifact,
)
from train_sft import _CompleteValidationEvaluator


class _CharTokenizer:
    vocab_size = 512
    special_token_ids = {
        "<pad>": 0,
        "<s>": 1,
        "</s>": 2,
        "<|system|>": 3,
        "<|user|>": 4,
        "<|assistant|>": 5,
        "<|end|>": 6,
    }

    def encode(self, text: str) -> list[int]:
        if text in self.special_token_ids:
            return [self.special_token_ids[text]]
        return [7 + (ord(char) % 500) for char in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr((value - 3) % 500) for value in ids if value >= 3)


def _messages(answer: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": answer},
    ]


def test_response_only_mask() -> None:
    encoded = encode_conversation(_messages("Answer"), _CharTokenizer(), seq_len=96)
    assert encoded.inputs.shape == (96,)
    assert encoded.targets.shape == (96,)
    assert encoded.supervised_tokens > 0
    assert np.any(encoded.targets == IGNORE_INDEX)
    supervised = encoded.targets[encoded.targets != IGNORE_INDEX]
    assert 6 in supervised, "assistant <|end|> must be supervised"
    assert supervised[-1] == 2, "terminal EOS must be supervised"
    for role_id in (3, 4, 5):
        positions = np.flatnonzero(encoded.targets == role_id)
        assert all(encoded.targets[index] == IGNORE_INDEX for index in positions)

    unique = encode_conversation(
        [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "U"},
            {"role": "assistant", "content": "A"},
        ],
        _CharTokenizer(),
        seq_len=32,
    )
    supervised = set(unique.targets[unique.targets != IGNORE_INDEX].tolist())
    assert _CharTokenizer().encode("U")[0] not in supervised
    assert _CharTokenizer().encode("S")[0] not in supervised
    assert _CharTokenizer().encode("A")[0] in supervised


def test_overflow_is_rejected() -> None:
    try:
        encode_conversation(_messages("x" * 200), _CharTokenizer(), seq_len=32)
    except ValueError as exc:
        assert "exceeds seq_len" in str(exc)
    else:
        raise AssertionError("partial assistant answer was accepted")


def test_artifact_and_corpus() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / "messages.jsonl"
        rows = [
            {"id": "train-a", "split": "train", "messages": _messages("A")},
            {"id": "train-b", "split": "train", "messages": _messages("B")},
            {"id": "val-a", "split": "validation", "messages": _messages("C")},
        ]
        source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        artifact = root / "artifact"
        manifest = prepare_sft_artifact(
            source_path=source,
            output_dir=artifact,
            tokenizer=_CharTokenizer(),
            tokenizer_fingerprint="test-tokenizer",
            seq_len=64,
        )
        assert manifest["counts"] == {"train": 2, "validation": 1}
        corpus = SFTArrayCorpus(artifact, split="train")
        x, y = corpus.random_batch(2, np.random.default_rng(7))
        assert x.shape == y.shape == (2, 64)
        assert np.any(y == IGNORE_INDEX)
        assert np.any(y != IGNORE_INDEX)
        state = corpus.get_sampler_state()
        first = corpus.random_batch(2, np.random.default_rng(9))
        corpus.set_sampler_state(state)
        second = corpus.random_batch(2, np.random.default_rng(99))
        assert np.array_equal(first[0], second[0])
        assert np.array_equal(first[1], second[1])


def test_duplicate_content_across_splits_is_rejected() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / "messages.jsonl"
        source.write_text(
            json.dumps({"id": "a", "split": "train", "messages": _messages("A")})
            + "\n"
            + json.dumps({"id": "b", "split": "validation", "messages": _messages("A")})
            + "\n",
            encoding="utf-8",
        )
        try:
            prepare_sft_artifact(
                source_path=source,
                output_dir=root / "artifact",
                tokenizer=_CharTokenizer(),
                tokenizer_fingerprint="test-tokenizer",
                seq_len=64,
            )
        except ValueError as exc:
            assert "duplicate encoded conversation" in str(exc)
        else:
            raise AssertionError("duplicate content crossed the split boundary")


def test_encoded_duplicate_ignores_unused_metadata() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / "messages.jsonl"
        left = _messages("A")
        right = _messages("A")
        right[-1]["metadata"] = {"source": "different"}
        source.write_text(
            json.dumps({"id": "a", "split": "train", "messages": left})
            + "\n"
            + json.dumps({"id": "b", "split": "validation", "messages": right})
            + "\n",
            encoding="utf-8",
        )
        try:
            prepare_sft_artifact(
                source_path=source,
                output_dir=root / "artifact",
                tokenizer=_CharTokenizer(),
                tokenizer_fingerprint="test-tokenizer",
                seq_len=64,
            )
        except ValueError as exc:
            assert "duplicate encoded conversation" in str(exc)
        else:
            raise AssertionError("encoded duplicate crossed the split boundary")


def test_derived_split_requires_stable_id() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / "messages.jsonl"
        source.write_text(json.dumps({"messages": _messages("A")}) + "\n", encoding="utf-8")
        try:
            prepare_sft_artifact(
                source_path=source,
                output_dir=root / "artifact",
                tokenizer=_CharTokenizer(),
                tokenizer_fingerprint="test-tokenizer",
                seq_len=64,
            )
        except ValueError as exc:
            assert "stable id" in str(exc)
        else:
            raise AssertionError("derived split accepted a content-derived id")


def test_artifact_contract_rejects_unexpected_array() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / "messages.jsonl"
        rows = [
            {"id": "a", "split": "train", "messages": _messages("A")},
            {"id": "b", "split": "validation", "messages": _messages("B")},
        ]
        source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        artifact = root / "artifact"
        prepare_sft_artifact(
            source_path=source,
            output_dir=artifact,
            tokenizer=_CharTokenizer(),
            tokenizer_fingerprint="test-tokenizer",
            seq_len=64,
        )
        validate_sft_artifact(artifact, tokenizer_fingerprint="test-tokenizer")
        np.save(artifact / "unexpected.npy", np.zeros((1,), dtype=np.int8))
        try:
            validate_sft_artifact(artifact, tokenizer_fingerprint="test-tokenizer")
        except ValueError as exc:
            assert "array file set" in str(exc)
        else:
            raise AssertionError("unexpected array was accepted")


def test_artifact_contract_binds_manifest_metadata() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / "messages.jsonl"
        rows = [
            {"id": "a", "split": "train", "messages": _messages("A")},
            {"id": "b", "split": "validation", "messages": _messages("B")},
        ]
        source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        artifact = root / "artifact"
        prepare_sft_artifact(
            source_path=source,
            output_dir=artifact,
            tokenizer=_CharTokenizer(),
            tokenizer_fingerprint="test-tokenizer",
            seq_len=64,
        )
        manifest_path = artifact / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["counts"]["train"] = 99
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        try:
            validate_sft_artifact(artifact)
        except ValueError as exc:
            assert "fingerprint" in str(exc)
        else:
            raise AssertionError("unbound manifest metadata was accepted")


def test_source_hash_binds_exact_parsed_snapshot() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / "messages.jsonl"
        rows = [
            {"id": "a", "split": "train", "messages": _messages("A")},
            {"id": "b", "split": "validation", "messages": _messages("B")},
        ]
        raw = "".join(json.dumps(row) + "\n" for row in rows).encode()
        source.write_bytes(raw)
        appended = json.dumps({"id": "c", "split": "train", "messages": _messages("C")}) + "\n"

        class _AppendingTokenizer(_CharTokenizer):
            def __init__(self) -> None:
                self.appended = False

            def encode(self, text: str) -> list[int]:
                if not self.appended:
                    self.appended = True
                    with source.open("a", encoding="utf-8") as handle:
                        handle.write(appended)
                return super().encode(text)

        manifest = prepare_sft_artifact(
            source_path=source,
            output_dir=root / "artifact",
            tokenizer=_AppendingTokenizer(),
            tokenizer_fingerprint="test-tokenizer",
            seq_len=64,
        )
        assert manifest["rows_read"] == 2
        assert manifest["source_sha256"] == hashlib.sha256(raw).hexdigest()
        assert manifest["source_byte_length"] == len(raw)


def test_periodic_resume_and_pinned_batch_plan() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        assert select_resume_checkpoint(root) is None
        older = root / "ckpt_step_0000000010.pt"
        newer = root / "ckpt_step_0000000020.pt"
        older.write_bytes(b"older")
        newer.write_bytes(b"newer")
        assert select_resume_checkpoint(root) == newer
        closing = root / "ckpt.pt"
        closing.write_bytes(b"closing")
        assert select_resume_checkpoint(root) == closing
        plan = batch_plan_from_extra(
            {
                "batch_plan": {
                    "micro_batch": 2,
                    "accum_steps": 3,
                    "seq_len": 64,
                    "target_tokens_per_step": 300,
                    "effective_tokens": 384,
                }
            },
            seq_len=64,
        )
        assert plan.micro_batch == 2
        assert plan.accum_steps == 3
        assert plan.effective_tokens == 384


def test_resume_requires_complete_reproducibility_state() -> None:
    valid = {
        "sft_checkpoint_schema": S.SFT_CHECKPOINT_SCHEMA,
        "source_checkpoint_sha256": "a" * 64,
        "data_manifest_sha256": "b" * 64,
        "run_manifest_sha256": "c" * 64,
        "batch_plan": {
            "micro_batch": 2,
            "accum_steps": 3,
            "seq_len": 64,
            "target_tokens_per_step": 300,
            "effective_tokens": 384,
        },
        "validation_history": [{"step": 0, "loss": 1.0}],
        "train_sampler_state": {"base_seed": 0, "epoch": 0, "cursor": 6},
        "validation_sampler_state": {"base_seed": 1, "epoch": 0, "cursor": 0},
        "consumed_sequence_tokens": 384,
        "rng": {
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": None,
            "loop_numpy": np.random.default_rng(7).bit_generator.state,
        },
    }
    S.validate_resume_extra(
        valid,
        source_checkpoint_sha256="a" * 64,
        data_manifest_sha256="b" * 64,
        run_manifest_sha256="c" * 64,
        seq_len=64,
        checkpoint_step=1,
        train_example_count=10,
        validation_example_count=2,
        device="cpu",
    )
    for field in (
        "sft_checkpoint_schema",
        "rng",
        "train_sampler_state",
        "validation_sampler_state",
        "run_manifest_sha256",
    ):
        incomplete = dict(valid)
        incomplete.pop(field)
        try:
            S.validate_resume_extra(
                incomplete,
                source_checkpoint_sha256="a" * 64,
                data_manifest_sha256="b" * 64,
                run_manifest_sha256="c" * 64,
                seq_len=64,
                checkpoint_step=1,
                train_example_count=10,
                validation_example_count=2,
                device="cpu",
            )
        except ValueError as exc:
            assert "resume checkpoint" in str(exc)
        else:
            raise AssertionError(f"resume accepted missing {field}")

    invalid_cases = []
    wrong_schema = copy.deepcopy(valid)
    wrong_schema["sft_checkpoint_schema"] = True
    invalid_cases.append(wrong_schema)
    wrong_history = copy.deepcopy(valid)
    wrong_history["validation_history"] = [{"step": -1, "loss": float("nan")}]
    invalid_cases.append(wrong_history)
    wrong_tokens = copy.deepcopy(valid)
    wrong_tokens["consumed_sequence_tokens"] = 1
    invalid_cases.append(wrong_tokens)
    wrong_loop_rng = copy.deepcopy(valid)
    wrong_loop_rng["rng"]["loop_numpy"] = {"invalid": "state"}
    invalid_cases.append(wrong_loop_rng)
    wrong_cuda_rng = copy.deepcopy(valid)
    wrong_cuda_rng["rng"]["torch_cuda"] = []
    invalid_cases.append(wrong_cuda_rng)
    wrong_sampler = copy.deepcopy(valid)
    wrong_sampler["train_sampler_state"]["cursor"] = 0
    invalid_cases.append(wrong_sampler)
    for invalid in invalid_cases:
        try:
            S.validate_resume_extra(
                invalid,
                source_checkpoint_sha256="a" * 64,
                data_manifest_sha256="b" * 64,
                run_manifest_sha256="c" * 64,
                seq_len=64,
                checkpoint_step=1,
                train_example_count=10,
                validation_example_count=2,
                device="cpu",
            )
        except ValueError:
            pass
        else:
            raise AssertionError("resume accepted semantically inconsistent runtime state")


def test_faulted_slice_never_publishes_checkpoint() -> None:
    from evolutionai.training.periodic_checkpoint import PeriodicCheckpointDriver

    class _Loop:
        def rng_state(self) -> dict[str, int]:
            return {"state": 1}

    class _Store:
        def __init__(self) -> None:
            self.saved = False

        def save(self, **kwargs: object) -> None:
            del kwargs
            self.saved = True

    with tempfile.TemporaryDirectory() as tmp:
        store = _Store()
        driver = PeriodicCheckpointDriver(
            loop=_Loop(),
            store=store,
            net=object(),
            optimizer=object(),
            ckpt_dir=Path(tmp),
            extra_fn=lambda step: S.checkpoint_extra_or_raise(
                {"step": step}, progress_fault="discarded step"
            ),
        )
        try:
            driver._save(1)
        except ValueError as exc:
            assert "discarded step" in str(exc)
        else:
            raise AssertionError("faulted slice published a checkpoint")
        assert store.saved is False
        assert not list(Path(tmp).glob("*.pt"))


def test_run_directory_is_validated_before_lock_mutation() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        data_dir = root / "data"
        data_dir.mkdir()
        checkpoint_dir = root / "checkpoint"
        checkpoint_dir.mkdir()
        checkpoint = checkpoint_dir / "run_state.pkl"
        checkpoint.write_bytes(b"checkpoint")
        manifest = {"lane": "hybrid_growth_response_only_sft_20260719"}

        unrelated = root / "unrelated"
        unrelated.mkdir()
        (unrelated / "keep.txt").write_text("keep", encoding="utf-8")
        for run_dir in (data_dir, checkpoint_dir, unrelated):
            try:
                S.validate_run_directory(
                    run_dir,
                    data_dir=data_dir,
                    input_checkpoint=checkpoint,
                    expected_manifest=manifest,
                )
            except ValueError:
                pass
            else:
                raise AssertionError(f"unsafe run directory was accepted: {run_dir}")
            assert not (run_dir / ".run.lock").exists()

        resumable = root / "resumable"
        resumable.mkdir()
        (resumable / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        S.validate_run_directory(
            resumable,
            data_dir=data_dir,
            input_checkpoint=checkpoint,
            expected_manifest=manifest,
        )

        raced = root / "raced"
        original_lock = S.acquire_run_lock

        def inject_foreign_file(run_dir: Path) -> object:
            Path(run_dir).mkdir()
            (Path(run_dir) / "unrelated.txt").write_text("keep", encoding="utf-8")
            return original_lock(run_dir)

        S.acquire_run_lock = inject_foreign_file
        try:
            try:
                S.acquire_run_contract(
                    raced,
                    data_dir=data_dir,
                    input_checkpoint=checkpoint,
                    expected_manifest=manifest,
                )
            except ValueError:
                pass
            else:
                raise AssertionError("run directory was adopted after validation race")
        finally:
            S.acquire_run_lock = original_lock
        assert not (raced / "manifest.json").exists()


def test_checkpoint_hash_binds_exact_loaded_snapshot() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        net = ModelBuilder().build(
            KuarkConfig(
                vocab_size=64,
                dim=32,
                n_layers=2,
                n_heads=1,
                head_dim=32,
                max_seq_len=32,
            )
        )
        record = model_record.capture(net)
        state_a = {name: tensor.detach().cpu().clone() for name, tensor in net.state_dict().items()}
        state_b = {name: tensor.clone() for name, tensor in state_a.items()}
        first_name = next(iter(state_b))
        state_b[first_name] = state_b[first_name] + 1
        path = root / "run_state.pkl"
        replacement = root / "replacement.pkl"
        RunStateCheckpoint(
            snapshot=Snapshot(step=1, net_state=state_a, optim_state={}, arch_record=record),
            round=2,
            growth_report={"growth_commits": 2},
        ).save(path)
        RunStateCheckpoint(
            snapshot=Snapshot(step=2, net_state=state_b, optim_state={}, arch_record=record),
            round=3,
            growth_report={"growth_commits": 2},
        ).save(replacement)
        raw_a = path.read_bytes()
        original_deserialize = S._deserialize_growth_checkpoint

        def replace_after_read(raw: bytes) -> RunStateCheckpoint:
            checkpoint = original_deserialize(raw)
            path.write_bytes(replacement.read_bytes())
            return checkpoint

        S._deserialize_growth_checkpoint = replace_after_read
        try:
            loaded, info = S._load_growth_checkpoint(path)
        finally:
            S._deserialize_growth_checkpoint = original_deserialize
        assert info.checkpoint_sha256 == hashlib.sha256(raw_a).hexdigest()
        assert info.step == 1
        assert torch.equal(loaded.state_dict()[first_name].cpu(), state_a[first_name])


def test_sft_data_snapshot_and_device_contract_are_frozen() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source_a = root / "a.jsonl"
        source_b = root / "b.jsonl"
        source_a.write_text(
            json.dumps({"id": "ta", "split": "train", "messages": _messages("A")})
            + "\n"
            + json.dumps({"id": "va", "split": "validation", "messages": _messages("B")})
            + "\n",
            encoding="utf-8",
        )
        source_b.write_text(
            json.dumps({"id": "tb", "split": "train", "messages": _messages("C")})
            + "\n"
            + json.dumps({"id": "vb", "split": "validation", "messages": _messages("D")})
            + "\n",
            encoding="utf-8",
        )
        data = root / "data"
        replacement = root / "replacement"
        prepare_sft_artifact(
            source_path=source_a,
            output_dir=data,
            tokenizer=_CharTokenizer(),
            tokenizer_fingerprint="fp",
            seq_len=64,
        )
        prepare_sft_artifact(
            source_path=source_b,
            output_dir=replacement,
            tokenizer=_CharTokenizer(),
            tokenizer_fingerprint="fp",
            seq_len=64,
        )
        manifest_a = validate_sft_artifact(data)
        os.rename(data, root / "old")
        os.rename(replacement, data)
        run_manifest = T._manifest_payload(
            checkpoint_info={"checkpoint_sha256": "a" * 64},
            data_dir=data,
            data_manifest=manifest_a,
            device="cpu",
        )
        assert run_manifest["data_manifest_sha256"] == manifest_a["_manifest_file_sha256"]
        assert run_manifest["execution"] == {"device": "cpu", "amp_dtype": "fp32"}
        corpus_b = SFTArrayCorpus(data, split="train")
        try:
            S.validate_corpus_snapshot(corpus_b, expected_manifest=manifest_a)
        except ValueError as exc:
            assert "data artifact changed" in str(exc)
        else:
            raise AssertionError("SFT corpus changed after its run contract was frozen")


def test_validate_corpus_snapshot_detects_npy_swap_with_manifest_rewrite() -> None:
    """A .npy swap that also rewrites the manifest's files{} entry is caught.

    validate_corpus_snapshot binds the live on-disk manifest.json to the
    snapshot the corpus was built with. If the on-disk manifest's content
    (and therefore its files{} map) drifts, the validator refuses, which
    is what closes the post-construction mmap swap window the prior check
    left open.
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / "messages.jsonl"
        source.write_text(
            json.dumps({"id": "a", "split": "train", "messages": _messages("A")})
            + "\n"
            + json.dumps({"id": "b", "split": "validation", "messages": _messages("B")})
            + "\n",
            encoding="utf-8",
        )
        data = root / "data"
        prepare_sft_artifact(
            source_path=source,
            output_dir=data,
            tokenizer=_CharTokenizer(),
            tokenizer_fingerprint="fp",
            seq_len=64,
        )
        expected_manifest = validate_sft_artifact(data)
        corpus = SFTArrayCorpus(data, split="train")
        S.validate_corpus_snapshot(corpus, expected_manifest=expected_manifest)

        npy_path = data / "train_inputs.npy"
        original = np.load(npy_path)
        swapped = np.full_like(original, fill_value=99, dtype=original.dtype)
        np.save(npy_path, swapped, allow_pickle=False)
        manifest_path = data / "manifest.json"
        manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_payload["files"]["train_inputs.npy"] = hashlib.sha256(
            npy_path.read_bytes()
        ).hexdigest()
        manifest_path.write_text(
            json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        try:
            S.validate_corpus_snapshot(corpus, expected_manifest=expected_manifest)
        except ValueError as exc:
            assert "manifest" in str(exc) or "file map" in str(exc)
        else:
            raise AssertionError(
                "SFT corpus accepted a .npy swap that rewrote the manifest file map"
            )


def test_peek_atomic_checkpoint_binds_file_bytes_for_toctou_detection() -> None:
    """peek_atomic_checkpoint pins the file's SHA-256 so train_sft.main can refuse swaps.

    The TOCTOU window between the preview read and the actual AtomicCheckpointStore.load
    used to be closed only by the in-memory step cross-check. The fix binds the
    preview to a content hash; train_sft.main re-hashes the file and refuses on
    mismatch. This is the regression test for that contract.
    """
    from evolutionai.training.checkpoint import AtomicCheckpointStore

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        p1 = root / "ckpt1.pt"
        p2 = root / "ckpt2.pt"
        net1 = torch.nn.Linear(4, 2)
        net2 = torch.nn.Linear(4, 2)
        with torch.no_grad():
            net2.weight.copy_(torch.zeros_like(net2.weight) + 99)
        extra_a = {
            "sft_checkpoint_schema": S.SFT_CHECKPOINT_SCHEMA,
            "source_checkpoint_sha256": "a" * 64,
            "data_manifest_sha256": "b" * 64,
            "run_manifest_sha256": "c" * 64,
            "batch_plan": {
                "micro_batch": 1,
                "accum_steps": 1,
                "seq_len": 4,
                "target_tokens_per_step": 4,
                "effective_tokens": 4,
            },
            "validation_history": [{"step": 0, "loss": 1.0}],
            "train_sampler_state": {"base_seed": 0, "epoch": 0, "cursor": 0},
            "validation_sampler_state": {"base_seed": 1, "epoch": 0, "cursor": 0},
            "consumed_sequence_tokens": 0,
            "rng": {
                "torch_cpu": torch.get_rng_state(),
                "torch_cuda": None,
                "loop_numpy": np.random.default_rng(7).bit_generator.state,
            },
        }
        extra_b = dict(extra_a)
        extra_b["validation_history"] = [{"step": 0, "loss": 99.0}]
        AtomicCheckpointStore().save(
            path=p1, net=net1, optim=None, scaler=None, step=0, extra=extra_a
        )
        AtomicCheckpointStore().save(
            path=p2, net=net2, optim=None, scaler=None, step=0, extra=extra_b
        )
        preview = S.peek_atomic_checkpoint(p1)
        assert "_file_sha256" in preview
        pre_swap = preview["_file_sha256"]
        os.replace(p2, p1)
        post_swap = hashlib.sha256(p1.read_bytes()).hexdigest()
        assert pre_swap != post_swap, "swap must change the file hash for the test to be meaningful"


def test_periodic_checkpoint_continues_optimizer_state() -> None:
    from evolutionai.training.checkpoint import AtomicCheckpointStore

    def update(net: torch.nn.Module, optimizer: torch.optim.Optimizer, x: torch.Tensor) -> None:
        optimizer.zero_grad(set_to_none=True)
        loss = net(x).square().mean()
        loss.backward()
        optimizer.step()

    torch.manual_seed(17)
    seed_net = torch.nn.Linear(3, 2)
    initial = {name: value.detach().clone() for name, value in seed_net.state_dict().items()}
    first_batch = torch.tensor([[1.0, 2.0, 3.0]])
    second_batch = torch.tensor([[3.0, 2.0, 1.0]])

    reference = torch.nn.Linear(3, 2)
    reference.load_state_dict(initial)
    reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-3)
    update(reference, reference_optimizer, first_batch)
    update(reference, reference_optimizer, second_batch)

    interrupted = torch.nn.Linear(3, 2)
    interrupted.load_state_dict(initial)
    interrupted_optimizer = torch.optim.AdamW(interrupted.parameters(), lr=1e-3)
    update(interrupted, interrupted_optimizer, first_batch)
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint_dir = Path(tmp)
        checkpoint_path = checkpoint_dir / "ckpt_step_0000000001.pt"
        AtomicCheckpointStore().save(
            path=checkpoint_path,
            net=interrupted,
            optim=interrupted_optimizer,
            scaler=None,
            step=1,
            extra={
                "batch_plan": {
                    "micro_batch": 1,
                    "accum_steps": 1,
                    "seq_len": 3,
                    "target_tokens_per_step": 3,
                    "effective_tokens": 3,
                }
            },
        )
        resumed = torch.nn.Linear(3, 2)
        resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=1e-3)
        selected = select_resume_checkpoint(checkpoint_dir)
        assert selected == checkpoint_path
        AtomicCheckpointStore().load(selected, net=resumed, optim=resumed_optimizer, scaler=None)
        update(resumed, resumed_optimizer, second_batch)
        for expected, actual in zip(reference.parameters(), resumed.parameters()):
            assert torch.equal(expected, actual)


def test_unsafe_checkpoint_inspection_does_not_deserialize() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "run_state.pkl"
        path.write_bytes(b"not even a pickle")
        info = inspect_checkpoint_path(path)
        assert info["checkpoint_kind"] == "growth_run_state_untrusted"
        assert info["size_bytes"] == len(b"not even a pickle")


def test_sft_run_lock_is_exclusive() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        first = acquire_run_lock(Path(tmp))
        try:
            try:
                acquire_run_lock(Path(tmp))
            except RuntimeError as exc:
                assert "already active" in str(exc)
            else:
                raise AssertionError("second SFT writer acquired the same run directory")
        finally:
            first.close()


def test_incomplete_segment_is_rejected() -> None:
    valid = SimpleNamespace(steps_used=10, closing_loss=1.2, extras={})
    validate_segment_completion(valid, expected_steps=10, progress_fault=None)
    invalid = (
        SimpleNamespace(steps_used=9, closing_loss=1.2, extras={}),
        SimpleNamespace(steps_used=10, closing_loss=1.2, extras={"terminated_early": True}),
        SimpleNamespace(steps_used=10, closing_loss=0.0, extras={}),
    )
    for result in invalid:
        try:
            validate_segment_completion(result, expected_steps=10, progress_fault=None)
        except ValueError:
            pass
        else:
            raise AssertionError("incomplete or discarded segment was accepted")


def test_nonfinite_validation_is_rejected() -> None:
    class _Corpus:
        batch_size = 1

        def __len__(self) -> int:
            return 1

        def get_sampler_state(self) -> dict[str, int]:
            return {"base_seed": 1, "epoch": 0, "cursor": 0}

        def set_sampler_state(self, state: dict[str, int]) -> None:
            del state

        def random_batch(
            self, batch_size: int, rng: np.random.Generator
        ) -> tuple[np.ndarray, np.ndarray]:
            del batch_size, rng
            return (
                np.asarray([[0]], dtype=np.int64),
                np.asarray([[0]], dtype=np.int64),
            )

    class _NanNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.full((*x.shape, 2), float("nan"), device=x.device)

    try:
        _CompleteValidationEvaluator().evaluate(_NanNet(), _Corpus())
    except ValueError as exc:
        assert "non-finite validation" in str(exc)
    else:
        raise AssertionError("non-finite validation was accepted")


def test_growth_checkpoint_rebuild() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        net = ModelBuilder().build(
            KuarkConfig(
                vocab_size=64,
                dim=32,
                n_layers=2,
                n_heads=1,
                head_dim=32,
                max_seq_len=32,
            )
        )
        record = model_record.capture(net)
        state = {name: tensor.detach().cpu().clone() for name, tensor in net.state_dict().items()}
        checkpoint = RunStateCheckpoint(
            snapshot=Snapshot(
                step=17,
                net_state=state,
                optim_state={},
                arch_record=record,
            ),
            round=7,
            growth_report={"commits": 2, "rollbacks": 5},
        )
        path = root / "run_state.pkl"
        checkpoint.save(path)
        try:
            load_model_for_sft(path)
        except ValueError as exc:
            assert "trusted-local" in str(exc)
        else:
            raise AssertionError("pickle loaded without explicit trust")
        restored, info = load_model_for_sft(path, trust_pickle=True)
        assert info["checkpoint_kind"] == "growth_run_state"
        assert info["growth_round"] == 7
        assert info["growth_commits"] == 2
        assert info["step"] == 17
        assert restored.architecture_record() == record
        for name, tensor in restored.state_dict().items():
            assert torch.equal(tensor.cpu(), state[name])
        assert all(parameter.requires_grad for parameter in restored.parameters())


def test_growth_admission_uses_commits_not_attempts() -> None:
    validate_growth_handoff(
        {
            "checkpoint_kind": "growth_run_state",
            "growth_round": 9,
            "growth_commits": 2,
            "lego_blocks": 2,
        }
    )
    for info in (
        {
            "checkpoint_kind": "growth_run_state",
            "growth_round": 9,
            "growth_commits": 1,
            "lego_blocks": 2,
        },
        {
            "checkpoint_kind": "growth_run_state",
            "growth_round": 2,
            "growth_commits": 2,
            "lego_blocks": 1,
        },
        {
            "checkpoint_kind": "growth_run_state",
            "growth_round": 3,
            "growth_commits": 2,
            "lego_blocks": 3,
        },
    ):
        try:
            validate_growth_handoff(info)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid growth handoff was accepted")


def main() -> int:
    checks = [
        ("response-only mask", test_response_only_mask),
        ("overflow rejection", test_overflow_is_rejected),
        ("artifact and corpus", test_artifact_and_corpus),
        ("content leakage", test_duplicate_content_across_splits_is_rejected),
        ("encoded duplicate", test_encoded_duplicate_ignores_unused_metadata),
        ("stable split id", test_derived_split_requires_stable_id),
        ("artifact contract", test_artifact_contract_rejects_unexpected_array),
        ("manifest fingerprint", test_artifact_contract_binds_manifest_metadata),
        ("exact source snapshot", test_source_hash_binds_exact_parsed_snapshot),
        ("periodic resume plan", test_periodic_resume_and_pinned_batch_plan),
        ("complete resume state", test_resume_requires_complete_reproducibility_state),
        ("fault-safe checkpoint", test_faulted_slice_never_publishes_checkpoint),
        ("run directory isolation", test_run_directory_is_validated_before_lock_mutation),
        ("checkpoint byte snapshot", test_checkpoint_hash_binds_exact_loaded_snapshot),
        ("data and device contract", test_sft_data_snapshot_and_device_contract_are_frozen),
        (
            "corpus npy swap with manifest rewrite",
            test_validate_corpus_snapshot_detects_npy_swap_with_manifest_rewrite,
        ),
        (
            "peek binds file sha for toctou",
            test_peek_atomic_checkpoint_binds_file_bytes_for_toctou_detection,
        ),
        ("periodic optimizer continuation", test_periodic_checkpoint_continues_optimizer_state),
        ("safe checkpoint inspection", test_unsafe_checkpoint_inspection_does_not_deserialize),
        ("exclusive SFT writer", test_sft_run_lock_is_exclusive),
        ("segment completion", test_incomplete_segment_is_rejected),
        ("finite validation", test_nonfinite_validation_is_rejected),
        ("growth checkpoint rebuild", test_growth_checkpoint_rebuild),
        ("growth admission", test_growth_admission_uses_commits_not_attempts),
    ]
    for label, check in checks:
        check()
        print(f"PASS {label}")
    print(f"GREEN {len(checks)}/{len(checks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
