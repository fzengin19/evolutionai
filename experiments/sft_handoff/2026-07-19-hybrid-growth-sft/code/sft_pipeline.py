"""Data and checkpoint contracts for SFT after hybrid Lego growth."""

from __future__ import annotations

import copy
import fcntl
import hashlib
import io
import json
import math
import os
import pickle
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch

IGNORE_INDEX = -100
TEMPLATE_ID = "multrenizer_chat_response_only_20260719"
SPLIT_SALT = "hybrid-growth-sft-20260719"
ARTIFACT_SCHEMA = 2
DATA_PREPARATION_VERSION = 2
SFT_CHECKPOINT_SCHEMA = 1
ARRAY_FILES = frozenset(
    {
        "train_inputs.npy",
        "train_targets.npy",
        "validation_inputs.npy",
        "validation_targets.npy",
    }
)
TOKENIZER_ASSET_FILES = (
    "chat_template.jinja",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer.vocab",
    "tokenizer_config.json",
)
VALID_ROLES = frozenset({"system", "user", "assistant"})
ROLE_PREFIX = {
    "system": "<|system|>",
    "user": "<|user|>",
    "assistant": "<|assistant|>",
}
END_TOKEN = "<|end|>"


class TokenizerLike(Protocol):
    vocab_size: int
    special_token_ids: dict[str, int]

    def encode(self, text: str) -> list[int]: ...


@dataclass(frozen=True)
class EncodedConversation:
    inputs: np.ndarray
    targets: np.ndarray
    supervised_tokens: int
    truncated: bool


@dataclass(frozen=True)
class LoadedModelInfo:
    checkpoint_kind: str
    checkpoint_path: str
    checkpoint_sha256: str
    step: int
    growth_round: int | None
    growth_commits: int | None
    lego_blocks: int
    architecture_blocks: int
    parameter_count: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_kind": self.checkpoint_kind,
            "checkpoint_path": self.checkpoint_path,
            "checkpoint_sha256": self.checkpoint_sha256,
            "step": self.step,
            "growth_round": self.growth_round,
            "growth_commits": self.growth_commits,
            "lego_blocks": self.lego_blocks,
            "architecture_blocks": self.architecture_blocks,
            "parameter_count": self.parameter_count,
        }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tokenizer_assets_fingerprint(asset_dir: Path) -> str:
    """Bind tokenizer model, normalization, special tokens, and chat template."""
    root = Path(asset_dir)
    hashes: dict[str, str] = {}
    for name in TOKENIZER_ASSET_FILES:
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(path)
        hashes[name] = sha256_file(path)
    return hashlib.sha256(_canonical_json(hashes)).hexdigest()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def _contract_payload(manifest: dict[str, Any]) -> dict[str, Any]:
    return {
        "artifact_schema": int(manifest["artifact_schema"]),
        "data_preparation_version": int(manifest["data_preparation_version"]),
        "template_id": str(manifest["template_id"]),
        "split_salt": str(manifest["split_salt"]),
        "tokenizer_fingerprint": str(manifest["tokenizer_fingerprint"]),
        "vocab_size": int(manifest["vocab_size"]),
        "seq_len": int(manifest["seq_len"]),
        "ignore_index": int(manifest["ignore_index"]),
        "role_prefix": dict(manifest["role_prefix"]),
        "end_token": str(manifest["end_token"]),
        "source_sha256": str(manifest["source_sha256"]),
        "source_byte_length": int(manifest["source_byte_length"]),
        "counts": dict(manifest["counts"]),
        "rows_read": int(manifest["rows_read"]),
        "truncated_examples": int(manifest["truncated_examples"]),
        "supervised_tokens": int(manifest["supervised_tokens"]),
        "files": dict(manifest["files"]),
    }


def _contract_sha256(manifest: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(_contract_payload(manifest))).hexdigest()


def canonical_payload_sha256(payload: dict[str, Any]) -> str:
    """Hash a JSON-compatible runtime contract in canonical form."""
    return hashlib.sha256(_canonical_json(payload)).hexdigest()


def _append(
    ids: list[int],
    supervised: list[bool],
    values: Sequence[int],
    *,
    train: bool,
) -> None:
    ids.extend(int(value) for value in values)
    supervised.extend([bool(train)] * len(values))


def encode_conversation(
    messages: Sequence[dict[str, Any]],
    tokenizer: TokenizerLike,
    *,
    seq_len: int,
) -> EncodedConversation:
    """Encode one conversation and supervise assistant content only."""
    if seq_len < 8:
        raise ValueError(f"seq_len must be >= 8, got {seq_len}")
    if not messages:
        raise ValueError("conversation must contain at least one message")

    special = dict(tokenizer.special_token_ids)
    pad_id = special.get("<pad>")
    if pad_id is None:
        raise ValueError("tokenizer has no <pad> token")
    eos_id = special.get("</s>")
    if eos_id is None:
        raise ValueError("tokenizer has no </s> token")

    required_specials = set(ROLE_PREFIX.values()) | {END_TOKEN}
    missing = sorted(required_specials - set(special))
    if missing:
        raise ValueError(f"tokenizer lacks chat special tokens: {missing}")

    ids: list[int] = []
    supervised: list[bool] = []
    assistant_messages = 0
    previous_role: str | None = None
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"messages[{index}] must be an object")
        role = str(message.get("role", ""))
        content = message.get("content")
        if role not in VALID_ROLES:
            raise ValueError(f"messages[{index}].role is invalid: {role!r}")
        if role == "system" and index != 0:
            raise ValueError("system message is only legal at index 0")
        if role == "assistant" and previous_role != "user":
            raise ValueError("assistant message must follow a user message")
        if role == "user" and previous_role not in {None, "system", "assistant"}:
            raise ValueError("user message must follow system or assistant")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"messages[{index}].content must be non-empty text")
        _append(ids, supervised, [special[ROLE_PREFIX[role]]], train=False)
        _append(ids, supervised, tokenizer.encode("\n"), train=False)
        is_assistant = role == "assistant"
        _append(ids, supervised, tokenizer.encode(content), train=is_assistant)
        _append(ids, supervised, [special[END_TOKEN]], train=is_assistant)
        _append(ids, supervised, tokenizer.encode("\n"), train=False)
        assistant_messages += int(is_assistant)
        previous_role = role

    if assistant_messages == 0:
        raise ValueError("conversation has no assistant response")
    if previous_role != "assistant":
        raise ValueError("conversation must end with an assistant response")

    _append(ids, supervised, [eos_id], train=True)
    required = seq_len + 1
    if len(ids) > required:
        raise ValueError(f"encoded conversation length {len(ids) - 1} exceeds seq_len {seq_len}")
    if len(ids) < required:
        padding = required - len(ids)
        ids.extend([pad_id] * padding)
        supervised.extend([False] * padding)

    inputs = np.asarray(ids[:-1], dtype=np.uint16)
    targets = np.asarray(ids[1:], dtype=np.int32)
    target_mask = np.asarray(supervised[1:], dtype=np.bool_)
    targets[~target_mask] = IGNORE_INDEX
    supervised_tokens = int(target_mask.sum())
    if supervised_tokens < 1:
        raise ValueError("assistant response was entirely truncated")
    return EncodedConversation(
        inputs=inputs,
        targets=targets,
        supervised_tokens=supervised_tokens,
        truncated=False,
    )


def _canonical_id(row: dict[str, Any]) -> str:
    explicit = row.get("id")
    if explicit is not None and str(explicit):
        return str(explicit)
    payload = json.dumps(
        row.get("messages"), sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _encoded_content_sha(encoded: EncodedConversation) -> str:
    digest = hashlib.sha256()
    digest.update(encoded.inputs.tobytes(order="C"))
    digest.update(encoded.targets.tobytes(order="C"))
    return digest.hexdigest()


def _split_for(example_id: str, explicit: Any) -> str:
    if explicit is not None:
        split = str(explicit)
        if split not in {"train", "validation"}:
            raise ValueError(f"invalid explicit split {split!r}")
        return split
    raw = hashlib.sha256(f"{SPLIT_SALT}:{example_id}".encode()).digest()
    return "validation" if int.from_bytes(raw[:8], "big") % 20 == 0 else "train"


def _write_array(path: Path, values: list[np.ndarray], *, seq_len: int, dtype: Any) -> None:
    array = (
        np.stack(values).astype(dtype, copy=False)
        if values
        else np.empty((0, seq_len), dtype=dtype)
    )
    np.save(path, array, allow_pickle=False)


def prepare_sft_artifact(
    *,
    source_path: Path,
    output_dir: Path,
    tokenizer: TokenizerLike,
    tokenizer_fingerprint: str,
    seq_len: int,
) -> dict[str, Any]:
    """Build an immutable, hash-bound response-only SFT array artifact."""
    source_path = Path(source_path)
    output_dir = Path(output_dir)
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    if output_dir.exists():
        raise FileExistsError(f"output already exists: {output_dir}")
    if not tokenizer_fingerprint:
        raise ValueError("tokenizer_fingerprint must be non-empty")

    split_inputs: dict[str, list[np.ndarray]] = {"train": [], "validation": []}
    split_targets: dict[str, list[np.ndarray]] = {"train": [], "validation": []}
    ids_seen: set[str] = set()
    content_seen: dict[str, str] = {}
    truncated = 0
    supervised_tokens = 0
    source_raw = source_path.read_bytes()
    try:
        source_text = source_raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"SFT source is not valid UTF-8: {exc}") from exc
    rows_read = 0
    for line_number, line in enumerate(source_text.splitlines(), 1):
        if not line.strip():
            continue
        rows_read += 1
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON at line {line_number}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"line {line_number} must be a JSON object")
        if row.get("split") is None and not str(row.get("id") or ""):
            raise ValueError(f"line {line_number} requires a stable id when split is derived")
        example_id = _canonical_id(row)
        if example_id in ids_seen:
            raise ValueError(f"duplicate example id: {example_id}")
        ids_seen.add(example_id)
        split = _split_for(example_id, row.get("split"))
        encoded = encode_conversation(row.get("messages") or [], tokenizer, seq_len=seq_len)
        content_sha = _encoded_content_sha(encoded)
        if content_sha in content_seen:
            raise ValueError(
                "duplicate encoded conversation: "
                f"{example_id} duplicates {content_seen[content_sha]}"
            )
        content_seen[content_sha] = example_id
        split_inputs[split].append(encoded.inputs)
        split_targets[split].append(encoded.targets)
        truncated += int(encoded.truncated)
        supervised_tokens += encoded.supervised_tokens

    if rows_read == 0:
        raise ValueError("source contains no examples")
    if not split_inputs["train"]:
        raise ValueError("artifact has no training examples")
    if not split_inputs["validation"]:
        raise ValueError("artifact has no validation examples")

    temporary = output_dir.with_name(f".{output_dir.name}.tmp-{os.getpid()}")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    try:
        for split in ("train", "validation"):
            _write_array(
                temporary / f"{split}_inputs.npy",
                split_inputs[split],
                seq_len=seq_len,
                dtype=np.uint16,
            )
            _write_array(
                temporary / f"{split}_targets.npy",
                split_targets[split],
                seq_len=seq_len,
                dtype=np.int32,
            )
        for path in temporary.glob("*.npy"):
            with path.open("rb") as handle:
                os.fsync(handle.fileno())
        array_files = sorted(temporary.glob("*.npy"))
        manifest: dict[str, Any] = {
            "artifact_schema": ARTIFACT_SCHEMA,
            "data_preparation_version": DATA_PREPARATION_VERSION,
            "template_id": TEMPLATE_ID,
            "split_salt": SPLIT_SALT,
            "source_path": str(source_path.resolve()),
            "source_sha256": hashlib.sha256(source_raw).hexdigest(),
            "source_byte_length": len(source_raw),
            "tokenizer_fingerprint": str(tokenizer_fingerprint),
            "vocab_size": int(tokenizer.vocab_size),
            "seq_len": int(seq_len),
            "ignore_index": IGNORE_INDEX,
            "role_prefix": dict(ROLE_PREFIX),
            "end_token": END_TOKEN,
            "counts": {split: len(split_inputs[split]) for split in split_inputs},
            "rows_read": rows_read,
            "truncated_examples": truncated,
            "supervised_tokens": supervised_tokens,
            "files": {path.name: sha256_file(path) for path in array_files},
        }
        manifest["artifact_contract_sha256"] = _contract_sha256(manifest)
        from evolutionai.runtime.atomic_io import atomic_write_text, fsync_dir

        atomic_write_text(
            temporary / "manifest.json",
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        )
        fsync_dir(temporary)
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temporary, output_dir)
        fsync_dir(output_dir.parent)
        return manifest
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


class SFTArrayCorpus:
    """Memory-mapped fixed-length SFT batches with response-only targets."""

    def __init__(self, artifact_dir: Path, *, split: str) -> None:
        if split not in {"train", "validation"}:
            raise ValueError(f"invalid split: {split!r}")
        root = Path(artifact_dir)
        manifest_path = root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        self.artifact_dir = root
        self.manifest = validate_sft_artifact(root)
        self._inputs = np.load(root / f"{split}_inputs.npy", mmap_mode="r")
        self._targets = np.load(root / f"{split}_targets.npy", mmap_mode="r")
        if self._inputs.shape != self._targets.shape:
            raise ValueError("SFT input/target shape mismatch")
        self.seq_len = int(self.manifest["seq_len"])
        if self._inputs.ndim != 2 or self._inputs.shape[1] != self.seq_len:
            raise ValueError("SFT arrays do not match manifest seq_len")
        self.batch_size = 1
        self.vocab_size = int(self.manifest["vocab_size"])
        self._base_seed = 0 if split == "train" else 1
        self._epoch = 0
        self._cursor = 0
        self._permutation: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self._inputs.shape[0])

    def set_seq_len(self, n: int) -> None:
        if int(n) != self.seq_len:
            raise ValueError(f"SFT artifact seq_len is fixed at {self.seq_len}, got {n}")

    def set_batch_size(self, n: int) -> None:
        if int(n) < 1:
            raise ValueError(f"batch size must be >= 1, got {n}")
        self.batch_size = int(n)

    def random_batch(
        self, batch_size: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        if len(self) < 1:
            raise ValueError("SFT split is empty")
        del rng
        indices: list[int] = []
        while len(indices) < int(batch_size):
            if self._permutation is None:
                generator = np.random.default_rng([self._base_seed, self._epoch])
                self._permutation = generator.permutation(len(self))
            take = min(int(batch_size) - len(indices), len(self) - self._cursor)
            indices.extend(
                int(value) for value in self._permutation[self._cursor : self._cursor + take]
            )
            self._cursor += take
            if self._cursor == len(self):
                self._epoch += 1
                self._cursor = 0
                self._permutation = None
        return (
            np.asarray(self._inputs[indices], dtype=np.int64),
            np.asarray(self._targets[indices], dtype=np.int64),
        )

    def get_sampler_state(self) -> dict[str, int]:
        return {
            "base_seed": self._base_seed,
            "epoch": self._epoch,
            "cursor": self._cursor,
        }

    def set_sampler_state(self, state: dict[str, Any]) -> None:
        if int(state["base_seed"]) != self._base_seed:
            raise ValueError("SFT sampler base_seed mismatch")
        epoch = int(state["epoch"])
        cursor = int(state["cursor"])
        if epoch < 0 or not 0 <= cursor < max(len(self), 1):
            raise ValueError("invalid SFT sampler state")
        self._epoch = epoch
        self._cursor = cursor
        generator = np.random.default_rng([self._base_seed, self._epoch])
        self._permutation = generator.permutation(len(self))


def validate_sft_artifact(
    artifact_dir: Path, *, tokenizer_fingerprint: str | None = None
) -> dict[str, Any]:
    """Fail closed unless the complete preprocessing and array contract matches."""
    root = Path(artifact_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest_raw = manifest_path.read_bytes()
    try:
        manifest = json.loads(manifest_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"SFT manifest is invalid: {exc}") from exc
    if int(manifest.get("artifact_schema", 0)) != ARTIFACT_SCHEMA:
        raise ValueError("SFT artifact schema mismatch")
    if int(manifest.get("data_preparation_version", 0)) != DATA_PREPARATION_VERSION:
        raise ValueError("SFT data preparation version mismatch")
    if manifest.get("template_id") != TEMPLATE_ID:
        raise ValueError("SFT template mismatch")
    if manifest.get("split_salt") != SPLIT_SALT:
        raise ValueError("SFT split contract mismatch")
    if int(manifest.get("ignore_index", 0)) != IGNORE_INDEX:
        raise ValueError("SFT artifact ignore_index mismatch")
    if manifest.get("role_prefix") != ROLE_PREFIX or manifest.get("end_token") != END_TOKEN:
        raise ValueError("SFT chat token contract mismatch")
    source_byte_length = manifest.get("source_byte_length")
    if (
        not isinstance(source_byte_length, int)
        or isinstance(source_byte_length, bool)
        or source_byte_length < 1
    ):
        raise ValueError("SFT source byte length is invalid")
    if tokenizer_fingerprint is not None and (
        manifest.get("tokenizer_fingerprint") != tokenizer_fingerprint
    ):
        raise ValueError("SFT tokenizer fingerprint mismatch")
    files = manifest.get("files") or {}
    if set(files) != ARRAY_FILES:
        raise ValueError("SFT manifest array file set mismatch")
    actual_arrays = {path.name for path in root.glob("*.npy")}
    if actual_arrays != ARRAY_FILES:
        raise ValueError("SFT artifact array file set mismatch")
    for name, expected in files.items():
        path = root / name
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"SFT artifact hash mismatch: {name}")
    if manifest.get("artifact_contract_sha256") != _contract_sha256(manifest):
        raise ValueError("SFT artifact contract fingerprint mismatch")
    seq_len = int(manifest["seq_len"])
    counts = manifest.get("counts") or {}
    if set(counts) != {"train", "validation"}:
        raise ValueError("SFT artifact count keys mismatch")
    for split in ("train", "validation"):
        inputs = np.load(root / f"{split}_inputs.npy", mmap_mode="r")
        targets = np.load(root / f"{split}_targets.npy", mmap_mode="r")
        expected_shape = (int(counts[split]), seq_len)
        if inputs.shape != expected_shape or targets.shape != expected_shape:
            raise ValueError(f"SFT {split} array shape/count mismatch")
        if inputs.dtype != np.uint16 or targets.dtype != np.int32:
            raise ValueError(f"SFT {split} array dtype mismatch")
    validated = dict(manifest)
    validated["_manifest_file_sha256"] = hashlib.sha256(manifest_raw).hexdigest()
    return validated


def validate_corpus_snapshot(corpus: SFTArrayCorpus, *, expected_manifest: dict[str, Any]) -> None:
    """Require a loaded corpus to match the artifact snapshot frozen by the run."""
    for field in ("_manifest_file_sha256", "artifact_contract_sha256"):
        if corpus.manifest.get(field) != expected_manifest.get(field):
            raise ValueError("SFT data artifact changed after the run contract was frozen")
    artifact_dir = getattr(corpus, "artifact_dir", None)
    if artifact_dir is None:
        return
    manifest_path = Path(artifact_dir) / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError("SFT manifest disappeared from the live artifact directory")
    live_manifest_raw = manifest_path.read_bytes()
    live_manifest_sha = hashlib.sha256(live_manifest_raw).hexdigest()
    if live_manifest_sha != corpus.manifest.get("_manifest_file_sha256"):
        raise ValueError("SFT manifest was rewritten under the loaded corpus")
    live_manifest = json.loads(live_manifest_raw.decode("utf-8"))
    expected_files = dict(corpus.manifest.get("files") or {})
    live_files = dict(live_manifest.get("files") or {})
    if set(live_files) != set(expected_files) or live_files != expected_files:
        raise ValueError("SFT artifact file map changed under the loaded corpus")


def _load_growth_checkpoint(path: Path) -> tuple[torch.nn.Module, LoadedModelInfo]:
    from evolutionai.model import record as model_record

    raw = Path(path).read_bytes()
    checkpoint = _deserialize_growth_checkpoint(raw)
    snapshot = checkpoint.snapshot
    if snapshot.arch_record is None:
        raise ValueError("growth checkpoint has no ArchitectureRecord")
    net = model_record.rebuild(snapshot.arch_record)
    net.load_state_dict(snapshot.net_state, strict=True)
    report = dict(checkpoint.growth_report or {})
    commits = int(report.get("growth_commits", report.get("commits", 0)))
    lego_specs = tuple(snapshot.arch_record.lego_specs or ())
    info = LoadedModelInfo(
        checkpoint_kind="growth_run_state",
        checkpoint_path=str(path.resolve()),
        checkpoint_sha256=hashlib.sha256(raw).hexdigest(),
        step=int(snapshot.step),
        growth_round=int(checkpoint.round),
        growth_commits=commits,
        lego_blocks=sum(spec is not None for spec in lego_specs),
        architecture_blocks=int(snapshot.arch_record.n_blocks),
        parameter_count=int(sum(parameter.numel() for parameter in net.parameters())),
    )
    return net, info


def _deserialize_growth_checkpoint(raw: bytes) -> Any:
    """Deserialize and validate one trusted run-state byte snapshot."""
    from evolutionai.orchestration.run_state import RunStateCheckpoint

    checkpoint = pickle.loads(raw)
    if not isinstance(checkpoint, RunStateCheckpoint):
        raise TypeError(
            f"growth checkpoint snapshot has an unexpected type: {type(checkpoint).__name__}"
        )
    checkpoint.validate()
    return checkpoint


def _load_base_checkpoint(path: Path) -> tuple[torch.nn.Module, LoadedModelInfo]:
    from evolutionai.model import record as model_record
    from evolutionai.training import checkpoint as _checkpoint_registration  # noqa: F401

    raw = Path(path).read_bytes()
    payload = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    record = payload.get("arch")
    if record is None:
        raise ValueError("base checkpoint has no ArchitectureRecord")
    net = model_record.rebuild(record)
    net.load_state_dict(payload.get("net_state") or {}, strict=True)
    info = LoadedModelInfo(
        checkpoint_kind="base_atomic",
        checkpoint_path=str(path.resolve()),
        checkpoint_sha256=hashlib.sha256(raw).hexdigest(),
        step=int(payload.get("step", 0)),
        growth_round=None,
        growth_commits=None,
        lego_blocks=sum(spec is not None for spec in tuple(record.lego_specs or ())),
        architecture_blocks=int(record.n_blocks),
        parameter_count=int(sum(parameter.numel() for parameter in net.parameters())),
    )
    return net, info


def load_model_for_sft(
    path: Path, *, trust_pickle: bool = False
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Rebuild either an atomic base checkpoint or a grown run-state checkpoint."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix == ".pkl":
        if not trust_pickle:
            raise ValueError("growth run-state pickle requires an explicit trusted-local opt-in")
        net, info = _load_growth_checkpoint(path)
    else:
        net, info = _load_base_checkpoint(path)
    for parameter in net.parameters():
        parameter.requires_grad_(True)
    net.train()
    return net, info.as_dict()


def inspect_checkpoint_path(path: Path) -> dict[str, Any]:
    """Return file-level preflight information without deserializing pickle."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        "checkpoint_kind": (
            "growth_run_state_untrusted" if path.suffix == ".pkl" else "base_atomic"
        ),
        "checkpoint_path": str(path.resolve()),
        "checkpoint_sha256": sha256_file(path),
        "size_bytes": int(path.stat().st_size),
    }


def acquire_run_lock(run_dir: Path) -> Any:
    """Lock one SFT run without mutating the run directory before its manifest."""
    root = Path(run_dir).resolve()
    root.parent.mkdir(parents=True, exist_ok=True)
    lock_path = root.parent / f".{root.name}.sft.lock"
    handle = lock_path.open("a+b")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.close()
        raise RuntimeError(f"SFT writer already active for {root}") from exc
    return handle


def _paths_overlap(left: Path, right: Path) -> bool:
    left = left.resolve()
    right = right.resolve()
    return left == right or left in right.parents or right in left.parents


def validate_run_directory(
    run_dir: Path,
    *,
    data_dir: Path,
    input_checkpoint: Path,
    expected_manifest: dict[str, Any],
) -> None:
    """Reject unsafe or unrelated directories before the SFT lock mutates them."""
    root = Path(run_dir).resolve()
    data = Path(data_dir).resolve()
    checkpoint = Path(input_checkpoint).resolve()
    if _paths_overlap(root, data):
        raise ValueError("SFT run directory overlaps the immutable data artifact")
    if root == checkpoint or root in checkpoint.parents:
        raise ValueError("SFT run directory contains the input checkpoint")
    if not root.exists():
        return
    if not root.is_dir():
        raise ValueError("SFT run path exists and is not a directory")
    entries = list(root.iterdir())
    if not entries:
        return
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError("existing SFT run directory has no matching manifest")
    try:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(f"existing SFT run manifest is unreadable: {exc}") from exc
    if existing != expected_manifest:
        raise ValueError("existing SFT run directory belongs to another contract")


def acquire_run_contract(
    run_dir: Path,
    *,
    data_dir: Path,
    input_checkpoint: Path,
    expected_manifest: dict[str, Any],
) -> Any:
    """Validate, lock, revalidate, and publish one run contract as one operation."""
    validate_run_directory(
        run_dir,
        data_dir=data_dir,
        input_checkpoint=input_checkpoint,
        expected_manifest=expected_manifest,
    )
    handle = acquire_run_lock(run_dir)
    try:
        validate_run_directory(
            run_dir,
            data_dir=data_dir,
            input_checkpoint=input_checkpoint,
            expected_manifest=expected_manifest,
        )
        manifest_path = Path(run_dir) / "manifest.json"
        if not manifest_path.exists():
            from evolutionai.runtime.atomic_io import atomic_write_text

            atomic_write_text(
                manifest_path,
                json.dumps(
                    expected_manifest,
                    allow_nan=False,
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
            )
    except Exception:
        handle.close()
        raise
    return handle


def select_resume_checkpoint(checkpoint_dir: Path) -> Path | None:
    """Prefer a completed checkpoint, otherwise resume the newest periodic save."""
    root = Path(checkpoint_dir)
    closing = root / "ckpt.pt"
    if closing.is_file():
        return closing
    periodic = sorted(root.glob("ckpt_step_*.pt"))
    return periodic[-1] if periodic else None


def peek_atomic_checkpoint(path: Path) -> dict[str, Any]:
    """Read safe metadata from an AtomicCheckpointStore payload."""
    raw = Path(path).read_bytes()
    payload = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    return {
        "step": int(payload.get("step", 0)),
        "extra": dict(payload.get("extra") or {}),
        "_file_sha256": hashlib.sha256(raw).hexdigest(),
    }


def batch_plan_from_extra(extra: dict[str, Any], *, seq_len: int) -> Any:
    """Rebuild and verify the exact batch plan pinned by a checkpoint."""
    from evolutionai.core.types.records import BatchPlan

    raw = extra.get("batch_plan")
    if not isinstance(raw, dict):
        raise ValueError("resume checkpoint has no pinned batch plan")
    if int(raw.get("seq_len", -1)) != int(seq_len):
        raise ValueError("resume batch plan seq_len mismatch")
    plan = BatchPlan.build(
        target_tokens=int(raw["target_tokens_per_step"]),
        micro_batch=int(raw["micro_batch"]),
        seq_len=int(raw["seq_len"]),
        accum_steps=int(raw["accum_steps"]),
    )
    if int(raw.get("effective_tokens", -1)) != int(plan.effective_tokens):
        raise ValueError("resume batch plan effective token mismatch")
    return plan


def _validate_sampler_state(value: Any, *, name: str, expected_base_seed: int) -> tuple[int, int]:
    if not isinstance(value, dict):
        raise ValueError(f"resume checkpoint has no valid {name}")
    for field in ("base_seed", "epoch", "cursor"):
        item = value.get(field)
        if not isinstance(item, int) or isinstance(item, bool) or item < 0:
            raise ValueError(f"resume checkpoint has invalid {name}.{field}")
    if value["base_seed"] != expected_base_seed:
        raise ValueError(f"resume checkpoint has invalid {name}.base_seed")
    return int(value["epoch"]), int(value["cursor"])


def validate_resume_extra(
    extra: dict[str, Any],
    *,
    source_checkpoint_sha256: str,
    data_manifest_sha256: str,
    run_manifest_sha256: str,
    seq_len: int,
    checkpoint_step: int,
    train_example_count: int,
    validation_example_count: int,
    device: str,
) -> Any:
    """Validate all state required for an exact SFT continuation."""
    schema = extra.get("sft_checkpoint_schema")
    if not isinstance(schema, int) or isinstance(schema, bool) or schema != SFT_CHECKPOINT_SCHEMA:
        raise ValueError("resume checkpoint schema mismatch")
    if (
        not isinstance(checkpoint_step, int)
        or isinstance(checkpoint_step, bool)
        or checkpoint_step < 0
    ):
        raise ValueError("resume checkpoint step is invalid")
    for name, count in (
        ("train", train_example_count),
        ("validation", validation_example_count),
    ):
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise ValueError(f"resume checkpoint {name} example count is invalid")
    if device not in {"cpu", "cuda"}:
        raise ValueError("resume checkpoint execution device is invalid")
    for field, expected in (
        ("source_checkpoint_sha256", source_checkpoint_sha256),
        ("data_manifest_sha256", data_manifest_sha256),
        ("run_manifest_sha256", run_manifest_sha256),
    ):
        if extra.get(field) != expected:
            raise ValueError(f"resume checkpoint {field} mismatch")
    rng = extra.get("rng")
    if not isinstance(rng, dict):
        raise ValueError("resume checkpoint has no RNG state")
    cpu_state = rng.get("torch_cpu")
    if (
        not isinstance(cpu_state, torch.Tensor)
        or cpu_state.dtype != torch.uint8
        or cpu_state.ndim != 1
        or cpu_state.numel() == 0
    ):
        raise ValueError("resume checkpoint has no valid torch CPU RNG state")
    if "torch_cuda" not in rng:
        raise ValueError("resume checkpoint lacks the torch CUDA RNG field")
    cuda_state = rng["torch_cuda"]
    if cuda_state is not None and (
        not isinstance(cuda_state, (list, tuple))
        or not cuda_state
        or any(
            not isinstance(item, torch.Tensor) or item.dtype != torch.uint8 or item.numel() == 0
            for item in cuda_state
        )
    ):
        raise ValueError("resume checkpoint has invalid torch CUDA RNG state")
    if device == "cuda" and (
        not isinstance(cuda_state, (list, tuple)) or len(cuda_state) != torch.cuda.device_count()
    ):
        raise ValueError("resume checkpoint CUDA RNG does not match the execution device")
    loop_state = rng.get("loop_numpy")
    if not isinstance(loop_state, dict) or not loop_state:
        raise ValueError("resume checkpoint has no loop RNG state")
    try:
        probe_rng = np.random.default_rng()
        probe_rng.bit_generator.state = copy.deepcopy(loop_state)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("resume checkpoint has invalid loop RNG state") from exc
    train_epoch, train_cursor = _validate_sampler_state(
        extra.get("train_sampler_state"),
        name="train sampler state",
        expected_base_seed=0,
    )
    validation_epoch, validation_cursor = _validate_sampler_state(
        extra.get("validation_sampler_state"),
        name="validation sampler state",
        expected_base_seed=1,
    )
    history = extra.get("validation_history")
    if not isinstance(history, list) or not history:
        raise ValueError("resume checkpoint has no validation history")
    previous_step = -1
    for item in history:
        if not isinstance(item, dict):
            raise ValueError("resume checkpoint has invalid validation history")
        step = item.get("step")
        loss = item.get("loss")
        if (
            not isinstance(step, int)
            or isinstance(step, bool)
            or not previous_step <= step <= checkpoint_step
            or isinstance(loss, bool)
            or not isinstance(loss, (int, float))
            or not math.isfinite(float(loss))
            or float(loss) <= 0.0
        ):
            raise ValueError("resume checkpoint has invalid validation history")
        previous_step = step
    consumed = extra.get("consumed_sequence_tokens")
    plan = batch_plan_from_extra(extra, seq_len=seq_len)
    if (
        not isinstance(consumed, int)
        or isinstance(consumed, bool)
        or consumed != checkpoint_step * int(plan.effective_tokens)
    ):
        raise ValueError("resume checkpoint has invalid consumed token count")
    examples_consumed = checkpoint_step * int(plan.micro_batch) * int(plan.accum_steps)
    expected_epoch, expected_cursor = divmod(examples_consumed, train_example_count)
    if (train_epoch, train_cursor) != (expected_epoch, expected_cursor):
        raise ValueError("resume checkpoint train sampler position does not match its step")
    if (validation_epoch, validation_cursor) != (0, 0):
        raise ValueError("resume checkpoint validation sampler position is not fixed")
    return plan


def checkpoint_extra_or_raise(
    extra: dict[str, Any], *, progress_fault: str | None
) -> dict[str, Any]:
    """Prevent a discarded training slice from reaching checkpoint storage."""
    if progress_fault is not None:
        raise ValueError(f"refusing faulted SFT checkpoint: {progress_fault}")
    return extra


def validate_segment_completion(
    result: Any, *, expected_steps: int, progress_fault: str | None
) -> None:
    """Reject stopped, discarded, short, or non-finite SFT segments."""
    if progress_fault:
        raise ValueError(progress_fault)
    if bool((getattr(result, "extras", {}) or {}).get("terminated_early")):
        raise ValueError("SFT segment terminated early")
    if int(getattr(result, "steps_used", -1)) != int(expected_steps):
        raise ValueError("SFT segment did not complete the requested steps")
    loss = float(getattr(result, "closing_loss", float("nan")))
    if not math.isfinite(loss) or loss <= 0.0:
        raise ValueError("SFT segment ended with a discarded or non-finite loss")


def validate_growth_handoff(
    checkpoint_info: dict[str, Any], *, min_commits: int = 2, max_commits: int = 3
) -> None:
    """Require a genuinely grown checkpoint before geometry-frozen SFT."""
    if checkpoint_info.get("checkpoint_kind") != "growth_run_state":
        raise ValueError("SFT handoff requires a grown run_state.pkl checkpoint")
    commits = int(checkpoint_info.get("growth_commits") or 0)
    if not int(min_commits) <= commits <= int(max_commits):
        raise ValueError(
            f"checkpoint has {commits} successful growth commits; "
            f"required range is {min_commits}..{max_commits}"
        )
    lego_blocks = int(checkpoint_info.get("lego_blocks") or 0)
    if lego_blocks != commits:
        raise ValueError(
            f"ArchitectureRecord has {lego_blocks} Lego blocks for {commits} growth commits"
        )
