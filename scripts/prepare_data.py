#!/usr/bin/env python3
"""Tokenize streamed TR/EN text into the training corpus.

Streams two public datasets (per ``scripts/prepare_tokenizer_corpus.py``)
through :class:`MultrenizerTokenizer` and writes a flat little-endian
``uint16`` token stream to ``data/data.bin`` (train) plus a disjoint
held-out tail to ``data/dev.bin``. A JSON sidecar at
``data/data_index.json`` records the round layout, per-language token
totals, byte sizes, and sha256 digests.

The output layout matches :class:`MemmapCorpus` exactly: contiguous
``uint16`` token ids, one per element, no header. ``vocab_size=26112``
fits in ``uint16`` (max value 65535); the writer asserts every emitted
id is in range so a regression in the tokenizer cannot silently corrupt
the corpus.

The script streams one document at a time and flushes token buffers
to disk in chunks so the working set stays small on a 15 GB host
(``scripts/prepare_tokenizer_corpus.py`` was OOM-killed at larger
loads; this design avoids loading anything into RAM). A re-run resumes
from the on-disk state recorded in the JSON sidecar.

Run::

    PYTHONPATH=. python3 scripts/prepare_data.py --target-tokens 100000000

Defaults are sized so the script is runnable in a few minutes for a
first batch. The full multi-billion-token run is launched separately
with a larger ``--target-tokens``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import numpy as np

# Configure a writable HuggingFace cache BEFORE importing `datasets`.
# Some hosts ship `~/.cache/huggingface` on a read-only mount; the
# datasets library will then fail with EROFS when it tries to grab a
# FileLock for the streamed-builder cache. Reusing the project tree
# (already writable) keeps the data prep self-contained.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_HF_CACHE = _PROJECT_ROOT / "data" / "hf_cache"
if not os.environ.get("HF_HOME"):
    os.environ["HF_HOME"] = str(_DEFAULT_HF_CACHE)
if not os.environ.get("HF_DATASETS_CACHE"):
    os.environ["HF_DATASETS_CACHE"] = str(_DEFAULT_HF_CACHE / "datasets")
_DEFAULT_HF_CACHE.mkdir(parents=True, exist_ok=True)
(_DEFAULT_HF_CACHE / "datasets").mkdir(parents=True, exist_ok=True)

from datasets import load_dataset  # noqa: E402  (env must be set first)

from evolutionai.config.data import DataPrepPreset  # noqa: E402
from evolutionai.data.tokenizer import MultrenizerTokenizer  # noqa: E402

DATA_DIR = Path("data")
ASSETS_DIR = DATA_DIR / "tokenizer_assets"
TRAIN_BIN = DATA_DIR / "data.bin"
DEV_BIN = DATA_DIR / "dev.bin"
INDEX_JSON = DATA_DIR / "data_index.json"

SIDE_CAR_VERSION = 1

TR_SOURCE = ("lumees/turkish-corpus-100b", "pretrain")
EN_SOURCE = ("HuggingFaceFW/fineweb_edu_100BT-shuffled", None)

DEFAULT_TARGET_TOKENS = 100_000_000
DEFAULT_ROUND_TOKENS = 1_000_000_000
DEFAULT_DEV_TOKENS = 5_000_000
DEFAULT_FLUSH_CHUNK = 262_144
# Documents handed to the Rust tokenizer's encode_batch per call. The batch
# is what lets tokenization use every CPU core (single-doc encode is
# single-threaded); larger batches amortize call overhead at the cost of a
# slightly coarser TR/EN balance granularity.
DEFAULT_BATCH_DOCS = 1_024
MIN_CHARS = 16
MAX_CHARS = 8192

_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_HTML = re.compile(r"<[^>]+>")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clean(text: str) -> str | None:
    """Normalize a single document. Mirrors prepare_tokenizer_corpus._clean.

    Strips HTML tags, control characters, and collapses whitespace; rejects
    documents outside the [MIN_CHARS, MAX_CHARS] range. Returns ``None`` for
    documents that should be skipped entirely.
    """
    if not text:
        return None
    text = _HTML.sub(" ", text)
    text = _CTRL.sub("", text)
    text = text.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    text = re.sub(r" {2,}", " ", text).strip()
    if not (MIN_CHARS <= len(text) <= MAX_CHARS):
        return None
    return text


@dataclass
class _CorpusState:
    """Per-language counters and the latest document preview (for the sidecar)."""

    tr_tokens: int = 0
    en_tokens: int = 0
    tr_docs: int = 0
    en_docs: int = 0
    tr_doc_offset: int = 0
    en_doc_offset: int = 0
    last_tr_preview: str = ""
    last_en_preview: str = ""


@dataclass
class _Writer:
    """Append-only ``uint16`` writer that flushes in fixed-size chunks.

    Holds a numpy buffer of at most ``chunk`` ids and grows the file
    one buffer-flush at a time. ``close()`` flushes the tail. Every
    token id is range-checked against ``vocab_size`` before being
    appended, so a tokenizer regression cannot silently emit a value
    that overflows ``uint16`` or escapes the embedding table.
    """

    path: Path
    vocab_size: int
    chunk: int
    _buf: list[int] = field(default_factory=list)
    _written: int = 0
    _fh: object = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("ab")

    def append(self, ids: list[int]) -> None:
        for tok in ids:
            if not (0 <= tok < self.vocab_size):
                raise ValueError(
                    f"token id {tok} out of uint16/vocab range [0, {self.vocab_size}); "
                    "check the tokenizer assets"
                )
        self._buf.extend(ids)
        if len(self._buf) >= self.chunk:
            self._flush()

    def _flush(self) -> None:
        if not self._buf:
            return
        arr = np.asarray(self._buf, dtype=np.uint16)
        arr.tofile(self._fh)  # type: ignore[arg-type]
        self._written += len(self._buf)
        self._buf.clear()

    def flush(self) -> None:
        """Force the RAM buffer to disk (used by the periodic checkpoint so
        the sidecar's recorded offsets line up with bytes actually written)."""
        self._flush()
        if self._fh is not None:
            self._fh.flush()  # type: ignore[attr-defined]

    def finalize(self) -> int:
        self._flush()
        if self._fh is not None:
            self._fh.flush()
            self._fh.close()
            self._fh = None
        return self._written


def _iter_source(
    repo: str, config: str | None, lang: str, *, skip_docs: int = 0
) -> Iterator[tuple[str, int]]:
    """Yield ``(cleaned_text, dataset_doc_index)`` for a streamed source.

    ``dataset_doc_index`` is the row position inside the streamed
    dataset (monotonic across the entire stream); it is reported in
    the sidecar so a re-run can resume by skipping ahead. The function
    is unbounded: the caller is responsible for stopping once the
    token budget is exhausted.

    ``skip_docs`` fast-forwards past the first ``skip_docs`` RAW rows of
    the stream (via ``IterableDataset.skip``) so an append-resume does
    not re-tokenize (and re-write) documents already on disk. The
    yielded ``dataset_doc_index`` stays absolute (starts at
    ``skip_docs``) so the sidecar offset remains meaningful across runs.
    """
    ds = load_dataset(repo, config, split="train", streaming=True)
    if skip_docs > 0:
        ds = ds.skip(skip_docs)
    for doc_idx, row in enumerate(ds, start=skip_docs):
        raw = row.get("text") or row.get("content")
        if not isinstance(raw, str):
            continue
        cleaned = _clean(raw)
        if cleaned is None:
            continue
        del raw
        yield cleaned, doc_idx


def _iter_local(path: Path) -> Iterator[tuple[str, int]]:
    """Yield ``(cleaned_text, line_index)`` from a local text file.

    One document per line. Lets a run (and the real-flow test) operate
    fully offline with no network stream; the cleaning mirrors
    :func:`_iter_source` exactly so token output is identical.
    """
    with path.open(encoding="utf-8") as handle:
        for doc_idx, line in enumerate(handle):
            cleaned = _clean(line)
            if cleaned is None:
                continue
            yield cleaned, doc_idx


def _sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk_bytes)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _existing_token_count(path: Path, index_json: Path) -> int:
    """Return the token count already on disk for ``path``.

    Prefers the sidecar record when present; falls back to the raw
    file size (each uint16 token is exactly 2 bytes) when the sidecar
    is missing or stale — this lets a re-run resume past a partial
    write even when the sidecar was never flushed.

    The sidecar consulted is the one passed via ``index_json`` (the
    actual ``--index-json`` argument), NOT a global default: keying off
    a global sidecar would let an unrelated run that happens to share a
    bare filename (``data.bin``) falsely report "already on disk".
    """
    by_sidecar = 0
    if index_json.exists():
        try:
            sidecar = json.loads(index_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            sidecar = None
        if isinstance(sidecar, dict):
            files = sidecar.get("files", {})
            entry = files.get(path.name)
            if isinstance(entry, dict):
                n = entry.get("n_tokens")
                if isinstance(n, int):
                    by_sidecar = n
    if path.exists():
        by_size = path.stat().st_size // 2
        return max(by_sidecar, by_size)
    return by_sidecar


def _build_sidecar(
    args: argparse.Namespace,
    state: "_CorpusState",
    vocab_size: int,
    eos_id: int,
    train_total: int,
    dev_total: int,
    train_sha: str,
    dev_sha: str,
) -> dict:
    """Assemble the sidecar dict from the current corpus state (single
    source of truth for both the periodic checkpoint and the end-of-run write)."""
    round_count = (train_total + dev_total + args.round_tokens - 1) // args.round_tokens
    return {
        "version": SIDE_CAR_VERSION,
        "round_id": 0,
        "round_token_size": args.round_tokens,
        "round_count": round_count,
        "last_run_at": _utc_now_iso(),
        "tr": {
            "source_repo": TR_SOURCE[0],
            "source_config": TR_SOURCE[1],
            "doc_offset_consumed": state.tr_doc_offset,
            "docs_kept": state.tr_docs,
            "tokens_written_total": state.tr_tokens,
            "last_doc_preview": state.last_tr_preview,
        },
        "en": {
            "source_repo": EN_SOURCE[0],
            "source_config": EN_SOURCE[1],
            "doc_offset_consumed": state.en_doc_offset,
            "docs_kept": state.en_docs,
            "tokens_written_total": state.en_tokens,
            "last_doc_preview": state.last_en_preview,
        },
        "files": {
            args.train_bin.name: {
                "path": str(args.train_bin),
                "n_tokens": train_total,
                "size_bytes": args.train_bin.stat().st_size if args.train_bin.exists() else 0,
                "sha256": train_sha,
            },
            args.dev_bin.name: {
                "path": str(args.dev_bin),
                "n_tokens": dev_total,
                "size_bytes": args.dev_bin.stat().st_size if args.dev_bin.exists() else 0,
                "sha256": dev_sha,
            },
        },
        "tokenizer": {
            "assets_dir": str(args.assets_dir),
            "vocab_size": vocab_size,
            "eos_id": eos_id,
            "dtype": "uint16",
        },
    }


def _write_sidecar(index_json: Path, sidecar: dict) -> None:
    """Atomically write the sidecar JSON (tmp file + replace)."""
    index_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = index_json.with_suffix(index_json.suffix + ".tmp")
    tmp.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    tmp.replace(index_json)


def _persist_index_checkpoint(
    args: argparse.Namespace, state: "_CorpusState", vocab_size: int, eos_id: int
) -> None:
    """Flush the sidecar mid-run so a restart resumes from the real
    per-language doc offsets instead of re-tokenising docs already on
    disk. Token totals are read from on-disk file sizes; the sha256 is
    skipped (hashing a multi-GB file every checkpoint would dominate)."""
    train_total = args.train_bin.stat().st_size // 2 if args.train_bin.exists() else 0
    dev_total = args.dev_bin.stat().st_size // 2 if args.dev_bin.exists() else 0
    sidecar = _build_sidecar(
        args, state, vocab_size, eos_id, train_total, dev_total, "", ""
    )
    _write_sidecar(args.index_json, sidecar)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--target-tokens",
        type=int,
        default=DEFAULT_TARGET_TOKENS,
        help=f"Total tokens to write into data.bin (default: {DEFAULT_TARGET_TOKENS:,}).",
    )
    parser.add_argument(
        "--round-tokens",
        type=int,
        default=DEFAULT_ROUND_TOKENS,
        help=f"Logical round size in tokens (default: {DEFAULT_ROUND_TOKENS:,}).",
    )
    parser.add_argument(
        "--dev-tokens",
        type=int,
        default=DEFAULT_DEV_TOKENS,
        help=(
            "Held-out tail size in tokens (default: "
            f"{DEFAULT_DEV_TOKENS:,}). The dev split is carved off the "
            "tail of the train stream so train and dev are disjoint."
        ),
    )
    parser.add_argument(
        "--flush-chunk",
        type=int,
        default=DEFAULT_FLUSH_CHUNK,
        help=(
            "Tokens buffered in RAM before a flush to disk "
            f"(default: {DEFAULT_FLUSH_CHUNK:,})."
        ),
    )
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=ASSETS_DIR,
        help=f"Tokenizer assets directory (default: {ASSETS_DIR}).",
    )
    parser.add_argument(
        "--train-bin",
        type=Path,
        default=TRAIN_BIN,
        help=f"Training token stream path (default: {TRAIN_BIN}).",
    )
    parser.add_argument(
        "--dev-bin",
        type=Path,
        default=DEV_BIN,
        help=f"Held-out token stream path (default: {DEV_BIN}).",
    )
    parser.add_argument(
        "--index-json",
        type=Path,
        default=INDEX_JSON,
        help=f"Sidecar JSON path (default: {INDEX_JSON}).",
    )
    parser.add_argument(
        "--batch-docs",
        type=int,
        default=DEFAULT_BATCH_DOCS,
        help=(
            "Documents tokenized per encode_batch call (multi-core via the "
            f"Rust tokenizer's Rayon pool; default: {DEFAULT_BATCH_DOCS:,})."
        ),
    )
    parser.add_argument(
        "--tr-skip-docs",
        type=int,
        default=0,
        help=(
            "Fast-forward past this many RAW rows of the TR stream before "
            "tokenizing (append-resume: skip docs already on disk). Default 0."
        ),
    )
    parser.add_argument(
        "--en-skip-docs",
        type=int,
        default=0,
        help="Fast-forward past this many RAW rows of the EN stream. Default 0.",
    )
    parser.add_argument(
        "--tr-input",
        type=Path,
        default=None,
        help="Optional local TR text file (one document per line); bypasses HF streaming.",
    )
    parser.add_argument(
        "--en-input",
        type=Path,
        default=None,
        help="Optional local EN text file (one document per line); bypasses HF streaming.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point. Returns shell exit code (0 = success)."""
    args = _build_arg_parser().parse_args(argv)

    if args.target_tokens < 1:
        print(f"--target-tokens must be >= 1, got {args.target_tokens}", file=sys.stderr)
        return 2
    if args.round_tokens < 1:
        print(f"--round-tokens must be >= 1, got {args.round_tokens}", file=sys.stderr)
        return 2
    if args.dev_tokens < 0 or args.dev_tokens >= args.target_tokens:
        print(
            f"--dev-tokens must be in [0, --target-tokens), got {args.dev_tokens} "
            f"with target {args.target_tokens}",
            file=sys.stderr,
        )
        return 2
    if args.flush_chunk < 1024:
        print(f"--flush-chunk must be >= 1024, got {args.flush_chunk}", file=sys.stderr)
        return 2
    if args.batch_docs < 1:
        print(f"--batch-docs must be >= 1, got {args.batch_docs}", file=sys.stderr)
        return 2
    if args.tr_skip_docs < 0 or args.en_skip_docs < 0:
        print(
            f"--tr-skip-docs/--en-skip-docs must be >= 0, got "
            f"{args.tr_skip_docs}/{args.en_skip_docs}",
            file=sys.stderr,
        )
        return 2

    preset = DataPrepPreset()
    if preset.dtype != "uint16":
        print(
            f"DataPrepPreset.dtype must be uint16 (MemmapCorpus hard requirement), "
            f"got {preset.dtype!r}",
            file=sys.stderr,
        )
        return 2

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = MultrenizerTokenizer(args.assets_dir)
    vocab_size = tokenizer.vocab_size
    eos_id = int(tokenizer.special_token_ids["</s>"])
    if not (0 <= eos_id < vocab_size):
        print(
            f"EOS id {eos_id} out of uint16/vocab range; refusing to write a corrupt corpus",
            file=sys.stderr,
        )
        return 2

    train_target = args.target_tokens - args.dev_tokens
    train_written = _existing_token_count(args.train_bin, args.index_json)
    dev_written = _existing_token_count(args.dev_bin, args.index_json)
    if train_written >= train_target and dev_written >= args.dev_tokens:
        print(
            f"[skip] train={train_written:,}/{train_target:,} dev={dev_written:,}/{args.dev_tokens:,} "
            "tokens already on disk; nothing to do",
            flush=True,
        )
        return 0
    if train_written > 0 or dev_written > 0:
        print(
            f"[resume] train={train_written:,}/{train_target:,} "
            f"dev={dev_written:,}/{args.dev_tokens:,} tokens already on disk",
            flush=True,
        )

    state = _CorpusState()
    train_writer = _Writer(args.train_bin, vocab_size, args.flush_chunk)
    dev_writer = _Writer(args.dev_bin, vocab_size, args.flush_chunk)
    phase_train_remaining = max(train_target - train_written, 0)
    phase_dev_remaining = max(args.dev_tokens - dev_written, 0)
    total_remaining = phase_train_remaining + phase_dev_remaining

    print(
        f"[start] vocab={vocab_size} eos_id={eos_id} target={args.target_tokens:,} "
        f"train={train_target:,} dev={args.dev_tokens:,} round={args.round_tokens:,} "
        f"chunk={args.flush_chunk:,}",
        flush=True,
    )

    tr_iter = (
        _iter_local(args.tr_input)
        if args.tr_input is not None
        else _iter_source(*TR_SOURCE, lang="tr", skip_docs=args.tr_skip_docs)
    )
    en_iter = (
        _iter_local(args.en_input)
        if args.en_input is not None
        else _iter_source(*EN_SOURCE, lang="en", skip_docs=args.en_skip_docs)
    )

    train_final = 0
    dev_final = 0
    try:
        while total_remaining > 0:
            # Pick the lagging language so the streams stay ~balanced by token
            # count, then pull a BATCH of documents from it. The Rust tokenizer's
            # ``encode_batch`` parallelises across all CPU cores (its internal
            # Rayon pool); single-doc ``encode`` is single-threaded. Balance is
            # re-evaluated per batch, so the two streams stay ~50/50 within one
            # batch's worth of tokens (negligible drift over billions of tokens).
            delta = state.en_tokens - state.tr_tokens
            if delta > 0:
                lang = "tr"
                it = tr_iter
            else:
                lang = "en"
                it = en_iter

            batch: list[tuple[str, int]] = []
            exhausted = False
            for _ in range(args.batch_docs):
                try:
                    batch.append(next(it))
                except StopIteration:
                    exhausted = True
                    break

            if batch:
                ids_list = tokenizer.encode_batch([text for text, _ in batch])
                for (text, doc_idx), doc_ids in zip(batch, ids_list, strict=True):
                    if total_remaining <= 0:
                        break
                    if lang == "tr":
                        state.tr_doc_offset = doc_idx + 1
                        state.tr_docs += 1
                        state.last_tr_preview = text[:120]
                    else:
                        state.en_doc_offset = doc_idx + 1
                        state.en_docs += 1
                        state.last_en_preview = text[:120]

                    ids = list(doc_ids)
                    ids.append(eos_id)
                    if lang == "tr":
                        state.tr_tokens += len(ids)
                    else:
                        state.en_tokens += len(ids)

                    # The dev split is carved off the head of the stream first,
                    # then the remainder is train, so train and dev are disjoint
                    # by construction (dev never reuses a train-consumed token).
                    dev_grab = min(len(ids), phase_dev_remaining) if phase_dev_remaining > 0 else 0
                    if dev_grab > 0:
                        dev_writer.append(ids[:dev_grab])
                        phase_dev_remaining -= dev_grab
                        total_remaining -= dev_grab
                        ids = ids[dev_grab:]
                    if ids and phase_train_remaining > 0:
                        take = min(len(ids), phase_train_remaining)
                        train_writer.append(ids[:take])
                        phase_train_remaining -= take
                        total_remaining -= take

                    if (state.tr_docs + state.en_docs) % 50_000 == 0:
                        print(
                            f"[progress] docs_tr={state.tr_docs:,} docs_en={state.en_docs:,} "
                            f"tok_tr={state.tr_tokens:,} tok_en={state.en_tokens:,} "
                            f"train_left={phase_train_remaining:,} dev_left={phase_dev_remaining:,}",
                            flush=True,
                        )
                        train_writer.flush()
                        dev_writer.flush()
                        _persist_index_checkpoint(args, state, vocab_size, eos_id)

            if exhausted:
                print(
                    f"[warn] {lang} stream exhausted before token budget was met "
                    f"(tr={state.tr_tokens:,}, en={state.en_tokens:,}, "
                    f"remaining={total_remaining:,}); proceeding with what we have",
                    flush=True,
                )
                break

        train_final = train_writer.finalize()
        dev_final = dev_writer.finalize()
    finally:
        # Release the streamed generators eagerly so the underlying
        # HTTP connections drop out of CLOSE_WAIT promptly — without
        # this the process can hang for minutes waiting on Python's GC
        # to finalise the generator objects.
        tr_iter = None  # type: ignore[assignment]
        en_iter = None  # type: ignore[assignment]
        try:
            train_final = train_writer.finalize()
        except Exception:
            pass
        try:
            dev_final = dev_writer.finalize()
        except Exception:
            pass

    train_total = train_final
    dev_total = dev_final
    grand_total = train_total + dev_total
    round_count = (grand_total + args.round_tokens - 1) // args.round_tokens

    print(
        f"[flush] train={train_total:,} dev={dev_total:,} total={grand_total:,} "
        f"rounds={round_count}",
        flush=True,
    )

    train_sha = _sha256_file(args.train_bin) if args.train_bin.exists() else ""
    dev_sha = _sha256_file(args.dev_bin) if args.dev_bin.exists() else ""

    sidecar = _build_sidecar(
        args, state, vocab_size, eos_id, train_total, dev_total, train_sha, dev_sha
    )
    _write_sidecar(args.index_json, sidecar)

    print(
        f"[done] wrote {train_total:,} train + {dev_total:,} dev = {grand_total:,} tokens "
        f"into {args.train_bin} / {args.dev_bin}; sidecar={args.index_json}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    rc = main()
    # Bypass interpreter teardown when the script is run as a CLI:
    # the streamed HuggingFace generators hold their underlying HTTP
    # connections in CLOSE_WAIT until Python's GC finalises them,
    # which can stall process exit for many seconds. The data is
    # already on disk and the sidecar is written — nothing left to
    # flush. In-process callers (tests, libraries) keep the normal
    # return path.
    if rc == 0:
        os._exit(0)
    sys.exit(rc)