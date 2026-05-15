"""Faz 2b — Stream a HuggingFace dataset, tokenize lazily, write a uint16 memmap.

Master plan §8.4 picks mC4-TR + OSCAR-EN; mC4 was deprecated, so we use
`allenai/c4` configs `tr` and `en` which carry the same content under a stable
HF repo. Tokenizer is the project's pretrained Unigram (do NOT retrain).

Usage:
  python scripts/prepare_data.py \\
    --tr-tokens 40000000 --en-tokens 10000000 \\
    --output-dir data/tokenized

Callable from a web background task: `prepare_all(spec, progress_cb)`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


# Token IDs reserved by the tokenizer (see scripts/verify_tokenizer.py).
EOS_TOKEN_ID = 2          # </s>
DOC_BATCH_SIZE = 256      # docs per batch_encode call
PROGRESS_MIN_INTERVAL_S = 0.5     # don't fire progress cb more often than this


@dataclass
class BucketProgress:
    bucket: str
    source: str
    target_tokens: int
    language: str = "tr"
    tokens_written: int = 0
    docs_seen: int = 0
    docs_kept: int = 0
    docs_filtered: int = 0
    filter_reasons: dict[str, int] = field(default_factory=dict)
    tokenize_errors: int = 0
    bytes_seen: int = 0
    started_at: float = 0.0
    last_text_preview: str = ""
    output_path: str = ""
    finished: bool = False
    error: str = ""

    def elapsed_s(self) -> float:
        return max(0.0, time.time() - self.started_at) if self.started_at else 0.0

    def tokens_per_sec(self) -> float:
        e = self.elapsed_s()
        return self.tokens_written / e if e > 0 else 0.0

    def eta_s(self) -> float:
        rate = self.tokens_per_sec()
        remaining = self.target_tokens - self.tokens_written
        return remaining / rate if rate > 0 and remaining > 0 else 0.0

    def keep_rate(self) -> float:
        if self.docs_seen == 0:
            return 0.0
        return self.docs_kept / self.docs_seen

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["elapsed_s"] = round(self.elapsed_s(), 1)
        d["tokens_per_sec"] = round(self.tokens_per_sec(), 1)
        d["eta_s"] = round(self.eta_s(), 1)
        d["mb_written"] = round(self.tokens_written * 2 / (1024 * 1024), 2)
        d["mb_text"] = round(self.bytes_seen / (1024 * 1024), 2)
        d["pct"] = (
            round(100.0 * self.tokens_written / self.target_tokens, 2)
            if self.target_tokens else 0.0
        )
        d["keep_rate"] = round(self.keep_rate(), 3)
        return d


@dataclass
class PipelineProgress:
    spec: list[dict[str, Any]]
    buckets: list[BucketProgress] = field(default_factory=list)
    phase: str = "starting"   # starting | streaming | done | error
    error: str = ""
    started_at: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "error": self.error,
            "started_at": self.started_at,
            "elapsed_s": round(time.time() - self.started_at, 1) if self.started_at else 0.0,
            "buckets": [b.as_dict() for b in self.buckets],
        }


ProgressCallback = Callable[[PipelineProgress], None] | None


def _maybe_call(progress: PipelineProgress, cb: ProgressCallback) -> None:
    if cb is not None:
        try:
            cb(progress)
        except Exception:  # noqa: BLE001 — never let progress reporting break the pipeline
            pass


def _stream_docs(repo: str, config: str | None) -> Iterable[dict[str, Any]]:
    """Open a streaming HF dataset; iterator yields {"text": ...} dicts.

    Some datasets (e.g. fineweb-edu) have no `config` and require the kwarg
    to be omitted entirely — passing `None` triggers a "config not found" error.
    """
    from datasets import load_dataset
    kwargs = {"split": "train", "streaming": True}
    if config:
        ds = load_dataset(repo, config, **kwargs)
    else:
        ds = load_dataset(repo, **kwargs)
    return iter(ds)


def stream_and_tokenize(
    bucket_name: str,
    repo: str,
    config: str | None,
    target_tokens: int,
    output_path: Path,
    progress: PipelineProgress,
    language: str = "tr",
    cb: ProgressCallback = None,
    dev_output_path: Path | None = None,
    dev_tokens: int = 0,
) -> BucketProgress:
    """Stream + filter + tokenize + memmap-append one bucket. Mutates `progress`.

    If `dev_output_path` and `dev_tokens > 0`, the LAST `dev_tokens` tokens of
    the streamed corpus go to `dev_output_path` (the held-out eval slice) and
    the remainder goes to `output_path` (the training corpus). This keeps eval
    disjoint from training tokens — without it, the engine reuses the same
    .bin for both, leaking training data into val_loss.
    """
    from mind.data.quality import REASONS, quality_filter
    from mind.data.tokenizer import load_tokenizer

    bucket = BucketProgress(
        bucket=bucket_name,
        source=f"{repo}:{config or '-'}",
        target_tokens=target_tokens,
        language=language,
        output_path=str(output_path),
        started_at=time.time(),
        filter_reasons={r: 0 for r in REASONS},
    )
    progress.buckets.append(bucket)
    _maybe_call(progress, cb)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic-ish: write to .tmp then rename at the very end.
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    tok = load_tokenizer()
    vocab_max = 65535  # uint16 ceiling; tokenizer vocab is 26,112 (well under).
    last_emit_time = time.time()

    try:
        stream = _stream_docs(repo, config)
        with tmp_path.open("ab") as out_fp:
            buf: list[str] = []

            def _flush_batch():
                nonlocal last_emit_time
                if not buf:
                    return
                try:
                    encoded = tok(buf, add_special_tokens=False)["input_ids"]
                except Exception:
                    # If a single batch tokenize fails, fall back to per-doc so
                    # one bad doc doesn't kill the whole prep.
                    encoded = []
                    for doc in buf:
                        try:
                            encoded.append(tok(doc, add_special_tokens=False)["input_ids"])
                        except Exception:
                            bucket.tokenize_errors += 1
                            encoded.append([])

                flat: list[int] = []
                for ids in encoded:
                    # Defensive: clamp any token id ≥ vocab_max to UNK (id=0).
                    # Should never trigger with the V0 tokenizer but cheap to
                    # guarantee — silently truncating to uint16 corrupts data.
                    safe_ids = [t if t < vocab_max else 0 for t in ids]
                    flat.extend(safe_ids)
                    flat.append(EOS_TOKEN_ID)
                # Trim if we'd overshoot the target.
                room = target_tokens - bucket.tokens_written
                if len(flat) > room:
                    flat = flat[:room]
                arr = np.asarray(flat, dtype=np.uint16)
                arr.tofile(out_fp)
                bucket.tokens_written += len(flat)
                now = time.time()
                if now - last_emit_time >= PROGRESS_MIN_INTERVAL_S:
                    last_emit_time = now
                    _maybe_call(progress, cb)
                buf.clear()

            for sample in stream:
                # Every iteration: count, even if filtered out.
                bucket.docs_seen += 1

                text = sample.get("text") or ""
                bucket.bytes_seen += len(text.encode("utf-8", errors="ignore"))

                passed, reason = quality_filter(text, language=language)  # type: ignore[arg-type]
                if not passed:
                    bucket.docs_filtered += 1
                    bucket.filter_reasons[reason] = bucket.filter_reasons.get(reason, 0) + 1
                    # Heartbeat during high-filter-rate stretches.
                    now = time.time()
                    if now - last_emit_time >= PROGRESS_MIN_INTERVAL_S:
                        last_emit_time = now
                        _maybe_call(progress, cb)
                    continue

                buf.append(text)
                bucket.docs_kept += 1
                bucket.last_text_preview = text[:120].replace("\n", " ")

                now = time.time()
                if now - last_emit_time >= PROGRESS_MIN_INTERVAL_S:
                    last_emit_time = now
                    _maybe_call(progress, cb)
                if len(buf) >= DOC_BATCH_SIZE:
                    _flush_batch()
                    if bucket.tokens_written >= target_tokens:
                        break

            if bucket.tokens_written < target_tokens:
                _flush_batch()

        # Atomic publish — split into train + dev when requested, else single rename.
        out_fp = None  # already closed by `with`
        if bucket.tokens_written < target_tokens:
            # Pipeline ran out of data before target; surface this but DO
            # still publish what we have (some upstreams are smaller than 100B
            # in practice when streaming).
            bucket.error = (
                f"stream exhausted at {bucket.tokens_written}/{target_tokens} tokens"
            )

        if dev_output_path is not None and dev_tokens > 0:
            # Split: last `dev_tokens` → dev_output_path, rest → output_path.
            actual_total = bucket.tokens_written
            actual_dev = min(dev_tokens, actual_total)
            actual_train = actual_total - actual_dev
            if actual_train <= 0:
                raise RuntimeError(
                    f"dev_tokens={dev_tokens} >= total tokens written={actual_total}; "
                    "cannot split into train+dev"
                )
            arr = np.fromfile(tmp_path, dtype=np.uint16)
            if output_path.exists():
                output_path.unlink()
            if dev_output_path.exists():
                dev_output_path.unlink()
            arr[:actual_train].tofile(output_path)
            arr[actual_train:].tofile(dev_output_path)
            tmp_path.unlink()
            bucket.output_path = f"{output_path} + {dev_output_path}"
        else:
            if output_path.exists():
                output_path.unlink()
            tmp_path.replace(output_path)
            bucket.output_path = str(output_path)

        bucket.finished = True
        _maybe_call(progress, cb)
    except Exception as exc:  # noqa: BLE001
        bucket.error = f"{type(exc).__name__}: {exc}"
        bucket.finished = True
        _maybe_call(progress, cb)
        # Clean up the half-written tmp so a re-run starts fresh.
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    return bucket


# Default bucket spec — only used by the CLI. Web layer builds spec from DATA_PREP.
# Each item's `filename` is the TRAINING file (large); `dev_filename` is the
# held-out eval slice. `tokens` is the total before split; `dev_tokens` is the
# size of the held-out slice taken from the END of the stream.
DEFAULT_SPEC = [
    {
        "bucket": "tr_dev",
        "repo": "lumees/turkish-corpus-100b",
        "config": "pretrain",
        "tokens": 500_000_000,
        "filename": "tr_train.bin",
        "dev_filename": "tr_dev.bin",
        "dev_tokens": 5_000_000,
        "language": "tr",
    },
    {
        "bucket": "en_dev",
        "repo": "HuggingFaceFW/fineweb_edu_100BT-shuffled",
        "config": None,
        "tokens": 500_000_000,
        "filename": "en_train.bin",
        "dev_filename": "en_dev.bin",
        "dev_tokens": 5_000_000,
        "language": "en",
    },
]


def prepare_all(
    spec: list[dict[str, Any]],
    output_dir: Path,
    cb: ProgressCallback = None,
) -> PipelineProgress:
    """Run every bucket in `spec` sequentially. Returns final pipeline state."""
    progress = PipelineProgress(spec=spec, started_at=time.time(), phase="streaming")
    _maybe_call(progress, cb)
    try:
        for item in spec:
            dev_filename = item.get("dev_filename")
            dev_tokens = int(item.get("dev_tokens", 0))
            stream_and_tokenize(
                bucket_name=item["bucket"],
                repo=item["repo"],
                config=item.get("config"),
                target_tokens=int(item["tokens"]),
                output_path=output_dir / item["filename"],
                progress=progress,
                language=item.get("language", "tr"),
                cb=cb,
                dev_output_path=(output_dir / dev_filename) if dev_filename else None,
                dev_tokens=dev_tokens,
            )
        progress.phase = "done"
        _maybe_call(progress, cb)
    except Exception as exc:  # noqa: BLE001
        progress.phase = "error"
        progress.error = f"{type(exc).__name__}: {exc}"
        _maybe_call(progress, cb)
    return progress


def _cli_progress(p: PipelineProgress) -> None:
    line = f"[{p.phase}] " + " | ".join(
        f"{b.bucket}={b.tokens_written:,}/{b.target_tokens:,} ({b.as_dict()['pct']}%) "
        f"{b.tokens_per_sec():.0f} tok/s eta={int(b.eta_s())}s"
        for b in p.buckets
    )
    print(line, flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tr-tokens", type=int, default=500_000_000,
                        help="Total TR tokens (train + dev). Default 500M.")
    parser.add_argument("--en-tokens", type=int, default=500_000_000,
                        help="Total EN tokens (train + dev). Default 500M.")
    parser.add_argument("--dev-tokens-per-lang", type=int, default=5_000_000,
                        help="Held-out eval tokens per language (taken from end of stream). Default 5M.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_PROJECT_ROOT / "data" / "tokenized",
    )
    args = parser.parse_args()

    spec = [
        {**DEFAULT_SPEC[0], "tokens": args.tr_tokens, "dev_tokens": args.dev_tokens_per_lang},
        {**DEFAULT_SPEC[1], "tokens": args.en_tokens, "dev_tokens": args.dev_tokens_per_lang},
    ]
    result = prepare_all(spec, args.output_dir, cb=_cli_progress)
    print(json.dumps(result.as_dict(), indent=2, ensure_ascii=False))
    return 0 if result.phase == "done" else 1


if __name__ == "__main__":
    raise SystemExit(main())
