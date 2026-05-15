"""Eval bucket specification and discovery (master plan §8.1, Faz 8).

A "bucket" is a held-out evaluation slice that probes one specific capability
of the model. Every tournament runs val on every bucket so the selection
engine can reject mutations that improve one bucket at the cost of another
("catastrophic forgetting" guard, §8.2: worst-bucket-delta > +0.05 nat vetoes).

V0 ships with 2 buckets (tr_dev, en_dev). Faz 11 adds 3 more (tr_long, code,
recall) once their corpora are tokenized — those entries are declared here
but raise a clean error if the file is missing, so the engine surfaces the
mismatch in the UI rather than silently dropping a bucket.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from mind.data.corpus import MemmapCorpus


@dataclass(frozen=True)
class BucketSpec:
    """Static description of one eval bucket.

    `filename` is the held-out evaluation slice (small — 1-5M tokens).
    `train_filename` is the much larger training corpus drawn from the same
    source distribution; when set, the engine uses it for season-mix sampling
    so eval truly stays out-of-sample. Pre-split corpora (Faz 11+ extras like
    `tr_long`) can leave `train_filename=None` and eval-only the held-out slice.
    """
    name: str                          # short id used in arena_log / UI
    filename: str                      # held-out eval file under data/tokenized/
    description: str
    phase: str = "v0"                  # "v0" | "v1" (v1 = Faz 11+ additions)
    train_filename: str | None = None  # training corpus (None = no separate train set)


# ---- V0 buckets — always present, always evaluated --------------------------
V0_BUCKETS: tuple[BucketSpec, ...] = (
    BucketSpec(
        name="tr_dev",
        filename="tr_dev.bin",
        train_filename="tr_train.bin",
        description="Turkish corpus (lumees/turkish-corpus-100b) — eval=5M hold-out, train=remainder",
        phase="v0",
    ),
    BucketSpec(
        name="en_dev",
        filename="en_dev.bin",
        train_filename="en_train.bin",
        description="English corpus (FineWeb-edu) — eval=5M hold-out, train=remainder",
        phase="v0",
    ),
)


# ---- Faz 11+ buckets — declared early so the engine knows their names -------
# These remain empty / opt-in until the data prep script tokenizes them.
V1_BUCKETS: tuple[BucketSpec, ...] = (
    BucketSpec(
        name="tr_long",
        filename="tr_long.bin",
        description="Turkish long-context (Wikipedia-TR long articles, book chunks)",
        phase="v1",
    ),
    BucketSpec(
        name="code",
        filename="code.bin",
        description="Code (TheStack-1.0 subset)",
        phase="v1",
    ),
    BucketSpec(
        name="recall",
        filename="recall.bin",
        description="Synthetic NIAH + factual QA",
        phase="v1",
    ),
)


def all_buckets() -> tuple[BucketSpec, ...]:
    return V0_BUCKETS + V1_BUCKETS


def discover_available_buckets(
    tokenized_dir: Path | str,
    include_v1: bool = False,
) -> dict[str, BucketSpec]:
    """Return the subset of buckets whose .bin file actually exists on disk.

    `include_v1=False` (default) means we only look at V0 buckets — Faz 11
    flips this to True. The engine reads this to decide which buckets to
    pass to `run_tournament`.
    """
    base = Path(tokenized_dir)
    targets = V0_BUCKETS + (V1_BUCKETS if include_v1 else tuple())
    return {b.name: b for b in targets if (base / b.filename).exists()}


def load_bucket_corpora(
    tokenized_dir: Path | str,
    seq_len: int,
    include_v1: bool = False,
) -> dict[str, MemmapCorpus]:
    """Open MemmapCorpus for each bucket's HELD-OUT eval file.

    The tournament probe will iterate over the returned dict; the order is
    `V0_BUCKETS` first (most commonly evaluated), then V1.
    """
    base = Path(tokenized_dir)
    specs = discover_available_buckets(base, include_v1=include_v1)
    return {
        name: MemmapCorpus(base / spec.filename, seq_len=seq_len)
        for name, spec in specs.items()
    }


def load_train_corpora(
    tokenized_dir: Path | str,
    seq_len: int,
    include_v1: bool = False,
) -> dict[str, MemmapCorpus]:
    """Open MemmapCorpus for each bucket's TRAINING corpus file.

    Returns the same bucket-name keys as `load_bucket_corpora` (so season-mix
    weights resolve consistently), but opens `train_filename` instead of
    `filename`. A bucket without a `train_filename` is silently omitted — that
    bucket is eval-only (e.g., Faz 11+ pre-split corpora like `recall`).

    The training data leak (eval drawn from training tokens) is prevented by
    keeping these two files disjoint: prep splits the streamed corpus into
    `*_train.bin` (large) and `*_dev.bin` (small held-out).
    """
    base = Path(tokenized_dir)
    specs = discover_available_buckets(base, include_v1=include_v1)
    out: dict[str, MemmapCorpus] = {}
    for name, spec in specs.items():
        if not spec.train_filename:
            continue
        train_path = base / spec.train_filename
        if not train_path.exists():
            continue
        out[name] = MemmapCorpus(train_path, seq_len=seq_len)
    return out
