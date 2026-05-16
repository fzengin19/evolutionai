"""mind/data — MindAI v2 data pipeline.

Public API (re-exported here for convenient access):
    from mind.data import load_tokenizer, encode, decode, apply_chat, vocab_info
    from mind.data import MemmapCorpus, CorpusInfo, load_memmap, corpus_info, discover_corpora
    from mind.data import BucketSpec, V0_BUCKETS, V1_BUCKETS, all_buckets
    from mind.data import discover_available_buckets, load_bucket_corpora, load_train_corpora
    from mind.data import quality_filter, REASONS, FilterResult, empty_stats
    from mind.data import SeasonConfig, SEASON, season_mix, current_phase, dominant_bucket

Private submodules (import directly when needed):
    from mind.data.quality import REASONS
"""

from __future__ import annotations

from mind.data.tokenizer import (
    REQUIRED_SPECIALS,
    apply_chat,
    decode,
    encode,
    load_tokenizer,
    vocab_info,
)
from mind.data.corpus import (
    CorpusInfo,
    MemmapCorpus,
    corpus_info,
    discover_corpora,
    load_memmap,
)
from mind.data.buckets import (
    BucketSpec,
    V0_BUCKETS,
    V1_BUCKETS,
    all_buckets,
    discover_available_buckets,
    load_bucket_corpora,
    load_train_corpora,
)
from mind.data.quality import (
    FilterResult,
    REASONS,
    empty_stats,
    quality_filter,
)
from mind.data.curriculum import (
    SeasonConfig,
    SEASON,
    current_phase,
    dominant_bucket,
    season_mix,
)

__all__ = [
    # tokenizer
    "REQUIRED_SPECIALS",
    "load_tokenizer",
    "encode",
    "decode",
    "apply_chat",
    "vocab_info",
    # corpus
    "CorpusInfo",
    "MemmapCorpus",
    "corpus_info",
    "discover_corpora",
    "load_memmap",
    # buckets
    "BucketSpec",
    "V0_BUCKETS",
    "V1_BUCKETS",
    "all_buckets",
    "discover_available_buckets",
    "load_bucket_corpora",
    "load_train_corpora",
    # quality
    "FilterResult",
    "REASONS",
    "empty_stats",
    "quality_filter",
    # curriculum
    "SeasonConfig",
    "SEASON",
    "current_phase",
    "dominant_bucket",
    "season_mix",
]
