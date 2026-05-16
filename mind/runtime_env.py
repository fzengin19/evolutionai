"""Runtime environment hardening that must run before importing torch."""
from __future__ import annotations

import os


# Plan §14A.1 full allocator config. expandable_segments uses VMM-style
# page-level remap to fight fragmentation; garbage_collection_threshold:0.8
# triggers GC at 80% pool occupancy so tournament-to-tournament accumulation
# doesn't linger; max_split_size_mb:128 prevents the large width-grown FFN
# tensors from being split.
ALLOC_CONF: str = (
    "expandable_segments:True,garbage_collection_threshold:0.8,max_split_size_mb:128"
)


def configure_torch_runtime() -> None:
    os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", ALLOC_CONF)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", ALLOC_CONF)
