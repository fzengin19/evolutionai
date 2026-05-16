"""Runtime environment hardening that must run before importing torch."""
from __future__ import annotations

import os


def configure_torch_runtime() -> None:
    os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "max_split_size_mb:128")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
