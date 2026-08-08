"""VRAM management and observability.

This is the single layer-1 surface for tuning the CUDA allocator and
querying its state. The functions are no-ops on CPU-only machines so
callers do not need to guard.

The split-size policy is exposed via :func:`configure_allocator`,
which sets ``PYTORCH_CUDA_ALLOC_CONF`` for *future* allocator
initialisation. The torch CUDA allocator reads the env var only on
its first use; reconfiguring mid-process cannot shrink the block
size of already-live blocks. We additionally call
:meth:`torch.cuda.empty_cache` so previously-allocated unused blocks
become eligible for the new policy.

Observability is provided by :func:`vram_snapshot` (current and peak
allocated / reserved MB) and :func:`reset_peak`. A soft ceiling is
tracked through :func:`vram_limit_mb`; enforcement of the limit is
out of scope (the step loop can poll the snapshot).
"""

from __future__ import annotations

import os

import torch

__all__ = [
    "configure_allocator",
    "vram_limit_mb",
    "set_vram_limit_mb",
    "vram_snapshot",
    "reset_peak",
]


_DEFAULT_SPLIT_MB = 256

_configured_split_mb: int | None = None
_configured_limit_mb: int | None = None


def configure_allocator(max_split_size_mb: int = _DEFAULT_SPLIT_MB) -> None:
    """Set the torch CUDA allocator split size and free cached blocks.

    The function writes ``PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:...``
    to the environment so the next CUDA allocator initialisation
    honours the policy. The variable is also cached locally so
    :func:`vram_snapshot` can report the active split size.

    On a CPU-only host the function stores the configuration and
    returns; nothing CUDA-related is touched.
    """
    global _configured_split_mb
    if max_split_size_mb <= 0:
        raise ValueError(f"max_split_size_mb must be positive, got {max_split_size_mb}")
    _configured_split_mb = int(max_split_size_mb)

    if not torch.cuda.is_available():
        return

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = (
        f"max_split_size_mb:{int(max_split_size_mb)}"
    )
    try:
        torch.cuda.empty_cache()
    except RuntimeError:
        pass


def vram_limit_mb() -> int | None:
    """Return the configured per-process VRAM ceiling in MB, or ``None``."""
    return _configured_limit_mb


def set_vram_limit_mb(limit_mb: int | None) -> None:
    """Record a soft VRAM ceiling for downstream monitoring.

    The ceiling is not enforced here; the step loop (or another
    observer) is expected to compare it against
    :func:`vram_snapshot` and trigger mitigation when the
    threshold is crossed.
    """
    global _configured_limit_mb
    if limit_mb is not None and limit_mb <= 0:
        raise ValueError(f"limit_mb must be positive or None, got {limit_mb}")
    _configured_limit_mb = int(limit_mb) if limit_mb is not None else None


def _mb(num_bytes: int) -> float:
    return float(num_bytes) / (1024.0 * 1024.0)


def vram_snapshot() -> dict[str, float | int | None]:
    """Return a snapshot of CUDA allocator state in megabytes.

    Keys (always present):
        ``device`` -- the cuda device index, or ``-1`` on CPU.
        ``allocated_mb`` -- bytes currently allocated by tensors.
        ``reserved_mb`` -- bytes currently held by the allocator.
        ``peak_allocated_mb`` -- high-water mark for ``allocated_mb``
            since the last :func:`reset_peak` call.
        ``peak_reserved_mb`` -- high-water mark for ``reserved_mb``
            since process start.
        ``split_size_mb`` -- the value last passed to
            :func:`configure_allocator`, or ``None``.

    On a CPU-only host every numeric field is ``0.0``.
    """
    if not torch.cuda.is_available():
        return {
            "device": -1,
            "allocated_mb": 0.0,
            "reserved_mb": 0.0,
            "peak_allocated_mb": 0.0,
            "peak_reserved_mb": 0.0,
            "split_size_mb": _configured_split_mb,
        }

    device_index = torch.cuda.current_device()
    return {
        "device": int(device_index),
        "allocated_mb": _mb(torch.cuda.memory_allocated(device_index)),
        "reserved_mb": _mb(torch.cuda.memory_reserved(device_index)),
        "peak_allocated_mb": _mb(torch.cuda.max_memory_allocated(device_index)),
        "peak_reserved_mb": _mb(torch.cuda.max_memory_reserved(device_index)),
        "split_size_mb": _configured_split_mb,
    }


def reset_peak() -> None:
    """Reset the peak-allocated and peak-reserved CUDA memory counters."""
    if not torch.cuda.is_available():
        return
    torch.cuda.reset_peak_memory_stats()