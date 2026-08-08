"""Fixed token slice + exact-epoch window plan (the repetition axis).

The whole experiment turns on ONE quantity: how many times the model sees
the same token. To make that exact rather than approximate, windows are
NON-OVERLAPPING and each epoch is a shuffled pass over the same window
set. ``target repetitions`` is then literally the number of passes, not
an expectation over random offsets.

The plan depends only on ``(seed, n_windows, total)``, so both A/B arms
traverse a byte-identical window sequence (CRN). Objective routing draws
from a SEPARATE generator so that changing the mix cannot perturb the
data order.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

__all__ = ["TokenSlice", "epoch_window_plan", "fixed_eval_windows", "slice_tokens_for"]


class TokenSlice:
    """Read-only ``uint16`` token slice held in RAM, sliced into windows."""

    def __init__(
        self, path: Path, *, seq_len: int, offset_tokens: int, n_tokens: int
    ) -> None:
        raw = np.memmap(path, dtype=np.uint16, mode="r")
        end = offset_tokens + n_tokens
        if end > len(raw):
            raise ValueError(
                f"slice [{offset_tokens}, {end}) exceeds {path} ({len(raw)} tokens)"
            )
        self.path = path
        self.seq_len = int(seq_len)
        self.offset_tokens = int(offset_tokens)
        self.arr = np.array(raw[offset_tokens:end], dtype=np.uint16)
        self.n_tokens = int(len(self.arr))
        self.n_windows = (self.n_tokens - 1) // self.seq_len
        if self.n_windows < 1:
            raise ValueError(
                f"slice too small: {self.n_tokens} tokens for seq_len={seq_len}"
            )
        self._offsets = np.arange(self.seq_len + 1, dtype=np.int64)

    def window_starts(self) -> np.ndarray:
        """Non-overlapping window start offsets."""
        return np.arange(self.n_windows, dtype=np.int64) * self.seq_len

    def batch(
        self, starts: np.ndarray, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(x, y)`` where ``y`` is ``x`` shifted one token left."""
        windows = np.asarray(
            self.arr[starts[:, None] + self._offsets[None, :]], dtype=np.int64
        )
        tokens = torch.from_numpy(windows).to(device, non_blocking=True)
        return tokens[:, :-1], tokens[:, 1:]


def slice_tokens_for(
    *, steps: int, seqs_per_step: int, seq_len: int, target_repetitions: int
) -> int:
    """Token count whose exact-epoch reuse hits ``target_repetitions``."""
    seen = int(steps) * int(seqs_per_step) * int(seq_len)
    return max(int(seq_len) + 1, seen // int(target_repetitions))


def epoch_window_plan(n_windows: int, total: int, *, seed: int) -> np.ndarray:
    """Concatenate shuffled epochs over ``n_windows`` until ``total`` windows.

    Each epoch is a full permutation, so after ``k`` epochs every window has
    been visited exactly ``k`` times -- repetition count is exact, not an
    expectation.
    """
    rng = np.random.default_rng(seed)
    base = np.arange(n_windows, dtype=np.int64)
    chunks: list[np.ndarray] = []
    filled = 0
    while filled < total:
        chunks.append(rng.permutation(base))
        filled += n_windows
    return np.concatenate(chunks)[:total]


def fixed_eval_windows(corpus: TokenSlice, n_windows: int, *, seed: int) -> np.ndarray:
    """Deterministic evaluation windows -- identical for every arm and seed."""
    starts = corpus.window_starts()
    if len(starts) <= n_windows:
        return starts
    rng = np.random.default_rng(seed)
    picked = rng.choice(len(starts), size=n_windows, replace=False)
    return starts[np.sort(picked)]
