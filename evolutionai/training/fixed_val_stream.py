"""Fixed validation stream (base plan F0-10).

A multi-day saturation decision cannot ride on a noisy, changing eval
set: the "< 0.3% improvement over the trailing window" rule needs a
deterministic measurement. The stream is defined ONCE at run start (a
seeded draw of dev-window start indices), reused at EVERY eval, and
persisted in the checkpoint as its DEFINITION -- the seed + the start
indices (a few KB), never the tensors (a checkpoint must not grow with
batch size). On resume the batches are re-materialised from the memmap
via ``MemmapCorpus.batch_from_starts`` and are byte-identical.

The batch geometry (40 batches of 8 x seq_len) is a spec constant,
deliberately DECOUPLED from the autofit-chosen train batch: autofit
picking a huge train batch must not change eval cost or semantics.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from evolutionai.training.loop import forward_and_loss

__all__ = [
    "FixedValStream",
    "VAL_BATCHES",
    "VAL_BATCH_SIZE",
    "VAL_STREAM_SEED",
]

# Base-run spec constants (docs/plans/2026-07-02-base-plan.md): fixed
# by design, changed only via a deliberate spec commit.
VAL_BATCHES = 40
VAL_BATCH_SIZE = 8
VAL_STREAM_SEED = 0


class FixedValStream:
    """Deterministic dev-batch stream over a memmap corpus."""

    def __init__(self, corpus: Any, *, seed: int, starts: np.ndarray) -> None:
        starts = np.asarray(starts, dtype=np.int64)
        if starts.ndim != 2:
            raise ValueError(f"starts must be (n_batches, batch_size); got {starts.shape}")
        self._corpus = corpus
        self._seed = int(seed)
        self._starts = starts
        self._seq_len = int(corpus.seq_len)

    # -- construction -----------------------------------------------------

    @classmethod
    def create(
        cls,
        corpus: Any,
        *,
        n_batches: int = VAL_BATCHES,
        batch_size: int = VAL_BATCH_SIZE,
        seed: int = VAL_STREAM_SEED,
    ) -> "FixedValStream":
        """Draw the stream definition ONCE (seeded) from the dev corpus."""
        rng = np.random.default_rng(int(seed))
        starts = rng.integers(
            0, corpus.max_window_start() + 1, size=(int(n_batches), int(batch_size)),
        )
        return cls(corpus, seed=seed, starts=starts)

    @classmethod
    def from_payload(cls, corpus: Any, payload: dict) -> "FixedValStream":
        """Rebuild the stream from a checkpointed definition.

        Refuses a definition whose geometry does not match the live
        corpus -- a silent geometry change would corrupt the val-loss
        history the saturation rule reads.
        """
        seq_len = int(payload["seq_len"])
        if seq_len != int(corpus.seq_len):
            raise ValueError(
                f"val stream seq_len {seq_len} != corpus seq_len {corpus.seq_len}"
            )
        starts = np.asarray(payload["starts"], dtype=np.int64)
        stream = cls(corpus, seed=int(payload["seed"]), starts=starts)
        if starts.shape[1] != int(payload["batch_size"]):
            raise ValueError(
                f"val stream batch_size {payload['batch_size']} != starts shape {starts.shape}"
            )
        return stream

    def payload(self) -> dict:
        """The persistable DEFINITION: seed + indices, never tensors."""
        return {
            "seed": self._seed,
            "seq_len": self._seq_len,
            "batch_size": int(self._starts.shape[1]),
            "n_batches": int(self._starts.shape[0]),
            "starts": self._starts.tolist(),
        }

    # -- use ---------------------------------------------------------------

    def batches(self):
        """Yield the fixed ``(input, target)`` batches, always in order."""
        for row in self._starts:
            yield self._corpus.batch_from_starts(row)

    def evaluate(
        self,
        net: Any,
        *,
        loss_fn: Any,
        device: str,
        autocast_dtype: "torch.dtype | None" = None,
        perf_fast: bool = False,
    ) -> float:
        """Token-weighted mean loss over the fixed batches, under no_grad.

        Runs the SAME forward path as training (``forward_and_loss``) so
        the val number is comparable across the run; fixed batch order +
        no_grad makes two back-to-back calls return the same loss.
        """
        was_training = bool(net.training)
        net.eval()
        try:
            with torch.no_grad():
                total = 0.0
                tokens = 0
                for x_np, y_np in self.batches():
                    x = torch.as_tensor(x_np, device=device, dtype=torch.long)
                    y = torch.as_tensor(y_np, device=device, dtype=torch.long)
                    out, _ = forward_and_loss(
                        net, x, y, perf_fast=perf_fast, loss_fn=loss_fn,
                        autocast_dtype=autocast_dtype, device=device,
                    )
                    count = int(getattr(out, "token_count", x.numel()))
                    total += float(out.scalar) * count
                    tokens += count
                return total / max(tokens, 1)
        finally:
            if was_training:
                net.train()
