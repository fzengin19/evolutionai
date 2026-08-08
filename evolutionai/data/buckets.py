"""Sequence buckets — sampling-probability provider (plan section 3, section 6 Faz 1).

Buckets partition the token stream into categories with separate sampling
probabilities. The general bucket is always active and has uniform weight.
Opt-in buckets (e.g. ``category_code``) can be enabled per training run.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from evolutionai.core.errors import BucketError


@runtime_checkable
class BucketProtocol(Protocol):
    """Sampling-weight provider interface (composition root accepts any impl)."""

    def weights(
        self,
        *,
        seq_len: int,
        vocab_size: int,
        requested: list[str] | None = None,
    ) -> dict[str, float]: ...


class SequenceBuckets:
    """Active bucket set with normalized sampling weights.

    The general bucket is always present. Opt-in buckets can be added via
    the ``active`` constructor arg. All buckets share a uniform weight
    distribution; future implementations can override with non-uniform
    scheduling.
    """

    V0_GENERAL_BUCKET = "general"

    def __init__(self, active: list[str]) -> None:
        if not active:
            raise BucketError("SequenceBuckets requires at least one active bucket")
        all_buckets: set[str] = {self.V0_GENERAL_BUCKET}
        all_buckets.update(active)
        self._active: frozenset[str] = frozenset(all_buckets)

    def weights(
        self,
        *,
        seq_len: int,  # noqa: ARG003 — reserved for future per-seq_len policies
        vocab_size: int,  # noqa: ARG003 — reserved for future per-vocab policies
        requested: list[str] | None = None,
    ) -> dict[str, float]:
        if requested:
            unknown = [bucket for bucket in requested if bucket not in self._active]
            if unknown:
                raise BucketError(f"Unknown bucket(s): {unknown}")
            pool: list[str] = list(requested)
        else:
            pool = list(self._active)
        weight = 1.0 / len(pool)
        return {bucket: weight for bucket in pool}


__all__ = ["BucketProtocol", "SequenceBuckets"]
