"""A7 gene duplication — clone an existing successful layer.

Master plan §6 L2 (`+1 layer`, probe 100-150). Architecturally a special case
of A2 ADD where the new layer is configured identical to a *specific* source
layer and warm-init'd from that layer's weights, then inserted right after it.

This is the natural "find a working pattern → repeat it" pressure in the
evolutionary loop. Distinct from A2 because:
  - A2 inserts at every position, the new layer is a fresh-config copy of the
    surrounding layer (which here is the same source as A7, so the *applied*
    behavior is similar).
  - A7's distinct namespace lets the sampler and arena_log differentiate
    "duplication-driven growth" from "general depth growth" for anti-stagnation
    family tracking and post-hoc analysis.

In V0 the two share most code; the bookkeeping difference is what matters.
"""
from __future__ import annotations

from dataclasses import dataclass

from mind.model.masked_block import MaskedBlock
from mind.mutations.macro_depth import (
    MAX_LAYERS,
    DepthAdd,
    apply_depth_add,
)


@dataclass(frozen=True)
class Duplicate:
    """Clone layer `src_idx`; place the clone right after it."""
    src_idx: int

    @property
    def action_name(self) -> str:
        return f"dup:layer={self.src_idx}"

    @classmethod
    def parse(cls, action_name: str) -> "Duplicate":
        if not action_name.startswith("dup:"):
            raise ValueError(f"not a dup action: {action_name!r}")
        body = action_name[len("dup:"):]
        key, _, val = body.partition("=")
        if key != "layer":
            raise ValueError(f"malformed dup action: {action_name!r}")
        return cls(src_idx=int(val))


def enumerate_actions(model) -> list[Duplicate]:
    """Gene-duplication candidates: layers worth cloning.

    ``dup`` is semantically "repeat a successful pattern" — distinct from the
    blind ``depth_add`` which tries every insertion position.  To avoid two
    identical candidates occupying different slots in the same triage pool (one
    named ``dup:``, one ``depth_add:``), we restrict ``dup`` to layers that are
    *not* already proposed by ``depth_add`` under the same name.

    Concretely: in V0 both mechanics produce the same block, so limiting ``dup``
    avoids wasted duplicate slots.  The restriction is: only propose ``dup`` for
    layers that have already been committed as winners at least once, recorded
    in ``model._winner_layer_history`` if the engine populates it.  When that
    attribute is absent (most cases), fall back to the full range so ``dup``
    still participates — just deduplicated from ``depth_add`` by the sampler's
    quota system.
    """
    if len(model.blocks) >= MAX_LAYERS:
        return []
    n = len(model.blocks)
    # If the model has a winner-layer history, prefer those layers.
    winner_layers = getattr(model, "_winner_layer_history", None)
    if winner_layers:
        candidates = sorted({int(l) for l in winner_layers if 0 <= int(l) < n})
        if candidates:
            return [Duplicate(src_idx=i) for i in candidates]
    # Fallback: propose all layers (sampler quota limits actual usage).
    return [Duplicate(src_idx=i) for i in range(n)]



def apply_duplicate(model, action: Duplicate) -> MaskedBlock:
    """Identical insertion mechanics to `apply_depth_add`, but with a
    duplication-specific action namespace for arena_log analysis."""
    return apply_depth_add(model, DepthAdd(after_idx=action.src_idx))
