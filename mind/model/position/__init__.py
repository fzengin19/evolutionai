"""position — position encoding variants.

Each module implements the position interface expected by Block._build_position:
    - KerplePositionBias: learnable positional bias (Kerple paper)
    - RoPEPosition: Rotary Position Embedding
    - LatentPosition: MLA-lite low-rank latent position (DeepSeek-inspired)
    - NoPEPosition: no position encoding (noPE)

See MIND_V2_MASTER_PLAN.md §11.1 position/ folder spec.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = [
    "KerplePositionBias",
    "RoPEPosition",
    "LatentPosition",
    "NoPEPosition",
]

if TYPE_CHECKING:
    from mind.model.position.kerple import KerplePositionBias
    from mind.model.position.rope import RoPEPosition
    from mind.model.position.latent import LatentPosition
    from mind.model.position.nope import NoPEPosition
