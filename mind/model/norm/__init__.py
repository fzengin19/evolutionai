"""norm — normalization placement strategies.

Each module implements the norm strategy interface expected by Block._build_norm_strategy:
    - PreRMSStrategy: RMSNorm before attention and FFN (pre-norm)
    - PostRMSStrategy: RMSNorm after attention and FFN (post-norm)
    - SandwichStrategy: sandwich ordering: x → pre-norm → attn → post-norm → FFN → pre-norm
    - DeepNormStrategy: DeepNorm scaling for stable deep training

See MIND_V2_MASTER_PLAN.md §11.1 norm/ folder spec.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = [
    "PreRMSStrategy",
    "PostRMSStrategy",
    "SandwichStrategy",
    "DeepNormStrategy",
]

if TYPE_CHECKING:
    from mind.model.norm.pre_rms import PreRMSStrategy
    from mind.model.norm.post_rms import PostRMSStrategy
    from mind.model.norm.sandwich import SandwichStrategy
    from mind.model.norm.deep import DeepNormStrategy
