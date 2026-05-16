"""attention — attention mechanism variants.

Each module implements the attention interface expected by Block._build_attention:
    - SoftmaxAttention: standard softmax-based multi-head attention
    - ReLU2Attention: ReLU²-sparse attention (learnable top-k pattern)
    - DifferentialAttention: two-softmax difference attention
    - SigmoidAttention: linear-compensated sigmoid attention

See MIND_V2_MASTER_PLAN.md §11.1 attention/ folder spec.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = [
    "SoftmaxAttention",
    "ReLU2Attention",
    "DifferentialAttention",
    "SigmoidAttention",
]

if TYPE_CHECKING:
    from mind.model.attention.softmax import SoftmaxAttention
    from mind.model.attention.relu2 import ReLU2Attention
    from mind.model.attention.differential import DifferentialAttention
    from mind.model.attention.sigmoid import SigmoidAttention
