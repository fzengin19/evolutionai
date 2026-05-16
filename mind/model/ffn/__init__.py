"""ffn — feed-forward network variants.

Each module implements the FFN interface expected by Block._build_ffn:
    - SwiGLU: SwiGLU activation (DeepSeek, Llama, GPT use this)
    - GeGLU: GeGLU activation
    - VanillaMLP: standard ReLU-based MLP
    - ReLU2FFN: ReLU²-squared FFN

See MIND_V2_MASTER_PLAN.md §11.1 ffn/ folder spec.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = [
    "SwiGLU",
    "GeGLU",
    "VanillaMLP",
    "ReLU2FFN",
]

if TYPE_CHECKING:
    from mind.model.ffn.swiglu import SwiGLU
    from mind.model.ffn.geglu import GeGLU
    from mind.model.ffn.vanilla import VanillaMLP
    from mind.model.ffn.relu2_ffn import ReLU2FFN
