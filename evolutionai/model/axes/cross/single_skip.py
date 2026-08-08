"""Single-skip cross connection.

One linear projection of the most recent prior tensor is added to ``x``.
The projection is initialised to zero so that at step 0 the connection
contributes nothing and ``forward(x, prior) == x`` (plan section 3.1
identity contract). Training then learns the residual contribution.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch.nn as nn
from torch import Tensor

from evolutionai.model.axes.cross.base import CrossAxis


class SingleSkipCross(CrossAxis):
    """Single skip: ``x + proj(prior[-1])`` with a zero-initialised projection."""

    kuark_kind = "single_skip"

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: Tensor, prior: Sequence[Tensor]) -> Tensor:
        if not prior:
            return x
        return x + self.proj(prior[-1])
