"""Multi-skip cross connection.

Every prior tensor is projected by a single shared linear layer and the
result is summed into ``x``. The projection is initialised to zero so
the identity contract holds at step 0 (plan section 3.1). Sharing one
projection across all priors keeps the parameter count independent of
the (dynamic) number of prior layers.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch.nn as nn
from torch import Tensor

from evolutionai.model.axes.cross.base import CrossAxis


class MultiSkipCross(CrossAxis):
    """Multi-skip: ``x + sum(proj(p) for p in prior)`` with a zero-initialised projection."""

    kuark_kind = "multi_skip"

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: Tensor, prior: Sequence[Tensor]) -> Tensor:
        if not prior:
            return x
        contrib = self.proj(prior[0])
        for p in prior[1:]:
            contrib = contrib + self.proj(p)
        return x + contrib
