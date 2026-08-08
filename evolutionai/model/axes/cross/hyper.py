"""Hyper cross connection (FiLM-style modulation from prior layers).

A small hypernetwork conditions a feature-wise affine modulation of
``x`` on the most recent prior tensor:

    out = gamma * x + beta

where ``(gamma, beta)`` are produced by ``Linear(dim, 2*dim)`` applied
to ``prior[-1]``. The hypernetwork weights are initialised to zero and
the bias is set so that ``gamma = 1`` and ``beta = 0`` at init, which
makes ``out = x`` and satisfies the identity contract of plan
section 3.1. Training then learns the modulation.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
from torch import Tensor

from evolutionai.model.axes.cross.base import CrossAxis


class HyperCross(CrossAxis):
    """FiLM-style cross: ``gamma * x + beta`` with gamma=1, beta=0 at init."""

    kuark_kind = "hyper"

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.proj = nn.Linear(dim, 2 * dim)
        nn.init.zeros_(self.proj.weight)
        with torch.no_grad():
            self.proj.bias[:dim].fill_(1.0)
            self.proj.bias[dim:].fill_(0.0)

    def forward(self, x: Tensor, prior: Sequence[Tensor]) -> Tensor:
        if not prior:
            return x
        params = self.proj(prior[-1])
        gamma, beta = params.chunk(2, dim=-1)
        return gamma * x + beta
