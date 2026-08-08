"""ReLU^2 FFN axis (ReLU squared nonlinearity in the FFN)."""

from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from evolutionai.model.axes.ffn.base import FFNAxis


class ReLU2FFN(FFNAxis):
    """ReLU^2 feed-forward axis: squared-ReLU activation MLP.

    ``w2(relu(w1(x)) ** 2)`` -- up-project with ``w1`` (dim ->
    hidden_dim), apply the squared-ReLU nonlinearity from So et al.
    (2021) "Primer", then project back to the model dimension with
    ``w2``. Squaring ReLU keeps the positive pass-through while
    sharpening the activation.
    """

    def __init__(self, dim: int, hidden_dim: int) -> None:
        nn.Module.__init__(self)
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        h = F.relu(self.w1(x))
        return self.w2(h * h)
