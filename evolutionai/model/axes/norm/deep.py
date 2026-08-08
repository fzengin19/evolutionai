"""DeepNorm axis (DeepNet-style residual+norm scaling).

LATENT: the block always wires PRE-norm, so the DeepNorm post-norm residual
form (``x = norm(alpha * x + sublayer(x))``) and its ``alpha`` / ``beta`` /
``n_sublayers`` parameters are not realized today -- selecting ``norm="deep"``
behaves as a plain RMSNorm. Becomes effective once the block consults the
norm axis's placement (pre vs post).
"""

from __future__ import annotations

import torch
from torch import Tensor

from evolutionai.core.interfaces.axes import PositionEncoding
from evolutionai.model.axes.norm.base import NormAxis
from evolutionai.model.primitives import rms_normalize


class DeepNorm(NormAxis):
    """DeepNorm: post-norm with alpha-scaled residual and beta-scaled sublayer init.

    The block applies the DeepNet residual ``x = norm(alpha * x + sublayer(x))``
    (plan section 8 risk); this axis owns the post-norm and the alpha/beta
    constants. ``alpha = sqrt(2 * N)`` with ``N`` the sublayer count, and
    ``beta = 1 / alpha``. ``scale_weights`` multiplies a sublayer's ``Linear``
    weights and biases by ``beta`` at init so the residual dominates at step 0.
    ``position`` is accepted for contract symmetry and is unused.
    """

    def __init__(self, dim: int, n_sublayers: int = 1, *, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.n_sublayers = int(n_sublayers)
        self.alpha = float((2 * self.n_sublayers) ** 0.5)
        self.beta = 1.0 / self.alpha
        self.eps = float(eps)
        self.weight = torch.nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor, position: PositionEncoding) -> Tensor:
        return rms_normalize(x, self.weight, self.eps)

    def scale_weights(self, module: torch.nn.Module) -> None:
        with torch.no_grad():
            for sub in module.modules():
                if isinstance(sub, torch.nn.Linear):
                    sub.weight.mul_(self.beta)
                    if sub.bias is not None:
                        sub.bias.mul_(self.beta)
