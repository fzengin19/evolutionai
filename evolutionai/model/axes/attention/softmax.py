"""Softmax attention axis -- the default attention kind (plan section 3.1).

Uses ``torch.nn.functional.scaled_dot_product_attention`` (SDPA) which is
a fused fast path on CPU/CUDA, so ``is_fast_path`` is ``True``.

The SDPA call passes ``is_causal=is_causal`` (default ``True`` from
:class:`BaseAttention`) so the next-token language-modelling objective
does NOT leak future positions into the loss -- the corpus emits
``(input, input shifted by one)`` so the model would otherwise attend
to its own label. This is a CORRECTNESS fix (plan §5.0 invariant #2);
it changes loss numbers (loss rises because the model now actually has
to predict) and any prior loss curves / A/B harness that targeted the
LEAKY objective will need re-validation.
"""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor

from evolutionai.model.axes.attention.base import BaseAttention

__all__ = ["SoftmaxAttention"]


class SoftmaxAttention(BaseAttention):
    """Scaled dot-product softmax attention via SDPA (the default kind)."""

    def _attend(
        self, q: Tensor, k: Tensor, v: Tensor, *, is_causal: bool = True,
    ) -> Tensor:
        approx = F.scaled_dot_product_attention(
            q, k, v, dropout_p=0.0, is_causal=is_causal,
        )
        return approx

    @property
    def is_fast_path(self) -> bool:
        return True
