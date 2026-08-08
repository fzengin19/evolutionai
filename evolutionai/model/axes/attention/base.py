"""Attention-axis base: shared qkv/proj/qk-norm/position skeleton (plan section 3.1).

Concrete attention kinds (softmax, relu2, differential, sigmoid, sparse,
mamba) subclass ``BaseAttention`` and only override ``_attend`` (and, for
state-space models, the full ``forward``). The layer-0 ABC
``AttentionAxis`` is re-exported under the same local name.

Composition-root rule (plan section 3.8): ``BaseAttention`` calls
``nn.Module.__init__`` directly (not ``super().__init__``) because the
``AttentionAxis`` ABC ``__init__`` raises ``NotImplementedError`` to forbid
contract instantiation.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor

from evolutionai.core.interfaces.axes import AttentionAxis
from evolutionai.model.primitives import rms_normalize

__all__ = ["AttentionAxis", "BaseAttention"]


class BaseAttention(AttentionAxis):
    """Shared skeleton for projection-based attention kinds.

    Subclasses implement ``_attend(q, k, v) -> Tensor`` where the three
    tensors have shape ``(batch, n_heads, seq, head_dim)`` and the result
    shares that shape. The base handles qkv projection, head reshaping,
    position-encoding application, optional ``qk_norm`` scaling, and the
    output projection back to ``dim``.
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        head_dim: int,
        *,
        qk_norm: bool = False,
        norm_eps: float = 1e-6,
    ) -> None:
        nn.Module.__init__(self)
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.inner_dim = self.n_heads * self.head_dim
        self.qk_norm = bool(qk_norm)
        self.norm_eps = float(norm_eps)
        self.qkv = nn.Linear(self.dim, 3 * self.inner_dim, bias=False)
        self.out = nn.Linear(self.inner_dim, self.dim, bias=False)
        if self.qk_norm:
            self.q_norm = nn.Parameter(torch.ones(self.head_dim))
            self.k_norm = nn.Parameter(torch.ones(self.head_dim))
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def _split_heads(self, qkv: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        b, s, _ = qkv.shape
        qkv = qkv.view(b, s, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        return (
            q.permute(0, 2, 1, 3),
            k.permute(0, 2, 1, 3),
            v.permute(0, 2, 1, 3),
        )

    def _merge_heads(self, x: Tensor) -> Tensor:
        b, h, s, _ = x.shape
        x = x.permute(0, 2, 1, 3).contiguous()
        return x.view(b, s, h * self.head_dim)

    def _maybe_apply_position(
        self, q: Tensor, k: Tensor, position: object
    ) -> tuple[Tensor, Tensor]:
        encoder = getattr(position, "encode", None)
        if callable(encoder):
            q = encoder(q)
            k = encoder(k)
        return q, k

    def _maybe_qk_norm(self, q: Tensor, k: Tensor) -> tuple[Tensor, Tensor]:
        if self.qk_norm:
            q = rms_normalize(q, self.q_norm, self.norm_eps)
            k = rms_normalize(k, self.k_norm, self.norm_eps)
        return q, k

    # Default causal mask policy for the next-token language-modelling
    # contract (plan §3.1; the corpus emits ``(input, target)`` where
    # ``target = input shifted by one`` -- ``evolutionai.data.corpus``).
    # Every autoregressive attention axis MUST mask future positions
    # so the model cannot attend to the label. Override to ``False``
    # only for non-causal axes (bidirectional encoders; none exist in
    # Phase 1-3 but the hook is reserved for Phase 13 deferred kinds).
    is_causal: bool = True

    def _attend(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        raise NotImplementedError

    @property
    def is_fast_path(self) -> bool:
        return False

    def forward(self, x: Tensor, position: object) -> Tensor:
        if x.dim() == 4 and x.shape[1] == self.n_heads and x.shape[-1] == self.head_dim:
            b, h, s, d_h = x.shape
            x3 = x.permute(0, 2, 1, 3).contiguous().view(b, s, h * d_h)
            out3 = self._run_forward_3d(x3, position)
            return out3.view(b, s, h, d_h).permute(0, 2, 1, 3).contiguous()
        return self._run_forward_3d(x, position)

    def _run_forward_3d(self, x: Tensor, position: object) -> Tensor:
        q, k, v = self._split_heads(self.qkv(x))
        q, k = self._maybe_apply_position(q, k, position)
        q, k = self._maybe_qk_norm(q, k)
        # ``is_causal`` is class-level (next-token contract) but the
        # hook is preserved so a non-causal axis can opt out in the
        # future (e.g. bidirectional Phase 13 kinds).
        out = self._attend(q, k, v, is_causal=self.is_causal)
        return self.out(self._merge_heads(out))
