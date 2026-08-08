"""Shared model primitives: RMSNorm, FactorizedEmbedding.

Primitives are leaf modules reused across axes. They are not policy
classes (no swappable strategy), so they are not abstracted via ABC.
Norm-axis impls use the ``rms_normalize`` helper directly with their
own ``nn.Parameter`` scale, avoiding a per-axis concrete ``RMSNorm``
construction (plan section 3.8 -- concrete instantiation only in the
composition root).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

__all__ = ["RMSNorm", "FactorizedEmbedding", "rms_normalize"]


def rms_normalize(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """Root-mean-square normalize ``x`` over the last dimension and scale by ``weight``.

    Computes ``weight * x / sqrt(mean(x**2) + eps)`` in float32 for numerical
    stability, casting the result back to the input dtype. No mean subtraction
    (RMSNorm style). Shared by the norm-axis impls and the ``RMSNorm`` primitive.
    """
    dtype = x.dtype
    x32 = x.to(dtype=torch.float32)
    var = x32.pow(2).mean(dim=-1, keepdim=True)
    x32 = x32 * torch.rsqrt(var + eps)
    return (weight.to(dtype=torch.float32) * x32).to(dtype=dtype)


class RMSNorm(nn.Module):
    """Root-mean-square layer normalization (Zhang & Sennrich 2019).

    Normalises ``x`` by its per-token RMS and applies a learnable
    scale ``g`` initialised to ones with no bias. Convenience wrapper
    around ``rms_normalize`` for callers that prefer a stateful module
    (e.g. attention ``qk_norm``).
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        nn.Module.__init__(self)
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))

    def forward(self, x: Tensor) -> Tensor:
        return rms_normalize(x, self.weight, self.eps)


class FactorizedEmbedding(nn.Module):
    """Token embedding with optional low-rank factorization (plan section 3.2).

    ``rank == 0`` (the default) is the standard mode: a single
    ``(vocab_size, dim)`` table is looked up, and the output head is
    optionally tied to the same weight via ``tie_output``. ``rank > 0``
    factors the lookup through a ``vocab -> rank`` table followed by a
    linear ``rank -> dim`` projection, reducing parameter count for
    very large vocabularies while keeping the output stream dimension
    ``dim`` unchanged. With ``tie_output=True`` (default) the factored
    mode derives the output head from the same factorisation (see
    :attr:`output_weight`), so BOTH sides cost only
    ``vocab*rank + rank*dim`` params; ``tie_output=False`` stores a
    separate full ``(vocab, dim)`` head.
    """

    def __init__(
        self,
        vocab_size: int,
        dim: int,
        rank: int = 0,
        *,
        tie_output: bool = True,
    ) -> None:
        nn.Module.__init__(self)
        self.vocab_size = int(vocab_size)
        self.dim = int(dim)
        self.rank = int(rank)
        self.tie_output = bool(tie_output)
        if self.rank <= 0:
            self.weight = nn.Parameter(torch.randn(self.vocab_size, self.dim) * 0.02)
            if not self.tie_output:
                self.head_weight = nn.Parameter(torch.randn(self.vocab_size, self.dim) * 0.02)
        else:
            self.factor = nn.Parameter(torch.randn(self.vocab_size, self.rank) * 0.02)
            self.proj = nn.Linear(self.rank, self.dim, bias=False)
            # ``tie_output=True`` (the memory-efficient default for a large
            # vocab) derives the output head FROM the factorisation
            # (``output_weight``) instead of storing a full
            # ``(vocab, dim)`` head -- so the factored mode stores only
            # ``vocab*rank + rank*dim`` params on BOTH sides. A separate
            # untied head is allocated only when explicitly requested.
            if not self.tie_output:
                self.head_weight = nn.Parameter(torch.randn(self.vocab_size, self.dim) * 0.02)

    @property
    def output_weight(self) -> Tensor:
        """Effective ``(vocab, dim)`` output head weight.

        rank<=0 tied: the shared input table. rank>0 tied: the head is
        *derived* from the factorisation (``factor @ proj.weight.t()``),
        so no full head tensor is stored yet a full ``(vocab, dim)``
        matrix is materialised on demand for the fused linear cross-entropy
        (which needs a single weight matrix). Autograd flows through the
        product back into ``factor`` / ``proj``. rank>0 untied / rank<=0
        untied: the stored ``head_weight``.
        """
        if self.rank <= 0:
            return self.weight if self.tie_output else self.head_weight
        if self.tie_output:
            return self.factor @ self.proj.weight.t()
        return self.head_weight

    def forward(self, tokens: Tensor) -> Tensor:
        """Map token ids ``tokens`` to dense vectors of shape ``(..., dim)``."""
        if self.rank <= 0:
            return torch.nn.functional.embedding(tokens, self.weight)
        factored = torch.nn.functional.embedding(tokens, self.factor)
        return self.proj(factored)

    def decode(self, hidden: Tensor) -> Tensor:
        """Project hidden states ``(., dim)`` to logits ``(., vocab_size)``."""
        return hidden @ self.output_weight.t()
