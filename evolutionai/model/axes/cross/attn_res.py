"""Attention Residuals cross connection (Kimi Team, arXiv 2603.15031).

Standard residuals accumulate every earlier layer output with a fixed unit
weight -- a single compressed state, the depth-wise analogue of an RNN. AttnRes
replaces that fixed accumulation with **softmax attention over depth**: each
layer computes input-dependent weights over the individual earlier layer
outputs and rebuilds its input as a weighted combination. The paper's headline
for us is not the loss delta but Fig. 7: with AttnRes the compute-optimal
shape moves from ``d_model/L_b ~ 60`` to ``~45`` -- deeper-and-narrower starts
paying, which is the axis this project grows along.

Why this belongs in the ``cross`` family: the family's contract already hands
each block ``prior`` -- the residual-stream state at every earlier block
boundary. That is exactly AttnRes's source list. The neighbours in the family
are the paper's own baselines: ``multi_skip`` is a static, input-INDEPENDENT
mix of the same sources, i.e. the DenseFormer arm that scores 1.767 against a
1.766 baseline (no gain at all), while Full AttnRes reaches 1.737. If this axis
does nothing here, the ablation says the reason to check first is whether the
weights really are input-dependent.

Two adaptations this project's contracts force, both deliberate:

**Disjoint sources, not cumulative prefixes.** ``prior[i]`` is the running
residual state, so each entry already contains all earlier ones; attending over
those would mix nested prefixes rather than individual layer outputs. The
paper's ``b_n`` are per-block SUMS, so the disjoint outputs are recovered by
differencing consecutive boundary states::

    v_0 = prior[0]                       # the token embedding
    v_i = prior[i] - prior[i-1]          # output of block i-1
    v_l = x - prior[-1]                  # output of the block just before us

``sum(v) == x`` identically, so the ordinary residual stream is the all-weights-
one corner of this mechanism (the paper's structured-matrix view, §6.2).

**Born at exact identity.** Every cross axis must satisfy the identity contract
of plan §3.1, and softmax over finite logits can never place exactly 1.0 on one
source. So the mixture enters through a zero-initialised scalar gate::

    out = x + g * (sum_i alpha_i v_i - x),     g init 0  =>  out == x

The mechanism is fully reachable (``g -> 1`` is pure AttnRes); it just starts
where the network already is. That matters far more here than in the paper: the
paper zero-inits its pseudo-queries because at step 0 nothing is trained yet, so
an equal-weight average is harmless. When a block docks onto a TRAINED frozen
base, an equal-weight average would bury the base's meaningful last state at
weight ``1/(n+1)`` and burn the new block's ramp re-learning to ignore the rest.

Everything the paper's ablation calls load-bearing is kept verbatim: softmax
(not sigmoid: 1.741), RMSNorm on the keys (1.743/1.750 without), a single
learned pseudo-query per site (multi-head depth attention is worse: 1.752), and
attention over ALL sources (a last-8 sliding window only reaches 1.764).

**NOT in the lego-generation pool.** Registered so it is buildable and
testable; ``random_legos.CROSS_CHOICES`` is untouched until it wins an isolated
A/B -- the same treatment as ``kda`` and ``mamba3_mimo``. Note that registering
a kind DOES change ``compute_catalog_hash()``, so an in-flight campaign holding
the old hash would stop with ``CatalogDriftError`` by design.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
from torch import Tensor

from evolutionai.model.axes.cross.base import CrossAxis
from evolutionai.model.primitives import rms_normalize

__all__ = ["AttnResCross"]


class AttnResCross(CrossAxis):
    """Depth-wise softmax retrieval over prior layer outputs; identity at init."""

    kuark_kind = "attn_res"

    def __init__(self, dim: int, *, norm_eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.norm_eps = float(norm_eps)
        # Learned pseudo-query, one d-vector for this site (paper Eq. 3).
        # Zero-init => uniform attention; the gate below is what makes the
        # module start as the identity, so this stays a neutral prior.
        self.query = nn.Parameter(torch.zeros(dim))
        # RMSNorm weight for the keys -- stops large-magnitude sources from
        # dominating the softmax (the paper's phi(q, k) = exp(q . RMSNorm(k))).
        self.key_weight = nn.Parameter(torch.ones(dim))
        # Zero-init mixing gate: identity contract, plan section 3.1.
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x: Tensor, prior: Sequence[Tensor]) -> Tensor:
        if not prior:
            return x
        # Disjoint layer outputs from cumulative boundary states (see module doc).
        sources = [prior[0]]
        for i in range(1, len(prior)):
            sources.append(prior[i] - prior[i - 1])
        sources.append(x - prior[-1])

        values = torch.stack(sources, dim=0)  # (n, b, s, d)
        keys = rms_normalize(values, self.key_weight, self.norm_eps)
        logits = torch.einsum("d,nbsd->nbs", self.query.to(keys.dtype), keys)
        alpha = torch.softmax(logits.float(), dim=0).to(values.dtype)
        mix = (alpha.unsqueeze(-1) * values).sum(dim=0)
        return x + self.gate.to(x.dtype) * (mix - x)
