"""Kimi Delta Attention axis (Kimi Linear, arXiv 2510.26692; Kimi K3, 2026-07).

KDA is the delta-rule linear-attention family ONE step past Gated DeltaNet:
where GDN decays its fast-weight state with a **scalar per head**, KDA uses a
**diagonal (per-channel) forget gate**, so each channel of the recurrent state
keeps its own timescale. It also gates its output through a full-rank,
input-dependent projection. That is not a two-line change to the GDN gate --
``fla`` ships it as its own layer (``fla/layers/kda.py``) with dedicated
chunk / fused-recurrent / gate / wy_fast kernels, so this axis wraps that
layer rather than re-parameterising :class:`GDNAttention`.

Kimi K3 changed the decay parameterisation relative to Kimi Linear: instead of
the unbounded ``g = -exp(A_log) * softplus(z)``, the log-decay is bounded from
below (paper: ``g = g_min * sigmoid(exp(A) z)`` with ``g_min = -5`` and
``A`` init 0). The point is numerical, and it buys speed: with the reciprocal
cumulative decay kept inside the BF16 range, the intra-chunk DIAGONAL tiles can
use dense TensorCore matmuls instead of the explicit position-pair path. This
axis therefore fixes ``safe_gate=True`` + ``lower_bound=-5.0``, which is how
``fla`` exposes that bounded-gate fast path (fla realises the bound by clamping
the gate to ``[lower_bound, 0)`` -- same intent as the paper's scaled sigmoid
and the same kernel consequence, not a bit-identical formula). ``safe_gate``
also switches ``A_log`` init to zeros, matching the paper's ``A_h = 0``.
Measured, not assumed: at dock dims (448 / 7 heads / 64, b=4 s=1024, bf16) the
bounded path runs 5.78 vs 6.20 ms/step fwd+bwd, ~7% faster -- the flag engages
something real, though at this size the win is modest.

Every other construction argument mirrors :class:`GDNAttention`'s
arena-winning configuration (``expand_v=2``, chunk mode, causal short conv of
size 4). Two honest caveats on that mirror:

* The arena tested *GatedDeltaNet*, so ``expand_v=2`` is inherited, not
  evidenced for KDA (fla's own KDA default is ``expand_v=1``).
* **Same shape args do NOT mean same parameter count.** KDA's projection set
  differs, so at dock dims (448 / 7 heads / 64) this axis is ~7% SMALLER than
  ``gdn``: 1,502,727 vs 1,619,214. No ``expand_v`` lands within 1% (2.25 gives
  +2.2% at a kernel-unfriendly ``head_v_dim=144``), so the gap is kept and
  declared rather than tuned away. **A gdn-vs-kda A/B must normalise
  parameters** -- at lego level the generator's param band already does this;
  an axis-level race must do it explicitly.

**NOT in the lego-generation pool.** Registered so it is buildable and
testable, but deliberately excluded from ``random_legos.ATTENTION_CHOICES``
until it wins an isolated A/B against ``gdn`` -- same treatment as
``mamba3_mimo``. Every extra pool type splits the growth predictor's data
budget, so a type earns pool membership with evidence, not with novelty.

What actually enforces that exclusion (checked, not assumed): **no candidate
generator enumerates the registry.** The only ``.kinds()`` call sites are
``model/catalog.py`` (hash payload) and the M2 accept script; the pools are
explicit allowlists -- ``random_legos.ATTENTION_CHOICES`` and
``legos.VALID_AXES`` -- and neither mentions ``kda``. Registration alone
cannot leak a kind into the pool.

Registration is NOT side-effect free, though: ``compute_catalog_hash()``
hashes ``sorted(attention_reg.kinds())``, so adding this kind CHANGED the
engine catalog hash. Any campaign whose run-state stored the previous hash
would now hit ``CatalogDriftError`` at its next commit (by design -- SPEC v2
T5 forbids silently adopting a drifted catalog). Checked at the time of
writing: the only run-state checkpoint on disk predates the hash field
(``catalog_hash=None``), so nothing in flight was broken.

The wrapper follows the ``mamba2``/``gdn`` optional-kernel convention: the
import is lazy + guarded, so the ``evolutionai`` package imports fine without
``fla``; only CONSTRUCTING the axis requires it. The fla kernels are
Triton-based -- forward requires CUDA inputs (this project's tests are
GPU-mandatory).

Contract notes:

* ``position`` is ignored -- like the mamba axes and ``gdn``, the recurrent
  decay + short conv carry position implicitly, so kda layers pair with NoPE.
  (K3 leans on exactly this: its global-attention layers run NoPE because the
  interleaved KDA layers already supply position sensitivity.)
* ``qk_norm`` is accepted for the registry contract but unused: the fla layer
  normalises q/k internally and gates its output through a fused RMSNorm, so an
  extra external qk-norm would double-apply.
* There is no ``use_gate`` switch as on ``gdn``: KDA's output gate is part of
  the layer.
"""

from __future__ import annotations

import torch.nn as nn
from torch import Tensor

from evolutionai.core.interfaces.axes import AttentionAxis

__all__ = ["KDAAttention", "fla_kda_available"]

try:  # pragma: no cover - availability depends on the runtime environment
    from fla.layers import KimiDeltaAttention as _FlaKimiDeltaAttention

    _HAS_FLA_KDA = True
except Exception:  # noqa: BLE001 - any import failure means the axis is absent
    _FlaKimiDeltaAttention = None
    _HAS_FLA_KDA = False

# Kimi K3 bounded log-decay (paper Eq. 5): every retention factor stays above
# exp(-5), which keeps the reciprocal cumulative decay inside BF16 range.
_LOG_DECAY_LOWER_BOUND = -5.0


def fla_kda_available() -> bool:
    """Whether the ``flash-linear-attention`` KimiDeltaAttention layer imported."""
    return _HAS_FLA_KDA


class KDAAttention(AttentionAxis):
    """Kimi Delta Attention sequence mixer behind the attention-axis contract.

    Interface matches every attention axis: ``__init__(dim, n_heads,
    head_dim, *, qk_norm=...)`` and ``forward(x, position)`` accepting a
    3-D ``(b, s, dim)`` or head-split 4-D ``(b, heads, s, head_dim)``
    tensor and returning the same rank.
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
        if not _HAS_FLA_KDA:
            raise ImportError(
                "attention kind 'kda' needs the flash-linear-attention package "
                "(fla) with KimiDeltaAttention -- not importable in this environment"
            )
        nn.Module.__init__(self)
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.qk_norm = bool(qk_norm)  # contract kwarg; fla normalises internally
        self.norm_eps = float(norm_eps)
        # gdn's arena-winning shape, verbatim, plus the K3 bounded-gate fast path.
        self.inner = _FlaKimiDeltaAttention(
            hidden_size=self.dim,
            head_dim=self.head_dim,
            num_heads=self.n_heads,
            expand_v=2,
            mode="chunk",
            use_short_conv=True,
            conv_size=4,
            safe_gate=True,
            lower_bound=_LOG_DECAY_LOWER_BOUND,
            norm_eps=self.norm_eps,
        )

    @property
    def is_fast_path(self) -> bool:
        # Chunked Triton kernel -- no Python loop over the sequence.
        return True

    def forward(self, x: Tensor, position: object) -> Tensor:
        if x.dim() == 4 and x.shape[1] == self.n_heads and x.shape[-1] == self.head_dim:
            b, h, s, d_h = x.shape
            x3 = x.permute(0, 2, 1, 3).contiguous().view(b, s, h * d_h)
            out3, _, _ = self.inner(x3)
            return out3.view(b, s, h, d_h).permute(0, 2, 1, 3).contiguous()
        out, _, _ = self.inner(x)
        return out
