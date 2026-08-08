"""Experiment-side registry injection: adds the input-INDEPENDENCE control.

The first pilot compared ``attn_res`` against ``multi_skip`` and read the gap
as "input-dependent weighting is what wins". That read was CONFOUNDED: the two
axes differ in *two* ways at once --

* ``multi_skip`` mixes the RAW ``prior`` entries, which are cumulative
  boundary states (each already contains all earlier ones);
* ``attn_res`` mixes DIFFERENCED sources (disjoint per-block outputs).

So the gap could just as well be the differencing. :class:`UniformAttnResCross`
removes that ambiguity: it is ``AttnResCross`` with the pseudo-query frozen at
zero, so the softmax is exactly uniform forever. Same sources, same parameter
count, same code path -- the ONLY thing removed is input-dependence. That is
the paper's DenseFormer position, stated properly for our contracts.

The experiment is the caller: this file SUBCLASSES the engine's axis and
INJECTS a registry into ``ModelBuilder``. Nothing in ``evolutionai/`` is
patched, flagged, or made aware that an experiment exists.
"""

from __future__ import annotations

from torch import Tensor

from evolutionai.model.axes.attention.gdn import GDNAttention
from evolutionai.model.axes.attention.kda import KDAAttention
from evolutionai.model.axes.attention.softmax import SoftmaxAttention
from evolutionai.model.axes.cross.attn_res import AttnResCross
from evolutionai.model.axes.cross.multi_skip import MultiSkipCross
from evolutionai.model.axes.cross.none import NoneCross
from evolutionai.model.axes.ffn.swiglu import SwiGLUFFN
from evolutionai.model.axes.norm.pre_rms import PreRMSNorm
from evolutionai.model.axes.position.nope import NoPEPosition
from evolutionai.model.axes.position.rope import RoPEPosition
from evolutionai.model.registry import AxisRegistry

__all__ = ["UniformAttnResCross", "pilot_registry"]


class UniformAttnResCross(AttnResCross):
    """AttnRes with the pseudo-query pinned at zero => permanently uniform.

    Identical sources and parameter count to :class:`AttnResCross`; only the
    input-dependence of the weights is gone. ``query.requires_grad_(False)``
    keeps it at its zero init, so ``logits = 0`` and ``softmax`` is uniform for
    every input. ``key_weight`` becomes inert for the same reason (the keys are
    dotted with a zero query) -- kept so the parameter count matches exactly.
    """

    kuark_kind = "attn_res_uniform"

    def __init__(self, dim: int, *, norm_eps: float = 1e-6) -> None:
        super().__init__(dim, norm_eps=norm_eps)
        self.query.requires_grad_(False)
        self.key_weight.requires_grad_(False)
        self._checked = False

    def forward(self, x: Tensor, prior) -> Tensor:  # noqa: ANN001 - contract
        if not self._checked:
            # Verify the invariant once. Doing it every call costs a GPU sync
            # and would show up as fake overhead in the wall column.
            assert bool((self.query == 0).all()), "uniform control drifted off zero"
            self._checked = True
        return super().forward(x, prior)


def pilot_registry() -> AxisRegistry:
    """Flat registry with every kind this pilot uses, plus the control axis.

    ``ModelBuilder`` calls ``build_position / build_attention / build_ffn /
    build_norm / build_cross`` on whatever registry it is given; a flat
    ``AxisRegistry`` serves all five off one name map, and the kinds used here
    do not collide.
    """
    reg = AxisRegistry()
    reg.register("rope", RoPEPosition)
    reg.register("nope", NoPEPosition)
    reg.register("softmax", SoftmaxAttention)
    reg.register("gdn", GDNAttention)
    reg.register("kda", KDAAttention)
    reg.register("swiglu", SwiGLUFFN)
    reg.register("pre_rms", PreRMSNorm)
    reg.register("none", NoneCross)
    reg.register("multi_skip", MultiSkipCross)
    reg.register("attn_res", AttnResCross)
    reg.register("attn_res_uniform", UniformAttnResCross)
    return reg
