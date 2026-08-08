"""MaskedCross: MSG wrapper around a cross-block connection.

Plan §3.4 — eski `_archive/mind/model/masked_cross.py` kanitlanmis form.
``base`` + ``new`` iki ``CrossConnection`` modulunu birlikte tutar ve
``(1-mask)*base(x, prior) + mask*new(x, prior)`` harmani uygular.
"""

from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor

from evolutionai.core.interfaces.axes import CrossConnection
from evolutionai.model.wrappers.base import MaskWrapper

__all__ = ["MaskedCross"]


class MaskedCross(MaskWrapper):
    """MSG wrapper: holds ``base`` + ``new`` CrossConnections and blends by mask.

    Function-preserving contract (plan §5.0 #2): ``mask=0`` ⇒ output
    byte-exact ``base(x, prior)``. ``mask=1`` ⇒ output = ``new(x, prior)``.
    """

    def __init__(self, base: CrossConnection, new: CrossConnection) -> None:
        super().__init__(base, new)

    def forward(self, x: Tensor, prior: Sequence[Tensor]) -> Tensor:
        # Gate the CALLS, not just the output: at a committed mask only the live
        # branch is run (mask==0 -> base, mask==1 -> new), so the dormant branch's
        # full forward is skipped -- the compute saving on a committed stack (the
        # 6 HyperCross layers no longer pay a wasted base forward at mask==1).
        # Only the docking ramp (0<mask<1) needs both for the blend. This is
        # byte-identical to ``blend``'s committed fast-paths (base.py: mask==0 ->
        # base_out, mask==1 -> new_out) while the axes are deterministic (no
        # dropout / stateful axis advancing RNG in the skipped branch). A
        # learnable-gate dock (if ever constructed) ALWAYS runs both branches so
        # gradient can reach the gate Parameter, hence the guard.
        if not self._learnable_gate:
            if self._mask_val == 0.0:
                return self.base(x, prior)
            if self._mask_val == 1.0:
                return self.new(x, prior)
        base_out = self.base(x, prior)
        new_out = self.new(x, prior)
        return self.blend(base_out, new_out)