"""No cross-block connection -- the default cross kind.

``NoneCross`` is the identity: it forwards ``x`` unchanged regardless of
the prior layers. It is the safe default used when no cross-layer
information should flow, and it trivially satisfies the identity
contract defined in plan section 3.1.
"""

from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor

from evolutionai.model.axes.cross.base import CrossAxis


class NoneCross(CrossAxis):
    """No cross-block connections -- the default cross kind.

    ``forward`` returns ``x`` unchanged, so the identity contract holds
    trivially for any (possibly empty) prior list.
    """

    kuark_kind = "none"

    def __init__(self, dim: int) -> None:
        del dim
        super().__init__()

    def forward(self, x: Tensor, prior: Sequence[Tensor]) -> Tensor:
        del prior
        return x
