"""DIALS-style dynamic layer-skip router -- deferred to Phase 13 (plan section 4)."""

from __future__ import annotations

from evolutionai.model.axes.cross.base import CrossAxis


class RouterCross(CrossAxis):
    """DIALS dynamic layer-skip router. Deferred to Phase 13 per plan section 4."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise NotImplementedError("RouterCross is deferred to Phase 13")
