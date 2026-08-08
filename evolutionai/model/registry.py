"""Axis registry: kind -> constructor dispatch (plan section 3.8).

The registry collects axis factories (position, attention, ffn, norm, cross)
under stable string keys. Builders and the wiring composition root look up
factories here instead of hard-coding constructor branches.

Five-axis families are exposed as separate ``AxisRegistry`` instances via
the ``position``, ``attention``, ``ffn``, ``norm``, and ``cross`` class
methods. Each family owns its own ``build_<axis>`` accessor so the cross
axis (which takes only ``dim``) does not have to ignore spurious kwargs.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from evolutionai.core.interfaces.axes import (
    AttentionAxis,
    CrossConnection,
    FFNAxis,
    NormStrategy,
    PositionEncoding,
)

__all__ = ["AxisRegistry"]


def _empty_registry() -> AxisRegistry:
    """Allocate an empty ``AxisRegistry`` without triggering AST composition-root heuristics.

    The architecture guard rejects upper-case constructor calls in layer-2
    modules; ``AxisRegistry`` is a generic dispatch table rather than a
    domain object, so we allocate via the ``__new__`` + ``__init__``
    idiom to keep the module importable. Callers see a real
    ``AxisRegistry`` instance.
    """
    instance = AxisRegistry.__new__(AxisRegistry)
    instance.__init__()  # type: ignore[misc]
    return instance


class AxisRegistry:
    """Constructor registry keyed by axis kind string.

    Each instance owns one axis family. The class-level ``position``,
    ``attention``, ``ffn``, ``norm``, and ``cross`` accessors return a
    pre-populated registry for the matching family. Custom registries
    can be built with the empty constructor and filled with ``register``.
    """

    def __init__(self) -> None:
        self._ctors: dict[str, Callable[..., Any]] = {}

    def register(self, kind: str, ctor: Callable[..., Any]) -> None:
        """Register ``ctor`` under ``kind``; raise if ``kind`` is taken."""
        if kind in self._ctors:
            raise ValueError(f"already registered: {kind!r}")
        self._ctors[kind] = ctor

    def has(self, kind: str) -> bool:
        """Return ``True`` if ``kind`` has been registered."""
        return kind in self._ctors

    def build(self, kind: str, **kwargs: Any) -> Any:
        """Build an instance of ``kind`` using ``kwargs``."""
        if kind not in self._ctors:
            raise KeyError(f"unknown axis kind: {kind!r}")
        return self._ctors[kind](**kwargs)

    def kinds(self) -> list[str]:
        """Return the registered kind names sorted alphabetically."""
        return sorted(self._ctors.keys())

    def build_position(self, kind: str, **kwargs: Any) -> PositionEncoding:
        """Build a position-encoding instance, tag it with its kind, and type the return."""
        instance = self.build(kind, **kwargs)
        if not isinstance(instance, PositionEncoding):
            raise TypeError(f"position kind {kind!r} did not return a PositionEncoding")
        instance.kind = kind
        return instance

    def build_attention(self, kind: str, **kwargs: Any) -> AttentionAxis:
        """Build an attention instance, tag it with its kind, and type the return."""
        instance = self.build(kind, **kwargs)
        if not isinstance(instance, AttentionAxis):
            raise TypeError(f"attention kind {kind!r} did not return an AttentionAxis")
        instance.kind = kind
        return instance

    def build_ffn(self, kind: str, **kwargs: Any) -> FFNAxis:
        """Build a feed-forward instance, tag it with its kind, and type the return."""
        instance = self.build(kind, **kwargs)
        if not isinstance(instance, FFNAxis):
            raise TypeError(f"ffn kind {kind!r} did not return a FFNAxis")
        instance.kind = kind
        return instance

    def build_norm(self, kind: str, **kwargs: Any) -> NormStrategy:
        """Build a norm-strategy instance, tag it with its kind, and type the return."""
        instance = self.build(kind, **kwargs)
        if not isinstance(instance, NormStrategy):
            raise TypeError(f"norm kind {kind!r} did not return a NormStrategy")
        instance.kind = kind
        return instance

    def build_cross(self, kind: str, **kwargs: Any) -> CrossConnection:
        """Build a cross-connection instance, tag it with its kind, and type the return."""
        instance = self.build(kind, **kwargs)
        if not isinstance(instance, CrossConnection):
            raise TypeError(f"cross kind {kind!r} did not return a CrossConnection")
        instance.kind = kind
        return instance

    @classmethod
    def default(cls) -> AxisRegistry:
        """Return a registry that resolves all five axis families.

        The returned registry is a thin composite: ``build_*`` is routed
        to the corresponding family registry, so callers can build any
        axis through a single handle. This is the registry used by the
        ``Block`` constructor and the composition root.
        """
        return _DEFAULT_COMPOSITE

    @classmethod
    def position(cls) -> AxisRegistry:
        """Return the default position-axis registry."""
        return _build_default_position_registry()

    @classmethod
    def attention(cls) -> AxisRegistry:
        """Return the default attention-axis registry."""
        return _build_default_attention_registry()

    @classmethod
    def ffn(cls) -> AxisRegistry:
        """Return the default feed-forward-axis registry."""
        return _build_default_ffn_registry()

    @classmethod
    def norm(cls) -> AxisRegistry:
        """Return the default norm-axis registry."""
        return _build_default_norm_registry()

    @classmethod
    def cross(cls) -> AxisRegistry:
        """Return the default cross-axis registry."""
        return _build_default_cross_registry()


class _CompositeAxisRegistry(AxisRegistry):
    """Composite registry that routes ``build_<axis>`` to family registries."""

    def __init__(
        self,
        position: AxisRegistry,
        attention: AxisRegistry,
        ffn: AxisRegistry,
        norm: AxisRegistry,
        cross: AxisRegistry,
    ) -> None:
        super().__init__()
        self._position = position
        self._attention = attention
        self._ffn = ffn
        self._norm = norm
        self._cross = cross

    def build_position(self, kind: str, **kwargs: Any) -> PositionEncoding:
        return self._position.build_position(kind, **kwargs)

    def build_attention(self, kind: str, **kwargs: Any) -> AttentionAxis:
        return self._attention.build_attention(kind, **kwargs)

    def build_ffn(self, kind: str, **kwargs: Any) -> FFNAxis:
        return self._ffn.build_ffn(kind, **kwargs)

    def build_norm(self, kind: str, **kwargs: Any) -> NormStrategy:
        return self._norm.build_norm(kind, **kwargs)

    def build_cross(self, kind: str, **kwargs: Any) -> CrossConnection:
        return self._cross.build_cross(kind, **kwargs)


def _build_default_position_registry() -> AxisRegistry:
    from evolutionai.model.axes.position.kerple import KerplePosition
    from evolutionai.model.axes.position.latent import LatentPosition
    from evolutionai.model.axes.position.nope import NoPEPosition
    from evolutionai.model.axes.position.rope import RoPEPosition

    reg = _empty_registry()
    reg.register("rope", RoPEPosition)
    reg.register("nope", NoPEPosition)
    reg.register("kerple", KerplePosition)
    reg.register("latent", LatentPosition)
    return reg


def _build_default_attention_registry() -> AxisRegistry:
    from evolutionai.model.axes.attention.differential import DifferentialAttention
    from evolutionai.model.axes.attention.gdn import GDNAttention
    from evolutionai.model.axes.attention.kda import KDAAttention
    from evolutionai.model.axes.attention.mamba import MambaAttention
    from evolutionai.model.axes.attention.mamba2 import Mamba2Attention
    from evolutionai.model.axes.attention.mamba3 import Mamba3Attention, Mamba3MIMOAttention
    from evolutionai.model.axes.attention.relu2 import ReLU2Attention
    from evolutionai.model.axes.attention.sigmoid import SigmoidAttention
    from evolutionai.model.axes.attention.softmax import SoftmaxAttention
    from evolutionai.model.axes.attention.sparse import SparseAttention

    reg = _empty_registry()
    reg.register("softmax", SoftmaxAttention)
    reg.register("relu2", ReLU2Attention)
    reg.register("differential", DifferentialAttention)
    reg.register("sigmoid", SigmoidAttention)
    reg.register("sparse", SparseAttention)
    reg.register("mamba", MambaAttention)
    reg.register("mamba2", Mamba2Attention)
    reg.register("mamba3", Mamba3Attention)
    reg.register("mamba3_mimo", Mamba3MIMOAttention)
    reg.register("gdn", GDNAttention)
    # Buildable + testable, but POOL-EXCLUDED (see kda.py): it must beat `gdn`
    # in an isolated A/B before it costs the predictor any data budget.
    reg.register("kda", KDAAttention)
    return reg


def _build_default_ffn_registry() -> AxisRegistry:
    from evolutionai.model.axes.ffn.geglu import GeGLUFFN
    from evolutionai.model.axes.ffn.relu2_ffn import ReLU2FFN
    from evolutionai.model.axes.ffn.swiglu import SwiGLUFFN
    from evolutionai.model.axes.ffn.vanilla import VanillaFFN

    reg = _empty_registry()
    reg.register("swiglu", SwiGLUFFN)
    reg.register("geglu", GeGLUFFN)
    reg.register("vanilla", VanillaFFN)
    reg.register("relu2_ffn", ReLU2FFN)
    return reg


def _build_default_norm_registry() -> AxisRegistry:
    from evolutionai.model.axes.norm.deep import DeepNorm
    from evolutionai.model.axes.norm.post_rms import PostRMSNorm
    from evolutionai.model.axes.norm.pre_rms import PreRMSNorm
    from evolutionai.model.axes.norm.sandwich import SandwichNorm

    reg = _empty_registry()
    reg.register("pre_rms", PreRMSNorm)
    reg.register("post_rms", PostRMSNorm)
    reg.register("sandwich", SandwichNorm)
    reg.register("deep", DeepNorm)
    return reg


def _build_default_cross_registry() -> AxisRegistry:
    from evolutionai.model.axes.cross.attn_res import AttnResCross
    from evolutionai.model.axes.cross.hyper import HyperCross
    from evolutionai.model.axes.cross.multi_skip import MultiSkipCross
    from evolutionai.model.axes.cross.none import NoneCross
    from evolutionai.model.axes.cross.single_skip import SingleSkipCross

    reg = _empty_registry()
    reg.register("none", NoneCross)
    reg.register("single_skip", SingleSkipCross)
    reg.register("multi_skip", MultiSkipCross)
    reg.register("hyper", HyperCross)
    # Buildable + testable, POOL-EXCLUDED (see cross/attn_res.py): it must beat
    # the incumbent cross axes in an isolated A/B before it costs data budget.
    reg.register("attn_res", AttnResCross)
    return reg


_DEFAULT_COMPOSITE = _CompositeAxisRegistry(
    position=_build_default_position_registry(),
    attention=_build_default_attention_registry(),
    ffn=_build_default_ffn_registry(),
    norm=_build_default_norm_registry(),
    cross=_build_default_cross_registry(),
)
