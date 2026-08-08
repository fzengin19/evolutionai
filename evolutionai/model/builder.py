"""ModelBuilder: assembles a network from a hybrid axis spec (plan section 3.2).

Builders consume a ``KuarkConfig`` (abstract axis categories + dims) plus
an optional per-block ``block_specs`` override and produce an instance
of the mutable network. The concrete ``MindNetwork`` is built here, with
axes resolved through the (injected or default) ``AxisRegistry``.

The default cold block_specs maps the abstract ``AxisKind`` categories on
``KuarkConfig`` to concrete eager kinds: rope + softmax + swiglu +
pre_rms + none. Callers that want mixed kinds per block supply an
explicit ``block_specs`` tuple whose length determines ``n_layers``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from evolutionai.core.types.kuark import KuarkConfig
from evolutionai.model.network import MindNetwork
from evolutionai.model.registry import AxisRegistry

__all__ = ["ModelBuilder"]


_DEFAULT_COLD_KINDS: dict[str, str] = {
    "position": "rope",
    "attention": "softmax",
    "ffn": "swiglu",
    "norm": "pre_rms",
    "cross": "none",
}


def _resolve_cold_block_specs(config: KuarkConfig) -> tuple[dict[str, str], ...]:
    """Return ``n_layers`` copies of the default cold axis kinds."""
    return (dict(_DEFAULT_COLD_KINDS),) * int(config.n_layers)


class ModelBuilder:
    """Builds the concrete mutable network from a KuarkConfig + block_specs.

    The registry is injected; the composition root passes the default
    registry while tests can pass a slim custom registry. Concrete
    instantiation of axes lives here per plan section 3.8.
    """

    def __init__(self, registry: AxisRegistry | None = None) -> None:
        self._registry = registry if registry is not None else AxisRegistry.default()
        self._default_registry = AxisRegistry.default()

    def _effective_registry(self, kinds: dict[str, str]) -> AxisRegistry:
        """Return the injected registry if it has every needed kind, else default.

        The injected registry is consulted first; if it is missing any
        kind referenced by ``kinds``, the default registry is used so the
        build path is robust against slim custom registries (the common
        case in tests that inject a single axis family).
        """
        for kind in kinds.values():
            if not self._registry.has(kind):
                return self._default_registry
        return self._registry

    def build(
        self,
        config: KuarkConfig,
        block_specs: Sequence[dict[str, Any]] | None = None,
        lego_specs: Sequence[dict[str, Any] | None] | None = None,
    ) -> MindNetwork:
        """Construct a ``MindNetwork`` from ``config`` and optional ``block_specs``.

        When ``block_specs`` is ``None``, ``config.n_layers`` copies of
        the cold default axis kinds are used. When supplied, its length
        overrides ``n_layers`` and the first entry's kinds are applied
        to every block (per-block heterogeneity is reserved for the
        Phase-4 mutation pipeline).

        ``lego_specs`` (2026-08-03) forwards ``MindNetwork``'s existing
        per-block Lego override to the sanctioned construction path. It
        is one entry per block: ``None`` keeps the plain ``MaskedBlock``,
        a dict whose ``spec`` sub-key carries ``LegoSpec`` fields builds
        a ``LegoBlockImpl`` in that position. ``None`` for the whole
        sequence (the default) is the pre-existing all-plain behaviour,
        byte-for-byte.

        Why this exists: ``MindNetwork.__init__`` has accepted
        ``lego_specs`` since Phase 9a, but no production path forwarded
        it, so a base COMPOSED OF Legos could only be built by
        hand-constructing ``MindNetwork`` -- which bypasses the fresh-build
        init policy the composition root applies and lets an experiment's
        architecture drift from production. Forwarding it here keeps ONE
        construction site. (This builder still does NOT apply that policy;
        it stays in the composition root so rebuild paths never re-init
        trained tensors.)

        The injected registry is preferred; the default registry is used
        only when the injected registry does not declare a referenced
        kind.
        """
        # Config-driven capabilities forwarded to every build path. Both
        # default to the archive-compatible OFF/tied values; the composition
        # root opts in for the production base.
        qk_norm = bool(getattr(config, "qk_norm", False))
        factorized_emb_rank = int(getattr(config, "factorized_emb_rank", 0))
        ffn_mult = int(getattr(config, "ffn_mult", 4))

        if block_specs is None:
            resolved_specs: tuple[dict[str, Any], ...] = _resolve_cold_block_specs(config)
            n_layers = int(config.n_layers)
            kinds = resolved_specs[0] if resolved_specs else _DEFAULT_COLD_KINDS
            effective_registry = self._effective_registry(kinds)
            # Homogeneous cold path: scalar kinds replicate to every block
            # (byte-identical to the pre-qk_norm default; guarded by the
            # builder default==cold test).
            return MindNetwork(
                dim=int(config.dim),
                vocab_size=int(config.vocab_size),
                max_seq_len=int(config.max_seq_len),
                n_heads=int(config.n_heads),
                head_dim=int(config.head_dim),
                n_layers=n_layers,
                position_kind=str(kinds["position"]),
                attention_kind=str(kinds["attention"]),
                ffn_kind=str(kinds["ffn"]),
                norm_kind=str(kinds["norm"]),
                cross_kind=str(kinds["cross"]),
                registry=effective_registry,
                qk_norm=qk_norm,
                factorized_emb_rank=factorized_emb_rank,
                ffn_mult=ffn_mult,
                lego_specs=lego_specs,
            )

        # Heterogeneous path: forward the full per-block spec tuple so a
        # memory-hierarchy base (softmax / mamba2 / sparse cycling, NoPE on
        # mamba2, hyper on the deep tail) round-trips per-block instead of
        # collapsing to the first entry's kinds.
        resolved_specs = tuple(dict(spec) for spec in block_specs)
        # Check EVERY spec's kinds (not just the first) so a slim injected
        # registry that is missing any kind used deeper in the stack falls
        # back to the default composite instead of KeyError-ing mid-build.
        all_kinds: dict[str, str] = {
            f"{i}:{axis}": str(kind)
            for i, spec in enumerate(resolved_specs)
            for axis, kind in spec.items()
        }
        effective_registry = self._effective_registry(all_kinds or _DEFAULT_COLD_KINDS)
        return MindNetwork(
            dim=int(config.dim),
            vocab_size=int(config.vocab_size),
            max_seq_len=int(config.max_seq_len),
            n_heads=int(config.n_heads),
            head_dim=int(config.head_dim),
            block_specs=resolved_specs,
            registry=effective_registry,
            qk_norm=qk_norm,
            factorized_emb_rank=factorized_emb_rank,
            ffn_mult=ffn_mult,
            lego_specs=lego_specs,
        )
