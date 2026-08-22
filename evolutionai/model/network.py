"""MindNetwork concrete implementation of the ``Network`` ABC (plan section 3.2).

The network composes ``n_layers`` ``MaskedBlock`` modules, each wrapping a
five-axis ``Block``. The blocks share a single axis kind triplet (position,
attention, ffn, norm, cross) resolved through the supplied ``AxisRegistry``.

Component layout::

    tokens -> embed -> blocks[0] -> cross[0] -> blocks[1] -> ... -> blocks[-1]
           -> final_transition -> final_norm -> lm_head -> logits

For Phase 3 the transitions list is empty and ``final_transition`` is a
parameterless identity. Phase 4+ will introduce depth_add transitions and
dim-mismatched rewiring; the slots are reserved as ``nn.ModuleList`` /
``nn.Module`` here so the structural API is stable.

Phase 9a delta: an optional ``lego_specs`` parameter (``Sequence[dict | None]``
with length matching ``n_layers``) lets a block at index ``i`` be a
``MaskedBlock(IdentityBlock(dim), LegoBlockImpl(spec))`` instead of the
legacy plain ``MaskedBlock(Block, Block)``. ``None`` means plain;
a dict means Lego. The base is ALWAYS ``IdentityBlock`` so
``mask=0`` is byte-exact passthrough (the function-preserving insertion
contract proven at evolutionai/mutation/operators/depth_add.py:79-81).

Phase 9b delta: the per-block ``forward`` is now
``blk(x, base_taps)`` where ``base_taps`` is the slice of the prior
tuple at ``hyper_ports``. The boundary check ``port < dock_idx`` and
the per-tap trailing-dim check live in ``MindNetwork.forward``; the
slice + ``IndexError`` / ``ValueError`` raises make a misconfigured
hyper-coupled Lego fail fast rather than silently reading a future
position or a wrong-dim tap.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Callable

import torch
import torch.nn as nn
from torch import Tensor

from evolutionai.core.interfaces.lego import LegoBlock
from evolutionai.core.interfaces.model import Network
from evolutionai.core.types.records import ArchitectureRecord
from evolutionai.model.block import Block
from evolutionai.model.lego.block import LegoBlockImpl
from evolutionai.model.primitives import FactorizedEmbedding, RMSNorm
from evolutionai.model.registry import AxisRegistry
from evolutionai.model.wrappers.identity_block import IdentityBlock
from evolutionai.model.wrappers.masked_block import MaskedBlock
from evolutionai.model.wrappers.masked_cross import MaskedCross

__all__ = ["MindNetwork"]


def _synthesise_lego_dict_from_block(new_block: "LegoBlock") -> dict:
    """Build the ``lego_specs[i]`` payload from a live ``LegoBlock``.

    Used by ``MindNetwork._resync_cached_topology`` when an inserted
    block is a Lego but the cached ``_per_block_lego_specs`` has
    no entry for it (the inserter did not pre-populate the cache).
    The synthesised dict matches the canonical ``{"spec": {...}}``
    shape consumed by ``_build_block`` so a rebuild re-creates the
    Lego block identically.

    NOTE: this synthesises a MINIMAL payload (just the block's
    own ``spec.name`` / ``layers`` / ``hyper_ports`` / ``gate_type``
    / ``exit_gate`` / ``exit_gate_max_iters`` / ``extras``).
    State-dict strict-load still works because the rebuild
    instantiates a fresh LegoBlockImpl with random init then the
    ``load_state_dict`` copies the captured weights into it.
    """
    spec = new_block.spec
    return {
        "spec": {
            "name": str(spec.name),
            "layers": [dict(layer) for layer in spec.layers],
            "hyper_ports": list(spec.hyper_ports),
            "gate_type": str(spec.gate_type),
            "exit_gate": bool(spec.exit_gate),
            "exit_gate_max_iters": int(spec.exit_gate_max_iters),
            "extras": dict(spec.extras),
        }
    }


def _compute_base_taps(
    blk: MaskedBlock,
    prior: tuple[Tensor, ...],
    dock_idx: int,
) -> tuple[Tensor, ...]:
    """Slice the per-block ``base_taps`` from the running prior tuple.

    Phase 9b hyper-coupling: a Lego-docked block reads from
    ``prior[port]`` for each ``port`` in ``spec.hyper_ports``. The
    boundary rule is ``port < dock_idx`` (a future port cannot be
    read before it is computed); the dim rule is
    ``tap.shape[-1] == blk.dim``.

    Returns ``()`` for plain blocks (no ``LegoSpec`` available) and
    for Legos with ``hyper_ports == ()``. Raises ``IndexError`` for
    a port-bounds violation and ``ValueError`` for a dim mismatch.
    Silent clamping is FORBIDDEN — a wrong dock would either
    silently leak information or raise later in a confusing place,
    and the Phase 9b acceptance criterion is "fail fast on misuse".
    """
    new = blk.new if isinstance(blk, MaskedBlock) else blk
    spec = getattr(new, "spec", None)
    if spec is None or not spec.hyper_ports:
        return ()
    if not isinstance(new, LegoBlock):
        return ()
    for port in spec.hyper_ports:
        if port >= dock_idx:
            raise IndexError(
                f"Lego {spec.name!r} at dock_idx={dock_idx} requests "
                f"hyper_port {port} which is >= dock_idx (a future "
                f"position cannot be read before it is computed)"
            )
        # Resolve ``dim`` from the Lego's own attribute (Lego blocks
        # expose ``self.dim``; plain Block has none). The MaskedBlock
        # wrapper itself has no ``dim`` attribute — the per-axis proxy
        # in Phase 9a covers axis attributes only.
        lego_dim = getattr(new, "dim", None)
        if lego_dim is None or prior[port].shape[-1] != lego_dim:
            raise ValueError(
                f"Lego {spec.name!r} at dock_idx={dock_idx} reads "
                f"prior[{port}] with trailing dim {prior[port].shape[-1]} "
                f"which does not match Lego dim {lego_dim}"
            )
    return tuple(prior[p] for p in spec.hyper_ports)


class _IdentityModule(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return x


class _FactorizedTiedHead(nn.Module):
    """Output head whose weight is DERIVED from a factorized embedding.

    Holds no parameters of its own: ``weight`` is a live view of
    ``embed.output_weight`` (``factor @ proj.weight.t()``), so the network
    stores only the low-rank factorisation yet still exposes a full
    ``(vocab, dim)`` matrix for the fused linear cross-entropy
    (``training.loop`` reads ``net.lm_head.weight``) and for the plain
    ``lm_head(x)`` logits path. Autograd flows through the product back
    into the embedding's ``factor`` / ``proj``. This is what makes a
    factorized base actually SMALLER than a tied one (no separate
    full-size output head).
    """

    def __init__(self, embed: nn.Module) -> None:
        super().__init__()
        # Store the embed reference WITHOUT registering it as a submodule
        # (bypass nn.Module.__setattr__). Registering it would duplicate the
        # embedding's params under ``lm_head._embed.*`` in state_dict -- a
        # second CPU clone on every growth snapshot -- and the head owns no
        # params of its own. ``embed`` is a MindNetwork top-level child that
        # ``StateStoreImpl.restore`` never swaps (only blocks/cross), so this
        # plain reference stays valid across snapshot / rollback / resume.
        object.__setattr__(self, "_embed", embed)

    @property
    def weight(self) -> Tensor:
        return self._embed.output_weight

    def forward(self, x: Tensor) -> Tensor:
        return x @ self.weight.t()


class MindNetwork(Network):
    """Concrete mutable transformer network used in EvolutionAI.

    The network owns a sequence of ``MaskedBlock`` modules (one per layer),
    a parallel sequence of ``MaskedCross`` connections, an empty transitions
    list (reserved for Phase 4 depth_add), and a parameterless
    ``final_transition`` identity. Embedding is a plain ``nn.Embedding``
    when ``factorized_emb_rank == 0`` and a ``FactorizedEmbedding``
    otherwise; ``lm_head`` is always a separate ``nn.Linear`` so
    ``init_embedding`` can resize the output vocabulary independently.
    """

    def __init__(
        self,
        dim: int,
        vocab_size: int,
        max_seq_len: int,
        n_heads: int | None = None,
        head_dim: int | None = None,
        n_layers: int | None = None,
        position_kind: str | None = None,
        attention_kind: str | None = None,
        ffn_kind: str | None = None,
        norm_kind: str | None = None,
        cross_kind: str | None = None,
        registry: AxisRegistry | None = None,
        *,
        factorized_emb_rank: int = 0,
        qk_norm: bool = False,
        ffn_mult: int = 4,
        n_blocks: int | None = None,
        block_specs: Sequence[dict] | None = None,
        cross_specs: Sequence[dict] | None = None,
        lego_specs: Sequence[dict | None] | None = None,
        masked_block_factory: Callable[..., MaskedBlock] | None = None,
        per_block_custom_wrapper: Sequence[bool] | None = None,
    ) -> None:
        super().__init__()
        # DI seam for the docked block's wrapper class (same shape as
        # ``GrowthControllerImpl``'s ``masked_block_factory`` -- see
        # ``growth_controller.py:_append_lego``). ``None`` (the default)
        # resolves to the real ``MaskedBlock``, byte-identical to the
        # pre-seam behaviour. This lets a rebuild-from-``ArchitectureRecord``
        # (``StateStoreImpl.restore`` Path B / ``model/record.py:rebuild``)
        # reconstruct a dock with a CUSTOM wrapper (e.g. a campaign's
        # ``GatelessResidualMaskedBlock``) instead of always falling back
        # to plain ``MaskedBlock`` -- the pre-fix gap that made a rebuilt
        # shell's state_dict keys disagree with the captured snapshot's
        # (missing ``residual_proj.weight``, wrong ``mask`` shape) the
        # first time an architecture-changed rollback/probe-restore hit a
        # net grown with a non-default block factory.
        self._masked_block_factory: Callable[..., MaskedBlock] = (
            masked_block_factory or MaskedBlock
        )
        if n_blocks is not None:
            if n_layers is not None and int(n_layers) != int(n_blocks):
                raise ValueError(f"n_blocks={n_blocks} conflicts with n_layers={n_layers}")
            n_layers = int(n_blocks)
        if block_specs is not None:
            block_specs = tuple(block_specs)
            n_layers = len(block_specs)
            first = block_specs[0]
            if position_kind is None:
                position_kind = first["position"]
            if attention_kind is None:
                attention_kind = first["attention"]
            if ffn_kind is None:
                ffn_kind = first["ffn"]
            if norm_kind is None:
                norm_kind = first["norm"]
            if cross_kind is None:
                cross_kind = first["cross"]
        if n_layers is None:
            raise TypeError("MindNetwork requires n_layers or n_blocks")
        if position_kind is None or attention_kind is None or ffn_kind is None:
            raise TypeError(
                "MindNetwork requires position_kind/attention_kind/ffn_kind (or block_specs)"
            )
        if norm_kind is None:
            norm_kind = "pre_rms"
        if cross_kind is None:
            cross_kind = "none"
        if n_heads is None:
            raise TypeError("MindNetwork requires n_heads")
        if head_dim is None:
            head_dim = max(dim // max(n_heads, 1), 1)

        self.dim = int(dim)
        self.vocab_size = int(vocab_size)
        self.max_seq_len = int(max_seq_len)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.n_layers = int(n_layers)
        self.n_blocks = int(n_layers)
        self.position_kind = str(position_kind)
        self.attention_kind = str(attention_kind)
        self.ffn_kind = str(ffn_kind)
        self.norm_kind = str(norm_kind)
        self.cross_kind = str(cross_kind)
        self.factorized_emb_rank = int(factorized_emb_rank)
        # Per-head Q/K RMSNorm applied uniformly to every block's attention
        # axis. Network-level (not per-block) because the base is homogeneous
        # in this flag; captured in the ArchitectureRecord so snapshot /
        # rollback / resume rebuild the ``q_norm`` / ``k_norm`` params.
        self.qk_norm = bool(qk_norm)
        # FFN width multiplier (hidden_dim = ffn_mult * dim). Applied to
        # every plain Block; captured in the ArchitectureRecord so the
        # rebuild reproduces the FFN weight shapes (a mismatch here breaks
        # state-dict strict-load on rollback / resume).
        self.ffn_mult = int(ffn_mult)
        self._registry = registry if registry is not None else AxisRegistry.default()

        if cross_specs is None:
            cross_specs = tuple(
                {"cross": spec.get("cross", cross_kind)} for spec in (block_specs or ())
            )
            if not cross_specs:
                cross_specs = tuple({"cross": cross_kind} for _ in range(self.n_layers))
        raw_cross_specs = tuple(cross_specs)
        cross_specs = tuple(
            {
                "cross": str(spec.get("cross", spec.get("new_cross", cross_kind))),
                # FULL-ACTIVE base: the base cross defaults to the no-op
                # "none" (parameterless), NOT the new-cross kind -- otherwise
                # every hyper layer carried a dead MaskedCross(hyper, hyper)
                # twin (~2.82M). An explicit base_cross still overrides.
                "base_cross": str(spec.get("base_cross", "none")),
                "new_cross": str(spec.get("new_cross", spec.get("cross", cross_kind))),
                "mask": float(spec.get("mask", 1.0)),
            }
            for spec in raw_cross_specs
        )
        if len(cross_specs) != self.n_layers:
            raise ValueError(
                f"cross_specs length {len(cross_specs)} does not match n_layers {self.n_layers}"
            )

        # Normalize lego_specs. ``None`` (default) means all-plain. A
        # sequence whose length matches ``n_layers`` means per-block
        # override: each element is either ``None`` (plain
        # ``MaskedBlock``) or a dict whose ``spec`` sub-key carries
        # ``LegoSpec`` fields (``name`` / ``layers`` / ``hyper_ports`` /
        # ``exit_gate`` / ``extras``).
        if lego_specs is None:
            resolved_lego_specs: tuple[dict | None, ...] = tuple(
                None for _ in range(self.n_layers)
            )
        else:
            resolved_lego_specs = tuple(lego_specs)
            if len(resolved_lego_specs) != self.n_layers:
                raise ValueError(
                    f"lego_specs length {len(resolved_lego_specs)} does not "
                    f"match n_layers {self.n_layers}"
                )

        if self.factorized_emb_rank > 0:
            self.embed: nn.Module = FactorizedEmbedding(
                vocab_size=self.vocab_size,
                dim=self.dim,
                rank=self.factorized_emb_rank,
                tie_output=True,
            )
            # The head is DERIVED from the factorisation (no separate
            # full-size head), so a factorized base stores only
            # ``vocab*rank + rank*dim`` on the vocab side -- genuinely
            # smaller than a tied ``vocab*dim`` table. The head still
            # exposes a full ``(vocab, dim)`` ``.weight`` for the fused CE.
            self.lm_head: nn.Module = _FactorizedTiedHead(self.embed)
        else:
            self.embed = nn.Embedding(self.vocab_size, self.dim)
            nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
            # Weight tying (Press & Wolf 2017): the output projection
            # shares its parameter tensor with the input embedding so
            # the network carries ONE vocab x dim table instead of
            # two. ``lm_head.weight`` is reassigned to ``embed.weight``
            # (same ``nn.Parameter`` instance, same ``data_ptr()``)
            # AFTER the Linear's own init, so the shared tensor keeps
            # the embedding's init distribution. The output of
            # ``lm_head(x) == x @ embed.weight.t()`` is therefore
            # numerically equivalent to a tied projection.
            self.lm_head = nn.Linear(self.dim, self.vocab_size, bias=False)
            self.lm_head.weight = self.embed.weight

        per_block_kinds: list[tuple[str, str, str, str, str]] = []
        if block_specs is not None:
            for spec in block_specs:
                per_block_kinds.append(
                    (
                        str(spec["position"]),
                        str(spec["attention"]),
                        str(spec["ffn"]),
                        str(spec["norm"]),
                        str(spec["cross"]),
                    )
                )
        else:
            for _ in range(self.n_layers):
                per_block_kinds.append(
                    (
                        self.position_kind,
                        self.attention_kind,
                        self.ffn_kind,
                        self.norm_kind,
                        self.cross_kind,
                    )
                )

        # `[2026-08-22]` Per-block wrapper fidelity for rebuilds. When
        # the record carries ``custom_wrapper_flags``, EXACTLY those
        # blocks are routed through the injected factory -- a base's
        # embedded Legos stay plain even though they carry Lego specs
        # (uniformly wrapping them adds phantom submodules such as
        # ``residual_proj.weight`` and strict-load fails with missing
        # keys; the real v9 campaign crash). ``None`` = legacy snapshot
        # without the field: keep the post-93d28be uniform behaviour
        # (every Lego-form block through the injected factory).
        if per_block_custom_wrapper is not None:
            wrapper_flags: tuple[bool, ...] = tuple(
                bool(flag) for flag in per_block_custom_wrapper
            )
            if len(wrapper_flags) != len(resolved_lego_specs):
                raise ValueError(
                    f"per_block_custom_wrapper length {len(wrapper_flags)} "
                    f"does not match n_blocks {len(resolved_lego_specs)}"
                )
        else:
            custom_available = self._masked_block_factory is not MaskedBlock
            wrapper_flags = tuple(
                (lego_spec is not None) and custom_available
                for lego_spec in resolved_lego_specs
            )

        self.blocks = nn.ModuleList(
            [
                self._build_block(
                    kinds, lego_spec, index=index, wrapper_used=flag
                )
                for index, (kinds, lego_spec, flag) in enumerate(
                    zip(
                        per_block_kinds,
                        resolved_lego_specs,
                        wrapper_flags,
                        strict=True,
                    )
                )
            ]
        )

        self.cross_connections = nn.ModuleList(
            [
                MaskedCross(
                    base=self._registry.build_cross(
                        spec["base_cross"], dim=self.dim
                    ),
                    new=self._registry.build_cross(
                        spec["new_cross"], dim=self.dim
                    ),
                )
                for spec in cross_specs
            ]
        )

        for blk in self.blocks:
            if isinstance(blk, MaskedBlock):
                blk.set_mask(1.0)
        for cross, spec in zip(self.cross_connections, cross_specs, strict=True):
            if isinstance(cross, MaskedCross):
                cross.set_mask(float(spec["mask"]))

        self.transitions: nn.ModuleList = nn.ModuleList()
        self.final_transition: nn.Module = _IdentityModule()
        self.final_norm = RMSNorm(self.dim)

        self._per_block_kinds: tuple[tuple[str, str, str, str, str], ...] = tuple(per_block_kinds)
        self._per_cross_kinds: tuple[str, ...] = tuple(spec["cross"] for spec in cross_specs)
        self._per_cross_base_kinds: tuple[str, ...] = tuple(
            spec["base_cross"] for spec in cross_specs
        )
        self._per_cross_new_kinds: tuple[str, ...] = tuple(
            spec["new_cross"] for spec in cross_specs
        )
        self._per_block_lego_specs: tuple[dict | None, ...] = resolved_lego_specs
        self._tag_axis_kinds()

    def _build_block(
        self,
        kinds: tuple[str, str, str, str, str],
        lego_spec: dict | None,
        *,
        index: int,
        wrapper_used: bool,
    ) -> MaskedBlock:
        """Build a single ``MaskedBlock`` for one layer.

        When ``lego_spec`` is ``None``, the legacy plain form is used:
        ``MaskedBlock(Block, Block)``. When a dict is supplied, the
        Lego form is used: ``MaskedBlock(IdentityBlock(dim),
        LegoBlockImpl(spec))``. The ``IdentityBlock`` base guarantees
        ``mask=0`` produces ``base(x) = x`` byte-exact (plan
        invariant #2; depth_add insertion machine at
        evolutionai/mutation/operators/depth_add.py:79-81).

        ``wrapper_used`` (2026-08-22): whether THIS block must be built
        through the injected ``masked_block_factory``. For rebuilds the
        value comes from the record's ``custom_wrapper_flags``; for
        legacy flag-less records the caller derives it uniformly from
        ``lego_spec is not None`` (post-93d28be behaviour). A plain
        block flagged as custom is a corrupt record; a custom-flagged
        Lego WITHOUT an injected factory is the exact pre-93d28be
        silent-corruption shape -- both refuse loudly.
        """
        if lego_spec is None:
            if wrapper_used:
                raise ValueError(
                    "architecture record marks block "
                    f"{index} as built through a custom masked-block "
                    "factory, but the block carries NO Lego spec (plain "
                    "blocks are never factory-built) -- corrupt record, "
                    "refusing"
                )
            hidden_dim = self.ffn_mult * self.dim
            # FULL-ACTIVE base (2026-07-05 redesign): the base branch is a
            # parameterless IdentityBlock, NOT a duplicate Block. At mask=1
            # the forward runs ONLY ``new`` (fast path), so this is byte-exact
            # to the old MaskedBlock(Block, Block) form while dropping the
            # dead ~46M base twin. The uniform MaskedBlock type is preserved
            # for growth; no operator ever uses a base block's base branch.
            new_block = Block(
                dim=self.dim,
                n_heads=self.n_heads,
                head_dim=self.head_dim,
                position=kinds[0],
                attention=kinds[1],
                ffn=kinds[2],
                norm=kinds[3],
                cross=kinds[4],
                registry=self._registry,
                qk_norm=self.qk_norm,
                hidden_dim=hidden_dim,
            )
            return MaskedBlock(base=IdentityBlock(dim=self.dim), new=new_block)
        spec_payload = lego_spec.get("spec")
        if not isinstance(spec_payload, dict):
            raise TypeError(
                "lego_specs[i] dict must contain a 'spec' sub-dict with "
                "LegoSpec fields (name, layers, hyper_ports)"
            )
        layers = spec_payload.get("layers", ())
        hyper_ports = spec_payload.get("hyper_ports", ())
        gate_type = spec_payload.get("gate_type", "plastic")
        from evolutionai.core.interfaces.lego import LegoSpec

        lego = LegoSpec(
            name=str(spec_payload.get("name", "Lego")),
            layers=tuple(dict(layer) for layer in layers),
            gate_type=str(gate_type),
            hyper_ports=tuple(int(p) for p in hyper_ports),
            exit_gate=bool(spec_payload.get("exit_gate", False)),
            exit_gate_max_iters=int(spec_payload.get("exit_gate_max_iters", 2)),
            extras=dict(spec_payload.get("extras", {})),
        )
        new_block = LegoBlockImpl(
            lego,
            dim=self.dim,
            n_heads=self.n_heads,
            head_dim=self.head_dim,
            registry=self._registry,
        )
        identity_base = IdentityBlock(dim=self.dim)
        # A Lego-form (dict-spec) block IS a dock: base blocks are always
        # the plain ``MaskedBlock(Block, Block)`` form (``lego_spec=None``),
        # so the only way to reach here is rebuilding a docked block from
        # its architecture record. Docks carry the learnable LayerScale
        # gate (§C.2), so the rebuild MUST reconstruct it -- otherwise the
        # resumed net's ``mask`` is a plain buffer while the live-grown
        # net's is a Parameter, and the byte-exact resume contract breaks.
        # ``self._masked_block_factory`` (default ``MaskedBlock``) mirrors
        # whatever wrapper class actually built the live dock -- a
        # rebuild-from-record for a net grown with an injected wrapper
        # (e.g. ``GatelessResidualMaskedBlock``) MUST use that same
        # factory or the rebuilt shell's state_dict keys disagree with
        # the captured snapshot's (see class-level DI-seam note above).
        #
        # `[2026-08-22]`` The wrapper decision is PER BLOCK now: a base's
        # embedded Legos carry specs too but were built plain, so only
        # ``wrapper_used=True`` blocks go through the factory. A custom
        # flag without an injected factory refuses loudly instead of
        # silently producing an un-loadable shell.
        if wrapper_used and self._masked_block_factory is MaskedBlock:
            raise RuntimeError(
                "architecture record marks block "
                f"{index} as built through a CUSTOM masked-block wrapper "
                "(its captured state_dict carries extra entries such as "
                f"'blocks.{index}.residual_proj.weight'), but no "
                "masked_block_factory was provided to the rebuild -- "
                "refusing to silently produce a wrong-shaped model"
            )
        if not wrapper_used:
            return MaskedBlock(base=identity_base, new=new_block, learnable_gate=True)
        return self._masked_block_factory(
            base=identity_base, new=new_block, learnable_gate=True
        )

    def forward(
        self,
        tokens: Tensor,
        targets: Tensor | None = None,
        return_hidden: bool = False,
        checkpoint_blocks: bool = False,
    ) -> Tensor:
        """Run embed -> blocks -> final_norm -> lm_head and return logits.

        ``targets`` is accepted for Phase-4 compatibility (loss is computed
        outside the network in Phase 4+). With ``return_hidden=True`` the
        hidden state after ``final_norm`` is returned instead of logits.

        ``checkpoint_blocks=True`` wraps every block's forward under
        ``torch.utils.checkpoint.checkpoint(..., use_reentrant=False)``
        so that only one block's activations are kept live between
        forward and backward. The trade-off is a recompute cost during
        backward; flag is opt-in via ``TrainConfig.perf_fast``.

        Phase 9b: each block is called as ``blk(x, base_taps)`` where
        ``base_taps`` is the slice of the running prior tuple at
        ``spec.hyper_ports``. Plain blocks receive ``base_taps=()``
        (their ``forward(x)`` signature ignores the extra kwarg via
        ``MaskedBlock``'s ``LegoBlock`` isinstance dispatch).
        """
        del targets
        x = self.embed(tokens)
        prior: tuple[Tensor, ...] = ()
        for dock_idx, (blk, cross) in enumerate(
            zip(self.blocks, self.cross_connections)
        ):
            x_in = x
            x = cross(x, prior)
            base_taps = _compute_base_taps(blk, prior, dock_idx)
            if checkpoint_blocks:
                from torch.utils.checkpoint import checkpoint as _ckpt

                x = _ckpt(blk, x, base_taps, use_reentrant=False)
            else:
                x = blk(x, base_taps)
            prior = prior + (x_in,)
        x = self.final_transition(x)
        x = self.final_norm(x)
        if return_hidden:
            return x
        return self.lm_head(x)

    def forward_up_to_layer(self, tokens: Tensor, up_to_idx: int) -> Tensor:
        """Run embed + the first ``up_to_idx + 1`` blocks.

        ``up_to_idx == -1`` runs the full network through ``lm_head`` and
        returns logits; a non-negative ``up_to_idx`` returns the hidden
        state after the matching block (before ``final_transition`` /
        ``final_norm`` / ``lm_head``).

        Phase 9b: same ``base_taps`` slicing contract as ``forward``
        (see ``_compute_base_taps``).
        """
        if up_to_idx == -1:
            return self.forward(tokens)
        if up_to_idx < -1 or up_to_idx >= self.n_layers:
            raise IndexError(f"up_to_idx {up_to_idx} out of range for n_layers={self.n_layers}")
        x = self.embed(tokens)
        prior: tuple[Tensor, ...] = ()
        for idx, (blk, cross) in enumerate(zip(self.blocks, self.cross_connections)):
            x_in = x
            x = cross(x, prior)
            base_taps = _compute_base_taps(blk, prior, idx)
            x = blk(x, base_taps)
            prior = prior + (x_in,)
            if idx == up_to_idx:
                return x
        return x

    def forward_split_for_backward(
        self,
        tokens: Tensor,
        island_start_idx: int,
        *,
        checkpoint_blocks: bool = False,
        return_hidden: bool = False,
    ) -> Tensor:
        """Run the network with a hard split between frozen-base and the island.

        Phase 10 §2.5 "efficient frozen-base backward": the FIRST
        ``island_start_idx`` blocks (``[0 .. island_start_idx - 1]`` if
        ``island_start_idx > 0``) are evaluated under ``no_grad`` and
        their hidden state is ``.detach()``-ed before the island
        begins. The island block loop (``[island_start_idx .. n_layers
        - 1]``) runs normally so autograd attaches to the island's
        parameters only. The ``final_transition`` / ``final_norm`` /
        ``lm_head`` tail runs under ``no_grad`` too -- the output head
        is part of the frozen base from the trainable-island
        perspective.

        Contract:
          - ``island_start_idx == -1`` -> delegate to ``forward``
            (full autograd; this is the pre-§2.5 behaviour, the
            sf_normuon / AdamW / Normuon zero-overhead path).
          - ``island_start_idx == 0`` -> the entire stack is "island";
            no frozen-base forward. The full block loop runs under
            autograd (uncommon; reserved for a Lego-dock scenario
            where the BASE is freshly rotated and the WHOLE net is
            the island).
          - ``0 < island_start_idx < n_layers`` -> base forward runs
            under ``no_grad``, island loop runs under autograd, tail
            runs under ``no_grad``.
          - Out-of-range values raise ``IndexError``.

        Why the tail is also ``no_grad``: at the §2.5 frozen-base
        phase the freshly-docked Lego's trainable-island is the
        ONLY thing the optimiser touches -- the head / final_norm /
        final_transition are by definition out of the optimiser's
        reach. Generating gradients for them costs VRAM and FLOPs
        without any parameter update to back them.

        Implementation note: the base section reuses
        ``forward_up_to_layer`` so the embed + blocks[0..up_to_idx]
        contract is byte-exact equal to the pre-§2.5 forward.
        """
        if int(island_start_idx) == -1:
            return self.forward(tokens, checkpoint_blocks=checkpoint_blocks)
        if island_start_idx == 0:
            # No frozen base; the full block loop runs under autograd.
            # Mirror ``forward`` verbatim so the head + post-norm
            # tail path is shared with the no-grad island split (one
            # source of truth for that small tail). ``return_hidden``
            # MUST be forwarded here too: ``forward_and_loss``'s
            # ``perf_fast`` branch requests the pre-``lm_head`` hidden
            # state so the fused Liger CE kernel can apply the head
            # itself. Dropping the flag (pre-fix) silently returned
            # full ``(tokens x vocab)`` logits instead, which the
            # fused kernel then tried to re-multiply by
            # ``lm_head.weight.t()`` -- a shape mismatch
            # (``vocab x hidden`` @ ``hidden x vocab``) that only
            # surfaces the first time a growth commit rotates the
            # base down to ``island_start_idx == 0`` (frozen_count=0,
            # e.g. a trainable-window-capped topology).
            return self.forward(
                tokens,
                return_hidden=return_hidden,
                checkpoint_blocks=checkpoint_blocks,
            )
        if island_start_idx < -1 or island_start_idx >= self.n_layers:
            raise IndexError(
                f"island_start_idx {island_start_idx} out of range for "
                f"n_layers={self.n_layers}"
            )
        # Frozen-base forward (no autograd graph) + rebuild the
        # ``prior`` tuple of detached hidden states so the island
        # loop's hyper-coupling slice
        # (``_compute_base_taps`` -> ``prior[port]``) still sees
        # the base tap it expects. The ``prior`` tuple mirrors the
        # ``MindNetwork.forward`` contract: position ``i`` holds
        # the input to block ``i`` (i.e. the post-cross-conn-i-1
        # hidden state).
        #
        # The tensors themselves are NOT ``.detach()``-ed: the
        # ``no_grad`` context above already breaks the autograd
        # graph (the outputs are leaves without a ``grad_fn``),
        # so a second detach would sever the chain feeding
        # ``lm_head`` and ``loss.backward()`` would raise "no
        # grad_fn". The base params carry
        # ``requires_grad=False`` (set by
        # ``GrowthController._freeze_base_params``), so even
        # though the base tensors are leaves the chain through
        # ``lm_head`` + the island loop remains intact and
        # backward works.
        with torch.no_grad():
            base_x, base_prior = self._forward_base_with_prior(
                tokens, up_to_idx=island_start_idx - 1,
            )
        x = base_x
        prior: tuple[Tensor, ...] = tuple(base_prior)
        # Island loop: autograd ACTIVE (we deliberately exited the
        # ``no_grad`` context). Each island block + cross gets a full
        # graph; the optimiser's island-only param-group
        # (``GrowthController._refresh_optimizer``) decides what
        # actually receives an update.
        for dock_idx in range(island_start_idx, self.n_layers):
            x_in = x
            x = self.cross_connections[dock_idx](x, prior)
            base_taps = _compute_base_taps(
                self.blocks[dock_idx], prior, dock_idx,
            )
            if checkpoint_blocks:
                from torch.utils.checkpoint import checkpoint as _ckpt

                x = _ckpt(
                    self.blocks[dock_idx], x, base_taps,
                    use_reentrant=False,
                )
            else:
                x = self.blocks[dock_idx](x, base_taps)
            prior = prior + (x_in,)
        # Post-norm tail: ``final_transition`` is identity /
        # parameterless and stays under ``no_grad`` (no graph
        # impact). ``final_norm`` (RMSNorm with scale) is
        # CALLED OUTSIDE ``no_grad`` so the autograd chain
        # through the island subgraph survives the no_grad
        # boundary -- otherwise the ``x`` tensor after
        # ``final_norm`` carries no ``grad_fn``, ``lm_head``
        # rebuilds a fresh chain on a leaf input, and the
        # backward gradient never reaches the island's Linear
        # parameters. The norm's scale parameter is left at
        # ``requires_grad=False`` by
        # ``GrowthController._freeze_base_params`` so
        # ``optimizer.step()`` does not perturb it; PyTorch's
        # autograd engine computes the norm-axis grad once and
        # the optimiser discards it (the param-group does not
        # cover the norm scale).
        with torch.no_grad():
            x = self.final_transition(x)
        x = self.final_norm(x)
        if return_hidden:
            # Return the post-norm HIDDEN (pre-lm_head). The caller applies a
            # fused lm_head+CE that never materialises the full (tokens x vocab)
            # logits tensor -- at large batch / 26k vocab that tensor is tens of
            # GB and OOM'd the dock's forward. ``final_norm`` ran OUTSIDE
            # ``no_grad`` so this hidden still carries the grad path into the
            # island; the fused CE differentiates lm_head w.r.t. it.
            return x
        logits = self.lm_head(x)
        return logits

    def _forward_base_with_prior(
        self, tokens: Tensor, up_to_idx: int,
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        """Run embed + the first ``up_to_idx + 1`` blocks and return both the
        hidden state AFTER block ``up_to_idx`` AND the per-layer
        ``prior`` tuple (``prior[i]`` = input to block ``i``).

        Phase 10 §2.5 helper: ``forward_split_for_backward`` needs the
        ``prior`` tuple alongside the post-base hidden state so the
        island loop's hyper-coupling ``base_taps`` slicing
        (``_compute_base_taps``) keeps working with the same
        contract as ``forward`` -- a port-bounds or dim mismatch on
        a docked Lego would otherwise ``IndexError`` /
        ``ValueError`` deep in the island loop. Returns tuples of
        *detached* tensors so callers running under ``no_grad`` see
        tensors that are safe to feed into the autograd-active
        island loop without back-prop references.
        """
        if up_to_idx < -1 or up_to_idx >= self.n_layers:
            raise IndexError(
                f"up_to_idx {up_to_idx} out of range for n_layers={self.n_layers}"
            )
        x = self.embed(tokens)
        prior: tuple[Tensor, ...] = ()
        for idx, (blk, cross) in enumerate(zip(self.blocks, self.cross_connections)):
            x_in = x
            x = cross(x, prior)
            base_taps = _compute_base_taps(blk, prior, idx)
            x = blk(x, base_taps)
            prior = prior + (x_in,)
            if idx == up_to_idx:
                return x, prior
        return x, prior

    def step_ramp(self, ramp_steps: int) -> None:
        """Advance each masked block's mask one step on a ``0 -> 1`` ramp.

        Blocks already at ``mask=1`` (committed) are clamped by
        ``step_mask`` and stay put; freshly-zeroed blocks advance by
        ``1 / ramp_steps`` (linear ramp), mirroring the integration
        strategy contract for newly inserted (function-preserving)
        blocks (plan section 5.0 invariant #2).
        """
        if ramp_steps <= 0:
            return
        for blk in self.blocks:
            if isinstance(blk, MaskedBlock):
                blk.step_mask(ramp_steps)

    def project_learnable_gates_(self, optimizer: object | None = None) -> None:
        """Project every trainable MSG gate into the accepted [0, 1] range."""
        for wrapper in list(self.blocks) + list(self.cross_connections):
            project = getattr(wrapper, "project_learnable_gate_", None)
            if callable(project):
                project(optimizer)

    def realign_transitions(self) -> None:
        """Re-initialise transitions after a dim change.

        The transitions list is empty in Phase 3, so the call is a no-op.
        The method exists so callers (Phase 4 mutation operators) can
        invoke the re-alignment step without knowing whether transitions
        are present.
        """
        return None

    def _resync_cached_topology(self) -> None:
        """Re-derive ``n_layers`` / ``n_blocks`` / ``_per_block_lego_specs``
        from the LIVE ``self.blocks`` ModuleList.

        Mutations that insert / remove blocks (Phase 9.5b's
        ``depth_add.apply``, future ``depth_remove`` and
        ``duplicate`` operator paths) and ``StateStoreImpl``
        restore's in-place swap of ``self.blocks`` both mutate
        ``self.blocks`` without re-running ``__init__``. The
        cache fields kept around for ``ArchitectureRecord``
        capture (``n_layers`` / ``n_blocks`` /
        ``_per_block_lego_specs``) MUST stay in sync, otherwise
        ``record.capture`` produces a self-contradictory record
        (n_blocks from len(blocks) != lego_specs length).

        Algorithm:
          1. ``n_layers = n_blocks = len(self.blocks)``.
          2. ``_per_block_lego_specs``: pad the existing tuple
             with ``None`` if blocks were appended; truncate if
             removed. Existing entries are preserved verbatim
             so Lego metadata (gate_type / exit_gate_max_iters /
             extras) survives a topology change without a
             redundant round-trip through ``build_lego_spec``.
          3. If a NEW block (past the existing list length) is
             a Lego (``isinstance(self.blocks[i].new, LegoBlock)``)
             and the existing cache has no entry for it,
             synthesise a placeholder dict so the rebuilt shell
             recreates a Lego block (rather than collapsing to
             a plain ``MaskedBlock(Block, Block)`` and breaking
             ``state_dict`` strict-load).

        Callers: ``depth_add.apply`` (Phase 9.5b),
        ``StateStoreImpl._swap_mindnetwork_children`` (Path B
        restore). Do NOT call from a hot forward path -- this
        runs at most once per structural mutation.
        """
        from evolutionai.core.interfaces.lego import LegoBlock
        from evolutionai.model.wrappers.masked_block import MaskedBlock

        n_blocks = len(self.blocks)
        self.n_layers = int(n_blocks)
        self.n_blocks = int(n_blocks)
        existing = getattr(self, "_per_block_lego_specs", None)
        existing_list: list = [] if existing is None else list(existing)

        if len(existing_list) >= n_blocks:
            self._per_block_lego_specs = tuple(existing_list[:n_blocks])
            return

        # Pad up to n_blocks. For NEW blocks that are Lego we
        # synthesise a placeholder so the rebuilt shell recreates
        # the Lego block. Plain new blocks stay None.
        while len(existing_list) < n_blocks:
            idx = len(existing_list)
            blk = self.blocks[idx]
            new = blk.new if isinstance(blk, MaskedBlock) else blk
            if isinstance(new, LegoBlock):
                existing_list.append(_synthesise_lego_dict_from_block(new))
            else:
                existing_list.append(None)
        self._per_block_lego_specs = tuple(existing_list)

    def architecture_record(self) -> ArchitectureRecord:
        """Capture an ``ArchitectureRecord`` describing this network.

        Delegates to ``evolutionai.model.record.capture`` so the
        authoritative capture logic lives in one place. The per-block
        kinds stored on the network are the source of truth, so the
        record reflects the live configuration rather than re-deriving
        from instance attributes.
        """
        from evolutionai.model import record as record_module

        return record_module.capture(self)

    @property
    def num_params(self) -> int:
        """Total parameter count including embeddings and the output head."""
        return int(sum(p.numel() for p in self.parameters()))

    def _tag_axis_kinds(self) -> None:
        """Tag each axis instance with its registered kind string.

        The tag is required by the ``ArchitectureRecord`` capture path
        (``block.position.kind`` etc.) and by ``MindNetwork`` consumers
        that introspect the live network. Setting the attribute on a
        ``nn.Module`` does not interfere with PyTorch's parameter /
        buffer discovery because ``kind`` is a plain string.
        """
        for idx, blk in enumerate(self.blocks):
            kinds = self._per_block_kinds[idx]
            # Tag the ACTIVE branch (``new``). The base branch is a
            # parameterless IdentityBlock (full-active redesign) with no
            # axes, so reading ``base`` would tag nothing.
            active = blk.new if isinstance(blk, MaskedBlock) else blk
            for axis_name, kind_value in zip(
                ("position", "attention", "ffn", "norm", "cross"), kinds, strict=True
            ):
                axis_module = getattr(active, axis_name, None)
                if axis_module is not None:
                    try:
                        axis_module.kind = kind_value
                    except (AttributeError, TypeError):
                        pass
        for idx, cross in enumerate(self.cross_connections):
            if isinstance(cross, MaskedCross):
                base_kind = getattr(
                    self, "_per_cross_base_kinds", self._per_cross_kinds
                )[idx]
                new_kind = getattr(
                    self, "_per_cross_new_kinds", self._per_cross_kinds
                )[idx]
                for module, kind_value in (
                    (cross.base, base_kind),
                    (cross.new, new_kind),
                ):
                    try:
                        setattr(module, "kind", kind_value)
                    except (AttributeError, TypeError):
                        pass
            else:
                cross_kind_value = self._per_cross_kinds[idx]
                try:
                    setattr(cross, "kind", cross_kind_value)
                except (AttributeError, TypeError):
                    pass

    def _per_block_kinds_for(self) -> tuple[tuple[str, str, str, str, str], ...]:
        """Return the per-block axis-kind quintuple for the capture path."""
        return tuple(self._per_block_kinds)

    def init_embedding(self, num_tokens: int) -> None:
        """Resize the embedding and output head to ``num_tokens`` tokens.

        Existing rows are preserved bit-exactly; new rows are initialised
        with the same distribution used at construction (``N(0, 0.02^2)``).
        The output head is kept separate from the input embedding so the
        two can diverge after the resize.
        """
        new_vocab = int(num_tokens)
        if new_vocab <= 0:
            raise ValueError(f"num_tokens must be positive; got {new_vocab}")

        if self.factorized_emb_rank > 0:
            assert isinstance(self.embed, FactorizedEmbedding)
            old_factor = self.embed.factor.data
            old_vocab, rank = old_factor.shape
            old_proj_weight = self.embed.proj.weight.data.clone()
            # Tied factorized head: only the ``factor`` table grows with the
            # vocabulary; ``proj`` is vocab-independent and the output head
            # is derived from the factorisation (no separate head tensor to
            # resize). Existing rows are preserved bit-exactly.
            extended = torch.randn(new_vocab, rank) * 0.02
            extended[:old_vocab] = old_factor
            new_embed = FactorizedEmbedding(
                vocab_size=new_vocab,
                dim=self.dim,
                rank=rank,
                tie_output=True,
            )
            with torch.no_grad():
                new_embed.factor.copy_(extended)
                new_embed.proj.weight.copy_(old_proj_weight)
            self.embed = new_embed
        else:
            assert isinstance(self.embed, nn.Embedding)
            old_weight = self.embed.weight.data
            old_vocab, dim = old_weight.shape
            extended = torch.randn(new_vocab, dim) * 0.02
            extended[:old_vocab] = old_weight
            self.embed = nn.Embedding(new_vocab, dim)
            with torch.no_grad():
                self.embed.weight.copy_(extended)

        if self.factorized_emb_rank <= 0:
            # Weight tying: ``lm_head`` shares its parameter with the
            # freshly-resized embedding. The head grows with the embed
            # (no separate head tensor), so the "preserve existing rows
            # bit-exactly" contract reduces to "preserve embed rows"
            # which the ``extended`` slice above already guarantees.
            self.lm_head = nn.Linear(self.dim, new_vocab, bias=False)
            self.lm_head.weight = self.embed.weight
        else:
            # Tied factorized head tracks the (freshly-resized) embedding:
            # its weight is derived from ``embed.factor @ embed.proj`` on
            # demand, so re-binding to the new embed is all that is needed.
            self.lm_head = _FactorizedTiedHead(self.embed)

        self.vocab_size = new_vocab
