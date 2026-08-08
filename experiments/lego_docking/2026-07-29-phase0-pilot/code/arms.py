"""Phase-0 feasibility/power pilot -- arm builders.

Four arm builders, all sharing one matched setup (same init seed, same
optimizer config, same insertion site = last block, same trainable mask
policy, same starting function -- the docked net must be function-
preserving at step 0 in every arm; assert this in accept_pilot):

  - ``zero_port``:  same genome with ``hyper_ports=()``. The base
    PlasticHyperGate with ``n_ports=0`` still allocates
    ``Linear(dim, dim)`` -- ``dim * dim`` params, NOT zero. We subclass
    ``LegoBlockImpl`` so the gate is replaced with a parameter-free
    ``NoOpGate`` (returns the zero tensor). All other init-time
    guarantees (``trainable_island`` shape, function-preserving at mask=0)
    stay byte-identical to the engine path.
  - ``incumbent``: unchanged current ``PlasticHyperGate``, ports as drawn.
    The gate has exactly ``n_ports * dim * dim`` params.
  - ``widen_match``: NO lego. A widened version of the LAST base block
    whose *trainable* param count matches ``genome.trainable_param_count``
    within 1%. If no width lands within 1%, the caller emits a censored
    row with ``reason: widen_match_infeasible`` and skips that genome.
  - ``continued_base``: base trained further, no new block. Cached: it
    does not depend on the genome.

Subclasses documented here:

    - ``NoOpGate(nn.Module)`` -- a zero-parameter DockingGate replacement
      that returns the zero tensor (init-time, function-preserving).
      Subclasses ``nn.Module`` directly (NOT ``DockingGate``) because we
      don't need its crystallise semantics for a gate that never trains.
    - ``NoDockingGateLego(LegoBlockImpl)`` -- ``LegoBlockImpl`` with the
      gate replaced by ``NoOpGate``. The ``gate`` submodule is
      overridden AFTER ``super().__init__``, so the rest of the lego
      (inner stack, exit-gate) is byte-identical to the engine path.
      ``trainable_island`` only yields the inner-block parameters and
      the (zero-count) ``NoOpGate.parameters()`` -> effectively ZERO
      docking-gate parameters as required.

The widen implementation uses ``Block.hidden_dim`` (the FFN width) as
the tunable knob. Hidden dim affects ONLY the FFN axis (the position /
attention / norm / cross axes keep their original dimensions), so the
widening is a true FFN-widening -- no leaky coupling into the attention
axis that would invalidate the matched-trainable-param contract.
"""
from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import Parameter

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
SURROGATE_CODE = (
    REPO
    / "experiments"
    / "growth_surrogate"
    / "2026-07-06-probe-discrimination"
    / "code"
)
for _p in (str(HERE), str(REPO), str(SURROGATE_CODE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from evolutionai.core.interfaces.lego import GATE_PLASTIC, LegoSpec  # noqa: E402
from evolutionai.model.block import Block  # noqa: E402
from evolutionai.model.lego.block import LegoBlockImpl  # noqa: E402
from evolutionai.model.wrappers.identity_block import IdentityBlock  # noqa: E402
from evolutionai.model.wrappers.masked_block import MaskedBlock  # noqa: E402
from evolutionai.model.wrappers.masked_cross import MaskedCross  # noqa: E402

# -- Subclass 1: NoOpGate (the zero-parameter docking-gate replacement) -----

class NoOpGate(torch.nn.Module):
    """A docking-gate-shaped ``nn.Module`` with ZERO parameters.

    ``forward`` returns a zero tensor of shape ``[batch, seq, dim]`` on
    the same device as the input. Init-time output is byte-exact zero,
    so the fresh dock is byte-exact no-op against the frozen base -- the
    function-preserving insertion machine.

    We subclass ``nn.Module`` directly (NOT ``DockingGate``) because:

      - We never need ``crystallize`` (the gate never trains).
      - The abstract ``forward(base_taps)`` signature matches
        ``DockingGate``'s, but ``DockingGate.__init__`` would force us
        through its parameterless branch and we'd still need to assign
        ``self.dim`` / ``self.n_ports`` / ``self.is_crystallized`` --
        bookkeeping that buys nothing for a no-op.
      - The engine's ``LegoBlockImpl.forward`` calls
        ``self.gate(base_taps)`` (the public nn.Module forward), so a
        plain ``nn.Module`` is structurally compatible -- duck-typed.

    The submodule name ``gate`` is preserved on the parent lego so
    state-dict round-trips remain stable across the subclass boundary.
    """

    def __init__(self, *, dim: int) -> None:
        super().__init__()
        self.dim: int = int(dim)
        self.n_ports: int = 0
        self.is_crystallized: bool = True

    def forward(self, base_taps: Sequence[Tensor]) -> Tensor:
        """Return a zero tensor of the right shape on the right device."""
        if not base_taps:
            return torch.zeros(
                1, 1, max(self.dim, 1),
                device=next(self.parameters(), torch.empty(0)).device,
            )
        t = base_taps[0]
        return torch.zeros(
            t.shape[0], t.shape[1], self.dim,
            device=t.device, dtype=t.dtype,
        )


# -- Subclass 2: NoDockingGateLego (the zero-gate lego) ---------------------

class NoDockingGateLego(LegoBlockImpl):
    """A ``LegoBlockImpl`` whose docking gate is the parameter-free ``NoOpGate``.

    Construction is identical to ``LegoBlockImpl`` (so the inner block
    stack + exit-gate are byte-identical), then ``self.gate`` is
    replaced with a fresh ``NoOpGate``. The override keeps the
    submodule name ``gate`` -- state-dict keys survive across the
    subclass boundary (the ``NoOpGate`` has no parameters, so its
    ``state_dict()`` is empty, and the engine path's
    ``PlasticHyperGate.proj.weight`` never appears because the new
    ``NoOpGate`` replaces it wholesale).

    ``trainable_island`` keeps the inherited semantics: it yields only
    the inner-block parameters (``self.inner.parameters()``); iterating
    over the zero-parameter ``NoOpGate.parameters()`` yields nothing.
    Net docking-gate parameter count: ZERO.

    ``forward`` keeps the inherited base path (``inner_stack + exit``)
    and explicitly skips the gate call -- a ``NoOpGate(base_taps)``
    would still return zero, but skipping the call entirely is cheaper
    and matches the ``hyper_ports=()`` no-op intent.
    """

    def __init__(
        self,
        spec: LegoSpec,
        *,
        dim: int,
        n_heads: int,
        head_dim: int,
        registry: Any = None,
    ) -> None:
        super().__init__(
            spec, dim=dim, n_heads=n_heads, head_dim=head_dim,
            registry=registry,
        )
        # Override the gate AFTER super().__init__ so the inner stack
        # is built exactly as in the engine path. The submodule is
        # re-registered as ``gate`` (same name as PlasticHyperGate /
        # StaticHyperGate) -- nn.Module.__setattr__ handles the swap.
        self.gate = NoOpGate(dim=int(dim))
        self.gate.n_ports = int(len(spec.hyper_ports))

    def forward(self, x: Tensor, base_taps: Sequence[Tensor] = ()) -> Tensor:
        """Inner stack + (optional) exit-gate recurrence -- NO gate residual."""
        if self.spec.hyper_ports:
            if len(base_taps) != len(self.spec.hyper_ports):
                raise IndexError(
                    f"NoDockingGateLego({self.spec.name!r}) hyper_ports "
                    f"{self.spec.hyper_ports} requires len(base_taps) == "
                    f"{len(self.spec.hyper_ports)}; got {len(base_taps)}"
                )
            for idx, tap in enumerate(base_taps):
                if tap.shape[-1] != self.dim:
                    raise ValueError(
                        f"NoDockingGateLego({self.spec.name!r}) base_taps[{idx}] "
                        f"trailing dim {tap.shape[-1]} does not match self.dim {self.dim}"
                    )

        def inner_stack(h: Tensor) -> Tensor:
            for layer in self.inner:
                h = layer(h)
            return h

        if self.spec.exit_gate:
            h = self.exit.run(inner_stack, x)
        else:
            h = inner_stack(x)
        # Explicitly skip the gate (NoOpGate would still return zero, but
        # skipping is cheaper and matches hyper_ports=()'s no-op intent).
        return h


# -- Public arm builders ----------------------------------------------------

@dataclass(frozen=True)
class GenomeSpec:
    """Lightweight value object describing one genome (a LegoSpec + port count).

    The genome identity carries everything an arm needs:
      - ``spec``: the canonical ``LegoSpec`` (layers, hyper_ports, gate_type)
      - ``architecture_hash``: from ``random_legos._arch_hash``
      - ``trainable_param_count``: from ``random_legos.island_param_count``
      - ``n_ports``: the independently drawn port count for this genome
      - ``genome_id``: stable identifier (``rl_s{seed}_{arch_hash}``)
    """
    spec: LegoSpec
    architecture_hash: str
    trainable_param_count: int
    n_ports: int
    genome_id: str


def build_zero_port_lego(genome: GenomeSpec, *, dim: int, n_heads: int,
                         head_dim: int) -> NoDockingGateLego:
    """Construct a ``NoDockingGateLego`` with ``hyper_ports=()``.

    We REPLACE ``spec.hyper_ports`` with the empty tuple -- the engine's
    gate parameterises on ``len(spec.hyper_ports)``, so an empty tuple
    yields a zero-port gate (still ``dim*dim`` params in the stock path;
    our ``NoDockingGateLego`` replaces the gate with ``NoOpGate`` and
    yields zero gate params in either case).

    The genome's own spec is preserved (the engine's
    ``LegoSpec.__post_init__`` only validates layers non-empty /
    gate_type known / exit_gate_max_iters >= 1 -- none of those depend
    on ``hyper_ports``).
    """
    empty_port_spec = LegoSpec(
        name=str(genome.spec.name),
        layers=genome.spec.layers,
        hyper_ports=(),
        gate_type=GATE_PLASTIC,
        exit_gate=genome.spec.exit_gate,
        exit_gate_max_iters=genome.spec.exit_gate_max_iters,
        extras=dict(genome.spec.extras),
    )
    return NoDockingGateLego(
        empty_port_spec, dim=dim, n_heads=n_heads, head_dim=head_dim,
    )


def build_incumbent_lego(genome: GenomeSpec, *, dim: int, n_heads: int,
                          head_dim: int) -> LegoBlockImpl:
    """Construct a standard ``LegoBlockImpl`` -- the engine's current path."""
    return LegoBlockImpl(
        genome.spec, dim=dim, n_heads=n_heads, head_dim=head_dim,
    )


def dock_incumbent(genome: GenomeSpec, *, base_net: Any, spec: Any,
                    ctrl: Any) -> list[Parameter]:
    """Use the engine's real incumbent append path and strict island policy."""
    ctrl._append_lego(genome.spec)
    return _strict_island_after_dock(base_net)


def dock_zero_port(genome: GenomeSpec, *, base_net: Any, spec: Any,
                    ctrl: Any) -> list[Parameter]:
    """Append the zero-port lego at the end of the stack.

    Same docking ceremony as ``dock_incumbent``, but the lego subclass
    is ``NoDockingGateLego`` -- the gate is ``NoOpGate`` (zero params),
    so ``trainable_island`` returns only the inner-block parameters.
    The MaskedBlock's learnable LayerScale gate is the only "new"
    Parameter contributed at the wrapper level; it is also returned
    here so the optimiser sees a complete island (engine parity).
    """
    live_device = next(base_net.parameters()).device
    new_block = build_zero_port_lego(
        genome, dim=int(base_net.dim), n_heads=int(base_net.n_heads),
        head_dim=int(base_net.head_dim),
    )
    wrapped = MaskedBlock(
        base=IdentityBlock(dim=int(base_net.dim)),
        new=new_block,
        learnable_gate=True,
    )
    # The engine's own append path lands the new block on the live device;
    # this hand-rolled path must do the same or the forward mixes cuda
    # activations with cpu weights. Read the device BEFORE appending, so a
    # freshly-built cpu parameter can never be the one we sample.
    wrapped.to(live_device)
    base_net.blocks.append(wrapped)
    _append_docking_cross(base_net, ctrl)
    if hasattr(base_net, "_resync_cached_topology"):
        base_net._resync_cached_topology()
    return _strict_island_after_dock(base_net)


def _append_docking_cross(base_net: Any, ctrl: Any) -> None:
    """Append the same companion cross used by the engine append path."""
    registry = base_net._registry
    new_cross_kind = str(getattr(ctrl._config, "dock_cross_kind", "none"))
    new_cross = MaskedCross(
        base=registry.build_cross("none", dim=int(base_net.dim)),
        new=registry.build_cross(new_cross_kind, dim=int(base_net.dim)),
    )
    new_cross.set_mask(1.0)
    base_net.cross_connections.append(new_cross)
    active_cross = getattr(base_net, "_per_cross_kinds", ())
    base_cross = getattr(base_net, "_per_cross_base_kinds", active_cross)
    new_cross_kinds = getattr(base_net, "_per_cross_new_kinds", active_cross)
    base_net._per_cross_kinds = tuple(active_cross) + (new_cross_kind,)
    base_net._per_cross_base_kinds = tuple(base_cross) + ("none",)
    base_net._per_cross_new_kinds = tuple(new_cross_kinds) + (new_cross_kind,)
    live_device = next(base_net.parameters()).device
    new_cross.to(live_device)


def _strict_island_after_dock(base_net: Any) -> list[Parameter]:
    """Freeze every parameter outside the strict newest island."""
    from inject import strict_island_params

    island = list(strict_island_params(base_net))
    island_ids = {id(param) for param in island}
    for param in base_net.parameters():
        if id(param) in island_ids:
            param.requires_grad_(True)
        else:
            param.requires_grad_(False)
            param.grad = None
    return island


def _block_trainable_param_count(block: Block) -> int:
    """EXACT trainable-param count of a single Block (axes + LayerScale-free)."""
    return int(sum(p.numel() for p in block.parameters()))


def _last_block_kinds(base_net: Any) -> dict:
    """Read the axis-kinds dict off the last base block, for a widened copy."""
    blk = base_net.blocks[-1]
    if isinstance(blk, MaskedBlock):
        inner = blk.new
    else:
        inner = blk
    return {
        "position": getattr(inner.position, "kind", "rope"),
        "attention": getattr(inner.attention, "kind", "softmax"),
        "ffn": getattr(inner.ffn, "kind", "swiglu"),
        "norm": getattr(inner.norm, "kind", "pre_rms"),
        "cross": getattr(inner.cross, "kind", "none"),
    }


def _block_with_hidden_dim(base_net: Any, hidden_dim: int) -> Block:
    """Build a fresh Block with the last base block's axis kinds + given hidden_dim."""
    kinds = _last_block_kinds(base_net)
    registry = base_net._registry
    return Block(
        dim=int(base_net.dim),
        n_heads=int(base_net.n_heads),
        head_dim=int(base_net.head_dim),
        position=kinds["position"],
        attention=kinds["attention"],
        ffn=kinds["ffn"],
        norm=kinds["norm"],
        cross=kinds["cross"],
        registry=registry,
        qk_norm=bool(getattr(base_net, "qk_norm", False)),
        hidden_dim=int(hidden_dim),
    )


def _widened_trainable_param_count(base_net: Any, hidden_dim: int) -> int:
    # The widened arm is wrapped by one learnable MaskedBlock scalar, just
    # like the incumbent arm.  Its denominator therefore includes that
    # scalar even though the widened arm has no docking gate.
    return _block_trainable_param_count(
        _block_with_hidden_dim(base_net, int(hidden_dim))
    ) + 1


def _widen_match_hidden_dim(
    base_net: Any, *, target_params: int, tol_frac: float,
) -> int | None:
    """Find a hidden_dim whose widened Block has trainable params within ``tol_frac``.

    Strategy: the FFN dominates trainable-param count, and ``hidden_dim``
    enters linearly for SwiGLU / GeGLU / ReLU2 (Vanilla has a small
    bias-term exception). We use a coarse-grained geometric sweep +
    binary refinement, both strictly monotonic in hidden_dim, and return
    ``None`` when no width lands inside the tolerance band.

    Tolerance semantics: ``|actual - target| / target <= tol_frac``.
    """
    if target_params <= 0:
        return None
    last = base_net.blocks[-1]
    base_hidden = int(getattr(last.new, "hidden_dim", 4 * int(base_net.dim))
                       if isinstance(last, MaskedBlock)
                       else getattr(last, "hidden_dim", 4 * int(base_net.dim)))
    base_count = _widened_trainable_param_count(base_net, base_hidden)
    # If even the baseline exceeds target with zero hidden_dim growth,
    # the genome's target is too small for a widened Block (this can
    # happen with very small genomes); return None to censor.
    if base_count > target_params * (1.0 + tol_frac):
        return None

    # Find a high width that reaches the lower tolerance edge, then binary
    # search the monotone FFN parameter curve. The final small neighbourhood
    # scan handles the integer-width rounding exactly.
    lower_target = float(target_params) * (1.0 - float(tol_frac))
    upper_target = float(target_params) * (1.0 + float(tol_frac))
    if float(base_count) >= lower_target:
        h_low = base_hidden
        h_high = base_hidden
    else:
        h_low = base_hidden
        h_high = max(base_hidden + 1, int(base_hidden * 2))
        for _ in range(20):
            if _widened_trainable_param_count(base_net, h_high) >= lower_target:
                break
            h_high *= 2
        else:
            return None
        while h_low + 1 < h_high:
            mid = (h_low + h_high) // 2
            if _widened_trainable_param_count(base_net, mid) < lower_target:
                h_low = mid
            else:
                h_high = mid

    best_h: int | None = None
    best_err = float("inf")
    scan_start = max(base_hidden, h_high - 4)
    scan_stop = h_high + 4
    for hidden in range(scan_start, scan_stop + 1):
        actual = _widened_trainable_param_count(base_net, hidden)
        if not (lower_target <= actual <= upper_target):
            continue
        err = abs(actual - target_params) / float(target_params)
        if err < best_err:
            best_err = float(err)
            best_h = int(hidden)
    return best_h


@dataclass(frozen=True)
class WidenMatchResult:
    """Result of a widen_match attempt: widened Block or censor reason."""
    block: Block | None
    hidden_dim: int | None
    widened_trainable_param_count: int
    target_trainable_param_count: int
    matched_within_pct: float
    censor_reason: str | None


def build_widen_match(
    genome: GenomeSpec, *, base_net: Any, tol_frac: float = 0.01,
) -> WidenMatchResult:
    """Build a widened copy of the last base block matching ``genome.trainable_param_count``.

    Returns a ``WidenMatchResult`` with ``block=None`` + ``censor_reason``
    when no width lands inside the tolerance band -- the caller is
    expected to emit a censored row and skip training in that case.
    """
    target = int(genome.trainable_param_count)
    h_star = _widen_match_hidden_dim(
        base_net, target_params=target, tol_frac=float(tol_frac),
    )
    if h_star is None:
        return WidenMatchResult(
            block=None, hidden_dim=None,
            widened_trainable_param_count=0,
            target_trainable_param_count=target,
            matched_within_pct=0.0,
            censor_reason="widen_match_infeasible",
        )
    widened = _block_with_hidden_dim(base_net, int(h_star))
    live_device = next(base_net.parameters()).device
    widened.to(live_device)
    old_block = base_net.blocks[-1]
    old_inner = old_block.new if isinstance(old_block, MaskedBlock) else old_block
    _copy_block_weights_with_zero_padding(
        old_inner, widened, dim=int(base_net.dim),
    )
    widened_count = _block_trainable_param_count(widened) + 1
    err = abs(widened_count - target) / float(target)
    return WidenMatchResult(
        block=widened, hidden_dim=int(h_star),
        widened_trainable_param_count=int(widened_count),
        target_trainable_param_count=target,
        matched_within_pct=float(err * 100.0),
        censor_reason=None,
    )


def _copy_block_weights_with_zero_padding(
    old_block: Block, new_block: Block, *, dim: int,
) -> None:
    """Copy the old Block's weights into the new Block; zero-pad the widened dims.

    The widened Block has the SAME axis kinds as the old Block, but its
    FFN ``hidden_dim`` may be larger. The overlap is the first
    ``min(old_hidden, new_hidden)`` rows / columns; the rest is
    zero-initialised so the widened Block is BYTE-IDENTICAL to the old
    Block at init (the FFN's extra columns contribute zero, the extra
    rows are unreachable from the input).

    ``dim`` is the model dim; both blocks share it.
    """
    # Copy every unchanged-shaped axis first (attention, position and norm).
    # The FFN is handled below because its hidden axis changes shape.
    old_state = old_block.state_dict()
    new_state = new_block.state_dict()
    with torch.no_grad():
        for key, value in new_state.items():
            source = old_state.get(key)
            if source is not None and tuple(source.shape) == tuple(value.shape):
                value.copy_(source.to(device=value.device, dtype=value.dtype))

    # FFN widening: each FFN axis is module-typed (FFNAxis). The
    # standard ``SwiGLU`` / ``GeGLU`` carry three projections on the
    # ``hidden_dim`` axis; ``VanillaFFN`` carries two + biases. We walk
    # the FFN module's ``Linear`` children and zero-pad each projection
    # on its hidden axis.
    old_ffn = getattr(old_block, "ffn", None)
    new_ffn = getattr(new_block, "ffn", None)
    if old_ffn is None or new_ffn is None:
        return
    # Mirror every Linear in the new FFN from the corresponding Linear
    # in the old FFN by positional order (the registry builds them in
    # the canonical order: w1, w2, w3 for SwiGLU; W1, W2 for vanilla).
    old_linears = [m for m in old_ffn.modules() if isinstance(m, torch.nn.Linear)]
    new_linears = [m for m in new_ffn.modules() if isinstance(m, torch.nn.Linear)]
    for old_lin, new_lin in zip(old_linears, new_linears):
        old_w = old_lin.weight.data
        new_w = new_lin.weight.data
        # Shape ``(out_features, in_features)`` for nn.Linear. The
        # widened FFN's hidden dim can appear on either axis depending
        # on the axis kind (SwiGLU W1: [hidden, dim]; W3: [dim,
        # hidden]). We copy along both axes (the smaller of the two
        # shapes wins, which is correct in both cases).
        out_old, in_old = old_w.shape
        out_new, in_new = new_w.shape
        # Copy the overlap, zero-pad the rest.
        with torch.no_grad():
            new_w.zero_()
            new_w[: min(out_old, out_new), : min(in_old, in_new)] = old_w[
                : min(out_old, out_new), : min(in_old, in_new)
            ].to(device=new_w.device, dtype=new_w.dtype)
            if new_lin.bias is not None and old_lin.bias is not None:
                new_lin.bias.data.zero_()
                new_lin.bias.data[: min(old_lin.bias.shape[0], new_lin.bias.shape[0])] = (
                    old_lin.bias.data[: min(old_lin.bias.shape[0], new_lin.bias.shape[0])]
                    .to(device=new_lin.bias.device, dtype=new_lin.bias.dtype)
                )


def widened_padding_is_zero(old_block: Block, new_block: Block) -> bool:
    """Return whether every newly introduced FFN channel is exactly zero."""
    if isinstance(old_block, MaskedBlock):
        old_block = old_block.new
    old_linears = [
        module for module in old_block.ffn.modules()
        if isinstance(module, nn.Linear)
    ]
    new_linears = [
        module for module in new_block.ffn.modules()
        if isinstance(module, nn.Linear)
    ]
    for old_linear, new_linear in zip(old_linears, new_linears):
        old_out, old_in = old_linear.weight.shape
        new_out, new_in = new_linear.weight.shape
        with torch.no_grad():
            if new_out > old_out and not torch.equal(
                new_linear.weight[old_out:, :],
                torch.zeros_like(new_linear.weight[old_out:, :]),
            ):
                return False
            if new_in > old_in and not torch.equal(
                new_linear.weight[:, old_in:],
                torch.zeros_like(new_linear.weight[:, old_in:]),
            ):
                return False
            if new_linear.bias is not None and old_linear.bias is not None:
                if new_linear.bias.shape[0] > old_linear.bias.shape[0]:
                    if not torch.equal(
                        new_linear.bias[old_linear.bias.shape[0]:],
                        torch.zeros_like(new_linear.bias[old_linear.bias.shape[0]:]),
                    ):
                        return False
    return True


def install_widen_match(base_net: Any, widened: Block) -> list[Parameter]:
    """Replace the last base block's NEW branch with the widened Block.

    The widened Block's FFN weights are zero-padded copies of the old
    Block's FFN weights (overlapping region copied; new rows / columns
    zero-initialised). The result is BYTE-IDENTICAL to the base at
    step 0 -- the function-preserving insertion machine for widen
    matches the ``mask=0`` contract that every other arm honours.

    Returns the widened Block's parameters plus its learnable blend scalar (the island for the
    ``island`` regime; ``joint`` overrides and uses the whole net).
    The widened Block is moved to the base net's device so its forward
    runs on the SAME device as the rest of the network.
    """
    last = base_net.blocks[-1]
    old_inner = last.new if isinstance(last, MaskedBlock) else last
    # Copy + zero-pad the FFN weights from the old block to the new
    # one. The widened Block is otherwise a freshly-built Block with
    # random init, so we must overwrite its FFN to make it
    # function-preserving.
    _copy_block_weights_with_zero_padding(
        old_inner, widened, dim=int(base_net.dim),
    )
    wrapped = MaskedBlock(
        # Base networks store each original block in a committed
        # ``MaskedBlock(IdentityBlock, Block)``. Keep that whole committed
        # wrapper as the base branch so mask=0 is exactly the original
        # function, while the new branch is a plain widened Block (no lego).
        base=last,
        new=widened,
        learnable_gate=True,
    )
    base_net.blocks[-1] = wrapped
    try:
        live_device = next(base_net.parameters()).device
    except StopIteration:
        live_device = torch.device("cpu")
    wrapped.to(live_device)
    return list(widened.parameters()) + [wrapped.mask]


def arm_trainable_param_counts(
    genome: GenomeSpec, *, dim: int, n_heads: int, head_dim: int,
) -> dict[str, int]:
    """Return the exact trainable budget for the incumbent and zero arms.

    Both arms include the learnable ``MaskedBlock`` scalar. The incumbent
    count includes its gate weight; the zero arm replaces that gate with the
    parameter-free ``NoOpGate`` subclass documented at module level.
    """
    incumbent = build_incumbent_lego(
        genome, dim=int(dim), n_heads=int(n_heads), head_dim=int(head_dim),
    )
    zero = build_zero_port_lego(
        genome, dim=int(dim), n_heads=int(n_heads), head_dim=int(head_dim),
    )
    return {
        "incumbent": int(sum(param.numel() for param in incumbent.parameters()) + 1),
        "zero_port": int(sum(param.numel() for param in zero.parameters()) + 1),
    }


__all__ = [
    "GenomeSpec",
    "NoOpGate",
    "NoDockingGateLego",
    "WidenMatchResult",
    "build_zero_port_lego",
    "build_incumbent_lego",
    "dock_zero_port",
    "dock_incumbent",
    "build_widen_match",
    "install_widen_match",
    "arm_trainable_param_counts",
    "widened_padding_is_zero",
    "_block_trainable_param_count",
    "_widened_trainable_param_count",
]
