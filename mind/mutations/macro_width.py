"""L5 macro-width mutation — function-preserving FFN hidden-dim expansion.

Master plan §6 L5: Net2WiderNet (Chen, Goodfellow, Shlens 2016).

Faz 12 scope = `ffn` axis only. `dim` stays invariant across the residual
stream — widening it would require coordinating every block + embedding +
lm_head and is deferred to Faz 15 punctuated-equilibrium. `n_heads` is also
deferred: cloning a head needs care around the softmax and the bookkeeping is
substantial; widening `ffn_hidden` proves the L5 path.

Action namespace:  ``width:<layer>.ffn.h<old>_to_h<new>``  (master plan §5.6)
e.g.               ``width:1.ffn.h384_to_h512``.

Function preservation (the heart of Net2WiderNet):
  * Each new hidden unit `i'` picks a source `src = g(i')` from the original
    hidden range. Both `gate_proj` and `up_proj` use **the same** `g` mapping
    so the elementwise gate `silu(gate[i']·x) * up[i']·x` matches the source
    unit's gate, preserving SwiGLU semantics. Vanilla/ReLU2 FFNs lack the
    gate but the same replication argument applies.
  * `down_proj` must keep `out_new(x) == out_old(x)`. Let `n_k = 1 + #{i' :
    g(i') = k}` be the replication count of source `k` (including itself).
    Then every column of `down_proj` referencing `k` (the original column `k`
    AND every replica column) is divided by `n_k`. Sum across replicas
    recovers the original contribution.

VRAM is single-layer growth (kept small), but `ppg` ((1/loss) per param) is
sensitive to width — the selection engine naturally discounts oversized
mutations without a hard gate.

The mutation is structurally compatible with `MaskedBlock(base, new)` even
though `base` has the old hidden width and `new` has the new one — both
return tensors of shape `(B, S, dim)`. The blend `(1-m)*base + m*new`
operates on outputs, not internals, so no shape-aware wrapper is needed.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from mind.model.block import Block
from mind.model.masked_block import MaskedBlock
from mind.mutations._shape import first_param_device, infer_block_shape
from mind.mutations.warm_init import warm_init


# Width policy. Step size matches the V0 base `dim` (128) so each step is a
# ~12% relative bump of ffn_hidden — small enough that the new units don't
# overwhelm a short probe but large enough that ppg can register the cost.
# MIN equals V0 default; MAX caps at 6×dim to keep V0 single-GPU runs viable.
WIDTH_STEP: int = 128
MIN_FFN_HIDDEN: int = 384
MAX_FFN_HIDDEN: int = 768


# ---------------------------------------------------------------------------
# Action
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WidthGrow:
    layer_idx: int
    axis: str          # "ffn" — reserved for future expansion (n_heads)
    old_hidden: int
    new_hidden: int

    @property
    def action_name(self) -> str:
        return (
            f"width:{self.layer_idx}.{self.axis}."
            f"h{self.old_hidden}_to_h{self.new_hidden}"
        )

    @classmethod
    def parse(cls, action_name: str) -> "WidthGrow":
        if not action_name.startswith("width:"):
            raise ValueError(f"not a width action: {action_name!r}")
        body = action_name[len("width:"):]
        head, axis, swap = body.split(".", 2)
        if not swap.startswith("h"):
            raise ValueError(f"malformed width action: {action_name!r}")
        old_part, _, new_part = swap.partition("_to_h")
        if not old_part.startswith("h"):
            raise ValueError(f"malformed width action: {action_name!r}")
        return cls(
            layer_idx=int(head),
            axis=axis,
            old_hidden=int(old_part[1:]),
            new_hidden=int(new_part),
        )


def enumerate_actions(model) -> list[WidthGrow]:
    """Every legal ffn width-grow against the model's current state.

    Skips wrapped layers (mutation in flight) and layers already at the cap.
    """
    out: list[WidthGrow] = []
    for i, blk in enumerate(model.blocks):
        if not isinstance(blk, Block):
            continue
        old_h = infer_block_shape(blk, model)["ffn_hidden"]
        new_h = old_h + WIDTH_STEP
        if new_h > MAX_FFN_HIDDEN:
            continue
        out.append(WidthGrow(layer_idx=i, axis="ffn",
                             old_hidden=int(old_h), new_hidden=int(new_h)))
    return out


# ---------------------------------------------------------------------------
# Net2WiderNet core
# ---------------------------------------------------------------------------


def _replication_map(old_h: int, new_h: int, *, seed: int) -> torch.Tensor:
    """Vector of length (new_h - old_h); each entry picks a source in [0, old_h).

    Deterministic on `seed` so snapshot/restore of a partially-trained probe
    can repeat the same widening if needed.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    return torch.randint(0, old_h, (new_h - old_h,), generator=gen)


def widen_ffn_in_place(
    old_ffn: nn.Module,
    new_ffn: nn.Module,
    *,
    seed: int,
) -> dict[str, torch.Tensor]:
    """Function-preservingly copy `old_ffn` into the wider `new_ffn`.

    Both modules must be the same FFN class (e.g. both SwiGLU). Mutates
    `new_ffn.{gate,up,down}_proj.weight` in place.
    """
    old_h = old_ffn.up_proj.weight.shape[0]
    new_h = new_ffn.up_proj.weight.shape[0]
    if new_h <= old_h:
        raise ValueError(
            f"widen_ffn: new_h={new_h} must be > old_h={old_h}"
        )
    has_gate = hasattr(old_ffn, "gate_proj")
    if has_gate != hasattr(new_ffn, "gate_proj"):
        raise TypeError(
            "widen_ffn: old and new FFN classes disagree on gate_proj presence"
        )

    g = _replication_map(old_h, new_h, seed=seed)
    # Indices over [0, new_h): first old_h are identity, then the replica map.
    src_idx = torch.cat([torch.arange(old_h), g])   # shape (new_h,)

    # counts[k] = total number of slots in the wider FFN that originate from
    # source unit k. Used to divide down_proj contributions.
    counts = torch.bincount(src_idx, minlength=old_h).to(torch.float32)

    with torch.no_grad():
        device = new_ffn.up_proj.weight.device
        dtype = new_ffn.up_proj.weight.dtype
        src_idx_dev = src_idx.to(device)
        counts_dev = counts.to(device=device, dtype=dtype)

        # up_proj: rows of shape (new_h, dim) — gather from old rows.
        old_up = old_ffn.up_proj.weight.to(dtype=dtype, device=device)
        new_ffn.up_proj.weight.data.copy_(old_up.index_select(0, src_idx_dev))

        if has_gate:
            old_gate = old_ffn.gate_proj.weight.to(dtype=dtype, device=device)
            new_ffn.gate_proj.weight.data.copy_(
                old_gate.index_select(0, src_idx_dev)
            )

        # down_proj: cols of shape (dim, new_h). For each new col j, take the
        # old column at src_idx[j] and divide by counts[src_idx[j]] so summing
        # all replica contributions of a source unit equals the original.
        old_down = old_ffn.down_proj.weight.to(dtype=dtype, device=device)
        gathered = old_down.index_select(1, src_idx_dev)
        divisor = counts_dev.index_select(0, src_idx_dev).unsqueeze(0)
        new_ffn.down_proj.weight.data.copy_(gathered / divisor)
    return {
        "src_idx": src_idx,
        "replica_sources": g,
        "counts": counts,
    }


# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------


def _hash_seed(action: WidthGrow) -> int:
    """Deterministic seed for the replication map (no hash randomization)."""
    return (action.layer_idx * 1_000_003) ^ (action.old_hidden * 31) ^ action.new_hidden


def apply_width_grow(model, action: WidthGrow) -> MaskedBlock:
    """Build a wider Block via Net2WiderNet and wrap as MaskedBlock(base, new).

    `base` is the original (narrow) layer; `new` is a fresh Block at the same
    kuark_config but with `ffn_hidden = action.new_hidden`, then warm-init for
    non-FFN params and Net2WiderNet for FFN.

    Function preservation: `new(x) == base(x)` in fp32; tiny drift under fp16
    autocast (matmul accumulation), but well below probe variance.
    """
    if action.axis != "ffn":
        raise NotImplementedError(
            f"Faz 12 width supports axis='ffn' only, got {action.axis!r}"
        )

    layer = model.blocks[action.layer_idx]
    if isinstance(layer, MaskedBlock):
        raise ValueError(
            f"Layer {action.layer_idx} is already wrapped in MaskedBlock; "
            f"only one mutation is active per layer at a time."
        )
    if not isinstance(layer, Block):
        raise TypeError(
            f"Expected layer {action.layer_idx} to be a Block, "
            f"got {type(layer).__name__}"
        )

    inferred = infer_block_shape(layer, model)
    if inferred["ffn_hidden"] != action.old_hidden:
        raise ValueError(
            f"width mismatch on layer {action.layer_idx}: action says old_h="
            f"{action.old_hidden}, model has {inferred['ffn_hidden']}"
        )
    if action.new_hidden > MAX_FFN_HIDDEN:
        raise ValueError(
            f"new_hidden={action.new_hidden} exceeds MAX_FFN_HIDDEN={MAX_FFN_HIDDEN}"
        )

    cfg = dict(layer.kuark_config)
    new_block = Block(
        dim=inferred["dim"],
        n_heads=inferred["n_heads"],
        head_dim=inferred["head_dim"],
        ffn_hidden=action.new_hidden,
        max_seq_len=inferred["max_seq_len"],
        position_kind=cfg["position"],
        attention_kind=cfg["attention"],
        ffn_kind=cfg["ffn"],
        norm_kind=cfg["norm"],
        cross_layer_kind=cfg.get("cross_layer", "none"),
        n_layers_hint=inferred["n_layers_hint"],
    ).to(first_param_device(layer))

    # warm_init copies non-FFN params (attn, norm). FFN params have shape
    # mismatch with the old layer, so they're left at the new block's random
    # init by warm_init — we overwrite them below with the function-preserving
    # Net2WiderNet weights.
    warm_init(layer, new_block)
    width_metadata = widen_ffn_in_place(
        layer.strategy.ffn,
        new_block.strategy.ffn,
        seed=_hash_seed(action),
    )

    wrapped = MaskedBlock(base=layer, new=new_block)
    wrapped.mutation_metadata = {
        "layer_idx": action.layer_idx,
        "axis": action.axis,
        "old_hidden": action.old_hidden,
        "new_hidden": action.new_hidden,
        "replica_sources": width_metadata["replica_sources"].tolist(),
        "src_idx": width_metadata["src_idx"].tolist(),
        "counts": width_metadata["counts"].tolist(),
    }
    model.blocks[action.layer_idx] = wrapped
    return wrapped
