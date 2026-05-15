"""A6 micro mutations — in-place continuous-hyperparameter evolution.

Master plan §6 L1 (`VRAM=0, probe 30-50 step`). A micro mutation reinitializes
**one** continuous knob on **one** layer; no axis swap, no Block topology change,
no parameter count delta. The MSG mask still ramps 0→1 so loss stays continuous
during the probe.

V0 scope (deliberately small — expand from arena_log evidence in Faz 12+):
  - `kerple_log_r_init`, `kerple_log_p_init`  ∈ {-1.0, +1.0}  (kerple layers)
  - `rope_base_freq`                          ∈ {5000, 20000} (rope layers)

Action namespace:  ``micro:<layer>.<param>.to_<value>``
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from mind.model.block import Block
from mind.model.masked_block import MaskedBlock
from mind.mutations._shape import first_param_device, infer_block_shape
from mind.mutations.warm_init import warm_init


_KERPLE_INIT_VALUES: tuple[float, ...] = (-1.0, 1.0)
_ROPE_BASE_VALUES: tuple[float, ...] = (5000.0, 20000.0)

# Per-head max-deviation tolerance for KERPLE near-value filter (see
# `enumerate_actions` docstring). 0.1 in log-space corresponds to ~10%
# difference in the linear-space (r, p) parameters; below this the
# mutation is effectively a no-op that would just compete with no_op.
_KERPLE_NEAR_VALUE_TOL: float = 0.1


@dataclass(frozen=True)
class MicroMutation:
    layer_idx: int
    param: str        # "kerple_log_r_init" | "kerple_log_p_init" | "rope_base_freq"
    new_value: float

    @property
    def action_name(self) -> str:
        return f"micro:{self.layer_idx}.{self.param}.to_{self.new_value:g}"

    @classmethod
    def parse(cls, action_name: str) -> "MicroMutation":
        if not action_name.startswith("micro:"):
            raise ValueError(f"not a micro action: {action_name!r}")
        rest = action_name[len("micro:"):]
        head, param, swap = rest.split(".", 2)
        if not swap.startswith("to_"):
            raise ValueError(f"malformed micro action: {action_name!r}")
        return cls(layer_idx=int(head), param=param, new_value=float(swap[len("to_"):]))


def enumerate_actions(model) -> list[MicroMutation]:
    """All micro mutations valid against the model's current per-layer config.

    KERPLE near-value filter (added after 10-tournament empirical study): if a
    layer's `log_r` or `log_p` is already within `_KERPLE_NEAR_VALUE_TOL` of a
    candidate value on *every* head, the corresponding `to_<value>` action is
    omitted from this layer's slate. Otherwise the same action would keep
    winning trivial-delta tournaments after the parameter has already been
    committed there (T0/T2/T9 observed in v0_genesis: identical action won
    three times across 10 tournaments while depth_add / topology got zero
    survival). Per-head max-deviation (not mean) so asymmetric drift across
    heads is still caught.

    RoPE: no filter — rope_base_freq isn't stored on the module, deriving it
    from cos_cache is fragile, and RoPE is rarely the active position kuark
    in V0 anyway. Acceptable scope limit.
    """
    out: list[MicroMutation] = []
    for i, blk in enumerate(model.blocks):
        if not isinstance(blk, Block):
            continue
        kind = blk.kuark_config.get("position")
        if kind == "kerple":
            log_r = blk.pos.log_r.data
            log_p = blk.pos.log_p.data
            for v in _KERPLE_INIT_VALUES:
                if (log_r - v).abs().max().item() > _KERPLE_NEAR_VALUE_TOL:
                    out.append(MicroMutation(i, "kerple_log_r_init", v))
                if (log_p - v).abs().max().item() > _KERPLE_NEAR_VALUE_TOL:
                    out.append(MicroMutation(i, "kerple_log_p_init", v))
        elif kind == "rope":
            for v in _ROPE_BASE_VALUES:
                out.append(MicroMutation(i, "rope_base_freq", v))
    return out


def apply_micro(model, action: MicroMutation) -> MaskedBlock:
    """Clone the target layer with the new micro param applied, wrap as MaskedBlock."""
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

    cfg = dict(layer.kuark_config)
    _validate_micro_against_layer(action, cfg)

    inferred = infer_block_shape(layer, model)
    new_block = Block(
        dim=inferred["dim"],
        n_heads=inferred["n_heads"],
        head_dim=inferred["head_dim"],
        ffn_hidden=inferred["ffn_hidden"],
        max_seq_len=inferred["max_seq_len"],
        position_kind=cfg["position"],
        attention_kind=cfg["attention"],
        ffn_kind=cfg["ffn"],
        norm_kind=cfg["norm"],
        cross_layer_kind=cfg.get("cross_layer", "none"),
        n_layers_hint=inferred["n_layers_hint"],
    ).to(first_param_device(layer))

    # Warm-init copies shape-compatible params (incl. kerple log_r/log_p) from
    # the existing layer first; then we *override* the micro param so the probe
    # actually tests the new value rather than the base's learned weight.
    warm_init(layer, new_block)
    _apply_micro_override(new_block, action)

    wrapped = MaskedBlock(base=layer, new=new_block)
    model.blocks[action.layer_idx] = wrapped
    return wrapped


def _validate_micro_against_layer(action: MicroMutation, cfg: dict) -> None:
    kind = cfg.get("position")
    if action.param.startswith("kerple_") and kind != "kerple":
        raise ValueError(
            f"micro action {action.action_name} requires kerple position, "
            f"layer has {kind!r}"
        )
    if action.param.startswith("rope_") and kind != "rope":
        raise ValueError(
            f"micro action {action.action_name} requires rope position, "
            f"layer has {kind!r}"
        )


def _apply_micro_override(block: Block, action: MicroMutation) -> None:
    """Mutate the cloned block's micro knob in place.

    Called *after* `warm_init` so the new value isn't immediately overwritten
    by the base layer's learned parameter.
    """
    if action.param == "kerple_log_r_init":
        block.pos.log_r.data.fill_(action.new_value)
    elif action.param == "kerple_log_p_init":
        block.pos.log_p.data.fill_(action.new_value)
    elif action.param == "rope_base_freq":
        _rebuild_rope_tables(block.pos, base=action.new_value)
    else:
        raise ValueError(f"unknown micro param: {action.param!r}")


def _rebuild_rope_tables(pos, *, base: float) -> None:
    """Recompute RoPE cos/sin caches with a new `base` frequency."""
    half = pos.head_dim // 2
    device = pos.cos_cache.device
    dtype = pos.cos_cache.dtype
    inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32, device=device) / half))
    t = torch.arange(pos.max_seq_len, dtype=torch.float32, device=device)
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    cos = freqs.cos()
    sin = freqs.sin()
    cos = torch.cat([cos, cos], dim=-1)[None, None, :, :].to(dtype)
    sin = torch.cat([sin, sin], dim=-1)[None, None, :, :].to(dtype)
    pos.register_buffer("cos_cache", cos, persistent=False)
    pos.register_buffer("sin_cache", sin, persistent=False)
