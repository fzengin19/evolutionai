"""A1 atom-swap mutation — replace one axis option in one layer.

Master plan §5.6: a single mutation event flips exactly one (axis, option)
pair within a single transformer block. The new block is wrapped in MSG so
the mask starts at 0 (no functional change) and ramps to 1 over the probe.

Action namespace (master plan §5.6):
  `<layer_idx>.<axis>.<old_option>_to_<new_option>`
For example `0.attention.softmax_to_relu2` means "in layer 0, swap the
attention axis from softmax to relu2".

Public API:
  - `enumerate_actions(model)`: list every legal atom-swap from the model's
    current state. Used by the sampler in Faz 5 and the web UI panel in
    Faz 4.
  - `apply_atom_swap(model, action)`: mutate the model in place; returns the
    `MaskedBlock` so the caller can ramp the mask.
"""
from __future__ import annotations

from dataclasses import dataclass

from mind.model.block import AXES, Block
from mind.model.masked_block import MaskedBlock
from mind.mutations._shape import first_param_device, infer_block_shape
from mind.mutations.warm_init import warm_init


@dataclass(frozen=True)
class AtomSwap:
    layer_idx: int
    axis: str
    old_option: str
    new_option: str

    @property
    def action_name(self) -> str:
        return f"{self.layer_idx}.{self.axis}.{self.old_option}_to_{self.new_option}"

    @classmethod
    def parse(cls, action_name: str) -> "AtomSwap":
        head, axis, swap = action_name.split(".")
        old, _, new = swap.partition("_to_")
        return cls(layer_idx=int(head), axis=axis, old_option=old, new_option=new)


# Options that exist in the axis registry but cannot actually be constructed
# yet (NotImplementedError stubs). enumerate_actions skips these so the
# sampler never wastes a tournament slot on them.
_STUB_OPTIONS: dict[str, set[str]] = {
    "position": {"latent"},      # MLA-lite — Faz 11+ scope
}


def enumerate_actions(model) -> list[AtomSwap]:
    """All atom-swap actions valid against the model's current block configs.

    Layers currently wrapped in ``MaskedBlock`` (active probe) are skipped.
    Without this guard, ``MaskedBlock.kuark_config`` surfaces the *new* block's
    config, generating actions against a candidate config that cannot be applied
    (``apply_atom_swap`` raises for already-wrapped layers).  Those phantom
    actions would always veto in triage, wasting candidate slots.
    """
    actions: list[AtomSwap] = []
    for layer_idx, block in enumerate(model.blocks):
        if isinstance(block, MaskedBlock):
            continue   # probe active on this layer — skip until it resolves
        cfg = block.kuark_config
        for axis, options in AXES.items():
            if axis == "cross_layer":
                continue  # Faz 11 territory
            stubs = _STUB_OPTIONS.get(axis, set())
            current = cfg.get(axis)
            for opt in options:
                if opt == current or opt in stubs:
                    continue
                actions.append(AtomSwap(layer_idx, axis, current, opt))
    return actions


def apply_atom_swap(model, action: AtomSwap) -> MaskedBlock:
    """Wrap layer `action.layer_idx` with MSG holding a new-config Block."""
    layer = model.blocks[action.layer_idx]
    if isinstance(layer, MaskedBlock):
        raise ValueError(
            f"Layer {action.layer_idx} is already wrapped in MaskedBlock; "
            f"only one atom-swap is active per layer at a time."
        )
    if not isinstance(layer, Block):
        raise TypeError(
            f"Expected layer {action.layer_idx} to be a Block, "
            f"got {type(layer).__name__}"
        )

    old_cfg = dict(layer.kuark_config)
    if old_cfg.get(action.axis) != action.old_option:
        raise ValueError(
            f"Atom-swap mismatch on layer {action.layer_idx} axis {action.axis}: "
            f"expected old={action.old_option!r}, model has {old_cfg.get(action.axis)!r}"
        )

    new_cfg = dict(old_cfg)
    new_cfg[action.axis] = action.new_option

    # Pull the same shape parameters out of the existing block; this keeps
    # the new block parameter-shape-compatible with the surrounding model.
    inferred = infer_block_shape(layer, model)

    new_block = Block(
        dim=inferred["dim"],
        n_heads=inferred["n_heads"],
        head_dim=inferred["head_dim"],
        ffn_hidden=inferred["ffn_hidden"],
        max_seq_len=inferred["max_seq_len"],
        position_kind=new_cfg["position"],
        attention_kind=new_cfg["attention"],
        ffn_kind=new_cfg["ffn"],
        norm_kind=new_cfg["norm"],
        cross_layer_kind=new_cfg.get("cross_layer", "none"),
        n_layers_hint=inferred["n_layers_hint"],
    ).to(first_param_device(layer))

    # Warm-init: copy shape-compatible params from `layer` into `new_block` so
    # the mutation doesn't start from random init and lose on absolute loss
    # purely from a cold start. Only modifies `new_block`; MSG mask=0
    # byte-exact contract is preserved because `base=layer` is untouched.
    warm_init(layer, new_block)

    wrapped = MaskedBlock(base=layer, new=new_block)
    # Replace in-place inside the parent ModuleList.
    model.blocks[action.layer_idx] = wrapped
    return wrapped


# Backward-compatible aliases — older tests / unmigrated callers can still
# import these names; new code should use the public helpers from `_shape`.
_first_param_device = first_param_device
_infer_block_shape = infer_block_shape
