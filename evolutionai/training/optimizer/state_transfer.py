from __future__ import annotations

import torch
from torch.nn import Module, Parameter
from torch.optim import Optimizer

from evolutionai.core.interfaces.model import Network
from evolutionai.core.interfaces.optimizer import OptimizerStateTransfer
from evolutionai.core.types.descriptors import MutationHandle, MutationKind

# State keys to copy across a depth_add mutation. ONLY momentum / second-moment
# estimators are copied -- never a schedule-free ITERATE. Every key is copied under
# a shape guard, so a mismatched key (e.g. SFNorMuon's per-row ``v`` on a 2D Muon
# param) is safely skipped rather than corrupting the target.
#
# AdamW: ``exp_avg`` + ``exp_avg_sq`` (both tensors, same shape as param).
# NorMuon (2D path, the canonical case for Linear weights):
#   ``momentum_buffer`` -- shape == param.shape.
#   For 1D NorMuon params (biases / norms / embeddings) the optimizer
#   ALSO writes ``exp_avg_sq`` -- we copy it too because the 1D path
#   uses it as the second-moment estimator. Copying ``exp_avg_sq``
#   when the optimizer never wrote it (e.g. plain AdamW on a 1D
#   param) is a safe no-op: the source is None and we skip.
# SFNorMuon: ``m`` (momentum, param-shaped) + ``v`` (second moment; param-shaped on
#   the 1D fallback path, per-row on the 2D Muon path -> the shape guard copies it
#   only when it matches). We DELIBERATELY do NOT copy ``x``/``y``/``z`` (the
#   schedule-free iterates), ``s`` or ``step``: ``x``/``y``/``z`` ENCODE the source
#   param's weights, and SFNorMuon's ``eval_point``/``train_point`` copy
#   ``state["y"]``/``state["x"]`` straight into ``p.data`` -- seeding them into a
#   freshly zero-inited (function-preserving) block would overwrite its identity
#   weights with the previous block's before a single step. ``s``/``step`` are the
#   averaging schedule; a new param must start its own average at step 0.
_MOMENTUM_KEYS: tuple[str, ...] = (
    "momentum_buffer",
    "exp_avg",
    "exp_avg_sq",
    "m",
    "v",
)


def _trainable_params(m: Module) -> list[Parameter]:
    return [p for p in m.parameters() if p.requires_grad]


class CopyMomentumTransfer(OptimizerStateTransfer):
    def transfer(self, optim: Optimizer, net: Network, handle: MutationHandle) -> None:
        if handle.op != MutationKind.DEPTH_ADD:
            return
        prev_idx = handle.target_idx - 1
        if prev_idx < 0 or prev_idx >= len(net.blocks):
            return
        prev_block = net.blocks[prev_idx]
        prev_params = _trainable_params(prev_block)
        new_params = _trainable_params(handle.wrapped)
        n = min(len(prev_params), len(new_params))
        for i in range(n):
            prev_state = optim.state.get(prev_params[i])
            if not prev_state:
                continue
            target_state = optim.state.setdefault(new_params[i], {})
            for key in _MOMENTUM_KEYS:
                src = prev_state.get(key)
                if src is None:
                    continue
                if src.shape != new_params[i].shape:
                    continue
                target_state[key] = src.clone().detach()


# NOTE: ``ZeroWarmupTransfer`` lives in
# ``evolutionai.mutation.integration._state_transfer`` -- the canonical,
# single-source-of-truth home for the integration layer (plan section
# 3.8-B layer rule). It is intentionally NOT re-exported from this
# module; ``CopyMomentumTransfer`` stays here because it is a
# composition-root wiring candidate and the rest of the codebase
# imports it from the training layer. ``WidthRemapTransfer`` was
# removed in Phase 9.5b -- it was the optimizer-state hand-off for
# the ``width_grow`` mutation, which the operator stack removal
# also dropped.
