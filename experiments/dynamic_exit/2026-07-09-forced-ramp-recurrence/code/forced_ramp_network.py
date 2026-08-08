"""Function-preserving forced two-pass macro-stage recurrence.

This follow-up deliberately removes the learned halting policy. It tests the
utility of one additional shared-weight pass before another dynamic policy is
designed. The loaded parent modules and optimizer-owned parameters are reused
without reconstruction.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch import Tensor

PRIOR_CODE = (
    Path(__file__).resolve().parents[2]
    / "2026-07-08-saturated-macro-stages"
    / "code"
)
if str(PRIOR_CODE) not in sys.path:
    sys.path.insert(0, str(PRIOR_CODE))

from staged_network import STAGE_SPANS, StagedRecurrentNetwork

MIGRATION_ID = "macro-stages-forced-two-pass-linear-ramp"
DEFAULT_RAMP_STEPS = 500


class ForcedRampRecurrentNetwork(StagedRecurrentNetwork):
    """Two-pass stage wrapper with a non-trainable linear activation ramp."""

    def __init__(self, net: nn.Module, *, ramp_steps: int) -> None:
        if int(ramp_steps) <= 0:
            raise ValueError(f"ramp_steps must be positive; got {ramp_steps}")
        super().__init__(net)

        # The follow-up has no learned gate and no hard-inference policy.
        del self.gate_a
        del self.gate_b
        del self.mode
        del self.last_window_gate
        self._pending_ponder = None

        self.ramp_steps = int(ramp_steps)
        self.register_buffer(
            "ramp_alpha",
            torch.zeros((), dtype=torch.float32),
            persistent=True,
        )

    def set_relative_step(self, relative_step: int) -> None:
        """Set alpha from completed optimizer steps after the parent."""
        step = max(0, int(relative_step))
        alpha = min(float(step) / float(self.ramp_steps), 1.0)
        self.ramp_alpha.fill_(alpha)

    def _run_stage_ramp(
        self,
        x: Tensor,
        prior: tuple,
        key: str,
        checkpoint_blocks: bool,
    ) -> tuple[Tensor, tuple]:
        start, end = STAGE_SPANS[key]
        prefix = prior
        first, first_inputs = self._stage_pass(
            x, prefix, start, end, checkpoint_blocks
        )
        second, second_inputs = self._stage_pass(
            first, prefix, start, end, checkpoint_blocks
        )

        alpha = self.ramp_alpha.to(device=first.device, dtype=first.dtype)
        output = first + alpha * (second - first)
        inputs = [
            first_input + alpha * (second_input - first_input)
            for first_input, second_input in zip(first_inputs, second_inputs)
        ]
        if not torch.is_grad_enabled():
            self.last_stage_stats[key] = {
                "path": "forced_ramp",
                "alpha": float(self.ramp_alpha),
                "total_passes_computed": 2,
            }
        return output, prefix + tuple(inputs)

    def forward(
        self,
        tokens: Tensor,
        targets: Tensor | None = None,
        return_hidden: bool = False,
        checkpoint_blocks: bool = False,
    ) -> Tensor:
        del targets
        net = self.net
        x = net.embed(tokens)
        prior: tuple = ()
        x, prior = self._run_span(x, prior, 0, 4, checkpoint_blocks)
        x, prior = self._run_stage_ramp(
            x, prior, "stage_a", checkpoint_blocks
        )
        x, prior = self._run_stage_ramp(
            x, prior, "stage_b", checkpoint_blocks
        )
        x, prior = self._run_span(x, prior, 12, 16, checkpoint_blocks)
        x = net.final_transition(x)
        x = net.final_norm(x)
        if return_hidden:
            return x
        return net.lm_head(x)


def migrate_to_forced_ramp(
    net: nn.Module,
    *,
    ramp_steps: int = DEFAULT_RAMP_STEPS,
) -> tuple[ForcedRampRecurrentNetwork, dict]:
    """Wrap a loaded parent network without adding trainable parameters."""
    before = int(sum(parameter.numel() for parameter in net.parameters()))
    module = ForcedRampRecurrentNetwork(net, ramp_steps=ramp_steps).to(
        next(net.parameters()).device
    )
    after = int(sum(parameter.numel() for parameter in module.parameters()))
    if after != before:
        raise RuntimeError(
            f"forced recurrence changed trainable capacity: {before} -> {after}"
        )
    return module, {
        "migration_id": MIGRATION_ID,
        "stage_spans": {key: list(value) for key, value in STAGE_SPANS.items()},
        "total_passes_per_recurrent_stage": 2,
        "ramp_steps": int(ramp_steps),
        "added_param_count": 0,
        "persistent_non_trainable_buffer_count": 1,
    }
