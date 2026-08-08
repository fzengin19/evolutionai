"""From-initialization co-adaptive macro-stage recurrence.

The wrapper reuses the production base modules as-is and adds only two smooth
continue gates. Unlike the saturated-checkpoint probes, the trunk and policy
are optimized together from step zero.
"""
# ruff: noqa: E402

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch import Tensor

PRIOR_CODE = Path(__file__).resolve().parents[2] / "2026-07-08-saturated-macro-stages" / "code"
if str(PRIOR_CODE) not in sys.path:
    sys.path.insert(0, str(PRIOR_CODE))

from staged_network import STAGE_SPANS, StagedRecurrentNetwork

MIGRATION_ID = "macro-stages-coadaptive-sigmoid-two-pass"
BASE_GATE_PROBABILITY = 0.10
INITIAL_EXPLORATION_FLOOR = 0.20
EXPLORATION_STEPS = 2_000
PENALTY_START_STEP = 2_000
PENALTY_FULL_STEP = 5_000
MAX_PONDER_LAMBDA = 0.001
HARD_CONTINUE_THRESHOLD = 0.50


class SmoothContinueGate(nn.Module):
    """Per-token continue probability with no dead-gradient region."""

    def __init__(self, dim: int, *, initial_probability: float) -> None:
        super().__init__()
        if not 0.0 < float(initial_probability) < 1.0:
            raise ValueError("initial_probability must be strictly inside (0, 1)")
        self.proj = nn.Linear(dim, 1)
        self.reset_parameters(initial_probability)

    def reset_parameters(self, probability: float) -> None:
        bias = math.log(float(probability) / (1.0 - float(probability)))
        with torch.no_grad():
            self.proj.weight.zero_()
            self.proj.bias.fill_(bias)

    def probability(self, x: Tensor) -> Tensor:
        return torch.sigmoid(self.proj(x))

    def forward(self, x: Tensor, exploration_floor: Tensor) -> Tensor:
        probability = self.probability(x)
        floor = exploration_floor.to(device=probability.device, dtype=probability.dtype)
        return floor + (1.0 - floor) * probability


class CoAdaptiveExitNetwork(StagedRecurrentNetwork):
    """Two-stage recurrent base whose exit policy co-trains with the trunk."""

    def __init__(self, net: nn.Module) -> None:
        super().__init__(net)
        dim = int(net.dim)
        self.gate_a = SmoothContinueGate(dim, initial_probability=BASE_GATE_PROBABILITY)
        self.gate_b = SmoothContinueGate(dim, initial_probability=BASE_GATE_PROBABILITY)
        self.mode = "soft"
        self.register_buffer("training_step", torch.zeros((), dtype=torch.long), persistent=True)
        self.register_buffer(
            "exploration_floor",
            torch.tensor(INITIAL_EXPLORATION_FLOOR, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "ponder_lambda",
            torch.zeros((), dtype=torch.float32),
            persistent=True,
        )

    @property
    def num_params(self) -> int:
        return int(sum(parameter.numel() for parameter in self.parameters()))

    @staticmethod
    def schedule_at(step: int) -> tuple[float, float]:
        bounded_step = max(0, int(step))
        exploration = INITIAL_EXPLORATION_FLOOR * max(
            0.0, 1.0 - bounded_step / float(EXPLORATION_STEPS)
        )
        if bounded_step <= PENALTY_START_STEP:
            penalty = 0.0
        elif bounded_step >= PENALTY_FULL_STEP:
            penalty = MAX_PONDER_LAMBDA
        else:
            fraction = (bounded_step - PENALTY_START_STEP) / float(
                PENALTY_FULL_STEP - PENALTY_START_STEP
            )
            penalty = MAX_PONDER_LAMBDA * fraction
        return exploration, penalty

    def set_training_step(self, step: int) -> None:
        exploration, penalty = self.schedule_at(step)
        self.training_step.fill_(max(0, int(step)))
        self.exploration_floor.fill_(exploration)
        self.ponder_lambda.fill_(penalty)

    def _run_stage_soft_two_pass(
        self,
        x: Tensor,
        prior: tuple,
        key: str,
        gate: SmoothContinueGate,
        checkpoint_blocks: bool,
    ) -> tuple[Tensor, tuple, Tensor]:
        start, end = STAGE_SPANS[key]
        prefix = prior
        first, first_inputs = self._stage_pass(x, prefix, start, end, checkpoint_blocks)
        continue_weight = gate(first, self.exploration_floor)
        second, second_inputs = self._stage_pass(first, prefix, start, end, checkpoint_blocks)
        output = first + continue_weight * (second - first)
        inputs = [
            first_input + continue_weight * (second_input - first_input)
            for first_input, second_input in zip(first_inputs, second_inputs)
        ]
        ponder = continue_weight.float().mean()
        if not torch.is_grad_enabled():
            probability = gate.probability(first).float()
            self.last_stage_stats[key] = {
                "path": "soft",
                "gate_mean": float(probability.mean()),
                "gate_std": float(probability.std()),
                "hard_continue_frac": float(
                    (probability.mean(dim=(1, 2)) > HARD_CONTINUE_THRESHOLD).float().mean()
                ),
                "effective_continue_mean": float(continue_weight.float().mean()),
                "expected_extra_passes": float(ponder),
            }
        return output, prefix + tuple(inputs), ponder

    def _run_stage_hard_two_pass(
        self,
        x: Tensor,
        prior: tuple,
        key: str,
        gate: SmoothContinueGate,
    ) -> tuple[Tensor, tuple]:
        start, end = STAGE_SPANS[key]
        prefix = prior
        first, first_inputs = self._stage_pass(x, prefix, start, end, False)
        probability = gate.probability(first)
        score = probability.float().mean(dim=(1, 2))
        alive = torch.nonzero(score > HARD_CONTINUE_THRESHOLD, as_tuple=False).flatten()
        output = first
        inputs = first_inputs
        if alive.numel() > 0:
            prefix_alive = tuple(item.index_select(0, alive) for item in prefix)
            first_alive = first.index_select(0, alive)
            second, second_inputs = self._stage_pass(first_alive, prefix_alive, start, end, False)
            weight = probability.index_select(0, alive)
            mixed = first_alive + weight * (second - first_alive)
            output = output.index_copy(0, alive, mixed)
            updated_inputs: list[Tensor] = []
            for first_input, second_input in zip(first_inputs, second_inputs):
                selected = first_input.index_select(0, alive)
                mixed_input = selected + weight * (second_input - selected)
                updated_inputs.append(first_input.index_copy(0, alive, mixed_input))
            inputs = updated_inputs
        self.last_stage_stats[key] = {
            "path": "hard",
            "gate_mean": float(probability.float().mean()),
            "gate_std": float(probability.float().std()),
            "hard_continue_frac": float(alive.numel() / max(int(x.shape[0]), 1)),
            "expected_extra_passes": float(alive.numel() / max(int(x.shape[0]), 1)),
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
        if self.mode == "hard":
            if self.training or torch.is_grad_enabled():
                raise RuntimeError("hard mode requires eval() and torch.no_grad()")
            x, prior = self._run_stage_hard_two_pass(x, prior, "stage_a", self.gate_a)
            x, prior = self._run_stage_hard_two_pass(x, prior, "stage_b", self.gate_b)
            self._pending_ponder = None
        else:
            x, prior, ponder_a = self._run_stage_soft_two_pass(
                x, prior, "stage_a", self.gate_a, checkpoint_blocks
            )
            x, prior, ponder_b = self._run_stage_soft_two_pass(
                x, prior, "stage_b", self.gate_b, checkpoint_blocks
            )
            self._pending_ponder = ponder_a + ponder_b
        x, prior = self._run_span(x, prior, 12, 16, checkpoint_blocks)
        x = net.final_transition(x)
        x = net.final_norm(x)
        if return_hidden:
            return x
        return net.lm_head(x)

    def telemetry_snapshot(self) -> dict:
        stages = {key: dict(self.last_stage_stats.get(key, {})) for key in ("stage_a", "stage_b")}
        return {
            "training_step": int(self.training_step),
            "exploration_floor": float(self.exploration_floor),
            "ponder_lambda": float(self.ponder_lambda),
            "stages": stages,
        }


def build_coadaptive_network(net: nn.Module) -> CoAdaptiveExitNetwork:
    """Add the two gates after the production fresh-build initialization."""
    return CoAdaptiveExitNetwork(net).to(next(net.parameters()).device)
