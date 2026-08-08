"""Acceptance checks for the exact continuation checkpoint contract.

This is CPU-only. It deliberately exercises model, optimizer, scheduler,
sampler, loop RNG, process RNG, and integrity metadata. The production probe
runner is not touched until this round-trip is green.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from resumable_probe_checkpoint import (  # noqa: E402
    load_resumable_checkpoint,
    save_resumable_checkpoint,
)


class _Sampler:
    def __init__(self) -> None:
        self.state = {"base_seed": 17, "epoch": 3, "cursor": 11}

    def get_sampler_state(self) -> dict:
        return copy.deepcopy(self.state)

    def set_sampler_state(self, state: dict) -> None:
        self.state = copy.deepcopy(state)


class _Loop:
    def __init__(self) -> None:
        self.rng = np.random.default_rng(1)
        self.step = 0

    def set_rng_state(self, state: dict) -> None:
        self.rng.bit_generator.state = copy.deepcopy(state)

    def set_step_offset(self, step: int) -> None:
        self.step = int(step)


def _same_state(left, right) -> bool:
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        return torch.equal(left, right)
    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
        return np.array_equal(left, right)
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _same_state(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            _same_state(a, b) for a, b in zip(left, right)
        )
    return left == right


def main() -> int:
    torch.manual_seed(123)
    np.random.seed(123)
    model = torch.nn.Linear(4, 3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)
    sampler = _Sampler()
    loop_rng = np.random.default_rng(9)
    loop = _Loop()
    path = Path("/tmp/evolutionai-resumable-probe-checkpoint.pt")

    x = torch.randn(5, 4)
    loss = model(x).square().mean()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    scheduler.step()
    expected_model = copy.deepcopy(model.state_dict())
    expected_optimizer = copy.deepcopy(optimizer.state_dict())
    expected_scheduler = copy.deepcopy(scheduler.state_dict())
    expected_sampler = sampler.get_sampler_state()
    expected_loop_rng = copy.deepcopy(loop_rng.bit_generator.state)

    saved = save_resumable_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        sampler=sampler,
        loop_rng_state=expected_loop_rng,
        step=37,
        metadata={"candidate_id": "toy", "protocol_hash": "p" * 64},
    )
    assert saved["step"] == 37
    assert len(saved["integrity_sha256"]) == 64
    legacy_view = torch.load(path, map_location="cpu", weights_only=False)
    assert legacy_view["candidate_id"] == "toy"
    assert legacy_view["n_steps"] == 37
    assert isinstance(legacy_view["state_dict"], dict)

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(10.0)
    sampler.state = {"base_seed": 99, "epoch": 0, "cursor": 0}
    optimizer.param_groups[0]["lr"] = 0.9
    scheduler.last_epoch = 99

    loaded = load_resumable_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        sampler=sampler,
        loop=loop,
    )
    assert loaded["step"] == 37
    assert loaded["metadata"]["candidate_id"] == "toy"
    assert loaded["metadata"]["protocol_hash"] == "p" * 64
    assert all(torch.equal(model.state_dict()[k], v) for k, v in expected_model.items())
    assert _same_state(optimizer.state_dict(), expected_optimizer)
    assert _same_state(scheduler.state_dict(), expected_scheduler)
    assert sampler.get_sampler_state() == expected_sampler
    assert loaded["loop_rng_state"] == expected_loop_rng
    assert loop.step == 37
    assert _same_state(loop.rng.bit_generator.state, expected_loop_rng)

    print("accept_resumable_probe_checkpoint: GREEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
