"""Acceptance gates for the forced-ramp recurrence follow-up."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
PRIOR_CODE = (
    HERE.parents[1] / "2026-07-08-saturated-macro-stages" / "code"
)
if str(PRIOR_CODE) not in sys.path:
    sys.path.insert(0, str(PRIOR_CODE))

import continue_runner as base

from forced_ramp_network import migrate_to_forced_ramp


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to load and verify the parent model")

    built = base.build_arm("continue_control")
    parent = built["net"]
    parent.eval()
    parameter_count = sum(parameter.numel() for parameter in parent.parameters())
    module, report = migrate_to_forced_ramp(parent, ramp_steps=500)
    module.eval()

    _assert(report["added_param_count"] == 0, "trainable capacity changed")
    _assert(
        sum(parameter.numel() for parameter in module.parameters())
        == parameter_count,
        "wrapped parameter count differs from parent",
    )

    tokens = torch.randint(
        0,
        int(built["spec"].vocab_size),
        (2, int(built["extra"]["batch_plan"]["seq_len"])),
        device="cuda",
    )
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        parent_logits = parent(tokens)
        migrated_logits = module(tokens)
    _assert(
        torch.equal(parent_logits, migrated_logits),
        "alpha=0 migration is not bit-identical",
    )
    print("gate 1/5: alpha=0 parity GREEN")

    module.set_relative_step(250)
    _assert(abs(float(module.ramp_alpha) - 0.5) < 1e-7, "mid-ramp is wrong")
    module.set_relative_step(500)
    _assert(float(module.ramp_alpha) == 1.0, "ramp did not reach one")
    module.set_relative_step(800)
    _assert(float(module.ramp_alpha) == 1.0, "ramp exceeded one")
    print("gate 2/5: ramp schedule GREEN")

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        recurrent_logits = module(tokens)
    _assert(
        not torch.equal(parent_logits, recurrent_logits),
        "fully active recurrence has no observable effect",
    )
    print("gate 3/5: active recurrence GREEN")

    optimizer_ids = {
        id(parameter)
        for group in built["optimizer"].param_groups
        for parameter in group["params"]
    }
    module_ids = {id(parameter) for parameter in module.parameters()}
    _assert(optimizer_ids == module_ids, "optimizer ownership changed")
    print("gate 4/5: optimizer ownership GREEN")

    state = {
        key: value.detach().clone()
        for key, value in module.state_dict().items()
    }
    _assert("ramp_alpha" in state, "alpha is absent from checkpoints")
    module.set_relative_step(0)
    module.load_state_dict(state)
    _assert(float(module.ramp_alpha) == 1.0, "alpha checkpoint round-trip failed")
    print("gate 5/5: checkpoint round-trip GREEN")


if __name__ == "__main__":
    main()
