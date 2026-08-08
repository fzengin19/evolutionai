#!/usr/bin/env python3
"""What does the model ACTUALLY weigh after N growth events?

`measure_depth_ladder.py` answers a different question than the plan needs.
It measures a *Genesis-patterned base* built at depth D. But a grown model is
NOT that: it is a 10-layer Genesis base plus N docked Legos, and a Lego is a
`MaskedBlock(IdentityBlock, LegoBlockImpl)` whose inner layers come from
`LEGO_PRESETS` (mamba/softmax + swiglu), not from the Genesis pattern.

So the plan's "24 layers = 81,499,815" is the weight of a 24-layer BASE, and
using it as the growth target silently assumes a docked Lego costs the same as
a Genesis block. This script measures the real thing by walking the SAME code
path the controller uses (`_append_lego`): LegoBlockImpl -> MaskedBlock with a
learnable gate -> MaskedCross.

    ~/.venvs/evolutionai-mamba/bin/python \
        experiments/lego_docking/2026-07-30-product-preflight/code/measure_grown_ladder.py
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
from pathlib import Path

import torch

from evolutionai.config.base_run import BASE_RUN_SPEC
from evolutionai.growth.lego_recipe import AlternatingLegoRecipe
from evolutionai.model.wrappers.identity_block import IdentityBlock
from evolutionai.model.lego.block import LegoBlockImpl
from evolutionai.model.wrappers.masked_block import MaskedBlock
from evolutionai.orchestration import wiring


START_LAYERS = 10
N_EVENTS = 7
RESULTS = Path(__file__).resolve().parents[1] / "results"


def _git_head() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


def main() -> int:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required (project rule: GPU-mandatory)")

    spec = dataclasses.replace(
        BASE_RUN_SPEC,
        n_layers=START_LAYERS,
        base_blocks=None,
        expected_param_count=-1,
    )
    net = wiring.build_base_network(spec)
    device = next(net.parameters()).device

    recipe = AlternatingLegoRecipe()
    rows = [{
        "event": 0,
        "preset": None,
        "n_blocks": len(net.blocks),
        "param_count": sum(p.numel() for p in net.parameters()),
    }]

    for ev in range(1, N_EVENTS + 1):
        lego_spec = recipe.preset_for_step(ev - 1)
        lego = LegoBlockImpl(
            lego_spec,
            dim=int(net.dim),
            n_heads=int(net.n_heads),
            head_dim=int(net.head_dim),
        )
        wrapped = MaskedBlock(
            base=IdentityBlock(dim=int(net.dim)),
            new=lego,
            learnable_gate=True,
        )
        wrapped.to(device)
        net.blocks.append(wrapped)
        rows.append({
            "event": ev,
            "preset": getattr(lego_spec, "name", str(lego_spec)),
            "inner_layers": len(getattr(lego_spec, "layers", ())),
            "n_blocks": len(net.blocks),
            "lego_params": sum(p.numel() for p in wrapped.parameters()),
            "param_count": sum(p.numel() for p in net.parameters()),
        })

    artifact = {
        "purpose": "real param ladder along ACTUAL growth events (not a same-depth base)",
        "git_head": _git_head(),
        "device": torch.cuda.get_device_name(0),
        "start_layers": START_LAYERS,
        "recipe_cycle": list(recipe.cycle),
        "gate_init_note": (
            "MaskedBlock(learnable_gate=True) commits the gate at gate_init=1e-4 -- "
            "function-preserving BY TOLERANCE, not byte-exact. See "
            "evolutionai/model/wrappers/masked_block.py:92,125-129."
        ),
        "ladder": rows,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "grown_param_ladder.json"
    out.write_text(json.dumps(artifact, indent=2) + "\n")

    for r in rows:
        lego = f"  +{r['lego_params']:>9,} ({r['preset']})" if r["event"] else ""
        print(f"olay {r['event']}  blok={r['n_blocks']:2d}  "
              f"toplam={r['param_count']:>12,}{lego}")
    print(f"\nartefakt: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
