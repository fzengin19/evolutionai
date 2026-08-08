"""Isolated cost measurement: causal step vs bidirectional (diffusion) step.

Wall-clock of a full arm is NOT a fair cost signal here -- the arms differ
in objective mix, so their step times differ for a reason we want measured
separately. Bidirectional SDPA does roughly twice the attention work of a
causal call (the causal fast path skips the masked half), so a dual arm at
alpha_AR = 1/8 pays a real, measurable premium that 256-GPU papers never
have to report.

Usage: python .../code/mode_cost.py [steps]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from dual_axis import set_attention_mode  # noqa: E402
from dual_objective_run import (  # noqa: E402
    BASE_VOCAB,
    MASK_ID,
    RunConfig,
    build_dual_mode_model,
)
from masked_diffusion import corrupt_for_diffusion, masked_diffusion_loss  # noqa: E402

OUT = HERE.parent / "results" / "mode_cost.json"


def _time_mode(net, cfg, device, *, bidirectional: bool, steps: int) -> dict:
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-4)
    generator = torch.Generator(device=device).manual_seed(11)
    tokens = torch.randint(
        0, BASE_VOCAB, (cfg.micro_batch, cfg.seq_len + 1), device=device
    )
    x, y = tokens[:, :-1], tokens[:, 1:]
    set_attention_mode(net, bidirectional=bidirectional)
    torch.cuda.reset_peak_memory_stats()

    for index in range(steps + 5):
        if index == 5:
            torch.cuda.synchronize()
            started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            if bidirectional:
                batch = corrupt_for_diffusion(
                    x, mask_id=MASK_ID, generator=generator, t_min=cfg.t_min
                )
                loss = masked_diffusion_loss(net(batch.inputs), y, batch)
            else:
                logits = net(x)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1)
                )
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    set_attention_mode(net, bidirectional=False)
    return {
        "mode": "diffusion_bidirectional" if bidirectional else "autoregressive_causal",
        "ms_per_micro_step": 1000.0 * elapsed / steps,
        "tokens_per_sec": cfg.micro_batch * cfg.seq_len * steps / elapsed,
        "peak_vram_mb": torch.cuda.max_memory_allocated() / 1024**2,
    }


def main() -> int:
    if not torch.cuda.is_available():
        print("CUDA required", file=sys.stderr)
        return 2
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    device = torch.device("cuda")
    cfg = RunConfig()
    net = build_dual_mode_model(cfg, seed=0).to(device)
    net.train()

    record = {
        "device": torch.cuda.get_device_name(0),
        "micro_batch": cfg.micro_batch,
        "seq_len": cfg.seq_len,
        "dim": cfg.dim,
        "layers": cfg.layers,
        "params_total": int(sum(p.numel() for p in net.parameters())),
        "modes": [
            _time_mode(net, cfg, device, bidirectional=False, steps=steps),
            _time_mode(net, cfg, device, bidirectional=True, steps=steps),
        ],
    }
    causal, diffusion = record["modes"]
    record["diffusion_over_causal_ms_ratio"] = (
        diffusion["ms_per_micro_step"] / causal["ms_per_micro_step"]
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
