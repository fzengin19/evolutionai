#!/usr/bin/env python3
"""P2 -- VRAM and throughput along the ACTUAL growth path.

Council 20260730-152917-council-769 (K4) forbade interpolation: a learnable-gate
dock runs BOTH branches on every forward (masked_block.py:125-131), so the plain
masked dock's dormant-branch skip does not apply and cost cannot be extrapolated
between depths. Every depth is therefore measured directly.

For each k = 0..N_EVENTS legos docked on the 10-layer base, one real
forward + backward + optimizer step is run at the product micro-batch and
sequence length, and peak VRAM plus tokens/second are recorded. An OOM is a
RESULT, not a crash: it is recorded and the sweep continues.

Two things this answers that the plan currently guesses:
  * how many legos actually fit in 16 GB (the plan's "7" is a target, not a
    commitment);
  * the real tok/s, so RUN B's calendar is known before committing days.

    ~/.venvs/evolutionai-mamba/bin/python \
        experiments/lego_docking/2026-07-30-product-preflight/code/p2_vram_throughput.py
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from evolutionai.config.base_run import BASE_RUN_SPEC
from evolutionai.config.growth import resolve_lego_preset
from evolutionai.growth.lego_recipe import AlternatingLegoRecipe
from evolutionai.growth.trainable_window import apply_trainable_window
from evolutionai.model.lego.block import LegoBlockImpl
from evolutionai.model.lego.spec import build_lego_spec
from evolutionai.model.wrappers.identity_block import IdentityBlock
from evolutionai.model.wrappers.masked_block import MaskedBlock
from evolutionai.model.wrappers.masked_cross import MaskedCross
from evolutionai.orchestration import wiring
from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory


START_LAYERS = 10
N_EVENTS = 7
WARMUP_STEPS = 2
MIN_MICRO_BATCH = 8
TIMED_STEPS = 5
SEED = 20260730
RESULTS = Path(__file__).resolve().parents[1] / "results"


def _git_head() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


def _build_base():
    spec = dataclasses.replace(
        BASE_RUN_SPEC, n_layers=START_LAYERS, base_blocks=None,
        expected_param_count=-1,
    )
    return wiring.build_base_network(spec)


def _dock(net, preset_name: str):
    lego_spec = build_lego_spec(resolve_lego_preset(preset_name))
    lego = LegoBlockImpl(lego_spec, dim=int(net.dim), n_heads=int(net.n_heads),
                         head_dim=int(net.head_dim))
    wrapped = MaskedBlock(base=IdentityBlock(dim=int(net.dim)), new=lego,
                          learnable_gate=True)
    registry = net._registry
    cross = MaskedCross(base=registry.build_cross("none", dim=int(net.dim)),
                        new=registry.build_cross("none", dim=int(net.dim)))
    cross.set_mask(1.0)
    device = next(net.parameters()).device
    wrapped.to(device)
    cross.to(device)
    net.blocks.append(wrapped)
    net.cross_connections.append(cross)
    active = getattr(net, "_per_cross_kinds", ())
    net._per_cross_kinds = tuple(active) + ("none",)
    net._per_cross_base_kinds = tuple(
        getattr(net, "_per_cross_base_kinds", active)) + ("none",)
    net._per_cross_new_kinds = tuple(
        getattr(net, "_per_cross_new_kinds", active)) + ("none",)
    net._resync_cached_topology()
    return wrapped


def _step(net, optim, x, y) -> None:
    """One training step on the PRODUCTION precision path.

    First cut of this script ran in default fp32 and OOM'd at k=0, which was a
    harness artefact, not a model fact: production autocasts to bf16
    (``scripts/train_base.py:460`` ``amp_dtype="bf16"``) and uses a fused CE
    that never materialises the logits. Materialising fp32 logits here costs
    ``mb * seq * vocab * 4`` bytes -- at 128x256x26112 that is 3.4 GB for the
    cast alone, on top of the bf16 logits themselves.

    We autocast like production and skip the fp32 cast. We do NOT have the
    fused CE, so the logits ARE materialised: every number this script reports
    is therefore an UPPER BOUND on the real runner's memory.
    """
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = net(x)
        logits = out[0] if isinstance(out, tuple) else out
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1)
        )
    loss.backward()
    optim.step()
    optim.zero_grad(set_to_none=True)


def measure(k: int, device, mb: int, seq: int) -> dict:
    torch.manual_seed(SEED)
    net = _build_base().to(device)
    recipe = AlternatingLegoRecipe()
    for i in range(k):
        _dock(net, recipe.cycle[i % len(recipe.cycle)])
    net.train()

    window = int(BASE_RUN_SPEC.trainable_window_blocks)
    factory = SFNorMuonFactory()
    lr = float(BASE_RUN_SPEC.lr or 0.01)

    if k == 0:
        # Pre-first-commit: the window is INACTIVE, the whole net trains.
        optim = factory.build(net, lr)
        n_trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
        frozen_prefix = 0
    else:
        optim = factory.build(net, lr)
        apply_trainable_window(net, optim, window)
        n_trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
        frozen_prefix = max(0, len(net.blocks) - window)

    vocab = int(BASE_RUN_SPEC.vocab_size)

    # Micro-batch backoff. What the product run actually needs to know is not
    # "does mb=128 fit" but "what is the largest micro_batch that fits at this
    # depth" -- the fill-the-VRAM rule is a project mandate, and the answer
    # changes as legos are stacked.
    tried = []
    cur_mb = mb
    while True:
        g = torch.Generator(device=device).manual_seed(SEED)
        ids = torch.randint(0, vocab, (cur_mb, seq + 1), generator=g,
                            device=device)
        x, y = ids[:, :-1].contiguous(), ids[:, 1:].contiguous()
        torch.cuda.reset_peak_memory_stats()
        try:
            for _ in range(WARMUP_STEPS):
                _step(net, optim, x, y)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(TIMED_STEPS):
                _step(net, optim, x, y)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            break
        except torch.cuda.OutOfMemoryError:
            tried.append({"micro_batch": cur_mb, "status": "OOM"})
            optim.zero_grad(set_to_none=True)
            del x, y, ids
            torch.cuda.empty_cache()
            if cur_mb <= MIN_MICRO_BATCH:
                del net, optim
                torch.cuda.empty_cache()
                return {"events": k, "status": "OOM", "micro_batch": cur_mb,
                        "seq_len": seq, "backoff_trail": tried}
            cur_mb = max(MIN_MICRO_BATCH, cur_mb // 2)
    mb = cur_mb

    peak_alloc = torch.cuda.max_memory_allocated() / 2**30
    peak_res = torch.cuda.max_memory_reserved() / 2**30
    toks = mb * seq * TIMED_STEPS
    total_params = sum(p.numel() for p in net.parameters())

    del net, optim
    torch.cuda.empty_cache()
    return {
        "events": k,
        "status": "ok",
        "n_blocks": START_LAYERS + k,
        "total_params": total_params,
        "trainable_params": n_trainable,
        "trainable_fraction": n_trainable / total_params,
        "frozen_prefix_blocks": frozen_prefix,
        "peak_vram_alloc_gb": peak_alloc,
        "peak_vram_reserved_gb": peak_res,
        "tokens_per_s": toks / dt,
        "s_per_step": dt / TIMED_STEPS,
        "micro_batch": mb,
        "micro_batch_requested": int(BASE_RUN_SPEC.micro_batch),
        "backoff_trail": tried,
        "seq_len": seq,
    }


def main() -> int:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required (project rule: GPU-mandatory)")
    device = torch.device("cuda")
    mb = int(BASE_RUN_SPEC.micro_batch)
    seq = int(BASE_RUN_SPEC.seq_len)

    rows = []
    for k in range(N_EVENTS + 1):
        row = measure(k, device, mb, seq)
        rows.append(row)
        if row["status"] == "OOM":
            print(f"olay {k}: OOM (tepe {row['peak_vram_gb']:.2f} GB) -- durdu")
            break
        print(
            f"olay {k}  blok={row['n_blocks']:2d}  "
            f"param={row['total_params']:>11,}  "
            f"egitilebilir={row['trainable_fraction']*100:5.1f}%  "
            f"mb={row['micro_batch']:3d}  "
            f"VRAM={row['peak_vram_reserved_gb']:5.2f} GB  "
            f"{row['tokens_per_s']:>9,.0f} tok/s  "
            f"{row['s_per_step']:.3f} s/adim"
        )

    ok = [r for r in rows if r["status"] == "ok"]
    budget = int(BASE_RUN_SPEC.target_tokens or 0)
    calendar = None
    if ok and budget:
        slowest = min(r["tokens_per_s"] for r in ok)
        fastest = max(r["tokens_per_s"] for r in ok)
        calendar = {
            "target_tokens": budget,
            "hours_at_slowest": budget / slowest / 3600,
            "hours_at_fastest": budget / fastest / 3600,
        }

    report = {
        "git_head": _git_head(),
        "device": torch.cuda.get_device_name(0),
        "config": {
            "start_layers": START_LAYERS, "micro_batch": mb, "seq_len": seq,
            "trainable_window_blocks": int(BASE_RUN_SPEC.trainable_window_blocks),
            "warmup_steps": WARMUP_STEPS, "timed_steps": TIMED_STEPS,
        },
        "note_synthetic_tokens": (
            "Random token ids: VRAM and throughput do not depend on token VALUES."
        ),
        "note_window_semantics": (
            "trainable_window_blocks counts entries in net.blocks. One growth "
            "event appends ONE entry (a Lego holding TWO inner layers), so a "
            "window of 2 covers the newborn Lego AND the previous one -- it is "
            "NOT 'exactly the newborn pair'."
        ),
        "ladder": rows,
        "calendar_estimate": calendar,
        "max_events_fitting": max((r["events"] for r in ok), default=None),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "p2_vram_throughput.json"
    out.write_text(json.dumps(report, indent=2) + "\n")

    if calendar:
        print(f"\n{budget:,} token icin takvim: "
              f"{calendar['hours_at_slowest']:.1f} - "
              f"{calendar['hours_at_fastest']:.1f} saat "
              f"(en yavas/en hizli derinlik)")
    print(f"sigan en fazla olay: {report['max_events_fitting']}")
    print(f"artefakt: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
