#!/usr/bin/env python3
"""Decisive test: does torch.compile fusion cut the 52% elementwise traffic?

Compares eager vs torch.compile(net) at the SAME config, measuring tok/s.
Also isolates the activation-checkpoint recompute cost (ckpt on/off).
The fusion RATIO is what matters; absolute MB is chosen to fit.
"""
from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import time
import torch

from evolutionai.config.base_run import BASE_RUN_SPEC as SPEC
from evolutionai.orchestration.wiring import build_base_network
from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory
from evolutionai.training.losses import CrossEntropyLoss
from evolutionai.training.loop import forward_and_loss

DEV = "cuda"
SEQ = SPEC.seq_len
WARMUP = 6
MEASURE = 15


def build():
    torch.manual_seed(SPEC.torch_seed)
    net = build_base_network(SPEC).to(DEV)
    factory = SFNorMuonFactory()
    opt = factory.build(net, lr=float(SPEC.lr), new_params=None,
                        weight_decay=float(SPEC.weight_decay))
    return net, opt, CrossEntropyLoss()


def run(net, opt, loss_fn, mb, ckpt, label):
    x = torch.randint(0, SPEC.vocab_size, (mb, SEQ), device=DEV)
    y = torch.randint(0, SPEC.vocab_size, (mb, SEQ), device=DEV)

    def step():
        # replicate forward_and_loss perf_fast path but with explicit ckpt flag
        with torch.autocast(device_type=DEV, dtype=torch.bfloat16):
            hidden = net(x, return_hidden=True, checkpoint_blocks=ckpt)
            weight = net.lm_head.weight  # materialize under autocast -> bf16 (matches hidden)
        out = loss_fn(hidden.reshape(-1, hidden.size(-1)), y.reshape(-1), lm_head_weight=weight)
        loss = out.scalar_tensor
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return float(loss.detach())

    try:
        for _ in range(WARMUP):
            step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(MEASURE):
            step()
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / MEASURE
        peak = torch.cuda.max_memory_reserved() / 2**30
        tok_s = mb * SEQ / dt
        print(f"[{label}] mb={mb} ckpt={ckpt}  {dt*1e3:7.1f}ms  {tok_s:9,.0f} tok/s  peak={peak:.2f}GB")
        return tok_s
    except torch.cuda.OutOfMemoryError:
        print(f"[{label}] mb={mb} ckpt={ckpt}  OOM")
        return None
    finally:
        torch.cuda.reset_peak_memory_stats()


def main():
    torch.backends.cuda.matmul.allow_tf32 = True

    # Baseline eager at live config
    net, opt, lf = build()
    run(net, opt, lf, 138, True, "EAGER ckpt")
    del net, opt; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

    # Eager, NO ckpt (isolate recompute cost) at a MB that fits
    for mb in (138, 96, 64):
        net, opt, lf = build()
        r = run(net, opt, lf, mb, False, "EAGER no-ckpt")
        del net, opt; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        if r is not None:
            fit_mb = mb
            break
    else:
        fit_mb = 64

    # Eager vs compiled at fit_mb, ckpt OFF (clean fusion comparison)
    net, opt, lf = build()
    base = run(net, opt, lf, fit_mb, False, f"EAGER  no-ckpt @mb{fit_mb}")
    del net, opt; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

    net, opt, lf = build()
    net_c = torch.compile(net)
    comp = run(net_c, opt, lf, fit_mb, False, f"COMPILE no-ckpt @mb{fit_mb}")
    del net, net_c, opt; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

    # Compiled + ckpt at live mb (does compile lower peak enough / does HOP work?)
    net, opt, lf = build()
    net_c = torch.compile(net)
    run(net_c, opt, lf, 138, True, "COMPILE ckpt @mb138")

    if base and comp:
        print(f"\n>>> FUSION SPEEDUP (no-ckpt @mb{fit_mb}): {comp/base:.3f}x  ({100*(comp/base-1):+.1f}%)")


if __name__ == "__main__":
    main()
