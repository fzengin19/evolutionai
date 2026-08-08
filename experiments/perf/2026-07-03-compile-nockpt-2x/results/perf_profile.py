#!/usr/bin/env python3
"""Faithful kernel-level profile of ONE base-run train step (run stopped, GPU free).

Reproduces the EXACT live step: build_base_network(BASE_RUN_SPEC) + SFNorMuon
factory + forward_and_loss (perf_fast fused-CE + checkpoint_blocks recompute) +
backward + optimizer.step, at the live micro_batch. Reports:
  (1) steady-state tok/s (cross-check vs the run's recorded 45.2k)
  (2) coarse forward / backward / optimizer time split (CUDA events)
  (3) torch.profiler top CUDA kernels + a category rollup
Synthetic random-token batches: data-loading was already ruled out as the
bottleneck, so this isolates the compute/memory-traffic profile faithfully.
"""
from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import json
import time
from collections import defaultdict

import torch

from evolutionai.config.base_run import BASE_RUN_SPEC as SPEC
from evolutionai.orchestration.wiring import build_base_network
from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory
from evolutionai.training.losses import CrossEntropyLoss
from evolutionai.training.loop import forward_and_loss

DEV = "cuda"
MB = 138          # live autofit micro_batch (telemetry)
SEQ = SPEC.seq_len
WARMUP = 8
MEASURE = 20
OUT = os.path.join(os.path.dirname(__file__), "perf_profile_result.json")


def build():
    torch.manual_seed(SPEC.torch_seed)
    net = build_base_network(SPEC).to(DEV)
    factory = SFNorMuonFactory()
    opt = factory.build(net, lr=float(SPEC.lr), new_params=None,
                        weight_decay=float(SPEC.weight_decay))
    loss_fn = CrossEntropyLoss()
    return net, opt, loss_fn


def make_batch():
    x = torch.randint(0, SPEC.vocab_size, (MB, SEQ), device=DEV)
    y = torch.randint(0, SPEC.vocab_size, (MB, SEQ), device=DEV)
    return x, y


def one_step(net, opt, loss_fn, x, y, *, ev=None):
    """Exact live step. If ev given, records per-phase CUDA-event timings."""
    if ev is not None:
        ev["f0"].record()
    out, _ = forward_and_loss(net, x, y, perf_fast=True, loss_fn=loss_fn,
                              autocast_dtype=torch.bfloat16, device=DEV,
                              island_start_idx=-1)
    loss = out.scalar_tensor
    if ev is not None:
        ev["f1"].record()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    if ev is not None:
        ev["b1"].record()
    opt.step()
    if ev is not None:
        ev["o1"].record()
    return float(loss.detach())


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    net, opt, loss_fn = build()
    print(f"params={net.num_params:,}  MB={MB} seq={SEQ} tok/step={MB*SEQ:,}")

    x, y = make_batch()
    for _ in range(WARMUP):
        one_step(net, opt, loss_fn, x, y)
    torch.cuda.synchronize()

    # ---- (1) steady-state tok/s ----
    t0 = time.perf_counter()
    for _ in range(MEASURE):
        one_step(net, opt, loss_fn, x, y)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    sps = MEASURE / dt
    tok_s = sps * MB * SEQ
    peak_gb = torch.cuda.max_memory_reserved() / 2**30
    print(f"[SPEED] {sps:.4f} step/s  {tok_s:,.0f} tok/s  step={dt/MEASURE*1e3:.1f}ms  peak_reserved={peak_gb:.2f}GB")

    # ---- (2) coarse fwd/bwd/opt split (CUDA events) ----
    ev = {k: torch.cuda.Event(enable_timing=True) for k in ("f0", "f1", "b1", "o1")}
    fwd = bwd = optm = 0.0
    for _ in range(MEASURE):
        one_step(net, opt, loss_fn, x, y, ev=ev)
        torch.cuda.synchronize()
        fwd += ev["f0"].elapsed_time(ev["f1"])
        bwd += ev["f1"].elapsed_time(ev["b1"])
        optm += ev["b1"].elapsed_time(ev["o1"])
    tot = fwd + bwd + optm
    split = {
        "forward_ms": fwd / MEASURE, "backward_ms": bwd / MEASURE,
        "optimizer_ms": optm / MEASURE, "total_ms": tot / MEASURE,
        "forward_pct": 100 * fwd / tot, "backward_pct": 100 * bwd / tot,
        "optimizer_pct": 100 * optm / tot,
    }
    print(f"[SPLIT] fwd={split['forward_ms']:.1f}ms ({split['forward_pct']:.1f}%)  "
          f"bwd={split['backward_ms']:.1f}ms ({split['backward_pct']:.1f}%)  "
          f"opt={split['optimizer_ms']:.1f}ms ({split['optimizer_pct']:.1f}%)")

    # ---- (3) torch.profiler kernel rollup ----
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 record_shapes=False) as prof:
        for _ in range(5):
            one_step(net, opt, loss_fn, x, y)
        torch.cuda.synchronize()
    ka = prof.key_averages()
    rows = []
    for e in ka:
        cuda_us = getattr(e, "self_cuda_time_total", 0) or getattr(e, "self_device_time_total", 0)
        if cuda_us:
            rows.append((e.key, cuda_us))
    rows.sort(key=lambda r: -r[1])
    total_cuda = sum(r[1] for r in rows) or 1
    top = [{"kernel": k[:70], "cuda_ms_per5": v/1e3, "pct": 100*v/total_cuda} for k, v in rows[:30]]
    print("\n[TOP CUDA KERNELS] (self cuda time over 5 steps)")
    for r in top[:30]:
        print(f"  {r['pct']:5.1f}%  {r['cuda_ms_per5']:8.1f}ms  {r['kernel']}")

    # category rollup by substring
    cats = defaultdict(float)
    def cat(name):
        n = name.lower()
        if any(s in n for s in ("gemm", "matmul", "cutlass", "ampere", "sm90", "cublas", "gemv", "addmm")): return "matmul/GEMM"
        if any(s in n for s in ("softmax", "flash", "attention", "flex", "sdp")): return "attention"
        if any(s in n for s in ("scan", "ssd", "chunk", "mamba", "causal_conv", "selective")): return "mamba/ssd"
        if any(s in n for s in ("elementwise", "vectorized_elementwise", "add", "mul", "copy", "cast", "convert", "fill", "silu", "gelu", "sigmoid")): return "elementwise/pointwise"
        if any(s in n for s in ("norm", "rms", "layer_norm", "reduce", "welford", "sum", "mean", "var")): return "norm/reduce"
        if any(s in n for s in ("cross_entropy", "nll", "log_softmax", "liger")): return "cross_entropy"
        if any(s in n for s in ("newton", "orthog", "sign", "sqrt", "rsqrt", "foreach", "adam", "sgd", "lerp")): return "optimizer"
        return "other"
    for k, v in rows:
        cats[cat(k)] += v
    catlist = sorted(cats.items(), key=lambda r: -r[1])
    print("\n[CATEGORY ROLLUP]")
    for k, v in catlist:
        print(f"  {100*v/total_cuda:5.1f}%  {v/1e3:8.1f}ms  {k}")

    result = {
        "params": int(net.num_params), "micro_batch": MB, "seq_len": SEQ,
        "tok_per_step": MB * SEQ, "measured_step_s": dt / MEASURE,
        "steps_per_sec": sps, "tok_per_s": tok_s, "peak_reserved_gb": peak_gb,
        "recorded_run_tok_per_s": 45203,
        "phase_split": split,
        "top_kernels": top,
        "category_rollup": [{"cat": k, "pct": 100*v/total_cuda, "ms_per5": v/1e3} for k, v in catlist],
    }
    with open(OUT, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
