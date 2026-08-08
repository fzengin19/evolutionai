"""Phase-0 measurement gate for the optimizer-aware-probe plan.

Question this answers (on the real GPU, V=26112, perf_fast + bf16):
  1. Does optimizer state move the FITS/OOM verdict, or do activations
     dominate?  -> decides whether the accounting machinery is needed.
  2. How big is the per-family state delta (embedding_aware vs sf_normuon)?
  3. The peak-timing gap: state allocated AFTER backward (current probe)
     vs state RESIDENT during backward (steady-state) -> the under-measure
     the advisor predicted.

NOT a production module. Throwaway diagnostic; results go in ../findings.
"""

from __future__ import annotations

import argparse
import gc

import torch


def _bytes_gb(n: int) -> float:
    return n / (1024 ** 3)


def _state_bytes(optim) -> int:
    total = 0
    for st in optim.state.values():
        if isinstance(st, dict):
            for v in st.values():
                if torch.is_tensor(v):
                    total += v.numel() * v.element_size()
    return total


def _param_grad_bytes(net) -> tuple[int, int]:
    p_bytes = 0
    g_bytes = 0
    for p in net.parameters():
        p_bytes += p.numel() * p.element_size()
        if p.grad is not None:
            g_bytes += p.grad.numel() * p.grad.element_size()
    return p_bytes, g_bytes


def _build_net(dim: int, n_layers: int, vocab: int, seq_len: int, device: str):
    from evolutionai.core.types.kuark import AxisKind, KuarkConfig
    from evolutionai.model.builder import ModelBuilder

    cfg = KuarkConfig(
        position_kind=AxisKind.POSITION,
        attention_kind=AxisKind.ATTENTION,
        ffn_kind=AxisKind.FFN,
        norm_kind=AxisKind.NORM,
        cross_kind=AxisKind.CROSS,
        n_layers=n_layers,
        dim=dim,
        n_heads=max(1, dim // 64),
        head_dim=64,
        vocab_size=vocab,
        max_seq_len=seq_len,
    )
    net = ModelBuilder().build(cfg)
    return net.to(device)


def _make_optim(family: str, net):
    if family == "embedding_aware":
        from evolutionai.training.optimizer.embedding_aware_normuon import (
            EmbeddingAwareNormuonFactory,
        )
        embed = {id(net.embed.weight), id(net.lm_head.weight)}
        return EmbeddingAwareNormuonFactory(
            embed_params=embed, embed_policy="adam_route", embed_lr_mult=1.0,
        ).build(net, lr=0.0)
    if family == "sf_normuon":
        from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory
        return SFNorMuonFactory().build(net, lr=0.0)
    raise ValueError(family)


def _fwd_bwd(net, x, y, dtype, perf_fast):
    from evolutionai.training.loop import forward_and_loss
    from evolutionai.training.losses import CrossEntropyLoss

    out, _ = forward_and_loss(
        net, x, y,
        perf_fast=perf_fast,
        loss_fn=CrossEntropyLoss(),
        autocast_dtype=dtype,
        device="cuda",
    )
    out.scalar_tensor.backward()


def measure(family: str, *, dim, n_layers, vocab, seq_len, micro_batch,
            perf_fast, device="cuda"):
    dtype = torch.bfloat16
    net = _build_net(dim, n_layers, vocab, seq_len, device)
    net.train()
    x = torch.zeros((micro_batch, seq_len), dtype=torch.long, device=device)
    y = torch.zeros((micro_batch, seq_len), dtype=torch.long, device=device)

    # --- activation-era peak: fwd/bwd only, BEFORE any optimizer state ---
    net.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    with torch.enable_grad():
        _fwd_bwd(net, x, y, dtype, perf_fast)
    torch.cuda.synchronize(device)
    act_peak_alloc = torch.cuda.max_memory_allocated(device)
    act_peak_resv = torch.cuda.max_memory_reserved(device)
    p_bytes, g_bytes = _param_grad_bytes(net)

    # --- step 1: optimizer state materialized AFTER backward (current probe order) ---
    optim = _make_optim(family, net)
    optim.step()
    torch.cuda.synchronize(device)
    step1_peak_resv = torch.cuda.max_memory_reserved(device)
    step1_peak_alloc = torch.cuda.max_memory_allocated(device)
    state_bytes = _state_bytes(optim)

    # --- step 2: state now RESIDENT during the measured fwd/bwd (steady-state) ---
    net.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.enable_grad():
        _fwd_bwd(net, x, y, dtype, perf_fast)
    optim.step()
    torch.cuda.synchronize(device)
    resident_peak_resv = torch.cuda.max_memory_reserved(device)
    resident_peak_alloc = torch.cuda.max_memory_allocated(device)

    del optim, net, x, y
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "family": family,
        "micro_batch": micro_batch,
        "params_gb": _bytes_gb(p_bytes),
        "grads_gb": _bytes_gb(g_bytes),
        "state_gb": _bytes_gb(state_bytes),
        "act_peak_alloc_gb": _bytes_gb(act_peak_alloc),
        "act_peak_resv_gb": _bytes_gb(act_peak_resv),
        "step1_peak_resv_gb": _bytes_gb(step1_peak_resv),
        "step1_peak_alloc_gb": _bytes_gb(step1_peak_alloc),
        "resident_peak_resv_gb": _bytes_gb(resident_peak_resv),
        "resident_peak_alloc_gb": _bytes_gb(resident_peak_alloc),
        # timing gap: how much higher the steady-state peak is vs the
        # current probe's first-step peak.
        "timing_gap_resv_gb": _bytes_gb(resident_peak_resv - step1_peak_resv),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=320)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--vocab", type=int, default=26112)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--batches", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--perf-fast", action="store_true", default=True)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required for Phase-0 measurement")

    print(f"# device={torch.cuda.get_device_name(0)} "
          f"dim={args.dim} layers={args.layers} vocab={args.vocab} "
          f"seq_len={args.seq_len} perf_fast={args.perf_fast}")
    hdr = ("family micro_batch params_gb grads_gb state_gb act_peak_resv_gb "
           "step1_peak_resv_gb resident_peak_resv_gb timing_gap_resv_gb")
    print(hdr)
    for mb in args.batches:
        for fam in ("embedding_aware", "sf_normuon"):
            try:
                r = measure(
                    fam, dim=args.dim, n_layers=args.layers, vocab=args.vocab,
                    seq_len=args.seq_len, micro_batch=mb,
                    perf_fast=args.perf_fast,
                )
                print(f"{r['family']} {r['micro_batch']} "
                      f"{r['params_gb']:.3f} {r['grads_gb']:.3f} "
                      f"{r['state_gb']:.3f} {r['act_peak_resv_gb']:.3f} "
                      f"{r['step1_peak_resv_gb']:.3f} "
                      f"{r['resident_peak_resv_gb']:.3f} "
                      f"{r['timing_gap_resv_gb']:.3f}", flush=True)
            except torch.cuda.OutOfMemoryError:
                print(f"{fam} {mb} OOM", flush=True)
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
