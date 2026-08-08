#!/usr/bin/env python3
"""One config per process (avoids cross-run fragmentation). argv: MODE MB CKPT
MODE in {eager, compile}."""
from __future__ import annotations
import os, sys
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import time, torch
from evolutionai.config.base_run import BASE_RUN_SPEC as SPEC
from evolutionai.orchestration.wiring import build_base_network
from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory
from evolutionai.training.losses import CrossEntropyLoss

MODE, MB, CKPT = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "1"
DEV, SEQ, WARMUP, MEASURE = "cuda", SPEC.seq_len, 6, 15
torch.backends.cuda.matmul.allow_tf32 = True
torch.manual_seed(SPEC.torch_seed)
net = build_base_network(SPEC).to(DEV)
opt = SFNorMuonFactory().build(net, lr=float(SPEC.lr), new_params=None, weight_decay=float(SPEC.weight_decay))
lf = CrossEntropyLoss()
fwd = torch.compile(net) if MODE == "compile" else net
x = torch.randint(0, SPEC.vocab_size, (MB, SEQ), device=DEV)
y = torch.randint(0, SPEC.vocab_size, (MB, SEQ), device=DEV)

def step():
    with torch.autocast(device_type=DEV, dtype=torch.bfloat16):
        hidden = fwd(x, return_hidden=True, checkpoint_blocks=CKPT)
        weight = net.lm_head.weight
    out = lf(hidden.reshape(-1, hidden.size(-1)), y.reshape(-1), lm_head_weight=weight)
    loss = out.scalar_tensor
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return float(loss.detach())

try:
    for _ in range(WARMUP): step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(MEASURE): step()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / MEASURE
    peak = torch.cuda.max_memory_reserved() / 2**30
    print(f"RESULT {MODE} mb={MB} ckpt={CKPT}  {dt*1e3:8.1f}ms  {MB*SEQ/dt:10,.0f} tok/s  peak={peak:.2f}GB")
except torch.cuda.OutOfMemoryError:
    print(f"RESULT {MODE} mb={MB} ckpt={CKPT}  OOM")
