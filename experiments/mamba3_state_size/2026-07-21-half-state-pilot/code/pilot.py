"""Mamba-3 half-state pilot: does d_state 64->32 keep quality (and is it
mamba3-specific)? See ../protocol.md. Read-only over the corpus; writes
results JSON next to itself. Runs alongside the data factory (small
footprint), CUDA mandatory."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from evolutionai.model.registry import AxisRegistry

ROOT = Path(__file__).resolve().parents[4]
RESULTS = Path(__file__).resolve().parents[1] / "results"

VOCAB = 26112
DIM, HEADS, HEAD_DIM, LAYERS = 192, 3, 64, 4
SEQ, BATCH, STEPS, WARMUP = 256, 32, 1500, 100
LR, WD, CLIP = 3e-4, 0.1, 1.0
VAL_BATCHES, EVAL_EVERY = 20, 300
ARMS = (("mamba2", 64), ("mamba2", 32), ("mamba3", 64), ("mamba3", 32))
SEEDS = (0, 1)
TRAIN_REGION = 200_000_000  # first 200M tokens of data.bin


class _Corpus:
    """Deterministic uint16 memmap windows (CRN: seeded start indices)."""

    def __init__(self, path: Path, region: int | None) -> None:
        raw = np.memmap(path, dtype=np.uint16, mode="r")
        n = len(raw) if region is None else min(region, len(raw))
        self.arr = np.array(raw[:n], dtype=np.uint16)
        self.max_start = n - SEQ - 1
        self._off = np.arange(SEQ + 1, dtype=np.int64)

    def batch(self, starts: np.ndarray, device: str):
        win = np.asarray(self.arr[starts[:, None] + self._off[None, :]], dtype=np.int64)
        t = torch.from_numpy(win).to(device)
        return t[:, :-1], t[:, 1:]


class _Block(nn.Module):
    def __init__(self, axis: nn.Module) -> None:
        super().__init__()
        self.axis = axis
        self.norm1 = nn.RMSNorm(DIM)
        self.norm2 = nn.RMSNorm(DIM)
        self.up = nn.Linear(DIM, 2 * 3 * DIM, bias=False)
        self.down = nn.Linear(3 * DIM, DIM, bias=False)

    def forward(self, x):
        x = x + self.axis(self.norm1(x), None)
        g, u = self.up(self.norm2(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(g) * u)


class _TinyLM(nn.Module):
    def __init__(self, kind: str, d_state: int) -> None:
        super().__init__()
        reg = AxisRegistry.default()
        self.embed = nn.Embedding(VOCAB, DIM)
        self.blocks = nn.ModuleList(
            _Block(
                reg.build_attention(
                    kind,
                    dim=DIM,
                    n_heads=HEADS,
                    head_dim=HEAD_DIM,
                    qk_norm=True,
                    d_state=d_state,
                )
            )
            for _ in range(LAYERS)
        )
        self.final_norm = nn.RMSNorm(DIM)

    def forward(self, tokens):
        x = self.embed(tokens)
        for blk in self.blocks:
            x = blk(x)
        return self.final_norm(x) @ self.embed.weight.t()  # tied head


def _val_loss(model, corpus, starts, device) -> float:
    model.eval()
    total = 0.0
    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16):
        for i in range(VAL_BATCHES):
            x, y = corpus.batch(starts[i], device)
            logits = model(x)
            total += F.cross_entropy(logits.float().flatten(0, 1), y.flatten()).item()
    model.train()
    return total / VAL_BATCHES


def run_arm(kind: str, d_state: int, seed: int, train: _Corpus, dev: _Corpus, device: str):
    torch.manual_seed(seed)
    model = _TinyLM(kind, d_state).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    data_rng = np.random.default_rng(1234 + seed)  # CRN: shared across arms
    val_rng = np.random.default_rng(999)
    val_starts = [val_rng.integers(0, dev.max_start, size=8) for _ in range(VAL_BATCHES)]
    curve = []
    for step in range(1, STEPS + 1):
        lr = LR * min(1.0, step / WARMUP)
        for group in opt.param_groups:
            group["lr"] = lr
        starts = data_rng.integers(0, train.max_start, size=BATCH)
        x, y = train.batch(starts, device)
        with torch.autocast(device, dtype=torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step()
        if not math.isfinite(loss.item()):
            raise RuntimeError(f"{kind}@{d_state} seed{seed}: non-finite loss at {step}")
        if step % EVAL_EVERY == 0 or step == STEPS:
            curve.append((step, _val_loss(model, dev, val_starts, device)))
            print(f"  {kind}@{d_state} seed{seed} step{step:5d} val={curve[-1][1]:.4f}", flush=True)
    del model, opt
    torch.cuda.empty_cache()
    return {"params": n_params, "curve": curve, "final_val": curve[-1][1]}


def main() -> int:
    assert torch.cuda.is_available(), "CUDA zorunlu (proje kurali)"
    device = "cuda"
    train = _Corpus(ROOT / "data" / "data.bin", TRAIN_REGION)
    dev = _Corpus(ROOT / "data" / "dev.bin", None)
    out: dict = {}
    for kind, d_state in ARMS:
        for seed in SEEDS:
            key = f"{kind}@{d_state}/seed{seed}"
            print(f"== {key}", flush=True)
            out[key] = run_arm(kind, d_state, seed, train, dev, device)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "pilot_results.json").write_text(json.dumps(out, indent=2))
    print("\n=== OZET (final val CE; dusuk iyi) ===")
    for kind, d_state in ARMS:
        vals = [out[f"{kind}@{d_state}/seed{s}"]["final_val"] for s in SEEDS]
        params = out[f"{kind}@{d_state}/seed{SEEDS[0]}"]["params"]
        print(
            f"{kind}@{d_state:2d}: {sum(vals) / len(vals):.4f} (tohumlar: "
            f"{', '.join(f'{v:.4f}' for v in vals)}; params {params:,})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
