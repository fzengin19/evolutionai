"""Diagnostic: is differential's mid-noise underperformance under-training
or an inherent limit? Sweep steps + lambda_init at the noisy seq lengths.

lambda_init=0.0 starts as plain half-attention with a full-magnitude output
(no (1-lambda_init) shrink) and LEARNS the subtraction -- if that trains far
better than lambda_init=0.8, the 0.8 output-scale was crippling early
training in the tiny model, not a real differential weakness.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from evolutionai.model.axes.attention.differential import DifferentialAttention
from evolutionai.model.axes.attention.softmax import SoftmaxAttention
from evolutionai.model.axes.position.rope import RoPEPosition

import importlib.util
_spec = importlib.util.spec_from_file_location(
    "_rr", Path(__file__).resolve().parent / "run_retrieval.py"
)
_rr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_rr)
make_batch, VOCAB, Blk = _rr.make_batch, _rr.VOCAB, _rr.Blk
RESULTS = Path(__file__).resolve().parent.parent / "results"


class LM(nn.Module):
    def __init__(self, kind, lambda_init, dim=128, n_heads=2, head_dim=64, n_layers=2):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, dim)
        self.pos = RoPEPosition(dim, n_heads, head_dim)

        def attn():
            if kind == "softmax":
                return SoftmaxAttention(dim, n_heads, head_dim, qk_norm=True)
            return DifferentialAttention(
                dim, n_heads, head_dim, qk_norm=True, lambda_init=lambda_init
            )

        self.blocks = nn.ModuleList([Blk(dim, attn()) for _ in range(n_layers)])
        self.norm = nn.RMSNorm(dim)
        self.head = nn.Linear(dim, VOCAB, bias=False)

    def forward(self, x):
        h = self.embed(x)
        for b in self.blocks:
            h = b(h, self.pos)
        return self.head(self.norm(h))


def run(kind, lambda_init, seq_len, steps, device):
    torch.manual_seed(0)
    gen = torch.Generator(device=device).manual_seed(1234)
    model = LM(kind, lambda_init).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for _ in range(steps):
        x, tgt = make_batch(128, seq_len, gen, device)
        loss = F.cross_entropy(model(x)[:, -1, :], tgt)
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for _ in range(20):
            x, tgt = make_batch(128, seq_len, gen, device)
            correct += int((model(x)[:, -1, :].argmax(-1) == tgt).sum())
            total += tgt.numel()
    return correct / total


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = []
    configs = [
        ("softmax", 0.0, 3600),
        ("differential", 0.8, 3600),
        ("differential", 0.5, 3600),
        ("differential", 0.0, 3600),
    ]
    for seq_len in (128, 256):
        for kind, li, steps in configs:
            acc = run(kind, li, seq_len, steps, device)
            tag = kind if kind == "softmax" else f"diff(li={li})"
            print(f"seq {seq_len:4d}  {tag:14s} steps {steps}  acc {acc:.3f}")
            out.append({"seq_len": seq_len, "kind": kind, "lambda_init": li,
                        "steps": steps, "acc": acc})
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "diag.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote diag.json")


if __name__ == "__main__":
    main()
