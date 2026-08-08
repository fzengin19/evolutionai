"""W1 binding gate: differential vs softmax on associative recall with noise.

Trains a tiny 2-layer LM whose only difference between arms is the attention
axis (real SoftmaxAttention vs real DifferentialAttention). The task is
key->value recall out of a context padded with irrelevant filler tokens;
more filler = more attention noise = where differential should pull ahead.

CRN: identical seed, task stream, model init order, optimizer, and step
budget across arms. Accuracy is measured only at the retrieval position.

Run (GPU, mamba venv):
    ~/.venvs/evolutionai-mamba/bin/python \
        experiments/differential_validation/2026-07-05-noise-cancellation/code/run_retrieval.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from evolutionai.model.axes.attention.differential import DifferentialAttention
from evolutionai.model.axes.attention.softmax import SoftmaxAttention
from evolutionai.model.axes.position.rope import RoPEPosition

RESULTS = Path(__file__).resolve().parent.parent / "results"

# -- task vocab layout -------------------------------------------------------
QUERY = 0
N_KEYS = 16
N_VALS = 16
N_FILLER = 64
KEY0, VAL0, FIL0 = 1, 1 + N_KEYS, 1 + N_KEYS + N_VALS
VOCAB = FIL0 + N_FILLER
N_FACTS = 4  # distinct (key,value) facts planted per sequence


def make_batch(batch: int, seq_len: int, gen: torch.Generator, device) -> tuple:
    """Return (x, target_pos, target_id). Context = N_FACTS (key,value) pairs
    at random slots + filler everywhere else; tail = [QUERY, key_j]; the
    next-token target at the last position is value_j."""
    x = torch.randint(FIL0, VOCAB, (batch, seq_len), generator=gen, device=device)
    tgt = torch.zeros(batch, dtype=torch.long, device=device)
    ctx = seq_len - 2
    for b in range(batch):
        keys = (KEY0 + torch.randperm(N_KEYS, generator=gen, device=device)[:N_FACTS])
        vals = (VAL0 + torch.randint(0, N_VALS, (N_FACTS,), generator=gen, device=device))
        # place each fact as adjacent (key, value) at random non-tail slots
        slots = torch.randperm(ctx - 1, generator=gen, device=device)[:N_FACTS]
        for i in range(N_FACTS):
            p = int(slots[i])
            x[b, p] = keys[i]
            x[b, p + 1] = vals[i]
        j = int(torch.randint(0, N_FACTS, (1,), generator=gen, device=device))
        x[b, -2] = QUERY
        x[b, -1] = keys[j]
        tgt[b] = vals[j]
    return x, tgt


# -- tiny model --------------------------------------------------------------
class Blk(nn.Module):
    def __init__(self, dim, attn):
        super().__init__()
        self.n1, self.n2 = nn.RMSNorm(dim), nn.RMSNorm(dim)
        self.attn = attn
        self.w1 = nn.Linear(dim, 2 * dim, bias=False)
        self.w2 = nn.Linear(dim, 2 * dim, bias=False)
        self.w3 = nn.Linear(2 * dim, dim, bias=False)

    def forward(self, x, pos):
        x = x + self.attn(self.n1(x), pos)
        h = self.n2(x)
        x = x + self.w3(F.silu(self.w1(h)) * self.w2(h))
        return x


class TinyLM(nn.Module):
    def __init__(self, kind, dim=128, n_heads=2, head_dim=64, n_layers=2):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, dim)
        self.pos = RoPEPosition(dim, n_heads, head_dim)

        def attn():
            if kind == "softmax":
                return SoftmaxAttention(dim, n_heads, head_dim, qk_norm=True)
            return DifferentialAttention(dim, n_heads, head_dim, qk_norm=True, lambda_init=0.8)

        self.blocks = nn.ModuleList([Blk(dim, attn()) for _ in range(n_layers)])
        self.norm = nn.RMSNorm(dim)
        self.head = nn.Linear(dim, VOCAB, bias=False)

    def forward(self, x):
        h = self.embed(x)
        for b in self.blocks:
            h = b(h, self.pos)
        return self.head(self.norm(h))


def run_arm(kind: str, seq_len: int, steps: int, device: str) -> dict:
    torch.manual_seed(0)
    gen = torch.Generator(device=device).manual_seed(1234)
    model = TinyLM(kind).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    losses, saw_bad = [], False
    for _ in range(steps):
        x, tgt = make_batch(128, seq_len, gen, device)
        logits = model(x)[:, -1, :]  # predict value at the query position
        loss = F.cross_entropy(logits, tgt)
        if not torch.isfinite(loss):
            saw_bad = True
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    # eval accuracy on fresh batches
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for _ in range(20):
            x, tgt = make_batch(128, seq_len, gen, device)
            pred = model(x)[:, -1, :].argmax(-1)
            correct += int((pred == tgt).sum())
            total += tgt.numel()
    return {
        "kind": kind,
        "seq_len": seq_len,
        "acc": correct / total,
        "final_loss": losses[-1] if losses else None,
        "max_loss_after_warmup": max(losses[50:]) if len(losses) > 50 else None,
        "nan_or_inf": saw_bad,
        "loss_trace": [round(v, 4) for v in losses[:: max(1, steps // 40)]],
    }


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    steps = 1200
    out = {"device": device, "steps": steps, "vocab": VOCAB, "n_facts": N_FACTS, "runs": []}
    # sweep noise via context length: longer context = more filler = more noise
    for seq_len in (64, 128, 256):
        for kind in ("softmax", "differential"):
            r = run_arm(kind, seq_len, steps, device)
            out["runs"].append(r)
            print(f"seq {seq_len:4d}  {kind:12s}  acc {r['acc']:.3f}  "
                  f"loss {r['final_loss']}  nan={r['nan_or_inf']}")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "retrieval.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nwrote {RESULTS / 'retrieval.json'}")


if __name__ == "__main__":
    main()
