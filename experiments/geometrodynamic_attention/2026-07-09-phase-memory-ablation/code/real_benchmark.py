"""Real-corpus micro-LM benchmark -- the PROMOTION GATE (self-contained, GPU).

Reads the project's actual token stream (data/data.bin, uint16, next-token = shift by
one -- the exact MemmapCorpus format) and trains each attention/memory arm on the SAME
deterministic batches at matched tokens. This is the claim-grade test: a mechanism is
interesting only if it improves real-corpus validation loss or loss slope at matched
tokens without unacceptable speed/VRAM cost. Synthetic wins (harness.py) never promote.

Nothing here imports evolutionai; the corpus is read read-only as a numpy memmap.

Fairness held fixed across arms (per seed):
  - identical train batch plan (same window start indices, same order) and a fixed
    held-out val batch plan from dev.bin;
  - same optimizer / lr / warmup / weight decay / grad clip;
  - same shared-trunk init (embed+pos+norms+shape-matching ffn bit-copied from the
    softmax reference); same token budget (NOT wall-clock);
  - param budget reported per arm + a capacity-matched softmax_wide control.

Usage:
  python real_benchmark.py --preflight                 # 1 seed, ~150 steps, timing
  python real_benchmark.py --seeds 42-44 --steps 2000  # claim-grade
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import variants as V
from stats import paired_bootstrap

REPO = Path(__file__).resolve().parents[4]
TRAIN_BIN = REPO / "data" / "data.bin"
DEV_BIN = REPO / "data" / "dev.bin"
RESULTS = Path(__file__).resolve().parent.parent / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VOCAB = 26112
AMP_DTYPE = torch.bfloat16

# First-pass "small but non-ridiculous" LM.
DIM = 256
N_BLOCKS = 3
NUM_HEADS = 8
HEAD_DIM = 32          # inner = 256
COMPLEX_DIM = 16       # -> ComplexPhase weight budget == softmax attention budget
MEM_SLOTS = 256
FFN_MULT = 4
SEQ_LEN = 256
BATCH = 32
TRAIN_REGION = 2_000_000_000   # sample train windows from the first 2B tokens (warm cache)

CONTROL_OF = {
    "complex_phase": "softmax",
    "hybrid_phase_bias": "softmax",
    "hopfield_m256": "softmax_wide",   # capacity-matched
}


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------
class RealCorpus:
    """Read-only uint16 token memmap; deterministic window sampling (next-token LM)."""

    def __init__(self, path: Path, seq_len: int, region: int | None = None):
        self.arr = np.memmap(path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        n = len(self.arr) if region is None else min(region, len(self.arr))
        self.max_start = n - seq_len - 1

    def plan(self, n_batches: int, batch: int, rng: np.random.Generator) -> np.ndarray:
        """A [n_batches, batch] array of window starts -- the shared batch plan."""
        return rng.integers(0, self.max_start, size=(n_batches, batch), dtype=np.int64)

    def batch(self, starts: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        L = self.seq_len
        # Gather windows (+1 for the shifted target); uint16 -> int64 on host.
        win = np.stack([np.asarray(self.arr[s:s + L + 1], dtype=np.int64) for s in starts])
        t = torch.from_numpy(win)
        x = t[:, :-1].contiguous().to(DEVICE, non_blocking=True)
        y = t[:, 1:].contiguous().to(DEVICE, non_blocking=True)
        return x, y


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class SinusoidalPositionalEmbedding(nn.Module):
    def __init__(self, dim, max_len):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float) * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class Block(nn.Module):
    def __init__(self, attn, dim, ffn_hidden):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = attn
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_hidden), nn.GELU(), nn.Linear(ffn_hidden, dim))

    def forward(self, x):
        x = x + self.attn(self.norm1(x), is_causal=True)
        x = x + self.ffn(self.norm2(x))
        return x


class RealLM(nn.Module):
    """Pre-norm decoder LM with tied embeddings. Blocks share one attention variant;
    Hopfield wraps only the LAST block's attention (a memory branch on one layer)."""

    def __init__(self, arm: str, ffn_hidden: int):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, DIM)
        self.pos = SinusoidalPositionalEmbedding(DIM, SEQ_LEN)
        blocks = []
        for i in range(N_BLOCKS):
            last = (i == N_BLOCKS - 1)
            blocks.append(Block(_attn_for(arm, last), DIM, ffn_hidden))
        self.blocks = nn.ModuleList(blocks)
        self.final_norm = nn.LayerNorm(DIM)
        self.lm_head = nn.Linear(DIM, VOCAB, bias=False)
        self.apply(_init_weights)                 # GPT-2 style: std 0.02 (init loss ~ln V)
        self.lm_head.weight = self.embed.weight   # tie AFTER init so both share one tensor

    def forward(self, x):
        h = self.pos(self.embed(x))
        for b in self.blocks:
            h = b(h)
        return self.lm_head(self.final_norm(h))

    def last_attn(self):
        return self.blocks[-1].attn

    def knob(self):
        # Hopfield: single gate on the last block. Attention variants (Hybrid) expose
        # alpha on every block -> report the mean across blocks so a knob that grows
        # only in later layers is not hidden.
        vals = [b.attn.knob_value() for b in self.blocks if hasattr(b.attn, "knob_value")]
        return float(sum(vals) / len(vals)) if vals else None


def _init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Embedding):
        nn.init.normal_(m.weight, mean=0.0, std=0.02)


def _attn_for(arm: str, last_block: bool):
    if arm in ("softmax", "softmax_wide"):
        return V.SoftmaxAttention(DIM, NUM_HEADS, HEAD_DIM, max_len=SEQ_LEN)
    if arm == "complex_phase":
        return V.ComplexPhaseAttention(DIM, NUM_HEADS, HEAD_DIM, COMPLEX_DIM, max_len=SEQ_LEN)
    if arm == "hybrid_phase_bias":
        return V.HybridPhaseBiasAttention(DIM, NUM_HEADS, HEAD_DIM, max_len=SEQ_LEN)
    if arm == "hopfield_m256":
        base = V.SoftmaxAttention(DIM, NUM_HEADS, HEAD_DIM, max_len=SEQ_LEN)
        return V.HopfieldMemoryBranch(base, DIM, MEM_SLOTS, steps=1) if last_block else base
    raise ValueError(arm)


def _attn_param_count(arm) -> int:
    return int(sum(p.numel() for p in _attn_for(arm, last_block=True).parameters()))


def _ffn_hidden(arm) -> int:
    base = FFN_MULT * DIM
    if arm != "softmax_wide":
        return base
    # Absorb the Hopfield overhead (memory + q_proj on one block) into FFN width,
    # spread across all N_BLOCKS so total params match hopfield_m256.
    extra = _attn_param_count("hopfield_m256") - _attn_param_count("softmax")
    delta = max(0, round(extra / (N_BLOCKS * (2 * DIM + 1))))
    return base + delta


def build_model(arm) -> RealLM:
    return RealLM(arm, _ffn_hidden(arm)).to(DEVICE)


def copy_trunk(dst: RealLM, ref_sd: dict):
    sd = dst.state_dict()
    for name, p in ref_sd.items():
        if "attn" in name or "logit_scale" in name:
            continue
        if name in sd and sd[name].shape == p.shape:
            sd[name].copy_(p)


def count_params(m) -> int:
    seen, tot = set(), 0
    for p in m.parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        tot += p.numel()
    return tot


# ---------------------------------------------------------------------------
# Train / eval
# ---------------------------------------------------------------------------
def lr_at(step, base_lr, warmup, total):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    return 0.1 * base_lr + 0.5 * (base_lr - 0.1 * base_lr) * (1 + math.cos(math.pi * prog))


@torch.no_grad()
def eval_val(model, corpus, val_plan):
    model.eval()
    tot, n = 0.0, 0
    for starts in val_plan:
        x, y = corpus.batch(starts)
        with torch.autocast(device_type="cuda", dtype=AMP_DTYPE):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, VOCAB).float(), y.view(-1))
        tot += loss.item()
        n += 1
    model.train()
    return tot / n


def train_arm(arm, train_corpus, val_corpus, train_plan, val_plan, *, steps, warmup,
              base_lr, wd, eval_every, ref_sd):
    model = build_model(arm)
    copy_trunk(model, ref_sd)
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=wd, betas=(0.9, 0.95))
    model.train()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    train_losses, evals = [], []
    nan_count = 0
    init_val = eval_val(model, val_corpus, val_plan)
    evals.append((0, init_val))

    t0 = time.perf_counter()
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, base_lr, warmup, steps)
        x, y = train_corpus.batch(train_plan[step])
        with torch.autocast(device_type="cuda", dtype=AMP_DTYPE):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, VOCAB).float(), y.view(-1))
        if not torch.isfinite(loss):
            nan_count += 1
            opt.zero_grad(set_to_none=True)
            train_losses.append(float("nan"))
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        train_losses.append(loss.item())
        if (step + 1) % eval_every == 0:
            evals.append((step + 1, eval_val(model, val_corpus, val_plan)))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    wall = time.perf_counter() - t0

    final_val = evals[-1][1]
    tokens_seen = steps * BATCH * SEQ_LEN
    tl = np.array(train_losses, dtype=np.float64)
    finite = tl[np.isfinite(tl)]
    q = max(1, len(tl) // 5)
    early = _slope(np.arange(q), tl[:q])
    late = _slope(np.arange(q), tl[-q:])
    auc = float(np.nanmean(tl)) if finite.size else float("nan")
    peak_vram = (torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else 0.0
    knob = model.knob()
    return {
        "arm": arm,
        "params_total": count_params(model),
        "attn_params": _attn_param_count(arm),
        "ffn_hidden": _ffn_hidden(arm),
        "tokens_seen": tokens_seen,
        "initial_val_loss": init_val,
        "final_val_loss": final_val,
        "val_loss_drop": init_val - final_val,
        "early_slope": early,
        "late_slope": late,
        "auc_train_loss": auc,
        "tokens_per_sec": tokens_seen / wall,
        "wall_sec": wall,
        "peak_vram_mb": peak_vram,
        "nan_inf_count": nan_count,
        "knob": knob,
        "val_curve": evals,
    }


def _slope(xs, ys):
    ys = np.asarray(ys, dtype=np.float64)
    m = np.isfinite(ys)
    if m.sum() < 2:
        return float("nan")
    return float(np.polyfit(np.asarray(xs)[m], ys[m], 1)[0])


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run(arms, seeds, *, steps, warmup, base_lr, wd, eval_every):
    train_corpus = RealCorpus(TRAIN_BIN, SEQ_LEN, region=TRAIN_REGION)
    val_corpus = RealCorpus(DEV_BIN, SEQ_LEN)
    per_seed = {a: [] for a in arms}

    # One-time CUDA/cuBLAS/cuDNN warmup so the first timed arm does not pay init cost.
    if torch.cuda.is_available():
        wm = build_model("softmax")
        wx, wy = train_corpus.batch(train_corpus.plan(1, BATCH, np.random.default_rng(0))[0])
        with torch.autocast(device_type="cuda", dtype=AMP_DTYPE):
            F.cross_entropy(wm(wx).view(-1, VOCAB).float(), wy.view(-1)).backward()
        torch.cuda.synchronize()
        del wm, wx, wy
        torch.cuda.empty_cache()

    for seed in seeds:
        print(f"\n=== seed {seed} ===", flush=True)
        rng = np.random.default_rng(seed)
        train_plan = train_corpus.plan(steps, BATCH, rng)           # shared across arms
        val_plan = val_corpus.plan(max(8, 4096 // BATCH), BATCH,
                                   np.random.default_rng(10_000 + seed))  # fixed held-out
        # Softmax reference init (CRN shared trunk), seeded identically per arm below.
        torch.manual_seed(seed)
        ref = build_model("softmax")
        ref_sd = {k: v.clone() for k, v in ref.state_dict().items()}
        del ref
        for arm in arms:
            torch.manual_seed(seed)          # identical seeded init pre-trunk-copy
            r = train_arm(arm, train_corpus, val_corpus, train_plan, val_plan,
                          steps=steps, warmup=warmup, base_lr=base_lr, wd=wd,
                          eval_every=eval_every, ref_sd=ref_sd)
            per_seed[arm].append(r)
            print(f"  {arm:18s} val {r['initial_val_loss']:.4f}->{r['final_val_loss']:.4f} "
                  f"(drop {r['val_loss_drop']:+.4f}) late_slope {r['late_slope']:.2e} "
                  f"{r['tokens_per_sec']:.0f} tok/s vram {r['peak_vram_mb']:.0f}MB "
                  f"nan {r['nan_inf_count']}"
                  + (f" knob {r['knob']:.4f}" if r['knob'] is not None else ""), flush=True)
    return _summ(arms, seeds, per_seed, steps)


def _agg(vals):
    a = np.array([v for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
    if a.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    return {"mean": float(a.mean()), "std": float(a.std()), "n": int(a.size)}


def _summ(arms, seeds, per_seed, steps):
    METRICS = ["final_val_loss", "val_loss_drop", "early_slope", "late_slope",
               "auc_train_loss", "initial_val_loss", "tokens_per_sec", "peak_vram_mb",
               "nan_inf_count", "knob", "params_total"]
    out = {"config": {"dim": DIM, "n_blocks": N_BLOCKS, "num_heads": NUM_HEADS,
                      "head_dim": HEAD_DIM, "complex_dim": COMPLEX_DIM, "mem_slots": MEM_SLOTS,
                      "seq_len": SEQ_LEN, "batch": BATCH, "steps": steps,
                      "tokens_seen": steps * BATCH * SEQ_LEN, "vocab": VOCAB,
                      "amp": "bfloat16", "train_region": TRAIN_REGION},
           "control_of": CONTROL_OF, "seeds": list(seeds),
           "per_arm": {}, "paired_vs_control": {}, "raw": per_seed}
    for a in arms:
        rows = per_seed[a]
        out["per_arm"][a] = {m: _agg([r.get(m) for r in rows]) for m in METRICS}
    # Paired: lower-is-better for losses/slopes/auc; higher-is-better for drop.
    lower_better = {"final_val_loss", "auc_train_loss", "late_slope", "early_slope",
                    "initial_val_loss"}
    for a in arms:
        ctrl = CONTROL_OF.get(a)
        if not ctrl:
            continue
        out["paired_vs_control"][a] = {"control": ctrl}
        for m in ("final_val_loss", "val_loss_drop", "late_slope", "auc_train_loss"):
            av = [r.get(m) for r in per_seed[a]]
            cv = [r.get(m) for r in per_seed[ctrl]]
            if len(av) != len(cv) or not av:
                continue
            sign = -1.0 if m in lower_better else 1.0   # positive delta == arm better
            deltas = [sign * (x - y) for x, y in zip(av, cv)
                      if x is not None and y is not None]
            pr = paired_bootstrap(deltas)
            out["paired_vs_control"][a][m] = {
                "mean_delta": pr.mean_delta, "ci_low": pr.ci_low, "ci_high": pr.ci_high,
                "p_value": pr.p_value, "n": pr.n, "excludes_zero": pr.excludes_zero,
                "verdict": ("arm_better" if pr.excludes_zero and pr.mean_delta > 0
                            else "control_better" if pr.excludes_zero else "tie")}
    return out


def parse_seeds(s):
    if "-" in s:
        lo, hi = s.split("-")
        return list(range(int(lo), int(hi) + 1))
    return [int(x) for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--seeds", default="42-44")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--arms", default="softmax,softmax_wide,complex_phase,"
                    "hybrid_phase_bias,hopfield_m256")
    ap.add_argument("--out", default="real_corpus_lm.json")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "GPU mandatory (RTX 5060 Ti)"
    assert TRAIN_BIN.exists() and DEV_BIN.exists(), f"corpus missing: {TRAIN_BIN}"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if args.preflight:
        seeds, steps, eval_every, out = [42], 150, 50, "real_preflight.json"
        warmup = 30
    else:
        seeds, steps, eval_every, out = (parse_seeds(args.seeds), args.steps,
                                         args.eval_every, args.out)
        warmup = args.warmup
    arms = args.arms.split(",")
    print(f"device={DEVICE} arms={arms} seeds={seeds} steps={steps} "
          f"tokens/arm={steps*BATCH*SEQ_LEN:,} lr={args.lr} wd={args.wd}", flush=True)
    print("attn params:", {a: _attn_param_count(a) for a in arms}, flush=True)

    t0 = time.perf_counter()
    res = run(arms, seeds, steps=steps, warmup=warmup, base_lr=args.lr, wd=args.wd,
              eval_every=eval_every)
    res["runtime_sec"] = time.perf_counter() - t0
    path = RESULTS / out
    with path.open("w") as fh:
        json.dump(res, fh, indent=2)
    print(f"\nwrote {path} ({res['runtime_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
