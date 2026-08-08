"""Real-corpus micro-LM benchmark for BP-refinement -- the PROMOTION GATE (GPU).

The current registered pass tests the mechanism at a less toy-like point:
~15M parameters, sequence length 1024, and document-internal windows only. Every
sample is drawn from a document with at least SEQ_LEN+1 tokens, so no training or
validation sequence crosses an EOS boundary. This is intentionally stricter than
plain memmap random windows: the 1024-token context must be one coherent segment.

Fairness rules:

  - identical per-seed train batch plan + fixed held-out val plans across arms;
  - same optimizer / lr / warmup / weight decay / grad clip / token budget;
  - shared-trunk init bit-copied from the softmax reference (the BP arm's attention
    field names MATCH softmax, so the copy makes it bit-identical at step 0);
  - capacity control: BP-adaptive-t4 can spend up to four extra AV-sized matmuls per
    block. softmax_wide is therefore FLOP-MATCHED to that worst case: the extra
    dense-matmul MACs per token are spent on FFN width instead.

Data conditions:

  - general: train windows sampled token-fairly from the long-document pool;
  - hard:    train windows sampled from the hardest-20% of the same long-document
    pool, scored by mean unigram surprisal. This is available for follow-up but is
    not the default verdict condition.

Both conditions evaluate on the SAME fixed long-document val plan plus a fixed hard
long-document val plan. End-of-run per-window val losses feed the difficulty
diagnostic; the lambda/gate knobs are recorded over time.

Claim-grade token budget: >= 50M tokens/arm (default 3750 x 16 x 1024 = 61.44M).

Usage:
  python real_benchmark.py --preflight                 # 1 seed, 150 steps
  python real_benchmark.py --seeds 42-44 --steps 3750  # claim-grade
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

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

# ~15M-param micro-LM (user decision 2026-07-09: "15 milyon bandinda, seq 1024").
DIM = 384
N_BLOCKS = 3
NUM_HEADS = 8
HEAD_DIM = 48          # inner = 384
FFN_MULT = 4
SEQ_LEN = 1024         # user decision 2026-07-09 (corpus supports doc-internal 1024)
BATCH = 16
MICRO_BATCH = 8        # grad-accum micro-batch: caps the CE-loss VRAM peak
                       # (seq1024 x vocab26k fp32 logits); effective batch stays 16
TRAIN_REGION = 2_000_000_000

# Document-aware sampling: data.bin appends EOS (</s>, id 2) after every document.
# LONG_FRAC of every batch comes from windows that sit ENTIRELY inside one document
# of length > SEQ_LEN (no boundary crossing) -- the honest long-context condition
# this corpus supports (docs>1024 hold ~38% of tokens; docs>4096 do not exist).
EOS_ID = 2
LONGDOC_POOL_TRAIN = 500_000
LONGDOC_POOL_VAL = 50_000

INNER = NUM_HEADS * HEAD_DIM
MAX_HOPS = 4
# FLOP-match: the ADAPTIVE arm's worst case is MAX_HOPS extra AV-sized matmuls per
# block (SEQ_LEN*INNER MACs each per token); the same MACs spent on FFN width =
# delta of MAX_HOPS*SEQ_LEN*INNER/(2*DIM). This over-controls the 1-hop t1 arm
# (wide gets MORE compute than t1) -- conservative in the controls' favor.
WIDE_DELTA = round(MAX_HOPS * SEQ_LEN * INNER / (2 * DIM))   # = 2048

MIN_TOKENS = 50_000_000
HARD_TOP_FRAC = 0.2
HARD_CANDIDATES_TRAIN = 300_000
HARD_CANDIDATES_VAL = 50_000

# Paired readouts (arm, reference), applied per data condition.
COMPARISONS = [
    ("bp_adaptive_t4", "softmax"),
    ("bp_adaptive_t4", "softmax_wide"),
    ("bp_adaptive_t4", "bp_refine_t1"),
    ("bp_refine_t1", "softmax"),
    ("bp_refine_t1", "softmax_wide"),
    ("softmax_wide", "softmax"),
]


# ---------------------------------------------------------------------------
# Corpus + hard-window pools
# ---------------------------------------------------------------------------
class RealCorpus:
    """Read-only uint16 token memmap; deterministic window sampling (next-token LM)."""

    def __init__(self, path: Path, seq_len: int, region: int | None = None):
        self.arr = np.memmap(path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        n = len(self.arr) if region is None else min(region, len(self.arr))
        self.max_start = n - seq_len - 1

    def plan(self, n_batches: int, batch: int, rng: np.random.Generator) -> np.ndarray:
        return rng.integers(0, self.max_start, size=(n_batches, batch), dtype=np.int64)

    def plan_from_pool(self, n_batches: int, batch: int, rng: np.random.Generator,
                       pool: np.ndarray) -> np.ndarray:
        if len(pool) == 0:
            raise ValueError("cannot sample from an empty window pool")
        return rng.choice(pool, size=(n_batches, batch), replace=True)

    def batch(self, starts: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        L = self.seq_len
        win = np.stack([np.asarray(self.arr[s:s + L + 1], dtype=np.int64) for s in starts])
        t = torch.from_numpy(win)
        x = t[:, :-1].contiguous().to(DEVICE, non_blocking=True)
        y = t[:, 1:].contiguous().to(DEVICE, non_blocking=True)
        return x, y


def _token_surprisal() -> np.ndarray:
    """Unigram -log p per token id, counted over the first 100M train tokens.
    Cheap, deterministic difficulty proxy: rare-token-heavy windows are hard."""
    arr = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    counts = np.zeros(VOCAB, dtype=np.int64)
    for off in range(0, 100_000_000, 10_000_000):
        counts += np.bincount(arr[off:off + 10_000_000], minlength=VOCAB)
    p = (counts + 1.0) / (counts.sum() + VOCAB)
    return (-np.log(p)).astype(np.float32)


def build_hard_pool(path: Path, seq_len: int, region: int | None, *, n_candidates: int,
                    rng_seed: int, surprisal: np.ndarray,
                    candidate_pool: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Deterministic hardest-HARD_TOP_FRAC window-start pool by mean unigram surprisal.

    When candidate_pool is provided, the hard pool is a subset of that pool. This
    keeps the hard readout document-internal instead of quietly returning to random
    boundary-crossing memmap windows.
    """
    arr = np.memmap(path, dtype=np.uint16, mode="r")
    n = len(arr) if region is None else min(region, len(arr))
    max_start = n - seq_len - 1
    rng = np.random.default_rng(rng_seed)
    if candidate_pool is None:
        starts = np.unique(rng.integers(0, max_start, size=n_candidates, dtype=np.int64))
    else:
        starts = np.unique(candidate_pool.astype(np.int64, copy=False))
        if len(starts) > n_candidates:
            starts = np.sort(rng.choice(starts, size=n_candidates, replace=False))
    scores = np.empty(len(starts), dtype=np.float32)
    offs = np.arange(seq_len)
    for i in range(0, len(starts), 20_000):
        chunk = starts[i:i + 20_000]
        toks = arr[chunk[:, None] + offs]
        scores[i:i + len(chunk)] = surprisal[toks].mean(axis=1)
    order = np.argsort(scores)
    k = max(1, int(len(starts) * HARD_TOP_FRAC))
    pool = starts[order[-k:]]
    info = {"candidates": int(len(starts)), "pool_size": int(k),
            "candidate_source": "longdoc_pool" if candidate_pool is not None else "random_windows",
            "mean_surprisal_all": float(scores.mean()),
            "mean_surprisal_pool": float(scores[order[-k:]].mean())}
    return pool, info


def _longdoc_cache_path(path: Path, seq_len: int, region: int | None, n_starts: int,
                        rng_seed: int) -> Path:
    region_tag = "all" if region is None else str(region)
    return RESULTS / (
        f"longdoc_pool_{path.stem}_seq{seq_len}_region{region_tag}"
        f"_n{n_starts}_seed{rng_seed}_eos{EOS_ID}.npz")


def build_longdoc_pool(path: Path, seq_len: int, region: int | None, *,
                       n_starts: int, rng_seed: int) -> tuple[np.ndarray, dict]:
    """Window starts fully INSIDE single documents longer than seq_len.

    data.bin layout: doc tokens ... EOS, doc tokens ... EOS, ...  A window needs
    seq_len+1 tokens (input + shifted target); start s is valid for the doc ending
    at EOS position p (doc start d) iff d <= s <= p - seq_len (the final target may
    be the doc's own EOS -- predicting end-of-doc is legitimate). Docs are sampled
    with probability proportional to their number of valid starts (token-fair)."""
    cache = _longdoc_cache_path(path, seq_len, region, n_starts, rng_seed)
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        pool = z["pool"].astype(np.int64, copy=False)
        info = json.loads(str(z["info"].item()))
        info["cache"] = str(cache)
        info["cache_hit"] = True
        return pool, info

    arr = np.memmap(path, dtype=np.uint16, mode="r")
    n = len(arr) if region is None else min(region, len(arr))
    pos_list = []
    for off in range(0, n, 100_000_000):
        c = np.asarray(arr[off:off + 100_000_000])
        pos_list.append(np.where(c == EOS_ID)[0].astype(np.int64) + off)
    pos = np.concatenate(pos_list)
    doc_start = np.concatenate(([0], pos[:-1] + 1))
    spans = pos - seq_len - doc_start + 1          # valid starts per doc
    keep = spans > 0
    doc_start, spans = doc_start[keep], spans[keep]
    if len(spans) == 0:
        raise ValueError(f"no documents longer than seq_len={seq_len} in {path}")
    rng = np.random.default_rng(rng_seed)
    probs = spans / spans.sum()
    docs = rng.choice(len(spans), size=n_starts, replace=True, p=probs)
    offs = (rng.random(n_starts) * spans[docs]).astype(np.int64)
    pool = doc_start[docs] + offs
    info = {"docs_gt_seq": int(keep.sum()), "total_docs": int(len(pos)),
            "valid_start_share": float(spans.sum() / n), "pool_size": int(n_starts),
            "seq_len": int(seq_len), "region": int(n), "eos_id": int(EOS_ID),
            "cache": str(cache), "cache_hit": False}
    np.savez_compressed(cache, pool=pool.astype(np.int64), info=json.dumps(info))
    return pool, info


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
    """Pre-norm decoder LM with tied embeddings; every block shares one attention arm."""

    def __init__(self, arm: str, ffn_hidden: int):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, DIM)
        self.pos = SinusoidalPositionalEmbedding(DIM, SEQ_LEN)
        self.blocks = nn.ModuleList(
            Block(_attn_for(arm), DIM, ffn_hidden) for _ in range(N_BLOCKS))
        self.final_norm = nn.LayerNorm(DIM)
        self.lm_head = nn.Linear(DIM, VOCAB, bias=False)
        self.apply(_init_weights)                 # GPT-2 style: std 0.02 (init loss ~ln V)
        self.lm_head.weight = self.embed.weight   # tie AFTER init so both share one tensor
        for m in self.modules():                  # re-zero knob gates the sweep clobbered
            if hasattr(m, "reset_knob_params"):
                m.reset_knob_params()

    def forward(self, x):
        h = self.pos(self.embed(x))
        for b in self.blocks:
            h = b(h)
        return self.lm_head(self.final_norm(h))

    def knob(self):
        vals = [b.attn.knob_value() for b in self.blocks if hasattr(b.attn, "knob_value")]
        return float(sum(vals) / len(vals)) if vals else None

    def refine_ratio(self):
        vals = [b.attn.last_refine_ratio for b in self.blocks
                if hasattr(b.attn, "last_refine_ratio")]
        return float(sum(vals) / len(vals)) if vals else None

    def attn_entropy(self):
        return float(sum(b.attn.last_entropy for b in self.blocks) / len(self.blocks))

    def hop_usage(self):
        rows = [b.attn.last_hop_usage for b in self.blocks
                if hasattr(b.attn, "last_hop_usage")]
        if not rows:
            return None
        return [round(float(sum(r[t] for r in rows) / len(rows)), 5)
                for t in range(len(rows[0]))]

    def gate_std(self):
        vals = [b.attn.last_gate_std for b in self.blocks
                if hasattr(b.attn, "last_gate_std")]
        return float(sum(vals) / len(vals)) if vals else None


def _init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Embedding):
        nn.init.normal_(m.weight, mean=0.0, std=0.02)


def _attn_for(arm: str):
    if arm in ("softmax", "softmax_wide"):
        return V.SoftmaxAttention(DIM, NUM_HEADS, HEAD_DIM, max_len=SEQ_LEN)
    if arm == "bp_refine_t1":
        return V.BPRefineAttention(DIM, NUM_HEADS, HEAD_DIM, max_len=SEQ_LEN,
                                   refine_steps=1)
    if arm == "bp_refine_t2":
        return V.BPRefineAttention(DIM, NUM_HEADS, HEAD_DIM, max_len=SEQ_LEN,
                                   refine_steps=2)
    if arm == "bp_adaptive_t4":
        return V.AdaptiveRefineAttention(DIM, NUM_HEADS, HEAD_DIM, max_len=SEQ_LEN,
                                         max_hops=MAX_HOPS)
    raise ValueError(arm)


def _attn_param_count(arm) -> int:
    return int(sum(p.numel() for p in _attn_for(arm).parameters()))


def _ffn_hidden(arm) -> int:
    base = FFN_MULT * DIM
    return base + WIDE_DELTA if arm == "softmax_wide" else base


def build_model(arm) -> RealLM:
    return RealLM(arm, _ffn_hidden(arm)).to(DEVICE)


def copy_trunk(dst: RealLM, ref_sd: dict):
    """Copy every name+shape match from the softmax reference. The BP arm's attention
    field names match SoftmaxAttention, so this aligns it bit-for-bit (lambda stays 0);
    softmax_wide's FFN shapes differ and keep their seeded init (same as the prior gate)."""
    sd = dst.state_dict()
    for name, p in ref_sd.items():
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


@torch.no_grad()
def eval_val_per_window(model, corpus, val_plan):
    """End-of-run per-window val loss [n_windows] -- feeds the difficulty-stratified
    diagnostic (does the mechanism's edge live in HARD windows?). Windows arrive in
    val_plan order, identical across arms, so index i is the same text everywhere."""
    model.eval()
    out = []
    for starts in val_plan:
        x, y = corpus.batch(starts)
        with torch.autocast(device_type="cuda", dtype=AMP_DTYPE):
            logits = model(x)
            l = F.cross_entropy(logits.view(-1, VOCAB).float(), y.view(-1),
                                reduction="none")
        out.append(l.view(x.shape[0], -1).mean(dim=1).float().cpu())
    model.train()
    return torch.cat(out)


def train_arm(arm, train_corpus, val_corpus, train_plan, val_plan, hard_val_plan, *,
              steps, warmup, base_lr, wd, eval_every, ref_sd):
    model = build_model(arm)
    copy_trunk(model, ref_sd)
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=wd, betas=(0.9, 0.95))
    model = torch.compile(model)
    model.train()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    train_losses, evals, knob_curve = [], [], []
    nan_count = 0
    # Un-timed compile warmup (grad graph) so tok/s reflects steady state; grads are
    # zeroed and opt.step is NOT called, so training itself is untouched.
    wx, wy = train_corpus.batch(train_plan[0][:MICRO_BATCH])
    with torch.autocast(device_type="cuda", dtype=AMP_DTYPE):
        F.cross_entropy(model(wx).view(-1, VOCAB).float(), wy.view(-1)).backward()
    opt.zero_grad(set_to_none=True)
    init_val = eval_val(model, val_corpus, val_plan)   # also compiles the eval graph
    evals.append((0, init_val))

    t0 = time.perf_counter()
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, base_lr, warmup, steps)
        starts = train_plan[step]
        opt.zero_grad(set_to_none=True)
        step_loss, bad = 0.0, False
        for mb in range(0, BATCH, MICRO_BATCH):     # grad accumulation
            x, y = train_corpus.batch(starts[mb:mb + MICRO_BATCH])
            with torch.autocast(device_type="cuda", dtype=AMP_DTYPE):
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, VOCAB).float(), y.view(-1))
            if not torch.isfinite(loss):
                bad = True
                break
            (loss * (MICRO_BATCH / BATCH)).backward()
            step_loss += loss.item() * (MICRO_BATCH / BATCH)
        if bad:
            nan_count += 1
            opt.zero_grad(set_to_none=True)
            train_losses.append(float("nan"))
            continue
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        train_losses.append(step_loss)
        if (step + 1) % eval_every == 0:
            evals.append((step + 1, eval_val(model, val_corpus, val_plan)))
            k = model.knob()
            if k is not None:
                knob_curve.append((step + 1, round(k, 5)))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    # AFTER the timed loop so throughput numbers stay comparable.
    per_window = eval_val_per_window(model, val_corpus, val_plan)
    hard_val = eval_val(model, val_corpus, hard_val_plan)

    tokens_seen = steps * BATCH * SEQ_LEN
    tl = np.array(train_losses, dtype=np.float64)
    finite = tl[np.isfinite(tl)]
    q = max(1, len(tl) // 5)
    early = _slope(np.arange(q), tl[:q])
    late = _slope(np.arange(q), tl[-q:])
    auc = float(np.nanmean(tl)) if finite.size else float("nan")
    peak_vram = (torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else 0.0
    return {
        "arm": arm,
        "params_total": count_params(model),
        "attn_params": _attn_param_count(arm),
        "ffn_hidden": _ffn_hidden(arm),
        "tokens_seen": tokens_seen,
        "initial_val_loss": init_val,
        "final_val_loss": evals[-1][1],
        "val_loss_drop": init_val - evals[-1][1],
        "hard_val_loss": hard_val,
        "early_slope": early,
        "late_slope": late,
        "auc_train_loss": auc,
        "tokens_per_sec": tokens_seen / wall,
        "wall_sec": wall,
        "peak_vram_mb": peak_vram,
        "nan_inf_count": nan_count,
        "knob": model.knob(),
        "refine_ratio": model.refine_ratio(),
        "hop_usage": model.hop_usage(),
        "gate_std": model.gate_std(),
        "attn_entropy": model.attn_entropy(),
        "val_curve": evals,
        "knob_curve": knob_curve,
        "per_window_val_loss": [round(float(v), 4) for v in per_window.tolist()],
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
def run(arms, seeds, conditions, *, steps, warmup, base_lr, wd, eval_every):
    train_corpus = RealCorpus(TRAIN_BIN, SEQ_LEN, region=TRAIN_REGION)
    val_corpus = RealCorpus(DEV_BIN, SEQ_LEN)

    print("building long-document pools + unigram surprisal table ...", flush=True)
    long_train_pool, long_train_info = build_longdoc_pool(
        TRAIN_BIN, SEQ_LEN, TRAIN_REGION, n_starts=LONGDOC_POOL_TRAIN, rng_seed=700)
    long_val_pool, long_val_info = build_longdoc_pool(
        DEV_BIN, SEQ_LEN, None, n_starts=LONGDOC_POOL_VAL, rng_seed=701)
    surprisal = _token_surprisal()
    hard_train_pool, hard_train_info = build_hard_pool(
        TRAIN_BIN, SEQ_LEN, TRAIN_REGION, n_candidates=HARD_CANDIDATES_TRAIN,
        rng_seed=777, surprisal=surprisal, candidate_pool=long_train_pool)
    hard_val_pool, hard_val_info = build_hard_pool(
        DEV_BIN, SEQ_LEN, None, n_candidates=HARD_CANDIDATES_VAL,
        rng_seed=778, surprisal=surprisal, candidate_pool=long_val_pool)
    print(f"  long train {long_train_info} | long val {long_val_info}", flush=True)
    print(f"  hard train {hard_train_info} | hard val {hard_val_info}", flush=True)

    n_val_batches = max(8, 2048 // BATCH)
    per_seed = {c: {a: [] for a in arms} for c in conditions}

    # One-time CUDA/cuBLAS warmup so the first timed arm does not pay init cost.
    if torch.cuda.is_available():
        wm = build_model("softmax")
        wx, wy = train_corpus.batch(
            train_corpus.plan_from_pool(
                1, MICRO_BATCH, np.random.default_rng(0), long_train_pool)[0])
        with torch.autocast(device_type="cuda", dtype=AMP_DTYPE):
            F.cross_entropy(wm(wx).view(-1, VOCAB).float(), wy.view(-1)).backward()
        torch.cuda.synchronize()
        del wm, wx, wy
        torch.cuda.empty_cache()

    for cond in conditions:
        for seed in seeds:
            print(f"\n=== condition {cond} / seed {seed} ===", flush=True)
            rng = np.random.default_rng(seed)
            if cond == "general":
                train_plan = train_corpus.plan_from_pool(steps, BATCH, rng, long_train_pool)
            else:
                train_plan = train_corpus.plan_from_pool(steps, BATCH, rng, hard_train_pool)
            val_plan = val_corpus.plan_from_pool(
                n_val_batches, BATCH, np.random.default_rng(10_000 + seed), long_val_pool)
            hard_val_plan = val_corpus.plan_from_pool(
                n_val_batches, BATCH, np.random.default_rng(20_000 + seed), hard_val_pool)
            torch.manual_seed(seed)
            ref = build_model("softmax")
            ref_sd = {k: v.clone() for k, v in ref.state_dict().items()}
            del ref
            for arm in arms:
                torch.manual_seed(seed)
                r = train_arm(arm, train_corpus, val_corpus, train_plan, val_plan,
                              hard_val_plan, steps=steps, warmup=warmup,
                              base_lr=base_lr, wd=wd, eval_every=eval_every,
                              ref_sd=ref_sd)
                per_seed[cond][arm].append(r)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print(f"  {arm:14s} val {r['initial_val_loss']:.4f}->{r['final_val_loss']:.4f} "
                      f"(drop {r['val_loss_drop']:+.4f}) hard_val {r['hard_val_loss']:.4f} "
                      f"{r['tokens_per_sec']:.0f} tok/s vram {r['peak_vram_mb']:.0f}MB "
                      f"nan {r['nan_inf_count']}"
                      + (f" knob {r['knob']:.4f}" if r['knob'] is not None else "")
                      + (f" ref_ratio {r['refine_ratio']:.4f}"
                         if r['refine_ratio'] is not None else ""), flush=True)
                # Crash insurance: persist after every completed arm.
                _atomic_json(RESULTS / "partial_progress.json", {
                    "done_through": [cond, seed, arm],
                    "config": _config_dict(steps),
                    "longdoc_pools": {"train": long_train_info, "val": long_val_info},
                    "hard_pools": {"train": hard_train_info, "val": hard_val_info},
                    "raw": per_seed,
                })
    out = {"config": _config_dict(steps),
           "longdoc_pools": {"train": long_train_info, "val": long_val_info},
           "hard_pools": {"train": hard_train_info, "val": hard_val_info},
           "comparisons": [list(c) for c in COMPARISONS], "seeds": list(seeds),
           "conditions": list(conditions),
           "per_condition": {}, "raw": per_seed}
    for cond in conditions:
        out["per_condition"][cond] = _summ(arms, per_seed[cond])
    return out


def _config_dict(steps: int) -> dict:
    return {"dim": DIM, "n_blocks": N_BLOCKS, "num_heads": NUM_HEADS,
            "head_dim": HEAD_DIM, "inner": INNER, "max_hops": MAX_HOPS,
            "wide_delta": WIDE_DELTA, "seq_len": SEQ_LEN, "batch": BATCH,
            "micro_batch": MICRO_BATCH, "grad_accum_steps": BATCH // MICRO_BATCH,
            "steps": steps, "tokens_seen": steps * BATCH * SEQ_LEN, "vocab": VOCAB,
            "amp": "bfloat16", "train_region": TRAIN_REGION,
            "sampling": "document_internal_long_docs_only",
            "eos_id": EOS_ID, "longdoc_pool_train": LONGDOC_POOL_TRAIN,
            "longdoc_pool_val": LONGDOC_POOL_VAL, "hard_top_frac": HARD_TOP_FRAC}


def _atomic_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as fh:
        json.dump(payload, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _agg(vals):
    a = np.array([v for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
    if a.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    return {"mean": float(a.mean()), "std": float(a.std()), "n": int(a.size)}


def _summ(arms, per_seed):
    METRICS = ["final_val_loss", "val_loss_drop", "hard_val_loss", "early_slope",
               "late_slope", "auc_train_loss", "initial_val_loss", "tokens_per_sec",
               "peak_vram_mb", "nan_inf_count", "knob", "refine_ratio", "attn_entropy",
               "params_total"]
    out = {"per_arm": {}, "paired": {}}
    for a in arms:
        rows = per_seed[a]
        out["per_arm"][a] = {m: _agg([r.get(m) for r in rows]) for m in METRICS}
    lower_better = {"final_val_loss", "hard_val_loss", "auc_train_loss", "late_slope",
                    "early_slope", "initial_val_loss"}
    for a, ref in COMPARISONS:
        if a not in per_seed or ref not in per_seed:
            continue
        key = f"{a}__vs__{ref}"
        out["paired"][key] = {"arm": a, "reference": ref}
        for m in ("final_val_loss", "hard_val_loss", "val_loss_drop", "late_slope",
                  "auc_train_loss"):
            av = [r.get(m) for r in per_seed[a]]
            cv = [r.get(m) for r in per_seed[ref]]
            if len(av) != len(cv) or not av:
                continue
            sign = -1.0 if m in lower_better else 1.0   # positive delta == arm better
            deltas = [sign * (x - y) for x, y in zip(av, cv)
                      if x is not None and y is not None]
            pr = paired_bootstrap(deltas)
            out["paired"][key][m] = {
                "mean_delta": pr.mean_delta, "ci_low": pr.ci_low, "ci_high": pr.ci_high,
                "p_value": pr.p_value, "n": pr.n, "excludes_zero": pr.excludes_zero,
                "verdict": ("arm_better" if pr.excludes_zero and pr.mean_delta > 0
                            else "reference_better" if pr.excludes_zero else "tie")}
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
    ap.add_argument("--steps", type=int, default=3750)   # x16x1024 = 61.44M tokens
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=375)
    ap.add_argument("--arms", default="softmax,softmax_wide,bp_refine_t1,bp_adaptive_t4")
    ap.add_argument("--conditions", default="general")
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
        assert steps * BATCH * SEQ_LEN >= MIN_TOKENS, \
            f"claim-grade run must spend >= {MIN_TOKENS:,} tokens/arm"
    arms = args.arms.split(",")
    conditions = args.conditions.split(",")
    print(f"device={DEVICE} arms={arms} conditions={conditions} seeds={seeds} "
          f"steps={steps} tokens/arm={steps*BATCH*SEQ_LEN:,} lr={args.lr} wd={args.wd}",
          flush=True)
    print("attn params:", {a: _attn_param_count(a) for a in arms},
          "ffn_hidden:", {a: _ffn_hidden(a) for a in arms}, flush=True)

    t0 = time.perf_counter()
    res = run(arms, seeds, conditions, steps=steps, warmup=warmup, base_lr=args.lr,
              wd=args.wd, eval_every=eval_every)
    res["runtime_sec"] = time.perf_counter() - t0
    path = RESULTS / out
    _atomic_json(path, res)
    print(f"\nwrote {path} ({res['runtime_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
