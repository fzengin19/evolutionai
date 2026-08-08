"""Phase-memory ablation harness -- SYNTHETIC PRE-FLIGHT ONLY (self-contained, GPU).

>>> These synthetic tasks are PRE-FLIGHT sanity checks, NOT a promotion gate. <<<
They catch broken mechanisms (non-finite, catastrophic collapse, dead knobs, unfair
params) cheaply. They do NOT decide whether a mechanism helps EvolutionAI language
modeling -- that decision belongs to the real-corpus micro-LM in `real_benchmark.py`
(reads the actual data/data.bin token stream). A synthetic win alone never promotes.

Builds param-reported arms, trains them under CRN seed discipline on the synthetic
suite, and emits paired bootstrap differences vs the matched control plus knob-growth
and phase diagnostics. Nothing here imports evolutionai.

Usage:
  python harness.py --preflight              # 2 seeds, few epochs, correctness/timing
  python harness.py --seeds 42-56            # full claim-grade run
  python harness.py --arms softmax,hopfield_m256 --tasks induction
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import variants as V
from stats import paired_bootstrap
from tasks import BracketNestingDataset, InductionDataset, TinyLMDataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS = Path(__file__).resolve().parent.parent / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

DIM = 128
NUM_HEADS = 8
HEAD_DIM = 16
COMPLEX_DIM = 8          # C=8 -> ComplexPhase attention params == 65,536 (softmax budget)
MEM_SLOTS = 256          # param-fair Hopfield lead
FFN_MULT_BASE = 4        # softmax FFN hidden = 4*dim

# The control each mechanism arm is compared against (paired).
CONTROL_OF = {
    "complex_phase": "softmax",
    "complex_linear_ctrl": "softmax",
    "hybrid_phase_bias": "softmax",
    "hopfield_m256": "softmax_wide",   # capacity-matched (wider FFN, equal total params)
}


# ---------------------------------------------------------------------------
# Model wrappers
# ---------------------------------------------------------------------------
class SinusoidalPositionalEmbedding(nn.Module):
    def __init__(self, dim: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float) * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class MiniTransformerBlock(nn.Module):
    def __init__(self, attn: nn.Module, dim: int, ffn_hidden: int, use_pos: bool, max_len: int):
        super().__init__()
        self.attn = attn
        self.use_pos = use_pos
        if use_pos:
            self.pos_emb = SinusoidalPositionalEmbedding(dim, max_len)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_hidden), nn.GELU(), nn.Linear(ffn_hidden, dim))
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x, is_causal: bool = True):
        if self.use_pos:
            x = self.pos_emb(x)
        x = x + self.attn(self.norm1(x), is_causal=is_causal)
        x = x + self.ffn(self.norm2(x))
        return x


class SequenceClassifier(nn.Module):
    def __init__(self, block, dim, vocab_size, num_classes=2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.transformer = block
        self.classifier = nn.Linear(dim, num_classes)

    def forward(self, x):
        h = self.transformer(self.embed(x), is_causal=False)
        return self.classifier(h.mean(dim=1))


class LanguageModel(nn.Module):
    def __init__(self, block, dim, vocab_size):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.transformer = block
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, x):
        return self.lm_head(self.transformer(self.embed(x), is_causal=True))


# ---------------------------------------------------------------------------
# Arm construction
# ---------------------------------------------------------------------------
def _softmax_attn(max_len):
    return V.SoftmaxAttention(DIM, NUM_HEADS, HEAD_DIM, max_len=max_len)


def _attn_params(name) -> int:
    """Trainable params of the attention module alone (max_len fixed) for reporting."""
    m = _build_attn(name, max_len=64)
    return int(sum(p.numel() for p in m.parameters()))


def _build_attn(name, max_len):
    if name in ("softmax", "softmax_wide"):
        return _softmax_attn(max_len)
    if name == "complex_phase":
        return V.ComplexPhaseAttention(DIM, NUM_HEADS, HEAD_DIM, COMPLEX_DIM, max_len=max_len)
    if name == "complex_phase_sigmoid":
        return V.ComplexPhaseAttention(DIM, NUM_HEADS, HEAD_DIM, COMPLEX_DIM, max_len=max_len,
                                       score_norm="sigmoid")
    if name == "complex_linear_ctrl":
        return V.LinearComplexControl(DIM, NUM_HEADS, HEAD_DIM, COMPLEX_DIM, max_len=max_len)
    if name == "hybrid_phase_bias":
        return V.HybridPhaseBiasAttention(DIM, NUM_HEADS, HEAD_DIM, max_len=max_len)
    if name == "hopfield_m256":
        return V.HopfieldMemoryBranch(_softmax_attn(max_len), DIM, MEM_SLOTS, steps=1)
    raise ValueError(f"unknown arm {name}")


def _ffn_hidden_for(name, base_total_attn: int) -> int:
    """FFN hidden for an arm. softmax_wide widens FFN to absorb the Hopfield overhead
    so its TOTAL params match hopfield_m256 (capacity-matched control)."""
    base_hidden = FFN_MULT_BASE * DIM
    if name != "softmax_wide":
        return base_hidden
    extra = _attn_params("hopfield_m256") - base_total_attn  # params Hopfield adds
    # FFN adds 2*dim*delta_hidden (+ delta_hidden bias); solve for delta_hidden.
    delta_hidden = max(0, round(extra / (2 * DIM + 1)))
    return base_hidden + delta_hidden


def build_arm(name, head_cls, dim, vocab_size, max_len, **head_kw):
    attn = _build_attn(name, max_len)
    ffn_hidden = _ffn_hidden_for(name, _attn_params("softmax"))
    block = MiniTransformerBlock(attn, dim, ffn_hidden, use_pos=True, max_len=max_len)
    return head_cls(block, dim, vocab_size, **head_kw).to(DEVICE)


def copy_shared_weights(src: nn.Module, dst: nn.Module):
    """Bit-copy shared trunk (embed / head / shape-matching ffn) for CRN parity.
    Attention/memory and any shape-mismatched ffn keep their own seeded init."""
    dst_state = dst.state_dict()
    for name, p in src.named_parameters():
        if "attn" in name or "logit_scale" in name:
            continue
        if name in dst_state and dst_state[name].shape == p.shape:
            dst_state[name].copy_(p.data)


def knob_of(model) -> float | None:
    m = model.transformer.attn
    return m.knob_value() if hasattr(m, "knob_value") else None


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def materialize(ds, with_idx=False):
    xs, ys, idxs = [], [], []
    for i in range(len(ds)):
        if with_idx:
            x, y, t = ds[i]
            idxs.append(t.unsqueeze(0))
        else:
            x, y = ds[i]
        xs.append(x.unsqueeze(0))
        ys.append(y.unsqueeze(0))
    if with_idx:
        return TensorDataset(torch.cat(xs), torch.cat(ys), torch.cat(idxs))
    return TensorDataset(torch.cat(xs), torch.cat(ys))


# ---------------------------------------------------------------------------
# Training loops
# ---------------------------------------------------------------------------
def train_induction(model, tr, va, epochs, retr_L):
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    crit = nn.CrossEntropyLoss()
    best_acc, best_ratio = 0.0, 0.0
    uni = 1.0 / retr_L
    for _ in range(epochs):
        model.train()
        for x, y, _ in tr:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(x)[:, -1, :], y[:, -1])
            if torch.isnan(loss):
                return 0.0, 0.0
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        correct = total = 0
        ratio_sum = 0.0
        with torch.no_grad():
            for x, y, tidx in va:
                x, y, tidx = x.to(DEVICE), y.to(DEVICE), tidx.to(DEVICE)
                logits = model(x)
                preds = logits[:, -1, :].argmax(-1)
                correct += (preds == y[:, -1]).sum().item()
                total += x.size(0)
                w = model.transformer.attn.last_weights
                for b in range(x.size(0)):
                    ratio_sum += (w[b, :, -1, tidx[b].item()].mean().item() / uni)
        acc = correct / total
        if acc > best_acc:
            best_acc, best_ratio = acc, ratio_sum / total
    return best_acc, best_ratio


def train_nesting(model, tr, va, te, epochs):
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    crit = nn.CrossEntropyLoss()
    best_val = 0.0
    for _ in range(epochs):
        model.train()
        for x, y in tr:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(x), y)
            if torch.isnan(loss):
                return 0.0
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        c = t = 0
        with torch.no_grad():
            for x, y in va:
                x, y = x.to(DEVICE), y.to(DEVICE)
                c += (model(x).argmax(-1) == y).sum().item()
                t += x.size(0)
        best_val = max(best_val, c / t)
    model.eval()
    c = t = 0
    with torch.no_grad():
        for x, y in te:
            x, y = x.to(DEVICE), y.to(DEVICE)
            c += (model(x).argmax(-1) == y).sum().item()
            t += x.size(0)
    return c / t


def train_tinylm(model, tr, va, epochs):
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    crit = nn.CrossEntropyLoss(ignore_index=0)
    best = float("inf")
    for _ in range(epochs):
        model.train()
        for x, y in tr:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            logits = model(x)
            loss = crit(logits.view(-1, logits.size(-1)), y.view(-1))
            if torch.isnan(loss):
                return float("nan")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        vl = 0.0
        with torch.no_grad():
            for x, y in va:
                x, y = x.to(DEVICE), y.to(DEVICE)
                logits = model(x)
                vl += crit(logits.view(-1, logits.size(-1)), y.view(-1)).item()
        best = min(best, vl / len(va))
    return best


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run(arms, tasks, seeds, epochs):
    log = {a: {t: {} for t in tasks} for a in arms}
    knobs = {a: [] for a in arms}
    phase_diag = {a: [] for a in arms if a.startswith("complex_phase")}
    ind_len = 48

    for seed in seeds:
        print(f"\n=== seed {seed} ===", flush=True)
        seed_all(seed)
        g = torch.Generator().manual_seed(seed)
        data = {}
        if "induction" in tasks:
            tr = materialize(InductionDataset(800, ind_len, 32, pattern_len=2), with_idx=True)
            va = materialize(InductionDataset(200, ind_len, 32, pattern_len=2), with_idx=True)
            data["induction"] = (DataLoader(tr, 32, shuffle=True, generator=g),
                                 DataLoader(va, 32, shuffle=False))
        if "nesting" in tasks:
            ntr = materialize(BracketNestingDataset(700, 32))
            nva = materialize(BracketNestingDataset(150, 32))
            nte = materialize(BracketNestingDataset(150, 32))
            data["nesting"] = (DataLoader(ntr, 32, shuffle=True, generator=g),
                               DataLoader(nva, 32, shuffle=False),
                               DataLoader(nte, 32, shuffle=False))
        if "tinylm" in tasks:
            ltr = materialize(TinyLMDataset(700, 64, 400))
            lva = materialize(TinyLMDataset(300, 64, 400))
            data["tinylm"] = (DataLoader(ltr, 32, shuffle=True, generator=g),
                              DataLoader(lva, 32, shuffle=False))

        for task in tasks:
            # Build the softmax reference first, then copy its trunk into every arm.
            seed_all(seed)
            if task == "induction":
                ref = build_arm("softmax", LanguageModel, DIM, 32, ind_len)
            elif task == "nesting":
                ref = build_arm("softmax", SequenceClassifier, DIM, 10, 64, num_classes=2)
            else:
                ref = build_arm("softmax", LanguageModel, DIM, 400, 128)
            ref_sd = {k: v.clone() for k, v in ref.state_dict().items()}

            for arm in arms:
                seed_all(seed)
                if task == "induction":
                    model = build_arm(arm, LanguageModel, DIM, 32, ind_len)
                elif task == "nesting":
                    model = build_arm(arm, SequenceClassifier, DIM, 10, 64, num_classes=2)
                else:
                    model = build_arm(arm, LanguageModel, DIM, 400, 128)
                # CRN: bit-copy shared trunk from the softmax reference of this task.
                _copy_from_ref(model, ref_sd)

                t0 = time.perf_counter()
                if task == "induction":
                    acc, ratio = train_induction(model, *data["induction"], epochs, ind_len - 1)
                    log[arm][task].setdefault("acc", []).append(acc)
                    log[arm][task].setdefault("retrieval_ratio", []).append(ratio)
                    metric = f"acc={acc:.4f} retr={ratio:.3f}"
                elif task == "nesting":
                    acc = train_nesting(model, *data["nesting"], epochs)
                    log[arm][task].setdefault("acc", []).append(acc)
                    metric = f"acc={acc:.4f}"
                else:
                    vl = train_tinylm(model, *data["tinylm"], epochs)
                    log[arm][task].setdefault("val_loss", []).append(vl)
                    metric = f"val_loss={vl:.4f}"
                dt = time.perf_counter() - t0

                k = knob_of(model)
                if k is not None and task == "induction":
                    knobs[arm].append(k)
                if arm.startswith("complex_phase") and task == "induction":
                    m = model.transformer.attn
                    phase_diag[arm].append({
                        "phase_norm": m.last_phase_norm, "phase_var": m.last_phase_var,
                        "phase_collapse": m.last_phase_collapse, "entropy": m.last_entropy,
                        "max_weight": m.last_max_weight})
                print(f"  [{task:9s}] {arm:22s} {metric}  ({dt:.1f}s)"
                      + (f" knob={k:.4f}" if k is not None else ""), flush=True)

    return _summarize(log, knobs, phase_diag, arms, tasks)


def _copy_from_ref(model, ref_sd):
    sd = model.state_dict()
    for name, p in ref_sd.items():
        if "attn" in name or "logit_scale" in name:
            continue
        if name in sd and sd[name].shape == p.shape:
            sd[name].copy_(p)


def _stat(vals):
    a = np.array([v for v in vals if np.isfinite(v)], dtype=np.float64)
    if a.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    return {"mean": float(a.mean()), "std": float(a.std()), "n": int(a.size)}


def _summarize(log, knobs, phase_diag, arms, tasks):
    out = {"config": {"dim": DIM, "num_heads": NUM_HEADS, "head_dim": HEAD_DIM,
                      "complex_dim": COMPLEX_DIM, "mem_slots": MEM_SLOTS},
           "attn_param_counts": {a: _attn_params(a) for a in arms},
           "ffn_hidden": {a: _ffn_hidden_for(a, _attn_params("softmax")) for a in arms},
           "control_of": CONTROL_OF,
           "per_arm": {}, "paired_vs_control": {}, "knob_growth": {}, "phase_diagnostics": {}}
    metric_keys = {"induction": ["acc", "retrieval_ratio"], "nesting": ["acc"],
                   "tinylm": ["val_loss"]}
    for a in arms:
        out["per_arm"][a] = {}
        for t in tasks:
            for mk in metric_keys[t]:
                vals = log[a][t].get(mk, [])
                if vals:
                    out["per_arm"][a][f"{t}_{mk}"] = {**_stat(vals), "raw": vals}
    # Paired differences vs control (higher-is-better metrics; val_loss lower-is-better).
    higher_better = {"acc", "retrieval_ratio"}
    for a in arms:
        ctrl = CONTROL_OF.get(a)
        if not ctrl:
            continue
        out["paired_vs_control"][a] = {"control": ctrl}
        for t in tasks:
            for mk in metric_keys[t]:
                av = log[a][t].get(mk, [])
                cv = log[ctrl][t].get(mk, [])
                if not av or not cv or len(av) != len(cv):
                    continue
                sign = 1.0 if mk in higher_better else -1.0
                deltas = [sign * (x - y) for x, y in zip(av, cv)]
                pr = paired_bootstrap(deltas)
                out["paired_vs_control"][a][f"{t}_{mk}"] = {
                    "mean_delta": pr.mean_delta, "ci_low": pr.ci_low, "ci_high": pr.ci_high,
                    "p_value": pr.p_value, "n": pr.n, "excludes_zero": pr.excludes_zero,
                    "direction": "arm_better" if pr.mean_delta > 0 else "control_better"}
    for a, vals in knobs.items():
        if vals:
            out["knob_growth"][a] = {**_stat(vals), "raw": vals}
    for a, rows in phase_diag.items():
        if rows:
            keys = rows[0].keys()
            out["phase_diagnostics"][a] = {k: _stat([r[k] for r in rows]) for k in keys}
    return out


def parse_seeds(s):
    if "-" in s:
        lo, hi = s.split("-")
        return list(range(int(lo), int(hi) + 1))
    return [int(x) for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--seeds", default="42-56")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--arms", default="softmax,softmax_wide,complex_phase,"
                    "complex_linear_ctrl,hybrid_phase_bias,hopfield_m256")
    ap.add_argument("--tasks", default="induction,nesting,tinylm")
    ap.add_argument("--out", default="phase_memory_ablation.json")
    args = ap.parse_args()

    if args.preflight:
        seeds, epochs = [42, 43], 6
        out_name = "preflight.json"
    else:
        seeds, epochs = parse_seeds(args.seeds), args.epochs
        out_name = args.out

    arms = args.arms.split(",")
    tasks = args.tasks.split(",")
    print(f"device={DEVICE} arms={arms} tasks={tasks} seeds={seeds} epochs={epochs}", flush=True)
    print("attn param counts:", {a: _attn_params(a) for a in arms}, flush=True)

    t0 = time.perf_counter()
    res = run(arms, tasks, seeds, epochs)
    res["runtime_sec"] = time.perf_counter() - t0
    res["seeds"] = seeds
    res["epochs"] = epochs
    path = RESULTS / out_name
    with path.open("w") as fh:
        json.dump(res, fh, indent=2)
    print(f"\nwrote {path} ({res['runtime_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
