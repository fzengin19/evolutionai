"""Empirical scale-heterogeneity study (LR-fusion Arm B groundwork).

Question (the Arm B decision input): on EvolutionAI's own profile
(large vocab, embedding-dominated), does per-matrix / layer-type
update-scale heterogeneity carry *structured* signal, and how much
of it does NorMuon already homogenize away?

Three independent sources (advisor + Muon prior-art + a per-matrix
literature sweep) converged on: re-introducing per-matrix *autonomous*
scale on top of Muon is the wrong knob (Muon's per-matrix
homogenization is exactly why its LR transfers via muP); the value, if
any, lives in *layer-type* heterogeneity (embedding vs hidden, attn vs
ffn). This study measures, on a real training run, two quantities per
2D parameter and groups them by layer-type:

  - raw grad RMS = sqrt(mean(g^2))                 -- the natural scale
  - P_hat RMS / sqrt(m*n)                          -- the quantity NorMuon's
        eta_hat = 0.2*eta*sqrt(m*n)/||P_hat||_F inverts to a UNIFORM
        applied-update RMS. Wide spread here = NorMuon is actively
        flattening per-matrix structure; tight spread = NorMuon's
        per-matrix scaling is a no-op.

It is a MEASUREMENT, not a test: it emits numbers, asserts nothing
about a winner. Whether differentiating layer-type LR actually beats
NorMuon's uniform target is an A/B question for the lr_fusion harness.

Run:  PYTHONPATH=. python3 -m experiments.lr_fusion.scale_study
"""

from __future__ import annotations

from collections import defaultdict

import torch
import torch.nn as nn

from evolutionai.orchestration import wiring
from evolutionai.training.optimizer._ns_iter import (
    NS_STEPS,
    expand_rows,
    newton_schulz,
)
from evolutionai.training.optimizer.normuon import NormuonFactory


def _layer_type(name: str) -> str:
    """Map a parameter name to its layer-type bucket."""
    if name.startswith("embed"):
        return "embed"
    if "attention" in name:
        return "attention"
    if "ffn" in name:
        return "ffn"
    return "other"


def _p_hat_rms_over_sqrt_mn(grad: torch.Tensor, eps: float = 1e-8) -> float:
    """``||P_hat||_F / sqrt(m*n)`` for a 2D grad, replicating NorMuon's
    inner update (Newton-Schulz polar + per-row RMS norm). This is the
    per-matrix scale that NorMuon's ``eta_hat`` divides out."""
    p = newton_schulz(grad, steps=NS_STEPS)
    v = (p * p).mean(dim=0, keepdim=True)
    p_hat = p / (torch.sqrt(expand_rows(v, p.size(0))) + eps)
    m, n = grad.shape
    return float(torch.linalg.norm(p_hat) / (float(m * n) ** 0.5))


def _spread(vals: list[float]) -> float:
    """max/min ratio (1.0 = uniform, >>1 = heterogeneous)."""
    lo = min(vals)
    return (max(vals) / lo) if lo > 0 else float("inf")


def _config(vocab: int, dim: int, seq: int, blocks: int) -> dict:
    return {
        "model": {"dim": dim, "vocab_size": vocab, "max_seq_len": seq,
                  "n_blocks": blocks, "n_heads": 5, "head_dim": 64},
        "growth": {"max_rounds": 1, "train_steps_per_round": 1,
                   "integrate_max_steps": 1, "lr": 1e-3, "seed": 0,
                   "min_history": 2, "window": 2, "slope_threshold": 1.0,
                   "regression_margin": 0.05, "val_regression_eps": 1.0},
        "freeze": {"thaw_steps": 2},
        "consolidation": {"ratio": 0.01, "min_samples": 2, "seed": 0},
        "warm_steps": 0,
    }


class _StubTrainLoop:
    def run_segment(self, *, steps, on_progress=None, on_val=None, stop_flag=None):
        from evolutionai.core.types.records import SegmentResult
        return SegmentResult(closing_loss=0.5, steps_used=int(steps),
                             loss_curve=(0.5,) * int(steps), extras={})


def run_scale_study(
    *,
    vocab: int = 26000,
    dim: int = 320,
    seq: int = 64,
    batch: int = 8,
    blocks: int = 4,
    total_steps: int = 150,
    checkpoints: tuple[int, ...] = (0, 50, 150),
    device: str | None = None,
) -> dict:
    """Train a real model with NorMuon and report per-layer-type
    grad-RMS + P_hat-RMS at the given checkpoints. Returns a nested
    dict ``{checkpoint: {metric: {type: value}}}`` and prints a table.

    Runs on CUDA when available (the project's GPU profile); the
    optimizer is built AFTER the model is moved to the device so its
    param references point at the device tensors."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    sess = wiring.build_graph(_config(vocab, dim, seq, blocks),
                              train_loop=_StubTrainLoop())
    net = sess.net.to(device)
    opt = NormuonFactory().build(net, lr=0.02, new_params=None)
    print(f"[scale-study] device={device}")

    report: dict = {}
    for step in range(max(checkpoints) + 1):
        torch.manual_seed(step)
        tok = torch.randint(0, vocab, (batch, seq), device=device)
        tgt = torch.randint(0, vocab, (batch, seq), device=device)
        logits = net(tok)
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
        for p in net.parameters():
            if p.grad is not None:
                p.grad.zero_()
        loss.backward()
        if step in checkpoints:
            grad_rms: dict = defaultdict(list)
            phat: dict = defaultdict(list)
            for name, p in net.named_parameters():
                if p.ndim != 2 or p.grad is None:
                    continue
                t = _layer_type(name)
                grad_rms[t].append(float(torch.sqrt((p.grad * p.grad).mean())))
                phat[t].append(_p_hat_rms_over_sqrt_mn(p.grad))
            report[step] = {
                "grad_rms": {t: sum(v) / len(v) for t, v in grad_rms.items()},
                "phat": {t: sum(v) / len(v) for t, v in phat.items()},
                "hidden_grad_spread": _spread(
                    grad_rms.get("attention", []) + grad_rms.get("ffn", [])),
                "hidden_phat_spread": _spread(
                    phat.get("attention", []) + phat.get("ffn", [])),
            }
        opt.step()
    _print_report(report, dim)
    return report


def _print_report(report: dict, dim: int) -> None:
    print(f"=== scale-study (dim={dim}) -- grad-RMS & P_hat-RMS by layer-type ===")
    for step, r in report.items():
        print(f"\n[step {step}]")
        for t in ("embed", "attention", "ffn"):
            g = r["grad_rms"].get(t)
            ph = r["phat"].get(t)
            if g is None:
                continue
            print(f"  {t:10s} grad-RMS={g:.3e}  P_hat/sqrt(mn)={ph:.3e}")
        hid_g = [r["grad_rms"][t] for t in ("attention", "ffn") if t in r["grad_rms"]]
        if "embed" in r["grad_rms"] and hid_g:
            hmean = sum(hid_g) / len(hid_g)
            print(f"  embed/hidden grad-RMS ratio = {r['grad_rms']['embed'] / hmean:.3f}")
        print(f"  within-hidden spread: grad-RMS {r['hidden_grad_spread']:.2f}x"
              f" -> P_hat {r['hidden_phat_spread']:.2f}x"
              f"  (P_hat << grad => NorMuon flattens it)")


def main() -> None:
    run_scale_study()


if __name__ == "__main__":
    main()
