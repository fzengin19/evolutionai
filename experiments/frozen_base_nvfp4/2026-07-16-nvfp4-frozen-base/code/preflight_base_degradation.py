"""Phase A pre-flight -- how much does NVFP4 degrade the FROZEN BASE forward,
on its own, before any growth? (GPU-mandatory; RTX 5060 Ti / Blackwell.)

This is the cheapest decisive test. If quantizing all 16 base layers to NVFP4
barely moves the base's CRN cross-entropy, W4A4 survives the depth and the full
grow+train comparison is worth running. If it explodes, we learn W4A4 is too
aggressive at THIS scale and pivot to W4A16 (weight-only) before spending a run.

Three arms, identical CRN batch, base-precision the ONLY variable:
  * bf16     -- the real trained base, untouched (reference).
  * w4a16    -- base Linear WEIGHTS on the NVFP4 grid (VRAM-only, accuracy-safe).
  * w4a4     -- weights AND activations on the grid (the "fast" tensor-core form).

Reported per arm: CRN cross-entropy + delta vs bf16, final-layer hidden relative
L2 drift, per-block drift growth (does noise compound with depth?), and logit KL
on a capped token slice. Nothing is a pass/fail gate -- CE delta is read as a
TRADE (the real win is freed VRAM -> bigger island), per the core principle.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
# reuse the probe-discrimination base loader + spec (experiment-lane import ok)
_PROBE_CODE = (
    _HERE.parents[2]
    / "growth_surrogate"
    / "2026-07-06-probe-discrimination"
    / "code"
)
sys.path.insert(0, str(_PROBE_CODE))

import nvfp4_emulation as Q  # noqa: E402
from base_loader import load_base, resolve_base_ckpt  # noqa: E402

from evolutionai.config.base_run import BASE_RUN_SPEC  # noqa: E402
from evolutionai.data.corpus import MemmapCorpus  # noqa: E402
from evolutionai.training.losses import CrossEntropyLoss  # noqa: E402

BASE_CKPT_DIR = Path("runs/base/main/checkpoints")
DATA_DIR = Path("data")
TRAIN_BIN = "data.bin"
CRN_SEED = 0
KL_TOKEN_CAP = 4096  # cap logits materialised for KL so V=26112 never OOMs
RESULTS = _HERE.parent / "results" / "preflight_base_degradation.json"


def _crn_batch(corpus, device):
    rng = np.random.default_rng(CRN_SEED)
    x_np, y_np = corpus.random_batch(int(corpus.batch_size), rng)
    x = torch.as_tensor(np.asarray(x_np), dtype=torch.long, device=device)
    y = torch.as_tensor(np.asarray(y_np), dtype=torch.long, device=device)
    return x, y


def _hidden_and_ce(net, x, y, loss_fn):
    """Return (final_hidden, per_block_hidden_list, ce) for one CRN batch.

    Per-block hidden states are captured with forward hooks so depth-wise drift
    is measurable; CE uses the same fused lm_head+CE path as the train step.
    """
    captured: list[torch.Tensor] = []
    handles = [
        blk.register_forward_hook(
            lambda _m, _i, out: captured.append(
                (out[0] if isinstance(out, tuple) else out).detach()
            )
        )
        for blk in net.blocks
    ]
    try:
        with torch.no_grad():
            hidden = net(x, return_hidden=True)
            weight = net.lm_head.weight
            out = loss_fn(
                hidden.reshape(-1, hidden.size(-1)), y.reshape(-1),
                lm_head_weight=weight,
            )
            ce = float(out.scalar)
    finally:
        for h in handles:
            h.remove()
    return hidden.detach(), captured, ce


def _rel_l2(a, b):
    return float((a - b).float().norm() / (b.float().norm() + 1e-8))


def _logit_kl(net, hidden_ref, hidden_arm):
    """KL(bf16 || arm) over a capped slice of token positions (avoid V OOM)."""
    w = net.lm_head.weight.float()
    hr = hidden_ref.reshape(-1, hidden_ref.size(-1))[:KL_TOKEN_CAP].float()
    ha = hidden_arm.reshape(-1, hidden_arm.size(-1))[:KL_TOKEN_CAP].float()
    lr = F.log_softmax(hr @ w.t(), dim=-1)
    la = F.log_softmax(ha @ w.t(), dim=-1)
    return float((lr.exp() * (lr - la)).sum(-1).mean())


def _fresh_base(device):
    ckpt = resolve_base_ckpt(BASE_CKPT_DIR)
    net, _extra = load_base(ckpt, BASE_RUN_SPEC, device=device)
    return net.to(device).eval(), ckpt


def main():
    if not torch.cuda.is_available():
        raise SystemExit("GPU mandatory: CUDA not available")
    device = "cuda"
    torch.manual_seed(0)
    spec = BASE_RUN_SPEC
    loss_fn = CrossEntropyLoss()

    corpus = MemmapCorpus(DATA_DIR / TRAIN_BIN, vocab_size=int(spec.vocab_size))
    corpus.set_seq_len(int(spec.seq_len))
    corpus.batch_size = int(spec.micro_batch)  # fill-VRAM mandate: real batch

    # --- reference (bf16, untouched base) ---
    net_ref, ckpt = _fresh_base(device)
    x, y = _crn_batch(corpus, device)
    hid_ref, blk_ref, ce_ref = _hidden_and_ce(net_ref, x, y, loss_fn)
    n_layers = len(net_ref.blocks)
    del net_ref
    torch.cuda.empty_cache()

    report = {
        "checkpoint": str(ckpt),
        "device": device,
        "gpu": torch.cuda.get_device_name(0),
        "batch": int(corpus.batch_size),
        "seq_len": int(spec.seq_len),
        "n_base_layers": int(n_layers),
        "crn_seed": CRN_SEED,
        "reference_bf16": {"crn_ce": ce_ref},
        "arms": {},
    }

    # Each arm is a spec-builder: given the tagged base linears (fragile =
    # sits in a softmax-attention block), return (linear, quant_act, rotate) per
    # linear. rotate=True REQUIRES quant_act=True (the Hadamard only cancels when
    # BOTH operands are rotated), so any weight-only linear stays un-rotated.
    def _spec(tagged, arm):
        out = []
        for lin, fragile in tagged:
            if arm == "w4a16":                       # weight-only, every layer
                out.append((lin, False, False))
            elif arm == "w4a4":                      # naive W4A4, every layer
                out.append((lin, True, False))
            elif arm == "w4a4_hadamard":             # naive W4A4 + block-Hadamard
                out.append((lin, True, True))
            elif arm == "balanced_wonly":            # weight-only on robust; bf16 on softmax
                if not fragile:
                    out.append((lin, False, False))
            elif arm == "balanced_a4":               # W4A4 on robust; bf16 on softmax
                if not fragile:
                    out.append((lin, True, False))
        return out

    for arm in ("w4a16", "w4a4", "w4a4_hadamard", "balanced_wonly", "balanced_a4"):
        net, _ = _fresh_base(device)
        # island_start_idx == n_layers -> the WHOLE stack is "frozen base" here
        # (pure base-forward degradation; no island in the pre-flight).
        tagged = Q.collect_frozen_base_linears_tagged(net, island_start_idx=n_layers)
        specs = _spec(tagged, arm)
        Q.apply_nvfp4(specs)
        linears = [lin for lin, _, _ in specs]
        hid_arm, blk_arm, ce_arm = _hidden_and_ce(net, x, y, loss_fn)
        per_block_drift = [_rel_l2(a, r) for a, r in zip(blk_arm, blk_ref)]
        report["arms"][arm] = {
            "n_quantized_linears": len(linears),
            "n_activation_quantized": sum(1 for _, qa, _ in specs if qa),
            "n_rotated": sum(1 for _, _, rot in specs if rot),
            "crn_ce": ce_arm,
            "crn_ce_delta_vs_bf16": ce_arm - ce_ref,
            "final_hidden_rel_l2_drift": _rel_l2(hid_arm, hid_ref),
            "per_block_hidden_rel_l2_drift": per_block_drift,
            "logit_kl_bf16_vs_arm": _logit_kl(net, hid_ref, hid_arm),
        }
        del net, hid_arm
        torch.cuda.empty_cache()

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(report, indent=2))

    print(f"base ckpt: {ckpt}")
    print(f"bf16 CRN CE                : {ce_ref:.5f}")
    for arm in ("w4a16", "w4a4", "w4a4_hadamard", "balanced_wonly", "balanced_a4"):
        a = report["arms"][arm]
        print(
            f"{arm:16s} CE {a['crn_ce']:.5f}  "
            f"dCE {a['crn_ce_delta_vs_bf16']:+.5f}  "
            f"final-drift {a['final_hidden_rel_l2_drift']:.4f}  "
            f"KL {a['logit_kl_bf16_vs_arm']:.4f}  "
            f"(A4={a['n_activation_quantized']}/{a['n_quantized_linears']}, "
            f"rot={a['n_rotated']})"
        )
    print(f"per-block drift (balanced_wonly): "
          f"{[round(v,3) for v in report['arms']['balanced_wonly']['per_block_hidden_rel_l2_drift']]}")
    print(f"written: {RESULTS}")


if __name__ == "__main__":
    main()
