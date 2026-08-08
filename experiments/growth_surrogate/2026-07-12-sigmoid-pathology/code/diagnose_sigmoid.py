"""Sigmoid attention patoloji teşhisi — bkz. ../protocol.md.

GPU-zorunlu, küçük ayak izi (kampanya koşarken yan analiz). Üretim koduna
dokunmaz: düzeltme adayları deney-içi SUBCLASS.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

_PROBE_CODE = Path(__file__).resolve().parents[2] / "2026-07-06-probe-discrimination/code"
for _p in (str(Path(__file__).resolve().parents[3].parent), str(_PROBE_CODE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
from torch import Tensor  # noqa: E402

import autonomous_data_loop as ADL  # noqa: E402
import scale_profile as SPR  # noqa: E402
from base_loader import load_base, resolve_base_ckpt  # noqa: E402
from inject import dock_and_check  # noqa: E402
from legos import Candidate, _layer, _pos_for  # noqa: E402
from train_scaled_base import scaled_spec  # noqa: E402

from evolutionai.core.interfaces.lego import GATE_PLASTIC, LegoSpec  # noqa: E402
from evolutionai.model.axes.attention.sigmoid import SigmoidAttention  # noqa: E402
from evolutionai.model.axes.attention.softmax import SoftmaxAttention  # noqa: E402

THRESHOLDS = (_PROBE_CODE.parent
              / "results/scale_1/threshold_calibration_v2_N50.json")


class BiasedSigmoidAttention(SigmoidAttention):
    """Düzeltme adayı (i): Apple-2024 reçetesi, sabit bias -log(seq_len)."""

    def _attend(self, q: Tensor, k: Tensor, v: Tensor, *,
                is_causal: bool = True) -> Tensor:
        s = q.size(-2)
        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale - math.log(s)
        weights = torch.sigmoid(logits)
        if is_causal:
            causal = torch.ones(s, s, dtype=torch.bool, device=weights.device).tril()
            weights = weights.masked_fill(~causal, 0.0)
        return torch.matmul(weights, v)


class CountNormSigmoidAttention(SigmoidAttention):
    """Düzeltme adayı (ii): ağırlıkları görülen pozisyon sayısına böl."""

    def _attend(self, q: Tensor, k: Tensor, v: Tensor, *,
                is_causal: bool = True) -> Tensor:
        weights = torch.sigmoid(torch.matmul(q, k.transpose(-2, -1)) * self.scale)
        s = weights.size(-1)
        if is_causal:
            causal = torch.ones(s, s, dtype=torch.bool, device=weights.device).tril()
            weights = weights.masked_fill(~causal, 0.0)
        counts = torch.arange(1, s + 1, device=weights.device, dtype=weights.dtype)
        weights = weights / counts.view(s, 1)
        return torch.matmul(weights, v)


def _cand(att: str, name: str) -> Candidate:
    layers = (_layer(att, _pos_for(att)),)
    return Candidate(name, "reasonable",
                     LegoSpec(name=name, layers=layers, gate_type=GATE_PLASTIC))


def main() -> int:
    if not torch.cuda.is_available():
        print("CUDA yok -- teşhis GPU-zorunlu (proje kuralı).")
        return 1
    device = "cuda"
    torch.manual_seed(0)
    _resolved, spec = scaled_spec(1)
    dims = dict(dim=spec.dim, n_heads=spec.n_heads, head_dim=spec.head_dim)
    seq = int(spec.seq_len)

    # (A) katman düzeyi: AYNI ağırlıklar, tek fark _attend kuralı ------------------
    soft = SoftmaxAttention(**dims).to(device)
    variants = {}
    for label, cls in (("sigmoid", SigmoidAttention),
                       ("sigmoid+bias(-log s)", BiasedSigmoidAttention),
                       ("sigmoid/count", CountNormSigmoidAttention)):
        m = cls(**dims).to(device)
        m.load_state_dict(soft.state_dict())
        variants[label] = m

    x = torch.randn(2, seq, spec.dim, device=device)
    x = x / x.pow(2).mean(-1, keepdim=True).sqrt()  # birim-RMS girdi
    probe_ts = (0, 63, 127, 255)
    with torch.no_grad():
        ref = soft(x, None).float()
        print(f"(A) çıktı RMS (softmax referans = {ref.pow(2).mean().sqrt():.3f}):")
        print(f"    {'varyant':24s} {'RMS':>10s} {'oran':>8s}  "
              + " ".join(f"t={t:<4d}" for t in probe_ts))
        soft_rms = float(ref.pow(2).mean().sqrt())
        for label, m in variants.items():
            o = m(x, None).float()
            rms = float(o.pow(2).mean().sqrt())
            per_t = [float(o[:, t].pow(2).mean().sqrt()) for t in probe_ts]
            print(f"    {label:24s} {rms:10.3f} {rms / soft_rms:7.1f}x  "
                  + " ".join(f"{v:<6.2f}" for v in per_t))

    # (B) gerçek dock: karantina nedenini birebir yeniden üret ----------------------
    scale_profile = SPR.resolve_scale(1)
    ckpt = resolve_base_ckpt(ADL._resolve_ckpt_dir(scale_profile, None))  # noqa: SLF001
    thr = ADL.resolve_thresholds(dry_run=False, thresholds_path=THRESHOLDS,
                                 scale_profile=scale_profile)
    print(f"\n(B) dock_and_check taze scale-1 base (eps={thr.gate_delta_eps:.3e}):")
    for att in ("softmax", "sigmoid"):
        net, _extra = load_base(ckpt, spec, device=device)
        r = dock_and_check(_cand(att, f"diag_{att}_d1"), net, spec)
        verdict = "GEÇER" if (r.gate_delta is not None
                              and r.gate_delta <= thr.gate_delta_eps) else "KARANTİNA"
        print(f"    {att:10s} identity={r.identity_pass} "
              f"gate_delta={r.gate_delta:.3e} -> {verdict}")
        del net
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
