"""Function-preserving FFN width control (built + verified; NOT run in the
first campaign unless the user explicitly asks).

Widens every SwiGLU FFN by ``extra`` hidden channels:
  - w1 (gate) and w2 (up): ``extra`` new ROWS, small random init (std 0.02,
    seeded, deterministic);
  - w3 (down): ``extra`` new COLUMNS, ZERO-initialized.
Because the new w3 columns are exactly zero, the widened layer's output is
BIT-IDENTICAL to the original at step 0 regardless of the new w1/w2 rows
(silu(w1x) * w2x lands on zero columns). Unit-tested.

Unlike the hop adapter, widening MUST replace weight tensors (shapes change),
so it also expands the restored sf_normuon state for those parameters:
weight-like iterates (x, y, z) are padded with the widened weight's own new
values; moment buffers (any other tensor state shaped like the old weight)
are zero-padded. Deterministic and unit-tested for step-0 parity.

Calibration: ``channels_for_cost`` converts the hop branch's estimated extra
MACs/token into an FFN channel count; the runner's cost-report mode then
MEASURES both arms' step times so the user can verify the <=10% target before
launching the width arm.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from evolutionai.model.axes.ffn.swiglu import SwiGLUFFN


def _widen_linear_rows(lin: nn.Linear, extra: int, gen: torch.Generator) -> nn.Parameter:
    old = lin.weight
    new_rows = torch.empty(extra, old.shape[1], device=old.device, dtype=old.dtype)
    new_rows.normal_(mean=0.0, std=0.02, generator=gen)
    w = nn.Parameter(torch.cat([old.detach(), new_rows], dim=0))
    lin.weight = w
    lin.out_features = old.shape[0] + extra
    return w


def _widen_linear_cols_zero(lin: nn.Linear, extra: int) -> nn.Parameter:
    old = lin.weight
    zeros = torch.zeros(old.shape[0], extra, device=old.device, dtype=old.dtype)
    w = nn.Parameter(torch.cat([old.detach(), zeros], dim=1))
    lin.weight = w
    lin.in_features = old.shape[1] + extra
    return w


def widen_ffn(net: nn.Module, *, extra_per_layer: int, seed: int = 4242) -> dict:
    """Widen every SwiGLU FFN in place. Call AFTER checkpoint load and AFTER
    the optimizer is built; then call ``expand_optimizer_state``.

    Returns the widening report incl. (old_param, new_param) pairs needed for
    the optimizer-state expansion, in deterministic block order.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    swaps: list[tuple[nn.Parameter, nn.Parameter, str]] = []
    widened = []
    for idx, blk in enumerate(net.blocks):
        inner = getattr(blk, "new", blk)
        ffn = inner.ffn
        if not isinstance(ffn, SwiGLUFFN):
            continue
        dev = ffn.w1.weight.device
        cpu_gen = gen  # draw on CPU for device-independent determinism
        old_w1, old_w2, old_w3 = ffn.w1.weight, ffn.w2.weight, ffn.w3.weight
        rows1 = torch.empty(extra_per_layer, old_w1.shape[1]).normal_(0.0, 0.02, generator=cpu_gen).to(dev, old_w1.dtype)
        rows2 = torch.empty(extra_per_layer, old_w2.shape[1]).normal_(0.0, 0.02, generator=cpu_gen).to(dev, old_w2.dtype)
        new_w1 = nn.Parameter(torch.cat([old_w1.detach(), rows1], dim=0))
        new_w2 = nn.Parameter(torch.cat([old_w2.detach(), rows2], dim=0))
        new_w3 = nn.Parameter(torch.cat(
            [old_w3.detach(),
             torch.zeros(old_w3.shape[0], extra_per_layer, device=dev, dtype=old_w3.dtype)],
            dim=1))
        ffn.w1.weight, ffn.w2.weight, ffn.w3.weight = new_w1, new_w2, new_w3
        ffn.w1.out_features += extra_per_layer
        ffn.w2.out_features += extra_per_layer
        ffn.w3.in_features += extra_per_layer
        swaps += [(old_w1, new_w1, "rows"), (old_w2, new_w2, "rows"),
                  (old_w3, new_w3, "cols")]
        widened.append(idx)
    if not widened:
        raise RuntimeError("no SwiGLU FFN found to widen")
    added = sum(int(n.numel() - o.numel()) for o, n, _ in swaps)
    return {"widened_blocks": widened, "extra_per_layer": int(extra_per_layer),
            "swaps": swaps, "added_param_count": added, "seed": int(seed)}


def _pad_like(old_t: torch.Tensor, new_param: torch.Tensor, mode: str,
              *, weight_like: bool) -> torch.Tensor:
    """Expand a param-shaped optimizer-state tensor to the widened shape.

    weight_like (x/y/z iterates): new slice = the widened weight's own values.
    moment buffers: new slice = zeros.
    """
    out = new_param.detach().clone() if weight_like else torch.zeros_like(new_param)
    if mode == "rows":
        out[: old_t.shape[0]] = old_t
    else:
        out[:, : old_t.shape[1]] = old_t
    return out


def _pad_axis_matches(v: torch.Tensor, old_n: int, new_n: int) -> torch.Tensor:
    """Zero-pad every axis of ``v`` whose size equals the widened axis's OLD
    size (covers reduced buffers like sf_normuon's per-column ``v`` of shape
    (1, n_cols)). Axes not matching ``old_n`` are left alone."""
    out = v
    for d, s in enumerate(v.shape):
        if s == old_n and old_n != new_n:
            pad_shape = list(out.shape)
            pad_shape[d] = new_n - old_n
            out = torch.cat(
                [out, torch.zeros(pad_shape, device=out.device, dtype=out.dtype)],
                dim=d)
    return out


def expand_optimizer_state(optimizer, swaps: list) -> dict:
    """Swap widened params into the optimizer groups and expand their state."""
    weight_like_keys = {"x", "y", "z"}
    replaced = 0
    for old_p, new_p, mode in swaps:
        for group in optimizer.param_groups:
            params = group["params"]
            for i, p in enumerate(params):
                if p is old_p:
                    params[i] = new_p
                    replaced += 1
        old_n, new_n = ((old_p.shape[0], new_p.shape[0]) if mode == "rows"
                        else (old_p.shape[1], new_p.shape[1]))
        if old_p in optimizer.state:
            old_state = optimizer.state.pop(old_p)
            new_state = {}
            for k, v in old_state.items():
                if torch.is_tensor(v) and v.shape == old_p.shape:
                    new_state[k] = _pad_like(v, new_p, mode,
                                             weight_like=k in weight_like_keys)
                elif torch.is_tensor(v) and v.dim() > 0:
                    new_state[k] = _pad_axis_matches(v, old_n, new_n)
                else:
                    new_state[k] = v
            optimizer.state[new_p] = new_state
    if replaced != len(swaps):
        raise RuntimeError(f"optimizer swap mismatch: {replaced} != {len(swaps)}")
    return {"replaced_params": replaced}


def channels_for_cost(extra_macs_per_token: int, *, dim: int, n_layers: int) -> int:
    """FFN channels whose dense-matmul MACs/token match the target budget.

    One SwiGLU hidden channel costs 3*dim MACs/token (gate + up + down row).
    Spread over ``n_layers`` layers; rounded to the nearest whole channel.
    """
    per_channel = 3 * dim
    total = max(1, round(extra_macs_per_token / per_channel))
    return max(1, round(total / n_layers))
