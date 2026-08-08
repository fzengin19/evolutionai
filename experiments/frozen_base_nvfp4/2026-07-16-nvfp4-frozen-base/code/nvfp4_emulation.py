"""Faithful NVFP4 (W4A4) numeric emulation for the frozen-base experiment.

Why emulation and not the real kernel: torchao / transformer_engine are NOT
installed on this box (checked), so no real FP4 tensor-core matmul exists yet.
BUT the RISKY question -- "does 4-bit quantizing the frozen base destroy the
signal the growing island learns from?" -- is a NUMERIC (accuracy) question, and
that we CAN answer exactly with fake-quant: snap every base weight and (for W4A4)
every base activation onto the NVFP4 grid, dequantize, and run the real
grow+train harness. This measures the accuracy regime the real kernel will land
in, WITHOUT its speed/VRAM win (that is Phase B, needs torchao).

NVFP4 as NVIDIA defines it on Blackwell (the "fast" version this run targets):
  * element format E2M1 (FP4): magnitudes {0, .5, 1, 1.5, 2, 3, 4, 6}, max 6.
  * micro-block of 16 elements along the CONTRACTED (last) dim shares one scale.
  * that per-block scale is stored in E4M3 (FP8, max 448) -- LOSSY, a real NVFP4
    noise source a "perfect per-block scale" would hide.
  * a single per-tensor FP32 scale conditions the E4M3 block scales into range
    (two-level scaling).

W4A4 = both operands quantized. This module fake-quantizes to that exact grid.
Nothing here imports or edits ``evolutionai`` -- the injector attaches to a live
net via forward-pre-hooks (SUBCLASS/INJECT rule; the experiment is the caller).
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

FP4_MAX = 6.0
E4M3_MAX = 448.0
BLOCK = 16

# E2M1 magnitude grid (positive half). Sign handled separately.
_E2M1_GRID = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32
)


def _round_to_e2m1(code: Tensor) -> Tensor:
    """Snap ``code`` (already divided by its scale) to the nearest E2M1 value.

    Vectorised nearest-grid on the positive magnitude, sign restored after.
    ``code`` may be any shape; grid search is over the 8-entry magnitude table.
    """
    grid = _E2M1_GRID.to(device=code.device, dtype=code.dtype)
    sign = torch.sign(code)
    mag = code.abs().clamp(max=FP4_MAX)
    # nearest grid entry: |mag - grid| argmin over the last (broadcast) axis
    idx = (mag.unsqueeze(-1) - grid).abs().argmin(dim=-1)
    return sign * grid[idx]


def _sylvester_hadamard(n: int, device, dtype) -> Tensor:
    """Normalised n x n Hadamard (n a power of 2), Sylvester construction.

    ``H @ H.T == I`` after the 1/sqrt(n) scaling, so rotating BOTH matmul
    operands by it leaves the product analytically unchanged -- the rotation
    only spreads outliers before quantisation, then cancels in the GEMM.
    """
    h = torch.ones((1, 1), device=device, dtype=dtype)
    size = 1
    while size < n:
        h = torch.cat(
            [torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0
        )
        size *= 2
    if size != n:
        raise ValueError(f"Hadamard size {n} is not a power of 2")
    return h / (float(n) ** 0.5)


def block_hadamard_last_dim(x: Tensor, block: int = BLOCK) -> Tensor:
    """Apply a per-16-block Hadamard rotation along the LAST dim.

    Block-diagonal by construction: outliers are redistributed only WITHIN the
    16-element group that shares one NVFP4 scale -- exactly the unit quantisation
    cares about. Requires ``last_dim % block == 0`` (callers guard / skip).
    """
    k = x.shape[-1]
    if k % block != 0:
        raise ValueError(f"last dim {k} not a multiple of block {block}")
    h = _sylvester_hadamard(block, x.device, torch.float32)
    grouped = x.reshape(*x.shape[:-1], k // block, block).float()
    rotated = grouped @ h
    return rotated.reshape(x.shape).to(x.dtype)


def _quant_e4m3(x: Tensor) -> Tensor:
    """Round ``x`` through E4M3 (FP8) and back to fp32 -- native torch dtype does
    the real FP8 rounding, so the block-scale precision loss is exact, not faked.
    """
    return x.to(torch.float8_e4m3fn).to(torch.float32)


def nvfp4_quantize_last_dim(x: Tensor, *, rotate: bool = False) -> Tensor:
    """Return the NVFP4 fake-quant of ``x`` with 16-blocks along the LAST dim.

    Faithful two-level scheme: per-tensor FP32 scale + per-16-block E4M3 scale +
    E2M1 element snap. Shapes whose last dim is not a multiple of 16 are handled
    by processing the ragged tail block with its own (shorter) scale.

    ``rotate=True`` applies the per-16-block Hadamard FIRST (outlier spreading);
    the caller must rotate BOTH matmul operands so the rotation cancels in the
    GEMM. Rotation is skipped (with no error) when the last dim is not a multiple
    of 16 -- those few linears simply stay un-rotated.
    """
    if rotate and x.shape[-1] % BLOCK == 0:
        x = block_hadamard_last_dim(x)
    orig_dtype = x.dtype
    x = x.float()
    flat = x.reshape(-1, x.shape[-1])
    n_rows, k = flat.shape

    global_amax = flat.abs().amax()
    if float(global_amax) == 0.0:
        return x.to(orig_dtype)
    # per-tensor scale so the E4M3 block scales sit inside E4M3's range
    per_tensor = (global_amax / (FP4_MAX * E4M3_MAX)).clamp(min=1e-12)

    out = torch.empty_like(flat)
    for start in range(0, k, BLOCK):
        stop = min(start + BLOCK, k)
        blk = flat[:, start:stop]                     # (n_rows, <=16)
        blk_amax = blk.abs().amax(dim=1, keepdim=True)  # (n_rows, 1)
        # ideal per-block scale, then encoded through E4M3 relative to per_tensor
        ideal = (blk_amax / FP4_MAX).clamp(min=1e-12)
        scale_e4m3 = _quant_e4m3(ideal / per_tensor) * per_tensor  # (n_rows,1)
        scale_e4m3 = scale_e4m3.clamp(min=1e-12)
        code = blk / scale_e4m3
        out[:, start:stop] = _round_to_e2m1(code) * scale_e4m3
    return out.reshape(x.shape).to(orig_dtype)


class _ActQuantPreHook:
    """forward_pre_hook that NVFP4-quantizes a Linear's input activation (the A4
    half of W4A4). ``rotate`` must match the weight's rotation so the Hadamard
    cancels in the matmul."""

    def __init__(self, rotate: bool = False):
        self.rotate = rotate

    def __call__(self, module: nn.Module, args):
        if not args:
            return args
        x = args[0]
        return (nvfp4_quantize_last_dim(x, rotate=self.rotate),) + tuple(args[1:])


def collect_frozen_base_linears(net, island_start_idx: int) -> list[nn.Linear]:
    """Every ``nn.Linear`` inside the FROZEN base blocks ``[0 .. island_start-1]``.

    The island (trainable, last block) and the lm_head tail are deliberately left
    in BF16: the island is what the optimiser trains (must stay high-precision per
    the "grown correctly MUST improve" principle), and the head is tiny. This is
    the exact surface the real frozen-base FP4 forward would cover.
    """
    linears: list[nn.Linear] = []
    for blk in list(net.blocks)[:island_start_idx]:
        for mod in blk.modules():
            if isinstance(mod, nn.Linear):
                linears.append(mod)
    return linears


def collect_frozen_base_linears_tagged(
    net, island_start_idx: int, *, fragile_mixer_names=("SoftmaxAttention",)
) -> list[tuple[nn.Linear, bool]]:
    """Like ``collect_frozen_base_linears`` but tags each Linear with whether its
    OWNING base block contains a fragile mixer (softmax attention by default).

    The pre-flight found the W4A4 damage localises to softmax-attention activation
    quant (outlier / massive-activation). Tagging lets an arm keep those blocks'
    ACTIVATIONS in bf16 (weights still quantized) -- the cheap stand-in for the
    Hadamard-rotation mitigation the real recipe would use.
    """
    tagged: list[tuple[nn.Linear, bool]] = []
    for blk in list(net.blocks)[:island_start_idx]:
        type_names = {type(m).__name__ for m in blk.modules()}
        fragile = any(name in type_names for name in fragile_mixer_names)
        for mod in blk.modules():
            if isinstance(mod, nn.Linear):
                tagged.append((mod, fragile))
    return tagged


def balanced_frozen_base_specs(
    net, island_start_idx: int, *, fragile_mixer_names=("SoftmaxAttention",)
) -> list[tuple[nn.Linear, bool, bool]]:
    """The empirically-chosen BALANCED (least-harm, real-benefit) NVFP4 policy.

    Pre-flight verdict (dim448/16L, `results/preflight_base_degradation.json`):
      * activation quant (A4) is what wrecks CE -- naive W4A4 is +1.71, block-
        Hadamard did NOT fix it (needs full-dim QuaRot rotation, a separate job);
      * so this policy does WEIGHT-ONLY NVFP4 (no A4, no rotation) and only on the
        FP4-robust blocks (everything except softmax attention, whose
        massive-activation channels also make its weights the least forgiving);
      * result: base-forward ΔCE +0.29 (vs +0.66 all-weight-only, +1.71 W4A4),
        activation risk zero, still 65/87 base linears in FP4 -> real frozen-base
        VRAM saving that GROWS with scale (CLAUDE.md §2.5).

    Returns ``(linear, quantize_activations=False, rotate=False)`` for each robust
    base linear; softmax blocks are omitted (stay BF16). Feed to ``apply_nvfp4``.
    """
    specs: list[tuple[nn.Linear, bool, bool]] = []
    for lin, fragile in collect_frozen_base_linears_tagged(
        net, island_start_idx, fragile_mixer_names=fragile_mixer_names
    ):
        if not fragile:
            specs.append((lin, False, False))
    return specs


def apply_nvfp4(specs: list[tuple[nn.Linear, bool, bool]]) -> list:
    """Apply NVFP4 to a list of ``(linear, quantize_activations, rotate)`` specs.

    Each linear's WEIGHT is quantized in place exactly ONCE (base is frozen), with
    the same ``rotate`` flag as its activation hook so the Hadamard cancels in the
    matmul. ``quantize_activations=False`` on a spec gives that linear W4A16
    (weight-only). Returns the activation-hook handles (call ``.remove()`` to
    restore). Per-linear specs are what make a sensitivity-gated mixed-precision
    policy expressible without any double-quantisation.

    Weight quantization is NOT reversible here -- reload the checkpoint for a
    clean base.
    """
    hooks = []
    with torch.no_grad():
        for lin, quant_act, rotate in specs:
            lin.weight.data.copy_(
                nvfp4_quantize_last_dim(lin.weight.data, rotate=rotate)
            )
            if quant_act:
                hooks.append(
                    lin.register_forward_pre_hook(_ActQuantPreHook(rotate))
                )
    return hooks
