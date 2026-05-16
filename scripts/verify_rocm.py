"""Faz 0 smoke verification — 5 checks for ROCm + PyTorch readiness.

Master plan §3 Adım 9. Returns a dict so the same logic can be called from
the FastAPI route and from the CLI.

The five checks:
  1. torch.cuda.is_available() returns True (HIP backend exposed as 'cuda')
  2. GPU name + total/free VRAM visible via torch.cuda
  3. FP16 matmul produces no NaN/Inf (small 256x256 @ 256x256)
  4. torch.amp.GradScaler can be instantiated
  5. SDPA causal call on the GPU returns finite tensors

Each check returns {"name": str, "ok": bool, "detail": str, "elapsed_ms": float}.
The top-level dict also carries env info (rocm-smi, gfx target, torch version).
"""
from __future__ import annotations

import os
import subprocess
import time
import traceback
from typing import Any


def _timed(fn):
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            ok, detail = fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            ok = False
            detail = f"{type(exc).__name__}: {exc}\n" + traceback.format_exc(limit=2)
        return {
            "name": fn.__name__.removeprefix("check_"),
            "ok": bool(ok),
            "detail": str(detail),
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }
    return wrapper


@_timed
def check_torch_cuda_available() -> tuple[bool, str]:
    import torch
    available = bool(torch.cuda.is_available())
    if not available:
        return False, (
            "torch.cuda.is_available() == False. ROCm device not exposed.\n"
            f"torch={torch.__version__}, hip={getattr(torch.version, 'hip', None)}"
        )
    return True, f"torch={torch.__version__}, hip={getattr(torch.version, 'hip', None)}, count={torch.cuda.device_count()}"


@_timed
def check_gpu_visible() -> tuple[bool, str]:
    import torch
    name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    total_gb = props.total_memory / (1024**3)
    free_b, total_b = torch.cuda.mem_get_info(0)
    free_gb = free_b / (1024**3)
    return True, f"{name} | total={total_gb:.2f} GB, free={free_gb:.2f} GB"


@_timed
def check_fp16_matmul_finite() -> tuple[bool, str]:
    import torch
    dev = torch.device("cuda")
    a = torch.randn(256, 256, dtype=torch.float16, device=dev)
    b = torch.randn(256, 256, dtype=torch.float16, device=dev)
    c = a @ b
    torch.cuda.synchronize()
    has_nan = bool(torch.isnan(c).any())
    has_inf = bool(torch.isinf(c).any())
    if has_nan or has_inf:
        return False, f"FP16 matmul NaN={has_nan}, Inf={has_inf}"
    return True, f"FP16 256x256 matmul finite (sample={c[0, 0].item():.4f})"


@_timed
def check_grad_scaler() -> tuple[bool, str]:
    import torch
    try:
        scaler = torch.amp.GradScaler("cuda")
    except TypeError:
        scaler = torch.amp.GradScaler()
    return True, f"GradScaler init_scale={scaler.get_scale()}"


@_timed
def check_sdpa_causal() -> tuple[bool, str]:
    import torch
    from torch.nn.functional import scaled_dot_product_attention as sdpa
    dev = torch.device("cuda")
    b, h, s, d = 1, 4, 64, 32
    q = torch.randn(b, h, s, d, dtype=torch.float16, device=dev)
    k = torch.randn(b, h, s, d, dtype=torch.float16, device=dev)
    v = torch.randn(b, h, s, d, dtype=torch.float16, device=dev)
    out = sdpa(q, k, v, is_causal=True)
    torch.cuda.synchronize()
    if not torch.isfinite(out).all():
        return False, "SDPA output contains NaN/Inf"
    return True, f"SDPA causal output shape={tuple(out.shape)}, dtype={out.dtype}"


def _rocm_smi_summary() -> str:
    """Best-effort summary of GPU state via rocm-smi; non-fatal if missing."""
    try:
        out = subprocess.run(
            ["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--showtemp"],
            capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() or out.stderr.strip()
    except FileNotFoundError:
        return "rocm-smi not found on PATH"
    except Exception as exc:  # noqa: BLE001
        return f"rocm-smi error: {exc}"


def _rocminfo_gfx() -> str:
    try:
        out = subprocess.run(
            ["rocminfo"], capture_output=True, text=True, timeout=5,
        )
        for line in out.stdout.splitlines():
            stripped = line.strip()
            if stripped.startswith("Name:") and "gfx" in stripped:
                return stripped
        return "no gfx target found in rocminfo output"
    except FileNotFoundError:
        return "rocminfo not found on PATH"
    except Exception as exc:  # noqa: BLE001
        return f"rocminfo error: {exc}"


def _check_alloc_conf() -> list[str]:
    """Warn if PYTORCH_HIP_ALLOC_CONF lacks any of the master plan §14A.1 keys."""
    from mind.runtime_env import ALLOC_CONF

    warnings: list[str] = []
    actual = os.environ.get("PYTORCH_HIP_ALLOC_CONF", "")
    required_keys = {part.split(":", 1)[0] for part in ALLOC_CONF.split(",")}
    present_keys = {part.split(":", 1)[0] for part in actual.split(",") if ":" in part}
    missing = required_keys - present_keys
    if missing:
        warnings.append(
            f"PYTORCH_HIP_ALLOC_CONF missing keys: {sorted(missing)}; "
            f"expected '{ALLOC_CONF}', got '{actual}'"
        )
    return warnings


def run_all() -> dict[str, Any]:
    """Run every check; never raises. Returns a JSON-serializable dict."""
    env = {
        "HSA_OVERRIDE_GFX_VERSION": os.environ.get("HSA_OVERRIDE_GFX_VERSION", ""),
        "PYTORCH_HIP_ALLOC_CONF": os.environ.get("PYTORCH_HIP_ALLOC_CONF", ""),
        "HIP_VISIBLE_DEVICES": os.environ.get("HIP_VISIBLE_DEVICES", ""),
        "PYTORCH_TUNABLEOP_ENABLED": os.environ.get("PYTORCH_TUNABLEOP_ENABLED", ""),
    }
    info: dict[str, Any] = {
        "env": env,
        "env_warnings": _check_alloc_conf(),
        "rocminfo": _rocminfo_gfx(),
        "rocm_smi": _rocm_smi_summary(),
        "checks": [],
        "all_ok": False,
        "summary": "",
    }

    try:
        import torch
        info["torch_version"] = torch.__version__
        info["torch_hip"] = getattr(torch.version, "hip", None)
    except Exception as exc:  # noqa: BLE001
        info["torch_version"] = None
        info["torch_hip"] = None
        info["checks"] = [{
            "name": "import_torch",
            "ok": False,
            "detail": f"{type(exc).__name__}: {exc}",
            "elapsed_ms": 0.0,
        }]
        info["summary"] = "0/5 — torch import failed"
        return info

    checks = [
        check_torch_cuda_available(),
        check_gpu_visible(),
        check_fp16_matmul_finite(),
        check_grad_scaler(),
        check_sdpa_causal(),
    ]
    info["checks"] = checks
    passed = sum(1 for c in checks if c["ok"])
    info["all_ok"] = passed == len(checks)
    info["summary"] = f"{passed}/{len(checks)} checks passed"
    return info


def main() -> int:
    import json
    result = run_all()
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
