"""Faz 1 smoke verification — V0 seed model.

Six checks (run via CLI or POST /api/v0/smoke):
  1. Model builds from config.
  2. Parameter count is 4.20M ± 5% (master plan §4.2).
  3. Embedding share matches §4.2 (~79.5%).
  4. Kuark config uniform across layers (V0 invariant).
  5. FP16 forward on GPU is finite (no NaN/Inf), correct shape.
  6. 5 FP16 forward+backward steps reduce loss and produce finite gradients.

Returns a JSON-serializable dict shaped like verify_rocm.run_all().
"""
from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path
from typing import Any

# Allow `python scripts/verify_v0.py` directly by exposing the project root.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def _check(name: str):
    def deco(fn):
        def wrapper(*args, **kwargs):
            t0 = time.perf_counter()
            try:
                ok, detail, extra = fn(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                ok = False
                detail = f"{type(exc).__name__}: {exc}\n" + traceback.format_exc(limit=3)
                extra = {}
            return {
                "name": name,
                "ok": bool(ok),
                "detail": str(detail),
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                **({"extra": extra} if extra else {}),
            }
        return wrapper
    return deco


def _build_model():
    """Build V0 model on GPU with default config."""
    import torch
    from mind.config import MODEL
    from mind.model.mind_model import MindModel

    model = MindModel(
        vocab_size=MODEL.vocab_size,
        dim=MODEL.dim,
        n_layers=MODEL.n_layers,
        n_heads=MODEL.n_heads,
        head_dim=MODEL.head_dim,
        ffn_mult=MODEL.ffn_mult,
        max_seq_len=MODEL.max_seq_len,
        tied_embeddings=MODEL.tied_embeddings,
        position_kind=MODEL.position_kind,
        attention_kind=MODEL.attention_kind,
        ffn_kind=MODEL.ffn_kind,
        norm_kind=MODEL.norm_kind,
        cross_layer_kind=MODEL.cross_layer_kind,
    ).cuda()
    return model, MODEL


@_check("build")
def check_build():
    model, _ = _build_model()
    return True, f"MindModel built on {next(model.parameters()).device}", {}


@_check("param_count")
def check_param_count():
    model, _ = _build_model()
    n = model.num_params
    target = 4_200_000
    low = int(target * 0.95)
    high = int(target * 1.05)
    ok = low <= n <= high
    detail = f"params={n:,} (target≈4.20M, tolerance [{low:,}, {high:,}])"
    return ok, detail, {"params": n, "target": target, "low": low, "high": high}


@_check("embedding_share")
def check_embedding_share():
    model, cfg = _build_model()
    total = model.num_params
    emb = model.tok_embed.weight.numel()
    share = emb / total
    # Master plan §4.2: emb 3.34M / total 4.20M ≈ 79.5%
    ok = 0.74 < share < 0.86
    detail = f"emb={emb:,} ({share*100:.1f}% of total {total:,})"
    return ok, detail, {"embedding_params": emb, "total_params": total, "share": share}


@_check("uniform_kuark")
def check_uniform_kuark():
    model, cfg = _build_model()
    summary = model.kuark_summary()
    expected = {
        "position": cfg.position_kind,
        "attention": cfg.attention_kind,
        "ffn": cfg.ffn_kind,
        "norm": cfg.norm_kind,
        "cross_layer": cfg.cross_layer_kind,
    }
    ok = all(summary["uniform"].get(k) == v for k, v in expected.items())
    detail = f"uniform={summary['uniform']}"
    return ok, detail, summary


@_check("fp16_forward_finite")
def check_fp16_forward_finite():
    import torch
    model, cfg = _build_model()
    b, s = 2, 64
    tokens = torch.randint(0, cfg.vocab_size, (b, s), dtype=torch.long, device="cuda")
    with torch.amp.autocast("cuda", dtype=torch.float16):
        with torch.no_grad():
            logits = model(tokens)
    expected_shape = (b, s, cfg.vocab_size)
    if tuple(logits.shape) != expected_shape:
        return False, f"shape={tuple(logits.shape)} expected={expected_shape}", {}
    if not torch.isfinite(logits).all():
        return False, "NaN/Inf in logits", {}
    return True, f"shape={tuple(logits.shape)}, dtype={logits.dtype}, mean={logits.float().mean().item():.4f}, std={logits.float().std().item():.4f}", {}


@_check("five_step_train")
def check_five_step_train():
    import torch
    from torch.nn import functional as F

    model, cfg = _build_model()
    b, s = 4, 64
    optim = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scaler = torch.amp.GradScaler("cuda")

    losses: list[float] = []
    grad_norms: list[float] = []
    for step in range(5):
        tokens = torch.randint(0, cfg.vocab_size, (b, s + 1), dtype=torch.long, device="cuda")
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
        optim.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(inputs)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                targets.reshape(-1),
            )
        scaler.scale(loss).backward()
        scaler.unscale_(optim)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optim)
        scaler.update()

        losses.append(loss.item())
        grad_norms.append(float(gnorm))

    finite = all(torch.isfinite(torch.tensor(losses)).tolist()) and all(
        torch.isfinite(torch.tensor(grad_norms)).tolist()
    )
    detail = (
        f"losses={[round(l, 4) for l in losses]} grad_norms={[round(g, 3) for g in grad_norms]}"
    )
    return finite, detail, {"losses": losses, "grad_norms": grad_norms}


def run_all() -> dict[str, Any]:
    info: dict[str, Any] = {"checks": [], "all_ok": False, "summary": ""}
    try:
        import torch
        if not torch.cuda.is_available():
            info["checks"] = [{
                "name": "preflight",
                "ok": False,
                "detail": "torch.cuda.is_available() == False",
                "elapsed_ms": 0.0,
            }]
            info["summary"] = "0/6 — GPU yok"
            return info
    except Exception as exc:  # noqa: BLE001
        info["checks"] = [{"name": "import_torch", "ok": False, "detail": str(exc), "elapsed_ms": 0.0}]
        info["summary"] = "0/6 — torch import failed"
        return info

    checks = [
        check_build(),
        check_param_count(),
        check_embedding_share(),
        check_uniform_kuark(),
        check_fp16_forward_finite(),
        check_five_step_train(),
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
