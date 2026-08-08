"""Precision context enforces invariant #10 (bf16 ⇒ scaler closed)."""

from __future__ import annotations

import pytest
import torch
from evolutionai.core.types.records import PrecisionContext, PrecisionKind
from evolutionai.training.precision import (
    autocast_dtype,
    scaler_policy_for_kind,
)


def _policy_for(kind: PrecisionKind) -> tuple[bool, object | None]:
    """Return ``(scaler_enabled, factory)`` for the given kind."""
    return scaler_policy_for_kind(kind)


def test_bf16_never_constructs_grad_scaler(monkeypatch):
    """Invariant #10: bf16 ⇒ scaler closed.

    Patch ``torch.cuda.amp.GradScaler`` to raise if called. Build a
    BF16 scaler policy. Verify no factory is returned and no
    GradScaler is constructed even if the factory is invoked.
    """
    constructed: list[bool] = []

    class _Sentinel:
        def __init__(self, *args, **kwargs):
            constructed.append(True)
            raise AssertionError("GradScaler must not be constructed under BF16")

    monkeypatch.setattr(torch.cuda.amp, "GradScaler", _Sentinel)
    enabled, factory = _policy_for(PrecisionKind.BF16)
    assert enabled is False
    assert factory is None
    assert constructed == []


def test_fp16_returns_grad_scaler_factory():
    enabled, factory = _policy_for(PrecisionKind.FP16)
    assert enabled is True
    assert factory is not None
    ctor = factory()
    assert ctor is torch.cuda.amp.GradScaler
    scaler = ctor(enabled=True)
    assert scaler is not None


def test_fp32_no_scaler():
    enabled, factory = _policy_for(PrecisionKind.FP32)
    assert enabled is False
    assert factory is None


@pytest.mark.parametrize("kind", [PrecisionKind.FP32, PrecisionKind.BF16, PrecisionKind.FP16])
def test_all_kinds_round_trip(kind):
    enabled, _ = _policy_for(kind)
    if kind == PrecisionKind.FP16:
        assert enabled is True
    else:
        assert enabled is False


def test_autocast_dtype_bf16_returns_bfloat16():
    ctx = PrecisionContext(kind=PrecisionKind.BF16, scaler_enabled=False, scaler=None)
    assert autocast_dtype(ctx) is torch.bfloat16


def test_autocast_dtype_fp16_returns_float16():
    ctx = PrecisionContext(kind=PrecisionKind.FP16, scaler_enabled=True, scaler=None)
    assert autocast_dtype(ctx) is torch.float16


def test_autocast_dtype_fp32_returns_none():
    ctx = PrecisionContext(kind=PrecisionKind.FP32, scaler_enabled=False, scaler=None)
    assert autocast_dtype(ctx) is None


def test_autocast_dtype_none_context_returns_none():
    assert autocast_dtype(None) is None


@pytest.mark.properties
def test_precision_policy_is_metadata_only():
    """The policy module exposes metadata + factory; never instantiates a context."""
    bf16_enabled, bf16_factory = _policy_for(PrecisionKind.BF16)
    assert bf16_enabled is False
    assert bf16_factory is None
