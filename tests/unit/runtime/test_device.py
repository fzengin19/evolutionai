"""Runtime device selection tests (layer 1; plan §3.6, §3.9)."""

from __future__ import annotations

import pytest
import torch
from evolutionai.runtime import device as device_module
from evolutionai.runtime.device import (
    default_device,
    reset_default_device,
    resolve_device,
    to_device,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(autouse=True)
def _reset_cache() -> None:
    """Each test starts with an empty device cache."""
    reset_default_device()


@pytest.mark.unit
def test_resolve_device_auto_returns_cuda_when_available() -> None:
    """resolve_device honors CUDA availability on this machine."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    assert resolve_device().type == "cuda"


@pytest.mark.unit
def test_resolve_device_honours_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """EVOL_DEVICE=cpu forces CPU even when CUDA is available."""
    monkeypatch.setenv("EVOL_DEVICE", "cpu")
    assert resolve_device().type == "cpu"


@pytest.mark.unit
def test_resolve_device_honours_explicit_prefer() -> None:
    """Explicit prefer overrides env."""
    assert resolve_device(prefer="cuda").type == "cuda"


@pytest.mark.unit
def test_resolve_device_rejects_unknown_prefer() -> None:
    """Strict mode: unknown prefer strings raise."""
    with pytest.raises(ValueError, match="unsupported prefer"):
        resolve_device(prefer="tpu")


@pytest.mark.unit
def test_resolve_device_cuda_falls_back_when_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    """If CUDA is requested but unavailable, fall back to CPU."""
    monkeypatch.setattr(device_module.torch.cuda, "is_available", lambda: False)
    monkeypatch.delenv("EVOL_DEVICE", raising=False)
    assert resolve_device().type == "cpu"


@pytest.mark.unit
def test_default_device_caches_resolution() -> None:
    """default_device returns the same object on repeated calls."""
    first = default_device()
    second = default_device()
    assert first == second


@pytest.mark.unit
def test_default_device_is_cuda_on_this_machine() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    assert default_device().type == "cuda"


@pytest.mark.unit
def test_reset_default_device_clears_cache() -> None:
    """reset_default_device forces a fresh probe."""
    before = default_device()
    reset_default_device()
    after = default_device()
    assert before == after


@pytest.mark.unit
def test_to_device_moves_tensor_to_target() -> None:
    """to_device relocates a CPU tensor to the active device."""
    tensor = torch.zeros(4, 4)
    moved = to_device(tensor)
    assert moved.device.type == DEVICE


@pytest.mark.unit
def test_to_device_is_idempotent_when_already_on_device() -> None:
    """Repeated to_device calls return objects already on the target."""
    tensor = torch.zeros(2, 2, device=default_device())
    moved = to_device(tensor)
    assert moved.device == tensor.device


@pytest.mark.unit
def test_to_device_recurses_into_dict() -> None:
    """to_device walks dict values."""
    payload = {"a": torch.zeros(2), "b": torch.ones(2)}
    moved = to_device(payload)
    assert moved["a"].device.type == DEVICE
    assert moved["b"].device.type == DEVICE


@pytest.mark.unit
def test_to_device_recurses_into_list_and_tuple() -> None:
    """to_device preserves list vs tuple container types."""
    list_in = [torch.zeros(2)]
    tuple_in = (torch.zeros(2),)
    moved_list = to_device(list_in)
    moved_tuple = to_device(tuple_in)
    assert isinstance(moved_list, list)
    assert isinstance(moved_tuple, tuple)
    assert moved_list[0].device.type == DEVICE
    assert moved_tuple[0].device.type == DEVICE


@pytest.mark.unit
def test_to_device_explicit_device_argument() -> None:
    """An explicit device argument overrides default_device."""
    tensor = torch.zeros(2)
    moved = to_device(tensor, device=DEVICE)
    assert moved.device.type == DEVICE


@pytest.mark.unit
def test_to_device_returns_non_tensor_unchanged() -> None:
    """Non-tensor, non-module objects pass through unchanged."""
    obj = 42
    assert to_device(obj) == 42