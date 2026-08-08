"""H4 guard: resolve_device must NOT silently fall back to CPU.

The project rule is "no silent CPU": forcing CUDA on a host without it must FAIL
loudly, not quietly return a CPU device (which would make a 'GPU' run train on
CPU undetected). We simulate the CUDA-absent probe with ``monkeypatch`` (the same
device-availability technique the sibling ``test_resolve_device_cuda_falls_back``
uses -- it sets the cuda probe, it does NOT fake the resolver under test), so the
guard is exercised even on a GPU box.
"""

from __future__ import annotations

import pytest

import evolutionai.runtime.device as device_module
from evolutionai.runtime.device import resolve_device


@pytest.mark.unit
def test_forcing_cuda_without_cuda_raises_not_silent_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(device_module.torch.cuda, "is_available", lambda: False)
    monkeypatch.delenv("EVOL_DEVICE", raising=False)
    # prefer='cuda' is an EXPLICIT force; with CUDA absent it must raise, not
    # quietly return a CPU device.
    with pytest.raises(RuntimeError, match="not available"):
        resolve_device(prefer="cuda")
    # And the EVOL_DEVICE-forced form must raise too.
    monkeypatch.setenv("EVOL_DEVICE", "cuda")
    with pytest.raises(RuntimeError, match="not available"):
        resolve_device()
