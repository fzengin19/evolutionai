"""§10.b: the opt-in best-effort determinism helper is CPU-safe and
idempotent."""

from __future__ import annotations

import pytest
import torch

from evolutionai.runtime.determinism import set_best_effort_determinism


@pytest.mark.unit
def test_set_best_effort_determinism_is_cpu_safe() -> None:
    """Callable on a CPU-only host without raising; sets the cudnn flags."""
    set_best_effort_determinism(123)

    if hasattr(torch.backends, "cudnn"):
        assert torch.backends.cudnn.deterministic is True
        assert torch.backends.cudnn.benchmark is False


@pytest.mark.unit
def test_set_best_effort_determinism_is_idempotent_and_seeds() -> None:
    """Same seed twice -> same RNG stream; calling it is reproducible."""
    set_best_effort_determinism(7)
    a = torch.rand(4)
    set_best_effort_determinism(7)
    b = torch.rand(4)

    assert torch.equal(a, b)
