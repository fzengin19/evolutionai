"""CrossEntropyLoss property tests (plan §3.6, Phase 4)."""

from __future__ import annotations

import pytest
import torch
from evolutionai.training import losses as _losses_module
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


def _cross_entropy_cls() -> type:
    cls = getattr(_losses_module, "CrossEntropyLoss", None)
    if cls is None:
        pytest.skip(
            f"Phase 4 Wave 1 not yet implemented: {_losses_module.__name__}.CrossEntropyLoss"
        )
    return cls


@given(
    batch_size=st.integers(min_value=1, max_value=6),
    vocab_size=st.integers(min_value=3, max_value=12),
)
@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@pytest.mark.properties
def test_cross_entropy_matches_negative_log_prob_of_correct_token(
    batch_size: int, vocab_size: int
) -> None:
    cross_entropy_cls = _cross_entropy_cls()
    torch.manual_seed(0)
    logits = torch.randn(batch_size, vocab_size, requires_grad=True)
    targets = torch.randint(0, vocab_size, (batch_size,))
    loss = cross_entropy_cls(reduction="mean")
    out = loss.forward(logits, targets)
    log_probs = torch.log_softmax(logits, dim=-1)
    expected = -log_probs.gather(1, targets.unsqueeze(1)).mean().item()
    assert out.scalar == pytest.approx(expected, rel=1e-5, abs=1e-6)


@given(
    batch_size=st.integers(min_value=1, max_value=6),
    vocab_size=st.integers(min_value=3, max_value=12),
)
@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@pytest.mark.properties
def test_cross_entropy_gradient_sums_to_zero(batch_size: int, vocab_size: int) -> None:
    cross_entropy_cls = _cross_entropy_cls()
    torch.manual_seed(1)
    logits = torch.randn(batch_size, vocab_size, requires_grad=True)
    targets = torch.randint(0, vocab_size, (batch_size,))
    loss = cross_entropy_cls(reduction="mean")
    out = loss.forward(logits, targets)
    out.scalar_tensor.backward()
    grad_sum = logits.grad.sum(dim=-1)
    assert torch.allclose(grad_sum, torch.zeros_like(grad_sum), atol=1e-5)
