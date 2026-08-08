"""GradGuard NaN-isolation tests (plan §3.6, invariant #4, Phase 4).

The canonical shield is ``clip``: the train loop calls
``clip(params, max_norm)`` immediately before ``optimizer.step``. When
any parameter gradient is non-finite, ``clip`` zeroes the entire
gradient vector so the optimiser applies a finite step; otherwise it
returns the post-clip total norm.

Adversarial coverage required by the Phase 4 fix-forward:

- A real ``backward`` + ``clip`` + ``optimizer.step`` cycle with a
  NaN gradient injected AFTER backward must leave every parameter
  tensor finite (invariant #4, real path).
- The forward predicate ``check_forward`` is exercised in isolation.
- ``clip`` itself is NaN-safe.
- ``attach`` records the tracked module id (no-op registration;
  the contract no longer exposes a backward hook).
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from evolutionai.training import grad_guard as _grad_guard_module

DIM = 8
SEED = 42


def _guard_cls() -> type:
    cls = getattr(_grad_guard_module, "NaNGuardImpl", None)
    if cls is None:
        pytest.skip(
            f"Phase 4 Wave 1 not yet implemented: {_grad_guard_module.__name__}.NaNGuardImpl"
        )
    return cls


class _TinyNet(nn.Module):
    def __init__(self, dim: int = DIM) -> None:
        super().__init__()
        torch.manual_seed(SEED)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


def _input(seed: int = SEED, dim: int = DIM) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(2, dim, generator=gen)


def test_attach_records_module_id() -> None:
    guard_cls = _guard_cls()
    net = _TinyNet()
    guard = guard_cls()
    guard.attach(net)
    assert id(net) in guard._attached


def test_check_forward_true_on_nan_input() -> None:
    guard_cls = _guard_cls()
    guard = guard_cls()
    x = torch.tensor([1.0, float("nan"), 2.0])
    assert guard.check_forward(x) is True


def test_check_forward_true_on_inf_input() -> None:
    guard_cls = _guard_cls()
    guard = guard_cls()
    x = torch.tensor([1.0, float("inf"), 2.0])
    assert guard.check_forward(x) is True


def test_check_forward_false_on_finite_input() -> None:
    guard_cls = _guard_cls()
    guard = guard_cls()
    x = torch.tensor([1.0, 2.0, 3.0])
    assert guard.check_forward(x) is False


def test_clip_finite_gradients_returns_norm_le_max() -> None:
    guard_cls = _guard_cls()
    net = _TinyNet()
    x = _input()
    net(x).sum().backward()
    params = [p for p in net.parameters() if p.grad is not None]
    guard = guard_cls()
    returned_norm = guard.clip(params, max_norm=1.0)
    assert returned_norm <= 1.0 + 1e-6
    assert torch.isfinite(torch.tensor(returned_norm))


def test_clip_nan_gradients_returns_sentinel_and_zeroes_grads() -> None:
    """Plan §A sentinel contract: ``NaNGuardImpl.clip`` returns the
    ``NONFINITE_SENTINEL`` (``-1.0``) when the gradient is non-finite,
    so the loop can detect the poisoned window WITHOUT a separate
    boolean channel and skip ``optimizer.step()``. The sentinel value
    is intentionally negative -- valid grad norms are never < 0.

    The guard also zeroes the grads (so a subsequent step with zero
    grads is a no-op rather than NaN-poisoning the parameters), but
    the loop must short-circuit on the sentinel BEFORE reaching
    ``optimizer.step()``.
    """
    guard_cls = _guard_cls()
    net = _TinyNet()
    for param in net.parameters():
        param.grad = torch.full_like(param.data, float("nan"))
    params = list(net.parameters())
    guard = guard_cls()
    returned_norm = guard.clip(params, max_norm=1.0)
    assert returned_norm == guard_cls.NONFINITE_SENTINEL
    assert returned_norm < 0.0
    for param in params:
        assert torch.isfinite(param.grad).all()
        assert torch.allclose(param.grad, torch.zeros_like(param.grad))


def test_nan_gradient_neutralised_before_optim_step_keeps_weights_finite() -> None:
    """Adversarial path: real backward -> NaN injection -> clip -> step -> finite weights.

    Models the exact scenario the previous ``register_full_backward_hook``
    claimed to defend against but did not: a poisoned gradient reaching
    ``optimizer.step``. The guard contract is now anchored on ``clip``
    being called immediately before the optimiser step, so this test
    exercises the full adversarial path and asserts that every parameter
    tensor remains finite after ``step``.
    """
    guard_cls = _guard_cls()
    net = _TinyNet()
    optim = torch.optim.SGD(net.parameters(), lr=0.1)

    x = _input()
    net(x).sum().backward()

    for param in net.parameters():
        if param.grad is not None:
            param.grad.fill_(float("nan"))

    guard = guard_cls()
    params = list(net.parameters())
    guard.clip(params, max_norm=1.0)
    optim.step()

    for param in net.parameters():
        assert torch.isfinite(param.data).all(), (
            "NaN gradient leaked into parameter tensor after clip+step"
        )


_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", _DEVICES)
def test_clip_finite_then_poisoned_window(device: str) -> None:
    """One finite window then one poisoned window, TrainLoop-free.

    Finite window: ``clip`` with a huge ``max_norm`` (no clipping) must
    return the pre-clip total norm equal to the ``torch.nn.utils.
    clip_grad_norm_`` reference within tolerance. Poisoned window: a
    single NaN grad must make ``clip`` return the sentinel and zero
    every gradient tensor.
    """
    guard_cls = _guard_cls()
    guard = guard_cls()

    # Finite window.
    net = _TinyNet().to(device)
    x = _input().to(device)
    net(x).sum().backward()
    params = [p for p in net.parameters() if p.grad is not None]
    # clip_grad_norm_ reads ``.grad`` off each object and mutates in
    # place, so build carrier tensors holding cloned grads.
    ref_params: list[torch.Tensor] = []
    for p in params:
        carrier = torch.zeros_like(p)
        carrier.grad = p.grad.detach().clone()
        ref_params.append(carrier)
    ref_norm = float(torch.nn.utils.clip_grad_norm_(ref_params, max_norm=1e9))
    returned = guard.clip(params, max_norm=1e9)
    assert abs(returned - ref_norm) <= 1e-6 * max(1.0, ref_norm)

    # Poisoned window: inject a single NaN into one gradient.
    net2 = _TinyNet().to(device)
    net2(x).sum().backward()
    params2 = [p for p in net2.parameters() if p.grad is not None]
    params2[1].grad.view(-1)[0] = float("nan")
    poisoned = guard.clip(params2, max_norm=1.0)
    assert poisoned == guard_cls.NONFINITE_SENTINEL
    for param in params2:
        assert torch.isfinite(param.grad).all()
        assert int(torch.count_nonzero(param.grad)) == 0


@pytest.mark.parametrize("device", _DEVICES)
def test_clip_clean_performs_single_host_sync(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A clean ``clip`` over 20 params must materialise to the host once.

    Counts every ``Tensor.item``/``Tensor.tolist`` call during the clean
    path by wrapping the real methods; the folded on-device accumulation
    leaves exactly ONE host read (the batched ``.tolist``).
    """
    guard_cls = _guard_cls()
    guard = guard_cls()

    gen = torch.Generator().manual_seed(SEED)
    params: list[torch.Tensor] = []
    for _ in range(20):
        p = torch.zeros(DIM, DIM, device=device)
        p.grad = torch.randn(DIM, DIM, generator=gen).to(device)
        params.append(p)

    counter = {"n": 0}
    real_item = torch.Tensor.item
    real_tolist = torch.Tensor.tolist

    def counting_item(self, *a, **k):  # type: ignore[no-untyped-def]
        counter["n"] += 1
        return real_item(self, *a, **k)

    def counting_tolist(self, *a, **k):  # type: ignore[no-untyped-def]
        counter["n"] += 1
        return real_tolist(self, *a, **k)

    monkeypatch.setattr(torch.Tensor, "item", counting_item)
    monkeypatch.setattr(torch.Tensor, "tolist", counting_tolist)

    returned = guard.clip(params, max_norm=1e9)

    assert counter["n"] == 1
    assert returned >= 0.0
