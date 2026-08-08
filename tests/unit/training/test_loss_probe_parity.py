"""§10.b: the VRAM probe and the live train step share ONE forward/loss
path (``evolutionai.training.loop.forward_and_loss``).

These tests pin the shared helper's contract on CPU/fp32 so a future edit
cannot let the probe drift away from production (the divergence the
second-agent draft would have shipped: loss-inside-autocast,
``out.backward()`` on a ``LossOutput``, missing reshape).
"""

from __future__ import annotations

import pytest
import torch

from evolutionai.core.types import LossOutput
from evolutionai.training.losses import CrossEntropyLoss
from evolutionai.training.loop import forward_and_loss


class _RecordingNet(torch.nn.Module):
    """Tiny LM that records the forward kwargs it was called with."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(8, 4)
        self.lm_head = torch.nn.Linear(4, 8)
        self.calls: list[dict] = []

    def forward(
        self,
        x: torch.Tensor,
        return_hidden: bool = False,
        checkpoint_blocks: bool = False,
    ) -> torch.Tensor:
        self.calls.append(
            {"return_hidden": return_hidden, "checkpoint_blocks": checkpoint_blocks}
        )
        hidden = self.embed(x)
        if return_hidden:
            return hidden
        return self.lm_head(hidden)


@pytest.mark.unit
def test_default_path_matches_manual_cross_entropy() -> None:
    """perf_fast=False: helper output equals a manual CE on the logits,
    and the net is called WITHOUT the fused-path kwargs."""
    net = _RecordingNet()
    x = torch.zeros((2, 4), dtype=torch.long)
    y = torch.zeros((2, 4), dtype=torch.long)

    out, fwd = forward_and_loss(
        net, x, y,
        perf_fast=False,
        loss_fn=CrossEntropyLoss(),
        autocast_dtype=None,
        device="cpu",
    )

    assert isinstance(out, LossOutput)
    logits = net.lm_head(net.embed(x)).reshape(-1, 8)
    ref = torch.nn.functional.cross_entropy(logits.float(), y.reshape(-1))
    assert out.scalar_tensor.detach().item() == pytest.approx(ref.item(), rel=1e-5)
    assert net.calls[-1] == {"return_hidden": False, "checkpoint_blocks": False}


@pytest.mark.unit
def test_perf_fast_path_uses_hidden_and_checkpoint_blocks() -> None:
    """perf_fast=True: the net is called with return_hidden=True +
    checkpoint_blocks=True and the loss receives the lm_head weight (the
    fused path). A fake loss isolates the FORWARD contract from the
    CUDA-oriented Liger kernel."""
    net = _RecordingNet()
    captured: dict = {}

    def fake_loss(logits_or_hidden, targets, *, lm_head_weight=None):
        captured["lm_head_weight_passed"] = lm_head_weight is not None
        captured["hidden_dim"] = int(logits_or_hidden.size(-1))
        return LossOutput(
            scalar_tensor=logits_or_hidden.sum() * 0.0,
            scalar=0.0,
            per_token=0.0,
            extras={},
            token_count=1,
        )

    x = torch.zeros((2, 4), dtype=torch.long)
    y = torch.zeros((2, 4), dtype=torch.long)

    out, fwd = forward_and_loss(
        net, x, y,
        perf_fast=True,
        loss_fn=fake_loss,
        autocast_dtype=None,
        device="cpu",
    )

    assert isinstance(out, LossOutput)
    assert net.calls[-1] == {"return_hidden": True, "checkpoint_blocks": True}
    assert captured["lm_head_weight_passed"] is True
    # The hidden state (dim 4), not the projected logits (dim 8), reaches
    # the fused loss.
    assert captured["hidden_dim"] == 4


@pytest.mark.unit
def test_train_loop_compute_loss_delegates_to_shared_helper() -> None:
    """The probe (via forward_and_loss) and the live step (via
    TrainLoopImpl._compute_loss -> forward_and_loss) produce the SAME
    scalar on identical inputs -- proving the single shared path."""
    net = _RecordingNet()
    x = torch.zeros((2, 4), dtype=torch.long)
    y = torch.zeros((2, 4), dtype=torch.long)
    loss_fn = CrossEntropyLoss()

    probe_out, _ = forward_and_loss(
        net, x, y,
        perf_fast=False,
        loss_fn=loss_fn,
        autocast_dtype=None,
        device="cpu",
    )

    # Minimal TrainLoopImpl wired around the same net/loss on CPU.
    from evolutionai.training.loop import TrainLoopImpl

    class _OneBatchCorpus:
        batch_size = 2

        def random_batch(self, batch_size, rng):
            del rng
            return (
                [[0] * 4 for _ in range(int(batch_size))],
                [[0] * 4 for _ in range(int(batch_size))],
            )

    class _NoopSchedule:
        def lr_at(self, step: int) -> float:
            del step
            return 0.0

    loop = TrainLoopImpl(
        net=net,
        corpus=_OneBatchCorpus(),
        optimizer=torch.optim.SGD(net.parameters(), lr=0.0),
        schedule=_NoopSchedule(),
        loss_fn=loss_fn,
        grad_guard=None,
        device="cpu",
    )
    loop_out, _ = loop._compute_loss(x, y)

    assert loop_out.scalar_tensor.detach().item() == pytest.approx(
        probe_out.scalar_tensor.detach().item(), rel=1e-6
    )
