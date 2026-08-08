"""TrainLoop LR / global-step correctness (audit fix-forward, task 1).

Locks the SCHEDULED path contract (production runs sf_normuon / schedule=None, so
these are latent-until-scheduled bugs -- the tests are the guard):

  * repeated run_segment(steps=1) advances the GLOBAL schedule step monotonically
    (the offset auto-advances), instead of querying step 0/1 forever;
  * per-group LR intent is PRESERVED via group_scale(group_tag, step) -- the "new"
    group follows the ramp, the "old" group stays at base, neither is flattened to a
    uniform base_lr;
  * the sf_normuon (schedule=None) path is byte-identical: LRs are never touched.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from evolutionai.core.interfaces.schedule import LRSchedule

DIM = 16
VOCAB = 64
SEQ = 16


def _net() -> torch.nn.Module:
    from evolutionai.core.types.kuark import AxisKind, KuarkConfig
    from evolutionai.model.builder import ModelBuilder
    cfg = KuarkConfig(
        position_kind=AxisKind.POSITION, attention_kind=AxisKind.ATTENTION,
        ffn_kind=AxisKind.FFN, norm_kind=AxisKind.NORM, cross_kind=AxisKind.CROSS,
        n_layers=2, dim=DIM, n_heads=2, head_dim=8, ffn_hidden_dim=4 * DIM,
        vocab_size=VOCAB, max_seq_len=32)
    return ModelBuilder().build(cfg)


class _Corpus:
    seq_len = SEQ
    batch_size = 2

    def __init__(self) -> None:
        rng = np.random.default_rng(0)
        self._t = rng.integers(0, VOCAB, size=(2, SEQ), dtype=np.int64)

    def random_batch(self, batch_size, rng):
        del rng
        x = self._t[:batch_size]
        return x, np.roll(x, -1, axis=1)


class _RecordingSchedule(LRSchedule):
    """Linear lr_at that RECORDS every queried step, so a test can assert the
    schedule sees monotonically increasing global steps (not 0 forever)."""

    def __init__(self) -> None:
        self.lr_steps: list[int] = []
        self.scale_calls: list[tuple[str, int]] = []

    def lr_at(self, step: int) -> float:
        self.lr_steps.append(int(step))
        return 0.001 * (int(step) + 1)   # strictly increasing in step

    def group_scale(self, group_tag: str, step: int) -> float:
        self.scale_calls.append((group_tag, int(step)))
        if group_tag == "new":
            return min(1.0, int(step) / 10.0)   # ramps 0 -> 1 over 10 steps
        return 1.0


def _loop(net, corpus, optimizer, schedule):
    from evolutionai.training.grad_guard import NaNGuard
    from evolutionai.training.loop import TrainLoopImpl
    from evolutionai.training.losses import CrossEntropyLoss
    return TrainLoopImpl(
        net=net, corpus=corpus, optimizer=optimizer, schedule=schedule,
        loss_fn=CrossEntropyLoss(), grad_guard=NaNGuard(), device="cpu")


@pytest.mark.integration
def test_repeated_run_segment_advances_global_step() -> None:
    """Three run_segment(steps=1) calls WITHOUT set_step_offset must query the
    schedule at increasing global steps and advance the offset -- not step 0."""
    from evolutionai.training.optimizer.adamw import AdamWFactory
    net, corpus = _net(), _Corpus()
    sched = _RecordingSchedule()
    loop = _loop(net, corpus, AdamWFactory().build(net, lr=0.001), sched)

    lrs = []
    for _ in range(3):
        loop.run_segment(steps=1)
        lrs.append(loop.optimizer.param_groups[0]["lr"])

    # The offset advanced by 1 each segment (0 -> 3), so the per-step LR query
    # landed on steps 1, 2, 3 -- strictly increasing, never stuck at 0/1.
    assert loop._step_offset == 3
    assert lrs[0] < lrs[1] < lrs[2], f"LR not monotonic across segments: {lrs}"
    # The schedule genuinely saw increasing steps (proof it is not step-0-forever).
    assert max(sched.lr_steps) >= 3


@pytest.mark.integration
def test_group_scale_preserved_not_clobbered() -> None:
    """A two-group optimizer (old + new) must get PER-GROUP LRs: old at base, new
    ramped by group_scale -- not both flattened to a uniform base_lr."""
    from evolutionai.training.optimizer.adamw import AdamWFactory
    net, corpus = _net(), _Corpus()
    new_params = {id(p) for p in list(net.parameters())[-1:]}   # last param -> "new"
    opt = AdamWFactory().build(net, lr=0.001, new_params=new_params)
    tags = [g.get("group_tag") for g in opt.param_groups]
    assert "old" in tags and "new" in tags, f"expected old+new groups, got {tags}"

    loop = _loop(net, corpus, opt, _RecordingSchedule())
    loop.run_segment(steps=1)   # offset -> 1; group_scale("new", step) < 1

    by_tag = {g["group_tag"]: g["lr"] for g in loop.optimizer.param_groups}
    assert by_tag["new"] < by_tag["old"], (
        f"new-group ramp was clobbered: new={by_tag['new']} old={by_tag['old']}")
    assert by_tag["old"] > 0.0


@pytest.mark.integration
def test_schedule_none_leaves_lr_untouched_and_advances_offset() -> None:
    """sf_normuon path (schedule=None): param-group LR is byte-identical (never
    written), while the global-step offset still advances (telemetry cadence)."""
    from evolutionai.training.optimizer.adamw import AdamWFactory
    net, corpus = _net(), _Corpus()
    opt = AdamWFactory().build(net, lr=0.001)
    sentinel = 0.4242
    for g in opt.param_groups:
        g["lr"] = sentinel                        # a value NO schedule would produce
    loop = _loop(net, corpus, opt, schedule=None)

    loop.run_segment(steps=2)

    assert all(g["lr"] == sentinel for g in loop.optimizer.param_groups), (
        "schedule=None must not touch param-group LR")
    assert loop._step_offset == 2                 # offset advances even with no schedule
