"""The composition root builds every object `preregistration_d.md` section 3 names.

D says a value that turns out not to be constructible is a recorded failure and
never a silent substitution. This is where that is checked: if the library's
signature moves, the grid stops here rather than three hours into a run.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="the composition root builds a torch model")


@pytest.mark.integration
def test_every_named_object_is_constructed():
    from binding_microscope import instrument

    net = instrument.build_net("size_a", seed=0, device="cpu")
    loop = instrument.build_loop(
        net=net, corpus=None, learning_rate=3e-4, device="cpu")
    record = instrument.loop_record(loop, net)

    assert record["optimizer"] == "AdamW"
    assert record["schedule"] == "Wsd"
    assert record["loss_fn"] == "CrossEntropyLoss"
    assert record["grad_guard"] == "NaNGuardImpl"
    assert record["precision_ctx"] == "None", "D section 3 asks for full fp32, no autocast"
    assert record["accum_steps"] == 1
    assert record["weight_decay"] == 0.0
    assert loop.loss_fn.ignore_index == -100 and loop.loss_fn.reduction == "mean"
    assert record["parameters"] > 0


@pytest.mark.integration
def test_the_schedule_is_the_one_that_was_frozen():
    from binding_microscope import instrument

    net = instrument.build_net("size_a", seed=0, device="cpu")
    loop = instrument.build_loop(net=net, corpus=None, learning_rate=1e-3, device="cpu")
    schedule = loop.schedule
    assert (schedule.warmup, schedule.plateau_end, schedule.total_steps) == (500, 16_000, 20_000)
    assert schedule.lr_at(0) == 0.0
    assert schedule.lr_at(500) == pytest.approx(1e-3)
    assert schedule.lr_at(16_000) == pytest.approx(1e-3)
    assert schedule.lr_at(20_000) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.integration
def test_the_three_sizes_are_ordered_and_distinct():
    from binding_microscope import instrument

    counts = []
    for size in ("size_a", "size_b", "size_c"):
        net = instrument.build_net(size, seed=0, device="cpu")
        counts.append(instrument.parameter_count(net))
    assert counts[0] < counts[1] < counts[2], f"sizes are not ordered: {counts}"


@pytest.mark.integration
def test_the_seed_reaches_the_initialisation():
    from binding_microscope import instrument

    first = instrument.build_net("size_a", seed=0, device="cpu")
    same = instrument.build_net("size_a", seed=0, device="cpu")
    other = instrument.build_net("size_a", seed=1, device="cpu")
    a = torch.cat([p.detach().flatten() for p in first.parameters()])
    b = torch.cat([p.detach().flatten() for p in same.parameters()])
    c = torch.cat([p.detach().flatten() for p in other.parameters()])
    assert torch.equal(a, b), "the same seed must give the same initialisation"
    assert not torch.equal(a, c), "a different seed must give a different initialisation"
