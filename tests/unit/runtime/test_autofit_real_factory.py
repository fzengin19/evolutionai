"""Autofit probes with the RUN's real optimizer factory (plan F0-7).

The probe used to hardcode NormuonFactory; sf_normuon's x/y/z/m/v state
is ~2-3x larger, so the chosen batch could overshoot the VRAM target (or
OOM) days into the long run. These tests lock: (a) the injected factory
is the one the probe builds with; (b) the plan picked with the sf
factory actually fits the target when re-measured with sf on GPU;
(c) scripts/train.py wires the run's factory, not a hardcoded one.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from evolutionai.runtime.autofit import _resident_peak_gb, fit_batch_plan
from evolutionai.training.loop import forward_and_loss
from evolutionai.training.losses import CrossEntropyLoss
from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory
from evolutionai.core.types.kuark import KuarkConfig
from evolutionai.model.builder import ModelBuilder

_REPO = Path(__file__).resolve().parents[3]


class _RecordingSFFactory:
    """Delegates to SFNorMuonFactory and records every build call."""

    def __init__(self) -> None:
        self.builds = 0
        self._inner = SFNorMuonFactory()

    def build(self, net, lr, *, new_params=None, weight_decay=0.0):
        self.builds += 1
        return self._inner.build(
            net, lr, new_params=new_params, weight_decay=weight_decay,
        )


def _gpu_net():
    if not torch.cuda.is_available():
        pytest.skip("GPU mandatory for autofit probe test")
    torch.manual_seed(0)
    cfg = KuarkConfig(
        n_layers=2, dim=64, n_heads=1, head_dim=64,
        vocab_size=256, max_seq_len=64,
    )
    return ModelBuilder().build(cfg).to("cuda")


def _loss_step(net, x, y):
    out, _ = forward_and_loss(
        net, x, y, perf_fast=False, loss_fn=CrossEntropyLoss(),
        autocast_dtype=None, device="cuda",
    )
    return out.scalar_tensor


@pytest.mark.unit
def test_probe_builds_with_the_injected_factory_and_plan_fits() -> None:
    net = _gpu_net()
    factory = _RecordingSFFactory()
    target_gb = float(torch.cuda.get_device_properties(0).total_memory) / 1e9 * 0.5
    plan = fit_batch_plan(
        net,
        target_vram_gb=target_gb,
        seq_len=64,
        device="cuda",
        loss_step_fn=_loss_step,
        optimizer_factory=factory,
        micro_batch_high=8,
    )
    assert factory.builds > 0, "probe never built the injected factory"
    assert plan is not None and plan.micro_batch >= 1
    # Re-measure the chosen plan with the SAME sf factory: within target.
    peak = _resident_peak_gb(
        net, micro_batch=int(plan.micro_batch), seq_len=64, device="cuda",
        optimizer_factory=SFNorMuonFactory(), loss_step_fn=_loss_step,
    )
    assert peak <= target_gb, (peak, target_gb)


@pytest.mark.unit
def test_entrypoints_probe_only_through_the_central_engine() -> None:
    """Source lock (autofit plan FA-1/FA-3 + perf plan 2026-07-03): no
    entrypoint hand-assembles a VRAM probe. scripts/train.py is the
    FIXED-PLAN dev entrypoint (no probe). The base launcher now PINS
    micro_batch (compile + no-recompute forces a small batch that an autofit
    probe routed through the eager+recompute path would mis-measure), so it
    also carries NO probe -- the fill point is a measured spec constant."""
    train_src = (_REPO / "scripts" / "train.py").read_text(encoding="utf-8")
    # No direct kernel call: any "fit_batch_plan" occurrence must be part
    # of the central engine's name (here only a policy comment).
    assert train_src.count("fit_batch_plan") == train_src.count("autofit_batch_plan")
    assert "runtime.autofit" not in train_src
    assert "autofit_batch_plan(" not in train_src  # dev entrypoint: NO probe
    base_src = (_REPO / "scripts" / "train_base.py").read_text(encoding="utf-8")
    # Pinned batch (No Knob Creep): the base run carries NO probe at all --
    # stricter than routing through the engine. No direct kernel call either.
    assert base_src.count("fit_batch_plan") == base_src.count("autofit_batch_plan")
    assert "autofit_batch_plan(" not in base_src  # pinned: NO probe
    assert "micro_batch = int(spec.micro_batch)" in base_src  # pinned constant
    assert "optimizer_factory=NormuonFactory()" not in base_src
    # grow.py (FA-3 growth policy, item 4): initial fill + post-commit
    # re-fit BOTH route through the engine; the old hand-assembled probe
    # and its CLI ceiling are gone.
    grow_src = (_REPO / "scripts" / "grow.py").read_text(encoding="utf-8")
    assert "autofit_batch_plan" in grow_src
    assert grow_src.count("fit_batch_plan") == grow_src.count("autofit_batch_plan")
    assert "_probe_candidate_vram" not in grow_src
    assert "forward_and_loss" not in grow_src  # probe loss lives in the engine
    assert "target-vram-gb" not in grow_src  # FA-2: no CLI knob
    assert "target_vram_gb" not in grow_src
