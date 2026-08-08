"""A/B shared-plan helper tests (autofit plan FA-3/FA-6).

Locks: every arm gets the SAME plan; the plan is sized by the MOST
memory-hungry arm (two different-size nets on GPU); a fixed
``target_tokens`` is preserved exactly through accumulation; and an
empty arm list is refused.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from evolutionai.config.base_run import BASE_RUN_SPEC
from evolutionai.orchestration.wiring import autofit_batch_plan, build_base_network
from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory

from experiments.ab_harness.shared_batch_plan import shared_batch_plan

SEQ_LEN = 256
SMALL = replace(
    BASE_RUN_SPEC,
    dim=64, n_layers=2, n_heads=1, vocab_size=256, seq_len=SEQ_LEN,
    factorized_emb_rank=16, lr=0.02, expected_param_count=0,
)
BIG = replace(SMALL, dim=320, n_layers=14, n_heads=5)


def _net(spec, device: str):
    torch.manual_seed(spec.torch_seed)
    return build_base_network(spec).to(device)


@pytest.mark.integration
def test_empty_arm_list_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one arm"):
        shared_batch_plan([], seq_len=SEQ_LEN, perf_fast=False, device="cpu")


@pytest.mark.integration
def test_shared_plan_sized_by_the_heaviest_arm() -> None:
    if not torch.cuda.is_available():
        pytest.skip("GPU mandatory: heavier-arm sizing is a real-VRAM property")
    device = "cuda"
    small_net = _net(SMALL, device)
    big_net = _net(BIG, device)
    factory = SFNorMuonFactory()
    # Tight target so the two arms genuinely resolve to different ceilings:
    # the big arm's sf_normuon state alone eats most of the budget while
    # the small arm hits the search ceiling.
    kwargs = dict(
        seq_len=SEQ_LEN, perf_fast=False, device=device,
        target_vram_gb=2.0, micro_batch_high=64,
    )
    solo_small = autofit_batch_plan(
        small_net, optimizer_factory=factory, **kwargs,
    )
    solo_big = autofit_batch_plan(
        big_net, optimizer_factory=factory, **kwargs,
    )
    assert solo_big.micro_batch < solo_small.micro_batch, (
        "test precondition: the arms must differ in memory footprint "
        f"(small={solo_small.micro_batch}, big={solo_big.micro_batch})"
    )

    shared = shared_batch_plan(
        [(small_net, factory), (big_net, factory)], **kwargs,
    )
    assert shared.micro_batch == solo_big.micro_batch
    assert shared.accum_steps == 1  # pure fill when no target_tokens given
    assert shared.seq_len == SEQ_LEN


@pytest.mark.integration
def test_fixed_target_tokens_is_preserved_via_accum() -> None:
    if not torch.cuda.is_available():
        pytest.skip("GPU mandatory for the real probe path")
    device = "cuda"
    net = _net(SMALL, device)
    factory = SFNorMuonFactory()
    target_tokens = 64 * SEQ_LEN
    plan = shared_batch_plan(
        [(net, factory)],
        seq_len=SEQ_LEN, perf_fast=False, device=device,
        target_vram_gb=1.2, micro_batch_high=8,
        target_tokens=target_tokens,
    )
    assert plan.target_tokens_per_step == target_tokens
    assert plan.micro_batch * plan.accum_steps * SEQ_LEN >= target_tokens
