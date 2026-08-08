"""Central autofit engine tests (autofit plan FA-1/FA-2/FA-6).

Locks: the runtime safe defaults exist and feed the engine when the
caller passes nothing; PROBE PURITY (weights / CPU+CUDA RNG streams /
a LIVE optimizer's state are byte-stable across a probe); the engine's
plan respects the VRAM target with the real sf_normuon footprint; an
unfittable target raises (FA-4: invalid run, never a silent shrink);
and the CPU fallback still routes through the central math.
"""

from __future__ import annotations

import copy
from dataclasses import replace

import pytest
import torch

from evolutionai.config.base_run import BASE_RUN_SPEC
from evolutionai.orchestration.wiring import autofit_batch_plan, build_base_network
from evolutionai.runtime import autofit
from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory

TINY = replace(
    BASE_RUN_SPEC,
    dim=64, n_layers=2, n_heads=1, vocab_size=256, seq_len=32,
    factorized_emb_rank=16, lr=0.02, expected_param_count=0,
)


def _tiny_net(device: str) -> torch.nn.Module:
    torch.manual_seed(TINY.torch_seed)
    return build_base_network(TINY).to(device)


def _optimizer_state_snapshot(optim) -> dict:
    return copy.deepcopy(
        {k: v for k, v in optim.state_dict().items()}
    )


def _assert_same_structure(a, b, path: str = "") -> None:
    assert type(a) is type(b), f"{path}: {type(a)} != {type(b)}"
    if isinstance(a, dict):
        assert a.keys() == b.keys(), f"{path}: keys differ"
        for k in a:
            _assert_same_structure(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), f"{path}: lengths differ"
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_same_structure(x, y, f"{path}[{i}]")
    elif isinstance(a, torch.Tensor):
        assert torch.equal(a, b), f"{path}: tensor changed"
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


# -- FA-2: safe defaults live in runtime, engine reads them --------------


@pytest.mark.integration
def test_runtime_safe_defaults_exist() -> None:
    assert autofit.TARGET_VRAM_GB == 14.0
    assert autofit.MICRO_BATCH_HIGH == 256
    # The kernel's own default comes from the same constant.
    import inspect

    sig = inspect.signature(autofit.fit_batch_plan)
    assert sig.parameters["micro_batch_high"].default == autofit.MICRO_BATCH_HIGH


@pytest.mark.integration
def test_cpu_fallback_routes_through_central_math() -> None:
    net = _tiny_net("cpu")
    plan = autofit_batch_plan(
        net,
        optimizer_factory=SFNorMuonFactory(),
        seq_len=TINY.seq_len,
        perf_fast=False,
        device="cpu",
        target_tokens=4 * TINY.seq_len,
    )
    assert plan.micro_batch == 1
    assert plan.accum_steps == 4
    assert plan.target_tokens_per_step == 4 * TINY.seq_len


# -- FA-1: probe purity (the load-bearing test) ---------------------------


@pytest.mark.integration
def test_probe_purity_weights_rng_and_live_optimizer_untouched() -> None:
    if not torch.cuda.is_available():
        pytest.skip("GPU mandatory: purity must hold on the real CUDA path")
    device = "cuda"
    net = _tiny_net(device)

    # A LIVE optimizer WITH materialized state (one real step first).
    factory = SFNorMuonFactory()
    live_optim = factory.build(net, lr=float(TINY.lr), new_params=None)
    x = torch.randint(0, TINY.vocab_size, (2, TINY.seq_len), device=device)
    y = torch.randint(0, TINY.vocab_size, (2, TINY.seq_len), device=device)
    logits = net(x)
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), y.reshape(-1)
    )
    loss.backward()
    live_optim.step()
    net.zero_grad(set_to_none=True)

    weights_before = {k: v.detach().clone() for k, v in net.state_dict().items()}
    optim_before = _optimizer_state_snapshot(live_optim)
    torch.manual_seed(12345)  # a known point in the CPU stream
    cpu_rng_before = torch.get_rng_state()
    cuda_rng_before = torch.cuda.get_rng_state_all()

    plan = autofit_batch_plan(
        net,
        optimizer_factory=factory,
        seq_len=TINY.seq_len,
        perf_fast=False,
        device=device,
        target_vram_gb=4.0,
        micro_batch_high=4,
    )
    assert plan.micro_batch >= 1

    weights_after = net.state_dict()
    assert weights_before.keys() == weights_after.keys()
    for key in weights_before:
        assert torch.equal(weights_before[key], weights_after[key]), key
    assert torch.equal(cpu_rng_before, torch.get_rng_state())
    cuda_rng_after = torch.cuda.get_rng_state_all()
    assert len(cuda_rng_before) == len(cuda_rng_after)
    for before, after in zip(cuda_rng_before, cuda_rng_after):
        assert torch.equal(before, after)
    _assert_same_structure(optim_before, _optimizer_state_snapshot(live_optim))
    assert net.training  # fresh nets start in train mode; restored


# -- plan quality + FA-4 refusal ------------------------------------------


@pytest.mark.integration
def test_gpu_plan_respects_vram_target() -> None:
    if not torch.cuda.is_available():
        pytest.skip("GPU mandatory for the VRAM-target check")
    net = _tiny_net("cuda")
    target_gb = 4.0
    plan = autofit_batch_plan(
        net,
        optimizer_factory=SFNorMuonFactory(),
        seq_len=TINY.seq_len,
        perf_fast=False,
        device="cuda",
        target_vram_gb=target_gb,
        micro_batch_high=8,
    )
    assert 1 <= plan.micro_batch <= 8
    assert plan.seq_len == TINY.seq_len
    assert plan.accum_steps == 1  # pure fill when no target_tokens given
    assert plan.target_tokens_per_step == plan.micro_batch * TINY.seq_len


@pytest.mark.integration
def test_unfittable_target_raises_invalid_run() -> None:
    if not torch.cuda.is_available():
        pytest.skip("GPU mandatory: the refusal is a CUDA-probe outcome")
    net = _tiny_net("cuda")
    with pytest.raises(RuntimeError, match="invalid run"):
        autofit_batch_plan(
            net,
            optimizer_factory=SFNorMuonFactory(),
            seq_len=TINY.seq_len,
            perf_fast=False,
            device="cuda",
            target_vram_gb=0.0001,  # nothing can fit
            micro_batch_high=2,
        )
