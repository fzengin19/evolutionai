from __future__ import annotations

import pytest
import torch
from evolutionai.core.interfaces.optimizer import OptimizerFactory
from evolutionai.core.types.records import OptimizerKind


def test_optimizer_factory_abc_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        OptimizerFactory()


def test_optimizer_factory_subclass_missing_build_cannot_instantiate() -> None:
    class _BrokenFactory(OptimizerFactory):
        pass

    with pytest.raises(TypeError):
        _BrokenFactory()


def test_adamw_factory_is_optimizer_factory_subclass(adamw_factory_cls) -> None:
    assert issubclass(adamw_factory_cls, OptimizerFactory)


def test_adamw_factory_build_returns_torch_adamw(adamw_factory_cls, cold_network) -> None:
    torch.manual_seed(0)
    optim = adamw_factory_cls().build(cold_network, lr=1e-3)

    assert isinstance(optim, torch.optim.AdamW)


def test_adamw_factory_build_includes_all_parameters(adamw_factory_cls, cold_network) -> None:
    torch.manual_seed(0)
    optim = adamw_factory_cls().build(cold_network, lr=1e-3)

    grouped_params: list[torch.nn.Parameter] = []
    for group in optim.param_groups:
        grouped_params.extend(group["params"])

    net_params = list(cold_network.parameters())
    assert len(grouped_params) == len(net_params), (
        "every net parameter must appear in exactly one param group"
    )
    assert set(id(p) for p in grouped_params) == set(id(p) for p in net_params), (
        "optimizer must cover the full parameter set of the network"
    )


def test_adamw_factory_build_propagates_lr_to_all_groups(adamw_factory_cls, cold_network) -> None:
    torch.manual_seed(0)
    optim = adamw_factory_cls().build(cold_network, lr=1e-3)

    for group in optim.param_groups:
        assert group["lr"] == pytest.approx(1e-3)


def test_adamw_factory_with_new_params_creates_old_and_new_groups(
    adamw_factory_cls, cold_network
) -> None:
    torch.manual_seed(0)
    params = list(cold_network.parameters())
    assert len(params) >= 2, "fixture must have at least 2 parameters to split"
    new_params = {params[0], params[-1]}

    optim = adamw_factory_cls().build(cold_network, lr=1e-3, new_params=new_params)

    assert len(optim.param_groups) == 2, (
        "exactly two param groups expected when new_params is non-empty"
    )
    tags = {group["group_tag"] for group in optim.param_groups}
    assert tags == {"old", "new"}, f"expected group tags {{'old','new'}}, got {tags}"


def test_adamw_factory_with_new_params_keeps_base_lr_in_both_groups(
    adamw_factory_cls, cold_network
) -> None:
    torch.manual_seed(0)
    params = list(cold_network.parameters())
    new_params = {params[0]}

    optim = adamw_factory_cls().build(cold_network, lr=1e-3, new_params=new_params)

    for group in optim.param_groups:
        assert group["lr"] == pytest.approx(1e-3), (
            "base lr must be propagated to both old and new groups"
        )


def test_adamw_factory_with_empty_new_params_collapses_to_single_old_group(
    adamw_factory_cls, cold_network
) -> None:
    torch.manual_seed(0)
    optim = adamw_factory_cls().build(cold_network, lr=1e-3, new_params=set())

    assert len(optim.param_groups) == 1
    assert optim.param_groups[0]["group_tag"] == "old"


def test_normuon_factory_is_optimizer_factory_subclass(normuon_factory_cls) -> None:
    assert issubclass(normuon_factory_cls, OptimizerFactory)


def test_normuon_factory_build_returns_optimizer_instance(
    normuon_factory_cls, cold_network
) -> None:
    torch.manual_seed(0)
    optim = normuon_factory_cls().build(cold_network, lr=1e-3)

    assert isinstance(optim, torch.optim.Optimizer)


def test_normuon_one_step_reduces_loss_on_tiny_network(normuon_factory_cls, cold_network) -> None:
    torch.manual_seed(0)
    optim = normuon_factory_cls().build(cold_network, lr=1e-3)

    tokens = torch.randint(0, 32, (2, 8), dtype=torch.long)
    targets = torch.randint(0, 32, (2, 8), dtype=torch.long)

    logits_before = cold_network(tokens)
    loss_before = torch.nn.functional.cross_entropy(
        logits_before.reshape(-1, logits_before.size(-1)),
        targets.reshape(-1),
    )

    optim.zero_grad()
    loss_before.backward()
    optim.step()

    logits_after = cold_network(tokens)
    loss_after = torch.nn.functional.cross_entropy(
        logits_after.reshape(-1, logits_after.size(-1)),
        targets.reshape(-1),
    )

    assert torch.isfinite(loss_before) and torch.isfinite(loss_after)
    assert loss_after.item() < loss_before.item(), (
        f"one optimizer step must reduce loss: before={loss_before.item()} "
        f"after={loss_after.item()}"
    )


def test_dispatch_routes_adamw_kind_to_adamw_factory(optimizer_dispatch_cls, cold_network) -> None:
    torch.manual_seed(0)
    dispatch = optimizer_dispatch_cls()
    optim = dispatch.build(OptimizerKind.ADAMW, cold_network, lr=1e-3)

    assert isinstance(optim, torch.optim.AdamW)


def test_dispatch_routes_normuon_kind_to_normuon_factory(
    optimizer_dispatch_cls, cold_network
) -> None:
    torch.manual_seed(0)
    dispatch = optimizer_dispatch_cls()
    optim = dispatch.build(OptimizerKind.NORMUON, cold_network, lr=1e-3)

    assert isinstance(optim, torch.optim.Optimizer)


def test_dispatch_rejects_unknown_kind(optimizer_dispatch_cls, cold_network) -> None:
    torch.manual_seed(0)
    dispatch = optimizer_dispatch_cls()

    with pytest.raises(ValueError):
        dispatch.build("not_a_real_kind", cold_network, lr=1e-3)
