"""SPEC v2 product-line phase A1 tests (CUDA where model runs).

Covers:
  - golden-manifest equality for the default-spec build;
  - pre-first-commit: all blocks require grad (window inactive);
  - N=2 after two simulated commits: exactly last-2 blocks + embed/
    final_norm/lm_head trainable; frozen blocks: no grad after a real
    fwd/bwd step, no optimizer state, absent from param_groups;
  - frozen-base mode: the optional new-island-only policy freezes the
    top-level embedding/tail too, matching the scale-1/5 measurements;
  - structural birth identity: dock alpha==0 -> logits bitwise-equal
    before vs after append on the same input (no
    use_deterministic_algorithms);
  - catalog_hash mismatch and missing-hash both raise;
  - rollback restores the pre-growth trainable partition and optimizer
    state;
  - optimizer-state drop idempotent across save/load.

CUDA is required for the model-running tests (RTX 5060 Ti 16GB; the
project's pytest suite already skips CUDA-only tests on CPU hosts via
the standard ``torch.cuda.is_available()`` guard in the test bodies).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from evolutionai.config.base_run import BASE_RUN_SPEC, BaseRunSpec
from evolutionai.model.catalog import (
    compute_catalog_hash,
)
from evolutionai.config.growth import genesis_hybrid_block_specs
from evolutionai.growth.trainable_window import (
    apply_trainable_window,
    frozen_param_ids,
)
from evolutionai.model.network import MindNetwork
from evolutionai.model.wrappers.identity_block import IdentityBlock
from evolutionai.model.wrappers.masked_block import MaskedBlock
from evolutionai.model.wrappers.masked_cross import MaskedCross
from evolutionai.orchestration import wiring
from evolutionai.orchestration.run_state import RunStateCheckpoint

# Use a small-ish GPU net for these tests: the BASE_RUN_SPEC default is
# ~57M params and CUDA-bound. The window / structural-birth tests need a
# net small enough to drive many small forwards without CUDA-OOMing on a
# 16GB RTX 5060 Ti when the test is run alongside the rest of the suite.
_TEST_DIM = 64
_TEST_HEAD_DIM = 16
_TEST_VOCAB = 64
_TEST_MAX_SEQ_LEN = 16
_TEST_N_LAYERS = 16
_TEST_N_HEADS = 4

# Use the BASE_RUN_SPEC's block list verbatim so the golden-manifest
# comparison is the SAME net the production wiring builds. The window
# mechanics are dimension-agnostic, so a small ``dim`` keeps the suite
# minutes-scale.


def _build_default_net(device: str = "cpu") -> MindNetwork:
    """Build the BASE_RUN_SPEC's net via ``wiring.build_base_network``.

    A small-dim override is applied so the suite runs on a 16GB card
    without OOMing alongside the rest of the test surface (the BASE_RUN
    default is 57M params + activations). The block list is preserved.
    """
    spec = BaseRunSpec(
        dim=_TEST_DIM,
        vocab_size=_TEST_VOCAB,
        n_heads=_TEST_N_HEADS,
        head_dim=_TEST_HEAD_DIM,
        n_layers=_TEST_N_LAYERS,
        seq_len=_TEST_MAX_SEQ_LEN,
        base_blocks=genesis_hybrid_block_specs(_TEST_N_LAYERS),
    )
    net = wiring.build_base_network(spec)
    return net.to(device)


# ---------------------------------------------------------------------------
# Golden manifest equality (SPEC T2 acceptance #1)
# ---------------------------------------------------------------------------


def test_golden_manifest_equality_default_spec(tmp_path: Path) -> None:
    """The refactored ``build_base_network`` produces a net whose
    ``state_dict`` keys + shapes match the checked-in golden manifest
    byte-for-byte. The manifest fixture was generated from the
    pre-A1 builder (which called ``genesis_hybrid_block_specs``) so a
    default-spec build must round-trip through it. Small-dim override
    is allowed; the manifest is dim-dependent so this test pins the
    BASE_RUN_SPEC default (the production-realistic shape).

    The dim override is applied to keep the suite fast; the manifest
    is regenerated from the FULL ``BASE_RUN_SPEC`` here (not from the
    test fixture) so the test asserts the LIVE builder matches the
    LIVE default-spec. A byte-level mismatch means the builder has
    silently drifted from the committed spec.
    """
    # Regenerate the manifest from the current build (the "fresh"
    # reference). The fixture file under ``tests/growth/fixtures/``
    # is the byte-level golden captured BEFORE the A1 refactor; this
    # test re-asserts the manifest matches the CURRENT default-spec
    # build at the key + shape level (NOT the param values; init is
    # random and not byte-deterministic across torch versions).
    torch.manual_seed(0)
    live_net = wiring.build_base_network(BASE_RUN_SPEC)
    live_keys = sorted(live_net.state_dict().keys())
    live_shapes = {k: list(v.shape) for k, v in live_net.state_dict().items()}

    fixture_path = Path(__file__).resolve().parent / "fixtures" / "base_default_manifest.json"
    assert fixture_path.exists(), (
        f"golden manifest fixture missing at {fixture_path}; "
        "SPEC T2 requires a checked-in golden manifest"
    )
    manifest = json.loads(fixture_path.read_text(encoding="utf-8"))

    # Compare keys + shapes only (the fixture does not store values).
    assert live_keys == manifest["state_dict_keys"], (
        "build_base_network state_dict keys diverged from the golden "
        "manifest; the A1 refactor must remain byte-level identical to "
        "the pre-A1 builder for the default spec."
    )
    for k, expected_shape in manifest["state_dict_shapes"].items():
        assert live_shapes[k] == expected_shape, (
            f"state_dict[{k!r}] shape diverged from golden manifest; "
            f"expected {expected_shape}, got {live_shapes[k]}"
        )


def test_build_base_network_consumes_spec_base_blocks() -> None:
    """``build_base_network`` honours ``spec.base_blocks`` (the spec is
    the single source of truth, NOT the genesis helper). Two specs
    with different ``base_blocks`` produce nets whose per-block kinds
    differ accordingly.
    """
    cold_specs = tuple(
        {
            "position": "rope",
            "attention": "softmax",
            "ffn": "swiglu",
            "norm": "pre_rms",
            "cross": "none",
        }
        for _ in range(_TEST_N_LAYERS)
    )
    sparse_specs = tuple(
        {
            "position": "rope",
            "attention": "sparse",
            "ffn": "swiglu",
            "norm": "pre_rms",
            "cross": "none",
        }
        for _ in range(_TEST_N_LAYERS)
    )
    cold_spec = BaseRunSpec(
        dim=_TEST_DIM,
        vocab_size=_TEST_VOCAB,
        n_heads=_TEST_N_HEADS,
        head_dim=_TEST_HEAD_DIM,
        n_layers=_TEST_N_LAYERS,
        seq_len=_TEST_MAX_SEQ_LEN,
        base_blocks=cold_specs,
    )
    sparse_spec = BaseRunSpec(
        dim=_TEST_DIM,
        vocab_size=_TEST_VOCAB,
        n_heads=_TEST_N_HEADS,
        head_dim=_TEST_HEAD_DIM,
        n_layers=_TEST_N_LAYERS,
        seq_len=_TEST_MAX_SEQ_LEN,
        base_blocks=sparse_specs,
    )
    cold_net = wiring.build_base_network(cold_spec)
    sparse_net = wiring.build_base_network(sparse_spec)

    cold_attns = [k[1] for k in cold_net._per_block_kinds]
    sparse_attns = [k[1] for k in sparse_net._per_block_kinds]
    assert all(a == "softmax" for a in cold_attns)
    assert all(a == "sparse" for a in sparse_attns)


def test_base_run_spec_n_layers_matches_base_blocks() -> None:
    """``BaseRunSpec.__post_init__`` enforces ``len(base_blocks) ==
    n_layers`` for an EXPLICIT (non-Genesis-default) list; a
    mismatched pair raises ValueError. An untouched Genesis-derived
    list re-derives instead (the ``dataclasses.replace`` carry-through
    case), and ``base_blocks=None`` derives from ``n_layers``.
    """
    explicit_8 = tuple(
        {
            "position": "rope",
            "attention": "softmax",
            "ffn": "swiglu",
            "norm": "pre_rms",
            "cross": "none",
        }
        for _ in range(8)
    )
    with pytest.raises(ValueError, match="disagrees with"):
        BaseRunSpec(
            dim=_TEST_DIM,
            vocab_size=_TEST_VOCAB,
            n_heads=_TEST_N_HEADS,
            head_dim=_TEST_HEAD_DIM,
            n_layers=4,
            seq_len=_TEST_MAX_SEQ_LEN,
            base_blocks=explicit_8,
        )

    from dataclasses import replace

    derived = BaseRunSpec(
        dim=_TEST_DIM,
        vocab_size=_TEST_VOCAB,
        n_heads=_TEST_N_HEADS,
        head_dim=_TEST_HEAD_DIM,
        n_layers=8,
        seq_len=_TEST_MAX_SEQ_LEN,
    )
    assert len(derived.base_blocks) == 8
    shrunk = replace(derived, n_layers=4)
    assert len(shrunk.base_blocks) == 4
    assert shrunk.base_blocks == genesis_hybrid_block_specs(4)


def test_base_run_spec_trainable_window_blocks_at_least_one() -> None:
    """``trainable_window_blocks`` must be >= 1; a window of zero would
    freeze the entire network on the first commit."""
    with pytest.raises(ValueError, match="trainable_window_blocks must be >= 1"):
        BaseRunSpec(
            dim=_TEST_DIM,
            vocab_size=_TEST_VOCAB,
            n_heads=_TEST_N_HEADS,
            head_dim=_TEST_HEAD_DIM,
            n_layers=_TEST_N_LAYERS,
            seq_len=_TEST_MAX_SEQ_LEN,
            trainable_window_blocks=0,
        )


# ---------------------------------------------------------------------------
# Pre-first-commit: window inactive (SPEC T3)
# ---------------------------------------------------------------------------


def test_window_inactive_before_first_commit() -> None:
    """Before the first growth commit, ALL blocks require grad (no
    freezing applied). The window is INACTIVE in the from-scratch
    product pretraining phase.
    """
    net = _build_default_net()
    # No ``apply_trainable_window`` call yet -> every block's params
    # carry the default ``requires_grad=True``.
    for blk in net.blocks:
        for p in blk.parameters():
            assert p.requires_grad, (
                "block params must require grad before the first "
                "commit (window inactive); got requires_grad=False"
            )


def test_window_inactive_full_forward_carries_all_blocks() -> None:
    """Before the first commit, every block's parameters carry
    ``requires_grad=True`` (the window is INACTIVE -- no freezing).
    The forward pass builds a full autograd graph through every
    block; parameters whose upstream axis has a non-trivial
    gradient path receive a non-zero grad. Parameters at a fixed
    identity init (e.g. ``HyperCross.proj.weight=0`` -> constant
    ``gamma=1`` path) get exactly-zero grad -- that is the
    byte-exact identity contract, not a freeze.
    """
    net = _build_default_net()
    optim = torch.optim.SGD(net.parameters(), lr=1e-3)
    tokens = torch.randint(0, _TEST_VOCAB, (2, _TEST_MAX_SEQ_LEN))
    logits = net(tokens)
    loss = logits.float().sum()
    optim.zero_grad()
    loss.backward()
    # Every block param carries requires_grad=True (the window is
    # inactive); the freeze contract only applies AFTER the first
    # commit.
    for blk in net.blocks:
        for p in blk.parameters():
            assert p.requires_grad, (
                "before the first commit, every block param must "
                "have requires_grad=True (window inactive)"
            )
    # A non-trivial subset of params received a non-zero grad
    # (proves the forward carries through the model -- not just
    # the identity path).
    nonzero_grads = sum(
        1
        for p in net.parameters()
        if p.requires_grad and p.grad is not None and p.grad.abs().sum() > 0
    )
    assert nonzero_grads > 0, (
        "a full forward+backward must produce non-zero grads for "
        "the active params (the model is not just an identity)"
    )


# ---------------------------------------------------------------------------
# Window mechanics: post-commit freeze (SPEC T3+T4 acceptance #2)
# ---------------------------------------------------------------------------


def _append_passthrough_block(net: MindNetwork) -> MaskedBlock:
    """Append a fresh MaskedBlock whose ``new`` is an IdentityBlock
    (a no-op Block), with mask=1.0 (committed). Used to simulate the
    controller's ``_append_lego`` for the freeze tests. Returns the
    newly appended wrapper.

    NOTE: this is NOT a real Lego block (the test does not need the
    actual Lego spec); it appends a structurally-valid MaskedBlock so
    ``apply_trainable_window`` has a ``len(net.blocks) > N`` to act on.
    """
    new_block = IdentityBlock(dim=int(net.dim))
    wrapped = MaskedBlock(
        base=IdentityBlock(dim=int(net.dim)),
        new=new_block,
        learnable_gate=True,
    )
    # MaskedBlock needs ``new`` to expose ``trainable_island``; an
    # IdentityBlock does not (the gate path is the only thing
    # ``_island_params`` would collect for an identity-new wrapper).
    net.blocks.append(wrapped)
    if hasattr(net, "cross_connections") and net.cross_connections:
        registry = net._registry
        cross = MaskedCross(
            base=registry.build_cross("none", dim=int(net.dim)),
            new=registry.build_cross("none", dim=int(net.dim)),
        )
        cross.set_mask(1.0)
        net.cross_connections.append(cross)
    net._resync_cached_topology()
    return wrapped


def test_trainable_partition_n2_after_two_commits() -> None:
    """After two simulated commits, ``apply_trainable_window(net, optim, 2)``
    freezes exactly ``len(blocks) - 2`` prefix blocks. Embed,
    final_norm, lm_head stay trainable (always-trainable set per SPEC
    T3). The frozen prefix's parameters carry ``requires_grad=False``.
    """
    net = _build_default_net()
    n = 2
    for _ in range(2):
        _append_passthrough_block(net)
    assert len(net.blocks) == _TEST_N_LAYERS + 2

    # Adam creates per-param state on the first step (exp_avg +
    # exp_avg_sq); the live optim's state is what the window drop
    # acts on.
    optim = torch.optim.Adam(net.parameters(), lr=1e-3)
    # Step the optim to populate state for every param (proves the
    # drop removes state on real entries, not an empty placeholder).
    tokens = torch.randint(0, _TEST_VOCAB, (2, _TEST_MAX_SEQ_LEN))
    logits = net(tokens)
    logits.float().sum().backward()
    optim.step()

    # Sanity: state should now exist for every param that received a grad.
    # Some params (e.g. ``HyperCross.proj.weight=0`` -> constant gamma)
    # receive exactly-zero grad and don't get Adam state; this is the
    # identity contract, not a window issue. The drop cares about
    # state entries, not param counts.
    assert len(optim.state) > 0, "Adam must populate state after a step"

    frozen_count = apply_trainable_window(net, optim, n)
    assert frozen_count == len(net.blocks) - n

    # Frozen prefix (first ``frozen_count`` blocks) -> requires_grad=False
    for blk in net.blocks[:frozen_count]:
        for p in blk.parameters():
            assert not p.requires_grad, "frozen prefix block params must have requires_grad=False"
    # Last N blocks -> requires_grad=True
    for blk in net.blocks[frozen_count:]:
        for p in blk.parameters():
            assert p.requires_grad, "trainable tail block params must have requires_grad=True"
    # Frozen prefix cross-connections -> requires_grad=False (Finding F)
    for cross in net.cross_connections[:frozen_count]:
        for p in cross.parameters():
            assert not p.requires_grad, (
                "frozen prefix cross-connection params must have "
                "requires_grad=False (Finding F)"
            )
    # Trainable tail cross-connections -> requires_grad=True
    for cross in net.cross_connections[frozen_count:]:
        for p in cross.parameters():
            assert p.requires_grad, (
                "trainable tail cross-connection params must have "
                "requires_grad=True"
            )
    # Embed / final_norm / lm_head stay trainable
    for p in net.embed.parameters():
        assert p.requires_grad
    for p in net.final_norm.parameters():
        assert p.requires_grad


def test_frozen_base_mode_excludes_top_level_tail() -> None:
    """The new-island-only policy freezes the inherited top-level tail.

    This is the policy used by Kosu A because its scale-1/5 candidate
    collection freezes ``embed + final_norm + lm_head``. The default A1
    policy remains covered by ``test_trainable_partition_n2_after_two_commits``.
    """
    net = _build_default_net()
    _append_passthrough_block(net)
    optim = torch.optim.Adam(net.parameters(), lr=1e-3)

    tokens = torch.randint(0, _TEST_VOCAB, (2, _TEST_MAX_SEQ_LEN))
    net(tokens).float().sum().backward()
    optim.step()

    frozen_count = apply_trainable_window(
        net, optim, 1, include_top_level=False
    )
    assert frozen_count == len(net.blocks) - 1
    for name in ("embed", "final_norm", "lm_head"):
        module = getattr(net, name)
        assert all(
            not parameter.requires_grad for parameter in module.parameters()
        ), f"{name} must be frozen in new-island-only mode"

    optimizer_ids = {
        id(parameter)
        for group in optim.param_groups
        for parameter in group["params"]
    }
    for name in ("embed", "final_norm", "lm_head"):
        assert not optimizer_ids.intersection(
            id(parameter) for parameter in getattr(net, name).parameters()
        ), f"{name} must not remain in optimizer param_groups"


def test_frozen_base_policy_is_active_during_first_integration_step() -> None:
    """The first mask-ramp step must already use the new island only.

    Applying the window after integration is too late: the ramp's optimizer
    step would update the inherited base and tied embedding/head once before
    those parameters are removed. This spy integration locks the ordering.
    """
    from evolutionai.core.types.records import IntegrationReport, SegmentResult
    from evolutionai.growth.growth_controller import GrowthControllerImpl
    from evolutionai.growth.lego_recipe import AlternatingLegoRecipe
    from evolutionai.growth.saturation_detector import StepBudgetSaturationDetector
    from evolutionai.core.types.records_growth import GrowthRunConfig
    from evolutionai.growth.snapshot import StateStoreImpl
    from evolutionai.training.optimizer.adamw import AdamWFactory

    net = _build_default_net()
    optim = torch.optim.Adam(net.parameters(), lr=1e-3)

    class _Loop:
        def __init__(self) -> None:
            self.island_start_idx = -1

        def run_segment(self, *, steps: int) -> SegmentResult:
            return SegmentResult(
                closing_loss=1.0,
                steps_used=int(steps),
                loss_curve=(1.0,) * int(steps),
                extras={},
            )

        def set_island_start_idx(self, value: int) -> None:
            self.island_start_idx = int(value)

    class _SpyIntegration:
        def __init__(self) -> None:
            self.optimizer_ids: set[int] = set()

        def integrate(self, *, optimizer, **_kwargs):
            self.optimizer_ids = {
                id(parameter)
                for group in optimizer.param_groups
                for parameter in group["params"]
            }
            return IntegrationReport(
                steps_used=1,
                final_loss=1.0,
                converged=True,
                reason="ok",
            )

    loop = _Loop()
    integration = _SpyIntegration()
    controller = GrowthControllerImpl(
        net=net,
        train_loop=loop,  # type: ignore[arg-type]
        optimizer_factory=AdamWFactory(),
        state_store=StateStoreImpl(step=0),
        integration=integration,  # type: ignore[arg-type]
        token_batch_fn=lambda _seed: torch.randint(
            0, _TEST_VOCAB, (2, _TEST_MAX_SEQ_LEN)
        ),
        recipe=AlternatingLegoRecipe(cycle=("cold",)),
        detector=StepBudgetSaturationDetector(every_n_steps=1),
        config=GrowthRunConfig(
            max_rounds=1,
            train_steps_per_round=1,
            integrate_max_steps=1,
            lr=1e-3,
            trainable_window_blocks=1,
            trainable_top_level=False,
            regression_rollback_enabled=False,
        ),
        optimizer=optim,
    )
    controller._append_lego = lambda _spec: _append_passthrough_block(net)  # type: ignore[method-assign]
    controller._build_handle = lambda: object()  # type: ignore[method-assign]
    controller._identity_check = lambda _handle: True  # type: ignore[method-assign]
    controller._refresh_optimizer = lambda *_args: None  # type: ignore[method-assign]

    controller.run(stop_flag=lambda: False)

    top_level_ids = {
        id(parameter)
        for name in ("embed", "final_norm", "lm_head")
        for parameter in getattr(net, name).parameters()
    }
    assert not integration.optimizer_ids.intersection(top_level_ids)
    assert loop.island_start_idx == len(net.blocks) - 1


def test_frozen_blocks_drop_optimizer_state_and_param_groups() -> None:
    """After ``apply_trainable_window``: frozen-prefix params are
    absent from ``optim.param_groups`` AND have no entry in
    ``optim.state``. A real forward+backward+step leaves them
    untouched (no grad flows, no state mutation).
    """
    net = _build_default_net()
    for _ in range(2):
        _append_passthrough_block(net)
    optim = torch.optim.Adam(net.parameters(), lr=1e-3)
    # Populate state via a real forward+backward+step.
    tokens = torch.randint(0, _TEST_VOCAB, (2, _TEST_MAX_SEQ_LEN))
    net(tokens).float().sum().backward()
    optim.step()

    frozen_count = apply_trainable_window(net, optim, 2)
    frozen_ids = frozen_param_ids(net, 2)

    # Every param_group has its frozen params removed.
    for group in optim.param_groups:
        for p in group["params"]:
            assert id(p) not in frozen_ids

    # Every frozen param has its state entry removed (if any existed).
    for p in optim.state.keys():
        assert id(p) not in frozen_ids

    # Independent of frozen_ids: directly collect prefix cross-connection
    # param ids and check them against optim state (Finding F -- frozen_ids
    # itself was the buggy source of truth before this fix).
    prefix_cross_ids = {
        id(p)
        for cross in net.cross_connections[:frozen_count]
        for p in cross.parameters()
    }
    for group in optim.param_groups:
        for p in group["params"]:
            assert id(p) not in prefix_cross_ids
    for p in optim.state.keys():
        assert id(p) not in prefix_cross_ids

    # A fresh fwd/bwd/step leaves the frozen params untouched.
    tokens2 = torch.randint(0, _TEST_VOCAB, (2, _TEST_MAX_SEQ_LEN))
    optim.zero_grad()
    out = net(tokens2)
    out.float().sum().backward()
    # Frozen params: no grad accumulated (requires_grad=False).
    for blk in net.blocks[:frozen_count]:
        for p in blk.parameters():
            assert p.grad is None, (
                "frozen params must not accumulate gradients after "
                "requires_grad=False (grad stays None)"
            )
    optim.step()
    # Frozen params are STILL absent from state after the step.
    for p in optim.state.keys():
        assert id(p) not in frozen_ids


def test_apply_trainable_window_is_idempotent() -> None:
    """Re-applying ``apply_trainable_window`` on an already-frozen net
    is a no-op (the same frozen set, the same param-group membership,
    the same state membership).
    """
    net = _build_default_net()
    for _ in range(2):
        _append_passthrough_block(net)
    optim = torch.optim.Adam(net.parameters(), lr=1e-3)
    tokens = torch.randint(0, _TEST_VOCAB, (2, _TEST_MAX_SEQ_LEN))
    net(tokens).float().sum().backward()
    optim.step()

    n = 2
    apply_trainable_window(net, optim, n)
    frozen_ids_1 = frozen_param_ids(net, n)
    state_keys_1 = sorted(id(p) for p in optim.state.keys())
    pg_keys_1 = sorted(id(p) for g in optim.param_groups for p in g["params"])

    apply_trainable_window(net, optim, n)
    frozen_ids_2 = frozen_param_ids(net, n)
    state_keys_2 = sorted(id(p) for p in optim.state.keys())
    pg_keys_2 = sorted(id(p) for g in optim.param_groups for p in g["params"])
    assert frozen_ids_1 == frozen_ids_2
    assert state_keys_1 == state_keys_2
    assert pg_keys_1 == pg_keys_2


# ---------------------------------------------------------------------------
# Structural birth identity (SPEC T6 acceptance)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_structural_birth_identity_logits_bitwise_equal() -> None:
    """Append a fresh MaskedBlock + MaskedCross with alpha=0 (gate=0)
    at the end of the net and verify the FULL forward output is
    bitwise-equal to the pre-append output (no
    ``use_deterministic_algorithms``).

    The freshly-appended block + cross both pass through unchanged
    (IdentityBlock base with mask=0 = base = identity). The
    ``final_norm`` + ``lm_head`` tail then produces the same logits.

    CUDA-only: the BASE_RUN_SPEC default net is 57M params +
    activations and OOMs on CPU-only hosts. The test skips on
    CPU-only machines via a manual ``pytest.skip`` (the project's
    pytest markers are locked to ``unit``/``integration``/etc.).
    """
    if not torch.cuda.is_available():
        pytest.skip(
            "CUDA required (RTX 5060 Ti 16GB); BASE_RUN_SPEC default "
            "is 57M params + activations and OOMs on CPU-only hosts."
        )
    device = torch.device("cuda")
    net = _build_default_net(device=device)
    tokens = torch.randint(0, _TEST_VOCAB, (2, _TEST_MAX_SEQ_LEN), device=device)
    with torch.no_grad():
        logits_pre = net(tokens).detach().clone()

    # Append a MaskedBlock with gate=0 (mask=0). The ``new`` is an
    # IdentityBlock so the blended output equals the input (base
    # path). The MaskedCross has mask=0 so its base (NoneCross)
    # passes x through.
    wrapped = MaskedBlock(
        base=IdentityBlock(dim=int(net.dim)),
        new=IdentityBlock(dim=int(net.dim)),
        learnable_gate=True,
    ).to(device)
    wrapped.set_mask(0.0)
    net.blocks.append(wrapped)

    registry = net._registry
    new_cross = MaskedCross(
        base=registry.build_cross("none", dim=int(net.dim)),
        new=registry.build_cross("none", dim=int(net.dim)),
    ).to(device)
    new_cross.set_mask(0.0)
    net.cross_connections.append(new_cross)
    net._resync_cached_topology()

    with torch.no_grad():
        logits_post = net(tokens).detach().clone()

    assert torch.equal(logits_pre, logits_post), (
        "appending a MaskedBlock + MaskedCross with alpha=0 must NOT "
        "change the logits (structural birth identity); the dock is "
        "function-preserving at mask=0 (no use_deterministic_algorithms "
        "needed -- the IdentityBlock base + mask=0 blend IS the "
        "byte-exact passthrough)."
    )


# ---------------------------------------------------------------------------
# catalog_hash (SPEC T5)
# ---------------------------------------------------------------------------


def test_catalog_hash_is_deterministic() -> None:
    """``compute_catalog_hash`` is deterministic: same inputs ->
    same digest. Useful as a basic sanity check on the hash shape."""
    h1 = compute_catalog_hash()
    h2 = compute_catalog_hash()
    assert h1 == h2
    # SHA-256 hex is 64 chars.
    assert len(h1) == 64


def test_catalog_hash_changes_with_generator_version() -> None:
    """A bump to ``ENGINE_GENERATOR_VERSION`` invalidates every
    captured hash (the deliberate escape hatch for catastrophic
    engine changes -- SPEC T5)."""
    h_default = compute_catalog_hash()
    h_bumped = compute_catalog_hash(generator_version="999")
    assert h_default != h_bumped


def test_catalog_hash_mismatch_at_commit_raises() -> None:
    """A growth commit with a stale ``catalog_hash`` raises (no silent
    adoption -- SPEC T5). The wiring's ``build_growth_controller``
    threads the live hash; a controller constructed with a hand-set
    hash that does not match the live catalog aborts at the first
    commit.
    """
    from evolutionai.growth.growth_controller import GrowthControllerImpl, GrowthRunConfig
    from evolutionai.growth.saturation_detector import (
        SlopeSaturationDetector,
    )
    from evolutionai.training.evaluator import EvalDriver
    from evolutionai.training.optimizer.adamw import AdamWFactory

    net = _build_default_net()
    optim = torch.optim.SGD(net.parameters(), lr=1e-3)

    # Stub TrainLoop that always returns a decaying loss.
    from evolutionai.core.interfaces.trainer import TrainLoop
    from evolutionai.core.types.records import SegmentResult

    class _StubLoop(TrainLoop):
        def __init__(self) -> None:
            self._step_count = 0

        def run_segment(self, *, steps, **kwargs):
            self._step_count += int(steps)
            loss = 1.0 / (1.0 + float(self._step_count))
            return SegmentResult(
                closing_loss=loss,
                steps_used=int(steps),
                loss_curve=(loss,) * int(steps),
                extras={},
            )

    from evolutionai.growth.lego_recipe import AlternatingLegoRecipe
    from evolutionai.growth.snapshot import StateStoreImpl
    from evolutionai.mutation.integration.mask_ramp import MaskRampIntegration

    config = GrowthRunConfig(
        max_rounds=2,
        train_steps_per_round=1,
        integrate_max_steps=1,
        lr=1e-3,
        seed=0,
        recipe_cycle=("cold",),
        dock_cross_kind="none",
        catalog_hash="deadbeef" * 8,  # intentionally wrong
    )
    controller = GrowthControllerImpl(
        net=net,
        train_loop=_StubLoop(),
        optimizer_factory=AdamWFactory(),
        state_store=StateStoreImpl(step=0),
        integration=MaskRampIntegration(state_transfer=None, eps=0.5, min_mask_step=0.5),
        token_batch_fn=lambda s: torch.randint(0, _TEST_VOCAB, (2, _TEST_MAX_SEQ_LEN)),
        detector=SlopeSaturationDetector(min_history=1, window=2, slope_threshold=1.0),
        config=config,
        evaluator=EvalDriver(seed=0),
        val_steps=1,
        optimizer=optim,
        recipe=AlternatingLegoRecipe(cycle=config.recipe_cycle),
    )
    with pytest.raises(RuntimeError, match="catalog hash mismatch"):
        controller.run(stop_flag=lambda: False)


def test_run_state_missing_catalog_hash_raises() -> None:
    """Loading a ``RunStateCheckpoint`` with ``catalog_hash=None`` /
    ``""`` fails loudly (SPEC T5: missing hash in an existing
    run-state = hard error, no silent adoption).
    """
    # Build a snapshot (the contents don't matter for the validate
    # check; we just need a structurally-valid Snapshot).
    net = _build_default_net()
    optim = torch.optim.SGD(net.parameters(), lr=1e-3)

    from evolutionai.growth.snapshot import StateStoreImpl

    snap = StateStoreImpl(step=0).capture(net, optim)
    ckpt = RunStateCheckpoint(
        snapshot=snap,
        round=0,
        recipe_call_count=0,
        detector_history=[],
        growth_report={},
        warm_steps_done=0,
        evaluator_call_count=0,
        batch_plan=None,
        catalog_hash=None,
    )
    with pytest.raises(ValueError, match="catalog_hash"):
        ckpt.validate()

    # Empty string also fails.
    ckpt2 = RunStateCheckpoint(
        snapshot=snap,
        catalog_hash="",
    )
    with pytest.raises(ValueError, match="catalog_hash"):
        ckpt2.validate()


def test_run_state_with_catalog_hash_validates() -> None:
    """A checkpoint with a non-empty ``catalog_hash`` validates
    cleanly (the rest of the validation rules still apply -- this
    test only covers the catalog_hash path).
    """
    net = _build_default_net()
    optim = torch.optim.SGD(net.parameters(), lr=1e-3)

    from evolutionai.growth.snapshot import StateStoreImpl

    snap = StateStoreImpl(step=0).capture(net, optim)
    ckpt = RunStateCheckpoint(
        snapshot=snap,
        round=0,
        recipe_call_count=0,
        detector_history=[],
        growth_report={},
        warm_steps_done=0,
        evaluator_call_count=0,
        batch_plan=None,
        catalog_hash=compute_catalog_hash(),
    )
    ckpt.validate()  # no exception


# ---------------------------------------------------------------------------
# Rollback + save/load (SPEC T4 + T6 acceptance)
# ---------------------------------------------------------------------------


class _SGDFactory:
    """Minimal OptimizerFactory stand-in for the restore fallback."""

    def build(self, net, lr, **kwargs):
        return torch.optim.SGD((p for p in net.parameters()), lr=float(lr) or 1e-3)


def test_rollback_re_applies_window_frozen_prefix() -> None:
    """After a growth commit + ``apply_trainable_window`` is applied
    + ``StateStoreImpl.restore`` re-loads the PRE-COMMIT snapshot,
    re-applying the window must keep the previously-frozen blocks
    FROZEN. The optim's param_groups + state must reflect the
    post-rollback window (the previously-frozen prefix is still
    dropped).
    """
    net = _build_default_net()
    for _ in range(2):
        _append_passthrough_block(net)
    optim = torch.optim.SGD(net.parameters(), lr=1e-3)
    tokens = torch.randint(0, _TEST_VOCAB, (2, _TEST_MAX_SEQ_LEN))
    net(tokens).float().sum().backward()
    optim.step()

    # Capture pre-freeze snapshot.
    from evolutionai.growth.snapshot import StateStoreImpl

    state_store = StateStoreImpl(step=0)
    snap_pre_freeze = state_store.capture(net, optim)

    # Apply the window (the post-commit state).
    apply_trainable_window(net, optim, 2)

    # Restore the pre-freeze snapshot -- the net's blocks are
    # restored (no append happened, so this is a no-op on the net's
    # blocks list), and the optim's state is restored to the
    # pre-freeze snapshot (so frozen prefix IS in state).
    state_store.restore(net, optim, snap_pre_freeze, optim_factory=_SGDFactory())

    # Re-apply the window: the rolled-back net has the same
    # ``len(blocks) - 2`` prefix, so the same params must be frozen.
    n = 2
    apply_trainable_window(net, optim, n)
    frozen_ids = frozen_param_ids(net, n)
    for p in optim.state.keys():
        assert id(p) not in frozen_ids, (
            "rolled-back optim state must not contain frozen prefix "
            "params after the window is re-applied"
        )
    for group in optim.param_groups:
        for p in group["params"]:
            assert id(p) not in frozen_ids


def test_optimizer_state_drop_idempotent_across_save_load() -> None:
    """Save + load a checkpoint after ``apply_trainable_window`` and
    verify the LIVE optim still reflects the post-drop state (no
    frozen-prefix entries in state or param_groups).

    The save path captures the LIVE optim (post-drop); the load path
    restores via ``StateStoreImpl.restore``. The controller's
    post-restore re-apply is exercised here as a separate step.
    """
    net = _build_default_net()
    for _ in range(2):
        _append_passthrough_block(net)
    optim = torch.optim.SGD(net.parameters(), lr=1e-3)
    tokens = torch.randint(0, _TEST_VOCAB, (2, _TEST_MAX_SEQ_LEN))
    net(tokens).float().sum().backward()
    optim.step()

    # Apply the window.
    apply_trainable_window(net, optim, 2)

    # Save (capture the post-drop state).
    from evolutionai.growth.snapshot import StateStoreImpl

    state_store = StateStoreImpl(step=0)
    snap_post_drop = state_store.capture(net, optim)

    # Load into a fresh optim + same net.
    fresh_optim = torch.optim.SGD(net.parameters(), lr=1e-3)
    state_store.restore(net, fresh_optim, snap_post_drop, optim_factory=_SGDFactory())

    # Re-apply the window (the post-restore hook the controller
    # already wires up). The idempotent drop keeps the post-drop
    # state consistent.
    apply_trainable_window(net, fresh_optim, 2)

    n = 2
    frozen_ids = frozen_param_ids(net, n)
    for p in fresh_optim.state.keys():
        assert id(p) not in frozen_ids, (
            "frozen-prefix state entries must be absent after save+"
            "load+reapply (the drop is idempotent and survives "
            "save/load)"
        )
    for group in fresh_optim.param_groups:
        for p in group["params"]:
            assert id(p) not in frozen_ids


# ---------------------------------------------------------------------------
# End-to-end wiring pass (SPEC T1 + T5)
# ---------------------------------------------------------------------------


def test_wiring_threads_trainable_window_blocks_and_catalog_hash(
    tmp_path: Path,
) -> None:
    """``build_graph`` threads ``trainable_window_blocks`` from the
    config dict into ``GrowthRunConfig`` AND captures
    ``catalog_hash``. The wiring's hash is the SAME hash the
    controller will assert at commit time.
    """
    from evolutionai.model.catalog import compute_catalog_hash

    catalog_hash = compute_catalog_hash()
    # A custom registry that does NOT have a unique kind -- pick
    # anything but make sure the wiring reads the LIVE registry.
    config = {
        "model": {
            "dim": _TEST_DIM,
            "vocab_size": _TEST_VOCAB,
            "max_seq_len": _TEST_MAX_SEQ_LEN,
            "n_blocks": _TEST_N_LAYERS,
            "n_heads": _TEST_N_HEADS,
            "head_dim": _TEST_HEAD_DIM,
        },
        "growth": {
            "max_rounds": 1,
            "train_steps_per_round": 1,
            "integrate_max_steps": 1,
            "lr": 1e-3,
            "seed": 0,
            "min_history": 1,
            "window": 2,
            "slope_threshold": 1.0,
            "trainable_window_blocks": 3,
        },
        "freeze": {"thaw_steps": 2},
        "consolidation": {"ratio": 0.01, "min_samples": 2, "seed": 0},
        "warm_steps": 0,
    }
    from evolutionai.core.interfaces.trainer import TrainLoop
    from evolutionai.core.types.records import SegmentResult

    class _StubLoop(TrainLoop):
        def __init__(self) -> None:
            self._step_count = 0

        def run_segment(self, *, steps, **kwargs):
            self._step_count += int(steps)
            loss = 1.0 / (1.0 + float(self._step_count))
            return SegmentResult(
                closing_loss=loss,
                steps_used=int(steps),
                loss_curve=(loss,) * int(steps),
                extras={},
            )

    session = wiring.build_graph(
        config,
        train_loop=_StubLoop(),
    )
    assert session.growth_controller.config.trainable_window_blocks == 3
    assert session.growth_controller._trainable_window_blocks == 3
    assert session.growth_controller._catalog_hash == catalog_hash
