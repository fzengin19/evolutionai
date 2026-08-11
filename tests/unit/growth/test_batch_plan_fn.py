"""Plan §C -- ``GrowthControllerImpl.batch_plan_fn`` post-commit hook.

After a successful growth commit the engine may want to re-probe the
GPU for a new micro-batch ceiling (``wiring.autofit_batch_plan``)
and propagate the resulting ``BatchPlan`` to all four consumers via
``apply_batch_plan``. The hook is injected at composition time so the
controller does NOT know about CUDA, the autofit engine, or any other
side-effecting runtime -- it only knows "after a commit, call the
closure with the live net".

These tests pin only the binding contract: a setter / constructor
parameter that the ``run()`` loop invokes once per successful commit.
The integration of ``apply_batch_plan`` into the resume path is
exercised by ``scripts/grow.py`` integration tests.

SPEC: ``GrowthControllerImpl.masked_block_factory`` DI seam
----------------------------------------------------------
The ``masked_block_factory`` constructor parameter is a swappable
production default-fallback hook for the docked block's wrapper class
(this is the exact same shape as every other injectable parameter
on this constructor). Production callers pass nothing (the default
resolves to the real ``MaskedBlock``); experiments that need to vary
the wrapper's gradient / blend semantics inject a ``MaskedBlock``
subclass. The tests below pin the four criteria from the SPEC:

  1. default is byte-identical (``type(wrapped) is MaskedBlock``);
  2. the injected factory is invoked with the exact same kwargs;
  3. the injected factory's return value is what gets docked
     (not a hard-coded fallback that ignores the factory);
  4. the constructor parameter is keyword-only with default ``None``,
     positioned after ``on_round_end``.
"""

from __future__ import annotations

import inspect
from typing import Callable

import pytest
from evolutionai.config.growth import resolve_lego_preset
from evolutionai.growth.growth_controller import GrowthControllerImpl
from evolutionai.growth.saturation_detector import StepBudgetSaturationDetector
from evolutionai.model.lego.block import LegoBlockImpl
from evolutionai.model.lego.spec import build_lego_spec
from evolutionai.model.network import MindNetwork
from evolutionai.model.wrappers.identity_block import IdentityBlock
from evolutionai.model.wrappers.masked_block import MaskedBlock


def _make_controller(
    batch_plan_fn: Callable[[object], object] | None = None,
    masked_block_factory: Callable[..., MaskedBlock] | None = None,
) -> GrowthControllerImpl:
    return GrowthControllerImpl(
        net=None,  # type: ignore[arg-type]
        train_loop=None,  # type: ignore[arg-type]
        optimizer_factory=None,  # type: ignore[arg-type]
        state_store=None,  # type: ignore[arg-type]
        integration=None,  # type: ignore[arg-type]
        token_batch_fn=lambda seed: None,
        detector=StepBudgetSaturationDetector(every_n_steps=10_000),
        batch_plan_fn=batch_plan_fn,
        masked_block_factory=masked_block_factory,
    )


def _make_real_net() -> MindNetwork:
    """The cheapest real ``MindNetwork`` that drives ``_append_lego``.

    Mirrors ``test_footgun_closure._make_net``'s dim budget (32/64/8/4/2
    blocks) so the tests stay on CPU and run in well under a second.
    """
    block_specs = (
        {
            "position": "rope",
            "attention": "softmax",
            "ffn": "swiglu",
            "norm": "pre_rms",
            "cross": "none",
        },
        {
            "position": "rope",
            "attention": "softmax",
            "ffn": "swiglu",
            "norm": "pre_rms",
            "cross": "none",
        },
    )
    cross_specs = ({"cross": "none"}, {"cross": "none"})
    return MindNetwork(
        dim=32, vocab_size=64, max_seq_len=8, n_blocks=2,
        block_specs=block_specs, cross_specs=cross_specs,
        n_heads=4, head_dim=8,
    )


def _make_docked_controller(
    *, masked_block_factory: Callable[..., MaskedBlock] | None = None,
) -> GrowthControllerImpl:
    """Build a controller wired with a real (tiny) ``MindNetwork`` so
    ``_append_lego`` can run for real against the live block registry.

    The other DI seams stay ``None`` / stub because the seam tests drive
    ``_append_lego`` directly -- they do not need a working ``run()``
    loop, only the dock path (which is the only place the factory is
    invoked).
    """
    net = _make_real_net()
    return GrowthControllerImpl(
        net=net,
        train_loop=None,  # type: ignore[arg-type]
        optimizer_factory=None,  # type: ignore[arg-type]
        state_store=None,  # type: ignore[arg-type]
        integration=None,  # type: ignore[arg-type]
        token_batch_fn=lambda seed: None,
        detector=StepBudgetSaturationDetector(every_n_steps=10_000),
        masked_block_factory=masked_block_factory,
    )


def _a_seq_spec():
    """The minimal ``LegoSpec`` accepted by ``_append_lego`` (any
    shipped preset works; the actual Lego block layout is irrelevant
    to the DI seam -- the dock path only needs the spec to construct
    a ``LegoBlockImpl``)."""
    return build_lego_spec(resolve_lego_preset("cold"))


@pytest.mark.unit
def test_constructor_accepts_optional_batch_plan_fn() -> None:
    """The hook is OPTIONAL: pre-§C composition roots that never pass
    ``batch_plan_fn`` must keep working (the field stores ``None`` and
    the ``run()`` loop short-circuits)."""

    controller = _make_controller()

    assert hasattr(controller, "_batch_plan_fn")
    assert controller._batch_plan_fn is None


@pytest.mark.unit
def test_constructor_wires_supplied_batch_plan_fn() -> None:
    sentinel = object()

    def fn(net):  # pragma: no cover - binding contract only
        return sentinel

    controller = _make_controller(batch_plan_fn=fn)

    assert controller._batch_plan_fn is fn


@pytest.mark.unit
def test_batch_plan_fn_is_invokable_with_live_net() -> None:
    """The hook signature is ``(net) -> BatchPlan | None``. A
    composition root that wants to re-probe and apply passes a closure
    that captures the net + the wiring context; the controller calls it
    with the live ``MindNetwork`` after a successful commit."""

    captured_nets: list[object] = []

    def fn(net):
        captured_nets.append(net)
        return None

    controller = _make_controller(batch_plan_fn=fn)

    fake_net = object()
    controller._batch_plan_fn(fake_net)

    assert captured_nets == [fake_net]


@pytest.mark.unit
def test_batch_plan_fn_returning_none_is_a_valid_noop() -> None:
    """The hook may return ``None`` to signal "no plan change this
    round" (e.g. the probe hit the same micro-batch ceiling). The
    controller does NOT enforce a non-``None`` return -- the caller
    decides whether to mutate the live loop."""

    controller = _make_controller(batch_plan_fn=lambda net: None)

    assert controller._batch_plan_fn(object()) is None


# ---------------------------------------------------------------------------
# SPEC: ``GrowthControllerImpl.masked_block_factory`` DI seam
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_default_factory_falls_back_to_real_masked_block() -> None:
    """Production callers omit ``masked_block_factory`` (or pass
    ``None``). The controller's internal fallback MUST resolve to the
    real ``MaskedBlock`` class -- the exact ``type`` must be
    ``MaskedBlock`` (not just any ``MaskWrapper`` subclass), because
    the rest of the codebase narrows on the production type via
    ``isinstance``/attribute access on production paths. This is the
    hard regression gate against an accidental ``self._masked_block_factory
    or SomeOtherType`` default."""

    controller = _make_docked_controller()
    assert controller._masked_block_factory is MaskedBlock, (
        "default factory must be the real MaskedBlock class (the "
        "production fallback is the class object, not a factory)"
    )

    blocks_before = len(controller._net.blocks)
    controller._append_lego(_a_seq_spec())
    wrapped = controller._net.blocks[-1]

    assert type(wrapped) is MaskedBlock, (
        f"default-path dock must produce a real MaskedBlock instance, "
        f"got {type(wrapped).__name__}"
    )
    assert isinstance(wrapped.base, IdentityBlock)
    assert wrapped.base.dim == int(controller._net.dim)
    # The SPEC pins ``new=LegoBlockImpl(...)`` (the freshly-built
    # dock target). The seam MUST pass the real LegoBlockImpl, not a
    # substitute (e.g. another IdentityBlock) -- MaskedBlock has no
    # runtime type validation, so a weak test that only asserts
    # ``new is not base`` would let a regression survive.
    assert isinstance(wrapped.new, LegoBlockImpl), (
        f"default-path dock must wire a real LegoBlockImpl as "
        f"``new`` (SPEC §3.2 dock contract); got "
        f"{type(wrapped.new).__name__}"
    )
    assert wrapped._learnable_gate is True
    assert len(controller._net.blocks) == blocks_before + 1


@pytest.mark.unit
def test_injected_factory_is_invoked_with_exact_kwargs() -> None:
    """The factory SUBSTITUTES for the production ``MaskedBlock(...)``
    call. The kwarg shape MUST match the production call verbatim
    (``base=IdentityBlock(dim), new=<LegoBlockImpl>, learnable_gate=True``)
    so an experiment author can write a drop-in subclass constructor."""

    calls: list[dict[str, object]] = []

    def spy_factory(**kwargs):
        calls.append(kwargs)
        return MaskedBlock(**kwargs)

    controller = _make_docked_controller(masked_block_factory=spy_factory)
    blocks_before = len(controller._net.blocks)
    controller._append_lego(_a_seq_spec())

    assert len(calls) == 1, (
        f"injected factory must be invoked exactly once per dock; "
        f"got {len(calls)}"
    )
    call = calls[0]
    assert set(call.keys()) == {"base", "new", "learnable_gate"}, (
        f"injected factory must receive the exact SPEC §3.2 kwargs; "
        f"got keys {sorted(call.keys())}"
    )
    assert isinstance(call["base"], IdentityBlock)
    assert int(call["base"].dim) == int(controller._net.dim)
    assert call["learnable_gate"] is True
    # ``new`` is a freshly-built ``LegoBlockImpl`` (SPEC §3.2 dock
    # contract). The seam must pass the real LegoBlockImpl, not a
    # substitute (e.g. another IdentityBlock) -- MaskedBlock has no
    # runtime type validation, so a weak test that only asserts
    # ``new is not base`` would let a regression that swaps the
    # ``new_block`` argument survive.
    assert isinstance(call["new"], LegoBlockImpl), (
        f"injected factory must receive a real LegoBlockImpl as "
        f"``new`` (SPEC §3.2 dock contract); got "
        f"{type(call['new']).__name__}"
    )
    assert call["new"] is not call["base"]
    assert len(controller._net.blocks) == blocks_before + 1


@pytest.mark.unit
def test_injected_factory_return_value_is_what_gets_docked() -> None:
    """The dock path MUST use the factory's return value, not a
    hard-coded fallback. A test-local ``MaskedBlock`` subclass is
    a distinguishable instance -- assert ``self._net.blocks[-1] is``
    that exact instance (not a copy, not the production default)."""

    class _SpyMaskedBlock(MaskedBlock):
        """Trivial test-local subclass; the production class is never
        subclassed by anyone in ``evolutionai/`` -- the experiment
        lane keeps the decoupled-gradient subclass in
        ``experiments/<slug>/code/``."""

    spy_instance = None

    def factory(**kwargs):
        nonlocal spy_instance
        spy_instance = _SpyMaskedBlock(**kwargs)
        return spy_instance

    controller = _make_docked_controller(masked_block_factory=factory)
    blocks_before = len(controller._net.blocks)
    controller._append_lego(_a_seq_spec())

    assert spy_instance is not None, "factory must have been invoked"
    assert controller._net.blocks[-1] is spy_instance, (
        "docked block must be the factory's return value, not a "
        "hard-coded MaskedBlock fallback"
    )
    assert type(controller._net.blocks[-1]) is _SpyMaskedBlock, (
        "docked block must preserve the factory's exact subclass "
        "type (not silently coerce to the production MaskedBlock)"
    )
    assert len(controller._net.blocks) == blocks_before + 1


@pytest.mark.unit
def test_constructor_parameter_is_keyword_only_with_default_none() -> None:
    """The seam is exposed as a keyword-only parameter with default
    ``None``, positioned AFTER ``on_round_end`` (the SPEC's required
    insertion point -- keeps the existing six-parameter order
    intact for every keyword caller; all current callers use
    keywords, so ordering matters only for the new parameter's
    relative position, not for reordering the prior six)."""

    sig = inspect.signature(GrowthControllerImpl.__init__)
    params = list(sig.parameters.values())

    assert "masked_block_factory" in sig.parameters, (
        "GrowthControllerImpl.__init__ must accept masked_block_factory"
    )
    factory_param = sig.parameters["masked_block_factory"]
    assert factory_param.kind is inspect.Parameter.KEYWORD_ONLY, (
        "masked_block_factory must be keyword-only (matches the rest "
        "of the constructor's keyword-only DI surface)"
    )
    assert factory_param.default is None, (
        "masked_block_factory must default to None so production "
        "callers (which pass nothing) get the real MaskedBlock"
    )

    # Position check: the new parameter must come AFTER ``on_round_end``.
    on_round_end_idx = next(
        i for i, p in enumerate(params) if p.name == "on_round_end"
    )
    factory_idx = next(
        i for i, p in enumerate(params) if p.name == "masked_block_factory"
    )
    assert factory_idx == on_round_end_idx + 1, (
        f"masked_block_factory must be the parameter IMMEDIATELY "
        f"after on_round_end (SPEC §3.1 insertion point); got "
        f"on_round_end at index {on_round_end_idx} and "
        f"masked_block_factory at index {factory_idx}"
    )
