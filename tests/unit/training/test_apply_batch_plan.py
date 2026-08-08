"""Plan §B1 -- ``evolutionai.training.batch_policy.apply_batch_plan``.

The composition-root entry point (plan §B1 s.207-222) that propagates a
frozen ``BatchPlan`` to every consumer in lock-step:

  1. ``train_loop.set_accum_steps(plan.accum_steps)``
  2. ``train_corpus.set_batch_size(plan.micro_batch)``
  3. ``val_corpus.set_batch_size(plan.micro_batch)`` (skipped if same obj)
  4. ``growth_controller.bind_token_batch_fn(<new closure>)``

The single-entry-point design prevents partial updates that would break
the ``token_batch_fn`` identity check inside ``GrowthController``.

These tests use duck-typed fakes so the helper stays decoupled from
heavy ``MindNetwork`` / ``TrainLoopImpl`` wiring.
"""

from __future__ import annotations

from typing import Callable

import pytest
from evolutionai.core.types.records import BatchPlan
from evolutionai.training.batch_policy import apply_batch_plan


class _FakeTrainLoop:
    def __init__(self, accum_steps: int = 1) -> None:
        self.accum_steps = accum_steps
        self.set_calls: list[int] = []

    def set_accum_steps(self, n: int) -> None:
        self.set_calls.append(n)
        self.accum_steps = n


class _FakeCorpus:
    def __init__(self, batch_size: int = 1) -> None:
        self.batch_size = batch_size
        self.set_calls: list[int] = []
        self.random_batch_calls: list[int] = []
        self._random_batch_return: object = None

    def set_batch_size(self, n: int) -> None:
        self.set_calls.append(n)
        self.batch_size = n

    def random_batch(self, n: int, rng: object) -> object:
        self.random_batch_calls.append(n)
        return self._random_batch_return


class _FakeGrowthController:
    def __init__(self, fn: Callable[[int], object] | None = None) -> None:
        self._fn = fn
        self.bind_calls: list[Callable[[int], object]] = []

    def bind_token_batch_fn(self, fn: Callable[[int], object]) -> None:
        self.bind_calls.append(fn)
        self._fn = fn


@pytest.fixture
def train_corpus() -> _FakeCorpus:
    return _FakeCorpus(batch_size=8)


@pytest.fixture
def val_corpus() -> _FakeCorpus:
    return _FakeCorpus(batch_size=8)


@pytest.fixture
def growth_controller() -> _FakeGrowthController:
    return _FakeGrowthController()


@pytest.mark.unit
def test_apply_batch_plan_updates_all_four_consumers(
    train_corpus: _FakeCorpus,
    val_corpus: _FakeCorpus,
    growth_controller: _FakeGrowthController,
) -> None:
    train_loop = _FakeTrainLoop(accum_steps=1)
    plan = BatchPlan(
        micro_batch=32,
        accum_steps=4,
        seq_len=2048,
        target_tokens_per_step=262144,
        effective_tokens=262144,
    )

    apply_batch_plan(
        plan=plan,
        train_loop=train_loop,
        train_corpus=train_corpus,
        val_corpus=val_corpus,
        growth_controller=growth_controller,
    )

    assert train_loop.accum_steps == 4
    assert train_loop.set_calls == [4]
    assert train_corpus.batch_size == 32
    assert train_corpus.set_calls == [32]
    assert val_corpus.batch_size == 32
    assert val_corpus.set_calls == [32]
    assert len(growth_controller.bind_calls) == 1


@pytest.mark.unit
def test_apply_batch_plan_rebinds_token_batch_fn_with_plan_micro_batch(
    train_corpus: _FakeCorpus,
    val_corpus: _FakeCorpus,
    growth_controller: _FakeGrowthController,
) -> None:
    """The new ``_token_batch_fn`` closure must produce a batch whose
    leading dimension equals ``plan.micro_batch`` -- the identity-check
    contract inside ``GrowthController._identity_check`` compares the
    live corpus batch against this closure's output. A mismatch would
    silently break grow-commit."""

    train_loop = _FakeTrainLoop(accum_steps=1)
    plan = BatchPlan(
        micro_batch=16,
        accum_steps=2,
        seq_len=512,
        target_tokens_per_step=16384,
        effective_tokens=16384,
    )

    apply_batch_plan(
        plan=plan,
        train_loop=train_loop,
        train_corpus=train_corpus,
        val_corpus=val_corpus,
        growth_controller=growth_controller,
    )

    assert len(growth_controller.bind_calls) == 1
    new_fn = growth_controller.bind_calls[0]
    x_sentinel = object()
    y_sentinel = object()
    train_corpus._random_batch_return = (x_sentinel, y_sentinel)
    assert new_fn(0) is x_sentinel
    assert train_corpus.random_batch_calls == [16]


@pytest.mark.unit
def test_apply_batch_plan_skips_val_corpus_when_same_object(
    train_corpus: _FakeCorpus,
    growth_controller: _FakeGrowthController,
) -> None:
    """If ``train_corpus is val_corpus`` (shared instance) the helper
    must call ``set_batch_size`` exactly ONCE, not twice. A double call
    is wasted but harmless; the contract is correctness + minimum work."""

    train_loop = _FakeTrainLoop(accum_steps=1)
    plan = BatchPlan(
        micro_batch=8,
        accum_steps=1,
        seq_len=2048,
        target_tokens_per_step=16384,
        effective_tokens=16384,
    )

    apply_batch_plan(
        plan=plan,
        train_loop=train_loop,
        train_corpus=train_corpus,
        val_corpus=train_corpus,
        growth_controller=growth_controller,
    )

    assert train_corpus.set_calls == [8]


@pytest.mark.unit
def test_apply_batch_plan_partial_rollback_on_train_corpus_failure(
    val_corpus: _FakeCorpus,
    growth_controller: _FakeGrowthController,
) -> None:
    """If any consumer raises mid-flight, the helper must roll back the
    updates that already succeeded so the live state matches the
    pre-call configuration. Without rollback, a half-applied plan would
    leave train_loop.accum_steps=N but train_corpus.batch_size=old --
    a poison invariant the next run_segment would crash on."""

    class _BoomCorpus(_FakeCorpus):
        def set_batch_size(self, n: int) -> None:
            raise RuntimeError("val corpus rejects new batch_size")

    train_loop = _FakeTrainLoop(accum_steps=2)
    train_corpus = _FakeCorpus(batch_size=8)
    val_corpus = _BoomCorpus(batch_size=8)

    plan = BatchPlan(
        micro_batch=16,
        accum_steps=4,
        seq_len=2048,
        target_tokens_per_step=131072,
        effective_tokens=131072,
    )

    with pytest.raises(RuntimeError, match="val corpus rejects"):
        apply_batch_plan(
            plan=plan,
            train_loop=train_loop,
            train_corpus=train_corpus,
            val_corpus=val_corpus,
            growth_controller=growth_controller,
        )

    assert train_loop.accum_steps == 2
    assert train_loop.set_calls == [4, 2]
    assert train_corpus.batch_size == 8
    assert train_corpus.set_calls == [16, 8]
    assert growth_controller.bind_calls == []


@pytest.mark.unit
def test_apply_batch_plan_returns_the_applied_plan(
    train_corpus: _FakeCorpus,
    val_corpus: _FakeCorpus,
    growth_controller: _FakeGrowthController,
) -> None:
    train_loop = _FakeTrainLoop(accum_steps=1)
    plan = BatchPlan(
        micro_batch=4,
        accum_steps=8,
        seq_len=128,
        target_tokens_per_step=4096,
        effective_tokens=4096,
    )

    returned = apply_batch_plan(
        plan=plan,
        train_loop=train_loop,
        train_corpus=train_corpus,
        val_corpus=val_corpus,
        growth_controller=growth_controller,
    )

    assert returned is plan


@pytest.mark.unit
def test_apply_batch_plan_is_pure_with_respect_to_plan(
    train_corpus: _FakeCorpus,
    val_corpus: _FakeCorpus,
    growth_controller: _FakeGrowthController,
) -> None:
    """Calling ``apply_batch_plan`` twice with the same plan must not
    produce drift in the consumers -- ``BatchPlan`` is frozen, the
    helper must be idempotent."""

    train_loop = _FakeTrainLoop(accum_steps=1)
    plan = BatchPlan(
        micro_batch=8,
        accum_steps=2,
        seq_len=512,
        target_tokens_per_step=8192,
        effective_tokens=8192,
    )

    apply_batch_plan(
        plan=plan,
        train_loop=train_loop,
        train_corpus=train_corpus,
        val_corpus=val_corpus,
        growth_controller=growth_controller,
    )
    snapshot_loop = train_loop.accum_steps
    snapshot_corpus = train_corpus.batch_size
    snapshot_val = val_corpus.batch_size
    snapshot_binds = len(growth_controller.bind_calls)

    apply_batch_plan(
        plan=plan,
        train_loop=train_loop,
        train_corpus=train_corpus,
        val_corpus=val_corpus,
        growth_controller=growth_controller,
    )

    assert train_loop.accum_steps == snapshot_loop == 2
    assert train_corpus.batch_size == snapshot_corpus == 8
    assert val_corpus.batch_size == snapshot_val == 8
    assert len(growth_controller.bind_calls) == snapshot_binds + 1


@pytest.mark.unit
def test_apply_batch_plan_token_closure_unpacks_x_y_tuple(
    train_corpus: _FakeCorpus,
    val_corpus: _FakeCorpus,
    growth_controller: _FakeGrowthController,
) -> None:
    """Plan §C / Phase B1 binding contract: ``GrowthController._identity_check``
    feeds the bound ``_token_batch_fn(seed)`` output straight into
    ``self._net.embed(tokens)``. ``embed`` requires a token tensor; if
    the closure returned the raw ``(x, y)`` tuple from
    ``corpus.random_batch``, the first identity check after a commit
    would raise inside ``embed`` and ``_identity_check`` would return
    ``False`` -- a silent rollback bug that masks every post-commit
    re-probe. The closure MUST unpack the tuple and yield only ``x``."""

    train_loop = _FakeTrainLoop(accum_steps=1)
    plan = BatchPlan(
        micro_batch=8,
        accum_steps=2,
        seq_len=512,
        target_tokens_per_step=8192,
        effective_tokens=8192,
    )

    apply_batch_plan(
        plan=plan,
        train_loop=train_loop,
        train_corpus=train_corpus,
        val_corpus=val_corpus,
        growth_controller=growth_controller,
    )

    new_fn = growth_controller.bind_calls[0]
    x_tensor = object()
    y_tensor = object()
    train_corpus._random_batch_return = (x_tensor, y_tensor)

    returned = new_fn(0)

    assert returned is x_tensor
    assert returned is not y_tensor


@pytest.mark.unit
def test_apply_batch_plan_token_closure_does_not_crash_on_x_y(
    train_corpus: _FakeCorpus,
    val_corpus: _FakeCorpus,
    growth_controller: _FakeGrowthController,
) -> None:
    """The closure must NOT raise on the canonical ``(x, y)`` tuple
    contract -- ``_identity_check`` would otherwise ``return False``
    via its bare ``except Exception`` and the run would silently
    rollback every commit."""

    train_loop = _FakeTrainLoop(accum_steps=1)
    plan = BatchPlan(
        micro_batch=4,
        accum_steps=1,
        seq_len=128,
        target_tokens_per_step=512,
        effective_tokens=512,
    )

    apply_batch_plan(
        plan=plan,
        train_loop=train_loop,
        train_corpus=train_corpus,
        val_corpus=val_corpus,
        growth_controller=growth_controller,
    )

    train_corpus._random_batch_return = (object(), object())

    growth_controller.bind_calls[0](0)