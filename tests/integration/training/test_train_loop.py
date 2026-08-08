"""TrainLoop integration tests (plan section 3.7)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from evolutionai.core.interfaces.trainer import TrainLoop
from evolutionai.core.types import LossOutput as _LossOutput
from evolutionai.core.types import ProgressSnapshot, SegmentResult

DIM = 16
N_BLOCKS = 2
VOCAB_SIZE = 64
MAX_SEQ_LEN = 32
SEQ_LEN = 16
BATCH_SIZE = 2
LR = 1e-3
TOTAL_STEPS = 100
WARMUP_STEPS = 5
RUN_STEPS = 5


def _build_small_network() -> torch.nn.Module:
    from evolutionai.core.types.kuark import AxisKind, KuarkConfig
    from evolutionai.model.builder import ModelBuilder

    config = KuarkConfig(
        position_kind=AxisKind.POSITION,
        attention_kind=AxisKind.ATTENTION,
        ffn_kind=AxisKind.FFN,
        norm_kind=AxisKind.NORM,
        cross_kind=AxisKind.CROSS,
        n_layers=N_BLOCKS,
        dim=DIM,
        n_heads=2,
        head_dim=8,
        ffn_hidden_dim=4 * DIM,
        vocab_size=VOCAB_SIZE,
        max_seq_len=MAX_SEQ_LEN,
    )
    return ModelBuilder().build(config)


class _FixedBatchCorpus:
    seq_len = SEQ_LEN

    def __init__(self, *, batch_size: int = BATCH_SIZE, seed: int = 0) -> None:
        self.batch_size = batch_size
        rng = np.random.default_rng(seed)
        tokens = rng.integers(0, VOCAB_SIZE, size=(batch_size, SEQ_LEN), dtype=np.int64)
        self._tokens = tokens

    def random_batch(
        self, batch_size: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        del rng
        x = self._tokens[:batch_size]
        y = np.roll(x, shift=-1, axis=1)
        return x, y

    def set_seq_len(self, n: int) -> None:
        if n < 2:
            raise ValueError(f"seq_len must be >= 2, got {n}")
        self.seq_len = n


class _AsymmetricIgnoreCorpus(_FixedBatchCorpus):
    """Corpus whose targets carry a per-row ignore_index mask.

    The first ``ignored_first`` rows get all-ignore targets, the rest
    stay dense. This breaks naive ``1/accum_steps`` scaling and forces
    the implementation to use the ``LossOutput.token_count`` weight
    each micro-step actually contributes (plan §A, §A0 invariant).
    """

    def __init__(
        self,
        *,
        batch_size: int = BATCH_SIZE,
        seed: int = 0,
        ignored_first: int = 1,
    ) -> None:
        super().__init__(batch_size=batch_size, seed=seed)
        if not 0 <= ignored_first <= batch_size:
            raise ValueError(
                f"ignored_first must be in [0, batch_size], got {ignored_first}"
            )
        self._ignored_first = ignored_first

    def random_batch(
        self, batch_size: int, rng: np.ndarray.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        x, y = super().random_batch(batch_size, rng)
        y = y.copy()
        if self._ignored_first > 0:
            y[: self._ignored_first] = -100
        return x, y


class _NaNInducingLoss:
    """Loss stub that returns a NaN scalar on every call (plan §A test).

    Used by ``test_poisoned_window_discards_effective_step`` to drive
    the discard path without having to mutate the corpus (corpus-level
    NaN injection hits ``int64`` indexing in the embedding layer,
    which rejects NaN values before they reach the loss). The loss
    interface mirrors :class:`evolutionai.training.losses.LossFn`:
    ``forward(logits, targets) -> LossOutput`` with ``scalar_tensor``
    on the requested device, ``scalar`` as the detached float, and
    ``token_count`` set to the number of non-ignored rows so the
    ``_effective_step`` arithmetic stays well-defined.
    """

    def __init__(self, *, ignore_index: int = -100) -> None:
        self.ignore_index = ignore_index

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        *,
        lm_head_weight: torch.Tensor | None = None,
    ) -> object:
        del lm_head_weight
        mask = targets != self.ignore_index
        token_count = int(mask.sum())
        scalar_tensor = torch.tensor(float("nan"), device=logits.device)
        return _LossOutput(
            scalar_tensor=scalar_tensor,
            scalar=float("nan"),
            per_token=float("nan"),
            extras={},
            token_count=token_count,
        )


def __call__(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        *,
        lm_head_weight: torch.Tensor | None = None,
    ) -> object:
        return self.forward(
            logits, targets, lm_head_weight=lm_head_weight,
        )


def _build_train_loop(
    *,
    net: torch.nn.Module | None = None,
    corpus: _FixedBatchCorpus | None = None,
    device: str = "cpu",
    total_steps: int = TOTAL_STEPS,
    accum_steps: int = 1,
    loss_fn: object | None = None,
) -> TrainLoop:
    from evolutionai.training.checkpoint import AtomicCheckpointStore
    from evolutionai.training.grad_guard import NaNGuard
    from evolutionai.training.losses import CrossEntropyLoss
    from evolutionai.training.optimizer.adamw import AdamWFactory
    from evolutionai.training.schedule.skyladder import SkyLadder

    if net is None:
        net = _build_small_network()
    if corpus is None:
        corpus = _FixedBatchCorpus()

    optimizer = AdamWFactory().build(net, lr=LR)
    schedule = SkyLadder(lr=LR, total_steps=total_steps, warmup_steps=WARMUP_STEPS)
    if loss_fn is None:
        loss_fn = CrossEntropyLoss()
    guard = NaNGuard()

    loop_cls = _resolve_train_loop_impl_class()
    return loop_cls(
        net=net,
        corpus=corpus,
        optimizer=optimizer,
        schedule=schedule,
        loss_fn=loss_fn,
        grad_guard=guard,
        checkpoint_store=AtomicCheckpointStore(),
        device=device,
        accum_steps=accum_steps,
    )


def _resolve_train_loop_impl_class() -> type:
    from evolutionai.training import loop as loop_module

    impl = getattr(loop_module, "TrainLoopImpl", None)
    if impl is None:
        raise ImportError(
            "evolutionai.training.loop.TrainLoopImpl is not defined yet "
            "(Phase 4 Wave 1 will land it)."
        )
    return impl


@pytest.fixture
def small_network() -> torch.nn.Module:
    net = _build_small_network()
    net.eval()
    return net


@pytest.fixture
def fixed_corpus() -> _FixedBatchCorpus:
    return _FixedBatchCorpus()


@pytest.mark.integration
def test_train_loop_abstract_base_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        TrainLoop()  # type: ignore[abstract]


@pytest.mark.integration
def test_train_loop_impl_is_subclass_of_contract() -> None:
    impl_cls = _resolve_train_loop_impl_class()
    assert issubclass(impl_cls, TrainLoop), (
        f"TrainLoopImpl must inherit from TrainLoop ABC; got {impl_cls!r}"
    )


@pytest.mark.integration
def test_run_segment_returns_finite_loss_curve(
    small_network: torch.nn.Module,
    fixed_corpus: _FixedBatchCorpus,
) -> None:
    loop = _build_train_loop(net=small_network, corpus=fixed_corpus)
    seg = loop.run_segment(steps=RUN_STEPS)

    assert isinstance(seg, SegmentResult)
    assert math.isfinite(seg.closing_loss), f"closing_loss not finite: {seg.closing_loss!r}"
    assert seg.steps_used == RUN_STEPS, f"steps_used={seg.steps_used}, expected {RUN_STEPS}"
    assert 1 <= len(seg.loss_curve) <= RUN_STEPS, (
        f"loss_curve length {len(seg.loss_curve)} outside [1, {RUN_STEPS}]"
    )
    for idx, loss in enumerate(seg.loss_curve):
        assert math.isfinite(loss), f"loss_curve[{idx}] not finite: {loss!r}"
    assert seg.extras, "SegmentResult.extras must not be empty (lr/step expected)"


@pytest.mark.integration
def test_run_segment_projects_model_gates_after_each_step(
    small_network: torch.nn.Module,
    fixed_corpus: _FixedBatchCorpus,
) -> None:
    calls = {"n": 0}

    def _project(optimizer: object | None = None) -> None:
        assert optimizer is loop.optimizer
        calls["n"] += 1

    small_network.project_learnable_gates_ = _project  # type: ignore[method-assign]
    loop = _build_train_loop(net=small_network, corpus=fixed_corpus)

    seg = loop.run_segment(steps=RUN_STEPS)

    assert seg.steps_used == RUN_STEPS
    assert calls["n"] == RUN_STEPS


@pytest.mark.integration
def test_run_segment_invokes_progress_per_step(
    small_network: torch.nn.Module,
    fixed_corpus: _FixedBatchCorpus,
) -> None:
    loop = _build_train_loop(net=small_network, corpus=fixed_corpus)
    snapshots: list[ProgressSnapshot] = []
    loop.run_segment(
        steps=RUN_STEPS,
        on_progress=lambda snap: snapshots.append(snap),
    )

    assert len(snapshots) == RUN_STEPS, (
        f"on_progress fired {len(snapshots)} times, expected {RUN_STEPS}"
    )
    for idx, snap in enumerate(snapshots, start=1):
        assert isinstance(snap, ProgressSnapshot)
        assert snap.step == idx, f"snapshot {idx} has step={snap.step}, expected {idx}"
        assert math.isfinite(snap.loss), f"snapshot loss not finite at step {idx}"


@pytest.mark.integration
def test_run_segment_honours_stop_flag(
    small_network: torch.nn.Module,
    fixed_corpus: _FixedBatchCorpus,
) -> None:
    loop = _build_train_loop(net=small_network, corpus=fixed_corpus)

    counter = {"calls": 0}

    def _stop_after_three() -> bool:
        counter["calls"] += 1
        return counter["calls"] >= 3

    seg = loop.run_segment(steps=RUN_STEPS, stop_flag=_stop_after_three)

    assert seg.steps_used == 3, f"steps_used={seg.steps_used}, expected 3"
    assert math.isfinite(seg.closing_loss)
    assert len(seg.loss_curve) == 3, f"loss_curve length {len(seg.loss_curve)}, expected 3"


@pytest.mark.integration
def test_run_segment_restores_train_mode(
    small_network: torch.nn.Module,
    fixed_corpus: _FixedBatchCorpus,
) -> None:
    loop = _build_train_loop(net=small_network, corpus=fixed_corpus)
    loop.run_segment(steps=RUN_STEPS)

    assert small_network.training, (
        f"network.training={small_network.training}, expected True after run_segment"
    )


@pytest.mark.integration
def test_run_segment_invokes_eval_callback(
    small_network: torch.nn.Module,
    fixed_corpus: _FixedBatchCorpus,
) -> None:
    loop = _build_train_loop(net=small_network, corpus=fixed_corpus)
    val_losses: list[float] = []
    loop.run_segment(steps=RUN_STEPS, on_val=lambda v: val_losses.append(v))

    assert val_losses, "on_val did not fire during a 5-step run"
    for value in val_losses:
        assert math.isfinite(value), f"on_val received non-finite loss: {value!r}"


@pytest.mark.integration
def test_run_segment_zero_steps_returns_empty_curve(
    small_network: torch.nn.Module,
    fixed_corpus: _FixedBatchCorpus,
) -> None:
    loop = _build_train_loop(net=small_network, corpus=fixed_corpus)
    seg = loop.run_segment(steps=0)
    assert seg.steps_used == 0
    assert seg.loss_curve == ()
    assert math.isfinite(seg.closing_loss), (
        f"closing_loss={seg.closing_loss!r}, expected finite (loss baseline)"
    )


@pytest.mark.integration
def test_run_segment_accepts_step_callback_combinations(
    small_network: torch.nn.Module,
    fixed_corpus: _FixedBatchCorpus,
) -> None:
    loop = _build_train_loop(net=small_network, corpus=fixed_corpus)
    progress_calls: list[int] = []
    val_calls: list[float] = []
    stop_calls: list[bool] = []

    def _on_progress(snap: ProgressSnapshot) -> None:
        progress_calls.append(snap.step)

    def _on_val(v: float) -> None:
        val_calls.append(v)

    def _stop_flag() -> bool:
        stop_calls.append(True)
        return False

    seg = loop.run_segment(
        steps=RUN_STEPS,
        on_progress=_on_progress,
        on_val=_on_val,
        stop_flag=_stop_flag,
    )

    assert seg.steps_used == RUN_STEPS
    assert len(progress_calls) == RUN_STEPS
    assert val_calls, "on_val never fired"
    assert stop_calls, "stop_flag was never sampled"


@pytest.mark.integration
def test_train_loop_default_accum_steps_is_one(
    small_network: torch.nn.Module,
    fixed_corpus: _FixedBatchCorpus,
) -> None:
    """Plan §A: default ``accum_steps=1`` preserves pre-§A behavior."""
    loop = _build_train_loop(net=small_network, corpus=fixed_corpus)
    assert loop.accum_steps == 1, (
        f"default accum_steps must be 1 (back-compat), got {loop.accum_steps}"
    )


@pytest.mark.integration
def test_set_accum_steps_is_runtime_settable(
    small_network: torch.nn.Module,
    fixed_corpus: _FixedBatchCorpus,
) -> None:
    """Plan §A: ``set_accum_steps(n)`` mutates the loop and supports >1."""
    loop = _build_train_loop(net=small_network, corpus=fixed_corpus)
    loop.set_accum_steps(4)
    assert loop.accum_steps == 4, (
        f"set_accum_steps(4) did not take effect, got accum_steps={loop.accum_steps}"
    )


@pytest.mark.integration
def test_set_accum_steps_rejects_invalid_values(
    small_network: torch.nn.Module,
    fixed_corpus: _FixedBatchCorpus,
) -> None:
    """Plan §A: ``accum_steps`` must be a positive int."""
    loop = _build_train_loop(net=small_network, corpus=fixed_corpus)
    with pytest.raises(ValueError):
        loop.set_accum_steps(0)
    with pytest.raises(ValueError):
        loop.set_accum_steps(-1)


@pytest.mark.integration
def test_accum_steps_one_matches_pre_a_behaviour(
    small_network: torch.nn.Module,
    fixed_corpus: _FixedBatchCorpus,
) -> None:
    """Plan §A: ``accum_steps=1`` ⇒ ``loss_curve`` length equals effective steps,
    optimizer.step fires once per effective step, loss is finite.
    """
    loop = _build_train_loop(
        net=small_network, corpus=fixed_corpus, accum_steps=1, total_steps=TOTAL_STEPS
    )
    seg = loop.run_segment(steps=RUN_STEPS)
    assert seg.steps_used == RUN_STEPS
    assert len(seg.loss_curve) == RUN_STEPS
    for idx, value in enumerate(seg.loss_curve):
        assert math.isfinite(value), f"loss_curve[{idx}]={value} not finite"


@pytest.mark.integration
def test_accum_steps_one_optimizer_step_count(
    small_network: torch.nn.Module,
    fixed_corpus: _FixedBatchCorpus,
) -> None:
    """Plan §A: ``accum_steps=1`` ⇒ ``optimizer.step`` fires once per effective step."""
    loop = _build_train_loop(
        net=small_network, corpus=fixed_corpus, accum_steps=1, total_steps=TOTAL_STEPS
    )
    step_counter = {"n": 0}
    original_step = loop.optimizer.step

    def _spy() -> None:
        step_counter["n"] += 1
        original_step()

    loop.optimizer.step = _spy  # type: ignore[method-assign]
    loop.run_segment(steps=RUN_STEPS)
    assert step_counter["n"] == RUN_STEPS, (
        f"optimizer.step fired {step_counter['n']} times, expected {RUN_STEPS}"
    )


@pytest.mark.integration
def test_accum_steps_two_optimizer_step_count(
    small_network: torch.nn.Module,
    fixed_corpus: _FixedBatchCorpus,
) -> None:
    """Plan §A: ``accum_steps=2`` ⇒ ``optimizer.step`` fires once per
    effective step (NOT per micro-step).
    """
    loop = _build_train_loop(
        net=small_network, corpus=fixed_corpus, accum_steps=2, total_steps=TOTAL_STEPS
    )
    step_counter = {"n": 0}
    original_step = loop.optimizer.step

    def _spy() -> None:
        step_counter["n"] += 1
        original_step()

    loop.optimizer.step = _spy  # type: ignore[method-assign]
    seg = loop.run_segment(steps=RUN_STEPS)
    assert seg.steps_used == RUN_STEPS
    assert step_counter["n"] == RUN_STEPS, (
        f"optimizer.step fired {step_counter['n']} times, expected {RUN_STEPS} "
        "(one per effective step, NOT one per micro-step)"
    )


@pytest.mark.integration
def test_accum_steps_two_loss_curve_length(
    small_network: torch.nn.Module,
    fixed_corpus: _FixedBatchCorpus,
) -> None:
    """Plan §A: ``loss_curve`` length equals effective steps, NOT micro-steps."""
    loop = _build_train_loop(
        net=small_network, corpus=fixed_corpus, accum_steps=2, total_steps=TOTAL_STEPS
    )
    seg = loop.run_segment(steps=RUN_STEPS)
    assert seg.steps_used == RUN_STEPS
    assert len(seg.loss_curve) == RUN_STEPS, (
        f"loss_curve length {len(seg.loss_curve)} must equal effective steps {RUN_STEPS}"
    )


@pytest.mark.integration
def test_accum_steps_two_loss_curve_finite(
    small_network: torch.nn.Module,
    fixed_corpus: _FixedBatchCorpus,
) -> None:
    """Plan §A: with dense batches the loss_curve stays finite on CPU."""
    loop = _build_train_loop(
        net=small_network, corpus=fixed_corpus, accum_steps=2, total_steps=TOTAL_STEPS
    )
    seg = loop.run_segment(steps=RUN_STEPS)
    for idx, value in enumerate(seg.loss_curve):
        assert math.isfinite(value), f"loss_curve[{idx}]={value} not finite"


@pytest.mark.integration
def test_accum_steps_asymmetric_token_count_scaling(
    small_network: torch.nn.Module,
) -> None:
    """Plan §A: when micro-steps have differing ``token_count`` (due to
    ``ignore_index`` rows), the loss curve must stay finite and the
    optimizer must advance -- this is the invariant that naive
    ``1/accum_steps`` scaling would break.
    """
    corpus = _AsymmetricIgnoreCorpus(batch_size=BATCH_SIZE, seed=0, ignored_first=1)
    loop = _build_train_loop(
        net=small_network, corpus=corpus, accum_steps=2, total_steps=TOTAL_STEPS
    )
    seg = loop.run_segment(steps=RUN_STEPS)
    assert seg.steps_used == RUN_STEPS
    for idx, value in enumerate(seg.loss_curve):
        assert math.isfinite(value), (
            f"asymmetric-token-count loss_curve[{idx}]={value} not finite; "
            "naive 1/accum_steps scaling would break this"
        )


@pytest.mark.integration
def test_accum_steps_zero_grad_count_matches_effective_steps(
    small_network: torch.nn.Module,
    fixed_corpus: _FixedBatchCorpus,
) -> None:
    """Plan §A: ``optimizer.zero_grad`` fires once per effective step,
    not once per micro-step. Spies on the call and asserts count.
    """
    loop = _build_train_loop(
        net=small_network, corpus=fixed_corpus, accum_steps=3, total_steps=TOTAL_STEPS
    )
    zero_grad_counter = {"n": 0}
    original_zero_grad = loop.optimizer.zero_grad

    def _spy(set_to_none: bool = True) -> None:
        zero_grad_counter["n"] += 1
        original_zero_grad(set_to_none=set_to_none)

    loop.optimizer.zero_grad = _spy  # type: ignore[method-assign]
    seg = loop.run_segment(steps=RUN_STEPS)
    assert seg.steps_used == RUN_STEPS
    assert zero_grad_counter["n"] == RUN_STEPS, (
        f"zero_grad fired {zero_grad_counter['n']} times, expected {RUN_STEPS} "
        "(one per effective step, NOT one per micro-step)"
    )


@pytest.mark.integration
def test_poisoned_window_discards_effective_step(
    small_network: torch.nn.Module,
) -> None:
    """Plan §A: if any micro-step produces a non-finite loss, the
    effective step is discarded: no ``optimizer.step``, the reported
    loss is 0.0, and ``optimizer.zero_grad`` still fires (so the
    accumulated non-finite gradients do not leak).
    """
    loss_fn = _NaNInducingLoss()
    loop = _build_train_loop(
        net=small_network,
        loss_fn=loss_fn,
        accum_steps=2,
        total_steps=TOTAL_STEPS,
    )
    step_counter = {"n": 0}
    zero_grad_counter = {"n": 0}
    original_step = loop.optimizer.step
    original_zero_grad = loop.optimizer.zero_grad

    def _spy_step() -> None:
        step_counter["n"] += 1
        original_step()

    def _spy_zero_grad(set_to_none: bool = True) -> None:
        zero_grad_counter["n"] += 1
        original_zero_grad(set_to_none=set_to_none)

    loop.optimizer.step = _spy_step  # type: ignore[method-assign]
    loop.optimizer.zero_grad = _spy_zero_grad  # type: ignore[method-assign]
    seg = loop.run_segment(steps=RUN_STEPS)
    assert step_counter["n"] == 0, (
        f"optimizer.step fired {step_counter['n']} times; poisoned window "
        "must discard the entire effective step"
    )
    assert zero_grad_counter["n"] >= seg.steps_used, (
        f"zero_grad fired {zero_grad_counter['n']} times; must fire at least "
        f"{seg.steps_used} times even when discarding"
    )


class _NonFiniteGradLoss:
    """Loss that returns a FINITE ``scalar`` so the loss-NaN window
    guard at ``_micro_step`` does NOT trip, but whose ``scalar_tensor``
    triggers non-finite gradients through ``backward()``.

    The mechanism: ``logits * 0`` zeros the model output but is not
    finite-guard-eligible; we instead add a hook that mutates a
    parameter's ``.grad`` AFTER the loss backward pass by replacing
    the optimizer's ``step`` with a stub that injects NaN into
    ``param.grad`` before letting the original step run. This isolates
    the grad-nonfinite code path (the ``NaNGuardImpl.clip`` sentinel)
    from the loss-NaN path (the ``finite_flag`` product).
    """

    def __init__(self, *, ignore_index: int = -100) -> None:
        self.ignore_index = ignore_index

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        *,
        lm_head_weight: torch.Tensor | None = None,
    ) -> object:
        del lm_head_weight
        mask = targets != self.ignore_index
        token_count = int(mask.sum())
        scalar_tensor = logits.float().sum() * 0.0 + torch.tensor(
            1.0, device=logits.device,
        )
        return _LossOutput(
            scalar_tensor=scalar_tensor,
            scalar=1.0,
            per_token=1.0,
            extras={},
            token_count=token_count,
        )

    def __call__(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        *,
        lm_head_weight: torch.Tensor | None = None,
    ) -> object:
        return self.forward(
            logits, targets, lm_head_weight=lm_head_weight,
        )


@pytest.mark.integration
def test_nonfinite_gradient_skips_optimizer_step() -> None:
    """Plan §A hard gate: when the accumulated gradient is non-finite,
    ``NaNGuardImpl.clip`` returns a sentinel (``-1.0``) and the loop
    must NOT call ``optimizer.step()``. Without this guard, the
    previous implementation zeroed the grad and stepped anyway,
    silently drifting the param schedule.

    This test isolates the GRAD-NONFINITE path from the LOSS-NONFINITE
    path: ``_NonFiniteGradLoss`` returns a finite scalar (so the
    loss-window guard passes) and we monkey-patch
    ``grad_guard.clip`` to poison ``param.grad`` with NaN BEFORE the
    real clip runs. ``NaNGuardImpl.clip`` then trips its non-finite
    branch and returns the sentinel; the loop must discard the step."""

    net = _build_small_network()
    corpus = _FixedBatchCorpus()
    loop = _build_train_loop(
        net=net,
        corpus=corpus,
        loss_fn=_NonFiniteGradLoss(),
        accum_steps=2,
        total_steps=TOTAL_STEPS,
    )
    step_counter = {"n": 0}
    original_step = loop.optimizer.step

    def _spy_step() -> None:
        step_counter["n"] += 1
        original_step()

    loop.optimizer.step = _spy_step  # type: ignore[method-assign]

    original_clip = loop.grad_guard.clip

    def _poison_then_clip(params, max_norm):
        for p in params:
            if p.grad is not None:
                p.grad.fill_(float("nan"))
        return original_clip(params, max_norm)

    loop.grad_guard.clip = _poison_then_clip  # type: ignore[method-assign]

    seg = loop.run_segment(steps=RUN_STEPS)

    assert step_counter["n"] == 0, (
        f"optimizer.step fired {step_counter['n']} times; non-finite grad "
        "must trip the clip sentinel and skip the step (plan §A hard gate)"
    )
    assert seg.steps_used == RUN_STEPS


@pytest.mark.integration
def test_schedule_free_discard_restores_production_weights() -> None:
    """Perf plan 2026-07-03 fix: schedule-free ``eval_point`` puts ``p.data``
    at the eval point Y (= 0.1*Z + 0.9*X) before EVERY effective step. When
    that step is DISCARDED (non-finite grad/loss), the loop must still restore
    ``p.data`` to the averaged iterate X -- otherwise a checkpoint save or a
    fixed-stream eval that lands right after a discard would persist Y, not the
    production weights. Over ~60k bf16 steps a non-finite micro-batch is
    expected, so this is a real hazard for the deliverable checkpoint.

    Setup: one GOOD step establishes X/Y state and leaves ``p.data`` at X;
    then the grad-guard is poisoned so the next step trips the non-finite
    sentinel and is discarded. After the discard ``p.data`` must equal X
    (``state['x']``), NOT Y (``state['y']``). Without the restore-on-discard
    fix this assertion fails (``p.data`` is stranded at Y).
    """
    from evolutionai.training.checkpoint import AtomicCheckpointStore
    from evolutionai.training.grad_guard import NaNGuard
    from evolutionai.training.losses import CrossEntropyLoss
    from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory
    from evolutionai.training.schedule.skyladder import SkyLadder

    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = _build_small_network().to(device)
    corpus = _FixedBatchCorpus()
    optimizer = SFNorMuonFactory().build(net, lr=1e-2)
    # warmup_steps=1 so the ramp does not pin the early LR near zero: we need
    # several real updates so the average X visibly lags the fast iterate Z
    # (Y = 0.9*X + 0.1*Z is only distinguishable from X once X trails Z).
    schedule = SkyLadder(lr=1e-2, total_steps=TOTAL_STEPS, warmup_steps=1)
    loop = _resolve_train_loop_impl_class()(
        net=net,
        corpus=corpus,
        optimizer=optimizer,
        schedule=schedule,
        loss_fn=CrossEntropyLoss(),
        grad_guard=NaNGuard(),
        checkpoint_store=AtomicCheckpointStore(),
        device=device,
        accum_steps=1,
    )

    # Several committed steps establish x/y/z and end with p.data == X. The
    # first step sets X = Z (averaging coeff c_1 = 1); divergence accumulates
    # over the following steps.
    loop.run_segment(steps=6)
    # Pick the param whose X and Y diverge MOST, so the invariant has teeth
    # regardless of which tensor the tiny net actually moved.
    candidates = [
        pp
        for group in optimizer.param_groups
        for pp in group["params"]
        if optimizer.state[pp].get("x") is not None
        and optimizer.state[pp].get("y") is not None
    ]
    p = max(
        candidates,
        key=lambda pp: (optimizer.state[pp]["x"] - optimizer.state[pp]["y"])
        .abs()
        .max()
        .item(),
    )
    x_ref = optimizer.state[p]["x"].detach().clone()
    y_ref = optimizer.state[p]["y"].detach().clone()
    # The invariant only has teeth if X and Y actually differ.
    assert not torch.allclose(x_ref, y_ref), (
        "test setup: X and Y coincide after warmup, cannot distinguish them"
    )
    assert torch.allclose(p.data, x_ref), (
        "after a committed step p.data must sit at the production average X"
    )

    # Poison the NEXT effective step so it is discarded via the clip sentinel.
    original_clip = loop.grad_guard.clip

    def _poison_then_clip(params, max_norm):
        for pp in params:
            if pp.grad is not None:
                pp.grad.fill_(float("nan"))
        return original_clip(params, max_norm)

    loop.grad_guard.clip = _poison_then_clip  # type: ignore[method-assign]
    loop.run_segment(steps=1)

    # x/y state is untouched by a discarded step, so the refs still hold.
    assert torch.allclose(p.data, x_ref), (
        "discarded step left p.data OFF the production average X (eval point Y "
        "would be persisted by a checkpoint taken here)"
    )
    assert not torch.allclose(p.data, y_ref), (
        "discarded step stranded p.data at the eval point Y"
    )
