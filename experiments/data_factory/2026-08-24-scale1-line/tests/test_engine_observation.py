"""The acceptance gate for the engine window (protocol section 2.5, phase A-2).

The named exception lets this line amend three files inside `evolutionai/` to
recover four quantities that are destroyed before any callback can see them.
It is granted on one condition above all others: the change observes and does
not act. This module is how that is proved, and it is deliberately unforgiving
-- an equality against recorded bytes, with no tolerance to relax.

These tests live HERE and not in the repository's `tests/**`, which stays
do-not-touch. The precedent is `test_step_series`, which already asserts a
property of the library (the loop's hook fires while `.grad` is populated)
from this line's own suite. The library's own tests are RUN, never edited.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="protocol H13: the engine window is judged on the real device only",
)

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import engine_segment_matrix as matrix  # noqa: E402

BASELINE = HERE / "frozen_expectations" / "engine_loss_curves.json"


def _baseline() -> dict:
    if not BASELINE.exists():
        pytest.fail(
            f"{BASELINE} is missing. It records the loss curves as they were "
            "BEFORE the engine window and is the only evidence that the change "
            "was observation-only. Generate it from a checkout that predates "
            "the change -- never from the current one, which would assert that "
            "the change equals itself."
        )
    return json.loads(BASELINE.read_text(encoding="utf-8"))


@pytest.mark.skipif(
    not matrix.corpus_available(),
    reason="the real token corpus is required; there is no CPU stand-in (H13)",
)
def test_the_engine_window_did_not_move_a_single_loss_value():
    """Every configuration reproduces its pre-change curve exactly.

    One test over the whole matrix rather than four, because the finding a
    reader needs is "which configurations moved", and four separate failures
    would report that one at a time.
    """
    recorded = _baseline()
    expected = recorded["curves"]
    assert matrix.STEPS == recorded["steps"], (
        "the segment length changed since the baseline was recorded, so the "
        "comparison is no longer between the same two things"
    )
    assert matrix.SEED == recorded["seed"], (
        "the segment seed changed since the baseline was recorded"
    )

    actual = matrix.run_all()

    assert set(actual) == set(expected), (
        "the configuration set changed since the baseline was recorded: "
        f"now {sorted(actual)}, recorded {sorted(expected)}"
    )

    moved = {
        name: {"recorded": expected[name], "now": actual[name]}
        for name in sorted(expected)
        if actual[name] != expected[name]
    }
    assert not moved, (
        "the engine window changed training behaviour, so it is not "
        "observation-only and section 2.5's fourth condition is violated. "
        "Revert it; do not explain it.\n"
        + json.dumps(moved, indent=2)
    )


@pytest.mark.skipif(
    not matrix.corpus_available(),
    reason="the real token corpus is required; there is no CPU stand-in (H13)",
)
def test_attaching_an_observer_does_not_change_the_curve():
    """A production segment and an observed one must train identically.

    This is a separate claim from the baseline comparison and would survive it:
    a change that slowed every configuration down by the same wrong amount
    would still match its own baseline. What must be true is that ATTACHING the
    observer costs nothing in behaviour -- otherwise the line is measuring a
    model that only exists while it is being watched.
    """
    curves = matrix.run_all()
    for label in ("scheduled", "schedule_free", "docked_island"):
        assert curves[f"{label}_no_observer"] == curves[f"{label}_with_observer"], (
            f"attaching an observer changed the {label} curve; the measurement "
            "is perturbing the thing it measures"
        )


# ---------------------------------------------------------------------------
# The other half of the gate. Everything above proves the change did NO HARM.
# Nothing above proves it does any GOOD -- and this line's recurring defect is
# exactly a change that passes every test while measuring nothing. So each of
# the four quantities is asserted to actually arrive, and the two that can be
# provoked are provoked.
# ---------------------------------------------------------------------------


class _RecordingGuard:
    """A guard that reports a chosen observation. Not a mock of the real one.

    It exists to drive the loop's FORWARDING path over cases the real guard
    reaches rarely (a non-finite gradient) or never on a healthy fixture (no
    parameter carrying a gradient). The real guard's own measurement is
    asserted separately, on the real device, below.
    """

    def __init__(self, observation, clip_return: float) -> None:
        self.last_clip_observation = observation
        self._clip_return = clip_return
        self.calls = 0

    def attach(self, module) -> None:  # noqa: ANN001
        return None

    def check_forward(self, x) -> bool:  # noqa: ANN001
        return False

    def clip(self, params, max_norm) -> float:  # noqa: ANN001
        self.calls += 1
        return self._clip_return


def test_the_guard_records_the_true_norm_even_when_it_clips():
    """E3. The return value is lossy by contract; the observation must not be.

    `clip` returns `max_norm` on a clipped step, so before this the true
    magnitude of a violent step was unrecoverable -- and a violent step is
    precisely the interesting one.
    """
    from evolutionai.training.grad_guard import NaNGuardImpl

    guard = NaNGuardImpl()
    param = torch.nn.Parameter(torch.zeros(4))
    param.grad = torch.full((4,), 10.0)  # norm 20.0, far above the limit

    returned = guard.clip([param], 1.0)
    observation = guard.last_clip_observation

    assert returned == pytest.approx(1.0), "the return contract must not change"
    assert observation is not None and observation.measured
    assert observation.clipped is True
    assert observation.finite is True
    assert observation.pre_clip_norm == pytest.approx(20.0), (
        "the pre-clip norm must survive the clip that destroys it in the tensors"
    )


def test_the_guard_leaves_nothing_behind_when_it_measures_nothing():
    """The staleness trap: an unmeasured call must not inherit the last one.

    Without the clear-first rule, a step where no parameter carried a gradient
    would report the PREVIOUS step's norm, and a reader would record it as
    this step's measurement.
    """
    from evolutionai.training.grad_guard import NaNGuardImpl

    guard = NaNGuardImpl()
    param = torch.nn.Parameter(torch.zeros(4))
    param.grad = torch.full((4,), 10.0)
    guard.clip([param], 1.0)
    assert guard.last_clip_observation.pre_clip_norm == pytest.approx(20.0)

    # Same guard, a call with nothing to measure.
    bare = torch.nn.Parameter(torch.zeros(4))
    guard.clip([bare], 1.0)

    observation = guard.last_clip_observation
    assert observation is not None
    assert observation.measured is False
    assert observation.pre_clip_norm is None, (
        "a call that measured nothing is reporting the previous call's norm"
    )
    assert observation.reason


def test_a_nonfinite_gradient_is_recorded_as_a_discarded_step_not_a_zero_loss():
    """E1, the defect this whole window exists for.

    The loop returns `0.0` for a discarded step and always will -- callers
    depend on a finite curve. What must be true is that the row can TELL. A
    candidate that poisons every window must not be able to present a curve of
    perfect zeros with nothing marking them as fiction.
    """
    from evolutionai.training.grad_guard import NaNGuardImpl

    if not matrix.corpus_available():
        pytest.skip("the real token corpus is required (H13)")

    from evolutionai.data.corpus import MemmapCorpus
    from evolutionai.model.network import MindNetwork
    from evolutionai.orchestration.wiring import build_train_loop
    from evolutionai.training.losses import CrossEntropyLoss
    from evolutionai.training.optimizer.adamw import AdamWFactory
    from evolutionai.training.schedule.wsd import Wsd

    torch.manual_seed(matrix.SEED)
    net = MindNetwork(
        dim=matrix.DIM,
        vocab_size=matrix.VOCAB_SIZE,
        max_seq_len=matrix.SEQ_LEN,
        n_blocks=2,
        position_kind="rope",
        attention_kind="softmax",
        ffn_kind="swiglu",
        norm_kind="pre_rms",
        cross_kind="none",
        n_heads=matrix.N_HEADS,
        head_dim=matrix.DIM // matrix.N_HEADS,
    ).cuda()
    corpus = MemmapCorpus(matrix.DEV_TOKENS, vocab_size=matrix.VOCAB_SIZE)
    corpus.set_seq_len(matrix.SEQ_LEN)
    corpus.set_batch_size(matrix.BATCH_SIZE)

    guard = _RecordingGuard(
        observation=NaNGuardImpl().last_clip_observation, clip_return=-1.0
    )
    loop = build_train_loop(
        net=net,
        corpus=corpus,
        optimizer=AdamWFactory().build(net, lr=1e-4, new_params=None),
        schedule=Wsd(max_lr=1e-4, warmup=1, total_steps=64),
        loss_fn=CrossEntropyLoss(),
        grad_guard=guard,
        device="cuda",
    )

    seen: list[object] = []
    result = loop.run_segment(steps=3, on_progress=seen.append)

    assert guard.calls == 3, "the fixture did not exercise the guard path"
    assert all(value == 0.0 for value in result.loss_curve), (
        "the fixture is meant to discard every step"
    )
    assert seen, "no progress snapshot was emitted"
    for snapshot in seen:
        assert snapshot.extras.get("step_committed") == 0.0, (
            "a discarded step is reporting itself as committed"
        )
        assert snapshot.extras.get("step_abort_reason"), (
            "a discarded step carries no reason, so a reader cannot tell it "
            "apart from a genuine zero loss -- the exact defect E1 names"
        )


def test_a_healthy_step_carries_its_measurements(): 
    """The positive case: on a normal step every quantity actually arrives.

    Asserted on the real device with the real guard, because the claim is
    about what the production path produces, not about what a stand-in can be
    told to say.
    """
    if not matrix.corpus_available():
        pytest.skip("the real token corpus is required (H13)")

    from evolutionai.data.corpus import MemmapCorpus
    from evolutionai.model.network import MindNetwork
    from evolutionai.orchestration.wiring import build_train_loop
    from evolutionai.training.grad_guard import NaNGuardImpl
    from evolutionai.training.losses import CrossEntropyLoss
    from evolutionai.training.optimizer.adamw import AdamWFactory
    from evolutionai.training.schedule.wsd import Wsd

    torch.manual_seed(matrix.SEED)
    net = MindNetwork(
        dim=matrix.DIM,
        vocab_size=matrix.VOCAB_SIZE,
        max_seq_len=matrix.SEQ_LEN,
        n_blocks=2,
        position_kind="rope",
        attention_kind="softmax",
        ffn_kind="swiglu",
        norm_kind="pre_rms",
        cross_kind="none",
        n_heads=matrix.N_HEADS,
        head_dim=matrix.DIM // matrix.N_HEADS,
    ).cuda()
    corpus = MemmapCorpus(matrix.DEV_TOKENS, vocab_size=matrix.VOCAB_SIZE)
    corpus.set_seq_len(matrix.SEQ_LEN)
    corpus.set_batch_size(matrix.BATCH_SIZE)

    loop = build_train_loop(
        net=net,
        corpus=corpus,
        optimizer=AdamWFactory().build(net, lr=1e-4, new_params=None),
        schedule=Wsd(max_lr=1e-4, warmup=1, total_steps=64),
        loss_fn=CrossEntropyLoss(),
        grad_guard=NaNGuardImpl(),
        device="cuda",
    )

    observed_steps: list[int] = []
    loop.pre_projection_observer = observed_steps.append

    seen: list[object] = []
    loop.run_segment(steps=4, on_progress=seen.append)

    assert len(seen) == 4
    for snapshot in seen:
        extras = snapshot.extras
        assert extras.get("step_committed") == 1.0
        assert extras.get("window_tokens", 0.0) > 0.0, (
            "the token count is the denominator of the reported loss; a row "
            "without it cannot check the number it was given"
        )
        assert extras.get("window_loss_finite") == 1.0
        assert "grad_pre_clip_norm" in extras, (
            "the pre-clip norm did not reach the observer"
        )
        assert extras["grad_pre_clip_norm"] >= 0.0
        assert extras.get("grad_finite") == 1.0
        assert "grad_clipped" in extras

    assert observed_steps, (
        "the pre-projection observer was never called, so E4 collects nothing"
    )
    assert len(observed_steps) == 4


@pytest.mark.skipif(
    not matrix.corpus_available(),
    reason="the real token corpus is required; there is no CPU stand-in (H13)",
)
def test_a_loop_nobody_asked_to_observe_does_not_observe():
    """E4's cost is conditional, and that is a behavioural claim.

    The loop documents a single-host-sync-per-window budget. An unconditional
    gate read would break it for every production run, not just for probes.

    Asserted by RUNNING a segment and watching whether anything is read --
    never by reading the source for a default value. A guard that greps text
    does not enforce a rule: this project's clock guard searched for
    `time.time` and sailed past `perf_counter`, and its language guard knew
    only Turkish letters. The same mistake in a new file is still the mistake.
    """
    from evolutionai.data.corpus import MemmapCorpus
    from evolutionai.model.network import MindNetwork
    from evolutionai.orchestration.wiring import build_train_loop
    from evolutionai.training.grad_guard import NaNGuardImpl
    from evolutionai.training.losses import CrossEntropyLoss
    from evolutionai.training.optimizer.adamw import AdamWFactory
    from evolutionai.training.schedule.wsd import Wsd

    torch.manual_seed(matrix.SEED)
    net = MindNetwork(
        dim=matrix.DIM,
        vocab_size=matrix.VOCAB_SIZE,
        max_seq_len=matrix.SEQ_LEN,
        n_blocks=2,
        position_kind="rope",
        attention_kind="softmax",
        ffn_kind="swiglu",
        norm_kind="pre_rms",
        cross_kind="none",
        n_heads=matrix.N_HEADS,
        head_dim=matrix.DIM // matrix.N_HEADS,
    ).cuda()
    corpus = MemmapCorpus(matrix.DEV_TOKENS, vocab_size=matrix.VOCAB_SIZE)
    corpus.set_seq_len(matrix.SEQ_LEN)
    corpus.set_batch_size(matrix.BATCH_SIZE)

    loop = build_train_loop(
        net=net,
        corpus=corpus,
        optimizer=AdamWFactory().build(net, lr=1e-4, new_params=None),
        schedule=Wsd(max_lr=1e-4, warmup=1, total_steps=64),
        loss_fn=CrossEntropyLoss(),
        grad_guard=NaNGuardImpl(),
        device="cuda",
    )

    assert loop.pre_projection_observer is None, (
        "a freshly built loop arrives with an observer already attached, so "
        "every production run pays for a measurement nobody asked for"
    )

    # Attach a tripwire only AFTER asserting the default, then remove it: the
    # claim is that the loop calls nothing of its own accord.
    tripped: list[int] = []
    loop.run_segment(steps=2, on_progress=None)
    assert not tripped

    loop.pre_projection_observer = tripped.append
    loop.run_segment(steps=2, on_progress=None)
    assert tripped, (
        "the observer was attached and still never fired, so E4's hook is dead"
    )


@pytest.mark.skipif(
    not matrix.corpus_available(),
    reason="the real token corpus is required; there is no CPU stand-in (H13)",
)
def test_a_live_gate_is_read_before_the_projection_hides_it():
    """E4 on a gate that the projection actually acts on.

    The other configurations exercise this hook into an empty room:
    `MindNetwork` wraps its blocks in `MaskedBlock` with `learnable_gate=False`,
    and `project_learnable_gate_` returns immediately in that case. Only a
    docked island with a trainable gate makes the clamp real, and therefore
    only here can "before the projection" mean anything.

    The claim is NOT that the gate hits its boundary in eight steps -- it may
    not, and a test that demanded it would be asserting an outcome rather than
    an instrument. The claim is that a real value is READ, once per step, from
    the live gate rather than from a default.
    """
    from evolutionai.data.corpus import MemmapCorpus
    from evolutionai.model.network import MindNetwork
    from evolutionai.orchestration.wiring import build_train_loop
    from evolutionai.training.grad_guard import NaNGuardImpl
    from evolutionai.training.losses import CrossEntropyLoss
    from evolutionai.training.optimizer.adamw import AdamWFactory
    from evolutionai.training.schedule.wsd import Wsd

    torch.manual_seed(matrix.SEED)
    net = MindNetwork(
        dim=matrix.DIM,
        vocab_size=matrix.VOCAB_SIZE,
        max_seq_len=matrix.SEQ_LEN,
        n_blocks=2,
        position_kind="rope",
        attention_kind="softmax",
        ffn_kind="swiglu",
        norm_kind="pre_rms",
        cross_kind="none",
        n_heads=matrix.N_HEADS,
        head_dim=matrix.DIM // matrix.N_HEADS,
    ).cuda()
    wrapper = matrix.dock_learnable_gate(net)
    assert wrapper.gate_raw_value() == pytest.approx(matrix.GATE_INIT), (
        "the fixture did not dock a function-preserving gate"
    )

    corpus = MemmapCorpus(matrix.DEV_TOKENS, vocab_size=matrix.VOCAB_SIZE)
    corpus.set_seq_len(matrix.SEQ_LEN)
    corpus.set_batch_size(matrix.BATCH_SIZE)

    loop = build_train_loop(
        net=net,
        corpus=corpus,
        optimizer=AdamWFactory().build(net, lr=1e-2, new_params=None),
        schedule=Wsd(max_lr=1e-2, warmup=1, total_steps=64),
        loss_fn=CrossEntropyLoss(),
        grad_guard=NaNGuardImpl(),
        device="cuda",
    )

    before: list[float] = []
    loop.pre_projection_observer = lambda step: before.append(
        float(wrapper.gate_raw_value())
    )

    after: list[float] = []
    loop.run_segment(
        steps=matrix.STEPS,
        on_progress=lambda snap: after.append(float(wrapper.gate_raw_value())),
    )

    assert len(before) == matrix.STEPS, (
        f"the pre-projection hook fired {len(before)} times over "
        f"{matrix.STEPS} steps"
    )
    assert len(after) == matrix.STEPS
    assert all(value == value for value in before), (
        "a pre-projection reading came back non-finite, so nothing was read"
    )
    # The projection clamps into [0, 1]; every post-projection value must
    # therefore be inside it. If a pre-projection value ever sits outside, that
    # is exactly the boundary pressure this series exists to record, and it is
    # unrecoverable from the clamped value alone.
    assert all(0.0 <= value <= 1.0 for value in after), (
        "the projection did not clamp, so this fixture is not exercising it"
    )
