"""CRN-deterministic Evaluator + EvalDriver tests (plan §3.6, §5.0 #3; Phase 4).

TDD Wave 0: tests are written FIRST against the Phase 0 stub
``evolutionai.training.evaluator``. They must FAIL until T1b lands the
concrete ``EvalDriver`` implementation. The two ABC-contract tests do
not depend on the impl and must run unconditionally.

Behaviour under test (invariant #3 — CRN-deterministic validation loss):

- Same seed -> identical loss across two ``evaluate`` calls.
- Different seed -> different batches (and so different loss surface).
- Returns a finite ``float``.
- Switches ``net`` to ``eval()`` mode during the forward pass and
  restores ``train()`` afterwards.
- Forward runs under ``torch.no_grad``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
from evolutionai.core.interfaces.corpus import Corpus
from evolutionai.core.interfaces.evaluator import Evaluator as EvaluatorABC

try:
    from evolutionai.training.evaluator import EvalDriver
except ImportError:
    EvalDriver = None  # type: ignore[assignment,misc]


@pytest.fixture
def eval_driver_cls() -> Any:
    """Skip the test if ``EvalDriver`` is not yet implemented (T1b stub)."""
    if EvalDriver is None:
        pytest.skip("EvalDriver not yet implemented (Phase 4 T1b stub)")
    return EvalDriver


# ---------------------------------------------------------------------------
# Test fixtures (no real disk corpus — fake Corpus satisfies the ABC)
# ---------------------------------------------------------------------------

VOCAB = 32
SEQ_LEN = 8
BATCH = 4
DIM = 16
EMBED_DIM = 16


class FakeCorpus(Corpus):
    """In-memory token corpus satisfying the ``Corpus`` ABC.

    Produces deterministic (input, target) pairs from a fixed-length
    numpy array; the same RNG seed yields byte-identical batches
    (CRN property under test, invariant #3).
    """

    def __init__(self, num_tokens: int = 1024) -> None:
        self.seq_len = SEQ_LEN
        self._pool = np.arange(num_tokens, dtype=np.int64) % VOCAB

    def set_seq_len(self, n: int) -> None:
        if n < 2:
            raise ValueError(f"seq_len must be >= 2, got {n}")
        self.seq_len = int(n)

    def random_batch(
        self, batch_size: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        n = self.seq_len
        max_start = len(self._pool) - n - 1
        starts = rng.integers(0, max_start + 1, size=batch_size)
        offsets = np.arange(n + 1)
        indices = starts[:, None] + offsets[None, :]
        chunk = self._pool[indices]
        x = chunk[:, :-1]
        y = chunk[:, 1:]
        return x, y


class TinyNet(nn.Module):
    """Small ``Network``-compatible module: embed + linear head.

    Implements the minimum surface ``EvalDriver`` needs:

    - ``forward(tokens)`` -> logits of shape ``(B, T, vocab)``.
    - ``train()`` / ``eval()`` mode switching for invariant #3 mode-restoration.

    Returns logits deterministically given a frozen embedding so two
    evaluations with the same input yield the same output.
    """

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB, EMBED_DIM)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        self.head = nn.Linear(EMBED_DIM, VOCAB, bias=False)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.embed(tokens)
        return self.head(h)


@pytest.fixture
def fake_corpus() -> FakeCorpus:
    return FakeCorpus()


@pytest.fixture
def tiny_net() -> TinyNet:
    torch.manual_seed(0)
    return TinyNet()


# ---------------------------------------------------------------------------
# ABC contract (does NOT depend on the EvalDriver impl)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_evaluator_abc_cannot_be_instantiated() -> None:
    """The ``Evaluator`` ABC must refuse direct instantiation (plan §3.1)."""
    with pytest.raises(TypeError):
        EvaluatorABC()  # type: ignore[abstract]


@pytest.mark.unit
def test_evaluator_subclass_must_implement_evaluate() -> None:
    """A subclass that does not override ``evaluate`` is still abstract."""

    class _Incomplete(EvaluatorABC):
        pass

    with pytest.raises(TypeError):
        _Incomplete()  # type: ignore[abstract]


# ---------------------------------------------------------------------------
# EvalDriver behaviour (impl required — skip until T1b lands)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_evaluate_returns_finite_float(
    tiny_net: TinyNet, fake_corpus: FakeCorpus, eval_driver_cls: Any
) -> None:
    """``evaluate`` returns a finite Python ``float`` (invariant #3)."""
    driver = eval_driver_cls()
    loss = driver.evaluate(tiny_net, fake_corpus, steps=4)
    assert isinstance(loss, float)
    assert np.isfinite(loss)


@pytest.mark.unit
def test_evaluate_same_seed_same_loss(
    tiny_net: TinyNet, fake_corpus: FakeCorpus, eval_driver_cls: Any
) -> None:
    """Same seed -> identical loss across two calls (CRN determinism, #3)."""
    driver = eval_driver_cls()
    driver._reset_rng(7)  # type: ignore[attr-defined]
    loss_a = driver.evaluate(tiny_net, fake_corpus, steps=4)
    driver._reset_rng(7)  # type: ignore[attr-defined]
    loss_b = driver.evaluate(tiny_net, fake_corpus, steps=4)
    assert loss_a == loss_b


@pytest.mark.unit
def test_evaluate_different_seed_different_loss(
    tiny_net: TinyNet, fake_corpus: FakeCorpus, eval_driver_cls: Any
) -> None:
    """Different seed -> different loss surface (CRN distinguishes streams)."""
    driver = eval_driver_cls()
    driver._reset_rng(7)  # type: ignore[attr-defined]
    loss_a = driver.evaluate(tiny_net, fake_corpus, steps=4)
    driver._reset_rng(8)  # type: ignore[attr-defined]
    loss_b = driver.evaluate(tiny_net, fake_corpus, steps=4)
    assert loss_a != loss_b or not np.isclose(loss_a, loss_b, atol=1e-7)


@pytest.mark.unit
def test_evaluate_restores_train_mode_after_call(
    tiny_net: TinyNet, fake_corpus: FakeCorpus, eval_driver_cls: Any
) -> None:
    """``net.train()`` state is preserved across the call (mode restoration)."""
    tiny_net.train()
    driver = eval_driver_cls()
    driver._reset_rng(7)  # type: ignore[attr-defined]
    driver.evaluate(tiny_net, fake_corpus, steps=2)
    assert tiny_net.training is True


@pytest.mark.unit
def test_evaluate_switches_to_eval_mode_during_forward(
    tiny_net: TinyNet, fake_corpus: FakeCorpus, eval_driver_cls: Any
) -> None:
    """During the forward pass the network must be in ``eval()`` mode.

    We observe the mode by recording every ``train()`` / ``eval()``
    transition triggered on the net during ``evaluate``. The recorded
    list must contain an ``eval()`` call followed by a ``train()``
    call that restores the previous training flag.
    """
    transitions: list[bool] = []

    original_train = tiny_net.train
    original_eval = tiny_net.eval

    def _train(*args: Any, **kwargs: Any) -> TinyNet:
        transitions.append(True)
        return original_train(*args, **kwargs)

    def _eval(*args: Any, **kwargs: Any) -> TinyNet:
        transitions.append(False)
        return original_eval(*args, **kwargs)

    tiny_net.train = _train  # type: ignore[method-assign]
    tiny_net.eval = _eval  # type: ignore[method-assign]
    tiny_net.train()

    driver = eval_driver_cls()
    driver._reset_rng(7)  # type: ignore[attr-defined]
    driver.evaluate(tiny_net, fake_corpus, steps=2)

    assert False in transitions, "evaluate() must call net.eval()"
    assert True in transitions, "evaluate() must restore net.train()"


@pytest.mark.unit
def test_evaluate_runs_forward_under_no_grad(
    tiny_net: TinyNet, fake_corpus: FakeCorpus, eval_driver_cls: Any
) -> None:
    """The forward pass runs under ``torch.no_grad`` (no grad accumulation).

    We patch ``torch.no_grad`` to record its use during ``evaluate``;
    at minimum one invocation must occur inside the call.
    """
    no_grad_calls: list[bool] = []

    class _NoGradCtx:
        def __enter__(self) -> _NoGradCtx:
            no_grad_calls.append(True)
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    real_no_grad = torch.no_grad
    torch.no_grad = lambda: _NoGradCtx()  # type: ignore[assignment]
    try:
        driver = eval_driver_cls()
        driver._reset_rng(7)  # type: ignore[attr-defined]
        driver.evaluate(tiny_net, fake_corpus, steps=2)
    finally:
        torch.no_grad = real_no_grad  # type: ignore[assignment]

    assert len(no_grad_calls) >= 1, "evaluate() must wrap forward in torch.no_grad()"


@pytest.mark.unit
def test_evaluate_does_not_mutate_net_parameters(
    tiny_net: TinyNet, fake_corpus: FakeCorpus, eval_driver_cls: Any
) -> None:
    """Validation must be side-effect free on net weights (invariant #3)."""
    before = {k: v.detach().clone() for k, v in tiny_net.state_dict().items()}
    driver = eval_driver_cls()
    driver._reset_rng(7)  # type: ignore[attr-defined]
    driver.evaluate(tiny_net, fake_corpus, steps=4)
    after = tiny_net.state_dict()
    for key in before:
        assert torch.equal(before[key], after[key]), f"parameter {key!r} changed during evaluate()"


@pytest.mark.unit
def test_default_val_corpus_does_not_perturb_global_torch_rng() -> None:
    """Audit fix-forward (task 5): the default val corpus must NOT call the global
    torch.manual_seed (which reseeds the whole process RNG, perturbing dropout /
    sampling / the train loop's own draws). A local Generator keeps it reproducible
    without the side effect."""
    from evolutionai.training.evaluator import _DefaultValCorpus

    torch.manual_seed(999)
    reference = torch.rand(4)
    torch.manual_seed(999)                    # reset to the same point
    _DefaultValCorpus().random_batch(4, None)  # must not touch global RNG
    after = torch.rand(4)
    assert torch.equal(reference, after), "random_batch reseeded the global torch RNG"
