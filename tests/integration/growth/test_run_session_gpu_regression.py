"""GPU regression test for the RunSession.corpora + _identity_check fix surface.

Two latent bugs that this test exists to keep from regressing:

  1. ``RunSession`` did not declare ``train_corpus`` / ``val_corpus``;
     ``scripts/grow.py`` read both on the post-commit path and the
     session-side resume path, and the test surface (which builds a
     RunSession directly with a synthetic corpus) never tripped the
     ``AttributeError``. Commit ``26b95d3`` wired the fields.

  2. ``GrowthControllerImpl._identity_check`` called
     ``self._net.embed(self._token_batch_fn(seed))`` with a CPU token
     batch against a GPU-resident net; the bare
     ``except Exception`` swallowed the device-mismatch, the check
     returned ``False`` on every commit, and the freshly-docked
     Lego rolled back. The ``tests/integration/growth/`` suite
     exercises a CPU stub net + CPU token batch, so it never tripped
     the bug either. Commit ``4545696`` moved the batch onto the
     embed weight's device.

Both bugs are GPU-side and exist in the SCRIPT path, not the unit
path. This test exercises the real ``_identity_check`` on a real
GPU net with a real CPU token batch (the production shape).
"""

from __future__ import annotations

import torch
import torch.nn as nn

import pytest

from evolutionai.growth.growth_controller import GrowthRunConfig
from evolutionai.growth.lego_recipe import AlternatingLegoRecipe
from evolutionai.mutation.integration.mask_ramp import MaskRampIntegration
from evolutionai.orchestration import wiring
from evolutionai.model.network import MindNetwork
from evolutionai.growth.snapshot import StateStoreImpl
from evolutionai.training.optimizer.adamw import AdamWFactory
from evolutionai.training.loop import TrainLoopImpl
from evolutionai.training.losses import CrossEntropyLoss
from evolutionai.training.grad_guard import NaNGuard


VOCAB = 32
DIM = 16
N_LAYERS = 2
N_HEADS = 2
HEAD_DIM = DIM // N_HEADS
MAX_SEQ = 8
BATCH = 2


class _DeterministicCorpus:
    """A real ``random_batch`` factory (NOT a stub) that returns
    integer tensors on CPU (the production corpus shape)."""

    def __init__(self, vocab: int = VOCAB) -> None:
        self.vocab = vocab

    def random_batch(self, batch_size: int, rng):
        torch.manual_seed(0)
        x = torch.randint(0, self.vocab, (batch_size, MAX_SEQ))
        y = torch.randint(0, self.vocab, (batch_size, MAX_SEQ))
        return x, y

    def set_seq_len(self, seq_len: int) -> None:
        return None

    @property
    def batch_size(self) -> int:
        return BATCH


def _build_real_net(device: torch.device) -> MindNetwork:
    block_specs = tuple(
        {
            "position": "rope",
            "attention": "softmax",
            "ffn": "swiglu",
            "norm": "pre_rms",
            "cross": "none",
        }
        for _ in range(N_LAYERS)
    )
    cross_specs = tuple({"cross": "none"} for _ in range(N_LAYERS))
    net = MindNetwork(
        dim=DIM,
        vocab_size=VOCAB,
        max_seq_len=MAX_SEQ,
        n_blocks=N_LAYERS,
        block_specs=block_specs,
        cross_specs=cross_specs,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
    ).to(device)
    return net


def _build_real_train_loop(net: MindNetwork) -> TrainLoopImpl:
    """A real ``TrainLoopImpl`` (not a stub) on the same net."""
    return TrainLoopImpl(
        net=net,
        corpus=_DeterministicCorpus(),
        optimizer=torch.optim.SGD(net.parameters(), lr=0.0),
        schedule=None,
        loss_fn=CrossEntropyLoss(),
        grad_guard=NaNGuard(),
        device="cpu",
        val_corpus=None,
        eval_every=0,
        perf_fast=False,
        precision_ctx=None,
        max_norm=1.0,
        accum_steps=1,
    )


@pytest.mark.integration
def test_identity_check_passes_on_real_gpu_net_cpu_token_batch() -> None:
    """The verifier: build a real GPU net, run the real ``_identity_check``
    with a real CPU token batch, assert the byte-exact passthrough holds.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available; GPU-only regression")
    device = torch.device("cuda")
    net = _build_real_net(device)
    config = GrowthRunConfig(
        max_rounds=1, train_steps_per_round=1, integrate_max_steps=1,
        lr=1e-3, seed=0,
    )
    integration = MaskRampIntegration(
        state_transfer=None, eps=0.5, min_mask_step=0.5,
    )
    controller = wiring.build_growth_controller(
        net=net,
        train_loop=_build_real_train_loop(net),
        optimizer_factory=AdamWFactory(),
        state_store=StateStoreImpl(step=0),
        integration=integration,
        token_batch_fn=lambda seed: torch.randint(0, VOCAB, (BATCH, MAX_SEQ)),
        config=config,
        detector=None,
        evaluator=None,
    )
    spec = AlternatingLegoRecipe().next()
    # ``_append_lego`` then ``_identity_check`` (the very path that
    # used to fail on GPU). We call them via the public surface.
    controller._append_lego(spec)  # type: ignore[attr-defined]
    handle = controller._build_handle()  # type: ignore[attr-defined]
    assert controller._identity_check(handle) is True, (
        "_identity_check MUST return True on a real GPU net with a "
        "real CPU token batch after the embed-device migration fix"
    )


def test_run_session_exposes_train_and_val_corpora() -> None:
    """Regression: RunSession must carry train_corpus + val_corpus.
    The test surface historically built RunSession directly with a
    synthetic corpus and never read these fields; the production
    scripts/grow.py path did read them and the prior implementation
    raised AttributeError.
    """
    train_corpus = _DeterministicCorpus()
    val_corpus = _DeterministicCorpus()
    net = _build_real_net(torch.device("cpu"))
    train_loop = _build_real_train_loop(net)
    session = wiring.build_graph(
        config={
            "model": {
                "dim": DIM,
                "vocab_size": VOCAB,
                "max_seq_len": MAX_SEQ,
                "n_blocks": N_LAYERS,
                "n_heads": N_HEADS,
                "head_dim": HEAD_DIM,
                "batch_size": BATCH,
            },
            "growth": {
                "max_rounds": 1, "train_steps_per_round": 1,
                "integrate_max_steps": 1, "lr": 1e-3,
                "weight_decay": 0.0, "seed": 0,
                "min_history": 2, "window": 2,
                "slope_threshold": 1.0, "regression_margin": 0.05,
                "val_regression_eps": 1.0,
            },
            "freeze": {"thaw_steps": 2},
            "consolidation": {"ratio": 0.01, "min_samples": 2, "seed": 0},
            "warm_steps": 10,
        },
        train_loop=train_loop,
        corpus=train_corpus,
        val_corpus=val_corpus,
        metadata={},
    )
    assert session.train_corpus is train_corpus, (
        "RunSession.train_corpus MUST be the corpus the wiring received"
    )
    assert session.val_corpus is val_corpus, (
        "RunSession.val_corpus MUST be the val_corpus the wiring received"
    )
