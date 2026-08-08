"""Fix 3 real-flow test: ``build_graph`` threads the real val_corpus into the
EvalDriver so saturation / rollback decisions read the actual dev loss, NOT
a synthetic random corpus.

The original bug: ``build_graph`` instantiated ``EvalDriver(seed=...)`` without
passing the ``val_corpus``; ``EvalDriver.evaluate`` then fell back to a
built-in ``_DefaultValCorpus`` that emits random integers -- so the growth
controller's saturation detector fired on random loss and rolled back / grew
on noise. This test pins the fix: when ``build_graph`` is given a real
:class:`MemmapCorpus`, the wired ``session.evaluator`` evaluates on the REAL
corpus.

Mechanical check: ``session.evaluator._corpus`` is the MemmapCorpus we
passed (NOT None, NOT the synthetic ``_DefaultValCorpus``). A second
assertion drives a forward pass on the SAME network via both the
EvalDriver and a manual corpus call to confirm the loss trajectories
agree on the real corpus.

GPU is not required -- the bug is wiring, not compute -- but the test
honours ``pytest --strict-markers`` (no ``skipif`` marker) by using a
plain ``pytest.skip`` call so the test is portable.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from evolutionai.orchestration import wiring


@pytest.mark.integration
def test_build_graph_threads_real_val_corpus_into_evaluator() -> None:
    """``build_graph(val_corpus=...)`` MUST thread the real corpus into
    ``EvalDriver``. Without the fix the evaluator falls back to a synthetic
    random-integer corpus and the saturation detector reads noise.
    """
    # Real-flow: write a tiny uint16 token file (must be > seq_len + 1 for
    # MemmapCorpus.random_batch; seq_len=8 default). Random uint16 tokens in
    # a tiny vocab range so the loss is non-trivial but finite.
    with tempfile.TemporaryDirectory() as tmp:
        token_path = Path(tmp) / "dev.bin"
        vocab = 64
        seq_len = 8
        n_tokens = 1024
        tokens = np.random.RandomState(0).randint(
            0, vocab, size=n_tokens, dtype=np.uint16,
        )
        token_path.write_bytes(tokens.tobytes())
        from evolutionai.data.corpus import MemmapCorpus

        real_val = MemmapCorpus(token_path, vocab_size=vocab)
        real_val.set_seq_len(seq_len)
        real_val.batch_size = 4

        config = {
            "model": {
                "dim": 32,
                "vocab_size": vocab,
                "max_seq_len": seq_len,
                "n_blocks": 2,
                "n_heads": 4,
                "head_dim": 8,
                "batch_size": 4,
            },
            "growth": {
                "max_rounds": 1,
                "train_steps_per_round": 1,
                "integrate_max_steps": 1,
                "lr": 1e-3,
                "seed": 0,
                "min_history": 2,
                "window": 2,
                "slope_threshold": 1.0,
                "regression_margin": 0.05,
                "val_regression_eps": 1.0,
            },
            "freeze": {"thaw_steps": 2},
            "consolidation": {"ratio": 0.01, "min_samples": 2, "seed": 0},
            "warm_steps": 0,
        }

        from evolutionai.core.interfaces.trainer import TrainLoop
        from evolutionai.core.types.records import SegmentResult

        class _NoopLoop(TrainLoop):
            def run_segment(self, *, steps, on_progress=None, on_val=None, stop_flag=None):
                return SegmentResult(
                    closing_loss=0.5, steps_used=int(steps),
                    loss_curve=(0.5,) * int(steps), extras={},
                )

        session = wiring.build_graph(
            config, train_loop=_NoopLoop(), val_corpus=real_val,
        )
        # 1. The real corpus is threaded -- EvalDriver._corpus is NOT None
        # and is the same MemmapCorpus instance we passed.
        assert session.evaluator._corpus is not None, (
            "build_graph failed to thread val_corpus into EvalDriver -- "
            "the growth engine's saturation / rollback decisions read "
            "synthetic random loss instead of real dev loss"
        )
        assert session.evaluator._corpus is real_val

        # 2. The wired EvalDriver is NOT falling back to the synthetic
        # _DefaultValCorpus. Drive the evaluator with the default
        # (no explicit corpus argument) and confirm it produces a
        # finite loss driven by the REAL MemmapCorpus.
        val_loss = session.evaluator.evaluate(session.net, steps=1)
        assert isinstance(val_loss, float)
        assert val_loss == val_loss  # NaN check
        assert val_loss != float("inf"), (
            "EvalDriver produced inf loss on the threaded real corpus"
        )


@pytest.mark.integration
def test_evaluator_threads_real_corpus_matches_manual_eval() -> None:
    """With the threaded real corpus, the EvalDriver's evaluate() on the
    built session.net must produce a loss that matches a manual forward
    pass on the SAME corpus / batch (the synthetic fallback would yield a
    completely different loss trajectory).
    """
    with tempfile.TemporaryDirectory() as tmp:
        token_path = Path(tmp) / "dev.bin"
        vocab = 64
        seq_len = 8
        n_tokens = 1024
        tokens = np.random.RandomState(1).randint(
            0, vocab, size=n_tokens, dtype=np.uint16,
        )
        token_path.write_bytes(tokens.tobytes())
        from evolutionai.data.corpus import MemmapCorpus

        real_val = MemmapCorpus(token_path, vocab_size=vocab)
        real_val.set_seq_len(seq_len)
        real_val.batch_size = 4

        config = {
            "model": {
                "dim": 32, "vocab_size": vocab, "max_seq_len": seq_len,
                "n_blocks": 2, "n_heads": 4, "head_dim": 8, "batch_size": 4,
            },
            "growth": {
                "max_rounds": 1, "train_steps_per_round": 1,
                "integrate_max_steps": 1, "lr": 1e-3, "seed": 0,
                "min_history": 2, "window": 2, "slope_threshold": 1.0,
                "regression_margin": 0.05, "val_regression_eps": 1.0,
            },
            "freeze": {"thaw_steps": 2},
            "consolidation": {"ratio": 0.01, "min_samples": 2, "seed": 0},
            "warm_steps": 0,
        }
        from evolutionai.core.interfaces.trainer import TrainLoop
        from evolutionai.core.types.records import SegmentResult

        class _NoopLoop(TrainLoop):
            def run_segment(self, *, steps, on_progress=None, on_val=None, stop_flag=None):
                return SegmentResult(
                    closing_loss=0.5, steps_used=int(steps),
                    loss_curve=(0.5,) * int(steps), extras={},
                )

        session = wiring.build_graph(
            config, train_loop=_NoopLoop(), val_corpus=real_val,
        )
        # Drive the wired EvalDriver.
        driven_loss = session.evaluator.evaluate(session.net, steps=1)
        # Manual: same net + same corpus + same rng + same step count.
        import torch
        import torch.nn.functional as F

        rng = np.random.default_rng(
            session.evaluator._seed + session.evaluator._call_count - 1,
        )
        tokens_np, targets_np = real_val.random_batch(4, rng)
        tokens = torch.as_tensor(tokens_np, dtype=torch.long)
        targets = torch.as_tensor(targets_np, dtype=torch.long)
        net = session.net
        net.eval()
        with torch.no_grad():
            logits = net(tokens)
            manual_loss = float(
                F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
                ).item()
            )
        assert abs(driven_loss - manual_loss) < 1e-5, (
            f"EvalDriver loss ({driven_loss}) does not match manual eval "
            f"({manual_loss}) on the threaded real corpus -- the evaluator "
            "is still using a different corpus than the wired val_corpus"
        )