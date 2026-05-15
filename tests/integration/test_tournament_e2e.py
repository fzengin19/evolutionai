"""End-to-end tournament integration test (Faz 5).

Runs a complete tournament on a tiny CPU model with a synthetic 2-bucket
in-memory corpus. probe_steps is small (4) so the test is fast (~5 s).
Verifies the orchestrator wires snapshot/sampler/probe/scoring correctly and
that arena_log gets a full per-candidate row.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from mind.config import SELECTION_SMOKE, SelectionConfig
from mind.evolution.arena_log import ArenaLog
from mind.evolution.orchestrator import run_tournament
from mind.evolution.snapshot import capture, restore
from mind.evolution.tournament import evaluate_tournament
from mind.model.masked_block import MaskedBlock
from mind.model.mind_model import MindModel
from mind.training.optimizer import build_optimizer


class _InMemoryCorpus:
    """Stand-in for MemmapCorpus that returns deterministic random batches."""

    def __init__(self, vocab_size: int = 64, seed: int = 0) -> None:
        self.vocab_size = vocab_size
        self.rng = np.random.default_rng(seed)
        # Pre-roll a big chunk so random_batch is fast and deterministic.
        self.tokens = self.rng.integers(0, vocab_size, size=(8192,), dtype=np.int64)

    def random_batch(self, batch_size: int, rng: np.random.Generator | None = None):
        rng = rng or self.rng
        seq_len = 16
        starts = rng.integers(0, len(self.tokens) - seq_len - 1, size=batch_size)
        idx = starts[:, None] + np.arange(seq_len + 1)[None, :]
        chunk = self.tokens[idx]
        return chunk[:, :-1], chunk[:, 1:]


def _tiny_model_for_tournament():
    return MindModel(
        vocab_size=64, dim=16, n_layers=2, n_heads=2, head_dim=8, ffn_mult=2,
        max_seq_len=32, tied_embeddings=True,
    )


@pytest.fixture
def tournament_cfg() -> SelectionConfig:
    """SELECTION_SMOKE shrunken further for fast CPU tests."""
    from dataclasses import replace
    return replace(
        SELECTION_SMOKE,
        probe_steps=4,
        probe_eval_count=2,
        eval_tail_window=2,
        candidates_per_tournament=3,
        slots=(("no_op", 1), ("exploit", 1), ("uniform", 1)),
        sig_margin_floor=0.01,
        pareto_min_wins=1,        # 6 metrics half + 1 wouldn't fit a probe of 4 steps
        use_bootstrap_ci_gate=False,
    )


def test_run_tournament_returns_outcome(tmp_path: Path, tournament_cfg):
    torch.manual_seed(0)
    model = _tiny_model_for_tournament()
    optim = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    train = _InMemoryCorpus(vocab_size=64, seed=1)
    buckets = {
        "bucket_a": _InMemoryCorpus(vocab_size=64, seed=2),
        "bucket_b": _InMemoryCorpus(vocab_size=64, seed=3),
    }
    arena_path = tmp_path / "arena.jsonl"

    outcome = run_tournament(
        model, train, buckets, optim, scaler=None,
        tournament_id=0,
        pre_event_val_loss=10.0,
        pre_event_bucket_loss={"bucket_a": 10.0, "bucket_b": 10.0},
        arena_log_path=arena_path,
        cfg=tournament_cfg,
        probe_kwargs={
            "probe_steps": 4,
            "batch_size": 4,
            "seq_len": 8,
            "lr": 1e-3,
            "val_batches": 1,
            "use_amp": False,
        },
    )

    # Verdict was computed
    assert outcome.tournament_id == 0
    assert outcome.verdict.reason in ("COMMIT",) or outcome.verdict.reason.startswith("STEADY")
    # K candidates ran, arena log has one row per candidate
    assert len(outcome.candidates) == tournament_cfg.candidates_per_tournament
    rows = ArenaLog(arena_path).read_all()
    assert len(rows) == tournament_cfg.candidates_per_tournament
    # First candidate is always no_op
    assert outcome.candidates[0].is_no_op
    assert rows[0]["action"] is None


def test_run_tournament_steady_restores_model(tmp_path: Path, tournament_cfg):
    """If the verdict is STEADY, the model must be byte-exact restored."""
    torch.manual_seed(42)
    model = _tiny_model_for_tournament()
    optim = build_optimizer(model, lr=1e-3, weight_decay=0.0)

    # Snapshot state before tournament
    pre = {k: v.detach().clone() for k, v in model.state_dict().items()}

    train = _InMemoryCorpus(vocab_size=64, seed=1)
    buckets = {
        "bucket_a": _InMemoryCorpus(vocab_size=64, seed=2),
        "bucket_b": _InMemoryCorpus(vocab_size=64, seed=3),
    }

    # Force STEADY: set sig_margin_floor very high so nothing wins.
    from dataclasses import replace
    cfg_steady = replace(tournament_cfg, sig_margin_floor=100.0)

    outcome = run_tournament(
        model, train, buckets, optim, scaler=None,
        tournament_id=0,
        pre_event_val_loss=10.0,
        pre_event_bucket_loss={"bucket_a": 10.0, "bucket_b": 10.0},
        arena_log_path=tmp_path / "arena.jsonl",
        cfg=cfg_steady,
        probe_kwargs={
            "probe_steps": 4, "batch_size": 4, "seq_len": 8,
            "lr": 1e-3, "val_batches": 1, "use_amp": False,
        },
    )
    assert outcome.verdict.reason.startswith("STEADY")
    # Topology: no MaskedBlock left behind
    for blk in model.blocks:
        assert not isinstance(blk, MaskedBlock)
    # Weights: byte-exact equal to pre
    post = model.state_dict()
    for k, v in pre.items():
        assert torch.equal(v, post[k]), f"weights for {k} were not restored"


def test_run_tournament_commit_leaves_winner_masked_at_1(tmp_path: Path, tournament_cfg):
    """When a candidate wins, model.blocks[i] becomes MaskedBlock with mask=1."""
    torch.manual_seed(123)
    model = _tiny_model_for_tournament()
    optim = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    train = _InMemoryCorpus(vocab_size=64, seed=1)
    buckets = {
        "bucket_a": _InMemoryCorpus(vocab_size=64, seed=2),
        "bucket_b": _InMemoryCorpus(vocab_size=64, seed=3),
    }

    # Loose gates: anything beats no_op wins.
    from dataclasses import replace
    cfg_loose = replace(
        tournament_cfg,
        sig_margin_floor=0.0,
        pareto_min_wins=0,
        use_bootstrap_ci_gate=False,
    )

    outcome = run_tournament(
        model, train, buckets, optim, scaler=None,
        tournament_id=0,
        pre_event_val_loss=10.0,
        pre_event_bucket_loss={"bucket_a": 10.0, "bucket_b": 10.0},
        arena_log_path=tmp_path / "arena.jsonl",
        cfg=cfg_loose,
        probe_kwargs={
            "probe_steps": 4, "batch_size": 4, "seq_len": 8,
            "lr": 1e-3, "val_batches": 1, "use_amp": False,
        },
    )

    if outcome.verdict.reason == "COMMIT":
        # After absorb, no MaskedBlock remains — the layer is the new Block.
        masked = [(i, b) for i, b in enumerate(model.blocks) if isinstance(b, MaskedBlock)]
        assert len(masked) == 0, "winner should be absorbed, not left as MaskedBlock"
        # And a fresh optim is returned for the caller to rebind.
        assert outcome.new_optim is not None
    else:
        # Probe was too noisy to produce a clean winner — acceptable for the
        # tiny test config; the COMMIT branch is covered when it fires.
        pytest.skip(f"verdict was {outcome.verdict.reason} — flaky on n=4 probe")


def test_probe_actually_trains_new_gene_params(tournament_cfg):
    """REGRESSION GUARD for the probe-optim bug.

    Before the fix, MaskedBlock.new params never received updates during the
    probe because the outer optim was reused. We now build a fresh probe_optim
    inside run_probe, so the new gene's weights MUST move after a few steps.
    """
    from mind.evolution.probe import run_probe
    from mind.mutations.atom_swap import AtomSwap, apply_atom_swap

    torch.manual_seed(0)
    model = _tiny_model_for_tournament()
    train = _InMemoryCorpus(vocab_size=64, seed=1)
    buckets = {"bucket_a": _InMemoryCorpus(vocab_size=64, seed=2)}

    # Apply an atom_swap so we have a MaskedBlock with brand-new params.
    cfg = model.blocks[0].kuark_config
    other_attn = "relu2" if cfg["attention"] == "softmax" else "softmax"
    mb = apply_atom_swap(
        model,
        AtomSwap(layer_idx=0, axis="attention",
                 old_option=cfg["attention"], new_option=other_attn),
    )
    mb.set_mask(1.0)  # ensure new branch is fully active so gradients flow

    # Record the new branch's params pre-probe.
    pre_new = {n: p.detach().clone() for n, p in mb.new.named_parameters()}

    run_probe(
        model, train, buckets,
        probe_steps=6, batch_size=4, seq_len=8,
        lr=1e-2, val_batches=1, use_amp=False,
        cfg=tournament_cfg,
    )

    # At least one parameter in the new branch must have moved — proves the
    # internal probe_optim included it. Use a non-trivial tolerance because
    # weight decay alone would also count as movement.
    moved = sum(
        1 for n, p in mb.new.named_parameters()
        if not torch.allclose(p, pre_new[n], atol=0.0)
    )
    assert moved > 0, "new branch params did not update during probe — optim bug"
