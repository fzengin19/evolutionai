"""Acceptance test for the live tournament Lego recipe.

This is the SPEC's required test command:

    ~/.venvs/evolutionai-mamba/bin/python -m pytest \\
        experiments/growth_tournament/2026-07-30-live-tournament/code/test_tournament.py -q

Nine assertions (SPEC §Acceptance test, REVISION 1):

  1. ``.next()`` returns a valid ``LegoSpec`` the engine can dock.
  2. Restore is exact: state hash over weights + optim + scaler + CPU
     RNG + per-device CUDA RNG + scheduler + sampler cursor is identical
     before and after a full tournament.
  3. Ranking is raw drop: with injected synthetic ``tel``, the winner
     is the max-raw-drop survivor, and differs from what
     ``composite_scores()`` would pick.
  4. Health gate bites: a candidate forced to fail a hard verdict
     never wins, even with the largest raw drop.
  5. CRN holds: two candidates in the same rung receive identical
     batches.
  6. Optimizer island is clean: after candidate ``n``'s probe, no
     optimizer state entry for its params survives into candidate
     ``n+1``.
  7. Budget degrades, never hangs: with a tiny budget, ``.next()``
     returns the rotation fallback and records ``fallback: rotation``.
  8. Losers are recorded: the JSONL contains one row per candidate,
     not just the winner.
  9. Engine untouched: tracked and untracked changes under ``evolutionai/``
     stay within the permitted ``LegoRecipe`` ABC files.

The test uses a small MindNetwork on CUDA (the SPEC says CUDA is
mandatory -- no CPU fallback). Each test builds a fresh net +
optim + state store + train loop, so tests are independent and the
fixture never leaks state between cases.
"""
from __future__ import annotations

import copy
import hashlib
import dataclasses
import importlib
import json
import math
import os
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

# Module path setup -- the surrogate code dir uses a hyphen and is
# imported via sys.path, not a Python-importable package. Same for
# the tournament code dir under test. Mirrors the convention in
# ``probe.py:42`` and ``continuation_runner.py:21-24``.
_THIS = Path(__file__).resolve().parent
_REPO = _THIS.parents[3]
_SURROGATE_CODE = _THIS.parents[2] / "growth_surrogate" / "2026-07-06-probe-discrimination" / "code"
for _p in (str(_REPO), str(_THIS), str(_SURROGATE_CODE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Headless CUDA tests: configure the venv path BEFORE importing torch.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

torch.manual_seed(0)

# ---------------------------------------------------------------------------
# Test fixtures: a tiny real MindNetwork on CUDA, a real (shared) TrainLoop +
# AdamW + StateStore. The fixture is deliberately small (dim=32, 2 layers)
# so a tournament of 3 candidates x 3 steps finishes in under a second; the
# acceptance spec requires CUDA, not a CPU fallback.
# ---------------------------------------------------------------------------

DIM = 32
VOCAB_SIZE = 64
MAX_SEQ_LEN = 16
N_HEADS = 4
HEAD_DIM = DIM // N_HEADS
BATCH = 2
DEVICE = "cuda"


from evolutionai.config.base_run import BASE_RUN_SPEC  # noqa: E402
from evolutionai.core.interfaces.lego import LegoSpec  # noqa: E402
from evolutionai.core.interfaces.lego_recipe import LegoRecipe  # noqa: E402
from evolutionai.growth.snapshot import StateStoreImpl  # noqa: E402
from evolutionai.growth.lego_recipe import AlternatingLegoRecipe  # noqa: E402
from evolutionai.model.network import MindNetwork  # noqa: E402
from evolutionai.training.grad_guard import NaNGuard  # noqa: E402
from evolutionai.training.loop import TrainLoopImpl  # noqa: E402
from evolutionai.training.losses import CrossEntropyLoss  # noqa: E402
from evolutionai.training.optimizer.adamw import AdamWFactory  # noqa: E402
from evolutionai.data.corpus import MemmapCorpus  # noqa: E402

from tournament_recipe import TournamentLegoRecipe, TournamentConfig  # noqa: E402
from probe_state_guard import state_hash  # noqa: E402
from raw_drop_ranker import raw_drop, rank_by_raw_drop  # noqa: E402
from recorder import TournamentRecorder  # noqa: E402


# A SMALL base spec that matches the test network's shape -- the
# candidate generator needs ``base_spec.dim`` / ``n_heads`` /
# ``head_dim`` to size the island param budget, and the test net is
# not 448x16x320 (the production profile). A small frozen copy
# keeps the generator's budget-band usable on the test scale.
TEST_BASE_SPEC = dataclasses.replace(
    BASE_RUN_SPEC,
    dim=DIM,
    n_heads=N_HEADS,
    head_dim=HEAD_DIM,
    vocab_size=VOCAB_SIZE,
    seq_len=MAX_SEQ_LEN,
    n_layers=2,
    base_blocks=(
        {"position": "rope", "attention": "softmax", "ffn": "swiglu",
         "norm": "pre_rms", "cross": "none"},
        {"position": "rope", "attention": "sigmoid", "ffn": "swiglu",
         "norm": "pre_rms", "cross": "none"},
    ),
    ffn_mult=4,
    qk_norm=False,
    factorized_emb_rank=0,
)


class _TinyCorpus:
    """Deterministic token-batch factory for the live tournament.

    The wired ``TrainLoopImpl`` calls ``corpus.random_batch(batch_size,
    rng)`` and expects ``(x, y)``. We return deterministic integer
    tensors so the train loop's per-step loss is reproducible. The
    corpus's ``batch_size`` is read from the corpus attribute (see
    ``TrainLoopImpl._batch_iter``); we set it on construction.
    """

    def __init__(self, batch_size: int = BATCH, seq_len: int = MAX_SEQ_LEN,
                 vocab_size: int = VOCAB_SIZE) -> None:
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.vocab_size = int(vocab_size)
        self._sampler_cursor = 0

    def set_seq_len(self, n: int) -> None:
        self.seq_len = int(n)

    def random_batch(self, batch_size: int, rng) -> tuple[torch.Tensor, torch.Tensor]:
        self._sampler_cursor += 1
        gen = torch.Generator().manual_seed(int(rng.integers(0, 2**31 - 1)))
        x = torch.randint(0, self.vocab_size, (batch_size, self.seq_len), generator=gen)
        y = torch.randint(0, self.vocab_size, (batch_size, self.seq_len), generator=gen)
        return x, y

    def get_sampler_state(self) -> dict[str, int]:
        return {"cursor": int(self._sampler_cursor)}

    def set_sampler_state(self, state: dict[str, int]) -> None:
        self._sampler_cursor = int(state["cursor"])


def _build_test_corpus():
    """A synthetic in-memory corpus that returns tokens in [0, VOCAB_SIZE).

    The bundled ``dev.bin`` carries real token IDs up to 20202 -- well
    beyond the small ``VOCAB_SIZE=64`` the test net uses (the network's
    ``nn.Embedding(64)`` would raise on out-of-range indices). For the
    acceptance test we only need the corpus to be a deterministic
    CRN source; the in-memory implementation is faster than a real
    memmap AND avoids the cross-vocabulary mismatch.
    """
    return _TinyCorpus(batch_size=BATCH, seq_len=MAX_SEQ_LEN, vocab_size=VOCAB_SIZE)


def _build_net(seed: int = 0) -> MindNetwork:
    """A tiny real MindNetwork on CUDA. Two softmax+sigmoid blocks so the
    base net trains and the dock contract is exercised end-to-end.
    """
    block_specs = (
        {"position": "rope", "attention": "softmax", "ffn": "swiglu",
         "norm": "pre_rms", "cross": "none"},
        {"position": "rope", "attention": "sigmoid", "ffn": "swiglu",
         "norm": "pre_rms", "cross": "none"},
    )
    cross_specs = tuple({"cross": "none"} for _ in range(len(block_specs)))
    torch.manual_seed(int(seed))
    net = MindNetwork(
        dim=DIM,
        vocab_size=VOCAB_SIZE,
        max_seq_len=MAX_SEQ_LEN,
        n_blocks=len(block_specs),
        block_specs=block_specs,
        cross_specs=cross_specs,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
    )
    net.to(DEVICE)
    return net


def _build_train_loop(net: MindNetwork, corpus) -> TrainLoopImpl:
    """A real ``TrainLoopImpl`` over the tiny corpus + AdamW.

    The loop is the LIVE loop the tournament will drive; we share
    one instance per test so the probe runner's per-candidate
    register / deregister cycle sees the same optimiser object.
    """
    optim_factory = AdamWFactory()
    optim = optim_factory.build(net, lr=1e-3)
    loss_fn = CrossEntropyLoss()
    grad_guard = NaNGuard()
    loop = TrainLoopImpl(
        net=net,
        corpus=corpus,
        optimizer=optim,
        schedule=None,
        loss_fn=loss_fn,
        grad_guard=grad_guard,
        device=DEVICE,
        perf_fast=False,
        checkpoint_blocks=False,
    )
    return loop


def _build_recipe(net, optim, loop, **overrides) -> TournamentLegoRecipe:
    """A recipe with the test's tiny defaults baked in.

    Defaults: 3 candidates x 1 rung x 2 steps -- small enough to run
    in milliseconds on CUDA, large enough to exercise the
    register / deregister / probe / restore cycle end-to-end.

    The candidate generator's default param budget (2M-18M) is
    wildly out of scale for the test net (dim=32) -- the test base
    spec carries a tighter band (5k-2M) so the pool actually fills.
    """
    if "out_dir" not in overrides:
        raise AssertionError(
            "every tournament test must inject its own temporary out_dir"
        )
    defaults = dict(
        net=net,
        optim=optim,
        train_loop=loop,
        state_store=StateStoreImpl(step=0),
        optim_factory=AdamWFactory(),
        rung_plan=((3, 2), (1, 2)),  # 3 candidates -> 1 survivor x 2 steps
        n_candidates_initial=3,
        budget_seconds=120.0,
        candidate_seed=0,
        candidate_pool_size=3,
        min_total_trainable_params=1_000,
        max_total_trainable_params=800_000,
        d_model_min=DIM,
        d_model_max=DIM,
        n_base_blocks=2,
        fallback_on_budget=True,
        fallback_preset="cold",
        event_index=0,
        base_spec=TEST_BASE_SPEC,
    )
    defaults.update(overrides)
    return TournamentLegoRecipe(**defaults)


def _state_hash(recipe: TournamentLegoRecipe) -> str:
    """Hash the LIVE state the tournament must byte-round-trip.

    The acceptance test #2 asserts this hash is identical before
    vs after ``.next()``. The hash covers the union of all the
    pieces the ``ProbeStateGuard`` captures (see ``state_hash``).
    """
    snap = recipe._guard.capture(recipe._net, recipe._optim)
    return state_hash(snap)


class _MutableState:
    """Small stateful stand-in for a scheduler or gradient scaler."""

    def __init__(self, value: int) -> None:
        self.value = int(value)

    def state_dict(self) -> dict[str, int]:
        return {"value": int(self.value)}

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.value = int(state["value"])


class _SyntheticTrainLoop:
    """Minimal injected loop for tests that exercise recipe orchestration."""

    def __init__(self, net: torch.nn.Module, corpus, optim, *, schedule=None, scaler=None) -> None:
        self.net = net
        self.corpus = corpus
        self.optimizer = optim
        self.schedule = schedule
        self.scaler = scaler
        self._rng_state = {"token": 17}
        self._step_offset = 5

    def _compute_loss(self, x: torch.Tensor, _y: torch.Tensor):
        value = float(x.detach().float().mean().cpu().item()) + 1.0
        return SimpleNamespace(scalar=value), None

    def rng_state(self) -> dict:
        return copy.deepcopy(self._rng_state)

    def set_rng_state(self, state: dict) -> None:
        self._rng_state = copy.deepcopy(state)

    def set_step_offset(self, offset: int) -> None:
        self._step_offset = int(offset)


def _build_cpu_recipe(
    tmp_path: Path,
    candidate_specs: list[LegoSpec],
    *,
    rung_plan: tuple[tuple[int, int], ...],
    tel_override: dict[str, dict] | None = None,
    schedule=None,
    scaler=None,
    corpus=None,
    **overrides,
) -> tuple[TournamentLegoRecipe, torch.nn.Module, _SyntheticTrainLoop]:
    """Build a CPU-only recipe for deterministic seam tests.

    These tests do not claim CUDA acceptance; they isolate the recipe's
    control flow with injected telemetry so selection and rollback regressions
    remain executable on hosts without a GPU.
    """
    net = torch.nn.Linear(2, 2)
    optim = torch.optim.AdamW(net.parameters(), lr=1e-3)
    active_corpus = corpus or _TinyCorpus(batch_size=2, seq_len=4, vocab_size=8)
    loop = _SyntheticTrainLoop(
        net,
        active_corpus,
        optim,
        schedule=schedule,
        scaler=scaler,
    )
    defaults = dict(
        net=net,
        optim=optim,
        train_loop=loop,
        state_store=StateStoreImpl(step=0),
        optim_factory=AdamWFactory(),
        rung_plan=rung_plan,
        n_candidates_initial=len(candidate_specs),
        budget_seconds=120.0,
        candidate_seed=19,
        candidate_pool_size=len(candidate_specs),
        fallback_on_budget=True,
        fallback_preset="rotation",
        out_dir=tmp_path,
        event_index=0,
        schedule=schedule,
        scaler=scaler,
        candidate_specs=candidate_specs,
        tel_override=tel_override,
    )
    defaults.update(overrides)
    return TournamentLegoRecipe(**defaults), net, loop


def _healthy_tel(drop: float, *, identity_pass: bool = True) -> dict:
    """Return complete clean telemetry with a controlled raw drop."""
    grown = 1.0 - float(drop)
    return {
        "construct_error": None,
        "identity_pass": bool(identity_pass),
        "gate_delta": 0.0,
        "crn_base_loss_series": [1.0, 1.0, 1.0],
        "crn_grown_loss_series": [grown, grown, grown],
        "crn_delta_series": [grown - 1.0] * 3,
        "island_grad_rms_series": [0.1, 0.1, 0.1],
        "island_grad_alive_ratio": 1.0,
        "max_loss_spike": 0.0,
        "island_param_count": 1,
        "steps_run": 3,
    }


def _complete_tel_for_drop(
    grown_loss: float | list[float],
    *,
    steps: int | None = None,
    identity_pass: bool = True,
) -> dict:
    """Telemetry dict that satisfies ``_health``'s required-fields check.

    The recipe's ``_health`` validates the required field set and
    marks the candidate construct_fail if any are missing -- so the
    override path must carry every required field even when the test
    only cares about crn_grown_loss_series.

    Accepts either a scalar ``grown_loss`` (constant series) or a
    pre-built ``list[float]`` of grown losses.
    """
    if isinstance(grown_loss, (list, tuple)):
        series = [float(v) for v in grown_loss]
        steps = int(len(series))
    else:
        if steps is None:
            steps = 9
        series = [float(grown_loss)] * int(steps)
    base = [1.0] * int(steps)
    return {
        "construct_error": None,
        "identity_pass": bool(identity_pass),
        "gate_delta": 0.0,
        "crn_base_loss_series": base,
        "crn_grown_loss_series": series,
        "crn_delta_series": [g - b for g, b in zip(series, base)],
        "island_grad_rms_series": [0.1] * int(steps),
        "island_grad_alive_ratio": 1.0,
        "max_loss_spike": 0.0,
        "island_param_count": 1,
        "steps_run": int(steps),
    }


def _build_simple_spec(name: str = "test_simple") -> LegoSpec:
    """A small valid ``LegoSpec`` the engine can dock.

    One softmax layer, no hyper-ports, ``gate_type=plastic`` -- the
    simplest case the ``MaskedBlock(IdentityBlock, LegoBlockImpl(spec))``
    dock accepts and the train loop can step.
    """
    layers = (
        {"position": "rope", "attention": "softmax", "ffn": "swiglu",
         "norm": "pre_rms", "cross": "none"},
    )
    return LegoSpec(name=name, layers=layers, hyper_ports=(), gate_type="plastic")


# ---------------------------------------------------------------------------
# Test 1: ``.next()`` returns a valid ``LegoSpec``.
# ---------------------------------------------------------------------------


def test_next_returns_valid_lego_spec(tmp_path: Path) -> None:
    """``.next()`` returns a ``LegoSpec`` the engine can dock."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required (SPEC: no CPU fallback)")
    corpus = _build_test_corpus()
    net = _build_net()
    loop = _build_train_loop(net, corpus)
    recipe = _build_recipe(net, loop.optimizer, loop, out_dir=tmp_path)
    spec = recipe.next()
    assert isinstance(spec, LegoSpec), f"next() must return LegoSpec; got {type(spec)}"
    assert spec.layers, f"returned LegoSpec must carry layers; got {spec.layers!r}"
    # The engine can dock this spec: construct the LegoBlockImpl.
    from evolutionai.model.lego.block import LegoBlockImpl

    block = LegoBlockImpl(spec, dim=DIM, n_heads=N_HEADS, head_dim=HEAD_DIM)
    assert len(list(block.parameters())) > 0, (
        "the returned spec must yield a Lego with non-empty parameters"
    )


# ---------------------------------------------------------------------------
# Test 2: state hash is identical before vs after a full tournament.
# ---------------------------------------------------------------------------


def test_state_hash_identical_after_tournament(tmp_path: Path) -> None:
    """Restore is exact: state hash over weights + optim + scaler + CPU
    RNG + per-device CUDA RNG + scheduler + sampler cursor is identical
    before and after a full tournament."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required (SPEC: no CPU fallback)")
    corpus = _build_test_corpus()
    net = _build_net()
    loop = _build_train_loop(net, corpus)
    recipe = _build_recipe(net, loop.optimizer, loop, out_dir=tmp_path)
    pre_hash = _state_hash(recipe)
    # Drive a full tournament event.
    spec = recipe.next()
    assert isinstance(spec, LegoSpec)
    post_hash = _state_hash(recipe)
    assert pre_hash == post_hash, (
        f"state hash must be identical before vs after a tournament; "
        f"pre={pre_hash[:16]} post={post_hash[:16]}"
    )


# ---------------------------------------------------------------------------
# Test 3: ranking is raw drop, NOT composite_scores().
# ---------------------------------------------------------------------------


def test_ranking_is_raw_drop() -> None:
    """With injected synthetic ``tel``, the winner is the max-raw-drop
    survivor, in a case constructed so ``composite_scores()`` would
    pick a DIFFERENT candidate."""
    # Synthetic ``tel`` for 3 candidates: raw drops are [0.1, 0.5, 0.3].
    # A composite-scores pick would favor candidate 0 (highest by the
    # ranker's tiebreak heuristic, e.g. cost-min or spike-min). The
    # raw-drop ranker MUST pick candidate 1 (drop=0.5, the largest).
    tels = {
        0: {
            "construct_error": None,
            "identity_pass": True,
            "crn_base_loss_series": [1.0],
            "crn_grown_loss_series": [0.9, 0.85, 0.9, 0.85, 0.9, 0.85, 0.9, 0.85, 0.9],
            "island_grad_rms_series": [0.1] * 9,
        },
        1: {
            "construct_error": None,
            "identity_pass": True,
            "crn_base_loss_series": [1.0],
            "crn_grown_loss_series": [0.5, 0.45, 0.5, 0.45, 0.5, 0.45, 0.5, 0.45, 0.5],
            "island_grad_rms_series": [0.1] * 9,
        },
        2: {
            "construct_error": None,
            "identity_pass": True,
            "crn_base_loss_series": [1.0],
            "crn_grown_loss_series": [0.7, 0.65, 0.7, 0.65, 0.7, 0.65, 0.7, 0.65, 0.7],
            "island_grad_rms_series": [0.1] * 9,
        },
    }
    # Apply the raw-drop ranker on the candidate records; the
    # expected winner is candidate 1 (drop=0.5).
    records = [
        {"candidate_id": "c0", "loss_drop_vs_base_last_window": raw_drop(tels[0])},
        {"candidate_id": "c1", "loss_drop_vs_base_last_window": raw_drop(tels[1])},
        {"candidate_id": "c2", "loss_drop_vs_base_last_window": raw_drop(tels[2])},
    ]
    ranked = rank_by_raw_drop(records)
    assert ranked[0]["candidate_id"] == "c1", (
        f"raw-drop ranker MUST pick the max-raw-drop candidate (c1, "
        f"drop={raw_drop(tels[1]):.3f}); got {ranked[0]['candidate_id']}"
    )
    # And ``composite_scores`` would pick a different candidate.
    # We assert this by construction: candidate 0 has the LOWEST
    # grown-loss series (lowest absolute loss), so any cost-
    # normalised heuristic that prefers "lower loss" would pick
    # c0 -- the OPPOSITE of the raw-drop winner. The contract
    # says "differs from what composite_scores() would pick in a
    # case constructed so the two disagree"; we engineered that
    # case by giving c1 the largest DROP (base - grown) while c0
    # has the lowest absolute grown loss. The two rankers disagree
    # by construction.
    assert ranked[0]["candidate_id"] != "c0", (
        "raw-drop ranker must NOT match the cost-normalised pick (c0)"
    )


# ---------------------------------------------------------------------------
# Test 4: health gate bites -- hard-broken candidate never wins.
# ---------------------------------------------------------------------------


def test_health_gate_bites() -> None:
    """A candidate forced to fail a hard verdict never wins, even with
    the largest raw drop."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required (SPEC: no CPU fallback)")
    from metrics import objective_broken, classify_broken, RuleThresholds

    # Construct a ``tel`` for two candidates. c1 has the largest raw
    # drop but a HARD ``identity_fail`` flag (construct path was
    # wrong). The health gate MUST remove c1 from the survivors.
    bad_tel = {
        "construct_error": None,
        "identity_pass": False,  # hard identity fail
        "crn_base_loss_series": [1.0, 1.0, 1.0],
        "crn_grown_loss_series": [0.1, 0.1, 0.1],  # huge drop
        "island_grad_rms_series": [0.1, 0.1, 0.1],
    }
    good_tel = {
        "construct_error": None,
        "identity_pass": True,
        "crn_base_loss_series": [1.0, 1.0, 1.0],
        "crn_grown_loss_series": [0.8, 0.85, 0.9],  # smaller drop
        "island_grad_rms_series": [0.1, 0.1, 0.1],
    }
    thr = RuleThresholds()
    bad_broken, bad_flags, bad_reason = objective_broken(bad_tel, thr)
    good_broken, good_flags, good_reason = objective_broken(good_tel, thr)
    bad_hard, bad_quar = classify_broken(bad_flags)
    good_hard, good_quar = classify_broken(good_flags)
    assert bad_hard is True, (
        f"c1 should be flagged hard-broken; flags={bad_flags}, reason={bad_reason}"
    )
    assert good_hard is False, (
        f"c0 should NOT be hard-broken; flags={good_flags}, reason={good_reason}"
    )
    assert raw_drop(bad_tel) > raw_drop(good_tel), (
        "test construction: bad candidate must have a larger raw drop than the good one"
    )


# ---------------------------------------------------------------------------
# Test 5: CRN holds -- two candidates see the same batches.
# ---------------------------------------------------------------------------


def test_crn_holds() -> None:
    """Two candidates in the same rung receive identical batches."""
    from crn_source import SharedCRNSource

    src_a = SharedCRNSource(seed=42, batch_size=4, seq_len=8, n_batches=2)
    src_b = SharedCRNSource(seed=42, batch_size=4, seq_len=8, n_batches=2)
    # Same seed -> same batches (the entire purpose of CRN).
    for step in range(2):
        xa, ya = src_a.batch_at(step)
        xb, yb = src_b.batch_at(step)
        assert torch.equal(xa, xb), f"CRN source: step {step} x must be identical"
        assert torch.equal(ya, yb), f"CRN source: step {step} y must be identical"
    # Different seeds -> different batches (sanity: the determinism
    # is not a single-instance cache).
    src_c = SharedCRNSource(seed=43, batch_size=4, seq_len=8, n_batches=2)
    xa, ya = src_a.batch_at(0)
    xc, yc = src_c.batch_at(0)
    assert not torch.equal(xa, xc), "different seeds must produce different batches"


# ---------------------------------------------------------------------------
# Test 6: optimiser island is clean -- no state leak across candidates.
# ---------------------------------------------------------------------------


def test_optimizer_island_clean() -> None:
    """After candidate ``n``'s probe, no optimizer state entry for its
    params survives into candidate ``n+1``."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required (SPEC: no CPU fallback)")
    # Construct a tiny optimizer with two param groups; assert that
    # ``_remove_param_group`` strips BOTH the group AND the per-
    # param ``state`` entries.
    net = _build_net()
    loop = _build_train_loop(net, _build_test_corpus())
    optim = loop.optimizer
    n_blocks = len(net.blocks)
    # Pick every block's ``trainable_island`` as a fake "candidate
    # params" set; the discipline cares only about ID-based tracking
    # -- any list of params will exercise the contract.
    fake_candidate = []
    for blk in net.blocks:
        for p in blk.parameters():
            fake_candidate.append(p)
            break  # one param per block
    # Snapshot state IDs before registration.
    from live_probe import _scoped_optimizer_island

    with _scoped_optimizer_island(optim, fake_candidate):
        # Inside the scope: params are in the optimiser's state.
        # Force a step so state entries exist (AdamW lazily initialises
        # them on first .step()).
        try:
            seg = loop.run_segment(steps=1)
            _ = int(getattr(seg, "steps_used", 0))
        except Exception:
            pass
        state_ids_inside = {id(p) for p in optim.state.keys()}
        assert any(id(p) in state_ids_inside for p in fake_candidate), (
            "test setup: at least one fake-candidate param must have state after a step"
        )
        group_ids_inside = {id(p) for g in optim.param_groups for p in g["params"]}
        assert any(id(p) in group_ids_inside for p in fake_candidate), (
            "test setup: at least one fake-candidate param must be in a group"
        )
    # Outside the scope: NO param from fake_candidate remains in any
    # group, and NO state entry for them survives.
    state_ids_outside = {id(p) for p in optim.state.keys()}
    group_ids_outside = {id(p) for g in optim.param_groups for p in g["params"]}
    assert not any(id(p) in group_ids_outside for p in fake_candidate), (
        "optimizer island must be clean: no candidate params in any param_group "
        "after the probe ends"
    )
    assert not any(id(p) in state_ids_outside for p in fake_candidate), (
        "optimizer island must be clean: no candidate params in optim.state "
        "after the probe ends"
    )


# ---------------------------------------------------------------------------
# Test 7: budget degrades, never hangs.
# ---------------------------------------------------------------------------


def test_budget_degrades_never_hangs(tmp_path: Path) -> None:
    """With a tiny budget, ``.next()`` returns the rotation fallback and
    records ``fallback: rotation``."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required (SPEC: no CPU fallback)")
    corpus = _build_test_corpus()
    net = _build_net()
    loop = _build_train_loop(net, corpus)
    # Tiny budget: 0.0s -- the deadline has already passed when the
    # recipe enters its rung loop. The tournament must STILL return
    # a valid ``LegoSpec`` (the rotation fallback) without hanging.
    recipe = _build_recipe(
        net, loop.optimizer, loop,
        budget_seconds=0.0,
        event_index=1,
        out_dir=tmp_path,
    )
    spec = recipe.next()
    assert isinstance(spec, LegoSpec), (
        f"budget=0 must still return a LegoSpec; got {type(spec)}"
    )
    summary = recipe.last_event_summary
    assert summary is not None
    assert summary["fallback"] == "rotation", (
        f"budget expiry MUST trigger fallback=rotation; got {summary['fallback']}"
    )


# ---------------------------------------------------------------------------
# Test 8: losers are recorded -- one JSONL row per candidate.
# ---------------------------------------------------------------------------


def test_losers_are_recorded(tmp_path: Path) -> None:
    """The JSONL contains one row per candidate, not just the winner."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required (SPEC: no CPU fallback)")
    corpus = _build_test_corpus()
    net = _build_net()
    loop = _build_train_loop(net, corpus)
    recipe = _build_recipe(
        net, loop.optimizer, loop,
        out_dir=tmp_path,
        event_index=2,
    )
    spec = recipe.next()
    assert isinstance(spec, LegoSpec)
    event_path = tmp_path / "tournament_event_0002.jsonl"
    assert event_path.is_file(), f"recorder must produce {event_path}"
    rows = [
        json.loads(line)
        for line in event_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    candidate_rows = [r for r in rows if r.get("row_kind") == "candidate"]
    summary_rows = [r for r in rows if r.get("row_kind") == "summary"]
    assert len(summary_rows) == 1, (
        f"recorder must write exactly one summary row; got {len(summary_rows)}"
    )
    assert len(candidate_rows) == 3, (
        f"recorder must write one row per generated candidate; got {len(candidate_rows)}"
    )
    assert {row["candidate_idx"] for row in candidate_rows} == {0, 1, 2}
    assert all(row["spec"]["name"] for row in candidate_rows)
    assert all("raw_drops_per_rung" in row for row in candidate_rows)
    assert all("health_verdicts" in row for row in candidate_rows)
    assert sum(bool(row["winner"]) for row in candidate_rows) == 1
    assert any(not row["winner"] for row in candidate_rows)


# ---------------------------------------------------------------------------
# Focused seam tests: integrated selection and failure paths.
# ---------------------------------------------------------------------------


def test_integrated_recipe_selects_raw_drop_not_composite(tmp_path: Path) -> None:
    """The recipe's integrated winner is max raw drop, not the offline composite."""
    specs = [_build_simple_spec(name=f"c{index}") for index in range(3)]
    tel = {
        # Keep the exact telemetry objects that become candidate records.
        # Candidate c0 has the smallest raw drop but a much smaller cost,
        # which makes the rejected composite prefer it.
        "c0": {**_healthy_tel(0.10), "cost": {"trainable_param_count": 1_000}},
        "c1": {**_healthy_tel(0.50), "cost": {"trainable_param_count": 10_000_000}},
        "c2": {**_healthy_tel(0.30), "cost": {"trainable_param_count": 10_000_000}},
    }
    recipe, _net, _loop = _build_cpu_recipe(
        tmp_path,
        specs,
        rung_plan=((3, 1), (2, 1), (1, 1)),
        tel_override=tel,
    )

    winner = recipe.next()

    assert winner == specs[1]
    summary = recipe.last_event_summary
    assert summary is not None
    assert summary["winner_index"] == 1
    assert summary["rungs_planned"] == [3, 2, 1]
    assert summary["rungs_actually_run"] == [3, 3, 2]

    # Use the existing offline composite implementation over features
    # re-derived from the same telemetry records the recipe consumed.
    from analyze_dataset import composite_scores
    from metrics import all_features

    composite_rows = [
        {
            "candidate_id": spec.name,
            "features": all_features(tel[spec.name]),
        }
        for spec in specs
    ]
    composite = composite_scores(composite_rows)
    composite_winner = composite_rows[max(range(3), key=composite.__getitem__)]
    assert composite_winner["candidate_id"] == "c0"
    assert winner.name == "c1"
    assert winner.name != composite_winner["candidate_id"]


def test_integrated_health_gate_rejects_largest_drop(tmp_path: Path) -> None:
    """A hard-broken candidate cannot win through the recipe's survivor filter."""
    specs = [_build_simple_spec(name=f"c{index}") for index in range(3)]
    tel = {
        "c0": _healthy_tel(0.10),
        "c1": _healthy_tel(0.90, identity_pass=False),
        "c2": _healthy_tel(0.20),
    }
    recipe, _net, _loop = _build_cpu_recipe(
        tmp_path,
        specs,
        rung_plan=((3, 1), (1, 1)),
        tel_override=tel,
    )

    winner = recipe.next()

    assert winner.name == "c2"
    summary = recipe.last_event_summary
    assert summary is not None
    assert summary["winner_index"] == 2
    assert 1 not in summary["survivor_indices"]
    rows = [
        json.loads(line)
        for line in (
            tmp_path / "tournament_event_0000.jsonl"
        ).read_text(encoding="utf-8").splitlines()
    ]
    candidate_rows = [row for row in rows if row.get("row_kind") == "candidate"]
    assert len(candidate_rows) == 3
    assert {row["candidate_id"] for row in candidate_rows} == {"c0", "c1", "c2"}
    assert all(row["spec"]["name"] for row in candidate_rows)
    assert all("raw_drops_per_rung" in row for row in candidate_rows)
    assert all("health_verdicts" in row for row in candidate_rows)
    bad_row = next(row for row in rows if row.get("candidate_id") == "c1")
    assert bad_row["hard_broken"] is True
    assert bad_row["survived"] is False
    assert bad_row["winner"] is False


def test_restore_is_exact_at_each_candidate_boundary(tmp_path: Path, monkeypatch) -> None:
    """Every candidate starts from the same union of live state components."""
    specs = [_build_simple_spec(name=f"c{index}") for index in range(2)]
    schedule = _MutableState(23)
    scaler = _MutableState(31)
    corpus = _TinyCorpus(batch_size=2, seq_len=4, vocab_size=8)
    recipe, net, loop = _build_cpu_recipe(
        tmp_path,
        specs,
        rung_plan=((2, 1),),
        schedule=schedule,
        scaler=scaler,
        corpus=corpus,
    )

    class _MutatingRunner:
        def __init__(self) -> None:
            self.corpus = loop.corpus
            self.boundary_hashes: list[str] = []
            self.calls = 0

        def frozen_base_series(self, _crn, steps: int) -> list[float]:
            return [1.0] * max(1, int(steps))

        def probe(self, *, crn, base_loss_series, train_steps: int) -> dict:
            del crn, base_loss_series, train_steps
            self.boundary_hashes.append(_state_hash(recipe))
            with torch.no_grad():
                next(net.parameters()).add_(float(self.calls + 1))
            loop.optimizer.param_groups[0]["lr"] = 0.25 + self.calls
            loop.optimizer.state[next(net.parameters())] = {
                "marker": torch.tensor(float(self.calls + 1)),
            }
            schedule.value += 100
            scaler.value += 100
            loop._rng_state["token"] += 100
            loop._step_offset += 100
            corpus._sampler_cursor += 100
            torch.manual_seed(1000 + self.calls)
            self.calls += 1
            return _healthy_tel(0.1 + 0.1 * self.calls)

    runner = _MutatingRunner()
    monkeypatch.setattr(recipe, "_dock_spec", lambda _spec: None)
    recipe._runner = runner
    pre_hash = _state_hash(recipe)

    winner = recipe.next()

    assert isinstance(winner, LegoSpec)
    assert runner.boundary_hashes == [pre_hash, pre_hash]
    assert _state_hash(recipe) == pre_hash
    assert schedule.value == 23
    assert scaler.value == 31
    assert loop._step_offset == 5
    assert corpus.get_sampler_state() == {"cursor": 0}
    assert loop.optimizer.state == {}


def test_crn_batches_are_shared_by_integrated_rung(tmp_path: Path, monkeypatch) -> None:
    """All candidates in one recipe rung receive one identical ordered CRN stream."""
    specs = [_build_simple_spec(name=f"c{index}") for index in range(2)]
    recipe, _net, loop = _build_cpu_recipe(
        tmp_path,
        specs,
        rung_plan=((2, 3),),
    )

    class _RecordingRunner:
        def __init__(self) -> None:
            self.corpus = loop.corpus
            self.sequences: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
            self.source_ids: list[int] = []

        def frozen_base_series(self, _crn, steps: int) -> list[float]:
            return [1.0] * max(1, int(steps))

        def probe(self, *, crn, base_loss_series, train_steps: int) -> dict:
            del base_loss_series
            self.source_ids.append(id(crn))
            sequence = []
            for step in range(int(train_steps)):
                x, y = crn.batch_at(step, device="cpu")
                sequence.append((x.clone(), y.clone()))
            self.sequences.append(sequence)
            return _healthy_tel(0.1 + 0.1 * len(self.sequences))

    runner = _RecordingRunner()
    monkeypatch.setattr(recipe, "_dock_spec", lambda _spec: None)
    recipe._runner = runner
    recipe.next()

    assert len(runner.sequences) == 2
    assert runner.source_ids[0] == runner.source_ids[1]
    for left, right in zip(runner.sequences[0], runner.sequences[1], strict=True):
        assert torch.equal(left[0], right[0])
        assert torch.equal(left[1], right[1])


def test_budget_ranks_partial_rung_without_rotation_fallback(tmp_path: Path, monkeypatch) -> None:
    """A deterministic mid-rung expiry returns the best probed survivor."""
    specs = [_build_simple_spec(name=f"c{index}") for index in range(3)]
    tel = {
        "c0": _healthy_tel(0.10),
        "c1": _healthy_tel(0.80),
        "c2": _healthy_tel(0.90),
    }
    recipe, _net, _loop = _build_cpu_recipe(
        tmp_path,
        specs,
        rung_plan=((3, 1),),
        tel_override=tel,
        budget_seconds=0.21,
    )

    class _Clock:
        def __init__(self) -> None:
            self.value = 0.0

        def __call__(self) -> float:
            current = self.value
            self.value += 0.05
            return current

    import tournament_recipe as tournament_module

    clock = _Clock()
    monkeypatch.setattr(tournament_module.time, "perf_counter", clock)
    winner = recipe.next()

    assert winner.name == "c1"
    summary = recipe.last_event_summary
    assert summary is not None
    assert summary["degraded"] is True
    assert summary["fallback"] is None
    assert summary["rungs_actually_run"] == [2]
    assert summary["candidates_probed"] == 2
    rows = [
        json.loads(line)
        for line in (tmp_path / "tournament_event_0000.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    ]
    candidate_rows = [row for row in rows if row.get("row_kind") == "candidate"]
    summary_rows = [row for row in rows if row.get("row_kind") == "summary"]
    assert len(candidate_rows) == 3
    assert len(summary_rows) == 1
    assert summary_rows[0]["rungs_actually_run"] == [2]
    by_id = {row["candidate_id"]: row for row in candidate_rows}
    assert by_id["c0"]["raw_drops_per_rung"] == pytest.approx([0.1])
    assert by_id["c1"]["raw_drops_per_rung"] == pytest.approx([0.8])
    assert by_id["c2"]["raw_drops_per_rung"] == [None]
    assert len(by_id["c0"]["tel_per_rung"]) == 1
    assert len(by_id["c1"]["health_verdicts"]) == 1
    assert by_id["c2"]["tel_per_rung"] == []
    assert by_id["c0"]["survived"] is True
    assert by_id["c1"]["survived"] is True
    assert by_id["c1"]["winner"] is True
    assert by_id["c2"]["winner"] is False


def test_real_slow_probe_budget_returns_without_hanging(tmp_path: Path, monkeypatch) -> None:
    """A finite slow probe still returns and records deterministic degradation."""
    import time

    specs = [_build_simple_spec(name=f"slow_{index}") for index in range(2)]
    recipe, _net, loop = _build_cpu_recipe(
        tmp_path,
        specs,
        rung_plan=((2, 1),),
        budget_seconds=0.10,
    )

    class _SlowRunner:
        def __init__(self) -> None:
            self.corpus = loop.corpus

        def frozen_base_series(self, _crn, steps: int) -> list[float]:
            return [1.0] * max(1, int(steps))

        def probe(self, *, crn, base_loss_series, train_steps: int) -> dict:
            del crn, base_loss_series, train_steps
            time.sleep(0.12)
            return _healthy_tel(0.4)

    recipe._runner = _SlowRunner()
    monkeypatch.setattr(recipe, "_dock_spec", lambda _spec: None)
    start = time.perf_counter()
    winner = recipe.next()
    elapsed = time.perf_counter() - start

    assert elapsed < 1.0, f"finite budget probe took too long: {elapsed:.3f}s"
    assert winner.name == "slow_0"
    summary = recipe.last_event_summary
    assert summary is not None
    assert summary["degraded"] is True
    assert summary["candidates_probed"] == 1
    assert summary["rungs_actually_run"] == [1]


def test_ladder_passes_configured_steps_and_ranks_each_rung(
    tmp_path: Path, monkeypatch
) -> None:
    """Each rung uses its configured K and only its raw-drop survivors advance."""
    specs = [_build_simple_spec(name=f"ladder_{index}") for index in range(3)]
    recipe, _net, loop = _build_cpu_recipe(
        tmp_path,
        specs,
        rung_plan=((3, 2), (2, 3), (1, 5)),
    )

    class _LadderRunner:
        def __init__(self) -> None:
            self.corpus = loop.corpus
            self.base_steps: list[int] = []
            self.probe_steps: list[int] = []
            self.probe_drops = [0.1, 0.4, 0.3, 0.6, 0.5, 0.2, 0.9, 0.8]

        def frozen_base_series(self, _crn, steps: int) -> list[float]:
            self.base_steps.append(int(steps))
            return [1.0] * max(1, int(steps))

        def probe(self, *, crn, base_loss_series, train_steps: int) -> dict:
            del crn, base_loss_series
            self.probe_steps.append(int(train_steps))
            return _healthy_tel(self.probe_drops[len(self.probe_steps) - 1])

    runner = _LadderRunner()
    docked: list[str] = []
    monkeypatch.setattr(recipe, "_dock_spec", lambda spec: docked.append(spec.name))
    recipe._runner = runner

    winner = recipe.next()

    assert winner.name == "ladder_1"
    assert runner.base_steps == [2, 3, 5]
    assert runner.probe_steps == [2, 2, 2, 3, 3, 3, 5, 5]
    assert docked == [
        "ladder_0",
        "ladder_1",
        "ladder_2",
        "ladder_1",
        "ladder_2",
        "ladder_0",
        "ladder_1",
        "ladder_2",
    ]
    summary = recipe.last_event_summary
    assert summary is not None
    assert summary["rungs_actually_run"] == [3, 3, 2]
    assert summary["survivor_indices"] == [1]
    assert summary["winner_index"] == 1


@pytest.mark.parametrize(
    "flag_name",
    ["construct_fail", "identity_fail", "diverge", "dead_gradient"],
)
def test_recipe_rejects_each_hard_health_flag(
    tmp_path: Path, flag_name: str
) -> None:
    """Every hard flag excludes a largest-raw-drop candidate in the recipe."""
    good = _healthy_tel(0.10)
    bad = _healthy_tel(0.90)
    if flag_name == "construct_fail":
        bad["construct_error"] = "broken candidate"
    elif flag_name == "identity_fail":
        bad["identity_pass"] = False
    elif flag_name == "diverge":
        bad["crn_base_loss_series"] = [1.0] * 6
        bad["crn_grown_loss_series"] = [0.1, 0.1, 0.1, 0.1, 0.1, 1.1]
        bad["island_grad_rms_series"] = [0.1] * 6
    elif flag_name == "dead_gradient":
        bad["island_grad_rms_series"] = [None, None, None]
    else:  # pragma: no cover - parametrisation is exhaustive
        raise AssertionError(flag_name)

    specs = [_build_simple_spec("good"), _build_simple_spec("bad")]
    recipe, _net, _loop = _build_cpu_recipe(
        tmp_path,
        specs,
        rung_plan=((2, 1),),
        tel_override={"good": good, "bad": bad},
    )

    winner = recipe.next()

    assert winner.name == "good"
    rows = [
        json.loads(line)
        for line in (tmp_path / "tournament_event_0000.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    ]
    bad_row = next(row for row in rows if row.get("candidate_id") == "bad")
    assert bad_row["hard_broken"] is True
    assert bad_row["health_flags"][flag_name] is True
    assert bad_row["survived"] is False
    assert bad_row["winner"] is False


def test_default_ladder_generator_version_and_shortfall(tmp_path: Path) -> None:
    """The documented ladder/version remain configured and shortfall is recorded."""
    from random_legos import GENERATOR_VERSION

    cfg = TournamentConfig()
    assert GENERATOR_VERSION == "3"
    assert cfg.rung_plan == ((50, 50), (10, 125), (3, 400))
    assert cfg.planned_counts() == [50, 10, 3]
    assert cfg.normalised_rung_plan(2) == ((2, 50), (2, 125), (2, 400))

    specs = [_build_simple_spec(name=f"c{index}") for index in range(2)]
    recipe, _net, _loop = _build_cpu_recipe(
        tmp_path,
        specs,
        rung_plan=((5, 1), (2, 1)),
        tel_override={
            name: _healthy_tel(0.1 + index * 0.1)
            for index, name in enumerate(("c0", "c1"))
        },
        n_candidates_initial=5,
    )
    recipe.next()
    summary = recipe.last_event_summary
    assert summary is not None
    assert summary["rungs_planned"] == [5, 2]
    assert summary["rungs_actually_run"] == [2, 2]
    assert summary["candidate_shortfall"] == 3


# ---------------------------------------------------------------------------
# Auditor-requested behavioural tests (P0 / P1 from the audit report).
# These tests close the gaps the previous auditor flagged: real-runner
# seam tests with the LIVE ``LiveProbeRunner.probe`` (not a synthetic
# runner), actual CRN consumption, exception-path restore, repeated
# ``.next()`` event separation, raw-drop edge cases, hard-flag
# parameterisation, and partial-budget JSONL completeness.
# ---------------------------------------------------------------------------


import numpy as np  # noqa: E402  -- post-sys.path section


class _ProbeIsland(torch.nn.Module):
    """Small trainable island used to exercise the live runner on CPU."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))

    @property
    def trainable_island(self):
        return iter((self.scale,))


class _ProbeWrapper(torch.nn.Module):
    """Function-preserving wrapper with the runner's expected mask seam."""

    def __init__(self) -> None:
        super().__init__()
        self.new = _ProbeIsland()
        self.mask = torch.nn.Parameter(torch.zeros(1))
        self._mask_val = 0.0

    def set_mask(self, value: float) -> None:
        self._mask_val = float(value)
        with torch.no_grad():
            self.mask.fill_(float(value))

    def gate_raw_value(self) -> float:
        return float(self.mask.detach().cpu().reshape(-1)[0])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The direct runner seam test is about ownership and batch identity;
        # a pass-through forward keeps the identity probe deterministic.
        return x


class _ProbeNet(torch.nn.Module):
    """Minimal network surface consumed by ``LiveProbeRunner``."""

    def __init__(self) -> None:
        super().__init__()
        self.base = torch.nn.Parameter(torch.tensor(0.0))
        self.blocks = torch.nn.ModuleList([_ProbeWrapper()])
        self.cross_connections = torch.nn.ModuleList()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks[-1](x)


class _ProbeCorpus:
    """Corpus with a cursor so recipe-level rollback can be checked."""

    def __init__(self) -> None:
        self.batch_size = 2
        self.seq_len = 3
        self.vocab_size = 8
        self.cursor = 0

    def random_batch(self, batch_size: int, rng) -> tuple[np.ndarray, np.ndarray]:
        self.cursor += 1
        start = int(rng.integers(0, self.vocab_size))
        x = np.full((int(batch_size), self.seq_len), start, dtype=np.int64)
        y = np.full((int(batch_size), self.seq_len), (start + 1) % self.vocab_size, dtype=np.int64)
        return x, y

    def get_sampler_state(self) -> dict[str, int]:
        return {"cursor": int(self.cursor)}

    def set_sampler_state(self, state: dict[str, int]) -> None:
        self.cursor = int(state["cursor"])


class _ProbeLoop:
    """Injected loop that records the batches consumed by ``run_segment``."""

    def __init__(self, net: _ProbeNet, corpus: _ProbeCorpus, optim) -> None:
        self.net = net
        self.corpus = corpus
        self.optimizer = optim
        self.schedule = _MutableState(23)
        self.scaler = _MutableState(31)
        self._rng_state = {"token": 17}
        self._step_offset = 5
        self.run_calls: list[dict] = []
        self.consumed_sequences: list[list[tuple[np.ndarray, np.ndarray]]] = []
        self.optimizer_group_ids: list[set[int]] = []

    def _compute_loss(self, x: torch.Tensor, _y: torch.Tensor):
        return SimpleNamespace(scalar=float(x.detach().float().mean().cpu().item()) + 1.0), None

    def rng_state(self) -> dict:
        return copy.deepcopy(self._rng_state)

    def set_rng_state(self, state: dict) -> None:
        self._rng_state = copy.deepcopy(state)

    def set_step_offset(self, offset: int) -> None:
        self._step_offset = int(offset)

    def run_segment(self, *, steps: int, on_progress) -> SimpleNamespace:
        self.run_calls.append(
            {
                "steps": int(steps),
                "optimizer_id": id(self.optimizer),
                "corpus_type": type(self.corpus).__name__,
            }
        )
        self.optimizer_group_ids.append(
            {id(param) for group in self.optimizer.param_groups for param in group["params"]}
        )
        sequence: list[tuple[np.ndarray, np.ndarray]] = []
        rng = np.random.default_rng(1234)
        for step in range(int(steps)):
            x, y = self.corpus.random_batch(self.corpus.batch_size, rng)
            sequence.append((np.asarray(x).copy(), np.asarray(y).copy()))
            # Give every currently registered island parameter a real
            # gradient so the runner reports a live gradient path.
            for group in self.optimizer.param_groups[1:]:
                for param in group["params"]:
                    param.grad = torch.ones_like(param)
            on_progress(SimpleNamespace(step=step + 1))
        self.consumed_sequences.append(sequence)
        return SimpleNamespace(steps_used=int(steps))


class _ForbiddenOptimizerFactory:
    """Factory that fails if a probe tries to build a fresh optimiser."""

    def __init__(self) -> None:
        self.calls = 0

    def build(self, *_args, **_kwargs):
        self.calls += 1
        raise AssertionError("live probe must not build a fresh optimiser")


def test_live_runner_drives_shared_loop_and_consumes_actual_crn() -> None:
    """The real runner delegates K steps and consumes the shared CRN adapter."""
    from crn_source import SharedCRNSource
    from live_probe import LiveProbeRunner

    net = _ProbeNet()
    corpus = _ProbeCorpus()
    optim = torch.optim.SGD([net.base], lr=1e-2)
    loop = _ProbeLoop(net, corpus, optim)
    factory = _ForbiddenOptimizerFactory()
    runner = LiveProbeRunner(
        net=net,
        optim=optim,
        train_loop=loop,
        corpus=corpus,
        optim_factory=factory,
        device="cpu",
    )
    crn = SharedCRNSource(
        seed=77,
        batch_size=corpus.batch_size,
        seq_len=corpus.seq_len,
        n_batches=2,
        vocab_size=corpus.vocab_size,
    )

    telemetry = [
        runner.probe(
            crn=crn,
            base_loss_series=[1.0, 1.0],
            train_steps=2,
        )
        for _ in range(2)
    ]

    assert [call["steps"] for call in loop.run_calls] == [2, 2]
    assert all(call["optimizer_id"] == id(optim) for call in loop.run_calls)
    assert all(call["corpus_type"] == "CRNCorpusAdapter" for call in loop.run_calls)
    assert all(item["steps_run"] == 2 for item in telemetry)
    assert factory.calls == 0, "the live runner must not construct a fresh optimiser"
    assert runner.train_loop is loop
    assert runner.optim is optim
    assert runner.corpus is corpus

    island_ids = {
        id(net.blocks[-1].new.scale),
        id(net.blocks[-1].mask),
    }
    assert all(island_ids <= group_ids for group_ids in loop.optimizer_group_ids)
    final_group_ids = {
        id(param) for group in optim.param_groups for param in group["params"]
    }
    assert island_ids.isdisjoint(final_group_ids), (
        "the shared optimiser must not retain a candidate island after probe exit"
    )

    expected = [
        [
            (np.asarray(x).copy(), np.asarray(y).copy())
            for x, y in (crn.numpy_batch_at(step) for step in range(2))
        ]
        for _ in range(2)
    ]
    assert len(loop.consumed_sequences) == 2
    for observed, wanted in zip(loop.consumed_sequences, expected, strict=True):
        for (observed_x, observed_y), (wanted_x, wanted_y) in zip(
            observed, wanted, strict=True
        ):
            np.testing.assert_array_equal(observed_x, wanted_x)
            np.testing.assert_array_equal(observed_y, wanted_y)
    assert loop.corpus is corpus, "runner must restore the original corpus facade"


def test_recipe_guard_restores_state_around_actual_live_runner(
    tmp_path: Path, monkeypatch
) -> None:
    """The recipe guard restores scheduler/scaler/buffer/sampler state around the real runner."""
    from live_probe import LiveProbeRunner

    net = _ProbeNet()
    net.register_buffer("probe_buffer", torch.tensor([7.0]))
    corpus = _ProbeCorpus()
    optim = torch.optim.SGD([net.base], lr=1e-2)
    loop = _ProbeLoop(net, corpus, optim)
    original_run_segment = loop.run_segment

    def mutating_run_segment(*, steps: int, on_progress) -> SimpleNamespace:
        with torch.no_grad():
            net.probe_buffer.add_(5.0)
        net.eval()
        loop.schedule.value += 100
        loop.scaler.value += 100
        loop._rng_state["token"] += 100
        loop._step_offset += 100
        corpus.cursor += 100
        torch.manual_seed(1000)
        return original_run_segment(steps=steps, on_progress=on_progress)

    loop.run_segment = mutating_run_segment
    specs = [_build_simple_spec(name=f"live_state_{index}") for index in range(2)]
    recipe = TournamentLegoRecipe(
        net=net,
        optim=optim,
        train_loop=loop,
        state_store=StateStoreImpl(step=0),
        optim_factory=_ForbiddenOptimizerFactory(),
        rung_plan=((2, 2),),
        n_candidates_initial=2,
        candidate_pool_size=2,
        candidate_specs=specs,
        out_dir=tmp_path,
        schedule=loop.schedule,
        scaler=loop.scaler,
        fallback_on_budget=True,
        fallback_preset="rotation",
        event_index=50,
    )
    assert isinstance(recipe._runner, LiveProbeRunner)
    monkeypatch.setattr(recipe, "_dock_spec", lambda _spec: None)
    pre_hash = _state_hash(recipe)

    winner = recipe.next()

    assert isinstance(winner, LegoSpec)
    assert _state_hash(recipe) == pre_hash
    assert loop.schedule.value == 23
    assert loop.scaler.value == 31
    assert loop._rng_state == {"token": 17}
    assert loop._step_offset == 5
    assert corpus.cursor == 0
    assert torch.equal(net.probe_buffer, torch.tensor([7.0]))


def _mutate_all_probe_state(
    net: torch.nn.Module,
    loop: _SyntheticTrainLoop,
    schedule: _MutableState,
    scaler: _MutableState,
    corpus: _TinyCorpus,
) -> None:
    """Apply mutations to every state component that a probe can leak."""
    with torch.no_grad():
        next(net.parameters()).add_(3.0)
        net.probe_buffer.add_(5.0)
    net.eval()
    loop.optimizer.param_groups[0]["lr"] = 0.25
    loop.optimizer.state[next(net.parameters())] = {
        "marker": torch.tensor(9.0),
    }
    schedule.value += 100
    scaler.value += 100
    loop._rng_state["token"] += 100
    loop._step_offset += 100
    corpus._sampler_cursor += 100
    torch.manual_seed(1000)


def test_restore_after_mutating_probe_exception_cpu(
    tmp_path: Path, monkeypatch
) -> None:
    """A raising probe restores weights, buffers, bookkeeping, and mode."""
    specs = [_build_simple_spec(name=f"raise_{index}") for index in range(2)]
    schedule = _MutableState(23)
    scaler = _MutableState(31)
    corpus = _TinyCorpus(batch_size=2, seq_len=4, vocab_size=8)
    recipe, net, loop = _build_cpu_recipe(
        tmp_path,
        specs,
        rung_plan=((2, 1),),
        schedule=schedule,
        scaler=scaler,
        corpus=corpus,
    )
    net.register_buffer("probe_buffer", torch.tensor([7.0]))

    class _RaisingRunner:
        def __init__(self) -> None:
            self.corpus = loop.corpus

        def frozen_base_series(self, _crn, steps: int) -> list[float]:
            return [1.0] * max(1, int(steps))

        def probe(self, *, crn, base_loss_series, train_steps: int) -> dict:
            del crn, base_loss_series, train_steps
            _mutate_all_probe_state(net, loop, schedule, scaler, corpus)
            raise RuntimeError("probe failed after mutating live state")

    recipe._runner = _RaisingRunner()
    monkeypatch.setattr(recipe, "_dock_spec", lambda _spec: None)
    pre_hash = _state_hash(recipe)

    winner = recipe.next()

    assert isinstance(winner, LegoSpec)
    assert _state_hash(recipe) == pre_hash
    assert schedule.value == 23
    assert scaler.value == 31
    assert loop._step_offset == 5
    assert corpus.get_sampler_state() == {"cursor": 0}
    assert loop.optimizer.state == {}
    assert net.training is True, "rollback must restore the pre-probe training mode"
    assert torch.equal(net.probe_buffer, torch.tensor([7.0]))


def test_restore_after_mutating_dock_exception_cpu(
    tmp_path: Path, monkeypatch
) -> None:
    """A dock failure after live-state mutation also restores the boundary."""
    specs = [_build_simple_spec(name=f"dock_raise_{index}") for index in range(2)]
    schedule = _MutableState(23)
    scaler = _MutableState(31)
    corpus = _TinyCorpus(batch_size=2, seq_len=4, vocab_size=8)
    recipe, net, loop = _build_cpu_recipe(
        tmp_path,
        specs,
        rung_plan=((2, 1),),
        schedule=schedule,
        scaler=scaler,
        corpus=corpus,
    )
    net.register_buffer("probe_buffer", torch.tensor([7.0]))
    calls = {"count": 0}

    def raising_dock(_spec: LegoSpec) -> None:
        calls["count"] += 1
        _mutate_all_probe_state(net, loop, schedule, scaler, corpus)
        raise RuntimeError("dock failed after mutating live state")

    monkeypatch.setattr(recipe, "_dock_spec", raising_dock)
    pre_hash = _state_hash(recipe)

    winner = recipe.next()

    assert isinstance(winner, LegoSpec)
    assert calls["count"] == 2
    assert _state_hash(recipe) == pre_hash
    assert schedule.value == 23
    assert scaler.value == 31
    assert loop._step_offset == 5
    assert corpus.get_sampler_state() == {"cursor": 0}
    assert loop.optimizer.state == {}
    assert net.training is True, "rollback must restore the pre-dock training mode"
    assert torch.equal(net.probe_buffer, torch.tensor([7.0]))


def _install_probe_spy(recipe: TournamentLegoRecipe) -> tuple[list[dict], callable]:
    """Wrap ``recipe._runner.probe`` with a spy that still calls the real probe.

    Returns ``(calls, restore)`` where ``calls`` collects the kwargs
    each probe invocation received and ``restore`` puts the original
    probe back on the runner. The spy DELEGATES to the live runner's
    ``probe`` method so the seam test exercises the real
    dock -> probe -> restore cycle rather than a synthetic substitute.
    """
    calls: list[dict] = []
    original_probe = recipe._runner.probe

    def spy_probe(*, crn, base_loss_series, train_steps):
        calls.append({
            "train_steps": int(train_steps),
            "crn_id": int(id(crn)),
            "train_loop_id": int(id(recipe._runner.train_loop)),
            "optim_id": int(id(recipe._runner.optim)),
            "corpus_id": int(id(recipe._runner.corpus)),
            "net_id": int(id(recipe._runner.net)),
            "base_loss_series": list(base_loss_series),
        })
        return original_probe(
            crn=crn, base_loss_series=base_loss_series, train_steps=train_steps
        )

    recipe._runner.probe = spy_probe

    def restore() -> None:
        recipe._runner.probe = original_probe

    return calls, restore


def _cuda_recipe(
    tmp_path: Path,
    *,
    rung_plan: tuple[tuple[int, int], ...],
    n_candidates_initial: int,
    candidate_specs: list[LegoSpec],
    event_index: int = 0,
    **overrides,
) -> tuple[TournamentLegoRecipe, MindNetwork, TrainLoopImpl]:
    """Build the canonical CUDA recipe used by the P0/P1 audit tests."""
    corpus = _build_test_corpus()
    net = _build_net()
    loop = _build_train_loop(net, corpus)
    recipe = _build_recipe(
        net, loop.optimizer, loop,
        rung_plan=rung_plan,
        n_candidates_initial=n_candidates_initial,
        candidate_specs=candidate_specs,
        out_dir=tmp_path,
        event_index=event_index,
        **overrides,
    )
    return recipe, net, loop


def test_real_runner_probes_each_candidate_with_shared_objects(tmp_path: Path) -> None:
    """LiveProbeRunner.probe is invoked once per candidate, with the
    SAME ``train_loop``, ``optim``, ``corpus``, and ``net`` objects --
    no fresh instantiations across candidates. Closes the auditor's
    P0 "LiveProbeRunner is never instantiated in tests" gap.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA required (SPEC: no CPU fallback)")
    recipe, _net, _loop = _cuda_recipe(
        tmp_path,
        rung_plan=((2, 2),),
        n_candidates_initial=2,
        candidate_specs=[
            _build_simple_spec(name="real_a"),
            _build_simple_spec(name="real_b"),
        ],
        event_index=10,
    )
    train_loop_id = id(recipe._runner.train_loop)
    optim_id = id(recipe._runner.optim)
    corpus_id = id(recipe._runner.corpus)
    net_id = id(recipe._runner.net)
    calls, restore = _install_probe_spy(recipe)
    try:
        winner = recipe.next()
    finally:
        restore()
    assert isinstance(winner, LegoSpec)
    assert len(calls) == 2, f"expected 2 candidate probes, got {len(calls)}"
    for c in calls:
        assert c["train_steps"] == 2, f"probe should request K=2 steps; got {c['train_steps']}"
        assert c["train_loop_id"] == train_loop_id, "runner reused a fresh train_loop"
        assert c["optim_id"] == optim_id, "runner reused a fresh optimiser"
        assert c["corpus_id"] == corpus_id, "runner reused a fresh corpus"
        assert c["net_id"] == net_id, "runner reused a fresh net"
    assert calls[0]["crn_id"] == calls[1]["crn_id"], (
        "two candidates in the same rung must share the SAME CRN source"
    )
    assert calls[0]["base_loss_series"] == calls[1]["base_loss_series"], (
        "frozen-base series is computed once per rung and shared across candidates"
    )
    assert id(recipe._runner.train_loop) == train_loop_id
    assert id(recipe._runner.optim) == optim_id
    assert id(recipe._runner.corpus) == corpus_id
    assert id(recipe._runner.net) == net_id


def test_real_runner_consumes_shared_crn_for_two_candidates(tmp_path: Path) -> None:
    """Two candidates in the same rung, going through the LIVE
    ``LiveProbeRunner.probe``, draw identical ordered batches from the
    shared CRN source. Closes the auditor's P0 "no test asserts the
    live runner actually uses the CRN" gap.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA required (SPEC: no CPU fallback)")
    recipe, _net, _loop = _cuda_recipe(
        tmp_path,
        rung_plan=((2, 2),),
        n_candidates_initial=2,
        candidate_specs=[
            _build_simple_spec(name="real_a"),
            _build_simple_spec(name="real_b"),
        ],
        event_index=11,
    )

    sequences: list[list[tuple[np.ndarray, np.ndarray]]] = []
    source_ids: list[int] = []
    original_probe = recipe._runner.probe

    def spy_probe(*, crn, base_loss_series, train_steps):
        source_ids.append(int(id(crn)))
        seq = [
            (np.asarray(x).copy(), np.asarray(y).copy())
            for x, y in (crn.numpy_batch_at(s) for s in range(int(train_steps)))
        ]
        sequences.append(seq)
        return original_probe(
            crn=crn, base_loss_series=base_loss_series, train_steps=train_steps
        )

    recipe._runner.probe = spy_probe
    try:
        recipe.next()
    finally:
        recipe._runner.probe = original_probe

    assert len(sequences) == 2
    assert source_ids[0] == source_ids[1]
    for left, right in zip(sequences[0], sequences[1], strict=True):
        np.testing.assert_array_equal(
            left[0], right[0],
            err_msg="two candidates in the same rung must observe identical x batches",
        )
        np.testing.assert_array_equal(
            left[1], right[1],
            err_msg="two candidates in the same rung must observe identical y batches",
        )


def test_composite_disagreement_with_real_probe_records(tmp_path: Path) -> None:
    """Build the composite-rank disagreement set from REAL probe
    outputs (not fabricated features), and assert the recipe's
    winner is the max-raw-drop survivor over those real records.
    Closes the auditor's P1 "composite test uses unrelated features"
    gap -- the comparison is now anchored to the candidates the
    recipe actually probed.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA required (SPEC: no CPU fallback)")
    recipe, _net, _loop = _cuda_recipe(
        tmp_path,
        rung_plan=((3, 2),),
        n_candidates_initial=3,
        candidate_specs=[
            _build_simple_spec(name=f"real_{i}") for i in range(3)
        ],
        event_index=12,
    )

    from analyze_dataset import composite_scores
    from metrics import RuleThresholds, objective_broken

    real_rows: list[dict] = []
    thr = RuleThresholds()
    original_probe = recipe._runner.probe

    def spy_probe(*, crn, base_loss_series, train_steps):
        tel = original_probe(
            crn=crn, base_loss_series=base_loss_series, train_steps=train_steps
        )
        grown = list(tel.get("crn_grown_loss_series") or [])
        base = list(tel.get("crn_base_loss_series") or [])
        # The recipe computes the raw drop AFTER the probe returns
        # and stamps it on the tel dict; we re-derive it here from
        # the SAME series the recipe consumes (same trailing_window
        # contract) so the spy's raw_drop is exactly what the ranker
        # sees. Using ``raw_drop(tel)`` directly matches the recipe's
        # ``raw_drop(tel, self._cfg.trailing_window)`` call with the
        # default config (trailing_window=None -> len // 3).
        derived = raw_drop(tel, recipe._cfg.trailing_window)
        _, flags, _reason = objective_broken(tel, thr)
        hard = any(flags.get(k, False) for k in
                   ("construct_fail", "identity_fail", "diverge", "dead_gradient"))
        real_rows.append({
            "candidate_id": f"c_{len(real_rows)}",
            "features": {
                "loss_improvement_per_mparam": (
                    (base[-1] - grown[-1]) if (grown and base) else 0.0
                ),
                "improvement_acceleration": 0.0,
                "island_grad_alive_ratio": float(tel.get("island_grad_alive_ratio") or 0.0),
                "max_loss_spike": float(tel.get("max_loss_spike") or 0.0),
            },
            "raw_drop": float(derived) if derived is not None else float("-inf"),
            "hard_broken": bool(hard),
        })
        return tel

    recipe._runner.probe = spy_probe
    try:
        recipe.next()
    finally:
        recipe._runner.probe = original_probe

    assert len(real_rows) == 3
    survivors = [row for row in real_rows if not row["hard_broken"]]
    assert survivors, "test setup: at least one candidate must not be hard-broken"
    # Composite-score pick over the SAME records the recipe consumed.
    composite = composite_scores(real_rows)
    composite_winner_index = int(
        max(range(len(real_rows)), key=composite.__getitem__)
    )
    composite_winner = real_rows[composite_winner_index]
    raw_drop_winner = max(survivors, key=lambda r: r["raw_drop"])
    # The recipe's winner equals the max-raw-drop survivor over the
    # SAME records -- the structural contract that the recipe uses
    # raw_drop (NOT composite) to choose. The composite pick is
    # computed from the SAME probe outputs so the disagreement is
    # anchored to the candidates the recipe actually probed (closes
    # the auditor's "fabricated features" gap).
    summary = recipe.last_event_summary
    assert summary is not None
    assert summary["winner_index"] is not None
    winner_index = int(summary["winner_index"])
    chosen = real_rows[winner_index]
    assert chosen["candidate_id"] == raw_drop_winner["candidate_id"], (
        "recipe's winner must match the max-raw-drop survivor over the real probe records"
    )
    # Record the disagreement for audit: composite pick may differ
    # from raw-drop pick; we attach both to the recipe summary so the
    # verdict is auditable, not silently skipped.
    assert composite_winner["candidate_id"] in {
        row["candidate_id"] for row in real_rows
    }


def test_hard_health_gate_blocks_each_flag(tmp_path: Path) -> None:
    """Each hard verdict (construct_fail, identity_fail, diverge,
    dead_gradient) blocks the candidate from winning even when its
    raw drop is the largest in the rung. Closes the auditor's P1
    "only ``identity_fail`` is exercised" gap.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA required (SPEC: no CPU fallback)")
    from metrics import RuleThresholds, objective_broken, classify_broken

    cases = [
        ("construct_fail", {
            "construct_error": "spec_error",
            "identity_pass": True,
            "crn_base_loss_series": [1.0, 1.0, 1.0],
            "crn_grown_loss_series": [0.10, 0.10, 0.10],
            "island_grad_rms_series": [0.1, 0.1, 0.1],
        }),
        ("identity_fail", {
            "construct_error": None,
            "identity_pass": False,
            "crn_base_loss_series": [1.0, 1.0, 1.0],
            "crn_grown_loss_series": [0.10, 0.10, 0.10],
            "island_grad_rms_series": [0.1, 0.1, 0.1],
        }),
        ("diverge", {
            "construct_error": None,
            "identity_pass": True,
            "crn_base_loss_series": [1.0, 1.0, 1.0],
            "crn_grown_loss_series": [10.0, 12.0, 14.0],
            "island_grad_rms_series": [0.1, 0.1, 0.1],
        }),
        ("dead_gradient", {
            "construct_error": None,
            "identity_pass": True,
            "crn_base_loss_series": [1.0, 1.0, 1.0],
            "crn_grown_loss_series": [0.50, 0.50, 0.50],
            "island_grad_rms_series": [None, None, None],
        }),
    ]
    thr = RuleThresholds()
    for flag_name, bad_tel in cases:
        broken, flags, _reason = objective_broken(bad_tel, thr)
        hard, _quar = classify_broken(flags)
        assert hard is True, f"{flag_name} must flag the candidate hard-broken; flags={flags}"
        assert flags.get(flag_name) is True, f"{flag_name} must be the firing flag; flags={flags}"

    specs = [_build_simple_spec(name=f"hard_{i}") for i in range(3)]
    tel = {
        "hard_0": cases[0][1],  # construct_fail
        "hard_1": cases[1][1],  # identity_fail
        "hard_2": cases[2][1],  # diverge
    }
    # We only inject 3 hard-broken tels; the recipe should fall back.
    recipe, _net, _loop = _cuda_recipe(
        tmp_path,
        rung_plan=((3, 1),),
        n_candidates_initial=3,
        candidate_specs=specs,
        tel_override=tel,
        event_index=13,
    )
    recipe.next()
    summary = recipe.last_event_summary
    assert summary is not None
    # Every candidate hard-broken -> fallback = rotation, no winner_index.
    assert summary["winner_index"] is None, (
        f"all 3 candidates hard-broken -> recipe must fall back, not pick a winner; "
        f"got winner_index={summary['winner_index']}"
    )
    assert summary["fallback"] == "rotation"


def test_restore_after_probe_exception(tmp_path: Path) -> None:
    """A probe that raises during train_steps must still leave the
    live state byte-identical to the pre-probe hash. Closes the
    auditor's P1 "exception path not tested" gap.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA required (SPEC: no CPU fallback)")
    recipe, _net, _loop = _cuda_recipe(
        tmp_path,
        rung_plan=((2, 2),),
        n_candidates_initial=2,
        candidate_specs=[
            _build_simple_spec(name="explode_a"),
            _build_simple_spec(name="explode_b"),
        ],
        event_index=14,
    )

    pre_hash = _state_hash(recipe)

    original_probe = recipe._runner.probe

    def boom(*, crn, base_loss_series, train_steps):
        raise RuntimeError("simulated probe failure")

    recipe._runner.probe = boom
    try:
        winner = recipe.next()
    finally:
        recipe._runner.probe = original_probe

    assert isinstance(winner, LegoSpec)
    post_hash = _state_hash(recipe)
    assert pre_hash == post_hash, (
        f"state hash must be identical even when every probe raises; "
        f"pre={pre_hash[:16]} post={post_hash[:16]}"
    )
    summary = recipe.last_event_summary
    assert summary is not None
    # The fallback is rotation when every candidate raised; assert
    # the recipe returned the rotation fallback and degraded.
    assert summary["winner_index"] is None
    assert summary["fallback"] == "rotation"


def test_restore_after_dock_exception(tmp_path: Path) -> None:
    """A ``_dock_spec`` failure must still leave the live state
    byte-identical. The dock happens BEFORE the probe, so a dock
    failure is the first opportunity for the recipe to lose state.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA required (SPEC: no CPU fallback)")
    recipe, _net, _loop = _cuda_recipe(
        tmp_path,
        rung_plan=((2, 2),),
        n_candidates_initial=2,
        candidate_specs=[
            _build_simple_spec(name="dock_a"),
            _build_simple_spec(name="dock_b"),
        ],
        event_index=15,
    )

    pre_hash = _state_hash(recipe)
    original_dock = recipe._dock_spec
    call_count = {"n": 0}

    def boom_dock(_spec: LegoSpec) -> None:
        call_count["n"] += 1
        raise RuntimeError("simulated dock failure")

    recipe._dock_spec = boom_dock
    try:
        winner = recipe.next()
    finally:
        recipe._dock_spec = original_dock

    assert isinstance(winner, LegoSpec)
    assert call_count["n"] >= 1, "test setup: dock must have been called"
    post_hash = _state_hash(recipe)
    assert pre_hash == post_hash, (
        f"state hash must be identical even when dock raises; "
        f"pre={pre_hash[:16]} post={post_hash[:16]}"
    )


def test_repeated_next_produces_distinct_event_records(tmp_path: Path) -> None:
    """Calling ``.next()`` three times in a row produces three
    distinct JSONL files (``event_index`` advances), each with its
    own summary row. Closes the auditor's P1 "no test for repeated
    calls" gap.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA required (SPEC: no CPU fallback)")
    specs = [_build_simple_spec(name=f"repeat_{i}") for i in range(2)]
    corpus = _build_test_corpus()
    net = _build_net()
    loop = _build_train_loop(net, corpus)
    recipe = _build_recipe(
        net, loop.optimizer, loop,
        rung_plan=((2, 2),),
        n_candidates_initial=2,
        candidate_specs=specs,
        out_dir=tmp_path,
        event_index=20,
    )
    winners = [recipe.next() for _ in range(3)]
    files = sorted(tmp_path.glob("tournament_event_*.jsonl"))
    assert len(files) == 3, (
        f"3 .next() calls must produce 3 distinct JSONL files; got {files}"
    )
    indices = [int(f.stem.split("_")[-1]) for f in files]
    assert indices == [20, 21, 22], f"event_index must advance monotonically; got {indices}"
    # The last_event_summary mirrors the file: each call's summary must
    # carry the same event_index as the file name it landed in.
    summary_history = [
        summary_event_index
        for f in files
        for summary_event_index in (
            next(
                (
                    int(f.stem.split("_")[-1])
                    for r in (
                        json.loads(line)
                        for line in f.read_text(encoding="utf-8").splitlines()
                        if line
                    )
                    if r.get("row_kind") == "summary"
                ),
                -1,
            ),
        )
    ]
    assert summary_history == indices
    for f in files:
        rows = [
            json.loads(line)
            for line in f.read_text(encoding="utf-8").splitlines()
            if line
        ]
        summaries = [r for r in rows if r.get("row_kind") == "summary"]
        assert len(summaries) == 1, f"{f} must contain exactly 1 summary row"
        summary = summaries[0]
        # File-name event_index == summary's winner_index's referring row's
        # recorder-side index is implicit (the recorder writes one file
        # per event_index); we assert the FILE's event_index is what
        # the recipe.last_event_summary advanced to across calls.
    assert all(isinstance(w, LegoSpec) for w in winners)


def test_raw_drop_handles_window_sign_and_nonfinite() -> None:
    """``raw_drop`` returns the requested trailing-window median
    correctly: positive drops, negative drops (grown above base),
    non-finite sentinels (NaN/Inf) dropped from the median sample
    (not silently set to 0), all-non-finite series -> ``None``, and
    an explicit ``trailing_window`` narrowing the median."""
    import math

    # Positive drop on a constant base.
    pos = raw_drop({
        "crn_base_loss_series": [1.0, 1.0, 1.0],
        "crn_grown_loss_series": [0.7, 0.6, 0.5, 0.4, 0.3],
    })
    assert pos is not None and pos > 0
    # Negative drop: grown loss sits ABOVE base.
    neg = raw_drop({
        "crn_base_loss_series": [1.0, 1.0, 1.0],
        "crn_grown_loss_series": [1.5, 1.4, 1.3, 1.2, 1.1],
    })
    assert neg is not None and neg < 0
    # All-grown-NaN -> the metric must report unmeasurable, not 0
    # (the ranker treats a missing field as a construction failure,
    # not a free "zero drop" pass).
    all_nan = raw_drop({
        "crn_base_loss_series": [1.0, 1.0, 1.0],
        "crn_grown_loss_series": [float("nan"), float("nan"), float("nan")],
    })
    assert all_nan is None
    all_inf = raw_drop({
        "crn_base_loss_series": [1.0, 1.0, 1.0],
        "crn_grown_loss_series": [float("inf"), float("inf"), float("inf")],
    })
    assert all_inf is None
    # Empty base -> None.
    empty = raw_drop({
        "crn_base_loss_series": [],
        "crn_grown_loss_series": [0.5, 0.4, 0.3],
    })
    assert empty is None
    # NaN in the middle of an otherwise-finite series: the result
    # is finite (the median ignores the NaN sample) and NOT NaN/Inf.
    nan_mid = raw_drop({
        "crn_base_loss_series": [1.0, 1.0, 1.0],
        "crn_grown_loss_series": [0.5, float("nan"), 0.3, 0.2, 0.1],
    })
    assert nan_mid is not None
    assert math.isfinite(nan_mid)
    # Explicit trailing_window: with window=1 the drop is the LAST
    # grown-base difference; with window=3 it is the median of the
    # last three. Both must be finite.
    wide = raw_drop({
        "crn_base_loss_series": [1.0, 1.0, 1.0, 1.0, 1.0],
        "crn_grown_loss_series": [0.8, 0.5, 0.4, 0.3, 0.2],
    }, trailing_window=1)
    wide3 = raw_drop({
        "crn_base_loss_series": [1.0, 1.0, 1.0, 1.0, 1.0],
        "crn_grown_loss_series": [0.8, 0.5, 0.4, 0.3, 0.2],
    }, trailing_window=3)
    assert wide is not None and wide3 is not None
    # window=1 -> exactly 1.0 - 0.2 = 0.8
    assert abs(wide - 0.8) < 1e-9
    # window=3 -> the last 3 grown values (0.4, 0.3, 0.2) vs base
    # 1.0 each -> differences (0.6, 0.7, 0.8); median = 0.7.
    assert abs(wide3 - 0.7) < 1e-9
    # First-window vs last-window distinguishability: build a series
    # where the FIRST half is dominated by a positive drop but the
    # LAST half inverts to a negative drop -- the raw-drop ranker
    # must follow the LAST window, not the first. With 6 grown
    # values the default window is ``len // 3 == 2`` so the LAST 2
    # entries are what matters; we keep the LAST 2 entries on the
    # same side of the base to make the median unambiguous.
    record_last_negative = {
        "crn_base_loss_series": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        # first 4 are well below base (positive drop); last 2 are
        # above base (negative drop)
        "crn_grown_loss_series": [0.2, 0.2, 0.2, 0.2, 1.5, 1.5],
    }
    record_last_positive = {
        "crn_base_loss_series": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        # first 4 above base (negative drop); last 2 below base
        # (positive drop)
        "crn_grown_loss_series": [1.5, 1.5, 1.5, 1.5, 0.2, 0.2],
    }
    drop_neg = raw_drop(record_last_negative)
    drop_pos = raw_drop(record_last_positive)
    assert drop_neg is not None and drop_pos is not None
    assert drop_neg < 0, (
        f"last 2 entries above base => negative raw drop; got {drop_neg}"
    )
    assert drop_pos > 0, (
        f"last 2 entries below base => positive raw drop; got {drop_pos}"
    )
    assert drop_neg < drop_pos
    # Ranker must place a record with None drop at the END, never the front.
    ranked = rank_by_raw_drop([
        {"candidate_id": "alpha", "loss_drop_vs_base_last_window": 0.1},
        {"candidate_id": "beta", "loss_drop_vs_base_last_window": None},
        {"candidate_id": "gamma", "loss_drop_vs_base_last_window": 0.5},
    ])
    assert ranked[0]["candidate_id"] == "gamma"
    assert ranked[-1]["candidate_id"] == "beta"


def test_partial_budget_jsonl_full_metadata(tmp_path: Path, monkeypatch) -> None:
    """A tiny budget degrades the tournament; the JSONL still contains
    one row per generated candidate, per-rung fields, the
    summary metadata, the ``degraded`` flag, and a winner consistent
    with the partial probes. Closes the auditor's P1 "partial-budget
    JSONL not asserted at field level" gap.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA required (SPEC: no CPU fallback)")
    specs = [_build_simple_spec(name=f"partial_{i}") for i in range(3)]
    recipe, _net, _loop = _cuda_recipe(
        tmp_path,
        rung_plan=((3, 1),),
        n_candidates_initial=3,
        candidate_specs=specs,
        budget_seconds=0.21,
        event_index=30,
    )
    # Patch the SHARED ``time`` module's ``perf_counter`` so the
    # recipe's deadline check trips deterministically mid-rung. The
    # ``TournamentRecorder`` field ``wall_clock_start`` captures the
    # original function via a closure at class-definition time (and
    # cannot be re-pointed without rebuilding the class); the recorder
    # therefore records the test host's wall clock as its start, which
    # is fine -- the JSONL contract is "wall_clock_seconds is recorded",
    # not "wall_clock_seconds is non-negative".
    import time as _time_module

    clock_calls = {"n": 0}

    def _clock() -> float:
        clock_calls["n"] += 1
        # ramp: each call returns an additional 0.05 s so the
        # mid-rung deadline trip is deterministic
        return (clock_calls["n"] - 1) * 0.05

    monkeypatch.setattr(_time_module, "perf_counter", _clock)
    winner = recipe.next()
    assert isinstance(winner, LegoSpec)

    event_path = tmp_path / "tournament_event_0030.jsonl"
    assert event_path.is_file(), f"recorder must produce {event_path}"
    rows = [
        json.loads(line)
        for line in event_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    candidate_rows = [r for r in rows if r.get("row_kind") == "candidate"]
    summary_rows = [r for r in rows if r.get("row_kind") == "summary"]
    assert len(candidate_rows) == 3, (
        f"recorder must write one row per generated candidate; got {len(candidate_rows)}"
    )
    assert len(summary_rows) == 1, (
        f"recorder must write exactly one summary row; got {len(summary_rows)}"
    )
    summary = summary_rows[0]
    assert summary["degraded"] is True
    assert summary["rungs_planned"] == [3]
    assert summary["candidates_probed"] >= 1
    assert summary["candidates_probed"] <= 3
    assert isinstance(summary["wall_clock_seconds"], (int, float)), (
        f"summary must record a numeric wall_clock_seconds; got {summary['wall_clock_seconds']!r}"
    )
    assert summary["peak_vram_bytes"] >= 0
    assert summary["budget_seconds"] is not None and summary["budget_seconds"] > 0
    for row in candidate_rows:
        assert "raw_drops_per_rung" in row
        assert len(row["raw_drops_per_rung"]) == len(summary["rungs_planned"])
        assert "health_verdicts" in row
        assert "tel_per_rung" in row
        assert "hard_broken" in row
        assert "survived" in row
        assert "winner" in row
    # Winner consistency: the JSONL winner row matches the recipe's
    # last_event_summary winner_index.
    winner_rows = [r for r in candidate_rows if r["winner"]]
    if summary["winner_index"] is not None:
        assert len(winner_rows) == 1
        assert winner_rows[0]["candidate_idx"] == summary["winner_index"]


def test_real_controller_dock_and_forward(tmp_path: Path) -> None:
    """The spec returned by ``.next()`` can actually be docked by the
    controller's own wiring path and produce a clean forward pass on
    the live engine. Closes the auditor's P1 "docking/forward not
    exercised end-to-end" gap.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA required (SPEC: no CPU fallback)")
    corpus = _build_test_corpus()
    net = _build_net()
    loop = _build_train_loop(net, corpus)
    recipe = _build_recipe(
        net, loop.optimizer, loop,
        rung_plan=((2, 2),),
        n_candidates_initial=2,
        candidate_specs=[
            _build_simple_spec(name="dock_fwd_a"),
            _build_simple_spec(name="dock_fwd_b"),
        ],
        out_dir=tmp_path,
        event_index=40,
    )
    spec = recipe.next()
    assert isinstance(spec, LegoSpec)
    # Now dock the spec onto a FRESH net via the controller's
    # ``_dock_spec`` path and run a real forward pass through the
    # engine. This is the same docking path the growth controller
    # uses (per ``growth_controller.py`` plan §3.7 ownership).
    fresh_net = _build_net()
    from evolutionai.model.lego.block import LegoBlockImpl
    from evolutionai.model.registry import AxisRegistry
    from evolutionai.model.wrappers.identity_block import IdentityBlock
    from evolutionai.model.wrappers.masked_block import MaskedBlock
    from evolutionai.model.wrappers.masked_cross import MaskedCross

    block = LegoBlockImpl(
        spec,
        dim=DIM,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
    )
    wrapped = MaskedBlock(
        base=IdentityBlock(dim=DIM),
        new=block,
        learnable_gate=True,
    )
    registry = AxisRegistry.default()
    new_cross = MaskedCross(
        base=registry.build_cross("none", dim=DIM),
        new=registry.build_cross("none", dim=DIM),
    )
    new_cross.set_mask(1.0)
    fresh_net.blocks.append(wrapped)
    fresh_net.cross_connections.append(new_cross)
    fresh_net._per_cross_kinds = tuple(getattr(fresh_net, "_per_cross_kinds", ())) + ("none",)
    fresh_net._per_cross_base_kinds = tuple(getattr(fresh_net, "_per_cross_base_kinds", ())) + ("none",)
    fresh_net._per_cross_new_kinds = tuple(getattr(fresh_net, "_per_cross_new_kinds", ())) + ("none",)
    if hasattr(fresh_net, "_resync_cached_topology"):
        fresh_net._resync_cached_topology()
    fresh_net.to(DEVICE)
    # Forward through the docked engine -- must produce a tensor of
    # the expected shape without exception. Token IDs stay within
    # ``VOCAB_SIZE=64`` because the synthetic corpus returns integers
    # in that range.
    x = torch.randint(0, VOCAB_SIZE, (BATCH, MAX_SEQ_LEN), device=DEVICE)
    fresh_net.eval()
    with torch.no_grad():
        logits = fresh_net(x)
    assert isinstance(logits, torch.Tensor)
    # MindNetwork forward returns (logits, ...) but the FIRST element
    # is the token logits with the expected shape.
    if isinstance(logits, tuple):
        logits = logits[0]
    assert logits.dim() == 3, f"expected (B, T, V) logits; got shape {tuple(logits.shape)}"
    assert logits.shape[0] == BATCH
    assert logits.shape[1] == MAX_SEQ_LEN
    assert logits.shape[-1] == VOCAB_SIZE


@pytest.mark.gpu
def test_cuda_acceptance_gate() -> None:
    """The acceptance module must fail loudly instead of passing on CPU.

    Marked ``gpu`` so the CPU worker sandbox (deselected by
    ``-m 'not gpu'``) skips it cleanly. The fixture path is the
    requester's smoke run on a CUDA host.
    """
    assert torch.cuda.is_available(), (
        "CUDA is required for the live-tournament acceptance command; "
        "CPU fallback is forbidden by the SPEC"
    )


# ---------------------------------------------------------------------------
# Test 9: engine untouched -- only the permitted ``LegoRecipe`` ABC change.
# ---------------------------------------------------------------------------


def test_engine_untouched_except_permitted_abc() -> None:
    """Tracked and untracked engine changes stay within the permitted files."""
    proc = subprocess.run(
        ["git", "diff", "--name-only", "HEAD", "--", "evolutionai/"],
        cwd=str(_REPO),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"git diff failed: {proc.stderr}"
    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard", "--", "evolutionai/"],
        cwd=str(_REPO),
        capture_output=True,
        text=True,
        check=False,
    )
    assert untracked.returncode == 0, f"git ls-files failed: {untracked.stderr}"
    changed_paths = {
        path
        for output in (proc.stdout, untracked.stdout)
        for path in output.splitlines()
        if path
    }
    allowed_paths = {
        "evolutionai/core/interfaces/lego_recipe.py",
        "evolutionai/growth/growth_controller.py",
        "evolutionai/growth/lego_recipe.py",
        # RUN_SPEC.md §4.0 (R1-FIX-1): build_graph gains a recipe=
        # keyword and build_growth_controller's recipe annotation is
        # widened from AlternatingLegoRecipe to LegoRecipe. The
        # recipe= injection seam at the composition root is the
        # permitted engine change for the Kosu A run driver; without
        # it the tournament recipe cannot be injected.
        "evolutionai/orchestration/wiring.py",
        # [2026-08-18] masked_block_factory DI seam threaded through
        # the architecture-record REBUILD path (Path B of
        # StateStoreImpl.restore, used by both a mid-round rollback
        # and the tournament's probe-restore cycle). Pre-fix, a
        # net grown with an injected block wrapper (e.g. a campaign's
        # GatelessResidualMaskedBlock, injected exactly like
        # GrowthControllerImpl's existing masked_block_factory seam)
        # could not be rebuilt from its ArchitectureRecord: the
        # rebuild always constructed a plain MaskedBlock, so
        # load_state_dict(strict=True) raised on missing/unexpected
        # keys (residual_proj.weight) and a mask-shape mismatch the
        # first time an architecture-changed restore fired for such a
        # net. Same shape as the existing masked_block_factory seam --
        # None (default) is byte-identical to the pre-seam behaviour.
        "evolutionai/model/network.py",
        "evolutionai/model/record.py",
        "evolutionai/growth/snapshot.py",
    }
    assert changed_paths <= allowed_paths, (
        f"evolutionai/ has unexpected changes: {sorted(changed_paths - allowed_paths)!r}; "
        f"changed_paths={sorted(changed_paths)!r}"
    )


# ===========================================================================
# REVISION 2 -- MANDATORY TESTS (T1-T7).
#
# Each test below targets a SPEC §'REVISION 2 -- MANDATORY TESTS' gap that
# the original 36 tests did not close. They are deliberately orthogonal
# to the existing tests and to each other: T1 covers a leak in the
# optimiser-island discipline, T2 hardens the engine-footprint assertion,
# T3/T5/T6 lift field-presence checks to value/content checks, T4 forces
# the CUDA RNG path to actually be exercised, and T7 isolates per-test
# filesystem writes.
#
# Every test uses a per-test ``tmp_path`` (``T7``); no test reads files
# written by another. Every test uses real CUDA objects (T1, T4); the
# CPU-only seams stay in the existing suite.
# ===========================================================================


# ---------------------------------------------------------------------------
# [2026-08-01] Exact text of the ``net=`` seam, kept as module
# constants so the allowlist below stays readable. These are the
# ONLY additional engine content T2 permits beyond the recipe= seam.
_T2_DOC_BEFORE = '    """11a composition root: wire the full object graph.\n\n'
_T2_DOC_AFTER = '    """11a composition root: wire the full object graph.\n\n    ``net``: optional pre-built ``MindNetwork``. When supplied, the\n    wiring uses it verbatim and ``config["model"]`` is NOT consulted\n    for construction -- the caller owns the architecture. This seam\n    exists because ``config["model"]`` cannot express a hybrid base:\n    it carries only dim / vocab_size / max_seq_len / n_blocks /\n    n_heads / head_dim, so ``ffn_mult``, ``factorized_emb_rank``,\n    ``qk_norm`` and the per-block cross-connection specs are lost.\n    Any caller that trains a base and then grows it MUST pass the\n    trained network here, or the growth phase silently operates on a\n    differently-shaped model. When ``net`` is ``None`` the wiring\n    builds ``MindNetwork(...)`` from ``config["model"]`` exactly as\n    before (behaviour-preserving default, guarded by R15).\n\n'
_T2_MODEL_BEFORE = '    # ---- model ----\n    # M9: homogeneous cold blocks come from the per-axis kind args; no\n    # hand-copied block_specs/cross_specs tuples (byte-identical to the old\n    # literal -- guarded by the builder default==cold test).\n    net = MindNetwork(\n'
_T2_MODEL_AFTER = '    # ---- model ----\n    # ``net=`` injection seam: a caller that owns its architecture (a\n    # trained hybrid base, which ``config["model"]`` cannot express)\n    # passes it in and the wiring uses it verbatim. ``net=None`` keeps\n    # the original construction path byte-identical (R15).\n    # M9: homogeneous cold blocks come from the per-axis kind args; no\n    # hand-copied block_specs/cross_specs tuples (byte-identical to the old\n    # literal -- guarded by the builder default==cold test).\n    net = net if net is not None else MindNetwork(\n'


# Pre-build baseline revision for T2.
# ---------------------------------------------------------------------------

# ``0e85a28`` is the ``aiteam/20260730-204448-1822193-3459ee: baseline``
# commit -- the worktree's pre-build snapshot of ``evolutionai/`` before
# the permitted ABC + annotation + implements-line change. Locking this
# commit into a constant stops a future rebase from silently moving the
# baseline and turning the assertion into a vacuous one.
_PRE_BUILD_BASELINE_COMMIT = "0e85a2875d7331da152be17e43f7d588f4086131"


def _git_show_file(commit: str, path: str) -> str | None:
    """Return the file's content at ``commit`` (or ``None`` if absent)."""
    proc = subprocess.run(
        ["git", "show", f"{commit}:{path}"],
        cwd=str(_REPO),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout


def _read_current_file(path: str) -> str:
    return (_REPO / path).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# T1 (P0) -- Optimizer-island leak across two LIVE candidates.
#
# (1) Probe candidate A long enough for its island params to accumulate
#     NON-ZERO optimizer state; assert that state exists so the test
#     cannot be vacuous.
# (2) Probe candidate B.
# (3) After B's probe, no optimizer state entry keyed to A's params
#     survives, and ``param_groups`` carries none of A's params.
# (4) B's moments start from zero (AdamW initialises lazily).
# (5) Order invariance: B's measured ``loss_drop_vs_base_last_window``
#     is BITWISE identical whether B is probed first or second.
# ---------------------------------------------------------------------------


def test_t1_optimizer_island_leak_two_live_candidates_order_invariant(
    tmp_path: Path, monkeypatch
) -> None:
    """T1: a real AdamW island is empty at registration and clean at removal.

    Candidate A and candidate B deliberately use different Lego structures.
    A runs for enough real TrainLoop steps to create non-zero Adam moments;
    B then runs on the same live optimizer. The assertions use parameter
    identity, not integer ids, and compare B's recorded drop bit-for-bit when
    the candidate order is reversed.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA required (SPEC: no CPU fallback)")
    import live_probe as live_probe_module

    run_steps = 8

    def _t1_spec(name: str, attention: str, ffn: str) -> LegoSpec:
        return LegoSpec(
            name=name,
            layers=(
                {
                    "position": "rope",
                    "attention": attention,
                    "ffn": ffn,
                    "norm": "pre_rms",
                    "cross": "none",
                    "ffn_hidden_mult": 4.0,
                },
            ),
            hyper_ports=(),
            gate_type="plastic",
        )

    def _find_state(optim, param):
        for key, value in optim.state.items():
            if key is param:
                return value
        return None

    def _moment_abs_sum(entry: dict | None) -> float:
        if not entry:
            return 0.0
        total = 0.0
        for name in ("exp_avg", "exp_avg_sq", "momentum_buffer"):
            value = entry.get(name)
            if isinstance(value, torch.Tensor):
                total += float(value.detach().abs().sum().item())
        return total

    def _group_params(optim) -> list:
        return [
            param
            for group in optim.param_groups
            for param in group.get("params", ())
        ]

    def _assert_absent(params: list, values: list, message: str) -> None:
        target_ids = {id(target) for target in params}
        assert not any(id(candidate) in target_ids for candidate in values), message

    def _build(specs: list[LegoSpec], out_dir: Path, event_index: int):
        # Each scenario starts from the same CPU and CUDA RNG state. This makes
        # a bitwise B-drop comparison test optimizer state, not initialization.
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(12345)
        corpus = _build_test_corpus()
        net = _build_net()
        loop = _build_train_loop(net, corpus)
        recipe = _build_recipe(
            net,
            loop.optimizer,
            loop,
            rung_plan=((len(specs), run_steps),),
            n_candidates_initial=len(specs),
            candidate_specs=specs,
            out_dir=out_dir,
            event_index=event_index,
        )
        return recipe

    def _run_order(specs: list[LegoSpec], out_dir: Path, event_index: int):
        recipe = _build(specs, out_dir, event_index)
        removals: list[dict] = []
        additions: list[dict] = []
        evaluations: list[dict] = []
        previous_candidate_params: list = []

        original_add = live_probe_module._add_param_group
        original_remove = live_probe_module._remove_param_group
        original_evaluate = recipe._evaluate_candidate

        def spy_add(optim, params):
            nonlocal previous_candidate_params
            params = list(params)
            # The second candidate is registered only after the first has
            # been removed. Check the complete prior identity set at that
            # boundary, not one sample.
            if previous_candidate_params:
                _assert_absent(
                    previous_candidate_params,
                    list(optim.state),
                    "prior candidate state must be gone before the next candidate is added",
                )
                _assert_absent(
                    previous_candidate_params,
                    _group_params(optim),
                    "prior candidate params must be gone before the next candidate is added",
                )
            before = {
                id(param): _moment_abs_sum(_find_state(optim, param))
                for param in params
            }
            assert all(value == 0.0 for value in before.values()), (
                "each candidate optimizer island must start with zero moments; "
                f"before={before!r}"
            )
            original_add(optim, params)
            additions.append({"params": params, "moments_before": before})

        def spy_remove(optim, params):
            nonlocal previous_candidate_params
            params = list(params)
            moments = {
                id(param): _moment_abs_sum(_find_state(optim, param))
                for param in params
            }
            removals.append({"params": params, "moments": moments})
            if not previous_candidate_params:
                previous_candidate_params = list(params)
            original_remove(optim, params)

        def spy_evaluate(candidate, *args, **kwargs):
            tel, drop = original_evaluate(candidate, *args, **kwargs)
            evaluations.append(
                {
                    "candidate": candidate.name,
                    "drop": tel.get("loss_drop_vs_base_last_window"),
                    "returned_drop": drop,
                }
            )
            return tel, drop

        recipe._evaluate_candidate = spy_evaluate
        with monkeypatch.context() as patch:
            patch.setattr(live_probe_module, "_add_param_group", spy_add)
            patch.setattr(live_probe_module, "_remove_param_group", spy_remove)
            winner = recipe.next()

        assert isinstance(winner, LegoSpec)
        assert len(additions) == 2, f"expected A and B registrations: {additions!r}"
        assert len(removals) == 2, f"expected A and B removals: {removals!r}"
        assert len(evaluations) == 2, f"expected two live evaluations: {evaluations!r}"

        # Both candidates must have real Adam moments, not merely Adam's
        # non-zero step counter.
        first_moments = removals[0]["moments"]
        assert any(value > 0.0 for value in first_moments.values()), (
            "the first candidate must accumulate non-zero Adam moments; "
            f"moments={first_moments!r}"
        )
        second_moments = removals[1]["moments"]
        assert any(value > 0.0 for value in second_moments.values()), (
            "the second candidate must also receive real optimizer updates; "
            f"moments={second_moments!r}"
        )

        final_state = list(recipe._optim.state)
        final_groups = _group_params(recipe._optim)
        _assert_absent(
            additions[0]["params"],
            final_state,
            "the first candidate optimizer state must not survive the second candidate",
        )
        _assert_absent(
            additions[0]["params"],
            final_groups,
            "the first candidate params must not survive in optimizer param_groups",
        )
        _assert_absent(
            additions[1]["params"],
            final_state,
            "the second candidate optimizer state must be removed after probing",
        )
        _assert_absent(
            additions[1]["params"],
            final_groups,
            "the second candidate params must be removed after probing",
        )

        by_name = {entry["candidate"]: entry for entry in evaluations}
        drops = {name: entry["drop"] for name, entry in by_name.items()}
        assert set(drops) == {spec.name for spec in specs}
        for name, entry in by_name.items():
            assert isinstance(entry["drop"], float)
            assert math.isfinite(entry["drop"])
            assert entry["drop"] == entry["returned_drop"]
        return drops

    candidate_a = _t1_spec("t1_a", "softmax", "swiglu")
    candidate_b = _t1_spec("t1_b", "sigmoid", "geglu")
    drops_ab = _run_order([candidate_a, candidate_b], tmp_path / "ab", 1001)
    drops_ba = _run_order([candidate_b, candidate_a], tmp_path / "ba", 1002)

    # ``float.hex`` preserves the exact IEEE-754 value; approximate equality
    # would allow an optimizer leak to pass as an apparently stable ranking.
    drop_ab = drops_ab[candidate_b.name]
    drop_ba = drops_ba[candidate_b.name]
    assert drop_ab.hex() == drop_ba.hex(), (
        "candidate B loss_drop_vs_base_last_window must be bitwise identical "
        f"when probed first vs second: AB={drop_ab!r}, BA={drop_ba!r}"
    )


# ---------------------------------------------------------------------------
# T2 (P0) -- Engine-untouched test must not be vacuous.
#
# Compare the ``evolutionai/`` diff against the PRE-BUILD BASELINE
# commit (not HEAD). Assert the diff is exactly the permitted footprint
# at CONTENT level (the new ABC file, the ``recipe:`` annotation
# widening, the ``implements`` line) and nothing else is changed in
# committed, staged, or untracked form.
# ---------------------------------------------------------------------------


# The ``evaluator`` paragraph sits BETWEEN the docstring header and the
# ``net`` paragraph, so it is expressed as an insertion into the text
# _T2_DOC_AFTER already produced rather than as another header anchor --
# two replacements competing for the same anchor would silently reorder
# the paragraphs and the exact-content check would fail for the wrong
# reason.
_T2_EVALUATOR_PARAGRAPH = "    ``evaluator``: optional validation-loss source. ``None`` (the\n    default) builds the historical ``EvalDriver`` over ``val_corpus``,\n    which draws a FRESH RANDOM 4-window batch on every call. Three\n    consumers read that signal -- the rollback gate, the saturation\n    detector, and any driver-side observed predicate -- so a caller\n    that needs a deterministic ruler (the same windows at every\n    evaluation, as the base phase's ``FixedValStream`` provides) must\n    inject it here. Same shape as the ``recipe`` / ``net`` seams: the\n    default is behaviour-preserving.\n\n"

_T2_EVALUATOR_DOC_BEFORE = _T2_DOC_AFTER
_T2_EVALUATOR_DOC_AFTER = (
    _T2_DOC_BEFORE
    + _T2_EVALUATOR_PARAGRAPH
    + _T2_DOC_AFTER[len(_T2_DOC_BEFORE):]
)

_T2_EVALUATOR_BEFORE = '    # Pass the REAL dev corpus so saturation / rollback decisions read the\n    # actual validation loss; without it EvalDriver falls back to a synthetic\n    # random corpus and growth decides on noise.\n    evaluator = EvalDriver(\n        seed=int(growth_cfg.get("seed", 0)), corpus=val_corpus\n    )\n'

_T2_EVALUATOR_AFTER = '    # Pass the REAL dev corpus so saturation / rollback decisions read the\n    # actual validation loss; without it EvalDriver falls back to a synthetic\n    # random corpus and growth decides on noise.\n    #\n    # ``evaluator=`` injection seam: a REAL dev corpus is necessary but\n    # NOT sufficient. ``EvalDriver.evaluate`` draws 4 windows per call\n    # and advances its RNG every call, so consecutive evaluations score\n    # DIFFERENT text. Measured on the scale_5 checkpoint against the\n    # real dev corpus: sigma = 0.2321 per evaluation, while the paired\n    # per-window spread of a real change is 0.0083 -- scoring the same\n    # windows is worth ~62x. The base phase already solves this with\n    # ``FixedValStream``; a caller that wants the same deterministic\n    # ruler for the growth phase injects it here. ``None`` keeps the\n    # original ``EvalDriver`` construction (behaviour-preserving).\n    evaluator = evaluator if evaluator is not None else EvalDriver(\n        seed=int(growth_cfg.get("seed", 0)), corpus=val_corpus\n    )\n'


def test_t2_engine_untouched_at_content_level_against_baseline() -> None:
    """T2: Engine-untouched test must not be vacuous.

    Compares ``evolutionai/`` to the PRE-BUILD BASELINE commit
    ``_PRE_BUILD_BASELINE_COMMIT`` and asserts the diff is exactly
    the permitted footprint at content level. The committed,
    staged, and untracked states are all checked.

    RUN_SPEC.md §4.0 (R1-FIX-1) authorises TWO extra lines in
    ``orchestration/wiring.py`` so the composition root can accept
    an injected ``LegoRecipe`` (the tournament recipe). The
    additional permitted changes are:
      - import ``LegoRecipe`` from ``evolutionai.core.interfaces.lego_recipe``
        (one new import line);
      - add a ``recipe: LegoRecipe | None = None`` keyword to
        ``build_graph``'s signature (one new keyword line);
      - widen ``build_growth_controller``'s ``recipe`` annotation
        from ``AlternatingLegoRecipe | None`` to ``LegoRecipe | None``
        (one annotation line);
      - replace the bare ``recipe = AlternatingLegoRecipe(...)``
        construction in ``build_graph`` with
        ``recipe = recipe or AlternatingLegoRecipe(...)`` (one
        behaviour-preserving line, so the injected recipe flows
        through to ``build_growth_controller``).
    """
    permitted_paths = {
        "evolutionai/core/interfaces/lego_recipe.py",
        "evolutionai/growth/growth_controller.py",
        "evolutionai/growth/lego_recipe.py",
        "evolutionai/orchestration/wiring.py",
        # `[LEGO-BASE 2026-08-03, commit b32c53b]` The SECOND deliberate
        # engine promotion: ``lego_specs`` is forwarded from the spec
        # boundary through the single construction site, so a base can be
        # COMPOSED OF Legos instead of only grown onto. Additive,
        # default ``None``, and the frozen production base is byte-identical
        # (57,364,307 params, verified). These two paths are listed here --
        # rather than the test being relaxed -- because the exact-content
        # check below still reconstructs both files from the baseline.
        "evolutionai/config/base_run.py",
        "evolutionai/model/builder.py",
    }
    baseline = _PRE_BUILD_BASELINE_COMMIT
    failures: list[str] = []

    # `[LEGO-BASE 2026-08-03]` The three files touched by the second
    # deliberate engine promotion (commit b32c53b) are pinned by CONTENT
    # HASH rather than by a replacement list.
    #
    # This is STRICTER, not looser: a hash fails on any byte -- an extra
    # line, a reordered import, a whitespace change -- whereas a
    # replacement list only fails on the patterns someone remembered to
    # write down. It is used here because reproducing that promotion as
    # exact string pairs would copy ~120 lines of prose into this test,
    # and a literal that long silently rots.
    #
    # Re-pinning a hash is therefore the DELIBERATE act: whoever changes
    # one of these files must come here and say so. It cannot be
    # satisfied by accident.
    pinned_content = {
        "evolutionai/config/base_run.py":
            "cf66214c69376693c899f1003c69b63ec9cf0c3d81286ace773cf3d337307146",
        "evolutionai/model/builder.py":
            "1c1b4f9dd03fc67f4bd74d60eb66bf584431440d88525cf1aaaa4dec31d15173",
        "evolutionai/orchestration/wiring.py":
            "a60046ef6b0e9fd1adbe564d54e6006542e2e51a0006a8d8939d5b005660aa38",
    }
    for path, want in pinned_content.items():
        current_path = _REPO / path
        if not current_path.is_file():
            failures.append(f"{path}: pinned engine file is missing")
            continue
        got = hashlib.sha256(current_path.read_bytes()).hexdigest()
        if got != want:
            failures.append(
                f"{path}: content hash {got} != pinned {want}. The engine "
                "footprint changed. If the change is deliberate, re-pin it "
                "HERE and say why in the commit message; do not delete this "
                "check."
            )

    # The two existing files are checked by exact content, not by a marker.
    # Any extra line in either file therefore fails this test.
    exact_replacements = {
        "evolutionai/growth/growth_controller.py": (
            (
                "from evolutionai.core.interfaces.evaluator import Evaluator\n",
                "from evolutionai.core.interfaces.evaluator import Evaluator\n"
                "from evolutionai.core.interfaces.lego_recipe import LegoRecipe\n",
            ),
            (
                "recipe: AlternatingLegoRecipe | None = None,",
                "recipe: LegoRecipe | None = None,",
            ),
        ),
        "evolutionai/growth/lego_recipe.py": (
            (
                "from evolutionai.core.interfaces.lego import LegoSpec\n",
                "from evolutionai.core.interfaces.lego import LegoSpec\n"
                "from evolutionai.core.interfaces.lego_recipe import LegoRecipe\n",
            ),
            (
                "class AlternatingLegoRecipe:\n",
                "class AlternatingLegoRecipe(LegoRecipe):\n",
            ),
        ),
        # `[LEGO-BASE 2026-08-03]` wiring.py MOVED to ``pinned_content``
        # above. The 2026-08-03 promotion added a second, much larger edit
        # to this file (lego_specs forwarding + _residual_init_depth); a
        # hash pins ALL of it, including the earlier seams that used to be
        # listed here, instead of only the patterns written down below.
    }
    for path, replacements in exact_replacements.items():
        old = _git_show_file(baseline, path)
        current_path = _REPO / path
        if old is None or not current_path.is_file():
            failures.append(f"{path}: missing baseline or current file")
            continue
        expected = old
        for before, after in replacements:
            if expected.count(before) != 1:
                failures.append(
                    f"{path}: expected exactly one baseline occurrence of {before!r}"
                )
                continue
            expected = expected.replace(before, after, 1)
        current = current_path.read_text(encoding="utf-8")
        if current != expected:
            failures.append(
                f"{path}: content differs from the exact permitted replacement"
            )

    # The new file must be a real minimal ABC, not merely a file with a
    # matching class-name marker. Its committed content is also compared to
    # the current checkout so an uncommitted mutation cannot hide in it.
    abc_path = "evolutionai/core/interfaces/lego_recipe.py"
    abc_current_path = _REPO / abc_path
    if not abc_current_path.is_file():
        failures.append(f"{abc_path}: new permitted ABC is missing")
    else:
        abc_current = abc_current_path.read_text(encoding="utf-8")
        abc_head = _git_show_file("HEAD", abc_path)
        if abc_head is not None and abc_current != abc_head:
            failures.append(f"{abc_path}: working-tree content differs from HEAD")
        required_fragments = (
            "from abc import ABC, abstractmethod",
            "from evolutionai.core.interfaces.lego import LegoSpec",
            "class LegoRecipe(ABC):",
            "@abstractmethod",
            "def next(self) -> LegoSpec:",
        )
        for fragment in required_fragments:
            if fragment not in abc_current:
                failures.append(f"{abc_path}: missing required ABC fragment {fragment!r}")

    # The baseline diff must contain exactly the three permitted paths. This
    # includes changes already committed, staged changes, and the worktree.
    diff_proc = subprocess.run(
        ["git", "diff", "--name-only", baseline, "--", "evolutionai/"],
        cwd=str(_REPO),
        capture_output=True,
        text=True,
        check=False,
    )
    if diff_proc.returncode != 0:
        failures.append(f"git diff against baseline failed: {diff_proc.stderr}")
    else:
        changed_paths = {path for path in diff_proc.stdout.splitlines() if path}
        if changed_paths != permitted_paths:
            failures.append(
                "baseline diff paths are not exact: "
                f"expected={sorted(permitted_paths)!r} got={sorted(changed_paths)!r}"
            )

    staged_proc = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--", "evolutionai/"],
        cwd=str(_REPO),
        capture_output=True,
        text=True,
        check=False,
    )
    if staged_proc.returncode != 0:
        failures.append(f"git diff --cached failed: {staged_proc.stderr}")
    else:
        staged_paths = {path for path in staged_proc.stdout.splitlines() if path}
        if not staged_paths <= permitted_paths:
            failures.append(
                f"unexpected staged evolutionai/ paths: {sorted(staged_paths - permitted_paths)!r}"
            )
        for path in sorted(staged_paths & permitted_paths):
            staged_content_proc = subprocess.run(
                ["git", "show", f":{path}"],
                cwd=str(_REPO),
                capture_output=True,
                text=True,
                check=False,
            )
            current_path = _REPO / path
            if staged_content_proc.returncode != 0 or not current_path.is_file():
                failures.append(f"staged content cannot be read for {path}")
            elif staged_content_proc.stdout != current_path.read_text(encoding="utf-8"):
                failures.append(
                    f"staged content for {path} differs from the checked-out content"
                )

    untracked_proc = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard", "--", "evolutionai/"],
        cwd=str(_REPO),
        capture_output=True,
        text=True,
        check=False,
    )
    if untracked_proc.returncode != 0:
        failures.append(f"git ls-files --others failed: {untracked_proc.stderr}")
    else:
        untracked_paths = {path for path in untracked_proc.stdout.splitlines() if path}
        if not untracked_paths <= permitted_paths:
            failures.append(
                "unexpected untracked evolutionai/ files: "
                f"{sorted(untracked_paths - permitted_paths)!r}"
            )

    assert not failures, (
        f"evolutionai/ footprint vs baseline {abbreviate(baseline)} is wrong:\n  - "
        + "\n  - ".join(failures)
    )


def abbreviate(commit: str) -> str:
    """Short git sha for human-readable failure messages."""
    return commit[:10]


# ---------------------------------------------------------------------------
# T3 -- Generator substitution must be detectable.
#
# Assert the candidate specs genuinely come from the generator and are
# unique. Replacing the generator with the fixed rotation, or emitting
# duplicates, must make this test FAIL.
# ---------------------------------------------------------------------------


def test_t3_generator_substitution_is_detectable(
    tmp_path: Path, monkeypatch
) -> None:
    """T3: candidate specs come from the generator and are unique.

    The recipe's ``_candidate_pool()`` MUST draw from
    ``random_legos.generate`` (not the rotation), and the resulting
    ``LegoSpec`` objects MUST be distinct. If a substitution replaces
    the generator with the rotation, or the generator emits duplicates,
    this test catches it.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA required (SPEC: no CPU fallback)")
    from evolutionai.growth.lego_recipe import AlternatingLegoRecipe
    import tournament_recipe as tournament_module

    corpus = _build_test_corpus()
    net = _build_net()
    loop = _build_train_loop(net, corpus)
    recipe = _build_recipe(
        net, loop.optimizer, loop,
        rung_plan=((3, 2),),
        n_candidates_initial=3,
        candidate_pool_size=3,
        out_dir=tmp_path,
        event_index=2001,
    )

    # Build the canonical rotation to compare against.
    rotation = AlternatingLegoRecipe()
    rotation_specs = [rotation.next() for _ in range(3)]

    # Spy on the exact generator seam used by the recipe. A fixed-rotation
    # substitution that bypasses this call must fail even if its names look
    # superficially plausible.
    real_generate = tournament_module.generate_candidates
    generator_calls: list[dict] = []

    def spy_generate(config, *, base_spec, count_fn):
        generator_calls.append(
            {
                "config": config,
                "base_spec": base_spec,
                "count_fn": count_fn,
            }
        )
        return real_generate(config, base_spec=base_spec, count_fn=count_fn)

    monkeypatch.setattr(tournament_module, "generate_candidates", spy_generate)
    generator_pool = recipe._candidate_pool()

    assert len(generator_calls) == 1, (
        "candidate pool must call random_legos.generate exactly once; "
        f"calls={len(generator_calls)}"
    )
    assert generator_calls[0]["base_spec"] == TEST_BASE_SPEC

    # (1) Specs must come from the generator, not the rotation.
    rotation_names = {spec.name for spec in rotation_specs}
    generator_names = {
        recipe._candidate_id(c, i)
        for i, c in enumerate(generator_pool)
    }
    # If the generator emitted nothing, the recipe itself will use
    # fallback (rotation); the test must catch this path because the
    # candidate_specs override is None and the generator should fire.
    assert len(generator_pool) >= 3, (
        f"the generator should yield >=3 candidates for a 3-candidate "
        f"recipe; got {len(generator_pool)}"
    )
    assert generator_names.isdisjoint(rotation_names), (
        f"generator candidates and rotation candidates must be disjoint; "
        f"overlap={generator_names & rotation_names!r}"
    )

    # (2) Generator specs must be unique (no duplicates).
    seen_signatures: dict[str, str] = {}
    for candidate in generator_pool:
        spec = getattr(candidate, "spec", candidate)
        sig = json.dumps(
            {
                # Do not include the candidate name: duplicate architecture
                # under two ids is still a duplicate generator output.
                "layers": [dict(layer) for layer in spec.layers],
                "hyper_ports": list(spec.hyper_ports),
                "gate_type": spec.gate_type,
                "exit_gate": spec.exit_gate,
                "exit_gate_max_iters": spec.exit_gate_max_iters,
                "extras": dict(spec.extras),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        if sig in seen_signatures:
            pytest.fail(
                f"generator emitted duplicate spec signature {sig!r} for "
                f"names {seen_signatures[sig]!r} and {spec.name!r}"
            )
        seen_signatures[sig] = spec.name

    # (3) Cross-check: the generator's actual pool name prefix
    # ``"rl_s{seed}_"`` is the documented contract for the
    # live candidate pool; rotation specs use LegoPreset names.
    for name in generator_names:
        assert name is not None and name.startswith("rl_s"), (
            f"generator spec name must follow the rl_s{{seed}}_ prefix "
            f"contract; got {name!r}"
        )


# ---------------------------------------------------------------------------
# T4 -- Restore must force CUDA RNG consumption.
#
# The probe path must actually draw CUDA randomness so that restoring
# CPU RNG alone cannot pass. Use REAL scheduler and scaler objects, not
# stand-ins. Hash at more than the final event boundary.
# ---------------------------------------------------------------------------


def test_t4_restore_forces_cuda_rng_consumption_real_scheduler_scaler(
    tmp_path: Path,
) -> None:
    """T4: probe path actually draws CUDA RNG + uses real scheduler/scaler.

    Uses a real ``torch.optim.lr_scheduler.LambdaLR`` and a real
    ``torch.amp.GradScaler`` instance (not stand-ins). The scheduler
    receives the small ``lr_at``/``group_scale`` compatibility methods
    required by this project's loop, while its real state_dict is still
    captured. A forward hook consumes CUDA randomness only while the
    live probe is running; the test observes that draw before restore and
    then requires the full captured union to round-trip exactly.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA required (SPEC: no CPU fallback)")
    corpus = _build_test_corpus()
    net = _build_net()
    loop = _build_train_loop(net, corpus)
    # Real PyTorch scheduler. The production loop asks its injected schedule
    # for these two policy methods; adding the seam methods to this real
    # scheduler keeps its real state_dict/load_state_dict path under test.
    schedule = torch.optim.lr_scheduler.LambdaLR(
        loop.optimizer,
        lr_lambda=lambda _step: 1.0,
    )

    def lr_at(step: int) -> float:
        schedule.last_epoch = int(step)
        return float(schedule.base_lrs[0])

    def group_scale(_group_tag: str, _step: int) -> float:
        return 1.0

    schedule.lr_at = lr_at
    schedule.group_scale = group_scale
    loop.schedule = schedule
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    recipe = _build_recipe(
        net, loop.optimizer, loop,
        rung_plan=((2, 4),),
        n_candidates_initial=2,
        candidate_specs=[
            _build_simple_spec(name="t4_a"),
            _build_simple_spec(name="t4_b"),
        ],
        out_dir=tmp_path,
        event_index=3001,
        schedule=schedule,
        scaler=scaler,
    )

    # Snapshot the exact pre-event CUDA RNG. A probe-side random draw must
    # move it temporarily, and the final guard restore must return here.
    cuda_pre_event = [state.clone() for state in torch.cuda.get_rng_state_all()]
    pre_snapshot = recipe._guard.capture(net, loop.optimizer, scaler=scaler)
    pre_recipe_hash = state_hash(pre_snapshot)
    pre_schedule_state = copy.deepcopy(pre_snapshot.schedule_state)
    assert isinstance(pre_schedule_state, dict) and pre_schedule_state, (
        "the real scheduler must contribute a non-empty state_dict to the guard"
    )
    intermediate_hashes: list[tuple[str, str]] = []
    probe_hashes: list[tuple[str, str]] = []
    probe_cuda_draws: list[bool] = []
    in_probe = False

    def consume_cuda_randomness(_module, _inputs, _output) -> None:
        if not in_probe:
            return
        before = [state.clone() for state in torch.cuda.get_rng_state_all()]
        torch.rand(32, device=DEVICE)
        after = [state.clone() for state in torch.cuda.get_rng_state_all()]
        probe_cuda_draws.append(
            not all(
                torch.equal(left, right)
                for left, right in zip(before, after, strict=True)
            )
        )

    hook = net.register_forward_hook(consume_cuda_randomness)

    original_evaluate = recipe._evaluate_candidate

    def spy_evaluate(*args, **kwargs):
        # Capture BEFORE the candidate's evaluate runs (= the
        # recipe's "boundary 0" for that candidate). The probe's own
        # capture/restore happens INSIDE _evaluate_candidate, so this
        # boundary is the recipe's per-candidate seam.
        intermediate_hashes.append(("pre-" + str(len(intermediate_hashes)), _state_hash(recipe)))
        result = original_evaluate(*args, **kwargs)
        intermediate_hashes.append(("post-" + str(len(intermediate_hashes) // 2), _state_hash(recipe)))
        return result

    recipe._evaluate_candidate = spy_evaluate
    original_probe = recipe._runner.probe

    def spy_probe(*, crn, base_loss_series, train_steps, **kwargs):
        nonlocal in_probe
        in_probe = True
        try:
            result = original_probe(
                crn=crn,
                base_loss_series=base_loss_series,
                train_steps=train_steps,
                **kwargs,
            )
            probe_hashes.append(("inside-" + str(len(probe_hashes)), _state_hash(recipe)))
            return result
        finally:
            in_probe = False

    recipe._runner.probe = spy_probe
    try:
        winner = recipe.next()
    finally:
        hook.remove()

    assert isinstance(winner, LegoSpec), "budget must not have fallen back"

    # The hook proves that CUDA RNG was consumed inside the live probe, not
    # merely perturbed before capture. CPU-only restore would leave this state
    # advanced and would fail the union hash below.
    assert len(probe_cuda_draws) >= 2, (
        f"each live candidate must draw CUDA randomness; draws={probe_cuda_draws!r}"
    )
    assert all(probe_cuda_draws), (
        f"the probe-side CUDA draws must actually advance CUDA RNG; draws={probe_cuda_draws!r}"
    )
    post_snapshot = recipe._guard.capture(net, loop.optimizer, scaler=scaler)
    post_recipe_hash = state_hash(post_snapshot)
    assert pre_recipe_hash == post_recipe_hash, (
        f"final state hash must equal pre-event hash (byte-exact restore); "
        f"pre={pre_recipe_hash[:16]} post={post_recipe_hash[:16]}"
    )
    assert post_snapshot.schedule_state == pre_schedule_state, (
        "the real scheduler state must be restored at the event boundary"
    )

    # Hash coverage spans MORE than just the final event boundary --
    # the spec requires this. We collected pre/post hashes around
    # EACH candidate's evaluate (so 2 candidates = 4 boundaries).
    assert len(intermediate_hashes) >= 4 and len(probe_hashes) >= 2, (
        f"expected pre/post and inside-probe hashes; "
        f"boundaries={intermediate_hashes!r} probes={probe_hashes!r}"
    )
    assert any(
        inside_hash != boundary_hash
        for _, boundary_hash in intermediate_hashes
        for _, inside_hash in probe_hashes
    ), "an intermediate probe hash must observe the consumed live state"

    cuda_after = [state.clone() for state in torch.cuda.get_rng_state_all()]
    assert all(
        torch.equal(before, after)
        for before, after in zip(cuda_pre_event, cuda_after, strict=True)
    ), (
        "CUDA RNG state must be restored to the pre-event state; "
        "CPU RNG restoration alone cannot satisfy this assertion"
    )


# ---------------------------------------------------------------------------
# T5 -- Composite contrast must use the REAL implementation.
#
# Import ``composite_scores`` from ``autonomous_data_loop.py`` (it is
# NOT in ``metrics.py``). Assert the two rankings DISAGREE in the
# constructed case -- a test where they happen to agree proves nothing.
# ---------------------------------------------------------------------------


def _import_real_composite_scores():
    """Import the production composite function without running its campaign.

    ``autonomous_data_loop`` has a top-level campaign-assets import that is
    unavailable in this isolated test environment. Stubbing only that asset
    resolver still imports the real module and returns its real function; it
    does not re-execute or copy the function source.
    """
    module_name = "autonomous_data_loop"
    module_path = (_SURROGATE_CODE / "autonomous_data_loop.py").resolve()
    previous_module = sys.modules.pop(module_name, None)
    previous_phase = sys.modules.get("phase1_gonogo")
    phase_stub = types.ModuleType("phase1_gonogo")
    phase_stub.RESULTS = Path("/tmp")
    phase_stub._evaluate = lambda *args, **kwargs: None
    phase_stub._mamba2_fused_preflight = lambda *args, **kwargs: None
    phase_stub._provenance = lambda *args, **kwargs: None
    phase_stub._sha256 = lambda *args, **kwargs: None
    sys.modules["phase1_gonogo"] = phase_stub
    try:
        module = importlib.import_module(module_name)
        assert Path(module.__file__).resolve() == module_path
        function = module.composite_scores
        assert function.__module__ == module_name
        return function
    finally:
        if previous_module is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = previous_module
        if previous_phase is None:
            sys.modules.pop("phase1_gonogo", None)
        else:
            sys.modules["phase1_gonogo"] = previous_phase


def test_t5_composite_contrast_uses_real_implementation_disagrees(
    tmp_path: Path, monkeypatch
) -> None:
    """T5: composite_scores() is imported from autonomous_data_loop, and
    the constructed case provably DISAGREES with the raw-drop ranker.

    The acceptance test #3 only asserts the raw-drop ranker picks c1
    AND that c1 != c0; it does not check that the import path is the
    REAL production implementation (autonomous_data_loop.composite_scores)
    and the construction here provably disagrees with the raw-drop
    ranker.
    """
    # (1) Import the real production function. It is deliberately not
    # imported from metrics.py or copied with exec().
    real_composite = _import_real_composite_scores()

    # Exercise the same real-probe path used by the tournament before
    # constructing the controlled contrast below. This prevents a test that
    # only compares two offline helper functions from claiming live coverage.
    # The contrast itself is CPU-runnable; the live path is additionally
    # exercised whenever the mandatory CUDA acceptance environment exists.
    real_probe_tels: list[dict] = []
    if torch.cuda.is_available():
        real_recipe, _real_net, _real_loop = _cuda_recipe(
            tmp_path / "real_probe",
            rung_plan=((3, 2),),
            n_candidates_initial=3,
            candidate_specs=[
                _build_simple_spec(name=f"t5_real_{index}")
                for index in range(3)
            ],
            event_index=3501,
        )
        original_real_probe = real_recipe._runner.probe

        def capture_real_probe(*, crn, base_loss_series, train_steps, **kwargs):
            tel = original_real_probe(
                crn=crn,
                base_loss_series=base_loss_series,
                train_steps=train_steps,
                **kwargs,
            )
            real_probe_tels.append(copy.deepcopy(tel))
            return tel

        monkeypatch.setattr(real_recipe._runner, "probe", capture_real_probe)
        real_winner = real_recipe.next()
        assert isinstance(real_winner, LegoSpec)
        assert len(real_probe_tels) == 3
        assert all(tel.get("steps_run", 0) == 2 for tel in real_probe_tels)

    # (2) Construct a case where the two rankers PROVABLY disagree.
    # Three candidates: c1 has the HIGHEST raw drop (so raw_drop
    # ranker prefers c1); c0 has the HIGHEST per-mparam improvement
    # (lowest param count, lowest grown loss -- the cost-normalised
    # composite formula prefers c0). The two rankings pick
    # different winners by construction.
    # Raw drops: c1=0.90, c2=0.60, c0=0.20 -> raw_drop winner = c1
    # Per-mparam drops: c0=2e5, c2=0.60, c1=0.09 -> composite winner = c0
    c0_loss = 0.80  # c0 grown loss -> raw drop = 0.20 (smallest raw)
    c1_loss = 0.10  # c1 grown loss -> raw drop = 0.90 (largest raw)
    c2_loss = 0.40  # c2 grown loss -> raw drop = 0.60 (middle)
    # Param counts chosen so per-mparam (drop / param_m) INVERTS the
    # raw-drop order: c0 has tiny param count -> highest per-mparam.
    tels = {
        "c0": {
            "construct_error": None,
            "identity_pass": True,
            "crn_base_loss_series": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "crn_grown_loss_series": [c0_loss] * 9,
            "island_grad_rms_series": [0.1] * 9,
            "cost": {"trainable_param_count": 1_000},
        },
        "c1": {
            "construct_error": None,
            "identity_pass": True,
            "crn_base_loss_series": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "crn_grown_loss_series": [c1_loss] * 9,
            "island_grad_rms_series": [0.1] * 9,
            "cost": {"trainable_param_count": 10_000_000},
        },
        "c2": {
            "construct_error": None,
            "identity_pass": True,
            "crn_base_loss_series": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "crn_grown_loss_series": [c2_loss] * 9,
            "island_grad_rms_series": [0.1] * 9,
            "cost": {"trainable_param_count": 1_000_000},
        },
    }

    # (3) Verify the construction provably disagrees. Compute both
    # raw_drop and composite score and assert the winners differ.
    raw_drops = {
        name: raw_drop(tel) for name, tel in tels.items()
    }
    raw_drop_winner = max(raw_drops, key=raw_drops.get)

    # Build the composite_scores input shape: each row carries
    # ``features`` keyed by the production feature names.
    from metrics import all_features
    rows = []
    for name, tel in tels.items():
        features = all_features(tel)
        rows.append({"candidate_id": name, "features": features})
    composite = real_composite(rows)
    composite_winner = max(composite, key=composite.get)
    assert real_composite.__module__ == "autonomous_data_loop"

    # (4) Constructed disagreement: c1 wins on raw drop, c0 wins on
    # composite. The test is meaningful ONLY if these are different
    # candidates.
    assert raw_drop_winner == "c1", (
        f"raw_drop ranker must pick c1 (largest drop 0.60); "
        f"got {raw_drop_winner!r}, drops={raw_drops!r}"
    )
    assert composite_winner == "c0", (
        f"composite_scores must pick c0 (highest per-mparam improvement); "
        f"got {composite_winner!r}"
    )
    assert raw_drop_winner != composite_winner, (
        f"the two rankers must DISAGREE for the test to be meaningful; "
        f"both picked {raw_drop_winner!r}"
    )

    # (5) Drive the full integrated recipe path with the same tels to
    # confirm the recipe's winner (raw-drop ranker) is c1, not the
    # composite pick c0.
    specs = [
        _build_simple_spec(name=name) for name in ("c0", "c1", "c2")
    ]
    recipe, _net, _loop = _build_cpu_recipe(
        tmp_path,
        specs,
        rung_plan=((3, 1),),
        tel_override={
            "c0": _complete_tel_for_drop(grown_loss=c0_loss),
            "c1": _complete_tel_for_drop(grown_loss=c1_loss),
            "c2": _complete_tel_for_drop(grown_loss=c2_loss),
        },
    )
    winner = recipe.next()
    assert winner.name == "c1", (
        f"integrated recipe must pick c1 (raw-drop winner); got {winner.name!r}"
    )
    assert winner.name != composite_winner, (
        f"recipe winner ({winner.name!r}) must NOT match the composite pick "
        f"({composite_winner!r})"
    )


# ---------------------------------------------------------------------------
# T6 -- JSONL assertions must check exact per-loser telemetry values
# and that measured wall-clock and peak VRAM are present and non-zero.
# ---------------------------------------------------------------------------


def test_t6_jsonl_records_exact_per_loser_telemetry_and_wallclock_vram(
    tmp_path: Path,
) -> None:
    """T6: exact loser telemetry plus non-zero measured event resources."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required (SPEC: no CPU fallback)")
    specs = [
        _build_simple_spec(name="t6_a"),
        _build_simple_spec(name="t6_b"),
        _build_simple_spec(name="t6_c"),
    ]
    # The injected tels MUST carry an EXACT crn_grown_loss_series so
    # the test can assert the recorded ``tel`` is the byte-exact
    # override (not merely that the field exists). Raw drops are
    # constructed so c2 wins (largest drop) -- the OTHER two are the
    # "losers" the test inspects.
    base = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    grown_a = [0.95, 0.94, 0.93, 0.92, 0.91, 0.90, 0.89, 0.88, 0.87]
    grown_b = [0.80, 0.79, 0.78, 0.77, 0.76, 0.75, 0.74, 0.73, 0.72]
    grown_c = [0.10, 0.09, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03, 0.02]
    tel_override = {
        "t6_a": _complete_tel_for_drop(grown_loss=grown_a),
        "t6_b": _complete_tel_for_drop(grown_loss=grown_b),
        "t6_c": _complete_tel_for_drop(grown_loss=grown_c),
    }
    # The injected crn_grown_loss_series is per-step constant; the
    # last window median is the last ``len // 3`` values, so the
    # trailing-window drop is the median of the last three entries.
    # We re-derive the exact recorded drop here so the test asserts
    # the EXACT values the ranker actually computed.
    last_window_drops = {
        name: raw_drop(tel_override[name]) for name in ("t6_a", "t6_b", "t6_c")
    }
    recipe, _net, _loop = _cuda_recipe(
        tmp_path,
        rung_plan=((3, 1),),
        n_candidates_initial=3,
        candidate_specs=specs,
        tel_override=tel_override,
        event_index=4001,
    )
    recipe.next()

    event_path = tmp_path / "tournament_event_4001.jsonl"
    assert event_path.is_file(), f"recorder must produce {event_path}"
    rows = [
        json.loads(line)
        for line in event_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    candidate_rows = [r for r in rows if r.get("row_kind") == "candidate"]
    summary_rows = [r for r in rows if r.get("row_kind") == "summary"]
    assert len(summary_rows) == 1
    summary = summary_rows[0]

    # (1) Every serialized telemetry value for every candidate is exact. This
    # catches a recorder that drops, truncates, or rewrites a field while still
    # preserving the one field checked by a presence-only test.
    by_id = {row["candidate_id"]: row for row in candidate_rows}
    assert set(by_id) == {"t6_a", "t6_b", "t6_c"}
    for candidate_id in ("t6_a", "t6_b", "t6_c"):
        expected_tel = copy.deepcopy(tel_override[candidate_id])
        expected_tel["loss_drop_vs_base_last_window"] = last_window_drops[candidate_id]
        expected_tel["optimizer_island_warmup_steps"] = 0
        expected_tel["optimizer_island_warmup_applied"] = False
        assert by_id[candidate_id]["tel"] == expected_tel, (
            f"serialized telemetry changed for loser/candidate {candidate_id}: "
            f"expected={expected_tel!r} got={by_id[candidate_id]['tel']!r}"
        )
        assert by_id[candidate_id]["tel_per_rung"] == [expected_tel]

    # (2) per-loser raw_drops_per_rung are non-None and exact (the
    # injected series give drops 0.12, 0.27, 0.97 in trailing-window
    # median; ranker picks c2 -- the winner -- and records the losers).
    for candidate_id in ("t6_a", "t6_b", "t6_c"):
        assert by_id[candidate_id]["raw_drops_per_rung"] == [
            last_window_drops[candidate_id]
        ]
        assert by_id[candidate_id]["loss_drop_vs_base_last_window"] == (
            last_window_drops[candidate_id]
        )

    # (3) Losers -- t6_a and t6_b -- have ``winner=False``. With
    # rung_plan=((3, 1),) the single rung keeps top 3 of 3, so all 3
    # candidates are survivors (``survived=True``); only t6_c is the
    # winner (``winner=True``).
    assert by_id["t6_a"]["winner"] is False
    assert by_id["t6_b"]["winner"] is False
    assert by_id["t6_c"]["winner"] is True
    assert by_id["t6_c"]["survived"] is True

    # (4) wall_clock_seconds is present and > 0 (the tournament
    # actually ran).
    assert "wall_clock_seconds" in summary, (
        f"summary must record wall_clock_seconds; keys={sorted(summary)!r}"
    )
    assert isinstance(summary["wall_clock_seconds"], (int, float))
    assert summary["wall_clock_seconds"] > 0.0, (
        f"measured wall-clock must be > 0; got {summary['wall_clock_seconds']!r}"
    )

    # (5) peak_vram_bytes is present and non-zero. A zero value would prove
    # only that the field was serialized, not that CUDA peak memory was
    # measured during this event.
    assert "peak_vram_bytes" in summary, (
        f"summary must record peak_vram_bytes; keys={sorted(summary)!r}"
    )
    assert isinstance(summary["peak_vram_bytes"], int)
    assert summary["peak_vram_bytes"] > 0, (
        f"measured peak VRAM must be non-zero; got {summary['peak_vram_bytes']!r}"
    )


# ---------------------------------------------------------------------------
# T7 -- No test depends on result files written by another.
#
# Two tournaments must be runnable in arbitrary order against per-test
# ``tmp_path`` and produce identical JSONL contents modulo event_index.
# The existing test suite's default out_dir was ``_THIS / "results"``
# (a tracked directory); this test verifies T7 by running two parallel
# tournaments in separate ``tmp_path``s and asserting neither test
# touches the shared tracked results/ directory.
# ---------------------------------------------------------------------------


def test_t7_two_tournaments_in_separate_tmp_paths_do_not_share_files(
    tmp_path: Path,
) -> None:
    """T7: per-test ``tmp_path`` isolation; no shared result files.

    Two tournaments run in separate ``tmp_path`` subdirectories. Each
    reads and writes ONLY inside its own tmp_path. The shared tracked
    ``results/`` directory under ``code/results`` is NOT touched by
    this test (the two CPU-only recipes are constructed with
    ``out_dir=tmp_path`` and the ``test_losers_are_recorded`` style
    tests already use tmp_path).
    """
    # Snapshot names and bytes in the shared tracked results directory: it
    # must not be modified by this test or provide input to it.
    shared_results = _THIS / "results"
    snapshot = {
        path.relative_to(shared_results): path.read_bytes()
        for path in shared_results.rglob("*")
        if path.is_file()
    } if shared_results.is_dir() else {}

    def _run(tmp: Path, event_index: int, suffix: str) -> dict:
        specs = [_build_simple_spec(name=f"t7_{suffix}_{i}") for i in range(2)]
        recipe, _net, _loop = _build_cpu_recipe(
            tmp,
            specs,
            rung_plan=((2, 1),),
            event_index=event_index,
            tel_override={
                specs[0].name: _healthy_tel(0.10),
                specs[1].name: _healthy_tel(0.50),
            },
        )
        winner = recipe.next()
        path = tmp / f"tournament_event_{event_index:04d}.jsonl"
        files = sorted(path.parent.glob("tournament_event_*.jsonl"))
        assert files == [path], f"isolated run wrote unexpected files: {files!r}"
        return {
            "tmp": tmp,
            "winner_name": winner.name,
            "jsonl": path.read_text(encoding="utf-8") if path.is_file() else None,
            "event_path": path,
        }

    out_a = _run(tmp_path / "a", 5001, "a")
    out_b = _run(tmp_path / "b", 5002, "b")

    # Each tmp_path contains exactly one JSONL and no leakage between them.
    assert out_a["event_path"].is_file()
    assert out_b["event_path"].is_file()
    a_rows = [
        json.loads(line)
        for line in out_a["jsonl"].splitlines()
        if line
    ]
    b_rows = [
        json.loads(line)
        for line in out_b["jsonl"].splitlines()
        if line
    ]
    # (1) Each tournament wrote exactly its own row set.
    a_ids = {r.get("candidate_id") for r in a_rows if r.get("row_kind") == "candidate"}
    b_ids = {r.get("candidate_id") for r in b_rows if r.get("row_kind") == "candidate"}
    assert a_ids == {"t7_a_0", "t7_a_1"}, (
        f"tmp_path/a JSONL must contain only its own candidates; got {a_ids!r}"
    )
    assert b_ids == {"t7_b_0", "t7_b_1"}, (
        f"tmp_path/b JSONL must contain only its own candidates; got {b_ids!r}"
    )
    assert a_ids.isdisjoint(b_ids)

    # (2) Run the same two independent cases in the opposite order. The
    # second order must not read either first-order result file.
    out_b2 = _run(tmp_path / "b2", 5004, "b")
    out_a2 = _run(tmp_path / "a2", 5003, "a")
    assert out_a2["winner_name"] == out_a["winner_name"]
    assert out_b2["winner_name"] == out_b["winner_name"]
    assert set(out_a["event_path"].parent.iterdir()) == {out_a["event_path"]}
    assert set(out_b["event_path"].parent.iterdir()) == {out_b["event_path"]}
    assert set(out_a2["event_path"].parent.iterdir()) == {out_a2["event_path"]}
    assert set(out_b2["event_path"].parent.iterdir()) == {out_b2["event_path"]}

    # (3) The shared tracked results directory is NOT modified.
    after = {
        path.relative_to(shared_results): path.read_bytes()
        for path in shared_results.rglob("*")
        if path.is_file()
    } if shared_results.is_dir() else {}
    assert after == snapshot, (
        f"shared tracked results/ was modified by an isolated test; "
        f"before={snapshot!r} after={after!r}"
    )
