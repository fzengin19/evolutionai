"""AtomicCheckpointStore + MindNetwork end-to-end integration (plan §5.0 #5/#6).

TDD Wave 0: tests are written FIRST against the Phase 0 stub
``evolutionai.training.checkpoint``. They must FAIL until T1b lands
the concrete ``AtomicCheckpointStore`` implementation.

Behaviour under test:

- A real ``MindNetwork`` (small cold config) is saved with a real
  ``torch.optim.AdamW`` optimiser.
- After corrupting the live net weights with random noise, the saved
  checkpoint restores them bit-exactly.
- A forward pass on the same input produces bit-exact logits before
  corruption and after restore.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from evolutionai.model.network import MindNetwork
from evolutionai.model.registry import AxisRegistry

try:
    from evolutionai.training.checkpoint import AtomicCheckpointStore
except ImportError:
    AtomicCheckpointStore = None  # type: ignore[assignment,misc]


@pytest.fixture
def atomic_checkpoint_store_cls() -> Any:
    """Skip the integration test if ``AtomicCheckpointStore`` is not yet implemented (T1b stub)."""
    if AtomicCheckpointStore is None:
        pytest.skip("AtomicCheckpointStore not yet implemented (Phase 4 T1b stub)")
    return AtomicCheckpointStore


DIM = 16
VOCAB = 64
MAX_SEQ_LEN = 32
N_HEADS = 2
HEAD_DIM = 8
N_BLOCKS = 2
BATCH = 2
SEQ = 16
SEED = 0


def _build_network() -> MindNetwork:
    """Build the small ``MindNetwork`` used across both integration tests."""
    torch.manual_seed(SEED)
    return MindNetwork(
        dim=DIM,
        vocab_size=VOCAB,
        max_seq_len=MAX_SEQ_LEN,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
        n_blocks=N_BLOCKS,
        position_kind="rope",
        attention_kind="softmax",
        ffn_kind="swiglu",
        norm_kind="pre_rms",
        cross_kind="none",
        registry=AxisRegistry.default(),
        factorized_emb_rank=0,
    )


def _make_tokens() -> torch.Tensor:
    torch.manual_seed(SEED + 1)
    return torch.randint(0, VOCAB, (BATCH, SEQ))


@pytest.mark.integration
def test_save_then_reload_restores_weights_bit_exact(
    tmp_path: Path, atomic_checkpoint_store_cls: Any
) -> None:
    """Save -> noise -> reload -> weights are byte-exact with the snapshot."""
    net = _build_network()
    optim = torch.optim.AdamW(net.parameters(), lr=1e-3)
    tokens = _make_tokens()

    expected_logits = net(tokens).detach().clone()

    store = atomic_checkpoint_store_cls()
    path = tmp_path / "ckpt.pt"
    store.save(path, net, optim, scaler=None, step=1, extra={"trial": "restore"})

    with torch.no_grad():
        for param in net.parameters():
            param.add_(torch.randn_like(param) * 0.5)

    corrupted_logits = net(tokens).detach().clone()
    assert not torch.equal(corrupted_logits, expected_logits)

    store.load(path, net, optim=None, scaler=None)
    restored_logits = net(tokens).detach().clone()

    assert torch.equal(restored_logits, expected_logits), (
        "forward output diverges from pre-save snapshot after reload"
    )


@pytest.mark.integration
def test_save_then_reload_preserves_optimizer_state(
    tmp_path: Path, atomic_checkpoint_store_cls: Any
) -> None:
    """Save -> noise -> reload -> AdamW state (exp_avg, exp_avg_sq) survives."""
    net = _build_network()
    optim = torch.optim.AdamW(net.parameters(), lr=1e-3)
    tokens = _make_tokens()

    net(tokens).sum().backward()
    optim.step()

    snapshot_exp_avg = {
        name: state["exp_avg"].detach().clone()
        for name, state in optim.state.items()
        if "exp_avg" in state
    }
    assert len(snapshot_exp_avg) > 0

    store = atomic_checkpoint_store_cls()
    path = tmp_path / "ckpt.pt"
    store.save(path, net, optim, scaler=None, step=2, extra={})

    with torch.no_grad():
        for param in net.parameters():
            param.add_(torch.randn_like(param) * 0.5)

    store.load(path, net, optim=optim, scaler=None)

    for name, exp_avg in snapshot_exp_avg.items():
        loaded = optim.state[name]["exp_avg"]
        assert torch.equal(loaded, exp_avg), (
            f"optimizer state exp_avg for {name!r} diverges after reload"
        )


@pytest.mark.integration
def test_save_then_reload_into_fresh_optimizer_preserves_state(
    tmp_path: Path, atomic_checkpoint_store_cls: Any
) -> None:
    """Real pause/resume: fresh optimiser instance reloads momentum losslessly.

    Simulates a process restart: after ``save``, a brand-new ``AdamW``
    is constructed (its state dict is empty), and ``load`` must
    repopulate the optimiser's state for every live parameter so that
    momentum (``exp_avg``) is restored byte-exactly. This guards
    against the previous behaviour where the store wrote key/value
    entries into the live optimiser's state with parameter-tensor
    keys produced by unpickling, which left the freshly-constructed
    optimiser with zero state for its live parameters.
    """
    net = _build_network()
    optim = torch.optim.AdamW(net.parameters(), lr=1e-3)
    tokens = _make_tokens()

    net(tokens).sum().backward()
    optim.step()

    snapshot_state = {
        key: {"exp_avg": value["exp_avg"].detach().clone()}
        for key, value in optim.state_dict()["state"].items()
        if "exp_avg" in value
    }
    assert len(snapshot_state) > 0

    store = atomic_checkpoint_store_cls()
    path = tmp_path / "ckpt.pt"
    store.save(path, net, optim, scaler=None, step=3, extra={})

    fresh_net = _build_network()
    fresh_optim = torch.optim.AdamW(fresh_net.parameters(), lr=1e-3)
    assert len(fresh_optim.state) == 0

    store.load(path, fresh_net, optim=fresh_optim, scaler=None)

    fresh_state = fresh_optim.state_dict()["state"]
    assert len(fresh_state) == len(snapshot_state), (
        "fresh optimiser state count diverges from snapshot after reload"
    )
    for key, value in snapshot_state.items():
        assert key in fresh_state, (
            f"state slot {key!r} missing from fresh optimiser after reload"
        )
        assert torch.equal(fresh_state[key]["exp_avg"], value["exp_avg"]), (
            f"fresh optimiser exp_avg for slot {key!r} diverges after reload"
        )
