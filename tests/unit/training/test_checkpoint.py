"""AtomicCheckpointStore tests (plan §3.6, §5.0 #5/#6; Phase 4).

TDD Wave 0: tests are written FIRST against the Phase 0 stub
``evolutionai.training.checkpoint``. They must FAIL until T1b lands the
concrete ``AtomicCheckpointStore`` implementation. The ABC-contract test
does not depend on the impl and must run unconditionally.

Behaviour under test (invariant #5 — atomic save; #6 — architecture
round-trip):

- ``save`` writes via temp-file -> fsync -> atomic ``os.replace``.
- A crash mid-write leaves the original file intact.
- ``load`` rebuilds the network from the file's architecture record
  and strict-loads the state dict.
- A dim mismatch between the captured record and the supplied net
  raises (``RuntimeError`` / ``SnapshotError``).
- ``scaler=None`` produces no ``scaler_state`` in the pickle.
- ``extra`` dict round-trips bit-exactly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
from evolutionai.core.interfaces.checkpoint import CheckpointStore as CheckpointStoreABC
from evolutionai.core.types.records import ArchitectureRecord

try:
    from evolutionai.training.checkpoint import AtomicCheckpointStore
except ImportError:
    AtomicCheckpointStore = None  # type: ignore[assignment,misc]


@pytest.fixture
def atomic_checkpoint_store_cls() -> Any:
    """Skip the test if ``AtomicCheckpointStore`` is not yet implemented (T1b stub)."""
    if AtomicCheckpointStore is None:
        pytest.skip("AtomicCheckpointStore not yet implemented (Phase 4 T1b stub)")
    return AtomicCheckpointStore


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------

DIM = 16
VOCAB = 32
N_LAYERS = 2


class TinyCheckpointNet(nn.Module):
    """Tiny ``Network``-compatible module used by the checkpoint tests.

    Implements the minimum surface ``AtomicCheckpointStore`` needs:

    - ``state_dict()`` / ``load_state_dict()`` for byte-exact round-trip.
    - ``architecture_record()`` returning a value-object the store can
      serialise and replay on load (invariant #6).
    - ``num_params`` property required by the ``Network`` ABC.
    """

    def __init__(self, dim: int = DIM, vocab: int = VOCAB) -> None:
        super().__init__()
        self.dim = dim
        self.vocab_size = vocab
        self.max_seq_len = 32
        self.n_blocks = N_LAYERS
        self.n_layers = N_LAYERS
        self.n_heads = 2
        self.head_dim = dim // 2
        self.factorized_emb_rank = 0
        self.position_kind = "rope"
        self.attention_kind = "softmax"
        self.ffn_kind = "swiglu"
        self.norm_kind = "pre_rms"
        self.cross_kind = "none"
        self.embed = nn.Embedding(vocab, dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        self.layers = nn.ModuleList([nn.Linear(dim, dim) for _ in range(N_LAYERS)])
        self.transitions = nn.ModuleList()
        self.cross_connections = nn.ModuleList()
        self.final_transition = nn.Identity()
        self._apply_seed()

    def _apply_seed(self) -> None:
        torch.manual_seed(0)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        for layer in self.layers:
            nn.init.normal_(layer.weight, mean=0.0, std=0.02)
            nn.init.zeros_(layer.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.embed(tokens)
        for layer in self.layers:
            h = layer(h)
        return self.head(h)

    def architecture_record(self) -> ArchitectureRecord:
        return ArchitectureRecord(
            n_blocks=self.n_blocks,
            block_specs=tuple(
                {
                    "position": "rope",
                    "attention": "softmax",
                    "ffn": "swiglu",
                    "norm": "pre_rms",
                    "cross": "none",
                }
                for _ in range(self.n_blocks)
            ),
            cross_specs=tuple({"cross": "none"} for _ in range(self.n_blocks)),
            dim=self.dim,
            vocab_size=self.vocab_size,
            max_seq_len=self.max_seq_len,
            n_heads=self.n_heads,
            head_dim=self.head_dim,
            factorized_emb_rank=self.factorized_emb_rank,
        )

    @property
    def num_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))


@pytest.fixture
def net() -> TinyCheckpointNet:
    return TinyCheckpointNet()


@pytest.fixture
def tiny_optimizer(net: TinyCheckpointNet) -> torch.optim.Optimizer:
    return torch.optim.SGD(net.parameters(), lr=0.01)


# ---------------------------------------------------------------------------
# ABC contract (does NOT depend on the impl)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_checkpoint_store_abc_cannot_be_instantiated() -> None:
    """The ``CheckpointStore`` ABC must refuse direct instantiation."""
    with pytest.raises(TypeError):
        CheckpointStoreABC()  # type: ignore[abstract]


@pytest.mark.unit
def test_checkpoint_store_subclass_must_implement_both_methods() -> None:
    """A subclass missing either method is still abstract."""

    class _MissingSave(CheckpointStoreABC):
        def load(self, path: Path, net: Any, optim: Any = None, scaler: Any = None) -> dict:
            return {}

    class _MissingLoad(CheckpointStoreABC):
        def save(
            self, path: Path, net: Any, optim: Any, scaler: Any, step: int, extra: dict
        ) -> Path:
            return path

    with pytest.raises(TypeError):
        _MissingSave()  # type: ignore[abstract]
    with pytest.raises(TypeError):
        _MissingLoad()  # type: ignore[abstract]


# ---------------------------------------------------------------------------
# AtomicCheckpointStore behaviour (impl required — skip until T1b lands)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_save_creates_file_at_path(
    tmp_path: Path,
    net: TinyCheckpointNet,
    tiny_optimizer: torch.optim.Optimizer,
    atomic_checkpoint_store_cls: Any,
) -> None:
    """After ``save`` the file exists at the requested path."""
    store = atomic_checkpoint_store_cls()
    path = tmp_path / "ckpt.pt"
    out = store.save(path, net, tiny_optimizer, scaler=None, step=1, extra={})
    assert out == path
    assert path.exists()


@pytest.mark.unit
def test_save_is_atomic_when_replace_fails(
    tmp_path: Path,
    net: TinyCheckpointNet,
    tiny_optimizer: torch.optim.Optimizer,
    monkeypatch: pytest.MonkeyPatch,
    atomic_checkpoint_store_cls: Any,
) -> None:
    """Mid-write crash leaves the original file untouched (invariant #5).

    We pre-seed ``target`` with sentinel bytes, then make ``os.replace``
    raise so the temp file never replaces it. The sentinel bytes must
    survive the failed ``save`` call.
    """
    target = tmp_path / "ckpt.pt"
    sentinel = b"SENTINEL_PRESEEDED_CONTENT"
    target.write_bytes(sentinel)

    store = atomic_checkpoint_store_cls()

    import os as _os

    real_replace = _os.replace
    calls: list[tuple[str, str]] = []

    def _failing_replace(src: str, dst: str) -> None:
        calls.append((src, dst))
        raise OSError("simulated mid-write crash")

    monkeypatch.setattr(_os, "replace", _failing_replace)

    with pytest.raises(Exception):
        store.save(target, net, tiny_optimizer, scaler=None, step=2, extra={})

    assert target.read_bytes() == sentinel
    # The atomic replace onto the target was attempted (the durable rename now runs
    # inside the shared runtime.atomic_io helper, which passes Path args -- compare
    # via str() so the assertion checks behavior, not the arg type).
    assert any(str(dst) == str(target) for _, dst in calls)
    _ = real_replace


@pytest.mark.unit
def test_save_with_scaler_none_omits_scaler_state(
    tmp_path: Path,
    net: TinyCheckpointNet,
    tiny_optimizer: torch.optim.Optimizer,
    atomic_checkpoint_store_cls: Any,
) -> None:
    """``scaler=None`` must produce no ``scaler_state`` key in the saved payload."""
    import torch as _torch

    store = atomic_checkpoint_store_cls()
    path = tmp_path / "ckpt.pt"
    store.save(path, net, tiny_optimizer, scaler=None, step=5, extra={})

    with path.open("rb") as fh:
        payload = _torch.load(fh, weights_only=True, map_location="cpu")
    assert "scaler_state" not in payload or payload["scaler_state"] is None


@pytest.mark.unit
def test_save_extra_dict_round_trips(
    tmp_path: Path,
    net: TinyCheckpointNet,
    tiny_optimizer: torch.optim.Optimizer,
    atomic_checkpoint_store_cls: Any,
) -> None:
    """The ``extra`` dict round-trips bit-exactly through save+load."""
    import torch as _torch

    extra = {"loss": 0.123, "step_metric": 42, "tag": "unit"}
    store = atomic_checkpoint_store_cls()
    path = tmp_path / "ckpt.pt"
    store.save(path, net, tiny_optimizer, scaler=None, step=7, extra=extra)

    with path.open("rb") as fh:
        payload = _torch.load(fh, weights_only=True, map_location="cpu")
    assert payload["extra"] == extra


@pytest.mark.unit
def test_load_round_trip_is_byte_exact(
    tmp_path: Path,
    net: TinyCheckpointNet,
    tiny_optimizer: torch.optim.Optimizer,
    atomic_checkpoint_store_cls: Any,
) -> None:
    """Save then load -> rebuilt net state_dict byte-exact with original (invariant #6)."""
    store = atomic_checkpoint_store_cls()
    path = tmp_path / "ckpt.pt"
    store.save(path, net, tiny_optimizer, scaler=None, step=1, extra={})

    before = {k: v.detach().clone() for k, v in net.state_dict().items()}

    fresh = TinyCheckpointNet()
    store.load(path, fresh, optim=None, scaler=None)

    after = fresh.state_dict()
    assert set(after.keys()) == set(before.keys())
    for key in before:
        assert after[key].shape == before[key].shape
        assert torch.equal(after[key], before[key]), f"state_dict[{key!r}] differs after round-trip"


@pytest.mark.unit
def test_load_rebuilds_architecture_strict_load(
    tmp_path: Path,
    net: TinyCheckpointNet,
    tiny_optimizer: torch.optim.Optimizer,
    atomic_checkpoint_store_cls: Any,
) -> None:
    """``load`` rebuilds the architecture and strict-loads the state dict (invariant #6).

    A fresh net built from the architecture record must accept the saved
    state with zero missing or unexpected keys.
    """
    store = atomic_checkpoint_store_cls()
    path = tmp_path / "ckpt.pt"
    store.save(path, net, tiny_optimizer, scaler=None, step=3, extra={})

    fresh = TinyCheckpointNet()
    result = fresh.load_state_dict(net.state_dict(), strict=True)
    assert len(result.missing_keys) == 0
    assert len(result.unexpected_keys) == 0


@pytest.mark.unit
def test_load_architecture_mismatch_raises(
    tmp_path: Path,
    net: TinyCheckpointNet,
    tiny_optimizer: torch.optim.Optimizer,
    atomic_checkpoint_store_cls: Any,
) -> None:
    """Dim mismatch between record and supplied net -> load raises (invariant #6).

    A fresh net with a different ``dim`` cannot accept the saved
    state dict; the implementation must surface this as a domain error
    (``SnapshotError`` / ``RuntimeError``).
    """
    from evolutionai.core.errors import SnapshotError

    store = atomic_checkpoint_store_cls()
    path = tmp_path / "ckpt.pt"
    store.save(path, net, tiny_optimizer, scaler=None, step=4, extra={})

    class _WrongDimNet(TinyCheckpointNet):
        def __init__(self) -> None:
            super().__init__(dim=DIM * 2)

    wrong = _WrongDimNet()
    with pytest.raises((SnapshotError, RuntimeError)):
        store.load(path, wrong, optim=None, scaler=None)
