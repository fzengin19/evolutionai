"""Periodic wall-clock checkpointing tests (base plan F0-3).

Two layers of coverage:

1. Driver mechanics on a scripted loop (slice sizing, global step
   numbering, step-offset propagation, K=2 rotation, atomic-store use).
2. GPU real-flow: interrupt a run mid-flight, resume from the periodic
   checkpoint, and assert the continuation is BYTE-EXACT against an
   uninterrupted reference run (same params after the same total steps);
   sf_normuon state round-trips; the save path does not spike VRAM.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from evolutionai.core.interfaces.trainer import TrainLoop
from evolutionai.core.types.progress import ProgressSnapshot
from evolutionai.core.types.records import SegmentResult
from evolutionai.core.types.kuark import KuarkConfig
from evolutionai.model.builder import ModelBuilder
from evolutionai.training.checkpoint import AtomicCheckpointStore
from evolutionai.training.grad_guard import NaNGuard
from evolutionai.training.loop import TrainLoopImpl
from evolutionai.training.losses import CrossEntropyLoss
from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory
from evolutionai.training.periodic_checkpoint import PeriodicCheckpointDriver


class _ScriptedLoop(TrainLoop):
    """Records driver interactions without doing any real training."""

    def __init__(self) -> None:
        self.offsets: list[int] = []
        self.segment_sizes: list[int] = []

    def run_segment(self, *, steps, on_progress=None, on_val=None, stop_flag=None):
        self.segment_sizes.append(int(steps))
        for i in range(1, int(steps) + 1):
            if on_progress is not None:
                on_progress(
                    ProgressSnapshot(step=i, loss=1.0, val_loss=None, lr=0.0, extras={})
                )
        return SegmentResult(
            closing_loss=1.0,
            steps_used=int(steps),
            loss_curve=tuple([1.0] * int(steps)),
            extras={},
        )

    def set_step_offset(self, offset: int) -> None:
        self.offsets.append(int(offset))


def _tiny_store_fixture(tmp_path):
    net = nn.Linear(4, 4)
    optim = torch.optim.SGD(net.parameters(), lr=0.1)
    return net, optim, AtomicCheckpointStore(), tmp_path


@pytest.mark.unit
def test_progress_steps_and_offsets_are_global(tmp_path) -> None:
    loop = _ScriptedLoop()
    net, optim, store, _ = _tiny_store_fixture(tmp_path)
    seen: list[int] = []
    driver = PeriodicCheckpointDriver(
        loop=loop, store=store, net=net, optimizer=optim, ckpt_dir=tmp_path,
        first_slice_steps=2,
    )
    seg = driver.run(
        total_steps=5, start_step=100, on_progress=lambda s: seen.append(s.step)
    )
    assert seg.steps_used == 5
    assert seen == [101, 102, 103, 104, 105]
    # The loop's LR schedule must see the global position of every slice.
    assert loop.offsets[0] == 100
    assert loop.offsets == [100 + d for d in [0, *np.cumsum(loop.segment_sizes)[:-1]]]
    assert sum(loop.segment_sizes) == 5


@pytest.mark.unit
def test_rotation_keeps_last_two(tmp_path) -> None:
    loop = _ScriptedLoop()
    net, optim, store, _ = _tiny_store_fixture(tmp_path)
    driver = PeriodicCheckpointDriver(
        loop=loop, store=store, net=net, optimizer=optim, ckpt_dir=tmp_path,
        save_interval_s=0.0, first_slice_steps=1, keep_last=2,
    )
    driver.run(total_steps=6)
    files = sorted(p.name for p in tmp_path.glob("ckpt_step_*.pt"))
    # Saves happen after every mid-run slice (interval 0); K=2 keeps the
    # two most recent (steps 4 and 5 -- no periodic save at the very end).
    assert files == ["ckpt_step_0000000004.pt", "ckpt_step_0000000005.pt"]
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.unit
def test_keep_last_zero_keeps_every_checkpoint(tmp_path) -> None:
    # keep_last=0 (the base-run default) never deletes: the whole training
    # history stays on disk so any past step can be re-scored / re-served.
    loop = _ScriptedLoop()
    net, optim, store, _ = _tiny_store_fixture(tmp_path)
    driver = PeriodicCheckpointDriver(
        loop=loop, store=store, net=net, optimizer=optim, ckpt_dir=tmp_path,
        save_interval_s=0.0, first_slice_steps=1, keep_last=0,
    )
    driver.run(total_steps=6)
    files = sorted(p.name for p in tmp_path.glob("ckpt_step_*.pt"))
    assert files == [
        "ckpt_step_0000000001.pt", "ckpt_step_0000000002.pt",
        "ckpt_step_0000000003.pt", "ckpt_step_0000000004.pt",
        "ckpt_step_0000000005.pt",
    ]
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.unit
def test_no_periodic_save_inside_interval(tmp_path) -> None:
    loop = _ScriptedLoop()
    net, optim, store, _ = _tiny_store_fixture(tmp_path)
    driver = PeriodicCheckpointDriver(
        loop=loop, store=store, net=net, optimizer=optim, ckpt_dir=tmp_path,
        first_slice_steps=2,
    )
    driver.run(total_steps=6)
    assert list(tmp_path.glob("ckpt_step_*.pt")) == []


@pytest.mark.unit
def test_unbounded_run_stops_only_when_stop_flag_requests_it(tmp_path) -> None:
    loop = _ScriptedLoop()
    net, optim, store, _ = _tiny_store_fixture(tmp_path)
    driver = PeriodicCheckpointDriver(
        loop=loop, store=store, net=net, optimizer=optim, ckpt_dir=tmp_path,
        first_slice_steps=2,
    )
    polls = {"count": 0}

    def stop() -> bool:
        polls["count"] += 1
        return polls["count"] >= 1

    segment = driver.run(total_steps=None, stop_flag=stop)
    assert segment.steps_used == 2
    assert loop.segment_sizes == [2]


@pytest.mark.unit
def test_corrupt_tmp_is_never_loaded_and_corrupt_file_raises(tmp_path) -> None:
    net, optim, store, _ = _tiny_store_fixture(tmp_path)
    path = tmp_path / "ckpt.pt"
    store.save(path=path, net=net, optim=optim, scaler=None, step=3, extra={})
    # A crash mid-write leaves a garbage tmp; loading the real file must
    # be unaffected, and a fresh save must atomically replace the tmp.
    tmp_file = path.with_suffix(path.suffix + ".tmp")
    tmp_file.write_bytes(b"garbage-from-a-crash")
    restored = store.load(path=path, net=net, optim=optim, scaler=None)
    assert restored["step"] == 3
    store.save(path=path, net=net, optim=optim, scaler=None, step=4, extra={})
    assert store.load(path=path, net=net, optim=None, scaler=None)["step"] == 4
    # A truncated/corrupt REAL file must raise, never load silently.
    bad = tmp_path / "bad.pt"
    bad.write_bytes(b"not a checkpoint")
    with pytest.raises(Exception):
        store.load(path=bad, net=net, optim=None, scaler=None)


# -- GPU real-flow ------------------------------------------------------

_VOCAB = 64
_SEQ = 16


class _RngCorpus:
    """In-memory corpus whose batches are a pure function of the rng draws."""

    batch_size = 2

    def random_batch(self, batch_size: int, rng: np.random.Generator):
        x = rng.integers(0, _VOCAB, size=(batch_size, _SEQ)).astype(np.int64)
        y = np.concatenate([x[:, 1:], x[:, :1]], axis=1)
        return x, y


def _build_gpu_run(seed: int):
    torch.manual_seed(seed)
    cfg = KuarkConfig(
        n_layers=2, dim=64, n_heads=1, head_dim=64,
        vocab_size=_VOCAB, max_seq_len=_SEQ,
    )
    net = ModelBuilder().build(cfg).to("cuda")
    optim = SFNorMuonFactory().build(net, lr=0.02, new_params=None, weight_decay=0.0)
    loop = TrainLoopImpl(
        net=net, corpus=_RngCorpus(), optimizer=optim, schedule=None,
        loss_fn=CrossEntropyLoss(), grad_guard=NaNGuard(), device="cuda",
    )
    return net, optim, loop


@pytest.mark.unit
def test_interrupt_resume_is_byte_exact_on_gpu(tmp_path) -> None:
    """Kill after 4 steps -> resume from ckpt -> params match an 8-step run."""
    if not torch.cuda.is_available():
        pytest.skip("GPU mandatory for real-flow resume test")
    # Reference: 8 uninterrupted steps.
    ref_net, _, ref_loop = _build_gpu_run(seed=0)
    ref_loop.run_segment(steps=8)

    # Interrupted: same seed, stop after the first 4-step slice; the
    # driver saved ckpt_step_4 before the stop flag fired (interval 0).
    net_b, opt_b, loop_b = _build_gpu_run(seed=0)
    store = AtomicCheckpointStore()
    driver = PeriodicCheckpointDriver(
        loop=loop_b, store=store, net=net_b, optimizer=opt_b,
        ckpt_dir=tmp_path, save_interval_s=0.0, first_slice_steps=4,
    )
    stopped = {"n": 0}

    def _stop() -> bool:
        # The flag is polled once per step inside run_segment; firing on
        # the 4th poll lets the first slice complete, the driver save
        # ckpt_step_4, and the run die right after -- a mid-run crash.
        stopped["n"] += 1
        return stopped["n"] >= 4

    driver.run(total_steps=8, stop_flag=_stop)
    ckpt = tmp_path / "ckpt_step_0000000004.pt"
    assert ckpt.exists()

    # Resume into a DIFFERENTLY-seeded shell: everything must come from
    # the checkpoint (weights, optimizer state, RNG), not from the seed.
    net_c, opt_c, loop_c = _build_gpu_run(seed=123)
    restored = store.load(path=ckpt, net=net_c, optim=opt_c, scaler=None)
    assert restored["step"] == 4
    PeriodicCheckpointDriver.apply_rng(restored["extra"], loop_c)
    loop_c.run_segment(steps=4)

    ref_state = ref_net.state_dict()
    res_state = net_c.state_dict()
    assert ref_state.keys() == res_state.keys()
    for key in ref_state:
        assert torch.equal(ref_state[key], res_state[key]), key


@pytest.mark.unit
def test_sf_normuon_state_round_trips(tmp_path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("GPU mandatory for optimizer state round-trip")
    net_a, opt_a, loop_a = _build_gpu_run(seed=0)
    loop_a.run_segment(steps=3)
    store = AtomicCheckpointStore()
    path = tmp_path / "sf.pt"
    store.save(path=path, net=net_a, optim=opt_a, scaler=None, step=3, extra={})
    net_b, opt_b, _ = _build_gpu_run(seed=9)
    store.load(path=path, net=net_b, optim=opt_b, scaler=None)
    state_a = opt_a.state_dict()["state"]
    state_b = opt_b.state_dict()["state"]
    assert state_a.keys() == state_b.keys()
    checked = 0
    for pid in state_a:
        for k, v in state_a[pid].items():
            w = state_b[pid][k]
            if isinstance(v, torch.Tensor):
                assert torch.equal(v.cpu(), w.cpu()), (pid, k)
                checked += 1
            else:
                assert v == w, (pid, k)
    assert checked > 0


@pytest.mark.unit
def test_checkpoint_save_does_not_spike_vram(tmp_path) -> None:
    """Optimizer state streams to CPU: saving must not duplicate it on GPU."""
    if not torch.cuda.is_available():
        pytest.skip("GPU mandatory for peak-VRAM measurement")
    net, optim, loop = _build_gpu_run(seed=0)
    loop.run_segment(steps=2)  # populate sf_normuon x/y/z/m/v state
    torch.cuda.synchronize()
    store = AtomicCheckpointStore()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    store.save(
        path=tmp_path / "peak.pt", net=net, optim=optim, scaler=None,
        step=2, extra={},
    )
    torch.cuda.synchronize()
    save_peak_delta = torch.cuda.max_memory_allocated() - baseline
    assert save_peak_delta < 32 * 1024 * 1024, (
        f"checkpoint save allocated {save_peak_delta / 1e6:.1f} MB on GPU; "
        "optimizer state must stream to CPU (plan F0-3)"
    )


@pytest.mark.unit
def test_loop_rng_state_round_trip() -> None:
    corpus = _RngCorpus()
    loop_a = TrainLoopImpl(
        net=nn.Linear(2, 2), corpus=corpus, optimizer=torch.optim.SGD(
            nn.Linear(2, 2).parameters(), lr=0.1,
        ), schedule=None, loss_fn=CrossEntropyLoss(), grad_guard=NaNGuard(),
    )
    # Advance A's sampler, snapshot, restore into B: next draws identical.
    _ = corpus.random_batch(2, loop_a._rng)
    state = loop_a.rng_state()
    loop_b = TrainLoopImpl(
        net=nn.Linear(2, 2), corpus=corpus, optimizer=torch.optim.SGD(
            nn.Linear(2, 2).parameters(), lr=0.1,
        ), schedule=None, loss_fn=CrossEntropyLoss(), grad_guard=NaNGuard(),
    )
    loop_b.set_rng_state(state)
    xa, ya = corpus.random_batch(2, loop_a._rng)
    xb, yb = corpus.random_batch(2, loop_b._rng)
    assert np.array_equal(xa, xb) and np.array_equal(ya, yb)
