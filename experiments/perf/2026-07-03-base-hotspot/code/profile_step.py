"""Hotspot profile of ONE real base-run training step (perf plan P0/P8 follow-up).

Context: after removing every host-sync tax (profiler cadence, optimizer,
grad guard, loss deferral) the measured run speed stayed ~0.38 steps/s
with 100% GPU utilization -- the time goes into kernels, not stalls.
This script builds the EXACT base network + optimizer + precision +
batch plan the long run uses and asks torch.profiler where the step
time actually lives.

Run from the mamba venv:
    ~/.venvs/evolutionai-mamba/bin/python \
        experiments/perf/2026-07-03-base-hotspot/code/profile_step.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from evolutionai.config.base_run import BASE_RUN_SPEC  # noqa: E402
from evolutionai.orchestration.wiring import (  # noqa: E402
    build_base_network,
    build_train_loop,
)
from evolutionai.training.grad_guard import NaNGuard  # noqa: E402
from evolutionai.training.losses import CrossEntropyLoss  # noqa: E402
from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory  # noqa: E402

MICRO_BATCH = 30  # pinned autofit plan of runs/base/main
WARMUP_STEPS = 3
PROFILE_STEPS = 5


class _RandomCorpus:
    """Random tokens matching the (B, T) int64 contract."""

    def __init__(self, vocab_size: int, seq_len: int) -> None:
        self.vocab_size = vocab_size
        self.seq_len = seq_len

    def random_batch(self, batch_size: int, rng):
        del rng
        x = torch.randint(0, self.vocab_size, (batch_size, self.seq_len))
        y = torch.roll(x, shifts=-1, dims=1)
        return x.numpy().astype("int64"), y.numpy().astype("int64")

    def set_seq_len(self, n: int) -> None:
        self.seq_len = n


def main() -> int:
    if not torch.cuda.is_available():
        print("CUDA required", file=sys.stderr)
        return 2
    spec = BASE_RUN_SPEC
    torch.manual_seed(spec.torch_seed)
    net = build_base_network(spec).to("cuda")
    optimizer = SFNorMuonFactory().build(
        net, lr=float(spec.lr), new_params=None,
        weight_decay=float(spec.weight_decay),
    )
    corpus = _RandomCorpus(spec.vocab_size, spec.seq_len)

    class _FixedBatchCorpus:
        """Serve MICRO_BATCH regardless of the requested size."""

        seq_len = spec.seq_len

        def random_batch(self, batch_size: int, rng):
            return corpus.random_batch(MICRO_BATCH, rng)

        def set_seq_len(self, n: int) -> None:
            corpus.set_seq_len(n)

    loop = build_train_loop(
        net=net,
        corpus=_FixedBatchCorpus(),
        optimizer=optimizer,
        schedule=None,
        loss_fn=CrossEntropyLoss(),
        grad_guard=NaNGuard(),
        device="cuda",
        amp_dtype="bf16",
        perf_fast=bool(spec.perf_fast),
    )

    print(f"net params: {net.num_params}  micro_batch: {MICRO_BATCH}  seq: {spec.seq_len}")
    loop.run_segment(steps=WARMUP_STEPS)
    torch.cuda.synchronize()

    from torch.profiler import ProfilerActivity, profile

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    ) as prof:
        loop.run_segment(steps=PROFILE_STEPS)
        torch.cuda.synchronize()

    table = prof.key_averages().table(
        sort_by="self_cuda_time_total", row_limit=30, max_name_column_width=70,
    )
    print(table)
    out_dir = PROJECT_ROOT / "experiments/perf/2026-07-03-base-hotspot/results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "hotspot_table.txt").write_text(table, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
