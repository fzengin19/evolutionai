"""Measure one arm of the compile+recompute experiment (see protocol.md).

Usage (run each arm in a FRESH process from the mamba venv):
    ~/.venvs/evolutionai-mamba/bin/python \
        experiments/perf/2026-07-03-compile-recompute/code/measure.py A0

Arms: A0 baseline | A1 no-checkpoint | A2 per-block compile | A3 both |
A4 whole-forward compile (checkpoint INSIDE the compiled region, handled
by dynamo as a higher-order op) | A5 per-block compile + the
pytorch#166926 lru-cache workaround for the checkpoint/compile graph
mismatch. The engine is never edited: every override lands on the
experiment's OWN net instance (bound-method compile keeps MaskedBlock
isinstance dispatch intact).
"""

from __future__ import annotations

import sys
import time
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
WARMUP_STEPS = 8  # covers torch.compile in the compile arms
TIMED_STEPS = 20
ARMS = ("A0", "A1", "A2", "A3", "A4", "A5")


class _RandomCorpus:
    """Random tokens matching the (B, T) int64 contract; CRN across arms."""

    def __init__(self, vocab_size: int, seq_len: int) -> None:
        self.vocab_size = vocab_size
        self.seq_len = seq_len

    def random_batch(self, batch_size: int, rng):
        del rng, batch_size
        x = torch.randint(0, self.vocab_size, (MICRO_BATCH, self.seq_len))
        y = torch.roll(x, shifts=-1, dims=1)
        return x.numpy().astype("int64"), y.numpy().astype("int64")

    def set_seq_len(self, n: int) -> None:
        self.seq_len = n


def _disable_checkpointing(net) -> None:
    """Force checkpoint_blocks=False on THIS instance regardless of caller."""
    original = net.forward

    def forward_without_checkpoint(
        tokens, targets=None, return_hidden=False, checkpoint_blocks=False,
    ):
        del checkpoint_blocks
        return original(
            tokens, targets=targets, return_hidden=return_hidden,
            checkpoint_blocks=False,
        )

    net.forward = forward_without_checkpoint


def _compile_blocks(net) -> None:
    """Compile each block's bound forward in place (class identity kept)."""
    for blk in net.blocks:
        blk.forward = torch.compile(blk.forward)


def main() -> int:
    arm = sys.argv[1] if len(sys.argv) > 1 else ""
    if arm not in ARMS:
        print(f"usage: measure.py {{{'|'.join(ARMS)}}}", file=sys.stderr)
        return 2
    if not torch.cuda.is_available():
        print("CUDA required", file=sys.stderr)
        return 2

    spec = BASE_RUN_SPEC
    torch.manual_seed(spec.torch_seed)
    net = build_base_network(spec).to("cuda")
    if arm in ("A1", "A3"):
        _disable_checkpointing(net)
    if arm in ("A2", "A3", "A5"):
        _compile_blocks(net)
    if arm == "A4":
        # Checkpoint stays INSIDE the compiled region: dynamo traces
        # torch.utils.checkpoint(use_reentrant=False) as a higher-order op
        # and the compiler owns the recompute, avoiding the graph-mismatch
        # CheckpointError seen in A2 (checkpoint OUTSIDE compile).
        net.forward = torch.compile(net.forward)
    if arm == "A5":
        # pytorch#166926 workaround: stop lru-cache reordering so forward
        # and checkpoint-recompute pick the SAME compiled graph.
        torch._C._dynamo.eval_frame._set_lru_cache(False)

    optimizer = SFNorMuonFactory().build(
        net, lr=float(spec.lr), new_params=None,
        weight_decay=float(spec.weight_decay),
    )
    loop = build_train_loop(
        net=net,
        corpus=_RandomCorpus(spec.vocab_size, spec.seq_len),
        optimizer=optimizer,
        schedule=None,
        loss_fn=CrossEntropyLoss(),
        grad_guard=NaNGuard(),
        device="cuda",
        amp_dtype="bf16",
        perf_fast=bool(spec.perf_fast),
    )

    t0 = time.perf_counter()
    loop.run_segment(steps=WARMUP_STEPS)
    torch.cuda.synchronize()
    warmup_s = time.perf_counter() - t0

    torch.cuda.reset_peak_memory_stats()
    t1 = time.perf_counter()
    loop.run_segment(steps=TIMED_STEPS)
    torch.cuda.synchronize()
    timed_s = time.perf_counter() - t1

    steps_per_s = TIMED_STEPS / timed_s
    tok_per_s = steps_per_s * MICRO_BATCH * spec.seq_len
    peak_gib = torch.cuda.max_memory_allocated() / 2**30
    line = (
        f"{arm}  steps/s={steps_per_s:.4f}  tok/s={tok_per_s:,.0f}  "
        f"peak_vram={peak_gib:.2f}GiB  warmup={warmup_s:.1f}s"
    )
    print(line)
    out = PROJECT_ROOT / "experiments/perf/2026-07-03-compile-recompute/results/arms.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
