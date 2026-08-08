"""Profile a representative training step on the active CUDA device.

Builds a small MindNetwork (dim 320, vocab 26000, 4 blocks) on the
GPU, runs several iterations of forward + cross-entropy + backward
+ optimizer.step under the :class:`Profiler`, and prints a hotspot
table ranked by total GPU time and another ranked by peak VRAM.

Usage::

    python scripts/run_profile.py [--steps 30] [--warmup 5] [--seed 0]

The script is the campaign-gate observability tool for runtime
costs: a campaign must not start until the per-step breakdown here
is within the project budget.

The script enforces GPU execution (it asserts
``torch.cuda.is_available()`` at start) so the printed timings come
from real CUDA events, not from a CPU fallback.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from dataclasses import dataclass

import torch

from evolutionai.core.types.kuark import AxisKind, KuarkConfig
from evolutionai.model.builder import ModelBuilder
from evolutionai.model.network import MindNetwork
from evolutionai.runtime.device import default_device
from evolutionai.runtime.memory import configure_allocator, reset_peak, vram_snapshot
from evolutionai.telemetry.profiler import Profiler

DEFAULT_VOCAB = 26_000
DEFAULT_DIM = 320
DEFAULT_BLOCKS = 4
DEFAULT_STEPS = 30
DEFAULT_WARMUP = 5


@dataclass
class ScriptArgs:
    """Parsed CLI arguments for the profile script."""

    steps: int = DEFAULT_STEPS
    warmup: int = DEFAULT_WARMUP
    seed: int = 0


def parse_args(argv: list[str] | None = None) -> ScriptArgs:
    """Parse command-line arguments into a :class:`ScriptArgs`."""
    parser = argparse.ArgumentParser(
        description="Profile a representative training step on CUDA.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_STEPS,
        help=f"Number of measured steps to run (default: {DEFAULT_STEPS}).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=DEFAULT_WARMUP,
        help=f"Number of warmup steps per label (default: {DEFAULT_WARMUP}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="RNG seed for reproducible inputs (default: 0).",
    )
    parsed = parser.parse_args(argv)
    return ScriptArgs(steps=int(parsed.steps), warmup=int(parsed.warmup), seed=int(parsed.seed))


def build_model(seed: int) -> MindNetwork:
    """Construct the representative model and move it to the active CUDA device."""
    torch.manual_seed(seed)
    config = KuarkConfig(
        position_kind=AxisKind.POSITION,
        attention_kind=AxisKind.ATTENTION,
        ffn_kind=AxisKind.FFN,
        norm_kind=AxisKind.NORM,
        cross_kind=AxisKind.CROSS,
        n_layers=DEFAULT_BLOCKS,
        dim=DEFAULT_DIM,
        n_heads=8,
        head_dim=DEFAULT_DIM // 8,
        vocab_size=DEFAULT_VOCAB,
        max_seq_len=128,
    )
    # M9: no hand-copied block_specs -- ModelBuilder's defaults already
    # produce the cold (rope/softmax/swiglu/pre_rms/none) kinds for every
    # block, byte-identical to the old literal (guarded by a builder test).
    net: MindNetwork = ModelBuilder().build(config)
    return net.to(default_device())


def run_loop(
    net: MindNetwork,
    *,
    steps: int,
    seed: int,
    profiler: Profiler,
) -> tuple[float, int]:
    """Drive ``steps`` iterations through the profiler and return
    ``(mean_loss, vocab_size)``.
    """
    device = default_device()
    generator = torch.Generator(device=device).manual_seed(seed)
    vocab_size = net.vocab_size
    seq_len = 64
    batch = 4

    inputs = torch.randint(0, vocab_size, (batch, seq_len), generator=generator, device=device)
    targets = torch.randint(0, vocab_size, (batch, seq_len), generator=generator, device=device)

    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3)
    loss_history: list[float] = []

    def _forward() -> torch.Tensor:
        return net(inputs)

    def _loss(logits: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets.view(-1),
        )

    def _backward(loss: torch.Tensor) -> None:
        loss.backward()

    def _optimizer_step() -> None:
        optimizer.step()
        optimizer.zero_grad()

    for _ in range(steps):
        logits = profiler.step(_forward, label="forward")
        loss = profiler.step(_loss, logits, label="loss")
        profiler.step(_backward, loss, label="backward")
        profiler.step(_optimizer_step, label="optimizer_step")
        loss_history.append(float(loss.detach()))

    return statistics.fmean(loss_history), vocab_size


def print_hotspot_table(profiler: Profiler) -> None:
    """Render the two hotspot tables to stdout."""
    print("\nHotspot ranking by total GPU time:")
    print(profiler.format_report(sort_by="total_ms"))

    print("\nHotspot ranking by peak VRAM delta:")
    print(profiler.format_report(sort_by="peak_mb"))


def print_top_modules(net: MindNetwork, limit: int = 5) -> None:
    """Print the top-``limit`` named sub-modules by parameter count."""
    rows: list[tuple[str, int]] = []
    for name, module in net.named_modules():
        params = sum(p.numel() for p in module.parameters(recurse=False))
        if params > 0:
            rows.append((name or "<root>", params))
    rows.sort(key=lambda row: row[1], reverse=True)
    print("\nTop sub-modules by parameter count:")
    for name, params in rows[:limit]:
        print(f"  {name:<40s} {params:>12,d} params")


def main(argv: list[str] | None = None) -> int:
    """Run the profiling session."""
    if not torch.cuda.is_available():
        print("scripts/profile.py requires a CUDA device; none was detected.", file=sys.stderr)
        return 2

    args = parse_args(argv)
    if args.steps <= 0:
        raise ValueError(f"--steps must be positive, got {args.steps}")
    if args.warmup < 0:
        raise ValueError(f"--warmup must be non-negative, got {args.warmup}")

    configure_allocator(max_split_size_mb=128)
    reset_peak()

    net = build_model(seed=args.seed)
    device = default_device()
    print(f"profile: device={device} model_dim={DEFAULT_DIM} vocab={DEFAULT_VOCAB} "
          f"blocks={DEFAULT_BLOCKS} steps={args.steps} warmup={args.warmup}")

    profiler = Profiler(warmup_steps=args.warmup)
    mean_loss, vocab_size = run_loop(net, steps=args.steps, seed=args.seed, profiler=profiler)

    print_hotspot_table(profiler)
    print_top_modules(net)
    snapshot = vram_snapshot()
    print("\nVRAM snapshot (post-loop):")
    for key, value in snapshot.items():
        if isinstance(value, float):
            print(f"  {key:<24s} {value:>12.3f}")
        else:
            print(f"  {key:<24s} {value}")

    peak_bytes = torch.cuda.max_memory_allocated()
    print(f"\nprofile: torch.cuda.max_memory_allocated = {peak_bytes / (1024 * 1024):.3f} MB")
    print(f"profile: mean cross-entropy loss over {args.steps} steps = {mean_loss:.4f}")
    print(f"profile: vocab_size={vocab_size} tokens-per-step={4 * 64}")

    rows = profiler.report(sort_by="total_ms")
    if not rows:
        print("profile: no samples were collected; check warmup/steps", file=sys.stderr)
        return 3

    print_loop_wired_summary(net, steps=args.steps, warmup=args.warmup, seed=args.seed)

    return 0


def print_loop_wired_summary(net: MindNetwork, *, steps: int, warmup: int, seed: int) -> None:
    """Demonstrate the profiler-wired TrainLoopImpl path (composition-root DI).

    The :class:`Profiler` is injected into :class:`TrainLoopImpl`
    through the ``build_train_loop`` factory so the per-step CUDA
    events + VRAM deltas land in the same bucket the manual
    per-stage loop already populates. This block is purely
    informational; the integration test
    (``tests/integration/test_profile_script.py``) continues to
    assert on the manual per-stage labels emitted above.
    """
    from evolutionai.orchestration.wiring import build_train_loop
    from evolutionai.runtime.memory import reset_peak as _reset_peak
    from evolutionai.telemetry.profiler import Profiler as _Profiler
    from evolutionai.training.grad_guard import NaNGuard
    from evolutionai.training.losses import CrossEntropyLoss
    from evolutionai.training.optimizer.adamw import AdamWFactory
    from evolutionai.training.schedule.skyladder import SkyLadder

    class _LoopCorpus:
        """Minimal in-script corpus matching the (B, T) int64 contract."""

        seq_len = 64
        batch_size = 4

        def random_batch(self, batch_size: int, rng):
            del rng
            x = torch.randint(0, net.vocab_size, (batch_size, self.seq_len), device=default_device())
            y = torch.roll(x, shifts=-1, dims=1)
            return x.cpu().numpy().astype("int64"), y.cpu().numpy().astype("int64")

        def set_seq_len(self, n: int) -> None:
            if n < 2:
                raise ValueError(f"seq_len must be >= 2, got {n}")
            self.seq_len = n

    _reset_peak()
    torch.manual_seed(seed)
    optimizer = AdamWFactory().build(net, lr=1e-3)
    schedule = SkyLadder(lr=1e-3, total_steps=steps, warmup_steps=min(warmup, max(0, steps - 1)))
    loop_profiler = _Profiler(warmup_steps=warmup)
    loop = build_train_loop(
        net=net,
        corpus=_LoopCorpus(),
        optimizer=optimizer,
        schedule=schedule,
        loss_fn=CrossEntropyLoss(),
        grad_guard=NaNGuard(),
        profiler=loop_profiler,
        slowness_watchdog=None,
        telemetry_sink=None,
        device=str(default_device()),
        # Per-step sampling is the whole point of this profile script;
        # the wiring default is a 50-step cadence to keep the training
        # hot path free of per-step device syncs.
        profile_sample_every=1,
    )
    loop.run_segment(steps=max(1, steps))

    print("\nTrainLoop-wired profiler summary (composition-root DI):")
    print(loop_profiler.format_report(sort_by="total_ms"))


if __name__ == "__main__":
    sys.exit(main())