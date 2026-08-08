"""Calibrate the Kosu A growth trigger from RECORDED base-run data.

`[G4 2026-08-02]` The growth trigger must fire on "loss drop + gradient
flow" (user decision), not on a token counter. That leaves one number
undecided: **how flat is flat enough?** ``PREFLIGHT_PLAN.md`` commits to
not guessing it -- it has to come off a real base-run val curve.

This tool answers three questions, in order:

1. **Why did the production saturation rule fire 0/65?** The base run's
   telemetry records the rule's own per-condition breakdown
   (``cond_min_tokens`` / ``windows_covered`` / ``cond_val_flat`` /
   ``cond_grad_balanced``), so the blocking condition is readable
   directly rather than inferred.

2. **What does the val curve actually look like inside Kosu A's
   budget?** Kosu A trains the base for 150M tokens. If the curve is
   still falling steeply there, an absolute-plateau trigger cannot fire
   no matter how it is tuned, and the trigger has to be relative.

3. **What is the noise floor of the growth phase's val signal?** The
   base phase evaluates on a ``FixedValStream`` -- the SAME dev windows
   at every eval, so two evals differ only by real model change. The
   growth phase (as wired today) draws a FRESH RANDOM batch per eval.
   That difference is a noise floor, and a threshold calibrated on the
   base curve is only transferable if the noise floor is far below the
   per-eval signal. This measures both and prints the ratio.

Question 3 needs a GPU and a trained checkpoint; 1 and 2 are pure file
reads. ``--skip-noise`` runs the cheap half.

Usage (production interpreter -- the fused mamba-2 kernel is required
to build the base net):

    ~/.venvs/evolutionai-mamba/bin/python calibrate_saturation.py \
        --run-dir runs/base/scale_5
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path
from typing import Any

# The condition flags the base saturation rule records per eval, in the
# order the rule evaluates them (scripts/train_base.py:169).
RULE_CONDITIONS = (
    "cond_min_tokens",
    "windows_covered",
    "cond_val_flat",
    "cond_grad_balanced",
)


def load_val_events(run_dir: Path) -> list[dict[str, Any]]:
    """Chronological val events from a base run's telemetry.

    Sorted by ``step`` deliberately: telemetry is append-ordered but a
    resumed run can interleave, and every downstream number here is a
    DELTA between consecutive evals -- an out-of-order pair would
    silently invert the sign.
    """
    path = run_dir / "telemetry.jsonl"
    rows: list[dict[str, Any]] = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("event") == "val" and "val_loss" in row:
                rows.append(row)
    rows.sort(key=lambda r: int(r["step"]))
    return rows


def report_rule_conditions(events: list[dict[str, Any]]) -> dict[str, int]:
    """Per-condition true-counts -- which one blocked the rule.

    A condition that is true SOMETIMES is calibrated-but-unmet; a
    condition that is NEVER true is the blocking one. This
    distinction is the whole point: "the rule never fired" is not
    evidence that the threshold is wrong until you know which clause
    held it shut.
    """
    counts = {key: sum(1 for e in events if e.get(key)) for key in RULE_CONDITIONS}
    counts["rule_fired"] = sum(1 for e in events if e.get("rule_fired"))
    return counts


def val_curve(events: list[dict[str, Any]]) -> list[tuple[int, float, float | None]]:
    """``(tokens, val_loss, drop_since_previous_eval)`` per eval."""
    out: list[tuple[int, float, float | None]] = []
    previous: float | None = None
    for event in events:
        loss = float(event["val_loss"])
        drop = None if previous is None else previous - loss
        out.append((int(event["tokens"]), loss, drop))
        previous = loss
    return out


def curve_within_budget(
    curve: list[tuple[int, float, float | None]], budget_tokens: int
) -> list[tuple[int, float, float | None]]:
    """The part of the curve Kosu A's base phase would actually see."""
    return [point for point in curve if point[0] <= budget_tokens]


def relative_slowdown(
    curve: list[tuple[int, float, float | None]],
) -> list[tuple[int, float]]:
    """``(tokens, drop / first_drop)`` -- the scale-free view.

    An ABSOLUTE flatness threshold is budget-dependent: 0.003/window is
    "plateau" after 2B tokens and "still learning fast" after 150M. The
    ratio of the current drop to the run's OWN first drop is not -- it
    starts at 1.0 by construction and decays as the curve bends, at any
    budget. This is the quantity a relative trigger would threshold.
    """
    drops = [(tokens, drop) for tokens, _loss, drop in curve if drop is not None]
    if not drops:
        return []
    _, first = drops[0]
    if first <= 0:
        return []
    return [(tokens, drop / first) for tokens, drop in drops]


# ---------------------------------------------------------------------------
# Noise floor (GPU)
# ---------------------------------------------------------------------------


def build_net_from_checkpoint(ckpt_path: Path) -> tuple[Any, Any]:
    """Rebuild the base net from the checkpoint's OWN ``run_spec``.

    The checkpoint stores the full ``BaseRunSpec`` as a dict
    (``extra["run_spec"]``), so the architecture is recovered from the
    checkpoint itself rather than re-derived from a scale profile that
    may have moved since the run. ``base_blocks`` is already a tuple of
    plain dicts in the spec itself (``base_run.py:62``), so only its
    tuple-ness has to survive the JSON-ish round trip.
    """
    import torch

    from evolutionai.config.base_run import BaseRunSpec
    from evolutionai.orchestration.wiring import build_base_network

    payload = torch.load(
        ckpt_path, map_location="cpu", weights_only=False, mmap=True
    )
    run_spec = dict(payload["extra"]["run_spec"])
    run_spec["base_blocks"] = tuple(run_spec["base_blocks"])
    known = {f.name for f in dataclasses.fields(BaseRunSpec)}
    spec = BaseRunSpec(**{k: v for k, v in run_spec.items() if k in known})
    net = build_base_network(spec)
    missing, unexpected = net.load_state_dict(payload["net_state"], strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"calibrate_saturation: state dict did not match the rebuilt net "
            f"(missing={list(missing)[:5]}, unexpected={list(unexpected)[:5]}). "
            f"The measurement would be taken on a partly-untrained model and "
            f"its noise floor would be meaningless."
        )
    return net, spec


def measure_noise_floor(
    ckpt_path: Path,
    dev_bin: Path,
    *,
    draws: int,
    batch_windows: int | None = None,
    device: str = "cuda",
) -> dict[str, float]:
    """Spread of a RANDOM-batch val estimate at the growth phase's geometry.

    Draws ``draws`` independent batches of ``spec.micro_batch`` windows
    from the dev corpus and evaluates each -- exactly what the growth
    phase's ``Evaluator.evaluate(net, corpus, steps=1)`` does at every
    round. The standard deviation across draws IS the eval-to-eval
    noise the trigger and the regression gate would see.

    Reported against the base phase's fixed-stream evaluation, whose
    eval-to-eval noise is ZERO by construction (same windows every
    time), so the two numbers are directly comparable.
    """
    import torch

    from evolutionai.data.corpus import MemmapCorpus

    net, spec = build_net_from_checkpoint(ckpt_path)
    net = net.to(device)
    net.eval()

    # ``batch_windows`` defaults to the spec's train micro_batch, but the
    # number that matters for Kosu A is what ``EvalDriver.evaluate``
    # actually asks for -- and that is HARDCODED to 4
    # (``evaluator.py:88``), not derived from any spec field. Pass
    # ``--batch-windows 4`` to measure the real production geometry.
    windows = int(batch_windows if batch_windows is not None else spec.micro_batch)
    corpus = MemmapCorpus(dev_bin, vocab_size=int(spec.vocab_size))
    corpus.set_seq_len(int(spec.seq_len))
    corpus.batch_size = windows

    from evolutionai.training.loop import forward_and_loss
    from evolutionai.training.losses import CrossEntropyLoss

    # The same forward path, loss and autocast dtype the base phase's
    # fixed-stream eval uses -- otherwise the two numbers would not be
    # on the same scale and the signal/noise comparison would be void.
    loss_fn = CrossEntropyLoss()
    # One generator across all draws: successive draws must be
    # INDEPENDENT, which is exactly what the growth phase's
    # eval-per-round does. Re-seeding per draw would measure zero.
    import numpy as np

    rng = np.random.default_rng(0)
    losses: list[float] = []
    with torch.no_grad():
        for _ in range(draws):
            x_np, y_np = corpus.random_batch(windows, rng)
            x = torch.as_tensor(x_np, device=device, dtype=torch.long)
            y = torch.as_tensor(y_np, device=device, dtype=torch.long)
            out, _ = forward_and_loss(
                net, x, y,
                perf_fast=bool(spec.perf_fast),
                loss_fn=loss_fn,
                autocast_dtype=torch.bfloat16,
                device=device,
            )
            losses.append(float(out.scalar))

    mean = sum(losses) / len(losses)
    var = sum((v - mean) ** 2 for v in losses) / max(1, len(losses) - 1)
    sigma = math.sqrt(var)
    return {
        "draws": float(len(losses)),
        "batch_windows": float(windows),
        "seq_len": float(spec.seq_len),
        "mean": mean,
        "sigma_single_eval": sigma,
        "min": min(losses),
        "max": max(losses),
    }


def per_window_losses(
    net: Any, spec: Any, dev_bin: Path, *, n_windows: int, chunk: int, device: str
) -> "Any":
    """Loss of EVERY window, one number per window, on a FIXED window set.

    The windows are drawn once from a fixed seed and reused for every
    net passed in, so two nets are scored on exactly the same text.
    That is what makes the difference between them a PAIRED
    measurement: whatever makes a window intrinsically hard cancels.
    """
    import numpy as np
    import torch

    from evolutionai.data.corpus import MemmapCorpus

    corpus = MemmapCorpus(dev_bin, vocab_size=int(spec.vocab_size))
    corpus.set_seq_len(int(spec.seq_len))
    rng = np.random.default_rng(12345)
    starts = rng.integers(0, corpus.max_window_start() + 1, size=int(n_windows))

    out: list[float] = []
    net.eval()
    with torch.no_grad():
        for begin in range(0, len(starts), chunk):
            x_np, y_np = corpus.batch_from_starts(starts[begin : begin + chunk])
            x = torch.as_tensor(x_np, device=device, dtype=torch.long)
            y = torch.as_tensor(y_np, device=device, dtype=torch.long)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = net(x)
            per_token = torch.nn.functional.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                y.reshape(-1),
                reduction="none",
            ).reshape(y.shape)
            out.extend(per_token.mean(dim=1).tolist())
    return out


def paired_delta_report(
    run_dir: Path, dev_bin: Path, *, n_windows: int, chunk: int, device: str = "cuda"
) -> None:
    """How large must the fixed val set be to RESOLVE a real change?

    Scores the two newest checkpoints on the SAME windows and looks at
    the per-window difference. The spread of that difference is what
    limits the rollback gate: a gate can only call a regression real
    when the change it is looking at is bigger than the uncertainty of
    its own estimate. Standard error falls as 1/sqrt(n), so this prints
    the error at each candidate set size and lets the size be CHOSEN
    rather than guessed.
    """
    import math as _math

    ckpts = sorted((run_dir / "checkpoints").glob("ckpt_step_*.pt"))
    if len(ckpts) < 2:
        print("    need two checkpoints for a paired measurement -- SKIPPED")
        return
    older, newer = ckpts[-2], ckpts[-1]
    print(f"    paired on {older.name} -> {newer.name}")

    net_a, spec = build_net_from_checkpoint(older)
    net_a = net_a.to(device)
    losses_a = per_window_losses(
        net_a, spec, dev_bin, n_windows=n_windows, chunk=chunk, device=device
    )
    del net_a
    import torch

    torch.cuda.empty_cache()

    net_b, _spec_b = build_net_from_checkpoint(newer)
    net_b = net_b.to(device)
    losses_b = per_window_losses(
        net_b, spec, dev_bin, n_windows=n_windows, chunk=chunk, device=device
    )
    del net_b
    torch.cuda.empty_cache()

    deltas = [a - b for a, b in zip(losses_a, losses_b)]
    n = len(deltas)
    mean_delta = sum(deltas) / n
    var = sum((d - mean_delta) ** 2 for d in deltas) / (n - 1)
    sd = _math.sqrt(var)

    mean_a = sum(losses_a) / n
    sd_a = _math.sqrt(sum((v - mean_a) ** 2 for v in losses_a) / (n - 1))

    print(f"    windows scored: {n}")
    print(f"    TRUE improvement between the two checkpoints: {mean_delta:+.4f}")
    print(f"    per-window spread of that improvement (sd): {sd:.4f}")
    print(f"    per-window spread of the RAW loss (sd): {sd_a:.4f}  <- why 4 windows is hopeless")
    print("\n    fixed-set size -> uncertainty of the measured change (1 sigma):")
    for size in (4, 32, 128, 320, 512, 1024, 2048, 4096):
        if size > n:
            continue
        err = sd / _math.sqrt(size)
        print(
            f"      {size:5d} windows ({size*int(spec.seq_len)/1000:6.0f}k token)  "
            f"+/- {err:.4f}"
        )


# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/base/scale_5"))
    parser.add_argument("--dev-bin", type=Path, default=Path("data/dev.bin"))
    parser.add_argument(
        "--budget-tokens",
        type=int,
        default=150_000_000,
        help="Kosu A's base-phase token budget (RUN_SPEC §4.7).",
    )
    parser.add_argument("--draws", type=int, default=32)
    parser.add_argument(
        "--batch-windows",
        type=int,
        default=None,
        help="Windows per eval batch. Default = spec.micro_batch; pass 4 for "
             "the geometry EvalDriver.evaluate actually uses.",
    )
    parser.add_argument("--skip-noise", action="store_true")
    parser.add_argument(
        "--paired-delta",
        action="store_true",
        help="Score two checkpoints on the SAME windows and report how big "
             "a fixed val set must be to resolve a real change.",
    )
    parser.add_argument("--paired-windows", type=int, default=4096)
    parser.add_argument("--paired-chunk", type=int, default=128)
    args = parser.parse_args()

    if args.paired_delta:
        print("[5] how big must the FIXED val set be?")
        paired_delta_report(
            args.run_dir, args.dev_bin,
            n_windows=args.paired_windows, chunk=args.paired_chunk,
        )
        return 0

    events = load_val_events(args.run_dir)
    if not events:
        print(f"no val events in {args.run_dir}/telemetry.jsonl")
        return 1

    print(f"=== {args.run_dir} -- {len(events)} val evals ===")
    counts = report_rule_conditions(events)
    print("\n[1] production saturation rule, per-condition:")
    for key in RULE_CONDITIONS:
        flag = "  <-- NEVER TRUE (this is what blocked the rule)" if counts[key] == 0 else ""
        print(f"    {key:20s} {counts[key]:3d}/{len(events)}{flag}")
    print(f"    {'rule_fired':20s} {counts['rule_fired']:3d}/{len(events)}")

    curve = val_curve(events)
    inside = curve_within_budget(curve, args.budget_tokens)
    print(f"\n[2] val curve inside Kosu A's {args.budget_tokens/1e6:.0f}M-token base budget:")
    if not inside:
        print("    (no eval lands inside the budget -- eval cadence is coarser than the budget)")
    for tokens, loss, drop in inside:
        drop_text = "-" if drop is None else f"{drop:+.4f}"
        print(f"    {tokens/1e6:8.0f}M  val={loss:.4f}  drop={drop_text}")
    tail = curve[-1]
    print(
        f"    full run ends at {tail[0]/1e6:.0f}M with val={tail[1]:.4f}, "
        f"last drop={tail[2]:+.4f}" if tail[2] is not None else ""
    )

    ratios = relative_slowdown(curve)
    print("\n[3] relative slowdown (drop / first drop) -- the scale-free trigger quantity:")
    for tokens, ratio in ratios:
        marker = "   <= inside Kosu A budget" if tokens <= args.budget_tokens else ""
        print(f"    {tokens/1e6:8.0f}M  {ratio:7.4f}{marker}")

    if args.skip_noise:
        return 0

    ckpts = sorted((args.run_dir / "checkpoints").glob("ckpt_step_*.pt"))
    if not ckpts:
        print(f"\n[4] no checkpoint in {args.run_dir}/checkpoints -- noise floor SKIPPED")
        return 0
    print(f"\n[4] noise floor of a RANDOM-batch val estimate ({ckpts[-1].name}):")
    stats = measure_noise_floor(
        ckpts[-1], args.dev_bin, draws=args.draws,
        batch_windows=args.batch_windows,
    )
    print(
        f"    {int(stats['draws'])} draws of {int(stats['batch_windows'])} x "
        f"{int(stats['seq_len'])} windows"
    )
    print(f"    mean={stats['mean']:.4f}  sigma={stats['sigma_single_eval']:.4f}")
    print(f"    min={stats['min']:.4f}  max={stats['max']:.4f}")
    print(
        "    base phase's fixed stream has sigma=0 by construction "
        "(same windows every eval)"
    )
    late_drops = [d for _t, _l, d in curve[-5:] if d is not None]
    if late_drops:
        signal = sum(late_drops) / len(late_drops)
        print(
            f"\n    SIGNAL (mean per-eval drop, last 5 evals) = {signal:.4f}\n"
            f"    NOISE  (sigma of one random-batch eval)     = "
            f"{stats['sigma_single_eval']:.4f}\n"
            f"    noise/signal = {stats['sigma_single_eval']/signal:.1f}x"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
