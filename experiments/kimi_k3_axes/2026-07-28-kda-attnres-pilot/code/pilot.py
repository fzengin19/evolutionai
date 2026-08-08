"""Run the KDA / AttnRes pilot: 4 arms x N seeds, CRN-paired, dev-CE metric.

Run from the repo root (the dated folder has dashes, so it is not an importable
package -- same sys.path pattern as the growth_surrogate accept scripts)::

    python experiments/kimi_k3_axes/2026-07-28-kda-attnres-pilot/code/pilot.py \
        --steps 600 --seeds 3

The experiment DRIVES the engine: it builds ``MindNetwork`` through the real
``ModelBuilder`` with injected ``block_specs`` and runs its own tiny step loop.
Nothing in ``evolutionai/`` is patched, subclassed or flagged.

CRN: for a given seed every arm sees the identical weight-init seed, the
identical window starts in the identical order, and the identical optimiser
settings. The only difference between arms is the axis kinds.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

for _p in (str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from arms import ARMS, CONTROL, N_LAYERS, block_specs  # noqa: E402
from injected_registry import pilot_registry  # noqa: E402

from evolutionai.core.types.kuark import AxisKind, KuarkConfig  # noqa: E402
from evolutionai.model.builder import ModelBuilder  # noqa: E402

REPO = Path(__file__).resolve().parents[4]
RESULTS = Path(__file__).resolve().parent.parent / "results"
TRAIN_BIN = REPO / "data" / "data.bin"
DEV_BIN = REPO / "data" / "dev.bin"

VOCAB = 26112
DIM = 256
N_HEADS = 4
HEAD_DIM = 64
SEQ = 256
BATCH = 16
EVAL_BATCHES = 24
# A live process already holds ~8.8 GB of the 16 GB card; this pilot is sized
# to fit beside it rather than to fill VRAM. Stated in the protocol.
TRAIN_REGION = 400_000_000  # tokens of data.bin actually touched


def _config() -> KuarkConfig:
    return KuarkConfig(
        position_kind=AxisKind.POSITION,
        attention_kind=AxisKind.ATTENTION,
        ffn_kind=AxisKind.FFN,
        norm_kind=AxisKind.NORM,
        cross_kind=AxisKind.CROSS,
        n_layers=N_LAYERS,
        dim=DIM,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
        ffn_hidden_dim=2 * DIM,
        vocab_size=VOCAB,
        max_seq_len=SEQ,
    )


class _Corpus:
    """uint16 token memmap with deterministic windows (CRN-friendly)."""

    def __init__(self, path: Path, region: int) -> None:
        raw = np.memmap(path, dtype=np.uint16, mode="r")
        self.arr = np.asarray(raw[: min(region, len(raw))])
        self.max_start = len(self.arr) - SEQ - 2
        self._off = np.arange(SEQ + 1, dtype=np.int64)

    def batch(self, starts: np.ndarray, device: torch.device):
        win = np.asarray(self.arr[starts[:, None] + self._off[None, :]], dtype=np.int64)
        t = torch.from_numpy(win).to(device, non_blocking=True)
        return t[:, :-1], t[:, 1:]


def _lr_at(step: int, total: int, peak: float) -> float:
    warm = max(1, total // 20)
    if step < warm:
        return peak * (step + 1) / warm
    prog = (step - warm) / max(1, total - warm)
    return peak * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))


@torch.no_grad()
def _dev_ce(net, dev: _Corpus, device: torch.device, seed: int) -> float:
    net.eval()
    rng = np.random.default_rng(10_000 + seed)  # same dev windows for every arm
    starts = rng.integers(0, dev.max_start, size=EVAL_BATCHES * BATCH)
    total, n = 0.0, 0
    for i in range(EVAL_BATCHES):
        x, y = dev.batch(starts[i * BATCH : (i + 1) * BATCH], device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = net(x)
        total += F.cross_entropy(
            logits.float().reshape(-1, VOCAB), y.reshape(-1)
        ).item()
        n += 1
    net.train()
    return total / n


def run_arm(arm: str, seed: int, steps: int, train: _Corpus, dev: _Corpus,
            device: torch.device) -> dict:
    torch.manual_seed(seed)  # CRN: identical init across arms for this seed
    net = (
        ModelBuilder(registry=pilot_registry())
        .build(_config(), block_specs=block_specs(arm))
        .to(device)
    )
    n_params = sum(p.numel() for p in net.parameters())

    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, betas=(0.9, 0.95),
                            weight_decay=0.1)
    rng = np.random.default_rng(seed)  # CRN: identical window order across arms
    starts = rng.integers(0, train.max_start, size=steps * BATCH)

    t0 = time.perf_counter()
    net.train()
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = _lr_at(step, steps, 1e-3)
        x, y = train.batch(starts[step * BATCH : (step + 1) * BATCH], device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = net(x)
        loss = F.cross_entropy(logits.float().reshape(-1, VOCAB), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

    wall = time.perf_counter() - t0
    ce = _dev_ce(net, dev, device, seed)
    del net, opt
    torch.cuda.empty_cache()
    return {"arm": arm, "seed": seed, "dev_ce": ce, "params": n_params,
            "wall_s": round(wall, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("GPU-mandatory: this pilot needs CUDA")
    device = torch.device("cuda")
    RESULTS.mkdir(parents=True, exist_ok=True)

    train = _Corpus(TRAIN_BIN, TRAIN_REGION)
    dev = _Corpus(DEV_BIN, 1 << 30)

    rows: list[dict] = []
    # Arm count is part of the name: a rerun with a different arm set must NOT
    # land on the same file (an early rerun silently truncated the 4-arm
    # results; they were recovered from the stdout log). Refuse to overwrite.
    out = RESULTS / f"pilot_{len(ARMS)}arms_steps{args.steps}_seeds{args.seeds}.jsonl"
    if out.exists() and out.stat().st_size > 0:
        raise SystemExit(f"refusing to overwrite existing results: {out}")
    with out.open("w") as fh:
        for seed in range(args.seeds):
            for arm in ARMS:
                row = run_arm(arm, seed, args.steps, train, dev, device)
                rows.append(row)
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                print(f"seed{seed} {arm:14s} dev_ce={row['dev_ce']:.4f} "
                      f"params={row['params']:,} {row['wall_s']}s", flush=True)

    _summarise(rows, args, out)
    return 0


def _summarise(rows: list[dict], args, out: Path) -> None:
    from experiments.ab_harness.statistics import paired_bootstrap_ci

    by = {(r["arm"], r["seed"]): r["dev_ce"] for r in rows}
    seeds = sorted({r["seed"] for r in rows})
    summary = {"steps": args.steps, "seeds": args.seeds, "control": CONTROL,
               "params": {r["arm"]: r["params"] for r in rows}, "arms": {}}
    print(f"\n=== paired vs {CONTROL} (negative = better) ===")
    for arm in ARMS:
        if arm == CONTROL:
            continue
        deltas = [by[(arm, s)] - by[(CONTROL, s)] for s in seeds]
        st = paired_bootstrap_ci(deltas, n_resamples=10_000, seed=0)
        summary["arms"][arm] = {
            "deltas": deltas, "mean_delta": st.mean_delta,
            "ci_low": st.ci_low, "ci_high": st.ci_high, "p_value": st.p_value,
        }
        print(f"{arm:14s} mean {st.mean_delta:+.4f}  "
              f"CI [{st.ci_low:+.4f}, {st.ci_high:+.4f}]  p={st.p_value:.3f}")
    (out.with_suffix(".summary.json")).write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {out} and {out.with_suffix('.summary.json')}")


if __name__ == "__main__":
    raise SystemExit(main())
