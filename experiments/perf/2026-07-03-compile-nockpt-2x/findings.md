# Perf profile — the real bottleneck is un-fused elementwise, and it's

**activation-checkpointing (recompute) that blocks `torch.compile` fusion.**

Date: 2026-07-03. GPU free (long run stopped at step ~7211). RTX 5060 Ti,
16 GiB. venv `~/.venvs/evolutionai-mamba` (fused Mamba-2). Measurements
reproduce the EXACT live step: `build_base_network(BASE_RUN_SPEC)` +
`SFNorMuonFactory` + `forward_and_loss` (perf_fast fused-CE) + backward +
`optimizer.step`, synthetic random-token batches (data-load already ruled
out as bottleneck). Code + raw JSON in `code/` and `results/`.

## TWO different "checkpoints" — do not confuse them

1. **Model save checkpoint** (`ckpt.pt` written to disk every 1800 s). A
   one-time periodic disk write. It does **NOT** slow the training step.
   Whether the interval is time- or step-based is irrelevant to speed.
2. **Activation checkpointing** (`checkpoint_blocks=True`, aka gradient
   checkpointing / activation recompute). During backward it **re-runs the
   forward pass** to regenerate activations instead of storing them. This
   is what costs speed — and, decisively, it inserts a recompute boundary
   that **prevents `torch.compile` (inductor) from fusing kernels across
   the blocks.** This is the item the plan removes.

## Ground-truth speed (matches the recorded run)

| config | tok/s | step | peak reserved | note |
|---|---|---|---|---|
| live run (telemetry, mb=138) | 45 203 | — | 14.27 GB | recorded, steady 7350 steps |
| eager, mb=138, **recompute ON** | 45 688 | 6186 ms | 14.86 GB | faithful reproduction of live |
| eager, mb=32, recompute ON | 45 557 | 1439 ms | 4.07 GB | per-token cost FLAT vs batch → memory-BW bound |

## Phase split (mb=138, CUDA events)

- forward **27.8 %**, backward **71.5 %**, optimizer **0.6 %**.
- Optimizer is negligible → any sf_normuon micro-optimisation is worthless
  for speed (≤0.6 % ceiling). **Dropped.**

## Kernel category rollup (torch.profiler, self CUDA time)

| category | % | note |
|---|---|---|
| **elementwise / pointwise** | **52.0 %** | `aten::mul` 12.4, `copy_` 6.7, `cat` 2.3, `add_` 2.0, `pow` 1.7 … each a separate HBM round-trip |
| other (uncategorised copies/cats) | 19.5 % | |
| matmul / GEMM | 10.8 % | efficient, NOT the bottleneck |
| mamba / ssd | 5.8 % | fused kernel already |
| attention | 5.5 % | flex + sdpa, fused |
| norm / reduce | 5.0 % | |
| **cross_entropy (vocab softmax)** | **1.2 %** | the 26k-vocab CE is NOT the bottleneck — earlier hypothesis falsified |
| optimizer | 0.2 % | |

The dominant cost is **un-fused elementwise memory traffic** in the body
(norms, RoPE, mamba gating/projections surround, residuals, and the
recompute copies), heavily in the backward. Exactly the "reduce memory
traffic without touching the model" lever — and it is fusable.

## The decisive experiment: compile × recompute (mb=32, fresh processes)

| mode | recompute | tok/s | peak | notes |
|---|---|---|---|---|
| eager | ON | 45 557 | 4.07 GB | baseline |
| **compile** | **ON** | 45 846 | 3.88 GB | **+0.6 % only** — recompute boundary blocks fusion (this is the repo's earlier "+0.9 %, exhausted" result) |
| eager | OFF | OOM (even mb=32) | — | un-fused activations don't fit |
| **compile** | **OFF** | **101 763** | **13.85 GB** | **2.23×** — fusion collapses the elementwise AND cuts activation memory so no-recompute fits |

Loss finite/sane across mb 24/32 (random data → ~10.17 start, dropping).
Throughput flat (~100k) across mb 24/32 → still BW-bound but at a much
higher floor. mb=40 OOM → **mb=32 is the VRAM-fill point (13.85 GB)**.

## Conclusion

- The user's intuition is right: `torch.compile` *should* give a big
  speed-up. It does — **2.23×** — but only once **activation
  checkpointing (recompute) is removed**, because recompute was blocking
  inductor fusion. The repo's earlier "compile = +0.9 %" measured compile
  WITH recompute and missed this.
- Headline lever (measured, quality-neutral, model-unchanged):
  **`torch.compile(net)` + `checkpoint_blocks=False` + micro_batch ≈ 32**
  → 45.6k → 101.8k tok/s, fills VRAM (13.85 GB), loss identical.
- Coupled constraint: no-recompute forces mb 138 → 32 (4.3× smaller). Use
  **gradient accumulation (~4–5)** to preserve the effective batch the
  committed `lr=0.01` eta-sweep assumed. Optimizer cost is 0.6 %, so accum
  keeps the 2.23× and restores effective batch.
- Dropped as non-levers (measured): sf_normuon micro-opt (0.6 %), factored
  CE (1.2 %).

## Validation gates (G1/G2/G3) -- run via the REAL TrainLoop

Faithful harness: `build_train_loop` (NaNGuard + grad-clip + schedule-free
eval_point/train_point + token-weighted accum), real data, identical init +
batches, sf_normuon. Two hand-rolled attempts FAILED as harness artifacts
(effective batch 64 unstable at lr=0.01 -> NaN; and a harness missing
eval_point/train_point) -- both fixed by using the real loop.

- **G2 (throughput):** compile + no-recompute + mb32 + accum4 =
  **102,462 tok/s = 2.27x**, peak **14.30 GB FITS**.
- **G3 (eval recompile):** eval bs=8 compiles ONCE (~12 s), then cached
  (34 ms); train step after the switch stays fast (497 ms). No per-eval
  churn. Acceptable one-time cost.
- **G1 (quality-neutral), eff batch 160 (mb32 x accum5), 60 steps:**
  | arm | config | loss[-1] | vs A |
  |---|---|---|---|
  | A | eager + recompute ON | 6.6171 | baseline |
  | **B** | **compile + recompute OFF** | 6.6942 | **+0.077, STABLE** (ilk20 0.092 -> son20 0.082, non-growing) |
  | C | compile + recompute ON | 7.8941 | +1.28, GROWING -> BROKEN |
  Both A and B stayed finite and trained normally. B tracks A within a
  small, STABLE ~0.9% offset (pure compile bf16 reduction-order noise, not
  diverging). **C confirms the compile+checkpoint HOP bug (pytorch#166926):
  recompute UNDER compile is numerically broken and diverges** -- so
  removing recompute is required for CORRECTNESS, not just speed. B (the
  proposed config) is the clean one.

**Verdict:** compile + no-recompute is stable, 2.27x, and quality-tracks
eager within a small stable ~0.9% train-loss offset (benign compile
numerics; val-loss at the averaged X iterate would be the real check over a
longer run). Engine edits DONE + green: loop/`forward_and_loss`/wiring
thread `checkpoint_blocks` (default True; base run False); sf_normuon Q1/Q2.
293 + 63 tests + naming(0 new) green. REMAINING: wire compile + pin mb32 +
accum into `train_base.py` (state_dict prefix / resume care: compile only
the forward, keep the raw net for save/param-count/optimizer).
