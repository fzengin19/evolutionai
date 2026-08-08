# Base eta sweep -- pre-registered protocol

Date: 2026-07-02. Status: REGISTERED (written before any arm ran).
Governed by: docs/plans/2026-07-02-base-plan.md (Phase 1, "Eta sweep
(MANDATORY)") + the experiment convention (experiments/README.md).

## Question

Which constant sf_normuon base eta minimizes the fixed-stream validation
loss on the EXACT `BASE_RUN_SPEC` architecture (dim320 / 14L / rank192 /
qk_norm ON / genesis hybrid, 39,999,220 params) within an equal-step,
~1 hour training budget per arm?

## Arms (fixed before launch)

> AMENDMENT (2026-07-02, user decision, recorded before the second arm
> ran): trimmed from 4 arms to 2 -- {0.005, 0.02}. Rationale:
> sf_normuon's per-matrix RMS-matched scaling flattens eta sensitivity,
> so a coarse 2-point comparison suffices; saves ~2 h GPU. The 0.02 arm
> REUSES the pinned plan.json (mb=31, 1091 steps) -- no re-probe -- and
> the decision rule below is UNCHANGED, applied to the two arms.

sf_normuon eta in {0.005, 0.01, 0.02, 0.04} = {0.5x, 1x, 2x, 4x} of the
factory default (0.01). Eta is set PROGRAMMATICALLY by the experiment
code (`SFNorMuonFactory().build(net, lr=eta)`); no production CLI flag
exists or is added. `weight_decay = BASE_RUN_SPEC.weight_decay` in every
arm.

## Controls

- CRN: every arm re-seeds `torch.manual_seed(BASE_RUN_SPEC.torch_seed)`
  before the fresh build (byte-identical init), samples batches through
  `TrainLoopImpl`'s deterministic sampler (fresh `default_rng(0)` per
  arm -> identical batch sequence), and evaluates the SAME fixed
  validation stream (F0-10: seed 0, 40 x 8 dev batches). The first
  train-batch digest is logged per arm as a CRN audit.
- ONE shared batch plan (autofit plan FA-3): probed ONCE through
  `experiments/ab_harness/shared_batch_plan` with the real
  `SFNorMuonFactory` footprint at `autofit_target_vram_gb = 14.0`
  (fill-VRAM mandate); the arms are architecturally identical, so one
  arm's probe bounds all four. The plan is pinned to `results/plan.json`
  BEFORE any arm runs and applied verbatim to every arm.
- Equal budget: `steps_per_arm` is computed ONCE from a short
  calibration (sec/step at the pinned plan, measured over 8 steps after
  a 4-step warmup, target 3300 s of training per arm) and is identical
  for all arms. Recorded in `results/plan.json` before any arm runs.
- Data: the manifest-pinned 20B corpus (`data/manifest.json` verified at
  launch; refusal on any mismatch). bf16 autocast + `perf_fast = True`
  (spec constants), fused-mamba2 venv (`~/.venvs/evolutionai-mamba`) --
  the same numerics the long base run will use.

## Pre-registered decision rule

- Metric: FINAL fixed-stream val loss (the last eval, at the common
  final step). Eval cadence: every 200 steps + a final eval.
- An arm is INVALID if its final val loss is non-finite or higher than
  its own first eval (diverged); invalid arms are excluded.
- Winner = the valid arm with the lowest final val loss. Tie rule: if
  the top two are within 0.2% relative, the SMALLER eta wins
  (stability).
- The winner goes to `results/winner.json` AND is committed into
  `BASE_RUN_SPEC.lr` as a deliberate spec commit (No Knob Creep change
  procedure). It is never hand-typed at launch time.

## Outputs

- `results/plan.json` -- pinned shared plan + steps_per_arm + GPU info.
- `results/eta_<value>.jsonl` -- per-arm step/val telemetry.
- `results/winner.json` -- decision + all arm finals.
- `findings.md` -- written after the run.

## Launch

    PYTHONPATH=. ~/.venvs/evolutionai-mamba/bin/python \
        experiments/base_eta/2026-07-02-sweep/code/run_sweep.py

`--smoke` runs a wiring check (2 arms x 30 steps into
`results/smoke/`); it never writes to the real results files.

## AMENDMENT 3 (2026-07-02, user decision -- 0.01 spot-check)

No third full arm. Instead a 200-step CRN-identical spot-check of
eta=0.01 (`code/run_short.py` -> `results/short_eta_0p01.jsonl`,
deliberately outside the eta_*.jsonl decision pattern). Decision rule,
registered BEFORE the run: compare fixed-stream val@200 against the
0.005 arm's anchor 5.7844 (same init, same batches, same pinned plan).
If 0.01 is NOT clearly better at step 200, 0.005 is declared the winner
and committed to BASE_RUN_SPEC.lr; a short-horizon advantage smaller
than the tie margin (0.2% relative) also goes to 0.005 (smaller eta =
stability, same tie rule as the main sweep).

## AMENDMENT 4 (2026-07-02, spot-check outcome -> full 0.01 arm)

The registered spot-check (AMENDMENT 3) came out CLEARLY in favour of
0.01: fixed-stream val@200 = 5.6323 vs the 0.005 anchor 5.7844 (2.6%
relative, far beyond the 0.2% tie margin; CRN digest identical). A
200-step horizon does not decide a multi-day run, so the 0.01 arm from
the ORIGINAL pre-registered set now runs at the FULL pinned budget
(1091 steps, same plan.json); the ORIGINAL full-arm decision rule
(lowest final fixed-stream val across ALL completed arms, 0.2% tie ->
smaller eta) makes the final call. Note: eta=0.01 puts the sf_normuon
RMS step at ~2e-3, the measured thrash edge -- exactly why the full arm
(not the spot-check) must decide.
