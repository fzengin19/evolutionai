# DA-NorMuon vs sf_normuon(0.005) -- pre-registered protocol

Date: 2026-07-02. Status: REGISTERED (written before the challenger arm
ran). Parent plan: docs/plans/2026-07-02-distance-aware-lr-plan.md
(Stage 2, pulled forward on user decision: implement the paper's idea
directly and compare against the completed 0.005 arm).

## Question

Does the paper's distance-adaptive step rule (DA-Muon, arXiv
2605.18999) -- automatic warmup via trajectory-radius growth +
automatic decay via sqrt(k) -- beat our swept constant eta on the exact
BASE_RUN_SPEC architecture under identical everything-else?

## Challenger: DA-NorMuon (exact composition, fixed before launch)

The paper's scale rule composed with OUR production direction, so the
A/B isolates ONE variable (the scale-over-time policy):

- Direction (IDENTICAL to production sf_normuon's inner NorMuon):
  2D: momentum m = 0.8 m + 0.2 g -> Newton-Schulz polar ->
  column-variance normalize (beta2 = 0.95) -> P_hat, applied at unit
  per-element RMS (P_hat * sqrt(m*n) / ||P_hat||_F).
  1D: Adam-normalized (beta1 = 0.9, beta2 = 0.95, bias-corrected).
- Scale (the paper's DA rule, global scalar, kept ON-DEVICE):
  rbar_{k+1} = max(rbar_k, RMS-distance(x_k, x_0))
  eta_k = min(rbar_{k+1} / sqrt(k+1), CAP)
  AMENDMENT (2026-07-02, from the smoke run, before the real arm): the
  distance is the per-element RMS distance (||x-x0||_F / sqrt(N)), NOT
  raw Frobenius -- the rule is only self-consistent in the geometry
  where the direction has unit size (ours: unit per-element RMS). Raw
  Frobenius is ~sqrt(40M) times larger and slammed eta into the cap by
  step 2 (smoke: NaN by step 22).
  Per-element RMS of every update IS eta_k (same geometry in which our
  swept constant means 0.2 * 0.005 = 0.001).
- Constants (fixed here, never CLI): r0 = 1e-4 (initial radius seed;
  self-corrects, standard in the d-adaptation family), CAP = 3e-3
  (the 2026-07-02 diagnostic located divergence at RMS 4e-3; the cap
  sits below it, 3x above the known-good 1e-3).
- Weight decay 0.05 (spec), decoupled, scaled by eta_k.
- NO schedule-free triple: plain iterate. Decay comes from sqrt(k),
  warmup from radius growth -- this IS the paper's mechanism.
- The optimizer lives in this experiment's code/ until it wins;
  promotion into evolutionai/ is a separate deliberate commit.

## Baseline (already run, reused verbatim)

sf_normuon, constant eta = 0.005: the completed base_eta arm
(../../base_eta/2026-07-02-sweep/results/eta_0p005.jsonl): 1091 steps,
final fixed-stream val 4.2925, first-batch digest 2e191c399b677d75.

## Controls (identical to the base_eta sweep)

Same init seed (42), same batch sequence (sampler rng 0; digest must
equal 2e191c399b677d75 or the arm is INVALID), same pinned plan
(micro_batch 31 / seq 2048 / accum 1), same step budget (1091), same
fixed val stream (seed 0, 40 x 8), same bf16 + perf_fast, same venv.

## Pre-registered decision rule

Same as the base_eta protocol: final fixed-stream val loss; the arm is
INVALID on non-finite final val, final > first eval, steps_used != 1091,
or digest mismatch. Winner = lower final val; within 0.2% relative =
TIE, keep sf_normuon (incumbent stays on a tie). Telemetry must also
record eta_k + rbar per eval so the warmup->decay trajectory is
auditable ("did it actually warm up and decay").

## Outputs

results/da_normuon.jsonl (per-eval telemetry incl. eta_k/rbar),
results/verdict.json, findings.md.
