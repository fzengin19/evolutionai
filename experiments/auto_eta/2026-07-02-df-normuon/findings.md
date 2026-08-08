# Findings: DF-NorMuon (Distance-Free Muon) one-seed diagnostics

Date: 2026-07-02. Verdict: **NEGATIVE AT THIS BUDGET -- stable but
~100x too slow; the full 1091-step arm was NOT run (the 100-step
diagnostic is conclusive). Baseline sf_normuon stays.**

## Three real unit/estimation bugs found (each fixed + amended in the
## protocol before proceeding)

1. RMS/dual-norm pairing inflated the secant L by ~N (measured ~1e8):
   model frozen. Fix: plain Euclidean geometry throughout.
2. Online secant L is unusable under stochastic minibatches: dg is
   noise-dominated at small dx, L explodes (~4e11), steps freeze -- a
   deadlock. Fix: L fixed for the whole run (the paper ASSUMES L
   known), calibrated once from the first gradient and the measured
   stability edge (L = ||g_1||_F / (1e-3 * sqrt(N))).
3. The paper's ||s|| <= 1 must hold GLOBALLY: per-matrix unit-RMS
   directions give ||s||_F = sqrt(N), which inflates the majorant's
   quadratic terms by N and kills the lambda (R - d)^2 distance anchor.
   Fix: direction normalized to global unit Frobenius.

## Final diagnostic (100 steps, same init/batches as the baseline)

| beta | step-100 loss | R | d certificate | bad steps |
|---|---|---|---|---|
| 0.02 | 9.83 (best) | 3.45 | 0.136 | 0 |
| 0.05 | 10.04 | 0.78 | 0.053 | 0 |
| 0.10 | 10.12 | 0.37 | 0.025 | 0 |

Baseline sf_normuon(0.005) at the SAME step 100: **6.42**.

## Why it is slow (mechanism, measured)

Effective displacement RMS = beta*(R - proj)/sqrt(N) ~ 1e-5, ~100x
below the known-good 1e-3. The distance certificate d must certify
hundreds (Frobenius) before the anchor lifts R into a useful range,
but d grows only ~0.0014/step while steps are tiny -- a slow bootstrap
the paper's experiments evidently avoid with appendix-only machinery
(their settings mention cap, FLOOR, smoothing, grid, refinement; the
floor is likely exactly the anti-bootstrap device). Guessing those
constants costs GPU hours per guess.

## Conclusions

- The theory-form DF, honestly calibrated, does not compete with a
  swept constant eta at a 100-step-diagnostic budget on our 40M net.
- The negative is about OUR reproduction budget, not necessarily the
  method: the appendix constants are withheld from the HTML and the
  paper's GPT-124M win stands unreplicated here.
- Registered next step (distance-aware plan Stage 1): run the distance
  certificate + trajectory radius as PASSIVE TELEMETRY during the long
  base run; its real trajectory calibrates d-growth, L and a floor for
  a properly-informed retry -- without risking a single training hour.
