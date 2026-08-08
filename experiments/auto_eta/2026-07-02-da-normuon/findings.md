# Findings: DA-NorMuon vs sf_normuon(0.005)

Date: 2026-07-02. Verdict: **CHALLENGER INVALID (diverged) -- baseline
stays.**

## What happened

- Units bug found by the smoke run (fixed + amended): the DA distance
  must be measured in the geometry where the direction has unit size
  (per-element RMS); raw Frobenius is ~sqrt(40M)x larger and NaN'd by
  step 22.
- After the fix the automatic warmup worked exactly as advertised: eta
  self-ramped 8e-5 -> 7.4e-4 over 30 steps, loss 10.03 -> 8.21.
- The full arm then hit DA's structural weakness: the feedback loop
  (steps grow distance -> distance grows eta) has no loss signal in it.
  Eta crossed the known-good 1e-3 around step 40, loss bottomed at
  ~7.9 (step 50), rose while eta kept growing (rising loss still adds
  distance), thrashed at 2.8e-3 and went NaN at step 72. Killed; arm
  recorded invalid.

## Step-matched comparison (same init, same batches)

| step | sf@0.005 (diag) | DA-NorMuon | DA eta_k |
|---|---|---|---|
| 10 | 9.65 | 9.80 | 0.00014 |
| 30 | ~8.4 | 8.21 | 0.00074 |
| 50 | 7.17 | 7.91 | 0.00155 |
| 70 | ~6.7 | 9.37 | 0.00283 |
| 72 | -- | NaN | 0.0030 (cap) |

## Conclusions

- The paper itself ran a CAP SWEEP for DA-Muon -- it is not tuning-free
  in practice; our cap (3e-3) sat above the true stability edge
  (~2e-3).
- sqrt(k) damping is too weak at small k to contain the radius
  feedback at this scale.
- Next distance-aware attempt should carry a loss-aware brake (do not
  grow rbar on non-improving steps) or move to DF-Muon's certified
  search -- see ../2026-07-02-df-normuon/.
