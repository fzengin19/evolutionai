# DF-NorMuon (Distance-Free Muon on our direction) vs sf_normuon(0.005)

Date: 2026-07-02. Status: REGISTERED (before any arm ran). Parent:
docs/plans/2026-07-02-distance-aware-lr-plan.md Stage 3, pulled forward
on user decision after the DA challenger diverged (see
../2026-07-02-da-normuon/ -- the DA feedback loop passed the stability
edge at step ~72; recorded, arm invalid).

## Challenger: DF-NorMuon (the paper's winning method, arXiv 2605.18999)

Faithful to the paper's THEORY form (the centered algorithm with
guarantees); where the appendix withholds practical constants we use
the paper's own example values and its own selection procedure, all
recorded here:

- Direction (identical to production NorMuon, unit per-element RMS per
  matrix; 1D params Adam-normalized): s_k = -direction.
- Distance certificate (D-adaptation style, in RMS geometry):
  S_{k+1} = S_k + g_k          (buffer)
  B_{k+1} = B_k - <g_k, x_k - x_0>
  d_hat   = [B]_+ / (sqrt(N) * ||S||_F)   (dual of the RMS norm)
  d_{k+1} = max(d_k, d_hat), d_0 = 0.
- Majorized 1D search (closed form -- Q_k is an explicit quadratic in
  R; no grid needed):
  Q_k(R) = beta<g, Rs - y> + (L beta^2/2)||Rs - y||^2
         + M beta L ||(1-beta)y + beta R s||^2
         + rho L beta^2 ||Rs - y||^2 + (lambda L beta^2/2)(R - d)^2
  with y = x_k - x_0, RMS norms, raw inner products.
  R_k = argmax(0, -B_R/(2 A_R)) from the quadratic coefficients.
  Update: x_{k+1} = x_0 + (1-beta) y + beta R_k s_k.
- Constants: rho = 1, lambda = 1, M = 6 (the paper's example values),
  omega_k = 1.
- L: the paper assumes L known; we estimate online with the standard
  secant rule, EMA-smoothed (0.9) -- the paper's own settings mention
  "smoothing".
  AMENDMENT (2026-07-02, from the first 100-step diagnostic, before any
  full arm): all geometry is PLAIN EUCLIDEAN (raw Frobenius norms + raw
  inner products; secant L = ||dg||_F/||dx||_F; d_hat = [B]_+/||S||_F).
  The originally registered RMS/dual pairing inflated L by ~N (measured
  ~1e8) and froze the model (loss flat across 100 steps). No N factor
  appears anywhere in the Euclidean form.
  AMENDMENT 2 (2026-07-02, second diagnostic): the online secant is
  abandoned entirely -- with stochastic minibatches dg is
  noise-dominated at small dx, so L explodes (~4e11) and the steps
  freeze (deadlock). Matching the paper's actual assumption (L KNOWN,
  deterministic theory), L is a fixed constant for the whole run,
  calibrated once from the first gradient and our measured stability
  edge: L = ||g_1||_F / (1e-3 * sqrt(N)) so a gradient-descent-like
  step ||g||/L has the known-good 1e-3 RMS. The auto behavior
  (warmup via the distance certificate, both-ways adaptation via the
  majorized search) is unchanged.
- beta: the paper selects it "by one-seed diagnostic". Same here:
  100-step diagnostics at beta in {0.02, 0.05, 0.1}; the stable one
  with the lowest step-100 loss wins; choice recorded in
  results/beta_choice.json BEFORE the full arm runs.
- SAFETY BRAKE (ours, recorded): if a step's global displacement RMS
  exceeds 2e-3 (the measured stability edge lies between 1e-3 good and
  4e-3 fatal), the displacement is scaled down to it and the event is
  logged. A brake that fires constantly = the method is not viable at
  this scale; that is reported, not hidden.

## Baseline, controls, decision rule

Identical to ../2026-07-02-da-normuon/protocol.md: the completed
sf_normuon(0.005) arm (final fixed-stream val 4.2925), same init/batch
sequence (digest 2e191c399b677d75), same pinned plan (mb 31 / 1091
steps), same fixed val stream, same tie rule (0.2% -> incumbent stays).

## Memory note

Three extra param-size fp32 buffers (x_0, S, g_prev) ~ 0.5 GB on the
40M net; fits beside the pinned mb=31 plan (measured 13.7 GB peak,
15.5 GB card).

## Outputs

results/beta_choice.json, results/df_normuon.jsonl,
results/verdict.json, findings.md.
