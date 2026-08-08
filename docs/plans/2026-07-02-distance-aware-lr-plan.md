# Distance-aware automatic eta (d-adaptation for our NorMuon family)

Date: 2026-07-02. Status: PROPOSED (research done, awaiting approval).
Source paper: "Distance-Aware Muon: Adaptive Step Scaling for Normalized
Optimization" (arXiv 2605.18999, May 2026). Related evidence:
prodigy-plus-schedule-free REMOVED Muon support ("never really worked");
our own 2026-06-27 finding: classic D-Adaptation fights Muon because its
distance estimator assumes the applied step IS the (scaled) gradient,
while Muon/NorMuon rebuilds the direction and pins the magnitude.

## Verdict: YES, integrable -- but staged, and NOT bolted onto the
## schedule-free triple

What the paper changes: it derives the distance-estimation machinery IN
Muon's own geometry (three algorithms), so the old "D-Adapt vs Muon"
conflict is addressed at the root. All three output ONE global scalar
eta_k per step; our per-matrix RMS equalization (0.2 * eta * sqrt(m*n) /
||P_hat||_F) composes cleanly under it -- eta stops being a constant and
becomes eta_k, everything else in our update stays.

Paper's own results (GPT-124M, 5k steps, 3 seeds): DF-Muon BEATS the
tuned fixed-eta Muon (val 3.6714 vs 3.7166, +5% time). DA-Muon lands
close to tuned-fixed WITHOUT any tuning. That scale (124M) is near ours
(40M) -- the evidence transfers.

The three candidates:

| | scale rule | needs | behavior |
|---|---|---|---|
| DA-Muon | eta_k = rbar_k / sqrt(k+1); rbar_k = max distance traveled from init | nothing (no L, no d) | automatic warmup (rbar grows from ~0) THEN automatic decay (sqrt-k) -- exactly the wanted "increase early, decrease late" |
| SC-Muon | eta_k = (||m||_* - ||g - m||_*)_+ / L | Lipschitz L | fully reactive both ways; conservative in practice (worst of the three in the paper) |
| DF-Muon | 1D convex search over a majorant + monotone distance proxy d_k = max(d_k, [B_k]_+ / ||S_k||_*) | L plus 4 shape constants; x_0 and S buffers | best results; most machinery |

Why NOT inside sf_normuon's Y/Z/X triple: combining d-adaptation with
schedule-free averaging is exactly the documented failure mode
(prodigy-plus-schedule-free). The challenger is therefore a SEPARATE
optimizer (plain NorMuon direction + DA/DF scale; decay comes from the
rule itself, warmup emerges from the radius growth), competing against
sf_normuon(swept eta) in a fair A/B. No hybrid until one wins alone.

## Stages (each its own approval gate; base run is NEVER blocked)

- **Stage 0 -- eta-warmup for sf_normuon (independent quick win).**
  The paper-side gap we confirmed by measurement (2026-07-02 diag):
  our first steps fire at full magnitude; eta=0.02 thrashed from step
  ~14 and died at ~55. Implement the sf paper's own eta-ramp (linear
  0 -> eta over ~1-2k steps) as a fixed constant in the spec, applied
  inside the factory (no CLI, No Knob Creep). Locks: ramp trajectory
  test + the 0.02 diag rerun showing the early thrash is gone.
  DONE (2026-07-02, revised scope on user decision -- growth-autonomy
  work): the paper-form ramp (eta_t = eta * min(1, t/warmup), the
  c_t = eta_t^2/sum(eta_i^2) weighted averaging consuming the ramped
  value) is LIVE in `_SFNorMuonImpl`. STANDARD POLICY baked into the
  factory: ISLAND builds (freshly docked block after a growth commit)
  ramp over `NEW_BLOCK_WARMUP_STEPS = 200`; FULL-NET builds run with
  NO ramp -- deliberate deviation from the original "1-2k full-net"
  sketch, because the base eta sweep measured and committed its winner
  WITHOUT a ramp (adding one now would silently break sweep-vs-run
  consistency; a byte-exactness test locks this). The island optimizer
  is rebuilt at every commit, so each new block gets its own fresh
  ramp automatically. Locks: exact ramp-trajectory test (Z-step norm
  == 0.2*eta_t*sqrt(mn)) + full-net byte-exactness vs warmup=0 in
  `tests/unit/training/optimizer/test_sf_normuon_warmup.py`.

- **Stage 1 -- passive telemetry during the long base run (zero risk).**
  Track, per telemetry cadence: trajectory radius rbar_k = max ||x-x0||,
  the DA scale rbar_k/sqrt(k+1), and the DF distance proxy
  (S_k += w_k g_k; B_k += w_k <g_k, x0 - x_k>; d_hat = [B]_+/||S||_F).
  Cost: two extra param-size buffers (x0 copy + S, ~0.3 GB at 40M) and
  dot products -- negligible. Deliverable: "what would auto-eta have
  chosen" curve vs the committed swept eta. If the curve tracks the
  swept winner within ~2x, the estimator is trustworthy at our scale.

- **Stage 2 -- challenger A/B (experiments convention).**
  `experiments/auto_eta/<date>-da-normuon/`: DA-NorMuon (simplest, no L)
  vs sf_normuon(committed eta), 1h arms, CRN + shared_batch_plan, the
  pre-registered decision rule reused from base_eta. Safety cap:
  eta_k <= 4 * committed eta (the 0.02 blow-up bound). Our original
  challenger idea (per-region norm-matching fed with APPLIED steps, the
  2026-06-27 ThingB) may run as a third arm -- R&D mandate: at least
  one original challenger per axis.

- **Stage 3 -- DF-Muon full (only if Stage 1/2 are positive).**
  Adds the majorized 1D search; the one remaining constant (L) is
  calibrated from Stage-1 telemetry (local smoothness estimate from
  successive gradient differences). Winner (if any) is promoted by a
  deliberate spec commit, exactly like the eta-sweep winner.

## Compliance notes

- New optimizers = new `OptimizerFactory` implementations, injected;
  zero engine flags; experiments drive in-process (section 3.9-A).
- The paper applies Muon to matrices and AdamW to the rest -- identical
  to our 2D/1D split; no structural change needed.
- Memory cost of Stage 1/3 buffers is fine at 40M; revisit before any
  frozen-base growth campaign reuses this at larger scale.
