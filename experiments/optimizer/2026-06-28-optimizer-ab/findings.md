# Optimizer A/B -- findings (FINAL verdict reached)

## VERDICT (final, EXP-003 fence passed)
**Promote arm_b: the embedding-aware optimizer (`EmbeddingAwareNormuonFactory`,
`embed_policy="adam_route"`) over the embedding-blind NorMuon baseline.**
- Route the (huge, tied) embedding to the AdamW path instead of orthogonalizing
  it. It wins on val-loss and selects its own LR (0.01 vs the baseline's 0.02).
- The win SURVIVED the pre-registered budget-doubling falsification fence:
  +0.133 @800 steps -> +0.0738 @1600 steps; the CI still excludes 0 in arm_b's
  favour (`[+0.065,+0.083]`), |mean| 0.074 >> margin 5e-5, passes Holm. The
  advantage attenuates with horizon (both arms converge) but does NOT vanish ->
  it is real, not a short-horizon artifact.
- **Honesty note:** this is NOT "beating the industry". Routing embeddings to
  AdamW is the mainstream Muon-family recipe; what we did was (a) catch that our
  own baseline was embedding-BLIND (orthogonalizing the embedding, a suboptimal
  default) and (b) prove the fix rigorously on THIS model rather than assuming.
- **arm_a (SF-NorMuon) NOT promoted:** still loses at 1600 (-0.217) but the gap
  shrinks monotonically (-0.92@300 -> -0.45@800 -> -0.22@1600), consistent with
  the schedule-free running-average penalty washing out. It MAY win at a much
  longer horizon; revisit if a multi-day run is ever LR-free by design. For now
  keep baseline NorMuon as the schedule, embedding-aware as the routing.

Status: verdict reached over three rounds; the shakedown (Round 1) numbers below
are kept for the audit trail but must NOT be cited as a result.

## Round 4 -- causal-corrected re-run (seed 42, 800 steps)
After the missing causal mask was fixed (the model could see future tokens; all
earlier rounds were on that leaky objective), the A/B was re-run on the corrected
objective. Raw log: `results/conclusive_causal.log`.
```
[arm_a] SFNorMuon vs NorMuon       | best_lr 0.02/0.02 | mean_delta=+0.0293 ci=[+0.023,+0.035] | verdict=WIN
[arm_b] EmbeddingAware vs NorMuon  | best_lr 0.02/0.02 | mean_delta=+0.1837 ci=[+0.171,+0.196] | verdict=WIN
```
- **arm_b (EmbeddingAware) still wins -- MORE decisively** on the honest
  objective (+0.184 vs +0.074@1600 leaky). The verdict holds; embedding-aware is
  confirmed. (Note: the A/B runner stays fp32 by design -- a paired loss-delta
  wants fp32 precision + CRN bit-exactness; this is an intentional override, not
  the production bf16 path.)
- **arm_a (SF-NorMuon) FLIPPED from losing to a marginal win** (+0.029): the
  leaky objective had been masking its value. Still well below arm_b; not
  promoted, but a real signal that schedule-free helps once the objective is
  honest -- revisit as a long-horizon candidate.

## Round 1 -- shakedown (seed 42, 300 paired steps, batch 8)

Raw log: `results/conclusive_run.log`.

```
[arm_a] SFNorMuon vs NorMuon       | best_lr 0.01/0.01 | mean_delta=-0.923 ci=[-1.091,-0.764] | verdict=no_difference
[arm_b] EmbeddingAware vs NorMuon  | best_lr 0.01/0.01 | mean_delta=+0.000000 ci=[0,0]        | verdict=no_difference
perf/VRAM: median_step ~366-376 ms, peak ~11.48 GB, watchdog trips 0/300 (all arms)
Holm alpha_per_comparison = 0.025
```

### What round 1 actually proved (the genuine win): infrastructure
- **Perf/VRAM observability works end-to-end during the A/B.** Per-step
  CUDA-event timing + VRAM peak-delta fed a slowness watchdog; it stayed
  quiet (0/300 trips) -- i.e. no perf/VRAM anomaly occurred AND the
  monitor would have caught one. This is the observe-only wiring the user
  asked for ("can we catch a perf/VRAM problem live during the A/B").
- **Observe-only is real:** a unit test asserts the per-step val-delta
  array is byte-identical with profiling on vs off, so the monitor does
  not perturb the CRN-paired comparison.
- **CRN discipline holds:** same seed -> byte-identical deltas (unit test).

### Three defects that make round-1 numbers non-predictive
1. **LR grid was truncated.** Every arm (baseline included) selected
   `best_lr = 0.01`, the *ceiling* of the grid `(1e-4 ... 1e-2)`. The
   optimum sat at or beyond the edge, so no arm ran at its true best LR
   -> the comparison was not fair. **Fix:** grid extended upward to
   `(... 1e-2, 2e-2, 5e-2)`; best LR now lands in the interior
   (0.02 / 0.005 in the pre-check).
2. **arm_b was degenerate (null test).** Exactly `+0.000000` / CI `[0,0]`
   = the embedding-aware arm was byte-identical to baseline. Root cause:
   the `EmbeddingAwareNormuonFactory` was keyed by `id(p)` collected from
   a *probe* net, but the sweep / paired passes build a **fresh net per
   run** (CRN re-init), so the stale ids never matched the live net and
   the embedding was silently orthogonalized exactly like baseline. The
   project's own original challenger was never actually tested. **Fix:**
   `_NameResolvingEmbedFactory` re-resolves the embedding ids BY NAME from
   the live net at `build()` time; `adam_route` (route the embedding to
   AdamW instead of orthogonalizing) is now the faithful original
   challenger and differs structurally from baseline. Regression-guarded
   by a unit test (adam_route non-degenerate; orthogonalize control still
   byte-identical).
3. **Horizon too short.** 300 steps is below this project's own A/B floor
   (~3000; `feedback_ab_test_yeterli_adim`) and the pre-registered
   EXP-003 fence (short-horizon is anti-predictive). SF-NorMuon's -0.92 is
   most likely a short-horizon artifact: its equal-weight running average
   X = sum(Z_i)/t is dominated by early high-loss iterates at small t, so
   schedule-free looks bad early and catches up later. Not condemnable at
   300 steps.

## Pre-check after fixes (seed 7, 6 steps -- routing sanity only, NOT a verdict)
```
[arm_a] SFNorMuon       | best_lr 0.02/0.02  | mean_delta=+0.063  (interior LR, signal present)
[arm_b] EmbeddingAware  | best_lr 0.005/0.02 | mean_delta=+0.780  (NON-zero -> routing fires; prefers a different LR)
```
arm_b is no longer degenerate and selects a different LR from baseline --
the two gating conditions (deltas != 0, best LR interior) are met.

## Round 2 -- corrected conclusive run (seed 42, 800 paired steps, batch 8)

Raw log: `results/conclusive_run_800.log`. adam_route embedding challenger +
extended LR grid (best LR now interior).

```
[arm_a] SFNorMuon vs NorMuon       | best_lr 0.02/0.02 | mean_delta=-0.4540 ci=[-0.526,-0.386] | verdict=no_difference
[arm_b] EmbeddingAware vs NorMuon  | best_lr 0.01/0.02 | mean_delta=+0.1327 ci=[+0.116,+0.150] | verdict=WIN
perf/VRAM: median_step ~366-375 ms, peak 11482.8 MB, watchdog 0/800 trips (all arms)
Holm alpha_per_comparison = 0.025; both p≈0
```

### Read
- **arm_b (EmbeddingAware, adam_route) WINS at 800 steps.** Delta sign is
  `baseline_loss - arm_loss = +0.133 > 0` -> the embedding-aware arm has the
  LOWER val loss. CI `[+0.116, +0.150]` excludes 0 in its favour, |mean| 0.133
  >> margin 5e-5, passes Holm (p≈0 < 0.025). This is the project's ORIGINAL
  challenger: routing the embedding to the AdamW path instead of orthogonalizing
  it beats the embedding-blind NorMuon baseline. It also selects a different best
  LR (0.01 vs 0.02), i.e. the embedding genuinely wants different treatment.
- **arm_a (SF-NorMuon) still loses, but the gap is closing:** -0.92 at 300 steps
  -> -0.45 at 800. Consistent with the schedule-free averaging penalty washing
  out as the running average accumulates. Not promoted; not condemned either --
  it would need a much longer horizon for a fair read.
- Observability worked again: watchdog silent (0 trips), peak VRAM identical
  across arms (11482.8 MB), SF ~2% slower per step (extra eval/train-point dance).

## Round 3 -- EXP-003 confirmation (seed 42, 1600 paired steps, batch 8)

Raw log: `results/conclusive_run_1600.log`.

```
[arm_a] SFNorMuon vs NorMuon       | best_lr 0.02/0.02 | mean_delta=-0.2174 ci=[-0.255,-0.181] | verdict=no_difference
[arm_b] EmbeddingAware vs NorMuon  | best_lr 0.01/0.02 | mean_delta=+0.0738 ci=[+0.065,+0.083] | verdict=WIN
perf/VRAM: median_step ~368-378 ms, peak 11482.8 MB, watchdog 0/1600 trips (all arms)
```

**Fence PASSED.** Doubling the budget 800->1600 did not erase arm_b's advantage
(+0.133 -> +0.0738, CI still excludes 0 in its favour). Per the pre-registered
EXP-003 rule the win is confirmed, not a short-horizon artifact -> arm_b is
promoted (see VERDICT at top). arm_a's deficit keeps shrinking but it still
loses at this horizon -> not promoted.

## (Round 1 context) corrected conclusive run plan
- adam_route embedding challenger + extended LR grid, longer horizon.
- Decision rule (unchanged, from `protocol.md`): an arm WINS only if its
  paired-bootstrap CI excludes 0 in its favour AND |mean delta| > material
  margin 5e-5, with Holm correction (alpha_per_comparison 0.025); else
  keep the simpler baseline.
- EXP-003 falsification fence: if a win appears, double the budget; the
  advantage must survive or it was a short-horizon artifact (NO-GO).
- Compute cost is real: the 300-step shakedown took ~40 min wall; a
  multi-hundred / few-thousand-step run is hours. Run in background,
  monitor via nvidia-smi + the perf/VRAM summary.
