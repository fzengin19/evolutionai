# Direct SF-NorMuon vs EmbeddingAware -- findings

## VERDICT
**KEEP EmbeddingAware (adam_route) -- the promoted default.** SF-NorMuon
does NOT beat it head-to-head at the conclusive horizons (800, 1600).
SF is BEHIND at both budgets, so the pre-registered decision rule
(promote SF only if its CI excludes 0 in SF's favour) is not met ->
no_difference -> keep the simpler, already-promoted default.

**SF is recorded as a genuine long-horizon candidate, NOT condemned:**
its deficit is closing MONOTONICALLY with horizon, consistent with the
schedule-free equal-weight averaging penalty (X = sum Z_i / t is dominated
by early high-loss iterates at small t) washing out as the average
accumulates.

## Conclusive run (CRN-paired, seed 42, fp32, MATH SDPA, archive corpus)

Runner: `../2026-06-28-optimizer-ab/code/run_optimizer_ab.py --mode direct`.
`delta_i = val_EmbeddingAware_i - val_SFNorMuon_i` (positive => SF lower
loss => SF wins). Best LR per arm from the swept pre-pass: SF 0.02,
EmbeddingAware 0.01.

```
n=800   mean_delta=-0.1901  ci=[-0.2005, -0.1796]  p=0  verdict=no_difference
n=1600  mean_delta=-0.1039  ci=[-0.1109, -0.0972]  p=0  verdict=no_difference
```
Raw logs: `results/conclusive_800.log`, `results/conclusive_1600.log`.

## Read

- **SF behind at both budgets** (delta < 0): EmbeddingAware has the lower
  val loss. The CI is tight and excludes 0 on SF's UNFAVOURABLE side, so
  the result is decisive (no need to extend for conclusiveness -- the
  protocol's extend-clause was for a straddling CI, which did not occur).
- **Gap closing monotonically:** -0.190 @800 -> -0.104 @1600, ~45 %
  reduction when the budget doubled. This mirrors SF's behaviour vs the
  NorMuon baseline in the 2026-06-28 run (-0.92 -> -0.45 -> -0.22 @
  300/800/1600). The trend is real and in SF's favour over horizon.
- **No crossover was reached, and none is claimed.** Naively extrapolating
  the per-doubling halving would put a crossover only around several
  thousand more paired steps -- but that is speculation, not a measured
  result. Per this project's discipline (short-horizon signal is
  anti-predictive; do not over-claim an unobserved crossover), the
  verdict stands at KEEP EmbeddingAware.

## EXP-003 fence
- The fence is about NOT promoting a short-horizon artifact. Here SF was
  not promoted at EITHER budget, so there is no win to falsify. The
  budget-doubling instead CONFIRMED the direction is stable (SF behind,
  gap closing) -- not a flip.

## Honesty notes
- This does NOT condemn schedule-free. SF removes the hand-tuned LR
  SCHEDULE (a real operational simplification the user values); the cost
  at feasible horizons is ~0.1 val-loss vs the embedding-aware default.
  Whether that trade is worth it is a separate operational call, not a
  quality win for SF.
- Revisit SF as the default ONLY if a genuinely long (multi-day /
  multi-thousand-step) schedule-free-by-design run is ever wanted, and
  re-measure the crossover directly rather than extrapolating.
- Production default is unchanged: `embedding_aware` + `adam_route`.
  sf_normuon remains AVAILABLE (`--optimizer sf_normuon`, now probe-safe)
  for anyone who wants the schedule-free path, just not the default.
