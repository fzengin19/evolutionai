# Pre-registration D — frozen before any datum exists

D changes **no design decision of C**. The oracle demotion, the imitation-only
claim, the windowed candidates, the two universes, the seedless block rule, the
no-held-out-symbols rule and every threshold not listed below carry over
verbatim. What follows corrects two formulas, closes one implementation
blocker, and fills three gaps that a generator would otherwise have to invent.

    preregistration_id: binding_recombination_prereg_d
    frozen_on: 2026-09-12
    supersedes: prereg_a, prereg_b, prereg_c (no data under any of them)
    design source: preregistration_c.md, unchanged except as stated here

---

## 1. The chance floor for model-wrong agreement is `1/F`

C used `1/(F-1)`. That is wrong for the metric as defined.

On a model-wrong example the model's top-1 is **one specific agent** among the
`F` present in the scene. The metric asks how often a query's top-1 equals that
agent, and it does **not** condition on the query also being wrong. An
independent uniform query therefore matches with probability `1/F`.

`1/(F-1)` is the floor for a different metric — agreement among the wrong
options, conditioned on the query being wrong too — which is not what is
computed anywhere in this contract. C's floor was too high and would have
failed candidates that genuinely beat chance.

G2-imitation's third condition becomes:

    agreement(query) - 1/F  >=  0.10

with `1/F` = 0.250, 0.167, 0.125 for `F` = 4, 6, 8. The other two conditions
and the `n(model wrong) >= 200` floor are unchanged from C §10.

## 2. The padding invariant is token-weighted

C asserted that a padded batch's loss equals the mean of per-example losses.
That holds only when every example has the same number of real tokens. Scenes
are `1 + 4F + 4` tokens — 21, 29 or 37 — so it does not hold here, and C's test
would have failed a correct implementation.

`CrossEntropyLoss(reduction="mean", ignore_index=-100)` reduces over
non-ignored targets, so the identity to assert is:

    padded_batch_loss  ==  sum_i(loss_sum_i) / sum_i(valid_token_count_i)

where `loss_sum_i` and `valid_token_count_i` are computed on example `i`
**without padding**. Tolerance `1e-6`.

The arithmetic mean of per-example means is **not** asserted anywhere, and a
test that asserts it is a defect. The alternative — restricting each batch to a
single `F` so the two coincide — is rejected: it would correlate batch
composition with difficulty for the whole of training.

## 3. The training objects, named

C said "the library's defaults". `TrainLoopImpl.__init__` takes `optimizer`,
`schedule`, `loss_fn` and `grad_guard` as required keyword arguments with no
defaults, so there are no defaults to take. The experiment's local composition
root constructs exactly these, and nothing else:

| role | class | arguments |
|---|---|---|
| model config | `evolutionai.config.model.ModelConfig` | as `preregistration_c.md` §8, `vocab_size=139`, `max_seq_len=64` |
| model | `evolutionai.model.builder.ModelBuilder` | built from that config |
| optimizer | `evolutionai.training.optimizer.adamw.AdamWFactory().build(net, lr=LR, weight_decay=0.0)` | `LR` from the calibration grid of §5 |
| schedule | `evolutionai.training.schedule.wsd.Wsd` | `max_lr=LR, warmup=500, plateau_end=16000, total_steps=20000` |
| loss | `evolutionai.training.losses.CrossEntropyLoss` | `reduction="mean", ignore_index=-100` |
| grad guard | `evolutionai.training.grad_guard.NaNGuardImpl` | no arguments |
| checkpoints | `evolutionai.training.checkpoint.AtomicCheckpointStore` | final step only |
| evaluation | `evolutionai.training.evaluator.EvalDriver` | on the held-out calibration stream during §5 only |
| determinism | `evolutionai.runtime.determinism.set_best_effort_determinism` | the cell's seed, before construction |
| loop | `evolutionai.training.loop.TrainLoopImpl` | the above, plus `device="cuda"`, `max_norm` at its own default, `precision_ctx=None`, `accum_steps=1` |

    weight_decay   0.0
    warmup           500 steps        (2.5% of the budget)
    plateau_end   16,000 steps        (80% of the budget, Wsd's own convention)
    total_steps   20,000
    precision     full fp32; precision_ctx=None, no autocast, no scaler
    gradient clip TrainLoopImpl's own default max_norm, recorded with the run

`AdamWFactory.build` is called with `new_params=None`, which is the single-group
path: this experiment grows nothing, so the island-seam branch is never taken.
`precision_ctx=None` is chosen rather than mixed precision because these models
are small enough that throughput is not the constraint, and fp32 removes a
source of seed-to-seed variance from a grid whose point is seed-to-seed
comparison.

Any value here that turns out not to be constructible is a **recorded failure**
with its reason, not a silent substitution.

## 4. Choosing `shortcut_tv` and `shortcut_agree`

C left the scope ambiguous. Frozen:

**Scope: per `(size, seed)`, pooled over cells.** Both are chosen on the dev
block, pooled over `d in {2, 5}` and over all `F`, separately for each
`(size, seed)` model. Per-cell selection would let the baseline identity change
with difficulty, which turns the baseline into a free parameter with eight
values; a single identity per model is what "frozen by identity" has to mean.

    shortcut_tv     argmin over the five §9.1 shortcuts of the mean TV to the
                    model, over pooled dev
    shortcut_agree  argmax over the same five of top-1 agreement with the model
                    on pooled dev examples the model gets wrong

**Tie-break:** the fixed order `presence, marginal, recency, position,
suffix_backoff`, first wins. Frozen here so it cannot be chosen later.

**If pooled dev has `n(model wrong) < 200`:** `shortcut_agree` is not
identifiable and **the agreement half of G2-imitation reports `n/a` for that
`(size, seed)`**. The TV half still runs. This is not a pass and not a failure;
it is a statement that the model was too accurate on dev to measure its errors,
which is itself worth reporting.

Both identities are written to the manifest **before any test example is
scored**, and the test scoring reads them from there.

## 5. The optimizer calibration, restated with §3's objects

Unchanged from C §8 except that the objects are now §3's:

    learning rate    3e-4, 1e-3        (the only thing that varies)
    cell             size_b, seed 0, 20,000 steps
    data             calibration-block scenes only
    selection        lowest CrossEntropyLoss on the 4,000 held-out calibration
                     scenes; exact tie -> the smaller learning rate

The winner is fixed for all nine cells and written to the manifest. If neither
learning rate trains — no reduction in held-out calibration loss over the
budget — that is the first reportable result and it is a fact about this grid,
not a licence to widen it without a new pre-registration.

## 6. Donor search terminates

C said a scene admitting no legal donor is rejected and regenerated, which
permits an unbounded loop. Frozen:

    donor candidates      enumerated deterministically in increasing agent
                          index, starting from the queried agent's index + 1
                          modulo 64
    max donor attempts    64            (the whole agent set; exhaustive)
    max scene attempts    32            per requested (condition, F, d) example
    on exhaustion         the attempt is abandoned, the failure is recorded
                          with its (condition, F, d), and the next example is
                          generated from the next generator draw

    hard stop             if abandoned attempts exceed 1% of requested
                          examples in any cell, the generator STOPS and reports
                          it as a design defect rather than emitting a
                          quietly-thinned cell

The block arithmetic predicts roughly 3 legal donors per 20 agents examined, so
64 attempts failing is a signal, not bad luck. The rejection rate is recorded
per cell either way.

Because the search is an ordered enumeration rather than a resample, generation
is reproducible from the seed alone, which is what the determinism test of
Delivery 2 checks.

## 7. What changed from C

| # | C | D |
|---|---|---|
| 1 | model-wrong chance floor `1/(F-1)` | `1/F` — the metric does not condition the query on being wrong |
| 2 | padded loss == mean of per-example means | padded loss == `sum(loss_sum_i) / sum(valid_count_i)`, token-weighted |
| 3 | "the library's defaults" for optimizer/schedule/loss/grad guard | §3 names every class and every value; `TrainLoopImpl` has no defaults to take |
| 4 | baseline selection scope unstated | per `(size, seed)`, pooled over cells; fixed tie-break; `n/a` rule when dev has too few model-wrong examples |
| 5 | donor rejection unbounded | 64 donor attempts, 32 scene attempts, recorded abandonment, 1% hard stop |

No design decision of C is changed. Every threshold not named above is C's.

## 8. Delivery 2, authorised after this file is committed

Generator, manifest and invariant tests **only**. No training, no GPU grid —
that is Delivery 3. The tests that must be green before Delivery 3 is proposed:

1. **split disjointness** — no dev/test/calibration triple appears in any
   training scene, and every symbol meets the §2 training floor;
2. **legal counterfactual donor** — the five-check pair test of C §4.2, plus
   the block conditions of C §4.1 on both members;
3. **deterministic reproduction** — the same seed produces byte-identical
   streams, twice, in separate processes;
4. **manifest hash** — the recorded `sha256` matches a regeneration;
5. **padding mask** — the token-weighted identity of §2, at `1e-6`;
6. **oracle identities** — `key_exact` accuracy 1.0, pair-flip 1.0,
   `empty_match` 0, and `recency` 1.0 at `d = 0`, on generated data with no
   model involved.

Green on all six is the condition for proposing Delivery 3, and the run stops
there for approval either way.
