# Pre-registration A — SUPERSEDED 2026-09-12 by `preregistration_b.md`

> **Nothing was ever collected under this file.** No corpus, no model, no
> query result. It is kept because the repository's rule is that a change is
> recorded in a new dated file rather than by editing the old one, and because
> the defect it carried is worth being able to read.
>
> **Why it was superseded.** Its `novel_names` condition held out agent and
> object *symbols*. A symbol absent from training keeps its embedding and
> unembedding rows at initialisation, so the model cannot select it for any
> reason connected to the relation. G1 would have failed across all nine model
> cells and the failure would have meant "this output token was never trained",
> not "the relation did not generalise". Four further defects are listed in
> `preregistration_b.md` §10.

# Pre-registration A — original text below, unmodified

Every number in this file was fixed BEFORE the generator was written, before a
model was trained, and before a query was run. Nothing here may be revised in
the light of a result. A change requires a new dated pre-registration file
recording what changed and why, and every result carries the id it was
produced under.

    preregistration_id: binding_recombination_prereg_a
    frozen_on: 2026-09-12
    amended_on: 2026-09-12 (before any datum; see "Amendments" at the end)

---

## 1. Vocabulary and families

    agent symbols per family        8
    object symbols per family       8
    relation symbols (global)       6
    families generated             40
    families -> train / dev / test 28 /  6 /  6

The dev families are spent exactly once, on G0: G1 is checked there before the
test families are scored at all. A split with no stated job is a split that
gets quietly looked at.

Relations are global and shared by every family: the relation is the operator
under test, so holding out relations would hold out the task itself. Agents and
objects are family-local and no symbol belongs to two families.

    structural symbols   <bos>  ;  ?  =>
    answer vocabulary    agent symbols only
    vocab_size           40 * 16 + 6 + 4 = 650
    max_seq_len          512

## 2. Corpus

    training examples            400,000
    dev examples per cell          1,000
    test examples per cell         1,000

Test and dev examples are generated as counterfactual **pairs** (§3.1 of the
protocol), so a cell of 1,000 examples is 500 pairs. Training examples are not
paired: pairing is an evaluation control, and training on both members would
teach the control.

Generator seed: **20260912**. One seed; the corpus is a fixed object and not a
variable of the experiment.

## 3. Difficulty grid

    facts_per_scene              4, 6, 8
    distance (facts between the bound fact and the query)
                                 0, 2, 5      (clipped to facts_per_scene - 1)
    relation_distractors         1            (facts sharing the queried relation)
    object_distractors           1            (facts sharing the queried object)

3 x 3 = 9 difficulty cells, crossed with 3 split conditions (`seen`,
`novel_combination`, `novel_names`) = **27 evaluation cells**. Every reported
number is per cell; pooled numbers are reported beside them, never instead.

Chance level per cell is `1 / facts_per_scene`: 0.250, 0.167, 0.125.

`distance = 0` is a **positive control** and not a difficulty cell: the bound
fact is adjacent to the query there, so `recency` is correct by construction and
`best_shortcut` is 1.0. G1 and G2 are computed over `distance in {2, 5}` only,
and the run stops if `recency` scores anything but 1.0 at `distance = 0`.

## 4. Model grid

`evolutionai.config.model.ModelConfig`, three sizes:

| id | dim | n_heads | head_dim | n_layers |
|---|---:|---:|---:|---:|
| `size_a` | 128 | 4 | 32 | 2 |
| `size_b` | 256 | 4 | 64 | 4 |
| `size_c` | 384 | 6 | 64 | 6 |

    vocab_size    650
    max_seq_len   512
    seeds         0, 1, 2
    cells         3 sizes x 3 seeds = 9 runs

A (size, seed) cell that fails to construct or fails to train is recorded as a
failure with its reason. It is never replaced by another cell and never dropped
from the denominator.

## 5. Training

    steps                    20,000        (a step budget, not a clock)
    batch size                   64
    optimizer / schedule     the library's own defaults, recorded with the run
    early stopping           none
    checkpoint               final step only, plus the library's own cadence

No dev-set-watching stop: a stopping rule chosen while watching dev is a
hyperparameter fitted on the set the result is reported on.

## 6. Frozen model outputs

Written once per evaluation example, per (size, seed), before any query exists:

    full distribution over the answer vocabulary at the `=>` position
    top-1 / top-3 / top-5 symbols with probabilities
    rank of the true answer
    the same four for the counterfactual partner

Queries read this file. The model is not re-run to answer a question a query
raised.

## 7. Gate thresholds

Let `model`, `best_shortcut` and `query` be accuracies on the same cell.

**G0 — dev, once.** G1's condition below, evaluated on the dev families. It
must pass there before any test family is scored. A dev failure stops the run.

**G1 — the instrument works.** On **both** `novel_combination` and
`novel_names`, pooled over `distance in {2, 5}`, for at least **2 of 3 seeds**
at at least one size:

    model - best_shortcut        >= 0.25
    model pair-flip rate         >= 0.80

If G1 fails at every size, the experiment stops and reports that the task was
not learned at this grid.

**G2 — something was written down.** At least one structural query family, on
the same conditions and the same seeds that passed G1:

    recovered = (query - best_shortcut) / (model - best_shortcut)   >= 0.50

**Power floor.** Two numbers whose 95% bootstrap intervals overlap are reported
as **undecided**. Bootstrap: 10,000 resamples over pairs, not over examples,
because the members of a pair are not independent.

## 8. What may not be concluded

- No attention map, hidden-state visualisation or probing classifier is
  evidence for a mechanism. Such a picture may nominate an intervention; the
  intervention's measured effect is the evidence.
- A query that passes G2 is a **candidate**, not a primitive. Promotion is a
  separate experiment with its own pre-registration.
- A failure of G2 says a query was not found on this grid. It does not say the
  model has no explicit mechanism.

---

## 9. Amendments

Every amendment below was made **before any datum existed** — no corpus, no
model, no query result. Recorded rather than silently applied, because the
difference between "frozen" and "frozen after I looked" is the whole value of
this file.

### 2026-09-12 — three of the four open decisions, taken

1. **`suffix_backoff` is a shortcut, not a structural query.** A suffix model
   predicts what *followed* the matched suffix; the answer here requires what
   *preceded* the key. It does not use the binding, so it belongs in
   `best_shortcut` — which makes G2 strictly harder. Protocol §5 carries the
   reasoning.
2. **The dev families have a job: G0.** G1 is checked on dev before any test
   family is scored, so the test families are scored under the gate exactly
   once. The alternative was a 34/0/6 split; giving dev a stated single use is
   the stronger control.
3. **`distance = 0` is a positive control, excluded from G1 and G2.** Its
   `best_shortcut` is 1.0 by construction, so its G2 denominator is zero. It
   instead checks the apparatus: `recency` must score exactly 1.0 there or the
   run stops.

The fourth open decision — **whether one task is enough** — stands as written
in protocol §12.4: a relation whose carrier is not a literal adjacency is a
second pre-registration, not an extension of this one.

Still open, because it needs a run this delivery is not authorized to make:
**the optimizer and schedule** (protocol §12.1). The library's defaults are
recorded with the run; whether they suit a 650-token vocabulary and a 2-layer
model must be checked on one cell before the grid is committed.
