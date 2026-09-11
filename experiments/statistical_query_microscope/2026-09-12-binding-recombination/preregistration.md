# Pre-registration — frozen before any datum exists

Every number in this file was fixed BEFORE the generator was written, before a
model was trained, and before a query was run. Nothing here may be revised in
the light of a result. A change requires a new dated pre-registration file
recording what changed and why, and every result carries the id it was
produced under.

    preregistration_id: binding_recombination_prereg_a
    frozen_on: 2026-09-12

---

## 1. Vocabulary and families

    agent symbols per family        8
    object symbols per family       8
    relation symbols (global)       6
    families generated             40
    families -> train / dev / test 28 /  6 /  6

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

**G1 — the instrument works.** On **both** `novel_combination` and
`novel_names`, pooled over difficulty cells, for at least **2 of 3 seeds** at
at least one size:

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
