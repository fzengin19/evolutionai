# Pre-registration B — SUPERSEDED 2026-09-12 by `preregistration_c.md`

> **Nothing was collected under this file either.** No corpus, no model, no
> query result.
>
> **Why it was superseded.** `key_exact` reads the generator's answer. §3
> constraint 2 guarantees the queried key occurs in exactly one fact, so
> `key_exact`'s selection set is that fact and its accuracy is **1.0 by
> construction** — and its pair-flip rate is 1.0 for the same reason. Three
> consequences, all fatal to the contract as written: G2-truth was a tautology
> rather than a finding; the falsifier ("G1 passes and no structural query
> recovers half the advantage") could never fire; and a query that is always
> right agrees with the model on **none** of the examples the model gets wrong,
> so the same query could not possibly satisfy both G2 gates.
>
> Three implementation gaps were open as well: padding and loss masking for
> variable-length scenes were unspecified; the counterfactual swap was not
> constrained to keep both members' triples in their proper blocks; and
> `epsilon = 0.01` was an unjustified behaviour parameter on a metric (total
> variation) that is perfectly well defined with zeros.
>
> `preregistration_c.md` §12 lists every change.

# Pre-registration B — original text below, unmodified


Every number here was fixed BEFORE the generator was written, before a model
was trained, and before a query was run. Nothing may be revised in the light of
a result. A change requires a new dated file recording what changed and why.

    preregistration_id: binding_recombination_prereg_b
    frozen_on: 2026-09-12
    supersedes: binding_recombination_prereg_a (no datum was collected under it)

---

## 1. Symbols

    agent symbols       64
    object symbols      64
    relation symbols     6
    structural symbols   4      <bos>  ;  ?  =>
    vocab_size         138

There are **no held-out symbols.** Every agent, object and relation token
appears in training scenes. This is the correction that produced this file: a
token absent from training keeps its embedding and unembedding rows at
initialisation, and a model cannot select it for any reason connected to the
task. What is held out is **which triples occur**, never which symbols exist.

Floor, checked by a leakage test before training: every agent token appears as
the **answer** of at least 2,000 training scenes, and every object and relation
token appears in at least 2,000 training scenes.

## 2. The triple split — deterministic, disjoint, no randomness

The triple space is `64 agents x 6 relations x 64 objects = 24,576` triples.
Each triple `(i, r, j)` is assigned to a block by a rule with no seed in it:

    block(i, r, j) = (i + 7*r + 13*j) mod 20

    blocks  0..15  ->  train         (80%)
    block      16  ->  calibration   (5%)
    block      17  ->  dev           (5%)
    blocks 18..19  ->  test          (10%)

`gcd(13, 20) = 1`, so for every fixed `(i, r)` the object index sweeps all 20
residues: every agent and every relation has triples in every block. No symbol
is confined to one block and no block is empty for any symbol.

**Calibration is a real block, not a slice of train.** The optimizer grid of §6
runs on it and on nothing else, so no optimizer decision is taken on data the
gate is later computed on.

Conditions, by the block the **queried** triple is drawn from:

| condition | queried triple | used for |
|---|---|---|
| `seen` | train block | memorisation control, carries no claim |
| `novel_combination` | test block (dev block for G0) | the experiment |

Distractor facts in every scene are drawn from the train block, always, so a
distractor never carries split information.

## 3. Scene grammar and generator constraints

    <bos>  (agent relation object ;) x F   ?  relation object  =>   -> agent

Frozen constraints, each with a leakage/sanity test attached:

1. the agents of the `F` facts are **pairwise distinct** (this is what makes the
   scene-conditional universe of §4 have exactly `F` members);
2. the queried `(relation, object)` key occurs in **exactly one** fact;
3. exactly `relation_distractors` other facts share the queried relation;
4. exactly `object_distractors` other facts share the queried object;
5. every evaluation example is generated as a **counterfactual pair** whose two
   members have an identical token multiset (§3.1 of the protocol).

Generator seed: **20260912**. Manifest: `sha256` over the generator
configuration, the sorted block assignment of all 24,576 triples, and each
emitted example stream. Written to `results/` and quoted by every report.

## 4. Two evaluation universes, and their chance levels

The two are never mixed and every reported number names the one it is in.

**U-full** — all 138 tokens, the model's own output space.

    metrics      NLL of the true agent, top-1 / top-3 / top-5, rank of truth
    chance       top-1: 1/138
    applies to   the learned model only

A query defines no probability for `;` or `?`, so it is not scored here.

**U-scene** — the `F` distinct agent symbols present in the scene, renormalised.

    metrics      accuracy, pair-flip, pair-correct, and every
                 model-versus-query comparison of §7
    chance       1/F: 0.250 (F=4), 0.167 (F=6), 0.125 (F=8)
    applies to   the model and every query

The model's U-scene distribution is its U-full distribution restricted to the
`F` agents and renormalised. No smoothing is applied to the model.

## 5. Difficulty grid

    facts_per_scene F      4, 6, 8
    distance d             0, 2, 5      (d <= F - 1; F=4 therefore has 0, 2)
    relation_distractors   1
    object_distractors     1

Difficulty cells: F=4 x {0,2} + F=6 x {0,2,5} + F=8 x {0,2,5} = **8**, crossed
with 2 conditions = **16 evaluation cells**.

`d = 0` is a **positive control, excluded from every gate**: the bound fact is
adjacent to the query, `recency` is correct by construction, `best_shortcut` is
1.0 and the G2 denominator is zero. Its job is the apparatus: `recency` must
score exactly 1.0 there or the run stops. Gates are computed over `d in {2, 5}`.

## 6. Corpus sizes

    training scenes                400,000
    dev examples per cell            2,000   (1,000 counterfactual pairs)
    test examples per cell           2,000   (1,000 counterfactual pairs)
    calibration scenes              40,000   (training) + 4,000 (held-out)

2,000 per cell rather than 1,000 so that the `n(LM wrong) >= 200` floor of
G2-imitation is reachable at a model accuracy of 0.80 rather than sitting
exactly on it.

Training scenes are **not** paired: pairing is an evaluation control, and
training on both members would teach the control.

## 7. Model grid

`evolutionai.config.model.ModelConfig` built by
`evolutionai.model.builder.ModelBuilder`:

| id | dim | n_heads | head_dim | n_layers |
|---|---:|---:|---:|---:|
| `size_a` | 128 | 4 | 32 | 2 |
| `size_b` | 256 | 4 | 64 | 4 |
| `size_c` | 384 | 6 | 64 | 6 |

    vocab_size     138
    max_seq_len     64
    seeds        0, 1, 2
    cells        3 sizes x 3 seeds = 9 runs

`max_seq_len = 64` is **derived**, not chosen: the longest scene is
`1 + 4F + 4` tokens at `F = 8`, which is `37`. 64 is the next power of two above
it. 512 would have been three quarters wasted compute per step.

**Parameter counts are not estimated in this file.** They are read from
`ModelBuilder` for each of the three sizes and written to the results manifest
**before the first training step**. A specification that guesses a parameter
count has guessed its own cost.

A (size, seed) cell that fails to construct or train is recorded as a failure
with its reason. It is never replaced and never dropped from a denominator.

## 8. Training, and the optimizer decision

    steps                    20,000        (a step budget, not a clock)
    batch size                   64
    early stopping           none

**The optimizer is decided on the calibration block and nowhere else.** A
predefined two-point grid, run once, before the real grid:

    learning rate       3e-4, 1e-3
    everything else     the library's defaults, recorded verbatim with the run
    cell                size_b, seed 0, the same 20,000-step budget
    data                calibration-block scenes only
    selection rule      lowest loss on the 4,000 held-out calibration scenes;
                        exact tie -> the smaller learning rate

The winner is then **fixed for all nine cells**. This replaces pre-registration
A's contradiction, which froze the optimizer in one section and proposed
choosing it after a trial run in another — a door left open onto the result.

## 9. Query distributions — fully specified, because TV and Spearman need them

Every query returns a distribution over **U-scene** and nothing else. One
smoothing constant for all of them, so a TV comparison is not distorted by a
per-query choice:

    epsilon = 0.01      the mass spread uniformly over the non-selected
                        members of U-scene
    selection           the selected set gets (1 - epsilon), split evenly
    tie-break           uniform over the tied set; never an index order
    empty selection     uniform over all of U-scene, and the example is
                        counted in `empty_match`, reported beside accuracy

**Shortcut bases.** Their per-cell maximum is `best_shortcut`, the gate's
denominator:

| id | selects |
|---|---|
| `presence` | nothing; uniform over U-scene |
| `marginal` | each agent weighted by its add-1 training answer frequency, restricted to U-scene and renormalised (this one does not use the epsilon rule) |
| `recency` | the agent of the **last** fact |
| `position` | the agent of the **first** fact |
| `suffix_backoff` | the continuation distribution of the longest matching prefix-suffix, up to length 4, backing off until a context with at least one training continuation exists; restricted to U-scene and renormalised; if it puts zero mass on U-scene, add-1 over U-scene |

**Structural bases:**

| id | selects |
|---|---|
| `key_exact` | the agent of the fact whose relation **and** object match |
| `key_relation` | the agents of every fact whose relation matches |
| `key_object` | the agents of every fact whose object matches |

The list may be extended only by a controlled intervention that nominates a new
carrier, recorded with that intervention and its date. It may not be extended
by looking at results and adding what fits.

## 10. The gate

Computed over `d in {2, 5}`, on `novel_combination`, per cell and pooled.

**G0 — dev, once.** G1's condition, evaluated on the dev block. It must pass
there before a single test-block example is scored. A dev failure stops the
run; it does not license a second grid.

**G1 — the instrument works.** For at least **2 of 3 seeds** at at least one
size:

    model_accuracy - best_shortcut  >=  0.25        (U-scene)
    model pair-flip rate            >=  0.80

If G1 fails at every size the experiment stops and reports that the task was not
learned at this grid. It does not proceed to explain a behaviour that does not
exist.

**G2-truth — the query is right.** At least one structural query, on the same
seeds and sizes that passed G1:

    recovered = (query_accuracy - best_shortcut) / (model_accuracy - best_shortcut)
    recovered >= 0.50

**G2-imitation — the query is wrong where the model is wrong.** Both conditions
required, of the same query:

    tv_reduction = (TV(best_shortcut, model) - TV(query, model))
                   / TV(best_shortcut, model)
    tv_reduction                              >=  0.50
    top-1 agreement on model-wrong examples   >=  0.50
    n(model wrong) in the cell                >=  200

**`n(model wrong) < 200` reports `n/a`, never a pass.** A gate that a small
denominator can satisfy is not a gate. This is the condition pre-registration A
had no number for at all, which is exactly how a conclusion gets chosen after
the fact.

**Power floor.** Two numbers whose 95% bootstrap intervals overlap are reported
**undecided**. Bootstrap: 10,000 resamples over **pairs**, not examples,
because the members of a pair are not independent.

## 11. What changed from pre-registration A

| # | defect in A | correction in B |
|---|---|---|
| 1 | `novel_names` held out atomic symbols whose output rows would never be trained; G1 would have failed for a reason unrelated to the relation | no held-out symbols; only triples are held out. A genuine compositional unseen-name test, with names built from seen sub-tokens, is a **separate pre-registration** |
| 2 | "full distribution over the answer vocabulary" with `chance = 1/F` — two incompatible universes in one file | U-full and U-scene, §4, each with its own metrics and its own chance level |
| 3 | query distributions undefined, so TV and Spearman were undefined | §9 freezes probability, smoothing, tie-break and empty-match behaviour for all eight |
| 4 | G2 gated only ground truth; imitation was reported and never gated | G2-truth and G2-imitation, §10, the second with two numeric thresholds and a power floor |
| 5 | optimizer frozen in one section, chosen after a trial run in another | §8: a two-point grid on a dedicated calibration block, frozen selection rule, winner fixed for all nine cells |
| 6 | `max_seq_len = 512` chosen, parameter counts estimated as "0.3M-4M" | §7: 64 derived from the grammar; parameter counts read from the builder and recorded before the first step |
| 7 | family split left to generator chance | §2: an arithmetic block rule with no seed, plus leakage tests and a manifest hash |

`suffix_backoff`'s move to the shortcut denominator was already taken in
`36f0fa7`, before this review and for the same reason, and stands unchanged.

## 12. What may not be concluded

- No attention map, hidden-state visualisation or probing classifier is
  evidence for a mechanism. Such a picture may nominate an intervention; the
  intervention's measured effect is the evidence.
- A query passing both G2 gates is a **candidate**, not a primitive.
- A G2 failure says no query in the pre-registered list was found on this grid.
  It does not say the model has no explicit mechanism.
- Nothing here says anything about natural text. The corpus is generated.
