# Pre-registration C — SUPERSEDED 2026-09-12 by `preregistration_d.md`

> **Nothing was collected under this file either.** C's *design* stands and is
> not revisited: the oracle demotion, the imitation-only claim, the windowed
> candidates, the two universes, the block rule. What D corrects are formula
> and implementation-contract errors in it.
>
> Two of them are arithmetic and would have silently biased a gate:
>
> - **`1/(F-1)` is the wrong chance floor.** On a model-wrong example the
>   model's top-1 is one *specific* agent out of the `F` in the scene. An
>   independent uniform query matches it with probability `1/F`. `1/(F-1)`
>   would be right only if the query were also conditioned on being wrong, and
>   the metric does not condition on that — so C's floor was too high and would
>   have failed candidates that beat chance.
> - **The padding identity was wrong.** Scenes are 21, 29 or 37 tokens, so a
>   padded batch's loss is the **token-weighted** mean, not the arithmetic mean
>   of per-example means. C's test would have failed on a correct
>   implementation.
>
> And one blocker: C said the experiment uses six library symbols, but
> `TrainLoopImpl.__init__` requires `optimizer`, `schedule`, `loss_fn` and
> `grad_guard` as keyword arguments with no defaults. "The library's defaults"
> does not construct them. D names the classes and every value.

# Pre-registration C — original text below, unmodified


Every number here was fixed BEFORE the generator was written, before a model
was trained, and before a query was run. Nothing may be revised in the light of
a result. A change requires a new dated file recording what changed and why.

    preregistration_id: binding_recombination_prereg_c
    frozen_on: 2026-09-12
    supersedes: prereg_a (no data), prereg_b (no data)

---

## 1. The claim under test, restated

Pre-registration B put the experiment's weight on a query that could not fail.
`key_exact` reads the generator's answer — the queried key occurs in exactly
one fact, so finding it *is* the answer — and a gate that a tautology passes
measures nothing.

So the weight moves, and the contract is now honest about which half is which:

**Not a finding, an apparatus check.** That an exact two-field key lookup
answers a task defined by an exact two-field key is arithmetic. `key_exact` is
this experiment's **oracle**: if it is not perfect, the generator or the scorer
is broken.

**The finding, if there is one.** The learned model is *not* perfect. It has a
characteristic error pattern — where it loses the binding, what it falls back
to, how its confidence moves under the counterfactual. The falsifiable question
is whether any **simple, explicit, target-blind** query reproduces **that**,
better than the shortcut controls do.

    G2-imitation is the experiment. Ground-truth accuracy is reported for
    every query and gates nothing.

## 2. Symbols

    agent symbols       64
    object symbols      64
    relation symbols     6
    structural symbols   4      <bos>  ;  ?  =>
    pad symbol           1      <pad>
    vocab_size         139

No symbol is held out. A token absent from training keeps its embedding and
unembedding rows at initialisation; what is held out is which **triples**
occur. Floor, checked before training: every agent appears as the answer of at
least 2,000 training scenes; every object and relation appears in at least
2,000 training scenes.

## 3. The triple split — deterministic, disjoint, no randomness

`64 x 6 x 64 = 24,576` triples, assigned by a rule with no seed in it:

    block(i, r, j) = (i + 7*r + 13*j) mod 20

    blocks  0..15  ->  train         (80%)
    block      16  ->  calibration   (5%)
    block      17  ->  dev           (5%)
    blocks 18..19  ->  test          (10%)

`gcd(13, 20) = 1`, so for fixed `(i, r)` the object index sweeps all 20
residues: every agent and every relation has triples in every block.

Conditions, by the block the **queried** triple is drawn from: `seen` (train
block, memorisation control, carries no claim) and `novel_combination` (test
block; dev block for G1-dev). Distractor facts come from the train block,
always.

## 4. Scene grammar, and the constraints the swap imposes

    <bos>  (agent relation object ;) x F   ?  relation object  =>   -> agent

Frozen constraints, each with a test:

1. the `F` agents are pairwise distinct;
2. the queried `(relation, object)` key occurs in **exactly one** fact;
3. exactly `relation_distractors` other facts share the queried relation;
4. exactly `object_distractors` other facts share the queried object;
5. every evaluation example is generated as a **counterfactual pair**.

### 4.1 The counterfactual swap must preserve the blocks

This was unconstrained in B and it is not a detail. The pair swaps the queried
fact's agent `a_q` with an in-scene agent `a_d` from a donor fact
`(a_d, r_d, o_d)`. Because `block()` depends on the agent index, the swap moves
**both** triples to different blocks. Both must land legally:

    block(a_d, r_q, o_q)  must be in the SAME block set as block(a_q, r_q, o_q)
    block(a_q, r_d, o_d)  must be in the TRAIN block set

The scene is therefore **constructed** to admit a legal swap, not swapped and
then checked: the queried triple is chosen first, then a donor agent and donor
triple satisfying both conditions, then the remaining facts. A scene admitting
no legal donor is rejected and regenerated, and the **rejection rate is
recorded** — a rate far from what the block arithmetic predicts is itself a
defect signal.

Both members of a pair carry the same condition label and go to the same split.
No pair straddles the dev/test boundary.

### 4.2 The pair test checks all five things

Not only the token multiset:

1. identical token multisets;
2. both members' queried triples in the same split condition;
3. the queried key occurs exactly once in both members;
4. every distractor triple of both members lies in the train block;
5. both members in the same split; no pair crosses dev/test.

## 5. Difficulty grid

    facts_per_scene F      4, 6, 8
    distance d             0, 2, 5      (d <= F - 1; F=4 therefore has 0, 2)
    relation_distractors   1
    object_distractors     1

8 difficulty cells x 2 conditions = **16 evaluation cells**.

`d = 0` is a **positive control excluded from every gate**: the bound fact is
adjacent to the query, so `recency` is correct by construction. `recency` must
score exactly 1.0 there or the run stops. Gates are computed over `d in {2, 5}`.

## 6. Corpus, batching, and the loss mask

    training scenes                400,000
    dev examples per cell            2,000   (1,000 counterfactual pairs)
    test examples per cell           2,000   (1,000 counterfactual pairs)
    calibration scenes              40,000 train + 4,000 held out

Training scenes are **not** paired; pairing is an evaluation control.

**Shape.** A scene is `1 + 4F + 4` tokens: 21, 29 or 37. Sequences are padded
on the **right** with `<pad>` to `max_seq_len = 64`.

**Loss.** Next-token cross-entropy over **every non-pad position** — the model
learns the grammar and the task together, and the U-full metric of §7 is what
that produces. Target positions corresponding to padding, and the position
after the final real token, carry the ignore index `-100`.

**The test that fixes it.** The loss of a padded batch must equal the mean of
the per-example losses computed without padding, to within `1e-6`. Padding that
leaks into the loss is invisible in every other check.

## 7. Two evaluation universes

**U-full** — all 139 tokens. NLL of the true agent, top-1/3/5, rank of truth;
top-1 chance `1/139`. **The model only**: a query assigns no probability to `;`
or `<pad>`.

**U-scene** — the `F` distinct agents present in the scene, renormalised;
chance `1/F` (0.250, 0.167, 0.125). Every model-versus-query comparison, and
every accuracy a gate reads. The model's U-scene distribution is its U-full
distribution restricted and renormalised, unsmoothed.

## 8. Model grid and training

| id | dim | n_heads | head_dim | n_layers |
|---|---:|---:|---:|---:|
| `size_a` | 128 | 4 | 32 | 2 |
| `size_b` | 256 | 4 | 64 | 4 |
| `size_c` | 384 | 6 | 64 | 6 |

    vocab_size     139
    max_seq_len     64          derived: longest scene is 1 + 4*8 + 4 = 37
    seeds        0, 1, 2
    steps       20,000          a step budget, not a clock
    batch size      64
    early stopping  none

Parameter counts are **read from `ModelBuilder` and written to the manifest
before the first training step**, never estimated here.

**The optimizer is decided on the calibration block and nowhere else.**

    learning rate    3e-4, 1e-3
    everything else  the library's defaults, recorded verbatim
    cell             size_b, seed 0, the same 20,000-step budget
    data             calibration-block scenes only
    selection        lowest loss on the 4,000 held-out calibration scenes;
                     exact tie -> the smaller learning rate

The winner is fixed for all nine cells.

## 9. Queries — natural distributions, no smoothing constant

Every query returns a distribution over **U-scene**:

    selection queries   uniform over the selected set, ZERO elsewhere
    empty selection     uniform over all of U-scene, counted in `empty_match`
    ties                uniform over the tied set, never an index order
    Spearman ties       average rank

`epsilon` is gone. Total variation is defined with zeros, Spearman is defined
with ties, and a smoothing constant chosen by nobody for no stated reason is a
behaviour parameter that would have moved every imitation number. **KL and
perplexity are deliberately not used between a query and the model**, because
those are the metrics that would have required it.

### 9.1 Shortcut bases — predictors that do not use the binding

| id | selects |
|---|---|
| `presence` | nothing; uniform over U-scene |
| `marginal` | each agent weighted by its add-1 training answer frequency, restricted to U-scene and renormalised |
| `recency` | the agent of the **last** fact |
| `position` | the agent of the **first** fact |
| `suffix_backoff` | the continuation distribution of the longest matching prefix-suffix, up to length 4, backing off until a context with at least one training continuation exists; restricted to U-scene and renormalised; add-1 over U-scene if it puts zero mass there |

### 9.2 The oracle

| id | selects |
|---|---|
| `key_exact` | the agent of the fact whose relation **and** object match |

By constraints 1-2 its selection set is a singleton and it is the answer.
`key_exact` is **not a candidate for any gate.** It is the apparatus check of
§10, G0.

### 9.3 Structural candidates — the imitation side

| id | selects |
|---|---|
| `key_relation` | the agents of every fact whose relation matches |
| `key_object` | the agents of every fact whose object matches |
| `key_window_1` | as `key_exact`, searching back at most 1 fact from the query |
| `key_window_2` | as `key_exact`, searching back at most 2 facts |
| `key_window_3` | as `key_exact`, searching back at most 3 facts |

The three windowed queries are added **here, at design time, before any datum**,
and the reason is recorded because it matters: with `key_exact` demoted to an
oracle the candidate list had nothing left that could degrade. A query that is
always right agrees with the model on none of the examples the model gets
wrong, and two single-field queries are capped at one half by the distractor
structure. A **bounded-search** key lookup is the natural target-blind family
that can fail the way a finite-context model fails — and `distance` is already
a pre-registered axis of this experiment, so the family is nominated by the
design and not by a result. The windows are `{1, 2, 3}` against distances
`{0, 2, 5}`, fixed now, never tuned.

Outside the window the key is not found and the query returns the empty-match
distribution of §9, which is uniform over U-scene. So none of these is perfect
by construction, and each one's accuracy is an empirical number.

The list may be extended only by a controlled intervention that nominates a new
carrier, recorded with that intervention and its date.

## 10. The gates

Computed over `d in {2, 5}`, on `novel_combination`, per cell and pooled.

**G0 — the apparatus.** Before anything else, and on every split:

    key_exact accuracy      == 1.0
    key_exact pair-flip     == 1.0
    key_exact empty_match   == 0
    recency accuracy at d=0 == 1.0

Any failure stops the run and is reported as a generator or scorer defect. None
of these is a result; all four are arithmetic, and that is exactly why they
detect a broken apparatus.

**G1 — the instrument works.** On dev first; test is opened only if dev passes.
For at least **2 of 3 seeds** at at least one size:

    model_accuracy - best_shortcut_accuracy  >=  0.25      (U-scene)
    model pair-flip rate                     >=  0.80

`best_shortcut_accuracy` is the per-cell maximum over §9.1 and excludes
`key_exact`. If G1 fails at every size, the experiment stops and reports that
the task was not learned at this grid.

**G2-imitation — the experiment.** Two shortcut baselines, chosen on **dev**
and **frozen by identity before a single test example is scored**:

    shortcut_tv     the §9.1 query with the lowest mean TV to the model
    shortcut_agree  the §9.1 query with the highest top-1 agreement with the
                    model on the examples the model gets wrong

They are chosen separately because they answer different questions and the
lowest-TV shortcut need not be the one that best mimics the model's errors.
Conflating them with the accuracy baseline was B's mistake.

On test, a structural candidate from §9.3 passes if **all three** hold:

    tv_reduction = (TV(shortcut_tv, model) - TV(query, model))
                   / TV(shortcut_tv, model)          >=  0.50
    agreement(query) - agreement(shortcut_agree)     >=  0.10
    agreement(query) - 1/(F - 1)                     >=  0.10
    n(model wrong) in the cell                       >=  200

`1/(F-1)` is chance agreement among the wrong options, which is the only
honest floor: on a model-wrong example the truth is excluded by construction.

**`n(model wrong) < 200` reports `n/a`, never a pass.**

**Power floor.** Two numbers whose 95% bootstrap intervals overlap are reported
**undecided**. Bootstrap: 10,000 resamples over **pairs**, not examples.

### 10.1 Ground truth is reported and gates nothing

Accuracy, pair-flip and pair-correct are reported in U-scene for the model and
every query, per cell. They are the description of the population. They are not
a gate, because the only query guaranteed to top that table is the oracle, and
an oracle topping a table is not a discovery.

## 11. The falsifier

The claim is: *the model's error structure on this relation is reproducible by
a simple target-blind query.*

It is **falsified** if G0 and G1 pass and no §9.3 candidate meets G2-imitation
with separated bootstrap intervals. That is a real result: on this task, at this
grid, none of `key_relation`, `key_object`, `key_window_{1,2,3}` describes what
the model does where it fails. It says nothing about queries nobody wrote.

It is **not** falsified by G1 failing — that says the instrument did not work
and the run stops with no claim in either direction.

A candidate may top the ground-truth table and still fail G2-imitation. That
outcome is explicitly allowed and explicitly reported: it solved the task
without explaining the model.

## 12. What changed from pre-registration B

| # | defect in B | correction in C |
|---|---|---|
| 1 | `key_exact` reads the generator's answer: accuracy and pair-flip are 1.0 by construction, so G2-truth was a tautology, the falsifier could not fire, and one query could not satisfy both gates | `key_exact` is demoted to the **apparatus oracle** of G0. Ground truth is reported and gates nothing. The falsifiable claim is G2-imitation alone |
| 2 | with the oracle demoted, the imitation side had no candidate that could degrade | `key_window_{1,2,3}` added at design time, nominated by the `distance` axis; windows fixed, never tuned |
| 3 | the imitation baseline was the accuracy baseline | `shortcut_tv` and `shortcut_agree`, chosen separately on dev and frozen by identity before test is opened |
| 4 | `epsilon = 0.01`, an unjustified behaviour parameter on a metric that is defined with zeros | removed; natural distributions, average-rank ties, and KL/perplexity ruled out because those are what would have needed it |
| 5 | padding and loss masking unspecified for variable-length scenes | §6: `<pad>` in the vocabulary, right padding to 64, `-100` on pad targets, and a test binding padded-batch loss to unpadded per-example loss at `1e-6` |
| 6 | the counterfactual swap was not constrained to keep both members' triples in their blocks | §4.1: the scene is constructed to admit a legal donor, with both block conditions stated, and the rejection rate recorded |
| 7 | the pair test checked only the token multiset | §4.2: five checks, including distractor-block membership and the dev/test boundary |

`suffix_backoff`'s place in the shortcut set, the no-held-out-symbols rule, the
two universes, the derived `max_seq_len`, the seedless block rule and the
experiment-local composition root all carry over from B unchanged.

## 13. What may not be concluded

- No attention map, hidden-state visualisation or probing classifier is
  evidence for a mechanism. It may nominate an intervention; the intervention's
  measured effect is the evidence.
- A candidate passing G2-imitation is a **candidate**, not a primitive.
- `key_exact` passing G0 is arithmetic and is never reported as a result.
- A G2-imitation failure is about this list of queries on this grid.
- Nothing here says anything about natural text. The corpus is generated.
