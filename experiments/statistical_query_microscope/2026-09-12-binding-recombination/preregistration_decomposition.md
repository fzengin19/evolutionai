# Pre-registration — the candidate-logit decomposition, checkpoint-only

    preregistration_id: binding_recombination_decomposition
    frozen_on:          2026-09-12
    builds on:          preregistration_trajectory.md + its section 11 amendment,
                        preregistration_vocabulary_control.md + its amendment
    status:             frozen before the analysis code is written
    test blocks:        remain closed in every arm
    claim class:        exploratory behavioural evidence, dev-only. NOT a G2 claim.
    new training:       NONE. This reads checkpoints that already exist.

## 1. The question, and why accuracy cannot answer it

The trajectory delivery established *when* behaviour appears. It cannot say
*what* appears. Accuracy and the obj/rel error ratio are both compatible with
at least two different scoring rules:

* **Additive matching** — the model scores each candidate by a sum of
  independent cue matches: "+a if the relation matches, +b if the object
  matches". The truth wins because it collects both. Nothing here binds the two
  halves of the key together; two fixed rules are applied and added.
* **Conjunction** — matching *both* is worth more than the sum of matching each.
  The two halves are combined rather than accumulated.

These produce the same accuracy, the same top-3 and the same obj/rel ratio at
many parameter settings. What separates them is an **interaction term**, which
no measurement in this lane has taken.

## 2. The four candidate classes, fixed by the generator

The generator gives exactly one relation-distractor and one object-distractor
per scene (`relation_distractors = object_distractors = 1`, `code/corpus.py`).
So every scene of `F` facts partitions its `F` agents into:

| class | definition | count |
|---|---|---|
| **T** | the truth: the agent whose fact matches the query's relation **and** object | 1 |
| **O** | the object-only distractor: matches the object, not the relation | 1 |
| **R** | the relation-only distractor: matches the relation, not the object | 1 |
| **N** | neither half matches | `F - 3` |

`F - 3` is 1, 3 and 5 at `F = 4, 6, 8`. **At `F = 4` the N cell is a single
agent**, so that shape carries the noisiest baseline; it is reported, not
dropped, and the per-shape table is what a reader checks it against.

**N is the mean of the neither-agents' logits.** That is the primary
definition and it is the "no matching cue" cell of the 2×2. The **maximum** is
computed alongside it as a **robustness check only**: if a conclusion changes
between mean-N and max-N, the conclusion is reported as unstable rather than
taken from whichever one is larger.

## 3. Logits, not probabilities

The quantity is the **raw logit at the answer position**, before any softmax
and before any restriction to the scene. `measure.freeze` returns a softmax
over the full vocabulary and `_scene_view` renormalises it over the scene's
agents; in a renormalised distribution the four cells are coupled by the
normaliser and `T - O - R + N` is not an interaction term.

A logit row carries an arbitrary additive constant. Every contrast below has
coefficients summing to zero, so that constant cancels exactly:

    object_effect   =  O - N                  (+1, -1)
    relation_effect =  R - N                  (+1, -1)
    interaction     =  T - O - R + N          (+1, -1, -1, +1)
    margin          =  T - max(O, R)          (+1, -1)

## 4. The scale problem, and the second form of every contrast

Logit scale is not comparable across checkpoints: a model's logits grow during
training, so a contrast can rise because the rule got stronger **or** because
everything got bigger. Every contrast is therefore reported twice:

1. **raw**, in logit units;
2. **scaled**, divided by the **standard deviation of that scene's
   scene-agent logits** — the spread the model itself is working in at that
   checkpoint.

A conclusion that holds in one form and not the other is reported as
scale-dependent and is not stated as a fact about the rule. Scenes whose
scene-agent logit standard deviation is below `1e-6` are excluded from the
scaled form only, and counted.

## 5. The decision rule, frozen here

**No contrast is called positive, negative or zero from a point estimate.**

For each (arm, size, seed, checkpoint, probe set, contrast), the per-scene
values are aggregated by a **paired bootstrap**: scenes are resampled with
replacement, `B = 10,000` times, the mean is taken each time, and the
**95% interval is the 2.5th and 97.5th percentiles**.

* **Paired within a scene:** one resample draws whole scenes, so T, O, R and N
  are always taken together and the contrast is never assembled from different
  scenes.
* **Paired across checkpoints:** the bootstrap index matrix is drawn once per
  (arm, size, seed, probe set) from `numpy.random.default_rng(20260912)` and
  reused at all six checkpoints, so a band at step 400 and a band at step 5,000
  are comparable rather than independently jittered.

Then:

| interval | verdict |
|---|---|
| entirely above 0 | the contrast is **positive** |
| entirely below 0 | the contrast is **negative** |
| **covers 0** | **`inconclusive`** |

**An interval covering zero is not evidence that the contrast is zero.** It is
recorded as `inconclusive` and no story is written from it in either
direction. Claiming additivity would need an equivalence test against a margin
declared in advance, and **this delivery declares none and will not claim
additivity**. This is the same error class as the union floor corrected in the
dev diagnosis: a null that is treated as a finding.

## 6. What is read, and how

**`arm_balanced` (20 relations / 20 objects) is the primary arm.**
`arm_observed_replicated` (6 / 64) is an **explanatory control**: its main
effects are already expected to be asymmetric, because the vocabulary control
established that the half drawn from the larger vocabulary is the one held, so
`object_effect > relation_effect` there is a restatement rather than a result.
The part *not* explained by vocabulary size is the interaction, and the arm
where it can be read without that confound is the balanced one.

Six checkpoints per run: **100, 400, 1,000, 2,000, 5,000, 20,000**. The first
five are the trajectory delivery's; the sixth is the grid's own end-of-training
checkpoint, which closes the 5,000-to-20,000 gap that delivery named as a
limitation. Three runs never extended and have **no step-5,000 checkpoint**;
that cell is `n/a`, never 0 and never omitted.

Probe sets, shapes and record selection are the trajectory delivery's, reused
unchanged from `trajectory/probe_manifest.json` rather than re-derived.
`dev_novel` is the primary set; `dev_seen` and `train_exact` are reported
beside it, and a disagreement between them is itself a finding.

The read-off, written before the numbers:

* **`interaction` positive** — matching both halves is worth more than matching
  each. The model combines the two cues rather than accumulating them.
* **`interaction` negative** — sub-additive: the second matching cue adds less
  than the first, a saturating rule.
* **`interaction` inconclusive** — recorded as such. Not additivity.
* **`object_effect` positive with `relation_effect` inconclusive**, or the
  reverse — a single-cue rule at that checkpoint.
* **The step at which the interaction's interval first clears zero**, read
  against that run's onset step from the trajectory delivery. If the
  interaction clears at onset, the step change is the model learning to
  combine. If the main effects clear first and the interaction later, the model
  learns two cues and then learns to bind them, and those are different
  histories.

## 7. What this will not establish

* **Dev only. No test block is opened.** No new corpus, no new training, no
  optimizer touched. This is a read of files that already exist.
* **A scoring rule is not a mechanism.** Several circuits produce the same 2×2
  signature. What this delivery can produce is the smallest *behavioural* rule
  consistent with the four contrasts, and a rule fitted to them would need its
  own held-out check, which is not in this delivery.
* **It does not answer the rule-constructor question.** One corpus carries one
  hidden relation. Whether a model would *construct a different rule for a
  different regularity* needs a second generator, and nothing here speaks to
  it. This delivery prepares that ground; it does not stand on it.
* **G1 is False in both arms** and is not recomputed. These are checkpoints of
  models that did not pass their own gate.
* Eighteen runs is not a sample. Every row is one seed, and no claim is made
  from an average over models.

## 8. Cost

Forward passes only, on checkpoints already on disk: six per run, 3,000
records each, at about 0.5 s a pass. Around **3 minutes for both arms**, plus
the bootstrap, which is numpy over arrays of 1,000 and is not the cost.
