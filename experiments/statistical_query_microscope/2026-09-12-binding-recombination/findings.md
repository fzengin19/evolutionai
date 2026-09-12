# Findings

One entry per delivery. A delivery that produced no measurement says so.

---

## Delivery 2 — the generator, 2026-09-12

**What was built.** The corpus generator, its data format, its manifest and its
invariant tests. No model, no training, no GPU, no query metric beyond the two
the apparatus gate needs.

**What the tests found, before any data was kept.** Two of them failed on the
first run, and both failures were real:

1. **The pair invariant was asserted against the wrong object.** The test
   compared the full token sequences of a counterfactual pair. Those cannot
   have equal multisets: the sequence ends with the answer, and the answer is
   exactly what the swap changes. The invariant belongs to the **prefix** —
   what a predictor is allowed to read. The test now checks the prefix
   multisets and, separately, that the two sequences differ in exactly three
   positions: the queried fact's agent, the donor fact's agent, and the target.
   That second assertion is the stronger one and it would not exist if the
   first had passed.

2. **The block-size assertion asserted a falsehood.** It required each split to
   hold an exact fraction of the triple space. 24,576 is not divisible by 20,
   so the residue classes cannot be equal — they run 1,224 to 1,232 against a
   mean of 1,228.8, and the splits come out at 0.800171 / 0.050130 / 0.050008 /
   0.099691. The rule promises near-uniformity, not equality, and the test now
   says so with a stated tolerance.

Neither was a generator defect. Both were specification-to-test translation
defects, which is the kind a green suite hides best.

**What is not in the contract and was decided here.** `preregistration_d.md`
does not specify the difficulty mix of the **training** stream. It is uniform
over the eight `(facts_per_scene, distance)` cells — the only mix that does not
privilege a cell the evaluation grid treats as equal. It is a field of
`GeneratorConfig` and it is written into the manifest, so it is a recorded
constant rather than a loop's accident, but it was not frozen in advance and
this entry is where that is admitted.

**What is not tracked in git.** The corpus streams. They are regenerable from
the seed, the determinism test proves that byte for byte across two processes,
and the manifest carries a SHA-256 for every file. What is tracked is the
manifest.

**Measurements.** See `results/corpus/manifest.json` and the delivery report.

**Not done, by instruction.** Optimizer calibration and the nine training cells
are Delivery 3. No model has been constructed in this lane.

---

## Amendment before Delivery 3 — 2026-09-12

The one constant this lane decided in code rather than in the contract — the
uniform training difficulty mix — is now frozen in
`preregistration_d_amendment.md`, together with the SHA-256 of every corpus
file. No data was regenerated and no byte changed: the amendment corrects the
record, and it was written while no model, optimizer or loop existed in this
lane, so it is frozen against the result it could bias. The amendment also
states plainly that it was decided during Delivery 2 rather than before it.

---

## Delivery 3 — the learned instrument, 2026-09-12

**What ran.** Two optimizer-calibration cells, then the nine `(size, seed)`
cells, then the dev freeze and G1. All eleven runs completed the full 20,000
steps with no non-finite substitution and no cell dropped. Parameter counts,
read off `ModelBuilder` before the first step: `size_a` 542,464, `size_b`
4,231,168, `size_c` 14,211,840.

**G1 fails at every size. The test block was not opened.** One seed of three
at `size_b` clears the gate; the contract requires two of three at one size.
Per `protocol.md` section 7.1 this is **not** a falsification of anything: it
says the instrument did not reach the bar, and the experiment stops without a
claim in either direction. No statistical query was scored, and Delivery 4
cannot proceed on these models as they stand.

**What failed is the pair-flip floor, not the accuracy margin.** Pooled over
the five gated cells, seven of nine models clear `model - best_shortcut >=
0.25` -- `size_a_seed2` (+0.130) and `size_c_seed0` (+0.120) do not, and they
are the same two cells that trained badly; none but `size_b_seed2` clears
`pair-flip >= 0.80`. (This paragraph first said eight of nine. It was seven;
the commit message of 2d7ba5f carries the wrong count and the history is left
as it stands, with the correction here.) The models answer
well above chance and still do not consistently change their answer when the
binding changes, which is the exact discrimination the pair was built to make.

**The difficulty axis that bites is `F`, not `distance`.** At `F = 4` every
well-trained model is at 0.95-0.97 with pair-flip 0.96-0.98. At `F = 6` and
`F = 8` with `d >= 2` the same models sit at 0.28-0.72. Distance beyond 0
costs almost nothing on top of that: `d = 2` and `d = 5` score within a few
points of each other everywhere.

**`seen` and `novel_combination` are indistinguishable.** Across all nine
models and every cell the two conditions differ by less than the seed-to-seed
spread. The memorisation control finds no memorisation: whatever the models
do, they do it in context, on a triple they have never been trained on exactly
as readily as on one they have. That is the apparatus working, and it is the
one unambiguously good result of this delivery.

**The error has a shape, and it is not noise.** In U-full, top-3 is 0.996 to
1.000 in every cell of every model while top-1 is 0.66 to 0.97, and the mean
rank of the true agent is 1.03 to 1.42. The models narrow to a handful of
in-scene agents and then pick the wrong one. That is precisely the structure
Delivery 4 exists to explain, and it is visible before any query has been
scored -- which is why the honest move is to report it rather than to lower a
gate and go looking for it.

**Two seeds trained badly and are recorded, not dropped.** `size_a_seed2` and
`size_c_seed0` land at 0.32-0.33 pooled where their siblings reach 0.55-0.75,
at the same learning rate and the same budget. The grid says nothing about why;
it says that one seed in three at two of the three sizes did not train to the
same place.

**The calibration cell is not in the regime it selects for.** D section 5
freezes the calibration on the 40,000-scene calibration block at the same
20,000-step, batch-64 budget. That is 32 passes over its data; the nine grid
cells make 3.2 passes over theirs. The calibration models ended at training
loss 0.80 with a held-out loss of 4.36 against a chance of 4.93 -- memorisation,
not generalisation -- and the learning rate `1e-3` was chosen there and applied
in a regime that never overfits. The rule was run exactly as frozen and the
number it produced is the number that was used; this paragraph is the caveat
that belongs beside it, not a change to it.

**The closing training loss says nothing about the binding, by arithmetic.**
Every grid cell ends at 2.04-2.12. The scene grammar draws its agents, relations
and objects near-uniformly, so the analytic entropy per loss position at `F = 6`
is about 2.11 with the answer free, and about 2.17 with the answer at chance.
The whole binding question lives inside 0.06 nats of mean loss. This is why the
gate is read at the arrow and not off a loss curve, and it is worth writing down
because a 2.1 that looks like a failed run is in fact the corpus's own entropy.

**A positive control the contract never named.** `queried_at = F - 1 - d`, so
`F = 6, d = 5` puts the query on the **first** fact and the `position` shortcut
is correct there by construction -- measured 1.0000, exactly, on every dev
example in that cell. The contract names `d = 0` as `recency`'s control and
excludes it from every gate; it does not name this one. The consequence is that
the per-cell G1 margin at `F6/d5` cannot be met whatever the model does, and
that the pooled `best_shortcut_accuracy` is 0.200 rather than the 0.167 the
chance floors of the five gated cells would give. The gate was left exactly as
frozen, the cell is read as a control, and the property is asserted as a test
in `tests/test_shortcuts.py`.

**Where the shortcut accuracies came from, and why they are here at all.** G1
is defined as `model_accuracy - best_shortcut_accuracy`, so the five section 9.1
bases had to be implemented to read the gate the delivery was asked for. Their
dev accuracies are the only query numbers this delivery produced. Total
variation, model-wrong agreement, pair-response match and the section 9.3
structural candidates were not computed, and `code/measure.py` does not import
them.

**Determinism is best-effort in the literal sense.** `set_best_effort_determinism`
runs with `warn_only=True`, and torch reports that memory-efficient attention's
backward has no deterministic implementation on this device. The seed controls
initialisation and, because `TrainLoopImpl` hardcodes its batch sampler to seed
0, the batch order is set separately from the cell's seed via the loop's own
`set_rng_state`. Both facts are in the training manifest. Bitwise reproduction
of a run is not claimed.

**One consequence of adding modules to `code/`.** `generate.py:_source_hash()`
digests every `*.py` in the directory, so a regeneration now reports a different
`generator_source_sha256` than the one frozen in
`preregistration_d_amendment.md`, for byte-identical data. The five generator
modules were left untouched precisely so the corpus hashes stay checkable; it is
the file hashes, not the source hash, that pin the data.

**What is not tracked.** The checkpoints and the frozen dev distributions
(145 MB of `.npz`). What is tracked is every per-run result file, the training
manifest and `g1.json`.

---

## Exploratory dev diagnosis — 2026-09-12

Run under `exploratory_dev_diagnosis.md`. Dev only; the test block was not
read. Nothing here is a gate and nothing here is a G2 result.

**The union hypothesis is refuted in its strong form, and the floor I
pre-registered for it was wrong.** The record said to compare the model's
top-3 against `key_union` using a uniform random 3-subset as chance, `9/F`.
That null is too weak: the model's top-3 contains the true agent in 0.999 to
1.000 of every cell of every model, and the truth is in the union by
construction, so one of the three slots is spoken for before anything is
learned. Conditioning on it — asking whether the OTHER two slots fall in the
union more often than the `2/(F-1)` chance gives — the answer is no, anywhere:
the ratio runs 0.85 to 1.08 with a median of 1.02, and its correlation with
accuracy is **negative** (-0.365). The same confound sits inside the mass
metric: mass on the union includes mass on the truth, so it correlated +0.905
with accuracy for no structural reason. Split off the truth and the non-truth
mass on the two distractors sits at 1.0 to 1.25 times chance. The model's small
candidate set is not the union.

This is the same class of error as the `1/(F-1)` floor corrected in
pre-registration D, committed by me this time, and it is worth naming: a floor
that ignores something already measured about the model will make a null result
look positive.

**What replaced it is sharper than what was proposed.** The two half-matches
are not symmetric. When a model is wrong, it picks the OBJECT-matching
distractor far more often than the RELATION-matching one:

    obj / rel ratio among model-wrong top-1 picks, gated cells
      seven models that trained     1.14 - 2.32, rising with distance and F
      size_b_seed2 at d = 5         6.56 (F6) and 7.27 (F8)
      at F = 4                      0.74 - 1.00 of all errors on the object
                                    distractor, 0.00 - 0.26 on the relation one
      size_a_seed2, size_c_seed0    0.81 - 1.12, i.e. no asymmetry at all

The last row is the control that makes the rest readable: the two cells that
failed to train show the measure returning chance, in every cell, on both
axes. A diagnostic that fires on models that learned nothing would be measuring
itself.

Stated as a mechanism claim -- **and the direction here was written backwards
the first time, so it is spelled out.** The object-matching distractor is the
agent of a fact that shares the query's OBJECT and not its relation. A model
that picks it has kept the object and lost the relation. So the measured
asymmetry says: **these models hold the object half of the key and drop the
relation half**, not the reverse. The failure is not "cannot intersect two
half-matches"; it is closer to "the relation is the half that slips".
`test_candidates.py` now pins this on a hand-written scene whose roles are
visible in the source, because it is the one claim in this lane that a sign
error would invert without changing a single number. `key_object` is already in
the section 9.3 candidate list, so this nominates nothing new and costs no
post-hoc extension. (The sentence in 37cf5be's message and title has the
inversion; the history stands and the correction is here.)

**The competing explanation, which this corpus cannot rule out, and which
predicts the direction that was measured.** There are 6 relations and 64
objects. The half the model holds is the one drawn from 64 -- the rare,
discriminative token -- and the half it drops is the one drawn from 6, which
collides across facts constantly. A retrieval that leans on whichever cue
carries more information would produce exactly this asymmetry with no binding
algorithm behind it at all. That the confound predicts the observed sign makes
it more pressing, not less. Separating them needs a corpus with balanced
vocabularies and a swapped-size control, which is a different generator and a
different pre-registration.

**Most errors are not on either half-match.** At `F = 8` the share of wrong
top-1 picks landing on neither distractor is 0.60 to 0.70 against a chance of
0.714. The distractors are over-picked, but only by a little; the asymmetry
lives inside a minority of the errors. Read the two findings together and the
honest summary is: the model's error distribution is mildly structured and
strongly asymmetric, not dominated by a clean union-minus-intersection
confusion.

**A defect in the pre-registered candidate list, found without opening test.**
`key_window_k` finds the key exactly when `distance < k` — asserted as a test
over 8,000 dev records. With `d in {2, 5}` in the gated cells and `k in
{1, 2, 3}`, `key_window_1` and `key_window_2` never fire and are therefore
identical to the `presence` shortcut, and `key_window_3` is `key_exact` — the
oracle — at `d = 2` and `presence` at `d = 5`. So the entire windowed family
degenerates to a mixture of oracle and uniform in every cell a gate reads, and
its TV of 0.054 to `size_b_seed2` at `F4/d2` is the model's own confidence
restated, not imitation. G2 as frozen had two live candidates, `key_relation`
and `key_object`, and three that cannot say anything. That is a finding about
the contract, and it was available from dev alone.

**Numbers.** `results/training/dev_diagnosis.json`, per model and per cell: TV,
top-1 agreement, agreement conditioned on the model being wrong, empty-match
rate, the top-3/union overlap with both its unconditional and its conditional
floor, the non-truth mass split, and the three-way error attribution.

---

## Vocabulary and role-order control — 2026-09-12

Run under `preregistration_vocabulary_control.md` and its amendment. Dev only;
**the test block of every arm stayed closed.** Nothing here is a gate and
nothing here is a G2 result. Every seed is reported separately, and no claim
below is made from a pooled average across models.

Four arms on one 197-token namespace, each 3 sizes x 3 seeds, learning rate
recalibrated per arm by `preregistration_d.md` section 5:

    arm                       relations  objects  order   primary record
    arm_observed_replicated        6        64    a r o   results/arms/arm_observed_replicated/
    arm_balanced                  20        20    a r o   results/arms/arm_balanced/
    arm_swapped                   64         6    a r o   results/arms/arm_swapped/
    arm_reordered                  6        64    a o r   results/arms/arm_reordered/

`arm_observed_replicated` is the baseline the other three are read against, per
the amendment section 3. The originally collected arm has `VOCAB_SIZE = 139`
and a different output layer, so it is reported below for context only and is
not one of the four compared arms. `arm_observed_replicated/training_w64_fp32_aborted/`
is an abandoned fp32 attempt at the same arm; it is kept and is not read.

### G1 is False in all four arms

    arm                       size_a   size_b   size_c   G1
    arm_observed_replicated      0/3      0/3      0/3   False
    arm_balanced                 0/3      1/3      0/3   False
    arm_swapped                  0/3      0/3      1/3   False
    arm_reordered                0/3      0/3      0/3   False

Seeds passing per size, out of three, against `seeds_required = 2`. G1 gates
nothing in this control, by section 5 of the pre-registration; it is reported
because an arm that did not train has to be visible as such.

### How the rows below are read, stated as a choice

The obj/rel ratio is computed on the five gated cells
(`novel_combination` at `F4/d2`, `F6/d2`, `F6/d5`, `F8/d2`, `F8/d5`), the same
cells the original observation used. `pooled` is the arm-model's total
object-distractor errors over its total relation-distractor errors across those
five cells; it pools cells within one model and never across models.

The `status` column is a reading choice made after seeing the data, built from
the pre-registration's own instrument rather than from a fresh threshold:
`acc` is the model's mean U-scene accuracy over the five gated cells,
`shortcut` is the mean of the best pre-registered shortcut in each of them, and
`trained` means `acc >= shortcut + 0.25` — G1's own `accuracy_margin` — `failed`
means `acc < shortcut + 0.05`, and `weak` is between. **This column matters
because a model that learned nothing reads obj/rel ~ 1 by construction:** it is
guessing among `F-1` non-truth agents, which contains one distractor of each
kind. Pooling `failed` rows into an arm average therefore drags every arm
toward 1.00 and would have hidden the result.

An `inf` cell is one where the model made object-distractor errors and zero
relation-distractor errors; it is nearly always `F4/d2`, where the error counts
are smallest. The pooled figure is dominated by the `F6` and `F8` cells.

### The measured rows

    arm_observed (original, VOCAB_SIZE 139 — context, not a compared arm)
    model              acc shortcut  status    F4/d2  F6/d2  F6/d5  F8/d2  F8/d5  pooled  n_wrong
    size_a_seed0     0.602    0.336 trained      inf   1.16   1.97   1.21   1.29    1.79     3979
    size_a_seed1     0.558    0.336    weak      inf   1.32   1.60   1.58   1.81    1.64     4420
    size_a_seed2     0.330    0.336  failed     1.08   1.03   0.99   0.81   0.96    0.99     6702
    size_b_seed0     0.540    0.336    weak     7.90   1.38   1.80   1.62   2.32    1.79     4603
    size_b_seed1     0.546    0.336    weak      inf   1.44   1.74   1.62   2.02    1.77     4540
    size_b_seed2     0.747    0.336 trained     2.88   1.14   6.56   1.51   7.27    3.17     2529
    size_c_seed0     0.320    0.336  failed     1.04   1.04   1.08   1.10   1.12    1.07     6796
    size_c_seed1     0.548    0.336    weak     5.20   1.82   1.71   1.51   2.03    1.80     4522
    size_c_seed2     0.547    0.336    weak     5.92   1.29   1.75   1.91   2.14    1.78     4530

    arm_observed_replicated — 6 relations / 64 objects, a r o
    size_a_seed0     0.317    0.333  failed     1.06   0.96   0.95   0.97   0.92    0.98     6834
    size_a_seed1     0.563    0.333    weak    20.67   1.79   1.48   1.21   1.47    1.57     4373
    size_a_seed2     0.328    0.333  failed     1.12   1.15   1.08   1.13   0.96    1.09     6719
    size_b_seed0     0.556    0.333    weak    22.00   1.12   1.29   0.83   1.05    1.10     4441
    size_b_seed1     0.561    0.333    weak    37.00   1.44   1.32   1.09   0.87    1.23     4390
    size_b_seed2     0.717    0.333 trained     9.62   2.30   6.80   1.88   4.32    3.81     2832
    size_c_seed0     0.538    0.333    weak     7.12   1.53   1.92   1.47   1.69    1.70     4620
    size_c_seed1     0.584    0.333 trained      inf   1.49   1.54   1.04   1.02    1.32     4165
    size_c_seed2     0.497    0.333    weak     2.67   1.63   2.21   1.62   1.92    2.01     5033

    arm_balanced — 20 relations / 20 objects, a r o
    size_a_seed0     0.654    0.333 trained      inf   1.16   2.14   1.12   1.60    1.52     3461
    size_a_seed1     0.368    0.333  failed     1.01   1.40   1.32   0.98   0.92    1.12     6322
    size_a_seed2     0.372    0.333  failed     1.04   1.04   0.95   0.99   1.01    1.01     6275
    size_b_seed0     0.359    0.333  failed     1.12   1.13   0.86   0.97   0.94    1.01     6414
    size_b_seed1     0.790    0.333 trained     0.35   1.75   1.12   1.94   0.92    1.30     2103
    size_b_seed2     0.573    0.333    weak     0.54   1.19   0.96   1.06   0.98    1.03     4266
    size_c_seed0     0.371    0.333  failed     1.08   1.13   1.09   1.04   1.03    1.08     6290
    size_c_seed1     0.361    0.333  failed     1.06   1.30   1.11   1.05   0.88    1.08     6391
    size_c_seed2     0.373    0.333  failed     0.97   1.11   0.96   0.97   1.10    1.01     6271

    arm_swapped — 64 relations / 6 objects, a r o
    size_a_seed0     0.502    0.337    weak     1.05   0.49   0.43   0.49   0.48    0.53     4982
    size_a_seed1     0.347    0.337  failed     0.93   1.08   0.94   1.24   1.16    1.04     6533
    size_a_seed2     0.170    0.337  failed     1.07   1.13   1.05   0.97   1.10    1.07     8297
    size_b_seed0     0.392    0.337    weak     0.94   0.91   0.90   0.98   1.06    0.95     6082
    size_b_seed1     0.164    0.337  failed     0.92   1.09   0.99   1.00   0.72    0.94     8360
    size_b_seed2     0.444    0.337    weak     0.00   0.83   0.44   1.03   0.34    0.45     5559
    size_c_seed0     0.622    0.337 trained     0.22   0.66   0.53   0.77   0.74    0.65     3781
    size_c_seed1     0.630    0.337 trained      inf   0.80   1.07   1.29   1.31    1.10     3696
    size_c_seed2     0.976    0.337 trained      inf  12.40  30.00    inf   4.33   16.83      236

    arm_reordered — 6 relations / 64 objects, a o r
    size_a_seed0     0.417    0.337    weak   674.00   2.97   3.32   3.05   2.53    4.01     5833
    size_a_seed1     0.291    0.337  failed     1.10   0.99   0.97   1.28   0.93    1.05     7086
    size_a_seed2     0.585    0.337    weak      n/a   0.77   1.07   0.68   0.60    0.78     4153
    size_b_seed0     0.153    0.337  failed     1.03   0.87   0.96   1.10   0.91    0.97     8470
    size_b_seed1     0.255    0.337  failed     1.15   0.95   0.95   1.18   0.95    1.04     7451
    size_b_seed2     0.541    0.337    weak      inf   1.35   1.73   1.78   1.40    1.55     4593
    size_c_seed0     0.331    0.337  failed     1.04   0.84   1.05   1.10   0.97    0.99     6692
    size_c_seed1     0.600    0.337 trained      n/a   0.93   1.14   1.29   0.92    1.06     3997
    size_c_seed2     0.540    0.337    weak      inf   1.24   1.48   1.57   1.17    1.42     4595

### The asymmetry replicates on a fresh draw, and then moves with the vocabulary

**`arm_observed_replicated` reproduces it.** Seven of nine models cleared the
shortcut baseline and every one of the seven reads above 1.00 (1.10 to 3.81).
The two that failed to train read 0.98 and 1.09. That is the same shape the
original arm showed at `VOCAB_SIZE = 139`, on a new corpus draw, a new
namespace and a recalibrated learning rate. The observation is not a one-off.

**`arm_swapped` reverses it.** With 64 relations and 6 objects, five of the six
models that cleared the baseline read at or below 1.10 — 0.45, 0.53, 0.65,
0.95 and 1.10 — so **three of the six** are clearly below 1 and two sit at
about parity. Where it moves, the RELATION-matching distractor is now the
over-picked one. Read against the pre-registration's section 3 table, that is
the row written for "vocabulary size drives it", and it is the load-bearing
arm of this control resting on three models.
*(The commit message of `11c65d0` says "four read 0.45 to 0.65". It is three:
0.45, 0.53 and 0.65. The history stands and the correction is here.)*

**`arm_balanced` weakens it.** At 20 relations and 20 objects only three models
cleared the baseline at all, and they read 1.52, 1.30 and 1.03 — above 1, but
the whole 2.0-to-3.8 tail of the baseline arm is gone. Consistent with
vocabulary size, and a weaker piece of evidence than `arm_swapped` because it
rests on three models.

**`arm_reordered` does not reverse it.** Moving the object away from the arrow
in both the facts and the query leaves five models above the baseline reading
4.01, 1.55, 1.42, 1.06 and 0.78 — the object half is still the one held, with
the same sign as the baseline arm and a smaller spread. The pre-registration's
row for "position drives it" predicted a reversal here, and there is none.

**So the mechanism sentence from the dev diagnosis is withdrawn.** It said
these models *hold the object half of the key and drop the relation half*. What
the four arms measure is that the models hold **the half drawn from the larger
vocabulary**, whichever role that is: flip which role has 64 symbols and the
preference flips with it; move the roles around in the token stream and it does
not. The original asymmetry is retired to a property of a corpus with 6
relations and 64 objects, exactly the exit written in section 6 of the
pre-registration. `key_object` stays a section 9.3 candidate, but nothing in
this control nominates it.

### What this does not establish

* **Dev only.** The test block of every arm is closed and was not read. No
  number here is held out.
* **G1 is False in every arm**, so no arm produced an accepted instrument. The
  asymmetry is measured in models that did not pass their own gate, which is
  what section 5 of the pre-registration permits and not more.
* **The `status` split is post-hoc.** It is built from the pre-registration's
  own shortcut table and `accuracy_margin`, but the decision to split the rows
  at all was made after seeing them. The unsplit per-cell rows are printed
  above so the split can be undone by a reader.
* **`arm_balanced` rests on three models** and `arm_swapped`'s direction on
  three of its six. Neither is a sample; both are a per-seed reading.
* **`arm_swapped/size_c_seed2` is not evidence either way.** It is the most
  accurate model in the control (0.976) and makes 236 errors in five cells, so
  its 16.83 is a small-denominator artifact. It is reported rather than
  dropped, and it is excluded from the direction reading above.
* **`arm_reordered` moves the global role order**, in the facts and in the
  query at once, so it cannot separate query recency from fact order. Amendment
  section 4 says so, and a four-combination experiment is what would.
* **Vocabulary size and per-symbol frequency are confounded by construction.**
  Six relations over the same corpus means each relation is seen far more often
  than each of 64 objects. This control moves both together and cannot say
  which one the models are responding to.

**Numbers.** `results/arms/<arm>/training/dev_diagnosis.json` per model and
per cell, and `results/arms/<arm>/training/g1.json` for the gate and the
shortcut table. The corpus identity of each arm is
`results/arms/<arm>/corpus/manifest.json`.

---

## Behavioural trajectory — 2026-09-12

Run under `preregistration_trajectory.md` and its section 11 amendment. Dev
only; **the test block of both arms stayed closed.** Nothing here is a gate and
nothing here is a G2 result. Every seed is reported separately.

Two arms × 3 sizes × 3 seeds, the same corpus, optimizer, batch and learning
rate as the grid, the schedule left at its 20,000 steps and the loop stopped at
2,000. Probed at 47 points to step 2,000 and at 12 more to 5,000 where the
frozen rule extended a run; **15 of the 18 runs extended.** Wall: about 21
minutes for both arms including the extensions.

### The prefix check, and an index bug in it

Section 7's check failed by 1.3 to 2.8 against a 0.05 tolerance, which would
have meant the run was not the prefix it claimed to be. **It was an index, not
a trajectory.** `train_grid.py` stores the grid's curve as `curve[::100]` —
steps 1, 101, 201 — and this driver stored `curve[99::100]` — steps 100, 200,
300 — so the comparison put this run's step 100 beside the grid's step 1 and
reported the entire loss range as a disagreement. The code now stores the same
slice; the stored curves cannot be shifted back, so the recomputation compares
this run's step 100k against the grid's step 100k+1, **one optimizer step
apart**. Both numbers are kept in each result file.

Aligned, the prefix holds: the **median absolute difference is 0.0075 to
0.0164** in all eighteen runs. Twelve are inside 0.05 at every point; the other
six exceed it at one or two isolated points out of fifty. The worst, 0.251 in
`arm_balanced/size_b_seed2` at step 700, sits immediately before that run's
behavioural transition at step 950, which is where a one-step offset and
bf16/TF32 nondeterminism have the most room. **The 20,000-step endpoints
already recorded are the far end of these trajectories**, and nothing measured
before this delivery is invalidated by it.

### 1. The training loss is blind, and now there is a number for it

| | |
|---|---|
| training loss at step 400 | **2.33 – 2.44**, all 18 runs |
| training loss when behaviour leaves chance | **2.25 – 2.32** |
| pooled `dev_novel` accuracy across that interval | **0.17 → 0.27 – 0.44** |

The entire behavioural transition — chance to well above it — happens inside a
**0.05 to 0.15** window of training loss, hundreds to thousands of steps after
the loss has flattened. The quantity this lane recorded during training cannot
see the event this lane exists to measure. Every endpoint reading in the
microscope inherits that.

### 2. Behaviour holds at chance long after the loss flattens, then steps up

The first step at which pooled `dev_novel` accuracy exceeds 0.267 — the
observed floor of 0.15–0.19 plus 0.10. **This threshold is a reading choice
made after seeing the data**, not a pre-registered criterion, and the probe
grid is 50 steps wide, so an onset is located to ±50.

    arm_balanced              size_a   750    600   1600
                              size_b  4250  never    950
                              size_c  2750   1200   2250
    arm_observed_replicated   size_a   500    700  never
                              size_b  1000    700    600
                              size_c never   3250   1950

    (seeds 0, 1, 2 in order; "never" = still at chance at step 5,000)

### 3. The governing factor is the seed, not the size

`arm_balanced` `size_b` starts at 950, at 4,250, and not at all — same
architecture, same corpus, same learning rate, same 400,000 scenes, different
seed. `arm_observed_replicated` `size_c` is the same shape: never, 3,250,
1,950. No size orders the onsets, and the spread within a size is larger than
the spread between sizes. Read against section 8 of the pre-registration, this
is the **optimisation-dynamics** row, and given that endpoint accuracy in a
single arm already spanned 0.153 to 0.976 it is the row that was expected.

### 4. There is no memorisation signature anywhere

In all 18 runs and at all 47 (or 59) probe points, the three sets move
**together**: `train_exact`, `dev_seen` and `dev_novel` agree within about
±0.03 at every point, including across the transition. Not one run learns its
training scenes first and its novel combinations later, and not one run ends
above chance on `train_exact` while at chance on `dev_novel`.

Against the pre-registration's read-off, this is the third case: whatever these
models acquire, they acquire as something that applies to a combination they
have never been trained on **at the same moment** it applies to one they have.
The memorisation and familiar-combination-shortcut rows are not observed in
either arm.

### 5. The obj/rel asymmetry is learned, not architectural

This is why `arm_observed_replicated` is in the delivery, and it is the
weakest point of the vocabulary control's conclusion.

| | `arm_balanced` | `arm_observed_replicated` |
|---|---|---|
| obj/rel at **step 0**, before any update | 0.89 – 1.20 | 0.72 – 1.18 |
| at the onset step | 0.92 – 1.42 | 0.98 – 1.18 |
| at the end of the probed window | 1.03 – 2.00 | 1.19 – 1.53 |
| the runs that never left chance | 0.92 | 0.92, 1.20 |

**At initialisation the asymmetry is absent**, in both arms, in every run: an
untrained model picks the object-matching and the relation-matching distractor
about equally often. It is still absent at the moment accuracy leaves chance.
It appears afterwards, it grows with accuracy, and it does not appear at all in
the three runs that never learned.

So the asymmetry is not a property of the architecture or of the token
statistics the model is initialised against. It is **acquired while the model
learns**, which is what the vocabulary control could not say from endpoints.
That control's conclusion is unchanged — the half that is held is the half
drawn from the larger vocabulary — and this adds when: not at the start, and
not at the moment of the transition, but during the rise that follows it.

### 6. Learn-then-decay exists, and was previously filed as "failed"

`arm_balanced/size_a_seed2` leaves chance at step 1,600, reaches **0.42** on
`dev_novel`, and is back down to **0.21** by step 5,000.
`arm_observed_replicated/size_b_seed2` goes 0.44 to 0.28, and its `size_a_seed0`
0.33 to 0.30. From an endpoint these are indistinguishable from a model that
never learned, and that is how they were filed.

### What this does not establish

* **Dev only, test closed in both arms.** No number here is held out.
* **G1 is False in both arms and was not recomputed.** These are trajectories
  of models that did not pass their own gate.
* **5,000 steps is a quarter of the budget.** Nothing here says what happens
  between 5,000 and 20,000, and the endpoints say the rise continues — 
  `arm_balanced/size_a_seed0` reads 0.40 here and 0.654 at 20,000.
* **The onset threshold is post-hoc** and the probe grid is 50 steps wide.
  The frozen number in this delivery is the extension threshold, not this one.
* **A breakpoint is a hypothesis about where behaviour formed**, not a
  mechanism. Eighteen runs is not a sample; every row above is one seed.
* `arm_swapped` and `arm_reordered` were not run, so nothing here speaks to
  the vocabulary control's other two arms.

**Numbers.** `results/arms/<arm>/trajectory/<cell>.json` — one record per run
holding every probe point, the extension decision and its movements, both
prefix checks, and the training-loss curve. The frozen probe sets and their
line indices are `results/arms/<arm>/trajectory/probe_manifest.json`.

---

## Candidate-logit decomposition — 2026-09-12

Run under `preregistration_decomposition.md`, frozen before the code. **No
training, no corpus, no optimizer**: this reads checkpoints that already
existed. Dev only; the test block of both arms stayed closed. Six checkpoints
a run — the trajectory delivery's 100, 400, 1,000, 2,000, 5,000 plus the grid's
own 20,000, which closes the gap that delivery named. `arm_balanced` is the
primary arm, `arm_observed_replicated` the explanatory control. Every row is
one seed.

### An instrument finding first: max-N is not a neutral robustness check

Section 2 made `N = mean(neither logits)` primary and `N = max` a robustness
check, with a verdict that moves between them reported as unstable. That rule
fired on almost every main-effect row, and the reason is mechanical rather than
substantive: **the maximum of `F - 3` values is larger than their mean by
construction**, so max-N inflates the baseline, pushes both main effects down
and the interaction up, in every model including an untrained one. At step 100,
before anything is learned, max-N already reads `object_effect = -0.126` where
mean-N reads `-0.003`.

The pre-registered rule stands and the main effects are formally *unstable*.
But the disagreement it is flagging is an order-statistic bias with a known
direction and not evidence about the model, so **the substantive reading below
is taken from the pre-registered primary definition, mean-N, in both its raw and
scaled forms, which agree with each other in every row reported**. Max-N is
reported in the result files and is not read.

### 1. The rule is conjunction, not additive matching

At step 20,000, on `dev_novel`, mean-N, with 95% paired-bootstrap intervals:

| | `arm_balanced` | `arm_observed_replicated` |
|---|---|---|
| `interaction` = T−O−R+N | **+5.98 to +10.52, positive in 9 of 9** | **+5.01 to +7.34, positive in 9 of 9** |
| `object_effect` = O−N | +0.70 down to −0.03; positive in **1** of 9 | +0.29 to +0.89; positive in **5** of 9 |
| `relation_effect` = R−N | −0.54 to +0.22; positive in **0** of 9, negative in 3 | −0.26 to +0.11; positive in **0** of 9 |
| interaction / largest main effect | **8.7× to 72.9×** | **8.0× to 26.0×** |

**Matching one half of the key alone buys almost nothing. Matching both buys
five to ten logits.** In three balanced runs the relation main effect is
significantly *negative*: a candidate that matches the relation and not the
object is pushed **below** one that matches neither.

The additive-matching hypothesis — two independent cue scores that the truth
wins by collecting both — does not survive this. If it held, the two main
effects would carry the work and the interaction would not. The measured
arrangement is the opposite one, in all eighteen runs, in both arms.

### 2. The conjunction is the first thing that appears, not the last

The interaction's interval clears zero **before either main effect does**. In
`arm_balanced` the interaction is positive from step 1,000 in three runs while
the object effect does not clear until 20,000 in one run and the relation
effect never clears positive at any step in any run.

So these models do not learn two cues and then learn to bind them. **The
binding is what they learn.** Read against the pre-registration's section 6,
that is the first of the two histories it named and not the second.

### 3. The step change in behaviour *is* the conjunction appearing

Against each run's onset step from the trajectory delivery — the first step at
which pooled `dev_novel` accuracy exceeds 0.267:

    arm                      cell            onset   interaction first clears
    arm_balanced             size_a_seed0      750   1,000
                             size_a_seed1      600   1,000
                             size_a_seed2    1,600   2,000
                             size_b_seed0    4,250   5,000
                             size_b_seed1    never  20,000
                             size_b_seed2      950   1,000
                             size_c_seed0    2,750   5,000
                             size_c_seed1    1,200   2,000
                             size_c_seed2    2,250   2,000
    arm_observed_replicated  size_a_seed0      500   1,000
                             size_a_seed1      700   1,000
                             size_a_seed2    never  20,000
                             size_b_seed0    1,000   1,000
                             size_b_seed1      700   1,000
                             size_b_seed2      600   1,000
                             size_c_seed0    never  20,000
                             size_c_seed1    3,250   5,000
                             size_c_seed2    1,950   2,000

In **17 of 18** runs the interaction first clears at the first probed
checkpoint at or after the onset. The eighteenth, `arm_balanced/size_c_seed2`,
clears one checkpoint **earlier** than the onset — interaction `+0.04` at step
2,000 against an onset of 2,250 — which is the instrument seeing the
conjunction slightly before accuracy crosses a threshold, not a
counter-example. Two other runs clear at a small value on the checkpoint the
onset falls in (`+0.13`, `+1.16`), which is the same thing.

### 4. The three runs that "never learned" had learned by 20,000

`arm_balanced/size_b_seed1`, `arm_observed_replicated/size_a_seed2` and its
`size_c_seed0` were at chance at step 5,000 and are recorded in the trajectory
entry as never leaving it inside the probed window. All three have a **positive
interaction at 20,000**, and `arm_balanced/size_b_seed1` has the **largest in
the whole delivery (+10.52)** together with the highest endpoint accuracy in
its arm (0.790).

Their onset lies between 5,000 and 20,000. **"Never" in the trajectory entry
means "not inside 5,000 steps" and must not be read as a model that failed.**

### 5. The vocabulary asymmetry is visible in the main effects, in the arm where it should be

`arm_observed_replicated` has 6 relations and 64 objects. Its object main
effect is positive in **5 of 9** runs (+0.29 to +0.89) and its relation main
effect in **0 of 9**. `arm_balanced` has 20 and 20, and there the object effect
is positive in **1 of 9** and the relation effect is negative in 3.

That is the vocabulary control's conclusion, reproduced by a statistic with no
connection to the obj/rel error ratio it was originally measured with: the half
the model gives independent credit to is the half drawn from the larger
vocabulary, and when the vocabularies are equal that credit largely disappears.
**The interaction is unaffected by the arm** — +5.0 to +10.5 in both — which is
what the pre-registration expected of the part not explained by vocabulary size.

### What this does not establish

* **A scoring rule is not a mechanism.** Several circuits produce this 2×2
  signature. What is measured is that the model's scores behave like a
  conjunction, not how it computes one.
* **It does not answer the rule-constructor question.** One corpus carries one
  hidden relation. Whether a model would construct a *different* rule for a
  different regularity needs a second generator; nothing here speaks to it.
* **Dev only, test closed in both arms, no new training.** G1 is False in both
  arms and was not recomputed; these are checkpoints of models that did not
  pass their own gate.
* **`margin` = T − max(O,R) clears at step 100 in every run and does so
  negatively** (about −0.09): before training the truth sits marginally below
  the better distractor. It is two orders of magnitude below the effects above
  and is reported rather than interpreted.
* The main effects are formally `unstable` under the pre-registered rule, for
  the max-N reason given above. A reader who rejects that argument should read
  the main-effect rows as unstable and the interaction rows as they stand,
  since the interaction is `positive` in all four forms.
* Eighteen runs is not a sample; no claim above is drawn from an average over
  models.

**Numbers.** `results/arms/<arm>/decomposition/decomposition.json` — every
contrast in four forms with its interval, per checkpoint, per probe set, plus
the per-shape means and the first-clearing steps.
