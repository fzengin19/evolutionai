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
