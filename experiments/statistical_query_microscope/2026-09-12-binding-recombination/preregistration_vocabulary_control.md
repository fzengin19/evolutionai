# Pre-registration — the vocabulary control for the object/relation asymmetry

    preregistration_id: binding_recombination_vocabulary_control
    frozen_on:          2026-09-12
    builds on:          preregistration_d.md + its amendment, and
                        exploratory_dev_diagnosis.md
    status:             frozen before any corpus of this arm exists
    test blocks:        remain closed in every arm

## 1. The finding this control exists to break

On dev, across seven of nine trained models, a wrong top-1 lands on the
**object-matching** distractor 1.14 to 2.32 times more often than on the
relation-matching one, up to 7.3x for `size_b_seed2` at `d = 5`, and the
asymmetry vanishes (0.81 to 1.12) in the two models that failed to train.

The object-matching distractor is the agent of a fact sharing the query's
**object** and not its relation, so a model that picks it **kept the object and
lost the relation**. The claim under test is therefore: *these models hold the
object half of the key and drop the relation half.*

## 2. Two confounds, both of which predict exactly that

**Vocabulary size.** The corpus has 6 relations and 64 objects. The half the
model holds is the one drawn from 64 -- rare, discriminative, rarely colliding.
The half it drops is drawn from 6 and collides in almost every scene. A
retrieval that leans on whichever cue carries more information produces this
asymmetry with no binding mechanism behind it.

**Position.** The grammar is `(a r o ;)*F ? r o =>`. Inside every fact the
object sits adjacent to the separator, and in the query the object is the LAST
content token before `=>` -- nearer the prediction point than the relation, in
both places. A model that leans on the nearest token produces the same
asymmetry, also with no binding mechanism behind it.

Neither can be separated from the other, or from a real mechanism, in the
corpus that produced the finding. Both are held constant there.

## 3. The arms, and what each one distinguishes

Agents stay at 64 and the triple space is held near-constant on purpose, so the
arms differ in the one factor each is named for and not in how much there is to
learn.

| arm | relations | objects | fact order | triples | vocab |
|---|---:|---:|---|---:|---:|
| `arm_observed` (already collected) | 6 | 64 | `a r o` | 24,576 | 139 |
| `arm_balanced` | 20 | 20 | `a r o` | 25,600 | 109 |
| `arm_swapped` | 64 | 6 | `a r o` | 24,576 | 139 |
| `arm_reordered` | 6 | 64 | `a o r` | 24,576 | 139 |

`arm_reordered` writes every fact as `agent object relation` and the query as
`? o r =>`, so the RELATION becomes the token adjacent to the arrow. Nothing
else about it changes.

Predictions, written now:

| arm | if vocabulary size drives it | if position drives it | if it is the binding |
|---|---|---|---|
| `arm_balanced` | asymmetry disappears, ratio ~1 | object still held | object still held |
| `arm_swapped` | reverses: relation held | object still held | object still held |
| `arm_reordered` | object still held | reverses: relation held | object still held |

Each arm separates one factor from the other two. A result where all three keep
the object is the only one that points at the model rather than at the corpus,
and it is also the result this design is most likely to be wrong about, so it
would need its own replication before it is called anything.

**`arm_reordered` is conditional, and the condition is frozen here:** it is run
only if `arm_swapped` does NOT reverse the asymmetry. If swapping the
vocabulary sizes flips which half is held, vocabulary size is established as
sufficient and the position arm answers nothing worth an hour of GPU. Stating
the condition in advance is what keeps it from being a choice made after seeing
a number.

## 4. What is held fixed across arms

Everything not in the table of section 3:

    agents                    64
    facts per scene           4, 6, 8
    distance                  0, 2, 5   (d <= F - 1)
    relation distractors      1
    object distractors        1
    block rule                (agent + 7*relation + 13*object) mod 20
    splits                    train 0-15, calibration 16, dev 17, test 18-19
    scenes                    400,000 train / 40,000 + 4,000 calibration /
                              2,000 per evaluation cell
    training cell mix         uniform over the eight cells
    model grid                size_a, size_b, size_c x seeds 0, 1, 2
    steps / batch / seq       20,000 / 64 / 64
    learning rate             re-calibrated per arm by D section 5's frozen
                              rule, because the vocabulary changed
    seed                      20260912 + the arm's index, so no two arms share
                              a draw sequence

The learning rate is **not** carried over from `arm_observed`. D section 5 fixes
how it is chosen, and a different vocabulary is a different calibration; reusing
1e-3 would be importing a number selected on other data.

## 5. What is measured, and what is not

Only what `exploratory_dev_diagnosis.md` section 4 already defines, on dev, per
`(arm, size, seed, cell)`:

1. the three-way attribution of model-wrong top-1 picks -- relation distractor,
   object distractor, neither -- against the `1/(F-1)` floor for each;
2. the obj/rel ratio, which is the statistic this control exists to move;
3. U-scene accuracy and pair-flip, so a badly-trained arm is visible as such;
4. the share of top-3 holding the truth, and the conditional top-3/union
   overlap against `2/(F-1)`, which is the null that was corrected once already.

G1 is computed and reported per arm. **It does not gate this control.** The
asymmetry was measured in models that failed G1, and the two models that failed
to TRAIN are the negative control that makes it readable; a G1 requirement here
would discard exactly the rows that give the measure its floor.

No test block is opened in any arm. No G2 claim is made in any arm. No
statistical query beyond the diagnosis set is scored.

## 6. What would end this line

* The asymmetry disappearing in `arm_balanced` and reversing in `arm_swapped`:
  it was vocabulary size. Reported as such, and the original finding is retired
  to "a property of that corpus".
* The asymmetry surviving all arms: a real candidate mechanism, which then
  needs a pre-registration that opens test, not more dev.
* An arm that does not train: recorded as an arm that did not train, and the
  comparison it was meant to make is reported as unmeasured.

## 7. Cost, stated before it is spent

Two or three corpora at the size of the existing one (~226 MB each), and two or
three 3x3 grids plus their calibration pairs. At the measured per-cell times --
117 s, 313 s, 873 s -- one grid with its calibration is about 80 minutes, so the
whole control is between three and five hours of GPU, run one at a time and
never overlapping a timed device run in the sibling repository.
