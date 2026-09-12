# Exploratory: a dev-only diagnosis of why G1 failed

    record_id:     binding_recombination_dev_diagnosis
    frozen_on:     2026-09-12
    status:        EXPLORATORY. Not a gate, not a pre-registration, not G2.
    reads:         the frozen dev distributions of the nine trained cells
    does not read: test.jsonl, or any frozen test output (none exists)
    supersedes:    nothing. preregistration_d.md and its amendment stand.

G1 failed: one seed of three at one size cleared it, and the contract asks for
two. `protocol.md` section 7.1 stops the experiment there without a claim in
either direction, and that is where it stopped. This file opens a **separate,
explicitly exploratory** line that asks a different question -- not "does the
model pass" but "what is the model doing instead" -- on the dev block only.

Nothing here can pass or fail anything. No number produced under this record
may be reported as a G2 result, and no query nominated here is admitted to the
G2 candidate list on test without a new pre-registration that nominates it
before test is opened. That constraint is the whole reason this is a separate
file with its own id.

---

## 1. The observation that prompted it

Measured on dev, across all nine models and all sixteen cells:

    U-full top-3 of the true agent      0.9940 - 1.0000
    U-full top-1 of the true agent      0.2620 - 0.9715
    mean rank of the true agent         1.03 - 1.42

The true agent is almost always in the model's first three, including in the
two cells that trained badly (`size_a_seed2` top-1 0.262, top-3 still 0.994).
The models narrow to a very small candidate set and then pick the wrong member
of it. Accuracy falls with `facts_per_scene`, not with `distance`, and `seen`
and `novel_combination` are indistinguishable.

## 2. The hypothesis, written before it is tested

The scene's constraints give the query two half-matches:

    key_relation  agents of the facts whose RELATION matches the query
    key_object    agents of the facts whose OBJECT matches the query
    key_exact     their INTERSECTION -- the answer, by constraint 2
    key_union     their UNION

**Hypothesis.** The model computes something close to the union and fails to
compute the intersection reliably. Under it, the model's top-3 should be close
to the union as a SET, and its top-1 errors should fall on the two distractors
rather than on an unrelated in-scene agent.

## 3. What is arithmetic here and may never be reported as a finding

Measured over all 32,000 dev examples, with `relation_distractors =
object_distractors = 1` frozen in the generator config:

    |key_relation| = 2      in 32000 of 32000
    |key_object|   = 2      in 32000 of 32000
    |key_union|    = 3      in 32000 of 32000
    truth in key_union      32000 of 32000

So, by construction and not by measurement:

* `key_union` has top-1 accuracy **exactly 1/3** and recall of the truth
  **exactly 1.0**;
* `key_relation` and `key_object` have top-1 accuracy **exactly 1/2**;
* `key_window_k` finds the key exactly when `distance < k`, so at
  `d in {0,2,5}` against `k in {1,2,3}` its accuracy is also fixed;
* `key_exact` is the oracle, as `preregistration_c.md` section 9.2 already says.

**"The true answer is inside `key_union`" is therefore a tautology, not a
result.** Reporting it as evidence would repeat exactly the defect that demoted
`key_exact` to an apparatus oracle between pre-registrations B and C. More
generally: in this corpus **no query's ground-truth accuracy carries
information**. Every one of them is a constant of the distractor structure. The
diagnosis lives entirely on the imitation side.

## 4. What is measured, and against what floor

Per `(size, seed)` x cell, on dev, in U-scene:

1. **TV** between each query's distribution and the model's, `0.5 * sum|p-q|`.
2. **Top-1 agreement**, and **agreement conditioned on the model being wrong**.
   A query whose argmax is a tied set of size `m` is credited `1/m` when the
   model's top-1 is in that set -- the same expected-top-1 rule
   `preregistration_c.md` section 9 fixes for ties, so agreement and accuracy
   are computed by one convention.
3. **Set overlap of the model's top-3 with `key_union`**: mean
   `|top3 ∩ union|` out of 3, and the share of examples where the two sets are
   equal.
4. **Where the model's top-1 errors land**: the relation distractor, the object
   distractor, or an agent in neither.

Floors, stated now because they are what the numbers must beat:

| F | E[\|random 3-subset ∩ union\|] | P(a wrong pick is a distractor) |
|---:|---:|---:|
| 4 | 2.250 | 0.667 |
| 6 | 1.500 | 0.400 |
| 8 | 1.125 | 0.286 |

**The test has almost no power at `F = 4`**, where three of the four agents are
in the union by construction. It has real power at `F = 6` and most at
`F = 8` -- which is where the models fail, so the diagnosis is being run where
it can discriminate. Any `F = 4` number is reported with this caveat attached
and is not read as support.

Spearman correlation is not computed. With `F` between 4 and 8 and query
distributions that are uniform over a selected set, the ranking is mostly ties
and the coefficient would be an artefact of the tie convention rather than a
measurement.

## 5. What would count as support, and what would not

Support: at `F = 6` and `F = 8`, mean `|top3 ∩ union|` well above `9/F`, and the
model-wrong top-1 landing on a distractor well above `2/(F-1)`, consistently
across seeds.

Not support: a high overlap at `F = 4`; `truth in union`; any accuracy number;
a single seed.

Against: errors distributed over the non-union agents at roughly the chance
rate, which would say the model is not computing the half-matches at all and
the small rank of the truth comes from something else.

## 6. What this cannot conclude

It cannot conclude that a statistical query explains the model. That claim is
G2's, it is defined on test, and test is closed. It can at most say that a
particular decomposition is worth pre-registering as a candidate before test is
ever opened -- and if it says that, the nomination and this file's date are the
"controlled intervention" that `preregistration_c.md` section 9.3 requires for
extending the candidate list.
