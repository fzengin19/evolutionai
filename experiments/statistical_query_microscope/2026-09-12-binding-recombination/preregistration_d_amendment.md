# Amendment to pre-registration D — frozen before any model exists

    preregistration_id: binding_recombination_prereg_d
    amendment_id:       binding_recombination_prereg_d_amendment
    frozen_on:          2026-09-12
    amends:             preregistration_d.md
    regenerates data:   no

This amendment changes **no design decision** of D and **no byte** of the
corpus. It exists because one constant that governs the training data was
chosen while the generator was being written rather than before, and the rule
of this lane is that such a constant lives in the pre-registration, not in the
code. It is written now, before any model in this lane has been constructed, so
that it is frozen against the thing it could bias: a training result.

---

## 1. The training difficulty mix is uniform over the eight cells

`preregistration_d.md` and its predecessors specify the eight evaluation cells

    (facts_per_scene, distance) in {4,6,8} x {0,2,5}, minus (4,5)

and require each *evaluation* cell to hold an exact count. They say nothing
about how the 400,000-scene **training** stream distributes over those cells.

Frozen: **uniform over the eight cells.** Each training scene draws its
`(facts_per_scene, distance)` cell uniformly, independently of every other
draw. The calibration streams draw the same way.

The reason, which is the same reason it was chosen when the generator was
written: the evaluation grid treats the eight cells as equal, and any non-uniform
training mix would make a per-cell G1 or G2 result partly a statement about
exposure rather than about the relation. Uniform is the only mix that does not
privilege a cell the evaluation grid treats as equal.

It is implemented as `GeneratorConfig.training_cell_mix = "uniform_over_cells"`
and it is already written into the manifest under `config.training_cell_mix`.
The data on disk was generated under it. What this amendment changes is the
record, not the corpus.

**Disclosure of when this was decided.** It was decided during Delivery 2, not
before it, and `findings.md` says so. It was decided without any model result
in existence — no model has been constructed in this lane, no forward pass has
been run, no loss has been computed on this corpus. It is therefore frozen
against the outcome it could bias, but it is not frozen in the strong sense
that the rest of D is, and this paragraph is the honest form of that claim.

## 2. The corpus is frozen by hash

Delivery 3 trains on exactly these bytes. Any file whose hash differs from this
table is a different experiment and requires a new pre-registration.

| file | bytes | sha256 |
|---|---|---|
| `training.jsonl` | 185,869,950 | `c6c4feb6120f660b743b8bc221b73dc237eb8a3ecbc36b2d1da21ec8d8d33517` |
| `calibration_training.jsonl` | 18,973,867 | `cf5aa6d0b5fdca6cea5fca61fab8c7fc949579338fa6da86a5c44530c6759572` |
| `calibration_holdout.jsonl` | 1,893,822 | `8fed718ef685abe3780bfe6c9f08a396c13952b53b2d97b343f6a491ea1cd6d9` |
| `dev.jsonl` | 14,839,069 | `be5253f321f507742f02b945f9e94c02e4cff2248bfaf47d603fee01c5019e3a` |
| `test.jsonl` | 14,870,605 | `2c3da3b9c88ed3e888cd61d0ab4e85c9a9ef7eee11903fc6200377ff85ed53eb` |

    manifest.json           sha256 b65b935ce42335a41563a4f1db068854b8b486c21786bc1248f1e731cb1e3d48
    generator source        sha256 b28bad77ef1999d02dc27718d1086d8d3e4ac984a801b2909287b7d0db88473f
    seed                    20260912
    examples                508,000  (400,000 / 40,000 / 4,000 / 32,000 / 32,000)
    evaluation cells        32, each exactly 2,000 examples
    abandoned attempts      0 in every stream and every cell

The streams themselves are not tracked in git; the determinism test proves they
are reproducible from the seed byte for byte across processes, and this table
is what a regeneration is checked against.

## 3. What has not been observed

At the moment this file is committed:

* no model object has been constructed in this lane;
* no optimizer, schedule or training loop has been constructed in this lane;
* no forward pass, no loss value and no gradient step has been run on this
  corpus;
* the `dev` and `test` streams have been read only by the generator that wrote
  them and by the invariant tests, which look at structure and never at a
  model's prediction;
* no statistical query has been scored against anything.

Delivery 3 is authorised to run, in this order and no other: optimizer
calibration, frozen learning-rate selection, the nine `(size, seed)` training
cells, the dev G1 gate, and — only if G1 passes — one frozen dump of the test
predictions. The statistical queries are Delivery 4 and do not run here.
