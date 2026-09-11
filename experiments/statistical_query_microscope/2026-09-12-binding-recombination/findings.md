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
