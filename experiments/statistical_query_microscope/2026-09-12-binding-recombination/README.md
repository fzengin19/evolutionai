# 2026-09-12 — binding and recombination

`protocol.md` is the design; `preregistration_d.md` freezes every number in it
and `preregistration_d_amendment.md` adds the one constant D omitted — the
uniform training difficulty mix — and freezes the corpus by hash. A, B and C
are superseded and kept unmodified: A held out symbols the model could never
have learned, B made an oracle the subject of its gate, C carried a wrong
chance floor and a wrong padding identity. Nothing was collected under any of
them.

Delivery 2 — the generator, its manifest and its invariant tests — is built and
committed. `results/corpus/manifest.json` records what it produced; the streams
themselves are regenerable from the seed and are not tracked. `findings.md`
carries one entry per delivery.

Delivery 3 is the learned instrument: optimizer calibration, the nine
`(size, seed)` training cells, the dev G1 gate, and a single frozen dump of the
test predictions if G1 passes. No statistical query is scored before Delivery 4.

Read `protocol.md` §2 before proposing anything here: this experiment does not
promote, does not claim anything about natural text, and does not treat a
picture of a network's internals as a result.
