# Scale-1 growth data factory

A data-collection line for the serially growing scale-1 model. At every
growth moment it runs a stratified, multi-horizon measurement campaign over
a pool of candidate blocks and records everything that can be recorded
about each one. Choosing the winner is a by-product.

**The product is the DATA.** It exists so that a predictor trained on it can
later rank the 50-100 random blocks the generator produces at each real
growth event. What that predictor predicts is deliberately NOT decided here:
it will be chosen after analysing which inferences the collected data
actually supports, and it will never rest on a single metric. So this line
tunes no ranking rule and settles no question about which horizon or which
measurement "wins" -- it collects, completely and honestly, and leaves those
questions to an analysis that has the data in hand.

- `protocol.md` — the frozen protocol (the plan, as of Phase A).
- `preregistration.md` — everything fixed before the first probe.
- `code/` — the line's modules (Phase B).
- `tests/` — its tests, including the B-0 gate.
- `results/` — small, size-bounded QA outputs only. The ledger lives
  outside git, under `runs/scale1_line_store/`.

Every file in this directory is English by rule, and nothing here is named
after a prior run, a version number, or a legacy driver. The reviews that
led to this protocol are records of the SUPERSEDED plan, not of this line;
they sit beside it in `../2026-08-23-superseded-plan-reviews/`, and the
findings that survived are folded into `protocol.md` sections 14, 15
and 17.

The line is isolated by construction. Two rules govern it:

- **The only tree it may import is `evolutionai/`.** No experiment imports
  another experiment here. A dated experiment folder is a frozen audit
  record, not a library. In practice `code/` imports nothing from the
  library either: it takes what it needs as injected callables, and only
  `tests/` constructs library objects directly.
- **No file in `code/` is copied from anywhere.** Every module is written
  fresh against the protocol. Older code may be READ while writing — that
  is evidence, not a dependency — and where it computes something this line
  also computes, the expectation is RESTATED in
  `tests/frozen_expectations/` as literal data, with the file and date it
  was read from. Not even a test-only import crosses an experiment boundary.

Both rules are enforced mechanically by `tests/test_line_isolation.py`,
alongside four more: no dynamic imports (which would slip past the import
scan), no reads of a library private attribute, English-only sources, and no
symbol named after prior work.

Run artifacts go to new `runs/scale1_line*` subtrees, and the line hangs off
the growth engine at exactly one seam.


## Status

Phase A frozen. Phase B-0 green on the real GPU. Most of Phase B written;
334 tests green.

Wired into rows as of 2026-08-26: the analytic cost family (5.D), the block's
effect on the representation (5.E) and the capability minimal pairs (5.F).
The row contract is `scale1_line_row_v2` and it REFUSES a row that skipped a
scheduled one of them -- the run halts rather than writing a hollow row.

Not yet written: `round_loop`, `admission`, `checkpoints`, `launcher`,
`analysis_adapter`, and the live capability scorer and activation sampler
that the composition root must inject. `late_labels` (5.G) is written and
unwired ON PURPOSE: it is a backfill onto already-committed rows and needs
the round loop that does not exist yet. **No real tour has run.**

A row today carries 11 per-step series and 92 scalar fields plus the three
families above; the serial labels land it around 125-140 scalars.

### The failure mode this line keeps producing

Four defects now, and they have one shape: **the record and the measurement
came apart.** The extreme-horizon stage chose its cohort and never probed.
The rescue lane drew its members and never probed -- and once fixed, probed
only its second tier, which left the recovery criterion deciding nothing. The
screen filled a field that was structurally always empty. Three measurement
families were written, tested, and reached no row at all.

The bottom-stratum defect of 2026-08-26 is the sharpest example so far: every
candidate that failed to construct was promoted to N125, N400 and N1000,
filling the bottom quota at every deep horizon with rows that carry no series.
Nothing about the run looked wrong -- the quota was met, the rows were
written, the event closed, the suite was green -- and the stratum that exists
to teach a predictor what a bad but REAL block looks like held nothing
measurable.

Before calling a module done, the question is not "does the code run" but
**"does this produce a measurement, or only a record?"** And the answer is
worth checking in both directions: a family that measures and never reaches a
row fails exactly as completely as a row that records and never measures.

Run the suite from the REPO ROOT (`code/` shadows the stdlib `code` module):

    ./experiments/data_factory/2026-08-24-scale1-line/tests/run_tests.sh -q
