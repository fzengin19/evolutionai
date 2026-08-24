# Scale-1 growth data factory

A data-collection line for the serially growing scale-1 model. At every
growth moment it runs a stratified, multi-horizon measurement campaign over
a pool of candidate blocks and records everything that can be recorded
about each one. Choosing the winner is a by-product.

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

- **The only tree it imports is `evolutionai/`.** No experiment imports
  another experiment here. A dated experiment folder is a frozen audit
  record, not a library.
- **No file in `code/` is copied from anywhere.** Every module is written
  fresh against the protocol. Older code may be READ while writing — that
  is evidence, not a dependency — and where it computes something this line
  also computes, it is used offline as a TEST ORACLE so parity is proven
  rather than assumed. Oracles live in `tests/` and are never on a runtime
  import path.

Run artifacts go to new `runs/scale1_line*` subtrees, and the line hangs off
the growth engine at exactly one seam.
