# Recorded scope exception — 2026-09-12, approved by the user

`CLAUDE.md` states one purpose for this repository: build the data-collection
line and start collecting. It also says that a request which does not serve
that line is asked about rather than acted on.

This topic is an exception to it. The user asked for it explicitly, and it is
written down here because an exception that is not written down invalidates the
scope rule itself rather than bending it.

## What is excepted

One experiment, at one path:

    experiments/statistical_query_microscope/2026-09-12-binding-recombination/

Its question is narrow: a synthetic corpus carrying a known relation, whether a
small learned model acquires that relation on held-out families, and how much
of the model's held-out behaviour an explicit target-blind statistical query
can reproduce on the same causal prefix. The learned model is a **microscope**,
not a mechanism to import.

## The boundaries of the exception

- Uses only the public `evolutionai` components — model, training loop,
  evaluator, checkpoint, determinism. It does not modify the package and does
  not monkey-patch it.
- Imports from and copies no other experiment. The clean-lane rule applies
  unchanged: old code may be read as evidence, never depended on.
- Touches no file, config or result of the data-factory line.
- Has its own pre-registration; its constants live there and not in code.
- The only shared resource is the machine. A training run in this lane must not
  overlap a timed device run in the sibling repository.

## What the exception does not grant

The first delivery is the specification only. Code and GPU runs are separately
approved. This is not a precedent for another topic: a request to open scope is
still asked about, as `CLAUDE.md` says.
