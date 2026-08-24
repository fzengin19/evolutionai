# Phase B-0 gate -- report

    date:        2026-08-25
    device:      NVIDIA GeForce RTX 5060 Ti (16 GB), CUDA available
    environment: evoenv (torch 2.13.0+cu130, Python 3.14.6)
    verdict:     GREEN -- 39 tests pass

Run it with `tests/run_tests.sh`.

## What the gate actually exercised

Per protocol H13 the fixture is short, not simulated. It builds a real
`MindNetwork` on CUDA, a real `TrainLoopImpl` over the real token corpus
(`data/dev.bin`, the production vocabulary), a real optimizer, and the real
`GrowthControllerImpl`, then runs two rounds. Nothing is mocked and nothing
runs on a CPU stand-in.

Growth is suppressed for the gate through the engine's OWN detector seam -- a
`SaturationDetector` that never fires -- because a commit inside the fixture
would move the very fields the gate asserts are invariant. The stub campaign
is wired in as a real `LegoRecipe` so the object graph matches the one
collection will use, and the gate asserts it was never reached.

The live context is read through `build_graph(on_round_end=...)`, the engine's
own per-round hook. Nothing private is touched.

## The three risks it retires

**The row contract.** Every row built during the run passes this line's own
validator, and separately carries every field the offline analysis tooling
reads -- checked against `tests/frozen_expectations/`, which restates that
requirement as literal data rather than importing it (protocol H10a).

**The context-freshness trap.** Asserted at ROW level on the live run: two
consecutive rounds differ in exactly `round_index`, `global_step` and
`tokens_consumed`, and agree on `tour_index`, `chain_index`,
`committed_block_count`, `live_parameter_count` and `layer_count`. A separate
test asserts the counters actually advanced, so a frozen pipeline cannot pass
by moving nothing at all. A module-level test would have passed in both cases,
which is how the original failure went unnoticed.

**The sampling ledger.** The seeded draw is replayed 4,000 times over pools of
10 to 20 candidates and its empirical inclusion frequency is compared against
an independently written oracle -- `k/n` derived from the definition of a
uniform draw without replacement, in exact arithmetic -- so the test cannot
pass by agreeing with the implementation. Deterministic lanes are asserted to
record a null inclusion probability, and a row claiming 1.0 for a rank-selected
candidate is rejected by the contract. An interrupted event is replayed and the
ledger is asserted to append a new attempt, never collide on a full key, return
the last attempt to readers, and report every multi-attempt cell.

## Two things the gate does NOT establish

It does not touch the probe, the horizons, the anchor suite, the capability
sets or any of the section 5.D-5.G measurement families -- all of that is
phase B. And it runs at the PROPOSAL horizon, where the anchor suite is not
scheduled, so the anchor block is exercised only in its `not_scheduled` form.

## One property worth recording

The line's module directory is `code/`, which is the project's experiment-lane
convention and also a standard-library module name. Running pytest from inside
the line directory puts it first on `sys.path` and breaks pytest itself before
any test runs. The test tree therefore loads the package from its path under an
explicit name, and `tests/run_tests.sh` runs from the repository root.
