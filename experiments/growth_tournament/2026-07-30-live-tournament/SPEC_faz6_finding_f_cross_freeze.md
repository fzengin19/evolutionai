# SPEC — Faz 6 Finding F: prefix cross-connections are never frozen (CRITICAL)

## 0. Context

Found by the adversarial-debugger lens of the mandatory post-fix 5-way
QA round (AGENTS.md §8.5) run against commit `b0ff1b3` ("Fix Faz 6 QA
findings A-E"). This is a real, pre-existing production bug that Finding
A's new check (in the prior SPEC) correctly exposes but does not fix —
without this fix, Finding A's `_assert_frozen_base` extension will
FALSE-FIRE (crash) on the first real multi-block growth commit, because
the underlying freeze mechanism never actually freezes what the
assertion expects it to.

## 1. Finding F — `frozen_param_ids` never includes prefix cross-connections

**File:** `evolutionai/growth/trainable_window.py`

**Problem (verified by reading the code directly):**
```python
def frozen_param_ids(net: nn.Module, n: int) -> set[int]:
    ...
    for blk in net.blocks[:frozen_count]:
        for p in blk.parameters():
            ids.add(id(p))
    return ids
```
This only ever adds `net.blocks[:frozen_count]` parameters. It NEVER
touches `net.cross_connections`. `trainable_param_ids` (the sibling
function) explicitly adds the SUFFIX cross-connections
(`net.cross_connections[frozen_count:]`) to the trainable set, but no
function anywhere adds the PREFIX cross-connections
(`net.cross_connections[:frozen_count]`) to either set.

Trace through `apply_trainable_window`'s main loop for a prefix
cross-connection parameter `p` when `include_top_level=True` (the
production default, set via
`bool(getattr(self, "_trainable_top_level", True))` in
`growth_controller.py:539,662,825`):
```python
for p in net.parameters():
    if id(p) in frozen_ids:      # p is NOT here (frozen_param_ids never adds it)
        ...
    elif id(p) in trainable_ids:  # p is NOT here either (only suffix cross is added)
        ...
    elif not include_top_level:   # False, this branch doesn't run
        ...
    # p falls through ALL THREE branches -- untouched.
```
The parameter's `requires_grad` is left at whatever it was
(PyTorch's `nn.Parameter` default is `True`), and it stays in the
optimizer's `param_groups` (the optim-mutation loop also only removes
`frozen_ids` members). **When this actually bites in production depends
on the BASE model's per-block `cross` config, not simply on commit
count** — growth-time docked cross-connections default to
`dock_cross_kind="none"` (empty, harmless if left untouched), but the
BASE model's own blocks can have non-`"none"` cross (e.g.
`genesis_hybrid_block_specs`'s deep-tail blocks, `cross_kind >=
int(n_layers * 0.6)`, are `"hyper"` — see §1's test-reproduction
below for the concrete numbers). As soon as the frozen prefix's index
range (`[0, frozen_count)`) reaches far enough to include one of those
non-`"none"` BASE blocks, that cross-connection stays wrongly
trainable — contrary to the project's CORE PARADIGM (`CLAUDE.md`
§"Efficient frozen-base growth": the frozen base must have
`requires_grad=False` for both correctness and the VRAM/compute
savings the split-forward exists for) and contrary to what the prior
round's Finding A fix now asserts.

This is NOT limited to the `include_top_level=False` path -- that path
already correctly freezes prefix cross-connections via its catch-all
(`frozen_ids.update(id(p) for p in net.parameters() if id(p) not in
trainable_ids)`), so it is unaffected. Only `include_top_level=True`
(the common production default) has the gap.

**Required change:**
```python
def frozen_param_ids(net: nn.Module, n: int) -> set[int]:
    """Return ``id(p)`` for every parameter in the frozen prefix.

    Frozen prefix = ``net.blocks[0 : len(net.blocks) - n]`` (empty when
    ``len(net.blocks) <= n``), PLUS the prefix's cross-connections
    (``net.cross_connections[0 : len(net.blocks) - n]``) -- the frozen
    base is not just the blocks, it is everything upstream of the
    trainable island, cross-connections included. ``n`` is the window
    size; ``n >= 1``.
    """
    n_blocks = len(net.blocks)
    if n < 1:
        raise ValueError(f"trainable window size must be >= 1; got {n}")
    frozen_count = max(0, n_blocks - n)
    ids: set[int] = set()
    for blk in net.blocks[:frozen_count]:
        for p in blk.parameters():
            ids.add(id(p))
    if hasattr(net, "cross_connections") and net.cross_connections:
        for cross in net.cross_connections[:frozen_count]:
            for p in cross.parameters():
                ids.add(id(p))
    return ids
```
This mirrors the EXACT pattern `trainable_param_ids` already uses for
the suffix side (lines 87-90 of the same file) -- same `hasattr`
guard, same slicing idiom, just `[:frozen_count]` instead of
`[frozen_count:]`. The two slices are complementary and never
overlap, so this cannot double-count or conflict with
`trainable_param_ids`'s suffix-side additions.

**Do NOT touch** `evolutionai/model/network.py`'s
`forward_split_for_backward` / `_forward_base_with_prior` -- those use
an explicit `torch.no_grad()` context for the frozen-prefix forward
pass, which is independent of the `requires_grad` flag and already
correctly avoids building an autograd graph for the prefix regardless
of this bug. This fix is about the `requires_grad` flag + optimizer
`param_groups`/`state` membership, a separate (also real) correctness
concern: without it, a prefix cross-connection could still receive an
optimizer update if gradients ever reached it through any other call
path (e.g. a full non-split `forward()`), and it wastes optimizer
state memory for parameters that should never be touched.

**IMPORTANT CORRECTION (spec-critic round 1 caught this — do not repeat
the mistake):** the earlier draft of this SPEC proposed a NEW test file
at a non-existent `tests/unit/growth/` path, and proposed fabricating a
net by "duplicating TINY_SPEC's block-1 `cross: hyper` config" — this
conflated the BASE model's per-block `cross` config (which CAN be
non-`"none"`, e.g. `"hyper"`) with growth-time `dock_cross_kind`
(defaults to `"none"` per `evolutionai/core/types/records_growth.py:87`,
`growth_controller.py:898`, `wiring.py:518` — growth-created
cross-connections default to empty). These are TWO DIFFERENT knobs.
Do NOT build the reproduction around `dock_cross_kind`.

**The correct, already-existing reproduction vector:** the REAL
production base topology (`evolutionai/config/growth.py`'s
`genesis_hybrid_block_specs`, used verbatim by
`tests/growth/test_trainable_window.py`'s `_build_default_net()` --
same comment: "the SAME net the production wiring builds") sets
`cross = "hyper"` for every layer index `>= int(n_layers * 0.6)` (the
"deep tail", `evolutionai/config/growth.py:225,234`). For the test
suite's `_TEST_N_LAYERS = 16`, that is layers 9-15 -- SEVEN real,
non-empty `HyperCross` modules already present in the BASE model,
independent of any growth/dock event. `test_trainable_partition_n2_after_two_commits`
(tests/growth/test_trainable_window.py:345-391) already builds this
exact net, appends 2 passthrough blocks (`_append_passthrough_block`,
`dock_cross_kind="none"` -- irrelevant, these are the NEW trainable
blocks, not what we're testing), and calls
`apply_trainable_window(net, optim, n=2)` -- giving
`frozen_count = 18 - 2 = 16`, which covers ALL 16 base layers,
INCLUDING the 7 real `HyperCross` modules at indices 9-15. **This test
already reproduces Finding F's bug on every run -- it just never
asserted anything about `cross_connections`, so nobody noticed.**

**Acceptance (mechanical + behavioral):**
1. `grep -n "cross_connections" evolutionai/growth/trainable_window.py`
   shows the new block inside `frozen_param_ids` (not just the
   existing one inside `trainable_param_ids`).
2. EXTEND `test_trainable_partition_n2_after_two_commits`
   (`tests/growth/test_trainable_window.py:345-391`) — after the
   existing block-level assertions, add (mirroring their exact style,
   checked INDEPENDENTLY of `frozen_param_ids` itself, not by calling
   it, so the test cannot be circularly satisfied by a still-buggy
   function):
   ```python
   # Frozen prefix cross-connections -> requires_grad=False (Finding F)
   for cross in net.cross_connections[:frozen_count]:
       for p in cross.parameters():
           assert not p.requires_grad, (
               "frozen prefix cross-connection params must have "
               "requires_grad=False (Finding F)"
           )
   # Trainable tail cross-connections -> requires_grad=True
   for cross in net.cross_connections[frozen_count:]:
       for p in cross.parameters():
           assert p.requires_grad, (
               "trainable tail cross-connection params must have "
               "requires_grad=True"
           )
   ```
   Before the fix, this MUST fail (there are real `HyperCross`
   parameters at indices 9-15, all within `frozen_count=16`, still
   `requires_grad=True`). After the fix, it passes.
3. EXTEND `test_frozen_blocks_drop_optimizer_state_and_param_groups`
   (`tests/growth/test_trainable_window.py:519-562`) similarly, but
   check against `optim.param_groups`/`optim.state` DIRECTLY rather
   than via `frozen_ids = frozen_param_ids(net, 2)` (the existing
   `frozen_ids` variable is not independent ground truth -- before the
   fix it also omits cross-connections, so a check against it alone
   cannot catch this bug; that is WHY this test didn't catch it originally).
   Add:
   ```python
   # Independent of frozen_ids: directly collect prefix cross-connection
   # param ids and check them against optim state (Finding F -- frozen_ids
   # itself was the buggy source of truth before this fix).
   prefix_cross_ids = {
       id(p)
       for cross in net.cross_connections[:frozen_count]
       for p in cross.parameters()
   }
   for group in optim.param_groups:
       for p in group["params"]:
           assert id(p) not in prefix_cross_ids
   for p in optim.state.keys():
       assert id(p) not in prefix_cross_ids
   ```
4. On `_assert_frozen_base` integration (spec-critic H2): the prior
   round's Finding A already added an independent, passing test
   (`test_run_kosu_a.py::test_frozen_base_spy_on_real_train_loop`)
   proving the ASSERTION correctly fires when a cross-connection
   param is wrongly left trainable. This SPEC's items 2/3 above prove
   the FREEZE MECHANISM (`apply_trainable_window`) now correctly
   produces the state that assertion expects, using the real
   production topology. Together they are the full integration proof;
   this SPEC does NOT chain them into one test because doing so would
   require importing `run_kosu_a.py` (experiments lane) from
   `tests/growth/` (evolutionai's own test tree), which risks tripping
   the `experiments_forbidden` import-linter contract for no added
   coverage.

**Explicit Tier 2 command (torch/GPU required, run via `~/.evoenv`):**
```
python -m pytest tests/growth/test_trainable_window.py::test_trainable_partition_n2_after_two_commits tests/growth/test_trainable_window.py::test_frozen_blocks_drop_optimizer_state_and_param_groups -v
```
Both must PASS after the fix. Claude should also re-run (regression
check, must still pass unchanged):
```
python -m pytest experiments/growth_tournament/2026-07-30-live-tournament/code/test_run_kosu_a.py::test_frozen_base_spy_on_real_train_loop experiments/growth_tournament/2026-07-30-live-tournament/code/test_run_kosu_a.py::test_resume_crash_window_committed_trailing_hard_stops experiments/growth_tournament/2026-07-30-live-tournament/code/test_run_kosu_a.py::test_resume_crash_window_rolled_back_trailing_discards experiments/growth_tournament/2026-07-30-live-tournament/code/test_checkpoint_roundtrip.py -v -m "not gpu"
```

## 2. Minor cleanup (found in the same QA round, LOW severity, bundle here)

**2a.** `experiments/growth_tournament/2026-07-30-live-tournament/code/run_kosu_a.py`
~line 3368-3372: the comment above the crash-window branch still says
"we discard the trailing entry" — stale since the prior round's
Finding E made this conditional. Update to:
```python
        # Cross-check log ahead of checkpoint: if the run state is
        # at event_index == n_done - 1, the run is consistent; if
        # the run state is at n_done - 2 and the log has n_done
        # entries, the log is ahead by one -- resolve via
        # _resolve_resume_crash_window (hard-stop if the trailing
        # entry is committed, discard otherwise; RUN_SPEC.md §4.3).
```

**2b.** `run_kosu_a.py` ~line 3524-3526: `hold_reason` says "two
consecutive validation windows had non-positive loss drop" but
Finding C (prior round) made non-finite signals also count toward the
same streak. Update the message to mention both:
`"two consecutive validation windows had non-positive or non-finite
loss drop"`.
**Acceptance:** `grep -n "non-positive or non-finite loss drop"
experiments/growth_tournament/2026-07-30-live-tournament/code/run_kosu_a.py`
finds it.

**2c.** `experiments/growth_tournament/2026-07-30-live-tournament/code/test_run_kosu_a.py`
~line 3157-3158: `torch.load(closing_dst, map_location="cpu",
weights_only=False)` — inconsistent with Finding D's tightening. This
call reads only `payload["extra"]["sampler_state"]`, and
`get_sampler_state()` (`evolutionai/data/corpus.py:204`) returns
`dict[str, int]` -- plain primitives, no tensors, no custom classes --
so `weights_only=True` is safe here (verified: no
`torch.serialization.add_safe_globals` needed). Change to
`weights_only=True`.
**Acceptance:** `grep -n "weights_only=False"
experiments/growth_tournament/2026-07-30-live-tournament/code/test_run_kosu_a.py`
returns ZERO matches.

## TEST PLAN

**Tier 1 (pure-lane, torch-free, automated gate):** no change to the
existing gate command from the prior SPEC — this fix's new/extended
tests (item 1.2/1.3 above) need torch (real `nn.Module` networks), so
they are NOT part of the `.venv` pure-lane gate; they run under Tier 2.
The mechanical grep checks from items 1.1, 2a, 2b, 2c above ARE
torch-free and should be run as part of the implementer's own
self-verification, though they are not wired into the `.venv` pytest
gate command (they are plain `grep`, run them directly).

**Tier 2 (torch/GPU, Claude runs manually via `~/.evoenv` post-merge)
— exact commands:**
```
python -m pytest \
  tests/growth/test_trainable_window.py::test_trainable_partition_n2_after_two_commits \
  tests/growth/test_trainable_window.py::test_frozen_blocks_drop_optimizer_state_and_param_groups \
  -v
python -m pytest \
  experiments/growth_tournament/2026-07-30-live-tournament/code/test_run_kosu_a.py::test_frozen_base_spy_on_real_train_loop \
  experiments/growth_tournament/2026-07-30-live-tournament/code/test_run_kosu_a.py::test_resume_crash_window_committed_trailing_hard_stops \
  experiments/growth_tournament/2026-07-30-live-tournament/code/test_run_kosu_a.py::test_resume_crash_window_rolled_back_trailing_discards \
  experiments/growth_tournament/2026-07-30-live-tournament/code/test_checkpoint_roundtrip.py \
  -v -m "not gpu"
```
All must PASS. The second command is a pure regression check (these
already passed before this SPEC; confirming Finding F's fix did not
break them).
1. The extended `test_trainable_partition_n2_after_two_commits` (item 2).
2. The extended `test_frozen_blocks_drop_optimizer_state_and_param_groups` (item 3).
3. Re-run `test_frozen_base_spy_on_real_train_loop` to confirm no
   regression.
4. Re-run the full Tier 2 suite from the prior SPEC (checkpoint
   round-trip, both resume-hardstop cases) to confirm nothing else
   broke.

## Out of scope

- Any change to `evolutionai/model/network.py`'s split-forward
  mechanism — checked, unaffected (uses `no_grad()` context, not
  `requires_grad`).
- The pre-existing 5146 naming-lint violations — unrelated, untouched
  by this SPEC's files.
