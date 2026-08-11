# SPEC: Faz 6 intermediate checkpoints + graceful stop for the Kosu A round loop (extend, do not duplicate)

## 0. Why this SPEC exists

The scale_1 gate-debug run (`SPEC_faz6_scale1_gate_debug_run.md`, merged)
reproduced the production stuck-gate phenomenon and was stopped by
`Ctrl-C` after ~150 rounds / ~7,000 post-commit steps. Two root-cause
councils (`20260811-090958-council-424`, 33 hypotheses;
`20260811-093014-council-917`, seeded with the first council's ledger)
converged on the SAME judge-ratified recommendation:

> "Snapshot the live run now, pause/stop it, and first establish a
> measurement protocol using adjacent/intermediate checkpoints,
> per-layer relative deltas, and verified applied-update logging."

Executing that recommendation on the stopped run failed for two
concrete, structural reasons, both confirmed by a comprehensive
scout audit (job `20260811-102104-1654643-9dab80`) BEFORE this SPEC
was written (do not re-derive -- these are read facts, not guesses):

1. **No intermediate checkpoints exist for a growth/decay segment.**
   `run_kosu_a.py`'s only checkpoint-writing hook during the round
   loop is `_on_round_end` (`run_kosu_a.py:2773-2835`), and it saves
   ONLY on `outcome=="committed"` (line 2818) or at the five ceiling/
   HOLD/round-cap exit points (`run_kosu_a.py:3420-3423` [base phase,
   `kind="base_ceiling"`], `3578,3611,3634,3661`).
   Every NO-GROW round -- which is what the entire stuck-gate window
   consists of -- returns `None` from `_record_round_outcome()` and
   skips the save entirely (`run_kosu_a.py:2800-2802`). The two
   councils' recommended protocol needs SEVERAL checkpoints spanning
   that window to diff against each other; today there are only two
   for the whole run (pre-growth base, and base-phase closing), zero
   after the commit.
2. **No graceful external stop exists for this driver.** `Ctrl-C`
   raises `KeyboardInterrupt`, which is a `BaseException`, not an
   `Exception` -- `run()`'s `except Exception:` handler
   (`run_kosu_a.py:3331`) does not catch it, so the `finally:` block
   only closes `RoundLogger` (`run_kosu_a.py:3340-3343`); no model
   checkpoint is written. The project already has a complete,
   filesystem-based graceful-stop mechanism
   (`evolutionai/runtime/stop_sentinel.py`) wired into
   `scripts/train_base.py:548-566` and `scripts/grow.py:1462-1497`,
   but `run_kosu_a.py` never imports or uses it.

**Hard constraint (non-negotiable):** every fix below is a targeted
EXTENSION of an existing, already-wired component (the same
checkpoint writer, the same manifest, the same `StopSentinel` class
used elsewhere). **No new checkpoint format, no new writer, no new
stop channel.** If an implementer finds they need one, STOP and
escalate -- an existing seam was missed.

## 1. The existing pipe (verified by direct code read + the scout audit
   above -- do not re-derive, just extend)

```
_on_round_end(round_idx)                    (run_kosu_a.py:2773, called by
    GrowthControllerImpl._end_round after EVERY round: no-grow,
    rollback, AND commit)
        |
        +-- self._observe_history()
        +-- outcome = self._record_round_outcome()   (None on no-grow)
        +-- IF outcome == "committed": save via
        v       self._save_run_state_after_commit()
save_run_state(run_dir, spec, net=, optim=, state_store=,
    event_index=, catalog_hash=, checkpoint_kind="growth_boundary")
    (run_kosu_a.py:1056-1131) -- GENERIC, does not require a growth
    event to have just fired; already called from THREE sites
    (_save_run_state_after_commit:2981-3018,
    _save_resumable_checkpoint_for_ceiling:3913-3970, and the base
    phase). Writes: state_store.capture(net, optim) + event_index +
    catalog_hash + architecture_fingerprint + param_count +
    spec_fingerprint, pickled, atomic tmp->fsync->replace, THEN
    _append_checkpoint_manifest() (hash-chained
    checkpoint_manifest.json), THEN _publish_checkpoint_alias().
```

```
StopSentinel(run_dir)                       (evolutionai/runtime/
    stop_sentinel.py:28-92) -- time-cached, latching reader of
    <run_dir>/STOP. .clear_stale() at launch, .requested() polled at
    a round/step boundary. Already the PROJECT'S OWN documented
    graceful-stop mechanism, wired identically in
    scripts/train_base.py:548-566 and scripts/grow.py:1462-1497 (both
    OUTSIDE this file). Not touching the model/optimizer/CUDA -- pure
    filesystem flag.
```

Confirmed facts that constrain the design (checked against the real
source, not assumed):

- `_KosuASpec` (`run_kosu_a.py:105-267`) has NO `ckpt_interval_s` /
  `ckpt_keep`-style fields of its own. Those names exist only on
  `evolutionai/config/base_run.py`'s `BaseRunSpec` (lines 135, 139),
  used exclusively for the BASE phase via `PeriodicCheckpointDriver`
  (`evolutionai/training/periodic_checkpoint.py`) -- a *different*
  writer with a *different*, non-manifest checkpoint format
  (`_ckpt_name`/glob-based rotation, `evolutionai/training/
  periodic_checkpoint.py:53,147-154`). It is NOT reusable for the
  growth/decay round loop's manifest-tracked checkpoints without
  producing a second, inconsistent checkpoint format -- do not import
  or invoke `PeriodicCheckpointDriver` here. This SPEC adds a NEW
  field directly to `_KosuASpec`, in the same
  "driver tunables" section as `checkpoint_dir_name` et al.
  (`run_kosu_a.py:207-210`).
- `load_run_state()` (`run_kosu_a.py:1305-1430`) walks the ENTIRE
  manifest entry chain and requires **every** historical entry's
  payload file to still exist on disk (`entry_path.is_file()` check
  inside the `for entry in entries:` loop, `run_kosu_a.py:1374-1377`)
  -- not just the latest. **Deleting any past checkpoint's `.pt` file
  while its manifest entry remains breaks resume for the WHOLE run**
  (`WiringError("checkpoint manifest contains a missing or non-file
  payload")`). This rules out rotation/`keep_last` deletion of
  periodic checkpoints under the current manifest design -- see §2.
- `self.run_dir` is set in `KosuADriver.__init__`
  (`run_kosu_a.py:1722`), before the base phase runs -- a
  `StopSentinel` can be constructed there unconditionally.
- The `stop_flag` lambda passed to
  `self._session.growth_controller.run(...)`
  (`run_kosu_a.py:3591-3597`) is the ONLY place growth-round
  admission is gated on an external condition today (ceiling / event
  target / health failure). Adding one more `or` clause is additive
  and changes nothing else about it.
- `_save_resumable_checkpoint_for_ceiling(*, event_index, kind)`
  (`run_kosu_a.py:3913-3970`) is the existing generic "stop cleanly,
  write a resumable checkpoint, tag it with a `kind`" helper, already
  called from four sites with four different `kind` strings
  (`total_ceiling`, `hold`, `event_ceiling`, `round_ceiling`) -- a
  fifth `kind` (`"stopped_by_operator"`) is additive, not a new
  mechanism.

## 2. Out of scope for THIS SPEC (explicitly deferred, do not implement)

- **Rotation / deletion of periodic checkpoints.** Per §1's
  `load_run_state` finding, the hash-chained manifest requires every
  historical payload to remain on disk; safely pruning old entries
  would mean rewriting the chain (re-linking `previous_entry_hash`
  for the surviving entries) -- a materially bigger, riskier change
  than this SPEC's purpose. The ONLY volume control in this SPEC is
  the round-interval itself: pick a large-enough interval that the
  checkpoint count for a bounded debug run stays small (see §3.1's
  sizing note). A future SPEC may add manifest-aware rotation if a
  long-running debug run's disk usage becomes a real (not
  hypothetical) problem -- do not preempt it here.
- **Per-layer weight-delta computation.** This SPEC only makes
  intermediate checkpoints EXIST. Computing `‖p_t - p_{t-1}‖` per
  A_seq layer from two saved checkpoints is a retrospective, read-only
  analysis (diff two `state_store.capture()` payloads) that belongs in
  this experiment folder's `code/` as a standalone analysis script
  once checkpoints exist to diff -- NOT new `evolutionai/` or
  `run_kosu_a.py` production code, and NOT part of this SPEC.
- **Making `Ctrl-C` itself fully safe.** §3.3 adds a best-effort
  emergency save on `KeyboardInterrupt` as a safety net, but the
  DOCUMENTED, correct way to stop this driver gracefully is the STOP
  sentinel file (§3.2) -- exactly like `train_base.py`/`grow.py`
  already document for their own drivers. This SPEC does not attempt
  to guarantee zero lost work on every possible interrupt timing.
- **Any change to growth ADMISSION or ROLLBACK decisions.** Nothing
  in this SPEC touches `GateAwareNaturalTrigger`, the regression
  gate, or `_record_round_outcome`'s outcome classification. A
  behavior-identical run before/after this SPEC (with the new field
  left at its default) is a hard acceptance requirement.
- **Wiring `debug_ckpt_round_interval` into `RUN_A_SPEC`.** The
  production spec's default stays `0` (disabled) -- this SPEC targets
  the debug-run lane. `run_kosu_a_scale1_debug.py`'s own spec (§3.4)
  is the only spec instance this SPEC turns the feature on for.

## 3. Design

### 3.1 `run_kosu_a.py` -- one new field + one new periodic-save method

Add to `_KosuASpec`, physically near `checkpoint_dir_name`
(`run_kosu_a.py:207-210`) but as its OWN subsection with its own
comment header, NOT inside the `# ---- driver tunables (test-only
overrides) ----` block those four fields sit under -- unlike them,
`debug_ckpt_round_interval` is read by the production driver code
path (`_on_round_end`), not only by tests, so labeling it a test-only
override would be actively misleading:

```python
# ---- intermediate debug checkpointing (round-loop, opt-in) ----
# 0 (default) disables periodic mid-round checkpointing entirely --
# byte-identical to today's behavior. N > 0 saves a resumable
# checkpoint every N rounds via _on_round_end, REGARDLESS of outcome
# (no-grow rounds included), reusing save_run_state's exact writer.
# Deliberately NOT a rotation/keep_last pair -- see the SPEC's §2 for
# why periodic-checkpoint deletion is unsafe under the current
# hash-chained manifest. Pick N so the expected checkpoint COUNT for
# a bounded debug run stays small; a scale_1 checkpoint (net + SF-
# NorMuon optimizer state: m/v/x/z per tracked param) is roughly
# 150-200 MB, so N=10 over a ~200-round stuck-gate window is ~20
# checkpoints, ~3-4 GB -- acceptable for a background debug run.
debug_ckpt_round_interval: int = 0
```

New method on `KosuADriver`, called from `_on_round_end`
(`run_kosu_a.py:2773`) AFTER the existing `if not self.
_checkpointing_active or self._session is None: return` early-return
(line 2798) -- **CRITICAL, do not place it before that guard.**
`_checkpointing_active` is `False` not only before the growth session
exists, but also DURING REPLAY (`run_kosu_a.py:1754-1761`: rebuilding
the architecture from recorded winners on resume flips it back to
`True` only once replay completes, per `growth_controller.py:730-748`'s
replay path). A periodic save that fires mid-replay would write a
checkpoint of a PARTIALLY-reconstructed net/optimizer into the
manifest -- silently corrupting resume for a LATER resume attempt.
The existing guard already excludes both "no session yet" and "replay
in progress"; the periodic save only needs to ALSO run on rounds the
commit-only path skips (no-grow, rollback), so it must sit after that
guard and before -- not gated on -- `outcome = self.
_record_round_outcome()`:

```python
def _maybe_save_periodic_debug_checkpoint(self, round_idx: int) -> None:
    """Opt-in intermediate checkpoint, independent of growth outcome.

    No-op when the feature is off (default) or no session exists yet
    (base phase). When on, fires every ``debug_ckpt_round_interval``
    rounds via the SAME save_run_state writer _save_run_state_after_
    commit/_save_resumable_checkpoint_for_ceiling already use, tagged
    checkpoint_kind="periodic_debug" so it is distinguishable in the
    manifest from growth-boundary/ceiling checkpoints. A write failure
    here must NOT abort the run (unlike the post-commit save, which
    intentionally is fatal) -- a debug convenience missing one sample
    is not worth stopping an otherwise-healthy run over.
    """
    interval = int(self.spec.debug_ckpt_round_interval)
    if interval <= 0 or self._session is None:
        return
    if int(round_idx) % interval != 0:
        return
    from evolutionai.model.catalog import compute_catalog_hash

    n_done = self._event_log_size()
    try:
        save_run_state(
            self.run_dir,
            self.spec,
            net=self._session.net,
            optim=self._session.optimizer,
            state_store=self._session.state_store,
            event_index=int(n_done) - 1,
            catalog_hash=compute_catalog_hash(),
            checkpoint_kind="periodic_debug",
        )
    except Exception as exc:
        print(
            f"[run_kosu_a] WARNING: periodic debug checkpoint at round "
            f"{round_idx} failed (non-fatal): {exc!r}",
            file=sys.stderr,
        )
```

Call site: `_on_round_end` gains one line,
`self._maybe_save_periodic_debug_checkpoint(_round_idx)`, placed
immediately AFTER the existing `if not self._checkpointing_active or
self._session is None: return` guard (line 2798) and BEFORE `outcome
= self._record_round_outcome()` (line 2800) -- guaranteeing it only
ever runs on a LIVE (non-replay) round with a real session, exactly
the same precondition `_save_run_state_after_commit` already relies
on, and unconditionally on outcome (no-grow rounds included, which is
the entire point).

`event_index=int(n_done) - 1` mirrors the existing convention at
every other `save_run_state`/`_save_resumable_checkpoint_for_ceiling`
call site (`-1` when zero events have completed yet). This is
correct for a periodic save mid-segment: it records "as of the last
completed event", exactly like the ceiling-save call sites already
do for a save that happens between events.

### 3.2 `run_kosu_a.py` -- wire the existing `StopSentinel`

Add an optional keyword-only constructor parameter, matching this
class's existing DI-seam style (`observed_predicate`,
`corpus_factory`, etc. at `run_kosu_a.py:1708-1721` are all
injectable-with-a-production-default):

```python
def __init__(
    self,
    run_dir: Path,
    spec: _KosuASpec,
    *,
    ...  # existing params unchanged
    stop_sentinel: StopSentinel | None = None,
) -> None:
    self.run_dir = Path(run_dir)
    ...
    self._stop_sentinel = (
        stop_sentinel if stop_sentinel is not None
        else StopSentinel(self.run_dir)
    )
```

This gives tests a seam to inject a `StopSentinel` constructed with
`poll_interval_s=0.0` (or a fake `time_fn`), avoiding a real 1-second
sleep in test item 7 below (`StopSentinel.requested()` time-caches at
`poll_interval_s` -- `evolutionai/runtime/stop_sentinel.py:70-77` --
a real-file-touch test against the production default would be
flaky/slow without this seam). Production callers pass nothing and
get today's behavior (a real sentinel at `self.run_dir`).

At the start of `_run_impl` (`run_kosu_a.py:3400-3401`, alongside the
existing `self.run_dir.mkdir(...)` / `self.results_dir.mkdir(...)`
calls), clear a stale sentinel from a previous run in the SAME style
`train_base.py:551-553` already uses:

```python
if self._stop_sentinel.clear_stale():
    print(
        f"[run_kosu_a] stale STOP sentinel cleared at "
        f"{self._stop_sentinel.path}",
        file=sys.stderr,
    )
```

Extend the `stop_flag` lambda (`run_kosu_a.py:3591-3597`) with one
more `or` clause:

```python
self._session.growth_controller.run(
    stop_flag=lambda: self._ceiling_reached(
        self.spec.total_ceiling_seconds,
    )
    or self._event_log_size() >= int(self.spec.growth_events)
    or self._growth_health_failed()
    or self._stop_sentinel.requested(),
)
```

After `growth_controller.run()` returns, the existing code (lines
3621-3679) computes `event_ceiling_hit`/`total_ceiling_hit`, handles
those, then falls into `target_events = int(self.spec.growth_events);
if n_done < target_events:` (lines 3655-3673, the "round_ceiling"
fallback) before finally reaching `status="complete"` (line 3674-3679)
as the LAST, unconditional fallback when nothing else matched --
**there is no earlier explicit "target reached" branch**; "complete"
is whatever's left after every other named reason is ruled out. This
matters: an operator-stop check MUST NOT be able to fire when
`n_done >= target_events`, or a run that naturally finished in the
same round a stale/coincidental `STOP` file exists would be
mislabeled `stopped_by_operator` instead of `complete`. The fix is to
nest the check INSIDE the existing `if n_done < target_events:` block
(same precondition the `round_ceiling` fallback already uses, so
"stopped_by_operator" can only ever replace "round_ceiling", never
"complete", "event_ceiling", or "total_ceiling"):

```python
target_events = int(self.spec.growth_events)
if n_done < target_events:
    if self._stop_sentinel.requested():
        self._save_resumable_checkpoint_for_ceiling(
            event_index=int(n_done) - 1,
            kind="stopped_by_operator",
        )
        return self._build_status(
            status="stopped_by_operator",
            reason="graceful stop requested via STOP sentinel file",
            events=int(n_done),
            base_status=base_status,
        )
    self._save_resumable_checkpoint_for_ceiling(
        event_index=int(n_done) - 1,
        kind="round_ceiling",
    )
    return self._build_status(
        status="round_ceiling",
        reason=(
            f"max_rounds_cap exhausted after {n_done} of "
            f"{target_events} growth events"
        ),
        events=int(n_done),
        base_status=base_status,
    )
```

(This replaces, not duplicates, the existing `round_ceiling` block at
lines 3656-3673 -- the implementer edits that block in place, adding
the `stop_sentinel` branch ahead of its existing body.) A `STOP` file
that appears while `event_ceiling_hit`/`total_ceiling_hit` is also
true is intentionally reported under that ceiling's own status, not
`stopped_by_operator` -- both are legitimate, and the ceiling reason
is more specific when two things are simultaneously true. This reuses
`_save_resumable_checkpoint_for_ceiling` verbatim (§1) -- no new
checkpoint-writing code for this path at all.

### 3.3 `run_kosu_a.py` -- best-effort emergency save on `KeyboardInterrupt`

In `run()` (`run_kosu_a.py:3314-3338`), add a NEW except clause for
`KeyboardInterrupt`, ordered before the existing
`except (InsufficientTrainingStepsError, WiringError)` clause (not
that order matters for a `BaseException` subclass against `Exception`
subclasses, but this is standard most-specific-first style):

```python
except KeyboardInterrupt:
    # Safety net only -- the documented way to stop this driver
    # gracefully is the STOP sentinel file (§3.2), which produces a
    # correctly-labeled "stopped_by_operator" status at a clean round
    # boundary. Ctrl-C can land mid-step, so this handler saves
    # whatever the session's LAST completed state is -- it does not
    # guarantee zero additional lost work, only that this interrupt
    # does not lose MORE than that.
    try:
        self._emergency_save_on_interrupt()
    except Exception as save_exc:
        print(
            f"[run_kosu_a] WARNING: emergency save on KeyboardInterrupt "
            f"failed: {save_exc!r}",
            file=sys.stderr,
        )
    raise
```

New method:

```python
def _emergency_save_on_interrupt(self) -> None:
    """Best-effort checkpoint on Ctrl-C; no-op before a session exists."""
    if self._session is None:
        return
    from evolutionai.model.catalog import compute_catalog_hash

    n_done = self._event_log_size()
    save_run_state(
        self.run_dir,
        self.spec,
        net=self._session.net,
        optim=self._session.optimizer,
        state_store=self._session.state_store,
        event_index=int(n_done) - 1,
        catalog_hash=compute_catalog_hash(),
        checkpoint_kind="interrupt_emergency",
    )
```

Unlike `_maybe_save_periodic_debug_checkpoint` (§3.1), this method
does NOT swallow its own exception -- the caller (the new `except
KeyboardInterrupt` clause above) does that, so the original
`KeyboardInterrupt` still propagates either way (`raise` is
unconditional, outside the inner `try`).

### 3.4 `run_kosu_a_scale1_debug.py` -- turn the new field on for THIS run

Add `debug_ckpt_round_interval=10` to `SCALE1_DEBUG_SPEC`'s
`dataclasses.replace(...)` call (the existing file, no new file).

The existing "Known limitation, not a blocker" paragraph in the
module docstring is about a DIFFERENT topic (base-phase non-resumability
mid-flight) and does not mention `Ctrl-C` or stopping at all -- do
NOT edit or "replace" that paragraph. Instead ADD one new sentence at
the end of it: "To stop this run gracefully with a checkpoint, touch
`<run_dir>/STOP` (see `StopSentinel`); a raw `Ctrl-C` now triggers a
best-effort emergency save but is no longer the documented way to
stop." `RUN_A_SPEC` itself (production) is untouched -- the field's
default (`0`) keeps production behavior byte-identical, per §2.

## 4. Test plan

Tier 1 (torch-free, `.venv`) where the existing suite already achieves
that split; Tier 2 (`~/.evoenv`, GPU) where a real optimizer/state
snapshot is required. Extend `test_run_kosu_a.py` (do not create a new
test file -- it already has 13 checkpoint-save/resume tests, per the
scout audit, at `test_run_kosu_a.py:1300-1428, 1620-1660, 2091-2207,
2352-2394, 2640-2766, 2987-3193, 5540-5579, 6106-6154`; these MUST
still pass unmodified, run them as a regression guard):

1. **Default off, byte-identical (hard regression gate).**
   `debug_ckpt_round_interval=0` (the `_KosuASpec` default): drive
   several no-grow rounds through `_on_round_end` and assert
   `save_run_state`/`_append_checkpoint_manifest` are called ZERO
   additional times versus today's behavior (mock/count the call,
   do not just check file existence). Proves §3.1 is fully inert by
   default.
2. **Periodic cadence fires on schedule.** With
   `debug_ckpt_round_interval=N` set (small N, e.g. 3, on `TINY_SPEC`
   or an equivalent test spec), drive >= 2N rounds of no-grow outcome
   and assert a `periodic_debug`-kind manifest entry appears at round
   N and round 2N, and NONE at rounds that are not multiples of N.
3. **Periodic save does not gate on `_checkpointing_active`.** Set
   `self._checkpointing_active = False` (the replay-in-progress flag,
   `run_kosu_a.py:1761`) and confirm the periodic save STILL fires
   when the interval is due (proves the new call site sits before,
   not after, that guard, per §3.1's placement instruction) -- while
   the existing commit-checkpoint path correctly stays gated (do not
   change that gate).
4. **Manifest chain stays valid.** After several periodic saves
   interleaved with a real commit, `load_run_state()` succeeds (hash
   chain unbroken, every payload present) and the LATEST entry
   resolved is whichever save happened last (periodic or commit,
   whichever is chronologically later) -- proves periodic entries
   compose correctly with the existing hash-chain validation in
   §1, not just that they don't crash on write.
5. **Non-fatal on write failure.** Inject a failure into
   `save_run_state` (monkeypatch to raise) with the interval due;
   assert the round loop CONTINUES (no exception propagates out of
   `_on_round_end`) and a warning is printed -- contrast with
   `_save_run_state_after_commit`'s existing fatal-on-failure test
   (must still be fatal; do not weaken it).
6. **`StopSentinel` wiring, sentinel absent (regression).** No
   `STOP` file present: `stop_flag()`'s new `or self._stop_sentinel.
   requested()` clause evaluates `False` every time; a full run
   completes with the SAME status/reason it would have produced
   before this SPEC (proves the additive `or` clause is inert by
   default).
7. **`StopSentinel` wiring, sentinel present.** Inject a
   `StopSentinel(run_dir, poll_interval_s=0.0)` via the new §3.2
   constructor seam (no real 1-second sleep needed -- do not test
   against the production default's real polling cache) and touch
   `<run_dir>/STOP` before or during a run; assert (a) the round loop
   stops at the next round boundary, (b) a checkpoint with
   `kind="stopped_by_operator"` is written via
   `_save_resumable_checkpoint_for_ceiling`, (c) the returned status
   record has `status="stopped_by_operator"`, (d) `load_run_state()`
   on the resulting run_dir succeeds (the run is genuinely resumable).
   7b. **Mislabeling regression (MEDIUM finding).** Construct a
   scenario where `n_done >= target_events` (the run would naturally
   report `"complete"`) with a `STOP` file ALSO present; assert the
   status is still `"complete"`, never `"stopped_by_operator"` --
   proves the §3.2 nesting inside `if n_done < target_events:`
   actually prevents the mislabeling it was designed to prevent.
8. **`clear_stale()` at launch.** A leftover `STOP` file from a
   PRIOR run does not block a fresh launch -- `_run_impl`'s start
   deletes it before the round loop begins (mirrors `train_base.py`'s
   own tested behavior; if that file has a test for the equivalent
   case, follow its pattern here).
9. **`KeyboardInterrupt` safety net (Tier 2, GPU-mandatory --
   requires a real `_session.net`/`optimizer`/`state_store`).**
   Simulate a `KeyboardInterrupt` raised mid-round (e.g. via a
   monkeypatched hook that raises it). Assert: (a) a checkpoint with
   `kind="interrupt_emergency"` is written, (b) `run()` still
   re-raises `KeyboardInterrupt` (does NOT swallow it -- the caller
   must still see the interrupt), (c) when `self._session is None`
   (interrupt during base phase, before the growth session exists),
   `_emergency_save_on_interrupt()` is a clean no-op (no exception, no
   spurious checkpoint).
10. **Emergency-save failure does not mask the interrupt.** Monkeypatch
    `_emergency_save_on_interrupt` to raise; assert a warning prints to
    stderr AND `KeyboardInterrupt` still propagates out of `run()`
    (the original interrupt must never be replaced by the save
    failure).
11. **`run_kosu_a_scale1_debug.py`'s updated spec.** A structural test
    (mirrors the existing `test_run_kosu_a_scale1_debug.py`'s override-
    set style, T3) asserting `SCALE1_DEBUG_SPEC.debug_ckpt_round_
    interval == 10` and that `RUN_A_SPEC.debug_ckpt_round_interval
    == 0` is untouched.

Items 1-8, 11 are Tier 1-eligible if driven the same way the existing
13 checkpoint tests already are (check their actual Tier classification
in the file before assuming; do not relabel). Item 9-10 require a real
optimizer with real state, per the existing GPU-mandatory convention
for this kind of test in this file -- run them manually in `~/.evoenv`
before merge, same discipline as every prior Faz 6 SPEC in this folder.

## 5. Explicit reuse audit (fill in at PR time, one line per item)

| Existing component | File:line | Reused how | New code needed |
|---|---|---|---|
| `save_run_state` | run_kosu_a.py:1056-1131 | called as-is with a new `checkpoint_kind` value | none (same function, new caller) |
| `_save_resumable_checkpoint_for_ceiling` | run_kosu_a.py:3913-3970 | called as-is with `kind="stopped_by_operator"` | none |
| `_append_checkpoint_manifest` / manifest chain | run_kosu_a.py:1241-1302 | unchanged, receives new `kind` values transparently | none |
| `StopSentinel` | evolutionai/runtime/stop_sentinel.py:28-92 | constructed + polled exactly like train_base.py/grow.py, plus one new optional constructor param for DI | none (import + ~10 new lines) |
| `stop_flag` lambda | run_kosu_a.py:3591-3597 | one new `or` clause | 1 line |
| `_on_round_end` | run_kosu_a.py:2773-2835 | one new call site | 1 line + 1 new method |
| `run()`'s except chain | run_kosu_a.py:3314-3338 | one new except clause | ~10 lines + 1 new method |
| `_KosuASpec` "driver tunables" block | run_kosu_a.py:207-210 | one new field, default preserves behavior | 1 field |

If any implementer's diff does not fit in this table, the SPEC has
been violated -- stop and ask, per the project's standing "no
excuses, no new parallel mechanisms" rule.
