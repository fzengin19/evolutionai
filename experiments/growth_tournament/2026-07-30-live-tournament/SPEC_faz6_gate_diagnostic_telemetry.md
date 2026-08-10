# SPEC: Faz 6 gate diagnostic telemetry (extend, do not duplicate)

## 0. Why this SPEC exists

Kosu A's production run (`RUN_A_SPEC`, scale_4) committed its first Lego
naturally, then sat for ~225 rounds / ~11,250 steps with the newly-docked
Lego's learnable gate (`MaskWrapper.mask`, `gate_init=1e-4`) never observed
leaving `gate_open_streak == 0`. We stopped the run (base phase + first
commit are safely checkpointed) to add enough telemetry that this class of
question never again requires an external tool (`py-spy` was tried; it
cannot read a live CUDA tensor's scalar value by design).

**Hard constraint (non-negotiable, this is the entire point of the
SPEC):** the project already has a complete, working per-round telemetry
pipe for exactly this purpose. Every change below is a targeted EXTENSION
of an existing, already-wired component. **No new JSONL file, no new
logger class, no new sink, no parallel mechanism.** If any implementer
finds they need a new file to satisfy this SPEC, STOP and escalate --
that means a real existing seam was missed, not that one is justified.

## 1. The existing pipe (verified by direct code read, cited by file:line --
   do not re-derive this, just extend it)

```
run_kosu_a.py:_newest_lego_gates_open()                    (driver method,
    already calls MaskWrapper.gate_raw_value()/gate_effective_value(),
    already reads parameter.grad, already reads optimizer.state.get(p))
        |  passed as gate_open_fn=self._newest_lego_gates_open
        v
relative_slowdown_detector.py:GateAwareNaturalTrigger.should_grow()
    (run_kosu_a.py:2324-2326)
        |  calls self._gate_open_fn(), then
        v
relative_slowdown_detector.py:RelativeSlowdownDetector
    .record_gate_blocked() / .record_gate_ready()   (lines 246-277)
        |  write gate_ready / gate_open_streak into self._latest
        v
round_logger.py:RoundLogger.should_grow()   (lines 220-380)
    reads wrapped.natural.latest, pulls NAMED keys into one JSONL row,
    e.g. row["gate_ready"] = _json_safe(latest.get("gate_ready"))
        |
        v
<run_dir>/round_log.jsonl   -- ONE ROW PER ROUND, ALREADY FLUSHED, ALREADY
    the file the user reads today to check gate progress.
```

Confirmed facts that constrain the design (do not re-litigate these --
they were checked against the real source, not assumed):

- `evolutionai/model/wrappers/base.py:120-127` -- `MaskWrapper` already
  exposes `gate_raw_value() -> float` and `gate_effective_value() -> float`.
  No new accessor needed.
- `_newest_lego_gates_open()` (`run_kosu_a.py:1928-1995`) has exactly ONE
  production call site: `run_kosu_a.py:2326`
  (`gate_open_fn=self._newest_lego_gates_open`). It is ALSO constructed
  directly with bare bool lambdas in three places in
  `test_g5_measurement.py:134,182,222` (`inspect_gate`,
  `lambda: state["open"]`, `lambda: False`) -- **its `Callable[[], bool]`
  contract MUST NOT change**, or those three tests break for no benefit.
- `evolutionai/training/optimizer/sf_normuon.py:214-278` (`state_metrics`
  definition at 214, the per-param `x`/`z` gate check at line 244) --
  `_SFNorMuonImpl.state_metrics()` is a GLOBAL-only aggregate (single
  on-device accumulate + one host sync at the end); its docstring is an
  explicit project rule: *"Callers read ONLY this API -- no hand-digging
  into optimizer.state from scripts."* Do not fold a per-parameter read
  into this method or change its return shape.
- The gate parameter (`mask`, shape `(1,)`, 1-D) goes down sf_normuon's
  1-D "SF-AdamW inner" branch (dispatch condition at line 360,
  `g.ndim == 2` is false for a `(1,)` tensor). That branch, like the 2-D
  branch, still populates `state["x"]`/`state["y"]`/`state["z"]`
  (initialised lines 176-198 context / first-seen at ~328-331, updated
  through the branch) -- these are the SF outer-iterate keys, shared by
  both branches. Its OWN inner moments are `state["m"]` (first moment,
  line 406) and `state["v"]` (second moment, line 410), both
  `torch.zeros_like(p)` i.e. shape `(1,)` for the gate. `state["step"]`
  (lines 303-306) is a per-parameter step counter. **The gate IS
  optimizer-tracked with clean per-parameter state; a `step` of `0` for
  the gate's own entry is direct, unambiguous evidence that no optimizer
  update has ever touched it.**
- `RoundLogger`'s row (`round_logger.py:324-366`) is built from NAMED
  pulls (`latest.get("gate_ready")`, `.get("gate_open_streak")`,
  `.get("gate_confirmation_windows")`, ...) -- adding a field means
  adding one more named pull, in the same style, not a schema rewrite.

## 2. Out of scope for THIS SPEC (explicitly deferred, do not implement)

- Wiring `telemetry_sink` into the growth phase's `build_train_loop()`
  call (`run_kosu_a.py` ~2181) so `grad_rms_per_block` fires during
  growth like it already does during the base phase. Real gap, real fix,
  but independent of the gate-diagnostics pipe above -- a separate
  follow-up SPEC.
- Making `BaseRunSpec.grad_telemetry_every` (`evolutionai/config/base_run.py:140`)
  actually control `loop.py`'s hard-coded `GRAD_TELEMETRY_EVERY=100` --
  also independent, also a follow-up SPEC.
- Any change to the ADMISSION DECISION itself (whether/when a gate counts
  as open). This SPEC is observability-only: it must not change
  `_newest_lego_gates_open()`'s returned bool, its threshold, or its
  sticky-flag semantics in any way. A behavior-identical run before/after
  this SPEC is a hard acceptance requirement (see Test Plan).

## 3. Design

### 3.1 `evolutionai/training/optimizer/sf_normuon.py` -- one new method

Add to `_SFNorMuonImpl` (next to `state_metrics()`, same file, same
class, same on-device-accumulate-then-single-host-sync discipline):

```python
@torch.no_grad()
def param_diagnostics(self, p: torch.nn.Parameter) -> dict[str, float | int | None]:
    """Read-only per-parameter optimizer-state snapshot for telemetry.

    Unlike state_metrics() (a GLOBAL aggregate over every tracked
    parameter), this inspects exactly ONE parameter's own state entry --
    for low-frequency (per-round, not per-step) diagnostic use only, e.g.
    "has this specific gate parameter ever been touched by an optimizer
    step." Returns a dict with m_norm, v_norm, x_norm, z_norm (float,
    None if the key is absent) and step (int, 0 if the parameter has no
    state entry yet at all). Never raises: an untracked parameter yields
    an all-None/step=0 dict, not an exception -- the gate can legitimately
    be inspected before its first optimizer.step().
    """
```

Implementation notes for the implementer:
- `state = self.state.get(p)`; if `state` is `None` or empty, return
  `{"step": 0, "m_norm": None, "v_norm": None, "x_norm": None, "z_norm": None}`.
- For each of `"m", "v", "x", "z"` present in `state`, compute
  `float(state[key].float().norm())` -- these are tiny (1,)-shaped
  tensors for a gate; a norm here is a scalar host sync, and this method
  is documented for round-cadence use (same cadence contract as
  `state_metrics()`), not per-step.
- `state.get("step", 0)` for the step count.
- Do NOT touch `state_metrics()`'s body, return shape, or docstring.

Tests (Tier 2, GPU-mandatory, same pattern as
`tests/unit/training/optimizer/test_sf_normuon_state_metrics.py`, extend
that file):
- Before any `step()`: `param_diagnostics(p)` on a tracked-but-unstepped
  parameter returns `step == 0` and all norms `None` (state dict exists
  from `eval_point()`/construction but has no `m`/`v` yet if applicable --
  assert against whatever the real pre-step state actually contains, do
  not assume).
- On a parameter never added to the optimizer at all: `param_diagnostics`
  returns `step == 0`, all norms `None`, no exception.
- After N real `step()` calls with a non-zero gradient on a 1-D parameter:
  `step == N`, `m_norm`/`v_norm`/`x_norm`/`z_norm` all finite and > 0.
- `state_metrics()`'s own existing tests must still pass unmodified
  (regression guard: the new method must not perturb the old one).

### 3.2 `relative_slowdown_detector.py` -- additive, backward-compatible

**Do NOT change `gate_open_fn`'s signature or the three existing test
call sites in `test_g5_measurement.py`.** Instead add a second, optional
constructor argument to `GateAwareNaturalTrigger`:

```python
def __init__(
    self,
    natural: RelativeSlowdownDetector,
    *,
    gate_open_fn: Callable[[], bool],
    clock: Callable[[], float],
    gate_confirmation_windows: int = DEFAULT_GATE_CONFIRMATION_WINDOWS,
    gate_diagnostics_fn: Callable[[], dict[str, Any]] | None = None,
) -> None:
```

- Default `None` preserves every existing caller (production and all
  three tests) byte-for-byte.
- In `should_grow()`, inside the existing `if self._gate_required:` block
  (`relative_slowdown_detector.py:572-614`), immediately AFTER the
  existing `gate_open = bool(self._gate_open_fn())` call (line 575) and
  BEFORE it is used, add:
  ```python
  gate_diagnostics: dict[str, Any] | None = None
  if self._gate_diagnostics_fn is not None:
      try:
          gate_diagnostics = dict(self._gate_diagnostics_fn())
      except Exception as exc:  # noqa: BLE001 -- diagnostics must never abort the decision path
          gate_diagnostics = {"error": repr(exc)}
  ```
- Pass `gate_diagnostics=gate_diagnostics` into BOTH
  `self._natural.record_gate_blocked(...)` and
  `self._natural.record_gate_ready(...)` calls (lines 596-602, 611-614)
  as one new keyword argument.
- **This must have ZERO effect on `gate_open`, `self._gate_open_streak`,
  `self._gate_ready`, or the boolean returned by `should_grow()`.** The
  diagnostics call is observation-only, matching the file's own existing
  doctrine for `self._natural.observe_health()` at line 592.

In `RelativeSlowdownDetector` (same file), extend
`record_gate_blocked(...)` and `record_gate_ready(...)`
(lines 246-277) with one new explicit keyword parameter
`gate_diagnostics: dict[str, Any] | None = None`, stored as
`latest["gate_diagnostics"] = gate_diagnostics` -- **a single nested key,
not a flattened `**dict` merge.** (A verbatim `**gate_extra` merge was
considered and rejected: it risks silently clobbering the existing
`gate_ready`/`gate_open_streak`/`reason` keys if a diagnostics dict ever
reuses one of those names. A nested key cannot collide.)

### 3.3 `round_logger.py` -- one new named pull

In the row dict built by `RoundLogger.should_grow()`
(`round_logger.py:324-366`), add exactly one more line in the same style
as the existing `gate_ready`/`gate_open_streak` pulls:

```python
"gate_diagnostics": (
    _json_safe(latest.get("gate_diagnostics")) if latest else None
),
```

No other change to `RoundLogger`. `_json_safe` (imported from
`recorder.py`, already used throughout this file) already handles
non-finite floats / None-safety for nested dicts -- confirm this against
`recorder.py`'s actual implementation before relying on it for a nested
dict (not just flat scalars); if `_json_safe` only handles flat values,
the implementer must recurse it over `gate_diagnostics`'s values before
assignment (do not invent a second helper -- reuse `_json_safe` per key).

### 3.4 `run_kosu_a.py` -- wire the diagnostics source

**Mandated shape (the ONLY acceptable shape -- do not offer alternatives):**
factor the existing body of `_newest_lego_gates_open()`
(`run_kosu_a.py:1928-1995`) into a private `_newest_lego_gate_snapshot()`
that returns a plain dict, built branch-by-branch so EVERY early return in
today's function has a defined snapshot (not just the final success path).
`_newest_lego_gates_open()` itself becomes a one-line wrapper:
`return bool(self._newest_lego_gate_snapshot()["open"])` -- its return
value for every input must be byte-for-byte identical to today's function
(Test Plan item 4 is the non-regression proof of this).

Snapshot dict schema (every key present in every branch; `None`/`False`
where not yet known):
`open: bool`, `reason: str`, `raw_value: float | None`,
`value: float | None`, `moved: bool`, `seen_gradient: bool`,
`in_optimizer: bool`, `seen_optimizer_state: bool`, `step: int | None`,
`m_norm: float | None`, `v_norm: float | None`, `x_norm: float | None`,
`z_norm: float | None`.

Per-branch table (branch order matches the existing function's early
returns top to bottom -- `reason` is the new stable tag for each; nothing
about the CONDITIONS themselves changes, only that each now also produces
a snapshot instead of a bare `False`):

| # | Existing guard (unchanged) | `reason` | `open` | `raw_value`/`value` | everything else |
|---|---|---|---|---|---|
| 1 | `net is None` | `"no_net"` | `False` | `None`/`None` | all `False`/`None` |
| 2 | `not blocks` | `"no_blocks"` | `False` | `None`/`None` | all `False`/`None` |
| 3 | `not module._learnable_gate` | `"not_learnable_gate"` | `False` | `None`/`None` | all `False`/`None` |
| 4 | accessors not callable / `parameter is None` | `"missing_accessors"` | `False` | `None`/`None` | all `False`/`None` |
| 5 | `raw_getter()`/`getter()` raises | `"value_extraction_error"` | `False` | `None`/`None` | all `False`/`None` |
| 6 | `not isfinite(raw_value)` or `not isfinite(value)` | `"nonfinite_value"` | `False` | the (non-finite) computed floats, unmodified | all else `False`/`None` |
| 7 | `parameter_id != self._newest_gate_param_id` | `"different_gate_param"` | `False` | computed floats | all else `False`/`None` |
| 8 | `initial is None` | `"no_baseline"` | `False` | computed floats | all else `False`/`None` |
| 9 | full evaluation reached (existing composite condition) | `"evaluated"` | the EXACT existing composite `bool(value >= 1.0 and moved and seen_gradient and in_optimizer and seen_optimizer_state)` | computed floats | `moved`/`seen_gradient`/`in_optimizer`/`seen_optimizer_state` as computed today, PLUS `step`/`m_norm`/`v_norm`/`x_norm`/`z_norm` from `session.optimizer.param_diagnostics(parameter)` (§3.1) when `optimizer` is not `None` -- wrapped in `try/except Exception` (on failure: keep the four norms `None`, `step` `None`, do NOT touch `open`) |

`_newest_lego_gate_diagnostics(self) -> dict` is a thin public accessor:
`return self._newest_lego_gate_snapshot()`. No caching between the two
calls `GateAwareNaturalTrigger` makes per round (`gate_open_fn()` then
`gate_diagnostics_fn()`) -- both recompute via the same private helper;
the guards above are cheap (attribute lookups, one optimizer dict lookup,
one small-tensor norm), a second call per round is not worth the added
statefulness of a cache.

At the `GateAwareNaturalTrigger(...)` construction site
(`run_kosu_a.py:2324-2326`), add:
```python
gate_diagnostics_fn=self._newest_lego_gate_diagnostics,
```

`_capture_newest_gate_baseline()` (`run_kosu_a.py:1997-2044`, called at
lines 2745 and 3468 -- both call sites, verified, no others) is
unaffected: it resets the sticky evidence flags on commit/resume exactly
as it does today; the diagnostics path reads state, it never resets it.

## 4. Test plan

**Tier classification (verified, do not re-derive):**
`test_g5_measurement.py` imports `torch` unconditionally at module scope
(`test_g5_measurement.py:27`) -- by this project's own documented
Tier1/Tier2 split, importing torch makes the WHOLE FILE Tier 2, even
though only one test in it (`test_t11_...`, `@pytest.mark.gpu` at line
1551) needs an actual CUDA device; the rest need torch installed but run
fine on CPU. `test_sf_normuon_state_metrics.py` is Tier 2/GPU-mandatory
end to end (`_require_gpu()` skips the whole file without CUDA).
**`test_g5_measurement.py` is the correct, ALREADY-EXISTING home for
BOTH the `RoundLogger` tests and the `GateAwareNaturalTrigger` tests
below** (verified: 21 references, multiple named `RoundLogger`/gate
tests already live there, e.g. lines 134-230, 619, 639, 1262). Do
**not** add these to `test_run_kosu_a.py`, which has zero dedicated
tests for either class.

Because both files require torch, the ai-team build sandbox (torch-free,
mirrors the repo's `.venv` pure lane) **cannot execute either file**.
The pipeline's automated `--test` gate for this SPEC is therefore a
structural smoke check only (syntax validity / import graph of the
touched files -- no torch required). **Full Tier 1 execution of
`test_g5_measurement.py` (CPU, no GPU needed except the one
`@pytest.mark.gpu` case) and Tier 2 execution of
`test_sf_normuon_state_metrics.py` (GPU-mandatory) are performed
manually, in `~/.evoenv`, by the requester before merge** -- the same
manual-verification discipline already used for both prior Faz 6 SPECs
in this experiment folder (no-growth control run, forced-growth dry
run). The implementer must still WRITE these tests and self-report
having run them locally if they have a torch-capable environment
available; the requester's manual pre-merge run is the acceptance gate
of record regardless.

1. `test_sf_normuon_state_metrics.py` (extended, Tier 2/GPU): the four
   `param_diagnostics()` cases already in §3.1's implementation notes,
   plus a regression assertion that `state_metrics()`'s existing four
   tests are byte-identical in behavior (run them unmodified in the
   same test session).
2. `test_g5_measurement.py` (extended, Tier 2 per the classification
   above -- do not relabel it Tier 1, do not move it):
   - The three existing `GateAwareNaturalTrigger(gate_open_fn=...)`
     constructions at lines 134, 182, 222 must still pass UNMODIFIED
     (proves the additive param is truly optional/non-breaking).
   - New case: construct with both `gate_open_fn` and
     `gate_diagnostics_fn` supplied. Assert (a) the returned
     `should_grow()` decision is IDENTICAL to what an equivalent call
     without `gate_diagnostics_fn` would produce (diagnostics-blind
     parity -- run both constructions against the same history/state and
     diff the decisions); (b) the resulting
     `latest["gate_diagnostics"]` equals what the injected
     `gate_diagnostics_fn` returned.
   - New case: `gate_diagnostics_fn` raises. Assert `should_grow()`'s
     decision is STILL correct/unaffected and
     `latest["gate_diagnostics"] == {"error": "..."}`.
   - New case (HIGH finding, §3.2's rejected-`**merge`-design proof):
     `gate_diagnostics_fn` returns a dict that reuses existing `latest`
     key names, e.g. `{"gate_ready": "hijacked", "reason": "hijacked"}`.
     Assert `latest["gate_ready"]` and `latest["reason"]` are STILL the
     real values `record_gate_blocked`/`record_gate_ready` computed
     (untouched by the diagnostics payload), while
     `latest["gate_diagnostics"]["gate_ready"] == "hijacked"` (safely
     nested, proving the nested-key design in §3.2 actually prevents the
     collision it was chosen to prevent -- a flattened `**merge` would
     fail this exact test).
   - `RoundLogger` row test: a wrapped detector whose `latest` includes
     `gate_diagnostics` produces a JSONL row containing that key with
     the expected nested value; a wrapped detector with no
     `gate_diagnostics` key produces `null` for that field (matches the
     existing None-default pattern for every other optional field in
     the row -- follow the style of whichever existing test already
     covers `gate_ready`'s null-default case).
3. `run_kosu_a.py`'s test file (locate the file that already covers
   `_newest_lego_gates_open`/`_capture_newest_gate_baseline`, likely
   `test_run_kosu_a.py`; extend it, do not create a new file):
   - Non-regression (HIGH finding): for ALL NINE branches in §3.4's
     table, construct the matching fixture (missing net, empty blocks,
     non-learnable gate, missing accessors, a getter that raises, a
     getter returning NaN/Inf, a gate whose `id()` differs from the
     tracked baseline, no captured baseline, and a fully-wired
     gate-open and gate-still-closed case) and assert
     `_newest_lego_gates_open()`'s returned bool is IDENTICAL before and
     after this change for each one -- not just the single fully-wired
     case. This is the hard non-regression gate for §2's
     "observability-only" constraint.
   - For each of the nine branches, also assert
     `_newest_lego_gate_diagnostics()` returns the exact `reason` tag
     and field values specified in §3.4's table.
   - Checkpoint-resume case (MEDIUM finding): build a real
     `_SFNorMuonImpl` (via `SFNorMuonFactory`), step it a few times on a
     1-D parameter so `state["m"]`/`state["v"]`/`state["step"]` are
     non-trivial, serialize its `state_dict()`, construct a FRESH
     optimizer instance and `load_state_dict()` the saved dict (mirrors
     this codebase's real checkpoint-resume path, which this project
     recently hardened -- see the crash-window-resume and unsafe-
     checkpoint-load fixes earlier in this same experiment's git
     history), then call `_newest_lego_gate_snapshot()`/
     `param_diagnostics()` against the RESUMED optimizer and assert
     `step`/`m_norm`/`v_norm` reflect the pre-save values (not reset to
     0/`None` by the round-trip).
4. One real-GPU smoke run (reuse the `run_kosu_a_forced_growth.py`
   pattern already merged this session -- do not write a fourth driver
   script from scratch; the existing `ForcedGrowthKosuADriver` already
   docks a Lego and exercises `GateAwareNaturalTrigger` end-to-end):
   after this SPEC lands, run it once and confirm `round_log.jsonl` rows
   after the commit carry a non-null `gate_diagnostics` object with
   plausible `raw_value` (starts near `gate_init=1e-4`), `step`
   (increasing round over round), and finite `m_norm`/`v_norm`.

## 5. Explicit reuse audit (fill in at PR time, one line per item)

| Existing component | File:line | Reused how | New code needed |
|---|---|---|---|
| `MaskWrapper.gate_raw_value/gate_effective_value` | base.py:120-127 | called as-is inside the snapshot helper | none |
| `_newest_lego_gates_open`'s existing gradient/optimizer checks | run_kosu_a.py:1928-1995 | factored into a shared snapshot, bool contract unchanged | thin refactor only |
| `GateAwareNaturalTrigger` | relative_slowdown_detector.py:509-618 | additive optional param | ~10 new lines |
| `RelativeSlowdownDetector.record_gate_blocked/record_gate_ready` | same file:246-277 | one new optional kwarg each | ~4 new lines |
| `RoundLogger` row builder | round_logger.py:324-366 | one new named pull | 1 line |
| `round_log.jsonl` | (runtime artifact) | same file, wider schema | none (no new file) |
| `_SFNorMuonImpl.state_metrics()` pattern | sf_normuon.py:213-278 | mirrored for a new per-parameter method | 1 new method, same class |

If any implementer's diff does not fit in this table, the SPEC has been
violated -- stop and ask, per the project's standing "no excuses, no new
parallel mechanisms" rule.
