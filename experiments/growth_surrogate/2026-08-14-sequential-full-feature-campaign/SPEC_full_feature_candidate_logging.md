# SPEC: full-feature (136-field) candidate logging for the real sequential
# arm C tournament, + tournament robustness fix (2026-08-14)

Status: ready for spec-critic. Builds on
`experiments/growth_surrogate/2026-08-14-sequential-full-feature-campaign/PLAN.md`
(read that first for the full background/evidence -- not repeated here).

## 0. Ground truth correction (found while drafting this SPEC)

`PLAN.md` said "143 features". That is the RECORD count in
`feature_registry.FEATURE_RECORDS`, not the unique field count: the registry
has **7 duplicate name declarations** (`features.gradient_summary.median`,
`.finite_ratio`, `.log10_range`, `features.optimizer_distance_summary.median`,
`features.gate_summary.final`, `.absolute_change`, `.boundary_hit_fraction`
each appear twice). `feature_registry.FEATURE_BY_NAME` (a dict keyed by name)
silently collapses these to **136 unique names** -- confirmed by direct
count this session. **This SPEC's target is the 136 unique names in
`FEATURE_BY_NAME`, not 143.** Do not hardcode a name list anywhere in the
implementation -- read `feature_registry.FEATURE_BY_NAME.keys()` at runtime,
so a future registry change can never silently desync the logger from its
own source of truth. The 7-duplicate registry defect itself is OUT OF SCOPE
for this SPEC (do not touch `feature_registry.py`) -- note it in
`findings.md` when this campaign lands, as a separate follow-up.

## 1. PREREQUISITE (blocks everything else): tournament candidate-generation robustness

**Root cause (reproduced this session, not theoretical):** every tournament
event in every arm-C run to date shows `candidates_probed: 0`,
`fallback: "rotation"`. `random_legos.generate()` (called from
`tournament_recipe.py`'s `_candidate_pool()`) sometimes proposes
`attention: "gdn"`; constructing that candidate to count its params
(`island_param_count` -> `LegoBlockImpl(...)`) raised `ImportError:
flash-linear-attention... not importable` -- NOT caught per-candidate, so it
aborted the entire batch of `target_candidates` (50) attempts. The outer
`except Exception` in `tournament_recipe.py`'s `next()` (around line 541)
then silently falls back to preset rotation. `flash-linear-attention` was
installed this session (user action) -- likely fixes `gdn` specifically, but
the STRUCTURAL bug (one candidate's construction failure kills the whole
batch) remains and must be fixed regardless, since any future
unavailable-dependency / incompatible-config candidate would repeat this
exact silent failure.

### 1a. Fix: per-candidate isolation in `random_legos.generate()`

In the generation loop (`experiments/growth_surrogate/2026-07-06-probe-
discrimination/code/random_legos.py`, `generate()`, around the `island_param_
count` call at line 198), wrap EACH candidate's construction/counting
attempt in its own `try/except`. On failure: skip that one candidate (do not
count it toward `target_candidates`), record the skip
(`{"spec": ..., "reason": f"{type(exc).__name__}: {exc}"}`) into a new
`generated["rejected_construction"]` list (parallel to the existing
`accepted` list), and continue to the next attempt. `max_attempts` already
exists as a ceiling (`target*4`) -- reuse it unchanged; do not add a new
knob. Never let one candidate's exception escape `generate()`.

### 1b. Fix: loud failure instead of silent fallback, for a real campaign

In `tournament_recipe.py`'s `next()`, after `_candidate_pool()` returns,
if `candidates_probed == 0` for the event AND `fallback` was used: this is
currently swallowed into a normal-looking `"outcome": "committed"` event
with no visible alarm. Add a constructor-injected callback,
`on_degraded_tournament: Callable[[dict], None] | None = None` (default
`None`, byte-identical to today for every existing caller), invoked with
the event's summary dict whenever `degraded` or `fallback is not None`. The
CAMPAIGN DRIVER (this SPEC's new script, not `tournament_recipe.py` itself,
which stays a generic reusable component) passes a callback that raises
`RuntimeError` after 1 consecutive degraded event -- so a repeat of this
exact 5-events-of-silent-rotation failure is now IMPOSSIBLE to miss; it
stops the run instead of quietly completing it. Existing callers (arms A/B,
the current gateless debug scripts) that pass no callback are unaffected.

### Acceptance (1a + 1b)

- Unit test (Tier 1, torch-free where possible / Tier 2 for the real
  `LegoBlockImpl` construction path): a `generate()` call whose candidate
  stream is monkeypatched to raise on every 3rd attempt still returns
  `len(accepted) >= target_candidates` (assuming enough non-raising
  attempts exist within `max_attempts`), and `rejected_construction` lists
  the skipped ones with their reasons. No exception escapes `generate()`.
- Unit test: `on_degraded_tournament` fires exactly once per degraded event,
  with the correct summary dict, for both callers that supply it and (via a
  `None`-default check) callers that do not.
- **Real GPU verification, THIS project's config:** after 1a lands, directly
  call `_candidate_pool()`'s equivalent path (or run one real tournament
  event) against the SAME scale/config this campaign will use, and confirm
  `candidates_probed > 0` -- i.e. `gdn` candidates (now that `fla` is
  installed) either build successfully OR get cleanly skipped, and the
  batch is NOT empty. This is the concrete, non-negotiable gate before SS2
  gets any real GPU time.

## 2. Full-feature candidate row: assembly + exact-coverage test

### 2a. New function: `build_full_feature_row(...)`

New file:
`experiments/growth_surrogate/2026-08-14-sequential-full-feature-campaign/code/full_feature_row.py`
(experiment-lane, pure-ish -- may import `feature_registry`/`metrics` from
the sibling `2026-07-06-probe-discrimination/code/` folder verbatim, same
cross-experiment reuse pattern `tournament_recipe.py` already uses for
`random_legos`; do NOT copy/fork those files).

```
def build_full_feature_row(
    *, tel: dict, broken: dict | None, candidate_ctx: dict, run_ctx: dict,
) -> dict:
    """Assemble ALL 136 feature_registry.FEATURE_BY_NAME fields for one
    probed candidate. Returns a dict whose key set is EXACTLY
    feature_registry.FEATURE_BY_NAME.keys() -- see the coverage test below,
    which is the actual correctness contract, not this docstring."""
```

Assembly sources (map, not guesswork -- confirmed by reading each family
this session):
- `loss` (33) + `gradient` (21) + `optimizer` (11) + `gate` (11) ->
  `metrics.all_features(tel, broken=broken)` (already computes essentially
  all of these; verify field-by-field against `FEATURE_BY_NAME` in the
  coverage test, do not assume 1:1 -- `all_features()`'s dict is nested
  under keys like `"gradient_summary"`; this function's job includes
  FLATTENING those into the registry's dotted flat-key form,
  e.g. `features.gradient_summary.median`).
- `genome` (8) -> from `candidate_ctx` (the candidate's `LegoSpec` + the
  generator's own metadata: seed, rule id, mutation family -- threaded
  through from `random_legos.generate()`'s per-candidate return value,
  extend it to carry these if it does not already).
- `cost` (9) -> from `candidate_ctx`'s measured probe cost (step_time,
  peak_reserved_memory_bytes -- already available via the SAME
  `torch.cuda.max_memory_reserved()` pattern `round_logger.py` uses this
  session) + `run_ctx` for budget/origin metadata.
- `nuisance` / `base_context.*` (40) -> from `run_ctx` (the run's spec +
  session, assembled ONCE per event, not re-derived per candidate --
  these are the SAME for every candidate in one event).
- `selection` (6) -> explicit `None` for every field this campaign
  (predictor-training bookkeeping is still Phase-3-gated per this
  project's own standing rule; do not build train/holdout splitting logic
  now). This is a deliberate, documented no-op, not a missing feature.
- `retention` (4) -> from arm C's EXISTING regression/rollback mechanism
  (`regression_margin`, `val_regression_eps`, visible in every run's
  `config_field_audit` this session already logged) -- read its most
  recent check's result for the anchor-observation fields; `None` if no
  check has run yet for this event (e.g. before the 2nd Lego, there is
  nothing to retain-check against).

### 2b. Acceptance: exact-coverage test (this IS the "kusursuz" guarantee)

```python
def test_build_full_feature_row_covers_every_registered_feature():
    """Mutation to make this FAIL: add/remove/rename a field in either
    feature_registry.py or full_feature_row.py without updating the other."""
    import feature_registry as fr
    row = build_full_feature_row(tel=SAMPLE_TEL, broken=SAMPLE_BROKEN,
                                  candidate_ctx=SAMPLE_CANDIDATE_CTX,
                                  run_ctx=SAMPLE_RUN_CTX)
    expected = set(fr.FEATURE_BY_NAME.keys())  # 136, read live, not hardcoded
    assert set(row.keys()) == expected, (
        f"missing: {expected - set(row.keys())}, "
        f"extra: {set(row.keys()) - expected}"
    )
```

This single test is the actual flawlessness contract the user asked for --
it fails LOUD on any gap, on every future change, mechanically, not by
periodic manual review. Also add:
- A degenerate-input test (`tel={}`, `broken=None`, minimal ctx dicts) --
  every field present, correctly `None`/default, no exception.
- A real-candidate test (Tier 2, GPU): one real probed candidate from a
  live tournament event -> row has 136 keys, and the `loss`/`gradient`
  family values are NOT all-`None` (proves real data flows through, not
  just placeholder scaffolding).

## 3. Wiring into the live tournament

In `tournament_recipe.py`'s `next()`, at the SAME point `recorder.
record_candidate(**row)` is already called (after SS1 lands, so `row` is
real, not empty) -- ADD a second call,
`recorder.record_full_features(candidate_idx=..., features=build_full_
feature_row(...))`, writing a second row shape (`"row_kind": "full_
features"`) to the SAME `tournament_event_NNNN.jsonl` file (reuse the
existing single-writer `TournamentRecorder`, do not build a parallel
logger). This keeps the existing `record_candidate` row (already-verified
shape, used by `next_event` health/ranking logic) untouched -- purely
additive, same discipline as this session's `shadow_metrics_fn` seam.
`recorder.record_full_features` is a NEW constructor-optional method with
a `None`-safe default (only called when `build_full_feature_row` is
actually wired in) -- existing callers (arms A/B, prior gateless scripts)
byte-identical.

## 4. Campaign launch (only after SS1 + SS2 + SS3 are GREEN)

New script:
`experiments/growth_surrogate/2026-08-14-sequential-full-feature-campaign/code/run_full_feature_campaign.py`,
same shape as this session's `run_kosu_a_gateless_debug_v4.py` (reuses
`KosuADriver` + `GatelessResidualMaskedBlock` + `TokenFloorGatedTrigger` +
`smoothing=4` admission path, ALL already validated this session --
this SPEC does not touch the admission trigger).

- **Scale 0.5** (confirmed supported, ~2.87M target params, this session's
  own measurement -- `PLAN.md` SS5).
- **FRESH run** (not a resume) -- new `run_dir`.
- `growth_events`: at least 6, uncapped beyond that if the run stays
  healthy (matches this session's established `growth_events=8`-style
  headroom pattern; do not hard-stop exactly at 6).
- `on_degraded_tournament` wired per SS1b -- the run MUST fail loud, not
  silently rotation-fallback, if candidate generation breaks again.
- Every committed AND every probed-but-not-won candidate gets a full 136-
  field row (SS2/SS3) -- this is the point of the whole campaign.

## 5. Review protocol

Per the user's explicit request: route this SPEC through the standard
`ai build start --spec <this file> --test '<real pytest command covering
SS1's + SS2b's acceptance tests>'` pipeline (spec-critic -> implement ->
gate -> test_audit -> review), NOT a single-pass implementation. Do not
launch SS4's real GPU campaign until SS1-3's tests are independently
verified green on real GPU (Tier 2) by a human-triggered check (this
project's standing Tier1/Tier2 discipline) -- ai-team's sandboxes lack
torch, so GPU verification is manual regardless of build-pipeline verdicts.

## 6. Explicitly out of scope

- Fixing `feature_registry.py`'s own 7-duplicate defect (SS0) -- note only.
- Building `selection` family's real train/holdout logic (Phase-3-gated).
- Rewriting `random_legos.py`'s candidate-space axes -- SS1a only isolates
  failures, does not change what gets generated.
- Any change to `evolutionai/` -- everything here is `experiments/`-lane,
  subclass/inject only, per this project's standing A/B convention.
