# SPEC: full-feature (136-field) candidate logging for the real sequential
# arm C tournament, + tournament robustness fix (2026-08-14)

Status: revision 2, addressing spec-critic verdict FAIL (job
`20260815-121207-2004970-64a098`). Builds on
`experiments/growth_surrogate/2026-08-14-sequential-full-feature-campaign/PLAN.md`
(read that first for the full background/evidence -- not repeated here).

## 0. Ground truth correction (found while drafting revision 1)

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

## 0b. Rebuttal to one spec-critic finding (revision 1 -> 2)

The critic's claim *"`random_legos.generate()` calls `island_param_count`,
which does NOT construct `LegoBlockImpl`"* is **incorrect** -- rebutted with
direct evidence, not just re-asserted:
- Source, `random_legos.py:150-155`:
  ```python
  def island_param_count(spec, base_spec=BASE_RUN_SPEC) -> int:
      block = LegoBlockImpl(spec, dim=int(base_spec.dim), ...)
      return int(sum(p.numel() for p in block.parameters())) + 1
  ```
  -- an unconditional `LegoBlockImpl(...)` construction, line 152.
- `generate()`'s loop (`random_legos.py:196`) calls `count = count_fn or
  island_param_count` then `npar = int(count(spec, base_spec))` -- so with
  the default `count_fn=None` (every real caller, including
  `tournament_recipe.py`'s `_candidate_pool()`), this IS the
  `LegoBlockImpl` path.
- This session's OWN direct reproduction (real GPU, evoenv) hit exactly
  this call and produced this traceback:
  ```
  File ".../random_legos.py", line 198, in generate
      npar = int(count(spec, base_spec))
  File ".../random_legos.py", line 153, in island_param_count
      block = LegoBlockImpl(spec, dim=int(base_spec.dim), ...)
  File ".../evolutionai/model/lego/block.py", line 89, in __init__
      Block(dim=self.dim, ...)
  File ".../evolutionai/model/block.py", line 75, in __init__
      self.attention = self._registry.build_attention(...)
  File ".../evolutionai/model/axes/attention/gdn.py", line 72, in __init__
      raise ImportError("attention kind 'gdn' needs flash-linear-attention...")
  ```
  This is the ROOT CAUSE this whole SPEC exists to fix. SS1a's fix point
  (wrap the `npar = int(count(spec, base_spec))` call, not the whole loop
  body) is unchanged from revision 1, only the line number is corrected
  (198, not 198/199 -- confirmed exact line by the traceback above).

## 1. PREREQUISITE (blocks everything else): tournament candidate-generation robustness

**Root cause:** every tournament event in every arm-C run to date shows
`candidates_probed: 0`, `fallback: "rotation"` (`runs/kosu_a_gateless_
debug_v2/results/tournament_event_*.jsonl`, all 5 events). `random_legos.
generate()`'s `island_param_count` call (SS0b) raised `ImportError` on the
first `gdn`-attention candidate it attempted; the exception is not caught
per-candidate, so it propagated out of `generate()`, was caught by
`tournament_recipe.py`'s outer `except Exception` (`next()`, line 542),
and silently fell back to preset rotation with the real error string
(`generator_error`) computed but never persisted anywhere (confirmed by
reading every use site of that variable this session -- it is only
referenced inside a `for item in per_candidate:` loop that never executes
when `candidates == []`). `flash-linear-attention` was installed this
session (user action) -- likely fixes `gdn` specifically, but the
STRUCTURAL bug (one candidate's construction failure kills the whole
50-candidate batch) remains and must be fixed regardless.

### 1a. Fix: per-candidate isolation in `random_legos.generate()`

At `random_legos.py:198` (`npar = int(count(spec, base_spec))`, inside the
`while len(accepted) < cfg.target_candidates and attempts < cfg.max_
attempts:` loop), wrap ONLY this call in `try/except Exception`. On
failure: do NOT count this attempt's candidate toward `accepted`; append
`{"candidate_id": cid, "reject_reason": "construction_error", "error":
f"{type(exc).__name__}: {exc}", **meta_without_npar}` to a **new, separate**
list `rejected_construction` -- kept DISTINCT from the existing `rejects`
list (which already exists, `random_legos.py:184`, and means something
different: `reject_reason: "param_budget"`, a candidate that built
successfully but fell outside `min/max_total_trainable_params`). Do not
merge the two lists and do not reuse the `"param_budget"` reason string for
a construction failure -- a downstream consumer (e.g. a future predictor)
must be able to tell "built but wrong size" apart from "could not build at
all". `generate()`'s return dict gains one new key,
`"rejected_construction": rejected_construction` (empty list when nothing
failed -- existing callers that only read `result["accepted"]` are
unaffected). `attempts` still increments per SS-existing behavior (a
construction failure still consumes one attempt toward `max_attempts`,
same as a param-budget reject already does) -- do not change the attempt
budget semantics, only add the isolation.

### 1b. Fix: loud failure instead of silent fallback, for a real campaign

`tournament_recipe.py`'s `TournamentLegoRecipe.__init__` gains one new
optional constructor parameter: `on_degraded_tournament: Callable[[dict],
None] | None = None` (default `None`, byte-identical to every existing
caller -- arms A/B and this session's prior gateless scripts pass nothing
and are unaffected). In `next()`, immediately after `recorder.finalize(...)`
is called (the point where `degraded`/`fallback` are already fully
determined), if `on_degraded_tournament is not None` and
(`bool(degraded) or fallback is not None`): call
`self._on_degraded_tournament(self._last_event_summary)`.

The CAMPAIGN DRIVER (SS4's new script, not `tournament_recipe.py`, which
stays a generic reusable component with no built-in opinion about how
degraded events should be handled) supplies a callback with this exact,
unambiguous policy: **raise `RuntimeError` the first time this callback is
ever invoked in the process's lifetime** (a plain closure over a `raised =
False` flag, or `functools.partial` is not needed -- a 3-line closure
suffices). This is a single-shot trip-wire, not a counter and not a
"consecutive" concept (revision 1's "1 consecutive degraded event" wording
was self-contradictory -- corrected here: ONE occurrence, full stop, no
counting). This makes a repeat of today's 5-events-of-silent-rotation
failure structurally impossible to miss for this campaign -- the run stops
immediately instead of quietly completing with fabricated-looking data.

### Acceptance (1a + 1b) -- see SS-TEST-PLAN for the runnable command

- **T1 (isolation, exact counts, no monkeypatch guesswork):** with
  `GeneratorConfig(target_candidates=50, max_attempts=200, seed=0)` and a
  `count_fn` stub that raises on attempts `{3, 7, 11, ..._every_4th_}` (a
  DETERMINISTIC, enumerated pattern -- e.g. `attempt_index % 4 == 3`, NOT
  "every 3rd" left ambiguous), assert: (a) `generate()` raises nothing;
  (b) `len(result["rejected_construction"])` equals the exact count of
  attempts that hit the stub's raise condition before `target_candidates`
  was reached OR `max_attempts` was exhausted (compute this exact number
  in the test from the same deterministic pattern, do not eyeball it);
  (c) `len(result["accepted"]) == 50` (the stub's failure rate, 25%, leaves
  enough of the 200-attempt budget to reach the target -- verify this
  arithmetic holds for the CHOSEN stub pattern before relying on it, i.e.
  the test computes and asserts its own precondition rather than assuming
  200 attempts at a 25% failure rate suffices).
- **T2 (worst case -- generation genuinely runs dry):** a `count_fn` stub
  that ALWAYS raises. Assert `generate()` still raises nothing,
  `len(result["accepted"]) == 0`, `len(result["rejected_construction"]) ==
  200` (== `max_attempts`, the loop's only remaining exit condition when
  `accepted` can never grow).
- **T3 (`on_degraded_tournament`):** construct `TournamentLegoRecipe` with
  a recording callback; drive one event through a candidate pool forced to
  `[]` (via the existing `_candidate_specs_override` test seam already used
  elsewhere in `test_tournament.py` -- do not invent a new seam). Assert
  the callback fired exactly once with a summary dict whose `degraded` is
  `True`. Separately, construct a recipe with `on_degraded_tournament=None`
  (the default) and confirm no exception / no behavior change from today.
- **T4 (real GPU, Tier 2, gates SS2's GPU time):** after 1a lands, run one
  real tournament event at THIS campaign's exact scale/config (scale=0.5,
  see SS4) and assert `candidates_probed > 0` in the resulting
  `tournament_event_NNNN.jsonl` summary row. This is the concrete,
  non-negotiable, human-triggered gate before any SS2 GPU time is spent --
  ai-team's sandboxes lack torch, so this step cannot be part of the
  automated `--test` command; it is a manual verification step recorded in
  this SPEC's own acceptance, per SS6.

## 2. Full-feature candidate row: assembly + exact-coverage test

### 2a. `run_ctx` schema (defined precisely -- this was revision 1's main gap)

A plain dict, assembled ONCE per tournament event (not per candidate --
every candidate in one event shares the same `run_ctx`), built from
`KosuADriver`'s own live objects (`self.spec`, `self.base_spec`,
`self._session`) plus one live `scale_profile.resolve_scale(0.5)` call
(already-available, pure, no GPU cost). Field-by-field source (all 40
`base_context.*` names, read live from `feature_registry.FEATURE_BY_NAME`,
not retyped by hand into a second list anywhere in the implementation):

| field | source | note |
|---|---|---|
| `base_context.scale` | `float(0.5)` | this campaign's fixed scale (SS4) |
| `base_context.base_param_count` | `int(self.base_spec.expected_param_count)` | already a real `_KosuASpec` field |
| `base_context.base_tokens` | `int(self.spec.base_tokens_target)` | |
| `base_context.precision` | `str(getattr(self.base_spec, "precision", "bf16"))` | verify the real attr name against `BaseRunSpec` before implementing -- if absent, `"bf16"` is this project's documented default (`evolutionai/config/base_run.py`), not a guess |
| `base_context.base_snapshot_id` | `_architecture_fingerprint(self._session.net)` (`run_kosu_a.py`'s own existing function) | closest real concept this project has; NOT the same schema as the old M1 harness's `AtomicCheckpointStore` ids -- document this substitution in `findings.md`, do not silently pretend it is the same thing |
| `base_context.base_ckpt_sha256` | `hashlib.sha256(Path(base_closing_ckpt_path).read_bytes()).hexdigest()` computed ONCE at event-0 time (the base checkpoint does not change after base phase) | real, computed, not a placeholder |
| `base_context.parent_snapshot_id` | `None` | **documented gap**: `KosuADriver` has no snapshot-lineage concept distinct from `base_snapshot_id` -- there is nothing to distinguish |
| `base_context.reference_scale` | `None` | **documented gap**: no reference-scale concept for a non-anchor scale like 0.5 (`scale_profile.VALIDATED_ANCHORS == (1, 10)`; 0.5 is neither) |
| `base_context.scale_path_id` | `scale_profile.scale_path_token(0.5)` (existing function, confirmed this session: `2.5 -> "scale_2p5"` pattern) | real, from the SAME module already imported for SS4 |
| `base_context.validation_status` | `scale_profile.resolve_scale(0.5).status` | real (`"measured"` for a non-anchor scale, confirmed this session) |
| `base_context.base_step` | `int(self._session.step)` or equivalent live counter at event time | verify exact attribute during implementation; if the session does not expose a step counter directly, use `round_index_global * train_steps_per_round` from the round logger's own counters (both already exist) |
| `base_context.corpus_id` | read from the data manifest's `meta` dict (`manifest.json`, the SAME file this session read showing `"note": "base run corpus: ..."` ) -- extract a stable id, e.g. the manifest's own content hash if no explicit id field exists | verify field name in the real manifest.json during implementation; do not invent one |
| `base_context.tokenizer_id` | same manifest, `meta.get("tokenizer_...")` if present, else `None` documented gap | verify during implementation |
| `base_context.cost_budget_id` | `str(self.spec.tournament_budget_seconds)` | closest real concept (this project's tournament has a budget-seconds cap, not a named budget id) |
| `base_context.resolved_arch.{dim,n_layers,n_heads,head_dim,ffn_mult,factorized_emb_rank,seq_len}` | `self.base_spec.{dim,n_layers,n_heads,head_dim,ffn_mult,factorized_emb_rank,seq_len}` | all real, already-existing `_KosuASpec`/`BaseRunSpec` fields |
| `base_context.optimizer.{name,lr,warmup_steps,weight_decay}` | `"sf_normuon"` (this project's fixed optimizer, per `optimizer_factory = SFNorMuonFactory()` already seen in `tournament_recipe.py`), `self.spec.base_lr`, `self.spec.base_warmup_steps`, `self.base_spec.weight_decay` | real |
| `base_context.batch_plan.{micro_batch,accum,seq_len}` | `self.base_spec.{micro_batch,accum_steps,seq_len}` | real, same fields this session already read directly from `launch.log`'s printed spec |
| `base_context.fixed_base_val_loss.{value,availability,reason}` | `value=` the base phase's own closing eval (already logged, `"closing_loss"` in `launch.log`'s `"event": "done"` row) if available else `None`; `availability="available"` / `"unavailable"`; `reason=None` / a string when unavailable | mirrors this project's OWN existing availability/reason triplet pattern already used elsewhere (`observed_predicate` fields) -- reuse the PATTERN, not new invented semantics |
| `base_context.recent_train_loss_slope.*` / `recent_validation_loss_slope.*` | computed from the trailing window of `round_log.jsonl`'s own `val_loss` series at event time (same OLS-slope helper `metrics.py`'s `_ols_slope` already provides -- reuse it, do not reimplement) | availability/reason triplet, same pattern |
| `base_context.saturation_summary.*` | the LIVE `RelativeSlowdownDetector.latest` dict at event time (`ratio`, `reference_drop`, `current_drop` -- already exactly what `round_log.jsonl` logs every round this session) | availability/reason triplet, same pattern |

### 2b. `candidate_ctx` schema (per-candidate, extends `random_legos.
GeneratedCandidate`'s existing `.meta` dict -- SS1a already threads
`architecture_hash`/`depth`/`generator_seed` through `_metadata()`,
`random_legos.py:158-171`; this SPEC adds NOTHING new to that function,
it only READS the fields it already produces)

| field | source |
|---|---|
| `candidate_genome.depth` | `candidate.meta["depth"]` (already produced) |
| `candidate_genome.trainable_param_count` | `candidate.meta["trainable_param_count"]` (already produced) |
| `candidate_genome.architecture_hash` | `candidate.meta["architecture_hash"]` (already produced) |
| `candidate_genome.generator_seed` | `candidate.meta["generator_seed"]` (already produced) |
| `candidate_genome.generator_rule_id` | `random_legos.GENERATOR_VERSION` (already imported/used elsewhere in this codebase, `test_tournament.py:1153`) |
| `candidate_genome.gate_type` | `candidate.spec.gate_type` (real `LegoSpec` field, `GATE_PLASTIC` today per `random_legos.py:194`) |
| `candidate_genome.lego_param_frac` | `candidate.meta["trainable_param_count"] / run_ctx["base_context"]["base_param_count"]` | computed, not stored anywhere yet -- this SPEC computes it |
| `candidate_genome.mutation_family` | `None` -- **documented gap**: `random_legos.py`'s generator has no mutation-lineage concept (it is constrained-random, not evolutionary/mutation-based); there is nothing to report here honestly |

`cost.*` (9 fields): `step_time` from the probe's own measured wall-clock
(`_evaluate_candidate` already times each candidate via
`time.perf_counter()` deltas visible in `tournament_recipe.py`'s existing
deadline checks -- thread the per-candidate elapsed time through, it is
computed already, just not currently returned); `peak_reserved_memory_
bytes` / `peak_vram` from `torch.cuda.max_memory_reserved()`, same call
`round_logger.py` already uses this session; `optimizer_state_bytes` via
`sum(t.numel()*t.element_size() for t in optim.state.values() for ...)` or
`None` documented-gap if this project has no existing helper for it (check
`evolutionai/training/optimizer/sf_normuon.py` for a `state_metrics()`-like
existing method before writing new code -- SS0b's rebuttal shows the old
harness's `probe.py` design already expected a `state_metrics()` call,
worth checking if `sf_normuon.py` already has an equivalent); `flops_per_
token` / `tokens_to_target_improvement` / `cost_budget_id` /
`optimizer_state_origin` -- verify each against real available data during
implementation; `None` with a one-line reason comment for any that
genuinely have no source, not a fabricated number.

### 2c. `selection` family (6) -- unchanged from revision 1: explicit `None`

Predictor-training bookkeeping (train/holdout/confirmatory split labels,
predicted rank) is Phase-3-gated per this project's own standing rule. Log
every `selection_context.*` field as `None` this campaign. Documented
no-op, not a missing feature -- the exact-coverage test (SS2e) still
requires the KEYS to be present with value `None`.

### 2d. `retention` family (4) -- CORRECTED from revision 1 (the critic's
finding here was right: revision 1 conflated CONFIG fields with OUTPUT
fields)

Checked this session: `growth_controller.py`'s regression check (line
~644) compares two SCALARS -- `pre_val` (val loss before the newest
commit) and `post_val` (val loss after) -- against `regression_margin` /
`val_regression_eps` (those are the CONFIG thresholds, not the retention
family's data). Arm C has NO array-valued "anchor observation" mechanism
(no per-example held-out loss list) -- the old harness's `anchor_
observation.base_losses` / `candidate_losses` (plural, implying a series)
genuinely has no rich equivalent here. Honest resolution: map the single
scalar pair into the schema as one-element lists --
`base_losses=[pre_val]`, `candidate_losses=[post_val]`,
`mean_loss_delta=worst_loss_delta=(post_val - pre_val)` (both equal
because there is only one observation). `None` for all four before the
2nd Lego (no regression check has run yet at event 0). This is a real,
documented, minimal-but-honest mapping, not a fabricated rich series.

### 2e. Acceptance: exact-coverage test (this IS the "kusursuz" guarantee)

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

`SAMPLE_RUN_CTX`/`SAMPLE_CANDIDATE_CTX` fixtures must include at least one
field from EVERY documented-gap row in SS2a/2b/2d's tables set to `None`,
so the coverage test exercises the None-path for those specific fields
too, not only the happy path -- this is what stops a `'unknown'`-stub
implementation from passing (the critic's exact concern): a stub that
returns a constant string for a genuinely-`None` field would FAIL this
test's stricter companion (SS-TEST-PLAN's T7), which additionally asserts
the documented-gap fields are literally `None`, not a placeholder string.

Also add:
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
shape, used by `next()`'s own health/ranking logic) untouched -- purely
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

## 5. TEST PLAN (verbatim commands)

Tier 1 (torch-free, fast, run by ai-team's automated pipeline):

```
/home/cachyos/.evoenv/bin/micromamba run -r /home/cachyos/.evoenv/root -n evoenv \
  python3 -m pytest \
  experiments/growth_surrogate/2026-07-06-probe-discrimination/code/test_metrics.py \
  experiments/growth_surrogate/2026-08-14-sequential-full-feature-campaign/code/ \
  experiments/growth_tournament/2026-07-30-live-tournament/code/test_tournament.py \
  -q
```

This single command covers T1-T3 (SS1's acceptance) and SS2e's coverage +
degenerate-input tests. It requires real torch (evoenv) for `LegoBlockImpl`
construction paths in T1/T2 -- ai-team's sandbox lacks torch, so the
automated pipeline's test_audit stage runs what it can and this command is
ALSO run manually (Tier 2 discipline, SS6) before merge, regardless of the
pipeline's own verdict.

Tier 2 (real GPU, human-triggered, NOT part of the automated `--test`
command): T4 (SS1's real-tournament-event smoke test) and SS2e's
real-candidate test. Both require a live `KosuADriver` session and CUDA.

## 6. Review protocol

Per the user's explicit request: route this SPEC through the standard
`ai build start --spec <this file> --test '<SS5's Tier-1 command>'`
pipeline (spec-critic -> implement -> gate -> test_audit -> review), NOT a
single-pass implementation. Do not launch SS4's real GPU campaign until
SS1-3's Tier-1 tests are green AND the Tier-2 steps (T4, SS2e's
real-candidate test) are independently verified green on real GPU by a
human-triggered check -- ai-team's sandboxes lack torch, so GPU
verification is manual regardless of build-pipeline verdicts.

## 7. Explicitly out of scope

- Fixing `feature_registry.py`'s own 7-duplicate defect (SS0) -- note only.
- Building `selection` family's real train/holdout logic (Phase-3-gated).
- Building a real array-valued anchor-observation mechanism for
  `retention` -- SS2d's scalar-pair mapping is the deliberate, minimal,
  honest substitute for this campaign.
- Rewriting `random_legos.py`'s candidate-space axes -- SS1a only isolates
  failures, does not change what gets generated.
- Any change to `evolutionai/` -- everything here is `experiments/`-lane,
  subclass/inject only, per this project's standing A/B convention.
