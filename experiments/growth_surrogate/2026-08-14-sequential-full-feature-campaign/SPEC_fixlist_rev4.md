# SPEC addendum rev4: resolves spec-critic FAIL on rev3 (2026-08-15)

Status: ready for implementer. Answers spec-critic job
`20260815-150628-4187300-ddd773`'s 4 findings on `SPEC_fixlist_rev3.md`,
one by one, with unambiguous, deterministic instructions. Read rev3 first
(unchanged findings F1-F10 still apply) -- this file only resolves the
critic's specific objections.

## Scope fence (critic finding 2)

**`metrics.py` and `feature_registry.py`** (both under `experiments/
growth_surrogate/2026-07-06-probe-discrimination/code/`) MAY be edited --
they are experiment-lane, not `evolutionai/`.

**`evolutionai/growth/growth_controller.py` MUST NOT be edited.** F8's fix
(below) is rewritten to avoid needing to.

## F1 resolved: single strategy -- extract in `full_feature_row.py`, do
not touch `metrics.py`'s `all_features()`

`build_full_feature_row()` already receives `broken` as its own argument
(the SAME `verdict["flags"]` dict `tournament_recipe.py`'s `_health()`
already computes per candidate -- thread it through unchanged, do not
recompute). Populate the 6 `broken.*` registry fields DIRECTLY from that
dict in `full_feature_row.py` (a plain `broken.get("construct_fail")`
etc. per key -- `objective_broken()`'s flags dict in `metrics.py` already
uses these exact key names, confirmed by reading `metrics.py:242-338`),
bypassing `all_features()`/`trajectory_features()` for this specific
family entirely. `metrics.py` itself is NOT modified by F1.

## F2 resolved: deterministic rule, not "read the docstring"

Checked this session: `FeatureRecord` has no docstring/description field
at all (confirmed, `feature_registry.py:36-46`). `features.dead_gradient`
(`feature_registry.py:212`) and `broken.dead_gradient`
(`feature_registry.py:244`) are declared via the SAME `_recs(...)` bulk
helper, same family (`"loss"`), same stage, same origin (`"derived"`),
same `eligible` default -- structurally IDENTICAL registry entries under
two different key namespaces. **Deterministic rule: they carry the SAME
value.** `full_feature_row.py` emits the identical boolean (from
`broken.get("dead_gradient")`, per F1's already-threaded `broken` dict)
at BOTH `features.dead_gradient` and `broken.dead_gradient`.

## F4 resolved: correct class + correct check

The critic is right: `run_ctx` is not a `TournamentLegoRecipe`
constructor argument the way the earlier draft implied for this specific
check -- `run_ctx_provider` is threaded at the `KosuADriver` level (per
the ALREADY-MERGED `run_kosu_a.py` diff from `0ecd0a0`:
`self._full_feature_builder` / `self._run_ctx_provider` are `KosuADriver`
instance attributes, `run_ctx=self._run_ctx_provider(event_index) if ...
else None` is computed and passed into `_make_live_recipe_for_event` at
CALL time, not construction time). Move the eager validation to
`KosuADriver.__init__`: raise `ValueError` immediately if
`full_feature_builder is not None and run_ctx_provider is None` (both are
`KosuADriver` ctor params, already-existing names from `0ecd0a0` -- do not
rename them). This is a configuration-contract check at the ACTUAL
wiring boundary, not a per-event runtime condition.

## F6 resolved: use the field that already exists, do not invent a new one

Root cause (critic's finding, confirmed): the current implementation
reads `base_spec.dim` (the hidden dimension, NOT a parameter count) as
the denominator for `candidate_genome.lego_param_frac`. The FIX is not a
new lookup -- **this SPEC's own original SS2a table (base SPEC, unchanged
by rev3) already specifies the correct source**:
`base_context.base_param_count` <- `int(self.base_spec.
expected_param_count)`. `lego_param_frac` MUST read the ALREADY-BUILT
`run_ctx["base_context"]["base_param_count"]` (the same value the row's
own `base_context.base_param_count` field carries), NOT re-derive a
denominator from `base_spec.dim` or any other live object. Formula,
verbatim: `candidate_genome.lego_param_frac = candidate.meta[
"trainable_param_count"] / run_ctx["base_context"]["base_param_count"]`.
This resolves both F6 and F7's fabricated-ratio symptom in one fix (same
root cause).

## F8 resolved: recompute from round_log.jsonl, not growth_controller.py internals

`pre_val`/`post_val` (`growth_controller.py:628,637`) are confirmed LOCAL
variables inside the commit/rollback method -- not instance attributes,
not exposed via any public API, and per the scope fence above,
`growth_controller.py` cannot be edited to expose them. **Honest
substitute, buildable entirely in experiment-lane code:** `run_ctx_
provider` (or a sibling helper in `run_full_feature_campaign.py`) reads
the round logger's OWN already-written `round_log.jsonl` at the segment
boundary -- the LAST row of the previous `segment_index` (`pre_val`) and
the FIRST row of the current `segment_index` (`post_val`), both already
persisted as `val_loss` by the EXISTING round-logging path (verified this
session, e.g. `runs/kosu_a_gateless_debug_v2/round_log.jsonl`'s own
`segment_index`/`val_loss` columns). This is a **close proxy**, not
guaranteed bit-identical to `growth_controller.py`'s internal evaluator
call (same evaluator, same network state, but not provably the exact
same step) -- **document this explicitly in the code comment and in
`findings.md` when the campaign lands**, do not claim exact equivalence.
`anchor_observation.base_losses = [pre_val]`,
`candidate_losses = [post_val]`, `mean_loss_delta = worst_loss_delta =
(post_val - pre_val)`; `None` for all four before the round logger has
recorded a 2nd segment (i.e. before the 2nd Lego commits).

## F9 resolved: exact, exhaustive check (not "e.g.")

At `run_full_feature_campaign.py` startup, before constructing
`KosuADriver`: if `args.run_dir.exists()` AND ANY of
`(args.run_dir / "round_log.jsonl").exists()`,
`(args.run_dir / "event_log.jsonl").exists()`,
`(args.run_dir / "checkpoints").is_dir()` -- raise `FileExistsError`
with a message naming the exact colliding path(s) and instructing the
operator to pick a new `--run-dir`. This is the exhaustive, closed list
(not an open-ended "e.g."); no other file/dir names gate this check.

## Full TEST PLAN (per-fix, replaces rev3's partial 4-of-10 table)

| fix | test | asserts |
|---|---|---|
| F1 | `test_broken_flags_populated_from_health_verdict` | fixture `broken={"construct_fail": False, "identity_fail": True, ...}` (mixed True/False, not all-False) -> row's 6 `broken.*` keys match EXACTLY, not None |
| F2 | `test_dead_gradient_aliases_match` | `row["features.dead_gradient"] == row["broken.dead_gradient"]` on a fixture with a known True value |
| F3 | `test_rejected_construction_uses_spec_field_names` | monkeypatched raising `count_fn` -> `result["rejected_construction"][0]` has EXACTLY the keys `{"candidate_id", "reject_reason", "error", ...meta}`, `reject_reason == "construction_error"` |
| F4 | `test_full_feature_builder_without_run_ctx_provider_raises_at_construction` | `KosuADriver(..., shadow_metrics_fn=..., full_feature_builder=lambda **kw: {}, run_ctx_provider=None)` raises `ValueError` in `__init__`, before `.run()` is ever called |
| F5 | `test_campaign_on_full_feature_error_logs_not_swallows` | `run_full_feature_campaign.py`'s own callback (not the library default) called with a synthetic exception -> asserts a log record / captured message, via `caplog` or an injected sink |
| F6 | `test_lego_param_frac_uses_base_param_count_not_dim` | fixture `run_ctx["base_context"]["base_param_count"] = 1_000_000`, `candidate.meta["trainable_param_count"] = 50_000` -> `row["candidate_genome.lego_param_frac"] == 0.05` exactly (not ~13000, not 200) |
| F7 | covered by F6's test (same root cause, SS-rev4 F6) | -- |
| F8 | `test_retention_fields_use_round_log_boundary_not_config_thresholds` | fixture round_log rows with `segment_index` 0->1 boundary, `val_loss` values DIFFERENT from any `regression_margin`/`val_regression_eps` constant -> row's `anchor_observation.*` match the fixture's `val_loss` pair exactly, not the config constants |
| F9 | `test_launcher_refuses_existing_run_dir_with_prior_artifacts` | a `tmp_path` with a stray `round_log.jsonl` already in it -> launcher raises `FileExistsError` before touching CUDA/torch (pure-Python check, Tier 1 testable) |
| F10 | `test_launcher_growth_events_has_headroom_beyond_six` | `GATELESS_DEBUG_SPEC_...` (or campaign's spec constant) has `growth_events >= 8` (asserted `>` 6, not `==` 6) |

All of F3/F4/F9/F10's tests are torch-free / Tier 1 (pure Python, no GPU
needed) -- no excuse for the sandbox to skip them. F1/F2/F6/F8 need the
real `full_feature_row.build_full_feature_row` (torch-light, likely
Tier-1-safe too since it operates on plain dicts, not live tensors --
verify during implementation whether it needs torch at all; if it does
not, these are also Tier 1). F5 needs a constructible `run_full_feature_
campaign` module import (verify Tier-1-safety the same way).

## Verbatim test command (unchanged from rev3)

```
/home/cachyos/.evoenv/bin/micromamba run -r /home/cachyos/.evoenv/root -n evoenv \
  python3 -m pytest \
  experiments/growth_surrogate/2026-07-06-probe-discrimination/code/test_metrics.py \
  experiments/growth_surrogate/2026-08-14-sequential-full-feature-campaign/code/ \
  experiments/growth_tournament/2026-07-30-live-tournament/code/test_tournament.py \
  -q
```
