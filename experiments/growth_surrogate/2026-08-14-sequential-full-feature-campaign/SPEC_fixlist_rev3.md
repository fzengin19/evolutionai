# SPEC addendum: fix-list from a second, dual-reviewer pass (2026-08-15)

Status: ready for implementer. This is a PATCH on top of the already-merged
`SPEC_full_feature_candidate_logging.md` implementation (commit `0ecd0a0`).
Two independent `ruthless-reviewer` passes over that commit both returned
FAIL with real, overlapping findings -- consolidated here, deduplicated,
each with the exact evidence location. Fix ALL of these before the
campaign (`run_full_feature_campaign.py`) is launched.

## F1. `broken.*` fields (5 of 6) always None

`construct_fail` / `identity_fail` / `gate_delta_fail` / `diverge` /
`loss_spike` never get populated -- `full_feature_row.py` does not
correctly thread the `broken` dict argument into `metrics.all_features()`'s
/ `trajectory_features()`'s output. Evidence:
`full_feature_row.py:88-89` vs `metrics.py:517`. Fix: trace exactly how
`trajectory_features(tel, broken=broken)` uses its `broken` argument
(`metrics.py`) and make sure `full_feature_row.py` passes the REAL
`broken` dict (from the candidate's `health_verdicts`/`verdict["flags"]`,
already computed by `tournament_recipe.py`'s `_health()` per candidate --
do not recompute it, thread the existing value through) -- not `None` or
an empty dict.

## F2. `features.dead_gradient` unreachable / always null

`_flatten_metrics`'s routing sends `trajectory_features.dead_gradient`
ONLY to `broken.dead_gradient`, never also to
`features.dead_gradient` (registry line ~212 expects BOTH to exist as
independent keys -- `feature_registry.FEATURE_BY_NAME` has both names).
Evidence: `full_feature_row.py:145-149`. Fix: emit both, from the same
source value, or confirm from `feature_registry.py`'s own docstrings
whether these two names are meant to carry the same value or two
DIFFERENT jobs (deterministic broken-flag boolean vs. a different
gradient-based numeric/boolean feature) -- read the registry's actual
`FeatureRecord` metadata for each of the two names before deciding they
are the same value.

## F3. `rejected_construction` field-name drift (low severity, fix by
matching the SPEC, do not change the SPEC)

SPEC says `{"reject_reason": "construction_error", "error": ...}`; code
uses `{"reject_reason": "construction_fail", "reason": ...}`
(`random_legos.py:213-216`). Pick the SPEC's names
(`"construction_error"` / `"error"`) and update the code + its tests to
match -- consistency matters more than which name wins, but the SPEC is
the source of truth here, update the code.

## F4. Silent AttributeError when `full_feature_builder` is wired but
`run_ctx` is `None`

`_extract_cost(None)` / `_extract_nuisance(None)` / `_extract_retention
(None)` raise `AttributeError`, caught by the existing broad
`except Exception` in `tournament_recipe.py:791-808` and silently
swallowed (only reaches `_on_full_feature_error`, which defaults to
`None` -- see F5). This directly contradicts SS1b's whole "fail loud on
misconfiguration" theme: a campaign that wires `full_feature_builder` but
forgets `run_ctx` currently produces a run that LOOKS like it completed
normally while silently never writing a single `full_features` row. Fix:
`TournamentLegoRecipe.__init__` should raise EAGERLY (at construction
time, not per-candidate) if `full_feature_builder is not None and
run_ctx is None` -- this is a wiring contract violation, not a per-round
runtime condition, and should never reach the per-candidate try/except at
all.

## F5. `full_feature_builder` / `record_full_features` failures are
silently swallowed by default

`_on_full_feature_error` defaults to `None` (SS3's original design), so a
per-candidate full-feature failure is invisible unless a campaign driver
opts in. Given F4's fix makes the CONFIGURATION-level failure loud, this
finding is about the REMAINING legitimate per-candidate runtime failure
case (e.g. a genuinely malformed `tel` for one specific candidate) --
`run_full_feature_campaign.py` (the campaign driver, not the reusable
`tournament_recipe.py` component) MUST wire a real
`on_full_feature_error` callback that at minimum logs (not swallows) the
failure -- reuse this session's `on_degraded_tournament` trip-wire PATTERN
(log + optionally raise), do not leave the campaign's own launcher with
the library's permissive `None` default.

## F6. `run_ctx_provider` never reads the live session -- falls back to
default base spec

The campaign launcher's `run_ctx_provider` closure does not actually pull
from the live `KosuADriver`/session objects SS2a's mapping table specifies
-- it returns default/placeholder values regardless of the real run.
Fix: wire it to the ACTUAL live objects per SS2a's table
(`self.spec`, `self.base_spec`, `self._session`, the live
`scale_profile.resolve_scale(0.5)` call) -- re-read that table in the SPEC
before re-implementing, field by field, do not guess.

## F7. Genome / provenance fields miscomputed or fabricated

Reviewer 2 confirmed via direct invocation:
`candidate_genome.lego_param_frac` computed as `200.0` (a fraction over
1.0 is definitionally wrong -- this ratio must be `trainable_param_count /
base_param_count`, both positive, candidate << base, so the result MUST
be << 1.0; a value of 200 means either the numerator/denominator are
swapped or one of the two counts is wrong/zero). Also flagged: "fabricated
provenance identifiers/statuses" -- re-check EVERY SS2a-table field
against its REAL source (not a placeholder string) once F6 is fixed --
several of these fields will only become computable once `run_ctx` is
wired to the live session.

## F8. Retention fields contain regression THRESHOLDS, not the SS2d-
corrected measured pre/post pair

**This is a regression against the SPEC's OWN revision 2 correction**
(`SPEC_full_feature_candidate_logging.md` SS2d), which explicitly fixed
this exact mistake in the SPEC text (revision 1 wrongly cited
`regression_margin`/`val_regression_eps` -- CONFIG thresholds -- as the
retention family's source; revision 2 corrected this to the actual
measured `pre_val`/`post_val` scalar pair, mapped as one-element lists).
The IMPLEMENTATION reverted to revision 1's wrong mapping. Fix: re-read
SS2d verbatim and implement exactly that -- `base_losses=[pre_val]`,
`candidate_losses=[post_val]`, `mean_loss_delta=worst_loss_delta=
(post_val - pre_val)`, sourced from `growth_controller.py`'s own
regression-check computation (the ACTUAL scalar values it compares, not
the threshold constants it compares them against), `None` before any
regression check has run (e.g. event 0).

## F9. Launcher permits accidental resume, contaminating "fresh" campaign data

`run_full_feature_campaign.py` does not guard against being pointed at an
existing, non-empty `--run-dir` -- per SS4 ("FRESH run (not a resume) --
new run_dir"), this is a hard requirement, not a suggestion. Fix: at
startup, if `args.run_dir` already exists AND contains any prior run
artifacts (e.g. `round_log.jsonl`, `event_log.jsonl`, a checkpoints/
directory), raise immediately with a clear message telling the operator to
pick a new directory -- do not silently resume, do not silently overwrite.

## F10. `growth_events=6` enforces an EXACT cap, contradicting SS4's own text

SS4 says verbatim: *"growth_events: at least 6, uncapped beyond that if
the run stays healthy ... do not hard-stop exactly at 6"*. The launcher
sets `growth_events=6` literally, which DOES hard-stop at exactly 6. Fix:
set it to a generous headroom value (this session's established pattern:
`growth_events=8` for a "6+, no artificial early cap" campaign, matching
every prior arm-C launcher this session already used) -- or higher if the
implementer judges more headroom is warranted; the KEY requirement is
"not exactly 6", not a specific replacement number.

## Test plan (unchanged from the base SPEC, re-run after ALL of F1-F10)

```
/home/cachyos/.evoenv/bin/micromamba run -r /home/cachyos/.evoenv/root -n evoenv \
  python3 -m pytest \
  experiments/growth_surrogate/2026-07-06-probe-discrimination/code/test_metrics.py \
  experiments/growth_surrogate/2026-08-14-sequential-full-feature-campaign/code/ \
  experiments/growth_tournament/2026-07-30-live-tournament/code/test_tournament.py \
  -q
```

Additionally, F1/F2/F7/F8 each need a NEW targeted test asserting the
REAL (non-None, non-fabricated, correctly-ratioed) value on a realistic
fixture -- a coverage test that only checks KEY PRESENCE (as the base
SPEC's SS2e already does) is insufficient to catch "present but wrong",
which is exactly what both reviewers found. Add, at minimum:
- a test that a candidate with a KNOWN broken flag (e.g. a fixture `tel`
  with `identity_pass=False`) produces `broken.identity_fail=True` in the
  row, not `None`.
- a test that `candidate_genome.lego_param_frac` on a fixture with a known
  base/candidate param count pair returns the arithmetically correct
  fraction (`< 1.0` for any realistic candidate), with the exact expected
  number asserted, not just "not None".
- a test that `anchor_observation.*` on a fixture regression-check result
  returns the measured pre/post pair, NOT the threshold constants (assert
  the exact expected values, sourced from a fixture that sets
  `pre_val`/`post_val` to specific numbers different from
  `regression_margin`/`val_regression_eps`, so the test would fail loud if
  the implementation reads the wrong source).

Do not report PASS on this fix round without these targeted tests -- key
presence alone already fooled the first implementation pass.
