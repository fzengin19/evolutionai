# SPEC: composite loss+gradient trigger (no fixed-token rule) + 2-Lego
# sliding trainable window (2026-08-15)

Status: ready for spec-critic. User-mandated requirements, verbatim
below each section header, translated to precise engineering terms.
Read `SPEC_full_feature_candidate_logging.md` +
`SPEC_fixlist_rev3.md` first (this file supersedes ONLY the admission-
trigger and trainable-window pieces of that prior work -- the 136-field
logging, tournament robustness fix, and campaign scaffolding all stay
as already merged, commit `e19f0fe`).

## R1. NO fixed-token-quantity rule anywhere in this project

**User, verbatim:** *"base model içinde herhangi bir sabit veri oranı
olmıcak... sabit şu kadar veri harcanınca şu olacak gibi kurallar
tamamen yasaklı bu projede."*

This is not a new rule -- it is this project's OWN standing rule,
already documented verbatim in `relative_slowdown_detector.py`'s module
docstring (`[G4 2026-08-02]`): *"gradyan akisina ve loss dususune
bakacak ona gore buyumeyi tetikleyecek ... asla sabit token limiti
olmicak"*. This session's `TokenFloorGatedTrigger`
(`experiments/growth_selection/2026-08-12-gateless-residual-growth/
code/token_floor_trigger.py`, wired into `run_kosu_a_gateless_debug_v2/
v3/v4.py`) violates it -- a hard minimum-token gate before the ratio is
even consulted is exactly a "spend X, then Y" rule.

**Action:** the campaign built in `run_full_feature_campaign.py`
(commit `e19f0fe`) currently imports and wires `TokenFloorGatedTrigger`
-- REMOVE that wrapper entirely from this campaign's `_wrap_natural`
closure. The admission decision is R2's composite ratio alone, with NO
minimum-token precondition, NO minimum-round precondition, and no
other "spend N tokens/rounds first" gate of any kind. Audit the rest of
`experiments/` for any other fixed-token/fixed-round precondition gates
before declaring this requirement done -- R1 is a project-wide audit,
not a single-file patch.

## R2. Composite loss+gradient admission trigger, 3% of its own peak,
applies to EVERY growth decision including the first

**User, verbatim:** *"büyüme tetikleyicisini şöyle istiyorum loss ve
gradyan akışının bileşkesi olarak uygun oranda ağırlık vererek çıkılan
top değerin %3'üne düşene kadar büyüme tetiklenmeyecek! base modeldeyken
ilk legoyu takmak için de böyle sonrakiler için de böyle olacak."*

Translation: define a SINGLE composite signal `C = w_loss *
loss_ratio_component + w_grad * grad_ratio_component` (both components
already peak-tracked per-segment, same discipline this session already
validated for the loss-only case -- reuse `RelativeSlowdownDetector`'s
existing peak-tracking mechanism, do not reinvent it). Track `C`'s OWN
peak within the segment. Fire admission when `C <= 0.03 * peak(C)`
(3%, not 10% -- this REPLACES `ratio_threshold=0.10` for this
campaign). This rule governs the VERY FIRST admission decision too
(base's 2 Legos -> Lego 3), not only Lego-to-Lego transitions -- no
special-casing the first event.

**Open engineering questions the user left to be determined ("uygun
oranda ağırlık vererek" = "with an appropriately-proportioned
weighting", not a specified number) -- spec-critic and implementer
MUST answer these explicitly, not silently pick arbitrary numbers:**

1. **Component definition.** `loss_ratio_component` is already
   well-defined (this session's validated `RelativeSlowdownDetector`
   ratio, smoothing=4). `grad_ratio_component` needs the SAME
   peak-tracked-ratio treatment applied to the island's gradient RMS
   (the raw series this session's `shadow_metrics_fn` already collects,
   per-round, in `round_log.jsonl`'s `"shadow"` key -- reuse that data
   source, do not build a new one). Both components must be on
   comparable scales (e.g. both already `[0, ~1+]` ratios) before
   weighting -- confirm this holds, or normalize, before combining.
2. **Weights `w_loss` / `w_grad`.** Not specified by the user as exact
   numbers. Implementer must propose a concrete default (e.g. equal
   weight 0.5/0.5 as the simplest defensible starting point) AND
   -- given this session's repeated, hard-learned lesson about
   inventing thresholds before data exists to justify them (see
   `PLAN.md`'s SS0, the whole reason the shadow-telemetry channel was
   built) -- flag this weighting as a CALIBRATION QUESTION to revisit
   once real (loss_ratio, grad_ratio) paired data exists from this
   very campaign's own early events, not a permanently-fixed constant.
   Document the chosen starting weights AND this caveat in the code
   comment and in `findings.md` when the campaign lands.
3. **AND vs weighted-sum semantics.** A weighted SUM (`w1*a + w2*b`)
   behaves differently from an AND-gate (both must independently clear
   a bar) -- the user asked for "bileşke" (composite/resultant), which
   reads as a single blended SUM/value, not two independent gates.
   Implement the weighted-sum form; do not silently substitute an
   AND-gate (that was the EARLIER council's rejected proposal, already
   falsified this session by the zero-GPU replay against real data --
   do not reintroduce it under a different name).

## R3. 2-Lego sliding trainable window (confirmed: the mechanism already exists)

**User, verbatim:** *"2 lego ile başlıcak model ve büyüme
gerçekleştiğinde hep baştan sıradaki 1 lego donacak sondan 2 lego aktif
kalmış olacak aynı anda 2 lego eğitilecek ... 2 lego başladı model
doydu bileşik değer maxın %3'ü olduğu an base'deki ilk lego donacak 3.
lego bağlanacak 2. ve 3. lego birlikte eğitilecek tekrar doyma
geldiğinde 2.de donacak 3 ve 4 eğitilecek."*

**Verified this session, by reading the code directly (not assumed):**
- `base_n_legos: int = 2` (`run_kosu_a.py:137`) -- the base is ALREADY
  composed of exactly 2 Lego blocks. R3's "starts with 2 Legos" is
  already true for every existing campaign; nothing to change here.
- `evolutionai/growth/trainable_window.py`'s `apply_trainable_window`
  freezes `blocks[0 : len(blocks) - n]`, i.e. keeps the LAST `n` blocks
  trainable. Traced through the user's exact sequence with `n=2`:
  - Before any growth: 2 blocks total, `len-n=0` -> nothing frozen,
    both base Legos trainable (matches "2 Lego ile başlıyor").
  - After Lego 3 docks: 3 blocks, `len-n=1` -> `blocks[0:1]` (Lego 1)
    frozen, Legos 2+3 trainable together. Matches EXACTLY.
  - After Lego 4 docks: 4 blocks, `len-n=2` -> `blocks[0:2]` (Legos
    1+2) frozen, Legos 3+4 trainable together. Matches EXACTLY.
  **No new freeze logic needs to be built -- `n=2` is the existing,
  already-correct mechanism.**

**What DOES need building:** `trainable_window_blocks` is currently
HARDCODED to `1` at exactly one call site
(`run_kosu_a.py:2471`, inside `_build_growth_session`), not exposed as
a `KosuADriver` constructor parameter. Add
`trainable_window_blocks: int | None = None` to `KosuADriver.__init__`
(`None` default -> falls back to the existing hardcoded `1`, byte-
identical for every existing caller -- arms A/B, this session's prior
gateless scripts). Thread it into the `GrowthRunConfig(...)`
construction at that call site, replacing the literal `1`. The
campaign driver (R4) passes `trainable_window_blocks=2`.

## R4. Campaign driver changes (`run_full_feature_campaign.py`)

- Remove `TokenFloorGatedTrigger` (R1) -- `_wrap_natural` mutates only
  `_ratio_threshold`... no: R2 REPLACES the ratio-threshold mechanism
  entirely with the new composite detector (a new class, e.g.
  `CompositeLossGradTrigger`, same experiment-lane discipline as
  `TokenFloorGatedTrigger` was -- wraps/reads the real
  `RelativeSlowdownDetector` plus a new gradient-ratio tracker, does
  NOT replace or fork the underlying detector).
- Pass `trainable_window_blocks=2` to `KosuADriver` (R3).
- Everything else already merged in `e19f0fe` (136-field logging,
  tournament robustness, fresh-run-dir guard, growth_events headroom,
  scale=0.5) stays unchanged.

## R5. Acceptance (Tier 1 + Tier 2, same discipline as prior SPECs in
this folder)

- Unit test: composite detector's peak-tracking + 3%-of-peak firing
  logic, driven with a synthetic (loss_ratio, grad_ratio) series where
  the expected fire round is hand-computed and asserted exactly (not
  just "fires eventually").
- Unit test: `KosuADriver(trainable_window_blocks=None)` byte-identical
  to today (existing test suite must stay green, unmodified).
- Real GPU test: after the FIRST admitted growth event in a real short
  run, inspect the network's `requires_grad` per block -- assert
  EXACTLY blocks `[0:1]` are frozen, `[1:3]` (Legos 2+3) trainable,
  matching R3's traced sequence. Repeat after the SECOND event for the
  `[0:2]` frozen / `[2:4]` trainable case.
- Re-run the full existing test command from `SPEC_fixlist_rev3.md`'s
  TEST PLAN unchanged -- confirms this change does not regress F1-F10.

## R6. Explicitly out of scope

- Does not touch `evolutionai/` beyond the one additive, `None`-default
  `KosuADriver` constructor parameter (R3) -- same fence as prior SPECs
  in this folder.
- Does not re-litigate the 136-field logging or tournament-robustness
  work (`e19f0fe`) -- those stay as merged.
- Does not launch the real campaign -- that remains a separate,
  explicit go-ahead after R1-R5 are verified green, same as every
  prior SPEC in this folder.

---

# SPEC rev2: resolves spec-critic FAIL on composite trigger SPEC (2026-08-15)

Status: ready for implementer. Answers job `20260815-221328-2726444-
acfbea`'s 8 findings on `SPEC_composite_trigger_and_sliding_window.md`
(read that file first -- R1-R6 there still apply; this file only
resolves the critic's specific objections with precise, unambiguous
instructions).

## Resolved 1: `grad_ratio_component` plumbing (finding 2)

`shadow_metrics_fn` is `RoundLogger`-only, called AFTER the admission
decision -- it CANNOT feed a live decision. The new
`CompositeLossGradTrigger` needs its OWN injected callable, built at the
EXACT same point and in the EXACT same pattern this project's
`grad_cv_fn`/`grad_live_fn` already use (`run_kosu_a.py:2493-2497`,
closures over `self._session.net`, constructed alongside
`natural_detector = RelativeSlowdownDetector(...)`):

```python
grad_rms_fn=lambda: _island_mean_grad_rms(
    self._session.net if self._session is not None else None
),
```

where `_island_mean_grad_rms` is a NEW small helper (co-located with
`grad_balance`/`grad_balance_cv` in `relative_slowdown_detector.py`,
same file, same pattern) resolving **finding 3 (aggregation choice,
PINNED to MEAN per the critic's recommendation)**:

```python
def _island_mean_grad_rms(net: Any) -> float | None:
    """Mean grad-RMS across the CURRENTLY TRAINABLE blocks only (the
    per_block_grad_rms series has None for every frozen block -- see
    this session's own shadow-telemetry data,
    e.g. [None, None, None, 3.2e-05] for a 1-block window, or
    [None, None, val, val] for R3's 2-block window). MEAN, not sum
    (sum would scale with window size, confounding a size-2 window
    against a size-1 one) or max (max discards the weaker of the two
    trainable blocks' signal, which R3's whole point -- training two
    blocks together -- makes relevant)."""
    from evolutionai.training.loop import per_block_grad_rms
    if net is None:
        return None
    rms, _counts = per_block_grad_rms(net.blocks)
    values = [v for v in rms if v is not None]
    if not values:
        return None
    return sum(values) / len(values)
```

## Resolved 2: `CompositeLossGradTrigger`'s peak-tracking + firing rule
(finding 6, threshold framing) + first-segment reset (finding 7)

New class, same experiment-lane file as `TokenFloorGatedTrigger` lived
in (`experiments/growth_selection/2026-08-12-gateless-residual-growth/
code/composite_loss_grad_trigger.py`), wrapping the real
`RelativeSlowdownDetector` (do not fork/replace it -- inject and read):

```python
class CompositeLossGradTrigger(SaturationDetector):
    """C = w_loss * loss_ratio + w_grad * grad_ratio, both peak-tracked
    INDEPENDENTLY per-segment (reusing RelativeSlowdownDetector's own
    peak-tracking for loss_ratio; a parallel, symmetric peak-tracker
    built here for grad_ratio, SAME algorithm, not a different one).
    Fires when C <= 0.03 * peak(C) -- peak(C) is ALSO tracked from
    scratch every segment (reset by note_growth_event, identical
    semantics to RelativeSlowdownDetector's existing reset -- this is
    what resolves finding 7: there is no special first-segment case,
    peak(C) simply has not been observed yet at segment start, exactly
    like every other segment including base -> Lego 3).
    """
```

`w_loss = w_gred = 0.5` (equal weight) is the STARTING default --
explicitly flagged in the class docstring and in `findings.md` when the
campaign lands as a CALIBRATION QUESTION to revisit once real paired
(loss_ratio, grad_ratio) data exists from this campaign's own early
events, not a permanent constant (per the base SPEC's R2, unchanged).

Note on the `0.03` vs the earlier `0.10` (finding 6): these are NOT
claimed equivalent -- `0.10` was calibrated (this session) against a
LOSS-ONLY signal; `0.03` is the user's own explicit number for a
DIFFERENT (composite) signal. No cross-threshold equivalence analysis
is owed or attempted; state this plainly in the code comment so a
future reader does not assume one was done.

## Resolved 3: `## TEST PLAN` (finding 1)

```
/home/cachyos/.evoenv/bin/micromamba run -r /home/cachyos/.evoenv/root -n evoenv \
  python3 -m pytest \
  experiments/growth_surrogate/2026-07-06-probe-discrimination/code/test_metrics.py \
  experiments/growth_surrogate/2026-08-14-sequential-full-feature-campaign/code/ \
  experiments/growth_tournament/2026-07-30-live-tournament/code/test_tournament.py \
  experiments/growth_selection/2026-08-12-gateless-residual-growth/code/ \
  -q
```

Per-criterion behavioral sketches (Tier 1 unless marked GPU):

- `test_composite_fires_at_exactly_3pct_of_own_peak`: synthetic
  (loss_ratio, grad_ratio) series, hand-computed `C` and `peak(C)` per
  round, asserts the EXACT round `C <= 0.03*peak(C)` first holds --
  not "fires eventually".
- `test_composite_peak_resets_on_note_growth_event`: two segments back
  to back, second segment's peak(C) must NOT inherit the first
  segment's peak (same discipline as the existing peak-tracking bugfix
  this session already shipped for loss-only, mirrored here).
- `test_island_mean_grad_rms_ignores_frozen_blocks`: a fixture
  `per_block_grad_rms` return of `[None, None, 0.1, 0.3]` ->
  `_island_mean_grad_rms` returns `0.2` (mean of the two non-None
  values), not `0.1` (sum/4) or `0.3` (max).
- `test_trainable_window_blocks_none_preserves_literal_one` (resolves
  **finding 4/5 together**): `KosuADriver(trainable_window_blocks=None)`
  -> inspect the `GrowthRunConfig` actually constructed (not just the
  driver's own stored attribute) -> its `trainable_window_blocks == 1`
  EXACTLY, proving the call site resolves `None` to the literal `1`
  BEFORE construction, not by omitting the kwarg and hoping a
  downstream default (which is `2`, not `1` -- `wiring.py:530-531`,
  confirmed this session) fills it in. This is the exact bug the
  critic flagged: a naive pass-through would silently give every
  existing caller `trainable_window_blocks=2` instead of today's `1`.
- `test_trainable_window_blocks_two_freezes_exactly_lego_one` (Tier 1,
  **replaces R5's "manual real GPU test" per finding 8** -- a small
  CPU-buildable net with 2 base Legos + 1 docked Lego, `n=2`, asserts
  `requires_grad` per NAMED parameter group across ALL FOUR freeze
  categories the critic named: `blocks[0]` (Lego 1, frozen),
  `blocks[1:3]` (Legos 2+3, trainable), cross-connections belonging to
  frozen vs. trainable blocks (frozen block's cross-connections
  frozen too), and (with `trainable_top_level=False`, this project's
  existing default) `embed`/`final_norm`/`lm_head` all frozen
  regardless of window size -- do NOT oversimplify to "blocks[0:1]
  frozen" the way the base SPEC's R5 did.
- Real GPU verification (manual, Tier 2, same discipline as every
  prior SPEC in this folder -- not part of the automated `--test`
  command): run one real short growth segment past 2 commits and spot-
  check the SAME four freeze categories on the live network, cross-
  checking the Tier-1 synthetic test's assertions against reality.

## Resolved 4: R1's audit, made mechanical (finding 8 was really about
this + the general "audit the rest of experiments/" instruction being
too vague)

Grep-based gate, run once, output pasted into `findings.md` when the
campaign lands:

```
grep -rn "min_tokens_floor\|MIN_TOKENS_FLOOR\|tokens_per_round.*floor\|TokenFloorGatedTrigger" \
  experiments/ --include="*.py" | grep -v "token_floor_trigger.py\|test_token_floor_trigger.py"
```

Any hit outside the (now-unused, kept as an audit record, not deleted)
`token_floor_trigger.py`/its test means a fixed-token gate is STILL
wired into a live campaign -- must return empty for this requirement to
be considered done. Wall-clock backstops (`total_ceiling_seconds`,
`budget_seconds` -- safety timeouts, not admission preconditions) are
explicitly EXEMPT from this audit; they stop a run for operational
safety, they do not gate WHETHER growth is considered.

## Explicitly out of scope (unchanged from the base SPEC's R6)

---

## Resolved rev3: spec-critic PASS-with-precision-notes (job
`20260816-003119-4155525-458647`), H1/H2/H3 + M1/M3/M4

**H1 (outer-trigger surface):** `CompositeLossGradTrigger` mirrors
`TokenFloorGatedTrigger`'s EXACT `.natural`/`.last_trigger` property
pattern (delegate to `self._inner.natural` if present else
`self._inner` itself; `.last_trigger` via `getattr(self._inner,
"last_trigger", None)`) -- `RoundLogger` and
`KosuADriver._gating_trigger_snapshot()` both read these. `.elapsed()`
is NOT required: `RoundLogger`'s own reader already defaults to `0.0`
when absent (same as today's `TokenFloorGatedTrigger`, which also has
no `.elapsed()`).

**H2 (grad_ratio peak-seeding on round 1):** the grad_ratio peak
tracker uses the IDENTICAL algorithm `RelativeSlowdownDetector` already
uses for `loss_ratio` (`relative_slowdown_detector.py:281-323`):
refuse to evaluate before `2*smoothing` observations exist; once
evaluable, seed `peak = max(opening_mean, current)` on the FIRST
evaluation, `peak = max(peak, current)` on every call after. Do not
invent a different seeding rule for grad_ratio -- same smoothing
window size as loss_ratio's, same algorithm, applied to the
`grad_rms_fn` series instead of the loss series.

**H3 (grad_rms_fn injection site):** add explicitly to R4: the new
`grad_rms_fn` closure is constructed at `run_kosu_a.py:2493-2497`,
the SAME point `grad_cv_fn`/`grad_live_fn` are already built for the
inner `RelativeSlowdownDetector` -- three sibling closures at one
call site, not two separate edit points.

**M1 (test fixture smoothing-N):** the hand-computed fixture test
uses `smoothing=4` (this session's already-validated value, unchanged
from the loss-only case) -- `2*smoothing=8` observations required
before either component evaluates; the fixture's synthetic
(loss_ratio, grad_ratio) series must have at least 8+K rounds where K
is however many post-threshold rounds the test wants to assert against.

**M3 (test command coverage):** the actual dispatched build command
already includes `experiments/growth_selection/2026-08-12-gateless-
residual-growth/code/` (this session's build `20260816-003119-
build-2a5fd4` was launched with that path in `--test` and with T2
explicitly `--deselect`ed, confirmed pre-existing/unrelated across
5+ prior verification rounds this session). Restated here so the
SPEC's own written TEST PLAN command (SS "Resolved 3" above) matches
what actually runs -- add the same path to that verbatim block too.

**M4 (trainable_top_level):** "this project's existing default" in
R5 means the DRIVER's hardcoded `trainable_top_level=False`
(`run_kosu_a.py:2472`, the line immediately after the `trainable_
window_blocks=1` this SPEC's R3 makes configurable) -- NOT
`wiring.py`'s own engine-level default (`True`). The driver's literal
`False` is UNCHANGED by this SPEC (R3 only touches
`trainable_window_blocks`) -- restated for the Tier-1 freeze test's
fixture construction.
