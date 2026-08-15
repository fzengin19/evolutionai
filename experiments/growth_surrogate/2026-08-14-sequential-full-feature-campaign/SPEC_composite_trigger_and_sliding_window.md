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
