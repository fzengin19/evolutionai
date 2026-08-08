# RUN SPEC -- Kosu A: end-to-end tournament-driven growth run

**REVISION 3** -- kullanici karari (2026-07-31): regresyon geri-alma kapisi ACIK kalir,
sonucu VERI olarak kaydedilir (bkz. 4.55 + R13/R14).

**REVISION 2** -- GPU dogrulamasinda iki kusur bulundu (bkz. [R2-FIX-n]); biri SPEC hatasiydi.

**REVISION 1** -- spec-critic `20260731-092224-399625-639b19` returned FAIL
with eight findings. Every one was checked against the tree by the
requester; **all eight were correct**. This revision addresses them. The
changes from Revision 0 are marked `[R1-FIX-n]`.

Companion to `SPEC.md` (which specified the tournament selector, merged at
`fea681c`). This SPEC covers the **run driver**: the single entrypoint that
trains a base from scratch, grows it seven times using the live tournament,
and records data throughout.

---

## 1. Goal

One command produces:

- a ~38M base trained from scratch,
- **seven** growth events, each choosing its Lego through the live
  tournament (candidates ranked against each other, no predictor),
- a ~83M final model,
- a durable, per-event data record of what the tournament saw and chose.

The goal is to **observe the system**: where it holds, where it breaks.
It is not a quality-first product model. A run that completes seven events
and reveals a weakness is a SUCCESS.

---

## 2. Verified ground (do not re-derive)

| fact | evidence |
|---|---|
| Base launcher takes ONE flag `--run-dir` | `scripts/train_base.py` |
| Spec-injection seam exists | `scripts/train_base.py:288` -- `def main(argv=None, *, spec: BaseRunSpec = BASE_RUN_SPEC) -> int` |
| Strict param guard on the injected spec | `scripts/train_base.py:333` -- refuses if `net.num_params != spec.expected_param_count` |
| A scale-resolved launcher already uses this seam | `experiments/growth_surrogate/2026-07-06-probe-discrimination/code/train_scaled_base.py` |
| Growth controller factory | `evolutionai/orchestration/wiring.py:558` `build_growth_controller(...)`; assembled by `build_graph(...)` at `wiring.py:255` |
| Recipe seam (single call site) | `evolutionai/growth/growth_controller.py:445` -- `spec = self._recipe.next()` |
| Recipe ABC | `evolutionai/core/interfaces/lego_recipe.py:41` -- `LegoRecipe.next() -> LegoSpec`, nothing else |
| Controller already accepts the ABC | `growth_controller.py:188` -- `recipe: LegoRecipe | None` (merged at `fea681c`) |
| Default detector | `wiring.py:410-415` -- `SlopeSaturationDetector(min_history=2, window=2, slope_threshold=1.0)` |
| Detector predicate | `evolutionai/growth/saturation_detector.py:120-146` -- `abs(EMA(first-diff of last `window` evals)) < slope_threshold`, gated on `len(history) >= min_history` and `lr_stable()` |
| Base-side saturation rule | `scripts/train_base.py:161` `saturation_report(...)`; needs `tokens >= 8e9` AND `sma_improvement < 0.003` over a 2e9-token window (`evolutionai/config/base_run.py:110-113`) |
| Base rule fires 0/65 on real data | `experiments/lego_docking/2026-07-30-product-preflight/results/shadow_saturation_replay.json` |
| 10 layers = 38,448,255 params | `.../results/depth_param_ladder.json` |
| 7 grown legos = 83,247,366 params, 24 layers | `.../results/grown_param_ladder.json` (THIS run's path; the 24-layer Genesis number 81,499,815 is a different architecture) |
| All 7 legos fit 16 GB; 50,037 -> 10,157 tok/s | `.../results/p2_vram_throughput.json` |
| Birth is function-preserving | `.../results/p1_birth_gate.py` -- gate=0 byte-exact, deviation linear in gate, gate+lego both receive gradient |
| Recorder output dir is injectable | `code/recorder.py:103` -- `out_dir: Path` is a field; the `code/results/` in its docstring is only the historical default |
| GPU validation status | Strict marker registration is already present. CPU tests are not VRAM evidence. Host CUDA evidence is now available: the RTX 5060 Ti scale-4 production R7 canary passed with the dock/commit/parameter invariant, and the CUDA resume smoke passed. The 64/2 growth envelope preserves 32,768 effective tokens and stayed within VRAM. This does not prove the full 7-event/24 h run; that long run remains user-triggered after merge. |

### 2.1 Blockers verified in the tree

**A. `grow.py` CANNOT be the driver.** `scripts/grow.py:920` reads
`session.recipe._call_count` (a private attribute of
`AlternatingLegoRecipe`) to checkpoint and `:952` writes it back on resume.
`TournamentLegoRecipe` has no such attribute, and a call count cannot
reconstruct a tournament's choice anyway.

**B. `[R1-FIX-1]` The composition root HARD-WIRES the recipe.**
`wiring.py:482` does `recipe = AlternatingLegoRecipe(cycle=...)` inside
`build_graph`, and `build_graph` exposes **no** `recipe=` parameter. The
lower-level `build_growth_controller` does take `recipe=`, but its
annotation is still the concrete `AlternatingLegoRecipe | None`
(`wiring.py:566`) -- only `growth_controller.py:188` was widened to the ABC.

Revision 0 claimed "zero engine change". **That claim was wrong.** See §4.0.

**C. `[R1-FIX-2]` `train_base.main` returns only an `int`**
(`train_base.py:288`). It exposes no live network or optimiser, so there is
no in-process hand-off from the base phase to the growth phase. See §4.1.

---

## 3. Deliverable

**ONE new module** in this experiment's `code/`:

    experiments/growth_tournament/2026-07-30-live-tournament/code/run_kosu_a.py

Plus tests in a sibling `test_run_kosu_a.py`, and a `conftest.py` in the
same directory (see the GPU validation status section).

CLI surface: **`--run-dir <path>` and nothing else.** Every parameter lives
in a frozen dataclass `RUN_A_SPEC` inside the module (No Knob Creep).
Changing the run means a deliberate commit to that spec, not a flag.

The driver's entry function MUST accept the spec as an injected argument
with `RUN_A_SPEC` as its default (`def run(run_dir, *, spec=RUN_A_SPEC)`),
so tests can drive a tiny CPU-sized configuration through the SAME code
path. This is injection, not a knob: the CLI never exposes it.

Per-event records go to the experiment's **`results/`** directory (pass
`Recorder(out_dir=...)` explicitly; do NOT use its historical
`code/results/` default, which is gitignored test scratch).

---

## 4. Design decisions -- these are decided, not open

### 4.0 `[R4-FIX-2]` The permitted engine changes (THREE seams)

The composition root is exactly where a swappable policy is supposed to be
injectable (`CLAUDE.md` 3.8: "Concrete instantiation lives ONLY in
`orchestration/wiring.py`... Config is INJECTED through constructors";
"Swappable policies ... are ABCs -- INJECT to vary them"). A composition
root that hard-wires a concrete policy with no override is the defect.

Permitted, and NOTHING beyond it:

1. `wiring.py` `build_graph(...)`: add a keyword-only parameter
   `recipe: LegoRecipe | None = None`. When `None`, build
   `AlternatingLegoRecipe(cycle=growth_config.recipe_cycle)` exactly as
   today; otherwise pass the injected recipe straight through to
   `build_growth_controller`.
2. `wiring.py:566`: widen the annotation `AlternatingLegoRecipe | None` ->
   `LegoRecipe | None`.
3. `[R4-FIX-2]` `wiring.py` `build_graph(...)`: add a keyword-only
   parameter `net: MindNetwork | None = None`. When `None`, build
   `MindNetwork(...)` from `config["model"]` exactly as today; otherwise
   use the caller's network verbatim.

**Why (3) is unavoidable, measured.** `config["model"]` carries only
dim / vocab_size / max_seq_len / n_blocks / n_heads / head_dim. It cannot
express a hybrid base: `ffn_mult`, `factorized_emb_rank`, `qk_norm` and
the per-block cross-connection specs have nowhere to go. The driver built
the trained base correctly, then `build_graph` built its own and the
driver's `train_loop.net = session.net` discarded the correct one.
Measured at production scale (`RUN_A_SPEC`, CPU):

| | trained base | growth session |
|---|---|---|
| parameters | 38,448,255 | 43,815,744 |
| `ffn_mult` | 3 | 4 |
| `factorized_emb_rank` | 320 | 0 |
| `qk_norm` | True | False |
| cross connections | blocks 6-9 | none |

Kosu A would have grown a different model than it trained. The
alternative -- composing the session in experiment code via
`build_growth_controller` -- was rejected: it forces the driver to
re-instantiate seven wiring defaults (one of which writes a wiring-private
field) and to drift silently whenever an engine default changes. That is
the same failure class as the config-drift defect. The user chose the DI
seam (2026-08-01).

4. `[G8 2026-08-02]` `wiring.py` `build_graph(...)`: add a keyword-only
   parameter `evaluator: Evaluator | None = None`. When `None`, build
   `EvalDriver(seed=..., corpus=val_corpus)` exactly as today; otherwise
   use the caller's evaluator verbatim.

**Why (4) is unavoidable, measured.** `EvalDriver.evaluate` draws **four**
dev windows per call -- the count is hardcoded at `evaluator.py:88`, derived
from no spec field -- and advances its RNG on every call, so consecutive
evaluations score DIFFERENT text. Passing the real dev corpus (which the
wiring already does, and whose comment claims it solves this) is necessary
but not sufficient. Measured on the scale_5 checkpoint against the real
`data/dev.bin` (`code/calibrate_saturation.py`, CUDA, production
interpreter):

| quantity | value |
|---|---|
| raw per-window loss spread | 0.5135 |
| sigma of ONE 4-window evaluation | **0.2321** |
| paired per-window spread of a real change | 0.0083 |
| uncertainty of a change on a 320-window fixed stream | +/- 0.0005 |

Scoring the same windows is worth ~62x; averaging more windows only helps
as `1/sqrt(n)`. Three consumers read this number -- the rollback gate
(`growth_controller.py:555`), the saturation detector, and the driver's
observed predicate. Consequences, both measured against the same run
budget: no saturation threshold is expressible, because the largest real
val change inside the base budget (+0.4056) is 1.7 sigma; and the rollback
gate compares two INDEPENDENT draws (sigma_diff = 0.328), so a
function-preserving dock -- whose true change is ~0 -- is rolled back with
probability ~1/2. "Which lego survived" would have been random noise, and
that is the run's central deliverable.

The base phase already solves this with `FixedValStream` (its own module
docstring: *"a multi-day saturation decision cannot ride on a noisy,
changing eval set"*). The growth phase inherits that stream's DEFINITION
from the base checkpoint's `extra["val_stream"]`, so both phases score the
same windows and the val curve is one continuous series -- the
validation-side counterpart of inheriting `sampler_state`. The alternative
-- injecting a deterministic `val_corpus` subclass, needing no engine
change -- was rejected: it removes the noise but pins the measurement to
the 4 windows `EvalDriver` asks for, on a different ruler than the base,
so the threshold derived from the base curve would have to be re-calibrated
in the growth phase.

`[R4-FIX-2]` **Header/body reconciliation.** Revision 1's header said "the
ONE permitted engine change" while the body already listed two edits. The
count is now stated once, here, and the R10 row below is an explicit hunk
allowlist rather than a line count -- a multi-line seam plus its docstring
cannot be checked by counting.

All four edits are **behaviour-preserving**: with `recipe=None`,
`net=None` and `evaluator=None` every existing caller gets byte-identical
behaviour. Tests MUST prove that (R11 for the recipe seam, R15 for the net
seam, P7/P8/P9 for the evaluator seam). `test_tournament.py`'s T2
reconstructs `wiring.py` from the pre-build baseline by applying exactly
these replacements and requires an exact match, so any edit outside the
allowlist fails mechanically (re-verified by mutation 2026-08-02: a stray
appended line to `wiring.py` turns T2 red).

Anything else in `evolutionai/` or `scripts/` is forbidden. If you believe
another engine change is unavoidable, STOP and report why -- do not make it.

### 4.1 `[R1-FIX-2]` Base -> growth hand-off: two phases, joined by a checkpoint

There is no in-process hand-off, so do not invent one.

- **Phase 0 (base).** Call
  `train_base.main(argv=["--run-dir", str(base_dir)], spec=RUN_A_BASE_SPEC)`
  in-process. `RUN_A_BASE_SPEC` is a `BaseRunSpec` built in the experiment
  lane with the 10-layer architecture and
  `expected_param_count = 38_448_255`, so the strict guard at
  `train_base.py:333` passes. Phase 0 ends when `main` returns; the closing
  `ckpt.pt` is the hand-off artefact.
- **Phase 1 (growth).** Rebuild the network from `RUN_A_BASE_SPEC`, load the
  closing checkpoint through the existing loader
  (`evolutionai/training/checkpoint.py`), and **assert** the loaded
  parameter count equals `RUN_A_BASE_SPEC.expected_param_count` before any
  growth. Then build the growth controller via `build_graph(...,
  recipe=TournamentLegoRecipe(...))` and run the seven events.

`UNVERIFIED -- implementer must check`: the exact loader function name and
signature in `evolutionai/training/checkpoint.py`, and whether `build_graph`
can consume an already-built network or must build its own. If the latter,
report it before working around it.

### 4.2 Saturation: the backstop is the PRIMARY mechanism, and the SPEC says so

Measured: the base rule fired **0/65** on real data; the growth detector at
`slope_threshold=1.0, window=2` fires essentially always; a calibrated
`1e-3` would first fire at ~1.57B tokens -- past this run's budget.

Stated plainly: **on a Kosu A budget no calibrated natural predicate is
expected to fire; the token-interval backstop will produce most or all seven
events. A run in which all seven events are tagged `backstop` is a VALID
Kosu A outcome.**

Do NOT tune a threshold until something fires "naturally" -- that calibrates
a predicate against a budget instead of against saturation.

1. **Growth trigger (gating):** a token-interval backstop; an event fires
   every `spec.growth_interval_tokens`. Record `trigger: "backstop"`.
2. **Observed predicate (NOT gating):** at every eval, evaluate a
   budget-scaled version of the base rule and log its verdict and inputs
   (`sma_improvement`, tokens, window). If it would have fired, tag the NEXT
   event `trigger: "natural"`. It never blocks or forces anything.

Injection: the observed predicate is a `SaturationDetector` subclass built
in the experiment lane and passed to `build_graph(detector=...)`, which
already accepts an injected detector verbatim (`wiring.py:404-409` documents
exactly this use).

### 4.3 `[R1-FIX-3]` Resume: two SEPARATE mechanisms, plus a cross-check that can fail

Revision 0 conflated architecture replay with byte-exact state restore, and
invented an undefined "state hash". Corrected:

- **Architecture replay** (event log): the recorded winner `LegoSpec` for
  each completed event is replayed to rebuild the *shape* of the network.
  This is what `recipe_call_count` (`run_state.py:99`) cannot do and MUST
  NOT be read on this path.
- **Byte-exact restore** (`state_store`): weights and optimiser state are
  restored from the checkpoint, unchanged from how the engine does it today.
- **Cross-check `[R1-FIX-4]`, CORRECTED in Revision 2 `[R2-FIX-1]`:**

  Revision 1 said to compare `catalog_hash`. **That was wrong, and it was
  my error, not the implementer's.** `compute_catalog_hash()`
  (`evolutionai/model/catalog.py:57`) hashes the **axis registry and the
  engine generator version** -- global build constants. It takes no network
  and does not depend on the reconstructed model at all. A corrupted winner
  spec does not change it. As a detector of the failure this cross-check
  exists to catch, it is **inert**.

  The cross-check MUST instead be, after replaying the architecture and
  before loading the checkpoint, BOTH:

  1. **Architecture fingerprint.** `sha256` over the ordered sequence of
     `(parameter name, tuple(shape))` for every parameter of the
     reconstructed network, compared against the same fingerprint stored in
     the checkpoint when it was written. This IS derived from the
     reconstructed network, so a corrupted winner spec changes it. Define
     it once in the driver; do not reuse `catalog_hash` for this.
  2. **Parameter count vs THE CHECKPOINT'S stored count** -- not against a
     static table. Revision 1's implementation compared the live count to
     the production grown-ladder table `expected_param_count(n_done-1)`,
     which (a) hard-stops spuriously on any non-production spec, and (b)
     checks the wrong thing: it cannot detect a checkpoint that disagrees
     with the reconstruction, which is the entire point of §4.3.

  `[R4-FIX-1]` Revision 1 said "the production ladder table stays where it
  belongs: in R7". That is now WITHDRAWN. The preset ladder
  (`grown_param_ladder.json`) was measured with `AlternatingLegoRecipe`,
  whose Legos have a FIXED 2 inner layers; the tournament generates
  VARIABLE depth (an observed winner: 4 inner layers, 16,630,266 params vs
  the ladder's 6,231,681 increment). **A tournament run has no predictable
  per-event size, so no fixed table is a valid expectation anywhere in this
spec.** R7 now asserts the growth INVARIANT instead (see the GPU validation status section). The final
  size of Kosu A is an OUTPUT of the run, not an input to it.

  Mismatch is a **hard stop with a non-zero exit code** -- never a warning,
  never a silent re-grow.
- **Crash window:** if the log is ahead of the checkpoint by one event, the
  driver discards that trailing entry and re-runs that event, and logs that
  it did so.

### 4.4 `[R1-FIX-7]` WHERE the winner is logged: inside `recipe.next()`

There is no engine hook between `recipe.next()`
(`growth_controller.py:446`) and the dock (`:480`), so "write the log before
the commit" cannot be done from outside. It does not need to be: the
tournament runs *inside* `next()`, so the recipe already knows the winner
there.

Therefore `TournamentLegoRecipe.next()` MUST append the winner to the
durable event log, flush and `fsync`, and only then return the spec. This
keeps the log always at-or-ahead of the checkpoint, which is precisely the
invariant §4.3's crash-window rule depends on.

### 4.5 Tournament budget per event -- use these numbers, do not re-derive

Successive halving: **50 candidates x 50 steps -> best 10 x 125 steps ->
best 3 x 400 steps -> dock the winner.** 4,950 probe steps per event.

Ranking is **RAW DROP** (`loss_drop_vs_base_last_window`). Not
per-parameter, not `composite_scores`. Health gate first (hard elimination),
then raw drop.

### 4.55 `[R3-FIX-1]` Regression rollback STAYS ENABLED, and its outcome is DATA

User decision, 2026-07-31.

Observed on a CUDA device: `commits=0, rollbacks=1`. The tournament ran, a
winner was chosen, the winner was written to the durable event log -- and
the engine rolled the dock back. No Lego was ever docked.

Root cause, verified: the driver builds a `GrowthRunConfig` with
`regression_rollback_enabled=False` (`run_kosu_a.py:1014`), but `build_graph`
constructs its **own** `GrowthRunConfig` from the `growth_cfg` dict
(`wiring.py:462-471`) and, finding no such key, defaults it to `True`. The
driver's intent never reached the engine. That silent loss is a defect
regardless of which policy we want.

**The policy: rollback stays ENABLED.** Do not disable it, and do not
"fix" this by threading `False` through.

Rationale, from `CLAUDE.md`'s core paradigm principle: a correctly grown
model MUST improve, so a regression rollback firing is evidence that the
**growth method** is wrong -- not a reason to switch off the check. Docking
Legos that make the model worse would produce a run that answers "does the
pipeline execute end to end" while destroying its ability to answer "does
our growth method work". Seeing that weakness IS the purpose of Kosu A.

Consequences the implementation MUST honour:

1. **Every event record carries an outcome**: `outcome: "committed"` or
   `outcome: "rolled_back"`, plus the engine's rollback reason when it
   rolled back. The log write happens inside `recipe.next()` BEFORE the
   commit (§4.4), so the record MUST be updated or superseded after the
   commit/rollback resolves. A record that cannot distinguish a docked
   winner from a rolled-back one makes the collected data misleading, and
   collecting data is the entire point of this run.
2. **Counting is honest.** A rolled-back event MUST NOT be reported as a
   docked Lego anywhere -- not in the run status record, not in the event
   count, not in `findings.md`. Report committed and rolled-back counts
   separately.
3. **A run that rolls back all seven events is a VALID Kosu A outcome**
   and must complete cleanly with that recorded. It is a finding about the
   growth method, not a crash.
4. The config-plumbing defect is fixed in the direction of **making the
   driver's growth config actually reach the engine**, so no future setting
   is silently dropped. Report every field where the driver's intent and
   the wired value currently differ.

### 4.6 Frozen-base discipline must be ASSERTED, not assumed

The 16 GB fit measured in P2 depends on the split-forward being active
(`CLAUDE.md` 2.5). After **every** commit the driver asserts:

- base parameters have `requires_grad=False`,
- `TrainLoop.set_island_start_idx(...)` was called with the new island index.
- the inherited `embed`, `final_norm`, and tied `lm_head` remain frozen;
  only the newly grown Lego island and its gate/cross parameters are in the
  post-commit optimizer, matching the scale-1/5 candidate measurements.

If a wiring change silently disables the split, the run OOMs around event 5
and the whole run is lost.

### 4.7 `[R1-FIX-6]` Budget is a STOPPING RULE -- and the ceilings now add up

Revision 0's ceilings were arithmetically impossible (6 h base + 7 x 3 h =
27 h under a 24 h total). Corrected:

| parameter | value | basis |
|---|---|---|
| base layers | 10 | 38,448,255 params, measured |
| base tokens | 150,000,000 | short budget; goal is observation |
| growth events | 7 | reaches 83,247,366 params / 24 layers |
| tokens between events | 100,000,000 | |
| tournament ladder | 50x50 / 10x125 / 3x400 | 4,950 probe steps/event |
| base phase ceiling | 4 h | ~50k tok/s at 10 layers |
| per-event ceiling | 2.5 h | 7 x 2.5 = 17.5 h |
| total ceiling | 24 h | 4 + 17.5 = 21.5 h, 2.5 h slack |

On hitting any ceiling the driver stops **cleanly**: flush the event log,
write a resumable checkpoint, log which phase ran out, exit 0 with a clear
status record. A run that quietly takes 30 hours is a worse failure than one
that stops at its ceiling with a checkpoint.

---

## 5. Hard prohibitions

1. `evolutionai/` changes are limited to the three seams in §4.0. Nothing
   else. `git diff evolutionai/` at the end must show only those.
2. **No monkey-patching** of any `evolutionai` symbol. SUBCLASS or INJECT;
   the experiment is the caller.
3. No experiment-control logic, test-only config fields, or A/B flags in
   `evolutionai/` or `scripts/`.
4. No new CLI flags beyond `--run-dir`.
5. Do not start, stop, or restart any training process. The deliverable is
   code the USER triggers.
6. Do not "fix" anything in §8.

---

## 6. Mandatory tests

> **A test that cannot be made to fail by breaking what it claims to check
> is not a test.** For each test, state in a comment the exact single change
> that makes it fail.

### GPU validation status

Strict marker registration is already present. CPU tests are not VRAM evidence. Host CUDA evidence is now available: the RTX 5060 Ti scale-4 production R7 canary passed with the dock/commit/parameter invariant, and the CUDA resume smoke passed. The 64/2 growth envelope preserves 32,768 effective tokens and stayed within VRAM. This does not prove the full 7-event/24 h run; that long run remains user-triggered after merge.

`[R1-FIX-5]` The CPU suite must exercise real logic, and it can: the driver
takes an injected spec (§3), so tests build a **tiny CPU configuration**
(small dim, 2 base layers, 2 candidates x 3 probe steps, 2 events) and run
genuine end-to-end growth on CPU. Only tests that need real sizes or real
throughput carry `@pytest.mark.gpu`.

| id | claim under test | device | must fail when |
|---|---|---|---|
| R1 | Resume reconstructs the SAME architecture | CPU | corrupt one recorded winner spec -> `catalog_hash` mismatch -> hard stop, non-zero exit |
| R2 | Event log is written BEFORE the commit | CPU | simulate a crash between log-write and commit; resume must detect log-ahead-by-one, discard, re-run, and say so |
| R3 | Backstop produces the events | CPU | with a predicate that never fires, all events still occur and ALL are tagged `backstop` |
| R4 | `natural` tag is reachable | CPU | with an injected always-fire observed predicate, the next event is tagged `natural` |
| R5 | Observed predicate gates NOTHING | CPU | make the observed predicate gate growth -> R5 fails |
| R6 | Frozen-base discipline after every commit | CPU | flip one base param to `requires_grad=True` after a commit -> fails |
| R7 | `[R4-FIX-1]` The docked block IS the recorded winner | **GPU** | after a committed event assert (a) `post_count - base_count == docked_count` and (b) `docked_count == LegoBlockImpl(recorded winner_spec) + 1` (the dock's learnable gate); record a spec other than the docked winner -> fails |
| R8 | Ranking is RAW DROP, health gate first | CPU | swap in `composite_scores` -> fails |
| R9 | Wall-clock ceiling stops cleanly and resumably | CPU | set a 1-second ceiling -> run stops, checkpoint exists, resume continues |
| R10 | `[R4-FIX-2]` `evolutionai/` limited to the §4.0 edits | CPU | HUNK ALLOWLIST, not a line count: `test_tournament.py` T2 reconstructs each touched engine file from the pre-build baseline by applying exactly the §4.0 replacements and requires an exact content match; any other edit -> fails (mutation-verified) |
| R11 | `[R1-FIX-1]` `build_graph(recipe=None)` is behaviour-preserving | CPU | assert the `None` path yields an `AlternatingLegoRecipe` with the same cycle and the same first three specs as before; change the default construction -> fails |
| R15 | `[R4-FIX-2]` the `net=` seam is real and default-preserving | CPU | `build_graph(net=X).net is X` (identity); `net=None` still builds from `config["model"]`; delete the seam -> fails. NOT provable by mutating `is not None` to `or`: `MindNetwork` has no `__bool__`/`__len__`, so the two forms are identical (verified) |
| R16 | `[R4-FIX-2]` the growth session builds the TRAINED base | CPU | assert the session's net matches the trained base on param_count, `ffn_mult`, `factorized_emb_rank`, `qk_norm`, and the set of cross-connections carrying params; drop `net=net` from the driver -> fails. **Must use a spec that is non-default on all five**, and must assert that precondition itself -- `TINY_SPEC` agrees with the fallback on three of them, so a test built on it is vacuous |
| R17 | `[R4-FIX-2]` a missing base checkpoint is a hard stop | CPU | drive the PRODUCTION `_restore_base_into_session` (no `restore_base` injection) against a run dir with no checkpoint; must raise naming the path and the base phase; restore the silent `return` -> fails |
| R18 | `[R4-FIX-2]` replay reconstructs a committed event under a STRICT gate | **GPU** | commit an event, then replay it with `regression_rollback_enabled=True` and zero margins; the block count must match; leave the gate enabled during `_replay_architecture` -> fails. The GPU smoke CANNOT cover this (its pinned permissive config makes the gate inert) |

### 6.05 `[R3-FIX-1]` Both outcomes must be reachable and distinguishable

Because rollback stays enabled (§4.55), the smoke can no longer assume a
commit. Two tests, not one:

- **R13 (commit path).** Under conditions where the engine's regression
  check passes, one growth event docks: `commits == 1`, the event record
  says `outcome == "committed"`, and the per-event checkpoint exists. Must
  fail if the dock is rolled back or the record claims a commit that did
  not happen.
- **R14 (rollback path).** Under adversarial conditions that force a
  regression, the run completes cleanly, `commits == 0`, and the event
  record says `outcome == "rolled_back"` with the engine's reason. Must
  fail if a rolled-back event is counted as a docked Lego anywhere.

R14 is the one that protects the data. Write it first.

### 6.1 `[R2-FIX-2]` The base phase must be exercised somewhere

In Revision 1's implementation **every** test -- CPU and GPU alike -- passes
`base_runner=lambda: None` and `restore_base=lambda _session: None`. The
§4.1 hand-off (call `train_base.main` with an injected `BaseRunSpec`, then
load the closing checkpoint) is therefore **completely unproven**, and it
contains the two things most likely to fail on the real run: the strict
`expected_param_count` guard at `train_base.py:333`, and the checkpoint
loader.

Add **R12**: a test that runs the REAL base phase with a tiny injected
`BaseRunSpec` (a handful of steps -- this does not need 38M parameters or
150M tokens), then loads the closing checkpoint through the real
`restore_base` path and asserts the loaded parameter count equals the tiny
spec's `expected_param_count`. Must fail when: the injected spec's
`expected_param_count` is perturbed by one, or the loader is bypassed.

Plus a **GPU smoke run** (requester will execute): a tiny-budget run that
completes **at least one growth event end to end** -- tournament runs,
winner docks, event record lands in `results/`. "The code was written" does
not close this step; a real event must have happened.

---

## 7. Acceptance

- R1-R11 green; the CPU subset (`-m "not gpu"`) green in a CUDA-less
  sandbox and demonstrably exercising real growth, not stubs.
- GPU smoke run: >= 1 real growth event, record on disk, resume from its
  checkpoint reproduces the same architecture (`catalog_hash` + param
  count).
- `git diff evolutionai/` shows ONLY the three §4.0 seams.
- `results/` contains, per event: the full candidate list with specs and
  probe outcomes, the health-gate verdicts, the ranking, the winner, the
  trigger tag, and the observed predicate's inputs and verdict.
- A `findings.md` stub exists describing what the run will record.

---

## 8. Out of scope -- do not touch

`cold`/`dev` lego presets still using `mamba`+`rope`; `micro_batch` spec
drift; `min_tokens_before_freeze = 8e9`; the 4-kind block cycle;
`check_naming` being red on Turkish docs; `experiments/README.md` index row.
All parked deliberately. Report if one blocks you; do not fix it.
