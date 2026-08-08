# Faz 10 -- falsifiable paradigm campaign (EXECUTABLE SPEC, 2026-06-29)

> **For the implementing agent:** you have NO prior conversation context;
> everything you need is below by file path + line. The Faz-10 growth
> ENGINE is already built and tested on toy data (4-agent inventory). Your
> job is NOT to build engine code -- it is to build a falsifiable CAMPAIGN
> that proves or kills the paradigm: *start small, grow at plateau, win on
> the compute-vs-loss curve vs a from-scratch-big baseline.*
>
> Read these first to ground yourself:
> - `scripts/grow.py` (the grow-arm entrypoint; flags + `_build_model` at
>   lines ~333-353, model size set by module constants `BASE_DIM`,
>   `BASE_N_BLOCKS`, `BASE_N_HEADS`, `BASE_HEAD_DIM`).
> - `scripts/train.py` (the baseline-arm entrypoint; `_build_model`,
>   `--fill-vram`, `--target-vram-gb`).
> - `evolutionai/runtime/autofit.py` (`fit_batch_plan` -- VRAM fill).
> - `experiments/optimizer/2026-06-29-sf-vs-embed-direct/` (an existing
>   experiment folder -- COPY its protocol/findings/results layout).

## 0. WHY this shape (do not skip -- it is the whole point)

This repo's history killed every growth thesis the moment it was
baselined: progressive-growth NO-GO (-39%), width-growth NO-GO,
tournament noise-floor NO-GO, "plateau was actually LR." "Run growth,
watch loss drop" is invalid -- loss always drops. The deliverable is the
COMPARISON, designed to be rigorous.

**BUT read this framing correctly (see CLAUDE.md core principle).** Added
capacity = added ability; a function-preserving grow step makes the model
provably no-worse, so **correct growth MUST improve -- non-improvement is
impossible under a correct method.** Therefore the prior NO-GOs were NOT
"growth can't work" verdicts -- they were symptoms of a WRONG growth
method (bad init, capacity bottleneck, wasted-compute backward, unfair
baseline). The job of this campaign is to **find/validate the RIGHT growth
method**, not to re-test whether growth can help. So: a Pareto FAIL is a
signal to DIAGNOSE AND FIX THE METHOD (§2.5), never a NO-GO on the
paradigm. The rigor (matched baseline, etc.) exists to make the diagnosis
trustworthy, not to "kill" growth.

**Keep this falsifiable (do NOT let "fix the method forever" become
unfalsifiable).** Split the principle into its two claims:
- **Claim A -- "grown >= its pre-grow self":** this is a CORRECTNESS
  INVARIANT, and it is already MECHANICALLY ENFORCED by the engine's
  rollback-on-regression (a round that regresses is reverted, so the grow
  curve cannot go UP). So "must improve" is operationalized as the
  rollback guard, not faith. Under rollback the failure mode is not
  regression -- it is STALL (every grow attempt rejected), which is
  exactly the Stage-1 "does val-loss improve under island-only" signal.
- **Claim B -- "grown beats from-scratch-big on the compute curve":** this
  IS falsifiable and has failed before. **The unit of test is ONE
  PRE-REGISTERED METHOD, not "growth in general."** A method that passes
  §2.5 correctness + Claim-A + a fair baseline and STILL loses the FLOPs
  curve is a REAL falsification OF THAT METHOD -- report it as such.
  Trying a structurally different recipe is a NEW pre-registered
  experiment, NOT an infinite re-roll of the same one. That bound is the
  stopping rule that keeps this honest.

## 1. Success metric (FIXED by the user: Pareto) -- X-AXIS = COMPUTE, not tokens

Growth is a **compute-efficiency** play, not a data-efficiency one (the
user's words: "gain speed"). The grow arm is SMALL early (6 layers), so at
matched *tokens* it has less capacity and shows higher loss -- a tokens
axis would FALSELY kill growth for the exact reason it is supposed to win
(it reaches a given loss having spent far fewer FLOPs: smaller early model
+ island-only backward). Tokens-axis and compute-axis can give OPPOSITE
verdicts -- so the verdict axis MUST be compute.

- **PRIMARY x-axis = cumulative training FLOPs** (deterministic; the
  harness computes it per round from `active_layers x tokens x
  backward_factor`, where `backward_factor` reflects that a frozen-base
  step only backprops the trainable island -- see §2.5). The grown model
  must **Pareto-dominate** from-scratch-big on `(cumulative_FLOPs,
  val_loss)`: never worse at matched FLOPs, AND reaches each target loss
  with fewer FLOPs (the speedup).
- **SECONDARY = wall-clock** (sanity; should track FLOPs).
- **Tokens = a data-efficiency READOUT only, NOT the verdict.**

This makes §2.5's efficient-backward VERDICT-CRITICAL (it changes the
FLOPs axis); on a tokens axis it would have been moot.

## 2. THREE NON-NEGOTIABLES (bake into the harness; a run missing any is invalid)

1. **Baseline = FROM-SCRATCH at the grown END-state's EXACT params (P) +
   tokens (T)** -- the concrete endpoint protocol is §2.6. (Grow-vs-fixed-
   small is trivial; grow-vs-from-scratch-at-(P,T) is the claim. Ref
   arXiv 2511.04981.)
2. **LR-confound control.** This project's #1 repeated false positive is
   "plateau improvement was really the LR SCHEDULE." The campaign optimizer
   is **sf_normuon (schedule-free, constant eta)** -- which REMOVES the
   schedule entirely, so there is no warmup/decay kick to confound the
   grow-vs-baseline result. This is why sf_normuon is the RIGHT optimizer
   for the paradigm test, not just the user's goal. Both arms use the
   IDENTICAL constant eta (held fixed, no per-arm tuning); the optimizer is
   a CONTROLLED variable (same in grow + baseline), so it cancels out of
   the comparison. Pre-register the single eta value.
3. **Pre-registration** of every knob in §6 BEFORE the conclusive run,
   in `protocol.md`.

## 2.5 GROWTH-METHOD CORRECTNESS (prerequisites -- a wrong method gives a false NO-GO)

Per the core principle, the campaign is invalid if the growth METHOD is
implemented wrong. Two correctness requirements, both gating the campaign:

- **Efficient frozen-base backward (REQUIRED for a fair compute test).**
  Today the engine freezes the base only by EXCLUDING it from the
  optimizer (`growth_controller.py` island-only `new_params=`); the base
  params still have `requires_grad=True`, so backward STILL flows through
  the whole base -- wasted compute + grad buffers + activation graph. That
  HIDES growth's compute advantage and would lose the Pareto test for an
  implementation reason. Fix (part of "growing correctly"): set
  `requires_grad=False` on frozen-base params AND detach / `no_grad` the
  frozen-base sub-forward so autograd does not build its graph -> backward
  traverses ONLY the new trainable blocks. Requires grow-by-TOP-stacking
  (new blocks downstream of the entire frozen base) for the cut to be
  clean. Verify the saving empirically (per-step VRAM + wall-time + FLOP
  drop vs full-model backward) before trusting any Pareto number.
  **This is autograd-path surgery -- guard it:** (i) it MUST preserve the
  existing byte-exact invariants -- run `tests/integration/training/
  test_island_seam.py` + the byte-exact resume test + the dock identity-
  check AFTER the change and confirm all still pass; (ii) confirm the
  network `forward` can actually be SPLIT at the frozen/trainable boundary
  (a monolithic forward cannot be half-wrapped in `no_grad` -- you may
  need to run the frozen base, detach its output, then run the trainable
  blocks); (iii) confirm the Lego dock genuinely TOP-stacks and its
  gate/residual does NOT route frozen-base output back THROUGH the
  trainable block in a way that defeats the detach. Do NOT assume -- read
  the dock + verify.
- **The growth RECIPE must be specified + justified in protocol.md, NOT
  improvised.** Pin: (i) what grows (Lego block type per round -- the
  AlternatingLegoRecipe cold/warm cycle), (ii) WHERE (top-stack, so the
  efficient-backward cut holds), (iii) params added per round + the
  end-state param count (= the from-scratch-big baseline size), (iv)
  function-preserving init (new block starts at identity/zero -- the dock
  identity-check at `growth_controller._identity_check` MUST pass byte-
  exact), (v) integration ramp (mask_ramp). A wrong recipe (non-function-
  preserving, capacity-bottlenecked, mis-placed) makes a FAIL meaningless
  -- so the recipe is pre-registered and its function-preservation is
  asserted by the existing identity-check before any round counts.

## 2.6 THE FAIR-COMPARISON PROTOCOL (concrete -- this is the experiment)

> **SCALE CONFIRMED by the user (2026-06-30): dim320, grow 4->6 layers
> (~15M -> ~18M), stop at the 3rd-Lego signal.** This is LOCKED; the
> coding agent builds to it.

The baseline is defined by the user's endpoint protocol (supersedes the
abstract "matched-compute" wording in non-negotiable #1): match on FINAL
PARAMS + TOKENS, compare QUALITY there and SPEED to get there.

**Both arms, identical conditions:** sf_normuon (schedule-free, constant
eta = 0.01 from the dim320 A/B), bf16, dim 320 / head_dim 64 / 5 heads /
ffn x4 / vocab 26112 / seq_len 2048, autofit VRAM-fill to 14 GB,
STATIONARY archive corpus, fixed seed/CRN, same val set.

**Grow arm:** start dim320 / **4 layers** (~15M params). Lego = 1
transformer block (AlternatingLegoRecipe). Efficient frozen-base backward
ON (§2.5). Train; dock 1 Lego per saturation signal (4->5->6). **STOP at
the 3rd-Lego signal** (2 Legos docked + trained). Record at stop: **P**
(exact param count, from the end-state ArchitectureRecord), **T** (tokens
consumed), wall-clock, cumulative FLOPs, AND the full per-step
FLOPs-vs-val-loss curve.

**Baseline arm:** build the grow arm's ACTUAL end-state ArchitectureRecord
(same blocks/gates/dock -> EXACT same P -- not a hand-built "6-layer
model"), random init, all-trainable. Train on EXACTLY T tokens,
sf_normuon. Record wall-clock, FLOPs, and its full FLOPs-vs-loss curve.

**Two metrics:**
1. **QUALITY** = val-loss(grow @ stop) vs val-loss(dense @ T), at matched
   (P, T). Bar: grow >= dense OR only very slightly below.
2. **SPEED** = wall-clock + cumulative FLOPs, grow vs dense. Expect grow
   much faster (small-early-model + island-only backward).

**Five guards (advisor) -- bake into protocol.md:**
1. **Log the full FLOPs-vs-loss CURVE for BOTH arms, not just the
   endpoint.** If quality is NOT a tie, one point cannot separate "faster
   but worse" from "compute-efficient" -- the curves read speedup-at-equal-
   quality. Nearly free (telemetry already streams). This is the verdict's
   safety net.
2. **Parity on quality is a PASS, not a failure -- and do NOT over-read
   it.** This scale is EMBEDDING-DOMINATED (~46% of P is the shared,
   ungrown embedding; the 2-block growth lever is ~18% of params), so the
   quality gap is small BY CONSTRUCTION and a near-tie is EXPECTED. This is
   the exact 14M/26k-vocab embedding-dominance regime where prior growth
   NO-GOs died. **The QUALITY axis is underpowered here; the SPEED axis is
   the real signal.** A decisive quality test needs a less embedding-heavy
   regime (a later, bigger/lower-vocab instance) -- pin that as future
   work, do not conclude quality from this scale.
3. **Verify T is big enough that dense-at-T is non-trivially trained.**
   Small models plateau fast, so the 3rd-Lego signal may fire at a small
   T; if dense-at-T is still in the steep early loss drop, "parity" is
   meaningless. Sanity-check dense val-loss at T is well past the initial
   descent (else extend the grow arm before the comparison counts).
4. **Dense = the grow arm's literal end-state ArchitectureRecord** (exact P),
   enforced by the harness, not a hand-specified shape.
5. **Verify the DENSE arm is stable at eta = 0.01 in Stage 1** (it is a
   different size than the A/B-tuned grow arm; sf_normuon is LR-robust but
   confirm, do not assume).

**Speed-win caveat:** the speed advantage has TWO sources -- small-early-
model (robust, needs no §2.5) and island-only backward (needs §2.5).
Check the warm-vs-grow token split: if most tokens are spent in the
full-backward WARM phase, §2.5's saving is smaller than the headline.

## 3. CRITICAL PATH (build in this order; each stage GATES the next)

### Stage P -- PREREQUISITE: make sf_normuon work + stable in-loop  [build this FIRST]

sf_normuon is the campaign optimizer (it won the dim320 A/B AND its
constant-eta removes the LR-schedule confound -- see non-negotiable #2).
It is currently BROKEN in the production training loop; fix it (small,
surgical -- this IS the project's schedule-free goal):

- **Wire the eval/train-point swap** in `TrainLoopImpl._effective_step`
  (`evolutionai/training/loop.py`): call `optimizer.eval_point()` BEFORE
  the forward and `optimizer.train_point()` AFTER `optimizer.step()`,
  guarded by `hasattr(optimizer, "eval_point")` so other optimizers are
  unaffected. (The methods exist at
  `evolutionai/training/optimizer/sf_normuon.py:154-189`; today only the
  standalone A/B runner calls them, so in-loop the averaged iterate X is
  never exposed to forward -> averaging defeated.)
- **Stop the LR-clobber for schedule-free.** `loop.py` lines 393-394
  (segment start) + 426-427 (per step) overwrite every param_group `lr`
  from a schedule. Make this skip when there is no schedule / the
  optimizer is schedule-free (constant eta must stay put). Simplest: only
  clobber when a `schedule` is actually present; sf_normuon runs with no
  schedule.
- **Wire sf_normuon into the composition root** so grow.py/train.py can
  select it end-to-end: add `SFNorMuonFactory` to
  `evolutionai/orchestration/wiring.py` and make `--optimizer sf_normuon`
  reach `build_train_loop` / `build_graph` with NO schedule.

**Validate (GATE):** train sf_normuon in-loop for ~20 min at dim320,
autofit-filled, and confirm (a) it trains stably (loss decreases, no NaN/
divergence), (b) the in-loop averaged-iterate behavior matches the A/B
runner's (a quick parity check: same seed + few steps -> comparable
val-loss trajectory). If it does not train stably in-loop, STOP and fix
before any campaign -- this is the one risk of using a freshly-wired
optimizer. Keep the existing 66 integration tests + naming gate green.

### Stage 0 -- harness + pre-registration  [after Stage P]

Create `experiments/growth_paradigm/2026-06-29-pareto/{protocol.md,
code/, results/}` (mirror an existing experiment folder's layout).

**0a. Add model-size CLI flags** to BOTH entrypoints so the campaign pins
the dims (today they are module constants):
- `scripts/grow.py`: add `--dim` (default = current `BASE_DIM`) and
  `--layers` (default = current `BASE_N_BLOCKS`); thread into
  `_build_model` (lines ~333-353). Mirror the head pattern in
  `experiments/optimizer/2026-06-28-optimizer-ab/code/run_optimizer_ab.py`
  `_build_base_model`. **Head-count note:** `head_dim=64, n_heads=dim//64`
  gives n_heads=5 for dim320 (odd -> slightly worse tensor-core/SDPA
  alignment; not a blocker -- the dim320 A/B ran 5 heads fine). Keep
  n_heads=5 so the campaign base MATCHES the dim320 A/B shape (clean
  reconcile), OR if you prefer an even head count, use dim384 (6 heads @
  head_dim 64 -- the real 33M base) and accept the campaign base differs
  from the A/B. Pin the choice in protocol.md.
- `scripts/train.py`: same `--dim`/`--layers` flags into its
  `_build_model`.
- Add/extend unit tests so the existing defaults are unchanged (no
  regression) -- run `python scripts/check_naming.py` and the existing
  `tests/integration/test_grow_script.py` + `test_train_script.py`.

**0b. Build the curve harness** `code/run_pareto.py`:
- Runs the GROW arm: `scripts/grow.py --dim 320 --layers <START> --rounds
  <R> --warm-steps <W> --grow-steps <G> --optimizer sf_normuon
  --data <DATA> --dev <DEV> --batch-size <B>
  --target-vram-gb 14.0 --telemetry-jsonl <PATH>` (see §6 for values;
  sf_normuon = schedule-free, no Wsd, fixed only after Stage P).
  **Telemetry channel (do NOT parse stdout).** Add a `--telemetry-jsonl
  <PATH>` flag to `grow.py`/`train.py` that makes `_emit_progress` ALSO
  append each event as one JSON object per line to that file (line-
  buffered, flush per line). The harness READS that JSONL file, not the
  subprocess stdout -- stdout is polluted by PyTorch/CUDA warnings and can
  deadlock the pipe buffer on long runs (BrokenPipeError). Build the
  PRIMARY `(cumulative_FLOPs, val_loss)` series from the JSONL events.
  Per-step FLOPs ~= `tokens_this_step x params_active x (1 fwd + bwd_factor)`
  where `bwd_factor = 2` for fully-trained steps but only counts the
  TRAINABLE (island) params' backward on frozen-base steps (§2.5) -- the
  grow arm emits, per round, its active-layer count + trainable-param
  count so the harness can weight backward correctly. Also record
  cumulative_tokens (data-efficiency readout) and wall-clock (from event
  timestamps) as SECONDARY series. (If exact FLOP accounting is fiddly, a
  defensible proxy = `active_layers x tokens` for forward + the trainable
  fraction for backward; pin the formula in protocol.md.)
- Runs the BASELINE arm: `scripts/train.py --dim 320 --layers <END>
  --steps <S> --optimizer sf_normuon --fill-vram --target-vram-gb 14.0
  --data ... --dev ... --telemetry-jsonl <PATH>` with the SAME constant
  eta (non-negotiable #2),
  same seed/CRN. (Both arms = sf_normuon, no schedule -> the optimizer is
  a controlled variable.)
- Emits `results/grow_curve.csv`, `results/baseline_curve.csv` (each with
  cumulative_FLOPs, cumulative_tokens, wall_clock, val_loss), and a
  `results/pareto_verdict.json` with: per-target-loss FLOP-speedup,
  whether grow is never-worse-at-matched-FLOPs, the tokens readout, and a
  PASS/FAIL on the pre-registered go/no-go (§6, evaluated on the FLOPs
  axis).
- Reproducibility: on first run the harness writes the autofit-chosen
  batch plan to a STRUCTURED `results/batch_plan.json` (NOT free-form
  markdown -- regex-editing protocol.md is corruption-prone). Later runs
  read `batch_plan.json` and do NOT re-probe (autofit reads live VRAM ->
  non-reproducible otherwise -- see `runtime/autofit.py` header).
  protocol.md just references the json path.

**Acceptance (Stage 0):** harness runs both arms on a TINY budget (e.g.
`--layers 4`, `--rounds 1`, `--warm-steps 20`, `--grow-steps 10`, a few
hundred steps baseline) end-to-end, produces all 3 result files, and the
verdict logic is unit-tested on synthetic curves. No GPU-hours yet.

### Stage 1 -- stability check (~20 min)  [GATE for Stage 2]

The toy tests use 1 warm step; nothing covers real step counts. Run the
GROW arm alone (sf_normuon, post Stage P) at dim320, `--warm-steps 2000
--grow-steps 1000 --rounds 5`, autofit-filled. **Pass = (i) survives 5 rounds with NO divergence /
NaN / OOM; (ii) byte-exact resume works mid-campaign** (kill after round
2, `--resume`, confirm it continues); **(iii) per-round val-loss actually
IMPROVES across the island-only grow rounds.** (iii) is the frozen-base
capacity-bottleneck check (§5.2b): if val-loss STALLS once the base is
frozen and only islands train, the regime is the problem -- escalate to
thaw (`freeze_controller.step()`) or full-model-after-dock + the coupled
consolidation, BEFORE spending Stage-2 hours. If it diverges, FIX THAT
FIRST. Record per-round val-loss in `results/`.

### Stage 2 -- medium shakedown = THE PARADIGM GATE (hours)  [GATE for Stage 3]

Run the FULL harness (both arms, §6 medium values) at dim320,
autofit-filled to 14 GB. This single run answers:
(a) engine survives a real multi-round campaign + mid-campaign resume;
(b) does grow Pareto-dominate from-scratch-big?
The 4th-agent "untested" items -- real-CUDA reprobe end-to-end,
variable-loss CRN determinism, accum reconfiguration -- are EXERCISED
HERE; do NOT write more toy unit tests for them.
Write `findings.md` (mirror the dim320 A/B findings layout):
curve + speedup + PASS/FAIL vs the pre-registered threshold.
**Multi-day (Stage 3) is GATED on a PASS here.** A FAIL is NOT a paradigm
NO-GO (correct growth must improve -- see §0 + CLAUDE.md). It is a signal
that the METHOD is wrong; diagnose in this order and FIX, then re-run:
(1) is backward actually pruned to the island (§2.5 efficient-backward), so
the compute axis is fair? (2) is the recipe function-preserving + capacity-
additive (§2.5), or is a frozen-base capacity bottleneck starving the
islands (Stage-1 signal iii)? (3) is the baseline matched fairly? Only
after the method is verified correct does a persistent FAIL become a real
finding about THIS method's compute-competitiveness -- still "improve the
method," never "growth can't work."

### Stage 3 -- multi-day campaign (ONLY if Stage 2 passes)

Same design, scaled budget (§6 large values). This is the true Faz-10
deliverable: "engine green != paradigm proven."

## 4. WHAT THE CAMPAIGN USES (already built -- DO NOT rebuild)

Growth controller core (dock->identity-check->integrate->evaluate->
rollback) `evolutionai/growth/growth_controller.py`; SlopeSaturation
Detector `evolutionai/growth/saturation_detector.py`; byte-exact
snapshot/rollback `evolutionai/growth/snapshot.py`; AlternatingLegoRecipe
`evolutionai/growth/lego_recipe.py`; production wiring
`evolutionai/orchestration/wiring.py` (`build_graph`); post-commit reprobe
+ `apply_batch_plan` in `scripts/grow.py`; byte-exact resume
`evolutionai/orchestration/run_state.py`; VRAM fill
`evolutionai/runtime/autofit.py`. **Optimizer = sf_normuon** (the
schedule-free winner of the dim320 A/B; made in-loop-correct in Stage P).
66 integration tests already green -- keep them green.

## 5. OFF THE CRITICAL PATH -- DO NOT do these for the campaign

These do NOT gate paradigm validation. Each is a CONSCIOUS deferral, not
a bug to fix now. Listed with exact locations so a LATER task can pick
them up; touching them now = scope creep, do not.

1. **(MOVED to the critical path -- Stage P.)** sf_normuon IS the campaign
   optimizer. Its in-loop fix (eval/train-point wiring + LR-clobber skip +
   composition-root wiring) is a PREREQUISITE, not a deferral -- see
   Stage P. The one thing still off-path: re-running the optimizer A/B
   ladder vs SCHEDULED-embedding-aware. That "which optimizer is best"
   question is SEPARATE from the paradigm test (which holds the optimizer
   fixed across both arms), so do NOT re-open it here.
2. **Freeze/thaw/consolidation is wired-but-INERT** -- `freeze_controller.
   step()` never called (only `refresh_frozen()` at
   `growth_controller.py` ~525-526); consolidation sampler has no
   consumer; after each dock the optimizer is rebuilt ISLAND-ONLY
   (`growth_controller.py:64-68,392-395`) so the base is **frozen FOREVER**
   (thaw never fires). First campaign = grow+integrate+rollback ONLY. Two
   conscious decisions -- do NOT silently inherit them:
   - **(a) Forgetting is NOT the risk here, because the data is
     STATIONARY.** Verified: `MemmapCorpus.random_batch` samples one
     corpus i.i.d.; the grow loop does NO per-round data slicing. A frozen
     base cannot drift, and with no per-round distribution shift the
     classic forgetting mechanism is structurally absent -- so
     consolidation would just replay near-duplicate data (overhead, not
     insurance). **KEEP campaign 1 on a STATIONARY corpus** to keep this
     true; do NOT use round-based/sliced data.
   - **(b) The real risk is the FROZEN-BASE CAPACITY BOTTLENECK:**
     island-only blocks may be unable to lower val-loss because they
     cannot reshape the frozen base. **Consolidation does NOT fix this --
     only thaw or full-model training does.** Stage-1 signal to watch =
     "does per-round val-loss actually IMPROVE under island-only
     stacking?", NOT "forgetting." If it STALLS, the fix is the REGIME
     (wire `freeze_controller.step()` thaw, or train full-model after
     dock); thaw+consolidation are ONE coupled cycle -- wire them
     TOGETHER, never consolidation alone.
   - **Master-plan deviation (conscious):** freeze-forever contradicts the
     master plan ("sonsuza-dondur varsayilani YOK; periyodik
     unfreeze+consolidate canli"). Campaign 1 ships freeze-forever ON
     PURPOSE as the simplest isolating experiment; record in protocol.md.
3. **Dead/stub cleanup (optional separate commit, not on path):** delete
   `evolutionai/evolution/detector/plateau.py` + `extrapolation.py`
   (Phase-0 `NotImplementedError` stubs, superseded by SlopeSaturation
   Detector -- grep for imports first, expect none). Leave
   `growth/watchdog.py` + `growth/lineage.py` stubs untouched (not
   needed). Rename tournament-era naming (`core/types/progress.py`
   `RunState.current_tournament_id`; `core/types/records.py` `VerdictKind`
   / `Verdict` / `FireDecision` / `ProbeResult` docstrings;
   `config/growth.py` `mutation_budget_per_tournament`,
   `tournament_interval_steps`) -- cosmetic only.

## 6. PRE-REGISTRATION KNOBS -- pin these in protocol.md (suggested starting values)

| Knob | Suggested | Note |
|---|---|---|
| Model width | dim 320 | production scale; the dim128 toy MISPREDICTS (see the optimizer A/B) |
| Grow START depth | **4 blocks** | grow arm `--layers 4` (§2.6); ~15M params |
| Grow END / baseline | **6 blocks** = grow arm's literal end-state ArchitectureRecord, exact P ~18M | STOP at the 3rd-Lego signal (2 Legos docked) |
| Lego | 1 transformer block per saturation signal | trajectory 4->5->6 |
| Grow trajectory | depth, TOP-stacked Lego blocks | depth_add/dup >> ffn-widen here; top-stack makes the efficient-backward cut clean (§2.5) |
| Frozen-base backward | requires_grad=False + detach/no_grad (§2.5) | REQUIRED for a fair compute axis; verify VRAM+time+FLOP drop |
| warm-steps / grow-steps (Stage 2) | 2000 / 1000 | real counts; check warm/grow token split (§2.6 caveat) |
| Baseline arm | dense P-param model on EXACTLY T tokens | T = grow arm's tokens at the stop (§2.6) |
| Optimizer | **sf_normuon** (BOTH arms) | dim320-A/B winner + removes LR-schedule confound; needs Stage P fix first |
| LR | constant eta, NO schedule, IDENTICAL both arms | schedule-free -> no warmup/decay confound (non-negotiable #2) |
| Batch | autofit `--fill-vram --target-vram-gb 14.0` | pin the chosen plan |
| Precision | bf16 (production) | `EVOL_AMP_DTYPE=bf16` |
| Data | the real corpus, STATIONARY (`random_batch`, NO round slicing) | keeps frozen-base forgetting structurally absent (§5.2a) |
| Target-loss checkpoints | 3-4 val-loss levels, incl. a near-PLATEAU hardest level | speedup readout |
| Verdict x-axis | cumulative training FLOPs (primary), wall-clock (secondary) | tokens = data-efficiency readout only, NOT the verdict (§1) |
| GO/NO-GO | grow Pareto-dominates on FLOPs AND >= 15% FLOP-speedup to the near-PLATEAU target loss | NOT the first/easy target -- early speedup does not predict plateau-region dominance. Pin the 15%. |
| Seed/CRN | fixed, identical both arms | |

## 7. NON-GOALS

- Building engine FEATURES beyond the two correctness prerequisites
  (Stage P sf_normuon wiring + §2.5 efficient frozen-base backward). The
  rest of the engine is built.
- freeze-consolidation / watchdog / naming on the campaign path. (sf_normuon
  IS on the path -- Stage P -- it is the campaign optimizer.)
- More toy unit tests for items Stage 2 exercises live.
- Calling "Faz 10 done" on a green engine without the baselined Pareto win.

## 8. ACCEPTANCE (whole plan)

- Stage 0 harness runs both arms tiny + verdict unit-tested.
- Stage 1 stability check: 5 rounds survive + mid-campaign resume byte-exact.
- Stage 2: `findings.md` with the curve + a PASS/FAIL vs the pinned
  threshold. PASS -> proceed to Stage 3; FAIL -> recorded as a real
  paradigm result.
- Existing 66 integration tests + naming gate stay green throughout.
