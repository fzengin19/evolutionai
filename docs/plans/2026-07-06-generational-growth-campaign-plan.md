# Generational growth campaign -- plan (2026-07-06)

> **Immediate next action: NONE of this runs yet.** Everything here is gated on
> the base being SATURATED (>=8B tokens / val flat over a real window). The base
> is at ~4.8B and val is still (barely) declining, so the only action right now
> is to let training continue toward the gate. This plan is machinery built
> AHEAD of that moment; it is walked slowly, generation by generation, once the
> gate opens.

**One-line.** Grow the base generation-by-generation; at each generation run the
probe cascade to collect labeled data and train a learned growth-REJECTION
surrogate that transfers ACROSS generations; and explore not just WHICH lego to
add but HOW MUCH to freeze (frozen-base vs a rolling trainable window). The
harness (M1-M7, all GREEN) is built NOW; the real campaign is long-horizon and
gated -- it needs MANY trials across MANY generations before the surrogate earns
its keep, and it starts only when the base is saturated.

Reference: the probe/rejection harness is
`experiments/growth_surrogate/2026-07-06-probe-discrimination/`
(protocol + M1-M7 code). This plan is the CAMPAIGN roadmap that drives it over
many generations.

**Harness is version-PINNED.** "M1-M7 GREEN" is not a standing fact -- it is
true at a specific commit. Each campaign run records the harness `git_sha`
(already in the sample schema) and every generation's samples carry it, so which
M-code produced a datum is never ambiguous. A harness change re-runs the M1-M7
acceptances and bumps the recorded sha; samples from different harness shas are
NOT pooled without re-validation.

---

## 1. Two orthogonal axes the campaign searches

Growth is not one choice but two independent ones:

**Axis A -- lego TYPE (what block to add).** `LegoSpec.layers` axis choices
(attention in {softmax, sparse, mamba2, differential, ...} x ffn x cross x
hyper_ports x depth x gate). This is the M2 catalog.

**Axis B -- freeze POLICY (how much of the stack stays trainable).** NEW.
- `freeze_below_all` -- the current default (CLAUDE.md section 2.5): everything
  below the newest block is frozen; backward stops at the frozen base (cheapest;
  the split-forward saving).
- `rolling_window_k{K}` -- keep the newest block PLUS the K-1 blocks below it
  ("the seam") trainable; freeze deeper. K=2 is the sweet spot (co-adapt the
  join at the cost of ONE extra trainable block).

**Why Axis B exists.** CLAUDE.md's own failure list includes "freezing too much
so the new block can't reshape what it needs (a capacity bottleneck)". If a
block is frozen the moment it is committed, it can no longer adapt to what the
NEXT block needs, so the new block must carry all the adaptation and the seam
stays stiff. A rolling window lets the newest block and its neighbour reshape
jointly. The trade-off is efficiency: every extra trainable block re-adds its
backward graph + grad buffers + optimizer state, so a WIDE window converges
toward full fine-tuning and loses the cheap-growth benefit that is the whole
point of the frozen-base paradigm. Hence K is small (1-2) and is itself a
candidate to MEASURE, not a decision to guess.

The campaign's candidate space is the CROSS of the two: `(lego_type,
freeze_policy)`. The surrogate learns over this joint space.

**Axis-B verdict MUST be cost-normalized (or do not run it).** `rolling_window_k2`
trains ~2x the parameters of `freeze_below_all` for the same lego, so on a raw
paired-CRN loss comparison it wins almost TAUTOLOGICALLY (more free params ->
lower loss) -- that is "more parameters", not "co-adaptation helps", and a raw
win would defeat the frozen-base paradigm's entire reason to exist. The honest
baseline compares `rolling_window_k2` against `freeze_below_all` with a LARGER
newest block sized to the SAME budget -- isolating "re-adapt an existing block"
vs "spend the same cost on new capacity". Only the cost-normalized verdict is
reported for Axis B.

**Cost is a measured VECTOR, not "param count".** "Same param budget" is
necessary but NOT sufficient: mamba2 / softmax / sparse do not cost the same at
equal params (different FLOPs/token, different memory-traffic, different kernel
efficiency). So every candidate logs the full cost vector -- `trainable_param_count`,
measured `step_time`, `peak_vram`, `optimizer_state_bytes`, `flops_per_token`,
and `tokens_to_target_improvement` (how many tokens to reach a fixed val delta) --
and the winner metric is **val-improvement per unit cost**, where "cost" is
chosen per what actually binds at the target scale (compute-bound -> FLOPs or
tokens-to-improvement; memory-bound -> peak_vram + optimizer_state_bytes). The
budget-matched baseline is built by measured cost, not nominal param count.

**Axis-B verdict is SCALE-DEPENDENT (does not transfer).** K=2 is cheap at 57M;
the frozen-base paradigm exists for the 1T-scale where even one extra trainable
block's backward may be prohibitive. So a rolling-window "win" here says nothing
about the scale where the freeze decision actually bites -- same "doesn't
transfer across scale" caveat we apply to the data.

---

## 2. Generational structure (the core of the rollout)

Let generation `g` = the base with `g` committed grown blocks.

For each generation `g`:
1. **Snapshot** the current base (generation `g`, saturated).
2. **Cascade** over the joint candidate space `(lego_type x freeze_policy)`:
   short probe -> objective loser-filter -> survivors -> longer probe ->
   paired-CRN A/B (real, not the random-token harness) -> winner.
3. **Log** every candidate as a labeled sample, stamped with the
   `base_snapshot_id` / base features of generation `g` (the schema already
   carries this).
4. **Commit** the winner via the real GrowthController -> the base becomes
   generation `g+1`.
5. **Saturate** the new island (train it under the chosen freeze policy until
   ITS contribution flattens), then go to `g+1`.

**Key transfer fact (advisor, earlier):** data probed on generation `g` does
NOT directly transfer to generation `g+1` -- the base is materially different.
So the surrogate CONDITIONS on base features (a base embedding), and the kept
dataset accumulates ACROSS generations keyed by generation id. Early on the
surrogate is per-generation-weak; it MAY, after several generations of
accumulated base-conditioned data, become cross-generation-transferable -- but
this is an UNPROVEN bonus (section 7), not a promise the campaign leans on. The
dependable value is the per-generation cascade.

---

## 3. Sequencing -- STRICTLY step by step (the user's explicit requirement)

The generations are NOT parallel and NOT skipped:

**Two DECOUPLED tracks -- do not conflate them:**
- **Growth track (gates advancing).** Advancing generation `g -> g+1` gates ONLY
  on "the cascade found a VALIDATED WINNER". It NEVER gates on predictor quality.
  A WINNER is defined by a three-part gate (not merely "beats the base"), because
  MANY candidates beat the base:
  1. **Material improvement vs the frozen base** on the real paired-CRN A/B --
     the CI on the base-vs-candidate delta must clear zero by the material margin
     (TOST-style), not just have a favourable point estimate.
  2. **Cost-normalized best among the survivors** -- ranked by improvement PER
     unit cost (section on cost below), not raw improvement (else the most
     expensive candidate always "wins").
  3. **Acceptable uncertainty** -- the winner's lead over the runner-up is itself
     CI-separated, or the two are declared a tie and the CHEAPER one is taken.
- **Predictor track (background, allowed to stay useless for several gens).** It
  ingests each generation's cascade log and matures over time. It is not a
  precondition for anything; if it never becomes useful, the campaign still
  works (the cascade alone finds winners).

Sequence:
- **Generation 0 (base only) FIRST.** On the saturated base, run the cascade;
  "gen-0 success" == the cascade produced a validated winner AND a logged
  dataset (NOT "the predictor works" -- it won't yet, by construction, section 7).
- **After a validated winner**, commit it -> generation 1 (base + 1 saturated
  block). Repeat the cascade on generation 1.
- **Then generation 2, 3, ... one at a time.** Each generation must produce a
  validated winner before the next is grown; the predictor rides along.

**A generation CAN come back NO-GO.** It is not assumed that the cascade finds a
winner every time -- a generation where NO candidate clears the three-part gate
is a real, logged outcome, not a failure to keep retrying blindly. Under the core
principle a NO-GO means the growth METHOD in play was wrong for this base, so the
escalation ladder (in order, each logged) is: (a) train the current base longer
(maybe it was not as saturated as thought); (b) EXPAND the candidate catalog
(new lego types, a wider freeze-policy K, hyper-coupling); (c) change init /
integration (function-preserving variant, ramp, muP-style scaling); (d) revisit
the optimizer / LR for the island; (e) only if all exhaust, HALT growth and
report "no correct grow found at this base" -- which is a finding about the
method, never a conclusion that growth cannot help.

The infrastructure to do ALL of this must be READY NOW, but -- the user's
point -- **even if we wanted to, it cannot be run immediately.** It requires the
base to be saturated first, and then MANY trials per generation across MANY
generations before the surrogate is trustworthy. This is a marathon, engineered
up front, walked slowly.

---

## 4. The predictor across generations

- **Gen-0:** train the rejection predictor (see the surrogate protocol's Phase 3
  -- GBDT / tiny trajectory-encoder on rich features + focal / one-class /
  learning-curve-extrapolation) on gen-0's cascade elimination log.
- **Each later generation:** retrain (from scratch, batch mode) on the FULL
  accumulated cross-generation dataset, with the base-generation features as
  inputs so it generalises across generations (the "network embedding" that
  makes small-sample surrogates transfer).
- **Deployment gate:** the predictor only replaces the cheap cascade stage once
  it beats a baseline on the MOST RECENT generation's held-out candidates
  (time/generation-based split, never random).
- **Active learning:** once decent, it steers which `(lego_type, freeze_policy)`
  candidates to probe next (probe the uncertain ones) -> fewer probes per
  generation.

The objective loser-filter (construct/identity/gate/diverge/dead) stays
deterministic and free in EVERY generation; the predictor only ever handles the
AMBIGUOUS "looks-fine-but-loses" call.

---

## 5. Infrastructure hooks needed for the two new capabilities

These are NOTED now and built when the campaign reaches them (harness is ready;
these are additive):

**Freeze-policy hook (Axis B) -- PRECISE scope.** The dock/probe path (M3
`dock_freeze_island` / M4 `probe`) currently treats the newest block as the
island. Generalise the island to the last K blocks. To keep "K=2" from meaning
two different things in two places, the K-window is defined EXPLICITLY:
- **In-window (trainable):** for each of the last K blocks -- its block params,
  its wrapper LayerScale gate Parameter, and its companion `cross_connections`
  entry (the same set `_island_params` collects, extended to K blocks).
- **Stays in the frozen base:** `embed`, `final_norm`, any `transitions`, and all
  blocks/crosses below `len-K`. `lm_head` stays frozen but the island graph
  reaches back through it (as today). `island_start_idx = len-K` -> the split
  forward runs everything below under `no_grad`.
- **K=1 reproduces `freeze_below_all` byte-for-byte** (a required regression
  check when the hook lands).

**Optimizer state of a RE-THAWED seam block (must be specified, not defaulted).**
When K>=2 the seam block was frozen in the PREVIOUS generation, so it already has
a NorMuon / schedule-free state in the base checkpoint. Policy: **restore and
CONTINUE that state** (do NOT reset to step 0) -- a fresh optimizer state would
re-inject a warmup transient and a schedule-free X/Z reset, confounding the
"co-adaptation" measurement with an optimizer artefact. The newest block starts
fresh (island warmup, as today); the re-thawed seam continues. This asymmetry is
logged (`optimizer_state_origin` per in-window block: `fresh` vs `continued`).

`freeze_policy` (and `trainable_window_k`) become candidate fields logged in
every sample -- a first-class search axis.

**Convergence-gated freeze (not a fixed schedule).** A block is frozen when there
is no longer a marginal benefit to CONTINUING to train it -- which is NOT the
same as an ablation. Two subtly different questions:
- WRONG test (ablation): freeze-the-block-and-measure the val delta. A near-zero
  delta there means the block is USELESS (contributes nothing), not that it is
  saturated -- a load-bearing block that is done improving still shows a large
  ablation delta.
- RIGHT test (marginal-benefit-of-continuing): run two short, **equal-compute**
  paired-CRN continuations from the same point -- one with the block TRAINABLE,
  one with it FROZEN -- and compare their val trajectories. If keeping it
  trainable buys no material val improvement over freezing it (CI-separated),
  the block is READY to freeze. This measures "is further training of this block
  worth its cost", the actual freeze question.

Grad-rms is deliberately NOT used: it is not comparable across heterogeneous
block types (the X-ray finding) and measures "still-moving", not "worth
training" -- and a rolling window mixes block types by construction, so a
grad-rms gate would fire on noise. The freeze detector is injected like the
SaturationDetector, keyed on the marginal-benefit-of-continuing test.

**Generation manager.** A thin driver that owns the (snapshot -> cascade ->
commit -> saturate -> next) loop, writes each generation's verdict, and keeps the
accumulating cross-generation dataset + the per-generation predictor checkpoints.

**Sample-schema extension (on top of the surrogate protocol's schema).** For the
campaign the sample gains: `generation_id`, `parent_snapshot_id` (the base this
grew from), `freeze_policy`, `trainable_window_k`, per-in-window-block
`optimizer_state_origin` (fresh/continued); the cost vector
(`trainable_param_count`, `step_time`, `peak_vram`, `optimizer_state_bytes`,
`flops_per_token`, `tokens_to_target_improvement`, `cost_budget_id`); and the
version stamps (`saturation_rule_version`, `winner_selection_version`,
`predictor_version`, plus the harness `git_sha` already present). Without these a
cross-generation, cross-cost sample set is not comparable. M6's `validate` grows
its `REQUIRED_KEYS` to match, and the change bumps `schema_version`.

---

## 6. Guardrails (inherit the surrogate protocol; unchanged)

- Experiment-lane only; subclass/inject; no engine pollution; `experiments/` may
  import `evolutionai/`, never the reverse.
- Do NOT touch live training; GPU probes run only in user-triggered pauses.
- No KEPT data before the base is saturated (>=8B / val flat); current-base runs
  are dry-run and discarded.
- Conservative elimination (reject only objective-broken); slope is a soft
  feature; thresholds are Phase-1-calibrated OUTPUTS.
- Winner selection uses the REAL paired-CRN A/B (the random-token `run_ab_probe`
  is reworked first).
- Naming gate clean.

## 7. Honest expectation setting

- The surrogate does NOT earn its keep in generation 0 or 1 -- early generations
  are brute-force cascades whose only job is to GENERATE the dataset. The
  predictor is a long-horizon payoff that switches on once the joint space is too
  big to brute-force AND enough cross-generation labels exist.
- The freeze-policy axis (rolling window) may or may not beat `freeze_below_all`;
  that is an empirical A/B the surrogate measures, not a foregone conclusion. Its
  efficiency cost is real and must be weighed against any co-adaptation gain.
- **Cross-generation transfer is a BONUS, not the value.** Generations are
  expensive (each saturates a block), so there will only ever be a handful; a
  claim that "the predictor transfers across generations" learned from ~5
  generations is likely UNFALSIFIABLE. So the campaign's dependable value is the
  per-generation cascade + logged dataset (which finds real winners every time);
  any cross-generation predictor transfer is upside the campaign does not depend
  on. Do not over-invest in the predictor on the strength of a transfer it may
  never be possible to prove.
- This is a MANY-trial, MANY-generation campaign. The value of building it now is
  that the machinery is ready and correct BEFORE the base saturates; the walking
  is deliberately slow.

## 8. Deferred brain-organ direction: Internal Memory Cortex

There is a saved future research direction at
`docs/plans/2026-07-06-memory-cortex-deferred-plan.md`: an internal, fixed-capacity
Memory Cortex organ attached directly to selected model layers via learned
read/write gates, with addable ~5M shards and an offline dream/consolidation
phase. This is **not** part of the current 58M-base work and is not a replacement
for the generational growth campaign.

Activation is explicitly deferred until the grow-and-saturate loop, cascade, and
predictor have produced real success and the base is much stronger. At the current
scale, only tiny mechanism probes would be meaningful; quality success is not
expected. Treat Memory Cortex as a later brain-organ Lego candidate, not a near-term
base redesign.

This is an inside-out end-state-architecture direction, not a disposable external
RAG/AutoMemory bridge: the neocortex is trained first, then short-memory and
long-memory organs are attached around it, and every organ eventually follows the
same Lego growth discipline -- detect the bottleneck, add a shard, train/saturate
it, and roll forward only if it improves under cost-normalized evaluation.

---

## 9. Autonomous progressive-fidelity loop (the overnight data engine)

The user's intent: leave it running day and night -- it keeps trying candidates,
accumulating labelled data, (re)training the predictor, and using the predictor to
pre-screen the next candidates, growing the probe fidelity over time. The SHAPE is
right (progressive fidelity + continuous collection + predictor-in-loop). Two
things below correct the naive "just do 10 steps forever" version so the loop
collects SIGNAL, not noise.

**The N=10 / warmup=200 collision (why the floor N is NOT 10).** The island
optimiser uses `NEW_BLOCK_WARMUP_STEPS=200` (deliberate policy, section-5 island
seam): `eta_t = lr*min(1, t/200)`. At 10 steps the island trains at ~5% of target
LR the whole probe, so a genuinely-good block barely moves the CRN loss. This
splits cleanly:
- **Deterministic screen works at tiny N** (construct_fail instant; gate_delta
  from dock, N-independent; divergent spikes from perturbed INIT; dead_gradient in
  a few steps) -- none need the LR to have ramped.
- **Predictor grey-zone discrimination does NOT** at N=10 -- the "looks-fine-but-
  loses" signal it must learn is buried. Training a predictor on 10-step data
  teaches only "is it obviously broken", which the free deterministic flags
  already do. So 10-step rows are NOT predictor training labels.

Therefore the loop is TIERED (successive-halving), not single-N:
- **Tier 0 (N ~= 10, free):** deterministic `objective_broken` ONLY -> discard the
  obviously broken. No predictor label emitted (too noisy under warmup).
- **Tier 1 (N = the CALIBRATED separation floor, e.g. ~50):** survivors are probed;
  THIS is the first fidelity whose rows are real predictor data. The floor is an
  OUTPUT of the Phase-1b calibration already built (`calibrate_thresholds` +
  the `{50,100,200,400}` ladder), never a hand-picked 10.
- **Tier 2+ (N grows 100 -> 200 -> 400):** only for survivors the predictor is
  UNCERTAIN about (active learning), not everyone.

**Two decoupled rhythms** (do not conflate): continuous independent probing
produces DATA; the periodic three-part winner-gate (section 3) produces a COMMIT.
The loop is a data engine with an occasional commit checkpoint, not a bracket
tournament (no elimination bracket -- probes are independent, CRN-paired).

**Label source (or the predictor is ungrounded).** The predictor learns
`shallow-N features -> higher-fidelity outcome` (the winner-gate real A/B, or the
extrapolated converged delta). The fidelity ramp IS the label generator: re-probe
the SAME candidate at higher N and pair the shallow features to the deep outcome.
Ground truth = the deepest fidelity a candidate reaches (ultimately the A/B).

**CRN prefix consistency.** When a candidate is re-probed at higher N (10 -> 30 ->
...), reuse the SAME CRN seed/batches so the shallow probe is a literal PREFIX of
the deep one -- the shallow->deep mapping the predictor learns is then as clean as
possible.

**Fidelity-ramp trigger (principled vs v1 proxy).** Raise the tier's N when the
current N UNDER-DISCRIMINATES: predictor hold-out error on the grey zone stays
high, OR `calibrate_thresholds` RAISED (an axis did not separate) at this N. A raw
"every 500-600 new rows, N += 10" counter is an acceptable v1 proxy to get the
loop autonomous fast, but the discrimination signal is the real driver and should
replace the counter once the predictor exists.

**Four-axis label, not loss-only.** The outcome the predictor regresses is the
cost-NORMALISED result (loss improvement per unit of the measured cost vector:
step_time, peak_vram, param_count, optimizer_state_bytes), never raw loss. The
cost vector is already logged per sample; the label is "cost-effective winner?",
not "loss went down?".

**Autonomy engineering (must exist before unattended running).**
- Resumable: the single-writer flock jsonl append survives crashes; on restart the
  loop reads the accumulated dataset and continues (no double-counting -- a probe
  is keyed by candidate + N + crn_seed + base_snapshot + git_sha).
- `generation_id` is a predictor FEATURE; when the base grows (g -> g+1) the
  telemetry distribution shifts, so the floor N is RE-CALIBRATED per generation and
  the predictor is retrained on the full cross-generation dataset (section 4).
- A cooperative kill/pause hook (the engine's own stop_flag, section 3.9 rule) so
  the user starts/stops it -- the loop never touches training lifecycle itself.
- Disk bounds: bound the kept sample/threshold files; rotate verdicts.

### 9.1 Loss-trajectory feature schema (Tier-0 / Tier-1)

Every probe logs the RAW series AND a fixed set of trajectory summaries, so the
predictor has rich features and the feature FORMULAS can be revised later without
re-running probes. Grouped by intent (existing `metrics.py` symbols named where
they already exist; `NEW` marks telemetry/feature work the loop adds):

- **Initial shock (dock -> first steps).** `base_loss` (frozen base, static
  reference -- exists), `attached_loss` (grown CRN loss at t=0, BEFORE any island
  step -- NEW: the probe must read grown_loss ONCE right after dock, currently the
  first reading is post-step-1), `initial_loss_jump_pct = (attached_loss -
  base_loss)/base_loss` (NEW), `max_loss_spike_pct` over the probe (NEW, from the
  grown series). A function-preserving dock (gate 1e-4) makes the jump ~0; a large
  jump is the non_fp_init signature. HARD REJECT only when EXTREME (the existing
  `spike_bound` / `diverge` rule); small/medium shock is a PREDICTOR FEATURE, not
  a kill.
- **Recovery.** `loss_drop_from_attached = attached_loss - min(grown_series)`
  (NEW), `loss_drop_vs_base = base_loss - last_window_median(grown)` (relates to
  the existing `extrapolated_converged_delta`), `time_to_recover` = steps until
  grown_loss first falls at/below `attached_loss` (NEW; None if it never does
  within N).
- **Speed / acceleration.** `early_slope`, `late_slope` (the existing
  `robust_slope` already computes first-window vs last-window medians + a bootstrap
  band), `acceleration = late_slope - early_slope` (NEW). A candidate that is SLOW
  but ACCELERATING (negative-and-steepening delta slope, acceleration favourable)
  is flagged POTENTIAL -- a soft feature, NEVER an early kill (this is the
  false-negative guard, point below).
- **Safety.** `gate_delta`, `identity_pass`, `dead_gradient` flag (all exist),
  `island_grad_median` (exists as `island_grad_rms_median`), `island_grad_alive_
  ratio` = fraction of steps whose island grad was finite/non-None (NEW; 0.0 for a
  frozen/detached island, ~1.0 for a healthy one).
- **Raw series RETAINED as-is.** `crn_base_loss_series`, `crn_grown_loss_series`,
  `crn_delta_series`, `island_grad_rms_series`, `xz_rel_dist_series` -- kept
  verbatim (already logged). Summaries are DERIVED; the raw series is the source of
  truth so feature formulas can change without a re-probe.

**Reliability is tier-dependent (honest).** The shock + safety metrics are reliable
at Tier-0 (N~10) -- they need dock or a few steps, not a ramped LR. The slope /
acceleration / recovery metrics are WEAK at N=10 (first/last windows are 3-4 noisy
points under 5%-of-LR warmup) and only firm up at Tier-1+ (N>=50). So Tier-0 logs
ALL of them (raw data + safety screen) but emits NO predictor LABEL; the trajectory
features earn their weight from Tier-1 up, where the label floor is set by the
Phase-1b calibration.

**False-negative guard (explicit).** ONLY objective breakage kills at any tier:
NaN, EXTREME spike, dead gradient, gate_delta_fail (the deterministic
`objective_broken` set). A candidate whose loss merely falls slowly in the first
10-50 steps but has POSITIVE acceleration is NEVER hard-rejected -- slow-but-
accelerating is exactly the "looks-weak-but-wins-later" case the predictor exists
to protect, consistent with the core principle (a correct grow starts near-identity
and can look flat early).

### 9.2 Predictor v0 (small-data-first, grey-zone only)

- **Model:** a TABULAR small-data model (GBDT / random forest), NOT a neural net --
  the first few hundred rows overfit anything bigger. Graduates to a richer model
  (tiny trajectory-encoder) only when the cross-generation dataset is large enough
  (surrogate protocol Phase 3).
- **Inputs:** the §9.1 trajectory summaries + the candidate axes (`lego_type`,
  freeze-policy K) + generation/base features (`generation_id`, base tokens/val) +
  the 4-axis cost vector.
- **Label:** the DEEPER-fidelity outcome -- ultimately the winner-gate real A/B,
  cost-NORMALISED (not raw loss). The fidelity ramp pairs shallow features to this
  deep label (section 9's label-source rule).
- **Role:** the predictor DOES NOT pick the winner (the three-part winner-gate
  does). It only emits a grey-zone CONTINUE/ELIMINATE score for the candidates that
  already passed the free deterministic screen -- "punish losers, not reward
  winners".

**Status: DESIGN ONLY.** None of this runs until (a) the base is saturated and (b)
the Phase-1b GPU control run has CALIBRATED the separation floor. The autonomous
loop driver is the next build AFTER Phase-1b passes; it is a thin orchestrator over
the existing probe / calibrate / winner-gate machinery (no new step-loop; it DRIVES
`TrainLoop`), and it is user-triggered. The §9.1 NEW telemetry (attached_loss at
t=0, island_grad_alive_ratio, acceleration) is the small additive build that lands
with the loop driver.

## 10. Scale-profile bridge and next-roadmap notes

Forward-looking scale and organ ideas are preserved in
`docs/plans/2026-07-07-scale-profile-and-future-organ-roadmap.md`. The current
campaign should not be changed mid-run, but the next campaign build should add
scale metadata before launching another seed.

### 10.1 ScaleProfile

The campaign needs a central scale profile so base settings, random-Lego ranges,
probe ladders, and cost budgets do not drift independently.

Minimum sample fields to add before the next seed:

```text
scale_profile_id
size_scale
base_param_count_observed
lego_param_frac
mutation_scale
probe_scale
```

Near-term rule: add the fields while reproducing the current ~60M behavior
exactly. Do not use scale changes to reinterpret the active dataset. The first
benefit is comparability and predictor conditioning, not a new architecture.

The important distinction:

```text
small surrogate scale -> cheap prior / filter
real base scale       -> verification and commit gate
```

Small-scale data may later speed up exploration, but it must prove that its
top-ranked candidates beat random selection on the real base before it influences
candidate selection strongly.

### 10.2 Candidate-selection mix

Once a predictor starts steering candidates, keep exploration alive:

```text
60% predictor-ranked candidates
30% pure random candidates
10% least-seen families / combinations
```

The least-seen bucket is algorithmic coverage over attention, FFN, norm, depth,
FFN multiplier, hyper-port count, hyper-port region, and combination signatures.
It prevents an early predictor from starving rarely-seen but promising families.

### 10.3 Anchor drift vector

Add a cheap forward-only regression vector before trusting predictor-guided
selection too much. For each important domain, keep a fixed anchor sample and log:

```text
anchor_loss_before
anchor_loss_after_dock
anchor_loss_after_probe
anchor_loss_delta
anchor_logit_shift_or_kl
```

The concatenated anchor deltas become both predictor features and a penalty term
for candidates that improve the local probe while damaging old domains.

### 10.4 Candidate-immediate persistence

The first autonomous run showed that tier-buffered writes make monitoring and
crash recovery worse than necessary. Before longer unattended runs, write each
finished candidate row immediately, then update promotion fields later by
recomputing tier verdicts from disk. The data engine should never lose hours of
finished candidate work because a tier had not flushed yet.

### 10.5 Deferred candidate families

The following stay saved but out of the active path until append-Lego growth and
the predictor have produced clean wins:

Detailed A/B shapes and prioritization for deferred architecture ideas are
centralized in `docs/plans/2026-07-08-future-ab-experiment-backlog.md`.

- Net2Wider-style horizontal growth as a separate function-preserving candidate
  family.
- Adaptive exit-gate refinement: first as a fixed-gate diagnostic on the
  saturated base, then only later as true dynamic halting with a hard max-iteration
  cap and compute penalty.
- Multi-head domain auxiliaries plus learned fusion, first as diagnostics and
  only later as decoding-capable heads.
- Circadian adapter/consolidation loops.
- Internal memory organs and latent recurrent reasoning.

These ideas are not abandoned; they enter as measured candidate families or
future organ Legos after the current growth loop is trustworthy.
