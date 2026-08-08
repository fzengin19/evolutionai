# Growth-rejection surrogate — protocol (2026-07-06)

## Goal and principle

The base will saturate at its `>=8B`-token gate. Then we grow by TOP-stacking
Legos (frozen base + one trainable island block). The research question is
**which growth is the most compute-efficient / correctly-integrated** -- NOT
"does growth help": under the core principle a CORRECT grow MUST improve. So a
"loser" is a **mis-integrated** grow (bad placement, broken function-preserving
init, dead island, wasted-compute backward, capacity bottleneck). The
long-horizon goal is a surrogate that flags mis-integration EARLY ("punish the
losers"), not one that ranks winners -- because at short probe lengths the
winners are, by construction, indistinguishable (function-preserving init means
every candidate starts at the identical base loss).

**But short-probe discrimination is an UNVALIDATED assumption**, and it is the
exact place prior tournament work hit a noise floor and the prior selector had
to fall back to curve extrapolation. So this campaign is phased
**falsification-first**: prove the probe can discriminate at all before building
anything on top of it.

## Non-negotiable timing / GPU constraints

- **The base is NOT saturated yet.** At ~2.65B tokens the val slope is ~16x
  above the project's own `saturation_improvement` threshold (0.003 / 2B), and
  the spec sets `min_tokens_before_freeze = 8B`. Real data collection waits for
  the gate: **`>=8B` tokens AND val-slope `< 0.003/2B` AND a larger eval battery
  confirms the accuracy axes are truly flat (not ceiling-blind).**
- **Probes are GPU-heavy.** The harness is a STANDALONE OFFLINE script that
  loads a base snapshot via `AtomicCheckpointStore` and never hooks the live
  training loop. Probes run ONLY in a **user-triggered training pause** (the
  user starts/stops training; the harness never touches it).
- **Every run on the CURRENT 2.65B base is a DRY-RUN** (harness validation
  only). Its labels are discarded for the predictor -- data probed on the
  2.65B base does not transfer to the `8B`-gate base.

## Phase 1 -- falsification GO / NO-GO (the whole ballgame; cheap; current base, dry-run)

**Question: can a short probe cleanly separate objective-bad grows from
reasonable ones, and at what step count?**

The candidate set MUST include deliberate **known-bad controls** (positive
controls) next to known-reasonable Legos -- without them the filter cannot be
validated:
- reasonable: `warm` (softmax top-stack), `cold` (mamba2 top-stack) [presets].
- known-bad controls: (a) a block whose init SKIPS function-preservation (so it
  perturbs the base and fails the identity check); (b) a mis-dimensioned /
  pathological config that diverges; (c) a "dead" block that receives no
  gradient to its island.

Probe mechanics (reuse existing infra, from `code/`, subclass/inject only):
- **The probe MUST reproduce the real commit path exactly**, or it measures the
  wrong thing (a probe that trains the whole base gives a signal that does not
  transfer to a frozen-base grow). After `StateStoreImpl.capture(net, optim)`
  and docking via the SAME learnable-LayerScale gate path the live
  `GrowthControllerImpl._append_lego` uses (NOT the mask ramp), the probe MUST:
  1. `_freeze_base_params(net)` (base `requires_grad=False`),
  2. rebuild the optimizer over the **island params only** (`_island_params()`),
  3. `train_loop.set_island_start_idx(len(net.blocks)-1)` so `run_segment`
     routes through `forward_split_for_backward` (base under `no_grad`).
  Then run the probe, then `StateStoreImpl.restore(...)` byte-exact rollback.
- **Per-step telemetry (M4 shape):** `run_segment(steps=N)` returns only
  `closing_loss` + a bounded `loss_curve` -- it does NOT carry a grad series, and
  the engine's grad telemetry fires only every 100 steps via the telemetry sink
  (`records.py` `SegmentResult`; `loop.py` cadence). So the probe drives
  `run_segment(steps=1)` **N times**, reading `per_block_grad_rms(blocks)` and
  `optimizer.state_metrics()` after each single step (or injects a custom
  telemetry sink that overrides the 100-step cadence). Do not assume
  `run_segment(steps=N)` yields per-step grad data.

Decision metric (avoid apples-to-oranges):
- The reject signal is **base loss vs grown loss on the SAME CRN batch stream**,
  not "grown train `closing_loss` vs the base's fixed-val". Score each step on a
  seeded common batch (CRN) fed to BOTH the frozen base (no grow) and the grown
  net; the per-step delta is the signal. The fixed-val (`EvalDriver`) number is
  recorded SEPARATELY for reference, never used as the reject comparator.

Objective-broken rules -- deterministic, FREE, and SEPARATED BY FAILURE TYPE
(each is a distinct label; a construct-time failure is NOT probe-discrimination
evidence):
- `construct_fail`: the lego cannot even be built/docked (catalog/dim error).
- `identity_fail`: the mask=0 passthrough `_identity_check` is not byte-exact.
- `gate_delta_fail`: with the REAL learnable gate (init 1e-4, not mask=0), the
  grown net's initial output delta from the base exceeds an epsilon -- the actual
  commit-time perturbation, which the mask=0 identity check does NOT cover.
- `diverge`: grown CRN loss rises above the base CRN loss beyond a margin, or NaN.
- `dead_gradient`: the island receives ~no gradient (`per_block_grad_rms` of the
  island block ~0 while base-comparable blocks are non-zero).
- **Slope is NOT a bare reject rule.** A correct grow starts near-identity and
  can look flat or slightly positive at 50-100 steps from warmup + a 1e-4 gate +
  batch noise. Use a ROBUST slope only as a soft signal: first-window vs
  last-window median, a bootstrap confidence band, and a minimum-effect
  threshold -- never eliminate on a single non-negative slope.

**The reject thresholds are Phase-1 OUTPUTS, not hand-set constants** -- to the
extent the current control set can SEPARATE each one. `calibrate_thresholds`
(pure, in `code/metrics.py`) derives the three the controls genuinely exercise
and writes them to a versioned config keyed by `rule_threshold_version`:
- **`gate_delta_eps`** -- from the `non_fp_init` control vs the reasonable gate
  perturbation.
- **`spike_bound`** -- from the `divergent` control's transient rise vs the
  reasonable max-above-base.
- **`dead_grad_floor`** -- from the `dead_island` control's island grad vs the
  reasonable island grad.
Each is the geometric midpoint of the gap; if a control does NOT separate its
axis, calibration RAISES (under-discrimination is itself a finding, never a
silent default).

Two thresholds are **NOT** calibrated by the current control set and keep
documented defaults (stated in `metrics.UNCALIBRATED_THRESHOLDS`):
- **`diverge_margin`** (sustained "worse-than-base") -- the current `divergent`
  control is TRANSIENT (its gate closes under training, returns to base, caught
  by `spike_bound`), so it cannot separate a *sustained* margin. This needs a
  sustained-divergence control that does not exist yet.
- **`slope_min_effect`** -- SOFT-only feature cutoff, never a reject rule ("Slope
  is NOT a bare reject rule" above), so there is no bad-control to separate it
  against.
Nobody hardcodes a *guessed reject* threshold in `code/`; these two are
explicitly-defaulted soft/future items, not silent guesses.

Verdict:
- **GO** if the probe flags ALL known-bad controls while NOT flagging the
  reasonable candidates, at some feasible step count. Sweep N (e.g. 50 / 100 /
  200 / 400) and record the SMALLEST N at which the controls separate -- this
  DERIVES the fidelity ladder (do not pre-commit 100->200->...).
- **NO-GO** if the controls do not separate even at ~400 steps -> the learned
  surrogate is not viable at this scale. Fall back to longer paired-CRN A/B
  (`run_ab_probe`) or brute-force full-length probes for growth selection.
- Record the verdict in `findings.md` either way. This phase can END the whole
  surrogate direction cheaply -- that is its job.

**Phase 1b -- re-validate at the gate.** The current-base Phase 1 is DRY-RUN:
it validates the harness and gives a provisional GO/NO-GO, but its
separate/not-separate signal on the UNSATURATED 2.65-4B base may not transfer to
the `8B`-gate base. So the identical known-bad-control test is re-run ONCE the
base is at its gate; only the Phase-1b verdict (and its derived fidelity N)
governs the real Phase 2 cascade. If Phase 1 (dry-run) and Phase 1b disagree,
Phase 1b wins and the disagreement is itself recorded.

## Phase 2 -- brute-force cascade over the enumerable space (= bootstrap data; AT the gate)

Only if Phase 1 = GO, and only once the base is at its gate.

- **Quantify the space first.** The candidate space is the CROSS of two axes:
  (A) lego TYPE -- `LegoSpec.layers` axis choices (attention in {softmax, sparse,
  mamba2, differential, ...} x ffn x cross in {none, hyper, ...} x hyper_ports x
  depth 1-2 x gate); and (B) freeze POLICY -- `freeze_below_all` (today's
  default, section 2.5) vs `rolling_window_k{K}` (keep the newest block + K-1
  seam blocks trainable; K=2 sweet spot). Axis B addresses CLAUDE.md's
  "freezing too much = capacity bottleneck" risk at the cost of efficiency, and
  is itself a candidate to MEASURE, not guess. See
  `docs/plans/2026-07-06-generational-growth-campaign-plan.md` for the
  generational rollout that drives this over many generations. Even crossed,
  the space is ~dozens-to-low-hundreds -- SMALL enough to brute-force, and
  **brute-forcing it is exactly how the predictor's bootstrap dataset gets
  generated.** Count the exact space in code before running.
- **Prerequisite (blocks Phase 2):** the winner-selection A/B must be a REAL
  comparison. The current `experiments/ab_harness/driver.py` `run_ab_probe`
  scores on `torch.randint` RANDOM tokens (forward-loss mean), NOT real corpus /
  TrainLoop / fixed validation -- so it is not a valid selection tool as-is. A
  Phase-2 predecessor task reworks the final A/B stage to use the real
  data + `TrainLoop` + `EvalDriver` fixed-val (keeping the pure
  `ab_harness.statistics` CRN + paired-bootstrap-CI + TOST layer). Do not run
  Phase 2 selection on the random-token harness.
- Cascade (successive-halving): all candidates x short probe (Phase-1b N,
  objective-rule filter) -> survivors x longer probe -> few survivors x the
  reworked real paired-CRN A/B (paired-bootstrap-CI + TOST equivalence) ->
  winner.
- **Conservative elimination:** reject ONLY objective-broken candidates; carry
  every ambiguous ("looks fine at short probe") candidate UPWARD. A slow-starting
  correct grow must never be killed by the cheap filter.
- Winner -> grow for real via `GrowthController` (commit + `_freeze_base_params`
  + `set_island_start_idx` split-forward), saturate the island, then the next
  round (the catalog / space may grow across rounds).
- Log every candidate as a labeled sample to `results/samples.jsonl`
  (single-writer).

## Phase 3 -- predictor (explicitly gated, long-horizon)

Switch on ONLY when ALL hold: Phase 1 = GO, the search space has EXPLODED
(multi-block Legos, arbitrary placement, a catalog that grows each round so
brute force is no longer affordable), AND enough labeled AMBIGUOUS samples
exist.

- **Scope (precise):** the objective-broken losers are already caught by the
  FREE deterministic rules -- the predictor is NOT a replacement for an `if`.
  Its only job is the non-obvious call: a candidate that PASSED the cheap rules
  at the short probe but is eliminated at a later fidelity. Training target =
  `survived-to-end` vs `eliminated-late`, on the subset that passed the
  deterministic filter.
- **Trained from mistakes:** the eliminated-late candidates are the positive
  class. A tiny binary classifier over early-probe features.
- **Deployment:** it replaces the SHORT-probe fidelity stage for ambiguous
  candidates only, tuned conservatively (high recall on losers, never kill a
  would-be winner), and is re-validated against occasional full cascades.

## Sample schema (`results/samples.jsonl`)

```
{ # --- provenance (MANDATORY -- without these, samples are not comparable) ---
  git_sha, rule_threshold_version, schema_version,
  base_snapshot_id, base_ckpt_path, base_ckpt_sha256, base_tokens, base_step,
  corpus_id, sampler_seed, sampler_state, batch_plan: {micro_batch, accum, seq_len},
  optimizer: {name, lr, warmup_steps, weight_decay}, precision,
  compile_model, checkpoint_blocks, device, crn_seed,
  # --- candidate ---
  campaign_round, lego_spec: {name, layers, hyper_ports, gate_type, depth},
  # --- probe (CRN base-vs-grown, per-step delta is the signal) ---
  probe: {steps,
          crn_base_loss_series, crn_grown_loss_series, crn_delta_series,
          robust_slope: {first_window_median, last_window_median, ci_low, ci_high},
          extrapolated_converged_delta,
          island_grad_rms_series, base_grad_rms,
          fixed_val_base, fixed_val_grown},   # fixed-val reported, NOT the comparator
  # --- deterministic labels, separated by failure type ---
  broken: {construct_fail, identity_fail, gate_delta_fail, diverge, dead_gradient},
  objective_broken: bool,   # = any(broken.*)
  stage_eliminated: "short" | "long" | "ab" | null,
  outcome: "loser_objective" | "eliminated_late" | "survived" | "winner",
  dry_run: bool }
```

## Build roadmap (Phase 0 infra -- ordered by dependency; build NOW while the base trains)

All under `.../code/`, subclass/inject only, no engine changes. Each module has
a single responsibility, a fixed input->output contract, and an **acceptance
test** that must pass before the next module is built. Build strictly in order
M1->M7; nothing downstream is trusted until its upstream acceptance test is
green. The current base (~4.6B tokens and advancing) is the DRY-RUN fixture for
all acceptance tests; token figures elsewhere are snapshot notes, not gates.

**M1 -- base loader** (`base_loader.py`)
- Does: load a trained base checkpoint's WEIGHTS into a fresh
  `build_base_network(spec)` shell via `AtomicCheckpointStore.load`; return
  `(net, extra)`. M1 only proves the NET loads -- it does NOT load the optimizer.
- Contract: `load_base(ckpt_path, spec) -> (net, extra)`;
  `eval_fixed_val(net, extra) -> float`. `extra` carries the checkpoint's
  `val_stream`, `sampler_state`, `rng`, `optim_state`, `consumed_tokens`. NEVER
  hooks the live loop -- reads a persisted snapshot only.
- **Full-state rollback is M4's job, not M1's.** M4 achieves optimizer / RNG /
  sampler independence between candidates via `StateStore.capture`/`restore`
  (in-memory, per-candidate) and, for the frozen base reference, the `rng` /
  `sampler_state` carried in `extra`. M1 deliberately stays a pure net-load so
  the two concerns don't blur.
- Reuses: `wiring.build_base_network`, `AtomicCheckpointStore`, `FixedValStream`.
- Accept: loaded base's fixed-val (on the checkpoint's OWN stored val stream)
  matches the run's nearest recorded val within tolerance AND is byte-identical
  across two loads (correct, complete, deterministic load).

**M2 -- lego catalog + controls** (`legos.py`)
- Does: enumerate the reasonable candidate space (`LegoSpec.layers` axes:
  attention x ffn x cross x hyper_ports x depth1-2 x gate) AND the deliberate
  **known-bad controls** (non-function-preserving init; a mis-dimensioned /
  divergent config; a dead-island block).
- Contract: `() -> list[(name, LegoSpec, kind: "reasonable"|"control_bad")]`.
- Accept: the space count is printed and finite (~dozens); every control is
  constructible and tagged; `warm`/`cold` presets resolve.

**M3 -- lego injector + commit-path parity** (`inject.py`)
- Does: dock a `LegoSpec` via the EXACT live path (`MaskedBlock(IdentityBlock,
  new)` + learnable LayerScale gate, append at end, `_resync_cached_topology`);
  then reproduce the real commit path -- `_freeze_base_params(net)`, rebuild the
  optimizer over `_island_params()` ONLY, and `set_island_start_idx(len-1)` so
  the forward is `forward_split_for_backward` (base under `no_grad`). Run the
  byte-exact `_identity_check` (mask=0) AND measure the `gate_delta` (initial
  base-vs-grown output delta under the REAL 1e-4 gate).
- Reuses: the controller's `_append_lego` + `_freeze_base_params` +
  `_island_params` logic (subclassed/lifted into `code/`, engine unedited).
- Contract: `(net, LegoSpec) -> (grown_net, island_optim, island_handle,
  identity_pass: bool, gate_delta: float)`.
- Accept: base params have `requires_grad=False` and only island params are in
  the optimizer; `identity_pass=True` for FP legos, `False` for the non-FP
  control; `gate_delta <= eps` for reasonable, `> eps` for the perturbing
  control.

**M4 -- probe runner (CRN base-vs-grown)** (`probe.py`)
- Does: `StateStore.capture` -> drive `run_segment(steps=1)` **N times** (because
  `SegmentResult` carries no grad series and engine grad telemetry is 100-step
  cadence), reading `per_block_grad_rms(blocks)` (island vs base) and
  `state_metrics()` after EACH step; each step scores the SAME seeded CRN batch
  through both the frozen base and the grown net -> per-step `crn_delta`.
  Fixed-val (`EvalDriver`) computed once, separately. Then `StateStore.restore`
  byte-exact rollback.
- Reuses: `TrainLoop.run_segment` (steps=1 loop), `per_block_grad_rms`,
  `state_metrics`, `StateStoreImpl`, `EvalDriver`.
- Contract: `(grown_net, island_optim, N, corpus, crn_seed) -> probe_telemetry`
  (the `probe:{...}` block of the schema).
- **Candidate independence -- FRESH-LOAD is canonical.** Between candidates the
  harness must guarantee candidate N+1 starts from EXACTLY the same state as
  candidate N (params, optimizer incl. the schedule-free step counter, RNG,
  sampler position). The CANONICAL, proven mechanism is a **fresh
  `load_base` per candidate** -- the strongest possible independence (nothing
  can leak because nothing is shared). `StateStore.capture`/`restore` is a
  SWEEP-TIME SPEED OPTIMIZATION (avoids re-loading ~500 MB per candidate); it is
  only adopted when the full sweep's wall-clock demands it, and then it earns
  its OWN byte-exact-rollback acceptance test. Until then, fresh-load stands.
- **The frozen base is a STATIC reference:** its loss on a given CRN batch is
  computed ONCE (the base does not train during a probe); only the grown net's
  island evolves. M4 must not re-run / re-train the base.
- Accept: **candidate independence** -- probing the SAME candidate twice on a
  freshly-loaded base yields BYTE-IDENTICAL telemetry (proves nothing leaks
  across candidates). The reject signal is `crn_delta`, never `closing_loss` vs
  `fixed_val`.

**M5 -- metrics / objective rules** (`metrics.py`)
- Does: from probe telemetry compute features (robust loss slope as a SOFT
  feature -- first/last-window median + bootstrap band + minimum-effect, never a
  bare reject; curve-extrapolated converged delta; island grad-rms series; base
  grad-rms; `gate_delta`) and the deterministic `objective_broken` flag
  (`construct_fail | identity_fail | gate_delta_fail | diverge (crn loss>base or
  NaN) | dead_gradient`) with a reason. Slope is NOT in the deterministic flag.
- Contract: `(probe_telemetry, base_val) -> (features: dict, objective_broken:
  bool, reason: str)`. PURE (no evolutionai import) so it can sit in the sealed
  lane next to `ab_harness.statistics`.
- Accept: on M4 outputs, every `control_bad` -> `objective_broken=True`; every
  `reasonable` -> `False`. (This is the core Phase-1 signal in miniature.)

**M6 -- sample logger** (`log.py`)
- Does: append one labeled sample (schema above) to `results/samples.jsonl`,
  single-writer, with `dry_run` stamped from the base id.
- Contract: `(sample: dict) -> None` (atomic append).
- Accept: written lines re-parse and validate against the schema; concurrent
  writes are serialized.

**M7 -- Phase-1 falsification driver** (`phase1_gonogo.py`)
- Does: orchestrate M1..M6 -- for each lego in M2, for each N in a swept ladder
  {50,100,200,400}: inject -> probe -> metrics -> log. Then compute the SMALLEST
  N at which every `control_bad` is flagged while no `reasonable` is, and emit
  the GO/NO-GO verdict + the derived fidelity into `findings.md`.
- Reuses: `ab_harness.statistics` for any separation CI (pure lane).
- Accept: produces a written verdict. GO (separation exists at some N) unlocks
  Phase 2; NO-GO (no separation by 400) ends the surrogate direction and
  redirects to longer paired-CRN A/B -- either outcome is a valid, logged result.

Phase 2 (cascade driver) and Phase 3 (predictor) modules are specified in their
sections above and are built ONLY after M7 = GO and the base is at its gate.

**Pure-lane rule:** M5 and any verdict/statistics stay import-clean of
`evolutionai` (reuse `experiments/ab_harness/statistics.py`); M1/M3/M4 are the
orchestration side that may import `evolutionai/` freely.

## Guardrails / explicit NON-goals

- **Execution scope for THIS revision:** build ONLY the Phase-0 infra (M1..M7)
  and run the Phase-1 dry-run harness validation. Phase 2 (cascade) and Phase 3
  (predictor) do NOT start until (a) Phase-1b GO at the `>=8B` gate, and (b) the
  real A/B fallback rework lands. Committing to a predictor now is premature.
- **Experiment-lane:** everything under `experiments/`; subclass or inject to
  vary behaviour; NO engine changes; `experiments/` may import `evolutionai/`,
  never the reverse (import-linter `experiments_forbidden`). No monkey-patching.
- **Do not touch live training.** GPU probes run only in a user-triggered pause.
- **Not saturated yet:** no real (kept) data collection before the `>=8B` gate;
  current-base runs are dry-run and discarded for the predictor.
- **Conservative elimination:** reject only objective-broken; the probe label is
  the broken-flags + slope / curve-extrapolation, never the raw short-probe loss
  LEVEL.
- **Predictor is Phase 3, gated.** The first campaign builds the data-generator
  (cascade), not the surrogate -- so a Phase-1 NO-GO costs nothing sunk.
- **Naming gate clean** (English, no banned tokens).

## First reasonable Legos (candidates, NOT filter-validators)

Use the SHIPPED presets verbatim (`evolutionai/config/growth.py` `LEGO_PRESETS`)
so plan and code agree -- do NOT invent axis values:
- `B_ctx` ("warm"): 2x `{position: rope, attention: softmax, ffn: swiglu, norm:
  pre_rms, cross: none}`, `hyper_ports=()`.
- `A_seq` ("cold"): 2x `{position: rope, attention: mamba, ffn: swiglu, norm:
  pre_rms, cross: none}`, `hyper_ports=()`.
- `C_hybrid` ("dev"): softmax then mamba, `cross: none`, `hyper_ports=(0,)`.

NOTE: the earlier draft's `mamba2 / nope / hyper-cross` values do NOT match any
shipped preset. A hyper-cross or `mamba2` top-stack is a **deliberate custom
experimental spec**, not a preset -- if we want it, it is authored explicitly in
`code/legos.py` and labelled `custom_*`, and adding it to `LEGO_PRESETS` would be
a separate conscious commit. Presets first; custom specs are marked as such.

These bootstrap the reasonable-candidate side. **The known-bad controls of
Phase 1 are what actually validate the filter** -- reasonable presets alone
cannot.
