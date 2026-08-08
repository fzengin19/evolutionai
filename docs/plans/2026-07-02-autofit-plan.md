# Central VRAM autofit: ONE ENGINE + explicit per-run-type policies

Date: 2026-07-02 (rev 2, after external review). Status: APPROVED;
items 1-3 DONE (commits 3ca607c, c6cde23, 156ec76 -- engine + purity
lock, train_base on the engine + train.py flag deletion, A/B
shared-plan helper + find_max_batch deletion). Item 4 (growth wiring)
DONE (2026-07-02): grow.py's hand-assembled probe (~145 lines) is
DELETED; the post-commit re-fit's default path is ONE engine call
(token budget preserved, OOM-safe keep-previous-plan), the injected
``planner`` remains as the CPU test seam; FILL AT START lands before
round 1 through the engine (unfittable at launch = exit 4, FA-4);
``--target-vram-gb`` is deleted (unknown-flag test). Source lock
extended to grow.py in tests/unit/runtime/test_autofit_real_factory.py.
Governed by the NO KNOB CREEP RULE and the
single-base rule (docs/plans/2026-07-02-base-plan.md).

Framing fixed by the review: the goal is NOT "one autofit behavior
everywhere" -- it is "every training path bound to the SAME central
engine, each run type with an EXPLICIT policy". One engine, named
policies; no path invents its own batch math.

## 1) What exists today (verified by code read)

- `runtime/autofit.py:fit_batch_plan` -- the probe KERNEL is sound:
  binary-search of the largest micro-batch under a VRAM target,
  measured with the RUN'S REAL optimizer state resident (two-step
  measurement, F0-7), OOM-safe, CPU fallback. KEEP.
- `training/batch_policy.py` -- pure accum math (token-exact: splitting
  a fixed effective batch into micro-batches does not change the summed
  gradient) + `apply_batch_plan`, the single rollback-safe propagation
  point. KEEP.
- Growth post-commit reprobe exists (grow.py + `scripts/_reprobe.py`),
  preserves the effective token budget -- but duplicates its own probe
  composition and there is NO initial fill in grow.py.

## 2) Gaps

- G1 train.py: autofit behind `--fill-vram` (default OFF) +
  `--target-vram-gb` knob -- the "thought it was on" failure.
- G2 grow.py: no initial fill; duplicated probe block (~698-800); its
  own `--target-vram-gb` flag.
- G3 No single composition site; three entrypoints hand-assemble the
  probe (~30 lines each; drift = the "growth not accounted" bug class).
- G4 train.py resume does not reuse the checkpointed plan.
- G5 `scripts/find_max_batch.py` is a SECOND batch system (standalone,
  zero code consumers).
- G6 A/B sizing undefined (per-arm fills would poison comparisons).

## 3) Target design

### FA-1 The engine (the ONLY way to get a plan)
`orchestration/wiring.py`:

    autofit_batch_plan(net, *, optimizer_factory, seq_len, perf_fast,
                       device, target_vram_gb=None, target_tokens=None,
                       new_params=None) -> BatchPlan

Composes the probe loss step from the SAME `forward_and_loss` +
bf16-autocast policy the live run uses and calls the runtime kernel.
`target_vram_gb=None` reads the runtime safe default. Hand-assembled
probes are deleted where each path is re-expressed.

PROBE PURITY (new, review point): probing must be observationally
invisible. An explicit test locks: network weights byte-equal before/
after, torch CPU+CUDA RNG states unchanged, and a LIVE optimizer's
state untouched (the probe builds its own lr=0 optimizer instance).

### FA-2 Constants: safe defaults in ONE place, spec owns the run
`runtime/autofit.py` holds the SAFE DEFAULTS (`TARGET_VRAM_GB = 14.0`,
`MICRO_BATCH_HIGH = 256`). The base run's authoritative values live in
`BaseRunSpec` and are PASSED to the engine -- no mirror-lock test, no
third copy, and NEVER a CLI flag. `--fill-vram` / `--target-vram-gb`
are deleted from train.py and grow.py in the same commits that
re-express them.

### FA-3 Policies (explicit, per run type)

| Run type | Policy |
|---|---|
| Base long run (`train_base.py`) | FILL: probe once at launch, accum=1, plan pinned into every checkpoint; resume NEVER re-probes (byte-exact). Already wired; only the engine call is swapped in. |
| A/B & sweeps (harness code) | SHARED PLAN: probe ONCE, sized by the MOST memory-hungry arm (if arms differ, probe each and take the smallest fitting micro-batch); the ONE pinned plan is applied to every arm. CRN-fair + VRAM-max. The eta sweep uses this. |
| Dev runs & tests (`train.py`, CI) | FIXED PLAN: `--batch-size` keeps its plain meaning; the plan is built through the same central math (`build_batch_plan`) WITHOUT a real probe -- tests stay fast, semantics stay obvious. train.py is the dev entrypoint; serious runs are train_base.py by definition. |
| Growth (`grow.py`) | FILL AT START + RE-FIT AFTER EVERY COMMIT: initial plan from the engine before round 1; the post-commit reprobe keeps its OOM-safety + effective-token preservation but its planner becomes the engine. NOT a blocker for the base run (lands after the sweep). |

### FA-4 OOM policy (explicit, no silent mutation)
A pinned plan never mutates mid-run. OOM => crash => `--resume`
continues byte-exact on the SAME plan. If the SAME run OOMs repeatedly,
the run is INVALID: the fix is a deliberate spec change (new run), never
a silent batch shrink. Auto-shrink is deliberately NOT implemented.

### FA-5 Kill the second system
`scripts/find_max_batch.py` is DELETED (its one insight -- subprocess
isolation against CUDA-context-poisoning OOM -- is recorded here; the
in-process kernel already recovers via empty_cache and is the single
authority). Stale references swept in the same commit.

### FA-6 Tests
- Probe purity (weights / RNG / live-optimizer state byte-stable).
- train_base: plan in checkpoint; resume path re-probes NOTHING.
- A/B helper: two arms receive the identical plan object; heavier-arm
  sizing exercised with two different-size nets.
- grow.py: initial plan through the engine; reprobe routed through the
  engine (behavior + source lock); effective tokens preserved across a
  commit.
- GPU: spec-architecture plan with sf_normuon re-measures within target.
- Flag deletion covered by unknown-flag CLI tests.

## 4) Order of work (one commit per item; sweep unblocks after 3)

1. FA-1 engine + probe-purity test + FA-2 constants.
2. train_base.py swapped onto the engine (behavior identical, source
   unified); train.py flags deleted + fixed-plan policy.
3. FA-5 delete find_max_batch.py + A/B shared-plan helper + tests.
   => THE ETA SWEEP RUNS HERE.
4. FA-3 growth wiring (initial fill + unified reprobe) -- after the
   sweep; does not block the base run.
