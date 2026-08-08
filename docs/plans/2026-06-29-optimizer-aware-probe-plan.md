# Plan: Optimizer-Aware VRAM Probe + Unblock Schedule-Free NorMuon (2026-06-29)

## Why this plan exists

Phase 10.b made the post-commit VRAM re-probe safe by BLOCKING
`--optimizer sf_normuon` (exit 2 in `scripts/grow.py`) instead of
measuring it correctly. The probe materializes optimizer state with a
throwaway `torch.optim.AdamW(lr=0).step()`, which does not match the
real optimizer's state footprint:

- `embedding_aware` (NorMuon-based, the current default): AdamW
  OVER-counts (2 buffers per 2-D param vs NorMuon's 1) -> the probe is
  conservative and leaves VRAM on the table, working AGAINST the
  fill-the-GPU goal.
- `sf_normuon` (Schedule-Free NorMuon): carries MORE state than AdamW
  (a fast iterate Z + an averaged iterate X + variance v, on top of
  momentum) -> AdamW UNDER-counts -> the probe would over-select a
  micro-batch -> a live OOM mid-campaign. Hence the block.

The user's intent: ADAPT the probe rather than block, so the
schedule-free path is usable. This plan is the design, gathered from two
independent reviewers whose views are recorded (and where they disagree,
surfaced) below.

### Framing precision (do not oversell)

`sf_normuon` removes the LR **schedule** (warmup / plateau / decay): the
learning rate is a CONSTANT `eta` for the whole run, and a running
average of the fast iterate converges to the schedule-free optimum. It
does NOT remove the step size -- `eta` still exists and still matters.
"No fixed LR" is imprecise; "no LR schedule" is correct.

## Two reviewer views (recorded verbatim-in-substance)

### Reviewer M (MiniMax-M3) -- recommends (B) analytic accounting

- Build `evolutionai/training/optimizer/state_accounting.py` with a pure
  `state_bytes(family, params, *, embed_params, embed_policy) -> int`
  that returns the bytes each family allocates on first step, and ADD it
  to the measured activation+param+grad peak; delete the throwaway
  optimizer; unblock `sf_normuon`.
- Concrete per-param buffer counts (verified against the code):
  - AdamW: 2 buffers everywhere.
  - NorMuon: 2-D = 1 (`momentum_buffer`); non-2-D = 2 (`+ exp_avg_sq`).
  - embedding_aware: NorMuon-shaped; routing by `id(p) in embed_params`.
    `adam_route` -> 2-D embed gets the 2-buffer path;
    `orthogonalize`/`scaled` -> embed keeps the 1-buffer 2-D path.
  - **sf_normuon: 4 buffers per param (m + v + z + x) + a y eval clone +
    scalars s, step.**
- Guards drift with a self-checking `properties`-marker test: construct
  a tiny optimizer per family, run one `.step()`, assert the analytic
  count equals the live `sum(t.numel()*t.element_size() for t in
  state.values())`.
- Top risks: (1) on small grown nets activations dominate and the
  analytic term under-counts allocator fragmentation headroom -> add a
  small reserved-vs-allocated slack; (2) buffer-count drift -> the
  self-checking test above.

### Reviewer A (advisor) -- recommends measure-first + real shapes

- **Do not build machinery before a measurement proves it is needed.**
  On the GPU, at a realistic fill-VRAM candidate batch on a grown net
  (V=26112), break the allocation into params / grads / activations /
  optimizer-state for BOTH `embedding_aware` and `sf_normuon`. If
  activations dominate and state is immaterial, the whole optimizer-aware
  project is unnecessary -- unblock `sf_normuon` with a small fixed
  safety margin and stop.
- **A peak-timing modeling gap affects ALL optimizers, not just
  sf_normuon.** The probe order is `reset_peak -> fwd -> bwd -> step`.
  Optimizer state is allocated AFTER backward has freed activations, so
  the probe's peak = max(activation_peak, params+grads+state) -- the two
  big terms never coexist. But in steady-state training the optimizer
  state is RESIDENT during every backward's activation peak (step 2
  onward), so real peak ~= activation_peak + state. The probe
  systematically UNDER-measures the steady-state peak by the
  state x activation overlap. Fixing only family bytes polishes a number
  measured at the wrong moment.
- **Option C (step the live optimizer at lr=0) is out:** `normuon.py`
  updates the momentum buffer `buf.mul_(beta1).add_(g)` INDEPENDENT of
  lr (lr only gates the param write), so stepping the live optimizer
  MUTATES its momentum with the probe's dummy gradient -- a direct
  violation of the §10.b observational invariant. C requires
  snapshot+restore of optimizer state to be safe.
- **(A) double-counts** (a second state copy beside the live island
  state) -> over-conservative. **(B) mixes** an analytic ALLOCATED
  prediction with a measured RESERVED verdict (apples + oranges) and
  hand-maintained tables drift. Preferred: read REAL state size from the
  live optimizer's actual `state_dict` and make it RESIDENT during the
  measured fwd/bwd (pre-populate, or measure a second step), then read
  reserved -- fixes timing AND family-mismatch with one mechanism.
- **Keep two gates separate:** "safe to RUN sf_normuon" is not "make
  sf_normuon the DEFAULT." The user's "kill the base scale" is a
  motivation, not evidence sf_normuon wins. Unblock -> A/B vs the current
  campaign winner `embedding_aware` -> only then consider default.

### Where they agree

- Reject C (M: under-counts island-only shape; A: mutates momentum). A's
  reason is the harder blocker.
- `scripts/_reprobe.py` MUST stay torch-free; any accounting/instantiation
  lives in `_probe_candidate_vram` (grow.py) or an optimizer helper, not
  in `_reprobe.py`.
- Same per-family buffer counts.
- Want a self-checking guard against state-shape drift.

### Where they disagree (the decision this plan makes)

1. **Build now vs measure first.** M jumps to building (B). A says
   measure first; machinery may be unnecessary. **This plan sides with A:
   Phase 0 is a measurement gate.**
2. **Timing bug.** M calls the throwaway pattern "correct in principle"
   (lazy AdamW alloc rises on top of activations). A says it
   under-measures because state and activation peak do not coexist in the
   probe. **This plan sides with A** -- and notes reserved semantics make
   it worse (first-step state can hide inside cached, already-reserved
   activation blocks, so reserved does not grow). Verify in Phase 0.
3. **Analytic table (B) vs real resident state.** M: analytic +
   self-check test. A: real `state_dict` sizes, resident during
   measurement. **This plan prefers a real-state mechanism** (it fixes
   timing too) but keeps M's self-checking property test as the drift
   guard regardless.

## Plan

### Phase 0 -- Measurement gate (BLOCKS everything else)

A throwaway diagnostic script (under `experiments/`, not committed to
the production path) on the real GPU:

1. Build a representative grown net (the §10.b base, or a few growth
   commits applied) at V=26112.
2. At a realistic fill-VRAM candidate micro-batch, after a real
   fwd/bwd/step, print `torch.cuda.memory_allocated` and
   `max_memory_reserved` broken into: params, grads, optimizer-state,
   activations (peak-during-bwd), for BOTH `embedding_aware` and
   `sf_normuon`.
3. Also measure the timing gap: peak with state allocated AFTER bwd
   (current probe order) vs peak with state RESIDENT during bwd (a
   second step) -- the delta is the under-measure Reviewer A predicts.

Decision:

- **If activations dominate and the optimizer-state delta is immaterial
  (within the reserved-vs-allocated noise):** skip the accounting
  machinery. Unblock `sf_normuon` with a single conservative safety
  margin on the existing probe (Phase 3 only). Record the numbers.
- **If optimizer-state is material OR the timing gap moves the verdict:**
  proceed to Phase 1 + Phase 2 with the EXACT measured numbers, not the
  docstring-guessed buffer counts.

This phase is cheap (one script, one GPU run) and prevents building a
faithful model of a term that does not change the answer.

### Phase 1 -- Fix the peak-timing model (only if Phase 0 says state is material)

Make the probe reflect steady-state coexistence: optimizer state
RESIDENT during the measured activation peak. Mechanism options (pick by
Phase 0 cost):

- Two lr=0 steps on the probe optimizer, `reset_peak` BEFORE the second
  fwd/bwd/step, read reserved on the second -- state from the first step
  is resident during the second's activations.
- Or pre-populate state then measure one fwd/bwd.

This fix is optimizer-agnostic and is arguably more impactful than the
family-mismatch; it makes the FITS/OOM verdict reflect what training
actually holds.

### Phase 2 -- Optimizer-aware state footprint

Recommended mechanism (synthesis of A's "real shapes + resident" and M's
"self-checking guard"), to be confirmed by Phase 0:

- In `_probe_candidate_vram` (grow.py -- NOT `_reprobe.py`), build a
  throwaway optimizer from the ACTUAL wiring `optimizer_factory`
  (`factory.build(net, lr=0.0, new_params=None)`), run the two-step
  resident measurement (Phase 1), then discard it. This gives the REAL
  per-family state shape (NorMuon 1/2D, sf_normuon m+v+z+x, embed routing)
  with zero hand-maintained byte tables, AND the correct timing. The
  factory build lives at the composition-root level (grow.py), so
  `_reprobe.py` stays pure.
  - Double-count note (Reviewer A's concern): at probe time the live
    optimizer holds island-only state; the throwaway holds full-net
    state. The overlap is the island params (small), and
    `max_memory_reserved` is a high-water mark, so the over-count is
    bounded and in the SAFE direction. Accept it, or zero the live
    island state for the probe window if Phase 0 shows it matters.
- If Phase 0 shows the throwaway alloc/free churn is too costly per
  candidate, fall back to M's analytic `state_bytes()` PLUS an empirically
  calibrated reserved-vs-allocated slack -- but only with the
  self-checking property test wired so the table cannot silently drift.
- Either way, add the `properties`-marker self-check test: per family,
  construct a tiny optimizer, one `.step()`, assert the modeled state
  bytes equal the live `state_dict` bytes.

### Phase 3 -- Unblock sf_normuon

- Remove the `args.optimizer == "sf_normuon": return 2` guard in
  `main()` and update the help text.
- Gate: this lands ONLY after the probe is correct for sf_normuon (Phase
  2) OR, on the Phase-0 "immaterial" branch, with the conservative
  safety margin.
- Keep a regression test: a sf_normuon probe at a known batch reports a
  FITS/OOM verdict consistent with the measured footprint (not the
  AdamW-shaped under-count).

### Phase 4 -- Separate gate: is sf_normuon actually better? (do NOT skip)

`sf_normuon` is NOT assumed superior. After it is safe to run:

- A/B `sf_normuon` (constant eta) vs `embedding_aware` (the current
  lr_fusion campaign winner) using the existing `ab_harness` (CRN +
  paired CI), pre-registered, on a real growth run.
- Only if it wins by the harness's verdict does it become a candidate
  default. The "kill the schedule" motivation does not pre-decide the
  outcome.

## Non-Goals

- Do not change the growth algorithm, the saturation detector, or the
  `apply_batch_plan` contract.
- Do not make `sf_normuon` the default in this plan -- that is Phase 4's
  separate, evidence-gated decision.
- Do not put any optimizer/CUDA coupling into `scripts/_reprobe.py`.

## Risks

- **Reserved vs allocated.** The verdict uses reserved; any analytic term
  is allocated. The real-optimizer (Phase 2 primary) mechanism keeps the
  measurement in reserved end-to-end and sidesteps this; the analytic
  fallback needs the calibrated slack.
- **Per-candidate cost.** Building+stepping a real optimizer twice per
  candidate adds probe time. The binary search probes ~log2(range)
  candidates, so it is bounded; measure it in Phase 0.
- **Phase 0 says "immaterial" but a later larger model flips it.** Re-run
  the Phase-0 diagnostic when the base model size changes materially.

## Verification Gates

```bash
pytest -q tests/integration/growth/test_reprobe.py \
  tests/integration/growth/test_reprobe_growth_closure.py
pytest -q tests/unit/training/         # incl. new state-accounting self-check
pytest -q tests/integration/test_grow_script.py
python scripts/check_naming.py
```

CUDA-only checks guarded with `if not torch.cuda.is_available(): pytest.skip(...)`.

## Approval Boundary

This file is only the plan. Implementation starts after the user
approves, and Phase 0's measurement decides whether Phases 1-2 are built
at all.
