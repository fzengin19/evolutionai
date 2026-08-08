# EvolutionAI Performance Fix Plan - 2026-07-02

> Source audit: `docs/audits/2026-07-02-perf-audit.md`
> Current goal: before the long base run, remove confirmed hot-path waste without changing training semantics.
> Decision: do not apply the audit mechanically. Apply only findings that are true in the current codebase and matter for the base run.
> STATUS 2026-07-03: APPLIED. P1-P7 + the loss-sync deferral landed as
> commits 92255ab..d980341; the P0 measurement used the live run itself
> (identical spec + pinned plan). The sync fixes alone did NOT move
> throughput (GPU was kernel-bound, not stall-bound) — the hotspot
> profile (`experiments/perf/2026-07-03-base-hotspot/`) found the real
> payload: SparseAttention's dense masked-softmax path (~40% of the
> step), replaced with SDPA (commit after d980341) for a MEASURED
> 0.376 -> 0.662 steps/s (1.76×). P6 (transfer helper) intentionally
> not applied: profiling showed H2D transfer is not a bottleneck at
> this batch size; it stays in the backlog with the P8 items.
> Code-verified at commit `f4ea982` (three independent code reviews). Every phase below now carries exact file:line evidence; claims that did not survive verification were corrected in place. Biggest correction: the default base path currently auto-injects a profiler that calls `torch.cuda.synchronize()` EVERY step (see P7) — that phase changed from "keep it off" to "fix a live defect".

## 0. Hard Decisions

1. The long base run is the priority.
   Growth-specific and test-suite-only speed work must not block the base run.

2. A speed claim is not accepted without measurement.
   Every accepted fix needs a before/after short GPU benchmark with the same `BASE_RUN_SPEC`, same data manifest, same seed, and same pinned autofit plan.

3. Behavior preservation wins over clever speedups.
   If an optimization changes numeric ordering, random streams, checkpoint resume, or A/B comparability, it is postponed unless it has a dedicated parity test.

4. No new CLI knobs.
   Performance policy stays in frozen specs or central runtime helpers. No `--fast-x`, `--target-y`, or per-run hidden switches.

5. The existing central autofit stays the owner.
   `evolutionai.orchestration.wiring.autofit_batch_plan` already routes through the real optimizer factory and resident two-step memory measurement. Do not add a second batch planner.

## 1. Audit Triage

### Already Solved Or Not Applicable

- `MaskedBlock` branch early-exit is already implemented
  (`model/wrappers/masked_block.py:132-139`). Base blocks are non-gated at
  `mask=1.0`, so only the live branch runs. The exit is guarded by
  `not learnable_gate`; docked Lego blocks (`learnable_gate=True`) keep the
  blend on purpose — do not "optimize" that.
- Softmax attention already passes `is_causal=True`
  (`axes/attention/softmax.py:32-34`, default from `base.py:98`).
- Liger fused linear cross-entropy path already exists through
  `forward_and_loss(..., perf_fast=True)` (`training/loop.py:88-169`), and
  the base spec has `perf_fast=True` (`config/base_run.py:71`).
- Autofit already uses the real optimizer state resident during the measured peak.
- Verification items 7-8 (autofit plan pinned into checkpoint, resume
  reuses without re-probe) are ALREADY TRUE today
  (`scripts/train_base.py:272-294, 338-345`) — they stay in the gate as
  regression checks, not new work.
- Some audit paths are stale and must not be implemented as written
  (existing equivalents in parentheses):
  - `evolutionai/runtime/profiler.py` (actual: `evolutionai/telemetry/profiler.py`)
  - `evolutionai/checkpoint/safetensors_io.py` (actual: `evolutionai/training/checkpoint.py`)
  - `evolutionai/telemetry/sink.py` (actual: `evolutionai/telemetry/trackio_sink.py`)
  - `tests/test_grow_script.py` (does not exist)
  - NOTE: `evolutionai/evolution/` DOES exist — the audit's paths under it
    are stale, the package itself is not.

### Accepted For Base-Run Preflight

Ordered by expected impact on the base run (largest first):

- Default-profiler per-step `torch.cuda.synchronize()` fix — CONFIRMED
  LIVE DEFECT, see P7.
- SFNorMuon per-parameter host-sync reduction (2 syncs per 2D param per
  step confirmed).
- `NaNGuard` sync reduction (N+2 host syncs per step confirmed).
- Mamba-2 fused-path availability preflight (no helper exists today;
  silent fallback is possible).
- `SparseAttention` mask cache (6 base layers rebuild a (2048, 2048)
  bool mask every forward). Sigmoid/relu2/`_segsum` caches demoted —
  NOT in the base network (see P3).
- `MaskedCross` committed-mask early-exit (real but small: 6 wasted
  HyperCross forwards per step).
- Central host-to-device batch transfer helper, with pinned/non-blocking
  CUDA transfer if it preserves behavior.

### Postponed

- Factorized-head custom fused CE.
- Mamba-1 scan rewrite.
- `torch.compile`.
- TF32 / cudnn benchmark policy changes.
- BatchPrefetcher default wiring.
- Subprocess test-suite speedups.

## 2. Phase P0 - Measurement Lock

Purpose: create a stable before/after measurement gate before touching hot-path code.

Implementation:

1. Write a NEW benchmark runner. `scripts/run_profile.py` CANNOT be
   reused: verified against code, it builds an ad-hoc 4-block dim320 net
   (not `build_base_network`), uses `torch.optim.AdamW` (not SFNorMuon),
   fixed `batch=4, seq_len=64` (no autofit), no bf16 autocast, no
   `perf_fast`, and records no git commit. It is a per-op hotspot tool,
   not a throughput gate.
2. Per the experiment-lane convention (§3.9-A), the runner lives in
   `experiments/perf/2026-07-02-base-hotpath/code/` — NOT in `scripts/`
   and NOT in `evolutionai/`. It imports `evolutionai` in-process (the
   allowed direction) and drives the real wiring; no production CLI
   flags are added anywhere.
3. The benchmark must build the exact base network through `build_base_network(BASE_RUN_SPEC)`.
4. The benchmark must use the same `SFNorMuonFactory`, `perf_fast=True`, bf16 autocast, and the same central autofit plan as `scripts/train_base.py`.
5. The benchmark must report:
   - `micro_batch`
   - `tokens_per_step`
   - `steps_per_sec`
   - `tokens_per_sec`
   - peak CUDA memory reserved GB
   - average step milliseconds after warmup
6. Save output under a deterministic path, for example:
   - `experiments/perf/2026-07-02-base-hotpath/results/baseline.json`
   - `experiments/perf/2026-07-02-base-hotpath/results/after_<change>.json`
7. Probe the autofit plan ONCE, save it next to the results, and reload
   it for every subsequent run — before/after must share the identical
   pinned `{micro_batch, seq_len}` or the comparison is void.

Acceptance:

- One baseline GPU result exists before Phase P1 starts.
- The benchmark records the git commit hash.
- The benchmark refuses to run if CUDA is unavailable.
- The benchmark uses the same batch plan for before/after comparisons
  (loaded from the saved plan file, not re-probed).

## 3. Phase P1 - Mamba-2 Base-Run Preflight

Purpose: prevent a 20B-token base run from accidentally using the slow pure-PyTorch Mamba-2 fallback. The base network has 6 mamba2 layers; a silent fallback would poison the whole run's throughput.

Verified facts (`model/axes/attention/mamba2.py`):

- Selection is a module-load import guard (`_HAS_MAMBA_SSM`, lines 54-62)
  AND a per-forward `x.is_cuda` check (line 227). Nothing logs which path
  is active; `_HAS_MAMBA_SSM` is module-private.
- TRAP: `Mamba2Attention.is_fast_path()` always returns `True` (lines
  189-193) regardless of which path runs. The preflight MUST NOT use it.

Implementation:

1. Add a public helper in `mamba2.py` (e.g. `fused_ssd_available() -> bool`)
   that reports the import-guard state — the preflight reads that, not the
   private module global.
2. The preflight instantiates one `Mamba2Attention` layer on CUDA and runs
   one tiny forward, verifying (a) the helper reports fused available and
   (b) the forward does not raise — this catches runtime kernel failures
   (wrong arch build) that the import guard cannot see.
3. `scripts/train_base.py` must refuse to launch if the base spec contains
   `mamba2` and the fused path is unavailable.
4. The error message must say exactly what is missing:
   - `mamba_ssm` unavailable
   - CUDA unavailable
   - fused kernel failed at runtime

Acceptance:

- CUDA integration test passes when fused path is available.
- CPU tests do not require `mamba_ssm`.
- `train_base.py` does not silently fall back for the long base run.
- Operational note: the fused build lives in `~/.venvs/evolutionai-mamba`
  — the preflight is exactly what catches launching from the wrong venv.

## 4. Phase P2 - Committed-Mask Compute Elimination

Purpose: remove wasted branch compute that is behavior-identical at committed masks.

Verified facts (`model/wrappers/masked_cross.py:30-36`):

- The audit's "always calls both" claim is WRONG on one side: at
  `mask==0` the forward already calls only `base`. The REAL waste is at
  `mask==1` — it computes `base_out`, throws it away, then computes
  `new_out`. `mask==1` is exactly the base-run value.
- This IS on the base hot path: 14 `MaskedCross` per forward
  (`network.py:366-378, 517`); layers 8-13 carry a real `HyperCross`
  with `Linear(dim, 2*dim)`, so 6 of those projections run twice and one
  result is discarded, every micro-step. Real but small — do not expect
  a large benchmark delta from this phase alone.
- `MaskedCross` NEVER has a learnable gate today: every construction
  site uses the 2-arg form (`masked_cross.py:27-28`,
  `mutation/operators/depth_add.py:96`, `growth/growth_controller.py:683`),
  so the fast path carries no gradient concern.

Implementation:

1. Update `MaskedCross.forward`:
   - `mask == 0.0`: call only `base(x, prior)` (already the case — lock it).
   - `mask == 1.0`: call only `new(x, prior)` (the actual fix).
   - otherwise: call both and blend.
2. Keep learnable-gate behavior conservative if `MaskedCross` later supports learnable gates.
   A learnable gate must keep the blend path so gradients can reach the gate.
3. Add a unit test mirroring the existing `MaskedBlock` call-count test:
   - `mask=0` calls base once, new zero times.
   - `mask=1` calls base zero times, new once.
   - `mask=0.5` calls both once.
4. Keep byte-equivalence tests for `mask=0` and `mask=1`.

Acceptance:

- `tests/unit/test_wrappers.py` covers branch call counts for both `MaskedBlock` and `MaskedCross`.
- No output difference at committed masks.

## 5. Phase P3 - Mask Cache Pass

Purpose: stop rebuilding deterministic sequence masks every forward.

Verified scoping — what the BASE network actually runs
(`genesis_hybrid_block_specs(14)`, `config/growth.py:202-232`):
softmax ×2 (SDPA, no mask rebuild), mamba2 ×6, sparse ×6.
**sigmoid and relu2 are NOT in the base network at all**, and the
`_segsum` triangular masks are (a) tiny (32×32 block size) and (b) only
built on the pure-torch fallback path that P1 forbids for the base run.
So the ONLY cache that matters for the base run is sparse.

Implementation:

1. MANDATORY: cache `SparseAttention.allowed_keys(...)`
   (`axes/attention/sparse.py:29-43`, note `device` is KEYWORD-ONLY in
   the real signature) by:
   - sequence length
   - window
   - anchor period
   - device
   Today 6 base layers rebuild a full `(2048, 2048)` bool mask from three
   `torch.arange` constructions on every forward — this is the phase's
   real payload.
2. OPTIONAL (only if trivial while editing those files; they do not
   affect the base run): sigmoid/relu2 causal masks by (seq, device);
   Mamba-2 `_segsum` fallback masks by (block length, device).
3. Do not cache tensors across dtype when dtype matters. For boolean masks dtype does not vary.
4. Do not introduce global state that breaks tests. Prefer instance-local caches for attention modules; use a tiny module-level cache only for pure helper functions.

Acceptance:

- Existing attention shape/causality/property tests pass.
- Add one test proving repeated calls reuse the cache without changing output.
- Benchmark result must show no regression. If speed gain is too small but code stays simpler and safe, keep only the obviously clean caches.

## 6. Phase P4 - Optimizer Host-Sync Reduction

Purpose: reduce GPU-to-CPU stalls inside `SFNorMuon.step`.

Verified sync inventory (`training/optimizer/sf_normuon.py`, step() =
lines 246-406): exactly TWO per-parameter host syncs remain today —

- line 316: `float(state["s"].item())` in the averaging denominator
  (every param, every step);
- line 348: `float(p_hat_norm)` in the 2D eta_hat scaling (every 2D
  param, every step).

The cadenced `state_metrics()` single-sync fix from the earlier launch
work is real and already in (line 239 + docstring contract 214-222) —
keep it intact; it did not touch these two sites. NS is applied
per-parameter (line 326); NS batching is out of scope here.

Implementation:

1. Remove per-parameter `.item()` from the schedule-free averaging denominator path.
   Keep `state["s"]`, `eta_t`, and `c_t` as device scalars where possible.
   CAUTION: if `state["s"]` is instead converted to a python-float
   accumulator, the arithmetic silently changes from fp32 tensor math to
   float64 — that is a semantics change and must show up in the parity
   test, not be discovered later. Prefer keeping it a device tensor.
2. Remove per-parameter `.item()` from the 2D norm scaling path where possible.
   Compute `eta_hat_t` as a tensor scalar and let PyTorch schedule the dependent math on device
   (`lerp_`/`add_` accept tensor scalars).
3. Keep algorithm semantics unchanged:
   - same X/Y/Z update meaning
   - same warmup policy
   - same weight decay placement on Z
4. Add a reference-update test:
   - old scalar formulation inside the test
   - new optimizer step
   - compare parameters and optimizer state within tight tolerance on CPU and CUDA when available

Acceptance:

- `tests/unit/training/optimizer/test_sf_normuon_*` pass.
- New parity test passes.
- Benchmark shows no regression.

## 7. Phase P5 - Grad Guard Sync Reduction

Purpose: keep NaN safety but reduce hot-path synchronization.

Verified sync inventory (`training/grad_guard.py:67-106`): a clean
`clip()` call does **N + 2** host syncs today, where N = number of
grad-bearing params — line 81 evaluates `torch.isfinite(grad).all()`
inside a python `if` PER PARAMETER, plus two aggregate syncs (lines 86,
92). `clip` runs every effective step of the base run
(`training/loop.py:400`), so the per-param `if` is the dominant cost,
not the aggregates. Sentinel wiring is confirmed correct: `clip_return
< 0.0` at `loop.py:413` zeroes grads and skips `optimizer.step()`.

Implementation:

1. In `NaNGuardImpl.clip`, aggregate finiteness and squared-norm checks on device
   (fold the per-param line-81 checks into one device-side reduction).
2. Materialize only one combined boolean/scalar decision on the host.
3. Preserve the existing sentinel behavior:
   - non-finite grad returns `NONFINITE_SENTINEL`
   - train loop skips `optimizer.step()`
   - grads are zeroed
4. Do not weaken `check_forward`. Verified note: it currently has NO
   production callsite (only unit tests call it) — leave it as-is; do
   not spend effort optimizing dead-at-runtime code, and do not delete
   it in this plan (interface cleanup is a separate decision).

Acceptance:

- Existing grad guard tests pass.
- Add a test with one finite window and one poisoned window.
- The poisoned window must not call optimizer step.

## 8. Phase P6 - Central Batch Transfer Helper

Purpose: stop hand-writing numpy-to-CUDA transfer in multiple loop paths and enable pinned/non-blocking transfer safely.

Verified facts: the identical two-line `torch.as_tensor(np.asarray(...),
device=..., dtype=torch.long)` pattern is hand-written in exactly three
places (`training/loop.py:330-331, 538-539, 646-647`). ZERO pinned-memory
or `non_blocking` usage exists anywhere in the transfer path today.
`BatchPrefetcher` exists (`data/prefetch.py:18`) but is wired nowhere
(only its own unit test imports it). Honest expectation: without
compute/transfer overlap (prefetch), pin+non_blocking alone gains little
— this phase is primarily hygiene plus the enabler for a later
prefetcher decision; the benchmark gate decides if the pinning part stays.

Implementation:

1. Add one helper in the training/data boundary, for example:
   - `training.batch_to_device(batch, device, non_blocking: bool)`
2. Replace the repeated code in:
   - `TrainLoopImpl._micro_step`
   - `TrainLoopImpl._eval_loss`
   - closing-loss fallback
   - fixed validation stream if compatible
3. On CUDA:
   - convert numpy arrays to CPU tensors first
   - pin memory when possible
   - move to CUDA with `non_blocking=True`
4. On CPU:
   - keep current behavior
5. Do not wire `BatchPrefetcher` as a default in this phase.
   That needs separate RNG/resume validation.

Acceptance:

- Train loop equivalence tests pass.
- Resume byte-exact tests pass.
- Fixed validation stream tests pass.
- Benchmark shows no regression.

## 9. Phase P7 - Profiler Default Fix (CONFIRMED LIVE DEFECT)

Purpose: the audit framed this as "cleanup"; code verification shows it
is an active bug in the default base path. Likely the single largest win
in this plan — schedule it FIRST among the code fixes.

Verified defect chain:

1. `scripts/train_base.py:320-334` calls `build_train_loop(...)` with NO
   `profiler=` and NO `profile_sample_every=`.
2. `wiring.py:743-744` then AUTO-CREATES a `Profiler` when none is passed,
   and `profile_sample_every` defaults to `1` (`wiring.py:685`).
3. `Profiler.sync_each_step` defaults to `True` and its `step()` calls
   `torch.cuda.synchronize()` on every invocation
   (`telemetry/profiler.py:119, 178-179`).
4. `run_segment` routes EVERY step through `profiler.step(...)` when the
   cadence is 1 (`training/loop.py:575-582`).

Net effect: the long base run, as wired today, would pay a full device
sync every single step for telemetry nobody consumes at that cadence.

Implementation (No-Knob-Creep-compliant — fix the default, add no flag):

1. `build_train_loop` must stop auto-injecting a per-step synchronizing
   profiler. Profiling becomes explicit injection at the composition
   root: the profile script passes its own `Profiler`; production
   callers that pass nothing get NO per-step sync.
2. Before choosing between "no default profiler" and "default cadence
   50 + sync off", check what actually consumes profiler samples in
   production (watchdog? saturation detector?) and preserve that
   consumer's input — the fix must not starve a real reader.
3. Training-loop profiler sampling stays on a cadence when a profiler is
   injected; per-step sampling remains possible for the explicit profile
   script only.
4. Step telemetry in `train_base.py` stays every 50 steps and must not add CUDA sync beyond already materialized values.

Acceptance:

- Profiler/watchdog tests pass.
- A NEW test locks the wiring default: building the train loop without an
  explicit profiler must not produce a per-step `torch.cuda.synchronize()`
  path.
- Benchmark before/after for this phase alone is recorded (expected the
  largest single delta in the plan).

## 10. Phase P8 - Postponed Work Backlog

These are real topics, but they are not base-run blockers.

1. Factorized-head custom CE.
   Current issue (verified): `lm_head.weight` on the factorized head
   materializes `factor @ proj.weight.T` fresh on every access
   (`model/primitives.py:110-113` via `network.py:164-166`), and it IS on
   the base hot path — base spec has `factorized_emb_rank = 192`
   (`config/base_run.py:32`; the audit said rank128, wrong). Postponement
   is justified by arithmetic: the rebuild is a ~26112×192×320 GEMM,
   well under 0.1% of a training step's FLOPs, and the caching allocator
   absorbs the repeated buffer. Revisit only if the P0 benchmark
   disagrees. Correct fix requires a dedicated factorized CE path, not a
   casual `decode()` rewrite.

2. Mamba-1 scan rewrite.
   Base uses Mamba-2. For growth, the better move is to migrate Lego presets from Mamba-1 to Mamba-2 before optimizing Mamba-1.

3. BatchPrefetcher default wiring.
   Needs RNG-state and resume-byte-exact proof first.

4. `torch.compile`, TF32, cudnn benchmark.
   These are main-run-only performance modes and must be evaluated in a separate deterministic-vs-throughput decision.

5. Test subprocess cleanup.
   Useful for developer speed, not relevant to long base-run throughput.

## 11. Required Verification Before Long Base Run

The long base run may start only when all of these are true:

1. P0 baseline benchmark exists.
2. P1 Mamba-2 fused preflight passes on the actual GPU environment.
3. P2-P7 tests pass.
4. `scripts/check_naming.py` passes.
5. `tests/architecture/test_layering.py` passes.
6. A short GPU benchmark after all fixes exists and is compared against baseline.
7. `scripts/train_base.py --run-dir ...` fresh launch pins its autofit batch plan into the checkpoint.
   (Verified already true at `train_base.py:338-345` — regression check.)
8. `scripts/train_base.py --resume` reuses the checkpointed batch plan and does not re-probe.
   (Verified already true at `train_base.py:272-294` — regression check.)

## 12. Commit Order

Use small commits. Do not mix behavior-preserving kernel work with benchmark tooling.

1. `perf: add base hotpath benchmark gate`
2. `wiring: stop auto-injecting per-step sync profiler` (P7 — biggest confirmed waste, lands first among fixes)
3. `runtime: add mamba2 fused preflight`
4. `optimizer: reduce sf_normuon host syncs`
5. `training: reduce grad guard syncs`
6. `model: cache sparse attention mask`
7. `model: skip dormant masked cross branch`
8. `training: centralize batch device transfer`
9. `docs: record perf preflight closure`

## 13. Stop Rules

Stop and re-plan if any of these happen:

1. A fix changes validation loss beyond floating tolerance in a parity test.
2. Resume byte-exactness breaks.
3. The benchmark regresses by more than 2 percent without a clear reason.
4. Mamba-2 fused preflight fails on the target GPU.
5. Any fix requires a new user-facing flag.

