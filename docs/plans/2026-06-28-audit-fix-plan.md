# Fix plan for the full-project audit (2026-06-28)

Covers every finding in `docs/audits/2026-06-28-full-project-sweep.md` plus the
already-tracked perf backlog and the double-block plan, in ONE ordered roadmap.
Principle: **correctness before perf before hygiene.** Nothing is implemented
until this plan is approved. Each item: fix → gate (how we prove it) → risk.
Items needing a USER DECISION are tagged **[DECIDE]**.

Standing rules for every commit here: real-flow tests only (no new mocks), the 4
gates green (`pytest -q`, `lint-imports`, `check_naming.py`, `--strict-markers`),
GPU-verified where it touches CUDA, explicit `git add <files>`, one logical commit
per fix.

---

## BLOCK 1 — Correctness that blocks the growth campaign (do first)

### 1.1  C1 + M-root: unify the growth optimizer, guarded by a real-flow test
**Problem:** the controller builds its OWN `optim` inside `run()` (growth_controller.py:276);
training steps `train_loop.optimizer` (a different object). Result when growth fires:
base trains (should freeze), grown block never steps (should train).
**Fix:** the controller must operate on the SAME optimizer the loop steps. Make
`GrowthControllerImpl` take/use `train_loop.optimizer` instead of building a local
one at :276 — `register_new_params`, `_refresh_optimizer`, `capture`, `restore`,
and `integrate(optimizer=...)` all use `self._train_loop.optimizer`. Delete the
:276 local build. Confirm `_refresh_optimizer`'s in-place mutation now actually
hits the stepped object.
**Gate (M-root, the prevention — this is the load-bearing part):** a NEW real-flow
growth e2e test that uses a REAL `build_train_loop` (NOT `_StubTrainLoop`), forces
one growth round on a tiny real net, and asserts:
  (a) base-block params are UNCHANGED across the integrate (frozen), and
  (b) the grown block's params DID change (actually trained).
  (c) (embedding_aware optimizer) the rebuilt island-only param-groups STILL route
      the embedding to the AdamW path — i.e. the in-place `_refresh_optimizer` swap
      does not silently re-orthogonalize the embedding. This is the exact
      "looks-wired-isn't" failure this whole audit is about, so assert the ROUTING,
      not merely "params changed".
This test must FAIL on today's code and PASS after the fix. The existing
`test_growth_cycle` / `test_end_to_end` use `_StubTrainLoop`, so their being green
NEVER meant growth worked — keeping them green is necessary, NOT evidence; the new
real-flow test is the ONLY guard that counts. Also keep island-seam /
function-preserving green.
**Risk:** medium — touches the growth hot path AND the embedding-routing partition
across the refresh (verify routing survives, per (c)). The new test is the safety
net; do not weaken island-seam to make it pass.

### 1.2  C2: make the Mamba depthwise conv causal
**Problem:** `model/axes/attention/mamba.py:71` `Conv1d(kernel_size=3, padding=1)` +
`:102 [..., :s]` → `out[t]` reads `in[t+1]` (future leak). Affects the real 25M
hybrid base (6 mamba layers); the current all-softmax toy is unaffected.
**Fix:** left-pad only: `padding=2` (= kernel-1) then keep `[..., :s]` to drop the
extra right context → causal.
**Gate:** a leak test mirroring the SDPA one — perturb a future/target token, assert
earlier-position outputs of a mamba block are byte-unchanged (0.0), past-token change
is non-zero. GPU-run.
**Risk:** low — localized; the existing `[:s]` slice already anticipated this.
**Ordering note:** must land BEFORE any run on the real hybrid base (see 5.1).

---

## BLOCK 2 — Unintended hyperparameters (before trusting any campaign result)

**Consequence to state plainly: the optimizer A/B verdict is NOT yet trustworthy.**
`run_optimizer_ab.py:205` builds the SAME dim128 toy (all-softmax) as the scripts,
and every round ran at weight_decay=0 (H1). The embedding-aware win (+0.184) is
specifically a claim about EMBEDDING treatment, which scales with the embedding
fraction (dim/vocab) — on a dim128 toy the embedding fraction is far larger than on
the real dim320 base, so the margin is likely inflated and possibly direction-shifted.
**Action:** after H1 (correct WD) and the real-base decision (5.1), RE-RUN the
optimizer A/B on the REAL base before treating "embedding-aware" as settled. Until
then the verdict stands ONLY for the toy.

### 2.1  H1: stop silently dropping weight_decay
**Problem:** presets set `weight_decay=0.1` but scripts build the optimizer with
`lr` only → real runs at WD=0.
**Fix:** thread `weight_decay` from the config/preset into the optimizer-factory
`build(...)` calls in `scripts/train.py` and `scripts/grow.py` (and the factory
signatures that don't yet accept it). **[DECIDE]** what the intended value is —
keep the preset's 0.1, or set the value we actually want — since no run has used
it yet, this is a real hyperparameter choice, not just plumbing.
**Gate:** assert the built optimizer's param-groups carry the configured WD.
**Risk:** low (plumbing) but it CHANGES training dynamics — so it belongs before
campaign conclusions, and any prior A/B numbers were at WD=0.

### 2.2  H2: grad_accum — implement or delete **[DECIDE]**
**Problem:** `config.grad_accum=4` has no reader; effective batch = batch_size.
**Option A (implement):** accumulate grads over N micro-steps in `TrainLoopImpl._step`
before `optimizer.step()`; gate with a test asserting the effective update equals an
N×-batch step. **Option B (delete):** remove the field (we already fill the GPU with a
large real batch, so accumulation may be unnecessary).
**Recommendation:** B (delete) — with find_max_batch we size a real large batch, so
fake-batch accumulation adds complexity for no gain. But it's your call.

---

## BLOCK 3 — Latent / path-specific correctness (fix now, cheap; they're real)

### 3.1  H3: adamw island-seam id() double-bug
`optimizer/adamw.py:20` `{id(q) for q in new_params}` re-ids id-ints. Fix: the caller
already passes id-ints, so use `new_params` directly (`if id(p) not in new_params`).
Gate: island-seam test on the AdamW path (base frozen, new trained).

### 3.2  H4: device.py must not silently fall back to CPU
`runtime/device.py:67-70` returns CPU from both branches when cuda is forced but
absent. Fix: raise a clear RuntimeError (honor the "no silent CPU" rule the module
claims to enforce); collapse the dead inner if. Gate: unit test that forcing
`cuda` with `cuda.is_available()==False` raises.

### 3.3  H5: FreezeController / ConsolidationSampler are inert **[DECIDE]**
`step()` is never called; `is_frozen()` never consulted; the sampler has empty
history. This is a FEATURE GAP, not a perf tweak. **[DECIDE]** one of:
  (A) Wire it: call `freeze_controller.step()` in the growth round loop and have the
      optimizer/loop consult `is_frozen()`; feed `append_history()`. Real periodic
      thaw/consolidate. Needs its own real-flow test + design pass.
  (B) Defer explicitly: mark Phase-10b/c periodic-unfreeze as NOT-YET-WIRED in the
      PLAN status matrix and remove the dead construction so it doesn't read as live.
**Recommendation:** B for now (defer + document) — wiring it is a behavior change we
should design deliberately, not bundle into a bug-fix sweep.

---

## BLOCK 4 — Performance (the safe batch + the double-block), AFTER correctness

### 4.1  Safe perf batch (one gated commit) — from `docs/audits/2026-06-28-perf-backlog.md`
Profiler per-step `synchronize` → sync at log/eval boundaries only (NOT blind-off;
watchdog needs timing); `zero_grad(set_to_none=True)`; RoPE cos/sin cache; liger
→ pyproject optional-deps. Gate: full suite green + a quick before/after step-time.

### 4.2  M1: default-path CE inside autocast / M2: loss `.item()` per-step sync
Move the CE under the autocast context (or upcast logits to fp32 explicitly for the
log-softmax) so the default bf16 path doesn't lose accumulation; gate the loss
`.item()` to log/val cadence (sample, not every step). Gate: numerics unit test +
step-time. (perf_fast/Liger path already correct.)

### 4.3  M4: snapshot's unused 2nd full-weight clone
`growth/snapshot.py:116` `_param_data_clones` is dead on the live path (arch_record
always set). Remove it (or gate behind the legacy fallback). Gate: growth-cycle +
rollback byte-exact still green; measure snapshot memory drop.

### 4.4  Double-block Stage 2 (bare-Block base) — from `docs/plans/2026-06-28-double-block-fix-plan.md`
Stage 1 (early-return) already shipped. Stage 2 (bare Block + forward dispatch +
test migration) per that plan. **[DECIDE]** Stage 2 now vs after the first real
growth run — no urgency; lean model is only for the next campaign.

---

## BLOCK 5 — Hygiene / config-truth / docs (last; low risk, high clarity)

### 5.1  M6: scripts build a non-representative toy **[DECIDE — important]**
`scripts/grow.py` / `train.py` build dim128/4-block/all-softmax; the real base is the
dim320/13L 6-mamba hybrid (`mind/model/base.py build_base_model`). So far every
campaign/profile ran a TOY. **[DECIDE]** keep the toy for fast growth-ENGINE tests
(then C2/mamba is latent), OR switch the campaign to the real hybrid base (then C2
MUST be fixed first, 1.2). Recommendation: fix C1 on the toy (fast), prove growth
works, THEN switch to the real base with C2 fixed for the actual training run.

### 5.2  M5: config fields that no code reads
Remove or wire: `RuntimeConfig` (whole dataclass), `TrainConfig.grad_clip`,
`schedule_kind` (skyladder unreachable), `total_steps`, central `amp_dtype` (the
deferred bf16-central cleanup belongs here), `DataPrepPreset.bucket_kind`/
`tokenizer_class`. Each: confirm zero readers, then delete (or wire if intended).
Folds in the earlier "central bf16 cleanup" defer item.

### 5.3  M3: controller global-RNG reseed each round
`growth_controller.py:281` discards a `token_batch_fn` call whose side effect reseeds
the global RNG with a stale offset → identical per-round stochasticity. Fix: drop the
dead call / advance the seed by the live round index.

### 5.4  M7/M8/M9: latent axes, PLAN drift, duplication
M7 (cosmetic post-norm/kerple/differential axes) → document as latent in the axis
docstrings (or fix when selected). M8 → update PLAN §2 tree to post-9.5b reality +
the catalog/detector stubs. M9 → dedupe the cold `block_specs` literal to
`builder.py` (`ModelBuilder().build(config, block_specs=None)`), delete the 3 hand
copies.

---

## STATUS (2026-06-28): Blocks 1-5 COMPLETE

All blocks landed, each red->green gated, full GPU suite green (715 passed, 1
skipped). Commits:
- Block 1: C1 (69f0f87), C2 (aa34646).
- Block 2: H1 (c3e8c9b, b205ff0). H2/grad_accum: deleted (04c03f8) -- now being
  REOPENED as a proper batch+accum system (user decision; see the batch/accum plan).
- Block 3: H3 (fab762e), H4 (9227de4), H5 defer (d62ba5f).
- Block 4: S2/S3/S4 (d7d8251), S1 profiler-sampling (d4c48f0), M1 CE-fp32
  (dff24e4), M4 snapshot-clone (b19d879). 4.4 double-block Stage 2 = D5 deferred
  to post-first-real-growth-run.
- Block 5: M3 RNG-reseed (a111f85), M5 partial config + grad_clip wire (514b5d3),
  M9 block_specs dedupe x4 (fea4dc2, 49cb4d6), M7+M8 docs (c228bfd). 5.1/M6
  toy-vs-real-base = D4 deferred to campaign time. total_steps + central amp_dtype
  folded into the batch/accum commit (touches TrainConfig).

Still pending BEFORE a trustworthy campaign (not part of this audit): re-run the
optimizer A/B on the REAL base at WD=0.1; validate toy growth really works now
that C1 is fixed; the batch/accum system (next).

## The line that frames approval
**Blocks 1–3 are the minimum to a TRUSTWORTHY growth run; Blocks 4–5 are
post-campaign.** So the natural approval is "do 1–3 now → run a correct growth
campaign → do 4–5 (perf + hygiene) after", not greenlighting all 20 items up front.

## Suggested execution order (each block = its own gated commit set)
1. **Block 1** (C1+M-root test, C2) — unblocks real growth.
2. **Block 2** (H1 weight_decay, H2 decision) — correct hyperparameters.
3. **Block 3** (H3, H4, H5 decision) — cheap latent fixes.
4. **Then** validate growth REALLY works on the toy (real-flow), and only then
5. **Block 5.1 decision** (toy vs real base) + **Block 4** perf + **Block 5** hygiene.

## Open decisions for you (consolidated)
- D1 (H1): intended weight_decay value (keep preset 0.1?).
- D2 (H2): implement grad_accum or delete it? (rec: delete)
- D3 (H5): wire the freeze/consolidate cycle now, or defer+document? (rec: defer)
- D4 (5.1): keep the toy for engine tests, or move to the real hybrid base? (rec:
  prove on toy first, then real base with C2 fixed)
- D5 (4.4): double-block Stage 2 now or after the first real growth run? (rec: after)
