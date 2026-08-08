# Full-project audit sweep (2026-06-28)

Five parallel read-only auditors swept the codebase (model / training / growth+orch
/ data+infra+scripts / cross-cutting-standards). Every CRITICAL and HIGH finding
below was then RE-VERIFIED by hand against the code (the auditors can be wrong).
Severity is the verified severity. No fixes applied yet — analysis only.

Marking: **[V]** = I verified it myself against the code. **[A]** = auditor-flagged,
grep/trace looks right but I did not re-read every line.

---

## CRITICAL (correctness; block the real campaign)

### C1 [V] Growth trains the WRONG optimizer — grown blocks never update, base never freezes
`growth/growth_controller.py:276` builds a LOCAL `optim = self._optimizer_factory.build(net, new_params=None)`.
The live training step runs `train_loop.run_segment()` → `train_loop.optimizer.step()`,
and `scripts/grow.py` sets `train_loop.optimizer = session.optimizer` (a SEPARATE
object built in `wiring.build_graph`). During integrate, `mutation/integration/mask_ramp.py:85`
registers the new block's params to the controller's local `optim`, and
`growth_controller._refresh_optimizer:560` mutates that local `optim` in place
("...so the TrainLoop-side references stay valid" — but the local optim is NOT the
TrainLoop's optimizer). Net effect when growth fires: `run_segment` steps
`session.optimizer` whose param-groups are the original full list (new_params=None)
→ the BASE keeps training (island-seam violated) and the freshly-grown block's
params (only in the local optim) are NEVER stepped. The whole grow mechanism is inert.
- This is the OPTIMIZER analogue of the already-fixed two-NET bug. The fix made
  `train_loop.net = session.net`; the optimizer was never unified.
- **Why it slipped:** every growth/orchestration e2e test substitutes a constant-loss
  `_StubTrainLoop`, so no real-flow test ever steps the real optimizer (see M-root).
- Fix direction: the controller must USE `train_loop.optimizer` (don't build a second
  optim at :276), so register_new_params + _refresh operate on the stepped object.

### C2 [V] Mamba depthwise conv is NON-causal (1 future-token leak)
`model/axes/attention/mamba.py:71` `nn.Conv1d(dim,dim,kernel_size=3,padding=1,groups=dim)`
then `:102` `self.conv1d(x)[..., :s]`. With kernel 3 / padding 1 the output is already
length s (the `[:s]` slice is a no-op) and `out[t] = w0·in[t-1]+w1·in[t]+w2·in[t+1]`
— each position reads the NEXT token. Same class as the SDPA causal leak we fixed.
Causal form needs `padding=2` then `[..., :s]`. The dead slice betrays the original
causal intent.
- Scope: the CURRENT toy campaign model is all-softmax (no mamba), so this does NOT
  affect the toy run — but it corrupts the REAL 25M hybrid base (6 mamba layers).

---

## HIGH

- **H1 [V] weight_decay silently dropped.** Presets set `weight_decay=0.1`
  (config/train.py:18) but `scripts/train.py` / `grow.py` build the optimizer with
  `lr` only; `grep weight_decay scripts/` is empty; NorMuon default is 0.0. Real runs
  train at WD=0 — a regularizer the config claims is on.
- **H2 [V] grad_accum never implemented.** `config/train.py:17 grad_accum=4` has zero
  readers; `_step` does one fwd/bwd/step. Effective batch = batch_size, not ×4.
- **H3 [V] adamw island-seam id() bug.** `optimizer/adamw.py:20` `{id(q) for q in new_params}`
  takes id() of the id-int VALUES the caller already passed (`_refresh_optimizer:555`
  sends `set(id(p) ...)`), so it never matches → `old`=all, `new`=[] → base not frozen
  on the AdamW path. (NorMuon path uses `id(p) in new_params` directly and is correct;
  AdamW is the less-common path, but the bug is real.)
- **H4 [V] device.py silent CPU downgrade.** `runtime/device.py:67-70`: forcing
  `EVOL_DEVICE=cuda` on a CUDA-less host returns CPU from BOTH branches (inner if is
  dead) with no error — violates the project's "no silent CPU" rule the module claims
  to enforce. Latent on this box (CUDA present).
- **H5 [A] FreezeController + ConsolidationSampler are fully inert.** `freeze_controller.step()`
  has zero callers; `is_frozen()` is never consulted by the loop/optimizer;
  `RoundHistoryConsolidationSampler` is built with empty history and `append_history()`
  is never called → `sample()` always returns []. The Phase-10b/c periodic
  thaw/consolidate deliverable has no runtime effect. (Extends the known step()-gap.)

---

## MEDIUM (verified-spot / auditor-flagged)

- **M1 [V] default-path CE runs outside autocast.** `training/loop.py:108-110` autocast
  wraps only the forward; `loss_fn(...)` at 113-123 runs after the context exits → on a
  bf16 run the V=26112 cross-entropy runs in bf16 (loses fp32 log-softmax accumulation).
  perf_fast (Liger FLCE) upcasts internally and is unaffected; the default path + eval
  are affected.
- **M2 [V] per-step host sync in the loss.** `training/losses.py:105` `float(scalar.item())`
  every forward forces a GPU→CPU sync regardless of log cadence (the exact sync the
  NorMuon launch-cost fix removed). Both train and eval.
- **M3 [A] controller reseeds global RNG every round.** `growth_controller.py:281`
  calls `token_batch_fn(seed+rounds)` (result discarded) whose side effect is
  `torch.manual_seed`, re-pinning the global RNG each round; `rounds` is the stale
  resume value (never incremented in-loop) → every round's stochasticity is identical.
- **M4 [A] snapshot stores a 2nd full weight clone never used on the live path.**
  `growth/snapshot.py:116` `_param_data_clones` (full-model clone) on top of the
  state_dict deepcopy; consumed only in the pre-Phase-8 fallback (arch_record is None),
  never on the live path → ~2× snapshot memory per grow round.
- **M5 [A] config layer drifted from the real path.** Dead/never-consumed fields:
  `RuntimeConfig` (whole dataclass — device/precision/compile_mode/empty_cache_every_n_steps),
  `TrainConfig.grad_clip` (loop uses hardcoded max_norm), `schedule_kind` ("skyladder"
  unreachable — scripts always build Wsd), `total_steps`, `amp_dtype` (scripts hardcode
  "bf16"), `DataPrepPreset.bucket_kind`/`tokenizer_class`. The presets advertise knobs
  the real path ignores.
- **M6 [A] scripts profile/train a non-representative toy.** `scripts/train.py` `_build_model`
  is dim128/4-blocks/all-softmax and claims "identical to production"; the real base is
  the dim320/13L 6-mamba hybrid. `run_profile.py` uses seq=64/AdamW/full-logits/vocab=26000
  (real 26112). Campaigns + profiles do not run the real architecture.
- **M7 [A] norm_kind is partly cosmetic.** `block.py:77` always wires pre-norm;
  post_rms/deep/sandwich norm axes don't realize "norm after residual" (DeepNorm's
  alpha/beta/n_sublayers are dead). `position="kerple"` provides ZERO positional signal
  (attn_bias has no consumer). differential attention concatenates instead of subtracting
  (documented Phase-2 proxy). These are latent until those axes are selected.
- **M8 [A] PLAN §2 "finished-state tree" lists deleted files** (tournament/probe/triage/
  sampling/growth_trainer + catalog as a real impl) — drifted from the post-9.5b reality.
- **M9 [A] cold block_specs literal duplicated in 4 places** (builder.py canonical +
  train.py + run_profile.py + wiring.py hand-rebuild) → drift risk.

---

## ROOT systemic finding

**M-root [V] The growth e2e tests mock the train loop.** `_StubTrainLoop` (constant loss)
is used across `test_end_to_end` / `test_val_loss_signal` / `test_growth_cycle`, so the
"wrong net/optimizer is trained" class of bug has NO real-flow guard. This is why both
the two-NET bug (fixed) AND C1 (two-optimizer, open) slipped through a green suite. The
highest-leverage fix is a real-flow growth e2e test that actually steps the optimizer and
asserts (a) base params frozen during a round, (b) grown-block params changed.

## Already-known (tracked elsewhere, not re-counted)
double-block 2x (Stage 1 done), profiler per-step sync, eval full-logits, prefetch unused,
RoPE recompute, zero_grad set_to_none, checkpoint sync-copy, liger packaging — see
`docs/audits/2026-06-28-perf-backlog.md` and `docs/plans/2026-06-28-double-block-fix-plan.md`.

## Tally (NEW findings): 2 critical, 5 high, 9 medium + 1 root. Verified-by-hand: C1,C2,H1-H4,M1,M2,M-root.
