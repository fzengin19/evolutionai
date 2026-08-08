# Growth Paradigm Pareto Campaign -- pre-registration (Stage 0 harness)

- **Topic:** growth_paradigm / pareto (Faz-10 paradigm campaign Stage 0)
- **Date registered:** 2026-06-29 (BEFORE the conclusive run -- pre-registration per plan §6)
- **Plan authority:** `docs/plans/2026-06-29-faz10-campaign-plan.md` (this protocol locks the §6 knobs and §2.6 fair-comparison protocol)
- **Architecture authority:** `PLAN_EVOLUTIONAI_REBUILD.md` §3.9-A (experiments lane may import `evolutionai/`; reverse is FORBIDDEN)
- **Status:** Stage 0 harness + protocol -- acceptance gates Stage 1 (stability) and Stage 2 (paradigm gate)

## 1. Question (verbatim from plan §1)

Does a growth engine that starts small, grows at saturation, and freezes
its base beat a from-scratch-big baseline on the **compute-vs-loss
curve** -- where x-axis = cumulative training FLOPs (NOT tokens)? Stage-0
delivers the harness that produces that curve; Stage-2 evaluates it.

Why FLOPs and not tokens: growth is a compute-efficiency play. The grow
arm is SMALL early (4 layers), so at matched tokens it has less capacity
and shows higher loss -- a tokens axis would falsely kill growth for the
exact reason it is supposed to win. Tokens axis and compute axis can give
OPPOSITE verdicts.

## 2. Three non-negotiables (plan §2)

1. **Baseline = FROM-SCRATCH at the grown end-state's EXACT params (P) +
   tokens (T).** The baseline is built from the grow arm's literal end-
   state `ArchitectureRecord` (same blocks/gates/dock -> EXACT same P --
   not a hand-built "6-layer model"). Reference: arXiv 2511.04981.
2. **LR-confound control.** Campaign optimizer = `sf_normuon`
   (schedule-free, constant eta). It removes the LR schedule entirely, so
   there is no warmup/decay kick to confound grow-vs-baseline. Both arms
   use the IDENTICAL constant eta; the optimizer is a CONTROLLED variable
   (same in grow + baseline) so it cancels out of the comparison.
3. **Pre-registration** of every knob in §6 BEFORE the conclusive run,
   in this protocol.md.

## 2.5 Growth-method correctness (plan §2.5 -- gating prerequisites)

A wrong growth method gives a false NO-GO, so the campaign is invalid if
either prerequisite is unmet:

- **Efficient frozen-base backward (REQUIRED for a fair compute test).**
  Freeze the base by `requires_grad=False` AND detach / `no_grad` the
  frozen-base sub-forward so autograd does not build its graph ->
  backward traverses ONLY the new trainable blocks. Requires grow-by-
  TOP-stacking (new blocks downstream of the entire frozen base). Verify
  the saving empirically (per-step VRAM + wall-time + FLOP drop) before
  trusting any Pareto number. Implementation must preserve byte-exact
  invariants (`tests/integration/training/test_island_seam.py`,
  byte-exact resume test, dock identity-check).
- **Pre-registered growth RECIPE.** Pin: (i) what grows (1 transformer
  block per saturation signal -- AlternatingLegoRecipe cold/warm cycle),
  (ii) WHERE (top-stack), (iii) params added per round + the end-state
  param count, (iv) function-preserving init (new block starts at
  identity/zero -- the dock identity-check at
  `growth_controller._identity_check` MUST pass byte-exact), (v)
  integration ramp (`mask_ramp`). Function-preservation is asserted by
  the existing identity-check before any round counts.

## 2.6 Fair-comparison protocol (verbatim -- this IS the experiment)

Both arms, identical conditions: sf_normuon (schedule-free, constant eta
= 0.01 from the dim320 A/B), bf16, dim 320 / head_dim 64 / 5 heads /
ffn x4 / vocab 26112 / seq_len 2048, autofit VRAM-fill to 14 GB,
STATIONARY archive corpus, fixed seed/CRN, same val set.

**Grow arm:** start dim320 / **4 layers** (~15M params). Lego = 1
transformer block (AlternatingLegoRecipe). Efficient frozen-base
backward ON. Train; dock 1 Lego per saturation signal (4->5->6). STOP
at the 3rd-Lego signal (2 Legos docked + trained). Record at stop:
**P** (exact param count, from the end-state ArchitectureRecord), **T**
(tokens consumed), wall-clock, cumulative FLOPs, and the full per-step
FLOPs-vs-val-loss curve.

**Baseline arm:** build the grow arm's ACTUAL end-state ArchitectureRecord
(same blocks/gates/dock -> EXACT same P -- not a hand-built "6-layer
model"), random init, all-trainable. Train on EXACTLY T tokens,
sf_normuon. Record wall-clock, FLOPs, and its full FLOPs-vs-loss curve.

**Two metrics:**
1. **QUALITY** = `val_loss(grow @ stop)` vs `val_loss(dense @ T)` at
   matched (P, T). Bar: grow >= dense OR only very slightly below.
2. **SPEED** = wall-clock + cumulative FLOPs, grow vs dense. Expect grow
   much faster (small-early-model + island-only backward).

**Five guards (plan §2.6 advisor):**
1. Log the FULL FLOPs-vs-loss CURVE for both arms, not just the endpoint.
2. Parity on quality is a PASS, not a failure -- and do NOT over-read it
   (this scale is embedding-dominated; the QUALITY axis is underpowered
   here; the SPEED axis is the real signal).
3. Verify T is big enough that dense-at-T is non-trivially trained
   (dense val-loss at T well past initial descent).
4. Dense = the grow arm's literal end-state ArchitectureRecord (exact P),
   enforced by the harness, not a hand-specified shape.
5. Verify the DENSE arm is stable at eta = 0.01 in Stage 1.

## 3. Stage-2 protocol spec (verbatim -- what the Stage-2 run must satisfy)

### 3.1 Scale
- **Model width:** dim 320
- **Grow START depth:** 4 blocks (~15M params)
- **Grow END / baseline:** 6 blocks = grow arm's literal end-state
  `ArchitectureRecord`, exact P ~18M. STOP at the 3rd-Lego signal
  (2 Legos docked + trained).

### 3.2 Arms
- **Grow arm:** `scripts/grow.py --dim 320 --layers 4 --rounds 2
  --warm-steps 2000 --grow-steps 1000 --optimizer sf_normuon
  --batch-size 4 --target-vram-gb 14.0 --data <DATA> --dev <DEV>
  --perf-fast --telemetry-jsonl <OUT_DIR>/grow.jsonl --seed 42
  --checkpoint-dir <OUT_DIR>/grow_ckpt`.
- **Baseline arm:** `scripts/train.py --dim 320 --layers 6 --steps <T>
  --optimizer sf_normuon --fill-vram --target-vram-gb 14.0 --data-dir
  <DATA> --dev <DEV> --perf-fast --telemetry-jsonl
  <OUT_DIR>/baseline.jsonl --seed 42 --ckpt-dir <OUT_DIR>/baseline_ckpt`,
  where T = the grow arm's recorded cumulative token count.

### 3.3 Verdict axis (PRIMARY)
- **x-axis = cumulative training FLOPs** (deterministic; the harness
  computes it per step from `tokens * params_active * (1 + bwd_factor)`,
  where `bwd_factor` reflects that a frozen-base step only backprops the
  trainable island -- §2.5). The grown model must **Pareto-dominate**
  from-scratch-big on `(cumulative_FLOPs, val_loss)`: never worse at
  matched FLOPs, AND reaches each target loss with fewer FLOPs (the
  speedup).
- **Secondary = wall-clock** (sanity; should track FLOPs).
- **Tokens = data-efficiency readout only, NOT the verdict.**

### 3.4 GO/NO-GO rule
- **PASS** iff (a) `val_loss_grow_end <= val_loss_baseline_end + 1e-3`
  AND (b) `flops_speedup_at_end_loss >= 0.15`. ELSE **FAIL**.
- `flops_speedup_at_end_loss = (flops_total_baseline - flops_total_grow)
  / flops_total_baseline`, measured at the lowest `val_loss` both arms
  achieved (interpolating on FLOPs if necessary).
- **Threshold:** `threshold_flops_speedup = 0.15` (15% FLOP-speedup to
  the near-PLATEAU target loss; NOT the first/easy target -- early
  speedup does not predict plateau-region dominance).

### 3.5 Stage-0 acceptance (this PR)
- Harness runs both arms on a TINY budget (e.g. `--layers 4`,
  `--rounds 1`, `--warm-steps 20`, `--grow-steps 10`, a few hundred
  steps baseline) end-to-end, produces all 3 result files
  (`grow_curve.csv`, `baseline_curve.csv`, `pareto_verdict.json`), and
  the verdict logic is unit-tested on synthetic curves. No GPU-hours yet.

## 6. PRE-REGISTRATION KNOBS (verbatim from plan §6)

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

## 7. Verdict logic (machine-checkable)

The harness `code/run_pareto.py` implements the §3.4 rule:

```text
verdict = "PASS" iff
    (val_loss_grow_end <= val_loss_baseline_end + 1e-3)
    AND (flops_speedup_at_end_loss >= 0.15)
else "FAIL"
```

Where:
- `val_loss_grow_end` = the lowest `val_loss` recorded on `grow.jsonl`
  (the grow arm's `val` events, post the last round).
- `val_loss_baseline_end` = the lowest `val_loss` recorded on
  `baseline.jsonl`.
- `flops_speedup_at_end_loss` = `(flops_total_baseline -
  flops_total_grow) / flops_total_baseline` measured at the lowest
  `val_loss` both arms achieved (interpolating on FLOPs if necessary).

## 8. Output contract (what the harness writes)

`results/`:
- `grow_curve.csv` -- columns `step, cum_tokens, cum_FLOPs,
  wall_clock_sec, val_loss`.
- `baseline_curve.csv` -- same columns.
- `pareto_verdict.json` -- schema_version "0.1" + per-arm totals +
  `flops_speedup_at_end_loss` + `never_worse_at_matched_flops` +
  `verdict` + `threshold_flops_speedup` + `notes`.
- `batch_plan.json` -- autofit-chosen batch plan; written on first run,
  read on subsequent runs (re-running is idempotent + reproducible).

## 9. FLOP accounting (the formula)

Per-step FLOPs:

```text
flops_step = tokens_this_step * params_active * (1 + bwd_factor)
```

- `params_active` = full net params for that round (pre-grow round =
  the grow arm's start-size; each subsequent round = start + N*Lego).
- `bwd_factor` = the standard transformer ratio. For the **grow arm**:
  pre-§2.5 `bwd_factor = 1.0` (placeholder; update after §2.5
  measurement lands). For the **baseline arm**: `bwd_factor = 2.0`
  (fwd + bwd, standard).
- `cum_FLOPs` = running sum of `flops_step` per event timestamp.

If exact FLOP accounting is fiddly, a defensible proxy per plan §3 is
`active_layers * tokens` for forward + the trainable fraction for
backward. The formula above is what `run_pareto.py` implements; pin in
findings.md once §2.5 lands.

## 10. CLI surface (Stage-0 harness)

```bash
python3 experiments/growth_paradigm/2026-06-29-pareto/code/run_pareto.py \
    --dim 320 --start-layers 4 --end-layers 6 \
    --warm-steps 2000 --grow-steps 1000 --rounds 2 \
    --batch-size 4 --target-vram-gb 14.0 \
    --data ./data --dev ./data/dev.bin \
    --out-dir ./experiments/growth_paradigm/2026-06-29-pareto/results \
    [--tiny]
```

`--tiny`: substitutes `--warm-steps 20 --grow-steps 10 --rounds 1
--baseline-steps 50` for fast acceptance runs. Stage-0 acceptance uses
`--tiny`.

## 11. Out of scope for this protocol

- Building engine FEATURES beyond Stage P (sf_normuon in-loop fix) +
  §2.5 (efficient frozen-base backward). The rest of the engine is built.
- Freeze-consolidation / watchdog / naming on the campaign path.
- More toy unit tests for items Stage 2 exercises live.
- Calling "Faz 10 done" on a green engine without the baselined Pareto win.
- This PR delivers ONLY the Stage-0 harness + this protocol.md. Stage-1
  (stability check), Stage-2 (paradigm gate), Stage-3 (multi-day
  campaign) are follow-on tasks.