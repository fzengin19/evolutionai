# Perf + Quality plan -- 2026-07-03 (measured)

Long run stopped, GPU free -> the **real kernel profile** two agents could
not obtain was captured. Experiment record:
`experiments/perf/2026-07-03-compile-nockpt-2x/`. This plan contains ONLY
measured levers; no guesses/hope.

---

## 0. Term first: there are TWO different "checkpoints" (do not confuse)

1. **Model save checkpoint** (`ckpt.pt`, periodic disk write). One-time disk
   write; does **NOT** affect step speed. Time- vs step-based interval is
   irrelevant to speed. (Step-based is a reasonable cleanup for resume
   alignment, but it is not a speed lever.)
2. **Activation checkpointing** (`checkpoint_blocks=True` = gradient
   recompute). Re-runs the forward pass during backward. This is what costs
   speed -- and critically it inserts a recompute boundary that **blocks
   inductor (`torch.compile`) from fusing kernels across blocks.** This is
   what the plan removes.

The user's intuition was right: compile *should* give a big speed-up. Proven
with data -- **2.23x** -- but only once activation-recompute is removed.

---

## 1. Measured bottleneck

- Phase: forward 27.8%, **backward 71.5%**, optimizer **0.6%**.
- Kernel: **elementwise/pointwise 52%** (dominant), matmul 10.8%, mamba 5.8%,
  attention 5.5%, norm 5.0%, **cross_entropy 1.2%**, optimizer 0.2%.
- So the bottleneck is neither the vocab-softmax (CE 1.2%), nor the optimizer
  (0.6%), nor the GEMMs. It is **un-fused elementwise HBM traffic in the
  body** -- exactly the "reduce memory traffic without growing the model"
  lever, and it is fusable.

## 2. compile x recompute experiment (mb=32, fresh processes)

| mode | recompute | tok/s | peak |
|---|---|---|---|
| eager | ON | 45 557 | 4.07 GB |
| compile | ON | 45 846 (**+0.6%**) | 3.88 GB |
| eager | OFF | OOM | -- |
| **compile** | **OFF** | **101 763 (2.23x)** | **13.85 GB** |

mb=24 -> 100k, mb=32 -> 101.8k (@13.85GB, VRAM-fill point), mb=40 OOM.
Throughput flat vs batch -> still BW-bound but at a much higher floor. Loss
finite/sane.

---

## 3. SPEED levers (ranked, measured)

### S1 -- HEADLINE (2.23x, quality-neutral, model unchanged)
`torch.compile(net)` + `checkpoint_blocks=False` + `micro_batch ~= 32`.
- **Measured:** 45.6k -> 101.8k tok/s, peak 13.85 GB (fills VRAM), loss
  identical (same math/params/model; compile preserves bf16, recompute
  on/off is mathematically identical values).
- **Coupled constraint:** no-recompute forces mb 138 -> 32 (4.3x smaller).
- **Option:** gradient accumulation ~4-5 (the loop already supports
  `accum_steps`) restores effective batch ~mb138. Optimizer cost is 0.6% so
  accum keeps the 2.23x.

### S2 -- (REJECTED, data) sf_normuon micro-opt: 0.6% of wall. Ceiling 0.6%.
### S3 -- (REJECTED, data) factored CE / vocab: CE 1.2%. Pointless for speed.
### S4 -- (optional cleanup) dead twin-Block: no per-step effect, frees a
little VRAM; may simplify the compile graph; low priority.

---

## 4. QUALITY bugs (user-authorised, independent of speed) -- DONE

Both fixes are INSIDE schedule-free `_SFNorMuonImpl` (NOT a swap to
`EmbeddingAwareNormuonFactory`, which is a different, non-schedule-free
optimizer -- swapping it would destroy the base-eta design). Implemented
2026-07-03, GPU-verified (`experiments/perf/2026-07-03-compile-nockpt-2x/`).

### Q1 -- exclude 1-D params from weight decay
`SFNorMuonFactory.build` previously passed all params as ONE group with
wd=0.05; the step applied `- eta*wd*z` in both the 2-D and **1-D** branches
-> RMSNorm/qk_norm gains + mamba **A_log/D/dt_bias** decayed toward zero
(harmful). **Fix:** param-group split -- 2-D matrices keep wd=0.05, `ndim<2`
params get wd=0.0.

### Q2 -- do NOT Newton-Schulz-orthogonalise the embedding table
Factorized embedding `factor[26112x192]` is 2-D -> hit the NS path.
Orthogonalising a sparse row-indexed lookup table is noise (Bernstein 2024).
**Fix:** route `embed.factor` ONLY (not the dense `proj`, user decision) to
the 1-D SF-AdamW branch via id-membership + a `force_adam` group flag.

**Regression guarantee (verified):** hidden 2-D matrices are BYTE-IDENTICAL
to the pre-fix update (max diff 0.000e+00 over 10 steps). Base eta,
schedule-free X/Y/Z, lr=0.01 -- all untouched. Only 1-D decay and the embed
route change.

---

## 5.A Does schedule-free LR adapt PER-REGION over time? (YES -- from code)

Critical user question: "does the effective LR rise/fall over time per that
region's need, or is every region stuck at a flat base-scaled constant?"

- **Base `eta` is CONSTANT by design** (schedule-free -- no global
  warmup/decay). This is correct and is exactly the "don't tune LR" design.
- **But the effective per-region step is NOT flat**, via three mechanisms:
  1. **Per-region second-moment (v_t).** 2-D matrix: `v_t = b2*v +
     (1-b2)*meancols(P^2)` = per-COLUMN running RMS; `P_hat = P/sqrt(v)`.
     Columns with large historical gradients get smaller steps; the EMA
     EVOLVES over training. 1-D: classic Adam per-element `v_t`.
  2. **Per-matrix RMS-match** (`eta_hat = 0.2*eta*sqrt(mn)/||P_hat||_F`):
     each matrix's update magnitude is pinned to ~0.2*eta (Adam-like stable
     step); direction and relative column scale adapt.
  3. **The "decrease over time" effect comes from AVERAGING, not eta.**
     `X = equal-weight running average of Z` (`c_t=1/t`). Early Z's move a
     lot; as t grows a new Z barely moves the X the model reads -> effective
     learning slows over time (schedule-free's decay equivalent), never
     touching eta.
- **Conclusion: no region is stuck at a need-ignoring flat LR.** Each adapts
  in (a) direction/relative scale via its own second moments, (b) effective
  magnitude-over-time via the running-average X.
- **The two bugs created exactly the "need-ignoring constant" the user
  feared:** Q1 -- the `-eta*wd*z` term pulled 1-D params to zero at a
  constant rate regardless of need. Q2 -- the embedding was orthogonalised
  instead of Adam-adapted. The fixes restore correct need-based adaptation
  for those two regions and touch neither the base eta nor schedule-free
  scaling (NO lr sweep).

## 5. Interactions / risks (sharpened with advisor)

**Framing (do not break the package):**
- **Fusion + recompute-removal = quality-EQUIVALENT** (same math), subject to
  the matched-batch gate in Section 6. "Finite loss on random data" is NOT a
  quality proof.
- **Batch 138 -> 32 = a REAL optimisation change, NOT neutral.** Smaller
  batch = noisier grads but 4.3x more updates over 20B (possibly better). It
  is a quality choice, not a speed side-effect.

1. **DO NOT TOUCH LR (user decision, firm).** Schedule-free NorMuon already
   scales per-region from the base eta (see 5.A) -- the deliberate "don't
   tune LR" design. `lr` is NOT re-swept. `lr=0.01` and the constant-eta
   schedule-free policy stay. If accum is used its rationale is
   "effective-batch preference", nothing to do with lr.
2. **Choose batch on quality grounds.** S1 forces mb 138 -> 32. A quality
   decision: mb=32 single-batch (noisier, 4.3x more updates) vs accum=4-5
   for effective ~138. Schedule-free base-eta scaling is valid either way
   (magnitude RMS-matched; auto-adapts to batch).
3. **Autofit vs pin.** Fill point measured (mb=32 @13.85GB). Pinning
   `micro_batch` is No-Knob-Creep-clean and avoids compiling in the autofit
   probe (expensive). CAVEAT: pin is fragile to free-VRAM contention
   (13.85/16GB). Acceptable on a dedicated GPU + base-first; note it.
4. **Where to wire compile.** Composition root `wiring.py` (S3.8).
   `checkpoint_blocks=False`: the loop's perf_fast branch currently hardcodes
   `True` (line 148) -> a deliberate spec-level change. The growth
   island-split path keeps its own checkpoint logic (passive in base-first).

## 6. Implementation order (base-first)

> **NOTE (user decision):** this phase = SHORT test runs ONLY (~300 steps,
> speed+quality measurement). NO long run. NO lr re-sweep (5.1). G1/G2/G3 are
> not three long runs; they are all short verification measurements.

1. **Q1 + Q2** (optimizer quality fixes) -- DONE, GPU-verified. Byte-identical
   hidden-matrix regression + 1-D-no-decay + embed-Adam-route all PASS. Full
   optimizer/resume/growth suite (63) + naming + layering green.
2. **S1** -- `torch.compile(net)` in `wiring.py`; loop perf_fast branch
   `checkpoint_blocks=False`; spec `micro_batch=32` (+ `accum_steps` if the
   batch decision picks effective ~138). Pin instead of autofit (5.3).
3. **Validation gates (sharpened with advisor):**
   - **G1 -- matched-batch quality-neutral gate (MANDATORY).** On the
     compile+no-recompute side use accum=4-5 to MATCH effective batch to
     mb138, same seed/data, ~300 real-data steps -> loss curves must overlap
     eager-mb138. NEVER compare compile@mb32 vs eager@mb138 (confounds
     compile numerics with the batch change). Check parity on forward AND
     **gradients** (inductor changes reduction order).
   - **G2 -- production-path measurement.** The 101.8k was a hand-written
     single-batch replica; confirm the real `forward_and_loss` + accum loop +
     eval gives **~100k tok/s AND fits VRAM** before commit. Expect 2.23x
     micro-bench -> **~1.9-2.1x** on the real accum+data path.
   - **G3 -- eval recompile churn.** `torch.compile(net)` in `wiring.py` is
     called by eval at `val_batch_size=8` -> a SECOND compile graph separate
     from train mb=32. One-time cache (2 graphs, OK) or churn every 1000
     steps at the train<->eval switch? Confirm; pin eval micro_batch if
     needed.
   - nvidia-smi VRAM-fill + tok/s confirmation; naming/import-linter/layering
     green.
4. **NO lr re-sweep** (5.1 -- schedule-free base-eta preserved).
5. No long run this phase -- separate decision after the user reviews.

## 7. Expected result
- Speed: micro-bench **2.23x**; on the real accum+data+eval path **~1.9-2.1x**
  (45k -> ~90-100k tok/s), quality-equivalent subject to G1.
- Quality: 1-D-decay and embedding-orthogonalisation bugs fixed -> base
  quality improves (independent of speed). DONE.
- Both without growing the model, without changing vocab/dim.

## 8. Disk-checkpoint note (NOT speed, separate topic)
`ckpt_interval_s=1800` disk-save does not affect step speed. Making it
step-based is possible and a reasonable resume-alignment cleanup, but it is
not a speed lever. The only thing slowing the step was activation-recompute
(0.2).
