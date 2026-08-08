# Protocol: Phase & Memory Ablation (last serious GFA-family test)

## Status

DESIGN + RUN. Preliminary; all claims are restricted to this specific synthetic
setup. This is the **last serious GFA-family ablation**, not random tweaking.

## Why this experiment exists (what the prior run established)

The prior run (`2026-07-08-gfa-validation`) showed, under strict parameter parity
(GFA-Split S=13, 64,528 params vs Softmax 65,536):

- Softmax >= distance/cos GFA on bracket nesting (0.9422 vs 0.9311 test acc), and
  the prior findings only reported **marginal** CIs that overlap heavily -- the
  "Softmax wins" claim was never shown to be **paired-significant**.
- distance/cos GFA is 3.2-3.5x slower in training and OOMs at L=2048.
- GFA attention is structurally **softer** (entropy 2.59 vs 1.99, max weight 0.91
  vs 0.98): a bounded `amp * cos` score cannot concentrate like an unbounded dot
  product -- a real disadvantage on tasks that reward sharp matching.
- Induction was dead for ALL arms (~3x random, retrieval ratio < 1.0): the task
  did not discriminate, so it told us nothing about any mechanism.

Conclusion carried forward: **"replace Softmax with distance/cos GFA" is not
proven and is likely worse at matched params.** This experiment tests a different
hypothesis -- that the useful part of the idea is *phase* / *associative memory*
added to Softmax, not a replacement of it.

## Hypotheses (falsifiable)

- **H-A (complex/phase attention):** a non-collapsing polar complex score
  `Re(sum_c z_q conj z_k) = sum_c A_q A_k cos(dtheta)` is at least competitive with
  Softmax at matched params on associative recall, without being strictly worse on
  bracket nesting.
- **H-B (phase bias, low-risk):** `logits = qk_logits + alpha * phase_bias` with
  `alpha` init 0 (exact Softmax at step 0). If phase helps, `alpha` grows and acc
  beats a **capacity-matched** Softmax; if not, `alpha` stays ~0 and acc ties. This
  is the paradigm-aligned test: a function-preserving superset can only help.
- **H-C (Hopfield memory branch):** a separate memory branch on ONE layer, residual
  gate init 0 (function-preserving), beats a **capacity-matched** Softmax on
  associative recall. Lead with M=256 (param-fair); large-M is a *separate* "does
  raw capacity help" question, not evidence the mechanism helps.

## Fairness controls (the two sins we must not repeat)

1. **The Parameter Illusion.** Every mechanism is compared to a Softmax control
   given the **same total parameter budget**. Because B and C are function-
   preserving *supersets* of Softmax (they contain Softmax at alpha=0 / gate=0),
   the honest control is not bare Softmax -- it is Softmax handed the identical
   extra budget spent neutrally (a widened FFN: `ffn_extra_params`). "Mechanism
   helps" must mean "beats the same params spent on plain capacity."
   - ComplexPhase is tuned to match the 65,536 attention budget near-exactly
     (C=8 complex dims, head_dim_v=16 -> 65,536).
   - Hybrid / Hopfield report EXACT counts; their non-trivial overhead is matched
     by the widened-FFN Softmax control.
2. **Deck-stacking task suite.** Bracket nesting rewards sharp dot-product matching
   -- the one thing phase/cos is structurally bad at. Testing phase/memory only
   there is testing swimming on dry land. So the suite is **repaired**:
   - **Induction / associative recall (REPAIRED):** small vocab (<= 40), enough
     epochs (>= 25) so it is actually learnable. This is Hopfield's and relative-
     phase's home turf; retrieval-ratio is a **primary** metric here.
   - **Bracket nesting (KEPT):** the sharp-matching task; shows the honest trade-off.
   - **TinyLM (KEPT, null-control):** saturated/equal in the prior run; kept only to
     confirm no regression.

## The promotion gate: real_corpus_lm (this DECIDES; synthetic does not)

The synthetic suite above is **PRE-FLIGHT ONLY** -- it catches broken mechanisms
(non-finite, catastrophic collapse, dead knobs, unfair params) cheaply. It does NOT
decide whether a mechanism helps EvolutionAI language modeling. That decision is made
by `real_benchmark.py`, a micro-LM trained on the project's ACTUAL token stream.

- **Data:** `data/data.bin` (uint16, 19.98B tokens, next-token = shift by one -- the
  exact `MemmapCorpus` format), held-out val from `data/dev.bin`. Read-only memmap;
  no evolutionai import. Train windows sampled from the first 2B tokens (warm cache),
  deterministically per seed.
- **Shared batch plan:** every arm sees the SAME train window starts in the SAME
  order and the SAME fixed held-out val batches (per seed). The toy `TinyLMDataset` is
  NOT evidence for real LM quality.
- **Setup (first pass):** dim=256, 3 blocks, 8 heads (head_dim 32), seq_len=256,
  batch=32, 2000 optimizer steps == 16.38M tokens/arm (report TOKENS, not epochs),
  AdamW lr=3e-4 warmup=100 wd=0.1 grad-clip=1.0, bf16 autocast, tied embeddings,
  GPT-2 std-0.02 init (init val loss ~= ln(26112) ~= 10.17, verified). ~9.06-9.19M
  params/arm.
- **Seeds:** 42..46 (5). At n=3 the paired bootstrap degenerates to "all agree in
  sign"; 5 seeds give the verdict teeth. The PRIMARY readout is **per-seed delta sign
  consistency** across all 5 seeds; the bootstrap CI is reported but not the sole
  arbiter at this n.
- **Metrics/arm:** initial & final val loss, val loss drop at matched tokens, early &
  late train-loss slope, area under train-loss curve, tokens/sec, peak VRAM,
  NaN/Inf count, learned alpha/gate (mean across blocks).
- **Fairness:** same tokens (NOT wall-clock; wall-clock reported separately), same
  data order, same optimizer/lr/warmup/wd, shared-trunk init bit-copied from the
  softmax reference; param budget reported + capacity-matched `softmax_wide` control
  for Hopfield (verified match within 0.003%).

### Pre-registered verdict rule (written BEFORE seeing the 2000-step numbers)

A mechanism is **PROMOTED to the optional scale-1 (~5M) pilot stage** only if, at
matched tokens, it improves real_corpus_lm **final val loss OR late train-loss slope**
with the (final_val_loss delta vs its matched control) **sign-consistent across ALL 5
seeds** AND acceptable speed/VRAM (not catastrophically slower/OOM vs softmax).

Otherwise -- including the *expected* outcome that 16.38M tokens on a 9M bilingual
model lands in the high-loss fast-descent regime where deltas are small and seed-noisy
-- the mechanism is **PARKED as an interesting negative result**. We do NOT escalate
steps or scale to manufacture a win, and we do NOT over-read a small delta. A tie is a
pre-authorized, legitimate outcome.

**lr caveat (recorded, not acted on):** the phase params (tanh*pi, softplus) have
different gradient scales than dot-product QK; the mandated-fair single lr=3e-4 may
underserve them. Per the CLAUDE.md principle, a phase-arm TIE is a *method* question
("might need its own lr / longer horizon"), NOT a NO-GO on the mechanism. The fair
protocol's lr is fixed here; a follow-up would tune it -- it is not tuned in this run.

## Primary readouts (synthetic PRE-FLIGHT)

1. **Paired** differences vs the matched control, with percentile bootstrap 95% CI
   over the shared seeds (CRN: identical data/order/init per seed). A mechanism
   "wins" only if the paired CI of (mechanism - matched_control) excludes 0.
2. **Knob growth** for B and C: does `alpha` / `gate` move away from 0, per seed?
   A function-preserving module that never moves its knob is inert (no harm, no
   help) -- that is itself a result.
3. **Init bit-parity** (unit-tested): at step 0, Hybrid(alpha=0) and Hopfield(gate=0)
   produce output bit-identical to their Softmax backbone; the linear-complex
   control ties Softmax within paired noise (a harness-fairness sanity check -- if
   it does NOT tie, the harness has an unfairness bug).
4. **Phase diagnostics** (ComplexPhase): phase L2 norm, phase circular variance,
   phase collapse (circular concentration R), attention entropy, max final-query
   weight.
5. **Speed / VRAM** measured and reported, NOT optimized. The fp32 cost is a known
   cost, not the question.

## Configuration

- dim=128, num_heads=8, one MiniTransformerBlock (attn + FFN), sinusoidal pos.
- Seeds: 42..56 (15) for the claim-grade run; a 2-seed preflight verifies
  correctness, init-parity, and timing first.
- Optimizer AdamW lr=1e-3 wd=0.01, grad-clip 1.0, CRN shared init via bit-identical
  copy of shared (embed/ffn/head) weights from the Softmax arm per seed.
- Arms: `softmax`, `softmax_wide_ffn` (capacity-matched control), `complex_phase`,
  `complex_linear_ctrl` (collapse sanity check), `hybrid_phase_bias`,
  `hopfield_m256`. Large-M Hopfield (1024) is a separate capacity probe.

## Non-goals

- Not re-litigating whether "growth can help" (it can, by construction for B/C).
- Not optimizing GFA kernels.
- Not claiming any winner beyond this synthetic suite.
