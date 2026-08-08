# Findings: Phase & Memory Ablation -- real-corpus verdict (2026-07-09)

> [!NOTE]
> Claim-grade under the PRE-REGISTERED rule in `protocol.md` (written before the
> numbers were seen). Restricted to this setup: 256d x 3L micro-LM, 16.38M real
> tokens/arm, seeds 42-46. Synthetic tasks were PRE-FLIGHT only and decided nothing.

## Verdict: no mechanism clears the gate -- ALL PARKED

| arm | params | final val loss | drop | tok/s | VRAM MB | NaN | knob |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| softmax | 9,063,680 | 6.9480 | 3.2676 | 120,984 | 3,621 | 0 | -- |
| **softmax_wide** | 9,194,495 | **6.9357** | **3.2845** | 117,813 | 3,632 | 0 | -- |
| complex_phase | 9,064,472 | 6.9655 | 3.2542 | 103,355 | 3,863 | 0 | -- |
| hybrid_phase_bias | 9,088,328 | 6.9413 | 3.2781 | 91,287 | 4,249 | 0 | 0.0329 |
| hopfield_m256 | 9,194,753 | 6.9530 | 3.2650 | 121,298 | 3,647 | 0 | 0.0061 |

Paired vs matched control (win = lower final val loss; signs across seeds 42..46):

| arm vs control | per-seed signs | mean delta | 95% CI | verdict |
| :-- | :-- | --: | :-- | :-- |
| complex_phase vs softmax | `+----` (1/5) | -0.0175 | [-0.0383, +0.0019] | **worse-leaning; PARK** |
| hybrid_phase_bias vs softmax | `+--++` (3/5) | +0.0067 | [-0.0080, +0.0215] | **tie; PARK** |
| hopfield_m256 vs softmax_wide | `---+-` (1/5) | -0.0173 | [-0.0314, -0.0031] | **control SIGNIFICANTLY better; PARK** |

## What each result means

1. **The Parameter Illusion strikes again, now on real data.** The best arm overall
   is `softmax_wide` -- the SAME extra parameters spent on plain FFN width beat every
   mechanism. Any future mechanism claim MUST keep this control.
2. **Hopfield memory branch: the cleanest negative.** The capacity-matched control
   beats it with a paired CI that EXCLUDES zero (-0.0173, [-0.0314, -0.0031]).
   At this scale/budget, spending ~131k params on an M=256 associative-memory branch
   is strictly worse than spending them on FFN width. The gate stayed near 0
   (0.006) -- the model barely used the branch.
3. **Hybrid phase bias: alive but not better.** The knob GREW (alpha 0.033 mean
   across blocks -- the model actively uses the phase term), yet the outcome is a
   statistical tie (CI spans 0, signs 3/5) at a 25% throughput cost and +17% VRAM.
   Mechanism is not dead; it just does not pay for itself here. The recorded lr
   caveat applies: phase params shared the mandated-fair lr=3e-4; a tie under this
   protocol is a method result, not a mechanism NO-GO.
4. **Complex/polar phase attention as a REPLACEMENT: consistent with the prior
   parity study -- worse.** 4/5 seeds worse, 15% slower. Together with the
   2026-07-08 strict-parity result, the "replace Softmax with phase/geometric
   scoring" family is now negative on both synthetic and real corpus.

## Costs (measured, not optimized)

- Speed: hybrid 0.75x, complex_phase 0.85x, hopfield 1.00x vs softmax.
- VRAM: hybrid 1.17x, complex_phase 1.07x, hopfield 1.01x.
- Stability: zero NaN/Inf in every arm (bf16 autocast, fp32 loss).

## Fairness verification (why this is trustworthy)

- Init parity unit tests 5/5: hybrid(alpha=0) and hopfield(gate=0) are BIT-IDENTICAL
  to their softmax backbone at step 0; the linear-complex control provably collapses
  to a dot product; attention weight budgets match at 65,536 (synthetic config).
- Real corpus: `data/data.bin` (19.98B uint16 tokens) + held-out `data/dev.bin`,
  read-only memmap; identical per-seed batch plans across arms; shared-trunk init
  bit-copied from the softmax reference; init val loss ~= ln(26112) verified;
  capacity match softmax_wide vs hopfield within 0.003%.
- Per the pre-registered rule, we did NOT escalate steps/scale to manufacture a win.

## Synthetic pre-flight (context only -- decided nothing)

The 2-seed synthetic preflight caught real issues before GPU spend: single-block
induction is unlearnable for every arm (known induction-head depth requirement), and
one complex_phase seed collapsed on brackets (0.51). It ran as a mechanism shakeout;
its numbers are not evidence.

## Disposition (per the backlog flow)

- `complex_phase` (replacement family): **retired** -- negative on both studies.
- `hybrid_phase_bias`: parked as an *interesting negative*; only revisit if a future
  experiment gives phase params their own lr/schedule AND keeps the softmax_wide
  control. Not before the P1 queue (Kalman-memory, BP-refinement) is exhausted.
- `hopfield_m256`: parked; an M-sweep (1024/4096) is a *capacity* question and is
  NOT authorized by this result (the mechanism lost at matched capacity).
- The growth-surrogate / scale-transfer campaign remains the active path.
