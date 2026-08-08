# Phase-0 findings: does optimizer state move the VRAM probe verdict?

Device: RTX 5060 Ti (16 GB). Model: dim320 / 12 layers / V=26112 /
seq_len 2048, perf_fast + bf16 (the fill-VRAM path). All numbers GB,
reserved (the value the probe's verdict uses). `state` = real optimizer
state read from the live `state_dict`.

| batch | family | act_peak | step1_peak | resident_peak | timing_gap | state |
|---|---|---|---|---|---|---|
| 8  | embedding_aware | 1.029 | 1.029 | 1.191 | 0.162 | 0.136 |
| 8  | sf_normuon      | 1.029 | 1.029 | 1.494 | 0.465 | 0.418 |
| 16 | embedding_aware | 1.742 | 1.742 | 1.904 | 0.162 | 0.136 |
| 16 | sf_normuon      | 1.730 | 1.730 | 2.221 | 0.490 | 0.418 |
| 32 | embedding_aware | 3.117 | 3.117 | 3.279 | 0.162 | 0.136 |
| 32 | sf_normuon      | 3.117 | 3.117 | 3.611 | 0.494 | 0.418 |
| 48 | embedding_aware | 4.523 | 4.523 | 4.766 | 0.242 | 0.136 |
| 48 | sf_normuon      | 4.523 | 4.523 | 5.018 | 0.494 | 0.418 |

## Conclusions

1. **The current probe order misses optimizer state entirely (the
   advisor's timing bug, confirmed hard).** `step1_peak == act_peak`
   EXACTLY at every batch >= 8: the throwaway optimizer's state, allocated
   AFTER backward, is absorbed into already-reserved (cached) activation
   blocks, so `max_memory_reserved` does NOT grow. The probe's verdict is
   driven by the activation peak ALONE; the optimizer state -- of ANY
   family -- never enters it. This is the dominant effect and it is
   bigger than the family-shape mismatch we originally focused on.

2. **The real steady-state peak = activation_peak + state.** Measuring a
   SECOND step (state resident during the measured fwd/bwd) recovers the
   true peak. The `timing_gap` (resident - step1) tracks the state size
   and is roughly CONSTANT across batch (it does NOT shrink at fill):
   ~0.16-0.24 GB for embedding_aware, ~0.49 GB for sf_normuon.

3. **State is material in ABSOLUTE terms, not as a fraction.** Because
   the gap is a constant offset, at the fill ceiling (activations scaling
   to ~13 GB) the probe still under-measures by ~0.5 GB for sf_normuon
   and ~0.2 GB for embedding_aware. Near a raised fill target that is the
   difference between FITS and a live OOM.

4. **sf_normuon carries ~3x the optimizer state of embedding_aware**
   (0.418 vs 0.136 GB) -- consistent with 4 buffers (m+v+z+x) vs ~1.5. An
   AdamW-shaped model (~2 buffers) would under-count sf_normuon even if
   the timing were fixed. So the AdamW throwaway is wrong on BOTH axes for
   sf_normuon.

5. **Re-evaluation of the round-4/5 D-2 "AdamW over-count = safe"
   conclusion:** it was incidentally harmless only because (a) the
   current conservative 13.5 GB target (vs the 16 GB card) leaves ~2.5 GB
   headroom that absorbs the under-measure, and (b) embedding_aware's
   state is small. But the premise ("AdamW state is counted, and
   over-counts") is WRONG: per finding 1, the throwaway state is NOT in
   the reserved peak at all. The probe under-measures every family by its
   real state. Today it is masked by the conservative target; it blocks
   safely RAISING the target to truly fill VRAM (the user's goal) and
   makes sf_normuon unsafe at higher targets.

## Decision (Phase-0 gate)

PROCEED with the fix -- do NOT short-circuit to "just add a fixed
margin" (a single margin is wrong: the under-measure differs by
optimizer, 0.16 vs 0.49). The correct, exact, validated fix:

- Use the REAL wiring optimizer (not a throwaway AdamW) so the state
  SHAPE matches production.
- Measure the RESIDENT peak (state alive during the measured fwd/bwd,
  i.e. the second step), which is the true steady-state peak.

This single mechanism fixes the timing bug AND the family mismatch, is
exact per optimizer, needs no hand-maintained byte tables, and is what
`resident_peak` in `code/measure.py` already computes. After it lands,
sf_normuon can be unblocked safely (Phase 3), and the fill target can be
raised with a correct verdict.
