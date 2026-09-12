# Compute-path amendment — the vocabulary control runs on a cheaper path

`binding_recombination_compute_path_amendment`, 2026-09-12. Amends
`preregistration_c.md` §8, `preregistration_d.md` §3 and
`preregistration_vocabulary_control.md` for the four control arms only.
Written and committed before any control corpus is generated and before any
control cell is trained, so nothing here is chosen with a result in view.

The control was costed at 5.04 h of GPU training (44 runs of 20,000 steps) plus
0.68 h of generation and 0.70 h of measurement. This amendment changes **how**
those runs are computed, never what they compute: the corpus, the grammar, the
cells, the model shapes, the parameter counts, the batch size, the step count,
the schedule, the seeds, the learning-rate rule and every gate are untouched.

## 1. Exact — the batch is as wide as the longest scene

`instrument.STREAM_WIDTH = 4 * max(F) + 6 = 38`, replacing the model's
`MAX_SEQ_LEN = 64` wherever a `SceneStream` is built (`train_grid.py`,
`measure.py`).

The longest scene is `<bos>` + `4F` fact tokens + `? r o => -> a`, which at
`F = 8` is 38 tokens, so `x` is 37 wide. C §8 derives `1 + 4*8 + 4 = 37` and is
one short: the 38th token is the answer itself. 38 is the exact minimum.

This is exact, not an approximation. Attention is causal, padding is on the
right, and every padded target carries `ignore_index`, so no position below 37
can read or be scored against a trailing pad. **Proof, on real trained
weights:** `size_b_seed2`'s frozen checkpoint scored over all 32,000 dev scenes
at width 64 and at width 38 gives `max |p64 - p38| = 0.000e+00` and 0 argmax
disagreements out of 32,000 — bit-identical, not merely close.

The model's `max_seq_len` **stays 64**. Position is RoPE, which has no learned
table, so the parameter counts of §8 (542,464 / 4,231,168 / 14,211,840) are
unchanged and every earlier number remains comparable.

`SceneStream` now refuses a scene longer than its width rather than failing
later as an array-shape error.

## 2. Declared numerics change — TF32 and bf16 autocast, training only

In the training process only (`train_grid.py:main`):

- `torch.backends.cuda.matmul.allow_tf32 = True`, `torch.set_float32_matmul_precision("high")`
- `precision_ctx = PrecisionContext(kind=BF16, scaler_enabled=False, scaler=None)`,
  passed to `TrainLoopImpl` through its existing argument.

TF32 is a process-global torch flag, so it also covers the calibration
`exact_loss` that selects the learning rate — the rule itself (lowest exact
held-out loss, exact tie to the smaller rate) is unchanged, and it is applied
identically in all four arms.

**`measure.py` runs in its own process and is not touched by either flag.** The
frozen dev distributions of every arm are computed in the same fp32 as
`arm_observed`'s were, so the diagnosis surface is comparable across the old and
new paths.

This is a real numerics change and is declared as one. The defence against it
is `arm_observed_replicated`, which was already in the design: it repeats
`arm_observed`'s generator exactly and now also runs on the new compute path, so
a path effect large enough to matter shows up as a disagreement between
`arm_observed` and its replication, in the same table as the vocabulary effect.
`arm_observed` itself is **not** retrained; its numbers stay as measured.

The eleven old-path results already in
`results/arms/arm_observed_replicated/training/` (two calibration runs, one
`size_a_seed0` cell, their checkpoints and manifest) are moved to
`training_w64_fp32_aborted/` rather than deleted, and the arm retrains from
scratch — the grid driver skips any cell whose result file exists, so leaving
them would have chosen the learning rate on one path and trained the grid on
another.

## 3. Generation runs four at a time

The four arms write to four directories and share no state, so
`run_vocabulary_control.sh` generates all four corpora concurrently on the host
before the first training run starts. No GPU run overlaps another: "one
measured run at a time" is unchanged for everything that touches the device.

## 4. What this costs, measured

Per 20,000-step run, wall seconds, same GPU, same batch:

| | old (w64, fp32) | new (w38, TF32+bf16) | |
|---|---|---|---|
| size_a | 117 | 104 | 1.13x |
| size_b | 313 | 175 | 1.79x |
| size_c | 873 | 337 | 2.59x |
| **per arm** (2 calibration + 9 cells) | **75.6 min** | **36.6 min** | **2.07x** |
| **four arms** | **5.04 h** | **2.44 h** | |

Generation 0.68 h -> ~0.25 h (concurrent); measurement 0.70 h -> ~0.45 h (width
only, fp32 preserved). Whole control ~6.4 h -> ~3.1 h.

## 5. Measured and rejected — so nobody re-runs them

- **`torch.compile` (default mode):** 1.07x–1.23x steady state, minus ~14 s
  warm-up on each of 11 runs per arm; net ~11% and it prefixes `state_dict`
  keys with `_orig_mod.`, which the checkpoint that `measure.py` loads does not
  carry. Not worth a moving part in the checkpoint path.
- **`torch.compile(mode="reduce-overhead")` (CUDA graphs):** raises inside
  `evolutionai/model/axes/position/rope.py`. Fixing it means editing the
  package, which this lane does not do.
- **Activation recompute off:** a no-op. `forward_and_loss` returns `net(x)` on
  the non-`perf_fast` path and never forwards `checkpoint_blocks`, so recompute
  was already off. Measured 5.76 s vs 5.75 s.
- **Concurrent training processes:** three `size_c` cells at once run at 37.2 ms
  a step against 13.2 ms alone — 1.07x aggregate. The device is already
  saturated at `size_c`. A mixed a/b/c triple gives 1.27x, which is not worth
  breaking one-run-at-a-time for.
- **The data path:** `random_batch` plus the int16->int64 host-to-device copy is
  0.050 ms of a 5–29 ms step.
- **Determinism off:** 12.40 ms vs 13.02 ms, 5%. Reproducibility is worth more.

## 6. Why not the 3–4x that was asked for

The batch is 64 scenes of 37 positions — 2,368 tokens. `size_a` runs at about
1.5 TFLOP/s because it is kernel-launch-bound at that size, and `size_c`
already saturates the device, so neither more parallelism nor a faster kernel
has much left to take. Getting past ~2.1x needs a bigger batch or fewer steps,
and both are frozen in D §3.

## 7. The manifest's `generator_source_sha256` moved, and the data did not

`_source_hash()` digests every `.py` in `code/`, not only the modules that
produce a corpus, so the §1–§2 edits to `instrument.py`, `stream.py`,
`train_grid.py` and `measure.py` change it. `arm_observed_replicated`'s corpus
carries `5cc88570b2d3...` and the three arms generated after this amendment
carry `ca35ddc072d5...`.

The drift is recorded rather than hidden, and it is shown to be cosmetic:
regenerating `arm_observed_replicated` with the current `code/` reproduces all
five corpus files bit-for-bit (`training` `fb9215897902c74e`,
`calibration_training` `f20462b7142baa0d`, `calibration_holdout`
`bca7ce4ba2e433b0`, `dev` `b5e1d54401224628`, `test` `e785e36e90b1ee37`). All
four arms therefore come from one generator, whatever the manifest hash says.

---

## 8. Correction to section 4, measured after the control ran — 2026-09-12

Section 4 above is left as written. Two of its figures were estimates carried
forward from the original costing and both were wrong by a large factor. The
training estimate held; the two non-training stages did not.

**Training held.** Summed `wall_seconds` over each arm's eleven runs
(2 calibration + 9 cells), read from `results/arms/<arm>/training/*.json`:

    arm_observed_replicated   2,467 s   41.1 min
    arm_balanced              2,338 s   39.0 min
    arm_swapped               2,295 s   38.3 min
    arm_reordered             2,393 s   39.9 min
    four arms                 9,493 s    2.64 h    (section 4 predicted 2.44 h)

**Measurement was over-costed by about an order of magnitude.** Section 4 says
`measurement 0.70 h -> ~0.45 h` for the whole control. `measure.py --dev-only`
actually costs **48 to 55 s per arm** — about **3.5 minutes for all four**, not
27. Derived per arm as (this arm's `g1.json` mtime − the previous arm's
`dev_diagnosis.json` mtime) − that arm's summed training wall; the first arm's
span is longer because the script's wait on the last corpus is inside it, so
the figure is taken from the last three arms, which read 50, 48 and 55 s.
`diagnose.py` costs a further 15.4 to 15.8 s per arm.

**Generation was over-costed by more.** Section 4 says
`generation 0.68 h -> ~0.25 h (concurrent)`. Generation was not separately
timed, so no exact figure is claimed here — but the three arms generated by
this control wrote all five of their corpus files within **2.3 s** of one
another and all three finished within **1.7 s** of one another
(`results/arms/*/corpus/` mtimes, 10:15:36 to 10:15:40). Within one arm the
40,000-scene calibration file landed 0.9 s after the training file and the two
32,000-scene evaluation files 0.56 s apart, which puts the per-scene cost at
well under a millisecond and scales 400,000 training scenes to the order of ten
seconds. That is an inference from timestamps, not a timed stage; what is
established is the order of magnitude, and it is seconds rather than a fraction
of an hour.

**Whole control, measured.** From the last corpus manifest (10:15:40) to the
last `dev_diagnosis.json` (13:01:24): **2 h 45 min 44 s**, against section 4's
`~3.1 h`. The total was close because training dominates; the two stages that
were wrong are small enough that being wrong about them cost nothing here.

The consequence worth recording is not the wall clock. It is that **generation
and measurement are cheap enough that no plan should ever defer a control arm
on their cost**, and section 4's figures had made both look like an hour's
work. Any deferral argued from those numbers should be re-read.
