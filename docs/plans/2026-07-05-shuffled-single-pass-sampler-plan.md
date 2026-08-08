# Shuffled single-pass corpus sampler -- plan (2026-07-05)

## Why

The base run's `MemmapCorpus.random_batch` draws window starts uniformly
at random over the whole `data.bin` on EVERY batch (with replacement).
Two facts about the current run make that suboptimal:

- Budget ~= corpus. `target_tokens` 20.0B, `train.bin` 19.98B tokens ->
  the run is ~1.001 epochs. One pass over the corpus is essentially the
  whole run.
- With-replacement over ~1 epoch wastes coverage. By coupon-collector
  math, drawing ~N windows from N re-sees ~37% of windows two-or-more
  times and never sees ~37% at all. At a ~1-epoch budget a single-pass
  index that visits every window exactly once is strictly more
  sample-efficient.

## This is NOT an oscillation fix (read first)

The TR/EN eval wobble that started this discussion is eval NOISE, not a
sampling bug -- every random batch is already a constant ~50/50 mix
because the draw is global. Nothing is broken. This plan is an OPTIONAL
data-efficiency upgrade; it will not change the wobble. Adopt it for
coverage, not to fix a defect.

## Non-goal (the trap)

`data.bin` is written language-interleaved in chunks (writer picks the
lagging language per doc-batch to hold ~50/50). RAW file-order sequential
reading would make each contiguous 65,536-token batch land inside one
language chunk -> batches swing TR/EN -> it would REINTRODUCE the
language wobble. So "sequential" here MUST mean a GLOBALLY SHUFFLED
single pass (a random permutation over all windows), never raw in-order.
The global shuffle is what keeps every batch ~50/50 while also giving
full coverage.

## Design

Non-overlapping window tiling:
- window i = tokens[i*seq_len : i*seq_len + seq_len + 1] (the +1 is the
  shifted target). seq_len 256 -> 78,046,875 windows.
- one shuffled pass = 304,870 steps at micro_batch 256; the 20B budget is
  305,175 steps -> a single pass ~= the entire run.

Sampler (new Corpus impl, ABC-injected via wiring; no flag, no knob):
1. Pick a random global token offset for the pass (0..seq_len-1), THEN
   tile -- so window boundaries are not silently pinned to a fixed grid.
   The current random sampler had any-offset boundary diversity; this
   keeps it instead of losing it to a fixed tiling.
2. Seeded global permutation of the ~78M window indices.
3. Iterate the permutation in order, micro_batch windows per step.
4. No window repeats until the permutation is exhausted (1 epoch).
5. If the budget ever exceeds one pass, RE-shuffle for epoch e with a
   fresh seed AND a fresh offset. At ~1.001 epochs this path is barely
   used.

Memory: an int32 permutation array is 312 MB RAM -- acceptable. (A
Feistel/LCG index bijection is an O(1)-memory alternative to defer.)

Resumability (must hold before any long run):
- Checkpoint the sampler SEED + CURSOR (windows consumed) alongside the
  existing RNG payload in `PeriodicCheckpointDriver.runtime_extra`.
- On resume, regenerate the permutation from the seed and fast-forward
  the cursor -> byte-exact continuation, same as today's RNG-seeded
  sampler.

## Architecture (project rules)

- New `Corpus` ABC implementation (e.g. a shuffled single-pass corpus);
  concrete instantiation ONLY in `orchestration/wiring.py`. No new config
  flag (No Knob Creep) -- this becomes THE base sampler (single base, no
  variant/back-compat path). `MemmapCorpus.random_batch` stays available
  for any caller that still needs i.i.d. draws (e.g. val stream), or is
  retired if nothing needs it.
- `TrainLoop` stays the one step-loop owner; it calls the injected
  corpus's next-batch method instead of `random_batch(rng)`.

## Open decisions (for advisor + user)

1. RESTART-fresh vs KEEP-weights -- LOW STAKES (~40 min either way).
   Correcting the premise: the current 720M model is NOT tainted by
   random sampling. At 3.6% into the budget with-replacement collisions
   are negligible, so no past tokens were wasted; ALL of the coverage
   benefit is in the FUTURE tokens and is captured either way.
   RECOMMEND: KEEP weights, swap the sampler from here -- loses nothing,
   skips a re-warmup transient (warmup already done), keeps the good
   model (TurBLiMP 85). Restart only buys "one sampler from step 0"
   provenance, which is aesthetic. If the reason to restart is "random
   sampling ruined the model" -- it did not.
2. A/B FIRST vs commit directly. This is a base-pipeline change;
   promotion should be deliberate. A short A/B (shuffled single-pass vs
   random, equal small budget, paired val + benchmark) would confirm the
   gain before committing the 50-hour run. RECOMMEND: a short confirming
   A/B under `experiments/` before the long launch.
3. Is it worth doing NOW at all? The coverage waste only bites near 1
   epoch (20B); we are at 3.6%. So this could also be deferred and the
   current model kept running, switching the sampler later. Weigh against
   the user's clean-restart preference.

## Validation gates (before the long run)

- HARD GATE -- Resume byte-exact. This project has ALREADY been burned by
  a round-transition bug and a seq_len-resume bug -- both stateful
  data-iteration failures, exactly this failure class. A cursor + seed +
  fast-forward sampler is delicate: regenerate the 78M permutation from
  the seed, fast-forward the cursor, and prove the window sequence AND
  losses match a single uninterrupted run across a checkpoint boundary.
  This gate BLOCKS the long run; the quality A/B does not.
- Coverage: over one simulated pass, assert every window index appears
  exactly once, none twice.
- Language balance: sample K batches, assert each is ~50/50 TR/EN within
  tolerance (decode a token-language probe or use chunk metadata).
- Blast radius: `loop.py:320` hard-requires a `random_batch` method
  (raises without it). Audit every caller -- FixedValStream (val uses
  i.i.d. draws and should KEEP random_batch), tests, any probe -- before
  changing the corpus contract, so this stays a clean TrainLoop change.
- Quality A/B (CONFIRMATORY, non-blocking): reshuffle-without-replacement
  beating with-replacement is established SGD theory, so this confirms
  rather than decides. Run it only if the user wants the number; do not
  let it gate the launch. Paired val + TurBLiMP/BLiMP on a short budget.

## Rollout

Nothing live to touch (run is already stopped). Implement -> pass the
validation gates -> the USER launches the run (process lifecycle is the
user's; the agent never starts/stops training).
