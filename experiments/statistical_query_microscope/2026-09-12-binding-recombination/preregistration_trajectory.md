# Pre-registration — the behavioural trajectory, dev-only

    preregistration_id: binding_recombination_trajectory
    frozen_on:          2026-09-12
    builds on:          preregistration_d.md + its amendment,
                        preregistration_vocabulary_control.md + its amendment,
                        preregistration_compute_path_amendment.md section 8
    status:             frozen before the probe code is written
    test blocks:        remain closed in every arm
    claim class:        exploratory trajectory evidence. NOT a G2 claim.

## 1. The gap this exists to close

Everything measured in this lane so far is an endpoint. Nine models per arm are
trained for 20,000 steps and then read once. The only thing recorded during
training is the training loss, and the loss curves already on disk say that
measurement is blind:

* All 36 control runs reach **90% of their total loss descent by step 300–600.**
* Final training loss across all 36 runs spans **2.04 to 2.21** — a range of
  0.17 — while gated-cell U-scene accuracy over the same runs spans
  **0.153 to 0.976**.
* `arm_swapped/size_b_seed1` ends at loss 2.19 and accuracy 0.164;
  `arm_swapped/size_c_seed2` ends at loss 2.05 and accuracy 0.976.

So the quantity we watched stops carrying information about the quantity we
care about after a few hundred steps, and behaviour was never sampled at all.
Three different histories — early plateau, late learning, learn-then-decay —
are currently indistinguishable and are all filed as one endpoint.

This pre-registration does not repair a failed gate, reopen G1, or authorise a
test read. It adds instruments to a run that has already been made.

## 2. What is NOT changed

Corpus size, corpus content, vocabulary, the F/d cell mix, the block rule, the
splits, batch size, sequence width, optimizer, weight decay, gradient guard,
precision policy, model shapes, seeds, and the learning rate already chosen per
arm. **No smaller training corpus.** Shrinking the corpus changes repetition
frequency and memorisation pressure, which makes it a different experiment
rather than a cheaper one.

**The learning-rate schedule is not changed either, and this is the load-bearing
detail.** `Wsd.lr_at` is linear warmup to step 500, then flat `max_lr` until
`plateau_end`, then linear decay to `total_steps`. `preregistration_d.md` sets
`warmup=500, plateau_end=16000, total_steps=20000`. Therefore **steps 0–2000 of
a 20,000-step run and steps 0–2000 of this run carry an identical learning
rate**, and with the batch order seeded by the cell seed
(`batch_order_seeded_by_cell_seed: true`) this run is a **prefix of the run
already on disk**, not a new one.

Constructing `Wsd` with `total_steps=2000` would set `plateau_end` to its
default `total_steps * 8 // 10 = 1600` and start the decay at step 1600. That
is a different trajectory. **The schedule is constructed with
`total_steps=20000, plateau_end=16000` exactly as before, and the training loop
is stopped early.** Any implementation that instead shortens the schedule
violates this pre-registration.

## 3. Arms, and why two

| arm | what it answers | why it is the right arm for that |
|---|---|---|
| `arm_balanced` (20 rel / 20 obj) | learning dynamics and capacity: does behaviour follow memorisation, familiar-combination transfer, or novel-combination transfer, and does it diverge by size or by seed | the cleanest control: the two role vocabularies are equal, so neither half of the key is privileged by construction |
| `arm_observed_replicated` (6 rel / 64 obj) | when the obj/rel asymmetry forms: is it present at initialisation, or does it grow as accuracy rises | it is the arm where the asymmetry exists to watch — 7 of 9 models above the shortcut baseline, all 7 above 1.00. In `arm_balanced` only 3 of 9 cleared the baseline and the rest read ~1 by construction, so the asymmetry cannot be watched forming there |

Nine cells each: 3 sizes × 3 seeds. `arm_swapped` and `arm_reordered` are **not
run** in this delivery.

## 4. The probe sets, frozen here

Three sets per arm, built from that arm's own corpus files:

1. **`train_exact`** — scenes from `corpus/training.jsonl`. These are scenes the
   model is trained on. Rising here alone is memorisation.
2. **`dev_seen`** — `corpus/dev.jsonl`, `condition == "seen"`. Unseen scenes
   built from combinations the training split contains. Rising here is transfer
   to a new scene.
3. **`dev_novel`** — `corpus/dev.jsonl`, `condition == "novel_combination"`.
   Rising here is relational recombination.

**Matched F/d composition.** All three sets use the same five F/d shapes, which
are the shapes of `measure.py`'s gated cells so that the trajectory's far end is
directly comparable with the G1 and diagnosis numbers already recorded:

    (F4, d2)  (F6, d2)  (F6, d5)  (F8, d2)  (F8, d5)

**Selection rule, deterministic and without an RNG:** within each set and each
F/d shape, take the **first 100 complete pairs in file order**, where a pair is
complete when both `member` records of one `pair_id` are present. That is 200
records per shape, 1,000 records per set, 3,000 records per probe point. Pairs
rather than records, because `pair_flip` is undefined on a half pair.

The selected line indices are written to `probe_manifest.json` before the first
training step and are not re-derived afterwards. Probe sets are per arm, because
the arms have different corpora; within an arm they are identical across all
nine cells and across every probe point.

## 5. What is measured at each probe point

Per probe set, per F/d shape, and pooled over the five shapes:

| metric | definition |
|---|---|
| `u_scene_accuracy` | arrow accuracy: top-1 over the scene's agents, renormalised. `measure.model_metrics` computes it and is reused, not reimplemented |
| `pair_flip` | the two members of a pair receiving different answers |
| `u_full_top3` | truth inside the model's top 3 over the whole vocabulary |
| `wrong_on_object_distractor`, `wrong_on_relation_distractor` | **counts**, and the obj/rel ratio derived from them |
| `n`, `n_model_wrong` | reported on every row so no rate is read without its denominator |
| `probe_loss` | token-weighted cross-entropy over the probe set — **dev loss, not training loss** |

**The obj/rel floor:** a ratio is reported only where `n_model_wrong >= 50` in
that cell; below it the field is **`n/a`**, never `0` and never omitted. The
pooled ratio is `n/a` when the pooled wrong count is below 50.

**Precision.** `train_grid.py` sets TF32 globally and trains under bf16
autocast. The probe temporarily restores `allow_tf32 = False` and scores in
fp32, so its numbers are computed the same way `measure.py` computes them, and
restores the flag before returning. The probe runs under `torch.no_grad()`,
switches the net to `eval()` and back to `train()`, and draws no number from
the training RNG, so it cannot perturb the trajectory it is measuring.

## 6. The schedule, dense early and sparse late

Behaviour is sampled at these steps. Step 0 is **before any parameter update**,
which is what makes "was the asymmetry there at initialisation" answerable:

    0, 1, 2, 4, 8, 16, 32, 64,
    100, 150, 200, ... , 2000        (every 50)

47 points. A fixed 50-step grid alone would miss the first hundred steps, where
the loss curves already on disk fall from about 5.3 to about 2.5.

**Extension, decided at the run level, not the cell level.** A `size × seed` run
is extended to 5,000 steps if, on **any** of the three probe sets, the pooled

    |u_scene_accuracy(2000) - u_scene_accuracy(1500)| > 0.02
      or  |pair_flip(2000) - pair_flip(1500)| > 0.02

Extended runs are probed additionally at

    2250, 2500, ... , 5000           (every 250)

The threshold is 0.02 and it is frozen here. No other quantity enters the
decision, and no run is extended for being interesting.

**An extended run is re-run from step 0** with a 5,000-step segment rather than
continued from a saved state, so that no segment-boundary state can differ from
the un-extended run. The first 2,000 steps cost about 20 seconds and buying
them twice is cheaper than arguing about whether the optimizer resumed cleanly.

**Checkpoints** are written at steps 100, 400, 1000, 2000 — and 5000 for an
extended run — and nowhere else. Trajectory metrics are JSON. Weights at 47
points per run would be tens of gigabytes for a question the metrics answer.

## 7. The prefix check, reported and not gating

This run's training loss at steps 100, 200, ... , 2000 is compared against the
first twenty entries of `loss_curve_every_100` in the corresponding
`results/arms/<arm>/training/<cell>.json` already on disk.

**Equality is not required and is not expected.** bf16 autocast, TF32 and
cuDNN kernel selection are not run-to-run deterministic on this hardware, so
the comparison is made with a tolerance: the maximum absolute difference over
the twenty points is recorded, and the declared tolerance is **0.05 in loss**.

A result inside the tolerance means the existing 20,000-step endpoints are the
far end of the same trajectory and nothing already measured is invalidated. A
result outside it is a **finding**, not a failure — the most likely cause would
be the probe perturbing the run, which is exactly what this check exists to
detect. Either way the number is reported and the run is not stopped.

## 8. How the result will be read

Per `size × seed`, from the three sets' accuracy trajectories:

* **`train_exact` rises, `dev_seen` and `dev_novel` do not** — memorisation.
* **`train_exact` and `dev_seen` rise, `dev_novel` does not** — a
  familiar-combination shortcut.
* **`dev_novel` rises with them** — evidence consistent with relational
  recombination.
* **Small models better on `dev_novel` while large models are better on
  `train_exact`** — support for "restricted capacity forces the compressed
  relation", which is currently an untested hypothesis and stays one.
* **Seeds at the same size following different trajectories** — the governing
  factor is optimisation dynamics, not capacity. Given that gated accuracy at
  the endpoint already spans 0.153 to 0.976 within a single arm, this is the
  outcome to expect rather than the surprising one.
* **Behaviour still changing after the training loss has flattened** — the
  training loss is a blind instrument for this question, and every endpoint
  reading in this lane inherits that.

On `arm_observed_replicated` only, the obj/rel trajectory answers one further
question: **is the asymmetry present at step 0** — a property of the
architecture and the token statistics — **or does it grow as accuracy rises** —
a learned strategy. That distinction is the weakest point of the vocabulary
control's current conclusion and it is why the second arm is in this delivery.

## 9. What this will not establish

* Dev only. **No test block is opened in any arm.** No number produced here is
  held out.
* G1 is False in both arms and is not recomputed by this delivery. Trajectories
  are read from models that did not pass their own gate.
* Nothing here nominates a statistical query, scores one, or feeds G2.
* A breakpoint located in a trajectory is recorded as a **hypothesis about
  where behaviour formed**, never as a mechanism. Looking at 47 points per run
  and naming the interesting one is how noise becomes a discovery, which is why
  the extension threshold in section 6 is a number frozen before the run and
  not a judgement made after it.
* Two arms of nine runs is not a sample of anything. Every row is reported per
  seed, and **no claim is drawn from an average over models.**

## 10. Cost, stated before it is spent

From section 8 of the compute-path amendment, measured: 20,000 steps of nine
cells cost about 32 minutes per arm, so 2,000 steps cost about **3.2 minutes**.
A full 16-cell × 2,000-query sweep costs about 5.5 s per model, so 3,000
records cost about **0.5 s**; 47 points over nine models is about **3.5
minutes**. **About 7 minutes per arm, about 14 minutes for both** — before any
extension, and an extension costs 2.5× one run.

No vocabulary or order arm runs in this delivery. When the balanced and
replicated trajectories are measured and committed, this delivery stops.
