# Scale Profile and Future Organ Roadmap (2026-07-07)

## Status

This note preserves forward-looking design ideas that emerged during the first
autonomous growth-data run. It is not an instruction to change the active GPU
campaign mid-run.

Immediate priority after the seed-0 autonomous run closed:

1. preserve and analyze the completed 455-row seed-0 real-scale dataset,
2. analyze whether N=20/N=50 features predict N=200/N=400 outcomes,
3. fix the data-loop writer so each finished candidate is persisted immediately,
4. add scale metadata before any same-scale or small-scale next seed,
5. train a first conservative tabular predictor,
6. then run either another same-scale seed or a labeled scale-1 transfer pilot.

The active growth mechanism remains append-Lego growth on the saturated base.
All ideas below enter only through measured, versioned experiments.

Central backlog: future architecture and A/B ideas are consolidated in
`docs/plans/2026-07-08-future-ab-experiment-backlog.md`. This file keeps the
scale-specific roadmap context; the backlog is the place to add or rank new
experiment ideas so they do not fragment across notes.

## Why A Central Scale Profile Exists

The project needs a single place that says what "this size of system" means.
Without it, fixed constants drift:

- a 2M-18M Lego range is huge for a 6M surrogate base,
- reasonable for the current ~58M base,
- and too small to matter for a future 600M+ base.

So scale should be expressed as a **profile**, not a pile of disconnected magic
numbers.

```text
ScaleProfile
  scale_profile_id
  base_param_target
  base_param_count_observed
  size_scale
  model_scale
  mutation_scale
  probe_scale
  lego_param_min_frac
  lego_param_max_frac
  lego_depth_range
  hyper_port_count_range
  probe_ladder
  island_warmup_rule
  cost_budget_rule
```

The profile is not "multiply every number by one scalar". Width, depth, probe
steps, warmup, and mutation budgets do not scale at the same rate. A central
profile gives one source of truth, while each field can use its own rule.

## Near-Term Scale Rule

Do not reinterpret the completed 58M-ish run as a small-scale result. The next
code change should add a profile that reproduces the seed-0 behavior:

```text
scale_profile_id = actual_60m_growth_seed0
base_param_count_observed ~= current base checkpoint params
lego_param_min_frac ~= current_min_lego_params / base_param_count_observed
lego_param_max_frac ~= current_max_lego_params / base_param_count_observed
probe_ladder = [20, 50, 200, 400]
```

Then log these fields on every sample:

```text
scale_profile_id
size_scale
base_param_count_observed
lego_param_frac
mutation_scale
probe_scale
```

This lets a predictor distinguish "this architecture worked on the real 60M
base" from "this architecture worked on a smaller surrogate".

## Surrogate Scale Policy

A smaller surrogate can become a fast data factory, but it cannot be allowed to
make commit decisions by itself.

Safe use:

```text
small surrogate -> cheap idea filter / prior
real base       -> verification and commit gate
```

Unsafe use:

```text
small surrogate predictor -> direct real-base winner selection
```

The useful test is simple: candidates ranked high by the smaller-scale predictor
must beat random selection on the real base under N=50/N=200 probes. If they do
not, the small-scale data becomes analysis-only.

For the scale-1 base pilot (measured ~8.9M with direct tied embeddings; see
`docs/plans/2026-07-07-scale-1-transfer-pilot.md`), the safest framing is:

```text
question: do cheap small-scale rankings transfer at all?
success:  small-scale top-k beats random on the 57M base at N=50/N=200
failure:  keep small-scale data separate; use it only for feature debugging
```

The pilot should use a separate `scale_path_id` and a scaled Lego budget.
Never pool scale-1 labels with the seed-0 57M labels unless the model receives scale
features and the transfer test beats a random baseline.

## Predictor Selection Mix

Once the first predictor is useful, candidate selection should stay exploratory:

```text
60% predictor-ranked candidates
30% pure random candidates
10% least-seen families / combinations
```

The last bucket is algorithmic coverage, not random noise. It intentionally
targets under-observed axes:

- attention families,
- FFN families,
- norm families,
- depth bins,
- FFN multiplier bins,
- hyper-port count,
- hyper-port source regions,
- attention/FFN/norm combination signatures.

Reason: an early predictor can over-love one family and starve the dataset. The
least-seen bucket keeps the search space alive and makes later predictors less
biased.

## Anchor Drift Vector

The growth predictor should not see only the new block's local improvement. It
also needs a cheap regression signal over old capabilities.

For each important data domain, keep a small fixed anchor sample:

```text
anchor_id
domain_id
tokens ~= 10k-15k
sampling_seed
source_dataset_id
```

For each candidate, run cheap forward-only checks and log:

```text
anchor_loss_before
anchor_loss_after_dock
anchor_loss_after_probe
anchor_loss_delta
anchor_kl_or_logit_shift
```

The concatenated deltas form a **global drift vector**. It is both:

- a predictor feature,
- and a penalty term for candidates that improve one local probe while damaging
  old domains.

This is the near-term way to protect against "selfish" mutations before expensive
training.

## Base And Layer Features For The Predictor

The same Lego can behave differently on different generations. The predictor
therefore needs base-state features, not just candidate features.

Log at minimum:

- base snapshot id,
- generation id,
- base parameter count,
- base tokens trained,
- recent train/validation loss slope,
- saturation/plato summary,
- output-head stats,
- selected layer norm/activation summaries,
- selected layer gradient summaries when available,
- drift anchor vector.

Do not overbuild this before the current ladder finishes. Start with cheap
forward-only summaries, then add deeper layer stats only when the first predictor
shows value.

## Horizontal Growth: Net2Wider Candidate

Append-Lego growth is the current main path. A future second growth axis is
function-preserving width expansion of selected blocks.

Requirement before use:

```text
pre_expand_output ~= post_expand_output
loss_jump ~= 0
optimizer_state_policy logged
width_delta logged as a candidate field
```

The predictor should treat horizontal growth as another candidate family, not as
a hand-written special case. It is useful when appending depth stops helping or
when a particular block looks capacity-limited but still semantically valuable.

## Multi-Head And Fusion Direction

Domain heads and a learned fusion head are saved as a later research direction,
not a near-term replacement for the tied language head.

The risk is high: multiple logit heads can disturb calibration, make evaluation
harder, and turn language modeling into a routing problem before the base is
strong enough.

Safe staging:

1. auxiliary diagnostic heads only,
2. frozen auxiliary heads with no decoding authority,
3. learned fusion probe on held-out data,
4. only then consider decoding-time fusion.

If this path is revisited, the fusion module should handle a variable number of
heads by treating head outputs as a sequence of sources, not by resizing a brittle
fixed projection every time a head is added.

## Circadian Adaptation And Consolidation

The day/night idea belongs with the future Memory Cortex direction:

```text
day phase   -> temporary adapters / volatile state collect hard cases
night phase -> validated replay and consolidation into a memory organ
```

Do not train persistent memory weights directly from raw interaction logs. The
consolidation phase needs:

- error trace filtering,
- synthetic near-miss generation,
- poisoning checks,
- regression anchors,
- rollbackable memory checkpoints.

This should wait until the growth system can already add and validate useful
capacity in the neocortex.

## Implicit Reasoning Direction

The project should avoid relying on visible reasoning tags as the main source of
extra compute. The preferred long-term direction is latent recurrent / memory
state inside the architecture:

```text
hidden state -> internal recurrent/memory update -> hidden state
decoded answer only after the latent dynamics have shaped the distribution
```

At the current scale this remains a research direction, not an implementation
target. It becomes relevant after:

- the base is stronger,
- internal memory shards exist,
- regression gates can detect drift,
- and inference-time state updates are bounded and rollbackable.

## Adaptive Exit-Gate Refinement Experiment

The original exit-gate idea was stronger than the current Phase-9c
implementation. The intended long-term behavior is:

```text
Lego output -> sufficiency gate -> either exit or feed back into the same Lego
```

The current implementation is deliberately safer: it is fixed-iteration,
shared-weight recurrence with zero-initialized blend weights. This preserves the
base function at insertion time and keeps checkpoints, resume, and cost
accounting deterministic. It should not be silently reinterpreted as dynamic
halting.

Save the adaptive version as a later controlled experiment, not as a mid-campaign
change. The first test should be diagnostic and cheap:

1. load the saturated real-scale base,
2. enable exit recurrence with zero-initialized blending and verify loss is
   unchanged,
3. sweep manual blend values without training to see whether repeated inner
   refinement has any immediate loss signal,
4. freeze the base and train only exit-gate parameters for a short probe,
5. log loss delta, average effective iterations, blend / halt statistics, and
   extra step time.

Only if that fixed-gate probe shows useful signal should the project add a true
adaptive halting gate. The adaptive gate must keep a hard `max_iters` cap, start
function-preserving, pay a compute / ponder penalty, and write telemetry into the
growth dataset so the predictor can learn when recurrence is worth the cost.

## Roadmap Order

Recommended order:

1. Finish current real-scale ladder.
2. Analyze N=20/N=50 -> N=200/N=400 predictiveness.
3. Make data logging candidate-immediate, not tier-buffered.
4. Add `ScaleProfile` fields without changing the active 60M behavior.
5. Run a second real-scale seed.
6. Train a small-data tabular predictor.
7. Test predictor-selected candidates against random candidates.
8. Add 60/30/10 selection mix.
9. Add anchor drift vectors.
10. Only then run smaller surrogate-scale data factories.
11. Treat Net2Wider as a separate candidate family.
12. Defer Memory Cortex, circadian consolidation, multi-head fusion, adaptive
    exit-gate refinement, and latent reasoning until the growth loop has produced
    clean wins.

## Current Empirical Anchor

The first real-scale autonomous run already shows one important lesson:

```text
N=20 is a safety screen, not a reliable quality label.
```

At least one candidate that looked weak at N=20 became one of the best at N=50.
Therefore early flatness must stay a soft feature. Hard rejection remains limited
to objective breakage: construction failure, identity failure, extreme spike,
dead gradient, or gate-delta failure.
