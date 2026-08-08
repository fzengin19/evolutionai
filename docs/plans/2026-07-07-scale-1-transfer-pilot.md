# Scale-1 Transfer Pilot Protocol (2026-07-07)

## Status

CPU INFRASTRUCTURE VERIFIED; NO SCALE-1 GPU TRAINING OR COLLECTION HAS RUN. This
protocol defines a falsifiable transfer experiment; it does not authorize a GPU
job. The scale-aware data loop is wired and CPU-verified, but there is no trained
scale-1 base checkpoint and no scale-1 dataset yet. The active growth mechanism
remains append-Lego growth on the real ~57M saturated base. This pilot is a cheap
*data-factory idea* that must earn the right to influence real-base decisions by
passing a measured transfer test first.

DIRECT-EMBEDDING REBASE (2026-07-10): scale 1 now uses DIRECT tied embeddings
(`factorized_emb_rank = 0`), matching the representation regime of the future
production family. A low-rank surrogate could teach the predictor artifacts of the
embedding bottleneck rather than transferable Lego-growth dynamics. The measured
direct base is **8,896,146 params** (~0.155x the 57.36M reference), NOT the former
~5.57M rank-64 model -- so this is no longer a "5M" pilot. Low-rank factorization is
legacy compatibility only, ineligible for any new predictor-training base; only the
frozen scale-10 / 57M reference keeps rank 320.

Scale framing: the single source of truth is the numeric `scale`. The reference
regime is `scale = 10` (`scale_path_id = scale_10`, ~57.36M base); the pilot is
`scale = 1` (`scale_path_id = scale_1`, ~8.9M base). Both resolve through
`resolve_scale(scale=S)` in
`experiments/growth_surrogate/2026-07-06-probe-discrimination/code/scale_profile.py`;
`scale_planner.py` resolves and reports the pilot's concrete base config and Lego
budget.

Anchor context: the seed-0 autonomous run (455 rows, real 57M base, the
`real_57m_scale10` regime) is preserved and is the real-scale evidence. See:

- `experiments/growth_surrogate/2026-07-06-probe-discrimination/autonomous_growth_seed0_summary.md`
- `experiments/growth_surrogate/2026-07-06-probe-discrimination/results/predictor_seed0_report.md`
- `docs/plans/2026-07-07-scale-profile-and-future-organ-roadmap.md`

## Core rule: scale 1 is a SEPARATE scale, never pooled by default

The scale-1 pilot is its own scale (`scale = 1`, `scale_path_id = scale_1`). Its
labels are **analysis-only** and are **never pooled** with the real 57M labels for
any grow/commit decision **unless** the transfer test below passes. A predictor is
allowed to see both scales only when it receives scale features
(`scale`, `scale_path_id`, `base_param_count_observed`,
`param_scale_vs_reference`, `lego_param_frac`, the resolved `arch`, `rule_ids`) AND
the transfer test beats a random baseline. Absent that, scale-1 data is used only
for feature debugging and pipeline shakeout.

This is enforced by construction: `scale_profile.py` gives each scale a distinct
`scale_path_id`, and every sample is stamped with it (the seed-0 rows predate the
field and are left byte-identical; they are known to be the real-scale regime).

## Scale profile for the pilot (RESOLVED)

`resolve_scale(1)` in `scale_profile.py` builds the pilot -- the numeric `scale` is
the single source of truth, and every value below is a RESOLVED OUTPUT from a named
resolver rule (width/depth/embed-rank are size-driven tables; head_dim,
ffn_mult, seq_len, ladder, warmup, Lego band-fraction are scale-invariant
constants). `scale_planner.py` built the real base and counted params. Concrete
numbers (not one scalar -- separate rules):

```text
scale_path_id             = scale_1   (scale 1, reference 10)
base_param_target         = 5,736,431   (proportional 0.1x of the 57.36M reference)
base_param_count_observed = 8,896,146   (built + counted, ~0.155x the 57.36M ref)

base config (built via the real base builder):
  dim                 = 192   (= 3 heads x 64 head_dim; head_dim is the fixed unit)
  n_layers            = 7
  n_heads / head_dim  = 3 / 64
  ffn_mult            = 3     (a ratio -> unchanged across scales)
  factorized_emb_rank = 0     (DIRECT tied embedding: a single 26112 x 192 table,
                               head tied to it -- the future-production regime.
                               Low-rank factorization is legacy compatibility only.)
  seq_len             = 256   (training-regime constant -> NOT scaled)
  micro_batch/accum   = deferred to autofit (do NOT pin; ~6x smaller model has
                               far more headroom than the 57M base's mb128)

separate scaling rules (NOT one scalar):
  width  : dim 448 -> 192      ~0.43x
  depth  : 16 -> 7 layers      ~0.44x   (body ~0.185x)
  embed  : DIRECT tied, rank 0 (26112 x 192 = 5,013,504 params). The fixed vocab is a
           floor that does NOT shrink with the model, so it DOMINATES a small scale
           (56% of the base) and pushes the built count ABOVE strict proportionality
           (0.155x built vs 0.100x target). This is why scale 1 is ~8.9M, not ~5.7M.
  probe  : ladder [20,50,200,400] UNCHANGED (like-for-like probe for transfer)
  warmup : 200 island steps UNCHANGED

Lego budget (band held equal to the reference for transfer fidelity; floor then
raised to what is actually BUILDABLE at dim192):
  naive band  = 0.0349x .. 0.3138x base = 310,163 .. 2,791,468
  buildable min (cheapest depth-1 block @ dim192) = 331,969
  -> effective range = 331,969 .. 2,791,468   (floor RAISED; effective min frac
     0.035 -> 0.037, because no valid block builds below ~332k)
  depth range 1-4 honored (cheapest depth-4 block = 1,217,281 < cap); the largest
     depth-4 / high-mult combos are budget-rejected, as at scale 10.
  attention/ffn/norm pools = FULL (7 / 4 / 4) -- evolution space NOT narrowed.
```

Active reports: `results/scale_1/base_config_plan.md`,
`results/scale_1/lego_budget_plan.md` (the historical
`results/scale1_base_config_plan.md` and `results/scale1_lego_budget_plan.md`
artifacts are preserved, not renamed or deleted).
The point of `lego_param_frac` is that "how big a graft is this" stays comparable
across scales even though the absolute param budget differs by ~10x.

## Embedding policy: direct tied only for new bases

Every newly trained base -- scale 1, any predictor-data-factory base, and every
non-reference scale -- uses DIRECT tied embeddings (`factorized_emb_rank = 0`). The
`FactorizedEmbedding` rank>0 path and its reconstruction are NOT deleted: they remain
read-only compatibility machinery for explicit historical `ArchitectureRecord`s and
checkpoints (the frozen scale-10 / 57M reference stays rank 320, byte-identical). Low-
rank factorization is legacy compatibility only and is INELIGIBLE for any new
predictor-training base -- the predictor must learn transferable Lego-growth dynamics,
not artifacts of an embedding bottleneck.

## Future width expansion / consolidation (a later roadmap requirement)

Direct embeddings fix the representation regime but do NOT by themselves make
depth-only Lego growth sufficient at very large scales: a fixed-width base cannot
reach arbitrary capacity by stacking depth alone, and at a small scale the fixed-vocab
embedding already dominates the budget (~56% at scale 1). A later roadmap phase must
add a WIDTH-expansion / consolidation growth operator (grow or merge the model
dimension and re-tie the embedding) so the family can scale capacity along width, not
only depth. This protocol does not implement it; it records the requirement.

## Candidate mix: coverage-heavy, predictor-light

The first scale-1 run must NOT be steered mostly by the 57M predictor -- that would
bake the larger scale's biases into the smaller one and defeat the transfer measurement.

Mix for the first scale-1 generation:

- **>= 70% random + least-seen coverage.** Reuse the existing constrained-random
  generator (`random_legos.py`) at the pilot's scaled budget; bias toward
  architecture signatures the seed-0 run under-sampled (least-seen
  attention/ffn/norm families), so the pilot explores, not exploits.
- **<= 30% from the 57M predictor's top-ranked priors**, purely to co-locate a few
  points where both scales have an opinion.

Log the provenance of each candidate (random / least-seen / predictor-suggested) so
the transfer analysis can separate them.

## Success criterion (falsifiable)

Replay the scale-1-trained predictor's ranking on the REAL 57M base and test whether
it beats random selection at the short probes:

```text
PASS: candidates ranked in the scale-1 predictor's top-k beat a random top-k on the
      57M base at N=50 AND N=200 -- measured by top-k mean loss_drop_vs_base_last
      with a bootstrap 95% CI that excludes the random baseline.
FAIL: the scale-1 ranking does not beat random on the 57M base at N=50/N=200.
```

Concretely:

1. Train the first tabular predictor on scale-1 pilot data only
   (`train_tabular_predictor.py`, pointed at the pilot dataset / scale profile).
2. Take a held-out set of 57M candidates that have real N=50 and N=200 labels
   (from seed-0 and/or a fresh 57M seed).
3. Rank those 57M candidates by the scale-1 predictor.
4. Compare top-k mean actual 57M outcome vs random top-k, bootstrap CI.

## If it fails

The scale-1 data stays **analysis-only**: feature debugging, pipeline validation, and
generator stress-testing. It is **not** pooled for any real-base grow/commit
decision, and no scale-1-derived ranking is allowed to select winners on the 57M base.
Record the failure explicitly (it is a real, useful result: "this surrogate scale
does not transfer at these probe lengths").

## Explicit non-goals

- Do not replace the real 57M evidence with the scale-1 run.
- Do not let the scale-1 predictor make a direct 57M winner/commit selection before the
  transfer test passes.
- Do not silently pool scale-1 and 57M labels in any predictor training set.

## Verification hooks (when the pilot is eventually built)

- The pilot resolves through `resolve_scale(1)` in `scale_profile.py`; when the
  pilot runs, the loop is driven with `scale=1` so every pilot sample is stamped
  `scale_path_id = scale_1`. `PILOT_5M_SCALE1` is retained in `scale_profile.py` as
  a backward-compatibility alias for `resolve_scale(1)` and is not removed.
- The pilot base is built from `resolve_scale(1).arch` (dim192/L7/rank0, direct tied)
  and the generator budget from `scale_planner.plan_lego_budget` (331,969 .. 2,791,468)
  -- not the scale-10 GeneratorConfig defaults.
- The pilot dataset is a SEPARATE jsonl under `results/scale_1/` (`dataset.jsonl`),
  never appended to the immutable reference `autonomous_growth_dataset.jsonl`.
- A transfer-analysis script (extends `train_tabular_predictor.py`) that reports the
  PASS/FAIL top-k-vs-random test with bootstrap CIs before any pooling is proposed.

## Wiring status (2026-07-08) -- what is wired vs prerequisite

The data loop is now fully SCALE-AWARE and CPU-verified (`accept_pilot_wiring.py`,
10/10 PASS; `accept_direct_embedding.py`, 4/4 PASS). Wired:

- `autonomous_data_loop.resolve_generation(resolve_scale(1))` builds the base spec from
  `resolve_scale(1).arch` (dim192/L7/rank0, direct tied), the generator budget from the
  planner's effective band (331,969 .. 2,791,468), and runs the full-arch guard (a
  dim448 spec + the pilot profile RAISES -- wrong-scale use is caught).
- Output paths are DERIVED from `scale_path_id`: the pilot writes ONLY
  `results/scale_1/dataset.jsonl` / `results/scale_1/manifest.json` under
  `runs/base/scale_1/checkpoints` -- it CANNOT append to the reference dataset
  or read `runs/base/main`.
- Every sample carries the required scale block plus `candidate_source`
  (`random` / `least_seen` / `predictor_suggested`) and the effective Lego budget.
  The mix is coverage-heavy: the 57M predictor hook defaults OFF for gen-0 (0%
  predictor, within the <=30% ceiling); the cap is enforced + tested with a fake ranker.
- `_evaluate` now threads the pilot spec into `load_base`, so a dim192 checkpoint loads
  into a dim192 shell (previously it defaulted to the dim448 base spec).

Prerequisite (NOT yet done -- a GPU step): there is NO trained dim192 base checkpoint.
The probe loads a TRAINED base (`load_base` -> `build_base_network` + state-dict), so the
pilot is genuinely TWO-PHASE. `train_base.py` is frozen to the dim448 `BASE_RUN_SPEC`
(No Knob Creep), so Phase 0 uses the experiment-lane injected-spec driver
`pilot_train_base.py` (it calls `train_base.main(argv, spec=<dim192 spec>)` -- the seam
already exists; NO knob is added to production). The dim192 direct-tied net builds to
EXACTLY 8,896,146 params, so train_base's strict count guard passes.

## Manual launch (MANUAL LAUNCH ONLY -- do not automate; the user triggers)

The scale system is now ONE numeric `scale` (`scale_profile.resolve_scale(scale=S)`).
The scale-1 pilot is simply `scale == 1`; the launcher and loop are generic over any scale.

> **DO NOT TOUCH `runs/base/main`.** That directory holds the frozen saturated 57M
> reference (`ckpt_step_0000157204.pt`, `ckpt.pt`) recorded in
> `results/reference_assets_manifest.json`. A non-reference scale must NEVER resume into,
> overwrite, or prune it. `train_scaled_base.py` REFUSES `--scale 10` (the reference);
> every other scale writes to `runs/base/scale_<id>`. Pointing `base_ckpt_dir` at
> `runs/base/main` while driving a non-reference scale is NOT caught by the arch guard
> (right arch, wrong checkpoint) -- do not do it.

All commands run from the repo root, in the fused venv (`~/.venvs/evolutionai-mamba`).

**Phase 0 -- train the scale-1 base (GPU, hours; resumable):**

```bash
# generic path (any scale): --scale 1 == the 8.9M direct-tied scale-1 base
~/.venvs/evolutionai-mamba/bin/python \
  experiments/growth_surrogate/2026-07-06-probe-discrimination/code/train_scaled_base.py --scale 1
# (pilot_train_base.py still works -- it is now a thin --scale 1 wrapper.)
```

Writes `runs/base/scale_1/checkpoints/`. The launcher builds + counts the arch and
injects `expected_param_count` = the MEASURED built count, so train_base's strict guard
passes for ANY scale. Resume is AUTOMATIC (re-run the same command). Note: micro_batch is
inherited from the frozen base spec; a smaller model has more VRAM headroom, so an
operator MAY raise it on the returned spec -- a deliberate experiment override.

**Phase 1 -- run the pilot data loop against that base (GPU):**

```python
import autonomous_data_loop as ADL
ADL.run(scale=1, device="cuda", dry_run=False, seed=0)
# -> results/scale_1/dataset.jsonl, results/scale_1/manifest.json
#    reading runs/base/scale_1/checkpoints (all derived from the numeric scale)
```

Phase 1 resume: the dataset is append-only keyed by `(candidate_id, tier, N)`, every row
is fsync'd before the next append, and a torn trailing line is dropped + re-probed. A
crash loses at most the one in-flight candidate; re-run the same call to continue.

**Operator runtime gate.** Both phases run resumably. After the first measured
30-to-60 minute slice, report throughput (tokens/sec and candidates/hour), projected
completion time, disk growth under `results/scale_1/` and `runs/base/scale_1/`, and
the checkpoint-retention policy before continuing the long campaign.
