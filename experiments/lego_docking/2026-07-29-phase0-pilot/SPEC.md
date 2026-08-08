# BUILD SPEC -- lego docking Phase-0 feasibility/power pilot

## REVISION 1 -- resolutions for the spec-critic's C1-C4 and H1-H4

These override anything below that conflicts with them.

**C1 -- `joint` regime.** `probe()` is island-hardwired (probe.py:181/188/198)
and you must NOT edit it. Build the joint arm as a separate trainer module
`code/joint_trainer.py` inside this experiment, driving `TrainLoop` directly
with the base unfrozen. It must reuse the same data stream, CRN seed,
optimizer config, batch size and step count as `probe()` so the two regimes
are comparable; document every place the two paths differ. If you cannot make
the two paths comparable without touching the engine, emit the island rows,
write the reason into `results/joint_blocked.md`, and stop -- do not
approximate silently.

**C2 -- overwrite guard vs resumability.** The guard triggers on a completion
marker, not on file size. A run writes `<out>.done` only after every planned
(genome, arm, seed, regime) row exists. `pilot.py` refuses to start if
`<out>.done` exists; otherwise it appends and skips rows already present.
Hard-rule 4 below means this, and nothing stricter.

**C3 -- `widen_match` denominator.** Match the **`incumbent` arm's total
trainable parameter count, gate included** -- that is the budget the campaign
actually spends, so it is the honest economic comparator. Record all three
counts (`incumbent`, `zero_port`, `widen_match`) on every row so
`gain_vs_widen` is computable for both `incumbent` and `zero_port` without
re-running. The 1% tolerance is against the `incumbent` count.

**C4 -- port-count draw.** `zero_port` is an ARM, not a draw outcome. Draw
`n_ports in {1,2}` (NOT `{0,1,2}`) for the `incumbent` arm only, with its own
independent RNG after genome generation. Every genome therefore gets a real
zero-port contrast, and no `incumbent` arm can collapse onto `zero_port`.

**H1 -- gate parameter assertion.** Assert on the gate's **weight** tensor:
`n_ports * dim * dim` weight elements. Assert the bias is either absent or
has zero elements; if the constructed gate carries a bias, record its count
separately and assert it is zero-initialised, rather than folding it into the
equality.

**H2 -- `widen_match` function preservation.** The widened block's new output
channels must be zero-initialised so the arm is exactly identity at step 0,
same as the lego arms. Assert this, and name the widening mechanism you used
in the module docstring.

**H3 -- CRN fencing.** Use two separate RNG streams: one for the data order
(identical across all arms) and one for parameter init (may differ, since arms
have different shapes). Assert the data-order stream produces byte-identical
batch indices across arms within a seed.

**H4 -- telemetry that does not exist.** `gate_rms` is null for `zero_port`,
`widen_match` and `continued_base`. `blend_mask_series` exists only where a
blend mask exists. Write `null` -- never a zero, never omit the key.

**FLOPs.** Analytic, computed from realized shapes and the actual completed
step count, with the formula in the module docstring. The joint regime's
formula differs from island (base backward included) -- write both.


Repo: `/home/cachyos/projects/evolutionai`. Python: `~/.venvs/evolutionai-mamba/bin/python`.
Pre-registration you must implement literally: `experiments/lego_docking/2026-07-29-phase0-pilot/protocol.md`.
Read it first. It is frozen; do not change the design to make coding easier.

## Hard rules (violating any of these fails the build)

1. **Never modify anything under `evolutionai/` or `scripts/`.** No experiment
   flags, no config fields, no `break`s in engine code. The experiment is the
   caller: SUBCLASS or INJECT. **Monkey-patching engine symbols is forbidden.**
2. `experiments/` may import `evolutionai/`; never the reverse.
3. **GPU-mandatory.** No `pytest.mark.skipif`, no silent CPU fallback. If CUDA
   is unavailable the code must `raise SystemExit("GPU-mandatory")`.
4. **Never overwrite a non-empty result file.** Open results append-only, and
   `raise SystemExit` if a full result file already exists. Put the arm count
   and seed count in the filename.
5. No version-suffix names (`_v2`, `_new`). No `inline` prefix.
6. All new code lives under
   `experiments/lego_docking/2026-07-29-phase0-pilot/code/`.
7. Do not start, stop, or restart any long-running process. Write the runner;
   the user triggers it.
8. Censor, never impute. A failed/non-finite arm is written as a censored row
   with a reason; no invented loss value.

## Existing API you must reuse (do not reimplement)

All in `experiments/growth_surrogate/2026-07-06-probe-discrimination/code/`
(add it to `sys.path`, the sibling experiments already do this -- copy the
pattern from `experiments/port_routing/2026-07-28-depth-curve/code/budget_control.py`):

- `base_loader.load_base(ckpt_path, spec, device=...) -> (net, extra)`
- `base_loader.resolve_base_ckpt(ckpt_dir)`
- `scale_profile.resolve_scale(scale=1)` and `scale_planner._base_spec_for(profile)`
- `inject.dock_freeze_island(candidate, base_net, spec)` -- island regime docking
- `probe.probe(candidate, net, n_steps=..., spec=..., device=..., batch_size=...,
  crn_seed=..., checkpoint_path=..., resume_checkpoint_path=...)` -- the training loop
- `random_legos.generate(...)`, `random_legos.island_param_count(spec, base_spec)`
- `post_integration_runner._fixed_validation(net, val_stream=..., device=..., spec=...,
  batch_count=40)` -- the evaluator. Read `_run_pair` (line ~347) and `_train_continued_base`
  (line ~205) and follow their structure for pairing, checkpointing, and censoring.
- `evolutionai.data.MemmapCorpus` + `FixedValStream.from_payload(corpus, extra["val_stream"])`
- Paired CI: `experiments/ab_harness/statistics.paired_bootstrap_ci`

Base checkpoint + frozen protocol: reuse
`experiments/growth_surrogate/2026-07-06-probe-discrimination/results/scale_1/probe_campaign_20260717/paired_outcomes/protocol.json`
and the base checkpoint its `base_checkpoint_sha256` pins. Verify the sha256
matches before running, exactly as `_run_pair` does.

## What to build

### `code/arms.py`

Four arm builders, all sharing one matched setup (same init seed, same optimizer
config, same insertion site = last block, same trainable mask policy, same
starting function -- the docked net must be function-preserving at step 0 in
every arm; assert this):

- `zero_port(genome)` -- same genome with `hyper_ports=()`. If the engine's
  candidate/lego construction rejects an empty port tuple, do NOT patch the
  engine: subclass the lego/candidate type inside this module so the docking
  gate is absent (or a fixed identity) and document exactly what you subclassed.
- `incumbent(genome)` -- unchanged current `DockingGate`, ports as drawn.
- `widen_match(genome)` -- **no lego**. A widened block whose *trainable*
  parameter count matches `genome.trainable_param_count` within 1%. If no
  width lands within 1%, emit a censored row (`reason: widen_match_infeasible`)
  and skip that genome's widen arm -- do not silently accept a worse match.
- `continued_base()` -- base trained further, no new block. Cache it: it does
  not depend on the genome. Reuse `_train_continued_base`'s caching pattern.

### `code/genomes.py`

Generate **24 genomes** with a fixed generator seed. Then, with a **separate,
independent** seed, draw `n_ports in {1,2}` per genome (see REVISION 1 / C4). Port count must be
drawn AFTER the genome so genome and port count are independent (council item 8).
Write the manifest (genome, arch hash, param count, drawn port count, both
seeds) to `results/genome_manifest.json` before any training.

### `code/pilot.py`

Runner. Args: `--regime {island,joint}`, `--seeds 0 1`, `--out <path>`.

- `island` = current regime: `dock_freeze_island`, base frozen.
- `joint` = base unfrozen, everything trained together. Build this by
  configuring the existing training entry points, not by editing them.
- 1000 steps per arm, CRN-paired across arms within a seed (identical data
  order and init seed).
- Evaluate with `_fixed_validation`, 40 batches, the fixed val stream.
- Append one JSON row per (genome, arm, seed, regime) containing, at minimum:
  `genome_id`, `architecture_hash`, `arm`, `seed`, `regime`, `n_ports`,
  `trainable_param_count`, `val_ce`, `per_batch_val_losses`,
  `start_ce`, `relative_drop`, `train_flops`, `inference_flops`,
  `wall_seconds`, `peak_vram_bytes`, `gate_rms` (null when no gate),
  `island_grad_rms_series`, `blend_mask_series`, `status`, `censor_reason`.
- FLOPs must be **realized**, computed from the actual shapes and step count
  (document the formula in the module docstring), not a hand-wave constant.
- Resumable: if the output file already has a row for
  (genome, arm, seed, regime), skip it. Crash-safe append (`_atomic_append`).

### `code/analyze.py`

Reads the result rows and emits `results/power_report.json` + a short table on
stdout:

- Per arm: mean/sd of `val_ce`, paired CI of `gain_vs_zero_port` and
  `gain_vs_widen` (bootstrap, paired on genome+seed).
- Observed effect size and between-genome variance for each contrast.
- **The deliverable: required n** (genomes x seeds) for 80% power at alpha 0.05
  on each contrast, from the observed variance.
- Cost vector per arm: trainable params, train FLOPs, inference FLOPs, wall time.
- It must print, in plain language, whether the pilot is powered. If it is not,
  it must say so and refuse to state a verdict (protocol decision rule).

### `code/accept_pilot.py`

The build's test command. Must exit non-zero on any failure. It must assert:

1. CUDA is available (`raise SystemExit("GPU-mandatory")` otherwise).
2. All four arms construct on the real scale_1 base and are
   **function-preserving at step 0**: docked net output equals base net output
   within 1e-5 for a fixed batch, for every arm.
3. `zero_port` arm has **zero** docking-gate parameters, and `incumbent` has
   exactly `n_ports * dim * dim`.
4. `widen_match` trainable param count is within 1% of the paired genome's, or
   the genome is censored with `widen_match_infeasible`.
5. Genome ids and drawn port counts are reproducible from the two recorded
   seeds, and port count is statistically independent of genome (assert the
   draw uses a separate RNG instance -- check by regenerating).
6. `pilot.py` is resumable: running it twice on a tiny budget (2 genomes,
   1 seed, 5 steps via an internal test hook that does NOT add a production
   flag) appends no duplicate rows.
7. Result files refuse to overwrite: calling the writer twice on a non-empty
   file raises `SystemExit`.
8. No file under `evolutionai/` or `scripts/` is modified: assert
   `git diff --name-only` touches nothing outside
   `experiments/lego_docking/2026-07-29-phase0-pilot/`.

## Test command for `ai build`

```
~/.venvs/evolutionai-mamba/bin/python experiments/lego_docking/2026-07-29-phase0-pilot/code/accept_pilot.py
```

## Out of scope (do not build)

Cheap projection variants (shared matrix, low-rank r=32, per-channel scalar,
fixed random direction). The council froze these behind the joint-gain gate.
Do not add them, not even disabled.
