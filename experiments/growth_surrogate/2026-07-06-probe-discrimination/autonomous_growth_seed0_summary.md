# Autonomous Growth Seed-0 Run Summary

Date closed: 2026-07-07 16:24 Europe/Istanbul

This file preserves the context for the completed `seed=0` autonomous
progressive-fidelity growth-data run. The raw dataset is intentionally archived
with this note so future analysis can recover exactly what was tested, on which
base checkpoint, and under which cost/probe assumptions.

## Artifact Set

- Dataset: `results/autonomous_growth_dataset.jsonl`
- Manifest: `results/autonomous_growth_manifest.json`
- Run log: `results/autonomous_growth_run.log`
- Threshold calibration artifact: `results/thresholds_phase1b-ckpt_step_0000157204-N50.json`
- Driver: `code/autonomous_data_loop.py`

The dataset has `455` valid JSONL rows and the run manifest reports
`stopped_early=false`.

## Base Snapshot

- Base snapshot id: `ckpt_step_0000157204`
- Base checkpoint: `runs/base/main/checkpoints/ckpt_step_0000157204.pt`
- Checkpoint sha256:
  `eeb58ff2308d1691ca36ef8f852764581b9926b3d891afd75b707f88dea6f4f6`
- Git sha recorded by samples: `36f0591`
- Base tokens: `5,151,260,672`
- Base step: `157,204`
- Corpus id: `data.bin`
- Sampler seed: `42`

This was a pre-gate run on the live real-scale base snapshot. It is valuable
for pipeline validation, early surrogate analysis, and scale-profile design, but
it is not a final saturated-base commit gate by itself because the base had not
yet reached the original `>=8B` saturation rule.

## Base Run Profile

The run used the current `BASE_RUN_SPEC` family:

- Expected base params: `57,364,307`
- Width: `dim=448`
- Layers: `16`
- Heads: `7`
- Head dim: `64`
- FFN multiplier: `3`
- Factorized embedding rank: `320`
- Vocabulary size: `26,112`
- Sequence length: `256`
- Optimizer: `sf_normuon`
- Learning rate: `0.01`
- Warmup steps: `2,000`
- Weight decay: `0.05`
- Precision: `bf16`
- Device: `cuda`
- Actual probe batch: `128`
- Batch plan: `micro_batch=128`, `accum=1`, `seq_len=256`
- Performance fast path: `true`
- Island optimizer warmup used by probe: `200`

## Candidate Generation And Ladder

- Generator seed: `0`
- Generation id: `0`
- Target accepted candidates: `200`
- Attempts: `202`
- Budget rejects: `2`
- Dry run: `false`

Progressive-fidelity ladder:

| Tier | Probe steps | Rows | Promotion rule |
|---:|---:|---:|---|
| 0 | 20 | 200 | safety survivors |
| 1 | 50 | 200 | top 40 composite |
| 2 | 200 | 40 | top 15 composite |
| 3 | 400 | 15 | terminal dataset tier |

Rows per tier:

```text
N=20   200/200
N=50   200/200
N=200   40/40
N=400   15/15
```

## Distribution Snapshot

`loss_drop_vs_base_last` by tier:

| Tier | N | Min | Median | Mean | Max |
|---:|---:|---:|---:|---:|---:|
| 0 | 20 | 0.000000 | 0.000024 | 0.000130 | 0.000832 |
| 1 | 50 | -0.000701 | 0.001103 | 0.001121 | 0.002739 |
| 2 | 200 | 0.005189 | 0.005643 | 0.005813 | 0.006439 |
| 3 | 400 | 0.006494 | 0.007595 | 0.007350 | 0.007848 |

The top tier shows a strong and fairly tight positive band: all `15` promoted
N=400 candidates improved over the frozen base on the recorded CRN probe.
However, this is still a short-probe signal, not a full training commitment
verdict.

## N=400 Candidates Ranked By Raw Loss Drop

| Candidate | Added params | N400 drop | Drop / Mparam | Drop / second | Depth | Attention sequence |
|---|---:|---:|---:|---:|---:|---|
| `rl_s0_482765fd16231a74` | 4,417,281 | 0.007848 | 0.001592 | 0.004690 | 2 | `relu2/sigmoid` |
| `rl_s0_a2ba7ccfddc3ab97` | 6,625,473 | 0.007829 | 0.001054 | 0.004512 | 2 | `relu2/sigmoid` |
| `rl_s0_5d5565758997f4e7` | 2,911,553 | 0.007725 | 0.002573 | 0.005364 | 1 | `sparse` |
| `rl_s0_c40970b87b75c29f` | 2,614,081 | 0.007627 | 0.002856 | 0.003980 | 1 | `mamba` |
| `rl_s0_cab53dddf99c8c80` | 4,627,414 | 0.007615 | 0.001481 | 0.004629 | 2 | `mamba2/sigmoid` |
| `rl_s0_194f9a641a535c73` | 5,220,097 | 0.007612 | 0.001349 | 0.004685 | 2 | `relu2/sigmoid` |
| `rl_s0_8862ecf9f3b28aad` | 3,020,886 | 0.007607 | 0.002498 | 0.005378 | 1 | `mamba2` |
| `rl_s0_58faed173333abe7` | 8,236,061 | 0.007595 | 0.000838 | 0.003250 | 4 | `sparse/mamba/sigmoid/sigmoid` |
| `rl_s0_a5fd22a457b21595` | 2,208,641 | 0.007504 | 0.003333 | 0.005363 | 1 | `softmax` |
| `rl_s0_8b86f9fb31f85c4e` | 2,409,345 | 0.007438 | 0.003032 | 0.005236 | 1 | `relu2` |
| `rl_s0_8e4cfd69233c9b5a` | 4,617,117 | 0.007172 | 0.001506 | 0.004686 | 2 | `relu2/sigmoid` |
| `rl_s0_4f2f06dd3c8d6cda` | 4,015,439 | 0.007009 | 0.001675 | 0.004554 | 2 | `sparse/sigmoid` |
| `rl_s0_4c471a56506272c3` | 4,918,607 | 0.006657 | 0.001336 | 0.004461 | 2 | `sparse/sigmoid` |
| `rl_s0_11d454648f6b1228` | 3,613,121 | 0.006512 | 0.001779 | 0.004515 | 1 | `sigmoid` |
| `rl_s0_bb8145f311d81c19` | 3,613,121 | 0.006494 | 0.001773 | 0.004496 | 1 | `sigmoid` |

## Efficiency Takeaways

Raw top candidates:

- `rl_s0_482765fd16231a74` is the best raw N=400 drop.
- `rl_s0_a2ba7ccfddc3ab97` is very close in raw drop but less efficient by
  added-parameter budget.

Parameter-efficient candidates:

- `rl_s0_a5fd22a457b21595`: best N=400 drop per Mparam, `+2.21M`, softmax,
  depth 1.
- `rl_s0_8b86f9fb31f85c4e`: second per Mparam, `+2.41M`, relu2, depth 1.
- `rl_s0_c40970b87b75c29f`: third per Mparam, `+2.61M`, mamba, depth 1.
- `rl_s0_5d5565758997f4e7`: strong sparse one-layer candidate, `+2.91M`.
- `rl_s0_8862ecf9f3b28aad`: strong mamba2 one-layer candidate, `+3.02M`.

The most important pattern is that the best cost-normalized N=400 candidates are
mostly shallow and cheap. Large depth-4 candidates can improve, but they are not
the obvious first commit choice under a compute-efficiency lens.

## Interpretation

This run gives a real signal that append-Lego growth is not just alive but
measurably trainable under the probe: the top-tier candidates all improved after
400 island steps and none of the terminal candidates broke the deterministic
safety rules.

It does **not** yet prove:

- that the best N=400 short-probe candidate is the best long-horizon growth
  candidate,
- that a learned predictor trained only on this run can make direct commit
  decisions,
- that small-scale results will transfer to the current real-scale base,
- or that the pre-gate base behaves like a saturated base.

Use the dataset as:

```text
real-scale pre-gate evidence -> predictor bootstrap / analysis / candidate prior
real saturated base          -> future verification and commit gate
small-scale surrogate        -> cheap idea filter only, if transfer is measured
```

## Next Recommended Research Step

Do not replace the current real-scale evidence with a tiny model run. Preserve
this real-scale run as the anchor, then run a smaller-scale pilot as a
**transfer experiment**:

1. Add a `ScaleProfile` field to future samples.
2. Fix the autonomous writer so each completed candidate is persisted
   immediately, not only after a full tier flush.
3. Train a first tabular predictor on this 455-row dataset using strict
   generation/fidelity-aware validation.
4. In parallel or after that, create a tiny base profile around `5M` parameters
   and run the same candidate generator at an appropriately scaled Lego budget.
5. Test whether the tiny-scale ranking beats random when replayed on the
   current real-scale base at N=50/N=200.

The 5M system can be a fast data factory, but only if it is explicitly labeled
as a different scale and validated against the 57M base. Its labels should not
be pooled naively with this dataset.
