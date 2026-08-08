# Protocol: From-Scratch Co-Adaptive Dynamic Exit

## Status

PRE-REGISTERED before implementation and before the new training run.

This experiment tests the surviving dynamic-exit hypothesis after two
saturated-checkpoint transplant failures:

1. a learned post-hoc gate stayed closed;
2. forcing the repeated pass open caused a monotonic validation collapse.

The narrower hypothesis is that shared-weight recurrence can work only when
the trunk and its exit policy co-adapt from initialization.

## Historical Control

Do not retrain the normal 57M model. The control is the immutable backup of
the completed historical run under `runs/base/main-backup-57m-5b-train`:

- architecture and parameters: `BASE_RUN_SPEC`, 57,364,307 parameters;
- seed: 42;
- sequence length: 256;
- effective batch: 128 sequences;
- optimizer: `sf_normuon`, eta `0.01`, warmup 2,000, weight decay `0.05`;
- corpus and tokenizer: the current verified `data/data.bin` pipeline;
- validation: the fixed seed-0 stream, every 1,000 optimizer steps.

The historical telemetry provides matched validation points. Its retained
autosaves provide exact model snapshots at:

```text
2931, 5862, 8802, 11884, 14920, 17813
```

The new arm saves at those same optimizer steps. No duplicate control GPU run
is authorized.

## New Arm

Run id:

```text
experiments/dynamic-exit-from-scratch-coadapt
```

The model starts from the same fresh-build initialization policy and seed as
the historical control. The only architectural change is a smooth,
content-dependent second pass in two macro stages:

- stem: blocks `[0, 4)`, one pass;
- recurrent stage A: blocks `[4, 8)`, one or two passes;
- recurrent stage B: blocks `[8, 12)`, one or two passes;
- synthesis: blocks `[12, 16)`, one pass.

For each recurrent stage during differentiable training:

```text
y1 = stage(x)
y2 = stage(y1)
p  = sigmoid(gate(y1))
g  = exploration_floor + (1 - exploration_floor) * p
y  = y1 + g * (y2 - y1)
```

The same `g` blends the stage's recorded per-block inputs so downstream hyper
taps remain aligned with the selected representation.

Policy:

- hard maximum: 2 total passes per recurrent stage;
- gate projection: zero weight, bias initialized for base probability `0.10`;
- exploration floor: `0.20 -> 0.00` linearly over steps `0..2000`;
- compute penalty: zero through step 2,000, then linearly reaches `0.001` at
  step 5,000 and remains there;
- no clamp or ReLU dead zone;
- soft recurrence for training and primary validation;
- hard sample-level halting is an inference diagnostic, not the training path.

The arm adds 898 gate parameters (`2 * (448 + 1)`), less than 0.002% of the
historical model.

## Training Budget And Batch Equivalence

- target: 20,000 optimizer steps;
- target tokens: 655,360,000;
- validation every 1,000 steps;
- checkpoint at every historical autosave step plus a closing checkpoint;
- telemetry every 50 steps;
- web start, stop, and automatic resume through the existing dashboard.

The recurrent arm uses micro-batch 64 x accumulation 2 because the second
passes do not fit at micro-batch 128 on the 16 GB device. This preserves the
same 128 sequences and 32,768 tokens per optimizer step, and consumes the same
ordered sampler slice. It is not claimed to be floating-point byte-identical
to a single micro-batch of 128; the acceptance tests must bound the
accumulation-only control difference.

## Readouts

At every matched validation point:

- historical and co-adaptive validation loss;
- loss delta;
- train loss and throughput;
- peak VRAM;
- stage A/B mean gate probability;
- fraction above the hard threshold;
- expected extra passes;
- exploration floor and active compute penalty.

At retained autosave points, a post-run analyzer may load both snapshots and
evaluate additional fixed streams.

## Verdict

This first run is exploratory because the historical control has only one
training seed. It is promising only if all hold:

1. no NaN/Inf, resume failure, or causality failure;
2. the gate remains content-varying and does not collapse to always-off or
   always-on;
3. the new arm improves matched validation loss at step 20,000 and its late
   trajectory is not worsening relative to the historical control;
4. the quality gain is reported together with its wall-clock and expected-pass
   cost.

A positive result authorizes a multi-seed confirmatory experiment. It does not
directly promote experiment code into `evolutionai/`.
