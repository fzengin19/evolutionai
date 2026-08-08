# Internal Memory Cortex -- deferred research note (2026-07-06)

## Status

This is a **deferred architecture idea**, not an active implementation plan.
Do not build it for the current ~58M base. The near-term priority remains:

1. finish and validate the generational growth system,
2. collect successful growth-cascade data,
3. train a useful growth-rejection predictor,
4. grow the model into a substantially stronger coding/general base,
5. only then revisit internal memory organs.

The expected useful scale is **after the base is meaningfully smarter** (roughly
1-2B+ as a practical first target, and more likely 4B+ for serious always-on
memory behavior). At 58M, this idea may be tested only as a tiny mechanism probe;
quality success is not expected.

Central backlog: all forward-looking A/B ideas, including Memory Cortex slices,
Kalman-style memory, BP-style attention refinement, Hopfield branches, and parked
geometry ideas, are indexed in
`docs/plans/2026-07-08-future-ab-experiment-backlog.md`.

Important framing: this is **not** an "external AutoMemory-lite first, internal
memory later" bridge. The intended direction is an inside-out end-state architecture.
Any small early experiment must be a real slice of the end-state organ design, not a
throwaway memory-file/RAG policy that later gets replaced.

## User Thesis

The long-term target is not an external Laravel-side Graph RAG as the primary
memory. The primary memory should live **inside the model architecture**:

- fixed maximum capacity,
- session-independent state,
- connected directly to selected backbone layers,
- learned read/write interfaces,
- able to update a bounded plastic memory region,
- able to consolidate selected experiences during an offline "dream" phase.

Laravel or any external service may still hold a very long archive / adaptive RAG
fallback, but that is a second-tier long-memory store. The core idea here is an
internal memory organ: a plastic neural tissue attached to the model, not a
database bolted onto the prompt.

This note consolidates the earlier "hippocampus organ" idea from the background
work plan into a more concrete future candidate: **Memory Cortex**.

## Inside-Out Organ Architecture

The end-state system is built from the inside outward:

```text
Neocortex        = the core language/code model being trained now
Short memory     = fast internal working/episodic organ attached around it
Long memory      = slower, larger internal/external archive organ around that
Dream phase      = offline consolidation and self-training loop
Growth controller= detects bottlenecks and grows the organ that needs capacity
```

The long-term target is not one monolithic model plus tools. It is a set of
cooperating neural organs, each with bounded state, trainable interfaces, and its
own growth path. If Lego growth works for the neocortex, the same idea should be
generalized to memory organs:

- start with a small organ,
- freeze what is already useful,
- add a new trainable shard where the bottleneck is,
- probe whether the new shard helps,
- saturate it,
- then repeat.

This means short-term memory, long-term memory, dream/consolidation, routing, and
eventually self-model components are all **growable subsystems**, not fixed
helpers. The project should avoid one-off auxiliary modules that cannot later be
grown, frozen, probed, or rolled back under the same discipline as the neocortex.

## Candidate Shape

Start with a small, addable organ:

```text
InternalMemoryCortex
  - initial size: ~30M parameters
  - addable shards: ~5M parameters each
  - first build: 6 shards x 5M, or 7-8 smaller specialist shards
  - attached to selected backbone layers through learned read/write gates
  - external archive optional, but not required for the organ to run
```

Possible shard roles:

- short-term working traces,
- episodic/error memory,
- procedural coding patterns,
- self-state / model-version memory,
- planning traces,
- verified solution templates,
- contradiction / obsolete-memory cleanup.

The first implementation should prefer **sharded memory** over one monolithic
block. Shards make capacity expansion, freezing, rollback, and ablation easier.

Each shard is a real future Lego candidate. A 5M shard is not a temporary adapter;
it is a permanent memory-capacity unit that can be frozen, saturated, audited, and
extended by another 5M shard when that organ becomes the limiting factor.

## Interface to the Backbone

Memory Cortex sits beside the main network and connects to selected layers:

```text
layer_i hidden
  -> read_query_i
  -> memory shard selection
  -> memory response
  -> learned gate_i
  -> residual injection into layer_i hidden

layer_i hidden
  -> write_policy_i
  -> volatile state / fast-weight update
  -> optional later consolidation
```

Required controls:

- learned per-layer read gate,
- learned per-layer write gate,
- salience / novelty score,
- confidence score,
- rollbackable memory checkpoint,
- strict distinction between volatile state and persistent state.

The model should be able to use memory without emitting intermediate reasoning
tokens. Memory lookup and latent reasoning happen inside hidden states; only the
end-state answer is decoded.

## Candidate Mechanisms

The organ does not have to be a plain embedding table. Candidate mechanisms:

1. **Mamba/SSM memory shards**
   - Good for compact recurrent state and long temporal traces.
   - Risk: persistent state can drift or saturate.

2. **TTT-style fast-weight shards**
   - The hidden state is a small learnable model updated at test time.
   - Good candidate for bounded inference-time plasticity.

3. **Modern Hopfield / attractor shards**
   - Good for stable associative recall and denoising.
   - Useful for "pull this vague cue toward a known memory" behavior.

4. **Sparse memory layers**
   - Adds capacity with limited active compute.
   - Good for factual/procedural storage if routing is reliable.

5. **HyperLoRA memory**
   - Memory does not directly answer; it generates temporary low-rank deltas for
     selected backbone layers.
   - Very powerful but higher risk; use only after simpler memory is proven.

The first serious experiment should probably be:

```text
Mamba/TTT hybrid shard
+ learned read/write gates
+ volatile state
+ verified offline consolidation
```

## Inference-Time Learning Policy

Do **not** train the full memory organ weights freely on every inference request.
That is too easy to poison. Use three plasticity levels:

1. **Volatile state**
   - Fast, per-session or short-horizon updates.
   - Discardable.

2. **Fast weights / small deltas**
   - Bounded updates to a tiny subset of memory parameters or low-rank deltas.
   - Rollbackable.

3. **Persistent shard weights**
   - Updated only during validated consolidation.
   - Requires eval/regression gates before becoming the new memory version.

Persistent write rule:

```text
experience -> score -> verify -> compress -> write candidate
candidate -> regression eval -> accept or rollback
```

No unverified self-generated content becomes permanent memory.

## Dream / Consolidation Phase

The "dream" phase is an offline consolidation loop. It uses no new external data,
but it is not empty learning: it replays the model's own validated experience log,
error history, task traces, and memory conflicts.

Dream tasks:

- replay solved failures,
- compress long episodes into short memory records,
- generate counterfactual near-miss cases,
- link related memories,
- detect contradictions,
- decay obsolete memories,
- promote high-value patterns into internal memory shards,
- optionally distill repeated patterns into small adapters,
- run regression checks before accepting the new memory checkpoint.

This is the right place to move selected knowledge from external long-memory /
event logs into internal Memory Cortex. It is also the right place to reject
poisoned, low-confidence, or obsolete memories.

## Why Not Now

This is deliberately later than the current growth work.

Reasons:

- The 58M base is too weak for the memory organ to show its intended behavior.
- The project first needs a reliable grow-and-saturate loop.
- The growth predictor/cascade must prove it can choose useful new capacity.
- Internal memory adds a second moving target: architecture plus plasticity.
- Inference-time learning without strong validation can self-poison the model.
- We do not yet have the eval ladder for persistent memory quality, memory
  poisoning, contradiction repair, dream benefits, and regression risk.

At 58M, only tiny mechanism checks are reasonable:

- can a shard be attached without destabilizing loss?
- can a read gate learn to use a synthetic memory?
- can a write gate update volatile state deterministically?

These mechanism checks must not be confused with evidence that Memory Cortex is
ready for the real model.

If mechanism checks are ever run early, they must preserve the end-state architecture:
no standalone file-memory specialist as a substitute for the internal organ, no
prompt-only RAG scaffold, and no unversioned external policy that cannot be folded
into the organ system. Small is allowed; structurally disposable is not.

## Activation Gate

Revisit this idea only when all of the following are true:

- generational growth is working end-to-end,
- at least one grown generation improves cleanly,
- the cascade/predictor pipeline has real labeled data,
- the model is large enough to benefit from internal memory,
- evals exist for memory recall, memory update, poisoning resistance, and dream
  consolidation,
- rollback/versioning exists for memory checkpoints.

Until then, this remains a saved research direction.

## Relationship to the Growth Roadmap

Memory Cortex should be treated as a future **brain-organ Lego**, not as a base
redesign. It can later enter the candidate catalog as:

```text
organ_type = internal_memory_cortex
shards = 6
shard_size = 5M
read_layers = [...]
write_layers = [...]
plasticity = volatile | fast_delta | consolidated
dream_phase = enabled
```

The growth system decides whether attaching this organ improves the model under a
cost-normalized evaluation. Older shards can be frozen; new shards can be added in
5M increments, matching the project's frozen-growth philosophy.

## Universal Growth Rule

Once the generational growth system is proven on the neocortex, reuse the same
logic for every organ:

```text
detect bottleneck -> propose organ-specific Lego -> probe -> accept/reject
-> train only the new shard/window -> saturate -> freeze/roll forward
```

Examples:

- neocortex bottleneck -> add reasoning/code block,
- short-memory bottleneck -> add fast-memory shard,
- long-memory bottleneck -> add archive/compression shard,
- dream bottleneck -> add consolidation/planning shard,
- routing bottleneck -> add gate/router capacity.

The system should eventually learn not only **which Lego to add**, but **which
organ needs growth**. That is the natural extension of the current growth
surrogate: from "choose the next neural block" to "choose the next organ
capacity expansion."

## Saved Future Mechanisms

The following ideas are saved as future mechanism families. They should not be
mixed into the current 58M-base growth campaign, but they should remain visible
for later roadmap planning.

### Anchor Drift And Domain Regression

Before memory writes or organ growth are trusted, the model needs a cheap way to
measure whether a candidate damages old capabilities. The planned anchor-drift
vector is the near-term form:

```text
fixed domain anchors -> forward-only losses / logit shifts -> drift vector
```

For Memory Cortex, the same idea becomes a memory-regression gate:

- old-domain anchors,
- memory recall anchors,
- contradiction anchors,
- poisoning anchors,
- self-state/version anchors.

No memory checkpoint should be accepted if it improves a new task while damaging
these anchors beyond a calibrated margin.

### Hierarchical Heads And Fusion

A later architecture may add domain or skill heads at different depths, then
combine them through a learned fusion module. This is saved as a future auxiliary
head direction, not as a replacement for the current tied language head.

Design intent:

```text
selected hidden layers -> auxiliary skill heads -> fusion module -> logits
```

Risks:

- logit calibration can drift,
- routing can become harder than the task,
- head count changes can create brittle shape contracts,
- early models may overfit a head instead of improving the shared backbone.

Safer staging:

1. diagnostic heads with no decoding authority,
2. frozen auxiliary heads used only for probes,
3. learned fusion evaluated offline,
4. decoding-capable fusion only after regression anchors are strong.

If a fusion module is ever built, it should accept a variable number of head
sources by treating them as a sequence of source tokens, rather than resizing a
fixed projection whenever a new head is added.

### Horizontal Growth / Net2Wider

Append-Lego depth growth is the active path. Horizontal growth is saved as a
separate function-preserving candidate family:

```text
selected block -> widen internal hidden dimension -> preserve output -> train
```

Acceptance gate:

- output before/after expansion stays numerically close,
- attached loss jump stays near zero,
- optimizer-state policy is logged,
- width delta and added parameter count are first-class candidate fields,
- cost-normalized comparison beats an append-Lego baseline at the same budget.

This is most useful when depth growth stalls but a known useful block appears
capacity-limited.

### Circadian Adapters And Consolidation

The day/night idea maps to a future memory-plasticity policy:

```text
day phase:
  frozen backbone + temporary adapters / volatile memory
  collect hard cases, failures, and high-loss traces

consolidation phase:
  filter traces
  generate near-miss variants
  train a bounded memory shard or small delta
  run regression anchors
  accept or rollback
```

Persistent memory weights must not be trained freely on raw interactions. The
consolidation phase is the only place where selected experiences may become
durable memory, and every accepted memory checkpoint must be rollbackable.

### Implicit Reasoning

The desired long-term direction is not visible reasoning tags as the main source
of extra compute. Reasoning should eventually happen through hidden-state
dynamics, recurrent state, and memory interaction:

```text
hidden state -> recurrent / memory update -> hidden state -> decoded answer
```

This requires:

- bounded inference-time state,
- read/write gates,
- regression anchors,
- rollbackable state,
- evals for hidden reasoning benefits without output-token crutches.

Until those exist, implicit reasoning remains a saved mechanism direction.

## Connection To The Scale Profile Note

Scale-dependent organ planning is tracked in
`docs/plans/2026-07-07-scale-profile-and-future-organ-roadmap.md`.

Memory organs should inherit the same scale discipline as neocortex growth:

```text
organ shard size ~= fraction of current model / organ size
probe ladder     ~= profile-dependent
candidate budget ~= measured cost vector, not nominal params
```

This prevents a memory shard that is reasonable at one scale from becoming either
too large for a small surrogate or too small to matter for a larger base.
