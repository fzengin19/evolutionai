# New base redesign -- master plan (2026-07-05)

Consolidates the decisions from the dead-twin finding, the DeepSeek-tech
review, the balanced-design sizing, and the three independent hybrid
layouts (synthesis). Supersedes nothing already committed; the shuffled
sampler detail lives in `2026-07-05-shuffled-single-pass-sampler-plan.md`
and is one workstream here.

The current base run is STOPPED. Nothing live is touched by this plan;
the USER launches the new run after every gate is green.

## Why a new base (not a patch of the running one)

Three compounding reasons, each verified:
1. Full-active capacity. The current build wraps every layer in
   `MaskedBlock(Block, Block)` at mask=1, so 40.6% (16.23M params) is a
   DEAD twin that never runs, never trains, only bloats VRAM + every
   500 MB checkpoint. Real active capacity today is ~23.8M, not "40M".
   Getting more ACTIVE capacity needs a rebuild (collapse-and-continue
   cannot ADD capacity), so a fresh start is the honest lever.
2. Balanced sizing. `ffn_mult=2` (2.0x) is a lean FFN; hyper-connections
   expand residual bandwidth for depth but NOT FFN. Rebalancing to a
   healthy FFN + a modestly wider residual removes the per-layer
   bottleneck for the frozen base that everything grows on top of.
3. Better hybrid + data pipeline. A cleaner layer layout (below) and a
   shuffled single-pass sampler (data-efficiency) are both worth baking
   into a from-scratch base rather than retrofitting.

Cost of restarting: the stopped run is at 720M / 20B = 3.6% of budget
(~40 min). The current 720M model is discarded deliberately.

## Non-goals (explicitly OUT of the base)

- MLA, DeepSeekMoE, DSA/CSA/HCA. These are giant-model / long-context /
  inference-serving levers; at ~57M dense and seq_len 256 they add
  complexity for ~zero quality. The frozen-base + Lego paradigm lets us
  introduce any of them LATER as grown blocks (per-block mechanisms are
  not locked by the base; MLA is even post-hoc convertible -- TransMLA).
- MTP. Multi-token prediction hurts at small scale; revisit once the
  model has grown.
- sigmoid / relu2 / latent-position / mamba1 axes in the base. Unproven
  or dominated at this scale; they stay growth-time A/B challengers.

## Frozen architecture spec (the numbers)

| field | current | NEW |
|---|---|---|
| dim (d_model) | 320 | 448 |
| n_heads | 5 | 7 (head_dim 64, full-width) |
| head_dim | 64 | 64 |
| n_layers | 14 | 16 |
| ffn (SwiGLU) mult | 2 (768) | 3 (hidden 1344, 3.0x) |
| factorized_emb_rank | 192 | 320 (rank/dim 0.71; lands ~57.4M zero-dead) |
| vocab | 26112 | 26112 |
| block form | MaskedBlock(Block, Block) | MaskedBlock(Identity, Block) |
| cross form | MaskedCross(hyper, hyper) | MaskedCross(none, hyper) |
| ACTIVE params | ~23.8M | ~57.36M (truly all-active, both twins gone) |
| expected_param_count | 39,999,220 | RE-PIN to 57,364,307 (both twins dropped) |

Balance check at the NEW config: per attention layer, attn params
(4 d^2 ~ 803K) vs FFN params (3 d h ~ 1.81M) => FFN:attn ~ 2.25:1, the
standard FFN-dominant ratio. Residual 448 stays moderate (hyper carries
depth). Aspect ratio d/L = 28.

## The 16-layer hybrid layout (synthesis of three designs)

Consensus across all three independent designs: 7x mamba2 memory
backbone, softmax at the exit, hyper on the deep tail only, avoid
sigmoid/relu2/latent/mamba1. Resolved disagreements: bottom layers are
LOCAL not global (Turkish is agglutinative -- morphology resolves in
micro-context; do not spend O(n^2) on un-abstracted raw tokens); 4 global
layers (lean, best as sequence length grows later); interior globals are
DIFFERENTIAL (noise-cancelled) ONLY after the real subtractive form is
implemented (see Workstream 1) -- otherwise softmax.

GLOBALS ARE SOFTMAX (differential gate returned NO-GO -- see W1 result and
experiments/differential_validation). The interior globals were meant to
be differential; the binding experiment showed differential does NOT beat
softmax at our scale (seq <= 256) when both train to convergence, so the
mechanical fallback triggers: L4/L8/L12 = softmax. differential stays a
growth-time challenger.

| L | mixing | position | cross | role |
|---|---|---|---|---|
| 0 | sparse | rope | none | raw-token local morphology (cheap) |
| 1 | mamba2 | nope | none | early linear memory |
| 2 | sparse | rope | none | local morphology reinforce |
| 3 | mamba2 | nope | none | memory carry |
| 4 | softmax | rope | none | global @25% (after abstraction) |
| 5 | mamba2 | nope | none | |
| 6 | sparse | rope | none | |
| 7 | mamba2 | nope | none | |
| 8 | softmax | rope | none | global @50% |
| 9 | mamba2 | nope | hyper | deep-tail hyper begins (i >= 9 = 60%) |
| 10 | sparse | rope | hyper | |
| 11 | mamba2 | nope | hyper | |
| 12 | softmax | rope | hyper | global @75% |
| 13 | mamba2 | nope | hyper | |
| 14 | sparse | rope | hyper | |
| 15 | softmax | rope | hyper | global exit synthesis |

Distribution: 4 softmax = 4 global (O(n^2)); 7 mamba2 + 5 sparse = 12
efficient (linear / windowed). Bottom local, globals at 25/50/75/exit.
Only 4 O(n^2) layers keeps the frozen base cheap when the sequence length
is extended later.

Layout rule (rewrite `genesis_hybrid_block_specs`, keep the name / single
source). Mixing by PRECEDENCE (higher wins, so table and rule cannot
disagree):
  1. index in {4,8,12} OR the last index -> softmax (the 4 globals)
  2. odd index -> mamba2
  3. else -> sparse
position = nope on mamba2 else rope; cross = hyper for i >= floor(0.6*L)
else none; ffn = swiglu, norm = pre_rms everywhere.

Unchanged from the current spec (the redesign touches ONLY
dim/heads/layers/ffn/block-form): `seq_len = 256`, `sparse_window = 128`,
`sparse_anchor_period = 16`, qk_norm on, tied factorized embedding,
sf_normuon, weight_decay 0.05, warmup 2000, 20B token budget.

## Workstreams

### W1 -- Real differential attention (DONE; base inclusion = NO-GO)

OUTCOME: the implementation is done and correct (unit + independent-
reference tests green). The binding retrieval experiment returned NO-GO
for BASE inclusion -- differential does not beat softmax at seq <= 256 on
convergence -- so L4/L8/L12 use softmax (above). The differential code
stays as a growth-time challenger. The rest of this section records the
implementation that was built and validated.


The repo's `differential` axis is a PROXY: it CONCATENATES two attention
halves (`cat([attn1, attn2*lambda])`) instead of the DiffTransformer map
`(softmax(q1 k1^T) - lambda * softmax(q2 k2^T)) V`. Its own docstring
says "Realize the subtractive form before relying on it." L4/L8/L12
depend on the real property, so this is done FIRST.

Realization (SDPA-friendly -- subtraction distributes over the V matmul):
`out = SDPA(q1,k1,V) - lambda * SDPA(q2,k2,V)` with SHARED V (not split),
q/k split into two half-head-dim groups, a learnable per-head `lambda`
with the paper's parametrization + init, and the paper's output sublayer
norm + (1 - lambda_init) scaling.

ROPE INTERACTION (resolved, done): rotate_half RoPE is applied to the
FULL head_dim upstream and pairs dim i with i+half, so a naive [:half] |
[half:] split severs every rotation pair. Fixed with a PAIR-PRESERVING
split (each differential group holds complete rotate_half pairs -> a valid
relative-position map over a frequency subset); requires head_dim % 4 == 0
(64 ok). Covered by real-RoPE tests.

SCALE (RESOLVED against the official DiffTransformer, ICLR 2025): the
paper scales each group's map by `1/sqrt(d)` where `d` is the PER-GROUP
head dim. Each group here has `head_dim/2` dims, so scale =
`1/sqrt(head_dim/2)`. SDPA's own default on the half-width q is already
`1/sqrt(head_dim/2)`, so it matches; the code passes it explicitly for
clarity. (An earlier draft wrongly said the paper wants `1/sqrt(head_dim)`
-- that was the plan's error, not the code's.) LAMBDA (also confirmed): a
single SCALAR shared across heads (`lambda = exp(lq1.lk1) - exp(lq2.lk2) +
lambda_init`, with `lq*/lk* in R^{head_dim/2}`), NOT per-head -- the
per-head flexibility comes from the output sublayer norm. The code matches
this.

Numerical gate: keep an INDEPENDENT reference (recomputes scale, lambda,
and the split from the paper formula WITHOUT calling the axis's own
`_half_scale`/`_lambda`/`_pair_split`), so a bug in those methods cannot
hide by being shared with the reference. The behavioural fidelity gate is
still the retrieval proof below, not the numerical test.

FUNCTION-PRESERVING CONTRACT (do not miss this): today `lambda` inits to
ZERO on purpose, so a docked differential is function-preserving at
step 0 -- the growth catalog relies on this to dock differential as a
mutation. The paper's `lambda_init ~ 0.8` BREAKS that. Decide and record
which holds:
  (a) the MaskWrapper gate already provides function-preservation at dock
      (mask/gate ~ 0) independent of lambda -> the base can use paper
      lambda_init freely; OR
  (b) differential needs TWO init modes -- FP (lambda=0) for growth
      docking, paper-init for a base layer -- selected by a constructor
      arg set only in the base layout.
The growth-docking path (dock -> ramp -> commit) MUST be re-verified
green after the change, not just unit tests.

Gates (all must pass before it enters the base):
- Numerical: matches the TRUE DiffTransformer reference (see SCALE
  CAUTION) on random inputs to tolerance.
- Causal: no future-token leakage (shifted-input probe).
- Noise-cancellation: on a synthetic retrieval probe, real differential
  beats plain softmax (the property the proxy lacked).
- Stability: a short from-scratch run shows no loss spike vs softmax.
- Growth-contract: the docking path still commits differential without
  regression (the FP decision above holds in practice).
- Blast radius: audit every current `differential` user (growth catalog,
  tests) so changing its forward does not break a dependant.

BINDING FALLBACK (not advisory): 3 of the 4 global layers (L4/L8/L12) are
a never-run implementation going into the IRREVERSIBLE frozen base. So the
switch is MECHANICAL, decided by the W1 gates -- not a judgment call:
  IF all W1 gates pass INCLUDING the noise-cancellation retrieval proof
     AND the short-train stability proof (not unit tests alone)
  THEN L4/L8/L12 = differential.
  ELSE L4/L8/L12 = softmax, and real differential stays a growth-time
     challenger (docked later, never baked into the frozen base).
Unit-test-green is NOT sufficient; the retrieval + stability evidence is
the trigger. When in doubt, softmax -- the base is unfixable after freeze.

### W2 -- Full-active base build (TWO dead twins, not one)

There are TWO dead twins in the base build; BOTH must be collapsed, or the
"zero dead-twin" claim is false (an earlier count missed the cross twin):

1. BLOCK twin. `network._build_block(lego_spec=None)` builds
   `MaskedBlock(Block, Block)`; change the base branch to
   `IdentityBlock(dim)` -> `MaskedBlock(IdentityBlock, Block)`. Drops the
   ~46M block twin. Verified: no growth operator uses the base blocks'
   base branch.
2. CROSS twin. In the base cross build, `base_cross` defaults to the SAME
   kind as `new_cross` (network.py: `base_cross = spec.get("base_cross",
   spec.get("cross", ...))`), so a hyper layer becomes
   `MaskedCross(hyper, hyper)` -- a dead ~2.82M hyper twin. Fix:
   `genesis_hybrid_block_specs` must EXPLICITLY emit `base_cross="none"`,
   `new_cross=<the cross kind>`, `mask=1.0` per layer (writing only
   `cross: hyper` is NOT enough -- the network default would rebuild
   `MaskedCross(hyper, hyper)`). Result: `MaskedCross(none, hyper)` at
   mask=1 -- byte-exact (base never runs), uniform type for growth, twin
   gone.

BLAST RADIUS (W2): `tests/unit/model/test_a7_cross_prior_flow.py` reaches
`net.blocks[layer].base.cross` assuming the base branch is a real Block.
After W2 the base is an IdentityBlock (no `.cross`). Update that test to
read `new.cross`, or build an explicit Block+Block fixture for the cases
that genuinely need a parameterized base branch. Audit for any other
`.blocks[i].base.<axis>` reader before flipping the builder.

After BOTH twins: truly zero dead-twin params. Measured all-active totals:
rank 256 -> 55,664,467; rank 320 -> 57,364,307.

### W3 -- Shuffled single-pass sampler

Per `2026-07-05-shuffled-single-pass-sampler-plan.md`: globally shuffled,
non-overlapping window permutation, one pass ~= the whole budget, random
per-pass tiling offset, seed + cursor checkpointed for byte-exact resume.
New `Corpus` ABC impl injected via wiring; no flag.

### W4 -- Spec re-pin + lr re-check

- Update `BaseRunSpec`: dim 448, n_heads 7, n_layers 16, ffn_mult 3,
  factorized_emb_rank 320, lr 0.01, and `expected_param_count` to
  57,364,307 (both twins dropped); mirror-lock test updates.
- lr: default lr=0.01 (schedule-free + 2000-step warmup tolerate the
  320->448 width change). NO comparison against the old base. RECOMMENDED
  cheap safety gate (reviewer): a quick 0.01-vs-0.007 A/B on the NEW arch
  alone, short budget -- catches a width-induced lr mismatch before the
  50-hour run for ~an hour. USER decides mandatory vs skip; default 0.01
  if skipped.

## Validation gates (green before the USER launches)

1. HARD -- Resume byte-exact (sampler cursor+seed AND model/optimizer).
   This project was burned by round-transition and seq_len-resume bugs;
   the cursor sampler is that failure class. Prove the window sequence and
   losses match a single uninterrupted run across a checkpoint boundary.
2. HARD -- Differential correctness (W1 gates above).
3. Param count: built network's all-active count == the re-pinned
   `expected_param_count` (57,364,307); assert BOTH block-base AND
   cross-base twin params == 0 (the earlier miss was cross-base).
4. Build + forward + one train step on GPU at the new spec (mamba venv).
4b. THROUGHPUT gate (rank 320) -- MEASURED 2026-07-05, found a BLOCKER.
   The compiled one-step probe (new 57.4M spec, seq256, AdamW+manual CE
   approximation) on the 16 GB card:
     mb 48 -> 60,159 tok/s @ 10.70 GB
     mb 64 -> 34,457 tok/s @ 14.64 GB (fills VRAM but throughput COLLAPSES
              -- memory pressure at the 16 GB edge)
     mb 96 -> OOM ; mb 256 (the SPEC value) -> OOM by a wide margin.
   The spec's micro_batch=256 was carried from the old dim320 model; the
   bigger model fills VRAM at ~mb48-64, so LAUNCH WOULD CRASH as-is.
   micro_batch (and the accum/effective-batch plan) MUST be re-fit before
   launch. Sweet spot so far: mb48 (fast, comfortable 10.7 GB). Caveat:
   the real runner uses sf_normuon (x/z state = more memory) + Liger fused
   loss (less head activation), so re-confirm with the real runner. rank
   320 head cost is real but not the dominant term here -- depth+width+ffn
   is. Not a reason to drop rank yet.
5. Sampler coverage (every window once) + language balance (~50/50).
6. Naming gate, layering test, import-linter, spec mirror tests green.

## Launch decision

No A/B or iso-token comparison against the old 720M base -- it is
discarded; the new base is the single forward line (bigger active
capacity, balanced FFN, cleaner hybrid). Once the correctness gates below
are green, the USER launches the full 20B run directly. A basic training-
health sanity (loss descending, no NaN over the first few hundred steps)
is part of the build gate, not a comparison.

## Sequencing

W1 (differential) and W3 (sampler) are independent -> in parallel. W2
(full-active) + W4 (spec) gate the build. Order: W1 + W3 -> W2 -> W4 ->
run all correctness gates -> USER launches the full 20B run. The agent
never starts/stops training.

## Decided

- lr = 0.01 (reasonable estimate, no base comparison). Optional cheap
  0.01-vs-0.007 check on the new arch -- USER's call.
- factorized_emb_rank = 320 -> 57,364,307 truly all-active (both twins
  dropped). Alternative: rank 256 -> 55,664,467 if a leaner base is
  preferred. Both are zero-dead-twin and in the 50-60M band.
