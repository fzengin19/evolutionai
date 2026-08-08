# Background work while the base trains -- research notes + sequenced plan (2026-07-05)

Status: research synthesis + work plan. SNAPSHOT -- the live-run numbers
below are a point-in-time reading and keep moving (e.g. ~step 8500 / ~2.8B
tokens when first written; ~step 9900 / ~3.2B a little later). What matters
is the regime (early: ~70-80 tokens/param of a 500 tokens/param target),
not the exact step. All work below is GPU-free (data, telemetry, design,
research) so it never disturbs the live run. Eval/telemetry jobs run on CPU
with the GPU masked off.

Repo reality (do NOT rebuild these): a serving layer ALREADY exists --
evolutionai/serving/app.py + broadcaster.py (offset-based telemetry.jsonl
reader/follower, REST backfill + WebSocket live-follow) + static/ (live
charts) + scripts/serve.py. And scripts/train_base.py ALREADY emits
structured, machine-readable telemetry to an append-only telemetry.jsonl:
step events (step, loss, steps_per_sec, vram_reserved_gb, consumed_tokens,
elapsed_s), val events (step, val_loss + saturation report), checkpoint,
grad, done, and stop-sentinel events. That file is append-only and is NOT
rotated -- so training-metric HISTORY is already retained. Step 1 EXTENDS
this backbone; it does not replace it.

This document (a) records the research findings across three axes, (b)
locks the corrected data philosophy, and (c) lays out a sequenced,
priority-ordered work plan.

---

## 0. Load-bearing correction: our DATA philosophy (read first)

The literature scan surfaced the Phi "Textbooks Are All You Need" line
(ultra-clean, synthetic, textbook-grade data for small models). **We
reject that direction for this project.** Reasons, and the standing rule:

- The goal is NOT a sanitized, "children's-book-writer" model. This model
  is the evolving BRAIN of a continuously-growing architecture. It must
  learn from real-world text WITH its natural imperfections, because the
  growth paradigm is meant to evolve from messiness and from the model's
  own mistakes. A model raised on purified prose would never fit that role.
- Our corpus is the right distribution already: general, real-world text,
  denoised of EXTREME noise only -- NOT purified to textbook grade.
- Runway is in the SAME distribution, not a cleaner one. We have compiled
  and used ~20B tokens so far; ~180B more tokens are available in the same
  source datasets. "More data" therefore means COMPILE MORE OF THE SAME
  general distribution -- never swap to a narrower/cleaner one.
- Implication for priorities: the top data lever is not "make it cleaner"
  but "extend our own general corpus" plus better telemetry to steer. So
  the data-curation item is DEMOTED and reframed (see plan), and the
  comprehensive eval + logging pipeline is PROMOTED to first.

Save this as the data-philosophy anchor for every future recommendation.

---

## 1. Findings by axis

### Axis A -- base techniques that also transfer to grown blocks

The user's intuition holds: a technique baked into the base is inherited by
every block grown on top, so base quality compounds. Ranked by fit:

1. **muP / maximal update parametrization (muTransfer).** An init + per-layer
   learning-rate scheme that keeps per-layer update magnitudes stable as
   width (and, with depth extensions, depth) scales. Documented transfer of
   tuned hyperparameters from a 40M model up to 2.7B with lower loss. Our
   base is 40M. This is the single strongest structural match to the
   grow-small-then-scale thesis: tune once on the base, carry the settings
   into grown models with confidence. Refs: Tensor Programs V (muTransfer,
   arXiv 2203.03466 -- the primary small-to-large HP-transfer result);
   microsoft/mup; u-muP (unit-scaled, arXiv 2407.17465); Cerebras muP
   tutorial.
2. **Param-cheap architecture upgrades** that every block inherits: logit
   soft-capping (Gemma2), z-loss (softmax-denominator regularizer for
   stability), attention scaling, better init. Each is a small change with
   a permanent, compounding payoff. Validate as paired A/Bs under the
   experiments/ lane, not in the engine.
3. **Data: extend our own general corpus** (20B -> up to ~200B available),
   per the philosophy above. Reframed as "compile more of the same," not
   "make it cleaner." Pure CPU/pipeline work.

Deliberately NOT adopted: Phi-style synthetic textbook data (see section 0).

### Axis B -- brain-inspired organs (neocortex + attachable parts)

The vision -- treat the 40M model as neocortex and attach other useful
brain organs -- is a live research line. Each organ maps to a concrete
mechanism and a candidate Lego block:

- **Hippocampus = fast episodic memory.** Titans (arXiv 2501.00663):
  a neural long-term memory module that learns at test time via a
  "surprise" signal, with three integration modes (memory-as-context,
  memory-as-gate, memory-as-layer). Also Modern Hopfield networks.
  Crucially, Complementary Learning Systems theory (fast hippocampus +
  slow neocortex) is the exact theoretical charter of frozen-base growth:
  our frozen base = slow cortex, the plastic new block = fast hippocampus.
  Refs: arXiv 2501.00663 (Titans); arXiv 2507.11393 (a 2025 CLS network
  model); arXiv 2603.01761 (modular memory for continual learning).
  -> strongest first-organ candidate.
- **Thalamus = gating / routing.** Shared Global Workspace (Goyal, Bengio
  et al., ICLR 2022, arXiv 2103.01197): specialist modules communicate
  through a bandwidth-limited shared channel and compete for access. This
  is the central bus that lets Lego blocks coordinate. Also MoE routers.
- **Neuromodulation (dopamine / acetylcholine) = context-dependent gain
  and plasticity.** Three-factor learning rules; neuromodulatory gating of
  attention. Maps to WHEN and HOW MUCH each block fires -- a natural
  control signal for the growth controller.
- **Predictive coding = a prediction-error hierarchy.** A
  biologically-plausible alternative view of credit assignment; could
  reshape how frozen and plastic parts exchange signal at their boundary.
  Ref: arXiv 2308.07870.
- **Ready-made blueprint:** "Miniature Brain Transformer" (arXiv 2603.07217)
  already assembles thalamic gating + hippocampal memory + amygdaloid
  salience + prefrontal working memory in one model. This is the vision on
  paper; read it first before designing our own organ set.

### Axis C -- cross-domain / cross-sector pattern inspiration

Structurally-similar problems in other fields and the transfer to ours
(for growth AND for other problems we hit):

- **Developmental biology / morphogenesis -> Neural Cellular Automata**
  (Growing NCA, distill.pub 2020; Petri Dish NCA, Sakana). Grow and
  REGENERATE a target from local rules. Inspiration for growth that is
  local, self-organizing, and function-preserving; and for robustness /
  regeneration.
- **Civil engineering -- retrofitting an occupied building.** Add capacity
  to a live system without collapse; the foundation's quality caps how many
  floors you can stack -> base quality GATES growth; the integration ramp
  is the temporary shoring during renovation.
- **Materials science -- composites / functionally-graded materials /
  crack-arresting interfaces.** The frozen<->plastic boundary is a material
  interface; grade it so gradient and signal flow without a stress
  concentration -> the integration problem.
- **Manufacturing -- modular product platforms** (shared automotive
  platforms), interface standardization -> the Lego docking-port contract
  (DockingGate already exists).
- **Distributed systems -- blue-green deploy, append-only log,** immutable
  infrastructure -> frozen base + new block is blue-green; a bad block can
  be rolled back.
- **Compilers -- incremental / staged compilation, hot-swap** -> grow
  without a full retrain (the compile-recompile pain on resume is literally
  this problem).
- **Ecology -- exaptation** -> repurpose a block trained for one function to
  serve another.

Growth-method literature (needed later; tells us which base properties
matter now): Stacking Your Transformers / Gstack (up to ~54.6% pretraining
speedup, arXiv 2405.15319); LiGO (arXiv 2303.00980); Growing Transformers
on a Frozen Substrate (arXiv 2507.07129, our exact paradigm); Mitigating
Catastrophic Forgetting through Model Growth (arXiv 2509.01213).

---

## 2. Sequenced work plan (priority order)

Ordered so each step de-risks or measures the next. Everything here is
GPU-free and safe to run beside the live base run.

### Step 1 (NOW) -- comprehensive, permanent eval + logging pipeline

This is the top priority: a system that logs EVERYTHING, step by step, and
retains it so trajectories survive checkpoint rotation (ckpt_keep=2 deletes
old checkpoints, so today we lose history).

**Design stance (avoid rebuilding what exists):** training telemetry
already exists -- the engine emits telemetry.jsonl with per-step loss, val
loss at eval_every, grad_rms_per_block, tokens. The pipeline is a READ-SIDE
CONSUMER of those logs plus the CPU eval scripts; it must NOT modify
TrainLoop (respects the single-owner step-loop rule and the
don't-disturb-the-live-run constraint). The genuinely new value is three
things: (a) retention past ckpt_keep=2 rotation, (b) a capability-eval log,
(c) a report generator.

STATUS (implemented 2026-07-05): the auto-trigger is DONE and is NOT a
standing daemon (an early watcher-daemon prototype was rejected as
wasteful). Instead, the trainer's periodic-checkpoint hook
(train_base.py ``on_saved``) FIRES a detached CPU eval on the checkpoint it
just wrote and moves on -- fire-and-forget, GPU masked in the child, child
writes only eval_events.jsonl. So the eval is a by-product of saving: no
manual runs, no separate process, no step-loop change. scripts/eval_probes.py
gained ``--jsonl-out`` (schema below) plus a batched generic minimal-pair
runner and an ``--extra-dir`` scan. BLiMP + TurBLiMP are now VENDORED offline
under data/eval_minimal_pairs/ (blimp.json 1340 pairs, turblimp.json 800
pairs, deterministic first-N sample; scripts/vendor_eval_data.py did the
one-time download). One eval process scores all three sets (grammar_tr +
BLiMP + TurBLiMP) in ~22s on CPU, so the hook logs every metric per
checkpoint. Activating the hook needs ONE trainer restart (resume is
byte-exact). STILL OPEN: the report generator (telemetry.jsonl +
eval_events.jsonl -> static HTML).

**Offline / reproducible requirement (build-blocker):** the current
scratchpad eval scripts download BLiMP/TurBLiMP from GitHub/HF on every run
-- that is the exact network-bound "looked broken" failure seen earlier. A
PERMANENT pipeline cannot be network-dependent. Before promoting them:
vendor the eval sets into data/ (mirroring data/eval_probes/grammar_tr.json)
and move the scripts into scripts/ (mirroring scripts/eval_probes.py). The
pipeline must run fully offline and reproducibly.

What is ALREADY retained vs what is genuinely missing:

- Training metrics are ALREADY persisted (append-only telemetry.jsonl, not
  rotated). Step 1 does not re-log these; it CONSUMES them.
- The genuinely missing piece is the CAPABILITY eval: today it is only run
  ad hoc and prints human text -- it is never written to disk. And because
  checkpoints rotate (ckpt_keep=2), a capability score that is not logged AT
  THE MOMENT it is computed can never be recomputed later (the checkpoint is
  gone). So capability eval MUST be logged when computed.

Scope:

- **Machine-readable capability-eval log.** Add a JSON mode to
  scripts/eval_probes.py (and the vendored BLiMP/TurBLiMP scripts):
  ``--jsonl-out runs/base/main/eval_events.jsonl``. One event per
  (checkpoint, dataset, category) carrying: step, consumed_tokens,
  checkpoint, dataset, category, metric, score, n. Human text stays as an
  optional pretty-print; the JSONL is the source of truth.
- **Single-writer invariant (architectural, not cosmetic).** The runner is
  the ONLY writer of telemetry.jsonl (broadcaster.py contract). The eval is
  a SEPARATE offline CPU process on a checkpoint, so it must write its OWN
  file (eval_events.jsonl) -- never into telemetry.jsonl. This is required,
  not merely convenient.
- **Vendored data.** All eval sets vendored into data/ (mirroring
  data/eval_probes/grammar_tr.json) as a SEPARATE data commit; no network at
  eval time. Per-category breakdowns kept so stuck phenomena (long-distance
  person agreement; the ellipsis anomaly at ~8%) stay trackable.
- **Report generator = pure read-side tool.** Reads telemetry.jsonl +
  eval_events.jsonl and renders a static local HTML report (trajectory plots
  + latest table). Generating the file and OPENING it are separate steps:
  produce the HTML always; xdg-open only on request (a GUI open can break in
  a headless/remote shell). Local-only; no remote publishing.
- **Language split.** Code, logs, error messages, and the JSONL schema stay
  English (master-plan rule). Turkish operator text is allowed only in the
  UI / report presentation layer.
- **Data telemetry (define before trusting).** Shard / round, seq_len, token
  distribution. A metric like "duplication rate" is only included once it is
  precisely defined in the corpus pipeline -- otherwise it is a
  nice-looking number nobody trusts; drop it until defined.
- **Constraint:** eval jobs run on CPU with the GPU masked, on the newest
  on-disk checkpoint; they must never contend with the live run.

Optional later polish (not part of the first cut): extend the existing
serving dashboard (static/app.js via broadcaster) to also plot the
eval_events trajectory, so live training + capability curves share one view.

Outcome: from here on, every experiment and every checkpoint is measured
the same way, and progress is a curve we can actually read.

### Step 2 -- muP design + coordinate-check plan

Design how muP fits our hybrid (attention + mamba2) base and factorized
embedding. Produce: the per-tensor init/lr multiplier map, a
coordinate-check protocol (short runs at 2-3 widths to confirm stable
activation scales), and a hyperparameter-transfer test plan. This is the
highest-leverage structural investment for the grow-and-scale thesis. Code
+ short checks only; no long GPU run required to validate.

### Step 3 -- param-cheap base upgrades as A/Bs

z-loss, logit soft-capping, init/scaling tweaks. Each as a pre-registered
paired A/B in experiments/ (CRN + paired CI), train-to-plateau then fork.
Winners are promoted into the base spec deliberately. Every grown block
inherits the winners.

### Step 4 -- extend the general corpus (20B -> more)

Compile more of the SAME general, extreme-noise-cleaned distribution toward
the ~180B additional tokens available. Pipeline / data work; no direction
change (per section 0).

### Step 5 -- brain-organ + cross-domain design docs (research, not build)

Write design docs, building on
docs/experiments/brain_inspired_growth_principles.md: (a) hippocampus
organ (Titans + CLS charter) as the first candidate Lego; (b) cross-domain
integration principles (composite interface, retrofitting, blue-green) for
the frozen<->plastic boundary. These feed the growth METHOD when the base
is saturated.

### Step 6 (LATER, when the base saturates) -- growth-method experiments

Only once the base is full. Frozen-base half-frozen backward (targeted
~6x RAM + compute savings that grow with base depth), growth-operator A/Bs
(stacking vs duplication vs organ-attach), integration/ramp studies. Out of
scope for now by the user's own call: the base has a long way to go.

---

## 3. One-line summary

Base quality compounds into every grown block, so invest now in what is
GPU-free and permanent: FIRST a comprehensive eval + logging pipeline that
retains every step and every capability score, THEN muP, THEN cheap base
upgrades and corpus extension, with brain-organ and cross-domain design as
parallel research. Data stays general and real-world (extreme-noise-cleaned,
not textbook-purified): this model is a brain that must evolve from real
messiness and its own errors, not a sanitized prose generator.
