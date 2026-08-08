# Capability eval ladder -- comprehensive plan (2026-07-05)

> **UPDATE (2026-07-05, post-review).** The perplexity backbone (A1) was
> DROPPED after landing: perplexity is already on the dashboard as the
> train/val PPL KPIs (ppl = e^loss), so a separate per-language perplexity
> panel was near-redundant and was removed. The ladder now leads with the
> ACCURACY axes -- the genuinely different-angle tests -- instead. First two
> landed as data-only minimal-pair sets with length-normalized scoring:
> `makulluk_tr` (semantic plausibility, axis=semantic) and `dunya_bilgisi_tr`
> (world knowledge / causality, axis=knowledge). Measured on ckpt step 14920:
> makulluk 67.9% (clearly above the 0.5 chance line -> resolving), dunya 54.2%
> (near chance -> the harder axis is still dormant, shown honestly). Both render
> on the Capability chart with a 0.5 chance line. Sections below are the
> original plan; treat A1/perplexity as superseded.

**Goal.** While the model trains, at EVERY checkpoint save, see LIVE across
several capability axes "where, and how much, has it started to learn"; and
if something goes wrong (an axis drops, a slice blows up, loss goes to NaN)
notice it immediately. This is a **diagnostic panel, NOT a gate** -- the stop
decision stays with the val-loss saturation rule.

**Principle (load-bearing).** At 57M / 20B a test must be able to RESOLVE at
this scale. A flat line on an axis can mean two different things:
(a) "the test cannot resolve at this scale yet" or (b) "the model genuinely
is not learning / is regressing". CONFLATING these is, under this project's
core principle, the most dangerous error: mistaking (a) for (b) and
concluding "growth does not work". So the ladder's mandatory design rule:
**every test shows its own chance baseline and a "at what scale is it
expected to resolve" tag on the panel.** A dormant test's flat line then
reads correctly -- the test is silent, not the model.

That is exactly why we build this infrastructure NOW: to catch the FIRST
flicker of learning on a hard axis the moment it appears, and to distinguish
"not resolving yet" from "starting to regress".

---

## 1. Current state

- Trigger: when a periodic checkpoint lands, the runner FIREs a detached CPU
  process running `scripts/eval_probes.py`. The training step loop is
  untouched; the eval is a by-product of saving. The single-writer invariant
  holds (the eval writes its own `eval_events.jsonl`).
- One primitive: **the total log-probability the model assigns to a token
  sequence** (deterministic, no sampling -- the right signal for a small,
  early model).
- Two tests are wired, ALL on a single axis (**grammaticality**):
  - minimal pairs (good > bad): BLiMP 1340 EN, TurBLiMP 800 TR, grammar_tr
    30 TR.
  - cloze (correct completion ranked #1): grammar_tr 12 TR.
- The frontend `EVAL_DATASETS` is locked to three fixed sets and a single
  metric (`minimal_pairs_acc` OVERALL).

**What is missing:** any axis OTHER than grammaticality; a chance-baseline
display; a fluency/calibration curve; length-bias-safe scoring.

---

## 2. The capability ladder (axis table)

Each row: axis, metric, chance baseline, at what scale it resolves, and
whether it is code or data. "Resolves" = the scale at which the test is
expected to start clearing chance.

| # | Axis | Metric | Chance | Resolves | Add via |
|---|------|--------|--------|----------|---------|
| A1 | **Domain-sliced fluency** (TR / EN; morphology-heavy TR later) | nats/token (perplexity) | none (always moves) | **NOW** | small runner + data |
| A2 | Overall dev fluency | nats/token | none | NOW | derive from val loss |
| B1 | TR grammaticality (grammar_tr + TurBLiMP) | good>bad acc | 0.50 | NOW | wired |
| B2 | EN grammaticality (BLiMP) | good>bad acc | 0.50 | partly | wired |
| B3 | TR lexical prediction (cloze) | top-1 acc | 1/n | NOW | wired |
| C1 | **Easy semantic plausibility** (absurd vs sensible, NOT adversarial) | acc (length-norm) | 0.50 | early-mid | data |
| C2 | **Collocation** ("aci kahve" > "aci muzik") | acc | 0.50 | early-mid | data |
| D1 | **Next-sentence coherence** (on-topic vs off-topic) | acc (length-norm) | 0.50 | mid | data |
| E1 | Coreference / Winograd-TR | acc (length-norm) | 0.50 | large (DORMANT) | data |
| E2 | Factual / world-knowledge cloze | top-1 acc | 1/n | large (DORMANT) | data |
| E3 | Adversarial plausibility (HellaSwag-TR) | acc (length-norm) | 0.25 | large (DORMANT) | data |

**Note:** E1-E3 will most likely sit at chance now. The infrastructure is
still BUILT and shown on the panel at the chance floor with a "dormant" tag,
so the flat line reads "test silent, not model failing". That is how we
catch the first flicker.

---

## 3. Architecture

Invariants: the eval stays offline/detached (leaves the GPU to training); the
single-writer invariant holds; the step loop is NOT touched; the naming gate
stays clean (new test sets are DATA, not code). Nothing is added under
`evolutionai/`; this is a script + data + serving job.

### 3.1 Scorer -- length-normalized mode (mandatory fix)
The current code compares raw TOTAL log-prob; correct for equal-length pairs,
but for C/D/E sets candidates can differ in length, so raw total measures
LENGTH, not capability. Add an explicit `length_normalized` scoring path to
the scorer (total / number-of-predicted-tokens). Each test declares in its
manifest which scoring it uses. No bolting-on later -- design it in.
(Note: the perplexity metric IS already a per-token mean, so P1 does not need
this; it is required for the P2 variable-length sets.)

### 3.2 Manifest-driven test registry (data-driven)
`data/eval_probes/manifest.json` -- per test set metadata:
```
{ "name": "plausibility_tr", "axis": "semantic", "task": "minimal_pairs",
  "scoring": "length_norm", "chance": 0.5, "resolves": "early",
  "lang": "tr", "path": "data/eval_minimal_pairs/plausibility_tr.json" }
```
- `task` in {minimal_pairs, cloze, perplexity_slice}. The runner applies one
  of these three primitives; adding a set = a manifest row + a JSON.
- `chance` and `resolves` flow to the panel (chance line + dormant tag).
- The registry is DATA, so the naming gate never sees it.
- **One discovery source:** to avoid double-counting, the manifest is the
  single source of truth OR the manifest and the existing `*.json` globs stay
  strictly disjoint. (P1 keeps the perplexity path disjoint from the existing
  minimal-pair glob; the full manifest migration is the LAST P-step and is
  verified against the on-disk `eval_events.jsonl` before the hardcoded
  frontend list is removed.)

### 3.3 Perplexity-slice runner (the one new metric type)
`data/eval_perplexity/<slice>.bin` -- small FIXED held-out token slices
(TR, EN; a morphology-heavy TR slice can be added later). The runner windows
each slice into non-overlapping `seq_len` chunks (identical every checkpoint
-> comparable across saves), does a batched forward, and reports mean
nats/token. No chance floor, clean monotone curve at any scale -- the ladder's
BACKBONE signal. Slices are carved from `dev.bin` (held out from training;
train reads `data.bin`), so there is no leakage.

### 3.4 Event schema (backward-compatible)
New rows are appended to `eval_events.jsonl`; the existing row format is NOT
changed (the running eval keeps working). New rows carry `axis`, `chance`,
`resolves` (and later `scoring`); pre-existing grammar rows omit them and the
panel reads them null-safe. The `metric` field also covers `nats_per_token`.

### 3.5 Frontend -- "capability ladder" panel
- The fixed `EVAL_DATASETS` list is eventually REMOVED; the panel discovers
  axes from the eval events (or the manifest) itself. **This migration is
  sequenced LAST and additively** -- the new perplexity/ladder panels land
  ALONGSIDE the existing grammar chart first, and the hardcoded list is only
  removed after auto-discovery is verified against the real on-disk events.
- Per axis, a small-multiple curve: score vs its **chance line** (dashed);
  dormant tests faint + a "dormant" badge.
- A separate **perplexity panel**: nats/token per slice over tokens
  (down = better), TR vs EN side by side -> "where is it fluent" at a glance.
- If an axis DROPS below chance or perplexity RISES, a visual warning (red) --
  the "something is going wrong" signal.
- Old (pre-change) eval rows render null-safe.

---

## 4. Phased implementation

**P1 -- Backbone (first; the guaranteed signal). [status: landing]**
- Perplexity-slice runner + held-out TR/EN slices carved from `dev.bin`.
- Event-schema fields `axis/chance/resolves`.
- Frontend: a perplexity panel added ADDITIVELY (the existing grammar chart
  and `EVAL_DATASETS` are untouched).
- (Length-norm scorer + manifest are deferred to P2, where the variable-
  length sets that need them live.)
- Gate: naming 0, architecture green, existing eval behaviour unchanged, the
  running training's next save fills the new panel.

**P2 -- Easy accuracy axes (resolve early).**
- Length-normalized scorer path + test.
- Manifest registry; move the existing sets onto it (behaviour identical).
- C1 plausibility_tr, C2 collocation_tr, D1 coherence_tr sets (a few hundred
  items each, length-normalized). All DATA -- near-zero code.
- Each set is checked on the first save round for whether it ACTUALLY clears
  chance; if not, it stays with a "dormant" tag, not deleted.

**P3 -- Dormant reasoning axes (infra ready, silent now).**
- E1 Winograd-TR, E2 factual cloze, E3 HellaSwag-TR. DATA-only.
- Shown on the panel at the chance floor as dormant; watched for the first
  flicker.
- Data quality is the real cost: before hand-authoring TR contrast data, check
  existing TR sources (XNLI-tr, TR NLI/coref, any TR commonsense sets).

**P4 -- Polish + frontend migration.**
- Per-axis "first-above-chance step" marker (when learning began).
- Regression-warning thresholds; measure per-save CPU time (confirm it fits
  the ~30-min checkpoint gap).
- Migrate the frontend to manifest/event auto-discovery LAST, verified against
  on-disk events, then remove the hardcoded `EVAL_DATASETS`.

---

## 5. Guardrails / explicit NON-goals

- **Not a gate.** No capability metric stops or steers training; saturation is
  val-loss only. The ladder is purely observational.
- **No sampling.** Free-form generation is noisy on a small model; every test
  reduces to deterministic log-prob ranking.
- **Do not touch the engine.** The eval is a detached script; the step loop
  and wiring do not change. A new set = data + a manifest row.
- **CPU budget.** Sets stay small (a few hundred); the whole detached CPU eval
  must fit the ~30-min checkpoint gap -- measured in P4.
- **No leakage.** Perplexity slices and all test data are fixed held-out files
  carved from `dev.bin` (never `data.bin`).
- **Chance baseline mandatory.** No accuracy axis goes on the panel without a
  chance line -- a bare accuracy number reads wrong.
- **Naming gate.** Test sets and slices are DATA; code symbols carry no banned
  token (no version suffix, no forbidden single-line prefix, etc.).

---

## 6. Effect on the running training

These changes do NOT touch process lifecycle. The runner freshly spawns
`eval_probes.py` at every save; therefore the moment the P1 code is on disk,
the NEXT save automatically fills the new panels -- with no server or training
restart. The server and the training processes are not touched.
