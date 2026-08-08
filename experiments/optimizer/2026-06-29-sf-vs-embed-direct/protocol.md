# Direct optimizer A/B: SF-NorMuon vs EmbeddingAware -- pre-registration

- **Topic:** optimizer / process-knob A/B (head-to-head)
- **Date registered:** 2026-06-29 (BEFORE the conclusive run -- pre-registration)
- **Lineage:** follows up the open thread from
  `../2026-06-28-optimizer-ab/findings.md`, which promoted EmbeddingAware
  (adam_route) over the NorMuon baseline and DEFERRED SF-NorMuon as a
  "long-horizon candidate -- revisit". sf_normuon is now safe to run in
  the growth path (the optimizer-aware probe fix,
  `docs/plans/2026-06-29-optimizer-aware-probe-plan.md`), so this is the
  Phase-4 head-to-head the plan calls for.

## Question
Does SF-NorMuon (constant eta, NO LR schedule) BEAT the promoted default
EmbeddingAware (adam_route) -- head-to-head, not transitively through the
NorMuon baseline -- at a horizon long enough to be conclusive?

## Arms (share net init, data order, step budget -- CRN)
- **challenger:** SF-NorMuon (`sf_normuon.py`). Schedule-free: drops the
  warmup/plateau/decay schedule via equal-weight iterate averaging
  (X = sum Z_i / t). The user's motivation is removing the hand-tuned LR
  schedule; this tests whether that costs or helps quality.
- **baseline-to-beat:** EmbeddingAware (`adam_route`), the current
  campaign default. Routes the (huge, tied) embedding to AdamW; hidden
  matrices stay on the NorMuon Newton-Schulz path.

Each arm's LR is set by a per-arm swept-LR pre-pass (not hand-tuned); the
paired comparison runs at each arm's own best LR. SF uses the
eval-point/train-point dance (its required caller signature).

## Data
- Train `_archive/data/tokenized/data.bin`, val `dev.bin` (read-only;
  every arm sees the SAME draws, so the comparison is relative -- the
  absolute token meaning is irrelevant; no archive numbers are imported).
- fp32 by design (a paired loss-delta wants fp32 + CRN bit-exactness;
  MATH SDPA backend for determinism). This is the A/B runner's intentional
  override, NOT the production bf16 path.

## Method (CRN-paired)
- `torch.manual_seed(seed)` before each arm's net build (byte-equal init);
  one `numpy.random.Generator(seed)` drives both arms' draws (byte-equal
  batches every step). Deterministic algorithms + cuDNN forced.
- Statistic: `paired_bootstrap_ci` over the per-step val-loss delta array
  `delta_i = val_EmbeddingAware_i - val_SFNorMuon_i` (positive => SF lower
  loss => SF wins). Runner: `../2026-06-28-optimizer-ab/code/run_optimizer_ab.py --mode direct`.

## Decision rule (fixed in advance)
- **SF is PROMOTED only if** its paired-bootstrap CI on the val-loss delta
  excludes 0 in SF's favour AND |mean delta| > material margin 5e-5 (well
  above the ~5e-5 CRN noise floor). Single comparison => alpha 0.05.
- Otherwise NO-DIFFERENCE / SF-behind => **KEEP EmbeddingAware** (the
  already-promoted, simpler default). SF is NOT assumed superior; the
  "kill the schedule" motivation does not pre-decide the verdict.

## EXP-003 falsification fence (anti short-horizon artifact)
- Conclusive budgets: K = 800 then 2K = 1600 paired steps (the fence
  pair; these are the established conclusive horizons of the 2026-06-28
  run, so the direct result is comparable). If the CI straddles 0 at
  1600, EXTEND (do not declare).
- The live hypothesis: SF's deficit shrank monotonically vs the NorMuon
  baseline with horizon (-0.92 -> -0.45 -> -0.22 @ 300/800/1600), so a
  long-horizon crossover vs EmbeddingAware is what is being tested. A
  "promote SF" verdict must HOLD (or improve) from 800 to 1600, not
  appear only at one budget. If SF is still behind at 1600 but the gap is
  closing monotonically, the honest verdict is KEEP embedding-aware +
  record SF as a longer-horizon candidate (do NOT over-claim a crossover
  that was not reached).

## What would falsify a "promote SF"
- The advantage vanishing (or flipping) when the budget is doubled.

## Status
- PENDING conclusive run. Pre-check (few steps) first to confirm the
  direct pairing wires + both arms are non-degenerate (deltas != 0, best
  LR interior). Result + verdict -> findings.md after the run.
