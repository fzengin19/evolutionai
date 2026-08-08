# Optimizer A/B on real data -- pre-registration

- **Topic:** optimizer / process-knob A/B
- **Date registered:** 2026-06-28 (BEFORE any arm was run -- pre-registration)
- **Question:** which optimizer trains the base model best on real data --
  the stock NorMuon baseline, schedule-free NorMuon (prior-art challenger),
  or the embedding-aware policy (this project's original challenger)?

## Arms (all share the SAME net init, data order, and step budget)
- **baseline:** stock NorMuon (project default).
- **arm_a (SF-NorMuon):** schedule-free NorMuon (`sf_normuon.py`). Prior-art
  challenger -- drops the LR schedule via iterate averaging.
- **arm_b (embedding-aware):** `embedding_aware_normuon.py` with the `scaled`
  (or `adam_route`) embedding policy. ORIGINAL challenger -- treats the
  embedding (sparse, ~half the params) differently from orthogonalized hidden
  matrices. (Per-matrix autonomy was already NO-GO; layer-type is the live axis.)

## Data
- Train: `_archive/data/tokenized/data.bin` (10B tokens, max id 25641 < vocab
  26112 -- fits). Read-only via `MemmapCorpus`; the absolute token meaning is
  irrelevant because every arm sees the SAME data (a relative comparison).
- Val: `_archive/data/tokenized/dev.bin` (5M tokens).

## Method (CRN-paired, real training)
- Common Random Numbers: identical net init + identical per-step batch order
  across the two arms of each pair (the load-bearing variance reducer; the
  per-step paired loss delta `loss_baseline_i - loss_arm_i` is the unit).
- Each arm's LR is set by a short swept-LR baseline (not hand-tuned), then the
  paired comparison runs at each arm's best LR.
- Two pairwise comparisons: (arm_a vs baseline) and (arm_b vs baseline).
- Statistic: `paired_bootstrap_ci` over the per-step delta array
  (`experiments/ab_harness/statistics.py`).

## Decision rule (fixed in advance)
- An arm WINS only if its paired-bootstrap CI on the val-loss delta excludes 0
  in its favour AND the mean delta exceeds the material margin (the
  function-preserving CRN noise floor is ~5e-5; require a margin clearly above
  it). Holm correction across the two pairwise tests (family-wise control).
- Otherwise the verdict is NO-DIFFERENCE -> keep the simpler baseline.
- Short-horizon signal is anti-predictive (EXP-003 fence): the step budget must
  be large enough that the CI is conclusive, not a few-hundred-step probe.
  Start at a moderate K and EXTEND if the CI straddles 0 rather than declaring.

## What would falsify a "win"
- If the winning arm's advantage vanishes when the step budget is doubled, it
  was a short-horizon artifact -> NO-GO (record it, do not promote).

## Status
- PENDING run. Runner trains the arms on the real archive corpus (the existing
  lr_fusion harness uses synthetic data and must be driven against MemmapCorpus
  for a trustworthy result). Result + verdict -> findings.md after the run.
