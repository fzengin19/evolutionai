# Experiments Lane (plan §3.9-A)

Every A/B, bake-off, validation, or quick experiment lives here, outside
the `evolutionai/` package. This folder is **permanently tracked in git**
(do NOT add to .gitignore) — the folder and its `findings.md` files form
the audit trail for research decisions.

## Layout

```
experiments/
└── <topic>/
    └── <YYYY-MM-DD>-<slug>/
        ├── protocol.md       # what, why, predicted outcome
        ├── code/             # experiment-specific code (self-contained)
        ├── results/          # JSON / PNG / logs
        └── findings.md       # decision log: hypothesis, outcome, lesson
```

## One-way import rule (mechanical, plan §3.9-A)

- `experiments/` MAY import from `evolutionai/`.
- `evolutionai/` MUST NEVER import from `experiments/` (enforced by
  `import-linter` contract `experiments_forbidden`).

## Promotion to main package

When an experiment's idea proves useful, **deliberately promote** it
into `evolutionai/` as a real impl — the experiment folder stays here
forever as the audit record. Promotion is never accidental; it is a
conscious commit.

## Monkey-patching

Monkeys-patching `evolutionai/` symbols from an experiment is FORBIDDEN
(plan §3.9-A); write a subclass if you must vary behaviour.

## Naming

Folder names must avoid banned words (`inline`, `smoke`, `full_cold`,
`full_warm`, `V0`–`V3`, `final`, `v2`). See `scripts/check_naming.py`.
## Index (records with live code)

| Date | Experiment | Verdict |
|------|------------|---------|
| 2026-06-27 | optimizer / schedule-free NorMuon (Arm A) | MECHANICAL-DONE |
| 2026-06-27 | optimizer / embedding-aware LR (Arm B) | MECHANICAL-DONE |
| 2026-06-27 | lr_fusion / per-matrix LR scale | NO-GO |
| 2026-07-28 | dual_objective / repetition resilience (AR + masked diffusion) | WEAK-GO -- archived, not promoted |

Code-less records (past NO-GOs, shipped GOs) live in `docs/experiments/`.
The `ab_harness/` and `lr_fusion/` Python packages are shared A/B machinery
(import-tracked), not single experiments.
