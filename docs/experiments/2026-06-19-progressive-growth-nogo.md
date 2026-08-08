# Progressive (dim-grow) training -- NO-GO

- **Date:** 2026-06-19
- **Hypothesis:** plateau-triggered planned dim-growth exploits data to the end
  and saves compute versus training big from scratch.
- **Expected:** the growth arm beats a fixed baseline at equal compute.
- **Result:** -39%. Dim-growth saved no compute (scaling-crossover: the small
  phase is representation-weak). Root cause shared with mutation: embedding
  dominance at 14M params / 26k vocab.
- **Verdict:** NO-GO (second independent no-go on this axis).
- **Refs:** memory `project_progressive_growth_direction`.
