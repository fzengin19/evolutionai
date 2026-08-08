# Signal-driven growth / tournament selection -- NO-GO

- **Date:** 2026-06-18..19
- **Hypothesis:** a cheap training-signal probe predicts which mutation will
  help, enabling signal-driven capacity allocation.
- **Expected:** the probe signal positively correlates with the end outcome.
- **Result:** the signal was anti-predictive (Spearman +0.39 in the wrong
  direction); no growth beat the no-op; warm momentum was counter-productive at
  14M scale.
- **Verdict:** NO-GO. Tournament/search abandoned; short-horizon signal is
  unreliable for ranking. This fence governs all campaign A/B arm lengths.
  Methodology gain: function-preserving paired-CRN stderr ~5e-5.
- **Refs:** memory `project_tournament_noise_floor_2026_06_18`.
