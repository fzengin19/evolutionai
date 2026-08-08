# Width (FFN) growth at 33M -- NO-GO

- **Date:** 2026-06-20
- **Hypothesis:** small FFN-width growth at a plateau adds usable capacity, and
  effective-rank predicts where to grow.
- **Expected:** the width-grow arm beats baseline; effective-rank correlates.
- **Result:** no gain; effective-rank was non-predictive. The "plateau" was an
  LR artifact -- lowering LR improved loss by 0.043 -- so the model was not
  capacity-bound. Growth was premature.
- **Verdict:** NO-GO. Width is a weak growth operator. "Plateau != saturation"
  is a standing trap: gate any growth behind an LR-decay probe.
- **Refs:** memory `project_width_growth_nogo_33m_2026_06_20`.
