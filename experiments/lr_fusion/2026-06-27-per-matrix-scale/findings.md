# Findings -- per-matrix autonomous LR scale

- **Result:** `||P_hat|| / sqrt(m*n) = 1.000` for every matrix at every step.
  NorMuon flattens per-matrix scale to exactly uniform (the muP-transfer
  property). Raw-grad spread is wide (16-40x) but is homogenized away by the
  orthogonalization, so there is no residual per-matrix signal to exploit.
- **Verdict:** NO-GO for per-matrix autonomy -- it would undo Muon's transfer
  property. Redirected to the layer-type axis (embedding vs hidden), which IS
  structured -- see `../../optimizer/2026-06-27-embedding-aware-lr/`.
- **Refs:** commit a6d70bd; memory `project_lr_fusion_experiment_2026_06_27`.
