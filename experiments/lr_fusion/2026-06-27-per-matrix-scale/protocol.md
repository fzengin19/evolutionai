# Per-matrix autonomous LR scale (Muon family)

- **Topic:** lr_fusion / optimizer
- **Date:** 2026-06-27
- **Hypothesis:** giving each weight matrix its own learning rate carries
  exploitable signal beyond NorMuon's uniform target.
- **Expected:** wide, structured per-matrix scale heterogeneity that NorMuon
  discards and that an autonomous per-matrix rule could exploit.
- **Method:** `code/scale_study.py` measures raw grad-RMS and the post-update
  norm `||P_hat|| / sqrt(m*n)` per matrix over a real NorMuon run
  (dim320 / vocab26k) on GPU.
