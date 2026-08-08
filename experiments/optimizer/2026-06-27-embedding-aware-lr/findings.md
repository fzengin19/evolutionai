# Findings -- embedding-aware optimizer policy

- **Result:** mechanism built and verified. `orthogonalize` == NorMuon
  byte-equal (control); `adam_route` skips Newton-Schulz for the embedding
  only; `scaled` applies a 2.00x embedding LR; the island-seam holds. Which
  policy *wins* is a campaign question.
- **Verdict:** MECHANICAL-DONE (winner is PROVISIONAL, campaign-pending).
- **Refs:** commits 54661ae / da128ab; `code/verify_arm_b.py`, `code/verify_10d.py`.
