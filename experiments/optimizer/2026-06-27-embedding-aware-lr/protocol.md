# Embedding-aware optimizer policy (Arm B redirect)

- **Topic:** optimizer / lr_fusion Arm B
- **Date:** 2026-06-27
- **Hypothesis:** the embedding (sparse lookup, ~half the params) wants a
  different treatment than orthogonalized hidden matrices; an `adam_route` or a
  scaled embedding LR may beat uniform NorMuon. Redirected here from the
  per-matrix axis, which was NO-GO
  (`../../lr_fusion/2026-06-27-per-matrix-scale/`).
- **Expected:** a selectable policy that leaves the hidden NorMuon path
  byte-identical (control), plus working adam_route and scaled variants.
- **Method:** `EmbeddingAwareNormuonFactory` in
  `evolutionai/training/optimizer/embedding_aware_normuon.py`; real-flow GPU
  checks in `code/verify_arm_b.py` and `code/verify_10d.py` (NorMuon-swap).
