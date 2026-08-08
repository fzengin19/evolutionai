# Schedule-free NorMuon (SF-NorMuon)

- **Topic:** optimizer / lr_fusion Arm A
- **Date:** 2026-06-27
- **Hypothesis:** dropping the LR *schedule* (constant base LR via
  schedule-free averaging) loses no quality versus a tuned schedule.
- **Expected:** the X-iterate is a running average; weight decay acts on the Z
  fast-iterate; the method matches tuned NorMuon.
- **Method:** `SFNorMuonFactory` in
  `evolutionai/training/optimizer/sf_normuon.py` per arXiv 2605.23061;
  real-flow GPU verification in `code/verify_sf_normuon.py`.
