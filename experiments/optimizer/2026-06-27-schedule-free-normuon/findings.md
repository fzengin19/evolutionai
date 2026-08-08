# Findings -- schedule-free NorMuon

- **Result:** implemented and verified. A spec-bug was caught where
  `c_t = min(1, t/warmup)` collapsed the averaging after warmup (X == Z);
  fixed to `c_t = eta^2 / s_t`. Weight-decay-on-Z confirmed; the island-seam
  (only new params trainable) holds byte-exact.
- **Verdict:** MECHANICAL-DONE. Whether it beats a tuned schedule is a
  campaign-scale question (short-horizon signal is unreliable -- see
  `../../../docs/experiments/2026-06-18-tournament-signal-nogo.md`).
- **Refs:** commits c40a611 / 76204d9 / f2ec5b1; `code/verify_sf_normuon.py`.
