# NorMuon launch-cost fix (NS batching) -- GO (shipped)

- **Date:** 2026-06-24
- **Hypothesis:** NorMuon is launch-bound (per-matrix Newton-Schulz ~6376
  launches/step) plus a per-step host-sync on the loss; batching same-shape NS
  and syncing only at log/val recovers throughput with no quality loss.
- **Expected:** large throughput gain with the NS step-count unchanged.
- **Result:** +26.7% base throughput (265k -> 336.6k tok/s); NS numeric diff 1e-6.
- **Verdict:** GO (shipped).
- **Refs:** memory `project_normuon_launch_cost_2026_06_24`.
