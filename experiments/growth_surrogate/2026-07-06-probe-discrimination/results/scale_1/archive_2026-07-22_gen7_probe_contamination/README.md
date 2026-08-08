# Gen-7 probe contamination archive (2026-07-22)

These 8 rows were produced by git 081de92 BEFORE the island-only fix in
code/inject.py: the engine's A1 trainable-window (last-N blocks + embed/
final_norm/lm_head) leaked into the probe, so final_norm + the tied
embed/lm_head trained alongside the island. Every row was auto-quarantined
by the loss_spike flag (~0.0117 with the gate closed). Removed from
dataset.jsonl so the auto loop re-probes generation 7 from scratch with the
fixed island-only freeze; the candidate set is re-minted identically from
(seed=7, GENERATOR_VERSION=3).
