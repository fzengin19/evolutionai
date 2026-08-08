# Runbook -- launch commands (the USER runs these; the agent never does)

All commands from
`experiments/dynamic_exit/2026-07-08-saturated-macro-stages/code/`, with the
project venv:

```bash
cd /home/cachyos/projects/evolutionai/experiments/dynamic_exit/2026-07-08-saturated-macro-stages/code
PY=~/.venvs/evolutionai-mamba/bin/python
```

## 0. Preconditions (already green, re-runnable any time)

```bash
$PY checkpoint_audit.py          # read-only parent audit -> results/checkpoint_audit.json
$PY test_gates.py --skip-cost    # 15 mandatory gates (~4 min GPU)
$PY continue_runner.py --cost-report   # per-arm fresh-process cost report (~10 min GPU)
```

## 1. Campaign (continue_control + dynamic_exit)

50M tokens per arm per seed (default), eval every 5M, 3 paired sampler
seeds. Measured step times (micro 32 x accum 4, 32,768 tokens/step):
control ~0.63 s/step (~16 min/arm-seed), dynamic dense-soft ~1.68 s/step
(~43 min/arm-seed) -> the whole campaign ~3 h. Run arms SEQUENTIALLY
(one GPU):

```bash
$PY continue_runner.py --arm continue_control --seeds 0-2
$PY continue_runner.py --arm dynamic_exit    --seeds 0-2
```

- Progress: `results/<arm>/seed<k>/progress.json` (atomic, refreshed every
  5M tokens; includes soft gate stats + hard-path metrics per eval point)
  and `telemetry.jsonl`.
- Graceful stop: `touch results/<arm>/seed<k>/STOP` (next step boundary; a
  closing derived checkpoint is written; rerunning the same command
  resumes).
- Crash/power-cut: rerun the same command -- each arm resumes from its own
  newest checkpoint automatically. The parent checkpoint is never written.

## 2. Verdict

```bash
$PY analyze.py
```

Applies the pre-registered rule: dynamic must out-drop continue_control
sign-consistently across all paired seeds; gates must be USED but not
ALWAYS-ON (always-maxed recurrence = "dynamic halting failed" even if the
loss improved); used-but-does-not-pay => PARK.

## Knobs that exist on purpose

- `--seeds 0-4` (more paired seeds), `--tokens 100e6` (longer horizon),
  `--eval-tokens`, `--ponder-lambda` (default 0.02, logged in the
  manifest), `--no-compile` (debug only; slower).
