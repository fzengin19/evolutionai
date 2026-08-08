# Runbook -- launch commands (the USER runs these; the agent never does)

All commands from `experiments/attention_refinement/2026-07-09-bp-saturated-checkpoint/code/`,
with the project venv:

```bash
cd /home/cachyos/projects/evolutionai/experiments/attention_refinement/2026-07-09-bp-saturated-checkpoint/code
PY=~/.venvs/evolutionai-mamba/bin/python
```

## 0. Preconditions (already green, re-runnable any time)

```bash
$PY checkpoint_audit.py          # read-only ckpt audit -> results/checkpoint_audit.json
$PY test_gates.py --skip-cost    # the 10 mandatory gates (~4 min GPU)
$PY continue_runner.py --cost-report   # per-arm fresh-process cost report (~8 min GPU)
```

## 1. First campaign (protocol: continue_control + bp_adaptive_t4 only)

50M tokens per arm per seed (default), eval every 5M, 3 paired sampler seeds.
Measured step time ~0.57-0.63s at 32,768 tokens/step -> ~15-17 min per
arm-seed, ~1.6 h for the whole campaign. Run arms SEQUENTIALLY (one GPU):

```bash
$PY continue_runner.py --arm continue_control --seeds 0-2
$PY continue_runner.py --arm bp_adaptive_t4  --seeds 0-2
```

- Progress: `results/<arm>/seed<k>/progress.json` (atomic, refreshed every 5M
  tokens) + `telemetry.jsonl`.
- Graceful stop: `touch results/<arm>/seed<k>/STOP` (next step boundary; a
  closing checkpoint is written; rerunning the same command resumes).
- Crash/power-cut: rerun the same command -- each arm resumes from its own
  newest checkpoint automatically.

## 2. Verdict

```bash
$PY analyze.py
```

Applies the pre-registered rule (bp must out-drop continue_control,
sign-consistent across all paired seeds; used-but-does-not-pay => PARK).

## 3. width_control (ONLY if the user explicitly decides to run it)

```bash
$PY continue_runner.py --arm width_control --seeds 0-2
```

## Knobs that exist on purpose

- `--seeds 0-4` (more paired seeds), `--tokens 100e6` (longer horizon),
  `--eval-tokens`, `--no-compile` (debug only; slower).
