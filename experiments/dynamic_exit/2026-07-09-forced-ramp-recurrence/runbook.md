# Runbook

Run from the experiment's `code/` directory.

## Screening run

```bash
cd /home/cachyos/projects/evolutionai/experiments/dynamic_exit/2026-07-09-forced-ramp-recurrence/code
PYTHONUNBUFFERED=1 /home/cachyos/.venvs/evolutionai-mamba/bin/python -u forced_ramp_runner.py --seeds 0-2
```

The default request is 20M tokens per seed. The runner snaps it to the
existing paired-control evaluation point at 20,054,016 tokens, evaluates
every 5M tokens and uses a 500-step linear ramp. The command stays in the
foreground. Rerunning it resumes each seed from its newest atomic checkpoint.
The experiment raises TorchDynamo's per-frame recompile limit to 64 so all
16 block-index specializations remain compiled instead of silently falling
back to an unfused attention path.

## Tests

```bash
/home/cachyos/.venvs/evolutionai-mamba/bin/python test_forced_ramp.py
```

## Optional 50M confirmation

Run only if the 20M paired result is positive for all seeds:

```bash
PYTHONUNBUFFERED=1 /home/cachyos/.venvs/evolutionai-mamba/bin/python -u forced_ramp_runner.py --seeds 0-2 --tokens 50e6
```
