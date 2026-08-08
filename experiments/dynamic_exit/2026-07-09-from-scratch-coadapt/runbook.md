# Runbook

The experiment is launched from the existing EvolutionAI dashboard. Start the
server from the project root:

```bash
/home/cachyos/.venvs/evolutionai-mamba/bin/python scripts/serve.py
```

Open `http://127.0.0.1:8710`, select
`experiments/dynamic-exit-from-scratch-coadapt`, and press **Start**.

The runner automatically resumes from its newest checkpoint. **Stop** writes
the standard sentinel and takes a closing checkpoint at the next safe step
boundary.

The historical `base/main-backup-57m-5b-train` run is the control and is
never relaunched by this experiment.
