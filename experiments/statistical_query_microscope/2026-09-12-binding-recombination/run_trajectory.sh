#!/usr/bin/env bash
# The behavioural trajectory, one arm at a time.
#
# `preregistration_trajectory.md`. Two arms: `arm_balanced` for the learning
# dynamics, `arm_observed_replicated` for when the obj/rel asymmetry forms.
# Neither `arm_swapped` nor `arm_reordered` runs in this delivery.
#
# The same training as the grid, stopped at 2,000 steps, with the probe on.
# No recalibration: the learning rate is read back from each arm's own
# `training/manifest.json`. No corpus is generated and no test block is opened.
#
# Resumable: a cell whose `trajectory/<cell>.json` exists is skipped, so an
# interrupted arm continues rather than re-running what it has.
#
# `PYTHONPATH` is the repository root because the lane's module directory is
# called `code/`; `run_vocabulary_control.sh` does the same for the same reason.
set -euo pipefail

LANE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${LANE}/../../.." && pwd)"
MICROMAMBA="${MICROMAMBA:-${HOME}/.evoenv/bin/micromamba}"
MAMBA_ROOT="${MAMBA_ROOT:-${HOME}/.evoenv/root}"
ENV_NAME="${ENV_NAME:-evoenv}"

[ "$#" -gt 0 ] && ARMS=("$@") || ARMS=(arm_balanced arm_observed_replicated)

for ARM in "${ARMS[@]}"; do
    ROOT="${LANE}/results/arms/${ARM}"
    if [ ! -f "${ROOT}/training/manifest.json" ]; then
        echo "no grid manifest for ${ARM}; its learning rate is read from there" >&2
        exit 1
    fi
    echo "=== ${ARM} ==="
    PYTHONPATH="${REPO_ROOT}" "${MICROMAMBA}" run -r "${MAMBA_ROOT}" -n "${ENV_NAME}" \
        python "${LANE}/code/train_trajectory.py" --root "${ROOT}"
    echo "=== ${ARM} done ==="
done
echo "trajectory complete"
