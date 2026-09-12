#!/usr/bin/env bash
# The candidate-logit decomposition, one arm at a time.
#
# `preregistration_decomposition.md`. Checkpoint-only: no training, no corpus,
# no optimizer. `arm_balanced` is the primary arm and runs first;
# `arm_observed_replicated` is the explanatory control.
set -euo pipefail

LANE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${LANE}/../../.." && pwd)"
MICROMAMBA="${MICROMAMBA:-${HOME}/.evoenv/bin/micromamba}"
MAMBA_ROOT="${MAMBA_ROOT:-${HOME}/.evoenv/root}"
ENV_NAME="${ENV_NAME:-evoenv}"

[ "$#" -gt 0 ] && ARMS=("$@") || ARMS=(arm_balanced arm_observed_replicated)

for ARM in "${ARMS[@]}"; do
    ROOT="${LANE}/results/arms/${ARM}"
    if [ ! -f "${ROOT}/trajectory/probe_manifest.json" ]; then
        echo "no probe manifest for ${ARM}; the probe sets are checked against it" >&2
        exit 1
    fi
    echo "=== ${ARM} ==="
    PYTHONPATH="${REPO_ROOT}" "${MICROMAMBA}" run -r "${MAMBA_ROOT}" -n "${ENV_NAME}" \
        python "${LANE}/code/run_decomposition.py" --root "${ROOT}"
    echo "=== ${ARM} done ==="
done
echo "decomposition complete"
