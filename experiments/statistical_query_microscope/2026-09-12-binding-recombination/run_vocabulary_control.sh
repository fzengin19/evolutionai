#!/usr/bin/env bash
# The vocabulary control, one arm at a time.
#
# `preregistration_vocabulary_control.md` and its amendment. Four arms, each
# generated, trained, measured on dev and diagnosed before the next one starts:
# the machine does one thing at a time, and an arm that stops stops the queue
# rather than leaving a half-run beside a finished one.
#
# Resumable. Generation is skipped when the arm's corpus manifest exists, and
# the grid driver skips any cell that already has a result file.
#
# `--dev-only` is passed to every measurement. The test block of every arm
# stays closed whatever G1 says.
set -euo pipefail

LANE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${LANE}/../../.." && pwd)"
MICROMAMBA="${MICROMAMBA:-${HOME}/.evoenv/bin/micromamba}"
MAMBA_ROOT="${MAMBA_ROOT:-${HOME}/.evoenv/root}"
ENV_NAME="${ENV_NAME:-evoenv}"

run() {
    PYTHONPATH="${REPO_ROOT}" "${MICROMAMBA}" run -r "${MAMBA_ROOT}" -n "${ENV_NAME}" \
        python "${LANE}/code/$@"
}

ARMS=(arm_observed_replicated arm_balanced arm_swapped arm_reordered)

# Generation is host-only and the four arms never touch each other's files, so
# they run at once and cost one arm's wall time instead of four. Nothing here
# has the GPU yet -- the first training run starts after the last corpus is on
# disk, so "one measured run at a time" still holds for every GPU run.
for ARM in "${ARMS[@]}"; do
    ROOT="${LANE}/results/arms/${ARM}"
    if [ -f "${ROOT}/corpus/manifest.json" ]; then
        echo "[skip] ${ARM} corpus already generated"
    else
        run generate.py --out "${ROOT}/corpus" --arm "${ARM}" &
    fi
done
wait
echo "=== every corpus generated ==="

for ARM in "${ARMS[@]}"; do
    ROOT="${LANE}/results/arms/${ARM}"
    echo "=== ${ARM} ==="
    run train_grid.py --root "${ROOT}"
    run measure.py --root "${ROOT}" --dev-only
    run diagnose.py --root "${ROOT}"
    echo "=== ${ARM} done ==="
done
echo "vocabulary control complete"
