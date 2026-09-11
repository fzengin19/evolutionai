#!/usr/bin/env bash
# Run this lane's test suite.
#
# From the REPOSITORY ROOT, because the lane's module directory is called
# `code/` and `code` is a standard-library module name: invoking pytest from
# inside the lane puts it first on `sys.path` and shadows the stdlib module.
# `conftest.py` loads the package under an unambiguous name instead.
#
# In the project's GPU environment, because the padding identity is a claim
# about torch's reduction and the repo's `.venv` has no torch.
set -euo pipefail

LANE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "${LANE_DIR}/../../.." && pwd)"
MICROMAMBA="${MICROMAMBA:-${HOME}/.evoenv/bin/micromamba}"
MAMBA_ROOT="${MAMBA_ROOT:-${HOME}/.evoenv/root}"
ENV_NAME="${ENV_NAME:-evoenv}"

cd "${REPO_ROOT}"
exec "${MICROMAMBA}" run -r "${MAMBA_ROOT}" -n "${ENV_NAME}" \
    python -m pytest "${LANE_DIR}/tests" -p no:cacheprovider "$@"
