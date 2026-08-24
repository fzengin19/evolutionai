#!/usr/bin/env bash
# Run this line's test suite.
#
# Two things this script exists to get right, both of which are easy to get
# wrong by hand:
#
# 1. It runs from the REPOSITORY ROOT. The line's module directory is called
#    `code/` -- the project's experiment-lane convention -- and `code` is also
#    a standard-library module name. Invoking pytest from inside the line
#    directory puts it first on `sys.path` and shadows the stdlib module,
#    which breaks pytest itself before a single test runs.
# 2. It uses the project's GPU environment. Protocol H13: this pipeline is
#    GPU-shaped and is not validated by anything that never touches the GPU.
set -euo pipefail

LINE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "${LINE_DIR}/../../.." && pwd)"
MICROMAMBA="${MICROMAMBA:-${HOME}/.evoenv/bin/micromamba}"
MAMBA_ROOT="${MAMBA_ROOT:-${HOME}/.evoenv/root}"
ENV_NAME="${ENV_NAME:-evoenv}"

cd "${REPO_ROOT}"
exec "${MICROMAMBA}" run -r "${MAMBA_ROOT}" -n "${ENV_NAME}" \
    python -m pytest "${LINE_DIR}/tests" -p no:cacheprovider "$@"
