# EvolutionAI

EvolutionAI is an evolutionary training system for language models. A population of candidate model variants is mutated, probed, and integrated across rounds under a tournament-style gate, allowing the architecture itself to grow over time. The framework is designed for reproducible research on mutation-driven curriculum growth.

## Architecture Overview

The codebase is organised into 13 import layers (0 through 5 conceptually grouped). Lower layers expose interfaces and value objects; upper layers compose them. Concrete instantiation lives in exactly one place: `evolutionai/orchestration/wiring.py`. See `PLAN_EVOLUTIONAI_REBUILD.md` section 1 for the full map.

| Layer | Package | Role |
|-------|---------|------|
| 0 | `evolutionai.core` | ABC contracts and value objects (frozen dataclasses). |
| 0 | `evolutionai.config` | Injected configuration dataclasses; no business logic. |
| 1 | `evolutionai.runtime` | Process-level runtime: seeding, devices, precision. |
| 1 | `evolutionai.telemetry` | Logging, metrics, experiment observation. |
| 2 | `evolutionai.model` | Model definitions and parameter containers. |
| 2 | `evolutionai.mutation` | Mutation operators, descriptors, transition rewire. |
| 2 | `evolutionai.data` | Corpus, tokenizer, sampling, dataloaders. |
| 2 | `evolutionai.signals` | Probe and detector contracts. |
| 3 | `evolutionai.training` | Optimizer, scheduler, step loop primitives. |
| 3 | `evolutionai.evolution` | Tournament, triage, integration strategies. |
| 4 | `evolutionai.orchestration` | Composition root: `wiring.py` only. |
| 4 | `evolutionai.inference` | Generation, evaluation, scoring. |
| 4 | `evolutionai.serving` | HTTP and CLI surface. |

Note: layers 0 through 4 map to architectural groups; groups 5 (orchestration, inference, serving) all share the same concrete-impl tier per plan §1.

The dependency direction is strictly upward: a package may import from any layer below it and never from a layer above.

## Quick Commands

```bash
# Install the package in editable mode with all development dependencies.
pip install -e ".[dev]"

# Run the full test suite (unit, integration, properties, e2e).
pytest

# Run the type checker.
mypy evolutionai

# Lint and auto-format.
ruff check .
ruff format .

# Verify the import-direction and forbidden-import contracts.
lint-imports

# Run every pre-commit hook against the whole tree.
pre-commit run --all-files
```

## Directory Map

```
evolutionai/         Source package, organised by import layer.
experiments/         Research playground; cannot import from evolutionai.
tests/               Test tree (unit, integration, properties, e2e, architecture).
scripts/             Standalone tooling (naming-lint, AST checks).
_archive/            Read-only history of the previous implementation.
PLAN_EVOLUTIONAI_REBUILD.md   Authoritative plan; the single source of truth.
AGENTS.md            Working rules for the AI agent.
pyproject.toml       Build, dependencies, tool configuration.
.pre-commit-config.yaml  Pre-commit hooks.
.env.example         Template for local environment variables.
```

## Mechanical Enforcement (Plan section 3.9)

The architecture is enforced by machine-checkable rules, not by convention:

- `import-linter` blocks reverse imports from `evolutionai` to `experiments` and pins the layering direction.
- `tests/architecture/test_layering.py` performs AST analysis to confirm that concrete classes are instantiated only inside `evolutionai/orchestration/wiring.py`.
- `scripts/check_naming.py` (run as the `naming-lint` pre-commit hook) bans reserved names (`inline`, `smoke`, `full_cold`, `full_warm`, `V0` through `V3`, `final`, `v2`) and non-English characters in code, comments, and documentation.
- Test markers are restricted to `unit`, `integration`, `properties`, and `e2e`; `pytest --strict-markers` rejects anything else.
- `ruff` enforces tidy imports (no relative imports) and a curated rule set.

No phase is considered complete while any of these checks is red.

## Status

Phase 0 skeleton. The package layout, build configuration, linting pipeline, and mechanical enforcement wiring are in place. Subsequent phases introduce the contracts in `evolutionai/core/`, the composition root, and the step loop. See `PLAN_EVOLUTIONAI_REBUILD.md` section 6 for the phase plan and section 7 for the per-phase workflow.
