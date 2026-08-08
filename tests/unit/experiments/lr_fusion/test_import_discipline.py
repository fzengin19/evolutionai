"""Architectural invariant -- ``verdict.py`` has no
``evolutionai`` imports.

The ``experiments/lane`` is sealed: it MAY import
from ``evolutionai``, but the production codebase
MUST NEVER reach back into the experiment lane.
That rule is the whole point of the
``experiments_forbidden`` import-linter contract.

``experiments/lr_fusion/verdict.py`` is the verdict
dataclass for the LR-fusion harness. It MUST stay
free of ``evolutionai`` imports so a future Stage-2
promotion (where the harness verdict becomes a
production value-object) is a CONSCIOUS promotion,
not an accidental reach-in. This test enforces the
invariant by parsing the source file -- if any
``evolutionai`` import lands here, the test fails.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[4]
VERDICT_PATH = (
    PROJECT_ROOT / "experiments" / "lr_fusion" / "verdict.py"
)


def _imported_modules_in(path: Path) -> set[str]:
    """Return the set of top-level package names imported
    in ``path``. Walks the AST so we catch both
    ``from X import Y`` and ``import X`` (no regex /
    string-grep heuristics).
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                # ``alias.name`` is the top-level package
                # (``evolutionai`` for ``import evolutionai``).
                top = alias.name.split(".")[0]
                names.add(top)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level > 0:
                # ``from . import X`` / ``from ..X import Y``
                # -- relative import; we do not flag these
                # (the package boundary is what matters).
                continue
            top = module.split(".")[0]
            names.add(top)
    return names


@pytest.mark.unit
def test_verdict_py_has_no_evolutionai_imports() -> None:
    """The Stage 1 verdict dataclass must stay
    ``evolutionai``-free. This is the architectural
    invariant that gates the ``experiments_forbidden``
    import-linter contract at the harness level -- a
    verdict dataclass that pulled ``evolutionai`` in
    would be a leak that the linter contract does not
    catch (the linter forbids ``evolutionai`` ->
    ``experiments``, NOT the reverse; this test
    enforces the reverse at the verdict-dataclass
    level so we never accidentally create a coupling
    that would later resist a Stage-2 promotion).
    """
    assert VERDICT_PATH.exists(), (
        f"verdict.py not found at {VERDICT_PATH}; "
        f"is the lr_fusion package installed?"
    )
    imports = _imported_modules_in(VERDICT_PATH)
    assert "evolutionai" not in imports, (
        f"verdict.py imports from evolutionai: {imports}. "
        f"The verdict dataclass is a local value-object; "
        f"promote to evolutionai.core.types ONLY at Stage 2."
    )


@pytest.mark.unit
def test_verdict_py_imports_are_pure_numpy_or_stdlib() -> None:
    """Beyond ``evolutionai``, the verdict module is
    expected to depend ONLY on ``dataclasses`` (for
    ``@dataclass``), ``typing`` (for the
    ``default_factory`` imports), and ``__future__``
    annotations. Anything else is a smell.
    """
    imports = _imported_modules_in(VERDICT_PATH)
    allowed = {"__future__", "dataclasses", "typing", "abc"}
    extras = imports - allowed
    assert not extras, (
        f"verdict.py imports beyond the allowed pure-"
        f"dataclass / typing set: {extras}. The verdict "
        f"is a private value-object and must not pull in "
        f"production dependencies."
    )