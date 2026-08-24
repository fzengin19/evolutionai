"""The line's isolation rules, enforced mechanically rather than by discipline.

Protocol H10, H10a and H11. Every one of these was written as prose first and
then violated somewhere, which is why they are tests now:

* nothing in this line imports another experiment, at runtime or in a test;
* no module of this line is a copy of a file from elsewhere in the repository;
* the line's own files are English-only and carry no legacy run names.

The scan covers the line's own tree only. It deliberately does not look at
`evolutionai/` -- that tree is the one dependency this line is allowed, and it
is not this line's to police.
"""
from __future__ import annotations

import ast
import hashlib
import re
from pathlib import Path

import pytest

LINE_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = LINE_ROOT.parents[2]
EXPERIMENTS_ROOT = REPO_ROOT / "experiments"

#: The only non-stdlib top-level packages the line may import.
#:
#: `torch` and `numpy` are on this list because the `evolutionai` library
#: already requires both -- the network is torch and the corpus is a numpy
#: memmap -- so importing them adds no dependency a collection run could fail
#: on. Anything beyond these three would.
ALLOWED_EXTERNAL_ROOTS = frozenset({"evolutionai", "torch", "numpy"})

#: Packages the test tree may additionally import: pytest, torch (through
#: `importorskip`), numpy, and the line's own two package names.
ALLOWED_TEST_ROOTS = frozenset(
    {"pytest", "torch", "numpy", "scale1_line", "frozen_expectations"}
)


def _line_python_files() -> list[Path]:
    return sorted(
        path
        for path in LINE_ROOT.rglob("*.py")
        if "__pycache__" not in path.parts
    )


def _imported_roots(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom):
            # A relative import stays inside the line by definition.
            if node.level and node.level > 0:
                continue
            if node.module:
                roots.add(node.module.split(".", 1)[0])
    return roots


def test_no_module_of_this_line_imports_another_experiment():
    """H10a: experiments never depend on experiments."""
    offenders: list[str] = []
    for path in _line_python_files():
        is_test = "tests" in path.relative_to(LINE_ROOT).parts
        allowed = ALLOWED_EXTERNAL_ROOTS | (ALLOWED_TEST_ROOTS if is_test else set())
        for root in _imported_roots(path):
            if root == "experiments":
                offenders.append(f"{path.relative_to(LINE_ROOT)} imports {root}")
    assert not offenders, "\n".join(offenders)


def test_the_runtime_package_imports_nothing_but_the_library():
    """H10: the line depends on `evolutionai` and on nothing else.

    Stdlib imports are fine, and so are the two packages the library itself
    already requires. Anything else is not, because it would be a dependency
    the collection run could fail on that the library does not already carry.
    """
    import sys

    stdlib = set(sys.stdlib_module_names)
    offenders: list[str] = []
    for path in sorted((LINE_ROOT / "code").rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        for root in _imported_roots(path):
            if root in stdlib or root in ALLOWED_EXTERNAL_ROOTS:
                continue
            offenders.append(f"{path.relative_to(LINE_ROOT)} imports {root}")
    assert not offenders, "\n".join(offenders)


def test_no_file_of_this_line_is_a_copy_of_a_file_elsewhere():
    """H10a: nothing here is lifted from another experiment.

    Compared by content hash against every other Python file under
    `experiments/`. An identical file would mean a copy, whatever its name.
    """
    line_hashes = {
        hashlib.sha256(path.read_bytes()).hexdigest(): path
        for path in _line_python_files()
    }
    offenders: list[str] = []
    for path in EXPERIMENTS_ROOT.rglob("*.py"):
        if "__pycache__" in path.parts or LINE_ROOT in path.parents:
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in line_hashes:
            offenders.append(
                f"{line_hashes[digest].relative_to(LINE_ROOT)} is byte-identical "
                f"to {path.relative_to(REPO_ROOT)}"
            )
    assert not offenders, "\n".join(offenders)


#: Characters that appear in Turkish but not in English. Their presence in a
#: file this line created is a violation of H11 -- which governs what the line
#: WRITES, not what it may discuss elsewhere.
#:
#: Built from code points rather than written as literals, so this checker does
#: not trip over its own pattern. A checker that has to exempt itself is a
#: checker with a hole in it.
_NON_ENGLISH_CODEPOINTS = (
    0x00E7, 0x011F, 0x0131, 0x00F6, 0x015F, 0x00FC,
    0x00C7, 0x011E, 0x0130, 0x00D6, 0x015E, 0x00DC,
)
_NON_ENGLISH = re.compile(
    "[" + "".join(chr(point) for point in _NON_ENGLISH_CODEPOINTS) + "]"
)


@pytest.mark.parametrize("suffix", [".py", ".md", ".sh"])
def test_the_lines_own_files_are_english_only(suffix):
    offenders: list[str] = []
    for path in sorted(LINE_ROOT.rglob(f"*{suffix}")):
        if "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        for number, line in enumerate(text.splitlines(), start=1):
            if _NON_ENGLISH.search(line):
                offenders.append(f"{path.relative_to(LINE_ROOT)}:{number}: {line.strip()}")
    assert not offenders, "\n".join(offenders)


#: Names from earlier work that must not reappear in anything this line
#: creates. H11: nothing here is named after a prior run, a version number or
#: a legacy driver. Citing such a name in prose while explaining what was
#: learned is fine; naming a module, symbol or directory after one is not.
_BANNED_IDENTIFIERS = (
    "ladder2",
    "ladder_2",
    "campaign_schema",
    "promotion_policy",
    "autonomous_data_loop",
    "growth_tournament",
    "probe_discrimination",
)


def test_no_symbol_of_this_line_is_named_after_prior_work():
    offenders: list[str] = []
    for path in _line_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        names = {path.stem}
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                names.add(node.id)
        for name in names:
            lowered = name.lower()
            for banned in _BANNED_IDENTIFIERS:
                if banned in lowered:
                    offenders.append(
                        f"{path.relative_to(LINE_ROOT)}: {name} contains {banned!r}"
                    )
    assert not offenders, "\n".join(offenders)
