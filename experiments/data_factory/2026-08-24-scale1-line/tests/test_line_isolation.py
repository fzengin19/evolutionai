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
import unicodedata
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


def test_nothing_in_this_line_imports_dynamically():
    """The AST scan reads `import` statements, so a dynamic import is a hole
    straight through it: `importlib.import_module("experiments.foo")` names
    only `importlib`, which is stdlib.

    The line has no reason to import dynamically -- with one exception that
    proves the rule: `tests/conftest.py` loads this line's own `code/`
    directory under an explicit module name, precisely BECAUSE `code` shadows
    a stdlib module. That file is named here rather than pattern-matched.
    """
    ALLOWED = {"conftest.py"}
    DYNAMIC = {"import_module", "__import__", "exec_module", "eval", "exec"}

    offenders: list[str] = []
    for path in _line_python_files():
        if path.name in ALLOWED:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            name = None
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Attribute):
                    name = func.attr
                elif isinstance(func, ast.Name):
                    name = func.id
            if name in DYNAMIC:
                offenders.append(
                    f"{path.relative_to(LINE_ROOT)}:{node.lineno}: {name}"
                )
    assert not offenders, "\n".join(offenders)


def test_nothing_in_this_line_reads_a_private_attribute_of_the_library():
    """A leading underscore is the library saying "this is not a contract".

    Reading one couples this line to an internal that can change without
    warning, and it did happen: the B-0 gate read `train_loop._step_offset`
    two lines under a comment claiming nothing private was touched. Private
    names of THIS line's own objects are its own business, so only attribute
    reads on names the line did not define are checked.

    BOTH SPELLINGS are checked, and the second was added after this guard
    missed one. Walking `ast.Attribute` alone sees `net._resync_cached_topology`
    and is blind to `getattr(net, "_resync_cached_topology", None)`, which
    reaches the same internal by putting the name in a string. A real call of
    that second form sat in this line's own tests while this guard was green.

    That is the same failure this project has now made three times: a guard
    that recognises a spelling instead of a behaviour. The clock guard searched
    for `time.time` and let `perf_counter` through; the language guard knew only
    Turkish letters. Any future check added here should be read with the
    question "which spelling of this would I miss?"
    """
    OWN_PREFIXES = ("self", "cls")
    offenders: list[str] = []

    def _is_private(name: str) -> bool:
        return name.startswith("_") and not name.startswith("__")

    for path in _line_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                if not _is_private(node.attr):
                    continue
                root = node.value
                while isinstance(root, ast.Attribute):
                    root = root.value
                if isinstance(root, ast.Name) and root.id in OWN_PREFIXES:
                    continue
                offenders.append(
                    f"{path.relative_to(LINE_ROOT)}:{node.lineno}: .{node.attr}"
                )
                continue
            if not isinstance(node, ast.Call):
                continue
            target = node.func
            if not isinstance(target, ast.Name) or target.id not in (
                "getattr",
                "setattr",
                "hasattr",
                "delattr",
            ):
                continue
            if len(node.args) < 2:
                continue
            name_node = node.args[1]
            if not isinstance(name_node, ast.Constant):
                continue
            if not isinstance(name_node.value, str) or not _is_private(
                name_node.value
            ):
                continue
            subject = node.args[0]
            root = subject
            while isinstance(root, ast.Attribute):
                root = root.value
            if isinstance(root, ast.Name) and root.id in OWN_PREFIXES:
                continue
            offenders.append(
                f"{path.relative_to(LINE_ROOT)}:{node.lineno}: "
                f"{target.id}(..., {name_node.value!r})"
            )
    assert not offenders, "\n".join(offenders)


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


#: H11 says English only, and the first version of this checker enforced
#: something much narrower: a literal set of twelve Turkish code points. German
#: `\N{LATIN SMALL LETTER SHARP S}`, French `\N{LATIN SMALL LETTER E WITH
#: ACUTE}`, Greek and Cyrillic all walked straight through it. The rule is
#: inverted here -- any LETTER outside ASCII is a violation, whatever alphabet
#: it comes from.
#:
#: Only letters. Punctuation that carries no language (the em dash and the
#: section sign used throughout the protocol prose) is allowed by name, so the
#: checker does not force the documents into ASCII typography.
_ALLOWED_NON_ASCII = frozenset("\u2014\u00a7\u2013\u2018\u2019\u201c\u201d")


def _non_english_letters(line: str) -> list[str]:
    """Every non-ASCII LETTER in one line, in order."""
    return [
        character
        for character in line
        if ord(character) > 127
        and character not in _ALLOWED_NON_ASCII
        and unicodedata.category(character).startswith("L")
    ]


@pytest.mark.parametrize("suffix", [".py", ".md", ".sh"])
def test_the_lines_own_files_are_english_only(suffix):
    offenders: list[str] = []
    for path in sorted(LINE_ROOT.rglob(f"*{suffix}")):
        if "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        for number, line in enumerate(text.splitlines(), start=1):
            found = _non_english_letters(line)
            if found:
                offenders.append(
                    f"{path.relative_to(LINE_ROOT)}:{number}: "
                    f"{''.join(found)} in {line.strip()}"
                )
    assert not offenders, "\n".join(offenders)


def test_the_language_checker_catches_more_than_one_alphabet():
    """The checker this replaced only knew Turkish, so it was a checker with
    a hole in it. Every one of these must be caught."""
    for sample in ("stra\u00dfe", "caf\u00e9", "\u03b1\u03b2", "\u044f",
                   "\u4e00", "\u00f6l\u00e7"):
        assert _non_english_letters(sample), sample
    # ...and ordinary English prose with protocol punctuation must not be.
    assert not _non_english_letters("the ladder \u2014 see \u00a7 4.6 \u2013 is fixed")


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
