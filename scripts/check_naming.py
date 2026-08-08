#!/usr/bin/env python3
"""Naming and language lint for EvolutionAI.

Scans the project tree for banned tokens (``inline``, ``smoke``,
``full_cold``, ``V0``..``V3``, ``final``, ``_v2``/``-v2``) and
non-English characters that would violate the mechanical enforcement
rules in ``PLAN_EVOLUTIONAI_REBUILD.md`` section 3.9.

Exits 0 on a clean tree, 1 with a per-file report otherwise.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SELF_PATH = Path(__file__).resolve()

EXCLUDED_TOP_LEVEL_DIRS = {
    ".git",
    "_archive",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
    "experiments",
    ".sisyphus",
}

SCAN_EXTENSIONS = {".py", ".md", ".toml", ".yaml", ".yml"}

# Documentation files that name the rules they enforce. They are
# allowed to contain the banned tokens (e.g. ``inline``, ``smoke``)
# because listing them is the rule's job. The Turkish-char allowlist
# and the token allowlist are intentionally the same set: these three
# files are the only places Turkish prose is permitted, and they are
# also the only places the banned-token names legitimately appear.
RULE_DOCUMENTATION_FILES = {
    "PLAN_EVOLUTIONAI_REBUILD.md",
    "AGENTS.md",
    "README.md",
    "2026-06-28-batch-accum-system-plan.md",
    "2026-06-29-10a-qa-fix-forward.md",
}

BANNED_TOKENS = (
    "inline",
    "smoke",
    "full_cold",
    "full_warm",
    "V0",
    "V1",
    "V2",
    "V3",
    "final",
)

# Version-suffix naming is banned EVERYWHERE (user rule: no vN-suffixed
# half-finished artifacts in the project -- one main line, no v1/v2/v3).
BANNED_SUBSTRINGS = ("_v1", "-v1", "_v2", "-v2", "_v3", "-v3")

SUBSTRING_ALLOWLIST = (
    "inline-block",  # CSS keyword
    "inline_eval_sec",  # telemetry field
)

TURKISH_CHAR_RE = re.compile(r"[çğıöşüÇĞİÖŞÜ]")
TOKEN_RE = re.compile(r"\b(" + "|".join(re.escape(t) for t in BANNED_TOKENS) + r")\b")


def _iter_target_files(root: Path) -> list[Path]:
    results: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.resolve() == SELF_PATH:
            continue
        rel_parts = path.relative_to(root).parts
        if any(part in EXCLUDED_TOP_LEVEL_DIRS for part in rel_parts):
            continue
        if path.suffix.lower() not in SCAN_EXTENSIONS:
            continue
        results.append(path)
    return sorted(results)


def _line_has_violation(line: str, file_name: str) -> tuple[bool, str | None]:
    is_rule_doc = file_name in RULE_DOCUMENTATION_FILES

    if not is_rule_doc:
        token_match = TOKEN_RE.search(line)
        if token_match:
            return True, f"banned token {token_match.group(0)!r}"

        lower = line.lower()
        for needle in BANNED_SUBSTRINGS:
            if needle in lower and not any(allow in line for allow in SUBSTRING_ALLOWLIST):
                return True, f"banned substring {needle!r}"

    if not is_rule_doc:
        turkish_match = TURKISH_CHAR_RE.search(line)
        if turkish_match:
            return True, f"non-English character {turkish_match.group(0)!r}"

    return False, None


def scan_file(path: Path) -> list[tuple[int, str, str]]:
    violations: list[tuple[int, str, str]] = []
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return violations
    file_name = path.name
    for line_no, line in enumerate(text.splitlines(), start=1):
        is_bad, reason = _line_has_violation(line, file_name)
        if is_bad and reason is not None:
            violations.append((line_no, reason, line.rstrip()))
    return violations


def main() -> int:
    files = _iter_target_files(PROJECT_ROOT)
    total_violations = 0

    for path in files:
        rel = path.relative_to(PROJECT_ROOT)
        for line_no, reason, line_text in scan_file(path):
            print(f"{rel}:{line_no}: {reason}: {line_text}")
            total_violations += 1

    print(f"naming-lint: scanned {len(files)} files, {total_violations} violations")
    return 1 if total_violations > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
