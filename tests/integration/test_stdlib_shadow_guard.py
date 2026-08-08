"""Regression guard: no file under ``scripts/`` may shadow a stdlib module
that torch pulls in via ``cProfile``.

Background
----------
The previous incarnation of the profiling script was named
``scripts/profile.py``. When invoked directly, Python adds
``scripts/`` to ``sys.path[0]`` and ``import profile`` (called
transitively by ``cProfile`` -> ``torch._dynamo``) resolved to
the script instead of the stdlib module. The resulting module
crashed at its first ``@dataclass`` because dataclass introspection
walks ``sys.modules[cls.__module__]`` which by then was ``None``
(the prior workaround ``sys.modules.pop('profile')`` removed the
entry but never restored it).

This regression guard reproduces the exact failure path:

  1. Insert ``scripts/`` at the front of ``sys.path`` (the same
     position Python uses when a script in ``scripts/`` is invoked).
  2. Import ``cProfile`` (the stdlib module torch's dynamo pulls in).
  3. Import ``profile`` (the stdlib module cProfile imports).
  4. Assert the resolved module is the *stdlib* one
     (``profile.__file__`` is under the interpreter prefix, not
     under the repo).

The test is run in a subprocess so the host ``sys.modules`` cache
is not poisoned for sibling tests.

The guard would also fail if any future file under ``scripts/``
were named ``cProfile.py``, ``dataclasses.py``, ``typing.py`` or
any other stdlib module that torch's lazy import chain reaches.
That is the broader protection the user asked for.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"


def _probe_script() -> str:
    """Build a tiny Python program that exercises the exact import chain."""
    return textwrap.dedent(
        """
        import sys

        # Replay the same path layout Python uses when a script in
        # ``scripts/`` is invoked directly: prepend the script's
        # parent directory so ``import profile`` shadows stdlib.
        SCRIPTS_DIR = {scripts_dir!r}
        sys.path.insert(0, SCRIPTS_DIR)
        cwd_before = sys.path[:]

        # Step 1: import cProfile (this is what torch._dynamo does
        # on its first lazy import). The chain ends at ``import
        # profile as _pyprofile`` inside cProfile.
        import cProfile  # noqa: F401

        # Step 2: import profile explicitly so the test does not
        # depend on cProfile's import-order side effects.
        import profile

        # The resolved module must be the stdlib one. ``profile`` is
        # shipped with the interpreter, so its ``__file__`` lives
        # under ``sys.prefix`` (or ``sys.base_prefix`` for venvs).
        resolved = profile.__file__ or ""
        import sys as _sys

        in_stdlib = resolved.startswith(_sys.prefix) or (
            hasattr(_sys, "base_prefix") and resolved.startswith(_sys.base_prefix)
        )
        if not in_stdlib:
            print("SHADOWED:", resolved)
            sys.exit(2)

        # ``profile`` must expose the canonical public attribute
        # ``run``; this is the symptom of the original bug.
        if not hasattr(profile, "run"):
            print("NO_RUN_ATTR")
            sys.exit(3)

        # ``sys.modules['profile']`` must be a real module entry,
        # not None (the prior workaround left it None and broke
        # dataclass introspection for any module whose
        # ``cls.__module__ == 'profile'``).
        cached = _sys.modules.get("profile")
        if cached is None:
            print("SYSMODULES_NONE")
            sys.exit(4)

        # Also check cProfile: cProfile does ``import profile as
        # _pyprofile``; its module-level dataclasses (if any) must
        # not have been parsed against the script's namespace.
        import dataclasses

        @dataclasses.dataclass
        class _Probe:
            x: int = 0

        if _Probe().x != 0:
            print("DATACLASS_BROKEN")
            sys.exit(5)

        print("OK")
        """
    ).format(scripts_dir=str(SCRIPTS_DIR))


@pytest.mark.integration
def test_scripts_directory_does_not_shadow_stdlib_profile() -> None:
    """A file in ``scripts/`` named ``profile.py`` would crash torch's
    lazy-import chain. The guard proves the shadow does not exist by
    replaying the chain in an isolated subprocess.

    The probe fails loudly (non-zero exit + a SHADOWED/NO_RUN_ATTR/
    SYSMODULES_NONE/DATACLASS_BROKEN marker) so a regression is
    impossible to miss in CI logs.
    """
    if not SCRIPTS_DIR.is_dir():
        pytest.skip(f"scripts/ not present at {SCRIPTS_DIR}")

    probe_path = PROJECT_ROOT / "tests" / "integration" / "_stdlib_shadow_probe.py"
    probe_path.write_text(_probe_script())
    try:
        env = {
            "PATH": "/usr/bin:/usr/local/bin:/bin",
            "PYTHONPATH": str(PROJECT_ROOT),
            "HOME": str(Path.home()),
        }
        result = subprocess.run(
            [sys.executable, str(probe_path)],
            cwd=PROJECT_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, (
            f"stdlib-shadow probe failed (rc={result.returncode}).\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
        assert result.stdout.strip() == "OK", (
            f"unexpected probe stdout: {result.stdout!r}"
        )
    finally:
        probe_path.unlink(missing_ok=True)


@pytest.mark.integration
def test_no_shadowing_script_name_under_scripts_dir() -> None:
    """A static scan: no file under ``scripts/`` shares its stem with
    a stdlib module that torch reaches via ``cProfile``.

    The list is small and explicit; expand it when a new torch-side
    shadowing is discovered.
    """
    protected_stems = {
        "profile",
        "cProfile",
        "pstats",
        "dataclasses",
        "typing",
        "types",
        "collections",
        "functools",
    }
    offenders: list[str] = []
    if SCRIPTS_DIR.is_dir():
        for path in sorted(SCRIPTS_DIR.iterdir()):
            if not path.is_file() or path.suffix != ".py":
                continue
            if path.stem in protected_stems:
                offenders.append(str(path.relative_to(PROJECT_ROOT)))
    assert not offenders, (
        "files under scripts/ would shadow a stdlib module that torch "
        "pulls in via cProfile; rename them:\n" + "\n".join(offenders)
    )


@pytest.mark.integration
def test_run_profile_script_does_not_register_under_stdlib_profile_name() -> None:
    """The renamed profiling entrypoint (``run_profile.py``) does not
    show up as ``sys.modules['profile']`` when invoked, proving the
    shadow path is closed end-to-end.
    """
    if SCRIPTS_DIR.is_dir() and (SCRIPTS_DIR / "profile.py").exists():
        pytest.fail(
            "scripts/profile.py still exists; the stdlib-shadow regression "
            "has been reintroduced. Rename it to run_profile.py."
        )

    probe_path = PROJECT_ROOT / "tests" / "integration" / "_stdlib_name_probe.py"
    probe_path.write_text(
        textwrap.dedent(
            """
            import sys

            SCRIPTS_DIR = {scripts_dir!r}
            sys.path.insert(0, SCRIPTS_DIR)

            import run_profile  # noqa: F401

            cached = sys.modules.get("profile")
            if cached is None:
                # No ``profile`` was ever imported during the run; that is fine.
                print("OK")
            else:
                resolved = getattr(cached, "__file__", "") or ""

                in_stdlib = resolved.startswith(sys.prefix) or (
                    hasattr(sys, "base_prefix") and resolved.startswith(sys.base_prefix)
                )
                if not in_stdlib:
                    print("SHADOWED:", resolved)
                    sys.exit(2)
                # Stdlib module was loaded as a side effect of importing
                # ``run_profile`` (which imports torch, which lazily pulls
                # cProfile -> profile). That is acceptable as long as it
                # resolved to the stdlib one.
                print("OK")
            """
        ).format(scripts_dir=str(SCRIPTS_DIR))
    )
    try:
        env = {
            "PATH": "/usr/bin:/usr/local/bin:/bin",
            "PYTHONPATH": str(PROJECT_ROOT),
            "HOME": str(Path.home()),
        }
        result = subprocess.run(
            [sys.executable, str(probe_path)],
            cwd=PROJECT_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, (
            f"name-registration probe failed (rc={result.returncode}).\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
        assert result.stdout.strip() == "OK", (
            f"unexpected probe stdout: {result.stdout!r}"
        )
    finally:
        probe_path.unlink(missing_ok=True)