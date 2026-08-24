"""Load the line's `code/` directory as an importable package.

The directory MUST be called `code/` -- that is the project's experiment-lane
convention. But `code` is also a standard-library module name, so putting the
line root on `sys.path` would shadow it for everything in the process. The
package is therefore loaded from its path under an explicit, unambiguous name
instead.

Nothing outside `evolutionai` and this line is ever placed on the import path
(protocol H10a).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

PACKAGE_NAME = "scale1_line"
_LINE_ROOT = Path(__file__).resolve().parent.parent
_CODE_DIR = _LINE_ROOT / "code"


def _load_line_package() -> None:
    if PACKAGE_NAME in sys.modules:
        return
    spec = importlib.util.spec_from_file_location(
        PACKAGE_NAME,
        _CODE_DIR / "__init__.py",
        submodule_search_locations=[str(_CODE_DIR)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load the line package from {_CODE_DIR}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE_NAME] = module
    spec.loader.exec_module(module)


_load_line_package()

# The frozen expectations live under the test tree and are plain data.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
