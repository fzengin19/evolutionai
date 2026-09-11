"""Load the lane's `code/` directory as an importable package.

The directory MUST be called `code/` -- the experiment-lane convention -- and
`code` is also a standard-library module name, so putting the lane root on
`sys.path` would shadow it for the whole process. The package is loaded from
its path under an unambiguous name instead. Nothing outside this lane is put
on the import path.
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

PACKAGE_NAME = "binding_microscope"
_LANE_ROOT = pathlib.Path(__file__).resolve().parent.parent
_CODE_DIR = _LANE_ROOT / "code"


def _load() -> None:
    if PACKAGE_NAME in sys.modules:
        return
    spec = importlib.util.spec_from_file_location(
        PACKAGE_NAME,
        _CODE_DIR / "__init__.py",
        submodule_search_locations=[str(_CODE_DIR)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE_NAME] = module
    spec.loader.exec_module(module)


_load()

from binding_microscope import corpus as corpus_module  # noqa: E402
from binding_microscope import generate as generate_module  # noqa: E402
from binding_microscope import oracle as oracle_module  # noqa: E402
from binding_microscope import padding as padding_module  # noqa: E402
from binding_microscope import serialize as serialize_module  # noqa: E402
from binding_microscope import shortcuts as shortcuts_module  # noqa: E402


LANE_ROOT = _LANE_ROOT


@pytest.fixture(scope="session")
def corpus():
    return corpus_module


@pytest.fixture(scope="session")
def oracle():
    return oracle_module


@pytest.fixture(scope="session")
def serializer():
    return serialize_module


@pytest.fixture(scope="session")
def small_config():
    """The contract's shape at a size a test suite can afford.

    Only the stream SIZES shrink. Every rule the invariants check -- the block
    split, the distractor structure, the donor conditions, the attempt bounds,
    the symbol floor's definition -- is the frozen one, because a test that
    relaxes a rule to pass is not testing the rule.
    """
    return corpus_module.GeneratorConfig(
        pairs_per_evaluation_cell=40,
        training_scenes=4_000,
        calibration_training_scenes=400,
        calibration_holdout_scenes=200,
        symbol_floor=20,
    )


@pytest.fixture(scope="session")
def emitted(tmp_path_factory, small_config):
    out = tmp_path_factory.mktemp("emitted")
    manifest = generate_module.generate(out, small_config)
    return out, manifest


@pytest.fixture(scope="session")
def padding():
    return padding_module


@pytest.fixture(scope="session")
def shortcuts():
    return shortcuts_module


@pytest.fixture(scope="session")
def corpus_dir():
    """The generated corpus, or a skip -- the invariant suite never needs it."""
    where = _LANE_ROOT / "results" / "corpus"
    if not (where / "dev.jsonl").exists():
        pytest.skip("the contract-size corpus is not on this machine")
    return where
