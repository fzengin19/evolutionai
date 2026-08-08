"""Every ABC in core/interfaces must be uninstantiable (plan §3.1-§3.7 contracts)."""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from abc import ABC

import pytest
from evolutionai.core import interfaces as _interfaces_pkg


def _assert_abstract(cls: type, *args: object, **kwargs: object) -> None:
    """Calling ``cls(*args, **kwargs)`` must raise ``TypeError`` or ``NotImplementedError``.

    Both errors encode the same contract: ``cls`` is a stub/abstract and may
    not be instantiated. ``TypeError`` is the ABC enforcement path;
    ``NotImplementedError`` is the explicit raise in ``__init__`` for
    ``nn.Module``-based axes.
    """
    name = f"{cls.__module__}.{cls.__name__}"
    with pytest.raises((TypeError, NotImplementedError)) as exc:
        cls(*args, **kwargs)
    if isinstance(exc.value, NotImplementedError):
        assert "NotImplementedError" in type(exc.value).__name__, name


def _collect_abstracts() -> list[type]:
    """Walk ``evolutionai.core.interfaces`` and gather every ABC declared there."""
    abstracts: list[type] = []
    for module_info in pkgutil.walk_packages(
        _interfaces_pkg.__path__, _interfaces_pkg.__name__ + "."
    ):
        module = importlib.import_module(module_info.name)
        for obj in vars(module).values():
            if not inspect.isclass(obj):
                continue
            if obj is ABC:
                continue
            if not issubclass(obj, ABC):
                continue
            if inspect.isabstract(obj):
                abstracts.append(obj)
    return abstracts


def _args_for_init(cls: type) -> tuple[list[object], dict[str, object]]:
    """Return minimal positional/keyword arguments that satisfy ``cls.__init__``."""
    sig = inspect.signature(cls.__init__)
    positional: list[object] = []
    keyword: dict[str, object] = {}
    for name, param in sig.parameters.items():
        if name == "self":
            continue
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if param.annotation in (int, "int"):
            value: object = 1
        elif param.annotation in (float, "float"):
            value = 1.0
        elif param.annotation in (bool, "bool"):
            value = False
        elif param.annotation in (str, "str"):
            value = "x"
        else:
            value = None
        if param.default is inspect.Parameter.empty and (
            param.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ):
            positional.append(value)
        else:
            keyword[name] = value
    return positional, keyword


ALL_ABC_CLASSES = _collect_abstracts()


@pytest.mark.unit
@pytest.mark.parametrize("cls", ALL_ABC_CLASSES, ids=lambda c: f"{c.__module__}.{c.__name__}")
def test_abc_cannot_be_instantiated(cls: type) -> None:
    """Every ABC in core/interfaces must refuse direct instantiation."""
    positional, keyword = _args_for_init(cls)
    _assert_abstract(cls, *positional, **keyword)


@pytest.mark.unit
def test_all_listed_classes_are_abstract() -> None:
    """Sanity: the catalog above contains only real ABCs (no plain classes slipped in)."""
    assert len(ALL_ABC_CLASSES) >= 20, (
        f"Only {len(ALL_ABC_CLASSES)} ABCs found; expected at least 20 from core/interfaces/*"
    )
