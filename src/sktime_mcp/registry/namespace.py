"""Every public sktime name, and where to import it from.

``sktime.registry.all_estimators`` lists the objects sktime registers. A person
writing code can also import classes and functions that are not registered, such
as ``ForecastingHorizon``, ``ForecastingBenchmark`` or
``temporal_train_test_split``. This module finds all of them, so that a spec or
a function call can use any name a person could import.
"""

import contextlib
import importlib
import io
import logging
import pkgutil
import re
import warnings
from functools import lru_cache
from types import FunctionType
from typing import Any

logger = logging.getLogger(__name__)

# sktime.forecasting.model_selection still offers deprecated copies of the
# splitters, which would only make the real names in sktime.split ambiguous.
_DEPRECATED_COPIES = ("sktime.forecasting.model_selection", "sktime.split")
_DOTTED = re.compile(r"^sktime(?:\.[A-Za-z]\w*)+$")
# Names that sktime functions and benchmarks expect from scikit-learn, for
# example ``KFold`` as ``cv`` or ``accuracy_score`` as ``scoring``.
_SKLEARN_MODULES = ("sklearn.model_selection", "sklearn.metrics")
_LIBRARIES = {"np": "numpy", "numpy": "numpy", "pd": "pandas", "pandas": "pandas"}


class UnknownNameError(LookupError):
    """The name is not a public sktime name, or it is ambiguous."""


def _is_public_module(name: str) -> bool:
    parts = name.split(".")[1:]
    return not any(p.startswith(("_", "test")) or p in ("tests", "libs") for p in parts)


def _public_members(module: Any) -> dict[str, Any]:
    """Classes and functions a module offers: its ``__all__`` plus its own definitions.

    Some public functions, such as ``plot_lags``, are missing from ``__all__``.
    """
    # Some sktime versions list the object itself in __all__ instead of its name.
    names = {getattr(n, "__name__", n) for n in getattr(module, "__all__", ())}
    names |= {
        n for n, obj in vars(module).items() if getattr(obj, "__module__", None) == module.__name__
    }
    members = {}
    for name in names:
        obj = getattr(module, name, None)
        if name.startswith("_") or not isinstance(obj, (type, FunctionType)):
            continue
        members[name] = obj
    return members


@lru_cache(maxsize=1)
def registered_objects() -> dict[str, type]:
    """Name to class for every object in sktime's registry."""
    from sktime.registry import all_estimators

    return dict(all_estimators())


@lru_cache(maxsize=1)
def public_index() -> dict[str, list[tuple[str, Any]]]:
    """Name to ``[(module, object), ...]`` for every public sktime class and function.

    Each distinct object appears once, under the shortest module path that lists
    it in ``__all__``. A name with more than one entry is ambiguous.
    """
    import sktime

    splitters = importlib.import_module(_DEPRECATED_COPIES[1])
    found: dict[str, dict[int, tuple[tuple, str, Any]]] = {}
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        for info in pkgutil.walk_packages(sktime.__path__, "sktime.", onerror=lambda _: None):
            if not _is_public_module(info.name):
                continue
            try:
                module = importlib.import_module(info.name)
            except Exception as e:  # a module may need a package that is not installed
                logger.debug("Skipped %s: %s", info.name, e)
                continue
            exported = set(getattr(module, "__all__", ()))
            for name, obj in _public_members(module).items():
                if info.name == _DEPRECATED_COPIES[0] and hasattr(splitters, name):
                    continue
                catch_all = info.name.endswith(".all")
                rank = (name not in exported, catch_all, info.name.count("."), info.name)
                known = found.setdefault(name, {}).get(id(obj))
                if known is None or rank < known[0]:
                    found[name][id(obj)] = (rank, info.name, obj)
    return {
        name: [(module, obj) for _, module, obj in sorted(entries.values(), key=lambda e: e[0])]
        for name, entries in found.items()
    }


def public_functions() -> dict[str, list[tuple[str, FunctionType]]]:
    """The functions in :func:`public_index`, excluding classes."""
    functions = {}
    for name, entries in public_index().items():
        kept = [(m, obj) for m, obj in entries if isinstance(obj, FunctionType)]
        if kept:
            functions[name] = kept
    return functions


def _from_path(path: str) -> tuple[str, Any]:
    """Resolve ``sktime.module.name``. Only public sktime modules are imported."""
    module_name, _, attr = path.rpartition(".")
    if not _DOTTED.match(path) or not _is_public_module(path):
        raise UnknownNameError(f"'{path}' is not a public sktime path.")
    try:
        module = importlib.import_module(module_name)
    except ImportError as e:
        raise UnknownNameError(f"'{path}' cannot be imported: {e}") from e
    obj = getattr(module, attr, None)
    if not isinstance(obj, (type, FunctionType)) or not obj.__module__.startswith("sktime"):
        raise UnknownNameError(f"'{module_name}' has no public class or function '{attr}'.")
    return module_name, obj


def find(name: str) -> tuple[str, Any]:
    """Return ``(module, object)`` for a public sktime name or full dotted path."""
    if "." in name:
        return _from_path(name)
    entries = public_index().get(name, [])
    if len(entries) == 1:
        return entries[0]
    if len(entries) > 1:
        paths = ", ".join(f"{module}.{name}" for module, _ in entries)
        raise UnknownNameError(f"'{name}' exists in several places. Use one of: {paths}.")
    if name in registered_objects():
        cls = registered_objects()[name]
        return cls.__module__, cls
    import difflib

    close = difflib.get_close_matches(name, [*public_index(), *registered_objects()], n=3)
    hint = f" Did you mean: {', '.join(close)}?" if close else ""
    raise UnknownNameError(f"sktime has no public name '{name}'.{hint}")


def find_function(name: str) -> tuple[str, FunctionType]:
    """Like :func:`find`, for functions only."""
    module, obj = find(name)
    if isinstance(obj, type):
        raise UnknownNameError(
            f"'{name}' is a class, not a function. Create it with instantiate('{name}(...)')."
        )
    return module, obj


def spec_namespace(names: set[str]) -> dict[str, Any]:
    """Objects for the ``names`` in a spec that ``craft`` cannot resolve by itself."""
    namespace = {n: importlib.import_module(_LIBRARIES[n]) for n in names if n in _LIBRARIES}
    rest = {n for n in names - namespace.keys() if n not in registered_objects()}
    for name in rest:
        entries = public_index().get(name, [])
        if len(entries) == 1:
            namespace[name] = entries[0][1]
        elif not entries:
            for module_name in _SKLEARN_MODULES:
                module = importlib.import_module(module_name)
                if name in module.__all__:
                    namespace[name] = getattr(module, name)
                    break
    return namespace


def import_line(name: str) -> str | None:
    """The import a person would write to use ``name``, or None if it is unknown."""
    import sklearn.utils

    if name in _LIBRARIES:
        library = _LIBRARIES[name]
        return f"import {library}" + (f" as {name}" if name != library else "")
    entries = public_index().get(name, [])
    if name in registered_objects():
        cls = registered_objects()[name]
        module = next((m for m, obj in entries if obj is cls), cls.__module__)
        return f"from {module} import {name}"
    if len(entries) == 1:
        return f"from {entries[0][0]} import {name}"
    for module_name in _SKLEARN_MODULES:
        if name in importlib.import_module(module_name).__all__:
            return f"from {module_name} import {name}"
    for found, cls in sklearn.utils.all_estimators():
        if found == name:
            parts = cls.__module__.split(".")
            for end in range(1, len(parts) + 1):
                module = importlib.import_module(".".join(parts[:end]))
                if getattr(module, name, None) is cls:
                    return f"from {module.__name__} import {name}"
    return None
