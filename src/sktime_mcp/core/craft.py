"""sktime's ``craft`` with extra names, on every supported sktime version."""

import importlib
import inspect
import threading
from contextlib import suppress
from typing import Any

_LEGACY_LOCK = threading.RLock()


def refresh_installed_packages() -> None:
    """Let sktime notice packages installed since the server started."""
    importlib.invalidate_caches()
    with suppress(ImportError, AttributeError):
        from sktime.utils.dependencies._dependencies import _get_installed_packages_private

        _get_installed_packages_private.cache_clear()


def shorthands() -> set[str]:
    """Short names that only ``craft`` knows. sktime has them since 1.3."""
    try:
        from sktime.registry._namespace import _namespace_shorthands
    except ImportError:
        return set()
    return set(_namespace_shorthands())


def craft(spec: str, namespace: dict[str, Any]) -> Any:
    """Build the object ``spec`` describes, with ``namespace`` added to sktime's names."""
    import sktime.registry._craft as craft_module
    from sktime.registry import craft as sktime_craft

    refresh_installed_packages()
    if "namespace_plugin" in inspect.signature(sktime_craft).parameters:
        return sktime_craft(spec, namespace_plugin=namespace)

    # sktime before 1.3 builds the names from this module global. Replace it for
    # the duration of the call, one call at a time.
    with _LEGACY_LOCK:
        original = craft_module.all_estimators

        def with_namespace(*args, **kwargs):
            return [*original(*args, **kwargs), *namespace.items()]

        craft_module.all_estimators = with_namespace
        try:
            return sktime_craft(spec)
        finally:
            craft_module.all_estimators = original
