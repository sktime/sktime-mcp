"""The datasets that sktime ships or downloads, and the options each one takes."""

import inspect
from typing import Any

_READERS = "load_from_"


def dataset_loaders() -> list[dict[str, Any]]:
    """Entries for sktime's dataset loaders, such as ``airline``. Nothing is loaded.

    ``name`` is the name that ``load_data`` takes, and ``options`` are the arguments of
    the loader.
    """
    from sktime_mcp.registry.namespace import public_functions

    loaders = []
    for name, entries in sorted(public_functions().items()):
        module, function = entries[0]
        if not name.startswith("load_") or not module.startswith("sktime.datasets"):
            continue
        options = list(inspect.signature(function).parameters)
        if name.startswith(_READERS) or "full_file_path_and_name" in options:
            continue
        loaders.append(
            {
                "name": name.removeprefix("load_"),
                "task": "dataset",
                "kind": "loader",
                "module": f"{module}.{name}",
                "summary": (inspect.getdoc(function) or "").strip().split("\n")[0],
                "options": options,
            }
        )
    return loaders
