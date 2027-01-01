"""List sktime's datasets and the data in memory."""

import inspect
from typing import Any

from sktime_mcp.core.results import describe
from sktime_mcp.core.store import get_store, is_data

_READERS = "load_from_"


def dataset_loaders() -> dict[str, list[str]]:
    """Dataset loader name to the parameters it takes. Nothing is loaded."""
    from sktime_mcp.registry.namespace import public_functions

    loaders = {}
    for name, entries in public_functions().items():
        module, function = entries[0]
        if not name.startswith("load_") or not module.startswith("sktime.datasets"):
            continue
        parameters = list(inspect.signature(function).parameters)
        if not name.startswith(_READERS) and "full_file_path_and_name" not in parameters:
            loaders[name.removeprefix("load_")] = parameters
    return dict(sorted(loaders.items()))


def dataset_classes() -> dict[str, dict[str, Any]]:
    """Registered dataset classes, with their task and parameters."""
    from sktime.registry import all_estimators

    classes = {}
    for name, cls in all_estimators(estimator_types="dataset"):
        tag = cls.get_class_tag("object_type", [])
        kinds = [tag] if isinstance(tag, str) else tag
        task = next((k.removeprefix("dataset_") for k in kinds if k != "dataset"), None)
        classes[name] = {"task": task, "parameters": cls.get_param_names()}
    return classes


def list_available_data_tool(is_demo: bool | None = None) -> dict[str, Any]:
    """sktime's datasets (``is_demo=True``), data handles (``False``), or both."""
    response: dict[str, Any] = {"success": True}
    if is_demo is not False:
        response["datasets"] = dataset_loaders()
        response["dataset_classes"] = dataset_classes()
    if is_demo is not True:
        store = get_store()
        response["handles"] = [
            {"handle": name, **describe(store.get(name))}
            for name in store.names()
            if is_data(store.get(name))
        ]
    return response
