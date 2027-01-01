"""Cross-validate with sktime's own ``evaluate`` functions."""

import inspect
from typing import Any

from sktime_mcp.core import calls
from sktime_mcp.core.arguments import Resolved, Source, resolve, resolve_spec
from sktime_mcp.core.store import get_store
from sktime_mcp.tools._run import execute


def evaluate_functions() -> dict[str, tuple[str, Any]]:
    """sktime's ``evaluate`` functions, by the type of estimator each one takes.

    The first parameter names the type, such as ``forecaster``, so a new
    ``evaluate`` in sktime is found without a change here.
    """
    from sktime_mcp.registry.namespace import public_functions

    return {
        next(iter(inspect.signature(function).parameters)): (module, function)
        for module, function in public_functions()["evaluate"]
    }


def _object(value: Any) -> Resolved:
    """Resolve an argument that is never a plain string: a handle, else a spec."""
    store = get_store()
    if isinstance(value, str) and value not in store and not store.looks_generated(value):
        return resolve_spec(value, store)
    if isinstance(value, list):
        items = [_object(v) for v in value]
        source = Source("[" + ", ".join(i.source.code for i in items) + "]")
        for item in items:
            source.handles |= item.source.handles
            source.names |= item.source.names
        return Resolved([i.value for i in items], source)
    return resolve(value, store)


def _evaluate(
    estimator: str, objects: dict[str, Any], kwargs: dict[str, Any], assign_to: str | None
) -> dict[str, Any]:
    from sktime.registry import scitype

    calls.check_targets(assign_to)
    store = get_store()
    instance = store.get(estimator)
    kind = scitype(instance)
    functions = evaluate_functions()
    if kind not in functions:
        raise calls.CallError(
            f"sktime has no evaluate function for a {kind}. It has one for: "
            f"{', '.join(sorted(functions))}."
        )
    module, function = functions[kind]

    resolved = {
        "y": None if objects["y"] is None else resolve({"$handle": objects["y"]}, store),
        "X": None if objects["X"] is None else resolve({"$handle": objects["X"]}, store),
        "cv": None if objects["cv"] is None else _object(objects["cv"]),
        "scoring": None if objects["scoring"] is None else _object(objects["scoring"]),
        **{k: resolve(v, store) for k, v in kwargs.items()},
    }
    resolved = {k: v for k, v in resolved.items() if v is not None}
    source = Source(
        ", ".join([estimator, *(f"{k}={v.source.code}" for k, v in resolved.items())]),
        {estimator}.union(*(v.source.handles for v in resolved.values())),
        set().union(*(v.source.names for v in resolved.values())),
    )
    source.code = f"evaluate({source.code})"
    # Two evaluate functions in one script would hide each other.
    if kind != "forecaster":
        source.code = source.code.replace("evaluate(", f"evaluate_{kind}(", 1)
        imports = {f"from {module} import evaluate as evaluate_{kind}"}
    else:
        imports = {f"from {module} import evaluate"}
    response = calls.run(
        function,
        [instance],
        {k: v.value for k, v in resolved.items()},
        source,
        assign_to=assign_to,
        imports=imports,
    )
    return {**response, "function": f"{module}.evaluate"}


def evaluate_tool(
    estimator: str,
    y: str | None = None,
    X: str | None = None,
    cv: Any = None,
    scoring: Any = None,
    kwargs: dict[str, Any] | None = None,
    assign_to: str | None = None,
    run_async: bool = False,
) -> dict[str, Any]:
    """Cross-validate an estimator with sktime's ``evaluate`` function for its type.

    Parameters
    ----------
    estimator, y, X : str
        Handles.
    cv : str, dict or int, optional
        Splitter, as a handle or a spec.
    scoring : str, dict or list, optional
        Metric or metrics, as handles or specs. sktime's default if left out.
    kwargs : dict, optional
        Other arguments of sktime's function.
    assign_to : str, optional
        Name for the results table.
    run_async : bool
        Run in the background and return a ``job_id``.

    Returns
    -------
    dict
        sktime's table with one row per fold, and its handle, or ``error``.
    """
    objects = {"y": y, "X": X, "cv": cv, "scoring": scoring}
    return execute(
        lambda: _evaluate(estimator, objects, kwargs or {}, assign_to),
        run_async=run_async,
        job_type="evaluate",
        description=estimator,
    )
