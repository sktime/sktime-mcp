"""Run sktime: build objects, call methods, call functions.

Every tool that reaches sktime goes through :func:`run`. It calls sktime with
the arguments as given, stores the result under a handle, records the step, and
reports what sktime returned or raised. It makes no decision that sktime makes.
"""

import inspect
import logging
import threading
import warnings
from collections.abc import Callable
from typing import Any

from sktime_mcp.core import results
from sktime_mcp.core.arguments import Source, resolve_call, resolve_spec
from sktime_mcp.core.environment import (
    install_command,
    install_hint,
    missing_in,
    notice_new_packages,
)
from sktime_mcp.core.history import changes_object, get_history
from sktime_mcp.core.jobs import JOB_THREADS
from sktime_mcp.core.store import check_name, get_store, is_data, is_sktime_object
from sktime_mcp.redaction import RedactingFilter

logger = logging.getLogger(__name__)
logger.addFilter(RedactingFilter())

# Python's warning filters and matplotlib's current figure belong to the whole
# process, so calls that use them run one at a time.
_ONE_AT_A_TIME = threading.RLock()
# Tuples up to this length are stored as separate handles, as in ``a, b = f()``.
MAX_UNPACK = 10
_ALLOWED_DUNDERS = frozenset({"__call__", "__len__", "__repr__", "__str__", "__getitem__"})
# Python hides these unless asked, so a person would not see them either.
_QUIET_WARNINGS = (DeprecationWarning, PendingDeprecationWarning, ImportWarning, ResourceWarning)


class CallError(ValueError):
    """The request cannot be carried out. The message goes to the client as is."""


def failure(error: Exception) -> dict[str, Any]:
    """The response for a call that raised."""
    message = str(error) or type(error).__name__
    if isinstance(error, KeyError) and error.args:
        message = f"KeyError: {error.args[0]}"
    response: dict[str, Any] = {
        "success": False,
        "error": message,
        "error_type": type(error).__name__,
    }
    if isinstance(error, ModuleNotFoundError) or "pip install" in message:
        response["hint"] = install_hint(message)
    elif words := getattr(error, "passed_as_text", None):
        names = ", ".join(repr(w) for w in words)
        response["hint"] = f"There is no handle called {names}, so it was passed on as text."
    return response


def _is_plain(value: Any) -> bool:
    import numpy as np

    return value is None or isinstance(value, (bool, int, float, str, np.generic))


def _store_result(
    value: Any, assign_to: str | list[str] | None
) -> tuple[dict[str, Any], list[str], bool]:
    """Store a result. Returns its description, the handles, and whether it was unpacked."""
    store = get_store()
    if isinstance(assign_to, list):
        items = list(value) if isinstance(value, (tuple, list)) else None
        if items is None or len(items) != len(assign_to):
            count = "one value" if items is None else f"{len(items)} values"
            raise CallError(f"assign_to has {len(assign_to)} names, but sktime returned {count}.")
        names = [store.put(item, name) for item, name in zip(items, assign_to, strict=True)]
    elif isinstance(value, tuple) and assign_to is None and 0 < len(value) <= MAX_UNPACK:
        items, names = list(value), [store.put(item) for item in value]
    else:
        if _is_plain(value) and assign_to is None:
            return {"type": type(value).__name__, "value": results.to_json(value)}, [], False
        name = store.put(value, assign_to)
        return results.show(value), [name], False
    described = [{"handle": n, **results.show(i)} for n, i in zip(names, items, strict=True)]
    return {"type": "tuple", "items": described}, names, True


def _supplies_fh(bound: Callable[..., Any], args: list[Any], kwargs: dict[str, Any]) -> bool:
    """Whether a call passes a forecasting horizon.

    A forecaster remembers the horizon it was last asked to predict at, so a
    predict call with ``fh`` changes what a later plain ``predict()`` returns.
    Exported code has to keep such a call, or replaying it forecasts other
    time points than the session did.
    """
    if kwargs.get("fh") is not None:
        return True
    try:
        parameters = list(inspect.signature(bound).parameters)
    except (TypeError, ValueError):
        return False
    return (
        "fh" in parameters
        and len(args) > parameters.index("fh")
        and args[parameters.index("fh")] is not None
    )


def check_targets(assign_to: str | list[str] | None) -> None:
    """Reject unusable names before any work is done."""
    for name in assign_to if isinstance(assign_to, list) else [assign_to]:
        if name is not None:
            check_name(name)


def run(
    function: Callable[..., Any],
    args: list[Any],
    kwargs: dict[str, Any],
    source: Source,
    *,
    assign_to: str | list[str] | None = None,
    target: str | None = None,
    changes: bool = False,
    imports: set[str] | None = None,
) -> dict[str, Any]:
    """Call ``function`` and turn the outcome into a response.

    ``target`` is the handle whose method is being called, if any. When the
    method returns the object itself, as ``fit`` does, the response points back
    to that handle and no new one is made.
    """
    store = get_store()
    owner = store.get(target) if target else None
    try:
        value = function(*args, **kwargs)
    except Exception as e:
        if source.words:
            e.passed_as_text = source.words
        raise
    if inspect.isgenerator(value) or type(value).__name__ in ("zip", "map", "filter"):
        value, source = list(value), Source(f"list({source.code})", source.handles, source.names)

    figure = results.find_figure(value)
    # Every handle of the object sees the change, not only the one that was used.
    changed = set(store.names_of(owner)) if target and changes else set()
    if owner is not None and value is owner and assign_to in (None, target):
        get_history().add_call(source, [], changes={target, *changed}, imports=imports)
        return {"success": True, "handle": target, "result": results.describe(value)}

    described, names, unpacked = _store_result(value, assign_to)
    get_history().add_call(source, names, changes=changed, unpack=unpacked, imports=imports)
    response: dict[str, Any] = {"success": True}
    if len(names) == 1 and not unpacked:
        response["handle"] = names[0]
    response["result"] = described
    if figure is not None:
        import matplotlib.pyplot as plt

        plt.close(figure)
        response["image_format"] = "png"
        response["image_base64"] = results.render(figure)
    return response


def guarded(operation: Callable[[], dict[str, Any]], *, collect: bool = True) -> dict[str, Any]:
    """Run ``operation``, reporting errors and the warnings sktime gave."""
    if not collect:
        try:
            notice_new_packages()
            return operation()
        except Exception as e:
            logger.error("%s: %s", type(e).__name__, e, exc_info=True)
            return failure(e)
    caught: dict[str, None] = {}

    def note(message, category, filename, lineno, file=None, line=None):
        if threading.current_thread().name.startswith(JOB_THREADS):
            # Python's warning handling is shared, but this is not from our call.
            logger.warning("Background job: %s: %s", category.__name__, message)
        elif not issubclass(category, _QUIET_WARNINGS):
            caught[f"{category.__name__}: {message}"] = None

    with _ONE_AT_A_TIME, warnings.catch_warnings():
        warnings.simplefilter("default")
        warnings.showwarning = note
        response = guarded(operation, collect=False)
    messages = list(caught)
    if messages:
        response["warnings"] = messages[:10]
    return response


def instantiate(spec: str, assign_to: str | None = None) -> dict[str, Any]:
    """Build an object from a spec and store it."""
    check_targets(assign_to)
    store = get_store()
    resolved = resolve_spec(spec, store)
    value = resolved.value
    if isinstance(value, type):
        raise CallError(
            f"'{spec}' names the class {value.__name__} but does not create one. "
            f"Call it with its parameters, such as '{value.__name__}()'."
        )
    if not is_sktime_object(value) and not is_data(value):
        raise CallError(
            f"The spec gave a {type(value).__name__}, not an sktime object. Use a spec such as "
            "'NaiveForecaster(sp=12)' or 'Detrender() * ARIMA()'."
        )
    name = store.put(value, assign_to)
    get_history().add_call(resolved.source, [name])
    response = {"success": True, "handle": name, "result": results.show(value)}
    if missing := missing_in(value):
        # sktime creates the object all the same, and complains one package at a time in fit.
        response["hint"] = (
            f"Before this can run, it needs packages that are missing here: {', '.join(missing)}. "
            f"Install all of them with: {install_command(*missing)}"
        )
    return response


def call_method(
    handle: str,
    method: str,
    args: list[Any] | None = None,
    kwargs: dict[str, Any] | None = None,
    assign_to: str | list[str] | None = None,
) -> dict[str, Any]:
    """Call ``method`` on a stored object, or read an attribute."""
    check_targets(assign_to)
    store = get_store()
    obj = store.get(handle)
    if method.startswith("_") and method not in _ALLOWED_DUNDERS:
        raise CallError(f"'{method}' is private. Only public methods can be called.")

    lock = store.lock(obj)
    # Waiting here could block the caller for as long as a background fit takes.
    if not lock.acquire(blocking=False):
        raise CallError(f"'{handle}' is busy with another call. Try again when it has finished.")
    try:
        if not hasattr(obj, method):
            raise CallError(f"{type(obj).__name__} has no method or attribute '{method}'.")
        bound = getattr(obj, method)
        if not callable(bound) or is_sktime_object(bound) or is_data(bound):
            if args or kwargs:
                raise CallError(f"'{method}' is an attribute, so it takes no arguments.")
            source = Source(f"{handle}.{method}", {handle})
            return run(lambda: bound, [], {}, source, assign_to=assign_to)
        positional, named, inner = resolve_call(args, kwargs, store)
        call = handle if method == "__call__" else f"{handle}.{method}"
        code = f"{call}({inner.code})"
        source = Source(code, {handle, *inner.handles}, inner.names, inner.words)
        return run(
            bound,
            positional,
            named,
            source,
            assign_to=assign_to,
            target=handle,
            changes=changes_object(method) or _supplies_fh(bound, args or [], kwargs or {}),
        )
    finally:
        lock.release()


def call_function(
    name: str,
    args: list[Any] | None = None,
    kwargs: dict[str, Any] | None = None,
    assign_to: str | list[str] | None = None,
) -> dict[str, Any]:
    """Call a public sktime function by name or dotted path."""
    from sktime_mcp.registry.namespace import find_function

    check_targets(assign_to)
    module, function = find_function(name)
    positional, named, inner = resolve_call(args, kwargs, get_store())
    short = alias = name.rpartition(".")[2]
    targets = assign_to if isinstance(assign_to, list) else [assign_to]
    if short in targets or short in get_store():
        # A handle has the function's name, so the exported script needs another one.
        alias = f"_{short}"
    return run(
        function,
        positional,
        named,
        Source(f"{alias}({inner.code})", inner.handles, inner.names, inner.words),
        assign_to=assign_to,
        imports={f"from {module} import {short}" + (f" as {alias}" if alias != short else "")},
    )
