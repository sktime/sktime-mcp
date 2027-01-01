"""Build sktime objects, and call their methods and sktime's functions."""

from typing import Any

from sktime_mcp.core import calls
from sktime_mcp.tools._run import execute


def instantiate_tool(spec: str, assign_to: str | None = None) -> dict[str, Any]:
    """Build an sktime object from the Python expression for it.

    Parameters
    ----------
    spec : str
        The expression, such as ``"Detrender() * NaiveForecaster(sp=12)"``. It can use
        stored handles by name. Several lines with imports have to end in a ``return``.
    assign_to : str, optional
        Name for the object. Without it a handle is generated.

    Returns
    -------
    dict
        ``handle`` and a description of the object, or ``error``.
    """
    return calls.guarded(lambda: calls.instantiate(spec, assign_to))


def call_method_tool(
    handle: str,
    method: str,
    args: list[Any] | None = None,
    kwargs: dict[str, Any] | None = None,
    assign_to: str | list[str] | None = None,
    run_async: bool = False,
) -> dict[str, Any]:
    """Call a method of a stored object, or read one of its attributes.

    Parameters
    ----------
    handle : str
        The object.
    method : str
        A public method such as ``"fit"`` or ``"get_fitted_params"``, or an attribute such
        as ``"cutoff"``.
    args, kwargs : list and dict, optional
        Arguments under sktime's own names. Handles are replaced by their objects.
    assign_to : str or list of str, optional
        Name for the result. A list unpacks a tuple.
    run_async : bool
        Run in the background and return a ``job_id``.

    Returns
    -------
    dict
        The result with its handle, and sktime's warnings, or ``error``.
    """
    return execute(
        lambda: calls.call_method(handle, method, args, kwargs, assign_to),
        run_async=run_async,
        job_type="call_method",
        description=f"{handle}.{method}",
    )


def call_function_tool(
    function: str,
    args: list[Any] | None = None,
    kwargs: dict[str, Any] | None = None,
    assign_to: str | list[str] | None = None,
    run_async: bool = False,
) -> dict[str, Any]:
    """Call a public sktime function.

    Parameters
    ----------
    function : str
        Name such as ``"temporal_train_test_split"``, or a dotted path if several modules
        have a function of that name.
    args, kwargs, assign_to, run_async
        As in :func:`call_method_tool`.

    Returns
    -------
    dict
        The result with its handle, and sktime's warnings, or ``error``.
    """
    return execute(
        lambda: calls.call_function(function, args, kwargs, assign_to),
        run_async=run_async,
        job_type="call_function",
        description=function,
    )
