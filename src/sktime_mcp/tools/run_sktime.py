"""Build sktime objects, and call their methods and sktime's functions."""

from typing import Any

from sktime_mcp.core import calls
from sktime_mcp.tools._run import execute


def instantiate_tool(spec: str, assign_to: str | None = None) -> dict[str, Any]:
    """Build an object from a spec."""
    return calls.guarded(lambda: calls.instantiate(spec, assign_to))


def call_method_tool(
    handle: str,
    method: str,
    args: list[Any] | None = None,
    kwargs: dict[str, Any] | None = None,
    assign_to: str | list[str] | None = None,
    run_async: bool = False,
) -> dict[str, Any]:
    """Call a method of a stored object, or read one of its attributes."""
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
    """Call a public sktime function."""
    return execute(
        lambda: calls.call_function(function, args, kwargs, assign_to),
        run_async=run_async,
        job_type="call_function",
        description=function,
    )


def get_fitted_params_tool(
    handle: str, deep: bool = True, assign_to: str | None = None
) -> dict[str, Any]:
    """The fitted parameters of an estimator."""
    kwargs = None if deep else {"deep": False}
    return calls.guarded(
        lambda: calls.call_method(handle, "get_fitted_params", None, kwargs, assign_to)
    )
