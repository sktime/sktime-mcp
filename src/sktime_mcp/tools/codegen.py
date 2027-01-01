"""Export the steps behind a handle as a plain sktime script."""

from typing import Any

from sktime_mcp.core.calls import CallError, guarded
from sktime_mcp.core.history import get_history
from sktime_mcp.core.store import get_store


def export_code_tool(handle: str) -> dict[str, Any]:
    """Every recorded step that ``handle`` depends on, as runnable Python.

    The response has ``code``, and ``warnings`` if a step could not be written as code.
    """

    def work() -> dict[str, Any]:
        get_store().get(handle)  # a clear error for a missing handle
        code, warnings = get_history().script_for(handle)
        if not code:
            raise CallError(warnings[0])
        response = {"success": True, "handle": handle, "code": code}
        return {**response, "warnings": warnings} if warnings else response

    return guarded(work, collect=False)
