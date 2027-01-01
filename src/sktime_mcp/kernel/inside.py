"""The part of sktime-mcp that runs inside the shared kernel."""

import json
import logging
import platform
import sys
from types import BuiltinFunctionType, FunctionType, MethodType, ModuleType
from typing import Any

from sktime_mcp import __version__
from sktime_mcp.core.history import get_history
from sktime_mcp.core.jobs import get_job_manager
from sktime_mcp.core.results import to_json
from sktime_mcp.core.store import HandleStore, get_store, is_data, is_sktime_object, set_store

logger = logging.getLogger(__name__)

MIME_TYPE = "application/vnd.sktime-mcp+json"
_CODE = (type, ModuleType, FunctionType, BuiltinFunctionType, MethodType)


class KernelStore(HandleStore):
    """Handles that are the variables of this kernel.

    Nothing is ever evicted, because the variables are not the server's own.
    """

    shared = True

    def __init__(self, shell: Any):
        super().__init__()
        self._shell = shell
        self._objects = shell.user_ns

    def _known(self, name: str) -> bool:
        if name.startswith("_") or name not in self._objects:
            return False
        # IPython's own names, such as In, Out and exit, unless they were replaced.
        hidden = self._shell.user_ns_hidden
        return name not in hidden or self._objects[name] is not hidden[name]

    def __contains__(self, name: object) -> bool:
        # An argument such as "mean" should stay text when the kernel has a
        # function of that name. Specs and $handle can still use the function.
        return (
            isinstance(name, str)
            and self._known(name)
            and (name in self._created or not isinstance(self._objects[name], _CODE))
        )

    def _touch(self, name: str) -> None:
        pass

    def _make_room(self) -> None:
        pass

    def names(self) -> list[str]:
        """Data, sktime objects and results of tools. Other variables are left out."""
        return [
            name
            for name, obj in list(self._objects.items())
            if name in self and (name in self._created or is_data(obj) or is_sktime_object(obj))
        ]


class Response:
    """Carries a JSON text through IPython's display machinery unchanged."""

    def __init__(self, body: Any):
        self._text = json.dumps(body, default=lambda value: to_json(value, 3))

    def _repr_mimebundle_(self, include: Any = None, exclude: Any = None) -> dict[str, str]:
        return {MIME_TYPE: self._text}


def _record_cell(result: Any) -> None:
    info = result.info
    if info is not None and info.store_history and info.raw_cell.strip():
        get_history().add_own_code(info.raw_cell, failed=not result.success)


def attach() -> Response:
    """Make this kernel's variables the handles, and start recording its cells."""
    from IPython import get_ipython

    shell = get_ipython()
    if not get_store().shared:
        set_store(KernelStore(shell))
        for cell in shell.user_ns.get("In", [])[1:]:
            if cell.strip():
                get_history().add_own_code(cell)
        shell.events.register("post_run_cell", _record_cell)
    import sktime

    return Response(
        {
            "sktime": sktime.__version__,
            "sktime_mcp": __version__,
            "python": platform.python_version(),
            "executable": sys.executable,
        }
    )


def run(name: str, arguments: str) -> Response:
    """Run a tool on this kernel's variables. ``arguments`` is JSON."""
    from sktime_mcp.config import settings
    from sktime_mcp.tools.catalog import run_tool

    get_job_manager().cleanup_old_jobs(settings.job_max_age_hours)
    return Response(run_tool(name, json.loads(arguments)))
