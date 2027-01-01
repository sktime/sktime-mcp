"""
MCP Server for sktime.

Main entry point for the Model Context Protocol server
that exposes sktime's registry and execution capabilities to LLMs.
"""

import asyncio
import copy
import functools
import json
import logging
import os
import sys
from contextlib import asynccontextmanager, suppress
from typing import Any

import jsonschema

from sktime_mcp import __version__

try:
    import numpy as np

    _NUMPY_AVAILABLE = True
except ImportError:
    _NUMPY_AVAILABLE = False

try:
    import pandas as pd

    _PANDAS_AVAILABLE = True
except ImportError:
    _PANDAS_AVAILABLE = False

from mcp.server import Server, ServerRequestContext
from mcp.server.stdio import stdio_server
from mcp.types import (
    CallToolRequestParams,
    CallToolResult,
    ImageContent,
    ListResourcesResult,
    ListResourceTemplatesResult,
    ListToolsResult,
    PaginatedRequestParams,
    ReadResourceRequestParams,
    ReadResourceResult,
    TextContent,
    TextResourceContents,
    Tool,
)

from sktime_mcp.config import settings
from sktime_mcp.kernel.client import (
    Kernel,
    KernelError,
    active_kernel,
    start_kernel_mode,
    stop_kernel_mode,
)
from sktime_mcp.redaction import RedactingFilter, redact_errors, redact_for_logging, redact_text
from sktime_mcp.resources import (
    JSON_MIME_TYPE,
    get_resource_templates,
    get_resources,
    read_resource,
)
from sktime_mcp.tools.catalog import TOOLS, run_tool

# Plots are drawn in worker threads, where a window cannot open.
os.environ["MPLBACKEND"] = "Agg"

# Configure logging to stderr with detailed format
_handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
if settings.log_path:
    _handlers.append(logging.FileHandler(settings.log_path))

logging.basicConfig(
    level=getattr(logging, settings.log_level, logging.WARNING),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=_handlers,
)
logger = logging.getLogger(__name__)
logger.addFilter(RedactingFilter())

_CHARS_PER_TOKEN = 4
# Strings at or below this length are never shortened; the marker alone would
# not save anything worthwhile.
_MIN_STRING_CUT = 32
_STRING_TRUNCATION_MARKER = "...[truncated]"


def _serialized_len(obj: Any) -> int:
    """Length of *obj* as it will be sent on the wire (same dumps settings as call_tool)."""
    return len(json.dumps(obj, indent=2, default=str))


def _format_path(path: tuple) -> str:
    """Render a key/index path such as ``("fold_results", 2, "y_pred")`` as a string."""
    out = ""
    for part in path:
        if isinstance(part, int):
            out += f"[{part}]"
        else:
            out += f".{part}" if out else str(part)
    return out


def _collect_cuttable(obj: Any, path: tuple, out: list[tuple[int, tuple]]) -> None:
    """Collect ``(serialized_size, path)`` for every value that can still be shortened.

    Candidates are lists/dicts with at least two entries and strings longer
    than ``_MIN_STRING_CUT``. The top-level envelope dict itself and its
    ``truncated`` entry are never candidates, so keys such as ``success`` and
    ``error`` are always preserved.
    """
    if isinstance(obj, dict):
        if path and len(obj) >= 2:
            out.append((_serialized_len(obj), path))
        for key, value in obj.items():
            if not path and key == "truncated":
                continue
            _collect_cuttable(value, (*path, key), out)
    elif isinstance(obj, list):
        if len(obj) >= 2:
            out.append((_serialized_len(obj), path))
        for index, value in enumerate(obj):
            _collect_cuttable(value, (*path, index), out)
    elif isinstance(obj, str) and len(obj) > _MIN_STRING_CUT:
        out.append((len(obj) + 2, path))


def _pick_cut_target(candidates: list[tuple[int, tuple]]) -> tuple:
    """Choose which candidate to cut next.

    Starts from the largest candidate, then descends into a direct child while
    that child accounts for more than half of its parent's size. This keeps
    record-like dicts intact (``{"fold": 1, "score": 0.2, "y_pred": [...]}``
    loses entries of ``y_pred`` rather than the ``score`` key) and only cuts a
    parent container when its size is spread across many entries.
    """
    sizes = {path: size for size, path in candidates}
    size, path = max(candidates, key=lambda item: item[0])
    while True:
        children = [
            (child_size, child_path)
            for child_path, child_size in sizes.items()
            if len(child_path) == len(path) + 1 and child_path[: len(path)] == path
        ]
        if not children:
            return path
        child_size, child_path = max(children, key=lambda item: item[0])
        if child_size * 2 <= size:
            return path
        size, path = child_size, child_path


def _get_at(obj: Any, path: tuple) -> Any:
    for part in path:
        obj = obj[part]
    return obj


def _set_at(obj: Any, path: tuple, value: Any) -> None:
    _get_at(obj, path[:-1])[path[-1]] = value


def _shrink(value: Any, keep_fraction: float) -> tuple[Any, int, int]:
    """Return ``(shortened_value, shown, total)`` for a list, dict or string.

    ``keep_fraction`` is the share of the value's serialized size that may
    remain. At least one entry (or character) is removed so that repeated calls
    always make progress.
    """
    total = len(value)
    keep_fraction = min(1.0, max(0.0, keep_fraction))
    if isinstance(value, str):
        keep = int(total * keep_fraction) - len(_STRING_TRUNCATION_MARKER)
        keep = max(0, min(total - 1, keep))
        return value[:keep] + _STRING_TRUNCATION_MARKER, keep, total

    keep = max(1, min(total - 1, int(total * keep_fraction)))
    if isinstance(value, dict):
        return dict(list(value.items())[:keep]), keep, total
    return value[:keep], keep, total


def _apply_response_token_limit(tool_name: str, result: Any) -> Any:
    """Shrink *result* structurally so its JSON serialization fits the token budget.

    Reads ``SKTIME_MCP_MAX_RESPONSE_TOKENS`` (via ``settings``) at call time so
    that live config changes are respected; a limit of 0 (the default) means
    unlimited and returns *result* unchanged.

    When the serialized response exceeds the budget, the largest list/dict/string
    values are progressively capped (keeping the first N entries or characters)
    until the response fits or nothing more can be cut. The envelope dict itself
    is never cut, so ``success`` and the other top-level keys are preserved and
    the response is always valid JSON. A ``truncated`` object is added with the
    human-readable ``notice`` and a ``fields`` list of
    ``{"field", "shown", "total", "unit"}`` entries describing what was cut.

    The caller's *result* is not mutated.
    """
    from sktime_mcp.config import settings

    max_tokens = settings.max_response_tokens
    if max_tokens <= 0:
        return result  # unlimited

    max_chars = max_tokens * _CHARS_PER_TOKEN
    if _serialized_len(result) <= max_chars:
        return result

    notice = (
        f"[sktime-mcp] Response truncated: output exceeded the SKTIME_MCP_MAX_RESPONSE_TOKENS "
        f"limit of {max_tokens} tokens (tool: {tool_name}). "
        "Increase SKTIME_MCP_MAX_RESPONSE_TOKENS or narrow your query for full results."
    )
    work = copy.deepcopy(result) if isinstance(result, dict) else {"result": copy.deepcopy(result)}
    work.pop("truncated", None)
    records: dict[tuple, dict[str, Any]] = {}
    work["truncated"] = {"notice": notice, "fields": []}

    while True:
        current_size = _serialized_len(work)
        excess = current_size - max_chars
        if excess <= 0:
            break
        candidates: list[tuple[int, tuple]] = []
        _collect_cuttable(work, (), candidates)
        if not candidates:
            break
        path = _pick_cut_target(candidates)
        value = _get_at(work, path)
        # Measure what the value costs inside the whole document (indentation
        # included) so the keep fraction lands close to the budget in one step.
        _set_at(work, path, type(value)())
        cost = max(1, current_size - _serialized_len(work))
        new_value, shown, total = _shrink(value, (cost - excess) / cost)
        _set_at(work, path, new_value)
        record = records.get(path)
        if record is None:
            record = {
                "field": _format_path(path),
                "shown": shown,
                "total": total,
                "unit": "chars" if isinstance(new_value, str) else "items",
            }
            records[path] = record
            work["truncated"]["fields"].append(record)
        else:
            record["shown"] = shown

    return work


# SVG is left as base64 in the JSON body: MCP clients generally render raster images only.
_IMAGE_MIME_TYPES = {"png": "image/png", "webp": "image/webp"}


def _split_image(result: dict) -> tuple[dict, ImageContent | None]:
    """Move an inline raster plot out of the JSON body into an MCP image block."""
    mime_type = _IMAGE_MIME_TYPES.get(result.get("image_format"))
    if mime_type is None or "image_base64" not in result:
        return result, None
    body = {k: v for k, v in result.items() if k != "image_base64"}
    return body, ImageContent(type="image", data=result["image_base64"], mime_type=mime_type)


def _summarize_result(result: Any, response_text: str) -> str:
    """One-line, secret-free summary of a tool result for the INFO log.

    The full (redacted) body is only logged at DEBUG; see ``call_tool``.
    """
    size = len(response_text.encode("utf-8"))
    if isinstance(result, dict):
        success = result.get("success", "n/a")
        keys = ", ".join(str(k) for k in result)
        return f"success={success} keys=[{keys}] bytes={size}"
    return f"type={type(result).__name__} bytes={size}"


def sanitize_for_json(obj, _seen=None):
    """Recursively convert objects to JSON-serializable format.

    Handles:
    - Standard Python scalars and containers (dict, list, tuple, set, frozenset)
    - NumPy integer/float scalars and ndarrays
    - Pandas Timestamp, NaT, NA, Series/DataFrame, Index
    - Arbitrary objects (fallback to str repr)
    - Circular references (returns a placeholder instead of recursing forever)
    """
    if _seen is None:
        _seen = set()

    if isinstance(obj, (dict, list, tuple)) or (
        _PANDAS_AVAILABLE and isinstance(obj, (pd.Series, pd.DataFrame))
    ):
        obj_id = id(obj)
        if obj_id in _seen:
            return "<circular reference>"
        _seen = _seen | {obj_id}

    # --- NumPy types ---
    if _NUMPY_AVAILABLE:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            f = float(obj)
            # JSON has no representation for NaN/Inf — map to null.
            if f != f or f == float("inf") or f == float("-inf"):
                return None
            return f
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return [sanitize_for_json(item, _seen) for item in obj.tolist()]
        if isinstance(obj, np.complexfloating):
            return str(obj)

    # --- Pandas types ---
    if _PANDAS_AVAILABLE:
        if isinstance(obj, pd.Timestamp):
            return obj.isoformat()
        if obj is pd.NaT:
            return None
        # pd.NA
        try:
            if obj is pd.NA:
                return None
        except AttributeError:
            pass
        if isinstance(obj, pd.Series):
            return sanitize_for_json(obj.tolist(), _seen)
        if isinstance(obj, pd.DataFrame):
            return sanitize_for_json(obj.to_dict(orient="records"), _seen)
        if isinstance(obj, pd.Index):
            return [sanitize_for_json(item, _seen) for item in obj.tolist()]

    # --- Standard Python containers ---
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v, _seen) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(item, _seen) for item in obj]
    if isinstance(obj, (set, frozenset)):
        # Sorted for a stable output; mixed-type sets are unsortable, so fall
        # back to arbitrary order rather than stringifying the set (F-49).
        try:
            items = sorted(obj)
        except TypeError:
            items = list(obj)
        return [sanitize_for_json(item, _seen) for item in items]

    # JSON has no non-finite numeric literals, including builtin Python floats.
    if isinstance(obj, float):
        return obj if obj == obj and obj not in (float("inf"), float("-inf")) else None

    # --- Already JSON-safe scalars ---
    if isinstance(obj, (str, int, float, bool, type(None))):
        return obj

    # --- Fallback: objects with __dict__ or anything else ---
    if hasattr(obj, "__dict__"):
        return str(obj)

    # Last resort
    return str(obj)


def get_tools() -> list[Tool]:
    """Return the definitions of all MCP tools exposed by this server."""
    return [entry.definition() for entry in TOOLS.values()]


@functools.cache
def _tools_by_name() -> dict[str, Tool]:
    return {tool.name: tool for tool in get_tools()}


async def list_tools(
    ctx: ServerRequestContext, params: PaginatedRequestParams | None
) -> ListToolsResult:
    """MCP ``tools/list`` handler."""
    return ListToolsResult(tools=get_tools())


# ===================================================================
# Tool dispatcher
# ===================================================================


def _run_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Run a tool where the handles are: in this process, or in the shared kernel."""
    kernel = active_kernel()
    if kernel is None or not TOOLS[name].uses_handles:
        return run_tool(name, arguments)
    return kernel.run_tool(name, arguments)


def _error_result(message: str) -> CallToolResult:
    """Build the structured ``{"success": false, "error": ...}`` error response."""
    body = json.dumps({"success": False, "error": redact_text(message)})
    return CallToolResult(content=[TextContent(type="text", text=body)], is_error=True)


async def call_tool(ctx: ServerRequestContext, params: CallToolRequestParams) -> CallToolResult:
    """MCP ``tools/call`` handler: validate the arguments, then dispatch."""
    name = params.name
    arguments = params.arguments or {}

    import importlib
    import site
    import sys

    # Ensure user site-packages is in sys.path (solves Docker non-root dynamic install issue)
    user_site = site.getusersitepackages()
    if user_site not in sys.path:
        sys.path.append(user_site)

    # Invalidate import caches so newly installed packages are immediately visible
    importlib.invalidate_caches()

    logger.info(f"=== Tool Call: {name} ===")
    if logger.isEnabledFor(logging.INFO):
        logger.info(
            "Arguments: %s",
            json.dumps(redact_for_logging(arguments), indent=2, default=str),
        )

    # mcp 2.x no longer validates arguments against inputSchema before dispatch,
    # so wrongly typed values (e.g. the string "false" for a boolean) are rejected
    # here, before any tool code runs.
    tool = _tools_by_name().get(name)
    if tool is not None:
        try:
            jsonschema.validate(instance=arguments, schema=tool.input_schema)
        except jsonschema.ValidationError as e:
            logger.warning(f"Input validation error for {name}: {e.message}")
            return _error_result(f"Input validation error: {e.message}")

    try:
        if tool is None:
            result = {"success": False, "error": f"Unknown tool: {name}"}
        else:
            # In a thread, so that a long call does not block other requests.
            result = await asyncio.to_thread(_run_tool, name, arguments)

        result, image = _split_image(result)

        sanitized_result = redact_errors(sanitize_for_json(result))
        limited_result = _apply_response_token_limit(name, sanitized_result)
        response_text = json.dumps(limited_result, indent=2, default=str)
        logger.info(
            "=== Result for %s: %s", name, _summarize_result(sanitized_result, response_text)
        )
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "Result body for %s: %s",
                name,
                json.dumps(redact_for_logging(sanitized_result), indent=2, default=str),
            )

        content: list[TextContent | ImageContent] = [TextContent(type="text", text=response_text)]
        if image is not None:
            content.append(image)
        return CallToolResult(content=content)
    except Exception as e:
        logger.exception(f"Error in tool {name}")
        return _error_result(str(e))


async def list_resources(
    ctx: ServerRequestContext, params: PaginatedRequestParams | None
) -> ListResourcesResult:
    """MCP ``resources/list`` handler."""
    return ListResourcesResult(resources=get_resources())


async def list_resource_templates(
    ctx: ServerRequestContext, params: PaginatedRequestParams | None
) -> ListResourceTemplatesResult:
    """MCP ``resources/templates/list`` handler."""
    return ListResourceTemplatesResult(resource_templates=get_resource_templates())


async def read_resource_handler(
    ctx: ServerRequestContext, params: ReadResourceRequestParams
) -> ReadResourceResult:
    """MCP ``resources/read`` handler; failures surface as JSON-RPC errors."""
    body = sanitize_for_json(read_resource(params.uri))
    text = json.dumps(body, indent=2, default=str)
    return ReadResourceResult(
        contents=[TextResourceContents(uri=params.uri, mime_type=JSON_MIME_TYPE, text=text)]
    )


# Constructed after the handlers it binds; ``sktime_mcp.app`` imports this instance.
server = Server(
    "sktime-mcp",
    version=__version__,
    on_list_tools=list_tools,
    on_call_tool=call_tool,
    on_list_resources=list_resources,
    on_list_resource_templates=list_resource_templates,
    on_read_resource=read_resource_handler,
)


# ===================================================================
# Server lifecycle
# ===================================================================


async def _periodic_job_cleanup():
    """Automatically clean up old finished jobs on a timer.

    Settings are re-read on every iteration (so env changes apply live) and
    the whole iteration runs inside the ``try`` so that no single failure,
    whether from config or from the cleanup itself, can end the loop.
    Cancellation (``asyncio.CancelledError``) is not an ``Exception`` and
    still stops the task normally.
    """
    from sktime_mcp.core.jobs import get_job_manager

    while True:
        try:
            await asyncio.sleep(settings.job_cleanup_interval_secs)
            removed = get_job_manager().cleanup_old_jobs(settings.job_max_age_hours)
            if removed:
                logger.info(f"Periodic cleanup: removed {removed} old job(s)")
        except Exception:
            logger.exception("Error during periodic job cleanup")


def _start_kernel(kernel: Kernel) -> None:
    try:
        kernel.start()
    except KernelError as e:
        # The next tool call tries again and reports the problem to the client.
        logger.error("Kernel: %s", e)


@asynccontextmanager
async def kernel_mode():
    """Keep the shared kernel running, if the settings ask for one."""
    kernel = start_kernel_mode()
    if kernel is None:
        yield
        return
    server.instructions = kernel.instructions
    # Ready early, because the agent's own code may come before the first tool call.
    starting = asyncio.create_task(asyncio.to_thread(_start_kernel, kernel))
    try:
        yield
    finally:
        await asyncio.to_thread(stop_kernel_mode)
        await asyncio.gather(starting, return_exceptions=True)


async def run_server():
    """Run the MCP 2 server on stdio and retain its cleanup task."""
    cleanup_task = asyncio.create_task(_periodic_job_cleanup())
    try:
        # Keep MCP 2's private wire descriptor and stdout protection.
        async with kernel_mode(), stdio_server() as (read_stream, write_stream):
            sys.stdout = sys.stderr
            await server.run(read_stream, write_stream, server.create_initialization_options())
    finally:
        cleanup_task.cancel()
        with suppress(asyncio.CancelledError):
            await cleanup_task


def main() -> None:
    """Start from the command line. Kept so that ``python -m sktime_mcp.server`` works."""
    from sktime_mcp.cli import main as cli_main

    cli_main()


if __name__ == "__main__":
    main()
