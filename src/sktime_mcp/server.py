"""
MCP Server for sktime.

Main entry point for the Model Context Protocol server
that exposes sktime's registry and execution capabilities to LLMs.
"""

import argparse
import asyncio
import copy
import functools
import json
import logging
import sys
from contextlib import suppress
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
from sktime_mcp.redaction import RedactingFilter, redact_errors, redact_for_logging, redact_text
from sktime_mcp.resources import (
    JSON_MIME_TYPE,
    get_resource_templates,
    get_resources,
    read_resource,
)
from sktime_mcp.tools.codegen import export_code_tool
from sktime_mcp.tools.data_tools import (
    load_data_source_tool,
    release_data_handle_tool,
)
from sktime_mcp.tools.describe_component import (
    describe_component_tool,
)
from sktime_mcp.tools.evaluate import evaluate_tool
from sktime_mcp.tools.fit_predict import (
    fit_tool,
    get_fitted_params_tool,
    predict_tool,
    update_tool,
)
from sktime_mcp.tools.inspect_data import inspect_data_tool
from sktime_mcp.tools.instantiate import (
    instantiate_tool,
    list_handles_tool,
    load_model_tool,
    release_handle_tool,
)
from sktime_mcp.tools.job_tools import (
    cancel_job_tool,
    check_job_status_tool,
    list_jobs_tool,
)
from sktime_mcp.tools.list_available_data import list_available_data_tool
from sktime_mcp.tools.plotting import plot_series_tool
from sktime_mcp.tools.query_registry import (
    query_registry_tool,
)
from sktime_mcp.tools.run_command import run_command_tool
from sktime_mcp.tools.save_data import save_data_tool
from sktime_mcp.tools.save_model import save_model_tool
from sktime_mcp.tools.split_data import split_data_tool
from sktime_mcp.tools.transform_data import transform_data_tool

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
    return [
        # -- Discovery -------------------------------------------------------
        Tool(
            name="query_registry",
            description=(
                "Discover sktime estimators, metrics, or capability tags. "
                "Common tags you can filter estimators by: "
                "'capability:pred_int' (bool) - prediction intervals, "
                "'capability:multivariate' (bool) - multivariate support, "
                "'capability:missing_values' (bool) - NaN handling, "
                "'requires-fh-in-fit' (bool) - needs forecast horizon at fit time. "
                "Set task='tag' (or 'tags') to query the full list of capability tags."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": (
                            "Filter by scitype: forecaster, classifier, regressor, "
                            "transformer, clusterer, detector, splitter, metric, "
                            "param_est, aligner, network. "
                            "Set to 'tag' or 'tags' to retrieve capability tags."
                        ),
                    },
                    "tags": {
                        "type": "object",
                        "description": "Filter by capability tags, e.g. {'capability:pred_int': true}. Ignored if task='tag'.",
                    },
                    "query": {
                        "type": "string",
                        "description": (
                            "Search by name or description (substring, case-insensitive). "
                            "Can be combined with task and tags filters."
                        ),
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum results (default: 50). Ignored if task='tag'.",
                        "default": 50,
                    },
                    "offset": {
                        "type": "integer",
                        "description": "Skip this many results for pagination (default: 0). Ignored if task='tag'.",
                        "default": 0,
                    },
                },
            },
        ),
        Tool(
            name="describe_component",
            description="Describe a registered sktime component (estimator, splitter, metric or transformer) by name or a loaded qualified alias. Client input is never evaluated or used to import modules.",
            inputSchema={
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Name of the component class (e.g., 'ARIMA', 'SlidingWindowSplitter', 'MeanAbsolutePercentageError')",
                    },
                },
                "required": ["name"],
            },
        ),
        # -- Instantiation ---------------------------------------------------
        Tool(
            name="instantiate",
            description=(
                "Create an estimator or pipeline instance using a sktime craft specification. "
                "The spec is a string that evaluates to an estimator, e.g., 'ARIMA(order=(1, 1, 1))' "
                "or 'Detrender() * ARIMA()'."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "spec": {
                        "type": "string",
                        "description": "Craft specification string.",
                    },
                },
                "required": ["spec"],
            },
        ),
        Tool(
            name="list_handles",
            description="List all active estimator handles in memory",
            inputSchema={"type": "object", "properties": {}},
        ),
        Tool(
            name="release_handle",
            description="Release an estimator handle and free it from memory",
            inputSchema={
                "type": "object",
                "properties": {
                    "handle": {
                        "type": "string",
                        "description": "Handle ID to release",
                    },
                },
                "required": ["handle"],
            },
        ),
        # -- Execution -------------------------------------------------------
        Tool(
            name="fit",
            description=(
                "Fit an estimator on data. "
                "Provide explicit X_handle and/or y_handle (or datasets) depending on the estimator's scitype; "
                "each handle/dataset pair (y_handle vs y_dataset, X_handle vs X_dataset) is mutually exclusive. "
                "A data handle loaded with exog_columns carries X alongside its target: "
                "fit(y_handle=h) uses that X automatically (reported under 'exogenous')."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "estimator_handle": {
                        "type": "string",
                        "description": "Handle from instantiate",
                    },
                    "X_handle": {
                        "type": "string",
                        "description": (
                            "Optional: data handle whose exogenous columns (exog_columns) are used as X. "
                            "Errors if the handle has no exogenous columns. Do not pass the same handle as y_handle. "
                            "Mutually exclusive with X_dataset."
                        ),
                    },
                    "y_handle": {
                        "type": "string",
                        "description": (
                            "Optional: data handle whose target series is y. Mutually exclusive with y_dataset. "
                            "If it carries exogenous columns and X_handle/X_dataset are omitted, they are used as X."
                        ),
                    },
                    "X_dataset": {
                        "type": "string",
                        "description": (
                            "Optional: Demo dataset name for X data; it must ship exogenous data "
                            "(a target-only dataset such as 'airline' is refused). Mutually exclusive with X_handle."
                        ),
                    },
                    "y_dataset": {
                        "type": "string",
                        "description": "Optional: Demo dataset name for y data. Mutually exclusive with y_handle.",
                    },
                    "fh": {
                        "description": "Optional: Forecast horizon (e.g. 12 or [1,2,3]) to pass to fit",
                        "type": ["integer", "array"],
                        "items": {"type": "integer"},
                    },
                    "run_async": {
                        "type": "boolean",
                        "description": "If True, runs the fit asynchronously in the background and returns a job_id.",
                    },
                },
                "required": ["estimator_handle"],
            },
        ),
        Tool(
            name="predict",
            description=(
                "Generate predictions from a fitted estimator. "
                "Supports different modes like predict, predict_interval, predict_quantiles. "
                "The full result is also registered as a data handle, returned as "
                "`prediction_handle`: pass it to plot_series (with the train/test handles), "
                "save_data, or call_method on a metric (y_pred_data_handle) to score it "
                "against a test split. "
                "A forecaster fitted with exogenous data needs FUTURE X covering the horizon: "
                "pass X_handle (e.g. the test half from split_data) or X_dataset."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "estimator_handle": {
                        "type": "string",
                        "description": "Handle of a fitted estimator",
                    },
                    "horizon": {
                        "type": "integer",
                        "description": (
                            "Forecast horizon (default: 12). Capped by the server's "
                            "SKTIME_MCP_MAX_HORIZON (default 10000); larger requests are rejected."
                        ),
                        "default": 12,
                    },
                    "mode": {
                        "type": "string",
                        "description": "Prediction mode",
                        "enum": [
                            "predict",
                            "predict_interval",
                            "predict_quantiles",
                            "predict_proba",
                            "predict_var",
                        ],
                        "default": "predict",
                    },
                    "coverage": {
                        "description": "Coverage level for intervals (float or list of floats)",
                        "type": ["number", "array"],
                        "items": {"type": "number"},
                        "default": 0.9,
                    },
                    "alpha": {
                        "description": "Alpha values for quantiles (float or list of floats)",
                        "type": ["number", "array"],
                        "items": {"type": "number"},
                    },
                    "X_handle": {
                        "type": "string",
                        "description": (
                            "Optional: data handle whose exogenous columns are the future X for the horizon "
                            "(required if the forecaster was fitted with X). Errors if the handle has none. "
                            "Mutually exclusive with X_dataset."
                        ),
                    },
                    "y_handle": {
                        "type": "string",
                        "description": (
                            "Optional: data handle whose target series is y: the series a detector "
                            "annotates or a transformer transforms (as in fit). Forecasters ignore it. "
                            "Mutually exclusive with y_dataset."
                        ),
                    },
                    "X_dataset": {
                        "type": "string",
                        "description": (
                            "Optional: Demo dataset name for X data; it must ship exogenous data "
                            "(a target-only dataset such as 'airline' is refused). Mutually exclusive with X_handle."
                        ),
                    },
                    "y_dataset": {
                        "type": "string",
                        "description": "Optional: Demo dataset name for y data. Mutually exclusive with y_handle.",
                    },
                    "run_async": {
                        "type": "boolean",
                        "description": "If true, runs prediction as a background job and returns a job_id.",
                    },
                },
                "required": ["estimator_handle"],
            },
        ),
        Tool(
            name="update",
            description=(
                "Update a fitted estimator with new data. "
                "If y_handle carries exogenous columns and X_handle/X_dataset are omitted, "
                "they are used as X automatically."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "estimator_handle": {
                        "type": "string",
                        "description": "Handle of a fitted estimator",
                    },
                    "X_handle": {
                        "type": "string",
                        "description": (
                            "Optional: data handle whose exogenous columns are used as X. "
                            "Errors if the handle has none. Mutually exclusive with X_dataset."
                        ),
                    },
                    "y_handle": {
                        "type": "string",
                        "description": (
                            "Optional: data handle whose target series is the new y. "
                            "Mutually exclusive with y_dataset."
                        ),
                    },
                    "X_dataset": {
                        "type": "string",
                        "description": (
                            "Optional: Demo dataset for X data; it must ship exogenous data. "
                            "Mutually exclusive with X_handle."
                        ),
                    },
                    "y_dataset": {
                        "type": "string",
                        "description": "Optional: Demo dataset for y data. Mutually exclusive with y_handle.",
                    },
                },
                "required": ["estimator_handle"],
            },
        ),
        Tool(
            name="get_fitted_params",
            description="Get fitted parameters from an estimator",
            inputSchema={
                "type": "object",
                "properties": {
                    "estimator_handle": {
                        "type": "string",
                        "description": "Handle of a fitted estimator",
                    },
                },
                "required": ["estimator_handle"],
            },
        ),
        Tool(
            name="call_method",
            description=(
                "Dynamically call any native method on an instantiated sktime component (e.g. 'split', 'get_alignment', '__call__'). "
                "Use this tool to interact with non-standard scitypes like Splitters, Metrics, or Aligners that do not support "
                "the generic 'fit' or 'predict' endpoints. Pass 'kwargs' as a dictionary of arguments."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "handle_id": {
                        "type": "string",
                        "description": "Memory handle ID of the instantiated component",
                    },
                    "method_name": {
                        "type": "string",
                        "description": "Name of the method to call (e.g. 'split')",
                    },
                    "kwargs": {
                        "type": "object",
                        "description": "Dictionary of keyword arguments to pass to the method. "
                        "Pass '_dataset' or '_data_handle' as suffixes in keys to inject memory data (e.g., {'y_dataset': 'airline'}).",
                    },
                },
                "required": ["handle_id", "method_name"],
            },
        ),
        # -- Execution (Macros) ----------------------------------------------
        Tool(
            name="evaluate",
            description=(
                "Cross-validate an estimator. Forecasters use expanding-window temporal CV "
                "with fh/step_length. Classifiers and regressors use instance-held-out CV "
                "on a feature panel with aligned per-instance labels, reporting "
                "task-appropriate metrics (accuracy/balanced_accuracy/f1_macro or "
                "mae/mse/rmse/r2) and out-of-fold instance-indexed predictions. "
                "Without initial_window, exactly cv_folds folds are run. Dataset and data "
                "handle inputs are supported for y and X. For forecasting, exogenous "
                "columns attached to the y handle are used automatically when X is omitted; "
                "passing the same handle as y and X is refused. For a supervised panel "
                "handle, omitting X uses its stored feature panel."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "estimator_handle": {
                        "type": "string",
                        "description": "Handle from instantiate",
                    },
                    "y": {
                        "type": "string",
                        "description": "Target time series: data_handle id or demo dataset name (e.g. 'airline').",
                    },
                    "X": {
                        "type": "string",
                        "description": (
                            "Optional: exogenous time series: a data_handle id (its exogenous columns are "
                            "used; errors if it has none) or a demo dataset name that ships exogenous data "
                            "(a target-only dataset such as 'airline' is refused, also as X == y)."
                        ),
                    },
                    "cv_folds": {
                        "type": "integer",
                        "description": (
                            "Number of cross-validation folds (default: 3). The series must "
                            "have at least max(fh) + (cv_folds - 1) * step_length + 1 "
                            "observations. Ignored if initial_window is set."
                        ),
                        "default": 3,
                        "minimum": 1,
                    },
                    "metric": {
                        "type": "string",
                        "description": "Optional: performance metric name (e.g. 'MeanAbsolutePercentageError').",
                    },
                    "initial_window": {
                        "type": "integer",
                        "description": (
                            "Optional: initial training window size for expanding-window CV. "
                            "When set, folds run from this window to the end of the series "
                            "(cv_folds is ignored); must be <= len(y) - max(fh)."
                        ),
                        "minimum": 1,
                    },
                    "fh": {
                        "type": ["integer", "array"],
                        "items": {"type": "integer", "minimum": 1},
                        "minItems": 1,
                        "minimum": 1,
                        "default": 1,
                        "description": (
                            "Forecast horizon scored in each fold, relative to the fold cutoff. "
                            "Integer n: steps 1..n (e.g. 12 = a 12-step-ahead evaluation). "
                            "List of ints: exactly those steps (e.g. [1, 6, 12]). Default 1. "
                            "Maximum step is bounded by SKTIME_MCP_MAX_HORIZON."
                        ),
                    },
                    "step_length": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 1,
                        "description": (
                            "Number of time steps the fold cutoff advances between folds "
                            "(default 1). Larger values mean fewer refits."
                        ),
                    },
                    "run_async": {
                        "type": "boolean",
                        "description": "If true, runs evaluation as a background job and returns a job_id.",
                    },
                },
                "required": ["estimator_handle", "y"],
            },
        ),
        # -- Data ------------------------------------------------------------
        Tool(
            name="list_available_data",
            description=(
                "List all data available for use — system demo datasets and active "
                "user-loaded data handles — in a single unified response. "
                "Use is_demo=true for demos only, is_demo=false for handles only, "
                "or omit is_demo to get both."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "is_demo": {
                        "type": "boolean",
                        "description": (
                            "Optional filter: true = only system demos, "
                            "false = only active data handles, omit = both."
                        ),
                    },
                },
            },
        ),
        Tool(
            name="load_data_source",
            description=(
                "Load data from various sources into a data handle. Supports forecasting "
                "series and multi-instance panels. Can run synchronously (blocking) or "
                "asynchronously in the background. Supported source types: "
                "'pandas' - from a dict or inline data. "
                "'file' - from CSV, Excel (.xlsx), or Parquet. "
                "'sql' - from a SQL database. "
                "'url' - from a web URL pointing to CSV/Excel/Parquet. "
                "Common keys: time_column, target_column, exog_columns (aliases: "
                "label_column, feature_columns), task ('forecasting', 'classification', "
                "'regression'). For panels give explicit instance_column(s) plus "
                "time_column (or legacy time_column=[instance..., time]); the last index "
                "level is time and earlier levels are instances. If target_column is "
                "constant per instance (or task is classification/regression), the handle "
                "is a supervised panel: y is the per-instance label vector and X the "
                "feature panel. GUIDELINES: "
                "1. NEVER assume a column is a time index unless the user says so. "
                "2. ALWAYS specify 'target_column' if the user mentions a specific variable. "
                "3. The first column is used as target by default — if that's a date column, "
                "specify target_column explicitly. "
                "4. For non-standard date formats, omit 'time_column' to use an integer index."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "config": {
                        "type": "object",
                        "description": (
                            "Data source configuration. Must include 'type' "
                            "(pandas, sql, file, url)."
                        ),
                    },
                    "run_async": {
                        "type": "boolean",
                        "description": (
                            "If True, loads data in the background (non-blocking) and "
                            "returns a job_id. If False (default), blocks and returns the "
                            "data_handle directly."
                        ),
                        "default": False,
                    },
                },
                "required": ["config"],
            },
        ),
        Tool(
            name="release_data_handle",
            description="Release a data handle and free memory",
            inputSchema={
                "type": "object",
                "properties": {
                    "data_handle": {
                        "type": "string",
                        "description": "Data handle to release",
                    },
                },
                "required": ["data_handle"],
            },
        ),
        Tool(
            name="inspect_data",
            description=(
                "Inspect a loaded data handle and return rich metadata for understanding "
                "the series before modelling. Returns mtype, scitype, shape, column names, "
                "dtypes, index level names, inferred frequency, cutoff (last training "
                "timestamp), total missing-value count, a 5-row head preview, and "
                "per-column summary statistics. Works on handles from load_data_source, "
                "split_data, or transform_data. Does not modify the data."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "data_handle": {
                        "type": "string",
                        "description": (
                            "Data handle ID to inspect (from load_data_source, split_data, "
                            "or transform_data)."
                        ),
                    },
                },
                "required": ["data_handle"],
            },
        ),
        Tool(
            name="split_data",
            description=(
                "Split a data handle into train and test sets, registering both halves as "
                "new data handles. For single series and panel targets, split temporally "
                "(use test_size or fh). For supervised panel data (feature panel + labels) "
                "split by instance using test_size, keeping labels aligned and preserving "
                "unequal series lengths. Returns train_handle, test_handle, cutoff, "
                "train_size, and n_test. Panel splits also return split_type; instance "
                "splits additionally return train/test instances and rows."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "data_handle": {
                        "type": "string",
                        "description": "Data handle ID to split (from load_data_source or transform_data).",
                    },
                    "test_size": {
                        "type": "number",
                        "description": (
                            "Fraction of observations to hold out for the test set, "
                            "exclusive range (0.0, 1.0), rounded up to a whole observation. "
                            "Must leave at least one training observation. Mutually exclusive with fh."
                        ),
                    },
                    "fh": {
                        "description": (
                            "Forecast horizon for the test window. Integer: hold out that "
                            "many final time steps. List of ints: hold out max(fh) final "
                            "steps (e.g. fh=[1,5,10] reserves 10 steps). "
                            "Mutually exclusive with test_size."
                        ),
                        "type": ["integer", "array"],
                        "items": {"type": "integer"},
                    },
                    "random_state": {
                        "type": "integer",
                        "description": (
                            "Optional seed for supervised-panel instance splits "
                            "(default 0 for reproducible splits)."
                        ),
                    },
                },
                "required": ["data_handle"],
            },
        ),
        Tool(
            name="transform_data",
            description=(
                "Transform a loaded data handle and return a new handle. "
                "action='format' (default): auto-fix common time series issues — "
                "infer/set frequency, remove duplicate timestamps, fill index gaps, "
                "and forward/backward-fill missing values; returns changes_applied. "
                "action='convert': convert y to a different sktime mtype via convert_to() "
                "(requires to_mtype, e.g. 'pd.DataFrame', 'pd.Series', 'np.ndarray'). "
                "Replaces the legacy format_time_series tool."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "data_handle": {
                        "type": "string",
                        "description": "Data handle ID to transform.",
                    },
                    "action": {
                        "type": "string",
                        "description": (
                            "Transformation to apply: 'format' (default) or 'convert'."
                        ),
                        "enum": ["format", "convert"],
                        "default": "format",
                    },
                    "auto_infer_freq": {
                        "type": "boolean",
                        "description": "(format only) Infer and set DatetimeIndex frequency (default: true).",
                        "default": True,
                    },
                    "fill_missing": {
                        "type": "boolean",
                        "description": "(format only) Forward/backward fill missing values (default: true).",
                        "default": True,
                    },
                    "remove_duplicates": {
                        "type": "boolean",
                        "description": "(format only) Drop duplicate timestamps, keeping first (default: true).",
                        "default": True,
                    },
                    "to_mtype": {
                        "type": "string",
                        "description": (
                            "(convert only, required) Target sktime mtype string, "
                            "e.g. 'pd.DataFrame', 'pd.Series', 'np.ndarray'."
                        ),
                    },
                },
                "required": ["data_handle"],
            },
        ),
        Tool(
            name="save_data",
            description=(
                "Persist the target series (y) and any exogenous features (X) behind a "
                "data handle to a local file. Combines y and X into one table; for "
                "supervised panels the per-instance labels are written as a target column. "
                "Creates parent directories as needed. Supported formats: csv (default), "
                "parquet, json (records orient). csv/json write every index level as a "
                "column (time_column is the last level, instance_columns the earlier "
                "levels). Pass those back with instance_columns/target_column and reuse "
                "the original exog_columns list to reload the panel with its levels. "
                "parquet keeps the index in the file; reload it without instance/time keys."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "data_handle": {
                        "type": "string",
                        "description": (
                            "Data handle ID to export (from load_data_source, split_data, "
                            "or transform_data)."
                        ),
                    },
                    "path": {
                        "type": "string",
                        "description": (
                            "Destination file path. Format is controlled by the format "
                            "argument, not the file extension."
                        ),
                    },
                    "format": {
                        "type": "string",
                        "description": "Output format: csv (default), parquet, or json.",
                        "enum": ["csv", "parquet", "json"],
                        "default": "csv",
                    },
                    "overwrite": {
                        "type": "boolean",
                        "description": (
                            "Replace the file if it already exists. Default false — an "
                            "existing file is not clobbered unless this is true."
                        ),
                        "default": False,
                    },
                },
                "required": ["data_handle", "path"],
            },
        ),
        # -- Visualization ---------------------------------------------------
        Tool(
            name="plot_series",
            description=(
                "Plot one or more time series natively, e.g. the train and test handles from "
                "split_data together with the prediction_handle returned by predict. "
                "Saves the plot to `path` when given. Otherwise PNG and WebP plots are "
                "returned as an MCP image content block, and SVG as a base64 string."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "data_handles": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "description": "List of data handle IDs to plot (e.g., train, test, forecasts).",
                    },
                    "labels": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional list of labels corresponding to each data handle.",
                    },
                    "title": {
                        "type": "string",
                        "description": "Optional title for the plot.",
                    },
                    "path": {
                        "type": "string",
                        "description": "Optional local file path to save the plot (e.g., '/tmp/plot.png'). If omitted, the plot is returned inline.",
                    },
                    "figsize": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "Figure size as [width, height] in inches (default: [12, 6]).",
                    },
                    "dpi": {
                        "type": "integer",
                        "description": "Resolution in dots per inch (default: 150).",
                        "default": 150,
                        "minimum": 1,
                    },
                    "markers": {
                        "description": "Marker style(s) for data points (e.g., 'o', ['.', 'x']).",
                        "type": ["string", "array"],
                        "items": {"type": "string"},
                    },
                    "x_label": {
                        "type": "string",
                        "description": "Custom x-axis label.",
                    },
                    "y_label": {
                        "type": "string",
                        "description": "Custom y-axis label.",
                    },
                    "image_format": {
                        "type": "string",
                        "description": "Image output format: 'png' (default), 'svg', or 'webp'.",
                        "enum": ["png", "svg", "webp"],
                        "default": "png",
                    },
                },
                "required": ["data_handles"],
            },
        ),
        # -- Export / Persistence --------------------------------------------
        Tool(
            name="export_code",
            description="Export an estimator or pipeline as executable Python code",
            inputSchema={
                "type": "object",
                "properties": {
                    "handle": {
                        "type": "string",
                        "description": "Handle ID of the estimator/pipeline to export",
                    },
                    "var_name": {
                        "type": "string",
                        "description": "Variable name to use in generated code (default: 'model')",
                        "default": "model",
                    },
                    "include_fit_example": {
                        "type": "boolean",
                        "description": "Whether to include a fit/predict example (default: false)",
                        "default": False,
                    },
                    "dataset": {
                        "type": "string",
                        "description": (
                            "Optional dataset name for the fit example "
                            "(e.g. 'airline', 'sunspots'). Defaults to 'airline' if omitted."
                        ),
                    },
                },
                "required": ["handle"],
            },
        ),
        Tool(
            name="save_model",
            description="Save an estimator/pipeline handle using sktime MLflow integration",
            inputSchema={
                "type": "object",
                "properties": {
                    "estimator_handle": {
                        "type": "string",
                        "description": "Handle ID of the estimator to save",
                    },
                    "path": {
                        "type": "string",
                        "description": (
                            "Local directory (a file:// URI is accepted) or MLflow URI "
                            "(runs:/, models:/, s3://, ...) where the model will be saved"
                        ),
                    },
                    "mlflow_params": {
                        "type": "object",
                        "description": "Optional extra parameters for sktime.utils.mlflow_sktime.save_model",
                    },
                },
                "required": ["estimator_handle", "path"],
            },
        ),
        Tool(
            name="load_model",
            description="Load a saved sktime model from a local path and register it for use",
            inputSchema={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the saved model directory",
                    },
                },
                "required": ["path"],
            },
        ),
        # -- Jobs ------------------------------------------------------------
        Tool(
            name="check_job_status",
            description="Check the status and progress of a background job",
            inputSchema={
                "type": "object",
                "properties": {
                    "job_id": {
                        "type": "string",
                        "description": "Job ID to check",
                    },
                },
                "required": ["job_id"],
            },
        ),
        Tool(
            name="list_jobs",
            description="List all background jobs with optional status filter",
            inputSchema={
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "description": "Filter by status: pending, running, completed, failed, cancelled",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of jobs to return per page (default: 20)",
                        "default": 20,
                    },
                    "offset": {
                        "type": "integer",
                        "description": "Number of jobs to skip for pagination (default: 0)",
                        "default": 0,
                    },
                },
            },
        ),
        Tool(
            name="cancel_job",
            description=(
                "Cancel a running or pending background job. "
                "Set delete=true to also remove the job record entirely "
                "(useful for cleaning up completed/failed jobs)."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "job_id": {
                        "type": "string",
                        "description": "Job ID to cancel",
                    },
                    "delete": {
                        "type": "boolean",
                        "description": "Also remove the job record after cancelling (default: false)",
                        "default": False,
                    },
                },
                "required": ["job_id"],
            },
        ),
        # -- System ----------------------------------------------------------
        Tool(
            name="run_command",
            description=(
                "Run an arbitrary CLI/bash command on the HOST machine, in the server's "
                "working directory, as the user that launched the server (not a container "
                "or sandbox). Use it to install packages into the server's environment "
                "(e.g. the server's python -m pip install mlflow) or inspect the filesystem. "
                "Output is capped; a 'truncated' flag indicates when it was shortened."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The shell command to run (executed via /bin/sh -c).",
                    },
                },
                "required": ["command"],
            },
        ),
    ]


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
        # -- Discovery -------------------------------------------------------
        if name == "query_registry":
            result = query_registry_tool(
                task=arguments.get("task"),
                tags=arguments.get("tags"),
                query=arguments.get("query"),
                limit=arguments.get("limit", 50),
                offset=arguments.get("offset", 0),
            )

        elif name == "describe_component":
            result = describe_component_tool(name=arguments["name"])

        # -- Instantiation ---------------------------------------------------
        elif name == "instantiate":
            result = instantiate_tool(spec=arguments.get("spec"))

        elif name == "list_handles":
            result = list_handles_tool()

        elif name == "release_handle":
            result = release_handle_tool(arguments["handle"])

        # -- Execution -------------------------------------------------------
        elif name == "fit":
            result = fit_tool(
                estimator_handle=arguments["estimator_handle"],
                X_handle=arguments.get("X_handle"),
                y_handle=arguments.get("y_handle"),
                X_dataset=arguments.get("X_dataset"),
                y_dataset=arguments.get("y_dataset"),
                fh=arguments.get("fh"),
                run_async=arguments.get("run_async", False),
            )

        elif name == "predict":
            result = predict_tool(
                estimator_handle=arguments["estimator_handle"],
                horizon=arguments.get("horizon", 12),
                mode=arguments.get("mode", "predict"),
                coverage=arguments.get("coverage", 0.9),
                alpha=arguments.get("alpha"),
                X_handle=arguments.get("X_handle"),
                y_handle=arguments.get("y_handle"),
                X_dataset=arguments.get("X_dataset"),
                y_dataset=arguments.get("y_dataset"),
                run_async=arguments.get("run_async", False),
            )

        elif name == "update":
            result = update_tool(
                estimator_handle=arguments["estimator_handle"],
                X_handle=arguments.get("X_handle"),
                y_handle=arguments.get("y_handle"),
                X_dataset=arguments.get("X_dataset"),
                y_dataset=arguments.get("y_dataset"),
            )

        elif name == "get_fitted_params":
            result = get_fitted_params_tool(arguments["estimator_handle"])

        elif name == "call_method":
            from sktime_mcp.runtime.executor import get_executor

            result = get_executor().call_method(
                handle_id=arguments["handle_id"],
                method_name=arguments["method_name"],
                kwargs=arguments.get("kwargs", {}),
            )

        elif name == "evaluate":
            result = evaluate_tool(
                estimator_handle=arguments["estimator_handle"],
                y=arguments["y"],
                X=arguments.get("X"),
                cv_folds=arguments.get("cv_folds", 3),
                metric=arguments.get("metric"),
                initial_window=arguments.get("initial_window"),
                fh=arguments.get("fh", 1),
                step_length=arguments.get("step_length", 1),
                run_async=arguments.get("run_async", False),
            )

        # -- Data ------------------------------------------------------------
        elif name == "list_available_data":
            result = list_available_data_tool(arguments.get("is_demo"))
        elif name == "load_data_source":
            result = load_data_source_tool(arguments["config"], arguments.get("run_async", False))

        elif name == "list_data_sources":
            # Deprecated — info is now in load_data_source description
            logger.warning(
                "list_data_sources is deprecated; info is in load_data_source description"
            )
            from sktime_mcp.tools.data_tools import list_data_sources_tool

            result = list_data_sources_tool()

        elif name == "release_data_handle":
            result = release_data_handle_tool(arguments["data_handle"])

        elif name == "inspect_data":
            result = inspect_data_tool(arguments["data_handle"])

        elif name == "split_data":
            result = split_data_tool(
                data_handle=arguments["data_handle"],
                test_size=arguments.get("test_size"),
                fh=arguments.get("fh"),
                random_state=arguments.get("random_state"),
            )

        elif name == "transform_data":
            result = transform_data_tool(
                data_handle=arguments["data_handle"],
                action=arguments.get("action", "format"),
                auto_infer_freq=arguments.get("auto_infer_freq", True),
                fill_missing=arguments.get("fill_missing", True),
                remove_duplicates=arguments.get("remove_duplicates", True),
                to_mtype=arguments.get("to_mtype"),
            )

        elif name == "save_data":
            result = save_data_tool(
                data_handle=arguments["data_handle"],
                path=arguments["path"],
                format=arguments.get("format", "csv"),
                overwrite=arguments.get("overwrite", False),
            )

        elif name == "auto_format_on_load":
            # Deprecated — now controlled via SKTIME_MCP_AUTO_FORMAT env var
            logger.warning(
                "auto_format_on_load is deprecated; use env var SKTIME_MCP_AUTO_FORMAT=true/false"
            )
            from sktime_mcp.tools.format_tools import auto_format_on_load_tool

            result = auto_format_on_load_tool(arguments.get("enabled", True))

        # -- Visualization ---------------------------------------------------
        elif name == "plot_series":
            result = plot_series_tool(
                data_handles=arguments["data_handles"],
                labels=arguments.get("labels"),
                title=arguments.get("title"),
                path=arguments.get("path"),
                figsize=arguments.get("figsize"),
                dpi=arguments.get("dpi"),
                markers=arguments.get("markers"),
                x_label=arguments.get("x_label"),
                y_label=arguments.get("y_label"),
                image_format=arguments.get("image_format", "png"),
            )

        # -- Export / Persistence --------------------------------------------
        elif name == "export_code":
            result = export_code_tool(
                arguments["handle"],
                arguments.get("var_name", "model"),
                arguments.get("include_fit_example", False),
                arguments.get("dataset"),
            )

        elif name == "save_model":
            result = save_model_tool(
                arguments["estimator_handle"],
                arguments["path"],
                arguments.get("mlflow_params"),
            )

        elif name == "load_model":
            result = load_model_tool(arguments["path"])

        # -- Jobs ------------------------------------------------------------
        elif name == "check_job_status":
            result = check_job_status_tool(arguments["job_id"])

        elif name == "list_jobs":
            result = list_jobs_tool(
                arguments.get("status"),
                arguments.get("limit", 20),
                offset=arguments.get("offset", 0),
            )

        elif name == "cancel_job":
            result = cancel_job_tool(
                arguments["job_id"],
                delete=arguments.get("delete", False),
            )

        # -- System ----------------------------------------------------------
        elif name == "run_command":
            result = run_command_tool(arguments["command"])
        else:
            result = {"error": f"Unknown tool: {name}"}

        image = None
        if name == "plot_series":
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
    from sktime_mcp.runtime.jobs import get_job_manager

    while True:
        try:
            await asyncio.sleep(settings.job_cleanup_interval_secs)
            removed = get_job_manager().cleanup_old_jobs(settings.job_max_age_hours)
            if removed:
                logger.info(f"Periodic cleanup: removed {removed} old job(s)")
        except Exception:
            logger.exception("Error during periodic job cleanup")


async def run_server():
    """Run the MCP 2 server on stdio and retain its cleanup task."""
    cleanup_task = asyncio.create_task(_periodic_job_cleanup())
    try:
        # Keep MCP 2's private wire descriptor and stdout protection.
        async with stdio_server() as (read_stream, write_stream):
            sys.stdout = sys.stderr
            await server.run(read_stream, write_stream, server.create_initialization_options())
    finally:
        cleanup_task.cancel()
        with suppress(asyncio.CancelledError):
            await cleanup_task


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for the ``sktime-mcp`` console script.

    Returns
    -------
    argparse.ArgumentParser
        Parser accepting ``--version``/``-V`` and ``--help``. With no
        arguments the server starts on stdio.
    """
    parser = argparse.ArgumentParser(
        prog="sktime-mcp",
        description=(
            "MCP (Model Context Protocol) server exposing the sktime ecosystem "
            "to LLM clients. Runs on stdio when invoked without arguments."
        ),
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"sktime-mcp {__version__}",
        help="print the installed sktime-mcp version and exit",
    )
    return parser


def main():
    """Main entry point."""
    # Parsed before any stdio redirection so that --version/--help reach the
    # real stdout rather than the MCP JSON-RPC stream.
    build_arg_parser().parse_args()

    try:
        asyncio.run(run_server())
    except KeyboardInterrupt:
        print("\nINFO: sktime-mcp server shut down gracefully.")
        sys.exit(0)


if __name__ == "__main__":
    main()
