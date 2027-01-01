"""The tools this server offers: name, description, schema and implementation."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from mcp.types import Tool

from sktime_mcp.core.environment import install_command
from sktime_mcp.tools.codegen import export_code_tool
from sktime_mcp.tools.describe_component import describe_component_tool
from sktime_mcp.tools.evaluate import evaluate_tool
from sktime_mcp.tools.handles import list_handles_tool, release_handle_tool
from sktime_mcp.tools.inspect_data import inspect_data_tool
from sktime_mcp.tools.job_tools import cancel_job_tool, check_job_status_tool, list_jobs_tool
from sktime_mcp.tools.load_data import load_data_tool
from sktime_mcp.tools.models import load_model_tool, save_model_tool
from sktime_mcp.tools.plotting import plot_tool
from sktime_mcp.tools.query_registry import query_registry_tool
from sktime_mcp.tools.run_command import run_command_tool
from sktime_mcp.tools.run_sktime import (
    call_function_tool,
    call_method_tool,
    instantiate_tool,
)
from sktime_mcp.tools.save_data import save_data_tool

_ARGUMENTS = (
    "An argument that is the name of a handle is replaced by the stored object. "
    "{'$spec': 'ForecastingHorizon([1, 2, 3])'} builds an sktime, numpy (np) or pandas (pd) "
    "object in place, {'$handle': 'name'} always means a handle, and {'$value': ...} passes "
    "its content on unchanged. Inside lists and objects, use these $ forms: a plain string there "
    "stays text."
)
_ASSIGN = (
    "Name for the result, used as its handle. Without it a handle is generated. "
    "An existing name is replaced."
)
_STRING = {"type": "string"}
_ARGS = {"type": "array", "description": f"Positional arguments. {_ARGUMENTS}"}
_KWARGS = {
    "type": "object",
    "description": "Keyword arguments, under sktime's own names. Same forms as args.",
}
_ASSIGN_ONE = {"type": "string", "description": _ASSIGN}
_ASSIGN_MANY = {
    "type": ["string", "array"],
    "items": _STRING,
    "description": f"{_ASSIGN} A list of names unpacks a tuple, as in a, b = f().",
}
_RUN_ASYNC = {
    "type": "boolean",
    "default": False,
    "description": "Run in the background and return a job_id for check_job_status.",
}


def _text(description: str, **extra: Any) -> dict[str, Any]:
    return {"type": "string", "description": description, **extra}


@dataclass(frozen=True)
class ToolEntry:
    """One tool: what clients see, and the function that does the work."""

    name: str
    function: Callable[..., dict[str, Any]]
    description: str
    properties: dict[str, Any]
    required: tuple[str, ...] = ()
    # False for tools that never touch handles, so they need no shared kernel.
    uses_handles: bool = True

    def definition(self) -> Tool:
        """The MCP definition."""
        schema: dict[str, Any] = {
            "type": "object",
            "properties": self.properties,
            "additionalProperties": False,
        }
        if self.required:
            schema["required"] = list(self.required)
        return Tool(name=self.name, description=self.description, input_schema=schema)


_ENTRIES = (
    # -- Discovery ---------------------------------------------------------
    ToolEntry(
        "query_registry",
        query_registry_tool,
        "Find what sktime offers: estimators, splitters, metrics, datasets and every other "
        "registered object, filtered by task, capability tags and text. Use task='tag' for the "
        "list of tags (common ones: 'capability:pred_int' (bool) - prediction intervals, "
        "'capability:multivariate' (bool) - multivariate support, 'capability:missing_values' "
        "(bool) - NaN handling, 'requires-fh-in-fit' (bool) - needs the horizon in fit), "
        "task='dataset' for the datasets "
        "load_data can load, with the options each one takes, task='function' for sktime's public "
        "functions, and task='class' for public classes outside the registry, such as "
        "ForecastingHorizon and the benchmarks.",
        {
            "task": _text(
                "Type of object: forecaster, classifier, regressor, transformer, clusterer, "
                "detector, splitter, metric, param_est, aligner, dataset, ... or 'tag', "
                "'function' or 'class'."
            ),
            "tags": {
                "type": "object",
                "description": "Capability tags to match, e.g. {'capability:pred_int': true, "
                "'capability:multivariate': true}. Only for registered objects.",
            },
            "query": _text("Text to find in names and descriptions, ignoring case."),
            "limit": {"type": "integer", "default": 50, "description": "Most results to return."},
            "offset": {"type": "integer", "default": 0, "description": "Results to skip."},
        },
        uses_handles=False,
    ),
    ToolEntry(
        "describe_component",
        describe_component_tool,
        "Describe an sktime class, function or stored handle: parameters, tags, missing "
        "packages, full documentation, and its methods with their real signatures. Pass method "
        "for the documentation of one method, before calling it with call_method.",
        {
            "name": _text(
                "Class or function name such as 'ARIMA' or 'temporal_train_test_split', a "
                "dotted sktime path, or a handle."
            ),
            "method": _text("A method of that class, such as 'predict_interval'."),
        },
        ("name",),
    ),
    # -- sktime objects and calls ------------------------------------------
    ToolEntry(
        "instantiate",
        instantiate_tool,
        "Create any sktime object from the Python expression for it, for example "
        "'ARIMA(order=(1, 1, 1))', 'Detrender() * ARIMA()', 'ExpandingWindowSplitter(fh=[1, 2])', "
        "'ForecastingHorizon([1, 2, 3])'. The expression may use stored handles by name, as in "
        "'ForecastingGridSearchCV(my_model, cv=my_cv, param_grid={\"sp\": [1, 12]})', and np and "
        "pd. For objects of other libraries, use several lines with imports that end in a return, "
        "as in 'from pyod.models.knn import KNN\\nreturn PyODDetector(KNN())'. Returns a handle.",
        {"spec": _text("sktime craft specification."), "assign_to": _ASSIGN_ONE},
        ("spec",),
    ),
    ToolEntry(
        "call_method",
        call_method_tool,
        "Call any public method of a stored object, or read an attribute such as 'cutoff'. This "
        "is how models are fitted, used and updated: fit, predict, predict_interval, "
        "predict_proba, update, transform, inverse_transform, fit_predict, split, score. It also "
        "reads what a model learned: get_fitted_params, with kwargs={'deep': false} to leave out "
        "nested estimators. "
        "Arguments go to sktime unchanged under sktime's names, and nothing is filled in, so for "
        "example predict needs fh unless fit got it. Use method='__call__' for metrics. Results "
        "are stored and returned as handles.",
        {
            "handle": _text("The object whose method is called."),
            "method": _text("Method or attribute name."),
            "args": _ARGS,
            "kwargs": _KWARGS,
            "assign_to": _ASSIGN_MANY,
            "run_async": _RUN_ASYNC,
        },
        ("handle", "method"),
    ),
    ToolEntry(
        "call_function",
        call_function_tool,
        "Call any public sktime function, for example temporal_train_test_split, convert_to, "
        "check_is_scitype, mean_absolute_percentage_error. Find them with "
        "query_registry(task='function'). Results are stored and returned as handles.",
        {
            "function": _text("Function name, or its dotted path if the name is ambiguous."),
            "args": _ARGS,
            "kwargs": _KWARGS,
            "assign_to": _ASSIGN_MANY,
            "run_async": _RUN_ASYNC,
        },
        ("function",),
    ),
    ToolEntry(
        "evaluate",
        evaluate_tool,
        "Cross-validate an estimator with sktime's evaluate function for its type. Returns "
        "sktime's table with one row per fold.",
        {
            "estimator": _text("Handle of the estimator."),
            "y": _text("Handle of y."),
            "X": _text("Handle of X."),
            "cv": {
                "description": "Splitter: a handle or a spec such as "
                "'ExpandingWindowSplitter(fh=[1, 2, 3], initial_window=36, step_length=12)' or "
                "'KFold(n_splits=3)'.",
                "type": ["string", "object", "integer"],
            },
            "scoring": {
                "description": "Metric, or a list of them: a handle or a spec such as "
                "'MeanAbsolutePercentageError()' or 'accuracy_score'. sktime's default if left "
                "out.",
                "type": ["string", "object", "array"],
            },
            "kwargs": {
                "type": "object",
                "description": "Other arguments of sktime's evaluate, such as strategy, "
                f"error_score, return_data, backend. {_ARGUMENTS}",
            },
            "assign_to": _ASSIGN_ONE,
            "run_async": _RUN_ASYNC,
        },
        ("estimator",),
    ),
    # -- Data --------------------------------------------------------------
    ToolEntry(
        "load_data",
        load_data_tool,
        "Load data and get a handle. Give exactly one source: dataset, path or variable. Data is "
        "loaded as it is: nothing is guessed, filled, sorted or renamed, and missing information "
        "is an error. For your own data, prepare it with pandas first (time in the index, "
        "sorted, one column per variable) and save it with to_parquet. Parquet does not keep the "
        "frequency of a DatetimeIndex, so always pass freq for such a file.",
        {
            "dataset": _text(
                "sktime dataset, by loader name such as 'airline' or 'UCR_UEA_dataset', or by "
                "dataset class such as 'Airline'. query_registry(task='dataset') lists them."
            ),
            "path": _text(
                "Absolute path of a .parquet file, or of a .ts, .tsf, .arff or UCR .tsv file, "
                "which sktime's own readers load."
            ),
            "variable": _text(
                "Kernel mode only: name of a variable in the shared kernel. It is checked and "
                "described, not copied."
            ),
            "columns": {
                "type": ["string", "array"],
                "items": _STRING,
                "description": "Parquet only. One name gives a Series, a list gives a DataFrame "
                "with these columns. Load y and X separately this way.",
            },
            "freq": _text(
                "Parquet files with a DatetimeIndex only, and required for them: the pandas "
                "frequency, such as 'MS', 'D' or 'h', or 'irregular' if there is none."
            ),
            "reader": _text(
                "Another sktime reader for this file, such as 'load_from_long_to_dataframe'."
            ),
            "options": {
                "type": "object",
                "description": "Arguments of the sktime dataset loader or file reader, such as "
                "{'name': 'ArrowHead', 'split': 'train'}. query_registry(task='dataset') shows the "
                "options of each dataset.",
            },
            "assign_to": _ASSIGN_MANY,
            "run_async": _RUN_ASYNC,
        },
    ),
    ToolEntry(
        "inspect_data",
        inspect_data_tool,
        "Show a data handle as sktime sees it: scitype and mtype, shape, index and frequency, "
        "values, missing values and statistics. If sktime does not accept the data, says why.",
        {"handle": _text("The data handle.")},
        ("handle",),
    ),
    ToolEntry(
        "save_data",
        save_data_tool,
        "Save a data handle, such as a forecast, to a file so that other code can read it. "
        "Parquet keeps the index and types. CSV and JSON write the index as columns.",
        {
            "handle": _text("The data handle."),
            "path": _text("Destination file."),
            "format": _text("File format.", enum=["parquet", "csv", "json"], default="parquet"),
            "overwrite": {
                "type": "boolean",
                "default": False,
                "description": "Replace the file if it exists.",
            },
        },
        ("handle", "path"),
    ),
    # -- Output ------------------------------------------------------------
    ToolEntry(
        "plot",
        plot_tool,
        "Draw with one of sktime's plotting functions and get the image: plot_series, "
        "plot_windows, plot_correlations, plot_lags, plot_calibration, plot_interval and others. "
        "For plot_series pass the series as args, as in args=['y_train', 'y_test', 'y_pred'] and "
        "kwargs={'labels': ['train', 'test', 'forecast']}.",
        {
            "function": _text("sktime plotting function.", default="plot_series"),
            "args": _ARGS,
            "kwargs": _KWARGS,
            "path": _text("Save the image to this file instead of returning it."),
            "figsize": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 2,
                "maxItems": 2,
                "description": "Width and height in inches.",
            },
            "dpi": {"type": "integer", "minimum": 1, "default": 100, "description": "Resolution."},
            "image_format": _text("Image type.", enum=["png", "svg", "webp"], default="png"),
            "assign_to": _ASSIGN_MANY,
        },
    ),
    ToolEntry(
        "export_code",
        export_code_tool,
        "Export the session as a Python script: every step that led to a handle, as plain sktime "
        "code that runs without this server.",
        {"handle": _text("The handle the script should produce.")},
        ("handle",),
    ),
    ToolEntry(
        "save_model",
        save_model_tool,
        "Save a stored object to disk in sktime's own format, a .zip file, or with MLflow.",
        {
            "handle": _text("The object to save."),
            "path": _text("File to write, without .zip. An MLflow URI or folder for MLflow."),
            "format": _text(
                "'sktime' (default for local paths) or 'mlflow' (default for MLflow and "
                "storage URIs).",
                enum=["sktime", "mlflow"],
            ),
            "options": {
                "type": "object",
                "description": "Further arguments of sktime's save method or of "
                "mlflow_sktime.save_model, such as {'serialization_format': 'cloudpickle'}.",
            },
        },
        ("handle", "path"),
    ),
    ToolEntry(
        "load_model",
        load_model_tool,
        "Load a model that was saved with sktime's save method or with MLflow. Only load files "
        "you trust: saved models are pickles and can run code.",
        {"path": _text("Path or URI the model was saved to."), "assign_to": _ASSIGN_ONE},
        ("path",),
    ),
    # -- Handles -----------------------------------------------------------
    ToolEntry(
        "list_handles",
        list_handles_tool,
        "List every stored object (models, data, splitters, metrics and results) with its "
        "handle, type and, for data, shape. Use it to find the name of something made earlier.",
        {},
    ),
    ToolEntry(
        "release_handle",
        release_handle_tool,
        "Forget a handle and free its memory. This cannot be undone. Save the object first with "
        "save_data or save_model if it is still needed.",
        {"handle": _text("The handle to release.")},
        ("handle",),
    ),
    # -- Jobs --------------------------------------------------------------
    ToolEntry(
        "check_job_status",
        check_job_status_tool,
        "Status of a background job that run_async started, and its result once it has finished. "
        "Nothing is sent when a job ends, so ask again until the status is completed, failed or "
        "cancelled.",
        {"job_id": _text("Job id.")},
        ("job_id",),
    ),
    ToolEntry(
        "list_jobs",
        list_jobs_tool,
        "List background jobs, newest first, for example to find a job_id again.",
        {
            "status": _text("pending, running, completed, failed or cancelled."),
            "limit": {"type": "integer", "default": 20, "description": "Most jobs to return."},
            "offset": {"type": "integer", "default": 0, "description": "Jobs to skip."},
        },
    ),
    ToolEntry(
        "cancel_job",
        cancel_job_tool,
        "Cancel a background job. A call that is already running finishes, but its result is not "
        "reported. With delete=true, also remove the record of a finished job.",
        {
            "job_id": _text("Job id."),
            "delete": {
                "type": "boolean",
                "default": False,
                "description": "Remove the record of a finished job.",
            },
        },
        ("job_id",),
    ),
    # -- System ------------------------------------------------------------
    ToolEntry(
        "run_command",
        run_command_tool,
        "Run an arbitrary CLI/bash command on the HOST machine, in the server's working "
        "directory, as the user that launched the server (not a container or sandbox). Its main "
        "use is to install a package that sktime reports as missing, straight into the environment "
        f"this server runs in: {install_command()}. Do not search for the environment or create a "
        "new one. In kernel mode with a kernel of your own, use the command from the error's hint "
        "instead. It can also inspect the filesystem. A command is stopped after 120 seconds, so "
        "start a longer one in the background and write its output to a file. Output is capped; a "
        "'truncated' flag indicates when it was shortened.",
        {"command": _text("The shell command to run (executed via /bin/sh -c).")},
        ("command",),
        uses_handles=False,
    ),
)

TOOLS: dict[str, ToolEntry] = {entry.name: entry for entry in _ENTRIES}


def run_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Run a tool in this process."""
    return TOOLS[name].function(**arguments)
