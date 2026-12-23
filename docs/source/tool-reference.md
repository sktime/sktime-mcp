# MCP Tool Reference

Complete reference for every tool the `sktime-mcp` server exposes to an MCP client.
The server currently registers **26 tools**.

You normally do not call these by hand — the assistant selects them from your
natural-language request. This page exists so you can see exactly what the
assistant has available, what each argument means, and what comes back.

For the Python API of the package itself (classes, modules), see the
{doc}`api` page instead.

---

## Conventions

### Handles

Most tools return or accept a **handle** — a string ID naming an object the
server holds in memory.

| Prefix | Created by | Refers to |
| :--- | :--- | :--- |
| `est_…` | `instantiate`, `load_model` | An estimator or pipeline |
| `data_…` | `load_data_source`, `split_data`, `transform_data` | A time series (target `y` plus any exogenous `X`) |

Handles live in the server process and are lost when it restarts. Use
`save_data`, `save_model`, or `export_code` to persist anything you need to keep,
and `release_handle` / `release_data_handle` to free memory.

(run-async)=
### Asynchronous execution: the `run_async` flag

Long-running work is made asynchronous by passing **`run_async: true`** to the
tool itself. There are no separate `*_async` tools.

Exactly four tools accept the flag:

- `fit`
- `predict`
- `evaluate`
- `load_data_source`

Behaviour:

| `run_async` | Returns | Use when |
| :--- | :--- | :--- |
| `false` *(default)* | The real result — a handle, predictions, scores | The call is quick |
| `true` | `{"success": true, "job_id": "..."}` immediately | Training or loading is slow |

When you pass `run_async: true`, the work is scheduled on the server's event loop
and you get a `job_id` back straight away. A missing estimator handle is rejected
before any job is created, and calling a tool function with `run_async=True` from
plain synchronous Python (no running event loop) returns a structured error instead
of a job; use `run_async=False` there. Track a job with the job tools:

```text
fit(run_async=true)  ->  job_id
        |
        +-- check_job_status(job_id)   poll status and progress
        +-- list_jobs()                see everything in flight
        +-- cancel_job(job_id)         stop it
```

```{note}
There is **no push notification** when a job finishes. The client must poll
`check_job_status` to find out. An assistant will typically do this for you when
you ask "is it done yet?", but nothing arrives unprompted.
```

Results are retrieved through `check_job_status` once `status` is `completed`.

---

## Discovery

### `query_registry`

Discover sktime estimators, metrics, or capability tags.

| Argument | Type | Required | Default | Description |
| :--- | :--- | :---: | :--- | :--- |
| `task` | string | — | — | Filter by scitype: `forecaster`, `classifier`, `regressor`, `transformer`, `clusterer`, `detector`, `splitter`, `metric`, `param_est`, `aligner`, `network`. Set to `tag`/`tags` to list available tags instead. |
| `tags` | object | — | — | Filter by capability tags, e.g. `{"capability:pred_int": true}`. Ignored when `task="tag"`. |
| `query` | string | — | — | Case-insensitive substring search over name and description. Combines with `task` and `tags`. |
| `limit` | integer | — | `50` | Maximum results. |
| `offset` | integer | — | `0` | Skip this many results (pagination). |

Commonly useful tags: `capability:pred_int` (prediction intervals),
`capability:multivariate`, `capability:missing_values`, `requires-fh-in-fit`.

### `describe_component`

Detailed information about registered sktime components — estimators,
splitters, metrics and transformers. Names and canonical or already-loaded
qualified aliases are resolved from the registry, without evaluating the input
or importing a client-supplied module.

| Argument | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `name` | string | ✅ | Class name, e.g. `ARIMA`, `SlidingWindowSplitter`, `MeanAbsolutePercentageError`. |

The response includes `dependencies_available`, `missing_dependencies` and
`install_hint`, alongside parameters, tags and the docstring. Availability reflects
the current server environment and package requirements, not model accuracy or a
guarantee that every workflow will run.

### `list_available_data`

Lists demo datasets and active user-loaded data handles in one response.

| Argument | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `is_demo` | boolean | — | `true` = demos only, `false` = live handles only, omit = both. |

---

## Instantiation and handles

### `instantiate`

Create an estimator or pipeline from an sktime **craft** specification string.
Composition is expressed directly in the spec. `craft()` evaluates that specification, so only accept trusted input; registry lookup and result-type checks do not make it a sandbox. Compatibility may be checked during construction or fitting.

| Argument | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `spec` | string | ✅ | Craft spec, e.g. `ARIMA(order=(1, 1, 1))` or `Detrender() * ARIMA()`. |

Returns an `est_…` handle. The spec must *call* the class: a bare class name
such as `NaiveForecaster` is rejected with a hint to write `NaiveForecaster()`.

### `list_handles`

Lists all active estimator handles. Takes no arguments.

### `release_handle`

| Argument | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `handle` | string | ✅ | Estimator handle to release. |

---

## Execution

### `fit`

Fit an estimator. Supply `X`/`y` as either live handles or demo dataset names,
depending on the estimator's scitype.

| Argument | Type | Required | Default | Description |
| :--- | :--- | :---: | :--- | :--- |
| `estimator_handle` | string | ✅ | — | Handle from `instantiate`. |
| `X_handle` | string | — | — | Data handle for `X` (features, panel). |
| `y_handle` | string | — | — | Data handle for `y` (target, labels). |
| `X_dataset` | string | — | — | Demo dataset name for `X`. |
| `y_dataset` | string | — | — | Demo dataset name for `y`. |
| `fh` | int or list | — | — | Forecast horizon passed through to `fit`. |
| `run_async` | boolean | — | `false` | Run in the background, return a `job_id`. See [`run_async`](#run-async). |

### `predict`

Generate predictions from a fitted estimator.

| Argument | Type | Required | Default | Description |
| :--- | :--- | :---: | :--- | :--- |
| `estimator_handle` | string | ✅ | — | Handle of a **fitted** estimator. |
| `horizon` | integer | — | `12` | Forecast horizon. At most `SKTIME_MCP_MAX_HORIZON` steps (default 10000); larger requests are rejected before any work, with or without `run_async`. |
| `mode` | string | — | `predict` | One of `predict`, `predict_interval`, `predict_quantiles`, `predict_proba`, `predict_var`. |
| `coverage` | float or list | — | `0.9` | Coverage level(s) — used by `predict_interval`. |
| `alpha` | float or list | — | — | Quantile level(s) — used by `predict_quantiles`. |
| `X_handle` | string | — | — | Data handle for `X`. |
| `y_handle` | string | — | — | Data handle for `y`: the series a detector annotates or a transformer transforms (as in `fit`); forecasters ignore it. |
| `X_dataset` | string | — | — | Demo dataset name for `X`. |
| `y_dataset` | string | — | — | Demo dataset name for `y`. |
| `run_async` | boolean | — | `false` | Run in the background, return a `job_id`. |

Interval and quantile forecasts are **modes of this tool**, not separate tools.
`predict_proba` returns a numeric summary of the forecast distribution rather
than the distribution object: `{"distribution": "Normal", "mean": {<period>:
value}, "var": {<period>: value}, "quantiles": {<period>: {"0.05": v, "0.5": v,
"0.95": v}}}`. A forecaster without probabilistic support (tag
`capability:pred_int` false) gets a structured error for every probabilistic
mode instead of a raw `NotImplementedError`.

The full result is also registered as a **data handle** and returned as
`prediction_handle` (metadata `source: "prediction"`, plus `estimator_handle`,
`mode`, `horizon`, `cutoff`). For classifiers/regressors `X_handle` (or a test
handle in `y_handle`) supplies the feature panel to score; `predictions` is keyed
by instance id. Use it like any other handle: `plot_series` it next
to the train/test handles, `save_data` it to a file, `inspect_data` it, or score
it with `call_method` on a metric, e.g.
`{"y_true_data_handle": "<test handle>", "y_pred_data_handle": "<prediction_handle>"}`.
Interval/quantile handles hold the flattened columns of the JSON response
(e.g. `Coverage_0.9_lower`); a `predict_proba` handle holds `<var>_mean`,
`<var>_var` and `<var>_0.05` / `<var>_0.5` / `<var>_0.95`. When the JSON is truncated (over 500 rows) the
handle still holds the complete forecast. For `run_async`, the handle is in the
job result.

### `update`

Update a fitted estimator with new data.

| Argument | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `estimator_handle` | string | ✅ | Handle of a fitted estimator. |
| `X_handle` / `y_handle` | string | — | Data handles for the new data. |
| `X_dataset` / `y_dataset` | string | — | Demo dataset names for the new data. |

### `get_fitted_params`

| Argument | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `estimator_handle` | string | ✅ | Handle of a fitted estimator. |

### `call_method`

Escape hatch: call any native method on an instantiated component. Use this for
scitypes that do not fit the `fit`/`predict` shape — splitters, metrics, aligners.
After a successful native `fit` or `update`, you can use the same handle with
`predict`. If a refit or update fails, the previous fitted model remains available.
If a fit or update is already running on that handle, wait for it to finish
before retrying the training call.

| Argument | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `handle_id` | string | ✅ | Handle of the instantiated component. |
| `method_name` | string | ✅ | Method to call, e.g. `split`, `get_alignment`, `__call__`. |
| `kwargs` | object | — | Keyword arguments. Keys suffixed `_dataset` or `_data_handle` inject server-side data, e.g. `{"y_dataset": "airline"}`. |

### `evaluate`

Cross-validate an estimator with real held-out folds. For forecasters this is
expanding-window CV: each fold trains on an expanding window and scores the `fh`
steps after its cutoff; cutoffs advance by `step_length`. Without
`initial_window`, exactly `cv_folds` folds are run, the last one ending at the
final observation. The response reports `cv_folds_run`, the `initial_window`,
`fh` and `step_length` actually used, and `cv_folds_requested` only when
`cv_folds` drove the fold count. Invalid fold geometry is rejected before a
background job starts or a dense horizon is allocated. The maximum step in `fh`
must not exceed `SKTIME_MCP_MAX_HORIZON` (default `10000`).

For classifiers and regressors, CV folds are **whole held-out instances** of a
feature panel. The response reports `task` (`classification`/`regression`),
`metrics` and `summary` with task-appropriate metrics (`accuracy`,
`balanced_accuracy`, `f1_macro`; or `mae`, `mse`, `rmse`, `r2`), per-fold
`fold_results` with train/test instances, and out-of-fold `predictions` keyed
by instance id. Pass `y` as a supervised-panel handle (its stored feature panel
is used automatically), or as a classification/regression demo dataset (its
own panel is used when `X` is omitted). `metric` may name one of those metrics.

| Argument | Type | Required | Default | Description |
| :--- | :--- | :---: | :--- | :--- |
| `estimator_handle` | string | ✅ | — | Handle from `instantiate`. |
| `y` | string | ✅ | — | Target series: a data handle ID **or** a demo dataset name. |
| `X` | string | — | — | Exogenous series: data handle ID or demo dataset name. |
| `cv_folds` | integer | — | `3` | Number of folds. Needs `len(y) >= max(fh) + (cv_folds - 1) * step_length + 1`. Ignored when `initial_window` is set. |
| `metric` | string | — | — | Metric name, e.g. `MeanAbsolutePercentageError`. |
| `initial_window` | integer | — | — | Initial training window; folds run from here to the end of the series. Must be `<= len(y) - max(fh)`. |
| `fh` | integer \| int[] | — | `1` | Forecast horizon scored per fold, relative to the cutoff. Integer `n` = steps `1..n` (e.g. `12` for 12-step-ahead); list = exactly those steps (e.g. `[1, 6, 12]`). |
| `step_length` | integer | — | `1` | Steps the cutoff advances between folds; larger values mean fewer refits. |
| `run_async` | boolean | — | `false` | Run in the background, return a `job_id`. |

---

## Data

### `load_data_source`

Load data into a `data_…` handle. The `config` object must carry a `type` key.

| Argument | Type | Required | Default | Description |
| :--- | :--- | :---: | :--- | :--- |
| `config` | object | ✅ | — | Source configuration; must include `type`. |
| `run_async` | boolean | — | `false` | Load in the background, return a `job_id`. |

Supported `config.type` values:

| `type` | Additional keys |
| :--- | :--- |
| `pandas` | `data`, `time_column`, `instance_column`/`instance_columns`, `target_column`, `exog_columns`, `task` |
| `file` | `path` (CSV / `.xlsx` / Parquet), `time_column`, `instance_column`/`instance_columns`, `target_column`, `exog_columns`, `task` |
| `sql` | connection and query keys, `time_column`, `instance_column`/`instance_columns`, `target_column`, `exog_columns`, `task` |
| `url` | `url`, `time_column`, `instance_column`/`instance_columns`, `target_column`, `exog_columns`, `task` |

```json
{
  "type": "file",
  "path": "/data/sales.csv",
  "time_column": "date",
  "target_column": "revenue"
}
```

#### Panels and supervised panel data

Give **explicit instance and time keys** for multi-instance data: either
`instance_columns: ["region", "item"]` with `time_column: "date"`, or the legacy
`time_column: ["region", "item", "date"]` (the last level is always time).
All other columns must be assigned to one role: `target_column` (alias
`label_column`) and `exog_columns` (alias `feature_columns`); a column listed in
both is rejected. Missing key/target/exog columns return a structured error.
The loading result preserves every instance level and the temporal level as a
MultiIndex; duplicate timestamps are checked on the full `(instance, time)` key,
so the same date in different instances is not a duplicate.

If `target_column` is constant within each instance (or `task` is
`"classification"`/`"regression"`), the handle is a **supervised panel**: `y` is
the per-instance label vector indexed by the instance key(s) and `X` is the
feature panel. Otherwise `y` is a multi-instance time series and `X` holds the
exogenous columns. For panel targets `split_data` splits each instance
temporally; for supervised panels it splits whole instances.

```json
{
  "type": "pandas",
  "data": {
    "item": ["s0", "s0", "s1", "s1"],
    "time": ["2024-01-01", "2024-01-02", "2024-01-01", "2024-01-02"],
    "value": [1.0, 2.0, 3.0, 4.0],
    "label": ["A", "A", "B", "B"]
  },
  "instance_column": "item",
  "time_column": "time",
  "target_column": "label",
  "exog_columns": ["value"]
}
```

### `inspect_data`

Rich metadata for a loaded handle: mtype, scitype, shape, column names, dtypes,
index level names, inferred frequency, cutoff, missing-value count, a 5-row head
preview, and per-column summary statistics. A single target with a panel or
hierarchical index is described as a one-column table.

| Argument | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `data_handle` | string | ✅ | Handle to inspect. |

### `split_data`

Split a handle into train/test handles. Single series and panel targets split
temporally (provide **exactly one** of `test_size` or `fh`). Supervised panels
(feature panel + labels) split **by instance** with `test_size`, keeping labels
aligned and preserving unequal series lengths; `fh` is rejected for them.

| Argument | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `data_handle` | string | ✅ | Handle to split. |
| `test_size` | number | — | Hold-out fraction, exclusive range `(0.0, 1.0)`. The test count is rounded up, as in sktime, and must leave at least one training observation. Mutually exclusive with `fh`. |
| `fh` | int or list | — | Integer: hold out that many final steps. List: holds out `max(fh)` steps — `fh=[1,5,10]` reserves 10. Mutually exclusive with `test_size`. |
| `random_state` | integer | — | Seed for supervised-panel instance splits (default `0`). |

Returns `train_handle`, `test_handle`, `cutoff`, `train_size`, and `n_test`.
Panel splits also return `split_type` (`instance` or `panel_temporal`);
instance splits also return
`train_instances`, `test_instances`, `train_rows`, `test_rows` and instance
counts. Both split handles keep the full index levels and `y`/`X` alignment.

### `transform_data`

Returns a **new** handle; the input handle is unchanged.

| Argument | Type | Required | Default | Description |
| :--- | :--- | :---: | :--- | :--- |
| `data_handle` | string | ✅ | — | Handle to transform. |
| `action` | string | — | `format` | `format` or `convert`. |
| `auto_infer_freq` | boolean | — | `true` | *(format)* Infer and set `DatetimeIndex` frequency. |
| `fill_missing` | boolean | — | `true` | *(format)* Forward/backward-fill missing values. |
| `remove_duplicates` | boolean | — | `true` | *(format)* Drop duplicate timestamps, keeping the first. |
| `to_mtype` | string | — | — | *(convert, required)* Target mtype, e.g. `pd.DataFrame`, `pd.Series`, `np.ndarray`. |

`action="format"` also fills index gaps and reports what it did in `changes_applied`.
Panels keep all instance and time index levels; duplicates and missing values
are handled on the full index, never by collapsing instances.

### `save_data`

Writes the target `y` and any exogenous `X` behind a handle to one file,
creating parent directories as needed.

| Argument | Type | Required | Default | Description |
| :--- | :--- | :---: | :--- | :--- |
| `data_handle` | string | ✅ | — | Handle to export. |
| `path` | string | ✅ | — | Destination path. |
| `format` | string | — | `csv` | `csv`, `parquet`, or `json`. |
| `overwrite` | boolean | — | `false` | Refuse to replace an existing file unless explicitly enabled. The response reports whether a file was replaced. |

```{warning}
The format comes from the `format` argument, **not** the file extension.
Writing to `out.parquet` with the default `format` produces a CSV.
```

CSV and JSON write every index level as a column. The response reports
`time_column` (the last level) and `instance_columns` (the earlier levels, empty
for single-series data); pass them back with `target_column` and reuse the
original `exog_columns` list as `load_data_source`'s `instance_columns`/
`time_column` to reload a panel with its levels. For supervised panels the
per-instance labels are written as the data
column reported in `target_column`. A single-series MultiIndex also lists all
levels in `index_columns`. Parquet keeps the index in the file itself
(`time_column`/`instance_columns` empty/null) and is reloaded without key
arguments (still pass `target_column` and the original `exog_columns` for
supervised data).

### `release_data_handle`

| Argument | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `data_handle` | string | ✅ | Data handle to release. |

### `plot_series`

Plot one or more series. Saves a file when `path` is given. Otherwise PNG and
WebP plots are returned as an MCP image content block next to the JSON metadata,
and SVG plots as a base64 string in `image_base64`.

| Argument | Type | Required | Default | Description |
| :--- | :--- | :---: | :--- | :--- |
| `data_handles` | array of string | ✅ | — | Handles to plot, e.g. the train/test handles from `split_data` and the `prediction_handle` from `predict`. |
| `labels` | array of string | — | — | Legend label per handle. |
| `title` | string | — | — | Plot title. |
| `path` | string | — | — | Save location, e.g. `/tmp/plot.png`. Omit to get the plot back inline. |
| `figsize` | array | — | `[12, 6]` | `[width, height]` in inches. |
| `dpi` | integer | — | `150` | Resolution. |
| `markers` | string or array | — | — | Marker style(s), e.g. `"o"` or `[".", "x"]`. |
| `x_label` / `y_label` | string | — | — | Axis labels. |
| `image_format` | string | — | `png` | `png`, `svg`, or `webp`. |

---

## Persistence and code generation

### `export_code`

Emit Python that reconstructs the estimator or loads a saved model. This does not capture custom data preparation, fitted state or the complete conversation. The optional fit example uses a demo dataset; review and execute the export in your target environment.

Specs that reference `np.`/`pd.` are emitted as explicit imports plus the
constructor call (the server-side `craft()` namespace is not available
outside the server); a `warnings` list is returned when that is not possible.
Fit examples unpack `(y, X)` datasets such as `longley` and pass `X`.
Detector examples fit and predict on the series itself. For segmentation
datasets, the example unpacks the series from the loader's return value.
In the detector, clusterer and forecasting-metric examples, the helper names
the snippet binds are aliased when they would collide with `var_name`, so
values such as `y_true` or `X` still produce runnable code.

| Argument | Type | Required | Default | Description |
| :--- | :--- | :---: | :--- | :--- |
| `handle` | string | ✅ | — | Estimator/pipeline handle. |
| `var_name` | string | — | `model` | Variable name in the generated code. |
| `include_fit_example` | boolean | — | `false` | Append a fit/predict example. Clusterers get a panel-data example (default `unit_test`) and forecasting metrics an example on inline series (`dataset` is not used); object types without a generic example, such as distances and parameter estimators, get none and a `warnings` entry instead. |
| `dataset` | string | — | `airline` | Dataset used in the example. |

### `save_model`

| Argument | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `estimator_handle` | string | ✅ | Estimator to save. |
| `path` | string | ✅ | Local directory (`file://` URIs accepted) or MLflow URI. |
| `mlflow_params` | object | — | Extra parameters for `sktime.utils.mlflow_sktime.save_model`. |

### `load_model`

| Argument | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `path` | string | ✅ | Path to the saved model directory. |

Registers the loaded model and returns a new `est_…` handle.

---

## Background jobs

See [the `run_async` flag](#run-async) for how jobs are created.

### `check_job_status`

| Argument | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `job_id` | string | ✅ | Job to check. |

Returns status, progress, and — once `completed` — the result.

### `list_jobs`

| Argument | Type | Required | Default | Description |
| :--- | :--- | :---: | :--- | :--- |
| `status` | string | — | — | Filter: `pending`, `running`, `completed`, `failed`, `cancelled`. |
| `limit` | integer | — | `20` | Page size. |
| `offset` | integer | — | `0` | Records to skip. |

Returns the page plus `total` and `has_more` for pagination.

### `cancel_job`

| Argument | Type | Required | Default | Description |
| :--- | :--- | :---: | :--- | :--- |
| `job_id` | string | ✅ | — | Job to cancel. |
| `delete` | boolean | — | `false` | Also remove the job record — useful for tidying completed or failed jobs. |

Cancellation is cooperative: the server holds a reference to the running task and
cancels it, but work already inside a blocking sktime call finishes its current
step before stopping.

---

(run-command)=
## System

### `run_command`

```{danger}
**This tool executes arbitrary shell commands** with the full privileges of the
user account running the server. It is not sandboxed, and it is not restricted to
the sktime registry.

A client that is allowed to call `run_command` can read, modify, or delete any
file the server process can reach, and can make network requests.
```

It exists so that an assistant can repair its own environment mid-session —
typically installing an optional dependency that an estimator turned out to need:

```text
pip install mlflow
```

| Argument | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `command` | string | ✅ | The shell command to run. |

Commands have a 120-second execution timeout. On timeout, the server terminates
the process group on POSIX, returns the output captured so far, and reports
`success: false` and `timed_out: true`. Output is capped and includes a
`truncated` flag. Cleanup is also bounded if a detached descendant keeps an
output pipe open; descendants that leave the process group are not guaranteed
to be terminated.

**Treat this as opt-in.** Most MCP clients prompt before each tool call and let
you allow or deny individual tools — leave `run_command` on ask-every-time, or
disable it outright, unless you specifically want the assistant installing
packages and inspecting the filesystem on your behalf. For stronger isolation,
use a container with restricted mounts and privileges (see the Docker option in
the {doc}`user-guide`). Its isolation depends on that configuration; host mounts
and elevated privileges can expose the host.

See {doc}`developer/architecture` for the full trust boundary.

---

## Resources

Besides tools, the server exposes read-only MCP resources. A client can read
them directly, without a tool call. Each returns `application/json` text with
the same JSON as the tool it is built on, and creates no handles or jobs.

| URI | Same JSON as | Content |
| :--- | :--- | :--- |
| `sktime://tags` | `query_registry` with `task="tag"` | Every capability tag, all pages merged into one `results` list. |
| `sktime://datasets` | `list_available_data` with `is_demo=true` | Built-in demo datasets grouped by task. |
| `sktime://components/{name}` | `describe_component` | Description of one registered component class. |

`{name}` must be a class name or a dotted alias such as
`sktime.forecasting.arima.ARIMA`. Anything else is rejected before any lookup.
A malformed or unregistered name, or an unknown URI, returns a JSON-RPC error
with code `-32602` (invalid params).
