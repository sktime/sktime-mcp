# Tool Reference

The server offers 19 tools. Each one is a thin layer over sktime: arguments go to
sktime under sktime's own names, and results, warnings and errors come back from
sktime unchanged. What sktime cannot do, the server cannot do either.

For worked examples, see the {doc}`user-guide`.

| Need | Tools |
| :--- | :--- |
| Discover | `query_registry`, `describe_component` |
| Build and run | `instantiate`, `call_method`, `call_function`, `evaluate` |
| Data | `load_data`, `inspect_data`, `save_data` |
| Output | `plot`, `export_code`, `save_model`, `load_model` |
| Handles | `list_handles`, `release_handle` |
| Background jobs | `check_job_status`, `list_jobs`, `cancel_job` |
| System | `run_command` |

## Handles

Everything a tool creates is stored under a name, its **handle**: models, data,
splitters, metrics, horizons and results. Pass `assign_to` to choose the name, as in
`assign_to="y_train"`. Otherwise one is generated, such as `est_1a2b3c4d`. A name that
exists is replaced, as in Python.

`assign_to` takes a list of names to unpack a tuple:
`assign_to=["train", "test"]` is `train, test = ...`. Without it, each part of a tuple
gets its own generated handle.

Plain numbers and strings are returned directly and get a handle only if you name them.

## Arguments

`args` and `kwargs` of `call_method`, `call_function`, `evaluate` and `plot` take JSON.
To pass anything that JSON cannot express, use these forms:

| Form | Meaning |
| :--- | :--- |
| `"y_train"` | The stored object, if a handle has this name. Otherwise the text itself. |
| `{"$handle": "y_train"}` | The stored object. Fails if there is none. |
| `{"$spec": "ForecastingHorizon([1, 2, 3])"}` | An object built on the spot. |
| `{"$value": "y_train"}` | The text `y_train`, even if a handle has this name. |

Inside lists and objects, a plain string always stays text, so
`labels=["train", "test"]` works next to handles called `train` and `test`. Use
`{"$handle": ...}` there to mean a handle.

## Specs

A spec is the Python expression that creates an object, as you would write it in code.
It can use every public sktime name, `np`, `pd`, the names in `sklearn.metrics` and
`sklearn.model_selection`, and your own handles:

```text
ForecastingGridSearchCV(my_model, cv=my_splitter, param_grid={"sp": [1, 12]})
```

Some sktime objects wrap an object of another library, or take a function of your own. For
these, write several lines that import or define it and end in `return`:

```python
from pyod.models.knn import KNN

return PyODDetector(KNN())
```

Specs are evaluated by sktime's `craft`, which runs Python expressions. Only use specs
you trust.

## Discover

### `query_registry`

| Argument | Meaning |
| :--- | :--- |
| `task` | Type of object: `forecaster`, `classifier`, `regressor`, `transformer`, `clusterer`, `detector`, `splitter`, `metric`, `param_est`, `aligner`, `dataset` and others. `tag` lists the capability tags, `function` lists sktime's public functions, and `class` lists public classes outside the registry, such as `ForecastingHorizon`. |
| `tags` | Tag values to match, for example `{"capability:pred_int": true}`. A list matches any of its values. |
| `query` | Text to find in names and descriptions. |
| `limit`, `offset` | Paging. The response has `total` and `has_more`. |

`task="dataset"` lists what `load_data` can load: sktime's dataset loaders, such as
`airline`, and its dataset classes, such as `Airline`. `options` are the arguments each one
takes. Loaders have no tags, so a `tags` filter leaves only the classes. No dataset is
loaded for this.

### `describe_component`

Describes a class, a function or a handle: signature, parameters, tags, full
documentation, import line, missing packages, and all public methods with their
signatures. Pass `method` for the documentation of one method, for example
`name="NaiveForecaster", method="predict_interval"`.

## Build and run

### `instantiate`

Creates an object from a `spec` and returns its handle. Works for every kind of sktime
object, not only estimators.

### `call_method`

Calls `method` of the object behind `handle`, or reads an attribute such as `cutoff`.
This is how models are fitted, used and updated.

```json
{"handle": "model", "method": "fit", "args": ["y_train"], "kwargs": {"fh": [1, 2, 3]}}
{"handle": "model", "method": "predict", "assign_to": "y_pred"}
{"handle": "model", "method": "predict_interval", "kwargs": {"coverage": [0.5, 0.9]}}
{"handle": "model", "method": "update", "args": ["y_new"]}
{"handle": "metric", "method": "__call__", "args": ["y_test", "y_pred"]}
{"handle": "model", "method": "get_fitted_params"}
```

Nothing is filled in. If sktime needs a horizon and none was given, you get sktime's
error and not a default horizon. Methods that return the object itself, such as `fit`,
return the same handle. Private methods cannot be called.

While a background job uses an object, a second call on the same object is refused.

### `call_function`

Calls a public sktime `function`, with the same arguments as `call_method`:

```json
{"function": "temporal_train_test_split", "args": ["y"], "kwargs": {"test_size": 12},
 "assign_to": ["y_train", "y_test"]}
```

If several sktime modules have a function of that name, the error lists the dotted paths
to choose from.

### `evaluate`

Cross-validation with sktime's own `evaluate` function for the type of `estimator`:
forecaster, classifier or regressor. For other types sktime has no such function, and the
tool says so.

| Argument | Meaning |
| :--- | :--- |
| `estimator`, `y`, `X` | Handles. |
| `cv` | Splitter, as a handle or a spec. |
| `scoring` | Metric, as a handle or a spec, or a list of them. |
| `kwargs` | Other arguments of sktime's function, such as `strategy`, `error_score` or `backend`. |

The result is sktime's table with one row per fold.

## Data

### `load_data`

```{important}
Loading never changes data. Nothing is guessed, filled, sorted or renamed. If information
is missing, loading fails and says what to add.
```

Give exactly one source:

| Source | Use |
| :--- | :--- |
| `dataset` | An sktime dataset, by loader name (`airline`) or class (`Airline`). `options` holds the loader's arguments, such as `{"name": "ArrowHead", "split": "train"}`. Plain strings in `options` are always text. |
| `path` | A `.parquet` file, or a format with an sktime reader: `.ts`, `.tsf`, `.arff` and UCR `.tsv`. `reader` names another sktime reader, such as `load_from_long_to_dataframe`. |
| `variable` | Kernel mode only: a variable of the shared kernel. |

**Your own data goes through parquet.** Prepare it in Python first, so that you decide how
gaps and duplicates are handled:

1. Put the time in the index, sorted and without duplicates. For panel data use a
   MultiIndex with the time as its last level.
2. Use one column per variable, with numbers in the columns a model will use.
3. Save it with `df.to_parquet(path)`.

**Always give the frequency of a DatetimeIndex.** Parquet does not store it, and sktime
needs it. Pass `freq`, for example `freq="MS"` for month starts, `"D"` for days or `"h"`
for hours. If the timestamps follow no frequency, say so with `freq="irregular"`. A
frequency that does not fit the timestamps is an error. A PeriodIndex or a numeric index
needs no `freq`.

**Load `y` and `X` separately** with `columns`. One name gives a Series, a list gives a
DataFrame:

```json
{"path": "/data/sales.parquet", "columns": "revenue", "freq": "MS", "assign_to": "y"}
{"path": "/data/sales.parquet", "columns": ["price", "promo"], "freq": "MS", "assign_to": "X"}
```

CSV, Excel, SQL and URLs are not read. Load those with pandas and save parquet. In kernel
mode you can skip the file and pass the variable.

### `inspect_data`

Shows a data handle as sktime sees it: scitypes and mtypes, shape, index, frequency,
values, missing values and statistics. If sktime does not accept the data, `refused` has
its reasons.

### `save_data`

Writes a data handle to `path`. `format` is `parquet` (default), `csv` or `json`. CSV and
JSON write the index as columns, listed in `index_columns`. An existing file is kept
unless `overwrite=true`.

## Output

### `plot`

Runs one of sktime's plotting functions (`plot_series`, `plot_windows`,
`plot_correlations`, `plot_lags`, `plot_calibration`, `plot_interval` and others) and
returns the image. `args` and `kwargs` are those of the function:

```json
{"function": "plot_series", "args": ["y_train", "y_test", "y_pred"],
 "kwargs": {"labels": ["train", "test", "forecast"], "pred_interval": "interval"}}
```

`path` saves the image instead. `figsize`, `dpi` and `image_format` (`png`, `svg`,
`webp`) set its form.

### `export_code`

Writes the steps that led to `handle` as a Python script with its imports. It is plain
sktime code that runs without the server. Steps the handle does not depend on are left
out. In kernel mode the code you ran in the kernel is part of the script.

### `save_model` and `load_model`

`save_model` writes sktime's own format, a `.zip` file, through the object's `save`
method. MLflow is used for MLflow and storage addresses, or with `format="mlflow"`.
`options` go to the saving function. `load_model` reads both, also when the file was
saved outside the server. Saved models are pickles, so only load files you trust.

## Handles

`list_handles` shows every stored object with its type and shape. `release_handle` frees
one. In standalone mode at most `SKTIME_MCP_MAX_DATA_HANDLES` data handles and 100 other
objects are kept. Beyond that the least recently used ones are dropped, and using one
says that it was evicted.

## Background jobs

`call_method`, `call_function`, `evaluate` and `load_data` accept `run_async=true`. They
then return a `job_id` at once. `check_job_status` shows the status and, when finished,
the normal result. `list_jobs` lists jobs and `cancel_job` cancels one. A call that is
already running cannot be stopped in Python: it finishes, and its result is not reported.

## System

### `run_command`

```{warning}
Runs any shell command with the rights of the account that runs the server. It is not a
sandbox. Keep it on ask-every-time in your client, or disable it.
```

It exists so that missing packages can be installed into the server's environment. Its
description gives the exact command for that environment, so nobody has to search for it.

If a model needs packages that are missing, `instantiate` names all of them together with
the command. After the installation the model works without a restart. In kernel mode the
command is for the kernel's environment.

## Resources

| URI | Content |
| :--- | :--- |
| `sktime://tags` | All capability tags. |
| `sktime://datasets` | The same as `query_registry` with `task="dataset"`, without paging. |
| `sktime://components/{name}` | The same as `describe_component`. |
