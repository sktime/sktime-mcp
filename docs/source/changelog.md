# Changelog

## 0.2.0

Every tool now does what the same line of sktime code does. Arguments keep sktime's
names, nothing is filled in, and errors are sktime's own. This covers all types of
objects, not only forecasters.

**This version breaks existing clients.** Assistants read the new tools when they
connect, so most people only need to restart their client. Change saved prompts, scripts
and permission lists that name the old tools.

### New

- `call_method` and `call_function` run any public method or function of sktime, and
  results can be used in later calls.
- `load_data` loads every sktime dataset, sktime's own file formats and parquet.
- `evaluate` uses sktime's own function, for forecasters, classifiers and regressors,
  with any splitter and metric.
- `export_code` writes the whole session as a script, not only the model.
- `plot` uses any of sktime's plotting functions.
- You choose the names of stored objects with `assign_to`.
- If a model needs packages that are missing, `instantiate` names all of them and gives the
  command that installs them where the server runs. They work without a restart.
- {doc}`kernel-mode`, where the tools and your own code share variables.

### Moving from 0.1

| In 0.1 | In 0.2 |
| :--- | :--- |
| `fit`, `predict`, `update` | `call_method`, with the `method` to call and its arguments under sktime's names |
| `split_data` | `call_function` with `temporal_train_test_split`, or any splitter through `call_method` |
| `transform_data` with `to_mtype` | `call_function` with `convert_to` |
| `transform_data` to fill gaps or remove duplicates | An sktime transformer such as `Imputer`, or prepare the data before loading it |
| `load_data_source` | `load_data`, with `dataset` or `path` |
| CSV, Excel, SQL and URL sources | Save the data as parquet first, or use a variable in kernel mode |
| `list_available_data` | `query_registry` with `task="dataset"`, and `list_handles` |
| `get_fitted_params` | `call_method` with `method="get_fitted_params"` |
| `plot_series` | `plot` |
| `release_data_handle` | `release_handle` |
| `X_dataset`, `y_dataset` arguments | Load the dataset with `load_data` and pass its handle |
| `evaluate` with `cv_folds`, `initial_window` or `metric` | `evaluate` with `cv` and `scoring` |

For example, a forecast of 12 months:

```text
load_data(dataset="airline", assign_to="y")
instantiate(spec="NaiveForecaster(sp=12)", assign_to="model")
call_method(handle="model", method="fit", args=["y"])
call_method(handle="model", method="predict", kwargs={"fh": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]})
```

### Changed

- There is no default horizon. Give `fh`, as in sktime.
- Frequencies are not inferred and gaps are not filled. Loading a parquet file with a
  DatetimeIndex needs `freq`.
- `save_model` writes sktime's own format. MLflow still works with `format="mlflow"`, and
  `load_model` reads both.

### Removed

- The settings `SKTIME_MCP_AUTO_FORMAT` and `SKTIME_MCP_MAX_HORIZON`.
- The extras `sql` and `files`.

## 0.1

See the [commits up to 0.1.3](https://github.com/sktime/sktime-mcp/commits/v0.1.3).
