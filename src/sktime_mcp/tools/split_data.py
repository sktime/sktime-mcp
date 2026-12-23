"""
Data splitting tool for sktime MCP.

Provides temporal train/test splitting for time series data,
registering both halves as new data handles.
"""

import logging
import math
import uuid
from typing import Any

import numpy as np
import pandas as pd

from sktime_mcp.runtime.executor import (
    _is_supervised_panel_info,
    _panel_instance_index,
    _panel_row_instances,
    _panel_time_values,
    get_executor,
)
from sktime_mcp.tools.fit_predict import horizon_cap_error

logger = logging.getLogger(__name__)


def _metadata_bounds(panel: Any, metadata: dict[str, Any]) -> dict[str, Any]:
    """Return panel metadata rows and temporal bounds without flattening levels."""
    time_values = _panel_time_values(panel)
    if time_values is not None:
        metadata["start_date"] = str(time_values.min())
        metadata["end_date"] = str(time_values.max())
    return metadata


def _split_supervised_panel(
    executor: Any,
    data_handle: str,
    data_info: dict[str, Any],
    y: Any,
    X: Any,
    test_size: float,
    random_state: int | None,
) -> dict[str, Any]:
    """Split feature-panel rows and labels by whole instances."""
    from sklearn.model_selection import ShuffleSplit

    instances = _panel_instance_index(X)
    if len(instances) < 2:
        return {
            "success": False,
            "error": "Instance split needs at least 2 instances, got 1.",
        }
    splitter = ShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state or 0)
    try:
        train_pos, test_pos = next(splitter.split(np.zeros(len(instances))))
    except ValueError as exc:
        return {"success": False, "error": str(exc)}
    # Keep original instance order so y_train lines up with X_train rows.
    train_pos, test_pos = np.sort(train_pos), np.sort(test_pos)

    train_instances = instances.take(train_pos)
    test_instances = instances.take(test_pos)
    row_instances = _panel_row_instances(X)
    train_row_mask = np.asarray(row_instances.isin(train_instances))
    test_row_mask = np.asarray(row_instances.isin(test_instances))
    if isinstance(X, pd.DataFrame):
        X_train = X.iloc[np.flatnonzero(train_row_mask)]
        X_test = X.iloc[np.flatnonzero(test_row_mask)]
    elif hasattr(X, "__getitem__"):
        X_train = X[train_row_mask]
        X_test = X[test_row_mask]
    else:
        return {"success": False, "error": "Unsupported panel container for X."}

    if isinstance(y, pd.Series):
        if len(y) == len(instances):
            if y.index.equals(instances):
                y_train, y_test = y.iloc[train_pos], y.iloc[test_pos]
            elif y.index.isin(instances).all():
                y_train = y.loc[y.index.isin(train_instances)]
                y_test = y.loc[y.index.isin(test_instances)]
            else:
                y_train, y_test = y.iloc[train_pos], y.iloc[test_pos]
        else:
            return {
                "success": False,
                "error": (
                    f"Target labels ({len(y)}) do not match panel instances ({len(instances)})."
                ),
            }
    elif hasattr(y, "__len__") and len(y) == len(instances):
        y_train = y[train_pos]
        y_test = y[test_pos]
    else:
        return {
            "success": False,
            "error": (f"Target labels do not match panel instances ({len(instances)})."),
        }

    train_handle = f"data_{uuid.uuid4().hex[:8]}"
    test_handle = f"data_{uuid.uuid4().hex[:8]}"
    base_meta = data_info.get("metadata", {}).copy()
    task = base_meta.get("task")
    if task not in ("classification", "regression") and hasattr(y, "dtype"):
        if not pd.api.types.is_numeric_dtype(y):
            task = "classification"
        else:
            task = base_meta.get("task", "regression")

    def _meta(split_name: str, labels_split: Any, X_split: Any, insts: Any) -> dict[str, Any]:
        meta = {
            **base_meta,
            "split": split_name,
            "split_type": "instance",
            "rows": len(labels_split),
            "n_instances": len(insts),
            "series_rows": len(X_split),
            "parent_handle": data_handle,
        }
        if task:
            meta["task"] = task
        _metadata_bounds(X_split, meta)
        return meta

    executor._register_data_handle(
        train_handle,
        {
            "y": y_train,
            "X": X_train,
            "metadata": _meta("train", y_train, X_train, train_instances),
            "validation": data_info.get("validation", {}),
            "config": data_info.get("config", {}),
        },
    )
    executor._register_data_handle(
        test_handle,
        {
            "y": y_test,
            "X": X_test,
            "metadata": _meta("test", y_test, X_test, test_instances),
            "validation": data_info.get("validation", {}),
            "config": data_info.get("config", {}),
        },
    )
    train_time = _panel_time_values(X_train)
    return {
        "success": True,
        "train_handle": train_handle,
        "test_handle": test_handle,
        "cutoff": str(train_time.max()) if train_time is not None else None,
        "train_size": len(y_train),
        "n_test": len(y_test),
        "split_type": "instance",
        "train_instances": [str(v) for v in train_instances],
        "test_instances": [str(v) for v in test_instances],
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "n_train_instances": len(train_instances),
        "n_test_instances": len(test_instances),
        "task": task,
    }


def _split_panel_temporal(
    executor: Any,
    data_handle: str,
    data_info: dict[str, Any],
    y: Any,
    X: Any | None,
    test_size: float | None,
    fh: list[int] | int | None,
) -> dict[str, Any]:
    """Temporally split every instance of a MultiIndex panel target."""
    time_values = _panel_time_values(y)
    if time_values is None:
        return {"success": False, "error": "Panel target has no time index level."}
    n_levels = y.index.nlevels
    positions = pd.DataFrame({"_pos": np.arange(len(y))}, index=y.index)
    instance_frame = y.index.to_frame(index=False).iloc[:, :-1]
    if instance_frame.isna().any().any():
        return {
            "success": False,
            "error": "Panel target contains missing instance keys.",
        }
    groups = positions.groupby(level=list(range(n_levels - 1)), sort=False)["_pos"].apply(
        lambda s: s.to_numpy()
    )
    train_parts, test_parts = [], []
    for key, pos in groups.items():
        order = np.argsort(time_values[pos], kind="stable")
        pos = pos[order]
        n = len(pos)
        if test_size is not None:
            n_test = max(1, math.ceil(n * test_size))
        elif isinstance(fh, int):
            n_test = fh
        else:
            n_test = max(fh)
        if n_test >= n:
            return {
                "success": False,
                "error": (
                    f"Test set would be {n_test} samples but instance {key!r} only has "
                    f"{n} observations."
                ),
            }
        train_parts.append(pos[:-n_test])
        test_parts.append(pos[-n_test:])
    train_pos = np.sort(np.concatenate(train_parts))
    test_pos = np.sort(np.concatenate(test_parts))
    y_train = y.iloc[train_pos]
    y_test = y.iloc[test_pos]
    if isinstance(X, pd.DataFrame) and len(X) == len(y):
        X_train = X.iloc[train_pos]
        X_test = X.iloc[test_pos]
    else:
        X_train, X_test = None, None

    train_handle = f"data_{uuid.uuid4().hex[:8]}"
    test_handle = f"data_{uuid.uuid4().hex[:8]}"
    base_meta = data_info.get("metadata", {}).copy()

    def _meta(split_name: str, y_split: Any, X_split: Any) -> dict[str, Any]:
        meta = {
            **base_meta,
            "split": split_name,
            "split_type": "panel_temporal",
            "rows": len(y_split),
            "n_instances": y_split.index.droplevel(-1).nunique(),
            "parent_handle": data_handle,
        }
        _metadata_bounds(y_split, meta)
        return meta

    executor._register_data_handle(
        train_handle,
        {
            "y": y_train,
            "X": X_train,
            "metadata": _meta("train", y_train, X_train),
            "validation": data_info.get("validation", {}),
            "config": data_info.get("config", {}),
        },
    )
    executor._register_data_handle(
        test_handle,
        {
            "y": y_test,
            "X": X_test,
            "metadata": _meta("test", y_test, X_test),
            "validation": data_info.get("validation", {}),
            "config": data_info.get("config", {}),
        },
    )
    return {
        "success": True,
        "train_handle": train_handle,
        "test_handle": test_handle,
        "cutoff": str(time_values[train_pos].max()),
        "train_size": len(y_train),
        "n_test": len(y_test),
        "split_type": "panel_temporal",
        "n_instances": len(groups),
    }


def split_data_tool(
    data_handle: str,
    test_size: float | None = None,
    fh: list[int] | int | None = None,
    random_state: int | None = None,
) -> dict[str, Any]:
    """Split a time series data handle into train and test sets.

    Uses sktime's temporal_train_test_split() when available, falling
    back to a pandas-based implementation. Exactly one of `test_size`
    or `fh` must be provided. Panel targets split temporally per instance;
    supervised panels (feature panel + per-instance labels) split by instance.

    Parameters
    ----------
    data_handle : str
        Handle ID of the loaded data to split (from load_data_source).
    test_size : float or None, default=None
        Fraction of the data to hold out for testing (0.0–1.0).
        The number of test observations is rounded up, as in sktime.
        The split must leave at least one training observation.
        Mutually exclusive with `fh`.
    fh : int, list of int, or None, default=None
        Forecast horizon — the number of final time steps to reserve
        as the test set. Can be a single int or a list of relative
        step indices. Mutually exclusive with `test_size`.
    random_state : int or None, default=None
        Seed for supervised-panel instance splits (default 0 for reproducible splits).

    Returns
    -------
    dict
        Dictionary containing the split train/test handles and metadata:

        - ``"success"`` (bool) -- True if the split completed successfully, False otherwise.
        - ``"train_handle"`` (str) -- The new unique data handle ID representing the training set.
        - ``"test_handle"`` (str) -- The new unique data handle ID representing the test set.
        - ``"cutoff"`` (str) -- The cutoff timestamp indicating the last training timestamp.
        - ``"train_size"`` (int) -- Number of observations (instances for supervised panels) in train.
        - ``"n_test"`` (int) -- Number of observations (instances for supervised panels) in test.
        - ``"error"`` (str, optional) -- Error message if "success" is False.
    """
    executor = get_executor()

    # --- validation --------------------------------------------------------
    if data_handle not in executor._data_handles:
        return {
            "success": False,
            **executor.data_handle_missing(data_handle),
        }

    if test_size is not None and fh is not None:
        return {
            "success": False,
            "error": "Provide exactly one of 'test_size' or 'fh', not both.",
        }

    if test_size is None and fh is None:
        return {
            "success": False,
            "error": "Provide at least one of 'test_size' or 'fh'.",
        }

    if test_size is not None and (test_size <= 0.0 or test_size >= 1.0):
        return {
            "success": False,
            "error": f"test_size must be between 0.0 and 1.0 (exclusive), got {test_size}",
        }

    if fh is not None:
        if isinstance(fh, int):
            if fh < 1:
                return {
                    "success": False,
                    "error": f"fh must be a positive integer, got {fh}",
                }
        elif isinstance(fh, list):
            if not fh or not all(isinstance(step, int) and step > 0 for step in fh):
                return {
                    "success": False,
                    "error": "fh must be a non-empty list of positive integers.",
                }
        else:
            return {
                "success": False,
                "error": f"fh must be an integer or list of integers, got {type(fh).__name__}",
            }
        # A hold-out longer than SKTIME_MCP_MAX_HORIZON could never be
        # forecast, so apply predict's cap here too (F-24).
        cap_error = horizon_cap_error(fh if isinstance(fh, int) else max(fh))
        if cap_error:
            return {"success": False, "error": cap_error.replace("horizon=", "fh=", 1)}

    data_info = executor._data_handles[data_handle]
    y = data_info["y"]
    X = data_info.get("X")

    if _is_supervised_panel_info(data_info):
        if fh is not None:
            return {
                "success": False,
                "error": (
                    "fh is a temporal forecast horizon; supervised panel data splits "
                    "by instance — use test_size instead."
                ),
            }
        try:
            return _split_supervised_panel(
                executor, data_handle, data_info, y, X, test_size, random_state
            )
        except Exception as e:
            logger.exception("Error splitting supervised panel data")
            return {"success": False, "error": str(e), "error_type": type(e).__name__}

    if isinstance(y, (pd.Series, pd.DataFrame)) and isinstance(y.index, pd.MultiIndex):
        try:
            return _split_panel_temporal(executor, data_handle, data_info, y, X, test_size, fh)
        except Exception as e:
            logger.exception("Error splitting panel data")
            return {"success": False, "error": str(e), "error_type": type(e).__name__}

    try:
        from sktime.datatypes import get_cutoff
        from sktime.split import temporal_train_test_split

        n = len(y)

        if test_size is not None:
            n_test = max(1, math.ceil(n * test_size))
        elif isinstance(fh, int):
            n_test = fh
        else:
            n_test = max(fh)

        if n_test >= n:
            return {
                "success": False,
                "error": (
                    f"Test set would be {n_test} samples but the series only has {n} observations."
                ),
            }

        if X is not None:
            y_train, y_test, X_train, X_test = temporal_train_test_split(y, X, test_size=n_test)
        else:
            y_train, y_test = temporal_train_test_split(y, test_size=n_test)
            X_train, X_test = None, None

        # --- cutoff -------------------------------------------------------
        cutoff = str(get_cutoff(y_train))

        # --- register handles --------------------------------------------
        train_handle = f"data_{uuid.uuid4().hex[:8]}"
        test_handle = f"data_{uuid.uuid4().hex[:8]}"

        base_meta = data_info.get("metadata", {}).copy()

        train_meta = {
            **base_meta,
            "split": "train",
            "rows": len(y_train),
            "start_date": str(y_train.index[0]),
            "end_date": str(y_train.index[-1]),
            "parent_handle": data_handle,
        }
        test_meta = {
            **base_meta,
            "split": "test",
            "rows": len(y_test),
            "start_date": str(y_test.index[0]),
            "end_date": str(y_test.index[-1]),
            "parent_handle": data_handle,
        }

        executor._register_data_handle(
            train_handle,
            {
                "y": y_train,
                "X": X_train,
                "metadata": train_meta,
                "validation": data_info.get("validation", {}),
                "config": data_info.get("config", {}),
            },
        )
        executor._register_data_handle(
            test_handle,
            {
                "y": y_test,
                "X": X_test,
                "metadata": test_meta,
                "validation": data_info.get("validation", {}),
                "config": data_info.get("config", {}),
            },
        )

        return {
            "success": True,
            "train_handle": train_handle,
            "test_handle": test_handle,
            "cutoff": cutoff,
            "train_size": len(y_train),
            "n_test": len(y_test),
        }

    except Exception as e:
        logger.exception("Error splitting data")
        return {
            "success": False,
            "error": str(e),
            "error_type": type(e).__name__,
        }
