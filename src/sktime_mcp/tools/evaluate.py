"""
evaluate tool for sktime MCP.

Cross-validates an estimator on a dataset.
"""

import logging
from typing import Any

from sktime_mcp.runtime.executor import (
    _align_panel_labels,
    _build_evaluate_result,
    _check_step_length,
    _evaluate_window,
    _is_panel,
    _panel_instance_index,
    _positive_integer,
    _resolve_metric_scoring,
    _resolve_task_metrics,
    _run_evaluate,
    _run_evaluate_panel,
    _validate_fh,
    get_executor,
)
from sktime_mcp.runtime.jobs import get_job_manager, start_background_job

logger = logging.getLogger(__name__)


def _validate_evaluate_inputs(executor, estimator_handle: str, y: str) -> dict[str, Any] | None:
    """Reject non-forecasters and non-Series targets before any CV work.

    Returns an error dict to short-circuit on, or None when inputs are valid.
    Cross-validation here uses an ExpandingWindowSplitter and forecasting
    metrics, which only make sense for a forecaster on a single Series.
    """
    import pandas as pd

    try:
        instance = executor._handle_manager.get_instance(estimator_handle)
    except KeyError:
        return {
            "success": False,
            "error": executor._handle_manager.describe_missing(estimator_handle),
        }

    get_tag = getattr(instance, "get_class_tag", None)
    obj_type = get_tag("object_type", "") if callable(get_tag) else ""
    if obj_type in ("classifier", "regressor"):
        # Panel classification/regression validation happens after resolving
        # the feature panel and label vector.
        return None
    if obj_type != "forecaster":
        return {
            "success": False,
            "error": (
                f"evaluate cross-validates forecasters, classifiers and regressors, but "
                f"this handle is a {obj_type or 'non-forecaster object'}. Use call_method "
                "for non-forecaster estimators."
            ),
        }

    # Resolve y and confirm it is a numeric Series (not Panel/Hierarchical, and
    # not categorical label data from a classification dataset).
    y_res = executor._resolve_source(y)
    if not y_res["success"]:
        return y_res
    _y = y_res["data"]
    try:
        from sktime.datatypes import check_is_scitype

        is_series = check_is_scitype(_y, scitype="Series", return_metadata=[])[0]
    except Exception:
        is_series = True  # let the downstream run surface an unusual case
    if not is_series:
        return {
            "success": False,
            "error": (
                "evaluate expects a univariate/Series target, but the given y is Panel "
                "or Hierarchical scitype. Forecasting CV is not defined for panel data."
            ),
        }

    import numpy as np

    if isinstance(_y, pd.Series):
        numeric = pd.api.types.is_numeric_dtype(_y)
    elif isinstance(_y, pd.DataFrame):
        numeric = all(pd.api.types.is_numeric_dtype(_y[c]) for c in _y.columns)
    elif isinstance(_y, np.ndarray):
        numeric = np.issubdtype(_y.dtype, np.number)
    else:
        numeric = True
    if not numeric:
        return {
            "success": False,
            "error": (
                f"evaluate needs a numeric forecasting target, but y '{y}' is non-numeric "
                "(categorical/label data — this looks like classification data, not a "
                "forecasting series)."
            ),
        }
    return None


def evaluate_tool(
    estimator_handle: str,
    y: str,
    X: str | None = None,
    cv_folds: int = 3,
    metric: str | None = None,
    initial_window: int | None = None,
    fh: int | list[int] | None = None,
    step_length: int = 1,
    run_async: bool = False,
) -> dict[str, Any]:
    """
    Cross-validate an estimator on a dataset.

    y and X accept data_handle ids or built-in demo dataset names.
    Each fold trains on an expanding window and scores the ``fh`` steps after
    its cutoff (int n -> steps 1..n; list -> exactly those steps; default 1).
    Cutoffs advance by ``step_length`` (default 1). Without ``initial_window``,
    exactly ``cv_folds`` folds are run, the last ending at the final observation.
    Set run_async=True to run as a background job.
    """
    try:
        horizon = _validate_fh(fh)
        step_length = _check_step_length(step_length)
        if initial_window is None:
            cv_folds = _positive_integer(cv_folds, "cv_folds")
        else:
            initial_window = _positive_integer(initial_window, "initial_window")
    except ValueError as e:
        return {"success": False, "error": str(e)}

    executor = get_executor()

    # Scitype validation up front, so async calls reject synchronously instead
    # of burning a background job on invalid inputs (#535).
    invalid = _validate_evaluate_inputs(executor, estimator_handle, y)
    if invalid is not None:
        return invalid

    try:
        instance = executor._handle_manager.get_instance(estimator_handle)
    except KeyError:
        return {
            "success": False,
            "error": executor._handle_manager.describe_missing(estimator_handle),
        }
    obj_type = instance.get_class_tag("object_type", "")

    if obj_type in ("classifier", "regressor"):
        sources = executor._resolve_supervised_evaluate_sources(y, X)
        if not sources["success"]:
            return sources
        _y, _X = sources["y"], sources["X"]
        try:
            if _X is None or not _is_panel(_X):
                raise ValueError(
                    f"evaluate needs a feature panel X for a {obj_type}; pass X as a "
                    "data handle holding the panel/exogenous features (or y as a "
                    "supervised panel handle)."
                )
            _align_panel_labels(_y, _X)
            n_instances = len(_panel_instance_index(_X))
            if cv_folds < 2:
                raise ValueError("cv_folds must be at least 2 for panel evaluation.")
            if cv_folds > n_instances:
                raise ValueError(
                    f"cv_folds={cv_folds} exceeds the number of panel instances ({n_instances})."
                )
            _resolve_task_metrics(obj_type, metric)
        except ValueError as exc:
            return {"success": False, "error": str(exc)}

        if run_async:
            estimator_name = executor._handle_manager.get_info(estimator_handle).estimator_name
            return start_background_job(
                get_job_manager(),
                lambda job_id: executor.evaluate_async(
                    handle_id=estimator_handle,
                    y=y,
                    X=X,
                    cv_folds=cv_folds,
                    metric=metric,
                    initial_window=initial_window,
                    fh=fh,
                    step_length=step_length,
                    job_id=job_id,
                ),
                job_type="evaluate",
                estimator_handle=estimator_handle,
                estimator_name=estimator_name,
                dataset_name=y,
                total_steps=3,
            )
        try:
            fold_results, metrics, summary, cv_info, predictions = _run_evaluate_panel(
                instance, _y, _X, obj_type, cv_folds, metric
            )
        except Exception as e:
            logger.exception("Error during panel evaluate")
            return {"success": False, "error": str(e)}
        result = {
            "success": True,
            "task": "classification" if obj_type == "classifier" else "regression",
            "metrics": metrics,
            "fold_results": fold_results,
            "summary": summary,
            "cv_folds_run": len(fold_results),
            "cv_folds_requested": cv_folds,
            "n_instances": cv_info["n_instances"],
            "predictions": predictions,
        }
        if sources["exogenous"]:
            result["exogenous"] = sources["exogenous"]
        return result

    # X=<handle> resolves to that handle's exogenous columns, a y handle's
    # stored X is used when X is omitted, and X == y (a handle) is refused as
    # target leakage (F-05). Resolved here so async calls reject synchronously.
    sources = executor._resolve_evaluate_sources(y, X)
    if not sources["success"]:
        return sources
    try:
        _evaluate_window(len(sources["y"]), cv_folds, initial_window, horizon, step_length)
    except ValueError as exc:
        return {"success": False, "error": str(exc)}

    if run_async:
        # _validate_evaluate_inputs already rejected a missing handle; this
        # only guards the window between that check and job creation.
        try:
            estimator_name = executor._handle_manager.get_info(estimator_handle).estimator_name
        except KeyError:
            return {
                "success": False,
                "error": executor._handle_manager.describe_missing(estimator_handle),
            }

        return start_background_job(
            get_job_manager(),
            lambda job_id: executor.evaluate_async(
                handle_id=estimator_handle,
                y=y,
                X=X,
                cv_folds=cv_folds,
                metric=metric,
                initial_window=initial_window,
                fh=fh,
                step_length=step_length,
                job_id=job_id,
            ),
            job_type="evaluate",
            estimator_handle=estimator_handle,
            estimator_name=estimator_name,
            dataset_name=y,
            total_steps=3,
        )

    _y, _X = sources["y"], sources["X"]

    scoring = None
    if metric:
        scoring = _resolve_metric_scoring(metric)
        if scoring is None:
            return {
                "success": False,
                "error": (
                    f"Unknown metric: {metric}. "
                    "Check available metrics with query_registry(task='metric')."
                ),
            }

    try:
        fold_results, metrics, summary, cv_info = _run_evaluate(
            instance, _y, _X, cv_folds, scoring, initial_window, fh, step_length
        )
    except Exception as e:
        logger.exception("Error during evaluate")
        return {"success": False, "error": str(e)}

    result = _build_evaluate_result(
        fold_results, metrics, summary, cv_info, cv_folds, initial_window
    )
    if sources["exogenous"]:
        result["exogenous"] = sources["exogenous"]
    return result
