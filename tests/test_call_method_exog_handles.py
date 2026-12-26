"""call_method X_data_handle must inject exogenous columns, not the target.

``fit`` / ``predict`` already route a handle's stored X (F-05). ``call_method``
still mapped every ``*_data_handle`` to the handle's ``y``, so a forecaster
fitted with ``X_data_handle`` silently received the target as X. Predicting
with the test handle then leaked future y and looked like a perfect forecast.
"""

import contextlib

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sktime.detection.bs import BinarySegmentation
from sktime.forecasting.compose import YfromX
from sktime.forecasting.naive import NaiveForecaster
from sktime.param_est.compose import FunctionParamFitter
from sktime.param_est.impulse import ImpulseResponseFunction
from sktime.pipeline.pipeline import Pipeline
from sktime.transformations.hierarchical.reconcile import BottomUpReconciler
from sktime.transformations.series.boxcox import BoxCoxTransformer

from sktime_mcp.runtime.executor import get_executor

TRAIN = "cm_exog_train"
TEST = "cm_exog_test"
NO_X = "cm_exog_none"


def _frames():
    idx = pd.period_range("2020-01", periods=24, freq="M")
    promo = np.array([1.0 if i % 3 == 0 else 0.0 for i in range(24)])
    X = pd.DataFrame({"promo": promo}, index=idx)
    y = pd.Series(100.0 + 40.0 * promo, index=idx, name="sales")
    return y, X


@pytest.fixture
def executor():
    ex = get_executor()
    y, X = _frames()
    # Poison the test target so a leak of y-as-X cannot match the promo forecast.
    y_test = pd.Series(np.zeros(6), index=y.index[18:], name="sales")
    ex._data_handles[TRAIN] = {
        "y": y.iloc[:18],
        "X": X.iloc[:18],
        "metadata": {},
        "validation": {},
        "config": {},
    }
    ex._data_handles[TEST] = {
        "y": y_test,
        "X": X.iloc[18:],
        "metadata": {},
        "validation": {},
        "config": {},
    }
    ex._data_handles[NO_X] = {
        "y": y.iloc[:18].copy(),
        "X": None,
        "metadata": {},
        "validation": {},
        "config": {},
    }
    yield ex
    for handle in (TRAIN, TEST, NO_X):
        ex._data_handles.pop(handle, None)


@pytest.fixture
def forecaster(executor):
    handle = executor._handle_manager.create_handle("YfromX", YfromX(LinearRegression()), {})
    yield handle
    with contextlib.suppress(KeyError):
        executor._handle_manager.release_handle(handle)


def test_call_method_x_data_handle_uses_exogenous_columns(executor, forecaster):
    fit = executor.call_method(forecaster, "fit", {"y_data_handle": TRAIN, "X_data_handle": TRAIN})
    assert fit["success"], fit

    pred = executor.call_method(
        forecaster, "predict", {"fh": [1, 2, 3, 4, 5, 6], "X_data_handle": TEST}
    )
    assert pred["success"], pred
    values = np.array(list(pred["result"].values()), dtype=float)
    expected = 100.0 + 40.0 * executor._data_handles[TEST]["X"]["promo"].to_numpy()
    np.testing.assert_allclose(values, expected, atol=1e-6)
    leaked = executor._data_handles[TEST]["y"].to_numpy()
    assert not np.allclose(values, leaked), "predict used the test target as X"


def test_call_method_x_pred_data_handle_uses_exogenous_columns(executor, forecaster):
    pred = executor.call_method(
        forecaster,
        "fit_predict",
        {
            "y_data_handle": TRAIN,
            "X_data_handle": TRAIN,
            "fh": [1, 2, 3, 4, 5, 6],
            "X_pred_data_handle": TEST,
        },
    )
    assert pred["success"], pred
    values = np.array(list(pred["result"].values()), dtype=float)
    expected = 100.0 + 40.0 * executor._data_handles[TEST]["X"]["promo"].to_numpy()
    np.testing.assert_allclose(values, expected, atol=1e-6)
    leaked = executor._data_handles[TEST]["y"].to_numpy()
    assert not np.allclose(values, leaked), "fit_predict used the test target as X_pred"


def test_call_method_x_data_handle_without_exog_errors(executor, forecaster):
    result = executor.call_method(
        forecaster, "fit", {"y_data_handle": TRAIN, "X_data_handle": NO_X}
    )
    assert result["success"] is False
    assert NO_X in result["error"]
    assert "no exogenous" in result["error"]
    assert "exog_columns" in result["error"]


def test_call_method_y_data_handle_still_injects_target(executor):
    naive = executor._handle_manager.create_handle("NaiveForecaster", NaiveForecaster(), {})
    try:
        fitted = executor.call_method(naive, "fit", {"y_data_handle": TRAIN})
        assert fitted["success"], fitted
        pred = executor.call_method(naive, "predict", {"fh": [1]})
        assert pred["success"], pred
    finally:
        executor._handle_manager.release_handle(naive)


def test_transformer_x_data_handle_uses_series_even_when_exog_present(executor):
    y, X = _frames()
    executor._data_handles["cm_tf"] = {
        "y": y,
        "X": X,
        "metadata": {},
        "validation": {},
        "config": {},
    }
    handle = executor._handle_manager.create_handle("BoxCoxTransformer", BoxCoxTransformer(), {})
    try:
        fitted = executor.call_method(handle, "fit", {"X_data_handle": "cm_tf"})
        assert fitted["success"], fitted
        transformed = executor.call_method(handle, "transform", {"X_data_handle": "cm_tf"})
        assert transformed["success"], transformed
        expected = BoxCoxTransformer().fit_transform(y)
        got = np.array(list(transformed["result"].values()), dtype=float)
        np.testing.assert_allclose(got, expected.to_numpy(dtype=float))
    finally:
        executor._data_handles.pop("cm_tf", None)
        with contextlib.suppress(KeyError):
            executor._handle_manager.release_handle(handle)


def test_detector_x_data_handle_still_uses_series(executor):
    series = pd.Series(np.r_[np.zeros(25), np.full(25, 10.0)])
    executor._data_handles["cm_det"] = {
        "y": series,
        "X": pd.DataFrame({"exog": np.zeros(len(series))}, index=series.index),
        "metadata": {},
        "validation": {},
        "config": {},
    }
    handle = executor._handle_manager.create_handle(
        "BinarySegmentation", BinarySegmentation(threshold=1), {}
    )
    try:
        fitted = executor.call_method(handle, "fit", {"X_data_handle": "cm_det"})
        assert fitted["success"], fitted
        points = executor.call_method(handle, "predict_points", {"X_data_handle": "cm_det"})
        assert points["success"], points
        ilocs = points["result"]["ilocs"]
        assert list(ilocs.values()) == [24]
    finally:
        executor._data_handles.pop("cm_det", None)
        with contextlib.suppress(KeyError):
            executor._handle_manager.release_handle(handle)


def test_param_fitter_x_data_handle_uses_series_even_when_exog_present(executor):
    y = pd.Series(np.arange(10.0, 22.0), index=pd.RangeIndex(12), name="y")
    X = pd.DataFrame({"exog": np.arange(12.0)}, index=y.index)
    executor._data_handles["cm_pf"] = {
        "y": y,
        "X": X,
        "metadata": {},
        "validation": {},
        "config": {},
    }
    fitter = FunctionParamFitter(param="mean", func=np.mean, X_type="np.ndarray")
    handle = executor._handle_manager.create_handle("FunctionParamFitter", fitter, {})
    try:
        fitted = executor.call_method(handle, "fit", {"X_data_handle": "cm_pf"})
        assert fitted["success"], fitted
        assert executor._handle_manager.get_instance(handle).mean_ == pytest.approx(float(y.mean()))
    finally:
        executor._data_handles.pop("cm_pf", None)
        with contextlib.suppress(KeyError):
            executor._handle_manager.release_handle(handle)


def test_impulse_response_steps_integer_still_routes_series(executor):
    """ImpulseResponseFunction.steps is an int, not a pipeline sequence."""
    y = pd.Series(np.arange(12.0), index=pd.RangeIndex(12), name="y")
    executor._data_handles["cm_irf"] = {
        "y": y,
        "X": pd.DataFrame({"exog": np.arange(12.0)}, index=y.index),
        "metadata": {},
        "validation": {},
        "config": {},
    }
    fitter = ImpulseResponseFunction()
    assert fitter.steps == 1
    try:
        assert "param_est" in executor._object_types(fitter)
        resolved = executor._resolve_call_method_data_handle(fitter, "cm_irf", "X")
        assert resolved["success"], resolved
        pd.testing.assert_series_equal(resolved["data"], y)
    finally:
        executor._data_handles.pop("cm_irf", None)


def test_pipeline_instance_object_type_routes_forecaster_x(executor):
    """Pipeline stores object_type on the instance, not the class."""
    with pytest.warns(UserWarning, match="generalised graphical pipeline"):
        pipe = Pipeline(steps=[{"skobject": YfromX(LinearRegression()), "name": "forecaster"}])
    assert pipe.get_class_tag("object_type", "") == ""
    assert pipe.get_tag("object_type", "", raise_error=False) == "forecaster"
    assert executor._object_types(pipe) == ["forecaster"]

    resolved = executor._resolve_call_method_data_handle(pipe, TRAIN, "X")
    assert resolved["success"], resolved
    pd.testing.assert_frame_equal(resolved["data"], executor._data_handles[TRAIN]["X"])

    pred = executor._resolve_call_method_data_handle(pipe, TEST, "X_pred")
    assert pred["success"], pred
    pd.testing.assert_frame_equal(pred["data"], executor._data_handles[TEST]["X"])

    missing = executor._resolve_call_method_data_handle(pipe, NO_X, "X")
    assert missing["success"] is False
    assert "no exogenous" in missing["error"]


def test_set_tags_cannot_route_forecaster_target_as_x(executor):
    """call_method can invoke set_tags; X routing must still treat a forecaster as one."""
    naive = NaiveForecaster()
    naive.set_tags(object_type="transformer")
    assert naive.get_tag("object_type") == "transformer"
    assert "forecaster" in executor._object_types(naive)

    resolved = executor._resolve_call_method_data_handle(naive, TRAIN, "X")
    assert resolved["success"], resolved
    pd.testing.assert_frame_equal(resolved["data"], executor._data_handles[TRAIN]["X"])

    missing = executor._resolve_call_method_data_handle(naive, NO_X, "X")
    assert missing["success"] is False
    assert "no exogenous" in missing["error"]

    with pytest.warns(UserWarning, match="generalised graphical pipeline"):
        pipe = Pipeline(steps=[{"skobject": YfromX(LinearRegression()), "name": "forecaster"}])
    pipe.set_tags(object_type="transformer")
    assert pipe.get_tag("object_type") == "transformer"
    assert "forecaster" in executor._object_types(pipe)

    pipe_resolved = executor._resolve_call_method_data_handle(pipe, TRAIN, "X")
    assert pipe_resolved["success"], pipe_resolved
    pd.testing.assert_frame_equal(pipe_resolved["data"], executor._data_handles[TRAIN]["X"])


def test_reconciler_list_object_type_uses_series_even_when_exog_present(executor):
    y, X = _frames()
    executor._data_handles["cm_rec"] = {
        "y": y,
        "X": X,
        "metadata": {},
        "validation": {},
        "config": {},
    }
    reconciler = BottomUpReconciler()
    assert "transformer" in reconciler.get_class_tag("object_type")
    handle = executor._handle_manager.create_handle("BottomUpReconciler", reconciler, {})
    try:
        resolved = executor._resolve_call_method_data_handle(reconciler, "cm_rec", "X")
        assert resolved["success"], resolved
        pd.testing.assert_series_equal(resolved["data"], y)
    finally:
        executor._data_handles.pop("cm_rec", None)
        with contextlib.suppress(KeyError):
            executor._handle_manager.release_handle(handle)
