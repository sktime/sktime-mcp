"""update must require data and roll back on failure.

Previously update() with no data arguments returned success having done
nothing, and a REJECTED update left the live instance in sktime's
mid-update broken state — predict then failed with "has not been fitted
yet" while the handle manager still reported fitted=True.
"""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pandas as pd
import pytest
from sktime.forecasting.naive import NaiveForecaster

from sktime_mcp.runtime.executor import get_executor
from sktime_mcp.tools.fit_predict import update_tool


class _RejectingForecaster(NaiveForecaster):
    """Mimics sktime's failure mode: mutate fitted state, then raise."""

    def _update(self, y, X=None, update_params=True):
        self._is_fitted = False
        raise ValueError("update rejected after mutating the instance")


@pytest.fixture
def fitted_handle():
    executor = get_executor()
    idx = pd.date_range("2020-01-01", periods=24, freq="MS")
    y = pd.Series([float(100 + i) for i in range(24)], index=idx)
    executor._data_handles["upd_train"] = {"y": y}
    handle = executor._handle_manager.create_handle("NaiveForecaster", NaiveForecaster(), {})
    fit_res = executor.fit(handle, y=y)
    assert fit_res["success"]
    yield handle
    executor._handle_manager.release_handle(handle)
    executor._data_handles.pop("upd_train", None)
    executor._data_handles.pop("upd_new", None)


def test_update_without_data_is_rejected(fitted_handle):
    result = update_tool(estimator_handle=fitted_handle)
    assert result["success"] is False
    assert "requires new data" in result["error"]


def test_failed_update_rolls_back_fitted_state():
    executor = get_executor()
    idx = pd.date_range("2020-01-01", periods=24, freq="MS")
    y = pd.Series([float(100 + i) for i in range(24)], index=idx)
    handle = executor._handle_manager.create_handle(
        "_RejectingForecaster", _RejectingForecaster(), {}
    )
    assert executor.fit(handle, y=y)["success"]
    executor._data_handles["upd_new"] = {"y": y.iloc[-3:]}
    try:
        # the forecaster corrupts its own fitted state and then raises,
        # which is what a rejected sktime update does deep inside
        result = update_tool(estimator_handle=handle, y_handle="upd_new")
        assert result["success"] is False
        assert "update rejected" in result["error"]
        fitted_handle = handle

        # the estimator must still predict from its original fitted state
        predict_res = executor.predict(fitted_handle, fh=[1, 2])
        assert predict_res["success"], (
            f"estimator was corrupted by the failed update: {predict_res.get('error')}"
        )
    finally:
        executor._handle_manager.release_handle(handle)
        executor._data_handles.pop("upd_new", None)


def test_successful_update_still_works(fitted_handle):
    executor = get_executor()
    idx = pd.date_range("2022-01-01", periods=3, freq="MS")
    executor._data_handles["upd_new"] = {"y": pd.Series([200.0, 210.0, 220.0], index=idx)}
    result = update_tool(estimator_handle=fitted_handle, y_handle="upd_new")
    assert result["success"], result

    predict_res = executor.predict(fitted_handle, fh=[1])
    assert predict_res["success"]


@pytest.mark.parametrize("method", ["fit", "update"])
def test_failed_native_training_restores_predictions(method):
    """A failed refit or update must leave the original forecast available."""
    executor = get_executor()
    handle = executor._handle_manager.create_handle(
        "_RejectingForecaster", _RejectingForecaster(), {}
    )
    try:
        y = pd.Series([1.0, 2.0, 3.0])
        assert executor.fit(handle, y=y)["success"]
        new_y = None if method == "fit" else pd.Series([4.0], index=[3])
        result = executor.call_method(handle, method, {"y": new_y})
        assert not result["success"]
        forecast = executor.predict(handle, fh=[1])
        assert forecast["success"], forecast
        assert list(forecast["predictions"].values()) == [3.0]
    finally:
        executor._handle_manager.release_handle(handle)


def test_native_training_cannot_overwrite_background_fit(fitted_handle, monkeypatch):
    executor = get_executor()
    started, resume = Event(), Event()
    original_fit = NaiveForecaster.fit

    def paused_fit(self, y, *args, **kwargs):
        if y is not None:
            started.set()
            assert resume.wait(timeout=10)
        return original_fit(self, y, *args, **kwargs)

    monkeypatch.setattr(NaiveForecaster, "fit", paused_fit)
    with ThreadPoolExecutor(max_workers=1) as pool:
        # fit_async runs this same call in its worker.
        worker = pool.submit(executor.fit, fitted_handle, pd.Series([2.0, 7.0]))
        try:
            assert started.wait(timeout=10)
            for result in (
                executor.call_method(fitted_handle, "fit", {"y": None}),
                executor.call_method(fitted_handle, "update", {"y": None}),
                executor.fit(fitted_handle, y=None),
                executor.update(fitted_handle, y=None),
            ):
                assert not result["success"]
                assert "already in progress" in result["error"]
        finally:
            resume.set()
        assert worker.result()["success"]

    forecast = executor.predict(fitted_handle, fh=[1])
    assert list(forecast["predictions"].values()) == [7.0]
