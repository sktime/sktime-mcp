"""A failed ``fit`` must leave a previously fitted handle usable.

``update`` and native ``call_method`` training already restore the last
working model. The ``fit`` tool used the same live instance, so a rejected
refit could wipe fitted state while the handle still looked trained.
"""

import pandas as pd
from sktime.forecasting.naive import NaiveForecaster

from sktime_mcp.runtime.executor import get_executor
from sktime_mcp.tools.fit_predict import fit_tool, predict_tool


class _RejectingForecaster(NaiveForecaster):
    """Mimics sktime's failure mode: mutate fitted state, then raise."""

    def __init__(self, reject=False, **kwargs):
        self.reject = reject
        super().__init__(**kwargs)

    def _fit(self, y, X=None, fh=None):
        if self.reject:
            self._is_fitted = False
            raise ValueError("fit rejected after mutating the instance")
        return super()._fit(y, X=X, fh=fh)


def test_failed_refit_keeps_previous_forecast():
    executor = get_executor()
    y = pd.Series([1.0, 2.0, 3.0])
    model = _RejectingForecaster(reject=False)
    handle = executor._handle_manager.create_handle("_RejectingForecaster", model, {})
    try:
        assert executor.fit(handle, y=y)["success"]
        before = executor.predict(handle, fh=[1])
        assert before["success"], before
        assert list(before["predictions"].values()) == [3.0]

        model.reject = True
        result = executor.fit(handle, y=pd.Series([4.0, 5.0, 6.0]))
        assert result["success"] is False
        assert "fit rejected" in result["error"]

        after = executor.predict(handle, fh=[1])
        assert after["success"], after
        assert list(after["predictions"].values()) == [3.0]
        assert executor._handle_manager.is_fitted(handle)
    finally:
        executor._handle_manager.release_handle(handle)


def test_failed_first_fit_leaves_handle_unfitted():
    executor = get_executor()
    handle = executor._handle_manager.create_handle(
        "_RejectingForecaster", _RejectingForecaster(reject=True), {}
    )
    try:
        result = fit_tool(handle, y_dataset="airline")
        assert result["success"] is False
        assert executor._handle_manager.is_fitted(handle) is False
        predict = predict_tool(handle, horizon=1)
        assert predict["success"] is False
    finally:
        executor._handle_manager.release_handle(handle)


class _UncopyableForecaster(NaiveForecaster):
    """Fitted state that cannot be snapshotted before a refit."""

    def __deepcopy__(self, memo):
        raise TypeError("cannot snapshot this fitted model")


def test_snapshot_failure_keeps_previous_forecast():
    executor = get_executor()
    y = pd.Series([1.0, 2.0, 3.0])
    handle = executor._handle_manager.create_handle(
        "_UncopyableForecaster", _UncopyableForecaster(), {}
    )
    try:
        assert executor.fit(handle, y=y)["success"]
        result = executor.fit(handle, y=pd.Series([4.0, 5.0, 6.0]))
        assert result["success"] is False
        assert "snapshot" in result["error"]
        after = executor.predict(handle, fh=[1])
        assert after["success"], after
        assert list(after["predictions"].values()) == [3.0]
        assert executor._handle_manager.is_fitted(handle)
    finally:
        executor._handle_manager.release_handle(handle)


def test_successful_refit_still_replaces_the_model():
    executor = get_executor()
    handle = executor._handle_manager.create_handle("NaiveForecaster", NaiveForecaster(), {})
    try:
        first = pd.Series([1.0, 2.0, 3.0])
        second = pd.Series([10.0, 20.0, 30.0])
        assert executor.fit(handle, y=first)["success"]
        assert executor.fit(handle, y=second)["success"]
        forecast = executor.predict(handle, fh=[1])
        assert forecast["success"], forecast
        assert list(forecast["predictions"].values()) == [30.0]
    finally:
        executor._handle_manager.release_handle(handle)
