"""Classifier/clusterer predict must keep the instance index of X (#630)."""

from sktime.datasets import load_unit_test

from sktime_mcp.runtime.executor import get_executor
from sktime_mcp.tools.fit_predict import fit_tool, predict_tool
from sktime_mcp.tools.instantiate import instantiate_tool


def test_classifier_predict_is_keyed_by_instance_index():
    X, _ = load_unit_test(return_X_y=True)
    handle = instantiate_tool("DummyClassifier(strategy='most_frequent')")["handle"]
    executor = get_executor()
    try:
        assert fit_tool(handle, X_dataset="unit_test", y_dataset="unit_test")["success"]
        res = predict_tool(handle, X_dataset="unit_test")
        assert res["success"], res
        preds = res["predictions"]
        assert isinstance(preds, dict)
        assert list(preds) == [str(i) for i in X.index]
        assert set(preds.values()) == {"1"}
        assert "prediction_handle" in res
        stored = executor._data_handles[res["prediction_handle"]]["y"]
        assert list(stored.index) == list(X.index)
    finally:
        executor._handle_manager.release_handle(handle)
        if res.get("prediction_handle"):
            executor._data_handles.pop(res["prediction_handle"], None)


def test_regressor_predict_is_keyed_by_instance_index():
    X, _ = load_unit_test(return_X_y=True)
    handle = instantiate_tool("DummyRegressor()")["handle"]
    executor = get_executor()
    res = {}
    try:
        assert fit_tool(handle, X_dataset="unit_test", y_dataset="unit_test")["success"]
        res = predict_tool(handle, X_dataset="unit_test")
        assert res["success"], res
        assert isinstance(res["predictions"], dict)
        assert list(res["predictions"]) == [str(i) for i in X.index]
        assert "prediction_handle" in res
    finally:
        executor._handle_manager.release_handle(handle)
        if res.get("prediction_handle"):
            executor._data_handles.pop(res["prediction_handle"], None)
