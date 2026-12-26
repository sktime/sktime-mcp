"""Classifier/clusterer predict must keep the instance index of X (#630)."""

import pandas as pd
from sktime.datasets import load_unit_test

from sktime_mcp.runtime.executor import _index_to_str, _instance_index, get_executor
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


def test_observation_level_multiindex_uses_instance_ids():
    index = pd.MultiIndex.from_tuples([("A", 0), ("B", 0)])
    X = pd.DataFrame({"v": [1.0, 2.0]}, index=index)
    assert list(_instance_index(X, 2)) == ["A", "B"]


def test_df_list_panel_predict_still_returns_labels():
    panel = [pd.DataFrame({"v": [1.0, 2.0]}), pd.DataFrame({"v": [3.0, 4.0]})]
    y = pd.Series(["a", "b"])
    handle = instantiate_tool("DummyClassifier(strategy='most_frequent')")["handle"]
    executor = get_executor()
    source = "clf_df_list"
    executor._data_handles[source] = {
        "y": y,
        "X": panel,
        "metadata": {},
        "validation": {},
        "config": {},
    }
    res = {}
    try:
        fit = fit_tool(handle, y_handle=source)
        assert fit["success"], fit
        res = predict_tool(handle, X_handle=source)
        assert res["success"], res
        assert list(res["predictions"]) == ["0", "1"]
    finally:
        executor._handle_manager.release_handle(handle)
        executor._data_handles.pop(source, None)
        if res.get("prediction_handle"):
            executor._data_handles.pop(res["prediction_handle"], None)


def test_collision_suffixes_do_not_steal_original_keys():
    index = pd.Index([1, "1", "1 (str)"])
    assert list(_index_to_str(index)) == ["1", "1 (str 2)", "1 (str)"]


def test_stringified_instance_ids_keep_colliding_predictions():
    X, y = load_unit_test(return_X_y=True)
    X = X.iloc[:2].copy()
    y = y[:2]
    X.index = pd.Index([1, "1"])
    handle = instantiate_tool("DummyClassifier(strategy='most_frequent')")["handle"]
    executor = get_executor()
    source = "clf_collide_ids"
    executor._data_handles[source] = {
        "y": pd.Series(y, index=X.index),
        "X": X,
        "metadata": {},
        "validation": {},
        "config": {},
    }
    res = {}
    try:
        fit = fit_tool(handle, y_handle=source)
        assert fit["success"], fit
        res = predict_tool(handle, X_handle=source)
        assert res["success"], res
        assert list(res["predictions"]) == ["1", "1 (str)"]
        assert len(res["predictions"]) == 2
    finally:
        executor._handle_manager.release_handle(handle)
        executor._data_handles.pop(source, None)
        if res.get("prediction_handle"):
            executor._data_handles.pop(res["prediction_handle"], None)


def test_short_datetime_instance_index_still_registers_handle():
    X, y = load_unit_test(return_X_y=True)
    X = X.iloc[:2].copy()
    y = y[:2]
    X.index = pd.DatetimeIndex(["2020-01-01", "2020-01-02"])
    handle = instantiate_tool("DummyClassifier(strategy='most_frequent')")["handle"]
    executor = get_executor()
    source = "clf_short_dt"
    executor._data_handles[source] = {
        "y": pd.Series(y, index=X.index),
        "X": X,
        "metadata": {},
        "validation": {},
        "config": {},
    }
    res = {}
    try:
        fit = fit_tool(handle, y_handle=source)
        assert fit["success"], fit
        res = predict_tool(handle, X_handle=source)
        assert res["success"], res
        assert list(res["predictions"]) == ["2020-01-01", "2020-01-02"]
        assert "prediction_handle" in res
    finally:
        executor._handle_manager.release_handle(handle)
        executor._data_handles.pop(source, None)
        if res.get("prediction_handle"):
            executor._data_handles.pop(res["prediction_handle"], None)


def test_classifier_predict_does_not_evict_the_source_handle():
    X, y = load_unit_test(return_X_y=True)
    handle = instantiate_tool("DummyClassifier(strategy='most_frequent')")["handle"]
    executor = get_executor()
    source = "clf_keep_source"
    executor._data_handles[source] = {
        "y": pd.Series(y, index=X.index),
        "X": X,
        "metadata": {},
        "validation": {},
        "config": {},
    }
    original_cap = executor._max_data_handles
    executor._max_data_handles = 3
    extras = []
    res = {}
    try:
        fit = fit_tool(handle, y_handle=source)
        assert fit["success"], fit
        for i in range(2):
            extra = f"clf_filler_{i}"
            extras.append(extra)
            executor._data_handles[extra] = {
                "y": pd.Series([1.0, 2.0, 3.0]),
                "X": None,
                "metadata": {},
                "validation": {},
                "config": {},
            }
        res = predict_tool(handle, X_handle=source)
        assert res["success"], res
        assert source in executor._data_handles
        again = predict_tool(handle, X_handle=source)
        assert again["success"], again
        if again.get("prediction_handle"):
            executor._data_handles.pop(again["prediction_handle"], None)
    finally:
        executor._max_data_handles = original_cap
        executor._handle_manager.release_handle(handle)
        executor._data_handles.pop(source, None)
        for extra in extras:
            executor._data_handles.pop(extra, None)
        if res.get("prediction_handle"):
            executor._data_handles.pop(res["prediction_handle"], None)
