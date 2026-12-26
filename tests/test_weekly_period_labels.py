"""Weekly loads must keep observation timestamps, not week-range period labels (#629)."""

import warnings

import pandas as pd

from sktime_mcp.runtime.executor import _to_period_index_if_possible, get_executor
from sktime_mcp.tools.fit_predict import fit_tool, predict_tool
from sktime_mcp.tools.inspect_data import inspect_data_tool
from sktime_mcp.tools.instantiate import instantiate_tool
from sktime_mcp.tools.split_data import split_data_tool


def _load(index):
    df = pd.DataFrame({"date": index, "value": range(len(index))})
    result = get_executor().load_data_source(
        {
            "type": "pandas",
            "data": df.to_dict(orient="list"),
            "time_column": "date",
            "target_column": "value",
        }
    )
    assert result["success"], result
    return result


def test_weekly_helper_keeps_datetime_index():
    idx = pd.date_range("2024-01-01", periods=8, freq="W-MON")
    out = _to_period_index_if_possible(pd.Series(range(8), index=idx))
    assert isinstance(out.index, pd.DatetimeIndex)
    assert out.index[0] == pd.Timestamp("2024-01-01")


def test_biweekly_helper_keeps_datetime_index():
    idx = pd.date_range("2024-01-01", periods=8, freq="2W-MON")
    out = _to_period_index_if_possible(pd.Series(range(8), index=idx))
    assert isinstance(out.index, pd.DatetimeIndex)
    assert str(out.index[0].date()) == "2024-01-01"


def test_business_day_helper_avoids_deprecated_period_dtype():
    idx = pd.bdate_range("2024-01-01", periods=8)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        out = _to_period_index_if_possible(pd.Series(range(8), index=idx))
    assert isinstance(out.index, pd.DatetimeIndex)


def test_monthly_helper_still_converts_to_period():
    idx = pd.date_range("2020-01-01", periods=8, freq="MS")
    out = _to_period_index_if_possible(pd.Series(range(8), index=idx))
    assert isinstance(out.index, pd.PeriodIndex)


def test_weekly_load_inspect_split_and_predict_keep_mondays():
    executor = get_executor()
    result = _load(pd.date_range("2024-01-01", periods=20, freq="W-MON"))
    handle = result["data_handle"]
    inst = instantiate_tool("NaiveForecaster()")
    model = inst["handle"]
    try:
        y = executor._data_handles[handle]["y"]
        assert isinstance(y.index, pd.DatetimeIndex)
        assert result["metadata"]["start_date"].startswith("2024-01-01")
        assert "/" not in result["metadata"]["start_date"]

        inspected = inspect_data_tool(handle)
        assert inspected["success"], inspected
        assert next(iter(inspected["head"])).startswith("2024-01-01")
        assert "/" not in inspected["cutoff"]

        split = split_data_tool(handle, test_size=0.2)
        assert split["success"], split
        assert "/" not in split["cutoff"]

        assert fit_tool(model, y_handle=handle)["success"]
        pred = predict_tool(model, horizon=1)
        assert pred["success"], pred
        key = next(iter(pred["predictions"]))
        assert "/" not in key
        assert key.startswith("2024-05-20")
    finally:
        executor._handle_manager.release_handle(model)
        executor._data_handles.pop(handle, None)
        for extra in list(executor._data_handles):
            meta = executor._data_handles[extra].get("metadata", {})
            if meta.get("parent_handle") == handle or meta.get("source") == "prediction":
                executor._data_handles.pop(extra, None)
