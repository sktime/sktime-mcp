"""Frequency metadata must be a pandas freq string, not an offset repr (#628)."""

import pandas as pd

from sktime_mcp.data.base import frequency_label
from sktime_mcp.runtime.executor import get_executor
from sktime_mcp.tools.inspect_data import inspect_data_tool


def _load(index, values=None, frequency=None):
    values = list(range(len(index))) if values is None else values
    df = pd.DataFrame({"date": index, "value": values})
    config = {
        "type": "pandas",
        "data": df.to_dict(orient="list"),
        "time_column": "date",
        "target_column": "value",
    }
    if frequency is not None:
        config["frequency"] = frequency
    result = get_executor().load_data_source(config)
    assert result["success"], result
    return result


def test_frequency_label_uses_freqstr_not_offset_repr():
    monthly = pd.date_range("2020-01-31", periods=6, freq=pd.offsets.MonthEnd())
    daily = pd.date_range("2020-01-01", periods=6, freq="D")
    weekly = pd.date_range("2024-01-01", periods=6, freq="W-MON")
    mid_month = pd.date_range("2020-01-15", periods=6, freq=pd.DateOffset(months=1))

    assert frequency_label(monthly) == monthly.freqstr
    assert frequency_label(daily) == "D"
    assert frequency_label(weekly) == "W-MON"
    assert frequency_label(mid_month) is None
    assert "<" not in frequency_label(monthly)
    assert "<" not in frequency_label(daily)


def test_load_and_inspect_report_freq_strings():
    cases = [
        (pd.date_range("2020-01-31", periods=12, freq=pd.offsets.MonthEnd()), {"M", "ME"}),
        (pd.date_range("2020-01-01", periods=12, freq="D"), {"D"}),
        (pd.date_range("2024-01-01", periods=12, freq="W-MON"), {"W-MON"}),
        (pd.date_range("2020-01-01", periods=12, freq=pd.offsets.Hour()), {"h", "H"}),
    ]
    executor = get_executor()
    for index, allowed in cases:
        result = _load(index)
        handle = result["data_handle"]
        try:
            freq = result["metadata"]["frequency"]
            inspected = inspect_data_tool(handle)["freq"]
            assert freq in allowed, (index.freqstr, freq)
            assert inspected in allowed, (index.freqstr, inspected)
            assert freq == inspected, (index.freqstr, freq, inspected)
            assert not str(freq).startswith("<")
            assert not str(inspected).startswith("<")
        finally:
            executor._data_handles.pop(handle, None)


def test_monthly_load_and_inspect_agree_without_auto_format(monkeypatch):
    executor = get_executor()
    monkeypatch.setattr(executor, "_auto_format_enabled", False)
    index = pd.date_range("2020-01-31", periods=12, freq=pd.offsets.MonthEnd())
    handle = None
    try:
        result = _load(index)
        handle = result["data_handle"]
        freq = result["metadata"]["frequency"]
        inspected = inspect_data_tool(handle)["freq"]
        stored = executor._data_handles[handle]["metadata"]["frequency"]
        assert freq == inspected == stored
        assert freq in {"M", "ME"}
        assert not str(freq).startswith("<")
    finally:
        if handle is not None:
            executor._data_handles.pop(handle, None)


def test_month_start_frequency_round_trips(monkeypatch):
    executor = get_executor()
    index = pd.date_range("2020-01-01", periods=12, freq="MS")
    for auto_format in (True, False):
        monkeypatch.setattr(executor, "_auto_format_enabled", auto_format)
        handle = None
        reload_handle = None
        try:
            result = _load(index)
            handle = result["data_handle"]
            freq = result["metadata"]["frequency"]
            inspected = inspect_data_tool(handle)["freq"]
            assert freq == inspected == "MS"
            reloaded = _load(index, frequency=freq)
            reload_handle = reloaded["data_handle"]
            assert reloaded["metadata"]["frequency"] == "MS"
        finally:
            if handle is not None:
                executor._data_handles.pop(handle, None)
            if reload_handle is not None:
                executor._data_handles.pop(reload_handle, None)


def test_mid_month_load_does_not_report_offset_repr():
    executor = get_executor()
    index = pd.date_range("2020-01-15", periods=12, freq=pd.DateOffset(months=1))
    handle = None
    try:
        result = _load(index)
        handle = result["data_handle"]
        freq = result["metadata"]["frequency"]
        inspected = inspect_data_tool(handle)["freq"]
        assert freq == inspected
        assert freq in {"M", "ME"}
        assert not str(freq).startswith("<")
    finally:
        if handle is not None:
            executor._data_handles.pop(handle, None)


def test_async_period_index_load_keeps_period_frequency(monkeypatch):
    import asyncio

    executor = get_executor()
    monkeypatch.setattr(executor, "_auto_format_enabled", False)
    index = pd.period_range("2020-01-01", periods=12, freq="D")
    frame = pd.DataFrame({"value": range(len(index))}, index=index)
    handle = None
    try:
        result = asyncio.run(
            executor.load_data_source_async(
                {"type": "pandas", "data": frame, "target_column": "value"}
            )
        )
        assert result["success"], result
        handle = result["data_handle"]
        assert result["metadata"]["frequency"] == "D"
        assert inspect_data_tool(handle)["freq"] == "D"
    finally:
        if handle is not None:
            executor._data_handles.pop(handle, None)
