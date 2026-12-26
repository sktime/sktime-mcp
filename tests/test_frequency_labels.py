"""Frequency metadata must be a pandas freq string, not an offset repr (#628)."""

import pandas as pd

from sktime_mcp.data.base import frequency_label
from sktime_mcp.runtime.executor import get_executor
from sktime_mcp.tools.inspect_data import inspect_data_tool


def _load(index, values=None):
    values = list(range(len(index))) if values is None else values
    df = pd.DataFrame({"date": index, "value": values})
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


def test_frequency_label_uses_freqstr_not_offset_repr():
    monthly = pd.date_range("2020-01-31", periods=6, freq=pd.offsets.MonthEnd())
    daily = pd.date_range("2020-01-01", periods=6, freq="D")
    weekly = pd.date_range("2024-01-01", periods=6, freq="W-MON")

    assert frequency_label(monthly) == monthly.freqstr
    assert frequency_label(daily) == "D"
    assert frequency_label(weekly) == "W-MON"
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
            assert not str(freq).startswith("<")
            assert not str(inspected).startswith("<")
        finally:
            executor._data_handles.pop(handle, None)
