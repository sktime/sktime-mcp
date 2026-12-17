"""Regression tests for time column detection in the pandas adapter (#220).

``load()`` only ran detection when the index was not a ``pd.Index``, which no
DataFrame satisfies, so a ``date`` column was never picked up.
"""

import numpy as np
import pandas as pd
import pytest

from sktime_mcp.data.adapters import PandasAdapter
from sktime_mcp.tools.data_tools import load_data_source_tool, release_data_handle_tool

DATES = ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"]
VALUES = [1.0, 2.0, 3.0, 4.0]


def _load(data, **config):
    adapter = PandasAdapter({"type": "pandas", "data": data, **config})
    df = adapter.load()
    warnings = adapter.get_metadata().get("validation", {}).get("warnings", [])
    return df, warnings


def _assert_dates_detected(df, warnings, column):
    assert isinstance(df.index, pd.DatetimeIndex)
    assert list(df.index) == list(pd.to_datetime(DATES))
    assert column not in df.columns
    assert any(f"Detected time column {column!r}" in w for w in warnings)


def test_dict_with_date_and_y():
    df, warnings = _load({"date": DATES, "y": VALUES})

    _assert_dates_detected(df, warnings, "date")
    assert list(df.columns) == ["y"]
    assert df.index.freqstr == "D"


def test_load_data_source_reports_detected_column():
    result = load_data_source_tool({"type": "pandas", "data": {"date": DATES, "y": VALUES}})
    assert result["success"], result
    release_data_handle_tool(result["data_handle"])

    assert result["metadata"]["start_date"].startswith("2020-01-01")
    assert any("Detected time column 'date'" in w for w in result["validation"]["warnings"])


@pytest.mark.parametrize("name", ["Date", "timestamp", "ds"])
def test_common_time_names(name):
    df, warnings = _load({name: DATES, "y": VALUES})

    _assert_dates_detected(df, warnings, name)


def test_datetime_dtype_with_other_name():
    df, warnings = _load(pd.DataFrame({"when": pd.to_datetime(DATES), "y": VALUES}))

    _assert_dates_detected(df, warnings, "when")


def test_integer_column_names_with_datetime_column():
    df, warnings = _load(pd.DataFrame({0: pd.to_datetime(DATES), 1: VALUES}))

    _assert_dates_detected(df, warnings, 0)


def test_integer_column_names_without_time_column():
    df, warnings = _load(pd.DataFrame({0: VALUES, 1: VALUES}))

    assert isinstance(df.index, pd.RangeIndex)
    assert list(df.columns) == [0, 1]
    assert warnings == []


def test_target_column_is_never_picked():
    data = {"date": DATES, "y": VALUES}

    df, warnings = _load(data, target_column="date")

    assert isinstance(df.index, pd.RangeIndex)
    assert list(df.columns) == ["date", "y"]
    assert warnings == []


@pytest.mark.parametrize("exog", [["date"], "date"])
def test_exog_column_is_never_picked(exog):
    data = {"date": DATES, "y": VALUES}

    df, warnings = _load(data, target_column="y", exog_columns=exog)

    assert isinstance(df.index, pd.RangeIndex)
    assert list(df.columns) == ["date", "y"]
    assert warnings == []


def test_excluded_column_is_skipped_for_the_next_candidate():
    data = {"period": [4, 3, 2, 1], "date": DATES, "y": VALUES}

    df, warnings = _load(data, target_column="period")

    _assert_dates_detected(df, warnings, "date")
    assert list(df.columns) == ["period", "y"]


def test_only_column_is_not_turned_into_the_index():
    df, _ = _load({"date": DATES})

    assert isinstance(df.index, pd.RangeIndex)
    assert list(df.columns) == ["date"]


@pytest.mark.parametrize(
    "dates",
    [
        ["a", "b", "c", "d"],
        ["2020-01-01", None, "2020-01-03", "2020-01-04"],
        ["2020-01-01", "2020-01-01", "2020-01-03", "2020-01-04"],
        [True, False, True, False],
        [1, 2, 2, 3],
    ],
    ids=["unparseable", "missing", "duplicate", "boolean", "duplicate-integer"],
)
@pytest.mark.parametrize("config", [{}, {"frequency": "D"}], ids=["no-freq", "freq"])
def test_unusable_column_keeps_data_and_warns(dates, config):
    data = pd.DataFrame({"date": dates, "y": VALUES})

    df, warnings = _load(data, **config)

    pd.testing.assert_frame_equal(df, data)
    assert any("'date'" in w and "not used as the time index" in w for w in warnings)


@pytest.mark.parametrize("data", [{"date": ["a", "b"], "y": [1, 2]}, {"date": [1, 1], "y": [1, 2]}])
def test_unusable_column_still_loads_through_the_tool(data):
    result = load_data_source_tool({"type": "pandas", "data": data, "target_column": "y"})

    assert result["success"], result
    release_data_handle_tool(result["data_handle"])
    assert any("not used as the time index" in w for w in result["validation"]["warnings"])


def test_misaligned_frequency_keeps_data_and_warns():
    data = pd.DataFrame({"date": DATES, "y": VALUES})

    df, warnings = _load(data, frequency="MS")

    pd.testing.assert_frame_equal(df, data)
    assert any("'date'" in w and "not used as the time index" in w for w in warnings)


def test_missing_scalar_label_is_skipped():
    data = pd.DataFrame([[0.0, d, v] for d, v in zip(DATES, VALUES, strict=True)])
    data.columns = [pd.NA, "date", "y"]

    df, warnings = _load(data)

    _assert_dates_detected(df, warnings, "date")


@pytest.mark.parametrize("freq", ["0D", "0h"])
def test_zero_step_frequency_keeps_data_and_warns(freq):
    data = pd.DataFrame({"date": DATES, "y": VALUES})

    df, warnings = _load(data, frequency=freq)

    pd.testing.assert_frame_equal(df, data)
    assert any(f"frequency {freq!r} has a zero step" in w for w in warnings)


@pytest.mark.parametrize(
    "times",
    [
        [1.0, 2.0, 3.0, 1e20],
        [1.0, 2.0, 3.0, float("inf")],
        pd.array([1, 2, 3, 2**63 + 1], dtype="uint64"),
    ],
    ids=["large-float", "inf", "uint64"],
)
def test_out_of_range_time_keeps_data_and_warns(times):
    data = pd.DataFrame({"time": times, "y": VALUES})

    df, warnings = _load(data)

    pd.testing.assert_frame_equal(df, data)
    assert any("outside the int64 range" in w for w in warnings)


def test_out_of_range_time_with_strict_numpy_errors():
    data = pd.DataFrame({"time": [1.0, 2.0, 3.0, 1e20], "y": VALUES})

    with np.errstate(invalid="raise"):
        df, warnings = _load(data)

    pd.testing.assert_frame_equal(df, data)
    assert any("not used as the time index" in w for w in warnings)


def test_invalid_frequency_is_reported_and_not_applied():
    df, warnings = _load({"date": DATES, "y": VALUES}, frequency="not-a-frequency")

    _assert_dates_detected(df, warnings, "date")
    assert "Frequency 'not-a-frequency' is not valid and was not applied." in warnings


def test_valid_frequency_is_still_applied():
    df, warnings = _load({"date": DATES, "y": VALUES}, frequency="D")

    _assert_dates_detected(df, warnings, "date")
    assert df.index.freqstr == "D"
    assert len(warnings) == 1


@pytest.mark.parametrize(
    "times", [[2018, 2019, 2020, 2021], [2018.0, 2019.0, 2020.0, 2021.0]], ids=["int", "float"]
)
def test_whole_number_time_column_is_detected(times):
    df, warnings = _load({"time": times, "y": VALUES})

    assert list(df.index) == [2018, 2019, 2020, 2021]
    assert pd.api.types.is_integer_dtype(df.index)
    assert any("Detected time column 'time'" in w for w in warnings)


@pytest.mark.parametrize(
    "index",
    [
        pd.date_range("2021-01-01", periods=4, freq="D"),
        pd.period_range("2021-01", periods=4, freq="M"),
        pd.MultiIndex.from_product([["a", "b"], [0, 1]]),
        pd.RangeIndex(10, 14),
        pd.Index([5, 6, 7, 8]),
    ],
    ids=["datetime", "period", "multi", "offset-range", "integer"],
)
def test_existing_index_is_left_alone(index):
    data = pd.DataFrame({"date": DATES, "y": VALUES}, index=index)

    df, warnings = _load(data)

    assert df.index.equals(index)
    assert list(df.columns) == ["date", "y"]
    assert warnings == []


def test_explicit_time_column_errors_are_unchanged():
    with pytest.raises(ValueError, match="Could not convert time column 'date'"):
        _load({"date": ["a", "b"], "y": [1, 2]}, time_column="date")


def test_explicit_time_column_adds_no_detection_warning():
    df, warnings = _load({"date": DATES, "y": VALUES}, time_column="date")

    assert isinstance(df.index, pd.DatetimeIndex)
    assert warnings == []
