"""Loading keeps data as it is, and refuses to guess."""

import json

import numpy as np
import pandas as pd
import pytest
import sktime
from sktime.datasets import load_airline, load_from_tsfile, load_longley, load_tsf_to_dataframe

from sktime_mcp.core.store import get_store
from sktime_mcp.tools.codegen import export_code_tool
from sktime_mcp.tools.inspect_data import inspect_data_tool
from sktime_mcp.tools.load_data import load_data_tool
from sktime_mcp.tools.query_registry import query_registry_tool
from sktime_mcp.tools.save_data import save_data_tool


@pytest.fixture
def parquet(tmp_path):
    def write(data, name="data.parquet"):
        path = tmp_path / name
        (data.to_frame() if isinstance(data, pd.Series) else data).to_parquet(path)
        return str(path)

    return write


def _frame(index, **columns):
    n = len(index)
    return pd.DataFrame({"a": np.arange(n, dtype=float), "b": range(n), **columns}, index=index)


DAYS = pd.date_range("2024-01-01", periods=6, freq="D")


def test_dataset_by_loader_name_and_class():
    assert load_data_tool(dataset="airline", assign_to="y")["success"]
    pd.testing.assert_series_equal(get_store().get("y"), load_airline())
    response = load_data_tool(dataset="Airline")
    assert response["success"], response
    both = load_data_tool(dataset="longley", assign_to=["y", "X"])
    assert both["success"]
    pd.testing.assert_frame_equal(get_store().get("X"), load_longley()[1])


def test_dataset_options_reach_sktime():
    response = load_data_tool(
        dataset="arrow_head",
        options={"split": "train", "return_X_y": True, "return_type": {"$value": "numpy3d"}},
        assign_to=["X", "y"],
    )
    assert response["success"], response
    assert get_store().get("X").shape == (36, 1, 251)


def test_dataset_options_are_words_even_if_a_handle_has_the_name():
    get_store().put(pd.Series([1.0, 2.0]), "test")
    get_store().put(pd.Series([1.0]), "numpy3D")
    options = {"split": "test", "return_type": "numpy3d"}
    response = load_data_tool(dataset="arrow_head", options=options, assign_to=["X", "y"])
    assert response["success"], response
    assert get_store().get("X").shape == (175, 1, 251)

    response = load_data_tool(
        dataset="ArrowHead", options={"return_mtype": "numpy3D"}, assign_to="both"
    )
    assert response["success"], response
    assert "ArrowHead(return_mtype='numpy3D')" in export_code_tool("both")["code"]


def test_unknown_dataset():
    assert "query_registry" in load_data_tool(dataset="nope")["error"]


def test_readers_by_suffix():
    root = sktime.__path__[0] + "/datasets/data"
    response = load_data_tool(path=f"{root}/UnitTest/UnitTest_TRAIN.ts", assign_to=["X", "y"])
    assert response["success"], response
    X, y = load_from_tsfile(f"{root}/UnitTest/UnitTest_TRAIN.ts")
    pd.testing.assert_frame_equal(get_store().get("X"), X)
    assert list(get_store().get("y")) == list(y)
    response = load_data_tool(path=f"{root}/UnitTest/UnitTest_Tsf_Loader.tsf")
    assert response["success"], response
    first = get_store().get(response["result"]["items"][0]["handle"])
    pd.testing.assert_frame_equal(
        first, load_tsf_to_dataframe(f"{root}/UnitTest/UnitTest_Tsf_Loader.tsf")[0]
    )


@pytest.mark.parametrize(
    "index",
    [
        pd.RangeIndex(6),
        pd.period_range("2024-01", periods=6, freq="M"),
        pd.MultiIndex.from_product([["u", "v"], pd.period_range("2024", periods=3, freq="Y")]),
    ],
    ids=["range", "period", "panel"],
)
def test_parquet_round_trip_needs_nothing(parquet, index):
    frame = _frame(index)
    response = load_data_tool(path=parquet(frame))
    assert response["success"], response
    pd.testing.assert_frame_equal(get_store().get(response["handle"]), frame)


def test_datetime_index_needs_its_frequency(parquet):
    path = parquet(_frame(DAYS))
    error = load_data_tool(path=path)["error"]
    assert "freq" in error and "'MS'" in error and "irregular" in error
    response = load_data_tool(path=path, freq="D", assign_to="d")
    assert response["result"]["index_info"]["freq"] == "D"
    pd.testing.assert_frame_equal(get_store().get("d"), _frame(DAYS))


def test_wrong_frequency_is_refused(parquet):
    assert "does not fit" in load_data_tool(path=parquet(_frame(DAYS)), freq="MS")["error"]
    gap = _frame(DAYS).drop(DAYS[2])
    assert "does not fit" in load_data_tool(path=parquet(gap), freq="D")["error"]
    assert "does not fit" in load_data_tool(path=parquet(gap), freq="nonsense")["error"]


def test_irregular_has_to_be_said(parquet):
    path = parquet(_frame(DAYS).drop(DAYS[2]))
    assert not load_data_tool(path=path)["success"]
    response = load_data_tool(path=path, freq="irregular")
    assert response["success"], response
    assert response["sktime_types"]["Series"]["is_equally_spaced"] is False


def test_frequency_where_it_has_no_meaning(parquet):
    response = load_data_tool(path=parquet(_frame(pd.RangeIndex(6))), freq="D")
    assert "only applies to a DatetimeIndex" in response["error"]


def test_unsorted_time_is_refused_not_sorted(parquet):
    path = parquet(_frame(DAYS).iloc[::-1])
    assert "monoton" in load_data_tool(path=path, freq="irregular")["error"]


def test_missing_values_are_kept_and_reported(parquet):
    frame = _frame(DAYS)
    frame.iloc[2, 0] = np.nan
    response = load_data_tool(path=parquet(frame), freq="D", assign_to="d")
    assert response["sktime_types"]["Series"]["has_nans"] is True
    assert inspect_data_tool("d")["missing_values"] == {"a": 1, "b": 0}


def test_columns_split_y_and_x(parquet):
    path = parquet(_frame(DAYS))
    load_data_tool(path=path, columns="a", freq="D", assign_to="y")
    load_data_tool(path=path, columns=["b"], freq="D", assign_to="X")
    assert isinstance(get_store().get("y"), pd.Series)
    assert list(get_store().get("X").columns) == ["b"]


def test_time_left_in_a_column_is_pointed_out(parquet):
    response = load_data_tool(path=parquet(_frame(DAYS).reset_index(names="when")))
    assert "when" in response["notes"][0]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({}, "exactly one"),
        ({"dataset": "airline", "path": "/x.parquet"}, "exactly one"),
        ({"path": "/nope.parquet"}, "no file"),
        ({"path": "https://example.com/a.parquet"}, "URL"),
        ({"dataset": "airline", "freq": "D"}, "only apply to parquet"),
        ({"variable": "df"}, "kernel mode"),
    ],
)
def test_unclear_requests(arguments, message):
    assert message in load_data_tool(**arguments)["error"]


def test_csv_says_what_to_do_instead(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("t,v\n1,2\n")
    assert "to_parquet" in load_data_tool(path=str(path))["error"]


def test_forecast_can_leave_and_come_back(tmp_path):
    get_store().put(load_airline(), "y")
    saved = save_data_tool("y", str(tmp_path / "y.parquet"))
    assert saved["success"] and saved["index_info"]["freq"] == "M"
    load_data_tool(path=saved["saved_path"], columns=saved["columns"][0], assign_to="again")
    pd.testing.assert_series_equal(get_store().get("again"), load_airline())


def test_interval_forecast_round_trip(tmp_path):
    columns = pd.MultiIndex.from_product([["y"], [0.5, 0.9], ["lower", "upper"]])
    frame = pd.DataFrame(np.arange(8.0).reshape(2, 4), columns=columns)
    get_store().put(frame, "intervals")
    saved = save_data_tool("intervals", str(tmp_path / "i.parquet"))
    assert saved["success"], saved
    response = load_data_tool(path=saved["saved_path"], assign_to="again")
    assert response["success"], response
    assert np.array_equal(get_store().get("again").to_numpy(), frame.to_numpy())


def test_save_csv_and_json(tmp_path):
    get_store().put(_frame(DAYS, time=range(6)), "d")
    saved = save_data_tool("d", str(tmp_path / "d.csv"), "csv")
    assert saved["index_columns"] == ["time_index"]
    assert list(pd.read_csv(saved["saved_path"]).columns) == ["time_index", "a", "b", "time"]
    again = save_data_tool("d", str(tmp_path / "d.csv"), "csv")
    assert "overwrite" in again["error"]
    assert save_data_tool("d", str(tmp_path / "d.csv"), "csv", overwrite=True)["overwritten"]
    records = pd.read_json(save_data_tool("d", str(tmp_path / "d.json"), "json")["saved_path"])
    assert len(records) == 6


def test_json_keeps_date_and_period_columns_readable(tmp_path):
    frame = pd.DataFrame(
        {
            "cutoff": pd.period_range("2024-01", periods=2, freq="M"),
            "day": pd.to_datetime(["2024-01-31", None]),
            "length": pd.to_timedelta([1, 2], unit="D"),
        },
        index=pd.period_range("2023-12", periods=2, freq="M"),
    )
    get_store().put(frame, "d")
    saved = save_data_tool("d", str(tmp_path / "d.json"), "json")
    assert saved["success"], saved
    records = json.loads((tmp_path / "d.json").read_text())
    assert [r["time"] for r in records] == ["2023-12", "2024-01"]
    assert [r["cutoff"] for r in records] == ["2024-01", "2024-02"]
    assert [r["length"] for r in records] == ["P1DT0H0M0S", "P2DT0H0M0S"]
    assert records[0]["day"].startswith("2024-01-31")
    assert records[1]["day"] is None


def test_saving_does_not_change_the_data(tmp_path):
    get_store().put(pd.DataFrame({0: [1.0, 2.0]}), "d")
    assert save_data_tool("d", str(tmp_path / "d.parquet"))["success"]
    assert list(get_store().get("d").columns) == [0]


def test_catalogue_names_can_be_loaded():
    listed = {e["name"]: e for e in query_registry_tool(task="dataset", limit=500)["results"]}
    assert {"airline", "arrow_head", "UCR_UEA_dataset", "forecastingdata"} <= set(listed)
    assert listed["airline"]["options"] == []
    assert listed["arrow_head"]["options"] == ["split", "return_X_y", "return_type"]
    assert listed["Airline"]["task"] == "dataset_forecasting"
    assert listed["ArrowHead"]["options"] == ["return_mtype"]
    for name in ("airline", "Airline"):
        assert load_data_tool(dataset=name)["success"]


def test_dataset_filters():
    found = query_registry_tool(task="dataset", query="airline")["results"]
    assert [(e["name"], e["kind"]) for e in found] == [("airline", "loader"), ("Airline", "class")]
    # Loaders have no tags, so a tag filter leaves the classes.
    tagged = query_registry_tool(task="dataset", tags={"is_univariate": True}, limit=500)
    assert tagged["success"], tagged
    assert {e["kind"] for e in tagged["results"]} == {"class"}
    first = query_registry_tool(task="dataset", limit=5)
    assert first["has_more"]
    assert first["total"] == query_registry_tool(task="dataset", limit=500)["count"]
