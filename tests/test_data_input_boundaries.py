"""Input integrity and bounded, isolated security regressions for adapters."""

import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sktime_mcp.data.adapters.file_adapter import FileAdapter
from sktime_mcp.data.base import check_frequency_alignment
from sktime_mcp.runtime.executor import get_executor
from tests.test_data_input_workflows import source_config, source_inventory


@pytest.fixture(scope="module")
def inventory(tmp_path_factory):
    for package in ("sqlalchemy", "openpyxl", "xlrd", "pyarrow", "xlwt"):
        pytest.importorskip(package)
    with source_inventory(tmp_path_factory.mktemp("input_boundaries")) as value:
        yield value


def load_and_release(config):
    executor = get_executor()
    before = set(executor._data_handles)
    try:
        return executor.load_data_source(config)
    finally:
        for handle in set(executor._data_handles) - before:
            executor._data_handles.pop(handle, None)


@pytest.mark.parametrize("source", ["inline", "file_csv", "sql_table"])
@pytest.mark.parametrize("frequency", ["not_a_real_frequency", "", False, 0, -1, "0D", "-1D"])
def test_invalid_explicit_frequency_is_rejected(inventory, source, frequency):
    config = source_config(inventory, source)
    config["frequency"] = frequency
    result = load_and_release(config)
    assert result["success"] is False, result
    assert "frequency" in result["error"].lower()


def test_frequency_validation_never_allocates_an_unbounded_date_range(monkeypatch):
    index = pd.DatetimeIndex(["2020-01-01", "2025-01-01"])
    original = pd.date_range
    requested = []

    def bounded_only(*args, **kwargs):
        assert kwargs.get("end") is None, "Unbounded start/end expansion requested"
        periods = kwargs.get("periods")
        assert isinstance(periods, int) and 0 < periods <= 65
        requested.append(periods)
        return original(*args, **kwargs)

    monkeypatch.setenv("SKTIME_MCP_MAX_FREQUENCY_ROWS", "64")
    monkeypatch.setattr(pd, "date_range", bounded_only)
    with pytest.raises(ValueError, match="limit|rows"):
        check_frequency_alignment(index, "ns")
    assert requested


def test_inferred_frequency_expansion_is_bounded_and_reported(monkeypatch):
    monkeypatch.setenv("SKTIME_MCP_MAX_FREQUENCY_ROWS", "64")
    original = pd.date_range
    anchor = pd.Timestamp("2024-01-01")
    frame = pd.DataFrame(
        {"sales": [1.0, 2.0, 3.0, 4.0]},
        index=pd.DatetimeIndex(
            [
                anchor,
                anchor + pd.Timedelta(1, "ns"),
                anchor + pd.Timedelta(2, "ns"),
                anchor + pd.Timedelta(365, "D"),
            ]
        ),
    )

    def bounded_only(*args, **kwargs):
        assert kwargs.get("end") is None
        assert kwargs.get("periods", 0) <= 65
        return original(*args, **kwargs)

    monkeypatch.setattr(pd, "date_range", bounded_only)
    result = load_and_release({"type": "pandas", "data": frame})
    assert result["success"], result
    assert result["metadata"]["rows"] == 4
    assert "limit" in result["changes_made"]["frequency_warning"]


@pytest.mark.parametrize("source", ["inline", "file_csv", "sql_table"])
def test_target_cannot_also_be_an_exogenous_feature(inventory, source):
    config = source_config(inventory, source)
    config["exog_columns"] = ["sales", "promo"]
    result = load_and_release(config)
    assert result["success"] is False, result
    assert "target" in result["error"].lower()


def test_excel_engine_cannot_import_an_arbitrary_module(tmp_path, monkeypatch):
    path = tmp_path / "input.xlsx"
    path.write_bytes(b"not a real workbook")
    imports = []
    original = importlib.import_module

    def record(name, *args, **kwargs):
        imports.append(name)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", record)
    with pytest.raises(ValueError, match="engine"):
        FileAdapter(
            {"path": str(path), "excel_options": {"engine": "arbitrary.audit.module"}}
        ).load()
    assert "arbitrary.audit.module" not in imports


def test_automatic_date_detection_handles_dict_and_non_string_columns():
    executor = get_executor()
    before = set(executor._data_handles)
    try:
        result = executor.load_data_source(
            {
                "type": "pandas",
                "target_column": "sales",
                "data": {
                    7: [3, 4, 5],
                    "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
                    "sales": [10, 20, 30],
                },
            }
        )
        assert result["success"], result
        y = executor._data_handles[result["data_handle"]]["y"]
        assert isinstance(y.index, (pd.DatetimeIndex, pd.PeriodIndex))
        assert "2024-01-01" in str(y.index[0])
    finally:
        for handle in set(executor._data_handles) - before:
            executor._data_handles.pop(handle, None)


@pytest.mark.parametrize("index_kind", ["datetime", "period", "multiindex"])
def test_date_detection_preserves_an_existing_time_index(index_kind):
    dates = pd.date_range("2024-01-01", periods=3)
    if index_kind == "datetime":
        index = dates
    elif index_kind == "period":
        index = dates.to_period("D")
    else:
        index = pd.MultiIndex.from_product([["store"], dates])
    frame = pd.DataFrame({"date": ["2030-01-01"] * 3, "sales": [1, 2, 3]}, index=index)
    from sktime_mcp.data.adapters.pandas_adapter import PandasAdapter

    loaded = PandasAdapter({"data": frame}).load()
    assert loaded.index.equals(index)


def test_duplicate_column_labels_are_rejected():
    frame = pd.DataFrame(np.arange(12).reshape(6, 2), columns=["sales", "sales"])
    result = load_and_release({"type": "pandas", "data": frame, "target_column": "sales"})
    assert result["success"] is False, result
    assert "duplicate" in json.dumps(result).lower()


@pytest.mark.parametrize("source", ["inline", "file_csv", "sql_table"])
def test_reindex_budget_is_not_overridable_by_input_config(inventory, source, monkeypatch):
    monkeypatch.setenv("SKTIME_MCP_MAX_FREQUENCY_ROWS", "10")
    config = source_config(inventory, source)
    config.update(frequency="h", max_frequency_rows=1000000000)
    result = load_and_release(config)
    assert result["success"] is False, result
    assert "limit" in result["error"].lower() or "rows" in result["error"].lower()


def test_sql_filter_values_are_bound_not_interpolated(inventory):
    config = source_config(inventory, "sql_table")
    config["filters"] = {"date": "2024-01-01' OR 1=1 --"}
    result = load_and_release(config)
    # Injection must not expand the result to all rows. Empty data is rejected.
    assert result["success"] is False, result
    assert load_and_release(source_config(inventory, "sql_table"))["success"]
