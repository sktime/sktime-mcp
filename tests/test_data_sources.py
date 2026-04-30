"""Tests for the data source layer (adapters, registry, executor integration)."""

import asyncio

import pandas as pd
import pytest

from sktime_mcp.data import DataSourceRegistry, FileAdapter, PandasAdapter, SQLAdapter, UrlAdapter
from sktime_mcp.runtime.executor import Executor, get_executor


class TestDataSourceImports:
    """Verify all data module components are importable."""

    def test_adapter_classes_importable(self):
        assert PandasAdapter is not None
        assert SQLAdapter is not None
        assert FileAdapter is not None
        assert UrlAdapter is not None

    def test_registry_importable(self):
        assert DataSourceRegistry is not None


class TestDataSourceRegistry:
    """DataSourceRegistry lists and describes adapters."""

    def test_list_adapters(self):
        adapters = DataSourceRegistry.list_adapters()
        assert isinstance(adapters, list)
        assert len(adapters) > 0
        assert "pandas" in adapters
        assert "file" in adapters

    def test_get_adapter_info(self):
        for adapter_type in DataSourceRegistry.list_adapters():
            info = DataSourceRegistry.get_adapter_info(adapter_type)
            assert "class" in info


class TestPandasAdapter:
    """PandasAdapter loads, validates, and converts dict-based data."""

    def test_load_validate_convert(self):
        config = {
            "type": "pandas",
            "data": {
                "date": pd.date_range(start="2020-01-01", periods=10, freq="D"),
                "value": list(range(10, 20)),
            },
            "time_column": "date",
            "target_column": "value",
        }

        adapter = DataSourceRegistry.create_adapter(config)
        assert isinstance(adapter, PandasAdapter)

        data = adapter.load()
        assert len(data) == 10

        is_valid, validation = adapter.validate(data)
        assert is_valid

        y, X = adapter.to_sktime_format(data)
        assert y.shape[0] == 10

        metadata = adapter.get_metadata()
        assert metadata["rows"] == 10


class TestExecutorDataIntegration:
    """Executor can load data sources and run fit_predict via data handles."""

    def test_load_data_source_auto_format_supports_rangeindex(self, caplog):
        """Integer-indexed data should not trip datetime-only auto-format logic."""
        executor = get_executor()

        config = {
            "type": "pandas",
            "data": {
                "y": [1, 2, 3, 4],
            },
        }

        with caplog.at_level("WARNING"):
            result = executor.load_data_source(config)

        assert result["success"]
        assert result["formatted"] is True
        assert result["metadata"]["frequency"] == "Integer"
        assert "Auto-formatting failed" not in caplog.text

    def test_load_and_predict_with_data_handle(self):
        executor = get_executor()

        config = {
            "type": "pandas",
            "data": {
                "date": pd.date_range(start="2020-01-01", periods=50, freq="D"),
                "sales": [100 + i for i in range(50)],
            },
            "time_column": "date",
            "target_column": "sales",
        }

        result = executor.load_data_source(config)
        assert result["success"]
        assert "data_handle" in result
        assert result["metadata"]["rows"] == 50

        handles = executor.list_data_handles()
        assert handles["count"] >= 1

        est_result = executor.instantiate(spec="NaiveForecaster(strategy='last')")
        assert est_result["success"]

        data = executor._data_handles[result["data_handle"]]
        fh = list(range(1, 6))
        fit_result = executor.fit(est_result["handle"], y=data["y"], X=data.get("X"), fh=fh)
        assert fit_result["success"]

        pred_result = executor.predict(est_result["handle"], fh=fh, X=data.get("X"))
        assert pred_result["success"]
        assert len(pred_result["predictions"]) == 5

        cleanup = executor.release_data_handle(result["data_handle"])
        assert cleanup["success"]


class _MultiTargetPandasAdapter(PandasAdapter):
    """A registered adapter that loads multiple target columns."""

    def to_sktime_format(self, data):
        targets = self.config["target_columns"]
        exog = self.config.get("exog_columns", [])
        return data[targets], data[exog] if exog else None


@pytest.mark.parametrize("auto_format", [False, True])
@pytest.mark.parametrize(
    "index, scitype, index_type, n_targets, n_exog",
    [
        (pd.RangeIndex(4), "Series", "range", 1, 0),
        (pd.Index([2018, 2019, 2020, 2021]), "Series", "integer", 1, 1),
        (
            pd.DatetimeIndex(
                ["2020-01-01 00:00", "2020-01-02 01:00", "2020-01-04 02:00", "2020-01-07 03:00"],
            ),
            "Series",
            "datetime",
            1,
            0,
        ),
        (pd.date_range("2020-01-01", periods=4), "Series", "period", 1, 2),
        (pd.period_range("2020-01-01", periods=4, freq="D"), "Series", "period", 2, 0),
        (
            pd.MultiIndex.from_product(
                [["a", "b"], pd.date_range("2020-01-01", periods=2)], names=["item", "time"]
            ),
            "Panel",
            "datetime",
            2,
            2,
        ),
        (
            pd.MultiIndex.from_product(
                [["north", "south"], ["a", "b"], [1, 2]], names=["region", "item", "time"]
            ),
            "Hierarchical",
            "integer",
            1,
            1,
        ),
    ],
)
def test_load_metadata_describes_stored_target(
    monkeypatch, auto_format, index, scitype, index_type, n_targets, n_exog
):
    """Sync and async loads describe the targets and features behind the returned handle."""
    target_cols = ["sales", "returns"][:n_targets]
    exog_cols = ["price", "stock"][:n_exog]
    cols = target_cols + exog_cols
    data = pd.DataFrame(
        {name: range(i, i + len(index)) for i, name in enumerate(cols)}, index=index
    )
    config = {
        "type": "pandas",
        "data": data,
        "exog_columns": exog_cols,
    }
    if n_targets == 1:
        config["target_column"] = target_cols[0]
    else:
        monkeypatch.setattr(DataSourceRegistry, "_adapters", DataSourceRegistry._adapters.copy())
        DataSourceRegistry.register("multi-target-pandas", _MultiTargetPandasAdapter)
        config.update(type="multi-target-pandas", target_columns=target_cols)

    executor = Executor()
    executor._auto_format_enabled = auto_format
    sync = executor.load_data_source(config)
    async_result = asyncio.run(executor.load_data_source_async(config))

    for result in (sync, async_result):
        assert result["success"], result.get("error")
        handle = executor._data_handles[result["data_handle"]]
        assert result["metadata"] == handle["metadata"]
        metadata = result["metadata"]
        assert metadata["columns"] == target_cols
        assert metadata["exog_columns"] == exog_cols
        assert metadata["target_scitype"] == scitype
        assert metadata["target_variates"] == ("univariate" if n_targets == 1 else "multivariate")
        assert metadata["index_type"] == index_type
        assert metadata["n_target_columns"] == n_targets
        assert metadata["n_exog_columns"] == n_exog
        assert metadata["has_exog"] is bool(n_exog)
        assert metadata["exog_variates"] == ("none", "univariate", "multivariate")[n_exog]

    assert async_result["metadata"] == sync["metadata"]
    assert async_result["validation"] == sync["validation"]
    pd.testing.assert_index_equal(
        executor._data_handles[sync["data_handle"]]["y"].index,
        executor._data_handles[async_result["data_handle"]]["y"].index,
    )


def test_reformat_updates_loaded_index_type():
    """Formatting a loaded handle reports the new index type."""
    executor = Executor()
    executor._auto_format_enabled = False
    index = pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-01-04", "2020-01-05"])
    config = {"type": "pandas", "data": pd.DataFrame({"y": [1, 2, 4, 5]}, index=index)}

    loaded = executor.load_data_source(config)
    assert loaded["metadata"]["index_type"] == "datetime"

    formatted = executor.format_data_handle(loaded["data_handle"])
    assert formatted["success"]
    assert formatted["metadata"]["index_type"] == "period"
    assert executor._data_handles[loaded["data_handle"]]["metadata"]["index_type"] == "datetime"
