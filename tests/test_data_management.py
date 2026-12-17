"""Tests for the new Data Management tools: inspect_data, split_data, transform_data, save_data."""

import os
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from sktime_mcp.runtime.executor import Executor
from sktime_mcp.tools.inspect_data import inspect_data_tool
from sktime_mcp.tools.save_data import save_data_tool
from sktime_mcp.tools.split_data import split_data_tool
from sktime_mcp.tools.transform_data import transform_data_tool


def _make_executor_with_data():
    """Create an Executor and load the airline demo dataset into a handle."""
    executor = Executor()
    # Load a small demo dataset (airline)
    result = executor.load_data_source(
        {
            "type": "pandas",
            "data": {
                "date": pd.date_range("2020-01", periods=60, freq="MS")
                .strftime("%Y-%m-%d")
                .tolist(),
                "value": list(range(60)),
            },
            "time_column": "date",
            "target_column": "value",
        }
    )
    assert result["success"], f"Setup failed: {result}"
    return executor, result["data_handle"]


# ───────────────────────────────────────────────────────────────────────────
# inspect_data
# ───────────────────────────────────────────────────────────────────────────


class TestInspectData:
    def test_inspect_returns_all_fields(self):
        executor, handle = _make_executor_with_data()
        # Patch singleton so the tool sees our executor
        import sktime_mcp.tools.inspect_data as mod

        _orig = mod.get_executor
        mod.get_executor = lambda: executor
        try:
            result = inspect_data_tool(handle)
        finally:
            mod.get_executor = _orig

        assert result["success"]
        for key in [
            "mtype",
            "scitype",
            "shape",
            "columns",
            "dtypes",
            "index_names",
            "freq",
            "cutoff",
            "n_missing",
            "head",
            "summary_stats",
        ]:
            assert key in result, f"Missing key: {key}"

        assert result["shape"][0] == 60
        assert result["n_missing"] == 0

    @pytest.mark.parametrize(
        ("instance_columns", "scitype", "mtype"),
        [
            ({"item": ["a", "a", "b", "b"]}, "Panel", "pd-multiindex"),
            (
                {"region": ["north", "north", "south", "south"], "item": ["a", "a", "b", "b"]},
                "Hierarchical",
                "pd_multiindex_hier",
            ),
        ],
    )
    def test_inspect_multiindex_target(self, monkeypatch, instance_columns, scitype, mtype):
        import sktime_mcp.tools.inspect_data as mod

        executor = Executor()
        index_names = [*instance_columns, "time"]
        loaded = executor.load_data_source(
            {
                "type": "pandas",
                "data": {
                    **instance_columns,
                    "time": [1, 2, 1, 2],
                    "sales": [3, 4, 8, 9],
                    "promo": [0, 1, 0, 1],
                },
                "time_column": index_names,
                "target_column": "sales",
                "exog_columns": ["promo"],
            }
        )
        assert loaded["success"], loaded
        handle = loaded["data_handle"]
        monkeypatch.setattr(mod, "get_executor", lambda: executor)

        result = inspect_data_tool(handle)

        assert result["success"], result
        assert result["scitype"] == scitype
        assert result["mtype"] == mtype
        assert result["shape"] == [4, 1]
        assert result["columns"] == ["sales", "X:promo"]
        assert result["index_names"] == index_names
        assert result["cutoff"] == "2"
        assert isinstance(executor._data_handles[handle]["y"], pd.Series)

    def test_inspect_unknown_handle(self):
        result = inspect_data_tool("data_nonexistent")
        assert not result["success"]
        assert "not found" in result["error"]


# ───────────────────────────────────────────────────────────────────────────
# split_data
# ───────────────────────────────────────────────────────────────────────────


class TestSplitData:
    def _patch(self, executor):
        import sktime_mcp.tools.split_data as mod

        self._orig = mod.get_executor
        mod.get_executor = lambda: executor

    def _unpatch(self):
        import sktime_mcp.tools.split_data as mod

        mod.get_executor = self._orig

    def test_split_by_test_size(self):
        executor, handle = _make_executor_with_data()
        self._patch(executor)
        try:
            result = split_data_tool(handle, test_size=0.2)
        finally:
            self._unpatch()

        assert result["success"]
        assert "train_handle" in result
        assert "test_handle" in result
        assert "cutoff" in result
        assert result["train_size"] + result["n_test"] == 60

    def test_split_by_fh(self):
        executor, handle = _make_executor_with_data()
        self._patch(executor)
        try:
            result = split_data_tool(handle, fh=12)
        finally:
            self._unpatch()

        assert result["success"]
        assert result["n_test"] == 12
        assert result["train_size"] == 48

    def test_split_by_fh_list_uses_max(self):
        executor, handle = _make_executor_with_data()
        self._patch(executor)
        try:
            result = split_data_tool(handle, fh=[1, 5, 10])
        finally:
            self._unpatch()

        assert result["success"]
        assert result["n_test"] == 10
        assert result["train_size"] == 50

    def test_split_requires_one_arg(self):
        executor, handle = _make_executor_with_data()
        self._patch(executor)
        try:
            # Neither
            r1 = split_data_tool(handle)
            assert not r1["success"]
            # Both
            r2 = split_data_tool(handle, test_size=0.2, fh=12)
            assert not r2["success"]
        finally:
            self._unpatch()

    def test_split_invalid_test_size(self):
        executor, handle = _make_executor_with_data()
        self._patch(executor)
        try:
            result = split_data_tool(handle, test_size=1.5)
        finally:
            self._unpatch()
        assert not result["success"]

    def test_split_unknown_handle(self):
        result = split_data_tool("data_nonexistent", test_size=0.2)
        assert not result["success"]


# ───────────────────────────────────────────────────────────────────────────
# transform_data
# ───────────────────────────────────────────────────────────────────────────


class TestTransformData:
    def _patch(self, executor):
        import sktime_mcp.tools.transform_data as mod

        self._orig = mod.get_executor
        mod.get_executor = lambda: executor

    def _unpatch(self):
        import sktime_mcp.tools.transform_data as mod

        mod.get_executor = self._orig

    def test_format_action(self):
        executor, handle = _make_executor_with_data()
        self._patch(executor)
        try:
            result = transform_data_tool(handle, action="format")
        finally:
            self._unpatch()

        assert result["success"]
        assert "data_handle" in result
        assert "changes_applied" in result
        assert isinstance(result["changes_applied"], list)

    def test_convert_requires_to_mtype(self):
        executor, handle = _make_executor_with_data()
        self._patch(executor)
        try:
            result = transform_data_tool(handle, action="convert")
        finally:
            self._unpatch()
        assert not result["success"]
        assert "to_mtype" in result["error"]

    def test_invalid_action(self):
        executor, handle = _make_executor_with_data()
        self._patch(executor)
        try:
            result = transform_data_tool(handle, action="bogus")
        finally:
            self._unpatch()
        assert not result["success"]
        assert "Unknown action" in result["error"]

    def test_unknown_handle(self):
        result = transform_data_tool("data_nonexistent", action="format")
        assert not result["success"]


# ───────────────────────────────────────────────────────────────────────────
# save_data
# ───────────────────────────────────────────────────────────────────────────


class TestSaveData:
    def _patch(self, executor):
        import sktime_mcp.tools.save_data as mod

        self._orig = mod.get_executor
        mod.get_executor = lambda: executor

    def _unpatch(self):
        import sktime_mcp.tools.save_data as mod

        mod.get_executor = self._orig

    def test_save_csv(self):
        executor, handle = _make_executor_with_data()
        self._patch(executor)
        try:
            with tempfile.TemporaryDirectory() as d:
                path = str(Path(d) / "out.csv")
                result = save_data_tool(handle, path=path, format="csv")
                assert result["success"]
                assert result["format"] == "csv"
                assert result["rows"] == 60
                assert result["overwritten"] is False
                assert Path(result["saved_path"]).exists()
        finally:
            self._unpatch()

    def test_save_json(self):
        executor, handle = _make_executor_with_data()
        self._patch(executor)
        try:
            with tempfile.TemporaryDirectory() as d:
                path = str(Path(d) / "out.json")
                result = save_data_tool(handle, path=path, format="json")
                assert result["success"]
                assert result["format"] == "json"
        finally:
            self._unpatch()

    def test_save_refuses_existing_file(self):
        executor, handle = _make_executor_with_data()
        self._patch(executor)
        try:
            with tempfile.TemporaryDirectory() as d:
                path = str(Path(d) / "out.csv")
                first = save_data_tool(handle, path=path, format="csv")
                assert first["success"]
                # second write to the same path is refused without overwrite
                second = save_data_tool(handle, path=path, format="csv")
                assert not second["success"]
                assert "already exists" in second["error"]
                # ...and allowed with overwrite=True
                third = save_data_tool(handle, path=path, format="csv", overwrite=True)
                assert third["success"]
                assert third["overwritten"] is True
        finally:
            self._unpatch()

    @pytest.mark.parametrize("freq", ["W-MON", "2W-MON"])
    @pytest.mark.parametrize("fmt", ["csv", "json"])
    def test_save_weekly_periods_roundtrip(self, tmp_path, freq, fmt):
        executor = Executor()
        dates = pd.date_range("2024-01-01", periods=4, freq=freq)
        loaded = executor.load_data_source(
            {
                "type": "pandas",
                "data": {"date": dates.strftime("%Y-%m-%d").tolist(), "y": [1, 2, 3, 4]},
                "time_column": "date",
                "target_column": "y",
            }
        )
        assert loaded["success"], loaded
        original = executor._data_handles[loaded["data_handle"]]["y"]
        assert isinstance(original.index, pd.PeriodIndex)
        self._patch(executor)
        try:
            path = str(tmp_path / f"out.{fmt}")
            saved = save_data_tool(loaded["data_handle"], path=path, format=fmt)
            assert saved["success"], saved
            restored = executor.load_data_source(
                {
                    "type": "file",
                    "path": path,
                    "time_column": saved["time_column"],
                    "target_column": "y",
                }
            )
            assert restored["success"], restored
            pd.testing.assert_series_equal(
                executor._data_handles[restored["data_handle"]]["y"],
                original.rename_axis(None),
            )
        finally:
            self._unpatch()

    @pytest.mark.parametrize("fmt", ["csv", "json"])
    def test_save_historical_weekly_periods(self, tmp_path, fmt):
        executor = Executor()
        weeks = pd.period_range("1500-01-01", periods=2, freq="2W-MON", name="date")
        executor._register_data_handle("historical", {"y": pd.Series([1, 2], index=weeks)})
        path = tmp_path / f"historical.{fmt}"
        self._patch(executor)
        try:
            saved = save_data_tool("historical", path=str(path), format=fmt)
        finally:
            self._unpatch()
        assert saved["success"], saved
        frame = pd.read_csv(path) if fmt == "csv" else pd.read_json(path, convert_dates=False)
        assert frame["date"].tolist() == ["1500-01-01", "1500-01-15"]

    def test_save_unsupported_format(self):
        executor, handle = _make_executor_with_data()
        self._patch(executor)
        try:
            result = save_data_tool(handle, path="/tmp/out.xlsx", format="xlsx")
        finally:
            self._unpatch()
        assert not result["success"]
        assert "Unsupported format" in result["error"]

    def test_save_unknown_handle(self):
        result = save_data_tool("data_nonexistent", path="/tmp/out.csv")
        assert not result["success"]
