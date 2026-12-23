"""Own-data supervised panels: loading, splitting, persistence and evaluation (#598)."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sktime_mcp.runtime.executor import (
    Executor,
    _align_panel_labels,
    _is_supervised_panel_info,
)
from sktime_mcp.tools.evaluate import evaluate_tool
from sktime_mcp.tools.fit_predict import fit_tool, predict_tool
from sktime_mcp.tools.inspect_data import inspect_data_tool
from sktime_mcp.tools.instantiate import instantiate_tool
from sktime_mcp.tools.save_data import save_data_tool
from sktime_mcp.tools.split_data import split_data_tool
from sktime_mcp.tools.transform_data import transform_data_tool


def _panel_rows(task: str = "classification", unequal: bool = False) -> pd.DataFrame:
    rng = np.random.RandomState(0)
    rows = []
    lengths = [5, 7, 4, 6, 5, 7, 4, 6] if unequal else [5] * 8
    for i, n in enumerate(lengths):
        label = "A" if i % 2 == 0 else "B"
        target = float(i)
        for t in range(n):
            rows.append(
                {
                    "item": f"s{i}",
                    "time": pd.Timestamp("2020-01-01") + pd.Timedelta(days=t),
                    "v1": rng.randn() + (2 if label == "A" else -2),
                    "v2": rng.randn(),
                    "label": label if task == "classification" else target,
                }
            )
    return pd.DataFrame(rows)


def _patch_tools(monkeypatch: pytest.MonkeyPatch, executor: Executor) -> None:
    for mod in (
        "sktime_mcp.tools.inspect_data",
        "sktime_mcp.tools.split_data",
        "sktime_mcp.tools.fit_predict",
        "sktime_mcp.tools.instantiate",
        "sktime_mcp.tools.evaluate",
        "sktime_mcp.tools.save_data",
        "sktime_mcp.tools.transform_data",
    ):
        monkeypatch.setattr(f"{mod}.get_executor", lambda ex=executor: ex)


def _load_supervised(executor: Executor, task: str = "classification", unequal: bool = False):
    df = _panel_rows(task, unequal=unequal)
    return executor.load_data_source(
        {
            "type": "pandas",
            "data": df,
            "instance_columns": ["item"],
            "time_column": "time",
            "target_column": "label",
            "exog_columns": ["v1", "v2"],
            "task": task,
        }
    )


def _composite_panel_rows() -> pd.DataFrame:
    rows = []
    for i in range(8):
        for t in range(5):
            rows.append(
                {
                    "region": f"r{i // 4}",
                    "item": i,
                    "time": pd.Timestamp("2020-01-01") + pd.Timedelta(days=t),
                    "v1": float(i + t),
                    "v2": float(t),
                    "label": "A" if i % 2 == 0 else "B",
                }
            )
    return pd.DataFrame(rows)


class TestPanelLoading:
    def test_supervised_panel_keeps_levels_and_label_vector(self):
        ex = Executor()
        res = _load_supervised(ex)
        assert res["success"], res
        stored = ex._data_handles[res["data_handle"]]
        assert stored["y"].index.name == "item"
        assert len(stored["y"]) == 8
        assert stored["X"].index.names == ["item", "time"]
        assert res["metadata"]["task"] == "classification"
        assert res["metadata"]["instance_columns"] == ["item"]
        assert res["metadata"]["time_column"] == "time"
        assert res["metadata"]["n_instances"] == 8

    def test_same_time_across_instances_is_not_a_duplicate(self):
        ex = Executor()
        res = _load_supervised(ex)
        assert res["success"], res
        assert not any("Duplicate time" in w for w in res["validation"]["warnings"])
        stored = ex._data_handles[res["data_handle"]]
        assert len(stored["X"]) == 40
        assert not stored["X"].index.duplicated().any()

    def test_missing_instance_column_errors(self):
        ex = Executor()
        df = _panel_rows("classification").drop(columns=["item"])
        res = ex.load_data_source(
            {
                "type": "pandas",
                "data": df,
                "instance_columns": ["item"],
                "time_column": "time",
                "target_column": "label",
            }
        )
        assert not res["success"]
        assert "Instance column" in res["error"]

    def test_missing_instance_key_errors(self):
        ex = Executor()
        df = _panel_rows("classification")
        df.loc[0, "item"] = np.nan
        res = ex.load_data_source(
            {
                "type": "pandas",
                "data": df,
                "instance_column": "item",
                "time_column": "time",
                "target_column": "label",
            }
        )
        assert not res["success"]
        assert "Instance keys" in res["error"]

    def test_target_and_exog_role_overlap_rejected(self):
        ex = Executor()
        res = ex.load_data_source(
            {
                "type": "pandas",
                "data": _panel_rows("classification"),
                "instance_column": "item",
                "time_column": "time",
                "target_column": "label",
                "exog_columns": ["label"],
            }
        )
        assert not res["success"]
        assert "both target and exogenous" in res["error"]

    def test_conflicting_labels_per_instance_rejected(self):
        ex = Executor()
        df = _panel_rows("classification")
        df.loc[0, "label"] = "B" if df.loc[0, "label"] == "A" else "A"
        res = ex.load_data_source(
            {
                "type": "pandas",
                "data": df,
                "instance_column": "item",
                "time_column": "time",
                "target_column": "label",
                "exog_columns": ["v1", "v2"],
                "task": "classification",
            }
        )
        assert not res["success"]
        assert "one non-null value per instance" in res["error"]

    def test_inspect_supervised_panel_reports_panel_shape(self, monkeypatch):
        ex = Executor()
        _patch_tools(monkeypatch, ex)
        res = _load_supervised(ex, unequal=True)
        out = inspect_data_tool(res["data_handle"])
        assert out["success"], out
        assert out["scitype"] == "Panel"
        assert out["mtype"] == "pd-multiindex"
        assert out["shape"] == [sum([5, 7, 4, 6, 5, 7, 4, 6]), 2]
        assert out["index_names"] == ["item", "time"]
        assert out["task"] == "classification"
        assert out["n_instances"] == 8

    def test_one_column_dataframe_labels_align_by_values(self):
        index = pd.MultiIndex.from_tuples(
            [(0, 0), (0, 1), (1, 0), (1, 1)], names=["item", "time"]
        )
        X = pd.DataFrame({"v": [1.0, 2.0, 3.0, 4.0]}, index=index)
        y = pd.DataFrame({"label": [10.0, 20.0]}, index=pd.Index([0, 1], name="item"))
        assert _is_supervised_panel_info({"X": X, "y": y})
        aligned = _align_panel_labels(y, X)
        assert aligned.tolist() == [10.0, 20.0]
        assert aligned.index.tolist() == [0, 1]


class TestPanelSplitAndPersistence:
    def test_instance_split_keeps_unequal_lengths_and_aligned_labels(self, monkeypatch):
        ex = Executor()
        _patch_tools(monkeypatch, ex)
        res = _load_supervised(ex, unequal=True)
        handle = res["data_handle"]
        split = split_data_tool(handle, test_size=0.25, random_state=0)
        assert split["success"], split
        assert split["split_type"] == "instance"
        train_inst = split["train_instances"]
        test_inst = split["test_instances"]
        assert set(train_inst).isdisjoint(test_inst)
        assert len(train_inst) + len(test_inst) == 8
        assert split["train_size"] == len(train_inst)
        assert split["n_test"] == len(test_inst)

        source = ex._data_handles[handle]
        for split_handle, insts in (
            (split["train_handle"], train_inst),
            (split["test_handle"], test_inst),
        ):
            stored = ex._data_handles[split_handle]
            assert set(stored["X"].index.get_level_values(0)) == set(insts)
            assert list(stored["X"].index.droplevel(-1).unique()) == list(stored["y"].index)
            for inst in insts:
                expected_len = int((source["X"].index.get_level_values(0) == inst).sum())
                stored_len = int((stored["X"].index.get_level_values(0) == inst).sum())
                assert stored_len == expected_len
            labels = stored["y"]
            for inst in insts:
                expected_label = source["y"].loc[inst]
                assert labels.loc[inst] == expected_label

    def test_supervised_panel_csv_json_parquet_round_trip(self, monkeypatch):
        ex = Executor()
        _patch_tools(monkeypatch, ex)
        res = _load_supervised(ex)
        handle = res["data_handle"]
        source_y = ex._data_handles[handle]["y"].copy()
        source_X = ex._data_handles[handle]["X"].copy()
        with tempfile.TemporaryDirectory() as d:
            for fmt in ("csv", "json", "parquet"):
                if fmt == "parquet":
                    pytest.importorskip("pyarrow")
                path = Path(d) / f"panel.{fmt}"
                saved = save_data_tool(handle, path=str(path), format=fmt)
                assert saved["success"], saved
                config = {
                    "type": "file",
                    "path": saved["saved_path"],
                    "target_column": saved["target_column"],
                    "exog_columns": ["v1", "v2"],
                }
                if fmt != "parquet":
                    config["instance_columns"] = saved["instance_columns"]
                    config["time_column"] = saved["time_column"]
                loaded = ex.load_data_source(config)
                assert loaded["success"], loaded
                stored = ex._data_handles[loaded["data_handle"]]
                assert stored["X"].index.names == source_X.index.names
                assert list(stored["y"].values) == list(source_y.values)
                pd.testing.assert_frame_equal(
                    stored["X"].reset_index(drop=True),
                    source_X.reset_index(drop=True),
                    check_dtype=False,
                )
                assert loaded["metadata"]["task"] == "classification"

    def test_panel_temporal_split_and_format_preserve_levels(self, monkeypatch):
        ex = Executor()
        _patch_tools(monkeypatch, ex)
        rows = []
        for inst, n in (("a", 7), ("b", 4)):
            for t in range(n):
                rows.append(
                    {
                        "series": inst,
                        "date": pd.Timestamp("2020-01-01") + pd.Timedelta(days=t),
                        "val": float(t),
                        "promo": float(t % 2),
                    }
                )
        res = ex.load_data_source(
            {
                "type": "pandas",
                "data": pd.DataFrame(rows),
                "instance_columns": ["series"],
                "time_column": "date",
                "target_column": "val",
                "exog_columns": ["promo"],
            }
        )
        assert res["success"], res
        assert res["metadata"]["task"] == "forecasting"
        fmt = transform_data_tool(res["data_handle"], action="format")
        assert fmt["success"], fmt
        assert ex._data_handles[fmt["data_handle"]]["y"].index.names == ["series", "date"]

        split = split_data_tool(fmt["data_handle"], test_size=0.25)
        assert split["success"], split
        assert split["split_type"] == "panel_temporal"
        train = ex._data_handles[split["train_handle"]]["y"]
        test = ex._data_handles[split["test_handle"]]["y"]
        assert train.index.names == ["series", "date"]
        assert test.index.names == ["series", "date"]
        assert train.index.get_level_values(0).value_counts().to_dict() == {"a": 5, "b": 3}
        assert test.index.get_level_values(0).value_counts().to_dict() == {"a": 2, "b": 1}


class TestPanelEvaluation:
    @pytest.fixture
    def classifier_setup(self, monkeypatch):
        ex = Executor()
        _patch_tools(monkeypatch, ex)
        res = _load_supervised(ex, "classification")
        split = split_data_tool(res["data_handle"], test_size=0.25, random_state=0)
        assert split["success"], split
        inst_res = instantiate_tool("KNeighborsTimeSeriesClassifier(n_neighbors=1)")
        assert inst_res["success"], inst_res
        return ex, res["data_handle"], split, inst_res["handle"]

    def test_classifier_fit_predict_and_heldout_evaluate(self, classifier_setup):
        ex, handle, split, est = classifier_setup
        fit = fit_tool(estimator_handle=est, y_handle=split["train_handle"])
        assert fit["success"], fit
        pred = predict_tool(estimator_handle=est, X_handle=split["test_handle"])
        assert pred["success"], pred
        assert set(pred["predictions"]) == set(split["test_instances"])

        result = evaluate_tool(estimator_handle=est, y=handle, cv_folds=2)
        assert result["success"], result
        assert result["task"] == "classification"
        assert {"accuracy", "balanced_accuracy", "f1_macro"} <= set(result["metrics"])
        assert set(result["predictions"]) == {f"s{i}" for i in range(8)}
        assert len(result["fold_results"]) == 2
        for fold in result["fold_results"]:
            assert set(fold["train_instances"]).isdisjoint(fold["test_instances"])
            assert "test_accuracy" in fold
        # predictions are out-of-fold: every instance is predicted by exactly one fold
        assert len(result["predictions"]) == 8

    def test_regressor_evaluate_metrics_and_predictions(self, monkeypatch):
        ex = Executor()
        _patch_tools(monkeypatch, ex)
        res = _load_supervised(ex, "regression")
        inst_res = instantiate_tool("KNeighborsTimeSeriesRegressor(n_neighbors=1)")
        assert inst_res["success"], inst_res
        result = evaluate_tool(
            estimator_handle=inst_res["handle"], y=res["data_handle"], cv_folds=2
        )
        assert result["success"], result
        assert result["task"] == "regression"
        assert {"mae", "mse", "rmse", "r2"} <= set(result["metrics"])
        assert set(result["predictions"]) == {f"s{i}" for i in range(8)}
        assert all(isinstance(v, float) for v in result["metrics"].values())

    def test_composite_instance_keys_fit_predict_and_evaluate(self, monkeypatch):
        ex = Executor()
        _patch_tools(monkeypatch, ex)
        res = ex.load_data_source(
            {
                "type": "pandas",
                "data": _composite_panel_rows(),
                "instance_columns": ["region", "item"],
                "time_column": "time",
                "target_column": "label",
                "exog_columns": ["v1", "v2"],
                "task": "classification",
            }
        )
        assert res["success"], res
        split = split_data_tool(res["data_handle"], test_size=0.25, random_state=0)
        assert split["success"], split
        inst = instantiate_tool("KNeighborsTimeSeriesClassifier(n_neighbors=1)")
        assert inst["success"], inst
        fitted = fit_tool(inst["handle"], y_handle=split["train_handle"])
        assert fitted["success"], fitted
        predicted = predict_tool(inst["handle"], X_handle=split["test_handle"])
        assert predicted["success"], predicted
        assert set(predicted["predictions"]) == {
            str(key) for key in ex._data_handles[split["test_handle"]]["y"].index
        }

        evaluated = evaluate_tool(inst["handle"], y=res["data_handle"], cv_folds=2)
        assert evaluated["success"], evaluated
        assert set(evaluated["predictions"]) == {
            str(key) for key in ex._data_handles[res["data_handle"]]["y"].index
        }


class TestPanelFormatting:
    def test_fill_missing_features_does_not_cross_instances(self, monkeypatch):
        ex = Executor()
        _patch_tools(monkeypatch, ex)
        res = _load_supervised(ex)
        handle = res["data_handle"]
        X = ex._data_handles[handle]["X"].copy()
        first_s1 = X.index[5]
        second_s1 = X.index[6]
        X.loc[first_s1, "v1"] = np.nan
        ex._data_handles[handle]["X"] = X

        formatted = ex.format_data_handle(
            handle, auto_infer_freq=False, fill_missing=True, remove_duplicates=False
        )
        assert formatted["success"], formatted
        out = ex._data_handles[formatted["data_handle"]]["X"]
        assert out.loc[first_s1, "v1"] == out.loc[second_s1, "v1"]

    def test_all_missing_instance_stays_missing_before_valid_instance(self, monkeypatch):
        ex = Executor()
        _patch_tools(monkeypatch, ex)
        res = _load_supervised(ex)
        handle = res["data_handle"]
        X = ex._data_handles[handle]["X"].copy()
        s0_rows = X.index.get_level_values(0) == "s0"
        s1_rows = X.index.get_level_values(0) == "s1"
        X.loc[s0_rows, "v1"] = np.nan
        ex._data_handles[handle]["X"] = X

        formatted = ex.format_data_handle(
            handle, auto_infer_freq=False, fill_missing=True, remove_duplicates=False
        )
        assert formatted["success"], formatted
        out = ex._data_handles[formatted["data_handle"]]["X"]
        assert out.loc[s0_rows, "v1"].isna().all()
        assert out.loc[s1_rows, "v1"].notna().all()

    def test_remove_duplicates_checks_feature_panel_independently(self, monkeypatch):
        ex = Executor()
        _patch_tools(monkeypatch, ex)
        res = _load_supervised(ex)
        handle = res["data_handle"]
        X = ex._data_handles[handle]["X"]
        ex._data_handles[handle]["X"] = pd.concat([X, X.iloc[[0]]])

        formatted = ex.format_data_handle(
            handle, auto_infer_freq=False, fill_missing=False, remove_duplicates=True
        )
        assert formatted["success"], formatted
        assert formatted["changes_made"]["duplicates_removed"] == 1
        assert len(ex._data_handles[formatted["data_handle"]]["X"]) == len(X)
