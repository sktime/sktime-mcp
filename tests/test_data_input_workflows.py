"""Real MCP workflows for every built-in adapter and advertised file suffix.

Run ``python -m tests.test_data_input_workflows --output /tmp/input-audit``
to retain a per-stage JSON report, plots and executed Python exports. The
standalone runner records failures instead of stopping at the first failed case.
"""

import argparse
import asyncio
import base64
import contextlib
import functools
import importlib.metadata
import json
import math
import os
import subprocess
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import anyio
import numpy as np
import pandas as pd
import pytest

from sktime_mcp.data import DataSourceRegistry
from sktime_mcp.data.adapters.pandas_adapter import PandasAdapter
from sktime_mcp.runtime.executor import get_executor
from tests.test_mcp_wire import _connected_session

FILE_SUFFIXES = ("csv", "txt", "tsv", "xlsx", "xls", "parquet", "pq", "json")
SOURCE_CASES = (
    "inline",
    "inline_async",
    "custom",
    *(f"file_{suffix}" for suffix in FILE_SUFFIXES),
    *(f"url_{suffix}" for suffix in FILE_SUFFIXES),
    "url_async",
    "file_async",
    "sql_table",
    "sql_query",
    "sql_async",
)
NATIVE_CASES = ("datetime", "period", "range", "integer", "timezone", "float32", "integer_target")
SHAPE_PROBES = (*NATIVE_CASES, "panel", "hierarchical", "float_index", "series", "numpy", "records")


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *_args):
        pass


@contextlib.contextmanager
def source_inventory(root):
    """Synthetic, non-secret fixtures; no external download or database service."""
    import sqlalchemy
    import xlwt

    root.mkdir(parents=True, exist_ok=True)
    n = 36
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
            "sales": np.arange(n, dtype=float) + 20,
            "promo": np.arange(n, dtype=float) % 3,
        }
    )
    for suffix in ("csv", "txt", "tsv"):
        frame.to_csv(root / f"data.{suffix}", index=False, sep="\t" if suffix == "tsv" else ",")
    frame.to_excel(root / "data.xlsx", index=False)
    workbook = xlwt.Workbook()
    sheet = workbook.add_sheet("data")
    for row, values in enumerate([list(frame.columns), *frame.values.tolist()]):
        for col, value in enumerate(values):
            sheet.write(row, col, value)
    workbook.save(str(root / "data.xls"))
    for suffix in ("parquet", "pq"):
        frame.to_parquet(root / f"data.{suffix}", index=False)
    frame.to_json(root / "data.json", orient="records")
    connection = f"sqlite:///{root / 'data.sqlite'}"
    engine = sqlalchemy.create_engine(connection)
    try:
        frame.to_sql("sales", engine, index=False, if_exists="replace")
    finally:
        engine.dispose()
    handler = functools.partial(_QuietHandler, directory=str(root))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    old = DataSourceRegistry._adapters.get("audit_custom")
    DataSourceRegistry.register("audit_custom", PandasAdapter)
    try:
        yield {
            "frame": frame,
            "root": root,
            "connection": connection,
            "url": f"http://127.0.0.1:{httpd.server_port}",
        }
    finally:
        if old is None:
            DataSourceRegistry._adapters.pop("audit_custom", None)
        else:
            DataSourceRegistry._adapters["audit_custom"] = old
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def source_config(inventory, name):
    config = {"time_column": "date", "target_column": "sales", "exog_columns": ["promo"]}
    if name in ("inline", "inline_async", "custom"):
        config.update(
            type="audit_custom" if name == "custom" else "pandas",
            data=inventory["frame"].to_dict(orient="list"),
        )
    elif name.startswith("file_"):
        suffix = "csv" if name == "file_async" else name.removeprefix("file_")
        config.update(type="file", path=str(inventory["root"] / f"data.{suffix}"))
    elif name.startswith("url_"):
        suffix = "csv" if name == "url_async" else name.removeprefix("url_")
        config.update(type="url", url=f"{inventory['url']}/data.{suffix}")
    else:
        config.update(type="sql", connection_string=inventory["connection"])
        if name == "sql_query":
            config.update(
                query="SELECT * FROM sales WHERE sales >= :minimum",
                query_params={"minimum": 20},
            )
        else:
            config["table"] = "sales"
    return config


def shape_config(inventory, shape):
    """Native objects stay on the Python API side; records exercise JSON input."""
    frame = inventory["frame"].drop(columns="date").copy()
    index = pd.date_range("2024-01-01", periods=len(frame), freq="D")
    if shape == "datetime":
        frame.index = index
    elif shape == "period":
        frame.index = index.to_period("D")
    elif shape == "integer":
        frame.index = pd.Index(np.arange(100, 100 + len(frame)), name="step")
    elif shape == "timezone":
        frame.index = index.tz_localize("Asia/Kolkata")
    elif shape == "float_index":
        frame.index = pd.Index(np.arange(len(frame), dtype=float))
    elif shape in ("panel", "hierarchical"):
        groups = 2 if shape == "panel" else 4
        width = len(frame) // groups
        tuples = []
        for group in range(groups):
            for timestamp in index[:width]:
                key = (f"store_{group}", timestamp)
                tuples.append((f"region_{group // 2}", *key) if groups == 4 else key)
        frame.index = pd.MultiIndex.from_tuples(tuples)
    elif shape == "float32":
        frame["sales"] = frame["sales"].astype("float32")
        frame.index = index
    elif shape == "integer_target":
        frame["sales"] = frame["sales"].astype("int64")
        frame.index = index
    elif shape == "series":
        return {"type": "pandas", "data": frame["sales"]}
    elif shape == "numpy":
        return {"type": "pandas", "data": frame.to_numpy()}
    elif shape == "records":
        return {
            "type": "pandas",
            "data": inventory["frame"].to_dict(orient="records"),
            "time_column": "date",
            "target_column": "sales",
        }
    return {"type": "pandas", "data": frame, "target_column": "sales", "exog_columns": ["promo"]}


async def call(session, name, **arguments):
    result = await session.call_tool(name, arguments)
    texts = [c.text for c in result.content if c.type == "text"]
    body = json.loads(texts[0]) if texts else {}
    assert body.get("success"), (name, body)
    if body.get("job_id") and name != "check_job_status":
        for _ in range(200):
            job = await call(session, "check_job_status", job_id=body["job_id"])
            if job["status"] in ("completed", "failed", "cancelled"):
                assert job["status"] == "completed", job
                body = job["result"]
                assert body.get("success"), body
                break
            await anyio.sleep(0.02)
        else:
            raise AssertionError("Background job did not complete within the audit deadline")
    return body


def execute_export(code, path):
    """Actually execute the generated code, with a bounded subprocess lifetime."""
    path.write_text(code, encoding="utf-8")
    env = {**os.environ, "MPLBACKEND": "Agg"}
    completed = subprocess.run(
        [sys.executable, str(path)], capture_output=True, text=True, timeout=45, env=env
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    return {"exit_code": completed.returncode, "stdout": completed.stdout[-500:]}


async def forecasting_workflow(inventory, name, output, config_override=None):
    """Run every stage independently when its prerequisites are available."""
    output.mkdir(parents=True, exist_ok=True)
    stages = {}
    state = {}
    executor = get_executor()
    old_data = set(executor._data_handles)
    old_estimators = set(executor._handle_manager._handles)

    async def stage(label, operation, requires=()):
        if any(key not in state for key in requires):
            stages[label] = {"status": "blocked", "requires": list(requires)}
            return
        try:
            result = await operation()
            state[label] = result
            stages[label] = {"status": "passed"}
        except Exception as exc:
            stages[label] = {"status": "failed", "error": str(exc)[-1800:]}

    try:
        async with _connected_session() as session:
            config = (
                config_override if config_override is not None else source_config(inventory, name)
            )

            async def load():
                if isinstance(config.get("data"), (pd.DataFrame, pd.Series, np.ndarray)):
                    result = executor.load_data_source(config)
                    assert result.get("success"), result
                else:
                    result = await call(
                        session,
                        "load_data_source",
                        config=config,
                        run_async=name.endswith("_async"),
                    )
                stored = executor._data_handles[result["data_handle"]]
                np.testing.assert_array_equal(stored["y"].to_numpy(), inventory["frame"]["sales"])
                exogenous = inventory["frame"].drop(columns=["date", "sales"])
                if exogenous.empty:
                    assert stored["X"] is None
                else:
                    np.testing.assert_array_equal(stored["X"].to_numpy(), exogenous.to_numpy())
                return result["data_handle"]

            await stage("load", load)
            await stage(
                "inspect",
                lambda: call(session, "inspect_data", data_handle=state["load"]),
                ("load",),
            )
            await stage(
                "split",
                lambda: call(session, "split_data", data_handle=state["load"], fh=4),
                ("load",),
            )

            async def split_integrity():
                split = state["split"]
                train = executor._data_handles[split["train_handle"]]
                test = executor._data_handles[split["test_handle"]]
                assert len(train["y"]) == len(inventory["frame"]) - 4 and len(test["y"]) == 4
                assert train["y"].index.intersection(test["y"].index).empty
                np.testing.assert_array_equal(test["y"], inventory["frame"]["sales"].iloc[-4:])
                if test["X"] is not None:
                    assert test["X"].index.equals(test["y"].index)
                return True

            await stage("split_integrity", split_integrity, ("split",))

            async def instantiate():
                return (
                    await call(session, "instantiate", spec="NaiveForecaster(strategy='last')")
                )["handle"]

            await stage("instantiate", instantiate)
            await stage(
                "fit",
                lambda: call(
                    session,
                    "fit",
                    estimator_handle=state["instantiate"],
                    y_handle=state["split"]["train_handle"],
                    run_async=name.endswith("_async"),
                ),
                ("instantiate", "split"),
            )
            await stage(
                "predict",
                lambda: call(
                    session,
                    "predict",
                    estimator_handle=state["instantiate"],
                    horizon=4,
                    **(
                        {"X_handle": state["split"]["test_handle"]}
                        if executor._data_handles[state["split"]["test_handle"]]["X"] is not None
                        else {}
                    ),
                    run_async=name.endswith("_async"),
                ),
                ("fit",),
            )

            async def score():
                prediction = executor._data_handles[state["predict"]["prediction_handle"]]["y"]
                target = executor._data_handles[state["split"]["test_handle"]]["y"]
                assert prediction.index.equals(target.index)
                last_train = executor._data_handles[state["split"]["train_handle"]]["y"].iloc[-1]
                np.testing.assert_array_equal(prediction.to_numpy(), np.repeat(last_train, 4))
                mae = float(np.mean(np.abs(target.to_numpy() - prediction.to_numpy())))
                assert math.isfinite(mae)
                return {"mae": mae, "test_observations": 4}

            await stage("held_out_score", score, ("predict",))
            await stage(
                "evaluate",
                lambda: call(
                    session,
                    "evaluate",
                    estimator_handle=state["instantiate"],
                    y=state["load"],
                    cv_folds=2,
                    fh=4,
                    step_length=4,
                    run_async=name.endswith("_async"),
                ),
                ("load", "instantiate"),
            )

            async def plot():
                result = await session.call_tool(
                    "plot_series",
                    {
                        "data_handles": [
                            state["split"]["train_handle"],
                            state["split"]["test_handle"],
                            state["predict"]["prediction_handle"],
                        ],
                        "labels": ["train", "held-out truth", "forecast"],
                        "dpi": 40,
                    },
                )
                images = [c for c in result.content if c.type == "image"]
                assert len(images) == 1, result.content
                data = base64.b64decode(images[0].data)
                assert data.startswith(b"\x89PNG\r\n\x1a\n")
                (output / "forecast.png").write_bytes(data)
                return {"bytes": len(data)}

            await stage("plot", plot, ("predict",))

            for fmt in ("csv", "json", "parquet"):

                async def round_trip(fmt=fmt):
                    prediction = state["predict"]["prediction_handle"]
                    saved = await call(
                        session,
                        "save_data",
                        data_handle=prediction,
                        path=str(output / f"prediction.{fmt}"),
                        format=fmt,
                    )
                    reload_config = {"type": "file", "path": saved["saved_path"]}
                    if saved["time_column"] is not None:
                        reload_config["time_column"] = saved["time_column"]
                    loaded = await call(session, "load_data_source", config=reload_config)
                    actual = executor._data_handles[loaded["data_handle"]]["y"]
                    expected = executor._data_handles[prediction]["y"]
                    np.testing.assert_array_equal(actual.to_numpy(), expected.to_numpy())
                    assert actual.index.equals(expected.index), (
                        f"Index changed during {fmt} reload: "
                        f"{type(expected.index).__name__} {expected.index.tolist()} -> "
                        f"{type(actual.index).__name__} {actual.index.tolist()}"
                    )
                    return {"rows": len(actual)}

                await stage(f"round_trip_{fmt}", round_trip, ("predict",))

            async def model_round_trip():
                saved = await call(
                    session,
                    "save_model",
                    estimator_handle=state["instantiate"],
                    path=str(output / "model"),
                    mlflow_params={"pip_requirements": []},
                )
                loaded = await call(session, "load_model", path=saved["saved_path"])
                result = await call(
                    session,
                    "predict",
                    estimator_handle=loaded["handle"],
                    horizon=4,
                    **(
                        {"X_handle": state["split"]["test_handle"]}
                        if executor._data_handles[state["split"]["test_handle"]]["X"] is not None
                        else {}
                    ),
                )
                first = executor._data_handles[state["predict"]["prediction_handle"]]["y"]
                second = executor._data_handles[result["prediction_handle"]]["y"]
                pd.testing.assert_series_equal(first, second)
                return True

            await stage("model_round_trip", model_round_trip, ("fit", "predict"))

            async def export():
                result = await call(
                    session, "export_code", handle=state["instantiate"], include_fit_example=True
                )
                executed = await anyio.to_thread.run_sync(
                    execute_export, result["code"], output / "exported.py"
                )
                executed["uses_demo_data"] = "load_airline" in result["code"]
                return executed

            await stage("export_and_execute", export, ("instantiate",))
    finally:
        for handle in set(executor._data_handles) - old_data:
            executor._data_handles.pop(handle, None)
        for handle in set(executor._handle_manager._handles) - old_estimators:
            executor._handle_manager.release_handle(handle)
    for key in ("held_out_score", "export_and_execute"):
        if key in state:
            stages[key]["evidence"] = state[key]
    return {"case": name, "stages": stages}


@pytest.fixture(scope="module")
def inventory(tmp_path_factory):
    for package in ("sqlalchemy", "openpyxl", "xlrd", "pyarrow", "xlwt"):
        pytest.importorskip(package)
    with source_inventory(tmp_path_factory.mktemp("input_sources")) as value:
        yield value


@pytest.mark.parametrize("name", SOURCE_CASES)
async def test_data_source_complete_workflow(inventory, name, tmp_path):
    result = await forecasting_workflow(inventory, name, tmp_path / name)
    failed = {key: value for key, value in result["stages"].items() if value["status"] != "passed"}
    assert not failed, json.dumps(failed, indent=2)


async def test_exogenous_learning_and_scoring_over_the_wire(inventory):
    """A real held-out exogenous model must learn the feature, not the target."""
    executor = get_executor()
    before_data = set(executor._data_handles)
    before_estimators = set(executor._handle_manager._handles)
    config = source_config(inventory, "inline")
    config["data"]["sales"] = (100 + 40 * inventory["frame"]["promo"]).tolist()
    try:
        async with _connected_session() as session:
            loaded = await call(session, "load_data_source", config=config)
            split = await call(session, "split_data", data_handle=loaded["data_handle"], fh=6)
            # craft supports trusted expressions; the import is explicit rather
            # than relying on sklearn classes being in sktime's registry.
            spec = "YfromX(__import__('sklearn.linear_model', fromlist=['LinearRegression']).LinearRegression())"
            model = await call(session, "instantiate", spec=spec)
            await call(
                session, "fit", estimator_handle=model["handle"], y_handle=split["train_handle"]
            )
            pred = await call(
                session,
                "predict",
                estimator_handle=model["handle"],
                horizon=6,
                X_handle=split["test_handle"],
            )
            target = executor._data_handles[split["test_handle"]]["y"]
            predicted = executor._data_handles[pred["prediction_handle"]]["y"]
            np.testing.assert_allclose(target, predicted, atol=1e-8)
            assert np.ptp(predicted.to_numpy()) > 1
            metric = await call(session, "instantiate", spec="MeanAbsoluteError()")
            scored = await call(
                session,
                "call_method",
                handle_id=metric["handle"],
                method_name="__call__",
                kwargs={
                    "y_true_data_handle": split["test_handle"],
                    "y_pred_data_handle": pred["prediction_handle"],
                },
            )
            assert scored["result"] < 1e-8
    finally:
        for handle in set(executor._data_handles) - before_data:
            executor._data_handles.pop(handle, None)
        for handle in set(executor._handle_manager._handles) - before_estimators:
            executor._handle_manager.release_handle(handle)


async def test_workflow_without_exogenous_features(inventory, tmp_path):
    frame = inventory["frame"].drop(columns="promo")
    config = {
        "type": "pandas",
        "data": frame.to_dict(orient="list"),
        "time_column": "date",
        "target_column": "sales",
    }
    result = await forecasting_workflow({"frame": frame}, "no_exogenous", tmp_path, config)
    assert all(stage["status"] == "passed" for stage in result["stages"].values()), result


@pytest.mark.parametrize("shape", NATIVE_CASES)
async def test_native_dataframe_complete_workflow(inventory, shape, tmp_path):
    result = await forecasting_workflow(
        inventory, shape, tmp_path / shape, shape_config(inventory, shape)
    )
    failed = {key: value for key, value in result["stages"].items() if value["status"] != "passed"}
    assert not failed, json.dumps(failed, indent=2)


async def run_audit(output):
    output.mkdir(parents=True, exist_ok=True)
    results = []
    with source_inventory(output / "fixtures") as inventory:
        for name in SOURCE_CASES:
            result = await forecasting_workflow(inventory, name, output / name)
            results.append(result)
            print(name, {k: v["status"] for k, v in result["stages"].items()}, flush=True)
            (output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        shapes = []
        for name in SHAPE_PROBES:
            result = await forecasting_workflow(
                inventory, name, output / f"shape_{name}", shape_config(inventory, name)
            )
            result["input_transport"] = "MCP JSON" if name == "records" else "Python API"
            shapes.append(result)
            print("shape", name, {k: v["status"] for k, v in result["stages"].items()}, flush=True)
            (output / "shapes.json").write_text(json.dumps(shapes, indent=2), encoding="utf-8")
    versions = {
        p: importlib.metadata.version(p) for p in ("sktime", "mcp", "pandas", "numpy", "mlflow")
    }
    (output / "environment.json").write_text(json.dumps(versions, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(run_audit(args.output.resolve()))
