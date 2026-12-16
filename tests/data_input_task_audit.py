"""Audit every advertised demo dataset and prediction result type.

Run with ``python -m tests.data_input_task_audit --output /tmp/task-audit``.
Known capability gaps are recorded explicitly, never counted as successful
held-out evaluations. Classifier/regressor smoke predictions use their training
dataset because the current MCP surface lacks a dataset-to-panel-handle path.
"""

import argparse
import asyncio
import json
import time
from pathlib import Path

import anyio
import pandas as pd

from sktime_mcp.data import DataSourceRegistry
from sktime_mcp.data.adapters.pandas_adapter import PandasAdapter
from sktime_mcp.runtime.executor import get_executor
from sktime_mcp.tools.list_available_data import list_available_data_tool
from tests.test_data_input_workflows import call, execute_export, forecasting_workflow
from tests.test_mcp_wire import _connected_session


async def audit_dataset(kind, name, output):
    executor = get_executor()
    old_data = set(executor._data_handles)
    old_models = set(executor._handle_manager._handles)
    output.mkdir(parents=True, exist_ok=True)
    stages = {}
    state = {}

    async def attempt(label, operation, requires=()):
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
        loaded = executor.load_dataset(name)
        if not loaded.get("success"):
            return {
                "dataset": name,
                "kind": kind,
                "stages": {"load": {"status": "failed", "error": loaded.get("error")}},
            }
        y, X = loaded["y"], loaded["X"]
        stages["load"] = {
            "status": "passed",
            "y_type": type(y).__name__,
            "X_type": type(X).__name__,
            "y_shape": list(y.shape),
            "X_shape": list(X.shape) if X is not None else None,
            "transport": "Python dataset resolver; MCP fit also resolves the same dataset",
        }
        spec = {
            "forecasting": "NaiveForecaster()",
            "classification": "DummyClassifier()",
            "regression": "DummyRegressor()",
            "detection": "ThresholdDetector(upper=1.0)",
        }[kind]
        async with _connected_session() as session:

            async def instantiate():
                return (await call(session, "instantiate", spec=spec))["handle"]

            await attempt("instantiate", instantiate)
            await attempt(
                "fit",
                lambda: call(
                    session,
                    "fit",
                    estimator_handle=state["instantiate"],
                    y_dataset=name,
                    **({"X_dataset": name} if X is not None else {}),
                ),
                ("instantiate",),
            )
            await attempt(
                "predict",
                lambda: call(
                    session,
                    "predict",
                    estimator_handle=state["instantiate"],
                    horizon=4,
                    **({"X_dataset": name} if X is not None else {}),
                    **({"y_dataset": name} if kind == "detection" else {}),
                ),
                ("fit",),
            )
            if kind != "forecasting":
                stages["held_out_score"] = {
                    "status": "unavailable",
                    "reason": "No paired panel/label materialization and held-out evaluation contract over MCP; "
                    "fit/predict above is a training-data smoke test, not accuracy evidence (#598).",
                }

            async def plot():
                handle = state["predict"].get("prediction_handle")
                assert handle, "Prediction has no reusable data handle"
                return await call(
                    session,
                    "plot_series",
                    data_handles=[handle],
                    path=str(output / "prediction.png"),
                    dpi=40,
                )

            await attempt("plot_prediction", plot, ("predict",))
            for fmt in ("csv", "json", "parquet"):

                async def save(fmt=fmt):
                    handle = state["predict"].get("prediction_handle")
                    assert handle, "Prediction has no reusable data handle"
                    return await call(
                        session,
                        "save_data",
                        data_handle=handle,
                        path=str(output / f"prediction.{fmt}"),
                        format=fmt,
                    )

                await attempt(f"save_{fmt}", save, ("predict",))

            async def export():
                result = await call(
                    session,
                    "export_code",
                    handle=state["instantiate"],
                    include_fit_example=True,
                    dataset=name,
                )
                return await anyio.to_thread.run_sync(
                    execute_export, result["code"], output / "exported.py"
                )

            await attempt("export_and_execute", export, ("instantiate",))
            await attempt(
                "model_save",
                lambda: call(
                    session,
                    "save_model",
                    estimator_handle=state["instantiate"],
                    path=str(output / "model"),
                    mlflow_params={"pip_requirements": []},
                ),
                ("fit",),
            )

        if (
            kind == "forecasting"
            and isinstance(y, pd.Series)
            and not isinstance(y.index, pd.MultiIndex)
        ):
            frame = pd.DataFrame({"sales": y.to_numpy()})
            frame.insert(
                0,
                "date",
                y.index.astype(str) if isinstance(y.index, pd.PeriodIndex) else y.index.tolist(),
            )
            if X is not None:
                for i, col in enumerate(X.columns):
                    frame[f"feature_{i}"] = X[col].to_numpy()
            inventory = {"frame": frame}
            config = {
                "type": "pandas",
                "data": frame.to_dict(orient="list"),
                "time_column": "date",
                "target_column": "sales",
                "exog_columns": [c for c in frame.columns if c not in ("date", "sales")],
            }
            heldout = await forecasting_workflow(inventory, name, output / "heldout", config)
            stages["heldout_workflow"] = {
                "status": "passed"
                if all(s["status"] == "passed" for s in heldout["stages"].values())
                else "failed",
                "stages": heldout["stages"],
            }
        elif kind == "forecasting":
            stages["heldout_workflow"] = {
                "status": "unavailable",
                "reason": "Own-data panel/hierarchical or multi-target conversion needs a richer input contract.",
            }
        return {"dataset": name, "kind": kind, "stages": stages}
    finally:
        for handle in set(executor._data_handles) - old_data:
            executor._data_handles.pop(handle, None)
        for handle in set(executor._handle_manager._handles) - old_models:
            executor._handle_manager.release_handle(handle)


async def audit_prediction_modes(output):
    executor = get_executor()
    old_data = set(executor._data_handles)
    old_models = set(executor._handle_manager._handles)
    results = []
    output.mkdir(parents=True, exist_ok=True)
    try:
        async with _connected_session() as session:
            model = await call(session, "instantiate", spec="NaiveForecaster()")
            await call(session, "fit", estimator_handle=model["handle"], y_dataset="airline")
            for mode in (
                "predict",
                "predict_interval",
                "predict_quantiles",
                "predict_var",
                "predict_proba",
            ):
                row = {"mode": mode, "stages": {}}
                try:
                    pred = await call(
                        session,
                        "predict",
                        estimator_handle=model["handle"],
                        horizon=4,
                        mode=mode,
                        alpha=[0.1, 0.9],
                    )
                    row["stages"]["predict"] = {
                        "status": "passed",
                        "has_handle": bool(pred.get("prediction_handle")),
                    }
                except Exception as exc:
                    row["stages"]["predict"] = {"status": "failed", "error": str(exc)[-1000:]}
                    results.append(row)
                    continue
                for operation in ("plot", "csv", "json", "parquet"):
                    try:
                        handle = pred.get("prediction_handle")
                        assert handle, "No reusable prediction handle"
                        if operation == "plot":
                            await call(
                                session,
                                "plot_series",
                                data_handles=[handle],
                                path=str(output / f"{mode}.png"),
                                dpi=40,
                            )
                        else:
                            await call(
                                session,
                                "save_data",
                                data_handle=handle,
                                path=str(output / f"{mode}.{operation}"),
                                format=operation,
                            )
                        row["stages"][operation] = {"status": "passed"}
                    except Exception as exc:
                        row["stages"][operation] = {"status": "failed", "error": str(exc)[-1000:]}
                results.append(row)
        return results
    finally:
        for handle in set(executor._data_handles) - old_data:
            executor._data_handles.pop(handle, None)
        for handle in set(executor._handle_manager._handles) - old_models:
            executor._handle_manager.release_handle(handle)


async def audit_input_repairs():
    """Small controlled probes; no large allocation or external target."""
    executor = get_executor()
    old_data = set(executor._data_handles)
    results = {}
    old_adapter = DataSourceRegistry._adapters.get("audit_controlled_delay")
    try:
        async with _connected_session() as session:
            loaded = await call(
                session,
                "load_data_source",
                config={
                    "type": "pandas",
                    "time_column": "date",
                    "target_column": "sales",
                    "data": {
                        "date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
                        "sales": [None, None, None, 100.0],
                    },
                },
            )
            split = await call(session, "split_data", data_handle=loaded["data_handle"], fh=1)
            results["leading_missing_values"] = {
                "input_target": [None, None, None, 100.0],
                "training_target_after_load_and_split": executor._data_handles[
                    split["train_handle"]
                ]["y"].tolist(),
                "finding": "Auto-format backfills before the split; held-out target values enter training.",
            }
            duplicate = await call(
                session,
                "load_data_source",
                config={
                    "type": "pandas",
                    "time_column": "date",
                    "target_column": "sales",
                    "data": {
                        "date": ["2024-01-01", "2024-01-01", "2024-01-02"],
                        "sales": [1.0, 99.0, 2.0],
                    },
                },
            )
            results["duplicate_timestamps"] = {
                "input_target": [1.0, 99.0, 2.0],
                "stored_target": executor._data_handles[duplicate["data_handle"]]["y"].tolist(),
                "changes_made": duplicate.get("changes_made"),
                "finding": "Default duplicate removal keeps the first observation; conflicting measurements are discarded.",
            }

            class ControlledDelayAdapter(PandasAdapter):
                def load(self):
                    time.sleep(0.12)
                    return super().load()

            DataSourceRegistry.register("audit_controlled_delay", ControlledDelayAdapter)
            heartbeat = []

            async def tick():
                for _ in range(30):
                    heartbeat.append(time.monotonic())
                    await asyncio.sleep(0.01)

            pulse = asyncio.create_task(tick())
            await asyncio.sleep(0.025)
            await call(
                session,
                "load_data_source",
                config={"type": "audit_controlled_delay", "data": {"sales": [1.0, 2.0, 3.0]}},
                run_async=False,
            )
            await pulse
            results["synchronous_event_loop_delay"] = {
                "adapter_delay_seconds": 0.12,
                "largest_heartbeat_gap_seconds": max(
                    b - a for a, b in zip(heartbeat, heartbeat[1:], strict=False)
                ),
                "finding": "Synchronous loading runs blocking adapter work on the server event loop.",
            }
        return results
    finally:
        if old_adapter is None:
            DataSourceRegistry._adapters.pop("audit_controlled_delay", None)
        else:
            DataSourceRegistry._adapters["audit_controlled_delay"] = old_adapter
        for handle in set(executor._data_handles) - old_data:
            executor._data_handles.pop(handle, None)


async def main(output):
    output.mkdir(parents=True, exist_ok=True)
    catalogue = list_available_data_tool(is_demo=True)["system_demos"]
    results = []
    for kind, names in catalogue.items():
        for name in names:
            result = await audit_dataset(kind, name, output / name)
            results.append(result)
            print(kind, name, {k: v["status"] for k, v in result["stages"].items()}, flush=True)
            (output / "datasets.json").write_text(json.dumps(results, indent=2))
    modes = await audit_prediction_modes(output / "modes")
    (output / "prediction_modes.json").write_text(json.dumps(modes, indent=2))
    (output / "input_repairs.json").write_text(json.dumps(await audit_input_repairs(), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    asyncio.run(main(parser.parse_args().output.resolve()))
