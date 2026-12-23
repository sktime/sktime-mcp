"""Wire-level tests: drive the server through the mcp client over real transports.

The unit tests call the tool functions directly, so they never exercise the
MCP layer itself (handler wiring, ``inputSchema`` serialization, argument
validation, the ``isError`` flag, stdio hygiene). These tests do.
"""

import base64
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
import pandas as pd
import pytest
from mcp.client.session import ClientSession
from mcp.client.sse import sse_client
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.shared.memory import create_client_server_memory_streams

import sktime_mcp
from sktime_mcp.runtime.executor import get_executor
from sktime_mcp.server import get_tools, server

EXPECTED_TOOL_COUNT = 26


@asynccontextmanager
async def _connected_session():
    """Run ``server`` in-process and yield an initialized client session."""
    async with (
        create_client_server_memory_streams() as (client_streams, server_streams),
        anyio.create_task_group() as tg,
    ):
        tg.start_soon(
            server.run,
            server_streams[0],
            server_streams[1],
            server.create_initialization_options(),
        )
        async with ClientSession(*client_streams) as session:
            await session.initialize()
            yield session
        tg.cancel_scope.cancel()


def _body(result) -> dict:
    assert len(result.content) == 1
    assert result.content[0].type == "text"
    return json.loads(result.content[0].text)


async def test_initialize_reports_server_identity():
    async with _connected_session() as session:
        init = await session.initialize()
    assert init.server_info.name == "sktime-mcp"
    assert init.server_info.version == sktime_mcp.__version__
    assert init.capabilities.tools is not None


async def test_list_tools_over_the_wire():
    async with _connected_session() as session:
        listed = await session.list_tools()

    assert len(listed.tools) == EXPECTED_TOOL_COUNT
    assert {t.name for t in listed.tools} == {t.name for t in get_tools()}
    for tool in listed.tools:
        # ``input_schema`` is populated from the ``inputSchema`` key of the
        # serialized message, so a non-empty schema here means it was on the wire.
        assert tool.input_schema, f"{tool.name} has no inputSchema on the wire"
        assert tool.input_schema["type"] == "object"
        assert "inputSchema" in tool.model_dump(by_alias=True, exclude_unset=True)


async def test_call_tool_returns_structured_success():
    async with _connected_session() as session:
        result = await session.call_tool("query_registry", {"task": "forecaster", "limit": 1})

    assert result.is_error is False
    body = _body(result)
    assert body["success"] is True
    assert len(body["results"]) == 1


async def test_wrongly_typed_argument_is_rejected_before_dispatch(monkeypatch):
    def _must_not_run(*args, **kwargs):
        raise AssertionError("tool code ran despite the invalid argument")

    monkeypatch.setattr("sktime_mcp.server.list_available_data_tool", _must_not_run)

    async with _connected_session() as session:
        result = await session.call_tool("list_available_data", {"is_demo": "false"})

    assert result.is_error is True
    body = _body(result)
    assert body["success"] is False
    assert body["error"].startswith("Input validation error:")
    assert "'false' is not of type 'boolean'" in body["error"]


async def test_tool_exception_becomes_structured_error(monkeypatch):
    def _boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr("sktime_mcp.server.query_registry_tool", _boom)

    async with _connected_session() as session:
        result = await session.call_tool("query_registry", {"task": "forecaster"})

    assert result.is_error is True
    assert _body(result) == {"success": False, "error": "boom"}


@pytest.fixture
def plot_handle():
    executor = get_executor()
    idx = pd.date_range("2020-01", periods=12, freq="MS")
    executor._data_handles["wire_plot"] = {"y": pd.Series(range(12), index=idx)}
    yield "wire_plot"
    executor._data_handles.pop("wire_plot", None)


@pytest.mark.parametrize(
    ("image_format", "mime_type", "magic"),
    [("png", "image/png", b"\x89PNG"), ("webp", "image/webp", b"RIFF")],
)
async def test_plot_series_returns_native_image_content(
    plot_handle, image_format, mime_type, magic
):
    async with _connected_session() as session:
        result = await session.call_tool(
            "plot_series", {"data_handles": [plot_handle], "image_format": image_format}
        )

    assert result.is_error is False
    text, image = result.content
    body = json.loads(text.text)
    assert body["success"] is True
    assert body["image_format"] == image_format
    assert "image_base64" not in body
    assert image.type == "image"
    assert image.mime_type == mime_type
    assert base64.b64decode(image.data).startswith(magic)


async def test_plot_series_svg_stays_base64_text(plot_handle):
    async with _connected_session() as session:
        result = await session.call_tool(
            "plot_series", {"data_handles": [plot_handle], "image_format": "svg"}
        )

    body = _body(result)
    assert body["success"] is True
    assert b"<svg" in base64.b64decode(body["image_base64"])


async def test_plot_series_path_mode_returns_text_only(plot_handle, tmp_path: Path):
    path = tmp_path / "plot.png"
    async with _connected_session() as session:
        result = await session.call_tool(
            "plot_series", {"data_handles": [plot_handle], "path": str(path)}
        )

    body = _body(result)
    assert body["path"] == str(path)
    assert "image_base64" not in body
    assert path.read_bytes().startswith(b"\x89PNG")


async def test_plot_series_failure_returns_text_only():
    async with _connected_session() as session:
        result = await session.call_tool("plot_series", {"data_handles": ["missing_handle"]})

    body = _body(result)
    assert body["success"] is False
    assert "missing_handle" in body["error"]


async def test_plot_series_image_survives_response_token_limit(plot_handle, monkeypatch):
    monkeypatch.setenv("SKTIME_MCP_MAX_RESPONSE_TOKENS", "100")
    async with _connected_session() as session:
        result = await session.call_tool("plot_series", {"data_handles": [plot_handle]})

    text, image = result.content
    metadata = json.loads(text.text)
    assert metadata["success"] is True
    assert "image_base64" not in metadata
    assert base64.b64decode(image.data).startswith(b"\x89PNG")


_NOISY_SERVER = """
import os, sys
import sktime_mcp.server as srv

_real = srv.query_registry_tool

def noisy(**kwargs):
    print("STRAY PYTHON PRINT")
    os.write(1, b"STRAY FD-LEVEL WRITE\\n")
    return _real(**kwargs)

srv.query_registry_tool = noisy
srv.main()
"""


@pytest.mark.skipif(sys.platform == "win32", reason="fd-level stdio test is POSIX-only")
async def test_stray_stdout_output_does_not_corrupt_stdio_protocol(tmp_path: Path):
    src_dir = str(Path(sktime_mcp.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": src_dir}
    params = StdioServerParameters(command=sys.executable, args=["-c", _NOISY_SERVER], env=env)
    stderr_path = tmp_path / "server-stderr.txt"

    with stderr_path.open("w") as errlog:
        async with (
            stdio_client(params, errlog=errlog) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            result = await session.call_tool("query_registry", {"task": "forecaster", "limit": 1})

    assert result.is_error is False
    assert _body(result)["success"] is True

    stderr = stderr_path.read_text()
    assert "STRAY PYTHON PRINT" in stderr
    assert "STRAY FD-LEVEL WRITE" in stderr


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_for_http(url: str, proc: subprocess.Popen, timeout: float = 90.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"uvicorn exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=1):
                return
        except (urllib.error.URLError, OSError):
            time.sleep(0.25)
    raise TimeoutError(f"{url} did not come up within {timeout}s")


@pytest.mark.skipif(sys.platform == "win32", reason="uses POSIX process handling")
async def test_sse_app_completes_initialize_and_serves_tools(tmp_path: Path):
    """The HTTP/SSE app must complete the MCP handshake (regression for audit F-02).

    Before the ``/messages/`` endpoint was mounted as a raw ASGI app, FastAPI
    sent a second response after the transport's 202, so initialize never
    completed.
    """
    src_dir = str(Path(sktime_mcp.__file__).resolve().parents[1])
    port = _free_port()
    log_path = tmp_path / "uvicorn.log"
    with log_path.open("w") as log:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "sktime_mcp.app:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            env={**os.environ, "PYTHONPATH": src_dir, "SKTIME_MCP_HTTP_TOKEN": "wire-test"},
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            _wait_for_http(f"http://127.0.0.1:{port}/", proc)
            with anyio.fail_after(60):
                async with (
                    sse_client(
                        f"http://127.0.0.1:{port}/sse",
                        headers={"Authorization": "Bearer wire-test"},
                    ) as (read, write),
                    ClientSession(read, write) as session,
                ):
                    init = await session.initialize()
                    listed = await session.list_tools()
                    result = await session.call_tool(
                        "query_registry", {"task": "forecaster", "limit": 1}
                    )
        finally:
            proc.terminate()
            proc.wait(timeout=15)

    assert init.server_info.name == "sktime-mcp"
    assert len(listed.tools) == EXPECTED_TOOL_COUNT
    assert result.is_error is False
    assert _body(result)["success"] is True
    assert "Unexpected ASGI message" not in log_path.read_text()


async def test_nonfinite_tool_result_is_strict_json(monkeypatch):
    monkeypatch.setattr(
        "sktime_mcp.server.query_registry_tool",
        lambda **kwargs: {
            "success": True,
            "score": float("nan"),
            "values": [float("inf"), float("-inf")],
        },
    )
    async with _connected_session() as session:
        result = await session.call_tool("query_registry", {})
    text = result.content[0].text

    def reject_constant(value):
        raise AssertionError(f"Invalid JSON constant: {value}")

    body = json.loads(text, parse_constant=reject_constant)
    assert body == {"success": True, "score": None, "values": [None, None]}


@pytest.mark.parametrize(
    ("task", "label_values", "estimator", "metric_key"),
    [
        (
            "classification",
            ["A", "B"] * 4,
            "KNeighborsTimeSeriesClassifier(n_neighbors=1)",
            "accuracy",
        ),
        (
            "regression",
            [float(i) for i in range(8)],
            "KNeighborsTimeSeriesRegressor(n_neighbors=1)",
            "mae",
        ),
    ],
)
async def test_supervised_panel_end_to_end_over_mcp(task, label_values, estimator, metric_key):
    """Own-data panel load -> split by instance -> fit/predict -> held-out evaluate."""
    n_inst, n_time = 8, 5
    items = [f"s{i}" for i in range(n_inst) for _ in range(n_time)]
    times = [f"2024-01-{t + 1:02d}" for _ in range(n_inst) for t in range(n_time)]
    features = [float(i + t) for i in range(n_inst) for t in range(n_time)]
    labels = [label_values[i] for i in range(n_inst) for _ in range(n_time)]
    created_data: list[str] = []
    est = None
    try:
        async with _connected_session() as session:
            loaded = _body(
                await session.call_tool(
                    "load_data_source",
                    {
                        "config": {
                            "type": "pandas",
                            "data": {
                                "item": items,
                                "time": times,
                                "v1": features,
                                "label": labels,
                            },
                            "instance_columns": ["item"],
                            "time_column": "time",
                            "target_column": "label",
                            "exog_columns": ["v1"],
                            "task": task,
                        }
                    },
                )
            )
            assert loaded["success"], loaded
            data_handle = loaded["data_handle"]
            created_data.append(data_handle)

            split = _body(
                await session.call_tool(
                    "split_data",
                    {"data_handle": data_handle, "test_size": 0.25, "random_state": 0},
                )
            )
            assert split["success"], split
            assert split["split_type"] == "instance"
            created_data.extend([split["train_handle"], split["test_handle"]])
            assert set(split["train_instances"]).isdisjoint(split["test_instances"])

            inst = _body(await session.call_tool("instantiate", {"spec": estimator}))
            assert inst["success"], inst
            est = inst["handle"]
            fit = _body(
                await session.call_tool(
                    "fit",
                    {"estimator_handle": est, "y_handle": split["train_handle"]},
                )
            )
            assert fit["success"], fit
            pred = _body(
                await session.call_tool(
                    "predict",
                    {"estimator_handle": est, "X_handle": split["test_handle"]},
                )
            )
            assert pred["success"], pred
            assert set(pred["predictions"]) == set(split["test_instances"])

            evaluation = _body(
                await session.call_tool(
                    "evaluate",
                    {"estimator_handle": est, "y": data_handle, "cv_folds": 2},
                )
            )
            assert evaluation["success"], evaluation
            assert evaluation["task"] == task
            assert metric_key in evaluation["metrics"]
            assert set(evaluation["predictions"]) == {f"s{i}" for i in range(n_inst)}
            for fold in evaluation["fold_results"]:
                assert set(fold["train_instances"]).isdisjoint(fold["test_instances"])
    finally:
        if est:
            get_executor()._handle_manager.release_handle(est)
        for handle in created_data:
            get_executor()._data_handles.pop(handle, None)


async def test_evaluate_horizon_limit_is_enforced_over_mcp(monkeypatch):
    from sktime.forecasting.naive import NaiveForecaster

    from sktime_mcp.runtime.jobs import get_job_manager

    executor = get_executor()
    handle = executor._handle_manager.create_handle("NaiveForecaster", NaiveForecaster(), {})
    monkeypatch.setenv("SKTIME_MCP_MAX_HORIZON", "12")
    before = set(get_job_manager().jobs)
    try:
        async with _connected_session() as session:
            result = await session.call_tool(
                "evaluate",
                {"estimator_handle": handle, "y": "airline", "fh": 10**9, "run_async": True},
            )
        body = _body(result)
        assert not body["success"]
        assert "SKTIME_MCP_MAX_HORIZON=12" in body["error"]
        assert set(get_job_manager().jobs) == before
    finally:
        executor._handle_manager.release_handle(handle)
