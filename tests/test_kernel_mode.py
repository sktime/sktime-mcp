"""Kernel mode: tools and the agent's own code share variables."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from sktime_mcp.cli import build_arg_parser
from sktime_mcp.config import settings
from sktime_mcp.kernel import client as client_module
from sktime_mcp.kernel.client import Kernel, KernelError

pytest.importorskip("ipykernel")

ENV = {**os.environ, "PYTHONPATH": str(Path(client_module.__file__).resolve().parents[2])}


@pytest.fixture(scope="module")
def runtime(tmp_path_factory):
    """A private folder for connection files, so that other kernels are never touched."""
    patch = pytest.MonkeyPatch()
    folder = tmp_path_factory.mktemp("runtime")
    for env in (os.environ, ENV):
        patch.setitem(env, "JUPYTER_RUNTIME_DIR", str(folder))
    patch.setenv("PYTHONPATH", ENV["PYTHONPATH"])
    yield folder
    patch.undo()


@pytest.fixture(scope="module")
def kernel(runtime):
    kernel = Kernel()
    kernel.start()
    yield kernel
    kernel.close()
    assert not list(runtime.glob("sktime-mcp-*.json"))


def _exec(*arguments, stdin=None):
    return subprocess.run(
        [sys.executable, "-m", "sktime_mcp", "exec", *arguments],
        capture_output=True,
        text=True,
        input=stdin,
        env=ENV,
        timeout=60,
    )


def _tool(kernel, name, **arguments):
    response = kernel.run_tool(name, arguments)
    assert response["success"], response
    return response


def test_variables_cross_in_both_directions(kernel, tmp_path):
    _tool(kernel, "load_data", dataset="airline", assign_to="y")
    done = _exec("-c", "import numpy as np\ny_log = np.log(y)\nprint(len(y_log))")
    assert (done.returncode, done.stdout) == (0, "144\n"), done.stderr
    loaded = _tool(kernel, "load_data", variable="y_log")
    assert "Series" in loaded["sktime_types"]
    _tool(kernel, "instantiate", spec="NaiveForecaster(sp=12)", assign_to="model")
    _tool(kernel, "call_method", handle="model", method="fit", args=["y_log"], kwargs={"fh": [1]})
    _tool(kernel, "call_method", handle="model", method="predict", assign_to="y_pred")
    script = tmp_path / "script.py"
    script.write_text("print(round(float(np.exp(y_pred).iloc[0])))")
    assert _exec(str(script)).stdout == "417\n"

    # The script holds the agent's own step as well, and runs on its own.
    code = _tool(kernel, "export_code", handle="y_pred")["code"]
    assert "y_log = np.log(y)" in code
    done = subprocess.run(
        [sys.executable, "-c", f"{code}\nprint(round(float(np.exp(y_pred).iloc[0])))"],
        capture_output=True,
        text=True,
    )
    assert done.stdout.split()[-1] == "417", done.stderr


def test_objects_are_shared_not_copied(kernel):
    _exec("-c", "import pandas as pd\nshared = pd.Series([1.0, 2.0])\nbefore = id(shared)")
    _tool(kernel, "load_data", variable="shared")
    assert _exec("-c", "print(id(shared) == before)").stdout == "True\n"
    assert _tool(kernel, "load_data", variable="shared", assign_to="y")["handle"] == "y"
    assert _exec("-c", "print(y is shared)").stdout == "True\n"


def test_own_functions_work_in_specs_but_do_not_replace_words(kernel):
    _exec("-c", "def mean(x):\n    return x * 2\nimport pandas as pd\ns = pd.Series([1.0, 2.0])")
    response = _tool(kernel, "instantiate", spec="NaiveForecaster(strategy='mean')", assign_to="n")
    assert "mean" in response["result"]["repr"]
    _tool(
        kernel, "call_method", handle="n", method="set_params", kwargs={"strategy": "mean"}
    )  # stays text
    _tool(kernel, "instantiate", spec="FunctionTransformer(mean)", assign_to="double")
    done = _tool(kernel, "call_method", handle="double", method="fit_transform", args=["s"])
    assert done["result"]["values"] == [2.0, 4.0]


def test_list_shows_data_and_models_only(kernel):
    _exec("-c", "import pandas as pd\nword = 'x'\nframe = pd.DataFrame({'a': [1]})")
    names = {h["handle"] for h in _tool(kernel, "list_handles")["handles"]}
    assert "frame" in names
    assert not names & {"word", "pd", "In", "Out"}


def test_failed_and_ipython_cells_are_commented_out(kernel):
    _exec("-c", "%time 1\n")
    _exec("-c", "broken = 1 / 0")
    _exec("-c", "import pandas as pd\nlast = pd.Series([1])")
    exported = _tool(kernel, "export_code", handle="last")
    assert "# broken = 1 / 0" in exported["code"]
    assert "# %time 1" in exported["code"]
    assert len(exported["warnings"]) == 2
    compile(exported["code"], "script", "exec")


def test_exec_reports_errors_and_reads_stdin(kernel):
    failed = _exec("-c", "raise ValueError('no')")
    assert failed.returncode == 1
    assert "ValueError: no" in failed.stderr and "\x1b" not in failed.stderr
    assert _exec("-", stdin="print(6 * 7)").stdout == "42\n"


def test_background_job_runs_in_the_kernel(kernel):
    _tool(kernel, "load_data", dataset="airline", assign_to="y")
    _tool(kernel, "instantiate", spec="NaiveForecaster()", assign_to="bg")
    job = _tool(kernel, "call_method", handle="bg", method="fit", args=["y"], run_async=True)
    deadline = time.monotonic() + 30
    while _tool(kernel, "check_job_status", job_id=job["job_id"])["status"] == "running":
        assert time.monotonic() < deadline
        time.sleep(0.05)
    assert _exec("-c", "print(bg.is_fitted)").stdout == "True\n"


def test_component_with_classes_in_its_tags_is_described(kernel):
    response = kernel.run_tool("describe_component", {"name": "DateTimeFeatures"})
    assert response["success"], response


def test_dead_kernel_is_reported_and_replaced(runtime):
    # Its own file name, as the module's kernel uses this process id.
    kernel = Kernel()
    kernel.connection_file = str(runtime / "other.json")
    try:
        response = kernel.run_tool("instantiate", {"spec": "__import__('os')._exit(3)"})
        assert response["error_type"] == "KernelError"
        assert "exit code 3" in response["error"] and "lost" in response["error"]
        assert kernel.run_tool("list_handles", {})["count"] == 0
    finally:
        kernel.close()


@pytest.fixture
def notebook(runtime):
    """A kernel that somebody else started, with a variable in it."""
    path = runtime / "notebook.json"
    process = subprocess.Popen(
        [sys.executable, "-m", "ipykernel_launcher", "-f", str(path)],
        env=ENV,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 30
    while not path.is_file() or not path.read_text().endswith("}"):
        assert time.monotonic() < deadline
        time.sleep(0.05)
    setup = "from sktime.datasets import load_airline\nmine = load_airline()"
    assert _exec("--connection-file", str(path), "-c", setup).returncode == 0
    yield path
    process.kill()
    process.wait()


def test_attach_to_a_running_kernel(notebook):
    kernel = Kernel(str(notebook))
    try:
        loaded = _tool(kernel, "load_data", variable="mine")
        assert loaded["result"]["shape"] == [144]
        # Cells from before the attach are part of the script too.
        assert "mine = load_airline()" in _tool(kernel, "export_code", handle="mine")["code"]
    finally:
        kernel.close()
    still = _exec("--connection-file", str(notebook), "-c", "print(len(mine))")
    assert still.stdout == "144\n", "closing must leave the person's kernel running"


def test_attach_refuses_other_versions(notebook, monkeypatch):
    monkeypatch.setattr("sktime.__version__", "0.0.1")
    response = Kernel(str(notebook)).run_tool("list_handles", {})
    assert "0.0.1 in the server" in response["error"]


def test_missing_connection_file():
    with pytest.raises(KernelError, match="connect_info"):
        Kernel("does-not-exist.json")


def test_exec_without_a_server(tmp_path, monkeypatch):
    monkeypatch.setitem(ENV, "JUPYTER_RUNTIME_DIR", str(tmp_path))
    done = _exec("-c", "1")
    assert done.returncode == 2
    assert "--kernel" in done.stderr


def test_settings(monkeypatch):
    assert settings.mode == "standalone"
    monkeypatch.setenv("SKTIME_MCP_MODE", "Kernel")
    assert settings.mode == "kernel"
    monkeypatch.setenv("SKTIME_MCP_MODE", "other")
    assert settings.mode == "standalone"
    monkeypatch.setenv("SKTIME_MCP_KERNEL_CONNECTION_FILE", "x.json")
    assert settings.mode == "kernel"


def test_command_line():
    arguments = build_arg_parser().parse_args(["exec", "--connection-file", "f", "-c", "1"])
    assert (arguments.command, arguments.code, arguments.connection_file) == ("exec", "1", "f")
    assert build_arg_parser().parse_args(["--kernel"]).kernel


async def test_server_in_kernel_mode_over_stdio(runtime, tmp_path):
    """The server tells the agent the command, and the command reaches its variables."""
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "sktime_mcp", "--kernel"], env=ENV
    )
    with (tmp_path / "log").open("w") as log:
        async with (
            stdio_client(params, errlog=log) as (read, write),
            ClientSession(read, write) as session,
        ):
            init = await session.initialize()
            result = await session.call_tool("load_data", {"dataset": "airline", "assign_to": "w"})
            assert json.loads(result.content[0].text)["success"]
            command = init.instructions.split("your shell: ")[1].split(" -c 'CODE'")[0]
            done = subprocess.run(
                f"{command} -c 'print(len(w))'",
                shell=True,
                capture_output=True,
                text=True,
                env=ENV,
            )
            assert done.stdout == "144\n", done.stderr
    connection_file = Path(command.split()[-1])
    deadline = time.monotonic() + 10
    while connection_file.exists():
        assert time.monotonic() < deadline, "the kernel was not cleaned up"
        time.sleep(0.05)
