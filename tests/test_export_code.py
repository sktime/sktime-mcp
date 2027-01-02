"""The exported script runs without the server and gives the same result."""

import subprocess
import sys

import pandas as pd
import pytest

from sktime_mcp.core.history import get_history
from sktime_mcp.core.store import get_store
from sktime_mcp.tools.codegen import export_code_tool
from sktime_mcp.tools.evaluate import evaluate_tool
from sktime_mcp.tools.load_data import load_data_tool
from sktime_mcp.tools.models import load_model_tool, save_model_tool
from sktime_mcp.tools.run_sktime import call_function_tool, call_method_tool, instantiate_tool


def _replay(handle, tmp_path, ignore=()):
    """Run the script in a new process and compare what it made with the stored object."""
    response = export_code_tool(handle)
    assert response["success"], response
    code = response["code"]
    assert "sktime_mcp" not in code
    out = tmp_path / "out.pkl"
    script = f"{code}\nimport pandas as _pd\n_pd.to_pickle({handle}, {str(out)!r})\n"
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert done.returncode == 0, f"{code}\n{done.stderr}"
    made, stored = pd.read_pickle(out), get_store().get(handle)
    if isinstance(stored, pd.Series):
        pd.testing.assert_series_equal(made, stored)
    elif isinstance(stored, pd.DataFrame):
        keep = [c for c in stored.columns if c not in ignore]
        pd.testing.assert_frame_equal(made[keep], stored[keep])
    else:
        assert made == stored
    return code


def test_forecasting_session(tmp_path):
    load_data_tool(dataset="airline", assign_to="y")
    call_function_tool("temporal_train_test_split", ["y"], {"test_size": 12}, ["train", "test"])
    instantiate_tool("ExpandingWindowSplitter(fh=[1, 2], initial_window=100)", "cv")
    instantiate_tool("NaiveForecaster()", "base")
    instantiate_tool("ForecastingGridSearchCV(base, cv, {'sp': [1, 12]})", "model")
    call_method_tool("model", "fit", ["train"], {"fh": {"$spec": "ForecastingHorizon([1, 2])"}})
    call_method_tool("model", "update", ["test"])
    call_method_tool("model", "predict", assign_to="forecast")
    instantiate_tool("ThetaForecaster()", "unrelated")
    code = _replay("forecast", tmp_path)
    assert "model.update(test)" in code
    assert "Theta" not in code
    assert "craft" not in code


def test_evaluate_and_metrics(tmp_path):
    load_data_tool(dataset="airline", assign_to="y")
    instantiate_tool("NaiveForecaster(sp=12)", "f")
    evaluate_tool(
        "f",
        y="y",
        cv="ExpandingWindowSplitter(fh=[1], initial_window=100, step_length=12)",
        scoring="MeanAbsoluteError()",
        assign_to="table",
    )
    _replay("table", tmp_path, ignore=("fit_time", "pred_time"))


def test_parquet_with_frequency(tmp_path):
    index = pd.date_range("2020-01-01", periods=6, freq="MS")
    pd.DataFrame({"v": range(6)}, index=index).to_parquet(tmp_path / "d.parquet")
    load_data_tool(path=str(tmp_path / "d.parquet"), columns="v", freq="MS", assign_to="y")
    code = _replay("y", tmp_path)
    assert "y.index.freq = 'MS'" in code


def test_loaded_model(tmp_path):
    load_data_tool(dataset="airline", assign_to="y")
    instantiate_tool("NaiveForecaster()", "f")
    call_method_tool("f", "fit", ["y"], {"fh": [1]})
    save_model_tool("f", str(tmp_path / "m"))
    load_model_tool(str(tmp_path / "m"), "g")
    call_method_tool("g", "predict", assign_to="p")
    _replay("p", tmp_path)


def test_shorthands_and_libraries(tmp_path):
    load_data_tool(dataset="airline", assign_to="y")
    instantiate_tool(
        "CurveFitForecaster(np.polyval and (lambda x, a, b: a * x + b), {'p0': [1, 1]})"
    )
    instantiate_tool(
        "TransformedTargetForecaster([('d', Detrender()), ('f', NaiveForecaster())])", "m"
    )
    call_method_tool("m", "fit", ["y"], {"fh": [1, 2]})
    call_method_tool("m", "predict", assign_to="p")
    _replay("p", tmp_path)


def test_rebound_name_uses_the_latest_steps(tmp_path):
    load_data_tool(dataset="airline", assign_to="y")
    instantiate_tool("NaiveForecaster()", "f")
    call_method_tool("f", "fit", ["y"], {"fh": [1]})
    instantiate_tool("NaiveForecaster(sp=12)", "f")
    call_method_tool("f", "fit", ["y"], {"fh": [1]})
    call_method_tool("f", "predict", assign_to="p")
    assert "NaiveForecaster()" not in _replay("p", tmp_path)


@pytest.mark.parametrize(
    "args,kwargs",
    [([], {"fh": [2, 3]}), ([[2, 3]], {})],
)
def test_predict_horizon_is_kept(tmp_path, args, kwargs):
    # A forecaster remembers the horizon from predict(fh=...), so dropping
    # that call made the exported script forecast January instead of
    # February and March.
    load_data_tool(dataset="airline", assign_to="y")
    instantiate_tool("NaiveForecaster(sp=12)", "f")
    call_method_tool("f", "fit", ["y"], {"fh": [1]})
    call_method_tool("f", "predict", args, kwargs)
    call_method_tool("f", "predict", assign_to="p")
    code = _replay("p", tmp_path)
    assert "[2, 3]" in code


@pytest.mark.parametrize("handle", ["missing", "unrecorded"])
def test_nothing_to_export(handle):
    get_store().put(pd.Series([1]), "unrecorded")
    get_history().clear()
    response = export_code_tool(handle)
    assert not response["success"] and handle in response["error"]
