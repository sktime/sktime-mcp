"""sktime's plotting functions, returned as images."""

import base64

import matplotlib.pyplot as plt
import pytest
from sktime.datasets import load_airline

from sktime_mcp.core.store import get_store
from sktime_mcp.tools.plotting import plot_tool, plotting_functions
from sktime_mcp.tools.run_sktime import call_function_tool, call_method_tool, instantiate_tool


@pytest.fixture(autouse=True)
def forecast():
    get_store().put(load_airline(), "y")
    call_function_tool("temporal_train_test_split", ["y"], {"test_size": 12}, ["train", "test"])
    instantiate_tool("NaiveForecaster(sp=12)", "f")
    call_method_tool("f", "fit", ["train"], {"fh": list(range(1, 13))})
    call_method_tool("f", "predict", assign_to="pred")
    call_method_tool("f", "predict_interval", kwargs={"coverage": 0.9}, assign_to="interval")
    call_method_tool("f", "predict_quantiles", kwargs={"alpha": [0.1, 0.5, 0.9]}, assign_to="q")
    yield
    assert not plt.get_fignums(), "a figure was left open"


CALLS = {
    "plot_series": (["train", "test", "pred"], {"labels": ["train", "test", "forecast"]}),
    "plot_correlations": (["y"], {}),
    "plot_lags": (["y"], {"lags": [1, 2]}),
    "plot_windows": (
        [{"$spec": "ExpandingWindowSplitter(fh=[1, 2], initial_window=100, step_length=20)"}, "y"],
        {},
    ),
    "plot_calibration": (["test", "q"], {}),
}


@pytest.mark.parametrize("function", CALLS)
def test_plot(function):
    args, kwargs = CALLS[function]
    response = plot_tool(function, args, kwargs)
    assert response["success"], response
    assert base64.b64decode(response["image_base64"]).startswith(b"\x89PNG")


def test_interval_band():
    response = plot_tool(
        args=["train", "pred"], kwargs={"pred_interval": "interval"}, image_format="svg"
    )
    assert response["success"], response
    assert b"<svg" in base64.b64decode(response["image_base64"])


def test_path_and_size(tmp_path):
    path = tmp_path / "new" / "plot.png"
    response = plot_tool(args=["y"], path=str(path), figsize=[4, 3], dpi=50)
    assert response["path"] == str(path)
    assert "image_base64" not in response
    assert path.read_bytes().startswith(b"\x89PNG")


def test_every_sktime_plotting_function_is_offered():
    assert set(CALLS) | {"plot_interval", "plot_windows"} <= set(plotting_functions())


def test_other_functions_are_refused():
    assert "plot_series" in plot_tool("load_airline")["error"]


def test_sktime_error_is_passed_on():
    assert not plot_tool(args=["y"], kwargs={"labels": ["a", "b"]})["success"]


def test_misspelt_handle_is_hinted_at():
    response = plot_tool(args=["y", "forecst"])
    assert not response["success"]
    assert "no handle called 'forecst'" in response["hint"]
