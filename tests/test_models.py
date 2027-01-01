"""Saving and loading models."""

import numpy as np
import pytest
from sktime.base import load
from sktime.datasets import load_airline
from sktime.forecasting.naive import NaiveForecaster

from sktime_mcp.core.store import get_store
from sktime_mcp.tools.models import is_remote, load_model_tool, local_path, save_model_tool
from sktime_mcp.tools.run_sktime import call_method_tool, instantiate_tool


@pytest.fixture(autouse=True)
def model():
    get_store().put(load_airline(), "y")
    instantiate_tool("NaiveForecaster(sp=12)", "f")
    call_method_tool("f", "fit", ["y"], {"fh": [1, 2]})


def _expected():
    return list(NaiveForecaster(sp=12).fit(load_airline(), fh=[1, 2]).predict())


@pytest.mark.parametrize("suffix", ["", ".zip"])
def test_sktime_can_read_it_and_so_can_we(tmp_path, suffix):
    saved = save_model_tool("f", str(tmp_path / "folder" / f"model{suffix}"))
    assert saved["success"], saved
    assert saved["saved_path"] == str(tmp_path / "folder" / "model.zip")
    assert list(load(saved["saved_path"].removesuffix(".zip")).predict()) == _expected()
    assert load_model_tool(saved["saved_path"], "g")["success"]
    assert call_method_tool("g", "predict")["result"]["values"] == _expected()


def test_model_saved_by_plain_sktime(tmp_path):
    NaiveForecaster(sp=12).fit(load_airline(), fh=[1, 2]).save(str(tmp_path / "theirs"))
    response = load_model_tool(str(tmp_path / "theirs"), "g")
    assert response["success"] and response["result"]["is_fitted"]


def test_existing_file_is_kept(tmp_path):
    path = str(tmp_path / "m")
    save_model_tool("f", path)
    assert "already exists" in save_model_tool("f", path)["error"]


def test_mlflow_round_trip(tmp_path):
    saved = save_model_tool("f", (tmp_path / "ml").as_uri(), format="mlflow")
    assert saved["success"], saved
    assert saved["saved_path"] == str(tmp_path / "ml")
    response = load_model_tool(str(tmp_path / "ml"), "g")
    assert response["success"], response
    assert np.allclose(call_method_tool("g", "predict")["result"]["values"], _expected())


def test_missing_model(tmp_path):
    assert "no saved model" in load_model_tool(str(tmp_path / "nope"))["error"]


def test_paths():
    assert is_remote("s3://bucket/model") and is_remote("runs:/abc/model")
    assert not is_remote("file:///tmp/m") and not is_remote("/tmp/m")
    assert str(local_path("file://localhost/tmp/m")).endswith("m")
    assert "format='mlflow'" in save_model_tool("f", "s3://b/m", format="sktime")["error"]
