"""Commands for missing packages point at the Python that runs the calls."""

import shlex
import sys

import pytest
from sktime.forecasting.naive import NaiveForecaster

from sktime_mcp.core import environment
from sktime_mcp.core.calls import failure, instantiate
from sktime_mcp.core.environment import install_command, install_hint, missing_in
from sktime_mcp.core.store import get_store
from sktime_mcp.tools.catalog import TOOLS
from sktime_mcp.tools.run_sktime import instantiate_tool


@pytest.mark.parametrize("has_pip", [True, False])
def test_install_command_names_this_python(monkeypatch, has_pip):
    monkeypatch.setattr(environment.importlib.util, "find_spec", lambda name: has_pip or None)
    command = shlex.split(install_command("pyod>=1", "sktime[dl]"))
    assert sys.executable in command
    assert command[-2:] == ["pyod>=1", "sktime[dl]"]
    assert command[0] == (sys.executable if has_pip else "uv")


def test_hint_repeats_the_package_sktime_names():
    error = ModuleNotFoundError("Prophet needs it, please run: `pip install prophet` ")
    assert install_command("prophet") in failure(error)["hint"]
    assert "<package>" in install_hint("No module named 'foo'")


class _NeedsMissingPackages(NaiveForecaster):
    _tags = {"python_dependencies": ["not-there-a>=1", "not-there-b"]}


def test_creating_an_object_names_all_missing_packages():
    get_store().put(_NeedsMissingPackages(), "f")
    response = instantiate("Detrender() * f")
    assert response["success"]
    assert install_command("not-there-a>=1", "not-there-b") in response["hint"]


def test_nothing_is_said_when_nothing_is_missing():
    assert missing_in(NaiveForecaster()) == []
    assert "hint" not in instantiate("NaiveForecaster()")


def test_run_command_tells_where_to_install():
    assert install_command() in TOOLS["run_command"].description


def test_package_installed_while_running_is_noticed(tmp_path, monkeypatch):
    """As when run_command installs something: no restart is needed."""
    monkeypatch.syspath_prepend(tmp_path)
    get_store().put(_NeedsMissingPackages(), "f")
    assert "not-there-b" in instantiate_tool("Detrender() * f")["hint"]
    for name, version in (("not_there_a", "1.5"), ("not_there_b", "0.1")):
        info = tmp_path / f"{name}-{version}.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    assert "hint" not in instantiate_tool("Detrender() * f")
