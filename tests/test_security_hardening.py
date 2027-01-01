"""Conservative trust-boundary hardening (#540).

Covers the non-controversial parts: block private/dunder methods in
call_method (BUG-11), reject non-estimator instantiate results (BUG-10), and
cap run_command output (BUG-23). instantiate sandboxing (BUG-09) is
intentionally out of scope — the server already exposes run_command.
"""

import sys

import pytest

from sktime_mcp.tools.run_command import run_command_tool
from sktime_mcp.tools.run_sktime import call_method_tool, instantiate_tool


class TestCallMethodDenylist:
    @pytest.mark.parametrize(
        "m", ["__reduce__", "__class__", "__getattribute__", "_get_class_flags", "__init__"]
    )
    def test_private_methods_blocked(self, m):
        instantiate_tool("NaiveForecaster()", "f")
        res = call_method_tool("f", m)
        assert not res["success"]
        assert "private" in res["error"].lower()

    def test_public_method_still_works(self):
        instantiate_tool("NaiveForecaster(sp=12)", "f")
        res = call_method_tool("f", "get_params")
        assert res["success"]
        assert res["result"]["value"]["sp"] == 12


class TestInstantiateTypeCheck:
    @pytest.mark.parametrize("spec", ["42", "[1, 2, 3]", "'just a string'", "None"])
    def test_non_sktime_object_rejected(self, spec):
        res = instantiate_tool(spec)
        assert not res["success"]
        assert "not an sktime object" in res["error"]

    def test_class_without_call_is_explained(self):
        res = instantiate_tool("NaiveForecaster")
        assert not res["success"]
        assert "NaiveForecaster()" in res["error"]


class TestRunCommandCap:
    def test_large_output_truncated(self):
        # generate the output with python rather than `seq`, which is not on Windows
        code = "print(chr(10).join(map(str, range(100000))))"
        res = run_command_tool(f'"{sys.executable}" -c "{code}"')
        assert res["success"]
        assert res["truncated"] is True
        assert len(res["output"]) < 25_000
        assert "truncated" in res["output"]

    def test_small_output_not_truncated(self):
        res = run_command_tool("echo hello")
        assert res["success"]
        assert res["truncated"] is False
        assert res["output"] == "hello"

    def test_nonzero_exit_has_error_key(self):
        res = run_command_tool("exit 3")
        assert not res["success"]
        assert res["returncode"] == 3
        assert "error" in res
