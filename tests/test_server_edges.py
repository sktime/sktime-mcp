"""Server edge cases: integral floats, tag filters, sets in results, run_command timeouts."""

import contextlib
import json
import os
import re
import shlex
import signal
import sys
import time
from pathlib import Path

import pytest

from sktime_mcp.server import sanitize_for_json
from sktime_mcp.tools import run_command as run_command_module
from sktime_mcp.tools.job_tools import list_jobs_tool
from sktime_mcp.tools.query_registry import query_registry_tool
from sktime_mcp.tools.run_command import run_command_tool


class TestIntegralFloats:
    def test_query_registry_accepts_integral_float_limit_and_offset(self):
        res = query_registry_tool(task="forecaster", limit=5.0, offset=0.0)
        assert res["success"], res
        assert res["count"] == 5
        assert res["limit"] == 5 and isinstance(res["limit"], int)
        assert res["offset"] == 0 and isinstance(res["offset"], int)

    def test_query_registry_tag_page_accepts_integral_float_limit(self):
        res = query_registry_tool(task="tag", limit=3.0)
        assert res["success"], res
        assert res["count"] == 3

    @pytest.mark.parametrize("kwargs", [{"limit": 5.5}, {"offset": 1.5}])
    def test_query_registry_rejects_non_integral_float(self, kwargs):
        res = query_registry_tool(task="forecaster", **kwargs)
        assert res["success"] is False
        assert "integer" in res["error"].lower()
        assert "slice" not in res["error"].lower()

    def test_list_jobs_accepts_integral_float_limit_and_offset(self):
        res = list_jobs_tool(limit=5.0, offset=0.0)
        assert res["success"], res
        assert res["limit"] == 5 and isinstance(res["limit"], int)
        assert res["offset"] == 0 and isinstance(res["offset"], int)

    @pytest.mark.parametrize("kwargs", [{"limit": 2.5}, {"offset": 0.5}])
    def test_list_jobs_rejects_non_integral_float(self, kwargs):
        res = list_jobs_tool(**kwargs)
        assert res["success"] is False
        assert "integer" in res["error"].lower()


# ---------------------------------------------------------------------------
# F-48: the JSON-string `tags` branch is unreachable (schema says object)
# ---------------------------------------------------------------------------


class TestTagsStringBranchRemoved:
    def test_string_tags_is_structured_error_not_parsed(self):
        res = query_registry_tool(task="forecaster", tags='{"capability:pred_int": true}')
        assert res["success"] is False
        assert "dict" in res["error"].lower()

    def test_docstring_no_longer_claims_json_string_support(self):
        assert "JSON string" not in (query_registry_tool.__doc__ or "")


# ---------------------------------------------------------------------------
# F-49: sets serialise as lists, not as their repr string
# ---------------------------------------------------------------------------


class TestSanitizeSets:
    def test_set_becomes_sorted_list(self):
        assert sanitize_for_json({3, 1, 2}) == [1, 2, 3]

    def test_frozenset_becomes_sorted_list(self):
        assert sanitize_for_json(frozenset({"b", "a"})) == ["a", "b"]

    def test_nested_set_in_dict_is_json_serialisable(self):
        out = sanitize_for_json({"tags": {"x", "y"}})
        assert out == {"tags": ["x", "y"]}
        json.dumps(out)

    def test_unsortable_set_falls_back_to_list(self):
        out = sanitize_for_json({1, "a"})
        assert isinstance(out, list)
        assert set(out) == {1, "a"}
        json.dumps(out)


# ---------------------------------------------------------------------------
# F-50: run_command with a backgrounded child holding stdout
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
class TestRunCommandBackgroundChild:
    def test_detached_child_cannot_make_timeout_cleanup_unbounded(self, monkeypatch):
        monkeypatch.setattr(run_command_module, "_TIMEOUT_SECONDS", 0.5)
        monkeypatch.setattr(run_command_module, "_CLEANUP_TIMEOUT_SECONDS", 0.1)
        code = (
            "import subprocess, sys; "
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(5)'], "
            "start_new_session=True); print(p.pid, flush=True)"
        )
        started = time.monotonic()
        result = run_command_tool(f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}")
        try:
            assert time.monotonic() - started < 3
            assert result["timed_out"] is True
            assert result["success"] is False
        finally:
            if result.get("output", "").strip().isdigit():
                with contextlib.suppress(ProcessLookupError):
                    os.kill(int(result["output"].strip()), signal.SIGKILL)

    def test_timeout_returns_partial_output_and_kills_process_group(self, monkeypatch):
        monkeypatch.setattr(run_command_module, "_TIMEOUT_SECONDS", 1)
        started = time.monotonic()
        res = run_command_tool("sleep 3 & pid=$!; echo started $pid")
        elapsed = time.monotonic() - started

        assert elapsed < 2.5, f"took {elapsed:.1f}s: waited for the background child"
        assert res["success"] is False
        assert res["timed_out"] is True
        assert "started" in res["output"]
        assert "timed out" in res["error"].lower()

        # The background sleep must not outlive the tool call.
        pid = int(res["output"].split()[1])
        # SIGKILL/pipe closure can precede the final transition to zombie or
        # reaped state. Allow a bounded scheduling delay, not a live child.
        deadline = time.monotonic() + 1
        while True:
            try:
                text = Path(f"/proc/{pid}/status").read_text()
            except (FileNotFoundError, ProcessLookupError):
                return
            state = re.search(r"^State:\s+(\S)", text, re.M)
            if state and state.group(1) == "Z":
                return
            assert time.monotonic() < deadline, f"pid {pid} still alive: {text}"
            time.sleep(0.01)

    def test_fast_command_is_not_marked_timed_out(self):
        res = run_command_tool("echo hello")
        assert res["success"] is True
        assert res["timed_out"] is False
        assert res["output"] == "hello"
