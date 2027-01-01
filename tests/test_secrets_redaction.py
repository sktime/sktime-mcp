"""Regression tests for #556 item 23 (audit F-33): secrets must not leak into
adapter metadata, error messages or the server log."""

import dataclasses
import json
import logging

import pytest

from sktime_mcp.redaction import (
    redact_connection_string,
    redact_errors,
    redact_for_logging,
    redact_url,
)
from sktime_mcp.tools.catalog import TOOLS
from tests.test_mcp_wire import _connected_session

SECRET = "s3cr3tPW"
TOKEN = "tok3nXYZ"


# ---------------------------------------------------------------------------
# Connection strings (SQL adapter)
# ---------------------------------------------------------------------------


class TestConnectionStringRedaction:
    @pytest.mark.parametrize(
        "conn, must_keep",
        [
            (f"postgresql://alice:{SECRET}@db.example.com:5432/sales", "db.example.com:5432/sales"),
            (
                f"postgresql://db.example.com/sales?password={SECRET}&sslmode=require",
                "sslmode=require",
            ),
            (f"Driver={{ODBC Driver 17}};Server=srv;Database=d;UID=u;PWD={SECRET}", "Server=srv"),
            (f"mysql://db.example.com/sales?token={TOKEN}", "db.example.com/sales"),
            (f"bigquery://proj?credentials_path=/home/u/{SECRET}.json", "bigquery://proj"),
            (f"mssql+pyodbc:///?odbc_connect=Driver%3Dx%3BPWD%3D{SECRET}", "mssql+pyodbc:///"),
            (f"https://{TOKEN}@github.com/org/repo.csv", "github.com/org/repo.csv"),
        ],
    )
    def test_sanitize_connection_string_masks_credentials(self, conn, must_keep):
        out = redact_connection_string(conn)
        assert SECRET not in out
        assert TOKEN not in out
        assert "***" in out
        assert must_keep in out

    def test_non_credential_strings_untouched(self):
        assert redact_connection_string("sqlite:///tmp/data.db") == "sqlite:///tmp/data.db"
        assert redact_connection_string("Driver={x};Server=h;Database=d") == (
            "Driver={x};Server=h;Database=d"
        )
        assert (
            redact_url("https://example.com/a.csv?sep=%3B") == "https://example.com/a.csv?sep=%3B"
        )

    def test_userinfo_password_masked_but_username_kept(self):
        out = redact_url(f"postgresql://alice:{SECRET}@host/db")
        assert out == "postgresql://alice:***@host/db"


# ---------------------------------------------------------------------------
# Structured redaction used by the server log
# ---------------------------------------------------------------------------


class TestRedactForLogging:
    @pytest.mark.parametrize(
        "text",
        [
            f"Connection failed for mysql://demo:{SECRET}@example.invalid/db",
            f"Cannot connect to 'mysql://demo:{SECRET}@example.invalid/db' (retry)",
            f"https://demo:{SECRET}@[invalid/db",
            f"https://example.invalid/data?%74oken={TOKEN}&format=csv",
            f"https://example.invalid/data#access_token={TOKEN}",
        ],
    )
    def test_credentials_inside_error_prose(self, text):
        output = redact_for_logging({"error": text})
        assert SECRET not in str(output)
        assert TOKEN not in str(output)

    def test_error_redaction_preserves_successful_data(self):
        url = f"mysql://demo:{SECRET}@example.invalid/db"
        result = redact_errors({"data": url, "jobs": [{"errors": [f"Failed: {url}"]}]})
        assert result["data"] == url
        assert SECRET not in str(result["jobs"])

    def test_masks_credential_keys_anywhere(self):
        obj = {
            "config": {
                "connection_string": f"postgresql://u:{SECRET}@h/db?password={SECRET}",
                "api_key": "sk-live-123",
                "nested": {"Authorization": "Bearer abc", "token": "t"},
            },
            "url": f"https://h/x?token={TOKEN}",
            "password": SECRET,
        }
        out = redact_for_logging(obj)
        text = json.dumps(out)
        for needle in (SECRET, TOKEN, "sk-live-123", "Bearer abc"):
            assert needle not in text
        assert out["config"]["api_key"] == "***"
        assert out["config"]["nested"] == {"Authorization": "***", "token": "***"}
        assert out["config"]["connection_string"] == "postgresql://u:***@h/db?password=***"
        assert out["url"] == "https://h/x?token=***"

    def test_truncates_long_strings_and_large_payloads(self):
        out = redact_for_logging(
            {"image": "A" * 5000, "data": {"value": list(range(500))}, "rows": [1, 2, 3]}
        )
        assert len(out["image"]) < 300
        assert "truncated, 5000 chars" in out["image"]
        assert out["data"]["value"] == "<list: 500 items>"
        assert out["rows"] == [1, 2, 3]

    def test_leaves_ordinary_values_alone(self):
        obj = {"handle": "est_123", "fh": [1, 2, 3], "run_async": False, "n": None, "x": 1.5}
        assert redact_for_logging(obj) == obj


# ---------------------------------------------------------------------------
# Server log via call_tool
# ---------------------------------------------------------------------------

URL = f"postgresql://alice:{SECRET}@127.0.0.1:1/db?password={SECRET}"
ARGS = {"path": URL, "options": {"api_key": "sk-live-123"}}


async def _call_tool(name, arguments):
    async with _connected_session() as session:
        return await session.call_tool(name, arguments)


def _log_text(caplog):
    return "\n".join(r.getMessage() for r in caplog.records if r.name == "sktime_mcp.server")


class TestServerLogRedaction:
    async def test_exception_chain_is_redacted_in_response_and_rendered_logs(
        self, caplog, monkeypatch
    ):
        caplog.set_level(logging.DEBUG)

        def fail(**kwargs):
            try:
                raise OSError(f"Connection failed for {URL}")
            except OSError as exc:
                raise RuntimeError(f"Could not load {URL}") from exc

        entry = dataclasses.replace(TOOLS["load_data"], function=fail)
        monkeypatch.setitem(TOOLS, "load_data", entry)
        response = await _call_tool("load_data", ARGS)
        assert response.is_error
        assert SECRET not in response.content[0].text
        assert SECRET not in caplog.text
        assert "Traceback" in caplog.text
        assert "RuntimeError" in caplog.text
        assert "OSError" in caplog.text

    async def test_sktime_failure_is_redacted_in_logs_and_response(self, caplog):
        caplog.set_level(logging.DEBUG)
        response = await _call_tool("instantiate", {"spec": f"open({URL!r})"})
        body = json.loads(response.content[0].text)
        assert body["success"] is False
        assert SECRET not in body["error"]
        assert SECRET not in caplog.text
        assert any(record.name == "sktime_mcp.core.calls" for record in caplog.records)

    async def test_info_log_has_summary_but_no_secrets(self, caplog):
        caplog.set_level(logging.INFO, logger="sktime_mcp.server")
        await _call_tool("load_data", ARGS)
        text = _log_text(caplog)
        assert SECRET not in text
        assert "sk-live-123" not in text
        assert "=== Tool Call: load_data ===" in text
        assert "alice:***@127.0.0.1:1/db?password=***" in text
        assert "=== Result for load_data: success=False keys=[" in text
        assert "bytes=" in text
        # The full result body is not logged at INFO.
        assert "Result body for load_data" not in text

    async def test_debug_log_has_redacted_body(self, caplog):
        caplog.set_level(logging.DEBUG, logger="sktime_mcp.server")
        await _call_tool("load_data", ARGS)
        text = _log_text(caplog)
        assert SECRET not in text
        assert "Result body for load_data" in text
        assert '"success": false' in text
