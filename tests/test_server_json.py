"""Tests for ``server.json``, the MCP Registry metadata file.

The registry verifies PyPI ownership by looking for ``mcp-name: <server name>``
in the package README, which PyPI publishes as the project description. These
tests keep ``server.json``, the README marker and the package version in step.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _server_json():
    return json.loads((ROOT / "server.json").read_text(encoding="utf-8"))


def _package_version():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version = "([^"]+)"', pyproject, flags=re.MULTILINE)
    assert match, "version not found in pyproject.toml"
    return match.group(1)


def test_server_json_versions_match_package():
    """The server and PyPI package versions match the pyproject version."""
    server = _server_json()
    version = _package_version()
    assert server["version"] == version
    pypi = [p for p in server["packages"] if p["registryType"] == "pypi"]
    assert len(pypi) == 1
    assert pypi[0]["identifier"] == "sktime-mcp"
    assert pypi[0]["version"] == version


def test_readme_has_mcp_name_marker():
    """The README carries the marker the registry needs to verify ownership."""
    name = _server_json()["name"]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    # the registry requires a boundary after the name: whitespace, a tag or -->
    pattern = re.escape(f"mcp-name: {name}") + r"(?=\s|<|-->)"
    assert re.search(pattern, readme)
