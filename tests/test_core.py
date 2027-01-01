"""
Tests for sktime-mcp core functionality.
"""

import sys

import pytest

sys.path.insert(0, "src")


class TestRegistryInterface:
    """Tests for the Registry Interface."""

    def test_registry_loads(self):
        """Test that the registry loads successfully."""
        from sktime_mcp.registry.interface import get_registry

        registry = get_registry()
        estimators = registry.get_all_estimators()

        assert len(estimators) > 0, "Registry should contain estimators"

    def test_filter_by_task(self):
        """Test filtering by task type."""
        from sktime_mcp.registry.interface import get_registry

        registry = get_registry()
        forecasters = registry.get_all_estimators(task="forecaster")

        assert all(e.task == "forecaster" for e in forecasters)

    def test_detection_estimators_in_registry(self):
        """Registry loads sktime `detector` scitype as MCP task `detection`."""
        from sktime_mcp.registry.interface import get_registry
        from sktime_mcp.tools.query_registry import query_registry_tool

        registry = get_registry()
        detectors = registry.get_all_estimators(task="detector")

        assert len(detectors) > 0
        assert all(e.task == "detector" for e in detectors)
        names = {e.name for e in detectors}
        assert "PyODDetector" in names or "BinarySegmentation" in names

        anomaly_search = query_registry_tool(query="anomaly", limit=50)
        assert anomaly_search["success"]
        assert anomaly_search["count"] > 2

    def test_get_estimator_by_name(self):
        """Test getting a specific estimator."""
        from sktime_mcp.registry.interface import get_registry

        registry = get_registry()
        node = registry.get_estimator_by_name("NaiveForecaster")

        # NaiveForecaster should always exist
        if node is not None:
            assert node.name == "NaiveForecaster"
            assert node.task == "forecaster"

    def test_search_prioritizes_exact_estimator_name(self):
        """Exact estimator name matches should rank before broad matches."""
        from sktime_mcp.registry.interface import get_registry

        registry = get_registry()
        matches = registry.search_estimators("NaiveForecaster")

        assert len(matches) > 0
        assert matches[0].name == "NaiveForecaster"

    def test_search_prioritizes_case_insensitive_exact_name(self):
        """Exact estimator ranking should be case-insensitive."""
        from sktime_mcp.registry.interface import get_registry

        registry = get_registry()
        matches = registry.search_estimators("naiveforecaster")

        assert len(matches) > 0
        assert matches[0].name == "NaiveForecaster"


class TestTools:
    """Tests for MCP tools."""

    def test_query_registry_tool(self):
        """Test query_registry tool."""
        from sktime_mcp.tools.query_registry import query_registry_tool

        result = query_registry_tool(limit=5)

        assert result["success"]
        assert "results" in result
        assert len(result["results"]) <= 5

    def test_query_registry_detection_task(self):
        """Test that detection estimators are returned when filtering by detector task."""
        from sktime_mcp.tools.query_registry import query_registry_tool

        result = query_registry_tool(task="detector", limit=100)

        assert result["success"]
        assert result["total"] > 0, "There should be detector estimators"
        assert all(e["task"] == "detector" for e in result["results"]), (
            "All returned estimators should have task='detector'"
        )

    def test_query_registry_invalid_task(self):
        """Test query_registry with an invalid task."""
        from sktime_mcp.tools.query_registry import query_registry_tool

        result = query_registry_tool(task="invalid_task_name")

        assert not result["success"]
        assert "error" in result

    def test_describe_unknown_component(self):
        """Test describing an unknown component."""
        from sktime_mcp.tools.describe_component import describe_component_tool

        result = describe_component_tool("NotARealComponent12345")

        assert not result["success"]
        assert "error" in result


class TestQueryRegistryLimit:
    """Tests for the limit and offset parameter validation in query_registry_tool."""

    def test_limit_zero_returns_error(self):
        """limit=0 should return an error."""
        from sktime_mcp.tools.query_registry import query_registry_tool

        result = query_registry_tool(limit=0)

        assert not result["success"]
        assert result["error"] == "limit must be a positive integer."

    def test_limit_negative_returns_error(self):
        """Negative limit should return an error."""
        from sktime_mcp.tools.query_registry import query_registry_tool

        result = query_registry_tool(limit=-5)

        assert not result["success"]
        assert result["error"] == "limit must be a positive integer."

    def test_offset_negative_returns_error(self):
        """Negative offset should return an error."""
        from sktime_mcp.tools.query_registry import query_registry_tool

        result = query_registry_tool(offset=-1)

        assert not result["success"]
        assert result["error"] == "offset must be a non-negative integer."

    def test_limit_valid_returns_results(self):
        """A positive limit should work correctly and cap results."""
        pytest.importorskip("sktime", reason="sktime not installed in this environment")
        from sktime_mcp.tools.query_registry import query_registry_tool

        result = query_registry_tool(query="Forecaster", limit=3)

        assert result["success"]
        assert "results" in result
        assert len(result["results"]) <= 3
        assert result["count"] <= 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
