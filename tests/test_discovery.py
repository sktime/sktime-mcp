"""Everything sktime offers can be listed and described."""

from sktime_mcp.registry.namespace import public_functions, registered_objects
from sktime_mcp.tools.describe_component import describe_component_tool
from sktime_mcp.tools.query_registry import query_registry_tool


def test_every_public_function_can_be_described():
    for name, entries in public_functions().items():
        for module, _ in entries:
            described = describe_component_tool(f"{module}.{name}")
            assert described["success"] and described["kind"] == "function", described


def test_every_registered_object_can_be_described():
    for name in registered_objects():
        described = describe_component_tool(name)
        assert described["success"], described
        assert described["methods"] and described["docstring"]


def test_registry_lists_functions_and_unregistered_classes():
    functions = query_registry_tool(task="function", query="train_test_split")
    assert functions["results"][0]["name"] == "temporal_train_test_split"
    classes = {e["name"] for e in query_registry_tool(task="class", limit=500)["results"]}
    assert {"ForecastingHorizon", "ForecastingBenchmark"} <= classes


def test_describe_shows_real_signatures():
    described = describe_component_tool("NaiveForecaster")
    assert described["methods"]["predict_interval"] == "(fh=None, X=None, coverage=0.9)"
    assert described["import"] == "from sktime.forecasting.naive import NaiveForecaster"
    method = describe_component_tool("NaiveForecaster", "predict_interval")
    assert "coverage" in method["docstring"]
    missing = describe_component_tool("NaiveForecaster", "predict_intervals")
    assert "predict_interval" in missing["error"]
