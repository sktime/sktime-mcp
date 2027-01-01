"""Guard against untyped inputSchema properties.

A property without a type constraint is serialized as a string by some MCP
clients, which silently breaks the parameter on the Python side. This is
invisible to unit tests that call the tool functions directly — it only
appears over the wire — so we lint the schemas instead.
"""

import inspect

from sktime_mcp.server import get_tools
from sktime_mcp.tools.catalog import TOOLS

# A property is considered typed if it has any of these constraint keywords.
_TYPE_KEYWORDS = {"type", "enum", "anyOf", "oneOf", "allOf", "const"}


def _iter_properties(schema, path):
    """Yield (path, property_schema) for every property, recursively."""
    if not isinstance(schema, dict):
        return
    for prop_name, prop_schema in schema.get("properties", {}).items():
        prop_path = f"{path}.{prop_name}"
        yield prop_path, prop_schema
        yield from _iter_properties(prop_schema, prop_path)
        if isinstance(prop_schema, dict):
            yield from _iter_properties(prop_schema.get("items"), f"{prop_path}[]")


def _all_tool_properties():
    for tool in get_tools():
        yield from _iter_properties(tool.input_schema, tool.name)


def test_every_schema_property_declares_a_type():
    untyped = [
        path
        for path, prop in _all_tool_properties()
        if isinstance(prop, dict) and not (_TYPE_KEYWORDS & prop.keys())
    ]
    assert not untyped, (
        "inputSchema properties without a type constraint (clients stringify "
        f"their values in transit): {untyped}"
    )


def test_schemas_match_the_functions():
    """Every parameter is offered, every offer exists, and required and defaults agree."""
    for entry in TOOLS.values():
        parameters = inspect.signature(entry.function).parameters
        assert list(entry.properties) == list(parameters), entry.name
        required = [n for n, p in parameters.items() if p.default is p.empty]
        assert list(entry.required) == required, entry.name
        for name, schema in entry.properties.items():
            if "default" in schema:
                assert schema["default"] == parameters[name].default, (entry.name, name)


def test_unknown_arguments_are_refused():
    assert all(t.input_schema["additionalProperties"] is False for t in get_tools())
