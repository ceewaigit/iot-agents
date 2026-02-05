"""Tool schema compatibility tests (provider-agnostic)."""

from iot_agent.llm.tools import ToolRegistry


def test_create_visual_values_items_are_typed_for_strict_providers():
    """Gemini-style function calling requires array items to include a concrete `type`."""
    registry = ToolRegistry()
    schemas = registry.get_schemas()

    create_visual = next(s for s in schemas if s["function"]["name"] == "create_visual")
    values_schema = (
        create_visual["function"]["parameters"]["properties"]["components"]["items"]["properties"]["values"]
    )
    items_schema = values_schema["items"]

    assert "anyOf" not in items_schema
    assert items_schema["type"] == "object"
    assert items_schema["properties"]["value"]["type"] == "number"

