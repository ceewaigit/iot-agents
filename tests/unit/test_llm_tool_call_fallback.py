from iot_agent.llm.client import LLMClient


def test_parse_tool_call_from_content_simple_parameters() -> None:
    content = '{"type":"function","name":"list_behaviors","parameters":{}}'
    calls = LLMClient._parse_tool_calls_from_content(content)
    assert calls is not None
    assert len(calls) == 1
    assert calls[0].name == "list_behaviors"
    assert calls[0].arguments == {}


def test_parse_tool_call_from_content_code_fence() -> None:
    content = "```json\n{\"type\":\"function\",\"name\":\"delete_state\",\"parameters\":{\"path\":\"behaviors/x.md\"}}\n```"
    calls = LLMClient._parse_tool_calls_from_content(content)
    assert calls is not None
    assert calls[0].name == "delete_state"
    assert calls[0].arguments == {"path": "behaviors/x.md"}


def test_parse_tool_call_from_content_non_json_returns_none() -> None:
    calls = LLMClient._parse_tool_calls_from_content("hello there")
    assert calls is None

