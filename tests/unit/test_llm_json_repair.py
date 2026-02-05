"""Tests for robust JSON argument parsing in LLMClient.

These tests verify that the LLM client can handle malformed JSON arguments
from LLM tool calls, particularly:
- Unescaped newlines in code strings (common with JSX/code generation)
- Missing quotes and trailing commas
- Special characters that aren't properly escaped

The fix prevents the "missing required positional argument" errors that
occur when JSON parsing fails and tools are called with empty {} arguments.
"""

import pytest
from unittest.mock import MagicMock, patch

from iot_agent.llm.client import LLMClient, ToolCall


@pytest.fixture
def llm_client():
    """Create an LLMClient instance for testing without full initialization."""
    with patch.object(LLMClient, '__init__', lambda self, config=None: None):
        client = LLMClient()
        return client


class TestParseJsonArguments:
    """Tests for _parse_json_arguments method."""

    def test_valid_json_parses_correctly(self, llm_client):
        """Valid JSON should parse without issues."""
        result = llm_client._parse_json_arguments('{"key": "value"}', 'test_tool')
        assert result == {"key": "value"}

    def test_complex_valid_json(self, llm_client):
        """Complex nested valid JSON should parse correctly."""
        json_str = '{"code": "const x = 1;", "options": {"format": "jsx"}}'
        result = llm_client._parse_json_arguments(json_str, 'test_tool')
        assert result == {"code": "const x = 1;", "options": {"format": "jsx"}}

    def test_unescaped_newlines_in_code_string(self, llm_client):
        """JSON with literal newlines in string values should be repaired."""
        # This simulates the actual bug: LLM outputs code with literal newlines
        malformed = '''{"code": "import {interpolate} from 'remotion';

const Component = () => {
  return <div>Hello</div>;
};"}'''
        result = llm_client._parse_json_arguments(malformed, 'render_video')

        assert result is not None, "Should not return None for repairable JSON"
        assert 'code' in result, "Should have 'code' key"
        assert 'interpolate' in result['code'], "Code content should be preserved"

    def test_completely_invalid_json_returns_none(self, llm_client):
        """Completely invalid JSON should return None, not empty dict."""
        result = llm_client._parse_json_arguments('not json {{{{', 'bad_tool')
        assert result is None, "Should return None for completely invalid JSON"

    def test_empty_string_returns_empty_dict(self, llm_client):
        """Empty string should return empty dict (valid for tools with no args)."""
        result = llm_client._parse_json_arguments('', 'no_args_tool')
        assert result == {}

    def test_whitespace_only_returns_empty_dict(self, llm_client):
        """Whitespace-only string should return empty dict."""
        result = llm_client._parse_json_arguments('   \n\t  ', 'no_args_tool')
        assert result == {}

    def test_json_with_tabs_in_strings(self, llm_client):
        """JSON with tab characters in string values should be handled."""
        tabbed = '{"code": "function() {\treturn true;\t}"}'
        result = llm_client._parse_json_arguments(tabbed, 'test_tool')
        assert result is not None
        assert 'code' in result

    def test_non_dict_result_returns_empty_dict(self, llm_client):
        """JSON that parses to non-dict should return empty dict."""
        result = llm_client._parse_json_arguments('[1, 2, 3]', 'test_tool')
        assert result == {}

    def test_json_with_trailing_comma(self, llm_client):
        """JSON with trailing commas should be repaired."""
        malformed = '{"key": "value", "other": 123,}'
        result = llm_client._parse_json_arguments(malformed, 'test_tool')
        # json_repair handles trailing commas
        assert result is not None
        assert result.get('key') == 'value'


class TestFixUnescapedNewlines:
    """Tests for _fix_unescaped_newlines_in_strings method."""

    def test_literal_newline_is_escaped(self, llm_client):
        """Literal newlines inside strings should be escaped."""
        input_str = '{"code": "line1\nline2"}'
        result = llm_client._fix_unescaped_newlines_in_strings(input_str)
        assert result == '{"code": "line1\\nline2"}'

    def test_already_escaped_newline_unchanged(self, llm_client):
        """Already escaped \\n should not be double-escaped."""
        input_str = '{"code": "line1\\nline2"}'
        result = llm_client._fix_unescaped_newlines_in_strings(input_str)
        assert result == input_str

    def test_carriage_return_newline(self, llm_client):
        """Windows-style \\r\\n should be converted to \\n."""
        input_str = '{"code": "line1\r\nline2"}'
        result = llm_client._fix_unescaped_newlines_in_strings(input_str)
        assert result == '{"code": "line1\\nline2"}'

    def test_tab_inside_string_is_escaped(self, llm_client):
        """Literal tabs inside strings should be escaped."""
        input_str = '{"code": "col1\tcol2"}'
        result = llm_client._fix_unescaped_newlines_in_strings(input_str)
        assert result == '{"code": "col1\\tcol2"}'

    def test_newlines_outside_strings_preserved(self, llm_client):
        """Newlines outside of string values should be preserved."""
        input_str = '{\n  "key": "value"\n}'
        result = llm_client._fix_unescaped_newlines_in_strings(input_str)
        # Newlines outside strings are fine in JSON
        assert result == input_str


class TestParseToolCallsSkipsInvalidArgs:
    """Tests for _parse_tool_calls skipping tool calls with unparseable args."""

    def _make_tool_call_mock(self, id: str, name: str, arguments: str):
        """Create a mock tool call with proper attribute handling."""
        mock_function = MagicMock()
        mock_function.name = name
        mock_function.arguments = arguments

        mock_tc = MagicMock()
        mock_tc.id = id
        mock_tc.function = mock_function
        return mock_tc

    def test_skips_tool_call_with_invalid_args(self, llm_client):
        """Tool calls with completely unparseable args should be skipped."""
        # Create a mock response with one valid and one invalid tool call
        mock_response = MagicMock()
        mock_message = MagicMock()
        mock_message.tool_calls = [
            self._make_tool_call_mock("call_1", "valid_tool", '{"key": "value"}'),
            self._make_tool_call_mock("call_2", "invalid_tool", 'completely broken {{{{'),
        ]
        mock_response.choices = [MagicMock(message=mock_message)]

        result = llm_client._parse_tool_calls(mock_response)

        # Should only return the valid tool call
        assert len(result) == 1
        assert result[0].name == "valid_tool"
        assert result[0].arguments == {"key": "value"}

    def test_returns_none_when_all_tool_calls_invalid(self, llm_client):
        """Should return None when all tool calls have unparseable args."""
        mock_response = MagicMock()
        mock_message = MagicMock()
        mock_message.tool_calls = [
            self._make_tool_call_mock("call_1", "bad_tool", 'not json'),
        ]
        mock_response.choices = [MagicMock(message=mock_message)]

        result = llm_client._parse_tool_calls(mock_response)

        assert result is None

    def test_repairs_malformed_code_args(self, llm_client):
        """Tool calls with malformed code args should be repaired and processed."""
        mock_response = MagicMock()
        mock_message = MagicMock()
        # Simulate the actual bug: code with literal newlines
        mock_message.tool_calls = [
            self._make_tool_call_mock(
                "call_1",
                "render_video",
                '{"code": "const x = 1;\nconst y = 2;"}'
            ),
        ]
        mock_response.choices = [MagicMock(message=mock_message)]

        result = llm_client._parse_tool_calls(mock_response)

        assert result is not None
        assert len(result) == 1
        assert result[0].name == "render_video"
        assert "code" in result[0].arguments
