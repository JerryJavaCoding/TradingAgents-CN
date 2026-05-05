"""Tests for DeepSeek thinking mode and OpenAI reasoning_effort support."""
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from tradingagents.llm_clients.openai_client import (
    NormalizedChatOpenAI,
    OpenAIClient,
    _REASONING_MODEL_PREFIXES,
)


def _make_deepseek_llm():
    return NormalizedChatOpenAI(
        model="deepseek-v4-flash",
        base_url="https://api.deepseek.com",
        api_key="test-key",
        extra_body={"thinking": {"type": "enabled", "budget_tokens": 8192}},
    )


def _make_regular_llm():
    return NormalizedChatOpenAI(
        model="gpt-4o-mini",
        base_url="https://api.openai.com/v1",
        api_key="test-key",
    )


class TestNeedsReasoningPatch:
    """Test _needs_reasoning_patch detection."""

    def test_deepseek_thinking_enabled(self):
        llm = _make_deepseek_llm()
        assert llm._needs_reasoning_patch() is True

    def test_no_extra_body(self):
        llm = _make_regular_llm()
        assert llm._needs_reasoning_patch() is False

    def test_extra_body_without_thinking(self):
        llm = NormalizedChatOpenAI(
            model="gpt-4o", api_key="test",
            extra_body={"some_key": "value"},
        )
        assert llm._needs_reasoning_patch() is False


class TestPatchMessages:
    """Test message patching for reasoning_content."""

    def test_adds_reasoning_content_to_ai_messages(self):
        llm = _make_deepseek_llm()
        messages = [
            HumanMessage(content="hello"),
            AIMessage(content="hi", additional_kwargs={}),
            HumanMessage(content="how are you"),
        ]
        llm._patch_messages_in_place(messages)
        assert messages[1].additional_kwargs["reasoning_content"] == ""

    def test_preserves_existing_reasoning_content(self):
        llm = _make_deepseek_llm()
        messages = [
            AIMessage(content="hi", additional_kwargs={"reasoning_content": "I thought..."}),
        ]
        llm._patch_messages_in_place(messages)
        assert messages[0].additional_kwargs["reasoning_content"] == "I thought..."

    def test_skips_non_ai_messages(self):
        llm = _make_deepseek_llm()
        messages = [SystemMessage(content="system"), HumanMessage(content="hello")]
        llm._patch_messages_in_place(messages)
        # No exception raised, no reasoning_content added to non-AI messages
        assert not hasattr(messages[0], "additional_kwargs") or "reasoning_content" not in messages[0].additional_kwargs


class TestCreateChatResult:
    """Test _create_chat_result reasoning_content extraction."""

    def test_extracts_reasoning_content(self):
        llm = _make_deepseek_llm()
        mock_response = {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "The answer is 42",
                    "reasoning_content": "Let me think about this...",
                },
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
            "model": "deepseek-v4-flash",
        }
        result = llm._create_chat_result(mock_response)
        msg = result.generations[0].message
        assert isinstance(msg, AIMessage)
        assert msg.additional_kwargs["reasoning_content"] == "Let me think about this..."

    def test_handles_missing_reasoning_content(self):
        llm = _make_deepseek_llm()
        mock_response = {
            "choices": [{
                "message": {"role": "assistant", "content": "No reasoning here"},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
            "model": "deepseek-v4-flash",
        }
        result = llm._create_chat_result(mock_response)
        msg = result.generations[0].message
        assert msg.additional_kwargs.get("reasoning_content") == ""

    def test_no_injection_when_thinking_disabled(self):
        llm = _make_regular_llm()
        mock_response = {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "hello",
                    "reasoning_content": "some reasoning",
                },
                "finish_reason": "stop",
            }],
            "model": "gpt-4o-mini",
        }
        result = llm._create_chat_result(mock_response)
        msg = result.generations[0].message
        assert "reasoning_content" not in msg.additional_kwargs

    def test_extracts_reasoning_with_tool_calls(self):
        llm = _make_deepseek_llm()
        mock_response = {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_123",
                        "type": "function",
                        "function": {"name": "get_fundamentals", "arguments": '{"ticker": "600183"}'},
                    }],
                    "reasoning_content": "I need to call the tool first.",
                },
                "finish_reason": "tool_calls",
            }],
            "model": "deepseek-v4-flash",
        }
        result = llm._create_chat_result(mock_response)
        msg = result.generations[0].message
        assert msg.additional_kwargs["reasoning_content"] == "I need to call the tool first."
        assert len(msg.tool_calls) == 1


class TestGetRequestPayload:
    """Test payload patching for reasoning_content."""

    def test_injects_reasoning_content_into_assistant_messages(self):
        llm = _make_deepseek_llm()
        messages = [HumanMessage(content="hello")]
        payload = llm._get_request_payload(messages, stop=None)
        # The initial call has no assistant messages, so nothing to inject
        # But the payload should be valid
        assert "messages" in payload

    def test_does_not_inject_when_thinking_disabled(self):
        llm = _make_regular_llm()
        messages = [HumanMessage(content="hello")]
        payload = llm._get_request_payload(messages, stop=None)
        for msg in payload.get("messages", []):
            assert "reasoning_content" not in msg


class TestOpenAIClientConfig:
    """Test OpenAIClient configuration for reasoning models."""

    def test_deepseek_gets_thinking_mode(self):
        client = OpenAIClient(model="deepseek-v4-flash", provider="deepseek", api_key="test")
        llm = client.get_llm()
        assert llm.extra_body == {"thinking": {"type": "enabled", "budget_tokens": 8192}}
        assert llm._needs_reasoning_patch() is True

    def test_openai_model_no_deepseek_thinking(self):
        client = OpenAIClient(model="gpt-4o-mini", provider="openai", api_key="test")
        llm = client.get_llm()
        assert llm._needs_reasoning_patch() is False

    def test_o4_mini_gets_reasoning_effort(self):
        client = OpenAIClient(model="o4-mini", provider="openai", api_key="test")
        llm = client.get_llm()
        assert llm.reasoning_effort == "high"

    def test_o3_mini_gets_reasoning_effort(self):
        client = OpenAIClient(model="o3-mini", provider="openai", api_key="test")
        llm = client.get_llm()
        assert llm.reasoning_effort == "high"

    def test_regular_model_no_reasoning_effort(self):
        client = OpenAIClient(model="gpt-4o-mini", provider="openai", api_key="test")
        llm = client.get_llm()
        assert llm.reasoning_effort is None

    @pytest.mark.parametrize("model", ["o3-mini", "o4-mini"])
    def test_reasoning_models_drop_temperature(self, model):
        client = OpenAIClient(model=model, provider="openai", api_key="test", temperature=0.7)
        llm = client.get_llm()
        assert llm.temperature is None


class TestMultiTurnReasoningContent:
    """Test the full multi-turn flow for DeepSeek thinking mode."""

    def test_ai_message_reasoning_content_roundtrip(self):
        """Verify reasoning_content survives a full roundtrip."""
        llm = _make_deepseek_llm()

        # Simulate first API call response with tool calls
        mock_response = {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_123",
                        "type": "function",
                        "function": {"name": "get_fundamentals", "arguments": '{"ticker": "600183"}'},
                    }],
                    "reasoning_content": "I need to call the fundamentals tool first.",
                },
                "finish_reason": "tool_calls",
            }],
            "model": "deepseek-v4-flash",
        }

        result = llm._create_chat_result(mock_response)
        ai_msg = result.generations[0].message
        assert isinstance(ai_msg, AIMessage)
        assert ai_msg.additional_kwargs["reasoning_content"] == "I need to call the fundamentals tool first."

        # Simulate second turn: messages include the AI message from turn 1
        messages = [
            HumanMessage(content="Analyze 600183"),
            ai_msg,
            HumanMessage(content="Tool result: PE=15, PB=2.1"),
        ]
        llm._patch_messages_in_place(messages)

        # reasoning_content should be preserved
        assert messages[1].additional_kwargs["reasoning_content"] == "I need to call the fundamentals tool first."

    def test_empty_reasoning_content_for_messages_without_it(self):
        """Messages that predate thinking mode should get empty reasoning_content."""
        llm = _make_deepseek_llm()
        messages = [
            HumanMessage(content="hello"),
            AIMessage(content="hi"),  # No reasoning_content
        ]
        llm._patch_messages_in_place(messages)
        assert messages[1].additional_kwargs["reasoning_content"] == ""
