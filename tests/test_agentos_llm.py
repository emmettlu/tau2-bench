"""Tests for the AgentOS text LLM provider."""

import json
from unittest.mock import patch

import pytest

from tau2.data_model.message import (
    AssistantMessage,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from tau2.environment.tool import Tool
from tau2.utils.agentos_llm import AgentOSProviderError
from tau2.utils.llm_utils import generate


def lookup_order(order_id: str) -> dict[str, str]:
    """Look up an order.

    Args:
        order_id: Order identifier.

    Returns:
        The matching order.
    """

    return {"order_id": order_id}


def native_bootstrap() -> bytes:
    return json.dumps(
        {
            "abiVersion": "agentos.native.v1",
            "backend": "fake",
            "model": "fake",
            "maxOutputTokensPerTurn": 4096,
            "maxContextBytes": 256 * 1024,
        }
    ).encode()


def chat_response(content: str = "", *, tool_calls: list[dict] | None = None) -> bytes:
    return json.dumps(
        {
            "protocol_version": "agentos.chat.v1",
            "content": content,
            "tool_calls": tool_calls or [],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 10,
                "output_tokens": 2,
                "reasoning_tokens": 0,
            },
            "provider_items": [],
        }
    ).encode()


@patch("tau2.utils.agentos_llm._native_client")
def test_agentos_text_turn_sends_policy_history_and_tools(native_client) -> None:
    native_client.return_value.bootstrap_json.return_value = native_bootstrap()
    chat = native_client.return_value.chat_json
    chat.return_value = chat_response("Done")

    message = generate(
        "agentos",
        [
            SystemMessage(role="system", content="Follow the policy."),
            UserMessage.text("Find order 42"),
        ],
        tools=[Tool(lookup_order)],
        call_name="agent_response",
    )

    assert isinstance(message, AssistantMessage)
    assert message.content == "Done"
    assert message.usage == {"prompt_tokens": 10, "completion_tokens": 2}
    request = json.loads(chat.call_args.args[0])
    assert request["protocol_version"] == "agentos.chat.v1"
    assert request["messages"][0]["role"] == "system"
    assert "Follow the policy." in request["messages"][0]["content"]
    assert "every distinct user request" in request["messages"][0]["content"]
    assert "different scopes" in request["messages"][0]["content"]
    assert "optional tool arguments" in request["messages"][0]["content"]
    assert "catalog" not in request["messages"][0]["content"]
    assert request["messages"][1] == {"role": "user", "content": "Find order 42"}
    assert request["tools"][0]["name"] == "lookup_order"
    assert request["tools"][0]["mutates_home"] is False
    assert chat.call_args.args[1] == 300_000


@patch("tau2.utils.agentos_llm._native_client")
def test_agentos_non_agent_turn_is_rejected(
    native_client,
) -> None:
    with pytest.raises(AgentOSProviderError, match="evaluated agent response"):
        generate(
            "agentos",
            [
                SystemMessage(role="system", content="Grade the conversation."),
                UserMessage.text("Conversation transcript"),
            ],
            call_name="nl_assertions_eval",
        )

    native_client.assert_not_called()


@patch("tau2.utils.agentos_llm._native_client")
def test_agentos_tool_call_keeps_complete_history(native_client) -> None:
    native_client.return_value.bootstrap_json.return_value = native_bootstrap()
    chat = native_client.return_value.chat_json
    chat.side_effect = [
        chat_response(
            tool_calls=[
                {
                    "call_id": "call_42",
                    "name": "lookup_order",
                    "arguments": {"order_id": "42"},
                }
            ]
        ),
        chat_response("Found"),
    ]
    history = [
        SystemMessage(role="system", content="Follow the policy."),
        UserMessage.text("Find order 42"),
    ]
    tool = Tool(lookup_order)

    tool_call_message = generate(
        "agentos", history, tools=[tool], call_name="agent_response"
    )
    assert isinstance(tool_call_message, AssistantMessage)
    assert tool_call_message.tool_calls is not None
    final_message = generate(
        "agentos",
        history
        + [
            tool_call_message,
            ToolMessage(
                id="call_42",
                role="tool",
                content='{"status":"found"}',
            ),
        ],
        tools=[tool],
        call_name="agent_response",
    )

    assert isinstance(final_message, AssistantMessage)
    assert final_message.content == "Found"
    second_request = json.loads(chat.call_args_list[1].args[0])
    assert [message["role"] for message in second_request["messages"]] == [
        "system",
        "user",
        "assistant",
        "tool",
    ]
    assert second_request["messages"][3]["tool_call_id"] == "call_42"


@patch("tau2.utils.agentos_llm._native_client")
def test_agentos_native_failure_is_provider_error(native_client) -> None:
    native_client.return_value.bootstrap_json.return_value = native_bootstrap()
    native_client.return_value.chat_json.side_effect = RuntimeError(
        '{"code":"agent_runtime_error","message":"runtime unavailable"}'
    )

    with pytest.raises(AgentOSProviderError, match="runtime unavailable"):
        generate(
            "agentos",
            [
                SystemMessage(role="system", content="Follow the policy."),
                UserMessage.text("Hello"),
            ],
            call_name="agent_response",
        )
