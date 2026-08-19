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


def eval_result(output: dict) -> str:
    return json.dumps(
        {
            "protocol_version": "agentos.eval.v1",
            "output": output,
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 10,
                "output_tokens": 2,
                "reasoning_tokens": 0,
            },
        }
    )


@patch("tau2.utils.agentos_llm._native_client")
def test_agentos_text_turn_sends_policy_history_and_tools(native_client) -> None:
    eval_turn = native_client.return_value.eval_turn_json
    eval_turn.return_value = eval_result(
        {"type": "message", "content": "Done"}
    ).encode()

    message = generate(
        "agentos",
        [
            SystemMessage(role="system", content="Follow the policy."),
            UserMessage.text("Find order 42"),
        ],
        tools=[Tool(lookup_order)],
    )

    assert isinstance(message, AssistantMessage)
    assert message.content == "Done"
    assert message.usage == {"prompt_tokens": 10, "completion_tokens": 2}
    request = json.loads(eval_turn.call_args.args[0])
    assert request["policy"] == "Follow the policy."
    assert request["messages"] == [{"role": "user", "content": "Find order 42"}]
    assert request["tools"][0]["name"] == "lookup_order"
    assert request["tools"][0]["mutates_home"] is False
    assert eval_turn.call_args.args[1] == 300_000


@patch("tau2.utils.agentos_llm._native_client")
def test_agentos_tool_call_keeps_complete_history(native_client) -> None:
    eval_turn = native_client.return_value.eval_turn_json
    eval_turn.side_effect = [
        eval_result(
            {
                "type": "tool_calls",
                "tool_calls": [
                    {
                        "call_id": "call_42",
                        "name": "lookup_order",
                        "arguments": {"order_id": "42"},
                    }
                ],
            }
        ).encode(),
        eval_result({"type": "message", "content": "Found"}).encode(),
    ]
    history = [
        SystemMessage(role="system", content="Follow the policy."),
        UserMessage.text("Find order 42"),
    ]
    tool = Tool(lookup_order)

    tool_call_message = generate("agentos", history, tools=[tool])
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
    )

    assert isinstance(final_message, AssistantMessage)
    assert final_message.content == "Found"
    second_request = json.loads(eval_turn.call_args_list[1].args[0])
    assert [message["role"] for message in second_request["messages"]] == [
        "user",
        "assistant",
        "tool",
    ]
    assert second_request["messages"][2]["tool_call_id"] == "call_42"


@patch("tau2.utils.agentos_llm._native_client")
def test_agentos_native_failure_is_provider_error(native_client) -> None:
    native_client.return_value.eval_turn_json.side_effect = RuntimeError(
        '{"code":"agent_runtime_error","message":"runtime unavailable"}'
    )

    with pytest.raises(AgentOSProviderError, match="runtime unavailable"):
        generate("agentos", [UserMessage.text("Hello")])
