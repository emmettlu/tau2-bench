"""AgentOS provider for tau2 text LLM calls."""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Sequence
from functools import cache
from typing import Any

from tau2.data_model.message import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.environment.tool import Tool

EVAL_PROTOCOL_VERSION = "agentos.eval.v1"
DEFAULT_TIMEOUT_SECONDS = 300.0
MAX_DIAGNOSTIC_BYTES = 4096


class AgentOSProviderError(RuntimeError):
    """Raised when an AgentOS evaluation turn cannot produce a valid response."""


def generate_agentos(
    messages: Sequence[Message],
    tools: Sequence[Tool] | None = None,
    *,
    timeout_seconds: float | None = None,
) -> AssistantMessage:
    """Generate one stateless text turn through the native AgentOS client."""

    system_messages = [
        message.content
        for message in messages
        if isinstance(message, SystemMessage) and message.content
    ]
    conversation = [
        message for message in messages if not isinstance(message, SystemMessage)
    ]
    request = {
        "protocol_version": EVAL_PROTOCOL_VERSION,
        "policy": "\n\n".join(system_messages),
        "messages": [_message_payload(message) for message in conversation],
        "tools": [_tool_payload(tool) for tool in tools or []],
    }
    timeout = (
        timeout_seconds if timeout_seconds is not None else _timeout_from_environment()
    )
    if not math.isfinite(timeout) or timeout <= 0:
        raise AgentOSProviderError("AgentOS eval timeout must be positive")
    timeout_ms = max(math.ceil(timeout * 1000), 1)

    started_at = time.monotonic()
    try:
        payload = _native_client().eval_turn_json(
            json.dumps(request, separators=(",", ":")).encode(),
            timeout_ms,
        )
    except Exception as error:  # noqa: BLE001
        raise AgentOSProviderError(_native_error_message(error)) from error
    generation_time_seconds = time.monotonic() - started_at

    try:
        result = json.loads(payload)
    except json.JSONDecodeError as error:
        raise AgentOSProviderError("AgentOS eval turn returned invalid JSON") from error
    if not isinstance(result, dict):
        raise AgentOSProviderError("AgentOS eval turn returned a non-object JSON value")
    if result.get("protocol_version") != EVAL_PROTOCOL_VERSION:
        raise AgentOSProviderError(
            "AgentOS eval turn returned an unsupported protocol version"
        )
    return _assistant_message(
        result,
        generation_time_seconds=generation_time_seconds,
    )


@cache
def _native_client() -> Any:
    from agentos_runtime._agentos_native import NativeEvalClient

    return NativeEvalClient()


def _native_error_message(error: Exception) -> str:
    diagnostic = str(error).strip()
    try:
        value = json.loads(diagnostic)
        if isinstance(value, dict) and isinstance(value.get("message"), str):
            diagnostic = value["message"].strip()
    except json.JSONDecodeError:
        pass
    diagnostic = diagnostic[-MAX_DIAGNOSTIC_BYTES:]
    return f"AgentOS eval turn failed: {diagnostic or 'no diagnostic output'}"


def _timeout_from_environment() -> float:
    raw_value = os.environ.get("TAU2_AGENTOS_TIMEOUT_SECONDS")
    if raw_value is None:
        return DEFAULT_TIMEOUT_SECONDS
    try:
        timeout = float(raw_value)
    except ValueError as error:
        raise AgentOSProviderError(
            "TAU2_AGENTOS_TIMEOUT_SECONDS must be a number"
        ) from error
    if not math.isfinite(timeout) or timeout <= 0:
        raise AgentOSProviderError("TAU2_AGENTOS_TIMEOUT_SECONDS must be positive")
    return timeout


def _tool_payload(tool: Tool) -> dict[str, Any]:
    function = tool.openai_schema.get("function")
    if not isinstance(function, dict):
        raise AgentOSProviderError(f"tau2 tool {tool.name} has no function schema")
    parameters = function.get("parameters")
    if not isinstance(parameters, dict):
        raise AgentOSProviderError(f"tau2 tool {tool.name} has no parameter schema")
    return {
        "name": function.get("name", tool.name),
        "description": function.get("description", ""),
        "input_schema": parameters,
        "strict": False,
        "concurrency": "exclusive",
        "mutates_home": False,
    }


def _message_payload(message: Message) -> dict[str, Any]:
    if isinstance(message, UserMessage):
        return {"role": "user", "content": message.content or ""}
    if isinstance(message, AssistantMessage):
        if message.tool_calls is not None:
            return {
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [
                    {
                        "call_id": tool_call.id,
                        "name": tool_call.name,
                        "arguments": tool_call.arguments,
                    }
                    for tool_call in message.tool_calls
                ],
            }
        return {"role": "assistant", "content": message.content or ""}
    if isinstance(message, ToolMessage):
        return {
            "role": "tool",
            "content": message.content or "",
            "tool_call_id": message.id,
        }
    raise AgentOSProviderError(
        f"Unsupported tau2 message type: {type(message).__name__}"
    )


def _assistant_message(
    result: dict[str, Any],
    *,
    generation_time_seconds: float,
) -> AssistantMessage:
    output = result.get("output")
    if not isinstance(output, dict):
        raise AgentOSProviderError("AgentOS eval turn omitted its output object")

    usage = _usage_payload(result.get("usage"))
    output_type = output.get("type")
    if output_type == "message":
        content = output.get("content")
        if not isinstance(content, str) or not content.strip():
            raise AgentOSProviderError("AgentOS eval turn returned an empty message")
        return AssistantMessage.text(
            content,
            usage=usage,
            raw_data=result,
            generation_time_seconds=generation_time_seconds,
        )
    if output_type == "tool_calls":
        raw_calls = output.get("tool_calls")
        if not isinstance(raw_calls, list) or not raw_calls:
            raise AgentOSProviderError("AgentOS eval turn returned no tool calls")
        tool_calls = [_tool_call(raw_call) for raw_call in raw_calls]
        return AssistantMessage.text(
            "",
            tool_calls=tool_calls,
            usage=usage,
            raw_data=result,
            generation_time_seconds=generation_time_seconds,
        )
    raise AgentOSProviderError(f"Unknown AgentOS eval output type: {output_type!r}")


def _usage_payload(raw_usage: Any) -> dict[str, int] | None:
    if not isinstance(raw_usage, dict):
        return None
    input_tokens = raw_usage.get("input_tokens")
    output_tokens = raw_usage.get("output_tokens")
    if not isinstance(input_tokens, int) or not isinstance(output_tokens, int):
        return None
    return {
        "prompt_tokens": input_tokens,
        "completion_tokens": output_tokens,
    }


def _tool_call(raw_call: Any) -> ToolCall:
    if not isinstance(raw_call, dict):
        raise AgentOSProviderError("AgentOS eval turn returned an invalid tool call")
    call_id = raw_call.get("call_id")
    name = raw_call.get("name")
    arguments = raw_call.get("arguments")
    if (
        not isinstance(call_id, str)
        or not call_id
        or not isinstance(name, str)
        or not name
        or not isinstance(arguments, dict)
    ):
        raise AgentOSProviderError("AgentOS eval turn returned an invalid tool call")
    return ToolCall(id=call_id, name=name, arguments=arguments)
