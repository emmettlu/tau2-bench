"""AgentOS provider for tau2 text LLM calls."""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Sequence
from functools import cache
from typing import Any

from agentos_runtime.prompt import TASK_COMPLETENESS_POLICY

from tau2.data_model.message import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.environment.tool import Tool

TAU_RESULT_VERSION = "tau2.agentos.result.v1"
CHAT_PROTOCOL_VERSION = "agentos.chat.v1"
NATIVE_ABI_VERSION = "agentos.native.v1"
DEFAULT_TIMEOUT_SECONDS = 300.0
MAX_DIAGNOSTIC_BYTES = 4096
CONTEXT_REQUEST_OVERHEAD_BYTES = 4096
OPTIONAL_TOOL_ARGUMENT_POLICY = (
    "Only include optional tool arguments explicitly supplied by the user or "
    "required by policy. Never infer them."
)
AGENT_RESPONSE_CALL_NAMES = frozenset(
    {"agent_response", "agent_gt_response", "agent_solo_response"}
)


class AgentOSProviderError(RuntimeError):
    """Raised when an AgentOS evaluation turn cannot produce a valid response."""


def generate_agentos(
    messages: Sequence[Message],
    tools: Sequence[Tool] | None = None,
    *,
    call_name: str | None = None,
    timeout_seconds: float | None = None,
) -> AssistantMessage:
    """Generate one stateless text turn through the native AgentOS client."""

    if call_name not in AGENT_RESPONSE_CALL_NAMES:
        raise AgentOSProviderError(
            "AgentOS is only supported for evaluated agent response calls"
        )

    system_messages = [
        message.content
        for message in messages
        if isinstance(message, SystemMessage) and message.content
    ]
    conversation = [
        message for message in messages if not isinstance(message, SystemMessage)
    ]
    policy = "\n\n".join(system_messages).strip()
    if not policy:
        raise AgentOSProviderError("AgentOS eval policy must not be empty")
    conversation_payload = [_message_payload(message) for message in conversation]
    tool_payload = [_tool_payload(tool) for tool in tools or []]
    _validate_conversation(conversation_payload, tool_payload)
    timeout = (
        timeout_seconds if timeout_seconds is not None else _timeout_from_environment()
    )
    if not math.isfinite(timeout) or timeout <= 0:
        raise AgentOSProviderError("AgentOS eval timeout must be positive")
    timeout_ms = max(math.ceil(timeout * 1000), 1)

    started_at = time.monotonic()
    try:
        client = _native_client()
        bootstrap = _decode_object(client.bootstrap_json(), "AgentOS native bootstrap")
        if bootstrap.get("abiVersion") != NATIVE_ABI_VERSION:
            raise AgentOSProviderError(
                "AgentOS native inference uses an unsupported ABI version"
            )
        max_output_tokens = _positive_int(
            bootstrap.get("maxOutputTokensPerTurn"),
            "AgentOS native max output token budget",
        )
        max_context_bytes = _positive_int(
            bootstrap.get("maxContextBytes"),
            "AgentOS native context budget",
        )
        policy_parts = [
            policy,
            OPTIONAL_TOOL_ARGUMENT_POLICY,
            TASK_COMPLETENESS_POLICY,
        ]
        messages_payload = [
            {
                "role": "system",
                "content": "\n\n".join(policy_parts),
            },
            *conversation_payload,
        ]
        request = {
            "protocol_version": CHAT_PROTOCOL_VERSION,
            "messages": messages_payload,
            "tools": tool_payload,
            "max_output_tokens": max_output_tokens,
            "tool_choice": "auto" if tool_payload else "none",
            "parallel_tool_calls": bool(tool_payload),
            "metadata": {"request_kind": "tau3_eval"},
        }
        encoded_request = json.dumps(
            request,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode()
        context_bytes = len(encoded_request) + CONTEXT_REQUEST_OVERHEAD_BYTES
        if context_bytes > max_context_bytes:
            raise AgentOSProviderError(
                f"AgentOS eval context requires {context_bytes} bytes but the limit "
                f"is {max_context_bytes}"
            )
        payload = client.chat_json(
            encoded_request,
            timeout_ms,
        )
    except AgentOSProviderError:
        raise
    except Exception as error:  # noqa: BLE001
        raise AgentOSProviderError(_native_error_message(error)) from error
    generation_time_seconds = time.monotonic() - started_at

    response = _decode_object(payload, "AgentOS model response")
    if response.get("protocol_version") != CHAT_PROTOCOL_VERSION:
        raise AgentOSProviderError(
            "AgentOS model response uses an unsupported protocol version"
        )
    result = _eval_result(response, {str(tool["name"]) for tool in tool_payload})
    return _assistant_message(
        result,
        generation_time_seconds=generation_time_seconds,
    )


@cache
def _native_client() -> Any:
    from agentos_runtime._agentos_native import NativeInferenceClient

    return NativeInferenceClient(os.environ.get("TAU2_AGENTOS_CONFIG"))


def _decode_object(payload: Any, description: str) -> dict[str, Any]:
    try:
        value = json.loads(payload)
    except (json.JSONDecodeError, TypeError, UnicodeDecodeError) as error:
        raise AgentOSProviderError(f"{description} returned invalid JSON") from error
    if not isinstance(value, dict):
        raise AgentOSProviderError(f"{description} returned a non-object JSON value")
    return value


def _positive_int(value: Any, description: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise AgentOSProviderError(f"{description} is invalid")
    return value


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


def _validate_conversation(
    messages: list[dict[str, Any]], tools: list[dict[str, Any]]
) -> None:
    if not messages:
        raise AgentOSProviderError("AgentOS eval conversation must not be empty")
    tool_names = {str(tool["name"]) for tool in tools}
    if len(tool_names) != len(tools):
        raise AgentOSProviderError("AgentOS eval tool names must be unique")
    pending_calls: set[str] = set()
    used_calls: set[str] = set()
    for message in messages:
        role = message["role"]
        if role == "user":
            if pending_calls or not str(message.get("content", "")).strip():
                raise AgentOSProviderError("AgentOS eval conversation is invalid")
            continue
        if role == "assistant":
            calls = message.get("tool_calls", [])
            content = str(message.get("content", "")).strip()
            if pending_calls or bool(content) == bool(calls):
                raise AgentOSProviderError("AgentOS eval conversation is invalid")
            for call in calls:
                call_id = str(call.get("call_id", ""))
                name = str(call.get("name", ""))
                if (
                    not call_id
                    or call_id in used_calls
                    or name not in tool_names
                    or not isinstance(call.get("arguments"), dict)
                ):
                    raise AgentOSProviderError("AgentOS eval conversation is invalid")
                used_calls.add(call_id)
                pending_calls.add(call_id)
            continue
        if role == "tool":
            call_id = str(message.get("tool_call_id", ""))
            if call_id not in pending_calls:
                raise AgentOSProviderError("AgentOS eval conversation is invalid")
            pending_calls.remove(call_id)
            continue
        raise AgentOSProviderError("AgentOS eval conversation is invalid")
    if pending_calls:
        raise AgentOSProviderError("AgentOS eval conversation is incomplete")


def _eval_result(response: dict[str, Any], declared_tools: set[str]) -> dict[str, Any]:
    stop_reason = response.get("stop_reason")
    if stop_reason == "error":
        raise AgentOSProviderError("AgentOS model stopped before completing the turn")
    raw_calls = response.get("tool_calls", [])
    if not isinstance(raw_calls, list):
        raise AgentOSProviderError("AgentOS model returned invalid tool calls")
    if raw_calls:
        if stop_reason == "max_tokens":
            raise AgentOSProviderError("AgentOS model tool calls were truncated")
        calls = [_validated_tool_call(call, declared_tools) for call in raw_calls]
        identifiers = [str(call["call_id"]) for call in calls]
        if len(set(identifiers)) != len(identifiers):
            raise AgentOSProviderError("AgentOS model returned duplicate tool call IDs")
        output: dict[str, Any] = {"type": "tool_calls", "tool_calls": calls}
    else:
        if stop_reason == "tool_calls":
            raise AgentOSProviderError("AgentOS model omitted its requested tool calls")
        from agentos_runtime.context import visible_model_content

        content = visible_model_content(str(response.get("content", "")))
        if not content:
            raise AgentOSProviderError("AgentOS model returned an empty message")
        output = {"type": "message", "content": content}
    return {
        "protocol_version": TAU_RESULT_VERSION,
        "output": output,
        "stop_reason": stop_reason,
        "usage": response.get("usage"),
    }


def _validated_tool_call(raw_call: Any, declared_tools: set[str]) -> dict[str, Any]:
    if not isinstance(raw_call, dict):
        raise AgentOSProviderError("AgentOS model returned an invalid tool call")
    call_id = raw_call.get("call_id")
    name = raw_call.get("name")
    arguments = raw_call.get("arguments")
    if (
        not isinstance(call_id, str)
        or not call_id
        or not isinstance(name, str)
        or name not in declared_tools
        or not isinstance(arguments, dict)
    ):
        raise AgentOSProviderError("AgentOS model returned an invalid tool call")
    return {"call_id": call_id, "name": name, "arguments": arguments}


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
