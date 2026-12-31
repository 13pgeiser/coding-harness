"""Parsing model responses: single completions and streamed chunks."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .client import _extract_usage
from .timeouts import StepTimeoutError
from .ui_reasoning import ReasoningDisplay

if TYPE_CHECKING:
    from rich.console import Console

__all__ = [
    "_ToolCall",
    "_accumulate_tool_call",
    "_consume_stream",
    "_handle_completion",
]


@dataclass
class _ToolCall:
    """One accumulated (possibly streamed) tool call."""

    id: str | None = None
    type: str = "function"
    name: str | None = None
    arguments: str = ""


def _accumulate_tool_call(by_index: dict[int, _ToolCall], delta: object) -> None:
    """Accumulate one streamed tool-call fragment into ``by_index``.

    Fragments for the same ``index`` (a non-integer index defaults to
    ``0``) are merged: the first fragment carries the id/type, later
    fragments append function name/argument pieces.
    """
    raw_index = getattr(delta, "index", 0)
    index = (
        raw_index
        if isinstance(raw_index, int) and not isinstance(raw_index, bool)
        else 0
    )
    entry = by_index.get(index)
    if entry is None:
        entry = _ToolCall(
            id=getattr(delta, "id", None),
            type=getattr(delta, "type", None) or "function",
        )
        by_index[index] = entry
    function = getattr(delta, "function", None)
    if function is not None:
        if getattr(function, "name", None):
            entry.name = getattr(function, "name", None)
        if getattr(function, "arguments", None):
            entry.arguments += getattr(function, "arguments", "")


def _handle_completion(
    console: Console,
    response: Any,  # noqa: ANN401
) -> tuple[str, list[_ToolCall], Any, int | None]:
    """Extract content, tool calls and usage from a single completion."""
    usage = _extract_usage(response)
    msg = response.choices[0].message
    reasoning = getattr(msg, "reasoning_content", None) or getattr(
        msg,
        "reasoning",
        None,
    )
    if reasoning:
        display = ReasoningDisplay(console)
        display.append(reasoning)
        display.stop()
    content = msg.content or ""
    tool_calls: list[_ToolCall] = []
    for tool_call in msg.tool_calls or []:
        function = getattr(tool_call, "function", None)
        tool_calls.append(
            _ToolCall(
                id=getattr(tool_call, "id", None),
                type=getattr(tool_call, "type", "function"),
                name=getattr(function, "name", None) if function is not None else None,
                arguments=(
                    getattr(function, "arguments", "") if function is not None else ""
                ),
            ),
        )
    # Rebuild the message from the parsed parts rather than dumping
    # the raw SDK object: a custom tool call (no ``function``) would
    # otherwise be echoed back verbatim, and a function call with
    # missing arguments would be re-sent with ``arguments=None``.
    assistant_message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        assistant_message["tool_calls"] = [
            {
                "id": call.id,
                "type": call.type,
                "function": {
                    "name": call.name,
                    "arguments": call.arguments or "",
                },
            }
            for call in tool_calls
        ]
    return content, tool_calls, assistant_message, usage


def _consume_stream(
    console: Console,
    stream: Any,  # noqa: ANN401
    *,
    deadline: float | None = None,
) -> tuple[str, list[_ToolCall], dict[str, Any], int | None]:
    """Consume a streamed response, showing reasoning live as it arrives.

    When ``deadline`` (a ``time.monotonic()`` timestamp) is given, the
    stream is abandoned with :class:`StepTimeoutError` once it passes,
    so a stalled proxy cannot hang the step forever.
    """
    content_parts: list[str] = []
    by_index: dict[int, _ToolCall] = {}
    usage: int | None = None
    display = ReasoningDisplay(console)
    for chunk in stream:
        if deadline is not None and time.monotonic() > deadline:
            display.stop()
            raise StepTimeoutError(
                "step exceeded the step timeout and was cancelled",
            )
        chunk_usage = _extract_usage(chunk)
        if chunk_usage is not None:
            usage = chunk_usage
        if not getattr(chunk, "choices", None):
            continue
        delta = chunk.choices[0].delta
        reasoning = getattr(delta, "reasoning_content", None) or getattr(
            delta,
            "reasoning",
            None,
        )
        if reasoning:
            display.append(reasoning)
        if getattr(delta, "content", None):
            content_parts.append(delta.content)
        for delta_tool_call in getattr(delta, "tool_calls", None) or []:
            _accumulate_tool_call(by_index, delta_tool_call)
    display.stop()
    content = "".join(content_parts)
    tool_calls = [by_index[index] for index in sorted(by_index)]
    assistant_message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        assistant_message["tool_calls"] = [
            {
                "id": call.id,
                "type": call.type,
                "function": {
                    "name": call.name,
                    "arguments": call.arguments,
                },
            }
            for call in tool_calls
        ]
    return content, tool_calls, assistant_message, usage
