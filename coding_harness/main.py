"""Minimal coding harness: an agent loop over an OpenAI-compatible API."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast

from openai import OpenAI

from .guard import LoopDetection, LoopGuard, format_detection, prune_messages
from .tool import execute_tool, tool_names, tools
from .ui import (
    MAX_TOOL_LINES,
    ReasoningDisplay,
    elapsed_spinner,
    format_step_header,
    guard_panel,
    make_console,
    message_panel,
    render_tool_call,
    render_tool_result,
    warn_if_not_in_docker,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from openai.types.chat import (
        ChatCompletionAssistantMessageParam,
        ChatCompletionMessageParam,
        ChatCompletionToolUnionParam,
    )
    from rich.console import Console

__all__ = [
    "DEFAULT_BASE_URL",
    "MAX_STEPS",
    "MAX_TOOL_LINES",
    "LoopDetection",
    "LoopGuard",
    "execute_tool",
    "main",
    "parse_args",
    "resolve_context_limit",
    "resolve_model",
    "run_agent",
    "tool_names",
    "tools",
]

DEFAULT_BASE_URL = "http://localhost:9931/v1"
MAX_STEPS = 1000


class _Completions(Protocol):
    """Structural type for ``client.chat.completions`` (SDK or test fake)."""

    def create(
        self,
        *,
        model: str,
        messages: Iterable[ChatCompletionMessageParam],
        tools: Iterable[ChatCompletionToolUnionParam],
        stream: bool = False,
        stream_options: dict[str, Any] | None = None,
    ) -> Any:  # noqa: ANN401
        """Create a chat completion (or a stream of chunks)."""
        ...


class _Chat(Protocol):
    """Structural type for ``client.chat``."""

    @property
    def completions(self) -> _Completions:
        """Return the chat completions namespace."""
        ...


class _ChatClient(Protocol):
    """Structural type for a client exposing ``chat.completions.create``."""

    @property
    def chat(self) -> _Chat:
        """Return the chat namespace."""
        ...


class _Models(Protocol):
    """Structural type for ``client.models``.

    The list response is intentionally untyped (``object``): the SDK
    returns a typed object, but ``resolve_model`` also tolerates plain
    dict responses from proxies.
    """

    def list(self) -> object:
        """Return the proxy's model list response (SDK object or dict)."""
        ...


class _ModelsClient(Protocol):
    """Structural type for a client exposing ``models.list``."""

    @property
    def models(self) -> _Models:
        """Return the models namespace."""
        ...


@dataclass
class _ToolCall:
    """One accumulated (possibly streamed) tool call."""

    id: str | None = None
    type: str = "function"
    name: str | None = None
    arguments: str = ""


def _positive_int(value: object) -> int | None:
    """Return ``value`` if it is a positive integer, otherwise ``None``."""
    return (
        value
        if isinstance(value, int) and not isinstance(value, bool) and value > 0
        else None
    )


def _entry_value(entry: object, name: str) -> Any:  # noqa: ANN401
    """Return ``name`` from a dict or attribute-bearing model entry."""
    return entry.get(name) if isinstance(entry, dict) else getattr(entry, name, None)


def _usage_value(usage: object, name: str) -> int | None:
    """Return a token count from a usage object/dict, if it is an int."""
    value = _entry_value(usage, name)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _extract_usage(source: object) -> int | None:
    """Return the context size reported by a completion/chunk, if any.

    Prefers ``total_tokens`` and otherwise sums (or returns) the
    prompt/completion counts. Booleans and other non-integers are
    ignored, as are sources without a ``usage`` at all.
    """
    usage = (
        source.get("usage")
        if isinstance(source, dict)
        else getattr(source, "usage", None)
    )
    if usage is None:
        return None
    total = _usage_value(usage, "total_tokens")
    if total is not None:
        return total
    prompt = _usage_value(usage, "prompt_tokens")
    completion = _usage_value(usage, "completion_tokens")
    if prompt is not None and completion is not None:
        return prompt + completion
    return prompt if prompt is not None else completion


def _context_length_from_entry(entry: object) -> int | None:
    """Return the context limit advertised by one model entry, if any."""
    for field in (
        "context_length",
        "max_context_length",
        "max_model_len",
        "context_window",
        "n_ctx",
    ):
        value = _positive_int(_entry_value(entry, field))
        if value is not None:
            return value
    meta = _entry_value(entry, "meta")
    if meta is not None:
        for field in ("n_ctx", "n_ctx_train"):
            value = _positive_int(_entry_value(meta, field))
            if value is not None:
                return value
    return None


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


def _guard_block_result(
    console: Console,
    detection: LoopDetection,
    messages: list[ChatCompletionMessageParam],
) -> None:
    """Show a guard intervention in red and feed it back as a system message.

    The blocked tool call is not executed. The intervention is shown
    to the user in a red panel and appended to the conversation as a
    ``system`` message, so the model sees the referee's verdict and
    can pick a different approach.
    """
    console.print(guard_panel(format_detection(detection)))
    messages.append(
        cast(
            "ChatCompletionMessageParam",
            {
                "role": "system",
                "content": (
                    "LOOP DETECTED — intervention: "
                    + format_detection(detection)
                    + " Do not repeat the blocked action."
                ),
            },
        ),
    )


def _execute_tool_calls(
    console: Console,
    step: int,
    tool_calls: list[_ToolCall],
    messages: list[ChatCompletionMessageParam],
    guard: LoopGuard | None = None,
) -> None:
    """Execute function tool calls, rendering each call and result.

    Non-function tool calls are skipped. A tool call whose arguments
    are not valid JSON is fed back to the model as an error instead
    of being executed. When ``guard`` is given, each call is checked
    before it runs (a detected loop blocks it and is shown in a red
    panel) and each result is observed afterwards; an error-signature
    or oscillation detection is likewise shown and fed back as a
    system message, with repetitive tool results pruned from the
    history so the loop cannot keep polluting the context.
    """
    for call in tool_calls:
        if call.type != "function":
            continue
        func_name = call.name or ""
        try:
            func_args = json.loads(call.arguments)
        except (TypeError, ValueError):
            result = f"Error executing {func_name}: invalid tool-call arguments"
            render_tool_result(console, func_name, {}, result)
            messages.append(
                cast(
                    "ChatCompletionMessageParam",
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": result,
                    },
                ),
            )
            continue
        if guard is not None:
            detection = guard.check(func_name, func_args)
            if detection is not None:
                _guard_block_result(console, detection, messages)
                continue
            guard.note_mutation(func_name, func_args)
        render_tool_call(console, func_name, func_args, step=step)
        with elapsed_spinner(console, f"Running {func_name}…"):
            result = execute_tool(func_name, func_args)
        render_tool_result(console, func_name, func_args, result)
        messages.append(
            cast(
                "ChatCompletionMessageParam",
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": result,
                },
            ),
        )
        if guard is not None:
            detection = guard.observe_result(func_name, func_args, result)
            if detection is not None:
                _guard_block_result(console, detection, messages)
                prune_messages(cast("list[dict[str, Any]]", messages), keep=1)


def _request_response(
    client: _ChatClient,
    model: str,
    messages: list[ChatCompletionMessageParam],
) -> Any:  # noqa: ANN401
    """Request one response, preferring a stream with usage.

    Falls back to a non-streaming request when the proxy rejects
    streaming; a proxy that returns a single completion for a
    streaming request is handled by the caller.

    The caller owns the elapsed spinner: a streaming ``create`` only
    returns once the response headers arrive, so the wait must be
    timed until the returned stream has been consumed, not just
    until ``create`` returns.
    """
    try:
        return client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools,
            stream=True,
            stream_options={"include_usage": True},
        )
    except Exception:  # noqa: BLE001 -- fall back to a non-streaming request
        return client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools,
            stream=False,
        )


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
    return content, tool_calls, msg.model_dump(exclude_none=True), usage


def _consume_stream(
    console: Console,
    stream: Any,  # noqa: ANN401
) -> tuple[str, list[_ToolCall], dict[str, Any], int | None]:
    """Consume a streamed response, showing reasoning live as it arrives."""
    content_parts: list[str] = []
    by_index: dict[int, _ToolCall] = {}
    usage: int | None = None
    display = ReasoningDisplay(console)
    for chunk in stream:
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


# The agent loop
def run_agent(  # noqa: PLR0913
    client: _ChatClient,
    model: str,
    task: str,
    *,
    max_steps: int = MAX_STEPS,
    console: Console | None = None,
    context_limit: int | None = None,
) -> None:
    """Run the agent loop until the model stops calling tools.

    Each model response that requests tool calls is executed locally
    and the results are fed back into the conversation. The loop ends
    when a response has no tool calls, or after ``max_steps`` model
    calls (only function tool calls are registered; other tool-call
    types are skipped).

    Responses are requested as a stream so reasoning and content
    appear live; a proxy that rejects streaming (or returns a single
    completion) falls back to a non-streaming request. Step headers
    show the last reported context usage against ``context_limit``.

    A :class:`~coding_harness.guard.LoopGuard` referees every tool
    call: repeated almost-identical actions are blocked, state
    oscillations and repeated error signatures are detected, and each
    intervention is shown in a red panel and fed back to the model as
    a system message.
    """
    if console is None:
        console = make_console()
    guard = LoopGuard()
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": ""},
        {"role": "user", "content": task},
    ]
    context_used: int | None = None
    for step in range(1, max_steps + 1):
        console.print(format_step_header(step, context_used, context_limit))
        with elapsed_spinner(console, "Waiting for the model…"):
            response_or_stream = _request_response(client, model, messages)
            if hasattr(response_or_stream, "choices"):
                content, tool_calls, assistant_message, usage = _handle_completion(
                    console,
                    response_or_stream,
                )
            else:
                content, tool_calls, assistant_message, usage = _consume_stream(
                    console,
                    response_or_stream,
                )
        if usage is not None:
            context_used = usage
        messages.append(
            cast("ChatCompletionAssistantMessageParam", assistant_message),
        )

        # If the model didn't call a tool, it's finished and replying to the user
        if not tool_calls:
            console.print(message_panel(content or "(empty response)"))
            return

        if content:
            console.print(message_panel(content))

        _execute_tool_calls(console, step, tool_calls, messages, guard=guard)
    console.print("\n[Stopped]: Reached maximum steps.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Minimal coding harness.")
    parser.add_argument(
        "--base-url",
        "--base_url",
        dest="base_url",
        default=DEFAULT_BASE_URL,
        help=f"Base URL of the OpenAI-compatible proxy (default: {DEFAULT_BASE_URL})",
    )
    parser.add_argument(
        "--model",
        dest="model",
        default=None,
        help="Model to use. If not given, the first model provided by the "
        "proxy (via GET /models) is used.",
    )
    return parser.parse_args(argv)


def _model_id(entry: object) -> str | None:
    """Return the id of a model entry, tolerating SDK objects and dicts."""
    if isinstance(entry, dict):
        return entry.get("id")
    return getattr(entry, "id", None)


def resolve_model(client: _ModelsClient, model: str | None = None) -> str:
    """Return ``model`` if given, otherwise the first model the proxy offers.

    Raises RuntimeError if no model was given and the proxy cannot
    provide one (request failure or empty model list).
    """
    if model:
        return model
    try:
        response = client.models.list()
    except Exception as exc:  # normalize any proxy error
        raise RuntimeError(f"Failed to list models from the proxy: {exc!s}") from exc
    data = (
        response.get("data")
        if isinstance(response, dict)
        else getattr(response, "data", None)
    )
    if not data:
        raise RuntimeError("No models available from the proxy.")
    first = _model_id(data[0])
    if not first:
        raise RuntimeError("First model returned by the proxy has no id.")
    return first


def resolve_context_limit(
    client: _ModelsClient, model: str | None = None
) -> int | None:
    """Return the context limit the proxy advertises, or ``None``.

    Prefers the entry matching ``model`` (even if it advertises no
    limit); otherwise returns the first entry that advertises one.
    Any failure to list models is non-fatal and reported as ``None``.
    """
    models = getattr(client, "models", None)
    if models is None:
        return None
    try:
        response = models.list()
    except Exception:  # noqa: BLE001 -- a missing limit must not stop the harness
        return None
    data = (
        response.get("data")
        if isinstance(response, dict)
        else getattr(response, "data", None)
    )
    if not data:
        return None
    if model:
        for entry in data:
            if _model_id(entry) == model:
                return _context_length_from_entry(entry)
    for entry in data:
        limit = _context_length_from_entry(entry)
        if limit is not None:
            return limit
    return None


def main(argv: list[str] | None = None, *, console: Console | None = None) -> int:
    """Run the harness: resolve the model and start the agent loop."""
    args = parse_args(argv)
    if console is None:
        console = make_console()
    warn_if_not_in_docker(console)
    client = OpenAI(
        base_url=args.base_url,
        api_key="ignored-locally",
    )
    try:
        model = resolve_model(client, args.model)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    context_limit = resolve_context_limit(client, model)
    console.print(f"Using model: {model} (base_url: {args.base_url})")
    prompt = (
        f"You are {model}, an expert senior software engineer.\n"
        "Your goal is to provide accurate, production-ready code and "
        "concise technical guidance.\n"
        f"Current directory: {Path.cwd()}\n"
    )
    prompt += f"You can use the following tools: {', '.join(tool_names())}\n"
    prompt += "Read AGENTS.md if it exists.\n"
    prompt += "Implement TASK.md if it exists.\n"
    console.print(prompt)
    run_agent(
        cast("_ChatClient", client),
        model,
        prompt,
        console=console,
        context_limit=context_limit,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
