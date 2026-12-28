"""Minimal coding harness: an agent loop over an OpenAI-compatible API."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast

from openai import (
    APIConnectionError,
    APIStatusError,
    OpenAI,
    OpenAIError,
)

from .guard import LoopDetection, LoopGuard, format_detection, prune_messages
from .tool import SHELL_TIMEOUT_SECONDS, execute_tool, tool_names, tools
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
    from collections.abc import Callable, Iterable

    from openai.types.chat import (
        ChatCompletionAssistantMessageParam,
        ChatCompletionMessageParam,
        ChatCompletionToolUnionParam,
    )
    from rich.console import Console

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_STEP_TIMEOUT",
    "MAX_TOOL_LINES",
    "RETRY_DELAYS",
    "LoopDetection",
    "LoopGuard",
    "StepTimeoutError",
    "execute_tool",
    "main",
    "parse_args",
    "resolve_context_limit",
    "resolve_model",
    "run_agent",
    "run_with_timeout",
    "tool_names",
    "tools",
]

DEFAULT_BASE_URL = "http://localhost:9931/v1"
#: Default cap (seconds) on one agent step: the model request (plus
#: stream consumption) or the tool execution. A step exceeding it is
#: abandoned and reported instead of hanging the run forever.
DEFAULT_STEP_TIMEOUT = 1800.0
#: Back-off delays (seconds) between retries of a transient model
#: request failure: the first retry waits 5s, then 15s, 60s, 240s.
RETRY_DELAYS = (5.0, 15.0, 60.0, 240.0)


class StepTimeoutError(TimeoutError):
    """A step exceeded the step timeout and was cancelled."""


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


def run_with_timeout(
    func: Callable[..., Any],
    args: tuple[Any, ...] = (),
    kwargs: dict[str, Any] | None = None,
    *,
    timeout: float | None,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:  # noqa: ANN401
    """Run ``func`` on a daemon thread, raising :class:`StepTimeoutError`.

    The call is abandoned if it does not finish within ``timeout``
    seconds.

    A Python thread cannot be killed, so on timeout the caller stops
    waiting and the abandoned thread runs to completion in the
    background (it is a daemon, so it never blocks exit). This bounds
    the *wait* for a step; it does not interrupt the underlying work —
    for ``run_shell`` the process-group SIGKILL does that instead.
    A ``timeout`` of ``None`` or ``0`` disables the deadline.
    ``sleep`` is injectable for tests. Results and exceptions are
    propagated unchanged.
    """
    if not timeout or timeout <= 0:
        return func(*args, **(kwargs or {}))
    outcome: dict[str, Any] = {}
    errors: list[BaseException] = []

    def _target() -> None:
        try:
            outcome["result"] = func(*args, **(kwargs or {}))
        except BaseException as exc:  # noqa: BLE001 -- re-raised by the caller
            errors.append(exc)

    worker = threading.Thread(target=_target, daemon=True)
    worker.start()
    deadline = time.monotonic() + timeout
    while worker.is_alive():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        sleep(min(0.05, remaining))
    if worker.is_alive():
        raise StepTimeoutError(
            f"step exceeded the {timeout:g}s step timeout and was cancelled",
        )
    if errors:
        raise errors[0]
    return outcome.get("result")


def _execute_tool_calls(  # noqa: PLR0913
    console: Console,
    step: int,
    tool_calls: list[_ToolCall],
    messages: list[ChatCompletionMessageParam],
    guard: LoopGuard | None = None,
    *,
    step_timeout: float | None = None,
    sleep: Callable[[float], None] = time.sleep,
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

    With ``step_timeout``, each execution is bounded: a tool that
    overruns is reported as a step timeout (and fed back to the model)
    instead of hanging the run.
    """
    for call in tool_calls:
        if call.type != "function":
            continue
        func_name = call.name or ""
        try:
            func_args = json.loads(call.arguments)
        except (TypeError, ValueError):
            func_args = None
        if not isinstance(func_args, dict):
            result = (
                f"Error executing {func_name}: invalid tool-call arguments: "
                f"{call.arguments!r} is not a JSON object. Send the "
                "arguments as a JSON object."
            )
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
        try:
            with elapsed_spinner(console, f"Running {func_name}…"):
                result = run_with_timeout(
                    execute_tool,
                    (func_name, func_args),
                    timeout=step_timeout,
                    sleep=sleep,
                )
        except StepTimeoutError as exc:
            result = f"Error executing {func_name}: {exc}"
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


def _is_transient_error(exc: Exception) -> bool:
    """Return ``True`` for request failures worth retrying.

    Connection errors/timeouts and server-side (5xx) or rate-limit
    (429) status errors are transient; client errors (4xx other than
    429) and non-API exceptions are not. A non-429 ``APIStatusError``
    is distinguished from 429/5xx by its status code; an
    ``APIStatusError`` without a usable code is treated as transient.
    """
    if isinstance(exc, APIConnectionError):
        return True
    if isinstance(exc, APIStatusError):
        status = getattr(exc, "status_code", None)
        if status is None:
            return True
        return status == 429 or (isinstance(status, int) and status >= 500)  # noqa: PLR2004
    return False


def _request_once(
    client: _ChatClient,
    model: str,
    messages: list[ChatCompletionMessageParam],
    *,
    streaming: bool,
) -> Any:  # noqa: ANN401
    """Issue one request, streaming or not."""
    if streaming:
        return client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools,
            stream=True,
            stream_options={"include_usage": True},
        )
    return client.chat.completions.create(
        model=model,
        messages=messages,
        tools=tools,
        stream=False,
    )


def _request_response(  # noqa: PLR0913
    client: _ChatClient,
    model: str,
    messages: list[ChatCompletionMessageParam],
    *,
    console: Console | None = None,
    sleep: Callable[[float], None] = time.sleep,
    retry_delays: tuple[float, ...] = RETRY_DELAYS,
) -> Any:  # noqa: ANN401
    """Request one response, preferring a stream with usage.

    Falls back to a non-streaming request when the proxy rejects
    streaming; a proxy that returns a single completion for a
    streaming request is handled by the caller.

    Transient failures (connection errors, timeouts, 429/5xx status
    errors) are retried with ``retry_delays`` back-off between
    attempts (5s, 15s, 60s, 240s by default), re-trying the streaming
    request first and only falling back to non-streaming when the
    proxy rejects streaming outright (a non-API exception). The last
    error is re-raised once the delays are exhausted. The caller owns
    the elapsed spinner: a streaming ``create`` only returns once the
    response headers arrive, so the wait must be timed until the
    returned stream has been consumed, not just until ``create``
    returns.
    """
    last_error: Exception | None = None
    attempt = 0
    while True:
        try:
            return _request_once(client, model, messages, streaming=True)
        except Exception as exc:  # noqa: PERF203 -- classify before retrying
            if isinstance(exc, OpenAIError):
                # API errors: transient ones are retried as-is, permanent
                # ones (e.g. 4xx) fail immediately without a fallback.
                if _is_transient_error(exc):
                    last_error = exc
                else:
                    raise
            else:
                # Streaming rejected outright (a non-API error, e.g. the
                # proxy not accepting ``stream``): fall back once to a
                # non-streaming request; a transient failure there is
                # retried the same way.
                try:
                    return _request_once(client, model, messages, streaming=False)
                except Exception as fallback_exc:
                    if isinstance(fallback_exc, OpenAIError) and _is_transient_error(
                        fallback_exc,
                    ):
                        last_error = fallback_exc
                    else:
                        raise
            if attempt >= len(retry_delays):
                break
            delay = retry_delays[attempt]
            if console is not None:
                console.print(
                    f"Model request failed ({exc}); retrying in {delay:g}s "
                    f"(attempt {attempt + 2} of {len(retry_delays) + 1})…",
                )
            sleep(delay)
            attempt += 1
    if last_error is not None:
        raise last_error
    raise RuntimeError("Model request failed without an error.")  # pragma: no cover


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


def _fetch_step(  # noqa: PLR0913
    console: Console,
    client: _ChatClient,
    model: str,
    messages: list[ChatCompletionMessageParam],
    *,
    step_timeout: float | None,
    sleep: Callable[[float], None],
) -> tuple[str, list[_ToolCall], Any, int | None]:
    """Fetch and parse one model response within the step timeout.

    The request runs under :func:`run_with_timeout`; if the returned
    stream stalls, stream consumption is checked against the same
    deadline (:func:`_consume_stream` raises :class:`StepTimeoutError`
    once it passes). A :class:`StepTimeoutError` propagates to
    :func:`run_agent`, which reports it and ends the run. Transient
    request failures are retried inside :func:`_request_response`.
    """
    response_or_stream = run_with_timeout(
        _request_response,
        (client, model, messages),
        {"console": console, "sleep": sleep},
        timeout=step_timeout,
        sleep=sleep,
    )
    if hasattr(response_or_stream, "choices"):
        return _handle_completion(console, response_or_stream)
    deadline = (
        None
        if not step_timeout or step_timeout <= 0
        else time.monotonic() + step_timeout
    )
    return _consume_stream(console, response_or_stream, deadline=deadline)


# The agent loop
def run_agent(  # noqa: PLR0913
    client: _ChatClient,
    model: str,
    task: str,
    *,
    step_timeout: float | None = DEFAULT_STEP_TIMEOUT,
    console: Console | None = None,
    context_limit: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Run the agent loop until the model stops calling tools.

    Each model response that requests tool calls is executed locally
    and the results are fed back into the conversation. The loop is
    unbounded: it ends when a response has no tool calls (only
    function tool calls are registered; other tool-call types are
    skipped). Protection against a stuck run comes from the step
    timeout (each model request/stream consumption and each tool
    execution is cancelled after ``step_timeout`` seconds) and from
    the loop guard, not from a step cap.

    Responses are requested as a stream so reasoning and content
    appear live; a proxy that rejects streaming (or returns a single
    completion) falls back to a non-streaming request. Transient
    request failures are retried with back-off. Step headers show the
    last reported context usage against ``context_limit``.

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
    step = 0
    while True:
        step += 1
        console.print(format_step_header(step, context_used, context_limit))
        try:
            with elapsed_spinner(console, "Waiting for the model…"):
                content, tool_calls, assistant_message, usage = _fetch_step(
                    console,
                    client,
                    model,
                    messages,
                    step_timeout=step_timeout,
                    sleep=sleep,
                )
        except StepTimeoutError as exc:
            console.print(f"[Stopped]: {exc}")
            return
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

        _execute_tool_calls(
            console,
            step,
            tool_calls,
            messages,
            guard=guard,
            step_timeout=step_timeout,
            sleep=sleep,
        )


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
    parser.add_argument(
        "--step-timeout",
        "--step_timeout",
        dest="step_timeout",
        type=float,
        default=DEFAULT_STEP_TIMEOUT,
        help="Seconds allowed for one agent step (model request plus stream "
        f"consumption, or one tool execution) before it is cancelled "
        f"(default: {DEFAULT_STEP_TIMEOUT:g}). 0 disables the timeout.",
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
    prompt += (
        f"run_shell commands time out after {SHELL_TIMEOUT_SECONDS}s and are "
        "killed (whole process group, SIGKILL); partial output and the exit "
        "code are still reported, so keep commands bounded and prefer "
        "non-interactive, terminating commands.\n"
    )
    prompt += "Read AGENTS.md if it exists.\n"
    prompt += "Implement TASK.md if it exists.\n"
    console.print(prompt)
    run_agent(
        cast("_ChatClient", client),
        model,
        prompt,
        step_timeout=args.step_timeout,
        console=console,
        context_limit=context_limit,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
