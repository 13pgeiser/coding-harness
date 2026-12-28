"""The agent loop: fetch a response, run its tool calls, repeat.

Each step is bounded by the step timeout (model request plus stream
consumption, or one tool execution); the loop guard referees every
tool call, and history is compacted when proxy-reported usage nears
the context limit. The loop is unbounded — it ends when a response
has no tool calls.
"""

from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING, Any, cast

from .compaction import (
    build_compaction_request,
    build_summary_message,
    compaction_timeout,
    needs_compaction,
    split_for_compaction,
    tool_result_tokens,
)
from .config import DEFAULT_REASONING_EFFORT, DEFAULT_STEP_TIMEOUT
from .dispatch import execute_tool
from .guard import LoopDetection, LoopGuard, format_detection, prune_messages
from .requests import _fetch_step
from .timeouts import StepTimeoutError, run_with_timeout
from .ui_panels import (
    format_step_header,
    guard_panel,
    make_console,
    message_panel,
    warning_panel,
)
from .ui_reasoning import elapsed_spinner
from .ui_render import render_tool_call, render_tool_result

if TYPE_CHECKING:
    from collections.abc import Callable

    from openai.types.chat import ChatCompletionMessageParam
    from rich.console import Console

    from .client import _ChatClient
    from .session import SessionStore
    from .streaming import _ToolCall

__all__ = ["run_agent"]


def _append_message(
    messages: list[ChatCompletionMessageParam],
    session: SessionStore | None,
    message: dict[str, Any],
) -> None:
    """Append ``message`` to the history and record it in the session log."""
    messages.append(cast("ChatCompletionMessageParam", message))
    if session is not None:
        session.record_message(message)


def _guard_block_result(
    console: Console,
    detection: LoopDetection,
    messages: list[ChatCompletionMessageParam],
    session: SessionStore | None = None,
) -> None:
    """Show a guard intervention in red and feed it back as a system message.

    The blocked tool call is not executed. The intervention is shown
    to the user in a red panel and appended to the conversation as a
    ``system`` message, so the model sees the referee's verdict and
    can pick a different approach.
    """
    console.print(guard_panel(format_detection(detection)))
    _append_message(
        messages,
        session,
        {
            "role": "system",
            "content": (
                "LOOP DETECTED — intervention: "
                + format_detection(detection)
                + " Do not repeat the blocked action."
            ),
        },
    )


def _record_tool_result(
    messages: list[ChatCompletionMessageParam],
    session: SessionStore | None,
    call: _ToolCall,
    result: str,
    pending_tool_tokens: list[int] | None,
) -> None:
    """Append one tool result and track its token estimate."""
    _append_message(
        messages,
        session,
        {
            "role": "tool",
            "tool_call_id": call.id,
            "content": result,
        },
    )
    if pending_tool_tokens is not None:
        pending_tool_tokens.append(tool_result_tokens(result))


def _execute_tool_calls(  # noqa: PLR0913
    console: Console,
    step: int,
    tool_calls: list[_ToolCall],
    messages: list[ChatCompletionMessageParam],
    guard: LoopGuard | None = None,
    *,
    step_timeout: float | None = None,
    sleep: Callable[[float], None] = time.sleep,
    session: SessionStore | None = None,
    pending_tool_tokens: list[int] | None = None,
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
            _record_tool_result(messages, session, call, result, pending_tool_tokens)
            continue
        if guard is not None:
            detection = guard.check(func_name, func_args)
            if detection is not None:
                _guard_block_result(console, detection, messages, session)
                continue
            guard.note_mutation(func_name, func_args)
        render_tool_call(console, func_name, func_args, step=step)
        try:
            with elapsed_spinner(console, f"Running {func_name}…", total=step_timeout):
                result = run_with_timeout(
                    execute_tool,
                    (func_name, func_args),
                    timeout=step_timeout,
                    sleep=sleep,
                )
        except StepTimeoutError as exc:
            result = f"Error executing {func_name}: {exc}"
        render_tool_result(console, func_name, func_args, result)
        _record_tool_result(messages, session, call, result, pending_tool_tokens)
        if guard is not None:
            detection = guard.observe_result(func_name, func_args, result)
            if detection is not None:
                _guard_block_result(console, detection, messages, session)
                prune_messages(cast("list[dict[str, Any]]", messages), keep=1)


def _maybe_compact(  # noqa: PLR0913
    console: Console,
    client: _ChatClient,
    model: str,
    messages: list[ChatCompletionMessageParam],
    session: SessionStore | None,
    *,
    step_timeout: float | None,
    context_limit: int | None,
    context_used: int | None,
    pending_tool_tokens: list[int],
    sleep: Callable[[float], None],
) -> None:
    """Compact the history when the proxy-reported usage is near the limit.

    A no-op unless :func:`needs_compaction` triggers and there is a
    middle slice to summarise. The summary is requested statelessly
    (no tools, long timeout) from the session events since the last
    compaction; on success the middle slice is replaced by a single
    summary message, the compaction is recorded in the session log,
    and the pending tool-output estimate is cleared. A failed
    summarisation leaves the history untouched (the next step simply
    retries the check) and is shown as a warning panel.
    """
    if not needs_compaction(
        context_used=context_used,
        context_limit=context_limit,
        pending_tool_tokens=sum(pending_tool_tokens),
    ):
        return
    middle, recent = split_for_compaction(messages)
    if not middle:
        return
    previous_summary: str | None = None
    since_compaction: int | None = None
    if session is not None:
        since_compaction = session.last_compaction_index()
        events = session.events
        for event in reversed(events):
            if event.get("type") == "compaction":
                payload = event.get("payload")
                previous_summary = (
                    payload.get("summary")
                    if isinstance(payload, dict)
                    and isinstance(payload.get("summary"), str)
                    else None
                )
                break
    else:
        events = []
    request = build_compaction_request(
        events,
        previous_summary=previous_summary,
        since_compaction=since_compaction,
    )
    try:
        with elapsed_spinner(
            console, "Compacting context…", total=compaction_timeout(step_timeout)
        ):
            content, _tool_calls, _assistant_message, _usage = _fetch_step(
                console,
                client,
                model,
                request,
                step_timeout=compaction_timeout(step_timeout),
                sleep=sleep,
                request_tools=None,
                request_timeout=compaction_timeout(step_timeout),
            )
    except Exception as exc:  # noqa: BLE001 -- compaction must never stop the run
        console.print(
            warning_panel(
                f"Context compaction failed ({exc}); continuing with the full history.",
                title="Compaction failed",
            ),
        )
        return
    summary = content.strip()
    if not summary:
        return
    prefix_len = len(messages) - len(middle) - len(recent)
    summary_message = build_summary_message(summary)
    messages[prefix_len : prefix_len + len(middle)] = [
        cast("ChatCompletionMessageParam", summary_message),
    ]
    if session is not None:
        session.record_message(summary_message)
        session.record_compaction(summary, compacted_count=len(middle))
    pending_tool_tokens.clear()
    console.print(
        warning_panel(
            f"Compacted {len(middle)} message(s) into a summary "
            f"({context_used} of {context_limit} tokens used).",
            title="Context compacted",
        ),
    )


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
    session: SessionStore | None = None,
    initial_messages: list[ChatCompletionMessageParam] | None = None,
    resume: bool = False,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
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
    last reported context usage against ``context_limit``. Every
    agent request carries ``reasoning_effort`` (``--reasoning-effort``,
    default ``"high"``); the compaction summary request does not.

    A :class:`~coding_harness.guard.LoopGuard` referees every tool
    call: repeated almost-identical actions are blocked, state
    oscillations and repeated error signatures are detected, and each
    intervention is shown in a red panel and fed back to the model as
    a system message.

    When the proxy-reported usage reaches 80% of ``context_limit``
    (or fewer than 24000 tokens remain), the middle of the history
    is summarised by a separate stateless completion and replaced by
    a single summary message, keeping the system prompt, the initial
    goal and the most recent messages verbatim. When ``session`` is
    given, every exchange is recorded in its event log; with
    ``resume`` the loop continues from ``initial_messages`` instead
    of a fresh history.
    """
    if console is None:
        console = make_console()
    guard = LoopGuard()
    if resume and initial_messages:
        messages: list[ChatCompletionMessageParam] = list(initial_messages)
    else:
        messages = [
            cast("ChatCompletionMessageParam", {"role": "system", "content": ""}),
            cast("ChatCompletionMessageParam", {"role": "user", "content": task}),
        ]
        if session is not None:
            for message in messages:
                session.record_message(cast("dict[str, Any]", message))
    context_used: int | None = None
    pending_tool_tokens: list[int] = []
    step = 0
    while True:
        step += 1
        console.print(format_step_header(step, context_used, context_limit))
        try:
            with elapsed_spinner(console, "Waiting for the model…", total=step_timeout):
                content, tool_calls, assistant_message, usage = _fetch_step(
                    console,
                    client,
                    model,
                    messages,
                    step_timeout=step_timeout,
                    sleep=sleep,
                    reasoning_effort=reasoning_effort,
                )
        except StepTimeoutError as exc:
            console.print(f"[Stopped]: {exc}")
            return
        if usage is not None:
            context_used = usage
            pending_tool_tokens.clear()
        _append_message(
            messages,
            session,
            cast("dict[str, Any]", assistant_message),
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
            session=session,
            pending_tool_tokens=pending_tool_tokens,
        )
        _maybe_compact(
            console,
            client,
            model,
            messages,
            session,
            step_timeout=step_timeout,
            context_limit=context_limit,
            context_used=context_used,
            pending_tool_tokens=pending_tool_tokens,
            sleep=sleep,
        )
