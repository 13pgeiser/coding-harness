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
    _RETRY_HINT,
    COMPACTION_MAX_ATTEMPTS,
    REJECTED_SUMMARY_PREVIEW_CHARS,
    _content_text,
    build_compaction_request,
    build_summary_message,
    compaction_timeout,
    fit_compaction_request,
    needs_compaction,
    previous_summary_from,
    sanitize_summary_text,
    split_for_compaction,
    summary_validation_error,
)
from .config import DEFAULT_REASONING_EFFORT, DEFAULT_STEP_TIMEOUT
from .dispatch import execute_tool
from .guard import LoopDetection, LoopGuard, format_detection, prune_messages
from .requests import _fetch_step, _is_context_length_error
from .timeouts import StepTimeoutError, run_with_timeout
from .tokens import truncate_tool_output
from .ui_panels import (
    compaction_panel,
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


def _sanitize_assistant_message(message: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of an assistant message safe to send back to the proxy.

    A streamed tool call whose ``arguments`` are not valid JSON
    (truncated mid-stream, or leaked chat-template text) is
    rewritten to the error string the harness will report for it,
    so the history never carries an assistant message the proxy
    will reject with ``400: … tool_calls[0].function.arguments is
    not JSON`` on the *next* request. Valid calls (and calls with
    no arguments at all) pass through unchanged. The copy is
    shallow-copied per tool call; the original message dict (and
    any session copy already made from it) is left untouched.
    """
    tool_calls = message.get("tool_calls")
    if not isinstance(tool_calls, list):
        return message
    sanitised_calls: list[Any] = []
    changed = False
    for call in tool_calls:
        if not isinstance(call, dict):
            sanitised_calls.append(call)
            continue
        function = call.get("function")
        if not isinstance(function, dict):
            sanitised_calls.append(call)
            continue
        arguments = function.get("arguments")
        if isinstance(arguments, str) and arguments.strip():
            try:
                json.loads(arguments)
            except ValueError:
                changed = True
                sanitised_calls.append(
                    {
                        **call,
                        "function": {
                            **function,
                            "arguments": json.dumps(
                                {"_invalid_arguments": arguments[:200]},
                            ),
                        },
                    },
                )
                continue
        sanitised_calls.append(call)
    if not changed:
        return message
    return {**message, "tool_calls": sanitised_calls}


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
) -> None:
    """Append one tool result to the history and the session log."""
    _append_message(
        messages,
        session,
        {
            "role": "tool",
            "tool_call_id": call.id,
            "content": result,
        },
    )


def _observe_guard_result(  # noqa: PLR0913, PLR0917
    console: Console,
    guard: LoopGuard,
    func_name: str,
    func_args: dict[str, Any],
    result: str,
    messages: list[ChatCompletionMessageParam],
    session: SessionStore | None,
) -> None:
    """Observe one tool result with the guard, pruning on detection.

    On an error/oscillation detection the intervention is shown and
    fed back, repetitive tool results are pruned from the live
    history, and the session log is rewritten from the pruned
    history so it cannot resurrect the pruned-away results.
    """
    detection = guard.observe_result(func_name, func_args, result)
    if detection is None:
        return
    _guard_block_result(console, detection, messages, session)
    prune_messages(cast("list[dict[str, Any]]", messages), keep=1)
    if session is not None:
        session.sync_pruned(cast("list[dict[str, Any]]", messages))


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
            # The raw arguments are echoed back so the model can see
            # what went wrong, but they are capped like any other
            # tool result: a 155k-character truncated write_file
            # body must not flood the history a second time (the
            # assistant message already carries it, sanitised).
            result = truncate_tool_output(
                f"Error executing {func_name}: invalid tool-call arguments: "
                f"{call.arguments!r} is not a JSON object. Send the "
                "arguments as a JSON object."
            )
            render_tool_result(console, func_name, {}, result)
            _record_tool_result(messages, session, call, result)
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
        _record_tool_result(messages, session, call, result)
        if guard is not None:
            _observe_guard_result(
                console, guard, func_name, func_args, result, messages, session
            )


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
    sleep: Callable[[float], None],
    last_failed_at: int | None = None,
    step: int = 0,
    force: bool = False,
) -> int | None:
    """Compact the history when the proxy-reported usage is near the limit.

    A no-op unless :func:`needs_compaction` triggers (or ``force`` is
    set, after a 400 rejecting the request as over-long) and there is
    a middle slice to summarise. The summary is requested statelessly
    (no tools, long timeout) from the **live** middle slice — never
    from the session log, which may hold guard-pruned tool results
    the model no longer sees — and fitted into ``context_limit``
    before sending. On success the middle slice is replaced by a
    single summary message, the session file is rewritten from the
    new history (protected prefix + summary + recent messages), and
    the original prompt plus the summary are shown in a blue panel.

    A failed (or un-fittable, or non-conforming) summarisation
    leaves the history untouched and backs off: the return value
    records the step of the failure and the next attempt is
    deferred until ``step`` advances by at least one, so a
    persistent failure cannot hammer the proxy every step. The
    step of the last failure (or ``None``) is returned so the
    caller can track it across steps. A forced attempt ignores
    that back-off (the alternative is a fatal 400) but still
    records the failure, so a repeat rejection in the same step
    does not retry compaction in a loop.
    """
    if not force and last_failed_at is not None and step - last_failed_at < 1:
        return last_failed_at
    if not force and not needs_compaction(
        context_used=context_used, context_limit=context_limit
    ):
        return last_failed_at
    middle, recent = split_for_compaction(messages)
    if not middle:
        # Forced (post-400) there is nothing to summarise: report a
        # failure, not success, so the caller raises instead of
        # retrying an unchanged history forever.
        return step if force else last_failed_at
    summary = _request_summary(
        console,
        client,
        model,
        middle,
        step_timeout=step_timeout,
        context_limit=context_limit,
        sleep=sleep,
    )
    if summary is None:
        return step
    prefix_len = len(messages) - len(middle) - len(recent)
    summary_message = build_summary_message(summary)
    messages[prefix_len : prefix_len + len(middle)] = [
        cast("ChatCompletionMessageParam", summary_message),
    ]
    if session is not None:
        # Restart from the compacted history: clear the log and feed
        # it the protected prefix, the summary and the recent slice.
        session.rewrite(cast("list[dict[str, Any]]", messages))
        session.record_compaction(summary, compacted_count=len(middle))
    original_prompt = (
        _content_text(messages[1].get("content")) if len(messages) > 1 else ""
    )
    console.print(
        compaction_panel(
            "Original prompt:\n\n"
            + (original_prompt or "(no prompt)")
            + "\n\nCompaction summary:\n\n"
            + summary
            + f"\n\nCompacted {len(middle)} message(s) "
            f"({context_used} of {context_limit} tokens used).",
            title="Context compacted",
        ),
    )
    return None


def _request_summary_once(  # noqa: PLR0913
    console: Console,
    client: _ChatClient,
    model: str,
    request: list[ChatCompletionMessageParam],
    *,
    step_timeout: float | None,
    sleep: Callable[[float], None],
) -> str | None:
    """Send one fitted compaction ``request``; ``None`` on transport failure.

    Transport failures are shown as a warning panel (the retry in
    :func:`_request_summary` only covers non-conforming replies).
    """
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
        return None
    return content


def _request_summary(  # noqa: PLR0913
    console: Console,
    client: _ChatClient,
    model: str,
    middle: list[ChatCompletionMessageParam],
    *,
    step_timeout: float | None,
    context_limit: int | None,
    sleep: Callable[[float], None],
    max_attempts: int = COMPACTION_MAX_ATTEMPTS,
) -> str | None:
    """Request a summary of ``middle``; ``None`` on any failure.

    The request is built from the live middle slice (merging the
    previous summary from the live history) and fitted into
    ``context_limit`` before sending; an un-fittable request is
    never sent. Failures are shown as a warning panel.

    A non-conforming reply (not the required five-section markdown:
    a one-line narration, a leaked chat-template turn, a truncated
    section) must never replace the compacted history. The captured
    failure was stochastic — the same input failed twice, then
    succeeded one step later — so the request is retried once with
    the specific validation error appended as a user message,
    rather than abandoning the history at 80%+ of the limit. Only
    after every attempt fails is the history left untouched (with
    the reason and a preview of the rejected reply shown, so the
    next failure is diagnosable from the log).
    """
    request = fit_compaction_request(
        build_compaction_request(
            middle, previous_summary=previous_summary_from(middle)
        ),
        context_limit=context_limit,
    )
    if request is None:
        console.print(
            warning_panel(
                "Context compaction could not fit the summarisation "
                "request into the context limit; continuing with the "
                "full history.",
                title="Compaction failed",
            ),
        )
        return None
    last_error: str | None = None
    last_content = ""
    for attempt in range(max(1, max_attempts)):
        content = _request_summary_once(
            console,
            client,
            model,
            request,
            step_timeout=step_timeout,
            sleep=sleep,
        )
        if content is None:
            return None
        last_content = content
        summary = sanitize_summary_text(content.strip())
        error = summary_validation_error(summary)
        if error is None:
            return summary
        last_error = error
        if attempt + 1 < max_attempts:
            # Re-ask with the specific defect named; the fitted
            # request is unchanged apart from the appended hint.
            request = [
                *request,
                cast(
                    "ChatCompletionMessageParam",
                    {"role": "user", "content": _RETRY_HINT.format(error=error)},
                ),
            ]
    console.print(
        warning_panel(
            f"Context compaction returned a non-conforming summary "
            f"({last_error}); continuing with the full history.\n\n"
            f"Rejected reply (first {REJECTED_SUMMARY_PREVIEW_CHARS} "
            f"characters):\n{last_content.strip()[:REJECTED_SUMMARY_PREVIEW_CHARS]}",
            title="Compaction failed",
        ),
    )
    return None


# The agent loop
def run_agent(  # noqa: C901, PLR0912, PLR0913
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
    goal and the most recent messages verbatim. If the proxy instead
    rejects a request with a 400 saying it exceeds the context
    length — the reported usage lags the last tool result, so one
    oversized result can jump the history past the limit in a single
    step — the history is compacted once and the step retried; a
    second rejection, or a failed compaction, ends the run instead
    of crashing on the unhandled exception. When ``session`` is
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
    step = 0
    last_compaction_failed_at: int | None = None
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
        except Exception as exc:
            if not _is_context_length_error(exc):
                raise
            # The proxy rejected the history as over-long. The last
            # reported usage predates the tool results just appended,
            # so the 80% / 24000-token check cannot have fired yet.
            # Compact once (ignoring the failure back-off: the
            # alternative is a crash) and retry this step; a second
            # rejection, or a failed compaction, is fatal.
            if context_limit is None:
                raise
            console.print(
                warning_panel(
                    f"Model request exceeded the context length "
                    f"({exc}); compacting and retrying this step.",
                    title="Context limit exceeded",
                ),
            )
            if (
                _maybe_compact(
                    console,
                    client,
                    model,
                    messages,
                    session,
                    step_timeout=step_timeout,
                    context_limit=context_limit,
                    context_used=context_used,
                    sleep=sleep,
                    last_failed_at=last_compaction_failed_at,
                    step=step,
                    force=True,
                )
                is not None
            ):
                # Compaction failed (or had no middle slice): the
                # history is unchanged, so a retry would 400 again.
                raise
            step -= 1  # retry this step rather than counting it twice
            continue
        if usage is not None:
            context_used = usage
        _append_message(
            messages,
            session,
            _sanitize_assistant_message(cast("dict[str, Any]", assistant_message)),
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
        )
        last_compaction_failed_at = _maybe_compact(
            console,
            client,
            model,
            messages,
            session,
            step_timeout=step_timeout,
            context_limit=context_limit,
            context_used=context_used,
            sleep=sleep,
            last_failed_at=last_compaction_failed_at,
            step=step,
        )
