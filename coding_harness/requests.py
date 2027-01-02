"""Model requests: streaming with fallback, retries and step timeouts."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from openai import APIConnectionError, APIStatusError, OpenAIError

from .config import RETRY_DELAYS
from .streaming import _consume_stream, _handle_completion, _ToolCall
from .timeouts import run_with_timeout
from .tool_defs import tools

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from openai.types.chat import (
        ChatCompletionMessageParam,
        ChatCompletionToolUnionParam,
    )
    from rich.console import Console

    from .client import _ChatClient

__all__ = [
    "_fetch_step",
    "_is_context_length_error",
    "_is_transient_error",
    "_request_once",
    "_request_response",
]


def _is_context_length_error(exc: Exception) -> bool:
    """Return ``True`` for a 400 rejecting the request as over-long.

    Proxies phrase it variously (``maximum context length … the
    request (N tokens) exceeds the available context size``,
    ``context length exceeded`` …); the only common ground is a 400
    ``APIStatusError`` whose message mentions a context length. Other
    400s (bad tool-call JSON, unknown model, …) are permanent and
    must still fail immediately — re-sending a compacted history
    would not fix them.
    """
    if not isinstance(exc, APIStatusError) or exc.status_code != 400:  # noqa: PLR2004
        return False
    return "context length" in str(exc).lower()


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


def _request_once(  # noqa: PLR0913
    client: _ChatClient,
    model: str,
    messages: list[ChatCompletionMessageParam],
    *,
    streaming: bool,
    request_tools: Iterable[ChatCompletionToolUnionParam] | None = tools,
    timeout: float | None = None,
    reasoning_effort: str | None = None,
) -> Any:  # noqa: ANN401
    """Issue one request, streaming or not.

    ``request_tools`` defaults to the agent's tool list; compaction
    passes ``None`` (no tools — a stateless summary, not an agent
    step). ``timeout`` overrides the client's request timeout when
    given (compaction gets a long one; see :func:`compaction_timeout`).
    ``reasoning_effort`` is the ``reasoning_effort`` parameter sent
    with agent requests (``--reasoning-effort``); compaction passes
    ``None`` and sends no reasoning effort.
    """
    if streaming:
        return client.chat.completions.create(
            model=model,
            messages=messages,
            tools=request_tools,
            stream=True,
            stream_options={"include_usage": True},
            timeout=timeout,
            reasoning_effort=reasoning_effort,
        )
    return client.chat.completions.create(
        model=model,
        messages=messages,
        tools=request_tools,
        stream=False,
        timeout=timeout,
        reasoning_effort=reasoning_effort,
    )


def _request_response(  # noqa: PLR0913
    client: _ChatClient,
    model: str,
    messages: list[ChatCompletionMessageParam],
    *,
    console: Console | None = None,
    sleep: Callable[[float], None] = time.sleep,
    retry_delays: tuple[float, ...] = RETRY_DELAYS,
    request_tools: Iterable[ChatCompletionToolUnionParam] | None = tools,
    timeout: float | None = None,
    reasoning_effort: str | None = None,
) -> Any:  # noqa: ANN401
    """Request one response, preferring a stream with usage.

    Falls back to a non-streaming request when the proxy rejects
    streaming; a proxy that returns a single completion for a
    streaming request is handled by the caller. ``reasoning_effort``
    is passed through to every attempt (streaming, fallback and
    retries); compaction passes ``None`` and sends no reasoning
    effort.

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
            return _request_once(
                client,
                model,
                messages,
                streaming=True,
                request_tools=request_tools,
                timeout=timeout,
                reasoning_effort=reasoning_effort,
            )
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
                    return _request_once(
                        client,
                        model,
                        messages,
                        streaming=False,
                        request_tools=request_tools,
                        timeout=timeout,
                        reasoning_effort=reasoning_effort,
                    )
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


def _fetch_step(  # noqa: PLR0913
    console: Console,
    client: _ChatClient,
    model: str,
    messages: list[ChatCompletionMessageParam],
    *,
    step_timeout: float | None,
    sleep: Callable[[float], None],
    request_tools: Iterable[ChatCompletionToolUnionParam] | None = tools,
    request_timeout: float | None = None,
    reasoning_effort: str | None = None,
) -> tuple[str, list[_ToolCall], Any, int | None]:
    """Fetch and parse one model response within the step timeout.

    The request runs under :func:`run_with_timeout`; if the returned
    stream stalls, stream consumption is checked against the same
    deadline (:func:`_consume_stream` raises :class:`StepTimeoutError`
    once it passes). A :class:`StepTimeoutError` propagates to
    :func:`run_agent`, which reports it and ends the run. Transient
    request failures are retried inside :func:`_request_response`.

    ``request_tools``/``request_timeout`` let compaction reuse this
    path as a stateless, tool-less, long-timeout summary call, which
    also sends no ``reasoning_effort`` (``None``).
    """
    response_or_stream = run_with_timeout(
        _request_response,
        (client, model, messages),
        {
            "console": console,
            "sleep": sleep,
            "request_tools": request_tools,
            "timeout": request_timeout,
            "reasoning_effort": reasoning_effort,
        },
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
