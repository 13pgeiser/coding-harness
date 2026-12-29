"""Client-side context compaction.

When the proxy-reported usage reaches :data:`COMPACTION_RATIO` of the
context limit (or the remaining budget drops below
:data:`COMPACTION_MIN_REMAINING` tokens), the middle of the history is
summarised by a separate, stateless completion call and replaced by a
single summary message, leaving ``[system, *initial, summary,
*recent]`` (the initial messages are protected, see
:func:`protected_prefix_length`).

The summarisation input is built from the **live** ``messages`` middle
slice only — never from the session event log. The log is append-only
and keeps tool results that the loop guard pruned from the live
history; summarising it re-sent pruned-away content (and, as JSON,
~10% more bytes than the plain text) and the request blew past the
context limit before any summary could be produced. Building from the
live slice means a second compaction merges the previous summary
message (found in the live history by :func:`previous_summary_from`)
with only the turns since it — never re-summarising history that was
already compacted away.

Triggering uses the proxy's reported usage (``total_tokens`` from the
last response, falling back to ``prompt_tokens``) exclusively: the
proxy is the reference for context size and limits. tiktoken is *not*
used here at all — it remains only for capping individual tool
outputs in :mod:`coding_harness.tokens`. Before sending, the
summarisation request is checked against the context limit with a
character-based budget (:func:`fit_compaction_request`); the oldest
turns are dropped until it fits, and an un-fittable request is never
sent.

On success the session file is rewritten from the new live history
(protected prefix + summary + recent messages), so a resumed run
replays exactly what the model will see.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from openai.types.chat import (
        ChatCompletionMessageParam,
    )

__all__ = [
    "COMPACTION_MIN_REMAINING",
    "COMPACTION_OUTPUT_RESERVE",
    "COMPACTION_RATIO",
    "COMPACTION_SYSTEM_PROMPT",
    "KEEP_RECENT_MESSAGES",
    "SUMMARY_HEADER",
    "adjust_boundary",
    "build_compaction_request",
    "build_summary_message",
    "compaction_timeout",
    "extract_summary_text",
    "fit_compaction_request",
    "needs_compaction",
    "previous_summary_from",
    "protected_prefix_length",
    "render_messages",
    "split_for_compaction",
]

#: Fraction of the context limit at which compaction triggers.
COMPACTION_RATIO = 0.8
#: Remaining-token floor: compact when fewer than this many tokens
#: remain, even if the 80% ratio has not been reached.
COMPACTION_MIN_REMAINING = 24000
#: Tokens reserved for the summary itself when fitting the
#: summarisation request into the context limit. The summariser uses
#: the same model/limit as the agent, so the request must leave room
#: to generate into.
COMPACTION_OUTPUT_RESERVE = 8192
#: Number of recent messages kept verbatim, never compacted. The
#: boundary is adjusted so a tool-call pair is never split (see
#: :func:`adjust_boundary`).
KEEP_RECENT_MESSAGES = 4
#: Header marking a compaction summary message in the history.
SUMMARY_HEADER = "[Context compaction summary]"

#: Rough characters per token used only for the compaction fit check.
#: The proxy's reported usage is the real reference; this heuristic
#: merely keeps the summarisation request inside the limit.
_CHARS_PER_TOKEN = 4

#: System prompt for the stateless summarisation call. The output is
#: a single markdown checkpoint; a previous summary (if any) is passed
#: as the first user message and must be merged with the new turns.
COMPACTION_SYSTEM_PROMPT = (
    "You are a context compaction engine. Your job is to merge a "
    "previous state summary with new conversation turns into an "
    "updated, high-density state checkpoint.\n"
    "\n"
    "STRICT RULES:\n"
    "1. Preserve exact identifiers: keep all file paths, function "
    "names, variable names, CLI commands, URLs, and exact error "
    "messages verbatim.\n"
    "2. Separate facts from plans: clearly distinguish between "
    "actions already completed and actions still pending.\n"
    "3. Retain user constraints: never drop formatting rules, "
    'library preferences, or negative constraints (e.g., "do not '
    'use X").\n'
    "4. Eliminate noise: remove greetings, apologies, raw stack "
    "traces (keep only the root error line), and superseded "
    "attempts.\n"
    "5. Output ONLY the markdown structure below. Do not add "
    "conversational intro or outro text.\n"
    "\n"
    "REQUIRED OUTPUT FORMAT:\n"
    "## Primary Goal\n"
    "[1-2 sentences describing the user's overarching objective]\n"
    "\n"
    "## Constraints & Preferences\n"
    "- [Explicit rules, tech stack choices, or boundaries set by "
    "the user]\n"
    "\n"
    "## Completed Actions & Decisions\n"
    "- [Factual bullet points of what has been built, decided, or "
    "verified, including exact file/function names]\n"
    "\n"
    "## Current State & Artifacts\n"
    "- [Active files, key data structures, or configuration values "
    "currently in play]\n"
    "\n"
    "## Unresolved Issues & Next Steps\n"
    "- [Open bugs, pending questions, or the immediate next step "
    "to take]\n"
)


def protected_prefix_length(messages: list[ChatCompletionMessageParam]) -> int:
    """Return how many leading messages are protected from compaction.

    The first ``system`` message and the first ``user`` message after
    it (the initial goal) are protected; scanning stops at the first
    message of any other role or at a second ``user`` message, so a
    history with no system prompt protects only its first message.
    """
    prefix = 0
    for message in messages:
        role = message.get("role")
        if prefix == 0 and role == "system":
            prefix += 1
        elif prefix == 1 and role == "user":
            prefix += 1
            break
        else:
            break
    return prefix


def adjust_boundary(messages: list[ChatCompletionMessageParam], boundary: int) -> int:
    """Move ``boundary`` so it never splits a tool-call pair.

    ``boundary`` is the index of the first kept (recent) message. If
    the message before the boundary is an assistant message carrying
    ``tool_calls`` whose tool responses start at the boundary, the
    boundary is moved back to include the assistant message, keeping
    the pair intact. Messages without ``tool_calls`` are not pairs.
    """
    if boundary <= 0 or boundary >= len(messages):
        return boundary
    previous = messages[boundary - 1]
    if previous.get("role") == "assistant" and previous.get("tool_calls"):
        return boundary - 1
    return boundary


def split_for_compaction(
    messages: list[ChatCompletionMessageParam],
    *,
    keep_recent: int = KEEP_RECENT_MESSAGES,
) -> tuple[list[ChatCompletionMessageParam], list[ChatCompletionMessageParam]]:
    """Split ``messages`` into ``(middle, recent)`` for compaction.

    The protected prefix (system prompt + initial goal) and the most
    recent ``keep_recent`` messages are never compacted; the recent
    slice is enlarged (never shrunk) so its first message is not an
    orphaned ``tool`` response. The returned middle slice is the part
    eligible for summarisation (it may be empty when the history is
    already small enough).
    """
    start = protected_prefix_length(messages)
    boundary = adjust_boundary(messages, max(start, len(messages) - keep_recent))
    return list(messages[start:boundary]), list(messages[boundary:])


def needs_compaction(
    *,
    context_used: int | None,
    context_limit: int | None,
    ratio: float = COMPACTION_RATIO,
    min_remaining: int = COMPACTION_MIN_REMAINING,
) -> bool:
    """Return ``True`` when the context should be compacted now.

    Compaction triggers when the proxy-reported ``context_used``
    reaches ``ratio`` of ``context_limit`` or leaves fewer than
    ``min_remaining`` tokens. The proxy is the reference for context
    size, so no local estimate is added. Without a reported usage or
    a known limit there is nothing to trigger on.
    """
    if context_used is None or not context_limit:
        return False
    if context_used >= ratio * context_limit:
        return True
    return context_limit - context_used < min_remaining


def compaction_timeout(step_timeout: float | None) -> float | None:
    """Return the timeout for a compaction request.

    Summarising can take very long, so the request is given the step
    timeout itself when set, and at least 75% of it when that is
    larger; a disabled (``None``/``0``) step timeout disables the
    compaction timeout as well.
    """
    if not step_timeout or step_timeout <= 0:
        return None
    return max(step_timeout, 0.75 * step_timeout)


def _content_text(content: Any) -> str:  # noqa: ANN401
    """Return the plain text of a message ``content`` value.

    Strings pass through; ``None`` is empty; a list of content parts
    is joined from their ``text`` fields (dict or object parts);
    anything else is stringified defensively.
    """
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                text = part.get("text", "")
            else:
                text = getattr(part, "text", "")
            if isinstance(text, str):
                parts.append(text)
        return "".join(parts)
    return str(content)


def _tool_call_field(call: Any, field: str) -> Any:  # noqa: ANN401
    """Return ``field`` of a tool-call dict or object, or ``None``."""
    if isinstance(call, dict):
        return call.get(field)
    return getattr(call, field, None)


def _render_tool_call(call: Any) -> str:  # noqa: ANN401
    """Render one tool call compactly as ``name(args)``.

    Arguments are re-serialised as compact sorted JSON when they
    parse as a JSON object; unparseable or non-object arguments are
    kept verbatim. No envelope, ids, or ``function`` wrapper.
    """
    function = _tool_call_field(call, "function")
    if function is None:
        return "unknown()"
    name = _tool_call_field(function, "name")
    arguments = _tool_call_field(function, "arguments")
    if not isinstance(name, str) or not name:
        name = "unknown"
    if isinstance(arguments, str):
        try:
            parsed = _parse_json(arguments)
        except ValueError:
            compact = arguments.strip()
        else:
            compact = _compact_json(parsed) if parsed is not None else arguments.strip()
    elif arguments is None:
        compact = ""
    else:
        compact = _compact_json(arguments)
    return f"{name}({compact})"


def _parse_json(text: str) -> Any:  # noqa: ANN401
    """Parse ``text`` as JSON, returning ``None`` for non-objects.

    Raises :class:`ValueError` when ``text`` is not valid JSON at
    all, so callers can keep the raw string.
    """
    parsed = json.loads(text)
    return parsed if isinstance(parsed, dict) else None


def _compact_json(value: Any) -> str:  # noqa: ANN401
    """Serialise ``value`` as compact sorted JSON."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def render_messages(messages: list[ChatCompletionMessageParam]) -> str:
    """Render live ``messages`` as compact plain text for summarising.

    One line per message, tagged with its role, carrying content
    only: assistant tool calls become indented ``tool_call:``
    lines (name + compact arguments), and ``tool`` responses are
    their content. No JSON envelope, ids, or role duplication — the
    model only needs to know what happened. Empty content renders as
    ``(no content)``.
    """
    lines: list[str] = []
    for message in messages:
        role = message.get("role") or "?"
        content = _content_text(message.get("content"))
        tool_calls = message.get("tool_calls")
        if role == "assistant" and tool_calls:
            if content:
                lines.append(f"[assistant] {content}")
            lines.extend(
                f"  tool_call: {_render_tool_call(call)}" for call in tool_calls
            )
        else:
            lines.append(f"[{role}] {content or '(no content)'}")
    return "\n".join(lines)


def previous_summary_from(messages: list[ChatCompletionMessageParam]) -> str | None:
    """Return the latest compaction summary in ``messages``, or ``None``.

    The summary is the body of the most recent system message
    carrying :data:`SUMMARY_HEADER`. Reading it from the live history
    (rather than the session log) means a guard prune or a rewritten
    session file can never resurrect a stale summary.
    """
    for message in reversed(messages):
        if message.get("role") != "system":
            continue
        content = message.get("content")
        if not isinstance(content, str) or not content.startswith(SUMMARY_HEADER):
            continue
        body = content[len(SUMMARY_HEADER) :]
        return body.lstrip("\n").strip() if body else ""
    return None


def _is_summary_message(message: ChatCompletionMessageParam) -> bool:
    """Return ``True`` for a system message carrying a summary header."""
    content = message.get("content")
    return (
        message.get("role") == "system"
        and isinstance(content, str)
        and content.startswith(SUMMARY_HEADER)
    )


def build_compaction_request(
    messages: list[ChatCompletionMessageParam],
    *,
    previous_summary: str | None = None,
) -> list[ChatCompletionMessageParam]:
    """Build the stateless summarisation request for live ``messages``.

    The first message is :data:`COMPACTION_SYSTEM_PROMPT`; when a
    previous summary exists it is passed as the first user message
    and the new turns (rendered by :func:`render_messages`) follow as
    the second, so the model merges the two into one checkpoint. A
    previous summary already present in ``messages`` is not rendered
    again — it arrives via ``previous_summary``.
    """
    request: list[ChatCompletionMessageParam] = [
        cast(
            "ChatCompletionMessageParam",
            {"role": "system", "content": COMPACTION_SYSTEM_PROMPT},
        ),
    ]
    if previous_summary:
        request.append(
            cast(
                "ChatCompletionMessageParam",
                {
                    "role": "user",
                    "content": "Previous state summary:\n\n" + previous_summary,
                },
            ),
        )
    rendered = (
        [m for m in messages if not _is_summary_message(m)]
        if previous_summary
        else list(messages)
    )
    request.append(
        cast(
            "ChatCompletionMessageParam",
            {
                "role": "user",
                "content": (
                    "New conversation turns since the previous summary "
                    "(if any):\n\n" + render_messages(rendered)
                ),
            },
        ),
    )
    return request


def _request_chars(request: list[ChatCompletionMessageParam]) -> int:
    """Return the total character count of a request's string contents."""
    total = 0
    for message in request:
        content = message.get("content")
        if isinstance(content, str):
            total += len(content)
    return total


def _split_turn_blocks(body: str) -> list[str]:
    """Split a rendered body into blocks, one per message.

    A block starts at a non-indented line; indented lines (the
    ``tool_call:`` lines under an assistant message) belong to the
    block above them, so dropping a block never orphans one.
    """
    blocks: list[str] = []
    for line in body.splitlines():
        if line.startswith("  ") and blocks:
            blocks[-1] += "\n" + line
        else:
            blocks.append(line)
    return blocks


def fit_compaction_request(
    request: list[ChatCompletionMessageParam],
    *,
    context_limit: int | None,
    output_reserve: int = COMPACTION_OUTPUT_RESERVE,
) -> list[ChatCompletionMessageParam] | None:
    """Fit ``request`` into ``context_limit``, or return ``None``.

    The summariser uses the same model/limit as the agent, so the
    request must leave ``output_reserve`` tokens to generate into.
    The check is character-based (``_CHARS_PER_TOKEN``), never
    tiktoken: the proxy is the reference for token counts, and this
    only needs to keep the request safely inside the limit. When the
    request is too large, the oldest rendered turn blocks of the
    last message are dropped one at a time until it fits. Returns
    ``None`` when even the system prompt plus a previous summary
    (or the request's structure) cannot fit — the caller must not
    send an un-fittable request. The input request is not mutated.
    """
    if not context_limit:
        return request
    if not request:
        return None
    # The reserve is capped at half the limit so a small context
    # (or a tight test limit) still leaves room for some input.
    reserve = min(output_reserve, max(0, context_limit // 2))
    char_budget = (context_limit - reserve) * _CHARS_PER_TOKEN
    if _request_chars(request) <= char_budget:
        return request
    last = request[-1]
    content = last.get("content")
    if not isinstance(content, str) or "\n\n" not in content:
        return None
    head, _, body = content.partition("\n\n")
    blocks = _split_turn_blocks(body)
    while blocks:
        blocks.pop(0)
        fitted_body = "\n".join(blocks)
        fitted = [
            *request[:-1],
            cast(
                "ChatCompletionMessageParam",
                {
                    "role": last.get("role", "user"),
                    "content": head + "\n\n" + fitted_body,
                },
            ),
        ]
        if _request_chars(fitted) <= char_budget:
            return fitted
    return None


def build_summary_message(summary: str) -> dict[str, Any]:
    """Return the single history message replacing the compacted slice."""
    return {
        "role": "system",
        "content": SUMMARY_HEADER + "\n\n" + summary,
    }


def extract_summary_text(response: Any) -> str:  # noqa: ANN401
    """Return the summary text from a summarisation completion.

    Reads ``choices[0].message.content``; non-string content (e.g. a
    list of parts) is joined when possible, and a missing/empty
    response yields ``""``. Never raises.
    """
    try:
        message = response.choices[0].message
    except (AttributeError, IndexError, KeyError, TypeError):
        return ""
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            part.get("text", "")
            if isinstance(part, dict)
            else getattr(part, "text", "")
            for part in content
        ]
        return "".join(part for part in parts if isinstance(part, str)).strip()
    return ""
