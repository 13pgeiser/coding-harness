"""Client-side context compaction.

When the proxy-reported usage reaches :data:`COMPACTION_RATIO` of the
context limit (or the remaining budget drops below
:data:`COMPACTION_MIN_REMAINING` tokens), the middle of the history is
summarised by a separate, stateless completion call and replaced by a
single summary message, leaving ``[system, *initial, summary,
*recent]`` (the initial messages are protected, see
:func:`protected_prefix_length`).

Only the events recorded since the last compaction (or the start of
the session) are summarised, so a second compaction merges the
previous checkpoint with only the new turns — never re-summarising
history that was already compacted away. The summary is built from the
session event log, not from the live ``messages`` list, which keeps
compaction independent of guard pruning and of the message
representation.

Triggering uses the proxy's reported usage (``total_tokens`` from the
last response, falling back to ``prompt_tokens``) exclusively, plus a
tiktoken estimate of the *tool output only* (``context_used`` plus the
tiktoken count of the tool results appended since the last usage
report) to cover the imprecision of the proxy's last report.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, cast

from .tokens import count_tokens

if TYPE_CHECKING:
    from openai.types.chat import (
        ChatCompletionMessageParam,
    )

__all__ = [
    "COMPACTION_MIN_REMAINING",
    "COMPACTION_RATIO",
    "COMPACTION_SYSTEM_PROMPT",
    "KEEP_RECENT_MESSAGES",
    "SUMMARY_HEADER",
    "adjust_boundary",
    "build_compaction_request",
    "build_summary_message",
    "compaction_timeout",
    "extract_summary_text",
    "needs_compaction",
    "protected_prefix_length",
    "split_for_compaction",
    "summarize_events",
    "tool_result_tokens",
]

#: Fraction of the context limit at which compaction triggers.
COMPACTION_RATIO = 0.8
#: Remaining-token floor: compact when fewer than this many tokens
#: remain, even if the 80% ratio has not been reached.
COMPACTION_MIN_REMAINING = 24000
#: Number of recent messages kept verbatim, never compacted. The
#: boundary is adjusted so a tool-call pair is never split (see
#: :func:`adjust_boundary`).
KEEP_RECENT_MESSAGES = 4
#: Header marking a compaction summary message in the history.
SUMMARY_HEADER = "[Context compaction summary]"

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
    pending_tool_tokens: int = 0,
    ratio: float = COMPACTION_RATIO,
    min_remaining: int = COMPACTION_MIN_REMAINING,
) -> bool:
    """Return ``True`` when the context should be compacted now.

    Compaction triggers when the estimated usage (proxy-reported
    ``context_used`` plus the tiktoken estimate of tool output added
    since the last report, ``pending_tool_tokens``) reaches ``ratio``
    of ``context_limit`` or leaves fewer than ``min_remaining``
    tokens. Without a reported usage or a known limit there is
    nothing to trigger on.
    """
    if context_used is None or not context_limit:
        return False
    estimated = context_used + max(0, pending_tool_tokens)
    if estimated >= ratio * context_limit:
        return True
    return context_limit - estimated < min_remaining


def tool_result_tokens(result: str) -> int:
    """Return the tiktoken estimate for one tool result (tool output only)."""
    return count_tokens(result)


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


def summarize_events(
    events: list[dict[str, Any]],
    *,
    since_compaction: int | None = None,
) -> str:
    """Render the events since the last compaction as plain text.

    ``events`` is the full session event log; when ``since_compaction``
    is given, only events after that index are rendered (the events
    already covered by ``previous_summary``). Each event is rendered
    as one line tagged with its type, with its payload serialised as
    JSON when it is not a plain string. Empty payloads render as
    ``(no content)``.
    """
    start = 0 if since_compaction is None else since_compaction + 1
    lines: list[str] = []
    for event in events[start:]:
        payload = event.get("payload")
        if isinstance(payload, str):
            body = payload or "(no content)"
        else:
            body = json.dumps(payload, default=str, sort_keys=True)
        lines.append(f"[{event.get('type', '?')}] {body}")
    return "\n".join(lines)


def build_compaction_request(
    events: list[dict[str, Any]],
    *,
    previous_summary: str | None = None,
    since_compaction: int | None = None,
) -> list[ChatCompletionMessageParam]:
    """Build the stateless summarisation request for ``events``.

    The first message is :data:`COMPACTION_SYSTEM_PROMPT`; when a
    previous summary exists it is passed as the first user message
    and the new turns (rendered by :func:`summarize_events`) follow
    as the second, so the model merges the two into one checkpoint.
    """
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": COMPACTION_SYSTEM_PROMPT}
    ]
    if previous_summary:
        messages.append(
            cast(
                "ChatCompletionMessageParam",
                {
                    "role": "user",
                    "content": ("Previous state summary:\n\n" + previous_summary),
                },
            ),
        )
    messages.append(
        cast(
            "ChatCompletionMessageParam",
            {
                "role": "user",
                "content": (
                    "New conversation turns since the previous summary "
                    "(if any):\n\n"
                    + summarize_events(
                        events,
                        since_compaction=since_compaction,
                    )
                ),
            },
        ),
    )
    return messages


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
