"""Tests for coding_harness.compaction."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
from openai.types.chat.chat_completion_message import ChatCompletionMessage

from coding_harness.compaction import (
    COMPACTION_MIN_REMAINING,
    COMPACTION_RATIO,
    KEEP_RECENT_MESSAGES,
    SUMMARY_HEADER,
    adjust_boundary,
    build_compaction_request,
    build_summary_message,
    compaction_timeout,
    extract_summary_text,
    needs_compaction,
    protected_prefix_length,
    split_for_compaction,
    summarize_events,
    tool_result_tokens,
)
from coding_harness.tool import count_tokens

# --- helpers -----------------------------------------------------------------


def _msg(role: str, **kwargs: Any) -> Any:  # noqa: ANN401
    return cast("Any", {"role": role, **kwargs})


def _history(roles: list[str]) -> list[Any]:
    return [_msg(role, content=f"{role} {i}") for i, role in enumerate(roles)]


# --- protected_prefix_length -------------------------------------------------


def test_protected_prefix_system_and_first_user() -> None:
    messages = _history(["system", "user", "assistant", "user"])
    assert protected_prefix_length(messages) == 2


def test_protected_prefix_system_only() -> None:
    assert protected_prefix_length(_history(["system", "assistant"])) == 1


def test_protected_prefix_no_system() -> None:
    assert protected_prefix_length(_history(["user", "assistant"])) == 0


def test_protected_prefix_empty() -> None:
    assert protected_prefix_length([]) == 0


def test_protected_prefix_second_user_stops_scan() -> None:
    # The second user message is not the initial goal.
    assert protected_prefix_length(_history(["system", "user", "user"])) == 2


# --- adjust_boundary ---------------------------------------------------------


def test_adjust_boundary_no_pair() -> None:
    messages = _history(["system", "user", "assistant", "user"])
    assert adjust_boundary(messages, 3) == 3


def test_adjust_boundary_moves_back_for_tool_pair() -> None:
    messages = [
        _msg("system", content="sys"),
        _msg("user", content="goal"),
        _msg(
            "assistant",
            content=None,
            tool_calls=[{"id": "1", "type": "function", "function": {}}],
        ),
        _msg("tool", tool_call_id="1", content="result"),
        _msg("assistant", content="done"),
    ]
    assert adjust_boundary(messages, 3) == 2


def test_adjust_boundary_keeps_assistant_without_tool_calls() -> None:
    messages = _history(["system", "user", "assistant", "tool"])
    assert adjust_boundary(messages, 3) == 3


def test_adjust_boundary_edge_indices() -> None:
    messages = _history(["system", "user"])
    assert adjust_boundary(messages, 0) == 0
    assert adjust_boundary(messages, len(messages)) == len(messages)


# --- split_for_compaction ----------------------------------------------------


def test_split_keeps_prefix_and_recent() -> None:
    messages = _history(
        ["system", "user", "assistant", "user", "assistant", "user", "assistant"]
    )
    middle, recent = split_for_compaction(messages, keep_recent=2)
    assert middle == messages[2:5]
    assert recent == messages[5:]


def test_split_default_keep_recent() -> None:
    messages = _history(["system"] + ["user", "assistant"] * 6)
    middle, recent = split_for_compaction(messages)
    assert len(recent) == KEEP_RECENT_MESSAGES
    assert len(middle) == len(messages) - 2 - KEEP_RECENT_MESSAGES


def test_split_small_history_has_empty_middle() -> None:
    messages = _history(["system", "user", "assistant"])
    middle, recent = split_for_compaction(messages, keep_recent=4)
    assert middle == []
    assert recent == messages[2:]


def test_split_never_orphans_tool_response() -> None:
    messages = [
        _msg("system", content="sys"),
        _msg("user", content="goal"),
        _msg("assistant", content="first"),
        _msg("user", content="second"),
        _msg(
            "assistant",
            content=None,
            tool_calls=[{"id": "1", "type": "function", "function": {}}],
        ),
        _msg("tool", tool_call_id="1", content="result"),
        _msg("assistant", content="answer"),
        _msg("user", content="next"),
    ]
    middle, recent = split_for_compaction(messages, keep_recent=3)
    # Without adjustment the recent slice would start at the tool
    # response; it is enlarged to include the assistant tool-call
    # message so the pair stays together.
    assert recent[0]["role"] == "assistant"
    assert "tool_calls" in recent[0]
    assert recent[1]["role"] == "tool"
    assert middle == messages[2:4]
    assert recent[-1] == messages[-1]


# --- needs_compaction --------------------------------------------------------


@pytest.mark.parametrize(
    ("used", "limit", "pending", "expected"),
    [
        (None, 100000, 0, False),
        (100, None, 0, False),
        (100, 0, 0, False),
        (159999, 200000, 0, False),
        (160000, 200000, 0, True),  # exactly 80% of the limit
        (159999, 200000, 1, True),  # pending tool output pushes over
        (159998, 200000, 1, False),
        (75999, 100000, 0, False),  # 24001 remaining, below 80%
        (76000, 100000, 0, False),  # exactly 24000 remaining: not below
        (76001, 100000, 0, True),  # remaining floor, below 80%
        (0, 20000, 0, True),  # limit below min_remaining alone
        (0, 24000, 0, False),
        (0, 23999, 0, True),
    ],
)
def test_needs_compaction(
    used: int | None,
    limit: int | None,
    pending: int,
    expected: bool,  # noqa: FBT001 -- parametrised expectation
) -> None:
    assert (
        needs_compaction(
            context_used=used,
            context_limit=limit,
            pending_tool_tokens=pending,
        )
        is expected
    )


def test_needs_compaction_negative_pending_ignored() -> None:
    assert (
        needs_compaction(context_used=10, context_limit=100000, pending_tool_tokens=-5)
        is False
    )


def test_needs_compaction_custom_thresholds() -> None:
    assert (
        needs_compaction(
            context_used=50,
            context_limit=100,
            ratio=0.5,
            min_remaining=10,
        )
        is True
    )
    assert (
        needs_compaction(
            context_used=40,
            context_limit=100,
            ratio=0.5,
            min_remaining=10,
        )
        is False
    )


def test_compaction_constants() -> None:
    assert COMPACTION_RATIO == 0.8
    assert COMPACTION_MIN_REMAINING == 24000


# --- tool_result_tokens / compaction_timeout ---------------------------------


def test_tool_result_tokens_matches_count_tokens() -> None:
    assert tool_result_tokens("hello world") == count_tokens("hello world")
    assert tool_result_tokens("") == count_tokens("")
    # Special-token literals in tool output are ordinary data: counted
    # as BPE text (7 tokens), not raised on or collapsed to one token.
    assert tool_result_tokens("< |endoftext|>") == 7
    assert tool_result_tokens("< |endoftext|>") == count_tokens("< |endoftext|>")


@pytest.mark.parametrize(
    ("step_timeout", "expected"),
    [
        (None, None),
        (0.0, None),
        (-5.0, None),
        (1800.0, 1800.0),
        (100.0, 100.0),
    ],
)
def test_compaction_timeout(step_timeout: float | None, expected: float | None) -> None:
    assert compaction_timeout(step_timeout) == expected


# --- summarize_events --------------------------------------------------------


def test_summarize_events_string_payloads() -> None:
    events = [
        {"type": "user", "payload": "do the thing"},
        {"type": "assistant", "payload": "on it"},
    ]
    assert summarize_events(events) == "[user] do the thing\n[assistant] on it"


def test_summarize_events_dict_payload_serialised() -> None:
    events = [{"type": "tool", "payload": {"role": "tool", "content": "ok"}}]
    rendered = summarize_events(events)
    assert rendered.startswith("[tool] ")
    assert '"content": "ok"' in rendered


def test_summarize_events_since_compaction() -> None:
    events = [
        {"type": "user", "payload": "old"},
        {"type": "compaction", "payload": {"summary": "s"}},
        {"type": "user", "payload": "new"},
    ]
    assert summarize_events(events, since_compaction=1) == "[user] new"
    assert summarize_events(events, since_compaction=None).count("[") == 3


def test_summarize_events_empty_payload_and_missing_type() -> None:
    events = [{"payload": ""}, {"type": "x", "payload": ""}]
    assert summarize_events(events) == "[?] (no content)\n[x] (no content)"


def test_summarize_events_empty() -> None:
    assert summarize_events([]) == ""


# --- build_compaction_request / build_summary_message ------------------------


def test_build_compaction_request_no_previous() -> None:
    request = build_compaction_request([{"type": "user", "payload": "hi"}])
    assert request[0]["role"] == "system"
    assert len(request) == 2
    assert request[1]["role"] == "user"
    assert "[user] hi" in cast("str", request[1]["content"])


def test_build_compaction_request_with_previous_summary() -> None:
    events = [
        {"type": "user", "payload": "old"},
        {"type": "compaction", "payload": {"summary": "previous"}},
        {"type": "user", "payload": "new"},
    ]
    request = build_compaction_request(
        events, previous_summary="previous", since_compaction=1
    )
    assert len(request) == 3
    assert "previous" in cast("str", request[1]["content"])
    assert "[user] new" in cast("str", request[2]["content"])
    assert "old" not in cast("str", request[2]["content"])


def test_build_summary_message() -> None:
    message = build_summary_message("## Primary Goal\nx")
    assert message["role"] == "system"
    assert message["content"].startswith(SUMMARY_HEADER)
    assert "## Primary Goal" in message["content"]


# --- extract_summary_text ----------------------------------------------------


def _response_with(content: Any) -> Any:  # noqa: ANN401
    return cast(
        "Any",
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=ChatCompletionMessage(role="assistant", content=content)
                )
            ]
        ),
    )


def test_extract_summary_text_string() -> None:
    assert extract_summary_text(_response_with("  summary  ")) == "summary"


def test_extract_summary_text_list_parts() -> None:
    response = cast(
        "Any",
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=[
                            {"text": "part "},
                            {"text": "two"},
                            SimpleNamespace(text="!"),
                        ]
                    )
                )
            ]
        ),
    )
    assert extract_summary_text(response) == "part two!"


def test_extract_summary_text_bad_shapes() -> None:
    assert extract_summary_text(cast("Any", None)) == ""
    assert extract_summary_text(cast("Any", SimpleNamespace(choices=[]))) == ""
    assert extract_summary_text(_response_with(None)) == ""
    non_str = cast(
        "Any",
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=42))]),
    )
    assert extract_summary_text(non_str) == ""
