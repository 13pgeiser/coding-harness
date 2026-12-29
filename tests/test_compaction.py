"""Tests for coding_harness.compaction."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
from openai.types.chat.chat_completion_message import ChatCompletionMessage

from coding_harness.compaction import (
    COMPACTION_MIN_REMAINING,
    COMPACTION_OUTPUT_RESERVE,
    COMPACTION_RATIO,
    COMPACTION_SYSTEM_PROMPT,
    KEEP_RECENT_MESSAGES,
    SUMMARY_HEADER,
    _request_chars,
    adjust_boundary,
    build_compaction_request,
    build_summary_message,
    compaction_timeout,
    extract_summary_text,
    fit_compaction_request,
    needs_compaction,
    previous_summary_from,
    protected_prefix_length,
    render_messages,
    split_for_compaction,
)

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
    ("used", "limit", "expected"),
    [
        (None, 100000, False),
        (100, None, False),
        (100, 0, False),
        (159999, 200000, False),
        (160000, 200000, True),  # exactly 80% of the limit
        (75999, 100000, False),  # 24001 remaining, below 80%
        (76000, 100000, False),  # exactly 24000 remaining: not below
        (76001, 100000, True),  # remaining floor, below 80%
        (0, 20000, True),  # limit below min_remaining alone
        (0, 24000, False),
        (0, 23999, True),
    ],
)
def test_needs_compaction(
    used: int | None,
    limit: int | None,
    expected: bool,  # noqa: FBT001 -- parametrised expectation
) -> None:
    assert needs_compaction(context_used=used, context_limit=limit) is expected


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
    assert COMPACTION_OUTPUT_RESERVE == 8192


# --- compaction_timeout ------------------------------------------------------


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


# --- render_messages ---------------------------------------------------------


def test_render_messages_content_only() -> None:
    messages = [
        _msg("system", content="sys"),
        _msg("user", content="do the thing"),
        _msg("assistant", content="on it"),
    ]
    assert (
        render_messages(messages)
        == "[system] sys\n[user] do the thing\n[assistant] on it"
    )


def test_render_messages_tool_call_compact() -> None:
    messages = [
        _msg(
            "assistant",
            content="reading",
            tool_calls=[
                {
                    "id": "1",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": '{"path": "a.py", "start_line": 1}',
                    },
                }
            ],
        ),
        _msg("tool", tool_call_id="1", content="file body"),
    ]
    rendered = render_messages(messages)
    assert rendered == (
        "[assistant] reading\n"
        '  tool_call: read_file({"path":"a.py","start_line":1})\n'
        "[tool] file body"
    )
    assert '"id"' not in rendered
    assert "function" not in rendered


def test_render_messages_tool_call_without_content() -> None:
    messages = [
        _msg(
            "assistant",
            content=None,
            tool_calls=[
                {
                    "id": "1",
                    "type": "function",
                    "function": {"name": "run_shell", "arguments": '{"command": "ls"}'},
                }
            ],
        )
    ]
    assert render_messages(messages) == '  tool_call: run_shell({"command":"ls"})'


def test_render_messages_unparseable_arguments_kept_verbatim() -> None:
    messages = [
        _msg(
            "assistant",
            content="",
            tool_calls=[
                {
                    "id": "1",
                    "type": "function",
                    "function": {"name": "run_shell", "arguments": "{not json"},
                }
            ],
        )
    ]
    assert render_messages(messages) == "  tool_call: run_shell({not json)"


def test_render_messages_non_object_arguments_kept_verbatim() -> None:
    messages = [
        _msg(
            "assistant",
            content="",
            tool_calls=[
                {
                    "id": "1",
                    "type": "function",
                    "function": {"name": "x", "arguments": "[1, 2]"},
                }
            ],
        )
    ]
    assert render_messages(messages) == "  tool_call: x([1, 2])"


def test_render_messages_object_form_tool_call() -> None:
    messages = [
        _msg(
            "assistant",
            content="",
            tool_calls=[
                SimpleNamespace(
                    function=SimpleNamespace(
                        name="read_file", arguments={"path": "a.py"}
                    )
                )
            ],
        )
    ]
    assert render_messages(messages) == '  tool_call: read_file({"path":"a.py"})'


def test_render_messages_missing_function() -> None:
    messages = [
        _msg("assistant", content="", tool_calls=[{"id": "1", "type": "function"}])
    ]
    assert render_messages(messages) == "  tool_call: unknown()"


def test_render_messages_empty_and_list_content() -> None:
    messages = [
        _msg("assistant", content=None),
        _msg("user", content=[{"type": "text", "text": "hi "}, {"text": "there"}]),
        _msg("user", content=42),
    ]
    assert render_messages(messages) == (
        "[assistant] (no content)\n[user] hi there\n[user] 42"
    )


def test_render_messages_empty() -> None:
    assert render_messages([]) == ""


# --- previous_summary_from ---------------------------------------------------


def test_previous_summary_from_latest_summary() -> None:
    messages = [
        _msg("system", content="sys"),
        _msg("user", content="goal"),
        cast("Any", build_summary_message("first summary")),
        _msg("assistant", content="work"),
        cast("Any", build_summary_message("second summary")),
    ]
    assert previous_summary_from(messages) == "second summary"


def test_previous_summary_from_none() -> None:
    assert previous_summary_from([]) is None
    assert (
        previous_summary_from(
            [_msg("system", content="sys"), _msg("user", content="g")]
        )
        is None
    )
    # A plain system message that is not a summary is ignored.
    assert previous_summary_from([_msg("system", content="LOOP DETECTED")]) is None


def test_previous_summary_from_header_only() -> None:
    assert previous_summary_from([cast("Any", build_summary_message(""))]) == ""


# --- build_compaction_request / build_summary_message ------------------------


def test_build_compaction_request_no_previous() -> None:
    request = build_compaction_request([_msg("user", content="hi")])
    assert request[0]["role"] == "system"
    assert cast("str", request[0]["content"]) == COMPACTION_SYSTEM_PROMPT
    assert len(request) == 2
    assert request[1]["role"] == "user"
    assert "[user] hi" in cast("str", request[1]["content"])


def test_build_compaction_request_with_previous_summary() -> None:
    middle = [
        _msg("assistant", content="old work"),
        cast("Any", build_summary_message("previous")),
        _msg("user", content="new turn"),
    ]
    request = build_compaction_request(middle, previous_summary="previous")
    assert len(request) == 3
    assert "previous" in cast("str", request[1]["content"])
    # The summary message in the middle is not rendered twice.
    assert "[user] new turn" in cast("str", request[2]["content"])
    assert "old work" in cast("str", request[2]["content"])
    assert SUMMARY_HEADER not in cast("str", request[2]["content"])


def test_build_compaction_request_empty_previous_summary_is_ignored() -> None:
    request = build_compaction_request(
        [_msg("user", content="hi")], previous_summary=""
    )
    assert len(request) == 2


def test_build_summary_message() -> None:
    message = build_summary_message("## Primary Goal\nx")
    assert message["role"] == "system"
    assert message["content"].startswith(SUMMARY_HEADER)
    assert "## Primary Goal" in message["content"]


# --- fit_compaction_request --------------------------------------------------


def _request_with_turns(*turns: str) -> list[Any]:
    body = "\n".join(f"[assistant] {turn}" for turn in turns)
    return [
        _msg("system", content=COMPACTION_SYSTEM_PROMPT),
        _msg("user", content="New conversation turns:\n\n" + body),
    ]


def test_fit_compaction_request_within_budget_unchanged() -> None:
    request = _request_with_turns("one", "two")
    assert fit_compaction_request(request, context_limit=100000) is request


def test_fit_compaction_request_no_limit_unchanged() -> None:
    request = _request_with_turns("one")
    assert fit_compaction_request(request, context_limit=None) is request


def test_fit_compaction_request_drops_oldest_turns() -> None:
    request = _request_with_turns(*[f"turn {i} " + "x" * 200 for i in range(6)])
    fitted = fit_compaction_request(request, context_limit=500, output_reserve=100)
    assert fitted is not None
    assert fitted is not request
    body = cast("str", fitted[-1]["content"])
    assert "turn 0" not in body
    assert "turn 5" in body
    # The input request was not mutated.
    assert "turn 0" in cast("str", request[-1]["content"])


def test_fit_compaction_request_keeps_tool_call_lines_with_block() -> None:
    request = [
        _msg("system", content="S"),
        _msg(
            "user",
            content=(
                "head\n\n[assistant] a\n  tool_call: run_shell({})\n[assistant] b"
            ),
        ),
    ]
    fitted = fit_compaction_request(request, context_limit=20, output_reserve=10)
    assert fitted is not None
    body = cast("str", fitted[-1]["content"])
    assert body == "head\n\n[assistant] b"


def test_fit_compaction_request_unfittable_returns_none() -> None:
    # A system prompt alone exceeds the budget: never send.
    request = _request_with_turns("x")
    assert fit_compaction_request(request, context_limit=50, output_reserve=10) is None


def test_fit_compaction_request_empty_and_bad_budget() -> None:
    assert fit_compaction_request([], context_limit=100) is None
    request = _request_with_turns("x")
    # The reserve is capped at half the limit, so a limit below the
    # system prompt alone is still unfittable.
    assert fit_compaction_request(request, context_limit=10, output_reserve=20) is None


def test_fit_compaction_request_reserve_capped_at_half_limit() -> None:
    # With a 100-token limit the 8192 reserve caps at 50, leaving a
    # 200-char budget: a short request still fits.
    request = [
        _msg("system", content="S"),
        _msg("user", content="h\n\n[assistant] hi"),
    ]
    assert fit_compaction_request(request, context_limit=100) is request


def test_fit_compaction_request_no_separator_returns_none() -> None:
    request = [_msg("system", content="S"), _msg("user", content="no separator here")]
    assert fit_compaction_request(request, context_limit=5, output_reserve=1) is None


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


def test_render_messages_non_string_part_text_ignored() -> None:
    messages = [
        _msg("user", content=[{"text": 42}, {"text": "ok"}, SimpleNamespace(text=7)])
    ]
    assert render_messages(messages) == "[user] ok"


def test_render_tool_call_fallback_branches() -> None:
    # Missing name and no arguments -> unknown() with empty args.
    messages = [
        _msg(
            "assistant",
            content="",
            tool_calls=[
                {"function": {"arguments": None}},
            ],
        )
    ]
    assert render_messages(messages) == "  tool_call: unknown()"


def test_render_tool_call_dict_arguments_serialised() -> None:
    messages = [
        _msg(
            "assistant",
            content="",
            tool_calls=[{"function": {"name": "x", "arguments": {"b": 1, "a": 2}}}],
        )
    ]
    assert render_messages(messages) == '  tool_call: x({"a":2,"b":1})'


def test_request_chars_ignores_non_string_content() -> None:
    request = [_msg("system", content=None), _msg("user", content="abc")]
    assert _request_chars(request) == 3


def test_fit_compaction_request_non_string_last_content() -> None:
    request = [_msg("system", content="S"), _msg("user", content=None)]
    assert fit_compaction_request(request, context_limit=1000) is request
    # A too-large request whose last content is not a string cannot
    # be fitted by dropping blocks.
    request = [_msg("system", content="x" * 100), _msg("user", content=None)]
    assert fit_compaction_request(request, context_limit=20, output_reserve=10) is None
