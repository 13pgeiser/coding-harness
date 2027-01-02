"""Tests for coding_harness.main."""

from __future__ import annotations

import json
import re
import time
from contextlib import contextmanager
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import httpx2 as httpx
import pytest
from openai import APIConnectionError, APIStatusError, APITimeoutError
from openai.types import CompletionUsage
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionMessageCustomToolCall,
    ChatCompletionMessageFunctionToolCall,
    ChatCompletionMessageToolCallUnion,
)
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_chunk import (
    ChatCompletionChunk,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
)
from openai.types.chat.chat_completion_chunk import Choice as ChunkChoice
from openai.types.chat.chat_completion_message import ChatCompletionMessage

from coding_harness import tool as tool_module
from coding_harness.agent import (
    _execute_tool_calls,
    _maybe_compact,
    _sanitize_assistant_message,
    run_agent,
)
from coding_harness.cli import _prompt_resume, parse_args
from coding_harness.client import (
    _context_length_from_entry,
    _extract_usage,
    _model_id,
    resolve_context_limit,
    resolve_model,
)
from coding_harness.config import (
    DEFAULT_BASE_URL,
    DEFAULT_STEP_TIMEOUT,
    RETRY_DELAYS,
)
from coding_harness.dispatch import execute_tool
from coding_harness.main import (
    DEFAULT_REASONING_EFFORT,
    INIT_PROMPT,
    REASONING_EFFORTS,
    main,
    tools,
)
from coding_harness.requests import (
    _is_context_length_error,
    _is_transient_error,
    _request_response,
)
from coding_harness.session import SessionStore
from coding_harness.streaming import (
    _accumulate_tool_call,
    _consume_stream,
    _handle_completion,
    _ToolCall,
)
from coding_harness.timeouts import StepTimeoutError, run_with_timeout
from coding_harness.ui import MAX_TOOL_LINES, make_console

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable

    from openai.types.chat import (
        ChatCompletionMessageParam,
        ChatCompletionToolUnionParam,
    )
    from rich.console import Console


# --- Fakes -----------------------------------------------------------------


def _completion(
    content: str | None = None,
    tool_calls: list[ChatCompletionMessageToolCallUnion] | None = None,
    *,
    reasoning_content: str | None = None,
    usage: CompletionUsage | None = None,
) -> ChatCompletion:
    kwargs: dict[str, Any] = {}
    if reasoning_content is not None:
        kwargs["reasoning_content"] = reasoning_content
    return ChatCompletion(
        id="chatcmpl-test",
        choices=[
            Choice(
                index=0,
                finish_reason="tool_calls" if tool_calls else "stop",
                message=ChatCompletionMessage(
                    role="assistant",
                    content=content,
                    tool_calls=tool_calls,
                    **kwargs,
                ),
            )
        ],
        created=0,
        model="test-model",
        object="chat.completion",
        usage=usage,
    )


def _function_tool_call(
    name: str,
    arguments: dict[str, Any],
    call_id: str,
) -> ChatCompletionMessageFunctionToolCall:
    return ChatCompletionMessageFunctionToolCall(
        id=call_id,
        type="function",
        function={"name": name, "arguments": json.dumps(arguments)},
    )


def _custom_tool_call() -> ChatCompletionMessageCustomToolCall:
    return ChatCompletionMessageCustomToolCall(
        id="custom-1",
        type="custom",
        custom={"name": "custom-tool", "input": "some input"},
    )


def _chunk(
    *,
    content: str | None = None,
    reasoning_content: str | None = None,
    reasoning: str | None = None,
    tool_calls: list[ChoiceDeltaToolCall] | None = None,
    usage: CompletionUsage | None = None,
) -> ChatCompletionChunk:
    delta_kwargs: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning_content is not None:
        delta_kwargs["reasoning_content"] = reasoning_content
    if reasoning is not None:
        delta_kwargs["reasoning"] = reasoning
    if tool_calls is not None:
        delta_kwargs["tool_calls"] = tool_calls
    return ChatCompletionChunk(
        id="chunk-test",
        choices=[
            ChunkChoice(
                index=0,
                delta=ChoiceDelta(**delta_kwargs),
                finish_reason=None,
            )
        ],
        created=0,
        model="test-model",
        object="chat.completion.chunk",
        usage=usage,
    )


def _usage_chunk(prompt: int, completion: int) -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id="usage-test",
        choices=[],
        created=0,
        model="test-model",
        object="chat.completion.chunk",
        usage=CompletionUsage(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
        ),
    )


def _delta_tool_call(
    index: int,
    call_id: str | None = None,
    name: str | None = None,
    arguments: str | None = None,
    call_type: str = "function",
) -> ChoiceDeltaToolCall:
    return ChoiceDeltaToolCall.model_construct(
        index=index,
        id=call_id,
        type=call_type,
        function=ChoiceDeltaToolCallFunction(name=name, arguments=arguments),
    )


class FakeCompletions:
    """Returns streamed chunk lists, or single completions on fallback.

    ``responses`` holds one entry per model call: a ``list`` of chunks
    for streaming, or a ``ChatCompletion`` for non-streaming. With
    ``supports_streaming=False`` a streaming request raises TypeError
    (before consuming a response), forcing the fallback; with
    ``stream_returns_completion=True`` a streaming request returns a
    single completion instead of a stream.
    """

    def __init__(
        self,
        responses: list[Any],
        *,
        supports_streaming: bool = True,
        stream_returns_completion: bool = False,
    ) -> None:
        self._responses = list(responses)
        self._supports_streaming = supports_streaming
        self._stream_returns_completion = stream_returns_completion
        self.calls: list[dict[str, Any]] = []

    def create(  # noqa: PLR0913
        self,
        *,
        model: str,
        messages: Iterable[ChatCompletionMessageParam],
        tools: Iterable[ChatCompletionToolUnionParam] | None = None,
        stream: bool = False,
        stream_options: dict[str, Any] | None = None,
        timeout: float | None = None,
        reasoning_effort: str | None = None,
    ) -> Any:  # noqa: ANN401
        self.calls.append(
            {
                "model": model,
                "messages": list(messages),
                "tools": None if tools is None else list(tools),
                "stream": stream,
                "stream_options": stream_options,
                "timeout": timeout,
                "reasoning_effort": reasoning_effort,
            },
        )
        if stream and not self._supports_streaming:
            raise TypeError("unexpected keyword argument 'stream'")
        if not self._responses:
            pytest.fail("FakeCompletions ran out of responses")
        item = self._responses.pop(0)
        if stream and not self._stream_returns_completion:
            return iter(item)
        return item


class _OverflowCompletions(FakeCompletions):
    """Like :class:`FakeCompletions`, but raises a context-length 400
    on the first ``overflow_on_call``-th call (0-based) instead of
    returning a response — replaying the crash in fail/fail.log."""

    def __init__(self, responses: list[Any], *, overflow_on_call: int) -> None:
        super().__init__(responses)
        self._overflow_on_call = overflow_on_call
        self._overflowed = False

    def create(self, **kwargs: Any) -> Any:  # noqa: ANN401
        if not self._overflowed and len(self.calls) == self._overflow_on_call:
            self._overflowed = True
            raise _context_length_error()
        return super().create(**kwargs)


class _ContextOverflowClient:
    def __init__(self, responses: list[Any], *, overflow_on_call: int) -> None:
        self.completions = _OverflowCompletions(
            responses, overflow_on_call=overflow_on_call
        )
        self._chat = FakeChat(self.completions)

    @property
    def chat(self) -> FakeChat:
        return self._chat


class FakeChat:
    def __init__(self, completions: FakeCompletions) -> None:
        self._completions = completions

    @property
    def completions(self) -> FakeCompletions:
        return self._completions


class FakeChatClient:
    def __init__(
        self,
        responses: list[Any],
        *,
        supports_streaming: bool = True,
        stream_returns_completion: bool = False,
    ) -> None:
        self.completions = FakeCompletions(
            responses,
            supports_streaming=supports_streaming,
            stream_returns_completion=stream_returns_completion,
        )
        self._chat = FakeChat(self.completions)

    @property
    def chat(self) -> FakeChat:
        return self._chat


class FakeModels:
    def __init__(
        self,
        response: object,
        *,
        error: BaseException | None = None,
    ) -> None:
        self._response = response
        self._error = error
        self.list_calls = 0

    def list(self) -> object:
        self.list_calls += 1
        if self._error is not None:
            raise self._error
        return self._response


class FakeModelsClient:
    def __init__(
        self,
        response: object,
        *,
        error: BaseException | None = None,
    ) -> None:
        self._models = FakeModels(response, error=error)

    @property
    def models(self) -> FakeModels:
        return self._models


def _patch_execute_tool(
    monkeypatch: pytest.MonkeyPatch,
    result: str = "tool-output",
) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_execute_tool(name: str, args: dict[str, Any]) -> str:
        calls.append((name, args))
        return result

    monkeypatch.setattr("coding_harness.agent.execute_tool", fake_execute_tool)
    return calls


def _shell_stream(call_id: str, command: str) -> list[Any]:
    """A one-chunk streamed response requesting one ``run_shell`` call."""
    return [
        _chunk(
            tool_calls=[
                _delta_tool_call(
                    0,
                    call_id=call_id,
                    name="run_shell",
                    arguments=json.dumps({"command": command}),
                ),
            ],
        ),
    ]


def _install_fake_client(
    monkeypatch: pytest.MonkeyPatch,
    created: list[dict[str, str]],
    *,
    response: object,
    error: BaseException | None = None,
) -> FakeModelsClient:
    client = FakeModelsClient(response, error=error)

    def fake_openai(*, base_url: str, api_key: str) -> FakeModelsClient:
        created.append({"base_url": base_url, "api_key": api_key})
        return client

    monkeypatch.setattr("coding_harness.cli.OpenAI", fake_openai)
    return client


def _patch_warn(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    seen: list[Any] = []

    def fake_warn(console: Console) -> bool:
        seen.append(console)
        return False

    monkeypatch.setattr("coding_harness.cli.warn_if_not_in_docker", fake_warn)
    return seen


def _patch_run_agent(
    monkeypatch: pytest.MonkeyPatch,
    calls: list[dict[str, Any]],
) -> None:
    def fake_run_agent(  # noqa: PLR0913
        client: object,
        model: str,
        task: str,
        *,
        step_timeout: float | None = None,
        console: object = None,
        context_limit: int | None = None,
        session: object = None,
        initial_messages: object = None,
        resume: bool = False,
        reasoning_effort: str = "high",
    ) -> None:
        calls.append(
            {
                "client": client,
                "model": model,
                "task": task,
                "step_timeout": step_timeout,
                "console": console,
                "context_limit": context_limit,
                "session": session,
                "initial_messages": initial_messages,
                "resume": resume,
                "reasoning_effort": reasoning_effort,
            },
        )

    monkeypatch.setattr("coding_harness.cli.run_agent", fake_run_agent)


# --- tools / execute_tool --------------------------------------------------


def test_tools_advertises_all_tools() -> None:
    assert [cast("dict[str, Any]", t)["function"]["name"] for t in tools] == [
        "run_shell",
        "read_file",
        "write_file",
        "edit_file",
    ]
    assert all(t["type"] == "function" for t in tools)
    by_name = {
        cast("dict[str, Any]", t)["function"]["name"]: cast("dict[str, Any]", t)[
            "function"
        ]["parameters"]["required"]
        for t in tools
    }
    assert by_name == {
        "run_shell": ["command"],
        "read_file": ["path"],
        "write_file": ["path", "content"],
        "edit_file": ["path", "old_text", "new_text"],
    }
    assert tools is tool_module.tools
    assert execute_tool is tool_module.execute_tool

    assert MAX_TOOL_LINES == 50
    assert DEFAULT_STEP_TIMEOUT == 3600.0
    assert DEFAULT_REASONING_EFFORT == "high"
    assert REASONING_EFFORTS == ("low", "medium", "high", "xhigh")
    assert RETRY_DELAYS == (5.0, 15.0, 60.0, 240.0)


def test_execute_tool_run_shell_stdout_and_stderr() -> None:
    result = execute_tool(
        "run_shell",
        {"command": "printf 'out\\n'; printf 'err\\n' >&2"},
    )
    assert result == "exit code: 0\nSTDOUT:\nout\n\nSTDERR:\nerr\n"


def test_execute_tool_run_shell_echo() -> None:
    assert execute_tool("run_shell", {"command": "echo hello"}) == (
        "exit code: 0\nSTDOUT:\nhello\n\nSTDERR:\n"
    )


def test_execute_tool_unknown_tool() -> None:
    assert execute_tool("nope", {}) == "Unknown tool: nope"


def test_execute_tool_missing_command_is_reported() -> None:
    assert execute_tool("run_shell", {}).startswith(
        "Error executing run_shell: ",
    )


def test_execute_tool_non_string_command_is_reported() -> None:
    assert execute_tool("run_shell", {"command": 42}).startswith(
        "Error executing run_shell: ",
    )


def test_execute_tool_reports_spawn_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_popen(*_args: object, **_kwargs: object) -> object:
        raise OSError("no such binary")

    monkeypatch.setattr("subprocess.Popen", fake_popen)
    assert execute_tool("run_shell", {"command": "sleep 999"}).startswith(
        "Error executing run_shell: ",
    )


# --- parse_args ------------------------------------------------------------


def test_parse_args_defaults() -> None:
    args = parse_args([])
    assert args.base_url == DEFAULT_BASE_URL
    assert args.model is None
    assert args.step_timeout == DEFAULT_STEP_TIMEOUT == 3600.0
    assert args.reasoning_effort == "high"
    assert args.prompt is None
    assert args.init is False


def test_parse_args_prompt() -> None:
    assert parse_args(["--prompt", "Do the thing."]).prompt == "Do the thing."
    assert parse_args(["--prompt", ""]).prompt == ""


def test_parse_args_init() -> None:
    args = parse_args(["--init"])
    assert args.init is True
    assert args.prompt is None


@pytest.mark.parametrize(
    "argv",
    [
        ["--init", "--prompt", "Do the thing."],
        ["--prompt", "Do the thing.", "--init"],
    ],
)
def test_parse_args_init_and_prompt_conflict_exits_two(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        parse_args(argv)
    assert excinfo.value.code == 2


def test_parse_args_step_timeout() -> None:
    assert parse_args(["--step-timeout", "42"]).step_timeout == 42.0
    assert parse_args(["--step_timeout", "7.5"]).step_timeout == 7.5
    assert parse_args(["--step-timeout", "0"]).step_timeout == 0.0


def test_parse_args_step_timeout_non_numeric_exits_two() -> None:
    with pytest.raises(SystemExit) as excinfo:
        parse_args(["--step-timeout", "soon"])
    assert excinfo.value.code == 2


@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh"])
def test_parse_args_reasoning_effort(effort: str) -> None:
    assert parse_args(["--reasoning-effort", effort]).reasoning_effort == effort


def test_parse_args_reasoning_effort_invalid_exits_two() -> None:
    with pytest.raises(SystemExit) as excinfo:
        parse_args(["--reasoning-effort", "ultra"])
    assert excinfo.value.code == 2


def test_parse_args_explicit() -> None:
    args = parse_args(["--base-url", "http://example.test/v1", "--model", "m1"])
    assert args.base_url == "http://example.test/v1"
    assert args.model == "m1"


def test_parse_args_base_url_underscore_alias() -> None:
    args = parse_args(["--base_url", "http://example.test/v2"])
    assert args.base_url == "http://example.test/v2"


def test_parse_args_help_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        parse_args(["--help"])
    assert excinfo.value.code == 0
    assert "usage" in capsys.readouterr().out


def test_parse_args_unknown_option_exits_two() -> None:
    with pytest.raises(SystemExit) as excinfo:
        parse_args(["--nope"])
    assert excinfo.value.code == 2


# --- _model_id / resolve_model ---------------------------------------------


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        ({"id": "dict-id"}, "dict-id"),
        ({"name": "no-id"}, None),
        (SimpleNamespace(id="obj-id"), "obj-id"),
        (SimpleNamespace(), None),
        (object(), None),
    ],
)
def test_model_id(entry: object, expected: str | None) -> None:
    assert _model_id(entry) == expected


def test_resolve_model_returns_explicit_model_without_listing() -> None:
    client = FakeModelsClient(
        SimpleNamespace(data=[]),
        error=RuntimeError("must not be called"),
    )
    assert resolve_model(client, "explicit") == "explicit"
    assert client.models.list_calls == 0


def test_resolve_model_uses_first_sdk_model() -> None:
    client = FakeModelsClient(
        SimpleNamespace(
            data=[SimpleNamespace(id="first"), SimpleNamespace(id="second")],
        ),
    )
    assert resolve_model(client) == "first"


def test_resolve_model_uses_first_dict_model() -> None:
    client = FakeModelsClient({"data": [{"id": "dict-model"}]})
    assert resolve_model(client) == "dict-model"


@pytest.mark.parametrize(
    "response",
    [
        SimpleNamespace(data=None),
        SimpleNamespace(data=[]),
        {"data": []},
        {"data": None},
    ],
)
def test_resolve_model_empty_list_raises(response: object) -> None:
    with pytest.raises(RuntimeError, match="No models available"):
        resolve_model(FakeModelsClient(response))


@pytest.mark.parametrize(
    "response",
    [
        SimpleNamespace(data=[SimpleNamespace()]),
        SimpleNamespace(data=[SimpleNamespace(id="")]),
        {"data": [{}]},
        {"data": [{"id": ""}]},
    ],
)
def test_resolve_model_first_model_without_id_raises(response: object) -> None:
    with pytest.raises(RuntimeError, match="has no id"):
        resolve_model(FakeModelsClient(response))


def test_resolve_model_wraps_list_errors() -> None:
    cause = ValueError("boom")
    client = FakeModelsClient(SimpleNamespace(data=[]), error=cause)
    with pytest.raises(RuntimeError, match="Failed to list models") as excinfo:
        resolve_model(client)
    assert excinfo.value.__cause__ is cause


# --- _extract_usage / _context_length_from_entry / resolve_context_limit ---


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            SimpleNamespace(
                usage=CompletionUsage(
                    prompt_tokens=10,
                    completion_tokens=5,
                    total_tokens=15,
                ),
            ),
            15,
        ),
        (
            SimpleNamespace(
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            ),
            15,
        ),
        (SimpleNamespace(usage={"prompt_tokens": 10}), 10),
        (SimpleNamespace(usage={"completion_tokens": 7}), 7),
        (SimpleNamespace(usage={"total_tokens": 42}), 42),
        (SimpleNamespace(usage=SimpleNamespace(prompt_tokens=3)), 3),
        (
            SimpleNamespace(
                usage=SimpleNamespace(total_tokens=True, prompt_tokens=5),
            ),
            5,
        ),
        (SimpleNamespace(usage=None), None),
        (SimpleNamespace(), None),
    ],
)
def test_extract_usage(source: object, expected: int | None) -> None:
    assert _extract_usage(source) == expected


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        ({"id": "m", "context_length": 128000}, 128000),
        ({"id": "m", "max_context_length": 64000}, 64000),
        ({"id": "m", "max_model_len": 32000}, 32000),
        ({"id": "m", "context_window": 16000}, 16000),
        ({"id": "m", "n_ctx": 8000}, 8000),
        ({"id": "m", "meta": {"n_ctx": 4096}}, 4096),
        ({"id": "m", "meta": {"n_ctx_train": 2048}}, 2048),
        ({"id": "m", "meta": {"n_ctx": 0, "n_ctx_train": 1024}}, 1024),
        (SimpleNamespace(id="m", context_length=12345), 12345),
        (SimpleNamespace(id="m", meta={"n_ctx": 999}), 999),
        ({"id": "m"}, None),
        ({"id": "m", "meta": {}}, None),
        ({"id": "m", "meta": {"n_ctx": 0}}, None),
        ({"id": "m", "context_length": 0}, None),
        ({"id": "m", "context_length": "big"}, None),
        (SimpleNamespace(id="m"), None),
    ],
)
def test_context_length_from_entry(entry: object, expected: int | None) -> None:
    assert _context_length_from_entry(entry) == expected


def test_resolve_context_limit_prefers_matching_model() -> None:
    client = FakeModelsClient(
        SimpleNamespace(
            data=[
                SimpleNamespace(id="other", context_length=111),
                SimpleNamespace(id="target", context_length=222),
            ],
        ),
    )
    assert resolve_context_limit(client, "target") == 222
    assert resolve_context_limit(client, "missing") == 111
    assert resolve_context_limit(client) == 111


def test_resolve_context_limit_matching_model_without_limit() -> None:
    client = FakeModelsClient(
        SimpleNamespace(
            data=[
                SimpleNamespace(id="target"),
                SimpleNamespace(id="other", context_length=111),
            ],
        ),
    )
    assert resolve_context_limit(client, "target") is None


def test_resolve_context_limit_no_entry_advertises_a_limit() -> None:
    client = FakeModelsClient(
        SimpleNamespace(data=[SimpleNamespace(id="m"), SimpleNamespace(id="n")]),
    )
    assert resolve_context_limit(client, "missing") is None
    assert resolve_context_limit(client) is None


def test_resolve_context_limit_dict_response() -> None:
    client = FakeModelsClient({"data": [{"id": "m", "context_length": 777}]})
    assert resolve_context_limit(client, "m") == 777


@pytest.mark.parametrize(
    "response",
    [
        SimpleNamespace(data=None),
        SimpleNamespace(data=[]),
        {"data": []},
        object(),
    ],
)
def test_resolve_context_limit_unknown(response: object) -> None:
    assert resolve_context_limit(FakeModelsClient(response)) is None


def test_resolve_context_limit_list_error_is_none() -> None:
    client = FakeModelsClient(SimpleNamespace(data=[]), error=ValueError("boom"))
    assert resolve_context_limit(client) is None


def test_resolve_context_limit_without_models_namespace() -> None:
    assert resolve_context_limit(cast("Any", SimpleNamespace())) is None


# --- _accumulate_tool_call -------------------------------------------------


def test_accumulate_tool_call_fragments() -> None:
    by_index: dict[int, _ToolCall] = {}
    _accumulate_tool_call(
        by_index,
        SimpleNamespace(index=0, id="c1", type="function", function=None),
    )
    _accumulate_tool_call(
        by_index,
        SimpleNamespace(
            index=0,
            id=None,
            type=None,
            function=SimpleNamespace(name="run_shell", arguments='{"command": '),
        ),
    )
    _accumulate_tool_call(
        by_index,
        SimpleNamespace(
            index=0,
            function=SimpleNamespace(name=None, arguments='"echo hi"}'),
        ),
    )
    assert by_index[0].id == "c1"
    assert by_index[0].name == "run_shell"
    assert by_index[0].arguments == '{"command": "echo hi"}'


def test_accumulate_tool_call_non_int_index_defaults_to_zero() -> None:
    by_index: dict[int, _ToolCall] = {}
    _accumulate_tool_call(
        by_index,
        SimpleNamespace(index="0", function=SimpleNamespace(name="x")),
    )
    _accumulate_tool_call(
        by_index,
        SimpleNamespace(index=True, function=SimpleNamespace(arguments="{}")),
    )
    assert list(by_index) == [0]
    assert by_index[0].name == "x"
    assert by_index[0].arguments == "{}"


# --- run_agent (streaming) -------------------------------------------------


def test_run_agent_finishes_without_tool_calls(
    capsys: pytest.CaptureFixture[str],
) -> None:
    client = FakeChatClient(
        [[_chunk(content="All "), _chunk(content="done.")]],
    )
    run_agent(client, "test-model", "Do the thing.")
    out = capsys.readouterr().out
    assert "All done." in out
    assert "Step 1 · context: unknown" in out
    assert len(client.completions.calls) == 1
    assert client.completions.calls[0]["model"] == "test-model"
    assert client.completions.calls[0]["stream"] is True
    assert client.completions.calls[0]["stream_options"] == {"include_usage": True}
    assert client.completions.calls[0]["reasoning_effort"] == "high"
    assert client.completions.calls[0]["messages"] == [
        {"role": "system", "content": ""},
        {"role": "user", "content": "Do the thing."},
    ]


def test_run_agent_executes_streamed_tool_call_split_across_chunks(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls = _patch_execute_tool(monkeypatch)
    client = FakeChatClient(
        [
            [
                _chunk(
                    tool_calls=[
                        _delta_tool_call(
                            0,
                            call_id="call-1",
                            name="run_shell",
                            arguments='{"command": ',
                        ),
                    ],
                ),
                _chunk(
                    tool_calls=[
                        _delta_tool_call(0, arguments='"echo hello"}'),
                    ],
                ),
            ],
            [_chunk(content="Finished.")],
        ],
    )
    run_agent(client, "test-model", "task")
    assert calls == [("run_shell", {"command": "echo hello"})]
    assert len(client.completions.calls) == 2
    assistant = client.completions.calls[1]["messages"][-2]
    assert assistant["tool_calls"] == [
        {
            "id": "call-1",
            "type": "function",
            "function": {"name": "run_shell", "arguments": '{"command": "echo hello"}'},
        },
    ]
    assert client.completions.calls[1]["messages"][-1] == {
        "role": "tool",
        "tool_call_id": "call-1",
        "content": "tool-output",
    }
    out = capsys.readouterr().out
    assert "Step 1 · run_shell" in out
    assert '"command": "echo hello"' in out
    assert "Finished." in out


def test_run_agent_executes_multiple_tool_calls_in_index_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _patch_execute_tool(monkeypatch)
    client = FakeChatClient(
        [
            [
                _chunk(
                    tool_calls=[
                        _delta_tool_call(
                            1,
                            call_id="call-2",
                            name="run_shell",
                            arguments='{"command": "b"}',
                        ),
                        _delta_tool_call(
                            0,
                            call_id="call-1",
                            name="run_shell",
                            arguments='{"command": "a"}',
                        ),
                    ],
                ),
            ],
            [_chunk(content="done")],
        ],
    )
    run_agent(client, "test-model", "task")
    assert calls == [
        ("run_shell", {"command": "a"}),
        ("run_shell", {"command": "b"}),
    ]
    messages = client.completions.calls[1]["messages"]
    assert messages[-2]["tool_call_id"] == "call-1"
    assert messages[-1]["tool_call_id"] == "call-2"


def test_run_agent_skips_non_function_streamed_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _patch_execute_tool(monkeypatch)
    client = FakeChatClient(
        [
            [
                _chunk(
                    tool_calls=[
                        _delta_tool_call(
                            0,
                            call_id="custom-1",
                            name="custom-tool",
                            arguments="{}",
                            call_type="custom",
                        ),
                    ],
                ),
            ],
            [_chunk(content="done")],
        ],
    )
    run_agent(client, "test-model", "task")
    assert calls == []
    assert len(client.completions.calls) == 2


def test_run_agent_reports_unknown_tool_from_real_execute_tool() -> None:
    client = FakeChatClient(
        [
            [
                _chunk(
                    tool_calls=[
                        _delta_tool_call(
                            0,
                            call_id="call-9",
                            name="nope",
                            arguments="{}",
                        ),
                    ],
                ),
            ],
            [_chunk(content="done")],
        ],
    )
    run_agent(client, "test-model", "task")
    assert client.completions.calls[1]["messages"][-1] == {
        "role": "tool",
        "tool_call_id": "call-9",
        "content": "Unknown tool: nope",
    }


def test_run_agent_sends_reasoning_effort_on_every_request() -> None:
    client = FakeChatClient(
        [
            _shell_stream("1", "x"),
            [_chunk(content="All done.")],
        ],
    )
    run_agent(client, "test-model", "task", reasoning_effort="xhigh")
    assert [call["reasoning_effort"] for call in client.completions.calls] == [
        "xhigh",
        "xhigh",
    ]


def test_request_response_sends_reasoning_effort_on_fallback_and_retry() -> None:
    completions = _FlakyCompletions(
        [TypeError("no stream"), _conn_error()],
        _completion(content="ok after retry"),
    )
    sleeps: list[float] = []
    result = _request_response(
        _FlakyClient(completions),
        "m",
        [],
        sleep=sleeps.append,
        reasoning_effort="low",
    )
    assert result.choices[0].message.content == "ok after retry"
    assert [c["stream"] for c in completions.calls] == [True, False, True]
    assert [c["reasoning_effort"] for c in completions.calls] == ["low"] * 3


def test_request_response_without_reasoning_effort_sends_none() -> None:
    completions = _FlakyCompletions([], iter([_chunk(content="ok")]))
    _request_response(_FlakyClient(completions), "m", [], sleep=lambda _s: None)
    assert completions.calls == [{"stream": True, "reasoning_effort": None}]


def test_run_agent_has_no_step_cap(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """There is no MAX_STEPS: the loop runs until the model stops."""
    calls = _patch_execute_tool(monkeypatch)
    client = FakeChatClient(
        [
            _shell_stream("1", "x"),
            _shell_stream("2", "y"),
            _shell_stream("3", "z"),
            [_chunk(content="All done.")],
        ],
    )
    run_agent(client, "test-model", "task")
    assert len(calls) == 3
    assert len(client.completions.calls) == 4
    out = capsys.readouterr().out
    assert "All done." in out
    assert "maximum steps" not in out.lower()


def test_run_agent_empty_stream_is_an_empty_response(
    capsys: pytest.CaptureFixture[str],
) -> None:
    client = FakeChatClient([[]])
    run_agent(client, "test-model", "task")
    assert "(empty response)" in capsys.readouterr().out
    assert len(client.completions.calls) == 1


def test_run_agent_invalid_json_tool_arguments_feed_back_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _patch_execute_tool(monkeypatch)
    client = FakeChatClient(
        [
            [
                _chunk(
                    tool_calls=[
                        _delta_tool_call(
                            0,
                            call_id="bad-1",
                            name="run_shell",
                            arguments="{not json",
                        ),
                    ],
                ),
            ],
            [_chunk(content="done")],
        ],
    )
    run_agent(client, "test-model", "task")
    assert calls == []
    tool_message = client.completions.calls[1]["messages"][-1]
    assert tool_message["tool_call_id"] == "bad-1"
    assert tool_message["content"].startswith(
        "Error executing run_shell: invalid tool-call arguments",
    )
    assert "{not json" in tool_message["content"]
    assert "JSON" in tool_message["content"]


def test_run_agent_huge_invalid_arguments_are_truncated() -> None:
    # A truncated 155k-character write_file body must not be echoed
    # back verbatim: the error fed to the model is capped like any
    # other tool result, while the assistant message is sanitised.
    monkeypatch_client = FakeChatClient(
        [
            [
                _chunk(
                    tool_calls=[
                        _delta_tool_call(
                            0,
                            call_id="huge-1",
                            name="write_file",
                            arguments='{"path": "/tmp/x", "content": "' + "y" * 100000,
                        ),
                    ],
                ),
            ],
            [_chunk(content="done")],
        ],
    )
    run_agent(monkeypatch_client, "test-model", "task")
    sent = monkeypatch_client.completions.calls[1]["messages"]
    assert sent[-1]["content"].startswith(
        "Error executing write_file: invalid tool-call arguments"
    )
    assert len(sent[-1]["content"]) < 100000
    assert "truncated" in sent[-1]["content"]
    stored = sent[2]["tool_calls"][0]["function"]["arguments"]
    assert len(stored) < 1000


def test_run_agent_non_dict_json_tool_arguments_are_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _patch_execute_tool(monkeypatch)
    client = FakeChatClient(
        [
            [
                _chunk(
                    tool_calls=[
                        _delta_tool_call(
                            0,
                            call_id="arr-1",
                            name="run_shell",
                            arguments='["not", "an", "object"]',
                        ),
                    ],
                ),
            ],
            [_chunk(content="done")],
        ],
    )
    run_agent(client, "test-model", "task")
    assert calls == []
    assert client.completions.calls[1]["messages"][-1]["content"].startswith(
        "Error executing run_shell: invalid tool-call arguments",
    )


# --- run_with_timeout / step timeout ------------------------------------------


def test_run_with_timeout_returns_result_and_kwargs() -> None:
    def add(a: int, b: int, *, scale: int = 1) -> int:
        return (a + b) * scale

    assert run_with_timeout(add, (2, 3), {"scale": 4}, timeout=5) == 20
    assert run_with_timeout(add, (2, 3), timeout=0) == 5
    assert run_with_timeout(add, (2, 3), timeout=None) == 5


def test_run_with_timeout_propagates_exceptions() -> None:
    def boom() -> None:
        raise ValueError("nope")

    with pytest.raises(ValueError, match="nope"):
        run_with_timeout(boom, timeout=5)


def test_run_with_timeout_raises_step_timeout_error() -> None:
    def slow() -> str:
        time.sleep(5)
        return "too late"

    with pytest.raises(StepTimeoutError, match="step timeout"):
        run_with_timeout(slow, timeout=0.2)


def test_execute_tool_calls_step_timeout_is_fed_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def slow_execute_tool(_name: str, _args: dict[str, Any]) -> str:
        time.sleep(5)
        return "too late"

    monkeypatch.setattr("coding_harness.agent.execute_tool", slow_execute_tool)
    messages: list[ChatCompletionMessageParam] = []
    _execute_tool_calls(
        make_console(file=StringIO(), width=80),
        1,
        [
            _ToolCall(
                id="1",
                type="function",
                name="run_shell",
                arguments='{"command": "sleep 999"}',
            ),
        ],
        messages,
        step_timeout=0.2,
    )
    assert str(messages[-1]["content"]).startswith(
        "Error executing run_shell: step exceeded the 0.2s step timeout",
    )


def test_run_agent_step_timeout_stops_the_run(
    capsys: pytest.CaptureFixture[str],
) -> None:
    class SlowClient:
        @property
        def chat(self) -> Any:  # noqa: ANN401
            def create(**_kwargs: Any) -> Any:  # noqa: ANN401
                time.sleep(5)
                return iter([_chunk(content="too late")])

            return SimpleNamespace(completions=SimpleNamespace(create=create))

    run_agent(SlowClient(), "test-model", "task", step_timeout=0.2)
    out = capsys.readouterr().out
    assert "[Stopped]" in out
    assert "step timeout" in out


def test_run_agent_stalled_stream_times_out(capsys: pytest.CaptureFixture[str]) -> None:
    class StallingStream:
        def __iter__(self) -> Any:  # noqa: ANN401
            yield _chunk(content="first")
            time.sleep(5)
            yield _chunk(content="second")

    class StallingClient:
        @property
        def chat(self) -> Any:  # noqa: ANN401
            return SimpleNamespace(
                completions=SimpleNamespace(create=lambda **_kwargs: StallingStream()),
            )

    run_agent(StallingClient(), "test-model", "task", step_timeout=0.2)
    out = capsys.readouterr().out
    assert "[Stopped]" in out
    assert "step timeout" in out


def test_consume_stream_deadline_raises() -> None:
    def stream() -> Any:  # noqa: ANN401
        yield _chunk(content="first")
        time.sleep(0.2)
        yield _chunk(content="second")

    with pytest.raises(StepTimeoutError):
        _consume_stream(
            make_console(file=StringIO(), width=80),
            stream(),
            deadline=time.monotonic() + 0.05,
        )


def test_run_agent_shows_intermediate_content_and_reasoning() -> None:
    stream = StringIO()
    console = make_console(
        file=stream,
        force_terminal=True,
        width=80,
    )
    client = FakeChatClient(
        [
            [
                _chunk(reasoning_content="thinking about it"),
                _chunk(content="Working on it."),
                _chunk(
                    tool_calls=[
                        _delta_tool_call(
                            0,
                            call_id="1",
                            name="run_shell",
                            arguments='{"command": "x"}',
                        ),
                    ],
                ),
            ],
            [_chunk(content="All done.")],
        ],
    )
    run_agent(client, "test-model", "task", console=console)
    output = stream.getvalue()
    assert "thinking about it" in output
    assert "Working on it." in output
    assert "All done." in output
    assert "\x1b[38;5;208m" in output
    assert "\x1b[91m" not in output
    assert "\x1b[95m" in output


def test_run_agent_reasoning_attribute_variant() -> None:
    stream = StringIO()
    console = make_console(file=stream, width=80)
    client = FakeChatClient(
        [
            [
                _chunk(reasoning="reasoning field"),
                _chunk(content="ok"),
            ],
        ],
    )
    run_agent(client, "test-model", "task", console=console)
    assert "reasoning field" in stream.getvalue()


def test_run_agent_context_usage_appears_in_next_step_header(
    capsys: pytest.CaptureFixture[str],
) -> None:
    client = FakeChatClient(
        [
            [
                _chunk(
                    tool_calls=[
                        _delta_tool_call(
                            0,
                            call_id="1",
                            name="run_shell",
                            arguments='{"command": "x"}',
                        ),
                    ],
                ),
                _usage_chunk(200, 50),
            ],
            [_chunk(content="done")],
        ],
    )
    run_agent(client, "test-model", "task", context_limit=1000)
    out = capsys.readouterr().out
    assert "Step 1 · context: ?/1000" in out
    assert "Step 2 · context: 250/1000 (25.0%)" in out


# --- run_agent (spinner covers the whole wait) ------------------------------


def test_run_agent_spinner_stays_open_while_stream_is_consumed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model spinner must span stream consumption, not just ``create``.

    A streaming ``create`` returns as soon as the response headers
    arrive; the wait that matters is reading the chunks. Timing only
    ``create`` leaves the spinner stuck at ``0.0s`` for the whole
    response, so the spinner is recorded as open while the stream is
    being consumed here.
    """
    spinner_open = False

    @contextmanager
    def fake_spinner(
        _console: Console, label: str, *, total: float | None = None
    ) -> Generator[None, None, None]:
        nonlocal spinner_open
        assert label == "Waiting for the model…"
        assert total == DEFAULT_STEP_TIMEOUT
        spinner_open = True
        try:
            yield
        finally:
            spinner_open = False

    monkeypatch.setattr("coding_harness.agent.elapsed_spinner", fake_spinner)

    class SlowStream:
        def __iter__(self) -> Generator[ChatCompletionChunk, None, None]:
            assert spinner_open, "stream consumed after the spinner closed"
            yield _chunk(content="done")

    class SlowClient:
        @property
        def chat(self) -> Any:  # noqa: ANN401
            return SimpleNamespace(
                completions=SimpleNamespace(create=lambda **_kwargs: SlowStream()),
            )

    run_agent(SlowClient(), "test-model", "task")
    assert spinner_open is False


def test_run_agent_spinner_counts_while_first_chunk_is_waited_for() -> None:
    """A slow first chunk must be timed by the real spinner, not 0.0s only.

    ``create`` returns immediately here; the wait happens when the
    first chunk is read. The spinner is therefore held across
    consumption and the terminal shows seconds beyond ``0.0s``.
    """
    stream = StringIO()
    console = make_console(file=stream, force_terminal=True, width=80)

    class SlowStream:
        def __iter__(self) -> Generator[ChatCompletionChunk, None, None]:
            time.sleep(1.25)
            yield _chunk(content="done")

    class SlowClient:
        @property
        def chat(self) -> Any:  # noqa: ANN401
            return SimpleNamespace(
                completions=SimpleNamespace(create=lambda **_kwargs: SlowStream()),
            )

    run_agent(SlowClient(), "test-model", "task", console=console)
    output = stream.getvalue()
    pairs = [
        (float(elapsed), float(remaining))
        for elapsed, remaining in re.findall(r"(\d+\.\d)s / (\d+\.\d)s", output)
    ]
    assert pairs, "spinner never rendered a remaining time"
    assert [elapsed for elapsed, _remaining in pairs] == sorted(
        elapsed for elapsed, _remaining in pairs
    )
    assert pairs[-1][0] >= 1.0
    assert pairs[-1][1] <= 3599.0
    assert "done" in output


# --- run_agent (non-streaming fallback) ------------------------------------


# --- _request_response retries -------------------------------------------------


def _api_error(status: int) -> Exception:
    request = httpx.Request("POST", "http://proxy.test/v1/chat/completions")
    return APIStatusError(
        f"status {status}",
        response=httpx.Response(status, request=request),
        body=None,
    )


def _conn_error() -> Exception:
    return APIConnectionError(
        request=httpx.Request("POST", "http://proxy.test/v1/chat/completions"),
    )


class _FlakyCompletions:
    """Raises the queued errors (in order), then returns ``response``."""

    def __init__(self, errors: list[Exception], response: object) -> None:
        self._errors = list(errors)
        self._response = response
        self.calls: list[dict[str, Any]] = []

    def create(  # noqa: PLR0913
        self,
        *,
        model: str,  # noqa: ARG002 -- fake mirrors the SDK signature
        messages: Iterable[ChatCompletionMessageParam],  # noqa: ARG002
        tools: Iterable[ChatCompletionToolUnionParam] | None = None,  # noqa: ARG002
        stream: bool = False,
        stream_options: dict[str, Any] | None = None,  # noqa: ARG002
        timeout: float | None = None,  # noqa: ARG002
        reasoning_effort: str | None = None,
    ) -> Any:  # noqa: ANN401
        self.calls.append({"stream": stream, "reasoning_effort": reasoning_effort})
        if self._errors:
            raise self._errors.pop(0)
        return self._response


class _FlakyClient:
    def __init__(self, completions: _FlakyCompletions) -> None:
        self._completions = completions

    @property
    def chat(self) -> Any:  # noqa: ANN401
        return SimpleNamespace(completions=self._completions)


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (_conn_error(), True),
        (APITimeoutError(request=httpx.Request("POST", "http://x")), True),
        (_api_error(429), True),
        (_api_error(500), True),
        (_api_error(503), True),
        (_api_error(400), False),
        (_api_error(404), False),
        (ValueError("not an API error"), False),
    ],
)
def test_is_transient_error(exc: Exception, expected: bool) -> None:  # noqa: FBT001
    assert _is_transient_error(exc) is expected


def test_is_transient_error_status_without_code() -> None:
    exc = _api_error(200)
    assert isinstance(exc, APIStatusError)
    exc.status_code = cast("Any", None)  # simulate an unknown status code
    assert _is_transient_error(exc) is True


def test_request_response_retries_transient_errors_with_backoff() -> None:
    completions = _FlakyCompletions(
        [_conn_error(), _api_error(503), _api_error(429)],
        iter([_chunk(content="ok")]),
    )
    sleeps: list[float] = []
    result = _request_response(
        _FlakyClient(completions),
        "m",
        [{"role": "user", "content": "hi"}],
        sleep=sleeps.append,
    )
    assert sleeps == [5.0, 15.0, 60.0]
    assert [c["stream"] for c in completions.calls] == [True, True, True, True]
    assert next(iter(result)).choices[0].delta.content == "ok"


def test_request_response_gives_up_after_retry_delays() -> None:
    completions = _FlakyCompletions(
        [_conn_error(), _conn_error(), _conn_error()],
        iter([]),
    )
    sleeps: list[float] = []
    with pytest.raises(APIConnectionError):
        _request_response(
            _FlakyClient(completions),
            "m",
            [],
            sleep=sleeps.append,
            retry_delays=(1.0, 2.0),
        )
    assert sleeps == [1.0, 2.0]
    assert len(completions.calls) == 3


def test_request_response_fallback_permanent_error_raises() -> None:
    completions = _FlakyCompletions(
        [TypeError("no stream"), _api_error(400)],
        iter([]),
    )
    with pytest.raises(APIStatusError):
        _request_response(_FlakyClient(completions), "m", [], sleep=lambda _s: None)
    assert [c["stream"] for c in completions.calls] == [True, False]


def test_request_response_fallback_non_api_error_raises() -> None:
    completions = _FlakyCompletions(
        [TypeError("no stream"), ValueError("fallback also broke")],
        iter([]),
    )
    with pytest.raises(ValueError, match="fallback also broke"):
        _request_response(_FlakyClient(completions), "m", [], sleep=lambda _s: None)


def test_request_response_permanent_error_raises_immediately() -> None:
    completions = _FlakyCompletions([_api_error(400)], iter([]))
    sleeps: list[float] = []
    with pytest.raises(APIStatusError):
        _request_response(
            _FlakyClient(completions),
            "m",
            [],
            sleep=sleeps.append,
        )
    assert sleeps == []
    assert len(completions.calls) == 1


def test_request_response_non_api_error_without_delays_raises() -> None:
    """A streaming rejection with no retries left goes straight to fallback."""
    completions = _FlakyCompletions([TypeError("no stream")], _completion(content="ok"))
    result = _request_response(
        _FlakyClient(completions),
        "m",
        [],
        sleep=lambda _s: None,
        retry_delays=(),
    )
    assert result.choices[0].message.content == "ok"


def test_request_response_transient_error_exhausts_and_raises_last() -> None:
    completions = _FlakyCompletions([_conn_error()], iter([]))
    with pytest.raises(APIConnectionError):
        _request_response(
            _FlakyClient(completions),
            "m",
            [],
            sleep=lambda _s: None,
            retry_delays=(),
        )
    assert len(completions.calls) == 1


def test_request_response_non_api_error_falls_back_to_non_streaming() -> None:
    completions = _FlakyCompletions(
        [TypeError("unexpected keyword argument 'stream'")],
        _completion(content="fallback ok"),
    )
    result = _request_response(
        _FlakyClient(completions),
        "m",
        [],
        sleep=lambda _seconds: None,
    )
    assert [c["stream"] for c in completions.calls] == [True, False]
    assert result.choices[0].message.content == "fallback ok"


def test_request_response_fallback_transient_error_is_retried() -> None:
    completions = _FlakyCompletions(
        [TypeError("no stream"), _conn_error()],
        _completion(content="ok after retry"),
    )
    sleeps: list[float] = []
    result = _request_response(
        _FlakyClient(completions),
        "m",
        [],
        sleep=sleeps.append,
    )
    assert sleeps == [5.0]
    assert [c["stream"] for c in completions.calls] == [True, False, True]
    assert result.choices[0].message.content == "ok after retry"


def test_request_response_retries_report_to_console() -> None:
    stream = StringIO()
    completions = _FlakyCompletions([_conn_error()], iter([_chunk(content="ok")]))
    _request_response(
        _FlakyClient(completions),
        "m",
        [],
        console=make_console(file=stream, width=80),
        sleep=lambda _seconds: None,
    )
    assert "retrying in 5s" in stream.getvalue()
    assert RETRY_DELAYS == (5.0, 15.0, 60.0, 240.0)


def _context_length_error() -> APIStatusError:
    """The 400 from fail/fail.log, verbatim in wording."""
    request = httpx.Request("POST", "http://proxy.test/v1/chat/completions")
    return APIStatusError(
        "Error code: 400 - This model's maximum context length is "
        "262144 tokens: the request (288071 tokens) exceeds the "
        "available context size (262144 tokens) and leaves nothing "
        "to generate into; shorten the prompt by at least 25928 tokens",
        response=httpx.Response(400, request=request),
        body=None,
    )


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (_context_length_error(), True),
        (_api_error(400), False),  # a plain 400 is not a context overflow
        (_api_error(500), False),
        (APIConnectionError(request=httpx.Request("POST", "http://x")), False),
        (ValueError("context length"), False),  # only APIStatusError counts
    ],
)
def test_is_context_length_error(exc: Exception, expected: bool) -> None:  # noqa: FBT001
    assert _is_context_length_error(exc) is expected


def test_is_context_length_error_without_status_code() -> None:
    exc = _context_length_error()
    exc.status_code = cast("Any", None)  # simulate an unknown status code
    assert _is_context_length_error(exc) is False


def test_run_agent_compacts_and_retries_after_context_length_400(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Regression for fail/fail.log: one oversized tool result jumped
    the history from 182519 (69.6%, below the 80% trigger) to 288071
    tokens, and the 400 crashed the run. The reported usage lagged
    the tool results, so compaction must be forced and the step
    retried, not only checked on the next step."""
    _patch_execute_tool(monkeypatch, result="out")
    stream = StringIO()
    # Four steps of tool calls (enough middle for compaction), then
    # the proxy rejects the next request as over-long; the
    # compaction call succeeds and the retried step finishes.
    client = _ContextOverflowClient(
        [
            _tool_call_stream("c1", "echo 1", usage=182519),
            _tool_call_stream("c2", "echo 2"),
            _tool_call_stream("c3", "echo 3"),
            _tool_call_stream("c4", "echo 4"),
            _compact_stream(_valid_summary()),
            _final_stream("done"),
        ],
        overflow_on_call=4,
    )
    session = SessionStore(tmp_path / "s.jsonl")
    run_agent(
        client,
        "test-model",
        "task",
        step_timeout=0,
        console=make_console(file=stream, width=200),
        context_limit=262144,
        session=session,
    )
    # The retried step saw the compacted history.
    assert len(client.completions.calls) == 6
    final_messages = client.completions.calls[-1]["messages"]
    assert any(
        isinstance(cast("dict[str, Any]", m).get("content"), str)
        and "[Context compaction summary]"
        in str(
            cast("dict[str, Any]", m).get("content"),
        )
        for m in final_messages
    )
    assert "Context limit exceeded" in stream.getvalue()
    assert [event["type"] for event in session.events].count("compaction") == 1


def test_run_agent_context_length_400_without_context_limit_raises() -> None:
    # Without a known limit there is nothing to compact into, so the
    # 400 must propagate instead of looping. (The rejected call is
    # counted by the fake's ``calls`` only when it returns.)
    client = _ContextOverflowClient([_final_stream("done")], overflow_on_call=0)
    with pytest.raises(APIStatusError):
        run_agent(
            client,
            "test-model",
            "task",
            step_timeout=0,
            console=make_console(file=StringIO(), width=80),
        )
    assert len(client.completions.calls) == 0


def test_run_agent_context_length_400_after_failed_compaction_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Compaction fails (bad summary): the history is unchanged, so a
    # retry would 400 again; the original error must propagate.
    _patch_execute_tool(monkeypatch, result="out")
    client = _ContextOverflowClient(
        [
            _tool_call_stream("c1", "echo 1", usage=182519),
            _tool_call_stream("c2", "echo 2"),
            _tool_call_stream("c3", "echo 3"),
            _tool_call_stream("c4", "echo 4"),
            _compact_stream("not a five-section summary"),
            _compact_stream("still not a five-section summary"),
            _final_stream("done"),
        ],
        overflow_on_call=4,
    )
    with pytest.raises(APIStatusError):
        run_agent(
            client,
            "test-model",
            "task",
            step_timeout=0,
            console=make_console(file=StringIO(), width=80),
            context_limit=262144,
        )
    # Both compaction attempts are spent (first + retry) before the
    # error propagates; no blind retry of the unchanged history.
    assert len(client.completions.calls) == 6


def test_run_agent_other_400_raises_immediately() -> None:
    # A non-context 400 must propagate at once (no compaction, no
    # retry): _request_response raises permanent 400s immediately,
    # and run_agent only recovers context-length rejections.
    completions = _FlakyCompletions([_api_error(400)], iter([]))
    with pytest.raises(APIStatusError):
        run_agent(
            _FlakyClient(completions),
            "test-model",
            "task",
            step_timeout=0,
            console=make_console(file=StringIO(), width=80),
            context_limit=262144,
        )
    assert len(completions.calls) == 1


def test_run_agent_fallback_when_streaming_rejected(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls = _patch_execute_tool(monkeypatch)
    client = FakeChatClient(
        [
            _completion(
                tool_calls=[
                    _function_tool_call(
                        "run_shell",
                        {"command": "echo hello"},
                        "call-1",
                    ),
                ],
            ),
            _completion(content="Finished."),
        ],
        supports_streaming=False,
    )
    run_agent(client, "test-model", "task")
    assert calls == [("run_shell", {"command": "echo hello"})]
    assert client.completions.calls[0]["stream"] is True
    assert client.completions.calls[1]["stream"] is False
    assert "Finished." in capsys.readouterr().out


# --- _execute_tool_calls (no guard) ------------------------------------------


def test_execute_tool_calls_without_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """The guard is optional: without one, calls run unchecked."""
    calls = _patch_execute_tool(monkeypatch)
    messages: list[ChatCompletionMessageParam] = []
    _execute_tool_calls(
        make_console(file=StringIO(), width=80),
        1,
        [
            _ToolCall(
                id="1",
                type="function",
                name="run_shell",
                arguments='{"command": "echo hi"}',
            ),
        ],
        messages,
    )
    assert calls == [("run_shell", {"command": "echo hi"})]
    assert messages == [
        {"role": "tool", "tool_call_id": "1", "content": "tool-output"},
    ]


# --- run_agent (loop guard) --------------------------------------------------


def test_run_agent_blocks_fourth_identical_tool_call(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The fourth almost-identical call is blocked, not executed."""
    calls = _patch_execute_tool(monkeypatch)
    client = FakeChatClient(
        [
            _shell_stream("1", "pytest"),
            _shell_stream("2", "pytest"),
            _shell_stream("3", "pytest"),
            _shell_stream("4", "pytest"),
            [_chunk(content="Steered away.")],
        ],
    )
    run_agent(client, "test-model", "task")
    assert calls == [("run_shell", {"command": "pytest"})] * 3
    # The blocked call feeds a system intervention back to the model.
    last_messages = client.completions.calls[-1]["messages"]
    system = [m for m in last_messages if m["role"] == "system"]
    assert any(
        "LOOP DETECTED" in str(m.get("content"))
        and "Blocked repeated" in str(m.get("content"))
        for m in system
    )
    out = capsys.readouterr().out
    assert "Blocked repeated run_shell call" in out
    assert "Steered away." in out


def test_run_agent_guard_intervention_is_a_red_panel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_execute_tool(monkeypatch)
    stream = StringIO()
    console = make_console(file=stream, force_terminal=True, width=80)
    client = FakeChatClient(
        [
            _shell_stream("1", "pytest"),
            _shell_stream("2", "pytest"),
            _shell_stream("3", "pytest"),
            _shell_stream("4", "pytest"),
            [_chunk(content="done")],
        ],
    )
    run_agent(client, "test-model", "task", console=console)
    output = stream.getvalue()
    assert "Loop detected" in output
    assert "\x1b[31m" in output


def test_run_agent_detects_repeated_error_signature(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Four identical failing results trigger a detection, not a block.

    The commands differ (so the identical-action detector stays
    quiet); only the error signature repeats.
    """
    calls = _patch_execute_tool(
        monkeypatch,
        result="STDOUT:\n\nSTDERR:\nValueError: bad 42\n",
    )
    commands = [
        "pytest",
        "python3 test_app.py",
        "make test",
        "python -m pytest tests/",
    ]
    client = FakeChatClient(
        [_shell_stream(str(i + 1), command) for i, command in enumerate(commands)]
        + [[_chunk(content="Tried a different approach.")]],
    )
    run_agent(client, "test-model", "task")
    # All four ran (error detection does not block); the 4th surfaced
    # the intervention and pruned the repetitive tool results.
    assert len(calls) == 4
    last_messages = client.completions.calls[-1]["messages"]
    assert any(
        m["role"] == "system" and "Same error 4 times in a row" in str(m.get("content"))
        for m in last_messages
    )
    tool_contents = [m.get("content") for m in last_messages if m["role"] == "tool"]
    assert tool_contents.count("[pruned: repeated tool result omitted]") == 3
    assert "STDERR" in str(tool_contents[0])
    out = capsys.readouterr().out
    assert "Same error 4 times in a row" in out


def test_run_agent_detects_state_oscillation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """write_file A -> B -> A is flagged as a state oscillation."""

    # An explicit wide console: the panel names the file, whose
    # ``tmp_path`` is longer under xdist (``popen-gwN/`` suffix), and
    # at a narrow ambient width Rich would wrap the message so the
    # asserted phrase is split across lines.
    stream = StringIO()
    console = make_console(file=stream, width=200)

    def fake_execute_tool(name: str, args: dict[str, Any]) -> str:
        if name == "write_file":
            (tmp_path / "f.txt").write_text(args["content"], encoding="utf-8")
            return "Overwrote"
        return "tool-output"

    monkeypatch.setattr("coding_harness.agent.execute_tool", fake_execute_tool)
    target = str(tmp_path / "f.txt")
    (tmp_path / "f.txt").write_text("A", encoding="utf-8")

    def _write_stream(call_id: str, content: str) -> list[Any]:
        return [
            _chunk(
                tool_calls=[
                    _delta_tool_call(
                        0,
                        call_id=call_id,
                        name="write_file",
                        arguments=json.dumps({"path": target, "content": content}),
                    ),
                ],
            ),
        ]

    client = FakeChatClient(
        [
            _write_stream("1", "B"),
            _write_stream("2", "A"),
            [_chunk(content="Stopped toggling.")],
        ],
    )
    run_agent(client, "test-model", "task", console=console)
    last_messages = client.completions.calls[-1]["messages"]
    assert any(
        m["role"] == "system"
        and "returned to a previous state" in str(m.get("content"))
        for m in last_messages
    )
    assert "returned to a previous state" in stream.getvalue()


def test_run_agent_guard_passes_through_single_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A normal single tool call is unaffected by the guard."""
    calls = _patch_execute_tool(monkeypatch)
    client = FakeChatClient(
        [
            _shell_stream("1", "echo hi"),
            [_chunk(content="done")],
        ],
    )
    run_agent(client, "test-model", "task")
    assert calls == [("run_shell", {"command": "echo hi"})]
    assert not any(
        m["role"] == "system" and "LOOP DETECTED" in str(m.get("content"))
        for m in client.completions.calls[-1]["messages"]
    )


def test_run_agent_fallback_when_stream_returns_single_completion() -> None:
    client = FakeChatClient(
        [_completion(content="All done.")],
        stream_returns_completion=True,
    )
    run_agent(client, "test-model", "task")
    assert len(client.completions.calls) == 1


def test_run_agent_fallback_shows_reasoning_and_usage(
    capsys: pytest.CaptureFixture[str],
) -> None:
    client = FakeChatClient(
        [
            _completion(
                tool_calls=[
                    _function_tool_call("run_shell", {"command": "x"}, "1"),
                ],
                reasoning_content="thinking hard",
                usage=CompletionUsage(
                    prompt_tokens=10,
                    completion_tokens=5,
                    total_tokens=15,
                ),
            ),
            _completion(content="done"),
        ],
        supports_streaming=False,
    )
    run_agent(client, "test-model", "task", context_limit=100)
    out = capsys.readouterr().out
    assert "thinking hard" in out
    assert "Step 2 · context: 15/100 (15.0%)" in out


def test_run_agent_fallback_skips_custom_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _patch_execute_tool(monkeypatch)
    client = FakeChatClient(
        [
            _completion(tool_calls=[_custom_tool_call()]),
            _completion(content="done"),
        ],
        supports_streaming=False,
    )
    run_agent(client, "test-model", "task")
    assert calls == []
    assert len([c for c in client.completions.calls if not c["stream"]]) == 2


def test_handle_completion_rebuilds_message_from_parsed_parts() -> None:
    # The stored assistant message is rebuilt from the parsed
    # tool calls (not a raw model_dump), so a custom tool call
    # never echoes a ``custom`` payload back to the proxy and
    # function calls always carry string arguments.
    console = make_console(file=StringIO(), width=80)
    _content, calls, message, _usage = _handle_completion(
        console, _completion(tool_calls=[_custom_tool_call()])
    )
    assert calls[0].type == "custom"
    assert message == {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "custom-1",
                "type": "custom",
                "function": {"name": None, "arguments": ""},
            }
        ],
    }
    _content, _calls, message, _usage = _handle_completion(
        console,
        _completion(
            content="working",
            tool_calls=[_function_tool_call("run_shell", {"command": "x"}, "7")],
        ),
    )
    assert message == {
        "role": "assistant",
        "content": "working",
        "tool_calls": [
            {
                "id": "7",
                "type": "function",
                "function": {"name": "run_shell", "arguments": '{"command": "x"}'},
            }
        ],
    }
    _content, _calls, message, _usage = _handle_completion(
        console, _completion(content="done")
    )
    assert message == {"role": "assistant", "content": "done"}


def test_run_agent_fallback_empty_tool_calls(
    capsys: pytest.CaptureFixture[str],
) -> None:
    client = FakeChatClient(
        [_completion(content="ok", tool_calls=[])],
        supports_streaming=False,
    )
    run_agent(client, "test-model", "task")
    assert "ok" in capsys.readouterr().out


# --- main ------------------------------------------------------------------


def test_main_uses_first_proxy_model(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    created: list[dict[str, str]] = []
    agent_calls: list[dict[str, Any]] = []
    client = _install_fake_client(
        monkeypatch,
        created,
        response=SimpleNamespace(
            data=[
                SimpleNamespace(id="proxy-model", meta={"n_ctx": 4096}),
            ],
        ),
    )
    warn_calls = _patch_warn(monkeypatch)
    _patch_run_agent(monkeypatch, agent_calls)
    # TASK.md present (and no --prompt): the default task is used.
    (tmp_path / "TASK.md").write_text("Implement the feature.\n", encoding="utf-8")

    assert main([]) == 0
    assert created == [{"base_url": DEFAULT_BASE_URL, "api_key": "ignored-locally"}]
    assert client.models.list_calls == 2
    assert len(warn_calls) == 1
    assert len(agent_calls) == 1
    assert agent_calls[0]["client"] is client
    assert agent_calls[0]["model"] == "proxy-model"
    assert agent_calls[0]["context_limit"] == 4096
    prompt = agent_calls[0]["task"]
    assert "You are proxy-model, an expert senior software engineer." in prompt
    assert f"Current directory: {tmp_path}" in prompt
    assert "Read AGENTS.md if it exists." in prompt
    assert "Implement TASK.md if it exists." in prompt
    assert "run_shell commands time out after 240s" in prompt
    assert agent_calls[0]["step_timeout"] == DEFAULT_STEP_TIMEOUT
    assert agent_calls[0]["reasoning_effort"] == "high"
    assert (
        "You can use the following tools: "
        "run_shell, read_file, write_file, edit_file" in prompt
    )
    # The tools line comes right after the current-directory line.
    assert prompt.index("You can use the following tools:") > prompt.index(
        f"Current directory: {tmp_path}",
    )
    assert prompt.index("You can use the following tools:") < prompt.index(
        "Read AGENTS.md if it exists.",
    )
    out = capsys.readouterr().out
    assert f"Using model: proxy-model (base_url: {DEFAULT_BASE_URL})" in out
    assert "Implement TASK.md if it exists." in out


def test_main_uses_explicit_model_and_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[dict[str, str]] = []
    agent_calls: list[dict[str, Any]] = []
    client = _install_fake_client(
        monkeypatch,
        created,
        response=SimpleNamespace(
            data=[SimpleNamespace(id="other", context_length=8192)],
        ),
    )
    _patch_warn(monkeypatch)
    _patch_run_agent(monkeypatch, agent_calls)

    assert (
        main(
            [
                "--base-url",
                "http://example.test/v1",
                "--model",
                "explicit",
                "--step-timeout",
                "60",
                "--reasoning-effort",
                "xhigh",
                "--prompt",
                "Do the thing.",
            ],
        )
        == 0
    )
    assert created == [
        {"base_url": "http://example.test/v1", "api_key": "ignored-locally"},
    ]
    assert client.models.list_calls == 1
    assert agent_calls[0]["model"] == "explicit"
    assert agent_calls[0]["context_limit"] == 8192
    assert agent_calls[0]["step_timeout"] == 60.0
    assert agent_calls[0]["reasoning_effort"] == "xhigh"


def test_main_context_limit_failure_is_not_fatal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent_calls: list[dict[str, Any]] = []
    _install_fake_client(
        monkeypatch,
        [],
        response=SimpleNamespace(data=[]),
        error=ValueError("boom"),
    )
    _patch_warn(monkeypatch)
    _patch_run_agent(monkeypatch, agent_calls)

    assert main(["--model", "explicit", "--prompt", "Do the thing."]) == 0
    assert agent_calls[0]["context_limit"] is None


def test_main_uses_provided_console(monkeypatch: pytest.MonkeyPatch) -> None:
    stream = StringIO()
    console = make_console(file=stream, width=80)
    _install_fake_client(
        monkeypatch,
        [],
        response=SimpleNamespace(data=[SimpleNamespace(id="m")]),
    )
    warn_calls = _patch_warn(monkeypatch)
    _patch_run_agent(monkeypatch, [])

    assert main(["--prompt", "Do the thing."], console=console) == 0
    assert warn_calls == [console]
    assert "Using model: m" in stream.getvalue()


def test_main_returns_1_when_model_resolution_fails(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    agent_calls: list[dict[str, Any]] = []
    _install_fake_client(
        monkeypatch,
        [],
        response=SimpleNamespace(data=[]),
        error=ValueError("boom"),
    )
    _patch_warn(monkeypatch)
    _patch_run_agent(monkeypatch, agent_calls)

    assert main(["--prompt", "Do the thing."]) == 1
    assert agent_calls == []
    captured = capsys.readouterr()
    assert "Error: Failed to list models from the proxy: boom" in captured.err
    assert "Using model" not in captured.out


# --- main --prompt / TASK.md -------------------------------------------------


def _main_prompt_helpers(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    created: list[dict[str, str]] = []
    agent_calls: list[dict[str, Any]] = []
    _install_fake_client(
        monkeypatch,
        created,
        response=SimpleNamespace(data=[SimpleNamespace(id="m")]),
    )
    _patch_warn(monkeypatch)
    _patch_run_agent(monkeypatch, agent_calls)
    return created, agent_calls


def test_main_prompt_without_trailing_newline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """--prompt is appended verbatim as its own final line."""
    monkeypatch.chdir(tmp_path)
    created, agent_calls = _main_prompt_helpers(monkeypatch)

    assert main(["--prompt", "Do the thing."]) == 0
    assert created == [{"base_url": DEFAULT_BASE_URL, "api_key": "ignored-locally"}]
    assert len(agent_calls) == 1
    prompt = agent_calls[0]["task"]
    assert "Read AGENTS.md if it exists." in prompt
    assert prompt.endswith("Read AGENTS.md if it exists.\nDo the thing.\n")
    assert "Implement TASK.md if it exists." not in prompt


def test_main_prompt_with_trailing_newline_kept_as_is(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A --prompt already ending in a newline gets no extra newline."""
    monkeypatch.chdir(tmp_path)
    _, agent_calls = _main_prompt_helpers(monkeypatch)

    assert main(["--prompt", "Do the thing.\n"]) == 0
    prompt = agent_calls[0]["task"]
    assert prompt.endswith("Read AGENTS.md if it exists.\nDo the thing.\n")
    assert "Do the thing.\n\n" not in prompt


def test_main_prompt_multiline_and_empty(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Multi-line and empty --prompt values are used as given."""
    monkeypatch.chdir(tmp_path)
    _, agent_calls = _main_prompt_helpers(monkeypatch)

    assert main(["--prompt", "First.\nSecond."]) == 0
    assert agent_calls[0]["task"].endswith("First.\nSecond.\n")
    assert main(["--prompt", ""]) == 0
    # Empty counts as given: the TASK.md instruction is still suppressed.
    assert "Implement TASK.md if it exists." not in agent_calls[1]["task"]


def test_main_prompt_wins_over_existing_task_md(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """--prompt suppresses the TASK.md instruction even if TASK.md exists."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "TASK.md").write_text("Implement the feature.\n", encoding="utf-8")
    _, agent_calls = _main_prompt_helpers(monkeypatch)

    assert main(["--prompt", "Do the thing."]) == 0
    prompt = agent_calls[0]["task"]
    assert prompt.endswith("Do the thing.\n")
    assert "Implement TASK.md if it exists." not in prompt


def test_main_init_without_task_md(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """--init needs no TASK.md: INIT_PROMPT is the final line."""
    monkeypatch.chdir(tmp_path)
    created, agent_calls = _main_prompt_helpers(monkeypatch)

    assert main(["--init"]) == 0
    assert created == [{"base_url": DEFAULT_BASE_URL, "api_key": "ignored-locally"}]
    assert len(agent_calls) == 1
    prompt = agent_calls[0]["task"]
    assert "Read AGENTS.md if it exists." in prompt
    assert prompt.endswith("Read AGENTS.md if it exists.\n" + INIT_PROMPT + "\n")
    assert "Implement TASK.md if it exists." not in prompt


def test_main_init_wins_over_existing_task_md(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """--init suppresses the TASK.md instruction even if TASK.md exists."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "TASK.md").write_text("Implement the feature.\n", encoding="utf-8")
    _, agent_calls = _main_prompt_helpers(monkeypatch)

    assert main(["--init"]) == 0
    prompt = agent_calls[0]["task"]
    assert prompt.endswith(INIT_PROMPT + "\n")
    assert "Implement TASK.md if it exists." not in prompt


def test_main_without_prompt_init_or_task_md_errors_red(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """No --prompt/--init/TASK.md: red error, exit 1, no client/agent."""
    monkeypatch.chdir(tmp_path)
    stream = StringIO()
    console = make_console(file=stream, force_terminal=True, width=80)
    created, agent_calls = _main_prompt_helpers(monkeypatch)

    assert main([], console=console) == 1
    assert created == []
    assert agent_calls == []
    output = stream.getvalue()
    assert "Error" in output
    assert (
        "No task given: pass --prompt, use --init, or create a TASK.md file" in output
    )
    assert "\x1b[31m" in output  # red


def test_main_without_prompt_init_or_task_md_uses_default_console(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The early error also fires with the default (console=None) path."""
    monkeypatch.chdir(tmp_path)
    created, agent_calls = _main_prompt_helpers(monkeypatch)

    assert main([]) == 1
    assert created == []
    assert agent_calls == []
    assert "No task given" in capsys.readouterr().out


def test_main_init_and_prompt_conflict_exits_two(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """--init combined with --prompt is rejected before any client work."""
    monkeypatch.chdir(tmp_path)
    created, agent_calls = _main_prompt_helpers(monkeypatch)

    with pytest.raises(SystemExit) as excinfo:
        main(["--init", "--prompt", "Do the thing."])
    assert excinfo.value.code == 2
    assert created == []
    assert agent_calls == []


def test_main_task_md_directory_is_not_a_task(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A TASK.md directory does not count: only a regular file does."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "TASK.md").mkdir()
    stream = StringIO()
    console = make_console(file=stream, force_terminal=True, width=80)
    created, agent_calls = _main_prompt_helpers(monkeypatch)

    assert main([], console=console) == 1
    assert created == []
    assert agent_calls == []
    assert "No task given" in stream.getvalue()


# --- compaction integration --------------------------------------------------


def _tool_call_stream(
    call_id: str, command: str, *, usage: int | None = None
) -> list[Any]:
    """A streamed response requesting one run_shell call, with usage."""
    chunks: list[Any] = [
        _chunk(
            tool_calls=[
                _delta_tool_call(
                    0,
                    call_id=call_id,
                    name="run_shell",
                    arguments=json.dumps({"command": command}),
                ),
            ],
        ),
    ]
    if usage is not None:
        chunks.append(_usage_chunk(usage, 0))
    return chunks


def _final_stream(content: str, *, usage: int | None = None) -> list[Any]:
    chunks: list[Any] = [_chunk(content=content)]
    if usage is not None:
        chunks.append(_usage_chunk(usage, 0))
    return chunks


def _valid_summary() -> str:
    """A summary carrying all five required sections (see is_valid_summary)."""
    return (
        "## Primary Goal\n"
        "the goal\n"
        "\n"
        "## Constraints & Preferences\n"
        "- Use X.\n"
        "\n"
        "## Completed Actions & Decisions\n"
        "- Did a thing.\n"
        "\n"
        "## Current State & Artifacts\n"
        "- State is known.\n"
        "\n"
        "## Unresolved Issues & Next Steps\n"
        "- Do the next thing."
    )


def _compact_stream(summary: str) -> list[Any]:
    """A streamed summary response for the stateless compaction call."""
    return [_chunk(content=summary)]


def test_parse_args_session_defaults_and_explicit() -> None:
    assert parse_args([]).session_file is None
    assert parse_args(["--session", "custom.jsonl"]).session_file == "custom.jsonl"
    assert parse_args(["--session-file", "other.jsonl"]).session_file == "other.jsonl"


def test_prompt_resume_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    path = Path("s.jsonl")
    assert _prompt_resume(path, input_fn=lambda _p: "y") is True
    assert _prompt_resume(path, input_fn=lambda _p: "YES") is True
    assert _prompt_resume(path, input_fn=lambda _p: "n") is False
    assert _prompt_resume(path, input_fn=lambda _p: "") is False

    def eof(_prompt: str) -> str:
        raise EOFError

    assert _prompt_resume(path, input_fn=eof) is False

    def keyboard(_prompt: str) -> str:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _prompt_resume(path, input_fn=keyboard)

    monkeypatch.setattr("builtins.input", lambda _p: "y")
    assert _prompt_resume(path) is True


def test_run_agent_compacts_when_usage_high(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_execute_tool(monkeypatch, result="out")
    session = SessionStore(tmp_path / "s.jsonl")
    client = FakeChatClient(
        [
            _tool_call_stream("c1", "echo 1", usage=16000),
            _tool_call_stream("c2", "echo 2", usage=16000),
            _tool_call_stream("c3", "echo 3", usage=16000),
            _compact_stream(_valid_summary()),
            _final_stream("done"),
        ],
    )
    stream = StringIO()
    run_agent(
        client,
        "test-model",
        "task",
        step_timeout=0,
        console=make_console(file=stream, width=200),
        context_limit=20000,
        session=session,
    )
    # The compaction request was stateless: no tools, no reasoning effort.
    compaction_call = client.completions.calls[3]
    assert compaction_call["tools"] is None
    assert compaction_call["timeout"] is None  # step_timeout=0 disables it
    assert compaction_call["reasoning_effort"] is None
    # Agent requests before and after the compaction keep the default.
    assert all(
        call["reasoning_effort"] == "high"
        for index, call in enumerate(client.completions.calls)
        if index != 3
    )
    # The session file was rewritten from the compacted history:
    # prefix + summary + recent, plus one compaction marker.
    types = [event["type"] for event in session.events]
    assert types.count("compaction") == 1
    assert types[0] == "system"  # protected system prompt first
    assert types[1] == "user"  # original prompt
    assert types[2] == "system"  # the summary message
    assert "[Context compaction summary]" in str(
        session.events[2]["payload"]["content"]
    )
    assert "the goal" in str(session.events[2]["payload"]["content"])
    # The compacted history (6 messages) plus the compaction marker,
    # then the final step's assistant + tool events appended after it.
    assert len(types) == 9
    # The blue panel shows the original prompt and the summary.
    output = stream.getvalue()
    assert "Context compacted" in output
    assert "Original prompt:" in output
    assert "Compaction summary:" in output
    assert "the goal" in output
    # The final step saw the compacted history (prefix + summary kept).
    final_messages = client.completions.calls[-1]["messages"]
    contents = [cast("dict[str, Any]", m).get("content") for m in final_messages]
    assert any(
        isinstance(c, str) and "[Context compaction summary]" in c for c in contents
    )
    assert contents[0] == ""  # protected system prompt


def test_run_agent_no_compaction_when_usage_low(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_execute_tool(monkeypatch, result="out")
    session = SessionStore(tmp_path / "s.jsonl")
    client = FakeChatClient(
        [
            _tool_call_stream("c1", "echo 1", usage=100),
            _final_stream("done"),
        ],
    )
    run_agent(
        client,
        "test-model",
        "task",
        step_timeout=0,
        console=make_console(file=StringIO(), width=80),
        context_limit=100000,
        session=session,
    )
    assert len(client.completions.calls) == 2
    assert all(event["type"] != "compaction" for event in session.events)


def test_run_agent_no_compaction_without_context_limit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_execute_tool(monkeypatch, result="out")
    client = FakeChatClient(
        [
            _tool_call_stream("c1", "echo 1", usage=999999),
            _final_stream("done"),
        ],
    )
    run_agent(
        client,
        "test-model",
        "task",
        step_timeout=0,
        console=make_console(file=StringIO(), width=80),
        session=SessionStore(tmp_path / "s.jsonl"),
    )
    assert len(client.completions.calls) == 2


def test_maybe_compact_noop_without_middle() -> None:
    messages: list[ChatCompletionMessageParam] = [
        cast("ChatCompletionMessageParam", {"role": "system", "content": ""}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "task"}),
    ]
    console = make_console(file=StringIO(), width=80)
    _maybe_compact(
        console,
        cast("Any", FakeChatClient([])),
        "test-model",
        messages,
        None,
        step_timeout=0,
        context_limit=20000,
        context_used=19999,
        sleep=time.sleep,
    )
    assert len(messages) == 2


def test_maybe_compact_failure_keeps_history(tmp_path: Path) -> None:
    # The compaction request itself fails: history is left untouched
    # and the failure is only shown as a warning.
    client = FakeChatClient([ValueError("proxy down")], supports_streaming=False)
    messages: list[ChatCompletionMessageParam] = [
        cast("ChatCompletionMessageParam", {"role": "system", "content": ""}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "task"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a1"}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "u2"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a2"}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "u3"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a3"}),
    ]
    session = SessionStore(tmp_path / "s.jsonl")
    console = make_console(file=StringIO(), width=80)
    _maybe_compact(
        console,
        client,
        "test-model",
        messages,
        session,
        step_timeout=0,
        context_limit=20000,
        context_used=19999,
        sleep=lambda _s: None,
    )
    assert len(messages) == 7
    assert all(event["type"] != "compaction" for event in session.events)
    stream = cast("StringIO", console.file)
    assert "Compaction failed" in stream.getvalue()


def test_maybe_compact_second_time_merges_previous_summary(tmp_path: Path) -> None:
    # After a first compaction the live history holds a summary
    # message; the next compaction request must carry it as the
    # previous summary and summarise only the turns since it.
    session = SessionStore(tmp_path / "s.jsonl")
    client = FakeChatClient([[_chunk(content=_valid_summary())]])
    messages: list[ChatCompletionMessageParam] = [
        cast("ChatCompletionMessageParam", {"role": "system", "content": ""}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "task"}),
        cast(
            "ChatCompletionMessageParam",
            {
                "role": "system",
                "content": "[Context compaction summary]\n\nprevious summary",
            },
        ),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a1"}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "u2"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a2"}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "u3"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a3"}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "u4"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a4"}),
    ]
    console = make_console(file=StringIO(), width=80)
    _maybe_compact(
        console,
        client,
        "test-model",
        messages,
        session,
        step_timeout=0,
        context_limit=20000,
        context_used=19999,
        sleep=time.sleep,
    )
    request = client.completions.calls[0]["messages"]
    assert len(request) == 3
    assert "previous summary" in cast("str", request[1]["content"])
    # Only the middle turns are summarised; the recent 4 are kept.
    assert "[user] u2" in cast("str", request[2]["content"])
    assert "[Context compaction summary]" not in cast("str", request[2]["content"])
    # Middle (5) replaced by one summary; recent 4 kept.
    assert len(messages) == 7
    assert "[Context compaction summary]" in cast("str", messages[2]["content"])
    assert "## Primary Goal" in cast("str", messages[2]["content"])
    # The session was rewritten from the compacted history.
    assert session.events[-1]["type"] == "compaction"
    assert cast("dict[str, Any]", session.events[-1]["payload"])["summary"] == (
        _valid_summary()
    )
    assert len(session.events) == 8


def test_maybe_compact_empty_summary_keeps_history(tmp_path: Path) -> None:
    # The empty reply is retried once (with the specific error
    # named); both attempts empty, so history is left untouched.
    client = FakeChatClient([[_chunk(content="   ")], [_chunk(content="   ")]])
    messages: list[ChatCompletionMessageParam] = [
        cast("ChatCompletionMessageParam", {"role": "system", "content": ""}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "task"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a1"}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "u2"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a2"}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "u3"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a3"}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "u4"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a4"}),
    ]
    console = make_console(file=StringIO(), width=80)
    _maybe_compact(
        console,
        client,
        "test-model",
        messages,
        SessionStore(tmp_path / "s.jsonl"),
        step_timeout=0,
        context_limit=20000,
        context_used=19999,
        sleep=time.sleep,
    )
    assert len(messages) == 9
    assert len(client.completions.calls) == 2
    assert "the reply was empty" in cast(
        "str", client.completions.calls[1]["messages"][-1]["content"]
    )


def test_maybe_compact_retries_nonconforming_then_succeeds(
    tmp_path: Path,
) -> None:
    # The captured bug round 4: the first reply is non-conforming
    # (here a truncated section, the shape of the field failures),
    # the retry with the specific error named returns a valid
    # summary, and the history is compacted instead of abandoned.
    client = FakeChatClient(
        [
            [
                _chunk(
                    content=(
                        "## Primary Goal\nthe goal\n\n"
                        "## Constraints & Preferences\n- Use X.\n\n"
                        "## Completed Actions & Decisions\n"
                    )
                )
            ],
            [_chunk(content=_valid_summary())],
        ]
    )
    messages: list[ChatCompletionMessageParam] = [
        cast("ChatCompletionMessageParam", {"role": "system", "content": ""}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "task"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a1"}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "u2"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a2"}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "u3"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a3"}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "u4"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a4"}),
    ]
    session = SessionStore(tmp_path / "s.jsonl")
    result = _maybe_compact(
        make_console(file=StringIO(), width=80),
        client,
        "test-model",
        messages,
        session,
        step_timeout=0,
        context_limit=20000,
        context_used=19999,
        sleep=time.sleep,
        step=1,
    )
    assert result is None
    assert len(client.completions.calls) == 2
    # The retry re-sends the fitted request plus one user hint
    # naming the specific defect.
    retry_messages = client.completions.calls[1]["messages"]
    assert (
        retry_messages[: len(client.completions.calls[0]["messages"])]
        == (client.completions.calls[0]["messages"])
    )
    hint = cast("str", retry_messages[-1]["content"])
    assert "## Completed Actions & Decisions" in hint
    assert "no content" in hint
    assert len(messages) == 7
    assert "[Context compaction summary]" in cast("str", messages[2]["content"])
    assert session.events[-1]["type"] == "compaction"


def test_maybe_compact_without_session_uses_live_history() -> None:
    client = FakeChatClient([[_chunk(content=_valid_summary())]])
    messages: list[ChatCompletionMessageParam] = [
        cast("ChatCompletionMessageParam", {"role": "system", "content": ""}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "task"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a1"}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "u2"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a2"}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "u3"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a3"}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "u4"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a4"}),
    ]
    console = make_console(file=StringIO(), width=80)
    _maybe_compact(
        console,
        client,
        "test-model",
        messages,
        None,
        step_timeout=1800.0,
        context_limit=20000,
        context_used=19999,
        sleep=time.sleep,
    )
    # Middle (5 messages) replaced by one summary; recent 4 kept.
    assert len(messages) == 7
    assert messages[2]["role"] == "system"
    assert "[Context compaction summary]" in cast("str", messages[2]["content"])
    # The summarisation input was the live middle slice only.
    request = client.completions.calls[0]["messages"]
    assert "[assistant] a1" in cast("str", request[-1]["content"])
    assert client.completions.calls[0]["timeout"] == 1800.0


def test_run_agent_resume_replays_initial_messages(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_execute_tool(monkeypatch, result="out")
    initial: list[ChatCompletionMessageParam] = [
        cast("ChatCompletionMessageParam", {"role": "system", "content": ""}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "original"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a"}),
    ]
    client = FakeChatClient([_final_stream("done")])
    run_agent(
        client,
        "test-model",
        "ignored task",
        step_timeout=0,
        console=make_console(file=StringIO(), width=80),
        session=SessionStore(tmp_path / "s.jsonl"),
        initial_messages=initial,
        resume=True,
    )
    assert client.completions.calls[0]["messages"] == initial


def test_run_agent_resume_without_initial_messages_starts_fresh(
    tmp_path: Path,
) -> None:
    client = FakeChatClient([_final_stream("done")])
    run_agent(
        client,
        "test-model",
        "task",
        step_timeout=0,
        console=make_console(file=StringIO(), width=80),
        session=SessionStore(tmp_path / "s.jsonl"),
        resume=True,
    )
    assert client.completions.calls[0]["messages"] == [
        {"role": "system", "content": ""},
        {"role": "user", "content": "task"},
    ]


def test_main_session_deleted_on_clean_exit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    agent_calls: list[dict[str, Any]] = []
    _install_fake_client(
        monkeypatch,
        [],
        response=SimpleNamespace(data=[SimpleNamespace(id="m")]),
    )
    _patch_warn(monkeypatch)
    _patch_run_agent(monkeypatch, agent_calls)
    assert main(["--prompt", "Do the thing."]) == 0
    assert not (tmp_path / "session.jsonl").exists()
    assert agent_calls[0]["session"] is not None
    assert agent_calls[0]["resume"] is False
    assert agent_calls[0]["initial_messages"] is None


def test_main_resume_prompt_accepted(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    session_path = tmp_path / "session.jsonl"
    session_path.write_text(
        '{"type": "system", "payload": {"role": "system", "content": ""}}\n'
        '{"type": "user", "payload": {"role": "user", "content": "old goal"}}\n',
        encoding="utf-8",
    )
    agent_calls: list[dict[str, Any]] = []
    _install_fake_client(
        monkeypatch,
        [],
        response=SimpleNamespace(data=[SimpleNamespace(id="m")]),
    )
    _patch_warn(monkeypatch)
    _patch_run_agent(monkeypatch, agent_calls)
    assert main(["--prompt", "Do the thing."], input_fn=lambda _p: "y") == 0
    assert agent_calls[0]["resume"] is True
    assert agent_calls[0]["initial_messages"] == [
        {"role": "system", "content": ""},
        {"role": "user", "content": "old goal"},
    ]
    assert "Resuming session" in capsys.readouterr().out
    assert not session_path.exists()  # deleted on clean exit


def test_main_resume_prompt_declined_starts_fresh(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    session_path = tmp_path / "session.jsonl"
    session_path.write_text(
        '{"type": "user", "payload": {"role": "user", "content": "old"}}\n',
        encoding="utf-8",
    )
    agent_calls: list[dict[str, Any]] = []
    _install_fake_client(
        monkeypatch,
        [],
        response=SimpleNamespace(data=[SimpleNamespace(id="m")]),
    )
    _patch_warn(monkeypatch)
    _patch_run_agent(monkeypatch, agent_calls)
    assert main(["--prompt", "Do the thing."], input_fn=lambda _p: "n") == 0
    assert agent_calls[0]["resume"] is False
    assert agent_calls[0]["initial_messages"] is None
    assert not session_path.exists()


def test_main_session_argument_overrides_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    agent_calls: list[dict[str, Any]] = []
    _install_fake_client(
        monkeypatch,
        [],
        response=SimpleNamespace(data=[SimpleNamespace(id="m")]),
    )
    _patch_warn(monkeypatch)
    _patch_run_agent(monkeypatch, agent_calls)
    custom = tmp_path / "custom.jsonl"
    assert main(["--session", str(custom), "--prompt", "Do the thing."]) == 0
    assert agent_calls[0]["session"].path == custom
    assert not custom.exists()


def test_main_session_parameter_overrides_argument(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    agent_calls: list[dict[str, Any]] = []
    _install_fake_client(
        monkeypatch,
        [],
        response=SimpleNamespace(data=[SimpleNamespace(id="m")]),
    )
    _patch_warn(monkeypatch)
    _patch_run_agent(monkeypatch, agent_calls)
    via_param = tmp_path / "param.jsonl"
    assert (
        main(
            ["--session", str(tmp_path / "arg.jsonl"), "--prompt", "Do the thing."],
            session_file=via_param,
        )
        == 0
    )
    assert agent_calls[0]["session"].path == via_param


def test_maybe_compact_forced_without_middle_reports_failure() -> None:
    # A forced attempt with no middle slice (only the protected
    # prefix + recent messages) must report failure, not success,
    # so run_agent re-raises instead of retrying forever.
    messages: list[ChatCompletionMessageParam] = [
        cast("ChatCompletionMessageParam", {"role": "system", "content": ""}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "task"}),
    ]
    result = _maybe_compact(
        make_console(file=StringIO(), width=80),
        cast("Any", FakeChatClient([])),
        "test-model",
        messages,
        None,
        step_timeout=0,
        context_limit=262144,
        context_used=182519,
        sleep=time.sleep,
        step=2,
        force=True,
    )
    assert result == 2


def test_maybe_compact_forced_bypasses_threshold_and_backoff(
    tmp_path: Path,
) -> None:
    # After a 400 the reported usage may still be below the 80% /
    # 24000-token thresholds (it predates the tool results), and a
    # previous failure at the same step must not block the retry.
    client = FakeChatClient([[_chunk(content=_valid_summary())]])
    messages: list[ChatCompletionMessageParam] = [
        cast("ChatCompletionMessageParam", {"role": "system", "content": ""}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "task"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a1"}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "u2"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a2"}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "u3"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a3"}),
    ]
    result = _maybe_compact(
        make_console(file=StringIO(), width=80),
        client,
        "test-model",
        messages,
        SessionStore(tmp_path / "s.jsonl"),
        step_timeout=0,
        context_limit=262144,
        context_used=182519,  # 69.6%: below every trigger
        sleep=lambda _s: None,
        last_failed_at=2,
        step=2,
        force=True,
    )
    assert result is None
    assert len(client.completions.calls) == 1
    assert len(messages) == 7  # middle (3) replaced by one summary


def test_maybe_compact_unfittable_never_sends(tmp_path: Path) -> None:
    # The request cannot fit even after dropping every turn: no call
    # is made and the history is left untouched.
    client = FakeChatClient([[_chunk(content=_valid_summary())]])
    messages: list[ChatCompletionMessageParam] = [
        cast("ChatCompletionMessageParam", {"role": "system", "content": ""}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "task"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a1"}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "u2"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a2"}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "u3"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a3"}),
    ]
    console = make_console(file=StringIO(), width=80)
    result = _maybe_compact(
        console,
        client,
        "test-model",
        messages,
        SessionStore(tmp_path / "s.jsonl"),
        step_timeout=0,
        context_limit=10,
        context_used=9,
        sleep=time.sleep,
        step=3,
    )
    assert result == 3
    assert client.completions.calls == []
    assert len(messages) == 7
    assert "Compaction failed" in cast("StringIO", console.file).getvalue()


def test_maybe_compact_failure_backs_off(tmp_path: Path) -> None:
    # A failure records the step; the next call at the same step is a
    # no-op (no request), the following step retries.
    client = FakeChatClient(
        [ValueError("proxy down"), ValueError("proxy down")],
        supports_streaming=False,
    )
    messages: list[ChatCompletionMessageParam] = [
        cast("ChatCompletionMessageParam", {"role": "system", "content": ""}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "task"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a1"}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "u2"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a2"}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "u3"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a3"}),
    ]
    console = make_console(file=StringIO(), width=80)
    kwargs: dict[str, Any] = {
        "console": console,
        "client": client,
        "model": "test-model",
        "messages": messages,
        "session": SessionStore(tmp_path / "s.jsonl"),
        "step_timeout": 0,
        "context_limit": 20000,
        "context_used": 19999,
        "sleep": lambda _s: None,
    }
    first = _maybe_compact(**kwargs, step=1)
    assert first == 1
    calls_after_first = len(client.completions.calls)
    # Same step: backed off, no new request.
    assert _maybe_compact(**kwargs, last_failed_at=first, step=1) == 1
    assert len(client.completions.calls) == calls_after_first
    # Next step: retries (and fails again).
    assert _maybe_compact(**kwargs, last_failed_at=first, step=2) == 2
    assert len(client.completions.calls) > calls_after_first


def test_maybe_compact_rejects_nonconforming_summary(tmp_path: Path) -> None:
    # The captured bug: a one-line narration plus leaked chat-template
    # turn must never replace the history. The retry (with the
    # specific error named) also fails here, so history is untouched
    # and the failure backs off like any other compaction failure.
    leaked = (
        "Fold constant confirmed as 608, not 19 — retesting "
        "the corrected prototype.< |eom|>< |start|>assistant "
        'to=run_shell< |message|>{"command": "ls"}'
    )
    client = FakeChatClient(
        [
            [_chunk(content=leaked)],
            [_chunk(content=leaked)],
        ]
    )
    messages: list[ChatCompletionMessageParam] = [
        cast("ChatCompletionMessageParam", {"role": "system", "content": ""}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "task"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a1"}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "u2"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a2"}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "u3"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a3"}),
    ]
    session = SessionStore(tmp_path / "s.jsonl")
    console = make_console(file=StringIO(), width=80)
    result = _maybe_compact(
        console,
        client,
        "test-model",
        messages,
        session,
        step_timeout=0,
        context_limit=20000,
        context_used=19999,
        sleep=time.sleep,
        step=4,
    )
    assert result == 4
    assert len(messages) == 7
    assert all(event["type"] != "compaction" for event in session.events)
    output = cast("StringIO", console.file).getvalue()
    assert "Compaction failed" in output
    # The failure now names the specific reason and shows the
    # rejected reply, instead of a generic message. Assert in
    # fragments: the 80-col panel wraps the quoted section name
    # across lines (with ANSI codes between the fragments).
    assert "missing the required" in output
    assert "section '## Primary Goal'" in output
    assert "Rejected reply" in output
    assert "Fold constant confirmed as 608" in output
    assert len(client.completions.calls) == 2


def test_maybe_compact_cuts_leaked_turn_from_valid_summary(
    tmp_path: Path,
) -> None:
    # A valid five-section head with a leaked trailing turn is
    # accepted with the leak cut off, not rejected wholesale.
    client = FakeChatClient(
        [
            [
                _chunk(
                    content=_valid_summary()
                    + "< |eom|>< |start|>assistant to=run_shell"
                )
            ]
        ]
    )
    messages: list[ChatCompletionMessageParam] = [
        cast("ChatCompletionMessageParam", {"role": "system", "content": ""}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "task"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a1"}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "u2"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a2"}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "u3"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a3"}),
        cast("ChatCompletionMessageParam", {"role": "user", "content": "u4"}),
        cast("ChatCompletionMessageParam", {"role": "assistant", "content": "a4"}),
    ]
    _maybe_compact(
        make_console(file=StringIO(), width=80),
        client,
        "test-model",
        messages,
        SessionStore(tmp_path / "s.jsonl"),
        step_timeout=0,
        context_limit=20000,
        context_used=19999,
        sleep=time.sleep,
    )
    summary = cast("str", messages[2]["content"])
    assert "## Primary Goal" in summary
    assert "< |eom|>" not in summary
    assert "assistant to=" not in summary


def test_run_agent_sanitizes_invalid_json_tool_arguments_in_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The captured crash: a truncated write_file call must not be
    # re-sent verbatim (proxy 400 on the next request). The stored
    # assistant message carries a parseable placeholder instead,
    # while the error feedback still reaches the model.
    calls = _patch_execute_tool(monkeypatch)
    client = FakeChatClient(
        [
            [
                _chunk(
                    tool_calls=[
                        _delta_tool_call(
                            0,
                            call_id="bad-1",
                            name="write_file",
                            arguments='{"path": "/tmp/x", "content": "unterminated',
                        ),
                    ],
                ),
            ],
            [_chunk(content="done")],
        ],
    )
    run_agent(client, "test-model", "task")
    assert calls == []
    sent = client.completions.calls[1]["messages"]
    assistant = sent[2]
    assert assistant["role"] == "assistant"
    stored_arguments = assistant["tool_calls"][0]["function"]["arguments"]
    parsed = json.loads(stored_arguments)  # must be parseable JSON
    assert parsed == {
        "_invalid_arguments": '{"path": "/tmp/x", "content": "unterminated'
    }
    # The tool error (with the original arguments) still fed back.
    assert sent[-1]["content"].startswith(
        "Error executing write_file: invalid tool-call arguments"
    )


def test_sanitize_assistant_message_defensive_shapes() -> None:
    # Non-list tool_calls, non-dict calls, calls without a function
    # dict, empty/blank/non-string arguments, and valid JSON all
    # pass through unchanged (same object, no rewrite).
    assert _sanitize_assistant_message({"role": "assistant"}) == {"role": "assistant"}
    message: dict[str, Any] = {
        "role": "assistant",
        "tool_calls": [
            "not a dict",
            {"id": "1", "type": "function"},
            {"id": "2", "function": {"name": "x", "arguments": ""}},
            {"id": "3", "function": {"name": "x", "arguments": "  "}},
            {"id": "4", "function": {"name": "x", "arguments": None}},
            {"id": "5", "function": {"name": "x", "arguments": '{"a": 1}'}},
            {"id": "6", "function": {"name": "x", "arguments": '["ok"]'}},
        ],
    }
    assert _sanitize_assistant_message(message) is message
    # A mix: only the invalid one is rewritten; the original is
    # not mutated.
    mixed: dict[str, Any] = {
        "role": "assistant",
        "tool_calls": [
            {"id": "1", "function": {"name": "x", "arguments": "{broken"}},
            {"id": "2", "function": {"name": "y", "arguments": '{"b": 2}'}},
        ],
    }
    sanitised = _sanitize_assistant_message(mixed)
    assert sanitised is not mixed
    assert json.loads(sanitised["tool_calls"][0]["function"]["arguments"]) == {
        "_invalid_arguments": "{broken"
    }
    assert sanitised["tool_calls"][1] is mixed["tool_calls"][1]
    assert mixed["tool_calls"][0]["function"]["arguments"] == "{broken"
    # Long invalid arguments are capped in the placeholder.
    long_bad = "x" * 500
    sanitised = _sanitize_assistant_message(
        {
            "role": "assistant",
            "tool_calls": [{"function": {"name": "x", "arguments": long_bad}}],
        }
    )
    placeholder = json.loads(sanitised["tool_calls"][0]["function"]["arguments"])[
        "_invalid_arguments"
    ]
    assert placeholder == "x" * 200


def test_run_agent_keeps_valid_tool_arguments_verbatim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_execute_tool(monkeypatch)
    client = FakeChatClient(
        [
            _tool_call_stream("c1", "echo hi"),
            _final_stream("done"),
        ],
    )
    run_agent(client, "test-model", "task")
    sent = client.completions.calls[1]["messages"]
    assert sent[2]["tool_calls"][0]["function"]["arguments"] == json.dumps(
        {"command": "echo hi"}
    )


def test_run_agent_guard_prune_syncs_session_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Guard pruning rewrites the session log from the live history."""
    _patch_execute_tool(
        monkeypatch,
        result="STDOUT:\n\nSTDERR:\nValueError: bad 42\n",
    )
    session = SessionStore(tmp_path / "s.jsonl")
    commands = ["pytest", "python3 test_app.py", "make test", "python -m pytest tests/"]
    client = FakeChatClient(
        [_shell_stream(str(i + 1), command) for i, command in enumerate(commands)]
        + [[_chunk(content="Tried a different approach.")]],
    )
    run_agent(
        client,
        "test-model",
        "task",
        step_timeout=0,
        console=make_console(file=StringIO(), width=80),
        session=session,
    )
    tool_payloads = [
        event["payload"] for event in session.events if event["type"] == "tool"
    ]
    assert len(tool_payloads) == 4
    assert tool_payloads[0]["content"].startswith("STDOUT:")
    assert (
        tool_payloads[1:].count(
            {
                "tool_call_id": "2",
                "role": "tool",
                "content": "[pruned: repeated tool result omitted]",
            }
        )
        == 1
    )
    assert (
        sum(
            1
            for payload in tool_payloads
            if payload["content"] == "[pruned: repeated tool result omitted]"
        )
        == 3
    )
