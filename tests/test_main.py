"""Tests for coding_harness.main."""

from __future__ import annotations

import json
import re
import subprocess
import time
from contextlib import contextmanager
from io import StringIO
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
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

from coding_harness import main as main_module
from coding_harness import tool as tool_module
from coding_harness.main import (
    DEFAULT_BASE_URL,
    _accumulate_tool_call,
    _context_length_from_entry,
    _execute_tool_calls,
    _extract_usage,
    _model_id,
    _ToolCall,
    execute_tool,
    parse_args,
    resolve_context_limit,
    resolve_model,
    run_agent,
    tools,
)
from coding_harness.ui import make_console

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable
    from pathlib import Path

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

    def create(
        self,
        *,
        model: str,
        messages: Iterable[ChatCompletionMessageParam],
        tools: Iterable[ChatCompletionToolUnionParam],
        stream: bool = False,
        stream_options: dict[str, Any] | None = None,
    ) -> Any:  # noqa: ANN401
        self.calls.append(
            {
                "model": model,
                "messages": list(messages),
                "tools": list(tools),
                "stream": stream,
                "stream_options": stream_options,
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

    monkeypatch.setattr(main_module, "execute_tool", fake_execute_tool)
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

    monkeypatch.setattr(main_module, "OpenAI", fake_openai)
    return client


def _patch_warn(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    seen: list[Any] = []

    def fake_warn(console: Console) -> bool:
        seen.append(console)
        return False

    monkeypatch.setattr(main_module, "warn_if_not_in_docker", fake_warn)
    return seen


def _patch_run_agent(
    monkeypatch: pytest.MonkeyPatch,
    calls: list[dict[str, Any]],
) -> None:
    def fake_run_agent(
        client: object,
        model: str,
        task: str,
        *,
        console: object = None,
        context_limit: int | None = None,
    ) -> None:
        calls.append(
            {
                "client": client,
                "model": model,
                "task": task,
                "console": console,
                "context_limit": context_limit,
            },
        )

    monkeypatch.setattr(main_module, "run_agent", fake_run_agent)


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
    assert main_module.tools is tool_module.tools
    assert main_module.execute_tool is tool_module.execute_tool
    assert main_module.MAX_TOOL_LINES == 50


def test_execute_tool_run_shell_stdout_and_stderr() -> None:
    result = execute_tool(
        "run_shell",
        {"command": "printf 'out\\n'; printf 'err\\n' >&2"},
    )
    assert result == "STDOUT:\nout\n\nSTDERR:\nerr\n"


def test_execute_tool_run_shell_echo() -> None:
    assert execute_tool("run_shell", {"command": "echo hello"}) == (
        "STDOUT:\nhello\n\nSTDERR:\n"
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


@pytest.mark.parametrize(
    "exc",
    [
        subprocess.TimeoutExpired(cmd="sleep", timeout=240),
        OSError("no such binary"),
    ],
)
def test_execute_tool_reports_subprocess_errors(
    monkeypatch: pytest.MonkeyPatch,
    exc: BaseException,
) -> None:
    seen: dict[str, Any] = {}

    def fake_run(*_args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen.update(kwargs)
        raise exc

    monkeypatch.setattr(tool_module.subprocess, "run", fake_run)
    assert execute_tool("run_shell", {"command": "sleep 999"}).startswith(
        "Error executing run_shell: ",
    )
    assert seen["shell"] is True
    assert seen["check"] is False
    assert seen["timeout"] == 240


# --- parse_args ------------------------------------------------------------


def test_parse_args_defaults() -> None:
    args = parse_args([])
    assert args.base_url == DEFAULT_BASE_URL
    assert args.model is None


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


def test_run_agent_stops_after_max_steps(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _patch_execute_tool(monkeypatch)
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
            ],
            [
                _chunk(
                    tool_calls=[
                        _delta_tool_call(
                            0,
                            call_id="2",
                            name="run_shell",
                            arguments='{"command": "y"}',
                        ),
                    ],
                ),
            ],
        ],
    )
    run_agent(client, "test-model", "task", max_steps=2)
    assert len(client.completions.calls) == 2
    out = capsys.readouterr().out
    assert "Reached maximum steps." in out
    assert "All done." not in out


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


def test_run_agent_shows_intermediate_content_and_reasoning() -> None:
    stream = StringIO()
    console = main_module.make_console(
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
    console = main_module.make_console(file=stream, width=80)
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
    def fake_spinner(_console: Console, label: str) -> Generator[None, None, None]:
        nonlocal spinner_open
        assert label == "Waiting for the model…"
        spinner_open = True
        try:
            yield
        finally:
            spinner_open = False

    monkeypatch.setattr(main_module, "elapsed_spinner", fake_spinner)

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
    elapsed = [float(value) for value in re.findall(r"(\d+\.\d)s", output)]
    assert elapsed == sorted(elapsed)
    assert elapsed[-1] >= 1.0
    assert "done" in output


# --- run_agent (non-streaming fallback) ------------------------------------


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
    capsys: pytest.CaptureFixture[str],
) -> None:
    """write_file A -> B -> A is flagged as a state oscillation."""

    def fake_execute_tool(name: str, args: dict[str, Any]) -> str:
        if name == "write_file":
            (tmp_path / "f.txt").write_text(args["content"], encoding="utf-8")
            return "Overwrote"
        return "tool-output"

    monkeypatch.setattr(main_module, "execute_tool", fake_execute_tool)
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
    run_agent(client, "test-model", "task")
    last_messages = client.completions.calls[-1]["messages"]
    assert any(
        m["role"] == "system"
        and "returned to a previous state" in str(m.get("content"))
        for m in last_messages
    )
    assert "returned to a previous state" in capsys.readouterr().out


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

    assert main_module.main([]) == 0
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
        main_module.main(
            ["--base-url", "http://example.test/v1", "--model", "explicit"],
        )
        == 0
    )
    assert created == [
        {"base_url": "http://example.test/v1", "api_key": "ignored-locally"},
    ]
    assert client.models.list_calls == 1
    assert agent_calls[0]["model"] == "explicit"
    assert agent_calls[0]["context_limit"] == 8192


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

    assert main_module.main(["--model", "explicit"]) == 0
    assert agent_calls[0]["context_limit"] is None


def test_main_uses_provided_console(monkeypatch: pytest.MonkeyPatch) -> None:
    stream = StringIO()
    console = main_module.make_console(file=stream, width=80)
    _install_fake_client(
        monkeypatch,
        [],
        response=SimpleNamespace(data=[SimpleNamespace(id="m")]),
    )
    warn_calls = _patch_warn(monkeypatch)
    _patch_run_agent(monkeypatch, [])

    assert main_module.main([], console=console) == 0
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

    assert main_module.main([]) == 1
    assert agent_calls == []
    captured = capsys.readouterr()
    assert "Error: Failed to list models from the proxy: boom" in captured.err
    assert "Using model" not in captured.out
