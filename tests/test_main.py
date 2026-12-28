"""Tests for coding_harness.main."""

from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionMessageCustomToolCall,
    ChatCompletionMessageFunctionToolCall,
    ChatCompletionMessageToolCallUnion,
)
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_message import ChatCompletionMessage

from coding_harness import main as main_module
from coding_harness import tool as tool_module
from coding_harness.main import (
    DEFAULT_BASE_URL,
    _model_id,
    execute_tool,
    parse_args,
    resolve_model,
    run_agent,
    tools,
)

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from openai.types.chat import (
        ChatCompletionMessageParam,
        ChatCompletionToolUnionParam,
    )


# --- Fakes -----------------------------------------------------------------


def _completion(
    content: str | None = None,
    tool_calls: list[ChatCompletionMessageToolCallUnion] | None = None,
) -> ChatCompletion:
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
                ),
            )
        ],
        created=0,
        model="test-model",
        object="chat.completion",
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


class FakeCompletions:
    def __init__(self, responses: list[ChatCompletion]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def create(
        self,
        *,
        model: str,
        messages: Iterable[ChatCompletionMessageParam],
        tools: Iterable[ChatCompletionToolUnionParam],
    ) -> ChatCompletion:
        self.calls.append(
            {
                "model": model,
                "messages": list(messages),
                "tools": list(tools),
            },
        )
        if not self._responses:
            pytest.fail("FakeCompletions ran out of responses")
        return self._responses.pop(0)


class FakeChat:
    def __init__(self, completions: FakeCompletions) -> None:
        self._completions = completions

    @property
    def completions(self) -> FakeCompletions:
        return self._completions


class FakeChatClient:
    def __init__(self, responses: list[ChatCompletion]) -> None:
        self.completions = FakeCompletions(responses)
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
) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_execute_tool(name: str, args: dict[str, Any]) -> str:
        calls.append((name, args))
        return "tool-output"

    monkeypatch.setattr(main_module, "execute_tool", fake_execute_tool)
    return calls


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


def _patch_run_agent(
    monkeypatch: pytest.MonkeyPatch,
    calls: list[dict[str, Any]],
) -> None:
    def fake_run_agent(client: object, model: str, task: str) -> None:
        calls.append({"client": client, "model": model, "task": task})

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


# --- run_agent -------------------------------------------------------------


def test_run_agent_finishes_without_tool_calls(
    capsys: pytest.CaptureFixture[str],
) -> None:
    client = FakeChatClient([_completion(content="All done.")])
    run_agent(client, "test-model", "Do the thing.")
    assert "[Done]: All done." in capsys.readouterr().out
    assert len(client.completions.calls) == 1
    assert client.completions.calls[0]["model"] == "test-model"
    assert client.completions.calls[0]["messages"] == [
        {"role": "system", "content": ""},
        {"role": "user", "content": "Do the thing."},
    ]


def test_run_agent_finishes_with_empty_tool_calls(
    capsys: pytest.CaptureFixture[str],
) -> None:
    client = FakeChatClient([_completion(content="ok", tool_calls=[])])
    run_agent(client, "test-model", "task")
    assert "[Done]: ok" in capsys.readouterr().out


def test_run_agent_executes_function_tool_call(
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
    )
    run_agent(client, "test-model", "task")
    assert calls == [("run_shell", {"command": "echo hello"})]
    assert len(client.completions.calls) == 2
    assert client.completions.calls[1]["messages"][-1] == {
        "role": "tool",
        "tool_call_id": "call-1",
        "content": "tool-output",
    }
    out = capsys.readouterr().out
    assert "[Step 1] Calling run_shell({'command': 'echo hello'})" in out
    assert "[Done]: Finished." in out


def test_run_agent_executes_multiple_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _patch_execute_tool(monkeypatch)
    client = FakeChatClient(
        [
            _completion(
                tool_calls=[
                    _function_tool_call("run_shell", {"command": "a"}, "call-1"),
                    _function_tool_call("run_shell", {"command": "b"}, "call-2"),
                ],
            ),
            _completion(content="done"),
        ],
    )
    run_agent(client, "test-model", "task")
    assert calls == [
        ("run_shell", {"command": "a"}),
        ("run_shell", {"command": "b"}),
    ]
    messages = client.completions.calls[1]["messages"]
    assert messages[-2] == {
        "role": "tool",
        "tool_call_id": "call-1",
        "content": "tool-output",
    }
    assert messages[-1] == {
        "role": "tool",
        "tool_call_id": "call-2",
        "content": "tool-output",
    }


def test_run_agent_skips_non_function_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls = _patch_execute_tool(monkeypatch)
    client = FakeChatClient(
        [
            _completion(tool_calls=[_custom_tool_call()]),
            _completion(content="done"),
        ],
    )
    run_agent(client, "test-model", "task")
    assert calls == []
    assert len(client.completions.calls) == 2
    assert "[Done]: done" in capsys.readouterr().out


def test_run_agent_reports_unknown_tool_from_real_execute_tool() -> None:
    client = FakeChatClient(
        [
            _completion(
                tool_calls=[_function_tool_call("nope", {}, "call-9")],
            ),
            _completion(content="done"),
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
            _completion(
                tool_calls=[_function_tool_call("run_shell", {"command": "x"}, "1")],
            ),
            _completion(
                tool_calls=[_function_tool_call("run_shell", {"command": "y"}, "2")],
            ),
        ],
    )
    run_agent(client, "test-model", "task", max_steps=2)
    assert len(client.completions.calls) == 2
    out = capsys.readouterr().out
    assert "[Stopped]: Reached maximum steps." in out
    assert "[Done]" not in out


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
        response=SimpleNamespace(data=[SimpleNamespace(id="proxy-model")]),
    )
    _patch_run_agent(monkeypatch, agent_calls)

    assert main_module.main([]) == 0
    assert created == [{"base_url": DEFAULT_BASE_URL, "api_key": "ignored-locally"}]
    assert client.models.list_calls == 1
    assert len(agent_calls) == 1
    assert agent_calls[0]["client"] is client
    assert agent_calls[0]["model"] == "proxy-model"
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
        response=SimpleNamespace(data=[]),
        error=RuntimeError("must not be called"),
    )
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
    assert client.models.list_calls == 0
    assert agent_calls[0]["model"] == "explicit"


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
    _patch_run_agent(monkeypatch, agent_calls)

    assert main_module.main([]) == 1
    assert agent_calls == []
    captured = capsys.readouterr()
    assert "Error: Failed to list models from the proxy: boom" in captured.err
    assert "Using model" not in captured.out
