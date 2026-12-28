"""Minimal coding harness: an agent loop over an OpenAI-compatible API."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast

from openai import OpenAI

if TYPE_CHECKING:
    from collections.abc import Iterable

    from openai.types.chat import (
        ChatCompletion,
        ChatCompletionAssistantMessageParam,
        ChatCompletionMessageParam,
        ChatCompletionToolUnionParam,
    )

__all__ = [
    "DEFAULT_BASE_URL",
    "MAX_STEPS",
    "execute_tool",
    "main",
    "parse_args",
    "resolve_model",
    "run_agent",
    "tools",
]

DEFAULT_BASE_URL = "http://localhost:9931/v1"
MAX_STEPS = 100
_SHELL_TIMEOUT_SECONDS = 240


class _Completions(Protocol):
    """Structural type for ``client.chat.completions`` (SDK or test fake)."""

    def create(
        self,
        *,
        model: str,
        messages: Iterable[ChatCompletionMessageParam],
        tools: Iterable[ChatCompletionToolUnionParam],
    ) -> ChatCompletion:
        """Create a chat completion."""
        ...


class _Chat(Protocol):
    """Structural type for ``client.chat``."""

    @property
    def completions(self) -> _Completions:
        """Return the chat completions namespace."""
        ...


class _ChatClient(Protocol):
    """Structural type for a client exposing ``chat.completions.create``."""

    @property
    def chat(self) -> _Chat:
        """Return the chat namespace."""
        ...


class _Models(Protocol):
    """Structural type for ``client.models``.

    The list response is intentionally untyped (``object``): the SDK
    returns a typed object, but ``resolve_model`` also tolerates plain
    dict responses from proxies.
    """

    def list(self) -> object:
        """Return the proxy's model list response (SDK object or dict)."""
        ...


class _ModelsClient(Protocol):
    """Structural type for a client exposing ``models.list``."""

    @property
    def models(self) -> _Models:
        """Return the models namespace."""
        ...


# 1. Define the tools the agent can use
tools: list[ChatCompletionToolUnionParam] = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": (
                "Execute a shell command (e.g., run python scripts, pytest, ls, git)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The bash command to run",
                    },
                },
                "required": ["command"],
            },
        },
    },
]


# 2. Implement the tool functions locally
def execute_tool(name: str, args: dict[str, Any]) -> str:
    """Execute a tool by name and return its output as a string.

    Unknown tools and execution failures (missing/invalid arguments,
    timeouts, OS errors) are reported as strings instead of raising,
    so the agent loop can feed them back to the model.
    """
    if name != "run_shell":
        return f"Unknown tool: {name}"
    try:
        result = subprocess.run(  # noqa: S602 -- run_shell is intentionally a shell
            args["command"],
            check=False,
            capture_output=True,
            shell=True,
            text=True,
            timeout=_SHELL_TIMEOUT_SECONDS,
        )
    except (KeyError, OSError, TypeError, subprocess.SubprocessError) as exc:
        return f"Error executing {name}: {exc!s}"
    return f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"


# 3. The agent loop
def run_agent(
    client: _ChatClient,
    model: str,
    task: str,
    *,
    max_steps: int = MAX_STEPS,
) -> None:
    """Run the agent loop until the model stops calling tools.

    Each model response that requests tool calls is executed locally
    and the results are fed back into the conversation. The loop ends
    when a response has no tool calls, or after ``max_steps`` model
    calls (only function tool calls are registered; other tool-call
    types are skipped).
    """
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": ""},
        {"role": "user", "content": task},
    ]
    for step in range(1, max_steps + 1):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools,
        )
        msg = response.choices[0].message
        messages.append(
            cast(
                "ChatCompletionAssistantMessageParam",
                msg.model_dump(exclude_none=True),
            ),
        )

        # If the model didn't call a tool, it's finished and replying to the user
        if not msg.tool_calls:
            print(f"\n[Done]: {msg.content}")
            return

        # Execute every tool the model requested
        for tool_call in msg.tool_calls:
            if tool_call.type != "function":
                continue
            func_name = tool_call.function.name
            func_args = json.loads(tool_call.function.arguments)
            print(f"[Step {step}] Calling {func_name}({func_args})")

            result = execute_tool(func_name, func_args)

            # Feed the tool output back into the conversation history
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                },
            )
    print("\n[Stopped]: Reached maximum steps.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Minimal coding harness.")
    parser.add_argument(
        "--base-url",
        "--base_url",
        dest="base_url",
        default=DEFAULT_BASE_URL,
        help=f"Base URL of the OpenAI-compatible proxy (default: {DEFAULT_BASE_URL})",
    )
    parser.add_argument(
        "--model",
        dest="model",
        default=None,
        help="Model to use. If not given, the first model provided by the "
        "proxy (via GET /models) is used.",
    )
    return parser.parse_args(argv)


def _model_id(entry: object) -> str | None:
    """Return the id of a model entry, tolerating SDK objects and dicts."""
    if isinstance(entry, dict):
        return entry.get("id")
    return getattr(entry, "id", None)


def resolve_model(client: _ModelsClient, model: str | None = None) -> str:
    """Return ``model`` if given, otherwise the first model the proxy offers.

    Raises RuntimeError if no model was given and the proxy cannot
    provide one (request failure or empty model list).
    """
    if model:
        return model
    try:
        response = client.models.list()
    except Exception as exc:  # normalize any proxy error
        raise RuntimeError(f"Failed to list models from the proxy: {exc!s}") from exc
    data = (
        response.get("data")
        if isinstance(response, dict)
        else getattr(response, "data", None)
    )
    if not data:
        raise RuntimeError("No models available from the proxy.")
    first = _model_id(data[0])
    if not first:
        raise RuntimeError("First model returned by the proxy has no id.")
    return first


def main(argv: list[str] | None = None) -> int:
    """Run the harness: resolve the model and start the agent loop."""
    args = parse_args(argv)
    client = OpenAI(
        base_url=args.base_url,
        api_key="ignored-locally",
    )
    try:
        model = resolve_model(client, args.model)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Using model: {model} (base_url: {args.base_url})")
    prompt = (
        f"You are {model}, an expert senior software engineer.\n"
        "Your goal is to provide accurate, production-ready code and "
        "concise technical guidance.\n"
        f"Current directory: {Path.cwd()}\n"
        "Read AGENTS.md if it exists.\n"
        "Implement TASK.md if it exists.\n"
    )
    print(prompt)
    run_agent(client, model, prompt)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
