import argparse
import json
import os
import subprocess
import sys
from openai import OpenAI

DEFAULT_BASE_URL = "http://localhost:9931/v1"

# 1. Define the tools the agent can use
tools = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Execute a shell command (e.g., run python scripts, pytest, ls, git).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The bash command to run"}
                },
                "required": ["command"],
            },
        },
    }
]

# 2. Implement the tool functions locally
def execute_tool(name: str, args: dict) -> str:
    try:
        if name == "run_shell":
            res = subprocess.run(
                args["command"], shell=True, capture_output=True, text=True, timeout=240
            )
            return f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        return f"Unknown tool: {name}"
    except Exception as e:
        return f"Error executing {name}: {str(e)}"

# 3. The Agent Loop
def run_agent(client, model, task: str):
    messages = [
        {
            "role": "system",
            "content": "",
        },
        {"role": "user", "content": task},
    ]
    step = 0
    while True:
        step += 1
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools,
        )

        msg = response.choices[0].message
        messages.append(msg)

        # If the model didn't call a tool, it's finished and replying to the user
        if not msg.tool_calls:
            print(f"\n[Done]: {msg.content}")
            return

        # Execute every tool the model requested
        for tool_call in msg.tool_calls:
            func_name = tool_call.function.name
            func_args = json.loads(tool_call.function.arguments)
            print(f"[Step {step}] Calling {func_name}({func_args})")

            result = execute_tool(func_name, func_args)

            # Feed the tool output back into the conversation history
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })

    print("\n[Stopped]: Reached maximum steps.")


def parse_args(argv=None):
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


def _model_id(entry):
    """Return the id of a model entry, tolerating SDK objects and dicts."""
    if isinstance(entry, dict):
        return entry.get("id")
    return getattr(entry, "id", None)


def resolve_model(client, model=None) -> str:
    """Return `model` if given, otherwise the first model the proxy offers.

    Raises RuntimeError if no model was given and the proxy cannot
    provide one (request failure or empty model list).
    """
    if model:
        return model
    try:
        response = client.models.list()
    except Exception as e:
        raise RuntimeError(f"Failed to list models from the proxy: {e}") from e
    data = getattr(response, "data", None)
    if data is None and isinstance(response, dict):
        data = response.get("data")
    if not data:
        raise RuntimeError("No models available from the proxy.")
    first = _model_id(data[0])
    if not first:
        raise RuntimeError("First model returned by the proxy has no id.")
    return first


def main(argv=None) -> int:
    args = parse_args(argv)
    client = OpenAI(
        base_url=args.base_url,
        api_key="ignored-locally",
    )
    try:
        model = resolve_model(client, args.model)
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    print(f"Using model: {model} (base_url: {args.base_url})")
    prompt = f'You are {model}, an expert senior software engineer.\n'
    prompt += 'Your goal is to provide accurate, production-ready code and concise technical guidance.\n'
    prompt += f'Current directory: {os.getcwd()}\n'
    prompt += 'Read AGENTS.md if it exists.\n'
    prompt += 'Implement TASK.md if it exists.\n'
    print(prompt)
    run_agent(client, model, prompt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
