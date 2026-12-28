# AGENTS.md

Minimal coding harness.

- main.sh creates a venv and launch main.py
- main.py contains the tools: run_shell.

## Command line parameters

Usage: `./main.sh [--base-url URL] [--model MODEL]`

- `--base-url` (alias `--base_url`): base URL of the OpenAI-compatible
  proxy. Default: `http://localhost:9931/v1`.
- `--model`: model to use. Default: `None`. If not given, the model name
  is the first one the proxy provides (`client.models.list()`).

main.sh forwards its arguments to main.py (`"$@"`).

When commiting, add "Co-authored-by: <your name>"
