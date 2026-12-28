# AGENTS.md

Minimal coding harness.

- `coding_harness/` is the Python package. `coding_harness/main.py`
  contains the tools (`run_shell`) and the agent loop, and
  `python -m coding_harness` (via `coding_harness/__main__.py`) is the
  entry point.
- `Makefile` manages the venv and launching the application:
  - `make setup` creates `venv/` (and installs `requirements.txt`) if it
    does not already exist.
  - `make run` ensures the venv/dependencies are set up, then starts the
    application. Pass arguments via `ARGS`, e.g.
    `make run ARGS="--base-url http://localhost:9931/v1 --model MODEL"`.
  - `make mrproper` removes `venv/`.

## Command line parameters

Usage: `make run ARGS="[--base-url URL] [--model MODEL]"`

- `--base-url` (alias `--base_url`): base URL of the OpenAI-compatible
  proxy. Default: `http://localhost:9931/v1`.
- `--model`: model to use. Default: `None`. If not given, the model name
  is the first one the proxy provides (`client.models.list()`).

When commiting, add "Co-authored-by: <your name>"
