# AGENTS.md

Minimal coding harness.

- `coding_harness/` is the Python package. `coding_harness/main.py`
  contains the tools (`run_shell`) and the agent loop, and
  `python -m coding_harness` (via `coding_harness/__main__.py`) is the
  entry point.
- `tests/` contains the pytest suite for the package (fakes, no network).
- `Makefile` manages the venv and launching the application:
  - `make setup` creates `venv/` (and installs `requirements.txt`) if it
    does not already exist.
  - `make run` ensures the venv/dependencies are set up, then starts the
    application. Pass arguments via `ARGS`, e.g.
    `make run ARGS="--base-url http://localhost:9931/v1 --model MODEL"`.
  - `make check` installs `requirements-dev.txt` (ruff, ty, pytest,
    pytest-cov) into `venv/` if needed, then runs `ruff check`,
    `ruff format --check`, `ty check`, and `pytest` with branch
    coverage. It must pass with 100% coverage.
  - `make mrproper` removes `venv/`.

Tool configuration lives in `pyproject.toml`: `[tool.ruff]`,
`[tool.ty]`, `[tool.pytest.ini_options]`, and `[tool.coverage.*]`.
Runtime dependencies are in `requirements.txt`; dev-only dependencies
(linting, type checking, tests) are in `requirements-dev.txt`.

## Command line parameters

Usage: `make run ARGS="[--base-url URL] [--model MODEL]"`

- `--base-url` (alias `--base_url`): base URL of the OpenAI-compatible
  proxy. Default: `http://localhost:9931/v1`.
- `--model`: model to use. Default: `None`. If not given, the model name
  is the first one the proxy provides (`client.models.list()`).

When commiting, add "Co-authored-by: <your name>"
