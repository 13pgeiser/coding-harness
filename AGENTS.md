# AGENTS.md

Minimal coding harness.

- `coding_harness/` is the Python package. `coding_harness/tool.py`
  contains all the tools (`run_shell`, `read_file`, `write_file`,
  `edit_file`), the advertised `tools` list, and `execute_tool`
  (which reports failures as strings for the model). `read_file`
  returns 1-based, line-numbered ranges (`start_line`/`end_line`,
  inclusive, `end_line` clamped to EOF, max 2000 lines); file writes
  are atomic (temp file in the same directory + rename, so an
  interrupted write can never leave a half-written file behind).
  `run_shell` runs the command in its own process group
  (`start_new_session`) with a 240s default timeout: on timeout the
  whole group is SIGKILLed, partial output is kept, and the exit
  code is always reported (an optional per-call `timeout` overrides
  the default). `execute_tool` truncates any result over
  `MAX_TOOL_TOKENS=16384` tokens (counted with tiktoken `cl100k_base`,
  falling back to a character estimate when the encoder is
  unavailable) and appends a notice naming the original token count.
  `coding_harness/main.py` contains the agent loop, CLI parsing, and
  model resolution, and `python -m coding_harness` (via
  `coding_harness/__main__.py`) is the entry point. `main()` lists the
  tools in its prompt right after the current-directory line, and
  also informs the model of the `run_shell` timeout. The agent loop
  is unbounded (no step cap); each step is bounded by
  `--step-timeout` (default 1800s; `0` disables it), enforced by
  `run_with_timeout` (model request + stream consumption, with a
  stream deadline) and per tool execution, and transient model
  request failures (connection errors, timeouts, 429/5xx) are
  retried with 5s/15s/60s/240s back-off. The loop requests streamed
  responses (falling back to a non-streaming request when the proxy
  rejects streaming), shows reasoning live, and prints step headers
  with the context usage reported by the proxy against the context
  limit from `client.models.list()` (`resolve_context_limit`).
- `coding_harness/guard.py` contains the loop guard (`LoopGuard`):
  it referees every tool call before it runs and observes every
  result afterwards. Three detectors: identical/near-identical
  actions (tool name + canonicalised arguments, similarity ≥ 0.9 over
  the trailing consecutive run of same-tool calls only, blocked on the
  4th consecutive attempt, escalating to a one-time allow after 3
  blocks; read-only `read_file` requires an exact match, so reading
  different files/ranges never counts), state oscillation (SHA-256 file hashes
  before/after `write_file`/`edit_file`; A → B → A is flagged),
  and error signatures (normalised, volatile parts removed; the same
  signature 4 times in a row is flagged). Detections are shown to
  the user in a red `guard_panel` box and fed back as a `system`
  message; on error/oscillation detections, repetitive tool results
  are pruned from the history (`prune_messages`, keeping the first).
- `coding_harness/ui.py` contains the Rich terminal UI (rendering
  only; it never changes what a tool returns to the model). All
  consoles come from `make_console`, which forces the 256-colour
  system (so `dark_orange` reasoning stays vivid orange on plain
  `TERM=xterm` terminals) and disables highlighting. Tool calls and
  results are white panels (shell stdout green, stderr red;
  `edit_file` as a diff), model messages are vivid violet panels,
  reasoning is a live vivid-orange panel showing only the latest
  lines that fit the terminal (created only on the first reasoning
  text, so no empty panel is shown before the model sends any), and
  spinners count elapsed seconds
  (`ElapsedSecondsColumn`, e.g. `3.2s`) while waiting for the model
  or a tool. Displayed tool output is capped
  at `MAX_TOOL_LINES=50` lines (`0` disables capping) with a
  hidden-line count; a result truncated by `MAX_TOOL_TOKENS` is
  flagged with a yellow `warning_panel` for the user (the model
  sees the notice inside the result). Outside Docker, `main()` shows a warning banner
  held for 2 seconds before continuing.
- `tests/` contains the pytest suite for the package (fakes, no network):
  `tests/test_tool.py` covers `tool.py`, `tests/test_main.py` covers
  `main.py`, `tests/test_ui.py` covers `ui.py`, and
  `tests/test_guard.py` covers `guard.py`.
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

Usage: `make run ARGS="[--base-url URL] [--model MODEL] [--step-timeout SECONDS]"`

- `--base-url` (alias `--base_url`): base URL of the OpenAI-compatible
  proxy. Default: `http://localhost:9931/v1`.
- `--model`: model to use. Default: `None`. If not given, the model name
  is the first one the proxy provides (`client.models.list()`).
- `--step-timeout` (alias `--step_timeout`): seconds allowed for one
  agent step (model request plus stream consumption, or one tool
  execution) before it is cancelled. Default: `1800`. `0` disables it.

When commiting, add "Co-authored-by: <your name>"