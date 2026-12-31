# AGENTS.md

Minimal coding harness.

- `coding_harness/` is the Python package, split by concern into
  small modules; `coding_harness/main.py`, `coding_harness/tool.py`
  and `coding_harness/ui.py` are thin compatibility facades that
  re-export the same objects from their defining modules
  (`tests/test_facades.py` pins the identity). The tools live in
  `coding_harness/tool_defs.py` (advertised `tools` list and shared
  constants), `coding_harness/files.py` (`read_file`, `write_file`,
  `edit_file`), `coding_harness/shell.py` (`run_shell`),
  `coding_harness/tokens.py` (token counting/truncation), and
  `coding_harness/dispatch.py` (`execute_tool`, which reports
  failures as strings for the model); argument validation is shared
  in `coding_harness/tool_args.py`. `read_file`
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
  Token counting encodes special-token literals (e.g. `< |endoftext|>`)
  as ordinary BPE text via `disallowed_special=()` — never raising and
  never collapsing them to a single special token — and degrades to
  the character estimate if encoding fails, so `count_tokens` /
  `truncate_tool_output` never raise on arbitrary tool output.
  tiktoken is used *only* for this tool-output cap: compaction
  triggers purely on the proxy-reported usage (the proxy is the
  reference for context size and limits) and fits its request with
  a character-based budget. The `cl100k_base`
  BPE table is normally downloaded on first use; in the frozen
  executable it is bundled inside the single file (`coding_harness.spec`
  fetches and SHA-256-verifies it at build time) and
  `tokens._seed_bundled_encoding` seeds it into tiktoken's cache (under
  `sys._MEIPASS` / next to the module, keyed by the SHA-1 of the URL)
  so token counting works offline; a missing/mismatched/unwritable
  bundle silently falls back to the download path.
  The harness core lives in `coding_harness/cli.py` (CLI parsing and
  `main()`), `coding_harness/agent.py` (the agent loop),
  `coding_harness/requests.py` (model requests, retries, step
  timeouts), `coding_harness/streaming.py` (response parsing),
  `coding_harness/client.py` (model resolution) and
  `coding_harness/config.py` (CLI constants); `python -m coding_harness` (via
  `coding_harness/__main__.py`) is the entry point.
  `coding_harness/__main__.py` falls back to an absolute import when
  the relative one fails (the PyInstaller layout, where the script
  runs with no parent package); the frozen executable uses the
  root-level `__main__.py` script instead, which imports
  `coding_harness.main` absolutely. `main()` lists the tools in its
  prompt right after the current-directory line, and
  also informs the model of the `run_shell` timeout. The task source
  is decided before any client/model work: `--init` wins, appending
  `INIT_PROMPT` (create or update `AGENTS.md`) as the final line and
  suppressing the `Implement TASK.md if it exists.` instruction, even
  if `TASK.md` exists; it is mutually exclusive with `--prompt`
  (argparse exits 2). An explicit `--prompt` is likewise appended
  verbatim (as its own final line) and suppresses the `TASK.md`
  instruction; without either, a `TASK.md` file in the current
  directory (`TASK_MD_FILE`, checked with `Path.is_file()`) appends
  that instruction; with none of the three, `main()` prints a red
  `error_panel` and returns 1. The agent loop
  is unbounded (no step cap); each step is bounded by
  `--step-timeout` (default 3600s; `0` disables it), enforced by
  `run_with_timeout` (model request + stream consumption, with a
  stream deadline) and per tool execution, and transient model
  request failures (connection errors, timeouts, 429/5xx) are
  retried with 5s/15s/60s/240s back-off. The loop requests streamed
  responses (falling back to a non-streaming request when the proxy
  rejects streaming), shows reasoning live, and prints step headers
  with the context usage reported by the proxy against the context
  limit from `client.models.list()` (`resolve_context_limit`).
  Assistant messages stored in the history are sanitised before
  they are ever re-sent: a tool call whose `arguments` are not
  valid JSON (truncated mid-stream) is rewritten to a parseable
  placeholder (`_sanitize_assistant_message`, in `agent.py`) so
  the next request cannot be rejected with `400: ... arguments is
  not JSON` -- the invalid-arguments error is still fed back to
  the model as a tool result, capped by `MAX_TOOL_TOKENS` like
  any other tool result so a huge truncated body is not echoed
  back verbatim. Non-streaming completions are
  likewise rebuilt from the parsed tool calls (`streaming.
  _handle_completion`) instead of dumping the raw SDK message.
  Every
  agent request carries the `reasoning_effort` selected by
  `--reasoning-effort` (low/medium/high/xhigh, default high, sent
  via the SDK's `reasoning_effort` parameter on streaming, fallback
  and retried attempts alike); the stateless compaction summary
  request sends no reasoning effort.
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
  are pruned from the history (`prune_messages`, keeping the first)
  and the session log is rewritten from the pruned history
  (`SessionStore.sync_pruned`) so the pruned results are gone from
  the session file too.
- The Rich terminal UI (rendering only; it never changes what a
  tool returns to the model) is split into `coding_harness/ui_panels.py`
  (panels, formatting, diffs), `coding_harness/ui_reasoning.py`
  (live reasoning panel and elapsed-time spinners) and
  `coding_harness/ui_render.py` (tool-call rendering and the
  not-in-Docker banner). All
  consoles come from `make_console`, which forces the 256-colour
  system (so `dark_orange` reasoning stays vivid orange on plain
  `TERM=xterm` terminals) and disables highlighting. Tool calls and
  results are white panels (shell stdout green, stderr red;
  `edit_file` as a diff), model messages are vivid violet panels,
  reasoning is a live vivid-orange panel showing only the latest
  lines that fit the terminal (created only on the first reasoning
  text, so no empty panel is shown before the model sends any), fatal
  start-up errors (no task given) are a red `error_panel`, and
  spinners count elapsed seconds
  (`ElapsedSecondsColumn`, e.g. `3.2s`) while waiting for the model
  or a tool; when a step timeout bounds the wait, the timer also
  shows the time left until the step would be cancelled
  (`<elapsed>s / <remaining>s`, e.g. `50.7s / 3549.3s` for the
  3600s default). The timer renders in `dark_orange` — the same
  vivid orange as the reasoning panel — instead of Rich's default
  yellow `progress.elapsed` style. Displayed tool output is capped
  at `MAX_TOOL_LINES=50` lines (`0` disables capping) with a
  hidden-line count; a result truncated by `MAX_TOOL_TOKENS` is
  flagged with a yellow `warning_panel` for the user (the model
  sees the notice inside the result). A successful compaction is
  shown in a blue `compaction_panel` carrying the original prompt
  plus the new summary, so the compaction result is obvious to the
  user. Outside Docker, `main()` shows a warning banner
  held for 2 seconds before continuing.
- `coding_harness/compaction.py` contains client-side context
  compaction: when the proxy-reported usage reaches 80% of the
  context limit (`COMPACTION_RATIO`) or leaves fewer than 24000
  tokens (`COMPACTION_MIN_REMAINING`), the middle of the history is
  summarised by a separate stateless completion (no tools, long
  timeout, no reasoning effort) and replaced by a single summary
  message. The summarisation input is built from the **live** middle
  slice only (`render_messages`: role + content + compact tool calls,
  no JSON envelope), never from the session event log, which may hold
  guard-pruned tool results; the previous summary is read from the
  live history (`previous_summary_from`) and merged by the model. The
  request is fitted into the context limit with a character-based
  budget reserving `COMPACTION_OUTPUT_RESERVE` tokens for the output
  (`fit_compaction_request`, dropping the oldest turns first); an
  un-fittable request is never sent. The fit is deliberately
  conservative -- only `COMPACTION_FIT_FRACTION` (0.6) of the
  available budget, because a flat 4 chars/token understates code,
  hex dumps and base64-ish payloads -- and each rendered message
  is capped at `MAX_RENDERED_MESSAGE_CHARS` characters
  (`render_messages`), so one giant `write_file` cannot dominate
  the summarisation input. The summariser prompt
  (`COMPACTION_SYSTEM_PROMPT`) demands a complete, grounded
  five-section checkpoint (`SUMMARY_SECTIONS`), and a reply is
  accepted only if it carries all five sections in order
  (`is_valid_summary`); chat-template leakage (`< |eom|>` /
  `< |start|>`) is cut off first (`sanitize_summary_text`), and
  a non-conforming reply is treated as a failed compaction
  (history untouched, back-off) rather than installed as the only
  record of the compacted turns. The system prompt and initial
  goal are protected and the most recent 4 messages are kept
  verbatim; the recent slice is enlarged so a tool-call pair is never
  split (`adjust_boundary`) and then size-bounded to
  `MAX_RECENT_CHARS` (oldest recent messages move into the middle
  slice, never the last one), so a giant `write_file` call and its
  error echo cannot survive compaction verbatim and keep the
  history at the limit. On success the session file is cleared
  and rewritten from the new history (prefix + summary + recent
  messages, `SessionStore.rewrite`) and the original prompt plus the
  summary are shown in a blue `compaction_panel`; a failed
  summarisation leaves the history untouched and backs off until the
  next step.
- `coding_harness/session.py` contains the resumable session log:
  `SessionStore` appends every exchange as one JSON object per line
  (JSONL) with atomic rewrites, storing messages as copies; `main()`
  asks whether to resume an existing file (replaying it via
  `replay_events`) and deletes the file on clean exit, so a crash or
  Ctrl-C leaves it behind for the next start. The log mirrors the
  live history: a guard prune rewrites it from the pruned list
  (`sync_pruned`) and a compaction rewrites it from the compacted
  history (`rewrite`), so a resume never resurrects pruned or
  compacted-away content. `--session`/`--session-file` selects the
  path (default `session.jsonl`).
- `tests/` contains the pytest suite for the package (fakes, no network):
  `tests/test_tool.py` covers the tool submodules, `tests/test_main.py`
  covers the harness core, `tests/test_ui.py` covers the UI
  submodules, `tests/test_facades.py` pins the `main`/`tool`/`ui`
  re-exports, and
  `tests/test_guard.py` covers `guard.py`. The suite runs in parallel
  under pytest-xdist (`-n auto` in `pyproject.toml` `addopts`, with
  pytest-cov still combining per-worker coverage to the 100% gate);
  `pytest -n 0` runs it serially. `tests/conftest.py` chdirs every
  test into its own `tmp_path` (autouse), so no test can read or
  write the repository root (e.g. a leftover `session.jsonl`) and
  the suite is safe to run in parallel.
- `coding_harness.spec` is the PyInstaller spec for the single-file
  executable: it freezes the root-level `__main__.py` with
  `tiktoken_ext.openai_public` as a hidden import (tiktoken discovers
  encodings dynamically) and bundles the verified `cl100k_base`
  table. `requirements-release.txt` holds the release-only
  dependencies (PyInstaller), layered on top of `requirements.txt`
  by `make release`/`make install` just like `requirements-dev.txt`
  is for `make check`.
- `Makefile` manages the venv and launching the application:
  - `make setup` creates `venv/` (and installs `requirements.txt`) if it
    does not already exist.
  - `make run` ensures the venv/dependencies are set up, then starts the
    application. Pass arguments via `ARGS`, e.g.
    `make run ARGS="--base-url http://localhost:9931/v1 --model MODEL"`.
  - `make check` installs `requirements-dev.txt` (ruff, ty, pytest,
    pytest-cov, pytest-xdist) into `venv/` if needed, then runs
    `ruff check`, `ruff format --check`, `ty check`, and `pytest`
    with branch coverage (in parallel via pytest-xdist, see
    `tests/` above). It must pass with 100% coverage.
  - `make release` installs `requirements-release.txt` (PyInstaller)
    into `venv/` if needed, then builds the single-file executable
    `dist/coding-harness` (`--onefile`, host platform/Python only).
    `make install` depends on `release` and copies the executable to
    `~/bin/coding-harness` (`INSTALL_DIR` overrides the destination).
  - `make clean` removes `build/` and `dist/`; `make mrproper` removes
    `venv/` (and the build artifacts).

Tool configuration lives in `pyproject.toml`: `[tool.ruff]`,
`[tool.ty]`, `[tool.pytest.ini_options]`, and `[tool.coverage.*]`.
Runtime dependencies are in `requirements.txt`; dev-only dependencies
(linting, type checking, tests) are in `requirements-dev.txt`.

## Command line parameters

Usage: `make run ARGS="[--base-url URL] [--model MODEL] [--step-timeout SECONDS] [--reasoning-effort LEVEL] [--prompt TEXT | --init] [--session PATH]"`

- `--base-url` (alias `--base_url`): base URL of the OpenAI-compatible
  proxy. Default: `http://localhost:9931/v1`.
- `--model`: model to use. Default: `None`. If not given, the model name
  is the first one the proxy provides (`client.models.list()`).
- `--step-timeout` (alias `--step_timeout`): seconds allowed for one
  agent step (model request plus stream consumption, or one tool
  execution) before it is cancelled. Default: `3600`. `0` disables it.
- `--reasoning-effort`: reasoning effort sent as `reasoning_effort`
  with every agent request. One of `low`, `medium`, `high`, `xhigh`.
  Default: `high`.
- `--prompt`: task prompt to run, appended verbatim to the system
  prompt. Default: `None`. When given it replaces the default task:
  the `Implement TASK.md if it exists.` instruction is not added,
  even if `TASK.md` exists. Without `--prompt` or `--init`, a
  `TASK.md` file in the current directory selects that default task;
  with none of the three, the harness stops with a red error message
  (exit 1) before contacting the proxy.
- `--init` (flag): ask the model to create or update `AGENTS.md` in
  the current directory (`INIT_PROMPT` in `config.py`, appended as
  the final line of the system prompt). Cannot be combined with
  `--prompt` (exit 2); has priority over `TASK.md` like `--prompt`:
  the `Implement TASK.md if it exists.` instruction is not added,
  even if `TASK.md` exists.
- `--session` (alias `--session-file`): session event log to resume
  from / record into. Default: `session.jsonl` in the current
  directory. If the file already exists the user is asked whether to
  resume it; the file is deleted on clean exit.

When commiting, add "Co-authored-by: <your name>"