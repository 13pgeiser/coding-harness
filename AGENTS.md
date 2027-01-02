# AGENTS.md

Minimal coding harness: an agent loop over an OpenAI-compatible proxy
(`openai`, `rich`, `tiktoken`; unpinned, `requires-python >= 3.9`).
`README.md` is the user-facing overview (quick start, CLI, tools,
sessions); this file is the agent-facing detail. No CI or pre-commit
config — `make check` is the only gate.

## Commands

- `make run ARGS="--base-url http://localhost:9931/v1 --model MODEL"` —
  default goal; `ARGS` is expanded unquoted, so quote it on the command
  line. `make setup` creates `venv/` from `requirements.txt` if the
  stamp `venv/.setup-complete` is missing; editing `requirements.txt`
  re-creates the venv from scratch (`rm -rf venv`).
- `make check` — installs `requirements-dev.txt` (ruff, ty, pytest,
  pytest-cov, pytest-xdist) if needed, then in order: `ruff check .`,
  `ruff format --check .`, `ty check --python venv/bin/python .`,
  `pytest` with branch coverage. Must pass at **100% coverage**
  (`--cov-fail-under=100` in `pyproject.toml`).
- Focused test: `venv/bin/python -m pytest tests/test_package.py::test_version -q -n 0 --no-cov`
  — `-n 0` overrides the `-n auto` (pytest-xdist) in `addopts`, and
  `--no-cov` is required or the 100% gate fails a passing single test.
- `make release` — PyInstaller `--onefile` build to `dist/coding-harness`
  (host platform/Python only; fetches + SHA-256-verifies the
  `cl100k_base` table into git-ignored `build/tiktoken/` on first
  build). `make install` copies it to `~/bin/coding-harness`
  (`INSTALL_DIR` overrides). `make clean` removes `build/`/`dist/`;
  `make mrproper` also removes `venv/`.

## Layout / entrypoints

- `coding_harness/` is the package; `coding_harness/main.py`,
  `tool.py`, `ui.py` are thin compatibility facades re-exporting the
  same objects from their defining modules — `tests/test_facades.py`
  pins identity (`is`), so import/patch through them freely.
  `pyproject.toml` console script: `coding-harness = coding_harness.main:main`.
- Real entrypoints: `python -m coding_harness` via
  `coding_harness/__main__.py` (relative import, falling back to an
  absolute one when there is no parent package); the frozen executable
  uses the root-level `__main__.py`, which imports
  `coding_harness.main` absolutely. `coding_harness.spec` freezes that
  file and needs hidden import `tiktoken_ext.openai_public`
  (tiktoken discovers encodings dynamically).
- Core: `cli.py` (arg parsing + `main()`), `agent.py` (unbounded loop),
  `requests.py` (streaming/fallback/retries), `streaming.py`
  (parsing), `client.py` (model + context-limit resolution via
  `models.list()`), `config.py` (constants), `timeouts.py`
  (`run_with_timeout`). Tools: `tool_defs.py` (advertised schemas,
  shared constants), `tool_args.py` (validation), `files.py`,
  `shell.py`, `tokens.py`, `dispatch.py` (`execute_tool`).
  Plus `guard.py` (loop guard), `compaction.py`, `session.py`, and UI
  split as `ui_panels.py` / `ui_reasoning.py` / `ui_render.py`
  (rendering only; never changes what a tool returns to the model).

## CLI / task selection

Usage: `make run ARGS="[--base-url URL] [--model MODEL] [--step-timeout SECONDS] [--reasoning-effort LEVEL] [--prompt TEXT | --init] [--session PATH]"`.
Aliases: `--base_url`, `--step_timeout`, `--session-file` (no
underscore alias for `--reasoning-effort`).

- `--base-url` default `http://localhost:9931/v1`; `--model` default
  `None` → first model from `client.models.list()`.
- `--step-timeout` default `3600` (`0` disables); bounds one model
  request + stream consumption **or** one tool execution.
- `--reasoning-effort` ∈ `low|medium|high|xhigh`, default `high`;
  sent as `reasoning_effort` on streaming, fallback, and retried
  attempts alike. The stateless compaction summary sends none.
- Task source is decided before any client/model work: `--init` wins
  (appends `INIT_PROMPT` from `config.py` as the final prompt line),
  then `--prompt` (appended verbatim), then a `TASK.md` file in the
  cwd (`Path.is_file()`). `--init` and `--prompt` are mutually
  exclusive (argparse exit 2); either suppresses the
  `Implement TASK.md if it exists.` instruction. None of the three →
  red `error_panel`, return 1, proxy untouched. The prompt lists the
  tools right after the current-directory line and states the
  `run_shell` timeout.
- `--session` default `session.jsonl` in the cwd; if it already
  exists the user is asked to resume (EOF on stdin = decline,
  `KeyboardInterrupt` propagates); deleted on clean exit, left
  behind after a crash/Ctrl-C for the next start.

## Agent loop quirks

- No step cap. `run_with_timeout` runs the step on a **daemon
  thread** — a Python thread cannot be killed, so on timeout the
  caller stops waiting and the abandoned thread finishes in the
  background; only `run_shell`'s process-group SIGKILL actually
  interrupts work. Stream consumption is separately checked against
  the same deadline.
- Transient request failures (connection errors, timeouts, 429/5xx)
  retry with back-off `5s/15s/60s/240s` (`RETRY_DELAYS`), streaming
  first, falling back to non-streaming only when the proxy rejects
  streaming. Context usage comes from the proxy's reported usage,
  not a local estimate.
- Assistant messages are sanitised before re-sending:
  `_sanitize_assistant_message` rewrites tool calls whose
  `arguments` are not valid JSON (truncated mid-stream) to a
  parseable placeholder, so the next request cannot fail with
  `400: ... arguments is not JSON`; the invalid-arguments error is
  still fed back as a (token-capped) tool result. Non-streaming
  completions are likewise rebuilt from parsed tool calls
  (`streaming._handle_completion`).

## Tools

- `execute_tool` never raises: failures are returned as strings for
  the model, and argument aliases are accepted. Results over
  `MAX_TOOL_TOKENS=16384` tokens are truncated (head kept, notice
  naming the original count appended). Only a notice appended by
  `truncate_tool_output` itself (`is_truncated_output`) exempts a
  result from re-truncation: a `[output truncated` inside the
  *content* (e.g. a `grep` over a session log recording a truncated
  result) is data, not an exemption — substring-matching it let a
  323k-char dump in uncut and past the context limit.
- `read_file`: 1-based, inclusive `start_line`/`end_line`, `end_line`
  clamped to EOF, max `MAX_READ_LINES=2000` per call (longer ranges
  raise `ToolError`, not a silent cut). `write_file`/`edit_file` are
  atomic (temp file in the same directory + rename; parents created).
- `run_shell`: own process group (`start_new_session`), default
  240s timeout (`SHELL_TIMEOUT_SECONDS`, per-call `timeout`
  overrides); on timeout the whole group is SIGKILLed, partial
  output and the exit code are still reported.
- `tokens.py`: tiktoken `cl100k_base` is used **only** for the
  tool-output cap. Encoding uses `disallowed_special=()` so
  special-token literals (e.g. `< |endoftext|>`) count as ordinary
  BPE text and never raise; any encoder failure falls back to a
  4-chars/token estimate. In the frozen executable the BPE table is
  bundled and `_seed_bundled_encoding` seeds it into tiktoken's cache
  (SHA-1 of the URL, under `sys._MEIPASS` / next to the module);
  missing/mismatched/unwritable bundle silently falls back to
  download, then to the estimate.

## Guard (`guard.py`)

Referees every tool call before it runs and observes every result.
Detectors: identical/near-identical actions (tool name + canonical
args, similarity ≥ 0.9 over the trailing consecutive same-tool run
only; blocked on the 4th attempt, one-time allow after 3 blocks,
blocked calls not recorded in history; `read_file` requires an exact
match), state oscillation (SHA-256 file hashes around
`write_file`/`edit_file`; A → B → A flagged), and error signatures
(normalised, volatile parts stripped; same signature 4× in a row).
Detections are shown in a red `guard_panel` and fed back as a
`system` message. Only error/oscillation detections prune
repetitive tool results from the live history (`prune_messages`,
keeping the first) and rewrite the session log from the pruned
history (`SessionStore.sync_pruned`).

## Compaction (`compaction.py`)

When proxy-reported usage reaches 80% of the context limit
(`COMPACTION_RATIO`) or leaves < 24000 tokens
(`COMPACTION_MIN_REMAINING`), the middle of the history is
summarised by a stateless completion (no tools, no reasoning
effort) and replaced by a single summary message. The input is
built from the **live** middle slice only (`render_messages`), never
the session log; the previous summary is read from the live history
(`previous_summary_from`) and merged. The request is fitted into
the limit with a character budget reserving
`COMPACTION_OUTPUT_RESERVE` tokens (`fit_compaction_request`,
oldest turns dropped first, only `COMPACTION_FIT_FRACTION`=0.6 of
the budget used, each message capped at
`MAX_RENDERED_MESSAGE_CHARS`); an un-fittable request is never sent.
System prompt + initial goal are protected; the most recent 4
messages are kept verbatim (boundary enlarged so a tool-call pair
is never split, then bounded to `MAX_RECENT_CHARS` by moving oldest
recent messages into the middle slice). A reply is accepted only if
it carries all five `SUMMARY_SECTIONS` in order, each with content,
after `sanitize_summary_text` cuts chat-template leakage
(`< |eom|>`/`< |start|>`, ChatML `< |im_start|>`/`< |im_end|>`, and a
bare fake `assistant to=` turn). The validator
(`summary_validation_error`, behind `is_valid_summary`) is
line-anchored — a `##` mentioned inside a bullet does not count.
Non-conforming replies are retried once (`COMPACTION_MAX_ATTEMPTS=2`)
with the specific validation error appended as a user message; only
after both attempts fail is history left untouched (back-off for at
least one step, and the failure panel names the reason plus a
400-char preview of the rejected reply). Transport failures are not
retried here — `_request_response` already retries transient ones.
On success the session file is cleared and rewritten from the new
history (`SessionStore.rewrite`) and a blue `compaction_panel`
shows the original prompt plus the summary. The usage check only
runs *after* a step, on usage reported before the tool results just
appended, so one oversized result can jump the history past the
limit in a single step: a 400 `APIStatusError` whose message
mentions a context length (`requests._is_context_length_error`)
forces one compaction (ignoring the threshold and failure
back-off) and retries the step; a second rejection, a failed
compaction, or no known `context_limit` re-raises. Other 400s are
not retried.

## Session (`session.py`)

`SessionStore` appends one JSON object per line (JSONL) with atomic
rewrites (whole file rewritten per event), storing message copies.
It mirrors the live history: guard prune → `sync_pruned`,
compaction → `rewrite`, so resume never resurrects pruned or
compacted-away content.

## UI

All consoles come from `make_console`, forcing the 256-colour system
(`dark_orange` reasoning/spinner timers stay vivid orange on plain
`TERM=xterm`) and disabling highlighting. Displayed tool output is
capped at `MAX_TOOL_LINES=50` lines (`0` disables); a
token-truncated result gets a yellow `warning_panel`. The reasoning
panel is created lazily on the first reasoning text and shows only
the latest lines that fit the terminal. Outside Docker, `main()`
holds a warning banner for 2 seconds before continuing.

## Tests

Fakes, no network. `tests/test_tool.py` (tools), `test_main.py`
(core), `test_ui.py`, `test_facades.py`, `test_guard.py`,
`test_compaction.py`, `test_session.py`, `test_package.py`.
`tests/conftest.py` chdirs every test into its own `tmp_path`
(autouse), so no test touches the repo root (e.g. a leftover
`session.jsonl`) and the suite is safe under `-n auto`.

## Commits

Add a `Co-authored-by: <your name>` trailer (recent commits use
`Co-authored-by: Muse-Glimmer-1.5-30B-IQ4R`).