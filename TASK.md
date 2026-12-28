# Robustness!

1. Add a new parameter --step-timeout with default to 1800s.
   Make sure that any step gets cancelled if it takes more that the step
   timeout to execute it.

2. run_shell should start command in its own process group and on
   timeout SIGKILLs the entire process group so that no dangling
   processes are left. partial output written before the timeout
   is still reported; non-zero exit codes are included in the result.

3. write_file/edit_file should write atomically so an
   interrupted write can never leave a half-written file behind.

4. Invalid tool-call arguments (bad JSON) should be fed back to the model

5. Transient model request failures should be retried (potentially after
   sleeping 5s, 15s, 60s, 240s.

6. Tool execution (read_file, run_shell, ...) output is limited to
   MAX_TOOL_TOKEN=16384. You can use tiktoken to count. If it exceed
   inform both the model and the user.

7. Remove MAX_STEPS by an "infinite" loop, the step timeout and the
   guards in guard.py should be sufficient to protect the overall
   process.

In the default prompt, inform the model about the run_shell timeout
duration (currently 240s).

Once you're done:
- update AGENTS.md if needed,
- delete TASK.md
- commit your changes.
