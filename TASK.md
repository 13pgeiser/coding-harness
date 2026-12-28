# Integrate rich to have a nice terminal UI

1. Tools execution: boxed (white):
   Run_shell: stdout in green, stderr in red.
   Edit_file: display the changes like a diff.
   Read_file: display capped content (see 6.)
   Write_file: display capped content (see 6.)

2. Reasoning of the model in an (vivid!) orange (both box and text).
   Important: reasoning should flow **live**. The box should
   continue to show the latest reasoning lines, even when the content
   reaches the size of the current terminal window.

3. Step number shoud show the current context usage over the maximum
   context limit (both values should be available from the proxy).

4. Messages from the model should have a vivid violet box around them.

5. A spinner should count the elasped time waiting for the model or
   waiting for the tool execution.

6. All tools (run_shell, read_file, edit_file should cap the maximum
   number of lines displayed to MAX_TOOL_LINES=50 lines. If the quantity
   of line is bigger, display the number of hidden lines. If
   MAX_TOOL_LINES is set to 0 it should display all lines.

7. Detect docker execution. If not in docker, print a read banner during
   2s (before continuing) to warn the user.

Orange is hard to get right:
the colour *name* (`orange3` → `dark_orange`). Rich's default
`color_system="auto"` detects plain `TERM=xterm` (no `256color`/`kitty`
suffix, no `COLORTERM`) as the 16-colour `standard` system, where every
orange — named or hex — downgrades to bright red (`91`).
Force `color_system="256"` plus `highlight=False`, so plain `console.print()`
step headers/prompt aren't repr-highlighted when colours are forced).

Once you're done:
- update AGENTS.md if needed,
- delete TASK.md
- commit your changes.
