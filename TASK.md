# --reasoning-effort

Add a new option: --reasoning-effort taking:
- low
- medium
- high
- xhigh

With default to high.

Change DEFAULT_STEP_TIMEOUT from 1800 to 3600 s.

Update the UI to:
- keep currently implemented time spent
- add decrementing time until step exhaustion.

Before:
> ⠸ Waiting for the model… 50.7s
After:
> ⠸ Waiting for the model… 50.7s / 3549.3s

Change the color of the timer from the current one (dark orange) to the
one used in reasoning (vivid orange).

Once you're done:
- update AGENTS.md if needed,
- delete TASK.md
- commit your changes.
