# Add --prompt

Add a new command line parameter to pass the prompt.

1. "--prompt" is given to the command line. Use it and do not pass
   "Implement TASK.md if it exists.\n" in the system prompt.

2. TASK.md really exists (check for it's presence). In this case,
   make sure "Implement TASK.md if it exists.\n" is appended to the
   system prompt.

3. None of the above. Stop with an error message in red.

Once you're done:
- update AGENTS.md if needed,
- delete TASK.md
- commit your changes.
