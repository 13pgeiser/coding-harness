# New tools: read_file, write_file, edit_file

Implement the following tools:
- read_file with robust range support
- write_file
- edit_file

Put all the tools in a separate file (`tool.py`).

Focus on robustness! If the operation is not possible, fail with
clear error messages to help the model.

In main(), add one more line to the prompt with the list of tools.

Something like:
> prompt += f"You can use the following tools: {<put the list of tools here>}\n"
after "Current directory: {Path.cwd()}\n"

Once you're done:
- update AGENTS.md if needed,
- delete TASK.md
- commit your changes.

