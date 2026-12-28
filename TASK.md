# Loop detection

Because LLMs can get stuck repeating the same failing edit or endlessly
re-running a broken test, the harness should act as a referee.

## Loop & Repetition Detection

- Identical Action: Before executing a tool call
  (like edit_file or bash), the harness computes a similarity score
  with the tool name and its arguments. If the model tries to run
  a command almost identical or apply the same diff 4 times in a
  row, the harness blocks it.

- State Oscillation Detection: Advanced harnesses track file hashes
  across turns. If the model alternates between two states
  (e.g., adding an import in Step 3, deleting it in Step 4, and adding
  it back in Step 5), the harness flags a cycle.
  
- Error Signature Tracking: If the terminal outputs the exact same
  compiler error or stack trace four times consecutively, the harness
  recognizes that the model's current approach is failing.

## Automated Interventions & Recovery

When a loop is detected, the harness doesn't crash; it tries to break
the model out of its rut:

- System Prompt Injection: The harness intercepts the loop and injects
  a system message into the conversation history—such as
  "You have already tried this exact edit and it resulted in the same
  error. Stop and try a completely different approach."

- Context Pruning / Summarization: Loops often happen because the
  context window gets polluted with massive, repetitive error logs.
  The harness may truncate old terminal outputs so the model can focus
  clearly on the original goal.

## Implementation

Put the code in a separate file (`guard.py`). Please make the harness
intervention evident to the user too by putting them in red boxes.
Focus on robustness. If you think about good improvements, please proceed
to integrate them.

Once you're done:
- update AGENTS.md if needed,
- delete TASK.md
- commit your changes.
