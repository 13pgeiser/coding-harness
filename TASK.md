# Compaction bug.

Please have a look at compaction_error.log. It's full of errors like:

'''
Step 343 · context: 242421/262144 (92.5%)
⠏ Waiting for the model… 7.1s / 3592.9s
╭───────────────────────────────────── Step 343 · run_shell ──────────────────────────────────────╮
│ {                                                                                               │
│   "command": "python3 -c \"\natr = bytes([0x3B, 0x0D, 0x00, 0x00, 0x73, 0x00, 0x00, 0xC0, 0x31, │
│ 0x16, 0x05, 0x90, 0x00, 0x0D])\nchk = 0\nfor b in atr[:-1]: chk ^= b\nprint('computed:',        │
│ hex(chk), 'stored:', hex(atr[-1]), 'match:', chk == atr[-1])\nprint('T0:', hex(atr[1]), 'K:',   │
│ atr[1] & 0xf, 'historical len:', len(atr)-2-2)\n\""                                             │
│ }                                                                                               │
╰─────────────────────────────────────────────────────────────────────────────────────────────────╯
⠋ Running run_shell… 0.1s / 3599.9s
╭─────────────────────────────────────── run_shell result ────────────────────────────────────────╮
│ STDOUT:                                                                                         │
│ exit code: 0                                                                                    │
│ STDOUT:                                                                                         │
│ computed: 0x37 stored: 0xd match: False                                                         │
│ T0: 0xd K: 13 historical len: 10                                                                │
│                                                                                                 │
│ STDERR:                                                                                         │
│                                                                                                 │
╰─────────────────────────────────────────────────────────────────────────────────────────────────╯
⠋ Compacting context… 0.1s / 3599.9s
╭─────────────────────────────────────── Compaction failed ───────────────────────────────────────╮
│ Context compaction failed (Error code: 400 - This model's maximum context length is 262144      │
│ tokens: the request (419465 tokens) exceeds the available context size (262144 tokens) and      │
│ leaves nothing to generate into; shorten the prompt by at least 157322 tokens); continuing with │
│ the full history.                                                                               │
╰─────────────────────────────────────────────────────────────────────────────────────────────────╯
'''

This is just an example. The first compaction error is correctly triggered at 80%.
The matching failing session is in compaction_error_session.jsonl.

There is already an analysis of the problem in analysis.md

I would expect the compaction to:
- Ask the model to summarize the previous session history.
- When loop / oscillation detection triggers, it should correctly remove
  the tools calls from the session file.
- The session content only should be sent for the summary (currently not
  the case).
- I would expect to see: the original prompt + this summary in a blue
  box so that the result of the compaction is obvious to the user.
- original prompt + summary + last steps to be used to restart the session.
  The session file is cleared and fed with these new information
  In this case, the expected context size should be well below 40000 tokens.
  (potential even in the order of 20000 if the summary is good thanks
  to the COMPACTION_SYSTEM_PROMPT).

Do not use tiktoken anywhere (but to cap tool output only) as the proxy
is the reference about the context size and the context limits.

Once you're done:
- update AGENTS.md if needed,
- delete TASK.md
- commit your changes.
