# Compaction bug round 4

Compaction seems to work much better than before, thanks to the
multiple fixes already done.

in the folder compaction_bug_3/ there are logs with one remaining issue:

'''
╭─────────────────────────────────── Compaction failed ───────────────────────────────────╮
│ Context compaction returned a summary that does not follow the required format (missing │
│ sections or chat-template leakage); continuing with the full history.                   │
╰─────────────────────────────────────────────────────────────────────────────────────────╯
'''

Please have a detailed look and fix. Make sure not to break what already
works as expected.

When you're done, please:
- delete TASK.md
- run "make check"
- update AGENTS.md and or README.md if needed
- commit your changes
- run "make install"
