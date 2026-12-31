# Compaction bug again.

Please look at the files in compaction_bug_2/ folder. There is
a terminal log and a session file.

There are 2 issues:

1. At the end, the compaction does a nice summary but it seems we
exhaust the token budget (I don't understand why, as original prompt +
summary cannnot be big).

2. Multiple previous compaction generated very pool summaries. It should
be heavily improved.

'''
⠋ Compacting context… 2418.4s / 1181.6s������������������������������������������������������������
╭─────────────────────────────────────── Context compacted ───────────────────────────────────────╮
│ Original prompt:                                                                                │
│                                                                                                 │
│ You are Muse-Glimmer-1.5-30B-IQ4R, an expert senior software engineer.                          │
│ Your goal is to provide accurate, production-ready code and concise technical guidance.         │
│ Current directory: /home/phoenix/pgeiser/embedded/tinyusb-ccid                                  │
│ You can use the following tools: run_shell, read_file, write_file, edit_file                    │
│ run_shell commands time out after 240s and are killed (whole process group, SIGKILL); partial   │
│ output and the exit code are still reported, so keep commands bounded and prefer                │
│ non-interactive, terminating commands.                                                          │
│ Read AGENTS.md if it exists.                                                                    │
│ Implement TASK.md if it exists.                                                                 │
│                                                                                                 │
│                                                                                                 │
│ Compaction summary:                                                                             │
│                                                                                                 │
│ RSA layer generalized — now checking how GnuPG encodes Ed25519/Curve25519 OIDs for the          │
│ fingerprint, so the key generator matches `store_fpr` exactly.<|eom|><|start|>assistant         │
│ to=run_shell<|message|>command:sed -n '120,360p' gnupg-2.4.7/common/openpgp-oid.c               │
│                                                                                                 │
│ Compacted 202 message(s) (232190 of 262144 tokens used).                                        │
╰─────────────────────────────────────────────────────────────────────────────────────────────────╯
'''

'''
⠏ Compacting context… 116.0s / 3484.0s�������������������������������������������������������������
╭─────────────────────────────────────── Context compacted ───────────────────────────────────────╮
│ Original prompt:                                                                                │
│                                                                                                 │
│ You are Muse-Glimmer-1.5-30B-IQ4R, an expert senior software engineer.                          │
│ Your goal is to provide accurate, production-ready code and concise technical guidance.         │
│ Current directory: /home/phoenix/pgeiser/embedded/tinyusb-ccid                                  │
│ You can use the following tools: run_shell, read_file, write_file, edit_file                    │
│ run_shell commands time out after 240s and are killed (whole process group, SIGKILL); partial   │
│ output and the exit code are still reported, so keep commands bounded and prefer                │
│ non-interactive, terminating commands.                                                          │
│ Read AGENTS.md if it exists.                                                                    │
│ Implement TASK.md if it exists.                                                                 │
│                                                                                                 │
│                                                                                                 │
│ Compaction summary:                                                                             │
│                                                                                                 │
│ Fold constant confirmed as 608, not 19 — retesting the corrected                                │
│ prototype.<|eom|><|start|>assistant to=run_shell<|message|>{"command":"sed -i 's/for i in       │
│ range(10,19): t\\[i-10\\]+=19\\*t\\[i\\]/for i in range(10,19): t[i-10]+=608*t[i]/'             │
│ /tmp/proto.py\ngrep -n \"608\\*t\" /tmp/proto.py\npython3 /tmp/proto.py 2>&1 | tail -8"}        │
│                                                                                                 │
│ Compacted 155 message(s) (213781 of 262144 tokens used).                                        │
╰─────────────────────────────────────────────────────────────────────────────────────────────────╯
'''

Do not use tiktoken anywhere (but to cap tool output only) as the proxy
is the reference about the context size and the context limits.

Once you're done:
- update AGENTS.md if needed,
- delete TASK.md
- commit your changes.
