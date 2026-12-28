# Code in python package

- Move the code in a package (coding_harness).
- Replace main.sh by a Makefile:
  - make run: starts the application, dependency setup.
  - make setup: creates the venv if it does not exists.
  - make mrproper: removes the venv

If possible, allow to pass "ARGS" to make run.

Once you're done:
- update AGENTS.md if needed,
- delete TASK.md
- commit your changes.
