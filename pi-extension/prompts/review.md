---
description: Run an isolated reviewer subagent on current git diff or target scope without polluting main context
---
Delegate an independent review to the `reviewer` subagent via `subagent` (`agent: "reviewer"`), focusing on: $@

Have `reviewer` inspect `git status` / `git diff` (and any specified files), verify edge cases and invariants, and return prioritized findings with exact file and line citations.
