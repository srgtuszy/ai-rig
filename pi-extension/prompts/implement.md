---
description: AI-Rig staged implementation (parallel scout recon -> sequential worker -> reviewer chain)
---
Implement and verify the following task using hardware-friendly staged isolation:

Task: $@

Execution stages:
1. **Recon (Parallel Read-Only):** If codebase discovery spans multiple modules, dispatch 2-4 `scout` tasks in parallel via `subagent` (`tasks: [...]`) to gather exact files, types, and entry points without bloating this session.
2. **Implement & Verify (Sequential Chain):** Execute mutations and builds sequentially (either directly if small, or via `subagent` `chain`: `worker` -> `reviewer` with `{previous}`) so heavy compilers/tests never contend with concurrent MoE decode or collide on files.
3. Summarize the completed changes and empirical verification results.
