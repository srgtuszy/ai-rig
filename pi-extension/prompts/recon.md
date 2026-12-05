---
description: AI-Rig-optimized parallel reconnaissance (codemode I/O first, then 2-4 parallel scout/analyst subagents)
---
Investigate the following target without polluting the main session's prefix cache:

Target: $@

Follow this exact local-GPU execution hierarchy:
1. If this only needs quick parallel file/grep/shell lookups, run a single `codemode` script (`Promise.all(...)`) that filters results before returning.
2. If it spans 2-4 distinct subsystems requiring multi-step exploration, call `subagent` in **parallel** mode (`tasks` array of **2 to 4** `scout` or `analyst` tasks, disjoint scopes) so AI-Rig batches them concurrently across its 4 GPU slots and releases every child's KV pages on exit.
3. Synthesize the returned briefs into a concise, actionable answer with exact file+line references.
