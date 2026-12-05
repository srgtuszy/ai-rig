---
description: Launch a multi-agent AI-Rig burst (2-4 parallel scouts/analysts -> optional sequential worker + reviewer chain)
---
Coordinate a multi-agent AI-Rig workflow for: $@

1. Decompose the problem into 2-4 disjoint read-only investigation slices and dispatch them simultaneously via `subagent({ tasks: [...] })` using `scout` (fast) or `analyst` (deep).
2. Synthesize the parallel findings and verify whether code changes are requested.
3. If edits are requested, run a sequential `subagent({ chain: [{ agent: "worker", ... }, { agent: "reviewer", task: "Review: {previous}" }] })` pipeline so builds and writes never collide.
4. Report the consolidated findings, modifications, and verification results.
