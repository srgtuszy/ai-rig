---
description: AI-Rig parallel research dispatch using isolated researcher subagents (<3 KB cited briefs)
---
Research the following topic without polluting the main session's prefix cache with raw pages or search dumps:

Topic: $@

Follow this workflow:
1. Split broad topics into 1–4 independent sub-questions and dispatch `delegate_research` or `subagent` in **parallel** mode (`agent: "researcher"`) so raw web search / fetch results stay inside disposable KV contexts that release immediately on exit.
2. Synthesize the returned cited briefs into concise verified findings, concrete constraints, and exact URLs/sources.
