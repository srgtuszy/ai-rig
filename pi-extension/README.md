# `pi-ai-rig`

Pi extension package wiring local **Pi** (`v1.7.0+`) directly to **AI-Rig** (`http://127.0.0.1:8091/v1`).

## Features
- **Unified Rust Tool, Skill & MCP Bridge (`src/unified_tools.ts`)**: Routes workspace & code-editing tools (`read`, `write`, `edit`, `bash`, `grep`, `find`, `ls`, `update_state`), Tree-sitter `code_intel`, `web_search`, `web_fetch`, stealth Chromium/Xvfb `web_browse`, `skill`, and custom `~/.config/ai-rig/tools.d/*.json` manifests directly through AI-Rig's unified Rust `ToolRegistry` (`POST /v1/tools/execute` on `:8091` with automatic zero-GPU `airig-serve --tool-exec` offline fallback), syncs all unified Agent Skill roots via `resources_discover`, registers secondary `~/.config/ai-rig/mcp.json` servers via `registerMcpServer` alongside `~/.pi/agent/mcp.json`, and prunes duplicate third-party web tools so Pi and the AI-Rig Web UI work identically.
- **Static Skill & ASD-STE100 Guidelines (`before_agent_start`)**: Appends turn-invariant `promptGuidelines` (zero KV prefix invalidation) directing Pi to check `<available_skills>` on turn 1, write prose in ASD-STE100 Simplified Technical English, and keep `<think>` concise.
- **Autonomy-First Tool-Loop Guard (`loop_guard.ts`)**: Uses a rolling 24-probe executed-call window (seeded from active branch context on `before_agent_start` via `seedFromBranchMessages`, reset only after a workspace `edit`/`write` or workspace-mutating `bash` command succeeds with `!isError` via `extractBashWorkspaceMutationPath`, blocking duplicate failing `edit` calls and `>= 2` blind failed `edit` retries on the same file until `read` inspects the target lines, clearing `exactWindow`/`coreWindow` across succeeded iterative edit-test-fix cycles up to `11` edits while halving `shapeWindow` at `>= 3` edits, with `/tmp` immunity) and a 4-step consecutive-block soft-recovery ladder (3 soft recovery turns with escalating guidance, prefix-safe tail `antiloop_streak` purge, fuzzy `sanitizeReasoningText` loop-tail healing, causal 1-sentence `deduplicateCrossTurnReasoning` condensation so DeepSeek never sees `<think></think>` 0-token examples, and 1-shot `airig-circuit-recovery` synthesis follow-up before halting), preserves unperturbed `models.json` DeepSeek sampling on normal turns while applying precision-safe nudges (`frequency_penalty <= 0.04`, `presence_penalty <= 0.35`, `temperature <= 0.55`) on active loop streaks, auto-resumes empty thinking-only turns via `airig-empty-turn-resume`, allows novel recovery calls after stagnant outputs, collapses `/tmp` heredoc script rewrites, strips volatile URL query/frame IDs from output hashes, enforces a `512`-turn default parent burst limit (`120` for subagents, override `PI_AIRIG_MAX_BURST_TURNS`) with clean `boostLevel = 0` summary halt, and emits a one-shot action notice after 24 read/probe calls with zero workspace edits.
- **Auto-Resuming Proactive Compaction (`turn_end`)**: Triggers `ctx.compact()` at `160K` tokens (256K window) and automatically resumes autonomous execution via `airig-compact-resume` in `onComplete` (up to `32` compactions, reset on workspace edits or user turns) when idle with no pending user messages.
- **Telemetry-Driven `subagent` Tool (`scout`, `analyst`, `reviewer`, `worker`, `researcher`, `runner`, `mcp-analyst`)**:
  - Polls AI-Rig `GET /v1/status` (`active_decode_slots`, `kv_pages_used/total`, `free_vram_mb`) + `/proc/meminfo` and clamps concurrency automatically.
  - Assigns each child a dedicated `PI_AIRIG_SESSION_ID` so multi-turn subagent tool loops reuse KV+GDN cache, then calls `POST /v1/swarm/release` immediately when the child exits so zero KV pages or recurrent slots leak.
  - Spawns children with `nice -n 10`, `--no-mcp`, and `PI_AIRIG_SUBAGENT=1` (preventing nested fork bombs).
- **Prefix-Invariant Observation Offload (`tool_result`)**: Offloads `> 20 KB` `bash`/`mcp__*` outputs to `.pi/scratch/tool-outputs/` while keeping head, tail, and error anchors inline.
- **Ephemeral One-Shot Compaction & `/handoff`**: Uses `ephemeral: true` + `reasoning_effort: "low"` against AI-Rig and persists `.pi/continuity.md`.
- **Slash Commands & Prompts**: `/context-status` (alias `/airig-status`), `/airig-release`, `/handoff <goal>`, `/recon`, `/implement`, `/review`, `/swarm`.

## Checks
```bash
cd pi-extension
npm install
npm run check
```
