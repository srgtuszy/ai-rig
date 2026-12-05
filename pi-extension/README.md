# `pi-ai-rig`

Pi extension package wiring local **Pi** (`v1.7.0+`) directly to **AI-Rig** (`http://127.0.0.1:8091/v1`).

## Features
- **Automatic Harness Guidance (`before_agent_start`)**: Teaches Pi's parent session when and how to use `subagent` (`parallel` read-only bursts across AI-Rig's 4 GPU slots, `chain` sequential `worker -> reviewer` pipelines, and `single` isolated delegates) without mutating the prefix across turns.
- **Telemetry-Driven `subagent` Tool (`scout`, `analyst`, `reviewer`, `worker`)**:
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
