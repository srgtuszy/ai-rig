# Trajectory Profiler, Realtime Control Plane & Nightly Self-Improving Loop

`ai-rig` includes a built-in hardware trajectory profiler, an always-on web dashboard and control plane (`:8092`), an RDNA4/Zen4 silicon knowledge base, and a sandboxed nightly self-improving loop powered by the [Pi Coding Agent SDK](https://pi.dev) (`@earendil-works/pi-coding-agent`) driving local **`deepseek-v4.1-flash-1214-harex-h100-v1`** (`:8091`).

---

## 1. Architecture Overview

```mermaid
flowchart TB
    subgraph Engine["airig-serve (:8091 — Rust + HIP gfx1201 + Zen 4 AVX-512)"]
        Trace["crates/airig-trace (6-Lane CLOCK_MONOTONIC_RAW Spans & SOL%)"]
        Sampler["250 ms sysfs/proc Silicon Sampler"]
        Shapes["Text-Free Daytime Workload Shape Aggregator"]
        Quant["QuantIntegrityAttestation (Q8_0 Trunk + >=380 MXFP4 Bank A)"]
    end

    subgraph Control["Always-On Control Plane & Dashboard (:8092 — autopilot/src/server.ts)"]
        SSE["Resilient SSE Bridge + 250 ms Fallback Sysfs Sampler"]
        UI["dashboard/ (60fps Canvas Waterfall, 40-Layer Heatmap, Diff, Perfetto)"]
        Sched["Nightly Sleep-Window Scheduler (01:00–06:00 Local)"]
        Scout["Air-Gapped Suggestion-Only Model Scout (05:45 Local)"]
    end

    subgraph Loop["3-Phase Single-GPU Self-Improving Loop (autopilot/src/loop.ts)"]
        PhaseA["Phase A (Brain Online): Pi SDK DeepSeek-V4.1 Diagnoses & Edits Isolated Git Worktree"]
        PhaseB["Phase B (Exclusive GPU-0 Lease): Trusted GPU Tests + N=3 Profiled Bench + Quant & Fidelity Gates"]
        PhaseC["Phase C (Hot-Swap & Memory): Atomic Promotion / Auto-Rollback + experiments.jsonl Post-Mortem"]
    end

    subgraph Brain["Expert Silicon Brain & 3-Layer Code Intelligence (Zero Distillation)"]
        Playbooks["knowledge/*.md (Official RDNA4 ISA, Zen 4 VNNI, H-AREX, io_uring)"]
        Episodic["knowledge/experiments.jsonl (Value-Ranked Q-Memory & Dead-End Warnings)"]
        Intel["hsaco.ts + code_intel.ts (Rust <-> ops.rs <-> gfx1201_ops.hip <-> HSACO ELF/ISA)"]
    end

    Engine -->|"/v1/telemetry/stream & /v1/trajectories"| SSE --> UI
    Sched --> PhaseA --> PhaseB --> PhaseC
    Brain --> PhaseA
    PhaseC -->|"append value-scored lesson"| Episodic
    Scout -->|"read-only HF JSON metadata"| UI
```

---

## 2. 6-Lane Trajectory & Hardware Profiler (`crates/airig-trace`)

Every profiled prefill and decode request is measured on a unified `CLOCK_MONOTONIC_RAW` timeline across six hardware execution lanes:

| Lane | What It Measures | Physical Bus / Compute Ceiling (`gigachad`) |
| :--- | :--- | :--- |
| `gateway_sched` | Tokenizer, JSON `SchemaDfa` compilation, Radix KV lookup/save, CoW `fork_session` | Sub-millisecond control plane |
| `gpu_compute` | `gfx1201` HIP stream execution (40-layer zero-extra-sync `HipEvent` ring, `DSpark` / `MTP`, `ScreenedLmHead`) | **`640 GB/s`** GDDR6 (`32 GiB` R9700, `64 CUs`) |
| `pcie_sdma` | Regime B `h2d_stream` async H2D & zero-copy GTT DMA transfers | **`26.5 GB/s`** practical PCIe 4.0 x16 (`24.71 GB/s` pinned H2D) |
| `host_core0` | Engine worker thread launch overhead & blocking `d2h_ev` / `stream.synchronize()` stalls | Single-core dispatch budget |
| `cpu_avx512` | 7-core Zen 4 `PinnedPool` missed-expert AVX-512 VNNI/VBMI evaluation (`cores 1..=7`) + barrier spin skew | **`48.0 GB/s`** Zen 4 single-CCD GMI3 read ceiling |
| `nvme_io` | Dual-NVMe `5:1` `IoUringDirectRing` `O_DIRECT` cold expert reads + `.rkv`/`.swa`/`.airs` swap | **`8.8–9.5 GB/s`** dual PCIe 4.0 NVMe `O_DIRECT` |

### Trace Levels (Zero Hot-Path Regression)
Controlled live via `POST /v1/trace/config {"level": "<level>"}` or the Dashboard topbar selector:
- `off` (`0%` overhead): Single relaxed `AtomicU8` load short-circuits all span guards.
- `step_summary` (`< 0.2%`, default): Per-request prefill/decode stats, 5-tier MoE counters, `OASD-5` speculative acceptance, quant integrity attestation, and text-free workload shape recording.
- `layer_timeline` (`< 1.0%`, used during `airig-ctl bench --profile` and Autopilot Phase B): Enables the 40-layer GPU `HipEvent` ring, per-core `PinnedPool` busy/barrier-skew deltas, and all 6-lane spans.
- `full_detailed`: Retains up to `65,536` fine-grained spans per request for deep Perfetto inspection (`GET /v1/trajectories/:id/perfetto`).

### Sweep-Line Attribution, `SOL%` & Bottleneck Classifier
`crates/airig-trace/src/analyzer.rs` computes interval unions per lane to separate **overlapped** time from **exposed critical-path** time, scores each lane's achieved bandwidth against `gigachad`'s physical Speed-of-Light (`SOL%`), and runs a 9-class deterministic bottleneck detector:
- `CPU_STARVED_BY_NVME_IO` (`dio.wait_batch()` blocking on cold `O_DIRECT`)
- `GPU_STARVED_BY_CPU_MOE` (Zen 4 missed-expert tail exposed on critical path)
- `HOST_GPU_SYNC_BUBBLE` (`d2h_ev` / `stream.synchronize()` host stalls)
- `PCIE_CPU_SPLIT_IMBALANCE` (uneven Regime B PCIe SDMA vs 7-core Zen 4 split)
- `CORE_LOAD_IMBALANCE` (`PinnedPool` straggler core barrier spin waste)
- `HOT_LAYER_MISS_SPIKE` (per-layer cold NVMe outlier spikes)
- `DSPARK_OVERDRAFT_WASTE` (low draft acceptance amplifying offloaded MoE work)
- `SWAP_PRESSURE_DETECTED` (`VmSwap > 0 KiB`)
- `QUANT_FLOOR_VIOLATION` (`Q8_0` trunk or `Bank A MXFP4` floor broken)

---

## 3. Solving the Single-GPU Self-Hosting Paradox (3-Phase Loop)

Because `deepseek-v4.1-flash-1214-harex-h100-v1` occupies `~32.1 GiB` of the R9700's `32.6 GiB` VRAM while serving as the engineering brain, `autopilot/src/loop.ts` separates **LLM reasoning** from **bare-metal GPU benchmarking** across three sequential phases:

### Phase A — Pre-Flight `layer_timeline` Baseline, Brain Online Diagnosis & Worktree Authoring (`:8091` Live)
1. **Fresh Baseline Capture (Iteration 1 of Each Night)**: When no baseline is cached yet for tonight, `loop.ts` calls `captureLiveBaselineBench` against the already-warm `:8091` server (`trace_level = layer_timeline`, `1` warmup + `N=3` measured `airig-ctl bench --profile --json --tag baseline` trials, then restores `step_summary`). Those fresh full 6-lane trajectory IDs are injected straight into DeepSeek's opening prompt and reused across subsequent iterations and Phase B (even if an earlier iteration exits Phase A without submitting) with zero duplicate benchmarking.
2. Creates an isolated git worktree at `.airig-lab/worktrees/<exp_id>` on branch `autopilot/exp-<exp_id>` (overlaying only uncommitted files inside `writableGlobs` and never copying `immutableDenylist` files such as `knowledge/experiments.jsonl`).
3. Launches an embedded Pi SDK `AgentSession` (`createAgentSession` with `noTools: "builtin"`, MCP/extensions disabled, frozen `knowledge/tier0_core.md` system prefix for `~1.5 s` Radix KV cache reuse, and persistent JSONL transcripts written to `.airig-lab/logs/<exp_id>/`). Mid-phase turn-budget steering (`computePhaseASteerMessage`) and read-tool budget nudges enforce transitioning from diagnosis to `edit_worktree_file` by the halfway turn (`turn 9/18`) and record accurate `ABORTED_TURN_BUDGET`, `REJECTED_UNSUBMITTED`, or `REJECTED_POLICY` verdicts when Phase A exits early.
4. DeepSeek uses strictly typed custom tools (`autopilot/src/tools.ts`):
   - `inspect_trajectories` & `query_trajectory_detail` (6-lane `SOL%`, bottlenecks, slowest layers, daytime workload shapes).
   - `search_rig_knowledge` (searches `knowledge/*.md` playbooks and value-ranked `knowledge/experiments.jsonl`, surfacing `REJECTED_*` dead-end warnings automatically).
   - `code_intel` (`symbols`, 4-hop `bridge_kernel` Rust → `ops.rs` → `gfx1201_ops.hip` → HSACO ELF, and `rg_search`).
   - `inspect_hsaco` (unbundles `__CLANG_OFFLOAD_BUNDLE__`, parses `NT_AMDGPU_METADATA` VGPR/SGPR/LDS/spill counts across all 227 `gfx1201` kernels, diffs against baseline, and disassembles RDNA4 ISA via `llvm-objdump --mcpu=gfx1201`).
   - `read_worktree_file` & `edit_worktree_file` (sandboxed inside writable engine source globs).
   - `run_cpu_checks` (`cargo build --release --workspace --offline --locked`, `cargo test --release --workspace --no-run --offline --locked`, fast CPU/router unit tests with `RUSTFLAGS="-D warnings"`, and HSACO LDS/spill regression diffing).
   - `submit_candidate_experiment` (requires falsifiable hypothesis, trajectory bottleneck evidence, roofline math, and checked prior experiment IDs).

### Phase B — Exclusive GPU-0 Hardware Lease & Metal Gauntlet (`autopilot/src/bench_runner.ts`)
1. Acquires the atomic GPU-0 hardware lease (`/tmp/airig-gpu0.lease.json`, stale-PID-safe) and checks R9700 thermals (`edge < 95 °C`, `VRAM < 92 °C`).
2. Reuses tonight's cached `layer_timeline` baseline (or captures one if absent), drains sessions (`POST /v1/swarm/release {"all":true}`), stops `ai-rig-serve.service`, and verifies `USED_VRAM < 200 MB`.
3. Runs trusted GPU kernel & CoW scheduler tests (`airig-hip`, `airig-scheduler`).
4. Boots the candidate `airig-serve` in an isolated process group, runs `1` warmup + `N=3` measured `airig-ctl bench --profile --json` trials (plus a live Rust codegen fidelity probe when kernel/model files changed), hard-kills the candidate process group, and verifies `USED_VRAM < 200 MB`.
5. Evaluates `evaluateCandidateGates` (`autopilot/src/gates.ts`):
   - **Strongest-Quant Preservation Floor**: `dense_q8_intact == true` (`>= 7,500 MiB`), `bank_a_mxfp4_experts >= max(380, baseline)`, `screened_head_top512 == true`. Any quant downgrade is rejected even if faster.
   - **Hardware & Fidelity Floors**: `free_vram_mb >= 512`, `vm_swap_kb == 0`, `fork_latency_us < 2000`, `0` KV/session leaks after `release --all`, `0` new HSACO LDS (`<= 16,384 B`) or scratch spill violations, and Rust codegen pass.
   - **Goal Score Improvement**: Weighted improvement `>= +1.5%` (or primary metric `>= +1.5%`) with secondary metric regression `<= 1.0%`.

### Phase C — Atomic Auto Hot-Swap, Instant Rollback & Episodic Memory (`autopilot/src/promoter.ts`)
- **If Candidate Beats All Gates (`auto_promote`)**:
  1. Snapshots the previous production binary into `~/.local/share/ai-rig/releases/` and updates `~/.local/share/ai-rig/bin/last_known_good`.
  2. Atomically swaps `~/.local/share/ai-rig/bin/current` and the live `airig-serve` binary via POSIX temp-copy + `rename()`, commits the winning diff onto local branch `autopilot/staging` (never mutating `main` or running `git push`), and restarts `ai-rig-serve.service`.
  3. Runs `/health` + `/v1/status` quant floor check + a 1-turn live chat completion probe. **If any check fails, `rollbackToLastKnownGood()` automatically restores the prior binary and restarts `ai-rig-serve.service`.**
- **If Rejected**: Restores production `ai-rig-serve.service` immediately.
- Appends a structured, value-scored (`value_score`) record to `knowledge/experiments.jsonl` and deletes the ephemeral worktree.

---

## 4. Security, Sandbox & Prompt-Injection Containment

Unattended nightly runs enforce six defense-in-depth boundaries:
1. **No Raw Shell or Unbounded File Writes**: Built-in `bash`, `write`, `edit`, and MCP tools are disabled (`noTools: "builtin"`, explicit tool allowlist). Compilation runs exclusively through hardcoded `execFile`/`spawnSync` `cargo --offline --locked` invocations.
2. **Text-Free Trajectories & Workload Shapes**: `airig-trace` never stores user prompts or model output strings in trajectory spans or `/v1/workload/shapes`, eliminating prompt injection via daytime chat traffic.
3. **Immutable Evaluation & Config Denylist**: `autopilot/src/worktree.ts` canonicalizes realpaths (blocking `../` and symlink escapes) and hard-blocks edits to `Cargo.toml`, `Cargo.lock`, `**/build.rs` (preventing compile-time macro/build-script execution), `crates/*/tests/**` (preventing benchmark/gate tampering), `bins/**`, `autopilot/**`, `dashboard/**`, `sys/**`, `config/**`, and `.pi/**`.
4. **Pre-Build Diff Policy Scanner**: Caps blast radius at `<= 4` files and `<= 300` changed lines per experiment, and auto-reverts diffs adding process-spawning, network-socket, directory-deletion, or `AIRIG_DISABLE_HAREX` patterns (`std::process::Command`, `tokio::process::Command`, `TcpStream::connect`, `remove_dir_all`, `libc::system`, etc.).
5. **Air-Gapped Suggestion-Only Model Scout (`autopilot/src/model_scout.ts`)**: Runs a tool-free deterministic Node `fetch` against `https://huggingface.co/api/models` (`redirect: "error"`, ASCII-sanitized fields, zero shell, zero weight downloads, zero `nodes.toml` edits). Output in `knowledge/model_watch.json` renders strictly in Dashboard Tab 5 and never enters Autopilot LLM prompts.
6. **Dashboard Network & CSRF Guard**: `:8092` accepts only loopback, RFC1918 LAN, local IPv6 `/64`, and Tailscale clients, and validates `Origin == Host` on all `POST` endpoints.

---

## 5. Nightly Schedule, Goal Profiles & Operations

### Configuration (`config/autopilot_goals.toml`)
- **Schedule**: Enabled by default every night during **`01:00–06:00` local time** (`05:30` last-iteration admission cutoff, `>= 15 min` `:8091` idle guard for user traffic while ignoring Autopilot's own consecutive-iteration requests, `max_iterations_per_night = 6`, `max_consecutive_failures = 3` circuit breaker, `05:45` daily Model Scout scan, morning summary written to `knowledge/nightly_reports/YYYY-MM-DD.md`).
- **Goal Profiles** (switchable in `config/autopilot_goals.toml` or live in Dashboard Tab 3):
  - `max_speed_preserve_quant` *(default)*: `0.55` decode + `0.35` prefill + `0.10` `MXFP4` Bank A headroom.
  - `decode_focus`: `0.80` decode + `0.15` prefill + `0.05` `MXFP4` headroom.
  - `prefill_ttft_focus`: `0.20` decode + `0.75` prefill + `0.05` `MXFP4` headroom.
  - `expand_mxfp4_headroom`: `0.35` decode + `0.20` prefill + `0.45` `MXFP4` headroom.

### Operational Commands

```bash
# Check or restart the always-on Control Plane & Dashboard (:8092)
systemctl --user status ai-rig-dashboard.service
systemctl --user restart ai-rig-dashboard.service

# Capture a profiled 5-phase benchmark into the Dashboard 6-lane waterfall
./target/release/airig-ctl bench --profile --json --tag manual-profile

# Run one Autopilot iteration in Zero-GPU Mock Gauntlet mode (safe while :8091 is busy)
(cd autopilot && npm run loop:mock)

# Run one full 3-Phase Autopilot iteration on metal right now
(cd autopilot && npm run loop:once)

# Run the suggestion-only Frontier Model Scout manually
(cd autopilot && npm run scout)

# Instantly roll back live airig-serve to last_known_good
(cd autopilot && node --experimental-strip-types src/cli.ts rollback)

# Inspect compiled gfx1201 HSACO VGPRs/LDS/spills or Rust<->HIP bridges from CLI
node scripts/airig-tools.mjs inspect-hsaco --filter moe_wmma_dn
node scripts/airig-tools.mjs bridge-kernel dsv41_hc_apply_pre_dual
node scripts/airig-tools.mjs search-knowledge "hipHostRegister GTT fork stall"
```

---

## 6. Unified Nightly Learning inside `:8092` Autopilot (Fast Skills + Bounded Tool-RL Sprint)

All nightly self-improvement is consolidated under the single `:8092` Autopilot control plane (`sys/ai-rig-dashboard.service`, configured via `[learning]` in `config/autopilot_goals.toml`, sharing `/tmp/airig-gpu0.lease.json`, the `01:00–06:00` sleep window, and the `>= 15 min` user-idle guard):

1. **Fast Layer — Daily Knowledge & Skill Consolidation (`scripts/rl/consolidate_knowledge.py`, `POST /api/learning/consolidate`, zero GPU)**: Scans daytime Pi sessions (`~/.pi/agent/sessions/*/*.jsonl`), git commits, and `knowledge/experiments.jsonl`, then distills empirically verified commands, error recoveries, and dead ends into compact auto-discovered Agent Skills (`~/.agents/skills/airig-learned-<repo>/SKILL.md`) plus sandbox-verified repo RLVR tasks (`repo_tasks.jsonl`).
2. **Medium Layer — Bounded Tool-Calling RLVR Sprint (`autopilot/src/learning_runner.ts`, `scripts/rl/rl_nightly_sdk.py`, `POST /api/learning/tool-rl`)**:
   - **Curriculum & Replay (`scripts/rl/build_datasets.py`, `scripts/rl/rollout_harness.py`)**: Merges consolidated repo tasks + optional Google Antigravity SDK synthetic tasks, runs `G = 4` KV-reusing rollouts (`session_id` + `/v1/swarm/release`) against `:8091`, grades deterministic RLVR rewards (`schema + tool discipline + concise <think> + compiler/test pass`), mixes verified Pi-session and public DSML replay traces (plus optional filtered `aimar00/OpenFrontier-10K` SFT + `preferences_clean` DPO pairs via `--openfrontier`, keeping every DPO pair batch-aligned on even/odd slots and reserving a stratified validation tail), and captures `L36..L39` `rl_batch_*.safetensors` taps via `airig-ctl forge dsv41-tap --rollouts-jsonl`.
   - **Colab GRPO / SFT+DPO LoRA (`scripts/colab/colab_orchestrate.py rl-lora --rl-mode grpo|sft-dpo --stop-after`)**: Trains either clipped GRPO (`--mode grpo`) or length-normalized SFT+DPO (`--mode sft-dpo`, with CPO/RPO chosen-NLL anchor and sparse Top-64 replay KL preservation) + Schulman k3 KL-anchored BF16 LoRA (`attn_output_b`, `ffn_gate_inp`, `ffn_down_shexp`, `ffn_res`) with constant effective batch size (`grad_accum`), quadratic KL trust-region backtracking, and Step-0 R9700 tap parity check; exports standard `adapter_model.safetensors`, verifies SHA-256, and stops the VM.
   - **4-Layer Promotion Gate & Auto-Handoff (`pi-extension/scripts/eval-live.ts --adapter=...`, `POST /v1/adapters/load`)**: Gates on frozen held-out live Pi tasks (`T1..T10`), schema errors, loop-guard blocks, `0` KV leaks, and `val_kl <= 0.025`, hot-activating winners with zero server restart. Once `T1..T10 >= 9/10` (`tool_rl_target_pass_rate = 0.90`) or `tool_rl_max_nights = 5` is met, Autopilot automatically hands remaining nights back to `engine_perf`.
3. **Unified CLI & Control Endpoints (`:8092`)**:
   - `GET /api/learning/status`, `POST /api/learning/consolidate`, `POST /api/learning/tool-rl`
   - `(cd autopilot && node --experimental-strip-types src/cli.ts consolidate)` / `tool-rl`
