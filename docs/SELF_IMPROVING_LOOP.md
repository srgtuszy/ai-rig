# Trajectory Profiler, Realtime Control Plane & Nightly Self-Improving Loop

`ai-rig` includes a built-in hardware trajectory profiler, a unified Passkey-protected Silicon, Trajectory & Autopilot Dashboard built directly into the `airig` Chat Studio PWA (`/dashboard` + native in-process `/v1/control/*`), an RDNA4/Zen4 silicon knowledge base, and a sandboxed pure-Rust nightly self-improving loop (`crates/airig-autopilot` + `crates/airig-intel`, zero Node.js dependency) driving local **`deepseek-v4.1-flash-1214-harex-h100-v1`** (`:8091`).

---

## 1. Architecture Overview

```mermaid
flowchart TB
    subgraph Engine["airig serve (:8091 — Pure Rust + HIP gfx1201 + Zen 4 AVX-512 + Unified Studio PWA)"]
        Trace["crates/airig-trace (6-Lane CLOCK_MONOTONIC_RAW Spans & SOL%)"]
        Sampler["100-250 ms sysfs/proc Silicon Sampler"]
        Shapes["Text-Free Daytime Workload Shape Aggregator"]
        Quant["QuantIntegrityAttestation (Q8_0 Trunk + >=380 MXFP4 Bank A)"]
        UI["crates/airig-router/web/ (Chat + 5-Tab Silicon/Trajectory/Autopilot Dashboard)"]
        Control["crates/airig-autopilot::NightlyAutopilotScheduler\nNative In-Process /v1/control/* · 01:00–06:00 Sleep Window · 05:45 Model Scout"]
    end

    subgraph Loop["3-Phase Single-GPU Self-Improving Loop (crates/airig-autopilot/src/loop_runner.rs)"]
        PhaseA["Phase A (Brain Online): Native Rust Tool Loop Drives DeepSeek-V4.1 in Isolated Git Worktree"]
        PhaseB["Phase B (Exclusive GPU-0 Lease): Trusted GPU Tests + N=3 Profiled Bench + Quant & Fidelity Gates"]
        PhaseC["Phase C (Hot-Swap & Memory): Atomic Promotion / Auto-Rollback + experiments.jsonl Post-Mortem"]
    end

    subgraph Brain["Expert Silicon Brain & 3-Layer Code Intelligence (crates/airig-intel)"]
        Playbooks["knowledge/*.md (Official RDNA4 ISA, Zen 4 VNNI, H-AREX, io_uring)"]
        Episodic["knowledge/experiments.jsonl (Value-Ranked Q-Memory & Dead-End Warnings)"]
        Intel["hsaco.rs + code_intel.rs (Rust <-> ops.rs <-> gfx1201_ops.hip <-> HSACO ELF/ISA)"]
    end

    Trace -->|"/v1/telemetry/stream & /v1/trajectories"| UI
    Control -->|"/v1/control/* (Passkey + CSRF guarded)"| UI
    Control --> PhaseA --> PhaseB --> PhaseC
    Brain --> PhaseA
    PhaseC -->|"append value-scored lesson"| Episodic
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

Because `deepseek-v4.1-flash-1214-harex-h100-v1` occupies `~32.1 GiB` of the R9700's `32.6 GiB` VRAM while serving as the engineering brain, `crates/airig-autopilot/src/loop_runner.rs` separates **LLM reasoning** from **bare-metal GPU benchmarking** across three sequential phases (when triggered from the live `:8091` scheduler for a bare-metal Phase B run, `scheduler.rs` spawns a detached `process_group(0)` `airig autopilot run-once` worker so stopping `ai-rig-serve.service` during Phase B never kills the runner):

### Phase A — Pre-Flight `layer_timeline` Baseline, Brain Online Diagnosis & Worktree Authoring (`:8091` Live)
1. **Fresh Baseline Capture (Iteration 1 of Each Night)**: When no baseline is cached yet for tonight, `loop_runner.rs` calls `capture_live_baseline_bench` against the already-warm `:8091` server (`trace_level = layer_timeline`, `1` warmup + `N=3` measured `airig ctl bench --profile --json --tag baseline` trials, then restores `step_summary`). Those fresh full 6-lane trajectory IDs are injected straight into DeepSeek's opening prompt and reused across subsequent iterations and Phase B (even if an earlier iteration exits Phase A without submitting) with zero duplicate benchmarking.
2. Creates an isolated git worktree at `.airig-lab/worktrees/<exp_id>` on branch `autopilot/exp-<exp_id>` (overlaying only uncommitted files inside `writable_globs` and never copying `immutable_denylist` files such as `knowledge/experiments.jsonl`).
3. Runs a native Rust OpenAI tool-calling loop against local `:8091/v1/chat/completions` (no external Node/Pi SDK subprocess, frozen `knowledge/tier0_core.md` system prefix for `~1.5 s` Radix KV cache reuse, and persistent JSONL transcripts written to `.airig-lab/logs/<exp_id>/`). Mid-phase turn-budget steering (`compute_phase_a_steer_message`, `max_turns_per_phase = 36`) and hard exploration locking (`check_read_budget_lock`, which returns `PHASE A READ-LOCK` once `read_calls >= 14` or `turn >= 15 && read_calls >= 6` while `edits_applied == 0`, and unlocks automatically after the first edit) enforce transitioning from diagnosis to `edit_worktree_file` by `turn 18/36` and record accurate `ABORTED_TURN_BUDGET`, `REJECTED_UNSUBMITTED`, or `REJECTED_POLICY` verdicts when Phase A exits early.
4. DeepSeek uses strictly typed custom Rust tools (`crates/airig-autopilot/src/tools.rs`):
   - `inspect_trajectories` & `query_trajectory_detail` (6-lane `SOL%`, bottlenecks, slowest layers, daytime workload shapes).
   - `search_rig_knowledge` (searches `knowledge/*.md` playbooks and value-ranked `knowledge/experiments.jsonl`, surfacing `REJECTED_*` dead-end warnings automatically).
   - `code_intel` (native Rust 33-language Tree-sitter AST `explore`, multi-hop static `call_graph` & shortest call-path BFS `fnA -> fnB`, raw syntax tree `ast`, `symbols`, 4-hop `bridge_kernel` Rust → `ops.rs` → `gfx1201_ops.hip` → HSACO ELF, and `rg_search`; also exposed machine-wide via `airig code-intel` CLI & stdio MCP server).
   - `inspect_hsaco` (unbundles `__CLANG_OFFLOAD_BUNDLE__`, parses `NT_AMDGPU_METADATA` VGPR/SGPR/LDS/spill counts across all compiled `gfx1201` kernels, diffs against baseline, and disassembles RDNA4 ISA via `llvm-objdump --mcpu=gfx1201`).
   - `read_worktree_file` & `edit_worktree_file` (sandboxed inside writable engine source globs).
   - `run_cpu_checks` (`cargo build --release --workspace --offline --locked`, `cargo test --release --workspace --no-run --offline --locked`, fast CPU/router unit tests with `RUSTFLAGS="-D warnings"`, and HSACO LDS/spill regression diffing).
   - `submit_candidate_experiment` (requires falsifiable hypothesis, trajectory bottleneck evidence, roofline math, and checked prior experiment IDs).

### Phase B — Exclusive GPU-0 Hardware Lease & Metal Gauntlet (`crates/airig-autopilot/src/bench_runner.rs`)
1. Acquires the atomic GPU-0 hardware lease (`/tmp/airig-gpu0.lease.json`, stale-PID-safe) and checks R9700 thermals (`edge < 95 °C`, `VRAM < 92 °C`).
2. Reuses tonight's cached `layer_timeline` baseline (or captures one if absent), drains sessions (`POST /v1/swarm/release {"all":true}`), stops `ai-rig-serve.service`, and verifies `USED_VRAM < 200 MB`.
3. Runs trusted GPU kernel & CoW scheduler tests (`airig-hip`, `airig-scheduler`).
4. Boots the candidate `airig serve` in an isolated process group inheriting production `ai-rig-serve.service` `AIRIG_*` environment flags (e.g. `AIRIG_DSV41_PSR=balanced`, ensuring 100% apples-to-apples comparison against the live baseline), runs `1` warmup + `N=3` measured `airig ctl bench --profile --json` trials (plus a live Rust codegen fidelity probe when kernel/model files changed), hard-kills the candidate process group, and verifies `USED_VRAM < 200 MB`.
5. Evaluates `evaluate_candidate_gates` (`crates/airig-autopilot/src/gates.rs`):
   - **Strongest-Quant Preservation Floor**: `dense_q8_intact == true` (`>= 7,500 MiB`), `bank_a_mxfp4_experts >= max(380, baseline)`, `screened_head_top512 == true`. Any quant downgrade is rejected even if faster.
   - **Hardware & Fidelity Floors**: `free_vram_mb >= 512`, `vm_swap_kb == 0`, `fork_latency_us < 2000`, `0` KV/session leaks after `release --all`, `0` new HSACO LDS (`<= 16,384 B`) or scratch spill violations, and Rust codegen pass.
   - **Goal Score Improvement**: Weighted improvement `>= +1.5%` (or primary metric `>= +1.5%`) with secondary metric regression `<= 1.0%`.

### Phase C — Atomic Auto Hot-Swap, Instant Rollback & Episodic Memory (`crates/airig-autopilot/src/promoter.rs`)
- **If Candidate Beats All Gates (`auto_promote`)**:
  1. Snapshots the actual live production binary on disk (verified by SHA-256 so interactive daytime `cargo build --release` binaries are always preserved) into `~/.local/share/ai-rig/releases/` and updates `~/.local/share/ai-rig/bin/last_known_good`.
  2. Atomically swaps `~/.local/share/ai-rig/bin/current` and the live `airig` binary via POSIX temp-copy + `rename()` (maintaining `airig-serve` / `airig-ctl` symlinks) and restarts `ai-rig-serve.service`.
  3. Runs `/health` + `/v1/status` quant floor check (`180 s` post-swap readiness deadline covering cold `190 GiB` shard boot) + a 1-turn live chat completion probe. **If any check fails, `rollback_to_last_known_good()` automatically restores the prior binary, restarts `ai-rig-serve.service`, and leaves both `autopilot/staging` and `main` untouched.**
  4. Once live post-swap verification succeeds, records the winning diff on `autopilot/staging` and — when `promote_to_main = true` (default) — safely fast-forwards/cherry-picks that verified commit onto local `target_branch` (`main`) without clobbering unrelated dirty files (such as `knowledge/experiments.jsonl`) or overlapping local edits, and without running `git push`. Subsequent worktrees also inherit `autopilot/staging` when ahead of `HEAD`, preventing duplicate rediscovery across consecutive runs.
- **If Rejected**: Restores production `ai-rig-serve.service` immediately.
- Appends a structured, value-scored (`value_score`) record to `knowledge/experiments.jsonl` and deletes the ephemeral worktree.

---

## 4. Security, Sandbox & Prompt-Injection Containment

Unattended nightly runs enforce six defense-in-depth boundaries:
1. **No Raw Shell or Unbounded File Writes**: Built-in `bash`, `write`, `edit`, and MCP tools are omitted from Autopilot's Phase A tool schema (explicit 9-tool allowlist in `crates/airig-autopilot/src/tools.rs`). Compilation runs exclusively through hardcoded `std::process::Command` `cargo --offline --locked` invocations.
2. **Text-Free Trajectories & Workload Shapes**: `airig-trace` never stores user prompts or model output strings in trajectory spans or `/v1/workload/shapes`, eliminating prompt injection via daytime chat traffic.
3. **Immutable Evaluation & Config Denylist**: `crates/airig-autopilot/src/worktree.rs` canonicalizes realpaths (blocking `../` and symlink escapes) and hard-blocks edits to `Cargo.toml`, `Cargo.lock`, `**/build.rs` (preventing compile-time macro/build-script execution), `crates/*/tests/**` (preventing benchmark/gate tampering), `bins/**`, `crates/airig-autopilot/**`, `crates/airig-intel/**`, `crates/airig-router/web/**`, `crates/airig-router/src/{web_ui,auth}.rs`, `sys/**`, `config/**`, and `.pi/**`.
4. **Pre-Build Diff Policy Scanner**: Caps blast radius at `<= 4` files and `<= 300` changed lines per experiment, and auto-reverts diffs adding process-spawning, network-socket, directory-deletion, or `AIRIG_DISABLE_HAREX` patterns (`std::process::Command`, `tokio::process::Command`, `TcpStream::connect`, `remove_dir_all`, `libc::system`, etc.).
5. **Air-Gapped Suggestion-Only Model Scout (`crates/airig-autopilot/src/model_scout.rs`)**: Runs a tool-free deterministic `reqwest` fetch (`redirect::Policy::none()`, ASCII-sanitized fields, zero shell, zero weight downloads, zero `nodes.toml` edits) against `https://huggingface.co/api/models`. Output in `knowledge/model_watch.json` renders strictly in Dashboard Tab 5 and never enters Autopilot LLM prompts.
6. **Passkey Auth, In-Process Control Plane & CSRF Guard**: All browser UI and `/v1/control/*` routes sit directly inside `airig serve` behind WebAuthn Passkey authentication (`:8091` / `:8443`) with strict `Origin == Host` CSRF verification on `POST /v1/control/*` (zero separate `:8092` daemon required).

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
# Check or restart the unified AI-Rig Server & Native Autopilot Control Plane (127.0.0.1:8091)
systemctl --user status ai-rig-serve.service
systemctl --user restart ai-rig-serve.service

# Capture a profiled 5-phase benchmark into the Dashboard 6-lane waterfall
./target/release/airig bench --profile --json --tag manual-profile

# Run one Autopilot iteration in Zero-GPU Mock Gauntlet mode (safe while :8091 is busy)
./target/release/airig autopilot run-once --mock-gpu

# Run one full 3-Phase Autopilot iteration on metal right now
./target/release/airig autopilot run-once

# Run the suggestion-only Frontier Model Scout or SKILL.md consolidator manually
./target/release/airig autopilot scout
./target/release/airig autopilot consolidate

# Instantly roll back live airig binary to last_known_good
./target/release/airig autopilot rollback

# Inspect compiled gfx1201 HSACO VGPRs/LDS/spills, post-lowering .s windows, or Rust<->HIP bridges from CLI
./target/release/airig inspect-hsaco --filter moe_wmma_dn
./target/release/airig code-intel bridge-kernel dsv41_hc_apply_pre_dual
python3 .agents/skills/rdna4-gfx1201-hip-kernels/scripts/asmevo_gfx1201.py extract --hip crates/airig-hip/kernels/gfx1201_ops.hip --kernel dsv41_indexer_score_fp8_f32 --out-dir /tmp/asmevo_work
./target/release/airig search-knowledge "hipHostRegister GTT fork stall"
```

---

## 6. Nightly Learning Modes (`engine_perf` + Daily `SKILL.md` Consolidation, or `knowledge_only`)

All nightly self-improvement runs natively in-process inside `airig serve` (`crates/airig-autopilot::NightlyAutopilotScheduler` in `sys/ai-rig-serve.service`, configured via `[learning]` in `config/autopilot_goals.toml`):

1. **Active Bare-Metal Engine & HIP Kernel Mode (`mode = "engine_perf"`, default)**:
   - Runs the `01:00–05:30` 3-Phase isolated git-worktree optimization loop (`>= 15 min` `:8091` user-idle guard, `/tmp/airig-gpu0.lease.json` exclusive GPU-0 lease, `AIRIG_*` production systemd env parity, `N = 3` profiled `airig ctl bench --profile` trials, and SHA-256 `last_known_good` auto-rollback) plus the `05:35` `SKILL.md` consolidation and `05:45` advisory Model Scout.
   - Pairs directly with the bundled `.agents/skills/rdna4-gfx1201-hip-kernels/` skill (`scripts/verify_gfx1201_hip.py` + `scripts/selftest_gfx1201.py`) for deterministic `gfx1201` Wave32, `0`-spill, `<= 16,384 B` LDS, and `hipEventElapsedTime` verification.
2. **Zero-Downtime Knowledge-Only Mode (`mode = "knowledge_only"`, zero GPU, zero `:8091` restarts)**:
   - Skips the `01:00–05:30` Phase A/B/C GPU benchmark loop and runs only `scripts/rl/consolidate_knowledge.py` at `05:35` (`POST /v1/control/learning/consolidate`) + the `05:45` advisory Model Scout, distilling recent Pi sessions, git commits, and `knowledge/experiments.jsonl` into `~/.agents/skills/airig-learned-<repo>/SKILL.md` while keeping `:8091` online `24/7`.
3. **Control Endpoints & CLI (`:8091/v1/control/*` & `airig autopilot`)**:
   - `GET /v1/control/learning/status`, `POST /v1/control/learning/consolidate`
   - `./target/release/airig autopilot consolidate`
