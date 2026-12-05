# AI-Rig

**AI-Rig** is a custom, pure-Rust + raw AMD RDNA4 (`gfx1201`) HIP/WMMA + Zen 4 AVX-512 LLM inference engine and continuous-batch multi-agent swarm gateway built specifically for running `Qwen3.8-Flash-Next` (`qwen4exp` hybrid Gated DeltaNet + Full Attention + 512-expert MoE + PLE + MTP) directly from read-only GGUF shards — with **zero `llama.cpp`**, **zero external C++ inference wrappers**, and **zero Python in the inference hot path**.

---

## Verified Performance (1× AMD Radeon AI PRO R9700 32 GiB + Ryzen 7 7700 + 64 GiB DDR5-6000)

Measured live against `./target/release/airig-serve` (`127.0.0.1:8091`) via `./target/release/airig-ctl bench` serving 2-shard `Qwen3.8-Flash-Next` (`IQ3_S`, `~84 GB` total across Shard 1 + Shard 2 PLE) + `mtp-q2_0.gguf` (`947 MiB`):

| Workload / Metric | Measured AI-Rig Result | Notes |
| :--- | :--- | :--- |
| **Model Load & VRAM Layout** | **`3.46 s`** load; **`48/48` GPU MoE layers** (`12,385/24,576` experts, `23,962 MiB`), `4,502 MiB` dense, `947 MiB` MTP, `1,125 MiB` KV+GDN+snaps, **`534 MiB` free** | `32,624 MiB` total R9700 VRAM |
| **Long Prefill (`~1.9K` single-chunk)** | **`1,475.1 tok/s`** (`1,862` tok in `1,262.3 ms`) | `gfx1201` WMMA + 16-slot `ColdMoeGpu` + 3-thread SMT packer |
| **Long Prefill (`~5.3K` multi-chunk)** | **`1,345.7 tok/s`** (`5,266` tok in `3,913.3 ms`) | Chunked at `max_chunk_tokens = 2048` |
| **Solo MTP Decode (`256` tok, `spec_k=4`)** | **`70.11 tok/s`** (`moe_hit = 91.2%`, `mtp_accept = 50.8%`) | Compact `40.5K` draft head + 4-gram suffix extension |
| **Copy-on-Write Swarm Fork (`4×` workers)** | **`433.0 µs` avg** (`[420, 436, 439, 437] µs`) | CoW FP8 KV page refcounts + GPU GDN/Conv1d/PLE slot clone |
| **4-Agent Concurrent Swarm (`128` tok/worker)** | **`108.32 agg tok/s`** end-to-end (`512` tok in `4,726.7 ms`; `119.23` sum decode tok/s across 4 workers) | `5 ms` coalescing + batched prefill + batched `spec_k=1` MTP |
| **Constrained JSON Grammar (`SchemaDfa`)** | Valid `compact_v1` JSON object in `33` tokens (`22.4 µs` cached mask) | Byte-level DFA logit bitmasking |
| **Streaming & Session Cleanup** | `22` live incremental UTF-8 SSE chunks; `release --all` → `0` sessions, `0` KV pages | Zero leaked KV/GDN state |

---

## Documentation Index

| Document | Purpose |
| :--- | :--- |
| [DESIGN.md](DESIGN.md) | Deep architecture, VRAM budget, 3-regime hybrid MoE, MTP speculation, CoW Radix KV+GDN pool, and router scheduling |
| [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) | Step-by-step walkthrough of startup, prefill, batched decode, MTP verification/rollback, grammar masking, and SSE streaming |
| [docs/API_AND_CLI.md](docs/API_AND_CLI.md) | Full HTTP API (`/v1/chat/completions`, `/v1/messages`, `/v1/swarm/fork`, `/v1/swarm/release`, `/v1/status`, `/metrics`) and CLI flags |
| [docs/OPERATIONS_AND_TUNING.md](docs/OPERATIONS_AND_TUNING.md) | Host kernel/GPU tuning (`sys/`), expert rank calibration, `config/nodes.toml` mesh config, Colab Tailscale burst, and profiling |
| [FEATURE_CHECKLIST.md](FEATURE_CHECKLIST.md) | Complete status matrix: verified features vs scaffolded hooks vs upcoming hardware roadmap |
| [AGENTS.md](AGENTS.md) | Engineering rules, build environment, kernel/performance invariants, and test gates for coding agents |

---

## Workspace Layout

```text
ai-rig/
├── bins/
│   ├── airig-serve/          # Main inference + HTTP swarm gateway daemon (:8091)
│   └── airig-ctl/            # Zero-dependency CLI client & 5-phase live benchmark
├── crates/
│   ├── airig-gguf/           # Zero-copy mmap GGUF v3 loader (19 quant types), BPE tokenizer, Qwen4Exp HPs
│   ├── airig-cpu/            # Zen 4 AVX-512 VNNI/FMA quant dot kernels, 7-core PinnedPool, PLE gather, AREX rank tables
│   ├── airig-hip/            # Raw libamdhip64 FFI + hipcc gfx1201 HSACO kernels (WMMA, GDN, FP8 FA, bucketed MoE)
│   ├── airig-grammar/        # Byte-level JSON Schema -> DFA compiler & cached vocab logit bitmask
│   ├── airig-scheduler/      # CoW Radix paged FP8 E4M3 KV cache + GDN/Conv1d/PLE state pool + suffix cache
│   ├── airig-models/         # Qwen4ExpEngine trunk, 3-regime hybrid MoE, ColdMoeGpu, MtpDraftEngine
│   └── airig-router/         # Dedicated engine worker, continuous batching, OpenAI/Anthropic HTTP + SSE, Colab circuit breaker
├── config/
│   ├── nodes.toml            # Gateway & pluggable multi-node mesh configuration
│   └── expert_rank_qwen4exp.bin # Calibrated 48-layer AREX hot-expert rank table
├── sys/                      # Persistent Linux/RDNA4/Zen4 tuning scripts, sysctl, limits, systemd unit
├── colab/                    # Google Colab AI Ultra private Tailscale burst proxy with idle auto-unassign
└── docs/                     # Detailed operational, API, and internals guides
```

---

## Quickstart

### 1. Prerequisites & Environment
AI-Rig targets Linux with ROCm `7.x` (`ROCM_PATH`, default `/opt/rocm`), GCC 13+ runtime libraries, and Rust (`edition = "2024"`). Place or symlink your read-only GGUF shards under `${AIRIG_DATA_DIR:-$HOME/.local/share/ai-rig}/{models,mtp}` (or pass `AIRIG_MODEL_SHARDS` / `--shard` and `AIRIG_MTP_PATH` / `--mtp`), and export:

```bash
export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$ROCM_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:${LD_LIBRARY_PATH:-}"
```

### 2. Build & Run Unit/Hardware Tests
```bash
cargo build --release

# Run all crate tests (includes live R9700 HIP, AVX-512, GGUF, SchemaDfa, CoW fork, and model_smoke)
cargo test --release -p airig-gguf -p airig-cpu -p airig-hip -p airig-grammar -p airig-scheduler -p airig-models -p airig-router -- --nocapture
```

### 3. Host Hardware Tuning (Recommended)
Audit current CPU/GPU/TTM/IRQ/VM/NVMe settings without root:
```bash
./sys/rig-tune.sh --check
```
Install persistent GRUB TTM (`54 GiB`), sysctl, memlock/rtprio limits, and `ai-rig-tune.service` (requires `sudo` and one reboot for `ttm.pages_limit`):
```bash
sudo ./sys/install-root.sh
```

### 4. Start the Gateway & Run Commands
Start `airig-serve` (defaults to `127.0.0.1:8091` from `config/nodes.toml`):
```bash
LD_LIBRARY_PATH="${ROCM_PATH:-/opt/rocm}/lib:${LD_LIBRARY_PATH:-}" ./target/release/airig-serve
```
In another terminal, interact with the live server via `airig-ctl`:
```bash
./target/release/airig-ctl status
./target/release/airig-ctl models
./target/release/airig-ctl chat "Implement a lock-free SPSC ring buffer in Rust."
./target/release/airig-ctl fork leader worker-0
./target/release/airig-ctl release --all
./target/release/airig-ctl bench
```

### 5. Local Pi Integration & Subagent Swarm (`pi-extension/`)
AI-Rig includes a dedicated Pi extension package ([`pi-extension/`](pi-extension/README.md)) and user-level systemd service ([`sys/ai-rig-serve.service`](sys/ai-rig-serve.service), `--kv-pages 8192 --recr-slots 7` for 131K paged FP8 KV context):
- Full OpenAI wire compatibility in `airig-router`: `Qwen3.8-Flash-Next` tool-calling (`<tool_call><function=...>` -> OpenAI `tool_calls`), `<think>` -> `reasoning_content` SSE/JSON streaming, native `thinking_budget_tokens`, automatic `__syscache__` CoW prefix snapshots, session-affinity headers, and exact multi-turn token-prefix KV+GDN cache diffing (`usage.prompt_tokens_details.cached_tokens`).
- Telemetry-driven `subagent` tool (`scout`, `analyst`, `reviewer`, `worker`) with `single`, `parallel` (up to 4 concurrent GPU slots), and `chain` modes, automatic KV/slot release on child exit, and `before_agent_start` system-prompt guidance.
- Slash workflows & telemetry commands: `/swarm`, `/recon`, `/implement`, `/review`, `/airig-status` (`/context-status`), `/airig-release`, `/handoff`.

---

## License
Dual-licensed under [Apache-2.0](LICENSE-APACHE) OR [MIT](LICENSE-MIT) at your option.
