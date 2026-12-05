# ai-rig

**Pure-Rust + raw AMD RDNA4 (`gfx1201`) HIP/WMMA + Zen 4 AVX-512 hybrid MoE LLM inference engine and sub-millisecond CoW multi-agent swarm gateway.**

`ai-rig` runs an **84 GB, 512-expert hybrid MoE + Gated DeltaNet model** (`Qwen3.8-Flash-Next` / `qwen4exp`) directly from read-only GGUF shards on a single **32 GiB RDNA4 GPU** + **64 GiB DDR5 host** — hitting **`70.1 tok/s` solo**, **`108.3 agg tok/s` across 4 concurrent agents**, **`1,475 tok/s` prefill**, **`131,072`-token paged FP8 KV context**, and **`433 µs` Copy-on-Write session forks**, with **zero `llama.cpp`**, **zero external C++ inference wrappers**, and **zero Python in the inference hot path**.

---

## Architecture at a Glance

```mermaid
flowchart LR
    Client["OpenAI / Anthropic Clients & Pi Swarm"] --> Router["airig-router (Tokio HTTP/SSE, 5ms Batch Coalescing, SchemaDfa)"]
    Router --> Pool["SwarmStatePool (131K Paged FP8 KV + 433us CoW GDN/Conv/PLE Forks)"]
    Pool --> GPU["AMD RDNA4 gfx1201 (Wave32 BF16 WMMA, DKQ=256 Split-KV FP8 FA, 12K Hot Experts, MTP spec_k=4)"]
    Pool --> CPU["7-Core Zen 4 AVX-512 (VNNI/VBMI Cold MoE Misses, 16-Slot ColdMoeGpu DMA Ring, PLE Gather)"]
    GGUF["Read-Only GGUF v3 Shards (Zero-Copy mmap)"] --> GPU
    GGUF --> CPU
```

---

## Verified Performance

Measured live against `./target/release/airig-serve` (`127.0.0.1:8091`) via `./target/release/airig-ctl bench` on **1× AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB)** + **AMD Ryzen 7 7700 (8C/16T AVX-512, 64 GiB DDR5-6000)** serving 2-shard `Qwen3.8-Flash-Next` (`IQ3_S`, `~84 GB` total across Shard 1 + Shard 2 PLE) + `mtp-q2_0.gguf` (`947 MiB`):

| Workload / Metric | Measured Result | Implementation Notes |
| :--- | :--- | :--- |
| **Warm Load & VRAM Layout** | **`3.46 s`** load (`28.4 s` cold NVMe); **`48/48` GPU MoE layers** (`11.5K–12.4K / 24,576` experts), **`536 MiB` free** | `32,624 MiB` total VRAM; `8,192` FP8 KV pages (`131K` tok) |
| **Long Prefill (`~1.9K` single-chunk)** | **`1,475.1 tok/s`** (`1,862` tok in `1,262.3 ms`) | `gfx1201` WMMA + 16-slot `ColdMoeGpu` + 3-thread SMT packer |
| **Long Prefill (`~5.3K` multi-chunk)** | **`1,345.7 tok/s`** (`5,266` tok in `3,913.3 ms`) | Chunked at `max_chunk_tokens = 2048` |
| **Solo MTP Decode (`256` tok, `spec_k=4`)** | **`70.11 tok/s`** (`moe_hit = 91.2%`, `mtp_accept = 50.8%`) | Compact `40.5K` draft head + 4-gram suffix extension |
| **Copy-on-Write Swarm Fork (`4×` workers)** | **`433.0 µs` avg** (`[420, 436, 439, 437] µs`) | Refcounted FP8 KV pages + GPU GDN/Conv1d/PLE slot clone |
| **4-Agent Concurrent Swarm (`128` tok/worker)** | **`108.32 agg tok/s`** end-to-end (`512` tok in `4,726.7 ms`) | `5 ms` coalescing + batched prefill + batched `spec_k=1` MTP |
| **Constrained JSON Grammar (`SchemaDfa`)** | Valid `compact_v1` JSON in `33` tok (**`22.4 µs`** cached mask) | Byte-level DFA logit bitmasking |
| **Streaming & Session Cleanup** | Live incremental UTF-8 SSE; `release --all` → `0` sessions / `0` pages | Zero leaked KV/GDN state |

---

## Why Custom Kernels Instead of `llama.cpp`?

1. **Native RDNA4 Wave32 BF16 WMMA ([`gfx1201_ops.hip`](crates/airig-hip/kernels/gfx1201_ops.hip))**: Calls `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12` directly with Wave32 shuffles and `<= 16 KB` XOR-swizzled LDS tiles — unpacking `IQ3_S`, `IQ2_S`, `IQ3_XXS`, `IQ4_NL`, `IQ4_XS`, and `Q2_0` on the fly in registers/LDS without hipified CUDA abstractions or global VRAM dequantization.
2. **Per-Expert Dynamic VRAM Paging vs Whole-Layer `-ot` Splits**: Instead of offloading entire MoE layers to DDR5, `ai-rig` packs `11,500+` individual hot `(layer, expert)` slots across **all `48/48` layers** using calibrated `AREX` frequency/byte ranking, then promotes recurring session experts via zero-sync `staging` DMA slices with a 2-bit Clock sweep (`91–97%` live GPU MoE hit rate).
3. **`DKQ = 256` GQA-8 Split-KV FP8 Flash-Decoding**: Cooperatively loads each 16-token FP8 E4M3 KV page **once** into `8 KB` LDS across all 8 query heads sharing a KV head (`8×` fewer global VRAM reads at 10K–131K context) across 64 Split-KV partitions.
4. **Lock-Free GPU + 7-Core Zen 4 AVX-512 VNNI/VBMI Overlap ([`kernels.rs`](crates/airig-cpu/src/kernels.rs))**: Fuses 512-expert top-k softmax, slot lookup, prefix-sum bucketing, and D2H miss packing into one Wave32 kernel (`moe_topk_buckets_pack_f32`), overlapping GPU resident experts against 7 pinned physical CPU cores running `_mm512_permutexvar_epi8` + `_mm512_dpbusd_epi32` (`~52–74 µs` per cold miss).
5. **Sub-Millisecond Hybrid CoW Forking & Rollback ([`radix_kv.rs`](crates/airig-scheduler/src/radix_kv.rs))**: Forks *both* paged FP8 KV and recurrent Gated DeltaNet / Conv1d / PLE GPU state in `~433 µs` — powering 4-agent swarms and automatic `__syscache__` Turn-1 tool-schema prefix sharing.

### Hardware Target & Honest Scope
- **Targeted hardware**: Linux with AMD **RDNA4 (`gfx1201`: Radeon AI PRO R9700 32 GiB, RX 9070 / RX 9070 XT 16 GiB)** running ROCm `7.x` + x86_64 CPU with AVX-512 (or AVX2 fallback).
- **Intentional trade-off**: `ai-rig` is vertically specialized for `qwen4exp` on `gfx1201` rather than being a universal runtime. If you need broad architecture coverage, CUDA/Metal/Vulkan portability, or vision `mmproj`, use [`llama.cpp`](https://github.com/ggml-org/llama.cpp) or [`mistral.rs`](https://github.com/EricLBuehler/mistral.rs).

---

## Quickstart

### 1. Prerequisites & Environment
Requires Linux, ROCm `7.x` (`ROCM_PATH`, default `/opt/rocm`), GCC 13+ C++ runtime libraries, and Rust (`edition = "2024"`).

Place or symlink your read-only GGUF shard(s) under `${AIRIG_DATA_DIR:-$HOME/.local/share/ai-rig}/models/` (and optional MTP GGUF under `.../mtp/`), or pass explicit paths with `--shard` / `AIRIG_MODEL_SHARDS` and `--mtp` / `AIRIG_MTP_PATH`:

```bash
export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$ROCM_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:${LD_LIBRARY_PATH:-}"
```

### 2. Build & Test
```bash
cargo build --release

# Unit, GGUF, AVX-512, grammar, and router tests (live-shard tests auto-skip if weights aren't present)
cargo test --release -p airig-gguf -p airig-cpu -p airig-grammar -p airig-router -- --nocapture

# GPU kernel, CoW scheduler, and live model smoke tests (requires gfx1201 GPU + GGUF weights)
cargo test --release -p airig-hip -p airig-scheduler -p airig-models -- --nocapture
```

### 3. Host Hardware Tuning (Recommended)
Audit CPU governor, GPU `COMPUTE` DPM profile, GPU IRQ isolation, TTM pinned memory limit, VM sysctls, RLIMITs, and NVMe I/O schedulers without root:
```bash
./sys/rig-tune.sh --check
```
Install persistent `54 GiB` TTM GRUB parameter, sysctl, `@render`/`@video` memlock limits, and `ai-rig-tune.service` (requires `sudo` + one reboot for TTM):
```bash
sudo ./sys/install-root.sh
```

### 4. Start the Gateway & Benchmark
```bash
LD_LIBRARY_PATH="${ROCM_PATH:-/opt/rocm}/lib:${LD_LIBRARY_PATH:-}" \
  ./target/release/airig-serve --kv-pages 8192 --recr-slots 7
```
In another terminal:
```bash
./target/release/airig-ctl status
./target/release/airig-ctl models
./target/release/airig-ctl chat "Implement a lock-free SPSC ring buffer in Rust."
./target/release/airig-ctl fork leader worker-0
./target/release/airig-ctl release --all
./target/release/airig-ctl bench
```

### 5. Local Pi Agent Swarm Integration ([`pi-extension/`](pi-extension/README.md))
Includes a first-class Pi extension (`pi-ai-rig`) and systemd user unit ([`sys/ai-rig-serve.service`](sys/ai-rig-serve.service)):
- OpenAI-compatible tool calling (`<tool_call>` → `tool_calls`), `<think>` → `reasoning_content` SSE streaming, `thinking_budget_tokens`, automatic `__syscache__` CoW prefix snapshots, and exact multi-turn KV+GDN prefix cache diffing.
- Telemetry-driven `subagent` tool (`scout`, `analyst`, `reviewer`, `worker`) supporting `single`, `parallel` (up to 4 GPU slots), and `chain` modes with automatic `/v1/swarm/release` cleanup.
- Slash workflows: `/swarm`, `/recon`, `/implement`, `/review`, `/airig-status` (`/context-status`), `/airig-release`, `/handoff`.

---

## Workspace Layout

```text
ai-rig/
├── bins/
│   ├── airig-serve/          # Main inference + OpenAI/Anthropic swarm gateway daemon (:8091)
│   └── airig-ctl/            # Zero-dependency CLI client & 5-phase live benchmark
├── crates/
│   ├── airig-gguf/           # Zero-copy mmap GGUF v3 loader (19 quant types), BPE tokenizer, shard auto-discovery
│   ├── airig-cpu/            # Zen 4 AVX-512 VNNI/FMA quant dot kernels, 7-core PinnedPool, PLE gather, AREX ranks
│   ├── airig-hip/            # Raw libamdhip64 FFI + hipcc gfx1201 HSACO kernels (WMMA, GDN, FP8 FA, bucketed MoE)
│   ├── airig-grammar/        # Byte-level JSON Schema -> DFA compiler & cached vocab logit bitmask
│   ├── airig-scheduler/      # CoW Radix paged FP8 E4M3 KV cache + GDN/Conv1d/PLE state pool + suffix cache
│   ├── airig-models/         # Qwen4ExpEngine trunk, 3-regime hybrid MoE, ColdMoeGpu, MtpDraftEngine
│   └── airig-router/         # Dedicated engine worker, continuous batching, OpenAI/Anthropic HTTP/SSE, Colab breaker
├── config/
│   ├── nodes.toml            # Gateway & optional multi-node mesh configuration
│   └── expert_rank_qwen4exp.bin # Calibrated 48-layer AREX hot-expert rank table
├── pi-extension/             # Telemetry-driven Pi subagent orchestrator & compaction extension
├── sys/                      # Linux/RDNA4/Zen4 tuning scripts, sysctl, limits, systemd units
├── colab/                    # Private Tailscale Colab burst proxy with idle auto-unassign
└── docs/                     # Operational, API, and architecture internals guides
```

## Documentation

| Document | Contents |
| :--- | :--- |
| [DESIGN.md](DESIGN.md) | VRAM budget, 3-regime hybrid MoE, MTP speculation, CoW Radix KV+GDN pool, and router scheduling |
| [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) | Walkthrough of startup, prefill, batched decode, MTP verification/rollback, grammar masking, and SSE |
| [docs/API_AND_CLI.md](docs/API_AND_CLI.md) | HTTP endpoints (`/v1/chat/completions`, `/v1/messages`, `/v1/swarm/*`, `/v1/status`, `/metrics`) and CLI flags |
| [docs/OPERATIONS_AND_TUNING.md](docs/OPERATIONS_AND_TUNING.md) | Host kernel/GPU tuning (`sys/`), `AREX` rank calibration, `nodes.toml`, Colab Tailscale burst, and `rocprofv3` |
| [FEATURE_CHECKLIST.md](FEATURE_CHECKLIST.md) | Verified features vs scaffolded hooks vs roadmap |
| [AGENTS.md](AGENTS.md) | Build environment, kernel invariants, and regression gates for coding agents |

---

## License
Dual-licensed under [Apache-2.0](LICENSE-APACHE) OR [MIT](LICENSE-MIT) at your option.
