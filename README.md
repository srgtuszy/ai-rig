<div align="center">

<img src="docs/assets/hero-banner.png" alt="ai-rig — sparse MoE routing across NVMe, DDR5, and AMD RDNA4 VRAM" width="100%">

# ai-rig

**Run frontier Mixture-of-Experts models — up to 748B parameters — fast on a single AMD workstation.**

A from-scratch LLM inference engine and multi-agent API server written in pure Rust, raw AMD RDNA4 (`gfx1201`) HIP/WMMA kernels, and Zen 4 AVX-512 SIMD. Zero `llama.cpp`. Zero Python in the hot path.

<p>
  <a href="#what-is-ai-rig">Overview</a> &bull;
  <a href="#benchmarks">Benchmarks</a> &bull;
  <a href="#supported-models">Models</a> &bull;
  <a href="#how-it-works">How It Works</a> &bull;
  <a href="#quickstart">Quickstart</a> &bull;
  <a href="#documentation">Docs</a>
</p>

![Rust 2024](https://img.shields.io/badge/Rust-edition%202024-orange?style=flat-square&logo=rust)
![AMD RDNA4](https://img.shields.io/badge/AMD%20RDNA4-gfx1201%20HIP%2FWMMA-ED1C24?style=flat-square&logo=amd)
![Zen 4 AVX-512](https://img.shields.io/badge/CPU-Zen%204%20AVX--512-0071C5?style=flat-square)
![API](https://img.shields.io/badge/Server-Local%20HTTP%20%2F%20SSE-3fb950?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)

</div>

---

## What is ai-rig?

Modern open-weight AI models like **DeepSeek-V4.1-Flash (748B)** are *Mixture-of-Experts (MoE)* models: they store hundreds of billions of parameters on disk, but only activate a tiny slice of them for each word they generate.

Still, general-purpose local runtimes struggle on a single **32 GB GPU + 64 GB RAM** workstation. Offloading whole layers to RAM is slow, and once a model outgrows RAM the operating system thrashes the SSD page cache.

**`ai-rig` solves this by treating your whole workstation as one memory hierarchy:**
- **Hot experts** live in **AMD RDNA4 GDDR6 VRAM** (`640 GB/s`) with custom Wave32 WMMA kernels.
- **Warm experts** stay pinned in **DDR5 RAM** and run on **7 dedicated Zen 4 AVX-512 cores** in parallel with the GPU.
- **Cold experts** stream straight from **dual PCIe 4.0 NVMe SSDs** using zero-bounce `O_DIRECT` reads — without evicting warm RAM.
- **Shared conversation prefixes** persist on NVMe across server restarts and fork across coding agents in **< 0.5 ms**.

On top of the engine sits a **local HTTP/SSE server** (`airig-serve`, bound to `127.0.0.1:8091`) with streaming tool calling, reasoning budgets, JSON schema-constrained output, hot model swapping, and multi-agent batching.

| At a Glance (`1× R9700 32 GiB` + `64 GiB DDR5`) | Highlight |
| :--- | :--- |
| **Fastest solo decode** | **`140.6 tok/s`** (`Qwen4-35B-A3B`, 100% VRAM) |
| **Fastest multi-agent swarm** | **`220.6 agg tok/s`** across 4 concurrent agents |
| **Largest model (no pruning)** | **`748B` DeepSeek-V4.1-Flash-1214** — **`24.9 tok/s`** warm (`23.9` cold) decode, **`332 tok/s`** cold prefill |
| **Near-lossless `748B` native `MXFP4`** | **`277.5 GiB` `AREX-MXFP4_Q8_DENSE`** — **`3.13` held-out PPL** (`15/16` Rust Top-1), **`6.0–7.4 tok/s`** (`VmSwap = 0`) |
| **Context window** | Up to **`256K` All-VRAM** / **`1M` Pinned-UVA** (persistent NVMe Radix KV cache) |
| **Agent session fork latency** | **`259–640 µs`** Copy-on-Write (KV + recurrent state) |

---

## Benchmarks

All numbers below were measured live on **one workstation**:
**AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB)** · **Ryzen 7 7700 (8C/16T AVX-512)** · **64 GiB DDR5-6000** · **Dual PCIe 4.0 NVMe**.

<div align="center">
  <img src="docs/assets/benchmarks.png" alt="ai-rig decode throughput and DeepSeek-V4.1 prefill benchmarks" width="100%">
</div>

<details>
<summary><b>Full benchmark tables</b></summary>

### Qwen4-35B-A3B (`100%` VRAM · `UD-Q5_K_XL` · `229K` KV)
Measured via `./target/release/airig-ctl bench`:

| Workload / Metric | Result | Notes |
| :--- | :--- | :--- |
| **VRAM layout (`14,336` KV pages)** | `40/40` layers, **`10,240 / 10,240` GPU experts** | `810 MiB` free VRAM · embedded MTP (`680 MiB`) + `ScreenedLmHead` |
| **Prefill (`1.9K` / `5.3K`)** | **`2,496.0 tok/s`** (`1,876` tok) · **`2,140.6 tok/s`** (`5,280` tok) | Wave32 BF16 WMMA + zero-sync `all_gpu` MoE |
| **Solo `256`-tok MTP decode** | **`140.63 tok/s`** | `100.0%` MoE hit · `68.3%` MTP draft accept |
| **4× CoW swarm fork** | **`258.5 µs` avg** (`[251, 258, 260, 265]` µs) | Refcounted FP8 KV + GPU GDN/Conv1d/PLE clone |
| **4-agent concurrent swarm** | **`220.59 agg tok/s`** (`512` tok in `2,321 ms`) | `5 ms` coalescing + batched prefill & MTP |

### DeepSeek-V4.1-Flash-1214 (`748B` total · `AREX-IQ2_TIERED` + `DSpark` `spec_k=4`)
`142.4 GiB` backbone (`15,360 / 15,360` experts intact) + `4.6 GiB` 100%-GPU `DSpark` (`IQ2_S`) + `MXFP8` NVMe Engram.

| Workload / Metric | Result | Notes |
| :--- | :--- | :--- |
| **Memory layout (`256K` All-VRAM)** | `2,172 / 15,360` GPU experts · `3,718` DDR5 (`38.23 GiB`) · `1,040` GTT tail slots (`9.24 GiB`) | `554 MiB` free VRAM · zero-copy SDMA GTT tail cache · `VmSwap = 0` |
| **Memory layout (`1M` Pinned-UVA)** | `2,170 / 15,360` GPU experts (`-2` vs `256K`) | `+21 MiB` KV VRAM (`1,737 MiB`) for `4×` context (`1,048,576` tok) |
| **Cold `BF16` Mega-Slab prefill** | **`332.1 tok/s`** (`16,475` tok, `49.60 s`) · **`309.3 tok/s`** (`27,432` tok, `88.69 s`) | `12.4×–13.3×` over `~25 tok/s` token-major baseline |
| **NVMe `128`-tok Radix KV cache** | **`5.71 s` TTFT** (`8.69×` tail-edit) · **`1.55 s` TTFT** cross-restart (**`10,642 eff tok/s`**) | Persistent `.rkv`/`.swa` · **`31.08×`** in-session slab hit · `16/16` lockstep parity |
| **Smoke `spec_k=4` decode** | **`23.85 tok/s`** cold (`79.8%` hit) · **`24.86 tok/s`** warm (`83.3%` hit; `25.06` w/ host-reg) | 8-class `ClassLRU` CRF + Dual-Engine PCIe Split-Join + Zen 4 VNNI + `io_uring` `O_DIRECT` |
| **Live `:8091` `256K` SSE decode** | **`17.67 tok/s`** Rust (`off`) · **`13.78 tok/s`** `｜DSML｜` tool call · **`13.12 tok/s`** `<think>` Rust · **`11.53 tok/s`** chat | `cached = 203/213`, `ttft = 784 ms` multi-turn |
| **CoW fork latency** | **`296–640 µs`** | Refcounted FP8 MLA/SWA + `DSpark` state clone (`< 650 µs` post-373-tok prefill) |

### DeepSeek-V4.1-Flash-1214 (`748B` Native Fidelity · `AREX-MXFP4_Q8_DENSE` + `DSpark-IQ2_XXS` `spec_k=4`)
`277.5 GiB` backbone (`100%` untouched native `MXFP4` routed experts + `Q8_0` imatrix dense, packed in `14.0 s` via O(1) shard hardlinking) + `3.70 GiB` `DSpark` (`IQ2_XXS`) + `MXFP8` NVMe Engram (`deepseek41_fidelity` scorecard):

| Workload / Metric | Result | Notes |
| :--- | :--- | :--- |
| **Memory layout (`32K` FP8 KV)** | `1,070 / 15,360` GPU `MXFP4` experts (`19,184 MiB`) · `1,862` DDR5 (`37.51 GiB`) · `560` GTT tail slots (`9.81 GiB`) | `7,569 MiB` `Q8_0` dense (`-6.13 GiB` vs `BF16`) · `610 MiB` free VRAM · `VmSwap = 0` |
| **Held-out fidelity (PPL / Top-1)** | **`2.055` PPL** (`15/16`) Rust · **`2.364` PPL** (`13–14/16`) HIP · **`3.129` Agg PPL** (`38–39/48` Top-1) | `3/3` `ScreenedLmHead == FullLogits` · `32/32` `spec_k=4 == spec_k=0` parity |
| **Decode throughput (`spec_k=4`)** | **`6.00 – 7.35 tok/s`** (`54.1%–55.6%` VRAM hit; `4.38 tok/s` @ `spec_k=0`) | `IU8` 4-bit WMMA + 1-cycle `vpshufb` Zen 4 `MXFP4` VNNI (`82.3 GB/s`) + `io_uring` 5:1 NVMe |

</details>

---

## Supported Models

`airig-serve` automatically detects the model architecture from each GGUF file's `general.architecture` metadata and can hot-swap models in place over HTTP.

| Architecture | Tested Model | Footprint | Context | Best For |
| :--- | :--- | :--- | :--- | :--- |
| **`qwen4exp`** | `Qwen4-35B-A3B` (`UD-Q5_K_XL`) | `40.2 GiB` | `229K` | Ultra-fast daily coding & 4-agent swarms (`140–221 tok/s`) |
| **`qwen4exp`** | `Qwen3.8-Flash-Next` (`IQ3_S` + PLE) | `78.1 GiB` | `131K` | High-speed large MoE with persistent `.airs` prefixes (`72.6 tok/s`) |
| **`deepseek41`** | `DeepSeek-V4.1-Flash-1214` (`AREX-IQ2_TIERED`) | `142.4 GiB` + Engram | `256K` / `1M` | Frontier reasoning, native `｜DSML｜` tools & huge context |
| **`glm5-next`** | `GLM-5.3-Flash` (repacked `IQ2`) | `89.1 GiB` | `131K` | Sparse MLA + Kimi Delta Attention (KDA) |

---

## How It Works

<div align="center">
  <img src="docs/assets/memory-hierarchy.png" alt="3-tier memory hierarchy running a 748B model on one 32 GiB GPU and 64 GiB RAM" width="100%">
</div>

Instead of wrapping an existing C++ engine, `ai-rig` combines five custom systems ideas built specifically for **AMD RDNA4 + Zen 4**:

1. **Per-Expert VRAM Paging with 8-Class `ClassLRU` (`CRF`)** — Instead of pushing entire transformer layers off the GPU, `ai-rig` ranks individual `(layer, expert)` slices using calibrated `AREX` traffic tables, unfreezes ~85% of VRAM MoE slots under an exponentially decayed frequency-class cache (`CRF` half-life = 128 steps, retained across evictions), and promotes hot session experts via `~500 GB/s` VRAM-to-VRAM D2D copies without duplicate PCIe transfers.
2. **Custom RDNA4 Wave32 Kernels (`gfx1201_ops.hip`)** — Calls native `__builtin_amdgcn_wmma_*` (`BF16`, 4-bit `MXFP4`/`IQ4_XS` `iu8` MoE, and 2-bit Lloyd-Max `iu8` `ScreenedLmHead`) and single-cycle FP8 E4M3 conversions (`__builtin_amdgcn_cvt_f32_fp8`) directly, keeping LDS tiles `<= 16 KB` for 4 WG/WGP occupancy.
3. **Dual-Engine cIOD PCIe Split-Join + Zen 4 AVX-512 + `io_uring` Dual-NVMe `O_DIRECT`** — During decode, ready misses split across cIOD PCIe x16 (`h2d_stream` bank-planar `gate+up` vs `down` split-join from GTT-pinned memory) and 7 pinned Zen 4 cores (`vpshufb`/`vpermb` + `vpdpbusd` multi-token kernels `P=1..=5`, saturating `~80 GB/s` combined DDR5-6000 UMC bandwidth), overlapped with 1 MiB SQE `io_uring` (`IORING_SETUP_COOP_TASKRUN`) zero-bounce `O_DIRECT` reads across two NVMe drives.
4. **Speculative Decoding (`MTP` / `DSpark`)** — A compact draft head predicts multiple tokens ahead on GPU and verifies them in one batched pass, cutting memory reads by `2×+` while keeping exact greedy parity.
5. **Persistent Radix KV & Sub-Millisecond Forks** — Repeated prompts and system tool schemas are content-hashed in `128`-token blocks on NVMe (`.rkv`/`.swa` and `.airs`), surviving restarts so multi-turn chats skip expensive re-prefills. Forking an agent session only refcounts KV pages and clones the small recurrent state (`259–296 µs`).

```mermaid
flowchart LR
    Client["Local Clients & Coding Agents"] --> Router["airig-router (Tokio HTTP/SSE, Batch Coalescing, SchemaDfa)"]
    Router --> Pool["CoW Session Pool (Paged FP8 KV + Persistent NVMe Radix Cache)"]
    Pool --> GPU["AMD RDNA4 gfx1201 (WMMA, ScreenedLmHead, FP8 FA/MLA, MTP/DSpark)"]
    Pool --> CPU["7-Core Zen 4 AVX-512 (Cold MoE, Dual-NVMe O_DIRECT, THP Tail Cache)"]
    GGUF["Read-Only GGUF Shards"] --> GPU
    GGUF --> CPU
```

### Hardware Target & When *Not* to Use `ai-rig`
- **Built for:** Linux with **AMD RDNA4 (`gfx1201`: Radeon AI PRO R9700 32 GiB, RX 9070 / 9070 XT 16 GiB)**, ROCm `7.x`, and an x86_64 CPU with AVX-512 (AVX2 fallback included).
- **Use something else if:** you need CUDA, Metal, Vulkan, Windows/macOS support, vision `mmproj` pipelines, or arbitrary Hugging Face architectures. For broad portability, [`llama.cpp`](https://github.com/ggml-org/llama.cpp), [`vLLM`](https://github.com/vllm-project/vllm), [`SGLang`](https://github.com/sgl-project/sglang), and [`mistral.rs`](https://github.com/EricLBuehler/mistral.rs) are better choices.

---

## Quickstart

### 1. Prerequisites
- Linux with ROCm `7.x` (`ROCM_PATH`, default `/opt/rocm`), GCC 13+ runtime libs, and Rust (`edition = "2024"`).
- Read-only GGUF shard(s) placed or symlinked in `${AIRIG_DATA_DIR:-$HOME/.local/share/ai-rig}/models/` (or passed explicitly via `--shard` / `config/nodes.toml`).

```bash
export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$ROCM_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:${LD_LIBRARY_PATH:-}"
```

### 2. Build & Test
```bash
cargo build --release --workspace

# Fast unit/config tests (GPU-free crates)
cargo test --release -p airig-gguf -p airig-cpu -p airig-grammar -p airig-router -- --nocapture

# GPU kernel, scheduler, and live model smoke tests (requires gfx1201 GPU + weights)
cargo test --release -p airig-hip -p airig-scheduler -p airig-models -- --nocapture
```

### 3. Tune the Host (Recommended)
```bash
./sys/rig-tune.sh --check   # Read-only audit of governor, DPM, IRQ, TTM, sysctl, NVMe
sudo ./sys/install-root.sh  # Persistent 54 GiB TTM, memlock limits & systemd tuning unit
```

### 4. Start the Server & Talk to It
```bash
./target/release/airig-serve --config config/nodes.toml
```

In another terminal:
```bash
# Quick CLI commands
./target/release/airig-ctl status
./target/release/airig-ctl models
./target/release/airig-ctl chat "Implement a lock-free SPSC ring buffer in Rust."
./target/release/airig-ctl bench

# Or local HTTP / SSE
curl http://127.0.0.1:8091/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b-abliterated-q5_k_xl",
    "messages": [{"role": "user", "content": "Explain Mixture-of-Experts in two sentences."}],
    "temperature": 0.6
  }'
```

*(Need to launch a single GGUF directly or repack `GLM-5.3-Flash` / `DeepSeek-V4.1` shards? See [docs/API_AND_CLI.md](docs/API_AND_CLI.md).)*

### 5. Pi Coding Agent Integration
[`pi-extension/`](pi-extension/README.md) connects the [Pi](https://pi.dev) coding agent directly to `ai-rig` with prefix-safe context management, streaming thinking/tool calls, hot model switching (`/airig-model`), live VRAM/KV telemetry (`/airig-status`), and optional multi-agent helpers (`subagent`, `delegate_recon`, `delegate_research`, `run_isolated`).

---

## Repository Layout & Documentation

| Path | What Lives Here |
| :--- | :--- |
| `bins/airig-serve/` | Local HTTP + SSE inference server (`127.0.0.1:8091`) |
| `bins/airig-ctl/` | Zero-dependency CLI client, 5-phase benchmark, and shard repacker |
| `crates/airig-gguf/` | Zero-copy mmap GGUF v3 loader, tokenizers, and `airig-dsv41-quant` tiered repacker |
| `crates/airig-cpu/` | Zero-stall Zen 4 AVX-512 VBMI/VNNI/BMI2 kernels, `PinnedPool`, PLE/Engram, `AREX` ranks |
| `crates/airig-hip/` | Raw `libamdhip64` FFI + `gfx1201` HIP/WMMA kernels (`ScreenedLmHead`, FP8 FA/MLA, mHC) |
| `crates/airig-grammar/` | Byte-level JSON Schema → DFA compiler & cached vocab bitmask |
| `crates/airig-scheduler/` | Paged FP8 GQA/MLA KV pools, CoW forks, and `.airs` NVMe swap |
| `crates/airig-models/` | `DeepSeekV41Engine`, `Qwen4ExpEngine` + `MtpDraftEngine`, `Glm5NextEngine` + `GlmMtpEngine` |
| `crates/airig-router/` | Dedicated GPU worker, continuous batching, DSML/Qwen/GLM chat & stream parsers |
| `crates/airig-forge/` | MoE surgery, exact-FP8 healing, and GGUF quantization tooling |
| `config/` | `nodes.toml` model registry + calibrated `AREX` expert rank tables |
| `pi-extension/` | Pi coding agent extension & telemetry-aware subagent helpers |
| `scripts/` | Resumable Path 1 / Option A `DeepSeek-V4.1` fetch & `AREX` repacking pipeline |
| `sys/` | Host kernel/GPU tuning scripts and systemd units |

| Guide | Read This For… |
| :--- | :--- |
| [DESIGN.md](DESIGN.md) | Deep architecture notes, VRAM budgets, hybrid MoE regimes, and scheduler design |
| [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) | End-to-end walkthrough of prefill, batched decode, speculative rollback, and SSE |
| [docs/API_AND_CLI.md](docs/API_AND_CLI.md) | Every HTTP endpoint, server flag, CLI subcommand, and model repacker option |
| [docs/OPERATIONS_AND_TUNING.md](docs/OPERATIONS_AND_TUNING.md) | Kernel tuning, `AREX` calibration, `nodes.toml`, and `rocprofv3` |
| [FEATURE_CHECKLIST.md](FEATURE_CHECKLIST.md) | What is verified vs. experimental vs. planned |
| [AGENTS.md](AGENTS.md) | Build environment, kernel invariants, and regression gates for contributors |

---

## License

Licensed under the [MIT License](LICENSE).
