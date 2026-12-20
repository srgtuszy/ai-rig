<div align="center">

<img src="docs/assets/hero-banner.png" alt="ai-rig — sparse MoE routing across NVMe, DDR5, and AMD RDNA4 VRAM" width="100%">

# ai-rig

**Run frontier Mixture-of-Experts models — up to 748B parameters, with native vision & document understanding — fast on a single AMD workstation.**

A from-scratch multimodal LLM inference engine and multi-agent API server written in pure Rust, raw AMD RDNA4 (`gfx1201`) HIP/WMMA kernels, and Zen 4 AVX-512 SIMD. Zero `llama.cpp`. Zero Python in the hot path.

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

**`ai-rig` solves this by co-designing quantization and memory placement across your whole workstation:**
- **Intra-layer dual-precision MoE (`AREX` + `H-AREX`) & Hardware-Aware Weight Optimization** pins the hottest experts in VRAM at native **`MXFP4`** alongside a **`100% Q8_0`** attention/shared-expert trunk (`7.4 GiB`), dynamically pages a router-aligned fast tier across GPU `ClassLRU` + DDR5 + NVMe, and supports machine-specific 40-layer routing concentration + Rank-64 LoRA healing + `DSpark-36E-MXFP4` drafter distillation (`AREX-HAREX_H100_V1`: **`18.09 tok/s`** 6-pillar decode / **`+28.3%` faster** across `18/18` tasks, **`34.01 tok/s`** Oracle `spec_k=4`, **`2.537` PPL** in a self-contained `190.3 GiB` pack).
- **Hot experts** live in **AMD RDNA4 GDDR6 VRAM** (`640 GB/s`) with custom Wave32 WMMA kernels.
- **Warm experts** stay pinned in **DDR5 RAM** and run on **7 dedicated Zen 4 AVX-512 cores** in parallel with the GPU.
- **Cold experts** stream straight from **dual PCIe 4.0 NVMe SSDs** using zero-bounce `O_DIRECT` reads — without evicting warm RAM.
- **Shared conversation prefixes** persist on NVMe across server restarts and fork across coding agents in **< 0.5 ms**.
- **Native Multimodal & Document Understanding** streams `mmproj-*.gguf` vision towers (`DeepSeek-V4.1-Flash-1214` `deepseek41v` & `Qwen4`/`Qwen3.8` `qwen3vl_merger`) through dormant prefill scratch with **0 B permanent VRAM cost**, paired with pure-Rust raster/EXIF/SVG, hybrid `hayro`+`lopdf` PDF, and Office (`.docx`/`.pptx`/`.xlsx`/`.odt`/`.epub`) ingestion (`POST /v1/files`, `/v1/chat/completions`, `/v1/messages`, and `airig-ctl chat --image/--file`).

On top of the engine sits a **local HTTP/SSE server** (`airig-serve`, bound to `127.0.0.1:8091`) with streaming tool calling, reasoning budgets, JSON schema-constrained output, hot model swapping, and multi-agent batching.

| At a Glance (`1× R9700 32 GiB` + `64 GiB DDR5`) | Highlight |
| :--- | :--- |
| **Fastest solo decode** | **`140.6 tok/s`** (`Qwen4-35B-A3B`, 100% VRAM) |
| **Fastest multi-agent swarm** | **`220.6 agg tok/s`** across 4 concurrent agents |
| **Largest model (no pruning)** | **`748B` DeepSeek-V4.1-Flash-1214 (MoE)** — **`34.0 tok/s`** Oracle / **`29.8 tok/s`** coding sweep (`AREX-HAREX_H100_V1`), **`332 tok/s`** cold prefill |
| **`Q8_0`-trunk `748B` (`H-AREX` V1)** | **`18.09 tok/s`** 18-task 6-pillar avg (**`+28.3%`** vs `14.10` baseline, `12/18` parity, **`2.537` PPL** `37/48` Top-1, `190.3 GiB` self-contained + `2.68 GiB` `DSpark-36E`) |
| **Context window** | Up to **`256K` All-VRAM** / **`1M` Pinned-UVA** (persistent NVMe Radix KV cache) |
| **Agent session fork latency** | **`259–640 µs`** Copy-on-Write (KV + recurrent state) |
| **Multimodal & Document I/O** | **Images, SVG, Hybrid PDF, DOCX/PPTX/XLSX** (`0 B` permanent VRAM `mmproj` + Pure-Rust `airig-media`) |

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
| **NVMe `128`-tok Radix KV cache** | **`5.71 s` TTFT** (`8.69×` tail-edit) · **`1.55 s` TTFT** cross-restart (**`10,642 eff tok/s`**) | Persistent `.rkv`/`.swa` · **`34.58×`** (`481.5 ms`) in-session slab hit · `16/16` lockstep parity |
| **Smoke `spec_k=4` decode** | **`23.85 tok/s`** cold (`82.0%` hit) · **`29.92 tok/s`** warm (`84.0%` hit; `11.15 tok/s` `spec_k=0`) | `OASD-5` adaptive block-diffusion + `1,440`-slot (`12.79 GiB`) GTT tail cache + `ClassLRU` CRF + zero-SDMA HIP |
| **Live `:8091` `256K` SSE decode** | **`17.67 tok/s`** Rust (`off`) · **`13.78 tok/s`** `｜DSML｜` tool call · **`13.12 tok/s`** `<think>` Rust · **`11.53 tok/s`** chat | `cached = 203/213`, `ttft = 784 ms` multi-turn |
| **CoW fork latency** | **`296–654 µs`** | Refcounted FP8 MLA/SWA + `DSpark` state clone (`< 660 µs` post-373-tok prefill) |

### DeepSeek-V4.1-Flash-1214 (`748B` Sparse MoE · `H-AREX` Dual-Bank w/ `Q8_0` Attention/Shared-Expert Trunk)
DeepSeek-V4.1-Flash-1214 is a **748B sparse MoE** (`40` layers × `384` routed experts = `15,360` routed experts + always-on shared experts + `196B` `MXFP8` Engram). In `AREX-MXFP4_Q8_DENSE`, `"Q8_0 dense"` refers specifically to the **always-active non-routed trunk layers** (MLA attention projections, shared experts `ffn_*_shexp`, `engram_kv`, embeddings, and `output.weight` = `7,569 MiB` VRAM) staying untouched at `Q8_0` + `F32` rather than shrinking to `Q4_K` (`5,096 MiB`):
`H-AREX` pins **`380` super-hot Native `MXFP4` experts** in VRAM Bank A while mounting the verified `40/40` AREX-aligned fast tier into dynamic `ClassLRU` Bank B (`1,258–1,364` VRAM slots), `37.27 GiB` DDR5, `1,440` zero-copy GTT tail slots (`12.79 GiB`), and the `86.54 GiB` `5:1` dual-NVMe `O_DIRECT` sidecar (`0` extra disk bytes, `VmSwap = 0`):

| Workload / Metric | `AREX-HAREX_H100_V1` + `DSpark-36E` (40L Forged) | `H-AREX` Dual-Bank (`Q8_0` Dense Baseline) | Uniform `277.5 GiB` `MXFP4` (`AIRIG_DISABLE_HAREX=1`) |
| :--- | :--- | :--- | :--- |
| **Disk & Drafter VRAM** | **`190.34 GiB` self-contained** + **`2,679 MiB`** `DSpark-36E-MXFP4` (`-1,141 MiB`) | `277.5 + 142.4 GiB` companion + `3,820 MiB` `DSpark-128E` | `277.5 GiB` + `3,820 MiB` `DSpark-128E` |
| **VRAM + RAM layout** | **`1,761–1,858 / 15,360` GPU** (`380` `MXFP4` + `1,381–1,478` `ClassLRU`) · `3,780` DDR5 · `1,440` GTT | `1,638–1,744 / 15,360` GPU (`380` `MXFP4` + `1,258–1,364` `ClassLRU`) · `3,814` DDR5 · `1,440` GTT | `1,070 / 15,360` GPU `MXFP4` · `1,862` DDR5 · `560` GTT (`7,569 MiB` `Q8_0` dense) |
| **Smoke `spec_k=4` decode** | **`29.80 tok/s`** 64-tok Rust sweep (`93.6%` accept, `13.19` `spec_k=0`) · `25.46` warm `fn add` | **`22.98 tok/s` cold** (`73.6%` hit) · **`27.12 tok/s` warm** (`24.35 tok/s` sweep, `11.24` `spec_k=0`) | — |
| **Fidelity & 6-pillar (`256K`)** | **`34.01 tok/s`** Oracle (`86.2%` accept) · **`20.87 tok/s`** `fenwick_tree` · **`18.09 tok/s`** 18-task avg (**`+28.3%`**, `12/18` parity) | **`27.09–28.98 tok/s`** Oracle · **`19.66–20.54 tok/s`** `fenwick_tree` · **`14.10 tok/s`** 18-task avg (`12/18`) | **`6.15 – 7.57 tok/s`** (`53.1%–56.3%` VRAM hit; `4.12–4.38 tok/s` @ `spec_k=0`) |
| **Held-out fidelity (PPL / Top-1)** | **`2.537` Agg PPL** (`37/48` Top-1, `JSD = 0.0105` nats, `100%` Top-5 agree) | **`3.512–3.865` Agg PPL** (`34–35/48` Top-1, `14/16` HIP, vs `4.757` PPL on `IQ2_TIERED`) | **`3.129` Agg PPL** (`2.055` Rust `15/16` Top-1, `2.364` HIP, `38–39/48` Top-1) |
| **CoW fork & Radix slab** | **`645 µs`** fork · **`29.83×`** (`531.2 ms`) Radix slab hit · `3/3` `Screened==Full` · `VmSwap = 0` | **`643 µs`** fork · **`29.18×`** (`561.9 ms`) Radix slab hit · `3/3` `Screened==Full` · `VmSwap = 0` | `3/3` `Screened==Full` · `32/32` `spec_k=4 == spec_k=0` · `VmSwap = 0` |

</details>

---

## Supported Models

`airig-serve` automatically detects the model architecture from each GGUF file's `general.architecture` metadata and can hot-swap models in place over HTTP.

| Architecture | Tested Model | Footprint | Context | Multimodal (`mmproj`) | Best For |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`qwen4exp`** | `Qwen4-35B-A3B` (`UD-Q5_K_XL`) | `40.2 GiB` | `229K` | `qwen3vl_merger` (`2048`d) | Ultra-fast daily coding & 4-agent swarms (`140–221 tok/s`) |
| **`qwen4exp`** | `Qwen3.8-Flash-Next` (`IQ3_S` + PLE) | `78.1 GiB` | `131K` | `qwen3vl_merger` (`2560`d) | High-speed large MoE with persistent `.airs` prefixes (`72.6 tok/s`) |
| **`deepseek41`** | `DeepSeek-V4.1-Flash-1214` (`AREX-HAREX_H100_V1` / `H-AREX` `Q8_0`-Trunk / `AREX-IQ2_TIERED`) | `142.4–277.5 GiB` + Engram | `256K` / `1M` | **`deepseek41v` (`927 MiB` BF16, `5120`d)** | Frontier `748B` sparse MoE (`18.1–34.0 tok/s`, `2.54` PPL), `｜DSML｜` tools, vision & huge context |
| **`glm5-next`** | `GLM-5.3-Flash` (repacked `IQ2`) | `89.1 GiB` | `131K` | Text / docs | Sparse MLA + Kimi Delta Attention (KDA) |

---

## How It Works

<div align="center">
  <img src="docs/assets/memory-hierarchy.png" alt="3-tier memory hierarchy running a 748B model on one 32 GiB GPU and 64 GiB RAM" width="100%">
</div>

Instead of wrapping an existing C++ engine, `ai-rig` combines five custom systems ideas built specifically for **AMD RDNA4 + Zen 4**:

1. **Activation-Ranked Intra-Layer Dual-Precision MoE (`AREX` + `H-AREX`) & 8-Class `ClassLRU`** — Standard mixed-precision quants (e.g., per-layer `ggml` mixes) assign one bit-width per entire MoE tensor, which either crushes rank-0 hottest experts to 2-bit alongside cold tail experts or bottlenecks uniform `MXFP4` (`17.9 MiB/expert`) at `~6.7 tok/s` behind PCIe 4.0 NVMe bandwidth. Using standard GGUF block formats (`MXFP4`, `Q8_0`, `IQ*`), `ai-rig` solves this inside each layer:
   - *Offline (`airig-dsv41-quant`)*: Physically permutes all `384` routed expert slices *plus* matching `ffn_gate_inp` router rows & `exp_probs_b.bias` hottest → coldest (`AREX`), quantizes only upcast `BF16` 2D dense tensors back to `Q8_0` (`0.99998` cosine), and hardlinks unchanged `MXFP4` shards in O(1) (`14.0 s`, `0` extra disk bytes).
   - *Hardware-Aware Weight Forge (`airig-forge` + `scripts/colab/`)*: Captures exact R9700 HIP calibration taps (`airig-ctl forge dsv41-tap`), distills a 36-expert `MXFP4` `DSpark` drafter (`-1,141 MiB` VRAM → `+123` extra GPU `ClassLRU` slots), trains 40-layer hardware-aware routing concentration + Rank-64 LoRA healing against the untouched 40-layer `UD-Q8_K_XL` teacher stream, and merges self-contained `ffn_*_exps_hot.weight` (`MXFP4`) + imatrix-weighted tiered `ffn_*_exps.weight` shards offline (`airig-dsv41-quant --apply-phase-b-deltas --emit-self-contained-harex 64`), verified by a deterministic 18-task 6-pillar harness (`airig-ctl forge eval`: `14.10 -> 18.09 tok/s`, `+28.3%` at `12/18` parity and `2.537` PPL).
2. **Custom RDNA4 Wave32 & Zero-SDMA Fused Kernels (`gfx1201_ops.hip`)** — Calls native `__builtin_amdgcn_wmma_*` (`BF16`, 4-bit `MXFP4`/`IQ4_XS` `iu8` MoE, and 2-bit Lloyd-Max `iu8` `ScreenedLmHead`), single-cycle FP8 E4M3 (`__builtin_amdgcn_cvt_f32_fp8`), dual-destination VGPR->VRAM+GTT `dsv41_hc_apply_pre_dual` (zero SDMA DtoH), and 1-block fused `moe_topk_sqrtsoftplus_buckets_pack_f32`, keeping static LDS `<= 16 KB` for 4 WG/WGP occupancy.
3. **Dual-Engine cIOD PCIe Split-Join + Zen 4 AVX-512 + `io_uring` Dual-NVMe `O_DIRECT`** — Splits ready misses across cIOD PCIe x16 (`h2d_stream` up to 6-expert bank-planar `gate+up` vs `down` split-join from the `1,440`-slot / `12.79 GiB` zero-copy GTT tail cache) and 7 pinned Zen 4 cores (`vpshufb`/`vpermb` + `vpdpbusd` `P=1..=5`), overlapped with 1 MiB SQE `io_uring` (`IORING_SETUP_COOP_TASKRUN`) zero-bounce `O_DIRECT` reads across two NVMe drives.
4. **Offload-Aware Speculative Draft Pruning (`OASD-5` on `MTP` / `DSpark`)** — Zero-SDMA `head_argmax_512` Top-1 softmax confidence prunes doomed low-confidence tail drafts before they pull cold NVMe I/O while unlocking `DSpark`'s free 5th block-diffusion slot (`d_5`) on high-confidence steps, delivering `23.0–29.9 tok/s` with 100% exact greedy parity.
5. **Persistent Radix KV & Sub-Millisecond Forks** — Repeated prompts and system tool schemas are content-hashed in `128`-token blocks on NVMe (`.rkv`/`.swa` and `.airs`), surviving restarts so multi-turn chats skip expensive re-prefills. Forking an agent session only refcounts KV pages and clones the small recurrent state (`259–296 µs`).
6. **Zero-Permanent-VRAM Vision (`mmproj`) & Pure-Rust Document Pipeline** — `StreamedVisionEncoder` streams `deepseek41v` (`DeepSeek-V4.1-Flash-1214`) and `qwen3vl_merger` (`Qwen4`/`Qwen3.8`) ViT layers from read-only `mmap` directly into dormant prefill scratch pools using isolated RDNA4 WMMA vision & 3D M-RoPE kernels (`0.0%` baseline HSACO drift, `64 MiB` host BF16 LRU, `MADV_DONTNEED` on `>= 100 GiB` packs), paired with off-`PinnedPool` Pure-Rust decoding for images, SVGs, hybrid PDFs, and Office documents (`docs/MULTIMODAL.md`).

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
- **Use something else if:** you need CUDA, Metal, Vulkan, Windows/macOS support, or arbitrary Hugging Face architectures outside `deepseek41`, `qwen4exp`, and `glm5-next`. For broad cross-vendor portability, [`llama.cpp`](https://github.com/ggml-org/llama.cpp), [`vLLM`](https://github.com/vllm-project/vllm), [`SGLang`](https://github.com/sgl-project/sglang), and [`mistral.rs`](https://github.com/EricLBuehler/mistral.rs) are better choices.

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
cargo test --release -p airig-media -p airig-gguf -p airig-cpu -p airig-grammar -p airig-router -- --nocapture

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
./target/release/airig-ctl chat --image diagram.png "Explain the architecture in this diagram."
./target/release/airig-ctl chat --file paper.pdf --pages 1-6 --pdf-mode hybrid "Summarize key tables."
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
[`pi-extension/`](pi-extension/README.md) connects the [Pi](https://pi.dev) coding agent directly to `ai-rig` with prefix-safe context management, streaming thinking/tool calls, hot model switching (`/airig-model`), live VRAM/KV telemetry (`/airig-status`), 3-layer Rust↔HIP↔HSACO code intelligence (`inspect_trajectories`, `inspect_hsaco`, `code_intel`, `search_rig_knowledge`), and optional multi-agent helpers (`subagent`, `delegate_recon`, `delegate_research`, `run_isolated`).

### 6. Realtime Trajectory Dashboard (`:8092`) & Nightly Self-Improving Loop
[`autopilot/`](docs/SELF_IMPROVING_LOOP.md) and [`dashboard/`](dashboard/index.html) host an always-on silicon & 6-lane trajectory console (`ai-rig-dashboard.service` on port `8092`) plus a sandboxed nightly self-improving loop (`01:00–06:00` local) driven by local `DeepSeek-V4.1` via the Pi SDK — profiling `SOL%` bottlenecks, authoring optimizations in isolated git worktrees, verifying `N=3` hardware benchmarks and `Q8_0` + `MXFP4` quant preservation floors under an exclusive GPU-0 lease, and atomically hot-swapping `airig-serve` with instant `last_known_good` auto-rollback.

---

## Repository Layout & Documentation

| Path | What Lives Here |
| :--- | :--- |
| `bins/airig-serve/` | Local HTTP + SSE inference server (`127.0.0.1:8091`) |
| `bins/airig-ctl/` | Zero-dependency CLI client, 5-phase benchmark, and shard repacker |
| `crates/airig-gguf/` | Zero-copy mmap GGUF v3 loader, `mmproj` discovery/metadata, tokenizers, and `airig-dsv41-quant` tiered repacker |
| `crates/airig-media/` | Pure-Rust image/EXIF, `resvg` SVG, hybrid `hayro`+`lopdf` PDF, Office (`.docx`/`.pptx`/`.xlsx`/`.odt`/`.epub`) & `mmproj` preprocessors |
| `crates/airig-cpu/` | Zero-stall Zen 4 AVX-512 VBMI/VNNI/BMI2 kernels, `PinnedPool`, PLE/Engram, `AREX` ranks |
| `crates/airig-hip/` | Raw `libamdhip64` FFI + `gfx1201` HIP/WMMA kernels (`ScreenedLmHead`, FP8 FA/MLA, mHC, isolated `gfx1201_vision.hiph`) |
| `crates/airig-grammar/` | Byte-level JSON Schema → DFA compiler & cached vocab bitmask |
| `crates/airig-scheduler/` | Paged FP8 GQA/MLA KV pools, 3D M-RoPE/media spans, CoW forks, and `.airs` (`AIRSMM01`) NVMe swap |
| `crates/airig-models/` | `DeepSeekV41Engine`, `Qwen4ExpEngine` + `MtpDraftEngine`, `Glm5NextEngine` + `GlmMtpEngine`, `StreamedVisionEncoder` |
| `crates/airig-router/` | Dedicated GPU worker, `/v1/files`, multimodal ingestion, coalescing batcher, `｜DSML｜`/Qwen/GLM parsers, trajectory SSE API |
| `crates/airig-trace/` | Unified-clock 6-lane trajectory profiler, `SOL%` analyzer, 9-class bottleneck detector, Perfetto exporter |
| `crates/airig-forge/` | `DeepSeek-V4.1` calibration tapper (`dsv41-tap`), 18-task 6-pillar deterministic verifier (`forge eval`), MoE surgery & FP8 healing |
| `autopilot/` | Always-on `:8092` Control Plane, Pi SDK 3-phase self-improving loop, HSACO/code intelligence, Model Scout |
| `dashboard/` | Zero-build realtime silicon, 6-lane Canvas waterfall, 40-layer heatmap & Autopilot web console |
| `knowledge/` | Cross-referenced RDNA4/Zen4/H-AREX silicon playbooks and value-ranked `experiments.jsonl` memory |
| `config/` | `nodes.toml` model registry, `autopilot_goals.toml` goal contract, and calibrated `AREX` rank tables |
| `pi-extension/` | Pi coding agent extension & telemetry-aware subagent helpers |
| `scripts/` | Resumable `DeepSeek-V4.1` `AREX` repacking pipeline & `scripts/colab/` ephemeral cloud GPU Phase A/B training forge |
| `sys/` | Host kernel/GPU tuning scripts and systemd units |

| Guide | Read This For… |
| :--- | :--- |
| [DESIGN.md](DESIGN.md) | Deep architecture notes, VRAM budgets, hybrid MoE regimes, and scheduler design |
| [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) | End-to-end walkthrough of prefill, batched decode, speculative rollback, and SSE |
| [docs/MULTIMODAL.md](docs/MULTIMODAL.md) | Pure-Rust image/PDF/Office ingestion, `mmproj` (`deepseek41v` & `qwen3vl_merger`), 3D M-RoPE, and `0 B` VRAM ViT architecture |
| [docs/API_AND_CLI.md](docs/API_AND_CLI.md) | Every HTTP endpoint (`/v1/files`, `/v1/chat/completions`, `/v1/messages`), server flag, CLI subcommand, and repacker option |
| [docs/OPERATIONS_AND_TUNING.md](docs/OPERATIONS_AND_TUNING.md) | Kernel tuning, `AREX` calibration, `nodes.toml`, and `rocprofv3` |
| [docs/SELF_IMPROVING_LOOP.md](docs/SELF_IMPROVING_LOOP.md) | 6-lane trajectory profiler, `:8092` dashboard, sandboxed Pi SDK nightly loop & quant gates |
| [FEATURE_CHECKLIST.md](FEATURE_CHECKLIST.md) | What is verified vs. experimental vs. planned |
| [AGENTS.md](AGENTS.md) | Build environment, kernel invariants, and regression gates for contributors |

---

## License

Licensed under the [MIT License](LICENSE).
