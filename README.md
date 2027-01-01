<div align="center">

<img src="docs/assets/hero-banner.png" alt="ai-rig — running up to 748B Mixture-of-Experts models across NVMe, DDR5, and AMD RDNA4 GPU memory" width="100%">

# ai-rig

**Run massive open-weight AI models — up to 748 billion parameters, with native image and document understanding — fast on a single AMD workstation.**

A from-scratch local AI inference engine and multi-agent server built in pure Rust, custom AMD RDNA 4 GPU kernels, and AMD Zen 4 CPU SIMD. No `llama.cpp`. No Python in the inference path.

<p>
  <a href="#why-ai-rig-exists">Why It Exists</a> &bull;
  <a href="#benchmarks">Benchmarks</a> &bull;
  <a href="#how-it-works">How It Works</a> &bull;
  <a href="#supported-models">Models</a> &bull;
  <a href="#quickstart">Quickstart</a> &bull;
  <a href="#built-in-chat-ui-pwa">Chat UI (PWA)</a> &bull;
  <a href="#documentation">Docs</a>
</p>

![Rust 2024](https://img.shields.io/badge/Rust-edition%202024-orange?style=flat-square&logo=rust)
![AMD RDNA4](https://img.shields.io/badge/AMD%20RDNA4-gfx1201%20HIP-ED1C24?style=flat-square&logo=amd)
![Zen 4 AVX-512](https://img.shields.io/badge/CPU-Zen%204%20AVX--512-0071C5?style=flat-square)
![API](https://img.shields.io/badge/API-OpenAI%20%26%20Anthropic%20Compatible-3fb950?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)

</div>

---

## Why `ai-rig` Exists

Frontier open-weight models like **DeepSeek-V4.1-Flash (748B)** normally require an expensive multi-GPU server rack because their weights take hundreds of gigabytes.

Under the hood, though, modern frontier models are **Mixture-of-Experts (MoE)** networks: even if a model stores 748 billion parameters on disk, it only activates a small set of specialized "experts" for each word it generates.

General-purpose local engines still hit a wall on a **32 GB GPU + 64 GB RAM** desktop when running models this large. Moving whole layers to CPU is slow, and once a model is bigger than system RAM, reading weights from an SSD thrashes the operating system's file cache and brings generation to a crawl.

**`ai-rig` is built specifically to break that wall by treating your GPU, CPU, RAM, and SSDs as one coordinated engine:**

- **Uses your whole machine in parallel** — Your GPU runs the core model and most frequently used experts, your CPU simultaneously computes medium-traffic experts pinned in DDR5 RAM, and dual NVMe SSDs stream rare experts directly without evicting RAM.
- **Flips 748B generation from SSD-bound to GPU-compute bound** — Pretraining load-balancing biases (`exp_probs_b`) normally drag low-weight cold SSD experts into every decode step. A fused 1-block GPU 4-tier cache-aware router (**Deterministic `PSR`**), unified single-launch multi-bank resident MoE (`-240` launches/step, `MC_CHUNK=6/10`), fused multi-stream `DSpark` drafting (`-16.8%` to `-21.6%`), concurrent SMT Core 8 DDR5 staging + pipelined 2-stage GPU `gate+up`/`down` overlap, `POSIX_FADV_WILLNEED` Engram readahead, dynamic KV-to-expert VRAM lending, and RDNA4 `3.23 GHz` dynamic SMU boost cut cold NVMe traffic by **78%**, lifting live `748B` generation from **`18.4 → 45.4 tokens/s`** (`2.47×`) solo with **zero loss on 18-task 6-pillar quality (`12/18` teacher parity)**, **`46.2 aggregate decode tokens/s`** (`3.40 TFLOP/s`) across 2 concurrent agents in `balanced` mode, and up to **`55.3 tokens/s` solo / `60.8 aggregate decode tokens/s` (`3.82 TFLOP/s`)** across 2 agents in `turbo` mode.
- **Preserves precision where quality lives** — Every always-active layer (attention, shared reasoning blocks, vision, and the hottest experts) stays at crisp 8-bit or native RDNA 4 FP8-WMMA 4-bit precision in GPU memory. Only the rarely triggered "long-tail" experts use 2–3 bit compression so they stream quickly.
- **Remembers long contexts across restarts** — Processed conversation history is saved in content-addressed blocks on SSD, so resuming a 16,000+ token coding session takes ~1.5 seconds instead of re-reading the prompt from scratch.
- **Branches parallel coding agents in under a millisecond** — Multiple agents working on the same codebase share prompt memory (Copy-on-Write) and fork in **0.3–0.65 ms**.
- **Reads images, PDFs, and Office files natively** — Understands screenshots, diagrams, PDFs, Word, PowerPoint, and Excel documents with **zero permanent GPU memory overhead** when you return to text chat.

On top sits `airig-serve`, a drop-in local HTTP/SSE server (`127.0.0.1:8091`) compatible with OpenAI, Anthropic, and vLLM clients — complete with a **built-in responsive Chat Web UI (installable PWA)**, `183–459×` faster parallel BPE tokenization (`/v1/tokenize`, `/v1/detokenize`), zero-stall `Expect: 100-continue` uploads, flat intrusive `O(1)` wide-copy drafting (`5 -> 11 -> 15` tokens/pass), streaming tool calls, incremental `O(L)` stop sequences, adjustable reasoning effort, strict JSON-schema outputs, and live model hot-swapping.

> [!NOTE]
> **Security & Passkey Auth:** `airig-serve` supports **Passkey-only (WebAuthn / FIDO2)** authentication (`auth_passkey_enabled = true`) and **native SSL/TLS** (`tls_listen = "0.0.0.0:8443"` or HTTPS via `tailscale serve`), while keeping direct local loopback (`127.0.0.1` with no proxy headers) frictionless for `pi` and `airig-ctl`. If you run with authentication disabled, keep `airig-serve` bound to `127.0.0.1` or an isolated private LAN/VPN only.

| At a Glance *(1× 32 GB AMD GPU + 8-Core Ryzen CPU + 64 GB RAM)* | Measured Result |
| :--- | :--- |
| **Fastest daily coding (`35B` MoE, 100% in GPU)** | **`180.6 – 181.9 tokens/s`** solo &bull; **`251.3 tokens/s`** across 4 parallel agents &bull; **`4,020 – 8,919 tokens/s`** prefill |
| **Largest frontier model (`748B` MoE, zero pruned experts)** | **`45.4 tok/s`** balanced solo (`12/18` parity) &bull; **`55.3 tok/s`** turbo solo &bull; **`49.1–60.8 agg decode tok/s`** 2-agent (`3.40–3.82 TFLOP/s`) &bull; **`485 tok/s`** cold `20.7K` prefill (`9,599` warm `5.8K`) |
| **Maximum context window** | **`256,000` tokens** in GPU memory *(or **`2 × 256,000` concurrent** / up to **`1,000,000` tokens** Pinned-UVA)* |
| **Cloning a live session for a sub-agent** | **`0.26 – 0.80 ms`** *(shared Copy-on-Write memory)* |
| **Built-in image & document support** | **PNG, JPEG, WebP, SVG, PDF, DOCX, PPTX, XLSX, EPUB** |

---

## Benchmarks

Every number below was measured on **a single desktop workstation**:
**AMD Radeon AI PRO R9700 (32 GB VRAM)** &bull; **AMD Ryzen 7 7700 (8 cores / 16 threads)** &bull; **64 GB DDR5-6000 RAM** &bull; **2× PCIe 4.0 NVMe SSDs**.

<div align="center">
  <img src="docs/assets/benchmarks.png" alt="ai-rig generation speed and prompt processing benchmarks" width="100%">
</div>

| Model | Total Parameters | Prompt Reading Speed | Generation Speed | Best Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen4-35B-A3B** | `35B` (`3B` active) | **`4,020 – 8,919 tok/s`** | **`180.6 – 181.9 tok/s`** solo (`251.3 tok/s` 4-agent swarm) | Instant daily coding & parallel agent swarms |
| **Qwen3.8-Flash-Next** | `~80B+` sparse MoE | **`1,475 tok/s`** | **`72.6 tok/s`** solo (`114.0 tok/s` swarm) | Mid-size MoE exceeding 32 GB VRAM |
| **DeepSeek-V4.1-Flash** *(hardware-tuned + PSR)* | **`748B`** (`552B` MoE + `196B` memory) | **`485 tok/s`** cold `20.7K` (`10,642 eff tok/s` cached) | **`45.4 tok/s`** solo balanced (`12/18` parity) &bull; **`55.3 tok/s`** solo `turbo` &bull; **`46.2–60.8 agg decode tok/s`** 2-agent (**`3.40–3.82 TFLOP/s`**) | Frontier reasoning, 2-agent swarms, vision & 256K–1M context |

#### Breaking the Single-GPU `748B` NVMe/RAM Wall (`DeepSeek-V4.1-Flash-1214`, All `15,360` Experts Intact)

Even workstations with **503 GiB of 8-channel server RAM and 24 CPU cores** top out around **`~19 tok/s`** single-stream on DeepSeek-V4.1 under exact routing. On a **32 GB R9700 + 64 GB DDR5 + Dual NVMe** desktop, combining `H-AREX V1`, `DSpark-36E-V2`, dynamic `>64K` KV→VRAM lending (`1,790` GPU experts), **Deterministic 4-Tier Prefetch-Steered Routing (`PSR`, [arXiv:2610.34721](https://arxiv.org/abs/2610.34721))**, unified single-launch multi-bank resident MoE (`-240` launches/step, `MC_CHUNK=6`), **staggered `A/B` half-layer ping-pong** (`53.4%` decode concurrency, `268.3 GB/s` GDDR6, `29.9 GB/s` AVX-512, `96–100%` NVMe overlap), and `POSIX_FADV_WILLNEED` Engram readahead (`17.3 µs`) eliminates 78% of cold SSD traffic and makes the 748B model **GPU-compute bound** (`2,370–3,100+ MHz` SCLK, `3.16 TFLOP/s`):

| Operating Mode (`1× R9700 32 GB + 64 GB DDR5`) | Live `:8091` `bench` (`256`-tok Cold → Warm) | Live `:8091` `<think>` Rust (`256`-tok Cold → Warm) | 2-Agent Concurrent Swarm (`2 × 256K` UVA) | 18-Task 6-Pillar Avg & Quality *(`0` LLM-as-Judge)* |
| :--- | :---: | :---: | :---: | :---: |
| **Strict `0`-ULP Exact (`AIRIG_DSV41_PSR=off`)** | `16.5 → 18.4 tok/s` *(`34.0` Oracle)* | `12.5 → 16.5 tok/s` | — | `18.1 tok/s` (`1.28×`) &bull; **`12 / 18` (`67%`)** *(matches teacher)* |
| **`AIRIG_DSV41_PSR=balanced`** *(recommended)* | **`28.3–40.2 → 43.1–45.4 tok/s` (`2.47×`)** | **`25.9–31.1 → 29.9 tok/s` (`2.1×`)** | **`49.1–55.4 agg decode`** (`35.0–40.5` wall, **`3.40 TFLOP/s`**, `3.22 GHz` boost, fused `DSpark` + `mt12/mb10`) &bull; **`43.5–44.7`** (`53.4%` conc, `A/B` ping-pong) | **`27.0 tok/s`** (`1.92×`) &bull; **`12 / 18` (`67%`) — Full parity** |
| **`AIRIG_DSV41_PSR=turbo`** *(max speed, `J=0`)* | **`54.2 → 55.3 tok/s` (`3.01×`, `70.9 ms/st`, `274 GB/s`)** | **`31.4 → 33.6 tok/s` (`2.5×`)** | **`60.7–60.8 agg decode`** (`40.1–42.8` wall, `119.2 ms/st`, **`3.82 TFLOP/s`**, `3.23 GHz` peak, `65°C`) | **`32.7 tok/s`** (`2.32×`) &bull; **`11 / 18` (`61%`)** *(5 of 6 pillars)* |

<details>
<summary><b>Detailed benchmark breakdown (memory splits, quality parity & configurations)</b></summary>

### 1. Qwen4-35B-A3B (`UD-Q5_K_XL`, 100% GPU Resident, 229K Context)
Measured via `./target/release/airig-ctl bench`:

| Workload | Result | Notes |
| :--- | :--- | :--- |
| **GPU memory layout** | `40/40` layers, **`10,240 / 10,240` experts in VRAM** | `1,116 MiB` free VRAM headroom + built-in draft head (`0` spills across `363` HIP kernels) |
| **Prompt prefill (`1.4K` / `2.9K` / `6.35K` tokens)** | **`8,661–8,919 tok/s`** / **`5,469–5,517 tok/s`** / **`4,020–4,050 tok/s`** | Specialized `Q4_K`/`Q5_K`/`Q6_K` FP8-E4M3 WMMA MoE + zero-atomic BF16 MoE down + zero-sync `all_gpu` prefill + fused `Q8_0` HC WMMA + WY-WMMA GDN |
| **Single-stream generation (`256` tokens)** | **`180.60–181.85 tok/s`** (`190.6` @ `71.6%` acc) | Specialized `Q5_K`/`Q6_K` 4-token-blocked MoE decode + fused `Q8_0` HC down/up + `62.1–63.3%` speculative draft acceptance |
| **4-agent parallel swarm** | **`250.72–251.29 aggregate tok/s`** (`329–334 µs` avg session fork) | Automatic 5 ms request batching with CoW KV + GDN/PLE + `mt8` `Q8_0` HC & `cs+=4` MoE |

### 2. DeepSeek-V4.1-Flash-1214 (`748B` Total — All `15,360` Routed Experts Intact)
Comparing three local configurations of the same 748B model:
1. **Hardware-Tuned Dual-Precision (`AREX-HAREX_H100_V1` + 36-Expert Drafter)**: `190.3 GiB` self-contained model + `189 GiB` NVMe n-gram memory (`Engram`). Keeps 100% of always-on attention/shared-expert layers at 8-bit (`Q8_0`) and pins 380 top experts in 4-bit (`MXFP4`), with 40-layer hardware-aware routing concentration and LoRA quality healing trained against the uncompressed teacher.
2. **Baseline Dual-Precision (`H-AREX` `Q8_0` Trunk)**: Untuned 8-bit trunk + 380 4-bit hot experts + 2–3 bit companion fast tier + 128-expert drafter.
3. **Uniform 4-Bit (`277.5 GiB` `MXFP4`)**: All 15,360 experts kept at 4-bit (`MXFP4`) — maximum raw precision, bottlenecked by PCIe 4.0 SSD bandwidth.

| Metric | Hardware-Tuned `H-AREX V1` (`190 GiB`) | Baseline `H-AREX` | Uniform 4-Bit (`277.5 GiB`) |
| :--- | :--- | :--- | :--- |
| **Experts kept in 32 GB GPU (`256K` ctx)** | **`1,790 / 15,360`** (`380` 4-bit + `1,381` dynamic cache + **`+29` KV-lent `<=64K`**) | `1,638 / 15,360` | `1,070 / 15,360` |
| **18-task 6-pillar & live `:8091` speed** | **`18.09+ tok/s`** exact (`18.39` `bench`) &bull; **`27.00 tok/s`** `PSR=balanced` (`28.3–40.2` cold / `44.3–45.4` warm `bench`, `42.1%` solo / **`53.4%`** 2-agent concurrency, `25.9–29.9` `<think>`) &bull; **`32.73 tok/s`** `PSR=turbo` (**`54.2–55.3`** `bench` @ `3.23 GHz`, `31.4–33.6` `<think>`) | `14.10 tok/s` | `~6.2 – 7.6 tok/s` |
| **Peak / coding & 2-agent decode** | **`34.01 tok/s`** exact Oracle (`86.2%` accept) &bull; **`55.33 tok/s`** `PSR=turbo` solo (`70.9 ms/st`, `274.4 GB/s` GDDR6) &bull; **`46.23` balanced (`3.40 TFLOP/s`) / `60.75 agg decode tok/s` `turbo` (`3.82 TFLOP/s`, `42.76` wall)** 2-agent (`2 × 256K` UVA) | `27.1 – 29.0 tok/s` | `6.15 – 7.57 tok/s` |
| **18-task 6-pillar quality score** | **`12 / 18` (`67%`)** *(both exact & `PSR=balanced` match full 6-pillar parity; `PSR=turbo` scores `11 / 18`)* | `12 / 18` (`67%`) | Reference teacher |
| **Held-out perplexity *(lower is better)*** | **`2.537`** (`37/48` Top-1) | `3.512 – 3.865` (`34/48`) | `3.129` (`38/48`) |
| **Cold prompt prefill (`20.7K` / `27K` tok)** | **`485.3 tok/s`** (`20.7K` light-cone + 8-core pack) / **`309.3 – 332.1 tok/s`** *(warm `5.8K` Phase 1b: **`9,086–9,599 tok/s`**; cold `5.6K`: `2,455–2,553 tok/s`)* | `332.1 tok/s` | — |
| **SSD-cached prompt resume (`16.5K` tok)** | **`1.55 s`** across restarts (**`10,642 effective tok/s`**) | `1.55 s` | — |
| **`gfx1201` kernel, PGO & concurrency profile (`PSR=balanced`)** | `znver4` + Fat LTO + LLVM PGO (`host_core0` `-7.8%`, `SchemaDfa` `11.4 µs`), `AsmEvo`-style post-lowering RDNA4 ISA schedule (`0`-LDS VALU `v_permlanex16_b32` + descending DPP Wave32 reductions, VOPD+DPP `dsv41_indexer_score_fp8_f32` `1.685×` HIP / `1.735×` `.s`, `K_MC=1..6` `moe_down_bkt_chunk_ct` `1.088–1.142×` `0.00e0`, 4-pass clamped `165`-VGPR Split-K MLA `1.128×` `0.00e0`), unified single-launch multi-bank resident MoE (`Bank B + Bank A MXFP4 + Lent`, `-240` launches/step, `v_bcnt_u32_b32` `ksigns_iq2xs_dev` + single-load 2-row activation reuse, `MC_CHUNK=6` solo + `mb10` `MC_CHUNK=10/8` for `nt > 6`), zero-spill `mt12` (`Q8_0`/`F32` 4-token-prefetched + `gemm_splitk_f32_mt12` + `batched_head_gemm_q8_0_mt12` + `shexp_*_mt12`, **`3.30–3.42 TFLOP/s`** 2-agent peak), branchless zero-padded LDS Split-K FP16-WMMA MLA + fused inverse RoPE (`2.5–5.5×`, `2..=6 => 4`), fused `rmsnorm+rope+store_kv` (`3 -> 1`), `IQ2_XXS`/`IQ2_S` L0 LDS bypass (`1.04–1.07×`, `0 B` LDS), `float4` F32 GEMM (`2.11×`), 8-core `quantize_hq_range >= 4` (`27.5–29.9 GB/s` AVX-512), concurrent SMT Core 8 `AsyncStageRunner` + pipelined 2-stage GPU `gate+up`/`down` (`42.1%` solo concurrency, `99%` PCIe overlap) + opt-in staggered `A/B` half-layer ping-pong (**`53.4%`** 2-agent decode concurrency, **`268.3 GB/s`** GDDR6, **`96–100%`** NVMe overlap), `POSIX_FADV_WILLNEED` Engram (`17.3 µs`), **`363/363`** `0`-VGPR-spill HSACO | — | — |

*(A lighter `142.4 GiB` `AREX-IQ2_TIERED` profile with 4-bit attention is also supported for `28.95–32.13 tok/s` smoke decode when disk space is tight.)*

</details>

---

## How It Works

<div align="center">
  <img src="docs/assets/memory-hierarchy.png" alt="How ai-rig splits a 748B model across 32 GB GPU VRAM, 64 GB DDR5 RAM, and Dual NVMe SSDs" width="100%">
</div>

Rather than wrapping an existing C++ library, `ai-rig` combines six systems techniques tailored to single-workstation hardware:

### 1. Mixed Precision Inside Every Layer + Dynamic KV→Expert VRAM Lending
Standard quantized files pick a single bit-width for an entire layer. On a 748B model, keeping all 15,360 experts at 4-bit makes cold SSD reads too heavy (~7 tokens/s), while shrinking everything to 2-bit hurts reasoning and coding accuracy.

`ai-rig` sorts experts inside each layer from most-used to least-used:
- **Always-on layers** (attention, norms, routers, and shared experts) stay at **8-bit / 32-bit** in GPU memory.
- **The most popular experts** are pinned in GPU memory at native **4-bit (`MXFP4`)** — unpacked in 3 instructions (`v_perm_b32`) straight into hardware **RDNA 4 FP8 E4M3 WMMA** matrix cores — alongside a dynamic GPU frequency/recency cache (`ClassLRU`) that automatically **borrows unused `>64K` KV cache VRAM** (`+29` extra GPU experts, reclaimed in `< 0.2 ms` whenever a conversation grows past `64K`).
- **Rarely used tail experts** use compact **2–3 bit** formats so `3,780` warm experts fit in DDR5 RAM (`+ 1,440` zero-copy GTT slots) and the coldest tail streams briskly from SSD.
- **Optional hardware-aware weight tuning** (`airig-ctl forge` + `scripts/colab/`) trains tiny routing adjustments and rank-64 LoRA heals on a cloud GPU so the model concentrates mass onto VRAM/RAM experts without losing teacher accuracy (`2.537` PPL).

### 2. Deterministic 4-Tier Cache-Aware Routing (`PSR`) — Flipping `748B` from SSD-Bound to GPU-Bound
During pretraining on thousands of datacenter GPUs, DeepSeek adds an auxiliary-loss-free load-balancing bias (`exp_probs_b`) that deliberately nudges under-used tail experts into top-8 slots with tiny weights (`4–7%`) so no expert starves. On a single desktop GPU, those low-weight tail picks trigger ~73 synchronous SSD reads per step (`40.7 GB` per 256 tokens), even though the top `174 / 384` GPU + DDR5 + GTT experts per layer already hold **over 91% of real routing mass**.

`ai-rig` solves this inside a single fused 8-warp GPU router kernel (`moe_topk_sqrtsoftplus_psr_buckets_pack_f32`, building on [arXiv:2610.34721](https://arxiv.org/abs/2610.34721)):
- **4-tier logical residency in 1 VGPR**: Ranks `VRAM` > `in-flight PCIe` > `DDR5 / GTT` > `Cold NVMe` using scale-invariant $\Delta_t = p_{\max} - \bar{p}$ bonuses and a cold-tail activation floor *before* top-8 selection, while leaving prompt prefill `0`-ULP exact.
- **Top-`J` anchor rescue + exact weight renormalization**: In `balanced` mode (`J = 1`), leading tokens always keep their exact `#1` specialist expert even if it sits on SSD, while all 8 selected experts are renormalized from unmodified `sqrt(softplus(logit))` activations so layer output norms never drift.
- **Result**: Cold NVMe reads drop by **78%** (`40.7 → 9.05 GB` cold, `< 2 GB` warm), flipping the critical hardware path from `nvme_io` to **`gpu_compute` (`250.2 GB/s` GDDR6, `3.16 TFLOP/s`, `2,370 MHz` SCLK)** and lifting speed `2.47×` to **`44.3–45.4 tok/s`** at **full `12/18` 6-pillar parity** (or **`41.5–47.1 tok/s`** in `J = 0` `turbo` mode).

### 3. GPU, CPU, PCIe, and Dual SSDs Computing Together
During each step of generation, all four hardware engines overlap (**`42.1%`** solo / **`53.4%`** 2-agent staggered `A/B` ping-pong decode concurrency, **`268.3 GB/s`** GDDR6, **`29.9 GB/s`** Zen 4 AVX-512, **`96–100%`** NVMe overlap):
- The **AMD RDNA 4 GPU** runs Split-K FlashDecoding MLA attention, shared layers, zero-spill `mt12` (`Q8_0`/`F32` 4-token-prefetched) dense GEMMs, and unified single-launch multi-bank resident MoE (`Bank B + Bank A MXFP4 + KV-Lent` in 1 launch/stage, `MC_CHUNK=6` solo / `mb10` `MC_CHUNK=10/8` for `nt > 6`) using custom Wave32 FP8/FP16-WMMA kernels (`363/363` `0`-spill HSACO, up to **`3.30 TFLOP/s`**).
- **7 pinned Zen 4 CPU cores** (physical Cores `1..7`, kept 100% SMT-free for AVX-512 VNNI) simultaneously compute warm RAM experts while a persistent **SMT Core 8 `AsyncStageRunner`** (`AIRIG_STAGE_THREADS=1`) overlaps pipelined 2-stage AVX-512 non-temporal DDR5 staging (`gate+up` → immediate GPU `moe_gate_up` launch → `down` → GPU `moe_down` + async `h2d_stream` `ClassLRU` promotion) on solo steps — and on 2-agent workloads (`recr_slots = 2`, `2 × 256K` Pinned-UVA), **staggered `A/B` half-layer ping-pong** (`AIRIG_DSV41_PINGPONG=1`) overlaps GPU execution of request `B` with 8-core AVX-512 + `io_uring` NVMe miss evaluation of request `A` at full `spec_k = 4` / `OASD-5` depth.
- **Linux `io_uring` (`O_DIRECT` with pre-registered files and pinned buffers)** stripes any remaining cold-expert reads across two NVMe SSDs directly into pre-registered GPU-accessible memory buffers without touching the Linux page cache (`0 KB` swap used), while `POSIX_FADV_WILLNEED` batch readahead cuts `L01` Engram gather from `1,831 µs` to **`17.3 µs`**.

### 4. Lossless Draft-and-Verify Speculative Decoding (Greedy & Sampled)
Reading massive model weights one word at a time wastes memory bandwidth. `ai-rig` keeps a compact companion "drafter" model (`MTP` / `DSpark-36E-V2`) 100% inside GPU memory to guess the next 4–7 tokens in milliseconds, then verifies all of them in a single pass of the main model:
- **Mathematically lossless at every temperature**: Uses exact greedy rollback at `temperature = 0` and **Exact Coupled Block / Traversal Verification** ([arXiv:2505.12398](https://arxiv.org/abs/2505.12398)) at `temperature > 0`, matching single-token sampling distributions while running **2–3× faster**.
- **SSD-aware pruning (`OASD-5`)**: Low-confidence tail guesses are pruned on-GPU *before* verification so uncertain drafts never trigger wasted SSD or RAM reads.

### 5. Persistent SSD Context Cache & Instant Agent Forking
- **Persistent prompt cache**: Conversation prefixes and large tool definitions are saved to SSD in content-hashed 128-token blocks. Even after a reboot, resuming a huge coding thread skips re-computing prior tokens (`1.55 s` for `16.5K` tokens).
- **Copy-on-Write sessions**: When a coding agent spawns parallel sub-agents to inspect files or review code, `ai-rig` shares the parent's GPU context pages instead of copying them — forking a session in **under 0.7 milliseconds**.

### 6. Zero-Memory-Tax Vision & Pure-Rust Document Parsing
Images (`PNG`, `JPEG`, `WebP`, `GIF`, `TIFF`, `SVG`), PDFs (both digital text and rendered pages), and Office files (`.docx`, `.pptx`, `.xlsx`, `.odt`, `.epub`) are parsed in 100% safe/pure Rust without external C++ dependencies like Poppler or MuPDF. Vision encoder weights stream through temporary scratch buffers before generation starts, occupying **0 bytes of permanent GPU memory**.

```mermaid
flowchart LR
    Client["Apps & Coding Agents (HTTP / SSE)"] --> Server["airig-serve (:8091) — Batching, Tool Parsers & Docs"]
    Server --> Cache["Copy-on-Write Context Pool (VRAM KV + SSD Prompt Cache)"]
    Cache --> GPU["AMD RDNA 4 GPU (32 GB VRAM) — Core Layers, Hot Experts & Drafter"]
    Cache --> CPU["Ryzen Zen 4 CPU (64 GB DDR5) — 7 AVX-512 Cores & Warm Experts"]
    SSD["Dual NVMe SSDs — Read-Only Weights & Direct Cold Streaming"] --> GPU
    SSD --> CPU
```

---

## Supported Models

`airig-serve` detects the model family automatically from GGUF metadata, switches models live over HTTP (`POST /v1/models/load`, including `< 10 ms` / `0.01 ms` cached zero-duplicate switches across `[[models]].adapter_path` variants sharing trunk shards), and hot-loads standard `.safetensors` LoRA adapters (`POST /v1/adapters/load`, including rank-$k$ directional subspace adapters built via `airig-ctl forge import-subspace`).

| Model Family | Verified Model | Size on Disk | Context | Vision & Docs | Sweet Spot |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`qwen4exp`** | `Qwen4-35B-A3B` (`Q5_K_XL`) | `40.2 GiB` | `229K` | Images, PDF, Office | Fastest coding & 4-agent swarms (`181–251 tok/s`) |
| **`qwen4exp`** | `Qwen3.8-Flash-Next` (`IQ3_S`) | `78.1 GiB` | `131K` | Images, PDF, Office | Fast large MoE larger than 32 GB VRAM (`72.6 tok/s`) |
| **`deepseek41`** | `DeepSeek-V4.1-Flash-1214` (`748B`) | `142–278 GiB` + Engram | `256K` / `2×256K` / `1M` | Images, PDF, Office | Frontier reasoning, 2-agent swarms & massive context (**`45.4 tok/s`** solo · **`44.7–47.9 agg`** 2-agent · **`47.1 tok/s`** `turbo`; `18.4–34.0` `0`-ULP) |
| **`glm5-next`** | `GLM-5.3-Flash` (`IQ2` repacked) | `89.1 GiB` | `131K` | PDF & Office text | Sparse MLA + Delta Attention architecture |

### Who Should *(and Shouldn't)* Use `ai-rig`
- **Built for:** Linux workstations with an **AMD RDNA 4 GPU (`gfx1201`)** — such as the **Radeon AI PRO R9700 (32 GB)** or **Radeon RX 9070 / 9070 XT (16 GB)** — running ROCm `7.x` alongside an x86_64 CPU (optimized for Zen 4/5 AVX-512, with AVX2 fallback).
- **Use another engine if:** you are on NVIDIA CUDA, Apple Silicon, Windows, older AMD GPU generations, or want broad plug-and-play support for dozens of model families. For cross-platform portability, [`llama.cpp`](https://github.com/ggml-org/llama.cpp), [`vLLM`](https://github.com/vllm-project/vllm), [`SGLang`](https://github.com/sgl-project/sglang), and [`mistral.rs`](https://github.com/EricLBuehler/mistral.rs) are great choices.

---

## Quickstart

### 1. Prerequisites
- **OS & GPU:** Linux with ROCm `7.x` installed (default `/opt/rocm`) and an AMD `gfx1201` GPU.
- **Toolchain:** Rust (`edition = "2024"`) and GCC 13+ runtime libraries.
- **Weights:** Place or symlink read-only `.gguf` model files in `~/.local/share/ai-rig/models/`, or point `config/nodes.toml` at your model directories (`cp config/nodes.example.toml config/nodes.toml`).

```bash
export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$ROCM_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:${LD_LIBRARY_PATH:-}"
```

### 2. Build & Run Tests
```bash
# Standard Zen 4 (-C target-cpu=znver4) + Fat LTO release build
# (on non-Zen-4/5 x86_64 hosts, pass: RUSTFLAGS="-C target-cpu=native")
cargo build --release --workspace

# Optional: 4-stage LLVM Profile-Guided Optimization (PGO) build (+3.6–5.9% throughput)
./scripts/build_pgo.sh              # Offline + live GPU/CPU/NVMe training (--offline if no GPU)

# Fast unit, code-intel, autopilot & router tests (no GPU required)
cargo test --release -p airig-media -p airig-gguf -p airig-cpu -p airig-grammar -p airig-intel -p airig-autopilot -p airig-router -p airig

# GPU kernel & scheduler tests (requires an idle gfx1201 GPU)
cargo test --release -p airig-hip -p airig-scheduler
```

### 3. Optional: Tune Linux & GPU Power Settings
Desktop Linux defaults (GPU sleep states, CPU powersave governor, and swap settings) can cause multi-second latency spikes under heavy GPU+CPU+SSD workloads. Audit or apply host tuning with:
```bash
./sys/rig-tune.sh --check    # Read-only check of CPU, GPU, PCIe, memory, and NVMe settings
sudo ./sys/install-root.sh   # Install persistent kernel/GPU tuning & systemd service
```

### 4. Start the Server & Chat
```bash
# Recommended for DeepSeek-V4.1 748B: 44.3–45.4 tok/s warm at full 12/18 quality parity
# (use AIRIG_DSV41_PSR=turbo for 54.2–55.3 tok/s, or omit for strict 0-ULP exact routing)
AIRIG_DSV41_PSR=balanced ./target/release/airig serve --config config/nodes.toml
```

In a second terminal, open **`http://127.0.0.1:8091/`** in your browser for the built-in Chat PWA, or use the unified single binary (`airig`, with automatic `argv[0]` symlink compatibility for `airig-serve`, `airig-ctl`, and `code-intel`) / any OpenAI-compatible client:
```bash
# Check live GPU/RAM status, loaded models, and full SOL/concurrency benchmark profile
./target/release/airig status
./target/release/airig models
./target/release/airig bench --profile

# Chat with text, images, or multi-page PDFs
./target/release/airig chat "Write a lock-free ring buffer in Rust."
./target/release/airig chat --image diagram.png "Explain how data flows through this diagram."
./target/release/airig chat --file paper.pdf --pages 1-6 "Summarize the main results."

# Or query the local HTTP API directly
curl http://127.0.0.1:8091/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-v4.1-flash-1214-harex-h100-v1",
    "messages": [{"role": "user", "content": "Explain Mixture-of-Experts in two sentences."}],
    "temperature": 0.6
  }'
```

---

## Built-in Chat UI (PWA), Tools & Passkey Auth

Opening **`https://<host>:8443/`**, **`https://<host>.ts.net/`** (via `tailscale serve`), or **`http://localhost:8091/`** launches the zero-dependency **AI-Rig Local Inference Studio** web app embedded directly in `airig-serve` — combining multimodal Chat, live R9700/Zen 4 silicon telemetry, the 6-lane trajectory waterfall & diff inspector, and Autopilot controls in one Passkey-authenticated PWA (`/`, `/chat`, `/dashboard`).

- **Installable Progressive Web App (PWA) & Responsive Layout**: Adapts cleanly across desktops, tablets, and phones (collapsible sidebar & parameter drawer, touch-friendly controls, safe-area support, Dark & Light themes, optional local CSS/asset and per-host PWA manifest/icon overlays from `~/.config/ai-rig/theme/` or `AIRIG_THEME_DIR`, offline shell caching via `/sw.js`, and 1-click **Install** via `/manifest.webmanifest`).
- **Unified Coding, Code Intel, MCP, Agent Skills & Web Tools Studio (Shared with Pi)**: The Web UI and `pi-extension` execute against **one unified Rust `ToolRegistry`** (`crates/airig-router/src/{tools,workspace_tools,mcp,skills,browser}.rs` over `/v1/tools*`, `/v1/mcp*`, `/v1/skills*`, and zero-GPU `airig-serve --tool-exec` / `--tool-list` offline fallback):
  - **Workspace, Code Editing, Background Turn Persistence & Shell**: `read` (1-indexed paginated text + multimodal image reads), `write` (auto-`mkdir` + per-file mutation lock), `edit` (multi-hunk non-overlapping exact replacements with unified diff cards & 0-line no-op rejection), `bash` (`/proc` descendant-tree + `-pgid` timeout cleanup, `[AI-RIG RECOVERY HINT]` failure diagnostics, & `> 20 KB` `.pi/scratch/tool-outputs/` offload), `grep` (`rg`), `find`, `ls`, and `update_state` (`<= 2 KB` `.pi/state.md` working-state ledger), scoped to each conversation's auto-created **Workspace `cwd`** and driven in the Web UI by server-persisted autonomous background turns (`/v1/conversations/{id}/turn*`, `256` tool rounds by default, `1..=1,024` configurable, or `0` for unlimited up to `2,048`, with cross-turn & Resume-seeded read-only-`bash` & heredoc-canonicalized `24`-probe loop guard, per-file mutation thrash capping, hybrid DSML/XML tool parsing with truncated-`eof` tool-call rejection & checkpoint-rollback recovery, DSML-keyword & syntax-delimiter-exempt anti-loop penalties & post-`</think>` tool-penalty re-injection, `+128`-tok 2-tier `spec_k = 0` `<think>` soft landing & loop-tail healing, `final_reasoning` + persistent Round-0/4-tier KV-prefix-preserving conversation compaction, ephemeral-notice checkpoint summaries, and preserved partial `<think>` on Stop) with in-place streaming DOM updates, unhijackable scrolling, collapsible tool-call groups, and a per-round **Reasoning & Tool Timeline** inspector that survive mobile screen locks and network switches without transcript error or raw-DSML poisoning.
  - **33-Language Tree-sitter Code Intel & Subagent Swarm**: Built-in `code_intel` (`explore`, `call_graph`, `ast`, `symbols`, `outline`, `refs`, `bridge_kernel`), telemetry-clamped `subagent` (`single`, `parallel`, `chain` with automatic `/v1/swarm/release`), and `ai-rig`-scoped silicon tools (`inspect_trajectories`, `search_rig_knowledge`, `inspect_hsaco`).
  - **MCP Servers, BM25 `tool_search`, MCP Resources & Pure-Rust `codemode`**: Native Rust `stdio` and Streamable `http` MCP client sharing `~/.pi/agent/mcp.json`, `~/.config/ai-rig/mcp.json`, and `<cwd>/.pi/mcp.json` directly with Pi. Supports `direct`, `deferred`, and `codemode` exposures (`mcp__<server>__<tool>`), dynamic deferred schema activation via **`tool_search`**, **`list_mcp_resources`** / **`list_mcp_resource_templates`** / **`read_mcp_resource`**, and **`codemode`** async ECMAScript batching executed in-process by pure-Rust `boa_engine` (`crates/airig-router/src/codemode.rs` — zero Node.js, zero V8/C++ bindings: `tools.*`, `ALL_TOOLS`, `searchTools()`, `api()`, `store()`/`load()`).
  - **Web, SPA-Aware Stealth Browser, Agent Skills & Custom Tools**: Zero-config **`web_search`** (concurrent fault-tolerant multi-query Exa AI reusing `~/.pi/web-search.json` / `EXA_API_KEY`, DuckDuckGo, SearXNG, Brave, Tavily), concurrent batch-budgeted SSRF-guarded **`web_fetch`**, stealth **`web_browse`** (non-headless Chromium under Xvfb with CDP control, SPA hydration wait, `wait_for_selector`, `evaluate`, Shadow-DOM/form-controls extraction, & concurrent-safe Snap profiles), **`skill`** (`SKILL.md` + bundled files from `<available_skills>` across `AIRIG_SKILLS_DIR`, `~/.agents/skills`, `~/.config/opencode/skills`, `~/.claude/skills`, `~/.pi/agent/skills`, and `<cwd>/.{agents,opencode,pi}/skills`), and declarative **`~/.config/ai-rig/tools.d/*.json`** HTTP/CLI custom tools shared automatically with Pi.
- **Passkey-Only Authentication (WebAuthn / FIDO2) & Native SSL/TLS**: Enable `auth_passkey_enabled = true` and `tls_listen = "0.0.0.0:8443"` in `config/nodes.toml` (or `--auth-passkey --tls-listen 0.0.0.0:8443`). Supports ES256/RS256/Ed25519 passkeys (Touch ID, Face ID, YubiKey, Windows Hello), `HttpOnly; SameSite=Lax; Secure` HMAC sessions, single-use bootstrap & 10-minute device invite codes (`airig-ctl auth invite`), auto-generated persistent Local Root CA (`/v1/tls/ca.crt`) or `tailscale cert` / `tailscale serve` HTTPS, and safe direct-loopback exemption for `pi` and `airig-ctl` (strictly rejecting proxy headers like `X-Forwarded-For` / `Tailscale-User-Login`).
- **Live Camera, Screen & Real-Time Voice Studio (`Live` / `Ctrl+Shift+L`)**: Stream front/rear camera video or share any desktop window while talking hands-free with `380 ms` pre-roll Voice Activity Detection, automatic barge-in interruption, perceptual `32×32` scene-change frame gating (preserving `99%` stateful KV cache reuse when the camera view is steady), dual-engine STT (**Pure-Rust `WhisperEngine`** via `/v1/audio/transcriptions` + Browser Web Speech API), sentence-pipelined real-time TTS (`/v1/audio/speech` + device voices), full-stage or floating Picture-in-Picture layout, turn-level WAV archival & 1-click **Replay** on chat messages, and a canonical `24 kHz` **Voice Profiles & Cloner Reference Lab** (`/v1/audio/voices*`, pluggable via `AIRIG_VOICE_CLONER_URL` / `AIRIG_VOICE_CLONER_CMD`).
- **Multimodal Files & Drag-and-Drop**: Attach, drag-and-drop, or `Ctrl+V` paste images (`PNG`, `JPEG`, `WebP`, `GIF`, `SVG`), PDFs (with per-file `hybrid` / `vision` / `text` mode & page-range selector), Office documents (`.docx`, `.pptx`, `.xlsx`, `.odt`, `.epub`), spreadsheets, and code files — plus a sidebar **Files Library** backed by `/v1/files`.
- **Live Model Hot-Swap, Parameter Tuning & Persistent History**: Switch models live, tune all sampling/thinking/grammar/`spec_k` parameters, and persist recent conversations locally under `/v1/conversations` with search, pin, rename, export/import, and sub-millisecond CoW branching (`/v1/swarm/fork`).

> [!IMPORTANT]
> **WebAuthn Requires HTTPS + Domain Name (or `localhost`):** Browsers disallow Passkeys on plain `http://<IP>` origins. Use `sudo tailscale serve --bg http://127.0.0.1:8091` for a trusted Let's Encrypt cert at `https://<host>.ts.net`, or enable native `tls_listen = "0.0.0.0:8443"` and install `/v1/tls/ca.crt` on your client devices.

---

## Coding Agents, Live Dashboard & Self-Tuning Loop

- **Pi Coding Agent Extension ([`pi-extension/`](pi-extension/README.md))**: Connects the [Pi](https://pi.dev) terminal coding agent to `ai-rig` and bridges coding/web/skill/custom/intel tools directly to the unified Rust `ToolRegistry` (`/v1/tools/execute` with zero-GPU `airig --tool-exec` offline fallback), alongside cache-friendly context management, streaming `<think>` and tool calls, instant model switching (`/airig-model`), live hardware status (`/airig-status`), and parallel sub-agent delegation.
- **Unified Silicon, 6-Lane Trajectory & Autopilot Dashboard (`/dashboard`) & Self-Improving Loop ([`docs/SELF_IMPROVING_LOOP.md`](docs/SELF_IMPROVING_LOOP.md))**: Consolidated directly into the Passkey-protected `airig` Studio PWA (`crates/airig-router/web/` + native in-process `crates/airig-autopilot` `/v1/control/*` control plane on `:8091`, zero Node.js daemons), visualizing GPU, PCIe, CPU, and NVMe timelines for every request — backed by saved trajectories with attached `100 ms` `SysfsSampler` hardware snapshots (`hw_samples` + `HardwareSummary`), true GPU GDDR6 `GB/s`/`SOL%`/`TFLOP/s`, and multi-engine rig concurrency (`airig bench --profile`) — plus a sandboxed nightly `mode = "engine_perf"` worktree loop (with `AIRIG_*` production env parity, `N = 3` gates, and SHA-256 `last_known_good` auto-rollback) and daily `05:35` `SKILL.md` consolidation (`mode = "knowledge_only"` also available for zero-downtime-only schedules).

---

## Documentation

### Documentation Guides
| Document | What It Covers |
| :--- | :--- |
| **[DESIGN.md](DESIGN.md)** | Deep-dive architecture, exact VRAM/RAM budgets, kernel design, and internal subsystem names |
| **[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)** | Step-by-step lifecycle of a request from startup and prompt prefill to speculative decoding |
| **[docs/API_AND_CLI.md](docs/API_AND_CLI.md)** | Full HTTP endpoint reference and unified `airig` single-binary CLI (`serve`, `ctl`/`bench`/`forge`, `autopilot`, `code-intel`, `dsv41-quant`) |
| **[docs/MULTIMODAL.md](docs/MULTIMODAL.md)** | How zero-permanent-VRAM vision (`mmproj`) and pure-Rust PDF/Office extraction work |
| **[docs/OPERATIONS_AND_TUNING.md](docs/OPERATIONS_AND_TUNING.md)** | Linux kernel/GPU tuning, `config/nodes.toml` setup, SSD caches, and GPU profiling |
| **[docs/SELF_IMPROVING_LOOP.md](docs/SELF_IMPROVING_LOOP.md)** | Hardware timeline profiler, unified `/dashboard` Studio view, and sandboxed nightly self-tuning |
| **[FEATURE_CHECKLIST.md](FEATURE_CHECKLIST.md)** | Complete checklist of verified features vs. planned roadmap items |
| **[AGENTS.md](AGENTS.md)** | Contributor build commands, silicon invariants, and non-regression performance gates |

### Repository Map
| Directory | Purpose |
| :--- | :--- |
| `bins/airig/` | Single unified pure-Rust binary (`airig serve`, `status`/`bench`/`forge`, `autopilot`, `code-intel`, `inspect-hsaco`, `search-knowledge`, `browser-probe`, `dsv41-quant`, `gguf-quant`, plus `argv[0]` multi-call compatibility) |
| `crates/airig-gguf/` | Memory-mapped GGUF v3 loader, streaming shard writer, `.safetensors` LoRA loader, and fast BPE tokenizers |
| `crates/airig-media/` | Pure-Rust image, SVG, PDF, Office/spreadsheet, WAV/resampler, and zero-VRAM `WhisperSpec` STT decoders |
| `crates/airig-hip/` | AMD RDNA 4 (`gfx1201`) HIP runtime bindings and custom GPU compute kernels |
| `crates/airig-cpu/` | AMD Zen 4 AVX-512 CPU vector kernels, thread pinning, and lookup caches |
| `crates/airig-scheduler/` | Paged GPU context memory, Copy-on-Write session forks, and persistent SSD prompt cache |
| `crates/airig-grammar/` | Fast JSON-schema to byte-mask compiler for guaranteed valid JSON outputs |
| `crates/airig-models/` | Model execution engines (`DeepSeek-V4.1`, `Qwen4` / `Qwen3.8`, `GLM-5.3`, and streamed vision) |
| `crates/airig-router/` | Request scheduler, batch coalescing, streaming tool parsers, pure-Rust `boa_engine` `codemode`, `/v1/files` upload store, and unified Chat + Silicon/Trajectory/Autopilot Studio PWA |
| `crates/airig-intel/` | Native Rust Tree-sitter AST & static Call-Graph `code-intel` + MCP stdio server, `gfx1201` HSACO ELF/ISA inspector, and rig knowledge search |
| `crates/airig-autopilot/` | Native in-process `:8091/v1/control/*` control plane, 3-phase sandboxed nightly self-improving loop, and advisory Model Scout |
| `crates/airig-trace/` | Low-overhead 6-lane GPU/PCIe/CPU/NVMe profiler, GPU GDDR6 `SOL%`/`TFLOP/s` & multi-engine concurrency analyzer, and `100 ms` `SysfsSampler` hardware telemetry |
| `crates/airig-forge/` | Hardware-aware weight calibration, 18-task 6-pillar quality verifier, and MoE surgery tools |
| `scripts/` & `sys/` | Model fetch/cloud-distillation scripts (`scripts/colab/`) and Linux host tuning (`sys/`) |

---

## License

Licensed under the [MIT License](LICENSE).
