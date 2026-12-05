# ai-rig

**Pure-Rust + raw AMD RDNA4 (`gfx1201`) HIP/WMMA + Zen 4 AVX-512 hybrid MoE LLM inference engine and sub-millisecond CoW multi-agent swarm gateway.**

`ai-rig` natively runs two frontier sparse hybrid MoE architectures directly from read-only GGUF shards on a single **32 GiB RDNA4 GPU** + **64 GiB DDR5 host** + **PCIe 4.0 NVMe**, with **zero `llama.cpp`**, **zero external C++ inference wrappers**, and **zero Python in the inference hot path**:

- **`qwen4exp` (`Qwen3.8-Flash-Next`, ~84 GB, 512 experts/layer, 48 layers)**: **`72.6 tok/s` solo** (`65.8 tok/s` at `6.7K` tool-schema context), **`114.0 agg tok/s` across 4 concurrent agents**, **`1,443–1,475 tok/s` prefill**, **`131,072`-token paged FP8 KV context**, **`426 µs` Copy-on-Write session forks**, and **`~46 ms` persistent NVMe `.airs` session/prefix restore**.
- **`glm5-next` (`GLM-5.3-Flash` / `Huihui-GLM-5.3-Flash-abliterated`, ~89 GiB repacked IQ2, 320B total / 18B active, 288 experts/layer, 45 trunk + MTP layers)**: **`9.52 tok/s` solo MTP decode**, **`86.8 tok/s` >2K prefill**, **`9.76 agg tok/s` across 4 concurrent agents** (`87.7–95.3%` MTP draft acceptance), **`131,072`-token paged FP8 MLA KV + Lightning Indexer `KPool`**, and **`408 µs` avg CoW forks** (`117 µs` scheduler unit baseline).

---

## Architecture at a Glance

```mermaid
flowchart LR
    Client["OpenAI / Anthropic Clients & Pi Swarm"] --> Router["airig-router (Tokio HTTP/SSE, 5ms Batch Coalescing, SchemaDfa)"]
    Router --> Pool["SwarmStatePool (131K Paged FP8 KV + 426us CoW Forks + NVMe .airs Swap)"]
    Pool --> GPU["AMD RDNA4 gfx1201 (Wave32 BF16 WMMA, GQA-8/12 Split-KV FP8 FA, GPU Top-K, MTP spec_k=4)"]
    Pool --> CPU["7-Core Zen 4 AVX-512 (VNNI/VBMI Cold MoE, 16-Slot ColdMoeGpu DMA Ring, Seqlock PLE)"]
    Pool <--> NVMe["PCIe 4.0 NVMe (~/.cache/ai-rig/sessions/*.airs)"]
    GGUF["Read-Only GGUF v3 Shards (Deduplicated Page Cache)"] --> GPU
    GGUF --> CPU
```

---

## Verified Performance

Measured live against `./target/release/airig-serve` (`127.0.0.1:8091`) via `./target/release/airig-ctl bench` on **1× AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB)** + **AMD Ryzen 7 7700 (8C/16T AVX-512, 64 GiB DDR5-6000)** serving 2-shard `Qwen3.8-Flash-Next` (`IQ3_S`, `~84 GB` total across Shard 1 + Shard 2 PLE) + `mtp-q2_0.gguf` (`947 MiB`):

| Workload / Metric | Measured Result | Implementation Notes |
| :--- | :--- | :--- |
| **Warm Load & VRAM Layout** | **`3.46 s`** warm (`28.4 s` cold NVMe); **`48/48` GPU MoE layers** (`11,628 / 24,576` experts at `131K` KV), **`524 MiB` free** | `32,624 MiB` total VRAM; `8,192` FP8 KV pages (`131K` tok), `5` GDN slots |
| **Long Prefill (`~1.9K` single-chunk)** | **`1,443.2–1,475.1 tok/s`** (`1,862` tok in `1,262–1,290 ms`) | `gfx1201` WMMA + hardware `v_cvt_f32_fp8` + 16-slot `ColdMoeGpu` |
| **Long Prefill (`~5.3K` multi-chunk)** | **`1,316.4–1,345.7 tok/s`** (`5,266` tok in `3,913–4,000 ms`) | Chunked at `max_chunk_tokens = 2048` |
| **Solo MTP Decode (`256` tok, short)** | **`72.61 tok/s`** (`temp=0.2`) / **`67.96 tok/s`** (`temp=0.0` `bench`) | GPU 2-stage `topk_logits` (`< 1 KB` D2H) + fused MTP head norm |
| **Agent Turn Decode (`6.7K` prefix, `256` tok)** | **`65.76 tok/s`** (`temp=0.2`) / **`66.30 tok/s`** (`temp=0.0`) | GQA-12 Split-KV FP8 Flash-Decoding + speculative rejection sampling |
| **Cold-Restart `6.7K` `__syscache__` TTFT** | **`398.1 ms`** end-to-end (`46.4 ms` `.airs` load vs `~5,100 ms` cold prefill) | Persistent NVMe `.airs` KV + GDN/Conv1d/PLE snapshot (`12.8×` faster) |
| **Copy-on-Write Swarm Fork (`4×` workers)** | **`426.5 µs` avg** (`[406, 436, 434, 430] µs`) | Refcounted FP8 KV pages + GPU GDN/Conv1d/PLE slot clone |
| **4-Agent Concurrent Swarm (`128` tok/worker)** | **`114.01 agg tok/s`** end-to-end (`512` tok in `4,491.0 ms`) | `5 ms` coalescing + batched prefill + batched `spec_k=1` MTP |
| **Constrained JSON Grammar (`SchemaDfa`)** | Valid `compact_v1` JSON in `33` tok (**`22.6 µs`** cached mask) | Byte-level DFA logit bitmasking |
| **Streaming & Session Cleanup** | Live incremental UTF-8 SSE; `release --all` → `0` sessions / `0` pages | Zero leaked KV/GDN state; user `.airs` pruned, `__syscache__` retained |

### `glm5-next` (`GLM-5.3-Flash` Abliterated, 320B / 18B Active, Repacked `IQ2_XXS` + `IQ2_S`)
Measured live against `./target/release/airig-serve --shard ...` (`127.0.0.1:8091`) serving repacked 2-shard `GLM-5.3-Flash-abliterated` (`~89 GiB` total: `IQ2_XXS` gate+up, `IQ2_S` down) + integrated `blk.45` MTP (`spec_k=4`):

| Workload / Metric | Measured Result | Implementation Notes |
| :--- | :--- | :--- |
| **VRAM Layout (`8,192` KV pages)** | **`42/42` GPU MoE layers** (`3,033 / 12,096` experts, `20,721 MiB`), **`MTP` `2,102 MiB`**, **`558 MiB` free** | `131,072`-tok paged FP8 MLA (`kv_lora_rank=512`) + `KPool` indexer + `5` KDA slots |
| **`>2K` Single-Shot Prefill + Decode** | **`86.8 tok/s` prefill** (`2,390` tok in `27.54 s`); **`9.52 tok/s` decode** (`66/93` MTP accept) | Cold CPU MoE streams over DDR5-6000 + `ColdMoeGpu` PCIe ring |
| **4-Agent CoW Swarm (`128` tok/worker)** | **`408.0 µs` avg fork** (`1,613/1,613` cached tok), **`9.76 agg tok/s`**, **`87.7–95.3%` MTP accept** | Ring-buffered `GlmMtpEngine` + `MlaSwarmStatePool` (`AIRS` v2 NVMe swap) |

---

## Why Custom Kernels Instead of `llama.cpp`?

1. **Native RDNA4 Wave32 BF16 WMMA ([`gfx1201_ops.hip`](crates/airig-hip/kernels/gfx1201_ops.hip))**: Calls `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12` directly with Wave32 shuffles and `<= 16 KB` XOR-swizzled LDS tiles — unpacking `IQ3_S`, `IQ2_S`, `IQ3_XXS`, `IQ4_NL`, `IQ4_XS`, and `Q2_0` on the fly in registers/LDS without hipified CUDA abstractions or global VRAM dequantization.
2. **Per-Expert Dynamic VRAM Paging vs Whole-Layer `-ot` Splits**: Instead of offloading entire MoE layers to DDR5, `ai-rig` packs `11,500+` individual hot `(layer, expert)` slots across **all `48/48` layers** using calibrated `AREX` frequency/byte ranking, then promotes recurring session experts via zero-sync `staging` DMA slices with a 2-bit Clock sweep (`91–97%` live GPU MoE hit rate).
3. **`DKQ = 256` GQA-8/12 Split-KV FP8 Flash-Decoding & Hardware `v_cvt_f32_fp8`**: Cooperatively loads each 16-token FP8 E4M3 KV page **once** into `8 KB` LDS across all `8` or `12` query heads sharing a KV head (`12×` fewer global VRAM reads on `Qwen3.8-Flash-Next`), decodes E4M3 bytes via single-cycle RDNA4 `__builtin_amdgcn_cvt_f32_fp8` SDWA instructions, and scales split count adaptively (`128 / groups`) to saturate `64` CUs in a single wave.
4. **2-Stage GPU `topk_logits` + Speculative Rejection Sampling**: Extracts exact sorted top-`K` (`K <= 64`) `(id, logit)` pairs across the `248,320`-token vocabulary directly on GPU (`< 1 KB` PCIe D2H instead of `5.0 MB` full-logit D2H + `1.24M`-float CPU scan), pairing top-1 fast acceptance with exact residual rejection sampling at `temperature > 0`.
5. **Lock-Free GPU + 7-Core Zen 4 AVX-512 VNNI/VBMI Overlap & Page-Cache Deduplication**: Fuses 512-expert top-k softmax, slot lookup, prefix-sum bucketing, and D2H miss packing into one Wave32 kernel (`moe_topk_buckets_pack_f32`), overlaps GPU resident experts against 7 pinned physical CPU cores (`~73 µs` per cold miss), releases duplicate host page-cache folios (`MADV_DONTNEED` + `POSIX_FADV_DONTNEED`) for VRAM-resident dense/MTP weights, and serves Shard 2 PLE through a 1M-slot zero-write seqlock + `POSIX_FADV_RANDOM` `pread64` (`6.0 µs` warm gather).
6. **Sub-Millisecond Hybrid CoW Forking & Persistent NVMe `.airs` Session Swap ([`radix_kv.rs`](crates/airig-scheduler/src/radix_kv.rs), [`mla_kv.rs`](crates/airig-scheduler/src/mla_kv.rs))**: Forks *both* paged FP8 KV (GQA or MLA + `KPool` Lightning Indexer) and recurrent GDN / KDA / Conv1d / PLE GPU state in `~408–426 µs`, while atomically spilling and restoring `__syscache__` system prefixes and LRU-evicted sessions to `${AIRIG_CACHE_DIR:-~/.cache/ai-rig}/sessions/*.airs` on PCIe 4.0 NVMe (`~46 ms` load).
7. **`glm5-next` Architecture Support ([`glm5next.rs`](crates/airig-models/src/glm5next.rs), [`glm_chat.rs`](crates/airig-router/src/glm_chat.rs))**: Auto-dispatches on GGUF `general.architecture = "glm5-next"` via `EngineBackend`, adding Sinkhorn-20 mHC mixing, BF16 Kimi Delta Attention (KDA), NoPE FP8 MLA with causal `KPool` indexer sparse attention, clamped SwiGLU + sigmoid top-k bias MoE routing, GLM-5 effort/thinking chat templating + XML `<tool_call>` parsing, and an offline `airig-ctl repack-glm5` shard converter.

### Hardware Target & Honest Scope
- **Targeted hardware**: Linux with AMD **RDNA4 (`gfx1201`: Radeon AI PRO R9700 32 GiB, RX 9070 / RX 9070 XT 16 GiB)** running ROCm `7.x` + x86_64 CPU with AVX-512 (or AVX2 fallback).
- **Intentional trade-off**: `ai-rig` is vertically specialized for `qwen4exp` and `glm5-next` on `gfx1201` rather than being a universal runtime. Note that `Qwen3.8-Flash-Next` fits nearly half its experts inside 32 GiB VRAM (`~72.6 tok/s`), whereas the much larger `320B / 18B active` `GLM-5.3-Flash` (`25.1%` experts in VRAM) is host DDR5 memory-bandwidth bound at `~9.5–10 tok/s`. If you need broad architecture coverage, CUDA/Metal/Vulkan portability, or vision `mmproj`, use [`llama.cpp`](https://github.com/ggml-org/llama.cpp) or [`mistral.rs`](https://github.com/EricLBuehler/mistral.rs).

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
`airig-serve` auto-detects `qwen4exp` vs `glm5-next` from `general.architecture` in the first loaded GGUF shard (`discover_model_shards` prefers `qwen4exp` when both exist in the default model directory, or pass `--shard` explicitly):
```bash
LD_LIBRARY_PATH="${ROCM_PATH:-/opt/rocm}/lib:${LD_LIBRARY_PATH:-}" \
  ./target/release/airig-serve --kv-pages 8192 --recr-slots 5
```
For `GLM-5.3-Flash` GGUFs whose routed `IQ2_XXS` `ffn_down_exps` tensors need `IQ2_S` / `Q2_0` repacking into 45 GiB shards, run the streaming repacker first and launch with `--shard`:
```bash
./target/release/airig-ctl repack-glm5 --in-dir /path/to/raw-glm5 --out-dir /path/to/repacked-glm5 --overwrite
LD_LIBRARY_PATH="${ROCM_PATH:-/opt/rocm}/lib:${LD_LIBRARY_PATH:-}" \
  ./target/release/airig-serve --shard /path/to/repacked-glm5/GLM-5.3-Flash-repacked-00001-of-00002.gguf \
  --shard /path/to/repacked-glm5/GLM-5.3-Flash-repacked-00002-of-00002.gguf --kv-pages 8192 --recr-slots 5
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
│   ├── airig-serve/             # Main inference + OpenAI/Anthropic swarm gateway daemon (:8091)
│   └── airig-ctl/               # Zero-dependency CLI client, 5-phase benchmark & `repack-glm5` converter
├── crates/
│   ├── airig-gguf/              # Zero-copy mmap GGUF v3 loader (`qwen4exp` + `glm5next` metadata), BPE & `glm4` pretokenizer
│   ├── airig-cpu/               # Zen 4 AVX-512 VNNI/FMA quant dot kernels (`IQ2_XXS`..`F32`), PinnedPool, PLE gather, AREX ranks
│   ├── airig-hip/               # Raw libamdhip64 FFI + hipcc gfx1201 HSACO kernels (WMMA, GDN, KDA, FP8 FA/MLA, Sinkhorn mHC)
│   ├── airig-grammar/           # Byte-level JSON Schema -> DFA compiler & cached vocab logit bitmask
│   ├── airig-scheduler/         # CoW Radix FP8 KV (`radix_kv.rs`) & MLA/KDA/KPool (`mla_kv.rs`) + `.airs` v1/v2 NVMe swap
│   ├── airig-models/            # `EngineBackend`, `Qwen4ExpEngine` + `MtpDraftEngine`, `Glm5NextEngine` + `GlmMtpEngine`
│   └── airig-router/            # Dedicated engine worker, continuous batching, Qwen/GLM chat templates & parsers, Colab breaker
├── config/
│   ├── nodes.toml               # Gateway & optional multi-node mesh configuration
│   ├── expert_rank_qwen4exp.bin # Calibrated 48-layer Qwen AREX hot-expert rank table
│   └── expert_rank_glm5next.bin # Calibrated 42-layer GLM-5-Next AREX hot-expert rank table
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
