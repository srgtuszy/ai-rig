# AI-Rig Architecture & System Design (`DESIGN.md`)

AI-Rig is a vertically integrated Rust + AMD RDNA4 (`gfx1201`) HIP + Zen 4 AVX-512 inference runtime and continuous-batch multi-agent swarm gateway. It is engineered around a single core problem: running an **84 GB sparse hybrid MoE/GDN flagship model** (`Qwen3.8-Flash-Next`, `IQ3_S`) on a **32 GiB VRAM GPU** (`AMD Radeon AI PRO R9700`) + **64 GiB DDR5-6000 CPU** (`AMD Ryzen 7 7700`) at frontier-class solo and concurrent multi-agent speeds.

---

## 1. High-Level System Architecture

```mermaid
flowchart TD
    Clients["Agent Clients / OpenAI / Anthropic / airig-ctl"]

    subgraph Gateway["crates/airig-router (Tokio Multi-Thread HTTP/1.1 + SSE on :8091)"]
        HTTP["Async HTTP + SSE Handlers\n/v1/chat/completions · /v1/messages\n/v1/swarm/fork · /v1/swarm/release"]
        Telem["Lock-Free Read Telemetry\n/v1/status · /health · /metrics\n(Arc<RwLock<TelemetrySnapshot>>)"]
        Colab["ColabCircuitBreaker\nDaily Compute Unit Budget + Tailscale Forward"]
    end

    subgraph Worker["Dedicated OS Thread: airig-engine-worker (HIP-Bound Once)"]
        Sched["Continuous Batch Loop (MAX_ACTIVE_SLOTS = 4)\n5 ms Coalesce · admit_chat_batch · Adaptive spec_k · LRU/Ephemeral Evict"]
    end

    subgraph Engine["crates/airig-models (Qwen4ExpEngine)"]
        Trunk["48-Layer Hybrid Trunk\n(forward_trunk_single / forward_trunk_multi)\n36 GDN Recurrent + 12 Full GQA DKQ=256 + PLE + mHC"]
        MoE["3-Regime Hybrid MoE Dispatcher\nRegime A (<=16) · Regime B (17..64) · Regime C (>64 ColdMoeGpu)"]
        MTP["MtpDraftEngine (947 MiB Q2_0 + 40.5K Draft Head)\ndraft_tokens · draft_step0_batch · process_accepted"]
    end

    subgraph Core["Low-Level Crates"]
        Pool["airig-scheduler\nSwarmStatePool: CoW Paged FP8 KV + 5 GDN/Conv1d/PLE Slots + 4 SpecSnaps"]
        Gram["airig-grammar\nSchemaDfa Byte-Level Logit Bitmask + compact_v1"]
        HIP["airig-hip\nlibamdhip64 FFI + gfx1201_ops.hsaco (WMMA, GDN, FP8 FA, Bucketed MoE)"]
        CPU["airig-cpu\nZen 4 AVX-512 VNNI/FMA (Cores 1-7) + SMT Packer (CPUs 14-15) + PLE Gather"]
        GGUF["airig-gguf\nZero-Copy Multi-Shard mmap GGUF v3 (19 Quants) + BPE Tokenizer"]
    end

    Clients --> HTTP
    Clients --> Telem
    HTTP -->|"mpsc::Sender<EngineCmd>"| Sched
    HTTP -.->|"Optional Burst Role"| Colab
    Sched -->|"Refresh"| Telem
    Sched --> Trunk
    Sched --> MTP
    Trunk --> MoE
    Trunk --> Pool
    MTP --> Pool
    Sched --> Gram
    Trunk --> HIP
    MoE --> HIP
    MoE --> CPU
    Engine --> GGUF
```

---

## 2. Target Model Anatomy (`qwen4exp`) & VRAM Budget

### 2.1 `Qwen3.8-Flash-Next` (`qwen4exp`) Structure
Parsed directly from GGUF v3 metadata (`crates/airig-gguf/src/qwen4exp.rs`):
- **2-Shard Read-Only Layout**:
  - Shard 1 (`~55.1 GB`): Token embeddings, 48 transformer blocks (mHC projections, 36 recurrent GDN layers, 12 full GQA `DKQ=256` attention layers, 512 routed MoE experts/layer across mixed `IQ2_S`/`Q2_0`/`IQ3_XXS`/`IQ3_S`/`IQ4_NL` quants, shared experts), and output head.
  - Shard 2 (`~28.8 GB`): Per-Layer Embedding (PLE) 3-gram lookup tables (`mmap`ped zero-copy on host, gathered on CPU via `PleGatherer` and copied to GPU per step).
  - MTP sidecar (`mtp-q2_0.gguf`): 1-layer Multi-Token Prediction draft model with 512 `Q2_0` GPU-resident experts (`ffn_gate_up_exps` merged stride) and a compact `40.5K` English/code output head (`draft_output` + `draft_map_ids`).
- **48 Hybrid Layers**:
  - **Multi-Hyper-Connection (`mHC`)**: `hc_count = 4` residual streams (`res_hc` of shape `[nt, 4, n_embd]`) mixed before attention/GDN and before MoE via low-rank `hc_down` / `hc_up` / `hc_inject` + `hc_post_combine_rmsnorm`.
  - **36 Recurrent Gated DeltaNet (GDN) Layers**: `qkv` + `gate` + `ssm_ab` projections → causal `ssm_conv1d_silu` → `gdn_step_with_snap_strided` updating per-session GPU `gdn_states` and `conv_states` → `norm_gated_sigmoid` → `ssm_out`.
  - **12 Full Attention Layers (`DKQ = 256`)**: `q` + `kv` projections → fused `qkv_prep_rope_kv_fp8_strided` (Q/K RMSNorm + IMRoPE + FP8 E4M3 quantized paged KV append) → `attn_dkq256_fp8` (wave32 decode / WMMA FlashAttention prefill) → `mul_sigmoid_gate` → `output`.
  - **Per-Layer Embeddings (PLE)**: On configured `ple_layers`, 3-gram hashed indices (`compute_ple_indices`) gather rows from Shard 2 on CPU, upload to GPU, gate against `res_hc`, and apply `ple_dilated_conv_silu_add_with_snap` using per-session `ple_state`.

### 2.2 Live 32 GiB R9700 VRAM Partition (`EngineConfig::default()`)
Observed during startup (`3.46 s` load time):

| Allocation Pool | Size (MiB) | Contents |
| :--- | ---: | :--- |
| **Dense Weights** | `4,502` | `tok_embd`, `output`, `output_hc_*`, all 48 layers' mHC, GDN/Attn projections, shared experts, routers, PLE projections (`MADV_DONTNEED` deduplicated from host RAM) |
| **GPU MoE Expert Cache** | `22,285` | **`11,628 / 24,576` routed experts (`47.3%`) across all `48 / 48` layers** at `8,192` KV pages (`12,385` at `544` KV pages), selected by calibrated `AREX` frequency/byte rank |
| **Paged KV + Recurrent + Spec Snaps** | `2,703` | `8,192` FP8 KV pages (`131,072` tokens × 12 attn + 1 MTP layer), `5` recurrent slots (`leader + 4 workers`, `~108 MiB` each), `4` `SpecSnapBuffers` |
| **MTP Draft Engine** | `947` | Full 1-layer MTP weights (all 512 Q2_0 experts on GPU, host page cache dropped via `advise_dontneed_all`), compact `49.1K` `draft_output`, `MtpScratch` |
| **Scratch, ColdMoE & Runtime Overhead** | `1,663` | `ScratchBuffers` (`max_chunk_tokens=2048`), `ColdMoeGpu`, compact `3 MiB` `FlashDecodeWorkspace`, `256 KiB` `TopkLogitsWorkspace`, ROCm/HIP context |
| **Free Safety Headroom** | `524` | Preserved via `vram_safety_margin_mb = 680` during expert fill (`>= 512 MiB` verified) |
| **Total R9700 VRAM** | **`32,624`** | |

Host DDR5 (`64 GiB`) working set is simultaneously deduplicated: `GpuTensor::upload_staged` and `MtpDraftEngine::load` invoke `MADV_DONTNEED` + `POSIX_FADV_DONTNEED` on inward-4KiB-aligned ranges (`~5.4 GiB` permanently freed), while `PleGatherer` uses a 1M-slot zero-write seqlock (`6.0 µs` warm hit, inline fast path for `nt == 1`) backed by `POSIX_FADV_RANDOM` `pread64` reads on Shard 2 (eliminating Linux's default `128 KiB` VFS readahead amplification so cold Shard 1 MoE experts and active Shard 2 PLE pages coexist without eviction).

---

## 3. Three-Regime Hybrid MoE Execution (`qwen4exp.rs`)

Because `12,385` of `24,576` experts reside in VRAM (`~90–91%` token-routing hit rate during coding), the remaining `~9–10%` misses reside in zero-copy host `mmap` memory (`CpuMoeRef`). AI-Rig selects one of three execution regimes per layer based on active token count `nt`:

### Regime A — Decode & Small Batches (`nt <= 16`, `CPU_MOE_MAX_T = 64`)
1. Fused kernel `moe_topk_buckets_pack` computes top-k routing, builds GPU resident buckets, and packs `miss_count`, `top_idx`, and `top_wts` directly into pinned host buffer `h_moe_xfer` (`1` tiny D2H write).
2. `d2h_ev.record(stream)` marks the routing completion point, and GPU immediately launches `moe_gate_up_bucketed` → `moe_down_bucketed_write` → `moe_reduce_topk` → `run_shared_expert` asynchronously.
3. While the GPU executes resident experts + shared expert, CPU waits on `d2h_ev.synchronize()`, reads `h_cur` (copied asynchronously during `run_hc_mix_opt_host_cur`) and `h_moe_xfer`, and evaluates all missed experts in parallel across **7 pinned physical Zen 4 cores (`Cores 1..=7`)** via AVX-512 VNNI/FMA (`moe_ffn_cpu_missed_ext`).
4. If `n_eval > 0`, `k.add` merges the pinned `h_cpu_moe[il & 1]` result directly into GPU `scratch.moe_out` over PCIe. Recurring session cold misses (`hits >= 4`, capped at `2` promotions/step) are asynchronously promoted into Clock-selected GPU slots (`page_missed_experts_cursor`) without thrashing transient 2-hit misses.

### Regime B — Medium Prefill (`17 <= nt <= 64`)
- Copies `top_idx` to host and runs **idempotent domain-expert promotion**: cold experts hit `miss_freq >= 2` times are promoted into LRU/clock-evicted GPU resident slots (`page_missed_experts`) before running bucketed GPU MoE + 7-core CPU tail.

### Regime C — Large Prefill (`nt > 64`, up to `max_chunk_tokens = 2048`)
- For `nt <= 256` (e.g., coalesced 4-worker turn prefills or medium prompts), promotes up to `24` hot cold experts (`miss_freq >= 2`) upfront into resident GPU slots.
- Resident GPU experts execute on `gfx1201` **`64×64` WMMA BF16/quantized MoE kernels** (`moe_wmma_gate_up_q_impl` and `moe_wmma_down_q_impl` with static LDS capped at `16,384 B` for 4 WG/WGP occupancy).
- Missed experts split dynamically between **16-slot `ColdMoeGpu` PCIe streaming** and **CPU sparse AVX-512**:
  - When `missed.len() > 36`, low-frequency cold misses (`mf <= 5`, capped at `cpu_exp_cnt < 96` and `cpu_pair_sum <= 190`) run on **physical Cores `1..=7`** (`moe_ffn_cpu_sparse_compact_with_host`), while **Core 0 + SMT siblings CPUs `14, 15`** (`ColdMoeGpu::packer_pool`) pack the remaining high-frequency cold experts into pinned staging buffers and stream them over an asynchronous `h2d_stream` into 16 double-buffered VRAM slots (aliasing idle `gdn_snaps`, `conv_out`, `attn_out`, `xn`, and `hc_gate` regions during prefill) for GPU WMMA execution.
  - `scatter_add_rows` merges the sparse CPU results into `moe_out` after `host_fn` finishes, keeping PCIe DMA, GPU WMMA, and 7-core Zen 4 AVX-512 overlapped simultaneously.

---

## 4. RDNA4 (`gfx1201`) HIP Kernel Design (`crates/airig-hip`)

`crates/airig-hip/kernels/gfx1201_ops.hip` (~6,450 lines) is compiled directly to `gfx1201` HSACO by `hipcc --genco` and loaded via raw `libamdhip64` FFI (`ffi.rs` / `runtime.rs`):

- **13-Quant Unified GEMM & WMMA**: Native on-the-fly dequantization in registers/LDS for `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ1_S`, `IQ4_NL`, `IQ3_S`, `IQ2_S`, `IQ4_XS`, and `Q2_0` (type `42`). Uses RDNA4 `WMMA` (`32×32`, `64×64`, 2-tile `BN=128`) for dense GEMM (`n_rows >= 1`) and bucketed MoE.
- **Fused Norm & mHC Kernels**: Register-cached `rmsnorm_f32_grouped` (`reg_x[12]`), contiguous scalar `hc_post_combine_rmsnorm_f32` (`reg_v[12]`), fused `hc_down_silu_inject_bf16`, `hc_up_pregated_mt`, and fused `shexp_gate_up_glu_mt`.
- **Recurrent GDN + Snapshot Kernels**: `ssm_conv1d_silu_with_snap`, `gdn_step_with_snap_strided`, `ple_dilated_conv_silu_add_with_snap`, and `norm_gated_sigmoid_f32` (`reg_x[4]` cache) — saving exact recurrent state snapshots at every speculative verify position for zero-drift rollback.
- **Paged FP8 E4M3 FlashAttention (`DKQ = 256`, GQA-8/12)**: `qkv_prep_rope_kv_fp8_strided` writes per-head-scaled FP8 K/V pages directly into `LayerKvGpu`. Decode uses `attn_gqa_flash_decode_split_fp8_gfx12` (`__launch_bounds__(384, 2)` for both GQA-8 and `Qwen3.8-Flash-Next`'s GQA-12 `24 Q / 2 KV` layout) with adaptive split sizing (`max_useful_splits = 128 / groups`, `3 MiB` `FlashDecodeWorkspace`), while prefill (`nt >= 16`) uses `attn_prefill_gqa_wmma_fp8_gfx12`. Both decode FP8 E4M3 bytes via single-cycle RDNA4 hardware `__builtin_amdgcn_cvt_f32_fp8(u32, byte_sel)` SDWA instructions (intentionally avoiding `cvt_pk_f32_fp8` due to ROCm LLVM `SWDEV-532959`).
- **Speculative Argmax & 2-Stage GPU Top-K (`topk_logits`)**: `argmax_mapped_prob_f32` computes top token ID + softmax probability over the compact MTP vocab in one GPU kernel, while 2-stage `topk_logits_stage{1,2}_f32` (`32 × 256` blocks -> `1 × 256` merge) extracts exact sorted top-`K` (`K <= 64`) `(id, logit)` pairs from the `248,320`-token target head on GPU (`< 1 KB` PCIe D2H instead of `5.0 MB` full-logit D2H).

---

## 5. Compact-Vocab MTP Speculative Decoding & Rollback (`crates/airig-models/src/mtp.rs`)

- **Compact Draft Head**: At load time, `MtpDraftEngine::load` filters the `151,936`-token LM head down to the `~40.5K` English/ASCII/code token subset (`draft_output` + `draft_map_ids`), cutting draft head bandwidth and VRAM by `~3.7×` while falling back to the full target LM head whenever a `CompiledGrammar` is active.
- **Single-Pass Prefill Scratch Reuse**: During long prefills (`tokens.len() > mtp_eng.max_t()`), `MtpDraftEngine::process_accepted` borrows idle trunk scratch via `MtpKvWorkBufs` (using `kv_only = true` to skip Q-head blocks, `nh = 0`), running `1,866`-token MTP KV sync in 1 GPU pass instead of 30+ serial chunks.
- **Batched `spec_k = 1` Drafting (`draft_step0_batch`)**: When `2..=8` concurrent swarm workers step together with `k_budget == 1` and no grammar (e.g., 4-agent swarm), `step_swarm_batch` invokes `draft_step0_batch` once across all workers — reading the `947 MiB` MTP layer weights once and calling `stream.synchronize()` once instead of `B` times.
- **4-Gram Suffix Extension & Speculative Sampling**: After MTP drafting (when `grammar.is_none()` and greedy, or `dvec.is_empty()` at `temperature <= 0.25`), `step_swarm_batch` scans the last `2,048` session tokens for exact 4-gram matches. For `temperature > 0` (`top_k <= 64`, no grammar), `sample_or_verify_topk` combines Medusa top-1 fast acceptance (`d == ids[0]`) with exact speculative rejection sampling (`u < p(d)`, residual `p'(x != d) = p(x) / (1 - p(d))` after nucleus `top_p` renormalization), while `MtpDraftEngine::forward_post_attn` fuses `hc_post_combine_rmsnorm` directly into the head mixer.
- **Exact Rollback**: Target trunk verifies `[anchor_tok, d_0..d_{k-1}]` in one forward pass while saving GDN, Conv1d, and PLE snapshots into `SpecSnapBuffers` (`max_snaps = 4`). On mismatch after `a` accepted drafts (`drop_cnt = k_len - a > 0`), `state_pool.rollback_tail` truncates KV pages and D2D copies restore exact `gdn_states`, `conv_states`, and `ple_state` from `snap_idx = so + a` — guaranteeing bit-for-bit greedy parity with `spec_k = 0`.

---

## 6. CoW Radix Paged KV + Recurrent State Pool (`crates/airig-scheduler/src/radix_kv.rs`)

`SwarmStatePool` manages:
- **Paged FP8 E4M3 KV Cache (`kv_layers` + `mtp_kv_layer`)**: `8,192` physical pages × `16` tokens/page (`131,072` tokens) with reference counting (`page_refcounts`, `mtp_page_refcounts`).
- **Recurrent Slots (`recr_slots`, default `5`)**: Each active session owns a GPU `RecurrentSlot` holding 36 layers of `gdn_states`, `conv_states`, `ple_state`, and `mtp_pending_h`.
- **Sub-Millisecond Copy-on-Write Fork (`fork_session`)**:
  1. Clones `parent.kv_pages` and `parent.mtp_kv_pages` page-ID vectors and increments their `page_refcounts` (**zero KV data copied**).
  2. Allocates a free `RecurrentSlot` and executes asynchronous GPU D2D copies of `gdn_states`, `conv_states`, `ple_state`, and `mtp_pending_h`.
  3. On future appends (`prepare_append`), any shared trailing partial page (`refcount > 1`) is copy-on-write duplicated into a fresh page before writing.
  - Observed live fork latency on R9700: **`406–441 µs`**.
- **Atomic NVMe `.airs` Session & `__syscache__` Persistence (`save_session_to_file` / `load_session_from_file`)**:
  - Serializes `tokens`, packed active `kv_pages` + `mtp_kv_pages` (`K`, `V`, `K_scale`, `V_scale`), and all 4 `RecurrentSlot` GPU buffers into a geometry-checked `AIRS` v1 snapshot via a single coalesced `stream.synchronize()` and atomic `.tmp` rename (`~46 ms` load on PCIe 4.0 NVMe).
  - `DiskSessionCache` in `airig-router` manages `${AIRIG_CACHE_DIR:-~/.cache/ai-rig}/sessions/g_<geom>/` under a bounded LRU budget (`AIRIG_DISK_CACHE_MB`, default `16384` MiB = `16 GiB`), persisting `<|im_start|>system\n...<|im_end|>` `__syscache__` snapshots across daemon restarts (`398 ms` cold-restart `6.7K` TTFT vs `~5.1 s` cold prefill) and transparently spilling/restoring idle or LRU-evicted user sessions.

---

## 7. Byte-Level Constrained Decoding (`crates/airig-grammar/src/dfa.rs`)

- Compiles JSON Schema (`type`, `properties`, `required`, `enum`, nested `object`/`array`, `string`, `number`, `integer`, `boolean`, `null`) — including the built-in `SchemaDfa::compact_v1_schema()` (`{"thought": string, "tool": string, "args": object}`) — into a compact byte-transition DFA (`283` states for `compact_v1`).
- `CompiledGrammar` caches per-state valid-token bitmasks over `VocabBytes` (`1,015 µs` cold state, **`22.4 µs`** cached), masking invalid token logits to `-inf` during both `prefill_session` (`first_tok`) and every `step_swarm_batch` verification step, advancing state with `g.advance_token(&vocab_bytes, tok)`.

---

## 8. Continuous-Batch Router & Swarm Gateway (`crates/airig-router/src/server.rs`)

- **Thread Isolation**: Tokio (`4` worker threads) handles async TCP sockets (`256 KiB` header cap), JSON parsing, grammar compilation, and SSE flushing, communicating with the single `"airig-engine-worker"` OS thread over `std::sync::mpsc::Sender<EngineCmd>` (`Chat`, `Fork`, `Release`) and receiving token events over per-request `tokio::sync::mpsc::UnboundedSender<ChatStreamEvent>`.
- **Non-Blocking Observability**: `GET /v1/status`, `GET /health`, and `GET /metrics` read `Arc<RwLock<TelemetrySnapshot>>` directly without touching the GPU or stalling behind active batches.
- **Arrival Coalescing & Batched Prefill**:
  - When idle, the worker wakes on the first `EngineCmd::Chat` and coalesces up to `COALESCE_WINDOW = 5 ms` (or until `MAX_ACTIVE_SLOTS = 4` commands arrive), then admits all queued distinct-session `Chat` commands in one `admit_chat_batch` → `eng.prefill_sessions_batch` call.
  - Post-admission, `slot.t_decode = Instant::now()` is synchronized across all newly admitted slots before entering `step_swarm_batch`.
- **Adaptive `spec_k`**: Automatically matches `SpecSnapBuffers` (`max_snaps = 4`): `1 slot => default_spec_k (4)`, `2 slots => min(d, 2)`, `3–4 slots => min(d, 1)` (where `draft_step0_batch` batches all 4 slots in 1 MTP pass).
- **Zero-Overhead Non-Streaming & Safe Incremental UTF-8 SSE**:
  - When `is_stream == false`, per-step BPE decoding and channel `Delta` wakeups are skipped completely; the engine decodes once at completion.
  - When `is_stream == true`, incremental decoding strips trailing incomplete UTF-8 sequences (`trim_end_matches('\u{FFFD}')`) while `!done` and flushes each valid chunk immediately.
- **Session Lifecycle & ChatML Safety**:
  - Anonymous requests and `ephemeral: true` requests auto-release immediately upon completion; named persistent sessions (e.g., `bench-leader` prefilled with `max_tokens: 0` and `add_generation_prompt = false`) stay resident for CoW forking and are protected from LRU eviction during sibling admission, with idle timeout (`300 s`) and capacity-based LRU eviction (`active_sessions >= recr_slots.len()` or `> 85%` KV page usage).
  - If a continuation targets a session whose last `<|im_start|>` appears after its last `<|im_end|>`, `build_prompt_ids` automatically prepends `"<|im_end|>\n"` before formatting the new user turn.
- **Pluggable Mesh & Colab Burst (`config.rs`)**: `SwarmConfig` loads `config/nodes.toml` (`hip_gfx1201`, `openai_http`, `colab_tailscale_openai`). `ColabCircuitBreaker` enforces a daily compute-unit cap (`max_units_per_day = 80.0`, `estimated_units_per_hour = 6.5`) before forwarding matching roles/models to an enabled Colab Tailscale endpoint.
