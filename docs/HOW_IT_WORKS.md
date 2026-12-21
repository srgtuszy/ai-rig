# How AI-Rig Works End-to-End (`docs/HOW_IT_WORKS.md`)

This guide walks through what happens inside AI-Rig (`v0.1.0`) from process startup through prefill, persistent Radix KV restoration, sub-millisecond CoW forking, speculative decoding, constrained JSON masking, and streaming cleanup across `deepseek41`, `qwen4exp`, and `glm5-next`.

---

## 1. Startup & Architecture Dispatch (`bins/airig-serve/src/main.rs` → `EngineBackend::load`)

1. **CLI & Config Parsing**: Reads `config/nodes.toml` (`[gateway].listen = "127.0.0.1:8091"`, `default_model`, and `[[models]]` entries defining shards, `mtp_path`, optional `mmproj_path`, `engram_path`, `expert_rank_path`, `kv_pages`, `recr_slots`, `spec_k`, and `spec_min_p`). CLI flags (`--model`, `--shard`, `--mtp`, `--mmproj`, `--no-mmproj`, `--engram`, `--expert-ranks`, `--kv-pages`, `--recr-slots`, `--spec-k`, `--spec-min-p`, `--no-mtp`) override the selected profile; when `mmproj_path` is omitted, matching `mmproj-*.gguf` sidecars (`clip.vision.projection_dim == n_embd`) are auto-discovered beside the shards via `discover_mmproj_for_shards`.
2. **Architecture Auto-Detection**: Opens GGUF v3 shards zero-copy via `GgufModelSet::open` (`mmap PROT_READ`) and dispatches on `general.architecture` in `EngineBackend`:
   - `deepseek41` → `DeepSeekV41Engine` (`DeepSeek-V4.1-Flash-1214`, `748B` total)
   - `qwen4exp` → `Qwen4ExpEngine` (`Qwen4-35B-A3B` `100%`-VRAM or `Qwen3.8-Flash-Next`)
   - `glm5-next` → `Glm5NextEngine` (`GLM-5.3-Flash`)
3. **CPU Pool & Lookup Setup (`airig-cpu`)**:
   - `PinnedPool::default_ryzen7700()` pins 7 workers to physical Zen 4 cores `1..=7` (leaving Core 0 for HIP dispatch/orchestration, CPU 8 for discrete GPU IRQs, and SMT CPUs `14, 15` for `ColdMoeGpu::packer_pool`).
   - `PleGatherer` (`qwen4exp`) and the `MXFP8` Engram gatherer (`deepseek41`) configure `POSIX_FADV_RANDOM` + zero-write seqlock caches (`pread64` misses, inline fast path for cached tokens).
4. **HIP Initialization & Static Allocations (`airig-hip`, `airig-scheduler`)**:
   - `HipContext::init(0)` binds R9700 GPU 0 and loads `gfx1201_ops.hsaco` (including `ScreenedLmHead` 2-bit `iu8` WMMA kernels, FP8 FA/MLA kernels, and `TopkLogitsWorkspace`).
   - Dense weights and draft sidecars (`MtpDraftEngine` / `DSpark`) are uploaded to VRAM and immediately deduplicated from Linux page cache via inward-4KiB-aligned `MADV_DONTNEED` + `POSIX_FADV_DONTNEED`.
5. **Memory Tier Setup**:
   - **`Qwen4-35B-A3B` (`100%` VRAM)**: Packs all `10,240 / 10,240` experts across `40/40` layers into VRAM (`810 MiB` free headroom), plus `14,336` FP8 + QSA KV pages (`229K` tok) and `8` recurrent slots.
   - **`DeepSeek-V4.1-Flash-1214` (`AREX-HAREX_H100_V1` Self-Contained Forged `H-AREX` / `H-AREX` Dual-Bank `Q8_0` Dense / `AREX-IQ2_TIERED` / Uniform `AREX-MXFP4_Q8_DENSE`)**:
     - On **`AREX-HAREX_H100_V1` (`190.34 GiB` self-contained + `2,679 MiB` `DSpark-36E-V2-TrueMass-MXFP4`)**, `DeepSeekV41Engine` loads self-contained `blk.{il}.ffn_{gate,up,down}_exps_hot.weight` (`MXFP4`, `MADV_DONTNEED`-dropped immediately after VRAM upload so `VmSwap = 0`, executed via 3-instruction `v_perm_b32` E2M1→E4M3 + native RDNA4 FP8 E4M3 WMMA) into `380` pinned Bank A slots alongside `100%` of the `Q8_0` + `F32` dense trunk (`7,569 MiB` VRAM), pours `DSpark-36E-V2`'s `1,141 MiB` freed VRAM into `+123` extra dynamic `ClassLRU` Bank B slots (`1,381` permanent Bank B + **`+29` dynamic KV-lent Bank B slots borrowed from the unused `>64K` KV tail** + `380` Bank A = **`1,790 / 15,360` active GPU experts** at `<=64K` inside `256K` All-VRAM KV, instantly reclaimed `< 0.2 ms` if a session crosses `64K`), and pairs `37.23 GiB` DDR5 (`3,780` warm experts) + `1,440` zero-copy GTT slots (`12.84 GiB`) + `87.35 GiB` `5:1` dual-NVMe `io_uring` `O_DIRECT` sidecar (**`16.77–18.39 tok/s`** exact / **`30.56–37.71 tok/s`** `AIRIG_DSV41_PSR=balanced` (`12/18` full 6-pillar parity, `27.00 tok/s` 18-task avg, `-77.8%` cold NVMe GB) / **`41.49–47.05 tok/s`** `AIRIG_DSV41_PSR=turbo` (`11/18`, `32.73 tok/s` 18-task avg, `31.43–33.56 tok/s` `<think>` Rust) live `:8091` `bench`, **`34.01 tok/s`** exact Oracle `spec_k=4`, **`2.537` Held-Out PPL**).
     - On `AREX-MXFP4_Q8_DENSE`, **`H-AREX` Dual-Bank** automatically keeps **100% of the `Q8_0` + `F32` dense trunk (`7,569 MiB` VRAM)** and permanently pins **`380` super-hot Native `MXFP4` experts** in VRAM Bank A (`Dsv41GpuMoeHotBank`, `IU8` 4-bit WMMA) while mounting the verified `40/40` AREX-aligned fast tier into dynamic `ClassLRU` Bank B (`1,258–1,364` slots; `1,638–1,744 / 15,360` total GPU experts), `37.28 GiB` DDR5 (`3,814–3,837` warm experts), `1,440` zero-copy GTT `Dsv41DecodeTailCache` slots (`12.79 GiB`), and the existing `86.54 GiB` `5:1` dual-NVMe `io_uring` `O_DIRECT` sidecar (`0` extra disk bytes, `VmSwap = 0`).
     - On `AREX-IQ2_TIERED`, packs `2,268 / 15,360` hot experts into VRAM (`20,596 MiB`, `570 MiB` free) under 8-class `ClassLRU` (`CRF` half-life = 128), `3,297` warm experts in DDR5 (`34.67 GiB`), and `1,440` zero-copy GTT slots (`12.79 GiB`).
     - Above `256K` (`kv_pages > 16384`, or `> 64K` on uniform `>= 200 GiB` packs with `AIRIG_DISABLE_HAREX=1`), `comp_kv_fp8` overflows to `PinnedHostBuffer` UVA while `idx_k_fp8` and `raw_kv` remain in VRAM.
   - **`Qwen3.8-Flash-Next`**: Packs `11,628–11,915 / 24,576` hot experts across all `48/48` layers using `config/expert_rank_qwen4exp.bin`, with `8,192` FP8 KV pages (`131K` tok) and `5` recurrent slots.
6. **Gateway Thread Launch (`airig-router`)**: `spawn_engine_worker` moves `EngineBackend` onto `"airig-engine-worker"`, calls `bind_hip_thread()` once, publishes the initial `TelemetrySnapshot`, and opens `127.0.0.1:8091`.

---

## 2. Request Arrival, Hot Swap & Prefix Caching (`crates/airig-router/src/server.rs`)

- **Lock-Free Observability**: `GET /v1/status`, `/health`, and `/metrics` read `Arc<RwLock<TelemetrySnapshot>>` directly without touching the GPU thread.
- **Chunked HTTP Uploads & Pure-Rust Media Ingestion (`media_router.rs`, `airig-media`)**: `read_http_request` reads up to `AIRIG_MAX_BODY_MB` (`128 MiB` default, `413 Payload Too Large` guard) with `Transfer-Encoding: chunked` support for `POST /v1/files` (`LocalFileStore`) and inline multimodal blocks. Pure-text requests short-circuit with zero overhead (`messages_need_media_ingest == false`). When attachments are present, a 2-permit `tokio::task::spawn_blocking` stage decodes raster/EXIF/`resvg` SVG images, rasterizes/extracts PDFs (`hayro` + `lopdf`), and extracts Office archives/spreadsheets (`.docx`/`.pptx`/`.xlsx`/`.odt`/`.epub`) completely off-Core-0 and off-`PinnedPool` Cores `1..=7`.
- **Zero-Permanent-VRAM Vision Encoding (`StreamedVisionEncoder`)**: Before admitting a multimodal chat request, `ingest_and_encode_request_media` sends one `EngineCmd::EncodeVisionImage` per unique visual attachment (interleaving between active decode steps). `StreamedVisionEncoder` checks its `64 MiB` `HostVisionEmbeddingLru` first (`< 1 µs` on cache hit), then streams `mmproj` layers from `mmap` into dormant `Dsv41Scratch` / `ScratchBuffers` using the isolated `gfx1201_vision.hiph` kernels (`MADV_DONTNEED` after encode on `>= 100 GiB` packs), leaving **`0 B` permanent VRAM** occupied.
- **Multimodal Prefill, Engram Masking & 3D M-RoPE**: `resolve_delta_or_full_media_spans` verifies prefix image SHA-256 integrity across turns (immune to `<think>` token drift), then `prefill_session_multimodal_cancellable` injects projected BF16 patch embeddings via `overwrite_chunk_media_spans` (both chunked and `32K` mega-slab prefill), suppresses Engram lookups on `<｜deepseek_image｜>` (`129_264`) for `deepseek41`, and applies 3D Interleaved M-RoPE (`qkv_prep_mrope3d_kv_fp8_strided`) + `mrope_pos_delta` across trunk/MTP GQA attention while preserving 1D KV cache slot positions on `qsa_prep_iq_rope` (`qwen4exp`).
- **5 ms Arrival Coalescing & `BYIELD` Short-Prompt Skip-Ahead**: When idle, `"airig-engine-worker"` wakes on the first `EngineCmd::Chat` and coalesces up to `5 ms` (or `MAX_ACTIVE_SLOTS = 4`) so parallel swarm workers enter one batched admission pass (`admit_chat_batch` prioritizes `< 2,048`-token interactive prompts ahead of bulk `>= 2,048`-token prefills so short turns are never trapped behind long prefills). `Fork`, `Release`, and `SwapModel` flush pending chats first to preserve FIFO ordering.
- **Model Hot-Swap (`EngineCmd::SwapModel`)**: Strictly drops the current `EngineBackend` first (releasing all ~32 GiB VRAM) after spilling active non-ephemeral sessions to `.airs`, then loads the target model from `config/nodes.toml`.
- **Chat Templates & Native Tool Parsers**:
  - `dsv41_chat.rs` renders DeepSeek-V4.1's exact `｜DSML｜` template, merges/reorders `<tool_result>` blocks, enforces effort-aware `<think>` ceilings (`minimal: 128`, `low: 384`, `medium: 640`, `high: 1536`, `max`/`xhigh`: `3072`, `+32`-tok soft sentence landing, quoted `` `</think>` `` guard), pairs with a `256`-token special-token-exempt `PenaltyTracker` (`cnt <= 6`) and tool-marker-exempt 32-token post-think shingle loop guard, and parses tool calls incrementally via `Dsv41StreamParser`.
  - `qwen_chat.rs` and `glm_chat.rs` stream `<think>` + `<tool_call>` deltas and normalize `tools.*` codemode prefixes.
- **Client Disconnect Cancellation**: `wait_client_disconnect` aborts cancellable chunked prefill or decode immediately when the local client closes the TCP socket.
- **Persistent Prefix Restoration**:
  - **`deepseek41`**: Chained-hash `128`-token `.rkv` + `.swa` anchor blocks stored under `${AIRIG_CACHE_DIR:-~/.cache/ai-rig}/dsv41_radix_kv_v1` survive restarts (`1.55 s` TTFT on `16.5K` prefix / **`10,642 eff tok/s`**, `16/16` bit-identical lockstep parity).
  - **`qwen4exp` / `glm5-next`**: Atomic `AIRS` v1/v2 snapshots under `sessions/g_<geom>/` persist `__syscache__` system prefixes and LRU-evicted sessions (`~46 ms` restore).

---

## 3. Prefill Paths

- **`Qwen4-35B-A3B` (`100%` VRAM)**: All experts reside on GPU, executing Wave32 BF16 WMMA + zero-sync `all_gpu` MoE (`2,496.0 tok/s` at `1.9K`, `2,140.6 tok/s` at `5.3K`).
- **`DeepSeek-V4.1-Flash-1214` (`32K` Single-Sweep `BF16` Mega-Slab + `0`-ULP Layer-20 Light-Cone Skip & 8-Core Warm Packing)**:
  - Instead of re-streaming the `86.5 GiB` cold sidecar every `1,024` tokens, `max_slab_chunks() = 32` (`32,768` tok) sweeps all tokens across each layer once in `BF16` (`ws.x_hc`, `ws.sub_out`), overlapping `COLD_HOST_SLOTS = 3` (`start_lookahead_for_next_layer`) with `COLD_MOE_SLOTS = 2` GPU WMMA execution and 8-core parallel `pack_warm_items` (`sub_total_nt > 384`). Because compressed MLA + indexer KV sources terminate at layer `20` (`[2, 8, 14, 20]`), layers `21..=39` only attend locally within `SWA_WINDOW = 128` and skip inactive prefix sub-chunks outside the exact backward light-cone of output and active `.swa` anchor ranges (**`485.3 tok/s`** cold at `20.7K`, **`+48.8%`** over `326.1 tok/s` unskipped; `309.3–332.1 tok/s` unskipped).
  - Short and medium Regime C prefills (`17..=384` tok) use zero-SDMA `dual_write_h_cur`, merged `d2h_ev` + Shared-Expert overlap, cross-layer `allow_lookahead`, `Dsv41DecodeTailCache` GTT hit bypass, and `P=1..=5` multi-token VNNI + `<= 8`-pair L3 sub-chunks + 8-core `0`-ULP CSR reduction in `moe_ffn_cpu_sparse_compact_with_host_clamped` (`+23–29%` faster short-prompt TTFT, `1,139 ms` `299`-tok Phase 4a).
  - `dsv41_store_kv_fp16` guards `nt > 256` writes on `SWA_RING_CAP = 256`, and `dsv41_radix_topk_i32` runs a 512-element shared-memory bitonic sort for deterministic KV indices.
- **`Qwen3.8-Flash-Next` (3-Regime Hybrid MoE)**: Regime C overlaps `64×64` WMMA GPU MoE with 16-slot `ColdMoeGpu` PCIe streaming (packed by Core 0 + SMT CPUs `14, 15`) and sparse CPU AVX-512 (`Cores 1..=7`) (`1,408–1,475 tok/s`).

---

## 4. Speculative Decode Loop (`step_swarm_batch`)

1. **Adaptive Depth**: `1` slot → `default_spec_k (4)`, `2` slots → `min(d, 2)`, `3–4` slots → `min(d, 1)`.
2. **Drafting (`OASD-5` & `MTP`)**:
   - `DeepSeek-V4.1`: 100%-GPU `DSpark` (`DSpark-36E-V2-TrueMass-MXFP4`, `IQ2_S`, or `IQ2_XXS`, `block_size = 5, sample_from_anchor = 1`). Zero-SDMA `head_argmax_512` `out_id_prob_pairs` writes Top-1 softmax confidence directly to pinned GTT (`h_draft_id_prob`) and skips all 5 `dsv41_dspark_conf` kernel launches when `spec_min_p == 0.0`, enabling **Offload-Aware Speculative Draft Pruning (`OASD-5`)**: doomed `< 22%`-confidence tail drafts are pruned before triggering cold NVMe reads, while `DSpark`'s already-computed 5th block-diffusion slot (`d_5`) is emitted whenever confidence `>= 48%`.
   - `Qwen4Exp`: `MtpDraftEngine` (using `draft_step0_batch` when `2..=8` slots run at `k_budget == 1`), plus 4-gram suffix extension when greedy & unconstrained.
3. **Hybrid Target Verification**:
   - `DeepSeek-V4.1` pre-submits up to 2 high-confidence cold NVMe misses on opposite drives before attention (`P2a` dual-drive prefetch when `AIRIG_ROUTER_PREFETCH=1`), dual-writes `cur_norm` to VRAM and pinned GTT in `dsv41_hc_apply_pre_dual` (zero ROCm SDMA DtoH), runs fused `moe_topk_sqrtsoftplus_buckets_pack_f32` (or `moe_topk_sqrtsoftplus_psr_buckets_pack_f32` when `AIRIG_DSV41_PSR` is active, applying 4-tier logical residency bonuses + Top-`J` anchor rescue + unmodified `sqrt(softplus(logit))` renormalization before top-8 selection to cut cold NVMe traffic by `-77.8%` and flip the critical lane to `gpu_compute`) + Bank B (`ClassLRU`) + Bank A (`MXFP4`) + Lent Bank + single-pass `combined_e2s` `moe_reduce_topk` + Shared-Expert on GPU, appends any post-attention delta cold NVMe SQEs non-blockingly onto the live `io_uring` SQ via `try_append_batch` (`~1.5 µs`, zero `wait_batch()` stall before CPU/PCIe dispatch), and splits ready misses via a **Min-Max Makespan balancer** across **cIOD PCIe x16 `h2d_stream`** (prioritizing zero-copy GTT `Dsv41DecodeTailCache` hits + up to 6-expert bank-planar `gate+up` vs `down` split-join + `~500 GB/s` VRAM D2D `ClassLRU` CRF promotion) and **8-core Zen 4 AVX-512** (64-tile work-stealing `vec_dot2_multi_q8_fast::<1..=5>` with `0`-ULP `Phase 1a + Phase 2a` warm-prefix `Down` overlapped inside worker-bound `SINGLE_ISSUER | DEFER_TASKRUN` `IORING_OP_READ_FIXED` / `IOSQE_FIXED_FILE` `io_uring` `O_DIRECT` cold NVMe reads).
   - `ScreenedLmHead` screens the vocabulary with 2-bit Lloyd-Max `iu8` WMMA tiles and rescores only the Top-512 exact rows in VRAM/UVA.
4. **Rejection Sampling, Rollback & Streaming**:
   - 2-stage GPU `topk_logits` (`< 1 KB` D2H) drives greedy verification or exact residual rejection sampling (`sample_or_verify_topk`); `CompiledGrammar` masks invalid logits (`22.6 µs` cached) when JSON schema mode is active.
   - Rejected drafts roll back KV pages and recurrent/DSpark state snapshots cleanly, keeping exact greedy parity with `spec_k = 0`. At `temperature > 0.0` (unconstrained sampling), both `MtpDraftEngine` and `DSparkDraftEngine` sample coupled top-K draft distributions `Q_i` via `head_topk_512` and verify the full chain bottom-up with **Exact Block / Traversal Verification** (`spec_verify.rs`, `arXiv 2505.12398`), strictly increasing accepted prefix length over token-wise rejection sampling while preserving the exact target distribution.
   - When `stream: true`, incremental valid UTF-8 deltas flush immediately as SSE chunks; when `stream: false`, `tokenizer.decode` runs once on completion.
   - Ephemeral sessions auto-release KV/state immediately on exit.

---

## 5. Offline Expert Tuning vs. Runtime `PSR` (What Still Matters)

With runtime **Deterministic 4-Tier `PSR`** (`AIRIG_DSV41_PSR=balanced|turbo`), offline expert-tuning stages divide cleanly into three components that remain essential/high-value and one component that `PSR` supersedes:

| Stage | Status with `PSR` | Architectural Reason |
| :--- | :--- | :--- |
| **`AREX` Activation Sorting + Intra-Layer Mixed-Precision Tiering** (`airig-dsv41-quant`) | **Essential** *(foundation)* | Packs **`6,970 / 15,360` (`45.3%`)** highest-mass experts into VRAM + DDR5 + GTT (`> 91%` of natural routing mass) vs `~20%` under uniform `MXFP4`. `PSR` preserves full `12/18` 6-pillar parity *because* `45.3%` hot residency provides high-similarity resident substitutes for cold NVMe tail misses. |
| **`DSpark-36E-V2` Drafter Carving** (`--dspark-compact --dspark-keep-spec`) | **Essential** *(multiplicative)* | Frees **`1,141 MiB` VRAM** (`+123` permanent GPU Bank B experts) and multiplies `PSR`'s lower per-step latency by **`~4.1–4.3` committed tokens/step** (`~60%` `<think>` accept). |
| **Phase B Quality Healing** (`Q8_0` shared-expert + Top-64 `MXFP4` Rank-64 LoRA) | **Optional quality polish** | Drops held-out perplexity from `3.51–3.84` to **`2.537`** by training always-on `Q8_0` shared experts and hot `MXFP4` experts to absorb 2-bit tail approximation error — synergizing directly when `PSR` steers cold 2-bit tail picks onto those healed resident experts (`10/18 → 12/18`). |
| **Offline Cloud Router-Locality Bias Retraining** (static tier-penalty on `gate_inp`) | **Superseded by `PSR`** | Static router shifts yielded only `+28%` (`14.1 → 18.1 tok/s`) because fixed weights cannot see live `ClassLRU`/GTT residency. Runtime `PSR` delivers **`+109% to +160%`** (`37.7–47.1 tok/s`) dynamically during decode while keeping prompt prefill `100%` `0`-ULP exact. |

**Day-1 New-Model Playbook**: For future massive MoE releases, run local Pure-Rust `AREX` rank calibration + mixed-precision tiering + `0`-ULP drafter slicing, then enable `AIRIG_DSV41_PSR=balanced` to reach `30+ tok/s` immediately without renting a cloud GPU for router-locality training; reserve Phase B LoRA healing strictly for optional perplexity/fidelity polishing.
