# AI-Rig Feature Checklist (`FEATURE_CHECKLIST.md`)

Status legend:
- `[x]` **Implemented & Verified** — live code + passing unit/GPU tests or live `:8091` verification on RDNA4 (`gfx1201`)
- `[~]` **Partial / Scaffolded** — configuration, types, or helper scripts present
- `[ ]` **Planned Roadmap**

---

## 1. Model Loader, Quantization & Tiered Packing (`crates/airig-gguf`, `crates/airig-forge`)
- [x] Zero-copy `mmap` multi-shard GGUF v3 parser (`GgufModelSet`, `MADV_DONTNEED` + `POSIX_FADV_DONTNEED` deduplication, XDG discovery) & `clip` vision projector metadata (`mmproj.rs`: `deepseek41v` + `qwen3vl_merger`, auto-discovery by `projection_dim == n_embd`)
- [x] Quantization support across `F32..Q2_0`, `IQ1_S..IQ4_XS`, `MXFP4`, `MXFP8`, `Q5_1`
- [x] Native metadata & tokenizers for `deepseek41` (JoyAI/DeepSeek-V4.1, vendored `dsv41_oracle.json` parity fixture), `qwen4exp` (ChatML/Qwen3.8/Qwen4), and `glm5-next` (`glm4` pretokenizer)
- [x] `airig-dsv41-quant`: `--rig-tiered` (`185.9 → 142.4 GiB`), Path 1 / Option A profiles (`--arex-lossless`, `--arex-lossless-q8` `277.5 GiB` in `14.0 s` via O(1) unchanged-shard hardlinking, `--path1-hybrid`, `--path1-fast`, `--exclude-engram`), Phase B self-contained `H-AREX` `.safetensors` delta merger (`--apply-phase-b-deltas`, `--fast-tail-shards`, `--base-arex` pre-AREX imatrix guard, `--emit-self-contained-harex 64` → `190.34 GiB` `AREX-HAREX_H100_V1`), imatrix `IQ4_XS` (`22.75 dB` SQNR) & `IQ3_XXS` (`14.81 dB` SQNR) encoders, streaming `MADV_DONTNEED`/`POSIX_FADV_DONTNEED`, `--dspark-compact` (`0`-ULP `--dspark-quant mxfp4 --dspark-keep-dense-q8 --dspark-keep-spec` native `128 -> 36` `DSpark-36E-V2-TrueMass-MXFP4` slicer & `Q8_0 → IQ2_S` / `IQ2_XXS` with double-quant guard), `--blend-arex`, and `--sort-experts-by-arex`
- [x] `scripts/fetch_and_pack_dsv41_path1.sh` resumable `hf-xet` fetch & `AREX` packing pipeline + `scripts/colab/` ephemeral cloud GPU Phase A (`DSpark-36E-MXFP4` / low-RAM streaming `train_dspark_h100.py`) & 40-layer Phase B (`AREX-HAREX_H100_V1`) distillation forge
- [x] `airig-ctl repack-glm5` offline streaming shard repacker
- [x] `crates/airig-forge` R9700 calibration tapper (`airig-ctl forge dsv41-tap`, including `--on-policy --dspark-only --keep-harex` 64-spec `<think>`+`code/DSML` self-consistent teacher rollouts with `98.8%` Top-1 / `100%` Top-64 parity), 18-task 6-pillar deterministic verifier (`airig-ctl forge eval` + `--kl-only` lossless audit), MoE surgery, exact-FP8 healing, and GGUF quant tooling

## 2. RDNA4 `gfx1201` HIP Kernels (`crates/airig-hip`)
- [x] Raw `libamdhip64` FFI + `hipcc --genco --offload-arch=gfx1201 -O3` HSACO pipeline (`HipContext`, `HipStream`, `HipEvent`, `PinnedHostBuffer`, `HostRegisteredRegion`, `HipGraphExec`)
- [x] 2-bit Lloyd-Max `iu8` WMMA `ScreenedLmHead` (`pack_w2bit_quant_gfx12`, `quant_q8_1_screen_f32`, `head_screen_2bit_wmma_gfx12`, `head_pick_top4x128_f32`, `head_rescore_rows_f32`)
- [x] Multi-token/WMMA `batched_head_gemm_quant`, 4-bit `IU8` WMMA MoE (`MXFP4`/`IQ4_XS`, `rel_l2 = 3.43e-4`), `IQ4_XS` bucketed/WMMA `down`, & `64×64` WMMA MoE (`<= 16,384 B` static LDS + XOR-swizzled `out[64][64]`)
- [x] DeepSeek-V4.1 `FP8 E4M3` compressed MLA + Lightning Indexer kernels, `BF16` UVA casts, `nt > 256` SWA ring guard, deterministic 512-element bitonic Radix top-k, zero-SDMA `dsv41_hc_apply_pre_dual`, and 1-block 8-warp fused `moe_topk_sqrtsoftplus_buckets_pack_f32` (`6,212 B` LDS)
- [x] Gated DeltaNet (`GDN`), Kimi Delta Attention (`KDA`), Sinkhorn-20 mHC, QSA sparse attention, and GQA-8/12 Split-KV FP8 Flash-Decoding (`__builtin_amdgcn_cvt_f32_fp8`)
- [x] 2-stage GPU `topk_logits` (`< 1 KB` D2H) & compact-vocab speculative argmax
- [x] Isolated RDNA4 vision & 3D M-RoPE kernels (`gfx1201_vision.hiph`: `vision_patch_linear_f32`, `vision_full_attn_wmma_gfx12` `5,888 B` LDS / `0` spill, `vision_qkv_split_rope2d_f32`, `vision_unfold_pad_f32`, `vision_dsv41_frame_tokens_f32`, `qkv_prep_mrope3d_kv_fp8_f32` — `0.0%` baseline drift across all 227 LLM kernels)
- [ ] Hand-scheduled RDNA4 ISA (`s_waitcnt` / `ds_load_b128`) for VRAM-bound `Qwen4-35B-A3B` prefill
- [ ] Full HIP Graph capture of decode verify windows

## 3. Zen 4 AVX-512 CPU Engine & Dual-NVMe I/O (`crates/airig-cpu`)
- [x] Runtime AVX-512 detection (`avx512f`, `avx512bw`, `avx512vnni`, `avx512vbmi`, `fma`) cached in an `AtomicU8` (`has_avx512_vnni_bmi2()`)
- [x] Zero-stall pure-SIMD/BMI2 `IQ*` unpackers (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_S`, `IQ3_XXS`), 1-cycle `vpshufb` 4-bit VNNI (`MXFP4`, `IQ4_NL`, `IQ4_XS` `P=1..=5`, `82.34 GB/s`), `KSIGNS_IQ2XS`, and `hsum_ps_512_pair_exact`
- [x] Weight-stationary multi-token VNNI `vec_dot2_multi_q8_fast::<1..=5>` (`49.7–52.0 µs/tok` @ `P=4..5` on `IQ2_XXS 2560×1536` 8-core; `119.3 µs/tok` @ `P=5` on `MXFP4 5120×2304` 8-core), including `<= 8`-pair L3 sub-chunked multi-token VNNI + 8-core `0`-ULP CSR reduction in `moe_ffn_cpu_sparse_compact_with_host_clamped`
- [x] AoS cold-expert CPU MoE + Linux 7.0 `io_uring` (`URING_ENTRIES = 512`, `SINGLE_ISSUER | DEFER_TASKRUN | COOP_TASKRUN`, `IOSQE_FIXED_FILE`, `IORING_OP_READ_FIXED` GTT arenas, 1 MiB SQE dual-NVMe splitting, dual-drive `P2a` cold prefetch + non-blocking `try_append_batch` delta SQE append) async `O_DIRECT` `0`-ULP Phase 1a + Phase 2a / Phase 1b + Phase 2b overlap (`moe_ffn_cpu_missed_aos_clamped_async_cold`, 64-tile dynamic work-stealing)
- [x] `PinnedPool::default_ryzen7700()` (7 physical cores `1..=7`) + SMT packer (`CPUs 14, 15`)
- [x] Seqlock `PleGatherer` (`6.0 µs` warm) & `DeepSeek-V4.1` `MXFP8` Engram gather (`gather_token_engram_f32_into`, inline fast path up to `192` tokens)
- [x] Binary `AREX` rank tables for `deepseek41`, `qwen4_35b`, `qwen4exp`, and `glm5next`

## 4. Model Engines (`crates/airig-models`)
- [x] `EngineBackend` unified dispatch across `deepseek41`, `qwen4exp`, and `glm5-next`
- [x] **`DeepSeekV41Engine` (`748B`, Self-Contained `AREX-HAREX_H100_V1` + `DSpark-36E-V2-TrueMass-MXFP4`, `H-AREX` Dual-Bank `Q8_0` Dense, `AREX-IQ2_TIERED` & Uniform `AREX-MXFP4_Q8_DENSE`)**: `256K` All-VRAM / `1M` Pinned-UVA FP8 MLA+indexer KV (`+21 MiB`), `32K` single-sweep `BF16` Mega-Slab + `0`-ULP Layer-20 backward light-cone prompt skip + 8-core parallel `pack_warm_items` (**`485.3 tok/s`** cold at `20.7K`, `+48.8%`; `309–332 tok/s` unskipped) + `Dsv41DecodeTailCache`-aware cross-layer Regime C short-prefill lookahead & multi-token VNNI (`+23–29%` faster short-prompt TTFT, `1,139 ms` `299`-tok Phase 4a), `H-AREX` Dual-Bank GPU MoE (`380` pinned Native `MXFP4` Bank A via self-contained `ffn_*_exps_hot.weight` or companion mount + `1,258–1,478` dynamic `ClassLRU` Bank B), **`OASD-5`** zero-SDMA Top-1 softmax confidence draft pruning (`spec_min_p == 0.0` `dsv41_dspark_conf` elision) & free 5th block-diffusion slot, 1-kernel fused `probe_active` + pinned `PinnedHostBuffer<i32>` DMA, `5:1` dual-NVMe `io_uring` (`SINGLE_ISSUER | DEFER_TASKRUN`, `READ_FIXED` GTT buffers, `FIXED_FILE`, dual-drive `P2a` cold prefetch + non-blocking `try_append_batch` delta append) `O_DIRECT` cold sidecar, `1,440`-slot (`12.79–12.84 GiB`) zero-copy GTT `Dsv41DecodeTailCache` (`VmSwap = 0`), Regime B Min-Max Makespan Dual-Engine 6-expert cIOD PCIe Split-Join (zero-copy GTT offload priority + zero-alloc stack scratch + VRAM D2D promotion) + Zen 4 AVX-512 split, and zero-permanent-VRAM `deepseek41v` `mmproj` vision (`DSV41_ENGRAM_DEAD` `<｜deepseek_image｜>` masking + Mega-Slab/chunk embedding injection) → **`17.46–18.39 tok/s`** (`76.5–78.9%` accept) live `:8091` `airig-ctl bench` (`256`-tok, **`2,368.2 tok/s`** `4.5K` Phase 1b) & **`13.16–14.83 tok/s` cold (`59.5–60.5%` accept) / `15.86–16.52 tok/s` warm** `<think>` Rust codegen, **`18.09+ tok/s`** 18-task 6-pillar avg (`12/18` parity, **`2.537` Agg PPL**, **`34.01 tok/s`** Oracle `spec_k=4`, **`29.27–29.80 tok/s`** 64-tok Rust sweep) on `190.34 GiB` `AREX-HAREX_H100_V1 + DSpark-36E-V2`, `22.98–28.98 tok/s` on baseline `H-AREX` (`3.512–3.865` Agg PPL), **`27.90–30.32 tok/s`** on `AREX-IQ2_TIERED` (`84.1%` hit), `6.15–7.57 tok/s` uniform `277.5 GiB` `MXFP4` (`3.129` Agg PPL)
- [x] **`Qwen4ExpEngine` — `Qwen4-35B-A3B` (`UD-Q5_K_XL`, `100%` VRAM)**: `10,240/10,240` GPU experts, `229K` FP8+QSA KV, `ScreenedLmHead` + embedded MTP + `qwen3vl_merger` `mmproj` & 3D Interleaved M-RoPE → **`140.63 tok/s`** solo, **`220.59 agg tok/s`** 4-agent swarm, **`2,496.0 tok/s`** prefill, **`258.5 µs`** CoW fork
- [x] **`Qwen4ExpEngine` — `Qwen3.8-Flash-Next` (`IQ3_S`)**: `48/48` layers, 3-regime MoE + `ColdMoeGpu`, `MtpDraftEngine`, `qwen3vl_merger` `mmproj` & 3D Interleaved M-RoPE (1D KV-slot isolation on `qsa_prep_iq_rope`), exact greedy parity, QSA + GPU penalties
- [x] **`Glm5NextEngine` (`glm5-next`)**: Sinkhorn mHC, KDA, MLA/KPool, `GlmMtpEngine`
- [x] **Multimodal Engine (`crates/airig-media` & `crates/airig-models/src/vision.rs`)**: Zero-permanent-VRAM `StreamedVisionEncoder` borrowing dormant trunk prefill scratch, `64 MiB` host BF16 LRU, `MADV_DONTNEED` page-cache drop (`>= 100 GiB`), pure-Rust raster/EXIF/`resvg` SVG, hybrid `hayro`+`lopdf` PDF (`Hybrid`/`Vision`/`Text` + `PageRange`), `.docx`/`.pptx`/`.xlsx`/`.odt`/`.odp`/`.ods`/`.epub`/`.csv`/`.html`/`.rtf` extraction (with inline Office media)
- [x] Exact speculative verification: `spec_k=0` greedy parity, **Exact Coupled Block / Traversal Verification (`spec_verify.rs`, `arXiv 2505.12398`)** at `temperature > 0` on both Qwen MTP and DeepSeek DSpark, device-chained adaptive `spec_k` (`1..7`), and 4-gram suffix extension
- [x] Elastic runtime `KV ↔ MoE` VRAM borrowing (`Dsv41GpuMoeLentBank`: dynamically lends unused `> max_ctx / 4` `comp_kv_fp8` + `idx_k_fp8` tail to Bank B — `+29` GPU experts / `270.1 MiB` at `256K` `recr_slots=1`, zero dynamic `hipMalloc`, instant watermark reclaim & re-arm)
- [ ] Multi-GPU pipeline split (`--layer-split` across 2× R9700)

## 5. Scheduling, Persistent Radix KV & Grammar (`crates/airig-scheduler`, `crates/airig-grammar`)
- [x] `SwarmStatePool` (`radix_kv.rs`) & `MlaSwarmStatePool` (`mla_kv.rs`): paged FP8 KV, `MediaSpanMeta` + `mrope_pos_delta` tracking, refcounted CoW `fork_session` (`258.5–426.5 µs`), exact `rollback_tail`
- [x] Persistent `128`-token content-addressed NVMe Radix KV block store (`dsv41_radix_kv_v1/*.{rkv,swa}`) with `mix_media_spans_into_hash`: **`1.55 s`** cross-restart `16.5K` TTFT (**`10,642 eff tok/s`**), **`16/16` lockstep parity**
- [x] Atomic NVMe `.airs` v1/v2 session & `__syscache__` snapshots (`DiskSessionCache`, bounded `AIRIG_DISK_CACHE_MB` LRU, backward-compatible `AIRSMM01` media trailer)
- [x] Byte-level JSON Schema → DFA (`SchemaDfa`, `compact_v1` 283 states, **`22.6 µs`** cached vocab mask)

## 6. Local HTTP/SSE Server, CLI & Pi Integration (`crates/airig-router`, `bins/`, `pi-extension/`, `sys/`)
- [x] Dedicated `"airig-engine-worker"` OS thread + non-blocking `TelemetrySnapshot` (`/v1/status`, `/health`, `/metrics`)
- [x] Local HTTP/SSE serving on `127.0.0.1:8091` with continuous batching (`5 ms` coalescing, `BYIELD` `< 2,048`-token short-prompt skip-ahead, `MAX_ACTIVE_SLOTS = 4`), model hot-swap, disconnect cancellation (`wait_client_disconnect`), and `POST /v1/swarm/{fork,release}`
- [x] Native streaming tool & thinking parsers: `dsv41_chat.rs` (`｜DSML｜` + effort-aware `<think>` ceilings), `qwen_chat.rs` (`tools.*` normalization), `glm_chat.rs`
- [x] `LocalFileStore` & multimodal gateway (`crates/airig-router/src/media_router.rs`): `POST/GET/DELETE /v1/files`, `64 KiB` chunked/streaming HTTP reader (`AIRIG_MAX_BODY_MB`, `413` guard), OpenAI/Anthropic/Pi image & document blocks, SSRF guards, per-image `EngineCmd::EncodeVisionImage` decode interleaving, prefix media-span reconciliation, & `/v1/status` `vision` telemetry
- [x] `airig-ctl` (`status`, `models`, `fork`, `release`, `upload`, `chat [--image/--file/--pages/--pdf-mode]`, `repack-glm5`, 5-phase gated `bench`) & `airig-serve --mmproj / --no-mmproj`
- [x] `sys/rig-tune.sh` & `sys/install-root.sh` (9-domain Linux/RDNA4/Zen 4 tuning + `ai-rig-serve.service`)
- [x] `pi-extension/` (`npm run check` 14/14 passing): prefix-safe `context_trash` (`isSubagent` disabled, `< 75%` window append-only, `160K` auto-compact on `256K`), tightened subagent caps (`5 KB`/`8 KB`, `10/14/28` turns), loop-guard v2 (no recurring swarm nudges or `AIRIG_EXECUTION_DISCIPLINE` injection), and telemetry-clamped subagent helpers
