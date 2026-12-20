# DeepSeek-V4.1 (`748B`) 5-Tier Memory Hierarchy, `H-AREX`, `OASD-5` & Linux 7.0 `io_uring` Playbook

Cross-referenced against [deepseek41.rs](file:///home/srgtuszy/.gemini/antigravity-cli/worktrees/ai-rig/trajectory_profiling_dashboard/crates/airig-models/src/deepseek41.rs), [kernels.rs](file:///home/srgtuszy/.gemini/antigravity-cli/worktrees/ai-rig/trajectory_profiling_dashboard/crates/airig-cpu/src/kernels.rs), and **Linux 7.0 `io_uring` / `O_DIRECT` kernel documentation**.

---

## 1. Model Anatomy & Active Quant Integrity (`deepseek-v4.1-flash-1214-harex-h100-v1` / `harex-q8`)

- **Backbone (`552B`)**: `40` layers, `N_EMBD = 5120`, `384` routed experts/layer (`15,360` total, `top_k = 8` active + `1` shared expert, `n_ff_exp = 1280` / `1536` / `2304` by pack), `hc_mult = 4` Sinkhorn Hyper-Connections, local `SWA-128` sliding-window rings (`10.5 MiB` fixed VRAM), and 4 cross-layer shared `FP8 E4M3` MLA-512 + Lightning Indexer KV pools.
- **Engram (`196B`)**: `189 GiB` `MXFP8` n-gram table streamed via seqlock cache + `pread64` (`gather_token_engram_f32_into`, background `engram_prefetch_tx` before layer 0).
- **`DSpark` Speculative Sidecar**: `100%` VRAM-resident **`DSpark-36E-V2-TrueMass-MXFP4` (`2.59 GiB`, `2,679 MiB` VRAM, `-1,141 MiB` vs `3,851 MiB` `128E-IQ2_XXS`, `0`-ULP native `MXFP4` routed + `Q8_0` dense + `F32` router slice across 80 `<think>` + `code/DSML` sequences via `airig-dsv41-quant --dspark-compact --dspark-quant mxfp4 --dspark-keep-dense-q8 --dspark-keep-spec`)**, block-diffusion `block_size = 5, sample_from_anchor = 1`, tapping target layers `[37, 38, 39]`. Keep `36E` (`44E` takes `-430 MiB` / `-47` `ClassLRU` Bank B slots and lowers warm `bench` from `18.39` to `17.29 tok/s`) and avoid REAM SwiGLU linear expert averaging or tail-KL entropy smoothing (which damps `p_top1` below `OASD-5`'s `0.22` threshold).
- **`H-AREX` Dual-Bank & Self-Contained `AREX-HAREX_H100_V1` Quantization Invariant (NEVER Downgrade!)**:
  1. **Dense Trunk (`7,569 MiB` VRAM)**: `100%` `Q8_0` + `F32` norms/routers/gates (`Q8_0` shared experts healed across all 40 layers in `AREX-HAREX_H100_V1`).
  2. **VRAM Bank A (`Dsv41GpuMoeHotBank`)**: **`380` permanently pinned Native `MXFP4` experts** (`38%` MoE VRAM cap, evaluated via `iu8` 4-bit WMMA; stored directly in `blk.{il}.ffn_{gate,up,down}_exps_hot.weight` with `MADV_DONTNEED` after upload on `190.34 GiB` `AREX-HAREX_H100_V1`). **Do NOT blindly raise default Bank A to `520` (`48%`) without freeing non-MoE VRAM**: starving Bank B `ClassLRU` from `1,381` down to `1,108` slots at `256K` KV regressed 6-pillar decode/score from `18.09 tok/s (12/18)` to `14.12 tok/s (9/18)`.
  3. **VRAM Bank B (`Dsv41GpuMoeWeights`)**: `~1,381–1,478` dynamic `ClassLRU` slots on `AREX-HAREX_H100_V1 + DSpark-36E` (`1,258–1,364` on `128E-IQ2_XXS`, `CRF` half-life = `128` steps, 8 classes, `host_backed_start = 3/4 * k_slots`), merged with Bank A in one pass via `combined_e2s` in `moe_reduce_topk`.

---

## 2. The 5-Tier MoE Execution Pipeline (Regime B Decode, `nt <= 16`)

For each layer `il in 0..40` in `run_hybrid_moe_layer` → `run_regime_b_dual_engine_missed`:
1. **GPU Stream (`stream`)**:
   - `gate_inp` exact F32 GEMM → fused 1-block 8-warp `moe_topk_sqrtsoftplus_buckets_pack` (writes missed metadata straight to mapped GTT `h_moe_xfer` + records `d2h_ev`) → launches **Bank B** (`moe_gate_up_bucketed_clamped` + `moe_down_bucketed_write`) → **Bank A (`MXFP4`)** → single-pass `moe_reduce_topk` → `run_clamped_shexp_add`.
   - Crucially, **all GPU resident MoE + Shared Expert compute executes asynchronously on `stream` WHILE `Core 0` synchronizes `d2h_ev` and schedules missed experts!**
2. **Missed Expert Classification (`unique_misses`)**:
   - Tier 3: **GTT `Dsv41DecodeTailCache`** (`12.79 GiB` / `1,440` driver-owned `PinnedHostBuffer` slots — zero-copy SDMA capable AND CPU AVX-512 readable).
   - Tier 4: **Static DDR5 Warm Pool** (`37.28 GiB` / `3,814–3,837` `mmap` warm experts, `rank < hot_skip_ranks = 5,600`).
   - Tier 5: **Cold Dual-NVMe Sidecar** (`rank >= 5,600`, `5:1` striped across `nvme0n1` & `nvme1n1` into victim `Dsv41DecodeTailCache` slots via `IoUringDirectRing` `O_DIRECT`).
3. **Min-Max Makespan Dual-Engine cIOD PCIe vs Zen 4 GMI3 Split-Join (Zero-Alloc Stack Buffers)**:
   - Ready GTT/DDR5 misses split between **`h2d_stream` PCIe x16 (`~24.7 GB/s`, up to `REGIME_B_MAX_PCI_EXPS = 6`)** (plus `ClassLRU` CRF VRAM D2D promotion!) and **8-core Zen 4 AVX-512 (`~29.5 GB/s` multi-token VNNI)** using an exact Min-Max Makespan model (`makespan(b, staged, cpu_ready_us)`) over stack-allocated buffers (`0` heap allocs/step).
   - **Zero-Copy GTT Offload Priority**: Because `Dsv41DecodeTailCache` (`hipHostMalloc` GTT) is uncached/WC DMA memory on x86 (`~2.2×` slower for CPU reads than cached DDR5) and sits at `ex >= k_warm`, zero-copy GTT hits (`is_zc && ts.is_some()`, `0 µs` CPU staging) offload onto `h2d_stream` whenever `next_l <= cur_l` (slashing `gtt_tail_cpu_hits` by `-71%..-86%` and unlocking `!any_cpu_miss` async Core 0 run-ahead when `cold_fetch_count == 0`), while unpinned DDR5 misses stage up to `max_fit` whenever `next_l + 15 < cur_l`.
4. **0-ULP Phase 1a + Phase 2a / Dual-Drive `P2a` + Non-Blocking Delta Append / Phase 1b + Phase 2b Overlap (`moe_ffn_cpu_missed_aos_clamped_async_cold`)**:
   - Before attention (`start_prestaged_regime_b`), `P2a` pre-submits up to **2** high-confidence cold NVMe misses on `nt >= 2` (prioritizing opposite NVMe stripes `s0.bin` vs `s1.bin`). Post-attention, if additional cold misses (`n_delta > 0`) appear, `IoUringDirectRing::try_append_batch` appends their 1 MiB SQEs onto the live `512`-entry `io_uring` SQ in `~1.5 µs` without calling `wait_batch()` (protecting all in-flight `pio.fetching_mask` GTT slots from victim reuse).
   - `PinnedPool` (64-tile dynamic work-stealing) evaluates `Gate + Up` for all ready DDR5 + GTT misses (**Phase 1a**) AND immediately evaluates `quantize_q8 + Down` (**Phase 2a**) for the contiguous ready prefix `[0..prefix_ready_len)` (100% of warm DDR5 experts, preserving exact `0`-ULP left-to-right IEEE-754 `f32` sum order!) while `IoUringDirectRing` reads both `P2a` and delta cold NVMe slots into GTT in the background (`fetching_mask`).
   - Only after `Phase 1a + Phase 2a` drains does `Core 0` call `dio.wait_batch()` once to reap all `P2a + delta` CQEs, then `PinnedPool` evaluates `Gate + Up` on newly arrived cold slots (**Phase 1b**) and `Down` on `[prefix_ready_len..n_groups)` (**Phase 2b** seeded from `out_sl`), before `k.add` sums `h_cpu_moe[il & 1]` onto GPU `sub_out`.

---

## 3. `OASD-5` Speculative Draft Pruning (`DSpark`)

- `head_argmax_512` writes `(top1_id, top1_softmax_prob)` directly to GTT (`h_draft_id_prob`) with zero SDMA copies, and all 5 `dsv41_dspark_conf` launches are elided when `spec_min_p == 0.0`.
- **Offload-Aware Pruning**: When a tail draft token's Top-1 confidence `< 0.22` (`AIRIG_OASD_MIN_P`), pruning the doomed suffix avoids routing low-probability tokens to random cold NVMe experts during target verification. Keep `0.22` uniform across `<think>` and `code` (bumping `<think>` `OASD` to `0.27` pruned valid `airig-ctl bench` Phase 2 `<think>` drafts and dropped `18.39 tok/s [78.9%]` to `17.10 tok/s [74.0%]`).
- **5th Diffusion Slot (`d_5`)**: Because `DSpark` computes a 5-token diffusion block in one forward pass, when confidence `>= 0.48` (and `--spec-min-p 0.0`), `d_5` is appended at zero extra draft cost (`eff_spec_k = 5`).

---

## 4. `32K` BF16 Mega-Slab Prefill & Persistent `128`-Tok Radix KV

- **Mega-Slab (`forward_trunk_slab_prefill`) + `0`-ULP Layer-20 Light-Cone Prompt Skip & 8-Core Warm Packing**: Processes up to `32,768` prompt tokens layer-by-layer (`max_slab_chunks() = 32 × 1024`) in BF16 so cold experts stream from NVMe at most once per layer (`COLD_HOST_SLOTS = 3` lookahead overlapped with `COLD_MOE_SLOTS = 2` GPU WMMA + 8-core parallel `pack_warm_items` when `sub_total_nt > 384`, avoiding single-core Core 0 `memcpy` throttling). Because compressed MLA + indexer KV sources end at layer `20` (`[2, 8, 14, 20]`), layers `21..=39` only attend locally within `SWA_WINDOW = 128` (`reach = (n_layer - il) * 127`) and prune prefix sub-chunks outside the exact backward light-cone of output and uncached `.swa` anchors (**`485.3 tok/s`** cold at `20.7K`, **`+48.8%` / `-20.83 s`** over `326.1 tok/s` unskipped, `-36.0%` MoE lookups, `16/16` Radix lockstep parity).
- **Short/Medium Regime C Prefill (`17..=384` tok)**: Keep `REGIME_B_MAX_T = 16` (splitting `49..=144` into multi-sweep `forward_trunk_single` calls `2–3×` NVMe layer barriers) and run `nt > 16` in single-sweep Regime C with `dual_write_h_cur` up to `256`, merged `d2h_ev` + Shared-Expert overlap, cross-layer `allow_lookahead`, `Dsv41DecodeTailCache` GTT hit bypass, and `P=1..=5` multi-token VNNI + `<= 8`-pair L3 sub-chunks + 8-core `0`-ULP CSR reduction (`320 + 55*f` µs CPU budget up to `sub_total_nt <= 384`: `+23–29%` faster `87–91`-tok prefill, `1,139 ms` `299`-tok Phase 4a).
- **Pre-Attention Router Prefetch Guardrails**: Keep `start_prestaged_regime_b` *after* FFN + Bank B + Bank A + Shared Expert kernel enqueue (moving it before FFN enqueue starved the GPU queue on `< 350`-tok Attention by `+0.44 ms/visit`) and keep `P2a` at `> 90%`-precision dual-drive `cap = 2` (loosening `P2a` to 3-way / `0.145` added `+1.33 MB/visit` false-positive NVMe reads and `+524 ms` wait).
- **Persistent Radix KV (`dsv41_radix_kv_v1`)**: Stores chained-hash `128`-token `.rkv` (FP8 compressed MLA + indexer KV) and `.swa` (local SWA ring + `DSpark` injection state) blocks on NVMe (`1.55 s` cross-restart `16.5K` TTFT, `16/16` lockstep parity).

---

## 5. Linux `7.0` `io_uring` Zero-Overhead `O_DIRECT` Architecture (Implemented & Verified)

`IoUringDirectRing` (`crates/airig-models/src/deepseek41.rs`) lazily binds on `"airig-engine-worker"` and activates all three Linux `7.0` zero-overhead paths (verified live via `/proc/<pid>/fdinfo/<uring_fd>`):
1. **`IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN | IORING_SETUP_COOP_TASKRUN`**: Lazily initialized on the submitting worker thread (`matches_current_thread()`), eliminating kernel `uring_lock` contention and preventing async NVMe MSI-X completion task-work IPIs from interrupting Zen 4 AVX-512 `Phase 1a + Phase 2a` compute until `wait_batch()` invokes `IORING_ENTER_GETEVENTS`.
2. **`IORING_REGISTER_BUFFERS` (`IORING_OP_READ_FIXED`, `27` × `<= 512 MiB` iovecs = `13.08 GiB`)**: Pre-registers both `cold_moe.staging` (`240 MiB`) and `Dsv41DecodeTailCache` (`12.84 GiB` ROCm GTT `PinnedHostBuffer`) once at startup so 1 MiB SQEs bypass per-request `pin_user_pages()` page-table walks (`14.09 GB/s` peak effective `io_uring` harvest).
3. **`IORING_REGISTER_FILES` (`IOSQE_FIXED_FILE`, `7` fds) & Mutex-Free Wait Fast-Path**: Pre-registers all GGUF shard + `s0.bin`/`s1.bin` `O_DIRECT` descriptors to skip per-SQE `fget`/`fput`, uses pre-allocated `c0_scratch`/`c1_scratch` (`0` heap allocs), and skips locking fallback `q0`/`q1` mutexes when `fallback_in_flight == false`.
