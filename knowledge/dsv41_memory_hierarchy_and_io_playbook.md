# DeepSeek-V4.1 (`748B`) 5-Tier Memory Hierarchy, `H-AREX`, `OASD-5` & Linux 7.0 `io_uring` Playbook

Cross-referenced against [deepseek41.rs](file:///home/srgtuszy/.gemini/antigravity-cli/worktrees/ai-rig/trajectory_profiling_dashboard/crates/airig-models/src/deepseek41.rs), [kernels.rs](file:///home/srgtuszy/.gemini/antigravity-cli/worktrees/ai-rig/trajectory_profiling_dashboard/crates/airig-cpu/src/kernels.rs), and **Linux 7.0 `io_uring` / `O_DIRECT` kernel documentation**.

---

## 1. Model Anatomy & Active Quant Integrity (`deepseek-v4.1-flash-1214-harex-h100-v1` / `harex-q8`)

- **Backbone (`552B`)**: `40` layers, `N_EMBD = 5120`, `384` routed experts/layer (`15,360` total, `top_k = 8` active + `1` shared expert, `n_ff_exp = 1280` / `1536` / `2304` by pack), `hc_mult = 4` Sinkhorn Hyper-Connections, local `SWA-128` sliding-window rings (`10.5 MiB` fixed VRAM), and 4 cross-layer shared `FP8 E4M3` MLA-512 + Lightning Indexer KV pools.
- **Engram (`196B`)**: `189 GiB` `MXFP8` n-gram table streamed via seqlock cache + `pread64` (`gather_token_engram_f32_into`, background `engram_prefetch_tx` before layer 0).
- **`DSpark` Speculative Sidecar**: `100%` VRAM-resident **`DSpark-36E-MXFP4` (`2,679 MiB` VRAM, `-1,141 MiB` vs `3,851 MiB` `128E-IQ2_XXS`, `100%` frozen RoPE/MLA attention + Rank-32 LoRA/router/shared-expert distillation)**, block-diffusion `block_size = 5, sample_from_anchor = 1`, tapping target layers `[37, 38, 39]`.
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
3. **Dual-Engine cIOD PCIe vs Zen 4 GMI3 Split-Join**:
   - Ready GTT/DDR5 misses split between **`h2d_stream` PCIe x16 (`~26.5 GB/s`, up to `REGIME_B_MAX_PCI_EXPS = 6`)** (plus `ClassLRU` CRF VRAM D2D promotion!) and **8-core Zen 4 AVX-512 (`~37–48 GB/s`)** using analytical cost balance:
     `next_pci_us = (next_b * raw_kb * 38)/1024 + 35 + (next_staged * raw_kb * 14)/1024 <= max(next_cpu_us, nvme_us)`.
   - **Trajectory Tuning Opportunity**: Real trajectories measure *actual* `pci_h2d_ms` vs `cpu_avx512_ms` vs `nvme_exposed_ms`! If `PCIE_CPU_SPLIT_IMBALANCE` shows PCIe consistently finishing earlier or later than CPU on `gigachad`, calibrating those empirical coefficients (`38`, `35`, `14`, `27`, `120` µs/MiB) directly balances both engines!
4. **Phase 1a / NVMe Wait / Phase 1b Overlap (`moe_ffn_cpu_missed_aos_clamped_async_cold`)**:
   - `PinnedPool` evaluates all ready DDR5 + GTT misses (**Phase 1a**) while `IoUringDirectRing` reads cold NVMe slots into GTT in the background (`fetching_mask`).
   - Only after Phase 1a drains does `Core 0` call `dio.wait_batch()`, then `PinnedPool` evaluates the newly arrived cold slots (**Phase 1b**) and `k.add` sums `h_cpu_moe[il & 1]` onto GPU `sub_out`.

---

## 3. `OASD-5` Speculative Draft Pruning (`DSpark`)

- `head_argmax_512` writes `(top1_id, top1_softmax_prob)` directly to GTT (`h_draft_id_prob`) with zero SDMA copies.
- **Offload-Aware Pruning**: When a tail draft token's Top-1 confidence `< 0.22` (`AIRIG_OASD_MIN_P`), pruning the doomed suffix avoids routing low-probability tokens to random cold NVMe experts during target verification.
- **5th Diffusion Slot (`d_5`)**: Because `DSpark` computes a 5-token diffusion block in one forward pass, when confidence `>= 0.48` (and `--spec-min-p 0.0`), `d_5` is appended at zero extra draft cost (`eff_spec_k = 5`).

---

## 4. `32K` BF16 Mega-Slab Prefill & Persistent `128`-Tok Radix KV

- **Mega-Slab (`forward_trunk_slab_prefill`)**: Processes up to `32,768` prompt tokens layer-by-layer (`max_slab_chunks() = 32 × 1024`) in BF16 so cold experts stream from NVMe at most once per layer (`COLD_HOST_SLOTS = 3` lookahead overlapped with `COLD_MOE_SLOTS = 2` GPU WMMA + 7-core DDR5 AVX-512 → `309–332 tok/s`).
- **Persistent Radix KV (`dsv41_radix_kv_v1`)**: Stores chained-hash `128`-token `.rkv` (FP8 compressed MLA + indexer KV) and `.swa` (local SWA ring + `DSpark` injection state) blocks on NVMe (`1.55 s` cross-restart `16.5K` TTFT, `16/16` lockstep parity).

---

## 5. Linux `7.0` `io_uring` Official Reference Optimization Leads

Currently `IoUringDirectRing` ([deepseek41.rs](file:///home/srgtuszy/.gemini/antigravity-cli/worktrees/ai-rig/trajectory_profiling_dashboard/crates/airig-models/src/deepseek41.rs#L415-L835)) initializes only with `IORING_SETUP_COOP_TASKRUN` and issues standard `IORING_OP_READ` SQEs. On `gigachad`'s Linux `7.0.0-44-generic` kernel:
1. **`IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN | IORING_SETUP_COOP_TASKRUN`**: Since `"airig-engine-worker"` is the sole thread submitting and reaping the ring (once bound on the worker thread!), `SINGLE_ISSUER` eliminates kernel `uring_lock` contention and `DEFER_TASKRUN` prevents async NVMe completion task-work from interrupting AVX-512 work on Core 0 until `wait_batch()` explicitly calls `IORING_ENTER_GETEVENTS`! *(Careful: `SINGLE_ISSUER` binds the ring to the thread that creates or first enters it — if `DeepSeekV41Engine::load` runs on `main` before moving to `"airig-engine-worker"`, lazily initialize the ring on `"airig-engine-worker"` or use `IORING_REGISTER_RING_FDS` on first use!)*
2. **`IORING_REGISTER_BUFFERS` (`IORING_OP_READ_FIXED`)**: Because `Dsv41DecodeTailCache` is a single contiguous `12.79 GiB` `PinnedHostBuffer` (or fixed iovec table), pre-registering it once avoids Linux `get_user_pages()` / page-table walking on every 1 MiB `O_DIRECT` SQE!
3. **`IORING_REGISTER_FILES` (`IOSQE_FIXED_FILE`)**: Pre-registering the 2 cold sidecar fds (`s0.bin`, `s1.bin`) avoids per-SQE `fget`/`fput` atomic refcount overhead.
