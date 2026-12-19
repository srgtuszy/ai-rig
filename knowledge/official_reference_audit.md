# Official Reference Cross-Audit & High-ROI Optimization Backlog

Cross-audit of AI-Rig (`v0.1.0`) against **AMD "RDNA 4" ISA Reference Guide (Doc ID 70651)**, **ROCm 7.2.4 HIP Performance Guidelines**, **AMD Family 19h (Zen 4) Software Optimization Guide**, and **Linux 7.0 `io_uring` Kernel Documentation** on `gigachad`.

All candidates below strictly obey the **Goal Contract**: **maximize prefill & decode speed while preserving `100% Q8_0` dense trunk, `>= 380` native `MXFP4` Bank A experts, and held-out PPL / coding fidelity**.

---

## 1. Verified Alignment & Spec Corrections

- **LDS Architecture (`gfx1201`)**: Official RDNA 4 ISA Doc 70651 confirms **`128 KiB` LDS per WGP (`64 KiB` per CU)** across 32 × 4-byte banks, and unbundled `gfx1201_ops.hsaco` confirms `.workgroup_processor_mode: 1` and `.wavefront_size: 32` across all kernels. Keeping static LDS `<= 16,384 B` ensures `4 WG/CU` (`8 WG/WGP`) occupancy.
- **PCIe Link Speed**: While Radeon AI PRO R9700 supports PCIe Gen 5 (`32 GT/s`), `amd-smi static -g 0` confirms `gigachad`'s active slot link is **`16.0 GT/s × 16` (PCIe 4.0 x16, `~26.5 GB/s` practical SDMA)**. All Regime B split-join math must use `26.5 GB/s` (`~38 µs/MiB`), never `53 GB/s`.
- **Linux Kernel `7.0.0-44-generic`**: Supports full modern `io_uring` flags (`SINGLE_ISSUER`, `DEFER_TASKRUN`, `COOP_TASKRUN`, `REGISTER_BUFFERS`, `REGISTER_FILES`).

---

## 2. Ranked High-ROI Optimization Leads for Autopilot Iterations

### Lead L1 — Linux 7.0 `io_uring` `SINGLE_ISSUER | DEFER_TASKRUN` + Fixed Files/Buffers (`io_uring` Tier)
- **Where**: `IoUringDirectRing` in [deepseek41.rs](file:///home/srgtuszy/.gemini/antigravity-cli/worktrees/ai-rig/trajectory_profiling_dashboard/crates/airig-models/src/deepseek41.rs#L415-L835).
- **Current State**: Uses only `IORING_SETUP_COOP_TASKRUN`, raw fd numbers, and dynamic user pointers (`IORING_OP_READ`), causing kernel `uring_lock` acquisition, `fget`/`fput`, `get_user_pages()` page-table walks per 1 MiB SQE, and asynchronous task-work preemption on Core 0.
- **Official 7.0 Upgrade**:
  1. Register the 2 cold sidecar fds via `IORING_REGISTER_FILES` (`IOSQE_FIXED_FILE`).
  2. Pre-register `Dsv41DecodeTailCache`'s contiguous `12.79 GiB` `PinnedHostBuffer` via `IORING_REGISTER_BUFFERS` (chunked `<= 1 GiB` iovecs if kernel caps single `iov_len`) and dispatch `IORING_OP_READ_FIXED` — zero per-I/O page pinning!
  3. Lazily initialize (or bind on `"airig-engine-worker"`) with `IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN | IORING_SETUP_COOP_TASKRUN` (with clean fallback to `COOP_TASKRUN`) so completions never preempt AVX-512 compute until `wait_batch()`.
- **When to Prioritize**: Whenever trajectories show `CPU_STARVED_BY_NVME_IO` or Core 0 dispatch jitter during cold misses.

### Lead L2 — Fine-Grained `(Expert, RowTile)` Sub-Chunking in `PinnedPool` (`cpu_avx512` Tier)
- **Where**: `moe_ffn_cpu_missed_aos_clamped_async_cold` / `moe_ffn_cpu_missed_aos_clamped` in [kernels.rs](file:///home/srgtuszy/.gemini/antigravity-cli/worktrees/ai-rig/trajectory_profiling_dashboard/crates/airig-cpu/src/kernels.rs#L3048-L3350).
- **Current State**: `PinnedPool` often dispatches 1 work item per unique missed expert. When `unique_cpu_misses` is e.g. `3`, `5`, or `9`, 3–7 Zen 4 cores sit spinning at the barrier for up to an entire expert's duration (`~120–250 µs/layer` = up to `4–8 ms/step`!).
- **Upgrade**: Pre-quantize input activations `x_q8` once, then tile `gate+up` (e.g. `2` or `4` row-stripes per expert into per-expert `interm` buffers) and `down` (stripes writing disjoint output row ranges `[r0..r1]` so **zero extra output reduction buffers** are needed!) whenever `unique_misses < 16`.
- **When to Prioritize**: Whenever trajectories report `CORE_LOAD_IMBALANCE` (`max_core_busy / mean_core_busy > 1.25`).

### Lead L3 — Zero-Alloc Hot Decode Loop & Empirical Regime B Split-Join Calibration (`rust_scheduler_router` / `models` Tier)
- **Where**: `run_regime_b_dual_engine_missed` & `forward_trunk_slices` in [deepseek41.rs](file:///home/srgtuszy/.gemini/antigravity-cli/worktrees/ai-rig/trajectory_profiling_dashboard/crates/airig-models/src/deepseek41.rs#L13893-L14320).
- **Current State**:
  1. Allocates several temporary `Vec`s (`delta_to_fetch`, `q0_jobs`, `q1_jobs`, `ready_cands`, `promo_cands`, `rem_ready`, `gpu_pci_exps`) **40 times per decode step** (`160–280` heap alloc/free pairs per step on Core 0). Pre-allocated reusable buffers inside `Dsv41ColdMoeGpu` / `Dsv41Scratch` eliminate 100% of inner-loop heap allocations.
  2. Uses static hand-estimated coefficients (`38`, `35`, `14`, `27`, `120` µs) to balance PCIe `h2d_stream` against Zen 4 AVX-512. Using measured `airig-trace` `PCIE_SDMA` vs `CPU_AVX512` timings (or an online EWMA calibrator!) can equalize PCIe and CPU completion times within `< 15 µs`.

### Lead L4 — Scratch/Workspace VRAM Audit to Expand `H-AREX` Bank A Native `MXFP4` Experts (`Pareto Speed + Quality` Tier)
- **Where**: `Dsv41Scratch` / `Dsv41ColdMoeGpu` / prefill slab buffer lifetimes in [deepseek41.rs](file:///home/srgtuszy/.gemini/antigravity-cli/worktrees/ai-rig/trajectory_profiling_dashboard/crates/airig-models/src/deepseek41.rs).
- **Opportunity**: Any redundant or aliasable scratch `DeviceBuffer` VRAM reclaimed (while keeping `free_vram_mb >= 512`) directly converts into **additional permanently pinned Bank A `MXFP4` experts** or dynamic Bank B `ClassLRU` slots — simultaneously increasing GPU MoE hit rate (faster decode!) AND increasing native `MXFP4` coverage (stronger quant fidelity!).

### Lead L5 — RDNA 4 Kernel Occupancy, `VOPD` Dual-Issue & `32K` Mega-Slab Prefill Tuning (`hip_kernel` Tier)
- **Where**: [gfx1201_ops.hip](file:///home/srgtuszy/.gemini/antigravity-cli/worktrees/ai-rig/trajectory_profiling_dashboard/crates/airig-hip/kernels/gfx1201_ops.hip) (`dsv41_mla_attn_512_fp8_f32`, `dsv41_indexer_score_fp8_f32`, `moe_gate_up_bucketed_clamped`, `moe_wmma_down_q_impl`, `gemm_splitk_q8_0_mt*`).
- **Opportunity**: Use `inspect_hsaco` + Phase B `rocprofv3 --stats` to spot top GPU-time kernels with VGPR-limited occupancy or serial FMA chains that prevent `VOPD` (`VGPR % 4` bank separation), or fuse small adjacent elementwise kernels (`rmsnorm` / `hc_sinkhorn` / `mhc_mean_4`) to cut launch overhead across 40 layers.

### Lead L6 — Single-Stream Decode HIP Graph / `GPU_MAX_HW_QUEUES=2` Investigation (`hip_kernel` / `models` Tier, High Care)
- **Where**: Dense pre-MoE attention/mHC subgraphs in `forward_trunk_slices` (`HipStream::begin_capture` / `HipGraphExec` already wrapped in [runtime.rs](file:///home/srgtuszy/.gemini/antigravity-cli/worktrees/ai-rig/trajectory_profiling_dashboard/crates/airig-hip/src/runtime.rs#L176-L191)!).
- **Caveat from Official Reference**: Only capture **single-stream fixed-topology subgraphs** (avoiding multi-stream fork/join graph queue collisions on `gfx1201`) and update dynamic position/length inputs via device memory before replay, verifying `16/16` bit-identical parity!
