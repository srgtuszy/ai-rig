# AI-Rig Trajectory Profiling & Bottleneck Diagnosis Playbook

How to read `crates/airig-trace` 6-lane trajectories, compute exact silicon rooflines, and choose high-ROI fixes without wasting benchmark cycles.

---

## 1. The 6 Execution Lanes & Unified Clock Rules

Every trajectory aligns spans onto a single `CLOCK_MONOTONIC_RAW` nanosecond timeline (`0 .. wall_ns`):

1. **`GATEWAY_SCHED`**: HTTP parse, template render (`dsv41_chat`), BPE tokenize, `5 ms` batch coalesce wait, slot queue wait, Radix KV `.rkv`/`.swa` restore, `.airs` swap, SSE detokenize/flush.
2. **`GPU_COMPUTE` (`stream`)**: Calibrated via timing-enabled `HipEvent` pairs relative to step-start anchor event: `embed`, `engram_proj`, `hc_pre_attn`, `mla_swa_indexer_attn`, `moe_router_buckets`, `moe_gpu_bank_b`, `moe_gpu_bank_a_mxfp4`, `moe_pcie_compute`, `moe_shexp`, `lm_head_screen_rescore`, `dspark_draft`.
3. **`PCIE_SDMA` (`h2d_stream` + Syncs)**: `pci_h2d_expert_xfer` (GTT zero-copy vs DDR5 staged), `vram_d2d_promo` (`ClassLRU`), `d2h_sync_stall` (`d2h_ev.synchronize()`), `step_end_sync`.
4. **`HOST_CORE0`**: Kernel launch dispatch, `ClassLRU` + PCIe/CPU split-join planning, `OASD-5` / grammar / top-k sampling, and Core 0 `PinnedPool` work-stealing participation.
5. **`CPU_AVX512` (`Cores 1..=7` + `14..=15`)**: `PinnedPool` active compute (**Phase 1a** ready DDR5/GTT vs **Phase 1b** post-NVMe cold), per-core `busy_ns`, `barrier_skew_ns` (straggler imbalance), and `spin_idle_ns`.
6. **`NVME_IO` (`nvme0n1` & `nvme1n1` `io_uring` + Engram `pread64`)**: Total async I/O flight window vs **`wait_cold` exposed stall** (time CPU actually blocked inside `dio.wait_batch()`).

### Golden Rule of Optimization: **Only Optimize the Exposed Critical Path!**
- Every component reports:
  - `active_ms`: Total time busy.
  - `overlapped_ms`: Time hidden underneath parallel work on another lane.
  - **`exposed_critical_ms`**: Wall-clock time where **nothing else could advance** until this component finished.
- *Example*: If `GPU_COMPUTE` MoE Bank A+B+ShExp takes `320 µs` on layer `il` while `CPU_AVX512` missed experts take `580 µs`, shaving `50 µs` off GPU Bank B saves **`0 µs`** of wall time (GPU was already waiting `260 µs` for CPU `h_cpu_moe` + `k.add`!), whereas shaving `100 µs` off CPU missed experts saves the full **`100 µs/layer = 4.0 ms/step`**!

---

## 2. Bottleneck Class → Root Cause → Concrete Action Matrix

| Classifier Finding | What the Trajectory Shows | Highest-ROI Engineering Levers |
| :--- | :--- | :--- |
| **`GPU_STARVED_BY_CPU_MOE`** | `GPU_COMPUTE` idle gap before `k.add(sub_out, h_cpu_moe)` while `CPU_AVX512` is on the critical path | 1) Shift more ready GTT/DDR5 experts onto idle `PCIE_SDMA` (`run_regime_b_dual_engine_missed` cost weights); 2) Optimize `vec_dot2_multi_q8_fast` or multi-tile expert parallelization in `airig-cpu`; 3) Improve `ClassLRU` CRF / Bank A hit rate so fewer misses reach CPU. |
| **`CPU_STARVED_BY_NVME_IO`** | High `wait_cold` stall inside `moe_ffn_cpu_missed_aos_clamped_async_cold` (`exposed_io_ratio > 0.25`) | 1) Upgrade `IoUringDirectRing` on Linux 7.0 (`SINGLE_ISSUER \| DEFER_TASKRUN`, `REGISTER_BUFFERS`, `REGISTER_FILES`); 2) Tune `Dsv41DecodeTailCache` high-value retention / victim policy; 3) Shift ready DDR5 misses from CPU to PCIe only up to `nvme_us`, keeping CPU busy during NVMe flight; 4) Check `5:1` `nvme0n1` vs `nvme1n1` tail skew. |
| **`CORE_LOAD_IMBALANCE`** | `max_core_busy / mean_core_busy > 1.30` or high `barrier_skew_ns` in `PinnedPool` | Subdivide missed-expert CPU jobs into `(expert_group, row_tile)` work units (e.g., 2–4 row chunks per expert when `unique_cpu_misses < 16`) so all 8 cores finish simultaneously instead of 1–2 straggler cores holding the barrier. |
| **`PCIE_CPU_SPLIT_IMBALANCE`** | `PCIE_SDMA` + `moe_pcie_compute` consistently finishes `>> 80 µs` earlier or later than `CPU_AVX512` | Recalibrate the analytical µs/MiB coefficients (`38`, `35`, `14`, `27`, `120`) in `run_regime_b_dual_engine_missed` against measured trajectory GB/s, or increase `REGIME_B_MAX_PCI_EXPS` if GTT zero-copy bandwidth has slack. |
| **`HOT_LAYER_MISS_SPIKE`** | Specific layers `il` have much lower VRAM hit % or disproportionate NVMe cold reads | Inspect per-layer `ClassLRU` slot allocation, `CRF` decay/promotion thresholds (`min_crf`, `max_promo`), or cross-layer VRAM budget distribution (preserving `>= 380` Bank A `MXFP4`). |
| **`DSPARK_OVERDRAFT_WASTE`** | High `drafts_proposed` at positions `3..4` with `< 20%` accept rate and heavy cold NVMe/CPU misses on rejected tokens | Tune `OASD-5` per-position confidence floor (`oasd_min_p` curve across draft index `0..4`) or `d_5` unlock threshold (`0.48`) — always checking net `tok/s` (`accepted_tokens / step_ms`) AND greedy parity! |
| **`HOST_GPU_SYNC_BUBBLE`** | Elevated `d2h_sync_stall` (`d2h_ev.synchronize()`) or host dispatch gap between kernels | Delay `d2h_ev.synchronize()` until *after* enqueueing all independent GPU work (Bank B, Bank A, `moe_reduce_topk`, Shared Expert), minimize host allocations (`Vec::new()` inside 40-layer loop!), and keep Core 0 pinned cleanly. |
| **`PREFILL_SLAB_BOTTLENECK`** | During `32K` Mega-Slab prefill, `COLD_HOST_SLOTS` lookahead stalls GPU WMMA or attention/MLA dominates | Check `start_lookahead_for_next_layer` NVMe overlap, BF16 WMMA tile throughput (`rocprofv3`), MLA/Indexer prefill kernel occupancy, or Radix KV `.rkv` disk write/read serialization. |
| **`IRQ_CORE_SPILL` / `MEMORY_SWAP`** | `VmSwap > 0`, `CPU 1..7` showing `%irq`/`%iowait`, or GPU clock throttling | Flag host `sys/rig-tune.sh --check` anomaly or reduce transient scratch allocations so `VmRSS + GTT` never triggers Linux reclaim. |

---

## 3. Roofline Back-of-the-Envelope Formulas (`gigachad`)

Always include one of these calculations in `submit_candidate_experiment`:
- **VRAM Bandwidth Bound (`640 GB/s`)**: $t_{\min} = \text{Bytes} / 640\text{e}9$ (e.g., `7.57 GiB` `Q8_0` dense trunk across 40 layers = `11.8 ms` minimum at 100% BW; `3.85 GiB` `DSpark` = `6.0 ms`).
- **PCIe 4.0 x16 SDMA Bound (`~26.5 GB/s`)**: `1 MiB` expert transfer $\approx 37.7\ \mu\text{s}$ + `~25–35 µs` launch/sync overhead.
- **Zen 4 Single-CCD DDR5 Bound (`~40 GB/s` uncached / `~82 GB/s` L3-warm)**: `1 MiB` missed expert across `P` verify tokens $\approx 25\ \mu\text{s}$ memory floor + VNNI compute.
- **Dual-NVMe `O_DIRECT` Bound (`~8.5 GB/s` striped, `~65–110 µs` device latency)**: `1` cold expert (`~1.5–4.5 MiB` by quant) $\approx 180–500\ \mu\text{s}$ unless hidden under Phase 1a DDR5 + GPU Bank A/B compute!
