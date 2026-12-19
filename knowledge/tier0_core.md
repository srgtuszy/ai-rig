# AI-Rig Tier 0 Engineering Core (Frozen Prefix Reference)

> **Prefix Invariance Note**: Keep this document stable so DeepSeek-V4.1's persistent `128`-token NVMe Radix KV (`dsv41_radix_kv_v1`) hits at `100%` across autonomous iterations and interactive `pi` sessions.

---

## 1. Host `gigachad` Verified Hardware Roofline Card

| Subsystem | Exact Hardware & OS Spec | Measured / Official Ceiling | AI-Rig Architectural Mapping |
| :--- | :--- | :--- | :--- |
| **GPU Compute** | **AMD Radeon AI PRO R9700** (`gfx1201`, RDNA 4, ROCm `7.2.4`) | `64 CUs` (`32 WGPs`), **Wave32**, `~47.8 TFLOPS` FP32 / `~95.7 TFLOPS` FP16/BF16, `300 W` PPT0 (`110 °C` edge / `108 °C` VRAM slowdown) | All dense `Q8_0` GEMMs, FP8 MLA+Indexer+SWA, `ScreenedLmHead` 2-bit `iu8` WMMA, `DSpark`, `H-AREX` Bank A (`MXFP4` `iu8` WMMA) + Bank B (`ClassLRU`) |
| **GPU Memory & Cache** | `32,624 MiB` GDDR6 (`256-bit`) + `64 MiB` Infinity Cache + **`128 KiB` LDS/WGP (`64 KiB/CU`, 32 banks × 4 B)** | **`640 GB/s`** peak VRAM BW; static LDS `<= 16,384 B` gives `4 WG/CU` (`8 WG/WGP`) | `7,569 MiB` `Q8_0` dense + `18,217 MiB` MoE (`380` Bank A `MXFP4` + `~1,260–1,364` Bank B) + `3,851 MiB` `DSpark` + `1,716 MiB` `256K` FP8 KV + `>= 512 MiB` free |
| **PCIe / GTT Bus** | Device PCIe Gen 5 capable, motherboard link active at **`16.0 GT/s × 16` (PCIe 4.0 x16)**; `54 GiB` TTM GTT cap | **`~26.5 GB/s`** practical H2D SDMA (`~38 µs/MiB`) | Driver-owned GTT `PinnedHostBuffer` `Dsv41DecodeTailCache` (`12.79 GiB` / `1,440` slots) + Regime B `h2d_stream` up to 6-expert bank-planar split-join |
| **CPU & Caches** | **AMD Ryzen 7 7700** (`1 CCD`, `8C / 16T` Zen 4, `performance` governor) | `32 KiB` L1d/core, `1 MiB` L2/core, `32 MiB` shared L3; double-pumped 256-bit AVX-512 (`VNNI`+`VBMI`+`VBMI2`+`BF16`+`BMI2`) | `Core 0`: Host HIP dispatch + steal; `Cores 1..=7`: `PinnedPool` AVX-512 MoE; `CPU 8`: `amdgpu` MSI IRQ isolation; `CPUs 14..=15`: SMT packer |
| **DDR5 / GMI3** | `64 GiB` DDR5-6000 CL30 (`VmSwap = 0`, `swappiness = 1`, THP `madvise`) | Single-CCD GMI3 read **`~37–48 GB/s`** uncached DDR5; **`82.34 GB/s`** hot/cached 4-bit `vpshufb` VNNI | `37.28 GiB` (`3,814–3,837` static warm experts) + `12.79 GiB` GTT tail cache; multi-token weight-stationary `vec_dot2_multi_q8_fast::<1..=5>` |
| **Dual NVMe** | `nvme0n1` (Kingston `SFYRDK2000G` 2TB) + `nvme1n1` (Micron `2400` 512GB), Linux `7.0.0-44-generic` | Combined **`~8.0–9.5 GB/s`** sequential `O_DIRECT` (`~5:1` striped bandwidth ratio) | `5:1` 4K-aligned cold sidecar (`86.5–217.6 GiB`) via `IoUringDirectRing` 1 MiB SQEs + `fetching_mask` Phase 1a/1b CPU overlap; persistent `.rkv`/`.swa` Radix KV |

---

## 2. Non-Negotiable Goal Contract & Silicon Invariants

1. **Goal**: Maximize **decode `tok/s`** (cold/warm `spec_k=4` `OASD-5` + SSE `｜DSML｜`) and **prefill `tok/s` / TTFT** (`32K` BF16 Mega-Slab + Radix KV) **while strictly preserving strongest model quants**:
   - Never downgrade `H-AREX`'s `100% Q8_0 + F32` dense trunk (`~7,569 MiB`), never reduce pinned Bank A native `MXFP4` experts (`>= 380`), never weaken `ScreenedLmHead` exact Top-512 rescoring, never regress held-out `deepseek41_fidelity` PPL (`<= baseline + 0.01`), and preserve exact greedy `spec_k=4 == spec_k=0` parity.
2. **RDNA4 LDS & Precision**: Keep static LDS `<= 16,384 B` and `0` scratch spills (`inspect_hsaco`). Keep `moe_wmma_down_iu8_4bit_impl` restricted to clamped `QT_MXFP4` (`limit = 10`), leaving unclamped `IQ4_NL`/`IQ4_XS` `down` on BF16 WMMA.
3. **RDNA4 Loads & FP8**: Keep contiguous scalar `reg_v[12]` loads in `hc_post_combine_rmsnorm_f32` (strided `float4` regressed `+11.6 ms`). Always decode FP8 E4M3 via single-element `__builtin_amdgcn_cvt_f32_fp8` (never `__builtin_amdgcn_cvt_pk_f32_fp8`, ROCm bug `SWDEV-532959`). Keep `nt > 256` guard in `dsv41_store_kv_fp16` and 512-elem bitonic sort in `dsv41_radix_topk_i32`.
4. **Zen 4 Zero-Stall SIMD**: Never scalar-store to a stack array and vector-reload (`_mm256_loadu_si256`) — causes severe Zen 4 Store-to-Load Forwarding (STLF) stalls. Use `#[inline]` (never `#[inline(always)]`) on `#[target_feature]` functions.
5. **GTT & Memory Cleanliness**: Back `Dsv41DecodeTailCache` with driver-owned `PinnedHostBuffer` (`hipHostMalloc`), not multi-BO `hipHostRegister` (`userptr`, which adds `+3.7 ms` KFD MMU-notifier stall on `munmap` before `fork_session`). Keep `free_vram_mb >= 512`, `VmSwap == 0`, `fork_latency_us < 2000`, and `0` compiler warnings across the workspace.
6. **Single HIP Thread**: `EngineBackend` lives solely on `"airig-engine-worker"`; `/v1/status`, `/health`, `/metrics`, and `/v1/trajectories*` must stay lock-free / non-blocking to the GPU thread.

---

## 3. Six-Step Scientific Optimization Protocol

Never guess or bundle multiple speculative changes. Every optimization iteration must follow:

1. **Inspect Trajectory Evidence**: Use `inspect_trajectories` and `query_trajectory_detail` to identify the **exposed critical-path blocker** (`exposed_critical_ms`), not an already-hidden overlapped component.
2. **Compute Roofline Upper Bound**: Calculate exact bytes moved or FLOPs divided by hardware ceiling ($\Delta t_{\max} = \text{Bytes}_{\text{saved}} / \text{BW}$ or $\text{Stall}_{\mu\text{s}/\text{layer}} \times 40$). Reject any idea whose theoretical ceiling is `< 1.5%` end-to-end.
3. **Check Prior Experiments & Playbooks**: Query `search_rig_knowledge` across `experiments.jsonl`, `lessons_from_git_history.md`, and `official_reference_audit.md` so known regressions are never retried.
4. **Apply One Minimal Isolated Change**: Touch the smallest possible code surface (1 hypothesis per run) inside the isolated worktree using `code_intel` to verify exact Rust ↔ HIP ↔ HSACO call boundaries.
5. **Verify Static & CPU Gates First (Zero GPU Contention)**: Run `inspect_hsaco` (when `.hip` changes: verify `LDS <= 16,384 B`, `scratch == 0`, VGPR delta) and `run_cpu_checks` (`cargo --offline --locked`, 0 warnings, CPU/router/grammar tests).
6. **Submit to Trusted GPU Gauntlet & Record Lesson**: Submit via `submit_candidate_experiment` for `N=3` profiled benchmarking + quant/fidelity verification, then record the exact causal takeaway in `experiments.jsonl` regardless of pass or fail.
