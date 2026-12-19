# AMD Zen 4 (`Ryzen 7 7700`) AVX-512 & Thread-Pool Engineering Playbook

Cross-referenced against **AMD Software Optimization Guide for AMD Family 19h Processors (Zen 4)** and live `lscpu` capabilities on `gigachad`.

---

## 1. Ryzen 7 7700 Microarchitecture & Cache Topology

- **Single-CCD Advantage**: All 8 physical cores (`0..=7`, SMT siblings `8..=15`) live on **one CCD** sharing a unified **`32 MiB` L3 cache** — zero cross-CCD Infinity Fabric latency penalties.
- **Per-Core Caches**: `32 KiB` L1d (`8-way`, 64 B line, 4–5 cycle latency, 3×256-bit load pipes/cycle), `1 MiB` L2 (`8-way`, ~14 cycle latency).
- **Double-Pumped 256-bit AVX-512 Execution**:
  - Zen 4 executes 512-bit ZMM instructions natively as **1 single macro-op occupying the 256-bit execution datapath for 2 cycles** — zero frequency downclocking!
  - Why 512-bit ZMM beats 256-bit YMM in `crates/airig-cpu/src/kernels.rs`: **32 ZMM architectural registers (`zmm0..zmm31`)** hold complete LUTs, biases, and multi-token accumulators (`P=1..=5`) in registers without stack spills, while halving front-end instruction decode pressure.
- **Verified Instruction Extensions on `gigachad`**:
  `avx512f`, `avx512bw`, `avx512dq`, `avx512vl`, **`avx512vnni`** (`vpdpbusd`, `vpdpwssd`), **`avx512vbmi`** (`vpermb`, `vpermi2b`), **`avx512_vbmi2`** (`vpexpandb`, `vpshrdv*`), **`avx512_bf16`** (`vdpbf16ps`), **`avx512_bitalg`** (`vpshufbitqmb`, `vpopcntb/w`), **`avx512_vpopcntdq`**, **`gfni`** (`vgf2p8affineqb`), `bmi1`, `bmi2` (`pext`/`pdep` — note: Zen 4 has **hardware single-cycle `pext`/`pdep`**, unlike Zen 1/2!), `fma`.
  - Feature detection is cached once in an `AtomicU8` via `has_avx512_vnni_bmi2()`.

---

## 2. Core Pinning & `PinnedPool` Mechanics (`crates/airig-cpu/src/pool.rs`)

- **Core Assignment Invariant**:
  - `CPU 0`: `"airig-engine-worker"` host HIP dispatch + `PinnedPool` work-stealing participant (`pin_host_dispatch_thread()` during decode; `unpin_host_dispatch_thread()` `0..16` during large prefill).
  - `CPUs 1..=7` (+ SMT siblings `9..=15` in affinity mask): 7 dedicated `PinnedPool` workers (`SPIN_ITERS = 30_000_000` spin-then-park on `Condvar`).
  - `CPU 8` (SMT sibling of Core 0): Dedicated to `amdgpu` PCIe MSI interrupts (`sys/rig-tune.sh`) so GPU completion IRQs never preempt AVX-512 workers on Cores `1..=7`.
  - `CPUs 14, 15`: Used by `Qwen4Exp` `ColdMoeGpu::packer_pool` 3-thread SMT packer alongside Core 0.
- **Work-Stealing Granularity & Barrier Skew**:
  - `PinnedPool::dispatch` uses `next_item.fetch_add(1, Relaxed)`. If `total_items` is small and indivisible by 8 (e.g., `9` missed experts → 1 core runs 2 experts while 7 cores run 1 and spin at the barrier for `~50%` waste!), breaking work items into finer tiles (e.g., `(expert, row_tile)` chunks such as 4 or 8 tiles per expert while keeping activation `BlockQ8F` quantized once in L1d!) can eliminate **straggler barrier skew (`CORE_LOAD_IMBALANCE`)**! Always verify L2/L3 cache locality and output reduction overhead with `airig-cpu` microbenchmarks first.

---

## 3. Proven Zen 4 Quantized Dot-Product Rules (`crates/airig-cpu/src/kernels.rs`)

1. **Zero Store-to-Load Forwarding (STLF) Stalls**:
   - Zen 4 checks linear address bits `[11:0]` and store/load width matching for STLF and Predictive Store Forwarding (PSF). Writing unpacked bytes/ints via scalar stores into a stack `[u8; 32]` or `[i32; 8]` array and immediately reloading via `_mm256_loadu_si256` / `_mm512_loadu_si512` triggers a **non-forwardable STLF stall (~15–20 cycles per block!)**.
   - **Rule**: Keep all LUT unpacking strictly inside SIMD/GPR registers (`pack_u64x8_from_lut` → `_mm512_set_epi64`, `pack_u32x16_from_lut`, `_mm512_shuffle_epi8`, `vpermb`, or BMI2/SWAR `KSIGNS_IQ2XS`). Verify zero STLF regressions with `perf stat` (`LsBadStatus2` / `stli_other` if checking PMU).
2. **1-Cycle In-Lane `vpshufb` for 4-Bit Quants (`MXFP4`, `IQ4_NL`, `IQ4_XS`)**:
   - `_mm512_shuffle_epi8` operates within each 128-bit lane in **1 cycle** (faster and lower port pressure than cross-lane `vpermb`). Replicate the 16-byte non-linear 4-bit LUT (biased by `+16` so values are unsigned `u8` for `vpdpbusd`!) across all four 128-bit lanes of a ZMM register, and subtract the balanced `-16 * a.sum` across all 8 `i32` lanes per super-block. Achieves **`82.34 GB/s`** on `[5120×2304]` `MXFP4`.
3. **Weight-Stationary Multi-Token VNNI (`vec_dot2_multi_q8_fast::<1..=5>`)**:
   - During speculative verify (`nt = 1 + spec_k <= 6`), multiple tokens often route to the same hot DDR5/GTT expert (especially `gate` + `up` sharing the exact same input activation `x_q8`!).
   - Streaming each expert's weight cache line from DDR5 (`~37–48 GB/s` GMI3 bottleneck) **once** and executing `P` register-resident `vpdpbusd` accumulations cuts per-token time from `131.1 µs` (`P=1`) → **`52.0 µs` (`P=5`)** on `IQ2_XXS` (`121.9 µs` on `MXFP4`).
4. **Rust `#[target_feature]` Inlining Rule**:
   - `rustc` rejects `#[inline(always)]` on `#[target_feature(enable = "...")]` functions with a hard compile error. Always annotate `#[target_feature]` helpers with `#[inline]`, or keep inner hot loops inside a single outer `#[target_feature]` entry function so LLVM inlines freely without target-feature boundary barriers!
