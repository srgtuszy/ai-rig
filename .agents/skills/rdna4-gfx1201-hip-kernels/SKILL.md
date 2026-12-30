---
name: rdna4-gfx1201-hip-kernels
description: Author, port, compile, and benchmark standalone AMD RDNA4 (gfx1201, Radeon AI PRO R9700) HIP C++ kernels with Wave32 reductions, XOR-swizzled <=16 KiB LDS, SWDEV-532959-safe FP8 E4M3, Wave32 WMMA v2, zero-spill HSACO ELF checks, and live R9700 hipEventElapsedTime verification.
---

# RDNA4 (`gfx1201`) HIP Kernel Authoring & Verifier

Use this skill whenever writing, optimizing, reviewing, or porting standalone HIP C++ GPU kernels for the AMD Radeon AI PRO R9700 (`gfx1201`, ROCm 7.2.4), including kernels in `crates/airig-hip/kernels/gfx1201_ops.hip` or kernels adapted from public datasets such as `amd/AIG-Datasets` (`v0.2/hip-to-hip`).

## Quick Use

- In AI-Rig web chat or Pi, load this skill with `{"name":"rdna4-gfx1201-hip-kernels"}` and read `references/gfx1201-patterns.md` for copy-ready Wave32, XOR-LDS, FP8, and WMMA v2 templates.
- Verify any standalone `kernel.hip` (plus optional `harness.cpp` micro-benchmark) with:
  ```bash
  python3 .agents/skills/rdna4-gfx1201-hip-kernels/scripts/verify_gfx1201_hip.py \
    --kernel kernel.hip \
    --harness harness.cpp \
    --require-symbol my_kernel_f32 \
    --max-lds 16384 \
    --max-rel-l2 1e-4 \
    --min-speedup 1.5
  ```
- Run the 6-kernel RDNA4 self-test suite (`HIP01..HIP06`, `< 16 MiB` VRAM, safe alongside a running `:8091` server) or materialize working templates with:
  ```bash
  python3 .agents/skills/rdna4-gfx1201-hip-kernels/scripts/selftest_gfx1201.py
  python3 .agents/skills/rdna4-gfx1201-hip-kernels/scripts/selftest_gfx1201.py --dump-dir /tmp/gfx1201_templates
  ```
- Extract, profile, rebuild, and differentially benchmark single-kernel RDNA4 AMDGCN `.s` assembly (`AsmEvo`-style post-lowering hot-window optimization against an untouched `K0.hsaco` binary oracle) with:
  ```bash
  python3 .agents/skills/rdna4-gfx1201-hip-kernels/scripts/asmevo_gfx1201.py extract --hip kernel.hip --kernel my_kernel_f32 --out-dir /tmp/asmevo_work
  python3 .agents/skills/rdna4-gfx1201-hip-kernels/scripts/asmevo_gfx1201.py profile --asm /tmp/asmevo_work/my_kernel_f32.k0.s
  python3 .agents/skills/rdna4-gfx1201-hip-kernels/scripts/asmevo_gfx1201.py rebuild --cand-s /tmp/asmevo_work/my_kernel_f32.cand.s --out-hsaco /tmp/asmevo_work/my_kernel_f32.cand.hsaco --kernel my_kernel_f32 --k0-json /tmp/asmevo_work/my_kernel_f32.k0.json
  python3 .agents/skills/rdna4-gfx1201-hip-kernels/scripts/asmevo_gfx1201.py eval --k0-hsaco /tmp/asmevo_work/my_kernel_f32.k0.hsaco --cand-hsaco /tmp/asmevo_work/my_kernel_f32.cand.hsaco --kernel my_kernel_f32 --driver driver.cpp
  ```

## Mandatory RDNA4 (`gfx1201`) Silicon Rules

1. **Wave32 Execution (`warpSize == 32`) & Zero-LDS VALU DPP Reductions**:
   - Start warp reductions at `offset = 16`. Prefer descending `v_permlanex16_b32` (`0x76543210u, 0xfedcba98u` with `"=&v"` earlyclobber) + `v_add_f32_dpp row_xmask:{8,4,2,1}` (`0` `ds_bpermute_b32` LDS traffic, `0` `s_wait_dscnt`, and `0`-ULP IEEE-754 tree-order parity vs `__shfl_xor`).
   - Never use Wave64 `offset = 32` or `blockDim.x / 64` warp counts (`verify_gfx1201_hip.py` rejects Wave64 shuffles).
2. **Zero Register Spills & `<= 16,384 B` Static LDS**:
   - Keep `.private_segment_fixed_size == 0`, `.vgpr_spill_count == 0`, and `.sgpr_spill_count == 0` in AMDGPU ELF notes.
   - Keep static `__shared__` memory `<= 16,384` bytes per workgroup to preserve `>= 4` WG/WGP occupancy.
   - Use XOR column swizzling (`tile[row][col ^ (row & 31)]`) instead of `+1` column padding (`[64][65]`) when near `16 KiB`.
3. **Native RDNA4 Wave32 WMMA v2 (`16x16x16`)**:
   - Never call CDNA/MI300 `__builtin_amdgcn_mfma_*`.
   - Use `__builtin_amdgcn_wmma_f32_16x16x16_{f16,bf16}_w32_gfx12`, `__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12`, or `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12`.
   - Remember output `acc[0..7]` is **column-distributed**: `col = lane & 15` and `row(j) = ((lane >> 4) * 8) + j`.
4. **Compiler & Precision Bugs to Avoid**:
   - Guard all `gfx12`-only intrinsics with `#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)` so `hipcc`'s host x86 parse pass compiles cleanly.
   - Never call `__builtin_amdgcn_cvt_pk_f32_fp8` (ROCm LLVM bug `SWDEV-532959`); use single-element `__builtin_amdgcn_cvt_f32_fp8(u32, byte_sel)`.
   - Guard inverse-`amax` quantization scales with `amax > 1e-30f` (never `> 0.0f`, which overflows subnormals to `+Inf` and produces `NaN`).
   - Run `8` warmup launches + `hipDeviceSynchronize()` before `hipEventRecord` so R9700 dynamic SMU clock ramp does not skew micro-benchmarks.

## Bundled Files

- `scripts/verify_gfx1201_hip.py` — Standalone `hipcc --genco -O3 -Werror` compiler, `clang-offload-bundler` + `llvm-readelf --notes` Wave32/spill/LDS gate, `llvm-objdump` ISA checker, and live GPU `REL_L2` + `SPEEDUP` harness runner.
- `scripts/asmevo_gfx1201.py` — `AsmEvo`-style RDNA4 `gfx1201` AMDGCN `.s` single-kernel extractor (`.rodata` LUTs + `.amdgpu_metadata`), basic-block wait/VOPD/DPP profiler, register-rescanning `.hsaco` rebuilder (`~80 ms`), and paired `K0` vs `K'` differential-equivalence + interleaved A/B `hipEventElapsedTime` evaluator.
- `scripts/selftest_gfx1201.py` — 6-kernel RDNA4 verification suite (`HIP01` RMSNorm+SiLU, `HIP02` XOR-swizzled transpose, `HIP03` `Q8_0` GEMV, `HIP04` FP8 E4M3 dot, `HIP05` online softmax, `HIP06` FP16 WMMA v2) and template generator.
- `references/gfx1201-patterns.md` — Copy-ready RDNA4 C++ building blocks and `amd/AIG-Datasets` (`gfx942` → `gfx1201`) porting checklist.
- Also cross-reference repo-level `knowledge/rdna4_gfx1201_playbook.md` and `crates/airig-hip/kernels/gfx1201_ops.hip` when editing engine kernels.
