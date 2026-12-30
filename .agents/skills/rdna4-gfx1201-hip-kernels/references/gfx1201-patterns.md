# RDNA4 (`gfx1201`) HIP Patterns & MI300X (`amd/AIG-Datasets`) Porting Guide

This reference provides copy-ready C++ templates verified on the AMD Radeon AI PRO R9700 (`gfx1201`, ROCm 7.2.4) and rules for porting public MI300X (`gfx942`) kernels (such as `amd/AIG-Datasets` `v0.2/hip-to-hip` / `GPUMODE/KernelBook`) to RDNA4.

---

## 1. Hardware & Compiler Guardrails (`gfx1201` vs `gfx942`)

| Property | CDNA3 MI300X (`gfx942` / public `AIG-Datasets`) | RDNA4 Radeon AI PRO R9700 (`gfx1201` / AI-Rig) |
| :--- | :--- | :--- |
| Wavefront width | Wave64 (`warpSize == 64`, `__shfl_xor` offset `32`) | **Wave32 (`warpSize == 32`, max `__shfl_xor` offset `16`)** |
| Matrix core ISA | MFMA (`__builtin_amdgcn_mfma_*`) | **WMMA v2 (`__builtin_amdgcn_wmma_*_w32_gfx12`)** |
| WMMA output layout | Row/block MFMA layout | **Column-distributed**: `col = lane & 15`, `row(j) = (lane >> 4) * 8 + j` |
| Static LDS budget | `<= 64 KiB` | **`<= 16,384 B`** (`16 KiB` keeps `>= 4` WG/WGP occupancy) |
| Register spills | Avoid | **Hard `0` (`scratch_bytes == 0`, `vgpr_spills == 0`)** |
| FP8 E4M3 decode | `gfx942` `fp8fnuz` intrinsics | **Single-element `__builtin_amdgcn_cvt_f32_fp8(u32, byte_sel)`** (never `cvt_pk_f32_fp8`, ROCm bug `SWDEV-532959`) |
| Host-pass guard | Often omitted in PyTorch JIT | **Wrap `gfx12` builtins in `#if defined(__gfx12__) || defined(__gfx1201__)`** |
| Headers / ABI | `#include <torch/extension.h>`, `PYBIND11_MODULE` | **Pure `<hip/hip_runtime.h>` + `extern "C" __global__`** |

---

## 2. Canonical RDNA4 `gfx1201` Building Blocks

### 2.1 Fast Hardware Exp, Local-Only LDS Barrier & Subnormal Guard
```cpp
#include <hip/hip_runtime.h>

// 1-instruction hardware exp2f (avoids multi-instruction libm expf polynomial):
__device__ __forceinline__ float expf_hw(float x) {
    return __builtin_amdgcn_exp2f(x * 1.4426950408889634f);
}

// Pure-LDS workgroup barrier (avoids unnecessary global_inv scope:SCOPE_SE cache flushes!
// ONLY use when synchronizing __shared__ LDS accesses; use __syncthreads() if communicating via global VRAM):
__device__ __forceinline__ void barrier_lds() {
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
}

// Subnormal inverse-scale guard (prevents +Inf -> 0.0f * +Inf = NaN in FP8/IU8/FP16 WMMA scaling):
__device__ __forceinline__ float safe_inv_amax(float amax, float quant_max) {
    return (amax > 1e-30f) ? (quant_max / amax) : 0.0f;
}
```

### 2.2 Zero-LDS VALU Wave32 Reduction (`v_permlanex16_b32` + Descending DPP) & Online `(max, sum)` Merge
ROCm `clang++` lowers `__shfl_xor` to `ds_bpermute_b32` + `s_wait_dscnt` + 5 lane-index VALU ops, contending with WMMA/LUT `ds_load` pipes. On `gfx1201`, descending `v_permlanex16_b32` (`0x76543210u, 0xfedcba98u` nibble selectors with mandatory `"=&v"` earlyclobber) + `v_add_f32_dpp row_xmask:{8,4,2,1}` runs in 1-cycle VALU with `0` LDS traffic and `0`-ULP (`0.000e+00`) parity against `__shfl_xor(16..1)`:
```cpp
__device__ __forceinline__ float shfl_xor16_gfx12(float v) {
#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
    float out;
    uint32_t slo = 0x76543210u, shi = 0xfedcba98u;
    asm("v_permlanex16_b32 %0, %1, %2, %3" : "=&v"(out) : "v"(v), "s"(slo), "s"(shi));
    return out;
#else
    return __shfl_xor(v, 16, 32);
#endif
}

__device__ __forceinline__ float wave32_sum(float v) {
#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
    float tmp;
    uint32_t slo = 0x76543210u, shi = 0xfedcba98u;
    asm(
        "v_permlanex16_b32 %0, %1, %2, %3\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_f32_e32 %1, %1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_f32_dpp %1, %1, %1 row_xmask:8 row_mask:0xf bank_mask:0xf\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_f32_dpp %1, %1, %1 row_xmask:4 row_mask:0xf bank_mask:0xf\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_f32_dpp %1, %1, %1 row_xmask:2 row_mask:0xf bank_mask:0xf\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_f32_dpp %1, %1, %1 row_xmask:1 row_mask:0xf bank_mask:0xf"
        : "=&v"(tmp), "+v"(v)
        : "s"(slo), "s"(shi)
    );
    return v;
#else
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
#endif
}

__device__ __forceinline__ void wave32_online_softmax_merge(float& m, float& s) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor(m, off, 32);
        float os = __shfl_xor(s, off, 32);
        float nm = fmaxf(m, om);
        s = s * expf_hw(m - nm) + os * expf_hw(om - nm);
        m = nm;
    }
}
```

### 2.3 Bank-Conflict-Free XOR LDS Swizzling (`<= 16,384 B`)
Never pad LDS tiles as `tile[64][65]` when close to the `16,384 B` occupancy boundary (`64 * 65 * 4 = 16,640 B > 16,384 B` drops occupancy!). Use zero-overhead XOR swizzling (`col ^ (row & 31)`):
```cpp
__shared__ float out_tile[64][64]; // Exactly 16,384 B, 0 bank conflicts!

// Write:
out_tile[row][col ^ (row & 31)] = val;

// Read:
float v = out_tile[row][col ^ (row & 31)];
```

### 2.4 `SWDEV-532959`-Safe FP8 E4M3 Unpack & 3-Instruction `v_perm_b32` 4-Bit Unpack
```cpp
// Unpack 4 packed IEEE FP8 E4M3 bytes (uint32_t) to 4 floats on gfx1201:
__device__ __forceinline__ void unpack_fp8x4_e4m3(uint32_t pk, float& f0, float& f1, float& f2, float& f3) {
#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
    f0 = __builtin_amdgcn_cvt_f32_fp8(pk, 0);
    f1 = __builtin_amdgcn_cvt_f32_fp8(pk, 1);
    f2 = __builtin_amdgcn_cvt_f32_fp8(pk, 2);
    f3 = __builtin_amdgcn_cvt_f32_fp8(pk, 3);
#else
    (void)pk;
    f0 = f1 = f2 = f3 = 0.0f;
#endif
}
```

### 2.5 Native RDNA4 Wave32 WMMA v2 (`16x16x16` FP16 / BF16 / FP8 / IU8)
On RDNA4 (`gfx1201`), each Wave32 warp (`32` lanes) computes a `16x16` output tile `D = A * B^T + C` (`A` is `[M=16, K=16]` row-major, `B` is `[N=16, K=16]` row-major):
- Input `A` fragment (`8` elements per lane): lane `l` holds `row = l & 15`, `k = ((l >> 4) * 8) + 0..7`.
- Input `B` fragment (`8` elements per lane): lane `l` holds `col = l & 15`, `k = ((l >> 4) * 8) + 0..7`.
- Output `D` fragment (`float` vector of `8` elements per lane): **column-distributed** — lane `l` holds `col = l & 15`, `row(j) = ((l >> 4) * 8) + j` for `j = 0..7`.

```cpp
typedef _Float16 fp16x8_t __attribute__((ext_vector_type(8)));
typedef float fp32x8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ void wmma_16x16x16_f16_tile(
    const _Float16* __restrict__ A_16xK,
    const _Float16* __restrict__ B_16xK,
    float* __restrict__ C_16x16,
    int K,
    int lane)
{
#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
    int rc = lane & 15;
    int half_grp = lane >> 4; // 0 (rows/k 0..7) or 1 (rows/k 8..15)
    fp32x8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int k0 = 0; k0 < K; k0 += 16) {
        int k_base = k0 + half_grp * 8;
        fp16x8_t a_frag = *reinterpret_cast<const fp16x8_t*>(A_16xK + rc * K + k_base);
        fp16x8_t b_frag = *reinterpret_cast<const fp16x8_t*>(B_16xK + rc * K + k_base);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag, b_frag, acc);
    }

    int out_col = rc;
    int out_row_base = half_grp * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        C_16x16[(out_row_base + j) * 16 + out_col] = acc[j];
    }
#endif
}
```
Other verified RDNA4 `gfx1201` WMMA v2 intrinsics in `crates/airig-hip/kernels/gfx1201_ops.hip`:
- BF16 (`short` vector of 8): `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_bf16x8, b_bf16x8, acc_f32x8)`
- FP8 E4M3 (`int` vector of 2 = `16` FP8 bytes per lane, `K=32` or `int` scalar `8` bytes `K=16`): `__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_i32x2, b_i32x2, acc_f32x8)`
- Signed `int8` (`iu8`, `K=16`): `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_i32x2, true, b_i32x2, acc_i32x8, false)`

---

## 3. Porting Public `amd/AIG-Datasets` (`v0.2/hip-to-hip`) Kernels

If you pull optimization examples from `https://huggingface.co/datasets/amd/AIG-Datasets` (`v0.2/hip-to-hip/train.jsonl`, MIT-licensed `GPUMODE/KernelBook` pairs):
1. **Strip PyTorch/ATen boilerplate**: Remove `#include <torch/extension.h>`, `torch::Tensor`, `AT_DISPATCH_FLOATING_TYPES`, and `PYBIND11_MODULE(...)`. Expose a pure `extern "C" __global__ void kernel_name(...)` accepting typed raw pointers with `__restrict__`.
2. **Halve Wave64 reductions**: Replace every `for (int offset = 32; offset > 0; offset /= 2)` or `warpSize == 64` assumption with `offset = 16` (`Wave32`). Re-size warp-reduction shared arrays from `blockDim.x / 64` to `blockDim.x / 32` (`blockDim.x >> 5`).
3. **Replace CDNA MFMA**: Replace `__builtin_amdgcn_mfma_*` or `rocwmma` Wave64 tiles with Wave32 `__builtin_amdgcn_wmma_*_w32_gfx12` (`16x16x16`).
4. **Verify immediately with `verify_gfx1201_hip.py`**: Never merge or ship a ported kernel until `verify_gfx1201_hip.py` reports `0` compiler warnings, `wavefront_size == 32`, `scratch_bytes == 0`, `lds_bytes <= 16384`, and `rel_l2` + `hipEventElapsedTime` speedup on GPU 0.
