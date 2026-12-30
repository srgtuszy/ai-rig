#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <string.h>
#include "quant_tables.cuh"

// Workgroup-local LDS barrier: avoids emitting `global_inv scope:SCOPE_SE` on RDNA4
// when synchronizing pure __shared__ (LDS) memory between waves.
__device__ __forceinline__ void barrier_lds() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Single-instruction hardware exp(x) via v_exp_f32(x * log2(e)) for attention softmax
// (flushes < 2^-126 to 0.0f without OCML v_ldexp_f32 subnormal overhead).
__device__ __forceinline__ float expf_hw(float x) {
    return __builtin_amdgcn_exp2f(x * 1.44269504088896341f);
}

typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
typedef _Float16 f16x8 __attribute__((ext_vector_type(8)));
typedef float  f32x8  __attribute__((ext_vector_type(8)));

typedef int int8_v __attribute__((ext_vector_type(8)));
typedef int int2_v __attribute__((ext_vector_type(2)));

__device__ __forceinline__ __bf16 f32_to_bf16_rtne(float v) {
    uint32_t u = __float_as_uint(v);
    u += 0x7fffu + ((u >> 16) & 1u);
    uint16_t h = (uint16_t)(u >> 16);
    __bf16 r;
    memcpy(&r, &h, 2);
    return r;
}

// GGML type enum IDs matching airig-gguf::QuantType
enum GgmlType {
    QT_F32     = 0,
    QT_F16     = 1,
    QT_Q4_0    = 2,
    QT_Q8_0    = 8,
    QT_Q2_K    = 10,
    QT_Q3_K    = 11,
    QT_Q4_K    = 12,
    QT_Q5_K    = 13,
    QT_Q6_K    = 14,
    QT_IQ2_XXS = 16,
    QT_IQ2_XS  = 17,
    QT_IQ3_XXS = 18,
    QT_IQ1_S   = 19,
    QT_IQ4_NL  = 20,
    QT_IQ3_S   = 21,
    QT_IQ2_S   = 22,
    QT_IQ4_XS  = 23,
    QT_BF16    = 30,
    QT_MXFP4   = 39,
    QT_Q2_0    = 42,
    QT_MXFP8   = 43,
};

__device__ __forceinline__ uint16_t rd_u16(const uint8_t* p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

__device__ __forceinline__ uint32_t rd_u32(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

__device__ __forceinline__ float rd_f32(const uint8_t* p) {
    return __uint_as_float(rd_u32(p));
}

__device__ __forceinline__ float rd_f16(const uint8_t* p) {
    __half_raw hr;
    hr.x = rd_u16(p);
    return __half2float(__half(hr));
}

__device__ __forceinline__ float rd_bf16(const uint8_t* p) {
    return __uint_as_float((uint32_t)rd_u16(p) << 16);
}

__device__ __forceinline__ float sigmoidf_fast(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float siluf_fast(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplusf_fast(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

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

__device__ __forceinline__ float warp_reduce_sum(float v) {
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

__device__ __forceinline__ float half_warp_reduce_sum(float v) {
#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
    asm(
        "v_add_f32_dpp %0, %0, %0 row_xmask:8 row_mask:0xf bank_mask:0xf\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_f32_dpp %0, %0, %0 row_xmask:4 row_mask:0xf bank_mask:0xf\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_f32_dpp %0, %0, %0 row_xmask:2 row_mask:0xf bank_mask:0xf\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_f32_dpp %0, %0, %0 row_xmask:1 row_mask:0xf bank_mask:0xf"
        : "+v"(v)
    );
    return v;
#else
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
#endif
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
    float tmp;
    asm(
        "v_max_num_f32_dpp %1, %1, %1 row_xmask:8 row_mask:0xf bank_mask:0xf\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_max_num_f32_dpp %1, %1, %1 row_xmask:4 row_mask:0xf bank_mask:0xf\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_max_num_f32_dpp %1, %1, %1 row_xmask:2 row_mask:0xf bank_mask:0xf\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_max_num_f32_dpp %1, %1, %1 row_xmask:1 row_mask:0xf bank_mask:0xf\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_permlanex16_b32 %0, %1, -1, -1\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_max_num_f32_e32 %1, %1, %0"
        : "=&v"(tmp), "+v"(v)
    );
    return v;
#else
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, 32));
    }
    return v;
#endif
}

// IEEE OCP FP8 E4M3 (bias=7, no Inf, max=448.0, NaN=0x7F/0xFF)
__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float x) {
    uint32_t bits = __float_as_uint(x);
    uint8_t sign = (uint8_t)((bits >> 24) & 0x80u);
    float ax = fabsf(x);
    if (isnan(ax)) return sign | 0x7fu;
    if (ax >= 448.0f) return sign | 0x7eu;
    if (ax < 1.953125e-3f) {
        // subnormal: step = 2^-9
        int man = __float2int_rn(ax * 512.0f);
        if (man <= 0) return sign;
        if (man > 7) man = 7;
        return sign | (uint8_t)man;
    }
    int exp_unbiased;
    float mant = frexpf(ax, &exp_unbiased); // ax = mant * 2^exp_unbiased, mant in [0.5, 1)
    int e = (exp_unbiased - 1) + 7;
    if (e <= 0) {
        int man = __float2int_rn(ax * 512.0f);
        return sign | (uint8_t)(man > 7 ? 7 : (man < 0 ? 0 : man));
    }
    int m = __float2int_rn((mant * 2.0f - 1.0f) * 8.0f);
    if (m >= 8) {
        m = 0;
        e += 1;
    }
    if (e > 15) return sign | 0x7eu;
    if (e == 15 && m > 6) m = 6;
    return sign | (uint8_t)((e << 3) | (m & 7));
}

__device__ __forceinline__ float fp8_e4m3_to_f32_sw(uint8_t b) {
    float s = (b & 0x80u) ? -1.0f : 1.0f;
    int e = (b >> 3) & 0x0f;
    int m = b & 0x07;
    if (e == 0) {
        return s * ((float)m * (1.0f / 512.0f));
    }
    return s * ldexpf(1.0f + (float)m * 0.125f, e - 7);
}

// Hardware RDNA4 (`gfx12`) `v_cvt_f32_fp8` single-cycle SDWA OCP E4M3 -> F32 conversion.
// Note: uses single-element `cvt_f32_fp8` rather than `cvt_pk_f32_fp8` to avoid ROCm LLVM SWDEV-532959.
__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_cvt_f32_fp8((uint32_t)b, 0);
#else
    return fp8_e4m3_to_f32_sw(b);
#endif
}

__device__ __forceinline__ void fp8x8_e4m3_to_f32(uint64_t packed, float out[8]) {
#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
    uint32_t lo = (uint32_t)packed;
    uint32_t hi = (uint32_t)(packed >> 32);
    out[0] = __builtin_amdgcn_cvt_f32_fp8(lo, 0);
    out[1] = __builtin_amdgcn_cvt_f32_fp8(lo, 1);
    out[2] = __builtin_amdgcn_cvt_f32_fp8(lo, 2);
    out[3] = __builtin_amdgcn_cvt_f32_fp8(lo, 3);
    out[4] = __builtin_amdgcn_cvt_f32_fp8(hi, 0);
    out[5] = __builtin_amdgcn_cvt_f32_fp8(hi, 1);
    out[6] = __builtin_amdgcn_cvt_f32_fp8(hi, 2);
    out[7] = __builtin_amdgcn_cvt_f32_fp8(hi, 3);
#else
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = fp8_e4m3_to_f32_sw((uint8_t)((packed >> (8 * i)) & 0xffu));
    }
#endif
}

// ========================= GROUP A: NORMS & MHC & ELEMENTWISE =========================

extern "C" __global__ void rmsnorm_f32_grouped(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int norm_dim,
    int stride_w_cols,
    float eps
) {
    int r = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int n_warps = (int)blockDim.x >> 5;

    const float* xr = x + (size_t)r * (size_t)norm_dim;
    float* yr = out + (size_t)r * (size_t)norm_dim;
    const float* wr = w + (size_t)(r % stride_w_cols) * (size_t)norm_dim;

    float ss = 0.0f;
    float reg_x[12];
    int k = 0;
    for (int i = tid; i < norm_dim; i += (int)blockDim.x, ++k) {
        float v = xr[i];
        ss += v * v;
        if (k < 12) reg_x[k] = v;
    }
    ss = warp_reduce_sum(ss);

    __shared__ float sh_warp[16];
    if (lane == 0) sh_warp[wid] = ss;
    barrier_lds();

    if (wid == 0) {
        float total = (lane < n_warps) ? sh_warp[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) sh_warp[0] = rsqrtf(total / (float)norm_dim + eps);
    }
    barrier_lds();

    float inv = sh_warp[0];
    if (norm_dim <= (int)blockDim.x * 12) {
        k = 0;
        for (int i = tid; i < norm_dim; i += (int)blockDim.x, ++k) {
            yr[i] = reg_x[k] * inv * wr[i];
        }
    } else {
        for (int i = tid; i < norm_dim; i += (int)blockDim.x) {
            yr[i] = xr[i] * inv * wr[i];
        }
    }
}

extern "C" __global__ void hc_pre_gated_f32(
    const float* __restrict__ xn,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n_embd,
    int hc,
    int n_tokens
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = n_tokens * n_embd;
    if (idx >= total) return;
    int t = idx / n_embd;
    int d = idx - t * n_embd;
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) {
        int off = (t * hc + c) * n_embd + d;
        acc += xn[off] * sigmoidf_fast(gate[off]);
    }
    out[idx] = acc / (float)hc;
}

extern "C" __global__ void hc_post_combine_f32(
    const float* __restrict__ res,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    float* __restrict__ out,
    int n_embd,
    int hc,
    int n_tokens
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = n_tokens * hc * n_embd;
    if (idx >= total) return;
    int stream = idx / n_embd;
    int t = stream / hc;
    int d = idx - stream * n_embd;
    float w = 2.0f * sigmoidf_fast(inject[stream] / (float)hc);
    out[idx] = res[idx] + block_out[t * n_embd + d] * w;
}

// Fused mHC post-combine (`res_out = res + block_out * 2*sigmoid(inject/hc)`) + grouped RMSNorm (`xn_out`).
// Launch: grid = (n_tokens * hc, 1, 1), block = 256. Note: `res_out` may safely alias `res`.
extern "C" __global__ void hc_post_combine_rmsnorm_f32(
    const float* __restrict__ res,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    const float* __restrict__ norm_w,
    float* __restrict__ res_out,
    float* __restrict__ xn_out,
    int n_embd,
    int hc,
    int n_tokens,
    float eps
) {
    int r = (int)blockIdx.x;
    if (r >= n_tokens * hc) return;
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int t = r / hc;
    int c = r - t * hc;

    float inj_w = 2.0f * sigmoidf_fast(inject[r] / (float)hc);
    const float* rr = res + (size_t)r * (size_t)n_embd;
    const float* bo = block_out + (size_t)t * (size_t)n_embd;
    const float* wr = norm_w + (size_t)c * (size_t)n_embd;
    float* ro = res_out + (size_t)r * (size_t)n_embd;
    float* xo = xn_out + (size_t)r * (size_t)n_embd;

    float ss = 0.0f;
    float reg_v[12];
    int k = 0;
    for (int i = tid; i < n_embd; i += 256, ++k) {
        float v = rr[i] + bo[i] * inj_w;
        ro[i] = v;
        ss += v * v;
        if (k < 12) reg_v[k] = v;
    }
    ss = warp_reduce_sum(ss);

    __shared__ float sh_warp[8];
    if (lane == 0) sh_warp[wid] = ss;
    barrier_lds();

    if (wid == 0) {
        float total = (lane < 8) ? sh_warp[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) sh_warp[0] = rsqrtf(total / (float)n_embd + eps);
    }
    barrier_lds();

    float inv = sh_warp[0];
    if (n_embd <= 256 * 12) {
        k = 0;
        for (int i = tid; i < n_embd; i += 256, ++k) {
            xo[i] = reg_v[k] * inv * wr[i];
        }
    } else {
        for (int i = tid; i < n_embd; i += 256) {
            xo[i] = ro[i] * inv * wr[i];
        }
    }
}

extern "C" __global__ void repeat_hc_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    int n_embd,
    int hc,
    int n_tokens
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = n_tokens * hc * n_embd;
    if (idx >= total) return;
    int stream = idx / n_embd;
    int t = stream / hc;
    int d = idx - stream * n_embd;
    out[idx] = x[t * n_embd + d];
}

extern "C" __global__ void norm_gated_sigmoid_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ z,
    float* __restrict__ out,
    int norm_dim,
    int total_rows,
    float eps
) {
    int r = (int)blockIdx.x;
    if (r >= total_rows) return;
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int n_warps = (int)blockDim.x >> 5;

    const float* xr = x + (size_t)r * (size_t)norm_dim;
    const float* zr = z + (size_t)r * (size_t)norm_dim;
    float* yr = out + (size_t)r * (size_t)norm_dim;

    float ss = 0.0f;
    float reg_x[4];
    int k = 0;
    for (int i = tid; i < norm_dim; i += (int)blockDim.x, ++k) {
        float v = xr[i];
        ss += v * v;
        if (k < 4) reg_x[k] = v;
    }
    ss = warp_reduce_sum(ss);
    __shared__ float sh_warp[16];
    if (lane == 0) sh_warp[wid] = ss;
    barrier_lds();
    if (wid == 0) {
        float total = (lane < n_warps) ? sh_warp[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) sh_warp[0] = rsqrtf(total / (float)norm_dim + eps);
    }
    barrier_lds();

    float inv = sh_warp[0];
    if (norm_dim <= (int)blockDim.x * 4) {
        k = 0;
        for (int i = tid; i < norm_dim; i += (int)blockDim.x, ++k) {
            yr[i] = (reg_x[k] * inv * w[i]) * sigmoidf_fast(zr[i]);
        }
    } else {
        for (int i = tid; i < norm_dim; i += (int)blockDim.x) {
            yr[i] = (xr[i] * inv * w[i]) * sigmoidf_fast(zr[i]);
        }
    }
}

__device__ __forceinline__ float swiglu_eval_f32(float gate, float up, float limit) {
    if (limit > 0.0f) {
        gate = fminf(gate, limit);
        up   = fminf(fmaxf(up, -limit), limit);
    }
    return siluf_fast(gate) * up;
}

extern "C" __global__ void silu_glu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) out[i] = siluf_fast(gate[i]) * up[i];
}

extern "C" __global__ void silu_glu_clamped_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n,
    float limit
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) out[i] = swiglu_eval_f32(gate[i], up[i], limit);
}

extern "C" __global__ void silu_scale_inplace_f32(
    float* __restrict__ x,
    float scale,
    int n
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) x[i] = siluf_fast(x[i] * scale);
}

extern "C" __global__ void scale_sigmoid_mul_f32(
    const float* __restrict__ x,
    const float* __restrict__ gate_scalar,
    float* __restrict__ acc,
    int dim,
    int n_tokens
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < n_tokens * dim) {
        int t = idx / dim;
        acc[idx] += x[idx] * sigmoidf_fast(gate_scalar[t]);
    }
}

extern "C" __global__ void add_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int n
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) out[i] = a[i] + b[i];
}

extern "C" __global__ void add_broadcast_hc_f32(
    const float* __restrict__ a_1d,
    const float* __restrict__ b_hc,
    float* __restrict__ out,
    int n_embd,
    int hc,
    int n_tokens
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = n_tokens * hc * n_embd;
    if (idx >= total) return;
    int stream = idx / n_embd;
    int t = stream / hc;
    int d = idx - stream * n_embd;
    out[idx] = a_1d[(size_t)t * (size_t)n_embd + (size_t)d] + b_hc[idx];
}

// ========================= GROUP B: GDN + CONV1D + PLE OPS =========================

extern "C" __global__ void ssm_conv1d_silu_f32(
    float* __restrict__ conv_state,     // [d_conv - 1, channels]
    const float* __restrict__ qkv,      // [n_tokens, channels]
    const float* __restrict__ conv_w,   // [channels, d_conv]
    float* __restrict__ out,            // [n_tokens, channels]
    int channels,
    int d_conv,
    int n_tokens,
    float* __restrict__ snap_base,      // nullable [max_snaps, snap_slot_stride]
    size_t snap_slot_stride,
    size_t snap_conv_off
) {
    int ch = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (ch >= channels) return;

    float s0 = (d_conv > 3) ? conv_state[0 * channels + ch] : 0.0f;
    float s1 = (d_conv > 2) ? conv_state[(d_conv - 3) * channels + ch] : 0.0f;
    float s2 = (d_conv > 1) ? conv_state[(d_conv - 2) * channels + ch] : 0.0f;

    const float* w = conv_w + (size_t)ch * (size_t)d_conv;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    int t = 0;
    if (!snap_base && d_conv == 4) {
        for (; t + 3 < n_tokens; t += 4) {
            const float* qp = qkv + (size_t)t * (size_t)channels + ch;
            float x0 = qp[0];
            float x1 = qp[(size_t)channels];
            float x2 = qp[(size_t)channels * 2];
            float x3 = qp[(size_t)channels * 3];
            float* op = out + (size_t)t * (size_t)channels + ch;
            op[0]                    = siluf_fast(s0 * w0 + s1 * w1 + s2 * w2 + x0 * w3);
            op[(size_t)channels]     = siluf_fast(s1 * w0 + s2 * w1 + x0 * w2 + x1 * w3);
            op[(size_t)channels * 2] = siluf_fast(s2 * w0 + x0 * w1 + x1 * w2 + x2 * w3);
            op[(size_t)channels * 3] = siluf_fast(x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3);
            s0 = x1;
            s1 = x2;
            s2 = x3;
        }
    }
    for (; t < n_tokens; ++t) {
        float xt = qkv[(size_t)t * (size_t)channels + ch];
        float y = s0 * w0 + s1 * w1 + s2 * w2 + xt * w3;
        out[(size_t)t * (size_t)channels + ch] = siluf_fast(y);
        s0 = s1;
        s1 = s2;
        s2 = xt;
        if (snap_base && t < n_tokens - 1 && d_conv >= 4) {
            float* sd = snap_base + (size_t)t * snap_slot_stride + snap_conv_off;
            sd[0 * channels + ch] = s0;
            sd[1 * channels + ch] = s1;
            sd[2 * channels + ch] = s2;
        }
    }

    if (d_conv >= 4) {
        conv_state[0 * channels + ch] = s0;
        conv_state[1 * channels + ch] = s1;
        conv_state[2 * channels + ch] = s2;
    }
}

extern "C" __global__ void head_l2_norm_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    int head_dim,
    int total_heads,
    float eps
) {
    int h = (int)blockIdx.x;
    if (h >= total_heads) return;
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int n_warps = (int)blockDim.x >> 5;

    const float* xr = x + (size_t)h * (size_t)head_dim;
    float* yr = out + (size_t)h * (size_t)head_dim;
    float ss = 0.0f;
    for (int i = tid; i < head_dim; i += (int)blockDim.x) {
        float v = xr[i];
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    __shared__ float sh_warp[16];
    if (lane == 0) sh_warp[wid] = ss;
    barrier_lds();
    if (wid == 0) {
        float total = (lane < n_warps) ? sh_warp[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) sh_warp[0] = rsqrtf(fmaxf(total, eps * eps));
    }
    barrier_lds();
    float inv = sh_warp[0];
    for (int i = tid; i < head_dim; i += (int)blockDim.x) {
        yr[i] = xr[i] * inv;
    }
}

// Launch: gridDim = (H_v, 32, 1), blockDim = (128, 1, 1) when S_v == 128 and n_tokens <= 16.
// 1 Wave32 per state row `j = blockIdx.y * 4 + (tid >> 5)` (`lane = tid & 31` holds `float4` cols `lane*4..lane*4+3`).
extern "C" __global__ void gdn_step_decode_f32(
    const float* __restrict__ conv_out,    // [n_tokens, 2*H_k*S_k + H_v*S_v]
    const float* __restrict__ alpha_proj,  // [n_tokens, ab_stride]
    const float* __restrict__ dt_bias,     // [H_v]
    const float* __restrict__ ssm_a,       // [H_v]
    const float* __restrict__ beta_proj,   // [n_tokens, ab_stride]
    float* __restrict__ state,             // [H_v, S_v, S_v]
    float* __restrict__ out,               // [n_tokens, H_v, S_v]
    int S_v,
    int H_k,
    int H_v,
    int n_tokens,
    float eps_norm,
    float* __restrict__ snap_base,         // nullable [max_snaps, snap_slot_stride]
    size_t snap_slot_stride,
    size_t snap_gdn_off,
    int ab_stride
) {
    int head = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int j = (int)blockIdx.y * 4 + wid;
    if (head >= H_v || j >= 128 || S_v != 128 || n_tokens <= 0) return;

    int qk_h = head % H_k;
    int qk_dim = H_k * 128;
    int conv_stride = 2 * qk_dim + H_v * 128;
    float q_scale = rsqrtf(128.0f);
    float eps2 = eps_norm * eps_norm;
    float dt_b = dt_bias[head];
    float s_a = ssm_a[head];

    float4* row_ptr4 = (float4*)(state + ((size_t)head * 128u + (size_t)j) * 128u);
    float4 m_reg = row_ptr4[lane];

    for (int t = 0; t < n_tokens; ++t) {
        const float* ct = conv_out + (size_t)t * (size_t)conv_stride;

        float4 q4 = ((const float4*)(ct + qk_h * 128))[lane];
        float q_ss = warp_reduce_sum((q4.x * q4.x + q4.y * q4.y) + (q4.z * q4.z + q4.w * q4.w));
        float inv_q = rsqrtf(fmaxf(q_ss, eps2));
        q4 = make_float4(q4.x * inv_q, q4.y * inv_q, q4.z * inv_q, q4.w * inv_q);

        float4 k4 = ((const float4*)(ct + qk_dim + qk_h * 128))[lane];
        float k_ss = warp_reduce_sum((k4.x * k4.x + k4.y * k4.y) + (k4.z * k4.z + k4.w * k4.w));
        float inv_k = rsqrtf(fmaxf(k_ss, eps2));
        k4 = make_float4(k4.x * inv_k, k4.y * inv_k, k4.z * inv_k, k4.w * inv_k);

        float decay = 0.0f, beta = 0.0f, v_j = 0.0f;
        if (lane == 0) {
            size_t ab_off = (size_t)t * (size_t)ab_stride + (size_t)head;
            float g = softplusf_fast(alpha_proj[ab_off] + dt_b) * s_a;
            decay = expf(g);
            beta = sigmoidf_fast(beta_proj[ab_off]);
            v_j = ct[2 * qk_dim + head * 128 + j];
        }
        decay = __shfl(decay, 0, 32);
        beta  = __shfl(beta,  0, 32);
        v_j   = __shfl(v_j,   0, 32);

        m_reg.x *= decay;
        m_reg.y *= decay;
        m_reg.z *= decay;
        m_reg.w *= decay;
        float dot_sk = warp_reduce_sum((m_reg.x * k4.x + m_reg.y * k4.y) + (m_reg.z * k4.z + m_reg.w * k4.w));

        float delta = (v_j - dot_sk) * beta;
        m_reg.x += delta * k4.x;
        m_reg.y += delta * k4.y;
        m_reg.z += delta * k4.z;
        m_reg.w += delta * k4.w;
        float out_j = warp_reduce_sum((m_reg.x * q4.x + m_reg.y * q4.y) + (m_reg.z * q4.z + m_reg.w * q4.w));

        if (lane == 0) {
            out[((size_t)t * (size_t)H_v + (size_t)head) * 128u + (size_t)j] = out_j * q_scale;
        }
        if (snap_base && t < n_tokens - 1) {
            float4* srow4 = (float4*)(snap_base + (size_t)t * snap_slot_stride + snap_gdn_off
                + ((size_t)head * 128u + (size_t)j) * 128u);
            srow4[lane] = m_reg;
        }
    }

    row_ptr4[lane] = m_reg;
}

// Chunked 16-token WY-representation RDNA4 gfx1201 FP16-WMMA Gated DeltaNet prefill kernel (`S_v = S_k = 128`).
// Processes 16 tokens per chunk using native 16x16x16 FP16 WMMA with per-chunk dynamic absmax scaling and FP32 state
// `m_reg[8]` held permanently in registers (matching WMMA B-fragment layout directly with zero transpose/spill).
// Launch: grid = (H_v, 2, 1), block = (128, 1, 1); static LDS = 14,848 B <= 16,384 B.
extern "C" __global__ __launch_bounds__(128, 2) void gdn_prefill_wy_wmma_gfx12(
    const float* __restrict__ conv_out,    // [n_tokens, 2*H_k*128 + H_v*128]
    const float* __restrict__ alpha_proj,  // [n_tokens, ab_stride]
    const float* __restrict__ dt_bias,     // [H_v]
    const float* __restrict__ ssm_a,       // [H_v]
    const float* __restrict__ beta_proj,   // [n_tokens, ab_stride]
    float* __restrict__ state,             // [H_v, 128, 128]
    float* __restrict__ out,               // [n_tokens, H_v, 128]
    int H_k,
    int H_v,
    int n_tokens,
    float eps_norm,
    int ab_stride
) {
    int head = (int)blockIdx.x;
    int j_blk = (int)blockIdx.y * 64;
    if (head >= H_v || j_blk >= 128 || n_tokens <= 0) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int mn = lane & 15;
    int k_off = (lane >> 4) * 8;
    int j_w = j_blk + wid * 16;
    int j_lane = j_w + mn;

    int qk_h = head % H_k;
    int qk_dim = H_k * 128;
    int conv_stride = 2 * qk_dim + H_v * 128;
    float q_scale = rsqrtf(128.0f);
    float eps2 = eps_norm * eps_norm;
    float dt_b = dt_bias[head];
    float s_a = ssm_a[head];

    // Load M[j_lane, 0..127] into 8 f32x8 accumulators (dt*16 + k_off + i).
    float* m_row_ptr = state + ((size_t)head * 128u + (size_t)j_lane) * 128u;
    f32x8 m_reg[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        const float* p = m_row_ptr + dt * 16 + k_off;
        float4 a = *(const float4*)p;
        float4 b = *(const float4*)(p + 4);
        m_reg[dt] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    }

    __shared__ __align__(16) _Float16 sh_q[16][132];
    __shared__ __align__(16) _Float16 sh_k[16][132];
    __shared__ __align__(16) float    sh_v[16][68];
    __shared__ __align__(16) float    sh_L[16][20];
    __shared__ __align__(16) _Float16 sh_A[16][20];
    __shared__ float sh_g[16];
    __shared__ float sh_beta[16];

    const f32x8 zero8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const _Float16 hzero = (_Float16)0.0f;

    for (int c0 = 0; c0 < n_tokens; c0 += 16) {
        int C = min(16, n_tokens - c0);

        // 1. Load & L2-normalize Q (scaled by q_scale) and K for the 16-token chunk (4 tokens/wave).
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int t_loc = wid * 4 + s;
            if (t_loc < C) {
                const float* ct = conv_out + (size_t)(c0 + t_loc) * (size_t)conv_stride;
                float4 q4 = ((const float4*)(ct + qk_h * 128))[lane];
                float q_ss = warp_reduce_sum((q4.x * q4.x + q4.y * q4.y) + (q4.z * q4.z + q4.w * q4.w));
                float inv_q = rsqrtf(fmaxf(q_ss, eps2)) * q_scale;
                sh_q[t_loc][lane * 4 + 0] = (_Float16)(q4.x * inv_q);
                sh_q[t_loc][lane * 4 + 1] = (_Float16)(q4.y * inv_q);
                sh_q[t_loc][lane * 4 + 2] = (_Float16)(q4.z * inv_q);
                sh_q[t_loc][lane * 4 + 3] = (_Float16)(q4.w * inv_q);

                float4 k4 = ((const float4*)(ct + qk_dim + qk_h * 128))[lane];
                float k_ss = warp_reduce_sum((k4.x * k4.x + k4.y * k4.y) + (k4.z * k4.z + k4.w * k4.w));
                float inv_k = rsqrtf(fmaxf(k_ss, eps2));
                sh_k[t_loc][lane * 4 + 0] = (_Float16)(k4.x * inv_k);
                sh_k[t_loc][lane * 4 + 1] = (_Float16)(k4.y * inv_k);
                sh_k[t_loc][lane * 4 + 2] = (_Float16)(k4.z * inv_k);
                sh_k[t_loc][lane * 4 + 3] = (_Float16)(k4.w * inv_k);
            } else {
                sh_q[t_loc][lane * 4 + 0] = hzero;
                sh_q[t_loc][lane * 4 + 1] = hzero;
                sh_q[t_loc][lane * 4 + 2] = hzero;
                sh_q[t_loc][lane * 4 + 3] = hzero;
                sh_k[t_loc][lane * 4 + 0] = hzero;
                sh_k[t_loc][lane * 4 + 1] = hzero;
                sh_k[t_loc][lane * 4 + 2] = hzero;
                sh_k[t_loc][lane * 4 + 3] = hzero;
            }
        }
        // Load V[0..C-1, j_blk..j_blk+63] into sh_v.
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int idx = tid + u * 128;
            int t_loc = idx >> 6;
            int j_off = idx & 63;
            if (t_loc < C) {
                const float* ct = conv_out + (size_t)(c0 + t_loc) * (size_t)conv_stride;
                sh_v[t_loc][j_off] = ct[2 * qk_dim + head * 128 + j_blk + j_off];
            } else {
                sh_v[t_loc][j_off] = 0.0f;
            }
        }
        // Cumulative log-decay G_t and beta_t.
        if (wid == 0) {
            float g_loc = 0.0f;
            float b_loc = 0.0f;
            if (lane < C) {
                size_t ab_off = (size_t)(c0 + lane) * (size_t)ab_stride + (size_t)head;
                g_loc = softplusf_fast(alpha_proj[ab_off] + dt_b) * s_a;
                b_loc = sigmoidf_fast(beta_proj[ab_off]);
            }
            float G = g_loc;
            #pragma unroll
            for (int d = 1; d < 16; d <<= 1) {
                float prev = __shfl_up(G, d, 32);
                if (lane >= d && lane < 16) G += prev;
            }
            if (lane < 16) {
                sh_g[lane] = G;
                sh_beta[lane] = b_loc;
            }
        }
        barrier_lds();

        // 2. Compute per-wave M dynamic scale & o_inter = exp(G_t) * (Q_scaled @ M).
        float m_max = 0.0f;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                m_max = fmaxf(m_max, fabsf(m_reg[dt][i]));
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m_max = fmaxf(m_max, __shfl_xor(m_max, off, 32));
        }
        float m_scale = fmaxf(m_max * (1.0f / 2048.0f), 1e-6f);
        float inv_m = 1.0f / m_scale;

        f32x8 o_reg = zero8;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            f16x8 q_frag, m_frag;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                q_frag[i] = sh_q[mn][dt * 16 + k_off + i];
                m_frag[i] = (_Float16)(m_reg[dt][i] * inv_m);
            }
            o_reg = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_frag, m_frag, o_reg);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            o_reg[i] *= m_scale * expf_hw(sh_g[k_off + i]);
        }

        // In parallel: Wave 0 computes L = unit_lower(beta * exp(G_t - G_r) * (K @ K^T));
        // Wave 1 computes A_intra = lower(exp(G_t - G_r) * (Q_scaled @ K^T)).
        if (wid == 0) {
            f32x8 kk = zero8;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                f16x8 k_frag;
                #pragma unroll
                for (int i = 0; i < 8; ++i) k_frag[i] = sh_k[mn][dt * 16 + k_off + i];
                kk = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(k_frag, k_frag, kk);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int t = k_off + i;
                int r = mn;
                float val = 0.0f;
                if (r == t) {
                    val = 1.0f;
                } else if (r < t && t < C) {
                    val = sh_beta[t] * expf_hw(sh_g[t] - sh_g[r]) * kk[i];
                }
                sh_L[t][r] = val;
            }
        } else if (wid == 1) {
            f32x8 qk = zero8;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                f16x8 q_frag, k_frag;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    q_frag[i] = sh_q[mn][dt * 16 + k_off + i];
                    k_frag[i] = sh_k[mn][dt * 16 + k_off + i];
                }
                qk = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_frag, k_frag, qk);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int t = k_off + i;
                int r = mn;
                sh_A[t][r] = (r <= t && t < C) ? (_Float16)(expf_hw(sh_g[t] - sh_g[r]) * qk[i]) : hzero;
            }
        }
        barrier_lds();

        // 3. Invert unit lower-triangular 16x16 L -> T = L^{-1} in Wave 0 (1 column per lane 0..15).
        float tc[16];
        if (wid == 0 && lane < 16) {
            int r = lane;
            #pragma unroll
            for (int t = 0; t < 16; ++t) tc[t] = 0.0f;
            tc[r] = 1.0f;
            for (int t = r + 1; t < 16; ++t) {
                float acc = 0.0f;
                for (int s = r; s < t; ++s) {
                    acc -= sh_L[t][s] * tc[s];
                }
                tc[t] = acc;
            }
        }
        barrier_lds();
        if (wid == 0 && lane < 16) {
            int r = lane;
            #pragma unroll
            for (int t = 0; t < 16; ++t) {
                sh_L[t][r] = tc[t];
            }
        }
        barrier_lds();

        // 4. Compute W_chunk = T_w @ K into sh_q (overwriting Q, no longer needed) and U_chunk = T_u @ V into u_reg.
        float tw_loc[8], tu_loc[8];
        float tw_max = 0.0f, tu_max = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = k_off + i;
            float tb = sh_L[mn][r] * sh_beta[r];
            tu_loc[i] = tb;
            tw_loc[i] = tb * expf_hw(sh_g[r]);
            tu_max = fmaxf(tu_max, fabsf(tu_loc[i]));
            tw_max = fmaxf(tw_max, fabsf(tw_loc[i]));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tu_max = fmaxf(tu_max, __shfl_xor(tu_max, off, 32));
            tw_max = fmaxf(tw_max, __shfl_xor(tw_max, off, 32));
        }
        float tw_scale = fmaxf(tw_max * (1.0f / 2048.0f), 1e-6f);
        float tu_scale = fmaxf(tu_max * (1.0f / 2048.0f), 1e-6f);
        float inv_tw = 1.0f / tw_scale;
        float inv_tu = 1.0f / tu_scale;
        f16x8 tw_frag, tu_frag;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            tw_frag[i] = (_Float16)(tw_loc[i] * inv_tw);
            tu_frag[i] = (_Float16)(tu_loc[i] * inv_tu);
        }

        // Each wave computes 2 dt-tiles of W_chunk (4 waves * 2 = 8 tiles = 128 cols).
        #pragma unroll
        for (int ds = 0; ds < 2; ++ds) {
            int dt = wid * 2 + ds;
            f16x8 k_frag;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                k_frag[i] = sh_k[k_off + i][dt * 16 + mn];
            }
            f32x8 w_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(tw_frag, k_frag, zero8);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sh_q[k_off + i][dt * 16 + mn] = (_Float16)(w_acc[i] * tw_scale);
            }
        }

        // Each wave computes its own [16, 16] j-tile of U_chunk = T_u @ V directly in u_reg.
        float v_max = 0.0f;
        float v_loc[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v_loc[i] = sh_v[k_off + i][wid * 16 + mn];
            v_max = fmaxf(v_max, fabsf(v_loc[i]));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v_max = fmaxf(v_max, __shfl_xor(v_max, off, 32));
        }
        float v_scale = fmaxf(v_max * (1.0f / 2048.0f), 1e-6f);
        float inv_v = 1.0f / v_scale;
        f16x8 v_frag;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v_frag[i] = (_Float16)(v_loc[i] * inv_v);
        }
        f32x8 u_reg = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(tu_frag, v_frag, zero8);
        float tuv_scale = tu_scale * v_scale;
        #pragma unroll
        for (int i = 0; i < 8; ++i) u_reg[i] *= tuv_scale;
        barrier_lds();

        // 5. u_chunk = U_chunk - W_chunk @ M; write into wave's private columns of sh_v.
        f32x8 wm_acc = zero8;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            f16x8 w_frag, m_frag;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                w_frag[i] = sh_q[mn][dt * 16 + k_off + i];
                m_frag[i] = (_Float16)(m_reg[dt][i] * inv_m);
            }
            wm_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w_frag, m_frag, wm_acc);
        }
        float u_max = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float uval = (k_off + i < C) ? (u_reg[i] - wm_acc[i] * m_scale) : 0.0f;
            u_reg[i] = uval;
            sh_v[k_off + i][wid * 16 + mn] = uval;
            u_max = fmaxf(u_max, fabsf(uval));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            u_max = fmaxf(u_max, __shfl_xor(u_max, off, 32));
        }
        float u_scale = fmaxf(u_max * (1.0f / 2048.0f), 1e-6f);
        float inv_u = 1.0f / u_scale;
        barrier_lds();

        // 6. Final output O_chunk = o_inter + A_intra @ u_chunk.
        f16x8 a_frag, u_frag;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            a_frag[i] = sh_A[mn][k_off + i];
            u_frag[i] = (_Float16)(sh_v[k_off + i][wid * 16 + mn] * inv_u);
        }
        f32x8 o_intra = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag, u_frag, zero8);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int t_loc = k_off + i;
            if (t_loc < C) {
                out[((size_t)(c0 + t_loc) * (size_t)H_v + (size_t)head) * 128u + (size_t)j_lane] =
                    o_reg[i] + o_intra[i] * u_scale;
            }
        }

        // 7. State update M_next = exp(G_{C-1}) * M + K_decayed^T @ u_chunk directly into m_reg[0..7].
        float g_end = sh_g[C - 1];
        float chunk_decay = expf_hw(g_end);
        float k_dec_s[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            k_dec_s[i] = (k_off + i < C) ? expf_hw(g_end - sh_g[k_off + i]) : 0.0f;
        }
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            f16x8 kd_frag;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                kd_frag[i] = (_Float16)((float)sh_k[k_off + i][dt * 16 + mn] * k_dec_s[i]);
            }
            f32x8 upd = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kd_frag, u_frag, zero8);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                m_reg[dt][i] = m_reg[dt][i] * chunk_decay + upd[i] * u_scale;
            }
        }
        barrier_lds();
    }

    // Store final M[j_lane, 0..127] back to global state.
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        float* p = m_row_ptr + dt * 16 + k_off;
        *(float4*)p = make_float4(m_reg[dt][0], m_reg[dt][1], m_reg[dt][2], m_reg[dt][3]);
        *(float4*)(p + 4) = make_float4(m_reg[dt][4], m_reg[dt][5], m_reg[dt][6], m_reg[dt][7]);
    }
}

// Launch: gridDim = (H_v, 4, 1), blockDim = (128, 1, 1) when S_v == 128 and n_tokens > 16.
// Each thread holds 32 state entries in registers (`r_tile = 0..3`, `j = r_tile*32 + (tid>>2)`, `c_sub = tid&3`),
// coalescing global state loads/stores to 128B transactions and reducing across 4 lanes via Wave32 `__shfl_xor` with ZERO scratch spill!
extern "C" __global__ void gdn_step_f32(
    const float* __restrict__ conv_out,    // [n_tokens, 2*H_k*S_k + H_v*S_v]
    const float* __restrict__ alpha_proj,  // [n_tokens, H_v]
    const float* __restrict__ dt_bias,     // [H_v]
    const float* __restrict__ ssm_a,       // [H_v]
    const float* __restrict__ beta_proj,   // [n_tokens, H_v]
    float* __restrict__ state,             // [H_v, S_v, S_v]
    float* __restrict__ out,               // [n_tokens, H_v, S_v]
    int S_v,
    int H_k,
    int H_v,
    int n_tokens,
    float eps_norm,
    float* __restrict__ snap_base,         // nullable [max_snaps, snap_slot_stride]
    size_t snap_slot_stride,
    size_t snap_gdn_off,
    int ab_stride
) {
    int head = (int)blockIdx.x;
    int r_tile = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (head >= H_v || r_tile >= 4 || tid >= 128 || S_v != 128 || n_tokens <= 0) return;

    int qk_h = head % H_k;
    int qk_dim = H_k * 128;
    int conv_stride = 2 * qk_dim + H_v * 128;
    float q_scale = rsqrtf(128.0f);
    float dt_b = dt_bias[head];
    float s_a = ssm_a[head];

    int j = r_tile * 32 + (tid >> 2);
    int c_sub = tid & 3;

    __shared__ __align__(16) float sh_q[2][128];
    __shared__ __align__(16) float sh_k[2][128];
    __shared__ float sh_decay[2];
    __shared__ float sh_beta[2];

    int wid = tid >> 5;
    int lane = tid & 31;
    float eps2 = eps_norm * eps_norm;

    float* row_ptr = state + ((size_t)head * 128u + (size_t)j) * 128u;
    float m_reg[32];
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        m_reg[k] = row_ptr[k * 4 + c_sub];
    }

    float4 qk_pf = {0.0f, 0.0f, 0.0f, 0.0f};
    float a_pf = 0.0f, b_pf = 0.0f;
    if (wid == 0) {
        qk_pf = ((const float4*)(conv_out + qk_h * 128))[lane];
    } else if (wid == 1) {
        qk_pf = ((const float4*)(conv_out + qk_dim + qk_h * 128))[lane];
    } else if (tid == 64) {
        a_pf = alpha_proj[head];
        b_pf = beta_proj[head];
    }
    float v_pf = conv_out[2 * qk_dim + head * 128 + j];

    for (int t = 0; t < n_tokens; ++t) {
        int buf = t & 1;
        if (wid == 0) {
            float q_ss = warp_reduce_sum(qk_pf.x * qk_pf.x + qk_pf.y * qk_pf.y + qk_pf.z * qk_pf.z + qk_pf.w * qk_pf.w);
            float inv_q = rsqrtf(fmaxf(q_ss, eps2));
            ((float4*)sh_q[buf])[lane] = make_float4(qk_pf.x * inv_q, qk_pf.y * inv_q, qk_pf.z * inv_q, qk_pf.w * inv_q);
        } else if (wid == 1) {
            float k_ss = warp_reduce_sum(qk_pf.x * qk_pf.x + qk_pf.y * qk_pf.y + qk_pf.z * qk_pf.z + qk_pf.w * qk_pf.w);
            float inv_k = rsqrtf(fmaxf(k_ss, eps2));
            ((float4*)sh_k[buf])[lane] = make_float4(qk_pf.x * inv_k, qk_pf.y * inv_k, qk_pf.z * inv_k, qk_pf.w * inv_k);
        } else if (tid == 64) {
            float g = softplusf_fast(a_pf + dt_b) * s_a;
            sh_decay[buf] = expf(g);
            sh_beta[buf] = sigmoidf_fast(b_pf);
        }
        float v_j = v_pf;
        barrier_lds();

        if (t + 1 < n_tokens) {
            const float* ct_next = conv_out + (size_t)(t + 1) * (size_t)conv_stride;
            if (wid == 0) {
                qk_pf = ((const float4*)(ct_next + qk_h * 128))[lane];
            } else if (wid == 1) {
                qk_pf = ((const float4*)(ct_next + qk_dim + qk_h * 128))[lane];
            } else if (tid == 64) {
                size_t ab_off = (size_t)(t + 1) * (size_t)ab_stride + (size_t)head;
                a_pf = alpha_proj[ab_off];
                b_pf = beta_proj[ab_off];
            }
            v_pf = ct_next[2 * qk_dim + head * 128 + j];
        }

        float decay = sh_decay[buf];
        float beta = sh_beta[buf];

        float dot_sk = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            int i = k * 4 + c_sub;
            float mij = m_reg[k] * decay;
            m_reg[k] = mij;
            dot_sk += mij * sh_k[buf][i];
        }
        dot_sk += __shfl_xor(dot_sk, 1, 32);
        dot_sk += __shfl_xor(dot_sk, 2, 32);

        float delta = (v_j - dot_sk) * beta;
        float out_j = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            int i = k * 4 + c_sub;
            float mij = m_reg[k] + delta * sh_k[buf][i];
            m_reg[k] = mij;
            out_j += mij * sh_q[buf][i];
        }
        out_j += __shfl_xor(out_j, 1, 32);
        out_j += __shfl_xor(out_j, 2, 32);

        if (c_sub == 0) {
            out[((size_t)t * (size_t)H_v + (size_t)head) * 128u + (size_t)j] = out_j * q_scale;
        }
        if (snap_base && t < n_tokens - 1) {
            float* srow = snap_base + (size_t)t * snap_slot_stride + snap_gdn_off
                + ((size_t)head * 128u + (size_t)j) * 128u;
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                srow[k * 4 + c_sub] = m_reg[k];
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        row_ptr[k * 4 + c_sub] = m_reg[k];
    }
}

extern "C" __global__ void ple_gate_value_f32(
    const float* __restrict__ key_norm,    // [n_tokens, hc, n_embd]
    const float* __restrict__ query_norm,  // [n_tokens, hc, n_embd]
    const float* __restrict__ value,       // [n_tokens, n_embd]
    float* __restrict__ gated_out,         // [n_tokens, hc, n_embd]
    int n_embd,
    int hc,
    int n_tokens
) {
    int stream = (int)blockIdx.x; // [0 .. n_tokens*hc)
    if (stream >= n_tokens * hc) return;
    int t = stream / hc;
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int n_warps = (int)blockDim.x >> 5;

    const float* kr = key_norm + (size_t)stream * (size_t)n_embd;
    const float* qr = query_norm + (size_t)stream * (size_t)n_embd;
    const float* vr = value + (size_t)t * (size_t)n_embd;
    float* yr = gated_out + (size_t)stream * (size_t)n_embd;

    float acc = 0.0f;
    for (int i = tid; i < n_embd; i += (int)blockDim.x) {
        acc += kr[i] * qr[i];
    }
    acc = warp_reduce_sum(acc);
    __shared__ float sh_warp[16];
    if (lane == 0) sh_warp[wid] = acc;
    barrier_lds();
    if (wid == 0) {
        float s = (lane < n_warps) ? sh_warp[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) {
            s *= rsqrtf((float)n_embd);
            float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
            sh_warp[0] = sigmoidf_fast(copysignf(mag, s));
        }
    }
    barrier_lds();
    float g = sh_warp[0];
    for (int i = tid; i < n_embd; i += (int)blockDim.x) {
        yr[i] = vr[i] * g;
    }
}

extern "C" __global__ void ple_dilated_conv_silu_add_f32(
    float* __restrict__ ple_state,        // [hist, hc_dim], hist = (kern - 1) * dil = 9
    const float* __restrict__ normalized, // [n_tokens, hc_dim]
    const uint16_t* __restrict__ conv_w_f16, // [hc_dim, kern], GGUF F16
    const float* __restrict__ hidden,     // [n_tokens, hc_dim]
    const float* __restrict__ gated,      // [n_tokens, hc_dim]
    float* __restrict__ out,              // [n_tokens, hc_dim]
    int hc_dim,
    int kern,
    int dil,
    int n_tokens,
    float* __restrict__ snap_base,        // nullable [max_snaps, snap_slot_stride]
    size_t snap_slot_stride,
    size_t snap_ple_off
) {
    int ch = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (ch >= hc_dim) return;
    int hist = (kern - 1) * dil; // 9

    float hbuf[9];
    for (int h = 0; h < hist; ++h) {
        hbuf[h] = ple_state[(size_t)h * (size_t)hc_dim + (size_t)ch];
    }

    float w[4];
    for (int k = 0; k < kern; ++k) {
        __half_raw hr;
        hr.x = conv_w_f16[(size_t)ch * (size_t)kern + (size_t)k];
        w[k] = __half2float(__half(hr));
    }

    for (int t = 0; t < n_tokens; ++t) {
        float xt = normalized[(size_t)t * (size_t)hc_dim + (size_t)ch];
        // Taps for k=0..kern-2 read hbuf[hist - (kern-1-k)*dil] = hbuf[0], hbuf[3], hbuf[6]; k=3 reads xt.
        float csum = hbuf[0] * w[0] + hbuf[3] * w[1] + hbuf[6] * w[2] + xt * w[3];
        float cout = siluf_fast(csum);
        size_t off = (size_t)t * (size_t)hc_dim + (size_t)ch;
        out[off] = hidden[off] + gated[off] + cout;
        for (int s = 0; s < hist - 1; ++s) {
            hbuf[s] = hbuf[s + 1];
        }
        hbuf[hist - 1] = xt;
        if (snap_base && t < n_tokens - 1) {
            float* sp = snap_base + (size_t)t * snap_slot_stride + snap_ple_off;
            for (int h = 0; h < hist; ++h) {
                sp[(size_t)h * (size_t)hc_dim + (size_t)ch] = hbuf[h];
            }
        }
    }

    for (int h = 0; h < hist; ++h) {
        ple_state[(size_t)h * (size_t)hc_dim + (size_t)ch] = hbuf[h];
    }
}

// ========================= GROUP C: IMROPE, FP8 KV, QSA, DKQ=256 ATTN =========================

extern "C" __global__ void imrope_neox_f32(
    float* __restrict__ x,        // [n_tokens, n_heads, head_dim]
    const int32_t* __restrict__ positions, // [n_tokens]
    int n_heads,
    int head_dim,
    int rope_dim,
    float freq_base,
    int n_tokens
) {
    int total_pairs = n_tokens * n_heads * (rope_dim >> 1);
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total_pairs) return;
    int half_r = rope_dim >> 1;
    int p = idx % half_r;
    int tmp = idx / half_r;
    int h = tmp % n_heads;
    int t = tmp / n_heads;

    float pos = (float)positions[t];
    float theta = pos * powf(freq_base, -2.0f * (float)p / (float)rope_dim);
    float s, c;
    sincosf(theta, &s, &c);

    float* base = x + ((size_t)t * (size_t)n_heads + (size_t)h) * (size_t)head_dim;
    float x0 = base[p];
    float x1 = base[p + half_r];
    base[p]          = x0 * c - x1 * s;
    base[p + half_r] = x0 * s + x1 * c;
}

extern "C" __global__ void split_q_gate_f32(
    const float* __restrict__ q_full, // [n_tokens, n_head, 2 * head_dim]
    float* __restrict__ q_out,        // [n_tokens, n_head, head_dim]
    float* __restrict__ gate_out,     // [n_tokens, n_head, head_dim]
    int n_head,
    int head_dim,
    int n_tokens
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = n_tokens * n_head * head_dim;
    if (idx >= total) return;
    int d = idx % head_dim;
    int h_tok = idx / head_dim;
    q_out[idx]    = q_full[(size_t)h_tok * (size_t)(2 * head_dim) + (size_t)d];
    gate_out[idx] = q_full[(size_t)h_tok * (size_t)(2 * head_dim) + (size_t)head_dim + (size_t)d];
}

extern "C" __global__ void mul_sigmoid_gate_f32(
    const float* __restrict__ x,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) out[i] = x[i] * sigmoidf_fast(gate[i]);
}

extern "C" __global__ void kv_fp8_append_f32(
    const float* __restrict__ k_src,      // [n_tokens, n_head_kv, head_dim]
    const float* __restrict__ v_src,      // [n_tokens, n_head_kv, head_dim]
    uint8_t* __restrict__ k_pages,        // [num_pages, page_size, n_head_kv, head_dim]
    uint8_t* __restrict__ v_pages,
    float* __restrict__ k_scales,         // [num_pages, page_size, n_head_kv]
    float* __restrict__ v_scales,
    const int32_t* __restrict__ page_ids, // [n_tokens]
    const int32_t* __restrict__ page_offs,// [n_tokens]
    int n_head_kv,
    int head_dim,
    int page_size,
    int n_tokens
) {
    int th = (int)blockIdx.x; // [0 .. n_tokens * n_head_kv)
    if (th >= n_tokens * n_head_kv) return;
    int t = th / n_head_kv;
    int kh = th - t * n_head_kv;
    int d = (int)threadIdx.x; // head_dim = 256 -> blockDim.x = 256
    if (d >= head_dim) return;

    const float* ks = k_src + (size_t)th * (size_t)head_dim;
    const float* vs = v_src + (size_t)th * (size_t)head_dim;
    float kv = ks[d];
    float vv = vs[d];

    float kmax = warp_reduce_max(fabsf(kv));
    float vmax = warp_reduce_max(fabsf(vv));
    __shared__ float sh_kmax[8], sh_vmax[8];
    int wid = d >> 5;
    int lane = d & 31;
    if (lane == 0) {
        sh_kmax[wid] = kmax;
        sh_vmax[wid] = vmax;
    }
    barrier_lds();
    if (wid == 0) {
        float km = (lane < 8) ? sh_kmax[lane] : 0.0f;
        float vm = (lane < 8) ? sh_vmax[lane] : 0.0f;
        km = warp_reduce_max(km);
        vm = warp_reduce_max(vm);
        if (lane == 0) {
            sh_kmax[0] = fmaxf(km / 448.0f, 1e-12f);
            sh_vmax[0] = fmaxf(vm / 448.0f, 1e-12f);
        }
    }
    barrier_lds();

    float ksc = sh_kmax[0];
    float vsc = sh_vmax[0];
    int slot = page_ids[t] * page_size + page_offs[t];
    size_t scale_idx = (size_t)slot * (size_t)n_head_kv + (size_t)kh;
    if (d == 0) {
        k_scales[scale_idx] = ksc;
        v_scales[scale_idx] = vsc;
    }
    size_t dst_off = scale_idx * (size_t)head_dim + (size_t)d;
    k_pages[dst_off] = f32_to_fp8_e4m3(kv / ksc);
    v_pages[dst_off] = f32_to_fp8_e4m3(vv / vsc);
}

// Launch: grid = (n_head, n_tokens_q), block = 256 (for head_dim = 256).
// QSA optional sparse active mask `active_mask`: nullable (`nullptr` when dense or seq_len <= top_k).
extern "C" __global__ void attn_dkq256_fp8_f32(
    const float* __restrict__ q,          // [n_tokens_q, n_head, 256]
    const uint8_t* __restrict__ k_pages,
    const uint8_t* __restrict__ v_pages,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ block_table, // [max_pages]
    const uint8_t* __restrict__ active_mask, // nullable [n_tokens_q, seq_len]
    int seq_len,
    int page_size,
    int n_head,
    int n_head_kv,
    int head_dim,
    float kq_scale,
    int start_pos,
    float* __restrict__ out                // [n_tokens_q, n_head, 256]
) {
    int qh = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int d = (int)threadIdx.x;
    if (qh >= n_head || d >= head_dim) return;

    int gqa_ratio = n_head / n_head_kv;
    int kh = qh / gqa_ratio;
    int causal_len = min(seq_len, start_pos + t + 1);

    float qd = q[((size_t)t * (size_t)n_head + (size_t)qh) * (size_t)head_dim + (size_t)d];
    float m_run = -1e30f;
    float l_run = 0.0f;
    float acc_d = 0.0f;

    __shared__ float sh_warp[8];
    __shared__ float sh_alpha;
    __shared__ float sh_prob;

    int wid = d >> 5;
    int lane = d & 31;

    for (int pos = 0; pos < causal_len; ++pos) {
        if (active_mask && active_mask[(size_t)t * (size_t)seq_len + (size_t)pos] == 0) {
            continue;
        }
        int pg = block_table[pos / page_size];
        int off = pos % page_size;
        size_t s_idx = ((size_t)pg * (size_t)page_size + (size_t)off) * (size_t)n_head_kv + (size_t)kh;
        size_t kv_off = s_idx * (size_t)head_dim + (size_t)d;

        float kd = fp8_e4m3_to_f32_sw(k_pages[kv_off]) * k_scales[s_idx];
        float vd = fp8_e4m3_to_f32_sw(v_pages[kv_off]) * v_scales[s_idx];

        float p = warp_reduce_sum(qd * kd);
        if (lane == 0) sh_warp[wid] = p;
        barrier_lds();

        if (wid == 0) {
            float dot = (lane < 8) ? sh_warp[lane] : 0.0f;
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                float s = dot * kq_scale;
                float m_new = fmaxf(m_run, s);
                float alpha = expf_hw(m_run - m_new);
                float prob = expf_hw(s - m_new);
                l_run = l_run * alpha + prob;
                m_run = m_new;
                sh_alpha = alpha;
                sh_prob = prob;
            }
        }
        barrier_lds();

        acc_d = acc_d * sh_alpha + sh_prob * vd;
        barrier_lds();
    }

    // Final normalization (thread 0 shared `l_run` is broadcast via sh_prob)
    if (d == 0) sh_prob = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    barrier_lds();

    out[((size_t)t * (size_t)n_head + (size_t)qh) * (size_t)head_dim + (size_t)d] = acc_d * sh_prob;
}

// Zero-barrier Wave32 shuffle GQA Attention for DKQ = 256.
// Grid = (n_head, n_tokens_q, 1), block = (32, 1, 1).
extern "C" __global__ void attn_dkq256_fp8_wave32(
    const float* __restrict__ q,          // [n_tokens_q, n_head, 256]
    const uint8_t* __restrict__ k_pages,
    const uint8_t* __restrict__ v_pages,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ block_table,
    const uint8_t* __restrict__ active_mask,
    int seq_len,
    int page_size,
    int n_head,
    int n_head_kv,
    int head_dim,
    float kq_scale,
    int start_pos,
    float* __restrict__ out
) {
    int qh = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_waves = (int)blockDim.x >> 5;
    if (qh >= n_head || head_dim != 256) return;

    int gqa_ratio = n_head / n_head_kv;
    int kh = qh / gqa_ratio;
    int causal_len = min(seq_len, start_pos + t + 1);
    int d_base = lane * 8;

    const float* q_ptr = q + ((size_t)t * (size_t)n_head + (size_t)qh) * 256 + d_base;
    float q_reg[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q_reg[i] = q_ptr[i];
    }

    if (n_waves <= 1 || causal_len < 64) {
        if (wid > 0) return;
        float m_run = -1e30f;
        float l_run = 0.0f;
        float acc_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (int pos = 0; pos < causal_len; ++pos) {
            if (active_mask && active_mask[(size_t)t * (size_t)seq_len + (size_t)pos] == 0) {
                continue;
            }
            int pg = block_table[pos / page_size];
            int off = pos % page_size;
            size_t s_idx = ((size_t)pg * (size_t)page_size + (size_t)off) * (size_t)n_head_kv + (size_t)kh;
            size_t kv_off = s_idx * 256 + (size_t)d_base;
            float ksc = k_scales[s_idx];
            float vsc = v_scales[s_idx];

            uint64_t k8 = *(const uint64_t*)(k_pages + kv_off);
            uint64_t v8 = *(const uint64_t*)(v_pages + kv_off);
            float kf8[8], vf8[8];
            fp8x8_e4m3_to_f32(k8, kf8);
            fp8x8_e4m3_to_f32(v8, vf8);

            float dot_part = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot_part += q_reg[i] * (kf8[i] * ksc);
            }
            float score = warp_reduce_sum(dot_part) * kq_scale;
            float m_new = fmaxf(m_run, score);
            float alpha = expf_hw(m_run - m_new);
            float prob = expf_hw(score - m_new);
            l_run = l_run * alpha + prob;
            m_run = m_new;

            float pv = prob * vsc;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc_reg[i] = acc_reg[i] * alpha + pv * vf8[i];
            }
        }

        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        float* out_ptr = out + ((size_t)t * (size_t)n_head + (size_t)qh) * 256 + d_base;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out_ptr[i] = acc_reg[i] * inv_l;
        }
        return;
    }

    // 4-wave split-KV attention for causal_len >= 64 (deterministic fixed 4-way merge)
    float m_w = -1e30f;
    float l_w = 0.0f;
    float acc_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int pos = wid; pos < causal_len; pos += 4) {
        if (active_mask && active_mask[(size_t)t * (size_t)seq_len + (size_t)pos] == 0) {
            continue;
        }
        int pg = block_table[pos / page_size];
        int off = pos % page_size;
        size_t s_idx = ((size_t)pg * (size_t)page_size + (size_t)off) * (size_t)n_head_kv + (size_t)kh;
        size_t kv_off = s_idx * 256 + (size_t)d_base;
        float ksc = k_scales[s_idx];
        float vsc = v_scales[s_idx];

        uint64_t k8 = *(const uint64_t*)(k_pages + kv_off);
        uint64_t v8 = *(const uint64_t*)(v_pages + kv_off);
        float kf8[8], vf8[8];
        fp8x8_e4m3_to_f32(k8, kf8);
        fp8x8_e4m3_to_f32(v8, vf8);

        float dot_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot_part += q_reg[i] * (kf8[i] * ksc);
        }
        float score = warp_reduce_sum(dot_part) * kq_scale;
        float m_new = fmaxf(m_w, score);
        float alpha = expf_hw(m_w - m_new);
        float prob = expf_hw(score - m_new);
        l_w = l_w * alpha + prob;
        m_w = m_new;

        float pv = prob * vsc;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc_reg[i] = acc_reg[i] * alpha + pv * vf8[i];
        }
    }

    __shared__ float sh_m[4];
    __shared__ float sh_l[4];
    __shared__ float sh_acc[4][256];
    if (lane == 0) {
        sh_m[wid] = m_w;
        sh_l[wid] = l_w;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        sh_acc[wid][d_base + i] = acc_reg[i];
    }
    barrier_lds();

    if (wid == 0) {
        float m0 = sh_m[0], m1 = sh_m[1], m2 = sh_m[2], m3 = sh_m[3];
        float l0 = sh_l[0], l1 = sh_l[1], l2 = sh_l[2], l3 = sh_l[3];
        float m_tot = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
        float s0 = (l0 > 0.0f) ? expf_hw(m0 - m_tot) : 0.0f;
        float s1 = (l1 > 0.0f) ? expf_hw(m1 - m_tot) : 0.0f;
        float s2 = (l2 > 0.0f) ? expf_hw(m2 - m_tot) : 0.0f;
        float s3 = (l3 > 0.0f) ? expf_hw(m3 - m_tot) : 0.0f;
        float l_tot = l0 * s0 + l1 * s1 + l2 * s2 + l3 * s3;
        float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        float* out_ptr = out + ((size_t)t * (size_t)n_head + (size_t)qh) * 256 + d_base;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int col = d_base + i;
            float sum_v = sh_acc[0][col] * s0 + sh_acc[1][col] * s1
                        + sh_acc[2][col] * s2 + sh_acc[3][col] * s3;
            out_ptr[i] = sum_v * inv_l;
        }
    }
}

// RDNA4 gfx1201 GQA-8/12 Flash-Decoding Split-KV kernel (`DKQ = 256`, `page_size = 16`, Wave32).
// All GQA query heads sharing `kh` (`wid = 0..gqa-1`, gqa in {8, 12}) cooperatively load each 16-token
// FP8 KV page ONCE via 128-bit `uint4` loads (threads 0..255) into 8 KB LDS, eliminating 8x-12x
// redundant global KV reads while parallelizing page ranges across up to 64 splits across all 64 CUs.
// Grid = (num_splits, n_head_kv * n_tokens_q, 1), Block = (gqa * 32, 1, 1).
extern "C" __global__ void __launch_bounds__(384, 2) attn_gqa_flash_decode_split_fp8_gfx12(
    const float* __restrict__ q,          // [n_tokens_q, n_head, 256]
    const uint8_t* __restrict__ k_pages,
    const uint8_t* __restrict__ v_pages,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ block_table,
    int seq_len,
    int n_head,
    int n_head_kv,
    float kq_scale,
    int start_pos,
    int n_tokens_q,
    int pages_per_split,
    int num_splits,
    float* __restrict__ partial_acc,      // [num_splits, n_tokens_q, n_head, 256]
    float* __restrict__ partial_ml,       // [num_splits, n_tokens_q, n_head, 2]
    float* __restrict__ out               // [n_tokens_q, n_head, 256] (written directly if num_splits == 1)
) {
    int split_idx = (int)blockIdx.x;
    int combo = (int)blockIdx.y;
    int kh = combo % n_head_kv;
    int t = combo / n_head_kv;
    int tid = (int)threadIdx.x;
    int gqa = n_head / n_head_kv;
    int wid = tid >> 5;   // 0..gqa-1 -> all GQA Q heads per KV head (8 or 12)
    int lane = tid & 31;  // 0..31 -> 8 dims per lane (256 total)
    if (wid >= gqa) return;
    int qh = kh * gqa + wid;
    int d_base = lane * 8;

    int causal_len = min(seq_len, start_pos + t + 1);
    int causal_pages = (causal_len + 15) >> 4;
    int p_start = split_idx * pages_per_split;
    int p_end = min(causal_pages, p_start + pages_per_split);

    if (p_start >= p_end) {
        if (num_splits == 1) {
            float* out_ptr = out + ((size_t)t * (size_t)n_head + (size_t)qh) * 256 + d_base;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                out_ptr[i] = 0.0f;
            }
        } else if (lane == 0) {
            size_t base_idx = ((size_t)split_idx * (size_t)n_tokens_q + (size_t)t) * (size_t)n_head + (size_t)qh;
            partial_ml[base_idx * 2 + 0] = -1e30f;
            partial_ml[base_idx * 2 + 1] = 0.0f;
        }
        return;
    }

    const float* q_ptr = q + ((size_t)t * (size_t)n_head + (size_t)qh) * 256 + d_base;
    float q_reg[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q_reg[i] = q_ptr[i];
    }

    __shared__ __align__(16) uint8_t sh_k[16 * 256];
    __shared__ __align__(16) uint8_t sh_v[16 * 256];
    __shared__ float sh_ksc[16];
    __shared__ float sh_vsc[16];

    int tok_in_pg = tid >> 4;        // 0..15
    int col16 = (tid & 15) << 4;     // 0, 16, ..., 240

    float m_run = -1e30f;
    float l_run = 0.0f;
    float acc_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int p_idx = p_start; p_idx < p_end; ++p_idx) {
        int phys_pg = block_table[p_idx];
        int valid_toks = min(16, causal_len - (p_idx << 4));
        if (tid < 256 && tok_in_pg < valid_toks) {
            size_t s_idx = ((size_t)phys_pg * 16 + (size_t)tok_in_pg) * (size_t)n_head_kv + (size_t)kh;
            size_t g_off = s_idx * 256 + (size_t)col16;
            int lds_off = (tok_in_pg << 8) + col16;
            *(uint4*)(sh_k + lds_off) = *(const uint4*)(k_pages + g_off);
            *(uint4*)(sh_v + lds_off) = *(const uint4*)(v_pages + g_off);
            if ((tid & 15) == 0) {
                sh_ksc[tok_in_pg] = k_scales[s_idx];
                sh_vsc[tok_in_pg] = v_scales[s_idx];
            }
        }
        barrier_lds();

        for (int j = 0; j < valid_toks; ++j) {
            float ksc = sh_ksc[j];
            float vsc = sh_vsc[j];
            int j_off = (j << 8) + d_base;
            uint64_t k8 = *(const uint64_t*)(sh_k + j_off);
            uint64_t v8 = *(const uint64_t*)(sh_v + j_off);
            float kf8[8], vf8[8];
            fp8x8_e4m3_to_f32(k8, kf8);
            fp8x8_e4m3_to_f32(v8, vf8);

            float dot_part = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot_part += q_reg[i] * kf8[i];
            }
            float score = warp_reduce_sum(dot_part) * (ksc * kq_scale);
            float m_new = fmaxf(m_run, score);
            float alpha = expf_hw(m_run - m_new);
            float prob = expf_hw(score - m_new);
            l_run = l_run * alpha + prob;
            m_run = m_new;

            float pv = prob * vsc;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc_reg[i] = acc_reg[i] * alpha + pv * vf8[i];
            }
        }
        barrier_lds();
    }

    if (num_splits == 1) {
        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        float* out_ptr = out + ((size_t)t * (size_t)n_head + (size_t)qh) * 256 + d_base;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out_ptr[i] = acc_reg[i] * inv_l;
        }
    } else {
        size_t base_idx = ((size_t)split_idx * (size_t)n_tokens_q + (size_t)t) * (size_t)n_head + (size_t)qh;
        float* p_acc = partial_acc + base_idx * 256 + d_base;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            p_acc[i] = acc_reg[i];
        }
        if (lane == 0) {
            partial_ml[base_idx * 2 + 0] = m_run;
            partial_ml[base_idx * 2 + 1] = l_run;
        }
    }
}

// Deterministic Wave32 log-sum-exp reduction over Flash-Decoding splits (`DKQ = 256`).
// Grid = (n_head, n_tokens_q, 1), Block = (32, 1, 1).
extern "C" __global__ void attn_flash_decode_reduce_f32(
    const float* __restrict__ partial_acc, // [num_splits, n_tokens_q, n_head, 256]
    const float* __restrict__ partial_ml,  // [num_splits, n_tokens_q, n_head, 2]
    int n_head,
    int n_tokens_q,
    int num_splits,
    float* __restrict__ out                // [n_tokens_q, n_head, 256]
) {
    int qh = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int lane = (int)threadIdx.x;
    if (qh >= n_head || lane >= 32) return;
    int d_base = lane * 8;

    size_t stride_split = (size_t)n_tokens_q * (size_t)n_head;
    size_t ht_off = (size_t)t * (size_t)n_head + (size_t)qh;

    float m_tot = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        size_t idx = (size_t)s * stride_split + ht_off;
        float l_s = partial_ml[idx * 2 + 1];
        if (l_s > 0.0f) {
            m_tot = fmaxf(m_tot, partial_ml[idx * 2 + 0]);
        }
    }

    float l_tot = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < num_splits; ++s) {
        size_t idx = (size_t)s * stride_split + ht_off;
        float l_s = partial_ml[idx * 2 + 1];
        if (l_s > 0.0f) {
            float w = expf_hw(partial_ml[idx * 2 + 0] - m_tot);
            l_tot += l_s * w;
            const float* p_acc = partial_acc + idx * 256 + d_base;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i] += p_acc[i] * w;
            }
        }
    }

    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float* out_ptr = out + ht_off * 256 + d_base;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out_ptr[i] = acc[i] * inv_l;
    }
}

// Tiled GQA RDNA4 gfx1201 Wave32 BF16 WMMA FlashAttention-2 prefill kernel (`DKQ = 256`, GQA multiple of 4).
// 4 waves in each block share the same KV head `kh` across 4 adjacent Q heads and 16 Q tokens (`BM=64, BN=16`).
// Launch: grid = (ceil(n_tokens_q / 16), n_head / 4, 1), block = (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 1) attn_prefill_gqa_wmma_fp8_gfx12(
    const float* __restrict__ q,          // [n_tokens_q, n_head, 256]
    const uint8_t* __restrict__ k_pages,
    const uint8_t* __restrict__ v_pages,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ block_table,
    int seq_len,
    int page_size,
    int n_head,
    int n_head_kv,
    float kq_scale,
    int start_pos,
    int n_tokens_q,
    float* __restrict__ out               // [n_tokens_q, n_head, 256]
) {
    int q_tile0 = (int)blockIdx.x * 16;
    int qh_base = (int)blockIdx.y * 4;
    int gqa_ratio = n_head / n_head_kv;
    int kh = qh_base / gqa_ratio;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int qh = qh_base + wid;
    int mn = lane & 15;
    int k_off8 = (lane >> 4) * 8;

    __shared__ __bf16 sh_q[64][260];
    union SharedKV {
        __bf16 k[16][260];
        __bf16 vt[256][20];
    };
    __shared__ SharedKV sh_kv;
    __shared__ __bf16 sh_p[4][16][20];

    __bf16 zero_bf = f32_to_bf16_rtne(0.0f);
    for (int idx8 = tid * 8; idx8 < 64 * 256; idx8 += 1024) {
        int r = idx8 >> 8;
        int d0 = idx8 & 255;
        int w = r >> 4;
        int q_sub = r & 15;
        int qt = q_tile0 + q_sub;
        int h = qh_base + w;
        if (qt < n_tokens_q && h < n_head) {
            const float* qp = q + ((size_t)qt * (size_t)n_head + (size_t)h) * 256 + d0;
            float4 a = *(const float4*)qp;
            float4 b = *(const float4*)(qp + 4);
            sh_q[r][d0 + 0] = f32_to_bf16_rtne(a.x * kq_scale);
            sh_q[r][d0 + 1] = f32_to_bf16_rtne(a.y * kq_scale);
            sh_q[r][d0 + 2] = f32_to_bf16_rtne(a.z * kq_scale);
            sh_q[r][d0 + 3] = f32_to_bf16_rtne(a.w * kq_scale);
            sh_q[r][d0 + 4] = f32_to_bf16_rtne(b.x * kq_scale);
            sh_q[r][d0 + 5] = f32_to_bf16_rtne(b.y * kq_scale);
            sh_q[r][d0 + 6] = f32_to_bf16_rtne(b.z * kq_scale);
            sh_q[r][d0 + 7] = f32_to_bf16_rtne(b.w * kq_scale);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh_q[r][d0 + j] = zero_bf;
        }
    }
    barrier_lds();

    int qt_lane = q_tile0 + mn;
    int causal_limit = (qt_lane < n_tokens_q) ? min(seq_len, start_pos + qt_lane + 1) : 0;
    int max_kv = min(seq_len, start_pos + min(n_tokens_q, q_tile0 + 16));

    float m_run = -1e30f;
    float l_run = 0.0f;
    f32x8 o_acc[16];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    int kv_sub = tid >> 3;         // 0..15
    int d32 = (tid & 7) * 32;      // 0..224
    int q_row_lds = wid * 16 + mn;

    for (int kv0 = 0; kv0 < max_kv; kv0 += 16) {
        int pos = kv0 + kv_sub;
        size_t s_idx = 0;
        if (pos < max_kv) {
            int pg = block_table[pos / page_size];
            int off = pos % page_size;
            s_idx = ((size_t)pg * (size_t)page_size + (size_t)off) * (size_t)n_head_kv + (size_t)kh;
            float ksc = k_scales[s_idx];
            const uint8_t* kp = k_pages + s_idx * 256 + d32;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint64_t k8 = *(const uint64_t*)(kp + u * 8);
                float kf8[8];
                fp8x8_e4m3_to_f32(k8, kf8);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sh_kv.k[kv_sub][d32 + u * 8 + j] = f32_to_bf16_rtne(kf8[j] * ksc);
                }
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 32; ++j) sh_kv.k[kv_sub][d32 + j] = zero_bf;
        }
        barrier_lds();

        f32x8 s_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int d = 0; d < 256; d += 16) {
            bf16x8 k_frag, q_frag;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                k_frag[i] = sh_kv.k[mn][d + k_off8 + i];
                q_frag[i] = sh_q[q_row_lds][d + k_off8 + i];
            }
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(k_frag, q_frag, s_acc);
        }

        float m_loc = -1e30f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int kv_pos = kv0 + k_off8 + i;
            if (kv_pos >= causal_limit) s_acc[i] = -1e30f;
            m_loc = fmaxf(m_loc, s_acc[i]);
        }
        float m_blk = fmaxf(m_loc, __shfl_xor(m_loc, 16, 32));
        float m_new = fmaxf(m_run, m_blk);
        float alpha = (m_run > -1e29f) ? expf_hw(m_run - m_new) : 0.0f;
        float p_sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float p = (m_new > -1e29f && s_acc[i] > -1e29f) ? expf_hw(s_acc[i] - m_new) : 0.0f;
            p_sum += p;
            sh_p[wid][mn][k_off8 + i] = f32_to_bf16_rtne(p);
        }
        float l_blk = p_sum + __shfl_xor(p_sum, 16, 32);
        l_run = l_run * alpha + l_blk;
        m_run = m_new;

        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_acc[dt][i] *= alpha;
        }
        barrier_lds();

        if (pos < max_kv) {
            float vsc = v_scales[s_idx];
            const uint8_t* vp = v_pages + s_idx * 256 + d32;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint64_t v8 = *(const uint64_t*)(vp + u * 8);
                float vf8[8];
                fp8x8_e4m3_to_f32(v8, vf8);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sh_kv.vt[d32 + u * 8 + j][kv_sub] = f32_to_bf16_rtne(vf8[j] * vsc);
                }
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 32; ++j) sh_kv.vt[d32 + j][kv_sub] = zero_bf;
        }
        barrier_lds();

        bf16x8 p_frag;
        #pragma unroll
        for (int i = 0; i < 8; ++i) p_frag[i] = sh_p[wid][mn][k_off8 + i];
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            bf16x8 v_frag;
            int dim_row = dt * 16 + mn;
            #pragma unroll
            for (int i = 0; i < 8; ++i) v_frag[i] = sh_kv.vt[dim_row][k_off8 + i];
            o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(v_frag, p_frag, o_acc[dt]);
        }
        barrier_lds();
    }

    if (qt_lane < n_tokens_q && qh < n_head) {
        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        float* out_base = out + ((size_t)qt_lane * (size_t)n_head + (size_t)qh) * 256;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int d_base = dt * 16 + k_off8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) out_base[d_base + i] = o_acc[dt][i] * inv_l;
        }
    }
}

// Fused Full-Attn prep: split [q|gate], q/k RMSNorm, IMRoPE (q,k), FP8 E4M3 paged KV append.
// Launch: grid = (n_head + n_head_kv, n_tokens, 1), block = 256 (hd = 256).
extern "C" __global__ void qkv_prep_rope_kv_fp8_f32(
    const float* __restrict__ q_full,    // [nt, nh, 2*hd]
    const float* __restrict__ k_proj,    // [nt, nh_kv, hd]
    const float* __restrict__ v_proj,    // [nt, nh_kv, hd]
    const float* __restrict__ q_norm_w,  // [hd]
    const float* __restrict__ k_norm_w,  // [hd]
    const int32_t* __restrict__ pos_ids, // [nt]
    const int32_t* __restrict__ page_ids,// [nt]
    const int32_t* __restrict__ page_offs,// [nt]
    float* __restrict__ q_out,           // [nt, nh, hd]
    float* __restrict__ gate_out,        // [nt, nh, hd]
    uint8_t* __restrict__ k_pages,
    uint8_t* __restrict__ v_pages,
    float* __restrict__ k_scales,
    float* __restrict__ v_scales,
    int nh,
    int nh_kv,
    int hd,
    int rope_dim,
    int page_size,
    float freq_base,
    float eps,
    int n_tokens,
    int kv_row_stride,
    int num_pages
) {
    int bx = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int d = (int)threadIdx.x;
    if (t >= n_tokens || d >= hd || bx >= nh + nh_kv) return;

    int wid = d >> 5;
    int lane = d & 31;
    int half_r = rope_dim >> 1;

    __shared__ float sh_vec[256];
    __shared__ float sh_warp[8];
    __shared__ float sh_vmax[8];

    float val;
    const float* w_ptr;
    bool is_q = (bx < nh);
    if (is_q) {
        size_t h_tok = (size_t)t * (size_t)nh + (size_t)bx;
        val = q_full[h_tok * (size_t)(2 * hd) + (size_t)d];
        gate_out[h_tok * (size_t)hd + (size_t)d] = q_full[h_tok * (size_t)(2 * hd) + (size_t)hd + (size_t)d];
        w_ptr = q_norm_w;
    } else {
        int kh = bx - nh;
        val = k_proj[(size_t)t * (size_t)kv_row_stride + (size_t)kh * (size_t)hd + (size_t)d];
        w_ptr = k_norm_w;
    }

    float ss = warp_reduce_sum(val * val);
    if (lane == 0) sh_warp[wid] = ss;
    barrier_lds();
    if (wid == 0) {
        float tot = (lane < 8) ? sh_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) sh_warp[0] = rsqrtf(tot / (float)hd + eps);
    }
    barrier_lds();
    sh_vec[d] = val * sh_warp[0] * w_ptr[d];
    barrier_lds();

    float pos = (float)pos_ids[t];
    float rot = sh_vec[d];
    if (d < half_r) {
        float theta = pos * powf(freq_base, -2.0f * (float)d / (float)rope_dim);
        float s, c;
        sincosf(theta, &s, &c);
        rot = sh_vec[d] * c - sh_vec[d + half_r] * s;
    } else if (d < rope_dim) {
        int pair = d - half_r;
        float theta = pos * powf(freq_base, -2.0f * (float)pair / (float)rope_dim);
        float s, c;
        sincosf(theta, &s, &c);
        rot = sh_vec[pair] * s + sh_vec[d] * c;
    }

    if (is_q) {
        q_out[((size_t)t * (size_t)nh + (size_t)bx) * (size_t)hd + (size_t)d] = rot;
    } else {
        int kh = bx - nh;
        size_t kh_tok = (size_t)t * (size_t)nh_kv + (size_t)kh;
        float v_val = v_proj[(size_t)t * (size_t)kv_row_stride + (size_t)kh * (size_t)hd + (size_t)d];

        float kmax = warp_reduce_max(fabsf(rot));
        float vmax = warp_reduce_max(fabsf(v_val));
        if (lane == 0) {
            sh_warp[wid] = kmax;
            sh_vmax[wid] = vmax;
        }
        barrier_lds();
        if (wid == 0) {
            float km = (lane < 8) ? sh_warp[lane] : 0.0f;
            float vm = (lane < 8) ? sh_vmax[lane] : 0.0f;
            km = warp_reduce_max(km);
            vm = warp_reduce_max(vm);
            if (lane == 0) {
                sh_warp[0] = fmaxf(km / 448.0f, 1e-12f);
                sh_vmax[0] = fmaxf(vm / 448.0f, 1e-12f);
            }
        }
        barrier_lds();

        float ksc = sh_warp[0];
        float vsc = sh_vmax[0];
        int pid = page_ids[t];
        int poff = page_offs[t];
        if (pid >= 0 && pid < num_pages && poff >= 0 && poff < page_size) {
            int slot = pid * page_size + poff;
            size_t s_idx = (size_t)slot * (size_t)nh_kv + (size_t)kh;
            if (d == 0) {
                k_scales[s_idx] = ksc;
                v_scales[s_idx] = vsc;
            }
            size_t dst_off = s_idx * (size_t)hd + (size_t)d;
            k_pages[dst_off] = f32_to_fp8_e4m3(rot / ksc);
            v_pages[dst_off] = f32_to_fp8_e4m3(v_val / vsc);
        }
    }
}

// QSA compressed pool key update + causal top-k active mask builder (`kpool = 4`, `idx_dim = 128`).
// Step 1: Pool raw keys of every `kpool` cells `[p*kpool .. p*kpool+kpool)`, RMSNorm, IMRoPE at `p*kpool`.
// Grid = n_pool, block = 128 (idx_dim = 128).
extern "C" __global__ void qsa_pool_keys_f32(
    const float* __restrict__ k_raw,      // [seq_len, idx_dim]
    const float* __restrict__ k_norm_w,   // [idx_dim]
    float* __restrict__ k_pooled,         // [n_pool, idx_dim]
    int seq_len,
    int kpool,
    int idx_dim,
    int rope_dim,
    float freq_base,
    float eps
) {
    int p = (int)blockIdx.x;
    int d = (int)threadIdx.x;
    if (d >= idx_dim) return;
    int start = p * kpool;
    if (start + kpool > seq_len) return;

    float mean = 0.0f;
    for (int i = 0; i < kpool; ++i) {
        mean += k_raw[(size_t)(start + i) * (size_t)idx_dim + (size_t)d];
    }
    mean /= (float)kpool;

    // RMSNorm across idx_dim = 128
    float ss = warp_reduce_sum(mean * mean);
    __shared__ float sh_warp[4];
    __shared__ float sh_val[128];
    int wid = d >> 5;
    int lane = d & 31;
    if (lane == 0) sh_warp[wid] = ss;
    barrier_lds();
    if (wid == 0) {
        float tot = (lane < 4) ? sh_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) sh_warp[0] = rsqrtf(tot / (float)idx_dim + eps);
    }
    barrier_lds();
    sh_val[d] = mean * sh_warp[0] * k_norm_w[d];
    barrier_lds();

    // NeoX/IMRoPE at position `start` for first `rope_dim` (64) dimensions
    int half_r = rope_dim >> 1;
    float out_v = sh_val[d];
    if (d < half_r) {
        float theta = (float)start * powf(freq_base, -2.0f * (float)d / (float)rope_dim);
        float s, c;
        sincosf(theta, &s, &c);
        out_v = sh_val[d] * c - sh_val[d + half_r] * s;
    } else if (d < rope_dim) {
        int pair = d - half_r;
        float theta = (float)start * powf(freq_base, -2.0f * (float)pair / (float)rope_dim);
        float s, c;
        sincosf(theta, &s, &c);
        out_v = sh_val[pair] * s + sh_val[d] * c;
    }
    k_pooled[(size_t)p * (size_t)idx_dim + (size_t)d] = out_v;
}

// Step 2: Score pooled blocks across 4 ReLU indexer heads, keep top `n_top_pool` causal pools + incomplete tail.
// Grid = n_tokens_q, block = 256.
extern "C" __global__ void qsa_select_mask_u8(
    const float* __restrict__ q_idx,      // [n_tokens_q, n_idx_h, idx_dim] (normed + rotated)
    const float* __restrict__ k_pooled,   // [n_pool, idx_dim]
    float* __restrict__ scores_scratch,   // [n_tokens_q, n_pool]
    uint8_t* __restrict__ active_mask,    // [n_tokens_q, seq_len]
    int seq_len,
    int kpool,
    int n_pool,
    int n_idx_h,
    int idx_dim,
    int top_k_cells,
    int start_pos
) {
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int q_pos = start_pos + t;
    float scale = rsqrtf((float)idx_dim);

    uint8_t* mask_row = active_mask + (size_t)t * (size_t)seq_len;
    float* sc_row = scores_scratch + (size_t)t * (size_t)n_pool;
    for (int i = tid; i < seq_len; i += (int)blockDim.x) mask_row[i] = 0;

    int complete_pools = (q_pos + 1) / kpool;
    if (complete_pools > n_pool) complete_pools = n_pool;

    const float* qt = q_idx + (size_t)t * (size_t)n_idx_h * (size_t)idx_dim;
    for (int p = tid; p < complete_pools; p += (int)blockDim.x) {
        const float* kp = k_pooled + (size_t)p * (size_t)idx_dim;
        float ssum = 0.0f;
        for (int h = 0; h < n_idx_h; ++h) {
            const float* qh = qt + (size_t)h * (size_t)idx_dim;
            float dot = 0.0f;
            for (int d = 0; d < idx_dim; ++d) dot += qh[d] * kp[d];
            if (dot > 0.0f) ssum += dot;
        }
        sc_row[p] = ssum * scale;
    }
    barrier_lds();

    if (tid == 0) {
        int n_top = top_k_cells / kpool;
        if (n_top >= complete_pools) {
            for (int pos = 0; pos <= q_pos && pos < seq_len; ++pos) mask_row[pos] = 1;
        } else {
            for (int k = 0; k < n_top; ++k) {
                int best_p = 0;
                float best_s = -1e30f;
                for (int p = 0; p < complete_pools; ++p) {
                    if (sc_row[p] > best_s) {
                        best_s = sc_row[p];
                        best_p = p;
                    }
                }
                sc_row[best_p] = -1e30f;
                int base = best_p * kpool;
                for (int c = 0; c < kpool; ++c) mask_row[base + c] = 1;
            }
            // Always keep the incomplete tail [complete_pools*kpool .. q_pos]
            for (int pos = complete_pools * kpool; pos <= q_pos && pos < seq_len; ++pos) {
                mask_row[pos] = 1;
            }
        }
    }
}

// ========================= GROUP D: QUANTIZED GEMM/GEMV & MOE =========================

__device__ __forceinline__ float dot_q8_0_row(const uint8_t* w, const float* x, int n_cols, int lane) {
    int nb = n_cols >> 5;
    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const uint8_t* blk = w + (size_t)b * 34;
        float d = rd_f16(blk);
        const int8_t* qs = (const int8_t*)(blk + 2);
        const float* xb = x + (size_t)b * 32;
        float bsum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) bsum += (float)qs[i] * xb[i];
        acc += d * bsum;
    }
    return acc;
}

__device__ __forceinline__ float dot_q2_0_row(const uint8_t* w, const float* x, int n_cols, int lane) {
    int nb = n_cols >> 6; // QK2_0 = 64
    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const uint8_t* blk = w + (size_t)b * 18;
        float d = rd_f16(blk);
        const uint8_t* qs = blk + 2;
        const float* xb = x + (size_t)b * 64;
        float bsum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint8_t q = qs[j];
            bsum += (float)((int)(q & 3) - 1) * xb[j];
            bsum += (float)((int)((q >> 2) & 3) - 1) * xb[j + 16];
            bsum += (float)((int)((q >> 4) & 3) - 1) * xb[j + 32];
            bsum += (float)((int)((q >> 6) & 3) - 1) * xb[j + 48];
        }
        acc += d * bsum;
    }
    return acc;
}

__device__ __forceinline__ float dot_iq4_nl_row(const uint8_t* w, const float* x, int n_cols, int lane) {
    int nb = n_cols >> 5;
    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const uint8_t* blk = w + (size_t)b * 18;
        float d = rd_f16(blk);
        const uint8_t* qs = blk + 2;
        const float* xb = x + (size_t)b * 32;
        float bsum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint8_t q = qs[j];
            bsum += (float)D_KVALUES_IQ4NL[q & 0x0f] * xb[j];
            bsum += (float)D_KVALUES_IQ4NL[q >> 4] * xb[j + 16];
        }
        acc += d * bsum;
    }
    return acc;
}

__device__ __forceinline__ float dot_iq4_xs_row(const uint8_t* w, const float* x, int n_cols, int lane) {
    // 256-elem block: each block has 8 sub-blocks of 32; distribute (blk, ib) across 32 lanes cleanly!
    int n_sub = n_cols >> 5;
    float acc = 0.0f;
    for (int sub = lane; sub < n_sub; sub += 32) {
        int b = sub >> 3;
        int ib = sub & 7;
        const uint8_t* blk = w + (size_t)b * 136;
        float d = rd_f16(blk);
        uint16_t sh = rd_u16(blk + 2);
        const uint8_t* sl = blk + 4;
        int ls = (int)((sl[ib >> 1] >> (4 * (ib & 1))) & 0x0f) | (((int)((sh >> (2 * ib)) & 3)) << 4);
        float dl = d * (float)(ls - 32);
        const uint8_t* qs = blk + 8 + ib * 16;
        const float* xb = x + (size_t)sub * 32;
        float bsum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint8_t q = qs[j];
            bsum += (float)D_KVALUES_IQ4NL[q & 0x0f] * xb[j];
            bsum += (float)D_KVALUES_IQ4NL[q >> 4] * xb[j + 16];
        }
        acc += dl * bsum;
    }
    return acc;
}

__device__ __forceinline__ float dot_q4_k_row(const uint8_t* w, const float* x, int n_cols, int lane) {
    int nb = n_cols >> 8;
    // 4 subchunks of 64 per block -> n_sub = nb * 4
    int n_sub = nb << 2;
    float acc = 0.0f;
    for (int sub = lane; sub < n_sub; sub += 32) {
        int b = sub >> 2;
        int j = sub & 3;
        int is = j * 2;
        const uint8_t* blk = w + (size_t)b * 144;
        float d = rd_f16(blk);
        float min = rd_f16(blk + 2);
        const uint8_t* sc = blk + 4;
        uint8_t d1b, m1b, d2b, m2b;
        if (is < 4) {
            d1b = sc[is] & 63; m1b = sc[is + 4] & 63;
            d2b = sc[is + 1] & 63; m2b = sc[is + 5] & 63;
        } else {
            d1b = (sc[is + 4] & 0x0f) | ((sc[is - 4] >> 6) << 4);
            m1b = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4);
            int is2 = is + 1;
            d2b = (sc[is2 + 4] & 0x0f) | ((sc[is2 - 4] >> 6) << 4);
            m2b = (sc[is2 + 4] >> 4) | ((sc[is2] >> 6) << 4);
        }
        float d1 = d * (float)d1b, m1 = min * (float)m1b;
        float d2 = d * (float)d2b, m2 = min * (float)m2b;
        const uint8_t* q = blk + 16 + j * 32;
        const float* xb = x + (size_t)sub * 64;
        float bsum = 0.0f;
        #pragma unroll
        for (int l = 0; l < 32; ++l) {
            bsum += (d1 * (float)(q[l] & 0x0f) - m1) * xb[l];
            bsum += (d2 * (float)(q[l] >> 4) - m2) * xb[l + 32];
        }
        acc += bsum;
    }
    return acc;
}

__device__ __forceinline__ float dot_q5_k_row(const uint8_t* w, const float* x, int n_cols, int lane) {
    int nb = n_cols >> 8;
    int n_sub = nb << 2;
    float acc = 0.0f;
    for (int sub = lane; sub < n_sub; sub += 32) {
        int b = sub >> 2;
        int j = sub & 3;
        int is = j * 2;
        const uint8_t* blk = w + (size_t)b * 176;
        float d = rd_f16(blk);
        float min = rd_f16(blk + 2);
        const uint8_t* sc = blk + 4;
        const uint8_t* qh = blk + 16;
        uint8_t d1b, m1b, d2b, m2b;
        if (is < 4) {
            d1b = sc[is] & 63; m1b = sc[is + 4] & 63;
            d2b = sc[is + 1] & 63; m2b = sc[is + 5] & 63;
        } else {
            d1b = (sc[is + 4] & 0x0f) | ((sc[is - 4] >> 6) << 4);
            m1b = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4);
            int is2 = is + 1;
            d2b = (sc[is2 + 4] & 0x0f) | ((sc[is2 - 4] >> 6) << 4);
            m2b = (sc[is2 + 4] >> 4) | ((sc[is2] >> 6) << 4);
        }
        float d1 = d * (float)d1b, m1 = min * (float)m1b;
        float d2 = d * (float)d2b, m2 = min * (float)m2b;
        uint8_t u1 = (uint8_t)(1u << (2 * j));
        uint8_t u2 = (uint8_t)(2u << (2 * j));
        const uint8_t* q = blk + 48 + j * 32;
        const float* xb = x + (size_t)sub * 64;
        float bsum = 0.0f;
        #pragma unroll
        for (int l = 0; l < 32; ++l) {
            float v1 = (float)((q[l] & 0x0f) + ((qh[l] & u1) ? 16 : 0));
            float v2 = (float)((q[l] >> 4) + ((qh[l] & u2) ? 16 : 0));
            bsum += (d1 * v1 - m1) * xb[l];
            bsum += (d2 * v2 - m2) * xb[l + 32];
        }
        acc += bsum;
    }
    return acc;
}

__device__ __forceinline__ float dot_q6_k_row(const uint8_t* w, const float* x, int n_cols, int lane) {
    int nb = n_cols >> 8;
    // 2 chunks of 128 per block -> sub in 0..(nb*2)
    int n_sub = nb << 1;
    float acc = 0.0f;
    for (int sub = lane; sub < n_sub; sub += 32) {
        int b = sub >> 1;
        int c = sub & 1;
        const uint8_t* blk = w + (size_t)b * 210;
        const uint8_t* ql = blk + c * 64;
        const uint8_t* qh = blk + 128 + c * 32;
        const int8_t* sc = (const int8_t*)(blk + 192 + c * 8);
        float d = rd_f16(blk + 208);
        const float* xb = x + (size_t)sub * 128;
        float bsum = 0.0f;
        #pragma unroll
        for (int l = 0; l < 32; ++l) {
            int is = l >> 4;
            int q1 = (int)((ql[l] & 0x0f) | (((qh[l] >> 0) & 3) << 4)) - 32;
            int q2 = (int)((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) - 32;
            int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            bsum += d * (float)sc[is + 0] * (float)q1 * xb[l];
            bsum += d * (float)sc[is + 2] * (float)q2 * xb[l + 32];
            bsum += d * (float)sc[is + 4] * (float)q3 * xb[l + 64];
            bsum += d * (float)sc[is + 6] * (float)q4 * xb[l + 96];
        }
        acc += bsum;
    }
    return acc;
}

__device__ __forceinline__ float dot_iq3_s_row(const uint8_t* w, const float* x, int n_cols, int lane) {
    // 8 groups of 32 elements per 256-elem block
    int n_sub = n_cols >> 5;
    float acc = 0.0f;
    for (int sub = lane; sub < n_sub; sub += 32) {
        int b = sub >> 3;
        int ib32 = sub & 7;
        int ib = ib32 >> 1;
        int half_idx = ib32 & 1;
        const uint8_t* blk = w + (size_t)b * 110;
        float d = rd_f16(blk);
        uint8_t sc_b = blk[106 + ib];
        float db = d * (float)(1 + 2 * (half_idx ? (sc_b >> 4) : (sc_b & 0x0f)));
        uint32_t qh = (uint32_t)blk[66 + ib * 2 + half_idx];
        const uint8_t* qs = blk + 2 + ib * 16 + half_idx * 8;
        const uint8_t* signs = blk + 74 + ib * 8 + half_idx * 4;
        const float* xb = x + (size_t)sub * 32;
        float bsum = 0.0f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint32_t idx1 = (uint32_t)qs[2 * l] | ((qh << (8 - 2 * l)) & 256u);
            uint32_t idx2 = (uint32_t)qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256u);
            uint32_t g1 = D_IQ3S_GRID[idx1];
            uint32_t g2 = D_IQ3S_GRID[idx2];
            uint8_t sg = signs[l];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v1 = (float)((g1 >> (8 * j)) & 0xffu) * ((sg & D_KMASK_IQ2XS[j]) ? -1.0f : 1.0f);
                float v2 = (float)((g2 >> (8 * j)) & 0xffu) * ((sg & D_KMASK_IQ2XS[j + 4]) ? -1.0f : 1.0f);
                bsum += v1 * xb[l * 8 + j] + v2 * xb[l * 8 + j + 4];
            }
        }
        acc += db * bsum;
    }
    return acc;
}

__device__ __forceinline__ float dot_iq3_xxs_row(const uint8_t* w, const float* x, int n_cols, int lane) {
    int n_sub = n_cols >> 5;
    float acc = 0.0f;
    for (int sub = lane; sub < n_sub; sub += 32) {
        int b = sub >> 3;
        int ib32 = sub & 7;
        const uint8_t* blk = w + (size_t)b * 98;
        float d = rd_f16(blk);
        const uint8_t* qs = blk + 2 + ib32 * 8;
        uint32_t aux32 = rd_u32(blk + 66 + ib32 * 4);
        float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
        const float* xb = x + (size_t)sub * 32;
        float bsum = 0.0f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint8_t sg = (uint8_t)ksigns_iq2xs_dev((aux32 >> (7 * l)) & 127u);
            uint32_t g1 = D_IQ3XXS_GRID[qs[2 * l]];
            uint32_t g2 = D_IQ3XXS_GRID[qs[2 * l + 1]];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v1 = (float)((g1 >> (8 * j)) & 0xffu) * ((sg & D_KMASK_IQ2XS[j]) ? -1.0f : 1.0f);
                float v2 = (float)((g2 >> (8 * j)) & 0xffu) * ((sg & D_KMASK_IQ2XS[j + 4]) ? -1.0f : 1.0f);
                bsum += v1 * xb[l * 8 + j] + v2 * xb[l * 8 + j + 4];
            }
        }
        acc += db * bsum;
    }
    return acc;
}

__device__ __forceinline__ float dot_iq2_s_row(const uint8_t* w, const float* x, int n_cols, int lane) {
    int n_sub = n_cols >> 5;
    float acc = 0.0f;
    for (int sub = lane; sub < n_sub; sub += 32) {
        int b = sub >> 3;
        int ib32 = sub & 7;
        const uint8_t* blk = w + (size_t)b * 82;
        float d = rd_f16(blk);
        const uint8_t* qs = blk + 2 + ib32 * 4;
        const uint8_t* sg = blk + 34 + ib32 * 4;
        uint32_t qh = (uint32_t)blk[66 + ib32];
        uint8_t sc = blk[74 + ib32];
        float db0 = d * (0.5f + (float)(sc & 0x0f)) * 0.25f;
        float db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
        const float* xb = x + (size_t)sub * 32;
        float bsum = 0.0f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            float dl = (l < 2) ? db0 : db1;
            uint32_t idx = (uint32_t)qs[l] | ((qh << (8 - 2 * l)) & 0x300u);
            uint64_t grid = D_IQ2S_GRID[idx];
            float lsum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float gv = (float)((grid >> (8 * j)) & 0xffu);
                float sv = (sg[l] & D_KMASK_IQ2XS[j]) ? -1.0f : 1.0f;
                lsum += gv * sv * xb[l * 8 + j];
            }
            acc += dl * lsum;
        }
    }
    return acc;
}

__device__ __forceinline__ float dot_iq2_xxs_row(const uint8_t* w, const float* x, int n_cols, int lane) {
    int n_sub = n_cols >> 5;
    float acc = 0.0f;
    for (int sub = lane; sub < n_sub; sub += 32) {
        int b = sub >> 3;
        int ib32 = sub & 7;
        const uint8_t* blk = w + (size_t)b * 66;
        float d = rd_f16(blk);
        uint32_t aux0 = rd_u32(blk + 2 + ib32 * 8);
        uint32_t aux1 = rd_u32(blk + 6 + ib32 * 8);
        float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
        const float* xb = x + (size_t)sub * 32;
        float bsum = 0.0f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint64_t grid = D_IQ2XXS_GRID[(aux0 >> (8 * l)) & 0xffu];
            uint8_t sg = (uint8_t)ksigns_iq2xs_dev((aux1 >> (7 * l)) & 127u);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float gv = (float)((grid >> (8 * j)) & 0xffu);
                float sv = (sg & D_KMASK_IQ2XS[j]) ? -1.0f : 1.0f;
                bsum += gv * sv * xb[l * 8 + j];
            }
        }
        acc += db * bsum;
    }
    return acc;
}

__device__ __forceinline__ float dot_iq2_xs_row(const uint8_t* w, const float* x, int n_cols, int lane) {
    int n_sub = n_cols >> 5;
    float acc = 0.0f;
    for (int sub = lane; sub < n_sub; sub += 32) {
        int b = sub >> 3;
        int ib32 = sub & 7;
        const uint8_t* blk = w + (size_t)b * 74;
        float d = rd_f16(blk);
        uint8_t sc = blk[66 + ib32];
        float db0 = d * (0.5f + (float)(sc & 0x0f)) * 0.25f;
        float db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
        const uint8_t* qp = blk + 2 + ib32 * 8;
        const float* xb = x + (size_t)sub * 32;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint16_t q16 = rd_u16(qp + l * 2);
            uint64_t grid = D_IQ2XS_GRID[q16 & 511u];
            uint8_t sg = (uint8_t)ksigns_iq2xs_dev(q16 >> 9);
            float dl = (l < 2) ? db0 : db1;
            float lsum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float gv = (float)((grid >> (8 * j)) & 0xffu);
                float sv = (sg & (1u << j)) ? -1.0f : 1.0f;
                lsum += gv * sv * xb[l * 8 + j];
            }
            acc += dl * lsum;
        }
    }
    return acc;
}

// Fast 3-instruction RDNA4 (`gfx12`) OCP MXFP4 (4 nibbles in 4 bytes) -> exact OCP FP8 E4M3 unpack.
// Every E2M1 magnitude {0, 0.5, 1, 1.5, 2, 3, 4, 6} is bit-exact in E4M3:
//   MAG0_LO = {0.0=0x00, 0.5=0x30, 1.0=0x38, 1.5=0x3c} = 0x3c383000u
//   MAG0_HI = {2.0=0x40, 3.0=0x44, 4.0=0x48, 6.0=0x4c} = 0x4c484440u
// Sign bit (bit 3 of E2M1) shifts directly into FP8 sign bit (bit 7).
__device__ __forceinline__ uint32_t mxfp4_4nib_to_e4m3(uint32_t q4) {
    return __builtin_amdgcn_perm(0x4c484440u, 0x3c383000u, q4 & 0x07070707u)
         | ((q4 & 0x08080808u) << 4);
}

// Fast 6-instruction RDNA4 4-nibble -> 4 x int8 LUT unpack via two `v_perm_b32` + sign mask.
__device__ __forceinline__ uint32_t lut16_4nib_to_i8(
    uint32_t q4,
    uint32_t lo0, uint32_t lo1,
    uint32_t hi0, uint32_t hi1
) {
    uint32_t m4 = q4 & 0x07070707u;
    uint32_t p0 = __builtin_amdgcn_perm(lo1, lo0, m4);
    uint32_t p1 = __builtin_amdgcn_perm(hi1, hi0, m4);
    uint32_t smask = ((q4 >> 3) & 0x01010101u) * 0xffu;
    return (p1 & smask) | (p0 & ~smask);
}

__device__ __forceinline__ float dot_mxfp4_row(const uint8_t* w, const float* x, int n_cols, int lane) {
    int n_blk = n_cols >> 5;
    float acc = 0.0f;
    for (int b = lane; b < n_blk; b += 32) {
        const uint8_t* blk = w + (size_t)b * 17;
        float d = e8m0_to_fp32_dev(blk[0]);
        const float* xb = x + (size_t)b * 32;
        float bsum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t raw;
            memcpy(&raw, blk + 1 + j * 4, 4);
            uint32_t e_lo = mxfp4_4nib_to_e4m3(raw & 0x0f0f0f0fu);
            uint32_t e_hi = mxfp4_4nib_to_e4m3((raw >> 4) & 0x0f0f0f0fu);
            const float* xl = xb + j * 4;
            const float* xh = xb + 16 + j * 4;
#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
            bsum = fmaf(__builtin_amdgcn_cvt_f32_fp8(e_lo, 0), xl[0], bsum);
            bsum = fmaf(__builtin_amdgcn_cvt_f32_fp8(e_lo, 1), xl[1], bsum);
            bsum = fmaf(__builtin_amdgcn_cvt_f32_fp8(e_lo, 2), xl[2], bsum);
            bsum = fmaf(__builtin_amdgcn_cvt_f32_fp8(e_lo, 3), xl[3], bsum);
            bsum = fmaf(__builtin_amdgcn_cvt_f32_fp8(e_hi, 0), xh[0], bsum);
            bsum = fmaf(__builtin_amdgcn_cvt_f32_fp8(e_hi, 1), xh[1], bsum);
            bsum = fmaf(__builtin_amdgcn_cvt_f32_fp8(e_hi, 2), xh[2], bsum);
            bsum = fmaf(__builtin_amdgcn_cvt_f32_fp8(e_hi, 3), xh[3], bsum);
#else
            bsum += fp8_e4m3_to_f32_sw((uint8_t)(e_lo)) * xl[0]
                  + fp8_e4m3_to_f32_sw((uint8_t)(e_lo >> 8)) * xl[1]
                  + fp8_e4m3_to_f32_sw((uint8_t)(e_lo >> 16)) * xl[2]
                  + fp8_e4m3_to_f32_sw((uint8_t)(e_lo >> 24)) * xl[3]
                  + fp8_e4m3_to_f32_sw((uint8_t)(e_hi)) * xh[0]
                  + fp8_e4m3_to_f32_sw((uint8_t)(e_hi >> 8)) * xh[1]
                  + fp8_e4m3_to_f32_sw((uint8_t)(e_hi >> 16)) * xh[2]
                  + fp8_e4m3_to_f32_sw((uint8_t)(e_hi >> 24)) * xh[3];
#endif
        }
        acc += d * bsum;
    }
    return acc;
}

__device__ __forceinline__ float dot_mxfp8_row(const uint8_t* w, const float* x, int n_cols, int lane) {
    int n_blk = n_cols >> 5;
    float acc = 0.0f;
    for (int b = lane; b < n_blk; b += 32) {
        const uint8_t* blk = w + (size_t)b * 33;
        float d = e8m0_to_fp32_dev(blk[0]);
        const float* xb = x + (size_t)b * 32;
        float bsum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            bsum += fp8_e4m3_to_f32(blk[1 + j]) * xb[j];
        }
        acc += d * bsum;
    }
    return acc;
}

__device__ __forceinline__ float eval_quant_dot_lane(
    int qt, const uint8_t* w_row, const float* x, int n_cols, int lane
) {
    switch (qt) {
        case QT_F32: {
            float acc = 0.0f;
            for (int i = lane; i < n_cols; i += 32) acc += rd_f32(w_row + (size_t)i * 4) * x[i];
            return acc;
        }
        case QT_F16: {
            float acc = 0.0f;
            for (int i = lane; i < n_cols; i += 32) acc += rd_f16(w_row + (size_t)i * 2) * x[i];
            return acc;
        }
        case QT_BF16: {
            float acc = 0.0f;
            for (int i = lane; i < n_cols; i += 32) acc += rd_bf16(w_row + (size_t)i * 2) * x[i];
            return acc;
        }
        case QT_Q8_0:   return dot_q8_0_row(w_row, x, n_cols, lane);
        case QT_Q2_0:   return dot_q2_0_row(w_row, x, n_cols, lane);
        case QT_IQ4_NL: return dot_iq4_nl_row(w_row, x, n_cols, lane);
        case QT_IQ4_XS: return dot_iq4_xs_row(w_row, x, n_cols, lane);
        case QT_Q4_K:   return dot_q4_k_row(w_row, x, n_cols, lane);
        case QT_Q5_K:   return dot_q5_k_row(w_row, x, n_cols, lane);
        case QT_Q6_K:   return dot_q6_k_row(w_row, x, n_cols, lane);
        case QT_IQ3_S:  return dot_iq3_s_row(w_row, x, n_cols, lane);
        case QT_IQ3_XXS:return dot_iq3_xxs_row(w_row, x, n_cols, lane);
        case QT_IQ2_S:  return dot_iq2_s_row(w_row, x, n_cols, lane);
        case QT_IQ2_XS: return dot_iq2_xs_row(w_row, x, n_cols, lane);
        case QT_IQ2_XXS:return dot_iq2_xxs_row(w_row, x, n_cols, lane);
        case QT_MXFP4:  return dot_mxfp4_row(w_row, x, n_cols, lane);
        case QT_MXFP8:  return dot_mxfp8_row(w_row, x, n_cols, lane);
        default: return 0.0f;
    }
}

// Launch: grid = (ceil(n_rows / 4), n_tokens), block = 128 (4 Wave32 warps = 4 rows/block)
extern "C" __global__ void gemm_quant_f32(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_rows,
    int n_cols,
    size_t row_bytes,
    int quant_type
) {
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int row = (int)blockIdx.x * 4 + warp;
    int t = (int)blockIdx.y;
    if (row >= n_rows) return;

    const uint8_t* w_row = w + (size_t)row * row_bytes;
    const float* xt = x + (size_t)t * (size_t)n_cols;
    float acc = eval_quant_dot_lane(quant_type, w_row, xt, n_cols, lane);
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y[(size_t)t * (size_t)n_rows + (size_t)row] = acc;
    }
}

// Exact IEEE-FP32 shared-memory tiled GEMM (`BM=64, BN=64, BK=16`, `block = 256` = 16x16 threads, 4x4/thread).
// Used for F32 router/indexer/mHC projections when `nt > 16` (`8,704 B` LDS, 64x less VRAM weight traffic, exact FP32).
// Launch: grid = (ceil(n_rows / 64), ceil(n_tokens / 64), 1), block = (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) gemm_f32_tiled_gfx12(
    const float* __restrict__ w,     // [n_rows, n_cols]
    const float* __restrict__ x,     // [n_tokens, n_cols]
    float* __restrict__ y,           // [n_tokens, n_rows]
    int n_rows,
    int n_cols,
    int n_tokens
) {
    __shared__ float sh_w[64][17];
    __shared__ float sh_x[64][17];

    int tid = (int)threadIdx.x;
    int tx = tid & 15;   // 0..15 -> 4 rows of W (m_tile = tx*4 .. tx*4+3)
    int ty = tid >> 4;   // 0..15 -> 4 tokens of X (n_tile = ty*4 .. ty*4+3)
    int m0 = (int)blockIdx.x * 64;
    int n0 = (int)blockIdx.y * 64;

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    }

    int load_r = tid >> 2;         // 0..63
    int load_k = (tid & 3) * 4;    // 0, 4, 8, 12
    bool vec4_ok = ((n_cols & 3) == 0);
    int gm_load = m0 + load_r;
    int gn_load = n0 + load_r;
    const float* w_load_row = (gm_load < n_rows) ? (w + (size_t)gm_load * (size_t)n_cols) : nullptr;
    const float* x_load_row = (gn_load < n_tokens) ? (x + (size_t)gn_load * (size_t)n_cols) : nullptr;

    for (int k0 = 0; k0 < n_cols; k0 += 16) {
        int col = k0 + load_k;
        if (vec4_ok && col + 4 <= n_cols) {
            float4 w4 = w_load_row ? *(const float4*)(w_load_row + col) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 x4 = x_load_row ? *(const float4*)(x_load_row + col) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            sh_w[load_r][load_k + 0] = w4.x; sh_w[load_r][load_k + 1] = w4.y;
            sh_w[load_r][load_k + 2] = w4.z; sh_w[load_r][load_k + 3] = w4.w;
            sh_x[load_r][load_k + 0] = x4.x; sh_x[load_r][load_k + 1] = x4.y;
            sh_x[load_r][load_k + 2] = x4.z; sh_x[load_r][load_k + 3] = x4.w;
        } else {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int cc = col + c;
                sh_w[load_r][load_k + c] = (w_load_row && cc < n_cols) ? w_load_row[cc] : 0.0f;
                sh_x[load_r][load_k + c] = (x_load_row && cc < n_cols) ? x_load_row[cc] : 0.0f;
            }
        }
        barrier_lds();

        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float wv[4], xv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) wv[i] = sh_w[tx * 4 + i][kk];
            #pragma unroll
            for (int j = 0; j < 4; ++j) xv[j] = sh_x[ty * 4 + j][kk];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = fmaf(wv[i], xv[j], acc[i][j]);
                }
            }
        }
        barrier_lds();
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int gn = n0 + ty * 4 + j;
        if (gn < n_tokens) {
            float* y_row = y + (size_t)gn * (size_t)n_rows;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int gm = m0 + tx * 4 + i;
                if (gm < n_rows) y_row[gm] = acc[i][j];
            }
        }
    }
}

__device__ __forceinline__ void unpack_quant_8_f32(
    int qt,
    const uint8_t* w_row,
    int col8,
    int n_cols,
    float* out8
);

// Embedding gather & dequant directly on GPU (supports IQ4_XS or any standard quant type).
extern "C" __global__ void embed_gather_f32(
    const uint8_t* __restrict__ tok_embd,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ out,
    int n_embd,
    size_t row_bytes,
    int quant_type,
    int n_tokens
) {
    int t = (int)blockIdx.x;
    int col = (int)threadIdx.x; // step by blockDim.x if n_embd > blockDim.x
    if (t >= n_tokens) return;

    int tid_tok = token_ids[t];
    const uint8_t* row = tok_embd + (size_t)tid_tok * row_bytes;
    float* dst = out + (size_t)t * (size_t)n_embd;

    if (quant_type != QT_IQ4_XS
        && quant_type != QT_BF16
        && quant_type != QT_F16
        && quant_type != QT_F32
        && quant_type != QT_Q8_0) {
        for (int col8 = col * 8; col8 < n_embd; col8 += (int)blockDim.x * 8) {
            float tmp[8];
            unpack_quant_8_f32(quant_type, row, col8, n_embd, tmp);
            int rem = n_embd - col8;
            if (rem >= 8 && (((uintptr_t)(dst + col8) & 15u) == 0u)) {
                *(float4*)(dst + col8)     = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
                *(float4*)(dst + col8 + 4) = make_float4(tmp[4], tmp[5], tmp[6], tmp[7]);
            } else {
                for (int j = 0; j < rem && j < 8; ++j) {
                    dst[col8 + j] = tmp[j];
                }
            }
        }
        return;
    }

    for (int c = col; c < n_embd; c += (int)blockDim.x) {
        if (quant_type == QT_IQ4_XS) {
            int b = c >> 8;
            int in_b = c & 255;
            int ib = in_b >> 5;
            int in_ib = in_b & 31;
            const uint8_t* blk = row + (size_t)b * 136;
            float d = rd_f16(blk);
            uint16_t sh = rd_u16(blk + 2);
            const uint8_t* sl = blk + 4;
            int ls = (int)((sl[ib >> 1] >> (4 * (ib & 1))) & 0x0f) | (((int)((sh >> (2 * ib)) & 3)) << 4);
            float dl = d * (float)(ls - 32);
            uint8_t byte = blk[8 + ib * 16 + (in_ib & 15)];
            uint8_t nib = (in_ib < 16) ? (byte & 0x0f) : (byte >> 4);
            dst[c] = dl * iq4nl_val(nib);
        } else if (quant_type == QT_BF16) {
            dst[c] = rd_bf16(row + (size_t)c * 2);
        } else if (quant_type == QT_F16) {
            dst[c] = rd_f16(row + (size_t)c * 2);
        } else if (quant_type == QT_F32) {
            dst[c] = rd_f32(row + (size_t)c * 4);
        } else if (quant_type == QT_Q8_0) {
            int b = c >> 5;
            int j = c & 31;
            const uint8_t* blk = row + (size_t)b * 34;
            dst[c] = rd_f16(blk) * (float)((const int8_t*)(blk + 2))[j];
        }
    }
}

// Launch: grid = n_tokens, block = 256. Softmax over all n_experts, select top_k (<= 16), normalize weights to sum 1.
// Pure-register Wave32 MoE router softmax + top-k (`n_experts <= 1024`, `top_k <= 32`).
// Launch: grid = (n_tokens, 1, 1), block = 32.
extern "C" __global__ void moe_topk_softmax_f32(
    const float* __restrict__ logits, // [n_tokens, n_experts]
    int32_t* __restrict__ top_idx,    // [n_tokens, top_k]
    float* __restrict__ top_wts,      // [n_tokens, top_k]
    int n_experts,
    int top_k
) {
    int t = (int)blockIdx.x;
    int lane = (int)threadIdx.x;
    const float* lr = logits + (size_t)t * (size_t)n_experts;
    if (n_experts == 512) {
        float vals[16];
        float lmax = -1e30f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float v = lr[lane + (i << 5)];
            vals[i] = v;
            lmax = fmaxf(lmax, v);
        }
        float max_v = warp_reduce_max(lmax);

        float esum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float ev = expf(vals[i] - max_v);
            vals[i] = ev;
            esum += ev;
        }
        float inv_sum = 1.0f / fmaxf(warp_reduce_sum(esum), 1e-12f);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            vals[i] *= inv_sum;
        }

        int32_t* o_idx = top_idx + (size_t)t * (size_t)top_k;
        float* o_wt = top_wts + (size_t)t * (size_t)top_k;
        float sel_sum = 0.0f;
        int my_idx = 0;
        float my_wt = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float best_p = -1.0f;
            int best_e = 512;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                int e = lane + (i << 5);
                float p = vals[i];
                if (p > best_p || (p == best_p && e < best_e)) {
                    best_p = p;
                    best_e = e;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float op = __shfl_xor(best_p, off, 32);
                int oe = __shfl_xor(best_e, off, 32);
                if (op > best_p || (op == best_p && oe < best_e)) {
                    best_p = op;
                    best_e = oe;
                }
            }
            if (lane == k) {
                my_idx = best_e;
                my_wt = best_p;
            }
            sel_sum += best_p;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (best_e == lane + (i << 5)) vals[i] = -2.0f;
            }
        }
        float inv_sel = (sel_sum > 0.0f) ? (1.0f / sel_sum) : 0.0f;
        if (lane < top_k) {
            o_idx[lane] = my_idx;
            o_wt[lane] = my_wt * inv_sel;
        }
        return;
    }

    int n_chunks = (n_experts + 31) >> 5;
    float vals[32];
    float lmax = -1e30f;
    for (int i = 0; i < n_chunks; ++i) {
        int e = lane + (i << 5);
        float v = (e < n_experts) ? lr[e] : -1e30f;
        vals[i] = v;
        lmax = fmaxf(lmax, v);
    }
    float max_v = warp_reduce_max(lmax);

    float esum = 0.0f;
    for (int i = 0; i < n_chunks; ++i) {
        int e = lane + (i << 5);
        float ev = (e < n_experts) ? expf(vals[i] - max_v) : 0.0f;
        vals[i] = ev;
        esum += ev;
    }
    float inv_sum = 1.0f / fmaxf(warp_reduce_sum(esum), 1e-12f);
    for (int i = 0; i < n_chunks; ++i) {
        vals[i] *= inv_sum;
    }

    int32_t* o_idx = top_idx + (size_t)t * (size_t)top_k;
    float* o_wt = top_wts + (size_t)t * (size_t)top_k;
    float sel_sum = 0.0f;
    int my_idx = 0;
    float my_wt = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float best_p = -1.0f;
        int best_e = n_experts;
        for (int i = 0; i < n_chunks; ++i) {
            int e = lane + (i << 5);
            float p = (e < n_experts) ? vals[i] : -2.0f;
            if (p > best_p || (p == best_p && e < best_e)) {
                best_p = p;
                best_e = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float op = __shfl_xor(best_p, off, 32);
            int oe = __shfl_xor(best_e, off, 32);
            if (op > best_p || (op == best_p && oe < best_e)) {
                best_p = op;
                best_e = oe;
            }
        }
        if (lane == k) {
            my_idx = best_e;
            my_wt = best_p;
        }
        sel_sum += best_p;
        if ((best_e & 31) == lane) {
            vals[best_e >> 5] = -2.0f;
        }
    }
    float inv_sel = (sel_sum > 0.0f) ? (1.0f / sel_sum) : 0.0f;
    if (lane < top_k) {
        o_idx[lane] = my_idx;
        o_wt[lane] = my_wt * inv_sel;
    }
}

extern "C" __global__ void moe_topk_softmax_large_f32(
    const float* __restrict__ logits,
    int32_t* __restrict__ top_idx,
    float* __restrict__ top_wts,
    int n_experts,
    int top_k
) {
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int n_warps = (int)blockDim.x >> 5;

    const float* lr = logits + (size_t)t * (size_t)n_experts;
    __shared__ float sh_vals[2048];
    __shared__ float sh_warp[8];

    float lmax = -1e30f;
    for (int i = tid; i < n_experts; i += (int)blockDim.x) {
        float v = lr[i];
        sh_vals[i] = v;
        lmax = fmaxf(lmax, v);
    }
    lmax = warp_reduce_max(lmax);
    if (lane == 0) sh_warp[wid] = lmax;
    barrier_lds();
    if (wid == 0) {
        float gmax = (lane < n_warps) ? sh_warp[lane] : -1e30f;
        gmax = warp_reduce_max(gmax);
        if (lane == 0) sh_warp[0] = gmax;
    }
    barrier_lds();
    float max_v = sh_warp[0];

    float esum = 0.0f;
    for (int i = tid; i < n_experts; i += (int)blockDim.x) {
        float e = expf(sh_vals[i] - max_v);
        sh_vals[i] = e;
        esum += e;
    }
    esum = warp_reduce_sum(esum);
    if (lane == 0) sh_warp[wid] = esum;
    barrier_lds();
    if (wid == 0) {
        float tot = (lane < n_warps) ? sh_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) sh_warp[0] = tot;
    }
    barrier_lds();
    float inv_sum = 1.0f / fmaxf(sh_warp[0], 1e-12f);
    for (int i = tid; i < n_experts; i += (int)blockDim.x) {
        sh_vals[i] *= inv_sum;
    }
    barrier_lds();

    if (tid == 0) {
        int32_t* o_idx = top_idx + (size_t)t * (size_t)top_k;
        float* o_wt = top_wts + (size_t)t * (size_t)top_k;
        float sel_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int best_e = 0;
            float best_p = -1.0f;
            for (int e = 0; e < n_experts; ++e) {
                float p = sh_vals[e];
                if (p > best_p) {
                    best_p = p;
                    best_e = e;
                }
            }
            o_idx[k] = best_e;
            o_wt[k] = best_p;
            sel_sum += best_p;
            sh_vals[best_e] = -2.0f;
        }
        float inv_sel = (sel_sum > 0.0f) ? (1.0f / sel_sum) : 0.0f;
        for (int k = 0; k < top_k; ++k) {
            o_wt[k] *= inv_sel;
        }
    }
}

// Fused resident-expert gate_up+silu GEMV for active (token, k) slot if expert slot >= 0 in `gpu_slots[exp_id]`.
// Grid = (ceil(n_ff / 4), top_k, n_tokens), block = 128.
// Produces `hidden_buf[t, k, n_ff]`.
extern "C" __global__ void moe_gate_up_resident_f32(
    const uint8_t* __restrict__ w_gate_gpu,
    const uint8_t* __restrict__ w_up_gpu,
    const int32_t* __restrict__ exp_to_slot, // [n_experts], -1 if on CPU
    const int32_t* __restrict__ top_idx,     // [n_tokens, top_k]
    const float* __restrict__ x,             // [n_tokens, n_embd]
    float* __restrict__ hidden_buf,          // [n_tokens, top_k, n_ff]
    int n_embd,
    int n_ff,
    int top_k,
    size_t row_bytes_gate,
    size_t row_bytes_up,
    int qt_gate,
    int qt_up,
    float swiglu_limit
) {
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int r = (int)blockIdx.x * 4 + warp;
    int k = (int)blockIdx.y;
    int t = (int)blockIdx.z;
    if (r >= n_ff) return;

    int exp_id = top_idx[(size_t)t * (size_t)top_k + (size_t)k];
    int slot = exp_to_slot[exp_id];
    if (slot < 0) return;

    size_t gate_exp_bytes = (size_t)n_ff * row_bytes_gate;
    size_t up_exp_bytes   = (size_t)n_ff * row_bytes_up;
    const uint8_t* g_row = w_gate_gpu + (size_t)slot * gate_exp_bytes + (size_t)r * row_bytes_gate;
    const uint8_t* u_row = w_up_gpu   + (size_t)slot * up_exp_bytes   + (size_t)r * row_bytes_up;
    const float* xt = x + (size_t)t * (size_t)n_embd;

    float gd = warp_reduce_sum(eval_quant_dot_lane(qt_gate, g_row, xt, n_embd, lane));
    float ud = warp_reduce_sum(eval_quant_dot_lane(qt_up,   u_row, xt, n_embd, lane));
    if (lane == 0) {
        hidden_buf[((size_t)t * (size_t)top_k + (size_t)k) * (size_t)n_ff + (size_t)r] =
            swiglu_eval_f32(gd, ud, swiglu_limit);
    }
}

// Resident-expert down projection accumulation into zero-initialized `moe_out[n_tokens, n_embd]`.
// Grid = (ceil(n_embd / 4), n_tokens), block = 128. Loops over k in 0..top_k on GPU for deterministic race-free sum!
extern "C" __global__ void moe_down_resident_accum_f32(
    const uint8_t* __restrict__ w_down_gpu,
    const int32_t* __restrict__ exp_to_slot,
    const int32_t* __restrict__ top_idx,
    const float* __restrict__ top_wts,
    const float* __restrict__ hidden_buf,
    float* __restrict__ moe_out,
    int n_embd,
    int n_ff,
    int top_k,
    size_t row_bytes_down,
    int qt_down
) {
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int r = (int)blockIdx.x * 4 + warp;
    int t = (int)blockIdx.y;
    if (r >= n_embd) return;

    size_t down_exp_bytes = (size_t)n_embd * row_bytes_down;
    const uint8_t* w_r = w_down_gpu + (size_t)r * row_bytes_down;
    const int32_t* tidx = top_idx + (size_t)t * (size_t)top_k;
    const float* twts = top_wts + (size_t)t * (size_t)top_k;
    const float* hbase = hidden_buf + (size_t)t * (size_t)top_k * (size_t)n_ff;

    float sum = 0.0f;
#define ACCUM_RESIDENT_QT(DOT_FN)                                                              \
    for (int k = 0; k < top_k; ++k) {                                                          \
        int slot = exp_to_slot[tidx[k]];                                                       \
        if (slot < 0) continue;                                                                \
        sum += twts[k] * DOT_FN(w_r + (size_t)slot * down_exp_bytes,                           \
                                hbase + (size_t)k * (size_t)n_ff, n_ff, lane);                 \
    }                                                                                          \
    break

    switch (qt_down) {
        case QT_F32:
            for (int k = 0; k < top_k; ++k) {
                int slot = exp_to_slot[tidx[k]];
                if (slot < 0) continue;
                const uint8_t* d_row = w_r + (size_t)slot * down_exp_bytes;
                const float* hid = hbase + (size_t)k * (size_t)n_ff;
                float acc = 0.0f;
                for (int i = lane; i < n_ff; i += 32) acc += rd_f32(d_row + (size_t)i * 4) * hid[i];
                sum += twts[k] * acc;
            }
            break;
        case QT_F16:
            for (int k = 0; k < top_k; ++k) {
                int slot = exp_to_slot[tidx[k]];
                if (slot < 0) continue;
                const uint8_t* d_row = w_r + (size_t)slot * down_exp_bytes;
                const float* hid = hbase + (size_t)k * (size_t)n_ff;
                float acc = 0.0f;
                for (int i = lane; i < n_ff; i += 32) acc += rd_f16(d_row + (size_t)i * 2) * hid[i];
                sum += twts[k] * acc;
            }
            break;
        case QT_BF16:
            for (int k = 0; k < top_k; ++k) {
                int slot = exp_to_slot[tidx[k]];
                if (slot < 0) continue;
                const uint8_t* d_row = w_r + (size_t)slot * down_exp_bytes;
                const float* hid = hbase + (size_t)k * (size_t)n_ff;
                float acc = 0.0f;
                for (int i = lane; i < n_ff; i += 32) acc += rd_bf16(d_row + (size_t)i * 2) * hid[i];
                sum += twts[k] * acc;
            }
            break;
        case QT_Q8_0:    ACCUM_RESIDENT_QT(dot_q8_0_row);
        case QT_Q2_0:    ACCUM_RESIDENT_QT(dot_q2_0_row);
        case QT_IQ4_NL:  ACCUM_RESIDENT_QT(dot_iq4_nl_row);
        case QT_IQ4_XS:  ACCUM_RESIDENT_QT(dot_iq4_xs_row);
        case QT_Q4_K:    ACCUM_RESIDENT_QT(dot_q4_k_row);
        case QT_Q5_K:    ACCUM_RESIDENT_QT(dot_q5_k_row);
        case QT_Q6_K:    ACCUM_RESIDENT_QT(dot_q6_k_row);
        case QT_IQ3_S:   ACCUM_RESIDENT_QT(dot_iq3_s_row);
        case QT_IQ3_XXS: ACCUM_RESIDENT_QT(dot_iq3_xxs_row);
        case QT_IQ2_S:   ACCUM_RESIDENT_QT(dot_iq2_s_row);
        case QT_IQ2_XS:  ACCUM_RESIDENT_QT(dot_iq2_xs_row);
        case QT_IQ2_XXS: ACCUM_RESIDENT_QT(dot_iq2_xxs_row);
        case QT_MXFP4:   ACCUM_RESIDENT_QT(dot_mxfp4_row);
        case QT_MXFP8:   ACCUM_RESIDENT_QT(dot_mxfp8_row);
        default: break;
    }
#undef ACCUM_RESIDENT_QT
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        moe_out[(size_t)t * (size_t)n_embd + (size_t)r] = sum;
    }
}

// Fast greedy argmax over logits [vocab_size] on GPU (single 256-thread block)
extern "C" __global__ void argmax_f32(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_idx,
    int vocab_size
) {
    int tid = (int)threadIdx.x;
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = tid; i < vocab_size; i += (int)blockDim.x) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float sh_v[256];
    __shared__ int32_t sh_i[256];
    sh_v[tid] = best_v;
    sh_i[tid] = best_i;
    barrier_lds();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sh_v[tid + s] > sh_v[tid]) {
            sh_v[tid] = sh_v[tid + s];
            sh_i[tid] = sh_i[tid + s];
        }
        barrier_lds();
    }
    if (tid == 0) *out_idx = sh_i[0];
}

// ========================= WAVE 2: UNIFIED 8-ELEM UNPACK, WMMA PREFILL, MULTI-TOKEN & BUCKETED MOE =========================

__device__ __forceinline__ void unpack_quant_8_f32(
    int qt,
    const uint8_t* w_row,
    int col8,
    int n_cols,
    float* out8
) {
    switch (qt) {
        case QT_F32: {
            if (col8 + 8 <= n_cols) {
                memcpy(out8, w_row + (size_t)col8 * 4, 32);
                return;
            }
            for (int j = 0; j < 8; ++j) {
                out8[j] = (col8 + j < n_cols) ? rd_f32(w_row + (size_t)(col8 + j) * 4) : 0.0f;
            }
            return;
        }
        case QT_F16: {
            if (col8 + 8 <= n_cols) {
                uint16_t h[8];
                memcpy(h, w_row + (size_t)col8 * 2, 16);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    __half_raw hr;
                    hr.x = h[j];
                    out8[j] = __half2float(__half(hr));
                }
                return;
            }
            for (int j = 0; j < 8; ++j) {
                out8[j] = (col8 + j < n_cols) ? rd_f16(w_row + (size_t)(col8 + j) * 2) : 0.0f;
            }
            return;
        }
        case QT_BF16: {
            if (col8 + 8 <= n_cols) {
                uint32_t u[4];
                memcpy(u, w_row + (size_t)col8 * 2, 16);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    out8[2 * j]     = __uint_as_float(u[j] << 16);
                    out8[2 * j + 1] = __uint_as_float(u[j] & 0xffff0000u);
                }
                return;
            }
            for (int j = 0; j < 8; ++j) {
                out8[j] = (col8 + j < n_cols) ? rd_bf16(w_row + (size_t)(col8 + j) * 2) : 0.0f;
            }
            return;
        }
        case QT_Q8_0: {
            int b = col8 >> 5;
            int in_b = col8 & 31;
            const uint8_t* blk = w_row + (size_t)b * 34;
            float d = rd_f16(blk);
            int8_t qs[8];
            memcpy(qs, blk + 2 + in_b, 8);
            #pragma unroll
            for (int j = 0; j < 8; ++j) out8[j] = d * (float)qs[j];
            return;
        }
        case QT_Q2_0: {
            int b = col8 >> 6;
            int in_b = col8 & 63;
            int quarter = in_b >> 4;
            int j0 = in_b & 15;
            int shift = quarter * 2;
            const uint8_t* blk = w_row + (size_t)b * 18;
            float d = rd_f16(blk);
            uint64_t q64;
            memcpy(&q64, blk + 2 + j0, 8);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int q = (int)(((q64 >> (8 * j)) >> shift) & 3ull) - 1;
                out8[j] = d * (float)q;
            }
            return;
        }
        case QT_IQ4_NL: {
            int b = col8 >> 5;
            int in_b = col8 & 31;
            int half = in_b >> 4;
            int j0 = in_b & 15;
            const uint8_t* blk = w_row + (size_t)b * 18;
            float d = rd_f16(blk);
            uint64_t q64;
            memcpy(&q64, blk + 2 + j0, 8);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t bq = (uint8_t)(q64 >> (8 * j));
                uint8_t nib = half ? (bq >> 4) : (bq & 0x0f);
                out8[j] = d * iq4nl_val(nib);
            }
            return;
        }
        case QT_IQ4_XS: {
            int b = col8 >> 8;
            int ib = (col8 >> 5) & 7;
            int in_ib = col8 & 31;
            int half = in_ib >> 4;
            int j0 = in_ib & 15;
            const uint8_t* blk = w_row + (size_t)b * 136;
            float d = rd_f16(blk);
            uint16_t sh = rd_u16(blk + 2);
            const uint8_t* sl = blk + 4;
            int ls = (int)((sl[ib >> 1] >> (4 * (ib & 1))) & 0x0f) | (((int)((sh >> (2 * ib)) & 3)) << 4);
            float dl = d * (float)(ls - 32);
            uint64_t q64;
            memcpy(&q64, blk + 8 + ib * 16 + j0, 8);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t bq = (uint8_t)(q64 >> (8 * j));
                uint8_t nib = half ? (bq >> 4) : (bq & 0x0f);
                out8[j] = dl * iq4nl_val(nib);
            }
            return;
        }
        case QT_Q4_K: {
            int b = col8 >> 8;
            int in_b = col8 & 255;
            int chunk = in_b >> 6;
            int half = (in_b >> 5) & 1;
            int l0 = in_b & 31;
            int is = chunk * 2 + half;
            const uint8_t* blk = w_row + (size_t)b * 144;
            float d = rd_f16(blk);
            float min = rd_f16(blk + 2);
            const uint8_t* sc = blk + 4;
            uint8_t db, mb;
            if (is < 4) {
                db = sc[is] & 63;
                mb = sc[is + 4] & 63;
            } else {
                db = (sc[is + 4] & 0x0f) | ((sc[is - 4] >> 6) << 4);
                mb = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4);
            }
            float dl = d * (float)db;
            float ml = min * (float)mb;
            uint64_t q64;
            memcpy(&q64, blk + 16 + chunk * 32 + l0, 8);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t bq = (uint8_t)(q64 >> (8 * j));
                uint8_t v = half ? (bq >> 4) : (bq & 0x0f);
                out8[j] = dl * (float)v - ml;
            }
            return;
        }
        case QT_Q5_K: {
            int b = col8 >> 8;
            int in_b = col8 & 255;
            int chunk = in_b >> 6;
            int half = (in_b >> 5) & 1;
            int l0 = in_b & 31;
            int is = chunk * 2 + half;
            const uint8_t* blk = w_row + (size_t)b * 176;
            float d = rd_f16(blk);
            float min = rd_f16(blk + 2);
            const uint8_t* sc = blk + 4;
            uint8_t db, mb;
            if (is < 4) {
                db = sc[is] & 63;
                mb = sc[is + 4] & 63;
            } else {
                db = (sc[is + 4] & 0x0f) | ((sc[is - 4] >> 6) << 4);
                mb = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4);
            }
            float dl = d * (float)db;
            float ml = min * (float)mb;
            uint64_t qh64, ql64;
            memcpy(&qh64, blk + 16 + l0, 8);
            memcpy(&ql64, blk + 48 + chunk * 32 + l0, 8);
            uint8_t u = (uint8_t)(1u << (2 * chunk + half));
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t lq = (uint8_t)(ql64 >> (8 * j));
                uint8_t hq = (uint8_t)(qh64 >> (8 * j));
                uint8_t low = half ? (lq >> 4) : (lq & 0x0f);
                float v = (float)(low + ((hq & u) ? 16 : 0));
                out8[j] = dl * v - ml;
            }
            return;
        }
        case QT_Q6_K: {
            int b = col8 >> 8;
            int in_b = col8 & 255;
            int c = (in_b >> 7) & 1;
            int quarter = (in_b >> 5) & 3;
            int l0 = in_b & 31;
            int is = l0 >> 4;
            const uint8_t* blk = w_row + (size_t)b * 210;
            uint64_t ql64, qh64;
            memcpy(&ql64, blk + c * 64 + ((quarter & 1) ? 32 : 0) + l0, 8);
            memcpy(&qh64, blk + 128 + c * 32 + l0, 8);
            int nib_shift = (quarter & 2) ? 4 : 0;
            int qh_shift = quarter * 2;
            const int8_t* sc = (const int8_t*)(blk + 192 + c * 8);
            float dsc = rd_f16(blk + 208) * (float)sc[is + quarter * 2];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t bql = (uint8_t)(ql64 >> (8 * j));
                uint8_t bqh = (uint8_t)(qh64 >> (8 * j));
                int q = (int)(((bql >> nib_shift) & 0x0f) | (((bqh >> qh_shift) & 3) << 4)) - 32;
                out8[j] = dsc * (float)q;
            }
            return;
        }
        case QT_IQ3_S: {
            int b = col8 >> 8;
            int sub = (col8 >> 5) & 7;
            int ib = sub >> 1;
            int half_idx = sub & 1;
            int l = (col8 & 31) >> 3;
            const uint8_t* blk = w_row + (size_t)b * 110;
            float d = rd_f16(blk);
            uint8_t sc_b = blk[106 + ib];
            float db = d * (float)(1 + 2 * (half_idx ? (sc_b >> 4) : (sc_b & 0x0f)));
            uint32_t qh = (uint32_t)blk[66 + ib * 2 + half_idx];
            uint16_t qs2;
            memcpy(&qs2, blk + 2 + ib * 16 + half_idx * 8 + 2 * l, 2);
            uint8_t sg = blk[74 + ib * 8 + half_idx * 4 + l];
            uint32_t idx1 = (uint32_t)(qs2 & 0xffu) | ((qh << (8 - 2 * l)) & 256u);
            uint32_t idx2 = (uint32_t)(qs2 >> 8) | ((qh << (7 - 2 * l)) & 256u);
            uint32_t g1 = D_IQ3S_GRID[idx1];
            uint32_t g2 = D_IQ3S_GRID[idx2];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float m1 = (float)((g1 >> (8 * j)) & 0xffu);
                float m2 = (float)((g2 >> (8 * j)) & 0xffu);
                out8[j]     = ((sg & (1u << j)) ? -db : db) * m1;
                out8[j + 4] = ((sg & (1u << (j + 4))) ? -db : db) * m2;
            }
            return;
        }
        case QT_IQ3_XXS: {
            int b = col8 >> 8;
            int ib32 = (col8 >> 5) & 7;
            int l = (col8 & 31) >> 3;
            const uint8_t* blk = w_row + (size_t)b * 98;
            float d = rd_f16(blk);
            uint16_t qs2;
            memcpy(&qs2, blk + 2 + ib32 * 8 + 2 * l, 2);
            uint32_t aux32 = rd_u32(blk + 66 + ib32 * 4);
            float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            uint8_t sg = (uint8_t)ksigns_iq2xs_dev((aux32 >> (7 * l)) & 127u);
            uint32_t g1 = D_IQ3XXS_GRID[qs2 & 0xffu];
            uint32_t g2 = D_IQ3XXS_GRID[qs2 >> 8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float m1 = (float)((g1 >> (8 * j)) & 0xffu);
                float m2 = (float)((g2 >> (8 * j)) & 0xffu);
                out8[j]     = ((sg & (1u << j)) ? -db : db) * m1;
                out8[j + 4] = ((sg & (1u << (j + 4))) ? -db : db) * m2;
            }
            return;
        }
        case QT_IQ2_S: {
            int b = col8 >> 8;
            int ib32 = (col8 >> 5) & 7;
            int l = (col8 & 31) >> 3;
            const uint8_t* blk = w_row + (size_t)b * 82;
            float d = rd_f16(blk);
            uint8_t sc = blk[74 + ib32];
            float dl = d * (0.5f + (float)((l < 2) ? (sc & 0x0f) : (sc >> 4))) * 0.25f;
            uint32_t qh = (uint32_t)blk[66 + ib32];
            uint8_t sg = blk[34 + ib32 * 4 + l];
            uint32_t idx = (uint32_t)blk[2 + ib32 * 4 + l] | ((qh << (8 - 2 * l)) & 0x300u);
            uint64_t grid = D_IQ2S_GRID[idx];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float m = (float)((grid >> (8 * j)) & 0xffu);
                out8[j] = ((sg & (1u << j)) ? -dl : dl) * m;
            }
            return;
        }
        case QT_IQ2_XXS: {
            int b = col8 >> 8;
            int ib32 = (col8 >> 5) & 7;
            int l = (col8 & 31) >> 3;
            const uint8_t* blk = w_row + (size_t)b * 66;
            float d = rd_f16(blk);
            uint8_t idx = blk[2 + ib32 * 8 + l];
            uint32_t aux1 = rd_u32(blk + 6 + ib32 * 8);
            float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
            uint8_t sg = (uint8_t)ksigns_iq2xs_dev((aux1 >> (7 * l)) & 127u);
            uint64_t grid = D_IQ2XXS_GRID[idx];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float m = (float)((grid >> (8 * j)) & 0xffu);
                out8[j] = ((sg & (1u << j)) ? -db : db) * m;
            }
            return;
        }
        case QT_IQ2_XS: {
            int b = col8 >> 8;
            int ib32 = (col8 >> 5) & 7;
            int l = (col8 & 31) >> 3;
            const uint8_t* blk = w_row + (size_t)b * 74;
            float d = rd_f16(blk);
            uint8_t sc = blk[66 + ib32];
            float dl = d * (0.5f + (float)((l < 2) ? (sc & 0x0f) : (sc >> 4))) * 0.25f;
            uint16_t q16 = rd_u16(blk + 2 + (ib32 * 4 + l) * 2);
            uint8_t sg = (uint8_t)ksigns_iq2xs_dev(q16 >> 9);
            uint64_t grid = D_IQ2XS_GRID[q16 & 511u];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float m = (float)((grid >> (8 * j)) & 0xffu);
                out8[j] = ((sg & (1u << j)) ? -dl : dl) * m;
            }
            return;
        }
        case QT_MXFP4: {
            int b = col8 >> 5;
            int sub = col8 & 31;
            const uint8_t* blk = w_row + (size_t)b * 17;
            float d = e8m0_to_fp32_dev(blk[0]);
            uint32_t w0, w1;
            memcpy(&w0, blk + 1 + (sub & 15), 4);
            memcpy(&w1, blk + 5 + (sub & 15), 4);
            uint32_t shift = (sub >= 16) ? 4u : 0u;
            uint32_t e0 = mxfp4_4nib_to_e4m3((w0 >> shift) & 0x0f0f0f0fu);
            uint32_t e1 = mxfp4_4nib_to_e4m3((w1 >> shift) & 0x0f0f0f0fu);
            fp8x8_e4m3_to_f32(((uint64_t)e1 << 32) | (uint64_t)e0, out8);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                out8[j] *= d;
            }
            return;
        }
        case QT_MXFP8: {
            int b = col8 >> 5;
            int sub = col8 & 31;
            const uint8_t* blk = w_row + (size_t)b * 33;
            float d = e8m0_to_fp32_dev(blk[0]);
            uint64_t packed;
            memcpy(&packed, blk + 1 + sub, 8);
            fp8x8_e4m3_to_f32(packed, out8);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                out8[j] *= d;
            }
            return;
        }
        default: {
            #pragma unroll
            for (int j = 0; j < 8; ++j) out8[j] = 0.0f;
            return;
        }
    }
}

struct ShLutIq3Xxs {
    uint32_t grid[256];
    uint8_t signs[128];
};

template <int QT> struct LutBuf {
    uint32_t dummy;
    __device__ __forceinline__ const void* init(int, int = 128) { return nullptr; }
};

template <> struct LutBuf<QT_IQ3_S> {
    uint32_t grid[512];
    __device__ __forceinline__ const void* init(int tid, int nt_b = 128) {
        for (int i = tid; i < 512; i += nt_b) grid[i] = D_IQ3S_GRID[i];
        return grid;
    }
};

template <> struct LutBuf<QT_IQ3_XXS> {
    ShLutIq3Xxs lut;
    __device__ __forceinline__ const void* init(int tid, int nt_b = 128) {
        for (int i = tid; i < 256; i += nt_b) lut.grid[i] = D_IQ3XXS_GRID[i];
        if (tid < 128) lut.signs[tid] = D_KSIGNS_IQ2XS[tid];
        return &lut;
    }
};

template <> struct LutBuf<QT_IQ2_S> {
    uint64_t grid[1024];
    __device__ __forceinline__ const void* init(int tid, int nt_b = 128) {
        for (int i = tid; i < 1024; i += nt_b) grid[i] = D_IQ2S_GRID[i];
        return grid;
    }
};

struct ShLutIq2Xxs {
    uint64_t grid[256];
    uint8_t signs[128];
};

template <> struct LutBuf<QT_IQ2_XXS> {
    ShLutIq2Xxs lut;
    __device__ __forceinline__ const void* init(int tid, int nt_b = 128) {
        for (int i = tid; i < 256; i += nt_b) lut.grid[i] = D_IQ2XXS_GRID[i];
        if (tid < 128) lut.signs[tid] = D_KSIGNS_IQ2XS[tid];
        return &lut;
    }
};

__device__ __forceinline__ float rd_f16_a2(const uint8_t* p) {
    __half_raw hr;
    hr.x = *(const uint16_t*)p;
    return __half2float(__half(hr));
}

__device__ __forceinline__ uint64_t rd_u64_a2(const uint8_t* p) {
    const uint16_t* u = (const uint16_t*)p;
    return (uint64_t)u[0] | ((uint64_t)u[1] << 16) | ((uint64_t)u[2] << 32) | ((uint64_t)u[3] << 48);
}

__device__ __forceinline__ uint64_t rd_u64_a4(const uint8_t* p) {
    const uint32_t* u = (const uint32_t*)p;
    return (uint64_t)u[0] | ((uint64_t)u[1] << 32);
}

// Compile-time single-quant 8-weight unpacker (`n_cols % 8 == 0`, optional `__shared__` LUT).
template <int QT>
__device__ __forceinline__ void unpack_quant_8_ct(
    const uint8_t* w_row,
    int col8,
    float* out8,
    const void* sh_lut
) {
    if (QT == QT_F32) {
        const float* fp = (const float*)(w_row + (size_t)col8 * 4);
        const float4 v0 = *(const float4*)fp;
        const float4 v1 = *(const float4*)(fp + 4);
        out8[0] = v0.x; out8[1] = v0.y; out8[2] = v0.z; out8[3] = v0.w;
        out8[4] = v1.x; out8[5] = v1.y; out8[6] = v1.z; out8[7] = v1.w;
        return;
    }
    if (QT == QT_BF16) {
        const uint4 v4 = *(const uint4*)(w_row + (size_t)col8 * 2);
        const uint32_t u[4] = {v4.x, v4.y, v4.z, v4.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            out8[2 * j]     = __uint_as_float(u[j] << 16);
            out8[2 * j + 1] = __uint_as_float(u[j] & 0xffff0000u);
        }
        return;
    }
    if (QT == QT_Q8_0) {
        int b = col8 >> 5;
        int in_b = col8 & 31;
        const uint8_t* blk = w_row + (size_t)b * 34;
        float d = rd_f16_a2(blk);
        uint64_t q64 = rd_u64_a2(blk + 2 + in_b);
        uint32_t qlo = (uint32_t)q64;
        uint32_t qhi = (uint32_t)(q64 >> 32);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int s0 = (int)(int8_t)((qlo >> (j * 8)) & 0xffu);
            int s1 = (int)(int8_t)((qhi >> (j * 8)) & 0xffu);
            out8[j]     = d * (float)s0;
            out8[j + 4] = d * (float)s1;
        }
        return;
    }
    if (QT == QT_Q2_0) {
        int b = col8 >> 6;
        int in_b = col8 & 63;
        int quarter = in_b >> 4;
        int j0 = in_b & 15;
        int shift = quarter * 2;
        const uint8_t* blk = w_row + (size_t)b * 18;
        float d = rd_f16_a2(blk);
        uint64_t q64 = rd_u64_a2(blk + 2 + j0);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = (int)(((q64 >> (8 * j)) >> shift) & 3ull) - 1;
            out8[j] = d * (float)q;
        }
        return;
    }
    if (QT == QT_IQ4_NL) {
        int b = col8 >> 5;
        int in_b = col8 & 31;
        int half = in_b >> 4;
        int j0 = in_b & 15;
        const uint8_t* blk = w_row + (size_t)b * 18;
        float d = rd_f16_a2(blk);
        uint64_t q64 = rd_u64_a2(blk + 2 + j0);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t bq = (uint8_t)(q64 >> (8 * j));
            uint8_t nib = half ? (bq >> 4) : (bq & 0x0f);
            out8[j] = d * iq4nl_val(nib);
        }
        return;
    }
    if (QT == QT_IQ4_XS) {
        int b = col8 >> 8;
        int ib = (col8 >> 5) & 7;
        int in_ib = col8 & 31;
        int half = in_ib >> 4;
        int j0 = in_ib & 15;
        const uint8_t* blk = w_row + (size_t)b * 136;
        float d = rd_f16_a2(blk);
        uint16_t sh = *(const uint16_t*)(blk + 2);
        const uint8_t* sl = blk + 4;
        int ls = (int)((sl[ib >> 1] >> (4 * (ib & 1))) & 0x0f) | (((int)((sh >> (2 * ib)) & 3)) << 4);
        float dl = d * (float)(ls - 32);
        uint64_t q64 = rd_u64_a4(blk + 8 + ib * 16 + j0);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t bq = (uint8_t)(q64 >> (8 * j));
            uint8_t nib = half ? (bq >> 4) : (bq & 0x0f);
            out8[j] = dl * iq4nl_val(nib);
        }
        return;
    }
    if (QT == QT_Q4_K) {
        int b = col8 >> 8;
        int in_b = col8 & 255;
        int chunk = in_b >> 6;
        int half = (in_b >> 5) & 1;
        int l0 = in_b & 31;
        int is = chunk * 2 + half;
        const uint8_t* blk = w_row + (size_t)b * 144;
        float d = rd_f16_a2(blk);
        float min = rd_f16_a2(blk + 2);
        const uint8_t* sc = blk + 4;
        uint8_t db, mb;
        if (is < 4) {
            db = sc[is] & 63;
            mb = sc[is + 4] & 63;
        } else {
            db = (sc[is + 4] & 0x0f) | ((sc[is - 4] >> 6) << 4);
            mb = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4);
        }
        float dl = d * (float)db;
        float ml = min * (float)mb;
        uint64_t q64 = rd_u64_a4(blk + 16 + chunk * 32 + l0);
        uint32_t qlo = (uint32_t)q64;
        uint32_t qhi = (uint32_t)(q64 >> 32);
        int sh = half ? 4 : 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t v0 = (qlo >> (j * 8 + sh)) & 0xfu;
            uint32_t v1 = (qhi >> (j * 8 + sh)) & 0xfu;
            out8[j]     = fmaf(dl, (float)v0, -ml);
            out8[j + 4] = fmaf(dl, (float)v1, -ml);
        }
        return;
    }
    if (QT == QT_Q5_K) {
        int b = col8 >> 8;
        int in_b = col8 & 255;
        int chunk = in_b >> 6;
        int half = (in_b >> 5) & 1;
        int l0 = in_b & 31;
        int is = chunk * 2 + half;
        const uint8_t* blk = w_row + (size_t)b * 176;
        float d = rd_f16_a2(blk);
        float min = rd_f16_a2(blk + 2);
        const uint8_t* sc = blk + 4;
        uint8_t db, mb;
        if (is < 4) {
            db = sc[is] & 63;
            mb = sc[is + 4] & 63;
        } else {
            db = (sc[is + 4] & 0x0f) | ((sc[is - 4] >> 6) << 4);
            mb = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4);
        }
        float dl = d * (float)db;
        float ml = min * (float)mb;
        uint64_t qh64 = rd_u64_a4(blk + 16 + l0);
        uint64_t ql64 = rd_u64_a4(blk + 48 + chunk * 32 + l0);
        uint32_t ql_lo = (uint32_t)ql64, ql_hi = (uint32_t)(ql64 >> 32);
        uint32_t qh_lo = (uint32_t)qh64, qh_hi = (uint32_t)(qh64 >> 32);
        int sh = half ? 4 : 0;
        int hb = 2 * chunk + half;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t l0v = (ql_lo >> (j * 8 + sh)) & 0xfu;
            uint32_t h0v = (qh_lo >> (j * 8 + hb)) & 1u;
            uint32_t l1v = (ql_hi >> (j * 8 + sh)) & 0xfu;
            uint32_t h1v = (qh_hi >> (j * 8 + hb)) & 1u;
            out8[j]     = fmaf(dl, (float)(l0v | (h0v << 4)), -ml);
            out8[j + 4] = fmaf(dl, (float)(l1v | (h1v << 4)), -ml);
        }
        return;
    }
    if (QT == QT_Q6_K) {
        int b = col8 >> 8;
        int in_b = col8 & 255;
        int c = (in_b >> 7) & 1;
        int quarter = (in_b >> 5) & 3;
        int l0 = in_b & 31;
        int is = l0 >> 4;
        const uint8_t* blk = w_row + (size_t)b * 210;
        uint64_t ql64 = rd_u64_a2(blk + c * 64 + ((quarter & 1) ? 32 : 0) + l0);
        uint64_t qh64 = rd_u64_a2(blk + 128 + c * 32 + l0);
        uint32_t ql_lo = (uint32_t)ql64, ql_hi = (uint32_t)(ql64 >> 32);
        uint32_t qh_lo = (uint32_t)qh64, qh_hi = (uint32_t)(qh64 >> 32);
        int nib_shift = (quarter & 2) ? 4 : 0;
        int qh_shift = quarter * 2;
        const int8_t* sc = (const int8_t*)(blk + 192 + c * 8);
        float dsc = rd_f16_a2(blk + 208) * (float)sc[is + quarter * 2];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int q0 = (int)(((ql_lo >> (j * 8 + nib_shift)) & 0xfu)
                         | (((qh_lo >> (j * 8 + qh_shift)) & 3u) << 4)) - 32;
            int q1 = (int)(((ql_hi >> (j * 8 + nib_shift)) & 0xfu)
                         | (((qh_hi >> (j * 8 + qh_shift)) & 3u) << 4)) - 32;
            out8[j]     = dsc * (float)q0;
            out8[j + 4] = dsc * (float)q1;
        }
        return;
    }
    if (QT == QT_IQ3_S) {
        int b = col8 >> 8;
        int sub = (col8 >> 5) & 7;
        int ib = sub >> 1;
        int half_idx = sub & 1;
        int l = (col8 & 31) >> 3;
        const uint8_t* blk = w_row + (size_t)b * 110;
        float d = rd_f16_a2(blk);
        uint8_t sc_b = blk[106 + ib];
        float db = d * (float)(1 + 2 * (half_idx ? (sc_b >> 4) : (sc_b & 0x0f)));
        uint32_t qh = (uint32_t)blk[66 + ib * 2 + half_idx];
        uint16_t qs2 = *(const uint16_t*)(blk + 2 + ib * 16 + half_idx * 8 + 2 * l);
        uint8_t sg = blk[74 + ib * 8 + half_idx * 4 + l];
        uint32_t idx1 = (uint32_t)(qs2 & 0xffu) | ((qh << (8 - 2 * l)) & 256u);
        uint32_t idx2 = (uint32_t)(qs2 >> 8) | ((qh << (7 - 2 * l)) & 256u);
        const uint32_t* tbl = sh_lut ? (const uint32_t*)sh_lut : D_IQ3S_GRID;
        uint32_t g1 = tbl[idx1];
        uint32_t g2 = tbl[idx2];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float m1 = (float)((g1 >> (8 * j)) & 0xffu);
            float m2 = (float)((g2 >> (8 * j)) & 0xffu);
            out8[j]     = ((sg & (1u << j)) ? -db : db) * m1;
            out8[j + 4] = ((sg & (1u << (j + 4))) ? -db : db) * m2;
        }
        return;
    }
    if (QT == QT_IQ3_XXS) {
        int b = col8 >> 8;
        int ib32 = (col8 >> 5) & 7;
        int l = (col8 & 31) >> 3;
        const uint8_t* blk = w_row + (size_t)b * 98;
        float d = rd_f16_a2(blk);
        uint16_t qs2 = *(const uint16_t*)(blk + 2 + ib32 * 8 + 2 * l);
        const uint16_t* a16 = (const uint16_t*)(blk + 66 + ib32 * 4);
        uint32_t aux32 = (uint32_t)a16[0] | ((uint32_t)a16[1] << 16);
        float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
        const ShLutIq3Xxs* luts = (const ShLutIq3Xxs*)sh_lut;
        uint32_t sg = ksigns_iq2xs_dev((aux32 >> (7 * l)) & 127u);
        uint32_t g1 = luts ? luts->grid[qs2 & 0xffu] : D_IQ3XXS_GRID[qs2 & 0xffu];
        uint32_t g2 = luts ? luts->grid[qs2 >> 8] : D_IQ3XXS_GRID[qs2 >> 8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float m1 = (float)((g1 >> (8 * j)) & 0xffu);
            float m2 = (float)((g2 >> (8 * j)) & 0xffu);
            out8[j]     = ((sg & (1u << j)) ? -db : db) * m1;
            out8[j + 4] = ((sg & (1u << (j + 4))) ? -db : db) * m2;
        }
        return;
    }
    if (QT == QT_IQ2_S) {
        int b = col8 >> 8;
        int ib32 = (col8 >> 5) & 7;
        int l = (col8 & 31) >> 3;
        const uint8_t* blk = w_row + (size_t)b * 82;
        float d = rd_f16_a2(blk);
        uint8_t sc = blk[74 + ib32];
        float dl = d * (0.5f + (float)((l < 2) ? (sc & 0x0f) : (sc >> 4))) * 0.25f;
        uint32_t qh = (uint32_t)blk[66 + ib32];
        uint32_t sg = (uint32_t)blk[34 + ib32 * 4 + l];
        uint32_t idx = (uint32_t)blk[2 + ib32 * 4 + l] | ((qh << (8 - 2 * l)) & 0x300u);
        const uint64_t* tbl = sh_lut ? (const uint64_t*)sh_lut : D_IQ2S_GRID;
        uint64_t grid = tbl[idx];
        uint32_t g_lo = (uint32_t)grid;
        uint32_t g_hi = (uint32_t)(grid >> 32);
        uint32_t dl_u = __float_as_uint(dl);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float m0 = (float)((g_lo >> (8 * j)) & 0xffu);
            float m1 = (float)((g_hi >> (8 * j)) & 0xffu);
            float s0 = __uint_as_float(dl_u ^ (((sg >> j) & 1u) << 31));
            float s1 = __uint_as_float(dl_u ^ (((sg >> (j + 4)) & 1u) << 31));
            out8[j]     = s0 * m0;
            out8[j + 4] = s1 * m1;
        }
        return;
    }
    if (QT == QT_IQ2_XXS) {
        int b = col8 >> 8;
        int ib32 = (col8 >> 5) & 7;
        int l = (col8 & 31) >> 3;
        const uint8_t* blk = w_row + (size_t)b * 66;
        float d = rd_f16_a2(blk);
        uint8_t idx = blk[2 + ib32 * 8 + l];
        const uint16_t* a16 = (const uint16_t*)(blk + 6 + ib32 * 8);
        uint32_t aux1 = (uint32_t)a16[0] | ((uint32_t)a16[1] << 16);
        float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
        const ShLutIq2Xxs* luts = (const ShLutIq2Xxs*)sh_lut;
        uint32_t sg = ksigns_iq2xs_dev((aux1 >> (7 * l)) & 127u);
        uint64_t grid = luts ? luts->grid[idx] : D_IQ2XXS_GRID[idx];
        uint32_t g_lo = (uint32_t)grid;
        uint32_t g_hi = (uint32_t)(grid >> 32);
        uint32_t db_u = __float_as_uint(db);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float m0 = (float)((g_lo >> (8 * j)) & 0xffu);
            float m1 = (float)((g_hi >> (8 * j)) & 0xffu);
            float s0 = __uint_as_float(db_u ^ (((sg >> j) & 1u) << 31));
            float s1 = __uint_as_float(db_u ^ (((sg >> (j + 4)) & 1u) << 31));
            out8[j]     = s0 * m0;
            out8[j + 4] = s1 * m1;
        }
        return;
    }
    if (QT == QT_IQ2_XS) {
        int b = col8 >> 8;
        int ib32 = (col8 >> 5) & 7;
        int l = (col8 & 31) >> 3;
        const uint8_t* blk = w_row + (size_t)b * 74;
        float d = rd_f16_a2(blk);
        uint8_t sc = blk[66 + ib32];
        float dl = d * (0.5f + (float)((l < 2) ? (sc & 0x0f) : (sc >> 4))) * 0.25f;
        uint16_t q16 = *(const uint16_t*)(blk + 2 + (ib32 * 4 + l) * 2);
        uint32_t sg = ksigns_iq2xs_dev(q16 >> 9);
        uint64_t grid = D_IQ2XS_GRID[q16 & 511u];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float m = (float)((grid >> (8 * j)) & 0xffu);
            out8[j] = ((sg & (1u << j)) ? -dl : dl) * m;
        }
        return;
    }
    if (QT == QT_MXFP4) {
        int b = col8 >> 5;
        int sub = col8 & 31;
        const uint8_t* blk = w_row + (size_t)b * 17;
        float d = e8m0_to_fp32_dev(blk[0]);
        uint32_t w0, w1;
        memcpy(&w0, blk + 1 + (sub & 15), 4);
        memcpy(&w1, blk + 5 + (sub & 15), 4);
        uint32_t shift = (sub >= 16) ? 4u : 0u;
        uint32_t e0 = mxfp4_4nib_to_e4m3((w0 >> shift) & 0x0f0f0f0fu);
        uint32_t e1 = mxfp4_4nib_to_e4m3((w1 >> shift) & 0x0f0f0f0fu);
        fp8x8_e4m3_to_f32(((uint64_t)e1 << 32) | (uint64_t)e0, out8);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            out8[j] *= d;
        }
        return;
    }
    if (QT == QT_MXFP8) {
        int b = col8 >> 5;
        int sub = col8 & 31;
        const uint8_t* blk = w_row + (size_t)b * 33;
        float d = e8m0_to_fp32_dev(blk[0]);
        uint64_t packed;
        memcpy(&packed, blk + 1 + sub, 8);
        fp8x8_e4m3_to_f32(packed, out8);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            out8[j] *= d;
        }
        return;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) out8[j] = 0.0f;
}

template <int QT>
__device__ __forceinline__ void unpack_quant_8_bf16_ct(
    const uint8_t* w_row,
    int col8,
    __bf16* out8,
    const void* sh_lut
) {
    if (QT == QT_F32) {
        const float* fp = (const float*)(w_row + (size_t)col8 * 4);
        const float4 v0 = *(const float4*)fp;
        const float4 v1 = *(const float4*)(fp + 4);
        out8[0] = v0.x; out8[1] = v0.y; out8[2] = v0.z; out8[3] = v0.w;
        out8[4] = v1.x; out8[5] = v1.y; out8[6] = v1.z; out8[7] = v1.w;
        return;
    }
    if (QT == QT_BF16) {
        memcpy(out8, w_row + (size_t)col8 * 2, 16);
        return;
    }
    float tmp[8];
    unpack_quant_8_ct<QT>(w_row, col8, tmp, sh_lut);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        out8[j] = f32_to_bf16_rtne(tmp[j]);
    }
}

__device__ __forceinline__ void unpack_quant_8_bf16(
    int qt,
    const uint8_t* w_row,
    int col8,
    int n_cols,
    __bf16* out8
) {
    if (qt == QT_BF16 && col8 + 8 <= n_cols) {
        memcpy(out8, w_row + (size_t)col8 * 2, 16);
        return;
    }
    float tmp[8];
    unpack_quant_8_f32(qt, w_row, col8, n_cols, tmp);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        out8[j] = f32_to_bf16_rtne(tmp[j]);
    }
}

// Multi-token register-tiled quant GEMM (`1 <= nt <= MAX_T`): reads weights ONCE across `nt` tokens!
// Grid = (ceil(n_rows / 4), 1, 1), block = 128.
template <int MAX_T>
__device__ __forceinline__ void gemm_quant_mt_impl(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_rows,
    int n_cols,
    size_t row_bytes,
    int quant_type,
    int nt
) {
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int row = (int)blockIdx.x * 4 + warp;
    if (row >= n_rows) return;

    const uint8_t* w_row = w + (size_t)row * row_bytes;
    float acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int col8 = lane * 8; col8 < n_cols; col8 += 256) {
        float w8[8];
        unpack_quant_8_f32(quant_type, w_row, col8, n_cols, w8);
        int rem = n_cols - col8;
        if (rem >= 8) {
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (MAX_T == 1 || t < nt) {
                    const float* xt = x + (size_t)t * (size_t)n_cols + (size_t)col8;
                    float4 x0 = *(const float4*)xt;
                    float4 x1 = *(const float4*)(xt + 4);
                    acc[t] = fmaf(w8[0], x0.x, acc[t]);
                    acc[t] = fmaf(w8[1], x0.y, acc[t]);
                    acc[t] = fmaf(w8[2], x0.z, acc[t]);
                    acc[t] = fmaf(w8[3], x0.w, acc[t]);
                    acc[t] = fmaf(w8[4], x1.x, acc[t]);
                    acc[t] = fmaf(w8[5], x1.y, acc[t]);
                    acc[t] = fmaf(w8[6], x1.z, acc[t]);
                    acc[t] = fmaf(w8[7], x1.w, acc[t]);
                }
            }
        } else {
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (MAX_T == 1 || t < nt) {
                    const float* xt = x + (size_t)t * (size_t)n_cols + (size_t)col8;
                    for (int j = 0; j < rem; ++j) acc[t] = fmaf(w8[j], xt[j], acc[t]);
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (MAX_T == 1 || t < nt) {
            float s = warp_reduce_sum(acc[t]);
            if (lane == 0) y[(size_t)t * (size_t)n_rows + (size_t)row] = s;
        }
    }
}

template <int MAX_T>
__device__ __forceinline__ void fma8_row(
    const float w8[8],
    const float4 x0[MAX_T],
    const float4 x1[MAX_T],
    float acc[MAX_T],
    int nt
) {
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (MAX_T == 1 || t < nt) {
            acc[t] = fmaf(w8[0], x0[t].x, acc[t]);
            acc[t] = fmaf(w8[1], x0[t].y, acc[t]);
            acc[t] = fmaf(w8[2], x0[t].z, acc[t]);
            acc[t] = fmaf(w8[3], x0[t].w, acc[t]);
            acc[t] = fmaf(w8[4], x1[t].x, acc[t]);
            acc[t] = fmaf(w8[5], x1[t].y, acc[t]);
            acc[t] = fmaf(w8[6], x1[t].z, acc[t]);
            acc[t] = fmaf(w8[7], x1[t].w, acc[t]);
        }
    }
}

// Specialized 2-rows/warp quant GEMM (`n_cols % 8 == 0`, `x` prefetched once per 2 weight rows).
// Grid = (ceil(n_rows / 8), 1, 1), block = 128.
template <int QT, int MAX_T>
__device__ __forceinline__ void gemm_quant_q_2r_impl(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_rows,
    int n_cols,
    size_t row_bytes,
    int nt
) {
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int row0 = (int)blockIdx.x * 8 + warp * 2;
    if (row0 >= n_rows) return;
    int row1 = row0 + 1;
    bool has1 = (row1 < n_rows);

    const uint8_t* wr0 = w + (size_t)row0 * row_bytes;
    const uint8_t* wr1 = has1 ? (wr0 + row_bytes) : nullptr;
    float acc0[MAX_T], acc1[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    int in_b = lane * 8;
    for (int b_col = 0; b_col < n_cols; b_col += 256) {
        int col8 = b_col + in_b;
        if (col8 < n_cols) {
            if constexpr (MAX_T > 8) {
                float w0[8], w1[8];
                unpack_quant_8_ct<QT>(wr0, col8, w0, nullptr);
                if (has1) {
                    unpack_quant_8_ct<QT>(wr1, col8, w1, nullptr);
                }
                #pragma unroll
                for (int t0 = 0; t0 < MAX_T; t0 += 4) {
                    float4 bx0[4], bx1[4];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int t = t0 + k;
                        if (t < nt) {
                            const float* xt = x + (size_t)t * (size_t)n_cols + (size_t)col8;
                            bx0[k] = *(const float4*)xt;
                            bx1[k] = *(const float4*)(xt + 4);
                        }
                    }
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int t = t0 + k;
                        if (t < nt) {
                            float4 a0 = bx0[k], a1 = bx1[k];
                            float r0 = acc0[t];
                            r0 = fmaf(w0[0], a0.x, r0); r0 = fmaf(w0[1], a0.y, r0);
                            r0 = fmaf(w0[2], a0.z, r0); r0 = fmaf(w0[3], a0.w, r0);
                            r0 = fmaf(w0[4], a1.x, r0); r0 = fmaf(w0[5], a1.y, r0);
                            r0 = fmaf(w0[6], a1.z, r0); r0 = fmaf(w0[7], a1.w, r0);
                            acc0[t] = r0;
                            if (has1) {
                                float r1 = acc1[t];
                                r1 = fmaf(w1[0], a0.x, r1); r1 = fmaf(w1[1], a0.y, r1);
                                r1 = fmaf(w1[2], a0.z, r1); r1 = fmaf(w1[3], a0.w, r1);
                                r1 = fmaf(w1[4], a1.x, r1); r1 = fmaf(w1[5], a1.y, r1);
                                r1 = fmaf(w1[6], a1.z, r1); r1 = fmaf(w1[7], a1.w, r1);
                                acc1[t] = r1;
                            }
                        }
                    }
                }
            } else {
                float4 x0[MAX_T], x1[MAX_T];
                #pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (MAX_T == 1 || t < nt) {
                        const float* xt = x + (size_t)t * (size_t)n_cols + (size_t)col8;
                        x0[t] = *(const float4*)xt;
                        x1[t] = *(const float4*)(xt + 4);
                    }
                }
                float w0[8], w1[8];
                unpack_quant_8_ct<QT>(wr0, col8, w0, nullptr);
                if (has1) {
                    unpack_quant_8_ct<QT>(wr1, col8, w1, nullptr);
                }
                fma8_row<MAX_T>(w0, x0, x1, acc0, nt);
                if (has1) {
                    fma8_row<MAX_T>(w1, x0, x1, acc1, nt);
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (MAX_T == 1 || t < nt) {
            float s0 = warp_reduce_sum(acc0[t]);
            float s1 = warp_reduce_sum(acc1[t]);
            if (lane == 0) {
                y[(size_t)t * (size_t)n_rows + (size_t)row0] = s0;
                if (has1) y[(size_t)t * (size_t)n_rows + (size_t)row1] = s1;
            }
        }
    }
}

#define DEFINE_GEMM_2R_QUAD(SUFFIX, QT_ENUM) \
extern "C" __global__ void gemm_##SUFFIX##_mt1(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_rows, int n_cols, size_t rb, int nt) { \
    gemm_quant_q_2r_impl<QT_ENUM, 1>(w, x, y, n_rows, n_cols, rb, nt); \
} \
extern "C" __global__ void gemm_##SUFFIX##_mt2(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_rows, int n_cols, size_t rb, int nt) { \
    gemm_quant_q_2r_impl<QT_ENUM, 2>(w, x, y, n_rows, n_cols, rb, nt); \
} \
extern "C" __global__ void gemm_##SUFFIX##_mt4(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_rows, int n_cols, size_t rb, int nt) { \
    gemm_quant_q_2r_impl<QT_ENUM, 5>(w, x, y, n_rows, n_cols, rb, nt); \
} \
extern "C" __global__ void gemm_##SUFFIX##_mt8(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_rows, int n_cols, size_t rb, int nt) { \
    gemm_quant_q_2r_impl<QT_ENUM, 8>(w, x, y, n_rows, n_cols, rb, nt); \
} \
extern "C" __global__ void gemm_##SUFFIX##_mt12(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_rows, int n_cols, size_t rb, int nt) { \
    gemm_quant_q_2r_impl<QT_ENUM, 12>(w, x, y, n_rows, n_cols, rb, nt); \
}

DEFINE_GEMM_2R_QUAD(q4k, QT_Q4_K)
DEFINE_GEMM_2R_QUAD(q5k, QT_Q5_K)
DEFINE_GEMM_2R_QUAD(q6k, QT_Q6_K)
DEFINE_GEMM_2R_QUAD(q8_0, QT_Q8_0)
DEFINE_GEMM_2R_QUAD(iq4xs, QT_IQ4_XS)
DEFINE_GEMM_2R_QUAD(bf16, QT_BF16)
DEFINE_GEMM_2R_QUAD(f32, QT_F32)
#undef DEFINE_GEMM_2R_QUAD

// Fused dual-projection 2-row-per-warp quant GEMM (`nt <= MAX_T`, shared input `x` hot in L2).
// Grid = (ceil(rows_a/8) + ceil(rows_b/8), 1, 1), block = (128, 1, 1).
template <int QT, int MAX_T>
__device__ __forceinline__ void gemm_quant_q_2r_dual_impl(
    const uint8_t* __restrict__ w_a,
    float* __restrict__ y_a,
    int rows_a,
    const uint8_t* __restrict__ w_b,
    float* __restrict__ y_b,
    int rows_b,
    const float* __restrict__ x,
    int n_cols,
    size_t row_bytes,
    int nt
) {
    int blocks_a = (rows_a + 7) >> 3;
    int bx = (int)blockIdx.x;
    bool is_a = (bx < blocks_a);
    const uint8_t* w = is_a ? w_a : w_b;
    float* y = is_a ? y_a : y_b;
    int n_rows = is_a ? rows_a : rows_b;
    int local_bx = is_a ? bx : (bx - blocks_a);

    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int row0 = local_bx * 8 + warp * 2;
    if (row0 >= n_rows) return;
    int row1 = row0 + 1;
    bool has1 = (row1 < n_rows);

    const uint8_t* wr0 = w + (size_t)row0 * row_bytes;
    const uint8_t* wr1 = has1 ? (wr0 + row_bytes) : nullptr;
    float acc0[MAX_T], acc1[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    int in_b = lane * 8;
    for (int b_col = 0; b_col < n_cols; b_col += 256) {
        int col8 = b_col + in_b;
        if (col8 < n_cols) {
            if constexpr (MAX_T > 8) {
                float w0[8], w1[8];
                unpack_quant_8_ct<QT>(wr0, col8, w0, nullptr);
                if (has1) {
                    unpack_quant_8_ct<QT>(wr1, col8, w1, nullptr);
                }
                #pragma unroll
                for (int t0 = 0; t0 < MAX_T; t0 += 4) {
                    float4 bx0[4], bx1[4];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int t = t0 + k;
                        if (t < nt) {
                            const float* xt = x + (size_t)t * (size_t)n_cols + (size_t)col8;
                            bx0[k] = *(const float4*)xt;
                            bx1[k] = *(const float4*)(xt + 4);
                        }
                    }
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int t = t0 + k;
                        if (t < nt) {
                            float4 a0 = bx0[k], a1 = bx1[k];
                            float r0 = acc0[t];
                            r0 = fmaf(w0[0], a0.x, r0); r0 = fmaf(w0[1], a0.y, r0);
                            r0 = fmaf(w0[2], a0.z, r0); r0 = fmaf(w0[3], a0.w, r0);
                            r0 = fmaf(w0[4], a1.x, r0); r0 = fmaf(w0[5], a1.y, r0);
                            r0 = fmaf(w0[6], a1.z, r0); r0 = fmaf(w0[7], a1.w, r0);
                            acc0[t] = r0;
                            if (has1) {
                                float r1 = acc1[t];
                                r1 = fmaf(w1[0], a0.x, r1); r1 = fmaf(w1[1], a0.y, r1);
                                r1 = fmaf(w1[2], a0.z, r1); r1 = fmaf(w1[3], a0.w, r1);
                                r1 = fmaf(w1[4], a1.x, r1); r1 = fmaf(w1[5], a1.y, r1);
                                r1 = fmaf(w1[6], a1.z, r1); r1 = fmaf(w1[7], a1.w, r1);
                                acc1[t] = r1;
                            }
                        }
                    }
                }
            } else {
                float4 x0[MAX_T], x1[MAX_T];
                #pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (MAX_T == 1 || t < nt) {
                        const float* xt = x + (size_t)t * (size_t)n_cols + (size_t)col8;
                        x0[t] = *(const float4*)xt;
                        x1[t] = *(const float4*)(xt + 4);
                    }
                }
                float w0[8], w1[8];
                unpack_quant_8_ct<QT>(wr0, col8, w0, nullptr);
                if (has1) {
                    unpack_quant_8_ct<QT>(wr1, col8, w1, nullptr);
                }
                fma8_row<MAX_T>(w0, x0, x1, acc0, nt);
                if (has1) {
                    fma8_row<MAX_T>(w1, x0, x1, acc1, nt);
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (MAX_T == 1 || t < nt) {
            float s0 = warp_reduce_sum(acc0[t]);
            float s1 = warp_reduce_sum(acc1[t]);
            if (lane == 0) {
                y[(size_t)t * (size_t)n_rows + (size_t)row0] = s0;
                if (has1) y[(size_t)t * (size_t)n_rows + (size_t)row1] = s1;
            }
        }
    }
}

#define DEFINE_GEMM_2R_DUAL(SUFFIX, QT_ENUM) \
extern "C" __global__ void gemm_dual_##SUFFIX##_mt1(const uint8_t* __restrict__ wa, float* __restrict__ ya, int ra, const uint8_t* __restrict__ wb, float* __restrict__ yb, int rb_rows, const float* __restrict__ x, int nc, size_t rbytes, int nt) { \
    gemm_quant_q_2r_dual_impl<QT_ENUM, 1>(wa, ya, ra, wb, yb, rb_rows, x, nc, rbytes, nt); \
} \
extern "C" __global__ void gemm_dual_##SUFFIX##_mt4(const uint8_t* __restrict__ wa, float* __restrict__ ya, int ra, const uint8_t* __restrict__ wb, float* __restrict__ yb, int rb_rows, const float* __restrict__ x, int nc, size_t rbytes, int nt) { \
    gemm_quant_q_2r_dual_impl<QT_ENUM, 5>(wa, ya, ra, wb, yb, rb_rows, x, nc, rbytes, nt); \
} \
extern "C" __global__ void gemm_dual_##SUFFIX##_mt8(const uint8_t* __restrict__ wa, float* __restrict__ ya, int ra, const uint8_t* __restrict__ wb, float* __restrict__ yb, int rb_rows, const float* __restrict__ x, int nc, size_t rbytes, int nt) { \
    gemm_quant_q_2r_dual_impl<QT_ENUM, 8>(wa, ya, ra, wb, yb, rb_rows, x, nc, rbytes, nt); \
} \
extern "C" __global__ void gemm_dual_##SUFFIX##_mt12(const uint8_t* __restrict__ wa, float* __restrict__ ya, int ra, const uint8_t* __restrict__ wb, float* __restrict__ yb, int rb_rows, const float* __restrict__ x, int nc, size_t rbytes, int nt) { \
    gemm_quant_q_2r_dual_impl<QT_ENUM, 12>(wa, ya, ra, wb, yb, rb_rows, x, nc, rbytes, nt); \
}

DEFINE_GEMM_2R_DUAL(q4k, QT_Q4_K)
DEFINE_GEMM_2R_DUAL(q5k, QT_Q5_K)
DEFINE_GEMM_2R_DUAL(q6k, QT_Q6_K)
DEFINE_GEMM_2R_DUAL(q8_0, QT_Q8_0)
DEFINE_GEMM_2R_DUAL(iq4xs, QT_IQ4_XS)
DEFINE_GEMM_2R_DUAL(bf16, QT_BF16)
#undef DEFINE_GEMM_2R_DUAL

// Specialized Split-K small-row GEMM (`n_cols % 8 == 0`, zero CFG barrier).
template <int QT, int MAX_T>
__device__ __forceinline__ void gemm_splitk_q_mt_impl(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_rows,
    int n_cols,
    size_t row_bytes,
    int nt
) {
    int row = (int)blockIdx.x;
    if (row >= n_rows) return;
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    const uint8_t* w_row = w + (size_t)row * row_bytes;
    float acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int col8 = tid * 8; col8 < n_cols; col8 += 2048) {
        if constexpr (MAX_T > 8) {
            float w8[8];
            unpack_quant_8_ct<QT>(w_row, col8, w8, nullptr);
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < nt) {
                    const float* xt = x + (size_t)t * (size_t)n_cols + (size_t)col8;
                    float4 a0 = *(const float4*)xt;
                    float4 a1 = *(const float4*)(xt + 4);
                    float r = acc[t];
                    r = fmaf(w8[0], a0.x, r); r = fmaf(w8[1], a0.y, r);
                    r = fmaf(w8[2], a0.z, r); r = fmaf(w8[3], a0.w, r);
                    r = fmaf(w8[4], a1.x, r); r = fmaf(w8[5], a1.y, r);
                    r = fmaf(w8[6], a1.z, r); r = fmaf(w8[7], a1.w, r);
                    acc[t] = r;
                }
            }
        } else {
            float4 x0[MAX_T], x1[MAX_T];
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (MAX_T == 1 || t < nt) {
                    const float* xt = x + (size_t)t * (size_t)n_cols + (size_t)col8;
                    x0[t] = *(const float4*)xt;
                    x1[t] = *(const float4*)(xt + 4);
                }
            }
            float w8[8];
            unpack_quant_8_ct<QT>(w_row, col8, w8, nullptr);
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (MAX_T == 1 || t < nt) {
                    acc[t] = fmaf(w8[0], x0[t].x, acc[t]);
                    acc[t] = fmaf(w8[1], x0[t].y, acc[t]);
                    acc[t] = fmaf(w8[2], x0[t].z, acc[t]);
                    acc[t] = fmaf(w8[3], x0[t].w, acc[t]);
                    acc[t] = fmaf(w8[4], x1[t].x, acc[t]);
                    acc[t] = fmaf(w8[5], x1[t].y, acc[t]);
                    acc[t] = fmaf(w8[6], x1[t].z, acc[t]);
                    acc[t] = fmaf(w8[7], x1[t].w, acc[t]);
                }
            }
        }
    }

    __shared__ float sh_sum[8][MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (MAX_T == 1 || t < nt) {
            float s = warp_reduce_sum(acc[t]);
            if (lane == 0) sh_sum[warp][t] = s;
        }
    }
    barrier_lds();

    if (warp == 0) {
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (MAX_T == 1 || t < nt) {
                float v = (lane < 8) ? sh_sum[lane][t] : 0.0f;
                v += __shfl_xor(v, 4, 32);
                v += __shfl_xor(v, 2, 32);
                v += __shfl_xor(v, 1, 32);
                if (lane == 0) y[(size_t)t * (size_t)n_rows + (size_t)row] = v;
            }
        }
    }
}

extern "C" __global__ void gemm_splitk_bf16_mt1(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_rows, int n_cols, size_t rb, int nt) {
    gemm_splitk_q_mt_impl<QT_BF16, 1>(w, x, y, n_rows, n_cols, rb, nt);
}
extern "C" __global__ void gemm_splitk_bf16_mt2(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_rows, int n_cols, size_t rb, int nt) {
    gemm_splitk_q_mt_impl<QT_BF16, 2>(w, x, y, n_rows, n_cols, rb, nt);
}
extern "C" __global__ void gemm_splitk_bf16_mt4(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_rows, int n_cols, size_t rb, int nt) {
    gemm_splitk_q_mt_impl<QT_BF16, 5>(w, x, y, n_rows, n_cols, rb, nt);
}
extern "C" __global__ void gemm_splitk_bf16_mt8(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_rows, int n_cols, size_t rb, int nt) {
    gemm_splitk_q_mt_impl<QT_BF16, 8>(w, x, y, n_rows, n_cols, rb, nt);
}
extern "C" __global__ void gemm_splitk_bf16_mt12(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_rows, int n_cols, size_t rb, int nt) {
    gemm_splitk_q_mt_impl<QT_BF16, 12>(w, x, y, n_rows, n_cols, rb, nt);
}
extern "C" __global__ void gemm_splitk_q8_0_mt1(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_rows, int n_cols, size_t rb, int nt) {
    gemm_splitk_q_mt_impl<QT_Q8_0, 1>(w, x, y, n_rows, n_cols, rb, nt);
}
extern "C" __global__ void gemm_splitk_q8_0_mt2(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_rows, int n_cols, size_t rb, int nt) {
    gemm_splitk_q_mt_impl<QT_Q8_0, 2>(w, x, y, n_rows, n_cols, rb, nt);
}
extern "C" __global__ void gemm_splitk_q8_0_mt4(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_rows, int n_cols, size_t rb, int nt) {
    gemm_splitk_q_mt_impl<QT_Q8_0, 5>(w, x, y, n_rows, n_cols, rb, nt);
}
extern "C" __global__ void gemm_splitk_q8_0_mt8(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_rows, int n_cols, size_t rb, int nt) {
    gemm_splitk_q_mt_impl<QT_Q8_0, 8>(w, x, y, n_rows, n_cols, rb, nt);
}
extern "C" __global__ void gemm_splitk_q8_0_mt12(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_rows, int n_cols, size_t rb, int nt) {
    gemm_splitk_q_mt_impl<QT_Q8_0, 12>(w, x, y, n_rows, n_cols, rb, nt);
}
extern "C" __global__ void gemm_splitk_q6k_mt1(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_rows, int n_cols, size_t rb, int nt) {
    gemm_splitk_q_mt_impl<QT_Q6_K, 1>(w, x, y, n_rows, n_cols, rb, nt);
}
extern "C" __global__ void gemm_splitk_q6k_mt2(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_rows, int n_cols, size_t rb, int nt) {
    gemm_splitk_q_mt_impl<QT_Q6_K, 2>(w, x, y, n_rows, n_cols, rb, nt);
}
extern "C" __global__ void gemm_splitk_q6k_mt4(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_rows, int n_cols, size_t rb, int nt) {
    gemm_splitk_q_mt_impl<QT_Q6_K, 5>(w, x, y, n_rows, n_cols, rb, nt);
}
extern "C" __global__ void gemm_splitk_q6k_mt8(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_rows, int n_cols, size_t rb, int nt) {
    gemm_splitk_q_mt_impl<QT_Q6_K, 8>(w, x, y, n_rows, n_cols, rb, nt);
}
extern "C" __global__ void gemm_splitk_q6k_mt12(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_rows, int n_cols, size_t rb, int nt) {
    gemm_splitk_q_mt_impl<QT_Q6_K, 12>(w, x, y, n_rows, n_cols, rb, nt);
}
extern "C" __global__ void gemm_splitk_f32_mt1(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_rows, int n_cols, size_t rb, int nt) {
    gemm_splitk_q_mt_impl<QT_F32, 1>(w, x, y, n_rows, n_cols, rb, nt);
}
extern "C" __global__ void gemm_splitk_f32_mt2(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_rows, int n_cols, size_t rb, int nt) {
    gemm_splitk_q_mt_impl<QT_F32, 2>(w, x, y, n_rows, n_cols, rb, nt);
}
extern "C" __global__ void gemm_splitk_f32_mt4(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_rows, int n_cols, size_t rb, int nt) {
    gemm_splitk_q_mt_impl<QT_F32, 5>(w, x, y, n_rows, n_cols, rb, nt);
}
extern "C" __global__ void gemm_splitk_f32_mt8(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_rows, int n_cols, size_t rb, int nt) {
    gemm_splitk_q_mt_impl<QT_F32, 8>(w, x, y, n_rows, n_cols, rb, nt);
}
extern "C" __global__ void gemm_splitk_f32_mt12(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_rows, int n_cols, size_t rb, int nt) {
    gemm_splitk_q_mt_impl<QT_F32, 12>(w, x, y, n_rows, n_cols, rb, nt);
}

// Fused mHC down + silu * scale + optional inject (`BF16`: `n_cols % 8 == 0`, `Q8_0`: `n_cols % 32 == 0`).
// Launch: grid = (hc_lr + (w_inject ? hc : 0), 1, 1), block = 256.
template <int QT, int MAX_T>
__device__ __forceinline__ void hc_down_silu_inject_impl(
    const uint8_t* __restrict__ w_down,
    const uint8_t* __restrict__ w_inject,
    const float* __restrict__ xn,
    float* __restrict__ lo_out,
    float* __restrict__ inject_out,
    int hc_lr,
    int hc,
    int n_cols,
    float scale,
    int nt
) {
    int b = (int)blockIdx.x;
    bool is_down = (b < hc_lr);
    size_t row_bytes = (QT == QT_BF16) ? ((size_t)n_cols * 2u) : ((size_t)(n_cols >> 5) * 34u);
    const uint8_t* w_row = nullptr;
    if (is_down) {
        w_row = w_down + (size_t)b * row_bytes;
    } else {
        int ri = b - hc_lr;
        if (ri >= hc || !w_inject || !inject_out) return;
        w_row = w_inject + (size_t)ri * row_bytes;
    }

    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    float acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int col8 = tid * 8; col8 < n_cols; col8 += 2048) {
        float w8[8];
        unpack_quant_8_ct<QT>(w_row, col8, w8, nullptr);
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (MAX_T == 1 || t < nt) {
                const float* xt = xn + (size_t)t * (size_t)n_cols + (size_t)col8;
                float4 x0 = *(const float4*)xt;
                float4 x1 = *(const float4*)(xt + 4);
                acc[t] = fmaf(w8[0], x0.x, acc[t]);
                acc[t] = fmaf(w8[1], x0.y, acc[t]);
                acc[t] = fmaf(w8[2], x0.z, acc[t]);
                acc[t] = fmaf(w8[3], x0.w, acc[t]);
                acc[t] = fmaf(w8[4], x1.x, acc[t]);
                acc[t] = fmaf(w8[5], x1.y, acc[t]);
                acc[t] = fmaf(w8[6], x1.z, acc[t]);
                acc[t] = fmaf(w8[7], x1.w, acc[t]);
            }
        }
    }

    __shared__ float sh_sum[8][MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (MAX_T == 1 || t < nt) {
            float s = warp_reduce_sum(acc[t]);
            if (lane == 0) sh_sum[warp][t] = s;
        }
    }
    barrier_lds();

    if (warp == 0) {
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (MAX_T == 1 || t < nt) {
                float v = (lane < 8) ? sh_sum[lane][t] : 0.0f;
                v += __shfl_xor(v, 4, 32);
                v += __shfl_xor(v, 2, 32);
                v += __shfl_xor(v, 1, 32);
                if (lane == 0) {
                    if (is_down) {
                        lo_out[(size_t)t * (size_t)hc_lr + (size_t)b] = siluf_fast(v * scale);
                    } else {
                        inject_out[(size_t)t * (size_t)hc + (size_t)(b - hc_lr)] = v;
                    }
                }
            }
        }
    }
}

#define DEFINE_HC_DOWN_SILU_INJECT(SUFFIX, QT_ENUM) \
extern "C" __global__ void hc_down_silu_inject_##SUFFIX##_mt1( \
    const uint8_t* __restrict__ wd, const uint8_t* __restrict__ wi, const float* __restrict__ xn, \
    float* __restrict__ lo, float* __restrict__ inj, int hc_lr, int hc, int n_cols, float scale, int nt \
) { hc_down_silu_inject_impl<QT_ENUM, 1>(wd, wi, xn, lo, inj, hc_lr, hc, n_cols, scale, nt); } \
extern "C" __global__ void hc_down_silu_inject_##SUFFIX##_mt2( \
    const uint8_t* __restrict__ wd, const uint8_t* __restrict__ wi, const float* __restrict__ xn, \
    float* __restrict__ lo, float* __restrict__ inj, int hc_lr, int hc, int n_cols, float scale, int nt \
) { hc_down_silu_inject_impl<QT_ENUM, 2>(wd, wi, xn, lo, inj, hc_lr, hc, n_cols, scale, nt); } \
extern "C" __global__ void hc_down_silu_inject_##SUFFIX##_mt4( \
    const uint8_t* __restrict__ wd, const uint8_t* __restrict__ wi, const float* __restrict__ xn, \
    float* __restrict__ lo, float* __restrict__ inj, int hc_lr, int hc, int n_cols, float scale, int nt \
) { hc_down_silu_inject_impl<QT_ENUM, 5>(wd, wi, xn, lo, inj, hc_lr, hc, n_cols, scale, nt); } \
extern "C" __global__ void hc_down_silu_inject_##SUFFIX##_mt8( \
    const uint8_t* __restrict__ wd, const uint8_t* __restrict__ wi, const float* __restrict__ xn, \
    float* __restrict__ lo, float* __restrict__ inj, int hc_lr, int hc, int n_cols, float scale, int nt \
) { hc_down_silu_inject_impl<QT_ENUM, 8>(wd, wi, xn, lo, inj, hc_lr, hc, n_cols, scale, nt); }

DEFINE_HC_DOWN_SILU_INJECT(bf16, QT_BF16)
DEFINE_HC_DOWN_SILU_INJECT(q8_0, QT_Q8_0)
#undef DEFINE_HC_DOWN_SILU_INJECT

// Split-K small-row GEMM (`n_rows <= 512, n_cols >= 2048`): 8 warps cooperate per output row!
// Grid = (n_rows, 1, 1), block = 256.
template <int MAX_T>
__device__ __forceinline__ void gemm_quant_splitk_mt_impl(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_rows,
    int n_cols,
    size_t row_bytes,
    int quant_type,
    int nt
) {
    int row = (int)blockIdx.x;
    if (row >= n_rows) return;
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    const uint8_t* w_row = w + (size_t)row * row_bytes;
    float acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int col8 = tid * 8; col8 < n_cols; col8 += 2048) {
        float4 x0[MAX_T], x1[MAX_T];
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (MAX_T == 1 || t < nt) {
                const float* xt = x + (size_t)t * (size_t)n_cols + (size_t)col8;
                x0[t] = *(const float4*)xt;
                x1[t] = *(const float4*)(xt + 4);
            }
        }
        float w8[8];
        unpack_quant_8_f32(quant_type, w_row, col8, n_cols, w8);
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (MAX_T == 1 || t < nt) {
                acc[t] = fmaf(w8[0], x0[t].x, acc[t]);
                acc[t] = fmaf(w8[1], x0[t].y, acc[t]);
                acc[t] = fmaf(w8[2], x0[t].z, acc[t]);
                acc[t] = fmaf(w8[3], x0[t].w, acc[t]);
                acc[t] = fmaf(w8[4], x1[t].x, acc[t]);
                acc[t] = fmaf(w8[5], x1[t].y, acc[t]);
                acc[t] = fmaf(w8[6], x1[t].z, acc[t]);
                acc[t] = fmaf(w8[7], x1[t].w, acc[t]);
            }
        }
    }

    __shared__ float sh_sum[8][MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (MAX_T == 1 || t < nt) {
            float s = warp_reduce_sum(acc[t]);
            if (lane == 0) sh_sum[warp][t] = s;
        }
    }
    barrier_lds();

    if (warp == 0) {
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (MAX_T == 1 || t < nt) {
                float v = (lane < 8) ? sh_sum[lane][t] : 0.0f;
                v += __shfl_xor(v, 4, 32);
                v += __shfl_xor(v, 2, 32);
                v += __shfl_xor(v, 1, 32);
                if (lane == 0) y[(size_t)t * (size_t)n_rows + (size_t)row] = v;
            }
        }
    }
}

extern "C" __global__ void gemm_quant_mt1_f32(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_rows,
    int n_cols,
    size_t row_bytes,
    int quant_type,
    int nt
) {
    gemm_quant_mt_impl<1>(w, x, y, n_rows, n_cols, row_bytes, quant_type, nt);
}

extern "C" __global__ void gemm_quant_mt4_f32(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_rows,
    int n_cols,
    size_t row_bytes,
    int quant_type,
    int nt
) {
    gemm_quant_mt_impl<5>(w, x, y, n_rows, n_cols, row_bytes, quant_type, nt);
}

extern "C" __global__ void gemm_quant_mt8_f32(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_rows,
    int n_cols,
    size_t row_bytes,
    int quant_type,
    int nt
) {
    gemm_quant_mt_impl<8>(w, x, y, n_rows, n_cols, row_bytes, quant_type, nt);
}

extern "C" __global__ void gemm_quant_mt16_f32(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_rows,
    int n_cols,
    size_t row_bytes,
    int quant_type,
    int nt
) {
    gemm_quant_mt_impl<16>(w, x, y, n_rows, n_cols, row_bytes, quant_type, nt);
}

extern "C" __global__ void gemm_quant_splitk_mt1_f32(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_rows,
    int n_cols,
    size_t row_bytes,
    int quant_type,
    int nt
) {
    gemm_quant_splitk_mt_impl<1>(w, x, y, n_rows, n_cols, row_bytes, quant_type, nt);
}

extern "C" __global__ void gemm_quant_splitk_mt8_f32(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_rows,
    int n_cols,
    size_t row_bytes,
    int quant_type,
    int nt
) {
    gemm_quant_splitk_mt_impl<8>(w, x, y, n_rows, n_cols, row_bytes, quant_type, nt);
}

// RDNA4 gfx1201 Wave32 BF16 WMMA Batched Quant GEMM template (`BK = 32`, 8-wide LDS padding).
template <int BM, int BN>
__device__ __forceinline__ void gemm_quant_wmma_bf16_impl(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_rows,
    int n_cols,
    size_t row_bytes,
    int quant_type,
    int n_tokens
) {
    constexpr int N_SUB = (BN == 64) ? 2 : 1;
    __shared__ __bf16 sh_w[BM][36];
    __shared__ __bf16 sh_x[BN][36];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    int r_in = tid >> 2;
    int sub8 = tid & 3;
    int row_global = (int)blockIdx.x * BM + r_in;
    int tok_global = (int)blockIdx.y * BN + r_in;
    const uint8_t* w_row = (row_global < n_rows) ? (w + (size_t)row_global * row_bytes) : nullptr;
    const float* x_row = (tok_global < n_tokens) ? (x + (size_t)tok_global * (size_t)n_cols) : nullptr;

    int m_base = (wid >> 1) * 16;
    int n_base = (wid & 1) * (16 * N_SUB);

    f32x8 acc[N_SUB];
    #pragma unroll
    for (int ns = 0; ns < N_SUB; ++ns) {
        acc[ns] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    int mn = lane & 15;
    int k_lane_off = (lane >> 4) * 8;
    __bf16 zero_bf = f32_to_bf16_rtne(0.0f);
    if (!w_row) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) sh_w[r_in][sub8 * 8 + j] = zero_bf;
    }
    if (!x_row) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) sh_x[r_in][sub8 * 8 + j] = zero_bf;
    }
    bool active_m_warp = ((int)blockIdx.x * BM + m_base < n_rows);

    for (int k0 = 0; k0 < n_cols; k0 += 32) {
        int col = k0 + sub8 * 8;
        if (w_row) {
            if (quant_type == QT_BF16 && col + 8 <= n_cols) {
                __bf16 tmp8[8];
                memcpy(tmp8, w_row + (size_t)col * 2u, 16);
                #pragma unroll
                for (int j = 0; j < 8; ++j) sh_w[r_in][sub8 * 8 + j] = tmp8[j];
            } else if (col < n_cols) {
                __bf16 tmp8[8];
                unpack_quant_8_bf16(quant_type, w_row, col, n_cols, tmp8);
                #pragma unroll
                for (int j = 0; j < 8; ++j) sh_w[r_in][sub8 * 8 + j] = tmp8[j];
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) sh_w[r_in][sub8 * 8 + j] = zero_bf;
            }
        }

        if (x_row) {
            if (col + 8 <= n_cols && (((uintptr_t)(x_row + col)) & 15u) == 0) {
                const float* xp = x_row + col;
                float4 x0 = *(const float4*)xp;
                float4 x1 = *(const float4*)(xp + 4);
                sh_x[r_in][sub8 * 8 + 0] = f32_to_bf16_rtne(x0.x);
                sh_x[r_in][sub8 * 8 + 1] = f32_to_bf16_rtne(x0.y);
                sh_x[r_in][sub8 * 8 + 2] = f32_to_bf16_rtne(x0.z);
                sh_x[r_in][sub8 * 8 + 3] = f32_to_bf16_rtne(x0.w);
                sh_x[r_in][sub8 * 8 + 4] = f32_to_bf16_rtne(x1.x);
                sh_x[r_in][sub8 * 8 + 5] = f32_to_bf16_rtne(x1.y);
                sh_x[r_in][sub8 * 8 + 6] = f32_to_bf16_rtne(x1.z);
                sh_x[r_in][sub8 * 8 + 7] = f32_to_bf16_rtne(x1.w);
            } else if (col < n_cols) {
                int rem = n_cols - col;
                for (int j = 0; j < 8; ++j) {
                    sh_x[r_in][sub8 * 8 + j] = (j < rem) ? f32_to_bf16_rtne(x_row[col + j]) : zero_bf;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) sh_x[r_in][sub8 * 8 + j] = zero_bf;
            }
        }
        barrier_lds();

        if (active_m_warp) {
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                bf16x8 a_frag;
                #pragma unroll
                for (int i = 0; i < 8; ++i) a_frag[i] = sh_w[m_base + mn][ks + k_lane_off + i];
                #pragma unroll
                for (int ns = 0; ns < N_SUB; ++ns) {
                    bf16x8 b_frag;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) b_frag[i] = sh_x[n_base + ns * 16 + mn][ks + k_lane_off + i];
                    acc[ns] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_frag, b_frag, acc[ns]);
                }
            }
        }
        barrier_lds();
    }

    int row0 = (int)blockIdx.x * BM + m_base + (lane >> 4) * 8;
    #pragma unroll
    for (int ns = 0; ns < N_SUB; ++ns) {
        int tok = (int)blockIdx.y * BN + n_base + ns * 16 + (lane & 15);
        if (tok < n_tokens) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = row0 + i;
                if (r < n_rows) y[(size_t)tok * (size_t)n_rows + (size_t)r] = acc[ns][i];
            }
        }
    }
}

// Launch: grid = (ceil(n_rows/32), ceil(n_tokens/32), 1), block = 128
extern "C" __global__ void gemm_quant_wmma_32x32(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_rows,
    int n_cols,
    size_t row_bytes,
    int quant_type,
    int n_tokens
) {
    gemm_quant_wmma_bf16_impl<32, 32>(w, x, y, n_rows, n_cols, row_bytes, quant_type, n_tokens);
}

// Launch: grid = (ceil(n_rows/64), ceil(n_tokens/64), 1), block = 256
extern "C" __global__ void gemm_quant_wmma_64x64(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_rows,
    int n_cols,
    size_t row_bytes,
    int quant_type,
    int n_tokens
) {
    gemm_quant_wmma_bf16_impl<64, 64>(w, x, y, n_rows, n_cols, row_bytes, quant_type, n_tokens);
}

// Compile-time single-quant 32x32 BF16 WMMA GEMM for Q8_0 (`n_cols % 32 == 0`, zero runtime switch).
// Grid = (ceil(n_rows / 32), ceil(n_tokens / 32), 1), Block = (128, 1, 1).
extern "C" __global__ void gemm_wmma_32x32_q8_0(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_rows,
    int n_cols,
    size_t row_bytes,
    int n_tokens
) {
    __shared__ __bf16 sh_w[32][36];
    __shared__ __bf16 sh_x[32][36];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int r_in = tid >> 2;
    int sub8 = tid & 3;
    int row_global = (int)blockIdx.x * 32 + r_in;
    int tok_global = (int)blockIdx.y * 32 + r_in;
    const uint8_t* w_row = (row_global < n_rows) ? (w + (size_t)row_global * row_bytes) : nullptr;
    const float* x_row = (tok_global < n_tokens) ? (x + (size_t)tok_global * (size_t)n_cols) : nullptr;

    int m_base = (wid >> 1) * 16;
    int n_base = (wid & 1) * 16;
    int mn = lane & 15;
    int k_lane_off = (lane >> 4) * 8;
    __bf16 zero_bf = f32_to_bf16_rtne(0.0f);
    f32x8 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int k0 = 0; k0 < n_cols; k0 += 32) {
        int col = k0 + sub8 * 8;
        if (w_row) {
            __bf16 tmp8[8];
            unpack_quant_8_bf16_ct<QT_Q8_0>(w_row, col, tmp8, nullptr);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh_w[r_in][sub8 * 8 + j] = tmp8[j];
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh_w[r_in][sub8 * 8 + j] = zero_bf;
        }
        if (x_row) {
            const float* xp = x_row + col;
            float4 x0 = *(const float4*)xp;
            float4 x1 = *(const float4*)(xp + 4);
            sh_x[r_in][sub8 * 8 + 0] = f32_to_bf16_rtne(x0.x);
            sh_x[r_in][sub8 * 8 + 1] = f32_to_bf16_rtne(x0.y);
            sh_x[r_in][sub8 * 8 + 2] = f32_to_bf16_rtne(x0.z);
            sh_x[r_in][sub8 * 8 + 3] = f32_to_bf16_rtne(x0.w);
            sh_x[r_in][sub8 * 8 + 4] = f32_to_bf16_rtne(x1.x);
            sh_x[r_in][sub8 * 8 + 5] = f32_to_bf16_rtne(x1.y);
            sh_x[r_in][sub8 * 8 + 6] = f32_to_bf16_rtne(x1.z);
            sh_x[r_in][sub8 * 8 + 7] = f32_to_bf16_rtne(x1.w);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh_x[r_in][sub8 * 8 + j] = zero_bf;
        }
        barrier_lds();

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            bf16x8 a_frag, b_frag;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                a_frag[i] = sh_w[m_base + mn][ks + k_lane_off + i];
                b_frag[i] = sh_x[n_base + mn][ks + k_lane_off + i];
            }
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_frag, b_frag, acc);
        }
        barrier_lds();
    }

    int tok = (int)blockIdx.y * 32 + n_base + mn;
    if (tok < n_tokens) {
        int row0 = (int)blockIdx.x * 32 + m_base + (lane >> 4) * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = row0 + i;
            if (r < n_rows) y[(size_t)tok * (size_t)n_rows + (size_t)r] = acc[i];
        }
    }
}

// Compile-time single-quant 64x64 BF16 WMMA GEMM (`n_cols % 32 == 0`, zero runtime switch).
template <int QT>
__device__ __forceinline__ void gemm_wmma_64x64_q_impl(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_rows,
    int n_cols,
    size_t row_bytes,
    int n_tokens
) {
    __shared__ __bf16 sh_w[64][36];
    __shared__ __bf16 sh_x0[64][36];
    __shared__ __bf16 sh_x1[64][36];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    __shared__ LutBuf<QT> sh_lut_stor;
    const void* sh_lut = sh_lut_stor.init(tid, 256);
    if (QT == QT_IQ3_S || QT == QT_IQ3_XXS || QT == QT_IQ2_S || QT == QT_IQ2_XXS) barrier_lds();

    bool two_tiles = (n_tokens > 128);
    int r_in = tid >> 2;
    int sub8 = tid & 3;
    int row_global = (int)blockIdx.x * 64 + r_in;
    int tok_b0 = (int)blockIdx.y * (two_tiles ? 128 : 64);
    int tok_global0 = tok_b0 + r_in;
    int tok_global1 = tok_b0 + 64 + r_in;
    bool has_t1 = two_tiles && (tok_b0 + 64 < n_tokens);
    const uint8_t* w_row = (row_global < n_rows) ? (w + (size_t)row_global * row_bytes) : nullptr;
    const float* x_row0 = (tok_global0 < n_tokens) ? (x + (size_t)tok_global0 * (size_t)n_cols) : nullptr;
    const float* x_row1 = (has_t1 && tok_global1 < n_tokens) ? (x + (size_t)tok_global1 * (size_t)n_cols) : nullptr;

    int m_base = (wid >> 1) * 16;
    int n_base = (wid & 1) * 32;

    f32x8 acc[2][2];
    acc[0][0] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    acc[0][1] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    acc[1][0] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    acc[1][1] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    int mn = lane & 15;
    int k_lane_off = (lane >> 4) * 8;
    __bf16 zero_bf = f32_to_bf16_rtne(0.0f);

    for (int k0 = 0; k0 < n_cols; k0 += 32) {
        int col = k0 + sub8 * 8;
        if (w_row && col < n_cols) {
            __bf16 tmp8[8];
            unpack_quant_8_bf16_ct<QT>(w_row, col, tmp8, sh_lut);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh_w[r_in][sub8 * 8 + j] = tmp8[j];
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh_w[r_in][sub8 * 8 + j] = zero_bf;
        }

        if (x_row0 && col < n_cols) {
            const float* xp = x_row0 + col;
            float4 x0 = *(const float4*)xp;
            float4 x1 = *(const float4*)(xp + 4);
            sh_x0[r_in][sub8 * 8 + 0] = f32_to_bf16_rtne(x0.x);
            sh_x0[r_in][sub8 * 8 + 1] = f32_to_bf16_rtne(x0.y);
            sh_x0[r_in][sub8 * 8 + 2] = f32_to_bf16_rtne(x0.z);
            sh_x0[r_in][sub8 * 8 + 3] = f32_to_bf16_rtne(x0.w);
            sh_x0[r_in][sub8 * 8 + 4] = f32_to_bf16_rtne(x1.x);
            sh_x0[r_in][sub8 * 8 + 5] = f32_to_bf16_rtne(x1.y);
            sh_x0[r_in][sub8 * 8 + 6] = f32_to_bf16_rtne(x1.z);
            sh_x0[r_in][sub8 * 8 + 7] = f32_to_bf16_rtne(x1.w);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh_x0[r_in][sub8 * 8 + j] = zero_bf;
        }
        if (x_row1 && col < n_cols) {
            const float* xp = x_row1 + col;
            float4 x0 = *(const float4*)xp;
            float4 x1 = *(const float4*)(xp + 4);
            sh_x1[r_in][sub8 * 8 + 0] = f32_to_bf16_rtne(x0.x);
            sh_x1[r_in][sub8 * 8 + 1] = f32_to_bf16_rtne(x0.y);
            sh_x1[r_in][sub8 * 8 + 2] = f32_to_bf16_rtne(x0.z);
            sh_x1[r_in][sub8 * 8 + 3] = f32_to_bf16_rtne(x0.w);
            sh_x1[r_in][sub8 * 8 + 4] = f32_to_bf16_rtne(x1.x);
            sh_x1[r_in][sub8 * 8 + 5] = f32_to_bf16_rtne(x1.y);
            sh_x1[r_in][sub8 * 8 + 6] = f32_to_bf16_rtne(x1.z);
            sh_x1[r_in][sub8 * 8 + 7] = f32_to_bf16_rtne(x1.w);
        } else if (has_t1) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh_x1[r_in][sub8 * 8 + j] = zero_bf;
        }
        barrier_lds();

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            bf16x8 a_frag;
            #pragma unroll
            for (int i = 0; i < 8; ++i) a_frag[i] = sh_w[m_base + mn][ks + k_lane_off + i];
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                bf16x8 b_frag;
                #pragma unroll
                for (int i = 0; i < 8; ++i) b_frag[i] = sh_x0[n_base + ns * 16 + mn][ks + k_lane_off + i];
                acc[0][ns] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_frag, b_frag, acc[0][ns]);
            }
            if (has_t1) {
                #pragma unroll
                for (int ns = 0; ns < 2; ++ns) {
                    bf16x8 b_frag;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) b_frag[i] = sh_x1[n_base + ns * 16 + mn][ks + k_lane_off + i];
                    acc[1][ns] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_frag, b_frag, acc[1][ns]);
                }
            }
        }
        barrier_lds();
    }

    int row0 = (int)blockIdx.x * 64 + m_base + (lane >> 4) * 8;
    #pragma unroll
    for (int ns = 0; ns < 2; ++ns) {
        int tok0 = tok_b0 + n_base + ns * 16 + (lane & 15);
        if (tok0 < n_tokens) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = row0 + i;
                if (r < n_rows) y[(size_t)tok0 * (size_t)n_rows + (size_t)r] = acc[0][ns][i];
            }
        }
        if (has_t1) {
            int tok1 = tok0 + 64;
            if (tok1 < n_tokens) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int r = row0 + i;
                    if (r < n_rows) y[(size_t)tok1 * (size_t)n_rows + (size_t)r] = acc[1][ns][i];
                }
            }
        }
    }
}

#define DEFINE_GEMM_WMMA_64(SUFFIX, QT) \
extern "C" __global__ void gemm_wmma_64x64_##SUFFIX( \
    const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, \
    int n_rows, int n_cols, size_t rb, int n_tokens \
) { gemm_wmma_64x64_q_impl<QT>(w, x, y, n_rows, n_cols, rb, n_tokens); }

DEFINE_GEMM_WMMA_64(q4k, QT_Q4_K)
DEFINE_GEMM_WMMA_64(q5k, QT_Q5_K)
DEFINE_GEMM_WMMA_64(q6k, QT_Q6_K)
DEFINE_GEMM_WMMA_64(q8_0, QT_Q8_0)
DEFINE_GEMM_WMMA_64(iq4xs, QT_IQ4_XS)
DEFINE_GEMM_WMMA_64(bf16, QT_BF16)
#undef DEFINE_GEMM_WMMA_64

// Compile-time single-quant 128x128x32 BF16 WMMA GEMM (`n_cols % 32 == 0`, exact 16,384 B LDS via 8-elem XOR swizzle).
// 8 warps arranged 4x2 (each warp computes a 32x64 tile = 8 f32x8 accumulators, 16 WMMAs/warp per K=32 step).
// Launch: grid = (ceil(n_rows / 128), ceil(n_tokens / 128), 1), block = (256, 1, 1).
template <int QT>
__device__ __forceinline__ void gemm_wmma_128x128_q_impl(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_rows,
    int n_cols,
    size_t row_bytes,
    int n_tokens
) {
    __shared__ __align__(16) __bf16 sh_w[128][32];
    __shared__ __align__(16) __bf16 sh_x[128][32];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    int r_in = tid >> 2;        // 0..63
    int sub8 = tid & 3;         // 0..3
    int swz0 = (r_in & 3) << 3; // 0, 8, 16, 24 (r_in+64 has same low 2 bits!)
    int dst_c = (sub8 << 3) ^ swz0;

    int row_b = (int)blockIdx.x * 128;
    int tok_b = (int)blockIdx.y * 128;
    const uint8_t* w_row0 = (row_b + r_in < n_rows) ? (w + (size_t)(row_b + r_in) * row_bytes) : nullptr;
    const uint8_t* w_row1 = (row_b + 64 + r_in < n_rows) ? (w + (size_t)(row_b + 64 + r_in) * row_bytes) : nullptr;
    const float* x_row0 = (tok_b + r_in < n_tokens) ? (x + (size_t)(tok_b + r_in) * (size_t)n_cols) : nullptr;
    const float* x_row1 = (tok_b + 64 + r_in < n_tokens) ? (x + (size_t)(tok_b + 64 + r_in) * (size_t)n_cols) : nullptr;

    int m_base = (wid >> 1) * 32; // 0, 32, 64, 96
    int n_base = (wid & 1) * 64;  // 0, 64

    f32x8 acc[2][4];
    #pragma unroll
    for (int ms = 0; ms < 2; ++ms) {
        #pragma unroll
        for (int ns = 0; ns < 4; ++ns) {
            acc[ms][ns] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    int mn = lane & 15;
    int k_lane_off = (lane >> 4) * 8;
    int mn_swz = (mn & 3) << 3;
    __bf16 zero_bf = f32_to_bf16_rtne(0.0f);

    for (int k0 = 0; k0 < n_cols; k0 += 32) {
        int col = k0 + (sub8 << 3);
        if (w_row0 && col < n_cols) {
            __bf16 tmp8[8];
            unpack_quant_8_bf16_ct<QT>(w_row0, col, tmp8, nullptr);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh_w[r_in][dst_c + j] = tmp8[j];
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh_w[r_in][dst_c + j] = zero_bf;
        }
        if (w_row1 && col < n_cols) {
            __bf16 tmp8[8];
            unpack_quant_8_bf16_ct<QT>(w_row1, col, tmp8, nullptr);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh_w[r_in + 64][dst_c + j] = tmp8[j];
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh_w[r_in + 64][dst_c + j] = zero_bf;
        }

        if (x_row0 && col < n_cols) {
            const float* xp = x_row0 + col;
            float4 x0 = *(const float4*)xp;
            float4 x1 = *(const float4*)(xp + 4);
            sh_x[r_in][dst_c + 0] = f32_to_bf16_rtne(x0.x);
            sh_x[r_in][dst_c + 1] = f32_to_bf16_rtne(x0.y);
            sh_x[r_in][dst_c + 2] = f32_to_bf16_rtne(x0.z);
            sh_x[r_in][dst_c + 3] = f32_to_bf16_rtne(x0.w);
            sh_x[r_in][dst_c + 4] = f32_to_bf16_rtne(x1.x);
            sh_x[r_in][dst_c + 5] = f32_to_bf16_rtne(x1.y);
            sh_x[r_in][dst_c + 6] = f32_to_bf16_rtne(x1.z);
            sh_x[r_in][dst_c + 7] = f32_to_bf16_rtne(x1.w);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh_x[r_in][dst_c + j] = zero_bf;
        }
        if (x_row1 && col < n_cols) {
            const float* xp = x_row1 + col;
            float4 x0 = *(const float4*)xp;
            float4 x1 = *(const float4*)(xp + 4);
            sh_x[r_in + 64][dst_c + 0] = f32_to_bf16_rtne(x0.x);
            sh_x[r_in + 64][dst_c + 1] = f32_to_bf16_rtne(x0.y);
            sh_x[r_in + 64][dst_c + 2] = f32_to_bf16_rtne(x0.z);
            sh_x[r_in + 64][dst_c + 3] = f32_to_bf16_rtne(x0.w);
            sh_x[r_in + 64][dst_c + 4] = f32_to_bf16_rtne(x1.x);
            sh_x[r_in + 64][dst_c + 5] = f32_to_bf16_rtne(x1.y);
            sh_x[r_in + 64][dst_c + 6] = f32_to_bf16_rtne(x1.z);
            sh_x[r_in + 64][dst_c + 7] = f32_to_bf16_rtne(x1.w);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh_x[r_in + 64][dst_c + j] = zero_bf;
        }
        barrier_lds();

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            int src_c = (ks + k_lane_off) ^ mn_swz;
            bf16x8 a0, a1;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                a0[i] = sh_w[m_base + mn][src_c + i];
                a1[i] = sh_w[m_base + 16 + mn][src_c + i];
            }
            #pragma unroll
            for (int ns = 0; ns < 4; ++ns) {
                bf16x8 b_frag;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    b_frag[i] = sh_x[n_base + ns * 16 + mn][src_c + i];
                }
                acc[0][ns] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b_frag, acc[0][ns]);
                acc[1][ns] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b_frag, acc[1][ns]);
            }
        }
        barrier_lds();
    }

    int row0_base = row_b + m_base + (lane >> 4) * 8;
    #pragma unroll
    for (int ns = 0; ns < 4; ++ns) {
        int tok = tok_b + n_base + ns * 16 + mn;
        if (tok < n_tokens) {
            float* yt = y + (size_t)tok * (size_t)n_rows;
            #pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                int r0 = row0_base + ms * 16;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int r = r0 + i;
                    if (r < n_rows) yt[r] = acc[ms][ns][i];
                }
            }
        }
    }
}

#define DEFINE_GEMM_WMMA_128(SUFFIX, QT) \
extern "C" __global__ __launch_bounds__(256, 2) void gemm_wmma_128x128_##SUFFIX( \
    const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, \
    int n_rows, int n_cols, size_t rb, int n_tokens \
) { gemm_wmma_128x128_q_impl<QT>(w, x, y, n_rows, n_cols, rb, n_tokens); }

DEFINE_GEMM_WMMA_128(q4k, QT_Q4_K)
DEFINE_GEMM_WMMA_128(q5k, QT_Q5_K)
DEFINE_GEMM_WMMA_128(q6k, QT_Q6_K)
DEFINE_GEMM_WMMA_128(q8_0, QT_Q8_0)
DEFINE_GEMM_WMMA_128(mxfp4, QT_MXFP4)
DEFINE_GEMM_WMMA_128(bf16, QT_BF16)
#undef DEFINE_GEMM_WMMA_128

// Fused mHC `w_up * lo -> sigmoid * xn -> mean across hc=4 streams` (`BF16` and `Q8_0`, compile-time specialized).
// Launch: grid = (n_embd, 1, 1), block = 128 (4 warps = 4 hc streams).
template <int QT, int MAX_T>
__device__ __forceinline__ void hc_up_pregated_mt_impl(
    const uint8_t* __restrict__ w_up, // [hc * n_embd, hc_lr]
    const float* __restrict__ lo,     // [nt, hc_lr]
    const float* __restrict__ xn,     // [nt, hc, n_embd]
    float* __restrict__ cur,          // [nt, n_embd]
    float* __restrict__ host_cur,     // [nt, n_embd] pinned host (nullable)
    int n_embd,
    int hc,
    int hc_lr,
    size_t row_bytes,
    int qt_up,
    int nt
) {
    int d = (int)blockIdx.x;
    if (d >= n_embd || hc != 4 || qt_up != QT) return;
    int tid = (int)threadIdx.x;
    int c = tid >> 5;
    int lane = tid & 31;
    int row = c * n_embd + d;
    const uint8_t* w_row = w_up + (size_t)row * row_bytes;

    float acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    if (QT == QT_BF16 && hc_lr == 320) {
        int col = lane * 10;
        const uint32_t* wp = (const uint32_t*)(w_row + (size_t)col * 2);
        float w10[10];
        #pragma unroll
        for (int j = 0; j < 5; ++j) {
            uint32_t u = wp[j];
            w10[2 * j]     = __uint_as_float(u << 16);
            w10[2 * j + 1] = __uint_as_float(u & 0xffff0000u);
        }
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (MAX_T == 1 || t < nt) {
                const float2* lp = (const float2*)(lo + (size_t)t * 320 + (size_t)col);
                #pragma unroll
                for (int j = 0; j < 5; ++j) {
                    float2 lv = lp[j];
                    acc[t] = fmaf(w10[2 * j], lv.x, acc[t]);
                    acc[t] = fmaf(w10[2 * j + 1], lv.y, acc[t]);
                }
            }
        }
    } else if ((hc_lr & 7) == 0) {
        for (int col8 = lane * 8; col8 < hc_lr; col8 += 256) {
            float w8[8];
            unpack_quant_8_ct<QT>(w_row, col8, w8, nullptr);
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (MAX_T == 1 || t < nt) {
                    const float* lt = lo + (size_t)t * (size_t)hc_lr + (size_t)col8;
                    float4 x0 = *(const float4*)lt;
                    float4 x1 = *(const float4*)(lt + 4);
                    acc[t] = fmaf(w8[0], x0.x, acc[t]);
                    acc[t] = fmaf(w8[1], x0.y, acc[t]);
                    acc[t] = fmaf(w8[2], x0.z, acc[t]);
                    acc[t] = fmaf(w8[3], x0.w, acc[t]);
                    acc[t] = fmaf(w8[4], x1.x, acc[t]);
                    acc[t] = fmaf(w8[5], x1.y, acc[t]);
                    acc[t] = fmaf(w8[6], x1.z, acc[t]);
                    acc[t] = fmaf(w8[7], x1.w, acc[t]);
                }
            }
        }
    }

    __shared__ float sh_s[4][MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (MAX_T == 1 || t < nt) {
            float gate = warp_reduce_sum(acc[t]);
            if (lane == 0) {
                float xv = xn[((size_t)t * 4 + (size_t)c) * (size_t)n_embd + (size_t)d];
                sh_s[c][t] = xv * sigmoidf_fast(gate);
            }
        }
    }
    barrier_lds();
    if (c == 0 && lane < nt) {
        float val = 0.25f * (sh_s[0][lane] + sh_s[1][lane] + sh_s[2][lane] + sh_s[3][lane]);
        size_t idx = (size_t)lane * (size_t)n_embd + (size_t)d;
        cur[idx] = val;
        if (host_cur != nullptr) host_cur[idx] = val;
    }
}

extern "C" __global__ void hc_up_pregated_mt1_f32(
    const uint8_t* __restrict__ w_up, const float* __restrict__ lo, const float* __restrict__ xn,
    float* __restrict__ cur, float* __restrict__ host_cur, int n_embd, int hc, int hc_lr, size_t row_bytes, int qt_up, int nt
) { hc_up_pregated_mt_impl<QT_BF16, 1>(w_up, lo, xn, cur, host_cur, n_embd, hc, hc_lr, row_bytes, qt_up, nt); }

extern "C" __global__ void hc_up_pregated_mt2_f32(
    const uint8_t* __restrict__ w_up, const float* __restrict__ lo, const float* __restrict__ xn,
    float* __restrict__ cur, float* __restrict__ host_cur, int n_embd, int hc, int hc_lr, size_t row_bytes, int qt_up, int nt
) { hc_up_pregated_mt_impl<QT_BF16, 2>(w_up, lo, xn, cur, host_cur, n_embd, hc, hc_lr, row_bytes, qt_up, nt); }

extern "C" __global__ void hc_up_pregated_mt4_f32(
    const uint8_t* __restrict__ w_up, const float* __restrict__ lo, const float* __restrict__ xn,
    float* __restrict__ cur, float* __restrict__ host_cur, int n_embd, int hc, int hc_lr, size_t row_bytes, int qt_up, int nt
) { hc_up_pregated_mt_impl<QT_BF16, 5>(w_up, lo, xn, cur, host_cur, n_embd, hc, hc_lr, row_bytes, qt_up, nt); }

extern "C" __global__ void hc_up_pregated_mt8_f32(
    const uint8_t* __restrict__ w_up, const float* __restrict__ lo, const float* __restrict__ xn,
    float* __restrict__ cur, float* __restrict__ host_cur, int n_embd, int hc, int hc_lr, size_t row_bytes, int qt_up, int nt
) { hc_up_pregated_mt_impl<QT_BF16, 8>(w_up, lo, xn, cur, host_cur, n_embd, hc, hc_lr, row_bytes, qt_up, nt); }

extern "C" __global__ void hc_up_pregated_mt16_f32(
    const uint8_t* __restrict__ w_up, const float* __restrict__ lo, const float* __restrict__ xn,
    float* __restrict__ cur, float* __restrict__ host_cur, int n_embd, int hc, int hc_lr, size_t row_bytes, int qt_up, int nt
) { hc_up_pregated_mt_impl<QT_BF16, 16>(w_up, lo, xn, cur, host_cur, n_embd, hc, hc_lr, row_bytes, qt_up, nt); }

extern "C" __global__ void hc_up_pregated_q8_0_mt1_f32(
    const uint8_t* __restrict__ w_up, const float* __restrict__ lo, const float* __restrict__ xn,
    float* __restrict__ cur, float* __restrict__ host_cur, int n_embd, int hc, int hc_lr, size_t row_bytes, int qt_up, int nt
) { hc_up_pregated_mt_impl<QT_Q8_0, 1>(w_up, lo, xn, cur, host_cur, n_embd, hc, hc_lr, row_bytes, qt_up, nt); }

extern "C" __global__ void hc_up_pregated_q8_0_mt2_f32(
    const uint8_t* __restrict__ w_up, const float* __restrict__ lo, const float* __restrict__ xn,
    float* __restrict__ cur, float* __restrict__ host_cur, int n_embd, int hc, int hc_lr, size_t row_bytes, int qt_up, int nt
) { hc_up_pregated_mt_impl<QT_Q8_0, 2>(w_up, lo, xn, cur, host_cur, n_embd, hc, hc_lr, row_bytes, qt_up, nt); }

extern "C" __global__ void hc_up_pregated_q8_0_mt4_f32(
    const uint8_t* __restrict__ w_up, const float* __restrict__ lo, const float* __restrict__ xn,
    float* __restrict__ cur, float* __restrict__ host_cur, int n_embd, int hc, int hc_lr, size_t row_bytes, int qt_up, int nt
) { hc_up_pregated_mt_impl<QT_Q8_0, 5>(w_up, lo, xn, cur, host_cur, n_embd, hc, hc_lr, row_bytes, qt_up, nt); }

extern "C" __global__ void hc_up_pregated_q8_0_mt8_f32(
    const uint8_t* __restrict__ w_up, const float* __restrict__ lo, const float* __restrict__ xn,
    float* __restrict__ cur, float* __restrict__ host_cur, int n_embd, int hc, int hc_lr, size_t row_bytes, int qt_up, int nt
) { hc_up_pregated_mt_impl<QT_Q8_0, 8>(w_up, lo, xn, cur, host_cur, n_embd, hc, hc_lr, row_bytes, qt_up, nt); }

extern "C" __global__ void hc_up_pregated_q8_0_mt16_f32(
    const uint8_t* __restrict__ w_up, const float* __restrict__ lo, const float* __restrict__ xn,
    float* __restrict__ cur, float* __restrict__ host_cur, int n_embd, int hc, int hc_lr, size_t row_bytes, int qt_up, int nt
) { hc_up_pregated_mt_impl<QT_Q8_0, 16>(w_up, lo, xn, cur, host_cur, n_embd, hc, hc_lr, row_bytes, qt_up, nt); }

// Fused BF16 WMMA mHC up-projection + pre-gating across `hc == 4` streams for `nt > 16` (`hc_lr % 32 == 0`).
// Launch: grid = (ceil(n_embd / 64), ceil(n_tokens / 64), 1), block = 256.
template <int QT>
__device__ __forceinline__ void hc_up_pregated_wmma_impl(
    const uint8_t* __restrict__ w_up, // [4 * n_embd, hc_lr]
    const float* __restrict__ lo,     // [n_tokens, hc_lr]
    const float* __restrict__ xn,     // [n_tokens, 4, n_embd]
    float* __restrict__ cur,          // [n_tokens, n_embd]
    int n_embd,
    int hc_lr,
    int n_tokens
) {
    __shared__ __bf16 sh_w[64][36];
    __shared__ __bf16 sh_lo[64][36];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int r_in = tid >> 2;
    int sub8 = tid & 3;

    int d_global = (int)blockIdx.x * 64 + r_in;
    int tok_b0 = (int)blockIdx.y * 64;
    int tok_in = tok_b0 + r_in;
    const float* lo_row = (tok_in < n_tokens) ? (lo + (size_t)tok_in * (size_t)hc_lr) : nullptr;
    size_t row_bytes = (QT == QT_BF16) ? ((size_t)hc_lr * 2u) : ((size_t)(hc_lr >> 5) * 34u);

    int m_base = (wid >> 1) * 16;
    int n_base = (wid & 1) * 32;
    int mn = lane & 15;
    int k_lane_off = (lane >> 4) * 8;
    int d0 = (int)blockIdx.x * 64 + m_base + (lane >> 4) * 8;
    __bf16 zero_bf = f32_to_bf16_rtne(0.0f);

    f32x8 sum_out[2];
    sum_out[0] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    sum_out[1] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int c = 0; c < 4; ++c) {
        f32x8 gate_acc[2];
        gate_acc[0] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        gate_acc[1] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const uint8_t* w_row = (d_global < n_embd)
            ? (w_up + ((size_t)c * (size_t)n_embd + (size_t)d_global) * row_bytes)
            : nullptr;

        for (int k0 = 0; k0 < hc_lr; k0 += 32) {
            int col = k0 + sub8 * 8;
            if (w_row) {
                __bf16 tmp8[8];
                if constexpr (QT == QT_BF16) {
                    memcpy(tmp8, w_row + (size_t)col * 2u, 16);
                } else {
                    unpack_quant_8_bf16_ct<QT>(w_row, col, tmp8, nullptr);
                }
                #pragma unroll
                for (int j = 0; j < 8; ++j) sh_w[r_in][sub8 * 8 + j] = tmp8[j];
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) sh_w[r_in][sub8 * 8 + j] = zero_bf;
            }
            if (lo_row) {
                const float* lp = lo_row + col;
                float4 l0 = *(const float4*)lp;
                float4 l1 = *(const float4*)(lp + 4);
                sh_lo[r_in][sub8 * 8 + 0] = f32_to_bf16_rtne(l0.x);
                sh_lo[r_in][sub8 * 8 + 1] = f32_to_bf16_rtne(l0.y);
                sh_lo[r_in][sub8 * 8 + 2] = f32_to_bf16_rtne(l0.z);
                sh_lo[r_in][sub8 * 8 + 3] = f32_to_bf16_rtne(l0.w);
                sh_lo[r_in][sub8 * 8 + 4] = f32_to_bf16_rtne(l1.x);
                sh_lo[r_in][sub8 * 8 + 5] = f32_to_bf16_rtne(l1.y);
                sh_lo[r_in][sub8 * 8 + 6] = f32_to_bf16_rtne(l1.z);
                sh_lo[r_in][sub8 * 8 + 7] = f32_to_bf16_rtne(l1.w);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) sh_lo[r_in][sub8 * 8 + j] = zero_bf;
            }
            barrier_lds();

            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                bf16x8 a_frag;
                #pragma unroll
                for (int i = 0; i < 8; ++i) a_frag[i] = sh_w[m_base + mn][ks + k_lane_off + i];
                #pragma unroll
                for (int ns = 0; ns < 2; ++ns) {
                    bf16x8 b_frag;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) b_frag[i] = sh_lo[n_base + ns * 16 + mn][ks + k_lane_off + i];
                    gate_acc[ns] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_frag, b_frag, gate_acc[ns]);
                }
            }
            barrier_lds();
        }

        #pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            int tok = tok_b0 + n_base + ns * 16 + (lane & 15);
            if (tok < n_tokens && d0 + 8 <= n_embd) {
                const float* xp = xn + ((size_t)tok * 4u + (size_t)c) * (size_t)n_embd + (size_t)d0;
                float4 x0 = *(const float4*)xp;
                float4 x1 = *(const float4*)(xp + 4);
                sum_out[ns][0] += x0.x * sigmoidf_fast(gate_acc[ns][0]);
                sum_out[ns][1] += x0.y * sigmoidf_fast(gate_acc[ns][1]);
                sum_out[ns][2] += x0.z * sigmoidf_fast(gate_acc[ns][2]);
                sum_out[ns][3] += x0.w * sigmoidf_fast(gate_acc[ns][3]);
                sum_out[ns][4] += x1.x * sigmoidf_fast(gate_acc[ns][4]);
                sum_out[ns][5] += x1.y * sigmoidf_fast(gate_acc[ns][5]);
                sum_out[ns][6] += x1.z * sigmoidf_fast(gate_acc[ns][6]);
                sum_out[ns][7] += x1.w * sigmoidf_fast(gate_acc[ns][7]);
            } else if (tok < n_tokens) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (d0 + i < n_embd) {
                        float xv = xn[((size_t)tok * 4u + (size_t)c) * (size_t)n_embd + (size_t)(d0 + i)];
                        sum_out[ns][i] += xv * sigmoidf_fast(gate_acc[ns][i]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int ns = 0; ns < 2; ++ns) {
        int tok = tok_b0 + n_base + ns * 16 + (lane & 15);
        if (tok < n_tokens && d0 + 8 <= n_embd) {
            float* cp = cur + (size_t)tok * (size_t)n_embd + (size_t)d0;
            *(float4*)cp = make_float4(
                sum_out[ns][0] * 0.25f, sum_out[ns][1] * 0.25f,
                sum_out[ns][2] * 0.25f, sum_out[ns][3] * 0.25f
            );
            *(float4*)(cp + 4) = make_float4(
                sum_out[ns][4] * 0.25f, sum_out[ns][5] * 0.25f,
                sum_out[ns][6] * 0.25f, sum_out[ns][7] * 0.25f
            );
        } else if (tok < n_tokens) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (d0 + i < n_embd) {
                    cur[(size_t)tok * (size_t)n_embd + (size_t)(d0 + i)] = sum_out[ns][i] * 0.25f;
                }
            }
        }
    }
}

extern "C" __global__ void hc_up_pregated_wmma_bf16(
    const uint8_t* __restrict__ w_up, const float* __restrict__ lo, const float* __restrict__ xn,
    float* __restrict__ cur, int n_embd, int hc_lr, int n_tokens
) { hc_up_pregated_wmma_impl<QT_BF16>(w_up, lo, xn, cur, n_embd, hc_lr, n_tokens); }

extern "C" __global__ void hc_up_pregated_wmma_q8_0(
    const uint8_t* __restrict__ w_up, const float* __restrict__ lo, const float* __restrict__ xn,
    float* __restrict__ cur, int n_embd, int hc_lr, int n_tokens
) { hc_up_pregated_wmma_impl<QT_Q8_0>(w_up, lo, xn, cur, n_embd, hc_lr, n_tokens); }

__device__ __forceinline__ void unpack_shexp_8_f32(
    int qt,
    const uint8_t* w_row,
    int col8,
    int n_cols,
    float* out8
) {
    if (qt == QT_Q4_K) { unpack_quant_8_ct<QT_Q4_K>(w_row, col8, out8, nullptr); return; }
    if (qt == QT_Q5_K) { unpack_quant_8_ct<QT_Q5_K>(w_row, col8, out8, nullptr); return; }
    if (qt == QT_Q6_K) { unpack_quant_8_ct<QT_Q6_K>(w_row, col8, out8, nullptr); return; }
    if (qt == QT_IQ4_XS) { unpack_quant_8_ct<QT_IQ4_XS>(w_row, col8, out8, nullptr); return; }
    unpack_quant_8_f32(qt, w_row, col8, n_cols, out8);
}

__device__ __forceinline__ void unpack_dense_shexp_8_f32(
    int qt,
    const uint8_t* w_row,
    int col8,
    int n_cols,
    float* out8
) {
    (void)n_cols;
    if (qt == QT_BF16) { unpack_quant_8_ct<QT_BF16>(w_row, col8, out8, nullptr); return; }
    if (qt == QT_Q4_K) { unpack_quant_8_ct<QT_Q4_K>(w_row, col8, out8, nullptr); return; }
    if (qt == QT_Q5_K) { unpack_quant_8_ct<QT_Q5_K>(w_row, col8, out8, nullptr); return; }
    if (qt == QT_Q6_K) { unpack_quant_8_ct<QT_Q6_K>(w_row, col8, out8, nullptr); return; }
    if (qt == QT_IQ4_XS) { unpack_quant_8_ct<QT_IQ4_XS>(w_row, col8, out8, nullptr); return; }
    if (qt == QT_Q8_0) { unpack_quant_8_ct<QT_Q8_0>(w_row, col8, out8, nullptr); return; }
    if (qt == QT_IQ2_XXS) { unpack_quant_8_ct<QT_IQ2_XXS>(w_row, col8, out8, nullptr); return; }
    if (qt == QT_IQ2_XS) { unpack_quant_8_ct<QT_IQ2_XS>(w_row, col8, out8, nullptr); return; }
    if (qt == QT_MXFP4) { unpack_quant_8_ct<QT_MXFP4>(w_row, col8, out8, nullptr); return; }
    if (qt == QT_MXFP8) { unpack_quant_8_ct<QT_MXFP8>(w_row, col8, out8, nullptr); return; }
    if (qt == QT_F16) { unpack_quant_8_ct<QT_F16>(w_row, col8, out8, nullptr); return; }
    if (qt == QT_F32) { memcpy(out8, w_row + (size_t)col8 * 4, 32); return; }
    #pragma unroll
    for (int j = 0; j < 8; ++j) out8[j] = 0.0f;
}

// Fused shared expert `silu(w_gate * x) * (w_up * x)` (+ optional 1-row `w_ginp * x` gate scalar) for `1 <= nt <= MAX_T`.
// Launch: grid = (ceil(n_ff / 4) + (w_ginp ? 1 : 0), 1, 1), block = 128 (`n_embd % 8 == 0`).
template <int MAX_T, int SPEC_QT = -1>
__device__ __forceinline__ void shexp_gate_up_glu_mt_impl(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ x,      // [nt, n_embd]
    float* __restrict__ out_hid,      // [nt, n_ff]
    int n_ff,
    int n_embd,
    size_t rb_g,
    size_t rb_u,
    int qt_g,
    int qt_u,
    int nt,
    const uint8_t* __restrict__ w_ginp,
    int qt_ginp,
    float* __restrict__ shexp_gate_out,
    float swiglu_limit
) {
    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int n_ff_blocks = (n_ff + 3) >> 2;
    if ((int)blockIdx.x == n_ff_blocks) {
        if (!w_ginp || !shexp_gate_out) return;
        float acc_g[MAX_T];
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc_g[t] = 0.0f;
        for (int col8 = tid * 8; col8 < n_embd; col8 += 1024) {
            float g8[8];
            unpack_dense_shexp_8_f32(qt_ginp, w_ginp, col8, n_embd, g8);
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (MAX_T == 1 || t < nt) {
                    const float* xt = x + (size_t)t * (size_t)n_embd + (size_t)col8;
                    float4 x0 = *(const float4*)xt;
                    float4 x1 = *(const float4*)(xt + 4);
                    acc_g[t] = fmaf(g8[0], x0.x, acc_g[t]);
                    acc_g[t] = fmaf(g8[1], x0.y, acc_g[t]);
                    acc_g[t] = fmaf(g8[2], x0.z, acc_g[t]);
                    acc_g[t] = fmaf(g8[3], x0.w, acc_g[t]);
                    acc_g[t] = fmaf(g8[4], x1.x, acc_g[t]);
                    acc_g[t] = fmaf(g8[5], x1.y, acc_g[t]);
                    acc_g[t] = fmaf(g8[6], x1.z, acc_g[t]);
                    acc_g[t] = fmaf(g8[7], x1.w, acc_g[t]);
                }
            }
        }
        __shared__ float sh_ginp[4][MAX_T];
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (MAX_T == 1 || t < nt) {
                float s = warp_reduce_sum(acc_g[t]);
                if (lane == 0) sh_ginp[warp][t] = s;
            }
        }
        barrier_lds();
        if (warp == 0) {
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (MAX_T == 1 || t < nt) {
                    float v = (lane < 4) ? sh_ginp[lane][t] : 0.0f;
                    v += __shfl_xor(v, 2, 32);
                    v += __shfl_xor(v, 1, 32);
                    if (lane == 0) shexp_gate_out[t] = v;
                }
            }
        }
        return;
    }

    int r = (int)blockIdx.x * 4 + warp;
    if (r >= n_ff) return;

    const uint8_t* gr = w_gate + (size_t)r * rb_g;
    const uint8_t* ur = w_up + (size_t)r * rb_u;
    float acc_g[MAX_T];
    float acc_u[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        acc_g[t] = 0.0f;
        acc_u[t] = 0.0f;
    }

    for (int col8 = lane * 8; col8 < n_embd; col8 += 256) {
        if constexpr (MAX_T > 8) {
            float g8[8], u8[8];
            if constexpr (SPEC_QT >= 0) {
                unpack_quant_8_ct<SPEC_QT>(gr, col8, g8, nullptr);
                unpack_quant_8_ct<SPEC_QT>(ur, col8, u8, nullptr);
            } else {
                unpack_dense_shexp_8_f32(qt_g, gr, col8, n_embd, g8);
                unpack_dense_shexp_8_f32(qt_u, ur, col8, n_embd, u8);
            }
            #pragma unroll
            for (int t0 = 0; t0 < MAX_T; t0 += 4) {
                float4 bx0[4], bx1[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int t = t0 + k;
                    if (t < nt) {
                        const float* xt = x + (size_t)t * (size_t)n_embd + (size_t)col8;
                        bx0[k] = *(const float4*)xt;
                        bx1[k] = *(const float4*)(xt + 4);
                    }
                }
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int t = t0 + k;
                    if (t < nt) {
                        float4 a0 = bx0[k], a1 = bx1[k];
                        float rg = acc_g[t];
                        float ru = acc_u[t];
                        rg = fmaf(g8[0], a0.x, rg); ru = fmaf(u8[0], a0.x, ru);
                        rg = fmaf(g8[1], a0.y, rg); ru = fmaf(u8[1], a0.y, ru);
                        rg = fmaf(g8[2], a0.z, rg); ru = fmaf(u8[2], a0.z, ru);
                        rg = fmaf(g8[3], a0.w, rg); ru = fmaf(u8[3], a0.w, ru);
                        rg = fmaf(g8[4], a1.x, rg); ru = fmaf(u8[4], a1.x, ru);
                        rg = fmaf(g8[5], a1.y, rg); ru = fmaf(u8[5], a1.y, ru);
                        rg = fmaf(g8[6], a1.z, rg); ru = fmaf(u8[6], a1.z, ru);
                        rg = fmaf(g8[7], a1.w, rg); ru = fmaf(u8[7], a1.w, ru);
                        acc_g[t] = rg;
                        acc_u[t] = ru;
                    }
                }
            }
        } else {
            float4 x0[MAX_T], x1[MAX_T];
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (MAX_T == 1 || t < nt) {
                    const float* xt = x + (size_t)t * (size_t)n_embd + (size_t)col8;
                    x0[t] = *(const float4*)xt;
                    x1[t] = *(const float4*)(xt + 4);
                }
            }
            float g8[8], u8[8];
            if constexpr (SPEC_QT >= 0) {
                unpack_quant_8_ct<SPEC_QT>(gr, col8, g8, nullptr);
                unpack_quant_8_ct<SPEC_QT>(ur, col8, u8, nullptr);
            } else {
                unpack_dense_shexp_8_f32(qt_g, gr, col8, n_embd, g8);
                unpack_dense_shexp_8_f32(qt_u, ur, col8, n_embd, u8);
            }
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (MAX_T == 1 || t < nt) {
                    acc_g[t] = fmaf(g8[0], x0[t].x, acc_g[t]); acc_u[t] = fmaf(u8[0], x0[t].x, acc_u[t]);
                    acc_g[t] = fmaf(g8[1], x0[t].y, acc_g[t]); acc_u[t] = fmaf(u8[1], x0[t].y, acc_u[t]);
                    acc_g[t] = fmaf(g8[2], x0[t].z, acc_g[t]); acc_u[t] = fmaf(u8[2], x0[t].z, acc_u[t]);
                    acc_g[t] = fmaf(g8[3], x0[t].w, acc_g[t]); acc_u[t] = fmaf(u8[3], x0[t].w, acc_u[t]);
                    acc_g[t] = fmaf(g8[4], x1[t].x, acc_g[t]); acc_u[t] = fmaf(u8[4], x1[t].x, acc_u[t]);
                    acc_g[t] = fmaf(g8[5], x1[t].y, acc_g[t]); acc_u[t] = fmaf(u8[5], x1[t].y, acc_u[t]);
                    acc_g[t] = fmaf(g8[6], x1[t].z, acc_g[t]); acc_u[t] = fmaf(u8[6], x1[t].z, acc_u[t]);
                    acc_g[t] = fmaf(g8[7], x1[t].w, acc_g[t]); acc_u[t] = fmaf(u8[7], x1[t].w, acc_u[t]);
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (MAX_T == 1 || t < nt) {
            float gs = warp_reduce_sum(acc_g[t]);
            float us = warp_reduce_sum(acc_u[t]);
            if (lane == 0) {
                out_hid[(size_t)t * (size_t)n_ff + (size_t)r] = swiglu_eval_f32(gs, us, swiglu_limit);
            }
        }
    }
}

extern "C" __global__ void shexp_gate_up_glu_mt1_f32(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ x,
    float* __restrict__ out_hid,
    int n_ff,
    int n_embd,
    size_t rb_g,
    size_t rb_u,
    int qt_g,
    int qt_u,
    int nt,
    const uint8_t* __restrict__ w_ginp,
    int qt_ginp,
    float* __restrict__ shexp_gate_out,
    float swiglu_limit
) {
    shexp_gate_up_glu_mt_impl<1>(w_gate, w_up, x, out_hid, n_ff, n_embd, rb_g, rb_u, qt_g, qt_u, nt, w_ginp, qt_ginp, shexp_gate_out, swiglu_limit);
}

extern "C" __global__ void shexp_gate_up_glu_mt2_f32(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ x,
    float* __restrict__ out_hid,
    int n_ff,
    int n_embd,
    size_t rb_g,
    size_t rb_u,
    int qt_g,
    int qt_u,
    int nt,
    const uint8_t* __restrict__ w_ginp,
    int qt_ginp,
    float* __restrict__ shexp_gate_out,
    float swiglu_limit
) {
    shexp_gate_up_glu_mt_impl<2>(w_gate, w_up, x, out_hid, n_ff, n_embd, rb_g, rb_u, qt_g, qt_u, nt, w_ginp, qt_ginp, shexp_gate_out, swiglu_limit);
}

extern "C" __global__ __launch_bounds__(128, 8) void shexp_gate_up_glu_mt4_f32(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ x,
    float* __restrict__ out_hid,
    int n_ff,
    int n_embd,
    size_t rb_g,
    size_t rb_u,
    int qt_g,
    int qt_u,
    int nt,
    const uint8_t* __restrict__ w_ginp,
    int qt_ginp,
    float* __restrict__ shexp_gate_out,
    float swiglu_limit
) {
    shexp_gate_up_glu_mt_impl<5>(w_gate, w_up, x, out_hid, n_ff, n_embd, rb_g, rb_u, qt_g, qt_u, nt, w_ginp, qt_ginp, shexp_gate_out, swiglu_limit);
}

extern "C" __global__ __launch_bounds__(128, 3) void shexp_gate_up_glu_mt16_f32(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ x,
    float* __restrict__ out_hid,
    int n_ff,
    int n_embd,
    size_t rb_g,
    size_t rb_u,
    int qt_g,
    int qt_u,
    int nt,
    const uint8_t* __restrict__ w_ginp,
    int qt_ginp,
    float* __restrict__ shexp_gate_out,
    float swiglu_limit
) {
    shexp_gate_up_glu_mt_impl<16>(w_gate, w_up, x, out_hid, n_ff, n_embd, rb_g, rb_u, qt_g, qt_u, nt, w_ginp, qt_ginp, shexp_gate_out, swiglu_limit);
}

extern "C" __global__ void shexp_gate_up_glu_q8_0_mt1_f32(
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_up,
    const float* __restrict__ x, float* __restrict__ out_hid,
    int n_ff, int n_embd, size_t rb_g, size_t rb_u, int qt_g, int qt_u, int nt,
    const uint8_t* __restrict__ w_ginp, int qt_ginp, float* __restrict__ shexp_gate_out, float swiglu_limit
) {
    shexp_gate_up_glu_mt_impl<1, QT_Q8_0>(w_gate, w_up, x, out_hid, n_ff, n_embd, rb_g, rb_u, qt_g, qt_u, nt, w_ginp, qt_ginp, shexp_gate_out, swiglu_limit);
}

extern "C" __global__ void shexp_gate_up_glu_q8_0_mt2_f32(
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_up,
    const float* __restrict__ x, float* __restrict__ out_hid,
    int n_ff, int n_embd, size_t rb_g, size_t rb_u, int qt_g, int qt_u, int nt,
    const uint8_t* __restrict__ w_ginp, int qt_ginp, float* __restrict__ shexp_gate_out, float swiglu_limit
) {
    shexp_gate_up_glu_mt_impl<2, QT_Q8_0>(w_gate, w_up, x, out_hid, n_ff, n_embd, rb_g, rb_u, qt_g, qt_u, nt, w_ginp, qt_ginp, shexp_gate_out, swiglu_limit);
}

extern "C" __global__ __launch_bounds__(128, 8) void shexp_gate_up_glu_q8_0_mt4_f32(
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_up,
    const float* __restrict__ x, float* __restrict__ out_hid,
    int n_ff, int n_embd, size_t rb_g, size_t rb_u, int qt_g, int qt_u, int nt,
    const uint8_t* __restrict__ w_ginp, int qt_ginp, float* __restrict__ shexp_gate_out, float swiglu_limit
) {
    shexp_gate_up_glu_mt_impl<5, QT_Q8_0>(w_gate, w_up, x, out_hid, n_ff, n_embd, rb_g, rb_u, qt_g, qt_u, nt, w_ginp, qt_ginp, shexp_gate_out, swiglu_limit);
}

extern "C" __global__ __launch_bounds__(128, 4) void shexp_gate_up_glu_q8_0_mt8_f32(
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_up,
    const float* __restrict__ x, float* __restrict__ out_hid,
    int n_ff, int n_embd, size_t rb_g, size_t rb_u, int qt_g, int qt_u, int nt,
    const uint8_t* __restrict__ w_ginp, int qt_ginp, float* __restrict__ shexp_gate_out, float swiglu_limit
) {
    shexp_gate_up_glu_mt_impl<8, QT_Q8_0>(w_gate, w_up, x, out_hid, n_ff, n_embd, rb_g, rb_u, qt_g, qt_u, nt, w_ginp, qt_ginp, shexp_gate_out, swiglu_limit);
}

extern "C" __global__ __launch_bounds__(128, 4) void shexp_gate_up_glu_q8_0_mt12_f32(
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_up,
    const float* __restrict__ x, float* __restrict__ out_hid,
    int n_ff, int n_embd, size_t rb_g, size_t rb_u, int qt_g, int qt_u, int nt,
    const uint8_t* __restrict__ w_ginp, int qt_ginp, float* __restrict__ shexp_gate_out, float swiglu_limit
) {
    shexp_gate_up_glu_mt_impl<12, QT_Q8_0>(w_gate, w_up, x, out_hid, n_ff, n_embd, rb_g, rb_u, qt_g, qt_u, nt, w_ginp, qt_ginp, shexp_gate_out, swiglu_limit);
}

// Fused short-K quantized shared-expert down + optional sigmoid gate accumulate into `moe_out`.
// Requires `n_cols % 128 == 0` (e.g. n_cols = 512..2304 across 16-lane half-warps).
// Launch: grid = (ceil(n_rows / 8), 1, 1), block = 128.
template <int QT, int MAX_T>
__device__ __forceinline__ void shexp_down_sigmoid_acc_q_mt_impl(
    const uint8_t* __restrict__ w_down,
    const float* __restrict__ x_hid,        // [nt, n_cols]
    const float* __restrict__ shexp_gate,   // nullable [nt]
    float* __restrict__ moe_out,            // [nt, n_rows]
    int n_rows,
    int n_cols,
    size_t row_bytes,
    int nt
) {
    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int half_w = lane >> 4;
    int hlane = lane & 15;
    int row = (int)blockIdx.x * 8 + warp * 2 + half_w;
    if (row >= n_rows) return;

    const uint8_t* wr = w_down + (size_t)row * row_bytes;
    float acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int col8 = hlane * 8; col8 < n_cols; col8 += 128) {
        if constexpr (MAX_T > 8) {
            float w8[8];
            unpack_quant_8_ct<QT>(wr, col8, w8, nullptr);
            #pragma unroll
            for (int t0 = 0; t0 < MAX_T; t0 += 4) {
                float4 bx0[4], bx1[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int t = t0 + k;
                    if (t < nt) {
                        const float* xt = x_hid + (size_t)t * (size_t)n_cols + (size_t)col8;
                        bx0[k] = *(const float4*)xt;
                        bx1[k] = *(const float4*)(xt + 4);
                    }
                }
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int t = t0 + k;
                    if (t < nt) {
                        float4 a0 = bx0[k], a1 = bx1[k];
                        float r = acc[t];
                        r = fmaf(w8[0], a0.x, r); r = fmaf(w8[1], a0.y, r);
                        r = fmaf(w8[2], a0.z, r); r = fmaf(w8[3], a0.w, r);
                        r = fmaf(w8[4], a1.x, r); r = fmaf(w8[5], a1.y, r);
                        r = fmaf(w8[6], a1.z, r); r = fmaf(w8[7], a1.w, r);
                        acc[t] = r;
                    }
                }
            }
        } else {
            float4 x0[MAX_T], x1[MAX_T];
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (MAX_T == 1 || t < nt) {
                    const float* xt = x_hid + (size_t)t * (size_t)n_cols + (size_t)col8;
                    x0[t] = *(const float4*)xt;
                    x1[t] = *(const float4*)(xt + 4);
                }
            }
            float w8[8];
            unpack_quant_8_ct<QT>(wr, col8, w8, nullptr);
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (MAX_T == 1 || t < nt) {
                    acc[t] = fmaf(w8[0], x0[t].x, acc[t]);
                    acc[t] = fmaf(w8[1], x0[t].y, acc[t]);
                    acc[t] = fmaf(w8[2], x0[t].z, acc[t]);
                    acc[t] = fmaf(w8[3], x0[t].w, acc[t]);
                    acc[t] = fmaf(w8[4], x1[t].x, acc[t]);
                    acc[t] = fmaf(w8[5], x1[t].y, acc[t]);
                    acc[t] = fmaf(w8[6], x1[t].z, acc[t]);
                    acc[t] = fmaf(w8[7], x1[t].w, acc[t]);
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (MAX_T == 1 || t < nt) {
            float s = half_warp_reduce_sum(acc[t]);
            if (hlane == 0) {
                float g = shexp_gate ? sigmoidf_fast(shexp_gate[t]) : 1.0f;
                moe_out[(size_t)t * (size_t)n_rows + (size_t)row] += s * g;
            }
        }
    }
}

#define DEFINE_SHEXP_DOWN_SIGACC(SUFFIX, QT_ENUM) \
extern "C" __global__ void shexp_down_sigmoid_acc_##SUFFIX##_mt1( \
    const uint8_t* __restrict__ w_down, const float* __restrict__ x, const float* __restrict__ sg, \
    float* __restrict__ moe_out, int n_rows, int n_cols, size_t rb, int nt \
) { \
    shexp_down_sigmoid_acc_q_mt_impl<QT_ENUM, 1>(w_down, x, sg, moe_out, n_rows, n_cols, rb, nt); \
} \
extern "C" __global__ void shexp_down_sigmoid_acc_##SUFFIX##_mt4( \
    const uint8_t* __restrict__ w_down, const float* __restrict__ x, const float* __restrict__ sg, \
    float* __restrict__ moe_out, int n_rows, int n_cols, size_t rb, int nt \
) { \
    shexp_down_sigmoid_acc_q_mt_impl<QT_ENUM, 5>(w_down, x, sg, moe_out, n_rows, n_cols, rb, nt); \
} \
extern "C" __global__ void shexp_down_sigmoid_acc_##SUFFIX##_mt8( \
    const uint8_t* __restrict__ w_down, const float* __restrict__ x, const float* __restrict__ sg, \
    float* __restrict__ moe_out, int n_rows, int n_cols, size_t rb, int nt \
) { \
    shexp_down_sigmoid_acc_q_mt_impl<QT_ENUM, 8>(w_down, x, sg, moe_out, n_rows, n_cols, rb, nt); \
} \
extern "C" __global__ void shexp_down_sigmoid_acc_##SUFFIX##_mt12( \
    const uint8_t* __restrict__ w_down, const float* __restrict__ x, const float* __restrict__ sg, \
    float* __restrict__ moe_out, int n_rows, int n_cols, size_t rb, int nt \
) { \
    shexp_down_sigmoid_acc_q_mt_impl<QT_ENUM, 12>(w_down, x, sg, moe_out, n_rows, n_cols, rb, nt); \
}

DEFINE_SHEXP_DOWN_SIGACC(q6k, QT_Q6_K)
DEFINE_SHEXP_DOWN_SIGACC(q8_0, QT_Q8_0)
DEFINE_SHEXP_DOWN_SIGACC(bf16, QT_BF16)
#undef DEFINE_SHEXP_DOWN_SIGACC

// GPU Bucket Builder for routed MoE (`exp_to_slot[exp] >= 0` resident on GPU).
// Launch: grid = (1, 1, 1), block = 256.
extern "C" __global__ void moe_build_buckets_i32(
    const int32_t* __restrict__ top_idx,     // [nt * top_k]
    const int32_t* __restrict__ exp_to_slot, // [n_experts]
    int32_t* __restrict__ active_slots,      // [n_experts]
    int32_t* __restrict__ bucket_offsets,    // [n_experts + 1]
    int32_t* __restrict__ bucket_assigns,    // [nt * top_k]
    int32_t* __restrict__ d_n_active,        // [1]
    int32_t* __restrict__ d_miss_count,      // [1]
    int n_assigns,
    int n_experts
) {
    int tid = (int)threadIdx.x;
    __shared__ int32_t sh_counts[1024];
    __shared__ int32_t sh_offsets[1024];
    __shared__ int32_t sh_slot[1024];
    __shared__ int32_t sh_miss;

    for (int e = tid; e < n_experts; e += (int)blockDim.x) {
        sh_counts[e] = 0;
        sh_slot[e] = exp_to_slot[e];
    }
    if (tid == 0) sh_miss = 0;
    barrier_lds();

    for (int i = tid; i < n_assigns; i += (int)blockDim.x) {
        int e = top_idx[i];
        if (e >= 0 && e < n_experts && sh_slot[e] >= 0) {
            atomicAdd(&sh_counts[e], 1);
        } else {
            atomicAdd(&sh_miss, 1);
        }
    }
    barrier_lds();

    if ((tid >> 5) == 0) {
        int lane = tid & 31;
        int off = 0;
        int act = 0;
        for (int base = 0; base < n_experts; base += 32) {
            int e = base + lane;
            int c = (e < n_experts) ? sh_counts[e] : 0;
            bool is_act = (c > 0);
            uint64_t mask = __ballot(is_act);
            int rank = __popcll(mask & ((1ull << lane) - 1ull));
            int prefix = c;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                int n = __shfl_up(prefix, d, 32);
                if (lane >= d) prefix += n;
            }
            int off_before = off + prefix - c;
            if (is_act) {
                active_slots[act + rank] = sh_slot[e];
                bucket_offsets[act + rank] = off_before;
                sh_offsets[e] = off_before;
            }
            act += __popcll(mask);
            off += __shfl(prefix, 31, 32);
        }
        if (lane == 0) {
            bucket_offsets[act] = off;
            *d_n_active = act;
            *d_miss_count = sh_miss;
        }
    }
    barrier_lds();

    for (int i = tid; i < n_assigns; i += (int)blockDim.x) {
        int e = top_idx[i];
        if (e >= 0 && e < n_experts && sh_slot[e] >= 0) {
            int pos = atomicAdd(&sh_offsets[e], 1);
            bucket_assigns[pos] = i;
        }
    }
}

// Bucketed GPU resident MoE gate_up + silu reading each unique active expert ONCE per chunk of 8 tokens.
// Launch: grid = (ceil(n_ff / 4), max_buckets, 1), block = 128.
// Set `max_m = 0x7fffffff` normally, or `15` when paired with `moe_wmma_gate_up_bucketed_gfx12`.
extern "C" __global__ void moe_gate_up_bucketed_f32(
    const uint8_t* __restrict__ w_gate_gpu,
    size_t gate_exp_stride,
    const uint8_t* __restrict__ w_up_gpu,
    size_t up_exp_stride,
    const int32_t* __restrict__ active_slots,
    const int32_t* __restrict__ bucket_offsets,
    const int32_t* __restrict__ bucket_assigns,
    const int32_t* __restrict__ d_n_active,
    const float* __restrict__ x,          // [nt, n_embd]
    float* __restrict__ hidden_buf,       // [nt, top_k, n_ff]
    int n_embd,
    int n_ff,
    int top_k,
    size_t rb_g,
    size_t rb_u,
    int qt_g,
    int qt_u,
    int max_m,
    float swiglu_limit
) {
    int b = (int)blockIdx.y;
    if (b >= *d_n_active) return;
    int start = bucket_offsets[b];
    int end = bucket_offsets[b + 1];
    int m = end - start;
    if (m <= 0 || m > max_m) return;

    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r = (int)blockIdx.x * 4 + warp;
    if (r >= n_ff) return;

    int slot = active_slots[b];
    const uint8_t* gr = w_gate_gpu + (size_t)slot * gate_exp_stride + (size_t)r * rb_g;
    const uint8_t* ur = w_up_gpu   + (size_t)slot * up_exp_stride   + (size_t)r * rb_u;

    if (m == 1) {
        int flat = bucket_assigns[start];
        const float* xt_base = x + (size_t)(flat / top_k) * (size_t)n_embd;
        float ag0 = 0.0f, au0 = 0.0f;
        if ((n_embd & 7) == 0) {
            for (int col8 = lane * 8; col8 < n_embd; col8 += 256) {
                float g8[8], u8[8];
                unpack_quant_8_f32(qt_g, gr, col8, n_embd, g8);
                unpack_quant_8_f32(qt_u, ur, col8, n_embd, u8);
                const float* xt = xt_base + (size_t)col8;
                float4 x0 = *(const float4*)xt;
                float4 x1 = *(const float4*)(xt + 4);
                ag0 = fmaf(g8[0], x0.x, ag0); au0 = fmaf(u8[0], x0.x, au0);
                ag0 = fmaf(g8[1], x0.y, ag0); au0 = fmaf(u8[1], x0.y, au0);
                ag0 = fmaf(g8[2], x0.z, ag0); au0 = fmaf(u8[2], x0.z, au0);
                ag0 = fmaf(g8[3], x0.w, ag0); au0 = fmaf(u8[3], x0.w, au0);
                ag0 = fmaf(g8[4], x1.x, ag0); au0 = fmaf(u8[4], x1.x, au0);
                ag0 = fmaf(g8[5], x1.y, ag0); au0 = fmaf(u8[5], x1.y, au0);
                ag0 = fmaf(g8[6], x1.z, ag0); au0 = fmaf(u8[6], x1.z, au0);
                ag0 = fmaf(g8[7], x1.w, ag0); au0 = fmaf(u8[7], x1.w, au0);
            }
        } else {
            for (int col8 = lane * 8; col8 < n_embd; col8 += 256) {
                float g8[8], u8[8];
                unpack_quant_8_f32(qt_g, gr, col8, n_embd, g8);
                unpack_quant_8_f32(qt_u, ur, col8, n_embd, u8);
                const float* xt = xt_base + (size_t)col8;
                int rem = n_embd - col8;
                for (int j = 0; j < 8 && j < rem; ++j) {
                    float xv = xt[j];
                    ag0 = fmaf(g8[j], xv, ag0);
                    au0 = fmaf(u8[j], xv, au0);
                }
            }
        }
        float gs = warp_reduce_sum(ag0);
        float us = warp_reduce_sum(au0);
        if (lane == 0) {
            hidden_buf[(size_t)flat * (size_t)n_ff + (size_t)r] = swiglu_eval_f32(gs, us, swiglu_limit);
        }
        return;
    }
    if (m == 2 && (n_embd & 7) == 0) {
        int flat0 = bucket_assigns[start];
        int flat1 = bucket_assigns[start + 1];
        const float* x0_base = x + (size_t)(flat0 / top_k) * (size_t)n_embd;
        const float* x1_base = x + (size_t)(flat1 / top_k) * (size_t)n_embd;
        float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
        for (int col8 = lane * 8; col8 < n_embd; col8 += 256) {
            float g8[8], u8[8];
            unpack_shexp_8_f32(qt_g, gr, col8, n_embd, g8);
            unpack_shexp_8_f32(qt_u, ur, col8, n_embd, u8);
            const float* xt0 = x0_base + (size_t)col8;
            const float* xt1 = x1_base + (size_t)col8;
            float4 a0 = *(const float4*)xt0, a1 = *(const float4*)(xt0 + 4);
            float4 b0 = *(const float4*)xt1, b1 = *(const float4*)(xt1 + 4);
            ag0 = fmaf(g8[0], a0.x, ag0); ag1 = fmaf(g8[0], b0.x, ag1);
            au0 = fmaf(u8[0], a0.x, au0); au1 = fmaf(u8[0], b0.x, au1);
            ag0 = fmaf(g8[1], a0.y, ag0); ag1 = fmaf(g8[1], b0.y, ag1);
            au0 = fmaf(u8[1], a0.y, au0); au1 = fmaf(u8[1], b0.y, au1);
            ag0 = fmaf(g8[2], a0.z, ag0); ag1 = fmaf(g8[2], b0.z, ag1);
            au0 = fmaf(u8[2], a0.z, au0); au1 = fmaf(u8[2], b0.z, au1);
            ag0 = fmaf(g8[3], a0.w, ag0); ag1 = fmaf(g8[3], b0.w, ag1);
            au0 = fmaf(u8[3], a0.w, au0); au1 = fmaf(u8[3], b0.w, au1);
            ag0 = fmaf(g8[4], a1.x, ag0); ag1 = fmaf(g8[4], b1.x, ag1);
            au0 = fmaf(u8[4], a1.x, au0); au1 = fmaf(u8[4], b1.x, au1);
            ag0 = fmaf(g8[5], a1.y, ag0); ag1 = fmaf(g8[5], b1.y, ag1);
            au0 = fmaf(u8[5], a1.y, au0); au1 = fmaf(u8[5], b1.y, au1);
            ag0 = fmaf(g8[6], a1.z, ag0); ag1 = fmaf(g8[6], b1.z, ag1);
            au0 = fmaf(u8[6], a1.z, au0); au1 = fmaf(u8[6], b1.z, au1);
            ag0 = fmaf(g8[7], a1.w, ag0); ag1 = fmaf(g8[7], b1.w, ag1);
            au0 = fmaf(u8[7], a1.w, au0); au1 = fmaf(u8[7], b1.w, au1);
        }
        float gs0 = warp_reduce_sum(ag0), gs1 = warp_reduce_sum(ag1);
        float us0 = warp_reduce_sum(au0), us1 = warp_reduce_sum(au1);
        if (lane == 0) {
            hidden_buf[(size_t)flat0 * (size_t)n_ff + (size_t)r] = swiglu_eval_f32(gs0, us0, swiglu_limit);
            hidden_buf[(size_t)flat1 * (size_t)n_ff + (size_t)r] = swiglu_eval_f32(gs1, us1, swiglu_limit);
        }
        return;
    }

    for (int cs = start; cs < end; cs += 8) {
        int mc = min(8, end - cs);
        int toks[8];
        int flats[8];
        float ag[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float au[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            if (mi < mc) {
                int flat = bucket_assigns[cs + mi];
                flats[mi] = flat;
                toks[mi] = flat / top_k;
            }
        }
        for (int col8 = lane * 8; col8 < n_embd; col8 += 256) {
            float g8[8], u8[8];
            unpack_shexp_8_f32(qt_g, gr, col8, n_embd, g8);
            unpack_shexp_8_f32(qt_u, ur, col8, n_embd, u8);
            #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                if (mi < mc) {
                    const float* xt = x + (size_t)toks[mi] * (size_t)n_embd + (size_t)col8;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float xv = xt[j];
                        ag[mi] = fmaf(g8[j], xv, ag[mi]);
                        au[mi] = fmaf(u8[j], xv, au[mi]);
                    }
                }
            }
        }
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            if (mi < mc) {
                float gs = warp_reduce_sum(ag[mi]);
                float us = warp_reduce_sum(au[mi]);
                if (lane == 0) {
                    hidden_buf[(size_t)flats[mi] * (size_t)n_ff + (size_t)r] = swiglu_eval_f32(gs, us, swiglu_limit);
                }
            }
        }
    }
}

// Specialized MoE gate_up inner core (2 rows/warp = 8 rows/block, single-pass up to `MC_CHUNK` tokens).
template <int QT, bool USE_LDS_LUT = true, int MC_CHUNK = 6>
__device__ __forceinline__ void moe_gate_up_bucketed_core(
    const uint8_t* __restrict__ g_exp,
    const uint8_t* __restrict__ u_exp,
    const int32_t* __restrict__ bucket_assigns,
    int start,
    int end,
    int m,
    const float* __restrict__ x,
    float* __restrict__ hidden_buf,
    int n_embd,
    int n_ff,
    int top_k,
    size_t rb_g,
    size_t rb_u,
    float swiglu_limit
) {
    int tid = (int)threadIdx.x;
    const void* sh_lut = nullptr;
    if constexpr (USE_LDS_LUT && (QT == QT_IQ3_S || QT == QT_IQ3_XXS || QT == QT_IQ2_S || QT == QT_IQ2_XXS)) {
        __shared__ LutBuf<QT> sh_lut_stor;
        sh_lut = sh_lut_stor.init(tid);
        barrier_lds();
    }

    int warp = tid >> 5;
    int lane = tid & 31;
    int r0 = (int)blockIdx.x * 8 + warp * 2;
    if (r0 >= n_ff) return;

    bool has_r1 = (r0 + 1) < n_ff;
    const uint8_t* g_row0 = g_exp + (size_t)r0 * rb_g;
    const uint8_t* u_row0 = u_exp + (size_t)r0 * rb_u;
    const uint8_t* g_row1 = has_r1 ? (g_row0 + rb_g) : g_row0;
    const uint8_t* u_row1 = has_r1 ? (u_row0 + rb_u) : u_row0;
    bool tk_pow2 = (top_k > 0) && ((top_k & (top_k - 1)) == 0);
    int tk_shift = tk_pow2 ? (__ffs(top_k) - 1) : 0;

    int in_b = lane * 8;
    if (m == 1) {
        int flat = bucket_assigns[start];
        int tok = tk_pow2 ? (int)((uint32_t)flat >> tk_shift) : (flat / top_k);
        const float* xt_base = x + (size_t)tok * (size_t)n_embd;
        float ag[2] = {0.0f, 0.0f};
        float au[2] = {0.0f, 0.0f};
        for (int b_col = 0; b_col < n_embd; b_col += 256) {
            int col8 = b_col + in_b;
            if (col8 < n_embd) {
                const float* xt = xt_base + (size_t)col8;
                float4 x0 = *(const float4*)xt;
                float4 x1 = *(const float4*)(xt + 4);
                float g8[8], u8[8];
                unpack_quant_8_ct<QT>(g_row0, col8, g8, sh_lut);
                unpack_quant_8_ct<QT>(u_row0, col8, u8, sh_lut);
                ag[0] = fmaf(g8[0], x0.x, ag[0]); au[0] = fmaf(u8[0], x0.x, au[0]);
                ag[0] = fmaf(g8[1], x0.y, ag[0]); au[0] = fmaf(u8[1], x0.y, au[0]);
                ag[0] = fmaf(g8[2], x0.z, ag[0]); au[0] = fmaf(u8[2], x0.z, au[0]);
                ag[0] = fmaf(g8[3], x0.w, ag[0]); au[0] = fmaf(u8[3], x0.w, au[0]);
                ag[0] = fmaf(g8[4], x1.x, ag[0]); au[0] = fmaf(u8[4], x1.x, au[0]);
                ag[0] = fmaf(g8[5], x1.y, ag[0]); au[0] = fmaf(u8[5], x1.y, au[0]);
                ag[0] = fmaf(g8[6], x1.z, ag[0]); au[0] = fmaf(u8[6], x1.z, au[0]);
                ag[0] = fmaf(g8[7], x1.w, ag[0]); au[0] = fmaf(u8[7], x1.w, au[0]);
                if (has_r1) {
                    unpack_quant_8_ct<QT>(g_row1, col8, g8, sh_lut);
                    unpack_quant_8_ct<QT>(u_row1, col8, u8, sh_lut);
                    ag[1] = fmaf(g8[0], x0.x, ag[1]); au[1] = fmaf(u8[0], x0.x, au[1]);
                    ag[1] = fmaf(g8[1], x0.y, ag[1]); au[1] = fmaf(u8[1], x0.y, au[1]);
                    ag[1] = fmaf(g8[2], x0.z, ag[1]); au[1] = fmaf(u8[2], x0.z, au[1]);
                    ag[1] = fmaf(g8[3], x0.w, ag[1]); au[1] = fmaf(u8[3], x0.w, au[1]);
                    ag[1] = fmaf(g8[4], x1.x, ag[1]); au[1] = fmaf(u8[4], x1.x, au[1]);
                    ag[1] = fmaf(g8[5], x1.y, ag[1]); au[1] = fmaf(u8[5], x1.y, au[1]);
                    ag[1] = fmaf(g8[6], x1.z, ag[1]); au[1] = fmaf(u8[6], x1.z, au[1]);
                    ag[1] = fmaf(g8[7], x1.w, ag[1]); au[1] = fmaf(u8[7], x1.w, au[1]);
                }
            }
        }
        #pragma unroll
        for (int dr = 0; dr < 2; ++dr) {
            int r = r0 + dr;
            if (r < n_ff) {
                float gs = warp_reduce_sum(ag[dr]);
                float us = warp_reduce_sum(au[dr]);
                if (lane == 0) hidden_buf[(size_t)flat * (size_t)n_ff + (size_t)r] = swiglu_eval_f32(gs, us, swiglu_limit);
            }
        }
        return;
    }
    if (m == 2) {
        int flat0 = bucket_assigns[start], flat1 = bucket_assigns[start + 1];
        int tok0 = tk_pow2 ? (int)((uint32_t)flat0 >> tk_shift) : (flat0 / top_k);
        int tok1 = tk_pow2 ? (int)((uint32_t)flat1 >> tk_shift) : (flat1 / top_k);
        const float* x0_base = x + (size_t)tok0 * (size_t)n_embd;
        const float* x1_base = x + (size_t)tok1 * (size_t)n_embd;
        float ag0[2] = {0.0f, 0.0f};
        float ag1[2] = {0.0f, 0.0f};
        float au0[2] = {0.0f, 0.0f};
        float au1[2] = {0.0f, 0.0f};
        for (int b_col = 0; b_col < n_embd; b_col += 256) {
            int col8 = b_col + in_b;
            if (col8 < n_embd) {
                const float* xt0 = x0_base + (size_t)col8;
                const float* xt1 = x1_base + (size_t)col8;
                float4 a0 = *(const float4*)xt0, a1 = *(const float4*)(xt0 + 4);
                float4 b0 = *(const float4*)xt1, b1 = *(const float4*)(xt1 + 4);
                float g8[8], u8[8];
                unpack_quant_8_ct<QT>(g_row0, col8, g8, sh_lut);
                unpack_quant_8_ct<QT>(u_row0, col8, u8, sh_lut);
                ag0[0] = fmaf(g8[0], a0.x, ag0[0]); ag1[0] = fmaf(g8[0], b0.x, ag1[0]);
                au0[0] = fmaf(u8[0], a0.x, au0[0]); au1[0] = fmaf(u8[0], b0.x, au1[0]);
                ag0[0] = fmaf(g8[1], a0.y, ag0[0]); ag1[0] = fmaf(g8[1], b0.y, ag1[0]);
                au0[0] = fmaf(u8[1], a0.y, au0[0]); au1[0] = fmaf(u8[1], b0.y, au1[0]);
                ag0[0] = fmaf(g8[2], a0.z, ag0[0]); ag1[0] = fmaf(g8[2], b0.z, ag1[0]);
                au0[0] = fmaf(u8[2], a0.z, au0[0]); au1[0] = fmaf(u8[2], b0.z, au1[0]);
                ag0[0] = fmaf(g8[3], a0.w, ag0[0]); ag1[0] = fmaf(g8[3], b0.w, ag1[0]);
                au0[0] = fmaf(u8[3], a0.w, au0[0]); au1[0] = fmaf(u8[3], b0.w, au1[0]);
                ag0[0] = fmaf(g8[4], a1.x, ag0[0]); ag1[0] = fmaf(g8[4], b1.x, ag1[0]);
                au0[0] = fmaf(u8[4], a1.x, au0[0]); au1[0] = fmaf(u8[4], b1.x, au1[0]);
                ag0[0] = fmaf(g8[5], a1.y, ag0[0]); ag1[0] = fmaf(g8[5], b1.y, ag1[0]);
                au0[0] = fmaf(u8[5], a1.y, au0[0]); au1[0] = fmaf(u8[5], b1.y, au1[0]);
                ag0[0] = fmaf(g8[6], a1.z, ag0[0]); ag1[0] = fmaf(g8[6], b1.z, ag1[0]);
                au0[0] = fmaf(u8[6], a1.z, au0[0]); au1[0] = fmaf(u8[6], b1.z, au1[0]);
                ag0[0] = fmaf(g8[7], a1.w, ag0[0]); ag1[0] = fmaf(g8[7], b1.w, ag1[0]);
                au0[0] = fmaf(u8[7], a1.w, au0[0]); au1[0] = fmaf(u8[7], b1.w, au1[0]);
                if (has_r1) {
                    unpack_quant_8_ct<QT>(g_row1, col8, g8, sh_lut);
                    unpack_quant_8_ct<QT>(u_row1, col8, u8, sh_lut);
                    ag0[1] = fmaf(g8[0], a0.x, ag0[1]); ag1[1] = fmaf(g8[0], b0.x, ag1[1]);
                    au0[1] = fmaf(u8[0], a0.x, au0[1]); au1[1] = fmaf(u8[0], b0.x, au1[1]);
                    ag0[1] = fmaf(g8[1], a0.y, ag0[1]); ag1[1] = fmaf(g8[1], b0.y, ag1[1]);
                    au0[1] = fmaf(u8[1], a0.y, au0[1]); au1[1] = fmaf(u8[1], b0.y, au1[1]);
                    ag0[1] = fmaf(g8[2], a0.z, ag0[1]); ag1[1] = fmaf(g8[2], b0.z, ag1[1]);
                    au0[1] = fmaf(u8[2], a0.z, au0[1]); au1[1] = fmaf(u8[2], b0.z, au1[1]);
                    ag0[1] = fmaf(g8[3], a0.w, ag0[1]); ag1[1] = fmaf(g8[3], b0.w, ag1[1]);
                    au0[1] = fmaf(u8[3], a0.w, au0[1]); au1[1] = fmaf(u8[3], b0.w, au1[1]);
                    ag0[1] = fmaf(g8[4], a1.x, ag0[1]); ag1[1] = fmaf(g8[4], b1.x, ag1[1]);
                    au0[1] = fmaf(u8[4], a1.x, au0[1]); au1[1] = fmaf(u8[4], b1.x, au1[1]);
                    ag0[1] = fmaf(g8[5], a1.y, ag0[1]); ag1[1] = fmaf(g8[5], b1.y, ag1[1]);
                    au0[1] = fmaf(u8[5], a1.y, au0[1]); au1[1] = fmaf(u8[5], b1.y, au1[1]);
                    ag0[1] = fmaf(g8[6], a1.z, ag0[1]); ag1[1] = fmaf(g8[6], b1.z, ag1[1]);
                    au0[1] = fmaf(u8[6], a1.z, au0[1]); au1[1] = fmaf(u8[6], b1.z, au1[1]);
                    ag0[1] = fmaf(g8[7], a1.w, ag0[1]); ag1[1] = fmaf(g8[7], b1.w, ag1[1]);
                    au0[1] = fmaf(u8[7], a1.w, au0[1]); au1[1] = fmaf(u8[7], b1.w, au1[1]);
                }
            }
        }
        #pragma unroll
        for (int dr = 0; dr < 2; ++dr) {
            int r = r0 + dr;
            if (r < n_ff) {
                float gs0 = warp_reduce_sum(ag0[dr]), gs1 = warp_reduce_sum(ag1[dr]);
                float us0 = warp_reduce_sum(au0[dr]), us1 = warp_reduce_sum(au1[dr]);
                if (lane == 0) {
                    hidden_buf[(size_t)flat0 * (size_t)n_ff + (size_t)r] = swiglu_eval_f32(gs0, us0, swiglu_limit);
                    hidden_buf[(size_t)flat1 * (size_t)n_ff + (size_t)r] = swiglu_eval_f32(gs1, us1, swiglu_limit);
                }
            }
        }
        return;
    }

    for (int cs = start; cs < end; cs += MC_CHUNK) {
        int mc = min(MC_CHUNK, end - cs);
        int toks[MC_CHUNK];
        float ag[2][MC_CHUNK];
        float au[2][MC_CHUNK];
        #pragma unroll
        for (int dr = 0; dr < 2; ++dr) {
            #pragma unroll
            for (int mi = 0; mi < MC_CHUNK; ++mi) {
                ag[dr][mi] = 0.0f;
                au[dr][mi] = 0.0f;
            }
        }
        #pragma unroll
        for (int mi = 0; mi < MC_CHUNK; ++mi) {
            if (mi < mc) {
                int flat = bucket_assigns[cs + mi];
                toks[mi] = tk_pow2 ? (int)((uint32_t)flat >> tk_shift) : (flat / top_k);
            }
        }
        for (int b_col = 0; b_col < n_embd; b_col += 256) {
            int col8 = b_col + in_b;
            if (col8 < n_embd) {
                float g0[8], u0[8], g1[8], u1[8];
                unpack_quant_8_ct<QT>(g_row0, col8, g0, sh_lut);
                unpack_quant_8_ct<QT>(u_row0, col8, u0, sh_lut);
                if (has_r1) {
                    unpack_quant_8_ct<QT>(g_row1, col8, g1, sh_lut);
                    unpack_quant_8_ct<QT>(u_row1, col8, u1, sh_lut);
                }
                #pragma unroll
                for (int mi = 0; mi < MC_CHUNK; ++mi) {
                    if (mi < mc) {
                        const float* xt = x + (size_t)toks[mi] * (size_t)n_embd + (size_t)col8;
                        float4 x0 = *(const float4*)xt;
                        float4 x1 = *(const float4*)(xt + 4);
                        ag[0][mi] = fmaf(g0[0], x0.x, ag[0][mi]); au[0][mi] = fmaf(u0[0], x0.x, au[0][mi]);
                        ag[0][mi] = fmaf(g0[1], x0.y, ag[0][mi]); au[0][mi] = fmaf(u0[1], x0.y, au[0][mi]);
                        ag[0][mi] = fmaf(g0[2], x0.z, ag[0][mi]); au[0][mi] = fmaf(u0[2], x0.z, au[0][mi]);
                        ag[0][mi] = fmaf(g0[3], x0.w, ag[0][mi]); au[0][mi] = fmaf(u0[3], x0.w, au[0][mi]);
                        ag[0][mi] = fmaf(g0[4], x1.x, ag[0][mi]); au[0][mi] = fmaf(u0[4], x1.x, au[0][mi]);
                        ag[0][mi] = fmaf(g0[5], x1.y, ag[0][mi]); au[0][mi] = fmaf(u0[5], x1.y, au[0][mi]);
                        ag[0][mi] = fmaf(g0[6], x1.z, ag[0][mi]); au[0][mi] = fmaf(u0[6], x1.z, au[0][mi]);
                        ag[0][mi] = fmaf(g0[7], x1.w, ag[0][mi]); au[0][mi] = fmaf(u0[7], x1.w, au[0][mi]);
                        if (has_r1) {
                            ag[1][mi] = fmaf(g1[0], x0.x, ag[1][mi]); au[1][mi] = fmaf(u1[0], x0.x, au[1][mi]);
                            ag[1][mi] = fmaf(g1[1], x0.y, ag[1][mi]); au[1][mi] = fmaf(u1[1], x0.y, au[1][mi]);
                            ag[1][mi] = fmaf(g1[2], x0.z, ag[1][mi]); au[1][mi] = fmaf(u1[2], x0.z, au[1][mi]);
                            ag[1][mi] = fmaf(g1[3], x0.w, ag[1][mi]); au[1][mi] = fmaf(u1[3], x0.w, au[1][mi]);
                            ag[1][mi] = fmaf(g1[4], x1.x, ag[1][mi]); au[1][mi] = fmaf(u1[4], x1.x, au[1][mi]);
                            ag[1][mi] = fmaf(g1[5], x1.y, ag[1][mi]); au[1][mi] = fmaf(u1[5], x1.y, au[1][mi]);
                            ag[1][mi] = fmaf(g1[6], x1.z, ag[1][mi]); au[1][mi] = fmaf(u1[6], x1.z, au[1][mi]);
                            ag[1][mi] = fmaf(g1[7], x1.w, ag[1][mi]); au[1][mi] = fmaf(u1[7], x1.w, au[1][mi]);
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (int dr = 0; dr < 2; ++dr) {
            int r = r0 + dr;
            if (r < n_ff) {
                #pragma unroll
                for (int mi = 0; mi < MC_CHUNK; ++mi) {
                    if (mi < mc) {
                        float gs = warp_reduce_sum(ag[dr][mi]);
                        float us = warp_reduce_sum(au[dr][mi]);
                        if (lane == 0) {
                            int flat = bucket_assigns[cs + mi];
                            hidden_buf[(size_t)flat * (size_t)n_ff + (size_t)r] = swiglu_eval_f32(gs, us, swiglu_limit);
                        }
                    }
                }
            }
        }
    }
}

// Specialized MoE gate_up with 2-rows/warp (`8` rows/block) + optional cooperative __shared__ LUT preload (`n_embd % 8 == 0`, `qt_g == qt_u == QT`).
template <int QT, bool USE_LDS_LUT = true, int MC_CHUNK = 6>
__device__ __forceinline__ void moe_gate_up_bucketed_q_impl(
    const uint8_t* __restrict__ w_gate_gpu,
    size_t gate_exp_stride,
    const uint8_t* __restrict__ w_up_gpu,
    size_t up_exp_stride,
    const int32_t* __restrict__ active_slots,
    const int32_t* __restrict__ bucket_offsets,
    const int32_t* __restrict__ bucket_assigns,
    const int32_t* __restrict__ d_n_active,
    const float* __restrict__ x,
    float* __restrict__ hidden_buf,
    int n_embd,
    int n_ff,
    int top_k,
    size_t rb_g,
    size_t rb_u,
    int max_m,
    float swiglu_limit
) {
    int b = (int)blockIdx.y;
    if (b >= *d_n_active) return;
    int start = bucket_offsets[b];
    int end = bucket_offsets[b + 1];
    int m = end - start;
    if (m <= 0 || m > max_m) return;

    int slot = active_slots[b];
    const uint8_t* g_exp = w_gate_gpu + (size_t)slot * gate_exp_stride;
    const uint8_t* u_exp = w_up_gpu   + (size_t)slot * up_exp_stride;
    moe_gate_up_bucketed_core<QT, USE_LDS_LUT, MC_CHUNK>(
        g_exp, u_exp, bucket_assigns, start, end, m, x, hidden_buf,
        n_embd, n_ff, top_k, rb_g, rb_u, swiglu_limit);
}

#define DEFINE_MOE_GU_BKT(SUFFIX, QT_ENUM) \
extern "C" __global__ void __launch_bounds__(128, 6) moe_gate_up_bkt_##SUFFIX( \
    const uint8_t* __restrict__ wg, size_t gs, const uint8_t* __restrict__ wu, size_t us, \
    const int32_t* __restrict__ as, const int32_t* __restrict__ bo, const int32_t* __restrict__ ba, \
    const int32_t* __restrict__ dna, const float* __restrict__ x, float* __restrict__ hb, \
    int n_embd, int n_ff, int top_k, size_t rbg, size_t rbu, int max_m, float swiglu_limit \
) { \
    moe_gate_up_bucketed_q_impl<QT_ENUM, (QT_ENUM != QT_IQ2_XXS && QT_ENUM != QT_IQ2_S), ((QT_ENUM == QT_MXFP4 || QT_ENUM == QT_IQ2_XXS || QT_ENUM == QT_IQ2_S) ? 6 : 4)>(wg, gs, wu, us, as, bo, ba, dna, x, hb, n_embd, n_ff, top_k, rbg, rbu, max_m, swiglu_limit); \
}

DEFINE_MOE_GU_BKT(iq3s, QT_IQ3_S)
DEFINE_MOE_GU_BKT(iq3xxs, QT_IQ3_XXS)
DEFINE_MOE_GU_BKT(iq2s, QT_IQ2_S)
DEFINE_MOE_GU_BKT(iq2xxs, QT_IQ2_XXS)
DEFINE_MOE_GU_BKT(q2_0, QT_Q2_0)
DEFINE_MOE_GU_BKT(iq4xs, QT_IQ4_XS)
DEFINE_MOE_GU_BKT(iq2xs, QT_IQ2_XS)
DEFINE_MOE_GU_BKT(mxfp4, QT_MXFP4)
DEFINE_MOE_GU_BKT(q4k, QT_Q4_K)
DEFINE_MOE_GU_BKT(q5k, QT_Q5_K)
DEFINE_MOE_GU_BKT(q6k, QT_Q6_K)
#undef DEFINE_MOE_GU_BKT

// Unified single-launch multi-bank resident MoE gate_up (`bank = slot_enc >> 24`: 0=Bank B, 1=Bank A MXFP4, 2=Lent Bank B).
template <int QT_B, bool USE_LDS_LUT = true, int MC_CHUNK = 10>
__device__ __forceinline__ void moe_gate_up_bucketed_mb_q_impl(
    const uint8_t* __restrict__ wg_b, size_t gs_b,
    const uint8_t* __restrict__ wu_b, size_t us_b,
    size_t rbg_b, size_t rbu_b,
    const uint8_t* __restrict__ wg_hot, size_t gs_hot,
    const uint8_t* __restrict__ wu_hot, size_t us_hot,
    size_t rbg_hot, size_t rbu_hot,
    const uint8_t* __restrict__ wg_lent,
    const uint8_t* __restrict__ wu_lent,
    const int32_t* __restrict__ active_slots,
    const int32_t* __restrict__ bucket_offsets,
    const int32_t* __restrict__ bucket_assigns,
    const int32_t* __restrict__ d_n_active,
    const float* __restrict__ x,
    float* __restrict__ hidden_buf,
    int n_embd, int n_ff, int top_k, int max_m, float swiglu_limit
) {
    int b = (int)blockIdx.y;
    if (b >= *d_n_active) return;
    int start = bucket_offsets[b];
    int end = bucket_offsets[b + 1];
    int m = end - start;
    if (m <= 0 || m > max_m) return;

    int slot_enc = active_slots[b];
    int bank = slot_enc >> 24;
    int slot = slot_enc & 0x00FFFFFF;

    if constexpr (QT_B == QT_MXFP4) {
        const uint8_t* g_exp;
        const uint8_t* u_exp;
        size_t rbg, rbu;
        if (bank == 1) {
            g_exp = wg_hot + (size_t)slot * gs_hot;
            u_exp = wu_hot + (size_t)slot * us_hot;
            rbg = rbg_hot;
            rbu = rbu_hot;
        } else if (bank == 2) {
            g_exp = wg_lent + (size_t)slot * gs_b;
            u_exp = wu_lent + (size_t)slot * us_b;
            rbg = rbg_b;
            rbu = rbu_b;
        } else {
            g_exp = wg_b + (size_t)slot * gs_b;
            u_exp = wu_b + (size_t)slot * us_b;
            rbg = rbg_b;
            rbu = rbu_b;
        }
        moe_gate_up_bucketed_core<QT_MXFP4, false, MC_CHUNK>(
            g_exp, u_exp, bucket_assigns, start, end, m, x, hidden_buf,
            n_embd, n_ff, top_k, rbg, rbu, swiglu_limit);
    } else if (bank == 1) {
        const uint8_t* g_exp = wg_hot + (size_t)slot * gs_hot;
        const uint8_t* u_exp = wu_hot + (size_t)slot * us_hot;
        moe_gate_up_bucketed_core<QT_MXFP4, false, MC_CHUNK>(
            g_exp, u_exp, bucket_assigns, start, end, m, x, hidden_buf,
            n_embd, n_ff, top_k, rbg_hot, rbu_hot, swiglu_limit);
    } else {
        const uint8_t* g_base = (bank == 2) ? wg_lent : wg_b;
        const uint8_t* u_base = (bank == 2) ? wu_lent : wu_b;
        const uint8_t* g_exp = g_base + (size_t)slot * gs_b;
        const uint8_t* u_exp = u_base + (size_t)slot * us_b;
        moe_gate_up_bucketed_core<QT_B, USE_LDS_LUT, MC_CHUNK>(
            g_exp, u_exp, bucket_assigns, start, end, m, x, hidden_buf,
            n_embd, n_ff, top_k, rbg_b, rbu_b, swiglu_limit);
    }
}

#define DEFINE_MOE_GU_BKT_MB(SUFFIX, QT_ENUM, MC_CH) \
extern "C" __global__ void __launch_bounds__(128, 6) moe_gate_up_bkt_mb_##SUFFIX( \
    const uint8_t* __restrict__ wg_b, size_t gs_b, const uint8_t* __restrict__ wu_b, size_t us_b, size_t rbg_b, size_t rbu_b, \
    const uint8_t* __restrict__ wg_h, size_t gs_h, const uint8_t* __restrict__ wu_h, size_t us_h, size_t rbg_h, size_t rbu_h, \
    const uint8_t* __restrict__ wg_l, const uint8_t* __restrict__ wu_l, \
    const int32_t* __restrict__ as, const int32_t* __restrict__ bo, const int32_t* __restrict__ ba, \
    const int32_t* __restrict__ dna, const float* __restrict__ x, float* __restrict__ hb, \
    int n_embd, int n_ff, int top_k, int max_m, float swiglu_limit \
) { \
    moe_gate_up_bucketed_mb_q_impl<QT_ENUM, (QT_ENUM != QT_IQ2_XXS && QT_ENUM != QT_IQ2_S), MC_CH>( \
        wg_b, gs_b, wu_b, us_b, rbg_b, rbu_b, wg_h, gs_h, wu_h, us_h, rbg_h, rbu_h, wg_l, wu_l, \
        as, bo, ba, dna, x, hb, n_embd, n_ff, top_k, max_m, swiglu_limit); \
}

DEFINE_MOE_GU_BKT_MB(mxfp4, QT_MXFP4, 6)
DEFINE_MOE_GU_BKT_MB(iq2xxs, QT_IQ2_XXS, 6)
DEFINE_MOE_GU_BKT_MB(iq2s, QT_IQ2_S, 6)
DEFINE_MOE_GU_BKT_MB(iq3s, QT_IQ3_S, 4)
#undef DEFINE_MOE_GU_BKT_MB

#define DEFINE_MOE_GU_BKT_MB10(SUFFIX, QT_ENUM, MC_CH) \
extern "C" __global__ void __launch_bounds__(128, 4) moe_gate_up_bkt_mb10_##SUFFIX( \
    const uint8_t* __restrict__ wg_b, size_t gs_b, const uint8_t* __restrict__ wu_b, size_t us_b, size_t rbg_b, size_t rbu_b, \
    const uint8_t* __restrict__ wg_h, size_t gs_h, const uint8_t* __restrict__ wu_h, size_t us_h, size_t rbg_h, size_t rbu_h, \
    const uint8_t* __restrict__ wg_l, const uint8_t* __restrict__ wu_l, \
    const int32_t* __restrict__ as, const int32_t* __restrict__ bo, const int32_t* __restrict__ ba, \
    const int32_t* __restrict__ dna, const float* __restrict__ x, float* __restrict__ hb, \
    int n_embd, int n_ff, int top_k, int max_m, float swiglu_limit \
) { \
    moe_gate_up_bucketed_mb_q_impl<QT_ENUM, (QT_ENUM != QT_IQ2_XXS && QT_ENUM != QT_IQ2_S), MC_CH>( \
        wg_b, gs_b, wu_b, us_b, rbg_b, rbu_b, wg_h, gs_h, wu_h, us_h, rbg_h, rbu_h, wg_l, wu_l, \
        as, bo, ba, dna, x, hb, n_embd, n_ff, top_k, max_m, swiglu_limit); \
}

DEFINE_MOE_GU_BKT_MB10(mxfp4, QT_MXFP4, 10)
DEFINE_MOE_GU_BKT_MB10(iq2xxs, QT_IQ2_XXS, 10)
DEFINE_MOE_GU_BKT_MB10(iq2s, QT_IQ2_S, 10)
DEFINE_MOE_GU_BKT_MB10(iq3s, QT_IQ3_S, 8)
#undef DEFINE_MOE_GU_BKT_MB10

// RDNA4 gfx1201 Wave32 WMMA MoE gate_up + silu for hot prefill buckets with `m >= min_m`.
// Launch: grid = (ceil(n_ff / 32), max_buckets, 1), block = 128 (`BM=32, BN=32, BK=32`).
extern "C" __global__ void moe_wmma_gate_up_bucketed_gfx12(
    const uint8_t* __restrict__ w_gate_gpu,
    size_t gate_exp_stride,
    const uint8_t* __restrict__ w_up_gpu,
    size_t up_exp_stride,
    const int32_t* __restrict__ active_slots,
    const int32_t* __restrict__ bucket_offsets,
    const int32_t* __restrict__ bucket_assigns,
    const int32_t* __restrict__ d_n_active,
    const float* __restrict__ x,          // [nt, n_embd]
    float* __restrict__ hidden_buf,       // [nt, top_k, n_ff]
    int n_embd,
    int n_ff,
    int top_k,
    size_t rb_g,
    size_t rb_u,
    int qt_g,
    int qt_u,
    int min_m,
    float swiglu_limit
) {
    int b = (int)blockIdx.y;
    if (b >= *d_n_active) return;
    int start = bucket_offsets[b];
    int end = bucket_offsets[b + 1];
    int m = end - start;
    int c0 = (int)blockIdx.z * 32;
    if (m < min_m || c0 >= m) return;

    __shared__ __bf16 sh_g[32][36];
    __shared__ __bf16 sh_u[32][36];
    __shared__ __bf16 sh_x[32][36];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int r_in = tid >> 2;
    int sub8 = tid & 3;
    int row_global = (int)blockIdx.x * 32 + r_in;

    int slot = active_slots[b];
    const uint8_t* gr = (row_global < n_ff) ? (w_gate_gpu + (size_t)slot * gate_exp_stride + (size_t)row_global * rb_g) : nullptr;
    const uint8_t* ur = (row_global < n_ff) ? (w_up_gpu   + (size_t)slot * up_exp_stride   + (size_t)row_global * rb_u) : nullptr;

    int m_base = (wid >> 1) * 16;
    int n_base = (wid & 1) * 16;
    int mn = lane & 15;
    int k_lane_off = (lane >> 4) * 8;
    __bf16 zero_bf = f32_to_bf16_rtne(0.0f);

    f32x8 acc_g = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    f32x8 acc_u = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const float* x_row = nullptr;
    if (c0 + r_in < m) {
        int tok = bucket_assigns[start + c0 + r_in] / top_k;
        x_row = x + (size_t)tok * (size_t)n_embd;
    }

    for (int k0 = 0; k0 < n_embd; k0 += 32) {
        int col = k0 + sub8 * 8;
        if (gr && col < n_embd) {
            __bf16 tmp8[8];
            unpack_quant_8_bf16(qt_g, gr, col, n_embd, tmp8);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh_g[r_in][sub8 * 8 + j] = tmp8[j];
            unpack_quant_8_bf16(qt_u, ur, col, n_embd, tmp8);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh_u[r_in][sub8 * 8 + j] = tmp8[j];
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                sh_g[r_in][sub8 * 8 + j] = zero_bf;
                sh_u[r_in][sub8 * 8 + j] = zero_bf;
            }
        }
        if (x_row && col < n_embd) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh_x[r_in][sub8 * 8 + j] = f32_to_bf16_rtne(x_row[col + j]);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh_x[r_in][sub8 * 8 + j] = zero_bf;
        }
        barrier_lds();

        if (c0 + n_base < m) {
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                bf16x8 g_frag, u_frag, x_frag;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    g_frag[i] = sh_g[m_base + mn][ks + k_lane_off + i];
                    u_frag[i] = sh_u[m_base + mn][ks + k_lane_off + i];
                    x_frag[i] = sh_x[n_base + mn][ks + k_lane_off + i];
                }
                acc_g = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(g_frag, x_frag, acc_g);
                acc_u = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(u_frag, x_frag, acc_u);
            }
        }
        barrier_lds();
    }

    int m_in = c0 + n_base + (lane & 15);
    if (m_in < m) {
        int flat = bucket_assigns[start + m_in];
        int row0 = (int)blockIdx.x * 32 + m_base + (lane >> 4) * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = row0 + i;
            if (r < n_ff) {
                hidden_buf[(size_t)flat * (size_t)n_ff + (size_t)r] = swiglu_eval_f32(acc_g[i], acc_u[i], swiglu_limit);
            }
        }
    }
}

// Specialized RDNA4 64x64 BF16/FP8/IU8 WMMA MoE gate_up + silu (`block = 256`, `n_embd % 32 == 0`).

template <int QT>
__device__ __forceinline__ int2_v unpack_4bit_8_i8_ct(const uint8_t* w_row, int k0, int sub8, float& out_scale) {
    uint32_t w0 = 0, w1 = 0;
    uint32_t shift = (sub8 >= 2) ? 4u : 0u;
    int off8 = (sub8 & 1) * 8;
    if constexpr (QT == QT_MXFP4) {
        int b = k0 >> 5;
        const uint8_t* blk = w_row + (size_t)b * 17u;
        if (sub8 == 0) out_scale = e8m0_to_fp32_half_dev(blk[0]);
        memcpy(&w0, blk + 1 + off8, 4);
        memcpy(&w1, blk + 5 + off8, 4);
        uint32_t q0 = (w0 >> shift) & 0x0f0f0f0fu;
        uint32_t q1 = (w1 >> shift) & 0x0f0f0f0fu;
        uint32_t lo = lut16_4nib_to_i8(q0, 0x03020100u, 0x0c080604u, 0xfdfeff00u, 0xf4f8fafcu);
        uint32_t hi = lut16_4nib_to_i8(q1, 0x03020100u, 0x0c080604u, 0xfdfeff00u, 0xf4f8fafcu);
        return {(int)lo, (int)hi};
    } else if constexpr (QT == QT_IQ4_NL) {
        int b = k0 >> 5;
        const uint8_t* blk = w_row + (size_t)b * 18u;
        if (sub8 == 0) out_scale = rd_f16(blk);
        memcpy(&w0, blk + 2 + off8, 4);
        memcpy(&w1, blk + 6 + off8, 4);
        uint32_t q0 = (w0 >> shift) & 0x0f0f0f0fu;
        uint32_t q1 = (w1 >> shift) & 0x0f0f0f0fu;
        uint32_t lo = lut16_4nib_to_i8(q0, 0xbfad9881u, 0xf6eaddcfu, 0x26190d01u, 0x71594535u);
        uint32_t hi = lut16_4nib_to_i8(q1, 0xbfad9881u, 0xf6eaddcfu, 0x26190d01u, 0x71594535u);
        return {(int)lo, (int)hi};
    } else {
        // QT_IQ4_XS
        int b = k0 >> 8;
        int ib = (k0 >> 5) & 7;
        const uint8_t* blk = w_row + (size_t)b * 136u;
        if (sub8 == 0) {
            float d = rd_f16(blk);
            uint16_t sh = rd_u16(blk + 2);
            const uint8_t* sl = blk + 4;
            int ls = (int)((sl[ib >> 1] >> (4 * (ib & 1))) & 0x0f) | (((int)((sh >> (2 * ib)) & 3)) << 4);
            out_scale = d * (float)(ls - 32);
        }
        memcpy(&w0, blk + 8 + ib * 16 + off8, 4);
        memcpy(&w1, blk + 12 + ib * 16 + off8, 4);
        uint32_t q0 = (w0 >> shift) & 0x0f0f0f0fu;
        uint32_t q1 = (w1 >> shift) & 0x0f0f0f0fu;
        uint32_t lo = lut16_4nib_to_i8(q0, 0xbfad9881u, 0xf6eaddcfu, 0x26190d01u, 0x71594535u);
        uint32_t hi = lut16_4nib_to_i8(q1, 0xbfad9881u, 0xf6eaddcfu, 0x26190d01u, 0x71594535u);
        return {(int)lo, (int)hi};
    }
}

#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
__device__ __forceinline__ int2_v unpack_mxfp4_8_e4m3(const uint8_t* w_row, int k0, int sub8, float& out_scale) {
    int b = k0 >> 5;
    const uint8_t* blk = w_row + (size_t)b * 17u;
    if (sub8 == 0) out_scale = e8m0_to_fp32_dev(blk[0]);
    uint32_t shift = (sub8 >= 2) ? 4u : 0u;
    int off8 = (sub8 & 1) * 8;
    uint32_t w0, w1;
    memcpy(&w0, blk + 1 + off8, 4);
    memcpy(&w1, blk + 5 + off8, 4);
    uint32_t lo = mxfp4_4nib_to_e4m3((w0 >> shift) & 0x0f0f0f0fu);
    uint32_t hi = mxfp4_4nib_to_e4m3((w1 >> shift) & 0x0f0f0f0fu);
    return {(int)lo, (int)hi};
}

__device__ __forceinline__ int2_v quant_act32_sub8_fp8(const float* xp, float wt, int sub8, float& out_scale) {
    float4 x0 = *(const float4*)xp;
    float4 x1 = *(const float4*)(xp + 4);
    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w))),
        fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)), fmaxf(fabsf(x1.z), fabsf(x1.w)))
    );
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    float inv = (amax > 1e-30f) ? (240.0f / amax) : 0.0f;
    if (sub8 == 0) out_scale = (amax > 1e-30f) ? ((amax * (1.0f / 240.0f)) * wt) : 0.0f;
    uint32_t lo = __builtin_amdgcn_cvt_pk_fp8_f32(x0.x * inv, x0.y * inv, 0u, false);
    lo = __builtin_amdgcn_cvt_pk_fp8_f32(x0.z * inv, x0.w * inv, lo, true);
    uint32_t hi = __builtin_amdgcn_cvt_pk_fp8_f32(x1.x * inv, x1.y * inv, 0u, false);
    hi = __builtin_amdgcn_cvt_pk_fp8_f32(x1.z * inv, x1.w * inv, hi, true);
    return {(int)lo, (int)hi};
}

template <int QT>
__device__ __forceinline__ int2_v unpack_quant_8_fp8_ct(const uint8_t* w_row, int k0, int sub8, float& out_scale) {
    float w8[8];
    unpack_quant_8_ct<QT>(w_row, k0 + sub8 * 8, w8, nullptr);
    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(w8[0]), fabsf(w8[1])), fmaxf(fabsf(w8[2]), fabsf(w8[3]))),
        fmaxf(fmaxf(fabsf(w8[4]), fabsf(w8[5])), fmaxf(fabsf(w8[6]), fabsf(w8[7])))
    );
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    float inv = (amax > 1e-30f) ? (240.0f / amax) : 0.0f;
    if (sub8 == 0) out_scale = (amax > 1e-30f) ? (amax * (1.0f / 240.0f)) : 0.0f;
    uint32_t lo = __builtin_amdgcn_cvt_pk_fp8_f32(w8[0] * inv, w8[1] * inv, 0u, false);
    lo = __builtin_amdgcn_cvt_pk_fp8_f32(w8[2] * inv, w8[3] * inv, lo, true);
    uint32_t hi = __builtin_amdgcn_cvt_pk_fp8_f32(w8[4] * inv, w8[5] * inv, 0u, false);
    hi = __builtin_amdgcn_cvt_pk_fp8_f32(w8[6] * inv, w8[7] * inv, hi, true);
    return {(int)lo, (int)hi};
}

// Native RDNA4 64x64 FP8 E4M3 WMMA MoE gate+up (`MXFP4`, `Q4_K`, `Q5_K`, `Q6_K`).
// Accumulates across both K=16 sub-tiles in a single FP32 WMMA register tile (11,264 B LDS, 2 barriers/K-step).
template <int QT>
__device__ __forceinline__ void moe_wmma_gate_up_fp8_impl(
    const uint8_t* __restrict__ w_gate_gpu,
    size_t gate_exp_stride,
    const uint8_t* __restrict__ w_up_gpu,
    size_t up_exp_stride,
    const int32_t* __restrict__ active_slots,
    const int32_t* __restrict__ bucket_offsets,
    const int32_t* __restrict__ bucket_assigns,
    const int32_t* __restrict__ d_n_active,
    const float* __restrict__ x,
    float* __restrict__ hidden_buf,
    int n_embd,
    int n_ff,
    int top_k,
    size_t rb_g,
    size_t rb_u,
    int min_m,
    float swiglu_limit
) {
    int b = (int)blockIdx.y;
    if (b >= *d_n_active) return;
    int start = bucket_offsets[b];
    int end = bucket_offsets[b + 1];
    int m = end - start;
    int c0 = (int)blockIdx.z * 128;
    if (m < min_m || c0 >= m) return;
    bool has_t1 = (c0 + 64 < m);

    __shared__ int2_v sh_g[64][5];
    __shared__ int2_v sh_u[64][5];
    __shared__ int2_v sh_x0[64][5];
    __shared__ int2_v sh_x1[64][5];
    __shared__ float sh_gs[64];
    __shared__ float sh_us[64];
    __shared__ float sh_xs0[64];
    __shared__ float sh_xs1[64];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int r_in = tid >> 2;
    int sub8 = tid & 3;
    int row_global = (int)blockIdx.x * 64 + r_in;

    int slot = active_slots[b];
    const uint8_t* gr = (row_global < n_ff) ? (w_gate_gpu + (size_t)slot * gate_exp_stride + (size_t)row_global * rb_g) : nullptr;
    const uint8_t* ur = (row_global < n_ff) ? (w_up_gpu   + (size_t)slot * up_exp_stride   + (size_t)row_global * rb_u) : nullptr;

    int m_base = (wid >> 1) * 16;
    int n_base = (wid & 1) * 32;
    int mn = lane & 15;
    int kh = lane >> 4;
    int row_local0 = m_base + kh * 8;
    int row0 = (int)blockIdx.x * 64 + row_local0;

    f32x8 acc_g[2][2];
    f32x8 acc_u[2][2];
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        acc_g[t][0] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        acc_g[t][1] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        acc_u[t][0] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        acc_u[t][1] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    const float* x_row0 = nullptr;
    if (c0 + r_in < m) {
        int tok = bucket_assigns[start + c0 + r_in] / top_k;
        x_row0 = x + (size_t)tok * (size_t)n_embd;
    }
    const float* x_row1 = nullptr;
    if (c0 + 64 + r_in < m) {
        int tok = bucket_assigns[start + c0 + 64 + r_in] / top_k;
        x_row1 = x + (size_t)tok * (size_t)n_embd;
    }
    if (!gr) {
        sh_g[r_in][sub8] = {0, 0};
        sh_u[r_in][sub8] = {0, 0};
        if (sub8 == 0) { sh_gs[r_in] = 0.0f; sh_us[r_in] = 0.0f; }
    }
    if (!x_row0) {
        sh_x0[r_in][sub8] = {0, 0};
        if (sub8 == 0) sh_xs0[r_in] = 0.0f;
    }
    if (has_t1 && !x_row1) {
        sh_x1[r_in][sub8] = {0, 0};
        if (sub8 == 0) sh_xs1[r_in] = 0.0f;
    }

    for (int k0 = 0; k0 < n_embd; k0 += 32) {
        int col = k0 + sub8 * 8;
        if (gr) {
            float gs_v = 0.0f, us_v = 0.0f;
            if constexpr (QT == QT_MXFP4) {
                sh_g[r_in][sub8] = unpack_mxfp4_8_e4m3(gr, k0, sub8, gs_v);
                sh_u[r_in][sub8] = unpack_mxfp4_8_e4m3(ur, k0, sub8, us_v);
            } else {
                sh_g[r_in][sub8] = unpack_quant_8_fp8_ct<QT>(gr, k0, sub8, gs_v);
                sh_u[r_in][sub8] = unpack_quant_8_fp8_ct<QT>(ur, k0, sub8, us_v);
            }
            if (sub8 == 0) { sh_gs[r_in] = gs_v; sh_us[r_in] = us_v; }
        }
        if (x_row0) {
            float xs_v = 0.0f;
            sh_x0[r_in][sub8] = quant_act32_sub8_fp8(x_row0 + col, 1.0f, sub8, xs_v);
            if (sub8 == 0) sh_xs0[r_in] = xs_v;
        }
        if (has_t1 && x_row1) {
            float xs_v = 0.0f;
            sh_x1[r_in][sub8] = quant_act32_sub8_fp8(x_row1 + col, 1.0f, sub8, xs_v);
            if (sub8 == 0) sh_xs1[r_in] = xs_v;
        }
        barrier_lds();

        int2_v g_f0 = sh_g[m_base + mn][kh];
        int2_v g_f1 = sh_g[m_base + mn][2 + kh];
        int2_v u_f0 = sh_u[m_base + mn][kh];
        int2_v u_f1 = sh_u[m_base + mn][2 + kh];
        float gs_r[8], us_r[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            gs_r[i] = sh_gs[row_local0 + i];
            us_r[i] = sh_us[row_local0 + i];
        }

        if (c0 + n_base < m) {
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                if (c0 + n_base + ns * 16 < m) {
                    int n_col = n_base + ns * 16 + mn;
                    int2_v x_f0 = sh_x0[n_col][kh];
                    int2_v x_f1 = sh_x0[n_col][2 + kh];
                    f32x8 dg = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    f32x8 du = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    dg = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(g_f0, x_f0, dg);
                    dg = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(g_f1, x_f1, dg);
                    du = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(u_f0, x_f0, du);
                    du = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(u_f1, x_f1, du);
                    float xs = sh_xs0[n_col];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc_g[0][ns][i] = fmaf(dg[i], gs_r[i] * xs, acc_g[0][ns][i]);
                        acc_u[0][ns][i] = fmaf(du[i], us_r[i] * xs, acc_u[0][ns][i]);
                    }
                }
            }
        }
        if (has_t1 && c0 + 64 + n_base < m) {
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                if (c0 + 64 + n_base + ns * 16 < m) {
                    int n_col = n_base + ns * 16 + mn;
                    int2_v x_f0 = sh_x1[n_col][kh];
                    int2_v x_f1 = sh_x1[n_col][2 + kh];
                    f32x8 dg = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    f32x8 du = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    dg = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(g_f0, x_f0, dg);
                    dg = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(g_f1, x_f1, dg);
                    du = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(u_f0, x_f0, du);
                    du = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(u_f1, x_f1, du);
                    float xs = sh_xs1[n_col];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc_g[1][ns][i] = fmaf(dg[i], gs_r[i] * xs, acc_g[1][ns][i]);
                        acc_u[1][ns][i] = fmaf(du[i], us_r[i] * xs, acc_u[1][ns][i]);
                    }
                }
            }
        }
        barrier_lds();
    }

    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        int tc0 = c0 + t * 64;
        if (tc0 >= m) break;
        #pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            int col_t = tc0 + n_base + ns * 16 + mn;
            if (col_t < m) {
                int flat = bucket_assigns[start + col_t];
                float* h_out = hidden_buf + (size_t)flat * (size_t)n_ff;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int r = row0 + i;
                    if (r < n_ff) {
                        float g = acc_g[t][ns][i];
                        float u = acc_u[t][ns][i];
                        if (swiglu_limit > 0.0f) {
                            g = fminf(g, swiglu_limit);
                            u = fmaxf(-swiglu_limit, fminf(u, swiglu_limit));
                        }
                        h_out[r] = (g / (1.0f + expf(-g))) * u;
                    }
                }
            }
        }
    }
}
#endif

__device__ __forceinline__ int2_v quant_act16_sub8_i8(const float* xp, float wt, int sub8, float& out_scale) {
    float4 x0 = *(const float4*)xp;
    float4 x1 = *(const float4*)(xp + 4);
    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w))),
        fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)), fmaxf(fabsf(x1.z), fabsf(x1.w)))
    );
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    if ((sub8 & 1) == 0) out_scale = (amax > 1e-30f) ? ((amax * (1.0f / 127.0f)) * wt) : 0.0f;
    auto q8 = [inv](float v) -> uint32_t {
        int q = __float2int_rn(v * inv);
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        return (uint32_t)((uint8_t)((int8_t)q));
    };
    uint32_t lo = q8(x0.x) | (q8(x0.y) << 8) | (q8(x0.z) << 16) | (q8(x0.w) << 24);
    uint32_t hi = q8(x1.x) | (q8(x1.y) << 8) | (q8(x1.z) << 16) | (q8(x1.w) << 24);
    return {(int)lo, (int)hi};
}

#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
template <int QT>
__device__ __forceinline__ void moe_wmma_gate_up_iu8_4bit_impl(
    const uint8_t* __restrict__ w_gate_gpu,
    size_t gate_exp_stride,
    const uint8_t* __restrict__ w_up_gpu,
    size_t up_exp_stride,
    const int32_t* __restrict__ active_slots,
    const int32_t* __restrict__ bucket_offsets,
    const int32_t* __restrict__ bucket_assigns,
    const int32_t* __restrict__ d_n_active,
    const float* __restrict__ x,
    float* __restrict__ hidden_buf,
    int n_embd,
    int n_ff,
    int top_k,
    size_t rb_g,
    size_t rb_u,
    int min_m,
    float swiglu_limit
) {
    int b = (int)blockIdx.y;
    if (b >= *d_n_active) return;
    int start = bucket_offsets[b];
    int end = bucket_offsets[b + 1];
    int m = end - start;
    int c0 = (int)blockIdx.z * 128;
    if (m < min_m || c0 >= m) return;
    bool has_t1 = (c0 + 64 < m);

    __shared__ int2_v sh_g[64][5];
    __shared__ int2_v sh_u[64][5];
    __shared__ int2_v sh_x0[64][5];
    __shared__ int2_v sh_x1[64][5];
    __shared__ float sh_gs[64];
    __shared__ float sh_us[64];
    __shared__ float sh_xs0[64][2];
    __shared__ float sh_xs1[64][2];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int r_in = tid >> 2;
    int sub8 = tid & 3;
    int row_global = (int)blockIdx.x * 64 + r_in;

    int slot = active_slots[b];
    const uint8_t* gr = (row_global < n_ff) ? (w_gate_gpu + (size_t)slot * gate_exp_stride + (size_t)row_global * rb_g) : nullptr;
    const uint8_t* ur = (row_global < n_ff) ? (w_up_gpu   + (size_t)slot * up_exp_stride   + (size_t)row_global * rb_u) : nullptr;

    int m_base = (wid >> 1) * 16;
    int n_base = (wid & 1) * 32;
    int mn = lane & 15;
    int kh = lane >> 4;
    int row_local0 = m_base + kh * 8;
    int row0 = (int)blockIdx.x * 64 + row_local0;

    f32x8 acc_g[2][2];
    f32x8 acc_u[2][2];
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        acc_g[t][0] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        acc_g[t][1] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        acc_u[t][0] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        acc_u[t][1] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    const float* x_row0 = nullptr;
    if (c0 + r_in < m) {
        int tok = bucket_assigns[start + c0 + r_in] / top_k;
        x_row0 = x + (size_t)tok * (size_t)n_embd;
    }
    const float* x_row1 = nullptr;
    if (c0 + 64 + r_in < m) {
        int tok = bucket_assigns[start + c0 + 64 + r_in] / top_k;
        x_row1 = x + (size_t)tok * (size_t)n_embd;
    }
    if (!gr) {
        sh_g[r_in][sub8] = {0, 0};
        sh_u[r_in][sub8] = {0, 0};
        if (sub8 == 0) { sh_gs[r_in] = 0.0f; sh_us[r_in] = 0.0f; }
    }
    if (!x_row0) {
        sh_x0[r_in][sub8] = {0, 0};
        if ((sub8 & 1) == 0) sh_xs0[r_in][sub8 >> 1] = 0.0f;
    }
    if (has_t1 && !x_row1) {
        sh_x1[r_in][sub8] = {0, 0};
        if ((sub8 & 1) == 0) sh_xs1[r_in][sub8 >> 1] = 0.0f;
    }

    for (int k0 = 0; k0 < n_embd; k0 += 32) {
        int col = k0 + sub8 * 8;
        if (gr) {
            float gs_v = 0.0f, us_v = 0.0f;
            sh_g[r_in][sub8] = unpack_4bit_8_i8_ct<QT>(gr, k0, sub8, gs_v);
            sh_u[r_in][sub8] = unpack_4bit_8_i8_ct<QT>(ur, k0, sub8, us_v);
            if (sub8 == 0) { sh_gs[r_in] = gs_v; sh_us[r_in] = us_v; }
        }
        if (x_row0) {
            float xs_v = 0.0f;
            sh_x0[r_in][sub8] = quant_act16_sub8_i8(x_row0 + col, 1.0f, sub8, xs_v);
            if ((sub8 & 1) == 0) sh_xs0[r_in][sub8 >> 1] = xs_v;
        }
        if (has_t1 && x_row1) {
            float xs_v = 0.0f;
            sh_x1[r_in][sub8] = quant_act16_sub8_i8(x_row1 + col, 1.0f, sub8, xs_v);
            if ((sub8 & 1) == 0) sh_xs1[r_in][sub8 >> 1] = xs_v;
        }
        barrier_lds();

        int2_v g_f0 = sh_g[m_base + mn][kh];
        int2_v g_f1 = sh_g[m_base + mn][2 + kh];
        int2_v u_f0 = sh_u[m_base + mn][kh];
        int2_v u_f1 = sh_u[m_base + mn][2 + kh];
        float gs_r[8], us_r[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            gs_r[i] = sh_gs[row_local0 + i];
            us_r[i] = sh_us[row_local0 + i];
        }

        if (c0 + n_base < m) {
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                if (c0 + n_base + ns * 16 < m) {
                    int n_col = n_base + ns * 16 + mn;
                    int2_v x_f0 = sh_x0[n_col][kh];
                    int2_v x_f1 = sh_x0[n_col][2 + kh];
                    int8_v dg0 = {0, 0, 0, 0, 0, 0, 0, 0};
                    int8_v dg1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    int8_v du0 = {0, 0, 0, 0, 0, 0, 0, 0};
                    int8_v du1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    dg0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, g_f0, true, x_f0, dg0, false);
                    dg1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, g_f1, true, x_f1, dg1, false);
                    du0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, u_f0, true, x_f0, du0, false);
                    du1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, u_f1, true, x_f1, du1, false);
                    float xs0 = sh_xs0[n_col][0];
                    float xs1 = sh_xs0[n_col][1];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc_g[0][ns][i] = fmaf((float)dg0[i] * xs0 + (float)dg1[i] * xs1, gs_r[i], acc_g[0][ns][i]);
                        acc_u[0][ns][i] = fmaf((float)du0[i] * xs0 + (float)du1[i] * xs1, us_r[i], acc_u[0][ns][i]);
                    }
                }
            }
        }
        if (has_t1 && c0 + 64 + n_base < m) {
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                if (c0 + 64 + n_base + ns * 16 < m) {
                    int n_col = n_base + ns * 16 + mn;
                    int2_v x_f0 = sh_x1[n_col][kh];
                    int2_v x_f1 = sh_x1[n_col][2 + kh];
                    int8_v dg0 = {0, 0, 0, 0, 0, 0, 0, 0};
                    int8_v dg1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    int8_v du0 = {0, 0, 0, 0, 0, 0, 0, 0};
                    int8_v du1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    dg0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, g_f0, true, x_f0, dg0, false);
                    dg1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, g_f1, true, x_f1, dg1, false);
                    du0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, u_f0, true, x_f0, du0, false);
                    du1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, u_f1, true, x_f1, du1, false);
                    float xs0 = sh_xs1[n_col][0];
                    float xs1 = sh_xs1[n_col][1];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc_g[1][ns][i] = fmaf((float)dg0[i] * xs0 + (float)dg1[i] * xs1, gs_r[i], acc_g[1][ns][i]);
                        acc_u[1][ns][i] = fmaf((float)du0[i] * xs0 + (float)du1[i] * xs1, us_r[i], acc_u[1][ns][i]);
                    }
                }
            }
        }
        barrier_lds();
    }

    if (swiglu_limit > 0.0f) {
        #pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
            int tc0 = c0 + tile * 64;
            if (tc0 >= m) break;
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                int m_in = tc0 + n_base + ns * 16 + mn;
                if (m_in < m) {
                    int flat = bucket_assigns[start + m_in];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int r = row0 + i;
                        if (r < n_ff) {
                            hidden_buf[(size_t)flat * (size_t)n_ff + (size_t)r] =
                                swiglu_eval_f32(acc_g[tile][ns][i], acc_u[tile][ns][i], swiglu_limit);
                        }
                    }
                }
            }
        }
    } else {
        #pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
            int tc0 = c0 + tile * 64;
            if (tc0 >= m) break;
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                int m_in = tc0 + n_base + ns * 16 + mn;
                if (m_in < m) {
                    int flat = bucket_assigns[start + m_in];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int r = row0 + i;
                        if (r < n_ff) {
                            hidden_buf[(size_t)flat * (size_t)n_ff + (size_t)r] =
                                siluf_fast(acc_g[tile][ns][i]) * acc_u[tile][ns][i];
                        }
                    }
                }
            }
        }
    }
}
#endif

template <int QT>
__device__ __forceinline__ void moe_wmma_gate_up_q_impl(
    const uint8_t* __restrict__ w_gate_gpu,
    size_t gate_exp_stride,
    const uint8_t* __restrict__ w_up_gpu,
    size_t up_exp_stride,
    const int32_t* __restrict__ active_slots,
    const int32_t* __restrict__ bucket_offsets,
    const int32_t* __restrict__ bucket_assigns,
    const int32_t* __restrict__ d_n_active,
    const float* __restrict__ x,
    float* __restrict__ hidden_buf,
    int n_embd,
    int n_ff,
    int top_k,
    size_t rb_g,
    size_t rb_u,
    int min_m,
    float swiglu_limit
) {
    if constexpr (QT == QT_MXFP4 || QT == QT_Q4_K || QT == QT_Q5_K || QT == QT_Q6_K) {
#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
        moe_wmma_gate_up_fp8_impl<QT>(
            w_gate_gpu, gate_exp_stride, w_up_gpu, up_exp_stride, active_slots, bucket_offsets,
            bucket_assigns, d_n_active, x, hidden_buf, n_embd, n_ff, top_k, rb_g, rb_u, min_m, swiglu_limit
        );
        return;
#endif
    }
    if constexpr (QT == QT_IQ4_XS) {
#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
        moe_wmma_gate_up_iu8_4bit_impl<QT>(
            w_gate_gpu, gate_exp_stride, w_up_gpu, up_exp_stride, active_slots, bucket_offsets,
            bucket_assigns, d_n_active, x, hidden_buf, n_embd, n_ff, top_k, rb_g, rb_u, min_m, swiglu_limit
        );
        return;
#endif
    }
    int b = (int)blockIdx.y;
    if (b >= *d_n_active) return;
    int start = bucket_offsets[b];
    int end = bucket_offsets[b + 1];
    int m = end - start;
    int c0 = (int)blockIdx.z * 128;
    if (m < min_m || c0 >= m) return;
    bool has_t1 = (c0 + 64 < m);

    __shared__ __bf16 sh_g[64][36];
    __shared__ __bf16 sh_u[64][36];
    __shared__ __bf16 sh_x[64][36];

    int tid = (int)threadIdx.x;
    __shared__ LutBuf<QT> sh_lut_stor;
    const void* sh_lut = sh_lut_stor.init(tid, 256);
    if (QT == QT_IQ3_S || QT == QT_IQ3_XXS || QT == QT_IQ2_S || QT == QT_IQ2_XXS) barrier_lds();

    int wid = tid >> 5;
    int lane = tid & 31;
    int r_in = tid >> 2;
    int sub8 = tid & 3;
    int row_global = (int)blockIdx.x * 64 + r_in;

    int slot = active_slots[b];
    const uint8_t* gr = (row_global < n_ff) ? (w_gate_gpu + (size_t)slot * gate_exp_stride + (size_t)row_global * rb_g) : nullptr;
    const uint8_t* ur = (row_global < n_ff) ? (w_up_gpu   + (size_t)slot * up_exp_stride   + (size_t)row_global * rb_u) : nullptr;

    int m_base = (wid >> 1) * 16;
    int n_base = (wid & 1) * 32;
    int mn = lane & 15;
    int k_lane_off = (lane >> 4) * 8;
    __bf16 zero_bf = f32_to_bf16_rtne(0.0f);

    int row0 = (int)blockIdx.x * 64 + m_base + (lane >> 4) * 8;
    f32x8 acc_g[2][2];
    f32x8 acc_u[2][2];
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        acc_g[t][0] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        acc_g[t][1] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        acc_u[t][0] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        acc_u[t][1] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    const float* x_row0 = nullptr;
    if (c0 + r_in < m) {
        int tok = bucket_assigns[start + c0 + r_in] / top_k;
        x_row0 = x + (size_t)tok * (size_t)n_embd;
    }
    const float* x_row1 = nullptr;
    if (c0 + 64 + r_in < m) {
        int tok = bucket_assigns[start + c0 + 64 + r_in] / top_k;
        x_row1 = x + (size_t)tok * (size_t)n_embd;
    }

    for (int k0 = 0; k0 < n_embd; k0 += 32) {
        int col = k0 + sub8 * 8;
        if (gr) {
            __bf16 tmp8[8];
            unpack_quant_8_bf16_ct<QT>(gr, col, tmp8, sh_lut);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh_g[r_in][sub8 * 8 + j] = tmp8[j];
            unpack_quant_8_bf16_ct<QT>(ur, col, tmp8, sh_lut);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh_u[r_in][sub8 * 8 + j] = tmp8[j];
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                sh_g[r_in][sub8 * 8 + j] = zero_bf;
                sh_u[r_in][sub8 * 8 + j] = zero_bf;
            }
        }
        if (x_row0) {
            const float* xp = x_row0 + col;
            float4 x0 = *(const float4*)xp;
            float4 x1 = *(const float4*)(xp + 4);
            sh_x[r_in][sub8 * 8 + 0] = f32_to_bf16_rtne(x0.x);
            sh_x[r_in][sub8 * 8 + 1] = f32_to_bf16_rtne(x0.y);
            sh_x[r_in][sub8 * 8 + 2] = f32_to_bf16_rtne(x0.z);
            sh_x[r_in][sub8 * 8 + 3] = f32_to_bf16_rtne(x0.w);
            sh_x[r_in][sub8 * 8 + 4] = f32_to_bf16_rtne(x1.x);
            sh_x[r_in][sub8 * 8 + 5] = f32_to_bf16_rtne(x1.y);
            sh_x[r_in][sub8 * 8 + 6] = f32_to_bf16_rtne(x1.z);
            sh_x[r_in][sub8 * 8 + 7] = f32_to_bf16_rtne(x1.w);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh_x[r_in][sub8 * 8 + j] = zero_bf;
        }
        barrier_lds();

        if (c0 + n_base < m) {
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                bf16x8 g_frag, u_frag;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    g_frag[i] = sh_g[m_base + mn][ks + k_lane_off + i];
                    u_frag[i] = sh_u[m_base + mn][ks + k_lane_off + i];
                }
                #pragma unroll
                for (int ns = 0; ns < 2; ++ns) {
                    if (c0 + n_base + ns * 16 < m) {
                        bf16x8 x_frag;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            x_frag[i] = sh_x[n_base + ns * 16 + mn][ks + k_lane_off + i];
                        }
                        acc_g[0][ns] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(g_frag, x_frag, acc_g[0][ns]);
                        acc_u[0][ns] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(u_frag, x_frag, acc_u[0][ns]);
                    }
                }
            }
        }
        if (has_t1) {
            barrier_lds();
            if (x_row1) {
                const float* xp = x_row1 + col;
                float4 x0 = *(const float4*)xp;
                float4 x1 = *(const float4*)(xp + 4);
                sh_x[r_in][sub8 * 8 + 0] = f32_to_bf16_rtne(x0.x);
                sh_x[r_in][sub8 * 8 + 1] = f32_to_bf16_rtne(x0.y);
                sh_x[r_in][sub8 * 8 + 2] = f32_to_bf16_rtne(x0.z);
                sh_x[r_in][sub8 * 8 + 3] = f32_to_bf16_rtne(x0.w);
                sh_x[r_in][sub8 * 8 + 4] = f32_to_bf16_rtne(x1.x);
                sh_x[r_in][sub8 * 8 + 5] = f32_to_bf16_rtne(x1.y);
                sh_x[r_in][sub8 * 8 + 6] = f32_to_bf16_rtne(x1.z);
                sh_x[r_in][sub8 * 8 + 7] = f32_to_bf16_rtne(x1.w);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) sh_x[r_in][sub8 * 8 + j] = zero_bf;
            }
            barrier_lds();

            if (c0 + 64 + n_base < m) {
                #pragma unroll
                for (int ks = 0; ks < 32; ks += 16) {
                    bf16x8 g_frag, u_frag;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        g_frag[i] = sh_g[m_base + mn][ks + k_lane_off + i];
                        u_frag[i] = sh_u[m_base + mn][ks + k_lane_off + i];
                    }
                    #pragma unroll
                    for (int ns = 0; ns < 2; ++ns) {
                        if (c0 + 64 + n_base + ns * 16 < m) {
                            bf16x8 x_frag;
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                x_frag[i] = sh_x[n_base + ns * 16 + mn][ks + k_lane_off + i];
                            }
                            acc_g[1][ns] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(g_frag, x_frag, acc_g[1][ns]);
                            acc_u[1][ns] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(u_frag, x_frag, acc_u[1][ns]);
                        }
                    }
                }
            }
        }
        barrier_lds();
    }

    if (swiglu_limit > 0.0f) {
        #pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
            int tc0 = c0 + tile * 64;
            if (tc0 >= m) break;
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                int m_in = tc0 + n_base + ns * 16 + (lane & 15);
                if (m_in < m) {
                    int flat = bucket_assigns[start + m_in];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int r = row0 + i;
                        if (r < n_ff) {
                            hidden_buf[(size_t)flat * (size_t)n_ff + (size_t)r] =
                                swiglu_eval_f32(acc_g[tile][ns][i], acc_u[tile][ns][i], swiglu_limit);
                        }
                    }
                }
            }
        }
    } else {
        #pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
            int tc0 = c0 + tile * 64;
            if (tc0 >= m) break;
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                int m_in = tc0 + n_base + ns * 16 + (lane & 15);
                if (m_in < m) {
                    int flat = bucket_assigns[start + m_in];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int r = row0 + i;
                        if (r < n_ff) {
                            hidden_buf[(size_t)flat * (size_t)n_ff + (size_t)r] =
                                siluf_fast(acc_g[tile][ns][i]) * acc_u[tile][ns][i];
                        }
                    }
                }
            }
        }
    }
}

#define DEFINE_MOE_WMMA_GU(SUFFIX, QT) \
extern "C" __global__ __launch_bounds__(256, 5) void moe_wmma_gu_##SUFFIX( \
    const uint8_t* __restrict__ wg, size_t gs, const uint8_t* __restrict__ wu, size_t us, \
    const int32_t* __restrict__ as, const int32_t* __restrict__ bo, const int32_t* __restrict__ ba, \
    const int32_t* __restrict__ dna, const float* __restrict__ x, float* __restrict__ hb, \
    int ne, int nf, int tk, size_t rbg, size_t rbu, int mm, float sl \
) { moe_wmma_gate_up_q_impl<QT>(wg, gs, wu, us, as, bo, ba, dna, x, hb, ne, nf, tk, rbg, rbu, mm, sl); }

DEFINE_MOE_WMMA_GU(iq3xxs, QT_IQ3_XXS)
DEFINE_MOE_WMMA_GU(iq2s, QT_IQ2_S)
DEFINE_MOE_WMMA_GU(iq2xxs, QT_IQ2_XXS)
DEFINE_MOE_WMMA_GU(iq3s, QT_IQ3_S)
DEFINE_MOE_WMMA_GU(q2_0, QT_Q2_0)
DEFINE_MOE_WMMA_GU(iq4xs, QT_IQ4_XS)
DEFINE_MOE_WMMA_GU(iq2xs, QT_IQ2_XS)
DEFINE_MOE_WMMA_GU(mxfp4, QT_MXFP4)
DEFINE_MOE_WMMA_GU(q4k, QT_Q4_K)
DEFINE_MOE_WMMA_GU(q5k, QT_Q5_K)
DEFINE_MOE_WMMA_GU(q6k, QT_Q6_K)
#undef DEFINE_MOE_WMMA_GU

// Bucketed deterministic down projection into `moe_out_tmp[nt * top_k, n_embd]` (reading each active expert ONCE!).
// Followed by `moe_reduce_topk_f32` for deterministic race-free summation.
// Launch: grid = (ceil(n_embd / 4), max_buckets, 1), block = 128.
extern "C" __global__ void moe_down_bucketed_write_f32(
    const uint8_t* __restrict__ w_down_gpu,
    size_t down_exp_stride,
    const int32_t* __restrict__ active_slots,
    const int32_t* __restrict__ bucket_offsets,
    const int32_t* __restrict__ bucket_assigns,
    const int32_t* __restrict__ d_n_active,
    const float* __restrict__ top_wts,    // [nt * top_k]
    const float* __restrict__ hidden_buf, // [nt * top_k, n_ff]
    float* __restrict__ out_tmp,          // [nt * top_k, n_embd]
    int n_embd,
    int n_ff,
    size_t rb_d,
    int qt_d
) {
    int b = (int)blockIdx.y;
    if (b >= *d_n_active) return;
    int start = bucket_offsets[b];
    int end = bucket_offsets[b + 1];
    if (start >= end) return;

    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r = (int)blockIdx.x * 4 + warp;
    if (r >= n_embd) return;

    int slot = active_slots[b];
    const uint8_t* dr = w_down_gpu + (size_t)slot * down_exp_stride + (size_t)r * rb_d;

    int m = end - start;
    if (m == 1) {
        int flat = bucket_assigns[start];
        float wt = top_wts[flat];
        const float* h_base = hidden_buf + (size_t)flat * (size_t)n_ff;
        float acc0 = 0.0f;
        if ((n_ff & 7) == 0) {
            for (int col8 = lane * 8; col8 < n_ff; col8 += 256) {
                float d8[8];
                unpack_quant_8_f32(qt_d, dr, col8, n_ff, d8);
                const float* ht = h_base + (size_t)col8;
                float4 h0 = *(const float4*)ht;
                float4 h1 = *(const float4*)(ht + 4);
                acc0 = fmaf(d8[0], h0.x, acc0);
                acc0 = fmaf(d8[1], h0.y, acc0);
                acc0 = fmaf(d8[2], h0.z, acc0);
                acc0 = fmaf(d8[3], h0.w, acc0);
                acc0 = fmaf(d8[4], h1.x, acc0);
                acc0 = fmaf(d8[5], h1.y, acc0);
                acc0 = fmaf(d8[6], h1.z, acc0);
                acc0 = fmaf(d8[7], h1.w, acc0);
            }
        } else {
            for (int col8 = lane * 8; col8 < n_ff; col8 += 256) {
                float d8[8];
                unpack_quant_8_f32(qt_d, dr, col8, n_ff, d8);
                const float* ht = h_base + (size_t)col8;
                int rem = n_ff - col8;
                for (int j = 0; j < 8 && j < rem; ++j) acc0 = fmaf(d8[j], ht[j], acc0);
            }
        }
        float s = warp_reduce_sum(acc0);
        if (lane == 0) {
            out_tmp[(size_t)flat * (size_t)n_embd + (size_t)r] = wt * s;
        }
        return;
    }
    if (m == 2 && (n_ff & 7) == 0) {
        int flat0 = bucket_assigns[start], flat1 = bucket_assigns[start + 1];
        float wt0 = top_wts[flat0], wt1 = top_wts[flat1];
        const float* hb0 = hidden_buf + (size_t)flat0 * (size_t)n_ff;
        const float* hb1 = hidden_buf + (size_t)flat1 * (size_t)n_ff;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int col8 = lane * 8; col8 < n_ff; col8 += 256) {
            float d8[8];
            unpack_quant_8_f32(qt_d, dr, col8, n_ff, d8);
            const float* ht0 = hb0 + (size_t)col8;
            const float* ht1 = hb1 + (size_t)col8;
            float4 a0 = *(const float4*)ht0, a1 = *(const float4*)(ht0 + 4);
            float4 b0 = *(const float4*)ht1, b1 = *(const float4*)(ht1 + 4);
            acc0 = fmaf(d8[0], a0.x, acc0); acc1 = fmaf(d8[0], b0.x, acc1);
            acc0 = fmaf(d8[1], a0.y, acc0); acc1 = fmaf(d8[1], b0.y, acc1);
            acc0 = fmaf(d8[2], a0.z, acc0); acc1 = fmaf(d8[2], b0.z, acc1);
            acc0 = fmaf(d8[3], a0.w, acc0); acc1 = fmaf(d8[3], b0.w, acc1);
            acc0 = fmaf(d8[4], a1.x, acc0); acc1 = fmaf(d8[4], b1.x, acc1);
            acc0 = fmaf(d8[5], a1.y, acc0); acc1 = fmaf(d8[5], b1.y, acc1);
            acc0 = fmaf(d8[6], a1.z, acc0); acc1 = fmaf(d8[6], b1.z, acc1);
            acc0 = fmaf(d8[7], a1.w, acc0); acc1 = fmaf(d8[7], b1.w, acc1);
        }
        float s0 = warp_reduce_sum(acc0), s1 = warp_reduce_sum(acc1);
        if (lane == 0) {
            out_tmp[(size_t)flat0 * (size_t)n_embd + (size_t)r] = wt0 * s0;
            out_tmp[(size_t)flat1 * (size_t)n_embd + (size_t)r] = wt1 * s1;
        }
        return;
    }

    for (int cs = start; cs < end; cs += 8) {
        int mc = min(8, end - cs);
        int flats[8];
        float wts[8];
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            if (mi < mc) {
                int flat = bucket_assigns[cs + mi];
                flats[mi] = flat;
                wts[mi] = top_wts[flat];
            }
        }
        for (int col8 = lane * 8; col8 < n_ff; col8 += 256) {
            float d8[8];
            unpack_quant_8_f32(qt_d, dr, col8, n_ff, d8);
            #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                if (mi < mc) {
                    const float* ht = hidden_buf + (size_t)flats[mi] * (size_t)n_ff + (size_t)col8;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) acc[mi] = fmaf(d8[j], ht[j], acc[mi]);
                }
            }
        }
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            if (mi < mc) {
                float s = warp_reduce_sum(acc[mi]);
                if (lane == 0) {
                    out_tmp[(size_t)flats[mi] * (size_t)n_embd + (size_t)r] = wts[mi] * s;
                }
            }
        }
    }
}

template <int QT, bool WRITE_BF16, int K_MC>
__device__ __forceinline__ void moe_down_bkt_chunk_ct(
    const uint8_t* __restrict__ d_row0,
    const uint8_t* __restrict__ d_row1,
    bool has_r1,
    int r0,
    int hlane,
    const int32_t* __restrict__ bucket_assigns,
    int cs,
    const float* __restrict__ top_wts,
    const float* __restrict__ hidden_buf,
    float* __restrict__ out_tmp,
    __bf16* __restrict__ out_bf16,
    int n_embd,
    int n_ff,
    const void* sh_lut
) {
    int flats[K_MC];
    float wts[K_MC];
    const float* h_bases[K_MC];
    float acc0[K_MC], acc1[K_MC];
    #pragma unroll
    for (int mi = 0; mi < K_MC; ++mi) {
        int f = bucket_assigns[cs + mi];
        flats[mi] = f;
        wts[mi] = top_wts[f];
        h_bases[mi] = hidden_buf + (size_t)f * (size_t)n_ff;
        acc0[mi] = 0.0f;
        acc1[mi] = 0.0f;
    }
    for (int col8 = hlane * 8; col8 < n_ff; col8 += 128) {
        float d0[8], d1[8];
        unpack_quant_8_ct<QT>(d_row0, col8, d0, sh_lut);
        unpack_quant_8_ct<QT>(d_row1, col8, d1, sh_lut);
        #pragma unroll
        for (int mi = 0; mi < K_MC; ++mi) {
            const float* ht = h_bases[mi] + (size_t)col8;
            float4 h0 = *(const float4*)ht;
            float4 h1 = *(const float4*)(ht + 4);
            acc0[mi] = fmaf(d0[0], h0.x, acc0[mi]); acc1[mi] = fmaf(d1[0], h0.x, acc1[mi]);
            acc0[mi] = fmaf(d0[1], h0.y, acc0[mi]); acc1[mi] = fmaf(d1[1], h0.y, acc1[mi]);
            acc0[mi] = fmaf(d0[2], h0.z, acc0[mi]); acc1[mi] = fmaf(d1[2], h0.z, acc1[mi]);
            acc0[mi] = fmaf(d0[3], h0.w, acc0[mi]); acc1[mi] = fmaf(d1[3], h0.w, acc1[mi]);
            acc0[mi] = fmaf(d0[4], h1.x, acc0[mi]); acc1[mi] = fmaf(d1[4], h1.x, acc1[mi]);
            acc0[mi] = fmaf(d0[5], h1.y, acc0[mi]); acc1[mi] = fmaf(d1[5], h1.y, acc1[mi]);
            acc0[mi] = fmaf(d0[6], h1.z, acc0[mi]); acc1[mi] = fmaf(d1[6], h1.z, acc1[mi]);
            acc0[mi] = fmaf(d0[7], h1.w, acc0[mi]); acc1[mi] = fmaf(d1[7], h1.w, acc1[mi]);
        }
    }
    #pragma unroll
    for (int mi = 0; mi < K_MC; ++mi) {
        float s0 = half_warp_reduce_sum(acc0[mi]);
        float s1 = half_warp_reduce_sum(acc1[mi]);
        if (hlane == 0) {
            size_t base = (size_t)flats[mi] * (size_t)n_embd + (size_t)r0;
            if constexpr (WRITE_BF16) {
                out_bf16[base] = f32_to_bf16_rtne(wts[mi] * s0);
                if (has_r1) out_bf16[base + 1] = f32_to_bf16_rtne(wts[mi] * s1);
            } else {
                out_tmp[base] = wts[mi] * s0;
                if (has_r1) out_tmp[base + 1] = wts[mi] * s1;
            }
        }
    }
}

// Specialized MoE down inner core (16-lane half-warps, 2 rows/half-warp = 16 rows/block, single-pass up to `MC_CHUNK` tokens).
template <int QT, bool WRITE_BF16 = false, bool USE_LDS_LUT = true, int MC_CHUNK = 6>
__device__ __forceinline__ void moe_down_bucketed_write_core(
    const uint8_t* __restrict__ d_exp,
    const int32_t* __restrict__ bucket_assigns,
    int start,
    int end,
    int m,
    const float* __restrict__ top_wts,
    const float* __restrict__ hidden_buf,
    void* __restrict__ out_tmp_v,
    int n_embd,
    int n_ff,
    size_t rb_d
) {
    (void)m;
    float* out_tmp = (float*)out_tmp_v;
    __bf16* out_bf16 = (__bf16*)out_tmp_v;

    int tid = (int)threadIdx.x;
    const void* sh_lut = nullptr;
    if constexpr (USE_LDS_LUT && (QT == QT_IQ3_S || QT == QT_IQ3_XXS || QT == QT_IQ2_S || QT == QT_IQ2_XXS)) {
        __shared__ LutBuf<QT> sh_lut_stor;
        sh_lut = sh_lut_stor.init(tid);
        barrier_lds();
    }

    int warp = tid >> 5;
    int lane = tid & 31;
    int half_w = lane >> 4;
    int hlane = lane & 15;
    int r0 = (int)blockIdx.x * 16 + warp * 4 + half_w * 2;
    if (r0 >= n_embd) return;

    bool has_r1 = (r0 + 1) < n_embd;
    const uint8_t* d_row0 = d_exp + (size_t)r0 * rb_d;
    const uint8_t* d_row1 = has_r1 ? (d_row0 + rb_d) : d_row0;

    for (int cs = start; cs < end; cs += MC_CHUNK) {
        int mc = min(MC_CHUNK, end - cs);
        if (mc == 1) moe_down_bkt_chunk_ct<QT, WRITE_BF16, 1>(d_row0, d_row1, has_r1, r0, hlane, bucket_assigns, cs, top_wts, hidden_buf, out_tmp, out_bf16, n_embd, n_ff, sh_lut);
        else if (mc == 2) moe_down_bkt_chunk_ct<QT, WRITE_BF16, 2>(d_row0, d_row1, has_r1, r0, hlane, bucket_assigns, cs, top_wts, hidden_buf, out_tmp, out_bf16, n_embd, n_ff, sh_lut);
        else if (mc == 3) moe_down_bkt_chunk_ct<QT, WRITE_BF16, 3>(d_row0, d_row1, has_r1, r0, hlane, bucket_assigns, cs, top_wts, hidden_buf, out_tmp, out_bf16, n_embd, n_ff, sh_lut);
        else if (mc == 4) moe_down_bkt_chunk_ct<QT, WRITE_BF16, 4>(d_row0, d_row1, has_r1, r0, hlane, bucket_assigns, cs, top_wts, hidden_buf, out_tmp, out_bf16, n_embd, n_ff, sh_lut);
        else if constexpr (MC_CHUNK == 6) {
            if (mc == 5) moe_down_bkt_chunk_ct<QT, WRITE_BF16, 5>(d_row0, d_row1, has_r1, r0, hlane, bucket_assigns, cs, top_wts, hidden_buf, out_tmp, out_bf16, n_embd, n_ff, sh_lut);
            else moe_down_bkt_chunk_ct<QT, WRITE_BF16, 6>(d_row0, d_row1, has_r1, r0, hlane, bucket_assigns, cs, top_wts, hidden_buf, out_tmp, out_bf16, n_embd, n_ff, sh_lut);
        } else if constexpr (MC_CHUNK > 6) {
            if (mc == 5) {
                moe_down_bkt_chunk_ct<QT, WRITE_BF16, 5>(d_row0, d_row1, has_r1, r0, hlane, bucket_assigns, cs, top_wts, hidden_buf, out_tmp, out_bf16, n_embd, n_ff, sh_lut);
            } else if (mc == 6) {
                moe_down_bkt_chunk_ct<QT, WRITE_BF16, 6>(d_row0, d_row1, has_r1, r0, hlane, bucket_assigns, cs, top_wts, hidden_buf, out_tmp, out_bf16, n_embd, n_ff, sh_lut);
            } else {
                int flats[MC_CHUNK];
                float wts[MC_CHUNK];
                float acc0[MC_CHUNK], acc1[MC_CHUNK];
                #pragma unroll
                for (int mi = 0; mi < MC_CHUNK; ++mi) {
                    int cmi = (mi < mc) ? mi : 0;
                    int f = bucket_assigns[cs + cmi];
                    flats[mi] = f;
                    wts[mi] = top_wts[f];
                    acc0[mi] = 0.0f;
                    acc1[mi] = 0.0f;
                }
                for (int col8 = hlane * 8; col8 < n_ff; col8 += 128) {
                    float d0[8], d1[8];
                    unpack_quant_8_ct<QT>(d_row0, col8, d0, sh_lut);
                    unpack_quant_8_ct<QT>(d_row1, col8, d1, sh_lut);
                    #pragma unroll
                    for (int mi = 0; mi < MC_CHUNK; ++mi) {
                        const float* ht = hidden_buf + (size_t)flats[mi] * (size_t)n_ff + (size_t)col8;
                        float4 h0 = *(const float4*)ht;
                        float4 h1 = *(const float4*)(ht + 4);
                        acc0[mi] = fmaf(d0[0], h0.x, acc0[mi]); acc1[mi] = fmaf(d1[0], h0.x, acc1[mi]);
                        acc0[mi] = fmaf(d0[1], h0.y, acc0[mi]); acc1[mi] = fmaf(d1[1], h0.y, acc1[mi]);
                        acc0[mi] = fmaf(d0[2], h0.z, acc0[mi]); acc1[mi] = fmaf(d1[2], h0.z, acc1[mi]);
                        acc0[mi] = fmaf(d0[3], h0.w, acc0[mi]); acc1[mi] = fmaf(d1[3], h0.w, acc1[mi]);
                        acc0[mi] = fmaf(d0[4], h1.x, acc0[mi]); acc1[mi] = fmaf(d1[4], h1.x, acc1[mi]);
                        acc0[mi] = fmaf(d0[5], h1.y, acc0[mi]); acc1[mi] = fmaf(d1[5], h1.y, acc1[mi]);
                        acc0[mi] = fmaf(d0[6], h1.z, acc0[mi]); acc1[mi] = fmaf(d1[6], h1.z, acc1[mi]);
                        acc0[mi] = fmaf(d0[7], h1.w, acc0[mi]); acc1[mi] = fmaf(d1[7], h1.w, acc1[mi]);
                    }
                }
                #pragma unroll
                for (int mi = 0; mi < MC_CHUNK; ++mi) {
                    if (mi < mc) {
                        float s0 = half_warp_reduce_sum(acc0[mi]);
                        float s1 = half_warp_reduce_sum(acc1[mi]);
                        if (hlane == 0) {
                            size_t base = (size_t)flats[mi] * (size_t)n_embd + (size_t)r0;
                            if constexpr (WRITE_BF16) {
                                out_bf16[base] = f32_to_bf16_rtne(wts[mi] * s0);
                                if (has_r1) out_bf16[base + 1] = f32_to_bf16_rtne(wts[mi] * s1);
                            } else {
                                out_tmp[base] = wts[mi] * s0;
                                if (has_r1) out_tmp[base + 1] = wts[mi] * s1;
                            }
                        }
                    }
                }
            }
        }
    }
}

// Specialized MoE down write with 16-lane half-warps (2 rows/half-warp = 16 rows/block, col8 += 128 -> 100% active lanes for n_ff=640)
// + cooperative __shared__ LUT preload (`n_ff % 128 == 0`). Supports both F32 decode write and zero-atomic BF16 prefill write.
template <int QT, bool WRITE_BF16 = false, bool USE_LDS_LUT = true, int MC_CHUNK = 6>
__device__ __forceinline__ void moe_down_bucketed_write_q_impl(
    const uint8_t* __restrict__ w_down_gpu,
    size_t down_exp_stride,
    const int32_t* __restrict__ active_slots,
    const int32_t* __restrict__ bucket_offsets,
    const int32_t* __restrict__ bucket_assigns,
    const int32_t* __restrict__ d_n_active,
    const float* __restrict__ top_wts,
    const float* __restrict__ hidden_buf,
    void* __restrict__ out_tmp_v,
    int n_embd,
    int n_ff,
    size_t rb_d,
    int max_m = 0x7fffffff
) {
    int b = (int)blockIdx.y;
    if (b >= *d_n_active) return;
    int start = bucket_offsets[b];
    int end = bucket_offsets[b + 1];
    int m = end - start;
    if (m <= 0 || m > max_m) return;

    int slot = active_slots[b];
    const uint8_t* d_exp = w_down_gpu + (size_t)slot * down_exp_stride;
    moe_down_bucketed_write_core<QT, WRITE_BF16, USE_LDS_LUT, MC_CHUNK>(
        d_exp, bucket_assigns, start, end, m, top_wts, hidden_buf, out_tmp_v, n_embd, n_ff, rb_d);
}

#define DEFINE_MOE_DN_BKT(SUFFIX, QT_ENUM) \
extern "C" __global__ void __launch_bounds__(128, 6) moe_down_bkt_w_##SUFFIX( \
    const uint8_t* __restrict__ wd, size_t ds, \
    const int32_t* __restrict__ as, const int32_t* __restrict__ bo, const int32_t* __restrict__ ba, \
    const int32_t* __restrict__ dna, const float* __restrict__ tw, const float* __restrict__ hb, \
    float* __restrict__ ot, int n_embd, int n_ff, size_t rbd \
) { \
    moe_down_bucketed_write_q_impl<QT_ENUM, false, (QT_ENUM != QT_IQ2_XXS && QT_ENUM != QT_IQ2_S), 6>(wd, ds, as, bo, ba, dna, tw, hb, ot, n_embd, n_ff, rbd); \
}

DEFINE_MOE_DN_BKT(iq3s, QT_IQ3_S)
DEFINE_MOE_DN_BKT(iq4nl, QT_IQ4_NL)
DEFINE_MOE_DN_BKT(iq4xs, QT_IQ4_XS)
DEFINE_MOE_DN_BKT(q2_0, QT_Q2_0)
DEFINE_MOE_DN_BKT(iq3xxs, QT_IQ3_XXS)
DEFINE_MOE_DN_BKT(iq2s, QT_IQ2_S)
DEFINE_MOE_DN_BKT(iq2xxs, QT_IQ2_XXS)
DEFINE_MOE_DN_BKT(iq2xs, QT_IQ2_XS)
DEFINE_MOE_DN_BKT(mxfp4, QT_MXFP4)
DEFINE_MOE_DN_BKT(q4k, QT_Q4_K)
DEFINE_MOE_DN_BKT(q5k, QT_Q5_K)
DEFINE_MOE_DN_BKT(q6k, QT_Q6_K)
#undef DEFINE_MOE_DN_BKT

// Unified single-launch multi-bank resident MoE down write (`bank = slot_enc >> 24`: 0=Bank B, 1=Bank A MXFP4, 2=Lent Bank B).
template <int QT_B, bool USE_LDS_LUT = true, int MC_CHUNK = 10>
__device__ __forceinline__ void moe_down_bucketed_write_mb_q_impl(
    const uint8_t* __restrict__ wd_b, size_t ds_b, size_t rbd_b,
    const uint8_t* __restrict__ wd_hot, size_t ds_hot, size_t rbd_hot,
    const uint8_t* __restrict__ wd_lent,
    const int32_t* __restrict__ active_slots,
    const int32_t* __restrict__ bucket_offsets,
    const int32_t* __restrict__ bucket_assigns,
    const int32_t* __restrict__ d_n_active,
    const float* __restrict__ top_wts,
    const float* __restrict__ hidden_buf,
    float* __restrict__ out_tmp,
    int n_embd, int n_ff
) {
    int b = (int)blockIdx.y;
    if (b >= *d_n_active) return;
    int start = bucket_offsets[b];
    int end = bucket_offsets[b + 1];
    int m = end - start;
    if (m <= 0) return;

    int slot_enc = active_slots[b];
    int bank = slot_enc >> 24;
    int slot = slot_enc & 0x00FFFFFF;

    if constexpr (QT_B == QT_MXFP4) {
        const uint8_t* d_exp;
        size_t rbd;
        if (bank == 1) {
            d_exp = wd_hot + (size_t)slot * ds_hot;
            rbd = rbd_hot;
        } else if (bank == 2) {
            d_exp = wd_lent + (size_t)slot * ds_b;
            rbd = rbd_b;
        } else {
            d_exp = wd_b + (size_t)slot * ds_b;
            rbd = rbd_b;
        }
        moe_down_bucketed_write_core<QT_MXFP4, false, false, MC_CHUNK>(
            d_exp, bucket_assigns, start, end, m, top_wts, hidden_buf, out_tmp, n_embd, n_ff, rbd);
    } else if (bank == 1) {
        const uint8_t* d_exp = wd_hot + (size_t)slot * ds_hot;
        moe_down_bucketed_write_core<QT_MXFP4, false, false, MC_CHUNK>(
            d_exp, bucket_assigns, start, end, m, top_wts, hidden_buf, out_tmp, n_embd, n_ff, rbd_hot);
    } else {
        const uint8_t* d_base = (bank == 2) ? wd_lent : wd_b;
        const uint8_t* d_exp = d_base + (size_t)slot * ds_b;
        moe_down_bucketed_write_core<QT_B, false, USE_LDS_LUT, MC_CHUNK>(
            d_exp, bucket_assigns, start, end, m, top_wts, hidden_buf, out_tmp, n_embd, n_ff, rbd_b);
    }
}

#define DEFINE_MOE_DN_BKT_MB(SUFFIX, QT_ENUM, MC_CH) \
extern "C" __global__ void __launch_bounds__(128, 6) moe_down_bkt_w_mb_##SUFFIX( \
    const uint8_t* __restrict__ wd_b, size_t ds_b, size_t rbd_b, \
    const uint8_t* __restrict__ wd_h, size_t ds_h, size_t rbd_h, \
    const uint8_t* __restrict__ wd_l, \
    const int32_t* __restrict__ as, const int32_t* __restrict__ bo, const int32_t* __restrict__ ba, \
    const int32_t* __restrict__ dna, const float* __restrict__ tw, const float* __restrict__ hb, \
    float* __restrict__ ot, int n_embd, int n_ff \
) { \
    moe_down_bucketed_write_mb_q_impl<QT_ENUM, (QT_ENUM != QT_IQ2_XXS && QT_ENUM != QT_IQ2_S), MC_CH>( \
        wd_b, ds_b, rbd_b, wd_h, ds_h, rbd_h, wd_l, as, bo, ba, dna, tw, hb, ot, n_embd, n_ff); \
}

DEFINE_MOE_DN_BKT_MB(mxfp4, QT_MXFP4, 6)
DEFINE_MOE_DN_BKT_MB(iq2xxs, QT_IQ2_XXS, 6)
DEFINE_MOE_DN_BKT_MB(iq2s, QT_IQ2_S, 6)
DEFINE_MOE_DN_BKT_MB(iq3s, QT_IQ3_S, 6)
#undef DEFINE_MOE_DN_BKT_MB

#define DEFINE_MOE_DN_BKT_MB10(SUFFIX, QT_ENUM, MC_CH) \
extern "C" __global__ void __launch_bounds__(128, 4) moe_down_bkt_w_mb10_##SUFFIX( \
    const uint8_t* __restrict__ wd_b, size_t ds_b, size_t rbd_b, \
    const uint8_t* __restrict__ wd_h, size_t ds_h, size_t rbd_h, \
    const uint8_t* __restrict__ wd_l, \
    const int32_t* __restrict__ as, const int32_t* __restrict__ bo, const int32_t* __restrict__ ba, \
    const int32_t* __restrict__ dna, const float* __restrict__ tw, const float* __restrict__ hb, \
    float* __restrict__ ot, int n_embd, int n_ff \
) { \
    moe_down_bucketed_write_mb_q_impl<QT_ENUM, (QT_ENUM != QT_IQ2_XXS && QT_ENUM != QT_IQ2_S), MC_CH>( \
        wd_b, ds_b, rbd_b, wd_h, ds_h, rbd_h, wd_l, as, bo, ba, dna, tw, hb, ot, n_embd, n_ff); \
}

DEFINE_MOE_DN_BKT_MB10(mxfp4, QT_MXFP4, 10)
DEFINE_MOE_DN_BKT_MB10(iq2xxs, QT_IQ2_XXS, 10)
DEFINE_MOE_DN_BKT_MB10(iq2s, QT_IQ2_S, 10)
DEFINE_MOE_DN_BKT_MB10(iq3s, QT_IQ3_S, 10)
#undef DEFINE_MOE_DN_BKT_MB10

#define DEFINE_MOE_DN_BKT_BF16(SUFFIX, QT_ENUM) \
extern "C" __global__ void __launch_bounds__(128, 6) moe_down_bkt_bf16_##SUFFIX( \
    const uint8_t* __restrict__ wd, size_t ds, \
    const int32_t* __restrict__ as, const int32_t* __restrict__ bo, const int32_t* __restrict__ ba, \
    const int32_t* __restrict__ dna, const float* __restrict__ tw, const float* __restrict__ hb, \
    uint16_t* __restrict__ ob, int n_embd, int n_ff, size_t rbd, int max_m \
) { \
    moe_down_bucketed_write_q_impl<QT_ENUM, true>(wd, ds, as, bo, ba, dna, tw, hb, ob, n_embd, n_ff, rbd, max_m); \
}

DEFINE_MOE_DN_BKT_BF16(mxfp4, QT_MXFP4)
DEFINE_MOE_DN_BKT_BF16(q4k, QT_Q4_K)
DEFINE_MOE_DN_BKT_BF16(q5k, QT_Q5_K)
DEFINE_MOE_DN_BKT_BF16(q6k, QT_Q6_K)
#undef DEFINE_MOE_DN_BKT_BF16

// Vectorized uint4 BF16 top-k reduction accumulating into `moe_out[nt, n_embd]` (zero atomics).
// Launch: grid = (ceil(n_embd / (256 * 8)), nt, 1), block = 256.
extern "C" __global__ void moe_reduce_topk_bf16_add_f32(
    const uint16_t* __restrict__ out_bf16,
    float* __restrict__ moe_out,
    int n_embd,
    int top_k
) {
    int c0 = ((int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x) * 8;
    int t = (int)blockIdx.y;
    if (c0 + 8 <= n_embd) {
        float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        size_t base_t = (size_t)t * (size_t)top_k * (size_t)n_embd + (size_t)c0;
        for (int k = 0; k < top_k; ++k) {
            uint4 v4 = *(const uint4*)(out_bf16 + base_t + (size_t)k * (size_t)n_embd);
            uint32_t u[4] = {v4.x, v4.y, v4.z, v4.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                s[2 * j]     += __uint_as_float(u[j] << 16);
                s[2 * j + 1] += __uint_as_float(u[j] & 0xffff0000u);
            }
        }
        float* dst = moe_out + (size_t)t * (size_t)n_embd + (size_t)c0;
        float4 d0 = *(const float4*)dst;
        float4 d1 = *(const float4*)(dst + 4);
        *(float4*)dst       = make_float4(d0.x + s[0], d0.y + s[1], d0.z + s[2], d0.w + s[3]);
        *(float4*)(dst + 4) = make_float4(d1.x + s[4], d1.y + s[5], d1.z + s[6], d1.w + s[7]);
    } else {
        for (int r = c0; r < n_embd && r < c0 + 8; ++r) {
            float s = 0.0f;
            size_t base_t = (size_t)t * (size_t)top_k * (size_t)n_embd + (size_t)r;
            for (int k = 0; k < top_k; ++k) {
                uint32_t h = (uint32_t)out_bf16[base_t + (size_t)k * (size_t)n_embd];
                s += __uint_as_float(h << 16);
            }
            moe_out[(size_t)t * (size_t)n_embd + (size_t)r] += s;
        }
    }
}

// Deterministic reduction of `out_tmp[nt, top_k, n_embd]` -> `moe_out[nt, n_embd]` (skips CPU misses!).
// Launch: grid = (ceil(n_embd / 256), nt, 1), block = 256.
extern "C" __global__ void moe_reduce_topk_f32(
    const float* __restrict__ out_tmp,
    const int32_t* __restrict__ top_idx,
    const int32_t* __restrict__ exp_to_slot,
    float* __restrict__ moe_out,
    int n_embd,
    int top_k
) {
    int r = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int t = (int)blockIdx.y;
    if (r >= n_embd) return;
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        size_t flat = (size_t)t * (size_t)top_k + (size_t)k;
        int e = top_idx[flat];
        if (e >= 0 && exp_to_slot[e] >= 0) {
            sum += out_tmp[flat * (size_t)n_embd + (size_t)r];
        }
    }
    moe_out[(size_t)t * (size_t)n_embd + (size_t)r] = sum;
}

// Prefill bucketed down projection accumulating via atomicAdd directly into zeroed `moe_out[nt, n_embd]`.
// Launch: grid = (ceil(n_embd / 4), max_buckets, 1), block = 128.
// Set `max_m = 0x7fffffff` normally, or `7` when paired with `moe_wmma_down_bucketed_atomic_gfx12`.
extern "C" __global__ void moe_down_bucketed_atomic_f32(
    const uint8_t* __restrict__ w_down_gpu,
    size_t down_exp_stride,
    const int32_t* __restrict__ active_slots,
    const int32_t* __restrict__ bucket_offsets,
    const int32_t* __restrict__ bucket_assigns,
    const int32_t* __restrict__ d_n_active,
    const float* __restrict__ top_wts,
    const float* __restrict__ hidden_buf,
    float* __restrict__ moe_out,
    int n_embd,
    int n_ff,
    int top_k,
    size_t rb_d,
    int qt_d,
    int max_m
) {
    int b = (int)blockIdx.y;
    if (b >= *d_n_active) return;
    int start = bucket_offsets[b];
    int end = bucket_offsets[b + 1];
    int m = end - start;
    if (m <= 0 || m > max_m) return;

    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r = (int)blockIdx.x * 4 + warp;
    if (r >= n_embd) return;

    int slot = active_slots[b];
    const uint8_t* dr = w_down_gpu + (size_t)slot * down_exp_stride + (size_t)r * rb_d;

    for (int cs = start; cs < end; cs += 8) {
        int mc = min(8, end - cs);
        int flats[8];
        int toks[8];
        float wts[8];
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int mi = 0; mi < mc; ++mi) {
            int flat = bucket_assigns[cs + mi];
            flats[mi] = flat;
            toks[mi] = flat / top_k;
            wts[mi] = top_wts[flat];
        }
        for (int col8 = lane * 8; col8 < n_ff; col8 += 256) {
            float d8[8];
            unpack_quant_8_f32(qt_d, dr, col8, n_ff, d8);
            for (int mi = 0; mi < mc; ++mi) {
                const float* ht = hidden_buf + (size_t)flats[mi] * (size_t)n_ff + (size_t)col8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[mi] = fmaf(d8[j], ht[j], acc[mi]);
            }
        }
        for (int mi = 0; mi < mc; ++mi) {
            float s = warp_reduce_sum(acc[mi]);
            if (lane == 0) {
                atomicAdd(&moe_out[(size_t)toks[mi] * (size_t)n_embd + (size_t)r], wts[mi] * s);
            }
        }
    }
}

// Specialized coalesced half-warp MoE down projection + atomicAdd (`n_ff % 128 == 0`, `__shared__` LUT).
// Launch: grid = (ceil(n_embd / 16), max_buckets, 1), block = 128.
template <int QT, bool USE_LDS_LUT = true>
__device__ __forceinline__ void moe_down_bucketed_atomic_q_impl(
    const uint8_t* __restrict__ w_down_gpu,
    size_t down_exp_stride,
    const int32_t* __restrict__ active_slots,
    const int32_t* __restrict__ bucket_offsets,
    const int32_t* __restrict__ bucket_assigns,
    const int32_t* __restrict__ d_n_active,
    const float* __restrict__ top_wts,
    const float* __restrict__ hidden_buf,
    float* __restrict__ moe_out,
    int n_embd,
    int n_ff,
    int top_k,
    size_t rb_d,
    int max_m
) {
    int b = (int)blockIdx.y;
    if (b >= *d_n_active) return;
    int start = bucket_offsets[b];
    int end = bucket_offsets[b + 1];
    int m = end - start;
    if (m <= 0 || m > max_m) return;

    int tid = (int)threadIdx.x;
    const void* sh_lut = nullptr;
    if constexpr (USE_LDS_LUT && (QT == QT_IQ3_S || QT == QT_IQ3_XXS || QT == QT_IQ2_S || QT == QT_IQ2_XXS)) {
        __shared__ LutBuf<QT> sh_lut_stor;
        sh_lut = sh_lut_stor.init(tid);
        barrier_lds();
    }

    int warp = tid >> 5;
    int lane = tid & 31;
    int half_w = lane >> 4;
    int hlane = lane & 15;
    int r0 = (int)blockIdx.x * 16 + warp * 4 + half_w * 2;
    if (r0 >= n_embd) return;

    int slot = active_slots[b];
    const uint8_t* d_exp = w_down_gpu + (size_t)slot * down_exp_stride;

    if (m == 1) {
        int flat = bucket_assigns[start];
        int tok = flat / top_k;
        float wt = top_wts[flat];
        const float* h_base = hidden_buf + (size_t)flat * (size_t)n_ff;
        float acc[2] = {0.0f, 0.0f};
        for (int col8 = hlane * 8; col8 < n_ff; col8 += 128) {
            const float* ht = h_base + (size_t)col8;
            float4 h0 = *(const float4*)ht;
            float4 h1 = *(const float4*)(ht + 4);
            #pragma unroll
            for (int dr = 0; dr < 2; ++dr) {
                int r = r0 + dr;
                if (r < n_embd) {
                    float d8[8];
                    unpack_quant_8_ct<QT>(d_exp + (size_t)r * rb_d, col8, d8, sh_lut);
                    acc[dr] = fmaf(d8[0], h0.x, acc[dr]);
                    acc[dr] = fmaf(d8[1], h0.y, acc[dr]);
                    acc[dr] = fmaf(d8[2], h0.z, acc[dr]);
                    acc[dr] = fmaf(d8[3], h0.w, acc[dr]);
                    acc[dr] = fmaf(d8[4], h1.x, acc[dr]);
                    acc[dr] = fmaf(d8[5], h1.y, acc[dr]);
                    acc[dr] = fmaf(d8[6], h1.z, acc[dr]);
                    acc[dr] = fmaf(d8[7], h1.w, acc[dr]);
                }
            }
        }
        #pragma unroll
        for (int dr = 0; dr < 2; ++dr) {
            int r = r0 + dr;
            if (r < n_embd) {
                float s = half_warp_reduce_sum(acc[dr]);
                if (hlane == 0) atomicAdd(&moe_out[(size_t)tok * (size_t)n_embd + (size_t)r], wt * s);
            }
        }
        return;
    }
    if (m == 2) {
        int flat0 = bucket_assigns[start], flat1 = bucket_assigns[start + 1];
        int tok0 = flat0 / top_k, tok1 = flat1 / top_k;
        float wt0 = top_wts[flat0], wt1 = top_wts[flat1];
        const float* hb0 = hidden_buf + (size_t)flat0 * (size_t)n_ff;
        const float* hb1 = hidden_buf + (size_t)flat1 * (size_t)n_ff;
        float acc0[2] = {0.0f, 0.0f};
        float acc1[2] = {0.0f, 0.0f};
        for (int col8 = hlane * 8; col8 < n_ff; col8 += 128) {
            const float* ht0 = hb0 + (size_t)col8;
            const float* ht1 = hb1 + (size_t)col8;
            float4 a0 = *(const float4*)ht0, a1 = *(const float4*)(ht0 + 4);
            float4 b0 = *(const float4*)ht1, b1 = *(const float4*)(ht1 + 4);
            #pragma unroll
            for (int dr = 0; dr < 2; ++dr) {
                int r = r0 + dr;
                if (r < n_embd) {
                    float d8[8];
                    unpack_quant_8_ct<QT>(d_exp + (size_t)r * rb_d, col8, d8, sh_lut);
                    acc0[dr] = fmaf(d8[0], a0.x, acc0[dr]); acc1[dr] = fmaf(d8[0], b0.x, acc1[dr]);
                    acc0[dr] = fmaf(d8[1], a0.y, acc0[dr]); acc1[dr] = fmaf(d8[1], b0.y, acc1[dr]);
                    acc0[dr] = fmaf(d8[2], a0.z, acc0[dr]); acc1[dr] = fmaf(d8[2], b0.z, acc1[dr]);
                    acc0[dr] = fmaf(d8[3], a0.w, acc0[dr]); acc1[dr] = fmaf(d8[3], b0.w, acc1[dr]);
                    acc0[dr] = fmaf(d8[4], a1.x, acc0[dr]); acc1[dr] = fmaf(d8[4], b1.x, acc1[dr]);
                    acc0[dr] = fmaf(d8[5], a1.y, acc0[dr]); acc1[dr] = fmaf(d8[5], b1.y, acc1[dr]);
                    acc0[dr] = fmaf(d8[6], a1.z, acc0[dr]); acc1[dr] = fmaf(d8[6], b1.z, acc1[dr]);
                    acc0[dr] = fmaf(d8[7], a1.w, acc0[dr]); acc1[dr] = fmaf(d8[7], b1.w, acc1[dr]);
                }
            }
        }
        #pragma unroll
        for (int dr = 0; dr < 2; ++dr) {
            int r = r0 + dr;
            if (r < n_embd) {
                float s0 = half_warp_reduce_sum(acc0[dr]), s1 = half_warp_reduce_sum(acc1[dr]);
                if (hlane == 0) {
                    atomicAdd(&moe_out[(size_t)tok0 * (size_t)n_embd + (size_t)r], wt0 * s0);
                    atomicAdd(&moe_out[(size_t)tok1 * (size_t)n_embd + (size_t)r], wt1 * s1);
                }
            }
        }
        return;
    }

    for (int cs = start; cs < end; cs += 4) {
        int mc = min(4, end - cs);
        int flats[4];
        int toks[4];
        float wts[4];
        float acc[2][4];
        #pragma unroll
        for (int dr = 0; dr < 2; ++dr) {
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) acc[dr][mi] = 0.0f;
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            if (mi < mc) {
                int flat = bucket_assigns[cs + mi];
                flats[mi] = flat;
                toks[mi] = flat / top_k;
                wts[mi] = top_wts[flat];
            }
        }
        for (int col8 = hlane * 8; col8 < n_ff; col8 += 128) {
            float4 h0[4], h1[4];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                if (mi < mc) {
                    const float* ht = hidden_buf + (size_t)flats[mi] * (size_t)n_ff + (size_t)col8;
                    h0[mi] = *(const float4*)ht;
                    h1[mi] = *(const float4*)(ht + 4);
                }
            }
            #pragma unroll
            for (int dr = 0; dr < 2; ++dr) {
                int r = r0 + dr;
                if (r < n_embd) {
                    float d8[8];
                    unpack_quant_8_ct<QT>(d_exp + (size_t)r * rb_d, col8, d8, sh_lut);
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        if (mi < mc) {
                            acc[dr][mi] = fmaf(d8[0], h0[mi].x, acc[dr][mi]);
                            acc[dr][mi] = fmaf(d8[1], h0[mi].y, acc[dr][mi]);
                            acc[dr][mi] = fmaf(d8[2], h0[mi].z, acc[dr][mi]);
                            acc[dr][mi] = fmaf(d8[3], h0[mi].w, acc[dr][mi]);
                            acc[dr][mi] = fmaf(d8[4], h1[mi].x, acc[dr][mi]);
                            acc[dr][mi] = fmaf(d8[5], h1[mi].y, acc[dr][mi]);
                            acc[dr][mi] = fmaf(d8[6], h1[mi].z, acc[dr][mi]);
                            acc[dr][mi] = fmaf(d8[7], h1[mi].w, acc[dr][mi]);
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (int dr = 0; dr < 2; ++dr) {
            int r = r0 + dr;
            if (r < n_embd) {
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    if (mi < mc) {
                        float s = half_warp_reduce_sum(acc[dr][mi]);
                        if (hlane == 0) {
                            atomicAdd(&moe_out[(size_t)toks[mi] * (size_t)n_embd + (size_t)r], wts[mi] * s);
                        }
                    }
                }
            }
        }
    }
}

#define DEFINE_MOE_DN_BKT_A(SUFFIX, QT_ENUM) \
extern "C" __global__ void __launch_bounds__(128, 6) moe_down_bkt_a_##SUFFIX( \
    const uint8_t* __restrict__ wd, size_t ds, \
    const int32_t* __restrict__ as, const int32_t* __restrict__ bo, const int32_t* __restrict__ ba, \
    const int32_t* __restrict__ dna, const float* __restrict__ tw, const float* __restrict__ hb, \
    float* __restrict__ mo, int n_embd, int n_ff, int top_k, size_t rbd, int max_m \
) { \
    moe_down_bucketed_atomic_q_impl<QT_ENUM>(wd, ds, as, bo, ba, dna, tw, hb, mo, n_embd, n_ff, top_k, rbd, max_m); \
}

DEFINE_MOE_DN_BKT_A(iq3s, QT_IQ3_S)
DEFINE_MOE_DN_BKT_A(iq4nl, QT_IQ4_NL)
DEFINE_MOE_DN_BKT_A(iq4xs, QT_IQ4_XS)
DEFINE_MOE_DN_BKT_A(q2_0, QT_Q2_0)
DEFINE_MOE_DN_BKT_A(iq3xxs, QT_IQ3_XXS)
DEFINE_MOE_DN_BKT_A(iq2s, QT_IQ2_S)
DEFINE_MOE_DN_BKT_A(iq2xxs, QT_IQ2_XXS)
DEFINE_MOE_DN_BKT_A(iq2xs, QT_IQ2_XS)
DEFINE_MOE_DN_BKT_A(mxfp4, QT_MXFP4)
DEFINE_MOE_DN_BKT_A(q4k, QT_Q4_K)
DEFINE_MOE_DN_BKT_A(q5k, QT_Q5_K)
DEFINE_MOE_DN_BKT_A(q6k, QT_Q6_K)
#undef DEFINE_MOE_DN_BKT_A

// RDNA4 gfx1201 Wave32 BF16 WMMA MoE down projection + atomicAdd for buckets with `m >= min_m`.
// Launch: grid = (ceil(n_embd / 32), max_buckets, 1), block = 128 (`BM=32, BN=32, BK=32`).
extern "C" __global__ void moe_wmma_down_bucketed_atomic_gfx12(
    const uint8_t* __restrict__ w_down_gpu,
    size_t down_exp_stride,
    const int32_t* __restrict__ active_slots,
    const int32_t* __restrict__ bucket_offsets,
    const int32_t* __restrict__ bucket_assigns,
    const int32_t* __restrict__ d_n_active,
    const float* __restrict__ top_wts,
    const float* __restrict__ hidden_buf,
    float* __restrict__ moe_out,
    int n_embd,
    int n_ff,
    int top_k,
    size_t rb_d,
    int qt_d,
    int min_m
) {
    int b = (int)blockIdx.y;
    if (b >= *d_n_active) return;
    int start = bucket_offsets[b];
    int end = bucket_offsets[b + 1];
    int m = end - start;
    int c0 = (int)blockIdx.z * 32;
    if (m < min_m || c0 >= m) return;

    __shared__ union {
        struct {
            __bf16 d[32][36];
            __bf16 h[32][36];
        } s;
        float out[32][33];
    } sh;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int r_in = tid >> 2;
    int sub8 = tid & 3;
    int row_global = (int)blockIdx.x * 32 + r_in;

    int slot = active_slots[b];
    const uint8_t* dr = (row_global < n_embd)
        ? (w_down_gpu + (size_t)slot * down_exp_stride + (size_t)row_global * rb_d)
        : nullptr;

    int m_base = (wid >> 1) * 16;
    int n_base = (wid & 1) * 16;
    int mn = lane & 15;
    int k_lane_off = (lane >> 4) * 8;
    __bf16 zero_bf = f32_to_bf16_rtne(0.0f);

    f32x8 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const float* h_row = nullptr;
    float h_wt = 0.0f;
    if (c0 + r_in < m) {
        int flat = bucket_assigns[start + c0 + r_in];
        h_row = hidden_buf + (size_t)flat * (size_t)n_ff;
        h_wt = top_wts[flat];
    }

    for (int k0 = 0; k0 < n_ff; k0 += 32) {
        int col = k0 + sub8 * 8;
        if (dr && col < n_ff) {
            __bf16 tmp8[8];
            unpack_quant_8_bf16(qt_d, dr, col, n_ff, tmp8);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh.s.d[r_in][sub8 * 8 + j] = tmp8[j];
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh.s.d[r_in][sub8 * 8 + j] = zero_bf;
        }
        if (h_row && col < n_ff) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                sh.s.h[r_in][sub8 * 8 + j] = f32_to_bf16_rtne(h_row[col + j] * h_wt);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh.s.h[r_in][sub8 * 8 + j] = zero_bf;
        }
        barrier_lds();

        if (c0 + n_base < m) {
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                bf16x8 d_frag, h_frag;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    d_frag[i] = sh.s.d[m_base + mn][ks + k_lane_off + i];
                    h_frag[i] = sh.s.h[n_base + mn][ks + k_lane_off + i];
                }
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(d_frag, h_frag, acc);
            }
        }
        barrier_lds();
    }

    {
        int col_b = m_base + (lane >> 4) * 8;
        int row_l = n_base + (lane & 15);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sh.out[row_l][col_b + i] = acc[i];
        }
    }
    barrier_lds();

    int t_grp = tid >> 5;
    int col_rel = tid & 31;
    int r = (int)blockIdx.x * 32 + col_rel;
    #pragma unroll
    for (int t_off = t_grp; t_off < 32; t_off += 4) {
        int m_in = c0 + t_off;
        if (m_in < m && r < n_embd) {
            int tok = bucket_assigns[start + m_in] / top_k;
            atomicAdd(&moe_out[(size_t)tok * (size_t)n_embd + (size_t)r], sh.out[t_off][col_rel]);
        }
    }
}

#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
template <int QT>
__device__ __forceinline__ void moe_wmma_down_iu8_4bit_impl(
    const uint8_t* __restrict__ w_down_gpu,
    size_t down_exp_stride,
    const int32_t* __restrict__ active_slots,
    const int32_t* __restrict__ bucket_offsets,
    const int32_t* __restrict__ bucket_assigns,
    const int32_t* __restrict__ d_n_active,
    const float* __restrict__ top_wts,
    const float* __restrict__ hidden_buf,
    float* __restrict__ moe_out,
    int n_embd,
    int n_ff,
    int top_k,
    size_t rb_d,
    int min_m
) {
    int b = (int)blockIdx.y;
    if (b >= *d_n_active) return;
    int start = bucket_offsets[b];
    int end = bucket_offsets[b + 1];
    int m = end - start;
    int c0 = (int)blockIdx.z * 128;
    if (m < min_m || c0 >= m) return;
    bool has_t1 = (c0 + 64 < m);

    __shared__ union {
        struct {
            int2_v d[64][5];
            int2_v h0[64][5];
            int2_v h1[64][5];
            float ds[64];
            float hs0[64][2];
            float hs1[64][2];
        } s;
        float out[64][64];
    } sh;
    static_assert(sizeof(sh) <= 16384, "RDNA4 4-WG/WGP LDS limit exceeded");

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int r_in = tid >> 2;
    int sub8 = tid & 3;
    int row_global = (int)blockIdx.x * 64 + r_in;

    int slot = active_slots[b];
    const uint8_t* dr = (row_global < n_embd)
        ? (w_down_gpu + (size_t)slot * down_exp_stride + (size_t)row_global * rb_d)
        : nullptr;

    int m_base = (wid >> 1) * 16;
    int n_base = (wid & 1) * 32;
    int mn = lane & 15;
    int kh = lane >> 4;
    int t_grp = tid >> 6;
    int col_rel = tid & 63;
    int r = (int)blockIdx.x * 64 + col_rel;
    int col_b = m_base + kh * 8;

    f32x8 acc[2][2];
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        acc[t][0] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        acc[t][1] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    const float* h_row0 = nullptr;
    float h_wt0 = 0.0f;
    if (c0 + r_in < m) {
        int flat = bucket_assigns[start + c0 + r_in];
        h_row0 = hidden_buf + (size_t)flat * (size_t)n_ff;
        h_wt0 = top_wts[flat];
    }
    const float* h_row1 = nullptr;
    float h_wt1 = 0.0f;
    if (c0 + 64 + r_in < m) {
        int flat = bucket_assigns[start + c0 + 64 + r_in];
        h_row1 = hidden_buf + (size_t)flat * (size_t)n_ff;
        h_wt1 = top_wts[flat];
    }
    if (!dr) {
        sh.s.d[r_in][sub8] = {0, 0};
        if (sub8 == 0) sh.s.ds[r_in] = 0.0f;
    }
    if (!h_row0) {
        sh.s.h0[r_in][sub8] = {0, 0};
        if ((sub8 & 1) == 0) sh.s.hs0[r_in][sub8 >> 1] = 0.0f;
    }
    if (has_t1 && !h_row1) {
        sh.s.h1[r_in][sub8] = {0, 0};
        if ((sub8 & 1) == 0) sh.s.hs1[r_in][sub8 >> 1] = 0.0f;
    }

    for (int k0 = 0; k0 < n_ff; k0 += 32) {
        int col = k0 + sub8 * 8;
        if (dr) {
            float ds_v = 0.0f;
            sh.s.d[r_in][sub8] = unpack_4bit_8_i8_ct<QT>(dr, k0, sub8, ds_v);
            if (sub8 == 0) sh.s.ds[r_in] = ds_v;
        }
        if (h_row0) {
            float hs_v = 0.0f;
            sh.s.h0[r_in][sub8] = quant_act16_sub8_i8(h_row0 + col, h_wt0, sub8, hs_v);
            if ((sub8 & 1) == 0) sh.s.hs0[r_in][sub8 >> 1] = hs_v;
        }
        if (has_t1 && h_row1) {
            float hs_v = 0.0f;
            sh.s.h1[r_in][sub8] = quant_act16_sub8_i8(h_row1 + col, h_wt1, sub8, hs_v);
            if ((sub8 & 1) == 0) sh.s.hs1[r_in][sub8 >> 1] = hs_v;
        }
        barrier_lds();

        int2_v d_f0 = sh.s.d[m_base + mn][kh];
        int2_v d_f1 = sh.s.d[m_base + mn][2 + kh];
        float ds_r[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) ds_r[i] = sh.s.ds[col_b + i];

        if (c0 + n_base < m) {
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                if (c0 + n_base + ns * 16 < m) {
                    int n_col = n_base + ns * 16 + mn;
                    int2_v h_f0 = sh.s.h0[n_col][kh];
                    int2_v h_f1 = sh.s.h0[n_col][2 + kh];
                    int8_v dot0 = {0, 0, 0, 0, 0, 0, 0, 0};
                    int8_v dot1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    dot0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, d_f0, true, h_f0, dot0, false);
                    dot1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, d_f1, true, h_f1, dot1, false);
                    float hs0 = sh.s.hs0[n_col][0];
                    float hs1 = sh.s.hs0[n_col][1];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[0][ns][i] = fmaf((float)dot0[i] * hs0 + (float)dot1[i] * hs1, ds_r[i], acc[0][ns][i]);
                    }
                }
            }
        }
        if (has_t1 && c0 + 64 + n_base < m) {
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                if (c0 + 64 + n_base + ns * 16 < m) {
                    int n_col = n_base + ns * 16 + mn;
                    int2_v h_f0 = sh.s.h1[n_col][kh];
                    int2_v h_f1 = sh.s.h1[n_col][2 + kh];
                    int8_v dot0 = {0, 0, 0, 0, 0, 0, 0, 0};
                    int8_v dot1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    dot0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, d_f0, true, h_f0, dot0, false);
                    dot1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, d_f1, true, h_f1, dot1, false);
                    float hs0 = sh.s.hs1[n_col][0];
                    float hs1 = sh.s.hs1[n_col][1];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[1][ns][i] = fmaf((float)dot0[i] * hs0 + (float)dot1[i] * hs1, ds_r[i], acc[1][ns][i]);
                    }
                }
            }
        }
        barrier_lds();
    }

    #pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
        int tc0 = c0 + tile * 64;
        if (tc0 >= m) break;
        if (tile > 0) barrier_lds();
        #pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            int row_t = n_base + ns * 16 + mn;
            int swz_mask = row_t & 31;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sh.out[row_t][(col_b + i) ^ swz_mask] = acc[tile][ns][i];
            }
        }
        barrier_lds();
        int m_tile = min(64, m - tc0);
        if (r < n_embd) {
            if (m_tile == 64) {
                #pragma unroll 4
                for (int step = 0; step < 16; ++step) {
                    int t_off = ((step * 4 + t_grp) + (b * 4)) & 63;
                    int flat_v = bucket_assigns[start + tc0 + t_off];
                    int tok = (top_k == 10) ? (int)((uint32_t)flat_v / 10u) : (flat_v / top_k);
                    atomicAdd(&moe_out[(size_t)tok * (size_t)n_embd + (size_t)r], sh.out[t_off][col_rel ^ (t_off & 31)]);
                }
            } else {
                for (int t_off = t_grp; t_off < m_tile; t_off += 4) {
                    int flat_v = bucket_assigns[start + tc0 + t_off];
                    int tok = (top_k == 10) ? (int)((uint32_t)flat_v / 10u) : (flat_v / top_k);
                    atomicAdd(&moe_out[(size_t)tok * (size_t)n_embd + (size_t)r], sh.out[t_off][col_rel ^ (t_off & 31)]);
                }
            }
        }
    }
}
#endif

#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
// Native RDNA4 64x64 FP8 E4M3 WMMA MoE down projection + atomicAdd (`MXFP4`, `Q4_K`, `Q5_K`, `Q6_K`).
template <int QT, bool WRITE_BF16 = false>
__device__ __forceinline__ void moe_wmma_down_fp8_impl(
    const uint8_t* __restrict__ w_down_gpu,
    size_t down_exp_stride,
    const int32_t* __restrict__ active_slots,
    const int32_t* __restrict__ bucket_offsets,
    const int32_t* __restrict__ bucket_assigns,
    const int32_t* __restrict__ d_n_active,
    const float* __restrict__ top_wts,
    const float* __restrict__ hidden_buf,
    void* __restrict__ out_v,
    int n_embd,
    int n_ff,
    int top_k,
    size_t rb_d,
    int min_m
) {
    int b = (int)blockIdx.y;
    if (b >= *d_n_active) return;
    int start = bucket_offsets[b];
    int end = bucket_offsets[b + 1];
    int m = end - start;
    int c0 = (int)blockIdx.z * 128;
    if (m < min_m || c0 >= m) return;
    bool has_t1 = (c0 + 64 < m);

    __shared__ union {
        struct {
            int2_v d[64][5];
            int2_v h0[64][5];
            int2_v h1[64][5];
            float ds[64];
            float hs0[64];
            float hs1[64];
        } s;
        float out[64][64];
    } sh;
    static_assert(sizeof(sh) <= 16384, "RDNA4 4-WG/WGP LDS limit exceeded");

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int r_in = tid >> 2;
    int sub8 = tid & 3;
    int row_global = (int)blockIdx.x * 64 + r_in;

    int slot = active_slots[b];
    const uint8_t* dr = (row_global < n_embd)
        ? (w_down_gpu + (size_t)slot * down_exp_stride + (size_t)row_global * rb_d)
        : nullptr;

    int m_base = (wid >> 1) * 16;
    int n_base = (wid & 1) * 32;
    int mn = lane & 15;
    int kh = lane >> 4;
    int t_grp = tid >> 6;
    int col_rel = tid & 63;
    int r = (int)blockIdx.x * 64 + col_rel;
    int col_b = m_base + kh * 8;

    f32x8 acc[2][2];
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        acc[t][0] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        acc[t][1] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    const float* h_row0 = nullptr;
    float h_wt0 = 0.0f;
    if (c0 + r_in < m) {
        int flat = bucket_assigns[start + c0 + r_in];
        h_row0 = hidden_buf + (size_t)flat * (size_t)n_ff;
        h_wt0 = top_wts[flat];
    }
    const float* h_row1 = nullptr;
    float h_wt1 = 0.0f;
    if (c0 + 64 + r_in < m) {
        int flat = bucket_assigns[start + c0 + 64 + r_in];
        h_row1 = hidden_buf + (size_t)flat * (size_t)n_ff;
        h_wt1 = top_wts[flat];
    }
    if (!dr) {
        sh.s.d[r_in][sub8] = {0, 0};
        if (sub8 == 0) sh.s.ds[r_in] = 0.0f;
    }
    if (!h_row0) {
        sh.s.h0[r_in][sub8] = {0, 0};
        if (sub8 == 0) sh.s.hs0[r_in] = 0.0f;
    }
    if (has_t1 && !h_row1) {
        sh.s.h1[r_in][sub8] = {0, 0};
        if (sub8 == 0) sh.s.hs1[r_in] = 0.0f;
    }

    for (int k0 = 0; k0 < n_ff; k0 += 32) {
        int col = k0 + sub8 * 8;
        if (dr) {
            float ds_v = 0.0f;
            if constexpr (QT == QT_MXFP4) {
                sh.s.d[r_in][sub8] = unpack_mxfp4_8_e4m3(dr, k0, sub8, ds_v);
            } else {
                sh.s.d[r_in][sub8] = unpack_quant_8_fp8_ct<QT>(dr, k0, sub8, ds_v);
            }
            if (sub8 == 0) sh.s.ds[r_in] = ds_v;
        }
        if (h_row0) {
            float hs_v = 0.0f;
            sh.s.h0[r_in][sub8] = quant_act32_sub8_fp8(h_row0 + col, h_wt0, sub8, hs_v);
            if (sub8 == 0) sh.s.hs0[r_in] = hs_v;
        }
        if (has_t1 && h_row1) {
            float hs_v = 0.0f;
            sh.s.h1[r_in][sub8] = quant_act32_sub8_fp8(h_row1 + col, h_wt1, sub8, hs_v);
            if (sub8 == 0) sh.s.hs1[r_in] = hs_v;
        }
        barrier_lds();

        int2_v d_f0 = sh.s.d[m_base + mn][kh];
        int2_v d_f1 = sh.s.d[m_base + mn][2 + kh];
        float ds_r[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) ds_r[i] = sh.s.ds[col_b + i];

        if (c0 + n_base < m) {
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                if (c0 + n_base + ns * 16 < m) {
                    int n_col = n_base + ns * 16 + mn;
                    int2_v h_f0 = sh.s.h0[n_col][kh];
                    int2_v h_f1 = sh.s.h0[n_col][2 + kh];
                    f32x8 dot = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    dot = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(d_f0, h_f0, dot);
                    dot = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(d_f1, h_f1, dot);
                    float hs = sh.s.hs0[n_col];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[0][ns][i] = fmaf(dot[i], ds_r[i] * hs, acc[0][ns][i]);
                    }
                }
            }
        }
        if (has_t1 && c0 + 64 + n_base < m) {
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                if (c0 + 64 + n_base + ns * 16 < m) {
                    int n_col = n_base + ns * 16 + mn;
                    int2_v h_f0 = sh.s.h1[n_col][kh];
                    int2_v h_f1 = sh.s.h1[n_col][2 + kh];
                    f32x8 dot = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    dot = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(d_f0, h_f0, dot);
                    dot = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(d_f1, h_f1, dot);
                    float hs = sh.s.hs1[n_col];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[1][ns][i] = fmaf(dot[i], ds_r[i] * hs, acc[1][ns][i]);
                    }
                }
            }
        }
        barrier_lds();
    }

    #pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
        int tc0 = c0 + tile * 64;
        if (tc0 >= m) break;
        if (tile > 0) barrier_lds();
        #pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            int row_t = n_base + ns * 16 + mn;
            int swz_mask = row_t & 31;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sh.out[row_t][(col_b + i) ^ swz_mask] = acc[tile][ns][i];
            }
        }
        barrier_lds();
        int m_tile = min(64, m - tc0);
        if (r < n_embd) {
            if constexpr (WRITE_BF16) {
                __bf16* out_bf16 = (__bf16*)out_v;
                for (int t_off = t_grp; t_off < m_tile; t_off += 4) {
                    int flat_v = bucket_assigns[start + tc0 + t_off];
                    out_bf16[(size_t)flat_v * (size_t)n_embd + (size_t)r] =
                        f32_to_bf16_rtne(sh.out[t_off][col_rel ^ (t_off & 31)]);
                }
            } else {
                float* moe_out = (float*)out_v;
                if (m_tile == 64) {
                    #pragma unroll 4
                    for (int step = 0; step < 16; ++step) {
                        int t_off = ((step * 4 + t_grp) + (b * 4)) & 63;
                        int flat_v = bucket_assigns[start + tc0 + t_off];
                        int tok = (top_k == 10) ? (int)((uint32_t)flat_v / 10u) : (flat_v / top_k);
                        atomicAdd(&moe_out[(size_t)tok * (size_t)n_embd + (size_t)r], sh.out[t_off][col_rel ^ (t_off & 31)]);
                    }
                } else {
                    for (int t_off = t_grp; t_off < m_tile; t_off += 4) {
                        int flat_v = bucket_assigns[start + tc0 + t_off];
                        int tok = (top_k == 10) ? (int)((uint32_t)flat_v / 10u) : (flat_v / top_k);
                        atomicAdd(&moe_out[(size_t)tok * (size_t)n_embd + (size_t)r], sh.out[t_off][col_rel ^ (t_off & 31)]);
                    }
                }
            }
        }
    }
}

#define DEFINE_MOE_WMMA_DN_BF16(SUFFIX, QT_ENUM) \
extern "C" __global__ void moe_wmma_dn_bf16_##SUFFIX( \
    const uint8_t* __restrict__ wd, size_t ds, \
    const int32_t* __restrict__ as, const int32_t* __restrict__ bo, const int32_t* __restrict__ ba, \
    const int32_t* __restrict__ dna, const float* __restrict__ tw, const float* __restrict__ hb, \
    uint16_t* __restrict__ ob, int n_embd, int n_ff, int top_k, size_t rbd, int min_m \
) { moe_wmma_down_fp8_impl<QT_ENUM, true>(wd, ds, as, bo, ba, dna, tw, hb, ob, n_embd, n_ff, top_k, rbd, min_m); }

DEFINE_MOE_WMMA_DN_BF16(mxfp4, QT_MXFP4)
DEFINE_MOE_WMMA_DN_BF16(q4k, QT_Q4_K)
DEFINE_MOE_WMMA_DN_BF16(q5k, QT_Q5_K)
DEFINE_MOE_WMMA_DN_BF16(q6k, QT_Q6_K)
#undef DEFINE_MOE_WMMA_DN_BF16
#endif

// Specialized RDNA4 64x64 BF16 WMMA MoE down projection + atomicAdd (`block = 256`, `n_ff % 32 == 0`).
template <int QT>
__device__ __forceinline__ void moe_wmma_down_q_impl(
    const uint8_t* __restrict__ w_down_gpu,
    size_t down_exp_stride,
    const int32_t* __restrict__ active_slots,
    const int32_t* __restrict__ bucket_offsets,
    const int32_t* __restrict__ bucket_assigns,
    const int32_t* __restrict__ d_n_active,
    const float* __restrict__ top_wts,
    const float* __restrict__ hidden_buf,
    float* __restrict__ moe_out,
    int n_embd,
    int n_ff,
    int top_k,
    size_t rb_d,
    int min_m
) {
    // Route MXFP4 and K-quants (`Q4_K`, `Q5_K`, `Q6_K`) to 2x-throughput native FP8 E4M3 WMMA;
    // keep unclamped IQ4_NL / IQ4_XS down on BF16 WMMA so Qwen3.8 blk.17 rel_l2 stays < 6.0e-3.
    if constexpr (QT == QT_MXFP4 || QT == QT_Q4_K || QT == QT_Q5_K || QT == QT_Q6_K) {
#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
        moe_wmma_down_fp8_impl<QT>(
            w_down_gpu, down_exp_stride, active_slots, bucket_offsets, bucket_assigns, d_n_active,
            top_wts, hidden_buf, moe_out, n_embd, n_ff, top_k, rb_d, min_m
        );
        return;
#endif
    }
    int b = (int)blockIdx.y;
    if (b >= *d_n_active) return;
    int start = bucket_offsets[b];
    int end = bucket_offsets[b + 1];
    int m = end - start;
    int c0 = (int)blockIdx.z * 128;
    if (m < min_m || c0 >= m) return;
    bool has_t1 = (c0 + 64 < m);

    __shared__ union {
        struct {
            __bf16 d[64][36];
            __bf16 h0[64][36];
            __bf16 h1[64][36];
            LutBuf<(QT == QT_IQ2_S ? -1 : QT)> lut;
        } s;
        float out[64][64];
    } sh;
    static_assert(sizeof(sh) <= 16384, "RDNA4 4-WG/WGP LDS limit exceeded");

    int tid = (int)threadIdx.x;
    const void* sh_lut = sh.s.lut.init(tid, 256);
    if (QT == QT_IQ3_S || QT == QT_IQ3_XXS || QT == QT_IQ2_XXS) barrier_lds();

    int wid = tid >> 5;
    int lane = tid & 31;
    int r_in = tid >> 2;
    int sub8 = tid & 3;
    int row_global = (int)blockIdx.x * 64 + r_in;

    int slot = active_slots[b];
    const uint8_t* dr = (row_global < n_embd)
        ? (w_down_gpu + (size_t)slot * down_exp_stride + (size_t)row_global * rb_d)
        : nullptr;

    int m_base = (wid >> 1) * 16;
    int n_base = (wid & 1) * 32;
    int mn = lane & 15;
    int k_lane_off = (lane >> 4) * 8;
    __bf16 zero_bf = f32_to_bf16_rtne(0.0f);

    int t_grp = tid >> 6;
    int col_rel = tid & 63;
    int r = (int)blockIdx.x * 64 + col_rel;
    int col_b = m_base + (lane >> 4) * 8;
    int m_lo = lane & 15;

    f32x8 acc[2][2];
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        acc[t][0] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        acc[t][1] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    const float* h_row0 = nullptr;
    float h_wt0 = 0.0f;
    if (c0 + r_in < m) {
        int flat = bucket_assigns[start + c0 + r_in];
        h_row0 = hidden_buf + (size_t)flat * (size_t)n_ff;
        h_wt0 = top_wts[flat];
    }
    const float* h_row1 = nullptr;
    float h_wt1 = 0.0f;
    if (c0 + 64 + r_in < m) {
        int flat = bucket_assigns[start + c0 + 64 + r_in];
        h_row1 = hidden_buf + (size_t)flat * (size_t)n_ff;
        h_wt1 = top_wts[flat];
    }
    if (!h_row0) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) sh.s.h0[r_in][sub8 * 8 + j] = zero_bf;
    }
    if (has_t1 && !h_row1) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) sh.s.h1[r_in][sub8 * 8 + j] = zero_bf;
    }

    for (int k0 = 0; k0 < n_ff; k0 += 32) {
        int col = k0 + sub8 * 8;
        if (dr) {
            __bf16 tmp8[8];
            unpack_quant_8_bf16_ct<QT>(dr, col, tmp8, sh_lut);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh.s.d[r_in][sub8 * 8 + j] = tmp8[j];
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh.s.d[r_in][sub8 * 8 + j] = zero_bf;
        }
        if (h_row0) {
            const float* hp = h_row0 + col;
            float4 h0 = *(const float4*)hp;
            float4 h1 = *(const float4*)(hp + 4);
            sh.s.h0[r_in][sub8 * 8 + 0] = f32_to_bf16_rtne(h0.x * h_wt0);
            sh.s.h0[r_in][sub8 * 8 + 1] = f32_to_bf16_rtne(h0.y * h_wt0);
            sh.s.h0[r_in][sub8 * 8 + 2] = f32_to_bf16_rtne(h0.z * h_wt0);
            sh.s.h0[r_in][sub8 * 8 + 3] = f32_to_bf16_rtne(h0.w * h_wt0);
            sh.s.h0[r_in][sub8 * 8 + 4] = f32_to_bf16_rtne(h1.x * h_wt0);
            sh.s.h0[r_in][sub8 * 8 + 5] = f32_to_bf16_rtne(h1.y * h_wt0);
            sh.s.h0[r_in][sub8 * 8 + 6] = f32_to_bf16_rtne(h1.z * h_wt0);
            sh.s.h0[r_in][sub8 * 8 + 7] = f32_to_bf16_rtne(h1.w * h_wt0);
        }
        if (has_t1 && h_row1) {
            const float* hp = h_row1 + col;
            float4 h0 = *(const float4*)hp;
            float4 h1 = *(const float4*)(hp + 4);
            sh.s.h1[r_in][sub8 * 8 + 0] = f32_to_bf16_rtne(h0.x * h_wt1);
            sh.s.h1[r_in][sub8 * 8 + 1] = f32_to_bf16_rtne(h0.y * h_wt1);
            sh.s.h1[r_in][sub8 * 8 + 2] = f32_to_bf16_rtne(h0.z * h_wt1);
            sh.s.h1[r_in][sub8 * 8 + 3] = f32_to_bf16_rtne(h0.w * h_wt1);
            sh.s.h1[r_in][sub8 * 8 + 4] = f32_to_bf16_rtne(h1.x * h_wt1);
            sh.s.h1[r_in][sub8 * 8 + 5] = f32_to_bf16_rtne(h1.y * h_wt1);
            sh.s.h1[r_in][sub8 * 8 + 6] = f32_to_bf16_rtne(h1.z * h_wt1);
            sh.s.h1[r_in][sub8 * 8 + 7] = f32_to_bf16_rtne(h1.w * h_wt1);
        }
        barrier_lds();

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            bf16x8 d_frag;
            #pragma unroll
            for (int i = 0; i < 8; ++i) d_frag[i] = sh.s.d[m_base + mn][ks + k_lane_off + i];
            if (c0 + n_base < m) {
                #pragma unroll
                for (int ns = 0; ns < 2; ++ns) {
                    if (c0 + n_base + ns * 16 < m) {
                        bf16x8 h_frag;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            h_frag[i] = sh.s.h0[n_base + ns * 16 + mn][ks + k_lane_off + i];
                        }
                        acc[0][ns] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(d_frag, h_frag, acc[0][ns]);
                    }
                }
            }
            if (has_t1 && c0 + 64 + n_base < m) {
                #pragma unroll
                for (int ns = 0; ns < 2; ++ns) {
                    if (c0 + 64 + n_base + ns * 16 < m) {
                        bf16x8 h_frag;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            h_frag[i] = sh.s.h1[n_base + ns * 16 + mn][ks + k_lane_off + i];
                        }
                        acc[1][ns] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(d_frag, h_frag, acc[1][ns]);
                    }
                }
            }
        }
        barrier_lds();
    }

    #pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
        int tc0 = c0 + tile * 64;
        if (tc0 >= m) break;
        if (tile > 0) barrier_lds();
        #pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            int row_t = n_base + ns * 16 + m_lo;
            int swz_mask = row_t & 31;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sh.out[row_t][(col_b + i) ^ swz_mask] = acc[tile][ns][i];
            }
        }
        barrier_lds();
        int m_tile = min(64, m - tc0);
        if (r < n_embd) {
            if (m_tile == 64) {
                #pragma unroll 4
                for (int step = 0; step < 16; ++step) {
                    int t_off = ((step * 4 + t_grp) + (b * 4)) & 63;
                    int flat_v = bucket_assigns[start + tc0 + t_off];
                    int tok = (top_k == 10) ? (int)((uint32_t)flat_v / 10u) : (flat_v / top_k);
                    atomicAdd(&moe_out[(size_t)tok * (size_t)n_embd + (size_t)r], sh.out[t_off][col_rel ^ (t_off & 31)]);
                }
            } else {
                for (int t_off = t_grp; t_off < m_tile; t_off += 4) {
                    int flat_v = bucket_assigns[start + tc0 + t_off];
                    int tok = (top_k == 10) ? (int)((uint32_t)flat_v / 10u) : (flat_v / top_k);
                    atomicAdd(&moe_out[(size_t)tok * (size_t)n_embd + (size_t)r], sh.out[t_off][col_rel ^ (t_off & 31)]);
                }
            }
        }
    }
}

#define DEFINE_MOE_WMMA_DN(SUFFIX, QT) \
extern "C" __global__ __launch_bounds__(256) void moe_wmma_dn_##SUFFIX( \
    const uint8_t* __restrict__ wd, size_t ds, const int32_t* __restrict__ as, \
    const int32_t* __restrict__ bo, const int32_t* __restrict__ ba, \
    const int32_t* __restrict__ dna, const float* __restrict__ tw, const float* __restrict__ hb, \
    float* __restrict__ mo, int ne, int nf, int tk, size_t rbd, int mm \
) { moe_wmma_down_q_impl<QT>(wd, ds, as, bo, ba, dna, tw, hb, mo, ne, nf, tk, rbd, mm); }

DEFINE_MOE_WMMA_DN(iq4nl, QT_IQ4_NL)
DEFINE_MOE_WMMA_DN(iq4xs, QT_IQ4_XS)
DEFINE_MOE_WMMA_DN(q2_0, QT_Q2_0)
DEFINE_MOE_WMMA_DN(iq3s, QT_IQ3_S)
DEFINE_MOE_WMMA_DN(iq3xxs, QT_IQ3_XXS)
DEFINE_MOE_WMMA_DN(iq2s, QT_IQ2_S)
DEFINE_MOE_WMMA_DN(iq2xxs, QT_IQ2_XXS)
DEFINE_MOE_WMMA_DN(iq2xs, QT_IQ2_XS)
DEFINE_MOE_WMMA_DN(mxfp4, QT_MXFP4)
DEFINE_MOE_WMMA_DN(q4k, QT_Q4_K)
DEFINE_MOE_WMMA_DN(q5k, QT_Q5_K)
DEFINE_MOE_WMMA_DN(q6k, QT_Q6_K)
#undef DEFINE_MOE_WMMA_DN

// Batched greedy argmax over `logits[nt, vocab_size]`. Launch: grid = (nt, 1, 1), block = 1024.
extern "C" __global__ void argmax_batch_f32(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    int vocab_size
) {
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    const float* row = logits + (size_t)t * (size_t)vocab_size;

    float best_v = -1e30f;
    int best_i = vocab_size;
    if ((vocab_size & 3) == 0) {
        const float4* row4 = (const float4*)row;
        int n4 = vocab_size >> 2;
        for (int i4 = tid; i4 < n4; i4 += (int)blockDim.x) {
            float4 v4 = row4[i4];
            int base = i4 << 2;
            if (v4.x > best_v || (v4.x == best_v && base < best_i)) { best_v = v4.x; best_i = base; }
            if (v4.y > best_v || (v4.y == best_v && base + 1 < best_i)) { best_v = v4.y; best_i = base + 1; }
            if (v4.z > best_v || (v4.z == best_v && base + 2 < best_i)) { best_v = v4.z; best_i = base + 2; }
            if (v4.w > best_v || (v4.w == best_v && base + 3 < best_i)) { best_v = v4.w; best_i = base + 3; }
        }
    } else {
        for (int i = tid; i < vocab_size; i += (int)blockDim.x) {
            float v = row[i];
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(best_v, off, 32);
        int oi = __shfl_xor(best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sh_v[32];
    __shared__ int32_t sh_i[32];
    if (lane == 0) {
        sh_v[wid] = best_v;
        sh_i[wid] = best_i;
    }
    barrier_lds();
    if (wid == 0) {
        int n_warps = (int)blockDim.x >> 5;
        float gv = (lane < n_warps) ? sh_v[lane] : -1e30f;
        int gi = (lane < n_warps) ? sh_i[lane] : vocab_size;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(gv, off, 32);
            int oi = __shfl_xor(gi, off, 32);
            if (ov > gv || (ov == gv && oi < gi)) {
                gv = ov;
                gi = oi;
            }
        }
        if (lane == 0) out_ids[t] = gi;
    }
}

// Greedy argmax + exact softmax probability: maps `compact_idx -> true_vocab_id` (when `map_ids != nullptr`) or full vocab.
// Launch: grid = (nt, 1, 1), block = 1024.
extern "C" __global__ void argmax_mapped_prob_f32(
    const float* __restrict__ logits,
    const int32_t* __restrict__ map_ids,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_probs,
    int vocab_size
) {
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int n_warps = (int)blockDim.x >> 5;
    const float* row = logits + (size_t)t * (size_t)vocab_size;

    float best_v = -1e30f;
    int best_i = vocab_size;
    if ((vocab_size & 3) == 0) {
        const float4* row4 = (const float4*)row;
        int n4 = vocab_size >> 2;
        for (int i4 = tid; i4 < n4; i4 += (int)blockDim.x) {
            float4 v4 = row4[i4];
            int base = i4 << 2;
            if (v4.x > best_v || (v4.x == best_v && base < best_i)) { best_v = v4.x; best_i = base; }
            if (v4.y > best_v || (v4.y == best_v && base + 1 < best_i)) { best_v = v4.y; best_i = base + 1; }
            if (v4.z > best_v || (v4.z == best_v && base + 2 < best_i)) { best_v = v4.z; best_i = base + 2; }
            if (v4.w > best_v || (v4.w == best_v && base + 3 < best_i)) { best_v = v4.w; best_i = base + 3; }
        }
    } else {
        for (int i = tid; i < vocab_size; i += (int)blockDim.x) {
            float v = row[i];
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(best_v, off, 32);
        int oi = __shfl_xor(best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sh_v[32];
    __shared__ int32_t sh_i[32];
    if (lane == 0) {
        sh_v[wid] = best_v;
        sh_i[wid] = best_i;
    }
    barrier_lds();
    if (wid == 0) {
        float gv = (lane < n_warps) ? sh_v[lane] : -1e30f;
        int gi = (lane < n_warps) ? sh_i[lane] : vocab_size;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(gv, off, 32);
            int oi = __shfl_xor(gi, off, 32);
            if (ov > gv || (ov == gv && oi < gi)) {
                gv = ov;
                gi = oi;
            }
        }
        if (lane == 0) {
            sh_v[0] = gv;
            sh_i[0] = gi;
        }
    }
    barrier_lds();
    float max_v = sh_v[0];
    int win_i = sh_i[0];

    float esum = 0.0f;
    if ((vocab_size & 3) == 0) {
        const float4* row4 = (const float4*)row;
        int n4 = vocab_size >> 2;
        for (int i4 = tid; i4 < n4; i4 += (int)blockDim.x) {
            float4 v4 = row4[i4];
            esum += expf(v4.x - max_v) + expf(v4.y - max_v) + expf(v4.z - max_v) + expf(v4.w - max_v);
        }
    } else {
        for (int i = tid; i < vocab_size; i += (int)blockDim.x) {
            esum += expf(row[i] - max_v);
        }
    }
    esum = warp_reduce_sum(esum);
    if (lane == 0) sh_v[wid] = esum;
    barrier_lds();
    if (wid == 0) {
        float tot = (lane < n_warps) ? sh_v[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) {
            int safe_i = (win_i >= 0 && win_i < vocab_size) ? win_i : 0;
            out_ids[t] = (vocab_size > 0 && map_ids != nullptr) ? map_ids[safe_i] : safe_i;
            out_probs[t] = (tot > 0.0f) ? (1.0f / tot) : 1.0f;
        }
    }
}

// Pack `[d_miss, top_idx[topk_len], top_wts[topk_len], cur[cur_len]]` into 1 contiguous D2H buffer.
// Launch: grid = (ceil((1 + 2*topk_len + cur_len) / 256), 1, 1), block = 256.
extern "C" __global__ void moe_pack_d2h_f32(
    const int32_t* __restrict__ d_miss,
    const int32_t* __restrict__ top_idx,
    const float* __restrict__ top_wts,
    const float* __restrict__ cur,
    uint32_t* __restrict__ out_u32,
    int topk_len,
    int cur_len
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = 1 + 2 * topk_len + cur_len;
    if (idx >= total) return;
    if (idx == 0) {
        out_u32[0] = (uint32_t)d_miss[0];
    } else if (idx <= topk_len) {
        out_u32[idx] = (uint32_t)top_idx[idx - 1];
    } else if (idx <= 2 * topk_len) {
        out_u32[idx] = __float_as_uint(top_wts[idx - 1 - topk_len]);
    } else {
        out_u32[idx] = __float_as_uint(cur[idx - 1 - 2 * topk_len]);
    }
}

// Pack ONLY `[d_miss, top_idx[topk_len], top_wts[topk_len]]` (`1 + 2 * topk_len` words) when `cur` is already copied early.
// Launch: grid = (ceil((1 + 2*topk_len) / 256), 1, 1), block = 256.
extern "C" __global__ void moe_pack_meta_d2h_i32(
    const int32_t* __restrict__ d_miss,
    const int32_t* __restrict__ top_idx,
    const float* __restrict__ top_wts,
    uint32_t* __restrict__ out_u32,
    int topk_len
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = 1 + 2 * topk_len;
    if (idx >= total) return;
    if (idx == 0) {
        out_u32[0] = (uint32_t)d_miss[0];
    } else if (idx <= topk_len) {
        out_u32[idx] = (uint32_t)top_idx[idx - 1];
    } else {
        out_u32[idx] = __float_as_uint(top_wts[idx - 1 - topk_len]);
    }
}

// Fused 1-block 8-warp warp-register MoE top-k softmax + bucket builder + optional meta D2H pack (`nt <= 16, n_experts <= 512, top_k <= 16`).
// Launch: grid = (1, 1, 1), block = (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void moe_topk_buckets_pack_f32(
    const float* __restrict__ logits,        // [nt, n_experts]
    const int32_t* __restrict__ exp_to_slot, // [n_experts]
    int32_t* __restrict__ top_idx,           // [nt * top_k]
    float* __restrict__ top_wts,             // [nt * top_k]
    int32_t* __restrict__ active_slots,      // [n_experts]
    int32_t* __restrict__ bucket_offsets,    // [n_experts + 1]
    int32_t* __restrict__ bucket_assigns,    // [nt * top_k]
    int32_t* __restrict__ d_n_active,        // [1]
    int32_t* __restrict__ d_miss_count,      // [1]
    uint32_t* __restrict__ out_u32,          // [1 + 2*nt*top_k] or nullptr
    int n_experts,
    int top_k,
    int nt
) {
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    __shared__ int32_t sh_counts[512];
    __shared__ int32_t sh_offsets[512];
    __shared__ int32_t sh_slot[512];
    __shared__ int32_t sh_w_act[8];
    __shared__ int32_t sh_w_off[8];
    __shared__ int32_t sh_miss;

    for (int e = tid; e < n_experts; e += 256) {
        sh_counts[e] = 0;
        sh_slot[e] = exp_to_slot[e];
    }
    if (tid == 0) sh_miss = 0;
    barrier_lds();

    for (int t = wid; t < nt; t += 8) {
        const float* lr = logits + (size_t)t * (size_t)n_experts;
        float v[16];
        float lmax = -1e30f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int e = j * 32 + lane;
            float val = (e < n_experts) ? lr[e] : -1e30f;
            v[j] = val;
            if (e < n_experts) lmax = fmaxf(lmax, val);
        }
        float max_v = warp_reduce_max(lmax);

        float esum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int e = j * 32 + lane;
            float ev = (e < n_experts) ? expf(v[j] - max_v) : 0.0f;
            v[j] = ev;
            esum += ev;
        }
        float tot = warp_reduce_sum(esum);
        float inv_sum = 1.0f / fmaxf(tot, 1e-12f);
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int e = j * 32 + lane;
            v[j] = (e < n_experts) ? (v[j] * inv_sum) : -2.0f;
        }

        int my_idx = 0;
        float my_wt = 0.0f;
        float sel_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float best_p = -1.0f;
            int best_e = n_experts;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                int e = j * 32 + lane;
                float p = v[j];
                if (e < n_experts && (p > best_p || (p == best_p && e < best_e))) {
                    best_p = p;
                    best_e = e;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float op = __shfl_xor(best_p, off, 32);
                int oe = __shfl_xor(best_e, off, 32);
                if (op > best_p || (op == best_p && oe < best_e)) {
                    best_p = op;
                    best_e = oe;
                }
            }
            sel_sum += best_p;
            if (lane == k) {
                my_idx = best_e;
                my_wt = best_p;
            }
            if ((best_e & 31) == lane) {
                int wj = best_e >> 5;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    if (j == wj) v[j] = -2.0f;
                }
            }
        }

        if (lane < top_k) {
            float inv_sel = (sel_sum > 0.0f) ? (1.0f / sel_sum) : 0.0f;
            float w_norm = my_wt * inv_sel;
            int g_idx = t * top_k + lane;
            top_idx[g_idx] = my_idx;
            top_wts[g_idx] = w_norm;
            if (out_u32 != nullptr) {
                int topk_len = nt * top_k;
                out_u32[1 + g_idx] = (uint32_t)my_idx;
                out_u32[1 + topk_len + g_idx] = __float_as_uint(w_norm);
            }
            if (my_idx >= 0 && my_idx < n_experts && sh_slot[my_idx] >= 0) {
                atomicAdd(&sh_counts[my_idx], 1);
            } else {
                atomicAdd(&sh_miss, 1);
            }
        }
    }
    barrier_lds();

    int e0 = wid * 64 + lane;
    int c0 = (e0 < n_experts) ? sh_counts[e0] : 0;
    bool act0 = (c0 > 0);
    uint64_t m0 = __ballot(act0);
    int rank0 = __popcll(m0 & ((1ull << lane) - 1ull));
    int pfx0 = c0;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int n = __shfl_up(pfx0, d, 32);
        if (lane >= d) pfx0 += n;
    }
    int off0 = pfx0 - c0;
    int w_act0 = __popcll(m0);
    int w_off0 = __shfl(pfx0, 31, 32);

    int e1 = e0 + 32;
    int c1 = (e1 < n_experts) ? sh_counts[e1] : 0;
    bool act1 = (c1 > 0);
    uint64_t m1 = __ballot(act1);
    int rank1 = w_act0 + __popcll(m1 & ((1ull << lane) - 1ull));
    int pfx1 = c1;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int n = __shfl_up(pfx1, d, 32);
        if (lane >= d) pfx1 += n;
    }
    int off1 = w_off0 + pfx1 - c1;
    int w_act = w_act0 + __popcll(m1);
    int w_off = w_off0 + __shfl(pfx1, 31, 32);

    if (lane == 0) {
        sh_w_act[wid] = w_act;
        sh_w_off[wid] = w_off;
    }
    barrier_lds();

    if (wid == 0) {
        int orig_a = (lane < 8) ? sh_w_act[lane] : 0;
        int orig_o = (lane < 8) ? sh_w_off[lane] : 0;
        int a = orig_a;
        int o = orig_o;
        #pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            int na = __shfl_up(a, d, 32);
            int no = __shfl_up(o, d, 32);
            if (lane >= d) {
                a += na;
                o += no;
            }
        }
        if (lane < 8) {
            sh_w_act[lane] = a - orig_a;
            sh_w_off[lane] = o - orig_o;
        }
        if (lane == 7) {
            bucket_offsets[a] = o;
            *d_n_active = a;
            *d_miss_count = sh_miss;
            if (out_u32 != nullptr) {
                out_u32[0] = (uint32_t)sh_miss;
            }
        }
    }
    barrier_lds();

    int base_act = sh_w_act[wid];
    int base_off = sh_w_off[wid];
    if (act0) {
        active_slots[base_act + rank0] = sh_slot[e0];
        bucket_offsets[base_act + rank0] = base_off + off0;
        sh_offsets[e0] = base_off + off0;
    }
    if (act1) {
        active_slots[base_act + rank1] = sh_slot[e1];
        bucket_offsets[base_act + rank1] = base_off + off1;
        sh_offsets[e1] = base_off + off1;
    }
    __syncthreads();

    int n_assigns = nt * top_k;
    for (int i = tid; i < n_assigns; i += 256) {
        int e = top_idx[i];
        if (e >= 0 && e < n_experts && sh_slot[e] >= 0) {
            int pos = atomicAdd(&sh_offsets[e], 1);
            bucket_assigns[pos] = i;
        }
    }
}

extern "C" __global__ void scatter_add_rows_f32(
    float* __restrict__ dst,
    const float* __restrict__ src_rows,
    const int32_t* __restrict__ tok_ids,
    int n_embd,
    int n_rows_compact
) {
    int r = (int)blockIdx.y;
    int col = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (r >= n_rows_compact || col >= n_embd) return;
    int tok = tok_ids[r];
    dst[(size_t)tok * (size_t)n_embd + (size_t)col] += src_rows[(size_t)r * (size_t)n_embd + (size_t)col];
}

// 2-stage exact Top-K (`top_k <= 64`, `vocab_size <= 262144`) over `logits[nt, vocab_size]`.
// Stage 1 (`grid = (32, nt, 1), block = (256, 1, 1)`): each block holds <= 32 floats/thread in VGPRs
// and iteratively extracts exact sorted top-`top_k` `(id, val)` pairs with only the winning thread rescanning.
extern "C" __global__ void __launch_bounds__(256, 2) topk_logits_stage1_f32(
    const float* __restrict__ logits,
    int32_t* __restrict__ s1_ids,
    float* __restrict__ s1_vals,
    int vocab_size,
    int top_k
) {
    int blk = (int)blockIdx.x; // 0..31
    int t = (int)blockIdx.y;
    int tid = (int)threadIdx.x; // 0..255
    int lane = tid & 31;
    int wid = tid >> 5;

    const float* row = logits + (size_t)t * (size_t)vocab_size;
    int chunk_elems = (((vocab_size + 127) >> 7) << 2);
    int start = blk * chunk_elems;
    int end = min(vocab_size, start + chunk_elems);

    float vals[32];
    int n_local = 0;
    bool aligned4 = ((start & 3) == 0) && ((end & 3) == 0);
    if (aligned4 && start < end) {
        int s4 = start >> 2;
        int e4 = end >> 2;
        const float4* row4 = (const float4*)row;
        for (int i4 = s4 + tid; i4 < e4 && n_local + 4 <= 32; i4 += 256) {
            float4 v4 = row4[i4];
            vals[n_local + 0] = isfinite(v4.x) ? v4.x : -1e30f;
            vals[n_local + 1] = isfinite(v4.y) ? v4.y : -1e30f;
            vals[n_local + 2] = isfinite(v4.z) ? v4.z : -1e30f;
            vals[n_local + 3] = isfinite(v4.w) ? v4.w : -1e30f;
            n_local += 4;
        }
    } else if (start < end) {
        for (int idx = start + tid; idx < end && n_local < 32; idx += 256) {
            float v = row[idx];
            vals[n_local] = isfinite(v) ? v : -1e30f;
            n_local += 1;
        }
    }

    float my_v = -1e30f;
    int my_id = vocab_size;
    int my_slot = -1;
    for (int s = 0; s < n_local; ++s) {
        int gid = aligned4 ? (((start >> 2) + tid + (s >> 2) * 256) << 2) + (s & 3)
                           : (start + tid + s * 256);
        float v = vals[s];
        if (v > my_v || (v == my_v && gid < my_id)) {
            my_v = v;
            my_id = gid;
            my_slot = s;
        }
    }

    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    __shared__ int32_t sh_t[8];
    __shared__ int32_t sh_win_tid;

    size_t out_base = ((size_t)t * 32u + (size_t)blk) * (size_t)top_k;
    for (int r = 0; r < top_k; ++r) {
        float wv = my_v;
        int wi = my_id;
        int wt = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(wv, off, 32);
            int oi = __shfl_xor(wi, off, 32);
            int ot = __shfl_xor(wt, off, 32);
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
                wt = ot;
            }
        }
        if (lane == 0) {
            sh_v[wid] = wv;
            sh_i[wid] = wi;
            sh_t[wid] = wt;
        }
        barrier_lds();

        if (wid == 0) {
            float gv = (lane < 8) ? sh_v[lane] : -1e30f;
            int gi = (lane < 8) ? sh_i[lane] : vocab_size;
            int gt = (lane < 8) ? sh_t[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor(gv, off, 32);
                int oi = __shfl_xor(gi, off, 32);
                int ot = __shfl_xor(gt, off, 32);
                if (ov > gv || (ov == gv && oi < gi)) {
                    gv = ov;
                    gi = oi;
                    gt = ot;
                }
            }
            if (lane == 0) {
                s1_ids[out_base + (size_t)r] = (gi < vocab_size) ? gi : -1;
                s1_vals[out_base + (size_t)r] = gv;
                sh_win_tid = (gi < vocab_size) ? gt : -1;
            }
        }
        barrier_lds();

        if (tid == sh_win_tid && my_slot >= 0) {
            vals[my_slot] = -1e30f;
            my_v = -1e30f;
            my_id = vocab_size;
            my_slot = -1;
            for (int s = 0; s < n_local; ++s) {
                int gid = aligned4 ? (((start >> 2) + tid + (s >> 2) * 256) << 2) + (s & 3)
                                   : (start + tid + s * 256);
                float v = vals[s];
                if (v > my_v || (v == my_v && gid < my_id)) {
                    my_v = v;
                    my_id = gid;
                    my_slot = s;
                }
            }
        }
        barrier_lds();
    }
}

// Stage 2 (`grid = (nt, 1, 1), block = (256, 1, 1)`): merges `32 * top_k` (`<= 2048`) candidates into exact `top_k`.
extern "C" __global__ void __launch_bounds__(256, 2) topk_logits_stage2_f32(
    const int32_t* __restrict__ s1_ids,
    const float* __restrict__ s1_vals,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int vocab_size,
    int top_k
) {
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    int total_cand = 32 * top_k;
    size_t in_base = (size_t)t * (size_t)total_cand;
    float vals[8];
    int32_t ids[8];
    int n_local = 0;
    for (int idx = tid; idx < total_cand && n_local < 8; idx += 256) {
        int32_t id = s1_ids[in_base + (size_t)idx];
        float v = s1_vals[in_base + (size_t)idx];
        ids[n_local] = (id >= 0) ? id : vocab_size;
        vals[n_local] = (id >= 0) ? v : -1e30f;
        n_local += 1;
    }

    float my_v = -1e30f;
    int my_id = vocab_size;
    int my_slot = -1;
    for (int s = 0; s < n_local; ++s) {
        float v = vals[s];
        int gid = ids[s];
        if (gid < vocab_size && (v > my_v || (v == my_v && gid < my_id))) {
            my_v = v;
            my_id = gid;
            my_slot = s;
        }
    }

    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    __shared__ int32_t sh_t[8];
    __shared__ int32_t sh_win_tid;

    size_t out_base = (size_t)t * (size_t)top_k;
    for (int r = 0; r < top_k; ++r) {
        float wv = my_v;
        int wi = my_id;
        int wt = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(wv, off, 32);
            int oi = __shfl_xor(wi, off, 32);
            int ot = __shfl_xor(wt, off, 32);
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
                wt = ot;
            }
        }
        if (lane == 0) {
            sh_v[wid] = wv;
            sh_i[wid] = wi;
            sh_t[wid] = wt;
        }
        barrier_lds();

        if (wid == 0) {
            float gv = (lane < 8) ? sh_v[lane] : -1e30f;
            int gi = (lane < 8) ? sh_i[lane] : vocab_size;
            int gt = (lane < 8) ? sh_t[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor(gv, off, 32);
                int oi = __shfl_xor(gi, off, 32);
                int ot = __shfl_xor(gt, off, 32);
                if (ov > gv || (ov == gv && oi < gi)) {
                    gv = ov;
                    gi = oi;
                    gt = ot;
                }
            }
            if (lane == 0) {
                out_ids[out_base + (size_t)r] = (gi < vocab_size) ? gi : -1;
                out_vals[out_base + (size_t)r] = gv;
                sh_win_tid = (gi < vocab_size) ? gt : -1;
            }
        }
        barrier_lds();

        if (tid == sh_win_tid && my_slot >= 0) {
            vals[my_slot] = -1e30f;
            ids[my_slot] = vocab_size;
            my_v = -1e30f;
            my_id = vocab_size;
            my_slot = -1;
            for (int s = 0; s < n_local; ++s) {
                float v = vals[s];
                int gid = ids[s];
                if (gid < vocab_size && (v > my_v || (v == my_v && gid < my_id))) {
                    my_v = v;
                    my_id = gid;
                    my_slot = s;
                }
            }
        }
        barrier_lds();
    }
}

// ========================= WAVE 4: GLM5-NEXT MHC, KDA, NOPE MLA & KPOOL KERNELS =========================

__device__ __forceinline__ float rd_bf16_u16(uint16_t h) {
    return __uint_as_float((uint32_t)h << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_u16(float v) {
    uint32_t u = __float_as_uint(v);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

// Unweighted RMSNorm over `dim` (`grid = (n_tokens, 1, 1)`, `block = 256`).
extern "C" __global__ void rmsnorm_noweight_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    int dim,
    float eps
) {
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    const float* xr = x + (size_t)t * (size_t)dim;
    float* yr = out + (size_t)t * (size_t)dim;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += (int)blockDim.x) {
        float v = xr[i];
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    __shared__ float sh_warp[8];
    if (lane == 0) sh_warp[wid] = ss;
    barrier_lds();
    if (wid == 0) {
        float tot = (lane < 8) ? sh_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) sh_warp[0] = rsqrtf(tot / (float)dim + eps);
    }
    barrier_lds();
    float inv = sh_warp[0];
    for (int i = tid; i < dim; i += (int)blockDim.x) {
        yr[i] = xr[i] * inv;
    }
}

// 4-stream Sinkhorn-20 mHC pre-mix (`grid = (ceil(n_embd / 256), n_tokens, 1)`, `block = 256`).
extern "C" __global__ void mhc_sinkhorn_pre_f32(
    const float* __restrict__ x_hc,    // [nt, 4, n_embd]
    const float* __restrict__ mixes,   // [nt, 24]
    const float* __restrict__ hc_scale,// [3]
    const float* __restrict__ hc_base, // [24]
    float* __restrict__ cur_out,       // [nt, n_embd]
    float* __restrict__ post_out,      // [nt, 4]
    float* __restrict__ comb_out,      // [nt, 16] (src * 4 + dst)
    int n_embd,
    float hc_eps,
    int sinkhorn_iters,
    int nt
) {
    int d = (int)blockIdx.x * 256 + (int)threadIdx.x;
    int t = (int)blockIdx.y;
    if (t >= nt) return;

    __shared__ float sh_pre[4];
    if ((int)threadIdx.x == 0) {
        size_t m_off = (size_t)t * 24u;
        float s0 = hc_scale[0];
        float s1 = hc_scale[1];
        float s2 = hc_scale[2];
        for (int s = 0; s < 4; ++s) {
            sh_pre[s] = sigmoidf_fast(mixes[m_off + (size_t)s] * s0 + hc_base[s]) + hc_eps;
        }
        if ((int)blockIdx.x == 0) {
            for (int s = 0; s < 4; ++s) {
                post_out[(size_t)t * 4u + (size_t)s] =
                    2.0f * sigmoidf_fast(mixes[m_off + 4u + (size_t)s] * s1 + hc_base[4 + s]);
            }
            float C[4][4]; // C[dst][src]
            for (int src = 0; src < 4; ++src) {
                float v[4];
                float mx = -1e30f;
                for (int dst = 0; dst < 4; ++dst) {
                    int idx = 8 + src * 4 + dst;
                    v[dst] = mixes[m_off + (size_t)idx] * s2 + hc_base[idx];
                    mx = fmaxf(mx, v[dst]);
                }
                float sm = 0.0f;
                for (int dst = 0; dst < 4; ++dst) {
                    C[dst][src] = expf(v[dst] - mx);
                    sm += C[dst][src];
                }
                float inv = 1.0f / sm;
                for (int dst = 0; dst < 4; ++dst) {
                    C[dst][src] = C[dst][src] * inv + hc_eps;
                }
            }
            // 1 initial column norm (across src for each dst)
            for (int dst = 0; dst < 4; ++dst) {
                float sum = hc_eps;
                for (int src = 0; src < 4; ++src) sum += C[dst][src];
                float inv = 1.0f / sum;
                for (int src = 0; src < 4; ++src) C[dst][src] *= inv;
            }
            for (int it = 1; it < sinkhorn_iters; ++it) {
                // row norm (across dst for each src)
                for (int src = 0; src < 4; ++src) {
                    float sum = hc_eps;
                    for (int dst = 0; dst < 4; ++dst) sum += C[dst][src];
                    float inv = 1.0f / sum;
                    for (int dst = 0; dst < 4; ++dst) C[dst][src] *= inv;
                }
                // col norm (across src for each dst)
                for (int dst = 0; dst < 4; ++dst) {
                    float sum = hc_eps;
                    for (int src = 0; src < 4; ++src) sum += C[dst][src];
                    float inv = 1.0f / sum;
                    for (int src = 0; src < 4; ++src) C[dst][src] *= inv;
                }
            }
            for (int src = 0; src < 4; ++src) {
                for (int dst = 0; dst < 4; ++dst) {
                    comb_out[(size_t)t * 16u + (size_t)(src * 4 + dst)] = C[dst][src];
                }
            }
        }
    }
    barrier_lds();

    if (d < n_embd) {
        size_t base = (size_t)t * 4u * (size_t)n_embd + (size_t)d;
        float acc = sh_pre[0] * x_hc[base]
                  + sh_pre[1] * x_hc[base + (size_t)n_embd]
                  + sh_pre[2] * x_hc[base + (size_t)n_embd * 2u]
                  + sh_pre[3] * x_hc[base + (size_t)n_embd * 3u];
        cur_out[(size_t)t * (size_t)n_embd + (size_t)d] = acc;
    }
}

// 4-stream mHC post-combine (`grid = (ceil(n_embd / 256), n_tokens, 1)`, `block = 256`; safe in-place `out_hc == residual`).
extern "C" __global__ void mhc_post_combine_f32(
    const float* __restrict__ cur,      // [nt, n_embd]
    const float* __restrict__ residual, // [nt, 4, n_embd]
    const float* __restrict__ post,     // [nt, 4]
    const float* __restrict__ comb,     // [nt, 16] (src * 4 + dst)
    float* __restrict__ out_hc,         // [nt, 4, n_embd]
    int n_embd,
    int nt
) {
    int d = (int)blockIdx.x * 256 + (int)threadIdx.x;
    int t = (int)blockIdx.y;
    if (t >= nt || d >= n_embd) return;

    float cur_d = cur[(size_t)t * (size_t)n_embd + (size_t)d];
    size_t rbase = (size_t)t * 4u * (size_t)n_embd + (size_t)d;
    float r0 = residual[rbase];
    float r1 = residual[rbase + (size_t)n_embd];
    float r2 = residual[rbase + (size_t)n_embd * 2u];
    float r3 = residual[rbase + (size_t)n_embd * 3u];

    const float* pt = post + (size_t)t * 4u;
    const float* ct = comb + (size_t)t * 16u;
    #pragma unroll
    for (int dst = 0; dst < 4; ++dst) {
        float val = pt[dst] * cur_d
                  + ct[0 * 4 + dst] * r0
                  + ct[1 * 4 + dst] * r1
                  + ct[2 * 4 + dst] * r2
                  + ct[3 * 4 + dst] * r3;
        out_hc[rbase + (size_t)dst * (size_t)n_embd] = val;
    }
}

// Fused 4-stream mHC post-combine (`out_hc`) + unweighted RMSNorm over `4 * n_embd` (`out_norm`).
// Launch: grid = (nt, 1, 1), block = (512, 1, 1). Safe in-place `out_hc == residual`.
// Eliminates redundant 48 KB/token VRAM reload of `out_hc` and fuses 92+ launches/step on DeepSeek-V4.1 + DSpark.
extern "C" __global__ __launch_bounds__(512, 2) void mhc_post_combine_rmsnorm_noweight_f32(
    const float* __restrict__ cur,      // [nt, n_embd]
    const float* __restrict__ residual, // [nt, 4, n_embd]
    const float* __restrict__ post,     // [nt, 4]
    const float* __restrict__ comb,     // [nt, 16] (src * 4 + dst)
    float* __restrict__ out_hc,         // [nt, 4, n_embd]
    float* __restrict__ out_norm,       // [nt, 4, n_embd]
    int n_embd,
    float eps,
    int nt
) {
    int t = (int)blockIdx.x;
    if (t >= nt) return;
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    const float* pt = post + (size_t)t * 4u;
    const float* ct = comb + (size_t)t * 16u;
    float p0 = pt[0], p1 = pt[1], p2 = pt[2], p3 = pt[3];
    float c00 = ct[0],  c01 = ct[1],  c02 = ct[2],  c03 = ct[3];
    float c10 = ct[4],  c11 = ct[5],  c12 = ct[6],  c13 = ct[7];
    float c20 = ct[8],  c21 = ct[9],  c22 = ct[10], c23 = ct[11];
    float c30 = ct[12], c31 = ct[13], c32 = ct[14], c33 = ct[15];

    const float* cur_t = cur + (size_t)t * (size_t)n_embd;
    size_t tbase = (size_t)t * 4u * (size_t)n_embd;
    const float* res_t = residual + tbase;
    float* out_t = out_hc + tbase;
    float* norm_t = out_norm + tbase;

    float v0_reg[6], v1_reg[6], v2_reg[6], v3_reg[6];
    float ss = 0.0f;
    int k = 0;
    for (int d = tid; d < n_embd; d += 512, ++k) {
        float cd = cur_t[d];
        float r0 = res_t[(size_t)d];
        float r1 = res_t[(size_t)n_embd + (size_t)d];
        float r2 = res_t[(size_t)n_embd * 2u + (size_t)d];
        float r3 = res_t[(size_t)n_embd * 3u + (size_t)d];

        float v0 = p0 * cd + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3;
        float v1 = p1 * cd + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3;
        float v2 = p2 * cd + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3;
        float v3 = p3 * cd + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3;

        out_t[(size_t)d] = v0;
        out_t[(size_t)n_embd + (size_t)d] = v1;
        out_t[(size_t)n_embd * 2u + (size_t)d] = v2;
        out_t[(size_t)n_embd * 3u + (size_t)d] = v3;

        ss += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        if (k < 6) {
            v0_reg[k] = v0;
            v1_reg[k] = v1;
            v2_reg[k] = v2;
            v3_reg[k] = v3;
        }
    }

    ss = warp_reduce_sum(ss);
    __shared__ float sh_warp[16];
    if (lane == 0) sh_warp[wid] = ss;
    barrier_lds();
    if (wid == 0) {
        float tot = (lane < 16) ? sh_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) sh_warp[0] = rsqrtf(tot / (float)(4 * n_embd) + eps);
    }
    barrier_lds();

    float inv = sh_warp[0];
    if (n_embd <= 512 * 6) {
        k = 0;
        for (int d = tid; d < n_embd; d += 512, ++k) {
            norm_t[(size_t)d] = v0_reg[k] * inv;
            norm_t[(size_t)n_embd + (size_t)d] = v1_reg[k] * inv;
            norm_t[(size_t)n_embd * 2u + (size_t)d] = v2_reg[k] * inv;
            norm_t[(size_t)n_embd * 3u + (size_t)d] = v3_reg[k] * inv;
        }
    } else {
        for (int d = tid; d < n_embd; d += 512) {
            norm_t[(size_t)d] = out_t[(size_t)d] * inv;
            norm_t[(size_t)n_embd + (size_t)d] = out_t[(size_t)n_embd + (size_t)d] * inv;
            norm_t[(size_t)n_embd * 2u + (size_t)d] = out_t[(size_t)n_embd * 2u + (size_t)d] * inv;
            norm_t[(size_t)n_embd * 3u + (size_t)d] = out_t[(size_t)n_embd * 3u + (size_t)d] * inv;
        }
    }
}

// Coherent PCIe mailbox ping-pong probe (`grid = (1, 1, 1)`, `block = (32, 1, 1)`).
// Writes `host_mail[0] = req_val` (system release), then waits with `s_sleep(1)` until
// CPU writes `host_mail[1] == ack_val` (system acquire) or `max_iters` elapses.
extern "C" __global__ void mailbox_ping_pong_u32(
    uint32_t* host_mail,
    uint32_t req_val,
    uint32_t ack_val,
    uint32_t max_iters,
    uint32_t* out_iters
) {
    if ((int)threadIdx.x != 0) return;
    __threadfence_system();
    __hip_atomic_store(&host_mail[0], req_val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    uint32_t it = 0;
    while (it < max_iters) {
        uint32_t got = __hip_atomic_load(&host_mail[1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        if (got == ack_val) break;
        __builtin_amdgcn_s_sleep(1);
        ++it;
    }
    if (out_iters != nullptr) {
        *out_iters = it;
    }
}

// Collapse 4 mHC streams by mean (`grid = (ceil(n_embd / 256), n_tokens, 1)`, `block = 256`).
extern "C" __global__ void mhc_mean_4_f32(
    const float* __restrict__ x_hc, // [nt, 4, n_embd]
    float* __restrict__ out,        // [nt, n_embd]
    int n_embd,
    int nt
) {
    int d = (int)blockIdx.x * 256 + (int)threadIdx.x;
    int t = (int)blockIdx.y;
    if (t >= nt || d >= n_embd) return;
    size_t base = (size_t)t * 4u * (size_t)n_embd + (size_t)d;
    float s = x_hc[base]
            + x_hc[base + (size_t)n_embd]
            + x_hc[base + (size_t)n_embd * 2u]
            + x_hc[base + (size_t)n_embd * 3u];
    out[(size_t)t * (size_t)n_embd + (size_t)d] = s * 0.25f;
}

// KDA gate & beta preparation (`grid = (ceil(n_head * head_dim / 256), n_tokens, 1)`, `block = 256`).
extern "C" __global__ void kda_gate_beta_f32(
    const float* __restrict__ raw_f,    // [nt, n_head * head_dim]
    const float* __restrict__ dt_bias,  // [n_head * head_dim]
    const float* __restrict__ ssm_a,    // [n_head]
    const float* __restrict__ raw_beta, // [nt, n_head]
    float* __restrict__ g1_out,         // [nt, n_head * head_dim]
    float* __restrict__ beta_out,       // [nt, n_head]
    int n_head,
    int head_dim,
    float gate_lower_bound,
    int nt
) {
    int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    int t = (int)blockIdx.y;
    int d_inner = n_head * head_dim;
    if (t >= nt || idx >= d_inner) return;

    int head = idx / head_dim;
    size_t off = (size_t)t * (size_t)d_inner + (size_t)idx;
    float g = (raw_f[off] + dt_bias[idx]) * ssm_a[head];
    g1_out[off] = gate_lower_bound * sigmoidf_fast(-g);

    if (idx < n_head) {
        beta_out[(size_t)t * (size_t)n_head + (size_t)idx] =
            sigmoidf_fast(raw_beta[(size_t)t * (size_t)n_head + (size_t)idx]);
    }
}

// KDA decode step (`head_dim == 128`, `n_tokens <= 16`, BF16 state storage `[n_head, 128, 128]`).
// Launch: grid = (n_head, 32, 1), block = 128 (1 Wave32 per state row `j`, 4 cols/lane).
extern "C" __global__ void kda_step_decode_bf16(
    const float* __restrict__ q_conv,   // [nt, n_head * 128]
    const float* __restrict__ k_conv,   // [nt, n_head * 128]
    const float* __restrict__ v_conv,   // [nt, n_head * 128]
    const float* __restrict__ g1,       // [nt, n_head * 128]
    const float* __restrict__ beta,     // [nt, n_head]
    uint16_t* __restrict__ state_bf16,  // [n_head, 128, 128]
    float* __restrict__ out,            // [nt, n_head * 128]
    int n_head,
    int n_tokens,
    float eps_norm,
    uint16_t* __restrict__ snap_bf16,   // nullable
    size_t snap_slot_stride_u16,
    size_t snap_kda_off_u16
) {
    int head = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int j = (int)blockIdx.y * 4 + wid;
    if (head >= n_head || j >= 128 || n_tokens <= 0) return;

    int d_inner = n_head * 128;
    float q_scale = rsqrtf(128.0f);
    float eps2 = eps_norm * eps_norm;

    uint2* row_u2 = (uint2*)(state_bf16 + ((size_t)head * 128u + (size_t)j) * 128u);
    uint2 h4 = row_u2[lane];
    float4 m_reg = make_float4(
        rd_bf16_u16((uint16_t)(h4.x & 0xffffu)),
        rd_bf16_u16((uint16_t)(h4.x >> 16)),
        rd_bf16_u16((uint16_t)(h4.y & 0xffffu)),
        rd_bf16_u16((uint16_t)(h4.y >> 16))
    );

    for (int t = 0; t < n_tokens; ++t) {
        size_t h_off = (size_t)t * (size_t)d_inner + (size_t)head * 128u;
        float4 q4 = ((const float4*)(q_conv + h_off))[lane];
        float q_ss = warp_reduce_sum((q4.x * q4.x + q4.y * q4.y) + (q4.z * q4.z + q4.w * q4.w));
        float inv_q = rsqrtf(fmaxf(q_ss, eps2));
        q4 = make_float4(q4.x * inv_q, q4.y * inv_q, q4.z * inv_q, q4.w * inv_q);

        float4 k4 = ((const float4*)(k_conv + h_off))[lane];
        float k_ss = warp_reduce_sum((k4.x * k4.x + k4.y * k4.y) + (k4.z * k4.z + k4.w * k4.w));
        float inv_k = rsqrtf(fmaxf(k_ss, eps2));
        k4 = make_float4(k4.x * inv_k, k4.y * inv_k, k4.z * inv_k, k4.w * inv_k);

        float4 g4 = ((const float4*)(g1 + h_off))[lane];
        m_reg.x *= expf(g4.x);
        m_reg.y *= expf(g4.y);
        m_reg.z *= expf(g4.z);
        m_reg.w *= expf(g4.w);

        float dot_sk = warp_reduce_sum((m_reg.x * k4.x + m_reg.y * k4.y) + (m_reg.z * k4.z + m_reg.w * k4.w));
        float b_t = 0.0f, v_j = 0.0f;
        if (lane == 0) {
            b_t = beta[(size_t)t * (size_t)n_head + (size_t)head];
            v_j = v_conv[h_off + (size_t)j];
        }
        b_t = __shfl(b_t, 0, 32);
        v_j = __shfl(v_j, 0, 32);

        float delta = (v_j - dot_sk) * b_t;
        m_reg.x += delta * k4.x;
        m_reg.y += delta * k4.y;
        m_reg.z += delta * k4.z;
        m_reg.w += delta * k4.w;

        float out_j = warp_reduce_sum((m_reg.x * q4.x + m_reg.y * q4.y) + (m_reg.z * q4.z + m_reg.w * q4.w));
        if (lane == 0) {
            out[h_off + (size_t)j] = out_j * q_scale;
        }
        if (snap_bf16 && t < n_tokens - 1) {
            uint2* srow_u2 = (uint2*)(snap_bf16 + (size_t)t * snap_slot_stride_u16 + snap_kda_off_u16
                + ((size_t)head * 128u + (size_t)j) * 128u);
            srow_u2[lane] = make_uint2(
                (uint32_t)f32_to_bf16_u16(m_reg.x) | ((uint32_t)f32_to_bf16_u16(m_reg.y) << 16),
                (uint32_t)f32_to_bf16_u16(m_reg.z) | ((uint32_t)f32_to_bf16_u16(m_reg.w) << 16)
            );
        }
    }

    row_u2[lane] = make_uint2(
        (uint32_t)f32_to_bf16_u16(m_reg.x) | ((uint32_t)f32_to_bf16_u16(m_reg.y) << 16),
        (uint32_t)f32_to_bf16_u16(m_reg.z) | ((uint32_t)f32_to_bf16_u16(m_reg.w) << 16)
    );
}

// KDA prefill step (`head_dim == 128`, `grid = (n_head, 4, 1)`, `block = 128`).
extern "C" __global__ void kda_step_prefill_bf16(
    const float* __restrict__ q_conv,   // [nt, n_head * 128]
    const float* __restrict__ k_conv,   // [nt, n_head * 128]
    const float* __restrict__ v_conv,   // [nt, n_head * 128]
    const float* __restrict__ g1,       // [nt, n_head * 128]
    const float* __restrict__ beta,     // [nt, n_head]
    uint16_t* __restrict__ state_bf16,  // [n_head, 128, 128]
    float* __restrict__ out,            // [nt, n_head * 128]
    int n_head,
    int n_tokens,
    float eps_norm
) {
    int head = (int)blockIdx.x;
    int r_tile = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (head >= n_head || r_tile >= 4 || tid >= 128 || n_tokens <= 0) return;

    int d_inner = n_head * 128;
    float q_scale = rsqrtf(128.0f);
    float eps2 = eps_norm * eps_norm;
    int j = r_tile * 32 + (tid >> 2);
    int c_sub = tid & 3;
    int wid = tid >> 5;
    int lane = tid & 31;

    __shared__ __align__(16) float sh_q[128];
    __shared__ __align__(16) float sh_k[128];
    __shared__ __align__(16) float sh_d[128];
    __shared__ float sh_beta;

    uint16_t* row_ptr = state_bf16 + ((size_t)head * 128u + (size_t)j) * 128u;
    float m_reg[32];
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        m_reg[k] = rd_bf16_u16(row_ptr[k * 4 + c_sub]);
    }

    for (int t = 0; t < n_tokens; ++t) {
        size_t h_off = (size_t)t * (size_t)d_inner + (size_t)head * 128u;
        if (wid == 0) {
            float4 q4 = ((const float4*)(q_conv + h_off))[lane];
            float q_ss = warp_reduce_sum((q4.x * q4.x + q4.y * q4.y) + (q4.z * q4.z + q4.w * q4.w));
            float inv_q = rsqrtf(fmaxf(q_ss, eps2));
            ((float4*)sh_q)[lane] = make_float4(q4.x * inv_q, q4.y * inv_q, q4.z * inv_q, q4.w * inv_q);
        } else if (wid == 1) {
            float4 k4 = ((const float4*)(k_conv + h_off))[lane];
            float k_ss = warp_reduce_sum((k4.x * k4.x + k4.y * k4.y) + (k4.z * k4.z + k4.w * k4.w));
            float inv_k = rsqrtf(fmaxf(k_ss, eps2));
            ((float4*)sh_k)[lane] = make_float4(k4.x * inv_k, k4.y * inv_k, k4.z * inv_k, k4.w * inv_k);
        } else if (wid == 2) {
            float4 g4 = ((const float4*)(g1 + h_off))[lane];
            ((float4*)sh_d)[lane] = make_float4(expf(g4.x), expf(g4.y), expf(g4.z), expf(g4.w));
            if (lane == 0) sh_beta = beta[(size_t)t * (size_t)n_head + (size_t)head];
        }
        float v_j = v_conv[h_off + (size_t)j];
        barrier_lds();

        float b_t = sh_beta;
        float dot_sk = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            int i = k * 4 + c_sub;
            float mij = m_reg[k] * sh_d[i];
            m_reg[k] = mij;
            dot_sk += mij * sh_k[i];
        }
        dot_sk += __shfl_xor(dot_sk, 1, 32);
        dot_sk += __shfl_xor(dot_sk, 2, 32);

        float delta = (v_j - dot_sk) * b_t;
        float out_j = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            int i = k * 4 + c_sub;
            float mij = m_reg[k] + delta * sh_k[i];
            m_reg[k] = mij;
            out_j += mij * sh_q[i];
        }
        out_j += __shfl_xor(out_j, 1, 32);
        out_j += __shfl_xor(out_j, 2, 32);

        if (c_sub == 0) {
            out[h_off + (size_t)j] = out_j * q_scale;
        }
        barrier_lds();
    }

    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        row_ptr[k * 4 + c_sub] = f32_to_bf16_u16(m_reg[k]);
    }
}

// Sigmoid + correction-bias MoE top-k router (`n_experts <= 512`, `top_k <= 16`, `grid = (nt, 1, 1)`, `block = 32`).
extern "C" __global__ void moe_topk_sigmoid_bias_f32(
    const float* __restrict__ logits, // [nt, n_experts]
    const float* __restrict__ bias,   // [n_experts]
    int32_t* __restrict__ top_idx,    // [nt, top_k]
    float* __restrict__ top_wts,      // [nt, top_k]
    int n_experts,
    int top_k,
    int norm_weights,
    float routed_scale
) {
    int t = (int)blockIdx.x;
    int lane = (int)threadIdx.x;
    const float* lr = logits + (size_t)t * (size_t)n_experts;

    float p_arr[16];
    float sc_arr[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int e = lane + (i << 5);
        if (e < n_experts) {
            float p = sigmoidf_fast(lr[e]);
            p_arr[i] = p;
            sc_arr[i] = p + bias[e];
        } else {
            p_arr[i] = 0.0f;
            sc_arr[i] = -1e30f;
        }
    }

    int32_t out_idx[16];
    float out_p[16];
    float p_sum = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        float best_sc = -1e30f;
        float best_p = 0.0f;
        int best_e = n_experts;
        int best_slot = -1;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int e = lane + (i << 5);
            float sc = sc_arr[i];
            if (e < n_experts && (sc > best_sc || (sc == best_sc && e < best_e))) {
                best_sc = sc;
                best_p = p_arr[i];
                best_e = e;
                best_slot = i;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float o_sc = __shfl_xor(best_sc, off, 32);
            float o_p  = __shfl_xor(best_p,  off, 32);
            int   o_e  = __shfl_xor(best_e,  off, 32);
            if (o_sc > best_sc || (o_sc == best_sc && o_e < best_e)) {
                best_sc = o_sc;
                best_p = o_p;
                best_e = o_e;
            }
        }
        if ((best_e & 31) == lane && best_slot >= 0) {
            sc_arr[best_slot] = -1e30f;
        }
        if (lane == 0) {
            out_idx[k] = best_e;
            out_p[k] = best_p;
            p_sum += best_p;
        }
    }

    if (lane == 0) {
        float scale = norm_weights ? (routed_scale / fmaxf(p_sum, 1e-20f)) : routed_scale;
        size_t out_off = (size_t)t * (size_t)top_k;
        for (int k = 0; k < top_k; ++k) {
            top_idx[out_off + (size_t)k] = out_idx[k];
            top_wts[out_off + (size_t)k] = out_p[k] * scale;
        }
    }
}

// Batched per-head quantized GEMM for `wk_b` / `wv_b` (`grid = (ceil(out_dim / 4), n_head, nt)`, `block = 128`).
extern "C" __global__ void batched_head_gemm_quant_f32(
    const uint8_t* __restrict__ w, // [n_head, out_dim, in_dim]
    const float* __restrict__ x,   // [nt, n_head, in_dim]
    float* __restrict__ y,         // [nt, n_head, out_dim]
    int n_head,
    int out_dim,
    int in_dim,
    size_t head_stride_bytes,
    size_t row_bytes,
    int quant_type
) {
    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r = (int)blockIdx.x * 4 + warp;
    int h = (int)blockIdx.y;
    int t = (int)blockIdx.z;
    if (h >= n_head || r >= out_dim) return;

    const uint8_t* w_row = w + (size_t)h * head_stride_bytes + (size_t)r * row_bytes;
    const float* xt = x + ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)in_dim;
    float acc = warp_reduce_sum(eval_quant_dot_lane(quant_type, w_row, xt, in_dim, lane));
    if (lane == 0) {
        y[((size_t)t * (size_t)n_head + (size_t)h) * (size_t)out_dim + (size_t)r] = acc;
    }
}

// Paged FP8 E4M3 NoPE MLA latent KV append (`grid = (nt, 1, 1)`, `block = 256`, supports `kv_lora_rank <= 512`).
extern "C" __global__ void mla_kv_fp8_append_f32(
    const float* __restrict__ kv_src,     // [nt, kv_lora_rank]
    uint8_t* __restrict__ c_pages,        // [num_pages, page_size, kv_lora_rank]
    float* __restrict__ c_scales,         // [num_pages, page_size]
    const int32_t* __restrict__ page_ids, // [nt]
    const int32_t* __restrict__ page_offs,// [nt]
    int kv_lora_rank,
    int page_size,
    int n_tokens
) {
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (t >= n_tokens) return;

    const float* src = kv_src + (size_t)t * (size_t)kv_lora_rank;
    float local_max = 0.0f;
    for (int d = tid; d < kv_lora_rank; d += 256) {
        local_max = fmaxf(local_max, fabsf(src[d]));
    }
    local_max = warp_reduce_max(local_max);
    __shared__ float sh_max[8];
    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) sh_max[wid] = local_max;
    barrier_lds();
    if (wid == 0) {
        float gm = (lane < 8) ? sh_max[lane] : 0.0f;
        gm = warp_reduce_max(gm);
        if (lane == 0) sh_max[0] = fmaxf(gm / 448.0f, 1e-12f);
    }
    barrier_lds();

    float sc = sh_max[0];
    size_t slot = (size_t)page_ids[t] * (size_t)page_size + (size_t)page_offs[t];
    if (tid == 0) {
        c_scales[slot] = sc;
    }
    size_t dst_base = slot * (size_t)kv_lora_rank;
    for (int d = tid; d < kv_lora_rank; d += 256) {
        c_pages[dst_base + (size_t)d] = f32_to_fp8_e4m3(src[d] / sc);
    }
}

// Standard mean-subtracted LayerNorm with weight & bias (`grid = (nt, 1, 1)`, `block = 128`).
extern "C" __global__ void layernorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int dim,
    int nt,
    float eps
) {
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (t >= nt) return;
    int lane = tid & 31;
    int wid = tid >> 5;
    const float* xr = x + (size_t)t * (size_t)dim;
    float* yr = out + (size_t)t * (size_t)dim;

    float sum = 0.0f;
    for (int i = tid; i < dim; i += (int)blockDim.x) {
        sum += xr[i];
    }
    sum = warp_reduce_sum(sum);
    __shared__ float sh_w[4];
    if (lane == 0) sh_w[wid] = sum;
    barrier_lds();
    if (wid == 0) {
        float tot = (lane < 4) ? sh_w[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) sh_w[0] = tot / (float)dim;
    }
    barrier_lds();
    float mean = sh_w[0];

    float vs = 0.0f;
    for (int i = tid; i < dim; i += (int)blockDim.x) {
        float xc = xr[i] - mean;
        vs += xc * xc;
    }
    vs = warp_reduce_sum(vs);
    if (lane == 0) sh_w[wid] = vs;
    barrier_lds();
    if (wid == 0) {
        float tot = (lane < 4) ? sh_w[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) sh_w[0] = rsqrtf(tot / (float)dim + eps);
    }
    barrier_lds();
    float inv = sh_w[0];

    for (int i = tid; i < dim; i += (int)blockDim.x) {
        float norm = (xr[i] - mean) * inv * w[i] + (b ? b[i] : 0.0f);
        yr[i] = norm;
    }
}

// KPool (kpool == 4) channelwise softmax compression into paged BF16 `kpool_pages` + 3-tok tail state.
// Launch: grid = (1, 1, 1), block = (dim, 1, 1) (with dim == 128).
extern "C" __global__ void kpool_compress_append_bf16(
    const float* __restrict__ ik,          // [nt, dim]
    const float* __restrict__ ig,          // [nt, dim]
    const float* __restrict__ ape,         // [4, dim]
    const int32_t* __restrict__ page_ids,  // [nt]
    int start_pos,
    int nt,
    int dim,
    int page_size,
    float* __restrict__ tail_ik,           // [3, dim]
    float* __restrict__ tail_ig,           // [3, dim]
    uint16_t* __restrict__ kpool_pages,    // [num_pages, page_size / 4, dim]
    float* __restrict__ snap_tail_ik,      // nullable
    float* __restrict__ snap_tail_ig,      // nullable
    size_t snap_stride_floats,
    size_t snap_off_floats
) {
    int c = (int)threadIdx.x;
    if (c >= dim || nt <= 0) return;

    int tail_cnt = start_pos & 3;
    float buf_ik[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float buf_ig[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int m = 0; m < tail_cnt; ++m) {
        buf_ik[m] = tail_ik[(size_t)m * (size_t)dim + (size_t)c];
        buf_ig[m] = tail_ig[(size_t)m * (size_t)dim + (size_t)c];
    }

    int pools_per_page = page_size >> 2;
    for (int t = 0; t < nt; ++t) {
        buf_ik[tail_cnt] = ik[(size_t)t * (size_t)dim + (size_t)c];
        buf_ig[tail_cnt] = ig[(size_t)t * (size_t)dim + (size_t)c];
        tail_cnt += 1;

        if (tail_cnt == 4) {
            int pos_end = start_pos + t;
            int q_in_pg = (pos_end % page_size) >> 2;
            int phys_pg = page_ids[t];
            float logits[4];
            float mx = -1e30f;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                logits[m] = buf_ig[m] + ape[(size_t)m * (size_t)dim + (size_t)c];
                mx = fmaxf(mx, logits[m]);
            }
            float w[4], sm = 0.0f;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                w[m] = expf(logits[m] - mx);
                sm += w[m];
            }
            float pooled = (w[0] * buf_ik[0] + w[1] * buf_ik[1] + w[2] * buf_ik[2] + w[3] * buf_ik[3]) / sm;
            size_t dst_idx = ((size_t)phys_pg * (size_t)pools_per_page + (size_t)q_in_pg) * (size_t)dim + (size_t)c;
            kpool_pages[dst_idx] = f32_to_bf16_u16(pooled);
            tail_cnt = 0;
        }

        if (snap_tail_ik && snap_tail_ig && t < nt - 1) {
            float* sik = snap_tail_ik + (size_t)t * snap_stride_floats + snap_off_floats;
            float* sig = snap_tail_ig + (size_t)t * snap_stride_floats + snap_off_floats;
            for (int m = 0; m < 3; ++m) {
                sik[(size_t)m * (size_t)dim + (size_t)c] = (m < tail_cnt) ? buf_ik[m] : 0.0f;
                sig[(size_t)m * (size_t)dim + (size_t)c] = (m < tail_cnt) ? buf_ig[m] : 0.0f;
            }
        }
    }

    for (int m = 0; m < 3; ++m) {
        tail_ik[(size_t)m * (size_t)dim + (size_t)c] = (m < tail_cnt) ? buf_ik[m] : 0.0f;
        tail_ig[(size_t)m * (size_t)dim + (size_t)c] = (m < tail_cnt) ? buf_ig[m] : 0.0f;
    }
}

// KPool Lightning Indexer Stage A: score all completed causal 4-tok pools (`grid = (ceil(max_pools/4), nt, 1)`, `block = 128`).
extern "C" __global__ void kpool_lightning_score_f32(
    const float* __restrict__ iq,         // [nt, n_indexer_head, 128]
    const float* __restrict__ weights,    // [nt, n_indexer_head]
    const uint16_t* __restrict__ kpool_pages, // [num_pages, pools_per_page, 128]
    const int32_t* __restrict__ block_table,  // [max_pages]
    float* __restrict__ scores_out,       // [nt, score_stride]
    int score_stride,
    int n_indexer_head,
    int pools_per_page,
    int start_pos,
    float w_scale,
    int nt
) {
    int t = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int p = (int)blockIdx.x * 4 + wid;
    if (t >= nt) return;

    int causal_len = start_pos + t + 1;
    int n_vis_pools = causal_len >> 2;
    if (p >= n_vis_pools) return;

    int pg_idx = p / pools_per_page;
    int pool_in_pg = p - pg_idx * pools_per_page;
    int phys_pg = block_table[pg_idx];
    const uint2* kp_u2 = (const uint2*)(kpool_pages + ((size_t)phys_pg * (size_t)pools_per_page + (size_t)pool_in_pg) * 128u);
    uint2 h4 = kp_u2[lane];
    float k0 = rd_bf16_u16((uint16_t)(h4.x & 0xffffu));
    float k1 = rd_bf16_u16((uint16_t)(h4.x >> 16));
    float k2 = rd_bf16_u16((uint16_t)(h4.y & 0xffffu));
    float k3 = rd_bf16_u16((uint16_t)(h4.y >> 16));

    const float* iq_t = iq + (size_t)t * (size_t)n_indexer_head * 128u;
    const float* w_t  = weights + (size_t)t * (size_t)n_indexer_head;
    float total_score = 0.0f;
    for (int h = 0; h < n_indexer_head; ++h) {
        float4 q4 = ((const float4*)(iq_t + (size_t)h * 128u))[lane];
        float dot = warp_reduce_sum(k0 * q4.x + k1 * q4.y + k2 * q4.z + k3 * q4.w);
        if (lane == 0 && dot > 0.0f) {
            total_score += (w_t[h] * w_scale) * dot;
        }
    }
    if (lane == 0) {
        scores_out[(size_t)t * (size_t)score_stride + (size_t)p] = total_score;
    }
}

__device__ __forceinline__ uint32_t float_to_sortable_u32(float v) {
    if (v == 0.0f) v = 0.0f;
    uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// KPool Lightning Indexer Stage B: exact radix-select top_k_pools + 4-tok expansion + tail (`grid = (nt, 1, 1)`, `block = 1024`).
extern "C" __global__ void kpool_topk_expand_i32(
    const float* __restrict__ scores,     // [nt, score_stride]
    int score_stride,
    int32_t* __restrict__ sel_indices,    // [nt, max_sel]
    int32_t* __restrict__ sel_counts,     // [nt]
    int max_sel,
    int top_k_pools,
    int start_pos,
    int nt
) {
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (t >= nt) return;

    int causal_len = start_pos + t + 1;
    int n_vis_pools = causal_len >> 2;
    int tail_start = n_vis_pools * 4;
    int tail_len = causal_len - tail_start;
    int32_t* dst = sel_indices + (size_t)t * (size_t)max_sel;

    if (n_vis_pools <= top_k_pools) {
        int lim = min(causal_len, max_sel);
        for (int pos = tid; pos < lim; pos += 1024) {
            dst[pos] = pos;
        }
        if (tid == 0) sel_counts[t] = lim;
        return;
    }

    const float* sc = scores + (size_t)t * (size_t)score_stride;
    __shared__ uint32_t sh_hist[256];
    __shared__ uint32_t sh_prefix;
    __shared__ uint32_t sh_mask;
    __shared__ int32_t sh_rem_k;
    __shared__ int32_t sh_out_cnt;
    __shared__ int32_t sh_warp_cnt[32];

    if (tid == 0) {
        sh_prefix = 0u;
        sh_mask = 0u;
        sh_rem_k = top_k_pools;
        sh_out_cnt = 0;
    }
    barrier_lds();

    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - pass * 8;
        uint32_t cur_pref = sh_prefix;
        uint32_t cur_mask = sh_mask;
        if (tid < 256) sh_hist[tid] = 0u;
        barrier_lds();

        for (int p = tid; p < n_vis_pools; p += 1024) {
            uint32_t key = float_to_sortable_u32(sc[p]);
            if ((key & cur_mask) == cur_pref) {
                atomicAdd(&sh_hist[(key >> shift) & 255u], 1u);
            }
        }
        barrier_lds();

        if (tid == 0) {
            int rem = sh_rem_k;
            int acc = 0;
            for (int b = 255; b >= 0; --b) {
                int c = (int)sh_hist[b];
                if (acc + c >= rem) {
                    sh_prefix = cur_pref | ((uint32_t)b << shift);
                    sh_mask = cur_mask | (0xffu << shift);
                    sh_rem_k = rem - acc;
                    break;
                }
                acc += c;
            }
        }
        barrier_lds();
    }

    uint32_t thresh = sh_prefix;
    int wid = tid >> 5;
    int lane = tid & 31;
    // Pass 1: deterministic ascending-pool-idx gather of all strictly greater pools (`key > thresh`)
    for (int base = 0; base < n_vis_pools; base += 1024) {
        int cur_cnt = sh_out_cnt;
        if (cur_cnt >= top_k_pools) break;
        int p = base + tid;
        bool hit = (p < n_vis_pools) && (float_to_sortable_u32(sc[p]) > thresh);
        uint32_t mask = (uint32_t)__ballot(hit);
        int w_cnt = __popc(mask);
        int w_rank = __popc(mask & ((lane == 0) ? 0u : (0xffffffffu >> (32 - lane))));
        if (lane == 0) sh_warp_cnt[wid] = w_cnt;
        barrier_lds();

        if (wid == 0) {
            int x = sh_warp_cnt[lane];
            int incl = x;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int y = __shfl_up(incl, off, 32);
                if (lane >= off) incl += y;
            }
            sh_warp_cnt[lane] = incl - x;
        }
        barrier_lds();

        int global_rank = cur_cnt + sh_warp_cnt[wid] + w_rank;
        if (hit && global_rank < top_k_pools && (global_rank * 4 + 3) < max_sel) {
            int out_p = global_rank * 4;
            int base_pos = p * 4;
            dst[out_p + 0] = base_pos + 0;
            dst[out_p + 1] = base_pos + 1;
            dst[out_p + 2] = base_pos + 2;
            dst[out_p + 3] = base_pos + 3;
        }
        if (wid == 31 && lane == 0) {
            sh_out_cnt = min(top_k_pools, cur_cnt + sh_warp_cnt[31] + w_cnt);
        }
        barrier_lds();
    }

    // Pass 2: deterministic ascending-pool-idx gather of remaining tied pools (`key == thresh`)
    for (int base = 0; base < n_vis_pools; base += 1024) {
        int cur_cnt = sh_out_cnt;
        if (cur_cnt >= top_k_pools) break;
        int p = base + tid;
        bool hit = (p < n_vis_pools) && (float_to_sortable_u32(sc[p]) == thresh);
        uint32_t mask = (uint32_t)__ballot(hit);
        int w_cnt = __popc(mask);
        int w_rank = __popc(mask & ((lane == 0) ? 0u : (0xffffffffu >> (32 - lane))));
        if (lane == 0) sh_warp_cnt[wid] = w_cnt;
        barrier_lds();

        if (wid == 0) {
            int x = sh_warp_cnt[lane];
            int incl = x;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int y = __shfl_up(incl, off, 32);
                if (lane >= off) incl += y;
            }
            sh_warp_cnt[lane] = incl - x; // exclusive warp offset
        }
        barrier_lds();

        int global_rank = cur_cnt + sh_warp_cnt[wid] + w_rank;
        if (hit && global_rank < top_k_pools && (global_rank * 4 + 3) < max_sel) {
            int out_p = global_rank * 4;
            int base_pos = p * 4;
            dst[out_p + 0] = base_pos + 0;
            dst[out_p + 1] = base_pos + 1;
            dst[out_p + 2] = base_pos + 2;
            dst[out_p + 3] = base_pos + 3;
        }
        if (tid == 0) {
            int chunk_tot = sh_warp_cnt[31] + w_cnt; // Note: wait only wid==31 knows its w_cnt -> read safely below
            (void)chunk_tot;
        }
        if (wid == 31 && lane == 0) {
            sh_out_cnt = min(top_k_pools, cur_cnt + sh_warp_cnt[31] + w_cnt);
        }
        barrier_lds();
    }

    int out_pools = min(sh_out_cnt, top_k_pools);
    int base_tail_out = out_pools * 4;
    if (tid < tail_len && (base_tail_out + tid) < max_sel) {
        dst[base_tail_out + tid] = tail_start + tid;
    }
    if (tid == 0) {
        sel_counts[t] = min(max_sel, base_tail_out + tail_len);
    }
}

// NoPE Sparse/Dense FP8 MLA Flash-Decode (`kv_lora_rank == 512`, `8` query heads/block, `16` dims/lane).
// Launch: grid = (num_splits, nt, ceil(n_head / 8)), block = 256.
extern "C" __global__ void __launch_bounds__(256, 2) mla_nope_flash_decode_fp8_gfx12(
    const float* __restrict__ q_absorbed, // [nt, n_head, 512]
    const uint8_t* __restrict__ c_pages,  // [num_pages, page_size, 512]
    const float* __restrict__ c_scales,   // [num_pages, page_size]
    const int32_t* __restrict__ block_table, // [max_pages]
    const int32_t* __restrict__ sel_indices, // nullable [nt, max_sel]
    const int32_t* __restrict__ sel_counts,  // nullable [nt]
    int max_sel,
    int seq_len,
    int page_size,
    int n_head,
    float kq_scale,
    int start_pos,
    int nt,
    int items_per_split,
    int num_splits,
    float* __restrict__ partial_acc,      // [num_splits, nt, n_head, 512]
    float* __restrict__ partial_ml,       // [num_splits, nt, n_head, 2]
    float* __restrict__ out               // [nt, n_head, 512] (written directly if num_splits == 1)
) {
    int split_idx = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int qh = (int)blockIdx.z * 8 + wid;
    if (t >= nt || qh >= n_head) return;

    int causal_len = min(seq_len, start_pos + t + 1);
    int total_items = (sel_indices && sel_counts) ? min(causal_len, sel_counts[t]) : causal_len;
    int i_start = split_idx * items_per_split;
    int i_end = min(total_items, i_start + items_per_split);
    int d_base = lane * 16;

    if (i_start >= i_end) {
        if (num_splits == 1) {
            float* out_ptr = out + ((size_t)t * (size_t)n_head + (size_t)qh) * 512u + (size_t)d_base;
            #pragma unroll
            for (int i = 0; i < 16; ++i) out_ptr[i] = 0.0f;
        } else if (lane == 0) {
            size_t base_idx = ((size_t)split_idx * (size_t)nt + (size_t)t) * (size_t)n_head + (size_t)qh;
            partial_ml[base_idx * 2u + 0u] = -1e30f;
            partial_ml[base_idx * 2u + 1u] = 0.0f;
        }
        return;
    }

    const float* q_ptr = q_absorbed + ((size_t)t * (size_t)n_head + (size_t)qh) * 512u + (size_t)d_base;
    float q_reg[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) q_reg[i] = q_ptr[i];

    __shared__ __align__(16) uint8_t sh_c[16 * 512];
    __shared__ float sh_csc[16];

    float m_run = -1e30f;
    float l_run = 0.0f;
    float acc_reg[16] = {
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
    };

    for (int tile_start = i_start; tile_start < i_end; tile_start += 16) {
        int valid_items = min(16, i_end - tile_start);
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int j = pass * 8 + wid;
            if (j < valid_items) {
                int idx = tile_start + j;
                int pos = sel_indices ? sel_indices[(size_t)t * (size_t)max_sel + (size_t)idx] : idx;
                int pg = pos / page_size;
                int off = pos - pg * page_size;
                int phys_pg = block_table[pg];
                size_t s_idx = (size_t)phys_pg * (size_t)page_size + (size_t)off;
                *(uint4*)(sh_c + j * 512 + lane * 16) =
                    *(const uint4*)(c_pages + s_idx * 512u + (size_t)lane * 16u);
                if (lane == 0) sh_csc[j] = c_scales[s_idx];
            }
        }
        barrier_lds();

        for (int j = 0; j < valid_items; ++j) {
            float sc = sh_csc[j];
            int j_off = j * 512 + d_base;
            uint64_t k_lo = *(const uint64_t*)(sh_c + j_off);
            uint64_t k_hi = *(const uint64_t*)(sh_c + j_off + 8);
            float f[16];
            fp8x8_e4m3_to_f32(k_lo, f);
            fp8x8_e4m3_to_f32(k_hi, f + 8);

            float dot_part = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                dot_part += q_reg[i] * f[i];
            }
            float score = warp_reduce_sum(dot_part) * (sc * kq_scale);
            float m_new = fmaxf(m_run, score);
            float alpha = expf(m_run - m_new);
            float prob = expf(score - m_new);
            l_run = l_run * alpha + prob;
            m_run = m_new;

            float pv = prob * sc;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                acc_reg[i] = acc_reg[i] * alpha + pv * f[i];
            }
        }
        barrier_lds();
    }

    if (num_splits == 1) {
        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        float* out_ptr = out + ((size_t)t * (size_t)n_head + (size_t)qh) * 512u + (size_t)d_base;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            out_ptr[i] = acc_reg[i] * inv_l;
        }
    } else {
        size_t base_idx = ((size_t)split_idx * (size_t)nt + (size_t)t) * (size_t)n_head + (size_t)qh;
        float* p_acc = partial_acc + base_idx * 512u + (size_t)d_base;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            p_acc[i] = acc_reg[i];
        }
        if (lane == 0) {
            partial_ml[base_idx * 2u + 0u] = m_run;
            partial_ml[base_idx * 2u + 1u] = l_run;
        }
    }
}

// Deterministic Wave32 log-sum-exp reduction over MLA Flash-Decoding splits (`kv_lora_rank == 512`).
// Grid = (n_head, nt, 1), Block = (32, 1, 1).
extern "C" __global__ void mla_flash_decode_reduce_f32(
    const float* __restrict__ partial_acc, // [num_splits, nt, n_head, 512]
    const float* __restrict__ partial_ml,  // [num_splits, nt, n_head, 2]
    int n_head,
    int nt,
    int num_splits,
    float* __restrict__ out                // [nt, n_head, 512]
) {
    int qh = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int lane = (int)threadIdx.x;
    if (qh >= n_head || lane >= 32 || t >= nt) return;
    int d_base = lane * 16;

    size_t stride_split = (size_t)nt * (size_t)n_head;
    size_t ht_off = (size_t)t * (size_t)n_head + (size_t)qh;

    float m_tot = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        size_t idx = (size_t)s * stride_split + ht_off;
        if (partial_ml[idx * 2u + 1u] > 0.0f) {
            m_tot = fmaxf(m_tot, partial_ml[idx * 2u + 0u]);
        }
    }

    float l_tot = 0.0f;
    float acc[16] = {
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
    };
    for (int s = 0; s < num_splits; ++s) {
        size_t idx = (size_t)s * stride_split + ht_off;
        float l_s = partial_ml[idx * 2u + 1u];
        if (l_s > 0.0f) {
            float w = expf(partial_ml[idx * 2u + 0u] - m_tot);
            l_tot += l_s * w;
            const float* p_acc = partial_acc + idx * 512u + (size_t)d_base;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                acc[i] += p_acc[i] * w;
            }
        }
    }

    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float* out_ptr = out + ht_off * 512u + (size_t)d_base;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        out_ptr[i] = acc[i] * inv_l;
    }
}

// Split `q_b` output `[nt, n_head, d_nope + rope_dim]` into contiguous `q_nope [nt, n_head, d_nope]`
// and interleaved-RoPE `q_pe_out [nt, n_head, rope_dim]` (`GlmMoeDsaAttention`).
// Grid = (n_head, nt, 1), Block = (256, 1, 1).
extern "C" __global__ void mla_q_split_rope_interleave_f32(
    const float* __restrict__ q_raw,
    float* __restrict__ q_nope,
    float* __restrict__ q_pe_out,
    int n_head,
    int d_nope,
    int rope_dim,
    int start_pos,
    float freq_base,
    int nt
) {
    int h = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (h >= n_head || t >= nt) return;

    int d_qk = d_nope + rope_dim;
    size_t th = (size_t)t * (size_t)n_head + (size_t)h;
    const float* src = q_raw + th * (size_t)d_qk;
    float* dst_nope = q_nope + th * (size_t)d_nope;
    float* dst_pe = q_pe_out + th * (size_t)rope_dim;

    for (int d = tid; d < d_nope; d += 256) {
        dst_nope[d] = src[d];
    }
    int half_r = rope_dim >> 1;
    if (tid < half_r) {
        const float* pe_src = src + d_nope;
        float q1 = pe_src[2 * tid];
        float q2 = pe_src[2 * tid + 1];
        float theta = (float)(start_pos + t) * powf(freq_base, -2.0f * (float)tid / (float)rope_dim);
        float s, c;
        __sincosf(theta, &s, &c);
        dst_pe[tid] = q1 * c - q2 * s;
        dst_pe[half_r + tid] = q2 * c + q1 * s;
    }
}

// Split `kv_a_proj_with_mqa` output `[nt, kv_lora_rank + rope_dim]` into contiguous `kv_cmpr [nt, kv_lora_rank]`
// and append interleaved-RoPE `k_pe` directly into paged BF16 `k_pe_pages [num_pages, page_size, rope_dim]`.
// Grid = (nt, 1, 1), Block = (256, 1, 1).
extern "C" __global__ void mla_split_kv_rope_append_bf16(
    const float* __restrict__ kv_mqa,
    float* __restrict__ kv_cmpr_out,
    uint16_t* __restrict__ k_pe_pages,
    const int32_t* __restrict__ page_ids,
    const int32_t* __restrict__ page_offs,
    int kv_lora_rank,
    int rope_dim,
    int page_size,
    int start_pos,
    float freq_base,
    int nt
) {
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (t >= nt) return;

    int stride = kv_lora_rank + rope_dim;
    const float* src = kv_mqa + (size_t)t * (size_t)stride;
    float* dst_c = kv_cmpr_out + (size_t)t * (size_t)kv_lora_rank;
    for (int d = tid; d < kv_lora_rank; d += 256) {
        dst_c[d] = src[d];
    }

    int half_r = rope_dim >> 1;
    if (tid < half_r) {
        const float* pe_src = src + kv_lora_rank;
        float k1 = pe_src[2 * tid];
        float k2 = pe_src[2 * tid + 1];
        float theta = (float)(start_pos + t) * powf(freq_base, -2.0f * (float)tid / (float)rope_dim);
        float s, c;
        __sincosf(theta, &s, &c);
        size_t slot = (size_t)page_ids[t] * (size_t)page_size + (size_t)page_offs[t];
        uint16_t* dst_kpe = k_pe_pages + slot * (size_t)rope_dim;
        dst_kpe[tid] = f32_to_bf16_u16(k1 * c - k2 * s);
        dst_kpe[half_r + tid] = f32_to_bf16_u16(k2 * c + k1 * s);
    }
}

// Apply interleaved RoPE (`0..rope_dim`) to DSA indexer `iq [nt, n_idx_head, idx_dim]` in-place
// and append rotated `ik [nt, idx_dim]` into unpooled BF16 `idx_k_pages [num_pages, page_size, idx_dim]`.
// Grid = (nt, 1, 1), Block = (256, 1, 1).
extern "C" __global__ void dsa_idx_rope_append_bf16(
    float* __restrict__ iq,
    const float* __restrict__ ik,
    uint16_t* __restrict__ idx_k_pages,
    const int32_t* __restrict__ page_ids,
    const int32_t* __restrict__ page_offs,
    int n_idx_head,
    int idx_dim,
    int rope_dim,
    int page_size,
    int start_pos,
    float freq_base,
    int nt
) {
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (t >= nt) return;

    int half_r = rope_dim >> 1;
    int total_q_pairs = n_idx_head * half_r;
    float pos_f = (float)(start_pos + t);
    float* iq_t = iq + (size_t)t * (size_t)n_idx_head * (size_t)idx_dim;

    for (int idx = tid; idx < total_q_pairs; idx += 256) {
        int h = idx / half_r;
        int p = idx - h * half_r;
        float* qh = iq_t + (size_t)h * (size_t)idx_dim;
        float q1 = qh[2 * p];
        float q2 = qh[2 * p + 1];
        float theta = pos_f * powf(freq_base, -2.0f * (float)p / (float)rope_dim);
        float s, c;
        __sincosf(theta, &s, &c);
        qh[p] = q1 * c - q2 * s;
        qh[half_r + p] = q2 * c + q1 * s;
    }

    const float* ik_t = ik + (size_t)t * (size_t)idx_dim;
    size_t slot = (size_t)page_ids[t] * (size_t)page_size + (size_t)page_offs[t];
    uint16_t* dst_k = idx_k_pages + slot * (size_t)idx_dim;
    if (tid < half_r) {
        float k1 = ik_t[2 * tid];
        float k2 = ik_t[2 * tid + 1];
        float theta = pos_f * powf(freq_base, -2.0f * (float)tid / (float)rope_dim);
        float s, c;
        __sincosf(theta, &s, &c);
        dst_k[tid] = f32_to_bf16_u16(k1 * c - k2 * s);
        dst_k[half_r + tid] = f32_to_bf16_u16(k2 * c + k1 * s);
    } else if (tid >= rope_dim && tid < idx_dim) {
        dst_k[tid] = f32_to_bf16_u16(ik_t[tid]);
    }
}

// Unpooled (`kpool == 1`) DSA Lightning Indexer Stage A: score causal tokens (`grid = (ceil(max_len/4), nt, 1)`, `block = 128`).
extern "C" __global__ void dsa_lightning_score_f32(
    const float* __restrict__ iq,
    const float* __restrict__ weights,
    const uint16_t* __restrict__ idx_k_pages,
    const int32_t* __restrict__ block_table,
    float* __restrict__ scores_out,
    int score_stride,
    int n_indexer_head,
    int page_size,
    int start_pos,
    float w_scale,
    int nt
) {
    int t = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int p = (int)blockIdx.x * 4 + wid;
    if (t >= nt) return;

    int causal_len = start_pos + t + 1;
    if (p >= causal_len) return;

    int pg_idx = p / page_size;
    int off = p - pg_idx * page_size;
    int phys_pg = block_table[pg_idx];
    const uint2* kp_u2 = (const uint2*)(idx_k_pages + ((size_t)phys_pg * (size_t)page_size + (size_t)off) * 128u);
    uint2 h4 = kp_u2[lane];
    float k0 = rd_bf16_u16((uint16_t)(h4.x & 0xffffu));
    float k1 = rd_bf16_u16((uint16_t)(h4.x >> 16));
    float k2 = rd_bf16_u16((uint16_t)(h4.y & 0xffffu));
    float k3 = rd_bf16_u16((uint16_t)(h4.y >> 16));

    const float* iq_t = iq + (size_t)t * (size_t)n_indexer_head * 128u;
    const float* w_t = weights + (size_t)t * (size_t)n_indexer_head;
    float total_score = 0.0f;
    for (int h = 0; h < n_indexer_head; ++h) {
        float4 q4 = ((const float4*)(iq_t + (size_t)h * 128u))[lane];
        float dot = warp_reduce_sum(k0 * q4.x + k1 * q4.y + k2 * q4.z + k3 * q4.w);
        if (lane == 0 && dot > 0.0f) {
            total_score += (w_t[h] * w_scale) * dot;
        }
    }
    if (lane == 0) {
        scores_out[(size_t)t * (size_t)score_stride + (size_t)p] = total_score;
    }
}

// Unpooled (`kpool == 1`) DSA Lightning Indexer Stage B: exact 4-pass 8-bit radix top-k token select (`grid = (nt, 1, 1)`, `block = 1024`).
extern "C" __global__ void dsa_topk_select_i32(
    const float* __restrict__ scores,
    int score_stride,
    int32_t* __restrict__ sel_indices,
    int32_t* __restrict__ sel_counts,
    int max_sel,
    int top_k,
    int start_pos,
    int nt
) {
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (t >= nt) return;

    int causal_len = start_pos + t + 1;
    int k_lim = min(top_k, max_sel);
    int32_t* dst = sel_indices + (size_t)t * (size_t)max_sel;

    if (causal_len <= k_lim) {
        for (int pos = tid; pos < causal_len; pos += 1024) {
            dst[pos] = pos;
        }
        if (tid == 0) sel_counts[t] = causal_len;
        return;
    }

    const float* sc = scores + (size_t)t * (size_t)score_stride;
    __shared__ uint32_t sh_hist[256];
    __shared__ uint32_t sh_prefix;
    __shared__ uint32_t sh_mask;
    __shared__ int32_t sh_rem_k;
    __shared__ int32_t sh_out_cnt;
    __shared__ int32_t sh_warp_cnt[32];

    if (tid == 0) {
        sh_prefix = 0u;
        sh_mask = 0u;
        sh_rem_k = k_lim;
        sh_out_cnt = 0;
    }
    barrier_lds();

    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - pass * 8;
        uint32_t cur_pref = sh_prefix;
        uint32_t cur_mask = sh_mask;
        if (tid < 256) sh_hist[tid] = 0u;
        barrier_lds();

        for (int p = tid; p < causal_len; p += 1024) {
            uint32_t key = float_to_sortable_u32(sc[p]);
            if ((key & cur_mask) == cur_pref) {
                atomicAdd(&sh_hist[(key >> shift) & 255u], 1u);
            }
        }
        barrier_lds();

        if (tid == 0) {
            int rem = sh_rem_k;
            int acc = 0;
            for (int b = 255; b >= 0; --b) {
                int c = (int)sh_hist[b];
                if (acc + c >= rem) {
                    sh_prefix = cur_pref | ((uint32_t)b << shift);
                    sh_mask = cur_mask | (0xffu << shift);
                    sh_rem_k = rem - acc;
                    break;
                }
                acc += c;
            }
        }
        barrier_lds();
    }

    uint32_t thresh = sh_prefix;
    for (int p = tid; p < causal_len; p += 1024) {
        uint32_t key = float_to_sortable_u32(sc[p]);
        if (key > thresh) {
            int slot = atomicAdd(&sh_out_cnt, 1);
            if (slot < k_lim) {
                dst[slot] = p;
            }
        }
    }
    barrier_lds();

    int wid = tid >> 5;
    int lane = tid & 31;
    for (int base = 0; base < causal_len; base += 1024) {
        int cur_cnt = sh_out_cnt;
        if (cur_cnt >= k_lim) break;
        int p = base + tid;
        bool hit = (p < causal_len) && (float_to_sortable_u32(sc[p]) == thresh);
        uint32_t mask = (uint32_t)__ballot(hit);
        int w_cnt = __popc(mask);
        int w_rank = __popc(mask & ((lane == 0) ? 0u : (0xffffffffu >> (32 - lane))));
        if (lane == 0) sh_warp_cnt[wid] = w_cnt;
        barrier_lds();

        if (wid == 0) {
            int x = sh_warp_cnt[lane];
            int incl = x;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int y = __shfl_up(incl, off, 32);
                if (lane >= off) incl += y;
            }
            sh_warp_cnt[lane] = incl - x;
        }
        barrier_lds();

        int global_rank = cur_cnt + sh_warp_cnt[wid] + w_rank;
        if (hit && global_rank < k_lim) {
            dst[global_rank] = p;
        }
        if (wid == 31 && lane == 0) {
            sh_out_cnt = min(k_lim, cur_cnt + sh_warp_cnt[31] + w_cnt);
        }
        barrier_lds();
    }

    if (tid == 0) {
        sel_counts[t] = min(sh_out_cnt, k_lim);
    }
}

// Decoupled RoPE + FP8 MLA Flash-Decode (`kv_lora_rank == 512`, `rope_dim == 64`, static LDS = 10,304 B <= 16 KiB).
// Launch: grid = (num_splits, nt, ceil(n_head / 8)), block = 256.
extern "C" __global__ void __launch_bounds__(256, 2) mla_rope_flash_decode_fp8_gfx12(
    const float* __restrict__ q_absorbed, // [nt, n_head, 512]
    const float* __restrict__ q_pe,       // [nt, n_head, 64]
    const uint8_t* __restrict__ c_pages,  // [num_pages, page_size, 512]
    const float* __restrict__ c_scales,   // [num_pages, page_size]
    const uint16_t* __restrict__ k_pe_pages, // [num_pages, page_size, 64]
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ sel_indices,
    const int32_t* __restrict__ sel_counts,
    int max_sel,
    int seq_len,
    int page_size,
    int n_head,
    float kq_scale,
    int start_pos,
    int nt,
    int items_per_split,
    int num_splits,
    float* __restrict__ partial_acc,
    float* __restrict__ partial_ml,
    float* __restrict__ out
) {
    int split_idx = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int qh = (int)blockIdx.z * 8 + wid;
    if (t >= nt || qh >= n_head) return;

    int causal_len = min(seq_len, start_pos + t + 1);
    int total_items = (sel_indices && sel_counts) ? min(causal_len, sel_counts[t]) : causal_len;
    int i_start = split_idx * items_per_split;
    int i_end = min(total_items, i_start + items_per_split);
    int d_base = lane * 16;
    int pe_base = lane * 2;

    if (i_start >= i_end) {
        if (num_splits == 1) {
            float* out_ptr = out + ((size_t)t * (size_t)n_head + (size_t)qh) * 512u + (size_t)d_base;
            #pragma unroll
            for (int i = 0; i < 16; ++i) out_ptr[i] = 0.0f;
        } else if (lane == 0) {
            size_t base_idx = ((size_t)split_idx * (size_t)nt + (size_t)t) * (size_t)n_head + (size_t)qh;
            partial_ml[base_idx * 2u + 0u] = -1e30f;
            partial_ml[base_idx * 2u + 1u] = 0.0f;
        }
        return;
    }

    size_t qh_idx = (size_t)t * (size_t)n_head + (size_t)qh;
    const float* q_ptr = q_absorbed + qh_idx * 512u + (size_t)d_base;
    const float* qpe_ptr = q_pe + qh_idx * 64u + (size_t)pe_base;
    float q_reg[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) q_reg[i] = q_ptr[i];
    float qpe0 = qpe_ptr[0];
    float qpe1 = qpe_ptr[1];

    __shared__ __align__(16) uint8_t sh_c[16 * 512];
    __shared__ __align__(16) uint16_t sh_kpe[16 * 64];
    __shared__ float sh_csc[16];

    float m_run = -1e30f;
    float l_run = 0.0f;
    float acc_reg[16] = {
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
    };

    for (int tile_start = i_start; tile_start < i_end; tile_start += 16) {
        int valid_items = min(16, i_end - tile_start);
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int j = pass * 8 + wid;
            if (j < valid_items) {
                int idx = tile_start + j;
                int pos = sel_indices ? sel_indices[(size_t)t * (size_t)max_sel + (size_t)idx] : idx;
                int pg = pos / page_size;
                int off = pos - pg * page_size;
                int phys_pg = block_table[pg];
                size_t s_idx = (size_t)phys_pg * (size_t)page_size + (size_t)off;
                *(uint4*)(sh_c + j * 512 + lane * 16) =
                    *(const uint4*)(c_pages + s_idx * 512u + (size_t)lane * 16u);
                *(uint32_t*)(sh_kpe + j * 64 + pe_base) =
                    *(const uint32_t*)(k_pe_pages + s_idx * 64u + (size_t)pe_base);
                if (lane == 0) sh_csc[j] = c_scales[s_idx];
            }
        }
        barrier_lds();

        for (int j = 0; j < valid_items; ++j) {
            float sc = sh_csc[j];
            int j_off = j * 512 + d_base;
            uint64_t k_lo = *(const uint64_t*)(sh_c + j_off);
            uint64_t k_hi = *(const uint64_t*)(sh_c + j_off + 8);
            float f[16];
            fp8x8_e4m3_to_f32(k_lo, f);
            fp8x8_e4m3_to_f32(k_hi, f + 8);

            uint32_t kpe_pair = *(const uint32_t*)(sh_kpe + j * 64 + pe_base);
            float kpe0 = rd_bf16_u16((uint16_t)(kpe_pair & 0xffffu));
            float kpe1 = rd_bf16_u16((uint16_t)(kpe_pair >> 16));

            float dot_part = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                dot_part += q_reg[i] * f[i];
            }
            float dot_pe = qpe0 * kpe0 + qpe1 * kpe1;
            float score = warp_reduce_sum(dot_part * sc + dot_pe) * kq_scale;
            float m_new = fmaxf(m_run, score);
            float alpha = expf(m_run - m_new);
            float prob = expf(score - m_new);
            l_run = l_run * alpha + prob;
            m_run = m_new;

            float pv = prob * sc;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                acc_reg[i] = acc_reg[i] * alpha + pv * f[i];
            }
        }
        barrier_lds();
    }

    if (num_splits == 1) {
        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        float* out_ptr = out + qh_idx * 512u + (size_t)d_base;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            out_ptr[i] = acc_reg[i] * inv_l;
        }
    } else {
        size_t base_idx = ((size_t)split_idx * (size_t)nt + (size_t)t) * (size_t)n_head + (size_t)qh;
        float* p_acc = partial_acc + base_idx * 512u + (size_t)d_base;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            p_acc[i] = acc_reg[i];
        }
        if (lane == 0) {
            partial_ml[base_idx * 2u + 0u] = m_run;
            partial_ml[base_idx * 2u + 1u] = l_run;
        }
    }
}

// Wave32 BF16 low-rank down projection: `u[t, r] = dot(x[t, :], a_bf16[r, :])`.
// Grid = (ceil(rank / 8), nt, 1), Block = (256, 1, 1) (8 Wave32 warps/block).
extern "C" __global__ __launch_bounds__(256, 4) void lora_down_bf16_f32(
    const float* __restrict__ x,          // [nt, in_dim]
    const uint16_t* __restrict__ a_bf16,  // [rank, in_dim]
    float* __restrict__ u_out,            // [nt, rank]
    int in_dim,
    int rank,
    int nt
) {
    int warp_id = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int r = (int)blockIdx.x * 8 + warp_id;
    int t = (int)blockIdx.y;
    if (r >= rank || t >= nt) return;

    const float* x_row = x + (size_t)t * (size_t)in_dim;
    const uint16_t* a_row = a_bf16 + (size_t)r * (size_t)in_dim;

    float sum = 0.0f;
    int vec4_end = in_dim & ~3;
    for (int j = lane * 4; j < vec4_end; j += 128) {
        float4 xv = *reinterpret_cast<const float4*>(x_row + j);
        uint2 av = *reinterpret_cast<const uint2*>(a_row + j);
        float a0 = __uint_as_float((av.x & 0xffffu) << 16);
        float a1 = __uint_as_float(av.x & 0xffff0000u);
        float a2 = __uint_as_float((av.y & 0xffffu) << 16);
        float a3 = __uint_as_float(av.y & 0xffff0000u);
        sum = fmaf(xv.x, a0, sum);
        sum = fmaf(xv.y, a1, sum);
        sum = fmaf(xv.z, a2, sum);
        sum = fmaf(xv.w, a3, sum);
    }
    for (int j = vec4_end + lane; j < in_dim; j += 32) {
        float av = __uint_as_float(((uint32_t)a_row[j]) << 16);
        sum = fmaf(x_row[j], av, sum);
    }

    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        sum += __shfl_xor(sum, mask, 32);
    }
    if (lane == 0) {
        u_out[(size_t)t * (size_t)rank + (size_t)r] = sum;
    }
}

// Fused 8-token LDS-tiled BF16 low-rank up projection + scaled accumulate:
// `y[t, o] += scale * dot(u[t, 0..rank], b_bf16[o, 0..rank])`.
// Static LDS = 8 * 132 * 4 = 4,224 B (<= 16,384 B RDNA4 full occupancy).
// Grid = (ceil(out_dim / 256), ceil(nt / 8), 1), Block = (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void lora_up_add_bf16_f32(
    const float* __restrict__ u_in,       // [nt, rank]
    const uint16_t* __restrict__ b_bf16,  // [out_dim, rank]
    float* __restrict__ y_inout,          // [nt, out_dim]
    int rank,
    int out_dim,
    int nt,
    float scale
) {
    __shared__ float s_u[8][132];

    int tid = (int)threadIdx.x;
    int o = (int)blockIdx.x * 256 + tid;
    int t0 = (int)blockIdx.y * 8;
    int t_cnt = nt - t0;
    if (t_cnt > 8) t_cnt = 8;
    if (t_cnt <= 0) return;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint16_t* b_row = (o < out_dim) ? (b_bf16 + (size_t)o * (size_t)rank) : nullptr;

    for (int k0 = 0; k0 < rank; k0 += 128) {
        int chunk_r = rank - k0;
        if (chunk_r > 128) chunk_r = 128;
        int total_lds = t_cnt * chunk_r;
        for (int idx = tid; idx < total_lds; idx += 256) {
            int ti = idx / chunk_r;
            int ki = idx - ti * chunk_r;
            s_u[ti][ki] = u_in[(size_t)(t0 + ti) * (size_t)rank + (size_t)(k0 + ki)];
        }
        barrier_lds();

        if (b_row != nullptr) {
            for (int ki = 0; ki < chunk_r; ++ki) {
                float bv = __uint_as_float(((uint32_t)b_row[k0 + ki]) << 16);
                #pragma unroll
                for (int ti = 0; ti < 8; ++ti) {
                    if (ti < t_cnt) {
                        acc[ti] = fmaf(s_u[ti][ki], bv, acc[ti]);
                    }
                }
            }
        }
        barrier_lds();
    }

    if (o < out_dim) {
        for (int ti = 0; ti < t_cnt; ++ti) {
            size_t y_idx = (size_t)(t0 + ti) * (size_t)out_dim + (size_t)o;
            y_inout[y_idx] = fmaf(scale, acc[ti], y_inout[y_idx]);
        }
    }
}

// ========================= GROUP H: PAGED QSA SPARSE GQA & TOKEN PENALTIES =========================

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = __float_as_uint(v);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

// Pool newly completed 4-token raw QSA indexer keys `[4*p .. 4*p+4)` into paged BF16 `kpool_pages [num_pages, 4, 128]`.
// Grid = (n_new_pools, 1, 1), Block = (128, 1, 1).
extern "C" __global__ void qsa_pool_paged_bf16(
    const float* __restrict__ k_raw,      // [nt, 128]
    const float* __restrict__ k_norm_w,   // [128]
    const float* __restrict__ tail_in,    // [3, 128] (pre-batch incomplete tail for pos < start_pos)
    const int32_t* __restrict__ page_ids, // [nt]
    uint16_t* __restrict__ kpool_pages,   // [num_pages, 4, 128]
    int p_first,
    int n_new_pools,
    int start_pos,
    int rope_dim,
    float freq_base,
    float eps,
    int num_pages
) {
    int p_rel = (int)blockIdx.x;
    int d = (int)threadIdx.x;
    if (p_rel >= n_new_pools || d >= 128) return;
    int p = p_first + p_rel;
    int base_pos = p * 4;

    float sum = 0.0f;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        int pos_m = base_pos + m;
        if (pos_m < start_pos) {
            sum += tail_in[(size_t)m * 128u + (size_t)d];
        } else {
            sum += k_raw[(size_t)(pos_m - start_pos) * 128u + (size_t)d];
        }
    }
    float mean = sum * 0.25f;

    float ss = warp_reduce_sum(mean * mean);
    __shared__ float sh_warp[4];
    __shared__ float sh_val[128];
    int wid = d >> 5;
    int lane = d & 31;
    if (lane == 0) sh_warp[wid] = ss;
    barrier_lds();
    if (wid == 0) {
        float tot = (lane < 4) ? sh_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) sh_warp[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    barrier_lds();
    sh_val[d] = mean * sh_warp[0] * k_norm_w[d];
    barrier_lds();

    int half_r = rope_dim >> 1;
    float out_v = sh_val[d];
    if (d < half_r) {
        float theta = (float)base_pos * powf(freq_base, -2.0f * (float)d / (float)rope_dim);
        float s, c;
        sincosf(theta, &s, &c);
        out_v = sh_val[d] * c - sh_val[d + half_r] * s;
    } else if (d < rope_dim) {
        int pair = d - half_r;
        float theta = (float)base_pos * powf(freq_base, -2.0f * (float)pair / (float)rope_dim);
        float s, c;
        sincosf(theta, &s, &c);
        out_v = sh_val[pair] * s + sh_val[d] * c;
    }

    int tok_rel = (base_pos + 3) - start_pos;
    if (tok_rel < 0) return;
    int phys_pg = page_ids[tok_rel];
    if (phys_pg < 0 || phys_pg >= num_pages) return;
    int pool_in_pg = p & 3;
    kpool_pages[((size_t)phys_pg * 4u + (size_t)pool_in_pg) * 128u + (size_t)d] = f32_to_bf16_bits(out_v);
}

// Save speculative QSA incomplete-tail snapshots (`0..k_snaps`) and update `tail_inout [3, 128]`.
// Grid = (1, 1, 1), Block = (128, 1, 1).
extern "C" __global__ void qsa_save_tail_f32(
    const float* __restrict__ k_raw,      // [nt, 128]
    float* __restrict__ tail_inout,       // [3, 128]
    float* __restrict__ snap_out,         // nullable: base + so * snap_slot_stride + layer_slot * 384
    int snap_slot_stride,
    int k_snaps,
    int start_pos,
    int nt
) {
    int d = (int)threadIdx.x;
    if (d >= 128) return;

    float prev0 = tail_inout[0 * 128 + d];
    float prev1 = tail_inout[1 * 128 + d];
    float prev2 = tail_inout[2 * 128 + d];

    if (snap_out != nullptr && k_snaps > 0) {
        for (int s = 0; s < k_snaps; ++s) {
            int snap_end = start_pos + 1 + s;
            int snap_rem = snap_end & 3;
            int blk_start = snap_end & ~3;
            float* dst = snap_out + (size_t)s * (size_t)snap_slot_stride;
            #pragma unroll
            for (int m = 0; m < 3; ++m) {
                float val = 0.0f;
                if (m < snap_rem) {
                    int pos_m = blk_start + m;
                    if (pos_m < start_pos) {
                        val = (m == 0) ? prev0 : ((m == 1) ? prev1 : prev2);
                    } else {
                        val = k_raw[(size_t)(pos_m - start_pos) * 128u + (size_t)d];
                    }
                }
                dst[(size_t)m * 128u + (size_t)d] = val;
            }
        }
    }

    int end_pos = start_pos + nt;
    int rem = end_pos & 3;
    int blk_start = end_pos & ~3;
    #pragma unroll
    for (int m = 0; m < 3; ++m) {
        if (m < rem) {
            int pos_m = blk_start + m;
            if (pos_m >= start_pos) {
                tail_inout[(size_t)m * 128u + (size_t)d] = k_raw[(size_t)(pos_m - start_pos) * 128u + (size_t)d];
            }
        }
    }
}

// RMSNorm + NeoX half-RoPE in-place on QSA indexer queries `iq [nt, n_idx_h, 128]`.
// Grid = (n_idx_h, nt, 1), Block = (128, 1, 1).
extern "C" __global__ void qsa_prep_iq_rope_f32(
    float* __restrict__ iq,               // [nt, n_idx_h, 128]
    const float* __restrict__ q_norm_w,   // [128]
    const int32_t* __restrict__ pos_ids,  // [nt]
    int n_idx_h,
    int rope_dim,
    float freq_base,
    float eps,
    int nt
) {
    int h = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int d = (int)threadIdx.x;
    if (h >= n_idx_h || t >= nt || d >= 128) return;

    float* row = iq + ((size_t)t * (size_t)n_idx_h + (size_t)h) * 128u;
    float v = row[d];
    float ss = warp_reduce_sum(v * v);

    __shared__ float sh_warp[4];
    __shared__ float sh_val[128];
    int wid = d >> 5;
    int lane = d & 31;
    if (lane == 0) sh_warp[wid] = ss;
    barrier_lds();
    if (wid == 0) {
        float tot = (lane < 4) ? sh_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) sh_warp[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    barrier_lds();
    sh_val[d] = v * sh_warp[0] * q_norm_w[d];
    barrier_lds();

    float pos = (float)pos_ids[t];
    int half_r = rope_dim >> 1;
    float out_v = sh_val[d];
    if (d < half_r) {
        float theta = pos * powf(freq_base, -2.0f * (float)d / (float)rope_dim);
        float s, c;
        sincosf(theta, &s, &c);
        out_v = sh_val[d] * c - sh_val[d + half_r] * s;
    } else if (d < rope_dim) {
        int pair = d - half_r;
        float theta = pos * powf(freq_base, -2.0f * (float)pair / (float)rope_dim);
        float s, c;
        sincosf(theta, &s, &c);
        out_v = sh_val[pair] * s + sh_val[d] * c;
    }
    row[d] = out_v;
}

// Unweighted 4-head ReLU QSA scorer over paged BF16 `kpool_pages [num_pages, 4, 128]`.
// Grid = (ceil(max_vis_pools / 4), nt, 1), Block = (128, 1, 1).
extern "C" __global__ void qsa_kpool_score_f32(
    const float* __restrict__ iq,             // [nt, n_idx_h, 128]
    const uint16_t* __restrict__ kpool_pages, // [num_pages, 4, 128]
    const int32_t* __restrict__ block_table,  // [max_pages]
    float* __restrict__ scores_out,           // [nt, score_stride]
    int score_stride,
    int n_idx_h,
    int start_pos,
    int nt,
    int num_pages
) {
    int t = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int p = (int)blockIdx.x * 4 + wid;
    if (t >= nt) return;

    int causal_len = start_pos + t + 1;
    int n_vis_pools = causal_len >> 2;
    if (p >= n_vis_pools) return;

    int pg_idx = p >> 2;
    int pool_in_pg = p & 3;
    int phys_pg = block_table[pg_idx];
    if (phys_pg < 0 || phys_pg >= num_pages) {
        if (lane == 0) {
            scores_out[(size_t)t * (size_t)score_stride + (size_t)p] = -1e30f;
        }
        return;
    }
    const uint2* kp_u2 = (const uint2*)(kpool_pages + ((size_t)phys_pg * 4u + (size_t)pool_in_pg) * 128u);
    uint2 h4 = kp_u2[lane];
    float k0 = __uint_as_float((h4.x & 0xffffu) << 16);
    float k1 = __uint_as_float(h4.x & 0xffff0000u);
    float k2 = __uint_as_float((h4.y & 0xffffu) << 16);
    float k3 = __uint_as_float(h4.y & 0xffff0000u);

    const float* iq_t = iq + (size_t)t * (size_t)n_idx_h * 128u;
    float total_score = 0.0f;
    for (int h = 0; h < n_idx_h; ++h) {
        float4 q4 = ((const float4*)(iq_t + (size_t)h * 128u))[lane];
        float dot = warp_reduce_sum(k0 * q4.x + k1 * q4.y + k2 * q4.z + k3 * q4.w);
        if (lane == 0 && dot > 0.0f) {
            total_score += dot;
        }
    }
    if (lane == 0) {
        scores_out[(size_t)t * (size_t)score_stride + (size_t)p] = total_score;
    }
}

// RDNA4 gfx1201 GQA-8/12 Sparse Split-KV BF16-WMMA FlashAttention kernel (`DKQ = 256`, `page_size = 16`, `gqa <= 16`).
// All 4 waves (128 threads) keep their 64-dim slice of `Q[gqa, 256]` in registers (`bf16x8 q_reg[4]`, 0 LDS for Q),
// cooperatively unpack 16 selected FP8 KV entries per tile into 10.2 KB LDS, and compute `S = Q @ K^T` and `O += P @ V`
// via native 16x16x16 BF16 WMMA (static LDS = 14,976 B <= 16,384 B).
// Grid = (num_splits, n_head_kv * n_tokens_q, 1), Block = (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 2) void attn_gqa_sparse_wmma_split_fp8_gfx12(
    const float* __restrict__ q,              // [n_tokens_q, n_head, 256]
    const uint8_t* __restrict__ k_pages,
    const uint8_t* __restrict__ v_pages,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ sel_indices,  // [n_tokens_q, max_sel]
    const int32_t* __restrict__ sel_counts,   // [n_tokens_q]
    int max_sel,
    int seq_len,
    int n_head,
    int n_head_kv,
    float kq_scale,
    int n_tokens_q,
    int items_per_split,
    int num_splits,
    int num_pages,
    float* __restrict__ partial_acc,          // [num_splits, n_tokens_q, n_head, 256]
    float* __restrict__ partial_ml,           // [num_splits, n_tokens_q, n_head, 2]
    float* __restrict__ out                   // [n_tokens_q, n_head, 256]
) {
    int split_idx = (int)blockIdx.x;
    int combo = (int)blockIdx.y;
    int kh = combo % n_head_kv;
    int t = combo / n_head_kv;
    int gqa = n_head / n_head_kv;
    if (t >= n_tokens_q || gqa > 16) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;   // 0..3 -> 64 dims of DKQ = 256 each
    int lane = tid & 31;
    int mn = lane & 15;   // 0..15 -> query head within GQA group (0..gqa-1) or d_in_tile
    int k_off = (lane >> 4) * 8;
    int d_wave = wid * 64;

    int sel_cnt = min(max_sel, sel_counts[t]);
    int s_start = split_idx * items_per_split;
    int s_end = min(sel_cnt, s_start + items_per_split);

    if (s_start >= s_end) {
        if (num_splits == 1) {
            if (mn < gqa) {
                int qh = kh * gqa + mn;
                float* out_ptr = out + ((size_t)t * (size_t)n_head + (size_t)qh) * 256u + d_wave;
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        out_ptr[dt * 16 + k_off + i] = 0.0f;
                    }
                }
            }
        } else if (wid == 0 && lane < gqa) {
            int qh = kh * gqa + lane;
            size_t base_idx = ((size_t)split_idx * (size_t)n_tokens_q + (size_t)t) * (size_t)n_head + (size_t)qh;
            partial_ml[base_idx * 2u + 0u] = -1e30f;
            partial_ml[base_idx * 2u + 1u] = 0.0f;
        }
        return;
    }

    _Float16 zero_h = (_Float16)0.0f;
    f16x8 q_reg[4];
    if (mn < gqa) {
        int qh = kh * gqa + mn;
        const float* qp = q + ((size_t)t * (size_t)n_head + (size_t)qh) * 256u + d_wave + k_off;
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const float* qd = qp + dt * 16;
            float4 a = *(const float4*)qd;
            float4 b = *(const float4*)(qd + 4);
            q_reg[dt] = {
                (_Float16)fminf(fmaxf(a.x * kq_scale, -65000.0f), 65000.0f),
                (_Float16)fminf(fmaxf(a.y * kq_scale, -65000.0f), 65000.0f),
                (_Float16)fminf(fmaxf(a.z * kq_scale, -65000.0f), 65000.0f),
                (_Float16)fminf(fmaxf(a.w * kq_scale, -65000.0f), 65000.0f),
                (_Float16)fminf(fmaxf(b.x * kq_scale, -65000.0f), 65000.0f),
                (_Float16)fminf(fmaxf(b.y * kq_scale, -65000.0f), 65000.0f),
                (_Float16)fminf(fmaxf(b.z * kq_scale, -65000.0f), 65000.0f),
                (_Float16)fminf(fmaxf(b.w * kq_scale, -65000.0f), 65000.0f)
            };
        }
    } else {
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) q_reg[dt][i] = zero_h;
        }
    }

    union SparseSharedKV {
        _Float16 k[16][260];
        _Float16 vt[256][20];
    };
    __shared__ __align__(16) SparseSharedKV sh_kv;
    __shared__ __align__(16) float sh_s[4][16][16];
    __shared__ __align__(16) _Float16 sh_p[16][20];

    const int32_t* sel_row = sel_indices + (size_t)t * (size_t)max_sel;
    int kv_sub = tid >> 3;        // 0..15
    int d32 = (tid & 7) * 32;     // 0..224

    float m_run = -1e30f;
    float l_run = 0.0f;
    f32x8 o_acc[4];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    for (int s0 = s_start; s0 < s_end; s0 += 16) {
        int tile_valid = min(16, s_end - s0);
        int pos = (kv_sub < tile_valid) ? sel_row[s0 + kv_sub] : -1;
        bool valid = (pos >= 0 && pos < seq_len);
        size_t s_idx = 0;
        if (valid) {
            int pg = block_table[pos >> 4];
            if (pg >= 0 && pg < num_pages) {
                s_idx = ((size_t)pg * 16u + (size_t)(pos & 15)) * (size_t)n_head_kv + (size_t)kh;
                float ksc = k_scales[s_idx];
                const uint8_t* kp = k_pages + s_idx * 256u + d32;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    uint64_t k8 = *(const uint64_t*)(kp + u * 8);
                    float kf8[8];
                    fp8x8_e4m3_to_f32(k8, kf8);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        sh_kv.k[kv_sub][d32 + u * 8 + j] = (_Float16)(kf8[j] * ksc);
                    }
                }
            } else {
                valid = false;
            }
        }
        if (!valid) {
            #pragma unroll
            for (int j = 0; j < 32; ++j) sh_kv.k[kv_sub][d32 + j] = zero_h;
        }
        barrier_lds();

        // Each wave computes partial S[kv=k_off+i, qh=mn] over its 64 dims of DKQ.
        f32x8 s_part = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            f16x8 k_frag;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                k_frag[i] = sh_kv.k[mn][d_wave + dt * 16 + k_off + i];
            }
            s_part = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(k_frag, q_reg[dt], s_part);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sh_s[wid][mn][k_off + i] = s_part[i];
        }
        barrier_lds();

        float s_tot[8];
        float m_loc = -1e30f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int kv = k_off + i;
            float sv = (kv < tile_valid)
                ? ((sh_s[0][mn][kv] + sh_s[1][mn][kv]) + (sh_s[2][mn][kv] + sh_s[3][mn][kv]))
                : -1e30f;
            s_tot[i] = sv;
            m_loc = fmaxf(m_loc, sv);
        }
        float m_blk = fmaxf(m_loc, __shfl_xor(m_loc, 16, 32));
        float m_new = fmaxf(m_run, m_blk);
        float alpha = (m_run > -1e29f) ? expf_hw(m_run - m_new) : 0.0f;
        float p_sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float p = (m_new > -1e29f && s_tot[i] > -1e29f) ? expf_hw(s_tot[i] - m_new) : 0.0f;
            p_sum += p;
            if (wid == 0) {
                sh_p[mn][k_off + i] = (_Float16)p;
            }
        }
        float l_blk = p_sum + __shfl_xor(p_sum, 16, 32);
        l_run = l_run * alpha + l_blk;
        m_run = m_new;

        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_acc[dt][i] *= alpha;
        }
        barrier_lds();

        if (valid) {
            float vsc = v_scales[s_idx];
            const uint8_t* vp = v_pages + s_idx * 256u + d32;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint64_t v8 = *(const uint64_t*)(vp + u * 8);
                float vf8[8];
                fp8x8_e4m3_to_f32(v8, vf8);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sh_kv.vt[d32 + u * 8 + j][kv_sub] = (_Float16)(vf8[j] * vsc);
                }
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 32; ++j) sh_kv.vt[d32 + j][kv_sub] = zero_h;
        }
        barrier_lds();

        f16x8 p_frag;
        #pragma unroll
        for (int i = 0; i < 8; ++i) p_frag[i] = sh_p[mn][k_off + i];
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            f16x8 v_frag;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                v_frag[i] = sh_kv.vt[d_wave + dt * 16 + mn][k_off + i];
            }
            o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v_frag, p_frag, o_acc[dt]);
        }
        barrier_lds();
    }

    if (mn < gqa) {
        int qh = kh * gqa + mn;
        if (num_splits == 1) {
            float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
            float* out_ptr = out + ((size_t)t * (size_t)n_head + (size_t)qh) * 256u + d_wave;
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    out_ptr[dt * 16 + k_off + i] = o_acc[dt][i] * inv_l;
                }
            }
        } else {
            size_t base_idx = ((size_t)split_idx * (size_t)n_tokens_q + (size_t)t) * (size_t)n_head + (size_t)qh;
            float* pa = partial_acc + base_idx * 256u + d_wave;
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    pa[dt * 16 + k_off + i] = o_acc[dt][i];
                }
            }
            if (wid == 0 && lane < gqa) {
                partial_ml[base_idx * 2u + 0u] = m_run;
                partial_ml[base_idx * 2u + 1u] = l_run;
            }
        }
    }
}

// RDNA4 gfx1201 GQA-8/12 Sparse Split-KV Flash-Decoding / Long-Context Prefill kernel (`DKQ = 256`, `page_size = 16`).
// Attends strictly over QSA selected token indices `sel_indices [n_tokens_q, max_sel]` (`sel_counts [n_tokens_q]`),
// cooperatively loading 16 selected FP8 KV entries per tile into 8 KB LDS across all GQA query heads sharing `kh`.
// Grid = (num_splits, n_head_kv * n_tokens_q, 1), Block = (gqa * 32, 1, 1).
extern "C" __global__ void __launch_bounds__(384, 2) attn_gqa_sparse_split_fp8_gfx12(
    const float* __restrict__ q,              // [n_tokens_q, n_head, 256]
    const uint8_t* __restrict__ k_pages,
    const uint8_t* __restrict__ v_pages,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ sel_indices,  // [n_tokens_q, max_sel]
    const int32_t* __restrict__ sel_counts,   // [n_tokens_q]
    int max_sel,
    int seq_len,
    int n_head,
    int n_head_kv,
    float kq_scale,
    int n_tokens_q,
    int items_per_split,
    int num_splits,
    int num_pages,
    float* __restrict__ partial_acc,          // [num_splits, n_tokens_q, n_head, 256]
    float* __restrict__ partial_ml,           // [num_splits, n_tokens_q, n_head, 2]
    float* __restrict__ out                   // [n_tokens_q, n_head, 256]
) {
    int split_idx = (int)blockIdx.x;
    int combo = (int)blockIdx.y;
    int kh = combo % n_head_kv;
    int t = combo / n_head_kv;
    int tid = (int)threadIdx.x;
    int gqa = n_head / n_head_kv;
    int wid = tid >> 5;
    int lane = tid & 31;
    if (wid >= gqa || t >= n_tokens_q) return;
    int qh = kh * gqa + wid;
    int d_base = lane * 8;

    int sel_cnt = min(max_sel, sel_counts[t]);
    int s_start = split_idx * items_per_split;
    int s_end = min(sel_cnt, s_start + items_per_split);

    if (s_start >= s_end) {
        if (num_splits == 1) {
            float* out_ptr = out + ((size_t)t * (size_t)n_head + (size_t)qh) * 256u + d_base;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                out_ptr[i] = 0.0f;
            }
        } else if (lane == 0) {
            size_t base_idx = ((size_t)split_idx * (size_t)n_tokens_q + (size_t)t) * (size_t)n_head + (size_t)qh;
            partial_ml[base_idx * 2u + 0u] = -1e30f;
            partial_ml[base_idx * 2u + 1u] = 0.0f;
        }
        return;
    }

    const float* q_ptr = q + ((size_t)t * (size_t)n_head + (size_t)qh) * 256u + d_base;
    float q_reg[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q_reg[i] = q_ptr[i];
    }

    __shared__ __align__(16) uint8_t sh_k[16 * 256];
    __shared__ __align__(16) uint8_t sh_v[16 * 256];
    __shared__ float sh_ksc[16];
    __shared__ float sh_vsc[16];

    int block_threads = gqa * 32;
    const int32_t* sel_row = sel_indices + (size_t)t * (size_t)max_sel;

    float m_run = -1e30f;
    float l_run = 0.0f;
    float acc_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int base = s_start; base < s_end; base += 16) {
        int tile_toks = min(16, s_end - base);
        int load_vecs = tile_toks * 16;
        for (int idx = tid; idx < load_vecs; idx += block_threads) {
            int tt = idx >> 4;
            int c16 = (idx & 15) << 4;
            int lds_off = (tt << 8) + c16;
            int pos = sel_row[base + tt];
            int phys_pg = (pos >= 0 && pos < seq_len) ? block_table[pos >> 4] : -1;
            if (phys_pg >= 0 && phys_pg < num_pages) {
                int off_in_pg = pos & 15;
                size_t s_idx = ((size_t)phys_pg * 16u + (size_t)off_in_pg) * (size_t)n_head_kv + (size_t)kh;
                size_t g_off = s_idx * 256u + (size_t)c16;
                *(uint4*)(sh_k + lds_off) = *(const uint4*)(k_pages + g_off);
                *(uint4*)(sh_v + lds_off) = *(const uint4*)(v_pages + g_off);
                if ((idx & 15) == 0) {
                    sh_ksc[tt] = k_scales[s_idx];
                    sh_vsc[tt] = v_scales[s_idx];
                }
            } else {
                *(uint4*)(sh_k + lds_off) = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(sh_v + lds_off) = make_uint4(0u, 0u, 0u, 0u);
                if ((idx & 15) == 0) {
                    sh_ksc[tt] = 0.0f;
                    sh_vsc[tt] = 0.0f;
                }
            }
        }
        barrier_lds();

        for (int j = 0; j < tile_toks; ++j) {
            float ksc = sh_ksc[j];
            float vsc = sh_vsc[j];
            int j_off = (j << 8) + d_base;
            uint64_t k8 = *(const uint64_t*)(sh_k + j_off);
            uint64_t v8 = *(const uint64_t*)(sh_v + j_off);
            float kf8[8], vf8[8];
            fp8x8_e4m3_to_f32(k8, kf8);
            fp8x8_e4m3_to_f32(v8, vf8);

            float dot_part = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot_part += q_reg[i] * kf8[i];
            }
            float score = warp_reduce_sum(dot_part) * (ksc * kq_scale);
            float m_new = fmaxf(m_run, score);
            float alpha = expf_hw(m_run - m_new);
            float prob = expf_hw(score - m_new);
            l_run = l_run * alpha + prob;
            m_run = m_new;

            float pv = prob * vsc;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc_reg[i] = acc_reg[i] * alpha + pv * vf8[i];
            }
        }
        barrier_lds();
    }

    if (num_splits == 1) {
        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        float* out_ptr = out + ((size_t)t * (size_t)n_head + (size_t)qh) * 256u + d_base;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out_ptr[i] = acc_reg[i] * inv_l;
        }
    } else {
        size_t base_idx = ((size_t)split_idx * (size_t)n_tokens_q + (size_t)t) * (size_t)n_head + (size_t)qh;
        float* p_acc = partial_acc + base_idx * 256u + d_base;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            p_acc[i] = acc_reg[i];
        }
        if (lane == 0) {
            partial_ml[base_idx * 2u + 0u] = m_run;
            partial_ml[base_idx * 2u + 1u] = l_run;
        }
    }
}

// Apply repetition, presence, and frequency penalties to `logits [nt, vocab_size]` over unique `(pen_ids, pen_counts)`.
// Grid = (ceil(n_pen / 256), nt, 1), Block = (256, 1, 1).
extern "C" __global__ void apply_token_penalties_f32(
    float* __restrict__ logits,
    const uint32_t* __restrict__ pen_ids,
    const uint32_t* __restrict__ pen_counts,
    int n_pen,
    int vocab_size,
    int nt,
    float rep_penalty,
    float pres_penalty,
    float freq_penalty
) {
    int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    int t = (int)blockIdx.y;
    if (idx >= n_pen || t >= nt) return;

    uint32_t tok = pen_ids[idx];
    uint32_t cnt = pen_counts[idx];
    if (tok >= (uint32_t)vocab_size || cnt == 0u) return;

    size_t off = (size_t)t * (size_t)vocab_size + (size_t)tok;
    float v = logits[off];
    if (!isfinite(v) || v <= -1e29f) return;

    if (rep_penalty > 0.0f && rep_penalty != 1.0f) {
        v = (v > 0.0f) ? (v / rep_penalty) : (v * rep_penalty);
    }
    v -= pres_penalty + freq_penalty * (float)cnt;
    logits[off] = v;
}

// ========================= GROUP I: DEEPSEEK-V4.1 & DSPARK =========================

__device__ __forceinline__ float dsv41_fp16_to_f32(uint16_t bits) {
    __half_raw hr;
    hr.x = bits;
    return __half2float(__half(hr));
}

__device__ __forceinline__ uint16_t dsv41_f32_to_fp16_u16(float v) {
    __half h = __float2half_rn(v);
    __half_raw hr(h);
    return hr.x;
}

__device__ __forceinline__ float dsv41_yarn_theta(
    int p,
    int rope_dim,
    float freq_base,
    float yarn_scale,
    int orig_ctx,
    float beta_fast,
    float beta_slow
) {
    float theta_extrap = powf(freq_base, -2.0f * (float)p / (float)rope_dim);
    if (yarn_scale <= 1.0f) {
        return theta_extrap;
    }
    const float two_pi = 6.28318530717958647692f;
    float denom_log = 2.0f * logf(freq_base);
    float raw_low = (float)rope_dim * logf((float)orig_ctx / (beta_fast * two_pi)) / denom_log;
    float raw_high = (float)rope_dim * logf((float)orig_ctx / (beta_slow * two_pi)) / denom_log;
    float low = fmaxf(0.0f, floorf(raw_low));
    float high = fminf((float)(rope_dim - 1), ceilf(raw_high));
    float ramp = fminf(fmaxf(((float)p - low) / fmaxf(high - low, 0.001f), 0.0f), 1.0f);
    float extrap_factor = 1.0f - ramp;
    return (theta_extrap / yarn_scale) * (1.0f - extrap_factor) + theta_extrap * extrap_factor;
}

// Sqrt-Softplus + correction-bias MoE top-k router (`expert_gating_func = 4`, `n_experts <= 512`, `top_k <= 16`).
// Grid = (nt, 1, 1), Block = (32, 1, 1).
extern "C" __global__ void moe_topk_sqrtsoftplus_bias_f32(
    const float* __restrict__ logits, // [nt, n_experts]
    const float* __restrict__ bias,   // nullable [n_experts]
    int32_t* __restrict__ top_idx,    // [nt, top_k]
    float* __restrict__ top_wts,      // [nt, top_k]
    int n_experts,
    int top_k,
    int norm_weights,
    float routed_scale
) {
    int t = (int)blockIdx.x;
    int lane = (int)threadIdx.x;
    const float* lr = logits + (size_t)t * (size_t)n_experts;

    float p_arr[16];
    float sc_arr[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int e = lane + (i << 5);
        if (e < n_experts) {
            float sp = softplusf_fast(lr[e]);
            float p = sqrtf(fmaxf(sp, 0.0f));
            p_arr[i] = p;
            float b = (bias != nullptr) ? bias[e] : 0.0f;
            sc_arr[i] = p + b;
        } else {
            p_arr[i] = 0.0f;
            sc_arr[i] = -1e30f;
        }
    }

    int32_t out_idx[16];
    float out_p[16];
    float p_sum = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        float best_sc = -1e30f;
        float best_p = 0.0f;
        int best_e = n_experts;
        int best_slot = -1;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int e = lane + (i << 5);
            float sc = sc_arr[i];
            if (e < n_experts && (sc > best_sc || (sc == best_sc && e < best_e))) {
                best_sc = sc;
                best_p = p_arr[i];
                best_e = e;
                best_slot = i;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float o_sc = __shfl_xor(best_sc, off, 32);
            float o_p  = __shfl_xor(best_p,  off, 32);
            int   o_e  = __shfl_xor(best_e,  off, 32);
            if (o_sc > best_sc || (o_sc == best_sc && o_e < best_e)) {
                best_sc = o_sc;
                best_p = o_p;
                best_e = o_e;
            }
        }
        if ((best_e & 31) == lane && best_slot >= 0) {
            sc_arr[best_slot] = -1e30f;
        }
        if (lane == 0) {
            out_idx[k] = best_e;
            out_p[k] = best_p;
            p_sum += best_p;
        }
    }

    if (lane == 0) {
        float scale = norm_weights ? (routed_scale / fmaxf(p_sum, 1e-20f)) : routed_scale;
        size_t out_off = (size_t)t * (size_t)top_k;
        for (int k = 0; k < top_k; ++k) {
            top_idx[out_off + (size_t)k] = out_idx[k];
            top_wts[out_off + (size_t)k] = out_p[k] * scale;
        }
    }
}

// Fused 1-block 8-warp DeepSeek-V4.1 MoE sqrtsoftplus+bias top-k + bucket builder + optional meta D2H pack
// (`nt <= 16, n_experts <= 512, top_k <= 16`). Launch: grid = (1, 1, 1), block = (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void moe_topk_sqrtsoftplus_buckets_pack_f32(
    const float* __restrict__ logits,        // [nt, n_experts]
    const float* __restrict__ bias,          // nullable [n_experts]
    const int32_t* __restrict__ exp_to_slot, // [n_experts]
    int32_t* __restrict__ top_idx,           // [nt * top_k]
    float* __restrict__ top_wts,             // [nt * top_k]
    int32_t* __restrict__ active_slots,      // [n_experts]
    int32_t* __restrict__ bucket_offsets,    // [n_experts + 1]
    int32_t* __restrict__ bucket_assigns,    // [nt * top_k]
    int32_t* __restrict__ d_n_active,        // [1]
    int32_t* __restrict__ d_miss_count,      // [1]
    uint32_t* __restrict__ out_u32,          // [1 + 2*nt*top_k] or nullptr
    uint32_t* host_seq_out,                  // nullable coherent host-pinned sequence flag
    uint32_t seq_val,
    int n_experts,
    int top_k,
    int norm_weights,
    float routed_scale,
    int nt
) {
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    __shared__ int32_t sh_counts[512];
    __shared__ int32_t sh_offsets[512];
    __shared__ int32_t sh_slot[512];
    __shared__ int32_t sh_w_act[8];
    __shared__ int32_t sh_w_off[8];
    __shared__ int32_t sh_miss;

    for (int e = tid; e < n_experts; e += 256) {
        sh_counts[e] = 0;
        sh_slot[e] = exp_to_slot[e];
    }
    if (tid == 0) sh_miss = 0;
    barrier_lds();

    for (int t = wid; t < nt; t += 8) {
        const float* lr = logits + (size_t)t * (size_t)n_experts;
        float p_arr[16];
        float sc_arr[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int e = lane + (i << 5);
            if (e < n_experts) {
                float sp = softplusf_fast(lr[e]);
                float p = sqrtf(fmaxf(sp, 0.0f));
                p_arr[i] = p;
                float b = (bias != nullptr) ? bias[e] : 0.0f;
                sc_arr[i] = p + b;
            } else {
                p_arr[i] = 0.0f;
                sc_arr[i] = -1e30f;
            }
        }

        int my_idx = 0;
        float my_p = 0.0f;
        float p_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float best_sc = -1e30f;
            float best_p = 0.0f;
            int best_e = n_experts;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                int e = lane + (i << 5);
                float sc = sc_arr[i];
                if (e < n_experts && (sc > best_sc || (sc == best_sc && e < best_e))) {
                    best_sc = sc;
                    best_p = p_arr[i];
                    best_e = e;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float o_sc = __shfl_xor(best_sc, off, 32);
                float o_p  = __shfl_xor(best_p,  off, 32);
                int   o_e  = __shfl_xor(best_e,  off, 32);
                if (o_sc > best_sc || (o_sc == best_sc && o_e < best_e)) {
                    best_sc = o_sc;
                    best_p = o_p;
                    best_e = o_e;
                }
            }
            p_sum += best_p;
            if (lane == k) {
                my_idx = best_e;
                my_p = best_p;
            }
            if ((best_e & 31) == lane) {
                int wj = best_e >> 5;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    if (i == wj) sc_arr[i] = -1e30f;
                }
            }
        }

        if (lane < top_k) {
            float scale = norm_weights ? (routed_scale / fmaxf(p_sum, 1e-20f)) : routed_scale;
            float w_out = my_p * scale;
            int g_idx = t * top_k + lane;
            top_idx[g_idx] = my_idx;
            top_wts[g_idx] = w_out;
            if (out_u32 != nullptr) {
                int topk_len = nt * top_k;
                out_u32[1 + g_idx] = (uint32_t)my_idx;
                out_u32[1 + topk_len + g_idx] = __float_as_uint(w_out);
            }
            if (my_idx >= 0 && my_idx < n_experts && sh_slot[my_idx] >= 0) {
                atomicAdd(&sh_counts[my_idx], 1);
            } else {
                atomicAdd(&sh_miss, 1);
            }
        }
    }
    barrier_lds();

    int e0 = wid * 64 + lane;
    int c0 = (e0 < n_experts) ? sh_counts[e0] : 0;
    bool act0 = (c0 > 0);
    uint64_t m0 = __ballot(act0);
    int rank0 = __popcll(m0 & ((1ull << lane) - 1ull));
    int pfx0 = c0;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int n = __shfl_up(pfx0, d, 32);
        if (lane >= d) pfx0 += n;
    }
    int off0 = pfx0 - c0;
    int w_act0 = __popcll(m0);
    int w_off0 = __shfl(pfx0, 31, 32);

    int e1 = e0 + 32;
    int c1 = (e1 < n_experts) ? sh_counts[e1] : 0;
    bool act1 = (c1 > 0);
    uint64_t m1 = __ballot(act1);
    int rank1 = w_act0 + __popcll(m1 & ((1ull << lane) - 1ull));
    int pfx1 = c1;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int n = __shfl_up(pfx1, d, 32);
        if (lane >= d) pfx1 += n;
    }
    int off1 = w_off0 + pfx1 - c1;
    int w_act = w_act0 + __popcll(m1);
    int w_off = w_off0 + __shfl(pfx1, 31, 32);

    if (lane == 0) {
        sh_w_act[wid] = w_act;
        sh_w_off[wid] = w_off;
    }
    barrier_lds();

    if (wid == 0) {
        int orig_a = (lane < 8) ? sh_w_act[lane] : 0;
        int orig_o = (lane < 8) ? sh_w_off[lane] : 0;
        int a = orig_a;
        int o = orig_o;
        #pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            int na = __shfl_up(a, d, 32);
            int no = __shfl_up(o, d, 32);
            if (lane >= d) {
                a += na;
                o += no;
            }
        }
        if (lane < 8) {
            sh_w_act[lane] = a - orig_a;
            sh_w_off[lane] = o - orig_o;
        }
        if (lane == 7) {
            bucket_offsets[a] = o;
            *d_n_active = a;
            *d_miss_count = sh_miss;
            if (out_u32 != nullptr) {
                out_u32[0] = (uint32_t)sh_miss;
            }
        }
    }
    barrier_lds();

    int base_act = sh_w_act[wid];
    int base_off = sh_w_off[wid];
    if (act0) {
        active_slots[base_act + rank0] = sh_slot[e0];
        bucket_offsets[base_act + rank0] = base_off + off0;
        sh_offsets[e0] = base_off + off0;
    }
    if (act1) {
        active_slots[base_act + rank1] = sh_slot[e1];
        bucket_offsets[base_act + rank1] = base_off + off1;
        sh_offsets[e1] = base_off + off1;
    }
    if (host_seq_out != nullptr) {
        __threadfence_system();
    }
    __syncthreads();
    if (tid == 0 && host_seq_out != nullptr) {
        __hip_atomic_store(host_seq_out, seq_val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }

    int n_assigns = nt * top_k;
    for (int i = tid; i < n_assigns; i += 256) {
        int e = top_idx[i];
        if (e >= 0 && e < n_experts && sh_slot[e] >= 0) {
            int pos = atomicAdd(&sh_offsets[e], 1);
            bucket_assigns[pos] = i;
        }
    }
}

// Fused 1-block 8-warp DeepSeek-V4.1 Deterministic Tiered Prefetch-Steered Router (`PSR`, arXiv:2610.34721)
// (`nt <= 16, n_experts <= 512, top_k <= 16`). Launch: grid = (1, 1, 1), block = (256, 1, 1).
// Logical residency tiers (`sh_tier[e]`):
//   3 = VRAM resident (`combined_e2s[e] >= 0`: Bank A / Bank B / KV-Lent)
//   2 = Pre-gate `P2b` logical PCIe in-flight (`probe` confident DDR5/GTT miss, top `psr_pci_budget`)
//   1 = Host DDR5/GTT resident (`host_res_bits`) or Pre-gate `P2a` logical NVMe in-flight (top `psr_nvme_budget`)
//   0 = Un-prefetched Cold NVMe sidecar
extern "C" __global__ __launch_bounds__(256, 4) void moe_topk_sqrtsoftplus_psr_buckets_pack_f32(
    const float* __restrict__ logits,           // [nt, n_experts]
    const float* __restrict__ bias,             // nullable [n_experts]
    const int32_t* __restrict__ exp_to_slot,    // [n_experts] (Bank B slots)
    const int32_t* __restrict__ combined_e2s,   // [n_experts] (>= 0 iff VRAM Bank A/B/Lent)
    const uint64_t* __restrict__ host_res_bits, // [8] (DDR5 warm | GTT tail_cache bitmask)
    const int32_t* __restrict__ probe_top_idx,  // nullable [nt * top_k]
    const float* __restrict__ probe_top_wts,    // nullable [nt * top_k]
    int32_t* __restrict__ top_idx,              // [nt * top_k]
    float* __restrict__ top_wts,                // [nt * top_k]
    int32_t* __restrict__ active_slots,         // [n_experts]
    int32_t* __restrict__ bucket_offsets,       // [n_experts + 1]
    int32_t* __restrict__ bucket_assigns,       // [nt * top_k]
    int32_t* __restrict__ d_n_active,           // [1]
    int32_t* __restrict__ d_miss_count,         // [1]
    uint32_t* __restrict__ out_u32,             // [1 + 2*nt*top_k] or nullptr
    uint32_t* host_seq_out,                     // nullable coherent host-pinned sequence flag
    uint32_t seq_val,
    int n_experts,
    int top_k,
    int norm_weights,
    float routed_scale,
    int nt,
    float psr_lambda_host,
    float psr_lambda_vram,
    float psr_draft_slope,
    float psr_cold_min_p_ratio,
    float psr_cold_skip_w,
    int psr_nvme_budget,
    int psr_pci_budget,
    int psr_protect_top_j,
    int psr_protect_rows,
    uint64_t row_local_pos_packed
) {
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    // Static LDS = 10,820 B (<= 16,384 B 4-WG/WGP RDNA4 occupancy ceiling).
    // `sh_offsets` is reused as deterministic Q24 fixed-point `sh_sumw_q24` during optional pre-gate probe reduction.
    __shared__ int32_t sh_counts[512];
    __shared__ int32_t sh_offsets[512];
    __shared__ int32_t sh_slot[512];
    __shared__ uint32_t sh_probe_hits[512];
    __shared__ uint32_t sh_probe_rank[512];
    __shared__ uint32_t sh_probe_maxw_u32[512];
    __shared__ uint8_t sh_tier[512];
    __shared__ int32_t sh_w_act[8];
    __shared__ int32_t sh_w_off[8];
    __shared__ int32_t sh_miss;

    bool use_probe = (probe_top_idx != nullptr)
        && (probe_top_wts != nullptr)
        && (psr_nvme_budget > 0 || psr_pci_budget > 0);
    uint32_t* sh_sumw_q24 = reinterpret_cast<uint32_t*>(sh_offsets);

    for (int e = tid; e < 512; e += 256) {
        sh_counts[e] = 0;
        if (e < n_experts) {
            sh_slot[e] = exp_to_slot[e];
            uint8_t tr = 0u;
            if (combined_e2s[e] >= 0) {
                tr = 3u;
            } else if (host_res_bits != nullptr
                       && (((host_res_bits[e >> 6] >> (e & 63)) & 1ull) != 0ull)) {
                tr = 1u;
            }
            sh_tier[e] = tr;
        } else {
            sh_slot[e] = -1;
            sh_tier[e] = 0u;
        }
        if (use_probe) {
            sh_probe_hits[e] = 0u;
            sh_probe_rank[e] = 255u;
            sh_probe_maxw_u32[e] = 0u;
            sh_sumw_q24[e] = 0u;
        }
    }
    if (tid == 0) sh_miss = 0;
    barrier_lds();

    if (use_probe) {
        for (int r = wid; r < nt; r += 8) {
            int col = lane;
            int ex = (col < top_k) ? probe_top_idx[r * top_k + col] : -1;
            float w = (col < top_k) ? fmaxf(probe_top_wts[r * top_k + col], 0.0f) : 0.0f;
            float row_sum = w;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                row_sum += __shfl_xor(row_sum, off, 32);
            }
            float rel_w = (row_sum > 1e-9f) ? (w / row_sum) : 0.0f;
            if (col < top_k && ex >= 0 && ex < n_experts && sh_tier[ex] < 3u) {
                atomicAdd(&sh_probe_hits[ex], 1u);
                atomicMin(&sh_probe_rank[ex], (uint32_t)col);
                atomicMax(&sh_probe_maxw_u32[ex], __float_as_uint(rel_w));
                uint32_t w_q24 = (uint32_t)fminf(rel_w * 16777216.0f, 33554432.0f);
                atomicAdd(&sh_sumw_q24[ex], w_q24);
            }
        }
        barrier_lds();

        // Disjoint deterministic pre-gate logical cache insertions:
        // Warp 0 promotes up to `eff_nvme_bgt` confident Tier-0 cold misses -> Tier 1.
        // Warp 1 promotes up to `eff_pci_bgt` confident Tier-1 host misses -> Tier 2.
        if (wid == 0 && psr_nvme_budget > 0) {
            int max_nvme = (nt >= 2) ? 2 : 1;
            int eff_nvme_bgt = (psr_nvme_budget < max_nvme) ? psr_nvme_budget : max_nvme;
            uint32_t picked_local = 0u;
            for (int k = 0; k < eff_nvme_bgt; ++k) {
                uint32_t best_hi = 0u;
                uint32_t best_lo = 0u;
                int best_slot = -1;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    int e = lane + (i << 5);
                    if (e < n_experts && ((picked_local >> i) & 1u) == 0u && sh_tier[e] == 0u) {
                        uint32_t hits = sh_probe_hits[e];
                        if (hits > 0u) {
                            float mw = __uint_as_float(sh_probe_maxw_u32[e]);
                            uint32_t rank = sh_probe_rank[e];
                            bool conf_cold = (mw >= psr_cold_skip_w)
                                && ((rank == 0u && mw >= 0.185f)
                                    || (rank == 1u && mw >= 0.215f)
                                    || (hits >= 2u && mw >= 0.165f)
                                    || (mw >= 0.23f));
                            bool strong_second = (hits >= 2u && mw >= 0.175f)
                                || (rank <= 1u && mw >= 0.20f)
                                || (mw >= 0.24f);
                            if (conf_cold && (k == 0 || strong_second)) {
                                uint32_t h_cap = (hits < 2u) ? hits : 2u;
                                uint32_t hi = (h_cap << 30) | (sh_sumw_q24[e] & 0x3FFFFFFFu);
                                uint32_t lo = 0xFFFFu - (uint32_t)e;
                                if (hi > best_hi || (hi == best_hi && lo > best_lo)) {
                                    best_hi = hi;
                                    best_lo = lo;
                                    best_slot = i;
                                }
                            }
                        }
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    uint32_t o_hi = __shfl_xor(best_hi, off, 32);
                    uint32_t o_lo = __shfl_xor(best_lo, off, 32);
                    if (o_hi > best_hi || (o_hi == best_hi && o_lo > best_lo)) {
                        best_hi = o_hi;
                        best_lo = o_lo;
                    }
                }
                if (best_hi == 0u) break;
                int win_e = (int)(0xFFFFu - best_lo);
                if ((win_e & 31) == lane && best_slot >= 0) {
                    picked_local |= (1u << best_slot);
                }
                if (lane == 0 && win_e >= 0 && win_e < n_experts) {
                    sh_tier[win_e] = 1u;
                }
            }
        } else if (wid == 1 && psr_pci_budget > 0) {
            int eff_pci_bgt = (psr_pci_budget < 2) ? psr_pci_budget : 2;
            uint32_t picked_local = 0u;
            for (int k = 0; k < eff_pci_bgt; ++k) {
                uint32_t best_hi = 0u;
                uint32_t best_lo = 0u;
                int best_slot = -1;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    int e = lane + (i << 5);
                    if (e < n_experts && ((picked_local >> i) & 1u) == 0u && sh_tier[e] == 1u) {
                        uint32_t hits = sh_probe_hits[e];
                        if (hits > 0u) {
                            float mw = __uint_as_float(sh_probe_maxw_u32[e]);
                            uint32_t rank = sh_probe_rank[e];
                            bool conf_pci = (hits >= 2u)
                                || (mw >= 0.19f)
                                || (nt == 1 && rank <= 1u && mw >= 0.175f);
                            if (conf_pci) {
                                uint32_t h_cap = (hits < 15u) ? hits : 15u;
                                uint32_t hi = (h_cap << 28) | ((sh_sumw_q24[e] >> 1) & 0x0FFFFFFFu);
                                uint32_t lo = 0xFFFFu - (uint32_t)e;
                                if (hi > best_hi || (hi == best_hi && lo > best_lo)) {
                                    best_hi = hi;
                                    best_lo = lo;
                                    best_slot = i;
                                }
                            }
                        }
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    uint32_t o_hi = __shfl_xor(best_hi, off, 32);
                    uint32_t o_lo = __shfl_xor(best_lo, off, 32);
                    if (o_hi > best_hi || (o_hi == best_hi && o_lo > best_lo)) {
                        best_hi = o_hi;
                        best_lo = o_lo;
                    }
                }
                if (best_hi == 0u) break;
                int win_e = (int)(0xFFFFu - best_lo);
                if ((win_e & 31) == lane && best_slot >= 0) {
                    picked_local |= (1u << best_slot);
                }
                if (lane == 0 && win_e >= 0 && win_e < n_experts) {
                    sh_tier[win_e] = 2u;
                }
            }
        }
        barrier_lds();
    }

    for (int t = wid; t < nt; t += 8) {
        const float* lr = logits + (size_t)t * (size_t)n_experts;
        float p_arr[16];
        float sc_arr[16];
        uint32_t tier_pack = 0u;
        float local_p_max = 0.0f;
        float local_p_sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int e = lane + (i << 5);
            if (e < n_experts) {
                float sp = softplusf_fast(lr[e]);
                float p = sqrtf(fmaxf(sp, 0.0f));
                p_arr[i] = p;
                float b = (bias != nullptr) ? bias[e] : 0.0f;
                sc_arr[i] = p + b;
                local_p_max = fmaxf(local_p_max, p);
                local_p_sum += p;
                tier_pack |= ((uint32_t)(sh_tier[e] & 3u)) << (i * 2);
            } else {
                p_arr[i] = 0.0f;
                sc_arr[i] = -1e35f;
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_p_max = fmaxf(local_p_max, __shfl_xor(local_p_max, off, 32));
            local_p_sum += __shfl_xor(local_p_sum, off, 32);
        }
        float p_mean = local_p_sum / (float)n_experts;
        float delta = fmaxf(local_p_max - p_mean, 1e-6f);
        int local_t = t;
        if (row_local_pos_packed != 0ull && t < 16) {
            uint32_t nib = (uint32_t)((row_local_pos_packed >> (t * 4)) & 0xFu);
            if (nib > 0u) local_t = (int)(nib - 1u);
        }
        float pos_scale = 1.0f + psr_draft_slope * (float)local_t;
        float b_host = psr_lambda_host * pos_scale * delta;
        float b_vram = psr_lambda_vram * pos_scale * delta;
        float b_pci =
            (psr_lambda_host + 0.85f * fmaxf(psr_lambda_vram - psr_lambda_host, 0.0f))
            * pos_scale
            * delta;
        float p_cold_floor = psr_cold_min_p_ratio * local_p_max;
        int j_eff = (local_t < psr_protect_rows) ? psr_protect_top_j : 0;
        if (j_eff < 0) j_eff = 0;

        int my_idx = 0;
        float my_p = 0.0f;
        float p_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            if (k == j_eff) {
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    if (sc_arr[i] > -1e20f) {
                        uint32_t tr = (tier_pack >> (i * 2)) & 3u;
                        if (tr == 0u) {
                            if (p_arr[i] < p_cold_floor) {
                                sc_arr[i] = -1e25f;
                            }
                        } else if (tr == 1u) {
                            sc_arr[i] += b_host;
                        } else if (tr == 2u) {
                            sc_arr[i] += b_pci;
                        } else {
                            sc_arr[i] += b_vram;
                        }
                    }
                }
            }

            float best_sc = -1e30f;
            float best_p = 0.0f;
            int best_e = n_experts;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                int e = lane + (i << 5);
                float sc = sc_arr[i];
                if (e < n_experts && sc > -1e30f && (sc > best_sc || (sc == best_sc && e < best_e))) {
                    best_sc = sc;
                    best_p = p_arr[i];
                    best_e = e;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float o_sc = __shfl_xor(best_sc, off, 32);
                float o_p  = __shfl_xor(best_p,  off, 32);
                int   o_e  = __shfl_xor(best_e,  off, 32);
                if (o_sc > best_sc || (o_sc == best_sc && o_e < best_e)) {
                    best_sc = o_sc;
                    best_p = o_p;
                    best_e = o_e;
                }
            }
            p_sum += best_p;
            if (lane == k) {
                my_idx = best_e;
                my_p = best_p;
            }
            if ((best_e & 31) == lane) {
                int wj = best_e >> 5;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    if (i == wj) sc_arr[i] = -1e35f;
                }
            }
        }

        if (lane < top_k) {
            float scale = norm_weights ? (routed_scale / fmaxf(p_sum, 1e-20f)) : routed_scale;
            float w_out = my_p * scale;
            int g_idx = t * top_k + lane;
            top_idx[g_idx] = my_idx;
            top_wts[g_idx] = w_out;
            if (out_u32 != nullptr) {
                int topk_len = nt * top_k;
                out_u32[1 + g_idx] = (uint32_t)my_idx;
                out_u32[1 + topk_len + g_idx] = __float_as_uint(w_out);
            }
            if (my_idx >= 0 && my_idx < n_experts && sh_slot[my_idx] >= 0) {
                atomicAdd(&sh_counts[my_idx], 1);
            } else {
                atomicAdd(&sh_miss, 1);
            }
        }
    }
    barrier_lds();

    int e0 = wid * 64 + lane;
    int c0 = (e0 < n_experts) ? sh_counts[e0] : 0;
    bool act0 = (c0 > 0);
    uint64_t m0 = __ballot(act0);
    int rank0 = __popcll(m0 & ((1ull << lane) - 1ull));
    int pfx0 = c0;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int n = __shfl_up(pfx0, d, 32);
        if (lane >= d) pfx0 += n;
    }
    int off0 = pfx0 - c0;
    int w_act0 = __popcll(m0);
    int w_off0 = __shfl(pfx0, 31, 32);

    int e1 = e0 + 32;
    int c1 = (e1 < n_experts) ? sh_counts[e1] : 0;
    bool act1 = (c1 > 0);
    uint64_t m1 = __ballot(act1);
    int rank1 = w_act0 + __popcll(m1 & ((1ull << lane) - 1ull));
    int pfx1 = c1;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int n = __shfl_up(pfx1, d, 32);
        if (lane >= d) pfx1 += n;
    }
    int off1 = w_off0 + pfx1 - c1;
    int w_act = w_act0 + __popcll(m1);
    int w_off = w_off0 + __shfl(pfx1, 31, 32);

    if (lane == 0) {
        sh_w_act[wid] = w_act;
        sh_w_off[wid] = w_off;
    }
    barrier_lds();

    if (wid == 0) {
        int orig_a = (lane < 8) ? sh_w_act[lane] : 0;
        int orig_o = (lane < 8) ? sh_w_off[lane] : 0;
        int a = orig_a;
        int o = orig_o;
        #pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            int na = __shfl_up(a, d, 32);
            int no = __shfl_up(o, d, 32);
            if (lane >= d) {
                a += na;
                o += no;
            }
        }
        if (lane < 8) {
            sh_w_act[lane] = a - orig_a;
            sh_w_off[lane] = o - orig_o;
        }
        if (lane == 7) {
            bucket_offsets[a] = o;
            *d_n_active = a;
            *d_miss_count = sh_miss;
            if (out_u32 != nullptr) {
                out_u32[0] = (uint32_t)sh_miss;
            }
        }
    }
    barrier_lds();

    int base_act = sh_w_act[wid];
    int base_off = sh_w_off[wid];
    if (act0) {
        active_slots[base_act + rank0] = sh_slot[e0];
        bucket_offsets[base_act + rank0] = base_off + off0;
        sh_offsets[e0] = base_off + off0;
    }
    if (act1) {
        active_slots[base_act + rank1] = sh_slot[e1];
        bucket_offsets[base_act + rank1] = base_off + off1;
        sh_offsets[e1] = base_off + off1;
    }
    if (host_seq_out != nullptr) {
        __threadfence_system();
    }
    __syncthreads();
    if (tid == 0 && host_seq_out != nullptr) {
        __hip_atomic_store(host_seq_out, seq_val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }

    int n_assigns = nt * top_k;
    for (int i = tid; i < n_assigns; i += 256) {
        int e = top_idx[i];
        if (e >= 0 && e < n_experts && sh_slot[e] >= 0) {
            int pos = atomicAdd(&sh_offsets[e], 1);
            bucket_assigns[pos] = i;
        }
    }
}

// DeepSeek-V4.1 Sinkhorn-20 mHC coefficient generator (`grid = (ceil(nt / 32), 1, 1)`, `block = (32, 1, 1)`).
// Note: `pre_out[t, s]` includes `+ hc_eps` after sigmoid, and `comb_out` starts with softmax_dst + hc_eps -> col_norm -> (n_iters-1)x(row, col).
extern "C" __global__ void dsv41_hc_sinkhorn_f32(
    const float* __restrict__ mixes,    // [nt, 24]
    const float* __restrict__ hc_scale, // [3]
    const float* __restrict__ hc_base,  // [24]
    float* __restrict__ pre_out,        // [nt, 4]
    float* __restrict__ post_out,       // [nt, 4]
    float* __restrict__ comb_out,       // [nt, 16] (src * 4 + dst)
    float hc_eps,
    int sinkhorn_iters,
    int nt
) {
    int t = (int)blockIdx.x * 32 + (int)threadIdx.x;
    if (t >= nt) return;

    size_t m_off = (size_t)t * 24u;
    float s0 = hc_scale[0];
    float s1 = hc_scale[1];
    float s2 = hc_scale[2];

    for (int s = 0; s < 4; ++s) {
        pre_out[(size_t)t * 4u + (size_t)s] =
            sigmoidf_fast(mixes[m_off + (size_t)s] * s0 + hc_base[s]) + hc_eps;
        post_out[(size_t)t * 4u + (size_t)s] =
            2.0f * sigmoidf_fast(mixes[m_off + 4u + (size_t)s] * s1 + hc_base[4 + s]);
    }

    float C[4][4]; // C[dst][src]
    for (int src = 0; src < 4; ++src) {
        float v[4];
        float mx = -1e30f;
        for (int dst = 0; dst < 4; ++dst) {
            int idx = 8 + src * 4 + dst;
            v[dst] = mixes[m_off + (size_t)idx] * s2 + hc_base[idx];
            mx = fmaxf(mx, v[dst]);
        }
        float sm = 0.0f;
        for (int dst = 0; dst < 4; ++dst) {
            C[dst][src] = expf(v[dst] - mx);
            sm += C[dst][src];
        }
        float inv = 1.0f / sm;
        for (int dst = 0; dst < 4; ++dst) {
            C[dst][src] = C[dst][src] * inv + hc_eps;
        }
    }
    for (int dst = 0; dst < 4; ++dst) {
        float sum = hc_eps;
        for (int src = 0; src < 4; ++src) sum += C[dst][src];
        float inv = 1.0f / sum;
        for (int src = 0; src < 4; ++src) C[dst][src] *= inv;
    }
    for (int it = 1; it < sinkhorn_iters; ++it) {
        for (int src = 0; src < 4; ++src) {
            float sum = hc_eps;
            for (int dst = 0; dst < 4; ++dst) sum += C[dst][src];
            float inv = 1.0f / sum;
            for (int dst = 0; dst < 4; ++dst) C[dst][src] *= inv;
        }
        for (int dst = 0; dst < 4; ++dst) {
            float sum = hc_eps;
            for (int src = 0; src < 4; ++src) sum += C[dst][src];
            float inv = 1.0f / sum;
            for (int src = 0; src < 4; ++src) C[dst][src] *= inv;
        }
    }
    for (int src = 0; src < 4; ++src) {
        for (int dst = 0; dst < 4; ++dst) {
            comb_out[(size_t)t * 16u + (size_t)(src * 4 + dst)] = C[dst][src];
        }
    }
}

// Lagged mHC 4-stream collapse (`pre_prev == nullptr` selects stream 0) with optional fused RMSNorm (`norm_w != nullptr`).
// Grid = (nt, 1, 1), Block = (256, 1, 1).
extern "C" __global__ void dsv41_hc_apply_pre_f32(
    const float* __restrict__ x_hc,     // [nt, 4, n_embd]
    const float* __restrict__ pre_prev, // nullable [nt, 4]
    const float* __restrict__ norm_w,   // nullable [n_embd]
    float* __restrict__ out,            // [nt, n_embd]
    float* __restrict__ host_out,       // nullable [nt, n_embd] pinned GTT
    int n_embd,
    float eps,
    int nt
) {
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (t >= nt) return;

    __shared__ float sh_p[4];
    if (tid < 4) {
        sh_p[tid] = (pre_prev != nullptr) ? pre_prev[(size_t)t * 4u + (size_t)tid] : ((tid == 0) ? 1.0f : 0.0f);
    }
    barrier_lds();

    float p0 = sh_p[0], p1 = sh_p[1], p2 = sh_p[2], p3 = sh_p[3];
    const float* xr = x_hc + (size_t)t * 4u * (size_t)n_embd;
    float* yr = out + (size_t)t * (size_t)n_embd;
    float* hyr = (host_out != nullptr) ? (host_out + (size_t)t * (size_t)n_embd) : nullptr;

    if (norm_w == nullptr) {
        if (pre_prev == nullptr) {
            for (int d = tid; d < n_embd; d += 256) {
                float yv = xr[d];
                yr[d] = yv;
                if (hyr != nullptr) hyr[d] = yv;
            }
        } else {
            for (int d = tid; d < n_embd; d += 256) {
                float yv = p0 * xr[d]
                         + p1 * xr[d + (size_t)n_embd]
                         + p2 * xr[d + (size_t)n_embd * 2u]
                         + p3 * xr[d + (size_t)n_embd * 3u];
                yr[d] = yv;
                if (hyr != nullptr) hyr[d] = yv;
            }
        }
        return;
    }

    float reg_v[32];
    int k = 0;
    float ss = 0.0f;
    if (n_embd <= 256 * 32) {
        if (pre_prev == nullptr) {
            for (int d = tid; d < n_embd; d += 256, ++k) {
                float v = xr[d];
                reg_v[k] = v;
                ss += v * v;
            }
        } else {
            for (int d = tid; d < n_embd; d += 256, ++k) {
                float v = p0 * xr[d]
                        + p1 * xr[d + (size_t)n_embd]
                        + p2 * xr[d + (size_t)n_embd * 2u]
                        + p3 * xr[d + (size_t)n_embd * 3u];
                reg_v[k] = v;
                ss += v * v;
            }
        }
    } else {
        for (int d = tid; d < n_embd; d += 256) {
            float v = (pre_prev == nullptr)
                ? xr[d]
                : (p0 * xr[d] + p1 * xr[d + (size_t)n_embd]
                   + p2 * xr[d + (size_t)n_embd * 2u] + p3 * xr[d + (size_t)n_embd * 3u]);
            ss += v * v;
        }
    }

    ss = warp_reduce_sum(ss);
    __shared__ float sh_warp[8];
    int wid = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) sh_warp[wid] = ss;
    barrier_lds();
    if (wid == 0) {
        float tot = (lane < 8) ? sh_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) sh_warp[0] = rsqrtf(tot / (float)n_embd + eps);
    }
    barrier_lds();
    float inv = sh_warp[0];

    if (n_embd <= 256 * 32) {
        k = 0;
        if (hyr != nullptr) {
            for (int d = tid; d < n_embd; d += 256, ++k) {
                float yv = reg_v[k] * inv * norm_w[d];
                yr[d] = yv;
                hyr[d] = yv;
            }
        } else {
            for (int d = tid; d < n_embd; d += 256, ++k) {
                yr[d] = reg_v[k] * inv * norm_w[d];
            }
        }
    } else {
        for (int d = tid; d < n_embd; d += 256) {
            float v = (pre_prev == nullptr)
                ? xr[d]
                : (p0 * xr[d] + p1 * xr[d + (size_t)n_embd]
                   + p2 * xr[d + (size_t)n_embd * 2u] + p3 * xr[d + (size_t)n_embd * 3u]);
            float yv = v * inv * norm_w[d];
            yr[d] = yv;
            if (hyr != nullptr) hyr[d] = yv;
        }
    }
}

// 4-stream Engram gated residual injection (`grid = (nt, 4, 1)`, `block = (256, 1, 1)`).
// `kv_proj[t]` contains K[0..4] (each n_embd) followed by V (n_embd).
extern "C" __global__ void dsv41_engram_inject_f32(
    float* __restrict__ x_hc,              // [nt, 4, n_embd]
    const float* __restrict__ kv_proj,     // [nt, 5 * n_embd]
    const float* __restrict__ engram_gate, // [4, n_embd]
    int n_embd,
    float eps,
    int nt
) {
    int t = (int)blockIdx.x;
    int s = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (t >= nt || s >= 4) return;

    float* x_s = x_hc + ((size_t)t * 4u + (size_t)s) * (size_t)n_embd;
    const float* k_s = kv_proj + ((size_t)t * 5u + (size_t)s) * (size_t)n_embd;
    const float* v_t = kv_proj + ((size_t)t * 5u + 4u) * (size_t)n_embd;
    const float* g_s = engram_gate + (size_t)s * (size_t)n_embd;

    float x_reg[32];
    int k = 0;
    float ss_x = 0.0f;
    float ss_k = 0.0f;
    float dot_xk = 0.0f;
    if (n_embd <= 256 * 32) {
        for (int d = tid; d < n_embd; d += 256, ++k) {
            float xv = x_s[d];
            float kv = k_s[d];
            x_reg[k] = xv;
            ss_x += xv * xv;
            ss_k += kv * kv;
            dot_xk += xv * kv * g_s[d];
        }
    } else {
        for (int d = tid; d < n_embd; d += 256) {
            float xv = x_s[d];
            float kv = k_s[d];
            ss_x += xv * xv;
            ss_k += kv * kv;
            dot_xk += xv * kv * g_s[d];
        }
    }

    ss_x = warp_reduce_sum(ss_x);
    ss_k = warp_reduce_sum(ss_k);
    dot_xk = warp_reduce_sum(dot_xk);

    __shared__ float sh_w_x[8];
    __shared__ float sh_w_k[8];
    __shared__ float sh_w_d[8];
    int wid = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) {
        sh_w_x[wid] = ss_x;
        sh_w_k[wid] = ss_k;
        sh_w_d[wid] = dot_xk;
    }
    barrier_lds();

    if (wid == 0) {
        float tx = warp_reduce_sum((lane < 8) ? sh_w_x[lane] : 0.0f);
        float tk = warp_reduce_sum((lane < 8) ? sh_w_k[lane] : 0.0f);
        float td = warp_reduce_sum((lane < 8) ? sh_w_d[lane] : 0.0f);
        if (lane == 0) {
            float inv_x = rsqrtf(tx / (float)n_embd + eps);
            float inv_k = rsqrtf(tk / (float)n_embd + eps);
            float dot = td * inv_x * inv_k * rsqrtf((float)n_embd);
            float shaped = copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
            sh_w_d[0] = sigmoidf_fast(shaped);
        }
    }
    barrier_lds();
    float g = sh_w_d[0];

    if (n_embd <= 256 * 32) {
        k = 0;
        for (int d = tid; d < n_embd; d += 256, ++k) {
            x_s[d] = x_reg[k] + g * v_t[d];
        }
    } else {
        for (int d = tid; d < n_embd; d += 256) {
            x_s[d] += g * v_t[d];
        }
    }
}

// Tail-64 adjacent-pair RoPE (`LLAMA_ROPE_TYPE_NORM = 0`, mscale = 1.0) with optional YaRN and inverse sign (`attn_derope`).
// Grid = (ceil((nt * n_heads) / 8), 1, 1), Block = (256, 1, 1). Expects `rope_dim <= 64`.
extern "C" __global__ void dsv41_rope_tail_f32(
    float* __restrict__ x,               // [nt, n_heads, head_dim]
    const int32_t* __restrict__ pos_ids, // [nt]
    int n_heads,
    int head_dim,
    int rope_dim,
    float freq_base,
    float yarn_scale,
    int orig_ctx,
    float beta_fast,
    float beta_slow,
    int inverse,
    int nt
) {
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int vec_idx = (int)blockIdx.x * 8 + wid;
    int total_vecs = nt * n_heads;
    int half_r = rope_dim >> 1;
    if (vec_idx >= total_vecs || lane >= half_r) return;

    int t = vec_idx / n_heads;
    float pos = (float)pos_ids[t];
    float theta = dsv41_yarn_theta(lane, rope_dim, freq_base, yarn_scale, orig_ctx, beta_fast, beta_slow);
    float ang = pos * theta * (inverse ? -1.0f : 1.0f);
    float s, c;
    __sincosf(ang, &s, &c);

    int offset = head_dim - rope_dim;
    float* row = x + (size_t)vec_idx * (size_t)head_dim + (size_t)(offset + lane * 2);
    float x0 = row[0];
    float x1 = row[1];
    row[0] = x0 * c - x1 * s;
    row[1] = x0 * s + x1 * c;
}

// Convert F32 slice `[n]` to IEEE BF16 round-to-nearest-even (`dst` may be device VRAM or `PinnedHostBuffer` UVA).
// Grid = (ceil(ceil(n / 4) / 256), 1, 1), Block = (256, 1, 1).
__device__ __forceinline__ uint16_t dsv41_f32_to_bf16_bits(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7fffffffU) < 0x7f800000U) {
        u += 0x7fffU + ((u >> 16) & 1U);
    }
    return (uint16_t)(u >> 16);
}

extern "C" __global__ void cvt_f32_to_bf16_vec(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    uint64_t n
) {
    uint64_t idx4 = (uint64_t)blockIdx.x * 256ULL + (uint64_t)threadIdx.x;
    uint64_t base = idx4 * 4ULL;
    if (base >= n) return;
    if (base + 3ULL < n) {
        float f0, f1, f2, f3;
        if (((uintptr_t)(src + base) & 15ULL) == 0ULL) {
            float4 v = *((const float4*)(src + base));
            f0 = v.x;
            f1 = v.y;
            f2 = v.z;
            f3 = v.w;
        } else {
            f0 = src[base + 0ULL];
            f1 = src[base + 1ULL];
            f2 = src[base + 2ULL];
            f3 = src[base + 3ULL];
        }
        uint16_t b0 = dsv41_f32_to_bf16_bits(f0);
        uint16_t b1 = dsv41_f32_to_bf16_bits(f1);
        uint16_t b2 = dsv41_f32_to_bf16_bits(f2);
        uint16_t b3 = dsv41_f32_to_bf16_bits(f3);
        if (((uintptr_t)(dst + base) & 7ULL) == 0ULL) {
            uint2 pk;
            pk.x = (uint32_t)b0 | ((uint32_t)b1 << 16);
            pk.y = (uint32_t)b2 | ((uint32_t)b3 << 16);
            *((uint2*)(dst + base)) = pk;
        } else {
            dst[base + 0ULL] = b0;
            dst[base + 1ULL] = b1;
            dst[base + 2ULL] = b2;
            dst[base + 3ULL] = b3;
        }
    } else {
        for (uint64_t i = base; i < n; ++i) {
            dst[i] = dsv41_f32_to_bf16_bits(src[i]);
        }
    }
}

// Convert IEEE BF16 slice `[n]` to F32 (`src` may be device VRAM or `PinnedHostBuffer` UVA).
// Grid = (ceil(ceil(n / 4) / 256), 1, 1), Block = (256, 1, 1).
extern "C" __global__ void cvt_bf16_to_f32_vec(
    const uint16_t* __restrict__ src,
    float* __restrict__ dst,
    uint64_t n
) {
    uint64_t idx4 = (uint64_t)blockIdx.x * 256ULL + (uint64_t)threadIdx.x;
    uint64_t base = idx4 * 4ULL;
    if (base >= n) return;
    if (base + 3ULL < n) {
        uint16_t b0, b1, b2, b3;
        if (((uintptr_t)(src + base) & 7ULL) == 0ULL) {
            uint2 pk = *((const uint2*)(src + base));
            b0 = (uint16_t)(pk.x & 0xffffU);
            b1 = (uint16_t)(pk.x >> 16);
            b2 = (uint16_t)(pk.y & 0xffffU);
            b3 = (uint16_t)(pk.y >> 16);
        } else {
            b0 = src[base + 0ULL];
            b1 = src[base + 1ULL];
            b2 = src[base + 2ULL];
            b3 = src[base + 3ULL];
        }
        float f0 = __uint_as_float(((uint32_t)b0) << 16);
        float f1 = __uint_as_float(((uint32_t)b1) << 16);
        float f2 = __uint_as_float(((uint32_t)b2) << 16);
        float f3 = __uint_as_float(((uint32_t)b3) << 16);
        if (((uintptr_t)(dst + base) & 15ULL) == 0ULL) {
            *((float4*)(dst + base)) = make_float4(f0, f1, f2, f3);
        } else {
            dst[base + 0ULL] = f0;
            dst[base + 1ULL] = f1;
            dst[base + 2ULL] = f2;
            dst[base + 3ULL] = f3;
        }
    } else {
        for (uint64_t i = base; i < n; ++i) {
            dst[i] = __uint_as_float(((uint32_t)src[i]) << 16);
        }
    }
}

// 2-to-1 per-channel softmax pooling + RMSNorm (`comp_latent_out`) + YaRN tail-64 RoPE into FP16 `comp_k_cache`.
// Launches `grid = (n_new_blocks, 1, 1)`, `block = (256, 1, 1)` for `dim = 512`.
extern "C" __global__ void dsv41_compressor_pool_r2_f32(
    const float* __restrict__ ckv,       // [nt, 512]
    const float* __restrict__ cgate,     // [nt, 512]
    const float* __restrict__ norm_w,    // [512]
    const float* __restrict__ rem_ckv,   // nullable [512]
    const float* __restrict__ rem_cgate, // nullable [512]
    float* __restrict__ comp_latent_out, // [n_new_blocks, 512] (un-RoPE'd, for indexer K)
    uint16_t* __restrict__ comp_k_cache, // [max_blocks, 512] (FP16, RoPE'd at 2*p, tail 64)
    int dim,
    int start_pos,
    int rope_dim,
    float freq_base,
    float yarn_scale,
    int orig_ctx,
    float beta_fast,
    float beta_slow,
    float eps,
    int n_new_blocks
) {
    int p_rel = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (p_rel >= n_new_blocks || dim > 512) return;

    int block_start = start_pos >> 1;
    int p = block_start + p_rel;
    int pos0 = p * 2;
    int pos1 = pos0 + 1;

    float val[2] = {0.0f, 0.0f};
    float ss = 0.0f;
    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        int d = tid + iter * 256;
        if (d < dim) {
            float v0 = (pos0 < start_pos) ? rem_ckv[d] : ckv[(size_t)(pos0 - start_pos) * (size_t)dim + (size_t)d];
            float g0 = (pos0 < start_pos) ? rem_cgate[d] : cgate[(size_t)(pos0 - start_pos) * (size_t)dim + (size_t)d];
            float v1 = ckv[(size_t)(pos1 - start_pos) * (size_t)dim + (size_t)d];
            float g1 = cgate[(size_t)(pos1 - start_pos) * (size_t)dim + (size_t)d];
            float mx = fmaxf(g0, g1);
            float e0 = expf(g0 - mx);
            float e1 = expf(g1 - mx);
            float w0 = e0 / (e0 + e1);
            float pooled = w0 * v0 + (1.0f - w0) * v1;
            val[iter] = pooled;
            ss += pooled * pooled;
        }
    }

    ss = warp_reduce_sum(ss);
    __shared__ float sh_warp[8];
    __shared__ float sh_norm[512];
    int wid = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) sh_warp[wid] = ss;
    barrier_lds();
    if (wid == 0) {
        float tot = warp_reduce_sum((lane < 8) ? sh_warp[lane] : 0.0f);
        if (lane == 0) sh_warp[0] = rsqrtf(tot / (float)dim + eps);
    }
    barrier_lds();
    float inv = sh_warp[0];

    float* lat_dst = comp_latent_out + (size_t)p_rel * (size_t)dim;
    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        int d = tid + iter * 256;
        if (d < dim) {
            float normed = val[iter] * inv * norm_w[d];
            sh_norm[d] = normed;
            lat_dst[d] = normed;
        }
    }
    barrier_lds();

    int offset = dim - rope_dim;
    float write_pos = (float)(p * 2);
    uint16_t* k_dst = comp_k_cache + (size_t)p * (size_t)dim;
    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        int d = tid + iter * 256;
        if (d < offset) {
            k_dst[d] = dsv41_f32_to_fp16_u16(sh_norm[d]);
        } else if (d < dim) {
            int rel = d - offset;
            int pair = rel >> 1;
            float theta = dsv41_yarn_theta(pair, rope_dim, freq_base, yarn_scale, orig_ctx, beta_fast, beta_slow);
            float ang = write_pos * theta;
            float s, c;
            __sincosf(ang, &s, &c);
            float x0 = sh_norm[offset + pair * 2];
            float x1 = sh_norm[offset + pair * 2 + 1];
            float out_v = ((rel & 1) == 0) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
            k_dst[d] = dsv41_f32_to_fp16_u16(out_v);
        }
    }
}

// 2-to-1 per-channel softmax pooling + RMSNorm (`comp_latent_out`) + YaRN tail-64 RoPE into FP8 E4M3 + F32 scale.
// `comp_k_fp8` and `comp_k_scale` may reside in VRAM or PinnedHostBuffer UVA.
// Launches `grid = (n_new_blocks, 1, 1)`, `block = (256, 1, 1)` for `dim = 512`.
extern "C" __global__ void dsv41_compressor_pool_r2_fp8_f32(
    const float* __restrict__ ckv,       // [nt, 512]
    const float* __restrict__ cgate,     // [nt, 512]
    const float* __restrict__ norm_w,    // [512]
    const float* __restrict__ rem_ckv,   // nullable [512]
    const float* __restrict__ rem_cgate, // nullable [512]
    float* __restrict__ comp_latent_out, // [n_new_blocks, 512] (un-RoPE'd, for indexer K)
    uint8_t* __restrict__ comp_k_fp8,    // [max_blocks, 512] (FP8 E4M3, RoPE'd at 2*p, tail 64)
    float* __restrict__ comp_k_scale,    // [max_blocks] (per-row F32 scale)
    int dim,
    int start_pos,
    int rope_dim,
    float freq_base,
    float yarn_scale,
    int orig_ctx,
    float beta_fast,
    float beta_slow,
    float eps,
    int n_new_blocks
) {
    int p_rel = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (p_rel >= n_new_blocks || dim > 512) return;

    int block_start = start_pos >> 1;
    int p = block_start + p_rel;
    int pos0 = p * 2;
    int pos1 = pos0 + 1;

    float val[2] = {0.0f, 0.0f};
    float ss = 0.0f;
    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        int d = tid + iter * 256;
        if (d < dim) {
            float v0 = (pos0 < start_pos) ? rem_ckv[d] : ckv[(size_t)(pos0 - start_pos) * (size_t)dim + (size_t)d];
            float g0 = (pos0 < start_pos) ? rem_cgate[d] : cgate[(size_t)(pos0 - start_pos) * (size_t)dim + (size_t)d];
            float v1 = ckv[(size_t)(pos1 - start_pos) * (size_t)dim + (size_t)d];
            float g1 = cgate[(size_t)(pos1 - start_pos) * (size_t)dim + (size_t)d];
            float mx = fmaxf(g0, g1);
            float e0 = expf(g0 - mx);
            float e1 = expf(g1 - mx);
            float w0 = e0 / (e0 + e1);
            float pooled = w0 * v0 + (1.0f - w0) * v1;
            val[iter] = pooled;
            ss += pooled * pooled;
        }
    }

    ss = warp_reduce_sum(ss);
    __shared__ float sh_warp[8];
    __shared__ float sh_norm[512];
    int wid = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) sh_warp[wid] = ss;
    barrier_lds();
    if (wid == 0) {
        float tot = warp_reduce_sum((lane < 8) ? sh_warp[lane] : 0.0f);
        if (lane == 0) sh_warp[0] = rsqrtf(tot / (float)dim + eps);
    }
    barrier_lds();
    float inv = sh_warp[0];

    float* lat_dst = comp_latent_out + (size_t)p_rel * (size_t)dim;
    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        int d = tid + iter * 256;
        if (d < dim) {
            float normed = val[iter] * inv * norm_w[d];
            sh_norm[d] = normed;
            lat_dst[d] = normed;
        }
    }
    barrier_lds();

    int offset = dim - rope_dim;
    float write_pos = (float)(p * 2);
    float r_val[2] = {0.0f, 0.0f};
    float amax = 0.0f;
    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        int d = tid + iter * 256;
        if (d < offset) {
            r_val[iter] = sh_norm[d];
            amax = fmaxf(amax, fabsf(r_val[iter]));
        } else if (d < dim) {
            int rel = d - offset;
            int pair = rel >> 1;
            float theta = dsv41_yarn_theta(pair, rope_dim, freq_base, yarn_scale, orig_ctx, beta_fast, beta_slow);
            float ang = write_pos * theta;
            float s, c;
            __sincosf(ang, &s, &c);
            float x0 = sh_norm[offset + pair * 2];
            float x1 = sh_norm[offset + pair * 2 + 1];
            float out_v = ((rel & 1) == 0) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
            r_val[iter] = out_v;
            amax = fmaxf(amax, fabsf(out_v));
        }
    }

    amax = warp_reduce_max(amax);
    if (lane == 0) sh_warp[wid] = amax;
    barrier_lds();
    if (wid == 0) {
        float tot_max = warp_reduce_max((lane < 8) ? sh_warp[lane] : 0.0f);
        if (lane == 0) sh_warp[0] = fmaxf(tot_max / 448.0f, 1e-12f);
    }
    barrier_lds();
    float sc = sh_warp[0];
    float inv_sc = 1.0f / sc;
    if (tid == 0) comp_k_scale[p] = sc;

    uint8_t* k_dst = comp_k_fp8 + (size_t)p * (size_t)dim;
    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        int d = tid + iter * 256;
        if (d < dim) {
            k_dst[d] = f32_to_fp8_e4m3(r_val[iter] * inv_sc);
        }
    }
}

// Store F32 vectors `[nt, dim]` into per-row scaled FP8 E4M3 cache (`dst_fp8` and `dst_scale` may be VRAM or UVA).
// Grid = (nt, 1, 1), Block = (128, 1, 1).
extern "C" __global__ void dsv41_store_kv_fp8(
    const float* __restrict__ src,   // [nt, dim]
    uint8_t* __restrict__ dst_fp8,   // [cap, dim]
    float* __restrict__ dst_scale,   // [cap]
    int start_idx,
    int dim,
    int nt
) {
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (t >= nt || dim <= 0) return;

    const float* s_row = src + (size_t)t * (size_t)dim;
    float local_max = 0.0f;
    for (int d = tid; d < dim; d += 128) {
        local_max = fmaxf(local_max, fabsf(s_row[d]));
    }
    local_max = warp_reduce_max(local_max);
    __shared__ float sh_wmax[4];
    int wid = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) sh_wmax[wid] = local_max;
    barrier_lds();
    if (wid == 0) {
        float tmax = warp_reduce_max((lane < 4) ? sh_wmax[lane] : 0.0f);
        if (lane == 0) sh_wmax[0] = fmaxf(tmax / 448.0f, 1e-12f);
    }
    barrier_lds();

    float sc = sh_wmax[0];
    float inv_sc = 1.0f / sc;
    int slot = start_idx + t;
    if (tid == 0) dst_scale[slot] = sc;
    uint8_t* d_row = dst_fp8 + (size_t)slot * (size_t)dim;
    for (int d = tid; d < dim; d += 128) {
        d_row[d] = f32_to_fp8_e4m3(s_row[d] * inv_sc);
    }
}

// Store F32 vectors `[nt, dim]` into FP16 cache (`dst[(start_idx + t) & ring_mask]` when `ring_mask != 0`, else `dst[start_idx + t]`).
// Grid = (ceil(dim / 256), nt, 1), Block = (256, 1, 1).
extern "C" __global__ void dsv41_store_kv_fp16(
    const float* __restrict__ src, // [nt, dim]
    uint16_t* __restrict__ dst,    // [cap, dim]
    int start_idx,
    int dim,
    int ring_mask,
    int nt
) {
    int d = (int)blockIdx.x * 256 + (int)threadIdx.x;
    int t = (int)blockIdx.y;
    if (t >= nt || d >= dim) return;
    if (ring_mask != 0 && t < nt - (ring_mask + 1)) return;
    int slot = start_idx + t;
    if (ring_mask != 0) slot &= ring_mask;
    dst[(size_t)slot * (size_t)dim + (size_t)d] = dsv41_f32_to_fp16_u16(src[(size_t)t * (size_t)dim + (size_t)d]);
}

// Lightning Indexer scorer over FP16 compressed index keys `[n_comp, 128]` for DeepSeek-V4.1 (`n_idx_head <= 32`).
// Grid = (ceil(n_comp / 4), nt, 1), Block = (128, 1, 1).
extern "C" __global__ void dsv41_indexer_score_f32(
    const float* __restrict__ iq,         // [nt, n_idx_head, 128]
    const float* __restrict__ iw,         // [nt, n_idx_head] (pre-scale or raw; scaled by w_scale here)
    const uint16_t* __restrict__ idx_k,   // [n_comp, 128] FP16
    const uint8_t* __restrict__ cand_mask,// nullable [nt, n_cand_blocks]
    const int32_t* __restrict__ pos_ids,  // [nt]
    float* __restrict__ scores_out,       // [nt, score_stride]
    int score_stride,
    int n_comp,
    int n_idx_head,
    int compress_ratio,
    int sliding_window,
    int cand_block_size,
    int n_cand_blocks,
    float w_scale,
    int nt
) {
    int t = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int p = (int)blockIdx.x * 4 + wid;
    if (t >= nt || p >= n_comp) return;

    int q_pos = pos_ids[t];
    int block_end = (p + 1) * compress_ratio - 1;
    int swa_first = q_pos - sliding_window + 1;
    bool eligible = (block_end < swa_first);
    if (eligible && cand_mask != nullptr) {
        int cb = p / cand_block_size;
        if (cb >= n_cand_blocks || cand_mask[(size_t)t * (size_t)n_cand_blocks + (size_t)cb] == 0u) {
            eligible = false;
        }
    }
    if (!eligible) {
        if (lane == 0) {
            scores_out[(size_t)t * (size_t)score_stride + (size_t)p] = -1e30f;
        }
        return;
    }

    const uint2* kp_u2 = (const uint2*)(idx_k + (size_t)p * 128u);
    uint2 h4 = kp_u2[lane];
    float k0 = dsv41_fp16_to_f32((uint16_t)(h4.x & 0xffffu));
    float k1 = dsv41_fp16_to_f32((uint16_t)(h4.x >> 16));
    float k2 = dsv41_fp16_to_f32((uint16_t)(h4.y & 0xffffu));
    float k3 = dsv41_fp16_to_f32((uint16_t)(h4.y >> 16));

    const float* iq_t = iq + (size_t)t * (size_t)n_idx_head * 128u;
    const float* iw_t = iw + (size_t)t * (size_t)n_idx_head;
    float total_score = 0.0f;
    for (int h = 0; h < n_idx_head; ++h) {
        float4 q4 = ((const float4*)(iq_t + (size_t)h * 128u))[lane];
        float dot = warp_reduce_sum(k0 * q4.x + k1 * q4.y + k2 * q4.z + k3 * q4.w);
        if (lane == 0 && dot > 0.0f) {
            total_score += (iw_t[h] * w_scale) * dot;
        }
    }
    if (lane == 0) {
        scores_out[(size_t)t * (size_t)score_stride + (size_t)p] = total_score;
    }
}

// Lightning Indexer scorer over per-row scaled FP8 E4M3 index keys `[n_comp, 128]` for DeepSeek-V4.1 (`n_idx_head <= 32`).
// Grid = (ceil(n_comp / 4), nt, 1), Block = (128, 1, 1).
extern "C" __global__ void dsv41_indexer_score_fp8_f32(
    const float* __restrict__ iq,            // [nt, n_idx_head, 128]
    const float* __restrict__ iw,            // [nt, n_idx_head]
    const uint8_t* __restrict__ idx_k_fp8,   // [n_comp, 128] FP8 E4M3
    const float* __restrict__ idx_k_scale,   // [n_comp] F32 per-row scale
    const uint8_t* __restrict__ cand_mask,   // nullable [nt, n_cand_blocks]
    const int32_t* __restrict__ pos_ids,     // [nt]
    float* __restrict__ scores_out,          // [nt, score_stride]
    int score_stride,
    int n_comp,
    int n_idx_head,
    int compress_ratio,
    int sliding_window,
    int cand_block_size,
    int n_cand_blocks,
    float w_scale,
    int nt
) {
    int t = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int p = (int)blockIdx.x * 4 + wid;
    if (t >= nt || p >= n_comp) return;

    int q_pos = pos_ids[t];
    int block_end = (p + 1) * compress_ratio - 1;
    int swa_first = q_pos - sliding_window + 1;
    bool eligible = (block_end < swa_first);
    if (eligible && cand_mask != nullptr) {
        int cb = ((cand_block_size > 0) && ((cand_block_size & (cand_block_size - 1)) == 0))
            ? (int)((uint32_t)p >> (__ffs(cand_block_size) - 1))
            : (p / cand_block_size);
        if (cb >= n_cand_blocks || cand_mask[(size_t)t * (size_t)n_cand_blocks + (size_t)cb] == 0u) {
            eligible = false;
        }
    }
    if (!eligible) {
        if (lane == 0) {
            scores_out[(size_t)t * (size_t)score_stride + (size_t)p] = -1e30f;
        }
        return;
    }

    uint32_t pk4 = ((const uint32_t*)(idx_k_fp8 + (size_t)p * 128u))[lane];
#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
    float k0 = __builtin_amdgcn_cvt_f32_fp8(pk4, 0);
    float k1 = __builtin_amdgcn_cvt_f32_fp8(pk4, 1);
    float k2 = __builtin_amdgcn_cvt_f32_fp8(pk4, 2);
    float k3 = __builtin_amdgcn_cvt_f32_fp8(pk4, 3);
#else
    float k0 = fp8_e4m3_to_f32((uint8_t)(pk4 & 0xffu));
    float k1 = fp8_e4m3_to_f32((uint8_t)((pk4 >> 8) & 0xffu));
    float k2 = fp8_e4m3_to_f32((uint8_t)((pk4 >> 16) & 0xffu));
    float k3 = fp8_e4m3_to_f32((uint8_t)((pk4 >> 24) & 0xffu));
#endif

    const float* iq_t = iq + (size_t)t * (size_t)n_idx_head * 128u;
    const float* iw_t = iw + (size_t)t * (size_t)n_idx_head;
    float total_score = 0.0f;
    int h = 0;
    for (; h + 3 < n_idx_head; h += 4) {
        const float* qp_base = iq_t + (size_t)h * 128u + (size_t)lane * 4u;
        float4 w4 = *(const float4*)(iw_t + h);
#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
        register float rk0 asm("v6") = k0;
        register float rk1 asm("v7") = k1;
        register float rk2 asm("v8") = k2;
        register float rk3 asm("v9") = k3;
        register float d0 asm("v17");
        register float d1 asm("v22");
        register float d2 asm("v25");
        register float d3 asm("v30");
        uint32_t slo = 0x76543210u, shi = 0xfedcba98u;
        asm(
            "s_clause 0x3\n\t"
            "global_load_b128 v[17:20], %[qp], off\n\t"
            "global_load_b128 v[21:24], %[qp], off offset:512\n\t"
            "global_load_b128 v[25:28], %[qp], off offset:1024\n\t"
            "global_load_b128 v[29:32], %[qp], off offset:1536\n\t"
            "s_wait_loadcnt 0x2\n\t"
            "v_dual_mul_f32 v17, v6, v17 :: v_dual_mul_f32 v22, v7, v22\n\t"
            "s_wait_loadcnt 0x0\n\t"
            "v_dual_mul_f32 v25, v6, v25 :: v_dual_mul_f32 v30, v7, v30\n\t"
            "s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)\n\t"
            "v_dual_fmac_f32 v17, v7, v18 :: v_dual_fmac_f32 v22, v6, v21\n\t"
            "v_dual_fmac_f32 v25, v7, v26 :: v_dual_fmac_f32 v30, v6, v29\n\t"
            "s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)\n\t"
            "v_dual_fmac_f32 v17, v8, v19 :: v_dual_fmac_f32 v22, v9, v24\n\t"
            "v_dual_fmac_f32 v25, v8, v27 :: v_dual_fmac_f32 v30, v9, v32\n\t"
            "s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)\n\t"
            "v_dual_fmac_f32 v17, v9, v20 :: v_dual_fmac_f32 v22, v8, v23\n\t"
            "v_dual_fmac_f32 v25, v9, v28 :: v_dual_fmac_f32 v30, v8, v31\n\t"
            "s_delay_alu instid0(VALU_DEP_2)\n\t"
            "v_permlanex16_b32 v18, v17, %[slo], %[shi]\n\t"
            "v_permlanex16_b32 v21, v22, %[slo], %[shi]\n\t"
            "v_permlanex16_b32 v26, v25, %[slo], %[shi]\n\t"
            "v_permlanex16_b32 v29, v30, %[slo], %[shi]\n\t"
            "v_dual_add_f32 v17, v17, v18 :: v_dual_add_f32 v22, v22, v21\n\t"
            "v_dual_add_f32 v25, v25, v26 :: v_dual_add_f32 v30, v30, v29\n\t"
            "s_delay_alu instid0(VALU_DEP_2)\n\t"
            "v_add_f32_dpp v17, v17, v17 row_xmask:8 row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp v25, v25, v25 row_xmask:8 row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp v30, v30, v30 row_xmask:8 row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp v17, v17, v17 row_xmask:4 row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp v25, v25, v25 row_xmask:4 row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp v30, v30, v30 row_xmask:4 row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp v17, v17, v17 row_xmask:2 row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp v25, v25, v25 row_xmask:2 row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp v30, v30, v30 row_xmask:2 row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp v17, v17, v17 row_xmask:1 row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp v25, v25, v25 row_xmask:1 row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp v30, v30, v30 row_xmask:1 row_mask:0xf bank_mask:0xf\n\t"
            "s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)\n\t"
            "v_dual_max_num_f32 v17, 0, v17 :: v_dual_max_num_f32 v22, 0, v22\n\t"
            "v_dual_max_num_f32 v25, 0, v25 :: v_dual_max_num_f32 v30, 0, v30"
            : "=&v"(d0), "=&v"(d1), "=&v"(d2), "=&v"(d3)
            : [qp]"v"(qp_base),
              "v"(rk0), "v"(rk1), "v"(rk2), "v"(rk3),
              [slo]"s"(slo), [shi]"s"(shi)
            : "v18", "v19", "v20", "v21", "v23", "v24",
              "v26", "v27", "v28", "v29", "v31", "v32", "memory"
        );
#else
        (void)qp_base;
        float4 q0 = ((const float4*)(iq_t + (size_t)(h + 0) * 128u))[lane];
        float4 q1 = ((const float4*)(iq_t + (size_t)(h + 1) * 128u))[lane];
        float4 q2 = ((const float4*)(iq_t + (size_t)(h + 2) * 128u))[lane];
        float4 q3 = ((const float4*)(iq_t + (size_t)(h + 3) * 128u))[lane];
        float d0 = fmaxf(0.0f, warp_reduce_sum(k0 * q0.x + k1 * q0.y + k2 * q0.z + k3 * q0.w));
        float d1 = fmaxf(0.0f, warp_reduce_sum(k0 * q1.x + k1 * q1.y + k2 * q1.z + k3 * q1.w));
        float d2 = fmaxf(0.0f, warp_reduce_sum(k0 * q2.x + k1 * q2.y + k2 * q2.z + k3 * q2.w));
        float d3 = fmaxf(0.0f, warp_reduce_sum(k0 * q3.x + k1 * q3.y + k2 * q3.z + k3 * q3.w));
#endif
        if (lane == 0) {
            total_score += ((w4.x * d0 + w4.y * d1) + (w4.z * d2 + w4.w * d3)) * w_scale;
        }
    }
    for (; h < n_idx_head; ++h) {
        float4 q4 = ((const float4*)(iq_t + (size_t)h * 128u))[lane];
        float dot = fmaxf(0.0f, warp_reduce_sum(k0 * q4.x + k1 * q4.y + k2 * q4.z + k3 * q4.w));
        if (lane == 0) {
            total_score += (iw_t[h] * w_scale) * dot;
        }
    }
    if (lane == 0) {
        scores_out[(size_t)t * (size_t)score_stride + (size_t)p] = total_score * idx_k_scale[p];
    }
}

// 1D max-pool over `cand_block_size` (`8`) scores on Layer 20 (`grid = (ceil(n_cand / 256), nt, 1)`, `block = (256, 1, 1)`).
extern "C" __global__ void dsv41_indexer_cand_pool_f32(
    const float* __restrict__ scores, // [nt, score_stride]
    float* __restrict__ cand_scores,  // [nt, n_cand]
    int score_stride,
    int n_comp,
    int n_cand,
    int cand_block_size,
    int nt
) {
    int cb = (int)blockIdx.x * 256 + (int)threadIdx.x;
    int t = (int)blockIdx.y;
    if (t >= nt || cb >= n_cand) return;

    const float* sr = scores + (size_t)t * (size_t)score_stride;
    int p0 = cb * cand_block_size;
    int p1 = min(n_comp, p0 + cand_block_size);
    float mx = -1e30f;
    for (int p = p0; p < p1; ++p) {
        mx = fmaxf(mx, sr[p]);
    }
    cand_scores[(size_t)t * (size_t)n_cand + (size_t)cb] = mx;
}

// Exact 4-pass 8-bit MSB radix top-k selection filtering `scores[t, p] > min_valid` (`block = 1024`, `grid = (nt, 1, 1)`).
// If `sel_indices != nullptr`, writes top `top_k` selected indices (`-1` padded).
// If `mask_out != nullptr`, writes `[nt, n_items]` byte mask (`1` for selected, `0` otherwise).
extern "C" __global__ void dsv41_radix_topk_i32(
    const float* __restrict__ scores,    // [nt, score_stride]
    int32_t* __restrict__ sel_indices,   // nullable [nt, top_k]
    uint8_t* __restrict__ mask_out,      // nullable [nt, n_items]
    int score_stride,
    int n_items,
    int top_k,
    int nt,
    float min_valid
) {
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (t >= nt) return;

    const float* sc = scores + (size_t)t * (size_t)score_stride;
    int32_t* dst = (sel_indices != nullptr) ? (sel_indices + (size_t)t * (size_t)top_k) : nullptr;
    uint8_t* mdst = (mask_out != nullptr) ? (mask_out + (size_t)t * (size_t)n_items) : nullptr;

    if (mdst != nullptr) {
        for (int p = tid; p < n_items; p += 1024) {
            mdst[p] = 0u;
        }
    }

    int wid = tid >> 5;
    int lane = tid & 31;
    int local_valid = 0;
    for (int p = tid; p < n_items; p += 1024) {
        float v = sc[p];
        if (isfinite(v) && v > min_valid) {
            ++local_valid;
        }
    }
    int w_valid = local_valid;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        w_valid += __shfl_xor(w_valid, off, 32);
    }
    __shared__ uint32_t sh_hist[256];
    __shared__ uint32_t sh_prefix;
    __shared__ uint32_t sh_mask;
    __shared__ int32_t sh_rem_k;
    __shared__ int32_t sh_out_cnt;
    __shared__ int32_t sh_warp_cnt[32];
    __shared__ int32_t sh_valid_cnt;
    __shared__ int32_t sh_sort[512];

    if (lane == 0) sh_warp_cnt[wid] = w_valid;
    barrier_lds();
    if (wid == 0) {
        int tot = sh_warp_cnt[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tot += __shfl_xor(tot, off, 32);
        }
        if (lane == 0) {
            sh_valid_cnt = tot;
            sh_out_cnt = 0;
            sh_prefix = 0u;
            sh_mask = 0u;
            sh_rem_k = top_k;
        }
    }
    barrier_lds();

    int valid_cnt = sh_valid_cnt;
    if (valid_cnt == 0) {
        if (dst != nullptr) {
            for (int k = tid; k < top_k; k += 1024) dst[k] = -1;
        }
        return;
    }

    if (valid_cnt <= top_k) {
        for (int base = 0; base < n_items; base += 1024) {
            int p = base + tid;
            bool hit = (p < n_items) && isfinite(sc[p]) && (sc[p] > min_valid);
            if (mdst != nullptr && hit) {
                mdst[p] = 1u;
            }
            if (dst != nullptr) {
                uint32_t m = (uint32_t)__ballot(hit);
                int wc = __popc(m);
                int wr = __popc(m & ((lane == 0) ? 0u : (0xffffffffu >> (32 - lane))));
                if (lane == 0) sh_warp_cnt[wid] = wc;
                barrier_lds();
                if (wid == 0) {
                    int x = sh_warp_cnt[lane];
                    int incl = x;
                    #pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        int y = __shfl_up(incl, off, 32);
                        if (lane >= off) incl += y;
                    }
                    sh_warp_cnt[lane] = incl - x;
                }
                barrier_lds();
                int cur = sh_out_cnt;
                int gr = cur + sh_warp_cnt[wid] + wr;
                if (hit && gr < top_k) {
                    dst[gr] = p;
                }
                if (wid == 31 && lane == 0) {
                    sh_out_cnt = cur + sh_warp_cnt[31] + wc;
                }
                barrier_lds();
            }
        }
        if (dst != nullptr) {
            for (int k = valid_cnt + tid; k < top_k; k += 1024) {
                dst[k] = -1;
            }
        }
        return;
    }

    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - pass * 8;
        uint32_t cur_pref = sh_prefix;
        uint32_t cur_mask = sh_mask;
        if (tid < 256) sh_hist[tid] = 0u;
        barrier_lds();

        for (int p = tid; p < n_items; p += 1024) {
            float v = sc[p];
            if (isfinite(v) && v > min_valid) {
                uint32_t key = float_to_sortable_u32(v);
                if ((key & cur_mask) == cur_pref) {
                    atomicAdd(&sh_hist[(key >> shift) & 255u], 1u);
                }
            }
        }
        barrier_lds();

        if (tid == 0) {
            int rem = sh_rem_k;
            int acc = 0;
            for (int b = 255; b >= 0; --b) {
                int c = (int)sh_hist[b];
                if (acc + c >= rem) {
                    sh_prefix = cur_pref | ((uint32_t)b << shift);
                    sh_mask = cur_mask | (0xffu << shift);
                    sh_rem_k = rem - acc;
                    break;
                }
                acc += c;
            }
        }
        barrier_lds();
    }

    bool sort_in_lds = (dst != nullptr && top_k > 1 && top_k <= 512);
    if (sort_in_lds && tid < 512) {
        sh_sort[tid] = 0x7fffffff;
    }
    if (sort_in_lds) {
        barrier_lds();
    }

    uint32_t thresh = sh_prefix;
    for (int p = tid; p < n_items; p += 1024) {
        float v = sc[p];
        if (isfinite(v) && v > min_valid) {
            uint32_t key = float_to_sortable_u32(v);
            if (key > thresh) {
                int slot = atomicAdd(&sh_out_cnt, 1);
                if (slot < top_k) {
                    if (sort_in_lds) {
                        sh_sort[slot] = p;
                    } else if (dst != nullptr) {
                        dst[slot] = p;
                    }
                    if (mdst != nullptr) mdst[p] = 1u;
                }
            }
        }
    }
    barrier_lds();

    for (int base = 0; base < n_items; base += 1024) {
        int cur_cnt = sh_out_cnt;
        if (cur_cnt >= top_k) break;
        int p = base + tid;
        float v = (p < n_items) ? sc[p] : -1e30f;
        bool hit = (p < n_items) && isfinite(v) && (v > min_valid) && (float_to_sortable_u32(v) == thresh);
        uint32_t mask = (uint32_t)__ballot(hit);
        int w_cnt = __popc(mask);
        int w_rank = __popc(mask & ((lane == 0) ? 0u : (0xffffffffu >> (32 - lane))));
        if (lane == 0) sh_warp_cnt[wid] = w_cnt;
        barrier_lds();
        if (wid == 0) {
            int x = sh_warp_cnt[lane];
            int incl = x;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int y = __shfl_up(incl, off, 32);
                if (lane >= off) incl += y;
            }
            sh_warp_cnt[lane] = incl - x;
        }
        barrier_lds();
        int global_rank = cur_cnt + sh_warp_cnt[wid] + w_rank;
        if (hit && global_rank < top_k) {
            if (sort_in_lds) {
                sh_sort[global_rank] = p;
            } else if (dst != nullptr) {
                dst[global_rank] = p;
            }
            if (mdst != nullptr) mdst[p] = 1u;
        }
        if (wid == 31 && lane == 0) {
            sh_out_cnt = min(top_k, cur_cnt + sh_warp_cnt[31] + w_cnt);
        }
        barrier_lds();
    }

    if (sort_in_lds) {
        int out_cnt = min(sh_out_cnt, top_k);
        for (int k = 2; k <= 512; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                if (tid < 512) {
                    int ixj = tid ^ j;
                    if (ixj > tid) {
                        int a = sh_sort[tid];
                        int b = sh_sort[ixj];
                        bool asc = ((tid & k) == 0);
                        if ((asc && a > b) || (!asc && a < b)) {
                            sh_sort[tid] = b;
                            sh_sort[ixj] = a;
                        }
                    }
                }
                barrier_lds();
            }
        }
        if (tid < top_k) {
            dst[tid] = (tid < out_cnt) ? sh_sort[tid] : -1;
        }
    }
}

// Shared-KV 512-dim MLA Attention with `attn_sinks`, local SWA-128 (`raw_kv_ring` + `raw_kv_batch`),
// optional selected compressed KV (`comp_kv_cache` via `sel_idx`), and DSpark bidirectional block mode (`mode == 1`).
// 4 query heads/block (`block = 128`), 8 keys x 512 FP16 = 8,192 B static LDS <= 16,384 B.
// Grid = (ceil(n_head / 4), nt, 1), Block = (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 4) dsv41_mla_attn_512_f32(
    const float* __restrict__ q,              // [nt, n_head, 512]
    const uint16_t* __restrict__ raw_kv_ring, // nullable [ring_cap, 512] FP16 (holds positions < start_pos)
    const uint16_t* __restrict__ raw_kv_batch,// nullable [nt, 512] FP16 (holds positions [start_pos .. start_pos + nt))
    const uint16_t* __restrict__ comp_kv,     // nullable [comp_cap, 512] FP16
    const int32_t* __restrict__ sel_idx,      // nullable [nt, max_sel]
    const float* __restrict__ attn_sinks,     // nullable [n_head]
    float* __restrict__ out,                  // [nt, n_head, 512]
    int n_head,
    int ring_cap,
    int start_pos,
    int sliding_window,
    int max_sel,
    int comp_cap,
    float kq_scale,
    int bidir_batch,
    int nt
) {
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int qh = (int)blockIdx.x * 4 + wid;
    int t = (int)blockIdx.y;
    if (t >= nt) return;
    bool active_h = (qh < n_head);

    int d_base = lane * 16;
    float q_reg[16];
    if (active_h) {
        const float* q_ptr = q + ((size_t)t * (size_t)n_head + (size_t)qh) * 512u + (size_t)d_base;
        #pragma unroll
        for (int i = 0; i < 16; ++i) q_reg[i] = q_ptr[i];
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) q_reg[i] = 0.0f;
    }

    __shared__ __align__(16) uint16_t sh_k[8 * 512];
    __shared__ uint8_t sh_valid[8];

    int q_pos = start_pos + t;
    int raw_start = q_pos - sliding_window + 1;
    if (raw_start < 0) raw_start = 0;
    int raw_end = bidir_batch ? (start_pos + nt - 1) : q_pos;
    int ring_mask = ring_cap - 1;

    float m_run = -1e30f;
    float l_run = 0.0f;
    float acc_reg[16] = {
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
    };

    for (int tile_p = raw_start; tile_p <= raw_end; tile_p += 8) {
        int tile_cnt = raw_end - tile_p + 1;
        if (tile_cnt > 8) tile_cnt = 8;

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int j = pass * 4 + wid;
            if (j < tile_cnt) {
                int kp = tile_p + j;
                const uint16_t* src_row = (kp < start_pos)
                    ? (raw_kv_ring != nullptr ? (raw_kv_ring + (size_t)(kp & ring_mask) * 512u) : nullptr)
                    : (raw_kv_batch != nullptr ? (raw_kv_batch + (size_t)(kp - start_pos) * 512u) : nullptr);
                if (src_row != nullptr) {
                    const uint4* s4 = (const uint4*)(src_row + d_base);
                    uint4* d4 = (uint4*)(sh_k + (size_t)j * 512u + (size_t)d_base);
                    d4[0] = s4[0];
                    d4[1] = s4[1];
                    if (lane == 0) sh_valid[j] = 1u;
                } else if (lane == 0) {
                    sh_valid[j] = 0u;
                }
            }
        }
        barrier_lds();

        for (int j = 0; j < tile_cnt; ++j) {
            if (sh_valid[j] == 0u) continue;
            const uint16_t* kp = sh_k + (size_t)j * 512u + (size_t)d_base;
            float kf[16];
            float dot_part = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                kf[i] = dsv41_fp16_to_f32(kp[i]);
                dot_part += q_reg[i] * kf[i];
            }
            float score = warp_reduce_sum(dot_part) * kq_scale;
            float m_new = fmaxf(m_run, score);
            float alpha = expf_hw(m_run - m_new);
            float prob = expf_hw(score - m_new);
            l_run = l_run * alpha + prob;
            m_run = m_new;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                acc_reg[i] = acc_reg[i] * alpha + prob * kf[i];
            }
        }
        barrier_lds();
    }

    if (comp_kv != nullptr && sel_idx != nullptr && max_sel > 0) {
        const int32_t* sel_row = sel_idx + (size_t)t * (size_t)max_sel;
        for (int s_base = 0; s_base < max_sel; s_base += 8) {
            if (sel_row[s_base] < 0) break;
            int tile_cnt = max_sel - s_base;
            if (tile_cnt > 8) tile_cnt = 8;

            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                int j = pass * 4 + wid;
                if (j < tile_cnt) {
                    int cp = sel_row[s_base + j];
                    if (cp >= 0 && cp < comp_cap) {
                        const uint4* s4 = (const uint4*)(comp_kv + (size_t)cp * 512u + (size_t)d_base);
                        uint4* d4 = (uint4*)(sh_k + (size_t)j * 512u + (size_t)d_base);
                        d4[0] = s4[0];
                        d4[1] = s4[1];
                        if (lane == 0) sh_valid[j] = 1u;
                    } else if (lane == 0) {
                        sh_valid[j] = 0u;
                    }
                }
            }
            barrier_lds();

            for (int j = 0; j < tile_cnt; ++j) {
                if (sh_valid[j] == 0u) continue;
                const uint16_t* kp = sh_k + (size_t)j * 512u + (size_t)d_base;
                float kf[16];
                float dot_part = 0.0f;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    kf[i] = dsv41_fp16_to_f32(kp[i]);
                    dot_part += q_reg[i] * kf[i];
                }
                float score = warp_reduce_sum(dot_part) * kq_scale;
                float m_new = fmaxf(m_run, score);
                float alpha = expf_hw(m_run - m_new);
                float prob = expf_hw(score - m_new);
                l_run = l_run * alpha + prob;
                m_run = m_new;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    acc_reg[i] = acc_reg[i] * alpha + prob * kf[i];
                }
            }
            barrier_lds();
        }
    }

    if (!active_h) return;

    float scale_out;
    if (attn_sinks != nullptr) {
        float s_sink = attn_sinks[qh];
        float m_fin = fmaxf(m_run, s_sink);
        float alpha_out = (l_run > 0.0f) ? expf_hw(m_run - m_fin) : 0.0f;
        float denom = l_run * alpha_out + expf_hw(s_sink - m_fin);
        scale_out = (denom > 0.0f) ? (alpha_out / denom) : 0.0f;
    } else {
        scale_out = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    }

    float* out_ptr = out + ((size_t)t * (size_t)n_head + (size_t)qh) * 512u + (size_t)d_base;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        out_ptr[i] = acc_reg[i] * scale_out;
    }
}

// Shared-KV 512-dim MLA Attention with FP16 local SWA-128 ring + per-row scaled FP8 E4M3 `comp_kv_fp8` (VRAM or UVA).
// Keeps static LDS <= 8,232 B (`<= 16,384 B`, 4 WG/WGP occupancy). Grid = (ceil(n_head / 4), nt, 1), Block = (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 4) dsv41_mla_attn_512_fp8_f32(
    const float* __restrict__ q,              // [nt, n_head, 512]
    const uint16_t* __restrict__ raw_kv_ring, // nullable [ring_cap, 512] FP16
    const uint16_t* __restrict__ raw_kv_batch,// nullable [nt, 512] FP16
    const uint8_t* __restrict__ comp_kv_fp8,  // nullable [comp_cap, 512] FP8 E4M3 (VRAM or UVA)
    const float* __restrict__ comp_kv_scale,  // nullable [comp_cap] F32 per-row scale (VRAM or UVA)
    const int32_t* __restrict__ sel_idx,      // nullable [nt, max_sel]
    const float* __restrict__ attn_sinks,     // nullable [n_head]
    float* __restrict__ out,                  // [nt, n_head, 512]
    int n_head,
    int ring_cap,
    int start_pos,
    int sliding_window,
    int max_sel,
    int comp_cap,
    float kq_scale,
    int bidir_batch,
    int nt
) {
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int qh = (int)blockIdx.x * 4 + wid;
    int t = (int)blockIdx.y;
    if (t >= nt) return;
    bool active_h = (qh < n_head);

    int d_base = lane * 16;
    float q_reg[16];
    if (active_h) {
        const float* q_ptr = q + ((size_t)t * (size_t)n_head + (size_t)qh) * 512u + (size_t)d_base;
        #pragma unroll
        for (int i = 0; i < 16; ++i) q_reg[i] = q_ptr[i];
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) q_reg[i] = 0.0f;
    }

    __shared__ __align__(16) uint16_t sh_k[8 * 512];
    __shared__ float sh_sc[8];
    __shared__ uint8_t sh_valid[8];

    int q_pos = start_pos + t;
    int raw_start = q_pos - sliding_window + 1;
    if (raw_start < 0) raw_start = 0;
    int raw_end = bidir_batch ? (start_pos + nt - 1) : q_pos;
    int ring_mask = ring_cap - 1;

    float m_run = -1e30f;
    float l_run = 0.0f;
    float acc_reg[16] = {
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
    };

    for (int tile_p = raw_start; tile_p <= raw_end; tile_p += 8) {
        int tile_cnt = raw_end - tile_p + 1;
        if (tile_cnt > 8) tile_cnt = 8;

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int j = pass * 4 + wid;
            if (j < tile_cnt) {
                int kp = tile_p + j;
                const uint16_t* src_row = (kp < start_pos)
                    ? (raw_kv_ring != nullptr ? (raw_kv_ring + (size_t)(kp & ring_mask) * 512u) : nullptr)
                    : (raw_kv_batch != nullptr ? (raw_kv_batch + (size_t)(kp - start_pos) * 512u) : nullptr);
                if (src_row != nullptr) {
                    const uint4* s4 = (const uint4*)(src_row + d_base);
                    uint4* d4 = (uint4*)(sh_k + (size_t)j * 512u + (size_t)d_base);
                    d4[0] = s4[0];
                    d4[1] = s4[1];
                    if (lane == 0) sh_valid[j] = 1u;
                } else if (lane == 0) {
                    sh_valid[j] = 0u;
                }
            }
        }
        barrier_lds();

        for (int j = 0; j < tile_cnt; ++j) {
            if (sh_valid[j] == 0u) continue;
            const uint16_t* kp = sh_k + (size_t)j * 512u + (size_t)d_base;
            float kf[16];
            float dot_part = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                kf[i] = dsv41_fp16_to_f32(kp[i]);
                dot_part += q_reg[i] * kf[i];
            }
            float score = warp_reduce_sum(dot_part) * kq_scale;
            float m_new = fmaxf(m_run, score);
            float alpha = expf_hw(m_run - m_new);
            float prob = expf_hw(score - m_new);
            l_run = l_run * alpha + prob;
            m_run = m_new;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                acc_reg[i] = acc_reg[i] * alpha + prob * kf[i];
            }
        }
        barrier_lds();
    }

    if (comp_kv_fp8 != nullptr && comp_kv_scale != nullptr && sel_idx != nullptr && max_sel > 0) {
        uint8_t* sh_k8 = (uint8_t*)sh_k;
        const int32_t* sel_row = sel_idx + (size_t)t * (size_t)max_sel;
        for (int s_base = 0; s_base < max_sel; s_base += 8) {
            if (sel_row[s_base] < 0) break;
            int tile_cnt = max_sel - s_base;
            if (tile_cnt > 8) tile_cnt = 8;

            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                int j = pass * 4 + wid;
                if (j < tile_cnt) {
                    int cp = sel_row[s_base + j];
                    if (cp >= 0 && cp < comp_cap) {
                        *((uint4*)(sh_k8 + (size_t)j * 512u + (size_t)d_base)) =
                            *((const uint4*)(comp_kv_fp8 + (size_t)cp * 512u + (size_t)d_base));
                        if (lane == 0) {
                            sh_sc[j] = comp_kv_scale[cp];
                            sh_valid[j] = 1u;
                        }
                    } else if (lane == 0) {
                        sh_valid[j] = 0u;
                    }
                }
            }
            barrier_lds();

            for (int j = 0; j < tile_cnt; ++j) {
                if (sh_valid[j] == 0u) continue;
                const uint64_t* kp64 = (const uint64_t*)(sh_k8 + (size_t)j * 512u + (size_t)d_base);
                float kf[16];
                fp8x8_e4m3_to_f32(kp64[0], kf);
                fp8x8_e4m3_to_f32(kp64[1], kf + 8);
                float dot_part = 0.0f;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    dot_part += q_reg[i] * kf[i];
                }
                float sc = sh_sc[j];
                float score = warp_reduce_sum(dot_part) * (sc * kq_scale);
                float m_new = fmaxf(m_run, score);
                float alpha = expf_hw(m_run - m_new);
                float prob = expf_hw(score - m_new);
                float p_sc = prob * sc;
                l_run = l_run * alpha + prob;
                m_run = m_new;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    acc_reg[i] = acc_reg[i] * alpha + p_sc * kf[i];
                }
            }
            barrier_lds();
        }
    }

    if (!active_h) return;

    float scale_out;
    if (attn_sinks != nullptr) {
        float s_sink = attn_sinks[qh];
        float m_fin = fmaxf(m_run, s_sink);
        float alpha_out = (l_run > 0.0f) ? expf_hw(m_run - m_fin) : 0.0f;
        float denom = l_run * alpha_out + expf_hw(s_sink - m_fin);
        scale_out = (denom > 0.0f) ? (alpha_out / denom) : 0.0f;
    } else {
        scale_out = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    }

    float* out_ptr = out + ((size_t)t * (size_t)n_head + (size_t)qh) * 512u + (size_t)d_base;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        out_ptr[i] = acc_reg[i] * scale_out;
    }
}

// Native RDNA4 gfx1201 FP16-WMMA 512-dim MLA Attention (16 Q heads per WG = 4x fewer KV reads + 16x16x16 FP16 WMMA).
// Static LDS = 13,136 B <= 16,384 B (4 WG/WGP). Grid = (ceil(n_head / 16), nt, 1), Block = (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 2) dsv41_mla_attn_512_fp8_wmma_gfx12(
    const float* __restrict__ q,              // [nt, n_head, 512]
    const uint16_t* __restrict__ raw_kv_ring, // nullable [ring_cap, 512] FP16
    const uint16_t* __restrict__ raw_kv_batch,// nullable [nt, 512] FP16
    const uint8_t* __restrict__ comp_kv_fp8,  // nullable [comp_cap, 512] FP8 E4M3 (VRAM or UVA)
    const float* __restrict__ comp_kv_scale,  // nullable [comp_cap] F32 per-row scale (VRAM or UVA)
    const int32_t* __restrict__ sel_idx,      // nullable [nt, max_sel]
    const float* __restrict__ attn_sinks,     // nullable [n_head]
    float* __restrict__ out,                  // [nt, n_head, 512]
    int n_head,
    int ring_cap,
    int start_pos,
    int sliding_window,
    int max_sel,
    int comp_cap,
    float kq_scale,
    int bidir_batch,
    int nt
) {
    int qh_base = (int)blockIdx.x * 16;
    int t = (int)blockIdx.y;
    if (t >= nt) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;      // 0..3 -> 128 dims each of D=512
    int lane = tid & 31;
    int mn = lane & 15;      // 0..15 -> head within 16-head group or dim/kv within 16-tile
    int k_off = (lane >> 4) * 8;
    int d_wave = wid * 128;
    int qh = qh_base + mn;
    bool active_h = (qh < n_head);

    f16x8 q_reg[8];
    float q_sc = 0.0f;
    if (active_h) {
        const float* qp = q + ((size_t)t * (size_t)n_head + (size_t)qh) * 512u + (size_t)(d_wave + k_off);
        float amax = 0.0f;
        #pragma nounroll
        for (int dt = 0; dt < 8; ++dt) {
            const float* qd = qp + dt * 16;
            float4 a = *(const float4*)qd;
            float4 b = *(const float4*)(qd + 4);
            float m0 = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
            float m1 = fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w)));
            amax = fmaxf(amax, fmaxf(m0, m1));
        }
        amax = fmaxf(amax, shfl_xor16_gfx12(amax));
        float q_inv = (amax > 1e-30f) ? (16.0f / amax) : 0.0f;
        q_sc = (amax > 1e-30f) ? ((amax * (1.0f / 16.0f)) * kq_scale) : 0.0f;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const float* qd = qp + dt * 16;
            float4 a = *(const float4*)qd;
            float4 b = *(const float4*)(qd + 4);
            q_reg[dt][0] = __float2half_rn(a.x * q_inv);
            q_reg[dt][1] = __float2half_rn(a.y * q_inv);
            q_reg[dt][2] = __float2half_rn(a.z * q_inv);
            q_reg[dt][3] = __float2half_rn(a.w * q_inv);
            q_reg[dt][4] = __float2half_rn(b.x * q_inv);
            q_reg[dt][5] = __float2half_rn(b.y * q_inv);
            q_reg[dt][6] = __float2half_rn(b.z * q_inv);
            q_reg[dt][7] = __float2half_rn(b.w * q_inv);
            if ((dt & 1) == 1) asm volatile("" ::: "memory");
        }
    } else {
        __half z = __float2half_rn(0.0f);
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) q_reg[dt] = {z, z, z, z, z, z, z, z};
    }

    union MlaSharedK {
        uint16_t fp16[8][520];
        uint8_t fp8[16][520];
    };
    __shared__ __align__(16) MlaSharedK sh_k;
    __shared__ __align__(16) float sh_s[4][16][16];
    __shared__ __align__(16) __half sh_p[16][20];
    __shared__ float sh_sc[16];
    __shared__ uint8_t sh_valid[16];

    int q_pos = start_pos + t;
    int raw_start = q_pos - sliding_window + 1;
    if (raw_start < 0) raw_start = 0;
    int raw_end = bidir_batch ? (start_pos + nt - 1) : q_pos;
    int ring_mask = ring_cap - 1;
    int d_load = lane * 16; // 32 lanes x 16 elems = 512

    float m_run = -1e30f;
    float l_run = 0.0f;
    f32x8 o_acc[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    __half z_h = __float2half_rn(0.0f);

    // Phase 1: Local SWA FP16 ring/batch (8 keys per tile, 16 heads simultaneously via FP16 WMMA)
    for (int tile_p = raw_start; tile_p <= raw_end; tile_p += 8) {
        int tile_cnt = raw_end - tile_p + 1;
        if (tile_cnt > 8) tile_cnt = 8;

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int j = pass * 4 + wid;
            uint4* d4 = (uint4*)(&sh_k.fp16[j][d_load]);
            if (j < tile_cnt) {
                int kp = tile_p + j;
                const uint16_t* src_row = (kp < start_pos)
                    ? (raw_kv_ring != nullptr ? (raw_kv_ring + (size_t)(kp & ring_mask) * 512u) : nullptr)
                    : (raw_kv_batch != nullptr ? (raw_kv_batch + (size_t)(kp - start_pos) * 512u) : nullptr);
                if (src_row != nullptr) {
                    const uint4* s4 = (const uint4*)(src_row + d_load);
                    d4[0] = s4[0];
                    d4[1] = s4[1];
                    if (lane == 0) sh_valid[j] = 1u;
                } else {
                    d4[0] = make_uint4(0u, 0u, 0u, 0u);
                    d4[1] = make_uint4(0u, 0u, 0u, 0u);
                    if (lane == 0) sh_valid[j] = 0u;
                }
            } else {
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
                if (lane == 0) sh_valid[j] = 0u;
            }
        }
        barrier_lds();

        f32x8 s_part = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
        bool kv_ok = (mn < 8);
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            f16x8 k_frag;
            if (kv_ok) {
                uint4 raw = *(const uint4*)(&sh_k.fp16[mn][d_wave + dt * 16 + k_off]);
                memcpy(&k_frag, &raw, 16);
            } else {
                k_frag = {z_h, z_h, z_h, z_h, z_h, z_h, z_h, z_h};
            }
            s_part = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(k_frag, q_reg[dt], s_part);
        }
#endif
        if (k_off == 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) sh_s[wid][mn][i] = s_part[i] * q_sc;
        }
        barrier_lds();

        float s_tot[8];
        float m_loc = -1e30f;
        if (k_off == 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float sv = (i < tile_cnt && sh_valid[i] != 0u)
                    ? ((sh_s[0][mn][i] + sh_s[1][mn][i]) + (sh_s[2][mn][i] + sh_s[3][mn][i]))
                    : -1e30f;
                s_tot[i] = sv;
                m_loc = fmaxf(m_loc, sv);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_tot[i] = -1e30f;
        }
        float m_blk = fmaxf(m_loc, shfl_xor16_gfx12(m_loc));
        float m_new = fmaxf(m_run, m_blk);
        bool ok_a1 = (m_run > -1e29f && m_new > -1e29f);
        float ea1 = expf_hw(ok_a1 ? (m_run - m_new) : -128.0f);
        float alpha = ok_a1 ? ea1 : 0.0f;
        float p_sum = 0.0f;
        float pv_w[8];
        float p_amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            bool ok_p1 = (m_new > -1e29f && s_tot[i] > -1e29f);
            float ep1 = expf_hw(ok_p1 ? (s_tot[i] - m_new) : -128.0f);
            float p = ok_p1 ? ep1 : 0.0f;
            p_sum += p;
            pv_w[i] = p;
            p_amax = fmaxf(p_amax, p);
        }
        float l_blk = p_sum + shfl_xor16_gfx12(p_sum);
        l_run = l_run * alpha + l_blk;
        m_run = m_new;

        p_amax = fmaxf(p_amax, shfl_xor16_gfx12(p_amax));
        float p_inv = (p_amax > 1e-30f) ? (16.0f / p_amax) : 0.0f;
        float p_sc = (p_amax > 1e-30f) ? (p_amax * (1.0f / 16.0f)) : 0.0f;
        if (wid == 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) sh_p[mn][k_off + i] = __float2half_rn(pv_w[i] * p_inv);
        }
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_acc[dt][i] *= alpha;
        }
        barrier_lds();

#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
        f16x8 p_frag;
        {
            uint4 raw = *(const uint4*)(&sh_p[mn][k_off]);
            memcpy(&p_frag, &raw, 16);
        }
        uint16_t v_mask16 = (k_off == 0) ? 0xffffu : 0u;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int dim_r = d_wave + dt * 16 + mn;
            f16x8 v_frag;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint16_t hbits = sh_k.fp16[i][dim_r] & v_mask16;
                __half hv;
                memcpy(&hv, &hbits, 2);
                v_frag[i] = hv;
            }
            f32x8 pv = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            pv = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v_frag, p_frag, pv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_acc[dt][i] = fmaf(pv[i], p_sc, o_acc[dt][i]);
            asm volatile("" ::: "memory");
        }
#endif
        barrier_lds();
    }

    // Phase 2: Sparse compressed FP8 E4M3 KV (16 keys per tile, full 16x16x16 FP16 WMMA)
    if (comp_kv_fp8 != nullptr && comp_kv_scale != nullptr && sel_idx != nullptr && max_sel > 0) {
        const int32_t* sel_row = sel_idx + (size_t)t * (size_t)max_sel;
        for (int s_base = 0; s_base < max_sel; s_base += 16) {
            if (sel_row[s_base] < 0) break;
            int tile_cnt = max_sel - s_base;
            if (tile_cnt > 16) tile_cnt = 16;

            int j0 = (0 + wid < tile_cnt) ? (0 + wid) : 0;
            int j1 = (4 + wid < tile_cnt) ? (4 + wid) : 0;
            int j2 = (8 + wid < tile_cnt) ? (8 + wid) : 0;
            int j3 = (12 + wid < tile_cnt) ? (12 + wid) : 0;
            int cp0 = sel_row[s_base + j0];
            int cp1 = sel_row[s_base + j1];
            int cp2 = sel_row[s_base + j2];
            int cp3 = sel_row[s_base + j3];
            bool ok0 = (0 + wid < tile_cnt) && ((uint32_t)cp0 < (uint32_t)comp_cap);
            bool ok1 = (4 + wid < tile_cnt) && ((uint32_t)cp1 < (uint32_t)comp_cap);
            bool ok2 = (8 + wid < tile_cnt) && ((uint32_t)cp2 < (uint32_t)comp_cap);
            bool ok3 = (12 + wid < tile_cnt) && ((uint32_t)cp3 < (uint32_t)comp_cap);
            uint32_t scp0 = ok0 ? (uint32_t)cp0 : 0u;
            uint32_t scp1 = ok1 ? (uint32_t)cp1 : 0u;
            uint32_t scp2 = ok2 ? (uint32_t)cp2 : 0u;
            uint32_t scp3 = ok3 ? (uint32_t)cp3 : 0u;
            uint4 kv0 = *((const uint4*)(comp_kv_fp8 + (size_t)scp0 * 512u + (size_t)d_load));
            uint4 kv1 = *((const uint4*)(comp_kv_fp8 + (size_t)scp1 * 512u + (size_t)d_load));
            uint4 kv2 = *((const uint4*)(comp_kv_fp8 + (size_t)scp2 * 512u + (size_t)d_load));
            uint4 kv3 = *((const uint4*)(comp_kv_fp8 + (size_t)scp3 * 512u + (size_t)d_load));
            float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
            if (lane == 0) {
                float rsc0 = comp_kv_scale[scp0];
                float rsc1 = comp_kv_scale[scp1];
                float rsc2 = comp_kv_scale[scp2];
                float rsc3 = comp_kv_scale[scp3];
                sc0 = ok0 ? rsc0 : 0.0f;
                sc1 = ok1 ? rsc1 : 0.0f;
                sc2 = ok2 ? rsc2 : 0.0f;
                sc3 = ok3 ? rsc3 : 0.0f;
            }
            if (!ok0) kv0 = make_uint4(0u, 0u, 0u, 0u);
            if (!ok1) kv1 = make_uint4(0u, 0u, 0u, 0u);
            if (!ok2) kv2 = make_uint4(0u, 0u, 0u, 0u);
            if (!ok3) kv3 = make_uint4(0u, 0u, 0u, 0u);
            *((uint4*)(&sh_k.fp8[0 + wid][d_load]))  = kv0;
            *((uint4*)(&sh_k.fp8[4 + wid][d_load]))  = kv1;
            *((uint4*)(&sh_k.fp8[8 + wid][d_load]))  = kv2;
            *((uint4*)(&sh_k.fp8[12 + wid][d_load])) = kv3;
            if (lane == 0) {
                sh_sc[0 + wid]  = sc0; sh_valid[0 + wid]  = ok0 ? 1u : 0u;
                sh_sc[4 + wid]  = sc1; sh_valid[4 + wid]  = ok1 ? 1u : 0u;
                sh_sc[8 + wid]  = sc2; sh_valid[8 + wid]  = ok2 ? 1u : 0u;
                sh_sc[12 + wid] = sc3; sh_valid[12 + wid] = ok3 ? 1u : 0u;
            }
            barrier_lds();

            f32x8 s_part = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                f16x8 k_frag;
                uint64_t pk = *(const uint64_t*)(&sh_k.fp8[mn][d_wave + dt * 16 + k_off]);
                float kf[8];
                fp8x8_e4m3_to_f32(pk, kf);
                #pragma unroll
                for (int i = 0; i < 8; ++i) k_frag[i] = __float2half_rn(kf[i]);
                s_part = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(k_frag, q_reg[dt], s_part);
                if ((dt & 1) == 1) asm volatile("" ::: "memory");
            }
#endif
            #pragma unroll
            for (int i = 0; i < 8; ++i) sh_s[wid][mn][k_off + i] = s_part[i] * q_sc;
            barrier_lds();

            float s_tot[8];
            float m_loc = -1e30f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int kv = k_off + i;
                float sv = (kv < tile_cnt && sh_valid[kv] != 0u)
                    ? (((sh_s[0][mn][kv] + sh_s[1][mn][kv]) + (sh_s[2][mn][kv] + sh_s[3][mn][kv])) * sh_sc[kv])
                    : -1e30f;
                s_tot[i] = sv;
                m_loc = fmaxf(m_loc, sv);
            }
            float m_blk = fmaxf(m_loc, shfl_xor16_gfx12(m_loc));
            float m_new = fmaxf(m_run, m_blk);
            bool ok_a2 = (m_run > -1e29f && m_new > -1e29f);
            float ea2 = expf_hw(ok_a2 ? (m_run - m_new) : -128.0f);
            float alpha = ok_a2 ? ea2 : 0.0f;
            float p_sum = 0.0f;
            float pv_w[8];
            float p_amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                bool ok_p2 = (m_new > -1e29f && s_tot[i] > -1e29f);
                float ep2 = expf_hw(ok_p2 ? (s_tot[i] - m_new) : -128.0f);
                float p = ok_p2 ? ep2 : 0.0f;
                p_sum += p;
                float pw = p * sh_sc[k_off + i];
                pv_w[i] = pw;
                p_amax = fmaxf(p_amax, pw);
            }
            float l_blk = p_sum + shfl_xor16_gfx12(p_sum);
            l_run = l_run * alpha + l_blk;
            m_run = m_new;

            p_amax = fmaxf(p_amax, shfl_xor16_gfx12(p_amax));
            float p_inv = (p_amax > 1e-30f) ? (16.0f / p_amax) : 0.0f;
            float p_sc = (p_amax > 1e-30f) ? (p_amax * (1.0f / 16.0f)) : 0.0f;
            if (wid == 0) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) sh_p[mn][k_off + i] = __float2half_rn(pv_w[i] * p_inv);
            }
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) o_acc[dt][i] *= alpha;
            }
            barrier_lds();

#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
            f16x8 p_frag;
            {
                uint4 raw = *(const uint4*)(&sh_p[mn][k_off]);
                memcpy(&p_frag, &raw, 16);
            }
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int dim_r = d_wave + dt * 16 + mn;
                f16x8 v_frag;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    uint8_t b = sh_k.fp8[k_off + i][dim_r];
                    v_frag[i] = __float2half_rn(fp8_e4m3_to_f32(b));
                }
                f32x8 pv = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                pv = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v_frag, p_frag, pv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) o_acc[dt][i] = fmaf(pv[i], p_sc, o_acc[dt][i]);
                if ((dt & 1) == 1) asm volatile("" ::: "memory");
            }
#endif
            barrier_lds();
        }
    }

    if (!active_h) return;

    float scale_out;
    if (attn_sinks != nullptr) {
        float s_sink = attn_sinks[qh];
        float m_fin = fmaxf(m_run, s_sink);
        float alpha_out = (l_run > 0.0f) ? expf_hw(m_run - m_fin) : 0.0f;
        float denom = l_run * alpha_out + expf_hw(s_sink - m_fin);
        scale_out = (denom > 0.0f) ? (alpha_out / denom) : 0.0f;
    } else {
        scale_out = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    }

    float* out_ptr = out + ((size_t)t * (size_t)n_head + (size_t)qh) * 512u + (size_t)d_wave;
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        float* op = out_ptr + dt * 16 + k_off;
        *(float4*)op = make_float4(
            o_acc[dt][0] * scale_out, o_acc[dt][1] * scale_out,
            o_acc[dt][2] * scale_out, o_acc[dt][3] * scale_out
        );
        *(float4*)(op + 4) = make_float4(
            o_acc[dt][4] * scale_out, o_acc[dt][5] * scale_out,
            o_acc[dt][6] * scale_out, o_acc[dt][7] * scale_out
        );
    }
}

// DSpark sequential Markov logit add: `logits[v] += dot(markov_w2[v, 0..rank], markov_w1[prev_tok, 0..rank])`.
// Optimized for `rank == 256` (`BF16`): 8 warps/block (`block = 256`), each warp loads 1 `uint4` per vocab row.
// Grid = (ceil(vocab_size / 8), 1, 1), Block = (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 4) dsv41_markov_add_bf16_f32(
    const uint16_t* __restrict__ markov_w1, // [vocab_size, rank] BF16
    const uint16_t* __restrict__ markov_w2, // [vocab_size, rank] BF16
    const int32_t* __restrict__ d_prev_tok, // nullable device pointer
    int32_t prev_tok_imm,
    float* __restrict__ logits,             // [vocab_size] F32 in/out
    int vocab_size,
    int rank
) {
    __shared__ float sh_h[256];
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int prev_tok = (d_prev_tok != nullptr) ? *d_prev_tok : prev_tok_imm;

    if (rank == 256) {
        const uint16_t* w1_row = markov_w1 + (size_t)prev_tok * 256u;
        sh_h[tid] = (prev_tok >= 0 && prev_tok < vocab_size) ? rd_bf16_u16(w1_row[tid]) : 0.0f;
        barrier_lds();

        int v = (int)blockIdx.x * 8 + wid;
        if (v >= vocab_size) return;

        const uint4* w2_u4 = (const uint4*)(markov_w2 + (size_t)v * 256u);
        uint4 h8 = w2_u4[lane];
        int k0 = lane * 8;
        float dot = 0.0f;
        dot = fmaf(rd_bf16_u16((uint16_t)(h8.x & 0xffffu)), sh_h[k0 + 0], dot);
        dot = fmaf(rd_bf16_u16((uint16_t)(h8.x >> 16)),    sh_h[k0 + 1], dot);
        dot = fmaf(rd_bf16_u16((uint16_t)(h8.y & 0xffffu)), sh_h[k0 + 2], dot);
        dot = fmaf(rd_bf16_u16((uint16_t)(h8.y >> 16)),    sh_h[k0 + 3], dot);
        dot = fmaf(rd_bf16_u16((uint16_t)(h8.z & 0xffffu)), sh_h[k0 + 4], dot);
        dot = fmaf(rd_bf16_u16((uint16_t)(h8.z >> 16)),    sh_h[k0 + 5], dot);
        dot = fmaf(rd_bf16_u16((uint16_t)(h8.w & 0xffffu)), sh_h[k0 + 6], dot);
        dot = fmaf(rd_bf16_u16((uint16_t)(h8.w >> 16)),    sh_h[k0 + 7], dot);
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            logits[v] += dot;
        }
    } else {
        int v = (int)blockIdx.x * 8 + wid;
        if (v >= vocab_size || prev_tok < 0 || prev_tok >= vocab_size) return;
        const uint16_t* w1_row = markov_w1 + (size_t)prev_tok * (size_t)rank;
        const uint16_t* w2_row = markov_w2 + (size_t)v * (size_t)rank;
        float dot = 0.0f;
        for (int k = lane; k < rank; k += 32) {
            dot = fmaf(rd_bf16_u16(w1_row[k]), rd_bf16_u16(w2_row[k]), dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            logits[v] += dot;
        }
    }
}

extern "C" __global__ void dsv41_dspark_conf_f32(
    const float* __restrict__ h_norm,
    const uint16_t* __restrict__ markov_w1,
    const int* __restrict__ d_prev_tok,
    int prev_tok_imm,
    const float* __restrict__ conf_proj,
    float* __restrict__ out_conf,
    int n_embd,
    int rank,
    int vocab_size
) {
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    float acc = 0.0f;
    for (int i = tid; i < n_embd; i += 256) {
        acc = fmaf(h_norm[i], conf_proj[i], acc);
    }

    int prev_tok = d_prev_tok ? *d_prev_tok : prev_tok_imm;
    if (rank > 0 && prev_tok >= 0 && prev_tok < vocab_size) {
        const uint16_t* w1_row = markov_w1 + (size_t)prev_tok * (size_t)rank;
        const float* m_proj = conf_proj + n_embd;
        for (int k = tid; k < rank; k += 256) {
            acc = fmaf(rd_bf16_u16(w1_row[k]), m_proj[k], acc);
        }
    }

    acc = warp_reduce_sum(acc);
    __shared__ float sh_warp[8];
    if (lane == 0) {
        sh_warp[wid] = acc;
    }
    barrier_lds();

    if (tid == 0) {
        float total = sh_warp[0] + sh_warp[1] + sh_warp[2] + sh_warp[3]
                    + sh_warp[4] + sh_warp[5] + sh_warp[6] + sh_warp[7];
        *out_conf = 1.0f / (1.0f + expf(-total));
    }
}

// ========================= GROUP J: RDNA4 SCREENED LM HEAD & BATCHED-HEAD WMMA =========================

typedef int int8_v __attribute__((ext_vector_type(8)));
typedef int int2_v __attribute__((ext_vector_type(2)));

// Packs [n_rows, n_cols] (`n_cols % 128 == 0`) quantized matrix into 2-bit Lloyd-Max chunk-transposed layout:
// `n_chunks = ceil(n_rows / 128)`, `n_groups = n_cols / 128`, 4352 B per `(chunk, group)`:
//   [0..256):    f16 scale[128]
//   [256..2304): u32 clo[128][4]  (blocks 0..1, 2 u32/blk, zero-shuffle iu8 WMMA B-fragment order)
//   [2304..4352):u32 chi[128][4]  (blocks 2..3, 2 u32/blk)
// Grid = (ceil(n_rows / 128), n_cols / 128, 1), Block = (128, 1, 1).
extern "C" __global__ void pack_w2bit_quant_gfx12(
    const uint8_t* __restrict__ w_src,
    uint8_t* __restrict__ w_2bit,
    int n_rows,
    int n_cols,
    size_t row_bytes,
    int quant_type
) {
    int c_idx = (int)blockIdx.x;
    int g = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    int hw = tid >> 4;   // 0..7 half-warp index
    int hl = tid & 15;   // 0..15 lane within half-warp (8 elems/lane -> 128 elems/row)
    int blk = hl >> 2;   // 0..3 (32-elem block)
    int sub = hl & 3;    // 0..3 (8-elem sub-block)
    int q_base = (sub & 1) * 2;
    int which_w = sub >> 1;

    int n_groups = n_cols >> 7;
    size_t chunk_stride = (size_t)n_groups * 4352u;
    uint8_t* g_base = w_2bit + (size_t)c_idx * chunk_stride + (size_t)g * 4352u;
    int col_base = g * 128 + hl * 8;

    for (int r_in = hw; r_in < 128; r_in += 8) {
        int r = c_idx * 128 + r_in;
        uint32_t* clo = (uint32_t*)(g_base + 256u + (size_t)r_in * 16u);
        uint32_t* chi = (uint32_t*)(g_base + 2304u + (size_t)r_in * 16u);

        if (r >= n_rows) {
            if (hl == 0) ((uint16_t*)g_base)[r_in] = 0;
            if ((sub & 1) == 0) {
                if (blk < 2) clo[blk * 2 + which_w] = 0u;
                else         chi[(blk - 2) * 2 + which_w] = 0u;
            }
            continue;
        }

        const uint8_t* w_row = w_src + (size_t)r * row_bytes;
        float wg[8];
        unpack_quant_8_f32(quant_type, w_row, col_base, n_cols, wg);

        float ss = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) ss = fmaf(wg[i], wg[i], ss);
        ss = half_warp_reduce_sum(ss);
        float s = 0.9957f * sqrtf(ss * (1.0f / 128.0f));

        for (int it = 0; it < 4 && s > 0.0f; ++it) {
            float inv = 1.0f / s;
            float num = 0.0f;
            float den = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float c = fminf(fmaxf(rintf(wg[i] * inv + 1.5f), 0.0f), 3.0f);
                float l = c - 1.5f;
                num = fmaf(wg[i], l, num);
                den = fmaf(l, l, den);
            }
            num = half_warp_reduce_sum(num);
            den = half_warp_reduce_sum(den);
            if (!(num > 0.0f) || !(den > 0.0f)) break;
            s = num / den;
        }

        uint16_t sh = dsv41_f32_to_fp16_u16(s);
        if (hl == 0) ((uint16_t*)g_base)[r_in] = sh;
        float sq = dsv41_fp16_to_f32(sh);
        float inv = (sq > 0.0f) ? (1.0f / sq) : 0.0f;

        uint32_t part = 0u;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            int c0 = (inv > 0.0f) ? __float2int_rn(wg[b] * inv + 1.5f) : 1;
            c0 = (c0 < 0) ? 0 : ((c0 > 3) ? 3 : c0);
            int c1 = (inv > 0.0f) ? __float2int_rn(wg[4 + b] * inv + 1.5f) : 1;
            c1 = (c1 < 0) ? 0 : ((c1 > 3) ? 3 : c1);
            part |= ((uint32_t)c0 << (b * 8 + q_base * 2))
                  | ((uint32_t)c1 << (b * 8 + (q_base + 1) * 2));
        }
        uint32_t word = part | __shfl_xor(part, 1, 32);
        if ((sub & 1) == 0) {
            if (blk < 2) clo[blk * 2 + which_w] = word;
            else         chi[(blk - 2) * 2 + which_w] = word;
        }
    }
}

// Quantizes [nt, n_cols] FP32 activations into ScreenQ8_1Block (40 B/32 elems: f32 d, f32 s, i8 qs[32]).
// Grid = (n_cols / 32, nt, 1), Block = (32, 1, 1).
extern "C" __global__ void quant_q8_1_screen_f32(
    const float* __restrict__ x,
    uint8_t* __restrict__ x_q8_1,
    int n_cols,
    int nt
) {
    int blk = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int lane = (int)threadIdx.x;
    if (t >= nt) return;

    int col = blk * 32 + lane;
    float v = (col < n_cols) ? x[(size_t)t * (size_t)n_cols + (size_t)col] : 0.0f;
    float sum_v = warp_reduce_sum(v);
    float amax = warp_reduce_max(fabsf(v));
    float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
    float id = (d > 1e-30f) ? (1.0f / d) : 0.0f;
    int q = (id > 0.0f) ? __float2int_rn(v * id) : 0;
    q = (q < -127) ? -127 : ((q > 127) ? 127 : q);

    size_t blk_stride = (size_t)(n_cols >> 5) * 40u;
    uint8_t* dst = x_q8_1 + (size_t)t * blk_stride + (size_t)blk * 40u;
    if (lane == 0) {
        float hdr[2] = { d, sum_v };
        memcpy(dst, hdr, 8);
    }
    ((int8_t*)(dst + 8))[lane] = (int8_t)q;
}

// Two-stage LM head stage 1: hardware RDNA4 iu8 WMMA (`16x16x16`) over chunk-transposed 2-bit Lloyd-Max weights.
// Handles 1 <= nt <= 16 concurrently. Grid = (ceil(n_rows / 128), 1, 1), Block = (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 4) head_screen_2bit_wmma_gfx12(
    const uint8_t* __restrict__ w_2bit,
    const uint8_t* __restrict__ x_q8_1,
    float* __restrict__ out_logits,
    int n_rows,
    int n_groups,
    int x_stride_bytes,
    int nt
) {
    __shared__ int32_t sh_qx[4][4][16][2];
    __shared__ float sh_dx[4][16];
    __shared__ float sh_sg[16];

    int c_idx = (int)blockIdx.x;
    int row_base = c_idx * 128;
    if (row_base >= n_rows) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int mn = lane & 15;
    int kh = lane >> 4;
    uint32_t sh_lo = (uint32_t)(kh * 4);
    uint32_t sh_hi = sh_lo + 2u;

    const uint8_t* chunk_base = w_2bit + (size_t)c_idx * (size_t)n_groups * 4352u;
    int r_in0 = wid * 32 + mn;
    int r_in1 = wid * 32 + 16 + mn;

    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int g = 0; g < n_groups; ++g) {
        if (tid < 64) {
            int tok = tid >> 2;
            int blk = tid & 3;
            if (tok < nt) {
                const uint8_t* bp = x_q8_1 + (size_t)tok * (size_t)x_stride_bytes + (size_t)(g * 4 + blk) * 40u;
                float dx = rd_f32(bp);
                float sx = rd_f32(bp + 4);
                uint4 q0, q1;
                memcpy(&q0, bp + 8, 16);
                memcpy(&q1, bp + 24, 16);
                sh_qx[blk][0][tok][0] = (int32_t)q0.x;
                sh_qx[blk][0][tok][1] = (int32_t)q0.y;
                sh_qx[blk][1][tok][0] = (int32_t)q0.z;
                sh_qx[blk][1][tok][1] = (int32_t)q0.w;
                sh_qx[blk][2][tok][0] = (int32_t)q1.x;
                sh_qx[blk][2][tok][1] = (int32_t)q1.y;
                sh_qx[blk][3][tok][0] = (int32_t)q1.z;
                sh_qx[blk][3][tok][1] = (int32_t)q1.w;
                sh_dx[blk][tok] = dx;
                float s_sum = sx;
                s_sum += __shfl_xor(s_sum, 1, 32);
                s_sum += __shfl_xor(s_sum, 2, 32);
                if (blk == 0) {
                    sh_sg[tok] = -1.5f * s_sum;
                }
            } else {
                sh_qx[blk][0][tok][0] = 0; sh_qx[blk][0][tok][1] = 0;
                sh_qx[blk][1][tok][0] = 0; sh_qx[blk][1][tok][1] = 0;
                sh_qx[blk][2][tok][0] = 0; sh_qx[blk][2][tok][1] = 0;
                sh_qx[blk][3][tok][0] = 0; sh_qx[blk][3][tok][1] = 0;
                sh_dx[blk][tok] = 0.0f;
                if (blk == 0) {
                    sh_sg[tok] = 0.0f;
                }
            }
        }
        barrier_lds();

        const uint8_t* g_base = chunk_base + (size_t)g * 4352u;
        float sc0 = dsv41_fp16_to_f32(((const uint16_t*)g_base)[r_in0]);
        float sc1 = dsv41_fp16_to_f32(((const uint16_t*)g_base)[r_in1]);
        uint4 c0_lo, c0_hi, c1_lo, c1_hi;
        memcpy(&c0_lo, g_base + 256u + (size_t)r_in0 * 16u, 16);
        memcpy(&c0_hi, g_base + 2304u + (size_t)r_in0 * 16u, 16);
        memcpy(&c1_lo, g_base + 256u + (size_t)r_in1 * 16u, 16);
        memcpy(&c1_hi, g_base + 2304u + (size_t)r_in1 * 16u, 16);

        if (nt == 1) {
            if (kh == 0) {
                float sg = sh_sg[0];
                acc0[0] = fmaf(sc0, sg, acc0[0]);
                acc1[0] = fmaf(sc1, sg, acc1[0]);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float sg = sh_sg[kh * 8 + i];
                acc0[i] = fmaf(sc0, sg, acc0[i]);
                acc1[i] = fmaf(sc1, sg, acc1[i]);
            }
        }

        const uint32_t w0_pairs[4][2] = {
            { c0_lo.x, c0_lo.y }, { c0_lo.z, c0_lo.w },
            { c0_hi.x, c0_hi.y }, { c0_hi.z, c0_hi.w },
        };
        const uint32_t w1_pairs[4][2] = {
            { c1_lo.x, c1_lo.y }, { c1_lo.z, c1_lo.w },
            { c1_hi.x, c1_hi.y }, { c1_hi.z, c1_hi.w },
        };

        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            int2_v a0 = { sh_qx[blk][kh][mn][0], sh_qx[blk][kh][mn][1] };
            int2_v a1 = { sh_qx[blk][2 + kh][mn][0], sh_qx[blk][2 + kh][mn][1] };

            int8_v dot0 = {0, 0, 0, 0, 0, 0, 0, 0};
            {
                int2_v b0 = { (int)((w0_pairs[blk][0] >> sh_lo) & 0x03030303u), (int)((w0_pairs[blk][0] >> sh_hi) & 0x03030303u) };
                int2_v b1 = { (int)((w0_pairs[blk][1] >> sh_lo) & 0x03030303u), (int)((w0_pairs[blk][1] >> sh_hi) & 0x03030303u) };
                dot0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, false, b0, dot0, false);
                dot0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, false, b1, dot0, false);
            }

            int8_v dot1 = {0, 0, 0, 0, 0, 0, 0, 0};
            {
                int2_v b0 = { (int)((w1_pairs[blk][0] >> sh_lo) & 0x03030303u), (int)((w1_pairs[blk][0] >> sh_hi) & 0x03030303u) };
                int2_v b1 = { (int)((w1_pairs[blk][1] >> sh_lo) & 0x03030303u), (int)((w1_pairs[blk][1] >> sh_hi) & 0x03030303u) };
                dot1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, false, b0, dot1, false);
                dot1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, false, b1, dot1, false);
            }

            if (nt == 1) {
                if (kh == 0) {
                    float dx = sh_dx[blk][0];
                    acc0[0] = fmaf(sc0 * dx, (float)dot0[0], acc0[0]);
                    acc1[0] = fmaf(sc1 * dx, (float)dot1[0], acc1[0]);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dx = sh_dx[blk][kh * 8 + i];
                    acc0[i] = fmaf(sc0 * dx, (float)dot0[i], acc0[i]);
                    acc1[i] = fmaf(sc1 * dx, (float)dot1[i], acc1[i]);
                }
            }
        }
        barrier_lds();
    }

    int row0 = row_base + r_in0;
    int row1 = row_base + r_in1;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int tok = kh * 8 + i;
        if (tok < nt) {
            if (row0 < n_rows) out_logits[(size_t)tok * (size_t)n_rows + (size_t)row0] = acc0[i];
            if (row1 < n_rows) out_logits[(size_t)tok * (size_t)n_rows + (size_t)row1] = acc1[i];
        }
    }
}

// Stage 2a: 128-WG parallel Top-512 candidate picker (128 blocks x Top-4 = 512 pairwise-distinct rows/token).
// Grid = (128, nt, 1), Block = (64, 1, 1).
extern "C" __global__ void head_pick_top4x128_f32(
    const float* __restrict__ screen_logits,
    int32_t* __restrict__ hot_rows,
    int n_rows
) {
    int b = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const float* row = screen_logits + (size_t)t * (size_t)n_rows;

    int chunk = (n_rows + 127) >> 7;
    int start = b * chunk;
    int end = start + chunk;
    if (end > n_rows) end = n_rows;

    float v0 = -1e35f, v1 = -1e35f, v2 = -1e35f, v3 = -1e35f;
    int   i0 = -1,     i1 = -1,     i2 = -1,     i3 = -1;

    for (int idx = start + tid; idx < end; idx += 64) {
        float v = row[idx];
        if (!isfinite(v) || v < -1e30f) v = -1e30f;
        if (v > v3 || (v == v3 && idx < i3)) {
            if (v > v2 || (v == v2 && idx < i2)) {
                v3 = v2; i3 = i2;
                if (v > v1 || (v == v1 && idx < i1)) {
                    v2 = v1; i2 = i1;
                    if (v > v0 || (v == v0 && idx < i0)) {
                        v1 = v0; i1 = i0;
                        v0 = v;  i0 = idx;
                    } else {
                        v1 = v; i1 = idx;
                    }
                } else {
                    v2 = v; i2 = idx;
                }
            } else {
                v3 = v; i3 = idx;
            }
        }
    }

    __shared__ float sh_v[256];
    __shared__ int32_t sh_i[256];
    __shared__ float wv[2];
    __shared__ int32_t wi[2];
    __shared__ int32_t wp[2];

    sh_v[tid * 4 + 0] = v0; sh_i[tid * 4 + 0] = i0;
    sh_v[tid * 4 + 1] = v1; sh_i[tid * 4 + 1] = i1;
    sh_v[tid * 4 + 2] = v2; sh_i[tid * 4 + 2] = i2;
    sh_v[tid * 4 + 3] = v3; sh_i[tid * 4 + 3] = i3;
    barrier_lds();

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float bv = -1e35f;
        int bi = -1;
        int bp = -1;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int p = tid + j * 64;
            float v = sh_v[p];
            int ci = sh_i[p];
            if (ci >= 0 && (bi < 0 || v > bv || (v == bv && ci < bi))) {
                bv = v; bi = ci; bp = p;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(bv, off, 32);
            int oi = __shfl_xor(bi, off, 32);
            int op = __shfl_xor(bp, off, 32);
            if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
                bv = ov; bi = oi; bp = op;
            }
        }
        if (lane == 0) {
            wv[wid] = bv;
            wi[wid] = bi;
            wp[wid] = bp;
        }
        barrier_lds();
        if (tid == 0) {
            float bv0 = wv[0]; int bi0 = wi[0]; int bp0 = wp[0];
            float bv1 = wv[1]; int bi1 = wi[1]; int bp1 = wp[1];
            int win_i = bi0;
            int win_p = bp0;
            if (bi1 >= 0 && (win_i < 0 || bv1 > bv0 || (bv1 == bv0 && bi1 < win_i))) {
                win_i = bi1;
                win_p = bp1;
            }
            hot_rows[(size_t)t * 512u + (size_t)b * 4u + (size_t)s] = win_i;
            if (win_p >= 0) {
                sh_v[win_p] = -1e35f;
                sh_i[win_p] = -1;
            }
        }
        barrier_lds();
    }
}

// Stage 2b: Exact rescoring of the 512 candidate vocabulary rows (+ optional DSpark Markov bigram bias).
// Works identically on GPU-resident or UVA HostPinned weights! Optionally scatters exact scores into logits_scatter.
// Grid = (128, nt, 1), Block = (128, 1, 1) (4 warps/block = 512 candidate rows/token).
extern "C" __global__ void head_rescore_rows_f32(
    const uint8_t* __restrict__ w_src,
    const float* __restrict__ x,
    const int32_t* __restrict__ hot_rows,
    float* __restrict__ rescored_vals,
    float* __restrict__ logits_scatter,
    const uint16_t* __restrict__ markov_w1,
    const uint16_t* __restrict__ markov_w2,
    const int32_t* __restrict__ d_prev_tok,
    int32_t prev_tok_imm,
    int n_rows,
    int n_cols,
    size_t row_bytes,
    int quant_type,
    int markov_rank
) {
    int wid = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int cand_k = (int)blockIdx.x * 4 + wid;
    int t = (int)blockIdx.y;
    if (cand_k >= 512) return;

    int c = hot_rows[(size_t)t * 512u + (size_t)cand_k];
    if (c < 0 || c >= n_rows) {
        if (lane == 0) {
            rescored_vals[(size_t)t * 512u + (size_t)cand_k] = -1e35f;
        }
        return;
    }

    const uint8_t* w_row = w_src + (size_t)c * row_bytes;
    const float* x_row = x + (size_t)t * (size_t)n_cols;
    float acc = eval_quant_dot_lane(quant_type, w_row, x_row, n_cols, lane);

    if (markov_w1 != nullptr && markov_w2 != nullptr && markov_rank > 0) {
        int prev = (d_prev_tok != nullptr) ? *d_prev_tok : prev_tok_imm;
        if (prev >= 0 && prev < n_rows) {
            const uint16_t* w1_row = markov_w1 + (size_t)prev * (size_t)markov_rank;
            const uint16_t* w2_row = markov_w2 + (size_t)c * (size_t)markov_rank;
            for (int r = lane; r < markov_rank; r += 32) {
                acc = fmaf(rd_bf16_u16(w1_row[r]), rd_bf16_u16(w2_row[r]), acc);
            }
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        rescored_vals[(size_t)t * 512u + (size_t)cand_k] = acc;
        if (logits_scatter != nullptr) {
            logits_scatter[(size_t)t * (size_t)n_rows + (size_t)c] = acc;
        }
    }
}

// Stage 2c: Argmax (+ optional softmax top-1 probability over the 512 candidates) from exact rescored values
// or post-penalty scattered logits. Grid = (nt, 1, 1), Block = (256, 1, 1).
extern "C" __global__ void head_argmax_512_f32(
    const int32_t* __restrict__ hot_rows,
    const float* __restrict__ rescored_vals,
    const float* __restrict__ penalized_logits,
    int32_t* __restrict__ out_argmax,
    uint32_t* __restrict__ out_id_prob_pairs,
    int n_rows
) {
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    int k0 = tid;
    int k1 = tid + 256;
    int c0 = hot_rows[(size_t)t * 512u + (size_t)k0];
    int c1 = hot_rows[(size_t)t * 512u + (size_t)k1];
    float v0 = (c0 >= 0 && c0 < n_rows)
        ? ((penalized_logits != nullptr) ? penalized_logits[(size_t)t * (size_t)n_rows + (size_t)c0]
                                         : rescored_vals[(size_t)t * 512u + (size_t)k0])
        : -1e35f;
    float v1 = (c1 >= 0 && c1 < n_rows)
        ? ((penalized_logits != nullptr) ? penalized_logits[(size_t)t * (size_t)n_rows + (size_t)c1]
                                         : rescored_vals[(size_t)t * 512u + (size_t)k1])
        : -1e35f;
    if (!isfinite(v0)) v0 = -1e35f;
    if (!isfinite(v1)) v1 = -1e35f;

    float best_v = v0;
    int best_c = c0;
    if (c1 >= 0 && (best_c < 0 || v1 > best_v || (v1 == best_v && c1 < best_c))) {
        best_v = v1;
        best_c = c1;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(best_v, off, 32);
        int oc = __shfl_xor(best_c, off, 32);
        if (oc >= 0 && (best_c < 0 || ov > best_v || (ov == best_v && oc < best_c))) {
            best_v = ov;
            best_c = oc;
        }
    }

    __shared__ float sh_v[8];
    __shared__ int32_t sh_c[8];
    __shared__ float sh_s[8];
    if (lane == 0) {
        sh_v[wid] = best_v;
        sh_c[wid] = best_c;
    }
    barrier_lds();

    if (wid == 0) {
        float gv = (lane < 8) ? sh_v[lane] : -1e35f;
        int gc = (lane < 8) ? sh_c[lane] : -1;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor(gv, off, 32);
            int oc = __shfl_xor(gc, off, 32);
            if (oc >= 0 && (gc < 0 || ov > gv || (ov == gv && oc < gc))) {
                gv = ov;
                gc = oc;
            }
        }
        if (lane == 0) {
            sh_v[0] = gv;
            sh_c[0] = gc;
        }
    }
    barrier_lds();

    float max_v = sh_v[0];
    int win_c = sh_c[0];
    if (out_id_prob_pairs != nullptr) {
        float se = 0.0f;
        if (c0 >= 0 && c0 < n_rows && v0 > -1e29f) se += expf(v0 - max_v);
        if (c1 >= 0 && c1 < n_rows && v1 > -1e29f) se += expf(v1 - max_v);
        se = warp_reduce_sum(se);
        if (lane == 0) sh_s[wid] = se;
        barrier_lds();
        if (wid == 0) {
            float gs = (lane < 8) ? sh_s[lane] : 0.0f;
            gs = warp_reduce_sum(gs);
            if (lane == 0) {
                int wc = (win_c >= 0) ? win_c : 0;
                float prob = (win_c >= 0 && gs > 0.0f) ? (1.0f / gs) : 0.0f;
                out_id_prob_pairs[(size_t)t * 2u + 0u] = (uint32_t)wc;
                out_id_prob_pairs[(size_t)t * 2u + 1u] = __float_as_uint(prob);
            }
        }
    }
    if (tid == 0 && out_argmax != nullptr) {
        out_argmax[t] = (win_c >= 0) ? win_c : 0;
    }
}

// Stage 2d: Exact top-K (`top_k <= 64`) over the 512 rescored (or penalized) candidates.
// Grid = (nt, 1, 1), Block = (256, 1, 1).
extern "C" __global__ void head_topk_512_f32(
    const int32_t* __restrict__ hot_rows,
    const float* __restrict__ rescored_vals,
    const float* __restrict__ penalized_logits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int n_rows,
    int top_k
) {
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    int k0 = tid;
    int k1 = tid + 256;
    int c0 = hot_rows[(size_t)t * 512u + (size_t)k0];
    int c1 = hot_rows[(size_t)t * 512u + (size_t)k1];
    float v0 = (c0 >= 0 && c0 < n_rows)
        ? ((penalized_logits != nullptr) ? penalized_logits[(size_t)t * (size_t)n_rows + (size_t)c0]
                                         : rescored_vals[(size_t)t * 512u + (size_t)k0])
        : -1e35f;
    float v1 = (c1 >= 0 && c1 < n_rows)
        ? ((penalized_logits != nullptr) ? penalized_logits[(size_t)t * (size_t)n_rows + (size_t)c1]
                                         : rescored_vals[(size_t)t * 512u + (size_t)k1])
        : -1e35f;
    if (!isfinite(v0)) v0 = -1e35f;
    if (!isfinite(v1)) v1 = -1e35f;

    __shared__ float sh_v[8];
    __shared__ int32_t sh_c[8];
    __shared__ int32_t sh_win_c;

    for (int s = 0; s < top_k; ++s) {
        float lv = v0;
        int lc = c0;
        if (c1 >= 0 && (lc < 0 || v1 > lv || (v1 == lv && c1 < lc))) {
            lv = v1;
            lc = c1;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(lv, off, 32);
            int oc = __shfl_xor(lc, off, 32);
            if (oc >= 0 && (lc < 0 || ov > lv || (ov == lv && oc < lc))) {
                lv = ov;
                lc = oc;
            }
        }
        if (lane == 0) {
            sh_v[wid] = lv;
            sh_c[wid] = lc;
        }
        barrier_lds();
        if (wid == 0) {
            float gv = (lane < 8) ? sh_v[lane] : -1e35f;
            int gc = (lane < 8) ? sh_c[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor(gv, off, 32);
                int oc = __shfl_xor(gc, off, 32);
                if (oc >= 0 && (gc < 0 || ov > gv || (ov == gv && oc < gc))) {
                    gv = ov;
                    gc = oc;
                }
            }
            if (lane == 0) {
                sh_win_c = gc;
                out_ids[(size_t)t * (size_t)top_k + (size_t)s] = gc;
                out_vals[(size_t)t * (size_t)top_k + (size_t)s] = gv;
            }
        }
        barrier_lds();
        int win_c = sh_win_c;
        if (win_c >= 0) {
            if (c0 == win_c) { v0 = -1e35f; c0 = -1; }
            if (c1 == win_c) { v1 = -1e35f; c1 = -1; }
        }
        barrier_lds();
    }
}

// Multi-token SIMT batched per-head GEMM (`2 <= nt <= 16`, `in_dim % 8 == 0`): reads each weight block once across tokens.
// Grid = (ceil(out_dim / 4), n_head, 1), Block = (128, 1, 1).
template <int MAX_T>
__device__ __forceinline__ void batched_head_gemm_quant_mt_impl(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_head,
    int out_dim,
    int in_dim,
    size_t head_stride_bytes,
    size_t row_bytes,
    int quant_type,
    int nt
) {
    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r = (int)blockIdx.x * 4 + warp;
    int h = (int)blockIdx.y;
    if (h >= n_head || r >= out_dim) return;

    const uint8_t* w_row = w + (size_t)h * head_stride_bytes + (size_t)r * row_bytes;
    float acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    int in_b = lane * 8;
    for (int b_col = 0; b_col < in_dim; b_col += 256) {
        int col8 = b_col + in_b;
        if (col8 < in_dim) {
            float w8[8];
            unpack_quant_8_f32(quant_type, w_row, col8, in_dim, w8);
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < nt) {
                    const float* xt = x + ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)in_dim + (size_t)col8;
                    float4 x0, x1;
                    memcpy(&x0, xt, 16);
                    memcpy(&x1, xt + 4, 16);
                    float a = acc[t];
                    a = fmaf(w8[0], x0.x, a);
                    a = fmaf(w8[1], x0.y, a);
                    a = fmaf(w8[2], x0.z, a);
                    a = fmaf(w8[3], x0.w, a);
                    a = fmaf(w8[4], x1.x, a);
                    a = fmaf(w8[5], x1.y, a);
                    a = fmaf(w8[6], x1.z, a);
                    a = fmaf(w8[7], x1.w, a);
                    acc[t] = a;
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < nt) {
            float s = warp_reduce_sum(acc[t]);
            if (lane == 0) {
                y[((size_t)t * (size_t)n_head + (size_t)h) * (size_t)out_dim + (size_t)r] = s;
            }
        }
    }
}

extern "C" __global__ void batched_head_gemm_quant_mt5_f32(
    const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    int n_head, int out_dim, int in_dim, size_t head_stride_bytes, size_t row_bytes, int quant_type, int nt
) {
    batched_head_gemm_quant_mt_impl<5>(w, x, y, n_head, out_dim, in_dim, head_stride_bytes, row_bytes, quant_type, nt);
}

extern "C" __global__ void batched_head_gemm_quant_mt8_f32(
    const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    int n_head, int out_dim, int in_dim, size_t head_stride_bytes, size_t row_bytes, int quant_type, int nt
) {
    batched_head_gemm_quant_mt_impl<8>(w, x, y, n_head, out_dim, in_dim, head_stride_bytes, row_bytes, quant_type, nt);
}

extern "C" __global__ void batched_head_gemm_quant_mt16_f32(
    const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    int n_head, int out_dim, int in_dim, size_t head_stride_bytes, size_t row_bytes, int quant_type, int nt
) {
    batched_head_gemm_quant_mt_impl<16>(w, x, y, n_head, out_dim, in_dim, head_stride_bytes, row_bytes, quant_type, nt);
}

// RDNA4 32x32 BF16 WMMA batched per-head GEMM (`nt > 16 && (in_dim % 32) == 0`).
// Grid = (ceil(out_dim / 32), ceil(nt / 32), n_head), Block = (128, 1, 1).
extern "C" __global__ void batched_head_gemm_wmma_32x32(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_head,
    int out_dim,
    int in_dim,
    size_t head_stride_bytes,
    size_t row_bytes,
    int quant_type,
    int nt
) {
    int h = (int)blockIdx.z;
    if (h >= n_head) return;

    __shared__ __bf16 sh_w[32][36];
    __shared__ __bf16 sh_x[32][36];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int r_in = tid >> 2;
    int sub8 = tid & 3;
    int row_global = (int)blockIdx.x * 32 + r_in;
    int tok_global = (int)blockIdx.y * 32 + r_in;

    const uint8_t* w_head = w + (size_t)h * head_stride_bytes;
    const uint8_t* w_row = (row_global < out_dim) ? (w_head + (size_t)row_global * row_bytes) : nullptr;
    const float* x_row = (tok_global < nt)
        ? (x + ((size_t)tok_global * (size_t)n_head + (size_t)h) * (size_t)in_dim)
        : nullptr;

    int m_base = (wid >> 1) * 16;
    int n_base = (wid & 1) * 16;
    f32x8 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int mn = lane & 15;
    int k_lane_off = (lane >> 4) * 8;
    __bf16 zero_bf = f32_to_bf16_rtne(0.0f);
    if (!w_row) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) sh_w[r_in][sub8 * 8 + j] = zero_bf;
    }
    if (!x_row) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) sh_x[r_in][sub8 * 8 + j] = zero_bf;
    }
    bool active_m_warp = ((int)blockIdx.x * 32 + m_base < out_dim);

    for (int k0 = 0; k0 < in_dim; k0 += 32) {
        int col = k0 + sub8 * 8;
        if (w_row) {
            __bf16 tmp8[8];
            unpack_quant_8_bf16(quant_type, w_row, col, in_dim, tmp8);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh_w[r_in][sub8 * 8 + j] = tmp8[j];
        }
        if (x_row) {
            float xf[8];
            memcpy(xf, x_row + col, 32);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh_x[r_in][sub8 * 8 + j] = f32_to_bf16_rtne(xf[j]);
        }
        barrier_lds();

        if (active_m_warp) {
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                bf16x8 a_frag, b_frag;
                #pragma unroll
                for (int i = 0; i < 8; ++i) a_frag[i] = sh_w[m_base + mn][ks + k_lane_off + i];
                #pragma unroll
                for (int i = 0; i < 8; ++i) b_frag[i] = sh_x[n_base + mn][ks + k_lane_off + i];
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_frag, b_frag, acc);
            }
        }
        barrier_lds();
    }

    int row0 = (int)blockIdx.x * 32 + m_base + (lane >> 4) * 8;
    int tok = (int)blockIdx.y * 32 + n_base + (lane & 15);
    if (tok < nt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = row0 + i;
            if (r < out_dim) {
                y[((size_t)tok * (size_t)n_head + (size_t)h) * (size_t)out_dim + (size_t)r] = acc[i];
            }
        }
    }
}

// Fused RMSNorm(512) + YaRN Tail RoPE(rope_dim <= 64) + FP16 batch KV store (`3 -> 1` launches/layer).
// Grid = (nt, 1, 1), Block = (256, 1, 1). Static LDS = 32 B, 0 spills.
extern "C" __global__ void dsv41_rmsnorm_rope_store_kv_fp16_f32(
    const float* __restrict__ kv_in,     // [nt, 512]
    const float* __restrict__ weight,    // [512]
    const int32_t* __restrict__ pos_ids, // [nt]
    float* __restrict__ kv_norm_out,     // [nt, 512] F32 (for compressor)
    uint16_t* __restrict__ raw_kv_batch, // [nt, 512] FP16
    int rope_dim,
    float freq_base,
    float yarn_scale,
    int orig_ctx,
    float beta_fast,
    float beta_slow,
    float eps,
    int nt
) {
    int t = (int)blockIdx.x;
    if (t >= nt) return;
    int tid = (int)threadIdx.x; // 0..255 -> owns d0 = tid, d1 = tid + 256
    int wid = tid >> 5;
    int lane = tid & 31;
    int d0 = tid;
    int d1 = tid + 256;
    const float* in_row = kv_in + (size_t)t * 512u;
    float v0 = in_row[d0];
    float v1 = in_row[d1];

    float sq = v0 * v0 + v1 * v1;
    sq = warp_reduce_sum(sq);
    __shared__ float sh_warp[8];
    if (lane == 0) sh_warp[wid] = sq;
    barrier_lds();
    float tot_sq = (wid == 0 && lane < 8) ? sh_warp[lane] : 0.0f;
    if (wid == 0) {
        tot_sq = warp_reduce_sum(tot_sq);
        if (lane == 0) sh_warp[0] = rsqrtf(tot_sq * (1.0f / 512.0f) + eps);
    }
    barrier_lds();
    float inv_rms = sh_warp[0];

    v0 = v0 * inv_rms * weight[d0];
    v1 = v1 * inv_rms * weight[d1];

    // Apply forward YaRN RoPE to the trailing `rope_dim` elements (`d1 >= 512 - rope_dim`) via wave32 shfl_xor(1).
    int rope_start = 512 - rope_dim;
    float v1_partner = __shfl_xor(v1, 1, 32);
    if (d1 >= rope_start) {
        int rel = d1 - rope_start;
        int pair_idx = rel >> 1;
        int is_odd = rel & 1;
        float pos = (float)pos_ids[t];
        float theta = dsv41_yarn_theta(pair_idx, rope_dim, freq_base, yarn_scale, orig_ctx, beta_fast, beta_slow);
        float s, c;
        __sincosf(pos * theta, &s, &c);
        float x0 = is_odd ? v1_partner : v1;
        float x1 = is_odd ? v1 : v1_partner;
        v1 = is_odd ? (x0 * s + x1 * c) : (x0 * c - x1 * s);
    }

    float* out_f32 = kv_norm_out + (size_t)t * 512u;
    uint16_t* out_f16 = raw_kv_batch + (size_t)t * 512u;
    out_f32[d0] = v0;
    out_f32[d1] = v1;
    out_f16[d0] = __half_as_ushort(__float2half_rn(v0));
    out_f16[d1] = __half_as_ushort(__float2half_rn(v1));
}

// Compile-time Q8_0 specialized batched per-head GEMM: 2 rows/warp (`8` rows/block, `128` threads),
// 0 B LDS, 0 runtime quant switch, 2x reuse of `x` loads per warp.
template <int MAX_T>
__device__ __forceinline__ void batched_head_gemm_q8_0_mt_impl(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_head,
    int out_dim,
    int in_dim,
    size_t head_stride_bytes,
    size_t row_bytes,
    int nt
) {
    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r0 = (int)blockIdx.x * 8 + warp * 2;
    int h = (int)blockIdx.y;
    if (h >= n_head || r0 >= out_dim) return;

    bool has_r1 = (r0 + 1) < out_dim;
    const uint8_t* w_row0 = w + (size_t)h * head_stride_bytes + (size_t)r0 * row_bytes;
    const uint8_t* w_row1 = has_r1 ? (w_row0 + row_bytes) : w_row0;

    float acc0[MAX_T];
    float acc1[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    int in_b = lane * 8;
    for (int b_col = 0; b_col < in_dim; b_col += 256) {
        int col8 = b_col + in_b;
        if (col8 < in_dim) {
            float w0[8], w1[8];
            unpack_quant_8_ct<QT_Q8_0>(w_row0, col8, w0, nullptr);
            if (has_r1) {
                unpack_quant_8_ct<QT_Q8_0>(w_row1, col8, w1, nullptr);
            }
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < nt) {
                    const float* xt = x + ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)in_dim + (size_t)col8;
                    float4 x0, x1;
                    memcpy(&x0, xt, 16);
                    memcpy(&x1, xt + 4, 16);
                    float a0 = acc0[t];
                    a0 = fmaf(w0[0], x0.x, a0);
                    a0 = fmaf(w0[1], x0.y, a0);
                    a0 = fmaf(w0[2], x0.z, a0);
                    a0 = fmaf(w0[3], x0.w, a0);
                    a0 = fmaf(w0[4], x1.x, a0);
                    a0 = fmaf(w0[5], x1.y, a0);
                    a0 = fmaf(w0[6], x1.z, a0);
                    a0 = fmaf(w0[7], x1.w, a0);
                    acc0[t] = a0;
                    if (has_r1) {
                        float a1 = acc1[t];
                        a1 = fmaf(w1[0], x0.x, a1);
                        a1 = fmaf(w1[1], x0.y, a1);
                        a1 = fmaf(w1[2], x0.z, a1);
                        a1 = fmaf(w1[3], x0.w, a1);
                        a1 = fmaf(w1[4], x1.x, a1);
                        a1 = fmaf(w1[5], x1.y, a1);
                        a1 = fmaf(w1[6], x1.z, a1);
                        a1 = fmaf(w1[7], x1.w, a1);
                        acc1[t] = a1;
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < nt) {
            float s0 = warp_reduce_sum(acc0[t]);
            float s1 = has_r1 ? warp_reduce_sum(acc1[t]) : 0.0f;
            if (lane == 0) {
                size_t base = ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)out_dim + (size_t)r0;
                y[base] = s0;
                if (has_r1) y[base + 1] = s1;
            }
        }
    }
}

#define DEFINE_BATCHED_HEAD_Q8_0(MT) \
extern "C" __global__ __launch_bounds__(128, 6) void batched_head_gemm_q8_0_mt##MT##_f32( \
    const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, \
    int n_head, int out_dim, int in_dim, size_t head_stride_bytes, size_t row_bytes, int nt \
) { \
    batched_head_gemm_q8_0_mt_impl<MT>(w, x, y, n_head, out_dim, in_dim, head_stride_bytes, row_bytes, nt); \
}

DEFINE_BATCHED_HEAD_Q8_0(1)
DEFINE_BATCHED_HEAD_Q8_0(2)
DEFINE_BATCHED_HEAD_Q8_0(4)
DEFINE_BATCHED_HEAD_Q8_0(5)
DEFINE_BATCHED_HEAD_Q8_0(8)
DEFINE_BATCHED_HEAD_Q8_0(12)

// Split-K FlashDecoding FP16-WMMA DeepSeek-V4.1 MLA (`D=512`, `n_splits` in `blockIdx.z`) to fill all 64 R9700 CUs
// during small-`nt` decode (`nt <= 8`). Static LDS = 13,136 B <= 16,384 B (4 WG/WGP), 0 spills.
// Grid = (ceil(n_head / 16), nt, n_splits), Block = (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 2) dsv41_mla_attn_512_fp8_wmma_splitk_gfx12(
    const float* __restrict__ q,              // [nt, n_head, 512]
    const uint16_t* __restrict__ raw_kv_ring, // nullable [ring_cap, 512] FP16
    const uint16_t* __restrict__ raw_kv_batch,// nullable [nt, 512] FP16
    const uint8_t* __restrict__ comp_kv_fp8,  // nullable [comp_cap, 512] FP8 E4M3
    const float* __restrict__ comp_kv_scale,  // nullable [comp_cap] F32
    const int32_t* __restrict__ sel_idx,      // nullable [nt, max_sel]
    float* __restrict__ part_o,               // [n_splits, nt, n_head, 512] unnormalized F32
    float* __restrict__ part_ml,              // [n_splits, nt, n_head, 2] {m_run, l_run}
    int n_head,
    int ring_cap,
    int start_pos,
    int sliding_window,
    int max_sel,
    int comp_cap,
    float kq_scale,
    int bidir_batch,
    int nt,
    int n_splits
) {
    int qh_base = (int)blockIdx.x * 16;
    int t = (int)blockIdx.y;
    int split_id = (int)blockIdx.z;
    if (t >= nt || split_id >= n_splits) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int mn = lane & 15;
    int k_off = (lane >> 4) * 8;
    int d_wave = wid * 128;
    int qh = qh_base + mn;
    bool active_h = (qh < n_head);

    f16x8 q_reg[8];
    float q_sc = 0.0f;
    if (active_h) {
        const float* qp = q + ((size_t)t * (size_t)n_head + (size_t)qh) * 512u + (size_t)(d_wave + k_off);
        float amax = 0.0f;
        #pragma nounroll
        for (int dt = 0; dt < 8; ++dt) {
            const float* qd = qp + dt * 16;
            float4 a = *(const float4*)qd;
            float4 b = *(const float4*)(qd + 4);
            float m0 = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
            float m1 = fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w)));
            amax = fmaxf(amax, fmaxf(m0, m1));
        }
        amax = fmaxf(amax, shfl_xor16_gfx12(amax));
        float q_inv = (amax > 1e-30f) ? (16.0f / amax) : 0.0f;
        q_sc = (amax > 1e-30f) ? ((amax * (1.0f / 16.0f)) * kq_scale) : 0.0f;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const float* qd = qp + dt * 16;
            float4 a = *(const float4*)qd;
            float4 b = *(const float4*)(qd + 4);
            q_reg[dt][0] = __float2half_rn(a.x * q_inv);
            q_reg[dt][1] = __float2half_rn(a.y * q_inv);
            q_reg[dt][2] = __float2half_rn(a.z * q_inv);
            q_reg[dt][3] = __float2half_rn(a.w * q_inv);
            q_reg[dt][4] = __float2half_rn(b.x * q_inv);
            q_reg[dt][5] = __float2half_rn(b.y * q_inv);
            q_reg[dt][6] = __float2half_rn(b.z * q_inv);
            q_reg[dt][7] = __float2half_rn(b.w * q_inv);
            if ((dt & 1) == 1) asm volatile("" ::: "memory");
        }
    } else {
        __half z = __float2half_rn(0.0f);
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) q_reg[dt] = {z, z, z, z, z, z, z, z};
    }

    union MlaSharedK {
        uint16_t fp16[8][520];
        uint8_t fp8[16][520];
    };
    __shared__ __align__(16) MlaSharedK sh_k;
    __shared__ __align__(16) float sh_s[4][16][16];
    __shared__ __align__(16) __half sh_p[16][20];
    __shared__ float sh_sc[16];
    __shared__ uint8_t sh_valid[16];

    int q_pos = start_pos + t;
    int raw_start = q_pos - sliding_window + 1;
    if (raw_start < 0) raw_start = 0;
    int raw_end = bidir_batch ? (start_pos + nt - 1) : q_pos;
    int ring_mask = ring_cap - 1;
    int d_load = lane * 16;

    float m_run = -1e30f;
    float l_run = 0.0f;
    f32x8 o_acc[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    __half z_h = __float2half_rn(0.0f);

    // Phase 1: Local SWA FP16 ring/batch slice assigned to `split_id`
    int n_swa_tiles = (raw_end >= raw_start) ? ((raw_end - raw_start + 8) >> 3) : 0;
    int swa_s0 = (n_swa_tiles * split_id) / n_splits;
    int swa_s1 = (n_swa_tiles * (split_id + 1)) / n_splits;
    for (int st = swa_s0; st < swa_s1; ++st) {
        int tile_p = raw_start + st * 8;
        int tile_cnt = raw_end - tile_p + 1;
        if (tile_cnt > 8) tile_cnt = 8;

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int j = pass * 4 + wid;
            uint4* d4 = (uint4*)(&sh_k.fp16[j][d_load]);
            if (j < tile_cnt) {
                int kp = tile_p + j;
                const uint16_t* src_row = (kp < start_pos)
                    ? (raw_kv_ring != nullptr ? (raw_kv_ring + (size_t)(kp & ring_mask) * 512u) : nullptr)
                    : (raw_kv_batch != nullptr ? (raw_kv_batch + (size_t)(kp - start_pos) * 512u) : nullptr);
                if (src_row != nullptr) {
                    const uint4* s4 = (const uint4*)(src_row + d_load);
                    d4[0] = s4[0];
                    d4[1] = s4[1];
                    if (lane == 0) sh_valid[j] = 1u;
                } else {
                    d4[0] = make_uint4(0u, 0u, 0u, 0u);
                    d4[1] = make_uint4(0u, 0u, 0u, 0u);
                    if (lane == 0) sh_valid[j] = 0u;
                }
            } else {
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
                if (lane == 0) sh_valid[j] = 0u;
            }
        }
        barrier_lds();

        f32x8 s_part = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
        bool kv_ok = (mn < 8);
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            f16x8 k_frag;
            if (kv_ok) {
                uint4 raw = *(const uint4*)(&sh_k.fp16[mn][d_wave + dt * 16 + k_off]);
                memcpy(&k_frag, &raw, 16);
            } else {
                k_frag = {z_h, z_h, z_h, z_h, z_h, z_h, z_h, z_h};
            }
            s_part = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(k_frag, q_reg[dt], s_part);
        }
#endif
        if (k_off == 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) sh_s[wid][mn][i] = s_part[i] * q_sc;
        }
        barrier_lds();

        float s_tot[8];
        float m_loc = -1e30f;
        if (k_off == 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float sv = (i < tile_cnt && sh_valid[i] != 0u)
                    ? ((sh_s[0][mn][i] + sh_s[1][mn][i]) + (sh_s[2][mn][i] + sh_s[3][mn][i]))
                    : -1e30f;
                s_tot[i] = sv;
                m_loc = fmaxf(m_loc, sv);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_tot[i] = -1e30f;
        }
        float m_blk = fmaxf(m_loc, shfl_xor16_gfx12(m_loc));
        float m_new = fmaxf(m_run, m_blk);
        bool ok_a1 = (m_run > -1e29f && m_new > -1e29f);
        float ea1 = expf_hw(ok_a1 ? (m_run - m_new) : -128.0f);
        float alpha = ok_a1 ? ea1 : 0.0f;
        float p_sum = 0.0f;
        float pv_w[8];
        float p_amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            bool ok_p1 = (m_new > -1e29f && s_tot[i] > -1e29f);
            float ep1 = expf_hw(ok_p1 ? (s_tot[i] - m_new) : -128.0f);
            float p = ok_p1 ? ep1 : 0.0f;
            p_sum += p;
            pv_w[i] = p;
            p_amax = fmaxf(p_amax, p);
        }
        float l_blk = p_sum + shfl_xor16_gfx12(p_sum);
        l_run = l_run * alpha + l_blk;
        m_run = m_new;

        p_amax = fmaxf(p_amax, shfl_xor16_gfx12(p_amax));
        float p_inv = (p_amax > 1e-30f) ? (16.0f / p_amax) : 0.0f;
        float p_sc = (p_amax > 1e-30f) ? (p_amax * (1.0f / 16.0f)) : 0.0f;
        if (wid == 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) sh_p[mn][k_off + i] = __float2half_rn(pv_w[i] * p_inv);
        }
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_acc[dt][i] *= alpha;
        }
        barrier_lds();

#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
        f16x8 p_frag;
        {
            uint4 raw = *(const uint4*)(&sh_p[mn][k_off]);
            memcpy(&p_frag, &raw, 16);
        }
        uint16_t v_mask16 = (k_off == 0) ? 0xffffu : 0u;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int dim_r = d_wave + dt * 16 + mn;
            f16x8 v_frag;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint16_t hbits = sh_k.fp16[i][dim_r] & v_mask16;
                __half hv;
                memcpy(&hv, &hbits, 2);
                v_frag[i] = hv;
            }
            f32x8 pv = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            pv = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v_frag, p_frag, pv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_acc[dt][i] = fmaf(pv[i], p_sc, o_acc[dt][i]);
            asm volatile("" ::: "memory");
        }
#endif
        barrier_lds();
    }

    // Phase 2: Sparse compressed FP8 E4M3 KV slice assigned to `split_id`
    if (comp_kv_fp8 != nullptr && comp_kv_scale != nullptr && sel_idx != nullptr && max_sel > 0) {
        const int32_t* sel_row = sel_idx + (size_t)t * (size_t)max_sel;
        int n_sp_tiles = (max_sel + 15) >> 4;
        int sp_s0 = (n_sp_tiles * split_id) / n_splits;
        int sp_s1 = (n_sp_tiles * (split_id + 1)) / n_splits;
        for (int st = sp_s0; st < sp_s1; ++st) {
            int s_base = st * 16;
            if (sel_row[s_base] < 0) break;
            int tile_cnt = max_sel - s_base;
            if (tile_cnt > 16) tile_cnt = 16;

            int j0 = (0 + wid < tile_cnt) ? (0 + wid) : 0;
            int j1 = (4 + wid < tile_cnt) ? (4 + wid) : 0;
            int j2 = (8 + wid < tile_cnt) ? (8 + wid) : 0;
            int j3 = (12 + wid < tile_cnt) ? (12 + wid) : 0;
            int cp0 = sel_row[s_base + j0];
            int cp1 = sel_row[s_base + j1];
            int cp2 = sel_row[s_base + j2];
            int cp3 = sel_row[s_base + j3];
            bool ok0 = (0 + wid < tile_cnt) && ((uint32_t)cp0 < (uint32_t)comp_cap);
            bool ok1 = (4 + wid < tile_cnt) && ((uint32_t)cp1 < (uint32_t)comp_cap);
            bool ok2 = (8 + wid < tile_cnt) && ((uint32_t)cp2 < (uint32_t)comp_cap);
            bool ok3 = (12 + wid < tile_cnt) && ((uint32_t)cp3 < (uint32_t)comp_cap);
            uint32_t scp0 = ok0 ? (uint32_t)cp0 : 0u;
            uint32_t scp1 = ok1 ? (uint32_t)cp1 : 0u;
            uint32_t scp2 = ok2 ? (uint32_t)cp2 : 0u;
            uint32_t scp3 = ok3 ? (uint32_t)cp3 : 0u;
            uint4 kv0 = *((const uint4*)(comp_kv_fp8 + (size_t)scp0 * 512u + (size_t)d_load));
            uint4 kv1 = *((const uint4*)(comp_kv_fp8 + (size_t)scp1 * 512u + (size_t)d_load));
            uint4 kv2 = *((const uint4*)(comp_kv_fp8 + (size_t)scp2 * 512u + (size_t)d_load));
            uint4 kv3 = *((const uint4*)(comp_kv_fp8 + (size_t)scp3 * 512u + (size_t)d_load));
            float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
            if (lane == 0) {
                float rsc0 = comp_kv_scale[scp0];
                float rsc1 = comp_kv_scale[scp1];
                float rsc2 = comp_kv_scale[scp2];
                float rsc3 = comp_kv_scale[scp3];
                sc0 = ok0 ? rsc0 : 0.0f;
                sc1 = ok1 ? rsc1 : 0.0f;
                sc2 = ok2 ? rsc2 : 0.0f;
                sc3 = ok3 ? rsc3 : 0.0f;
            }
            if (!ok0) kv0 = make_uint4(0u, 0u, 0u, 0u);
            if (!ok1) kv1 = make_uint4(0u, 0u, 0u, 0u);
            if (!ok2) kv2 = make_uint4(0u, 0u, 0u, 0u);
            if (!ok3) kv3 = make_uint4(0u, 0u, 0u, 0u);
            *((uint4*)(&sh_k.fp8[0 + wid][d_load]))  = kv0;
            *((uint4*)(&sh_k.fp8[4 + wid][d_load]))  = kv1;
            *((uint4*)(&sh_k.fp8[8 + wid][d_load]))  = kv2;
            *((uint4*)(&sh_k.fp8[12 + wid][d_load])) = kv3;
            if (lane == 0) {
                sh_sc[0 + wid]  = sc0; sh_valid[0 + wid]  = ok0 ? 1u : 0u;
                sh_sc[4 + wid]  = sc1; sh_valid[4 + wid]  = ok1 ? 1u : 0u;
                sh_sc[8 + wid]  = sc2; sh_valid[8 + wid]  = ok2 ? 1u : 0u;
                sh_sc[12 + wid] = sc3; sh_valid[12 + wid] = ok3 ? 1u : 0u;
            }
            barrier_lds();

            f32x8 s_part = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                f16x8 k_frag;
                uint64_t pk = *(const uint64_t*)(&sh_k.fp8[mn][d_wave + dt * 16 + k_off]);
                float kf[8];
                fp8x8_e4m3_to_f32(pk, kf);
                #pragma unroll
                for (int i = 0; i < 8; ++i) k_frag[i] = __float2half_rn(kf[i]);
                s_part = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(k_frag, q_reg[dt], s_part);
                if ((dt & 1) == 1) asm volatile("" ::: "memory");
            }
#endif
            #pragma unroll
            for (int i = 0; i < 8; ++i) sh_s[wid][mn][k_off + i] = s_part[i] * q_sc;
            barrier_lds();

            float s_tot[8];
            float m_loc = -1e30f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int kv = k_off + i;
                float sv = (kv < tile_cnt && sh_valid[kv] != 0u)
                    ? (((sh_s[0][mn][kv] + sh_s[1][mn][kv]) + (sh_s[2][mn][kv] + sh_s[3][mn][kv])) * sh_sc[kv])
                    : -1e30f;
                s_tot[i] = sv;
                m_loc = fmaxf(m_loc, sv);
            }
            float m_blk = fmaxf(m_loc, shfl_xor16_gfx12(m_loc));
            float m_new = fmaxf(m_run, m_blk);
            bool ok_a2 = (m_run > -1e29f && m_new > -1e29f);
            float ea2 = expf_hw(ok_a2 ? (m_run - m_new) : -128.0f);
            float alpha = ok_a2 ? ea2 : 0.0f;
            float p_sum = 0.0f;
            float pv_w[8];
            float p_amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                bool ok_p2 = (m_new > -1e29f && s_tot[i] > -1e29f);
                float ep2 = expf_hw(ok_p2 ? (s_tot[i] - m_new) : -128.0f);
                float p = ok_p2 ? ep2 : 0.0f;
                p_sum += p;
                float pw = p * sh_sc[k_off + i];
                pv_w[i] = pw;
                p_amax = fmaxf(p_amax, pw);
            }
            float l_blk = p_sum + shfl_xor16_gfx12(p_sum);
            l_run = l_run * alpha + l_blk;
            m_run = m_new;

            p_amax = fmaxf(p_amax, shfl_xor16_gfx12(p_amax));
            float p_inv = (p_amax > 1e-30f) ? (16.0f / p_amax) : 0.0f;
            float p_sc = (p_amax > 1e-30f) ? (p_amax * (1.0f / 16.0f)) : 0.0f;
            if (wid == 0) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) sh_p[mn][k_off + i] = __float2half_rn(pv_w[i] * p_inv);
            }
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) o_acc[dt][i] *= alpha;
            }
            barrier_lds();

#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
            f16x8 p_frag;
            {
                uint4 raw = *(const uint4*)(&sh_p[mn][k_off]);
                memcpy(&p_frag, &raw, 16);
            }
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int dim_r = d_wave + dt * 16 + mn;
                f16x8 v_frag;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    uint8_t b = sh_k.fp8[k_off + i][dim_r];
                    v_frag[i] = __float2half_rn(fp8_e4m3_to_f32(b));
                }
                f32x8 pv = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                pv = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v_frag, p_frag, pv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) o_acc[dt][i] = fmaf(pv[i], p_sc, o_acc[dt][i]);
                if ((dt & 1) == 1) asm volatile("" ::: "memory");
            }
#endif
            barrier_lds();
        }
    }

    if (!active_h) return;

    size_t slot_idx = ((size_t)split_id * (size_t)nt + (size_t)t) * (size_t)n_head + (size_t)qh;
    if (wid == 0 && k_off == 0) {
        part_ml[slot_idx * 2u + 0u] = m_run;
        part_ml[slot_idx * 2u + 1u] = l_run;
    }
    float* out_ptr = part_o + slot_idx * 512u + (size_t)d_wave;
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        float* op = out_ptr + dt * 16 + k_off;
        *(float4*)op = make_float4(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]);
        *(float4*)(op + 4) = make_float4(o_acc[dt][4], o_acc[dt][5], o_acc[dt][6], o_acc[dt][7]);
    }
}

// Exact log-sum-exp combine for Split-K MLA (`n_splits <= 8`) with optional fused inverse YaRN RoPE
// (`pos_ids != nullptr`, eliminating `dsv41_rope_tail_f32` inverse launch + `attn_raw` round-trip).
// Grid = (n_head, nt, 1), Block = (256, 1, 1). Static LDS = 0 B, 0 spills.
extern "C" __global__ void dsv41_mla_splitk_reduce_f32(
    const float* __restrict__ part_o,     // [n_splits, nt, n_head, 512]
    const float* __restrict__ part_ml,    // [n_splits, nt, n_head, 2]
    const float* __restrict__ attn_sinks, // nullable [n_head]
    const int32_t* __restrict__ pos_ids,  // nullable [nt] (non-null fuses inverse tail RoPE!)
    float* __restrict__ out,              // [nt, n_head, 512]
    int n_head,
    int nt,
    int n_splits,
    int rope_dim,
    float freq_base,
    float yarn_scale,
    int orig_ctx,
    float beta_fast,
    float beta_slow
) {
    int qh = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    if (qh >= n_head || t >= nt) return;
    int tid = (int)threadIdx.x;
    int d0 = tid;
    int d1 = tid + 256;

    float ms[8];
    float ls[8];
    float m_max = (attn_sinks != nullptr) ? attn_sinks[qh] : -1e30f;
    size_t head_stride = (size_t)nt * (size_t)n_head;
    size_t base_ht = (size_t)t * (size_t)n_head + (size_t)qh;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (s < n_splits) {
            size_t si = (size_t)s * head_stride + base_ht;
            float m_v = part_ml[si * 2u + 0u];
            float l_v = part_ml[si * 2u + 1u];
            ms[s] = m_v;
            ls[s] = l_v;
            if (l_v > 0.0f) m_max = fmaxf(m_max, m_v);
        } else {
            ms[s] = -1e30f;
            ls[s] = 0.0f;
        }
    }

    float denom = (attn_sinks != nullptr && m_max > -1e29f) ? expf_hw(attn_sinks[qh] - m_max) : 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (s < n_splits && ls[s] > 0.0f) {
            float w = expf_hw(ms[s] - m_max);
            denom += ls[s] * w;
            const float* po = part_o + ((size_t)s * head_stride + base_ht) * 512u;
            o0 = fmaf(po[d0], w, o0);
            o1 = fmaf(po[d1], w, o1);
        }
    }
    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    o0 *= inv_denom;
    o1 *= inv_denom;

    if (pos_ids != nullptr && rope_dim > 0) {
        int rope_start = 512 - rope_dim;
        float o1_partner = __shfl_xor(o1, 1, 32);
        if (d1 >= rope_start) {
            int rel = d1 - rope_start;
            int pair_idx = rel >> 1;
            int is_odd = rel & 1;
            float pos = (float)pos_ids[t];
            float theta = dsv41_yarn_theta(pair_idx, rope_dim, freq_base, yarn_scale, orig_ctx, beta_fast, beta_slow);
            float s, c;
            __sincosf(-pos * theta, &s, &c);
            float x0 = is_odd ? o1_partner : o1;
            float x1 = is_odd ? o1 : o1_partner;
            o1 = is_odd ? (x0 * s + x1 * c) : (x0 * c - x1 * s);
        }
    }

    float* out_row = out + base_ht * 512u;
    out_row[d0] = o0;
    out_row[d1] = o1;
}

#include "gfx1201_vision.hiph"
