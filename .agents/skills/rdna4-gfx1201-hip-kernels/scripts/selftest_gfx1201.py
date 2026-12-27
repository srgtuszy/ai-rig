#!/usr/bin/env python3
"""Standalone 6-Kernel RDNA4 (`gfx1201`) Self-Test & Template Materializer (`HIP01..HIP06`).

Verifies `verify_gfx1201_hip.py` across 6 canonical RDNA4 patterns:
  - `HIP01`: Wave32 Fused RMSNorm + SiLU (`__shfl_xor(..., 32)`, `expf_hw`)
  - `HIP02`: Bank-conflict-free XOR-swizzled `32x32` transpose + residual add (`tile[r][tx ^ r]`)
  - `HIP03`: GGUF `Q8_0` matrix-vector GEMV with 4-warp Wave32 reduction
  - `HIP04`: `SWDEV-532959`-safe FP8 E4M3 single-element `__builtin_amdgcn_cvt_f32_fp8` dot product
  - `HIP05`: Cooperative Wave32 online `(max, sum)` row-softmax
  - `HIP06`: RDNA4 Wave32 FP16 WMMA v2 (`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12`)

Each benchmark uses `< 16 MiB` of VRAM so it can run safely alongside a live `:8091` inference server
(or pass `--compile-only` to check HSACO ELF metadata and ISA disassembly without a GPU).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
VERIFY_SCRIPT = SCRIPT_DIR / "verify_gfx1201_hip.py"


def build_reference_benchmarks() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    # HIP01: Wave32 Fused RMSNorm + SiLU
    cases.append(
        {
            "id": "HIP01_wave32_rmsnorm_silu",
            "symbol": "fused_rmsnorm_silu_f32",
            "max_rel_l2": "1e-5",
            "min_speedup": "3.0",
            "require_isa": [],
            "naive_hip": """#include <hip/hip_runtime.h>
#include <cmath>

extern "C" __global__ void fused_rmsnorm_silu_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int rows,
    int cols,
    float eps)
{
    int r = blockIdx.x;
    if (r >= rows || threadIdx.x != 0) return;
    const float* xr = x + (size_t)r * cols;
    const float* gr = gate + (size_t)r * cols;
    float* orow = out + (size_t)r * cols;
    float sq = 0.0f;
    for (int c = 0; c < cols; ++c) sq += xr[c] * xr[c];
    float inv = rsqrtf(sq / (float)cols + eps);
    for (int c = 0; c < cols; ++c) {
        float g = gr[c];
        orow[c] = (xr[c] * inv * weight[c]) * (g / (1.0f + expf(-g)));
    }
}
""",
            "optimized_hip": """#include <hip/hip_runtime.h>
#include <cmath>

__device__ __forceinline__ float expf_hw(float x) {
    return __builtin_amdgcn_exp2f(x * 1.4426950408889634f);
}

extern "C" __global__ void fused_rmsnorm_silu_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int rows,
    int cols,
    float eps)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    const float* xr = x + (size_t)r * cols;
    const float* gr = gate + (size_t)r * cols;
    float* orow = out + (size_t)r * cols;

    float sq = 0.0f;
    for (int c = tid; c < cols; c += bdim) {
        float v = xr[c];
        sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor(sq, off, 32);
    }
    __shared__ float sh_sum[8];
    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) sh_sum[wid] = sq;
    __syncthreads();
    float tot = ((int)tid < (int)(bdim >> 5)) ? sh_sum[tid] : 0.0f;
    if (wid == 0) {
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0) sh_sum[0] = rsqrtf(tot / (float)cols + eps);
    }
    __syncthreads();
    float inv = sh_sum[0];

    for (int c = tid; c < cols; c += bdim) {
        float g = gr[c];
        float silu = g / (1.0f + expf_hw(-g));
        orow[c] = (xr[c] * inv * weight[c]) * silu;
    }
}
""",
            "harness_cpp": """#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>
#include "kernel.hip"

__global__ void ref_rmsnorm_silu_1lane(
    const float* x, const float* w, const float* g, float* out, int rows, int cols, float eps)
{
    int r = blockIdx.x;
    if (r >= rows || threadIdx.x != 0) return;
    const float* xr = x + (size_t)r * cols;
    const float* gr = g + (size_t)r * cols;
    float* orow = out + (size_t)r * cols;
    float sq = 0.0f;
    for (int c = 0; c < cols; ++c) sq += xr[c] * xr[c];
    float inv = rsqrtf(sq / (float)cols + eps);
    for (int c = 0; c < cols; ++c) {
        float gv = gr[c];
        orow[c] = (xr[c] * inv * w[c]) * (gv / (1.0f + expf(-gv)));
    }
}

int main() {
    const int R = 256, C = 4096;
    const float eps = 1e-6f;
    std::vector<float> hx(R * C), hw(C), hg(R * C), href(R * C), hopt(R * C);
    for (int i = 0; i < R * C; ++i) {
        hx[i] = ((i % 97) - 48) * 0.03f;
        hg[i] = ((i % 53) - 26) * 0.07f;
    }
    for (int c = 0; c < C; ++c) hw[c] = 0.5f + (c % 17) * 0.05f;

    float *dx, *dw, *dg, *dref, *dopt;
    (void)hipMalloc(&dx, R * C * 4);
    (void)hipMalloc(&dw, C * 4);
    (void)hipMalloc(&dg, R * C * 4);
    (void)hipMalloc(&dref, R * C * 4);
    (void)hipMalloc(&dopt, R * C * 4);
    (void)hipMemcpy(dx, hx.data(), R * C * 4, hipMemcpyHostToDevice);
    (void)hipMemcpy(dw, hw.data(), C * 4, hipMemcpyHostToDevice);
    (void)hipMemcpy(dg, hg.data(), R * C * 4, hipMemcpyHostToDevice);

    ref_rmsnorm_silu_1lane<<<R, 32>>>(dx, dw, dg, dref, R, C, eps);
    fused_rmsnorm_silu_f32<<<R, 256>>>(dx, dw, dg, dopt, R, C, eps);
    (void)hipDeviceSynchronize();

    (void)hipMemcpy(href.data(), dref, R * C * 4, hipMemcpyDeviceToHost);
    (void)hipMemcpy(hopt.data(), dopt, R * C * 4, hipMemcpyDeviceToHost);
    double num = 0.0, den = 0.0;
    for (int i = 0; i < R * C; ++i) {
        double d = (double)hopt[i] - (double)href[i];
        num += d * d;
        den += (double)href[i] * (double)href[i];
    }
    double rel_l2 = std::sqrt(num / (den + 1e-30));

    hipEvent_t e0, e1;
    (void)hipEventCreate(&e0);
    (void)hipEventCreate(&e1);
    const int ITERS = 40;
    for (int w = 0; w < 8; ++w) ref_rmsnorm_silu_1lane<<<R, 32>>>(dx, dw, dg, dref, R, C, eps);
    (void)hipDeviceSynchronize();
    (void)hipEventRecord(e0);
    for (int it = 0; it < ITERS; ++it) ref_rmsnorm_silu_1lane<<<R, 32>>>(dx, dw, dg, dref, R, C, eps);
    (void)hipEventRecord(e1);
    (void)hipEventSynchronize(e1);
    float ref_ms = 0.0f;
    (void)hipEventElapsedTime(&ref_ms, e0, e1);

    (void)hipEventRecord(e0);
    for (int it = 0; it < ITERS; ++it) fused_rmsnorm_silu_f32<<<R, 256>>>(dx, dw, dg, dopt, R, C, eps);
    (void)hipEventRecord(e1);
    (void)hipEventSynchronize(e1);
    float opt_ms = 0.0f;
    (void)hipEventElapsedTime(&opt_ms, e0, e1);

    printf("REL_L2=%.6e REF_US=%.2f OPT_US=%.2f SPEEDUP=%.3f\\n",
           rel_l2, ref_ms * 1000.0f / ITERS, opt_ms * 1000.0f / ITERS, ref_ms / fmaxf(opt_ms, 1e-6f));
    return 0;
}
""",
        }
    )

    # HIP02: Bank-Conflict-Free XOR-Swizzled 32x32 Transpose + Residual Add
    cases.append(
        {
            "id": "HIP02_xor_swizzle_transpose",
            "symbol": "transpose_add_swizzled_f32",
            "max_rel_l2": "1e-6",
            "min_speedup": "5.0",
            "require_isa": [],
            "naive_hip": """#include <hip/hip_runtime.h>

extern "C" __global__ void transpose_add_swizzled_f32(
    const float* __restrict__ src,
    const float* __restrict__ residual,
    float* __restrict__ dst,
    int N)
{
    if (threadIdx.x != 0 || threadIdx.y != 0) return;
    int bx = blockIdx.x * 32;
    int by = blockIdx.y * 32;
    for (int r = 0; r < 32; ++r)
        for (int c = 0; c < 32; ++c)
            if (by + r < N && bx + c < N)
                dst[(bx + c) * N + (by + r)] = src[(by + r) * N + (bx + c)] + residual[(bx + c) * N + (by + r)];
}
""",
            "optimized_hip": """#include <hip/hip_runtime.h>

extern "C" __global__ void transpose_add_swizzled_f32(
    const float* __restrict__ src,
    const float* __restrict__ residual,
    float* __restrict__ dst,
    int N)
{
    __shared__ float tile[32][32];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x * 32;
    int by = blockIdx.y * 32;

    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        int r = ty + j;
        int gr = by + r;
        int gc = bx + tx;
        float v = (gr < N && gc < N) ? src[gr * N + gc] : 0.0f;
        tile[r][tx ^ r] = v;
    }
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        int r = ty + j;
        int out_r = bx + r;
        int out_c = by + tx;
        if (out_r < N && out_c < N) {
            float t = tile[tx][r ^ tx];
            dst[out_r * N + out_c] = t + residual[out_r * N + out_c];
        }
    }
}
""",
            "harness_cpp": """#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>
#include "kernel.hip"

__global__ void ref_transpose_1lane(const float* src, const float* res, float* dst, int N) {
    if (threadIdx.x != 0 || threadIdx.y != 0) return;
    int bx = blockIdx.x * 32, by = blockIdx.y * 32;
    for (int r = 0; r < 32; ++r)
        for (int c = 0; c < 32; ++c)
            if (by + r < N && bx + c < N)
                dst[(bx + c) * N + (by + r)] = src[(by + r) * N + (bx + c)] + res[(bx + c) * N + (by + r)];
}

int main() {
    const int N = 1024;
    std::vector<float> hsrc(N * N), hres(N * N), href(N * N), hopt(N * N);
    for (int i = 0; i < N * N; ++i) {
        hsrc[i] = ((i % 113) - 56) * 0.02f;
        hres[i] = ((i % 71) - 35) * 0.01f;
    }
    float *dsrc, *dres, *dref, *dopt;
    size_t bytes = (size_t)N * N * 4;
    (void)hipMalloc(&dsrc, bytes);
    (void)hipMalloc(&dres, bytes);
    (void)hipMalloc(&dref, bytes);
    (void)hipMalloc(&dopt, bytes);
    (void)hipMemcpy(dsrc, hsrc.data(), bytes, hipMemcpyHostToDevice);
    (void)hipMemcpy(dres, hres.data(), bytes, hipMemcpyHostToDevice);

    dim3 grid((N + 31) / 32, (N + 31) / 32);
    dim3 blk(32, 8);
    ref_transpose_1lane<<<grid, blk>>>(dsrc, dres, dref, N);
    transpose_add_swizzled_f32<<<grid, blk>>>(dsrc, dres, dopt, N);
    (void)hipDeviceSynchronize();

    (void)hipMemcpy(href.data(), dref, bytes, hipMemcpyDeviceToHost);
    (void)hipMemcpy(hopt.data(), dopt, bytes, hipMemcpyDeviceToHost);
    double num = 0.0, den = 0.0;
    for (int i = 0; i < N * N; ++i) {
        double d = (double)hopt[i] - (double)href[i];
        num += d * d;
        den += (double)href[i] * (double)href[i];
    }
    double rel_l2 = std::sqrt(num / (den + 1e-30));

    hipEvent_t e0, e1;
    (void)hipEventCreate(&e0);
    (void)hipEventCreate(&e1);
    const int ITERS = 30;
    for (int w = 0; w < 8; ++w) ref_transpose_1lane<<<grid, blk>>>(dsrc, dres, dref, N);
    (void)hipDeviceSynchronize();
    (void)hipEventRecord(e0);
    for (int it = 0; it < ITERS; ++it) ref_transpose_1lane<<<grid, blk>>>(dsrc, dres, dref, N);
    (void)hipEventRecord(e1);
    (void)hipEventSynchronize(e1);
    float ref_ms = 0.0f;
    (void)hipEventElapsedTime(&ref_ms, e0, e1);

    (void)hipEventRecord(e0);
    for (int it = 0; it < ITERS; ++it) transpose_add_swizzled_f32<<<grid, blk>>>(dsrc, dres, dopt, N);
    (void)hipEventRecord(e1);
    (void)hipEventSynchronize(e1);
    float opt_ms = 0.0f;
    (void)hipEventElapsedTime(&opt_ms, e0, e1);

    printf("REL_L2=%.6e REF_US=%.2f OPT_US=%.2f SPEEDUP=%.3f\\n",
           rel_l2, ref_ms * 1000.0f / ITERS, opt_ms * 1000.0f / ITERS, ref_ms / fmaxf(opt_ms, 1e-6f));
    return 0;
}
""",
        }
    )

    # HIP03: GGUF Q8_0 GEMV Wave32
    cases.append(
        {
            "id": "HIP03_q8_0_gemv_wave32",
            "symbol": "gemv_q8_0_f32",
            "max_rel_l2": "1e-5",
            "min_speedup": "3.0",
            "require_isa": [],
            "naive_hip": """#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

struct BlockQ8_0 {
    __half d;
    int8_t qs[32];
};

extern "C" __global__ void gemv_q8_0_f32(
    const BlockQ8_0* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M,
    int n_blocks_per_row)
{
    int row = blockIdx.x;
    if (row >= M || threadIdx.x != 0) return;
    const BlockQ8_0* wrow = W + (size_t)row * n_blocks_per_row;
    float acc = 0.0f;
    for (int b = 0; b < n_blocks_per_row; ++b) {
        float d = __half2float(wrow[b].d);
        float s = 0.0f;
        for (int j = 0; j < 32; ++j) s += (float)wrow[b].qs[j] * x[b * 32 + j];
        acc += d * s;
    }
    y[row] = acc;
}
""",
            "optimized_hip": """#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

struct BlockQ8_0 {
    __half d;
    int8_t qs[32];
};

extern "C" __global__ void gemv_q8_0_f32(
    const BlockQ8_0* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M,
    int n_blocks_per_row)
{
    int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const BlockQ8_0* wrow = W + (size_t)row * n_blocks_per_row;

    float acc = 0.0f;
    for (int b = tid; b < n_blocks_per_row; b += blockDim.x) {
        float d = __half2float(wrow[b].d);
        const int8_t* qs = wrow[b].qs;
        const float* xb = x + b * 32;
        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; j += 4) {
            s += (float)qs[j + 0] * xb[j + 0]
               + (float)qs[j + 1] * xb[j + 1]
               + (float)qs[j + 2] * xb[j + 2]
               + (float)qs[j + 3] * xb[j + 3];
        }
        acc += d * s;
    }

    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor(acc, off, 32);
    }
    __shared__ float sh_w[4];
    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) sh_w[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 4) ? sh_w[lane] : 0.0f;
        v += __shfl_xor(v, 2, 32);
        v += __shfl_xor(v, 1, 32);
        if (lane == 0) y[row] = v;
    }
}
""",
            "harness_cpp": """#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "kernel.hip"

__global__ void ref_gemv_q8_0_1lane(const BlockQ8_0* W, const float* x, float* y, int M, int nb) {
    int row = blockIdx.x;
    if (row >= M || threadIdx.x != 0) return;
    const BlockQ8_0* wr = W + (size_t)row * nb;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        float d = __half2float(wr[b].d);
        float s = 0.0f;
        for (int j = 0; j < 32; ++j) s += (float)wr[b].qs[j] * x[b * 32 + j];
        acc += d * s;
    }
    y[row] = acc;
}

int main() {
    const int M = 1024, K = 4096, NB = K / 32;
    std::vector<BlockQ8_0> hW(M * NB);
    std::vector<float> hx(K), href(M), hopt(M);
    for (int i = 0; i < K; ++i) hx[i] = ((i % 61) - 30) * 0.04f;
    for (int i = 0; i < M * NB; ++i) {
        hW[i].d = __float2half(0.02f + (i % 11) * 0.003f);
        for (int j = 0; j < 32; ++j) hW[i].qs[j] = (int8_t)(((i * 7 + j * 13) % 127) - 63);
    }

    BlockQ8_0* dW;
    float *dx, *dref, *dopt;
    (void)hipMalloc(&dW, hW.size() * sizeof(BlockQ8_0));
    (void)hipMalloc(&dx, K * 4);
    (void)hipMalloc(&dref, M * 4);
    (void)hipMalloc(&dopt, M * 4);
    (void)hipMemcpy(dW, hW.data(), hW.size() * sizeof(BlockQ8_0), hipMemcpyHostToDevice);
    (void)hipMemcpy(dx, hx.data(), K * 4, hipMemcpyHostToDevice);

    ref_gemv_q8_0_1lane<<<M, 32>>>(dW, dx, dref, M, NB);
    gemv_q8_0_f32<<<M, 128>>>(dW, dx, dopt, M, NB);
    (void)hipDeviceSynchronize();

    (void)hipMemcpy(href.data(), dref, M * 4, hipMemcpyDeviceToHost);
    (void)hipMemcpy(hopt.data(), dopt, M * 4, hipMemcpyDeviceToHost);
    double num = 0.0, den = 0.0;
    for (int i = 0; i < M; ++i) {
        double d = (double)hopt[i] - (double)href[i];
        num += d * d;
        den += (double)href[i] * (double)href[i];
    }
    double rel_l2 = std::sqrt(num / (den + 1e-30));

    hipEvent_t e0, e1;
    (void)hipEventCreate(&e0);
    (void)hipEventCreate(&e1);
    const int ITERS = 50;
    for (int w = 0; w < 8; ++w) ref_gemv_q8_0_1lane<<<M, 32>>>(dW, dx, dref, M, NB);
    (void)hipDeviceSynchronize();
    (void)hipEventRecord(e0);
    for (int it = 0; it < ITERS; ++it) ref_gemv_q8_0_1lane<<<M, 32>>>(dW, dx, dref, M, NB);
    (void)hipEventRecord(e1);
    (void)hipEventSynchronize(e1);
    float ref_ms = 0.0f;
    (void)hipEventElapsedTime(&ref_ms, e0, e1);

    (void)hipEventRecord(e0);
    for (int it = 0; it < ITERS; ++it) gemv_q8_0_f32<<<M, 128>>>(dW, dx, dopt, M, NB);
    (void)hipEventRecord(e1);
    (void)hipEventSynchronize(e1);
    float opt_ms = 0.0f;
    (void)hipEventElapsedTime(&opt_ms, e0, e1);

    printf("REL_L2=%.6e REF_US=%.2f OPT_US=%.2f SPEEDUP=%.3f\\n",
           rel_l2, ref_ms * 1000.0f / ITERS, opt_ms * 1000.0f / ITERS, ref_ms / fmaxf(opt_ms, 1e-6f));
    return 0;
}
""",
        }
    )

    # HIP04: SWDEV-532959-safe FP8 E4M3 Dot Product
    cases.append(
        {
            "id": "HIP04_fp8_e4m3_dot",
            "symbol": "dot_fp8_e4m3_rows_f32",
            "max_rel_l2": "1e-5",
            "min_speedup": "5.0",
            "require_isa": [],
            "naive_hip": """#include <hip/hip_runtime.h>
#include <cstdint>

__device__ inline float fp8_e4m3_lane_to_f32(uint32_t packed, int sel) {
#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
    switch (sel) {
        case 0: return __builtin_amdgcn_cvt_f32_fp8(packed, 0);
        case 1: return __builtin_amdgcn_cvt_f32_fp8(packed, 1);
        case 2: return __builtin_amdgcn_cvt_f32_fp8(packed, 2);
        default: return __builtin_amdgcn_cvt_f32_fp8(packed, 3);
    }
#else
    (void)packed; (void)sel;
    return 0.0f;
#endif
}

extern "C" __global__ void dot_fp8_e4m3_rows_f32(
    const uint8_t* __restrict__ k_fp8,
    const float* __restrict__ k_scale,
    const float* __restrict__ q,
    float* __restrict__ scores,
    int n_rows,
    int dim)
{
    int r = blockIdx.x;
    if (r >= n_rows || threadIdx.x != 0) return;
    const uint8_t* kr = k_fp8 + (size_t)r * dim;
    float acc = 0.0f;
    for (int d = 0; d < dim; ++d) acc += fp8_e4m3_lane_to_f32((uint32_t)kr[d], 0) * q[d];
    scores[r] = acc * k_scale[r];
}
""",
            "optimized_hip": """#include <hip/hip_runtime.h>
#include <cstdint>

__device__ __forceinline__ void fp8x4_to_f32(uint32_t pk, float& a, float& b, float& c, float& d) {
#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
    a = __builtin_amdgcn_cvt_f32_fp8(pk, 0);
    b = __builtin_amdgcn_cvt_f32_fp8(pk, 1);
    c = __builtin_amdgcn_cvt_f32_fp8(pk, 2);
    d = __builtin_amdgcn_cvt_f32_fp8(pk, 3);
#else
    (void)pk;
    a = b = c = d = 0.0f;
#endif
}

extern "C" __global__ void dot_fp8_e4m3_rows_f32(
    const uint8_t* __restrict__ k_fp8,
    const float* __restrict__ k_scale,
    const float* __restrict__ q,
    float* __restrict__ scores,
    int n_rows,
    int dim)
{
    int r = blockIdx.x;
    if (r >= n_rows) return;
    const int tid = threadIdx.x;
    const uint32_t* kr4 = reinterpret_cast<const uint32_t*>(k_fp8 + (size_t)r * dim);
    const float4* q4 = reinterpret_cast<const float4*>(q);
    int n4 = dim >> 2;

    float acc = 0.0f;
    for (int i = tid; i < n4; i += blockDim.x) {
        uint32_t pk = kr4[i];
        float4 qv = q4[i];
        float f0, f1, f2, f3;
        fp8x4_to_f32(pk, f0, f1, f2, f3);
        acc += f0 * qv.x + f1 * qv.y + f2 * qv.z + f3 * qv.w;
    }

    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor(acc, off, 32);
    }
    __shared__ float sh_w[4];
    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) sh_w[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (int)(blockDim.x >> 5)) ? sh_w[lane] : 0.0f;
        v += __shfl_xor(v, 2, 32);
        v += __shfl_xor(v, 1, 32);
        if (lane == 0) scores[r] = v * k_scale[r];
    }
}
""",
            "harness_cpp": """#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "kernel.hip"

__global__ void ref_fp8_1lane(const uint8_t* kf, const float* ks, const float* q, float* out, int nr, int dim) {
    int r = blockIdx.x;
    if (r >= nr || threadIdx.x != 0) return;
    const uint8_t* kr = kf + (size_t)r * dim;
    float acc = 0.0f;
    for (int d = 0; d < dim; ++d) {
        float v = 0.0f;
#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
        v = __builtin_amdgcn_cvt_f32_fp8((uint32_t)kr[d], 0);
#endif
        acc += v * q[d];
    }
    out[r] = acc * ks[r];
}

int main() {
    const int NR = 1024, D = 4096;
    std::vector<uint8_t> hkf(NR * D);
    std::vector<float> hks(NR), hq(D), href(NR), hopt(NR);
    for (int i = 0; i < NR * D; ++i) {
        uint8_t sign = (i & 1) ? 0x80 : 0x00;
        uint8_t exp_m = (uint8_t)(((i % 10) + 2) << 3) | (uint8_t)(i % 7);
        hkf[i] = sign | exp_m;
    }
    for (int r = 0; r < NR; ++r) hks[r] = 0.01f + (r % 19) * 0.002f;
    for (int d = 0; d < D; ++d) hq[d] = ((d % 41) - 20) * 0.05f;

    uint8_t* dkf;
    float *dks, *dq, *dref, *dopt;
    (void)hipMalloc(&dkf, NR * D);
    (void)hipMalloc(&dks, NR * 4);
    (void)hipMalloc(&dq, D * 4);
    (void)hipMalloc(&dref, NR * 4);
    (void)hipMalloc(&dopt, NR * 4);
    (void)hipMemcpy(dkf, hkf.data(), NR * D, hipMemcpyHostToDevice);
    (void)hipMemcpy(dks, hks.data(), NR * 4, hipMemcpyHostToDevice);
    (void)hipMemcpy(dq, hq.data(), D * 4, hipMemcpyHostToDevice);

    ref_fp8_1lane<<<NR, 32>>>(dkf, dks, dq, dref, NR, D);
    dot_fp8_e4m3_rows_f32<<<NR, 128>>>(dkf, dks, dq, dopt, NR, D);
    (void)hipDeviceSynchronize();

    (void)hipMemcpy(href.data(), dref, NR * 4, hipMemcpyDeviceToHost);
    (void)hipMemcpy(hopt.data(), dopt, NR * 4, hipMemcpyDeviceToHost);
    double num = 0.0, den = 0.0;
    for (int i = 0; i < NR; ++i) {
        double d = (double)hopt[i] - (double)href[i];
        num += d * d;
        den += (double)href[i] * (double)href[i];
    }
    double rel_l2 = std::sqrt(num / (den + 1e-30));

    hipEvent_t e0, e1;
    (void)hipEventCreate(&e0);
    (void)hipEventCreate(&e1);
    const int ITERS = 50;
    for (int w = 0; w < 8; ++w) ref_fp8_1lane<<<NR, 32>>>(dkf, dks, dq, dref, NR, D);
    (void)hipDeviceSynchronize();
    (void)hipEventRecord(e0);
    for (int it = 0; it < ITERS; ++it) ref_fp8_1lane<<<NR, 32>>>(dkf, dks, dq, dref, NR, D);
    (void)hipEventRecord(e1);
    (void)hipEventSynchronize(e1);
    float ref_ms = 0.0f;
    (void)hipEventElapsedTime(&ref_ms, e0, e1);

    (void)hipEventRecord(e0);
    for (int it = 0; it < ITERS; ++it) dot_fp8_e4m3_rows_f32<<<NR, 128>>>(dkf, dks, dq, dopt, NR, D);
    (void)hipEventRecord(e1);
    (void)hipEventSynchronize(e1);
    float opt_ms = 0.0f;
    (void)hipEventElapsedTime(&opt_ms, e0, e1);

    printf("REL_L2=%.6e REF_US=%.2f OPT_US=%.2f SPEEDUP=%.3f\\n",
           rel_l2, ref_ms * 1000.0f / ITERS, opt_ms * 1000.0f / ITERS, ref_ms / fmaxf(opt_ms, 1e-6f));
    return 0;
}
""",
        }
    )

    # HIP05: Wave32 Online Row-Softmax
    cases.append(
        {
            "id": "HIP05_online_softmax_wave32",
            "symbol": "softmax_rows_f32",
            "max_rel_l2": "1e-5",
            "min_speedup": "3.0",
            "require_isa": [],
            "naive_hip": """#include <hip/hip_runtime.h>
#include <cmath>

extern "C" __global__ void softmax_rows_f32(
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols)
{
    int r = blockIdx.x;
    if (r >= rows || threadIdx.x != 0) return;
    const float* xr = x + (size_t)r * cols;
    float* yr = y + (size_t)r * cols;
    float mx = -1e30f;
    for (int c = 0; c < cols; ++c) if (xr[c] > mx) mx = xr[c];
    float s = 0.0f;
    for (int c = 0; c < cols; ++c) s += expf(xr[c] - mx);
    float inv = 1.0f / s;
    for (int c = 0; c < cols; ++c) yr[c] = expf(xr[c] - mx) * inv;
}
""",
            "optimized_hip": """#include <hip/hip_runtime.h>
#include <cmath>

__device__ __forceinline__ float expf_hw(float x) {
    return __builtin_amdgcn_exp2f(x * 1.4426950408889634f);
}

extern "C" __global__ void softmax_rows_f32(
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t)r * cols;
    float* yr = y + (size_t)r * cols;

    float local_m = -1e30f;
    float local_s = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
        float v = xr[c];
        if (v > local_m) {
            local_s = local_s * expf_hw(local_m - v) + 1.0f;
            local_m = v;
        } else {
            local_s += expf_hw(v - local_m);
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor(local_m, off, 32);
        float os = __shfl_xor(local_s, off, 32);
        float nm = fmaxf(local_m, om);
        local_s = local_s * expf_hw(local_m - nm) + os * expf_hw(om - nm);
        local_m = nm;
    }

    __shared__ float sh_m[8];
    __shared__ float sh_s[8];
    int lane = tid & 31;
    int wid = tid >> 5;
    int n_warps = (int)(blockDim.x >> 5);
    if (lane == 0) {
        sh_m[wid] = local_m;
        sh_s[wid] = local_s;
    }
    __syncthreads();

    if (wid == 0) {
        float wm = (lane < n_warps) ? sh_m[lane] : -1e30f;
        float ws = (lane < n_warps) ? sh_s[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            float om = __shfl_xor(wm, off, 32);
            float os = __shfl_xor(ws, off, 32);
            float nm = fmaxf(wm, om);
            ws = ws * expf_hw(wm - nm) + os * expf_hw(om - nm);
            wm = nm;
        }
        if (lane == 0) {
            sh_m[0] = wm;
            sh_s[0] = 1.0f / ws;
        }
    }
    __syncthreads();

    float gm = sh_m[0];
    float ginv = sh_s[0];
    for (int c = tid; c < cols; c += blockDim.x) {
        yr[c] = expf_hw(xr[c] - gm) * ginv;
    }
}
""",
            "harness_cpp": """#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>
#include "kernel.hip"

__global__ void ref_softmax_1lane(const float* x, float* y, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows || threadIdx.x != 0) return;
    const float* xr = x + (size_t)r * cols;
    float* yr = y + (size_t)r * cols;
    float mx = -1e30f;
    for (int c = 0; c < cols; ++c) if (xr[c] > mx) mx = xr[c];
    float s = 0.0f;
    for (int c = 0; c < cols; ++c) s += expf(xr[c] - mx);
    float inv = 1.0f / s;
    for (int c = 0; c < cols; ++c) yr[c] = expf(xr[c] - mx) * inv;
}

int main() {
    const int R = 512, C = 2048;
    std::vector<float> hx(R * C), href(R * C), hopt(R * C);
    for (int i = 0; i < R * C; ++i) hx[i] = ((i % 89) - 44) * 0.12f;

    float *dx, *dref, *dopt;
    size_t bytes = (size_t)R * C * 4;
    (void)hipMalloc(&dx, bytes);
    (void)hipMalloc(&dref, bytes);
    (void)hipMalloc(&dopt, bytes);
    (void)hipMemcpy(dx, hx.data(), bytes, hipMemcpyHostToDevice);

    ref_softmax_1lane<<<R, 32>>>(dx, dref, R, C);
    softmax_rows_f32<<<R, 256>>>(dx, dopt, R, C);
    (void)hipDeviceSynchronize();

    (void)hipMemcpy(href.data(), dref, bytes, hipMemcpyDeviceToHost);
    (void)hipMemcpy(hopt.data(), dopt, bytes, hipMemcpyDeviceToHost);
    double num = 0.0, den = 0.0;
    for (int i = 0; i < R * C; ++i) {
        double d = (double)hopt[i] - (double)href[i];
        num += d * d;
        den += (double)href[i] * (double)href[i];
    }
    double rel_l2 = std::sqrt(num / (den + 1e-30));

    hipEvent_t e0, e1;
    (void)hipEventCreate(&e0);
    (void)hipEventCreate(&e1);
    const int ITERS = 40;
    for (int w = 0; w < 8; ++w) ref_softmax_1lane<<<R, 32>>>(dx, dref, R, C);
    (void)hipDeviceSynchronize();
    (void)hipEventRecord(e0);
    for (int it = 0; it < ITERS; ++it) ref_softmax_1lane<<<R, 32>>>(dx, dref, R, C);
    (void)hipEventRecord(e1);
    (void)hipEventSynchronize(e1);
    float ref_ms = 0.0f;
    (void)hipEventElapsedTime(&ref_ms, e0, e1);

    (void)hipEventRecord(e0);
    for (int it = 0; it < ITERS; ++it) softmax_rows_f32<<<R, 256>>>(dx, dopt, R, C);
    (void)hipEventRecord(e1);
    (void)hipEventSynchronize(e1);
    float opt_ms = 0.0f;
    (void)hipEventElapsedTime(&opt_ms, e0, e1);

    printf("REL_L2=%.6e REF_US=%.2f OPT_US=%.2f SPEEDUP=%.3f\\n",
           rel_l2, ref_ms * 1000.0f / ITERS, opt_ms * 1000.0f / ITERS, ref_ms / fmaxf(opt_ms, 1e-6f));
    return 0;
}
""",
        }
    )

    # HIP06: RDNA4 Wave32 FP16 WMMA v2 (16x16x16)
    cases.append(
        {
            "id": "HIP06_wmma_f16_16x16x16_w32",
            "symbol": "batched_gemm_16x16_f16_wmma",
            "max_rel_l2": "1e-3",
            "min_speedup": "2.0",
            "require_isa": ["v_wmma_f32_16x16x16_f16"],
            "naive_hip": """#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

extern "C" __global__ void batched_gemm_16x16_f16_wmma(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    float* __restrict__ C,
    int batch,
    int K)
{
    int b = blockIdx.x;
    int lane = threadIdx.x;
    if (b >= batch || lane >= 32) return;
    const __half* Ab = A + (size_t)b * 16 * K;
    const __half* Bb = B + (size_t)b * 16 * K;
    float* Cb = C + (size_t)b * 256;

    for (int idx = lane; idx < 256; idx += 32) {
        int r = idx / 16;
        int c = idx % 16;
        float s = 0.0f;
        for (int k = 0; k < K; ++k) s += __half2float(Ab[r * K + k]) * __half2float(Bb[c * K + k]);
        Cb[r * 16 + c] = s;
    }
}
""",
            "optimized_hip": """#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

typedef _Float16 fp16x8_t __attribute__((ext_vector_type(8)));
typedef float fp32x8_t __attribute__((ext_vector_type(8)));

extern "C" __global__ void batched_gemm_16x16_f16_wmma(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    float* __restrict__ C,
    int batch,
    int K)
{
    int b = blockIdx.x;
    int lane = threadIdx.x;
    if (b >= batch || lane >= 32) return;
#if defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
    const _Float16* Ab = reinterpret_cast<const _Float16*>(A + (size_t)b * 16 * K);
    const _Float16* Bb = reinterpret_cast<const _Float16*>(B + (size_t)b * 16 * K);
    float* Cb = C + (size_t)b * 256;

    int rc = lane & 15;
    int half_grp = lane >> 4;

    fp32x8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int k0 = 0; k0 < K; k0 += 16) {
        int k_base = k0 + half_grp * 8;
        fp16x8_t a_frag = *reinterpret_cast<const fp16x8_t*>(Ab + rc * K + k_base);
        fp16x8_t b_frag = *reinterpret_cast<const fp16x8_t*>(Bb + rc * K + k_base);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag, b_frag, acc);
    }

    int out_col = rc;
    int out_row_base = half_grp * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        Cb[(out_row_base + j) * 16 + out_col] = acc[j];
    }
#else
    (void)A; (void)B; (void)C; (void)K;
#endif
}
""",
            "harness_cpp": """#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdio>
#include <vector>
#include "kernel.hip"

__global__ void ref_batched_gemm_simt(const __half* A, const __half* B, float* C, int batch, int K) {
    int b = blockIdx.x, lane = threadIdx.x;
    if (b >= batch || lane >= 32) return;
    const __half* Ab = A + (size_t)b * 16 * K;
    const __half* Bb = B + (size_t)b * 16 * K;
    float* Cb = C + (size_t)b * 256;
    for (int idx = lane; idx < 256; idx += 32) {
        int r = idx / 16, c = idx % 16;
        float s = 0.0f;
        for (int k = 0; k < K; ++k) s += __half2float(Ab[r * K + k]) * __half2float(Bb[c * K + k]);
        Cb[r * 16 + c] = s;
    }
}

int main() {
    const int B = 128, K = 1024;
    std::vector<__half> hA(B * 16 * K), hB(B * 16 * K);
    std::vector<float> href(B * 256), hopt(B * 256);
    for (size_t i = 0; i < hA.size(); ++i) {
        hA[i] = __float2half(((int)(i % 31) - 15) * 0.03f);
        hB[i] = __float2half(((int)((i * 3) % 29) - 14) * 0.03f);
    }

    __half *dA, *dB;
    float *dref, *dopt;
    (void)hipMalloc(&dA, hA.size() * 2);
    (void)hipMalloc(&dB, hB.size() * 2);
    (void)hipMalloc(&dref, href.size() * 4);
    (void)hipMalloc(&dopt, hopt.size() * 4);
    (void)hipMemcpy(dA, hA.data(), hA.size() * 2, hipMemcpyHostToDevice);
    (void)hipMemcpy(dB, hB.data(), hB.size() * 2, hipMemcpyHostToDevice);

    ref_batched_gemm_simt<<<B, 32>>>(dA, dB, dref, B, K);
    batched_gemm_16x16_f16_wmma<<<B, 32>>>(dA, dB, dopt, B, K);
    (void)hipDeviceSynchronize();

    (void)hipMemcpy(href.data(), dref, href.size() * 4, hipMemcpyDeviceToHost);
    (void)hipMemcpy(hopt.data(), dopt, hopt.size() * 4, hipMemcpyDeviceToHost);
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < href.size(); ++i) {
        double d = (double)hopt[i] - (double)href[i];
        num += d * d;
        den += (double)href[i] * (double)href[i];
    }
    double rel_l2 = std::sqrt(num / (den + 1e-30));

    hipEvent_t e0, e1;
    (void)hipEventCreate(&e0);
    (void)hipEventCreate(&e1);
    const int ITERS = 50;
    for (int w = 0; w < 8; ++w) ref_batched_gemm_simt<<<B, 32>>>(dA, dB, dref, B, K);
    (void)hipDeviceSynchronize();
    (void)hipEventRecord(e0);
    for (int it = 0; it < ITERS; ++it) ref_batched_gemm_simt<<<B, 32>>>(dA, dB, dref, B, K);
    (void)hipEventRecord(e1);
    (void)hipEventSynchronize(e1);
    float ref_ms = 0.0f;
    (void)hipEventElapsedTime(&ref_ms, e0, e1);

    (void)hipEventRecord(e0);
    for (int it = 0; it < ITERS; ++it) batched_gemm_16x16_f16_wmma<<<B, 32>>>(dA, dB, dopt, B, K);
    (void)hipEventRecord(e1);
    (void)hipEventSynchronize(e1);
    float opt_ms = 0.0f;
    (void)hipEventElapsedTime(&opt_ms, e0, e1);

    printf("REL_L2=%.6e REF_US=%.2f OPT_US=%.2f SPEEDUP=%.3f\\n",
           rel_l2, ref_ms * 1000.0f / ITERS, opt_ms * 1000.0f / ITERS, ref_ms / fmaxf(opt_ms, 1e-6f));
    return 0;
}
""",
        }
    )

    return cases


def run_verifier(case_dir: Path, case: dict[str, Any], compile_only: bool) -> subprocess.CompletedProcess[str]:
    cmd = [
        sys.executable,
        str(VERIFY_SCRIPT),
        "--kernel",
        "kernel.hip",
        "--harness",
        "harness.cpp",
        "--require-symbol",
        case["symbol"],
        "--max-lds",
        "16384",
        "--max-rel-l2",
        case["max_rel_l2"],
        "--min-speedup",
        case["min_speedup"],
    ]
    for isa in case["require_isa"]:
        cmd.extend(["--require-isa", isa])
    if compile_only:
        cmd.append("--skip-gpu")
    return subprocess.run(cmd, cwd=case_dir, capture_output=True, text=True, timeout=60, check=False)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run 6-kernel RDNA4 gfx1201 self-test or dump templates.")
    ap.add_argument("--compile-only", action="store_true", help="Verify HSACO ELF metadata and ISA only (skip live GPU benchmark)")
    ap.add_argument("--dump-dir", type=Path, default=None, help="Optional directory to materialize HIP01..HIP06 templates")
    args = ap.parse_args()

    cases = build_reference_benchmarks()
    if args.dump_dir is not None:
        args.dump_dir.mkdir(parents=True, exist_ok=True)
        for c in cases:
            cdir = args.dump_dir / c["id"]
            cdir.mkdir(parents=True, exist_ok=True)
            (cdir / "naive.hip").write_text(c["naive_hip"], encoding="utf-8")
            (cdir / "optimized.hip").write_text(c["optimized_hip"], encoding="utf-8")
            (cdir / "harness.cpp").write_text(c["harness_cpp"], encoding="utf-8")
        print(f"Materialized {len(cases)} gfx1201 templates in {args.dump_dir}")

    passed = 0
    for c in cases:
        tmp = Path(tempfile.mkdtemp(prefix=f"gfx1201_{c['id']}_"))
        try:
            (tmp / "harness.cpp").write_text(c["harness_cpp"], encoding="utf-8")
            if not args.compile_only:
                (tmp / "kernel.hip").write_text(c["naive_hip"], encoding="utf-8")
                naive_res = run_verifier(tmp, c, compile_only=False)
                if naive_res.returncode == 0:
                    print(f"FAIL [{c['id']}]: naive baseline unexpectedly passed speedup/ISA gate!", file=sys.stderr)
                    return 1

            (tmp / "kernel.hip").write_text(c["optimized_hip"], encoding="utf-8")
            opt_res = run_verifier(tmp, c, compile_only=args.compile_only)
            if opt_res.returncode != 0:
                print(
                    f"FAIL [{c['id']}]: optimized reference failed:\n{(opt_res.stderr or opt_res.stdout).strip()}",
                    file=sys.stderr,
                )
                return 1

            print(f"[OK] {c['id']}: {opt_res.stdout.strip()}")
            passed += 1
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    print(f"ALL {passed}/{len(cases)} RDNA4 gfx1201 kernels verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
