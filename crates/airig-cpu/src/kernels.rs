use crate::pool::PinnedPool;
use airig_gguf::{
    QuantType, quant,
    tables::{
        IQ2S_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS, KVALUES_IQ4NL,
    },
};
use half::{bf16, f16};
use std::cell::RefCell;

#[derive(Debug, Clone, Copy)]
pub struct CpuCapabilities {
    pub avx512f: bool,
    pub avx512bw: bool,
    pub avx512vnni: bool,
    pub avx512vbmi: bool,
    pub fma: bool,
}

pub fn cpu_capabilities() -> CpuCapabilities {
    #[cfg(target_arch = "x86_64")]
    {
        CpuCapabilities {
            avx512f: std::is_x86_feature_detected!("avx512f"),
            avx512bw: std::is_x86_feature_detected!("avx512bw"),
            avx512vnni: std::is_x86_feature_detected!("avx512vnni"),
            avx512vbmi: std::is_x86_feature_detected!("avx512vbmi"),
            fma: std::is_x86_feature_detected!("fma"),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        CpuCapabilities {
            avx512f: false,
            avx512bw: false,
            avx512vnni: false,
            avx512vbmi: false,
            fma: false,
        }
    }
}

#[repr(C, align(32))]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ8F {
    pub d: f32,
    pub sum: i32,
    pub qs: [i8; 32],
}

const ZERO_Q8F: BlockQ8F = BlockQ8F {
    d: 0.0,
    sum: 0,
    qs: [0; 32],
};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_q8_f32_avx2(x: &[f32], out: &mut [BlockQ8F]) {
    use std::arch::x86_64::*;
    let sign_mask = _mm256_set1_ps(-0.0f32);
    let vmax = _mm256_set1_ps(127.0f32);
    let vmin = _mm256_set1_ps(-127.0f32);
    let i127 = _mm256_set1_epi32(127);
    let im127 = _mm256_set1_epi32(-127);

    for (dst, chunk) in out.iter_mut().zip(x.chunks_exact(32)) {
        let p = chunk.as_ptr();
        let v0 = unsafe { _mm256_loadu_ps(p) };
        let v1 = unsafe { _mm256_loadu_ps(p.add(8)) };
        let v2 = unsafe { _mm256_loadu_ps(p.add(16)) };
        let v3 = unsafe { _mm256_loadu_ps(p.add(24)) };

        let a0 = _mm256_andnot_ps(sign_mask, v0);
        let a1 = _mm256_andnot_ps(sign_mask, v1);
        let a2 = _mm256_andnot_ps(sign_mask, v2);
        let a3 = _mm256_andnot_ps(sign_mask, v3);
        let max_v = _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3));
        let max_128 = _mm_max_ps(
            _mm256_castps256_ps128(max_v),
            _mm256_extractf128_ps::<1>(max_v),
        );
        let max_64 = _mm_max_ps(max_128, _mm_movehl_ps(max_128, max_128));
        let amax = _mm_cvtss_f32(_mm_max_ss(max_64, _mm_shuffle_ps::<1>(max_64, max_64)));
        if amax == 0.0 {
            *dst = ZERO_Q8F;
            continue;
        }

        let d = amax / 127.0;
        let inv = _mm256_set1_ps(127.0 / amax);
        let q0 = _mm256_max_epi32(
            _mm256_min_epi32(_mm256_cvtps_epi32(_mm256_max_ps(_mm256_min_ps(_mm256_mul_ps(v0, inv), vmax), vmin)), i127),
            im127,
        );
        let q1 = _mm256_max_epi32(
            _mm256_min_epi32(_mm256_cvtps_epi32(_mm256_max_ps(_mm256_min_ps(_mm256_mul_ps(v1, inv), vmax), vmin)), i127),
            im127,
        );
        let q2 = _mm256_max_epi32(
            _mm256_min_epi32(_mm256_cvtps_epi32(_mm256_max_ps(_mm256_min_ps(_mm256_mul_ps(v2, inv), vmax), vmin)), i127),
            im127,
        );
        let q3 = _mm256_max_epi32(
            _mm256_min_epi32(_mm256_cvtps_epi32(_mm256_max_ps(_mm256_min_ps(_mm256_mul_ps(v3, inv), vmax), vmin)), i127),
            im127,
        );

        let sum_v = _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3));
        let sum128 = _mm_add_epi32(_mm256_castsi256_si128(sum_v), _mm256_extracti128_si256::<1>(sum_v));
        let sum64 = _mm_add_epi32(sum128, _mm_unpackhi_epi64(sum128, sum128));
        let sum = _mm_cvtsi128_si32(_mm_add_epi32(sum64, _mm_shuffle_epi32::<0x55>(sum64)));

        let p01 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(q0, q1));
        let p23 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(q2, q3));
        let qi8 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(p01, p23));
        dst.d = d;
        dst.sum = sum;
        unsafe { _mm256_storeu_si256(dst.qs.as_mut_ptr() as *mut __m256i, qi8) };
    }
}

/// Quantize activations `x` (`x.len() % 32 == 0`) directly into preallocated `out`.
pub fn quantize_q8_f32_into(x: &[f32], out: &mut [BlockQ8F]) {
    assert_eq!(x.len() % 32, 0);
    assert_eq!(out.len(), x.len() / 32);
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe { quantize_q8_f32_avx2(x, out) };
            return;
        }
    }
    for (dst, chunk) in out.iter_mut().zip(x.chunks_exact(32)) {
        let mut amax = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = amax / 127.0;
        let inv_d = if d > 0.0 { 127.0 / amax } else { 0.0 };
        let mut qs = [0i8; 32];
        let mut sum = 0i32;
        for (i, &v) in chunk.iter().enumerate() {
            let q = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
            qs[i] = q;
            sum += q as i32;
        }
        *dst = BlockQ8F { d, sum, qs };
    }
}

/// Quantize `nt` activation rows (`nt * n_embd`, `n_embd % 32 == 0`) into `out_q8`.
pub fn quantize_rows_q8(x_all: &[f32], nt: usize, n_embd: usize, out_q8: &mut Vec<BlockQ8F>) {
    assert_eq!(x_all.len(), nt * n_embd);
    assert_eq!(n_embd % 32, 0);
    let x_blocks = n_embd / 32;
    out_q8.resize(nt * x_blocks, ZERO_Q8F);
    for t in 0..nt {
        quantize_q8_f32_into(
            &x_all[t * n_embd..(t + 1) * n_embd],
            &mut out_q8[t * x_blocks..(t + 1) * x_blocks],
        );
    }
}

/// Quantize activations `x` (`x.len() % 32 == 0`) into 32-element symmetric `[-127, 127]` Q8F blocks.
pub fn quantize_q8_f32(x: &[f32]) -> Vec<BlockQ8F> {
    assert_eq!(x.len() % 32, 0);
    let mut out = vec![ZERO_Q8F; x.len() / 32];
    quantize_q8_f32_into(x, &mut out);
    out
}

/// Exact scalar reference dot product between quantized row `w_row` and `x`.
pub fn vec_dot_f32_ref(qt: QuantType, w_row: &[u8], x: &[f32]) -> f32 {
    let cols = x.len();
    debug_assert_eq!(w_row.len(), qt.row_bytes(cols));
    match qt {
        QuantType::F32 => {
            let mut acc = 0.0f32;
            for (c, &xv) in w_row.chunks_exact(4).zip(x.iter()) {
                acc += f32::from_le_bytes(c.try_into().unwrap()) * xv;
            }
            acc
        }
        QuantType::F16 => {
            let mut acc = 0.0f32;
            for (c, &xv) in w_row.chunks_exact(2).zip(x.iter()) {
                acc += f16::from_le_bytes([c[0], c[1]]).to_f32() * xv;
            }
            acc
        }
        QuantType::BF16 => {
            let mut acc = 0.0f32;
            for (c, &xv) in w_row.chunks_exact(2).zip(x.iter()) {
                acc += bf16::from_le_bytes([c[0], c[1]]).to_f32() * xv;
            }
            acc
        }
        _ => {
            let bs = qt.block_size();
            let ts = qt.type_size();
            let mut tmp = [0.0f32; 256];
            let mut acc = 0.0f32;
            for (blk, xblk) in w_row.chunks_exact(ts).zip(x.chunks_exact(bs)) {
                quant::dequantize_row(qt, blk, &mut tmp[..bs]);
                for i in 0..bs {
                    acc += tmp[i] * xblk[i];
                }
            }
            acc
        }
    }
}

/// Scalar Q8-activation quantized dot product reference (matching integer VNNI accumulation).
pub fn vec_dot_q8_ref(qt: QuantType, w_row: &[u8], act: &[BlockQ8F]) -> f32 {
    let cols = act.len() * 32;
    debug_assert_eq!(w_row.len(), qt.row_bytes(cols));
    match qt {
        QuantType::Q8_0 => {
            let mut sum = 0.0f32;
            for (blk, a) in w_row.chunks_exact(34).zip(act.iter()) {
                let d_w = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let mut isum = 0i32;
                for i in 0..32 {
                    isum += (blk[2 + i] as i8 as i32) * (a.qs[i] as i32);
                }
                sum += d_w * a.d * (isum as f32);
            }
            sum
        }
        QuantType::Q2_0 => {
            let mut sum = 0.0f32;
            for (bidx, blk) in w_row.chunks_exact(18).enumerate() {
                let d_w = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let a0 = &act[bidx * 2];
                let a1 = &act[bidx * 2 + 1];
                let mut dot0 = 0i32;
                let mut dot1 = 0i32;
                let qs = &blk[2..18];
                for j in 0..16 {
                    let c = qs[j];
                    dot0 += ((c & 3) as i32) * (a0.qs[j] as i32);
                    dot0 += (((c >> 2) & 3) as i32) * (a0.qs[j + 16] as i32);
                    dot1 += (((c >> 4) & 3) as i32) * (a1.qs[j] as i32);
                    dot1 += (((c >> 6) & 3) as i32) * (a1.qs[j + 16] as i32);
                }
                sum += d_w * (a0.d * ((dot0 - a0.sum) as f32) + a1.d * ((dot1 - a1.sum) as f32));
            }
            sum
        }
        QuantType::IQ4_NL => {
            let mut sum = 0.0f32;
            for (blk, a) in w_row.chunks_exact(18).zip(act.iter()) {
                let d_w = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs = &blk[2..18];
                let mut isum = 0i32;
                for j in 0..16 {
                    let w0 = KVALUES_IQ4NL[(qs[j] & 0x0f) as usize] as i32;
                    let w1 = KVALUES_IQ4NL[(qs[j] >> 4) as usize] as i32;
                    isum += w0 * (a.qs[j] as i32) + w1 * (a.qs[j + 16] as i32);
                }
                sum += d_w * a.d * (isum as f32);
            }
            sum
        }
        QuantType::IQ4_XS => {
            let mut sum = 0.0f32;
            for (bidx, blk) in w_row.chunks_exact(136).enumerate() {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let sh = u16::from_le_bytes([blk[2], blk[3]]);
                let sl = &blk[4..8];
                let qs_all = &blk[8..136];
                for ib in 0..8 {
                    let ls = (((sl[ib / 2] >> (4 * (ib % 2))) & 0x0f) as i32)
                        | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                    let dl = d * ((ls - 32) as f32);
                    let a = &act[bidx * 8 + ib];
                    let qs = &qs_all[ib * 16..ib * 16 + 16];
                    let mut isum = 0i32;
                    for j in 0..16 {
                        let w0 = KVALUES_IQ4NL[(qs[j] & 0x0f) as usize] as i32;
                        let w1 = KVALUES_IQ4NL[(qs[j] >> 4) as usize] as i32;
                        isum += w0 * (a.qs[j] as i32) + w1 * (a.qs[j + 16] as i32);
                    }
                    sum += dl * a.d * (isum as f32);
                }
            }
            sum
        }
        QuantType::IQ3_S => {
            let mut sum = 0.0f32;
            for (bidx, blk) in w_row.chunks_exact(110).enumerate() {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs_all = &blk[2..66];
                let qh_all = &blk[66..74];
                let signs_all = &blk[74..106];
                let scales = &blk[106..110];
                for ib in 0..4 {
                    let dbs = [
                        d * (1 + 2 * (scales[ib] & 0x0f) as i32) as f32,
                        d * (1 + 2 * (scales[ib] >> 4) as i32) as f32,
                    ];
                    let qh = &qh_all[ib * 2..ib * 2 + 2];
                    for half_idx in 0..2 {
                        let a = &act[bidx * 8 + ib * 2 + half_idx];
                        let qs = &qs_all[ib * 16 + half_idx * 8..ib * 16 + half_idx * 8 + 8];
                        let signs = &signs_all[ib * 8 + half_idx * 4..ib * 8 + half_idx * 4 + 4];
                        let qh_b = qh[half_idx] as usize;
                        let mut isum = 0i32;
                        for l in 0..4 {
                            let idx1 = (qs[2 * l] as usize) | ((qh_b << (8 - 2 * l)) & 256);
                            let idx2 = (qs[2 * l + 1] as usize) | ((qh_b << (7 - 2 * l)) & 256);
                            let g1 = IQ3S_GRID[idx1].to_le_bytes();
                            let g2 = IQ3S_GRID[idx2].to_le_bytes();
                            for j in 0..4 {
                                let a1 = a.qs[l * 8 + j] as i32;
                                let s1 = if (signs[l] & KMASK_IQ2XS[j]) != 0 { -a1 } else { a1 };
                                let a2 = a.qs[l * 8 + j + 4] as i32;
                                let s2 = if (signs[l] & KMASK_IQ2XS[j + 4]) != 0 { -a2 } else { a2 };
                                isum += (g1[j] as i32) * s1 + (g2[j] as i32) * s2;
                            }
                        }
                        sum += dbs[half_idx] * a.d * (isum as f32);
                    }
                }
            }
            sum
        }
        QuantType::IQ3_XXS => {
            let mut sum = 0.0f32;
            for (bidx, blk) in w_row.chunks_exact(98).enumerate() {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs = &blk[2..66];
                let sas = &blk[66..98];
                for ib32 in 0..8 {
                    let aux32 = u32::from_le_bytes(sas[4 * ib32..4 * ib32 + 4].try_into().unwrap());
                    let db = d * (0.5 + ((aux32 >> 28) as f32)) * 0.5;
                    let a = &act[bidx * 8 + ib32];
                    let q = &qs[ib32 * 8..ib32 * 8 + 8];
                    let mut isum = 0i32;
                    for l in 0..4 {
                        let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                        let g1 = IQ3XXS_GRID[q[2 * l] as usize].to_le_bytes();
                        let g2 = IQ3XXS_GRID[q[2 * l + 1] as usize].to_le_bytes();
                        for j in 0..4 {
                            let a1 = a.qs[l * 8 + j] as i32;
                            let s1 = if (signs & KMASK_IQ2XS[j]) != 0 { -a1 } else { a1 };
                            let a2 = a.qs[l * 8 + j + 4] as i32;
                            let s2 = if (signs & KMASK_IQ2XS[j + 4]) != 0 { -a2 } else { a2 };
                            isum += (g1[j] as i32) * s1 + (g2[j] as i32) * s2;
                        }
                    }
                    sum += db * a.d * (isum as f32);
                }
            }
            sum
        }
        QuantType::IQ2_S => {
            let mut sum = 0.0f32;
            for (bidx, blk) in w_row.chunks_exact(82).enumerate() {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs = &blk[2..34];
                let signs_all = &blk[34..66];
                let qh = &blk[66..74];
                let scales = &blk[74..82];
                for ib32 in 0..8 {
                    let db = [
                        d * (0.5 + ((scales[ib32] & 0x0f) as f32)) * 0.25,
                        d * (0.5 + ((scales[ib32] >> 4) as f32)) * 0.25,
                    ];
                    let a = &act[bidx * 8 + ib32];
                    let qs_s = &qs[ib32 * 4..ib32 * 4 + 4];
                    let sg_s = &signs_all[ib32 * 4..ib32 * 4 + 4];
                    let mut sum0 = 0i32;
                    let mut sum1 = 0i32;
                    for l in 0..4 {
                        let idx = (qs_s[l] as usize) | ((((qh[ib32] as usize) << (8 - 2 * l)) & 0x300));
                        let grid = IQ2S_GRID[idx].to_le_bytes();
                        let mut acc8 = 0i32;
                        for j in 0..8 {
                            let aj = a.qs[l * 8 + j] as i32;
                            let sj = if (sg_s[l] & KMASK_IQ2XS[j]) != 0 { -aj } else { aj };
                            acc8 += (grid[j] as i32) * sj;
                        }
                        if l < 2 {
                            sum0 += acc8;
                        } else {
                            sum1 += acc8;
                        }
                    }
                    sum += a.d * (db[0] * (sum0 as f32) + db[1] * (sum1 as f32));
                }
            }
            sum
        }
        QuantType::IQ2_XXS => {
            let mut sum = 0.0f32;
            for (bidx, blk) in w_row.chunks_exact(66).enumerate() {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs = &blk[2..66];
                for ib32 in 0..8 {
                    let aux0 = u32::from_le_bytes(qs[ib32 * 8..ib32 * 8 + 4].try_into().unwrap());
                    let aux1 = u32::from_le_bytes(qs[ib32 * 8 + 4..ib32 * 8 + 8].try_into().unwrap());
                    let aux8 = aux0.to_le_bytes();
                    let db = d * (0.5 + ((aux1 >> 28) as f32)) * 0.25;
                    let a = &act[bidx * 8 + ib32];
                    let mut isum = 0i32;
                    for l in 0..4 {
                        let grid = IQ2XXS_GRID[aux8[l] as usize].to_le_bytes();
                        let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                        for j in 0..8 {
                            let aj = a.qs[l * 8 + j] as i32;
                            let sj = if (signs & KMASK_IQ2XS[j]) != 0 { -aj } else { aj };
                            isum += (grid[j] as i32) * sj;
                        }
                    }
                    sum += db * a.d * (isum as f32);
                }
            }
            sum
        }
        _ => {
            // Stack-allocated block-by-block evaluation without heap allocation.
            let bs = qt.block_size();
            let ts = qt.type_size();
            let mut x_blk = [0.0f32; 256];
            let mut w_blk = [0.0f32; 256];
            let blocks_per = bs / 32;
            let mut sum = 0.0f32;
            for (bidx, blk) in w_row.chunks_exact(ts).enumerate() {
                for sub in 0..blocks_per {
                    let a = &act[bidx * blocks_per + sub];
                    for i in 0..32 {
                        x_blk[sub * 32 + i] = a.d * (a.qs[i] as f32);
                    }
                }
                quant::dequantize_row(qt, blk, &mut w_blk[..bs]);
                for i in 0..bs {
                    sum += w_blk[i] * x_blk[i];
                }
            }
            sum
        }
    }
}

/// High-precision SIMD dot product (`< 1e-5` relative error vs `vec_dot_f32_ref`).
pub fn vec_dot(qt: QuantType, w_row: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("fma")
        {
            return unsafe { vec_dot_avx512_fma(qt, w_row, x) };
        }
    }
    vec_dot_f32_ref(qt, w_row, x)
}

/// Fast Q8-quantized VNNI dot product for hot MoE inference.
pub fn vec_dot_q8_fast(qt: QuantType, w_row: &[u8], act: &[BlockQ8F]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512vnni")
            && std::is_x86_feature_detected!("avx512vbmi")
            && std::is_x86_feature_detected!("fma")
        {
            return unsafe { vec_dot_q8_avx512_vnni(qt, w_row, act) };
        }
    }
    vec_dot_q8_ref(qt, w_row, act)
}

/// Dual-row Q8-quantized VNNI dot product loading activations once across two weight rows.
pub fn vec_dot2_q8_fast(qt: QuantType, w_row0: &[u8], w_row1: &[u8], act: &[BlockQ8F]) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512vnni")
            && std::is_x86_feature_detected!("avx512vbmi")
            && std::is_x86_feature_detected!("fma")
        {
            return unsafe { vec_dot2_q8_avx512_vnni(qt, w_row0, w_row1, act) };
        }
    }
    (
        vec_dot_q8_ref(qt, w_row0, act),
        vec_dot_q8_ref(qt, w_row1, act),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,fma")]
unsafe fn dot_f32_slices_avx512(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let len = a.len();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= len {
        let va0 = unsafe { _mm512_loadu_ps(a.as_ptr().add(i)) };
        let vb0 = unsafe { _mm512_loadu_ps(b.as_ptr().add(i)) };
        acc0 = _mm512_fmadd_ps(va0, vb0, acc0);
        let va1 = unsafe { _mm512_loadu_ps(a.as_ptr().add(i + 16)) };
        let vb1 = unsafe { _mm512_loadu_ps(b.as_ptr().add(i + 16)) };
        acc1 = _mm512_fmadd_ps(va1, vb1, acc1);
        i += 32;
    }
    while i + 16 <= len {
        let va = unsafe { _mm512_loadu_ps(a.as_ptr().add(i)) };
        let vb = unsafe { _mm512_loadu_ps(b.as_ptr().add(i)) };
        acc0 = _mm512_fmadd_ps(va, vb, acc0);
        i += 16;
    }
    let mut sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    while i < len {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,fma")]
unsafe fn vec_dot_avx512_fma(qt: QuantType, w_row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let cols = x.len();
    debug_assert_eq!(w_row.len(), qt.row_bytes(cols));

    match qt {
        QuantType::F32 => {
            let mut acc = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 16 <= cols {
                let va = unsafe { _mm512_loadu_ps(w_row.as_ptr().add(i * 4) as *const f32) };
                let vb = unsafe { _mm512_loadu_ps(x.as_ptr().add(i)) };
                acc = _mm512_fmadd_ps(va, vb, acc);
                i += 16;
            }
            let mut sum = _mm512_reduce_add_ps(acc);
            while i < cols {
                sum += f32::from_le_bytes(w_row[i * 4..i * 4 + 4].try_into().unwrap()) * x[i];
                i += 1;
            }
            sum
        }
        QuantType::BF16 => {
            let mut acc = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 16 <= cols {
                // Expand 16x u16 BF16 into 16x u32 shifted left 16 -> exact IEEE f32 bit pattern.
                let v16 = unsafe { _mm256_loadu_si256(w_row.as_ptr().add(i * 2) as *const __m256i) };
                let v32 = _mm512_cvtepu16_epi32(v16);
                let wf = _mm512_castsi512_ps(_mm512_slli_epi32(v32, 16));
                let vx = unsafe { _mm512_loadu_ps(x.as_ptr().add(i)) };
                acc = _mm512_fmadd_ps(wf, vx, acc);
                i += 16;
            }
            let mut sum = _mm512_reduce_add_ps(acc);
            while i < cols {
                sum += half::bf16::from_le_bytes([w_row[i * 2], w_row[i * 2 + 1]]).to_f32() * x[i];
                i += 1;
            }
            sum
        }
        QuantType::Q8_0 => {
            let mut sum = 0.0f32;
            for (blk, xblk) in w_row.chunks_exact(34).zip(x.chunks_exact(32)) {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(unsafe {
                    _mm_loadu_si128(blk.as_ptr().add(2) as *const __m128i)
                }));
                let w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(unsafe {
                    _mm_loadu_si128(blk.as_ptr().add(18) as *const __m128i)
                }));
                let x0 = unsafe { _mm512_loadu_ps(xblk.as_ptr()) };
                let x1 = unsafe { _mm512_loadu_ps(xblk.as_ptr().add(16)) };
                let dot = _mm512_add_ps(_mm512_mul_ps(w0, x0), _mm512_mul_ps(w1, x1));
                sum += d * _mm512_reduce_add_ps(dot);
            }
            sum
        }
        QuantType::Q2_0 => {
            let mask2 = _mm512_set1_epi32(3);
            let one = _mm512_set1_epi32(1);
            let mut sum = 0.0f32;
            for (blk, xblk) in w_row.chunks_exact(18).zip(x.chunks_exact(64)) {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let bytes16 = unsafe { _mm_loadu_si128(blk.as_ptr().add(2) as *const __m128i) };
                let codes = _mm512_cvtepu8_epi32(bytes16);
                let q0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_epi32(codes, mask2), one));
                let q1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(
                    _mm512_and_epi32(_mm512_srli_epi32(codes, 2), mask2),
                    one,
                ));
                let q2 = _mm512_cvtepi32_ps(_mm512_sub_epi32(
                    _mm512_and_epi32(_mm512_srli_epi32(codes, 4), mask2),
                    one,
                ));
                let q3 = _mm512_cvtepi32_ps(_mm512_sub_epi32(
                    _mm512_and_epi32(_mm512_srli_epi32(codes, 6), mask2),
                    one,
                ));
                let mut acc = _mm512_mul_ps(q0, unsafe { _mm512_loadu_ps(xblk.as_ptr()) });
                acc = _mm512_fmadd_ps(q1, unsafe { _mm512_loadu_ps(xblk.as_ptr().add(16)) }, acc);
                acc = _mm512_fmadd_ps(q2, unsafe { _mm512_loadu_ps(xblk.as_ptr().add(32)) }, acc);
                acc = _mm512_fmadd_ps(q3, unsafe { _mm512_loadu_ps(xblk.as_ptr().add(48)) }, acc);
                sum += d * _mm512_reduce_add_ps(acc);
            }
            sum
        }
        QuantType::IQ4_NL => {
            let mut sum = 0.0f32;
            let mut tmp = [0.0f32; 32];
            for (blk, xblk) in w_row.chunks_exact(18).zip(x.chunks_exact(32)) {
                quant::dequantize_row(QuantType::IQ4_NL, blk, &mut tmp);
                sum += unsafe { dot_f32_slices_avx512(&tmp, xblk) };
            }
            sum
        }
        QuantType::IQ2_XXS => {
            let zero512 = _mm512_setzero_si512();
            let mut sum = 0.0f32;
            for (blk, xblk) in w_row.chunks_exact(66).zip(x.chunks_exact(256)) {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs = &blk[2..66];
                for ib32 in 0..8 {
                    let aux0 = u32::from_le_bytes(qs[ib32 * 8..ib32 * 8 + 4].try_into().unwrap());
                    let aux1 = u32::from_le_bytes(qs[ib32 * 8 + 4..ib32 * 8 + 8].try_into().unwrap());
                    let aux8 = aux0.to_le_bytes();
                    let db = d * (0.5 + ((aux1 >> 28) as f32)) * 0.25;
                    let mut grid64 = [0u64; 4];
                    let mut sb = [0u8; 4];
                    for l in 0..4 {
                        grid64[l] = IQ2XXS_GRID[aux8[l] as usize];
                        sb[l] = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                    }
                    let mask32 = u32::from_le_bytes(sb);
                    let gp = grid64.as_ptr() as *const __m128i;
                    let g0 = _mm512_cvtepu8_epi32(unsafe { _mm_loadu_si128(gp) });
                    let g1 = _mm512_cvtepu8_epi32(unsafe { _mm_loadu_si128(gp.add(1)) });
                    let w0 = _mm512_cvtepi32_ps(_mm512_mask_sub_epi32(
                        g0,
                        (mask32 & 0xffff) as u16,
                        zero512,
                        g0,
                    ));
                    let w1 = _mm512_cvtepi32_ps(_mm512_mask_sub_epi32(
                        g1,
                        (mask32 >> 16) as u16,
                        zero512,
                        g1,
                    ));
                    let xp = unsafe { xblk.as_ptr().add(ib32 * 32) };
                    let x0 = unsafe { _mm512_loadu_ps(xp) };
                    let x1 = unsafe { _mm512_loadu_ps(xp.add(16)) };
                    let acc = _mm512_fmadd_ps(w1, x1, _mm512_mul_ps(w0, x0));
                    sum += db * _mm512_reduce_add_ps(acc);
                }
            }
            sum
        }
        _ => {
            let bs = qt.block_size();
            let ts = qt.type_size();
            let mut tmp = [0.0f32; 256];
            let mut sum = 0.0f32;
            for (blk, xblk) in w_row.chunks_exact(ts).zip(x.chunks_exact(bs)) {
                quant::dequantize_row(qt, blk, &mut tmp[..bs]);
                sum += unsafe { dot_f32_slices_avx512(&tmp[..bs], xblk) };
            }
            sum
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl")]
#[inline]
unsafe fn hsum_epi32_256(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let hi128 = _mm256_extracti128_si256::<1>(v);
    let sum128 = _mm_add_epi32(_mm256_castsi256_si128(v), hi128);
    let hi64 = _mm_unpackhi_epi64(sum128, sum128);
    let sum64 = _mm_add_epi32(sum128, hi64);
    let hi32 = _mm_shuffle_epi32::<0x55>(sum64);
    _mm_cvtsi128_si32(_mm_add_epi32(sum64, hi32))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl")]
#[inline]
unsafe fn hsum_ps_256(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps::<1>(v);
    let s128 = _mm_add_ps(_mm256_castps256_ps128(v), hi);
    let s64 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
    let s32 = _mm_add_ss(s64, _mm_shuffle_ps::<1>(s64, s64));
    _mm_cvtss_f32(s32)
}

#[repr(C, align(64))]
struct AlignedLut64([u8; 64]);

const IQ4NL_U8_LUT: AlignedLut64 = {
    let mut arr = [0u8; 64];
    let mut i = 0usize;
    while i < 16 {
        arr[i] = ((KVALUES_IQ4NL[i] as i32) + 128) as u8;
        i += 1;
    }
    AlignedLut64(arr)
};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,fma")]
unsafe fn vec_dot_q8_avx512_vnni(qt: QuantType, w_row: &[u8], act: &[BlockQ8F]) -> f32 {
    use std::arch::x86_64::*;
    let cols = act.len() * 32;
    debug_assert_eq!(w_row.len(), qt.row_bytes(cols));

    match qt {
        QuantType::Q8_0 => {
            let xor80 = _mm512_set1_epi8(-128i8);
            let mut sum = 0.0f32;
            for (w_pair, a_pair) in w_row.chunks_exact(68).zip(act.chunks_exact(2)) {
                let d_w0 = f16::from_le_bytes([w_pair[0], w_pair[1]]).to_f32();
                let d_w1 = f16::from_le_bytes([w_pair[34], w_pair[35]]).to_f32();
                let a0 = &a_pair[0];
                let a1 = &a_pair[1];
                let w256_0 = unsafe { _mm256_loadu_si256(w_pair.as_ptr().add(2) as *const __m256i) };
                let w256_1 = unsafe { _mm256_loadu_si256(w_pair.as_ptr().add(36) as *const __m256i) };
                let a256_0 = unsafe { _mm256_loadu_si256(a0.qs.as_ptr() as *const __m256i) };
                let a256_1 = unsafe { _mm256_loadu_si256(a1.qs.as_ptr() as *const __m256i) };
                let w_u = _mm512_xor_si512(
                    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(w256_0), w256_1),
                    xor80,
                );
                let a_512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(a256_0), a256_1);
                let acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_u, a_512);
                let dot0 = unsafe { hsum_epi32_256(_mm512_castsi512_si256(acc)) };
                let dot1 = unsafe { hsum_epi32_256(_mm512_extracti64x4_epi64::<1>(acc)) };
                sum += d_w0 * a0.d * ((dot0 - 128 * a0.sum) as f32)
                    + d_w1 * a1.d * ((dot1 - 128 * a1.sum) as f32);
            }
            if (act.len() & 1) == 1 {
                let blk = &w_row[(act.len() - 1) * 34..];
                let a = &act[act.len() - 1];
                let d_w = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let w256 = unsafe { _mm256_loadu_si256(blk.as_ptr().add(2) as *const __m256i) };
                let a256 = unsafe { _mm256_loadu_si256(a.qs.as_ptr() as *const __m256i) };
                let w_u = _mm512_xor_si512(_mm512_castsi256_si512(w256), xor80);
                let acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_u, _mm512_castsi256_si512(a256));
                let raw_dot = unsafe { hsum_epi32_256(_mm512_castsi512_si256(acc)) };
                sum += d_w * a.d * ((raw_dot - 128 * a.sum) as f32);
            }
            sum
        }
        QuantType::IQ4_NL => {
            // Static 64-byte aligned VBMI 16-entry LUT shifted +128 so results are exact u8 [1..241].
            let lut = unsafe { _mm512_load_si512(IQ4NL_U8_LUT.0.as_ptr() as *const __m512i) };
            let mask_0f = _mm512_set1_epi8(0x0f);
            let mut sum = 0.0f32;
            for (w_pair, a_pair) in w_row.chunks_exact(36).zip(act.chunks_exact(2)) {
                let d_w0 = f16::from_le_bytes([w_pair[0], w_pair[1]]).to_f32();
                let d_w1 = f16::from_le_bytes([w_pair[18], w_pair[19]]).to_f32();
                let a0 = &a_pair[0];
                let a1 = &a_pair[1];
                let q16_0 = unsafe { _mm_loadu_si128(w_pair.as_ptr().add(2) as *const __m128i) };
                let q16_1 = unsafe { _mm_loadu_si128(w_pair.as_ptr().add(20) as *const __m128i) };
                let q256_0 = _mm256_set_m128i(_mm_srli_epi16(q16_0, 4), q16_0);
                let q256_1 = _mm256_set_m128i(_mm_srli_epi16(q16_1, 4), q16_1);
                let nibs = _mm512_and_si512(
                    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(q256_0), q256_1),
                    mask_0f,
                );
                let w_u = _mm512_permutexvar_epi8(nibs, lut);
                let a256_0 = unsafe { _mm256_loadu_si256(a0.qs.as_ptr() as *const __m256i) };
                let a256_1 = unsafe { _mm256_loadu_si256(a1.qs.as_ptr() as *const __m256i) };
                let a_512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(a256_0), a256_1);
                let acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_u, a_512);
                let dot0 = unsafe { hsum_epi32_256(_mm512_castsi512_si256(acc)) };
                let dot1 = unsafe { hsum_epi32_256(_mm512_extracti64x4_epi64::<1>(acc)) };
                sum += d_w0 * a0.d * ((dot0 - 128 * a0.sum) as f32)
                    + d_w1 * a1.d * ((dot1 - 128 * a1.sum) as f32);
            }
            if (act.len() & 1) == 1 {
                let blk = &w_row[(act.len() - 1) * 18..];
                let a = &act[act.len() - 1];
                let d_w = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let q16 = unsafe { _mm_loadu_si128(blk.as_ptr().add(2) as *const __m128i) };
                let q256 = _mm256_set_m128i(_mm_srli_epi16(q16, 4), q16);
                let nibs = _mm512_and_si512(_mm512_castsi256_si512(q256), mask_0f);
                let w_u = _mm512_permutexvar_epi8(nibs, lut);
                let a256 = unsafe { _mm256_loadu_si256(a.qs.as_ptr() as *const __m256i) };
                let acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_u, _mm512_castsi256_si512(a256));
                let raw_dot = unsafe { hsum_epi32_256(_mm512_castsi512_si256(acc)) };
                sum += d_w * a.d * ((raw_dot - 128 * a.sum) as f32);
            }
            sum
        }
        QuantType::Q2_0 => {
            let mask3 = _mm512_set1_epi8(0x03);
            let mut sum = 0.0f32;
            for (bidx, blk) in w_row.chunks_exact(18).enumerate() {
                let d_w = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let a0 = &act[bidx * 2];
                let a1 = &act[bidx * 2 + 1];
                let q16 = unsafe { _mm_loadu_si128(blk.as_ptr().add(2) as *const __m128i) };
                let lo256 = _mm256_set_m128i(_mm_srli_epi16(q16, 2), q16);
                let hi256 = _mm256_set_m128i(_mm_srli_epi16(q16, 6), _mm_srli_epi16(q16, 4));
                let codes = _mm512_and_si512(_mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo256), hi256), mask3);
                let a_lo = unsafe { _mm256_loadu_si256(a0.qs.as_ptr() as *const __m256i) };
                let a_hi = unsafe { _mm256_loadu_si256(a1.qs.as_ptr() as *const __m256i) };
                let acts = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(a_lo), a_hi);
                let acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), codes, acts);
                let dot0 = unsafe { hsum_epi32_256(_mm512_castsi512_si256(acc)) };
                let dot1 = unsafe { hsum_epi32_256(_mm512_extracti64x4_epi64::<1>(acc)) };
                sum += d_w * (a0.d * ((dot0 - a0.sum) as f32) + a1.d * ((dot1 - a1.sum) as f32));
            }
            sum
        }
        QuantType::IQ4_XS => {
            let lut = unsafe { _mm512_load_si512(IQ4NL_U8_LUT.0.as_ptr() as *const __m512i) };
            let mask_0f = _mm512_set1_epi8(0x0f);
            let mut sum = 0.0f32;
            for (bidx, blk) in w_row.chunks_exact(136).enumerate() {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let sh = u16::from_le_bytes([blk[2], blk[3]]);
                let sl = &blk[4..8];
                let qs_all = &blk[8..136];
                for pair in 0..4 {
                    let ib0 = pair * 2;
                    let ib1 = ib0 + 1;
                    let ls0 = (((sl[ib0 / 2] >> (4 * (ib0 % 2))) & 0x0f) as i32)
                        | ((((sh >> (2 * ib0)) & 3) as i32) << 4);
                    let ls1 = (((sl[ib1 / 2] >> (4 * (ib1 % 2))) & 0x0f) as i32)
                        | ((((sh >> (2 * ib1)) & 3) as i32) << 4);
                    let dl0 = d * ((ls0 - 32) as f32);
                    let dl1 = d * ((ls1 - 32) as f32);
                    let a0 = &act[bidx * 8 + ib0];
                    let a1 = &act[bidx * 8 + ib1];
                    let q16_0 = unsafe { _mm_loadu_si128(qs_all.as_ptr().add(ib0 * 16) as *const __m128i) };
                    let q16_1 = unsafe { _mm_loadu_si128(qs_all.as_ptr().add(ib1 * 16) as *const __m128i) };
                    let q256_0 = _mm256_set_m128i(_mm_srli_epi16(q16_0, 4), q16_0);
                    let q256_1 = _mm256_set_m128i(_mm_srli_epi16(q16_1, 4), q16_1);
                    let nibs = _mm512_and_si512(
                        _mm512_inserti64x4::<1>(_mm512_castsi256_si512(q256_0), q256_1),
                        mask_0f,
                    );
                    let w_u = _mm512_permutexvar_epi8(nibs, lut);
                    let a256_0 = unsafe { _mm256_loadu_si256(a0.qs.as_ptr() as *const __m256i) };
                    let a256_1 = unsafe { _mm256_loadu_si256(a1.qs.as_ptr() as *const __m256i) };
                    let a_512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(a256_0), a256_1);
                    let acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_u, a_512);
                    let dot0 = unsafe { hsum_epi32_256(_mm512_castsi512_si256(acc)) };
                    let dot1 = unsafe { hsum_epi32_256(_mm512_extracti64x4_epi64::<1>(acc)) };
                    sum += dl0 * a0.d * ((dot0 - 128 * a0.sum) as f32)
                        + dl1 * a1.d * ((dot1 - 128 * a1.sum) as f32);
                }
            }
            sum
        }
        QuantType::IQ3_S => {
            let zero256 = _mm256_setzero_si256();
            let mut facc0 = _mm256_setzero_ps();
            let mut facc1 = _mm256_setzero_ps();
            for (bidx, blk) in w_row.chunks_exact(110).enumerate() {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs_all = &blk[2..66];
                let qh_all = &blk[66..74];
                let signs_all = &blk[74..106];
                let scales = &blk[106..110];
                for ib in 0..4 {
                    let db0 = d * (1 + 2 * (scales[ib] & 0x0f) as i32) as f32;
                    let db1 = d * (1 + 2 * (scales[ib] >> 4) as i32) as f32;
                    let qh = &qh_all[ib * 2..ib * 2 + 2];

                    let a0 = &act[bidx * 8 + ib * 2];
                    let qs0 = &qs_all[ib * 16..ib * 16 + 8];
                    let signs0 = &signs_all[ib * 8..ib * 8 + 4];
                    let qh_b0 = qh[0] as usize;
                    let mut grid0 = [0u32; 8];
                    for l in 0..4 {
                        grid0[2 * l] = IQ3S_GRID[(qs0[2 * l] as usize) | ((qh_b0 << (8 - 2 * l)) & 256)];
                        grid0[2 * l + 1] = IQ3S_GRID[(qs0[2 * l + 1] as usize) | ((qh_b0 << (7 - 2 * l)) & 256)];
                    }
                    let mask0 = u32::from_le_bytes(signs0.try_into().unwrap());
                    let w256_0 = unsafe { _mm256_loadu_si256(grid0.as_ptr() as *const __m256i) };
                    let a256_0 = unsafe { _mm256_loadu_si256(a0.qs.as_ptr() as *const __m256i) };
                    let as0 = _mm256_mask_sub_epi8(a256_0, mask0, zero256, a256_0);

                    let a1 = &act[bidx * 8 + ib * 2 + 1];
                    let qs1 = &qs_all[ib * 16 + 8..ib * 16 + 16];
                    let signs1 = &signs_all[ib * 8 + 4..ib * 8 + 8];
                    let qh_b1 = qh[1] as usize;
                    let mut grid1 = [0u32; 8];
                    for l in 0..4 {
                        grid1[2 * l] = IQ3S_GRID[(qs1[2 * l] as usize) | ((qh_b1 << (8 - 2 * l)) & 256)];
                        grid1[2 * l + 1] = IQ3S_GRID[(qs1[2 * l + 1] as usize) | ((qh_b1 << (7 - 2 * l)) & 256)];
                    }
                    let mask1 = u32::from_le_bytes(signs1.try_into().unwrap());
                    let w256_1 = unsafe { _mm256_loadu_si256(grid1.as_ptr() as *const __m256i) };
                    let a256_1 = unsafe { _mm256_loadu_si256(a1.qs.as_ptr() as *const __m256i) };
                    let as1 = _mm256_mask_sub_epi8(a256_1, mask1, zero256, a256_1);

                    let w512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(w256_0), w256_1);
                    let a512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(as0), as1);
                    let acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w512, a512);
                    facc0 = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(_mm512_castsi512_si256(acc)),
                        _mm256_set1_ps(db0 * a0.d),
                        facc0,
                    );
                    facc1 = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(_mm512_extracti64x4_epi64::<1>(acc)),
                        _mm256_set1_ps(db1 * a1.d),
                        facc1,
                    );
                }
            }
            unsafe { hsum_ps_256(_mm256_add_ps(facc0, facc1)) }
        }
        QuantType::IQ3_XXS => {
            let zero256 = _mm256_setzero_si256();
            let mut facc0 = _mm256_setzero_ps();
            let mut facc1 = _mm256_setzero_ps();
            for (bidx, blk) in w_row.chunks_exact(98).enumerate() {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs = &blk[2..66];
                let sas = &blk[66..98];
                for pair in 0..4 {
                    let ib0 = pair * 2;
                    let ib1 = ib0 + 1;

                    let aux0 = u32::from_le_bytes(sas[4 * ib0..4 * ib0 + 4].try_into().unwrap());
                    let db0 = d * (0.5 + ((aux0 >> 28) as f32)) * 0.5;
                    let a0 = &act[bidx * 8 + ib0];
                    let q0 = &qs[ib0 * 8..ib0 * 8 + 8];
                    let mut grid0 = [0u32; 8];
                    let mut sb0 = [0u8; 4];
                    for l in 0..4 {
                        sb0[l] = KSIGNS_IQ2XS[((aux0 >> (7 * l)) & 127) as usize];
                        grid0[2 * l] = IQ3XXS_GRID[q0[2 * l] as usize];
                        grid0[2 * l + 1] = IQ3XXS_GRID[q0[2 * l + 1] as usize];
                    }
                    let mask0 = u32::from_le_bytes(sb0);
                    let w256_0 = unsafe { _mm256_loadu_si256(grid0.as_ptr() as *const __m256i) };
                    let a256_0 = unsafe { _mm256_loadu_si256(a0.qs.as_ptr() as *const __m256i) };
                    let as0 = _mm256_mask_sub_epi8(a256_0, mask0, zero256, a256_0);

                    let aux1 = u32::from_le_bytes(sas[4 * ib1..4 * ib1 + 4].try_into().unwrap());
                    let db1 = d * (0.5 + ((aux1 >> 28) as f32)) * 0.5;
                    let a1 = &act[bidx * 8 + ib1];
                    let q1 = &qs[ib1 * 8..ib1 * 8 + 8];
                    let mut grid1 = [0u32; 8];
                    let mut sb1 = [0u8; 4];
                    for l in 0..4 {
                        sb1[l] = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                        grid1[2 * l] = IQ3XXS_GRID[q1[2 * l] as usize];
                        grid1[2 * l + 1] = IQ3XXS_GRID[q1[2 * l + 1] as usize];
                    }
                    let mask1 = u32::from_le_bytes(sb1);
                    let w256_1 = unsafe { _mm256_loadu_si256(grid1.as_ptr() as *const __m256i) };
                    let a256_1 = unsafe { _mm256_loadu_si256(a1.qs.as_ptr() as *const __m256i) };
                    let as1 = _mm256_mask_sub_epi8(a256_1, mask1, zero256, a256_1);

                    let w512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(w256_0), w256_1);
                    let a512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(as0), as1);
                    let acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w512, a512);
                    facc0 = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(_mm512_castsi512_si256(acc)),
                        _mm256_set1_ps(db0 * a0.d),
                        facc0,
                    );
                    facc1 = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(_mm512_extracti64x4_epi64::<1>(acc)),
                        _mm256_set1_ps(db1 * a1.d),
                        facc1,
                    );
                }
            }
            unsafe { hsum_ps_256(_mm256_add_ps(facc0, facc1)) }
        }
        QuantType::IQ2_S => {
            let zero256 = _mm256_setzero_si256();
            let mut facc0 = _mm256_setzero_ps();
            let mut facc1 = _mm256_setzero_ps();
            for (bidx, blk) in w_row.chunks_exact(82).enumerate() {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs = &blk[2..34];
                let signs_all = &blk[34..66];
                let qh = &blk[66..74];
                let scales = &blk[74..82];
                for pair in 0..4 {
                    let ib0 = pair * 2;
                    let ib1 = ib0 + 1;

                    let db0_0 = d * (0.5 + ((scales[ib0] & 0x0f) as f32)) * 0.25;
                    let db1_0 = d * (0.5 + ((scales[ib0] >> 4) as f32)) * 0.25;
                    let a0 = &act[bidx * 8 + ib0];
                    let qs_s0 = &qs[ib0 * 4..ib0 * 4 + 4];
                    let sg_s0 = &signs_all[ib0 * 4..ib0 * 4 + 4];
                    let mut grid64_0 = [0u64; 4];
                    for l in 0..4 {
                        let idx = (qs_s0[l] as usize)
                            | (((qh[ib0] as usize) << (8 - 2 * l)) & 0x300);
                        grid64_0[l] = IQ2S_GRID[idx];
                    }
                    let mask0 = u32::from_le_bytes(sg_s0.try_into().unwrap());
                    let w256_0 = unsafe { _mm256_loadu_si256(grid64_0.as_ptr() as *const __m256i) };
                    let a256_0 = unsafe { _mm256_loadu_si256(a0.qs.as_ptr() as *const __m256i) };
                    let as0 = _mm256_mask_sub_epi8(a256_0, mask0, zero256, a256_0);

                    let db0_1 = d * (0.5 + ((scales[ib1] & 0x0f) as f32)) * 0.25;
                    let db1_1 = d * (0.5 + ((scales[ib1] >> 4) as f32)) * 0.25;
                    let a1 = &act[bidx * 8 + ib1];
                    let qs_s1 = &qs[ib1 * 4..ib1 * 4 + 4];
                    let sg_s1 = &signs_all[ib1 * 4..ib1 * 4 + 4];
                    let mut grid64_1 = [0u64; 4];
                    for l in 0..4 {
                        let idx = (qs_s1[l] as usize)
                            | (((qh[ib1] as usize) << (8 - 2 * l)) & 0x300);
                        grid64_1[l] = IQ2S_GRID[idx];
                    }
                    let mask1 = u32::from_le_bytes(sg_s1.try_into().unwrap());
                    let w256_1 = unsafe { _mm256_loadu_si256(grid64_1.as_ptr() as *const __m256i) };
                    let a256_1 = unsafe { _mm256_loadu_si256(a1.qs.as_ptr() as *const __m256i) };
                    let as1 = _mm256_mask_sub_epi8(a256_1, mask1, zero256, a256_1);

                    let w512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(w256_0), w256_1);
                    let a512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(as0), as1);
                    let acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w512, a512);
                    let vsc0 = _mm256_setr_m128(_mm_set1_ps(a0.d * db0_0), _mm_set1_ps(a0.d * db1_0));
                    let vsc1 = _mm256_setr_m128(_mm_set1_ps(a1.d * db0_1), _mm_set1_ps(a1.d * db1_1));
                    facc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm512_castsi512_si256(acc)), vsc0, facc0);
                    facc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm512_extracti64x4_epi64::<1>(acc)), vsc1, facc1);
                }
            }
            unsafe { hsum_ps_256(_mm256_add_ps(facc0, facc1)) }
        }
        QuantType::IQ2_XXS => {
            let zero256 = _mm256_setzero_si256();
            let mut facc0 = _mm256_setzero_ps();
            let mut facc1 = _mm256_setzero_ps();
            for (bidx, blk) in w_row.chunks_exact(66).enumerate() {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs = &blk[2..66];
                for pair in 0..4 {
                    let ib0 = pair * 2;
                    let ib1 = ib0 + 1;

                    let aux0_0 = u32::from_le_bytes(qs[ib0 * 8..ib0 * 8 + 4].try_into().unwrap());
                    let aux1_0 = u32::from_le_bytes(qs[ib0 * 8 + 4..ib0 * 8 + 8].try_into().unwrap());
                    let db0 = d * (0.5 + ((aux1_0 >> 28) as f32)) * 0.25;
                    let aux8_0 = aux0_0.to_le_bytes();
                    let mut grid64_0 = [0u64; 4];
                    let mut sb0 = [0u8; 4];
                    for l in 0..4 {
                        grid64_0[l] = IQ2XXS_GRID[aux8_0[l] as usize];
                        sb0[l] = KSIGNS_IQ2XS[((aux1_0 >> (7 * l)) & 127) as usize];
                    }
                    let mask0 = u32::from_le_bytes(sb0);
                    let a0 = &act[bidx * 8 + ib0];
                    let w256_0 = unsafe { _mm256_loadu_si256(grid64_0.as_ptr() as *const __m256i) };
                    let a256_0 = unsafe { _mm256_loadu_si256(a0.qs.as_ptr() as *const __m256i) };
                    let as0 = _mm256_mask_sub_epi8(a256_0, mask0, zero256, a256_0);

                    let aux0_1 = u32::from_le_bytes(qs[ib1 * 8..ib1 * 8 + 4].try_into().unwrap());
                    let aux1_1 = u32::from_le_bytes(qs[ib1 * 8 + 4..ib1 * 8 + 8].try_into().unwrap());
                    let db1 = d * (0.5 + ((aux1_1 >> 28) as f32)) * 0.25;
                    let aux8_1 = aux0_1.to_le_bytes();
                    let mut grid64_1 = [0u64; 4];
                    let mut sb1 = [0u8; 4];
                    for l in 0..4 {
                        grid64_1[l] = IQ2XXS_GRID[aux8_1[l] as usize];
                        sb1[l] = KSIGNS_IQ2XS[((aux1_1 >> (7 * l)) & 127) as usize];
                    }
                    let mask1 = u32::from_le_bytes(sb1);
                    let a1 = &act[bidx * 8 + ib1];
                    let w256_1 = unsafe { _mm256_loadu_si256(grid64_1.as_ptr() as *const __m256i) };
                    let a256_1 = unsafe { _mm256_loadu_si256(a1.qs.as_ptr() as *const __m256i) };
                    let as1 = _mm256_mask_sub_epi8(a256_1, mask1, zero256, a256_1);

                    let w512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(w256_0), w256_1);
                    let a512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(as0), as1);
                    let acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w512, a512);
                    facc0 = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(_mm512_castsi512_si256(acc)),
                        _mm256_set1_ps(db0 * a0.d),
                        facc0,
                    );
                    facc1 = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(_mm512_extracti64x4_epi64::<1>(acc)),
                        _mm256_set1_ps(db1 * a1.d),
                        facc1,
                    );
                }
            }
            unsafe { hsum_ps_256(_mm256_add_ps(facc0, facc1)) }
        }
        QuantType::Q4_K | QuantType::Q5_K | QuantType::Q6_K => {
            let bs = 256usize;
            let ts = qt.type_size();
            let mut x_blk = [0.0f32; 256];
            let mut w_blk = [0.0f32; 256];
            let mut sum = 0.0f32;
            for (bidx, blk) in w_row.chunks_exact(ts).enumerate() {
                for sub in 0..8 {
                    let a = &act[bidx * 8 + sub];
                    let vd = _mm512_set1_ps(a.d);
                    let q0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(unsafe {
                        _mm_loadu_si128(a.qs.as_ptr() as *const __m128i)
                    }));
                    let q1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(unsafe {
                        _mm_loadu_si128(a.qs.as_ptr().add(16) as *const __m128i)
                    }));
                    unsafe {
                        _mm512_storeu_ps(x_blk.as_mut_ptr().add(sub * 32), _mm512_mul_ps(q0, vd));
                        _mm512_storeu_ps(
                            x_blk.as_mut_ptr().add(sub * 32 + 16),
                            _mm512_mul_ps(q1, vd),
                        );
                    }
                }
                quant::dequantize_row(qt, blk, &mut w_blk[..bs]);
                sum += unsafe { dot_f32_slices_avx512(&w_blk, &x_blk) };
            }
            sum
        }
        _ => vec_dot_q8_ref(qt, w_row, act),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,fma")]
unsafe fn vec_dot2_q8_avx512_vnni(
    qt: QuantType,
    w_row0: &[u8],
    w_row1: &[u8],
    act: &[BlockQ8F],
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let cols = act.len() * 32;
    debug_assert_eq!(w_row0.len(), qt.row_bytes(cols));
    debug_assert_eq!(w_row1.len(), qt.row_bytes(cols));

    match qt {
        QuantType::IQ4_NL => {
            let lut = unsafe { _mm512_load_si512(IQ4NL_U8_LUT.0.as_ptr() as *const __m512i) };
            let mask_0f = _mm512_set1_epi8(0x0f);
            let mut facc0_a = _mm256_setzero_ps();
            let mut facc0_b = _mm256_setzero_ps();
            let mut facc1_a = _mm256_setzero_ps();
            let mut facc1_b = _mm256_setzero_ps();
            let mut bias0 = 0.0f32;
            let mut bias1 = 0.0f32;
            for ((wp0, wp1), a_pair) in w_row0
                .chunks_exact(36)
                .zip(w_row1.chunks_exact(36))
                .zip(act.chunks_exact(2))
            {
                let a0 = &a_pair[0];
                let a1 = &a_pair[1];
                let a256_0 = unsafe { _mm256_loadu_si256(a0.qs.as_ptr() as *const __m256i) };
                let a256_1 = unsafe { _mm256_loadu_si256(a1.qs.as_ptr() as *const __m256i) };
                let a_512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(a256_0), a256_1);

                let d0_0 = f16::from_le_bytes([wp0[0], wp0[1]]).to_f32();
                let d0_1 = f16::from_le_bytes([wp0[18], wp0[19]]).to_f32();
                let q16_0a = unsafe { _mm_loadu_si128(wp0.as_ptr().add(2) as *const __m128i) };
                let q16_0b = unsafe { _mm_loadu_si128(wp0.as_ptr().add(20) as *const __m128i) };
                let q256_0a = _mm256_set_m128i(_mm_srli_epi16(q16_0a, 4), q16_0a);
                let q256_0b = _mm256_set_m128i(_mm_srli_epi16(q16_0b, 4), q16_0b);
                let nibs0 = _mm512_and_si512(
                    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(q256_0a), q256_0b),
                    mask_0f,
                );
                let w_u0 = _mm512_permutexvar_epi8(nibs0, lut);
                let acc0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_u0, a_512);

                let d1_0 = f16::from_le_bytes([wp1[0], wp1[1]]).to_f32();
                let d1_1 = f16::from_le_bytes([wp1[18], wp1[19]]).to_f32();
                let q16_1a = unsafe { _mm_loadu_si128(wp1.as_ptr().add(2) as *const __m128i) };
                let q16_1b = unsafe { _mm_loadu_si128(wp1.as_ptr().add(20) as *const __m128i) };
                let q256_1a = _mm256_set_m128i(_mm_srli_epi16(q16_1a, 4), q16_1a);
                let q256_1b = _mm256_set_m128i(_mm_srli_epi16(q16_1b, 4), q16_1b);
                let nibs1 = _mm512_and_si512(
                    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(q256_1a), q256_1b),
                    mask_0f,
                );
                let w_u1 = _mm512_permutexvar_epi8(nibs1, lut);
                let acc1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_u1, a_512);

                let s0_0 = d0_0 * a0.d;
                let s0_1 = d0_1 * a1.d;
                let s1_0 = d1_0 * a0.d;
                let s1_1 = d1_1 * a1.d;
                facc0_a = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm512_castsi512_si256(acc0)),
                    _mm256_set1_ps(s0_0),
                    facc0_a,
                );
                facc0_b = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm512_extracti64x4_epi64::<1>(acc0)),
                    _mm256_set1_ps(s0_1),
                    facc0_b,
                );
                facc1_a = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm512_castsi512_si256(acc1)),
                    _mm256_set1_ps(s1_0),
                    facc1_a,
                );
                facc1_b = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm512_extracti64x4_epi64::<1>(acc1)),
                    _mm256_set1_ps(s1_1),
                    facc1_b,
                );
                bias0 += s0_0 * ((128 * a0.sum) as f32) + s0_1 * ((128 * a1.sum) as f32);
                bias1 += s1_0 * ((128 * a0.sum) as f32) + s1_1 * ((128 * a1.sum) as f32);
            }
            let mut sum0 = unsafe { hsum_ps_256(_mm256_add_ps(facc0_a, facc0_b)) } - bias0;
            let mut sum1 = unsafe { hsum_ps_256(_mm256_add_ps(facc1_a, facc1_b)) } - bias1;
            if (act.len() & 1) == 1 {
                let off = (act.len() - 1) * 18;
                let a = &act[act.len() - 1];
                let a256 = unsafe { _mm256_loadu_si256(a.qs.as_ptr() as *const __m256i) };
                let a_512 = _mm512_castsi256_si512(a256);
                for (blk, dst_sum) in [(&w_row0[off..], &mut sum0), (&w_row1[off..], &mut sum1)] {
                    let d_w = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    let q16 = unsafe { _mm_loadu_si128(blk.as_ptr().add(2) as *const __m128i) };
                    let q256 = _mm256_set_m128i(_mm_srli_epi16(q16, 4), q16);
                    let nibs = _mm512_and_si512(_mm512_castsi256_si512(q256), mask_0f);
                    let w_u = _mm512_permutexvar_epi8(nibs, lut);
                    let acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_u, a_512);
                    let raw_dot = unsafe { hsum_epi32_256(_mm512_castsi512_si256(acc)) };
                    *dst_sum += d_w * a.d * ((raw_dot - 128 * a.sum) as f32);
                }
            }
            (sum0, sum1)
        }
        QuantType::Q2_0 => {
            let mask3 = _mm512_set1_epi8(0x03);
            let mut facc0_a = _mm256_setzero_ps();
            let mut facc0_b = _mm256_setzero_ps();
            let mut facc1_a = _mm256_setzero_ps();
            let mut facc1_b = _mm256_setzero_ps();
            let mut bias0 = 0.0f32;
            let mut bias1 = 0.0f32;
            for (bidx, (blk0, blk1)) in w_row0
                .chunks_exact(18)
                .zip(w_row1.chunks_exact(18))
                .enumerate()
            {
                let a0 = &act[bidx * 2];
                let a1 = &act[bidx * 2 + 1];
                let a_lo = unsafe { _mm256_loadu_si256(a0.qs.as_ptr() as *const __m256i) };
                let a_hi = unsafe { _mm256_loadu_si256(a1.qs.as_ptr() as *const __m256i) };
                let acts = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(a_lo), a_hi);

                let d0 = f16::from_le_bytes([blk0[0], blk0[1]]).to_f32();
                let q16_0 = unsafe { _mm_loadu_si128(blk0.as_ptr().add(2) as *const __m128i) };
                let lo0 = _mm256_set_m128i(_mm_srli_epi16(q16_0, 2), q16_0);
                let hi0 = _mm256_set_m128i(_mm_srli_epi16(q16_0, 6), _mm_srli_epi16(q16_0, 4));
                let codes0 = _mm512_and_si512(
                    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo0), hi0),
                    mask3,
                );
                let acc0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), codes0, acts);

                let d1 = f16::from_le_bytes([blk1[0], blk1[1]]).to_f32();
                let q16_1 = unsafe { _mm_loadu_si128(blk1.as_ptr().add(2) as *const __m128i) };
                let lo1 = _mm256_set_m128i(_mm_srli_epi16(q16_1, 2), q16_1);
                let hi1 = _mm256_set_m128i(_mm_srli_epi16(q16_1, 6), _mm_srli_epi16(q16_1, 4));
                let codes1 = _mm512_and_si512(
                    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo1), hi1),
                    mask3,
                );
                let acc1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), codes1, acts);

                let s0_0 = d0 * a0.d;
                let s0_1 = d0 * a1.d;
                let s1_0 = d1 * a0.d;
                let s1_1 = d1 * a1.d;
                facc0_a = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm512_castsi512_si256(acc0)),
                    _mm256_set1_ps(s0_0),
                    facc0_a,
                );
                facc0_b = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm512_extracti64x4_epi64::<1>(acc0)),
                    _mm256_set1_ps(s0_1),
                    facc0_b,
                );
                facc1_a = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm512_castsi512_si256(acc1)),
                    _mm256_set1_ps(s1_0),
                    facc1_a,
                );
                facc1_b = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm512_extracti64x4_epi64::<1>(acc1)),
                    _mm256_set1_ps(s1_1),
                    facc1_b,
                );
                bias0 += s0_0 * (a0.sum as f32) + s0_1 * (a1.sum as f32);
                bias1 += s1_0 * (a0.sum as f32) + s1_1 * (a1.sum as f32);
            }
            let sum0 = unsafe { hsum_ps_256(_mm256_add_ps(facc0_a, facc0_b)) } - bias0;
            let sum1 = unsafe { hsum_ps_256(_mm256_add_ps(facc1_a, facc1_b)) } - bias1;
            (sum0, sum1)
        }
        QuantType::IQ4_XS => {
            let lut = unsafe { _mm512_load_si512(IQ4NL_U8_LUT.0.as_ptr() as *const __m512i) };
            let mask_0f = _mm512_set1_epi8(0x0f);
            let mut facc0_a = _mm256_setzero_ps();
            let mut facc0_b = _mm256_setzero_ps();
            let mut facc1_a = _mm256_setzero_ps();
            let mut facc1_b = _mm256_setzero_ps();
            let mut bias0 = 0.0f32;
            let mut bias1 = 0.0f32;
            for (bidx, (blk0, blk1)) in w_row0
                .chunks_exact(136)
                .zip(w_row1.chunks_exact(136))
                .enumerate()
            {
                let d0 = f16::from_le_bytes([blk0[0], blk0[1]]).to_f32();
                let sh0 = u16::from_le_bytes([blk0[2], blk0[3]]);
                let sl0 = &blk0[4..8];
                let qs0 = &blk0[8..136];

                let d1 = f16::from_le_bytes([blk1[0], blk1[1]]).to_f32();
                let sh1 = u16::from_le_bytes([blk1[2], blk1[3]]);
                let sl1 = &blk1[4..8];
                let qs1 = &blk1[8..136];

                for pair in 0..4 {
                    let ib0 = pair * 2;
                    let ib1 = ib0 + 1;
                    let a0 = &act[bidx * 8 + ib0];
                    let a1 = &act[bidx * 8 + ib1];
                    let a256_0 = unsafe { _mm256_loadu_si256(a0.qs.as_ptr() as *const __m256i) };
                    let a256_1 = unsafe { _mm256_loadu_si256(a1.qs.as_ptr() as *const __m256i) };
                    let a_512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(a256_0), a256_1);

                    let ls0_0 = (((sl0[ib0 / 2] >> (4 * (ib0 % 2))) & 0x0f) as i32)
                        | ((((sh0 >> (2 * ib0)) & 3) as i32) << 4);
                    let ls0_1 = (((sl0[ib1 / 2] >> (4 * (ib1 % 2))) & 0x0f) as i32)
                        | ((((sh0 >> (2 * ib1)) & 3) as i32) << 4);
                    let q16_0a = unsafe { _mm_loadu_si128(qs0.as_ptr().add(ib0 * 16) as *const __m128i) };
                    let q16_0b = unsafe { _mm_loadu_si128(qs0.as_ptr().add(ib1 * 16) as *const __m128i) };
                    let nibs0 = _mm512_and_si512(
                        _mm512_inserti64x4::<1>(
                            _mm512_castsi256_si512(_mm256_set_m128i(_mm_srli_epi16(q16_0a, 4), q16_0a)),
                            _mm256_set_m128i(_mm_srli_epi16(q16_0b, 4), q16_0b),
                        ),
                        mask_0f,
                    );
                    let acc0 = _mm512_dpbusd_epi32(
                        _mm512_setzero_si512(),
                        _mm512_permutexvar_epi8(nibs0, lut),
                        a_512,
                    );

                    let ls1_0 = (((sl1[ib0 / 2] >> (4 * (ib0 % 2))) & 0x0f) as i32)
                        | ((((sh1 >> (2 * ib0)) & 3) as i32) << 4);
                    let ls1_1 = (((sl1[ib1 / 2] >> (4 * (ib1 % 2))) & 0x0f) as i32)
                        | ((((sh1 >> (2 * ib1)) & 3) as i32) << 4);
                    let q16_1a = unsafe { _mm_loadu_si128(qs1.as_ptr().add(ib0 * 16) as *const __m128i) };
                    let q16_1b = unsafe { _mm_loadu_si128(qs1.as_ptr().add(ib1 * 16) as *const __m128i) };
                    let nibs1 = _mm512_and_si512(
                        _mm512_inserti64x4::<1>(
                            _mm512_castsi256_si512(_mm256_set_m128i(_mm_srli_epi16(q16_1a, 4), q16_1a)),
                            _mm256_set_m128i(_mm_srli_epi16(q16_1b, 4), q16_1b),
                        ),
                        mask_0f,
                    );
                    let acc1 = _mm512_dpbusd_epi32(
                        _mm512_setzero_si512(),
                        _mm512_permutexvar_epi8(nibs1, lut),
                        a_512,
                    );

                    let s0_0 = d0 * ((ls0_0 - 32) as f32) * a0.d;
                    let s0_1 = d0 * ((ls0_1 - 32) as f32) * a1.d;
                    let s1_0 = d1 * ((ls1_0 - 32) as f32) * a0.d;
                    let s1_1 = d1 * ((ls1_1 - 32) as f32) * a1.d;
                    facc0_a = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(_mm512_castsi512_si256(acc0)),
                        _mm256_set1_ps(s0_0),
                        facc0_a,
                    );
                    facc0_b = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(_mm512_extracti64x4_epi64::<1>(acc0)),
                        _mm256_set1_ps(s0_1),
                        facc0_b,
                    );
                    facc1_a = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(_mm512_castsi512_si256(acc1)),
                        _mm256_set1_ps(s1_0),
                        facc1_a,
                    );
                    facc1_b = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(_mm512_extracti64x4_epi64::<1>(acc1)),
                        _mm256_set1_ps(s1_1),
                        facc1_b,
                    );
                    bias0 += s0_0 * ((128 * a0.sum) as f32) + s0_1 * ((128 * a1.sum) as f32);
                    bias1 += s1_0 * ((128 * a0.sum) as f32) + s1_1 * ((128 * a1.sum) as f32);
                }
            }
            let sum0 = unsafe { hsum_ps_256(_mm256_add_ps(facc0_a, facc0_b)) } - bias0;
            let sum1 = unsafe { hsum_ps_256(_mm256_add_ps(facc1_a, facc1_b)) } - bias1;
            (sum0, sum1)
        }
        QuantType::IQ3_S => {
            let zero256 = _mm256_setzero_si256();
            let mut facc0_a = _mm256_setzero_ps();
            let mut facc1_a = _mm256_setzero_ps();
            let mut facc0_b = _mm256_setzero_ps();
            let mut facc1_b = _mm256_setzero_ps();
            for (bidx, (blk0, blk1)) in w_row0
                .chunks_exact(110)
                .zip(w_row1.chunks_exact(110))
                .enumerate()
            {
                let d_a = f16::from_le_bytes([blk0[0], blk0[1]]).to_f32();
                let qs_a = &blk0[2..66];
                let qh_a = &blk0[66..74];
                let signs_a = &blk0[74..106];
                let scales_a = &blk0[106..110];

                let d_b = f16::from_le_bytes([blk1[0], blk1[1]]).to_f32();
                let qs_b = &blk1[2..66];
                let qh_b = &blk1[66..74];
                let signs_b = &blk1[74..106];
                let scales_b = &blk1[106..110];

                for ib in 0..4 {
                    let a0 = &act[bidx * 8 + ib * 2];
                    let a1 = &act[bidx * 8 + ib * 2 + 1];
                    let a256_0 = unsafe { _mm256_loadu_si256(a0.qs.as_ptr() as *const __m256i) };
                    let a256_1 = unsafe { _mm256_loadu_si256(a1.qs.as_ptr() as *const __m256i) };

                    let qh0_a = qh_a[ib * 2] as usize;
                    let qh1_a = qh_a[ib * 2 + 1] as usize;
                    let qsa0 = &qs_a[ib * 16..ib * 16 + 8];
                    let qsa1 = &qs_a[ib * 16 + 8..ib * 16 + 16];
                    let mut g0a = [0u32; 8];
                    let mut g1a = [0u32; 8];
                    for l in 0..4 {
                        g0a[2 * l] = IQ3S_GRID[(qsa0[2 * l] as usize) | ((qh0_a << (8 - 2 * l)) & 256)];
                        g0a[2 * l + 1] = IQ3S_GRID[(qsa0[2 * l + 1] as usize) | ((qh0_a << (7 - 2 * l)) & 256)];
                        g1a[2 * l] = IQ3S_GRID[(qsa1[2 * l] as usize) | ((qh1_a << (8 - 2 * l)) & 256)];
                        g1a[2 * l + 1] = IQ3S_GRID[(qsa1[2 * l + 1] as usize) | ((qh1_a << (7 - 2 * l)) & 256)];
                    }
                    let m0a = u32::from_le_bytes(signs_a[ib * 8..ib * 8 + 4].try_into().unwrap());
                    let m1a = u32::from_le_bytes(signs_a[ib * 8 + 4..ib * 8 + 8].try_into().unwrap());
                    let w512_a = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(unsafe { _mm256_loadu_si256(g0a.as_ptr() as *const __m256i) }),
                        unsafe { _mm256_loadu_si256(g1a.as_ptr() as *const __m256i) },
                    );
                    let a512_a = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_mask_sub_epi8(a256_0, m0a, zero256, a256_0)),
                        _mm256_mask_sub_epi8(a256_1, m1a, zero256, a256_1),
                    );
                    let acc_a = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w512_a, a512_a);
                    let db0_a = d_a * (1 + 2 * (scales_a[ib] & 0x0f) as i32) as f32;
                    let db1_a = d_a * (1 + 2 * (scales_a[ib] >> 4) as i32) as f32;
                    facc0_a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm512_castsi512_si256(acc_a)), _mm256_set1_ps(db0_a * a0.d), facc0_a);
                    facc1_a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm512_extracti64x4_epi64::<1>(acc_a)), _mm256_set1_ps(db1_a * a1.d), facc1_a);

                    let qh0_b = qh_b[ib * 2] as usize;
                    let qh1_b = qh_b[ib * 2 + 1] as usize;
                    let qsb0 = &qs_b[ib * 16..ib * 16 + 8];
                    let qsb1 = &qs_b[ib * 16 + 8..ib * 16 + 16];
                    let mut g0b = [0u32; 8];
                    let mut g1b = [0u32; 8];
                    for l in 0..4 {
                        g0b[2 * l] = IQ3S_GRID[(qsb0[2 * l] as usize) | ((qh0_b << (8 - 2 * l)) & 256)];
                        g0b[2 * l + 1] = IQ3S_GRID[(qsb0[2 * l + 1] as usize) | ((qh0_b << (7 - 2 * l)) & 256)];
                        g1b[2 * l] = IQ3S_GRID[(qsb1[2 * l] as usize) | ((qh1_b << (8 - 2 * l)) & 256)];
                        g1b[2 * l + 1] = IQ3S_GRID[(qsb1[2 * l + 1] as usize) | ((qh1_b << (7 - 2 * l)) & 256)];
                    }
                    let m0b = u32::from_le_bytes(signs_b[ib * 8..ib * 8 + 4].try_into().unwrap());
                    let m1b = u32::from_le_bytes(signs_b[ib * 8 + 4..ib * 8 + 8].try_into().unwrap());
                    let w512_b = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(unsafe { _mm256_loadu_si256(g0b.as_ptr() as *const __m256i) }),
                        unsafe { _mm256_loadu_si256(g1b.as_ptr() as *const __m256i) },
                    );
                    let a512_b = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_mask_sub_epi8(a256_0, m0b, zero256, a256_0)),
                        _mm256_mask_sub_epi8(a256_1, m1b, zero256, a256_1),
                    );
                    let acc_b = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w512_b, a512_b);
                    let db0_b = d_b * (1 + 2 * (scales_b[ib] & 0x0f) as i32) as f32;
                    let db1_b = d_b * (1 + 2 * (scales_b[ib] >> 4) as i32) as f32;
                    facc0_b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm512_castsi512_si256(acc_b)), _mm256_set1_ps(db0_b * a0.d), facc0_b);
                    facc1_b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm512_extracti64x4_epi64::<1>(acc_b)), _mm256_set1_ps(db1_b * a1.d), facc1_b);
                }
            }
            (
                unsafe { hsum_ps_256(_mm256_add_ps(facc0_a, facc1_a)) },
                unsafe { hsum_ps_256(_mm256_add_ps(facc0_b, facc1_b)) },
            )
        }
        QuantType::IQ3_XXS => {
            let zero256 = _mm256_setzero_si256();
            let mut facc0_a = _mm256_setzero_ps();
            let mut facc1_a = _mm256_setzero_ps();
            let mut facc0_b = _mm256_setzero_ps();
            let mut facc1_b = _mm256_setzero_ps();
            for (bidx, (blk0, blk1)) in w_row0
                .chunks_exact(98)
                .zip(w_row1.chunks_exact(98))
                .enumerate()
            {
                let d_a = f16::from_le_bytes([blk0[0], blk0[1]]).to_f32();
                let qs_a = &blk0[2..66];
                let sas_a = &blk0[66..98];

                let d_b = f16::from_le_bytes([blk1[0], blk1[1]]).to_f32();
                let qs_b = &blk1[2..66];
                let sas_b = &blk1[66..98];

                for pair in 0..4 {
                    let ib0 = pair * 2;
                    let ib1 = ib0 + 1;
                    let a0 = &act[bidx * 8 + ib0];
                    let a1 = &act[bidx * 8 + ib1];
                    let a256_0 = unsafe { _mm256_loadu_si256(a0.qs.as_ptr() as *const __m256i) };
                    let a256_1 = unsafe { _mm256_loadu_si256(a1.qs.as_ptr() as *const __m256i) };

                    let aux0a = u32::from_le_bytes(sas_a[4 * ib0..4 * ib0 + 4].try_into().unwrap());
                    let aux1a = u32::from_le_bytes(sas_a[4 * ib1..4 * ib1 + 4].try_into().unwrap());
                    let q0a = &qs_a[ib0 * 8..ib0 * 8 + 8];
                    let q1a = &qs_a[ib1 * 8..ib1 * 8 + 8];
                    let mut g0a = [0u32; 8];
                    let mut g1a = [0u32; 8];
                    let mut s0a = [0u8; 4];
                    let mut s1a = [0u8; 4];
                    for l in 0..4 {
                        s0a[l] = KSIGNS_IQ2XS[((aux0a >> (7 * l)) & 127) as usize];
                        s1a[l] = KSIGNS_IQ2XS[((aux1a >> (7 * l)) & 127) as usize];
                        g0a[2 * l] = IQ3XXS_GRID[q0a[2 * l] as usize];
                        g0a[2 * l + 1] = IQ3XXS_GRID[q0a[2 * l + 1] as usize];
                        g1a[2 * l] = IQ3XXS_GRID[q1a[2 * l] as usize];
                        g1a[2 * l + 1] = IQ3XXS_GRID[q1a[2 * l + 1] as usize];
                    }
                    let w512_a = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(unsafe { _mm256_loadu_si256(g0a.as_ptr() as *const __m256i) }),
                        unsafe { _mm256_loadu_si256(g1a.as_ptr() as *const __m256i) },
                    );
                    let a512_a = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_mask_sub_epi8(a256_0, u32::from_le_bytes(s0a), zero256, a256_0)),
                        _mm256_mask_sub_epi8(a256_1, u32::from_le_bytes(s1a), zero256, a256_1),
                    );
                    let acc_a = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w512_a, a512_a);
                    let db0_a = d_a * (0.5 + ((aux0a >> 28) as f32)) * 0.5;
                    let db1_a = d_a * (0.5 + ((aux1a >> 28) as f32)) * 0.5;
                    facc0_a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm512_castsi512_si256(acc_a)), _mm256_set1_ps(db0_a * a0.d), facc0_a);
                    facc1_a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm512_extracti64x4_epi64::<1>(acc_a)), _mm256_set1_ps(db1_a * a1.d), facc1_a);

                    let aux0b = u32::from_le_bytes(sas_b[4 * ib0..4 * ib0 + 4].try_into().unwrap());
                    let aux1b = u32::from_le_bytes(sas_b[4 * ib1..4 * ib1 + 4].try_into().unwrap());
                    let q0b = &qs_b[ib0 * 8..ib0 * 8 + 8];
                    let q1b = &qs_b[ib1 * 8..ib1 * 8 + 8];
                    let mut g0b = [0u32; 8];
                    let mut g1b = [0u32; 8];
                    let mut s0b = [0u8; 4];
                    let mut s1b = [0u8; 4];
                    for l in 0..4 {
                        s0b[l] = KSIGNS_IQ2XS[((aux0b >> (7 * l)) & 127) as usize];
                        s1b[l] = KSIGNS_IQ2XS[((aux1b >> (7 * l)) & 127) as usize];
                        g0b[2 * l] = IQ3XXS_GRID[q0b[2 * l] as usize];
                        g0b[2 * l + 1] = IQ3XXS_GRID[q0b[2 * l + 1] as usize];
                        g1b[2 * l] = IQ3XXS_GRID[q1b[2 * l] as usize];
                        g1b[2 * l + 1] = IQ3XXS_GRID[q1b[2 * l + 1] as usize];
                    }
                    let w512_b = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(unsafe { _mm256_loadu_si256(g0b.as_ptr() as *const __m256i) }),
                        unsafe { _mm256_loadu_si256(g1b.as_ptr() as *const __m256i) },
                    );
                    let a512_b = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_mask_sub_epi8(a256_0, u32::from_le_bytes(s0b), zero256, a256_0)),
                        _mm256_mask_sub_epi8(a256_1, u32::from_le_bytes(s1b), zero256, a256_1),
                    );
                    let acc_b = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w512_b, a512_b);
                    let db0_b = d_b * (0.5 + ((aux0b >> 28) as f32)) * 0.5;
                    let db1_b = d_b * (0.5 + ((aux1b >> 28) as f32)) * 0.5;
                    facc0_b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm512_castsi512_si256(acc_b)), _mm256_set1_ps(db0_b * a0.d), facc0_b);
                    facc1_b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm512_extracti64x4_epi64::<1>(acc_b)), _mm256_set1_ps(db1_b * a1.d), facc1_b);
                }
            }
            (
                unsafe { hsum_ps_256(_mm256_add_ps(facc0_a, facc1_a)) },
                unsafe { hsum_ps_256(_mm256_add_ps(facc0_b, facc1_b)) },
            )
        }
        QuantType::IQ2_S => {
            let zero256 = _mm256_setzero_si256();
            let mut facc0_a = _mm256_setzero_ps();
            let mut facc1_a = _mm256_setzero_ps();
            let mut facc0_b = _mm256_setzero_ps();
            let mut facc1_b = _mm256_setzero_ps();
            for (bidx, (blk0, blk1)) in w_row0
                .chunks_exact(82)
                .zip(w_row1.chunks_exact(82))
                .enumerate()
            {
                let d_a = f16::from_le_bytes([blk0[0], blk0[1]]).to_f32();
                let qs_a = &blk0[2..34];
                let sg_a = &blk0[34..66];
                let qh_a = &blk0[66..74];
                let sc_a = &blk0[74..82];

                let d_b = f16::from_le_bytes([blk1[0], blk1[1]]).to_f32();
                let qs_b = &blk1[2..34];
                let sg_b = &blk1[34..66];
                let qh_b = &blk1[66..74];
                let sc_b = &blk1[74..82];

                for pair in 0..4 {
                    let ib0 = pair * 2;
                    let ib1 = ib0 + 1;
                    let a0 = &act[bidx * 8 + ib0];
                    let a1 = &act[bidx * 8 + ib1];
                    let a256_0 = unsafe { _mm256_loadu_si256(a0.qs.as_ptr() as *const __m256i) };
                    let a256_1 = unsafe { _mm256_loadu_si256(a1.qs.as_ptr() as *const __m256i) };

                    let mut g0a = [0u64; 4];
                    let mut g1a = [0u64; 4];
                    for l in 0..4 {
                        g0a[l] = IQ2S_GRID[(qs_a[ib0 * 4 + l] as usize) | (((qh_a[ib0] as usize) << (8 - 2 * l)) & 0x300)];
                        g1a[l] = IQ2S_GRID[(qs_a[ib1 * 4 + l] as usize) | (((qh_a[ib1] as usize) << (8 - 2 * l)) & 0x300)];
                    }
                    let m0a = u32::from_le_bytes(sg_a[ib0 * 4..ib0 * 4 + 4].try_into().unwrap());
                    let m1a = u32::from_le_bytes(sg_a[ib1 * 4..ib1 * 4 + 4].try_into().unwrap());
                    let w512_a = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(unsafe { _mm256_loadu_si256(g0a.as_ptr() as *const __m256i) }),
                        unsafe { _mm256_loadu_si256(g1a.as_ptr() as *const __m256i) },
                    );
                    let a512_a = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_mask_sub_epi8(a256_0, m0a, zero256, a256_0)),
                        _mm256_mask_sub_epi8(a256_1, m1a, zero256, a256_1),
                    );
                    let acc_a = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w512_a, a512_a);
                    let s00_a = a0.d * (d_a * (0.5 + ((sc_a[ib0] & 0x0f) as f32)) * 0.25);
                    let s10_a = a0.d * (d_a * (0.5 + ((sc_a[ib0] >> 4) as f32)) * 0.25);
                    let s01_a = a1.d * (d_a * (0.5 + ((sc_a[ib1] & 0x0f) as f32)) * 0.25);
                    let s11_a = a1.d * (d_a * (0.5 + ((sc_a[ib1] >> 4) as f32)) * 0.25);
                    let vsc0_a = _mm256_setr_m128(_mm_set1_ps(s00_a), _mm_set1_ps(s10_a));
                    let vsc1_a = _mm256_setr_m128(_mm_set1_ps(s01_a), _mm_set1_ps(s11_a));
                    facc0_a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm512_castsi512_si256(acc_a)), vsc0_a, facc0_a);
                    facc1_a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm512_extracti64x4_epi64::<1>(acc_a)), vsc1_a, facc1_a);

                    let mut g0b = [0u64; 4];
                    let mut g1b = [0u64; 4];
                    for l in 0..4 {
                        g0b[l] = IQ2S_GRID[(qs_b[ib0 * 4 + l] as usize) | (((qh_b[ib0] as usize) << (8 - 2 * l)) & 0x300)];
                        g1b[l] = IQ2S_GRID[(qs_b[ib1 * 4 + l] as usize) | (((qh_b[ib1] as usize) << (8 - 2 * l)) & 0x300)];
                    }
                    let m0b = u32::from_le_bytes(sg_b[ib0 * 4..ib0 * 4 + 4].try_into().unwrap());
                    let m1b = u32::from_le_bytes(sg_b[ib1 * 4..ib1 * 4 + 4].try_into().unwrap());
                    let w512_b = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(unsafe { _mm256_loadu_si256(g0b.as_ptr() as *const __m256i) }),
                        unsafe { _mm256_loadu_si256(g1b.as_ptr() as *const __m256i) },
                    );
                    let a512_b = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_mask_sub_epi8(a256_0, m0b, zero256, a256_0)),
                        _mm256_mask_sub_epi8(a256_1, m1b, zero256, a256_1),
                    );
                    let acc_b = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w512_b, a512_b);
                    let s00_b = a0.d * (d_b * (0.5 + ((sc_b[ib0] & 0x0f) as f32)) * 0.25);
                    let s10_b = a0.d * (d_b * (0.5 + ((sc_b[ib0] >> 4) as f32)) * 0.25);
                    let s01_b = a1.d * (d_b * (0.5 + ((sc_b[ib1] & 0x0f) as f32)) * 0.25);
                    let s11_b = a1.d * (d_b * (0.5 + ((sc_b[ib1] >> 4) as f32)) * 0.25);
                    let vsc0_b = _mm256_setr_m128(_mm_set1_ps(s00_b), _mm_set1_ps(s10_b));
                    let vsc1_b = _mm256_setr_m128(_mm_set1_ps(s01_b), _mm_set1_ps(s11_b));
                    facc0_b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm512_castsi512_si256(acc_b)), vsc0_b, facc0_b);
                    facc1_b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm512_extracti64x4_epi64::<1>(acc_b)), vsc1_b, facc1_b);
                }
            }
            (
                unsafe { hsum_ps_256(_mm256_add_ps(facc0_a, facc1_a)) },
                unsafe { hsum_ps_256(_mm256_add_ps(facc0_b, facc1_b)) },
            )
        }
        QuantType::IQ2_XXS => {
            let zero256 = _mm256_setzero_si256();
            let mut facc0_a = _mm256_setzero_ps();
            let mut facc1_a = _mm256_setzero_ps();
            let mut facc0_b = _mm256_setzero_ps();
            let mut facc1_b = _mm256_setzero_ps();
            for (bidx, (blk0, blk1)) in w_row0
                .chunks_exact(66)
                .zip(w_row1.chunks_exact(66))
                .enumerate()
            {
                let d_a = f16::from_le_bytes([blk0[0], blk0[1]]).to_f32();
                let qs_a = &blk0[2..66];
                let d_b = f16::from_le_bytes([blk1[0], blk1[1]]).to_f32();
                let qs_b = &blk1[2..66];

                for pair in 0..4 {
                    let ib0 = pair * 2;
                    let ib1 = ib0 + 1;
                    let a0 = &act[bidx * 8 + ib0];
                    let a1 = &act[bidx * 8 + ib1];
                    let a256_0 = unsafe { _mm256_loadu_si256(a0.qs.as_ptr() as *const __m256i) };
                    let a256_1 = unsafe { _mm256_loadu_si256(a1.qs.as_ptr() as *const __m256i) };

                    let aux0_0a = u32::from_le_bytes(qs_a[ib0 * 8..ib0 * 8 + 4].try_into().unwrap());
                    let aux1_0a = u32::from_le_bytes(qs_a[ib0 * 8 + 4..ib0 * 8 + 8].try_into().unwrap());
                    let aux0_1a = u32::from_le_bytes(qs_a[ib1 * 8..ib1 * 8 + 4].try_into().unwrap());
                    let aux1_1a = u32::from_le_bytes(qs_a[ib1 * 8 + 4..ib1 * 8 + 8].try_into().unwrap());
                    let aux8_0a = aux0_0a.to_le_bytes();
                    let aux8_1a = aux0_1a.to_le_bytes();
                    let mut g0a = [0u64; 4];
                    let mut g1a = [0u64; 4];
                    let mut sb0a = [0u8; 4];
                    let mut sb1a = [0u8; 4];
                    for l in 0..4 {
                        g0a[l] = IQ2XXS_GRID[aux8_0a[l] as usize];
                        g1a[l] = IQ2XXS_GRID[aux8_1a[l] as usize];
                        sb0a[l] = KSIGNS_IQ2XS[((aux1_0a >> (7 * l)) & 127) as usize];
                        sb1a[l] = KSIGNS_IQ2XS[((aux1_1a >> (7 * l)) & 127) as usize];
                    }
                    let m0a = u32::from_le_bytes(sb0a);
                    let m1a = u32::from_le_bytes(sb1a);
                    let w512_a = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(unsafe { _mm256_loadu_si256(g0a.as_ptr() as *const __m256i) }),
                        unsafe { _mm256_loadu_si256(g1a.as_ptr() as *const __m256i) },
                    );
                    let a512_a = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_mask_sub_epi8(a256_0, m0a, zero256, a256_0)),
                        _mm256_mask_sub_epi8(a256_1, m1a, zero256, a256_1),
                    );
                    let acc_a = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w512_a, a512_a);
                    let db0_a = d_a * (0.5 + ((aux1_0a >> 28) as f32)) * 0.25;
                    let db1_a = d_a * (0.5 + ((aux1_1a >> 28) as f32)) * 0.25;
                    facc0_a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm512_castsi512_si256(acc_a)), _mm256_set1_ps(db0_a * a0.d), facc0_a);
                    facc1_a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm512_extracti64x4_epi64::<1>(acc_a)), _mm256_set1_ps(db1_a * a1.d), facc1_a);

                    let aux0_0b = u32::from_le_bytes(qs_b[ib0 * 8..ib0 * 8 + 4].try_into().unwrap());
                    let aux1_0b = u32::from_le_bytes(qs_b[ib0 * 8 + 4..ib0 * 8 + 8].try_into().unwrap());
                    let aux0_1b = u32::from_le_bytes(qs_b[ib1 * 8..ib1 * 8 + 4].try_into().unwrap());
                    let aux1_1b = u32::from_le_bytes(qs_b[ib1 * 8 + 4..ib1 * 8 + 8].try_into().unwrap());
                    let aux8_0b = aux0_0b.to_le_bytes();
                    let aux8_1b = aux0_1b.to_le_bytes();
                    let mut g0b = [0u64; 4];
                    let mut g1b = [0u64; 4];
                    let mut sb0b = [0u8; 4];
                    let mut sb1b = [0u8; 4];
                    for l in 0..4 {
                        g0b[l] = IQ2XXS_GRID[aux8_0b[l] as usize];
                        g1b[l] = IQ2XXS_GRID[aux8_1b[l] as usize];
                        sb0b[l] = KSIGNS_IQ2XS[((aux1_0b >> (7 * l)) & 127) as usize];
                        sb1b[l] = KSIGNS_IQ2XS[((aux1_1b >> (7 * l)) & 127) as usize];
                    }
                    let m0b = u32::from_le_bytes(sb0b);
                    let m1b = u32::from_le_bytes(sb1b);
                    let w512_b = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(unsafe { _mm256_loadu_si256(g0b.as_ptr() as *const __m256i) }),
                        unsafe { _mm256_loadu_si256(g1b.as_ptr() as *const __m256i) },
                    );
                    let a512_b = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_mask_sub_epi8(a256_0, m0b, zero256, a256_0)),
                        _mm256_mask_sub_epi8(a256_1, m1b, zero256, a256_1),
                    );
                    let acc_b = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w512_b, a512_b);
                    let db0_b = d_b * (0.5 + ((aux1_0b >> 28) as f32)) * 0.25;
                    let db1_b = d_b * (0.5 + ((aux1_1b >> 28) as f32)) * 0.25;
                    facc0_b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm512_castsi512_si256(acc_b)), _mm256_set1_ps(db0_b * a0.d), facc0_b);
                    facc1_b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm512_extracti64x4_epi64::<1>(acc_b)), _mm256_set1_ps(db1_b * a1.d), facc1_b);
                }
            }
            (
                unsafe { hsum_ps_256(_mm256_add_ps(facc0_a, facc1_a)) },
                unsafe { hsum_ps_256(_mm256_add_ps(facc0_b, facc1_b)) },
            )
        }
        _ => (
            unsafe { vec_dot_q8_avx512_vnni(qt, w_row0, act) },
            unsafe { vec_dot_q8_avx512_vnni(qt, w_row1, act) },
        ),
    }
}

/// Parallel quantized row-major GEMV: `out[r] = dot(w[r], x)` for `r in 0..n_rows`.
pub fn gemv_quant_row_major(
    qt: QuantType,
    weights: &[u8],
    n_rows: usize,
    n_cols: usize,
    x: &[f32],
    pool: &PinnedPool,
    out: &mut [f32],
) {
    assert_eq!(x.len(), n_cols);
    assert_eq!(out.len(), n_rows);
    let rb = qt.row_bytes(n_cols);
    assert!(weights.len() >= n_rows * rb);

    let out_addr = out.as_mut_ptr() as usize;
    let w_addr = weights.as_ptr() as usize;
    let x_addr = x.as_ptr() as usize;

    pool.dispatch(n_rows, |r| {
        let row = unsafe { std::slice::from_raw_parts((w_addr as *const u8).add(r * rb), rb) };
        let xv = unsafe { std::slice::from_raw_parts(x_addr as *const f32, n_cols) };
        let val = vec_dot(qt, row, xv);
        unsafe { *((out_addr as *mut f32).add(r)) = val };
    });
}

#[inline(always)]
fn eval_swiglu(gate: f32, up: f32, swiglu_limit: f32) -> f32 {
    let (g, u) = if swiglu_limit > 0.0 {
        (gate.min(swiglu_limit), up.clamp(-swiglu_limit, swiglu_limit))
    } else {
        (gate, up)
    };
    (g / (1.0 + (-g).exp())) * u
}

#[inline(always)]
fn eval_swiglu_ct<const CLAMPED: bool>(gate: f32, up: f32, swiglu_limit: f32) -> f32 {
    if CLAMPED {
        eval_swiglu(gate, up, swiglu_limit)
    } else {
        (gate / (1.0 + (-gate).exp())) * up
    }
}

/// Parallel CPU top-k routed MoE FFN (`(silu(gate · x) * (up · x)) · down`, accumulated across `expert_ids`).
/// Quantizes activations once (`BlockQ8F`), executes Zen 4 AVX-512 VNNI dots over balanced row tiles.
#[allow(clippy::too_many_arguments)]
pub fn moe_ffn_cpu(
    x: &[f32],
    expert_ids: &[usize],
    expert_weights: &[f32],
    qt_gate: QuantType,
    w_gate: &[u8],
    qt_up: QuantType,
    w_up: &[u8],
    qt_down: QuantType,
    w_down: &[u8],
    n_embd: usize,
    n_ff: usize,
    pool: &PinnedPool,
    out: &mut [f32],
) {
    moe_ffn_cpu_clamped(
        x,
        expert_ids,
        expert_weights,
        qt_gate,
        w_gate,
        qt_up,
        w_up,
        qt_down,
        w_down,
        n_embd,
        n_ff,
        pool,
        out,
        0.0,
    );
}

/// Parallel CPU top-k routed MoE FFN with optional pre-activation SwiGLU clamping (`swiglu_limit > 0.0`).
#[allow(clippy::too_many_arguments)]
pub fn moe_ffn_cpu_clamped(
    x: &[f32],
    expert_ids: &[usize],
    expert_weights: &[f32],
    qt_gate: QuantType,
    w_gate: &[u8],
    qt_up: QuantType,
    w_up: &[u8],
    qt_down: QuantType,
    w_down: &[u8],
    n_embd: usize,
    n_ff: usize,
    pool: &PinnedPool,
    out: &mut [f32],
    swiglu_limit: f32,
) {
    assert_eq!(x.len(), n_embd);
    assert_eq!(out.len(), n_embd);
    assert_eq!(expert_ids.len(), expert_weights.len());
    let top_k = expert_ids.len();
    if top_k == 0 {
        out.fill(0.0);
        return;
    }

    let x_q8 = quantize_q8_f32(x);
    let grb = qt_gate.row_bytes(n_embd);
    let urb = qt_up.row_bytes(n_embd);
    let drb = qt_down.row_bytes(n_ff);
    let gate_exp_bytes = n_ff * grb;
    let up_exp_bytes = n_ff * urb;
    let down_exp_bytes = n_embd * drb;

    let mut hiddens = vec![0.0f32; top_k * n_ff];
    let h_addr = hiddens.as_mut_ptr() as usize;
    let xq_addr = x_q8.as_ptr() as usize;
    let xq_len = x_q8.len();
    let g_addr = w_gate.as_ptr() as usize;
    let u_addr = w_up.as_ptr() as usize;
    let d_addr = w_down.as_ptr() as usize;
    let out_addr = out.as_mut_ptr() as usize;

    // Phase 1: parallel gate+up across `top_k * 8` tiles (10 * 8 = 80 tasks of 80 rows)
    let gu_tiles = 8usize;
    let gu_chunk = n_ff.div_ceil(gu_tiles);
    pool.dispatch(top_k * gu_tiles, |task| {
        let k = task / gu_tiles;
        let tile = task % gu_tiles;
        let r_start = tile * gu_chunk;
        let r_end = (r_start + gu_chunk).min(n_ff);
        if r_start >= r_end {
            return;
        }
        let exp = expert_ids[k];
        let xq = unsafe { std::slice::from_raw_parts(xq_addr as *const BlockQ8F, xq_len) };
        let g_exp = unsafe {
            std::slice::from_raw_parts((g_addr as *const u8).add(exp * gate_exp_bytes), gate_exp_bytes)
        };
        let u_exp = unsafe {
            std::slice::from_raw_parts((u_addr as *const u8).add(exp * up_exp_bytes), up_exp_bytes)
        };
        let dst = unsafe {
            std::slice::from_raw_parts_mut((h_addr as *mut f32).add(k * n_ff), n_ff)
        };
        for r in r_start..r_end {
            let g = vec_dot_q8_fast(qt_gate, &g_exp[r * grb..(r + 1) * grb], xq);
            let u = vec_dot_q8_fast(qt_up, &u_exp[r * urb..(r + 1) * urb], xq);
            dst[r] = eval_swiglu(g, u, swiglu_limit);
        }
    });

    // Quantize each active hidden slice once (`n_ff = 640` => 20 BlockQ8F blocks/expert)
    let h_blocks_per_exp = n_ff / 32;
    let mut h_q8 = Vec::with_capacity(top_k * h_blocks_per_exp);
    for k in 0..top_k {
        h_q8.extend_from_slice(&quantize_q8_f32(&hiddens[k * n_ff..(k + 1) * n_ff]));
    }
    let hq_addr = h_q8.as_ptr() as usize;

    // Phase 2: parallel down projection across 16 output row tiles (160 rows each) using AVX-512 VNNI
    let down_tiles = 16usize;
    let down_chunk = n_embd.div_ceil(down_tiles);
    let ids_addr = expert_ids.as_ptr() as usize;
    let wts_addr = expert_weights.as_ptr() as usize;
    pool.dispatch(down_tiles, |tile| {
        let r_start = tile * down_chunk;
        let r_end = (r_start + down_chunk).min(n_embd);
        if r_start >= r_end {
            return;
        }
        let eids = unsafe { std::slice::from_raw_parts(ids_addr as *const usize, top_k) };
        let ewts = unsafe { std::slice::from_raw_parts(wts_addr as *const f32, top_k) };
        let hq_all = unsafe { std::slice::from_raw_parts(hq_addr as *const BlockQ8F, top_k * h_blocks_per_exp) };
        let o_sl = unsafe { std::slice::from_raw_parts_mut(out_addr as *mut f32, n_embd) };

        for r in r_start..r_end {
            let mut acc = 0.0f32;
            for k in 0..top_k {
                let exp = eids[k];
                let d_row = unsafe {
                    std::slice::from_raw_parts(
                        (d_addr as *const u8).add(exp * down_exp_bytes + r * drb),
                        drb,
                    )
                };
                acc += ewts[k]
                    * vec_dot_q8_fast(
                        qt_down,
                        d_row,
                        &hq_all[k * h_blocks_per_exp..(k + 1) * h_blocks_per_exp],
                    );
            }
            o_sl[r] = acc;
        }
    });
}

/// Batched CPU MoE FFN grouping tokens by unique expert ID so each active expert matrix streams once per chunk.
#[allow(clippy::too_many_arguments)]
pub fn moe_ffn_cpu_batch(
    x_all: &[f32],
    expert_ids_all: &[i32],
    expert_weights_all: &[f32],
    nt: usize,
    top_k: usize,
    qt_gate: QuantType,
    w_gate: &[u8],
    qt_up: QuantType,
    w_up: &[u8],
    qt_down: QuantType,
    w_down: &[u8],
    n_embd: usize,
    n_ff: usize,
    pool: &PinnedPool,
    out_all: &mut [f32],
) {
    assert_eq!(x_all.len(), nt * n_embd);
    assert_eq!(out_all.len(), nt * n_embd);
    assert_eq!(expert_ids_all.len(), nt * top_k);
    assert_eq!(expert_weights_all.len(), nt * top_k);

    if nt == 0 {
        return;
    }
    if nt == 1 {
        let ids: Vec<usize> = expert_ids_all.iter().map(|&id| id as usize).collect();
        moe_ffn_cpu(
            x_all,
            &ids,
            expert_weights_all,
            qt_gate,
            w_gate,
            qt_up,
            w_up,
            qt_down,
            w_down,
            n_embd,
            n_ff,
            pool,
            out_all,
        );
        return;
    }

    // 1. Quantize all `nt` input tokens to BlockQ8F once.
    let x_blocks = n_embd / 32;
    let mut x_q8 = Vec::with_capacity(nt * x_blocks);
    for t in 0..nt {
        x_q8.extend_from_slice(&quantize_q8_f32(&x_all[t * n_embd..(t + 1) * n_embd]));
    }

    // 2. Group active (token_t, slot_k) assignments by `expert_id` so each expert loads once across batch tokens.
    let mut groups: std::collections::BTreeMap<usize, Vec<(usize, usize)>> =
        std::collections::BTreeMap::new();
    for t in 0..nt {
        for k in 0..top_k {
            let slot = t * top_k + k;
            let exp = expert_ids_all[slot] as usize;
            groups.entry(exp).or_default().push((t, slot));
        }
    }
    let grouped: Vec<(usize, Vec<(usize, usize)>)> = groups.into_iter().collect();
    let n_groups = grouped.len();

    let h_blocks = n_ff / 32;
    let mut h_q8_slots = vec![
        BlockQ8F {
            d: 0.0,
            sum: 0,
            qs: [0; 32],
        };
        nt * top_k * h_blocks
    ];

    let grb = qt_gate.row_bytes(n_embd);
    let urb = qt_up.row_bytes(n_embd);
    let drb = qt_down.row_bytes(n_ff);
    let gate_exp_bytes = n_ff * grb;
    let up_exp_bytes = n_ff * urb;
    let down_exp_bytes = n_embd * drb;

    let xq_addr = x_q8.as_ptr() as usize;
    let hq_addr = h_q8_slots.as_mut_ptr() as usize;
    let g_addr = w_gate.as_ptr() as usize;
    let u_addr = w_up.as_ptr() as usize;
    let d_addr = w_down.as_ptr() as usize;

    // Phase 1: stream each active unique expert's gate+up rows ONCE across all routed tokens in parallel!
    pool.dispatch(n_groups, |gi| {
        let (exp, ref pairs) = grouped[gi];
        let g_exp = unsafe {
            std::slice::from_raw_parts((g_addr as *const u8).add(exp * gate_exp_bytes), gate_exp_bytes)
        };
        let u_exp = unsafe {
            std::slice::from_raw_parts((u_addr as *const u8).add(exp * up_exp_bytes), up_exp_bytes)
        };
        let xq_all = unsafe { std::slice::from_raw_parts(xq_addr as *const BlockQ8F, nt * x_blocks) };

        let m = pairs.len();
        let mut hidden_bufs = vec![0.0f32; m * n_ff];
        for r in 0..n_ff {
            let gr = &g_exp[r * grb..(r + 1) * grb];
            let ur = &u_exp[r * urb..(r + 1) * urb];
            for (mi, &(t, _)) in pairs.iter().enumerate() {
                let xq = &xq_all[t * x_blocks..(t + 1) * x_blocks];
                let g = vec_dot_q8_fast(qt_gate, gr, xq);
                let u = vec_dot_q8_fast(qt_up, ur, xq);
                let silu_g = g / (1.0 + (-g).exp());
                hidden_bufs[mi * n_ff + r] = silu_g * u;
            }
        }
        for (mi, &(_, slot)) in pairs.iter().enumerate() {
            let q = quantize_q8_f32(&hidden_bufs[mi * n_ff..(mi + 1) * n_ff]);
            let dst = unsafe {
                std::slice::from_raw_parts_mut((hq_addr as *mut BlockQ8F).add(slot * h_blocks), h_blocks)
            };
            dst.copy_from_slice(&q);
        }
    });

    // Phase 2: stream each active unique expert's down projection once across its routed tokens, accumulate safely.
    let mut group_outputs: Vec<Vec<(usize, Vec<f32>)>> = grouped
        .iter()
        .map(|(_, pairs)| pairs.iter().map(|&(t, _)| (t, vec![0.0f32; n_embd])).collect())
        .collect();
    let go_addr = group_outputs.as_mut_ptr() as usize;
    let wts_addr = expert_weights_all.as_ptr() as usize;

    pool.dispatch(n_groups, |gi| {
        let (exp, ref pairs) = grouped[gi];
        let d_exp = unsafe {
            std::slice::from_raw_parts((d_addr as *const u8).add(exp * down_exp_bytes), down_exp_bytes)
        };
        let hq_all =
            unsafe { std::slice::from_raw_parts(hq_addr as *const BlockQ8F, nt * top_k * h_blocks) };
        let ewts = unsafe { std::slice::from_raw_parts(wts_addr as *const f32, nt * top_k) };
        let outs_mut = unsafe { &mut *(go_addr as *mut Vec<(usize, Vec<f32>)>).add(gi) };

        for r in 0..n_embd {
            let dr = &d_exp[r * drb..(r + 1) * drb];
            for (mi, &(_, slot)) in pairs.iter().enumerate() {
                let hq = &hq_all[slot * h_blocks..(slot + 1) * h_blocks];
                outs_mut[mi].1[r] = ewts[slot] * vec_dot_q8_fast(qt_down, dr, hq);
            }
        }
    });

    out_all.fill(0.0);
    for go in group_outputs {
        for (t, vec_t) in go {
            let dst = &mut out_all[t * n_embd..(t + 1) * n_embd];
            for i in 0..n_embd {
                dst[i] += vec_t[i];
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertRankEntry {
    pub layer: u16,
    pub expert: u16,
}

/// Load ranked `(layer, expert)` residency order from AI-Rig's `AREX` table (`v1` fixed `n_layers*n_experts`, `v2` variable `n_entries`).
pub fn load_expert_rank_table_header(
    path: &std::path::Path,
) -> std::io::Result<(u32, usize, usize, Vec<ExpertRankEntry>)> {
    let bytes = std::fs::read(path)?;
    if bytes.len() < 16 || (&bytes[0..4] != b"AREX" && &bytes[0..4] != b"FGEX") {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "Invalid AREX expert rank table header",
        ));
    }
    let ver = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    let n_layers = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let field3 = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let n_entries = match ver {
        1 => n_layers * field3,
        2 => field3,
        _ => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Unsupported AREX version {ver}"),
            ));
        }
    };
    let expected = 16 + n_entries * 4;
    if bytes.len() != expected {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("AREX length {} != expected {expected}", bytes.len()),
        ));
    }
    let mut out = Vec::with_capacity(n_entries);
    for chunk in bytes[16..].chunks_exact(4) {
        out.push(ExpertRankEntry {
            layer: u16::from_le_bytes([chunk[0], chunk[1]]),
            expert: u16::from_le_bytes([chunk[2], chunk[3]]),
        });
    }
    Ok((ver, n_layers, field3, out))
}

pub fn load_expert_rank_table(path: &std::path::Path) -> std::io::Result<Vec<ExpertRankEntry>> {
    load_expert_rank_table_header(path).map(|(_, _, _, v)| v)
}

/// Write ranked `(layer, expert)` residency order (`AREX` v1 when `entries.len() == n_layers * n_experts`, `v2` otherwise).
pub fn save_expert_rank_table(
    path: &std::path::Path,
    n_layers: usize,
    n_experts: usize,
    entries: &[ExpertRankEntry],
) -> std::io::Result<()> {
    let (ver, field3) = if entries.len() == n_layers * n_experts {
        (1u32, n_experts as u32)
    } else {
        (2u32, entries.len() as u32)
    };
    let mut out = Vec::with_capacity(16 + entries.len() * 4);
    out.extend_from_slice(b"AREX");
    out.extend_from_slice(&ver.to_le_bytes());
    out.extend_from_slice(&(n_layers as u32).to_le_bytes());
    out.extend_from_slice(&field3.to_le_bytes());
    for e in entries {
        out.extend_from_slice(&e.layer.to_le_bytes());
        out.extend_from_slice(&e.expert.to_le_bytes());
    }
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, out)
}

#[derive(Default)]
struct MissScratch {
    counts: Vec<u16>,
    unique_exps: Vec<usize>,
    active_toks: Vec<usize>,
    exp_to_group: Vec<usize>,
    group_ranges: Vec<(usize, usize)>,
    write_cursor: Vec<usize>,
    flat_pairs: Vec<(usize, f32)>,
    x_q8: Vec<BlockQ8F>,
    hiddens: Vec<f32>,
    h_q8_all: Vec<BlockQ8F>,
    pair_outs: Vec<f32>,
}

thread_local! {
    static MISS_SCRATCH: RefCell<MissScratch> = RefCell::new(MissScratch::default());
    static WORKER_LOCAL_ACC: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

#[inline]
fn advise_hugepage_slice<T>(slice: &mut [T]) {
    let byte_len = std::mem::size_of_val(slice);
    if byte_len >= (2 << 20) {
        let ptr = slice.as_mut_ptr() as usize;
        let page_align = 2 << 20;
        let aligned_start = (ptr + page_align - 1) & !(page_align - 1);
        let end = ptr + byte_len;
        if end > aligned_start {
            unsafe {
                let _ = libc::madvise(
                    aligned_start as *mut libc::c_void,
                    end - aligned_start,
                    libc::MADV_HUGEPAGE,
                );
            }
        }
    }
}

/// Pre-fault and THP-advise CPU MoE thread-local scratch buffers on the host dispatch thread
/// and worker pool so the first large prefill avoids `mmap` page-fault storms and 4 KiB DTLB thrashing.
pub fn prewarm_cpu_moe_scratch(
    max_tokens: usize,
    top_k: usize,
    n_embd: usize,
    n_ff: usize,
    pool: &PinnedPool,
) {
    let max_pairs = max_tokens.saturating_mul(top_k).min(512);
    let x_blocks = n_embd / 32;
    let h_blocks = n_ff / 32;
    MISS_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        let need_x = max_tokens.min(256) * x_blocks;
        let cur_x = sc.x_q8.len();
        if cur_x < need_x {
            sc.x_q8.resize(need_x, ZERO_Q8F);
        }
        let need_h = max_pairs * n_ff;
        let cur_h = sc.hiddens.len();
        if cur_h < need_h {
            sc.hiddens.reserve_exact(need_h - cur_h);
            unsafe {
                let cap = sc.hiddens.capacity();
                let sl = std::slice::from_raw_parts_mut(sc.hiddens.as_mut_ptr(), cap);
                advise_hugepage_slice(sl);
            }
            sc.hiddens.resize(need_h, 0.0);
        }
        let need_hq = max_pairs * h_blocks;
        let cur_hq = sc.h_q8_all.len();
        if cur_hq < need_hq {
            sc.h_q8_all.resize(need_hq, ZERO_Q8F);
        }
        let need_po = max_pairs * n_embd;
        let cur_po = sc.pair_outs.len();
        if cur_po < need_po {
            sc.pair_outs.reserve_exact(need_po - cur_po);
            unsafe {
                let cap = sc.pair_outs.capacity();
                let sl = std::slice::from_raw_parts_mut(sc.pair_outs.as_mut_ptr(), cap);
                advise_hugepage_slice(sl);
            }
            sc.pair_outs.resize(need_po, 0.0);
        }
        let cur_fp = sc.flat_pairs.len();
        if sc.flat_pairs.capacity() < max_pairs {
            sc.flat_pairs.reserve(max_pairs - cur_fp);
        }
    });
    let down_tiles = if pool.num_workers() >= 12 { 64usize } else { 32usize };
    let tile_rows = n_embd.div_ceil(down_tiles);
    let worker_need = tile_rows * max_tokens.min(256);
    let nw = pool.num_workers();
    if nw > 0 && worker_need > 0 {
        pool.dispatch(nw * 4, |_| {
            WORKER_LOCAL_ACC.with(|acc_cell| {
                let mut acc = acc_cell.borrow_mut();
                if acc.len() < worker_need {
                    acc.resize(worker_need, 0.0);
                }
            });
        });
    }
}

#[derive(Clone, Copy)]
pub struct ColdExpertPackRef<'a> {
    pub gate: &'a [u8],
    pub up: &'a [u8],
    pub down: &'a [u8],
    pub exp_to_cold: &'a [i32],
}

#[derive(Clone, Copy)]
struct ColdPackPtrs {
    gate_addr: usize,
    up_addr: usize,
    down_addr: usize,
    e2c_addr: usize,
    e2c_len: usize,
}

impl ColdPackPtrs {
    #[inline(always)]
    unsafe fn lookup_cold_idx(self, exp: usize) -> Option<usize> {
        if exp < self.e2c_len {
            let ci = unsafe { *(self.e2c_addr as *const i32).add(exp) };
            if ci >= 0 {
                return Some(ci as usize);
            }
        }
        None
    }
}

/// Execute ONLY cold-missed `(t, k)` routed experts (`exp_to_gpu_slot[exp] < 0`) on 8 Zen 4 cores using AVX-512 VNNI
/// with zero hot-path heap allocations after warmup.
/// Returns the number of `(t, k)` expert evaluations executed on CPU (`0` => `out_all` zeroed cleanly).
#[allow(clippy::too_many_arguments)]
pub fn moe_ffn_cpu_missed(
    x_all: &[f32],
    expert_ids_all: &[i32],
    expert_weights_all: &[f32],
    exp_to_gpu_slot: &[i32],
    nt: usize,
    top_k: usize,
    qt_gate: QuantType,
    w_gate: &[u8],
    qt_up: QuantType,
    w_up: &[u8],
    qt_down: QuantType,
    w_down: &[u8],
    n_embd: usize,
    n_ff: usize,
    pool: &PinnedPool,
    out_all: &mut [f32],
) -> usize {
    moe_ffn_cpu_missed_ext(
        x_all,
        expert_ids_all,
        expert_weights_all,
        exp_to_gpu_slot,
        nt,
        top_k,
        qt_gate,
        w_gate,
        qt_up,
        w_up,
        qt_down,
        w_down,
        n_embd,
        n_ff,
        pool,
        out_all,
        None,
        None,
    )
}

/// Extended variant supporting pre-quantized `x` rows (`nt * (n_embd / 32)`) and compacted THP cold-expert storage.
#[allow(clippy::too_many_arguments)]
pub fn moe_ffn_cpu_missed_ext(
    x_all: &[f32],
    expert_ids_all: &[i32],
    expert_weights_all: &[f32],
    exp_to_gpu_slot: &[i32],
    nt: usize,
    top_k: usize,
    qt_gate: QuantType,
    w_gate: &[u8],
    qt_up: QuantType,
    w_up: &[u8],
    qt_down: QuantType,
    w_down: &[u8],
    n_embd: usize,
    n_ff: usize,
    pool: &PinnedPool,
    out_all: &mut [f32],
    pre_x_q8: Option<&[BlockQ8F]>,
    cold_pack: Option<ColdExpertPackRef<'_>>,
) -> usize {
    moe_ffn_cpu_missed_ext_impl::<false>(
        x_all,
        expert_ids_all,
        expert_weights_all,
        exp_to_gpu_slot,
        nt,
        top_k,
        qt_gate,
        w_gate,
        qt_up,
        w_up,
        qt_down,
        w_down,
        n_embd,
        n_ff,
        pool,
        out_all,
        pre_x_q8,
        cold_pack,
        0.0,
    )
}

/// Extended variant supporting pre-quantized `x` rows, compacted cold storage, and clamped SwiGLU (`swiglu_limit > 0.0`).
#[allow(clippy::too_many_arguments)]
pub fn moe_ffn_cpu_missed_ext_clamped(
    x_all: &[f32],
    expert_ids_all: &[i32],
    expert_weights_all: &[f32],
    exp_to_gpu_slot: &[i32],
    nt: usize,
    top_k: usize,
    qt_gate: QuantType,
    w_gate: &[u8],
    qt_up: QuantType,
    w_up: &[u8],
    qt_down: QuantType,
    w_down: &[u8],
    n_embd: usize,
    n_ff: usize,
    pool: &PinnedPool,
    out_all: &mut [f32],
    pre_x_q8: Option<&[BlockQ8F]>,
    cold_pack: Option<ColdExpertPackRef<'_>>,
    swiglu_limit: f32,
) -> usize {
    if swiglu_limit > 0.0 {
        moe_ffn_cpu_missed_ext_impl::<true>(
            x_all, expert_ids_all, expert_weights_all, exp_to_gpu_slot, nt, top_k,
            qt_gate, w_gate, qt_up, w_up, qt_down, w_down, n_embd, n_ff, pool, out_all,
            pre_x_q8, cold_pack, swiglu_limit,
        )
    } else {
        moe_ffn_cpu_missed_ext_impl::<false>(
            x_all, expert_ids_all, expert_weights_all, exp_to_gpu_slot, nt, top_k,
            qt_gate, w_gate, qt_up, w_up, qt_down, w_down, n_embd, n_ff, pool, out_all,
            pre_x_q8, cold_pack, 0.0,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn moe_ffn_cpu_missed_ext_impl<const CLAMPED: bool>(
    x_all: &[f32],
    expert_ids_all: &[i32],
    expert_weights_all: &[f32],
    exp_to_gpu_slot: &[i32],
    nt: usize,
    top_k: usize,
    qt_gate: QuantType,
    w_gate: &[u8],
    qt_up: QuantType,
    w_up: &[u8],
    qt_down: QuantType,
    w_down: &[u8],
    n_embd: usize,
    n_ff: usize,
    pool: &PinnedPool,
    out_all: &mut [f32],
    pre_x_q8: Option<&[BlockQ8F]>,
    cold_pack: Option<ColdExpertPackRef<'_>>,
    swiglu_limit: f32,
) -> usize {
    assert_eq!(x_all.len(), nt * n_embd);
    assert_eq!(out_all.len(), nt * n_embd);
    assert_eq!(expert_ids_all.len(), nt * top_k);
    assert_eq!(expert_weights_all.len(), nt * top_k);

    if nt == 0 || top_k == 0 {
        out_all.fill(0.0);
        return 0;
    }

    MISS_SCRATCH.with(|cell| {
        let sc = &mut *cell.borrow_mut();
        let n_experts = exp_to_gpu_slot.len();
        sc.counts.resize(n_experts, 0);
        sc.counts.fill(0);
        sc.unique_exps.clear();
        sc.active_toks.clear();
        let mut missed_count = 0usize;

        for t in 0..nt {
            let mut tok_missed = false;
            for k in 0..top_k {
                let slot = t * top_k + k;
                let exp = expert_ids_all[slot] as usize;
                if exp < n_experts && exp_to_gpu_slot[exp] < 0 {
                    if sc.counts[exp] == 0 {
                        sc.unique_exps.push(exp);
                    }
                    sc.counts[exp] += 1;
                    missed_count += 1;
                    tok_missed = true;
                }
            }
            if tok_missed {
                sc.active_toks.push(t);
            }
        }

        if missed_count == 0 {
            out_all.fill(0.0);
            return 0;
        }

        sc.unique_exps.sort_unstable();
        let n_groups = sc.unique_exps.len();
        sc.exp_to_group.resize(n_experts, 0);
        sc.group_ranges.clear();
        sc.write_cursor.clear();
        let mut off = 0usize;
        for (gi, &exp) in sc.unique_exps.iter().enumerate() {
            sc.exp_to_group[exp] = gi;
            let len = sc.counts[exp] as usize;
            sc.group_ranges.push((off, off + len));
            sc.write_cursor.push(off);
            off += len;
        }

        let nt_active = sc.active_toks.len();
        if nt_active <= 256 && missed_count <= 2560 {
            if nt_active < nt {
                for t in 0..nt {
                    if !sc.active_toks.contains(&t) {
                        out_all[t * n_embd..(t + 1) * n_embd].fill(0.0);
                    }
                }
            }
        } else {
            out_all.fill(0.0);
        }
        sc.flat_pairs.resize(missed_count, (0usize, 0.0f32));
        for (tc, &t) in sc.active_toks.iter().enumerate() {
            for k in 0..top_k {
                let slot = t * top_k + k;
                let exp = expert_ids_all[slot] as usize;
                if exp < n_experts && exp_to_gpu_slot[exp] < 0 {
                    let gi = sc.exp_to_group[exp];
                    let dst = sc.write_cursor[gi];
                    sc.flat_pairs[dst] = (tc, expert_weights_all[slot]);
                    sc.write_cursor[gi] += 1;
                }
            }
        }

        let x_blocks = n_embd / 32;
        let use_pre = pre_x_q8.filter(|pq| pq.len() == nt * x_blocks);
        let (xq_addr, xq_toks_len, sparse_pre) = if let Some(pq) = use_pre {
            (pq.as_ptr() as usize, nt, nt_active != nt)
        } else {
            let need_xq = nt_active * x_blocks;
            if sc.x_q8.len() < need_xq {
                sc.x_q8.resize(need_xq, ZERO_Q8F);
            }
            if nt_active >= 8 {
                let xq_addr = sc.x_q8.as_mut_ptr() as usize;
                let x_addr = x_all.as_ptr() as usize;
                let tok_addr = sc.active_toks.as_ptr() as usize;
                pool.dispatch(nt_active, |tc| {
                    let orig_t = unsafe { *(tok_addr as *const usize).add(tc) };
                    let xs = unsafe { std::slice::from_raw_parts((x_addr as *const f32).add(orig_t * n_embd), n_embd) };
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut((xq_addr as *mut BlockQ8F).add(tc * x_blocks), x_blocks)
                    };
                    quantize_q8_f32_into(xs, dst);
                });
            } else {
                for (tc, &orig_t) in sc.active_toks.iter().enumerate() {
                    quantize_q8_f32_into(
                        &x_all[orig_t * n_embd..(orig_t + 1) * n_embd],
                        &mut sc.x_q8[tc * x_blocks..(tc + 1) * x_blocks],
                    );
                }
            }
            (sc.x_q8.as_ptr() as usize, nt_active, false)
        };

        let grb = qt_gate.row_bytes(n_embd);
        let urb = qt_up.row_bytes(n_embd);
        let drb = qt_down.row_bytes(n_ff);
        let gate_exp_bytes = n_ff * grb;
        let up_exp_bytes = n_ff * urb;
        let down_exp_bytes = n_embd * drb;

        let cp_ptrs = cold_pack.map(|cp| ColdPackPtrs {
            gate_addr: cp.gate.as_ptr() as usize,
            up_addr: cp.up.as_ptr() as usize,
            down_addr: cp.down.as_ptr() as usize,
            e2c_addr: cp.exp_to_cold.as_ptr() as usize,
            e2c_len: cp.exp_to_cold.len(),
        });

        let need_h = missed_count * n_ff;
        if sc.hiddens.len() < need_h {
            sc.hiddens.resize(need_h, 0.0);
        }
        let h_addr = sc.hiddens.as_mut_ptr() as usize;
        let g_addr = w_gate.as_ptr() as usize;
        let u_addr = w_up.as_ptr() as usize;
        let d_addr = w_down.as_ptr() as usize;
        let exp_addr = sc.unique_exps.as_ptr() as usize;
        let range_addr = sc.group_ranges.as_ptr() as usize;
        let pair_addr = sc.flat_pairs.as_ptr() as usize;
        let atok_addr = sc.active_toks.as_ptr() as usize;

        // Phase 1: Gate + Up + SiLU (balanced row tiles using dual-row VNNI when qt_gate == qt_up)
        let target_tiles = if pool.num_workers() >= 12 { 64usize } else { 32usize };
        if n_groups <= target_tiles {
            let gu_tiles = (target_tiles / n_groups.max(1)).clamp(2, 16);
            let gu_chunk = n_ff.div_ceil(gu_tiles);
            pool.dispatch(n_groups * gu_tiles, |task| {
                let gi = task / gu_tiles;
                let tile = task % gu_tiles;
                let r_start = tile * gu_chunk;
                let r_end = (r_start + gu_chunk).min(n_ff);
                if r_start >= r_end {
                    return;
                }
                let exp = unsafe { *(exp_addr as *const usize).add(gi) };
                let (start, end) = unsafe { *(range_addr as *const (usize, usize)).add(gi) };
                let pairs = unsafe { std::slice::from_raw_parts(pair_addr as *const (usize, f32), missed_count) };
                let atoks = unsafe { std::slice::from_raw_parts(atok_addr as *const usize, nt_active) };
                let xq_all = unsafe { std::slice::from_raw_parts(xq_addr as *const BlockQ8F, xq_toks_len * x_blocks) };
                let (g_exp, u_exp) = if let Some(cp) = cp_ptrs
                    && let Some(ci) = unsafe { cp.lookup_cold_idx(exp) }
                {
                    unsafe {
                        (
                            std::slice::from_raw_parts((cp.gate_addr as *const u8).add(ci * gate_exp_bytes), gate_exp_bytes),
                            std::slice::from_raw_parts((cp.up_addr as *const u8).add(ci * up_exp_bytes), up_exp_bytes),
                        )
                    }
                } else {
                    unsafe {
                        (
                            std::slice::from_raw_parts((g_addr as *const u8).add(exp * gate_exp_bytes), gate_exp_bytes),
                            std::slice::from_raw_parts((u_addr as *const u8).add(exp * up_exp_bytes), up_exp_bytes),
                        )
                    }
                };

                for r in r_start..r_end {
                    let gr = &g_exp[r * grb..(r + 1) * grb];
                    let ur = &u_exp[r * urb..(r + 1) * urb];
                    for p in start..end {
                        let tc = pairs[p].0;
                        let x_idx = if sparse_pre { atoks[tc] } else { tc };
                        let xq = &xq_all[x_idx * x_blocks..(x_idx + 1) * x_blocks];
                        let (g, u) = if qt_gate == qt_up {
                            vec_dot2_q8_fast(qt_gate, gr, ur, xq)
                        } else {
                            (
                                vec_dot_q8_fast(qt_gate, gr, xq),
                                vec_dot_q8_fast(qt_up, ur, xq),
                            )
                        };
                        unsafe {
                            *((h_addr as *mut f32).add(p * n_ff + r)) =
                                eval_swiglu_ct::<CLAMPED>(g, u, swiglu_limit)
                        };
                    }
                }
            });
        } else {
            pool.dispatch(n_groups, |gi| {
                let exp = unsafe { *(exp_addr as *const usize).add(gi) };
                let (start, end) = unsafe { *(range_addr as *const (usize, usize)).add(gi) };
                let pairs = unsafe { std::slice::from_raw_parts(pair_addr as *const (usize, f32), missed_count) };
                let atoks = unsafe { std::slice::from_raw_parts(atok_addr as *const usize, nt_active) };
                let xq_all = unsafe { std::slice::from_raw_parts(xq_addr as *const BlockQ8F, xq_toks_len * x_blocks) };
                let (g_exp, u_exp) = if let Some(cp) = cp_ptrs
                    && let Some(ci) = unsafe { cp.lookup_cold_idx(exp) }
                {
                    unsafe {
                        (
                            std::slice::from_raw_parts((cp.gate_addr as *const u8).add(ci * gate_exp_bytes), gate_exp_bytes),
                            std::slice::from_raw_parts((cp.up_addr as *const u8).add(ci * up_exp_bytes), up_exp_bytes),
                        )
                    }
                } else {
                    unsafe {
                        (
                            std::slice::from_raw_parts((g_addr as *const u8).add(exp * gate_exp_bytes), gate_exp_bytes),
                            std::slice::from_raw_parts((u_addr as *const u8).add(exp * up_exp_bytes), up_exp_bytes),
                        )
                    }
                };
                for r in 0..n_ff {
                    let gr = &g_exp[r * grb..(r + 1) * grb];
                    let ur = &u_exp[r * urb..(r + 1) * urb];
                    for p in start..end {
                        let tc = pairs[p].0;
                        let x_idx = if sparse_pre { atoks[tc] } else { tc };
                        let xq = &xq_all[x_idx * x_blocks..(x_idx + 1) * x_blocks];
                        let (g, u) = if qt_gate == qt_up {
                            vec_dot2_q8_fast(qt_gate, gr, ur, xq)
                        } else {
                            (
                                vec_dot_q8_fast(qt_gate, gr, xq),
                                vec_dot_q8_fast(qt_up, ur, xq),
                            )
                        };
                        unsafe {
                            *((h_addr as *mut f32).add(p * n_ff + r)) =
                                eval_swiglu_ct::<CLAMPED>(g, u, swiglu_limit)
                        };
                    }
                }
            });
        }

        // Quantize missed hidden vectors
        let h_blocks = n_ff / 32;
        let need_hq = missed_count * h_blocks;
        if sc.h_q8_all.len() < need_hq {
            sc.h_q8_all.resize(need_hq, ZERO_Q8F);
        }
        if missed_count >= 16 {
            let hq_addr = sc.h_q8_all.as_mut_ptr() as usize;
            pool.dispatch(missed_count, |p| {
                let hs = unsafe { std::slice::from_raw_parts((h_addr as *const f32).add(p * n_ff), n_ff) };
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((hq_addr as *mut BlockQ8F).add(p * h_blocks), h_blocks)
                };
                quantize_q8_f32_into(hs, dst);
            });
        } else {
            for p in 0..missed_count {
                quantize_q8_f32_into(
                    &sc.hiddens[p * n_ff..(p + 1) * n_ff],
                    &mut sc.h_q8_all[p * h_blocks..(p + 1) * h_blocks],
                );
            }
        }

        let hq_addr = sc.h_q8_all.as_ptr() as usize;
        let out_addr = out_all.as_mut_ptr() as usize;

        // Phase 2: Down projection (`32` or `64` disjoint row tiles for balanced work-stealing across Zen 4 cores, dual-row VNNI)
        if nt_active <= 1024 && missed_count <= 10240 {
            let down_tiles = if pool.num_workers() >= 12 { 64usize } else { 32usize };
            let down_chunk = n_embd.div_ceil(down_tiles);
            pool.dispatch(down_tiles, |tile| {
                let r_start = tile * down_chunk;
                let r_end = (r_start + down_chunk).min(n_embd);
                if r_start >= r_end {
                    return;
                }
                let tile_rows = r_end - r_start;
                let needed = tile_rows * nt_active;

                WORKER_LOCAL_ACC.with(|acc_cell| {
                    let mut local_acc = acc_cell.borrow_mut();
                    if local_acc.len() < needed {
                        local_acc.resize(needed, 0.0);
                    }
                    local_acc[..needed].fill(0.0);

                    let exps = unsafe { std::slice::from_raw_parts(exp_addr as *const usize, n_groups) };
                    let ranges = unsafe { std::slice::from_raw_parts(range_addr as *const (usize, usize), n_groups) };
                    let pairs = unsafe { std::slice::from_raw_parts(pair_addr as *const (usize, f32), missed_count) };
                    let hq_all = unsafe { std::slice::from_raw_parts(hq_addr as *const BlockQ8F, missed_count * h_blocks) };
                    let atoks = unsafe { std::slice::from_raw_parts(atok_addr as *const usize, nt_active) };
                    let out_sl = unsafe { std::slice::from_raw_parts_mut(out_addr as *mut f32, nt * n_embd) };

                    for (gi, &exp) in exps.iter().enumerate() {
                        let (start, end) = ranges[gi];
                        let d_exp = if let Some(cp) = cp_ptrs
                            && let Some(ci) = unsafe { cp.lookup_cold_idx(exp) }
                        {
                            unsafe {
                                std::slice::from_raw_parts((cp.down_addr as *const u8).add(ci * down_exp_bytes), down_exp_bytes)
                            }
                        } else {
                            unsafe {
                                std::slice::from_raw_parts((d_addr as *const u8).add(exp * down_exp_bytes), down_exp_bytes)
                            }
                        };
                        let mut r = r_start;
                        while r + 1 < r_end {
                            let d_row0 = &d_exp[r * drb..(r + 1) * drb];
                            let d_row1 = &d_exp[(r + 1) * drb..(r + 2) * drb];
                            let (acc_row0, acc_row1) = local_acc[(r - r_start) * nt_active..(r + 2 - r_start) * nt_active].split_at_mut(nt_active);
                            for p in start..end {
                                let (tc, wt) = pairs[p];
                                let hq = &hq_all[p * h_blocks..(p + 1) * h_blocks];
                                let (v0, v1) = vec_dot2_q8_fast(qt_down, d_row0, d_row1, hq);
                                acc_row0[tc] += wt * v0;
                                acc_row1[tc] += wt * v1;
                            }
                            r += 2;
                        }
                        if r < r_end {
                            let d_row = &d_exp[r * drb..(r + 1) * drb];
                            let acc_row = &mut local_acc[(r - r_start) * nt_active..(r - r_start + 1) * nt_active];
                            for p in start..end {
                                let (tc, wt) = pairs[p];
                                let hq = &hq_all[p * h_blocks..(p + 1) * h_blocks];
                                acc_row[tc] += wt * vec_dot_q8_fast(qt_down, d_row, hq);
                            }
                        }
                    }

                    for r in r_start..r_end {
                        let acc_row = &local_acc[(r - r_start) * nt_active..(r - r_start + 1) * nt_active];
                        for (tc, &orig_t) in atoks.iter().enumerate() {
                            out_sl[orig_t * n_embd + r] = acc_row[tc];
                        }
                    }
                });
            });
        } else {
            let mut group_outputs: Vec<Vec<(usize, Vec<f32>)>> = sc
                .group_ranges
                .iter()
                .map(|&(start, end)| {
                    (start..end)
                        .map(|p| (sc.active_toks[sc.flat_pairs[p].0], vec![0.0f32; n_embd]))
                        .collect()
                })
                .collect();
            let go_addr = group_outputs.as_mut_ptr() as usize;

            pool.dispatch(n_groups, |gi| {
                let exp = unsafe { *(exp_addr as *const usize).add(gi) };
                let (start, end) = unsafe { *(range_addr as *const (usize, usize)).add(gi) };
                let pairs = unsafe { std::slice::from_raw_parts(pair_addr as *const (usize, f32), missed_count) };
                let hq_all = unsafe { std::slice::from_raw_parts(hq_addr as *const BlockQ8F, missed_count * h_blocks) };
                let d_exp = if let Some(cp) = cp_ptrs
                    && let Some(ci) = unsafe { cp.lookup_cold_idx(exp) }
                {
                    unsafe {
                        std::slice::from_raw_parts((cp.down_addr as *const u8).add(ci * down_exp_bytes), down_exp_bytes)
                    }
                } else {
                    unsafe {
                        std::slice::from_raw_parts((d_addr as *const u8).add(exp * down_exp_bytes), down_exp_bytes)
                    }
                };
                let outs_mut = unsafe { &mut *(go_addr as *mut Vec<(usize, Vec<f32>)>).add(gi) };

                for r in 0..n_embd {
                    let dr = &d_exp[r * drb..(r + 1) * drb];
                    for p in start..end {
                        let hq = &hq_all[p * h_blocks..(p + 1) * h_blocks];
                        outs_mut[p - start].1[r] = pairs[p].1 * vec_dot_q8_fast(qt_down, dr, hq);
                    }
                }
            });

            for go in group_outputs {
                for (orig_t, vec_t) in go {
                    let dst = &mut out_all[orig_t * n_embd..(orig_t + 1) * n_embd];
                    for i in 0..n_embd {
                        dst[i] += vec_t[i];
                    }
                }
            }
        }

        missed_count
    })
}

/// Evaluate a small sparse subset (`is_cpu_exp[exp] == true`) of MoE experts using a single
/// cache-local thread-pool dispatch and compact output row buffer `[nt_active, n_embd]`.
/// Returns `nt_active` (number of populated rows in `out_tok_ids` / `out_rows`).
#[allow(clippy::too_many_arguments)]
pub fn moe_ffn_cpu_sparse_compact(
    x_all: &[f32],
    expert_ids_all: &[i32],
    expert_weights_all: &[f32],
    is_cpu_exp: &[bool; 512],
    nt: usize,
    top_k: usize,
    qt_gate: QuantType,
    w_gate: &[u8],
    qt_up: QuantType,
    w_up: &[u8],
    qt_down: QuantType,
    w_down: &[u8],
    n_embd: usize,
    n_ff: usize,
    pool: &PinnedPool,
    out_tok_ids: &mut [i32],
    out_rows: &mut [f32],
) -> usize {
    moe_ffn_cpu_sparse_compact_with_host(
        x_all,
        expert_ids_all,
        expert_weights_all,
        is_cpu_exp,
        nt,
        top_k,
        qt_gate,
        w_gate,
        qt_up,
        w_up,
        qt_down,
        w_down,
        n_embd,
        n_ff,
        pool,
        out_tok_ids,
        out_rows,
        || (),
    )
    .0
}

#[allow(clippy::too_many_arguments)]
pub fn moe_ffn_cpu_sparse_compact_with_host<H, R>(
    x_all: &[f32],
    expert_ids_all: &[i32],
    expert_weights_all: &[f32],
    is_cpu_exp: &[bool; 512],
    nt: usize,
    top_k: usize,
    qt_gate: QuantType,
    w_gate: &[u8],
    qt_up: QuantType,
    w_up: &[u8],
    qt_down: QuantType,
    w_down: &[u8],
    n_embd: usize,
    n_ff: usize,
    pool: &PinnedPool,
    out_tok_ids: &mut [i32],
    out_rows: &mut [f32],
    host_fn: H,
) -> (usize, R)
where
    H: FnOnce() -> R,
{
    moe_ffn_cpu_sparse_compact_with_host_impl::<false, H, R>(
        x_all,
        expert_ids_all,
        expert_weights_all,
        is_cpu_exp,
        nt,
        top_k,
        qt_gate,
        w_gate,
        qt_up,
        w_up,
        qt_down,
        w_down,
        n_embd,
        n_ff,
        pool,
        out_tok_ids,
        out_rows,
        0.0,
        host_fn,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn moe_ffn_cpu_sparse_compact_with_host_clamped<H, R>(
    x_all: &[f32],
    expert_ids_all: &[i32],
    expert_weights_all: &[f32],
    is_cpu_exp: &[bool; 512],
    nt: usize,
    top_k: usize,
    qt_gate: QuantType,
    w_gate: &[u8],
    qt_up: QuantType,
    w_up: &[u8],
    qt_down: QuantType,
    w_down: &[u8],
    n_embd: usize,
    n_ff: usize,
    pool: &PinnedPool,
    out_tok_ids: &mut [i32],
    out_rows: &mut [f32],
    swiglu_limit: f32,
    host_fn: H,
) -> (usize, R)
where
    H: FnOnce() -> R,
{
    if swiglu_limit > 0.0 {
        moe_ffn_cpu_sparse_compact_with_host_impl::<true, H, R>(
            x_all, expert_ids_all, expert_weights_all, is_cpu_exp, nt, top_k,
            qt_gate, w_gate, qt_up, w_up, qt_down, w_down, n_embd, n_ff, pool,
            out_tok_ids, out_rows, swiglu_limit, host_fn,
        )
    } else {
        moe_ffn_cpu_sparse_compact_with_host_impl::<false, H, R>(
            x_all, expert_ids_all, expert_weights_all, is_cpu_exp, nt, top_k,
            qt_gate, w_gate, qt_up, w_up, qt_down, w_down, n_embd, n_ff, pool,
            out_tok_ids, out_rows, 0.0, host_fn,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn moe_ffn_cpu_sparse_compact_with_host_impl<const CLAMPED: bool, H, R>(
    x_all: &[f32],
    expert_ids_all: &[i32],
    expert_weights_all: &[f32],
    is_cpu_exp: &[bool; 512],
    nt: usize,
    top_k: usize,
    qt_gate: QuantType,
    w_gate: &[u8],
    qt_up: QuantType,
    w_up: &[u8],
    qt_down: QuantType,
    w_down: &[u8],
    n_embd: usize,
    n_ff: usize,
    pool: &PinnedPool,
    out_tok_ids: &mut [i32],
    out_rows: &mut [f32],
    swiglu_limit: f32,
    host_fn: H,
) -> (usize, R)
where
    H: FnOnce() -> R,
{
    assert_eq!(x_all.len(), nt * n_embd);
    assert_eq!(expert_ids_all.len(), nt * top_k);
    assert_eq!(expert_weights_all.len(), nt * top_k);
    if nt == 0 || top_k == 0 {
        return (0, host_fn());
    }

    MISS_SCRATCH.with(|cell| {
        let sc = &mut *cell.borrow_mut();
        sc.counts.resize(512, 0);
        sc.counts.fill(0);
        sc.unique_exps.clear();
        sc.active_toks.clear();
        let mut missed_count = 0usize;

        for t in 0..nt {
            let mut tok_missed = false;
            for k in 0..top_k {
                let exp_i = expert_ids_all[t * top_k + k];
                if exp_i >= 0 && (exp_i as usize) < 512 {
                    let exp = exp_i as usize;
                    if is_cpu_exp[exp] {
                        if sc.counts[exp] == 0 {
                            sc.unique_exps.push(exp);
                        }
                        sc.counts[exp] += 1;
                        missed_count += 1;
                        tok_missed = true;
                    }
                }
            }
            if tok_missed {
                let tc = sc.active_toks.len();
                out_tok_ids[tc] = t as i32;
                sc.active_toks.push(t);
            }
        }

        if missed_count == 0 {
            return (0, host_fn());
        }

        let nt_active = sc.active_toks.len();
        assert!(out_tok_ids.len() >= nt_active && out_rows.len() >= nt_active * n_embd);

        sc.unique_exps.sort_unstable_by(|&a, &b| {
            sc.counts[b].cmp(&sc.counts[a]).then_with(|| a.cmp(&b))
        });
        let n_groups = sc.unique_exps.len();
        sc.exp_to_group.resize(512, 0);
        sc.group_ranges.clear();
        sc.write_cursor.clear();
        let mut off = 0usize;
        for (gi, &exp) in sc.unique_exps.iter().enumerate() {
            sc.exp_to_group[exp] = gi;
            let len = sc.counts[exp] as usize;
            sc.group_ranges.push((off, off + len));
            sc.write_cursor.push(off);
            off += len;
        }

        sc.flat_pairs.resize(missed_count, (0usize, 0.0f32));
        for (tc, &t) in sc.active_toks.iter().enumerate() {
            for k in 0..top_k {
                let slot = t * top_k + k;
                let exp_i = expert_ids_all[slot];
                if exp_i >= 0 && (exp_i as usize) < 512 {
                    let exp = exp_i as usize;
                    if is_cpu_exp[exp] {
                        let gi = sc.exp_to_group[exp];
                        let dst = sc.write_cursor[gi];
                        sc.flat_pairs[dst] = (tc, expert_weights_all[slot]);
                        sc.write_cursor[gi] += 1;
                    }
                }
            }
        }

        let x_blocks = n_embd / 32;
        sc.x_q8.resize(nt_active * x_blocks, ZERO_Q8F);
        if nt_active >= 8 {
            let xq_addr = sc.x_q8.as_mut_ptr() as usize;
            let x_addr = x_all.as_ptr() as usize;
            let tok_addr = sc.active_toks.as_ptr() as usize;
            pool.dispatch(nt_active, |tc| {
                let orig_t = unsafe { *(tok_addr as *const usize).add(tc) };
                let xs = unsafe {
                    std::slice::from_raw_parts((x_addr as *const f32).add(orig_t * n_embd), n_embd)
                };
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        (xq_addr as *mut BlockQ8F).add(tc * x_blocks),
                        x_blocks,
                    )
                };
                quantize_q8_f32_into(xs, dst);
            });
        } else {
            for (tc, &orig_t) in sc.active_toks.iter().enumerate() {
                quantize_q8_f32_into(
                    &x_all[orig_t * n_embd..(orig_t + 1) * n_embd],
                    &mut sc.x_q8[tc * x_blocks..(tc + 1) * x_blocks],
                );
            }
        }

        let grb = qt_gate.row_bytes(n_embd);
        let urb = qt_up.row_bytes(n_embd);
        let drb = qt_down.row_bytes(n_ff);
        let gate_exp_bytes = n_ff * grb;
        let up_exp_bytes = n_ff * urb;
        let down_exp_bytes = n_embd * drb;
        let h_blocks = n_ff / 32;

        let need_h = missed_count * n_ff;
        if sc.hiddens.len() < need_h {
            sc.hiddens.resize(need_h, 0.0);
        }
        let need_hq = missed_count * h_blocks;
        if sc.h_q8_all.len() < need_hq {
            sc.h_q8_all.resize(need_hq, ZERO_Q8F);
        }
        let need_po = missed_count * n_embd;
        if sc.pair_outs.len() < need_po {
            sc.pair_outs.resize(need_po, 0.0);
        }

        let xq_addr = sc.x_q8.as_ptr() as usize;
        let g_addr = w_gate.as_ptr() as usize;
        let u_addr = w_up.as_ptr() as usize;
        let d_addr = w_down.as_ptr() as usize;
        let exp_addr = sc.unique_exps.as_ptr() as usize;
        let range_addr = sc.group_ranges.as_ptr() as usize;
        let pair_addr = sc.flat_pairs.as_ptr() as usize;
        let hid_addr = sc.hiddens.as_mut_ptr() as usize;
        let hq_addr = sc.h_q8_all.as_mut_ptr() as usize;
        let po_addr = sc.pair_outs.as_mut_ptr() as usize;

        let host_res = pool.run_while_host(
            n_groups,
            |gi| {
                let exp = unsafe { *(exp_addr as *const usize).add(gi) };
                let (start, end) = unsafe { *(range_addr as *const (usize, usize)).add(gi) };
                let m = end - start;
                let pairs =
                    unsafe { std::slice::from_raw_parts(pair_addr as *const (usize, f32), missed_count) };
                let xq_all = unsafe {
                    std::slice::from_raw_parts(xq_addr as *const BlockQ8F, nt_active * x_blocks)
                };
                let g_exp = unsafe {
                    std::slice::from_raw_parts((g_addr as *const u8).add(exp * gate_exp_bytes), gate_exp_bytes)
                };
                let u_exp = unsafe {
                    std::slice::from_raw_parts((u_addr as *const u8).add(exp * up_exp_bytes), up_exp_bytes)
                };
                let d_exp = unsafe {
                    std::slice::from_raw_parts((d_addr as *const u8).add(exp * down_exp_bytes), down_exp_bytes)
                };
                let hid = unsafe {
                    std::slice::from_raw_parts_mut((hid_addr as *mut f32).add(start * n_ff), m * n_ff)
                };
                let h_q8 = unsafe {
                    std::slice::from_raw_parts_mut(
                        (hq_addr as *mut BlockQ8F).add(start * h_blocks),
                        m * h_blocks,
                    )
                };

                for r in 0..n_ff {
                    let gr = &g_exp[r * grb..(r + 1) * grb];
                    let ur = &u_exp[r * urb..(r + 1) * urb];
                    for pi in 0..m {
                        let tc = pairs[start + pi].0;
                        let xq = &xq_all[tc * x_blocks..(tc + 1) * x_blocks];
                        let (g, u) = if qt_gate == qt_up {
                            vec_dot2_q8_fast(qt_gate, gr, ur, xq)
                        } else {
                            (
                                vec_dot_q8_fast(qt_gate, gr, xq),
                                vec_dot_q8_fast(qt_up, ur, xq),
                            )
                        };
                        hid[pi * n_ff + r] = eval_swiglu_ct::<CLAMPED>(g, u, swiglu_limit);
                    }
                }

                for pi in 0..m {
                    quantize_q8_f32_into(
                        &hid[pi * n_ff..(pi + 1) * n_ff],
                        &mut h_q8[pi * h_blocks..(pi + 1) * h_blocks],
                    );
                }

                let mut r = 0usize;
                while r + 1 < n_embd {
                    let d_row0 = &d_exp[r * drb..(r + 1) * drb];
                    let d_row1 = &d_exp[(r + 1) * drb..(r + 2) * drb];
                    for pi in 0..m {
                        let p = start + pi;
                        let wt = pairs[p].1;
                        let hq = &h_q8[pi * h_blocks..(pi + 1) * h_blocks];
                        let (v0, v1) = vec_dot2_q8_fast(qt_down, d_row0, d_row1, hq);
                        unsafe {
                            let out_p = (po_addr as *mut f32).add(p * n_embd);
                            *out_p.add(r) = wt * v0;
                            *out_p.add(r + 1) = wt * v1;
                        }
                    }
                    r += 2;
                }
                if r < n_embd {
                    let d_row = &d_exp[r * drb..(r + 1) * drb];
                    for pi in 0..m {
                        let p = start + pi;
                        let wt = pairs[p].1;
                        let hq = &h_q8[pi * h_blocks..(pi + 1) * h_blocks];
                        let v0 = vec_dot_q8_fast(qt_down, d_row, hq);
                        unsafe {
                            *((po_addr as *mut f32).add(p * n_embd + r)) = wt * v0;
                        }
                    }
                }
            },
            host_fn,
        );

        out_rows[..nt_active * n_embd].fill(0.0);
        for (p, &(tc, _)) in sc.flat_pairs[..missed_count].iter().enumerate() {
            let dst = &mut out_rows[tc * n_embd..(tc + 1) * n_embd];
            let src = &sc.pair_outs[p * n_embd..(p + 1) * n_embd];
            for d in 0..n_embd {
                dst[d] += src[d];
            }
        }

        (nt_active, host_res)
    })
}
