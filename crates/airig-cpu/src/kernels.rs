use crate::pool::PinnedPool;
use airig_gguf::{
    QuantType, quant,
    tables::{
        IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS,
        KVALUES_IQ4NL, KVALUES_MXFP4,
    },
};
use half::{bf16, f16};
use std::cell::RefCell;

/// Issue asynchronous `MADV_WILLNEED` read-ahead on the OS pages spanning `bytes`.
fn advise_willneed_slice(bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    #[cfg(target_os = "linux")]
    unsafe {
        const PAGE_SIZE: usize = 4096;
        let start = bytes.as_ptr() as usize;
        let end = start.saturating_add(bytes.len());
        let aligned_start = start & !(PAGE_SIZE - 1);
        let span = ((end + PAGE_SIZE - 1) & !(PAGE_SIZE - 1)).saturating_sub(aligned_start);
        if span > 0 {
            let _ = libc::madvise(
                aligned_start as *mut libc::c_void,
                span,
                libc::MADV_WILLNEED,
            );
        }
    }
}

/// Return `true` when every 4 KiB OS page spanning `bytes` is resident in host RAM (`mincore`).
pub fn is_page_resident(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return true;
    }
    #[cfg(target_os = "linux")]
    {
        const PAGE_SIZE: usize = 4096;
        let start = bytes.as_ptr() as usize;
        let end = start.saturating_add(bytes.len());
        let aligned_start = start & !(PAGE_SIZE - 1);
        let aligned_end = (end + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
        let span = aligned_end.saturating_sub(aligned_start);
        let n_pages = span / PAGE_SIZE;
        if n_pages == 0 {
            return true;
        }
        let mut stack_buf = [0u8; 2048];
        let mut heap_buf;
        let vec_buf: &mut [u8] = if n_pages <= stack_buf.len() {
            &mut stack_buf[..n_pages]
        } else {
            heap_buf = vec![0u8; n_pages];
            &mut heap_buf
        };
        let rc = unsafe {
            libc::mincore(
                aligned_start as *mut libc::c_void,
                span,
                vec_buf.as_mut_ptr() as *mut libc::c_uchar,
            )
        };
        if rc != 0 {
            return true;
        }
        vec_buf.iter().all(|&b| (b & 1) != 0)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = bytes;
        true
    }
}

/// Fast 1-page `mincore` probe on the midpoint of `bytes` to test OS page-cache residency in O(1).
#[inline]
fn is_slice_midpoint_resident(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return true;
    }
    #[cfg(target_os = "linux")]
    {
        const PAGE_SIZE: usize = 4096;
        let mid = bytes.as_ptr() as usize + (bytes.len() / 2);
        let page = mid & !(PAGE_SIZE - 1);
        let mut vec_byte = 0u8;
        let rc = unsafe {
            libc::mincore(
                page as *mut libc::c_void,
                PAGE_SIZE,
                (&mut vec_byte as *mut u8) as *mut libc::c_uchar,
            )
        };
        rc != 0 || (vec_byte & 1) != 0
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = bytes;
        true
    }
}

/// Return `true` when all three expert weight slices (`gate`, `up`, `down`) for `exp` are resident in RAM.
pub fn is_expert_slices_resident(
    w_gate: &[u8],
    w_up: &[u8],
    w_down: &[u8],
    exp: usize,
    gate_exp_bytes: usize,
    up_exp_bytes: usize,
    down_exp_bytes: usize,
) -> bool {
    let g_off = exp * gate_exp_bytes;
    let u_off = exp * up_exp_bytes;
    let d_off = exp * down_exp_bytes;
    let Some(g) = w_gate.get(g_off..g_off + gate_exp_bytes) else {
        return false;
    };
    let Some(u) = w_up.get(u_off..u_off + up_exp_bytes) else {
        return false;
    };
    let Some(d) = w_down.get(d_off..d_off + down_exp_bytes) else {
        return false;
    };
    is_slice_midpoint_resident(g)
        && is_slice_midpoint_resident(u)
        && is_slice_midpoint_resident(d)
}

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
        QuantType::MXFP4 => {
            let mut sum = 0.0f32;
            for (blk, a) in w_row.chunks_exact(17).zip(act.iter()) {
                let d_w = quant::e8m0_to_fp32_half(blk[0]);
                let qs = &blk[1..17];
                let mut isum = 0i32;
                for j in 0..16 {
                    let w0 = KVALUES_MXFP4[(qs[j] & 0x0f) as usize] as i32;
                    let w1 = KVALUES_MXFP4[(qs[j] >> 4) as usize] as i32;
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
        QuantType::IQ2_XS => {
            let mut sum = 0.0f32;
            for (bidx, blk) in w_row.chunks_exact(74).enumerate() {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs = &blk[2..66];
                let scales = &blk[66..74];
                for ib32 in 0..8 {
                    let db = [
                        d * (0.5 + ((scales[ib32] & 0x0f) as f32)) * 0.25,
                        d * (0.5 + ((scales[ib32] >> 4) as f32)) * 0.25,
                    ];
                    let a = &act[bidx * 8 + ib32];
                    let mut isum0 = 0i32;
                    let mut isum1 = 0i32;
                    for l in 0..4 {
                        let q16 = u16::from_le_bytes(
                            qs[(4 * ib32 + l) * 2..(4 * ib32 + l) * 2 + 2]
                                .try_into()
                                .unwrap(),
                        );
                        let grid = IQ2XS_GRID[(q16 & 511) as usize].to_le_bytes();
                        let signs = KSIGNS_IQ2XS[(q16 >> 9) as usize];
                        let mut partial = 0i32;
                        for j in 0..8 {
                            let aj = a.qs[l * 8 + j] as i32;
                            let sj = if (signs & KMASK_IQ2XS[j]) != 0 { -aj } else { aj };
                            partial += (grid[j] as i32) * sj;
                        }
                        if l < 2 {
                            isum0 += partial;
                        } else {
                            isum1 += partial;
                        }
                    }
                    sum += a.d * (db[0] * (isum0 as f32) + db[1] * (isum1 as f32));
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

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx512_vnni_bmi2() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static CACHED: AtomicU8 = AtomicU8::new(0);
    let v = CACHED.load(Ordering::Relaxed);
    if v != 0 {
        return v == 2;
    }
    let ok = std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vl")
        && std::is_x86_feature_detected!("avx512vnni")
        && std::is_x86_feature_detected!("avx512vbmi")
        && std::is_x86_feature_detected!("fma")
        && std::is_x86_feature_detected!("bmi2");
    CACHED.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
    ok
}

/// Fast Q8-quantized VNNI dot product for hot MoE inference.
pub fn vec_dot_q8_fast(qt: QuantType, w_row: &[u8], act: &[BlockQ8F]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni_bmi2() {
            return unsafe { vec_dot_q8_avx512_vnni(qt, w_row, act) };
        }
    }
    vec_dot_q8_ref(qt, w_row, act)
}

/// Dual-row Q8-quantized VNNI dot product loading activations once across two weight rows.
pub fn vec_dot2_q8_fast(qt: QuantType, w_row0: &[u8], w_row1: &[u8], act: &[BlockQ8F]) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni_bmi2() {
            return unsafe { vec_dot2_q8_avx512_vnni(qt, w_row0, w_row1, act) };
        }
    }
    (
        vec_dot_q8_ref(qt, w_row0, act),
        vec_dot_q8_ref(qt, w_row1, act),
    )
}

/// Weight-stationary dual-row Q8-quantized VNNI dot product evaluating `P` token activations
/// against a single unpacked pair of weight rows `(w_row0, w_row1)`.
pub fn vec_dot2_multi_q8_fast<const P: usize>(
    qt: QuantType,
    w_row0: &[u8],
    w_row1: &[u8],
    acts: [&[BlockQ8F]; P],
) -> [(f32, f32); P] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni_bmi2() {
            return unsafe { vec_dot2_multi_q8_avx512_vnni::<P>(qt, w_row0, w_row1, acts) };
        }
    }
    std::array::from_fn(|t| {
        (
            vec_dot_q8_ref(qt, w_row0, acts[t]),
            vec_dot_q8_ref(qt, w_row1, acts[t]),
        )
    })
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
        let v = ((KVALUES_IQ4NL[i] as i32) + 128) as u8;
        arr[i] = v;
        arr[16 + i] = v;
        arr[32 + i] = v;
        arr[48 + i] = v;
        i += 1;
    }
    AlignedLut64(arr)
};

const MXFP4_U8_LUT: AlignedLut64 = {
    let mut arr = [0u8; 64];
    let mut i = 0usize;
    while i < 16 {
        let v = ((KVALUES_MXFP4[i] as i32) + 128) as u8;
        arr[i] = v;
        arr[16 + i] = v;
        arr[32 + i] = v;
        arr[48 + i] = v;
        i += 1;
    }
    AlignedLut64(arr)
};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl")]
#[inline]
unsafe fn hsum_ps_512_pair_exact(v: std::arch::x86_64::__m512) -> f32 {
    use std::arch::x86_64::*;
    let vi = _mm512_castps_si512(v);
    let lo = _mm256_castsi256_ps(_mm512_castsi512_si256(vi));
    let hi = _mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(vi));
    unsafe { hsum_ps_256(_mm256_add_ps(lo, hi)) }
}

/// Pure-SIMD 8x u64 LUT gather via vector load pipes (zero stack stores / store-forwarding stalls).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_u64x8_from_lut(
    lut: *const u64,
    i0: usize,
    i1: usize,
    i2: usize,
    i3: usize,
    i4: usize,
    i5: usize,
    i6: usize,
    i7: usize,
) -> std::arch::x86_64::__m512i {
    use std::arch::x86_64::*;
    unsafe {
        let v0 = _mm_loadl_epi64(lut.add(i0) as *const __m128i);
        let v1 = _mm_loadl_epi64(lut.add(i1) as *const __m128i);
        let v2 = _mm_loadl_epi64(lut.add(i2) as *const __m128i);
        let v3 = _mm_loadl_epi64(lut.add(i3) as *const __m128i);
        let v4 = _mm_loadl_epi64(lut.add(i4) as *const __m128i);
        let v5 = _mm_loadl_epi64(lut.add(i5) as *const __m128i);
        let v6 = _mm_loadl_epi64(lut.add(i6) as *const __m128i);
        let v7 = _mm_loadl_epi64(lut.add(i7) as *const __m128i);
        let lo = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_unpacklo_epi64(v0, v1)),
            _mm_unpacklo_epi64(v2, v3),
        );
        let hi = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_unpacklo_epi64(v4, v5)),
            _mm_unpacklo_epi64(v6, v7),
        );
        _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
    }
}

/// Pure-register 16x u32 LUT gather (zero stack stores / store-forwarding stalls).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn pack_u32x16_from_lut(lut: *const u32, idx: [usize; 16]) -> std::arch::x86_64::__m512i {
    use std::arch::x86_64::*;
    unsafe {
        let q0 = _mm_setr_epi32(
            *lut.add(idx[0]) as i32,
            *lut.add(idx[1]) as i32,
            *lut.add(idx[2]) as i32,
            *lut.add(idx[3]) as i32,
        );
        let q1 = _mm_setr_epi32(
            *lut.add(idx[4]) as i32,
            *lut.add(idx[5]) as i32,
            *lut.add(idx[6]) as i32,
            *lut.add(idx[7]) as i32,
        );
        let q2 = _mm_setr_epi32(
            *lut.add(idx[8]) as i32,
            *lut.add(idx[9]) as i32,
            *lut.add(idx[10]) as i32,
            *lut.add(idx[11]) as i32,
        );
        let q3 = _mm_setr_epi32(
            *lut.add(idx[12]) as i32,
            *lut.add(idx[13]) as i32,
            *lut.add(idx[14]) as i32,
            *lut.add(idx[15]) as i32,
        );
        let lo = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(q0), q1);
        let hi = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(q2), q3);
        _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
    }
}

/// Branchless BMI2 + SWAR odd-parity sign mask matching `KSIGNS_IQ2XS[x]` for 8 packed 7-bit fields.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
#[inline]
unsafe fn ksigns_pair_from_aux28_bmi2(aux0: u32, aux1: u32) -> u64 {
    let packed56 = ((aux0 & 0x0fff_ffff) as u64) | (((aux1 & 0x0fff_ffff) as u64) << 28);
    let lo7 = std::arch::x86_64::_pdep_u64(packed56, 0x7f7f_7f7f_7f7f_7f7f);
    let mut p = lo7 ^ (lo7 >> 4);
    p ^= p >> 2;
    p ^= p >> 1;
    lo7 | ((p & 0x0101_0101_0101_0101) << 7)
}

/// Branchless SWAR sign mask for an `IQ2_XS` sub-block pair (`8` consecutive `u16`s).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn ksigns_pair_from_iq2xs_u64(q_lo64: u64, q_hi64: u64) -> u64 {
    let e0 = (q_lo64 >> 9) & 0x007f_007f_007f_007f;
    let e0_2 = (e0 | (e0 >> 8)) & 0x0000_7f7f_0000_7f7f;
    let lo32 = ((e0_2 | (e0_2 >> 16)) & 0x7f7f_7f7f) as u32;

    let e1 = (q_hi64 >> 9) & 0x007f_007f_007f_007f;
    let e1_2 = (e1 | (e1 >> 8)) & 0x0000_7f7f_0000_7f7f;
    let hi32 = ((e1_2 | (e1_2 >> 16)) & 0x7f7f_7f7f) as u32;

    let lo7 = (lo32 as u64) | ((hi32 as u64) << 32);
    let mut p = lo7 ^ (lo7 >> 4);
    p ^= p >> 2;
    p ^= p >> 1;
    lo7 | ((p & 0x0101_0101_0101_0101) << 7)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn load_act_pair_512(act: &[BlockQ8F], idx0: usize) -> (std::arch::x86_64::__m512i, f32, f32) {
    use std::arch::x86_64::*;
    unsafe {
        let a0 = act.get_unchecked(idx0);
        let a1 = act.get_unchecked(idx0 + 1);
        let lo = _mm256_loadu_si256(a0.qs.as_ptr() as *const __m256i);
        let hi = _mm256_loadu_si256(a1.qs.as_ptr() as *const __m256i);
        (
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi),
            a0.d,
            a1.d,
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn load_act_pair_512_with_bias128(
    act: &[BlockQ8F],
    idx0: usize,
) -> (
    std::arch::x86_64::__m512i,
    std::arch::x86_64::__m512i,
    f32,
    f32,
) {
    use std::arch::x86_64::*;
    unsafe {
        let a0 = act.get_unchecked(idx0);
        let a1 = act.get_unchecked(idx0 + 1);
        let lo = _mm256_loadu_si256(a0.qs.as_ptr() as *const __m256i);
        let hi = _mm256_loadu_si256(a1.qs.as_ptr() as *const __m256i);
        let b0 = _mm256_set1_epi32(-16 * a0.sum);
        let b1 = _mm256_set1_epi32(-16 * a1.sum);
        (
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi),
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(b0), b1),
            a0.d,
            a1.d,
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn unpack_nibbles_pair_u8(
    p0: *const u8,
    p1: *const u8,
    mask_0f: std::arch::x86_64::__m512i,
    lut: std::arch::x86_64::__m512i,
) -> std::arch::x86_64::__m512i {
    use std::arch::x86_64::*;
    let q16_a = unsafe { _mm_loadu_si128(p0 as *const __m128i) };
    let q16_b = unsafe { _mm_loadu_si128(p1 as *const __m128i) };
    let q256_a = _mm256_set_m128i(_mm_srli_epi16(q16_a, 4), q16_a);
    let q256_b = _mm256_set_m128i(_mm_srli_epi16(q16_b, 4), q16_b);
    let nibs = _mm512_and_si512(
        _mm512_inserti64x4::<1>(_mm512_castsi256_si512(q256_a), q256_b),
        mask_0f,
    );
    _mm512_shuffle_epi8(lut, nibs)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma")]
#[inline]
unsafe fn vnni_accum_pair_u8_1sc(
    w512: std::arch::x86_64::__m512i,
    a512: std::arch::x86_64::__m512i,
    bias512: std::arch::x86_64::__m512i,
    s0: f32,
    s1: f32,
    facc: std::arch::x86_64::__m512,
) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let acc = _mm512_dpbusd_epi32(bias512, w512, a512);
    let vsc = _mm512_mask_blend_ps(0xff00, _mm512_set1_ps(s0), _mm512_set1_ps(s1));
    _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), vsc, facc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma")]
#[inline]
unsafe fn vnni_accum_pair_1sc(
    w512: std::arch::x86_64::__m512i,
    a512: std::arch::x86_64::__m512i,
    sign_mask: u64,
    zero512: std::arch::x86_64::__m512i,
    s0: f32,
    s1: f32,
    facc: std::arch::x86_64::__m512,
) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let as512 = _mm512_mask_sub_epi8(a512, sign_mask, zero512, a512);
    let acc = _mm512_dpbusd_epi32(zero512, w512, as512);
    let vsc = _mm512_mask_blend_ps(0xff00, _mm512_set1_ps(s0), _mm512_set1_ps(s1));
    _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), vsc, facc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn vnni_accum_pair_2sc(
    w512: std::arch::x86_64::__m512i,
    a512: std::arch::x86_64::__m512i,
    sign_mask: u64,
    zero512: std::arch::x86_64::__m512i,
    s00: f32,
    s10: f32,
    s01: f32,
    s11: f32,
    facc: std::arch::x86_64::__m512,
) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let as512 = _mm512_mask_sub_epi8(a512, sign_mask, zero512, a512);
    let acc = _mm512_dpbusd_epi32(zero512, w512, as512);
    let v0 = _mm512_mask_blend_ps(0x00f0, _mm512_set1_ps(s00), _mm512_set1_ps(s10));
    let v1 = _mm512_mask_blend_ps(0xf000, _mm512_set1_ps(s01), _mm512_set1_ps(s11));
    let vsc = _mm512_mask_blend_ps(0xff00, v0, v1);
    _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), vsc, facc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,fma,bmi2")]
#[inline]
unsafe fn unpack_iq3s_pair(
    qs: &[u8],
    qh: &[u8],
    signs: &[u8],
    scales: &[u8],
    d: f32,
    ib: usize,
) -> (std::arch::x86_64::__m512i, u64, f32, f32) {
    let qh0 = qh[ib * 2] as usize;
    let qh1 = qh[ib * 2 + 1] as usize;
    let qs0 = &qs[ib * 16..ib * 16 + 8];
    let qs1 = &qs[ib * 16 + 8..ib * 16 + 16];
    let idx = [
        (qs0[0] as usize) | ((qh0 << 8) & 256),
        (qs0[1] as usize) | ((qh0 << 7) & 256),
        (qs0[2] as usize) | ((qh0 << 6) & 256),
        (qs0[3] as usize) | ((qh0 << 5) & 256),
        (qs0[4] as usize) | ((qh0 << 4) & 256),
        (qs0[5] as usize) | ((qh0 << 3) & 256),
        (qs0[6] as usize) | ((qh0 << 2) & 256),
        (qs0[7] as usize) | ((qh0 << 1) & 256),
        (qs1[0] as usize) | ((qh1 << 8) & 256),
        (qs1[1] as usize) | ((qh1 << 7) & 256),
        (qs1[2] as usize) | ((qh1 << 6) & 256),
        (qs1[3] as usize) | ((qh1 << 5) & 256),
        (qs1[4] as usize) | ((qh1 << 4) & 256),
        (qs1[5] as usize) | ((qh1 << 3) & 256),
        (qs1[6] as usize) | ((qh1 << 2) & 256),
        (qs1[7] as usize) | ((qh1 << 1) & 256),
    ];
    let w512 = unsafe { pack_u32x16_from_lut(IQ3S_GRID.as_ptr(), idx) };
    let mask = u64::from_le_bytes(signs[ib * 8..ib * 8 + 8].try_into().unwrap());
    let db0 = d * (1 + 2 * (scales[ib] & 0x0f) as i32) as f32;
    let db1 = d * (1 + 2 * (scales[ib] >> 4) as i32) as f32;
    (w512, mask, db0, db1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,fma,bmi2")]
#[inline]
unsafe fn unpack_iq3xxs_pair(
    qs: &[u8],
    sas: &[u8],
    d: f32,
    ib0: usize,
) -> (std::arch::x86_64::__m512i, u64, f32, f32) {
    let ib1 = ib0 + 1;
    let aux0 = u32::from_le_bytes(sas[4 * ib0..4 * ib0 + 4].try_into().unwrap());
    let aux1 = u32::from_le_bytes(sas[4 * ib1..4 * ib1 + 4].try_into().unwrap());
    let q = &qs[ib0 * 8..ib0 * 8 + 16];
    let idx = [
        q[0] as usize, q[1] as usize, q[2] as usize, q[3] as usize,
        q[4] as usize, q[5] as usize, q[6] as usize, q[7] as usize,
        q[8] as usize, q[9] as usize, q[10] as usize, q[11] as usize,
        q[12] as usize, q[13] as usize, q[14] as usize, q[15] as usize,
    ];
    let w512 = unsafe { pack_u32x16_from_lut(IQ3XXS_GRID.as_ptr(), idx) };
    let mask = unsafe { ksigns_pair_from_aux28_bmi2(aux0, aux1) };
    let db0 = d * (0.5 + ((aux0 >> 28) as f32)) * 0.5;
    let db1 = d * (0.5 + ((aux1 >> 28) as f32)) * 0.5;
    (w512, mask, db0, db1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,fma,bmi2")]
#[inline]
unsafe fn unpack_iq2s_pair(
    qs: &[u8],
    sg: &[u8],
    qh: &[u8],
    sc: &[u8],
    d: f32,
    ib0: usize,
) -> (std::arch::x86_64::__m512i, u64, f32, f32, f32, f32) {
    let ib1 = ib0 + 1;
    let qh0 = qh[ib0] as usize;
    let qh1 = qh[ib1] as usize;
    let w512 = unsafe {
        pack_u64x8_from_lut(
            IQ2S_GRID.as_ptr(),
            (qs[ib0 * 4] as usize) | ((qh0 << 8) & 0x300),
            (qs[ib0 * 4 + 1] as usize) | ((qh0 << 6) & 0x300),
            (qs[ib0 * 4 + 2] as usize) | ((qh0 << 4) & 0x300),
            (qs[ib0 * 4 + 3] as usize) | ((qh0 << 2) & 0x300),
            (qs[ib1 * 4] as usize) | ((qh1 << 8) & 0x300),
            (qs[ib1 * 4 + 1] as usize) | ((qh1 << 6) & 0x300),
            (qs[ib1 * 4 + 2] as usize) | ((qh1 << 4) & 0x300),
            (qs[ib1 * 4 + 3] as usize) | ((qh1 << 2) & 0x300),
        )
    };
    let mask = u64::from_le_bytes(sg[ib0 * 4..ib0 * 4 + 8].try_into().unwrap());
    let s00 = d * (0.5 + ((sc[ib0] & 0x0f) as f32)) * 0.25;
    let s10 = d * (0.5 + ((sc[ib0] >> 4) as f32)) * 0.25;
    let s01 = d * (0.5 + ((sc[ib1] & 0x0f) as f32)) * 0.25;
    let s11 = d * (0.5 + ((sc[ib1] >> 4) as f32)) * 0.25;
    (w512, mask, s00, s10, s01, s11)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,fma,bmi2")]
#[inline]
unsafe fn unpack_iq2xxs_pair(
    qs: &[u8],
    d: f32,
    ib0: usize,
) -> (std::arch::x86_64::__m512i, u64, f32, f32) {
    let ib1 = ib0 + 1;
    let aux0_0 = u32::from_le_bytes(qs[ib0 * 8..ib0 * 8 + 4].try_into().unwrap());
    let aux1_0 = u32::from_le_bytes(qs[ib0 * 8 + 4..ib0 * 8 + 8].try_into().unwrap());
    let aux0_1 = u32::from_le_bytes(qs[ib1 * 8..ib1 * 8 + 4].try_into().unwrap());
    let aux1_1 = u32::from_le_bytes(qs[ib1 * 8 + 4..ib1 * 8 + 8].try_into().unwrap());
    let w512 = unsafe {
        pack_u64x8_from_lut(
            IQ2XXS_GRID.as_ptr(),
            (aux0_0 & 0xff) as usize,
            ((aux0_0 >> 8) & 0xff) as usize,
            ((aux0_0 >> 16) & 0xff) as usize,
            (aux0_0 >> 24) as usize,
            (aux0_1 & 0xff) as usize,
            ((aux0_1 >> 8) & 0xff) as usize,
            ((aux0_1 >> 16) & 0xff) as usize,
            (aux0_1 >> 24) as usize,
        )
    };
    let mask = unsafe { ksigns_pair_from_aux28_bmi2(aux1_0, aux1_1) };
    let db0 = d * (0.5 + ((aux1_0 >> 28) as f32)) * 0.25;
    let db1 = d * (0.5 + ((aux1_1 >> 28) as f32)) * 0.25;
    (w512, mask, db0, db1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,fma,bmi2")]
#[inline]
unsafe fn unpack_iq2xs_pair(
    qs: &[u8],
    sc: &[u8],
    d: f32,
    ib0: usize,
) -> (std::arch::x86_64::__m512i, u64, f32, f32, f32, f32) {
    let ib1 = ib0 + 1;
    let q_lo = u64::from_le_bytes(qs[ib0 * 8..ib0 * 8 + 8].try_into().unwrap());
    let q_hi = u64::from_le_bytes(qs[ib1 * 8..ib1 * 8 + 8].try_into().unwrap());
    let w512 = unsafe {
        pack_u64x8_from_lut(
            IQ2XS_GRID.as_ptr(),
            (q_lo & 511) as usize,
            ((q_lo >> 16) & 511) as usize,
            ((q_lo >> 32) & 511) as usize,
            ((q_lo >> 48) & 511) as usize,
            (q_hi & 511) as usize,
            ((q_hi >> 16) & 511) as usize,
            ((q_hi >> 32) & 511) as usize,
            ((q_hi >> 48) & 511) as usize,
        )
    };
    let mask = ksigns_pair_from_iq2xs_u64(q_lo, q_hi);
    let s00 = d * (0.5 + ((sc[ib0] & 0x0f) as f32)) * 0.25;
    let s10 = d * (0.5 + ((sc[ib0] >> 4) as f32)) * 0.25;
    let s01 = d * (0.5 + ((sc[ib1] & 0x0f) as f32)) * 0.25;
    let s11 = d * (0.5 + ((sc[ib1] >> 4) as f32)) * 0.25;
    (w512, mask, s00, s10, s01, s11)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,fma,bmi2")]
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
            let lut = unsafe { _mm512_load_si512(IQ4NL_U8_LUT.0.as_ptr() as *const __m512i) };
            let mask_0f = _mm512_set1_epi8(0x0f);
            let mut facc = _mm512_setzero_ps();
            for (pidx, w_pair) in w_row.chunks_exact(36).enumerate() {
                let d_w0 = f16::from_le_bytes([w_pair[0], w_pair[1]]).to_f32();
                let d_w1 = f16::from_le_bytes([w_pair[18], w_pair[19]]).to_f32();
                let w_u = unsafe {
                    unpack_nibbles_pair_u8(w_pair.as_ptr().add(2), w_pair.as_ptr().add(20), mask_0f, lut)
                };
                let (a_512, bias512, ad0, ad1) = unsafe { load_act_pair_512_with_bias128(act, pidx * 2) };
                facc = unsafe { vnni_accum_pair_u8_1sc(w_u, a_512, bias512, d_w0 * ad0, d_w1 * ad1, facc) };
            }
            let mut sum = unsafe { hsum_ps_512_pair_exact(facc) };
            if (act.len() & 1) == 1 {
                let zero512 = _mm512_setzero_si512();
                let blk = &w_row[(act.len() - 1) * 18..];
                let a = &act[act.len() - 1];
                let d_w = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let q16 = unsafe { _mm_loadu_si128(blk.as_ptr().add(2) as *const __m128i) };
                let q256 = _mm256_set_m128i(_mm_srli_epi16(q16, 4), q16);
                let nibs = _mm512_and_si512(_mm512_castsi256_si512(q256), mask_0f);
                let w_u = _mm512_shuffle_epi8(lut, nibs);
                let a256 = unsafe { _mm256_loadu_si256(a.qs.as_ptr() as *const __m256i) };
                let acc = _mm512_dpbusd_epi32(zero512, w_u, _mm512_castsi256_si512(a256));
                let raw_dot = unsafe { hsum_epi32_256(_mm512_castsi512_si256(acc)) };
                sum += d_w * a.d * ((raw_dot - 128 * a.sum) as f32);
            }
            sum
        }
        QuantType::MXFP4 => {
            let lut = unsafe { _mm512_load_si512(MXFP4_U8_LUT.0.as_ptr() as *const __m512i) };
            let mask_0f = _mm512_set1_epi8(0x0f);
            let mut facc = _mm512_setzero_ps();
            for (pidx, w_pair) in w_row.chunks_exact(34).enumerate() {
                let d_w0 = quant::e8m0_to_fp32_half(w_pair[0]);
                let d_w1 = quant::e8m0_to_fp32_half(w_pair[17]);
                let w_u = unsafe {
                    unpack_nibbles_pair_u8(w_pair.as_ptr().add(1), w_pair.as_ptr().add(18), mask_0f, lut)
                };
                let (a_512, bias512, ad0, ad1) = unsafe { load_act_pair_512_with_bias128(act, pidx * 2) };
                facc = unsafe { vnni_accum_pair_u8_1sc(w_u, a_512, bias512, d_w0 * ad0, d_w1 * ad1, facc) };
            }
            let mut sum = unsafe { hsum_ps_512_pair_exact(facc) };
            if (act.len() & 1) == 1 {
                let zero512 = _mm512_setzero_si512();
                let blk = &w_row[(act.len() - 1) * 17..];
                let a = &act[act.len() - 1];
                let d_w = quant::e8m0_to_fp32_half(blk[0]);
                let q16 = unsafe { _mm_loadu_si128(blk.as_ptr().add(1) as *const __m128i) };
                let q256 = _mm256_set_m128i(_mm_srli_epi16(q16, 4), q16);
                let nibs = _mm512_and_si512(_mm512_castsi256_si512(q256), mask_0f);
                let w_u = _mm512_shuffle_epi8(lut, nibs);
                let a256 = unsafe { _mm256_loadu_si256(a.qs.as_ptr() as *const __m256i) };
                let acc = _mm512_dpbusd_epi32(zero512, w_u, _mm512_castsi256_si512(a256));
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
            let mut facc = _mm512_setzero_ps();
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
                    let w_u = unsafe {
                        unpack_nibbles_pair_u8(
                            qs_all.as_ptr().add(ib0 * 16),
                            qs_all.as_ptr().add(ib1 * 16),
                            mask_0f,
                            lut,
                        )
                    };
                    let (a_512, bias512, ad0, ad1) =
                        unsafe { load_act_pair_512_with_bias128(act, bidx * 8 + ib0) };
                    facc = unsafe { vnni_accum_pair_u8_1sc(w_u, a_512, bias512, dl0 * ad0, dl1 * ad1, facc) };
                }
            }
            unsafe { hsum_ps_512_pair_exact(facc) }
        }
        QuantType::IQ3_S => {
            let zero512 = _mm512_setzero_si512();
            let mut facc = _mm512_setzero_ps();
            for (bidx, blk) in w_row.chunks_exact(110).enumerate() {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs = &blk[2..66];
                let qh = &blk[66..74];
                let signs = &blk[74..106];
                let scales = &blk[106..110];
                for ib in 0..4 {
                    let (w512, mask, db0, db1) = unsafe { unpack_iq3s_pair(qs, qh, signs, scales, d, ib) };
                    let (a512, a0d, a1d) = unsafe { load_act_pair_512(act, bidx * 8 + ib * 2) };
                    facc = unsafe { vnni_accum_pair_1sc(w512, a512, mask, zero512, db0 * a0d, db1 * a1d, facc) };
                }
            }
            unsafe { hsum_ps_512_pair_exact(facc) }
        }
        QuantType::IQ3_XXS => {
            let zero512 = _mm512_setzero_si512();
            let mut facc = _mm512_setzero_ps();
            for (bidx, blk) in w_row.chunks_exact(98).enumerate() {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs = &blk[2..66];
                let sas = &blk[66..98];
                for pair in 0..4 {
                    let ib0 = pair * 2;
                    let (w512, mask, db0, db1) = unsafe { unpack_iq3xxs_pair(qs, sas, d, ib0) };
                    let (a512, a0d, a1d) = unsafe { load_act_pair_512(act, bidx * 8 + ib0) };
                    facc = unsafe { vnni_accum_pair_1sc(w512, a512, mask, zero512, db0 * a0d, db1 * a1d, facc) };
                }
            }
            unsafe { hsum_ps_512_pair_exact(facc) }
        }
        QuantType::IQ2_S => {
            let zero512 = _mm512_setzero_si512();
            let mut facc = _mm512_setzero_ps();
            for (bidx, blk) in w_row.chunks_exact(82).enumerate() {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs = &blk[2..34];
                let sg = &blk[34..66];
                let qh = &blk[66..74];
                let sc = &blk[74..82];
                for pair in 0..4 {
                    let ib0 = pair * 2;
                    let (w512, mask, s00, s10, s01, s11) = unsafe { unpack_iq2s_pair(qs, sg, qh, sc, d, ib0) };
                    let (a512, a0d, a1d) = unsafe { load_act_pair_512(act, bidx * 8 + ib0) };
                    facc = unsafe {
                        vnni_accum_pair_2sc(
                            w512,
                            a512,
                            mask,
                            zero512,
                            a0d * s00,
                            a0d * s10,
                            a1d * s01,
                            a1d * s11,
                            facc,
                        )
                    };
                }
            }
            unsafe { hsum_ps_512_pair_exact(facc) }
        }
        QuantType::IQ2_XXS => {
            let zero512 = _mm512_setzero_si512();
            let mut facc = _mm512_setzero_ps();
            for (bidx, blk) in w_row.chunks_exact(66).enumerate() {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs = &blk[2..66];
                for pair in 0..4 {
                    let ib0 = pair * 2;
                    let (w512, mask, db0, db1) = unsafe { unpack_iq2xxs_pair(qs, d, ib0) };
                    let (a512, a0d, a1d) = unsafe { load_act_pair_512(act, bidx * 8 + ib0) };
                    facc = unsafe { vnni_accum_pair_1sc(w512, a512, mask, zero512, db0 * a0d, db1 * a1d, facc) };
                }
            }
            unsafe { hsum_ps_512_pair_exact(facc) }
        }
        QuantType::IQ2_XS => {
            let zero512 = _mm512_setzero_si512();
            let mut facc = _mm512_setzero_ps();
            for (bidx, blk) in w_row.chunks_exact(74).enumerate() {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs = &blk[2..66];
                let sc = &blk[66..74];
                for pair in 0..4 {
                    let ib0 = pair * 2;
                    let (w512, mask, s00, s10, s01, s11) = unsafe { unpack_iq2xs_pair(qs, sc, d, ib0) };
                    let (a512, a0d, a1d) = unsafe { load_act_pair_512(act, bidx * 8 + ib0) };
                    facc = unsafe {
                        vnni_accum_pair_2sc(
                            w512,
                            a512,
                            mask,
                            zero512,
                            s00 * a0d,
                            s10 * a0d,
                            s01 * a1d,
                            s11 * a1d,
                            facc,
                        )
                    };
                }
            }
            unsafe { hsum_ps_512_pair_exact(facc) }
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
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,fma,bmi2")]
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
        QuantType::IQ4_NL
        | QuantType::MXFP4
        | QuantType::IQ4_XS
        | QuantType::IQ3_S
        | QuantType::IQ3_XXS
        | QuantType::IQ2_S
        | QuantType::IQ2_XXS
        | QuantType::IQ2_XS => {
            unsafe { vec_dot2_multi_q8_avx512_vnni::<1>(qt, w_row0, w_row1, [act])[0] }
        }
        _ => (
            unsafe { vec_dot_q8_avx512_vnni(qt, w_row0, act) },
            unsafe { vec_dot_q8_avx512_vnni(qt, w_row1, act) },
        ),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,fma,bmi2")]
unsafe fn vec_dot2_multi_q8_avx512_vnni<const P: usize>(
    qt: QuantType,
    w_row0: &[u8],
    w_row1: &[u8],
    acts: [&[BlockQ8F]; P],
) -> [(f32, f32); P] {
    use std::arch::x86_64::*;
    if P == 0 {
        return [(0.0, 0.0); P];
    }
    let cols = acts[0].len() * 32;
    debug_assert_eq!(w_row0.len(), qt.row_bytes(cols));
    debug_assert_eq!(w_row1.len(), qt.row_bytes(cols));

    match qt {
        QuantType::MXFP4 => {
            let lut = unsafe { _mm512_load_si512(MXFP4_U8_LUT.0.as_ptr() as *const __m512i) };
            let mask_0f = _mm512_set1_epi8(0x0f);
            let mut facc_a = [_mm512_setzero_ps(); P];
            let mut facc_b = [_mm512_setzero_ps(); P];
            for (pidx, (wp0, wp1)) in w_row0
                .chunks_exact(34)
                .zip(w_row1.chunks_exact(34))
                .enumerate()
            {
                let d0_0 = quant::e8m0_to_fp32_half(wp0[0]);
                let d0_1 = quant::e8m0_to_fp32_half(wp0[17]);
                let w512_a = unsafe {
                    unpack_nibbles_pair_u8(wp0.as_ptr().add(1), wp0.as_ptr().add(18), mask_0f, lut)
                };
                let d1_0 = quant::e8m0_to_fp32_half(wp1[0]);
                let d1_1 = quant::e8m0_to_fp32_half(wp1[17]);
                let w512_b = unsafe {
                    unpack_nibbles_pair_u8(wp1.as_ptr().add(1), wp1.as_ptr().add(18), mask_0f, lut)
                };
                let act_idx0 = pidx * 2;
                for t in 0..P {
                    let (a512, bias512, ad0, ad1) =
                        unsafe { load_act_pair_512_with_bias128(acts[t], act_idx0) };
                    facc_a[t] = unsafe {
                        vnni_accum_pair_u8_1sc(w512_a, a512, bias512, d0_0 * ad0, d0_1 * ad1, facc_a[t])
                    };
                    facc_b[t] = unsafe {
                        vnni_accum_pair_u8_1sc(w512_b, a512, bias512, d1_0 * ad0, d1_1 * ad1, facc_b[t])
                    };
                }
            }
            let n_blocks = acts[0].len();
            let mut out: [(f32, f32); P] = std::array::from_fn(|t| unsafe {
                (hsum_ps_512_pair_exact(facc_a[t]), hsum_ps_512_pair_exact(facc_b[t]))
            });
            if (n_blocks & 1) == 1 {
                let zero512 = _mm512_setzero_si512();
                let off = (n_blocks - 1) * 17;
                let blk0 = &w_row0[off..];
                let blk1 = &w_row1[off..];
                let dw0 = quant::e8m0_to_fp32_half(blk0[0]);
                let dw1 = quant::e8m0_to_fp32_half(blk1[0]);
                let q16_0 = unsafe { _mm_loadu_si128(blk0.as_ptr().add(1) as *const __m128i) };
                let q16_1 = unsafe { _mm_loadu_si128(blk1.as_ptr().add(1) as *const __m128i) };
                let w_u0 = _mm512_shuffle_epi8(
                    lut,
                    _mm512_and_si512(
                        _mm512_castsi256_si512(_mm256_set_m128i(_mm_srli_epi16(q16_0, 4), q16_0)),
                        mask_0f,
                    ),
                );
                let w_u1 = _mm512_shuffle_epi8(
                    lut,
                    _mm512_and_si512(
                        _mm512_castsi256_si512(_mm256_set_m128i(_mm_srli_epi16(q16_1, 4), q16_1)),
                        mask_0f,
                    ),
                );
                for t in 0..P {
                    let a = &acts[t][n_blocks - 1];
                    let a256 = unsafe { _mm256_loadu_si256(a.qs.as_ptr() as *const __m256i) };
                    let a512 = _mm512_castsi256_si512(a256);
                    let raw0 = unsafe {
                        hsum_epi32_256(_mm512_castsi512_si256(_mm512_dpbusd_epi32(zero512, w_u0, a512)))
                    };
                    let raw1 = unsafe {
                        hsum_epi32_256(_mm512_castsi512_si256(_mm512_dpbusd_epi32(zero512, w_u1, a512)))
                    };
                    out[t].0 += dw0 * a.d * ((raw0 - 128 * a.sum) as f32);
                    out[t].1 += dw1 * a.d * ((raw1 - 128 * a.sum) as f32);
                }
            }
            out
        }
        QuantType::IQ4_NL => {
            let lut = unsafe { _mm512_load_si512(IQ4NL_U8_LUT.0.as_ptr() as *const __m512i) };
            let mask_0f = _mm512_set1_epi8(0x0f);
            let mut facc_a = [_mm512_setzero_ps(); P];
            let mut facc_b = [_mm512_setzero_ps(); P];
            for (pidx, (wp0, wp1)) in w_row0
                .chunks_exact(36)
                .zip(w_row1.chunks_exact(36))
                .enumerate()
            {
                let d0_0 = f16::from_le_bytes([wp0[0], wp0[1]]).to_f32();
                let d0_1 = f16::from_le_bytes([wp0[18], wp0[19]]).to_f32();
                let w512_a = unsafe {
                    unpack_nibbles_pair_u8(wp0.as_ptr().add(2), wp0.as_ptr().add(20), mask_0f, lut)
                };
                let d1_0 = f16::from_le_bytes([wp1[0], wp1[1]]).to_f32();
                let d1_1 = f16::from_le_bytes([wp1[18], wp1[19]]).to_f32();
                let w512_b = unsafe {
                    unpack_nibbles_pair_u8(wp1.as_ptr().add(2), wp1.as_ptr().add(20), mask_0f, lut)
                };
                let act_idx0 = pidx * 2;
                for t in 0..P {
                    let (a512, bias512, ad0, ad1) =
                        unsafe { load_act_pair_512_with_bias128(acts[t], act_idx0) };
                    facc_a[t] = unsafe {
                        vnni_accum_pair_u8_1sc(w512_a, a512, bias512, d0_0 * ad0, d0_1 * ad1, facc_a[t])
                    };
                    facc_b[t] = unsafe {
                        vnni_accum_pair_u8_1sc(w512_b, a512, bias512, d1_0 * ad0, d1_1 * ad1, facc_b[t])
                    };
                }
            }
            let n_blocks = acts[0].len();
            let mut out: [(f32, f32); P] = std::array::from_fn(|t| unsafe {
                (hsum_ps_512_pair_exact(facc_a[t]), hsum_ps_512_pair_exact(facc_b[t]))
            });
            if (n_blocks & 1) == 1 {
                let zero512 = _mm512_setzero_si512();
                let off = (n_blocks - 1) * 18;
                let blk0 = &w_row0[off..];
                let blk1 = &w_row1[off..];
                let dw0 = f16::from_le_bytes([blk0[0], blk0[1]]).to_f32();
                let dw1 = f16::from_le_bytes([blk1[0], blk1[1]]).to_f32();
                let q16_0 = unsafe { _mm_loadu_si128(blk0.as_ptr().add(2) as *const __m128i) };
                let q16_1 = unsafe { _mm_loadu_si128(blk1.as_ptr().add(2) as *const __m128i) };
                let w_u0 = _mm512_shuffle_epi8(
                    lut,
                    _mm512_and_si512(
                        _mm512_castsi256_si512(_mm256_set_m128i(_mm_srli_epi16(q16_0, 4), q16_0)),
                        mask_0f,
                    ),
                );
                let w_u1 = _mm512_shuffle_epi8(
                    lut,
                    _mm512_and_si512(
                        _mm512_castsi256_si512(_mm256_set_m128i(_mm_srli_epi16(q16_1, 4), q16_1)),
                        mask_0f,
                    ),
                );
                for t in 0..P {
                    let a = &acts[t][n_blocks - 1];
                    let a256 = unsafe { _mm256_loadu_si256(a.qs.as_ptr() as *const __m256i) };
                    let a512 = _mm512_castsi256_si512(a256);
                    let raw0 = unsafe {
                        hsum_epi32_256(_mm512_castsi512_si256(_mm512_dpbusd_epi32(zero512, w_u0, a512)))
                    };
                    let raw1 = unsafe {
                        hsum_epi32_256(_mm512_castsi512_si256(_mm512_dpbusd_epi32(zero512, w_u1, a512)))
                    };
                    out[t].0 += dw0 * a.d * ((raw0 - 128 * a.sum) as f32);
                    out[t].1 += dw1 * a.d * ((raw1 - 128 * a.sum) as f32);
                }
            }
            out
        }
        QuantType::IQ4_XS => {
            let lut = unsafe { _mm512_load_si512(IQ4NL_U8_LUT.0.as_ptr() as *const __m512i) };
            let mask_0f = _mm512_set1_epi8(0x0f);
            let mut facc_a = [_mm512_setzero_ps(); P];
            let mut facc_b = [_mm512_setzero_ps(); P];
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
                    let ls0_0 = (((sl0[ib0 / 2] >> (4 * (ib0 % 2))) & 0x0f) as i32)
                        | ((((sh0 >> (2 * ib0)) & 3) as i32) << 4);
                    let ls0_1 = (((sl0[ib1 / 2] >> (4 * (ib1 % 2))) & 0x0f) as i32)
                        | ((((sh0 >> (2 * ib1)) & 3) as i32) << 4);
                    let dw0_0 = d0 * ((ls0_0 - 32) as f32);
                    let dw0_1 = d0 * ((ls0_1 - 32) as f32);
                    let w512_a = unsafe {
                        unpack_nibbles_pair_u8(
                            qs0.as_ptr().add(ib0 * 16),
                            qs0.as_ptr().add(ib1 * 16),
                            mask_0f,
                            lut,
                        )
                    };

                    let ls1_0 = (((sl1[ib0 / 2] >> (4 * (ib0 % 2))) & 0x0f) as i32)
                        | ((((sh1 >> (2 * ib0)) & 3) as i32) << 4);
                    let ls1_1 = (((sl1[ib1 / 2] >> (4 * (ib1 % 2))) & 0x0f) as i32)
                        | ((((sh1 >> (2 * ib1)) & 3) as i32) << 4);
                    let dw1_0 = d1 * ((ls1_0 - 32) as f32);
                    let dw1_1 = d1 * ((ls1_1 - 32) as f32);
                    let w512_b = unsafe {
                        unpack_nibbles_pair_u8(
                            qs1.as_ptr().add(ib0 * 16),
                            qs1.as_ptr().add(ib1 * 16),
                            mask_0f,
                            lut,
                        )
                    };

                    let act_idx0 = bidx * 8 + ib0;
                    for t in 0..P {
                        let (a512, bias512, ad0, ad1) =
                            unsafe { load_act_pair_512_with_bias128(acts[t], act_idx0) };
                        facc_a[t] = unsafe {
                            vnni_accum_pair_u8_1sc(w512_a, a512, bias512, dw0_0 * ad0, dw0_1 * ad1, facc_a[t])
                        };
                        facc_b[t] = unsafe {
                            vnni_accum_pair_u8_1sc(w512_b, a512, bias512, dw1_0 * ad0, dw1_1 * ad1, facc_b[t])
                        };
                    }
                }
            }
            std::array::from_fn(|t| unsafe {
                (hsum_ps_512_pair_exact(facc_a[t]), hsum_ps_512_pair_exact(facc_b[t]))
            })
        }
        QuantType::IQ3_S => {
            let zero512 = _mm512_setzero_si512();
            let mut facc_a = [_mm512_setzero_ps(); P];
            let mut facc_b = [_mm512_setzero_ps(); P];
            for (bidx, (blk0, blk1)) in w_row0
                .chunks_exact(110)
                .zip(w_row1.chunks_exact(110))
                .enumerate()
            {
                let d_a = f16::from_le_bytes([blk0[0], blk0[1]]).to_f32();
                let qs_a = &blk0[2..66];
                let qh_a = &blk0[66..74];
                let sg_a = &blk0[74..106];
                let sc_a = &blk0[106..110];

                let d_b = f16::from_le_bytes([blk1[0], blk1[1]]).to_f32();
                let qs_b = &blk1[2..66];
                let qh_b = &blk1[66..74];
                let sg_b = &blk1[74..106];
                let sc_b = &blk1[106..110];

                for ib in 0..4 {
                    let act_idx0 = bidx * 8 + ib * 2;
                    let mut a512_arr = [zero512; P];
                    let mut ad0 = [0.0f32; P];
                    let mut ad1 = [0.0f32; P];
                    for t in 0..P {
                        let (a, d0, d1) = unsafe { load_act_pair_512(acts[t], act_idx0) };
                        a512_arr[t] = a;
                        ad0[t] = d0;
                        ad1[t] = d1;
                    }
                    let (w512_a, ma, db0_a, db1_a) = unsafe { unpack_iq3s_pair(qs_a, qh_a, sg_a, sc_a, d_a, ib) };
                    for t in 0..P {
                        facc_a[t] = unsafe {
                            vnni_accum_pair_1sc(w512_a, a512_arr[t], ma, zero512, db0_a * ad0[t], db1_a * ad1[t], facc_a[t])
                        };
                    }
                    let (w512_b, mb, db0_b, db1_b) = unsafe { unpack_iq3s_pair(qs_b, qh_b, sg_b, sc_b, d_b, ib) };
                    for t in 0..P {
                        facc_b[t] = unsafe {
                            vnni_accum_pair_1sc(w512_b, a512_arr[t], mb, zero512, db0_b * ad0[t], db1_b * ad1[t], facc_b[t])
                        };
                    }
                }
            }
            std::array::from_fn(|t| unsafe {
                (hsum_ps_512_pair_exact(facc_a[t]), hsum_ps_512_pair_exact(facc_b[t]))
            })
        }
        QuantType::IQ3_XXS => {
            let zero512 = _mm512_setzero_si512();
            let mut facc_a = [_mm512_setzero_ps(); P];
            let mut facc_b = [_mm512_setzero_ps(); P];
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
                    let act_idx0 = bidx * 8 + ib0;
                    let mut a512_arr = [zero512; P];
                    let mut ad0 = [0.0f32; P];
                    let mut ad1 = [0.0f32; P];
                    for t in 0..P {
                        let (a, d0, d1) = unsafe { load_act_pair_512(acts[t], act_idx0) };
                        a512_arr[t] = a;
                        ad0[t] = d0;
                        ad1[t] = d1;
                    }
                    let (w512_a, ma, db0_a, db1_a) = unsafe { unpack_iq3xxs_pair(qs_a, sas_a, d_a, ib0) };
                    for t in 0..P {
                        facc_a[t] = unsafe {
                            vnni_accum_pair_1sc(w512_a, a512_arr[t], ma, zero512, db0_a * ad0[t], db1_a * ad1[t], facc_a[t])
                        };
                    }
                    let (w512_b, mb, db0_b, db1_b) = unsafe { unpack_iq3xxs_pair(qs_b, sas_b, d_b, ib0) };
                    for t in 0..P {
                        facc_b[t] = unsafe {
                            vnni_accum_pair_1sc(w512_b, a512_arr[t], mb, zero512, db0_b * ad0[t], db1_b * ad1[t], facc_b[t])
                        };
                    }
                }
            }
            std::array::from_fn(|t| unsafe {
                (hsum_ps_512_pair_exact(facc_a[t]), hsum_ps_512_pair_exact(facc_b[t]))
            })
        }
        QuantType::IQ2_S => {
            let zero512 = _mm512_setzero_si512();
            let mut facc_a = [_mm512_setzero_ps(); P];
            let mut facc_b = [_mm512_setzero_ps(); P];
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
                    let act_idx0 = bidx * 8 + ib0;
                    let mut a512_arr = [zero512; P];
                    let mut ad0 = [0.0f32; P];
                    let mut ad1 = [0.0f32; P];
                    for t in 0..P {
                        let (a, d0, d1) = unsafe { load_act_pair_512(acts[t], act_idx0) };
                        a512_arr[t] = a;
                        ad0[t] = d0;
                        ad1[t] = d1;
                    }
                    let (w512_a, ma, s00_a, s10_a, s01_a, s11_a) =
                        unsafe { unpack_iq2s_pair(qs_a, sg_a, qh_a, sc_a, d_a, ib0) };
                    for t in 0..P {
                        facc_a[t] = unsafe {
                            vnni_accum_pair_2sc(
                                w512_a,
                                a512_arr[t],
                                ma,
                                zero512,
                                ad0[t] * s00_a,
                                ad0[t] * s10_a,
                                ad1[t] * s01_a,
                                ad1[t] * s11_a,
                                facc_a[t],
                            )
                        };
                    }
                    let (w512_b, mb, s00_b, s10_b, s01_b, s11_b) =
                        unsafe { unpack_iq2s_pair(qs_b, sg_b, qh_b, sc_b, d_b, ib0) };
                    for t in 0..P {
                        facc_b[t] = unsafe {
                            vnni_accum_pair_2sc(
                                w512_b,
                                a512_arr[t],
                                mb,
                                zero512,
                                ad0[t] * s00_b,
                                ad0[t] * s10_b,
                                ad1[t] * s01_b,
                                ad1[t] * s11_b,
                                facc_b[t],
                            )
                        };
                    }
                }
            }
            std::array::from_fn(|t| unsafe {
                (hsum_ps_512_pair_exact(facc_a[t]), hsum_ps_512_pair_exact(facc_b[t]))
            })
        }
        QuantType::IQ2_XXS => {
            let zero512 = _mm512_setzero_si512();
            let mut facc_a = [_mm512_setzero_ps(); P];
            let mut facc_b = [_mm512_setzero_ps(); P];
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
                    let act_idx0 = bidx * 8 + ib0;
                    let mut a512_arr = [zero512; P];
                    let mut ad0 = [0.0f32; P];
                    let mut ad1 = [0.0f32; P];
                    for t in 0..P {
                        let (a, d0, d1) = unsafe { load_act_pair_512(acts[t], act_idx0) };
                        a512_arr[t] = a;
                        ad0[t] = d0;
                        ad1[t] = d1;
                    }
                    let (w512_a, ma, db0_a, db1_a) = unsafe { unpack_iq2xxs_pair(qs_a, d_a, ib0) };
                    for t in 0..P {
                        facc_a[t] = unsafe {
                            vnni_accum_pair_1sc(w512_a, a512_arr[t], ma, zero512, db0_a * ad0[t], db1_a * ad1[t], facc_a[t])
                        };
                    }
                    let (w512_b, mb, db0_b, db1_b) = unsafe { unpack_iq2xxs_pair(qs_b, d_b, ib0) };
                    for t in 0..P {
                        facc_b[t] = unsafe {
                            vnni_accum_pair_1sc(w512_b, a512_arr[t], mb, zero512, db0_b * ad0[t], db1_b * ad1[t], facc_b[t])
                        };
                    }
                }
            }
            std::array::from_fn(|t| unsafe {
                (hsum_ps_512_pair_exact(facc_a[t]), hsum_ps_512_pair_exact(facc_b[t]))
            })
        }
        QuantType::IQ2_XS => {
            let zero512 = _mm512_setzero_si512();
            let mut facc_a = [_mm512_setzero_ps(); P];
            let mut facc_b = [_mm512_setzero_ps(); P];
            for (bidx, (blk0, blk1)) in w_row0
                .chunks_exact(74)
                .zip(w_row1.chunks_exact(74))
                .enumerate()
            {
                let d_a = f16::from_le_bytes([blk0[0], blk0[1]]).to_f32();
                let qs_a = &blk0[2..66];
                let sc_a = &blk0[66..74];
                let d_b = f16::from_le_bytes([blk1[0], blk1[1]]).to_f32();
                let qs_b = &blk1[2..66];
                let sc_b = &blk1[66..74];

                for pair in 0..4 {
                    let ib0 = pair * 2;
                    let act_idx0 = bidx * 8 + ib0;
                    let mut a512_arr = [zero512; P];
                    let mut ad0 = [0.0f32; P];
                    let mut ad1 = [0.0f32; P];
                    for t in 0..P {
                        let (a, d0, d1) = unsafe { load_act_pair_512(acts[t], act_idx0) };
                        a512_arr[t] = a;
                        ad0[t] = d0;
                        ad1[t] = d1;
                    }
                    let (w512_a, ma, s00_a, s10_a, s01_a, s11_a) =
                        unsafe { unpack_iq2xs_pair(qs_a, sc_a, d_a, ib0) };
                    for t in 0..P {
                        facc_a[t] = unsafe {
                            vnni_accum_pair_2sc(
                                w512_a,
                                a512_arr[t],
                                ma,
                                zero512,
                                s00_a * ad0[t],
                                s10_a * ad0[t],
                                s01_a * ad1[t],
                                s11_a * ad1[t],
                                facc_a[t],
                            )
                        };
                    }
                    let (w512_b, mb, s00_b, s10_b, s01_b, s11_b) =
                        unsafe { unpack_iq2xs_pair(qs_b, sc_b, d_b, ib0) };
                    for t in 0..P {
                        facc_b[t] = unsafe {
                            vnni_accum_pair_2sc(
                                w512_b,
                                a512_arr[t],
                                mb,
                                zero512,
                                s00_b * ad0[t],
                                s10_b * ad0[t],
                                s01_b * ad1[t],
                                s11_b * ad1[t],
                                facc_b[t],
                            )
                        };
                    }
                }
            }
            std::array::from_fn(|t| unsafe {
                (hsum_ps_512_pair_exact(facc_a[t]), hsum_ps_512_pair_exact(facc_b[t]))
            })
        }
        _ => std::array::from_fn(|t| unsafe { vec_dot2_q8_avx512_vnni(qt, w_row0, w_row1, acts[t]) }),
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
    work_chunks: Vec<(usize, usize, usize)>,
    tok_pair_offs: Vec<usize>,
    tok_pair_idxs: Vec<usize>,
    write_cursor: Vec<usize>,
    flat_pairs: Vec<(usize, f32)>,
    x_q8: Vec<BlockQ8F>,
    hiddens: Vec<f32>,
    h_q8_all: Vec<BlockQ8F>,
    pair_outs: Vec<f32>,
    ready_gis: Vec<usize>,
    cold_gis: Vec<usize>,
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
pub struct ColdExpertAosRef<'a> {
    pub packed: &'a [u8],
    pub slot_stride: usize,
    pub exp_to_cold: &'a [i32],
}

#[derive(Clone, Copy)]
struct ColdPackPtrs {
    gate_addr: usize,
    up_addr: usize,
    down_addr: usize,
    gate_stride: usize,
    up_stride: usize,
    down_stride: usize,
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
    moe_ffn_cpu_missed_ext_clamped(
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
    let gate_exp_bytes = n_ff * qt_gate.row_bytes(n_embd);
    let up_exp_bytes = n_ff * qt_up.row_bytes(n_embd);
    let down_exp_bytes = n_embd * qt_down.row_bytes(n_ff);
    let cp_ptrs = cold_pack.map(|cp| ColdPackPtrs {
        gate_addr: cp.gate.as_ptr() as usize,
        up_addr: cp.up.as_ptr() as usize,
        down_addr: cp.down.as_ptr() as usize,
        gate_stride: gate_exp_bytes,
        up_stride: up_exp_bytes,
        down_stride: down_exp_bytes,
        e2c_addr: cp.exp_to_cold.as_ptr() as usize,
        e2c_len: cp.exp_to_cold.len(),
    });
    if swiglu_limit > 0.0 {
        moe_ffn_cpu_missed_ext_impl::<true>(
            x_all, expert_ids_all, expert_weights_all, exp_to_gpu_slot, nt, top_k,
            qt_gate, w_gate, qt_up, w_up, qt_down, w_down, n_embd, n_ff, pool, out_all,
            pre_x_q8, cp_ptrs, swiglu_limit, None, None,
        )
    } else {
        moe_ffn_cpu_missed_ext_impl::<false>(
            x_all, expert_ids_all, expert_weights_all, exp_to_gpu_slot, nt, top_k,
            qt_gate, w_gate, qt_up, w_up, qt_down, w_down, n_embd, n_ff, pool, out_all,
            pre_x_q8, cp_ptrs, 0.0, None, None,
        )
    }
}

/// Variant accepting AoS-packed cold experts (`[gate || up || down]` per slot at `slot_stride`)
/// alongside warm DDR5 `mmap` experts (`exp_to_cold[exp] < 0`).
#[allow(clippy::too_many_arguments)]
pub fn moe_ffn_cpu_missed_aos_clamped(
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
    cold_aos: Option<ColdExpertAosRef<'_>>,
    swiglu_limit: f32,
) -> usize {
    moe_ffn_cpu_missed_aos_clamped_async_cold(
        x_all, expert_ids_all, expert_weights_all, exp_to_gpu_slot, nt, top_k,
        qt_gate, w_gate, qt_up, w_up, qt_down, w_down, n_embd, n_ff, pool, out_all,
        pre_x_q8, cold_aos, swiglu_limit, None, || {},
    )
}

/// AoS-packed variant that overlaps ready experts' Phase 1 (`Gate + Up`) compute with in-flight
/// `O_DIRECT` tail reads flagged in `fetching_mask`, invoking `wait_cold` before Phase 1b.
#[allow(clippy::too_many_arguments)]
pub fn moe_ffn_cpu_missed_aos_clamped_async_cold<F>(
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
    cold_aos: Option<ColdExpertAosRef<'_>>,
    swiglu_limit: f32,
    fetching_mask: Option<&[u64]>,
    mut wait_cold: F,
) -> usize
where
    F: FnMut(),
{
    let gate_exp_bytes = n_ff * qt_gate.row_bytes(n_embd);
    let up_exp_bytes = n_ff * qt_up.row_bytes(n_embd);
    let down_exp_bytes = n_embd * qt_down.row_bytes(n_ff);
    let cp_ptrs = cold_aos.map(|ca| {
        assert!(
            ca.slot_stride >= gate_exp_bytes + up_exp_bytes + down_exp_bytes,
            "AoS slot_stride={} < exp_bytes={}",
            ca.slot_stride,
            gate_exp_bytes + up_exp_bytes + down_exp_bytes
        );
        let gate_addr = ca.packed.as_ptr() as usize;
        let up_addr = gate_addr + gate_exp_bytes;
        let down_addr = up_addr + up_exp_bytes;
        ColdPackPtrs {
            gate_addr,
            up_addr,
            down_addr,
            gate_stride: ca.slot_stride,
            up_stride: ca.slot_stride,
            down_stride: ca.slot_stride,
            e2c_addr: ca.exp_to_cold.as_ptr() as usize,
            e2c_len: ca.exp_to_cold.len(),
        }
    });
    let wc_opt: Option<&mut dyn FnMut()> = fetching_mask.map(|_| &mut wait_cold as &mut dyn FnMut());
    if swiglu_limit > 0.0 {
        moe_ffn_cpu_missed_ext_impl::<true>(
            x_all, expert_ids_all, expert_weights_all, exp_to_gpu_slot, nt, top_k,
            qt_gate, w_gate, qt_up, w_up, qt_down, w_down, n_embd, n_ff, pool, out_all,
            pre_x_q8, cp_ptrs, swiglu_limit, fetching_mask, wc_opt,
        )
    } else {
        moe_ffn_cpu_missed_ext_impl::<false>(
            x_all, expert_ids_all, expert_weights_all, exp_to_gpu_slot, nt, top_k,
            qt_gate, w_gate, qt_up, w_up, qt_down, w_down, n_embd, n_ff, pool, out_all,
            pre_x_q8, cp_ptrs, 0.0, fetching_mask, wc_opt,
        )
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_gu_range<const P: usize, const CLAMPED: bool>(
    qt_gate: QuantType,
    qt_up: QuantType,
    g_exp: &[u8],
    u_exp: &[u8],
    grb: usize,
    urb: usize,
    r_start: usize,
    r_end: usize,
    xq_all: &[BlockQ8F],
    x_blocks: usize,
    x_idxs: [usize; P],
    p_base: usize,
    h_ptr: *mut f32,
    n_ff: usize,
    swiglu_limit: f32,
) {
    let acts: [&[BlockQ8F]; P] = std::array::from_fn(|t| {
        let xi = x_idxs[t];
        &xq_all[xi * x_blocks..(xi + 1) * x_blocks]
    });
    if qt_gate == qt_up {
        #[cfg(target_arch = "x86_64")]
        if has_avx512_vnni_bmi2() {
            for r in r_start..r_end {
                let gr = &g_exp[r * grb..(r + 1) * grb];
                let ur = &u_exp[r * urb..(r + 1) * urb];
                let res = unsafe { vec_dot2_multi_q8_avx512_vnni::<P>(qt_gate, gr, ur, acts) };
                for (t, &(g, u)) in res.iter().enumerate() {
                    unsafe {
                        *h_ptr.add((p_base + t) * n_ff + r) =
                            eval_swiglu_ct::<CLAMPED>(g, u, swiglu_limit);
                    }
                }
            }
            return;
        }
        for r in r_start..r_end {
            let gr = &g_exp[r * grb..(r + 1) * grb];
            let ur = &u_exp[r * urb..(r + 1) * urb];
            let res = vec_dot2_multi_q8_fast::<P>(qt_gate, gr, ur, acts);
            for (t, &(g, u)) in res.iter().enumerate() {
                unsafe {
                    *h_ptr.add((p_base + t) * n_ff + r) =
                        eval_swiglu_ct::<CLAMPED>(g, u, swiglu_limit);
                }
            }
        }
    } else {
        for r in r_start..r_end {
            let gr = &g_exp[r * grb..(r + 1) * grb];
            let ur = &u_exp[r * urb..(r + 1) * urb];
            for (t, &act) in acts.iter().enumerate() {
                let g = vec_dot_q8_fast(qt_gate, gr, act);
                let u = vec_dot_q8_fast(qt_up, ur, act);
                unsafe {
                    *h_ptr.add((p_base + t) * n_ff + r) =
                        eval_swiglu_ct::<CLAMPED>(g, u, swiglu_limit);
                }
            }
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_down_chunk<const P: usize>(
    qt_down: QuantType,
    d_exp: &[u8],
    drb: usize,
    r_start: usize,
    r_end: usize,
    local_acc: &mut [f32],
    nt_active: usize,
    hq_all: &[BlockQ8F],
    h_blocks: usize,
    p_base: usize,
    tcs: [usize; P],
    wts: [f32; P],
) {
    let hqs: [&[BlockQ8F]; P] = std::array::from_fn(|t| {
        let p = p_base + t;
        &hq_all[p * h_blocks..(p + 1) * h_blocks]
    });
    let mut r = r_start;
    #[cfg(target_arch = "x86_64")]
    let use_avx512 = has_avx512_vnni_bmi2();
    while r + 1 < r_end {
        let d_row0 = &d_exp[r * drb..(r + 1) * drb];
        let d_row1 = &d_exp[(r + 1) * drb..(r + 2) * drb];
        #[cfg(target_arch = "x86_64")]
        let res = if use_avx512 {
            unsafe { vec_dot2_multi_q8_avx512_vnni::<P>(qt_down, d_row0, d_row1, hqs) }
        } else {
            vec_dot2_multi_q8_fast::<P>(qt_down, d_row0, d_row1, hqs)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let res = vec_dot2_multi_q8_fast::<P>(qt_down, d_row0, d_row1, hqs);
        let (acc_row0, acc_row1) = local_acc
            [(r - r_start) * nt_active..(r + 2 - r_start) * nt_active]
            .split_at_mut(nt_active);
        for (t, &(v0, v1)) in res.iter().enumerate() {
            let tc = tcs[t];
            let wt = wts[t];
            acc_row0[tc] += wt * v0;
            acc_row1[tc] += wt * v1;
        }
        r += 2;
    }
    if r < r_end {
        let d_row = &d_exp[r * drb..(r + 1) * drb];
        let acc_row = &mut local_acc[(r - r_start) * nt_active..(r - r_start + 1) * nt_active];
        for (t, &hq) in hqs.iter().enumerate() {
            acc_row[tcs[t]] += wts[t] * vec_dot_q8_fast(qt_down, d_row, hq);
        }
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
    cp_ptrs: Option<ColdPackPtrs>,
    swiglu_limit: f32,
    fetching_mask: Option<&[u64]>,
    mut wait_cold: Option<&mut dyn FnMut()>,
) -> usize {
    assert_eq!(x_all.len(), nt * n_embd);
    assert_eq!(out_all.len(), nt * n_embd);
    assert_eq!(expert_ids_all.len(), nt * top_k);
    assert_eq!(expert_weights_all.len(), nt * top_k);

    if nt == 0 || top_k == 0 {
        if let Some(wc) = wait_cold.as_deref_mut() {
            wc();
        }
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
            if let Some(wc) = wait_cold.as_deref_mut() {
                wc();
            }
            out_all.fill(0.0);
            return 0;
        }

        let grb = qt_gate.row_bytes(n_embd);
        let urb = qt_up.row_bytes(n_embd);
        let drb = qt_down.row_bytes(n_ff);
        let gate_exp_bytes = n_ff * grb;
        let up_exp_bytes = n_ff * urb;
        let down_exp_bytes = n_embd * drb;

        sc.unique_exps.sort_unstable();
        if cp_ptrs.is_none()
            && w_gate.len() >= 512 * 1024 * 1024
            && (1..=32).contains(&sc.unique_exps.len())
        {
            // Order warm (DDR5-resident) missed experts before cold (NVMe) experts and trigger
            // bounded asynchronous MADV_WILLNEED DMA for up to 4 cold experts behind x_q8/Phase 1.
            let mut warm_count = 0usize;
            if sc.unique_exps.len() > 1 {
                for i in 0..sc.unique_exps.len() {
                    let exp = sc.unique_exps[i];
                    if is_expert_slices_resident(
                        w_gate,
                        w_up,
                        w_down,
                        exp,
                        gate_exp_bytes,
                        up_exp_bytes,
                        down_exp_bytes,
                    ) {
                        if i != warm_count {
                            sc.unique_exps[warm_count..=i].rotate_right(1);
                        }
                        warm_count += 1;
                    }
                }
            } else if is_expert_slices_resident(
                w_gate,
                w_up,
                w_down,
                sc.unique_exps[0],
                gate_exp_bytes,
                up_exp_bytes,
                down_exp_bytes,
            ) {
                warm_count = 1;
            }
            for &exp in sc.unique_exps[warm_count..].iter().take(8) {
                let g_off = exp * gate_exp_bytes;
                let u_off = exp * up_exp_bytes;
                let d_off = exp * down_exp_bytes;
                if let Some(g) = w_gate.get(g_off..g_off + gate_exp_bytes) {
                    advise_willneed_slice(g);
                }
                if let Some(u) = w_up.get(u_off..u_off + up_exp_bytes) {
                    advise_willneed_slice(u);
                }
                if let Some(d) = w_down.get(d_off..d_off + down_exp_bytes) {
                    advise_willneed_slice(d);
                }
            }
        }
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

        // Phase 1: Gate + Up + SiLU (weight-stationary multi-token dual-row VNNI + Phase 1a/2a vs cold-NVMe overlap)
        let target_tiles = 64usize;
        let run_phase1_subset = |subset_addr: usize, subset_len: usize| {
            if subset_len == 0 {
                return;
            }
            let gu_tiles = if subset_len <= target_tiles {
                (target_tiles / subset_len).clamp(2, 32)
            } else {
                1
            };
            let gu_chunk = n_ff.div_ceil(gu_tiles);
            pool.dispatch(subset_len * gu_tiles, |task| {
                let si = task / gu_tiles;
                let tile = task % gu_tiles;
                let r_start = tile * gu_chunk;
                let r_end = (r_start + gu_chunk).min(n_ff);
                if r_start >= r_end {
                    return;
                }
                let gi = if subset_addr == 0 {
                    si
                } else {
                    unsafe { *(subset_addr as *const usize).add(si) }
                };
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
                            std::slice::from_raw_parts((cp.gate_addr as *const u8).add(ci * cp.gate_stride), gate_exp_bytes),
                            std::slice::from_raw_parts((cp.up_addr as *const u8).add(ci * cp.up_stride), up_exp_bytes),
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

                let get_xi = |p: usize| -> usize {
                    let tc = pairs[p].0;
                    if sparse_pre { atoks[tc] } else { tc }
                };
                let h_ptr = h_addr as *mut f32;
                let mut off = start;
                while end - off > 5 {
                    let x_idxs = [get_xi(off), get_xi(off + 1), get_xi(off + 2), get_xi(off + 3)];
                    unsafe {
                        eval_gu_range::<4, CLAMPED>(
                            qt_gate, qt_up, g_exp, u_exp, grb, urb, r_start, r_end,
                            xq_all, x_blocks, x_idxs, off, h_ptr, n_ff, swiglu_limit,
                        );
                    }
                    off += 4;
                }
                match end - off {
                    1 => unsafe {
                        eval_gu_range::<1, CLAMPED>(
                            qt_gate, qt_up, g_exp, u_exp, grb, urb, r_start, r_end,
                            xq_all, x_blocks, [get_xi(off)], off, h_ptr, n_ff, swiglu_limit,
                        );
                    },
                    2 => unsafe {
                        eval_gu_range::<2, CLAMPED>(
                            qt_gate, qt_up, g_exp, u_exp, grb, urb, r_start, r_end,
                            xq_all, x_blocks, [get_xi(off), get_xi(off + 1)], off, h_ptr, n_ff, swiglu_limit,
                        );
                    },
                    3 => unsafe {
                        eval_gu_range::<3, CLAMPED>(
                            qt_gate, qt_up, g_exp, u_exp, grb, urb, r_start, r_end,
                            xq_all, x_blocks, [get_xi(off), get_xi(off + 1), get_xi(off + 2)], off, h_ptr, n_ff, swiglu_limit,
                        );
                    },
                    4 => unsafe {
                        eval_gu_range::<4, CLAMPED>(
                            qt_gate, qt_up, g_exp, u_exp, grb, urb, r_start, r_end,
                            xq_all, x_blocks,
                            [get_xi(off), get_xi(off + 1), get_xi(off + 2), get_xi(off + 3)],
                            off, h_ptr, n_ff, swiglu_limit,
                        );
                    },
                    5 => unsafe {
                        eval_gu_range::<5, CLAMPED>(
                            qt_gate, qt_up, g_exp, u_exp, grb, urb, r_start, r_end,
                            xq_all, x_blocks,
                            [get_xi(off), get_xi(off + 1), get_xi(off + 2), get_xi(off + 3), get_xi(off + 4)],
                            off, h_ptr, n_ff, swiglu_limit,
                        );
                    },
                    _ => {}
                }
            });
        };

        let h_blocks = n_ff / 32;
        let need_hq = missed_count * h_blocks;
        if sc.h_q8_all.len() < need_hq {
            sc.h_q8_all.resize(need_hq, ZERO_Q8F);
        }
        let hq_mut_addr = sc.h_q8_all.as_mut_ptr() as usize;
        let hq_addr = sc.h_q8_all.as_ptr() as usize;
        let out_addr = out_all.as_mut_ptr() as usize;

        let quantize_hq_range = |gi_start: usize, gi_end: usize| {
            if gi_start >= gi_end {
                return;
            }
            let (p_start, _) = unsafe { *(range_addr as *const (usize, usize)).add(gi_start) };
            let (_, p_end) = unsafe { *(range_addr as *const (usize, usize)).add(gi_end - 1) };
            let count = p_end.saturating_sub(p_start);
            if count >= 16 {
                pool.dispatch(count, |idx| {
                    let p = p_start + idx;
                    let hs = unsafe {
                        std::slice::from_raw_parts((h_addr as *const f32).add(p * n_ff), n_ff)
                    };
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (hq_mut_addr as *mut BlockQ8F).add(p * h_blocks),
                            h_blocks,
                        )
                    };
                    quantize_q8_f32_into(hs, dst);
                });
            } else {
                for p in p_start..p_end {
                    let hs = unsafe {
                        std::slice::from_raw_parts((h_addr as *const f32).add(p * n_ff), n_ff)
                    };
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (hq_mut_addr as *mut BlockQ8F).add(p * h_blocks),
                            h_blocks,
                        )
                    };
                    quantize_q8_f32_into(hs, dst);
                }
            }
        };

        let can_tile_down = nt_active <= 1024 && missed_count <= 10240;
        let run_phase2_tiled_range =
            |gi_start: usize, gi_end: usize, seed_from_out: bool| {
                if gi_start >= gi_end {
                    return;
                }
                let down_tiles = 64usize;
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
                        let exps =
                            unsafe { std::slice::from_raw_parts(exp_addr as *const usize, n_groups) };
                        let ranges = unsafe {
                            std::slice::from_raw_parts(
                                range_addr as *const (usize, usize),
                                n_groups,
                            )
                        };
                        let pairs = unsafe {
                            std::slice::from_raw_parts(
                                pair_addr as *const (usize, f32),
                                missed_count,
                            )
                        };
                        let hq_all = unsafe {
                            std::slice::from_raw_parts(
                                hq_addr as *const BlockQ8F,
                                missed_count * h_blocks,
                            )
                        };
                        let atoks = unsafe {
                            std::slice::from_raw_parts(atok_addr as *const usize, nt_active)
                        };
                        let out_sl = unsafe {
                            std::slice::from_raw_parts_mut(out_addr as *mut f32, nt * n_embd)
                        };

                        if seed_from_out {
                            for r in r_start..r_end {
                                let acc_row = &mut local_acc
                                    [(r - r_start) * nt_active..(r - r_start + 1) * nt_active];
                                for (tc, &orig_t) in atoks.iter().enumerate() {
                                    acc_row[tc] = out_sl[orig_t * n_embd + r];
                                }
                            }
                        } else {
                            local_acc[..needed].fill(0.0);
                        }

                        for gi in gi_start..gi_end {
                            let exp = exps[gi];
                            let (start, end) = ranges[gi];
                            let d_exp = if let Some(cp) = cp_ptrs
                                && let Some(ci) = unsafe { cp.lookup_cold_idx(exp) }
                            {
                                unsafe {
                                    std::slice::from_raw_parts(
                                        (cp.down_addr as *const u8).add(ci * cp.down_stride),
                                        down_exp_bytes,
                                    )
                                }
                            } else {
                                unsafe {
                                    std::slice::from_raw_parts(
                                        (d_addr as *const u8).add(exp * down_exp_bytes),
                                        down_exp_bytes,
                                    )
                                }
                            };
                            let mut off = start;
                            while end - off > 5 {
                                let (tc0, wt0) = pairs[off];
                                let (tc1, wt1) = pairs[off + 1];
                                let (tc2, wt2) = pairs[off + 2];
                                let (tc3, wt3) = pairs[off + 3];
                                unsafe {
                                    eval_down_chunk::<4>(
                                        qt_down,
                                        d_exp,
                                        drb,
                                        r_start,
                                        r_end,
                                        &mut local_acc,
                                        nt_active,
                                        hq_all,
                                        h_blocks,
                                        off,
                                        [tc0, tc1, tc2, tc3],
                                        [wt0, wt1, wt2, wt3],
                                    );
                                }
                                off += 4;
                            }
                            match end - off {
                                1 => {
                                    let (tc0, wt0) = pairs[off];
                                    unsafe {
                                        eval_down_chunk::<1>(
                                            qt_down,
                                            d_exp,
                                            drb,
                                            r_start,
                                            r_end,
                                            &mut local_acc,
                                            nt_active,
                                            hq_all,
                                            h_blocks,
                                            off,
                                            [tc0],
                                            [wt0],
                                        );
                                    }
                                }
                                2 => {
                                    let (tc0, wt0) = pairs[off];
                                    let (tc1, wt1) = pairs[off + 1];
                                    unsafe {
                                        eval_down_chunk::<2>(
                                            qt_down,
                                            d_exp,
                                            drb,
                                            r_start,
                                            r_end,
                                            &mut local_acc,
                                            nt_active,
                                            hq_all,
                                            h_blocks,
                                            off,
                                            [tc0, tc1],
                                            [wt0, wt1],
                                        );
                                    }
                                }
                                3 => {
                                    let (tc0, wt0) = pairs[off];
                                    let (tc1, wt1) = pairs[off + 1];
                                    let (tc2, wt2) = pairs[off + 2];
                                    unsafe {
                                        eval_down_chunk::<3>(
                                            qt_down,
                                            d_exp,
                                            drb,
                                            r_start,
                                            r_end,
                                            &mut local_acc,
                                            nt_active,
                                            hq_all,
                                            h_blocks,
                                            off,
                                            [tc0, tc1, tc2],
                                            [wt0, wt1, wt2],
                                        );
                                    }
                                }
                                4 => {
                                    let (tc0, wt0) = pairs[off];
                                    let (tc1, wt1) = pairs[off + 1];
                                    let (tc2, wt2) = pairs[off + 2];
                                    let (tc3, wt3) = pairs[off + 3];
                                    unsafe {
                                        eval_down_chunk::<4>(
                                            qt_down,
                                            d_exp,
                                            drb,
                                            r_start,
                                            r_end,
                                            &mut local_acc,
                                            nt_active,
                                            hq_all,
                                            h_blocks,
                                            off,
                                            [tc0, tc1, tc2, tc3],
                                            [wt0, wt1, wt2, wt3],
                                        );
                                    }
                                }
                                5 => {
                                    let (tc0, wt0) = pairs[off];
                                    let (tc1, wt1) = pairs[off + 1];
                                    let (tc2, wt2) = pairs[off + 2];
                                    let (tc3, wt3) = pairs[off + 3];
                                    let (tc4, wt4) = pairs[off + 4];
                                    unsafe {
                                        eval_down_chunk::<5>(
                                            qt_down,
                                            d_exp,
                                            drb,
                                            r_start,
                                            r_end,
                                            &mut local_acc,
                                            nt_active,
                                            hq_all,
                                            h_blocks,
                                            off,
                                            [tc0, tc1, tc2, tc3, tc4],
                                            [wt0, wt1, wt2, wt3, wt4],
                                        );
                                    }
                                }
                                _ => {}
                            }
                        }

                        for r in r_start..r_end {
                            let acc_row = &local_acc
                                [(r - r_start) * nt_active..(r - r_start + 1) * nt_active];
                            for (tc, &orig_t) in atoks.iter().enumerate() {
                                out_sl[orig_t * n_embd + r] = acc_row[tc];
                            }
                        }
                    });
                });
            };

        let gu_exp_bytes = (gate_exp_bytes + up_exp_bytes) as u64;
        let mut down_already_done = false;
        if let (Some(fmask), Some(wc)) = (fetching_mask, wait_cold.as_deref_mut()) {
            sc.ready_gis.clear();
            sc.cold_gis.clear();
            for (gi, &exp) in sc.unique_exps.iter().enumerate() {
                let w = exp >> 6;
                let is_fetching = w < fmask.len() && (fmask[w] & (1u64 << (exp & 63))) != 0;
                if is_fetching {
                    sc.cold_gis.push(gi);
                } else {
                    sc.ready_gis.push(gi);
                }
            }
            if sc.ready_gis.is_empty() {
                {
                    let _sp = airig_trace::SpanGuard::enter(
                        airig_trace::TraceLane::NvmeIo,
                        "cpu_moe_wait_cold_nvme",
                        None,
                    );
                    wc();
                }
                let mut sp = airig_trace::SpanGuard::enter(
                    airig_trace::TraceLane::CpuAvx512,
                    "cpu_moe_phase1b_cold",
                    None,
                );
                sp.add_work((n_groups as u64) * gu_exp_bytes, n_groups as u32);
                run_phase1_subset(0, n_groups);
            } else if sc.cold_gis.is_empty() {
                {
                    let mut sp = airig_trace::SpanGuard::enter(
                        airig_trace::TraceLane::CpuAvx512,
                        "cpu_moe_phase1a_ready",
                        None,
                    );
                    sp.add_work((n_groups as u64) * gu_exp_bytes, n_groups as u32);
                    run_phase1_subset(0, n_groups);
                }
                if can_tile_down {
                    let mut dsp = airig_trace::SpanGuard::enter(
                        airig_trace::TraceLane::CpuAvx512,
                        "cpu_moe_down",
                        None,
                    );
                    dsp.add_work((n_groups as u64) * (down_exp_bytes as u64), n_groups as u32);
                    quantize_hq_range(0, n_groups);
                    run_phase2_tiled_range(0, n_groups, false);
                    down_already_done = true;
                }
                let _sp = airig_trace::SpanGuard::enter(
                    airig_trace::TraceLane::NvmeIo,
                    "cpu_moe_wait_cold_nvme",
                    None,
                );
                wc();
            } else {
                let ready_ptr = sc.ready_gis.as_ptr() as usize;
                let ready_len = sc.ready_gis.len();
                let cold_ptr = sc.cold_gis.as_ptr() as usize;
                let cold_len = sc.cold_gis.len();
                // Contiguous ready prefix `[0..prefix_ready_len)` (all AREX DDR5 warm experts
                // plus any lower-ID GTT tail-cache hits) evaluates Down (`Phase 2a`) inside the
                // async io_uring NVMe shadow while preserving exact 0-ULP left-to-right f32 order!
                let prefix_ready_len = sc
                    .ready_gis
                    .iter()
                    .enumerate()
                    .take_while(|&(idx, &gi)| idx == gi)
                    .count();
                {
                    let mut sp = airig_trace::SpanGuard::enter(
                        airig_trace::TraceLane::CpuAvx512,
                        "cpu_moe_phase1a_ready",
                        None,
                    );
                    sp.add_work((ready_len as u64) * gu_exp_bytes, ready_len as u32);
                    run_phase1_subset(ready_ptr, ready_len);
                }
                if can_tile_down && prefix_ready_len > 0 {
                    let mut dsp = airig_trace::SpanGuard::enter(
                        airig_trace::TraceLane::CpuAvx512,
                        "cpu_moe_down",
                        None,
                    );
                    dsp.add_work(
                        (prefix_ready_len as u64) * (down_exp_bytes as u64),
                        prefix_ready_len as u32,
                    );
                    quantize_hq_range(0, prefix_ready_len);
                    run_phase2_tiled_range(0, prefix_ready_len, false);
                }
                {
                    let _sp = airig_trace::SpanGuard::enter(
                        airig_trace::TraceLane::NvmeIo,
                        "cpu_moe_wait_cold_nvme",
                        None,
                    );
                    wc();
                }
                // Phase 1b: compute newly arrived cold groups.
                {
                    let mut sp = airig_trace::SpanGuard::enter(
                        airig_trace::TraceLane::CpuAvx512,
                        "cpu_moe_phase1b_cold",
                        None,
                    );
                    sp.add_work((cold_len as u64) * gu_exp_bytes, cold_len as u32);
                    run_phase1_subset(cold_ptr, cold_len);
                }
                if can_tile_down && prefix_ready_len > 0 {
                    let rem_groups = n_groups - prefix_ready_len;
                    let mut dsp = airig_trace::SpanGuard::enter(
                        airig_trace::TraceLane::CpuAvx512,
                        "cpu_moe_down",
                        None,
                    );
                    dsp.add_work(
                        (rem_groups as u64) * (down_exp_bytes as u64),
                        rem_groups as u32,
                    );
                    quantize_hq_range(prefix_ready_len, n_groups);
                    run_phase2_tiled_range(prefix_ready_len, n_groups, true);
                    down_already_done = true;
                }
            }
        } else {
            let mut sp = airig_trace::SpanGuard::enter(
                airig_trace::TraceLane::CpuAvx512,
                "cpu_moe_phase1a_ready",
                None,
            );
            sp.add_work((n_groups as u64) * gu_exp_bytes, n_groups as u32);
            run_phase1_subset(0, n_groups);
        }

        if !down_already_done {
            let mut _down_span = airig_trace::SpanGuard::enter(
                airig_trace::TraceLane::CpuAvx512,
                "cpu_moe_down",
                None,
            );
            _down_span.add_work((n_groups as u64) * (down_exp_bytes as u64), n_groups as u32);

            quantize_hq_range(0, n_groups);

            // Phase 2: Down projection (`64` disjoint row tiles for balanced work-stealing across Zen 4 cores, dual-row VNNI)
            if can_tile_down {
                run_phase2_tiled_range(0, n_groups, false);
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
                    let pairs = unsafe {
                        std::slice::from_raw_parts(pair_addr as *const (usize, f32), missed_count)
                    };
                    let hq_all = unsafe {
                        std::slice::from_raw_parts(
                            hq_addr as *const BlockQ8F,
                            missed_count * h_blocks,
                        )
                    };
                    let d_exp = if let Some(cp) = cp_ptrs
                        && let Some(ci) = unsafe { cp.lookup_cold_idx(exp) }
                    {
                        unsafe {
                            std::slice::from_raw_parts(
                                (cp.down_addr as *const u8).add(ci * cp.down_stride),
                                down_exp_bytes,
                            )
                        }
                    } else {
                        unsafe {
                            std::slice::from_raw_parts(
                                (d_addr as *const u8).add(exp * down_exp_bytes),
                                down_exp_bytes,
                            )
                        }
                    };
                    let outs_mut =
                        unsafe { &mut *(go_addr as *mut Vec<(usize, Vec<f32>)>).add(gi) };

                    for r in 0..n_embd {
                        let dr = &d_exp[r * drb..(r + 1) * drb];
                        for p in start..end {
                            let hq = &hq_all[p * h_blocks..(p + 1) * h_blocks];
                            outs_mut[p - start].1[r] =
                                pairs[p].1 * vec_dot_q8_fast(qt_down, dr, hq);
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

        // Partition groups into L3-friendly `(exp, sub_start, sub_end)` chunks (`<= 8` pairs = `2 x P=4`,
        // optimal on Zen 4 where `P=4` uses 8 `zmm` accumulators at `49.7 us/tok`) so heavy outlier
        // experts load-balance across all Zen 4 cores without straggler skew while sharing the 32 MiB L3.
        sc.work_chunks.clear();
        for (gi, &exp) in sc.unique_exps.iter().enumerate() {
            let (start, end) = sc.group_ranges[gi];
            let m = end - start;
            if m <= 9 {
                sc.work_chunks.push((exp, start, end));
            } else {
                let mut cur = start;
                while end - cur > 12 {
                    sc.work_chunks.push((exp, cur, cur + 8));
                    cur += 8;
                }
                let rem = end - cur;
                if rem > 9 {
                    let half = rem / 2;
                    sc.work_chunks.push((exp, cur, cur + half));
                    sc.work_chunks.push((exp, cur + half, end));
                } else if rem > 0 {
                    sc.work_chunks.push((exp, cur, end));
                }
            }
        }

        let xq_addr = sc.x_q8.as_ptr() as usize;
        let g_addr = w_gate.as_ptr() as usize;
        let u_addr = w_up.as_ptr() as usize;
        let d_addr = w_down.as_ptr() as usize;
        let chunk_addr = sc.work_chunks.as_ptr() as usize;
        let n_chunks = sc.work_chunks.len();
        let pair_addr = sc.flat_pairs.as_ptr() as usize;
        let hid_addr = sc.hiddens.as_mut_ptr() as usize;
        let hq_addr = sc.h_q8_all.as_mut_ptr() as usize;
        let po_addr = sc.pair_outs.as_mut_ptr() as usize;

        let host_res = pool.run_while_host(
            n_chunks,
            |wi| {
                let (exp, start, end) = unsafe { *(chunk_addr as *const (usize, usize, usize)).add(wi) };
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
                let h_ptr = hid_addr as *mut f32;

                let mut off = start;
                while end - off > 5 {
                    let x_idxs = [
                        pairs[off].0,
                        pairs[off + 1].0,
                        pairs[off + 2].0,
                        pairs[off + 3].0,
                    ];
                    unsafe {
                        eval_gu_range::<4, CLAMPED>(
                            qt_gate, qt_up, g_exp, u_exp, grb, urb, 0, n_ff,
                            xq_all, x_blocks, x_idxs, off, h_ptr, n_ff, swiglu_limit,
                        );
                    }
                    off += 4;
                }
                match end - off {
                    1 => unsafe {
                        eval_gu_range::<1, CLAMPED>(
                            qt_gate, qt_up, g_exp, u_exp, grb, urb, 0, n_ff,
                            xq_all, x_blocks, [pairs[off].0], off, h_ptr, n_ff, swiglu_limit,
                        );
                    },
                    2 => unsafe {
                        eval_gu_range::<2, CLAMPED>(
                            qt_gate, qt_up, g_exp, u_exp, grb, urb, 0, n_ff,
                            xq_all, x_blocks, [pairs[off].0, pairs[off + 1].0],
                            off, h_ptr, n_ff, swiglu_limit,
                        );
                    },
                    3 => unsafe {
                        eval_gu_range::<3, CLAMPED>(
                            qt_gate, qt_up, g_exp, u_exp, grb, urb, 0, n_ff,
                            xq_all, x_blocks,
                            [pairs[off].0, pairs[off + 1].0, pairs[off + 2].0],
                            off, h_ptr, n_ff, swiglu_limit,
                        );
                    },
                    4 => unsafe {
                        eval_gu_range::<4, CLAMPED>(
                            qt_gate, qt_up, g_exp, u_exp, grb, urb, 0, n_ff,
                            xq_all, x_blocks,
                            [pairs[off].0, pairs[off + 1].0, pairs[off + 2].0, pairs[off + 3].0],
                            off, h_ptr, n_ff, swiglu_limit,
                        );
                    },
                    5 => unsafe {
                        eval_gu_range::<5, CLAMPED>(
                            qt_gate, qt_up, g_exp, u_exp, grb, urb, 0, n_ff,
                            xq_all, x_blocks,
                            [
                                pairs[off].0,
                                pairs[off + 1].0,
                                pairs[off + 2].0,
                                pairs[off + 3].0,
                                pairs[off + 4].0,
                            ],
                            off, h_ptr, n_ff, swiglu_limit,
                        );
                    },
                    _ => {}
                }

                for p in start..end {
                    let hs = unsafe {
                        std::slice::from_raw_parts((hid_addr as *const f32).add(p * n_ff), n_ff)
                    };
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (hq_addr as *mut BlockQ8F).add(p * h_blocks),
                            h_blocks,
                        )
                    };
                    quantize_q8_f32_into(hs, dst);
                }

                let hq_all = unsafe {
                    std::slice::from_raw_parts(hq_addr as *const BlockQ8F, missed_count * h_blocks)
                };
                let po_ptr = po_addr as *mut f32;
                let mut doff = start;
                while end - doff > 5 {
                    let wts = [
                        pairs[doff].1,
                        pairs[doff + 1].1,
                        pairs[doff + 2].1,
                        pairs[doff + 3].1,
                    ];
                    unsafe {
                        eval_pair_outs_down_chunk::<4>(
                            qt_down, d_exp, drb, n_embd, hq_all, h_blocks, doff, wts, po_ptr,
                        );
                    }
                    doff += 4;
                }
                match end - doff {
                    1 => unsafe {
                        eval_pair_outs_down_chunk::<1>(
                            qt_down, d_exp, drb, n_embd, hq_all, h_blocks, doff, [pairs[doff].1], po_ptr,
                        );
                    },
                    2 => unsafe {
                        eval_pair_outs_down_chunk::<2>(
                            qt_down,
                            d_exp,
                            drb,
                            n_embd,
                            hq_all,
                            h_blocks,
                            doff,
                            [pairs[doff].1, pairs[doff + 1].1],
                            po_ptr,
                        );
                    },
                    3 => unsafe {
                        eval_pair_outs_down_chunk::<3>(
                            qt_down,
                            d_exp,
                            drb,
                            n_embd,
                            hq_all,
                            h_blocks,
                            doff,
                            [pairs[doff].1, pairs[doff + 1].1, pairs[doff + 2].1],
                            po_ptr,
                        );
                    },
                    4 => unsafe {
                        eval_pair_outs_down_chunk::<4>(
                            qt_down,
                            d_exp,
                            drb,
                            n_embd,
                            hq_all,
                            h_blocks,
                            doff,
                            [pairs[doff].1, pairs[doff + 1].1, pairs[doff + 2].1, pairs[doff + 3].1],
                            po_ptr,
                        );
                    },
                    5 => unsafe {
                        eval_pair_outs_down_chunk::<5>(
                            qt_down,
                            d_exp,
                            drb,
                            n_embd,
                            hq_all,
                            h_blocks,
                            doff,
                            [
                                pairs[doff].1,
                                pairs[doff + 1].1,
                                pairs[doff + 2].1,
                                pairs[doff + 3].1,
                                pairs[doff + 4].1,
                            ],
                            po_ptr,
                        );
                    },
                    _ => {}
                }
            },
            host_fn,
        );

        if nt_active >= 16 && missed_count >= 32 {
            // Build per-active-token CSR index in ascending `p = 0..missed_count` order so
            // 8-core parallel reduction preserves 0-ULP bit-identical IEEE-754 sum order.
            sc.tok_pair_offs.resize(nt_active + 1, 0);
            sc.tok_pair_offs.fill(0);
            for &(tc, _) in &sc.flat_pairs[..missed_count] {
                sc.tok_pair_offs[tc + 1] += 1;
            }
            for tc in 0..nt_active {
                sc.tok_pair_offs[tc + 1] += sc.tok_pair_offs[tc];
            }
            sc.write_cursor.resize(nt_active, 0);
            sc.write_cursor[..nt_active].copy_from_slice(&sc.tok_pair_offs[..nt_active]);
            sc.tok_pair_idxs.resize(missed_count, 0);
            for (p, &(tc, _)) in sc.flat_pairs[..missed_count].iter().enumerate() {
                let pos = sc.write_cursor[tc];
                sc.tok_pair_idxs[pos] = p;
                sc.write_cursor[tc] = pos + 1;
            }
            let offs_addr = sc.tok_pair_offs.as_ptr() as usize;
            let idxs_addr = sc.tok_pair_idxs.as_ptr() as usize;
            let po_caddr = sc.pair_outs.as_ptr() as usize;
            let out_addr = out_rows.as_mut_ptr() as usize;
            pool.dispatch(nt_active, |tc| {
                let p0 = unsafe { *(offs_addr as *const usize).add(tc) };
                let p1 = unsafe { *(offs_addr as *const usize).add(tc + 1) };
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((out_addr as *mut f32).add(tc * n_embd), n_embd)
                };
                if p0 >= p1 {
                    dst.fill(0.0);
                    return;
                }
                let first_p = unsafe { *(idxs_addr as *const usize).add(p0) };
                let first_src = unsafe {
                    std::slice::from_raw_parts((po_caddr as *const f32).add(first_p * n_embd), n_embd)
                };
                dst.copy_from_slice(first_src);
                for idx in (p0 + 1)..p1 {
                    let p = unsafe { *(idxs_addr as *const usize).add(idx) };
                    let src = unsafe {
                        std::slice::from_raw_parts((po_caddr as *const f32).add(p * n_embd), n_embd)
                    };
                    for d in 0..n_embd {
                        dst[d] += src[d];
                    }
                }
            });
        } else {
            out_rows[..nt_active * n_embd].fill(0.0);
            for (p, &(tc, _)) in sc.flat_pairs[..missed_count].iter().enumerate() {
                let dst = &mut out_rows[tc * n_embd..(tc + 1) * n_embd];
                let src = &sc.pair_outs[p * n_embd..(p + 1) * n_embd];
                for d in 0..n_embd {
                    dst[d] += src[d];
                }
            }
        }

        (nt_active, host_res)
    })
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_pair_outs_down_chunk<const P: usize>(
    qt_down: QuantType,
    d_exp: &[u8],
    drb: usize,
    n_embd: usize,
    hq_all: &[BlockQ8F],
    h_blocks: usize,
    p_base: usize,
    wts: [f32; P],
    po_ptr: *mut f32,
) {
    let hqs: [&[BlockQ8F]; P] = std::array::from_fn(|t| {
        let p = p_base + t;
        &hq_all[p * h_blocks..(p + 1) * h_blocks]
    });
    let mut r = 0usize;
    #[cfg(target_arch = "x86_64")]
    let use_avx512 = has_avx512_vnni_bmi2();
    while r + 1 < n_embd {
        let d_row0 = &d_exp[r * drb..(r + 1) * drb];
        let d_row1 = &d_exp[(r + 1) * drb..(r + 2) * drb];
        #[cfg(target_arch = "x86_64")]
        let res = if use_avx512 {
            unsafe { vec_dot2_multi_q8_avx512_vnni::<P>(qt_down, d_row0, d_row1, hqs) }
        } else {
            vec_dot2_multi_q8_fast::<P>(qt_down, d_row0, d_row1, hqs)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let res = vec_dot2_multi_q8_fast::<P>(qt_down, d_row0, d_row1, hqs);
        for (t, &(v0, v1)) in res.iter().enumerate() {
            let wt = wts[t];
            unsafe {
                let out_p = po_ptr.add((p_base + t) * n_embd);
                *out_p.add(r) = wt * v0;
                *out_p.add(r + 1) = wt * v1;
            }
        }
        r += 2;
    }
    if r < n_embd {
        let d_row = &d_exp[r * drb..(r + 1) * drb];
        for (t, &hq) in hqs.iter().enumerate() {
            let v0 = vec_dot_q8_fast(qt_down, d_row, hq);
            unsafe {
                *po_ptr.add((p_base + t) * n_embd + r) = wts[t] * v0;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn copy_bytes_nt_avx512(src: *const u8, dst: *mut u8, len: usize) {
    use std::arch::x86_64::{__m512i, _mm_sfence, _mm512_loadu_si512, _mm512_stream_si512};

    let align_rem = (64usize.wrapping_sub(dst as usize & 63)) & 63;
    let mut s = src;
    let mut d = dst;
    let mut rem = len;
    if align_rem > 0 {
        let head = align_rem.min(rem);
        unsafe {
            std::ptr::copy_nonoverlapping(s, d, head);
            s = s.add(head);
            d = d.add(head);
        }
        rem -= head;
    }
    while rem >= 256 {
        unsafe {
            let v0 = _mm512_loadu_si512(s as *const __m512i);
            let v1 = _mm512_loadu_si512(s.add(64) as *const __m512i);
            let v2 = _mm512_loadu_si512(s.add(128) as *const __m512i);
            let v3 = _mm512_loadu_si512(s.add(192) as *const __m512i);
            _mm512_stream_si512(d as *mut __m512i, v0);
            _mm512_stream_si512(d.add(64) as *mut __m512i, v1);
            _mm512_stream_si512(d.add(128) as *mut __m512i, v2);
            _mm512_stream_si512(d.add(192) as *mut __m512i, v3);
            s = s.add(256);
            d = d.add(256);
        }
        rem -= 256;
    }
    while rem >= 64 {
        unsafe {
            let v = _mm512_loadu_si512(s as *const __m512i);
            _mm512_stream_si512(d as *mut __m512i, v);
            s = s.add(64);
            d = d.add(64);
        }
        rem -= 64;
    }
    if rem > 0 {
        unsafe {
            std::ptr::copy_nonoverlapping(s, d, rem);
        }
    }
    _mm_sfence();
}

/// Non-temporal streaming byte copy (`_mm512_stream_si512` + `_mm_sfence()` on AVX-512 hosts)
/// for write-only PCIe staging buffers: avoids RFO destination cache-line fills and preserves L3.
///
/// # Safety
/// `src` and `dst` must be valid, non-overlapping regions of at least `len` bytes.
#[inline]
pub unsafe fn copy_bytes_nt(src: *const u8, dst: *mut u8, len: usize) {
    if len == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if len >= 4096 && has_avx512_vnni_bmi2() {
        unsafe {
            copy_bytes_nt_avx512(src, dst, len);
        }
        return;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(src, dst, len);
    }
}
