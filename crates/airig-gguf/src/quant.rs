use crate::tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS,
    KSIGNS_IQ2XS, KVALUES_IQ4NL,
};
use half::{bf16, f16};
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
#[repr(u32)]
pub enum QuantType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q8_0 = 8,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    BF16 = 30,
    Q2_0 = 42,
}

impl QuantType {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            8 => Some(Self::Q8_0),
            10 => Some(Self::Q2_K),
            11 => Some(Self::Q3_K),
            12 => Some(Self::Q4_K),
            13 => Some(Self::Q5_K),
            14 => Some(Self::Q6_K),
            16 => Some(Self::IQ2_XXS),
            17 => Some(Self::IQ2_XS),
            18 => Some(Self::IQ3_XXS),
            19 => Some(Self::IQ1_S),
            20 => Some(Self::IQ4_NL),
            21 => Some(Self::IQ3_S),
            22 => Some(Self::IQ2_S),
            23 => Some(Self::IQ4_XS),
            30 => Some(Self::BF16),
            42 => Some(Self::Q2_0),
            _ => None,
        }
    }

    pub const fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q8_0 | Self::IQ4_NL => 32,
            Self::Q2_0 => 64,
            Self::Q2_K
            | Self::Q3_K
            | Self::Q4_K
            | Self::Q5_K
            | Self::Q6_K
            | Self::IQ2_XXS
            | Self::IQ2_XS
            | Self::IQ3_XXS
            | Self::IQ1_S
            | Self::IQ3_S
            | Self::IQ2_S
            | Self::IQ4_XS => 256,
        }
    }

    pub const fn type_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 | Self::IQ4_NL | Self::Q2_0 => 18,
            Self::Q8_0 => 34,
            Self::Q2_K => 84,
            Self::Q3_K | Self::IQ3_S => 110,
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
            Self::IQ2_XXS => 66,
            Self::IQ2_XS => 74,
            Self::IQ3_XXS => 98,
            Self::IQ1_S => 50,
            Self::IQ2_S => 82,
            Self::IQ4_XS => 136,
        }
    }

    #[inline]
    pub const fn row_bytes(self, cols: usize) -> usize {
        let bs = self.block_size();
        assert!(cols % bs == 0);
        (cols / bs) * self.type_size()
    }

    pub fn tensor_bytes(self, dims: &[u64]) -> usize {
        if dims.is_empty() {
            return 0;
        }
        let ne0 = dims[0] as usize;
        let rows: usize = dims[1..].iter().map(|&d| d as usize).product::<usize>().max(1);
        self.row_bytes(ne0) * rows
    }
}

#[inline]
fn f16_bits_to_f32(lo: u8, hi: u8) -> f32 {
    f16::from_le_bytes([lo, hi]).to_f32()
}

#[inline]
fn bf16_bits_to_f32(lo: u8, hi: u8) -> f32 {
    bf16::from_le_bytes([lo, hi]).to_f32()
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

/// Dequantize a single contiguous row of elements into `out[..cols]`.
pub fn dequantize_row(qt: QuantType, src: &[u8], out: &mut [f32]) {
    let cols = out.len();
    debug_assert_eq!(src.len(), qt.row_bytes(cols));
    match qt {
        QuantType::F32 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = f32::from_le_bytes(src[i * 4..i * 4 + 4].try_into().unwrap());
            }
        }
        QuantType::F16 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = f16_bits_to_f32(src[i * 2], src[i * 2 + 1]);
            }
        }
        QuantType::BF16 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = bf16_bits_to_f32(src[i * 2], src[i * 2 + 1]);
            }
        }
        QuantType::Q4_0 => dequant_q4_0(src, out),
        QuantType::Q8_0 => dequant_q8_0(src, out),
        QuantType::Q2_0 => dequant_q2_0(src, out),
        QuantType::Q2_K => dequant_q2_k(src, out),
        QuantType::Q3_K => dequant_q3_k(src, out),
        QuantType::Q4_K => dequant_q4_k(src, out),
        QuantType::Q5_K => dequant_q5_k(src, out),
        QuantType::Q6_K => dequant_q6_k(src, out),
        QuantType::IQ2_XXS => dequant_iq2_xxs(src, out),
        QuantType::IQ2_XS => dequant_iq2_xs(src, out),
        QuantType::IQ2_S => dequant_iq2_s(src, out),
        QuantType::IQ3_XXS => dequant_iq3_xxs(src, out),
        QuantType::IQ3_S => dequant_iq3_s(src, out),
        QuantType::IQ1_S => dequant_iq1_s(src, out),
        QuantType::IQ4_NL => dequant_iq4_nl(src, out),
        QuantType::IQ4_XS => dequant_iq4_xs(src, out),
    }
}

fn dequant_q4_0(src: &[u8], out: &mut [f32]) {
    for (blk, y) in src.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
        let d = f16_bits_to_f32(blk[0], blk[1]);
        let qs = &blk[2..18];
        for j in 0..16 {
            let x0 = (qs[j] & 0x0f) as i32 - 8;
            let x1 = (qs[j] >> 4) as i32 - 8;
            y[j] = (x0 as f32) * d;
            y[j + 16] = (x1 as f32) * d;
        }
    }
}

fn dequant_q8_0(src: &[u8], out: &mut [f32]) {
    for (blk, y) in src.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
        let d = f16_bits_to_f32(blk[0], blk[1]);
        let qs = &blk[2..34];
        for j in 0..32 {
            y[j] = (qs[j] as i8 as f32) * d;
        }
    }
}

/// Q2_0 block (QK2_0=64, 18 bytes: 2B f16 d + 16B packed 2-bit codes; levels {0,1,2,3} - 1 => {-1,0,+1,+2}).
fn dequant_q2_0(src: &[u8], out: &mut [f32]) {
    for (blk, y) in src.chunks_exact(18).zip(out.chunks_exact_mut(64)) {
        let d = f16_bits_to_f32(blk[0], blk[1]);
        let qs = &blk[2..18];
        for j in 0..16 {
            let b = qs[j];
            y[j] = (((b & 3) as i32) - 1) as f32 * d;
            y[j + 16] = ((((b >> 2) & 3) as i32) - 1) as f32 * d;
            y[j + 32] = ((((b >> 4) & 3) as i32) - 1) as f32 * d;
            y[j + 48] = ((((b >> 6) & 3) as i32) - 1) as f32 * d;
        }
    }
}

fn dequant_q2_k(src: &[u8], out: &mut [f32]) {
    for (blk, y) in src.chunks_exact(84).zip(out.chunks_exact_mut(256)) {
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16_bits_to_f32(blk[80], blk[81]);
        let min = f16_bits_to_f32(blk[82], blk[83]);
        let mut is = 0usize;
        let mut y_off = 0usize;
        for n in (0..256).step_by(128) {
            let q = &qs[n / 4..n / 4 + 32];
            for shift in (0..8).step_by(2) {
                let sc1 = scales[is];
                is += 1;
                let dl1 = d * ((sc1 & 0x0f) as f32);
                let ml1 = min * ((sc1 >> 4) as f32);
                for l in 0..16 {
                    y[y_off + l] = dl1 * (((q[l] >> shift) & 3) as f32) - ml1;
                }
                y_off += 16;

                let sc2 = scales[is];
                is += 1;
                let dl2 = d * ((sc2 & 0x0f) as f32);
                let ml2 = min * ((sc2 >> 4) as f32);
                for l in 0..16 {
                    y[y_off + l] = dl2 * (((q[l + 16] >> shift) & 3) as f32) - ml2;
                }
                y_off += 16;
            }
        }
    }
}

fn dequant_q3_k(src: &[u8], out: &mut [f32]) {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    for (blk, y) in src.chunks_exact(110).zip(out.chunks_exact_mut(256)) {
        let hm = &blk[0..32];
        let qs = &blk[32..96];
        let raw_sc = &blk[96..108];
        let d_all = f16_bits_to_f32(blk[108], blk[109]);

        let mut aux = [0u32; 4];
        aux[0] = u32::from_le_bytes(raw_sc[0..4].try_into().unwrap());
        aux[1] = u32::from_le_bytes(raw_sc[4..8].try_into().unwrap());
        let tmp = u32::from_le_bytes(raw_sc[8..12].try_into().unwrap());
        aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
        aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
        aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
        aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);

        let mut scales = [0i8; 16];
        for (i, w) in aux.iter().enumerate() {
            let b = w.to_le_bytes();
            scales[i * 4..i * 4 + 4].copy_from_slice(&[b[0] as i8, b[1] as i8, b[2] as i8, b[3] as i8]);
        }

        let mut is = 0usize;
        let mut y_off = 0usize;
        let mut m = 1u8;
        for n in (0..256).step_by(128) {
            let q = &qs[n / 4..n / 4 + 32];
            for shift in (0..8).step_by(2) {
                let dl1 = d_all * ((scales[is] as i32 - 32) as f32);
                is += 1;
                for l in 0..16 {
                    let v = ((q[l] >> shift) & 3) as i32 - if (hm[l] & m) != 0 { 0 } else { 4 };
                    y[y_off + l] = dl1 * (v as f32);
                }
                y_off += 16;

                let dl2 = d_all * ((scales[is] as i32 - 32) as f32);
                is += 1;
                for l in 0..16 {
                    let v =
                        ((q[l + 16] >> shift) & 3) as i32 - if (hm[l + 16] & m) != 0 { 0 } else { 4 };
                    y[y_off + l] = dl2 * (v as f32);
                }
                y_off += 16;
                m = m.wrapping_shl(1);
            }
        }
    }
}

fn dequant_q4_k(src: &[u8], out: &mut [f32]) {
    for (blk, y) in src.chunks_exact(144).zip(out.chunks_exact_mut(256)) {
        let d = f16_bits_to_f32(blk[0], blk[1]);
        let min = f16_bits_to_f32(blk[2], blk[3]);
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let mut is = 0usize;
        let mut y_off = 0usize;
        for q in qs.chunks_exact(32) {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * (sc1 as f32);
            let min1 = min * (m1 as f32);
            let d2 = d * (sc2 as f32);
            let min2 = min * (m2 as f32);
            for l in 0..32 {
                y[y_off + l] = d1 * ((q[l] & 0x0f) as f32) - min1;
            }
            for l in 0..32 {
                y[y_off + 32 + l] = d2 * ((q[l] >> 4) as f32) - min2;
            }
            y_off += 64;
            is += 2;
        }
    }
}

fn dequant_q5_k(src: &[u8], out: &mut [f32]) {
    for (blk, y) in src.chunks_exact(176).zip(out.chunks_exact_mut(256)) {
        let d = f16_bits_to_f32(blk[0], blk[1]);
        let min = f16_bits_to_f32(blk[2], blk[3]);
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let mut is = 0usize;
        let mut y_off = 0usize;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for q in qs.chunks_exact(32) {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * (sc1 as f32);
            let min1 = min * (m1 as f32);
            let d2 = d * (sc2 as f32);
            let min2 = min * (m2 as f32);
            for l in 0..32 {
                let hi = if (qh[l] & u1) != 0 { 16 } else { 0 };
                y[y_off + l] = d1 * (((q[l] & 0x0f) + hi) as f32) - min1;
            }
            for l in 0..32 {
                let hi = if (qh[l] & u2) != 0 { 16 } else { 0 };
                y[y_off + 32 + l] = d2 * (((q[l] >> 4) + hi) as f32) - min2;
            }
            y_off += 64;
            is += 2;
            u1 = u1.wrapping_shl(2);
            u2 = u2.wrapping_shl(2);
        }
    }
}

fn dequant_q6_k(src: &[u8], out: &mut [f32]) {
    for (blk, y) in src.chunks_exact(210).zip(out.chunks_exact_mut(256)) {
        let ql_all = &blk[0..128];
        let qh_all = &blk[128..192];
        let sc_all = &blk[192..208];
        let d = f16_bits_to_f32(blk[208], blk[209]);

        for chunk in 0..2 {
            let ql = &ql_all[chunk * 64..chunk * 64 + 64];
            let qh = &qh_all[chunk * 32..chunk * 32 + 32];
            let sc = &sc_all[chunk * 8..chunk * 8 + 8];
            let y_base = chunk * 128;
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql[l] & 0x0f) | (((qh[l] >> 0) & 3) << 4)) as i32 - 32) as f32;
                let q2 = (((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32) as f32;
                let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32) as f32;
                let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32) as f32;
                y[y_base + l] = d * (sc[is] as i8 as f32) * q1;
                y[y_base + l + 32] = d * (sc[is + 2] as i8 as f32) * q2;
                y[y_base + l + 64] = d * (sc[is + 4] as i8 as f32) * q3;
                y[y_base + l + 96] = d * (sc[is + 6] as i8 as f32) * q4;
            }
        }
    }
}

fn dequant_iq2_xxs(src: &[u8], out: &mut [f32]) {
    for (blk, y) in src.chunks_exact(66).zip(out.chunks_exact_mut(256)) {
        let d = f16_bits_to_f32(blk[0], blk[1]);
        let qs = &blk[2..66];
        let mut y_off = 0usize;
        for ib32 in 0..8 {
            let aux0 = u32::from_le_bytes(qs[ib32 * 8..ib32 * 8 + 4].try_into().unwrap());
            let aux1 = u32::from_le_bytes(qs[ib32 * 8 + 4..ib32 * 8 + 8].try_into().unwrap());
            let aux8 = aux0.to_le_bytes();
            let db = d * (0.5 + ((aux1 >> 28) as f32)) * 0.25;
            for l in 0..4 {
                let grid = IQ2XXS_GRID[aux8[l] as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                for j in 0..8 {
                    let sgn = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                    y[y_off + j] = db * (grid[j] as f32) * sgn;
                }
                y_off += 8;
            }
        }
    }
}

fn dequant_iq2_xs(src: &[u8], out: &mut [f32]) {
    for (blk, y) in src.chunks_exact(74).zip(out.chunks_exact_mut(256)) {
        let d = f16_bits_to_f32(blk[0], blk[1]);
        let qs = &blk[2..66];
        let scales = &blk[66..74];
        let mut y_off = 0usize;
        for ib32 in 0..8 {
            let db = [
                d * (0.5 + ((scales[ib32] & 0x0f) as f32)) * 0.25,
                d * (0.5 + ((scales[ib32] >> 4) as f32)) * 0.25,
            ];
            for l in 0..4 {
                let q16 = u16::from_le_bytes(
                    qs[(4 * ib32 + l) * 2..(4 * ib32 + l) * 2 + 2]
                        .try_into()
                        .unwrap(),
                );
                let grid = IQ2XS_GRID[(q16 & 511) as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[(q16 >> 9) as usize];
                let dl = db[l / 2];
                for j in 0..8 {
                    let sgn = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                    y[y_off + j] = dl * (grid[j] as f32) * sgn;
                }
                y_off += 8;
            }
        }
    }
}

fn dequant_iq2_s(src: &[u8], out: &mut [f32]) {
    for (blk, y) in src.chunks_exact(82).zip(out.chunks_exact_mut(256)) {
        let d = f16_bits_to_f32(blk[0], blk[1]);
        let qs_all = &blk[2..66];
        let qs = &qs_all[0..32];
        let signs_all = &qs_all[32..64];
        let qh = &blk[66..74];
        let scales = &blk[74..82];
        let mut y_off = 0usize;
        for ib32 in 0..8 {
            let db = [
                d * (0.5 + ((scales[ib32] & 0x0f) as f32)) * 0.25,
                d * (0.5 + ((scales[ib32] >> 4) as f32)) * 0.25,
            ];
            let qs_s = &qs[ib32 * 4..ib32 * 4 + 4];
            let sg_s = &signs_all[ib32 * 4..ib32 * 4 + 4];
            for l in 0..4 {
                let dl = db[l / 2];
                let idx = (qs_s[l] as usize) | ((((qh[ib32] as usize) << (8 - 2 * l)) & 0x300));
                let grid = IQ2S_GRID[idx].to_le_bytes();
                for j in 0..8 {
                    let sgn = if (sg_s[l] & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                    y[y_off + j] = dl * (grid[j] as f32) * sgn;
                }
                y_off += 8;
            }
        }
    }
}

fn dequant_iq3_xxs(src: &[u8], out: &mut [f32]) {
    for (blk, y) in src.chunks_exact(98).zip(out.chunks_exact_mut(256)) {
        let d = f16_bits_to_f32(blk[0], blk[1]);
        let qs_all = &blk[2..98];
        let qs = &qs_all[0..64];
        let scales_and_signs = &qs_all[64..96];
        let mut y_off = 0usize;
        for ib32 in 0..8 {
            let aux32 =
                u32::from_le_bytes(scales_and_signs[4 * ib32..4 * ib32 + 4].try_into().unwrap());
            let db = d * (0.5 + ((aux32 >> 28) as f32)) * 0.5;
            let q = &qs[ib32 * 8..ib32 * 8 + 8];
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                let g1 = IQ3XXS_GRID[q[2 * l] as usize].to_le_bytes();
                let g2 = IQ3XXS_GRID[q[2 * l + 1] as usize].to_le_bytes();
                for j in 0..4 {
                    let s1 = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                    let s2 = if (signs & KMASK_IQ2XS[j + 4]) != 0 { -1.0 } else { 1.0 };
                    y[y_off + j] = db * (g1[j] as f32) * s1;
                    y[y_off + j + 4] = db * (g2[j] as f32) * s2;
                }
                y_off += 8;
            }
        }
    }
}

fn dequant_iq3_s(src: &[u8], out: &mut [f32]) {
    for (blk, y) in src.chunks_exact(110).zip(out.chunks_exact_mut(256)) {
        let d = f16_bits_to_f32(blk[0], blk[1]);
        let qs_all = &blk[2..66];
        let qh_all = &blk[66..74];
        let signs_all = &blk[74..106];
        let scales = &blk[106..110];
        let mut y_off = 0usize;
        for ib in 0..4 {
            let db1 = d * (1 + 2 * (scales[ib] & 0x0f) as i32) as f32;
            let db2 = d * (1 + 2 * (scales[ib] >> 4) as i32) as f32;
            let qh = &qh_all[ib * 2..ib * 2 + 2];

            for (half_idx, db) in [db1, db2].into_iter().enumerate() {
                let qs = &qs_all[ib * 16 + half_idx * 8..ib * 16 + half_idx * 8 + 8];
                let signs = &signs_all[ib * 8 + half_idx * 4..ib * 8 + half_idx * 4 + 4];
                let qh_b = qh[half_idx] as usize;
                for l in 0..4 {
                    let idx1 = (qs[2 * l] as usize) | ((qh_b << (8 - 2 * l)) & 256);
                    let idx2 = (qs[2 * l + 1] as usize) | ((qh_b << (7 - 2 * l)) & 256);
                    let g1 = IQ3S_GRID[idx1].to_le_bytes();
                    let g2 = IQ3S_GRID[idx2].to_le_bytes();
                    for j in 0..4 {
                        let s1 = if (signs[l] & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                        let s2 = if (signs[l] & KMASK_IQ2XS[j + 4]) != 0 { -1.0 } else { 1.0 };
                        y[y_off + j] = db * (g1[j] as f32) * s1;
                        y[y_off + j + 4] = db * (g2[j] as f32) * s2;
                    }
                    y_off += 8;
                }
            }
        }
    }
}

fn dequant_iq1_s(src: &[u8], out: &mut [f32]) {
    const IQ1S_DELTA: f32 = 0.125;
    for (blk, y) in src.chunks_exact(50).zip(out.chunks_exact_mut(256)) {
        let d = f16_bits_to_f32(blk[0], blk[1]);
        let qs = &blk[2..34];
        let qh_bytes = &blk[34..50];
        let mut y_off = 0usize;
        for ib in 0..8 {
            let qh = u16::from_le_bytes(qh_bytes[ib * 2..ib * 2 + 2].try_into().unwrap());
            let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
            let delta = if (qh & 0x8000) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
            for l in 0..4 {
                let idx = (qs[ib * 4 + l] as usize) | ((((qh >> (3 * l)) & 7) as usize) << 8);
                let g = IQ1S_GRID[idx].to_le_bytes();
                for j in 0..8 {
                    y[y_off + j] = dl * ((g[j] as i8 as f32) + delta);
                }
                y_off += 8;
            }
        }
    }
}

fn dequant_iq4_nl(src: &[u8], out: &mut [f32]) {
    for (blk, y) in src.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
        let d = f16_bits_to_f32(blk[0], blk[1]);
        let qs = &blk[2..18];
        for j in 0..16 {
            y[j] = d * (KVALUES_IQ4NL[(qs[j] & 0x0f) as usize] as f32);
            y[j + 16] = d * (KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32);
        }
    }
}

fn dequant_iq4_xs(src: &[u8], out: &mut [f32]) {
    for (blk, y) in src.chunks_exact(136).zip(out.chunks_exact_mut(256)) {
        let d = f16_bits_to_f32(blk[0], blk[1]);
        let scales_h = u16::from_le_bytes(blk[2..4].try_into().unwrap());
        let scales_l = &blk[4..8];
        let qs_all = &blk[8..136];
        for ib in 0..8 {
            let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f) as i32)
                | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
            let dl = d * ((ls - 32) as f32);
            let qs = &qs_all[ib * 16..ib * 16 + 16];
            let y_base = ib * 32;
            for j in 0..16 {
                y[y_base + j] = dl * (KVALUES_IQ4NL[(qs[j] & 0x0f) as usize] as f32);
                y[y_base + j + 16] = dl * (KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32);
            }
        }
    }
}

/// Quantize `src` (multiple of 64) into `Q2_0` (`18 B / 64` weights: f16 `d` + 16B packed `{-1, 0, +1, +2}`).
pub fn quantize_row_q2_0(src: &[f32], out: &mut [u8]) {
    assert_eq!(src.len() % 64, 0);
    assert_eq!(out.len(), (src.len() / 64) * 18);

    for (x, blk) in src.chunks_exact(64).zip(out.chunks_exact_mut(18)) {
        let mut min_v = 0.0f32;
        let mut max_v = 0.0f32;
        for &v in x {
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        if min_v == 0.0 && max_v == 0.0 {
            blk.fill(0);
            continue;
        }

        let eval_dir = |init_d: f32| -> (f16, [i32; 64], f32) {
            let mut d = init_d;
            let mut qs = [0i32; 64];
            for _ in 0..3 {
                if d.abs() < 1e-12 {
                    break;
                }
                let inv_d = 1.0 / d;
                let mut sum_xq = 0.0f32;
                let mut sum_q2 = 0.0f32;
                for i in 0..64 {
                    let q = (x[i] * inv_d).round().clamp(-1.0, 2.0);
                    qs[i] = q as i32;
                    sum_xq += x[i] * q;
                    sum_q2 += q * q;
                }
                if sum_q2 > 0.0 {
                    let new_d = sum_xq / sum_q2;
                    if new_d.abs() > 1e-12 {
                        d = new_d;
                    }
                }
            }
            let d16 = f16::from_f32(d);
            let df = d16.to_f32();
            if df.abs() < 1e-12 {
                return (f16::ZERO, [0i32; 64], x.iter().map(|v| v * v).sum());
            }
            let inv_d = 1.0 / df;
            let mut err = 0.0f32;
            for i in 0..64 {
                let q = (x[i] * inv_d).round().clamp(-1.0, 2.0);
                qs[i] = q as i32;
                let diff = x[i] - q * df;
                err += diff * diff;
            }
            (d16, qs, err)
        };

        let d_pos = (max_v * 0.5).max(-min_v).max(1e-12);
        let d_neg = -((-min_v * 0.5).max(max_v).max(1e-12));
        let cand_pos = eval_dir(d_pos);
        let cand_neg = eval_dir(d_neg);
        let (best_d, best_q, _) = if cand_pos.2 <= cand_neg.2 {
            cand_pos
        } else {
            cand_neg
        };

        blk[0..2].copy_from_slice(&best_d.to_le_bytes());
        for j in 0..16 {
            let c0 = (best_q[j] + 1) as u8;
            let c1 = (best_q[j + 16] + 1) as u8;
            let c2 = (best_q[j + 32] + 1) as u8;
            let c3 = (best_q[j + 48] + 1) as u8;
            blk[2 + j] = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6);
        }
    }
}

struct Iq2sLut {
    grid_idx: Box<[u16; 6561]>,
    grid_bytes: [[f32; 8]; 1024],
    grid_norm2: [f32; 1024],
}

fn iq2s_lut() -> &'static Iq2sLut {
    static LUT: OnceLock<Iq2sLut> = OnceLock::new();
    LUT.get_or_init(|| {
        const LEVELS: [i32; 3] = [8, 25, 43];
        let mut grid_bytes = [[0.0f32; 8]; 1024];
        let mut grid_i32 = [[0i32; 8]; 1024];
        let mut grid_norm2 = [0.0f32; 1024];
        for (gi, &val) in IQ2S_GRID.iter().enumerate() {
            let bs = val.to_le_bytes();
            let mut n2 = 0.0f32;
            for j in 0..8 {
                grid_i32[gi][j] = bs[j] as i32;
                let f = bs[j] as f32;
                grid_bytes[gi][j] = f;
                n2 += f * f;
            }
            grid_norm2[gi] = n2;
        }
        let mut grid_idx = vec![0u16; 6561].into_boxed_slice();
        for idx3 in 0..6561usize {
            let mut target = [0i32; 8];
            let mut rem = idx3;
            for t in &mut target {
                *t = LEVELS[rem % 3];
                rem /= 3;
            }
            let mut best_gi = 0usize;
            let mut best_dist = i32::MAX;
            for (gi, g) in grid_i32.iter().enumerate() {
                let mut d2 = 0i32;
                for j in 0..8 {
                    let diff = g[j] - target[j];
                    d2 += diff * diff;
                }
                if d2 < best_dist {
                    best_dist = d2;
                    best_gi = gi;
                    if d2 == 0 {
                        break;
                    }
                }
            }
            grid_idx[idx3] = best_gi as u16;
        }
        Iq2sLut {
            grid_idx: grid_idx.try_into().unwrap(),
            grid_bytes,
            grid_norm2,
        }
    })
}

/// Quantize `src` (multiple of 256) into `IQ2_S` (`82 B / 256` weights).
pub fn quantize_row_iq2_s(src: &[f32], out: &mut [u8]) {
    assert_eq!(src.len() % 256, 0);
    assert_eq!(out.len(), (src.len() / 256) * 82);
    let lut = iq2s_lut();

    for (x, blk) in src.chunks_exact(256).zip(out.chunks_exact_mut(82)) {
        let mut abs_x = [0.0f32; 256];
        let mut signs = [0u8; 32];
        let mut half_max = [0.0f32; 16];
        let mut half_sum_x2 = [0.0f32; 16];
        let mut global_max = 0.0f32;

        for l in 0..32 {
            let mut sg = 0u8;
            let mut hmax = half_max[l / 2];
            let mut hx2 = half_sum_x2[l / 2];
            for j in 0..8 {
                let v = x[l * 8 + j];
                if v < 0.0 {
                    sg |= 1u8 << j;
                }
                let av = v.abs();
                abs_x[l * 8 + j] = av;
                hmax = hmax.max(av);
                hx2 += av * av;
            }
            signs[l] = sg;
            half_max[l / 2] = hmax;
            half_sum_x2[l / 2] = hx2;
            global_max = global_max.max(hmax);
        }

        if global_max == 0.0 {
            blk.fill(0);
            continue;
        }

        let pack_with_d = |d_raw: f32| -> (f16, [u8; 16], [u16; 32], f32) {
            let d16 = f16::from_f32(d_raw);
            let d = d16.to_f32();
            let mut scs = [0u8; 16];
            let mut gidxs = [0u16; 32];
            if d <= 1e-12 {
                return (f16::ZERO, scs, gidxs, 0.0);
            }
            let mut sum_xy = 0.0f32;
            let mut sum_y2 = 0.0f32;

            for h in 0..16 {
                let sc_est = ((half_max[h] / (d * 0.25 * 43.0)) - 0.5).clamp(0.0, 15.0) as usize;
                let sc_lo = sc_est.saturating_sub(3);
                let sc_hi = (sc_est + 3).min(15);

                let mut best_sc = sc_est as u8;
                let mut best_g0 = 0u16;
                let mut best_g1 = 0u16;
                let mut best_err = f32::INFINITY;
                let mut best_xy_u = 0.0f32;
                let mut best_y2_u = 0.0f32;

                let ax0 = &abs_x[h * 16..h * 16 + 8];
                let ax1 = &abs_x[h * 16 + 8..h * 16 + 16];

                for sc in sc_lo..=sc_hi {
                    let scale_unit = (0.5 + (sc as f32)) * 0.25;
                    let dl = d * scale_unit;
                    let t1 = 16.5 * dl;
                    let t2 = 34.0 * dl;

                    let mut idx3_0 = 0usize;
                    let mut idx3_1 = 0usize;
                    let mut p3 = 1usize;
                    for j in 0..8 {
                        let c0 = if ax0[j] < t1 {
                            0
                        } else if ax0[j] < t2 {
                            1
                        } else {
                            2
                        };
                        let c1 = if ax1[j] < t1 {
                            0
                        } else if ax1[j] < t2 {
                            1
                        } else {
                            2
                        };
                        idx3_0 += c0 * p3;
                        idx3_1 += c1 * p3;
                        p3 *= 3;
                    }
                    let g0 = lut.grid_idx[idx3_0];
                    let g1 = lut.grid_idx[idx3_1];
                    let gb0 = &lut.grid_bytes[g0 as usize];
                    let gb1 = &lut.grid_bytes[g1 as usize];

                    let mut dot = 0.0f32;
                    for j in 0..8 {
                        dot += ax0[j] * gb0[j] + ax1[j] * gb1[j];
                    }
                    let g2 = lut.grid_norm2[g0 as usize] + lut.grid_norm2[g1 as usize];
                    let err = half_sum_x2[h] - 2.0 * dl * dot + dl * dl * g2;
                    if err < best_err {
                        best_err = err;
                        best_sc = sc as u8;
                        best_g0 = g0;
                        best_g1 = g1;
                        best_xy_u = scale_unit * dot;
                        best_y2_u = scale_unit * scale_unit * g2;
                    }
                }
                scs[h] = best_sc;
                gidxs[h * 2] = best_g0;
                gidxs[h * 2 + 1] = best_g1;
                sum_xy += best_xy_u;
                sum_y2 += best_y2_u;
            }
            let d_opt = if sum_y2 > 0.0 {
                (sum_xy / sum_y2).max(1e-12)
            } else {
                d
            };
            (d16, scs, gidxs, d_opt)
        };

        let d_init = global_max / (15.5 * 0.25 * 43.0);
        let (mut d16, mut scs, mut gidxs, d_opt) = pack_with_d(d_init);
        if (d_opt - d16.to_f32()).abs() > 0.01 * d16.to_f32() {
            let (d16_2, scs_2, gidxs_2, _) = pack_with_d(d_opt);
            d16 = d16_2;
            scs = scs_2;
            gidxs = gidxs_2;
        }

        blk[0..2].copy_from_slice(&d16.to_le_bytes());
        blk[34..66].copy_from_slice(&signs);
        for ib32 in 0..8 {
            let mut qh_b = 0u8;
            for l in 0..4 {
                let gi = gidxs[ib32 * 4 + l] as usize;
                blk[2 + ib32 * 4 + l] = (gi & 0xff) as u8;
                qh_b |= (((gi >> 8) & 3) as u8) << (2 * l);
            }
            blk[66 + ib32] = qh_b;
            blk[74 + ib32] = scs[ib32 * 2] | (scs[ib32 * 2 + 1] << 4);
        }
    }
}
