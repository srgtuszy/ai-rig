use crate::tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS,
    KSIGNS_IQ2XS, KVALUES_IQ4NL, KVALUES_MXFP4,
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
    Q5_1 = 7,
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
    MXFP4 = 39,
    Q2_0 = 42,
    MXFP8 = 43,
}

impl QuantType {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            7 => Some(Self::Q5_1),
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
            39 => Some(Self::MXFP4),
            42 => Some(Self::Q2_0),
            43 => Some(Self::MXFP8),
            _ => None,
        }
    }

    pub const fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::IQ4_NL
            | Self::MXFP4
            | Self::MXFP8 => 32,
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
            Self::Q5_1 => 24,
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
            Self::MXFP4 => 17,
            Self::MXFP8 => 33,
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
        QuantType::Q5_1 => dequant_q5_1(src, out),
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
        QuantType::MXFP4 => dequant_mxfp4(src, out),
        QuantType::MXFP8 => dequant_mxfp8(src, out),
    }
}

/// Halved OCP E8M0 scale used by `QuantType::MXFP4` (matches `ggml_e8m0_to_fp32_half`).
#[inline]
pub fn e8m0_to_fp32_half(x: u8) -> f32 {
    let bits = if x < 2 {
        0x0020_0000u32 << (x as u32)
    } else {
        ((x as u32) - 1) << 23
    };
    f32::from_bits(bits)
}

/// OCP E8M0 scale (`2^(e-127)`) used by `QuantType::MXFP8` (matches `ggml_e8m0_to_fp32`).
#[inline]
pub fn e8m0_to_fp32(x: u8) -> f32 {
    let bits = match x {
        0xFF => 0x7FC0_0000u32,
        0 => 0x0040_0000u32,
        e => (e as u32) << 23,
    };
    f32::from_bits(bits)
}

const OFP8_E4M3_F32_LUT: [f32; 256] = {
    let mut lut = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        let v = i as u32;
        let sign = (v & 0x80) << 24;
        let exp = (v >> 3) & 0x0F;
        let mant = v & 0x07;
        let bits = if exp == 15 && mant == 7 {
            sign | 0x7FC0_0000
        } else if exp == 0 {
            if mant == 0 {
                sign
            } else {
                let mut m = mant;
                let mut shift = 0u32;
                while (m & 8) == 0 {
                    m <<= 1;
                    shift += 1;
                }
                sign | ((121 - shift) << 23) | ((m & 7) << 20)
            }
        } else {
            sign | ((exp + 120) << 23) | (mant << 20)
        };
        lut[i] = f32::from_bits(bits);
        i += 1;
    }
    lut
};

/// Convert an OFP8 E4M3FN byte to `f32`.
#[inline]
pub fn ofp8_e4m3_to_f32(v: u8) -> f32 {
    OFP8_E4M3_F32_LUT[v as usize]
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

fn dequant_q5_1(src: &[u8], out: &mut [f32]) {
    for (blk, y) in src.chunks_exact(24).zip(out.chunks_exact_mut(32)) {
        let d = f16_bits_to_f32(blk[0], blk[1]);
        let m = f16_bits_to_f32(blk[2], blk[3]);
        let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
        let qs = &blk[8..24];
        for j in 0..16 {
            let xh_0 = (((qh >> j) << 4) & 0x10) as u8;
            let xh_1 = ((qh >> (j + 12)) & 0x10) as u8;
            let x0 = (qs[j] & 0x0f) | xh_0;
            let x1 = (qs[j] >> 4) | xh_1;
            y[j] = (x0 as f32) * d + m;
            y[j + 16] = (x1 as f32) * d + m;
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

fn dequant_mxfp4(src: &[u8], out: &mut [f32]) {
    for (blk, y) in src.chunks_exact(17).zip(out.chunks_exact_mut(32)) {
        let d = e8m0_to_fp32_half(blk[0]);
        let qs = &blk[1..17];
        for j in 0..16 {
            y[j] = d * (KVALUES_MXFP4[(qs[j] & 0x0f) as usize] as f32);
            y[j + 16] = d * (KVALUES_MXFP4[(qs[j] >> 4) as usize] as f32);
        }
    }
}

fn dequant_mxfp8(src: &[u8], out: &mut [f32]) {
    for (blk, y) in src.chunks_exact(33).zip(out.chunks_exact_mut(32)) {
        let d = e8m0_to_fp32(blk[0]);
        let qs = &blk[1..33];
        for j in 0..32 {
            y[j] = d * ofp8_e4m3_to_f32(qs[j]);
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
    quantize_row_iq2_s_imatrix(src, None, out);
}

/// Quantize `src` (multiple of 256) into `IQ2_S` (`82 B / 256` weights) with optional per-element `imatrix` importance weights.
pub fn quantize_row_iq2_s_imatrix(src: &[f32], imatrix: Option<&[f32]>, out: &mut [u8]) {
    assert_eq!(src.len() % 256, 0);
    assert_eq!(out.len(), (src.len() / 256) * 82);
    if let Some(im) = imatrix {
        assert_eq!(im.len(), src.len());
    }
    let lut = iq2s_lut();

    for (sbi, (x, blk)) in src.chunks_exact(256).zip(out.chunks_exact_mut(82)).enumerate() {
        let mut wts = [1.0f32; 256];
        if let Some(im) = imatrix {
            for i in 0..256 {
                wts[i] = im[sbi * 256 + i].max(1e-8);
            }
        }
        let mut abs_x = [0.0f32; 256];
        let mut signs = [0u8; 32];
        let mut half_max = [0.0f32; 16];
        let mut half_wx2 = [0.0f32; 16];
        let mut global_max = 0.0f32;

        for l in 0..32 {
            let mut sg = 0u8;
            let mut hmax = half_max[l / 2];
            let mut hwx2 = half_wx2[l / 2];
            for j in 0..8 {
                let idx = l * 8 + j;
                let v = x[idx];
                if v < 0.0 {
                    sg |= 1u8 << j;
                }
                let av = v.abs();
                abs_x[idx] = av;
                hmax = hmax.max(av);
                hwx2 += wts[idx] * av * av;
            }
            signs[l] = sg;
            half_max[l / 2] = hmax;
            half_wx2[l / 2] = hwx2;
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
            let mut sum_wxy = 0.0f32;
            let mut sum_wy2 = 0.0f32;

            for h in 0..16 {
                let sc_est = ((half_max[h] / (d * 0.25 * 43.0)) - 0.5).clamp(0.0, 15.0) as usize;
                let sc_lo = sc_est.saturating_sub(3);
                let sc_hi = (sc_est + 3).min(15);

                let mut best_sc = sc_est as u8;
                let mut best_g0 = 0u16;
                let mut best_g1 = 0u16;
                let mut best_err = f32::INFINITY;
                let mut best_wxy_u = 0.0f32;
                let mut best_wy2_u = 0.0f32;

                let ax0 = &abs_x[h * 16..h * 16 + 8];
                let ax1 = &abs_x[h * 16 + 8..h * 16 + 16];
                let wt0 = &wts[h * 16..h * 16 + 8];
                let wt1 = &wts[h * 16 + 8..h * 16 + 16];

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

                    let (wdot, wg2) = if imatrix.is_some() {
                        let mut wd = 0.0f32;
                        let mut wg = 0.0f32;
                        for j in 0..8 {
                            wd += wt0[j] * ax0[j] * gb0[j] + wt1[j] * ax1[j] * gb1[j];
                            wg += wt0[j] * gb0[j] * gb0[j] + wt1[j] * gb1[j] * gb1[j];
                        }
                        (wd, wg)
                    } else {
                        let mut dot = 0.0f32;
                        for j in 0..8 {
                            dot += ax0[j] * gb0[j] + ax1[j] * gb1[j];
                        }
                        (dot, lut.grid_norm2[g0 as usize] + lut.grid_norm2[g1 as usize])
                    };
                    let err = half_wx2[h] - 2.0 * dl * wdot + dl * dl * wg2;
                    if err < best_err {
                        best_err = err;
                        best_sc = sc as u8;
                        best_g0 = g0;
                        best_g1 = g1;
                        best_wxy_u = scale_unit * wdot;
                        best_wy2_u = scale_unit * scale_unit * wg2;
                    }
                }
                scs[h] = best_sc;
                gidxs[h * 2] = best_g0;
                gidxs[h * 2 + 1] = best_g1;
                sum_wxy += best_wxy_u;
                sum_wy2 += best_wy2_u;
            }
            let d_opt = if sum_wy2 > 0.0 {
                (sum_wxy / sum_wy2).max(1e-12)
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

pub fn quantize_row_f32(src: &[f32], out: &mut [u8]) {
    assert_eq!(out.len(), src.len() * 4);
    for (v, dst) in src.iter().zip(out.chunks_exact_mut(4)) {
        dst.copy_from_slice(&v.to_le_bytes());
    }
}

pub fn quantize_row_f16(src: &[f32], out: &mut [u8]) {
    assert_eq!(out.len(), src.len() * 2);
    for (&v, dst) in src.iter().zip(out.chunks_exact_mut(2)) {
        dst.copy_from_slice(&f16::from_f32(v).to_le_bytes());
    }
}

pub fn quantize_row_bf16(src: &[f32], out: &mut [u8]) {
    assert_eq!(out.len(), src.len() * 2);
    for (&v, dst) in src.iter().zip(out.chunks_exact_mut(2)) {
        dst.copy_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
}

pub fn quantize_row_q8_0_imatrix(src: &[f32], imatrix: Option<&[f32]>, out: &mut [u8]) {
    assert_eq!(src.len() % 32, 0);
    assert_eq!(out.len(), (src.len() / 32) * 34);
    if let Some(im) = imatrix {
        assert_eq!(im.len(), src.len());
    }

    for (bi, (x, blk)) in src.chunks_exact(32).zip(out.chunks_exact_mut(34)).enumerate() {
        let mut max_abs = 0.0f32;
        for &v in x {
            max_abs = max_abs.max(v.abs());
        }
        if max_abs == 0.0 {
            blk.fill(0);
            continue;
        }
        let mut d = max_abs / 127.0;
        let mut qs = [0i8; 32];
        if let Some(im) = imatrix {
            let w = &im[bi * 32..bi * 32 + 32];
            for _ in 0..2 {
                let inv_d = 1.0 / d.max(1e-12);
                let mut sum_wxq = 0.0f32;
                let mut sum_wq2 = 0.0f32;
                for i in 0..32 {
                    let q = (x[i] * inv_d).round().clamp(-127.0, 127.0);
                    qs[i] = q as i8;
                    let wi = w[i].max(1e-8);
                    sum_wxq += wi * x[i] * q;
                    sum_wq2 += wi * q * q;
                }
                if sum_wq2 > 0.0 {
                    d = (sum_wxq / sum_wq2).max(1e-12);
                }
            }
        }
        let d16 = f16::from_f32(d);
        let df = d16.to_f32();
        if df.abs() < 1e-12 {
            blk.fill(0);
            continue;
        }
        let inv_d = 1.0 / df;
        blk[0..2].copy_from_slice(&d16.to_le_bytes());
        for i in 0..32 {
            let q = (x[i] * inv_d).round().clamp(-127.0, 127.0) as i8;
            blk[2 + i] = q as u8;
        }
    }
}

pub fn quantize_row_q4_0_imatrix(src: &[f32], imatrix: Option<&[f32]>, out: &mut [u8]) {
    assert_eq!(src.len() % 32, 0);
    assert_eq!(out.len(), (src.len() / 32) * 18);
    if let Some(im) = imatrix {
        assert_eq!(im.len(), src.len());
    }

    for (bi, (x, blk)) in src.chunks_exact(32).zip(out.chunks_exact_mut(18)).enumerate() {
        let mut max_abs = 0.0f32;
        let mut max_val = 0.0f32;
        for &v in x {
            if v.abs() > max_abs {
                max_abs = v.abs();
                max_val = v;
            }
        }
        if max_abs == 0.0 {
            blk.fill(0);
            continue;
        }
        let mut d = max_val / -8.0;
        if d == 0.0 {
            d = max_abs / 7.0;
        }
        let mut qs = [8u8; 32];
        for _ in 0..3 {
            if d.abs() < 1e-12 {
                break;
            }
            let inv_d = 1.0 / d;
            let mut sum_wxq = 0.0f32;
            let mut sum_wq2 = 0.0f32;
            for i in 0..32 {
                let qi = (x[i] * inv_d).round().clamp(-8.0, 7.0);
                qs[i] = (qi as i32 + 8) as u8;
                let wi = imatrix.map_or(1.0, |im| im[bi * 32 + i].max(1e-8));
                sum_wxq += wi * x[i] * qi;
                sum_wq2 += wi * qi * qi;
            }
            if sum_wq2 > 0.0 {
                let nd = sum_wxq / sum_wq2;
                if nd.abs() > 1e-12 {
                    d = nd;
                }
            }
        }
        let d16 = f16::from_f32(d);
        let df = d16.to_f32();
        if df.abs() < 1e-12 {
            blk.fill(0);
            continue;
        }
        let inv_d = 1.0 / df;
        for i in 0..32 {
            let qi = (x[i] * inv_d).round().clamp(-8.0, 7.0) as i32;
            qs[i] = (qi + 8) as u8;
        }
        blk[0..2].copy_from_slice(&d16.to_le_bytes());
        for j in 0..16 {
            blk[2 + j] = (qs[j] & 0x0f) | ((qs[j + 16] & 0x0f) << 4);
        }
    }
}

/// Quantize `src` (multiple of 32) into `IQ4_NL` (`18 B / 32` weights) with optional `imatrix` importance weights.
#[inline]
fn nearest_mxfp4_nibble(scaled: f32) -> usize {
    let a = scaled.abs();
    let mag_idx = if a < 0.5 {
        0
    } else if a < 1.5 {
        1
    } else if a < 2.5 {
        2
    } else if a < 3.5 {
        3
    } else if a < 5.0 {
        4
    } else if a < 7.0 {
        5
    } else if a < 10.0 {
        6
    } else {
        7
    };
    if mag_idx == 0 {
        0
    } else if scaled < 0.0 {
        mag_idx | 8
    } else {
        mag_idx
    }
}

/// Quantize `src` (multiple of 32) into `MXFP4` (`17 B / 32` weights: u8 E8M0 scale + 16B split-half nibbles),
/// picking the power-of-2 block exponent that minimizes optional importance-weighted MSE.
pub fn quantize_row_mxfp4_imatrix(src: &[f32], imatrix: Option<&[f32]>, out: &mut [u8]) {
    assert_eq!(src.len() % 32, 0);
    assert_eq!(out.len(), (src.len() / 32) * 17);
    if let Some(im) = imatrix {
        assert_eq!(im.len(), src.len());
    }

    for (bi, (x, blk)) in src.chunks_exact(32).zip(out.chunks_exact_mut(17)).enumerate() {
        let mut max_abs = 0.0f32;
        for &v in x {
            max_abs = max_abs.max(v.abs());
        }
        if max_abs == 0.0 {
            blk.fill(0);
            continue;
        }

        // Scale d = 2^(e - 128) maps nibbles of magnitude <= 12 to <= 12 * d.
        let ideal_exp = ((max_abs / 12.0).log2().ceil() as i32 + 128).clamp(0, 254);
        let lo_exp = (ideal_exp - 3).max(0);
        let hi_exp = (ideal_exp + 1).min(254);

        let mut best_e = ideal_exp as u8;
        let mut best_err = f64::INFINITY;
        let mut best_q = [0u8; 32];
        let im_blk = imatrix.map(|im| &im[bi * 32..bi * 32 + 32]);

        for e in lo_exp..=hi_exp {
            let d = e8m0_to_fp32_half(e as u8);
            if d == 0.0 || !d.is_finite() {
                continue;
            }
            let inv_d = 1.0 / d;
            let mut err = 0.0f64;
            let mut cand_q = [0u8; 32];
            for i in 0..32 {
                let idx = nearest_mxfp4_nibble(x[i] * inv_d);
                cand_q[i] = idx as u8;
                let diff = (x[i] - d * (KVALUES_MXFP4[idx] as f32)) as f64;
                let w = im_blk.map_or(1.0f64, |im| (im[i].max(1e-8)) as f64);
                err += w * diff * diff;
            }
            if err < best_err {
                best_err = err;
                best_e = e as u8;
                best_q = cand_q;
            }
        }

        blk[0] = best_e;
        for j in 0..16 {
            blk[1 + j] = (best_q[j] & 0x0F) | ((best_q[j + 16] & 0x0F) << 4);
        }
    }
}

pub fn quantize_row_iq4_nl_imatrix(src: &[f32], imatrix: Option<&[f32]>, out: &mut [u8]) {
    assert_eq!(src.len() % 32, 0);
    assert_eq!(out.len(), (src.len() / 32) * 18);
    if let Some(im) = imatrix {
        assert_eq!(im.len(), src.len());
    }

    let mut kvals = [0.0f32; 16];
    for i in 0..16 {
        kvals[i] = KVALUES_IQ4NL[i] as f32;
    }

    let nearest_iq4 = |val: f32| -> usize {
        // KVALUES_IQ4NL is strictly increasing across 0..16.
        let mut lo = 0usize;
        let mut hi = 15usize;
        while lo + 1 < hi {
            let mid = (lo + hi) / 2;
            if kvals[mid] <= val {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        if (val - kvals[lo]).abs() <= (kvals[hi] - val).abs() {
            lo
        } else {
            hi
        }
    };

    for (bi, (x, blk)) in src.chunks_exact(32).zip(out.chunks_exact_mut(18)).enumerate() {
        let mut max_abs = 0.0f32;
        for &v in x {
            max_abs = max_abs.max(v.abs());
        }
        if max_abs == 0.0 {
            blk.fill(0);
            continue;
        }

        let eval_sign = |init_d: f32| -> (f16, [u8; 32], f32) {
            let mut d = init_d;
            let mut qidx = [0u8; 32];
            for _ in 0..4 {
                if d.abs() < 1e-12 {
                    break;
                }
                let inv_d = 1.0 / d;
                let mut sum_wxk = 0.0f32;
                let mut sum_wk2 = 0.0f32;
                for i in 0..32 {
                    let idx = nearest_iq4(x[i] * inv_d);
                    qidx[i] = idx as u8;
                    let kv = kvals[idx];
                    let wi = imatrix.map_or(1.0, |im| im[bi * 32 + i].max(1e-8));
                    sum_wxk += wi * x[i] * kv;
                    sum_wk2 += wi * kv * kv;
                }
                if sum_wk2 > 0.0 {
                    let nd = sum_wxk / sum_wk2;
                    if nd.abs() > 1e-12 {
                        d = nd;
                    }
                }
            }
            let d16 = f16::from_f32(d);
            let df = d16.to_f32();
            if df.abs() < 1e-12 {
                let err = (0..32)
                    .map(|i| {
                        let wi = imatrix.map_or(1.0, |im| im[bi * 32 + i].max(1e-8));
                        wi * x[i] * x[i]
                    })
                    .sum();
                return (f16::ZERO, [8u8; 32], err);
            }
            let inv_d = 1.0 / df;
            let mut err = 0.0f32;
            for i in 0..32 {
                let idx = nearest_iq4(x[i] * inv_d);
                qidx[i] = idx as u8;
                let diff = x[i] - df * kvals[idx];
                let wi = imatrix.map_or(1.0, |im| im[bi * 32 + i].max(1e-8));
                err += wi * diff * diff;
            }
            (d16, qidx, err)
        };

        let d_base = (max_abs / 120.0).max(1e-12);
        let c_pos = eval_sign(d_base);
        let c_neg = eval_sign(-d_base);
        let (best_d, best_q, _) = if c_pos.2 <= c_neg.2 { c_pos } else { c_neg };

        blk[0..2].copy_from_slice(&best_d.to_le_bytes());
        for j in 0..16 {
            blk[2 + j] = (best_q[j] & 0x0f) | ((best_q[j + 16] & 0x0f) << 4);
        }
    }
}

/// Quantize `src` (multiple of 256) into `Q4_K` (`144 B / 256` weights) with optional `imatrix` importance weights.
pub fn quantize_row_q4_k_imatrix(src: &[f32], imatrix: Option<&[f32]>, out: &mut [u8]) {
    assert_eq!(src.len() % 256, 0);
    assert_eq!(out.len(), (src.len() / 256) * 144);
    if let Some(im) = imatrix {
        assert_eq!(im.len(), src.len());
    }

    for (sbi, (x, blk)) in src.chunks_exact(256).zip(out.chunks_exact_mut(144)).enumerate() {
        let mut scales_f = [0.0f32; 8];
        let mut mins_f = [0.0f32; 8];
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;

        for j in 0..8 {
            let sx = &x[j * 32..j * 32 + 32];
            let mut min_v = 0.0f32;
            let mut max_v = 0.0f32;
            for &v in sx {
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
            if max_v == min_v {
                continue;
            }
            let mut m = (-min_v).max(0.0);
            let mut d = ((max_v + m) / 15.0).max(0.0);
            if d > 0.0 {
                for _ in 0..3 {
                    let inv_d = 1.0 / d;
                    let mut sw = 0.0f32;
                    let mut swq = 0.0f32;
                    let mut swq2 = 0.0f32;
                    let mut swx = 0.0f32;
                    let mut swxq = 0.0f32;
                    for i in 0..32 {
                        let q = ((sx[i] + m) * inv_d).round().clamp(0.0, 15.0);
                        let wi = imatrix.map_or(1.0, |im| im[sbi * 256 + j * 32 + i].max(1e-8));
                        sw += wi;
                        swq += wi * q;
                        swq2 += wi * q * q;
                        swx += wi * sx[i];
                        swxq += wi * sx[i] * q;
                    }
                    let denom = sw * swq2 - swq * swq;
                    if denom > 1e-12 {
                        let nd = (sw * swxq - swq * swx) / denom;
                        let nm = (swq * swxq - swq2 * swx) / denom;
                        if nd > 0.0 && nm >= 0.0 {
                            d = nd;
                            m = nm;
                        }
                    }
                }
            }
            scales_f[j] = d;
            mins_f[j] = m;
            max_scale = max_scale.max(d);
            max_min = max_min.max(m);
        }

        if max_scale == 0.0 && max_min == 0.0 {
            blk.fill(0);
            continue;
        }

        let d16 = f16::from_f32(max_scale / 63.0);
        let dmin16 = f16::from_f32(max_min / 63.0);
        let d_sup = d16.to_f32();
        let dmin_sup = dmin16.to_f32();

        let mut sc = [0u8; 8];
        let mut mn = [0u8; 8];
        let mut qvals = [0u8; 256];
        for j in 0..8 {
            sc[j] = if d_sup > 1e-12 {
                (scales_f[j] / d_sup).round().clamp(0.0, 63.0) as u8
            } else {
                0
            };
            mn[j] = if dmin_sup > 1e-12 {
                (mins_f[j] / dmin_sup).round().clamp(0.0, 63.0) as u8
            } else {
                0
            };
            let dj = d_sup * (sc[j] as f32);
            let mj = dmin_sup * (mn[j] as f32);
            let sx = &x[j * 32..j * 32 + 32];
            if dj > 1e-12 {
                let inv_dj = 1.0 / dj;
                for i in 0..32 {
                    qvals[j * 32 + i] = ((sx[i] + mj) * inv_dj).round().clamp(0.0, 15.0) as u8;
                }
            }
        }

        blk[0..2].copy_from_slice(&d16.to_le_bytes());
        blk[2..4].copy_from_slice(&dmin16.to_le_bytes());
        for j in 0..4 {
            blk[4 + j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6);
            blk[8 + j] = (mn[j] & 63) | ((mn[j + 4] >> 4) << 6);
            blk[12 + j] = (sc[j + 4] & 0x0f) | ((mn[j + 4] & 0x0f) << 4);
        }
        for chunk in 0..4 {
            let qdst = &mut blk[16 + chunk * 32..16 + (chunk + 1) * 32];
            let q0 = &qvals[chunk * 64..chunk * 64 + 32];
            let q1 = &qvals[chunk * 64 + 32..chunk * 64 + 64];
            for l in 0..32 {
                qdst[l] = (q0[l] & 0x0f) | ((q1[l] & 0x0f) << 4);
            }
        }
    }
}

struct Iq3sLut {
    grid_idx: Box<[u16; 4096]>,
    grid_bytes: [[f32; 4]; 512],
}

fn iq3s_lut() -> &'static Iq3sLut {
    static LUT: OnceLock<Iq3sLut> = OnceLock::new();
    LUT.get_or_init(|| {
        const LEVELS: [i32; 8] = [1, 3, 5, 7, 9, 11, 13, 15];
        let mut grid_bytes = [[0.0f32; 4]; 512];
        let mut grid_i32 = [[0i32; 4]; 512];
        for (gi, &val) in IQ3S_GRID.iter().enumerate() {
            let bs = val.to_le_bytes();
            for j in 0..4 {
                grid_i32[gi][j] = bs[j] as i32;
                grid_bytes[gi][j] = bs[j] as f32;
            }
        }
        let mut grid_idx = vec![0u16; 4096].into_boxed_slice();
        for idx8 in 0..4096usize {
            let target = [
                LEVELS[idx8 & 7],
                LEVELS[(idx8 >> 3) & 7],
                LEVELS[(idx8 >> 6) & 7],
                LEVELS[(idx8 >> 9) & 7],
            ];
            let mut best_gi = 0usize;
            let mut best_dist = i32::MAX;
            for (gi, g) in grid_i32.iter().enumerate() {
                let mut d2 = 0i32;
                for j in 0..4 {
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
            grid_idx[idx8] = best_gi as u16;
        }
        Iq3sLut {
            grid_idx: grid_idx.try_into().unwrap(),
            grid_bytes,
        }
    })
}

/// Quantize `src` (multiple of 256) into `IQ3_S` (`110 B / 256` weights) with optional `imatrix` importance weights.
pub fn quantize_row_iq3_s_imatrix(src: &[f32], imatrix: Option<&[f32]>, out: &mut [u8]) {
    assert_eq!(src.len() % 256, 0);
    assert_eq!(out.len(), (src.len() / 256) * 110);
    if let Some(im) = imatrix {
        assert_eq!(im.len(), src.len());
    }
    let lut = iq3s_lut();

    for (sbi, (x, blk)) in src.chunks_exact(256).zip(out.chunks_exact_mut(110)).enumerate() {
        let mut abs_x = [0.0f32; 256];
        let mut wts = [1.0f32; 256];
        let mut signs = [0u8; 32];
        let mut half_max = [0.0f32; 8];
        let mut half_wx2 = [0.0f32; 8];
        let mut global_max = 0.0f32;

        if let Some(im) = imatrix {
            for i in 0..256 {
                wts[i] = im[sbi * 256 + i].max(1e-8);
            }
        }

        for l in 0..32 {
            let mut sg = 0u8;
            let h = l / 4;
            let mut hmax = half_max[h];
            let mut hwx2 = half_wx2[h];
            for j in 0..8 {
                let idx = l * 8 + j;
                let v = x[idx];
                if v < 0.0 {
                    sg |= KMASK_IQ2XS[j];
                }
                let av = v.abs();
                abs_x[idx] = av;
                hmax = hmax.max(av);
                hwx2 += wts[idx] * av * av;
            }
            signs[l] = sg;
            half_max[h] = hmax;
            half_wx2[h] = hwx2;
            global_max = global_max.max(hmax);
        }

        if global_max == 0.0 {
            blk.fill(0);
            continue;
        }

        let pack_with_d = |d_raw: f32| -> (f16, [u8; 8], [u16; 64], f32) {
            let d16 = f16::from_f32(d_raw);
            let d = d16.to_f32();
            let mut scs = [0u8; 8];
            let mut gidxs = [0u16; 64];
            if d <= 1e-12 {
                return (f16::ZERO, scs, gidxs, 0.0);
            }
            let mut sum_wxy = 0.0f32;
            let mut sum_wy2 = 0.0f32;

            for h in 0..8 {
                let sc_est = (((half_max[h] / (d * 15.0)) - 1.0) * 0.5)
                    .round()
                    .clamp(0.0, 15.0) as usize;
                let sc_lo = sc_est.saturating_sub(3);
                let sc_hi = (sc_est + 3).min(15);

                let mut best_sc = sc_est as u8;
                let mut best_gs = [0u16; 8];
                let mut best_err = f32::INFINITY;
                let mut best_wxy_u = 0.0f32;
                let mut best_wy2_u = 0.0f32;

                for sc in sc_lo..=sc_hi {
                    let scale_unit = (1 + 2 * sc) as f32;
                    let db = d * scale_unit;
                    let inv_db = 1.0 / db;

                    let mut cur_gs = [0u16; 8];
                    let mut wdot = 0.0f32;
                    let mut wg2 = 0.0f32;
                    for g in 0..8 {
                        let base = h * 32 + g * 4;
                        let mut idx8 = 0usize;
                        for j in 0..4 {
                            let k = (((abs_x[base + j] * inv_db) - 1.0) * 0.5)
                                .round()
                                .clamp(0.0, 7.0) as usize;
                            idx8 |= k << (3 * j);
                        }
                        let gi = lut.grid_idx[idx8];
                        cur_gs[g] = gi;
                        let gb = &lut.grid_bytes[gi as usize];
                        for j in 0..4 {
                            let wi = wts[base + j];
                            wdot += wi * abs_x[base + j] * gb[j];
                            wg2 += wi * gb[j] * gb[j];
                        }
                    }
                    let err = half_wx2[h] - 2.0 * db * wdot + db * db * wg2;
                    if err < best_err {
                        best_err = err;
                        best_sc = sc as u8;
                        best_gs = cur_gs;
                        best_wxy_u = scale_unit * wdot;
                        best_wy2_u = scale_unit * scale_unit * wg2;
                    }
                }
                scs[h] = best_sc;
                gidxs[h * 8..h * 8 + 8].copy_from_slice(&best_gs);
                sum_wxy += best_wxy_u;
                sum_wy2 += best_wy2_u;
            }
            let d_opt = if sum_wy2 > 0.0 {
                (sum_wxy / sum_wy2).max(1e-12)
            } else {
                d
            };
            (d16, scs, gidxs, d_opt)
        };

        let d_init = (global_max / (31.0 * 15.0)).max(1e-12);
        let (mut d16, mut scs, mut gidxs, d_opt) = pack_with_d(d_init);
        if (d_opt - d16.to_f32()).abs() > 0.01 * d16.to_f32() {
            let (d16_2, scs_2, gidxs_2, _) = pack_with_d(d_opt);
            d16 = d16_2;
            scs = scs_2;
            gidxs = gidxs_2;
        }

        blk[0..2].copy_from_slice(&d16.to_le_bytes());
        for h in 0..8 {
            let mut qh_b = 0u8;
            for l in 0..4 {
                let g1 = gidxs[h * 8 + 2 * l] as usize;
                let g2 = gidxs[h * 8 + 2 * l + 1] as usize;
                blk[2 + h * 8 + 2 * l] = (g1 & 0xff) as u8;
                blk[2 + h * 8 + 2 * l + 1] = (g2 & 0xff) as u8;
                qh_b |= (((g1 >> 8) & 1) as u8) << (2 * l);
                qh_b |= (((g2 >> 8) & 1) as u8) << (2 * l + 1);
            }
            blk[66 + h] = qh_b;
        }
        blk[74..106].copy_from_slice(&signs);
        for ib in 0..4 {
            blk[106 + ib] = (scs[ib * 2] & 0x0f) | ((scs[ib * 2 + 1] & 0x0f) << 4);
        }
    }
}

/// Dispatch row quantization for `qt` with optional per-column `imatrix` importance weights.
pub fn quantize_row_with_imatrix(
    qt: QuantType,
    src: &[f32],
    imatrix: Option<&[f32]>,
    out: &mut [u8],
) -> Result<(), String> {
    let bs = qt.block_size();
    if src.len() % bs != 0 {
        return Err(format!(
            "cannot quantize row of len {} into {:?} (requires multiple of {bs})",
            src.len(),
            qt
        ));
    }
    if out.len() != qt.row_bytes(src.len()) {
        return Err(format!(
            "output buffer len {} != expected {} for {:?}",
            out.len(),
            qt.row_bytes(src.len()),
            qt
        ));
    }
    match qt {
        QuantType::F32 => quantize_row_f32(src, out),
        QuantType::F16 => quantize_row_f16(src, out),
        QuantType::BF16 => quantize_row_bf16(src, out),
        QuantType::Q4_0 => quantize_row_q4_0_imatrix(src, imatrix, out),
        QuantType::Q8_0 => quantize_row_q8_0_imatrix(src, imatrix, out),
        QuantType::Q2_0 => quantize_row_q2_0(src, out),
        QuantType::Q4_K => quantize_row_q4_k_imatrix(src, imatrix, out),
        QuantType::IQ2_XXS => quantize_row_iq2_xxs_imatrix(src, imatrix, out),
        QuantType::IQ2_S => quantize_row_iq2_s_imatrix(src, imatrix, out),
        QuantType::IQ3_XXS => quantize_row_iq3_xxs_imatrix(src, imatrix, out),
        QuantType::IQ3_S => quantize_row_iq3_s_imatrix(src, imatrix, out),
        QuantType::IQ4_NL => quantize_row_iq4_nl_imatrix(src, imatrix, out),
        QuantType::IQ4_XS => quantize_row_iq4_xs_imatrix(src, imatrix, out),
        QuantType::MXFP4 => quantize_row_mxfp4_imatrix(src, imatrix, out),
        other => {
            return Err(format!(
                "direct re-encoding into {:?} is unsupported; choose MXFP4, IQ4_XS, IQ4_NL, IQ3_S, IQ3_XXS, Q4_K, Q8_0, IQ2_S, IQ2_XXS, Q2_0, BF16, F16, or F32",
                other
            ));
        }
    }
    Ok(())
}

struct Iq2xxsLut {
    grid_f32: [[f32; 8]; 256],
    top8_gi: [[u8; 8]; 6561],
    sign_to_k7: [u8; 256], // `0xFF` if parity mismatch (requires flipping 1 bit)
}

fn iq2xxs_lut() -> &'static Iq2xxsLut {
    static LUT: OnceLock<Iq2xxsLut> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut grid_f32 = [[0.0f32; 8]; 256];
        for (gi, &val) in IQ2XXS_GRID.iter().enumerate() {
            let bs = val.to_le_bytes();
            for j in 0..8 {
                grid_f32[gi][j] = bs[j] as f32;
            }
        }
        const LEVELS: [f32; 3] = [8.0, 25.0, 43.0];
        let mut top8_gi = [[0u8; 8]; 6561];
        for idx3 in 0..6561usize {
            let mut tmp = idx3;
            let mut target = [0.0f32; 8];
            for t in &mut target {
                *t = LEVELS[tmp % 3];
                tmp /= 3;
            }
            let mut best = [(f32::INFINITY, 0u8); 8];
            for (gi, g) in grid_f32.iter().enumerate() {
                let mut d2 = 0.0f32;
                for j in 0..8 {
                    let df = target[j] - g[j];
                    d2 += df * df;
                }
                if d2 < best[7].0 {
                    best[7] = (d2, gi as u8);
                    let mut k = 7usize;
                    while k > 0 && best[k].0 < best[k - 1].0 {
                        best.swap(k, k - 1);
                        k -= 1;
                    }
                }
            }
            for k in 0..8 {
                top8_gi[idx3][k] = best[k].1;
            }
        }
        let mut sign_to_k7 = [0xFFu8; 256];
        for (k7, &sg) in KSIGNS_IQ2XS.iter().enumerate() {
            sign_to_k7[sg as usize] = k7 as u8;
        }
        Iq2xxsLut {
            grid_f32,
            top8_gi,
            sign_to_k7,
        }
    })
}

/// Quantize `src` (multiple of 256) into `IQ2_XXS` (`66 B / 256` weights) with optional `imatrix` importance weights.
pub fn quantize_row_iq2_xxs_imatrix(src: &[f32], imatrix: Option<&[f32]>, out: &mut [u8]) {
    assert_eq!(src.len() % 256, 0);
    assert_eq!(out.len(), (src.len() / 256) * 66);
    if let Some(im) = imatrix {
        assert_eq!(im.len(), src.len());
    }
    let lut = iq2xxs_lut();

    for (sbi, (x, blk)) in src.chunks_exact(256).zip(out.chunks_exact_mut(66)).enumerate() {
        let mut wts = [1.0f32; 256];
        if let Some(im) = imatrix {
            for i in 0..256 {
                wts[i] = im[sbi * 256 + i].max(1e-8);
            }
        }
        let mut blk_max = 0.0f32;
        let mut sub_max = [0.0f32; 8];
        let mut sub_wx2 = [0.0f32; 8];
        for ib32 in 0..8 {
            let mut sm = 0.0f32;
            let mut wx2 = 0.0f32;
            for i in 0..32 {
                let idx = ib32 * 32 + i;
                let av = x[idx].abs();
                sm = sm.max(av);
                wx2 += wts[idx] * av * av;
            }
            sub_max[ib32] = sm;
            sub_wx2[ib32] = wx2;
            blk_max = blk_max.max(sm);
        }
        if blk_max == 0.0 {
            blk.fill(0);
            continue;
        }

        let pack_with_d = |d_raw: f32| -> (f16, [u32; 8], [u32; 8], f32) {
            let d16 = f16::from_f32(d_raw);
            let d = d16.to_f32();
            let mut aux0_arr = [0u32; 8];
            let mut aux1_arr = [0u32; 8];
            if d <= 1e-12 {
                return (f16::ZERO, aux0_arr, aux1_arr, 0.0);
            }
            let mut sum_wxy = 0.0f32;
            let mut sum_wy2 = 0.0f32;

            for ib32 in 0..8 {
                if sub_max[ib32] == 0.0 {
                    continue;
                }
                let sx = &x[ib32 * 32..ib32 * 32 + 32];
                let sw = &wts[ib32 * 32..ib32 * 32 + 32];
                let sc_est = ((sub_max[ib32] / (d * 0.25 * 36.0)) - 0.5)
                    .round()
                    .clamp(0.0, 15.0) as u32;
                let sc_lo = sc_est.saturating_sub(4);
                let sc_hi = (sc_est + 4).min(15);

                let mut best_err = f32::INFINITY;
                let mut best_aux0 = 0u32;
                let mut best_aux1 = 0u32;
                let mut best_wxy_u = 0.0f32;
                let mut best_wy2_u = 0.0f32;

                for sc4 in sc_lo..=sc_hi {
                    let scale_unit = (0.5 + sc4 as f32) * 0.25;
                    let db = d * scale_unit;
                    let t1 = 16.5 * db;
                    let t2 = 34.0 * db;

                    let mut aux8 = [0u8; 4];
                    let mut aux1 = sc4 << 28;
                    let mut wdot = 0.0f32;
                    let mut wg2 = 0.0f32;

                    for l in 0..4 {
                        let lx = &sx[l * 8..l * 8 + 8];
                        let lw = &sw[l * 8..l * 8 + 8];
                        let mut raw_sg = 0u8;
                        let mut ax = [0.0f32; 8];
                        let mut idx3 = 0usize;
                        let mut p3 = 1usize;
                        for j in 0..8 {
                            let v = lx[j];
                            if v < 0.0 {
                                raw_sg |= KMASK_IQ2XS[j];
                            }
                            let av = v.abs();
                            ax[j] = av;
                            let c = if av < t1 {
                                0
                            } else if av < t2 {
                                1
                            } else {
                                2
                            };
                            idx3 += c * p3;
                            p3 *= 3;
                        }

                        let cands = &lut.top8_gi[idx3];
                        let mut best_gi = cands[0] as usize;
                        let mut best_k7 = 0u8;
                        let mut best_l_err = f32::INFINITY;
                        let parity_ok = lut.sign_to_k7[raw_sg as usize] != 0xFF;

                        for &cgi in cands {
                            let gi = cgi as usize;
                            let g = &lut.grid_f32[gi];
                            let k7 = if parity_ok {
                                lut.sign_to_k7[raw_sg as usize]
                            } else {
                                let mut best_j = 0usize;
                                let mut min_pen = f32::INFINITY;
                                for j in 0..8 {
                                    let pen = lw[j] * ax[j] * g[j];
                                    if pen < min_pen {
                                        min_pen = pen;
                                        best_j = j;
                                    }
                                }
                                lut.sign_to_k7[(raw_sg ^ KMASK_IQ2XS[best_j]) as usize]
                            };
                            let final_sg = KSIGNS_IQ2XS[k7 as usize];
                            let mut l_err = 0.0f32;
                            for j in 0..8 {
                                let sgn = if (final_sg & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                                let df = lx[j] - db * g[j] * sgn;
                                l_err += lw[j] * df * df;
                            }
                            if l_err < best_l_err {
                                best_l_err = l_err;
                                best_gi = gi;
                                best_k7 = k7;
                            }
                        }

                        let g_sel = &lut.grid_f32[best_gi];
                        let final_sg = KSIGNS_IQ2XS[best_k7 as usize];
                        for j in 0..8 {
                            let sgn = if (final_sg & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                            let signed_g = g_sel[j] * sgn;
                            wdot += lw[j] * lx[j] * signed_g;
                            wg2 += lw[j] * g_sel[j] * g_sel[j];
                        }
                        aux8[l] = best_gi as u8;
                        aux1 |= (best_k7 as u32) << (7 * l);
                    }

                    let sub_err = sub_wx2[ib32] - 2.0 * db * wdot + db * db * wg2;
                    if sub_err < best_err {
                        best_err = sub_err;
                        best_aux0 = u32::from_le_bytes(aux8);
                        best_aux1 = aux1;
                        best_wxy_u = scale_unit * wdot;
                        best_wy2_u = scale_unit * scale_unit * wg2;
                    }
                }

                aux0_arr[ib32] = best_aux0;
                aux1_arr[ib32] = best_aux1;
                sum_wxy += best_wxy_u;
                sum_wy2 += best_wy2_u;
            }

            let d_opt = if sum_wy2 > 0.0 {
                (sum_wxy / sum_wy2).max(1e-12)
            } else {
                d
            };
            (d16, aux0_arr, aux1_arr, d_opt)
        };

        let d_init = blk_max / (15.5 * 0.25 * 36.0);
        let (mut d16, mut aux0_arr, mut aux1_arr, mut d_opt) = pack_with_d(d_init);
        for _ in 0..2 {
            if (d_opt - d16.to_f32()).abs() > 0.008 * d16.to_f32() {
                let (d16_next, a0_next, a1_next, d_next) = pack_with_d(d_opt);
                d16 = d16_next;
                aux0_arr = a0_next;
                aux1_arr = a1_next;
                d_opt = d_next;
            } else {
                break;
            }
        }

        blk[0..2].copy_from_slice(&d16.to_le_bytes());
        for ib32 in 0..8 {
            blk[2 + ib32 * 8..2 + ib32 * 8 + 4].copy_from_slice(&aux0_arr[ib32].to_le_bytes());
            blk[2 + ib32 * 8 + 4..2 + ib32 * 8 + 8].copy_from_slice(&aux1_arr[ib32].to_le_bytes());
        }
    }
}

#[inline]
fn nearest_iq4nl_idx(val: f32) -> usize {
    // Midpoints between consecutive KVALUES_IQ4NL =
    // [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
    if val <= -4.5 {
        if val <= -57.0 {
            if val <= -93.5 {
                if val <= -115.5 { 0 } else { 1 }
            } else if val <= -74.0 {
                2
            } else {
                3
            }
        } else if val <= -28.5 {
            if val <= -42.0 { 4 } else { 5 }
        } else if val <= -16.0 {
            6
        } else {
            7
        }
    } else if val <= 45.5 {
        if val <= 19.0 {
            if val <= 7.0 { 8 } else { 9 }
        } else if val <= 31.5 {
            10
        } else {
            11
        }
    } else if val <= 79.0 {
        if val <= 61.0 { 12 } else { 13 }
    } else if val <= 101.0 {
        14
    } else {
        15
    }
}

/// Quantize `src` (multiple of 256) into `IQ4_XS` (`136 B / 256` weights) with optional `imatrix` importance weights.
pub fn quantize_row_iq4_xs_imatrix(src: &[f32], imatrix: Option<&[f32]>, out: &mut [u8]) {
    assert_eq!(src.len() % 256, 0);
    assert_eq!(out.len(), (src.len() / 256) * 136);
    if let Some(im) = imatrix {
        assert_eq!(im.len(), src.len());
    }
    let mut kvals = [0.0f32; 16];
    for i in 0..16 {
        kvals[i] = KVALUES_IQ4NL[i] as f32;
    }

    for (sbi, (x, blk)) in src.chunks_exact(256).zip(out.chunks_exact_mut(136)).enumerate() {
        let mut wts = [1.0f32; 256];
        if let Some(im) = imatrix {
            for i in 0..256 {
                wts[i] = im[sbi * 256 + i].max(1e-8);
            }
        }

        // First find ideal real-valued signed scale `dl_ideal[ib]` per 32-weight sub-block.
        let mut dl_ideal = [0.0f32; 8];
        let mut sub_wx2 = [0.0f32; 8];
        let mut max_pos_dl = 0.0f32;
        let mut max_neg_dl = 0.0f32;

        for ib in 0..8 {
            let sx = &x[ib * 32..ib * 32 + 32];
            let sw = &wts[ib * 32..ib * 32 + 32];
            let mut max_abs = 0.0f32;
            let mut wx2 = 0.0f32;
            for i in 0..32 {
                let av = sx[i].abs();
                max_abs = max_abs.max(av);
                wx2 += sw[i] * sx[i] * sx[i];
            }
            sub_wx2[ib] = wx2;
            if max_abs == 0.0 {
                continue;
            }
            let fit_sign = |init_dl: f32| -> (f32, f32) {
                let mut dl = init_dl;
                for _ in 0..3 {
                    if dl.abs() < 1e-12 {
                        break;
                    }
                    let inv = 1.0 / dl;
                    let mut sum_wxk = 0.0f32;
                    let mut sum_wk2 = 0.0f32;
                    for i in 0..32 {
                        let idx = nearest_iq4nl_idx(sx[i] * inv);
                        let kv = kvals[idx];
                        sum_wxk += sw[i] * sx[i] * kv;
                        sum_wk2 += sw[i] * kv * kv;
                    }
                    if sum_wk2 > 0.0 {
                        let nd = sum_wxk / sum_wk2;
                        if nd.abs() > 1e-12 {
                            dl = nd;
                        }
                    }
                }
                if dl.abs() < 1e-12 {
                    return (0.0, wx2);
                }
                let inv = 1.0 / dl;
                let mut err = 0.0f32;
                for i in 0..32 {
                    let kv = kvals[nearest_iq4nl_idx(sx[i] * inv)];
                    let df = sx[i] - dl * kv;
                    err += sw[i] * df * df;
                }
                (dl, err)
            };
            let base = (max_abs / 120.0).max(1e-12);
            let cp = fit_sign(base);
            let cn = fit_sign(-base);
            let best_dl = if cp.1 <= cn.1 { cp.0 } else { cn.0 };
            dl_ideal[ib] = best_dl;
            if best_dl >= 0.0 {
                max_pos_dl = max_pos_dl.max(best_dl);
            } else {
                max_neg_dl = max_neg_dl.max(-best_dl);
            }
        }

        let d_init = (max_pos_dl / 31.0).max(max_neg_dl / 32.0);
        if d_init <= 0.0 {
            blk.fill(0);
            continue;
        }

        let pack_with_d = |d_raw: f32| -> (f16, [u8; 8], [[u8; 32]; 8], f32) {
            let d16 = f16::from_f32(d_raw);
            let d = d16.to_f32();
            let mut lss = [32u8; 8];
            let mut qall = [[8u8; 32]; 8];
            if d <= 1e-12 {
                return (f16::ZERO, lss, qall, 0.0);
            }
            let mut sum_wxy = 0.0f32;
            let mut sum_wy2 = 0.0f32;

            for ib in 0..8 {
                if sub_wx2[ib] == 0.0 {
                    continue;
                }
                let sx = &x[ib * 32..ib * 32 + 32];
                let sw = &wts[ib * 32..ib * 32 + 32];
                let est = (32.0 + (dl_ideal[ib] / d).round()).clamp(0.0, 63.0) as i32;
                let mirror = (64 - est).clamp(0, 63);
                let mut cand_mask = 0u64;
                for c in (est - 2).max(0)..=(est + 2).min(63) {
                    cand_mask |= 1u64 << (c as u32);
                }
                for c in (mirror - 1).max(0)..=(mirror + 1).min(63) {
                    cand_mask |= 1u64 << (c as u32);
                }

                let mut best_ls = 32u8;
                let mut best_q = [8u8; 32];
                let mut best_err = sub_wx2[ib];
                let mut best_wxy_u = 0.0f32;
                let mut best_wy2_u = 0.0f32;

                let mut m = cand_mask;
                while m != 0 {
                    let ls = m.trailing_zeros() as i32;
                    m &= m - 1;
                    let su = (ls - 32) as f32;
                    if su == 0.0 {
                        continue;
                    }
                    let dl = d * su;
                    let inv = 1.0 / dl;
                    let mut cur_q = [0u8; 32];
                    let mut wdot = 0.0f32;
                    let mut wk2 = 0.0f32;
                    for i in 0..32 {
                        let idx = nearest_iq4nl_idx(sx[i] * inv);
                        cur_q[i] = idx as u8;
                        let kv = kvals[idx];
                        wdot += sw[i] * sx[i] * kv;
                        wk2 += sw[i] * kv * kv;
                    }
                    let err = sub_wx2[ib] - 2.0 * dl * wdot + dl * dl * wk2;
                    if err < best_err {
                        best_err = err;
                        best_ls = ls as u8;
                        best_q = cur_q;
                        best_wxy_u = su * wdot;
                        best_wy2_u = su * su * wk2;
                    }
                }
                lss[ib] = best_ls;
                qall[ib] = best_q;
                sum_wxy += best_wxy_u;
                sum_wy2 += best_wy2_u;
            }

            let d_opt = if sum_wy2 > 0.0 {
                (sum_wxy / sum_wy2).max(1e-12)
            } else {
                d
            };
            (d16, lss, qall, d_opt)
        };

        let (mut d16, mut lss, mut qall, mut d_opt) = pack_with_d(d_init);
        for _ in 0..2 {
            if (d_opt - d16.to_f32()).abs() > 0.005 * d16.to_f32() {
                let (d16_2, lss_2, qall_2, d_next) = pack_with_d(d_opt);
                d16 = d16_2;
                lss = lss_2;
                qall = qall_2;
                d_opt = d_next;
            } else {
                break;
            }
        }

        blk[0..2].copy_from_slice(&d16.to_le_bytes());
        let mut scales_h = 0u16;
        let mut scales_l = [0u8; 4];
        for ib in 0..8 {
            let ls = lss[ib] & 0x3f;
            scales_l[ib / 2] |= (ls & 0x0f) << (4 * (ib % 2));
            scales_h |= (((ls >> 4) & 0x03) as u16) << (2 * ib);
            let qdst = &mut blk[8 + ib * 16..8 + (ib + 1) * 16];
            for j in 0..16 {
                qdst[j] = (qall[ib][j] & 0x0f) | ((qall[ib][j + 16] & 0x0f) << 4);
            }
        }
        blk[2..4].copy_from_slice(&scales_h.to_le_bytes());
        blk[4..8].copy_from_slice(&scales_l);
    }
}

struct Iq3xxsLut {
    grid_f32: [[f32; 4]; 256],
    top4_gi: [[u8; 4]; 4096],
    sign_to_k7: [u8; 256],
}

fn iq3xxs_lut() -> &'static Iq3xxsLut {
    static LUT: OnceLock<Iq3xxsLut> = OnceLock::new();
    LUT.get_or_init(|| {
        const LEVELS: [f32; 8] = [4.0, 12.0, 20.0, 28.0, 36.0, 44.0, 52.0, 62.0];
        let mut grid_f32 = [[0.0f32; 4]; 256];
        for (gi, &val) in IQ3XXS_GRID.iter().enumerate() {
            let bs = val.to_le_bytes();
            for j in 0..4 {
                grid_f32[gi][j] = bs[j] as f32;
            }
        }
        let mut top4_gi = [[0u8; 4]; 4096];
        for idx8 in 0..4096usize {
            let target = [
                LEVELS[idx8 & 7],
                LEVELS[(idx8 >> 3) & 7],
                LEVELS[(idx8 >> 6) & 7],
                LEVELS[(idx8 >> 9) & 7],
            ];
            let mut best = [(f32::INFINITY, 0u8); 4];
            for (gi, g) in grid_f32.iter().enumerate() {
                let mut d2 = 0.0f32;
                for j in 0..4 {
                    let df = target[j] - g[j];
                    d2 += df * df;
                }
                if d2 < best[3].0 {
                    best[3] = (d2, gi as u8);
                    let mut k = 3usize;
                    while k > 0 && best[k].0 < best[k - 1].0 {
                        best.swap(k, k - 1);
                        k -= 1;
                    }
                }
            }
            for k in 0..4 {
                top4_gi[idx8][k] = best[k].1;
            }
        }
        let mut sign_to_k7 = [0xFFu8; 256];
        for (k7, &sg) in KSIGNS_IQ2XS.iter().enumerate() {
            sign_to_k7[sg as usize] = k7 as u8;
        }
        Iq3xxsLut {
            grid_f32,
            top4_gi,
            sign_to_k7,
        }
    })
}

/// Quantize `src` (multiple of 256) into `IQ3_XXS` (`98 B / 256` weights) with optional `imatrix` importance weights.
pub fn quantize_row_iq3_xxs_imatrix(src: &[f32], imatrix: Option<&[f32]>, out: &mut [u8]) {
    assert_eq!(src.len() % 256, 0);
    assert_eq!(out.len(), (src.len() / 256) * 98);
    if let Some(im) = imatrix {
        assert_eq!(im.len(), src.len());
    }
    let lut = iq3xxs_lut();

    for (sbi, (x, blk)) in src.chunks_exact(256).zip(out.chunks_exact_mut(98)).enumerate() {
        let mut wts = [1.0f32; 256];
        if let Some(im) = imatrix {
            for i in 0..256 {
                wts[i] = im[sbi * 256 + i].max(1e-8);
            }
        }
        let mut blk_max = 0.0f32;
        let mut sub_max = [0.0f32; 8];
        let mut sub_wx2 = [0.0f32; 8];
        for ib32 in 0..8 {
            let mut sm = 0.0f32;
            let mut wx2 = 0.0f32;
            for i in 0..32 {
                let idx = ib32 * 32 + i;
                let av = x[idx].abs();
                sm = sm.max(av);
                wx2 += wts[idx] * av * av;
            }
            sub_max[ib32] = sm;
            sub_wx2[ib32] = wx2;
            blk_max = blk_max.max(sm);
        }
        if blk_max == 0.0 {
            blk.fill(0);
            continue;
        }

        let pack_with_d = |d_raw: f32| -> (f16, [u8; 64], [u32; 8], f32) {
            let d16 = f16::from_f32(d_raw);
            let d = d16.to_f32();
            let mut qs = [0u8; 64];
            let mut aux_arr = [0u32; 8];
            if d <= 1e-12 {
                return (f16::ZERO, qs, aux_arr, 0.0);
            }
            let mut sum_wxy = 0.0f32;
            let mut sum_wy2 = 0.0f32;

            for ib32 in 0..8 {
                if sub_max[ib32] == 0.0 {
                    continue;
                }
                let sx = &x[ib32 * 32..ib32 * 32 + 32];
                let sw = &wts[ib32 * 32..ib32 * 32 + 32];
                let sc_est = ((sub_max[ib32] / (d * 0.5 * 56.0)) - 0.5)
                    .round()
                    .clamp(0.0, 15.0) as u32;
                let sc_lo = sc_est.saturating_sub(3);
                let sc_hi = (sc_est + 3).min(15);

                let mut best_err = f32::INFINITY;
                let mut best_q8 = [0u8; 8];
                let mut best_aux = 0u32;
                let mut best_wxy_u = 0.0f32;
                let mut best_wy2_u = 0.0f32;

                for sc4 in sc_lo..=sc_hi {
                    let scale_unit = (0.5 + sc4 as f32) * 0.5;
                    let db = d * scale_unit;
                    let inv_db = 1.0 / db;

                    let mut q8 = [0u8; 8];
                    let mut aux32 = sc4 << 28;
                    let mut wdot = 0.0f32;
                    let mut wg2 = 0.0f32;

                    for l in 0..4 {
                        let lx = &sx[l * 8..l * 8 + 8];
                        let lw = &sw[l * 8..l * 8 + 8];
                        let mut raw_sg = 0u8;
                        let mut ax = [0.0f32; 8];
                        for j in 0..8 {
                            if lx[j] < 0.0 {
                                raw_sg |= KMASK_IQ2XS[j];
                            }
                            ax[j] = lx[j].abs();
                        }
                        let mut idx8_0 = 0usize;
                        let mut idx8_1 = 0usize;
                        for j in 0..4 {
                            let k0 = (((ax[j] * inv_db) - 4.0) * 0.125).round().clamp(0.0, 7.0) as usize;
                            let k1 = (((ax[j + 4] * inv_db) - 4.0) * 0.125).round().clamp(0.0, 7.0) as usize;
                            idx8_0 |= k0 << (3 * j);
                            idx8_1 |= k1 << (3 * j);
                        }
                        let c0 = &lut.top4_gi[idx8_0];
                        let c1 = &lut.top4_gi[idx8_1];

                        let mut best_g0 = c0[0] as usize;
                        let mut best_g1 = c1[0] as usize;
                        let mut best_k7 = 0u8;

                        if lut.sign_to_k7[raw_sg as usize] != 0xFF {
                            best_k7 = lut.sign_to_k7[raw_sg as usize];
                            let mut min_e0 = f32::INFINITY;
                            for &cg0 in c0 {
                                let g = &lut.grid_f32[cg0 as usize];
                                let mut e0 = 0.0f32;
                                for j in 0..4 {
                                    let df = ax[j] - db * g[j];
                                    e0 += lw[j] * df * df;
                                }
                                if e0 < min_e0 {
                                    min_e0 = e0;
                                    best_g0 = cg0 as usize;
                                }
                            }
                            let mut min_e1 = f32::INFINITY;
                            for &cg1 in c1 {
                                let g = &lut.grid_f32[cg1 as usize];
                                let mut e1 = 0.0f32;
                                for j in 0..4 {
                                    let df = ax[j + 4] - db * g[j];
                                    e1 += lw[j + 4] * df * df;
                                }
                                if e1 < min_e1 {
                                    min_e1 = e1;
                                    best_g1 = cg1 as usize;
                                }
                            }
                        } else {
                            let mut min_err = f32::INFINITY;
                            for &cg0 in c0 {
                                let g0 = &lut.grid_f32[cg0 as usize];
                                for &cg1 in c1 {
                                    let g1 = &lut.grid_f32[cg1 as usize];
                                    let mut best_j = 0usize;
                                    let mut min_pen = f32::INFINITY;
                                    for j in 0..4 {
                                        let p0 = lw[j] * ax[j] * g0[j];
                                        if p0 < min_pen {
                                            min_pen = p0;
                                            best_j = j;
                                        }
                                        let p1 = lw[j + 4] * ax[j + 4] * g1[j];
                                        if p1 < min_pen {
                                            min_pen = p1;
                                            best_j = j + 4;
                                        }
                                    }
                                    let k7 = lut.sign_to_k7[(raw_sg ^ KMASK_IQ2XS[best_j]) as usize];
                                    let fsg = KSIGNS_IQ2XS[k7 as usize];
                                    let mut l_err = 0.0f32;
                                    for j in 0..4 {
                                        let s0 = if (fsg & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                                        let s1 = if (fsg & KMASK_IQ2XS[j + 4]) != 0 { -1.0 } else { 1.0 };
                                        let df0 = lx[j] - db * g0[j] * s0;
                                        let df1 = lx[j + 4] - db * g1[j] * s1;
                                        l_err += lw[j] * df0 * df0 + lw[j + 4] * df1 * df1;
                                    }
                                    if l_err < min_err {
                                        min_err = l_err;
                                        best_g0 = cg0 as usize;
                                        best_g1 = cg1 as usize;
                                        best_k7 = k7;
                                    }
                                }
                            }
                        }

                        let g0_sel = &lut.grid_f32[best_g0];
                        let g1_sel = &lut.grid_f32[best_g1];
                        let fsg = KSIGNS_IQ2XS[best_k7 as usize];
                        for j in 0..4 {
                            let s0 = if (fsg & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                            let s1 = if (fsg & KMASK_IQ2XS[j + 4]) != 0 { -1.0 } else { 1.0 };
                            wdot += lw[j] * lx[j] * (g0_sel[j] * s0)
                                + lw[j + 4] * lx[j + 4] * (g1_sel[j] * s1);
                            wg2 += lw[j] * g0_sel[j] * g0_sel[j]
                                + lw[j + 4] * g1_sel[j] * g1_sel[j];
                        }
                        q8[2 * l] = best_g0 as u8;
                        q8[2 * l + 1] = best_g1 as u8;
                        aux32 |= (best_k7 as u32) << (7 * l);
                    }

                    let sub_err = sub_wx2[ib32] - 2.0 * db * wdot + db * db * wg2;
                    if sub_err < best_err {
                        best_err = sub_err;
                        best_q8 = q8;
                        best_aux = aux32;
                        best_wxy_u = scale_unit * wdot;
                        best_wy2_u = scale_unit * scale_unit * wg2;
                    }
                }

                qs[ib32 * 8..ib32 * 8 + 8].copy_from_slice(&best_q8);
                aux_arr[ib32] = best_aux;
                sum_wxy += best_wxy_u;
                sum_wy2 += best_wy2_u;
            }

            let d_opt = if sum_wy2 > 0.0 {
                (sum_wxy / sum_wy2).max(1e-12)
            } else {
                d
            };
            (d16, qs, aux_arr, d_opt)
        };

        let d_init = blk_max / (15.5 * 0.5 * 56.0);
        let (mut d16, mut qs, mut aux_arr, mut d_opt) = pack_with_d(d_init);
        for _ in 0..2 {
            if (d_opt - d16.to_f32()).abs() > 0.008 * d16.to_f32() {
                let (d16_2, qs_2, aux_2, d_next) = pack_with_d(d_opt);
                d16 = d16_2;
                qs = qs_2;
                aux_arr = aux_2;
                d_opt = d_next;
            } else {
                break;
            }
        }

        blk[0..2].copy_from_slice(&d16.to_le_bytes());
        blk[2..66].copy_from_slice(&qs);
        for ib32 in 0..8 {
            blk[66 + ib32 * 4..66 + ib32 * 4 + 4].copy_from_slice(&aux_arr[ib32].to_le_bytes());
        }
    }
}

#[cfg(test)]
mod quant_encoder_tests {
    use super::*;

    fn sqnr_db(orig: &[f32], recon: &[f32]) -> f32 {
        let mut sig = 0.0f64;
        let mut err = 0.0f64;
        for (&a, &b) in orig.iter().zip(recon.iter()) {
            let af = a as f64;
            let df = af - (b as f64);
            sig += af * af;
            err += df * df;
        }
        10.0 * ((sig / err.max(1e-30)).log10() as f32)
    }

    #[test]
    fn test_iq4_xs_and_iq3_xxs_imatrix_roundtrip_sqnr() {
        let n = 2048usize;
        let mut src = vec![0.0f32; n];
        let mut imat = vec![1.0f32; n];
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for i in 0..n {
            // Box-Muller-like near-Gaussian distribution matching DeepSeek-V4.1 weights
            let mut acc = 0.0f32;
            for _ in 0..6 {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                acc += (((state >> 32) as u32) as f32) / (u32::MAX as f32) - 0.5;
            }
            let sub_scale = 0.015 * (1.0 + 0.6 * (((i / 32) as f32) * 0.7).sin());
            src[i] = acc * sub_scale;
            imat[i] = 0.5 + ((i % 37) as f32) * 0.1;
        }

        let mut q_iq4xs = vec![0u8; QuantType::IQ4_XS.row_bytes(n)];
        quantize_row_with_imatrix(QuantType::IQ4_XS, &src, Some(&imat), &mut q_iq4xs).unwrap();
        let mut rec_iq4xs = vec![0.0f32; n];
        dequantize_row(QuantType::IQ4_XS, &q_iq4xs, &mut rec_iq4xs);
        let sqnr_iq4xs = sqnr_db(&src, &rec_iq4xs);
        assert!(
            sqnr_iq4xs > 21.0,
            "IQ4_XS roundtrip SQNR too low: {sqnr_iq4xs:.2} dB"
        );

        let mut q_iq3xxs = vec![0u8; QuantType::IQ3_XXS.row_bytes(n)];
        quantize_row_with_imatrix(QuantType::IQ3_XXS, &src, Some(&imat), &mut q_iq3xxs).unwrap();
        let mut rec_iq3xxs = vec![0.0f32; n];
        dequantize_row(QuantType::IQ3_XXS, &q_iq3xxs, &mut rec_iq3xxs);
        let sqnr_iq3xxs = sqnr_db(&src, &rec_iq3xxs);
        println!(
            "  Encoder SQNR: IQ4_XS = {sqnr_iq4xs:.2} dB (4.25 bpw) | IQ3_XXS = {sqnr_iq3xxs:.2} dB (3.06 bpw)"
        );
        assert!(
            sqnr_iq3xxs > 14.5,
            "IQ3_XXS roundtrip SQNR too low: {sqnr_iq3xxs:.2} dB"
        );
    }
}
