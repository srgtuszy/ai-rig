use crate::RgbImageU8;
use airig_gguf::{MmprojHyperParams, MmprojProjectorType};
use half::bf16;
use sha2::{Digest, Sha256};
use std::sync::atomic::{AtomicU8, Ordering};

const BICUBIC_OUT_ROW_TILE: usize = 32;
const BICUBIC_PARALLEL_MIN_PIXELS: usize = 512 * 512;
const BICUBIC_MAX_WORKERS: usize = 4;

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx512_bicubic() -> bool {
    static CACHED: AtomicU8 = AtomicU8::new(0);
    match CACHED.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let ok = std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl");
            CACHED.store(if ok { 1 } else { 2 }, Ordering::Relaxed);
            ok
        }
    }
}

#[derive(Clone, Debug)]
pub struct PreprocessedImage {
    pub projector_type: MmprojProjectorType,
    pub resized_width: usize,
    pub resized_height: usize,
    pub patches_w: usize,
    pub patches_h: usize,
    pub llm_w: usize,
    pub llm_h: usize,
    pub n_llm_tokens: usize,
    /// `[n_patches, 3 * patch_size * patch_size]` F32 patch vectors ready for `W_patch * X^T + b`.
    /// - For `DeepSeek41V`: raster-scan `(py in 0..patches_h, px in 0..patches_w)` order.
    /// - For `Qwen3VlMerger`: `2x2` spatial merge block `(by, bx, dy, dx)` order so post-ViT
    ///   reshaping into `[n_patches / 4, 4 * n_embd]` requires zero GPU permutations.
    pub patches_f32: Vec<f32>,
    /// 2D Vision RoPE row (`y`) positions `[n_patches]` matching `patches_f32` order.
    pub pos_y: Vec<i32>,
    /// 2D Vision RoPE col (`x`) positions `[n_patches]` matching `patches_f32` order.
    pub pos_x: Vec<i32>,
    /// Content digest mixing `(mmproj_name, projector_type, resized_w, resized_h, img.sha256)`.
    pub span_sha256: [u8; 32],
}

pub fn compute_media_span_sha256(
    hp: &MmprojHyperParams,
    resized_w: usize,
    resized_h: usize,
    img_sha256: &[u8; 32],
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"AIRIG_MMPROJ_SPAN_V1");
    hasher.update(hp.projector_type.as_str().as_bytes());
    hasher.update((hp.projection_dim as u64).to_le_bytes());
    hasher.update((hp.n_layer as u64).to_le_bytes());
    hasher.update((resized_w as u64).to_le_bytes());
    hasher.update((resized_h as u64).to_le_bytes());
    hasher.update(img_sha256);
    hasher.finalize().into()
}

/// Fast O(1) calculation of exact LLM visual token count `(llm_w, llm_h, n_llm_tokens)`
/// from `(orig_w, orig_h)` without resizing pixels.
pub fn estimate_image_llm_tokens(
    orig_w: u32,
    orig_h: u32,
    hp: &MmprojHyperParams,
) -> (usize, usize, usize) {
    match hp.projector_type {
        MmprojProjectorType::DeepSeek41V => {
            let (bw, bh) = plan_deepseek41v_grid(
                orig_w as usize,
                orig_h as usize,
                hp.patch_size,
                hp.n_merge,
                hp.max_image_tokens,
                hp.image_min_pixels,
            );
            let pw = bw / hp.patch_size;
            let ph = bh / hp.patch_size;
            let llm_w = pw.div_ceil(hp.n_merge);
            let llm_h = ph.div_ceil(hp.n_merge);
            (llm_w, llm_h, llm_h * (llm_w + 1) + 2)
        }
        MmprojProjectorType::Qwen3VlMerger => {
            let factor = hp.patch_size * hp.n_merge;
            let (bw, bh) = smart_resize_qwen3vl(
                orig_w as usize,
                orig_h as usize,
                factor,
                hp.image_min_pixels,
                hp.image_max_pixels,
            );
            let llm_w = bw / factor;
            let llm_h = bh / factor;
            (llm_w, llm_h, llm_w * llm_h)
        }
    }
}

pub fn preprocess_image_for_mmproj(
    img: &RgbImageU8,
    hp: &MmprojHyperParams,
) -> PreprocessedImage {
    match hp.projector_type {
        MmprojProjectorType::DeepSeek41V => preprocess_deepseek41v(img, hp),
        MmprojProjectorType::Qwen3VlMerger => preprocess_qwen3vl(img, hp),
    }
}

#[inline]
fn align_up(v: usize, align: usize) -> usize {
    v.div_ceil(align) * align
}

/// Exact port of `mtmd_image_preprocessor_deepseek41v::plan_grid` (`inference/image_processor.py` V4.1).
fn plan_deepseek41v_grid(
    mut width: usize,
    mut height: usize,
    p: usize,
    r: usize,
    max_n_token: usize,
    min_pixels: usize,
) -> (usize, usize) {
    width = width.max(1);
    height = height.max(1);
    let n_tokens = |bh: usize, bw: usize| -> usize {
        let n_llm_h = (bh / p).div_ceil(r);
        let n_llm_w = (bw / p).div_ceil(r);
        n_llm_h * (n_llm_w + 1) + 2
    };

    if min_pixels > 0 && width * height < min_pixels {
        let ratio = (min_pixels as f64 / ((width * height) as f64)).sqrt();
        width = ((width as f64) * ratio) as usize;
        height = ((height as f64) * ratio) as usize;
    }

    let mut best_width = align_up(width.max(1), p);
    let mut best_height = align_up(height.max(1), p);

    if n_tokens(best_height, best_width) > max_n_token {
        let ratio = (height as f64) / (width as f64);
        let max_w_f = (((max_n_token.saturating_sub(2)) as f64) / ratio + 0.25).sqrt() - 0.5;
        let max_h_f = max_w_f * ratio;
        let cell = p * r;
        if max_w_f < 1.0 {
            best_height = (max_n_token.saturating_sub(2) / 2).max(1) * cell;
            best_width = cell;
        } else if max_h_f < 1.0 {
            best_height = cell;
            best_width = max_n_token.saturating_sub(3).max(1) * cell;
        } else {
            let beta = ((max_w_f.floor() * (cell as f64)) / (width as f64))
                .min((max_h_f.floor() * (cell as f64)) / (height as f64));
            best_height = (((height as f64) * beta / (p as f64)).floor() as usize).max(1) * p;
            best_width = (((width as f64) * beta / (p as f64)).floor() as usize).max(1) * p;
        }
    }
    (best_width.max(p), best_height.max(p))
}

/// Exact port of `mtmd_image_preprocessor_qwen3vl::smart_resize` (`round_ties_even` in f64).
fn smart_resize_qwen3vl(
    width: usize,
    height: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> (usize, usize) {
    let h = height.max(1) as f64;
    let w = width.max(1) as f64;
    let f = factor.max(1) as f64;

    let mut h_bar = ((h / f).round_ties_even() as usize) * factor;
    let mut w_bar = ((w / f).round_ties_even() as usize) * factor;
    if h_bar * w_bar > max_pixels && max_pixels > 0 {
        let beta = ((h * w) / (max_pixels as f64)).sqrt();
        h_bar = ((h / beta / f).floor() as usize) * factor;
        w_bar = ((w / beta / f).floor() as usize) * factor;
    } else if h_bar * w_bar < min_pixels && min_pixels > 0 {
        let beta = ((min_pixels as f64) / (h * w)).sqrt();
        h_bar = ((h * beta / f).ceil() as usize) * factor;
        w_bar = ((w * beta / f).ceil() as usize) * factor;
    }
    (w_bar.max(factor), h_bar.max(factor))
}

struct FlatTaps {
    starts: Vec<usize>,
    offs: Vec<usize>,
    weights: Vec<f32>,
}

impl FlatTaps {
    #[inline]
    fn tap(&self, idx: usize) -> (usize, &[f32]) {
        let o0 = self.offs[idx];
        let o1 = self.offs[idx + 1];
        (self.starts[idx], &self.weights[o0..o1])
    }
}

/// Exact Pillow-compatible separable bicubic (`a = -0.5` Catmull-Rom / Pillow cubic antialiasing)
/// RGB u8 resizer with support horizon scaling on downsampling (matching PIL `Image.BICUBIC`).
fn resize_rgb_bicubic_pillow(src: &RgbImageU8, dst_w: usize, dst_h: usize) -> Vec<u8> {
    let src_w = src.width as usize;
    let src_h = src.height as usize;
    if src_w == dst_w && src_h == dst_h {
        return src.rgb.clone();
    }

    #[inline]
    fn bicubic_kernel(x: f64) -> f64 {
        const A: f64 = -0.5; // PIL Image.BICUBIC uses Keys a = -0.5
        let ax = x.abs();
        if ax < 1.0 {
            ((A + 2.0) * ax - (A + 3.0)) * ax * ax + 1.0
        } else if ax < 2.0 {
            (((ax - 5.0) * ax + 8.0) * ax - 4.0) * A
        } else {
            0.0
        }
    }

    let build_taps = |in_sz: usize, out_sz: usize| -> FlatTaps {
        let scale = (in_sz as f64) / (out_sz as f64);
        let filter_scale = scale.max(1.0);
        let support = 2.0 * filter_scale;
        let ksize = (support.ceil() as usize) * 2 + 1;
        let mut starts = Vec::with_capacity(out_sz);
        let mut offs = Vec::with_capacity(out_sz + 1);
        let mut weights = Vec::with_capacity(out_sz * ksize.min(in_sz));
        offs.push(0);
        let mut tmp_w = Vec::with_capacity(ksize);
        for o in 0..out_sz {
            let center = ((o as f64) + 0.5) * scale;
            let xmin = ((center - support + 0.5).floor().max(0.0)) as usize;
            let xmax = (((center + support + 0.5).floor() as isize)
                .clamp(0, in_sz as isize) as usize)
                .min(xmin + ksize);
            let count = xmax.saturating_sub(xmin).max(1);
            tmp_w.clear();
            let mut wsum = 0.0f64;
            for x in xmin..(xmin + count).min(in_sz) {
                let d = ((x as f64) - center + 0.5) / filter_scale;
                let kv = bicubic_kernel(d);
                tmp_w.push(kv);
                wsum += kv;
            }
            let inv = if wsum != 0.0 { 1.0 / wsum } else { 0.0 };
            for &v in &tmp_w {
                weights.push((v * inv) as f32);
            }
            starts.push(xmin.min(in_sz - 1));
            offs.push(weights.len());
        }
        FlatTaps {
            starts,
            offs,
            weights,
        }
    };

    let x_taps = build_taps(src_w, dst_w);
    let y_taps = build_taps(src_h, dst_h);

    let mut out = vec![0u8; dst_h * dst_w * 3];
    let total_px = src_w.saturating_mul(src_h).max(dst_w.saturating_mul(dst_h));
    let hw_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2);
    let n_workers = if total_px >= BICUBIC_PARALLEL_MIN_PIXELS && dst_h >= BICUBIC_OUT_ROW_TILE * 2
    {
        (dst_h / BICUBIC_OUT_ROW_TILE).clamp(1, hw_threads.clamp(1, BICUBIC_MAX_WORKERS))
    } else {
        1
    };

    if n_workers <= 1 {
        resize_band_strip_mined(
            &src.rgb,
            src_w,
            src_h,
            dst_w,
            0,
            &x_taps,
            &y_taps,
            &mut out,
        );
    } else {
        let rows_per_worker = dst_h.div_ceil(n_workers);
        std::thread::scope(|scope| {
            let mut rem = out.as_mut_slice();
            let mut oy0 = 0usize;
            while oy0 < dst_h && !rem.is_empty() {
                let band_rows = rows_per_worker.min(dst_h - oy0);
                let (band_out, next_rem) = rem.split_at_mut(band_rows * dst_w * 3);
                rem = next_rem;
                let rgb_ref = &src.rgb;
                let xt_ref = &x_taps;
                let yt_ref = &y_taps;
                scope.spawn(move || {
                    resize_band_strip_mined(
                        rgb_ref,
                        src_w,
                        src_h,
                        dst_w,
                        oy0,
                        xt_ref,
                        yt_ref,
                        band_out,
                    );
                });
                oy0 += band_rows;
            }
        });
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn resize_band_strip_mined(
    src_rgb: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    oy_base: usize,
    x_taps: &FlatTaps,
    y_taps: &FlatTaps,
    band_out: &mut [u8],
) {
    let band_h = band_out.len() / (dst_w * 3);
    if band_h == 0 {
        return;
    }
    let row_ch = dst_w * 3;
    let mut horiz_tile: Vec<f32> = Vec::new();
    let mut cached_sy0 = usize::MAX;
    let mut cached_sy1 = 0usize;
    let mut next_tile_buf: Vec<f32> = Vec::new();

    #[cfg(target_arch = "x86_64")]
    let use_avx512 = has_avx512_bicubic();

    let mut local_oy = 0usize;
    while local_oy < band_h {
        let tile_end = (local_oy + BICUBIC_OUT_ROW_TILE).min(band_h);
        let mut sy_min = src_h;
        let mut sy_max = 0usize;
        for r in local_oy..tile_end {
            let (st, w) = y_taps.tap(oy_base + r);
            sy_min = sy_min.min(st);
            sy_max = sy_max.max((st + w.len()).min(src_h));
        }
        let need_rows = sy_max.saturating_sub(sy_min);
        if need_rows == 0 {
            local_oy = tile_end;
            continue;
        }

        next_tile_buf.resize(need_rows * row_ch, 0.0f32);
        // Copy any overlapping horizontal rows already computed in the previous strip!
        let mut cur_sy = sy_min;
        while cur_sy < sy_max {
            if cur_sy >= cached_sy0 && cur_sy < cached_sy1 {
                let ov_end = cached_sy1.min(sy_max);
                let cnt = ov_end - cur_sy;
                let src_off = (cur_sy - cached_sy0) * row_ch;
                let dst_off = (cur_sy - sy_min) * row_ch;
                next_tile_buf[dst_off..dst_off + cnt * row_ch]
                    .copy_from_slice(&horiz_tile[src_off..src_off + cnt * row_ch]);
                cur_sy = ov_end;
            } else {
                let seg_end = if cur_sy < cached_sy0 {
                    cached_sy0.min(sy_max)
                } else {
                    sy_max
                };
                let dst_off = (cur_sy - sy_min) * row_ch;
                compute_horiz_span(
                    src_rgb,
                    src_w,
                    dst_w,
                    cur_sy,
                    seg_end - cur_sy,
                    x_taps,
                    &mut next_tile_buf[dst_off..dst_off + (seg_end - cur_sy) * row_ch],
                    #[cfg(target_arch = "x86_64")]
                    use_avx512,
                );
                cur_sy = seg_end;
            }
        }
        std::mem::swap(&mut horiz_tile, &mut next_tile_buf);
        cached_sy0 = sy_min;
        cached_sy1 = sy_max;

        for r in local_oy..tile_end {
            let (st, w) = y_taps.tap(oy_base + r);
            let rel_y = st - sy_min;
            let drow = &mut band_out[r * row_ch..(r + 1) * row_ch];
            #[cfg(target_arch = "x86_64")]
            if use_avx512 {
                unsafe {
                    vertical_row_avx512(&horiz_tile[rel_y * row_ch..], row_ch, w, drow);
                }
                continue;
            }
            vertical_row_scalar(&horiz_tile[rel_y * row_ch..], row_ch, w, drow);
        }

        local_oy = tile_end;
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_horiz_span(
    src_rgb: &[u8],
    src_w: usize,
    dst_w: usize,
    sy_start: usize,
    n_rows: usize,
    x_taps: &FlatTaps,
    dst_horiz: &mut [f32],
    #[cfg(target_arch = "x86_64")] use_avx512: bool,
) {
    let row_ch = dst_w * 3;
    let mut r = 0usize;
    #[cfg(target_arch = "x86_64")]
    if use_avx512 {
        while r + 16 <= n_rows {
            unsafe {
                horiz_16rows_avx512(
                    src_rgb,
                    src_w,
                    dst_w,
                    sy_start + r,
                    x_taps,
                    &mut dst_horiz[r * row_ch..(r + 16) * row_ch],
                );
            }
            r += 16;
        }
    }
    while r < n_rows {
        let sy = sy_start + r;
        let srow = &src_rgb[sy * src_w * 3..(sy + 1) * src_w * 3];
        let drow = &mut dst_horiz[r * row_ch..(r + 1) * row_ch];
        for ox in 0..dst_w {
            let (st, weights) = x_taps.tap(ox);
            let mut acc_r = 0.0f32;
            let mut acc_g = 0.0f32;
            let mut acc_b = 0.0f32;
            for (k, &w) in weights.iter().enumerate() {
                let base = (st + k) * 3;
                acc_r += (srow[base] as f32) * w;
                acc_g += (srow[base + 1] as f32) * w;
                acc_b += (srow[base + 2] as f32) * w;
            }
            drow[ox * 3] = acc_r;
            drow[ox * 3 + 1] = acc_g;
            drow[ox * 3 + 2] = acc_b;
        }
        r += 1;
    }
}

#[inline]
fn vertical_row_scalar(horiz_base: &[f32], row_ch: usize, weights: &[f32], drow: &mut [u8]) {
    let mut col = 0usize;
    while col + 16 <= row_ch {
        let mut acc = [0.0f32; 16];
        for (k, &w) in weights.iter().enumerate() {
            let src = &horiz_base[k * row_ch + col..k * row_ch + col + 16];
            for i in 0..16 {
                acc[i] += src[i] * w;
            }
        }
        for i in 0..16 {
            drow[col + i] = acc[i].round().clamp(0.0, 255.0) as u8;
        }
        col += 16;
    }
    while col < row_ch {
        let mut acc = 0.0f32;
        for (k, &w) in weights.iter().enumerate() {
            acc += horiz_base[k * row_ch + col] * w;
        }
        drow[col] = acc.round().clamp(0.0, 255.0) as u8;
        col += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn horiz_16rows_avx512(
    src_rgb: &[u8],
    src_w: usize,
    dst_w: usize,
    sy0: usize,
    x_taps: &FlatTaps,
    dst_16: &mut [f32],
) {
    use std::arch::x86_64::*;

    let src_stride = src_w * 3;
    let row_ch = dst_w * 3;
    let rgb_len = src_rgb.len();
    let rgb_ptr = src_rgb.as_ptr();
    let mut row_offs = [0usize; 16];
    for (i, slot) in row_offs.iter_mut().enumerate() {
        *slot = (sy0 + i) * src_stride;
    }

    let mask_ff = _mm512_set1_epi32(0xFF);
    let mut r_arr = [0.0f32; 16];
    let mut g_arr = [0.0f32; 16];
    let mut b_arr = [0.0f32; 16];

    for ox in 0..dst_w {
        let (st, weights) = x_taps.tap(ox);
        let mut acc_r = _mm512_setzero_ps();
        let mut acc_g = _mm512_setzero_ps();
        let mut acc_b = _mm512_setzero_ps();

        for (k, &w) in weights.iter().enumerate() {
            let px_off = (st + k) * 3;
            let mut packed = [0i32; 16];
            for l in 0..16 {
                let boff = row_offs[l] + px_off;
                packed[l] = if boff + 4 <= rgb_len {
                    unsafe { (rgb_ptr.add(boff) as *const i32).read_unaligned() }
                } else {
                    unsafe {
                        (*rgb_ptr.add(boff) as i32)
                            | ((*rgb_ptr.add(boff + 1) as i32) << 8)
                            | ((*rgb_ptr.add(boff + 2) as i32) << 16)
                    }
                };
            }
            let raw = unsafe { _mm512_loadu_si512(packed.as_ptr() as *const __m512i) };
            let rf = _mm512_cvtepi32_ps(_mm512_and_si512(raw, mask_ff));
            let gf = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32::<8>(raw), mask_ff));
            let bf = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32::<16>(raw), mask_ff));
            let wv = _mm512_set1_ps(w);
            // Separate `vmulps` + `vaddps` (no FMA) preserves 0-ULP bit parity with scalar reference.
            acc_r = _mm512_add_ps(acc_r, _mm512_mul_ps(rf, wv));
            acc_g = _mm512_add_ps(acc_g, _mm512_mul_ps(gf, wv));
            acc_b = _mm512_add_ps(acc_b, _mm512_mul_ps(bf, wv));
        }

        unsafe {
            _mm512_storeu_ps(r_arr.as_mut_ptr(), acc_r);
            _mm512_storeu_ps(g_arr.as_mut_ptr(), acc_g);
            _mm512_storeu_ps(b_arr.as_mut_ptr(), acc_b);
        }
        let col_base = ox * 3;
        for l in 0..16 {
            let d = l * row_ch + col_base;
            dst_16[d] = r_arr[l];
            dst_16[d + 1] = g_arr[l];
            dst_16[d + 2] = b_arr[l];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn vertical_row_avx512(
    horiz_base: &[f32],
    row_ch: usize,
    weights: &[f32],
    drow: &mut [u8],
) {
    use std::arch::x86_64::*;

    let zero = _mm512_setzero_ps();
    let v255 = _mm512_set1_ps(255.0);
    let half = _mm512_set1_ps(0.5);
    let one = _mm512_set1_ps(1.0);
    let h_ptr = horiz_base.as_ptr();
    let d_ptr = drow.as_mut_ptr();

    let mut col = 0usize;
    while col + 16 <= row_ch {
        let mut acc = _mm512_setzero_ps();
        for (k, &w) in weights.iter().enumerate() {
            let hv = unsafe { _mm512_loadu_ps(h_ptr.add(k * row_ch + col)) };
            let wv = _mm512_set1_ps(w);
            // Separate `vmulps` + `vaddps` preserves 0-ULP IEEE-754 parity with scalar accumulation.
            acc = _mm512_add_ps(acc, _mm512_mul_ps(hv, wv));
        }
        let clamped = _mm512_min_ps(_mm512_max_ps(acc, zero), v255);
        // Exact IEEE `roundf` (ties-away-from-zero) on `[0.0, 255.0]`:
        // `rn_even` matches `roundf` everywhere except exact `even + 0.5`, where `clamped - rn_even == 0.5`.
        let rn_even = _mm512_roundscale_ps::<0x08>(clamped);
        let tie_mask = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(_mm512_sub_ps(clamped, rn_even), half);
        let rounded = _mm512_mask_add_ps(rn_even, tie_mask, rn_even, one);
        let i32s = _mm512_cvtps_epi32(rounded);
        let u8s = _mm512_cvtusepi32_epi8(i32s);
        unsafe {
            _mm_storeu_si128(d_ptr.add(col) as *mut __m128i, u8s);
        }
        col += 16;
    }

    while col < row_ch {
        let mut acc = 0.0f32;
        for (k, &w) in weights.iter().enumerate() {
            acc += horiz_base[k * row_ch + col] * w;
        }
        drow[col] = acc.round().clamp(0.0, 255.0) as u8;
        col += 1;
    }
}

fn preprocess_deepseek41v(img: &RgbImageU8, hp: &MmprojHyperParams) -> PreprocessedImage {
    let p = hp.patch_size;
    let r = hp.n_merge;
    let orig_w = img.width as usize;
    let orig_h = img.height as usize;
    let (best_w, best_h) = plan_deepseek41v_grid(
        orig_w,
        orig_h,
        p,
        r,
        hp.max_image_tokens,
        hp.image_min_pixels,
    );

    let im_ratio = (orig_w as f64) / (orig_h as f64);
    let dest_ratio = (best_w as f64) / (best_h as f64);
    let mut new_w = best_w;
    let mut new_h = best_h;
    if (im_ratio - dest_ratio).abs() > f64::EPSILON {
        if im_ratio > dest_ratio {
            new_h = (((orig_h as f64) / (orig_w as f64) * (best_w as f64)).round_ties_even()
                as usize)
                .clamp(1, best_h);
        } else {
            new_w = (((orig_w as f64) / (orig_h as f64) * (best_h as f64)).round_ties_even()
                as usize)
                .clamp(1, best_w);
        }
    }

    let resized = resize_rgb_bicubic_pillow(img, new_w, new_h);
    let padded = if new_w == best_w && new_h == best_h {
        resized
    } else {
        let mut canvas = vec![127u8; best_h * best_w * 3];
        let off_x = (((best_w - new_w) as f64) * 0.5).round_ties_even() as usize;
        let off_y = (((best_h - new_h) as f64) * 0.5).round_ties_even() as usize;
        for y in 0..new_h {
            let dst_off = ((off_y + y) * best_w + off_x) * 3;
            let src_off = y * new_w * 3;
            canvas[dst_off..dst_off + new_w * 3]
                .copy_from_slice(&resized[src_off..src_off + new_w * 3]);
        }
        canvas
    };

    let patches_w = best_w / p;
    let patches_h = best_h / p;
    let n_patches = patches_w * patches_h;
    let patch_dim = 3 * p * p;
    let mut patches_f32 = vec![0.0f32; n_patches * patch_dim];
    let mut pos_y = Vec::with_capacity(n_patches);
    let mut pos_x = Vec::with_capacity(n_patches);

    // Precompute exact 3 x 256 L1-resident channel normalization + BF16-RTNE LUT (3 KiB total),
    // eliminating 36M+ per-pixel floating-point ops on 4K images with 0-ULP bit parity.
    let inv255 = 1.0f32 / 255.0f32;
    let lut: [[f32; 256]; 3] = std::array::from_fn(|ic| {
        let mean = hp.image_mean[ic];
        let inv_std = 1.0f32 / hp.image_std[ic];
        std::array::from_fn(|u| bf16::from_f32(((u as f32) * inv255 - mean) * inv_std).to_f32())
    });

    for py in 0..patches_h {
        for px in 0..patches_w {
            let pidx = py * patches_w + px;
            pos_y.push(py as i32);
            pos_x.push(px as i32);
            let dst = &mut patches_f32[pidx * patch_dim..(pidx + 1) * patch_dim];
            let lut_r = &lut[0];
            let lut_g = &lut[1];
            let lut_b = &lut[2];
            let plane = p * p;
            for ky in 0..p {
                let y = py * p + ky;
                let row_off = (y * best_w + px * p) * 3;
                let dst_row = ky * p;
                for kx in 0..p {
                    let s = row_off + kx * 3;
                    dst[dst_row + kx] = lut_r[padded[s] as usize];
                    dst[plane + dst_row + kx] = lut_g[padded[s + 1] as usize];
                    dst[2 * plane + dst_row + kx] = lut_b[padded[s + 2] as usize];
                }
            }
        }
    }

    let llm_w = patches_w.div_ceil(r);
    let llm_h = patches_h.div_ceil(r);
    let n_llm_tokens = llm_h * (llm_w + 1) + 2;
    let span_sha256 = compute_media_span_sha256(hp, best_w, best_h, &img.sha256);

    PreprocessedImage {
        projector_type: MmprojProjectorType::DeepSeek41V,
        resized_width: best_w,
        resized_height: best_h,
        patches_w,
        patches_h,
        llm_w,
        llm_h,
        n_llm_tokens,
        patches_f32,
        pos_y,
        pos_x,
        span_sha256,
    }
}

fn preprocess_qwen3vl(img: &RgbImageU8, hp: &MmprojHyperParams) -> PreprocessedImage {
    let p = hp.patch_size;
    let m = hp.n_merge; // 2
    let factor = p * m;
    let (best_w, best_h) = smart_resize_qwen3vl(
        img.width as usize,
        img.height as usize,
        factor,
        hp.image_min_pixels,
        hp.image_max_pixels,
    );
    let resized = resize_rgb_bicubic_pillow(img, best_w, best_h);

    let patches_w = best_w / p;
    let patches_h = best_h / p;
    let llm_w = patches_w / m;
    let llm_h = patches_h / m;
    let n_patches = patches_w * patches_h;
    let patch_dim = 3 * p * p;

    let mut patches_f32 = vec![0.0f32; n_patches * patch_dim];
    let mut pos_y = Vec::with_capacity(n_patches);
    let mut pos_x = Vec::with_capacity(n_patches);

    // Precompute exact 3 x 256 L1-resident channel normalization LUT (3 KiB total, 0-ULP parity).
    let inv255 = 1.0f32 / 255.0f32;
    let lut: [[f32; 256]; 3] = std::array::from_fn(|ic| {
        let mean = hp.image_mean[ic];
        let inv_std = 1.0f32 / hp.image_std[ic];
        std::array::from_fn(|u| ((u as f32) * inv255 - mean) * inv_std)
    });
    let plane = p * p;
    let mut pidx = 0usize;
    for by in 0..llm_h {
        for bx in 0..llm_w {
            for dy in 0..m {
                for dx in 0..m {
                    let py = by * m + dy;
                    let px = bx * m + dx;
                    pos_y.push(py as i32);
                    pos_x.push(px as i32);
                    let dst = &mut patches_f32[pidx * patch_dim..(pidx + 1) * patch_dim];
                    let lut_r = &lut[0];
                    let lut_g = &lut[1];
                    let lut_b = &lut[2];
                    for ky in 0..p {
                        let y = py * p + ky;
                        let row_off = (y * best_w + px * p) * 3;
                        let dst_row = ky * p;
                        for kx in 0..p {
                            let s = row_off + kx * 3;
                            dst[dst_row + kx] = lut_r[resized[s] as usize];
                            dst[plane + dst_row + kx] = lut_g[resized[s + 1] as usize];
                            dst[2 * plane + dst_row + kx] = lut_b[resized[s + 2] as usize];
                        }
                    }
                    pidx += 1;
                }
            }
        }
    }

    let n_llm_tokens = llm_w * llm_h;
    let span_sha256 = compute_media_span_sha256(hp, best_w, best_h, &img.sha256);

    PreprocessedImage {
        projector_type: MmprojProjectorType::Qwen3VlMerger,
        resized_width: best_w,
        resized_height: best_h,
        patches_w,
        patches_h,
        llm_w,
        llm_h,
        n_llm_tokens,
        patches_f32,
        pos_y,
        pos_x,
        span_sha256,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn scalar_reference_resize(src: &RgbImageU8, dst_w: usize, dst_h: usize) -> Vec<u8> {
        let src_w = src.width as usize;
        let src_h = src.height as usize;
        if src_w == dst_w && src_h == dst_h {
            return src.rgb.clone();
        }
        let bicubic = |x: f64| -> f64 {
            const A: f64 = -0.5;
            let ax = x.abs();
            if ax < 1.0 {
                ((A + 2.0) * ax - (A + 3.0)) * ax * ax + 1.0
            } else if ax < 2.0 {
                (((ax - 5.0) * ax + 8.0) * ax - 4.0) * A
            } else {
                0.0
            }
        };
        let build = |in_sz: usize, out_sz: usize| -> Vec<(usize, Vec<f32>)> {
            let scale = (in_sz as f64) / (out_sz as f64);
            let fs = scale.max(1.0);
            let sup = 2.0 * fs;
            let ksize = (sup.ceil() as usize) * 2 + 1;
            let mut taps = Vec::with_capacity(out_sz);
            for o in 0..out_sz {
                let c = ((o as f64) + 0.5) * scale;
                let xmin = ((c - sup + 0.5).floor().max(0.0)) as usize;
                let xmax = (((c + sup + 0.5).floor() as isize).clamp(0, in_sz as isize) as usize)
                    .min(xmin + ksize);
                let cnt = xmax.saturating_sub(xmin).max(1);
                let mut w = Vec::with_capacity(cnt);
                let mut wsum = 0.0f64;
                for x in xmin..(xmin + cnt).min(in_sz) {
                    let kv = bicubic(((x as f64) - c + 0.5) / fs);
                    w.push(kv);
                    wsum += kv;
                }
                let inv = if wsum != 0.0 { 1.0 / wsum } else { 0.0 };
                taps.push((
                    xmin.min(in_sz - 1),
                    w.into_iter().map(|v| (v * inv) as f32).collect(),
                ));
            }
            taps
        };
        let xt = build(src_w, dst_w);
        let yt = build(src_h, dst_h);
        let mut horiz = vec![0.0f32; src_h * dst_w * 3];
        for y in 0..src_h {
            let srow = &src.rgb[y * src_w * 3..(y + 1) * src_w * 3];
            let drow = &mut horiz[y * dst_w * 3..(y + 1) * dst_w * 3];
            for (ox, (st, ws)) in xt.iter().enumerate() {
                let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
                for (k, &w) in ws.iter().enumerate() {
                    let base = (st + k) * 3;
                    r += (srow[base] as f32) * w;
                    g += (srow[base + 1] as f32) * w;
                    b += (srow[base + 2] as f32) * w;
                }
                drow[ox * 3] = r;
                drow[ox * 3 + 1] = g;
                drow[ox * 3 + 2] = b;
            }
        }
        let mut out = vec![0u8; dst_h * dst_w * 3];
        for (oy, (st, ws)) in yt.iter().enumerate() {
            let drow = &mut out[oy * dst_w * 3..(oy + 1) * dst_w * 3];
            for ox in 0..dst_w {
                let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
                for (k, &w) in ws.iter().enumerate() {
                    let base = ((st + k) * dst_w + ox) * 3;
                    r += horiz[base] * w;
                    g += horiz[base + 1] * w;
                    b += horiz[base + 2] * w;
                }
                drow[ox * 3] = r.round().clamp(0.0, 255.0) as u8;
                drow[ox * 3 + 1] = g.round().clamp(0.0, 255.0) as u8;
                drow[ox * 3 + 2] = b.round().clamp(0.0, 255.0) as u8;
            }
        }
        out
    }

    fn synth_image(w: u32, h: u32) -> RgbImageU8 {
        let n = (w as usize) * (h as usize) * 3;
        let mut rgb = Vec::with_capacity(n);
        let mut state = 0x1234_5678_9ABC_DEF0u64 ^ ((w as u64) << 16) ^ (h as u64);
        for _ in 0..n {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            rgb.push((state >> 56) as u8);
        }
        RgbImageU8::from_rgb(w, h, rgb).unwrap()
    }

    #[test]
    fn avx512_strip_mined_bicubic_matches_scalar_reference_zero_diff_incl_4k() {
        for &(sw, sh, dw, dh) in &[
            (1, 1, 4, 4),
            (3, 17, 11, 5),
            (127, 83, 301, 199),
            (811, 541, 448, 308),
            (3840, 2160, 1568, 896),
        ] {
            let img = synth_image(sw, sh);
            let t0 = Instant::now();
            let fast = resize_rgb_bicubic_pillow(&img, dw, dh);
            let fast_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let t1 = Instant::now();
            let reference = scalar_reference_resize(&img, dw, dh);
            let ref_ms = t1.elapsed().as_secs_f64() * 1000.0;

            assert_eq!(fast.len(), reference.len());
            let mut max_diff = 0u8;
            for (&a, &b) in fast.iter().zip(reference.iter()) {
                max_diff = max_diff.max(a.abs_diff(b));
            }
            assert_eq!(
                max_diff, 0,
                "expected exact 0-diff pixel parity for {sw}x{sh} -> {dw}x{dh}, got max_diff={max_diff}"
            );
            if sw == 3840 {
                println!(
                    "  4K bicubic ({sw}x{sh} -> {dw}x{dh}): scalar={ref_ms:.2} ms -> AVX-512 strip-mined={fast_ms:.2} ms ({:.2}x, max_diff={max_diff})",
                    ref_ms / fast_ms.max(1e-6)
                );
            }
        }
    }
}
