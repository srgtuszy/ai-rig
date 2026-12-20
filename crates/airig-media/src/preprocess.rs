use crate::RgbImageU8;
use airig_gguf::{MmprojHyperParams, MmprojProjectorType};
use half::bf16;
use sha2::{Digest, Sha256};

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

    struct Tap {
        start: usize,
        weights: Vec<f32>,
    }

    let build_taps = |in_sz: usize, out_sz: usize| -> Vec<Tap> {
        let scale = (in_sz as f64) / (out_sz as f64);
        let filter_scale = scale.max(1.0);
        let support = 2.0 * filter_scale;
        let ksize = (support.ceil() as usize) * 2 + 1;
        let mut taps = Vec::with_capacity(out_sz);
        for o in 0..out_sz {
            let center = ((o as f64) + 0.5) * scale;
            let xmin = ((center - support + 0.5).floor().max(0.0)) as usize;
            let xmax = (((center + support + 0.5).floor() as isize)
                .clamp(0, in_sz as isize) as usize)
                .min(xmin + ksize);
            let count = xmax.saturating_sub(xmin).max(1);
            let mut w = Vec::with_capacity(count);
            let mut wsum = 0.0f64;
            for x in xmin..(xmin + count).min(in_sz) {
                let d = ((x as f64) - center + 0.5) / filter_scale;
                let kv = bicubic_kernel(d);
                w.push(kv);
                wsum += kv;
            }
            let inv = if wsum != 0.0 { 1.0 / wsum } else { 0.0 };
            let weights = w.into_iter().map(|v| (v * inv) as f32).collect();
            taps.push(Tap {
                start: xmin.min(in_sz - 1),
                weights,
            });
        }
        taps
    };

    let x_taps = build_taps(src_w, dst_w);
    let y_taps = build_taps(src_h, dst_h);

    // Horizontal pass: [src_h, dst_w, 3]
    let mut horiz = vec![0.0f32; src_h * dst_w * 3];
    for y in 0..src_h {
        let srow = &src.rgb[y * src_w * 3..(y + 1) * src_w * 3];
        let drow = &mut horiz[y * dst_w * 3..(y + 1) * dst_w * 3];
        for (ox, tap) in x_taps.iter().enumerate() {
            let mut r = 0.0f32;
            let mut g = 0.0f32;
            let mut b = 0.0f32;
            for (k, &w) in tap.weights.iter().enumerate() {
                let base = (tap.start + k) * 3;
                r += (srow[base] as f32) * w;
                g += (srow[base + 1] as f32) * w;
                b += (srow[base + 2] as f32) * w;
            }
            drow[ox * 3] = r;
            drow[ox * 3 + 1] = g;
            drow[ox * 3 + 2] = b;
        }
    }

    // Vertical pass: [dst_h, dst_w, 3] -> u8
    let mut out = vec![0u8; dst_h * dst_w * 3];
    for (oy, tap) in y_taps.iter().enumerate() {
        let drow = &mut out[oy * dst_w * 3..(oy + 1) * dst_w * 3];
        for ox in 0..dst_w {
            let mut r = 0.0f32;
            let mut g = 0.0f32;
            let mut b = 0.0f32;
            for (k, &w) in tap.weights.iter().enumerate() {
                let base = ((tap.start + k) * dst_w + ox) * 3;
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

    let inv255 = 1.0f32 / 255.0f32;
    for py in 0..patches_h {
        for px in 0..patches_w {
            let pidx = py * patches_w + px;
            pos_y.push(py as i32);
            pos_x.push(px as i32);
            let dst = &mut patches_f32[pidx * patch_dim..(pidx + 1) * patch_dim];
            for ic in 0..3 {
                let mean = hp.image_mean[ic];
                let inv_std = 1.0f32 / hp.image_std[ic];
                for ky in 0..p {
                    let y = py * p + ky;
                    for kx in 0..p {
                        let x = px * p + kx;
                        let u = padded[(y * best_w + x) * 3 + ic];
                        let norm = ((u as f32) * inv255 - mean) * inv_std;
                        // Reference load_image rounds normalized input to BF16 (RTNE).
                        dst[(ic * p + ky) * p + kx] = bf16::from_f32(norm).to_f32();
                    }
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

    let inv255 = 1.0f32 / 255.0f32;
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
                    for ic in 0..3 {
                        let mean = hp.image_mean[ic];
                        let inv_std = 1.0f32 / hp.image_std[ic];
                        for ky in 0..p {
                            let y = py * p + ky;
                            for kx in 0..p {
                                let x = px * p + kx;
                                let u = resized[(y * best_w + x) * 3 + ic];
                                dst[(ic * p + ky) * p + kx] =
                                    ((u as f32) * inv255 - mean) * inv_std;
                            }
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
