use crate::common::ModelError;
use airig_gguf::{GgufError, GgufFile, MmprojHyperParams, MmprojProjectorType, QuantType, TensorDesc};
use airig_hip::{DeviceBuffer, HipKernels, HipStream, memcpy_d2h_async, memcpy_h2d_async};
use airig_media::{
    RgbImageU8, compute_media_span_sha256, estimate_image_llm_tokens, preprocess_image_for_mmproj,
};
use airig_scheduler::MediaSpanMeta;
use half::{bf16, f16};
use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

const DEFAULT_VISION_LRU_MB: usize = 64;
const ALIGN_BYTES: usize = 256;

/// BF16-compressed projected trunk embeddings for one encoded image/page (`~2.7 MiB`).
#[derive(Clone, Debug)]
pub struct EncodedImageEmbeddings {
    pub span_sha256: [u8; 32],
    pub n_tokens: usize,
    pub n_embd: usize,
    pub llm_h: u32,
    pub llm_w: u32,
    pub embd_bf16: Vec<u16>,
}

impl EncodedImageEmbeddings {
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.embd_bf16.len() * 2
    }
}

/// Resolved visual span attached to a `prompt_tokens` slice for `prefill_session_multimodal`.
#[derive(Clone, Debug)]
pub struct PromptMediaSpan {
    /// Token index offset relative to `prompt_tokens[0]`.
    pub prompt_token_offset: usize,
    pub encoded: Arc<EncodedImageEmbeddings>,
}

impl PromptMediaSpan {
    #[inline]
    pub fn to_session_meta(&self, base_token_offset: usize) -> MediaSpanMeta {
        MediaSpanMeta {
            token_start: base_token_offset + self.prompt_token_offset,
            token_len: self.encoded.n_tokens,
            llm_h: self.encoded.llm_h,
            llm_w: self.encoded.llm_w,
            content_sha256: self.encoded.span_sha256,
        }
    }
}

/// Disjoint borrowed device memory pools from a trunk engine's dormant prefill scratch
/// (`Dsv41Scratch` or `Qwen4Exp` `ScratchBuffers`) so ViT runs with `0 B` permanent VRAM cost.
pub struct VisionScratchPools {
    pub pools: Vec<(*mut u8, usize)>,
}

struct ArenaPool {
    base: *mut u8,
    cap: usize,
    used: usize,
}

struct DeviceSlice {
    ptr: *mut u8,
    _fallback: Option<DeviceBuffer<u8>>,
}

impl DeviceSlice {
    #[inline]
    fn as_u8_ptr(&self) -> *const u8 {
        self.ptr as *const u8
    }

    #[inline]
    fn as_mut_u8_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    fn as_f32_ptr(&self) -> *const f32 {
        self.ptr as *const f32
    }

    #[inline]
    fn as_mut_f32_ptr(&mut self) -> *mut f32 {
        self.ptr as *mut f32
    }

    #[inline]
    fn as_i32_ptr(&self) -> *const i32 {
        self.ptr as *const i32
    }

    #[inline]
    fn as_mut_u16_ptr(&mut self) -> *mut u16 {
        self.ptr as *mut u16
    }
}

struct VisionArena {
    pools: Vec<ArenaPool>,
}

impl VisionArena {
    fn new(src: &VisionScratchPools) -> Self {
        let pools = src
            .pools
            .iter()
            .filter(|&&(p, c)| !p.is_null() && c >= ALIGN_BYTES)
            .map(|&(base, cap)| ArenaPool { base, cap, used: 0 })
            .collect();
        Self { pools }
    }

    fn alloc_bytes(&mut self, byte_len: usize) -> Result<DeviceSlice, ModelError> {
        let aligned = byte_len.max(ALIGN_BYTES).div_ceil(ALIGN_BYTES) * ALIGN_BYTES;
        // Best-fit across borrowed scratch pools to preserve large contiguous pools for weights/FFN.
        let mut best_idx: Option<usize> = None;
        let mut best_rem = usize::MAX;
        for (i, p) in self.pools.iter().enumerate() {
            let rem = p.cap.saturating_sub(p.used);
            if rem >= aligned && rem < best_rem {
                best_rem = rem;
                best_idx = Some(i);
            }
        }
        if let Some(i) = best_idx {
            let p = &mut self.pools[i];
            let ptr = unsafe { p.base.add(p.used) };
            p.used += aligned;
            return Ok(DeviceSlice {
                ptr,
                _fallback: None,
            });
        }
        let mut fb = DeviceBuffer::<u8>::alloc(aligned)?;
        let ptr = fb.as_mut_ptr();
        Ok(DeviceSlice {
            ptr,
            _fallback: Some(fb),
        })
    }

    fn alloc_f32(&mut self, elems: usize) -> Result<DeviceSlice, ModelError> {
        self.alloc_bytes(elems.saturating_mul(4))
    }
}

struct HostVisionEmbeddingLru {
    max_bytes: usize,
    used_bytes: usize,
    entries: VecDeque<Arc<EncodedImageEmbeddings>>,
}

impl HostVisionEmbeddingLru {
    fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            entries: VecDeque::with_capacity(32),
        }
    }

    fn get(&mut self, key: &[u8; 32]) -> Option<Arc<EncodedImageEmbeddings>> {
        if self.max_bytes == 0 {
            return None;
        }
        let pos = self.entries.iter().position(|e| &e.span_sha256 == key)?;
        let found = self.entries.remove(pos)?;
        self.entries.push_back(Arc::clone(&found));
        Some(found)
    }

    fn insert(&mut self, val: Arc<EncodedImageEmbeddings>) {
        let b = val.byte_len();
        if self.max_bytes == 0 || b > self.max_bytes {
            return;
        }
        if let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.span_sha256 == val.span_sha256)
            && let Some(old) = self.entries.remove(pos)
        {
            self.used_bytes = self.used_bytes.saturating_sub(old.byte_len());
        }
        while self.used_bytes + b > self.max_bytes {
            let Some(evicted) = self.entries.pop_front() else {
                self.used_bytes = 0;
                break;
            };
            self.used_bytes = self.used_bytes.saturating_sub(evicted.byte_len());
        }
        self.used_bytes += b;
        self.entries.push_back(val);
    }
}

/// Zero-permanent-VRAM vision tower & projector runner (`deepseek41v` and `qwen3vl_merger`).
/// Streams `mmproj-*.gguf` layers from a read-only `mmap` into dormant prefill scratch VRAM,
/// releasing clean Linux page-cache pages (`MADV_DONTNEED`) after encoding when configured
/// so `DeepSeek-V4.1`'s `37.27 GiB` DDR5 warm MoE pool is never displaced.
pub struct StreamedVisionEncoder {
    gguf: GgufFile,
    pub hp: MmprojHyperParams,
    drop_page_cache_after_encode: bool,
    lru: Mutex<HostVisionEmbeddingLru>,
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
}

impl StreamedVisionEncoder {
    pub fn open(
        path: impl AsRef<Path>,
        expected_projection_dim: usize,
        drop_page_cache_after_encode: bool,
    ) -> Result<Self, ModelError> {
        let gguf = GgufFile::open(path.as_ref())?;
        let hp = MmprojHyperParams::from_gguf(&gguf)?;
        if hp.projection_dim != expected_projection_dim {
            return Err(ModelError::Format(format!(
                "mmproj '{}' projection_dim={} does not match trunk n_embd={}",
                path.as_ref().display(),
                hp.projection_dim,
                expected_projection_dim
            )));
        }
        if drop_page_cache_after_encode {
            gguf.advise_dontneed_all();
        }
        let lru_mb = std::env::var("AIRIG_VISION_LRU_MB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_VISION_LRU_MB);
        Ok(Self {
            gguf,
            hp,
            drop_page_cache_after_encode,
            lru: Mutex::new(HostVisionEmbeddingLru::new(lru_mb * 1024 * 1024)),
            cache_hits: AtomicU64::new(0),
            cache_misses: AtomicU64::new(0),
        })
    }

    #[inline]
    pub fn path(&self) -> &Path {
        self.gguf.path()
    }

    #[inline]
    pub fn cache_stats(&self) -> (u64, u64) {
        (
            self.cache_hits.load(Ordering::Relaxed),
            self.cache_misses.load(Ordering::Relaxed),
        )
    }

    /// Estimate exact LLM token geometry `(llm_w, llm_h, n_llm_tokens)` for `(orig_w, orig_h)` in O(1).
    #[inline]
    pub fn estimate_tokens(&self, orig_w: u32, orig_h: u32) -> (usize, usize, usize) {
        estimate_image_llm_tokens(orig_w, orig_h, &self.hp)
    }

    fn req_tensor(&self, name: &str) -> Result<(&TensorDesc, &[u8]), ModelError> {
        let desc = self
            .gguf
            .tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| ModelError::Gguf(GgufError::MissingTensor(name.to_owned())))?;
        let mmap = self.gguf.mmap_arc();
        let bytes = &mmap[desc.abs_offset..desc.abs_offset + desc.byte_len];
        // Safe borrow tied to `self.gguf`'s immutable `Arc<Mmap>` lifetime.
        let static_slice: &[u8] =
            unsafe { std::slice::from_raw_parts(bytes.as_ptr(), bytes.len()) };
        Ok((desc, static_slice))
    }

    fn opt_tensor(&self, name: &str) -> Option<(&TensorDesc, &[u8])> {
        let desc = self.gguf.tensors.iter().find(|t| t.name == name)?;
        let mmap = self.gguf.mmap_arc();
        let bytes = &mmap[desc.abs_offset..desc.abs_offset + desc.byte_len];
        let static_slice: &[u8] =
            unsafe { std::slice::from_raw_parts(bytes.as_ptr(), bytes.len()) };
        Some((desc, static_slice))
    }

    fn upload_raw(
        &self,
        name: &str,
        dst: &mut DeviceSlice,
        cap_bytes: usize,
        stream: &HipStream,
    ) -> Result<QuantType, ModelError> {
        let (desc, bytes) = self.req_tensor(name)?;
        if bytes.len() > cap_bytes {
            return Err(ModelError::Format(format!(
                "mmproj tensor {name} ({} B) exceeds staging buffer ({cap_bytes} B)",
                bytes.len()
            )));
        }
        unsafe {
            memcpy_h2d_async(dst.as_mut_u8_ptr(), bytes.as_ptr(), bytes.len(), stream)?;
        }
        Ok(desc.quant)
    }

    fn upload_f32_vec(
        &self,
        name: &str,
        dst: &mut DeviceSlice,
        cap_elems: usize,
        stream: &HipStream,
        host_conv_tmp: &mut Vec<f32>,
    ) -> Result<(), ModelError> {
        let (desc, bytes) = self.req_tensor(name)?;
        let elems = desc.ne0() * desc.rows_total();
        if elems > cap_elems {
            return Err(ModelError::Format(format!(
                "mmproj F32 tensor {name} ({elems} elems) exceeds buffer ({cap_elems} elems)"
            )));
        }
        match desc.quant {
            QuantType::F32 => unsafe {
                memcpy_h2d_async(dst.as_mut_u8_ptr(), bytes.as_ptr(), bytes.len(), stream)?;
            },
            QuantType::BF16 => {
                host_conv_tmp.clear();
                host_conv_tmp.reserve(elems);
                for ch in bytes.chunks_exact(2) {
                    host_conv_tmp
                        .push(bf16::from_bits(u16::from_le_bytes([ch[0], ch[1]])).to_f32());
                }
                unsafe {
                    memcpy_h2d_async(
                        dst.as_mut_u8_ptr(),
                        host_conv_tmp.as_ptr() as *const u8,
                        elems * 4,
                        stream,
                    )?;
                }
            }
            QuantType::F16 => {
                host_conv_tmp.clear();
                host_conv_tmp.reserve(elems);
                for ch in bytes.chunks_exact(2) {
                    host_conv_tmp
                        .push(f16::from_bits(u16::from_le_bytes([ch[0], ch[1]])).to_f32());
                }
                unsafe {
                    memcpy_h2d_async(
                        dst.as_mut_u8_ptr(),
                        host_conv_tmp.as_ptr() as *const u8,
                        elems * 4,
                        stream,
                    )?;
                }
            }
            other => {
                return Err(ModelError::Format(format!(
                    "unsupported quant {other:?} for F32 vector/conv tensor {name}"
                )));
            }
        }
        Ok(())
    }

    /// Encode an `RgbImageU8` into `[N_vis, projection_dim]` BF16 trunk embeddings, returning
    /// immediately (`< 1 us`, zero resize/GPU work) on a `HostVisionEmbeddingLru` hit.
    pub fn encode_image(
        &self,
        img: &RgbImageU8,
        scratch: &VisionScratchPools,
        k: &HipKernels,
        stream: &HipStream,
    ) -> Result<Arc<EncodedImageEmbeddings>, ModelError> {
        let (est_llm_w, est_llm_h, _) = self.estimate_tokens(img.width, img.height);
        // Quick O(1) LRU lookup for Qwen3VL (exact resized dims = llm_w * patch * merge);
        // for DeepSeek41V we check after `preprocess_image_for_mmproj` or exact aligned grid.
        if self.hp.projector_type == MmprojProjectorType::Qwen3VlMerger {
            let factor = self.hp.patch_size * self.hp.n_merge;
            let fast_key = compute_media_span_sha256(
                &self.hp,
                est_llm_w * factor,
                est_llm_h * factor,
                &img.sha256,
            );
            if let Ok(mut guard) = self.lru.lock()
                && let Some(hit) = guard.get(&fast_key)
            {
                self.cache_hits.fetch_add(1, Ordering::Relaxed);
                return Ok(hit);
            }
        }

        let prep = preprocess_image_for_mmproj(img, &self.hp);
        if let Ok(mut guard) = self.lru.lock()
            && let Some(hit) = guard.get(&prep.span_sha256)
        {
            self.cache_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(hit);
        }
        self.cache_misses.fetch_add(1, Ordering::Relaxed);

        let mut _vis_span = airig_trace::SpanGuard::enter(
            airig_trace::TraceLane::GpuCompute,
            "mmproj_vit_encode",
            None,
        );
        _vis_span.add_work(0, prep.n_llm_tokens as u32);

        let embd_bf16 = match self.hp.projector_type {
            MmprojProjectorType::DeepSeek41V => self.run_deepseek41v(&prep, scratch, k, stream)?,
            MmprojProjectorType::Qwen3VlMerger => {
                self.run_qwen3vl_merger(&prep, scratch, k, stream)?
            }
        };

        if self.drop_page_cache_after_encode {
            self.gguf.advise_dontneed_all();
        }

        let arc = Arc::new(EncodedImageEmbeddings {
            span_sha256: prep.span_sha256,
            n_tokens: prep.n_llm_tokens,
            n_embd: self.hp.projection_dim,
            llm_h: prep.llm_h as u32,
            llm_w: prep.llm_w as u32,
            embd_bf16,
        });
        if let Ok(mut guard) = self.lru.lock() {
            guard.insert(Arc::clone(&arc));
        }
        Ok(arc)
    }

    fn max_weight_bytes(&self) -> usize {
        self.gguf
            .tensors
            .iter()
            .map(|t| t.byte_len)
            .max()
            .unwrap_or(16 * 1024 * 1024)
            .max(4 * 1024 * 1024)
    }

    fn run_deepseek41v(
        &self,
        prep: &airig_media::PreprocessedImage,
        scratch: &VisionScratchPools,
        k: &HipKernels,
        stream: &HipStream,
    ) -> Result<Vec<u16>, ModelError> {
        let hp = &self.hp;
        let n_p = prep.patches_w * prep.patches_h;
        let n_p_i = n_p as i32;
        let n_p_u = n_p as u32;
        let n_embd = hp.n_embd;
        let n_embd_i = n_embd as i32;
        let n_ff = hp.n_ff;
        let n_ff_i = n_ff as i32;
        let n_head_i = hp.n_head as i32;
        let hd_i = hp.head_dim as i32;
        let patch_dim = 3 * hp.patch_size * hp.patch_size;
        let n_grid = prep.llm_h * prep.llm_w;
        let unfolded_cols = n_embd * hp.n_merge * hp.n_merge;
        let proj_dim = hp.projection_dim;
        let n_out_toks = prep.n_llm_tokens;

        let mut arena = VisionArena::new(scratch);
        let w_cap = self.max_weight_bytes();
        let mut d_w = arena.alloc_bytes(w_cap)?;
        let mut d_bias = arena.alloc_f32(proj_dim.max(3 * n_embd).max(n_ff) + 16)?;
        let mut d_pos_y = arena.alloc_bytes(n_p * 4)?;
        let mut d_pos_x = arena.alloc_bytes(n_p * 4)?;

        let x_cap = (n_p * n_embd).max(n_out_toks * proj_dim);
        let norm_cap = (n_p * n_embd).max(n_grid * proj_dim);
        let tmp0_cap = (n_p * (3 * n_embd).max(n_ff)).max(n_grid * unfolded_cols);
        let tmp1_cap = (n_p * (2 * n_embd).max(n_ff)).max(n_grid * proj_dim);

        let mut d_x = arena.alloc_f32(x_cap)?;
        let mut d_norm = arena.alloc_f32(norm_cap)?;
        let mut d_tmp0 = arena.alloc_f32(tmp0_cap)?;
        let mut d_tmp1 = arena.alloc_f32(tmp1_cap)?;

        let mut h_conv = Vec::new();

        unsafe {
            memcpy_h2d_async(
                d_pos_y.as_mut_u8_ptr(),
                prep.pos_y.as_ptr() as *const u8,
                n_p * 4,
                stream,
            )?;
            memcpy_h2d_async(
                d_pos_x.as_mut_u8_ptr(),
                prep.pos_x.as_ptr() as *const u8,
                n_p * 4,
                stream,
            )?;
            // Upload input patches into `d_tmp0` (`[n_p * patch_dim] <= [n_p * 3 * n_embd]`).
            memcpy_h2d_async(
                d_tmp0.as_mut_u8_ptr(),
                prep.patches_f32.as_ptr() as *const u8,
                prep.patches_f32.len() * 4,
                stream,
            )?;
        }

        // 1. Patch Conv2D (`v.patch_embd.weight` + `v.patch_embd.bias`) -> `d_x [n_p, n_embd]`
        self.upload_f32_vec(
            "v.patch_embd.weight",
            &mut d_w,
            w_cap / 4,
            stream,
            &mut h_conv,
        )?;
        let has_pb = self.opt_tensor("v.patch_embd.bias").is_some();
        if has_pb {
            self.upload_f32_vec("v.patch_embd.bias", &mut d_bias, n_embd, stream, &mut h_conv)?;
        }
        k.vision_patch_linear(
            stream,
            d_w.as_f32_ptr(),
            std::ptr::null(),
            if has_pb {
                d_bias.as_f32_ptr()
            } else {
                std::ptr::null()
            },
            d_tmp0.as_f32_ptr(),
            d_x.as_mut_f32_ptr(),
            n_embd_i,
            patch_dim as i32,
            n_p_i,
        )?;

        let kq_scale = (hp.head_dim as f32).sqrt().recip();

        // 2. 32 ViT blocks (RMSNorm + 2D Vision RoPE + WMMA Full Attn + RMSNorm + SwiGLU)
        for il in 0..hp.n_layer {
            self.upload_f32_vec(
                &format!("v.blk.{il}.ln1.weight"),
                &mut d_bias,
                n_embd,
                stream,
                &mut h_conv,
            )?;
            k.rmsnorm_grouped(
                stream,
                d_x.as_f32_ptr(),
                d_bias.as_f32_ptr(),
                d_norm.as_mut_f32_ptr(),
                n_p_u,
                n_embd_i,
                n_embd_i,
                hp.ln_eps,
            )?;

            let qt_qkv =
                self.upload_raw(&format!("v.blk.{il}.attn_qkv.weight"), &mut d_w, w_cap, stream)?;
            k.gemm_quant(
                stream,
                d_w.as_u8_ptr(),
                d_norm.as_f32_ptr(),
                d_tmp0.as_mut_f32_ptr(),
                (3 * n_embd) as i32,
                n_embd_i,
                qt_qkv,
                n_p_u,
            )?;
            let has_qkv_b = self
                .opt_tensor(&format!("v.blk.{il}.attn_qkv.bias"))
                .is_some();
            if has_qkv_b {
                self.upload_f32_vec(
                    &format!("v.blk.{il}.attn_qkv.bias"),
                    &mut d_bias,
                    3 * n_embd,
                    stream,
                    &mut h_conv,
                )?;
            }

            // `q_split` in `d_norm [n_head, n_p, hd]`, `k_split` & `v_split` in `d_tmp1 [2 * n_head, n_p, hd]`
            let d_q = d_norm.as_mut_f32_ptr();
            let d_k = d_tmp1.as_mut_f32_ptr();
            let d_v = unsafe { d_k.add(n_p * n_embd) };
            k.vision_qkv_split_rope2d(
                stream,
                d_tmp0.as_f32_ptr(),
                if has_qkv_b {
                    d_bias.as_f32_ptr()
                } else {
                    std::ptr::null()
                },
                d_pos_y.as_i32_ptr(),
                d_pos_x.as_i32_ptr(),
                d_q,
                d_k,
                d_v,
                n_p_i,
                n_head_i,
                hd_i,
                hp.rope_theta,
            )?;

            k.vision_full_attn_wmma(
                stream,
                d_q,
                d_k,
                d_v,
                d_tmp0.as_mut_f32_ptr(),
                n_p_i,
                n_head_i,
                hd_i,
                kq_scale,
            )?;

            let qt_o =
                self.upload_raw(&format!("v.blk.{il}.attn_out.weight"), &mut d_w, w_cap, stream)?;
            k.gemm_quant(
                stream,
                d_w.as_u8_ptr(),
                d_tmp0.as_f32_ptr(),
                d_norm.as_mut_f32_ptr(),
                n_embd_i,
                n_embd_i,
                qt_o,
                n_p_u,
            )?;
            if self
                .opt_tensor(&format!("v.blk.{il}.attn_out.bias"))
                .is_some()
            {
                self.upload_f32_vec(
                    &format!("v.blk.{il}.attn_out.bias"),
                    &mut d_bias,
                    n_embd,
                    stream,
                    &mut h_conv,
                )?;
                k.vision_add_bias(
                    stream,
                    d_norm.as_f32_ptr(),
                    d_bias.as_f32_ptr(),
                    d_norm.as_mut_f32_ptr(),
                    n_embd_i,
                    n_p_i,
                )?;
            }
            k.add(
                stream,
                d_x.as_f32_ptr(),
                d_norm.as_f32_ptr(),
                d_x.as_mut_f32_ptr(),
                (n_p * n_embd) as i32,
            )?;

            // FFN: RMSNorm -> SwiGLU (`ffn_gate`, `ffn_up`) -> `ffn_down` -> residual
            self.upload_f32_vec(
                &format!("v.blk.{il}.ln2.weight"),
                &mut d_bias,
                n_embd,
                stream,
                &mut h_conv,
            )?;
            k.rmsnorm_grouped(
                stream,
                d_x.as_f32_ptr(),
                d_bias.as_f32_ptr(),
                d_norm.as_mut_f32_ptr(),
                n_p_u,
                n_embd_i,
                n_embd_i,
                hp.ln_eps,
            )?;

            let qt_gate =
                self.upload_raw(&format!("v.blk.{il}.ffn_gate.weight"), &mut d_w, w_cap, stream)?;
            k.gemm_quant(
                stream,
                d_w.as_u8_ptr(),
                d_norm.as_f32_ptr(),
                d_tmp0.as_mut_f32_ptr(),
                n_ff_i,
                n_embd_i,
                qt_gate,
                n_p_u,
            )?;
            let qt_up =
                self.upload_raw(&format!("v.blk.{il}.ffn_up.weight"), &mut d_w, w_cap, stream)?;
            k.gemm_quant(
                stream,
                d_w.as_u8_ptr(),
                d_norm.as_f32_ptr(),
                d_tmp1.as_mut_f32_ptr(),
                n_ff_i,
                n_embd_i,
                qt_up,
                n_p_u,
            )?;
            k.silu_glu(
                stream,
                d_tmp0.as_f32_ptr(),
                d_tmp1.as_f32_ptr(),
                d_tmp0.as_mut_f32_ptr(),
                (n_p * n_ff) as i32,
            )?;

            let qt_dn =
                self.upload_raw(&format!("v.blk.{il}.ffn_down.weight"), &mut d_w, w_cap, stream)?;
            k.gemm_quant(
                stream,
                d_w.as_u8_ptr(),
                d_tmp0.as_f32_ptr(),
                d_norm.as_mut_f32_ptr(),
                n_embd_i,
                n_ff_i,
                qt_dn,
                n_p_u,
            )?;
            k.add(
                stream,
                d_x.as_f32_ptr(),
                d_norm.as_f32_ptr(),
                d_x.as_mut_f32_ptr(),
                (n_p * n_embd) as i32,
            )?;
        }

        // 3. `v.post_ln` RMSNorm -> `d_norm [n_p, n_embd]`
        self.upload_f32_vec("v.post_ln.weight", &mut d_bias, n_embd, stream, &mut h_conv)?;
        k.rmsnorm_grouped(
            stream,
            d_x.as_f32_ptr(),
            d_bias.as_f32_ptr(),
            d_norm.as_mut_f32_ptr(),
            n_p_u,
            n_embd_i,
            n_embd_i,
            hp.ln_eps,
        )?;

        // 4. `3x3` `F.unfold` patch merge -> `d_tmp0 [n_grid, 9216]`
        k.vision_unfold_pad(
            stream,
            d_norm.as_f32_ptr(),
            d_tmp0.as_mut_f32_ptr(),
            prep.patches_h as i32,
            prep.patches_w as i32,
            prep.llm_h as i32,
            prep.llm_w as i32,
            n_embd_i,
            hp.n_merge as i32,
        )?;

        // 5. Aligner 2-layer ERF-GELU MLP (`mm.1`, `mm.2`) -> `d_tmp1 [n_grid, 5120]`
        let qt_mm1 = self.upload_raw("mm.1.weight", &mut d_w, w_cap, stream)?;
        k.gemm_quant(
            stream,
            d_w.as_u8_ptr(),
            d_tmp0.as_f32_ptr(),
            d_norm.as_mut_f32_ptr(),
            proj_dim as i32,
            unfolded_cols as i32,
            qt_mm1,
            n_grid as u32,
        )?;
        self.upload_f32_vec("mm.1.bias", &mut d_bias, proj_dim, stream, &mut h_conv)?;
        k.vision_add_bias(
            stream,
            d_norm.as_f32_ptr(),
            d_bias.as_f32_ptr(),
            d_norm.as_mut_f32_ptr(),
            proj_dim as i32,
            n_grid as i32,
        )?;
        k.vision_gelu(
            stream,
            d_norm.as_f32_ptr(),
            d_norm.as_mut_f32_ptr(),
            (n_grid * proj_dim) as i32,
            false, // exact ERF GELU (FFN_GELU_ERF)
        )?;

        let qt_mm2 = self.upload_raw("mm.2.weight", &mut d_w, w_cap, stream)?;
        k.gemm_quant(
            stream,
            d_w.as_u8_ptr(),
            d_norm.as_f32_ptr(),
            d_tmp1.as_mut_f32_ptr(),
            proj_dim as i32,
            proj_dim as i32,
            qt_mm2,
            n_grid as u32,
        )?;
        self.upload_f32_vec("mm.2.bias", &mut d_bias, proj_dim, stream, &mut h_conv)?;
        k.vision_add_bias(
            stream,
            d_tmp1.as_f32_ptr(),
            d_bias.as_f32_ptr(),
            d_tmp1.as_mut_f32_ptr(),
            proj_dim as i32,
            n_grid as i32,
        )?;

        // 6. Sentinel framing (`img_start`, `image_newline`, `img_end`) -> `d_x [n_out_toks, 5120]`
        // Stage all 3 `[proj_dim]` sentinel vectors inside `d_w` (`3 * 5120 * 4 = 60 KiB << w_cap`).
        let mut sent_start = DeviceSlice {
            ptr: d_w.as_mut_u8_ptr(),
            _fallback: None,
        };
        let mut sent_nl = DeviceSlice {
            ptr: unsafe { d_w.as_mut_u8_ptr().add(proj_dim * 4) },
            _fallback: None,
        };
        let mut sent_end = DeviceSlice {
            ptr: unsafe { d_w.as_mut_u8_ptr().add(2 * proj_dim * 4) },
            _fallback: None,
        };
        self.upload_f32_vec(
            "v.token_embd.img_start",
            &mut sent_start,
            proj_dim,
            stream,
            &mut h_conv,
        )?;
        self.upload_f32_vec(
            "v.image_newline",
            &mut sent_nl,
            proj_dim,
            stream,
            &mut h_conv,
        )?;
        self.upload_f32_vec(
            "v.token_embd.img_end",
            &mut sent_end,
            proj_dim,
            stream,
            &mut h_conv,
        )?;

        k.vision_dsv41_frame_tokens(
            stream,
            d_tmp1.as_f32_ptr(),
            sent_start.as_f32_ptr(),
            sent_nl.as_f32_ptr(),
            sent_end.as_f32_ptr(),
            d_x.as_mut_f32_ptr(),
            prep.llm_h as i32,
            prep.llm_w as i32,
            proj_dim as i32,
        )?;

        // 7. Convert `[n_out_toks * proj_dim]` F32 -> BF16 into `d_tmp0` and copy D2H.
        let out_elems = n_out_toks * proj_dim;
        k.cvt_f32_to_bf16(stream, d_x.as_f32_ptr(), d_tmp0.as_mut_u16_ptr(), out_elems)?;
        let mut out_bf16 = vec![0u16; out_elems];
        unsafe {
            memcpy_d2h_async(
                out_bf16.as_mut_ptr() as *mut u8,
                d_tmp0.as_u8_ptr(),
                out_elems * 2,
                stream,
            )?;
        }
        stream.synchronize()?;
        Ok(out_bf16)
    }

    fn run_qwen3vl_merger(
        &self,
        prep: &airig_media::PreprocessedImage,
        scratch: &VisionScratchPools,
        k: &HipKernels,
        stream: &HipStream,
    ) -> Result<Vec<u16>, ModelError> {
        let hp = &self.hp;
        let n_p = prep.patches_w * prep.patches_h;
        let n_p_i = n_p as i32;
        let n_p_u = n_p as u32;
        let n_embd = hp.n_embd;
        let n_embd_i = n_embd as i32;
        let n_ff = hp.n_ff;
        let n_ff_i = n_ff as i32;
        let n_head_i = hp.n_head as i32;
        let hd_i = hp.head_dim as i32;
        let patch_dim = 3 * hp.patch_size * hp.patch_size;
        let merge_dim = n_embd * hp.n_merge * hp.n_merge; // 4608
        let proj_dim = hp.projection_dim;
        let n_out_toks = prep.n_llm_tokens; // n_p / 4

        let mut arena = VisionArena::new(scratch);
        let w_cap = self.max_weight_bytes();
        let mut d_w = arena.alloc_bytes(w_cap)?;
        let mut d_bias = arena.alloc_f32(merge_dim.max(n_ff).max(3 * n_embd) + 16)?;
        let mut d_bias2 = arena.alloc_f32(n_embd + 16)?;
        let mut d_pos_y = arena.alloc_bytes(n_p * 4)?;
        let mut d_pos_x = arena.alloc_bytes(n_p * 4)?;

        let x_cap = (n_p * n_embd).max(n_out_toks * proj_dim);
        let norm_cap = (n_p * n_embd).max(n_out_toks * merge_dim);
        let tmp0_cap = (n_p * n_ff.max(3 * n_embd)).max(n_out_toks * merge_dim);
        let tmp1_cap = n_p * (2 * n_embd);

        let mut d_x = arena.alloc_f32(x_cap)?;
        let mut d_norm = arena.alloc_f32(norm_cap)?;
        let mut d_tmp0 = arena.alloc_f32(tmp0_cap)?;
        let mut d_tmp1 = arena.alloc_f32(tmp1_cap)?;

        let mut h_conv = Vec::new();

        unsafe {
            memcpy_h2d_async(
                d_pos_y.as_mut_u8_ptr(),
                prep.pos_y.as_ptr() as *const u8,
                n_p * 4,
                stream,
            )?;
            memcpy_h2d_async(
                d_pos_x.as_mut_u8_ptr(),
                prep.pos_x.as_ptr() as *const u8,
                n_p * 4,
                stream,
            )?;
            memcpy_h2d_async(
                d_tmp0.as_mut_u8_ptr(),
                prep.patches_f32.as_ptr() as *const u8,
                prep.patches_f32.len() * 4,
                stream,
            )?;
        }

        // 1. Dual-frame temporal Conv3D still-image sum `(W0 + W1) * patches + bias` -> `d_x [n_p, n_embd]`
        let p_w_elems = n_embd * patch_dim;
        let mut d_w0 = DeviceSlice {
            ptr: d_w.as_mut_u8_ptr(),
            _fallback: None,
        };
        self.upload_f32_vec(
            "v.patch_embd.weight",
            &mut d_w0,
            p_w_elems,
            stream,
            &mut h_conv,
        )?;
        let w1_ptr = if hp.has_temporal_patch_1 {
            let mut d_w1 = DeviceSlice {
                ptr: unsafe { d_w.as_mut_u8_ptr().add(p_w_elems * 4) },
                _fallback: None,
            };
            self.upload_f32_vec(
                "v.patch_embd.weight.1",
                &mut d_w1,
                p_w_elems,
                stream,
                &mut h_conv,
            )?;
            d_w1.as_f32_ptr()
        } else {
            std::ptr::null()
        };
        let has_pb = self.opt_tensor("v.patch_embd.bias").is_some();
        if has_pb {
            self.upload_f32_vec("v.patch_embd.bias", &mut d_bias, n_embd, stream, &mut h_conv)?;
        }
        k.vision_patch_linear(
            stream,
            d_w0.as_f32_ptr(),
            w1_ptr,
            if has_pb {
                d_bias.as_f32_ptr()
            } else {
                std::ptr::null()
            },
            d_tmp0.as_f32_ptr(),
            d_x.as_mut_f32_ptr(),
            n_embd_i,
            patch_dim as i32,
            n_p_i,
        )?;

        // 2. Bilinear `ALIGN_CORNERS` learned 2D position embedding addition
        if hp.has_position_embd && hp.pos_embd_grid_side > 0 {
            let pe_elems = hp.pos_embd_grid_side * hp.pos_embd_grid_side * n_embd;
            self.upload_f32_vec(
                "v.position_embd.weight",
                &mut d_w,
                pe_elems,
                stream,
                &mut h_conv,
            )?;
            k.vision_qwen3_pos_embd_add(
                stream,
                d_x.as_mut_f32_ptr(),
                d_w.as_f32_ptr(),
                d_pos_y.as_i32_ptr(),
                d_pos_x.as_i32_ptr(),
                prep.patches_h as i32,
                prep.patches_w as i32,
                hp.pos_embd_grid_side as i32,
                n_embd_i,
                n_p_i,
            )?;
        }

        let kq_scale = (hp.head_dim as f32).sqrt().recip();

        // 3. 27 ViT blocks (LayerNorm + 2D Vision RoPE + WMMA Full Attn + LayerNorm + GELU FFN)
        for il in 0..hp.n_layer {
            self.upload_f32_vec(
                &format!("v.blk.{il}.ln1.weight"),
                &mut d_bias,
                n_embd,
                stream,
                &mut h_conv,
            )?;
            self.upload_f32_vec(
                &format!("v.blk.{il}.ln1.bias"),
                &mut d_bias2,
                n_embd,
                stream,
                &mut h_conv,
            )?;
            k.layernorm(
                stream,
                d_x.as_f32_ptr(),
                d_bias.as_f32_ptr(),
                d_bias2.as_f32_ptr(),
                d_norm.as_mut_f32_ptr(),
                n_embd_i,
                n_p_i,
                hp.ln_eps,
            )?;

            let qt_qkv =
                self.upload_raw(&format!("v.blk.{il}.attn_qkv.weight"), &mut d_w, w_cap, stream)?;
            k.gemm_quant(
                stream,
                d_w.as_u8_ptr(),
                d_norm.as_f32_ptr(),
                d_tmp0.as_mut_f32_ptr(),
                (3 * n_embd) as i32,
                n_embd_i,
                qt_qkv,
                n_p_u,
            )?;
            let has_qkv_b = self
                .opt_tensor(&format!("v.blk.{il}.attn_qkv.bias"))
                .is_some();
            if has_qkv_b {
                self.upload_f32_vec(
                    &format!("v.blk.{il}.attn_qkv.bias"),
                    &mut d_bias,
                    3 * n_embd,
                    stream,
                    &mut h_conv,
                )?;
            }

            let d_q = d_norm.as_mut_f32_ptr();
            let d_k = d_tmp1.as_mut_f32_ptr();
            let d_v = unsafe { d_k.add(n_p * n_embd) };
            k.vision_qkv_split_rope2d(
                stream,
                d_tmp0.as_f32_ptr(),
                if has_qkv_b {
                    d_bias.as_f32_ptr()
                } else {
                    std::ptr::null()
                },
                d_pos_y.as_i32_ptr(),
                d_pos_x.as_i32_ptr(),
                d_q,
                d_k,
                d_v,
                n_p_i,
                n_head_i,
                hd_i,
                hp.rope_theta,
            )?;

            k.vision_full_attn_wmma(
                stream,
                d_q,
                d_k,
                d_v,
                d_tmp0.as_mut_f32_ptr(),
                n_p_i,
                n_head_i,
                hd_i,
                kq_scale,
            )?;

            let qt_o =
                self.upload_raw(&format!("v.blk.{il}.attn_out.weight"), &mut d_w, w_cap, stream)?;
            k.gemm_quant(
                stream,
                d_w.as_u8_ptr(),
                d_tmp0.as_f32_ptr(),
                d_norm.as_mut_f32_ptr(),
                n_embd_i,
                n_embd_i,
                qt_o,
                n_p_u,
            )?;
            if self
                .opt_tensor(&format!("v.blk.{il}.attn_out.bias"))
                .is_some()
            {
                self.upload_f32_vec(
                    &format!("v.blk.{il}.attn_out.bias"),
                    &mut d_bias,
                    n_embd,
                    stream,
                    &mut h_conv,
                )?;
                k.vision_add_bias(
                    stream,
                    d_norm.as_f32_ptr(),
                    d_bias.as_f32_ptr(),
                    d_norm.as_mut_f32_ptr(),
                    n_embd_i,
                    n_p_i,
                )?;
            }
            k.add(
                stream,
                d_x.as_f32_ptr(),
                d_norm.as_f32_ptr(),
                d_x.as_mut_f32_ptr(),
                (n_p * n_embd) as i32,
            )?;

            // FFN: LayerNorm -> `ffn_up` + bias + tanh-GELU -> `ffn_down` + bias -> residual
            self.upload_f32_vec(
                &format!("v.blk.{il}.ln2.weight"),
                &mut d_bias,
                n_embd,
                stream,
                &mut h_conv,
            )?;
            self.upload_f32_vec(
                &format!("v.blk.{il}.ln2.bias"),
                &mut d_bias2,
                n_embd,
                stream,
                &mut h_conv,
            )?;
            k.layernorm(
                stream,
                d_x.as_f32_ptr(),
                d_bias.as_f32_ptr(),
                d_bias2.as_f32_ptr(),
                d_norm.as_mut_f32_ptr(),
                n_embd_i,
                n_p_i,
                hp.ln_eps,
            )?;

            let qt_up =
                self.upload_raw(&format!("v.blk.{il}.ffn_up.weight"), &mut d_w, w_cap, stream)?;
            k.gemm_quant(
                stream,
                d_w.as_u8_ptr(),
                d_norm.as_f32_ptr(),
                d_tmp0.as_mut_f32_ptr(),
                n_ff_i,
                n_embd_i,
                qt_up,
                n_p_u,
            )?;
            if self
                .opt_tensor(&format!("v.blk.{il}.ffn_up.bias"))
                .is_some()
            {
                self.upload_f32_vec(
                    &format!("v.blk.{il}.ffn_up.bias"),
                    &mut d_bias,
                    n_ff,
                    stream,
                    &mut h_conv,
                )?;
                k.vision_add_bias(
                    stream,
                    d_tmp0.as_f32_ptr(),
                    d_bias.as_f32_ptr(),
                    d_tmp0.as_mut_f32_ptr(),
                    n_ff_i,
                    n_p_i,
                )?;
            }
            k.vision_gelu(
                stream,
                d_tmp0.as_f32_ptr(),
                d_tmp0.as_mut_f32_ptr(),
                (n_p * n_ff) as i32,
                true, // FFN_GELU (tanh)
            )?;

            let qt_dn =
                self.upload_raw(&format!("v.blk.{il}.ffn_down.weight"), &mut d_w, w_cap, stream)?;
            k.gemm_quant(
                stream,
                d_w.as_u8_ptr(),
                d_tmp0.as_f32_ptr(),
                d_norm.as_mut_f32_ptr(),
                n_embd_i,
                n_ff_i,
                qt_dn,
                n_p_u,
            )?;
            if self
                .opt_tensor(&format!("v.blk.{il}.ffn_down.bias"))
                .is_some()
            {
                self.upload_f32_vec(
                    &format!("v.blk.{il}.ffn_down.bias"),
                    &mut d_bias,
                    n_embd,
                    stream,
                    &mut h_conv,
                )?;
                k.vision_add_bias(
                    stream,
                    d_norm.as_f32_ptr(),
                    d_bias.as_f32_ptr(),
                    d_norm.as_mut_f32_ptr(),
                    n_embd_i,
                    n_p_i,
                )?;
            }
            k.add(
                stream,
                d_x.as_f32_ptr(),
                d_norm.as_f32_ptr(),
                d_x.as_mut_f32_ptr(),
                (n_p * n_embd) as i32,
            )?;
        }

        // 4. `v.post_ln` LayerNorm -> `d_norm [n_p, 1152]` == zero-copy `[n_out_toks, 4608]`
        self.upload_f32_vec("v.post_ln.weight", &mut d_bias, n_embd, stream, &mut h_conv)?;
        self.upload_f32_vec("v.post_ln.bias", &mut d_bias2, n_embd, stream, &mut h_conv)?;
        k.layernorm(
            stream,
            d_x.as_f32_ptr(),
            d_bias.as_f32_ptr(),
            d_bias2.as_f32_ptr(),
            d_norm.as_mut_f32_ptr(),
            n_embd_i,
            n_p_i,
            hp.ln_eps,
        )?;

        // 5. `qwen3vl_merger` 2-layer GELU MLP (`mm.0 [4608 -> 4608]`, `mm.2 [4608 -> proj_dim]`)
        let qt_mm0 = self.upload_raw("mm.0.weight", &mut d_w, w_cap, stream)?;
        k.gemm_quant(
            stream,
            d_w.as_u8_ptr(),
            d_norm.as_f32_ptr(),
            d_tmp0.as_mut_f32_ptr(),
            merge_dim as i32,
            merge_dim as i32,
            qt_mm0,
            n_out_toks as u32,
        )?;
        self.upload_f32_vec("mm.0.bias", &mut d_bias, merge_dim, stream, &mut h_conv)?;
        k.vision_add_bias(
            stream,
            d_tmp0.as_f32_ptr(),
            d_bias.as_f32_ptr(),
            d_tmp0.as_mut_f32_ptr(),
            merge_dim as i32,
            n_out_toks as i32,
        )?;
        k.vision_gelu(
            stream,
            d_tmp0.as_f32_ptr(),
            d_tmp0.as_mut_f32_ptr(),
            (n_out_toks * merge_dim) as i32,
            true,
        )?;

        let qt_mm2 = self.upload_raw("mm.2.weight", &mut d_w, w_cap, stream)?;
        k.gemm_quant(
            stream,
            d_w.as_u8_ptr(),
            d_tmp0.as_f32_ptr(),
            d_x.as_mut_f32_ptr(),
            proj_dim as i32,
            merge_dim as i32,
            qt_mm2,
            n_out_toks as u32,
        )?;
        self.upload_f32_vec("mm.2.bias", &mut d_bias, proj_dim, stream, &mut h_conv)?;
        k.vision_add_bias(
            stream,
            d_x.as_f32_ptr(),
            d_bias.as_f32_ptr(),
            d_x.as_mut_f32_ptr(),
            proj_dim as i32,
            n_out_toks as i32,
        )?;

        let out_elems = n_out_toks * proj_dim;
        k.cvt_f32_to_bf16(stream, d_x.as_f32_ptr(), d_tmp0.as_mut_u16_ptr(), out_elems)?;
        let mut out_bf16 = vec![0u16; out_elems];
        unsafe {
            memcpy_d2h_async(
                out_bf16.as_mut_ptr() as *mut u8,
                d_tmp0.as_u8_ptr(),
                out_elems * 2,
                stream,
            )?;
        }
        stream.synchronize()?;
        Ok(out_bf16)
    }
}

/// Overwrite any rows of `d_dst_f32 [nt, n_embd]` (post-`embed_gather`) that overlap `abs_spans`
/// (`(abs_token_start, &EncodedImageEmbeddings)`), staging BF16 rows through `d_stage_u16`
/// (`>= nt * n_embd` `u16` capacity). Handles spans straddling arbitrary chunk boundaries.
#[allow(clippy::too_many_arguments)]
pub fn overwrite_chunk_media_spans(
    k: &HipKernels,
    stream: &HipStream,
    d_dst_f32: *mut f32,
    d_stage_u16: *mut u16,
    chunk_abs_start: usize,
    nt: usize,
    n_embd: usize,
    abs_spans: &[(usize, &EncodedImageEmbeddings)],
) -> Result<(), ModelError> {
    if nt == 0 || abs_spans.is_empty() {
        return Ok(());
    }
    let chunk_end = chunk_abs_start + nt;
    for &(span_start, enc) in abs_spans {
        let span_end = span_start + enc.n_tokens;
        if span_end <= chunk_abs_start || span_start >= chunk_end {
            continue;
        }
        let ov_start = span_start.max(chunk_abs_start);
        let ov_end = span_end.min(chunk_end);
        let ov_rows = ov_end - ov_start;
        let src_off = (ov_start - span_start) * n_embd;
        let dst_off = (ov_start - chunk_abs_start) * n_embd;
        let elems = ov_rows * n_embd;
        let src_slice = &enc.embd_bf16[src_off..src_off + elems];
        unsafe {
            let stage_ptr = d_stage_u16.add(dst_off);
            memcpy_h2d_async(
                stage_ptr as *mut u8,
                src_slice.as_ptr() as *const u8,
                elems * 2,
                stream,
            )?;
            k.cvt_bf16_to_f32(stream, stage_ptr, d_dst_f32.add(dst_off), elems)?;
        }
    }
    Ok(())
}
