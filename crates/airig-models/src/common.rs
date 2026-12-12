use airig_gguf::{GgufError, QuantType, TensorRef};
use airig_hip::{DeviceBuffer, HipError, HipKernels, HipStream, PinnedHostBuffer};
use airig_scheduler::RadixKvError;
use std::os::unix::fs::FileExt;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ModelError {
    #[error("GGUF error: {0}")]
    Gguf(#[from] GgufError),
    #[error("I/O error during staged tensor read: {0}")]
    Io(#[from] std::io::Error),
    #[error("HIP error: {0}")]
    Hip(#[from] HipError),
    #[error("Scheduler state error: {0}")]
    Scheduler(#[from] RadixKvError),
    #[error("Unexpected format: {0}")]
    Format(String),
    #[error("Empty prompt tokens")]
    EmptyPrompt,
    #[error("Request cancelled")]
    Cancelled,
}

pub(crate) struct GpuTensor {
    pub buf: DeviceBuffer<u8>,
    pub qt: QuantType,
    pub ne0: usize,
    pub ne1: usize,
}

impl GpuTensor {
    pub fn upload_staged(
        tref: &TensorRef<'_>,
        staging: &mut PinnedHostBuffer<u8>,
        stream: &HipStream,
    ) -> Result<Self, ModelError> {
        let total = tref.desc.byte_len;
        let mut buf = DeviceBuffer::<u8>::alloc(total)?;
        let cap = staging.as_slice().len();
        let file = tref.shard.file();
        let base_off = tref.desc.abs_offset;
        let mut off = 0usize;
        while off < total {
            let chunk = (total - off).min(cap);
            file.read_exact_at(&mut staging.as_mut_slice()[..chunk], (base_off + off) as u64)?;
            buf.copy_chunk_from_host(off, &staging.as_slice()[..chunk], stream)?;
            stream.synchronize()?;
            off += chunk;
        }
        tref.advise_dontneed();
        Ok(Self {
            buf,
            qt: tref.desc.quant,
            ne0: tref.desc.ne0(),
            ne1: tref.desc.ne1(),
        })
    }

    /// Upload two matching-quant, matching-`ne0` tensors concatenated along `ne1` into one GPU buffer.
    pub fn upload_concat_staged(
        tref0: &TensorRef<'_>,
        tref1: &TensorRef<'_>,
        staging: &mut PinnedHostBuffer<u8>,
        stream: &HipStream,
    ) -> Result<Self, ModelError> {
        if tref0.desc.quant != tref1.desc.quant || tref0.desc.ne0() != tref1.desc.ne0() {
            return Err(ModelError::Format(format!(
                "Cannot concat incompatible tensors {} ({:?}, {}) and {} ({:?}, {})",
                tref0.desc.name,
                tref0.desc.quant,
                tref0.desc.ne0(),
                tref1.desc.name,
                tref1.desc.quant,
                tref1.desc.ne0()
            )));
        }
        let len0 = tref0.desc.byte_len;
        let len1 = tref1.desc.byte_len;
        let mut buf = DeviceBuffer::<u8>::alloc(len0 + len1)?;
        let cap = staging.as_slice().len();
        for (dst_base, tref) in [(0usize, tref0), (len0, tref1)] {
            let total = tref.desc.byte_len;
            let file = tref.shard.file();
            let base_off = tref.desc.abs_offset;
            let mut off = 0usize;
            while off < total {
                let chunk = (total - off).min(cap);
                file.read_exact_at(&mut staging.as_mut_slice()[..chunk], (base_off + off) as u64)?;
                buf.copy_chunk_from_host(dst_base + off, &staging.as_slice()[..chunk], stream)?;
                stream.synchronize()?;
                off += chunk;
            }
            tref.advise_dontneed();
        }
        Ok(Self {
            buf,
            qt: tref0.desc.quant,
            ne0: tref0.desc.ne0(),
            ne1: tref0.desc.ne1() + tref1.desc.ne1(),
        })
    }

    /// Split a `[ne0, rows0 + rows1]` tensor along `ne1` into two GPU tensors `[ne0, rows0]` and `[ne0, rows1]`.
    pub fn upload_split_rows_staged(
        tref: &TensorRef<'_>,
        rows0: usize,
        rows1: usize,
        staging: &mut PinnedHostBuffer<u8>,
        stream: &HipStream,
    ) -> Result<(Self, Self), ModelError> {
        let ne0 = tref.desc.ne0();
        let ne1 = tref.desc.ne1();
        if ne1 != rows0 + rows1 {
            return Err(ModelError::Format(format!(
                "Cannot split {} rows ({ne1}) into {rows0} + {rows1}",
                tref.desc.name
            )));
        }
        let rb = tref.desc.quant.row_bytes(ne0);
        let len0 = rows0 * rb;
        let len1 = rows1 * rb;
        if len0 + len1 != tref.desc.byte_len {
            return Err(ModelError::Format(format!(
                "Unexpected byte_len {} on {} (expected {})",
                tref.desc.byte_len,
                tref.desc.name,
                len0 + len1
            )));
        }
        let mut buf0 = DeviceBuffer::<u8>::alloc(len0)?;
        let mut buf1 = DeviceBuffer::<u8>::alloc(len1)?;
        let cap = staging.as_slice().len();
        let file = tref.shard.file();
        let base_off = tref.desc.abs_offset;
        for (src_base, total, dst_buf) in [(0usize, len0, &mut buf0), (len0, len1, &mut buf1)] {
            let mut off = 0usize;
            while off < total {
                let chunk = (total - off).min(cap);
                file.read_exact_at(
                    &mut staging.as_mut_slice()[..chunk],
                    (base_off + src_base + off) as u64,
                )?;
                dst_buf.copy_chunk_from_host(off, &staging.as_slice()[..chunk], stream)?;
                stream.synchronize()?;
                off += chunk;
            }
        }
        tref.advise_dontneed();
        Ok((
            Self {
                buf: buf0,
                qt: tref.desc.quant,
                ne0,
                ne1: rows0,
            },
            Self {
                buf: buf1,
                qt: tref.desc.quant,
                ne0,
                ne1: rows1,
            },
        ))
    }

    /// Upload a `[ne0, 2 * half_rows]` tensor with its two row halves swapped (`[rows1 | rows0]`).
    /// Used to normalize `ssm_beta_alpha.weight` (`[beta | alpha]`) into `[alpha | beta]` layout.
    pub fn upload_swapped_halves_staged(
        tref: &TensorRef<'_>,
        half_rows: usize,
        staging: &mut PinnedHostBuffer<u8>,
        stream: &HipStream,
    ) -> Result<Self, ModelError> {
        let ne0 = tref.desc.ne0();
        let ne1 = tref.desc.ne1();
        if ne1 != 2 * half_rows {
            return Err(ModelError::Format(format!(
                "Cannot swap halves on {} with ne1={ne1} (expected {})",
                tref.desc.name,
                2 * half_rows
            )));
        }
        let half_len = half_rows * tref.desc.quant.row_bytes(ne0);
        if 2 * half_len != tref.desc.byte_len {
            return Err(ModelError::Format(format!(
                "Unexpected byte_len {} on {}",
                tref.desc.byte_len, tref.desc.name
            )));
        }
        let mut buf = DeviceBuffer::<u8>::alloc(2 * half_len)?;
        let cap = staging.as_slice().len();
        let file = tref.shard.file();
        let base_off = tref.desc.abs_offset;
        for (src_off, dst_off) in [(half_len, 0usize), (0usize, half_len)] {
            let mut off = 0usize;
            while off < half_len {
                let chunk = (half_len - off).min(cap);
                file.read_exact_at(
                    &mut staging.as_mut_slice()[..chunk],
                    (base_off + src_off + off) as u64,
                )?;
                buf.copy_chunk_from_host(dst_off + off, &staging.as_slice()[..chunk], stream)?;
                stream.synchronize()?;
                off += chunk;
            }
        }
        tref.advise_dontneed();
        Ok(Self {
            buf,
            qt: tref.desc.quant,
            ne0,
            ne1,
        })
    }

    /// Split a `[cols0 + cols1, n_rows]` tensor along `ne0` (block-aligned) into `[cols0, n_rows]` and `[cols1, n_rows]`.
    pub fn upload_split_cols_staged(
        tref: &TensorRef<'_>,
        cols0: usize,
        cols1: usize,
        staging: &mut PinnedHostBuffer<u8>,
        stream: &HipStream,
    ) -> Result<(Self, Self), ModelError> {
        let ne0 = tref.desc.ne0();
        let ne1 = tref.desc.ne1();
        let qt = tref.desc.quant;
        let bs = qt.block_size();
        if ne0 != cols0 + cols1 || cols0 % bs != 0 || cols1 % bs != 0 {
            return Err(ModelError::Format(format!(
                "Cannot split cols on {} ({ne0}) into {cols0} + {cols1} (block_size={bs})",
                tref.desc.name
            )));
        }
        let rb0 = qt.row_bytes(cols0);
        let rb1 = qt.row_bytes(cols1);
        let rb_tot = rb0 + rb1;
        if ne1 * rb_tot != tref.desc.byte_len {
            return Err(ModelError::Format(format!(
                "Unexpected byte_len {} on {}",
                tref.desc.byte_len, tref.desc.name
            )));
        }
        let mut buf0 = DeviceBuffer::<u8>::alloc(ne1 * rb0)?;
        let mut buf1 = DeviceBuffer::<u8>::alloc(ne1 * rb1)?;
        let half_cap = staging.as_slice().len() / 2;
        let batch_rows = (half_cap / rb_tot.max(1)).max(1);
        let mut raw_buf = vec![0u8; batch_rows * rb_tot];
        let file = tref.shard.file();
        let base_off = tref.desc.abs_offset;
        let mut r_done = 0usize;
        while r_done < ne1 {
            let cnt = (ne1 - r_done).min(batch_rows);
            file.read_exact_at(
                &mut raw_buf[..cnt * rb_tot],
                (base_off + r_done * rb_tot) as u64,
            )?;
            {
                let stg = staging.as_mut_slice();
                let (dst0, dst1) = stg.split_at_mut(half_cap);
                for r in 0..cnt {
                    let src_r = &raw_buf[r * rb_tot..(r + 1) * rb_tot];
                    dst0[r * rb0..(r + 1) * rb0].copy_from_slice(&src_r[..rb0]);
                    dst1[r * rb1..(r + 1) * rb1].copy_from_slice(&src_r[rb0..]);
                }
            }
            let stg = staging.as_slice();
            buf0.copy_chunk_from_host(r_done * rb0, &stg[..cnt * rb0], stream)?;
            buf1.copy_chunk_from_host(r_done * rb1, &stg[half_cap..half_cap + cnt * rb1], stream)?;
            stream.synchronize()?;
            r_done += cnt;
        }
        tref.advise_dontneed();
        Ok((
            Self {
                buf: buf0,
                qt,
                ne0: cols0,
                ne1,
            },
            Self {
                buf: buf1,
                qt,
                ne0: cols1,
                ne1,
            },
        ))
    }

    /// Upload an F32 tensor after adding `+1.0f32` to every element (for raw unshifted HuggingFace norms in `mtp-q2_0.gguf`).
    pub fn upload_f32_plus_one(
        tref: &TensorRef<'_>,
        stream: &HipStream,
    ) -> Result<Self, ModelError> {
        if tref.desc.quant != QuantType::F32 {
            return Err(ModelError::Format(format!(
                "Expected F32 for +1 norm shift on {}, got {:?}",
                tref.desc.name, tref.desc.quant
            )));
        }
        let n: usize = tref.desc.dims.iter().map(|&d| d as usize).product();
        let mut raw = vec![0u8; n * 4];
        tref.shard
            .file()
            .read_exact_at(&mut raw, tref.desc.abs_offset as u64)?;
        let mut out_bytes = vec![0u8; n * 4];
        for (i, ch) in raw.chunks_exact(4).enumerate() {
            let v = f32::from_le_bytes(ch.try_into().unwrap()) + 1.0f32;
            out_bytes[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        let buf = DeviceBuffer::from_slice(&out_bytes, stream)?;
        tref.advise_dontneed();
        Ok(Self {
            buf,
            qt: QuantType::F32,
            ne0: tref.desc.ne0(),
            ne1: tref.desc.ne1(),
        })
    }

    pub fn as_f32_ptr(&self) -> *const f32 {
        self.buf.as_ptr() as *const f32
    }

    pub fn as_u16_ptr(&self) -> *const u16 {
        self.buf.as_ptr() as *const u16
    }

    pub fn as_u8_ptr(&self) -> *const u8 {
        self.buf.as_ptr()
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_hc_mix_opt(
    k: &HipKernels,
    stream: &HipStream,
    res_hc: &DeviceBuffer<f32>,
    w_norm: &GpuTensor,
    w_down: &GpuTensor,
    w_up: &GpuTensor,
    w_inject: Option<&GpuTensor>,
    xn: &mut DeviceBuffer<f32>,
    lo: &mut DeviceBuffer<f32>,
    hc_gate: &mut DeviceBuffer<f32>,
    cur: &mut DeviceBuffer<f32>,
    inject: Option<&mut DeviceBuffer<f32>>,
    n_embd: i32,
    hc: i32,
    nt: i32,
    eps: f32,
    skip_rmsnorm: bool,
) -> Result<(), HipError> {
    run_hc_mix_opt_host_cur(
        k,
        stream,
        res_hc,
        w_norm,
        w_down,
        w_up,
        w_inject,
        xn,
        lo,
        hc_gate,
        cur,
        inject,
        n_embd,
        hc,
        nt,
        eps,
        skip_rmsnorm,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_hc_mix_opt_host_cur(
    k: &HipKernels,
    stream: &HipStream,
    res_hc: &DeviceBuffer<f32>,
    w_norm: &GpuTensor,
    w_down: &GpuTensor,
    w_up: &GpuTensor,
    w_inject: Option<&GpuTensor>,
    xn: &mut DeviceBuffer<f32>,
    lo: &mut DeviceBuffer<f32>,
    hc_gate: &mut DeviceBuffer<f32>,
    cur: &mut DeviceBuffer<f32>,
    mut inject: Option<&mut DeviceBuffer<f32>>,
    n_embd: i32,
    hc: i32,
    nt: i32,
    eps: f32,
    skip_rmsnorm: bool,
    host_cur: Option<&mut [f32]>,
) -> Result<(), HipError> {
    let nt_u = nt as u32;
    let hc_lr = w_down.ne1 as i32;
    if !skip_rmsnorm {
        k.rmsnorm_grouped(
            stream,
            res_hc.as_ptr(),
            w_norm.as_f32_ptr(),
            xn.as_mut_ptr(),
            (nt * hc) as u32,
            n_embd,
            hc,
            eps,
        )?;
    }
    let fused_down = nt <= 8
        && w_down.qt == QuantType::BF16
        && (w_down.ne0 % 8 == 0)
        && w_inject.map_or(true, |wi| {
            wi.qt == QuantType::BF16 && wi.ne0 == w_down.ne0 && wi.ne1 as i32 == hc
        });
    if fused_down {
        let (w_inj_ptr, inj_ptr) = match (w_inject, inject.as_deref_mut()) {
            (Some(wi), Some(inj)) => (wi.as_u8_ptr(), inj.as_mut_ptr()),
            _ => (std::ptr::null(), std::ptr::null_mut()),
        };
        k.hc_down_silu_inject_bf16(
            stream,
            w_down.as_u8_ptr(),
            w_inj_ptr,
            xn.as_ptr(),
            lo.as_mut_ptr(),
            inj_ptr,
            hc_lr,
            hc,
            w_down.ne0 as i32,
            1.0 / (hc as f32),
            nt,
        )?;
    } else {
        k.gemm_quant(
            stream,
            w_down.as_u8_ptr(),
            xn.as_ptr(),
            lo.as_mut_ptr(),
            hc_lr,
            w_down.ne0 as i32,
            w_down.qt,
            nt_u,
        )?;
        k.silu_scale_inplace(stream, lo.as_mut_ptr(), 1.0 / (hc as f32), nt * hc_lr)?;
    }

    if hc == 4 && nt <= 16 && w_up.qt == QuantType::BF16 && (hc_lr % 8 == 0) {
        let host_cur_ptr = host_cur.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr());
        k.hc_up_pregated_mt_with_host_cur(
            stream,
            w_up.as_u8_ptr(),
            lo.as_ptr(),
            xn.as_ptr(),
            cur.as_mut_ptr(),
            host_cur_ptr,
            n_embd,
            hc,
            hc_lr,
            w_up.qt,
            nt,
        )?;
    } else if hc == 4 && nt > 16 && w_up.qt == QuantType::BF16 && w_up.ne1 as i32 == hc * n_embd && (hc_lr % 32 == 0) {
        k.hc_up_pregated_wmma_bf16(
            stream,
            w_up.as_u8_ptr(),
            lo.as_ptr(),
            xn.as_ptr(),
            cur.as_mut_ptr(),
            n_embd,
            hc_lr,
            nt,
        )?;
        if let Some(hc_slice) = host_cur {
            let n_elems = (nt as usize) * (n_embd as usize);
            cur.copy_slice_to_host(0, &mut hc_slice[..n_elems], stream)?;
        }
    } else {
        k.gemm_quant(
            stream,
            w_up.as_u8_ptr(),
            lo.as_ptr(),
            hc_gate.as_mut_ptr(),
            w_up.ne1 as i32,
            w_up.ne0 as i32,
            w_up.qt,
            nt_u,
        )?;
        k.hc_pre_gated(
            stream,
            xn.as_ptr(),
            hc_gate.as_ptr(),
            cur.as_mut_ptr(),
            n_embd,
            hc,
            nt,
        )?;
        if let Some(hc_slice) = host_cur {
            let n_elems = (nt as usize) * (n_embd as usize);
            cur.copy_slice_to_host(0, &mut hc_slice[..n_elems], stream)?;
        }
    }

    if !fused_down {
        if let (Some(winj), Some(inj)) = (w_inject, inject) {
            k.gemm_quant(
                stream,
                winj.as_u8_ptr(),
                xn.as_ptr(),
                inj.as_mut_ptr(),
                winj.ne1 as i32,
                winj.ne0 as i32,
                winj.qt,
                nt_u,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_hc_mix(
    k: &HipKernels,
    stream: &HipStream,
    res_hc: &DeviceBuffer<f32>,
    w_norm: &GpuTensor,
    w_down: &GpuTensor,
    w_up: &GpuTensor,
    w_inject: Option<&GpuTensor>,
    xn: &mut DeviceBuffer<f32>,
    lo: &mut DeviceBuffer<f32>,
    hc_gate: &mut DeviceBuffer<f32>,
    cur: &mut DeviceBuffer<f32>,
    inject: Option<&mut DeviceBuffer<f32>>,
    n_embd: i32,
    hc: i32,
    nt: i32,
    eps: f32,
) -> Result<(), HipError> {
    run_hc_mix_opt(
        k, stream, res_hc, w_norm, w_down, w_up, w_inject, xn, lo, hc_gate, cur, inject, n_embd,
        hc, nt, eps, false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_shared_expert(
    k: &HipKernels,
    stream: &HipStream,
    ffn_gate_shexp: &GpuTensor,
    ffn_up_shexp: &GpuTensor,
    ffn_down_shexp: &GpuTensor,
    ffn_gate_inp_shexp: &GpuTensor,
    cur: &DeviceBuffer<f32>,
    shexp_g: *mut f32,
    shexp_u: *mut f32,
    shexp_o: *mut f32,
    shexp_gate: &mut DeviceBuffer<f32>,
    moe_out: &mut DeviceBuffer<f32>,
    n_embd: i32,
    nt: i32,
) -> Result<(), HipError> {
    let nt_u = nt as u32;
    let n_ff = ffn_gate_shexp.ne1 as i32;
    let can_fuse_down = nt <= 8
        && (n_embd % 8 == 0)
        && (n_ff % 128 == 0)
        && matches!(
            ffn_down_shexp.qt,
            QuantType::Q8_0 | QuantType::BF16 | QuantType::Q6_K
        );
    if can_fuse_down {
        k.shexp_gate_up_glu_mt_with_gate(
            stream,
            ffn_gate_shexp.as_u8_ptr(),
            ffn_up_shexp.as_u8_ptr(),
            cur.as_ptr(),
            shexp_g,
            n_ff,
            n_embd,
            ffn_gate_shexp.qt,
            ffn_up_shexp.qt,
            nt,
            ffn_gate_inp_shexp.as_u8_ptr(),
            ffn_gate_inp_shexp.qt,
            shexp_gate.as_mut_ptr(),
        )?;
        return k.shexp_down_sigmoid_acc_mt(
            stream,
            ffn_down_shexp.as_u8_ptr(),
            shexp_g as *const f32,
            shexp_gate.as_ptr(),
            moe_out.as_mut_ptr(),
            n_embd,
            n_ff,
            ffn_down_shexp.qt,
            nt,
        );
    }

    if nt <= 16 && (n_embd % 8 == 0) {
        k.shexp_gate_up_glu_mt(
            stream,
            ffn_gate_shexp.as_u8_ptr(),
            ffn_up_shexp.as_u8_ptr(),
            cur.as_ptr(),
            shexp_g,
            n_ff,
            n_embd,
            ffn_gate_shexp.qt,
            ffn_up_shexp.qt,
            nt,
        )?;
    } else {
        k.gemm_quant(
            stream,
            ffn_gate_shexp.as_u8_ptr(),
            cur.as_ptr(),
            shexp_g,
            n_ff,
            ffn_gate_shexp.ne0 as i32,
            ffn_gate_shexp.qt,
            nt_u,
        )?;
        k.gemm_quant(
            stream,
            ffn_up_shexp.as_u8_ptr(),
            cur.as_ptr(),
            shexp_u,
            ffn_up_shexp.ne1 as i32,
            ffn_up_shexp.ne0 as i32,
            ffn_up_shexp.qt,
            nt_u,
        )?;
        k.silu_glu(
            stream,
            shexp_g as *const f32,
            shexp_u as *const f32,
            shexp_g,
            nt * n_ff,
        )?;
    }
    k.gemm_quant(
        stream,
        ffn_down_shexp.as_u8_ptr(),
        shexp_g as *const f32,
        shexp_o,
        ffn_down_shexp.ne1 as i32,
        ffn_down_shexp.ne0 as i32,
        ffn_down_shexp.qt,
        nt_u,
    )?;
    k.gemm_quant(
        stream,
        ffn_gate_inp_shexp.as_u8_ptr(),
        cur.as_ptr(),
        shexp_gate.as_mut_ptr(),
        1,
        n_embd,
        ffn_gate_inp_shexp.qt,
        nt_u,
    )?;
    k.scale_sigmoid_mul_acc(
        stream,
        shexp_o as *const f32,
        shexp_gate.as_ptr(),
        moe_out.as_mut_ptr(),
        n_embd,
        nt,
    )
}

#[derive(Debug, Clone)]
pub struct ReapLayerProfile {
    pub layer: usize,
    pub n_experts: usize,
    pub expert_bytes: usize,
    pub counts: Vec<u64>,
    pub domain_saliency: Vec<f64>,
    pub think_saliency: Vec<f64>,
}

/// Build a boolean mask over `tokens` marking positions inside `<think>...</think>` reasoning spans.
/// If `force_all_think == true` (for dedicated math/logic/proof reasoning anchor samples), returns `vec![true; tokens.len()]`.
pub fn build_think_token_mask(
    tokenizer: &airig_gguf::BpeTokenizer,
    tokens: &[u32],
    force_all_think: bool,
) -> Vec<bool> {
    let mut mask = vec![false; tokens.len()];
    let mut in_think = false;
    let mut saw_think = false;
    let think_open_id = tokenizer.token_id("<think>");
    let think_close_id = tokenizer.token_id("</think>");

    for (i, &tid) in tokens.iter().enumerate() {
        if Some(tid) == think_open_id {
            in_think = true;
            saw_think = true;
            mask[i] = true;
            continue;
        }
        if Some(tid) == think_close_id {
            mask[i] = true;
            in_think = false;
            continue;
        }
        if let Some(s) = tokenizer.token_str(tid) {
            if s.contains("<think>") {
                in_think = true;
                saw_think = true;
            }
            mask[i] = in_think;
            if s.contains("</think>") {
                in_think = false;
            }
        } else {
            mask[i] = in_think;
        }
    }
    if force_all_think && !saw_think {
        return vec![true; tokens.len()];
    }
    mask
}

pub(crate) struct QsaIndexerWeights {
    pub q_proj: GpuTensor,
    pub k_proj: GpuTensor,
    pub q_norm: GpuTensor,
    pub k_norm: GpuTensor,
}

impl QsaIndexerWeights {
    pub fn byte_len(&self) -> usize {
        self.q_proj.buf.byte_len()
            + self.k_proj.buf.byte_len()
            + self.q_norm.buf.byte_len()
            + self.k_norm.buf.byte_len()
    }
}
