use crate::common::{
    GpuTensor, HybridTensor, ModelError, QsaIndexerWeights, ScreenedLmHead, run_hc_mix,
    run_hc_mix_opt, run_shared_expert,
};
use crate::qwen4exp::{SamplingParams, next_u01};
use crate::spec_verify::{COUPLED_TOPK_MAX, TopKDist, should_continue_adaptive_draft};
use crate::vision::{EncodedImageEmbeddings, overwrite_chunk_media_spans};
use airig_gguf::{GgufModelSet, Qwen4ExpHyperParams};
use airig_grammar::{CompiledGrammar, VocabBytes};
use airig_hip::{DeviceBuffer, HipEvent, HipKernels, HipStream, PinnedHostBuffer};
use airig_scheduler::{MediaSpanMeta, SwarmStatePool, compute_qwen_mrope_positions};
use std::path::Path;

/// Result of speculative MTP drafting: proposed token chain plus optional coupled top-K draft
/// distributions `Q_0..Q_{k-1}` when `temperature > 0.0` (used for exact Traversal Verification).
pub struct MtpDraftResult {
    pub tokens: Vec<u32>,
    pub dists: Option<Vec<TopKDist>>,
}

pub(crate) struct MtpKvWorkBufs<'a> {
    pub max_t: usize,
    pub h_in_and_res_hc: &'a mut DeviceBuffer<f32>,
    pub tok_emb: &'a mut DeviceBuffer<f32>,
    pub cur_and_enorm: &'a mut DeviceBuffer<f32>,
    pub fc_e_and_kv: &'a mut DeviceBuffer<f32>,
    pub xn_and_hnorm: &'a mut DeviceBuffer<f32>,
    pub hc_gate: &'a mut DeviceBuffer<f32>,
    pub lo: &'a mut DeviceBuffer<f32>,
    pub inject: &'a mut DeviceBuffer<f32>,
    pub qsa_kraw: &'a mut DeviceBuffer<f32>,
    pub d_meta: &'a mut DeviceBuffer<i32>,
    pub h_meta: &'a mut PinnedHostBuffer<i32>,
    pub meta_cursor: &'a mut usize,
}

pub(crate) fn reserve_meta_offset(
    meta_cursor: &mut usize,
    cap: usize,
    needed: usize,
    stream: &HipStream,
) -> Result<usize, ModelError> {
    assert!(needed <= cap, "meta slice ({needed}) exceeds capacity ({cap})");
    if *meta_cursor + needed > cap {
        stream.synchronize()?;
        *meta_cursor = 0;
    }
    let off = *meta_cursor;
    *meta_cursor += needed;
    Ok(off)
}

pub(crate) fn assert_valid_kv_meta(
    pids: &[i32],
    poffs: &[i32],
    block_tbl: &[i32],
    num_pages: usize,
    page_size: usize,
) {
    assert_eq!(pids.len(), poffs.len(), "pids/poffs length mismatch");
    for &p in pids {
        assert!(
            p >= 0 && (p as usize) < num_pages,
            "invalid KV page_id {p} (num_pages={num_pages})"
        );
    }
    for &o in poffs {
        assert!(
            o >= 0 && (o as usize) < page_size,
            "invalid KV page_off {o} (page_size={page_size})"
        );
    }
    for &p in block_tbl {
        assert!(
            p >= 0 && (p as usize) < num_pages,
            "invalid block_table page_id {p} (num_pages={num_pages})"
        );
    }
}

struct MtpScratch {
    tok_emb: DeviceBuffer<f32>,
    res_hc: DeviceBuffer<f32>,
    xn: DeviceBuffer<f32>,
    lo: DeviceBuffer<f32>,
    hc_gate: DeviceBuffer<f32>,
    cur: DeviceBuffer<f32>,
    inject: DeviceBuffer<f32>,
    q_full: DeviceBuffer<f32>,
    q_tmp: DeviceBuffer<f32>,
    z_gate: DeviceBuffer<f32>,
    attn_out: DeviceBuffer<f32>,
    qsa_kraw: DeviceBuffer<f32>,
    qsa_tentative_tail: DeviceBuffer<f32>,
    qsa_iq: DeviceBuffer<f32>,
    qsa_score_stride: usize,
    qsa_scores: DeviceBuffer<f32>,
    qsa_max_sel: usize,
    qsa_sel_idx: DeviceBuffer<i32>,
    qsa_sel_cnt: DeviceBuffer<i32>,
    router_logits: DeviceBuffer<f32>,
    top_idx: DeviceBuffer<i32>,
    top_wts: DeviceBuffer<f32>,
    act_slots: DeviceBuffer<i32>,
    bkt_offs: DeviceBuffer<i32>,
    bkt_assigns: DeviceBuffer<i32>,
    d_n_act: DeviceBuffer<i32>,
    d_miss: DeviceBuffer<i32>,
    moe_out_tmp: DeviceBuffer<f32>,
    moe_out: DeviceBuffer<f32>,
    shexp_gate: DeviceBuffer<f32>,
    d_meta: DeviceBuffer<i32>,
    h_meta: PinnedHostBuffer<i32>,
    meta_cursor: usize,
    d_draft_out: DeviceBuffer<u32>,
    h_draft_out: PinnedHostBuffer<u32>,
    d_draft_tok: DeviceBuffer<i32>,
    d_draft_topk_ids: DeviceBuffer<i32>,
    d_draft_topk_vals: DeviceBuffer<f32>,
    h_draft_topk_ids: PinnedHostBuffer<i32>,
    h_draft_topk_vals: PinnedHostBuffer<f32>,
    draft_ev: Vec<HipEvent>,
}

impl MtpScratch {
    fn alloc(
        hp: &Qwen4ExpHyperParams,
        mtp_expert_count: usize,
        max_t: usize,
        max_kv_pages: usize,
        has_qsa: bool,
    ) -> Result<(Self, usize), ModelError> {
        let dec_t = max_t.min(8);
        let hc_dim = hp.hc_count * hp.n_embd;
        let q_full_dim = hp.n_head * hp.key_length * 2;
        let q_dim = hp.n_head * hp.key_length;
        let kv_dim = hp.n_head_kv * hp.key_length;
        let meta_cap = 8 * 512 + 8 * max_kv_pages.max(64);
        let fce_kv_cols = hp.n_embd.max(2 * kv_dim);
        let idx_dim = hp.indexer_head_size.max(128);
        let n_idx_h = hp.indexer_n_head.max(4);
        let qsa_score_stride = if has_qsa {
            (max_kv_pages * 4).max(512)
        } else {
            0
        };
        let qsa_max_sel = if has_qsa {
            (hp.indexer_top_k + 3).max(2051)
        } else {
            0
        };

        let s = Self {
            tok_emb: DeviceBuffer::alloc(max_t * hp.n_embd)?,
            res_hc: DeviceBuffer::alloc(max_t * hc_dim)?,
            xn: DeviceBuffer::alloc(max_t * hc_dim.max(2 * hp.n_ff_shexp))?,
            lo: DeviceBuffer::alloc(max_t * hp.hc_low_rank.max(1))?,
            hc_gate: DeviceBuffer::alloc(max_t * hc_dim.max(hp.n_embd))?,
            cur: DeviceBuffer::alloc(max_t * hp.n_embd)?,
            inject: DeviceBuffer::alloc(max_t * hp.hc_count)?,
            q_full: DeviceBuffer::alloc(dec_t * q_full_dim.max(hp.expert_used_count * hp.n_ff_exp))?,
            q_tmp: DeviceBuffer::alloc(dec_t * q_dim)?,
            z_gate: DeviceBuffer::alloc(dec_t * q_dim)?,
            attn_out: DeviceBuffer::alloc(dec_t * q_dim)?,
            qsa_kraw: DeviceBuffer::alloc_or_empty(if has_qsa { max_t * idx_dim } else { 0 })?,
            qsa_tentative_tail: DeviceBuffer::alloc_or_empty(if has_qsa { 3 * idx_dim } else { 0 })?,
            qsa_iq: DeviceBuffer::alloc_or_empty(if has_qsa { dec_t * n_idx_h * idx_dim } else { 0 })?,
            qsa_score_stride,
            qsa_scores: DeviceBuffer::alloc_or_empty(dec_t * qsa_score_stride)?,
            qsa_max_sel,
            qsa_sel_idx: DeviceBuffer::alloc_or_empty(dec_t * qsa_max_sel)?,
            qsa_sel_cnt: DeviceBuffer::alloc_or_empty(if has_qsa { dec_t } else { 0 })?,
            router_logits: DeviceBuffer::alloc(dec_t * mtp_expert_count)?,
            top_idx: DeviceBuffer::alloc(dec_t * hp.expert_used_count)?,
            top_wts: DeviceBuffer::alloc(dec_t * hp.expert_used_count)?,
            act_slots: DeviceBuffer::alloc(mtp_expert_count)?,
            bkt_offs: DeviceBuffer::alloc(mtp_expert_count + 1)?,
            bkt_assigns: DeviceBuffer::alloc(dec_t * hp.expert_used_count)?,
            d_n_act: DeviceBuffer::alloc(1)?,
            d_miss: DeviceBuffer::alloc(1)?,
            moe_out_tmp: DeviceBuffer::alloc(dec_t * hp.expert_used_count * hp.n_embd)?,
            moe_out: DeviceBuffer::alloc(max_t * fce_kv_cols)?,
            shexp_gate: DeviceBuffer::alloc(dec_t)?,
            d_meta: DeviceBuffer::alloc(meta_cap)?,
            h_meta: PinnedHostBuffer::alloc(meta_cap)?,
            meta_cursor: 0,
            d_draft_out: DeviceBuffer::alloc(2 * dec_t)?,
            h_draft_out: PinnedHostBuffer::alloc(2 * dec_t)?,
            d_draft_tok: DeviceBuffer::alloc(dec_t)?,
            d_draft_topk_ids: DeviceBuffer::alloc(COUPLED_TOPK_MAX)?,
            d_draft_topk_vals: DeviceBuffer::alloc(COUPLED_TOPK_MAX)?,
            h_draft_topk_ids: PinnedHostBuffer::alloc(COUPLED_TOPK_MAX)?,
            h_draft_topk_vals: PinnedHostBuffer::alloc(COUPLED_TOPK_MAX)?,
            draft_ev: (0..dec_t)
                .map(|_| HipEvent::new_disable_timing())
                .collect::<Result<Vec<_>, _>>()?,
        };
        let bytes = s.tok_emb.byte_len()
            + s.res_hc.byte_len()
            + s.xn.byte_len()
            + s.lo.byte_len()
            + s.hc_gate.byte_len()
            + s.cur.byte_len()
            + s.inject.byte_len()
            + s.q_full.byte_len()
            + s.q_tmp.byte_len()
            + s.z_gate.byte_len()
            + s.attn_out.byte_len()
            + s.router_logits.byte_len()
            + s.top_idx.byte_len()
            + s.top_wts.byte_len()
            + s.moe_out_tmp.byte_len()
            + s.moe_out.byte_len()
            + s.qsa_kraw.byte_len()
            + s.qsa_tentative_tail.byte_len()
            + s.qsa_iq.byte_len()
            + s.qsa_scores.byte_len()
            + s.qsa_sel_idx.byte_len()
            + s.qsa_sel_cnt.byte_len()
            + s.d_meta.byte_len();
        Ok((s, bytes))
    }
}

enum MtpKvProj {
    Concat(GpuTensor),
    Separate { k: GpuTensor, v: GpuTensor },
}

impl MtpKvProj {
    fn byte_len(&self) -> usize {
        match self {
            Self::Concat(t) => t.buf.byte_len(),
            Self::Separate { k, v } => k.buf.byte_len() + v.buf.byte_len(),
        }
    }
}

struct MtpKvWeights {
    hp_eps: f32,
    n_embd: usize,
    hc: usize,
    nh: usize,
    nh_kv: usize,
    hd: usize,
    rope_dim: usize,
    rope_sections: [usize; 3],
    rope_freq_base: f32,
    hnorm_full_width: bool,
    pre_fc_norm_embd: GpuTensor,
    pre_fc_norm_hidden: GpuTensor,
    fc_embedding: GpuTensor,
    fc_hidden: GpuTensor,
    hc_attn_norm: GpuTensor,
    hc_attn_down: GpuTensor,
    hc_attn_up: GpuTensor,
    hc_attn_inject: GpuTensor,
    q_proj: GpuTensor,
    kv_proj: MtpKvProj,
    q_norm: GpuTensor,
    k_norm: GpuTensor,
    qsa: Option<QsaIndexerWeights>,
    indexer_n_head: usize,
    indexer_top_k_pools: usize,
}

impl MtpKvWeights {
    #[allow(clippy::too_many_arguments)]
    fn forward_kv_stage(
        &self,
        work: &mut MtpKvWorkBufs<'_>,
        tokens: &[u32],
        d_tok_override: Option<*const i32>,
        positions: &[i32],
        pids: &[i32],
        poffs: &[i32],
        block_tbl: &[i32],
        start_pos: usize,
        qsa_tail_ptr: *mut f32,
        target_tok_embd: &HybridTensor,
        state_pool: &mut SwarmStatePool,
        k: &HipKernels,
        stream: &HipStream,
        q_full_ctx: Option<(&mut DeviceBuffer<f32>, &mut DeviceBuffer<f32>, &mut DeviceBuffer<f32>)>,
        media_spans: &[MediaSpanMeta],
        active_prefill_spans: &[(usize, &EncodedImageEmbeddings)],
    ) -> Result<(*const i32, *const i32), ModelError> {
        let nt = tokens.len();
        assert!(nt > 0 && nt <= work.max_t);
        let kv_only = q_full_ctx.is_none();
        assert_valid_kv_meta(
            pids,
            poffs,
            if kv_only { &[] } else { block_tbl },
            state_pool.num_pages,
            state_pool.page_size,
        );

        let (mrope_is_3d, mrope_pos_opt) = if media_spans.is_empty() {
            (false, None)
        } else {
            let (is_3d, v) = compute_qwen_mrope_positions(start_pos, nt, media_spans);
            (is_3d, Some(v))
        };
        let extra_mrope = mrope_pos_opt.as_ref().map_or(0, Vec::len);

        let np = block_tbl.len();
        let tbl_end = if kv_only { 4 * nt } else { 4 * nt + np };
        let meta_total = tbl_end + extra_mrope;
        let meta_cap = work.h_meta.as_slice().len();
        let meta_off = reserve_meta_offset(work.meta_cursor, meta_cap, meta_total, stream)?;
        {
            let hm = &mut work.h_meta.as_mut_slice()[meta_off..meta_off + meta_total];
            for (i, &t) in tokens.iter().enumerate() {
                hm[i] = t as i32;
            }
            hm[nt..2 * nt].copy_from_slice(positions);
            hm[2 * nt..3 * nt].copy_from_slice(pids);
            hm[3 * nt..4 * nt].copy_from_slice(poffs);
            if !kv_only {
                hm[4 * nt..tbl_end].copy_from_slice(block_tbl);
            }
            if let Some(ref mp) = mrope_pos_opt {
                hm[tbl_end..meta_total].copy_from_slice(mp);
            }
        }
        work.d_meta.copy_chunk_from_host(
            meta_off,
            &work.h_meta.as_slice()[meta_off..meta_off + meta_total],
            stream,
        )?;
        let d_tok = unsafe { work.d_meta.as_ptr().add(meta_off) };
        let d_pos = unsafe { d_tok.add(nt) };
        let d_pids = unsafe { d_tok.add(2 * nt) };
        let d_poffs = unsafe { d_tok.add(3 * nt) };
        let d_tbl = unsafe { d_tok.add(4 * nt) };
        let d_mrope_pos = if extra_mrope > 0 {
            unsafe { d_tok.add(tbl_end) }
        } else {
            d_pos
        };
        let qsa_slice = [(0usize, nt, start_pos, qsa_tail_ptr)];
        let qsa_arg = (!qsa_tail_ptr.is_null()).then_some(qsa_slice.as_slice());
        let media_overwrites =
            (!active_prefill_spans.is_empty()).then_some((start_pos, active_prefill_spans));
        let d_tok_use = d_tok_override.unwrap_or(d_tok);
        self.forward_kv_stage_with_ptrs(
            work,
            nt,
            d_tok_use,
            d_mrope_pos,
            mrope_is_3d,
            d_pids,
            d_poffs,
            qsa_arg,
            media_overwrites,
            target_tok_embd,
            state_pool,
            k,
            stream,
            q_full_ctx,
        )?;
        Ok((d_pos, d_tbl))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_kv_stage_with_ptrs(
        &self,
        work: &mut MtpKvWorkBufs<'_>,
        nt: usize,
        d_tok: *const i32,
        d_mrope_pos: *const i32,
        mrope_is_3d: bool,
        d_pids: *const i32,
        d_poffs: *const i32,
        qsa_tails: Option<&[(usize, usize, usize, *mut f32)]>,
        media_overwrites: Option<(usize, &[(usize, &EncodedImageEmbeddings)])>,
        target_tok_embd: &HybridTensor,
        state_pool: &mut SwarmStatePool,
        k: &HipKernels,
        stream: &HipStream,
        mut q_full_ctx: Option<(&mut DeviceBuffer<f32>, &mut DeviceBuffer<f32>, &mut DeviceBuffer<f32>)>,
    ) -> Result<(), ModelError> {
        let nt_u = nt as u32;
        let nt_i = nt as i32;
        let n_embd_i = self.n_embd as i32;
        let hc_i = self.hc as i32;

        // 1. Pre-FC norm + projection merge: `fc_embedding(norm(e)) + fc_hidden(norm(h_s))`
        k.embed_gather(
            stream,
            target_tok_embd.as_u8_ptr(),
            d_tok,
            work.tok_emb.as_mut_ptr(),
            n_embd_i,
            target_tok_embd.qt,
            nt_i,
        )?;
        if let Some((abs_start, spans)) = media_overwrites {
            overwrite_chunk_media_spans(
                k,
                stream,
                work.tok_emb.as_mut_ptr(),
                work.xn_and_hnorm.as_mut_ptr() as *mut u16,
                abs_start,
                nt,
                self.n_embd,
                spans,
            )?;
        }
        k.rmsnorm_grouped(
            stream,
            work.tok_emb.as_ptr(),
            self.pre_fc_norm_embd.as_f32_ptr(),
            work.cur_and_enorm.as_mut_ptr(),
            nt_u,
            n_embd_i,
            1,
            self.hp_eps,
        )?;
        k.gemm_quant(
            stream,
            self.fc_embedding.as_u8_ptr(),
            work.cur_and_enorm.as_ptr(),
            work.fc_e_and_kv.as_mut_ptr(),
            self.fc_embedding.ne1 as i32,
            self.fc_embedding.ne0 as i32,
            self.fc_embedding.qt,
            nt_u,
        )?;

        if self.hnorm_full_width {
            k.rmsnorm_grouped(
                stream,
                work.h_in_and_res_hc.as_ptr(),
                self.pre_fc_norm_hidden.as_f32_ptr(),
                work.xn_and_hnorm.as_mut_ptr(),
                nt_u,
                n_embd_i * hc_i,
                1,
                self.hp_eps,
            )?;
        } else {
            k.rmsnorm_grouped(
                stream,
                work.h_in_and_res_hc.as_ptr(),
                self.pre_fc_norm_hidden.as_f32_ptr(),
                work.xn_and_hnorm.as_mut_ptr(),
                (nt * self.hc) as u32,
                n_embd_i,
                hc_i,
                self.hp_eps,
            )?;
        }
        k.gemm_quant(
            stream,
            self.fc_hidden.as_u8_ptr(),
            work.xn_and_hnorm.as_ptr(),
            work.hc_gate.as_mut_ptr(),
            self.fc_hidden.ne1 as i32,
            self.fc_hidden.ne0 as i32,
            self.fc_hidden.qt,
            (nt * self.hc) as u32,
        )?;
        k.add_broadcast_hc(
            stream,
            work.fc_e_and_kv.as_ptr(),
            work.hc_gate.as_ptr(),
            work.h_in_and_res_hc.as_mut_ptr(),
            n_embd_i,
            hc_i,
            nt_i,
        )?;

        // 2. Pre-Attention mHC mix + K/V projection (writing into dedicated `state_pool.mtp_kv_layer`)
        run_hc_mix(
            k,
            stream,
            work.h_in_and_res_hc,
            &self.hc_attn_norm,
            &self.hc_attn_down,
            &self.hc_attn_up,
            Some(&self.hc_attn_inject),
            work.xn_and_hnorm,
            work.lo,
            work.hc_gate,
            work.cur_and_enorm,
            Some(work.inject),
            n_embd_i,
            hc_i,
            nt_i,
            self.hp_eps,
        )?;

        if let Some((ref mut q_full, _, _)) = q_full_ctx {
            k.gemm_quant(
                stream,
                self.q_proj.as_u8_ptr(),
                work.cur_and_enorm.as_ptr(),
                q_full.as_mut_ptr(),
                self.q_proj.ne1 as i32,
                self.q_proj.ne0 as i32,
                self.q_proj.qt,
                nt_u,
            )?;
        }
        let kv_s = self.nh_kv * self.hd;
        let kv_dim_i = kv_s as i32;
        let (k_ptr, v_ptr, kv_stride) = match &self.kv_proj {
            MtpKvProj::Concat(kv_w) => {
                k.gemm_quant(
                    stream,
                    kv_w.as_u8_ptr(),
                    work.cur_and_enorm.as_ptr(),
                    work.fc_e_and_kv.as_mut_ptr(),
                    kv_w.ne1 as i32,
                    kv_w.ne0 as i32,
                    kv_w.qt,
                    nt_u,
                )?;
                let kp = work.fc_e_and_kv.as_ptr();
                (kp, unsafe { kp.add(kv_s) }, kv_dim_i * 2)
            }
            MtpKvProj::Separate { k: k_w, v: v_w } => {
                let kp = work.fc_e_and_kv.as_mut_ptr();
                let vp = unsafe { kp.add(nt * kv_s) };
                k.gemm_quant(
                    stream,
                    k_w.as_u8_ptr(),
                    work.cur_and_enorm.as_ptr(),
                    kp,
                    k_w.ne1 as i32,
                    k_w.ne0 as i32,
                    k_w.qt,
                    nt_u,
                )?;
                k.gemm_quant(
                    stream,
                    v_w.as_u8_ptr(),
                    work.cur_and_enorm.as_ptr(),
                    vp,
                    v_w.ne1 as i32,
                    v_w.ne0 as i32,
                    v_w.qt,
                    nt_u,
                )?;
                (kp as *const f32, vp as *const f32, kv_dim_i)
            }
        };
        let mtp_kv = &mut state_pool.mtp_kv_layer;
        let (nh_launch, qf_ptr, qt_ptr, zg_ptr) = match q_full_ctx {
            Some((q_full, q_tmp, z_gate)) => (
                self.nh as i32,
                q_full.as_ptr(),
                q_tmp.as_mut_ptr(),
                z_gate.as_mut_ptr(),
            ),
            None => (0i32, std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut()),
        };
        if mrope_is_3d {
            k.qkv_prep_mrope3d_kv_fp8_strided(
                stream,
                qf_ptr,
                k_ptr,
                v_ptr,
                self.q_norm.as_f32_ptr(),
                self.k_norm.as_f32_ptr(),
                d_mrope_pos,
                d_pids,
                d_poffs,
                qt_ptr,
                zg_ptr,
                mtp_kv.k_pages.as_mut_ptr(),
                mtp_kv.v_pages.as_mut_ptr(),
                mtp_kv.k_scales.as_mut_ptr(),
                mtp_kv.v_scales.as_mut_ptr(),
                nh_launch,
                self.nh_kv as i32,
                self.hd as i32,
                self.rope_dim as i32,
                self.rope_sections,
                state_pool.page_size as i32,
                self.rope_freq_base,
                self.hp_eps,
                nt_i,
                kv_stride,
                state_pool.num_pages as i32,
            )?;
        } else {
            k.qkv_prep_rope_kv_fp8_strided(
                stream,
                qf_ptr,
                k_ptr,
                v_ptr,
                self.q_norm.as_f32_ptr(),
                self.k_norm.as_f32_ptr(),
                d_mrope_pos,
                d_pids,
                d_poffs,
                qt_ptr,
                zg_ptr,
                mtp_kv.k_pages.as_mut_ptr(),
                mtp_kv.v_pages.as_mut_ptr(),
                mtp_kv.k_scales.as_mut_ptr(),
                mtp_kv.v_scales.as_mut_ptr(),
                nh_launch,
                self.nh_kv as i32,
                self.hd as i32,
                self.rope_dim as i32,
                state_pool.page_size as i32,
                self.rope_freq_base,
                self.hp_eps,
                nt_i,
                kv_stride,
                state_pool.num_pages as i32,
            )?;
        }
        let num_pages_i = state_pool.num_pages as i32;
        if let (Some(qsa_w), Some(tails)) = (&self.qsa, qsa_tails)
            && mtp_kv.has_qsa
        {
            let idx_dim = qsa_w.k_proj.ne1;
            k.gemm_quant(
                stream,
                qsa_w.k_proj.as_u8_ptr(),
                work.cur_and_enorm.as_ptr(),
                work.qsa_kraw.as_mut_ptr(),
                qsa_w.k_proj.ne1 as i32,
                qsa_w.k_proj.ne0 as i32,
                qsa_w.k_proj.qt,
                nt_u,
            )?;
            for &(row_off, len, s_pos, tail_ptr) in tails {
                if len > 0 && !tail_ptr.is_null() {
                    k.qsa_update_kpool(
                        stream,
                        unsafe { work.qsa_kraw.as_ptr().add(row_off * idx_dim) },
                        qsa_w.k_norm.as_f32_ptr(),
                        tail_ptr,
                        unsafe { d_pids.add(row_off) },
                        mtp_kv.kpool_pages.as_mut_ptr(),
                        s_pos as i32,
                        len as i32,
                        self.rope_dim as i32,
                        self.rope_freq_base,
                        self.hp_eps,
                        std::ptr::null_mut(),
                        0,
                        0,
                        num_pages_i,
                    )?;
                }
            }
        }
        Ok(())
    }
}

pub(crate) struct MtpDraftEngine {
    hp_eps: f32,
    n_embd: usize,
    hc: usize,
    nh: usize,
    nh_kv: usize,
    hd: usize,
    expert_count: usize,
    top_k: usize,
    n_ff_exp: usize,
    vocab_size: usize,

    kv_w: MtpKvWeights,
    o_proj: GpuTensor,

    hc_ffn_norm: GpuTensor,
    hc_ffn_down: GpuTensor,
    hc_ffn_up: GpuTensor,
    hc_ffn_inject: GpuTensor,

    ffn_gate: GpuTensor,
    ffn_gate_exps: GpuTensor,
    ffn_up_exps: Option<GpuTensor>,
    gate_exp_stride: usize,
    up_exp_stride: usize,
    up_half_byte_off: usize,
    ffn_down_exps: GpuTensor,
    down_exp_stride: usize,
    exp_to_slot: DeviceBuffer<i32>,

    shexp_gate_inp: GpuTensor,
    shexp_gate: GpuTensor,
    shexp_up: GpuTensor,
    shexp_down: GpuTensor,

    hc_head_norm: GpuTensor,
    hc_head_down: GpuTensor,
    hc_head_up: GpuTensor,

    max_t: usize,
    scratch: MtpScratch,
    pub total_vram_bytes: usize,
}

impl MtpDraftEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        mtp_path: &Path,
        hp: &Qwen4ExpHyperParams,
        staging: &mut PinnedHostBuffer<u8>,
        stream: &HipStream,
        max_kv_pages: usize,
        enable_qsa: bool,
    ) -> Result<Self, ModelError> {
        let mtp = GgufModelSet::open(&[mtp_path])?;
        let mtp_il = hp.block_count;
        if mtp.tensor(&format!("blk.{mtp_il}.nextn.eh_proj.weight")).is_some() {
            let eng = Self::load_embedded(
                &mtp,
                mtp_il,
                hp,
                staging,
                stream,
                max_kv_pages,
                enable_qsa,
            )?;
            for shard in &mtp.shards {
                shard.advise_dontneed_all();
            }
            return Ok(eng);
        }

        // All 7 active F32 norms in `mtp-q2_0.gguf` carry raw HF zero-centered gammas `w` -> shift by `+1.0f32`!
        let pre_fc_norm_embd =
            GpuTensor::upload_f32_plus_one(&mtp.req_tensor("mtp.pre_fc_norm_embedding.weight")?, stream)?;
        let pre_fc_norm_hidden =
            GpuTensor::upload_f32_plus_one(&mtp.req_tensor("mtp.pre_fc_norm_hidden.weight")?, stream)?;
        let fc_embedding =
            GpuTensor::upload_staged(&mtp.req_tensor("mtp.fc_embedding.weight")?, staging, stream)?;
        let fc_hidden =
            GpuTensor::upload_staged(&mtp.req_tensor("mtp.fc_hidden.weight")?, staging, stream)?;

        let hc_attn_norm = GpuTensor::upload_f32_plus_one(
            &mtp.req_tensor("mtp.layers.0.attn_hyper_connection.hc_norm.weight")?,
            stream,
        )?;
        let hc_attn_down = GpuTensor::upload_staged(
            &mtp.req_tensor("mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight")?,
            staging,
            stream,
        )?;
        let hc_attn_up = GpuTensor::upload_staged(
            &mtp.req_tensor("mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight")?,
            staging,
            stream,
        )?;
        let hc_attn_inject = GpuTensor::upload_staged(
            &mtp.req_tensor("mtp.layers.0.attn_hyper_connection.block_inject_weight.weight")?,
            staging,
            stream,
        )?;

        let q_proj = GpuTensor::upload_staged(&mtp.req_tensor("mtp.layers.0.self_attn.q_proj.weight")?, staging, stream)?;
        let k_ref = mtp.req_tensor("mtp.layers.0.self_attn.k_proj.weight")?;
        let v_ref = mtp.req_tensor("mtp.layers.0.self_attn.v_proj.weight")?;
        let kv_proj = if k_ref.desc.quant == v_ref.desc.quant && k_ref.desc.ne0() == v_ref.desc.ne0() {
            MtpKvProj::Concat(GpuTensor::upload_concat_staged(&k_ref, &v_ref, staging, stream)?)
        } else {
            MtpKvProj::Separate {
                k: GpuTensor::upload_staged(&k_ref, staging, stream)?,
                v: GpuTensor::upload_staged(&v_ref, staging, stream)?,
            }
        };
        let q_norm = GpuTensor::upload_f32_plus_one(&mtp.req_tensor("mtp.layers.0.self_attn.q_norm.weight")?, stream)?;
        let k_norm = GpuTensor::upload_f32_plus_one(&mtp.req_tensor("mtp.layers.0.self_attn.k_norm.weight")?, stream)?;
        let o_proj = GpuTensor::upload_staged(&mtp.req_tensor("mtp.layers.0.self_attn.o_proj.weight")?, staging, stream)?;

        let hc_ffn_norm = GpuTensor::upload_f32_plus_one(
            &mtp.req_tensor("mtp.layers.0.mlp_hyper_connection.hc_norm.weight")?,
            stream,
        )?;
        let hc_ffn_down = GpuTensor::upload_staged(
            &mtp.req_tensor("mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight")?,
            staging,
            stream,
        )?;
        let hc_ffn_up = GpuTensor::upload_staged(
            &mtp.req_tensor("mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight")?,
            staging,
            stream,
        )?;
        let hc_ffn_inject = GpuTensor::upload_staged(
            &mtp.req_tensor("mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight")?,
            staging,
            stream,
        )?;

        let ffn_gate = GpuTensor::upload_staged(&mtp.req_tensor("mtp.layers.0.mlp.gate.weight")?, staging, stream)?;
        let ffn_gate_exps =
            GpuTensor::upload_staged(&mtp.req_tensor("mtp.layers.0.mlp.experts.gate_up_proj")?, staging, stream)?;
        let ffn_down_exps =
            GpuTensor::upload_staged(&mtp.req_tensor("mtp.layers.0.mlp.experts.down_proj")?, staging, stream)?;

        let rb_gu = ffn_gate_exps.qt.row_bytes(hp.n_embd);
        let gate_exp_stride = 2 * hp.n_ff_exp * rb_gu;
        let up_exp_stride = gate_exp_stride;
        let up_half_byte_off = hp.n_ff_exp * rb_gu;
        let rb_d = ffn_down_exps.qt.row_bytes(hp.n_ff_exp);
        let down_exp_stride = hp.n_embd * rb_d;

        let mtp_expert_count = ffn_gate.ne1;
        let e2s_host: Vec<i32> = (0..mtp_expert_count as i32).collect();
        let exp_to_slot = DeviceBuffer::from_slice(&e2s_host, stream)?;

        let shexp_gate_inp = GpuTensor::upload_staged(
            &mtp.req_tensor("mtp.layers.0.mlp.shared_expert_gate.weight")?,
            staging,
            stream,
        )?;
        let shexp_gate = GpuTensor::upload_staged(
            &mtp.req_tensor("mtp.layers.0.mlp.shared_expert.gate_proj.weight")?,
            staging,
            stream,
        )?;
        let shexp_up = GpuTensor::upload_staged(
            &mtp.req_tensor("mtp.layers.0.mlp.shared_expert.up_proj.weight")?,
            staging,
            stream,
        )?;
        let shexp_down = GpuTensor::upload_staged(
            &mtp.req_tensor("mtp.layers.0.mlp.shared_expert.down_proj.weight")?,
            staging,
            stream,
        )?;

        let hc_head_norm = GpuTensor::upload_f32_plus_one(
            &mtp.req_tensor("mtp.hyper_connection_mixer.hc_norm.weight")?,
            stream,
        )?;
        let hc_head_down = GpuTensor::upload_staged(
            &mtp.req_tensor("mtp.hyper_connection_mixer.input_mix_weight_down.weight")?,
            staging,
            stream,
        )?;
        let hc_head_up = GpuTensor::upload_staged(
            &mtp.req_tensor("mtp.hyper_connection_mixer.input_mix_weight_up.weight")?,
            staging,
            stream,
        )?;

        for shard in &mtp.shards {
            shard.advise_dontneed_all();
        }

        Self::assemble(
            hp,
            mtp_expert_count,
            max_kv_pages,
            false,
            pre_fc_norm_embd,
            pre_fc_norm_hidden,
            fc_embedding,
            fc_hidden,
            hc_attn_norm,
            hc_attn_down,
            hc_attn_up,
            hc_attn_inject,
            q_proj,
            kv_proj,
            q_norm,
            k_norm,
            None,
            o_proj,
            hc_ffn_norm,
            hc_ffn_down,
            hc_ffn_up,
            hc_ffn_inject,
            ffn_gate,
            ffn_gate_exps,
            None,
            gate_exp_stride,
            up_exp_stride,
            up_half_byte_off,
            ffn_down_exps,
            down_exp_stride,
            exp_to_slot,
            shexp_gate_inp,
            shexp_gate,
            shexp_up,
            shexp_down,
            hc_head_norm,
            hc_head_down,
            hc_head_up,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_embedded(
        gguf: &GgufModelSet,
        il: usize,
        hp: &Qwen4ExpHyperParams,
        staging: &mut PinnedHostBuffer<u8>,
        stream: &HipStream,
        max_kv_pages: usize,
        enable_qsa: bool,
    ) -> Result<Self, ModelError> {
        let p = format!("blk.{il}");
        // Converter-folded GGUF norms (`1 + w` already applied in GGUF): upload directly without `+1.0`.
        let pre_fc_norm_embd =
            GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.nextn.enorm.weight"))?, staging, stream)?;
        let pre_fc_norm_hidden =
            GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.nextn.hnorm.weight"))?, staging, stream)?;
        let eh_ref = gguf.req_tensor(&format!("{p}.nextn.eh_proj.weight"))?;
        let (fc_embedding, fc_hidden) =
            GpuTensor::upload_split_cols_staged(&eh_ref, hp.n_embd, hp.n_embd, staging, stream)?;

        let hc_attn_norm =
            GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.hc_attn_norm.weight"))?, staging, stream)?;
        let (hc_attn_down, hc_attn_inject) =
            if let Some(di_ref) = gguf.tensor(&format!("{p}.hc_attn_down_inject.weight")) {
                GpuTensor::upload_split_rows_staged(&di_ref, hp.hc_low_rank, hp.hc_count, staging, stream)?
            } else {
                (
                    GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.hc_attn_down.weight"))?, staging, stream)?,
                    GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.hc_attn_inject.weight"))?, staging, stream)?,
                )
            };
        let hc_attn_up =
            GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.hc_attn_up.weight"))?, staging, stream)?;

        let q_proj = GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_q.weight"))?, staging, stream)?;
        let k_ref = gguf.req_tensor(&format!("{p}.attn_k.weight"))?;
        let v_ref = gguf.req_tensor(&format!("{p}.attn_v.weight"))?;
        let kv_proj = if k_ref.desc.quant == v_ref.desc.quant && k_ref.desc.ne0() == v_ref.desc.ne0() {
            MtpKvProj::Concat(GpuTensor::upload_concat_staged(&k_ref, &v_ref, staging, stream)?)
        } else {
            MtpKvProj::Separate {
                k: GpuTensor::upload_staged(&k_ref, staging, stream)?,
                v: GpuTensor::upload_staged(&v_ref, staging, stream)?,
            }
        };
        let q_norm =
            GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_q_norm.weight"))?, staging, stream)?;
        let k_norm =
            GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_k_norm.weight"))?, staging, stream)?;
        let o_proj =
            GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_output.weight"))?, staging, stream)?;

        let qsa = if enable_qsa
            && hp.compress_ratio(il) == 4
            && hp.indexer_n_head > 0
            && hp.indexer_head_size == 128
            && hp.indexer_top_k >= 4
            && gguf.tensor(&format!("{p}.indexer.q_proj.weight")).is_some()
            && gguf.tensor(&format!("{p}.indexer.k_proj.weight")).is_some()
            && gguf.tensor(&format!("{p}.indexer.q_norm.weight")).is_some()
            && gguf.tensor(&format!("{p}.indexer.k_norm.weight")).is_some()
        {
            Some(QsaIndexerWeights {
                q_proj: GpuTensor::upload_staged(
                    &gguf.req_tensor(&format!("{p}.indexer.q_proj.weight"))?,
                    staging,
                    stream,
                )?,
                k_proj: GpuTensor::upload_staged(
                    &gguf.req_tensor(&format!("{p}.indexer.k_proj.weight"))?,
                    staging,
                    stream,
                )?,
                q_norm: GpuTensor::upload_staged(
                    &gguf.req_tensor(&format!("{p}.indexer.q_norm.weight"))?,
                    staging,
                    stream,
                )?,
                k_norm: GpuTensor::upload_staged(
                    &gguf.req_tensor(&format!("{p}.indexer.k_norm.weight"))?,
                    staging,
                    stream,
                )?,
            })
        } else {
            for idx_suf in ["q_proj", "k_proj", "q_norm", "k_norm"] {
                if let Some(t) = gguf.tensor(&format!("{p}.indexer.{idx_suf}.weight")) {
                    t.advise_dontneed();
                }
            }
            None
        };

        let hc_ffn_norm =
            GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.hc_ffn_norm.weight"))?, staging, stream)?;
        let (hc_ffn_down, hc_ffn_inject) =
            if let Some(di_ref) = gguf.tensor(&format!("{p}.hc_ffn_down_inject.weight")) {
                GpuTensor::upload_split_rows_staged(&di_ref, hp.hc_low_rank, hp.hc_count, staging, stream)?
            } else {
                (
                    GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.hc_ffn_down.weight"))?, staging, stream)?,
                    GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.hc_ffn_inject.weight"))?, staging, stream)?,
                )
            };
        let hc_ffn_up =
            GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.hc_ffn_up.weight"))?, staging, stream)?;

        let ffn_gate =
            GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.ffn_gate_inp.weight"))?, staging, stream)?;
        let ffn_gate_exps =
            GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.ffn_gate_exps.weight"))?, staging, stream)?;
        let ffn_up_tensor =
            GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.ffn_up_exps.weight"))?, staging, stream)?;
        let ffn_down_exps =
            GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.ffn_down_exps.weight"))?, staging, stream)?;

        let gate_exp_stride = hp.n_ff_exp * ffn_gate_exps.qt.row_bytes(hp.n_embd);
        let up_exp_stride = hp.n_ff_exp * ffn_up_tensor.qt.row_bytes(hp.n_embd);
        let down_exp_stride = hp.n_embd * ffn_down_exps.qt.row_bytes(hp.n_ff_exp);

        let mtp_expert_count = ffn_gate.ne1;
        let e2s_host: Vec<i32> = (0..mtp_expert_count as i32).collect();
        let exp_to_slot = DeviceBuffer::from_slice(&e2s_host, stream)?;

        let shexp_gate_inp = GpuTensor::upload_staged(
            &gguf.req_tensor(&format!("{p}.ffn_gate_inp_shexp.weight"))?,
            staging,
            stream,
        )?;
        let shexp_gate = GpuTensor::upload_staged(
            &gguf.req_tensor(&format!("{p}.ffn_gate_shexp.weight"))?,
            staging,
            stream,
        )?;
        let shexp_up = GpuTensor::upload_staged(
            &gguf.req_tensor(&format!("{p}.ffn_up_shexp.weight"))?,
            staging,
            stream,
        )?;
        let shexp_down = GpuTensor::upload_staged(
            &gguf.req_tensor(&format!("{p}.ffn_down_shexp.weight"))?,
            staging,
            stream,
        )?;

        let hc_head_norm = GpuTensor::upload_staged(
            &gguf.req_tensor(&format!("{p}.nextn.hc_head_norm.weight"))?,
            staging,
            stream,
        )?;
        let hc_head_down = GpuTensor::upload_staged(
            &gguf.req_tensor(&format!("{p}.nextn.hc_head_down.weight"))?,
            staging,
            stream,
        )?;
        let hc_head_up = GpuTensor::upload_staged(
            &gguf.req_tensor(&format!("{p}.nextn.hc_head_up.weight"))?,
            staging,
            stream,
        )?;

        Self::assemble(
            hp,
            mtp_expert_count,
            max_kv_pages,
            true,
            pre_fc_norm_embd,
            pre_fc_norm_hidden,
            fc_embedding,
            fc_hidden,
            hc_attn_norm,
            hc_attn_down,
            hc_attn_up,
            hc_attn_inject,
            q_proj,
            kv_proj,
            q_norm,
            k_norm,
            qsa,
            o_proj,
            hc_ffn_norm,
            hc_ffn_down,
            hc_ffn_up,
            hc_ffn_inject,
            ffn_gate,
            ffn_gate_exps,
            Some(ffn_up_tensor),
            gate_exp_stride,
            up_exp_stride,
            0,
            ffn_down_exps,
            down_exp_stride,
            exp_to_slot,
            shexp_gate_inp,
            shexp_gate,
            shexp_up,
            shexp_down,
            hc_head_norm,
            hc_head_down,
            hc_head_up,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble(
        hp: &Qwen4ExpHyperParams,
        mtp_expert_count: usize,
        max_kv_pages: usize,
        hnorm_full_width: bool,
        pre_fc_norm_embd: GpuTensor,
        pre_fc_norm_hidden: GpuTensor,
        fc_embedding: GpuTensor,
        fc_hidden: GpuTensor,
        hc_attn_norm: GpuTensor,
        hc_attn_down: GpuTensor,
        hc_attn_up: GpuTensor,
        hc_attn_inject: GpuTensor,
        q_proj: GpuTensor,
        kv_proj: MtpKvProj,
        q_norm: GpuTensor,
        k_norm: GpuTensor,
        qsa: Option<QsaIndexerWeights>,
        o_proj: GpuTensor,
        hc_ffn_norm: GpuTensor,
        hc_ffn_down: GpuTensor,
        hc_ffn_up: GpuTensor,
        hc_ffn_inject: GpuTensor,
        ffn_gate: GpuTensor,
        ffn_gate_exps: GpuTensor,
        ffn_up_exps: Option<GpuTensor>,
        gate_exp_stride: usize,
        up_exp_stride: usize,
        up_half_byte_off: usize,
        ffn_down_exps: GpuTensor,
        down_exp_stride: usize,
        exp_to_slot: DeviceBuffer<i32>,
        shexp_gate_inp: GpuTensor,
        shexp_gate: GpuTensor,
        shexp_up: GpuTensor,
        shexp_down: GpuTensor,
        hc_head_norm: GpuTensor,
        hc_head_down: GpuTensor,
        hc_head_up: GpuTensor,
        stream: &HipStream,
    ) -> Result<Self, ModelError> {
        let max_t = 16usize;
        let (mut scratch, scratch_bytes) =
            MtpScratch::alloc(hp, mtp_expert_count, max_t, max_kv_pages, qsa.is_some())?;
        scratch.q_full.zero_async(stream)?;

        let weight_bytes = pre_fc_norm_embd.buf.byte_len()
            + pre_fc_norm_hidden.buf.byte_len()
            + fc_embedding.buf.byte_len()
            + fc_hidden.buf.byte_len()
            + hc_attn_norm.buf.byte_len()
            + hc_attn_down.buf.byte_len()
            + hc_attn_up.buf.byte_len()
            + hc_attn_inject.buf.byte_len()
            + q_proj.buf.byte_len()
            + kv_proj.byte_len()
            + q_norm.buf.byte_len()
            + k_norm.buf.byte_len()
            + qsa.as_ref().map_or(0, |q| q.byte_len())
            + o_proj.buf.byte_len()
            + hc_ffn_norm.buf.byte_len()
            + hc_ffn_down.buf.byte_len()
            + hc_ffn_up.buf.byte_len()
            + hc_ffn_inject.buf.byte_len()
            + ffn_gate.buf.byte_len()
            + ffn_gate_exps.buf.byte_len()
            + ffn_up_exps.as_ref().map_or(0, |u| u.buf.byte_len())
            + ffn_down_exps.buf.byte_len()
            + shexp_gate_inp.buf.byte_len()
            + shexp_gate.buf.byte_len()
            + shexp_up.buf.byte_len()
            + shexp_down.buf.byte_len()
            + hc_head_norm.buf.byte_len()
            + hc_head_down.buf.byte_len()
            + hc_head_up.buf.byte_len();

        Ok(Self {
            hp_eps: hp.rms_eps,
            n_embd: hp.n_embd,
            hc: hp.hc_count,
            nh: hp.n_head,
            nh_kv: hp.n_head_kv,
            hd: hp.key_length,
            expert_count: mtp_expert_count,
            top_k: hp.expert_used_count,
            n_ff_exp: hp.n_ff_exp,
            vocab_size: hp.vocab_size,
            kv_w: MtpKvWeights {
                hp_eps: hp.rms_eps,
                n_embd: hp.n_embd,
                hc: hp.hc_count,
                nh: hp.n_head,
                nh_kv: hp.n_head_kv,
                hd: hp.key_length,
                rope_dim: hp.rope_dim_count,
                rope_sections: [
                    hp.rope_sections[0],
                    hp.rope_sections[1],
                    hp.rope_sections[2],
                ],
                rope_freq_base: hp.rope_freq_base,
                hnorm_full_width,
                pre_fc_norm_embd,
                pre_fc_norm_hidden,
                fc_embedding,
                fc_hidden,
                hc_attn_norm,
                hc_attn_down,
                hc_attn_up,
                hc_attn_inject,
                q_proj,
                kv_proj,
                q_norm,
                k_norm,
                qsa,
                indexer_n_head: hp.indexer_n_head.max(4),
                indexer_top_k_pools: (hp.indexer_top_k / 4).max(1),
            },
            o_proj,
            hc_ffn_norm,
            hc_ffn_down,
            hc_ffn_up,
            hc_ffn_inject,
            ffn_gate,
            ffn_gate_exps,
            ffn_up_exps,
            gate_exp_stride,
            up_exp_stride,
            up_half_byte_off,
            ffn_down_exps,
            down_exp_stride,
            exp_to_slot,
            shexp_gate_inp,
            shexp_gate,
            shexp_up,
            shexp_down,
            hc_head_norm,
            hc_head_down,
            hc_head_up,
            max_t,
            scratch,
            total_vram_bytes: weight_bytes + scratch_bytes,
        })
    }

    pub(crate) fn max_t(&self) -> usize {
        self.max_t
    }

    pub(crate) fn reset_meta_cursor(&mut self) {
        self.scratch.meta_cursor = 0;
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_layer(
        &mut self,
        tokens: &[u32],
        positions: &[i32],
        pids: &[i32],
        poffs: &[i32],
        block_tbl: &[i32],
        seq_len: usize,
        start_pos: usize,
        qsa_tail_ptr: *mut f32,
        target_tok_embd: &HybridTensor,
        state_pool: &mut SwarmStatePool,
        k: &HipKernels,
        stream: &HipStream,
        kv_only: bool,
        media_spans: &[MediaSpanMeta],
        active_prefill_spans: &[(usize, &EncodedImageEmbeddings)],
    ) -> Result<(), ModelError> {
        self.forward_layer_ex(
            tokens,
            None,
            positions,
            pids,
            poffs,
            block_tbl,
            seq_len,
            start_pos,
            qsa_tail_ptr,
            target_tok_embd,
            state_pool,
            k,
            stream,
            kv_only,
            media_spans,
            active_prefill_spans,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_layer_ex(
        &mut self,
        tokens: &[u32],
        d_tok_override: Option<*const i32>,
        positions: &[i32],
        pids: &[i32],
        poffs: &[i32],
        block_tbl: &[i32],
        seq_len: usize,
        start_pos: usize,
        qsa_tail_ptr: *mut f32,
        target_tok_embd: &HybridTensor,
        state_pool: &mut SwarmStatePool,
        k: &HipKernels,
        stream: &HipStream,
        kv_only: bool,
        media_spans: &[MediaSpanMeta],
        active_prefill_spans: &[(usize, &EncodedImageEmbeddings)],
    ) -> Result<(), ModelError> {
        let nt = tokens.len();
        assert!(nt > 0 && nt <= self.max_t);
        assert!(kv_only || nt <= self.max_t.min(8));
        let nt_u = nt as u32;

        let (d_pos, d_tbl) = {
            let MtpScratch {
                tok_emb,
                res_hc,
                xn,
                lo,
                hc_gate,
                cur,
                inject,
                q_full,
                q_tmp,
                z_gate,
                qsa_kraw,
                moe_out,
                d_meta,
                h_meta,
                meta_cursor,
                ..
            } = &mut self.scratch;
            let mut work = MtpKvWorkBufs {
                max_t: self.max_t,
                h_in_and_res_hc: res_hc,
                tok_emb,
                cur_and_enorm: cur,
                fc_e_and_kv: moe_out,
                xn_and_hnorm: xn,
                hc_gate,
                lo,
                inject,
                qsa_kraw,
                d_meta,
                h_meta,
                meta_cursor,
            };
            let q_full_ctx = if kv_only {
                None
            } else {
                Some((q_full, q_tmp, z_gate))
            };
            self.kv_w.forward_kv_stage(
                &mut work,
                tokens,
                d_tok_override,
                positions,
                pids,
                poffs,
                block_tbl,
                start_pos,
                qsa_tail_ptr,
                target_tok_embd,
                state_pool,
                k,
                stream,
                q_full_ctx,
                media_spans,
                active_prefill_spans,
            )?
        };
        if kv_only {
            return Ok(());
        }
        let num_pages_i = state_pool.num_pages as i32;
        let mtp_kv = &mut state_pool.mtp_kv_layer;
        let dense_cutoff = self.kv_w.indexer_top_k_pools * 4 + 3;
        if let Some(ref qsa_w) = self.kv_w.qsa
            && mtp_kv.has_qsa
            && seq_len > dense_cutoff
        {
            k.gemm_quant(
                stream,
                qsa_w.q_proj.as_u8_ptr(),
                self.scratch.cur.as_ptr(),
                self.scratch.qsa_iq.as_mut_ptr(),
                qsa_w.q_proj.ne1 as i32,
                qsa_w.q_proj.ne0 as i32,
                qsa_w.q_proj.qt,
                nt_u,
            )?;
            k.qsa_prep_iq_rope(
                stream,
                self.scratch.qsa_iq.as_mut_ptr(),
                qsa_w.q_norm.as_f32_ptr(),
                d_pos,
                self.kv_w.indexer_n_head as i32,
                self.kv_w.rope_dim as i32,
                self.kv_w.rope_freq_base,
                self.hp_eps,
                nt as i32,
            )?;
            k.qsa_select_topk(
                stream,
                self.scratch.qsa_iq.as_ptr(),
                mtp_kv.kpool_pages.as_ptr(),
                d_tbl,
                self.scratch.qsa_scores.as_mut_ptr(),
                self.scratch.qsa_score_stride as i32,
                self.scratch.qsa_sel_idx.as_mut_ptr(),
                self.scratch.qsa_sel_cnt.as_mut_ptr(),
                self.scratch.qsa_max_sel as i32,
                self.kv_w.indexer_n_head as i32,
                self.kv_w.indexer_top_k_pools as i32,
                start_pos as i32,
                nt as i32,
                num_pages_i,
            )?;
            k.attn_gqa_sparse_fp8(
                stream,
                self.scratch.q_tmp.as_ptr(),
                mtp_kv.k_pages.as_ptr(),
                mtp_kv.v_pages.as_ptr(),
                mtp_kv.k_scales.as_ptr(),
                mtp_kv.v_scales.as_ptr(),
                d_tbl,
                self.scratch.qsa_sel_idx.as_ptr(),
                self.scratch.qsa_sel_cnt.as_ptr(),
                self.scratch.qsa_max_sel as i32,
                seq_len as i32,
                self.nh as i32,
                self.nh_kv as i32,
                1.0 / (self.hd as f32).sqrt(),
                nt_u,
                num_pages_i,
                self.scratch.attn_out.as_mut_ptr(),
            )?;
        } else {
            k.attn_dkq256_fp8(
                stream,
                self.scratch.q_tmp.as_ptr(),
                mtp_kv.k_pages.as_ptr(),
                mtp_kv.v_pages.as_ptr(),
                mtp_kv.k_scales.as_mut_ptr(),
                mtp_kv.v_scales.as_ptr(),
                d_tbl,
                std::ptr::null(),
                seq_len as i32,
                state_pool.page_size as i32,
                self.nh as i32,
                self.nh_kv as i32,
                self.hd as i32,
                1.0 / (self.hd as f32).sqrt(),
                start_pos as i32,
                nt_u,
                self.scratch.attn_out.as_mut_ptr(),
            )?;
        }
        self.forward_post_attn(nt, k, stream)
    }

    fn forward_post_attn(
        &mut self,
        nt: usize,
        k: &HipKernels,
        stream: &HipStream,
    ) -> Result<(), ModelError> {
        let nt_u = nt as u32;
        let nt_i = nt as i32;
        let n_embd_i = self.n_embd as i32;
        let hc_i = self.hc as i32;
        k.mul_sigmoid_gate(
            stream,
            self.scratch.attn_out.as_ptr(),
            self.scratch.z_gate.as_ptr(),
            self.scratch.attn_out.as_mut_ptr(),
            (nt * self.nh * self.hd) as i32,
        )?;
        k.gemm_quant(
            stream,
            self.o_proj.as_u8_ptr(),
            self.scratch.attn_out.as_ptr(),
            self.scratch.moe_out.as_mut_ptr(),
            self.o_proj.ne1 as i32,
            self.o_proj.ne0 as i32,
            self.o_proj.qt,
            nt_u,
        )?;
        k.hc_post_combine_rmsnorm(
            stream,
            self.scratch.res_hc.as_ptr(),
            self.scratch.moe_out.as_ptr(),
            self.scratch.inject.as_ptr(),
            self.hc_ffn_norm.as_f32_ptr(),
            self.scratch.res_hc.as_mut_ptr(),
            self.scratch.xn.as_mut_ptr(),
            n_embd_i,
            hc_i,
            nt_i,
            self.hp_eps,
        )?;

        // 3. Pre-FFN mHC mix (xn already RMSNormed) + 100%-GPU Q2_0 MoE (merged gate_up_proj stride) + Shared Expert
        run_hc_mix_opt(
            k,
            stream,
            &self.scratch.res_hc,
            &self.hc_ffn_norm,
            &self.hc_ffn_down,
            &self.hc_ffn_up,
            Some(&self.hc_ffn_inject),
            &mut self.scratch.xn,
            &mut self.scratch.lo,
            &mut self.scratch.hc_gate,
            &mut self.scratch.cur,
            Some(&mut self.scratch.inject),
            n_embd_i,
            hc_i,
            nt_i,
            self.hp_eps,
            true,
        )?;

        k.gemm_quant(
            stream,
            self.ffn_gate.as_u8_ptr(),
            self.scratch.cur.as_ptr(),
            self.scratch.router_logits.as_mut_ptr(),
            self.ffn_gate.ne1 as i32,
            self.ffn_gate.ne0 as i32,
            self.ffn_gate.qt,
            nt_u,
        )?;
        if nt <= 16 && self.expert_count <= 512 && self.top_k <= 16 {
            k.moe_topk_buckets_pack(
                stream,
                self.scratch.router_logits.as_ptr(),
                self.exp_to_slot.as_ptr(),
                self.scratch.top_idx.as_mut_ptr(),
                self.scratch.top_wts.as_mut_ptr(),
                self.scratch.act_slots.as_mut_ptr(),
                self.scratch.bkt_offs.as_mut_ptr(),
                self.scratch.bkt_assigns.as_mut_ptr(),
                self.scratch.d_n_act.as_mut_ptr(),
                self.scratch.d_miss.as_mut_ptr(),
                std::ptr::null_mut(),
                self.expert_count as i32,
                self.top_k as i32,
                nt as i32,
            )?;
        } else {
            k.moe_topk_softmax(
                stream,
                self.scratch.router_logits.as_ptr(),
                self.scratch.top_idx.as_mut_ptr(),
                self.scratch.top_wts.as_mut_ptr(),
                self.expert_count as i32,
                self.top_k as i32,
                nt_u,
            )?;

            k.moe_build_buckets(
                stream,
                self.scratch.top_idx.as_ptr(),
                self.exp_to_slot.as_ptr(),
                self.scratch.act_slots.as_mut_ptr(),
                self.scratch.bkt_offs.as_mut_ptr(),
                self.scratch.bkt_assigns.as_mut_ptr(),
                self.scratch.d_n_act.as_mut_ptr(),
                self.scratch.d_miss.as_mut_ptr(),
                (nt * self.top_k) as i32,
                self.expert_count as i32,
            )?;
        }

        let max_buckets = self.expert_count.min(nt * self.top_k) as u32;

        let (w_up_ptr, qt_up) = match &self.ffn_up_exps {
            Some(up) => (up.as_u8_ptr(), up.qt),
            None => (
                unsafe { self.ffn_gate_exps.as_u8_ptr().add(self.up_half_byte_off) },
                self.ffn_gate_exps.qt,
            ),
        };
        if nt >= 16 {
            k.moe_gate_up_bucketed(
                stream,
                self.ffn_gate_exps.as_u8_ptr(),
                self.gate_exp_stride,
                w_up_ptr,
                self.up_exp_stride,
                self.scratch.act_slots.as_ptr(),
                self.scratch.bkt_offs.as_ptr(),
                self.scratch.bkt_assigns.as_ptr(),
                self.scratch.d_n_act.as_ptr(),
                self.scratch.cur.as_ptr(),
                self.scratch.q_full.as_mut_ptr(),
                n_embd_i,
                self.n_ff_exp as i32,
                self.top_k as i32,
                self.ffn_gate_exps.qt,
                qt_up,
                max_buckets,
                8,
            )?;
            k.moe_wmma_gate_up_bucketed(
                stream,
                self.ffn_gate_exps.as_u8_ptr(),
                self.gate_exp_stride,
                w_up_ptr,
                self.up_exp_stride,
                self.scratch.act_slots.as_ptr(),
                self.scratch.bkt_offs.as_ptr(),
                self.scratch.bkt_assigns.as_ptr(),
                self.scratch.d_n_act.as_ptr(),
                self.scratch.cur.as_ptr(),
                self.scratch.q_full.as_mut_ptr(),
                n_embd_i,
                self.n_ff_exp as i32,
                self.top_k as i32,
                self.ffn_gate_exps.qt,
                qt_up,
                max_buckets,
                9,
                nt_u,
            )?;
            self.scratch.moe_out.zero_async(stream)?;
            k.moe_down_bucketed_atomic(
                stream,
                self.ffn_down_exps.as_u8_ptr(),
                self.down_exp_stride,
                self.scratch.act_slots.as_ptr(),
                self.scratch.bkt_offs.as_ptr(),
                self.scratch.bkt_assigns.as_ptr(),
                self.scratch.d_n_act.as_ptr(),
                self.scratch.top_wts.as_ptr(),
                self.scratch.q_full.as_ptr(),
                self.scratch.moe_out.as_mut_ptr(),
                n_embd_i,
                self.n_ff_exp as i32,
                self.top_k as i32,
                self.ffn_down_exps.qt,
                max_buckets,
                8,
            )?;
            k.moe_wmma_down_bucketed_atomic(
                stream,
                self.ffn_down_exps.as_u8_ptr(),
                self.down_exp_stride,
                self.scratch.act_slots.as_ptr(),
                self.scratch.bkt_offs.as_ptr(),
                self.scratch.bkt_assigns.as_ptr(),
                self.scratch.d_n_act.as_ptr(),
                self.scratch.top_wts.as_ptr(),
                self.scratch.q_full.as_ptr(),
                self.scratch.moe_out.as_mut_ptr(),
                n_embd_i,
                self.n_ff_exp as i32,
                self.top_k as i32,
                self.ffn_down_exps.qt,
                max_buckets,
                9,
                nt_u,
            )?;
        } else {
            k.moe_gate_up_bucketed(
                stream,
                self.ffn_gate_exps.as_u8_ptr(),
                self.gate_exp_stride,
                w_up_ptr,
                self.up_exp_stride,
                self.scratch.act_slots.as_ptr(),
                self.scratch.bkt_offs.as_ptr(),
                self.scratch.bkt_assigns.as_ptr(),
                self.scratch.d_n_act.as_ptr(),
                self.scratch.cur.as_ptr(),
                self.scratch.q_full.as_mut_ptr(),
                n_embd_i,
                self.n_ff_exp as i32,
                self.top_k as i32,
                self.ffn_gate_exps.qt,
                qt_up,
                max_buckets,
                i32::MAX,
            )?;
            k.moe_down_bucketed_write(
                stream,
                self.ffn_down_exps.as_u8_ptr(),
                self.down_exp_stride,
                self.scratch.act_slots.as_ptr(),
                self.scratch.bkt_offs.as_ptr(),
                self.scratch.bkt_assigns.as_ptr(),
                self.scratch.d_n_act.as_ptr(),
                self.scratch.top_wts.as_ptr(),
                self.scratch.q_full.as_ptr(),
                self.scratch.moe_out_tmp.as_mut_ptr(),
                n_embd_i,
                self.n_ff_exp as i32,
                self.ffn_down_exps.qt,
                max_buckets,
            )?;
            k.moe_reduce_topk(
                stream,
                self.scratch.moe_out_tmp.as_ptr(),
                self.scratch.top_idx.as_ptr(),
                self.exp_to_slot.as_ptr(),
                self.scratch.moe_out.as_mut_ptr(),
                n_embd_i,
                self.top_k as i32,
                nt_u,
            )?;
        }

        let shexp_g_ptr = self.scratch.xn.as_mut_ptr();
        let shexp_u_ptr = unsafe { shexp_g_ptr.add(nt * self.shexp_gate.ne1) };
        let shexp_o_ptr = self.scratch.hc_gate.as_mut_ptr();
        run_shared_expert(
            k,
            stream,
            &self.shexp_gate,
            &self.shexp_up,
            &self.shexp_down,
            &self.shexp_gate_inp,
            &self.scratch.cur,
            shexp_g_ptr,
            shexp_u_ptr,
            shexp_o_ptr,
            &mut self.scratch.shexp_gate,
            &mut self.scratch.moe_out,
            n_embd_i,
            nt_i,
        )?;
        k.hc_post_combine_rmsnorm(
            stream,
            self.scratch.res_hc.as_ptr(),
            self.scratch.moe_out.as_ptr(),
            self.scratch.inject.as_ptr(),
            self.hc_head_norm.as_f32_ptr(),
            self.scratch.hc_gate.as_mut_ptr(),
            self.scratch.xn.as_mut_ptr(),
            n_embd_i,
            hc_i,
            nt_i,
            self.hp_eps,
        )?;
        std::mem::swap(&mut self.scratch.res_hc, &mut self.scratch.hc_gate);
        Ok(())
    }

    /// Synchronize MTP KV cache with `tokens` accepted by the target trunk starting at `start_pos`.
    /// When `anchor_already_in_mtp_kv` is true, `tokens[0]` already populated exact MTP KV at `start_pos`
    /// during `draft_tokens(step == 0)` so only `tokens[1..]` need `forward_layer`.
    #[allow(clippy::too_many_arguments)]
    pub fn process_accepted(
        &mut self,
        session_id: &str,
        tokens: &[u32],
        start_pos: usize,
        h_tgt_buf: &DeviceBuffer<f32>,
        h_tgt_tok_offset: usize,
        anchor_already_in_mtp_kv: bool,
        target_tok_embd: &HybridTensor,
        state_pool: &mut SwarmStatePool,
        k: &HipKernels,
        stream: &HipStream,
        mut large_scratch: Option<MtpKvWorkBufs<'_>>,
        active_prefill_spans: &[(usize, &EncodedImageEmbeddings)],
    ) -> Result<(), ModelError> {
        let m = tokens.len();
        if m == 0 {
            return Ok(());
        }
        let hc_dim = self.hc * self.n_embd;
        let sess_media_spans: Vec<MediaSpanMeta> = state_pool
            .get_session(session_id)
            .filter(|s| !s.media_spans.is_empty())
            .map(|s| s.media_spans.clone())
            .unwrap_or_default();

        if anchor_already_in_mtp_kv {
            state_pool.align_mtp_kv(session_id, start_pos + 1, stream)?;
            let a = m - 1;
            let recr_slot = state_pool.get_session(session_id).unwrap().recr_slot;
            if a > 0 {
                let (pids_all, poffs_all, _) = state_pool.prepare_mtp_append(session_id, a, stream)?;
                let mtp_pages = state_pool.get_session(session_id).unwrap().mtp_kv_pages.clone();
                let mut c0 = 0usize;
                while c0 < a {
                    let cnt = (a - c0).min(self.max_t);
                    self.scratch.res_hc.copy_slice_from_device(
                        0,
                        h_tgt_buf,
                        (h_tgt_tok_offset + c0) * hc_dim,
                        cnt * hc_dim,
                        stream,
                    )?;
                    let cur_pos = start_pos + 1 + c0;
                    let pos_vec: Vec<i32> = (0..cnt).map(|i| (cur_pos + i) as i32).collect();
                    let qsa_tail_ptr = if state_pool.mtp_kv_layer.has_qsa {
                        unsafe {
                            state_pool.recr_slots[recr_slot]
                                .qsa_k_tail
                                .as_mut_ptr()
                                .add(state_pool.n_attn_layers * 384)
                        }
                    } else {
                        std::ptr::null_mut()
                    };
                    self.forward_layer(
                        &tokens[1 + c0..1 + c0 + cnt],
                        &pos_vec,
                        &pids_all[c0..c0 + cnt],
                        &poffs_all[c0..c0 + cnt],
                        &mtp_pages,
                        cur_pos + cnt,
                        cur_pos,
                        qsa_tail_ptr,
                        target_tok_embd,
                        state_pool,
                        k,
                        stream,
                        true,
                        &sess_media_spans,
                        active_prefill_spans,
                    )?;
                    c0 += cnt;
                }
            }
            state_pool.recr_slots[recr_slot]
                .mtp_pending_h
                .copy_slice_from_device(
                    0,
                    h_tgt_buf,
                    (h_tgt_tok_offset + a) * hc_dim,
                    hc_dim,
                    stream,
                )?;
            return Ok(());
        }

        state_pool.align_mtp_kv(session_id, start_pos, stream)?;
        let (pids_all, poffs_all, _) = state_pool.prepare_mtp_append(session_id, m, stream)?;
        let recr_slot = state_pool.get_session(session_id).unwrap().recr_slot;

        let mut c0 = 0usize;
        let chunk_cap = large_scratch.as_ref().map_or(self.max_t, |w| w.max_t);
        while c0 < m {
            let cnt = (m - c0).min(chunk_cap);
            let cur_pos = start_pos + c0;
            let pos_vec: Vec<i32> = (0..cnt).map(|i| (cur_pos + i) as i32).collect();
            if let Some(ref mut work) = large_scratch {
                if c0 > 0 {
                    stream.synchronize()?;
                    *work.meta_cursor = 0;
                }
                work.h_in_and_res_hc.copy_slice_from_device(
                    0,
                    &state_pool.recr_slots[recr_slot].mtp_pending_h,
                    0,
                    hc_dim,
                    stream,
                )?;
                if cnt > 1 {
                    work.h_in_and_res_hc.copy_slice_from_device(
                        hc_dim,
                        h_tgt_buf,
                        (h_tgt_tok_offset + c0) * hc_dim,
                        (cnt - 1) * hc_dim,
                        stream,
                    )?;
                }
                let qsa_tail_ptr = if state_pool.mtp_kv_layer.has_qsa {
                    unsafe {
                        state_pool.recr_slots[recr_slot]
                            .qsa_k_tail
                            .as_mut_ptr()
                            .add(state_pool.n_attn_layers * 384)
                    }
                } else {
                    std::ptr::null_mut()
                };
                self.kv_w.forward_kv_stage(
                    work,
                    &tokens[c0..c0 + cnt],
                    None,
                    &pos_vec,
                    &pids_all[c0..c0 + cnt],
                    &poffs_all[c0..c0 + cnt],
                    &[],
                    cur_pos,
                    qsa_tail_ptr,
                    target_tok_embd,
                    state_pool,
                    k,
                    stream,
                    None,
                    &sess_media_spans,
                    active_prefill_spans,
                )?;
            } else {
                self.scratch.res_hc.copy_slice_from_device(
                    0,
                    &state_pool.recr_slots[recr_slot].mtp_pending_h,
                    0,
                    hc_dim,
                    stream,
                )?;
                if cnt > 1 {
                    self.scratch.res_hc.copy_slice_from_device(
                        hc_dim,
                        h_tgt_buf,
                        (h_tgt_tok_offset + c0) * hc_dim,
                        (cnt - 1) * hc_dim,
                        stream,
                    )?;
                }
                let qsa_tail_ptr = if state_pool.mtp_kv_layer.has_qsa {
                    unsafe {
                        state_pool.recr_slots[recr_slot]
                            .qsa_k_tail
                            .as_mut_ptr()
                            .add(state_pool.n_attn_layers * 384)
                    }
                } else {
                    std::ptr::null_mut()
                };
                self.forward_layer(
                    &tokens[c0..c0 + cnt],
                    &pos_vec,
                    &pids_all[c0..c0 + cnt],
                    &poffs_all[c0..c0 + cnt],
                    &[],
                    cur_pos + cnt,
                    cur_pos,
                    qsa_tail_ptr,
                    target_tok_embd,
                    state_pool,
                    k,
                    stream,
                    true,
                    &sess_media_spans,
                    active_prefill_spans,
                )?;
            }

            // Update `mtp_pending_h` to the target's post-trunk hidden state of the last token in this sub-chunk
            state_pool.recr_slots[recr_slot]
                .mtp_pending_h
                .copy_slice_from_device(
                    0,
                    h_tgt_buf,
                    (h_tgt_tok_offset + c0 + cnt - 1) * hc_dim,
                    hc_dim,
                    stream,
                )?;
            c0 += cnt;
        }
        Ok(())
    }

    /// Generate up to `spec_k` speculative draft tokens starting after `anchor_tok` at `pos0`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_step0_batch(
        &mut self,
        reqs: &[(&str, u32, usize)],
        eos_tok: u32,
        target_tok_embd: &HybridTensor,
        target_output: &HybridTensor,
        mut screened_head: Option<&mut ScreenedLmHead>,
        logits_scratch: &mut DeviceBuffer<f32>,
        state_pool: &mut SwarmStatePool,
        k: &HipKernels,
        stream: &HipStream,
    ) -> Result<Vec<Option<u32>>, ModelError> {
        let m = reqs.len();
        if m == 0 {
            return Ok(Vec::new());
        }
        assert!(m <= self.max_t && m <= 8);
        let hc_dim = self.hc * self.n_embd;

        let mut tokens: Vec<i32> = Vec::with_capacity(m);
        let mut positions: Vec<i32> = Vec::with_capacity(m);
        let mut mrope_positions: Vec<i32> = Vec::with_capacity(m);
        let mut any_mrope_delta = false;
        let mut pids_flat: Vec<i32> = Vec::with_capacity(m);
        let mut poffs_flat: Vec<i32> = Vec::with_capacity(m);
        let mut mtp_pages_vec: Vec<Vec<i32>> = Vec::with_capacity(m);
        let mut seq_lens: Vec<usize> = Vec::with_capacity(m);
        let mut s_poses: Vec<usize> = Vec::with_capacity(m);
        let mut recr_slots: Vec<usize> = Vec::with_capacity(m);

        for (bi, &(sid, anchor_tok, pos0)) in reqs.iter().enumerate() {
            state_pool.align_mtp_kv(sid, pos0, stream)?;
            let recr_slot = state_pool.get_session(sid).unwrap().recr_slot;
            recr_slots.push(recr_slot);
            self.scratch.res_hc.copy_slice_from_device(
                bi * hc_dim,
                &state_pool.recr_slots[recr_slot].mtp_pending_h,
                0,
                hc_dim,
                stream,
            )?;
            let (pids, poffs, s_pos) = state_pool.prepare_mtp_append(sid, 1, stream)?;
            let s = state_pool.get_session(sid).unwrap();
            tokens.push(anchor_tok as i32);
            positions.push(s_pos as i32);
            if s.mrope_pos_delta != 0 {
                any_mrope_delta = true;
            }
            mrope_positions.push((s_pos as i32) + s.mrope_pos_delta);
            pids_flat.push(pids[0]);
            poffs_flat.push(poffs[0]);
            mtp_pages_vec.push(s.mtp_kv_pages.clone());
            seq_lens.push(s.mtp_seq_len);
            s_poses.push(s_pos);
        }

        assert_valid_kv_meta(
            &pids_flat,
            &poffs_flat,
            &[],
            state_pool.num_pages,
            state_pool.page_size,
        );
        for pgs in &mtp_pages_vec {
            assert_valid_kv_meta(&[], &[], pgs, state_pool.num_pages, state_pool.page_size);
        }

        let mut tbl_offs: Vec<usize> = Vec::with_capacity(m);
        let mut total_meta = 4 * m;
        for pgs in &mtp_pages_vec {
            total_meta += pgs.len();
        }
        let mrope_off = total_meta;
        if any_mrope_delta {
            total_meta += m;
        }
        let meta_cap = self.scratch.h_meta.as_slice().len();
        let base_off = reserve_meta_offset(&mut self.scratch.meta_cursor, meta_cap, total_meta, stream)?;
        {
            let hm = &mut self.scratch.h_meta.as_mut_slice()[base_off..base_off + total_meta];
            hm[0..m].copy_from_slice(&tokens);
            hm[m..2 * m].copy_from_slice(&positions);
            hm[2 * m..3 * m].copy_from_slice(&pids_flat);
            hm[3 * m..4 * m].copy_from_slice(&poffs_flat);
            let mut off = 4 * m;
            for pgs in &mtp_pages_vec {
                tbl_offs.push(off);
                hm[off..off + pgs.len()].copy_from_slice(pgs);
                off += pgs.len();
            }
            if any_mrope_delta {
                hm[mrope_off..mrope_off + m].copy_from_slice(&mrope_positions);
            }
        }
        self.scratch.d_meta.copy_chunk_from_host(
            base_off,
            &self.scratch.h_meta.as_slice()[base_off..base_off + total_meta],
            stream,
        )?;
        let d_meta_base = unsafe { self.scratch.d_meta.as_ptr().add(base_off) };
        let d_tok = d_meta_base;
        let d_pos = unsafe { d_meta_base.add(m) };
        let d_pids = unsafe { d_meta_base.add(2 * m) };
        let d_poffs = unsafe { d_meta_base.add(3 * m) };
        let d_mrope_pos = if any_mrope_delta {
            unsafe { d_meta_base.add(mrope_off) }
        } else {
            d_pos
        };

        let qsa_batch_tails: Vec<(usize, usize, usize, *mut f32)> = if state_pool.mtp_kv_layer.has_qsa {
            (0..m)
                .map(|bi| {
                    let tp = unsafe {
                        state_pool.recr_slots[recr_slots[bi]]
                            .qsa_k_tail
                            .as_mut_ptr()
                            .add(state_pool.n_attn_layers * 384)
                    };
                    (bi, 1usize, s_poses[bi], tp)
                })
                .collect()
        } else {
            Vec::new()
        };
        {
            let MtpScratch {
                tok_emb,
                res_hc,
                xn,
                lo,
                hc_gate,
                cur,
                inject,
                q_full,
                q_tmp,
                z_gate,
                qsa_kraw,
                moe_out,
                d_meta,
                h_meta,
                meta_cursor,
                ..
            } = &mut self.scratch;
            let mut work = MtpKvWorkBufs {
                max_t: self.max_t,
                h_in_and_res_hc: res_hc,
                tok_emb,
                cur_and_enorm: cur,
                fc_e_and_kv: moe_out,
                xn_and_hnorm: xn,
                hc_gate,
                lo,
                inject,
                qsa_kraw,
                d_meta,
                h_meta,
                meta_cursor,
            };
            self.kv_w.forward_kv_stage_with_ptrs(
                &mut work,
                m,
                d_tok,
                d_mrope_pos,
                false,
                d_pids,
                d_poffs,
                (!qsa_batch_tails.is_empty()).then_some(qsa_batch_tails.as_slice()),
                None,
                target_tok_embd,
                state_pool,
                k,
                stream,
                Some((q_full, q_tmp, z_gate)),
            )?;
        }

        let num_pages_i = state_pool.num_pages as i32;
        let q_s = self.nh * self.hd;
        let mtp_kv = &mut state_pool.mtp_kv_layer;
        let dense_cutoff = self.kv_w.indexer_top_k_pools * 4 + 3;
        let any_sparse = self.kv_w.qsa.is_some()
            && mtp_kv.has_qsa
            && seq_lens.iter().any(|&sl| sl > dense_cutoff);
        if any_sparse && let Some(ref qsa_w) = self.kv_w.qsa {
            k.gemm_quant(
                stream,
                qsa_w.q_proj.as_u8_ptr(),
                self.scratch.cur.as_ptr(),
                self.scratch.qsa_iq.as_mut_ptr(),
                qsa_w.q_proj.ne1 as i32,
                qsa_w.q_proj.ne0 as i32,
                qsa_w.q_proj.qt,
                m as u32,
            )?;
            k.qsa_prep_iq_rope(
                stream,
                self.scratch.qsa_iq.as_mut_ptr(),
                qsa_w.q_norm.as_f32_ptr(),
                d_pos,
                self.kv_w.indexer_n_head as i32,
                self.kv_w.rope_dim as i32,
                self.kv_w.rope_freq_base,
                self.hp_eps,
                m as i32,
            )?;
        }
        let iq_row_stride = self.kv_w.indexer_n_head * 128;
        for bi in 0..m {
            let d_tbl = unsafe { d_meta_base.add(tbl_offs[bi]) };
            if any_sparse && seq_lens[bi] > dense_cutoff {
                k.qsa_select_topk(
                    stream,
                    unsafe { self.scratch.qsa_iq.as_ptr().add(bi * iq_row_stride) },
                    mtp_kv.kpool_pages.as_ptr(),
                    d_tbl,
                    self.scratch.qsa_scores.as_mut_ptr(),
                    self.scratch.qsa_score_stride as i32,
                    self.scratch.qsa_sel_idx.as_mut_ptr(),
                    self.scratch.qsa_sel_cnt.as_mut_ptr(),
                    self.scratch.qsa_max_sel as i32,
                    self.kv_w.indexer_n_head as i32,
                    self.kv_w.indexer_top_k_pools as i32,
                    s_poses[bi] as i32,
                    1,
                    num_pages_i,
                )?;
                k.attn_gqa_sparse_fp8(
                    stream,
                    unsafe { self.scratch.q_tmp.as_ptr().add(bi * q_s) },
                    mtp_kv.k_pages.as_ptr(),
                    mtp_kv.v_pages.as_ptr(),
                    mtp_kv.k_scales.as_ptr(),
                    mtp_kv.v_scales.as_ptr(),
                    d_tbl,
                    self.scratch.qsa_sel_idx.as_ptr(),
                    self.scratch.qsa_sel_cnt.as_ptr(),
                    self.scratch.qsa_max_sel as i32,
                    seq_lens[bi] as i32,
                    self.nh as i32,
                    self.nh_kv as i32,
                    1.0 / (self.hd as f32).sqrt(),
                    1,
                    num_pages_i,
                    unsafe { self.scratch.attn_out.as_mut_ptr().add(bi * q_s) },
                )?;
            } else {
                k.attn_dkq256_fp8(
                    stream,
                    unsafe { self.scratch.q_tmp.as_ptr().add(bi * q_s) },
                    mtp_kv.k_pages.as_ptr(),
                    mtp_kv.v_pages.as_ptr(),
                    mtp_kv.k_scales.as_mut_ptr(),
                    mtp_kv.v_scales.as_ptr(),
                    d_tbl,
                    std::ptr::null(),
                    seq_lens[bi] as i32,
                    state_pool.page_size as i32,
                    self.nh as i32,
                    self.nh_kv as i32,
                    self.hd as i32,
                    1.0 / (self.hd as f32).sqrt(),
                    s_poses[bi] as i32,
                    1,
                    unsafe { self.scratch.attn_out.as_mut_ptr().add(bi * q_s) },
                )?;
            }
        }

        self.forward_post_attn(m, k, stream)?;

        run_hc_mix_opt(
            k,
            stream,
            &self.scratch.res_hc,
            &self.hc_head_norm,
            &self.hc_head_down,
            &self.hc_head_up,
            None,
            &mut self.scratch.xn,
            &mut self.scratch.lo,
            &mut self.scratch.hc_gate,
            &mut self.scratch.cur,
            None,
            self.n_embd as i32,
            self.hc as i32,
            m as i32,
            self.hp_eps,
            true,
        )?;

        if let Some(sh) = screened_head.as_deref_mut() {
            sh.screen(
                k,
                stream,
                self.scratch.cur.as_ptr(),
                logits_scratch.as_mut_ptr(),
                m,
            )?;
            sh.pick_and_rescore(
                k,
                stream,
                target_output,
                self.scratch.cur.as_ptr(),
                logits_scratch.as_ptr(),
                std::ptr::null_mut(),
                m,
            )?;
            k.head_argmax_512(
                stream,
                sh.d_hot_rows.as_ptr(),
                sh.d_rescored.as_ptr(),
                std::ptr::null(),
                std::ptr::null_mut(),
                self.scratch.d_draft_out.as_mut_ptr(),
                self.vocab_size as i32,
                m as i32,
            )?;
            self.scratch.d_draft_out.copy_slice_to_host(
                0,
                &mut self.scratch.h_draft_out.as_mut_slice()[..2 * m],
                stream,
            )?;
            stream.synchronize()?;
            self.scratch.meta_cursor = 0;

            let raw = self.scratch.h_draft_out.as_slice();
            let mut out = Vec::with_capacity(m);
            for bi in 0..m {
                let best_tok = raw[2 * bi];
                let best_prob = f32::from_bits(raw[2 * bi + 1]);
                if best_tok != eos_tok && best_prob >= 0.25 {
                    out.push(Some(best_tok));
                } else {
                    out.push(None);
                }
            }
            Ok(out)
        } else {
            stream.synchronize()?;
            self.scratch.meta_cursor = 0;
            Ok(vec![None; m])
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_tokens(
        &mut self,
        session_id: &str,
        anchor_tok: u32,
        pos0: usize,
        spec_k: usize,
        min_p: f32,
        eos_tok: u32,
        sampling: Option<&SamplingParams>,
        target_tok_embd: &HybridTensor,
        target_output: &HybridTensor,
        mut screened_head: Option<&mut ScreenedLmHead>,
        target_logits_dev: &mut DeviceBuffer<f32>,
        target_h_logits: &mut PinnedHostBuffer<f32>,
        mut grammar: Option<&mut CompiledGrammar>,
        vocab: &VocabBytes,
        state_pool: &mut SwarmStatePool,
        k: &HipKernels,
        stream: &HipStream,
    ) -> Result<MtpDraftResult, ModelError> {
        let spec_k = spec_k.min(7);
        if spec_k == 0 {
            return Ok(MtpDraftResult {
                tokens: Vec::new(),
                dists: None,
            });
        }
        let hc_dim = self.hc * self.n_embd;
        let saved_grammar_state = grammar.as_deref().map(|g| g.state());
        let adaptive_cum_stop = std::env::var("AIRIG_MTP_ADAPTIVE_STOP")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.50f32)
            .clamp(0.05, 0.99);
        let step_continue_floor = min_p.max(0.58);

        state_pool.align_mtp_kv(session_id, pos0, stream)?;
        let (recr_slot, sess_media_spans) = {
            let s = state_pool.get_session(session_id).unwrap();
            let spans = if s.media_spans.is_empty() {
                Vec::new()
            } else {
                s.media_spans.clone()
            };
            (s.recr_slot, spans)
        };

        // Fast Path A: Device-Chained Screened Greedy Drafting (`grammar.is_none()`, `temp <= 0`).
        // Reads round `s`'s input token directly from device `d_draft_tok[s - 1]` (zero H2D token
        // bounce), keeps proven `best_prob >= 0.58` stopping for rounds `0..3` (zero wasted rounds),
        // and gates bonus adaptive rounds `4..7` on cumulative path confidence (`cum_conf >= stop`).
        let use_chained_greedy = grammar.is_none()
            && sampling.is_none_or(|sp| sp.temperature <= 0.0)
            && screened_head.is_some();

        if use_chained_greedy {
            let sh = screened_head.as_deref_mut().unwrap();
            let mut drafts = Vec::with_capacity(spec_k);
            let mut cum_conf = 1.0f32;

            for s in 0..spec_k {
                if s == 0 {
                    self.scratch.res_hc.copy_slice_from_device(
                        0,
                        &state_pool.recr_slots[recr_slot].mtp_pending_h,
                        0,
                        hc_dim,
                        stream,
                    )?;
                }
                let (pids, poffs, s_pos) = state_pool.prepare_mtp_append(session_id, 1, stream)?;
                let (mtp_pages, mtp_seq_len) = {
                    let st = state_pool.get_session(session_id).unwrap();
                    (st.mtp_kv_pages.clone(), st.mtp_seq_len)
                };
                let qsa_tail_ptr = if state_pool.mtp_kv_layer.has_qsa {
                    if s == 0 {
                        unsafe {
                            state_pool.recr_slots[recr_slot]
                                .qsa_k_tail
                                .as_mut_ptr()
                                .add(state_pool.n_attn_layers * 384)
                        }
                    } else {
                        self.scratch.qsa_tentative_tail.as_mut_ptr()
                    }
                } else {
                    std::ptr::null_mut()
                };
                let d_tok_ov = if s == 0 {
                    None
                } else {
                    Some(unsafe { self.scratch.d_draft_tok.as_ptr().add(s - 1) })
                };
                self.forward_layer_ex(
                    &[anchor_tok],
                    d_tok_ov,
                    &[s_pos as i32],
                    &pids,
                    &poffs,
                    &mtp_pages,
                    mtp_seq_len,
                    s_pos,
                    qsa_tail_ptr,
                    target_tok_embd,
                    state_pool,
                    k,
                    stream,
                    false,
                    &sess_media_spans,
                    &[],
                )?;
                if s == 0 && spec_k > 1 && state_pool.mtp_kv_layer.has_qsa {
                    self.scratch.qsa_tentative_tail.copy_slice_from_device(
                        0,
                        &state_pool.recr_slots[recr_slot].qsa_k_tail,
                        state_pool.n_attn_layers * 384,
                        384,
                        stream,
                    )?;
                }
                run_hc_mix_opt(
                    k,
                    stream,
                    &self.scratch.res_hc,
                    &self.hc_head_norm,
                    &self.hc_head_down,
                    &self.hc_head_up,
                    None,
                    &mut self.scratch.xn,
                    &mut self.scratch.lo,
                    &mut self.scratch.hc_gate,
                    &mut self.scratch.cur,
                    None,
                    self.n_embd as i32,
                    self.hc as i32,
                    1,
                    self.hp_eps,
                    true,
                )?;
                sh.screen(
                    k,
                    stream,
                    self.scratch.cur.as_ptr(),
                    target_logits_dev.as_mut_ptr(),
                    1,
                )?;
                sh.pick_and_rescore(
                    k,
                    stream,
                    target_output,
                    self.scratch.cur.as_ptr(),
                    target_logits_dev.as_ptr(),
                    std::ptr::null_mut(),
                    1,
                )?;
                k.head_argmax_512(
                    stream,
                    sh.d_hot_rows.as_ptr(),
                    sh.d_rescored.as_ptr(),
                    std::ptr::null(),
                    unsafe { self.scratch.d_draft_tok.as_mut_ptr().add(s) },
                    unsafe { self.scratch.d_draft_out.as_mut_ptr().add(2 * s) },
                    self.vocab_size as i32,
                    1,
                )?;
                self.scratch.d_draft_out.copy_slice_to_host(
                    2 * s,
                    &mut self.scratch.h_draft_out.as_mut_slice()[2 * s..2 * s + 2],
                    stream,
                )?;
                self.scratch.draft_ev[s].record(stream)?;
                self.scratch.draft_ev[s].synchronize()?;
                self.scratch.meta_cursor = 0;

                let raw = &self.scratch.h_draft_out.as_slice()[2 * s..2 * s + 2];
                let best_tok = raw[0];
                let best_prob = f32::from_bits(raw[1]);
                let step_floor = if s == 0 { 0.25 } else { min_p };
                if best_tok == eos_tok || best_prob < step_floor {
                    break;
                }
                drafts.push(best_tok);
                cum_conf *= best_prob;

                if s + 1 < spec_k {
                    if s < 3 {
                        if best_prob < step_continue_floor {
                            break;
                        }
                    } else if !should_continue_adaptive_draft(
                        s,
                        spec_k,
                        best_prob,
                        cum_conf,
                        step_continue_floor.max(0.72),
                        adaptive_cum_stop,
                    ) {
                        break;
                    }
                }
            }

            state_pool.align_mtp_kv(session_id, pos0 + drafts.len().max(1), stream)?;
            return Ok(MtpDraftResult {
                tokens: drafts,
                dists: None,
            });
        }

        // Fast Path B: Coupled Top-K Stochastic Drafting (`temp > 0`, `grammar.is_none()`, `screened_head.is_some()`).
        // Samples each draft token `d_s ~ Q_s` from the exact top-K draft distribution and records `Q_s`
        // for exact bottom-up Block / Traversal Verification (`arXiv 2505.12398`).
        if grammar.is_none()
            && let Some(sp) = sampling.filter(|s| s.temperature > 0.0)
            && let Some(sh) = screened_head.as_deref_mut()
        {
            let mut drafts = Vec::with_capacity(spec_k);
            let mut dists = Vec::with_capacity(spec_k);
            let mut cur_tok = anchor_tok;
            let mut cum_conf = 1.0f32;
            let k_top = if sp.top_k == 0 {
                COUPLED_TOPK_MAX
            } else {
                sp.top_k.min(COUPLED_TOPK_MAX)
            };

            for step in 0..spec_k {
                if step == 0 {
                    self.scratch.res_hc.copy_slice_from_device(
                        0,
                        &state_pool.recr_slots[recr_slot].mtp_pending_h,
                        0,
                        hc_dim,
                        stream,
                    )?;
                }
                let (pids, poffs, s_pos) = state_pool.prepare_mtp_append(session_id, 1, stream)?;
                let (mtp_pages, mtp_seq_len) = {
                    let s = state_pool.get_session(session_id).unwrap();
                    (s.mtp_kv_pages.clone(), s.mtp_seq_len)
                };
                let qsa_tail_ptr = if state_pool.mtp_kv_layer.has_qsa {
                    if step == 0 {
                        unsafe {
                            state_pool.recr_slots[recr_slot]
                                .qsa_k_tail
                                .as_mut_ptr()
                                .add(state_pool.n_attn_layers * 384)
                        }
                    } else {
                        self.scratch.qsa_tentative_tail.as_mut_ptr()
                    }
                } else {
                    std::ptr::null_mut()
                };

                self.forward_layer(
                    &[cur_tok],
                    &[s_pos as i32],
                    &pids,
                    &poffs,
                    &mtp_pages,
                    mtp_seq_len,
                    s_pos,
                    qsa_tail_ptr,
                    target_tok_embd,
                    state_pool,
                    k,
                    stream,
                    false,
                    &sess_media_spans,
                    &[],
                )?;
                if step == 0 && spec_k > 1 && state_pool.mtp_kv_layer.has_qsa {
                    self.scratch.qsa_tentative_tail.copy_slice_from_device(
                        0,
                        &state_pool.recr_slots[recr_slot].qsa_k_tail,
                        state_pool.n_attn_layers * 384,
                        384,
                        stream,
                    )?;
                }
                run_hc_mix_opt(
                    k,
                    stream,
                    &self.scratch.res_hc,
                    &self.hc_head_norm,
                    &self.hc_head_down,
                    &self.hc_head_up,
                    None,
                    &mut self.scratch.xn,
                    &mut self.scratch.lo,
                    &mut self.scratch.hc_gate,
                    &mut self.scratch.cur,
                    None,
                    self.n_embd as i32,
                    self.hc as i32,
                    1,
                    self.hp_eps,
                    true,
                )?;
                sh.screen(
                    k,
                    stream,
                    self.scratch.cur.as_ptr(),
                    target_logits_dev.as_mut_ptr(),
                    1,
                )?;
                sh.pick_and_rescore(
                    k,
                    stream,
                    target_output,
                    self.scratch.cur.as_ptr(),
                    target_logits_dev.as_ptr(),
                    std::ptr::null_mut(),
                    1,
                )?;
                k.head_topk_512(
                    stream,
                    sh.d_hot_rows.as_ptr(),
                    sh.d_rescored.as_ptr(),
                    std::ptr::null(),
                    self.scratch.d_draft_topk_ids.as_mut_ptr(),
                    self.scratch.d_draft_topk_vals.as_mut_ptr(),
                    self.vocab_size as i32,
                    k_top as i32,
                    1,
                )?;
                self.scratch.d_draft_topk_ids.copy_slice_to_host(
                    0,
                    &mut self.scratch.h_draft_topk_ids.as_mut_slice()[..k_top],
                    stream,
                )?;
                self.scratch.d_draft_topk_vals.copy_slice_to_host(
                    0,
                    &mut self.scratch.h_draft_topk_vals.as_mut_slice()[..k_top],
                    stream,
                )?;
                stream.synchronize()?;
                self.scratch.meta_cursor = 0;

                let q_dist = TopKDist::from_topk_logits(
                    &self.scratch.h_draft_topk_ids.as_slice()[..k_top],
                    &self.scratch.h_draft_topk_vals.as_slice()[..k_top],
                    sp,
                    eos_tok,
                );
                let (d_tok, _d_prob) = q_dist.sample(next_u01());
                if d_tok == eos_tok {
                    break;
                }
                let p_top1 = q_dist.top1_prob();
                drafts.push(d_tok);
                dists.push(q_dist);
                cur_tok = d_tok;
                cum_conf *= p_top1;

                // Ancestor-only cumulative-confidence stopping preserves exactness of Traversal Verification.
                if !should_continue_adaptive_draft(
                    step,
                    spec_k,
                    p_top1,
                    cum_conf,
                    0.20,
                    adaptive_cum_stop * 0.70,
                ) {
                    break;
                }
            }

            state_pool.align_mtp_kv(session_id, pos0 + drafts.len().max(1), stream)?;
            return Ok(MtpDraftResult {
                tokens: drafts,
                dists: Some(dists),
            });
        }

        // Fallback Path C: Grammar-constrained or unscreened drafting.
        let mut drafts = Vec::with_capacity(spec_k);
        let mut cur_tok = anchor_tok;
        let mut cum_conf = 1.0f32;

        for step in 0..spec_k {
            if step == 0 {
                self.scratch.res_hc.copy_slice_from_device(
                    0,
                    &state_pool.recr_slots[recr_slot].mtp_pending_h,
                    0,
                    hc_dim,
                    stream,
                )?;
            }

            let (pids, poffs, s_pos) = state_pool.prepare_mtp_append(session_id, 1, stream)?;
            let (mtp_pages, mtp_seq_len) = {
                let s = state_pool.get_session(session_id).unwrap();
                (s.mtp_kv_pages.clone(), s.mtp_seq_len)
            };

            let qsa_tail_ptr = if state_pool.mtp_kv_layer.has_qsa {
                if step == 0 {
                    unsafe {
                        state_pool.recr_slots[recr_slot]
                            .qsa_k_tail
                            .as_mut_ptr()
                            .add(state_pool.n_attn_layers * 384)
                    }
                } else {
                    self.scratch.qsa_tentative_tail.as_mut_ptr()
                }
            } else {
                std::ptr::null_mut()
            };

            self.forward_layer(
                &[cur_tok],
                &[s_pos as i32],
                &pids,
                &poffs,
                &mtp_pages,
                mtp_seq_len,
                s_pos,
                qsa_tail_ptr,
                target_tok_embd,
                state_pool,
                k,
                stream,
                false,
                &sess_media_spans,
                &[],
            )?;

            if step == 0 && spec_k > 1 && state_pool.mtp_kv_layer.has_qsa {
                self.scratch.qsa_tentative_tail.copy_slice_from_device(
                    0,
                    &state_pool.recr_slots[recr_slot].qsa_k_tail,
                    state_pool.n_attn_layers * 384,
                    384,
                    stream,
                )?;
            }

            run_hc_mix_opt(
                k,
                stream,
                &self.scratch.res_hc,
                &self.hc_head_norm,
                &self.hc_head_down,
                &self.hc_head_up,
                None,
                &mut self.scratch.xn,
                &mut self.scratch.lo,
                &mut self.scratch.hc_gate,
                &mut self.scratch.cur,
                None,
                self.n_embd as i32,
                self.hc as i32,
                1,
                self.hp_eps,
                true,
            )?;

            if let Some(sh) = screened_head.as_deref_mut() {
                sh.screen(
                    k,
                    stream,
                    self.scratch.cur.as_ptr(),
                    target_logits_dev.as_mut_ptr(),
                    1,
                )?;
                sh.pick_and_rescore(
                    k,
                    stream,
                    target_output,
                    self.scratch.cur.as_ptr(),
                    target_logits_dev.as_ptr(),
                    target_logits_dev.as_mut_ptr(),
                    1,
                )?;
            } else {
                k.gemm_quant(
                    stream,
                    target_output.as_u8_ptr(),
                    self.scratch.cur.as_ptr(),
                    target_logits_dev.as_mut_ptr(),
                    self.vocab_size as i32,
                    self.n_embd as i32,
                    target_output.qt,
                    1,
                )?;
            }
            target_logits_dev.copy_slice_to_host(
                0,
                &mut target_h_logits.as_mut_slice()[..self.vocab_size],
                stream,
            )?;
            stream.synchronize()?;
            self.scratch.meta_cursor = 0;

            let row = &mut target_h_logits.as_mut_slice()[..self.vocab_size];
            if let Some(g) = grammar.as_deref_mut() {
                g.apply_logit_mask(vocab, row);
            }
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in row.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            if !best_v.is_finite() {
                break;
            }
            let mut sum_exp = 0.0f32;
            for &v in row.iter() {
                if v.is_finite() {
                    sum_exp += (v - best_v).exp();
                }
            }
            let best_prob = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
            let best_tok = best_i as u32;

            let step_floor = if step == 0 { 0.25 } else { min_p };
            if best_tok == eos_tok || best_prob < step_floor {
                break;
            }
            drafts.push(best_tok);
            cur_tok = best_tok;
            cum_conf *= best_prob;

            if let Some(g) = grammar.as_deref_mut()
                && (!g.advance_token(vocab, best_tok) || g.is_finished())
            {
                break;
            }
            if step + 1 < spec_k {
                if step < 3 {
                    if best_prob < step_continue_floor {
                        break;
                    }
                } else if !should_continue_adaptive_draft(
                    step,
                    spec_k,
                    best_prob,
                    cum_conf,
                    step_continue_floor.max(0.72),
                    adaptive_cum_stop,
                ) {
                    break;
                }
            }
        }

        state_pool.align_mtp_kv(session_id, pos0 + drafts.len().max(1), stream)?;
        if let (Some(g), Some(st)) = (grammar, saved_grammar_state) {
            g.set_state(st);
        }
        Ok(MtpDraftResult {
            tokens: drafts,
            dists: None,
        })
    }
}
