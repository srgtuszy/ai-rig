use crate::common::{GpuTensor, ModelError, ReapLayerProfile, build_think_token_mask};
use crate::lora::{GpuLoraPair, GpuLoraRegistry, LayerLoraSlots};
use crate::qwen4exp::{BatchPrefillReq, EngineConfig, EngineStats, GenerationStats, SamplingParams, SwarmStepItem, SwarmStepOutput};
use airig_cpu::{
    ExpertRankEntry, PinnedPool, load_expert_rank_table, load_expert_rank_table_header,
    moe_ffn_cpu_missed_ext_clamped, moe_ffn_cpu_sparse_compact_with_host_clamped,
    save_expert_rank_table,
};
use airig_gguf::{
    BpeTokenizer, GgufModelSet, Glm5NextHyperParams, QuantType, TensorRef, resolve_data_home,
};
use airig_grammar::{CompiledGrammar, VocabBytes};
use airig_hip::{
    DeviceBuffer, HipContext, HipError, HipEvent, HipKernels, HipStream, PinnedHostBuffer,
};
use airig_scheduler::MlaSwarmStatePool;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const CPU_MOE_MAX_T: usize = 64;
const COLD_MOE_SLOTS: usize = 16;
const INDEXER_CHUNK_T: usize = 64;
const MAX_BATCH_SEQS: usize = 16;

struct MultiSeqTrunkItem<'a> {
    session_id: &'a str,
    tokens: &'a [u32],
    snap_off: Option<usize>,
}

struct GlmGpuMoeWeights {
    gate: GpuTensor,
    up: GpuTensor,
    down: GpuTensor,
    exp_to_slot: DeviceBuffer<i32>,
    exp_to_slot_host: Vec<i32>,
    slot_to_exp: Vec<u16>,
    slot_ref: Vec<u8>,
    slot_stamp: Vec<u64>,
    miss_hits: Vec<u16>,
    decode_steps: u64,
    clock_hand: usize,
    cur_stamp: u64,
    gate_exp_stride: usize,
    up_exp_stride: usize,
    down_exp_stride: usize,
}

impl GlmGpuMoeWeights {
    fn alloc_victims(&mut self, count: usize) -> Vec<usize> {
        let k_res = self.slot_to_exp.len();
        let stamp = self.cur_stamp;
        let mut victims = Vec::with_capacity(count);
        while victims.len() < count {
            let mut spins = 0usize;
            loop {
                let h = self.clock_hand;
                self.clock_hand += 1;
                if self.clock_hand == k_res {
                    self.clock_hand = 0;
                }
                spins += 1;
                if self.slot_ref[h] == 255 && spins <= k_res * 4 {
                    continue;
                }
                if self.slot_stamp[h] == stamp && spins <= k_res * 6 {
                    continue;
                }
                if self.slot_ref[h] > 0 && self.slot_ref[h] < 255 {
                    self.slot_ref[h] -= 1;
                    continue;
                }
                self.slot_stamp[h] = stamp;
                self.slot_ref[h] = 1;
                victims.push(h);
                break;
            }
        }
        victims
    }
}

#[derive(Clone, Copy)]
struct GlmCpuMoeRef {
    qt_gate: QuantType,
    w_gate_ptr: usize,
    w_gate_len: usize,
    qt_up: QuantType,
    w_up_ptr: usize,
    w_up_len: usize,
    qt_down: QuantType,
    w_down_ptr: usize,
    w_down_len: usize,
}

unsafe impl Send for GlmCpuMoeRef {}
unsafe impl Sync for GlmCpuMoeRef {}

impl GlmCpuMoeRef {
    fn from_trefs(g: &TensorRef<'_>, u: &TensorRef<'_>, d: &TensorRef<'_>) -> Self {
        let gb = g.as_bytes();
        let ub = u.as_bytes();
        let db = d.as_bytes();
        Self {
            qt_gate: g.desc.quant,
            w_gate_ptr: gb.as_ptr() as usize,
            w_gate_len: gb.len(),
            qt_up: u.desc.quant,
            w_up_ptr: ub.as_ptr() as usize,
            w_up_len: ub.len(),
            qt_down: d.desc.quant,
            w_down_ptr: db.as_ptr() as usize,
            w_down_len: db.len(),
        }
    }

    fn gate_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.w_gate_ptr as *const u8, self.w_gate_len) }
    }

    fn up_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.w_up_ptr as *const u8, self.w_up_len) }
    }

    fn down_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.w_down_ptr as *const u8, self.w_down_len) }
    }
}

struct GlmCalibStats {
    counts: Vec<[u64; 512]>,
    weights: Vec<[f64; 512]>,
    think_weights: Vec<[f64; 512]>,
    think_mask: Vec<bool>,
}

struct GlmKdaWeights {
    kda_idx: usize,
    wq: GpuTensor,
    wk: GpuTensor,
    wv: GpuTensor,
    wo: GpuTensor,
    conv_q: GpuTensor,
    conv_k: GpuTensor,
    conv_v: GpuTensor,
    ssm_f_a: GpuTensor,
    ssm_f_b: GpuTensor,
    ssm_dt: GpuTensor,
    ssm_a: GpuTensor,
    ssm_beta: GpuTensor,
    ssm_g_a: GpuTensor,
    ssm_g_b: GpuTensor,
    ssm_norm: GpuTensor,
}

impl GlmKdaWeights {
    fn byte_len(&self) -> usize {
        self.wq.buf.byte_len()
            + self.wk.buf.byte_len()
            + self.wv.buf.byte_len()
            + self.wo.buf.byte_len()
            + self.conv_q.buf.byte_len()
            + self.conv_k.buf.byte_len()
            + self.conv_v.buf.byte_len()
            + self.ssm_f_a.buf.byte_len()
            + self.ssm_f_b.buf.byte_len()
            + self.ssm_dt.buf.byte_len()
            + self.ssm_a.buf.byte_len()
            + self.ssm_beta.buf.byte_len()
            + self.ssm_g_a.buf.byte_len()
            + self.ssm_g_b.buf.byte_len()
            + self.ssm_norm.buf.byte_len()
    }
}

struct GlmIndexerWeights {
    attn_q_b: GpuTensor,
    attn_k: GpuTensor,
    k_norm_w: GpuTensor,
    k_norm_b: GpuTensor,
    proj: GpuTensor,
    kpool_ape: Option<GpuTensor>,
    kpool_gate: Option<GpuTensor>,
}

impl GlmIndexerWeights {
    fn byte_len(&self) -> usize {
        self.attn_q_b.buf.byte_len()
            + self.attn_k.buf.byte_len()
            + self.k_norm_w.buf.byte_len()
            + self.k_norm_b.buf.byte_len()
            + self.proj.buf.byte_len()
            + self.kpool_ape.as_ref().map_or(0, |t| t.buf.byte_len())
            + self.kpool_gate.as_ref().map_or(0, |t| t.buf.byte_len())
    }
}

struct GlmMlaWeights {
    mla_idx: usize,
    tail_slot: usize,
    q_a: GpuTensor,
    q_a_norm: GpuTensor,
    q_b: GpuTensor,
    kv_a_mqa: GpuTensor,
    kv_a_norm: GpuTensor,
    k_b: GpuTensor,
    v_b: GpuTensor,
    wo: GpuTensor,
    indexer: Option<GlmIndexerWeights>,
}

impl GlmMlaWeights {
    fn byte_len(&self) -> usize {
        self.q_a.buf.byte_len()
            + self.q_a_norm.buf.byte_len()
            + self.q_b.buf.byte_len()
            + self.kv_a_mqa.buf.byte_len()
            + self.kv_a_norm.buf.byte_len()
            + self.k_b.buf.byte_len()
            + self.v_b.buf.byte_len()
            + self.wo.buf.byte_len()
            + self.indexer.as_ref().map_or(0, |idx| idx.byte_len())
    }
}

enum GlmAttnWeights {
    Kda(GlmKdaWeights),
    Mla(GlmMlaWeights),
}

impl GlmAttnWeights {
    fn byte_len(&self) -> usize {
        match self {
            Self::Kda(w) => w.byte_len(),
            Self::Mla(w) => w.byte_len(),
        }
    }
}

enum GlmFfnWeights {
    Dense {
        gate: GpuTensor,
        up: GpuTensor,
        down: GpuTensor,
    },
    Moe {
        gate_inp: GpuTensor,
        exp_probs_b: GpuTensor,
        gate_shexp: GpuTensor,
        up_shexp: GpuTensor,
        down_shexp: GpuTensor,
        gpu_moe: Option<GlmGpuMoeWeights>,
        cpu_moe: GlmCpuMoeRef,
    },
}

struct GlmMhcWeights {
    hc_attn_fn: GpuTensor,
    hc_attn_scale: GpuTensor,
    hc_attn_base: GpuTensor,
    hc_ffn_fn: GpuTensor,
    hc_ffn_scale: GpuTensor,
    hc_ffn_base: GpuTensor,
}

impl GlmMhcWeights {
    fn byte_len(&self) -> usize {
        self.hc_attn_fn.buf.byte_len()
            + self.hc_attn_scale.buf.byte_len()
            + self.hc_attn_base.buf.byte_len()
            + self.hc_ffn_fn.buf.byte_len()
            + self.hc_ffn_scale.buf.byte_len()
            + self.hc_ffn_base.buf.byte_len()
    }
}

struct GlmLayerWeights {
    mhc: Option<GlmMhcWeights>,
    attn_norm: GpuTensor,
    ffn_norm: GpuTensor,
    attn: GlmAttnWeights,
    ffn: GlmFfnWeights,
}

struct GlmSpecSnapBuffers {
    max_snaps: usize,
    kda_slot_stride: usize,
    conv_slot_stride: usize,
    tail_slot_stride: usize,
    kda_snaps: DeviceBuffer<u16>,
    conv_snaps: DeviceBuffer<f32>,
    tail_ik_snaps: DeviceBuffer<f32>,
    tail_ig_snaps: DeviceBuffer<f32>,
}

impl GlmSpecSnapBuffers {
    fn alloc(
        max_snaps: usize,
        n_kda_layers: usize,
        kda_elems_per_layer: usize,
        conv_elems_per_layer: usize,
        n_tail_layers: usize,
        tail_elems_per_layer: usize,
    ) -> Result<Self, HipError> {
        let kda_slot_stride = (n_kda_layers * kda_elems_per_layer).max(16);
        let conv_slot_stride = (n_kda_layers * conv_elems_per_layer).max(16);
        let tail_slot_stride = (n_tail_layers * tail_elems_per_layer).max(16);
        Ok(Self {
            max_snaps,
            kda_slot_stride,
            conv_slot_stride,
            tail_slot_stride,
            kda_snaps: DeviceBuffer::alloc(max_snaps * kda_slot_stride)?,
            conv_snaps: DeviceBuffer::alloc(max_snaps * conv_slot_stride)?,
            tail_ik_snaps: DeviceBuffer::alloc(max_snaps * tail_slot_stride)?,
            tail_ig_snaps: DeviceBuffer::alloc(max_snaps * tail_slot_stride)?,
        })
    }

    fn byte_len(&self) -> usize {
        self.kda_snaps.byte_len()
            + self.conv_snaps.byte_len()
            + self.tail_ik_snaps.byte_len()
            + self.tail_ig_snaps.byte_len()
    }
}

struct GlmColdMoeGpu {
    hdr_bytes: usize,
    slot_cap_bytes: usize,
    work1_alias_off: usize,
    buf0: DeviceBuffer<u8>,
    extra_bufs: Option<Vec<DeviceBuffer<u8>>>,
    h2d_stream: HipStream,
    cur_d2h_stream: HipStream,
    cur_ready_ev: HipEvent,
    cur_d2h_ev: HipEvent,
    h2d_ev: [HipEvent; COLD_MOE_SLOTS],
    comp_ev: [HipEvent; COLD_MOE_SLOTS],
    slot_used: [bool; COLD_MOE_SLOTS],
    packer_pool: PinnedPool,
}

impl GlmColdMoeGpu {
    fn alloc(
        expert_count: usize,
        layer_exp_bytes: &[(usize, usize, usize, usize)],
        staging_bytes: usize,
        kda_snaps_bytes: usize,
        work1_bytes: usize,
        work1_alias_off: usize,
        need_cold_slots: bool,
    ) -> Result<Self, HipError> {
        let mut max_sum_eb = 1usize;
        for &(_, _, _, sum_eb) in layer_exp_bytes {
            max_sum_eb = max_sum_eb.max(sum_eb);
        }
        let hdr_bytes = (expert_count * 4).div_ceil(256) * 256;
        let q_staging = staging_bytes / COLD_MOE_SLOTS;
        let batch_exps = ((28 * 1024 * 1024usize)
            .min(q_staging)
            .saturating_sub(hdr_bytes)
            / max_sum_eb)
            .max(1);
        let slot_bytes = (hdr_bytes + batch_exps * max_sum_eb).div_ceil(256) * 256;
        let can_alias = !need_cold_slots
            || (kda_snaps_bytes >= 10 * slot_bytes
                && work1_bytes.saturating_sub(work1_alias_off) >= 6 * slot_bytes);
        let (buf0, extra_bufs) = if can_alias {
            (DeviceBuffer::alloc(16)?, None)
        } else {
            let mut v = Vec::with_capacity(COLD_MOE_SLOTS - 1);
            for _ in 0..(COLD_MOE_SLOTS - 1) {
                v.push(DeviceBuffer::alloc(slot_bytes)?);
            }
            (DeviceBuffer::alloc(slot_bytes)?, Some(v))
        };
        let mut h2d_v = Vec::with_capacity(COLD_MOE_SLOTS);
        let mut comp_v = Vec::with_capacity(COLD_MOE_SLOTS);
        for _ in 0..COLD_MOE_SLOTS {
            h2d_v.push(HipEvent::new_disable_timing()?);
            comp_v.push(HipEvent::new_disable_timing()?);
        }
        Ok(Self {
            hdr_bytes,
            slot_cap_bytes: slot_bytes,
            work1_alias_off,
            buf0,
            extra_bufs,
            h2d_stream: HipStream::new_non_blocking()?,
            cur_d2h_stream: HipStream::new_non_blocking()?,
            cur_ready_ev: HipEvent::new_disable_timing()?,
            cur_d2h_ev: HipEvent::new_disable_timing()?,
            h2d_ev: h2d_v.try_into().ok().unwrap(),
            comp_ev: comp_v.try_into().ok().unwrap(),
            slot_used: [false; COLD_MOE_SLOTS],
            packer_pool: PinnedPool::new(&[14, 15]),
        })
    }

    fn byte_len(&self) -> usize {
        self.buf0.byte_len()
            + self
                .extra_bufs
                .as_ref()
                .map_or(0, |a| a.iter().map(|b| b.byte_len()).sum())
    }

    fn sync_h2d(&mut self) -> Result<(), HipError> {
        for s in 0..COLD_MOE_SLOTS {
            if self.slot_used[s] {
                self.h2d_ev[s].synchronize()?;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HeadOutMode {
    Greedy,
    TopK(usize),
    FullLogits,
}

impl HeadOutMode {
    fn for_single(vocab_size: usize, temperature: f32, top_k: usize, has_grammar: bool) -> Self {
        if has_grammar {
            Self::FullLogits
        } else if temperature > 0.0 {
            let k = if top_k == 0 {
                airig_hip::ops::TOPK_LOGITS_MAX_K
            } else {
                top_k
            };
            if k <= airig_hip::ops::TOPK_LOGITS_MAX_K
                && vocab_size <= airig_hip::ops::TOPK_LOGITS_MAX_VOCAB
            {
                Self::TopK(k)
            } else {
                Self::FullLogits
            }
        } else {
            Self::Greedy
        }
    }

    fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::FullLogits, _) | (_, Self::FullLogits) => Self::FullLogits,
            (Self::TopK(a), Self::TopK(b)) => Self::TopK(a.max(b)),
            (Self::TopK(a), Self::Greedy) | (Self::Greedy, Self::TopK(a)) => Self::TopK(a),
            (Self::Greedy, Self::Greedy) => Self::Greedy,
        }
    }
}

struct GlmScratch {
    res_hc: DeviceBuffer<f32>,
    cur: DeviceBuffer<f32>,
    cur_norm: DeviceBuffer<f32>,
    sub_out: DeviceBuffer<f32>,
    work0: DeviceBuffer<f32>,
    work1: DeviceBuffer<f32>,
    hc_mixes: DeviceBuffer<f32>,
    hc_post: DeviceBuffer<f32>,
    hc_comb: DeviceBuffer<f32>,
    lo: DeviceBuffer<f32>,
    beta: DeviceBuffer<f32>,
    qr: DeviceBuffer<f32>,
    q_pe: DeviceBuffer<f32>,
    kv_mqa_raw: DeviceBuffer<f32>,
    kv_cmpr: DeviceBuffer<f32>,
    iq: DeviceBuffer<f32>,
    ik: DeviceBuffer<f32>,
    ig: DeviceBuffer<f32>,
    iw: DeviceBuffer<f32>,
    score_stride: usize,
    scores: DeviceBuffer<f32>,
    max_sel: usize,
    sel_indices: DeviceBuffer<i32>,
    sel_counts: DeviceBuffer<i32>,
    router_logits: DeviceBuffer<f32>,
    top_idx: DeviceBuffer<i32>,
    top_wts: DeviceBuffer<f32>,
    act_slots: DeviceBuffer<i32>,
    bkt_offs: DeviceBuffer<i32>,
    bkt_assigns: DeviceBuffer<i32>,
    d_n_act: DeviceBuffer<i32>,
    d_miss: DeviceBuffer<i32>,
    moe_out_tmp: DeviceBuffer<f32>,
    d_meta: DeviceBuffer<i32>,
    h_meta: PinnedHostBuffer<i32>,
    max_out_logits: usize,
    logits: DeviceBuffer<f32>,
    argmax_out: DeviceBuffer<i32>,
    d_topk_ids: DeviceBuffer<i32>,
    d_topk_vals: DeviceBuffer<f32>,
    d_pen_ids: DeviceBuffer<u32>,
    d_pen_cnts: DeviceBuffer<u32>,
    h_top_idx: PinnedHostBuffer<i32>,
    h_top_wts: PinnedHostBuffer<f32>,
    h_cur: PinnedHostBuffer<f32>,
    h_cpu_moe: [PinnedHostBuffer<f32>; 2],
    h_sparse_toks: [PinnedHostBuffer<i32>; 2],
    h_sparse_out: [PinnedHostBuffer<f32>; 2],
    h_moe_xfer: PinnedHostBuffer<u32>,
    h_argmax: PinnedHostBuffer<i32>,
    h_topk_ids: PinnedHostBuffer<i32>,
    h_topk_vals: PinnedHostBuffer<f32>,
    h_logits: PinnedHostBuffer<f32>,
    h_pen_ids: PinnedHostBuffer<u32>,
    h_pen_cnts: PinnedHostBuffer<u32>,
}

impl GlmScratch {
    fn alloc(
        hp: &Glm5NextHyperParams,
        max_t: usize,
        max_kv_pages: usize,
        page_size: usize,
    ) -> Result<Self, ModelError> {
        let hc_dim = hp.hc_count * hp.n_embd;
        let hc_mix_dim = ((2 + hp.hc_count) * hp.hc_count).max(hp.n_head);
        let kda_d = hp.n_head * hp.kda_head_dim;
        let q_abs_dim = hp.n_head * hp.kv_lora_rank;
        let work0_cols = q_abs_dim
            .max(hp.n_head * hp.key_length_mla)
            .max(hp.expert_used_count * hp.n_ff_exp)
            .max(4 * kda_d);
        let work1_cols = q_abs_dim
            .max(3 * kda_d)
            .max(hp.n_head * hp.key_length_mla)
            .max(2 * hp.n_ff_shexp + hp.n_embd);

        let top_k_pools = (hp.indexer_top_k / hp.indexer_kpool).max(1);
        let tail_res = if hp.indexer_select_tail {
            hp.indexer_kpool.saturating_sub(1)
        } else {
            0
        };
        let max_sel = top_k_pools * hp.indexer_kpool + tail_res;
        let has_shared_idx = hp
            .is_indexer_full
            .iter()
            .take(hp.trunk_block_count)
            .any(|&f| !f);
        let sel_rows = if has_shared_idx { max_t } else { INDEXER_CHUNK_T };
        let items_per_page = (page_size / hp.indexer_kpool).max(1);
        let score_stride = (max_kv_pages * items_per_page)
            .max(top_k_pools * 2)
            .max(hp.indexer_top_k * 2)
            .max(64);
        let max_out_logits = 16usize;
        let meta_cap = 4 * max_t + 32 * max_kv_pages.max(64);
        let xfer_len = 1 + 2 * CPU_MOE_MAX_T * hp.expert_used_count;
        let sparse_cap = max_t.max(128);

        let max_exp = hp
            .layer_expert_counts
            .iter()
            .copied()
            .max()
            .unwrap_or(hp.expert_count)
            .max(hp.expert_count);

        Ok(Self {
            res_hc: DeviceBuffer::alloc(max_t * hc_dim)?,
            cur: DeviceBuffer::alloc(max_t * hp.n_embd)?,
            cur_norm: DeviceBuffer::alloc(max_t * hp.n_embd)?,
            sub_out: DeviceBuffer::alloc(max_t * hp.n_embd)?,
            work0: DeviceBuffer::alloc(max_t * work0_cols)?,
            work1: DeviceBuffer::alloc(max_t * work1_cols)?,
            hc_mixes: DeviceBuffer::alloc(max_t * hc_mix_dim)?,
            hc_post: DeviceBuffer::alloc(max_t * hp.hc_count)?,
            hc_comb: DeviceBuffer::alloc(max_t * hp.hc_count * hp.hc_count)?,
            lo: DeviceBuffer::alloc(max_t * 128)?,
            beta: DeviceBuffer::alloc(max_t * hp.n_head)?,
            qr: DeviceBuffer::alloc(max_t * hp.q_lora_rank)?,
            q_pe: DeviceBuffer::alloc((max_t * hp.n_head * hp.rope_dim_count).max(16))?,
            kv_mqa_raw: DeviceBuffer::alloc(
                if hp.rope_dim_count > 0 {
                    max_t * (hp.kv_lora_rank + hp.rope_dim_count)
                } else {
                    16
                },
            )?,
            kv_cmpr: DeviceBuffer::alloc(max_t * hp.kv_lora_rank)?,
            iq: DeviceBuffer::alloc(max_t * hp.indexer_n_head * hp.indexer_head_size)?,
            ik: DeviceBuffer::alloc(max_t * hp.indexer_head_size)?,
            ig: DeviceBuffer::alloc(max_t * hp.indexer_head_size)?,
            iw: DeviceBuffer::alloc(max_t * hp.indexer_n_head)?,
            score_stride,
            scores: DeviceBuffer::alloc(INDEXER_CHUNK_T * score_stride)?,
            max_sel,
            sel_indices: DeviceBuffer::alloc(sel_rows * max_sel)?,
            sel_counts: DeviceBuffer::alloc(sel_rows)?,
            router_logits: DeviceBuffer::alloc(max_t * max_exp)?,
            top_idx: DeviceBuffer::alloc(max_t * hp.expert_used_count)?,
            top_wts: DeviceBuffer::alloc(max_t * hp.expert_used_count)?,
            act_slots: DeviceBuffer::alloc(max_exp.max(512))?,
            bkt_offs: DeviceBuffer::alloc(max_exp.max(512) + 1)?,
            bkt_assigns: DeviceBuffer::alloc(max_t * hp.expert_used_count)?,
            d_n_act: DeviceBuffer::alloc(1)?,
            d_miss: DeviceBuffer::alloc(1)?,
            moe_out_tmp: DeviceBuffer::alloc(CPU_MOE_MAX_T * hp.expert_used_count * hp.n_embd)?,
            d_meta: DeviceBuffer::alloc(meta_cap)?,
            h_meta: PinnedHostBuffer::alloc(meta_cap)?,
            max_out_logits,
            logits: DeviceBuffer::alloc(max_out_logits * hp.vocab_size)?,
            argmax_out: DeviceBuffer::alloc(max_out_logits)?,
            d_topk_ids: DeviceBuffer::alloc(max_out_logits * airig_hip::ops::TOPK_LOGITS_MAX_K)?,
            d_topk_vals: DeviceBuffer::alloc(max_out_logits * airig_hip::ops::TOPK_LOGITS_MAX_K)?,
            d_pen_ids: DeviceBuffer::alloc(max_out_logits * 1024)?,
            d_pen_cnts: DeviceBuffer::alloc(max_out_logits * 1024)?,
            h_top_idx: PinnedHostBuffer::alloc(max_t * hp.expert_used_count)?,
            h_top_wts: PinnedHostBuffer::alloc(max_t * hp.expert_used_count)?,
            h_cur: PinnedHostBuffer::alloc(max_t * hp.n_embd)?,
            h_cpu_moe: [
                PinnedHostBuffer::alloc(CPU_MOE_MAX_T * hp.n_embd)?,
                PinnedHostBuffer::alloc(CPU_MOE_MAX_T * hp.n_embd)?,
            ],
            h_sparse_toks: [
                PinnedHostBuffer::alloc(sparse_cap)?,
                PinnedHostBuffer::alloc(sparse_cap)?,
            ],
            h_sparse_out: [
                PinnedHostBuffer::alloc(sparse_cap * hp.n_embd)?,
                PinnedHostBuffer::alloc(sparse_cap * hp.n_embd)?,
            ],
            h_moe_xfer: PinnedHostBuffer::alloc(xfer_len)?,
            h_argmax: PinnedHostBuffer::alloc(max_out_logits)?,
            h_topk_ids: PinnedHostBuffer::alloc(max_out_logits * airig_hip::ops::TOPK_LOGITS_MAX_K)?,
            h_topk_vals: PinnedHostBuffer::alloc(max_out_logits * airig_hip::ops::TOPK_LOGITS_MAX_K)?,
            h_logits: PinnedHostBuffer::alloc(max_out_logits * hp.vocab_size)?,
            h_pen_ids: PinnedHostBuffer::alloc(max_out_logits * 1024)?,
            h_pen_cnts: PinnedHostBuffer::alloc(max_out_logits * 1024)?,
        })
    }

    fn vram_byte_len(&self) -> usize {
        self.res_hc.byte_len()
            + self.cur.byte_len()
            + self.cur_norm.byte_len()
            + self.sub_out.byte_len()
            + self.work0.byte_len()
            + self.work1.byte_len()
            + self.hc_mixes.byte_len()
            + self.hc_post.byte_len()
            + self.hc_comb.byte_len()
            + self.lo.byte_len()
            + self.beta.byte_len()
            + self.qr.byte_len()
            + self.q_pe.byte_len()
            + self.kv_mqa_raw.byte_len()
            + self.kv_cmpr.byte_len()
            + self.iq.byte_len()
            + self.ik.byte_len()
            + self.ig.byte_len()
            + self.iw.byte_len()
            + self.scores.byte_len()
            + self.sel_indices.byte_len()
            + self.sel_counts.byte_len()
            + self.router_logits.byte_len()
            + self.top_idx.byte_len()
            + self.top_wts.byte_len()
            + self.moe_out_tmp.byte_len()
            + self.d_meta.byte_len()
            + self.logits.byte_len()
    }
}

struct GlmMtpEngine {
    enorm: GpuTensor,
    hnorm: GpuTensor,
    fc_embd: GpuTensor,
    fc_hidden: GpuTensor,
    attn_norm: GpuTensor,
    mla: GlmMlaWeights,
    ffn_norm: GpuTensor,
    ffn_gate_inp: GpuTensor,
    exp_probs_b: GpuTensor,
    moe_gate: GpuTensor,
    moe_up: GpuTensor,
    moe_down: GpuTensor,
    moe_gate_stride: usize,
    moe_up_stride: usize,
    moe_down_stride: usize,
    all_gpu_e2s: DeviceBuffer<i32>,
    ffn_gate_shexp: GpuTensor,
    ffn_up_shexp: GpuTensor,
    ffn_down_shexp: GpuTensor,
    shared_head_norm: Option<GpuTensor>,
    swiglu_clamp_exp: f32,
    swiglu_clamp_shexp: f32,
    tail_len: usize,
    // Small dedicated buffers for speculative drafting (dec_t = 1..2)
    step0_tail_ik: DeviceBuffer<f32>,
    step0_tail_ig: DeviceBuffer<f32>,
    d_tok_emb: DeviceBuffer<f32>,
    d_e_norm: DeviceBuffer<f32>,
    d_h_norm: DeviceBuffer<f32>,
    d_cur: DeviceBuffer<f32>,
    d_cur_norm: DeviceBuffer<f32>,
    d_inp_sa: DeviceBuffer<f32>,
    d_moe_hid: DeviceBuffer<f32>,
    d_moe_tmp: DeviceBuffer<f32>,
    d_shexp_g: DeviceBuffer<f32>,
    d_shexp_u: DeviceBuffer<f32>,
    d_meta: DeviceBuffer<i32>,
    h_meta: PinnedHostBuffer<i32>,
    meta_cursor: usize,
    d_argmax: DeviceBuffer<i32>,
    h_argmax: PinnedHostBuffer<i32>,
    total_vram_bytes: usize,
}

impl GlmMtpEngine {
    fn load(
        gguf: &GgufModelSet,
        hp: &Glm5NextHyperParams,
        il: usize,
        tail_slot: usize,
        max_kv_pages: usize,
        staging: &mut PinnedHostBuffer<u8>,
        stream: &HipStream,
    ) -> Result<Self, ModelError> {
        let p = format!("blk.{il}");
        let enorm = GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.nextn.enorm.weight"))?, staging, stream)?;
        let hnorm = GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.nextn.hnorm.weight"))?, staging, stream)?;
        let eh_ref = gguf.req_tensor(&format!("{p}.nextn.eh_proj.weight"))?;
        let (fc_embd, fc_hidden) = upload_split_eh_proj(&eh_ref, staging, stream)?;
        let attn_norm = GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_norm.weight"))?, staging, stream)?;
        let mtp_has_idx = gguf.tensor(&format!("{p}.indexer.attn_q_b.weight")).is_some()
            || gguf.tensor(&format!("{p}.indexer.wq_b.weight")).is_some();
        let mla = load_mla_weights(gguf, hp, il, tail_slot, tail_slot, mtp_has_idx, staging, stream)?;
        let ffn_norm = GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.ffn_norm.weight"))?, staging, stream)?;
        let ffn_gate_inp = GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.ffn_gate_inp.weight"))?, staging, stream)?;
        let exp_probs_b = upload_any_staged(
            gguf,
            &[
                &format!("{p}.exp_probs_b.bias"),
                &format!("{p}.exp_probs_b.weight"),
                &format!("{p}.exp_probs_b"),
            ],
            staging,
            stream,
        )?;
        let moe_gate = GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.ffn_gate_exps.weight"))?, staging, stream)?;
        let moe_up = GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.ffn_up_exps.weight"))?, staging, stream)?;
        let moe_down = GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.ffn_down_exps.weight"))?, staging, stream)?;
        let moe_gate_stride = hp.n_ff_exp * moe_gate.qt.row_bytes(hp.n_embd);
        let moe_up_stride = hp.n_ff_exp * moe_up.qt.row_bytes(hp.n_embd);
        let moe_down_stride = hp.n_embd * moe_down.qt.row_bytes(hp.n_ff_exp);
        let mtp_n_exp = ffn_gate_inp.ne1;
        let e2s_vec: Vec<i32> = (0..mtp_n_exp as i32).collect();
        let all_gpu_e2s = DeviceBuffer::from_slice(&e2s_vec, stream)?;

        let ffn_gate_shexp = GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.ffn_gate_shexp.weight"))?, staging, stream)?;
        let ffn_up_shexp = GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.ffn_up_shexp.weight"))?, staging, stream)?;
        let ffn_down_shexp = GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.ffn_down_shexp.weight"))?, staging, stream)?;
        let shared_head_norm = gguf
            .tensor(&format!("{p}.nextn.shared_head_norm.weight"))
            .or_else(|| gguf.tensor(&format!("{p}.shared_head.norm.weight")))
            .map(|tr| GpuTensor::upload_staged(&tr, staging, stream))
            .transpose()?;

        let tail_len = hp.indexer_kpool.saturating_sub(1) * hp.indexer_head_size;
        let meta_cap = 4 * MAX_BATCH_SEQS * 2048 + MAX_BATCH_SEQS * max_kv_pages.max(64);
        let step0_tail_ik = DeviceBuffer::alloc((MAX_BATCH_SEQS * tail_len).max(16))?;
        let step0_tail_ig = DeviceBuffer::alloc((MAX_BATCH_SEQS * tail_len).max(16))?;
        let d_tok_emb = DeviceBuffer::alloc(hp.n_embd)?;
        let d_e_norm = DeviceBuffer::alloc(hp.n_embd)?;
        let d_h_norm = DeviceBuffer::alloc(hp.n_embd)?;
        let d_cur = DeviceBuffer::alloc(hp.n_embd)?;
        let d_cur_norm = DeviceBuffer::alloc(hp.n_embd)?;
        let d_inp_sa = DeviceBuffer::alloc(hp.n_embd)?;
        let d_moe_hid = DeviceBuffer::alloc(hp.expert_used_count * hp.n_ff_exp)?;
        let d_moe_tmp = DeviceBuffer::alloc(hp.expert_used_count * hp.n_embd)?;
        let d_shexp_g = DeviceBuffer::alloc(hp.n_ff_shexp)?;
        let d_shexp_u = DeviceBuffer::alloc(hp.n_ff_shexp)?;
        let d_meta = DeviceBuffer::alloc(meta_cap)?;
        let h_meta = PinnedHostBuffer::alloc(meta_cap)?;
        let d_argmax = DeviceBuffer::alloc(1)?;
        let h_argmax = PinnedHostBuffer::alloc(1)?;

        let mut total_vram_bytes = enorm.buf.byte_len()
            + hnorm.buf.byte_len()
            + fc_embd.buf.byte_len()
            + fc_hidden.buf.byte_len()
            + attn_norm.buf.byte_len()
            + mla.byte_len()
            + ffn_norm.buf.byte_len()
            + ffn_gate_inp.buf.byte_len()
            + exp_probs_b.buf.byte_len()
            + moe_gate.buf.byte_len()
            + moe_up.buf.byte_len()
            + moe_down.buf.byte_len()
            + all_gpu_e2s.byte_len()
            + ffn_gate_shexp.buf.byte_len()
            + ffn_up_shexp.buf.byte_len()
            + ffn_down_shexp.buf.byte_len()
            + shared_head_norm.as_ref().map_or(0, |t| t.buf.byte_len())
            + step0_tail_ik.byte_len()
            + step0_tail_ig.byte_len()
            + d_tok_emb.byte_len()
            + d_e_norm.byte_len()
            + d_h_norm.byte_len()
            + d_cur.byte_len()
            + d_cur_norm.byte_len()
            + d_inp_sa.byte_len()
            + d_moe_hid.byte_len()
            + d_moe_tmp.byte_len()
            + d_shexp_g.byte_len()
            + d_shexp_u.byte_len()
            + d_meta.byte_len();
        let _ = &mut total_vram_bytes;

        Ok(Self {
            enorm,
            hnorm,
            fc_embd,
            fc_hidden,
            attn_norm,
            mla,
            ffn_norm,
            ffn_gate_inp,
            exp_probs_b,
            moe_gate,
            moe_up,
            moe_down,
            moe_gate_stride,
            moe_up_stride,
            moe_down_stride,
            all_gpu_e2s,
            ffn_gate_shexp,
            ffn_up_shexp,
            ffn_down_shexp,
            shared_head_norm,
            swiglu_clamp_exp: *hp.swiglu_clamp_exp.get(il).unwrap_or(&10.0),
            swiglu_clamp_shexp: *hp.swiglu_clamp_shexp.get(il).unwrap_or(&10.0),
            tail_len,
            step0_tail_ik,
            step0_tail_ig,
            d_tok_emb,
            d_e_norm,
            d_h_norm,
            d_cur,
            d_cur_norm,
            d_inp_sa,
            d_moe_hid,
            d_moe_tmp,
            d_shexp_g,
            d_shexp_u,
            d_meta,
            h_meta,
            meta_cursor: 0,
            d_argmax,
            h_argmax,
            total_vram_bytes,
        })
    }

    /// Populate `mtp_mla_layer` FP8 KV cache + `KPool` indexer cache + `kpool_tail[tail_slot]` for `tokens`.
    /// Uses trunk `scratch.work1` for temporaries so `scratch.work0` (holding trunk `h_nextn`) is untouched.
    #[allow(clippy::too_many_arguments)]
    fn append_kv_only(
        &mut self,
        session_id: &str,
        use_pending_h_for_row0: bool,
        h_tok_off: usize,
        tokens: &[u32],
        target_pos: usize,
        tok_embd: &GpuTensor,
        hp: &Glm5NextHyperParams,
        state_pool: &mut MlaSwarmStatePool,
        scratch: &mut GlmScratch,
        k: &HipKernels,
        stream: &HipStream,
    ) -> Result<(), ModelError> {
        let m = tokens.len();
        if m == 0 {
            return Ok(());
        }
        state_pool.truncate_mtp_kv(session_id, target_pos);
        let (pids_all, poffs_all, _) = state_pool.prepare_mtp_append(session_id, m, stream)?;
        let recr_slot = state_pool.get_session(session_id).unwrap().recr_slot;
        let max_chunk = (scratch.qr.len() / hp.q_lora_rank)
            .min(self.h_meta.as_slice().len() / 3)
            .max(1);
        let n_embd = hp.n_embd;
        let idx_k_dim = hp.indexer_head_size as i32;
        let kv_rank = hp.kv_lora_rank as i32;
        let pg_sz = state_pool.page_size as i32;
        let eps_rms = hp.rms_eps;
        let eps_ln = hp.ln_eps;

        let mut c0 = 0usize;
        while c0 < m {
            let cnt = (m - c0).min(max_chunk);
            let cur_pos = target_pos + c0;
            let meta_total = 3 * cnt;
            assert!(meta_total <= self.h_meta.as_slice().len());
            if self.meta_cursor + meta_total > self.h_meta.as_slice().len() {
                stream.synchronize()?;
                self.meta_cursor = 0;
            }
            let base_off = self.meta_cursor;
            self.meta_cursor += meta_total;
            {
                let hm = &mut self.h_meta.as_mut_slice()[base_off..base_off + meta_total];
                for (i, &t) in tokens[c0..c0 + cnt].iter().enumerate() {
                    hm[i] = t as i32;
                }
                hm[cnt..2 * cnt].copy_from_slice(&pids_all[c0..c0 + cnt]);
                hm[2 * cnt..3 * cnt].copy_from_slice(&poffs_all[c0..c0 + cnt]);
            }
            self.d_meta.copy_slice_from_host_slice(
                base_off,
                &self.h_meta.as_slice()[base_off..base_off + meta_total],
                stream,
            )?;
            let d_toks = unsafe { self.d_meta.as_ptr().add(base_off) };
            let d_pids = unsafe { d_toks.add(cnt) };
            let d_poffs = unsafe { d_toks.add(2 * cnt) };

            let w1 = scratch.work1.as_mut_ptr();
            let h_buf_ptr = scratch.work0.as_ptr();
            let emb_ptr = w1;
            let h_in_ptr = unsafe { w1.add(cnt * n_embd) };
            let en_ptr = unsafe { w1.add(2 * cnt * n_embd) };
            let hn_ptr = unsafe { w1.add(3 * cnt * n_embd) };

            if use_pending_h_for_row0 && c0 == 0 {
                let rptr = state_pool.recr_slots[recr_slot].mtp_pending_h.as_ptr();
                unsafe {
                    hip_copy_d2d_f32(h_in_ptr, rptr, n_embd, stream)?;
                    if cnt > 1 {
                        hip_copy_d2d_f32(
                            h_in_ptr.add(n_embd),
                            h_buf_ptr.add(h_tok_off * n_embd),
                            (cnt - 1) * n_embd,
                            stream,
                        )?;
                    }
                }
            } else {
                let src_row = if use_pending_h_for_row0 {
                    h_tok_off + c0 - 1
                } else {
                    h_tok_off + c0
                };
                unsafe {
                    hip_copy_d2d_f32(h_in_ptr, h_buf_ptr.add(src_row * n_embd), cnt * n_embd, stream)?;
                }
            }

            let cnt_u = cnt as u32;
            let cnt_i = cnt as i32;
            let n_embd_i = n_embd as i32;

            k.embed_gather(stream, tok_embd.as_u8_ptr(), d_toks, emb_ptr, n_embd_i, tok_embd.qt, cnt_i)?;
            k.rmsnorm_grouped(stream, emb_ptr, self.enorm.as_f32_ptr(), en_ptr, cnt_u, n_embd_i, 1, eps_rms)?;
            k.rmsnorm_grouped(stream, h_in_ptr, self.hnorm.as_f32_ptr(), hn_ptr, cnt_u, n_embd_i, 1, eps_rms)?;

            // Reuse scratch.cur / scratch.cur_norm (safe: work0 holds h_nextn, not cur!)
            k.gemm_quant(
                stream,
                self.fc_embd.as_u8_ptr(),
                en_ptr,
                scratch.cur.as_mut_ptr(),
                self.fc_embd.ne1 as i32,
                self.fc_embd.ne0 as i32,
                self.fc_embd.qt,
                cnt_u,
            )?;
            k.gemm_quant(
                stream,
                self.fc_hidden.as_u8_ptr(),
                hn_ptr,
                scratch.cur_norm.as_mut_ptr(),
                self.fc_hidden.ne1 as i32,
                self.fc_hidden.ne0 as i32,
                self.fc_hidden.qt,
                cnt_u,
            )?;
            k.add(
                stream,
                scratch.cur.as_ptr(),
                scratch.cur_norm.as_ptr(),
                scratch.cur.as_mut_ptr(),
                cnt_i * n_embd_i,
            )?;
            k.rmsnorm_grouped(
                stream,
                scratch.cur.as_ptr(),
                self.attn_norm.as_f32_ptr(),
                scratch.cur_norm.as_mut_ptr(),
                cnt_u,
                n_embd_i,
                1,
                eps_rms,
            )?;

            if hp.rope_dim_count > 0 {
                k.gemm_quant(
                    stream,
                    self.mla.kv_a_mqa.as_u8_ptr(),
                    scratch.cur_norm.as_ptr(),
                    scratch.kv_mqa_raw.as_mut_ptr(),
                    self.mla.kv_a_mqa.ne1 as i32,
                    self.mla.kv_a_mqa.ne0 as i32,
                    self.mla.kv_a_mqa.qt,
                    cnt_u,
                )?;
                k.mla_split_kv_rope_append(
                    stream,
                    scratch.kv_mqa_raw.as_ptr(),
                    scratch.kv_cmpr.as_mut_ptr(),
                    state_pool.mtp_mla_layer.k_pe_pages.as_mut_ptr(),
                    d_pids,
                    d_poffs,
                    kv_rank,
                    hp.rope_dim_count as i32,
                    pg_sz,
                    cur_pos as i32,
                    hp.rope_freq_base,
                    cnt_i,
                )?;
            } else {
                k.gemm_quant(
                    stream,
                    self.mla.kv_a_mqa.as_u8_ptr(),
                    scratch.cur_norm.as_ptr(),
                    scratch.kv_cmpr.as_mut_ptr(),
                    self.mla.kv_a_mqa.ne1 as i32,
                    self.mla.kv_a_mqa.ne0 as i32,
                    self.mla.kv_a_mqa.qt,
                    cnt_u,
                )?;
            }
            k.rmsnorm_grouped(
                stream,
                scratch.kv_cmpr.as_ptr(),
                self.mla.kv_a_norm.as_f32_ptr(),
                scratch.kv_cmpr.as_mut_ptr(),
                cnt_u,
                kv_rank,
                1,
                eps_rms,
            )?;
            k.mla_kv_fp8_append(
                stream,
                scratch.kv_cmpr.as_ptr(),
                state_pool.mtp_mla_layer.c_pages.as_mut_ptr(),
                state_pool.mtp_mla_layer.c_scales.as_mut_ptr(),
                d_pids,
                d_poffs,
                kv_rank,
                pg_sz,
                cnt_i,
            )?;

            if let Some(ref idx_w) = self.mla.indexer {
                k.gemm_quant(
                    stream,
                    idx_w.attn_k.as_u8_ptr(),
                    scratch.cur_norm.as_ptr(),
                    scratch.ik.as_mut_ptr(),
                    idx_w.attn_k.ne1 as i32,
                    idx_w.attn_k.ne0 as i32,
                    idx_w.attn_k.qt,
                    cnt_u,
                )?;
                k.layernorm(
                    stream,
                    scratch.ik.as_ptr(),
                    idx_w.k_norm_w.as_f32_ptr(),
                    idx_w.k_norm_b.as_f32_ptr(),
                    scratch.ik.as_mut_ptr(),
                    idx_k_dim,
                    cnt_i,
                    eps_ln,
                )?;
                if hp.indexer_kpool == 1 {
                    // Rotate `ik` (`0..rope_dim`) and write directly to `mtp_mla_layer.kpool_pages` (`n_idx_head = 0` skips `iq` rotation)
                    k.dsa_idx_rope_append(
                        stream,
                        scratch.iq.as_mut_ptr(),
                        scratch.ik.as_ptr(),
                        state_pool.mtp_mla_layer.kpool_pages.as_mut_ptr(),
                        d_pids,
                        d_poffs,
                        0,
                        idx_k_dim,
                        hp.rope_dim_count as i32,
                        pg_sz,
                        cur_pos as i32,
                        hp.rope_freq_base,
                        cnt_i,
                    )?;
                } else if let (Some(kpool_gate), Some(kpool_ape)) = (&idx_w.kpool_gate, &idx_w.kpool_ape) {
                    k.gemm_quant(
                        stream,
                        kpool_gate.as_u8_ptr(),
                        scratch.cur_norm.as_ptr(),
                        scratch.ig.as_mut_ptr(),
                        kpool_gate.ne1 as i32,
                        kpool_gate.ne0 as i32,
                        kpool_gate.qt,
                        cnt_u,
                    )?;
                    let tail_off = self.mla.tail_slot * self.tail_len;
                    let rslot = &mut state_pool.recr_slots[recr_slot];
                    k.kpool_compress_append(
                        stream,
                        scratch.ik.as_ptr(),
                        scratch.ig.as_ptr(),
                        kpool_ape.as_f32_ptr(),
                        d_pids,
                        cur_pos as i32,
                        cnt_i,
                        idx_k_dim,
                        pg_sz,
                        unsafe { rslot.kpool_tail_ik.as_mut_ptr().add(tail_off) },
                        unsafe { rslot.kpool_tail_ig.as_mut_ptr().add(tail_off) },
                        state_pool.mtp_mla_layer.kpool_pages.as_mut_ptr(),
                    )?;
                }
            }
            c0 += cnt;
        }
        Ok(())
    }

    /// Draft up to `spec_k` speculative tokens starting from `(mtp_pending_h, anchor_tok)` at `pos0 = session.tokens.len() - 1`.
    #[allow(clippy::too_many_arguments)]
    fn draft_tokens(
        &mut self,
        session_id: &str,
        batch_idx: usize,
        anchor_tok: u32,
        pos0: usize,
        spec_k: usize,
        min_p: f32,
        tokenizer: &BpeTokenizer,
        vocab_bytes: &VocabBytes,
        tok_embd: &GpuTensor,
        output_w: &GpuTensor,
        output_norm: &GpuTensor,
        hp: &Glm5NextHyperParams,
        mut grammar: Option<&mut CompiledGrammar>,
        state_pool: &mut MlaSwarmStatePool,
        scratch: &mut GlmScratch,
        k: &HipKernels,
        stream: &HipStream,
    ) -> Result<Vec<u32>, ModelError> {
        if spec_k == 0 {
            return Ok(Vec::new());
        }
        let saved_grammar = grammar.as_deref().map(|g| g.state());
        state_pool.truncate_mtp_kv(session_id, pos0);
        let recr_slot = state_pool.get_session(session_id).unwrap().recr_slot;

        let n_embd = hp.n_embd;
        let n_embd_i = n_embd as i32;
        let n_head = hp.n_head as i32;
        let q_lora = hp.q_lora_rank as i32;
        let kv_lora = hp.kv_lora_rank as i32;
        let d_qk = hp.key_length_mla as i32;
        let d_v = hp.value_length_mla as i32;
        let eps_rms = hp.rms_eps;
        let eps_ln = hp.ln_eps;
        let pg_sz = state_pool.page_size as i32;
        let pools_per_page = (state_pool.page_size / hp.indexer_kpool) as i32;
        let top_k_pools = (hp.indexer_top_k / hp.indexer_kpool).max(1) as i32;
        let max_sel = scratch.max_sel as i32;
        let kq_scale = 1.0f32 / (hp.key_length_mla as f32).sqrt();
        let w_scale = 1.0f32 / ((hp.indexer_n_head * hp.indexer_head_size) as f32).sqrt();
        let n_exp = self.ffn_gate_inp.ne1 as i32;
        let top_k = hp.expert_used_count as i32;
        let n_ff = hp.n_ff_exp as i32;

        let mut drafts = Vec::with_capacity(spec_k);
        let mut cur_tok = anchor_tok;

        for step in 0..spec_k {
            let h_in_ptr = if step == 0 {
                state_pool.recr_slots[recr_slot].mtp_pending_h.as_ptr()
            } else {
                self.d_cur.as_ptr()
            };

            let (pids, poffs, s_pos) = state_pool.prepare_mtp_append(session_id, 1, stream)?;
            let (mtp_pages, mtp_seq_len) = {
                let s = state_pool.get_session(session_id).unwrap();
                (s.mtp_kv_pages.clone(), s.mtp_seq_len)
            };
            let np = mtp_pages.len();
            let meta_total = 3 + np;
            assert!(meta_total <= self.h_meta.as_slice().len());
            if self.meta_cursor + meta_total > self.h_meta.as_slice().len() {
                stream.synchronize()?;
                self.meta_cursor = 0;
            }
            let base_off = self.meta_cursor;
            self.meta_cursor += meta_total;
            {
                let hm = &mut self.h_meta.as_mut_slice()[base_off..base_off + meta_total];
                hm[0] = cur_tok as i32;
                hm[1] = pids[0];
                hm[2] = poffs[0];
                hm[3..3 + np].copy_from_slice(&mtp_pages);
            }
            self.d_meta.copy_slice_from_host_slice(
                base_off,
                &self.h_meta.as_slice()[base_off..base_off + meta_total],
                stream,
            )?;
            let d_tok_p = unsafe { self.d_meta.as_ptr().add(base_off) };
            let d_pid_p = unsafe { d_tok_p.add(1) };
            let d_poff_p = unsafe { d_tok_p.add(2) };
            let d_tbl_p = unsafe { d_tok_p.add(3) };

            k.embed_gather(stream, tok_embd.as_u8_ptr(), d_tok_p, self.d_tok_emb.as_mut_ptr(), n_embd_i, tok_embd.qt, 1)?;
            k.rmsnorm_grouped(stream, self.d_tok_emb.as_ptr(), self.enorm.as_f32_ptr(), self.d_e_norm.as_mut_ptr(), 1, n_embd_i, 1, eps_rms)?;
            k.rmsnorm_grouped(stream, h_in_ptr, self.hnorm.as_f32_ptr(), self.d_h_norm.as_mut_ptr(), 1, n_embd_i, 1, eps_rms)?;

            k.gemm_quant(stream, self.fc_embd.as_u8_ptr(), self.d_e_norm.as_ptr(), self.d_cur.as_mut_ptr(), self.fc_embd.ne1 as i32, self.fc_embd.ne0 as i32, self.fc_embd.qt, 1)?;
            k.gemm_quant(stream, self.fc_hidden.as_u8_ptr(), self.d_h_norm.as_ptr(), self.d_inp_sa.as_mut_ptr(), self.fc_hidden.ne1 as i32, self.fc_hidden.ne0 as i32, self.fc_hidden.qt, 1)?;
            k.add(stream, self.d_cur.as_ptr(), self.d_inp_sa.as_ptr(), self.d_inp_sa.as_mut_ptr(), n_embd_i)?;

            k.rmsnorm_grouped(stream, self.d_inp_sa.as_ptr(), self.attn_norm.as_f32_ptr(), self.d_cur_norm.as_mut_ptr(), 1, n_embd_i, 1, eps_rms)?;

            // MLA + Indexer attention on `mtp_mla_layer`
            k.gemm_quant(stream, self.mla.q_a.as_u8_ptr(), self.d_cur_norm.as_ptr(), scratch.qr.as_mut_ptr(), q_lora, n_embd_i, self.mla.q_a.qt, 1)?;
            k.rmsnorm_grouped(stream, scratch.qr.as_ptr(), self.mla.q_a_norm.as_f32_ptr(), scratch.qr.as_mut_ptr(), 1, q_lora, 1, eps_rms)?;
            if hp.rope_dim_count > 0 {
                let rope_dim_i = hp.rope_dim_count as i32;
                let d_nope_i = d_qk - rope_dim_i;
                k.gemm_quant(stream, self.mla.q_b.as_u8_ptr(), scratch.qr.as_ptr(), scratch.work0.as_mut_ptr(), n_head * d_qk, q_lora, self.mla.q_b.qt, 1)?;
                k.mla_q_split_rope_interleave(
                    stream,
                    scratch.work0.as_ptr(),
                    scratch.work1.as_mut_ptr(),
                    scratch.q_pe.as_mut_ptr(),
                    n_head,
                    d_nope_i,
                    rope_dim_i,
                    s_pos as i32,
                    hp.rope_freq_base,
                    1,
                )?;
                let kb_rb = self.mla.k_b.qt.row_bytes(d_nope_i as usize);
                k.batched_head_gemm_quant(
                    stream,
                    self.mla.k_b.as_u8_ptr(),
                    scratch.work1.as_ptr(),
                    scratch.work0.as_mut_ptr(),
                    1,
                    n_head,
                    kv_lora,
                    d_nope_i,
                    hp.kv_lora_rank * kb_rb,
                    kb_rb,
                    self.mla.k_b.qt,
                )?;
                k.gemm_quant(stream, self.mla.kv_a_mqa.as_u8_ptr(), self.d_cur_norm.as_ptr(), scratch.kv_mqa_raw.as_mut_ptr(), kv_lora + rope_dim_i, n_embd_i, self.mla.kv_a_mqa.qt, 1)?;
                k.mla_split_kv_rope_append(
                    stream,
                    scratch.kv_mqa_raw.as_ptr(),
                    scratch.kv_cmpr.as_mut_ptr(),
                    state_pool.mtp_mla_layer.k_pe_pages.as_mut_ptr(),
                    d_pid_p,
                    d_poff_p,
                    kv_lora,
                    rope_dim_i,
                    pg_sz,
                    s_pos as i32,
                    hp.rope_freq_base,
                    1,
                )?;
            } else {
                k.gemm_quant(stream, self.mla.q_b.as_u8_ptr(), scratch.qr.as_ptr(), scratch.work1.as_mut_ptr(), n_head * d_qk, q_lora, self.mla.q_b.qt, 1)?;
                let kb_rb = self.mla.k_b.qt.row_bytes(hp.key_length_mla);
                k.batched_head_gemm_quant(
                    stream,
                    self.mla.k_b.as_u8_ptr(),
                    scratch.work1.as_ptr(),
                    scratch.work0.as_mut_ptr(),
                    1,
                    n_head,
                    kv_lora,
                    d_qk,
                    hp.kv_lora_rank * kb_rb,
                    kb_rb,
                    self.mla.k_b.qt,
                )?;
                k.gemm_quant(stream, self.mla.kv_a_mqa.as_u8_ptr(), self.d_cur_norm.as_ptr(), scratch.kv_cmpr.as_mut_ptr(), kv_lora, n_embd_i, self.mla.kv_a_mqa.qt, 1)?;
            }
            k.rmsnorm_grouped(stream, scratch.kv_cmpr.as_ptr(), self.mla.kv_a_norm.as_f32_ptr(), scratch.kv_cmpr.as_mut_ptr(), 1, kv_lora, 1, eps_rms)?;
            k.mla_kv_fp8_append(
                stream,
                scratch.kv_cmpr.as_ptr(),
                state_pool.mtp_mla_layer.c_pages.as_mut_ptr(),
                state_pool.mtp_mla_layer.c_scales.as_mut_ptr(),
                d_pid_p,
                d_poff_p,
                kv_lora,
                pg_sz,
                1,
            )?;

            let mut use_sparse = false;
            if let Some(ref idx_w) = self.mla.indexer {
                use_sparse = true;
                let idx_dim = hp.indexer_head_size as i32;
                let n_idx_h = hp.indexer_n_head as i32;
                k.gemm_quant(stream, idx_w.attn_q_b.as_u8_ptr(), scratch.qr.as_ptr(), scratch.iq.as_mut_ptr(), n_idx_h * idx_dim, q_lora, idx_w.attn_q_b.qt, 1)?;
                k.gemm_quant(stream, idx_w.attn_k.as_u8_ptr(), self.d_cur_norm.as_ptr(), scratch.ik.as_mut_ptr(), idx_dim, n_embd_i, idx_w.attn_k.qt, 1)?;
                k.layernorm(stream, scratch.ik.as_ptr(), idx_w.k_norm_w.as_f32_ptr(), idx_w.k_norm_b.as_f32_ptr(), scratch.ik.as_mut_ptr(), idx_dim, 1, eps_ln)?;
                k.gemm_quant(stream, idx_w.proj.as_u8_ptr(), self.d_cur_norm.as_ptr(), scratch.iw.as_mut_ptr(), n_idx_h, n_embd_i, idx_w.proj.qt, 1)?;

                if hp.indexer_kpool == 1 {
                    k.dsa_idx_rope_append(
                        stream,
                        scratch.iq.as_mut_ptr(),
                        scratch.ik.as_ptr(),
                        state_pool.mtp_mla_layer.kpool_pages.as_mut_ptr(),
                        d_pid_p,
                        d_poff_p,
                        n_idx_h,
                        idx_dim,
                        hp.rope_dim_count as i32,
                        pg_sz,
                        s_pos as i32,
                        hp.rope_freq_base,
                        1,
                    )?;
                    k.dsa_lightning_select(
                        stream,
                        scratch.iq.as_ptr(),
                        scratch.iw.as_ptr(),
                        state_pool.mtp_mla_layer.kpool_pages.as_ptr(),
                        d_tbl_p,
                        scratch.scores.as_mut_ptr(),
                        scratch.score_stride as i32,
                        scratch.sel_indices.as_mut_ptr(),
                        scratch.sel_counts.as_mut_ptr(),
                        max_sel,
                        n_idx_h,
                        pg_sz,
                        hp.indexer_top_k as i32,
                        s_pos as i32,
                        w_scale,
                        1,
                    )?;
                } else if let (Some(kpool_gate), Some(kpool_ape)) = (&idx_w.kpool_gate, &idx_w.kpool_ape) {
                    k.gemm_quant(stream, kpool_gate.as_u8_ptr(), self.d_cur_norm.as_ptr(), scratch.ig.as_mut_ptr(), idx_dim, n_embd_i, kpool_gate.qt, 1)?;
                    let tail_off = self.mla.tail_slot * self.tail_len;
                    let rslot = &mut state_pool.recr_slots[recr_slot];
                    k.kpool_compress_append(
                        stream,
                        scratch.ik.as_ptr(),
                        scratch.ig.as_ptr(),
                        kpool_ape.as_f32_ptr(),
                        d_pid_p,
                        s_pos as i32,
                        1,
                        idx_dim,
                        pg_sz,
                        unsafe { rslot.kpool_tail_ik.as_mut_ptr().add(tail_off) },
                        unsafe { rslot.kpool_tail_ig.as_mut_ptr().add(tail_off) },
                        state_pool.mtp_mla_layer.kpool_pages.as_mut_ptr(),
                    )?;
                    if step == 0 {
                        let save_off = batch_idx * self.tail_len;
                        self.step0_tail_ik.copy_slice_from_device(
                            save_off,
                            &rslot.kpool_tail_ik,
                            tail_off,
                            self.tail_len,
                            stream,
                        )?;
                        self.step0_tail_ig.copy_slice_from_device(
                            save_off,
                            &rslot.kpool_tail_ig,
                            tail_off,
                            self.tail_len,
                            stream,
                        )?;
                    }
                    k.kpool_lightning_select(
                        stream,
                        scratch.iq.as_ptr(),
                        scratch.iw.as_ptr(),
                        state_pool.mtp_mla_layer.kpool_pages.as_ptr(),
                        d_tbl_p,
                        scratch.scores.as_mut_ptr(),
                        scratch.score_stride as i32,
                        scratch.sel_indices.as_mut_ptr(),
                        scratch.sel_counts.as_mut_ptr(),
                        max_sel,
                        n_idx_h,
                        pools_per_page,
                        top_k_pools,
                        s_pos as i32,
                        w_scale,
                        1,
                    )?;
                }
            }

            let (sel_i_ptr, sel_c_ptr, msel) = if use_sparse {
                (scratch.sel_indices.as_ptr(), scratch.sel_counts.as_ptr(), max_sel)
            } else {
                (std::ptr::null(), std::ptr::null(), 0)
            };
            if hp.rope_dim_count > 0 {
                k.mla_rope_flash_decode(
                    stream,
                    scratch.work0.as_ptr(),
                    scratch.q_pe.as_ptr(),
                    state_pool.mtp_mla_layer.c_pages.as_ptr(),
                    state_pool.mtp_mla_layer.c_scales.as_ptr(),
                    state_pool.mtp_mla_layer.k_pe_pages.as_ptr(),
                    d_tbl_p,
                    sel_i_ptr,
                    sel_c_ptr,
                    msel,
                    mtp_seq_len as i32,
                    pg_sz,
                    n_head,
                    kq_scale,
                    s_pos as i32,
                    1,
                    scratch.work1.as_mut_ptr(),
                )?;
            } else {
                k.mla_nope_flash_decode(
                    stream,
                    scratch.work0.as_ptr(),
                    state_pool.mtp_mla_layer.c_pages.as_ptr(),
                    state_pool.mtp_mla_layer.c_scales.as_ptr(),
                    d_tbl_p,
                    sel_i_ptr,
                    sel_c_ptr,
                    msel,
                    mtp_seq_len as i32,
                    pg_sz,
                    n_head,
                    kq_scale,
                    s_pos as i32,
                    1,
                    scratch.work1.as_mut_ptr(),
                )?;
            }
            let vb_rb = self.mla.v_b.qt.row_bytes(hp.kv_lora_rank);
            k.batched_head_gemm_quant(
                stream,
                self.mla.v_b.as_u8_ptr(),
                scratch.work1.as_ptr(),
                scratch.work0.as_mut_ptr(),
                1,
                n_head,
                d_v,
                kv_lora,
                hp.value_length_mla * vb_rb,
                vb_rb,
                self.mla.v_b.qt,
            )?;
            k.gemm_quant(
                stream,
                self.mla.wo.as_u8_ptr(),
                scratch.work0.as_ptr(),
                self.d_cur.as_mut_ptr(),
                n_embd_i,
                n_head * d_v,
                self.mla.wo.qt,
                1,
            )?;
            k.add(stream, self.d_cur.as_ptr(), self.d_inp_sa.as_ptr(), self.d_inp_sa.as_mut_ptr(), n_embd_i)?;

            // FFN: 100%-GPU Q2_0 MoE + unweighted clamped shared expert
            k.rmsnorm_grouped(stream, self.d_inp_sa.as_ptr(), self.ffn_norm.as_f32_ptr(), self.d_cur_norm.as_mut_ptr(), 1, n_embd_i, 1, eps_rms)?;
            k.gemm_quant(stream, self.ffn_gate_inp.as_u8_ptr(), self.d_cur_norm.as_ptr(), scratch.router_logits.as_mut_ptr(), n_exp, n_embd_i, self.ffn_gate_inp.qt, 1)?;
            k.moe_topk_sigmoid_bias(
                stream,
                scratch.router_logits.as_ptr(),
                self.exp_probs_b.as_f32_ptr(),
                scratch.top_idx.as_mut_ptr(),
                scratch.top_wts.as_mut_ptr(),
                1,
                n_exp,
                top_k,
                hp.expert_weights_norm,
                hp.expert_weights_scale,
            )?;
            k.moe_build_buckets(
                stream,
                scratch.top_idx.as_ptr(),
                self.all_gpu_e2s.as_ptr(),
                scratch.act_slots.as_mut_ptr(),
                scratch.bkt_offs.as_mut_ptr(),
                scratch.bkt_assigns.as_mut_ptr(),
                scratch.d_n_act.as_mut_ptr(),
                scratch.d_miss.as_mut_ptr(),
                top_k,
                n_exp,
            )?;
            k.moe_gate_up_bucketed_clamped(
                stream,
                self.moe_gate.as_u8_ptr(),
                self.moe_gate_stride,
                self.moe_up.as_u8_ptr(),
                self.moe_up_stride,
                scratch.act_slots.as_ptr(),
                scratch.bkt_offs.as_ptr(),
                scratch.bkt_assigns.as_ptr(),
                scratch.d_n_act.as_ptr(),
                self.d_cur_norm.as_ptr(),
                self.d_moe_hid.as_mut_ptr(),
                n_embd_i,
                n_ff,
                top_k,
                self.moe_gate.qt,
                self.moe_up.qt,
                hp.expert_used_count as u32,
                i32::MAX,
                self.swiglu_clamp_exp,
            )?;
            k.moe_down_bucketed_write(
                stream,
                self.moe_down.as_u8_ptr(),
                self.moe_down_stride,
                scratch.act_slots.as_ptr(),
                scratch.bkt_offs.as_ptr(),
                scratch.bkt_assigns.as_ptr(),
                scratch.d_n_act.as_ptr(),
                scratch.top_wts.as_ptr(),
                self.d_moe_hid.as_ptr(),
                self.d_moe_tmp.as_mut_ptr(),
                n_embd_i,
                n_ff,
                self.moe_down.qt,
                hp.expert_used_count as u32,
            )?;
            k.moe_reduce_topk(
                stream,
                self.d_moe_tmp.as_ptr(),
                scratch.top_idx.as_ptr(),
                self.all_gpu_e2s.as_ptr(),
                self.d_cur.as_mut_ptr(),
                n_embd_i,
                top_k,
                1,
            )?;

            // Shared expert (`2048`) added onto `self.d_cur` + skip `d_inp_sa`
            run_clamped_shexp_add(
                k,
                stream,
                &self.ffn_gate_shexp,
                &self.ffn_up_shexp,
                &self.ffn_down_shexp,
                &self.d_cur_norm,
                self.d_shexp_g.as_mut_ptr(),
                self.d_shexp_u.as_mut_ptr(),
                self.d_tok_emb.as_mut_ptr(),
                self.d_cur.as_mut_ptr(),
                n_embd_i,
                1,
                self.swiglu_clamp_shexp,
                None,
            )?;
            k.add(stream, self.d_cur.as_ptr(), self.d_inp_sa.as_ptr(), self.d_cur.as_mut_ptr(), n_embd_i)?;

            let hn_ref = self.shared_head_norm.as_ref().unwrap_or(output_norm);
            k.rmsnorm_grouped(stream, self.d_cur.as_ptr(), hn_ref.as_f32_ptr(), self.d_cur.as_mut_ptr(), 1, n_embd_i, 1, eps_rms)?;
            k.gemm_quant(
                stream,
                output_w.as_u8_ptr(),
                self.d_cur.as_ptr(),
                scratch.logits.as_mut_ptr(),
                output_w.ne1 as i32,
                output_w.ne0 as i32,
                output_w.qt,
                1,
            )?;

            let mut use_logits = grammar.is_some() || min_p > 0.0;
            if use_logits {
                scratch.logits.copy_slice_to_host(0, &mut scratch.h_logits.as_mut_slice()[..hp.vocab_size], stream)?;
                stream.synchronize()?;
                self.meta_cursor = 0;
                let row = &mut scratch.h_logits.as_mut_slice()[..hp.vocab_size];
                if let Some(g) = grammar.as_deref_mut() {
                    g.apply_logit_mask(vocab_bytes, row);
                }
                let mut best_i = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for (i, &v) in row.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best_i = i;
                    }
                }
                if min_p > 0.0 && best_v.is_finite() {
                    let sum_exp: f32 = row
                        .iter()
                        .filter(|v| v.is_finite() && **v > best_v - 18.0)
                        .map(|v| (v - best_v).exp())
                        .sum();
                    if 1.0f32 / sum_exp.max(1.0) < min_p {
                        break;
                    }
                }
                cur_tok = best_i as u32;
            } else {
                use_logits = false;
                let _ = use_logits;
                k.argmax_batch(stream, scratch.logits.as_ptr(), self.d_argmax.as_mut_ptr(), hp.vocab_size as i32, 1)?;
                self.d_argmax.copy_to_host(self.h_argmax.as_mut_slice(), stream)?;
                stream.synchronize()?;
                self.meta_cursor = 0;
                cur_tok = self.h_argmax.as_slice()[0] as u32;
            }

            if tokenizer.is_eos(cur_tok) {
                break;
            }
            drafts.push(cur_tok);
            if let Some(g) = grammar.as_deref_mut() {
                if !g.advance_token(vocab_bytes, cur_tok) || g.is_finished() {
                    break;
                }
            }
        }

        if let (Some(g), Some(st)) = (grammar, saved_grammar) {
            g.set_state(st);
        }
        Ok(drafts)
    }

    fn restore_step0_tail(
        &self,
        batch_idx: usize,
        recr_slot: usize,
        state_pool: &mut MlaSwarmStatePool,
        stream: &HipStream,
    ) -> Result<(), ModelError> {
        if self.tail_len == 0 {
            return Ok(());
        }
        let tail_off = self.mla.tail_slot * self.tail_len;
        let save_off = batch_idx * self.tail_len;
        let rslot = &mut state_pool.recr_slots[recr_slot];
        rslot.kpool_tail_ik.copy_slice_from_device(
            tail_off,
            &self.step0_tail_ik,
            save_off,
            self.tail_len,
            stream,
        )?;
        rslot.kpool_tail_ig.copy_slice_from_device(
            tail_off,
            &self.step0_tail_ig,
            save_off,
            self.tail_len,
            stream,
        )?;
        Ok(())
    }
}

pub struct Glm5NextEngine {
    _gguf: GgufModelSet,
    all_cpu_e2s: Vec<i32>,
    pub hp: Glm5NextHyperParams,
    pub tokenizer: BpeTokenizer,
    pub vocab_bytes: VocabBytes,
    pub cpu_pool: Arc<PinnedPool>,
    pub hip: Arc<HipContext>,
    pub stream: HipStream,
    d2h_ev: HipEvent,
    pub kernels: HipKernels,
    pub state_pool: MlaSwarmStatePool,
    staging: PinnedHostBuffer<u8>,
    scratch: GlmScratch,
    spec_snaps: GlmSpecSnapBuffers,
    cold_moe: GlmColdMoeGpu,
    tok_embd: GpuTensor,
    output_norm: GpuTensor,
    output: GpuTensor,
    layers: Vec<GlmLayerWeights>,
    mtp: Option<GlmMtpEngine>,
    max_chunk_tokens: usize,
    spec_k_default: usize,
    spec_min_p: f32,
    moe_total_layers: usize,
    stats: EngineStats,
    pub lora: GpuLoraRegistry,
    calib_stats: Option<Box<GlmCalibStats>>,
    heal_capture: Option<Box<GlmHealCaptureAcc>>,
}

#[inline]
fn f32_to_bf16_bits(v: f32) -> u16 {
    let u = v.to_bits();
    if (u & 0x7fff_ffff) > 0x7f80_0000 {
        0x7fc0
    } else {
        (u.wrapping_add(0x7fff + ((u >> 16) & 1)) >> 16) as u16
    }
}

#[inline]
fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

pub struct GlmLayerHealSample {
    pub h_in_bf16: Vec<u16>,
    pub y_out_bf16: Vec<u16>,
}

pub struct GlmTeacherHealCapture {
    pub total_tokens: usize,
    pub n_embd: usize,
    pub n_ff_shexp: usize,
    pub leading_dense: usize,
    pub trunk_blocks: usize,
    pub moe_layers: Vec<GlmLayerHealSample>,
    pub h_final_bf16: Vec<u16>,
}

pub struct GlmStudentLayerEval {
    pub moe_only_f32: Vec<f32>,
    pub shexp_base_f32: Vec<f32>,
    pub z_shexp_f32: Vec<f32>,
}

struct GlmHealCaptureAcc {
    leading_dense: usize,
    moe_layers: Vec<GlmLayerHealSample>,
    h_final_bf16: Vec<u16>,
    only_final: bool,
    tmp_f32: Vec<f32>,
}

impl Glm5NextEngine {
    pub fn default_spec_k(&self) -> usize {
        if self.mtp.is_some() {
            self.spec_k_default
        } else {
            0
        }
    }

    pub fn max_chunk_tokens(&self) -> usize {
        self.max_chunk_tokens
    }

    pub fn stats(&self) -> EngineStats {
        let free_vram_mb = self
            .hip
            .info()
            .map(|i| i.free_vram_bytes / (1024 * 1024))
            .unwrap_or(self.stats.free_vram_mb);
        let mut s = self.stats_cached();
        s.free_vram_mb = free_vram_mb;
        s
    }

    pub fn stats_cached(&self) -> EngineStats {
        let mut s = self.stats.clone();
        s.moe_hit_rate = if s.moe_lookups > 0 {
            s.moe_hits as f64 / s.moe_lookups as f64
        } else {
            1.0
        };
        s.draft_accept_rate = if s.drafts_proposed > 0 {
            s.drafts_accepted as f64 / s.drafts_proposed as f64
        } else {
            0.0
        };
        s
    }

    pub fn quant_attestation(&self) -> airig_trace::QuantIntegrityAttestation {
        airig_trace::QuantIntegrityAttestation {
            arch: "glm5-next".to_owned(),
            dense_vram_mb: self.stats.dense_vram_mb,
            dense_q8_intact: true,
            bank_a_mxfp4_experts: 0,
            bank_b_gpu_experts: self.stats.moe_gpu_experts,
            total_moe_experts: self.stats.moe_total_experts,
            screened_head_top512: false,
            free_vram_mb: self.stats.free_vram_mb,
            vm_swap_kb: airig_trace::sysfs::read_self_vm_swap_kb(),
        }
    }

    pub fn load(mut cfg: EngineConfig) -> Result<Self, ModelError> {
        let gguf = GgufModelSet::open(&cfg.model_shards)?;
        let hp = Glm5NextHyperParams::from_gguf(&gguf)?;
        let tokenizer = BpeTokenizer::from_gguf(&gguf)?;
        let vocab_bytes = VocabBytes::from_tokenizer(&tokenizer);
        let total_shard_bytes: usize = cfg
            .model_shards
            .iter()
            .filter_map(|p| std::fs::metadata(p).ok())
            .map(|m| m.len() as usize)
            .sum();
        let is_deep_ddr5_hybrid = hp.trunk_block_count >= 60 && total_shard_bytes > 48 * 1024 * 1024 * 1024;
        let cpu_pool = if is_deep_ddr5_hybrid {
            // Pin 14 Zen 4 workers (`1..=7` + SMT siblings `9..=15`), leaving Core 0 (`0, 8`) 100% dedicated to HIP dispatch!
            Arc::new(PinnedPool::new(&[1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15]))
        } else {
            Arc::new(PinnedPool::default_ryzen7700())
        };
        if is_deep_ddr5_hybrid {
            // Draft up to 3 high-confidence (`min_p = 0.50`) tokens on 100%-GPU `blk.78` MTP so unaccepted tail
            // drafts never waste DDR5 bandwidth, while keeping `free_vram >= 512 MiB`.
            if cfg.enable_mtp {
                cfg.spec_k = cfg.spec_k.min(3);
                cfg.spec_min_p = cfg.spec_min_p.max(0.50);
            }
            cfg.vram_safety_margin_mb = cfg.vram_safety_margin_mb.max(820);
        }

        let hip = HipContext::init(cfg.device_id)?;
        let stream = HipStream::new_non_blocking()?;
        let d2h_ev = HipEvent::new_disable_timing()?;
        let kernels = HipKernels::load(hip.clone())?;
        let dev_info = hip.info()?;
        let mut staging = PinnedHostBuffer::<u8>::alloc(320 * 1024 * 1024)?;

        let tok_embd = GpuTensor::upload_staged(&gguf.req_tensor("token_embd.weight")?, &mut staging, &stream)?;
        let output_norm = GpuTensor::upload_staged(&gguf.req_tensor("output_norm.weight")?, &mut staging, &stream)?;
        let output = GpuTensor::upload_staged(&gguf.req_tensor("output.weight")?, &mut staging, &stream)?;
        let mut dense_bytes =
            tok_embd.buf.byte_len() + output_norm.buf.byte_len() + output.buf.byte_len();

        let mut n_kda_layers = 0usize;
        let mut n_mla_layers = 0usize;
        let mut mla_has_indexer = Vec::with_capacity(hp.trunk_block_count);
        for il in 0..hp.trunk_block_count {
            if hp.is_kda_layer(il) {
                n_kda_layers += 1;
            } else {
                n_mla_layers += 1;
                mla_has_indexer.push(*hp.is_indexer_full.get(il).unwrap_or(&true));
            }
        }
        let mtp_il = hp.trunk_block_count;
        let mtp_has_indexer = cfg.enable_mtp
            && hp.nextn_predict_layers > 0
            && (gguf.tensor(&format!("blk.{mtp_il}.indexer.attn_q_b.weight")).is_some()
                || gguf.tensor(&format!("blk.{mtp_il}.indexer.wq_b.weight")).is_some());

        // When a carved specialist GGUF fits 100% in VRAM, size `kv_pages` and `max_chunk_tokens`
        // so deep MLA KV caches do not evict GPU MoE experts onto CPU.
        let total_mla_with_mtp =
            n_mla_layers + usize::from(cfg.enable_mtp && hp.nextn_predict_layers > 0);
        let n_idx_caches =
            mla_has_indexer.iter().filter(|&&b| b).count() + usize::from(mtp_has_indexer);
        let pools_per_page = (cfg.page_size / hp.indexer_kpool.max(1)).max(1);
        let bytes_per_kv_page = total_mla_with_mtp
            * (cfg.page_size * hp.kv_lora_rank
                + cfg.page_size * 4
                + cfg.page_size * hp.rope_dim_count * 2)
            + n_idx_caches * (pools_per_page * hp.indexer_head_size * 2);
        let min_reserve_bytes = (cfg.vram_safety_margin_mb + 1216) * 1024 * 1024;
        if total_shard_bytes > 0
            && bytes_per_kv_page > 0
            && total_shard_bytes + min_reserve_bytes + 1024 * bytes_per_kv_page
                <= dev_info.free_vram_bytes
            && total_shard_bytes + min_reserve_bytes + cfg.kv_pages * bytes_per_kv_page
                > dev_info.free_vram_bytes
        {
            cfg.max_chunk_tokens = cfg.max_chunk_tokens.min(1024);
            let avail_for_kv = dev_info
                .free_vram_bytes
                .saturating_sub(total_shard_bytes + min_reserve_bytes);
            let fit_pages = (avail_for_kv / bytes_per_kv_page) & !63;
            cfg.kv_pages = cfg.kv_pages.min(fit_pages.max(1024));
        } else if total_mla_with_mtp >= 60
            && total_shard_bytes > dev_info.free_vram_bytes
            && cfg.kv_pages >= 8192
        {
            // Deep 78-layer hybrid VRAM+DDR5 `glm_moe_dsa`: reserve 32K context (`2,048` pages = ~1.76 GiB)
            // instead of 12-layer Qwen4Exp's 8,192-page default (`~7.06 GiB`), keeping +5.7 GiB of hot experts in VRAM.
            cfg.kv_pages = 2048;
            cfg.max_chunk_tokens = cfg.max_chunk_tokens.min(1024);
        }

        let kda_d = hp.n_head * hp.kda_head_dim;
        let kda_elems = hp.n_head * hp.kda_head_dim * hp.kda_head_dim;
        let conv_elems = 3 * hp.ssm_conv_kernel.saturating_sub(1) * kda_d;
        let tail_elems = if hp.indexer_kpool > 1 {
            hp.indexer_kpool.saturating_sub(1) * hp.indexer_head_size
        } else {
            0
        };

        let state_pool = MlaSwarmStatePool::alloc_ext(
            cfg.kv_pages,
            cfg.page_size,
            hp.indexer_kpool,
            n_mla_layers,
            hp.kv_lora_rank,
            hp.rope_dim_count,
            hp.indexer_head_size,
            &mla_has_indexer,
            mtp_has_indexer,
            n_kda_layers,
            kda_elems,
            conv_elems,
            hp.n_embd,
            cfg.recr_slots,
        )?;
        let scratch = GlmScratch::alloc(&hp, cfg.max_chunk_tokens, cfg.kv_pages, cfg.page_size)?;
        let max_spec_snaps = if n_kda_layers == 0 && tail_elems == 0 { 12 } else { 4 };
        let spec_snaps = GlmSpecSnapBuffers::alloc(
            max_spec_snaps,
            n_kda_layers,
            kda_elems,
            conv_elems,
            n_mla_layers + 1,
            tail_elems,
        )?;
        let kv_state_bytes =
            state_pool.total_vram_bytes() + spec_snaps.byte_len() + scratch.vram_byte_len();

        let mut layers = Vec::with_capacity(hp.trunk_block_count);
        let mut cur_kda = 0usize;
        let mut cur_mla = 0usize;
        let mut layer_exp_bytes: Vec<(usize, usize, usize, usize)> = Vec::new();
        let dummy_cpu_moe = GlmCpuMoeRef {
            qt_gate: QuantType::F32,
            w_gate_ptr: 0,
            w_gate_len: 0,
            qt_up: QuantType::F32,
            w_up_ptr: 0,
            w_up_len: 0,
            qt_down: QuantType::F32,
            w_down_ptr: 0,
            w_down_len: 0,
        };

        for il in 0..hp.trunk_block_count {
            let p = format!("blk.{il}");
            let mhc = if hp.hc_count > 1 {
                let mw = GlmMhcWeights {
                    hc_attn_fn: upload_any_staged(&gguf, &[&format!("{p}.hc_attn_fn.weight"), &format!("{p}.hc_attn_fn")], &mut staging, &stream)?,
                    hc_attn_scale: upload_any_staged(&gguf, &[&format!("{p}.hc_attn_scale.weight"), &format!("{p}.hc_attn_scale")], &mut staging, &stream)?,
                    hc_attn_base: upload_any_staged(&gguf, &[&format!("{p}.hc_attn_base.weight"), &format!("{p}.hc_attn_base")], &mut staging, &stream)?,
                    hc_ffn_fn: upload_any_staged(&gguf, &[&format!("{p}.hc_ffn_fn.weight"), &format!("{p}.hc_ffn_fn")], &mut staging, &stream)?,
                    hc_ffn_scale: upload_any_staged(&gguf, &[&format!("{p}.hc_ffn_scale.weight"), &format!("{p}.hc_ffn_scale")], &mut staging, &stream)?,
                    hc_ffn_base: upload_any_staged(&gguf, &[&format!("{p}.hc_ffn_base.weight"), &format!("{p}.hc_ffn_base")], &mut staging, &stream)?,
                };
                dense_bytes += mw.byte_len();
                Some(mw)
            } else {
                None
            };
            let attn_norm = GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_norm.weight"))?, &mut staging, &stream)?;
            let ffn_norm = GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.ffn_norm.weight"))?, &mut staging, &stream)?;
            dense_bytes += attn_norm.buf.byte_len() + ffn_norm.buf.byte_len();

            let attn = if hp.is_kda_layer(il) {
                let kda_idx = cur_kda;
                cur_kda += 1;
                let w = GlmKdaWeights {
                    kda_idx,
                    wq: GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_q.weight"))?, &mut staging, &stream)?,
                    wk: GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_k.weight"))?, &mut staging, &stream)?,
                    wv: GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_v.weight"))?, &mut staging, &stream)?,
                    wo: GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_output.weight"))?, &mut staging, &stream)?,
                    conv_q: GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.ssm_conv1d_q.weight"))?, &mut staging, &stream)?,
                    conv_k: GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.ssm_conv1d_k.weight"))?, &mut staging, &stream)?,
                    conv_v: GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.ssm_conv1d_v.weight"))?, &mut staging, &stream)?,
                    ssm_f_a: GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.ssm_f_a.weight"))?, &mut staging, &stream)?,
                    ssm_f_b: GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.ssm_f_b.weight"))?, &mut staging, &stream)?,
                    ssm_dt: GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.ssm_dt.bias"))?, &mut staging, &stream)?,
                    ssm_a: upload_any_staged(&gguf, &[&format!("{p}.ssm_a"), &format!("{p}.ssm_a.weight")], &mut staging, &stream)?,
                    ssm_beta: GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.ssm_beta.weight"))?, &mut staging, &stream)?,
                    ssm_g_a: GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.ssm_g_a.weight"))?, &mut staging, &stream)?,
                    ssm_g_b: GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.ssm_g_b.weight"))?, &mut staging, &stream)?,
                    ssm_norm: GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.ssm_norm.weight"))?, &mut staging, &stream)?,
                };
                GlmAttnWeights::Kda(w)
            } else {
                let mla_idx = cur_mla;
                cur_mla += 1;
                let need_idx = *hp.is_indexer_full.get(il).unwrap_or(&true);
                let w = load_mla_weights(&gguf, &hp, il, mla_idx, mla_idx, need_idx, &mut staging, &stream)?;
                GlmAttnWeights::Mla(w)
            };
            dense_bytes += attn.byte_len();

            let ffn = if hp.is_dense_ffn(il) {
                let gate = GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.ffn_gate.weight"))?, &mut staging, &stream)?;
                let up = GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.ffn_up.weight"))?, &mut staging, &stream)?;
                let down = GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.ffn_down.weight"))?, &mut staging, &stream)?;
                dense_bytes += gate.buf.byte_len() + up.buf.byte_len() + down.buf.byte_len();
                layer_exp_bytes.push((0, 0, 0, 0));
                GlmFfnWeights::Dense { gate, up, down }
            } else {
                let gate_inp = GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.ffn_gate_inp.weight"))?, &mut staging, &stream)?;
                let exp_probs_b = upload_any_staged(
                    &gguf,
                    &[
                        &format!("{p}.exp_probs_b.bias"),
                        &format!("{p}.exp_probs_b.weight"),
                        &format!("{p}.exp_probs_b"),
                    ],
                    &mut staging,
                    &stream,
                )?;
                let gate_shexp = GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.ffn_gate_shexp.weight"))?, &mut staging, &stream)?;
                let up_shexp = GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.ffn_up_shexp.weight"))?, &mut staging, &stream)?;
                let down_shexp = GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.ffn_down_shexp.weight"))?, &mut staging, &stream)?;
                dense_bytes += gate_inp.buf.byte_len()
                    + exp_probs_b.buf.byte_len()
                    + gate_shexp.buf.byte_len()
                    + up_shexp.buf.byte_len()
                    + down_shexp.buf.byte_len();

                let g_ref = gguf.req_tensor(&format!("{p}.ffn_gate_exps.weight"))?;
                let u_ref = gguf.req_tensor(&format!("{p}.ffn_up_exps.weight"))?;
                let d_ref = gguf.req_tensor(&format!("{p}.ffn_down_exps.weight"))?;
                let cpu_moe = GlmCpuMoeRef::from_trefs(&g_ref, &u_ref, &d_ref);
                let g_eb = hp.n_ff_exp * cpu_moe.qt_gate.row_bytes(hp.n_embd);
                let u_eb = hp.n_ff_exp * cpu_moe.qt_up.row_bytes(hp.n_embd);
                let d_eb = hp.n_embd * cpu_moe.qt_down.row_bytes(hp.n_ff_exp);
                layer_exp_bytes.push((g_eb, u_eb, d_eb, g_eb + u_eb + d_eb));

                GlmFfnWeights::Moe {
                    gate_inp,
                    exp_probs_b,
                    gate_shexp,
                    up_shexp,
                    down_shexp,
                    gpu_moe: None,
                    cpu_moe,
                }
            };
            let _ = &dummy_cpu_moe;

            layers.push(GlmLayerWeights {
                mhc,
                attn_norm,
                ffn_norm,
                attn,
                ffn,
            });
        }
        stream.synchronize()?;

        // Load embedded `blk.45` MTP before allocating hot MoE experts!
        let mtp = if cfg.enable_mtp && hp.nextn_predict_layers > 0 {
            Some(GlmMtpEngine::load(
                &gguf,
                &hp,
                hp.trunk_block_count,
                n_mla_layers,
                cfg.kv_pages,
                &mut staging,
                &stream,
            )?)
        } else {
            None
        };
        let mtp_vram_bytes = mtp.as_ref().map_or(0, |m| m.total_vram_bytes);
        stream.synchronize()?;

        let moe_layer_exp_bytes: Vec<(usize, usize, usize, usize)> = layer_exp_bytes
            .iter()
            .copied()
            .filter(|&(_, _, _, s)| s > 0)
            .collect();
        let mut lora = GpuLoraRegistry::default();
        if let Some(ref ap) = cfg.adapter_path {
            let key = ap
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("default");
            lora.load_and_activate(key, ap, hp.trunk_block_count, &stream)?;
        }

        let safety_bytes = cfg.vram_safety_margin_mb * 1024 * 1024;
        let moe_total_layers = hp.trunk_block_count.saturating_sub(hp.leading_dense_block_count);
        let max_moe_layers = cfg.max_gpu_moe_layers.unwrap_or(moe_layer_exp_bytes.len());
        let pre_cold_budget = hip.info()?.free_vram_bytes.saturating_sub(safety_bytes);
        let full_moe_bytes_needed: usize = (hp.leading_dense_block_count..hp.trunk_block_count)
            .map(|il| {
                let n_e = hp.layer_expert_count(il);
                n_e * layer_exp_bytes[il].3 + n_e.max(hp.expert_count) * 4 + 8192
            })
            .sum();
        let need_cold_slots = moe_total_layers > 0
            && (max_moe_layers < moe_total_layers || full_moe_bytes_needed > pre_cold_budget);

        let shexp_work1_off = (cfg.max_chunk_tokens * (2 * hp.n_ff_shexp + hp.n_embd) * 4).div_ceil(256) * 256;
        let cold_moe = GlmColdMoeGpu::alloc(
            hp.expert_count,
            &moe_layer_exp_bytes,
            staging.as_slice().len(),
            spec_snaps.kda_snaps.byte_len(),
            scratch.work1.byte_len(),
            shexp_work1_off,
            need_cold_slots,
        )?;

        let free_now = hip.info()?.free_vram_bytes;
        let budget = free_now.saturating_sub(safety_bytes);

        let rank_table = load_glm5_rank_table(&cfg, &hp)?;
        let mut selected: Vec<Vec<usize>> = vec![Vec::new(); hp.trunk_block_count];
        let mut selected_flags: Vec<Vec<bool>> = vec![vec![false; hp.expert_count]; hp.trunk_block_count];
        let mut used_moe_bytes = moe_total_layers * (hp.expert_count * 4 + 4096);

        if max_moe_layers > 0 {
            let max_exp_limit = if cfg.max_gpu_moe_layers.is_some() {
                max_moe_layers * hp.expert_count
            } else {
                usize::MAX
            };
            let min_per_layer = 48usize.min(hp.expert_count);
            let mut total_picked = 0usize;
            for entry in &rank_table {
                let il = entry.layer as usize;
                let ex = entry.expert as usize;
                let layer_n_exp = hp.layer_expert_count(il);
                if il < hp.leading_dense_block_count
                    || il >= hp.trunk_block_count
                    || ex >= layer_n_exp
                    || selected_flags[il][ex]
                {
                    continue;
                }
                if selected[il].len() >= min_per_layer.min(layer_n_exp)
                    || total_picked >= max_exp_limit
                {
                    continue;
                }
                let eb = layer_exp_bytes[il].3;
                if eb > 0 && used_moe_bytes + eb <= budget {
                    selected_flags[il][ex] = true;
                    selected[il].push(ex);
                    used_moe_bytes += eb;
                    total_picked += 1;
                }
            }
            for entry in &rank_table {
                let il = entry.layer as usize;
                let ex = entry.expert as usize;
                let layer_n_exp = hp.layer_expert_count(il);
                if il < hp.leading_dense_block_count
                    || il >= hp.trunk_block_count
                    || ex >= layer_n_exp
                    || selected_flags[il][ex]
                {
                    continue;
                }
                if total_picked >= max_exp_limit {
                    break;
                }
                let eb = layer_exp_bytes[il].3;
                if eb > 0 && used_moe_bytes + eb <= budget {
                    selected_flags[il][ex] = true;
                    selected[il].push(ex);
                    used_moe_bytes += eb;
                    total_picked += 1;
                }
            }
        }

        let mut moe_gpu_layers = 0usize;
        let mut moe_gpu_experts = 0usize;
        let mut moe_vram_bytes = cold_moe.byte_len();
        for il in hp.leading_dense_block_count..hp.trunk_block_count {
            if selected[il].is_empty() {
                continue;
            }
            let layer_n_exp = hp.layer_expert_count(il);
            // When 100% of layer experts reside in VRAM, pin all slots permanently so host page cache is 100% freed;
            // otherwise keep 4 Clock-adaptable slots per layer so task-hot experts promote into VRAM after 4 hits.
            let perm_limit = if selected[il].len() >= layer_n_exp {
                selected[il].len()
            } else if selected[il].len() >= 24 {
                selected[il].len() - 12
            } else if selected[il].len() >= 10 {
                selected[il].len() - 4
            } else {
                0
            };
            let mut is_perm = vec![false; hp.expert_count];
            for &ex in &selected[il][..perm_limit] {
                is_perm[ex] = true;
            }
            selected[il].sort_unstable();
            let k_res = selected[il].len();
            let (g_eb, u_eb, d_eb, _) = layer_exp_bytes[il];
            let g_ref = gguf.req_tensor(&format!("blk.{il}.ffn_gate_exps.weight"))?;
            let u_ref = gguf.req_tensor(&format!("blk.{il}.ffn_up_exps.weight"))?;
            let d_ref = gguf.req_tensor(&format!("blk.{il}.ffn_down_exps.weight"))?;

            let mut e2s_host = vec![-1i32; layer_n_exp.max(hp.expert_count)];
            let mut slot_to_exp = vec![0u16; k_res];
            let mut slot_ref = vec![2u8; k_res];
            for (slot, &ex) in selected[il].iter().enumerate() {
                e2s_host[ex] = slot as i32;
                slot_to_exp[slot] = ex as u16;
                if is_perm[ex] {
                    slot_ref[slot] = 255;
                }
            }
            let exp_to_slot = DeviceBuffer::from_slice(&e2s_host, &stream)?;
            let gate = upload_selected_experts_evict(&g_ref, &selected[il], &is_perm, g_eb, &mut staging, &stream)?;
            let up = upload_selected_experts_evict(&u_ref, &selected[il], &is_perm, u_eb, &mut staging, &stream)?;
            let down = upload_selected_experts_evict(&d_ref, &selected[il], &is_perm, d_eb, &mut staging, &stream)?;

            moe_vram_bytes +=
                gate.buf.byte_len() + up.buf.byte_len() + down.buf.byte_len() + exp_to_slot.byte_len();
            moe_gpu_layers += 1;
            moe_gpu_experts += k_res;
            if let GlmFfnWeights::Moe { ref mut gpu_moe, .. } = layers[il].ffn {
                *gpu_moe = Some(GlmGpuMoeWeights {
                    gate,
                    up,
                    down,
                    exp_to_slot,
                    exp_to_slot_host: e2s_host,
                    slot_to_exp,
                    slot_ref,
                    slot_stamp: vec![0u64; k_res],
                    miss_hits: vec![0u16; hp.expert_count],
                    decode_steps: 0,
                    clock_hand: 0,
                    cur_stamp: 0,
                    gate_exp_stride: g_eb,
                    up_exp_stride: u_eb,
                    down_exp_stride: d_eb,
                });
            }
        }
        stream.synchronize()?;

        // Warm cold non-GPU CPU experts sequentially into Linux page cache.
        for il in hp.leading_dense_block_count..hp.trunk_block_count {
            let GlmFfnWeights::Moe { ref cpu_moe, .. } = layers[il].ffn else {
                continue;
            };
            let layer_n_exp = hp.layer_expert_count(il);
            let (g_eb, u_eb, d_eb, _) = layer_exp_bytes[il];
            let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(layer_n_exp * 3);
            let g_base = cpu_moe.gate_slice().as_ptr() as usize;
            let u_base = cpu_moe.up_slice().as_ptr() as usize;
            let d_base = cpu_moe.down_slice().as_ptr() as usize;
            for ex in 0..layer_n_exp {
                if !selected_flags[il][ex] {
                    ranges.push((g_base + ex * g_eb, g_eb));
                    ranges.push((u_base + ex * u_eb, u_eb));
                    ranges.push((d_base + ex * d_eb, d_eb));
                }
            }
            if ranges.is_empty() {
                continue;
            }
            ranges.sort_unstable_by_key(|&(ptr, _)| ptr);
            let ranges_addr = ranges.as_ptr() as usize;
            let n_ranges = ranges.len();
            cpu_pool.dispatch(n_ranges, |idx| {
                let (ptr_addr, len) = unsafe { *(ranges_addr as *const (usize, usize)).add(idx) };
                let p = ptr_addr as *const u8;
                let mut off = 0usize;
                while off < len {
                    let b = unsafe { std::ptr::read_volatile(p.add(off)) };
                    std::hint::black_box(b);
                    off += 4096;
                }
                if len > 0 {
                    let b = unsafe { std::ptr::read_volatile(p.add(len - 1)) };
                    std::hint::black_box(b);
                }
            });
        }

        let after_info = hip.info()?;
        let mtp_enabled = mtp.is_some();
        let stats = EngineStats {
            device_name: dev_info.name,
            total_vram_mb: after_info.total_vram_bytes / (1024 * 1024),
            free_vram_mb: after_info.free_vram_bytes / (1024 * 1024),
            dense_vram_mb: dense_bytes / (1024 * 1024),
            mtp_vram_mb: mtp_vram_bytes / (1024 * 1024),
            moe_gpu_layers,
            moe_total_layers,
            moe_gpu_experts,
            moe_total_experts: hp.total_trunk_routed_experts(),
            moe_vram_mb: moe_vram_bytes / (1024 * 1024),
            kv_state_vram_mb: kv_state_bytes / (1024 * 1024),
            mtp_enabled,
            qsa_enabled: true,
            moe_lookups: 0,
            moe_hits: 0,
            moe_hit_rate: 1.0,
            drafts_proposed: 0,
            drafts_accepted: 0,
            draft_accept_rate: 0.0,
            vision_enabled: false,
            mmproj_name: None,
            vision_cache_hits: 0,
            vision_cache_misses: 0,
        };

        Ok(Self {
            _gguf: gguf,
            all_cpu_e2s: vec![-1i32; hp.expert_count],
            hp,
            tokenizer,
            vocab_bytes,
            cpu_pool,
            hip,
            stream,
            d2h_ev,
            kernels,
            state_pool,
            staging,
            scratch,
            spec_snaps,
            cold_moe,
            tok_embd,
            output_norm,
            output,
            layers,
            mtp,
            max_chunk_tokens: cfg.max_chunk_tokens,
            spec_k_default: cfg.spec_k,
            spec_min_p: cfg.spec_min_p,
            moe_total_layers,
            stats,
            lora,
            calib_stats: None,
            heal_capture: None,
        })
    }

    /// Execute one batched trunk forward pass across `seqs` (`total_nt <= max_chunk_tokens`).
    /// Leaves final post-`output_norm` `h_nextn` in `self.scratch.work0[..total_nt * n_embd]`.
    fn forward_trunk_multi(
        &mut self,
        seqs: &[MultiSeqTrunkItem<'_>],
    ) -> Result<(Vec<(usize, usize)>, Vec<usize>, usize), ModelError> {
        let b_cnt = seqs.len();
        let total_nt: usize = seqs.iter().map(|s| s.tokens.len()).sum();
        assert!(total_nt > 0 && total_nt <= self.max_chunk_tokens);

        struct BatchSeqMeta {
            off: usize,
            len: usize,
            start_pos: usize,
            total_seq_len: usize,
            recr_slot: usize,
            pids_off: usize,
            poffs_off: usize,
            pages_off: usize,
            snap_off: Option<usize>,
        }

        let mut row_slices = Vec::with_capacity(b_cnt);
        let mut start_positions = Vec::with_capacity(b_cnt);
        let mut flat_toks = Vec::with_capacity(total_nt);
        let mut pids_vec = Vec::with_capacity(b_cnt);
        let mut poffs_vec = Vec::with_capacity(b_cnt);
        let mut pages_vec = Vec::with_capacity(b_cnt);
        let mut metas = Vec::with_capacity(b_cnt);

        for item in seqs {
            let vtoks = item.tokens;
            let (pids, poffs, start_pos) =
                self.state_pool
                    .prepare_append(item.session_id, vtoks, &self.stream)?;
            let (recr_slot, kv_pages, total_seq_len) = {
                let s = self.state_pool.get_session(item.session_id).unwrap();
                (s.recr_slot, s.kv_pages.clone(), s.tokens.len())
            };
            let off = flat_toks.len();
            for &t in vtoks {
                flat_toks.push(t as i32);
            }
            row_slices.push((off, vtoks.len()));
            start_positions.push(start_pos);
            pids_vec.push(pids);
            poffs_vec.push(poffs);
            pages_vec.push(kv_pages);
            metas.push(BatchSeqMeta {
                off,
                len: vtoks.len(),
                start_pos,
                total_seq_len,
                recr_slot,
                pids_off: 0,
                poffs_off: 0,
                pages_off: 0,
                snap_off: item.snap_off,
            });
        }

        let mut meta_len = total_nt;
        for bi in 0..b_cnt {
            let pid_off = meta_len;
            let poff_off = pid_off + pids_vec[bi].len();
            let pg_off = poff_off + poffs_vec[bi].len();
            meta_len = pg_off + pages_vec[bi].len();
            metas[bi].pids_off = pid_off;
            metas[bi].poffs_off = poff_off;
            metas[bi].pages_off = pg_off;
        }
        assert!(meta_len <= self.scratch.h_meta.as_slice().len());
        {
            let hm = self.scratch.h_meta.as_mut_slice();
            hm[..total_nt].copy_from_slice(&flat_toks);
            for bi in 0..b_cnt {
                let m = &metas[bi];
                hm[m.pids_off..m.poffs_off].copy_from_slice(&pids_vec[bi]);
                hm[m.poffs_off..m.pages_off].copy_from_slice(&poffs_vec[bi]);
                hm[m.pages_off..m.pages_off + pages_vec[bi].len()].copy_from_slice(&pages_vec[bi]);
            }
        }
        self.scratch
            .d_meta
            .copy_slice_from_host_slice(0, &self.scratch.h_meta.as_slice()[..meta_len], &self.stream)?;
        let d_tok_base = self.scratch.d_meta.as_ptr();

        let k = &self.kernels;
        let stream = &self.stream;
        let n_embd = self.hp.n_embd as i32;
        let n_embd_u = self.hp.n_embd;
        let hc = self.hp.hc_count as i32;
        let hc_dim = (self.hp.hc_count * self.hp.n_embd) as i32;
        let eps_rms = self.hp.rms_eps;
        let eps_ln = self.hp.ln_eps;
        let hc_eps = self.hp.hc_eps;
        let sinkhorn_iters = self.hp.hc_sinkhorn_iters as i32;
        let nt_i = total_nt as i32;
        let nt_u = total_nt as u32;
        let n_head_kda = self.hp.n_head as i32;
        let kda_d_inner = self.hp.n_head * self.hp.kda_head_dim;
        let kda_d_inner_i = kda_d_inner as i32;
        let conv_kernel = self.hp.ssm_conv_kernel as i32;
        let conv_seg_elems = self.hp.ssm_conv_kernel.saturating_sub(1) * kda_d_inner;
        let conv_layer_elems = 3 * conv_seg_elems;
        let kda_layer_elems = self.hp.n_head * self.hp.kda_head_dim * self.hp.kda_head_dim;
        let tail_layer_elems = self.hp.indexer_kpool.saturating_sub(1) * self.hp.indexer_head_size;
        let pg_sz = self.state_pool.page_size as i32;
        let pools_per_page = (self.state_pool.page_size / self.hp.indexer_kpool) as i32;
        let top_k_pools = (self.hp.indexer_top_k / self.hp.indexer_kpool).max(1) as i32;
        let max_sel = self.scratch.max_sel as i32;
        let kq_scale = 1.0f32 / (self.hp.key_length_mla as f32).sqrt();
        let w_scale = 1.0f32 / ((self.hp.indexer_n_head * self.hp.indexer_head_size) as f32).sqrt();
        let n_head = self.hp.n_head as i32;
        let q_lora = self.hp.q_lora_rank as i32;
        let kv_lora = self.hp.kv_lora_rank as i32;
        let d_qk = self.hp.key_length_mla as i32;
        let d_v = self.hp.value_length_mla as i32;
        let idx_dim = self.hp.indexer_head_size as i32;
        let n_idx_h = self.hp.indexer_n_head as i32;

        k.embed_gather(
            stream,
            self.tok_embd.as_u8_ptr(),
            d_tok_base,
            self.scratch.cur.as_mut_ptr(),
            n_embd,
            self.tok_embd.qt,
            nt_i,
        )?;
        if self.hp.hc_count > 1 {
            k.repeat_hc(
                stream,
                self.scratch.cur.as_ptr(),
                self.scratch.res_hc.as_mut_ptr(),
                n_embd,
                hc,
                nt_i,
            )?;
        }

        let mut staging_cursor = 0usize;
        let any_shared_indexer = self
            .hp
            .is_indexer_full
            .iter()
            .take(self.hp.trunk_block_count)
            .any(|&f| !f);

        for il in 0..self.hp.trunk_block_count {
            {
                let layer = &self.layers[il];

                // 1. Pre-Attn (mHC Sinkhorn-20 if hc_count > 1) + RMSNorm
                if let Some(ref mhc) = layer.mhc {
                    k.rmsnorm_noweight(
                        stream,
                        self.scratch.res_hc.as_ptr(),
                        self.scratch.work0.as_mut_ptr(),
                        nt_i,
                        hc_dim,
                        eps_rms,
                    )?;
                    k.gemm_quant(
                        stream,
                        mhc.hc_attn_fn.as_u8_ptr(),
                        self.scratch.work0.as_ptr(),
                        self.scratch.hc_mixes.as_mut_ptr(),
                        mhc.hc_attn_fn.ne1 as i32,
                        mhc.hc_attn_fn.ne0 as i32,
                        mhc.hc_attn_fn.qt,
                        nt_u,
                    )?;
                    k.mhc_sinkhorn_pre(
                        stream,
                        self.scratch.res_hc.as_ptr(),
                        self.scratch.hc_mixes.as_ptr(),
                        mhc.hc_attn_scale.as_f32_ptr(),
                        mhc.hc_attn_base.as_f32_ptr(),
                        self.scratch.cur.as_mut_ptr(),
                        self.scratch.hc_post.as_mut_ptr(),
                        self.scratch.hc_comb.as_mut_ptr(),
                        n_embd,
                        hc_eps,
                        sinkhorn_iters,
                        nt_i,
                    )?;
                }
                k.rmsnorm_grouped(
                    stream,
                    self.scratch.cur.as_ptr(),
                    layer.attn_norm.as_f32_ptr(),
                    self.scratch.cur_norm.as_mut_ptr(),
                    nt_u,
                    n_embd,
                    1,
                    eps_rms,
                )?;

                // 2. Attention: KDA or NoPE Sparse MLA + KPool
                match &layer.attn {
                    GlmAttnWeights::Kda(kda) => {
                        let w1 = self.scratch.work1.as_mut_ptr();
                        let w0 = self.scratch.work0.as_mut_ptr();
                        let q_raw = w1;
                        let k_raw = unsafe { w1.add(total_nt * kda_d_inner) };
                        let v_raw = unsafe { w1.add(2 * total_nt * kda_d_inner) };

                        k.gemm_quant(stream, kda.wq.as_u8_ptr(), self.scratch.cur_norm.as_ptr(), q_raw, kda_d_inner_i, n_embd, kda.wq.qt, nt_u)?;
                        k.gemm_quant(stream, kda.wk.as_u8_ptr(), self.scratch.cur_norm.as_ptr(), k_raw, kda_d_inner_i, n_embd, kda.wk.qt, nt_u)?;
                        k.gemm_quant(stream, kda.wv.as_u8_ptr(), self.scratch.cur_norm.as_ptr(), v_raw, kda_d_inner_i, n_embd, kda.wv.qt, nt_u)?;

                        let q_conv = w0;
                        let k_conv = unsafe { w0.add(total_nt * kda_d_inner) };
                        let v_conv = unsafe { w0.add(2 * total_nt * kda_d_inner) };

                        for m in &metas {
                            let snap_conv_base = m.snap_off.map_or(std::ptr::null_mut(), |so| unsafe {
                                self.spec_snaps
                                    .conv_snaps
                                    .as_mut_ptr()
                                    .add(so * self.spec_snaps.conv_slot_stride)
                            });
                            let cs_base = unsafe {
                                self.state_pool.recr_slots[m.recr_slot]
                                    .conv_states
                                    .as_mut_ptr()
                                    .add(kda.kda_idx * conv_layer_elems)
                            };
                            for (seg, (src_seg, dst_seg, cw)) in [
                                (q_raw as *const f32, q_conv, &kda.conv_q),
                                (k_raw as *const f32, k_conv, &kda.conv_k),
                                (v_raw as *const f32, v_conv, &kda.conv_v),
                            ]
                            .into_iter()
                            .enumerate()
                            {
                                k.ssm_conv1d_silu_with_snap(
                                    stream,
                                    unsafe { cs_base.add(seg * conv_seg_elems) },
                                    unsafe { src_seg.add(m.off * kda_d_inner) },
                                    cw.as_f32_ptr(),
                                    unsafe { dst_seg.add(m.off * kda_d_inner) },
                                    kda_d_inner_i,
                                    conv_kernel,
                                    m.len as i32,
                                    snap_conv_base,
                                    self.spec_snaps.conv_slot_stride,
                                    kda.kda_idx * conv_layer_elems + seg * conv_seg_elems,
                                )?;
                            }
                        }

                        // Now `work1` is free for `raw_f`, `g1`, `g2`!
                        let raw_f = w1;
                        let g1 = unsafe { w1.add(total_nt * kda_d_inner) };
                        let g2 = unsafe { w1.add(2 * total_nt * kda_d_inner) };
                        k.gemm_quant(stream, kda.ssm_f_a.as_u8_ptr(), self.scratch.cur_norm.as_ptr(), self.scratch.lo.as_mut_ptr(), kda.ssm_f_a.ne1 as i32, n_embd, kda.ssm_f_a.qt, nt_u)?;
                        k.gemm_quant(stream, kda.ssm_f_b.as_u8_ptr(), self.scratch.lo.as_ptr(), raw_f, kda_d_inner_i, kda.ssm_f_b.ne0 as i32, kda.ssm_f_b.qt, nt_u)?;
                        k.gemm_quant(stream, kda.ssm_beta.as_u8_ptr(), self.scratch.cur_norm.as_ptr(), self.scratch.hc_mixes.as_mut_ptr(), n_head_kda, n_embd, kda.ssm_beta.qt, nt_u)?;
                        k.kda_gate_beta(
                            stream,
                            raw_f,
                            kda.ssm_dt.as_f32_ptr(),
                            kda.ssm_a.as_f32_ptr(),
                            self.scratch.hc_mixes.as_ptr(),
                            g1,
                            self.scratch.beta.as_mut_ptr(),
                            n_head_kda,
                            self.hp.kda_head_dim as i32,
                            self.hp.kda_gate_lower_bound,
                            nt_i,
                        )?;

                        let kda_out = unsafe { w0.add(3 * total_nt * kda_d_inner) };
                        for m in &metas {
                            let snap_kda_base = m.snap_off.map_or(std::ptr::null_mut(), |so| unsafe {
                                self.spec_snaps
                                    .kda_snaps
                                    .as_mut_ptr()
                                    .add(so * self.spec_snaps.kda_slot_stride)
                            });
                            let kda_ptr = unsafe {
                                self.state_pool.recr_slots[m.recr_slot]
                                    .kda_states
                                    .as_mut_ptr()
                                    .add(kda.kda_idx * kda_layer_elems)
                            };
                            if snap_kda_base.is_null() {
                                k.kda_step(
                                    stream,
                                    unsafe { q_conv.add(m.off * kda_d_inner) },
                                    unsafe { k_conv.add(m.off * kda_d_inner) },
                                    unsafe { v_conv.add(m.off * kda_d_inner) },
                                    unsafe { g1.add(m.off * kda_d_inner) },
                                    unsafe { self.scratch.beta.as_ptr().add(m.off * self.hp.n_head) },
                                    kda_ptr,
                                    unsafe { kda_out.add(m.off * kda_d_inner) },
                                    n_head_kda,
                                    m.len as i32,
                                    1e-6,
                                )?;
                            } else {
                                k.kda_step_decode_with_snap(
                                    stream,
                                    unsafe { q_conv.add(m.off * kda_d_inner) },
                                    unsafe { k_conv.add(m.off * kda_d_inner) },
                                    unsafe { v_conv.add(m.off * kda_d_inner) },
                                    unsafe { g1.add(m.off * kda_d_inner) },
                                    unsafe { self.scratch.beta.as_ptr().add(m.off * self.hp.n_head) },
                                    kda_ptr,
                                    unsafe { kda_out.add(m.off * kda_d_inner) },
                                    n_head_kda,
                                    m.len as i32,
                                    1e-6,
                                    snap_kda_base,
                                    self.spec_snaps.kda_slot_stride,
                                    kda.kda_idx * kda_layer_elems,
                                )?;
                            }
                        }

                        k.gemm_quant(stream, kda.ssm_g_a.as_u8_ptr(), self.scratch.cur_norm.as_ptr(), self.scratch.lo.as_mut_ptr(), kda.ssm_g_a.ne1 as i32, n_embd, kda.ssm_g_a.qt, nt_u)?;
                        k.gemm_quant(stream, kda.ssm_g_b.as_u8_ptr(), self.scratch.lo.as_ptr(), g2, kda_d_inner_i, kda.ssm_g_b.ne0 as i32, kda.ssm_g_b.qt, nt_u)?;
                        k.norm_gated_sigmoid(
                            stream,
                            kda_out,
                            kda.ssm_norm.as_f32_ptr(),
                            g2,
                            raw_f,
                            self.hp.kda_head_dim as i32,
                            nt_i * n_head_kda,
                            eps_rms,
                        )?;
                        k.gemm_quant(
                            stream,
                            kda.wo.as_u8_ptr(),
                            raw_f,
                            self.scratch.sub_out.as_mut_ptr(),
                            n_embd,
                            kda_d_inner_i,
                            kda.wo.qt,
                            nt_u,
                        )?;
                        if let Some(lp) =
                            self.lora.active().and_then(|a| a.layers[il].attn_out.as_ref())
                        {
                            lp.apply(
                                k,
                                stream,
                                raw_f,
                                self.scratch.sub_out.as_mut_ptr(),
                                nt_i,
                            )?;
                        }
                    }
                    GlmAttnWeights::Mla(mla) => {
                        let rope_dim_u = self.hp.rope_dim_count;
                        let rope_dim_i = rope_dim_u as i32;
                        let d_nope_i = d_qk - rope_dim_i;
                        let d_nope_u = d_nope_i as usize;
                        let mla_layer = &mut self.state_pool.mla_layers[mla.mla_idx];
                        let d_meta_base = self.scratch.d_meta.as_ptr();

                        k.gemm_quant(stream, mla.q_a.as_u8_ptr(), self.scratch.cur_norm.as_ptr(), self.scratch.qr.as_mut_ptr(), q_lora, n_embd, mla.q_a.qt, nt_u)?;
                        k.rmsnorm_grouped(stream, self.scratch.qr.as_ptr(), mla.q_a_norm.as_f32_ptr(), self.scratch.qr.as_mut_ptr(), nt_u, q_lora, 1, eps_rms)?;

                        if rope_dim_u > 0 {
                            k.gemm_quant(stream, mla.q_b.as_u8_ptr(), self.scratch.qr.as_ptr(), self.scratch.work0.as_mut_ptr(), n_head * d_qk, q_lora, mla.q_b.qt, nt_u)?;
                            for m in &metas {
                                k.mla_q_split_rope_interleave(
                                    stream,
                                    unsafe { self.scratch.work0.as_ptr().add(m.off * self.hp.n_head * self.hp.key_length_mla) },
                                    unsafe { self.scratch.work1.as_mut_ptr().add(m.off * self.hp.n_head * d_nope_u) },
                                    unsafe { self.scratch.q_pe.as_mut_ptr().add(m.off * self.hp.n_head * rope_dim_u) },
                                    n_head,
                                    d_nope_i,
                                    rope_dim_i,
                                    m.start_pos as i32,
                                    self.hp.rope_freq_base,
                                    m.len as i32,
                                )?;
                            }
                            let kb_rb = mla.k_b.qt.row_bytes(d_nope_u);
                            k.batched_head_gemm_quant(
                                stream,
                                mla.k_b.as_u8_ptr(),
                                self.scratch.work1.as_ptr(),
                                self.scratch.work0.as_mut_ptr(),
                                nt_i,
                                n_head,
                                kv_lora,
                                d_nope_i,
                                self.hp.kv_lora_rank * kb_rb,
                                kb_rb,
                                mla.k_b.qt,
                            )?;

                            let kv_mqa_stride = self.hp.kv_lora_rank + rope_dim_u;
                            k.gemm_quant(stream, mla.kv_a_mqa.as_u8_ptr(), self.scratch.cur_norm.as_ptr(), self.scratch.kv_mqa_raw.as_mut_ptr(), kv_mqa_stride as i32, n_embd, mla.kv_a_mqa.qt, nt_u)?;
                            for m in &metas {
                                let d_pids = unsafe { d_meta_base.add(m.pids_off) };
                                let d_poffs = unsafe { d_meta_base.add(m.poffs_off) };
                                k.mla_split_kv_rope_append(
                                    stream,
                                    unsafe { self.scratch.kv_mqa_raw.as_ptr().add(m.off * kv_mqa_stride) },
                                    unsafe { self.scratch.kv_cmpr.as_mut_ptr().add(m.off * self.hp.kv_lora_rank) },
                                    mla_layer.k_pe_pages.as_mut_ptr(),
                                    d_pids,
                                    d_poffs,
                                    kv_lora,
                                    rope_dim_i,
                                    pg_sz,
                                    m.start_pos as i32,
                                    self.hp.rope_freq_base,
                                    m.len as i32,
                                )?;
                            }
                        } else {
                            k.gemm_quant(stream, mla.q_b.as_u8_ptr(), self.scratch.qr.as_ptr(), self.scratch.work1.as_mut_ptr(), n_head * d_qk, q_lora, mla.q_b.qt, nt_u)?;
                            let kb_rb = mla.k_b.qt.row_bytes(self.hp.key_length_mla);
                            k.batched_head_gemm_quant(
                                stream,
                                mla.k_b.as_u8_ptr(),
                                self.scratch.work1.as_ptr(),
                                self.scratch.work0.as_mut_ptr(),
                                nt_i,
                                n_head,
                                kv_lora,
                                d_qk,
                                self.hp.kv_lora_rank * kb_rb,
                                kb_rb,
                                mla.k_b.qt,
                            )?;
                            k.gemm_quant(stream, mla.kv_a_mqa.as_u8_ptr(), self.scratch.cur_norm.as_ptr(), self.scratch.kv_cmpr.as_mut_ptr(), kv_lora, n_embd, mla.kv_a_mqa.qt, nt_u)?;
                        }
                        k.rmsnorm_grouped(stream, self.scratch.kv_cmpr.as_ptr(), mla.kv_a_norm.as_f32_ptr(), self.scratch.kv_cmpr.as_mut_ptr(), nt_u, kv_lora, 1, eps_rms)?;

                        if let Some(ref idx_w) = mla.indexer {
                            k.gemm_quant(stream, idx_w.attn_q_b.as_u8_ptr(), self.scratch.qr.as_ptr(), self.scratch.iq.as_mut_ptr(), n_idx_h * idx_dim, q_lora, idx_w.attn_q_b.qt, nt_u)?;
                            k.gemm_quant(stream, idx_w.attn_k.as_u8_ptr(), self.scratch.cur_norm.as_ptr(), self.scratch.ik.as_mut_ptr(), idx_dim, n_embd, idx_w.attn_k.qt, nt_u)?;
                            k.layernorm(stream, self.scratch.ik.as_ptr(), idx_w.k_norm_w.as_f32_ptr(), idx_w.k_norm_b.as_f32_ptr(), self.scratch.ik.as_mut_ptr(), idx_dim, nt_i, eps_ln)?;
                            if let Some(ref kpool_gate) = idx_w.kpool_gate {
                                k.gemm_quant(stream, kpool_gate.as_u8_ptr(), self.scratch.cur_norm.as_ptr(), self.scratch.ig.as_mut_ptr(), idx_dim, n_embd, kpool_gate.qt, nt_u)?;
                            }
                            k.gemm_quant(stream, idx_w.proj.as_u8_ptr(), self.scratch.cur_norm.as_ptr(), self.scratch.iw.as_mut_ptr(), n_idx_h, n_embd, idx_w.proj.qt, nt_u)?;
                        }

                        let q_abs_width = self.hp.n_head * self.hp.kv_lora_rank;
                        let q_pe_width = self.hp.n_head * rope_dim_u;
                        let idx_q_width = self.hp.indexer_n_head * self.hp.indexer_head_size;

                        for m in &metas {
                            let d_pids = unsafe { d_meta_base.add(m.pids_off) };
                            let d_poffs = unsafe { d_meta_base.add(m.poffs_off) };
                            let d_tbl = unsafe { d_meta_base.add(m.pages_off) };
                            k.mla_kv_fp8_append(
                                stream,
                                unsafe { self.scratch.kv_cmpr.as_ptr().add(m.off * self.hp.kv_lora_rank) },
                                mla_layer.c_pages.as_mut_ptr(),
                                mla_layer.c_scales.as_mut_ptr(),
                                d_pids,
                                d_poffs,
                                kv_lora,
                                pg_sz,
                                m.len as i32,
                            )?;

                            if let Some(ref idx_w) = mla.indexer {
                                if self.hp.indexer_kpool == 1 {
                                    k.dsa_idx_rope_append(
                                        stream,
                                        unsafe { self.scratch.iq.as_mut_ptr().add(m.off * idx_q_width) },
                                        unsafe { self.scratch.ik.as_ptr().add(m.off * self.hp.indexer_head_size) },
                                        mla_layer.kpool_pages.as_mut_ptr(),
                                        d_pids,
                                        d_poffs,
                                        n_idx_h,
                                        idx_dim,
                                        rope_dim_i,
                                        pg_sz,
                                        m.start_pos as i32,
                                        self.hp.rope_freq_base,
                                        m.len as i32,
                                    )?;
                                } else if let Some(ref kpool_ape) = idx_w.kpool_ape {
                                    let snap_ik_base = m.snap_off.map_or(std::ptr::null_mut(), |so| unsafe {
                                        self.spec_snaps
                                            .tail_ik_snaps
                                            .as_mut_ptr()
                                            .add(so * self.spec_snaps.tail_slot_stride)
                                    });
                                    let snap_ig_base = m.snap_off.map_or(std::ptr::null_mut(), |so| unsafe {
                                        self.spec_snaps
                                            .tail_ig_snaps
                                            .as_mut_ptr()
                                            .add(so * self.spec_snaps.tail_slot_stride)
                                    });
                                    let tail_off = mla.tail_slot * tail_layer_elems;
                                    let rslot = &mut self.state_pool.recr_slots[m.recr_slot];
                                    k.kpool_compress_append_with_snap(
                                        stream,
                                        unsafe { self.scratch.ik.as_ptr().add(m.off * self.hp.indexer_head_size) },
                                        unsafe { self.scratch.ig.as_ptr().add(m.off * self.hp.indexer_head_size) },
                                        kpool_ape.as_f32_ptr(),
                                        d_pids,
                                        m.start_pos as i32,
                                        m.len as i32,
                                        idx_dim,
                                        pg_sz,
                                        unsafe { rslot.kpool_tail_ik.as_mut_ptr().add(tail_off) },
                                        unsafe { rslot.kpool_tail_ig.as_mut_ptr().add(tail_off) },
                                        mla_layer.kpool_pages.as_mut_ptr(),
                                        snap_ik_base,
                                        snap_ig_base,
                                        self.spec_snaps.tail_slot_stride,
                                        tail_off,
                                    )?;
                                }
                            }

                            let mut t0 = 0usize;
                            while t0 < m.len {
                                let cnt = (m.len - t0).min(INDEXER_CHUNK_T);
                                let sel_row_off = if any_shared_indexer { m.off + t0 } else { 0 };
                                let sel_i_mut = unsafe {
                                    self.scratch.sel_indices.as_mut_ptr().add(sel_row_off * self.scratch.max_sel)
                                };
                                let sel_c_mut = unsafe { self.scratch.sel_counts.as_mut_ptr().add(sel_row_off) };
                                if mla.indexer.is_some() {
                                    if self.hp.indexer_kpool == 1 {
                                        k.dsa_lightning_select(
                                            stream,
                                            unsafe { self.scratch.iq.as_ptr().add((m.off + t0) * idx_q_width) },
                                            unsafe { self.scratch.iw.as_ptr().add((m.off + t0) * self.hp.indexer_n_head) },
                                            mla_layer.kpool_pages.as_ptr(),
                                            d_tbl,
                                            self.scratch.scores.as_mut_ptr(),
                                            self.scratch.score_stride as i32,
                                            sel_i_mut,
                                            sel_c_mut,
                                            max_sel,
                                            n_idx_h,
                                            pg_sz,
                                            self.hp.indexer_top_k as i32,
                                            (m.start_pos + t0) as i32,
                                            w_scale,
                                            cnt as i32,
                                        )?;
                                    } else {
                                        k.kpool_lightning_select(
                                            stream,
                                            unsafe { self.scratch.iq.as_ptr().add((m.off + t0) * idx_q_width) },
                                            unsafe { self.scratch.iw.as_ptr().add((m.off + t0) * self.hp.indexer_n_head) },
                                            mla_layer.kpool_pages.as_ptr(),
                                            d_tbl,
                                            self.scratch.scores.as_mut_ptr(),
                                            self.scratch.score_stride as i32,
                                            sel_i_mut,
                                            sel_c_mut,
                                            max_sel,
                                            n_idx_h,
                                            pools_per_page,
                                            top_k_pools,
                                            (m.start_pos + t0) as i32,
                                            w_scale,
                                            cnt as i32,
                                        )?;
                                    }
                                }
                                if rope_dim_u > 0 {
                                    k.mla_rope_flash_decode(
                                        stream,
                                        unsafe { self.scratch.work0.as_ptr().add((m.off + t0) * q_abs_width) },
                                        unsafe { self.scratch.q_pe.as_ptr().add((m.off + t0) * q_pe_width) },
                                        mla_layer.c_pages.as_ptr(),
                                        mla_layer.c_scales.as_ptr(),
                                        mla_layer.k_pe_pages.as_ptr(),
                                        d_tbl,
                                        sel_i_mut as *const i32,
                                        sel_c_mut as *const i32,
                                        max_sel,
                                        m.total_seq_len as i32,
                                        pg_sz,
                                        n_head,
                                        kq_scale,
                                        (m.start_pos + t0) as i32,
                                        cnt as i32,
                                        unsafe { self.scratch.work1.as_mut_ptr().add((m.off + t0) * q_abs_width) },
                                    )?;
                                } else {
                                    k.mla_nope_flash_decode(
                                        stream,
                                        unsafe { self.scratch.work0.as_ptr().add((m.off + t0) * q_abs_width) },
                                        mla_layer.c_pages.as_ptr(),
                                        mla_layer.c_scales.as_ptr(),
                                        d_tbl,
                                        sel_i_mut as *const i32,
                                        sel_c_mut as *const i32,
                                        max_sel,
                                        m.total_seq_len as i32,
                                        pg_sz,
                                        n_head,
                                        kq_scale,
                                        (m.start_pos + t0) as i32,
                                        cnt as i32,
                                        unsafe { self.scratch.work1.as_mut_ptr().add((m.off + t0) * q_abs_width) },
                                    )?;
                                }
                                t0 += cnt;
                            }
                        }

                        let vb_rb = mla.v_b.qt.row_bytes(self.hp.kv_lora_rank);
                        k.batched_head_gemm_quant(
                            stream,
                            mla.v_b.as_u8_ptr(),
                            self.scratch.work1.as_ptr(),
                            self.scratch.work0.as_mut_ptr(),
                            nt_i,
                            n_head,
                            d_v,
                            kv_lora,
                            self.hp.value_length_mla * vb_rb,
                            vb_rb,
                            mla.v_b.qt,
                        )?;
                        k.gemm_quant(
                            stream,
                            mla.wo.as_u8_ptr(),
                            self.scratch.work0.as_ptr(),
                            self.scratch.sub_out.as_mut_ptr(),
                            n_embd,
                            n_head * d_v,
                            mla.wo.qt,
                            nt_u,
                        )?;
                        if let Some(lp) =
                            self.lora.active().and_then(|a| a.layers[il].attn_out.as_ref())
                        {
                            lp.apply(
                                k,
                                stream,
                                self.scratch.work0.as_ptr(),
                                self.scratch.sub_out.as_mut_ptr(),
                                nt_i,
                            )?;
                        }
                    }
                }

                // 3. Post-Attn + Pre-FFN (mHC Sinkhorn-20 if hc_count > 1, else standard residual add) + RMSNorm
                if let Some(ref mhc) = layer.mhc {
                    k.mhc_post_combine(
                        stream,
                        self.scratch.sub_out.as_ptr(),
                        self.scratch.res_hc.as_ptr(),
                        self.scratch.hc_post.as_ptr(),
                        self.scratch.hc_comb.as_ptr(),
                        self.scratch.res_hc.as_mut_ptr(),
                        n_embd,
                        nt_i,
                    )?;
                    k.rmsnorm_noweight(
                        stream,
                        self.scratch.res_hc.as_ptr(),
                        self.scratch.work0.as_mut_ptr(),
                        nt_i,
                        hc_dim,
                        eps_rms,
                    )?;
                    k.gemm_quant(
                        stream,
                        mhc.hc_ffn_fn.as_u8_ptr(),
                        self.scratch.work0.as_ptr(),
                        self.scratch.hc_mixes.as_mut_ptr(),
                        mhc.hc_ffn_fn.ne1 as i32,
                        mhc.hc_ffn_fn.ne0 as i32,
                        mhc.hc_ffn_fn.qt,
                        nt_u,
                    )?;
                    k.mhc_sinkhorn_pre(
                        stream,
                        self.scratch.res_hc.as_ptr(),
                        self.scratch.hc_mixes.as_ptr(),
                        mhc.hc_ffn_scale.as_f32_ptr(),
                        mhc.hc_ffn_base.as_f32_ptr(),
                        self.scratch.cur.as_mut_ptr(),
                        self.scratch.hc_post.as_mut_ptr(),
                        self.scratch.hc_comb.as_mut_ptr(),
                        n_embd,
                        hc_eps,
                        sinkhorn_iters,
                        nt_i,
                    )?;
                } else {
                    k.add(
                        stream,
                        self.scratch.cur.as_ptr(),
                        self.scratch.sub_out.as_ptr(),
                        self.scratch.cur.as_mut_ptr(),
                        nt_i * n_embd,
                    )?;
                }
                k.rmsnorm_grouped(
                    stream,
                    self.scratch.cur.as_ptr(),
                    layer.ffn_norm.as_f32_ptr(),
                    self.scratch.cur_norm.as_mut_ptr(),
                    nt_u,
                    n_embd,
                    1,
                    eps_rms,
                )?;
            }

            // 4. FFN: Leading Dense (il < 3) vs 3-Regime Clamped MoE + Unweighted Shared Expert
            let is_dense = matches!(self.layers[il].ffn, GlmFfnWeights::Dense { .. });
            if is_dense {
                let GlmFfnWeights::Dense { ref gate, ref up, ref down } = self.layers[il].ffn else {
                    unreachable!();
                };
                let limit = *self.hp.swiglu_clamp_shexp.get(il).unwrap_or(&10.0);
                run_clamped_ffn(
                    k,
                    stream,
                    gate,
                    up,
                    down,
                    &self.scratch.cur_norm,
                    self.scratch.work0.as_mut_ptr(),
                    self.scratch.work1.as_mut_ptr(),
                    self.scratch.sub_out.as_mut_ptr(),
                    n_embd,
                    nt_i,
                    limit,
                )?;
            } else {
                let layer_all_gpu = self.calib_stats.is_none()
                    && matches!(
                        self.layers[il].ffn,
                        GlmFfnWeights::Moe { ref gpu_moe, ref gate_inp, .. }
                        if gpu_moe.as_ref().is_some_and(|gm| gm.slot_to_exp.len() >= gate_inp.ne1)
                    );
                if !layer_all_gpu {
                    if total_nt <= CPU_MOE_MAX_T {
                        self.scratch.cur_norm.copy_slice_to_host(
                            0,
                            &mut self.scratch.h_cur.as_mut_slice()[..total_nt * n_embd_u],
                            stream,
                        )?;
                    } else if self.calib_stats.is_none() && total_nt > 256 {
                        self.cold_moe.cur_ready_ev.record(stream)?;
                        self.cold_moe.cur_d2h_stream.wait_event(&self.cold_moe.cur_ready_ev)?;
                        self.scratch.cur_norm.copy_slice_to_host(
                            0,
                            &mut self.scratch.h_cur.as_mut_slice()[..total_nt * n_embd_u],
                            &self.cold_moe.cur_d2h_stream,
                        )?;
                        self.cold_moe.cur_d2h_ev.record(&self.cold_moe.cur_d2h_stream)?;
                    }
                }

                let layer_lora = self.lora.active().and_then(|a| a.layers.get(il));
                let routed_scale_mult = self
                    .lora
                    .active()
                    .and_then(|a| a.layer_routed_scales.get(il).copied())
                    .unwrap_or(1.0);
                Self::run_hybrid_moe_layer(
                    k,
                    stream,
                    &self.d2h_ev,
                    il,
                    &mut self.layers[il],
                    &mut self.cold_moe,
                    self.spec_snaps.kda_snaps.as_mut_ptr() as *mut u8,
                    &mut self.staging,
                    &mut self.scratch,
                    &self.cpu_pool,
                    &self.all_cpu_e2s,
                    &self.hp,
                    total_nt,
                    total_nt > 256 && self.calib_stats.is_none(),
                    &mut staging_cursor,
                    &mut self.stats.moe_lookups,
                    &mut self.stats.moe_hits,
                    self.calib_stats.as_deref_mut(),
                    layer_lora,
                    routed_scale_mult,
                )?;
                if let Some(ref mut hc_acc) = self.heal_capture
                    && !hc_acc.only_final
                    && il >= hc_acc.leading_dense
                {
                    let slot = il - hc_acc.leading_dense;
                    if let Some(ls) = hc_acc.moe_layers.get_mut(slot) {
                        let len = total_nt * n_embd_u;
                        hc_acc.tmp_f32.resize(len, 0.0);
                        self.scratch.cur_norm.copy_slice_to_host(0, &mut hc_acc.tmp_f32, stream)?;
                        stream.synchronize()?;
                        ls.h_in_bf16.extend(hc_acc.tmp_f32.iter().map(|&v| f32_to_bf16_bits(v)));
                        self.scratch.sub_out.copy_slice_to_host(0, &mut hc_acc.tmp_f32, stream)?;
                        stream.synchronize()?;
                        ls.y_out_bf16.extend(hc_acc.tmp_f32.iter().map(|&v| f32_to_bf16_bits(v)));
                    }
                }
            }

            // 5. Post-FFN residual combine
            if self.hp.hc_count > 1 {
                k.mhc_post_combine(
                    stream,
                    self.scratch.sub_out.as_ptr(),
                    self.scratch.res_hc.as_ptr(),
                    self.scratch.hc_post.as_ptr(),
                    self.scratch.hc_comb.as_ptr(),
                    self.scratch.res_hc.as_mut_ptr(),
                    n_embd,
                    nt_i,
                )?;
            } else {
                k.add(
                    stream,
                    self.scratch.cur.as_ptr(),
                    self.scratch.sub_out.as_ptr(),
                    self.scratch.cur.as_mut_ptr(),
                    nt_i * n_embd,
                )?;
            }
        }

        // Collapse 4 mHC streams (when hc_count > 1) -> RMSNorm(output_norm) into `self.scratch.work0` (`h_nextn`)!
        if self.hp.hc_count > 1 {
            k.mhc_mean_4(
                stream,
                self.scratch.res_hc.as_ptr(),
                self.scratch.cur.as_mut_ptr(),
                n_embd,
                nt_i,
            )?;
        }
        k.rmsnorm_grouped(
            stream,
            self.scratch.cur.as_ptr(),
            self.output_norm.as_f32_ptr(),
            self.scratch.work0.as_mut_ptr(),
            nt_u,
            n_embd,
            1,
            eps_rms,
        )?;
        if let Some(ref mut hc_acc) = self.heal_capture {
            let len = total_nt * n_embd_u;
            hc_acc.tmp_f32.resize(len, 0.0);
            self.scratch.work0.copy_slice_to_host(0, &mut hc_acc.tmp_f32, stream)?;
            stream.synchronize()?;
            hc_acc.h_final_bf16.extend(hc_acc.tmp_f32.iter().map(|&v| f32_to_bf16_bits(v)));
        }

        Ok((row_slices, start_positions, total_nt))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_hybrid_moe_layer(
        k: &HipKernels,
        stream: &HipStream,
        d2h_ev: &HipEvent,
        il: usize,
        layer: &mut GlmLayerWeights,
        cold_moe: &mut GlmColdMoeGpu,
        kda_snaps_ptr: *mut u8,
        staging: &mut PinnedHostBuffer<u8>,
        scratch: &mut GlmScratch,
        cpu_pool: &PinnedPool,
        all_cpu_e2s: &[i32],
        hp: &Glm5NextHyperParams,
        nt: usize,
        cur_d2h_avail: bool,
        staging_cursor: &mut usize,
        stat_lookups: &mut u64,
        stat_hits: &mut u64,
        mut calib: Option<&mut GlmCalibStats>,
        layer_lora: Option<&LayerLoraSlots>,
        routed_scale_mult: f32,
    ) -> Result<(), ModelError> {
        let GlmFfnWeights::Moe {
            ref gate_inp,
            ref exp_probs_b,
            ref gate_shexp,
            ref up_shexp,
            ref down_shexp,
            ref mut gpu_moe,
            cpu_moe,
        } = layer.ffn
        else {
            unreachable!();
        };

        let nt_u = nt as u32;
        let nt_i = nt as i32;
        let n_embd = hp.n_embd as i32;
        let n_ff = hp.n_ff_exp as i32;
        let top_k = hp.expert_used_count as i32;
        let layer_n_exp = gate_inp.ne1;
        let n_exp = layer_n_exp as i32;
        let clamp_exp = *hp.swiglu_clamp_exp.get(il).unwrap_or(&10.0);
        let clamp_sh = *hp.swiglu_clamp_shexp.get(il).unwrap_or(&10.0);
        let cur_len = nt * hp.n_embd;
        let topk_len = nt * hp.expert_used_count;
        let small_cpu_path = nt <= CPU_MOE_MAX_T;
        let n_exp_u = layer_n_exp.min(512);

        k.gemm_quant(
            stream,
            gate_inp.as_u8_ptr(),
            scratch.cur_norm.as_ptr(),
            scratch.router_logits.as_mut_ptr(),
            n_exp,
            n_embd,
            gate_inp.qt,
            nt_u,
        )?;
        if let Some(lp) = layer_lora.and_then(|l| l.router.as_ref()) {
            lp.apply(
                k,
                stream,
                scratch.cur_norm.as_ptr(),
                scratch.router_logits.as_mut_ptr(),
                nt_i,
            )?;
        }
        k.moe_topk_sigmoid_bias(
            stream,
            scratch.router_logits.as_ptr(),
            exp_probs_b.as_f32_ptr(),
            scratch.top_idx.as_mut_ptr(),
            scratch.top_wts.as_mut_ptr(),
            nt_i,
            n_exp,
            top_k,
            hp.expert_weights_norm,
            hp.expert_weights_scale * routed_scale_mult,
        )?;

        if let Some(gm) = gpu_moe.as_mut() {
            let max_buckets = gm.slot_to_exp.len().min(topk_len) as u32;
            let all_gpu = gm.slot_to_exp.len() >= layer_n_exp && calib.is_none();
            if small_cpu_path {
                if nt > 16 && !all_gpu && calib.is_none() {
                    scratch.top_idx.copy_slice_to_host(
                        0,
                        &mut scratch.h_top_idx.as_mut_slice()[..topk_len],
                        stream,
                    )?;
                    d2h_ev.record(stream)?;
                    d2h_ev.synchronize()?;

                    gm.cur_stamp += 1;
                    let stamp = gm.cur_stamp;
                    let mut unique_hit_slots = 0usize;
                    let mut miss_freq = [0u16; 512];
                    let mut cand = Vec::with_capacity(64);
                    for &ex_i in &scratch.h_top_idx.as_slice()[..topk_len] {
                        if ex_i >= 0 && (ex_i as usize) < n_exp_u {
                            let ex = ex_i as usize;
                            let slot = gm.exp_to_slot_host[ex];
                            if slot >= 0 {
                                let s = slot as usize;
                                if gm.slot_stamp[s] != stamp {
                                    gm.slot_stamp[s] = stamp;
                                    unique_hit_slots += 1;
                                    if gm.slot_ref[s] < 3 {
                                        gm.slot_ref[s] += 1;
                                    }
                                }
                            } else {
                                if miss_freq[ex] == 0 {
                                    cand.push(ex);
                                }
                                miss_freq[ex] = miss_freq[ex].saturating_add(1);
                            }
                        }
                    }
                    cand.sort_unstable();
                    let avail = gm.slot_to_exp.len().saturating_sub(unique_hit_slots);
                    let promo: Vec<usize> = cand.into_iter().filter(|&ex| miss_freq[ex] >= 2).take(avail).collect();
                    if !promo.is_empty() {
                        cold_moe.sync_h2d()?;
                        page_missed_experts_pool(stream, gm, &cpu_moe, staging, cpu_pool, &promo)?;
                    }
                }

                k.moe_build_buckets(
                    stream,
                    scratch.top_idx.as_ptr(),
                    gm.exp_to_slot.as_ptr(),
                    scratch.act_slots.as_mut_ptr(),
                    scratch.bkt_offs.as_mut_ptr(),
                    scratch.bkt_assigns.as_mut_ptr(),
                    scratch.d_n_act.as_mut_ptr(),
                    scratch.d_miss.as_mut_ptr(),
                    topk_len as i32,
                    n_exp,
                )?;
                if !all_gpu {
                    k.moe_pack_meta_d2h(
                        stream,
                        scratch.d_miss.as_ptr(),
                        scratch.top_idx.as_ptr(),
                        scratch.top_wts.as_ptr(),
                        scratch.h_moe_xfer.as_mut_ptr(),
                        topk_len as i32,
                    )?;
                    d2h_ev.record(stream)?;
                }

                k.moe_gate_up_bucketed_clamped(
                    stream,
                    gm.gate.as_u8_ptr(),
                    gm.gate_exp_stride,
                    gm.up.as_u8_ptr(),
                    gm.up_exp_stride,
                    scratch.act_slots.as_ptr(),
                    scratch.bkt_offs.as_ptr(),
                    scratch.bkt_assigns.as_ptr(),
                    scratch.d_n_act.as_ptr(),
                    scratch.cur_norm.as_ptr(),
                    scratch.work0.as_mut_ptr(),
                    n_embd,
                    n_ff,
                    top_k,
                    gm.gate.qt,
                    gm.up.qt,
                    max_buckets,
                    i32::MAX,
                    clamp_exp,
                )?;
                k.moe_down_bucketed_write(
                    stream,
                    gm.down.as_u8_ptr(),
                    gm.down_exp_stride,
                    scratch.act_slots.as_ptr(),
                    scratch.bkt_offs.as_ptr(),
                    scratch.bkt_assigns.as_ptr(),
                    scratch.d_n_act.as_ptr(),
                    scratch.top_wts.as_ptr(),
                    scratch.work0.as_ptr(),
                    scratch.moe_out_tmp.as_mut_ptr(),
                    n_embd,
                    n_ff,
                    gm.down.qt,
                    max_buckets,
                )?;
                k.moe_reduce_topk(
                    stream,
                    scratch.moe_out_tmp.as_ptr(),
                    scratch.top_idx.as_ptr(),
                    gm.exp_to_slot.as_ptr(),
                    scratch.sub_out.as_mut_ptr(),
                    n_embd,
                    top_k,
                    nt_u,
                )?;

                let shexp_g = scratch.work1.as_mut_ptr();
                let shexp_u = unsafe { shexp_g.add(nt * hp.n_ff_shexp) };
                let shexp_o = unsafe { shexp_u.add(nt * hp.n_ff_shexp) };
                run_clamped_shexp_add(
                    k,
                    stream,
                    gate_shexp,
                    up_shexp,
                    down_shexp,
                    &scratch.cur_norm,
                    shexp_g,
                    shexp_u,
                    shexp_o,
                    scratch.sub_out.as_mut_ptr(),
                    n_embd,
                    nt_i,
                    clamp_sh,
                    layer_lora.and_then(|l| l.ffn_down.as_ref()),
                )?;

                if all_gpu {
                    *stat_lookups += topk_len as u64;
                    *stat_hits += topk_len as u64;
                } else {
                    d2h_ev.synchronize()?;

                    let h_u32 = scratch.h_moe_xfer.as_slice();
                    let miss_count = (h_u32[0] as i32).max(0) as usize;
                    let h_top_idx = unsafe { std::slice::from_raw_parts(h_u32[1..].as_ptr() as *const i32, topk_len) };
                    let h_top_wts = unsafe { std::slice::from_raw_parts(h_u32[1 + topk_len..].as_ptr() as *const f32, topk_len) };
                    let h_cur = &scratch.h_cur.as_slice()[..cur_len];

                    if let Some(cal) = calib.as_deref_mut()
                        && il < cal.counts.len()
                    {
                        let tk_u = hp.expert_used_count.max(1);
                        for (i, &ex_i) in h_top_idx.iter().enumerate() {
                            if ex_i >= 0 && (ex_i as usize) < n_exp_u {
                                let ex = ex_i as usize;
                                let tok_i = i / tk_u;
                                let w = h_top_wts[i] as f64;
                                cal.counts[il][ex] += 1;
                                if cal.think_mask.get(tok_i).copied().unwrap_or(false) {
                                    cal.think_weights[il][ex] += w;
                                } else {
                                    cal.weights[il][ex] += w;
                                }
                            }
                        }
                    }
                    if calib.is_none() {
                        gm.cur_stamp += 1;
                        let stamp = gm.cur_stamp;
                        for &ex_i in h_top_idx {
                            if ex_i >= 0 && (ex_i as usize) < n_exp_u {
                                let slot = gm.exp_to_slot_host[ex_i as usize];
                                if slot >= 0 {
                                    let s = slot as usize;
                                    if gm.slot_stamp[s] != stamp {
                                        gm.slot_stamp[s] = stamp;
                                        if gm.slot_ref[s] < 3 {
                                            gm.slot_ref[s] += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    *stat_lookups += topk_len as u64;
                    *stat_hits += topk_len.saturating_sub(miss_count) as u64;

                    if miss_count > 0 {
                        let n_eval = moe_ffn_cpu_missed_ext_clamped(
                            h_cur,
                            h_top_idx,
                            h_top_wts,
                            &gm.exp_to_slot_host,
                            nt,
                            hp.expert_used_count,
                            cpu_moe.qt_gate,
                            cpu_moe.gate_slice(),
                            cpu_moe.qt_up,
                            cpu_moe.up_slice(),
                            cpu_moe.qt_down,
                            cpu_moe.down_slice(),
                            hp.n_embd,
                            hp.n_ff_exp,
                            cpu_pool,
                            &mut scratch.h_cpu_moe[il & 1].as_mut_slice()[..cur_len],
                            None,
                            None,
                            clamp_exp,
                        );
                        if n_eval > 0 {
                            k.add(
                                stream,
                                scratch.sub_out.as_ptr(),
                                scratch.h_cpu_moe[il & 1].as_ptr(),
                                scratch.sub_out.as_mut_ptr(),
                                cur_len as i32,
                            )?;
                        }

                        if nt <= 16 && calib.is_none() && gm.slot_to_exp.len() >= 10 {
                            gm.decode_steps += 1;
                            if (gm.decode_steps & 255) == 0 {
                                for c in &mut gm.miss_hits {
                                    *c >>= 1;
                                }
                            }
                            let mut step_seen = [0u64; 8];
                            let mut promo: Vec<usize> = Vec::new();
                            for &ex_i in h_top_idx {
                                if ex_i >= 0 && (ex_i as usize) < n_exp_u {
                                    let ex = ex_i as usize;
                                    if gm.exp_to_slot_host[ex] < 0 {
                                        let w = ex >> 6;
                                        let bit = 1u64 << (ex & 63);
                                        if (step_seen[w] & bit) == 0 {
                                            step_seen[w] |= bit;
                                            let hits = gm.miss_hits[ex].saturating_add(1);
                                            gm.miss_hits[ex] = hits;
                                            if hits >= 4 && promo.len() < 2 {
                                                gm.miss_hits[ex] = 0;
                                                promo.push(ex);
                                            }
                                        }
                                    }
                                }
                            }
                            if !promo.is_empty() {
                                cold_moe.sync_h2d()?;
                                page_missed_experts_cursor(stream, gm, &cpu_moe, staging, staging_cursor, &promo)?;
                            }
                        }
                    }
                }
            } else {
                // Regime C (`nt > 64`): promote domain experts (`nt <= 256`), resident + ColdMoeGpu + sparse CPU overlap
                let mut did_promote = false;
                let mut miss_freq = [0u16; 512];
                let mut res_freq = [0u16; 512];
                let mut res_n_active = 0usize;
                let mut res_max_m = 0usize;
                let mut missed_vec: Option<Vec<usize>> = None;

                if nt <= 256 && calib.is_none() {
                    scratch.top_idx.copy_slice_to_host(0, &mut scratch.h_top_idx.as_mut_slice()[..topk_len], stream)?;
                    d2h_ev.record(stream)?;
                    d2h_ev.synchronize()?;

                    let k_res = gm.slot_to_exp.len();
                    gm.cur_stamp += 1;
                    let stamp = gm.cur_stamp;
                    let mut missed = Vec::with_capacity(n_exp_u);
                    let mut miss_count = 0usize;
                    let mut unique_hit_slots = 0usize;
                    for &ex_i in &scratch.h_top_idx.as_slice()[..topk_len] {
                        if ex_i >= 0 && (ex_i as usize) < n_exp_u {
                            let ex = ex_i as usize;
                            let slot = gm.exp_to_slot_host[ex];
                            if slot < 0 {
                                miss_count += 1;
                                if miss_freq[ex] == 0 {
                                    missed.push(ex);
                                }
                                miss_freq[ex] = miss_freq[ex].saturating_add(1);
                            } else {
                                let s = slot as usize;
                                if gm.slot_stamp[s] != stamp {
                                    gm.slot_stamp[s] = stamp;
                                    unique_hit_slots += 1;
                                    if gm.slot_ref[s] < 3 {
                                        gm.slot_ref[s] += 1;
                                    }
                                }
                                res_freq[ex] = res_freq[ex].saturating_add(1);
                                if res_freq[ex] == 1 {
                                    res_n_active += 1;
                                }
                                res_max_m = res_max_m.max(res_freq[ex] as usize);
                            }
                        }
                    }
                    let avail = k_res.saturating_sub(unique_hit_slots);
                    let mut promote: Vec<(u16, usize)> = missed
                        .iter()
                        .copied()
                        .filter(|&ex| miss_freq[ex] >= 2)
                        .map(|ex| (miss_freq[ex], ex))
                        .collect();
                    promote.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    let promo_exps: Vec<usize> = promote.into_iter().take(12.min(avail)).map(|(_, e)| e).collect();
                    if !promo_exps.is_empty() {
                        cold_moe.sync_h2d()?;
                        page_missed_experts_pool(stream, gm, &cpu_moe, staging, cpu_pool, &promo_exps)?;
                        d2h_ev.record(stream)?;
                        did_promote = true;
                        let promoted_hits: usize = promo_exps.iter().map(|&ex| miss_freq[ex] as usize).sum();
                        miss_count = miss_count.saturating_sub(promoted_hits);
                        for &ex in &promo_exps {
                            res_n_active += 1;
                            res_max_m = res_max_m.max(miss_freq[ex] as usize);
                        }
                        missed.retain(|&ex| gm.exp_to_slot_host[ex] < 0);
                    }
                    *stat_lookups += topk_len as u64;
                    *stat_hits += topk_len.saturating_sub(miss_count) as u64;
                    missed_vec = Some(missed);
                }

                k.moe_build_buckets(
                    stream,
                    scratch.top_idx.as_ptr(),
                    gm.exp_to_slot.as_ptr(),
                    scratch.act_slots.as_mut_ptr(),
                    scratch.bkt_offs.as_mut_ptr(),
                    scratch.bkt_assigns.as_mut_ptr(),
                    scratch.d_n_act.as_mut_ptr(),
                    scratch.d_miss.as_mut_ptr(),
                    topk_len as i32,
                    n_exp,
                )?;
                if missed_vec.is_none() {
                    scratch.top_idx.copy_slice_to_host(0, &mut scratch.h_top_idx.as_mut_slice()[..topk_len], stream)?;
                    if calib.is_some() || cur_d2h_avail {
                        scratch.top_wts.copy_slice_to_host(0, &mut scratch.h_top_wts.as_mut_slice()[..topk_len], stream)?;
                    }
                    d2h_ev.record(stream)?;
                }

                scratch.sub_out.zero_async(stream)?;
                let shexp_g = scratch.work1.as_mut_ptr();
                let shexp_u = unsafe { shexp_g.add(nt * hp.n_ff_shexp) };
                let shexp_o = unsafe { shexp_u.add(nt * hp.n_ff_shexp) };
                run_clamped_shexp_add(
                    k,
                    stream,
                    gate_shexp,
                    up_shexp,
                    down_shexp,
                    &scratch.cur_norm,
                    shexp_g,
                    shexp_u,
                    shexp_o,
                    scratch.sub_out.as_mut_ptr(),
                    n_embd,
                    nt_i,
                    clamp_sh,
                    layer_lora.and_then(|l| l.ffn_down.as_ref()),
                )?;

                let mut missed = if let Some(m) = missed_vec {
                    m
                } else {
                    d2h_ev.synchronize()?;
                    if let Some(cal) = calib.as_deref_mut()
                        && il < cal.counts.len()
                    {
                        let tk_u = hp.expert_used_count.max(1);
                        let wts = &scratch.h_top_wts.as_slice()[..topk_len];
                        for (i, &ex_i) in scratch.h_top_idx.as_slice()[..topk_len].iter().enumerate() {
                            if ex_i >= 0 && (ex_i as usize) < n_exp_u {
                                let ex = ex_i as usize;
                                let tok_i = i / tk_u;
                                let w = wts[i] as f64;
                                cal.counts[il][ex] += 1;
                                if cal.think_mask.get(tok_i).copied().unwrap_or(false) {
                                    cal.think_weights[il][ex] += w;
                                } else {
                                    cal.weights[il][ex] += w;
                                }
                            }
                        }
                    }
                    let mut m = Vec::with_capacity(n_exp_u);
                    let mut miss_count = 0usize;
                    for &ex_i in &scratch.h_top_idx.as_slice()[..topk_len] {
                        if ex_i >= 0 && (ex_i as usize) < n_exp_u {
                            let ex = ex_i as usize;
                            if gm.exp_to_slot_host[ex] < 0 {
                                miss_count += 1;
                                if miss_freq[ex] == 0 {
                                    m.push(ex);
                                }
                                miss_freq[ex] = miss_freq[ex].saturating_add(1);
                            } else {
                                res_freq[ex] = res_freq[ex].saturating_add(1);
                                if res_freq[ex] == 1 {
                                    res_n_active += 1;
                                }
                                res_max_m = res_max_m.max(res_freq[ex] as usize);
                            }
                        }
                    }
                    *stat_lookups += topk_len as u64;
                    *stat_hits += topk_len.saturating_sub(miss_count) as u64;
                    m
                };

                let (simt_max_m, wmma_min_m): (i32, i32) = if nt > 128 { (4, 5) } else { (8, 9) };
                if res_n_active > 0 {
                    let res_buckets = (res_n_active as u32).min(max_buckets).max(1);
                    let res_max_m_u = (res_max_m as u32).max(1);
                    k.moe_gate_up_bucketed_clamped(
                        stream,
                        gm.gate.as_u8_ptr(),
                        gm.gate_exp_stride,
                        gm.up.as_u8_ptr(),
                        gm.up_exp_stride,
                        scratch.act_slots.as_ptr(),
                        scratch.bkt_offs.as_ptr(),
                        scratch.bkt_assigns.as_ptr(),
                        scratch.d_n_act.as_ptr(),
                        scratch.cur_norm.as_ptr(),
                        scratch.work0.as_mut_ptr(),
                        n_embd,
                        n_ff,
                        top_k,
                        gm.gate.qt,
                        gm.up.qt,
                        res_buckets,
                        simt_max_m,
                        clamp_exp,
                    )?;
                    k.moe_wmma_gate_up_bucketed_clamped(
                        stream,
                        gm.gate.as_u8_ptr(),
                        gm.gate_exp_stride,
                        gm.up.as_u8_ptr(),
                        gm.up_exp_stride,
                        scratch.act_slots.as_ptr(),
                        scratch.bkt_offs.as_ptr(),
                        scratch.bkt_assigns.as_ptr(),
                        scratch.d_n_act.as_ptr(),
                        scratch.cur_norm.as_ptr(),
                        scratch.work0.as_mut_ptr(),
                        n_embd,
                        n_ff,
                        top_k,
                        gm.gate.qt,
                        gm.up.qt,
                        res_buckets,
                        wmma_min_m,
                        res_max_m_u,
                        clamp_exp,
                    )?;
                    k.moe_down_bucketed_atomic(
                        stream,
                        gm.down.as_u8_ptr(),
                        gm.down_exp_stride,
                        scratch.act_slots.as_ptr(),
                        scratch.bkt_offs.as_ptr(),
                        scratch.bkt_assigns.as_ptr(),
                        scratch.d_n_act.as_ptr(),
                        scratch.top_wts.as_ptr(),
                        scratch.work0.as_ptr(),
                        scratch.sub_out.as_mut_ptr(),
                        n_embd,
                        n_ff,
                        top_k,
                        gm.down.qt,
                        res_buckets,
                        simt_max_m,
                    )?;
                    k.moe_wmma_down_bucketed_atomic(
                        stream,
                        gm.down.as_u8_ptr(),
                        gm.down_exp_stride,
                        scratch.act_slots.as_ptr(),
                        scratch.bkt_offs.as_ptr(),
                        scratch.bkt_assigns.as_ptr(),
                        scratch.d_n_act.as_ptr(),
                        scratch.top_wts.as_ptr(),
                        scratch.work0.as_ptr(),
                        scratch.sub_out.as_mut_ptr(),
                        n_embd,
                        n_ff,
                        top_k,
                        gm.down.qt,
                        res_buckets,
                        wmma_min_m,
                        res_max_m_u,
                    )?;
                }

                if !missed.is_empty() {
                    missed.sort_by(|&a, &b| miss_freq[b].cmp(&miss_freq[a]).then_with(|| a.cmp(&b)));
                    let mut is_cpu_exp = [false; 512];
                    let mut cpu_exp_cnt = 0usize;
                    let mut cpu_pair_sum = 0usize;
                    if cur_d2h_avail && missed.len() > 24 {
                        while missed.len() > 24 && cpu_exp_cnt < 64 {
                            let tail_ex = *missed.last().unwrap();
                            let mf = miss_freq[tail_ex] as usize;
                            if mf <= 5 && cpu_pair_sum + mf <= 160 {
                                missed.pop();
                                is_cpu_exp[tail_ex] = true;
                                cpu_exp_cnt += 1;
                                cpu_pair_sum += mf;
                            } else {
                                break;
                            }
                        }
                    }

                    if cpu_exp_cnt > 0 {
                        if did_promote {
                            d2h_ev.synchronize()?;
                        }
                        let cptrs = GlmColdMoePtrs::from_scratch(scratch);
                        let primed = if !missed.is_empty() {
                            Some(prime_and_enqueue_cold_moe_prefix(
                                k,
                                stream,
                                cold_moe,
                                kda_snaps_ptr,
                                staging,
                                &cpu_moe,
                                &cptrs,
                                cpu_pool,
                                hp,
                                nt,
                                clamp_exp,
                                &missed,
                                Some(&miss_freq),
                                2,
                            )?)
                        } else {
                            None
                        };
                        cold_moe.cur_d2h_ev.synchronize()?;
                        let GlmScratch {
                            h_cur,
                            h_top_idx,
                            h_top_wts,
                            h_sparse_toks,
                            h_sparse_out,
                            ..
                        } = scratch;
                        let (n_act_rows, host_res) = moe_ffn_cpu_sparse_compact_with_host_clamped(
                            &h_cur.as_slice()[..cur_len],
                            &h_top_idx.as_slice()[..topk_len],
                            &h_top_wts.as_slice()[..topk_len],
                            &is_cpu_exp,
                            nt,
                            hp.expert_used_count,
                            cpu_moe.qt_gate,
                            cpu_moe.gate_slice(),
                            cpu_moe.qt_up,
                            cpu_moe.up_slice(),
                            cpu_moe.qt_down,
                            cpu_moe.down_slice(),
                            hp.n_embd,
                            hp.n_ff_exp,
                            cpu_pool,
                            h_sparse_toks[il & 1].as_mut_slice(),
                            h_sparse_out[il & 1].as_mut_slice(),
                            clamp_exp,
                            || -> Result<(), ModelError> {
                                if let Some((ref layout, pre_prime)) = primed {
                                    let chunks: Vec<&[usize]> = missed.chunks(layout.layer_batch_exps).collect();
                                    for (ci, chunk) in chunks.iter().enumerate().skip(pre_prime) {
                                        let slot = ci & (COLD_MOE_SLOTS - 1);
                                        prime_cold_moe_chunk(layout, chunk, slot, cold_moe, staging, &cpu_moe, None)?;
                                        enqueue_cold_moe_chunk(
                                            k,
                                            stream,
                                            cold_moe,
                                            layout,
                                            &cpu_moe,
                                            &cptrs,
                                            hp,
                                            nt,
                                            clamp_exp,
                                            chunk,
                                            slot,
                                            Some(&miss_freq),
                                        )?;
                                    }
                                }
                                Ok(())
                            },
                        );
                        host_res?;
                        if n_act_rows > 0 {
                            k.scatter_add_rows(
                                stream,
                                cptrs.sub_out,
                                h_sparse_out[il & 1].as_ptr(),
                                h_sparse_toks[il & 1].as_ptr(),
                                n_embd,
                                n_act_rows as i32,
                            )?;
                        }
                    } else if !missed.is_empty() {
                        if did_promote {
                            d2h_ev.synchronize()?;
                        }
                        let cptrs = GlmColdMoePtrs::from_scratch(scratch);
                        let layout = GlmColdMoeChunkLayout::build(cold_moe, kda_snaps_ptr, staging, &cpu_moe, &cptrs, hp);
                        run_cold_moe_chunks(
                            k,
                            stream,
                            cold_moe,
                            &layout,
                            staging,
                            &cpu_moe,
                            &cptrs,
                            Some(cpu_pool),
                            hp,
                            nt,
                            clamp_exp,
                            &missed,
                            Some(&miss_freq),
                            2,
                        )?;
                    }
                }
            }
        } else {
            // Fallback if `max_gpu_moe_layers == Some(0)`
            scratch.top_idx.copy_slice_to_host(0, &mut scratch.h_top_idx.as_mut_slice()[..topk_len], stream)?;
            scratch.top_wts.copy_slice_to_host(0, &mut scratch.h_top_wts.as_mut_slice()[..topk_len], stream)?;
            d2h_ev.record(stream)?;

            scratch.sub_out.zero_async(stream)?;
            let shexp_g = scratch.work1.as_mut_ptr();
            let shexp_u = unsafe { shexp_g.add(nt * hp.n_ff_shexp) };
            let shexp_o = unsafe { shexp_u.add(nt * hp.n_ff_shexp) };
            run_clamped_shexp_add(
                k,
                stream,
                gate_shexp,
                up_shexp,
                down_shexp,
                &scratch.cur_norm,
                shexp_g,
                shexp_u,
                shexp_o,
                scratch.sub_out.as_mut_ptr(),
                n_embd,
                nt_i,
                clamp_sh,
                layer_lora.and_then(|l| l.ffn_down.as_ref()),
            )?;
            d2h_ev.synchronize()?;
            *stat_lookups += topk_len as u64;

            if small_cpu_path {
                moe_ffn_cpu_missed_ext_clamped(
                    &scratch.h_cur.as_slice()[..cur_len],
                    &scratch.h_top_idx.as_slice()[..topk_len],
                    &scratch.h_top_wts.as_slice()[..topk_len],
                    all_cpu_e2s,
                    nt,
                    hp.expert_used_count,
                    cpu_moe.qt_gate,
                    cpu_moe.gate_slice(),
                    cpu_moe.qt_up,
                    cpu_moe.up_slice(),
                    cpu_moe.qt_down,
                    cpu_moe.down_slice(),
                    hp.n_embd,
                    hp.n_ff_exp,
                    cpu_pool,
                    &mut scratch.h_cpu_moe[il & 1].as_mut_slice()[..cur_len],
                    None,
                    None,
                    clamp_exp,
                );
                k.add(stream, scratch.sub_out.as_ptr(), scratch.h_cpu_moe[il & 1].as_ptr(), scratch.sub_out.as_mut_ptr(), cur_len as i32)?;
            } else {
                let mut seen = [false; 512];
                let mut missed = Vec::with_capacity(n_exp_u);
                for &ex_i in &scratch.h_top_idx.as_slice()[..topk_len] {
                    if ex_i >= 0 && (ex_i as usize) < n_exp_u {
                        let ex = ex_i as usize;
                        if !seen[ex] {
                            seen[ex] = true;
                            missed.push(ex);
                        }
                    }
                }
                if !missed.is_empty() {
                    missed.sort_unstable();
                    let cptrs = GlmColdMoePtrs::from_scratch(scratch);
                    let layout = GlmColdMoeChunkLayout::build(cold_moe, kda_snaps_ptr, staging, &cpu_moe, &cptrs, hp);
                    run_cold_moe_chunks(
                        k, stream, cold_moe, &layout, staging, &cpu_moe, &cptrs, Some(cpu_pool), hp, nt, clamp_exp, &missed, None, 2,
                    )?;
                }
            }
        }
        if let Some(lp) = layer_lora.and_then(|l| l.ffn_res.as_ref()) {
            lp.apply(
                k,
                stream,
                scratch.cur_norm.as_ptr(),
                scratch.sub_out.as_mut_ptr(),
                nt_i,
            )?;
        }
        Ok(())
    }

    fn compute_tail_output_logits(&mut self, nt: usize, n_out: usize) -> Result<(), ModelError> {
        let k = &self.kernels;
        let stream = &self.stream;
        let n_out_u = n_out as u32;
        let tail_ptr = unsafe {
            self.scratch
                .work0
                .as_ptr()
                .add((nt - n_out) * self.hp.n_embd)
        };
        k.gemm_quant(
            stream,
            self.output.as_u8_ptr(),
            tail_ptr,
            self.scratch.logits.as_mut_ptr(),
            self.output.ne1 as i32,
            self.output.ne0 as i32,
            self.output.qt,
            n_out_u,
        )?;
        if let Some(lp) = self.lora.active().and_then(|a| a.output_head.as_ref()) {
            lp.apply(
                k,
                stream,
                tail_ptr,
                self.scratch.logits.as_mut_ptr(),
                n_out as i32,
            )?;
        }
        Ok(())
    }

    fn apply_penalties_packed(
        &mut self,
        rows: &[(usize, usize, usize, f32, f32, f32)],
        total_pen: usize,
    ) -> Result<(), ModelError> {
        if total_pen == 0 || rows.is_empty() {
            return Ok(());
        }
        self.scratch.d_pen_ids.copy_chunk_from_host(
            0,
            &self.scratch.h_pen_ids.as_slice()[..total_pen],
            &self.stream,
        )?;
        self.scratch.d_pen_cnts.copy_chunk_from_host(
            0,
            &self.scratch.h_pen_cnts.as_slice()[..total_pen],
            &self.stream,
        )?;
        let vocab_sz = self.hp.vocab_size;
        for &(row_idx, pen_off, n_pen, rep_p, pres_p, freq_p) in rows {
            if n_pen > 0 {
                self.kernels.apply_token_penalties(
                    &self.stream,
                    unsafe { self.scratch.logits.as_mut_ptr().add(row_idx * vocab_sz) },
                    unsafe { self.scratch.d_pen_ids.as_ptr().add(pen_off) },
                    unsafe { self.scratch.d_pen_cnts.as_ptr().add(pen_off) },
                    n_pen as i32,
                    vocab_sz as i32,
                    1,
                    rep_p,
                    pres_p,
                    freq_p,
                )?;
            }
        }
        Ok(())
    }

    fn apply_single_row_penalties(
        &mut self,
        row_idx: usize,
        params: &SamplingParams,
    ) -> Result<(), ModelError> {
        if !params.has_penalties() {
            return Ok(());
        }
        let src = if params.penalty_tokens.len() > 1024 {
            &params.penalty_tokens[params.penalty_tokens.len() - 1024..]
        } else {
            &params.penalty_tokens[..]
        };
        let n = src.len();
        {
            let h_ids = self.scratch.h_pen_ids.as_mut_slice();
            let h_cnts = self.scratch.h_pen_cnts.as_mut_slice();
            for (i, &(tok, cnt)) in src.iter().enumerate() {
                h_ids[i] = tok;
                h_cnts[i] = cnt;
            }
        }
        let spec = [(
            row_idx,
            0usize,
            n,
            params.repetition_penalty,
            params.presence_penalty,
            params.frequency_penalty,
        )];
        self.apply_penalties_packed(&spec, n)
    }

    fn apply_batch_prefill_penalties(
        &mut self,
        reqs: &[BatchPrefillReq<'_>],
    ) -> Result<(), ModelError> {
        let mut specs: Vec<(usize, usize, usize, f32, f32, f32)> = Vec::with_capacity(reqs.len());
        let mut cursor = 0usize;
        {
            let h_ids = self.scratch.h_pen_ids.as_mut_slice();
            let h_cnts = self.scratch.h_pen_cnts.as_mut_slice();
            for (bi, r) in reqs.iter().enumerate() {
                if !r.params.has_penalties() {
                    continue;
                }
                let src = if r.params.penalty_tokens.len() > 1024 {
                    &r.params.penalty_tokens[r.params.penalty_tokens.len() - 1024..]
                } else {
                    &r.params.penalty_tokens[..]
                };
                let start_c = cursor;
                for &(tok, cnt) in src {
                    if cursor < h_ids.len() {
                        h_ids[cursor] = tok;
                        h_cnts[cursor] = cnt;
                        cursor += 1;
                    }
                }
                let n_pen = cursor - start_c;
                if n_pen > 0 {
                    specs.push((
                        bi,
                        start_c,
                        n_pen,
                        r.params.repetition_penalty,
                        r.params.presence_penalty,
                        r.params.frequency_penalty,
                    ));
                }
            }
        }
        self.apply_penalties_packed(&specs, cursor)
    }

    fn apply_swarm_penalties(
        &mut self,
        items: &[SwarmStepItem<'_>],
        row_slices: &[(usize, usize)],
        drafts_per_item: &[Vec<u32>],
    ) -> Result<(), ModelError> {
        let mut specs: Vec<(usize, usize, usize, f32, f32, f32)> = Vec::new();
        let mut cursor = 0usize;
        {
            let h_ids = self.scratch.h_pen_ids.as_mut_slice();
            let h_cnts = self.scratch.h_pen_cnts.as_mut_slice();
            for (bi, item) in items.iter().enumerate() {
                let active_params = (item.repetition_penalty > 0.0
                    && (item.repetition_penalty - 1.0).abs() > 1e-6)
                    || item.presence_penalty.abs() > 1e-6
                    || item.frequency_penalty.abs() > 1e-6;
                if !active_params {
                    continue;
                }
                let (row_off, w_len) = row_slices[bi];
                let dvec = &drafts_per_item[bi];
                let base_src = if item.penalty_tokens.len() > 1008 {
                    &item.penalty_tokens[item.penalty_tokens.len() - 1008..]
                } else {
                    item.penalty_tokens
                };
                for idx in 0..w_len {
                    if base_src.is_empty() && idx == 0 {
                        continue;
                    }
                    let start_c = cursor;
                    for &(tok, cnt) in base_src {
                        if cursor < h_ids.len() {
                            h_ids[cursor] = tok;
                            h_cnts[cursor] = cnt;
                            cursor += 1;
                        }
                    }
                    for &dtok in &dvec[..idx.min(dvec.len())] {
                        let mut found = false;
                        for p in start_c..cursor {
                            if h_ids[p] == dtok {
                                h_cnts[p] = h_cnts[p].saturating_add(1);
                                found = true;
                                break;
                            }
                        }
                        if !found && cursor < h_ids.len() {
                            h_ids[cursor] = dtok;
                            h_cnts[cursor] = 1;
                            cursor += 1;
                        }
                    }
                    let n_pen = cursor - start_c;
                    if n_pen > 0 {
                        specs.push((
                            row_off + idx,
                            start_c,
                            n_pen,
                            item.repetition_penalty,
                            item.presence_penalty,
                            item.frequency_penalty,
                        ));
                    }
                }
            }
        }
        self.apply_penalties_packed(&specs, cursor)
    }

    fn extract_head_outputs(
        &mut self,
        n_out: usize,
        head_mode: HeadOutMode,
    ) -> Result<Vec<u32>, ModelError> {
        let k = &self.kernels;
        let stream = &self.stream;
        let n_out_u = n_out as u32;
        match head_mode {
            HeadOutMode::FullLogits => {
                self.scratch.logits.copy_slice_to_host(
                    0,
                    &mut self.scratch.h_logits.as_mut_slice()[..n_out * self.hp.vocab_size],
                    stream,
                )?;
                stream.synchronize()?;
                Ok(vec![0u32; n_out])
            }
            HeadOutMode::TopK(k_req) => {
                let k_top = k_req.clamp(1, airig_hip::ops::TOPK_LOGITS_MAX_K);
                k.topk_logits(
                    stream,
                    self.scratch.logits.as_ptr(),
                    self.scratch.d_topk_ids.as_mut_ptr(),
                    self.scratch.d_topk_vals.as_mut_ptr(),
                    self.hp.vocab_size as i32,
                    k_top as i32,
                    n_out_u,
                )?;
                self.scratch.d_topk_ids.copy_slice_to_host(0, &mut self.scratch.h_topk_ids.as_mut_slice()[..n_out * k_top], stream)?;
                self.scratch.d_topk_vals.copy_slice_to_host(0, &mut self.scratch.h_topk_vals.as_mut_slice()[..n_out * k_top], stream)?;
                stream.synchronize()?;
                let ids_s = self.scratch.h_topk_ids.as_slice();
                Ok((0..n_out).map(|r| ids_s[r * k_top].max(0) as u32).collect())
            }
            HeadOutMode::Greedy => {
                k.argmax_batch(
                    stream,
                    self.scratch.logits.as_ptr(),
                    self.scratch.argmax_out.as_mut_ptr(),
                    self.hp.vocab_size as i32,
                    n_out_u,
                )?;
                self.scratch.argmax_out.copy_slice_to_host(0, &mut self.scratch.h_argmax.as_mut_slice()[..n_out], stream)?;
                stream.synchronize()?;
                Ok(self.scratch.h_argmax.as_slice()[..n_out]
                    .iter()
                    .map(|&v| v as u32)
                    .collect())
            }
        }
    }

    fn eval_tail_output_head(
        &mut self,
        nt: usize,
        n_out: usize,
        head_mode: HeadOutMode,
    ) -> Result<Vec<u32>, ModelError> {
        self.compute_tail_output_logits(nt, n_out)?;
        self.extract_head_outputs(n_out, head_mode)
    }

    fn forward_trunk_single(
        &mut self,
        session_id: &str,
        tokens: &[u32],
        n_out: usize,
        head_mode: Option<HeadOutMode>,
        snap_off: Option<usize>,
        sync_mtp: bool,
    ) -> Result<Vec<u32>, ModelError> {
        let item = MultiSeqTrunkItem {
            session_id,
            tokens,
            snap_off,
        };
        let (_, starts, total_nt) = self.forward_trunk_multi(std::slice::from_ref(&item))?;
        let greedy = if let Some(mode) = head_mode {
            self.eval_tail_output_head(total_nt, n_out, mode)?
        } else {
            self.compute_tail_output_logits(total_nt, n_out)?;
            Vec::new()
        };
        if sync_mtp {
            let start_pos = starts[0];
            let nt = tokens.len();
            let recr_slot = self.state_pool.get_session(session_id).unwrap().recr_slot;
            if let Some(ref mut mtp_eng) = self.mtp {
                if start_pos == 0 {
                    if nt > 1 {
                        mtp_eng.append_kv_only(
                            session_id,
                            false,
                            0,
                            &tokens[1..],
                            0,
                            &self.tok_embd,
                            &self.hp,
                            &mut self.state_pool,
                            &mut self.scratch,
                            &self.kernels,
                            &self.stream,
                        )?;
                    }
                } else {
                    mtp_eng.append_kv_only(
                        session_id,
                        true,
                        0,
                        tokens,
                        start_pos - 1,
                        &self.tok_embd,
                        &self.hp,
                        &mut self.state_pool,
                        &mut self.scratch,
                        &self.kernels,
                        &self.stream,
                    )?;
                }
            }
            unsafe {
                hip_copy_d2d_f32(
                    self.state_pool.recr_slots[recr_slot].mtp_pending_h.as_mut_ptr(),
                    self.scratch.work0.as_ptr().add((nt - 1) * self.hp.n_embd),
                    self.hp.n_embd,
                    &self.stream,
                )?;
            }
            self.stream.synchronize()?;
        }
        Ok(greedy)
    }

    pub fn prefill_session(
        &mut self,
        session_id: &str,
        prompt_tokens: &[u32],
        reset_session: bool,
        params: &SamplingParams,
        grammar: Option<&mut CompiledGrammar>,
    ) -> Result<(u32, f64), ModelError> {
        self.prefill_session_cancellable(
            session_id,
            prompt_tokens,
            reset_session,
            params,
            grammar,
            None,
        )
    }

    /// Cancellable variant of [`Self::prefill_session`]: checks `cancel` before every prefill chunk
    /// and prior to final sampling, returning [`ModelError::Cancelled`] immediately on abort.
    pub fn prefill_session_cancellable(
        &mut self,
        session_id: &str,
        prompt_tokens: &[u32],
        reset_session: bool,
        params: &SamplingParams,
        mut grammar: Option<&mut CompiledGrammar>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<(u32, f64), ModelError> {
        if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Acquire)) {
            return Err(ModelError::Cancelled);
        }
        let mut _prefill_span = airig_trace::SpanGuard::enter(
            airig_trace::TraceLane::GpuCompute,
            "glm5_prefill_forward",
            None,
        );
        _prefill_span.add_work(0, prompt_tokens.len() as u32);
        if prompt_tokens.is_empty() {
            return Err(ModelError::EmptyPrompt);
        }
        self.hip.bind_thread()?;
        if reset_session || self.state_pool.get_session(session_id).is_none() {
            self.state_pool.create_session(session_id, &self.stream)?;
        }

        let last_mode = HeadOutMode::for_single(
            self.hp.vocab_size,
            params.temperature,
            params.top_k,
            grammar.is_some(),
        );
        let has_pen = params.has_penalties();
        let t0 = Instant::now();
        let mut next_tok = 0u32;
        for (ci, chunk) in prompt_tokens.chunks(self.max_chunk_tokens).enumerate() {
            if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Acquire)) {
                return Err(ModelError::Cancelled);
            }
            let is_last = (ci + 1) * self.max_chunk_tokens >= prompt_tokens.len();
            let mode = if is_last {
                if has_pen { None } else { Some(last_mode) }
            } else {
                Some(HeadOutMode::Greedy)
            };
            let mut res = self.forward_trunk_single(session_id, chunk, 1, mode, None, true)?;
            if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Acquire)) {
                return Err(ModelError::Cancelled);
            }
            if is_last {
                if has_pen {
                    self.apply_single_row_penalties(0, params)?;
                    res = self.extract_head_outputs(1, last_mode)?;
                }
                next_tok = match last_mode {
                    HeadOutMode::FullLogits => sample_from_logits(
                        &mut self.scratch.h_logits.as_mut_slice()[..self.hp.vocab_size],
                        params,
                        grammar.as_deref_mut(),
                        &self.vocab_bytes,
                    ),
                    HeadOutMode::TopK(k_req) => {
                        let k_top = k_req.clamp(1, airig_hip::ops::TOPK_LOGITS_MAX_K);
                        sample_or_verify_topk(
                            &self.scratch.h_topk_ids.as_slice()[..k_top],
                            &self.scratch.h_topk_vals.as_slice()[..k_top],
                            None,
                            params,
                            &self.vocab_bytes,
                        )
                    }
                    HeadOutMode::Greedy => res[0],
                };
            }
        }
        Ok((next_tok, t0.elapsed().as_secs_f64() * 1000.0))
    }

    pub fn prefill_sessions_batch(
        &mut self,
        reqs: &mut [BatchPrefillReq<'_>],
    ) -> Result<(Vec<u32>, f64), ModelError> {
        if reqs.is_empty() {
            return Ok((Vec::new(), 0.0));
        }
        for r in reqs.iter() {
            if r.prompt_tokens.is_empty() {
                return Err(ModelError::EmptyPrompt);
            }
        }
        let b_cnt = reqs.len();
        let total_nt: usize = reqs.iter().map(|r| r.prompt_tokens.len()).sum();
        if b_cnt == 1 || total_nt > self.max_chunk_tokens || b_cnt > self.scratch.max_out_logits {
            let t0 = Instant::now();
            let mut next_toks = Vec::with_capacity(b_cnt);
            for r in reqs.iter_mut() {
                let (tok, _) = self.prefill_session(
                    r.session_id,
                    r.prompt_tokens,
                    r.reset_session,
                    r.params,
                    r.grammar.as_deref_mut(),
                )?;
                next_toks.push(tok);
            }
            return Ok((next_toks, t0.elapsed().as_secs_f64() * 1000.0));
        }

        self.hip.bind_thread()?;
        let t0 = Instant::now();
        for r in reqs.iter() {
            if r.reset_session || self.state_pool.get_session(r.session_id).is_none() {
                self.state_pool.create_session(r.session_id, &self.stream)?;
            }
        }
        let seqs: Vec<MultiSeqTrunkItem<'_>> = reqs
            .iter()
            .map(|r| MultiSeqTrunkItem {
                session_id: r.session_id,
                tokens: r.prompt_tokens,
                snap_off: None,
            })
            .collect();
        let (row_slices, start_positions, _) = self.forward_trunk_multi(&seqs)?;

        // Sync MTP KV / `mtp_pending_h` before populating `scratch.cur` (since `append_kv_only`
        // uses `scratch.cur` internally while reading from `scratch.work0`).
        let n_embd = self.hp.n_embd;
        for (bi, &(row_off, len)) in row_slices.iter().enumerate() {
            let src_off = (row_off + len - 1) * n_embd;
            if let Some(ref mut mtp_eng) = self.mtp {
                let s_pos = start_positions[bi];
                if s_pos == 0 {
                    if len > 1 {
                        mtp_eng.append_kv_only(
                            reqs[bi].session_id,
                            false,
                            row_off,
                            &reqs[bi].prompt_tokens[1..],
                            0,
                            &self.tok_embd,
                            &self.hp,
                            &mut self.state_pool,
                            &mut self.scratch,
                            &self.kernels,
                            &self.stream,
                        )?;
                    }
                } else {
                    mtp_eng.append_kv_only(
                        reqs[bi].session_id,
                        true,
                        row_off,
                        reqs[bi].prompt_tokens,
                        s_pos - 1,
                        &self.tok_embd,
                        &self.hp,
                        &mut self.state_pool,
                        &mut self.scratch,
                        &self.kernels,
                        &self.stream,
                    )?;
                }
            }
            let rslot = self.state_pool.get_session(reqs[bi].session_id).unwrap().recr_slot;
            unsafe {
                hip_copy_d2d_f32(
                    self.state_pool.recr_slots[rslot].mtp_pending_h.as_mut_ptr(),
                    self.scratch.work0.as_ptr().add(src_off),
                    n_embd,
                    &self.stream,
                )?;
            }
        }
        // Extract trailing `h_nextn` rows before scoring `output.weight`
        for (bi, &(row_off, len)) in row_slices.iter().enumerate() {
            let src_off = (row_off + len - 1) * n_embd;
            unsafe {
                hip_copy_d2d_f32(
                    self.scratch.cur.as_mut_ptr().add(bi * n_embd),
                    self.scratch.work0.as_ptr().add(src_off),
                    n_embd,
                    &self.stream,
                )?;
            }
        }

        self.kernels.gemm_quant(
            &self.stream,
            self.output.as_u8_ptr(),
            self.scratch.cur.as_ptr(),
            self.scratch.logits.as_mut_ptr(),
            self.output.ne1 as i32,
            self.output.ne0 as i32,
            self.output.qt,
            b_cnt as u32,
        )?;
        if let Some(lp) = self.lora.active().and_then(|a| a.output_head.as_ref()) {
            lp.apply(
                &self.kernels,
                &self.stream,
                self.scratch.cur.as_ptr(),
                self.scratch.logits.as_mut_ptr(),
                b_cnt as i32,
            )?;
        }

        let mut head_mode = HeadOutMode::Greedy;
        let mut any_pen = false;
        for r in reqs.iter() {
            any_pen |= r.params.has_penalties();
            head_mode = head_mode.merge(HeadOutMode::for_single(
                self.hp.vocab_size,
                r.params.temperature,
                r.params.top_k,
                r.grammar.is_some(),
            ));
        }
        if any_pen {
            self.apply_batch_prefill_penalties(reqs)?;
        }

        let greedy = match head_mode {
            HeadOutMode::FullLogits => {
                self.scratch.logits.copy_slice_to_host(
                    0,
                    &mut self.scratch.h_logits.as_mut_slice()[..b_cnt * self.hp.vocab_size],
                    &self.stream,
                )?;
                self.stream.synchronize()?;
                vec![0u32; b_cnt]
            }
            HeadOutMode::TopK(k_req) => {
                let k_top = k_req.clamp(1, airig_hip::ops::TOPK_LOGITS_MAX_K);
                self.kernels.topk_logits(
                    &self.stream,
                    self.scratch.logits.as_ptr(),
                    self.scratch.d_topk_ids.as_mut_ptr(),
                    self.scratch.d_topk_vals.as_mut_ptr(),
                    self.hp.vocab_size as i32,
                    k_top as i32,
                    b_cnt as u32,
                )?;
                self.scratch.d_topk_ids.copy_slice_to_host(0, &mut self.scratch.h_topk_ids.as_mut_slice()[..b_cnt * k_top], &self.stream)?;
                self.scratch.d_topk_vals.copy_slice_to_host(0, &mut self.scratch.h_topk_vals.as_mut_slice()[..b_cnt * k_top], &self.stream)?;
                self.stream.synchronize()?;
                let ids_s = self.scratch.h_topk_ids.as_slice();
                (0..b_cnt).map(|r| ids_s[r * k_top].max(0) as u32).collect()
            }
            HeadOutMode::Greedy => {
                self.kernels.argmax_batch(
                    &self.stream,
                    self.scratch.logits.as_ptr(),
                    self.scratch.argmax_out.as_mut_ptr(),
                    self.hp.vocab_size as i32,
                    b_cnt as u32,
                )?;
                self.scratch.argmax_out.copy_slice_to_host(0, &mut self.scratch.h_argmax.as_mut_slice()[..b_cnt], &self.stream)?;
                self.stream.synchronize()?;
                self.scratch.h_argmax.as_slice()[..b_cnt].iter().map(|&v| v as u32).collect()
            }
        };

        let vocab_sz = self.hp.vocab_size;
        let mut next_toks = Vec::with_capacity(b_cnt);
        for (bi, r) in reqs.iter_mut().enumerate() {
            let tok = if r.grammar.is_some() || r.params.temperature > 0.0 {
                match head_mode {
                    HeadOutMode::TopK(k_stride) => {
                        let k_top = k_stride.clamp(1, airig_hip::ops::TOPK_LOGITS_MAX_K);
                        let k_item = if r.params.top_k == 0 {
                            k_top
                        } else {
                            r.params.top_k.min(k_top)
                        };
                        let base = bi * k_top;
                        sample_or_verify_topk(
                            &self.scratch.h_topk_ids.as_slice()[base..base + k_item],
                            &self.scratch.h_topk_vals.as_slice()[base..base + k_item],
                            None,
                            r.params,
                            &self.vocab_bytes,
                        )
                    }
                    _ => {
                        let row_start = bi * vocab_sz;
                        sample_from_logits(
                            &mut self.scratch.h_logits.as_mut_slice()[row_start..row_start + vocab_sz],
                            r.params,
                            r.grammar.as_deref_mut(),
                            &self.vocab_bytes,
                        )
                    }
                }
            } else {
                greedy[bi]
            };
            next_toks.push(tok);
        }
        Ok((next_toks, t0.elapsed().as_secs_f64() * 1000.0))
    }

    pub fn step_swarm_batch(
        &mut self,
        items: &mut [SwarmStepItem<'_>],
    ) -> Result<Vec<SwarmStepOutput>, ModelError> {
        let b_cnt = items.len();
        if b_cnt == 0 {
            return Ok(Vec::new());
        }
        self.hip.bind_thread()?;
        let mut _step_span = airig_trace::SpanGuard::enter(
            airig_trace::TraceLane::GpuCompute,
            "glm5_step_decode",
            None,
        );
        _step_span.add_work(0, b_cnt as u32);

        let max_total = self.scratch.max_out_logits;
        let per_slot_cap = (max_total / b_cnt).max(1);
        let snap_per_slot = self.spec_snaps.max_snaps / b_cnt;

        let mut drafts_per_item: Vec<Vec<u32>> = Vec::with_capacity(b_cnt);
        let mut tokens_per_item: Vec<Vec<u32>> = Vec::with_capacity(b_cnt);
        let mut snap_offsets: Vec<Option<usize>> = Vec::with_capacity(b_cnt);
        let mut step0_drafted: Vec<bool> = Vec::with_capacity(b_cnt);
        let mut pos0s: Vec<usize> = Vec::with_capacity(b_cnt);
        let mut snap_cursor = 0usize;
        let mut head_mode = HeadOutMode::Greedy;

        for (bi, item) in items.iter_mut().enumerate() {
            head_mode = head_mode.merge(HeadOutMode::for_single(
                self.hp.vocab_size,
                item.temperature,
                item.top_k,
                item.grammar.is_some(),
            ));
            let max_drafts_by_rem = item.max_new_tokens.saturating_sub(1);
            let k_budget = item
                .spec_k
                .min(max_drafts_by_rem)
                .min(per_slot_cap.saturating_sub(1))
                .min(snap_per_slot);
            let trunk_len = self
                .state_pool
                .get_session(&item.session_id)
                .ok_or_else(|| airig_scheduler::RadixKvError::SessionNotFound(item.session_id.clone()))?
                .tokens
                .len();
            let pos0 = trunk_len.saturating_sub(1);
            pos0s.push(pos0);

            let (mut dvec, ran_step0) = if k_budget > 0 && trunk_len > 0 && self.mtp.is_some() {
                let mtp_eng = self.mtp.as_mut().unwrap();
                let dv = mtp_eng.draft_tokens(
                    &item.session_id,
                    bi,
                    item.anchor_tok,
                    pos0,
                    k_budget,
                    self.spec_min_p,
                    &self.tokenizer,
                    &self.vocab_bytes,
                    &self.tok_embd,
                    &self.output,
                    &self.output_norm,
                    &self.hp,
                    item.grammar.as_deref_mut(),
                    &mut self.state_pool,
                    &mut self.scratch,
                    &self.kernels,
                    &self.stream,
                )?;
                (dv, true)
            } else {
                (Vec::new(), false)
            };
            step0_drafted.push(ran_step0);

            if dvec.len() < k_budget
                && item.grammar.is_none()
                && (item.temperature <= 0.0 || (dvec.is_empty() && item.temperature <= 0.25))
            {
                let sess_toks = &self.state_pool.get_session(&item.session_id).unwrap().tokens;
                let cur_len = sess_toks.len() + 1 + dvec.len();
                if cur_len >= 4 && sess_toks.len() >= 5 {
                    let mut pat = [0u32; 4];
                    for (pi, idx) in ((cur_len - 4)..cur_len).enumerate() {
                        pat[pi] = if idx < sess_toks.len() {
                            sess_toks[idx]
                        } else if idx == sess_toks.len() {
                            item.anchor_tok
                        } else {
                            dvec[idx - sess_toks.len() - 1]
                        };
                    }
                    let search_start = sess_toks.len().saturating_sub(2048);
                    for pos in (search_start..sess_toks.len() - 4).rev() {
                        if sess_toks[pos..pos + 4] == pat {
                            let mut next_idx = pos + 4;
                            while dvec.len() < k_budget && next_idx < sess_toks.len() {
                                let cand = sess_toks[next_idx];
                                if self.tokenizer.is_eos(cand) {
                                    break;
                                }
                                dvec.push(cand);
                                next_idx += 1;
                            }
                            break;
                        }
                    }
                }
            }

            let k_len = dvec.len();
            if k_len > 0 && snap_cursor + k_len <= self.spec_snaps.max_snaps {
                snap_offsets.push(Some(snap_cursor));
                snap_cursor += k_len;
            } else {
                if k_len > 0 {
                    dvec.clear();
                }
                snap_offsets.push(None);
            }

            let mut vtoks = Vec::with_capacity(1 + dvec.len());
            vtoks.push(item.anchor_tok);
            vtoks.extend_from_slice(&dvec);
            drafts_per_item.push(dvec);
            tokens_per_item.push(vtoks);
        }

        let seqs: Vec<MultiSeqTrunkItem<'_>> = (0..b_cnt)
            .map(|bi| MultiSeqTrunkItem {
                session_id: &items[bi].session_id,
                tokens: &tokens_per_item[bi],
                snap_off: snap_offsets[bi],
            })
            .collect();
        let (row_slices, _, total_nt) = self.forward_trunk_multi(&seqs)?;
        assert!(total_nt <= max_total);
        let any_pen = items.iter().any(|it| {
            (it.repetition_penalty > 0.0 && (it.repetition_penalty - 1.0).abs() > 1e-6)
                || it.presence_penalty.abs() > 1e-6
                || it.frequency_penalty.abs() > 1e-6
        });
        let greedy_all = if any_pen {
            self.compute_tail_output_logits(total_nt, total_nt)?;
            self.apply_swarm_penalties(items, &row_slices, &drafts_per_item)?;
            self.extract_head_outputs(total_nt, head_mode)?
        } else {
            self.eval_tail_output_head(total_nt, total_nt, head_mode)?
        };

        let mut outputs = Vec::with_capacity(b_cnt);
        let vocab_sz = self.hp.vocab_size;
        let kpool_tail_elems = self.hp.indexer_kpool.saturating_sub(1) * self.hp.indexer_head_size;
        let num_tail_slots = (self.spec_snaps.tail_slot_stride / kpool_tail_elems.max(1)).max(1);

        for (bi, item) in items.iter_mut().enumerate() {
            let (row_off, w_len) = row_slices[bi];
            let dvec = &drafts_per_item[bi];
            let k_len = dvec.len();
            let vtoks = &tokens_per_item[bi];

            let sp = SamplingParams {
                max_tokens: item.max_new_tokens,
                temperature: item.temperature,
                top_k: item.top_k,
                top_p: item.top_p,
                min_p: item.min_p,
                presence_penalty: item.presence_penalty,
                frequency_penalty: item.frequency_penalty,
                repetition_penalty: item.repetition_penalty,
                penalty_tokens: Vec::new(),
            };
            let item_needs_logits = item.grammar.is_some() || item.temperature > 0.0;

            let mut a = 0usize;
            let mut emitted = Vec::with_capacity(k_len + 1);
            let mut next_anchor = 0u32;
            let mut finished = false;

            for idx in 0..w_len {
                let draft_cand = (idx < k_len).then(|| dvec[idx]);
                let pred = if item_needs_logits {
                    match head_mode {
                        HeadOutMode::TopK(k_stride) => {
                            let k_top = k_stride.clamp(1, airig_hip::ops::TOPK_LOGITS_MAX_K);
                            let k_item = if sp.top_k == 0 {
                                k_top
                            } else {
                                sp.top_k.min(k_top)
                            };
                            let base = (row_off + idx) * k_top;
                            sample_or_verify_topk(
                                &self.scratch.h_topk_ids.as_slice()[base..base + k_item],
                                &self.scratch.h_topk_vals.as_slice()[base..base + k_item],
                                draft_cand,
                                &sp,
                                &self.vocab_bytes,
                            )
                        }
                        _ => {
                            let row_start = (row_off + idx) * vocab_sz;
                            verify_or_sample_from_logits(
                                &mut self.scratch.h_logits.as_mut_slice()[row_start..row_start + vocab_sz],
                                draft_cand,
                                &sp,
                                item.grammar.as_deref_mut(),
                                &self.vocab_bytes,
                            )
                        }
                    }
                } else {
                    greedy_all[row_off + idx]
                };

                if self.tokenizer.is_eos(pred) {
                    next_anchor = pred;
                    finished = true;
                    break;
                }
                emitted.push(pred);
                if let Some(g) = item.grammar.as_deref_mut() {
                    let ok = g.advance_token(&self.vocab_bytes, pred);
                    if !ok || g.is_finished() {
                        next_anchor = pred;
                        finished = true;
                        if idx < k_len && pred == dvec[idx] {
                            a += 1;
                        }
                        break;
                    }
                }
                if idx < k_len && pred == dvec[idx] {
                    a += 1;
                } else {
                    next_anchor = pred;
                    if emitted.len() >= item.max_new_tokens {
                        finished = true;
                    }
                    break;
                }
            }

            if a == k_len && !finished && emitted.len() < item.max_new_tokens {
                next_anchor = *emitted.last().unwrap();
            }

            let drop_cnt = k_len - a;
            if drop_cnt > 0 {
                self.state_pool.rollback_tail(&item.session_id, drop_cnt);
                if let Some(so) = snap_offsets[bi] {
                    let recr_slot = self.state_pool.get_session(&item.session_id).unwrap().recr_slot;
                    let slot = &mut self.state_pool.recr_slots[recr_slot];
                    let snap_idx = so + a;
                    if self.state_pool.n_kda_layers > 0 {
                        slot.kda_states.copy_slice_from_device(
                            0,
                            &self.spec_snaps.kda_snaps,
                            snap_idx * self.spec_snaps.kda_slot_stride,
                            self.spec_snaps.kda_slot_stride,
                            &self.stream,
                        )?;
                        slot.conv_states.copy_slice_from_device(
                            0,
                            &self.spec_snaps.conv_snaps,
                            snap_idx * self.spec_snaps.conv_slot_stride,
                            self.spec_snaps.conv_slot_stride,
                            &self.stream,
                        )?;
                    }
                    // Preserve MTP kpool tail (`tail_slot == n_mla_layers`): only copy trunk slots `0..n_mla_layers`!
                    let trunk_tail_elems = self.state_pool.n_mla_layers * kpool_tail_elems;
                    if trunk_tail_elems > 0 {
                        let _ = num_tail_slots;
                        slot.kpool_tail_ik.copy_slice_from_device(
                            0,
                            &self.spec_snaps.tail_ik_snaps,
                            snap_idx * self.spec_snaps.tail_slot_stride,
                            trunk_tail_elems,
                            &self.stream,
                        )?;
                        slot.kpool_tail_ig.copy_slice_from_device(
                            0,
                            &self.spec_snaps.tail_ig_snaps,
                            snap_idx * self.spec_snaps.tail_slot_stride,
                            trunk_tail_elems,
                            &self.stream,
                        )?;
                    }
                }
            }

            // Sync MTP KV + `mtp_pending_h` to maintain `mtp_seq_len == session.tokens.len().saturating_sub(1)`!
            let recr_slot = self.state_pool.get_session(&item.session_id).unwrap().recr_slot;
            if let Some(ref mut mtp_eng) = self.mtp {
                let pos0 = pos0s[bi];
                if step0_drafted[bi] {
                    mtp_eng.restore_step0_tail(bi, recr_slot, &mut self.state_pool, &self.stream)?;
                    self.state_pool.truncate_mtp_kv(&item.session_id, pos0 + 1);
                    if a > 0 {
                        mtp_eng.append_kv_only(
                            &item.session_id,
                            false,
                            row_off,
                            &vtoks[1..1 + a],
                            pos0 + 1,
                            &self.tok_embd,
                            &self.hp,
                            &mut self.state_pool,
                            &mut self.scratch,
                            &self.kernels,
                            &self.stream,
                        )?;
                    }
                } else {
                    mtp_eng.append_kv_only(
                        &item.session_id,
                        true,
                        row_off,
                        &vtoks[..1 + a],
                        pos0,
                        &self.tok_embd,
                        &self.hp,
                        &mut self.state_pool,
                        &mut self.scratch,
                        &self.kernels,
                        &self.stream,
                    )?;
                }
            }
            unsafe {
                hip_copy_d2d_f32(
                    self.state_pool.recr_slots[recr_slot].mtp_pending_h.as_mut_ptr(),
                    self.scratch.work0.as_ptr().add((row_off + a) * self.hp.n_embd),
                    self.hp.n_embd,
                    &self.stream,
                )?;
            }

            self.stats.drafts_proposed += k_len as u64;
            self.stats.drafts_accepted += a as u64;

            outputs.push(SwarmStepOutput {
                emitted_tokens: emitted,
                next_anchor_tok: next_anchor,
                drafts_proposed: k_len,
                drafts_accepted: a,
                finished,
            });
        }
        self.stream.synchronize()?;
        Ok(outputs)
    }

    pub fn generate(
        &mut self,
        session_id: &str,
        prompt_tokens: &[u32],
        reset_session: bool,
        params: &SamplingParams,
        mut grammar: Option<&mut CompiledGrammar>,
    ) -> Result<(String, Vec<u32>, GenerationStats), ModelError> {
        let t_total = Instant::now();
        let l0 = self.stats.moe_lookups;
        let h0 = self.stats.moe_hits;

        let (mut next_tok, prefill_ms) = self.prefill_session(
            session_id,
            prompt_tokens,
            reset_session,
            params,
            grammar.as_deref_mut(),
        )?;

        let mut generated = Vec::with_capacity(params.max_tokens);
        let mut drafts_proposed = 0usize;
        let mut drafts_accepted = 0usize;
        let t_decode = Instant::now();

        if params.max_tokens > 0 && !self.tokenizer.is_eos(next_tok) {
            generated.push(next_tok);
            let track_pen = (params.repetition_penalty > 0.0
                && (params.repetition_penalty - 1.0).abs() > 1e-6)
                || params.presence_penalty.abs() > 1e-6
                || params.frequency_penalty.abs() > 1e-6;
            let mut pen_vec: Vec<(u32, u32)> = if track_pen {
                let mut v = params.penalty_tokens.clone();
                if v.is_empty() {
                    let tail = &prompt_tokens[prompt_tokens.len().saturating_sub(512)..];
                    for &pt in tail {
                        if let Some(e) = v.iter_mut().find(|x| x.0 == pt) {
                            e.1 = e.1.saturating_add(1);
                        } else {
                            v.push((pt, 1));
                        }
                    }
                }
                if let Some(e) = v.iter_mut().find(|x| x.0 == next_tok) {
                    e.1 = e.1.saturating_add(1);
                } else {
                    v.push((next_tok, 1));
                }
                v
            } else {
                Vec::new()
            };
            let mut done = if let Some(g) = grammar.as_deref_mut() {
                let ok = g.advance_token(&self.vocab_bytes, next_tok);
                !ok || g.is_finished()
            } else {
                false
            };

            while !done && generated.len() < params.max_tokens {
                let rem = params.max_tokens - generated.len();
                let mut item = SwarmStepItem {
                    session_id: session_id.to_owned(),
                    anchor_tok: next_tok,
                    max_new_tokens: rem,
                    spec_k: self.default_spec_k(),
                    temperature: params.temperature,
                    top_k: params.top_k,
                    top_p: params.top_p,
                    min_p: params.min_p,
                    presence_penalty: params.presence_penalty,
                    frequency_penalty: params.frequency_penalty,
                    repetition_penalty: params.repetition_penalty,
                    penalty_tokens: &pen_vec,
                    grammar: grammar.as_deref_mut(),
                };
                let mut step_out = self.step_swarm_batch(std::slice::from_mut(&mut item))?;
                let out = step_out.pop().unwrap();
                drafts_proposed += out.drafts_proposed;
                drafts_accepted += out.drafts_accepted;
                for tok in out.emitted_tokens {
                    if generated.len() >= params.max_tokens {
                        break;
                    }
                    if track_pen {
                        if let Some(e) = pen_vec.iter_mut().find(|x| x.0 == tok) {
                            e.1 = e.1.saturating_add(1);
                        } else {
                            pen_vec.push((tok, 1));
                        }
                    }
                    generated.push(tok);
                }
                next_tok = out.next_anchor_tok;
                done = out.finished || generated.len() >= params.max_tokens;
            }
        }

        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let decode_tok_s = if decode_ms > 0.0 && generated.len() > 1 {
            ((generated.len() - 1) as f64) / (decode_ms / 1000.0)
        } else if decode_ms > 0.0 {
            (generated.len() as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let moe_lookups = self.stats.moe_lookups - l0;
        let moe_hits = self.stats.moe_hits - h0;
        let moe_hit_rate = if moe_lookups > 0 { moe_hits as f64 / moe_lookups as f64 } else { 1.0 };
        let draft_accept_rate = if drafts_proposed > 0 {
            drafts_accepted as f64 / drafts_proposed as f64
        } else {
            0.0
        };

        let text = self.tokenizer.decode(&generated, true);
        let stats = GenerationStats {
            prompt_tokens: prompt_tokens.len(),
            generated_tokens: generated.len(),
            prefill_ms,
            decode_ms,
            decode_tok_s,
            total_ms,
            drafts_proposed,
            drafts_accepted,
            draft_accept_rate,
            moe_lookups,
            moe_hits,
            moe_hit_rate,
        };
        Ok((text, generated, stats))
    }

    pub fn calibrate_expert_ranks(&mut self, corpus: &[&str]) -> Result<Vec<ExpertRankEntry>, ModelError> {
        let profiles = self.profile_reap_saliency(corpus, &[])?;
        let mut scored: Vec<(f64, u16, u16)> =
            Vec::with_capacity(self.hp.total_trunk_routed_experts());
        for lp in &profiles {
            let eb_f = lp.expert_bytes.max(1) as f64;
            for ex in 0..lp.n_experts {
                let w = lp.domain_saliency[ex] + lp.think_saliency[ex];
                let score = (lp.counts[ex] as f64 + 0.25 * w) / eb_f;
                scored.push((score, lp.layer as u16, ex as u16));
            }
        }
        scored.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        Ok(scored
            .into_iter()
            .map(|(_, layer, expert)| ExpertRankEntry { layer, expert })
            .collect())
    }

    pub fn profile_reap_saliency(
        &mut self,
        domain_corpus: &[&str],
        think_corpus: &[&str],
    ) -> Result<Vec<ReapLayerProfile>, ModelError> {
        self.hip.bind_thread()?;
        self.calib_stats = Some(Box::new(GlmCalibStats {
            counts: vec![[0u64; 512]; self.hp.trunk_block_count],
            weights: vec![[0.0f64; 512]; self.hp.trunk_block_count],
            think_weights: vec![[0.0f64; 512]; self.hp.trunk_block_count],
            think_mask: Vec::new(),
        }));

        let sid = "__calib__";
        let res: Result<(), ModelError> = (|| {
            for (force_think, corpus) in [(false, domain_corpus), (true, think_corpus)] {
                for &sample in corpus {
                    self.state_pool.create_session(sid, &self.stream)?;
                    let toks = self.tokenizer.encode(sample, true);
                    if toks.is_empty() {
                        continue;
                    }
                    let full_mask = build_think_token_mask(&self.tokenizer, &toks, force_think);
                    for (chunk, cmask) in toks
                        .chunks(self.max_chunk_tokens)
                        .zip(full_mask.chunks(self.max_chunk_tokens))
                    {
                        if let Some(ref mut cs) = self.calib_stats {
                            cs.think_mask.clear();
                            cs.think_mask.extend_from_slice(cmask);
                        }
                        self.forward_trunk_single(sid, chunk, 1, Some(HeadOutMode::Greedy), None, false)?;
                    }
                }
            }
            Ok(())
        })();

        let cal = self.calib_stats.take().unwrap();
        self.state_pool.release_session(sid);
        res?;

        let mut out = Vec::with_capacity(self.moe_total_layers);
        for il in self.hp.leading_dense_block_count..self.hp.trunk_block_count {
            let GlmFfnWeights::Moe { ref cpu_moe, ref gate_inp, .. } = self.layers[il].ffn else {
                continue;
            };
            let n_exp = gate_inp.ne1;
            let eb = self.hp.n_ff_exp * cpu_moe.qt_gate.row_bytes(self.hp.n_embd)
                + self.hp.n_ff_exp * cpu_moe.qt_up.row_bytes(self.hp.n_embd)
                + self.hp.n_embd * cpu_moe.qt_down.row_bytes(self.hp.n_ff_exp);
            out.push(ReapLayerProfile {
                layer: il,
                n_experts: n_exp,
                expert_bytes: eb,
                counts: cal.counts[il][..n_exp].to_vec(),
                domain_saliency: cal.weights[il][..n_exp].to_vec(),
                think_saliency: cal.think_weights[il][..n_exp].to_vec(),
            });
        }
        Ok(out)
    }

    pub fn save_calibrated_expert_ranks(
        &mut self,
        out_path: &Path,
        corpus: &[&str],
    ) -> Result<Vec<ExpertRankEntry>, ModelError> {
        let entries = self.calibrate_expert_ranks(corpus)?;
        save_expert_rank_table(out_path, self.moe_total_layers, self.hp.expert_count, &entries)?;
        Ok(entries)
    }

    pub fn compact_to_orig(&self) -> &[u32] {
        &self.hp.compact_to_orig
    }

    /// Evaluate full-vocabulary logits (`[k * vocab_size]`, `k = n_out.clamp(1, 16).min(tokens.len())`)
    /// for the trailing `k` positions of `tokens` using a temporary zero-leak session.
    pub fn eval_tail_logits(&mut self, tokens: &[u32], n_out: usize) -> Result<Vec<f32>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::EmptyPrompt);
        }
        self.hip.bind_thread()?;
        let k = n_out.clamp(1, 16).min(tokens.len());
        let sid = "__kl_probe__";
        self.state_pool.create_session(sid, &self.stream)?;
        let res = (|| -> Result<Vec<f32>, ModelError> {
            let max_c = self.max_chunk_tokens;
            if tokens.len() <= max_c {
                self.forward_trunk_single(sid, tokens, k, Some(HeadOutMode::FullLogits), None, false)?;
            } else {
                let tail_len = max_c.max(k).min(tokens.len());
                let prefix_end = tokens.len() - tail_len;
                for ch in tokens[..prefix_end].chunks(max_c) {
                    self.forward_trunk_single(sid, ch, 1, Some(HeadOutMode::Greedy), None, false)?;
                }
                self.forward_trunk_single(
                    sid,
                    &tokens[prefix_end..],
                    k,
                    Some(HeadOutMode::FullLogits),
                    None,
                    false,
                )?;
            }
            Ok(self.scratch.h_logits.as_slice()[..k * self.hp.vocab_size].to_vec())
        })();
        self.state_pool.release_session(sid);
        res
    }

    /// Capture full Teacher FFN `(h_in, y_out)` across all MoE layers `3..trunk_block_count`
    /// plus final post-`output_norm` hidden states `h_final` in BF16.
    pub fn capture_teacher_heal(&mut self, seqs: &[Vec<u32>]) -> Result<GlmTeacherHealCapture, ModelError> {
        self.hip.bind_thread()?;
        let total_tokens: usize = seqs.iter().map(|s| s.len()).sum();
        let n_embd = self.hp.n_embd;
        let moe_cnt = self.hp.trunk_block_count.saturating_sub(self.hp.leading_dense_block_count);
        let mut moe_layers = Vec::with_capacity(moe_cnt);
        for _ in 0..moe_cnt {
            moe_layers.push(GlmLayerHealSample {
                h_in_bf16: Vec::with_capacity(total_tokens * n_embd),
                y_out_bf16: Vec::with_capacity(total_tokens * n_embd),
            });
        }
        self.heal_capture = Some(Box::new(GlmHealCaptureAcc {
            leading_dense: self.hp.leading_dense_block_count,
            moe_layers,
            h_final_bf16: Vec::with_capacity(total_tokens * n_embd),
            only_final: false,
            tmp_f32: Vec::new(),
        }));

        let sid = "__heal_teacher__";
        let res = (|| -> Result<(), ModelError> {
            for seq in seqs {
                if seq.is_empty() {
                    continue;
                }
                self.state_pool.create_session(sid, &self.stream)?;
                for ch in seq.chunks(self.max_chunk_tokens) {
                    self.forward_trunk_single(sid, ch, 1, Some(HeadOutMode::Greedy), None, false)?;
                }
            }
            Ok(())
        })();
        let acc = self.heal_capture.take().unwrap();
        self.state_pool.release_session(sid);
        res?;

        Ok(GlmTeacherHealCapture {
            total_tokens,
            n_embd,
            n_ff_shexp: self.hp.n_ff_shexp,
            leading_dense: self.hp.leading_dense_block_count,
            trunk_blocks: self.hp.trunk_block_count,
            moe_layers: acc.moe_layers,
            h_final_bf16: acc.h_final_bf16,
        })
    }

    /// Capture only end-to-end post-`output_norm` `h_final` (`[total_tokens * n_embd]` F32) across `seqs`.
    pub fn capture_student_final_hidden(&mut self, seqs: &[Vec<u32>]) -> Result<Vec<f32>, ModelError> {
        self.hip.bind_thread()?;
        let total_tokens: usize = seqs.iter().map(|s| s.len()).sum();
        let n_embd = self.hp.n_embd;
        self.heal_capture = Some(Box::new(GlmHealCaptureAcc {
            leading_dense: self.hp.leading_dense_block_count,
            moe_layers: Vec::new(),
            h_final_bf16: Vec::with_capacity(total_tokens * n_embd),
            only_final: true,
            tmp_f32: Vec::new(),
        }));
        let sid = "__heal_student__";
        let res = (|| -> Result<(), ModelError> {
            for seq in seqs {
                if seq.is_empty() {
                    continue;
                }
                self.state_pool.create_session(sid, &self.stream)?;
                for ch in seq.chunks(self.max_chunk_tokens) {
                    self.forward_trunk_single(sid, ch, 1, Some(HeadOutMode::Greedy), None, false)?;
                }
            }
            Ok(())
        })();
        let acc = self.heal_capture.take().unwrap();
        self.state_pool.release_session(sid);
        res?;
        Ok(acc.h_final_bf16.into_iter().map(bf16_bits_to_f32).collect())
    }

    /// Evaluate unhealed MoE (`moe_only_f32`) + Shared-Expert (`shexp_base_f32`, `z_shexp_f32`)
    /// at MoE block `il` over `h_in_bf16` (`[total_tokens * n_embd]`) in `<= 64`-token batches.
    pub fn eval_moe_layer_on_inputs(
        &mut self,
        il: usize,
        h_in_bf16: &[u16],
    ) -> Result<GlmStudentLayerEval, ModelError> {
        self.hip.bind_thread()?;
        let n_embd = self.hp.n_embd;
        let n_shexp = self.hp.n_ff_shexp;
        assert_eq!(h_in_bf16.len() % n_embd, 0);
        let total_tokens = h_in_bf16.len() / n_embd;

        let mut moe_only_f32 = vec![0.0f32; total_tokens * n_embd];
        let mut shexp_base_f32 = vec![0.0f32; total_tokens * n_embd];
        let mut z_shexp_f32 = vec![0.0f32; total_tokens * n_shexp];
        let mut staging_cursor = 0usize;
        let mut y_tot_tmp = vec![0.0f32; CPU_MOE_MAX_T * n_embd];

        let mut t0 = 0usize;
        while t0 < total_tokens {
            let nt = (total_tokens - t0).min(CPU_MOE_MAX_T);
            let cur_len = nt * n_embd;
            {
                let h_dst = &mut self.scratch.h_cur.as_mut_slice()[..cur_len];
                let h_src = &h_in_bf16[t0 * n_embd..(t0 + nt) * n_embd];
                for (d, &b) in h_dst.iter_mut().zip(h_src.iter()) {
                    *d = bf16_bits_to_f32(b);
                }
            }
            self.scratch
                .cur_norm
                .copy_chunk_from_host(0, &self.scratch.h_cur.as_slice()[..cur_len], &self.stream)?;

            Self::run_hybrid_moe_layer(
                &self.kernels,
                &self.stream,
                &self.d2h_ev,
                il,
                &mut self.layers[il],
                &mut self.cold_moe,
                self.spec_snaps.kda_snaps.as_mut_ptr() as *mut u8,
                &mut self.staging,
                &mut self.scratch,
                &self.cpu_pool,
                &self.all_cpu_e2s,
                &self.hp,
                nt,
                false,
                &mut staging_cursor,
                &mut self.stats.moe_lookups,
                &mut self.stats.moe_hits,
                None,
                None,
                1.0,
            )?;

            self.scratch
                .sub_out
                .copy_slice_to_host(0, &mut y_tot_tmp[..cur_len], &self.stream)?;
            self.scratch.work1.copy_slice_to_host(
                0,
                &mut z_shexp_f32[t0 * n_shexp..(t0 + nt) * n_shexp],
                &self.stream,
            )?;
            let shexp_o_off = 2 * nt * n_shexp;
            let sh_dst = &mut shexp_base_f32[t0 * n_embd..(t0 + nt) * n_embd];
            self.scratch
                .work1
                .copy_slice_to_host(shexp_o_off, sh_dst, &self.stream)?;
            self.stream.synchronize()?;

            let m_dst = &mut moe_only_f32[t0 * n_embd..(t0 + nt) * n_embd];
            for i in 0..cur_len {
                m_dst[i] = y_tot_tmp[i] - sh_dst[i];
            }
            t0 += nt;
        }

        Ok(GlmStudentLayerEval {
            moe_only_f32,
            shexp_base_f32,
            z_shexp_f32,
        })
    }

    pub fn reload_adapter(&mut self, key: &str, path: &Path) -> Result<(), ModelError> {
        self.hip.bind_thread()?;
        self.lora
            .reload_and_activate(key, path, self.hp.trunk_block_count, &self.stream)?;
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct GlmColdMoePtrs {
    work1: *mut u8,
    top_idx: *const i32,
    act_slots: *mut i32,
    bkt_offs: *mut i32,
    bkt_assigns: *mut i32,
    d_n_act: *mut i32,
    d_miss: *mut i32,
    cur_norm: *const f32,
    work0: *mut f32,
    top_wts: *const f32,
    sub_out: *mut f32,
}

impl GlmColdMoePtrs {
    fn from_scratch(scratch: &mut GlmScratch) -> Self {
        Self {
            work1: scratch.work1.as_mut_ptr() as *mut u8,
            top_idx: scratch.top_idx.as_ptr(),
            act_slots: scratch.act_slots.as_mut_ptr(),
            bkt_offs: scratch.bkt_offs.as_mut_ptr(),
            bkt_assigns: scratch.bkt_assigns.as_mut_ptr(),
            d_n_act: scratch.d_n_act.as_mut_ptr(),
            d_miss: scratch.d_miss.as_mut_ptr(),
            cur_norm: scratch.cur_norm.as_ptr(),
            work0: scratch.work0.as_mut_ptr(),
            top_wts: scratch.top_wts.as_ptr(),
            sub_out: scratch.sub_out.as_mut_ptr(),
        }
    }
}

struct GlmColdMoeChunkLayout {
    n_exp_u: usize,
    g_eb: usize,
    u_eb: usize,
    d_eb: usize,
    exp_bytes: usize,
    hdr_bytes: usize,
    slot_cap: usize,
    q_staging: usize,
    layer_batch_exps: usize,
    slot_addrs: [usize; COLD_MOE_SLOTS],
}

impl GlmColdMoeChunkLayout {
    fn build(
        cold_moe: &mut GlmColdMoeGpu,
        kda_snaps_ptr: *mut u8,
        staging: &PinnedHostBuffer<u8>,
        cpu_moe: &GlmCpuMoeRef,
        cptrs: &GlmColdMoePtrs,
        hp: &Glm5NextHyperParams,
    ) -> Self {
        let g_eb = hp.n_ff_exp * cpu_moe.qt_gate.row_bytes(hp.n_embd);
        let u_eb = hp.n_ff_exp * cpu_moe.qt_up.row_bytes(hp.n_embd);
        let d_eb = hp.n_embd * cpu_moe.qt_down.row_bytes(hp.n_ff_exp);
        let hdr_bytes = cold_moe.hdr_bytes;
        let slot_cap = cold_moe.slot_cap_bytes;
        let q_staging = staging.as_slice().len() / COLD_MOE_SLOTS;
        let cap_bytes = slot_cap.min(q_staging).saturating_sub(hdr_bytes);
        let exp_bytes = (g_eb + u_eb + d_eb).max(1);
        let layer_batch_exps = (cap_bytes / exp_bytes).max(1);
        let slot_addrs: [usize; COLD_MOE_SLOTS] = if let Some(extra) = &mut cold_moe.extra_bufs {
            let mut addrs = [0usize; COLD_MOE_SLOTS];
            addrs[0] = cold_moe.buf0.as_mut_ptr() as usize;
            for (i, b) in extra.iter_mut().enumerate() {
                addrs[i + 1] = b.as_mut_ptr() as usize;
            }
            addrs
        } else {
            let mut addrs = [0usize; COLD_MOE_SLOTS];
            for (i, addr) in addrs[..10].iter_mut().enumerate() {
                *addr = unsafe { kda_snaps_ptr.add(i * slot_cap) as usize };
            }
            let w1_base = unsafe { cptrs.work1.add(cold_moe.work1_alias_off) };
            for i in 0..6 {
                addrs[10 + i] = unsafe { w1_base.add(i * slot_cap) as usize };
            }
            addrs
        };
        Self {
            n_exp_u: hp.expert_count,
            g_eb,
            u_eb,
            d_eb,
            exp_bytes,
            hdr_bytes,
            slot_cap,
            q_staging,
            layer_batch_exps,
            slot_addrs,
        }
    }
}

fn prime_cold_moe_chunk(
    layout: &GlmColdMoeChunkLayout,
    chunk: &[usize],
    slot: usize,
    cold: &mut GlmColdMoeGpu,
    staging: &mut PinnedHostBuffer<u8>,
    cpu_moe: &GlmCpuMoeRef,
    cpu_pool: Option<&PinnedPool>,
) -> Result<(), ModelError> {
    let b = chunk.len();
    if cold.slot_used[slot] {
        cold.h2d_ev[slot].synchronize()?;
        cold.h2d_stream.wait_event(&cold.comp_ev[slot])?;
    }

    let stg_base_addr = staging.as_mut_slice().as_mut_ptr() as usize;
    let q_base = stg_base_addr + slot * layout.q_staging;
    let total_bytes = layout.hdr_bytes + b * layout.exp_bytes;
    assert!(total_bytes <= layout.slot_cap && total_bytes <= layout.q_staging);

    let e2s_slice = unsafe { std::slice::from_raw_parts_mut(q_base as *mut i32, layout.n_exp_u) };
    e2s_slice.fill(-1);
    for (s_idx, &ex) in chunk.iter().enumerate() {
        e2s_slice[ex] = s_idx as i32;
    }

    let g_src = cpu_moe.gate_slice();
    let u_src = cpu_moe.up_slice();
    let d_src = cpu_moe.down_slice();
    let g_eb = layout.g_eb;
    let u_eb = layout.u_eb;
    let d_eb = layout.d_eb;
    let exp_bytes = layout.exp_bytes;
    let w_base = q_base + layout.hdr_bytes;
    let pack_one = |i: usize, ex: usize| {
        let dst_ptr = (w_base + i * exp_bytes) as *mut u8;
        unsafe {
            std::ptr::copy_nonoverlapping(g_src.as_ptr().add(ex * g_eb), dst_ptr, g_eb);
            std::ptr::copy_nonoverlapping(u_src.as_ptr().add(ex * u_eb), dst_ptr.add(g_eb), u_eb);
            std::ptr::copy_nonoverlapping(d_src.as_ptr().add(ex * d_eb), dst_ptr.add(g_eb + u_eb), d_eb);
        }
    };
    let pool = cpu_pool.unwrap_or(&cold.packer_pool);
    if b >= 2 {
        pool.dispatch(b, |i| pack_one(i, chunk[i]));
    } else {
        for (i, &ex) in chunk.iter().enumerate() {
            pack_one(i, ex);
        }
    }

    let stg_slice = unsafe { std::slice::from_raw_parts(q_base as *const u8, total_bytes) };
    unsafe {
        cold.h2d_stream.copy_htod_raw(layout.slot_addrs[slot] as *mut u8, stg_slice)?;
    }
    cold.h2d_ev[slot].record(&cold.h2d_stream)?;
    cold.slot_used[slot] = true;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn enqueue_cold_moe_chunk(
    k: &HipKernels,
    stream: &HipStream,
    cold_moe: &mut GlmColdMoeGpu,
    layout: &GlmColdMoeChunkLayout,
    cpu_moe: &GlmCpuMoeRef,
    cptrs: &GlmColdMoePtrs,
    hp: &Glm5NextHyperParams,
    nt: usize,
    swiglu_limit: f32,
    chunk: &[usize],
    slot: usize,
    miss_freq: Option<&[u16; 512]>,
) -> Result<(), ModelError> {
    let n_embd = hp.n_embd as i32;
    let n_ff = hp.n_ff_exp as i32;
    let top_k = hp.expert_used_count as i32;
    let n_exp = hp.expert_count as i32;
    let topk_len = (nt * hp.expert_used_count) as i32;
    let g_eb = layout.g_eb;
    let u_eb = layout.u_eb;
    let exp_bytes = layout.exp_bytes;
    let hdr_bytes = layout.hdr_bytes;
    let b = chunk.len();

    stream.wait_event(&cold_moe.h2d_ev[slot])?;
    let base_dev = layout.slot_addrs[slot] as *const u8;
    let e2s_ptr = base_dev as *const i32;
    let g_ptr = unsafe { base_dev.add(hdr_bytes) };
    let u_ptr = unsafe { g_ptr.add(g_eb) };
    let d_ptr = unsafe { u_ptr.add(u_eb) };

    k.moe_build_buckets(
        stream,
        cptrs.top_idx,
        e2s_ptr,
        cptrs.act_slots,
        cptrs.bkt_offs,
        cptrs.bkt_assigns,
        cptrs.d_n_act,
        cptrs.d_miss,
        topk_len,
        n_exp,
    )?;

    let max_buckets = b as u32;
    let (min_f, max_f) = if let Some(freqs) = miss_freq {
        let mut lo = usize::MAX;
        let mut hi = 0usize;
        for &ex in chunk {
            let f = freqs[ex] as usize;
            lo = lo.min(f);
            hi = hi.max(f);
        }
        (lo, hi)
    } else {
        (1usize, nt)
    };
    let (simt_max_m, wmma_min_m): (i32, i32) = if nt > 128 { (4, 5) } else { (8, 9) };
    if max_f <= simt_max_m as usize {
        k.moe_gate_up_bucketed_clamped(
            stream, g_ptr, exp_bytes, u_ptr, exp_bytes, cptrs.act_slots, cptrs.bkt_offs, cptrs.bkt_assigns, cptrs.d_n_act,
            cptrs.cur_norm, cptrs.work0, n_embd, n_ff, top_k, cpu_moe.qt_gate, cpu_moe.qt_up, max_buckets, i32::MAX, swiglu_limit,
        )?;
        k.moe_down_bucketed_atomic(
            stream, d_ptr, exp_bytes, cptrs.act_slots, cptrs.bkt_offs, cptrs.bkt_assigns, cptrs.d_n_act,
            cptrs.top_wts, cptrs.work0, cptrs.sub_out, n_embd, n_ff, top_k, cpu_moe.qt_down, max_buckets, i32::MAX,
        )?;
    } else if min_f >= wmma_min_m as usize {
        k.moe_wmma_gate_up_bucketed_clamped(
            stream, g_ptr, exp_bytes, u_ptr, exp_bytes, cptrs.act_slots, cptrs.bkt_offs, cptrs.bkt_assigns, cptrs.d_n_act,
            cptrs.cur_norm, cptrs.work0, n_embd, n_ff, top_k, cpu_moe.qt_gate, cpu_moe.qt_up, max_buckets, 1, (max_f as u32).max(1), swiglu_limit,
        )?;
        k.moe_wmma_down_bucketed_atomic(
            stream, d_ptr, exp_bytes, cptrs.act_slots, cptrs.bkt_offs, cptrs.bkt_assigns, cptrs.d_n_act,
            cptrs.top_wts, cptrs.work0, cptrs.sub_out, n_embd, n_ff, top_k, cpu_moe.qt_down, max_buckets, 1, (max_f as u32).max(1),
        )?;
    } else {
        k.moe_gate_up_bucketed_clamped(
            stream, g_ptr, exp_bytes, u_ptr, exp_bytes, cptrs.act_slots, cptrs.bkt_offs, cptrs.bkt_assigns, cptrs.d_n_act,
            cptrs.cur_norm, cptrs.work0, n_embd, n_ff, top_k, cpu_moe.qt_gate, cpu_moe.qt_up, max_buckets, simt_max_m, swiglu_limit,
        )?;
        k.moe_wmma_gate_up_bucketed_clamped(
            stream, g_ptr, exp_bytes, u_ptr, exp_bytes, cptrs.act_slots, cptrs.bkt_offs, cptrs.bkt_assigns, cptrs.d_n_act,
            cptrs.cur_norm, cptrs.work0, n_embd, n_ff, top_k, cpu_moe.qt_gate, cpu_moe.qt_up, max_buckets, wmma_min_m, (max_f as u32).max(1), swiglu_limit,
        )?;
        k.moe_down_bucketed_atomic(
            stream, d_ptr, exp_bytes, cptrs.act_slots, cptrs.bkt_offs, cptrs.bkt_assigns, cptrs.d_n_act,
            cptrs.top_wts, cptrs.work0, cptrs.sub_out, n_embd, n_ff, top_k, cpu_moe.qt_down, max_buckets, simt_max_m,
        )?;
        k.moe_wmma_down_bucketed_atomic(
            stream, d_ptr, exp_bytes, cptrs.act_slots, cptrs.bkt_offs, cptrs.bkt_assigns, cptrs.d_n_act,
            cptrs.top_wts, cptrs.work0, cptrs.sub_out, n_embd, n_ff, top_k, cpu_moe.qt_down, max_buckets, wmma_min_m, (max_f as u32).max(1),
        )?;
    }
    cold_moe.comp_ev[slot].record(stream)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn prime_and_enqueue_cold_moe_prefix(
    k: &HipKernels,
    stream: &HipStream,
    cold_moe: &mut GlmColdMoeGpu,
    kda_snaps_ptr: *mut u8,
    staging: &mut PinnedHostBuffer<u8>,
    cpu_moe: &GlmCpuMoeRef,
    cptrs: &GlmColdMoePtrs,
    cpu_pool: &PinnedPool,
    hp: &Glm5NextHyperParams,
    nt: usize,
    swiglu_limit: f32,
    missed_experts: &[usize],
    miss_freq: Option<&[u16; 512]>,
    max_pre_prime: usize,
) -> Result<(GlmColdMoeChunkLayout, usize), ModelError> {
    let layout = GlmColdMoeChunkLayout::build(cold_moe, kda_snaps_ptr, staging, cpu_moe, cptrs, hp);
    let chunks: Vec<&[usize]> = missed_experts.chunks(layout.layer_batch_exps).collect();
    let pre_prime = chunks.len().min(max_pre_prime);
    for (p, chunk) in chunks.iter().take(pre_prime).enumerate() {
        let slot = p & (COLD_MOE_SLOTS - 1);
        prime_cold_moe_chunk(&layout, chunk, slot, cold_moe, staging, cpu_moe, Some(cpu_pool))?;
        enqueue_cold_moe_chunk(
            k, stream, cold_moe, &layout, cpu_moe, cptrs, hp, nt, swiglu_limit, chunk, slot, miss_freq,
        )?;
    }
    Ok((layout, pre_prime))
}

#[allow(clippy::too_many_arguments)]
fn run_cold_moe_chunks(
    k: &HipKernels,
    stream: &HipStream,
    cold_moe: &mut GlmColdMoeGpu,
    layout: &GlmColdMoeChunkLayout,
    staging: &mut PinnedHostBuffer<u8>,
    cpu_moe: &GlmCpuMoeRef,
    cptrs: &GlmColdMoePtrs,
    cpu_pool: Option<&PinnedPool>,
    hp: &Glm5NextHyperParams,
    nt: usize,
    swiglu_limit: f32,
    missed_experts: &[usize],
    miss_freq: Option<&[u16; 512]>,
    pre_prime: usize,
) -> Result<(), ModelError> {
    if missed_experts.is_empty() {
        return Ok(());
    }
    let chunks: Vec<&[usize]> = missed_experts.chunks(layout.layer_batch_exps).collect();
    let eff_pre_prime = chunks.len().min(pre_prime);
    for (p, chunk) in chunks.iter().enumerate().take(eff_pre_prime) {
        prime_cold_moe_chunk(layout, chunk, p & (COLD_MOE_SLOTS - 1), cold_moe, staging, cpu_moe, cpu_pool)?;
    }
    for (ci, chunk) in chunks.iter().enumerate() {
        let next_ci = ci + eff_pre_prime;
        if next_ci < chunks.len() {
            prime_cold_moe_chunk(
                layout, chunks[next_ci], next_ci & (COLD_MOE_SLOTS - 1), cold_moe, staging, cpu_moe, cpu_pool,
            )?;
        }
        let cur = ci & (COLD_MOE_SLOTS - 1);
        enqueue_cold_moe_chunk(
            k, stream, cold_moe, layout, cpu_moe, cptrs, hp, nt, swiglu_limit, chunk, cur, miss_freq,
        )?;
    }
    Ok(())
}

fn page_missed_experts_pool(
    stream: &HipStream,
    gpu_moe: &mut GlmGpuMoeWeights,
    cpu_moe: &GlmCpuMoeRef,
    staging: &mut PinnedHostBuffer<u8>,
    cpu_pool: &PinnedPool,
    to_page: &[usize],
) -> Result<(), ModelError> {
    if to_page.is_empty() {
        return Ok(());
    }
    let g_eb = gpu_moe.gate_exp_stride;
    let u_eb = gpu_moe.up_exp_stride;
    let d_eb = gpu_moe.down_exp_stride;
    let exp_total = g_eb + u_eb + d_eb;
    let cap = (staging.as_slice().len() / exp_total).max(1);
    let victims = gpu_moe.alloc_victims(to_page.len());

    let g_ptr = cpu_moe.gate_slice().as_ptr() as usize;
    let u_ptr = cpu_moe.up_slice().as_ptr() as usize;
    let d_ptr = cpu_moe.down_slice().as_ptr() as usize;

    for (ci, chunk) in to_page.chunks(cap).enumerate() {
        if ci > 0 {
            stream.synchronize()?;
        }
        let b = chunk.len();
        let stg_addr = staging.as_mut_slice().as_mut_ptr() as usize;
        let copy_one = |i: usize, ex: usize| {
            let base_ptr = unsafe { (stg_addr as *mut u8).add(i * exp_total) };
            unsafe {
                std::ptr::copy_nonoverlapping((g_ptr as *const u8).add(ex * g_eb), base_ptr, g_eb);
                std::ptr::copy_nonoverlapping((u_ptr as *const u8).add(ex * u_eb), base_ptr.add(g_eb), u_eb);
                std::ptr::copy_nonoverlapping((d_ptr as *const u8).add(ex * d_eb), base_ptr.add(g_eb + u_eb), d_eb);
            }
        };
        if b >= 3 {
            cpu_pool.dispatch(b, |i| copy_one(i, chunk[i]));
        } else {
            for (i, &ex) in chunk.iter().enumerate() {
                copy_one(i, ex);
            }
        }
        let stg = staging.as_slice();
        for (i, &ex) in chunk.iter().enumerate() {
            let victim = victims[ci * cap + i];
            let old_ex = gpu_moe.slot_to_exp[victim] as usize;
            gpu_moe.exp_to_slot_host[old_ex] = -1;
            gpu_moe.exp_to_slot_host[ex] = victim as i32;
            gpu_moe.slot_to_exp[victim] = ex as u16;
            let base = i * exp_total;
            gpu_moe.gate.buf.copy_chunk_from_host(victim * g_eb, &stg[base..base + g_eb], stream)?;
            gpu_moe.up.buf.copy_chunk_from_host(victim * u_eb, &stg[base + g_eb..base + g_eb + u_eb], stream)?;
            gpu_moe.down.buf.copy_chunk_from_host(victim * d_eb, &stg[base + g_eb + u_eb..base + exp_total], stream)?;
        }
    }
    gpu_moe.exp_to_slot.copy_from_host(&gpu_moe.exp_to_slot_host, stream)?;
    Ok(())
}

fn page_missed_experts_cursor(
    stream: &HipStream,
    gpu_moe: &mut GlmGpuMoeWeights,
    cpu_moe: &GlmCpuMoeRef,
    staging: &mut PinnedHostBuffer<u8>,
    staging_cursor: &mut usize,
    to_page: &[usize],
) -> Result<(), ModelError> {
    if to_page.is_empty() {
        return Ok(());
    }
    let g_eb = gpu_moe.gate_exp_stride;
    let u_eb = gpu_moe.up_exp_stride;
    let d_eb = gpu_moe.down_exp_stride;
    let exp_total = g_eb + u_eb + d_eb;
    let needed = to_page.len() * exp_total;
    let stg_cap = staging.as_slice().len();
    if needed > stg_cap {
        return Ok(());
    }
    if *staging_cursor + needed > stg_cap {
        stream.synchronize()?;
        *staging_cursor = 0;
    }
    let base_off = *staging_cursor;
    *staging_cursor += needed;

    let victims = gpu_moe.alloc_victims(to_page.len());
    let g_ptr = cpu_moe.gate_slice().as_ptr();
    let u_ptr = cpu_moe.up_slice().as_ptr();
    let d_ptr = cpu_moe.down_slice().as_ptr();
    {
        let stg_mut = &mut staging.as_mut_slice()[base_off..base_off + needed];
        for (i, &ex) in to_page.iter().enumerate() {
            let dst = &mut stg_mut[i * exp_total..(i + 1) * exp_total];
            unsafe {
                std::ptr::copy_nonoverlapping(g_ptr.add(ex * g_eb), dst.as_mut_ptr(), g_eb);
                std::ptr::copy_nonoverlapping(u_ptr.add(ex * u_eb), dst.as_mut_ptr().add(g_eb), u_eb);
                std::ptr::copy_nonoverlapping(d_ptr.add(ex * d_eb), dst.as_mut_ptr().add(g_eb + u_eb), d_eb);
            }
        }
    }
    let stg = &staging.as_slice()[base_off..base_off + needed];
    for (i, &ex) in to_page.iter().enumerate() {
        let victim = victims[i];
        let old_ex = gpu_moe.slot_to_exp[victim] as usize;
        gpu_moe.exp_to_slot_host[old_ex] = -1;
        gpu_moe.exp_to_slot_host[ex] = victim as i32;
        gpu_moe.slot_to_exp[victim] = ex as u16;
        gpu_moe.slot_ref[victim] = 2;
        let off = i * exp_total;
        gpu_moe.gate.buf.copy_chunk_from_host(victim * g_eb, &stg[off..off + g_eb], stream)?;
        gpu_moe.up.buf.copy_chunk_from_host(victim * u_eb, &stg[off + g_eb..off + g_eb + u_eb], stream)?;
        gpu_moe.down.buf.copy_chunk_from_host(victim * d_eb, &stg[off + g_eb + u_eb..off + exp_total], stream)?;
    }
    gpu_moe.exp_to_slot.copy_from_host(&gpu_moe.exp_to_slot_host, stream)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_clamped_ffn(
    k: &HipKernels,
    stream: &HipStream,
    gate: &GpuTensor,
    up: &GpuTensor,
    down: &GpuTensor,
    cur_norm: &DeviceBuffer<f32>,
    hid_ptr: *mut f32,
    up_ptr: *mut f32,
    out_ptr: *mut f32,
    n_embd: i32,
    nt: i32,
    limit: f32,
) -> Result<(), HipError> {
    let n_ff = gate.ne1 as i32;
    let nt_u = nt as u32;
    if nt <= 16 && (n_embd % 8 == 0) {
        k.shexp_gate_up_glu_mt_clamped(
            stream,
            gate.as_u8_ptr(),
            up.as_u8_ptr(),
            cur_norm.as_ptr(),
            hid_ptr,
            n_ff,
            n_embd,
            gate.qt,
            up.qt,
            nt,
            limit,
        )?;
    } else {
        k.gemm_quant(stream, gate.as_u8_ptr(), cur_norm.as_ptr(), hid_ptr, n_ff, gate.ne0 as i32, gate.qt, nt_u)?;
        k.gemm_quant(stream, up.as_u8_ptr(), cur_norm.as_ptr(), up_ptr, up.ne1 as i32, up.ne0 as i32, up.qt, nt_u)?;
        k.silu_glu_clamped(stream, hid_ptr, up_ptr, hid_ptr, nt * n_ff, limit)?;
    }
    k.gemm_quant(stream, down.as_u8_ptr(), hid_ptr, out_ptr, down.ne1 as i32, down.ne0 as i32, down.qt, nt_u)
}

#[allow(clippy::too_many_arguments)]
fn run_clamped_shexp_add(
    k: &HipKernels,
    stream: &HipStream,
    gate: &GpuTensor,
    up: &GpuTensor,
    down: &GpuTensor,
    cur_norm: &DeviceBuffer<f32>,
    shexp_g: *mut f32,
    shexp_u: *mut f32,
    shexp_o: *mut f32,
    acc_out: *mut f32,
    n_embd: i32,
    nt: i32,
    limit: f32,
    ffn_down_lora: Option<&GpuLoraPair>,
) -> Result<(), ModelError> {
    run_clamped_ffn(k, stream, gate, up, down, cur_norm, shexp_g, shexp_u, shexp_o, n_embd, nt, limit)?;
    k.add(stream, acc_out, shexp_o, acc_out, nt * n_embd)?;
    if let Some(lp) = ffn_down_lora {
        lp.apply(k, stream, shexp_g as *const f32, acc_out, nt)?;
    }
    Ok(())
}

fn upload_any_staged(
    gguf: &GgufModelSet,
    names: &[&str],
    staging: &mut PinnedHostBuffer<u8>,
    stream: &HipStream,
) -> Result<GpuTensor, ModelError> {
    for &name in names {
        if let Some(tr) = gguf.tensor(name) {
            return GpuTensor::upload_staged(&tr, staging, stream);
        }
    }
    Err(ModelError::Format(format!("Missing required tensor among {:?}", names)))
}

#[allow(clippy::too_many_arguments)]
fn load_mla_weights(
    gguf: &GgufModelSet,
    hp: &Glm5NextHyperParams,
    il: usize,
    mla_idx: usize,
    tail_slot: usize,
    need_indexer: bool,
    staging: &mut PinnedHostBuffer<u8>,
    stream: &HipStream,
) -> Result<GlmMlaWeights, ModelError> {
    let p = format!("blk.{il}");
    let q_a = GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_q_a.weight"))?, staging, stream)?;
    let q_a_norm = GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_q_a_norm.weight"))?, staging, stream)?;
    let q_b = GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_q_b.weight"))?, staging, stream)?;
    let kv_a_mqa = GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_kv_a_mqa.weight"))?, staging, stream)?;
    let kv_a_norm = GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_kv_a_norm.weight"))?, staging, stream)?;
    let k_b = GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_k_b.weight"))?, staging, stream)?;
    let v_b = GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_v_b.weight"))?, staging, stream)?;
    let wo = GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.attn_output.weight"))?, staging, stream)?;

    let indexer = if need_indexer {
        let (kpool_ape, kpool_gate) = if hp.indexer_kpool > 1 {
            (
                Some(upload_any_staged(
                    gguf,
                    &[
                        &format!("{p}.indexer_compressor_ape.weight"),
                        &format!("{p}.indexer.kpool_ape"),
                        &format!("{p}.indexer.kpool_ape.weight"),
                    ],
                    staging,
                    stream,
                )?),
                Some(upload_any_staged(
                    gguf,
                    &[
                        &format!("{p}.indexer_compressor_gate.weight"),
                        &format!("{p}.indexer.kpool_gate"),
                        &format!("{p}.indexer.kpool_gate.weight"),
                    ],
                    staging,
                    stream,
                )?),
            )
        } else {
            (None, None)
        };
        Some(GlmIndexerWeights {
            attn_q_b: upload_any_staged(
                gguf,
                &[
                    &format!("{p}.indexer.attn_q_b.weight"),
                    &format!("{p}.indexer.wq_b.weight"),
                ],
                staging,
                stream,
            )?,
            attn_k: upload_any_staged(
                gguf,
                &[
                    &format!("{p}.indexer.attn_k.weight"),
                    &format!("{p}.indexer.wk.weight"),
                ],
                staging,
                stream,
            )?,
            k_norm_w: GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.indexer.k_norm.weight"))?, staging, stream)?,
            k_norm_b: GpuTensor::upload_staged(&gguf.req_tensor(&format!("{p}.indexer.k_norm.bias"))?, staging, stream)?,
            proj: upload_any_staged(
                gguf,
                &[
                    &format!("{p}.indexer.proj.weight"),
                    &format!("{p}.indexer.weights_proj.weight"),
                ],
                staging,
                stream,
            )?,
            kpool_ape,
            kpool_gate,
        })
    } else {
        None
    };

    Ok(GlmMlaWeights {
        mla_idx,
        tail_slot,
        q_a,
        q_a_norm,
        q_b,
        kv_a_mqa,
        kv_a_norm,
        k_b,
        v_b,
        wo,
        indexer,
    })
}

fn upload_split_eh_proj(
    tref: &TensorRef<'_>,
    staging: &mut PinnedHostBuffer<u8>,
    stream: &HipStream,
) -> Result<(GpuTensor, GpuTensor), ModelError> {
    let ne0 = tref.desc.ne0();
    let ne1 = tref.desc.ne1();
    assert_eq!(ne0 % 2, 0);
    let half_ne0 = ne0 / 2;
    let qt = tref.desc.quant;
    let full_rb = qt.row_bytes(ne0);
    let half_rb = qt.row_bytes(half_ne0);
    assert_eq!(full_rb, 2 * half_rb);

    let half_total = ne1 * half_rb;
    let mut buf0 = DeviceBuffer::<u8>::alloc(half_total)?;
    let mut buf1 = DeviceBuffer::<u8>::alloc(half_total)?;
    let stg_cap = staging.as_slice().len();
    // Reserve first third of staging for read, remaining two thirds split into half0 & half1
    let max_rows = (stg_cap / (2 * full_rb)).max(1).min(ne1);
    let file = tref.shard.file();
    let base_off = tref.desc.abs_offset;

    let mut r0 = 0usize;
    while r0 < ne1 {
        let rows = (ne1 - r0).min(max_rows);
        let src_bytes = rows * full_rb;
        let dst_bytes = rows * half_rb;
        let s_mut = staging.as_mut_slice();
        file.read_exact_at(&mut s_mut[..src_bytes], (base_off + r0 * full_rb) as u64)?;
        let (src_part, dst_part) = s_mut.split_at_mut(src_bytes);
        let (dst0, dst1) = dst_part.split_at_mut(dst_bytes);
        for r in 0..rows {
            let row_src = &src_part[r * full_rb..(r + 1) * full_rb];
            dst0[r * half_rb..(r + 1) * half_rb].copy_from_slice(&row_src[..half_rb]);
            dst1[r * half_rb..(r + 1) * half_rb].copy_from_slice(&row_src[half_rb..]);
        }
        buf0.copy_chunk_from_host(r0 * half_rb, &dst0[..dst_bytes], stream)?;
        buf1.copy_chunk_from_host(r0 * half_rb, &dst1[..dst_bytes], stream)?;
        stream.synchronize()?;
        r0 += rows;
    }
    tref.advise_dontneed();
    Ok((
        GpuTensor { buf: buf0, qt, ne0: half_ne0, ne1 },
        GpuTensor { buf: buf1, qt, ne0: half_ne0, ne1 },
    ))
}

fn upload_selected_experts_evict(
    tref: &TensorRef<'_>,
    selected_exps: &[usize],
    is_perm: &[bool],
    exp_bytes: usize,
    staging: &mut PinnedHostBuffer<u8>,
    stream: &HipStream,
) -> Result<GpuTensor, ModelError> {
    let k_res = selected_exps.len();
    let total = k_res * exp_bytes;
    let mut buf = DeviceBuffer::<u8>::alloc(total)?;
    let cap_exps = (staging.as_slice().len() / exp_bytes).max(1);
    let file = tref.shard.file();
    let fd = file.as_raw_fd();
    let base_off = tref.desc.abs_offset;

    let mut done = 0usize;
    while done < k_res {
        let batch = (k_res - done).min(cap_exps);
        let dst = staging.as_mut_slice();
        let mut i = 0usize;
        while i < batch {
            let ex0 = selected_exps[done + i];
            let mut run = 1usize;
            while i + run < batch && selected_exps[done + i + run] == ex0 + run {
                run += 1;
            }
            file.read_exact_at(
                &mut dst[i * exp_bytes..(i + run) * exp_bytes],
                (base_off + ex0 * exp_bytes) as u64,
            )?;
            i += run;
        }
        buf.copy_chunk_from_host(done * exp_bytes, &staging.as_slice()[..batch * exp_bytes], stream)?;
        stream.synchronize()?;

        // Evict permanently GPU-pinned (`slot_ref == 255`) ranges from Linux page cache
        let ps = 4096usize;
        let mut p = 0usize;
        while p < batch {
            let ex0 = selected_exps[done + p];
            if !is_perm[ex0] {
                p += 1;
                continue;
            }
            let mut run = 1usize;
            while p + run < batch {
                let ex_next = selected_exps[done + p + run];
                if ex_next == ex0 + run && is_perm[ex_next] {
                    run += 1;
                } else {
                    break;
                }
            }
            let raw_start = base_off + ex0 * exp_bytes;
            let raw_end = raw_start + run * exp_bytes;
            let aligned_start = (raw_start + ps - 1) & !(ps - 1);
            let aligned_end = raw_end & !(ps - 1);
            if aligned_end > aligned_start {
                unsafe {
                    libc::posix_fadvise(
                        fd,
                        aligned_start as libc::off_t,
                        (aligned_end - aligned_start) as libc::off_t,
                        libc::POSIX_FADV_DONTNEED,
                    );
                }
            }
            p += run;
        }
        done += batch;
    }
    Ok(GpuTensor {
        buf,
        qt: tref.desc.quant,
        ne0: tref.desc.ne0(),
        ne1: tref.desc.ne1(),
    })
}

fn load_glm5_rank_table(
    cfg: &EngineConfig,
    hp: &Glm5NextHyperParams,
) -> Result<Vec<ExpertRankEntry>, ModelError> {
    if let Ok(raw) = std::env::var("AIRIG_EXPERT_RANK_PATH") {
        let p = PathBuf::from(raw.trim());
        if p.exists()
            && let Ok(t) = load_expert_rank_table(&p)
        {
            return Ok(t);
        }
    }
    if let Some(ref p) = cfg.expert_rank_path
        && p.exists()
        && p.file_name().and_then(|n| n.to_str()) != Some("expert_rank_qwen4exp.bin")
        && let Ok(t) = load_expert_rank_table(p)
    {
        return Ok(t);
    }
    if let Some(s0) = cfg.model_shards.first()
        && let Some(dir) = s0.parent()
    {
        let local_rank = dir.join("expert_rank.bin");
        if local_rank.exists()
            && let Ok(t) = load_expert_rank_table(&local_rank)
        {
            return Ok(t);
        }
    }
    let total_trunk_exps = hp.total_trunk_routed_experts();
    let candidates = [
        PathBuf::from("config/expert_rank_glm5next.bin"),
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("config/expert_rank_glm5next.bin"),
        resolve_data_home().join("config/expert_rank_glm5next.bin"),
    ];
    for p in candidates {
        if p.exists()
            && let Ok((_, _, _, t)) = load_expert_rank_table_header(&p)
            && t.len() == total_trunk_exps
        {
            return Ok(t);
        }
    }
    // Fair layer-interleaved round-robin across MoE trunk layers `3..45`
    let mut fallback = Vec::with_capacity(total_trunk_exps);
    for ex in 0..hp.expert_count {
        for il in hp.leading_dense_block_count..hp.trunk_block_count {
            if ex < hp.layer_expert_count(il) {
                fallback.push(ExpertRankEntry {
                    layer: il as u16,
                    expert: ex as u16,
                });
            }
        }
    }
    Ok(fallback)
}

unsafe fn hip_copy_d2d_f32(
    dst: *mut f32,
    src: *const f32,
    elems: usize,
    stream: &HipStream,
) -> Result<(), HipError> {
    if elems == 0 {
        return Ok(());
    }
    airig_hip::runtime::check(unsafe {
        airig_hip::ffi::hipMemcpyAsync(
            dst as *mut libc::c_void,
            src as *const libc::c_void,
            elems * std::mem::size_of::<f32>(),
            airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_DEVICE,
            stream.handle,
        )
    })
}

#[inline]
fn next_u01() -> f32 {
    static RNG_STATE: std::sync::atomic::AtomicU64 =
        std::sync::atomic::AtomicU64::new(0x9E37_79B9_7F4A_7C15);
    let mut z = RNG_STATE
        .fetch_add(0x9E37_79B9_7F4A_7C15, std::sync::atomic::Ordering::Relaxed)
        .wrapping_add(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z & 0x00ff_ffff) as f32) * (1.0 / 16_777_216.0)
}

fn sample_or_verify_topk(
    top_ids: &[i32],
    top_vals: &[f32],
    draft_tok: Option<u32>,
    params: &SamplingParams,
    vocab: &VocabBytes,
) -> u32 {
    let mut ids = [0u32; airig_hip::ops::TOPK_LOGITS_MAX_K];
    let mut probs = [0.0f32; airig_hip::ops::TOPK_LOGITS_MAX_K];
    let mut n = 0usize;
    let limit = top_ids
        .len()
        .min(top_vals.len())
        .min(airig_hip::ops::TOPK_LOGITS_MAX_K);
    for i in 0..limit {
        let id = top_ids[i];
        let v = top_vals[i];
        if id >= 0 && v.is_finite() && v > -1e29 {
            ids[n] = id as u32;
            probs[n] = v;
            n += 1;
        }
    }
    if n == 0 {
        return vocab.eos_id;
    }
    if params.temperature <= 0.0 || n == 1 {
        return ids[0];
    }

    let max_v = probs[0];
    let inv_t = 1.0 / params.temperature;
    for p in &mut probs[..n] {
        *p = ((*p - max_v) * inv_t).exp();
    }
    let min_p = params.min_p.clamp(0.0, 1.0);
    if min_p > 0.0 && n > 1 {
        let mut keep = 1usize;
        while keep < n && probs[keep] >= min_p {
            keep += 1;
        }
        n = keep;
    }
    let sum_p: f32 = probs[..n].iter().sum();
    if sum_p <= 0.0 {
        return ids[0];
    }
    for p in &mut probs[..n] {
        *p /= sum_p;
    }

    let top_p = params.top_p.clamp(0.05, 1.0);
    if top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for (i, &p) in probs[..n].iter().enumerate() {
            cum += p;
            keep = i + 1;
            if cum >= top_p {
                break;
            }
        }
        n = keep.max(1);
        if cum > 0.0 {
            let inv_cum = 1.0 / cum;
            for p in &mut probs[..n] {
                *p *= inv_cum;
            }
        }
    }

    if let Some(d) = draft_tok {
        if ids[0] == d {
            return d;
        }
        let pos_d = ids[..n].iter().position(|&id| id == d);
        let p_d = pos_d.map_or(0.0, |idx| probs[idx]);
        if next_u01() < p_d {
            return d;
        }
        let rem = 1.0 - p_d;
        if rem <= 1e-7 {
            return d;
        }
        let target = next_u01() * rem;
        let mut cdf = 0.0f32;
        let mut fallback = ids[0];
        for i in 0..n {
            if Some(i) == pos_d {
                continue;
            }
            fallback = ids[i];
            cdf += probs[i];
            if cdf >= target {
                return ids[i];
            }
        }
        return fallback;
    }

    let r = next_u01();
    let mut cdf = 0.0f32;
    for i in 0..n {
        cdf += probs[i];
        if cdf >= r {
            return ids[i];
        }
    }
    ids[0]
}

fn verify_or_sample_from_logits(
    logits: &mut [f32],
    draft_tok: Option<u32>,
    params: &SamplingParams,
    grammar: Option<&mut CompiledGrammar>,
    vocab: &VocabBytes,
) -> u32 {
    if grammar.is_some() || params.temperature <= 0.0 || draft_tok.is_none() {
        return sample_from_logits(logits, params, grammar, vocab);
    }
    let d = draft_tok.unwrap();
    let k = if params.top_k == 0 {
        logits.len().min(256)
    } else {
        params.top_k.min(logits.len())
    };
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    let mut min_top = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v <= min_top || !v.is_finite() {
            continue;
        }
        let pos = top.partition_point(|&(_, tv)| tv > v);
        top.insert(pos, (i as u32, v));
        if top.len() > k {
            top.pop();
        }
        if top.len() == k {
            min_top = top[k - 1].1;
        }
    }
    if top.is_empty() {
        return vocab.eos_id;
    }
    if top.len() == 1 {
        return top[0].0;
    }
    let max_v = top[0].1;
    let inv_t = 1.0 / params.temperature;
    let mut probs: Vec<(u32, f32)> = top
        .into_iter()
        .map(|(i, v)| (i, ((v - max_v) * inv_t).exp()))
        .collect();
    let min_p = params.min_p.clamp(0.0, 1.0);
    if min_p > 0.0 && probs.len() > 1 {
        let mut keep = 1usize;
        while keep < probs.len() && probs[keep].1 >= min_p {
            keep += 1;
        }
        probs.truncate(keep);
    }
    let sum_p: f32 = probs.iter().map(|&(_, p)| p).sum();
    if sum_p <= 0.0 {
        return probs[0].0;
    }
    for (_, p) in &mut probs {
        *p /= sum_p;
    }
    let top_p = params.top_p.clamp(0.05, 1.0);
    if top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for (i, &(_, p)) in probs.iter().enumerate() {
            cum += p;
            keep = i + 1;
            if cum >= top_p {
                break;
            }
        }
        probs.truncate(keep.max(1));
        if cum > 0.0 {
            let inv_cum = 1.0 / cum;
            for (_, p) in &mut probs {
                *p *= inv_cum;
            }
        }
    }
    if probs[0].0 == d {
        return d;
    }
    let pos_d = probs.iter().position(|&(id, _)| id == d);
    let p_d = pos_d.map_or(0.0, |idx| probs[idx].1);
    if next_u01() < p_d {
        return d;
    }
    let rem = 1.0 - p_d;
    if rem <= 1e-7 {
        return d;
    }
    let target = next_u01() * rem;
    let mut cdf = 0.0f32;
    let mut fallback = probs[0].0;
    for (i, &(id, p)) in probs.iter().enumerate() {
        if Some(i) == pos_d {
            continue;
        }
        fallback = id;
        cdf += p;
        if cdf >= target {
            return id;
        }
    }
    fallback
}

fn sample_from_logits(
    logits: &mut [f32],
    params: &SamplingParams,
    grammar: Option<&mut CompiledGrammar>,
    vocab: &VocabBytes,
) -> u32 {
    if let Some(g) = grammar {
        g.apply_logit_mask(vocab, logits);
    }
    if params.temperature <= 0.0 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as u32;
    }

    let k = if params.top_k == 0 {
        logits.len().min(256)
    } else {
        params.top_k.min(logits.len())
    };
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
    let mut min_top = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v <= min_top || !v.is_finite() {
            continue;
        }
        let pos = top.partition_point(|&(_, tv)| tv > v);
        top.insert(pos, (i, v));
        if top.len() > k {
            top.pop();
        }
        if top.len() == k {
            min_top = top[k - 1].1;
        }
    }
    if top.is_empty() {
        return vocab.eos_id;
    }
    let max_v = top[0].1;
    let inv_t = 1.0 / params.temperature;
    let mut probs: Vec<(usize, f32)> = top
        .into_iter()
        .map(|(i, v)| (i, ((v - max_v) * inv_t).exp()))
        .collect();
    let min_p = params.min_p.clamp(0.0, 1.0);
    if min_p > 0.0 && probs.len() > 1 {
        let mut keep = 1usize;
        while keep < probs.len() && probs[keep].1 >= min_p {
            keep += 1;
        }
        probs.truncate(keep);
    }
    let sum_p: f32 = probs.iter().map(|&(_, p)| p).sum();
    if sum_p <= 0.0 {
        return probs[0].0 as u32;
    }
    for (_, p) in &mut probs {
        *p /= sum_p;
    }
    let r = next_u01() * params.top_p.clamp(0.05, 1.0);
    let mut cdf = 0.0f32;
    for (idx, p) in &probs {
        cdf += *p;
        if cdf >= r {
            return *idx as u32;
        }
    }
    probs[0].0 as u32
}

trait CopySliceHostExt {
    fn copy_slice_from_host_slice(
        &mut self,
        offset_elems: usize,
        src: &[i32],
        stream: &HipStream,
    ) -> Result<(), HipError>;
}

impl CopySliceHostExt for DeviceBuffer<i32> {
    fn copy_slice_from_host_slice(
        &mut self,
        offset_elems: usize,
        src: &[i32],
        stream: &HipStream,
    ) -> Result<(), HipError> {
        self.copy_chunk_from_host(offset_elems, src, stream)
    }
}
