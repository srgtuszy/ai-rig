use crate::common::{
    GpuTensor, HybridTensor, ModelError, QsaIndexerWeights, ReapLayerProfile, ScreenedLmHead,
    build_think_token_mask, run_hc_mix_opt, run_hc_mix_opt_host_cur, run_shared_expert,
};
use crate::lora::GpuLoraRegistry;
use crate::mtp::{MtpDraftEngine, MtpKvWorkBufs, assert_valid_kv_meta, reserve_meta_offset};
use crate::spec_verify::{NgramCopyDrafter, TopKDist, verify_chain_traversal};
use crate::vision::{
    EncodedImageEmbeddings, PromptMediaSpan, StreamedVisionEncoder, VisionScratchPools,
    overwrite_chunk_media_spans,
};
use airig_cpu::{
    ExpertRankEntry, PinnedPool, PleGatherer, compute_ple_indices,
    load_expert_rank_table, load_expert_rank_table_header, moe_ffn_cpu_missed_ext,
    pin_host_dispatch_thread, prewarm_cpu_moe_scratch, save_expert_rank_table,
    unpin_host_dispatch_thread,
};
use airig_gguf::{
    BpeTokenizer, GgufModelSet, MmprojHyperParams, QuantType, Qwen4ExpHyperParams, TensorRef,
    discover_mmproj_for_shards, discover_model_shards, discover_mtp_path, resolve_data_home,
};
use airig_grammar::{CompiledGrammar, VocabBytes};
use airig_hip::{
    DeviceBuffer, HipContext, HipError, HipEvent, HipKernels, HipStream, PinnedHostBuffer,
};
use airig_scheduler::{MediaSpanMeta, SwarmStatePool, compute_qwen_mrope_positions};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub model_shards: Vec<PathBuf>,
    pub mtp_path: Option<PathBuf>,
    pub mmproj_path: Option<PathBuf>,
    pub engram_path: Option<PathBuf>,
    pub expert_rank_path: Option<PathBuf>,
    pub adapter_path: Option<PathBuf>,
    pub device_id: i32,
    pub kv_pages: usize,
    pub page_size: usize,
    pub recr_slots: usize,
    pub max_chunk_tokens: usize,
    pub vram_safety_margin_mb: usize,
    pub max_gpu_moe_layers: Option<usize>,
    pub enable_mtp: bool,
    pub enable_vision: bool,
    pub spec_k: usize,
    pub spec_min_p: f32,
    pub enable_qsa: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        let model_shards = discover_model_shards();
        let mtp_path = discover_mtp_path();
        let rank = resolve_default_rank_path();
        Self {
            model_shards,
            mtp_path,
            mmproj_path: std::env::var("AIRIG_MMPROJ_PATH")
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .map(PathBuf::from),
            engram_path: std::env::var("AIRIG_ENGRAM_PATH")
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .map(PathBuf::from),
            expert_rank_path: rank,
            adapter_path: None,
            device_id: 0,
            kv_pages: 8192, // 131,072 paged FP8 tokens (131K context) across 12 attn + 1 MTP layer
            page_size: 16,
            recr_slots: 5,  // leader + 4 concurrent CoW workers
            max_chunk_tokens: 2048,
            vram_safety_margin_mb: 680,
            max_gpu_moe_layers: None,
            enable_mtp: true,
            enable_vision: std::env::var("AIRIG_DISABLE_VISION").ok().as_deref() != Some("1"),
            spec_k: std::env::var("AIRIG_SPEC_K")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(4)
                .min(7),
            spec_min_p: 0.45,
            enable_qsa: true,
        }
    }
}

fn resolve_default_rank_path() -> Option<PathBuf> {
    if let Ok(raw) = std::env::var("AIRIG_EXPERT_RANK_PATH") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.exists() {
                return Some(p);
            }
        }
    }
    let candidates = [
        PathBuf::from("config/expert_rank_qwen4exp.bin"),
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("config/expert_rank_qwen4exp.bin"),
        resolve_data_home().join("config/expert_rank_qwen4exp.bin"),
    ];
    candidates.into_iter().find(|p| p.exists())
}

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub penalty_tokens: Vec<(u32, u32)>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_tokens: 64,
            temperature: 0.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            penalty_tokens: Vec::new(),
        }
    }
}

impl SamplingParams {
    #[inline]
    pub fn has_penalties(&self) -> bool {
        !self.penalty_tokens.is_empty()
            && ((self.repetition_penalty > 0.0 && (self.repetition_penalty - 1.0).abs() > 1e-6)
                || self.presence_penalty.abs() > 1e-6
                || self.frequency_penalty.abs() > 1e-6)
    }
}

#[derive(Debug, Clone)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub decode_tok_s: f64,
    pub total_ms: f64,
    pub drafts_proposed: usize,
    pub drafts_accepted: usize,
    pub draft_accept_rate: f64,
    pub moe_lookups: u64,
    pub moe_hits: u64,
    pub moe_hit_rate: f64,
}

#[derive(Debug, Clone)]
pub struct EngineStats {
    pub device_name: String,
    pub total_vram_mb: usize,
    pub free_vram_mb: usize,
    pub dense_vram_mb: usize,
    pub mtp_vram_mb: usize,
    pub moe_gpu_layers: usize,
    pub moe_total_layers: usize,
    pub moe_gpu_experts: usize,
    pub moe_total_experts: usize,
    pub moe_vram_mb: usize,
    pub kv_state_vram_mb: usize,
    pub mtp_enabled: bool,
    pub qsa_enabled: bool,
    pub moe_lookups: u64,
    pub moe_hits: u64,
    pub moe_hit_rate: f64,
    pub drafts_proposed: u64,
    pub drafts_accepted: u64,
    pub draft_accept_rate: f64,
    pub vision_enabled: bool,
    pub mmproj_name: Option<String>,
    pub vision_cache_hits: u64,
    pub vision_cache_misses: u64,
}

pub struct SwarmStepItem<'a> {
    pub session_id: String,
    pub anchor_tok: u32,
    pub max_new_tokens: usize,
    pub spec_k: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub penalty_tokens: &'a [(u32, u32)],
    pub grammar: Option<&'a mut CompiledGrammar>,
}

impl<'a> SwarmStepItem<'a> {
    #[inline]
    pub fn has_penalties(&self) -> bool {
        !self.penalty_tokens.is_empty()
            && ((self.repetition_penalty > 0.0 && (self.repetition_penalty - 1.0).abs() > 1e-6)
                || self.presence_penalty.abs() > 1e-6
                || self.frequency_penalty.abs() > 1e-6)
    }
}

#[derive(Debug, Clone)]
pub struct SwarmStepOutput {
    /// Accepted drafted tokens (`0..=spec_k`) PLUS the verified bonus token (unless ended early on accepted EOS/finished grammar).
    pub emitted_tokens: Vec<u32>,
    /// Token that should be fed as `anchor_tok` in the next step if `!finished`.
    pub next_anchor_tok: u32,
    pub drafts_proposed: usize,
    pub drafts_accepted: usize,
    pub finished: bool,
}

pub struct BatchPrefillReq<'a> {
    pub session_id: &'a str,
    pub prompt_tokens: &'a [u32],
    pub reset_session: bool,
    pub params: &'a SamplingParams,
    pub grammar: Option<&'a mut CompiledGrammar>,
}

struct MultiSeqTrunkItem<'a> {
    session_id: &'a str,
    tokens: &'a [u32],
    snap_off: Option<usize>,
}

enum SsmAlphaBeta {
    Concat(GpuTensor),
    Separate { alpha: GpuTensor, beta: GpuTensor },
}

enum KvProjWeights {
    Concat(GpuTensor),
    Separate { k: GpuTensor, v: GpuTensor },
}

enum LayerAttnWeights {
    Recurrent {
        recr_idx: usize,
        qkv: GpuTensor,
        gate: GpuTensor,
        ssm_conv1d: GpuTensor,
        ssm_dt: GpuTensor,
        ssm_a: GpuTensor,
        ssm_ab: SsmAlphaBeta,
        ssm_norm: GpuTensor,
        ssm_out: GpuTensor,
    },
    FullAttn {
        attn_idx: usize,
        q: GpuTensor,
        kv: KvProjWeights,
        q_norm: GpuTensor,
        k_norm: GpuTensor,
        qsa: Option<QsaIndexerWeights>,
        output: GpuTensor,
    },
}

struct PleLayerWeights {
    key: GpuTensor,
    value: GpuTensor,
    norm_key: GpuTensor,
    norm_query: GpuTensor,
    norm_conv: GpuTensor,
    conv1d: GpuTensor,
}

struct GpuMoeWeights {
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

impl GpuMoeWeights {
    /// Select `count` least-recently-used victim slots via 2-bit Clock sweep (`slot_stamp != cur_stamp`),
    /// skipping permanently pinned hot slots (`slot_ref == 255`).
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

struct CalibStats {
    counts: Vec<[u64; 512]>,
    weights: Vec<[f64; 512]>,
    think_weights: Vec<[f64; 512]>,
    think_mask: Vec<bool>,
}

#[derive(Clone, Copy)]
struct CpuMoeRef {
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

unsafe impl Send for CpuMoeRef {}
unsafe impl Sync for CpuMoeRef {}

impl CpuMoeRef {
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

struct LayerWeights {
    hc_attn_norm: GpuTensor,
    hc_attn_down: GpuTensor,
    hc_attn_up: GpuTensor,
    hc_attn_inject: GpuTensor,
    hc_ffn_norm: GpuTensor,
    hc_ffn_down: GpuTensor,
    hc_ffn_up: GpuTensor,
    hc_ffn_inject: GpuTensor,
    ple: Option<PleLayerWeights>,
    attn: LayerAttnWeights,
    ffn_gate_inp: GpuTensor,
    ffn_gate_inp_shexp: GpuTensor,
    ffn_gate_shexp: GpuTensor,
    ffn_up_shexp: GpuTensor,
    ffn_down_shexp: GpuTensor,
    gpu_moe: Option<GpuMoeWeights>,
    cpu_moe: CpuMoeRef,
}

struct SpecSnapBuffers {
    max_snaps: usize,
    gdn_slot_stride: usize,
    conv_slot_stride: usize,
    ple_slot_stride: usize,
    qsa_tail_slot_stride: usize,
    gdn_snaps: DeviceBuffer<f32>,
    conv_snaps: DeviceBuffer<f32>,
    ple_snaps: DeviceBuffer<f32>,
    qsa_tail_snaps: DeviceBuffer<f32>,
}

impl SpecSnapBuffers {
    fn alloc(
        max_snaps: usize,
        n_recr_layers: usize,
        gdn_elems_per_layer: usize,
        conv_elems_per_layer: usize,
        ple_elems: usize,
        n_attn_layers: usize,
        any_qsa: bool,
    ) -> Result<Self, HipError> {
        let gdn_slot_stride = n_recr_layers * gdn_elems_per_layer;
        let conv_slot_stride = n_recr_layers * conv_elems_per_layer;
        let ple_slot_stride = ple_elems.max(16);
        let qsa_tail_slot_stride = if any_qsa {
            (n_attn_layers * 3 * 128).max(16)
        } else {
            0
        };
        Ok(Self {
            max_snaps,
            gdn_slot_stride,
            conv_slot_stride,
            ple_slot_stride,
            qsa_tail_slot_stride,
            gdn_snaps: DeviceBuffer::alloc(max_snaps * gdn_slot_stride)?,
            conv_snaps: DeviceBuffer::alloc(max_snaps * conv_slot_stride)?,
            ple_snaps: DeviceBuffer::alloc(max_snaps * ple_slot_stride)?,
            qsa_tail_snaps: DeviceBuffer::alloc_or_empty(max_snaps * qsa_tail_slot_stride)?,
        })
    }

    fn byte_len(&self) -> usize {
        self.gdn_snaps.byte_len()
            + self.conv_snaps.byte_len()
            + self.ple_snaps.byte_len()
            + self.qsa_tail_snaps.byte_len()
    }
}

const CPU_MOE_MAX_T: usize = 64;
const COLD_MOE_SLOTS: usize = 16;

struct ColdMoeGpu {
    hdr_bytes: usize,
    slot_cap_bytes: usize,
    shexp_xn_off: usize,
    shexp_hcg_off: usize,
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

impl ColdMoeGpu {
    #[allow(clippy::too_many_arguments)]
    fn alloc(
        expert_count: usize,
        layer_exp_bytes: &[(usize, usize, usize, usize)],
        staging_bytes: usize,
        gdn_snaps_bytes: usize,
        conv_out_bytes: usize,
        attn_out_bytes: usize,
        xn_bytes: usize,
        hc_gate_bytes: usize,
        shexp_xn_off: usize,
        shexp_hcg_off: usize,
    ) -> Result<Self, HipError> {
        let mut max_sum_eb = 1usize;
        for &(_g_eb, _u_eb, _d_eb, sum_eb) in layer_exp_bytes {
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
        let can_alias = gdn_snaps_bytes >= 10 * slot_bytes
            && conv_out_bytes >= slot_bytes
            && attn_out_bytes >= slot_bytes
            && xn_bytes.saturating_sub(shexp_xn_off) >= 2 * slot_bytes
            && hc_gate_bytes.saturating_sub(shexp_hcg_off) >= 2 * slot_bytes;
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
            shexp_xn_off,
            shexp_hcg_off,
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

const QSA_QUERY_CHUNK: usize = 64;
const PENALTY_CAP_PER_ROW: usize = 1024;

struct ScratchBuffers {
    res_hc: DeviceBuffer<f32>,
    xn: DeviceBuffer<f32>,
    lo: DeviceBuffer<f32>,
    hc_gate: DeviceBuffer<f32>,
    cur: DeviceBuffer<f32>,
    inject: DeviceBuffer<f32>,
    qkv_or_qfull: DeviceBuffer<f32>,
    conv_out: DeviceBuffer<f32>,
    attn_out: DeviceBuffer<f32>,
    ple_emb: DeviceBuffer<f32>,
    qsa_kraw: DeviceBuffer<f32>,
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
    max_out_logits: usize,
    logits: DeviceBuffer<f32>,
    argmax_out: DeviceBuffer<i32>,
    d_topk_ids: DeviceBuffer<i32>,
    d_topk_vals: DeviceBuffer<f32>,
    d_pen_ids: DeviceBuffer<u32>,
    d_pen_cnts: DeviceBuffer<u32>,
    // Small pinned host staging buffers
    h_top_idx: PinnedHostBuffer<i32>,
    h_top_wts: PinnedHostBuffer<f32>,
    h_moe_xfer: PinnedHostBuffer<u32>,
    h_cur: PinnedHostBuffer<f32>,
    h_cpu_moe: [PinnedHostBuffer<f32>; 2],
    h_sparse_toks: [PinnedHostBuffer<i32>; 2],
    h_sparse_out: [PinnedHostBuffer<f32>; 2],
    h_ple: PinnedHostBuffer<f32>,
    h_meta: PinnedHostBuffer<i32>,
    meta_cursor: usize,
    h_logits: PinnedHostBuffer<f32>,
    h_argmax: PinnedHostBuffer<i32>,
    h_topk_ids: PinnedHostBuffer<i32>,
    h_topk_vals: PinnedHostBuffer<f32>,
    h_pen_ids: PinnedHostBuffer<u32>,
    h_pen_cnts: PinnedHostBuffer<u32>,
}

impl ScratchBuffers {
    fn alloc(
        hp: &Qwen4ExpHyperParams,
        max_t: usize,
        max_pages_per_seq: usize,
        any_qsa: bool,
    ) -> Result<Self, HipError> {
        let hc_dim = hp.hc_count * hp.n_embd;
        let conv_ch = hp.ssm_n_group * hp.ssm_d_state * 2 + hp.ssm_d_inner;
        let q_full = hp.n_head * hp.key_length * 2;
        let moe_out_cols = hp
            .n_embd
            .max(2 * hp.ssm_dt_rank)
            .max(hp.n_head_kv * (hp.key_length + hp.value_length));
        let max_out_logits = 16usize;
        let cpu_t = max_t.min(CPU_MOE_MAX_T);
        let xfer_len = 1 + 2 * cpu_t * hp.expert_used_count;
        let meta_cap = 8 * max_t + 8 * max_pages_per_seq.max(64);
        let sparse_cap = max_t.max(128);
        let idx_dim = hp.indexer_head_size.max(128);
        let n_idx_h = hp.indexer_n_head.max(4);
        let qsa_score_stride = if any_qsa {
            (max_pages_per_seq * 4).max(512)
        } else {
            0
        };
        let qsa_max_sel = if any_qsa {
            (hp.indexer_top_k + 3).max(2051)
        } else {
            0
        };
        let qsa_q_cap = if any_qsa { QSA_QUERY_CHUNK } else { 0 };
        let pen_buf_len = max_out_logits * PENALTY_CAP_PER_ROW;
        Ok(Self {
            res_hc: DeviceBuffer::alloc(max_t * hc_dim)?,
            xn: DeviceBuffer::alloc(max_t * hc_dim.max(2 * hp.n_ff_shexp))?,
            lo: DeviceBuffer::alloc(max_t * hp.hc_low_rank)?,
            hc_gate: DeviceBuffer::alloc(max_t * hc_dim.max(hp.n_embd))?,
            cur: DeviceBuffer::alloc(max_t * hp.n_embd)?,
            inject: DeviceBuffer::alloc(max_t * hp.hc_count)?,
            qkv_or_qfull: DeviceBuffer::alloc(max_t * hc_dim.max(conv_ch).max(q_full))?,
            conv_out: DeviceBuffer::alloc(max_t * conv_ch.max(hp.n_head * hp.key_length))?,
            attn_out: DeviceBuffer::alloc(max_t * (hp.n_head * hp.value_length).max(hp.ssm_d_inner))?,
            ple_emb: DeviceBuffer::alloc(max_t * hp.n_embd)?,
            qsa_kraw: DeviceBuffer::alloc_or_empty(if any_qsa { max_t * idx_dim } else { 0 })?,
            qsa_iq: DeviceBuffer::alloc_or_empty(qsa_q_cap * n_idx_h * idx_dim)?,
            qsa_score_stride,
            qsa_scores: DeviceBuffer::alloc_or_empty(qsa_q_cap * qsa_score_stride)?,
            qsa_max_sel,
            qsa_sel_idx: DeviceBuffer::alloc_or_empty(qsa_q_cap * qsa_max_sel)?,
            qsa_sel_cnt: DeviceBuffer::alloc_or_empty(qsa_q_cap)?,
            router_logits: DeviceBuffer::alloc(max_t * hp.expert_count)?,
            top_idx: DeviceBuffer::alloc(max_t * hp.expert_used_count)?,
            top_wts: DeviceBuffer::alloc(max_t * hp.expert_used_count)?,
            act_slots: DeviceBuffer::alloc(hp.expert_count)?,
            bkt_offs: DeviceBuffer::alloc(hp.expert_count + 1)?,
            bkt_assigns: DeviceBuffer::alloc(max_t * hp.expert_used_count)?,
            d_n_act: DeviceBuffer::alloc(1)?,
            d_miss: DeviceBuffer::alloc(1)?,
            moe_out_tmp: DeviceBuffer::alloc(64.max(max_out_logits) * hp.expert_used_count * hp.n_embd)?,
            moe_out: DeviceBuffer::alloc(max_t * moe_out_cols)?,
            shexp_gate: DeviceBuffer::alloc(max_t)?,
            d_meta: DeviceBuffer::alloc(meta_cap)?,
            max_out_logits,
            logits: DeviceBuffer::alloc(max_out_logits * hp.vocab_size)?,
            argmax_out: DeviceBuffer::alloc(max_out_logits)?,
            d_topk_ids: DeviceBuffer::alloc(max_out_logits * airig_hip::ops::TOPK_LOGITS_MAX_K)?,
            d_topk_vals: DeviceBuffer::alloc(max_out_logits * airig_hip::ops::TOPK_LOGITS_MAX_K)?,
            d_pen_ids: DeviceBuffer::alloc(pen_buf_len)?,
            d_pen_cnts: DeviceBuffer::alloc(pen_buf_len)?,
            h_top_idx: PinnedHostBuffer::alloc(max_t * hp.expert_used_count)?,
            h_top_wts: PinnedHostBuffer::alloc(max_t * hp.expert_used_count)?,
            h_moe_xfer: PinnedHostBuffer::alloc(xfer_len)?,
            h_cur: PinnedHostBuffer::alloc(max_t * hp.n_embd)?,
            h_cpu_moe: [
                PinnedHostBuffer::alloc(cpu_t * hp.n_embd)?,
                PinnedHostBuffer::alloc(cpu_t * hp.n_embd)?,
            ],
            h_sparse_toks: [PinnedHostBuffer::alloc(sparse_cap)?, PinnedHostBuffer::alloc(sparse_cap)?],
            h_sparse_out: [
                PinnedHostBuffer::alloc(sparse_cap * hp.n_embd)?,
                PinnedHostBuffer::alloc(sparse_cap * hp.n_embd)?,
            ],
            h_ple: PinnedHostBuffer::alloc(max_t * hp.n_embd)?,
            h_meta: PinnedHostBuffer::alloc(meta_cap)?,
            meta_cursor: 0,
            h_logits: PinnedHostBuffer::alloc(max_out_logits * hp.vocab_size)?,
            h_argmax: PinnedHostBuffer::alloc(max_out_logits)?,
            h_topk_ids: PinnedHostBuffer::alloc(max_out_logits * airig_hip::ops::TOPK_LOGITS_MAX_K)?,
            h_topk_vals: PinnedHostBuffer::alloc(max_out_logits * airig_hip::ops::TOPK_LOGITS_MAX_K)?,
            h_pen_ids: PinnedHostBuffer::alloc(pen_buf_len)?,
            h_pen_cnts: PinnedHostBuffer::alloc(pen_buf_len)?,
        })
    }
}

fn upload_selected_experts(
    tref: &TensorRef<'_>,
    selected_exps: &[usize],
    exp_bytes: usize,
    staging: &mut PinnedHostBuffer<u8>,
    stream: &HipStream,
) -> Result<GpuTensor, ModelError> {
    let k_res = selected_exps.len();
    let total = k_res * exp_bytes;
    let mut buf = DeviceBuffer::<u8>::alloc(total)?;
    let cap_exps = (staging.as_slice().len() / exp_bytes).max(1);
    let file = tref.shard.file();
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
        done += batch;
    }
    Ok(GpuTensor {
        buf,
        qt: tref.desc.quant,
        ne0: tref.desc.ne0(),
        ne1: tref.desc.ne1(),
    })
}

pub struct Qwen4ExpEngine {
    // Hold GGUF mmaps alive for the full lifetime of `CpuMoeRef` raw slices!
    _gguf: GgufModelSet,
    pub hp: Qwen4ExpHyperParams,
    pub tokenizer: BpeTokenizer,
    pub vocab_bytes: VocabBytes,
    pub cpu_pool: Arc<PinnedPool>,
    pub ple: PleGatherer,
    pub hip: Arc<HipContext>,
    pub stream: HipStream,
    d2h_ev: HipEvent,
    pub kernels: HipKernels,
    pub state_pool: SwarmStatePool,
    tok_embd: HybridTensor,
    output: HybridTensor,
    screened_head: Option<ScreenedLmHead>,
    output_hc_norm: GpuTensor,
    output_hc_down: GpuTensor,
    output_hc_up: GpuTensor,
    layers: Vec<LayerWeights>,
    scratch: ScratchBuffers,
    spec_snaps: SpecSnapBuffers,
    cold_moe: ColdMoeGpu,
    staging: PinnedHostBuffer<u8>,
    mtp: Option<MtpDraftEngine>,
    vision: Option<StreamedVisionEncoder>,
    active_prefill_spans: Vec<(usize, Arc<EncodedImageEmbeddings>)>,
    max_chunk_tokens: usize,
    spec_k_default: usize,
    spec_min_p: f32,
    #[allow(dead_code)]
    enable_qsa: bool,
    all_cpu_e2s: Vec<i32>,
    calib_stats: Option<Box<CalibStats>>,
    pub lora: GpuLoraRegistry,
    host_pinned: bool,
    scratch_prewarmed: bool,
    session_gen_toks: std::collections::HashMap<String, usize>,
    session_ngrams: std::collections::HashMap<String, NgramCopyDrafter>,
    allow_decode_promo: bool,
    stats: EngineStats,
}

impl Qwen4ExpEngine {
    pub fn load(cfg: EngineConfig) -> Result<Self, ModelError> {
        let gguf = GgufModelSet::open(&cfg.model_shards)?;
        let hp = Qwen4ExpHyperParams::from_gguf(&gguf)?;
        let tokenizer = BpeTokenizer::from_gguf(&gguf)?;
        let vocab_bytes = VocabBytes::from_tokenizer(&tokenizer);
        let cpu_pool = Arc::new(PinnedPool::default_ryzen7700());
        let ple = PleGatherer::from_gguf(&gguf, &hp)?;

        let hip = HipContext::init(cfg.device_id)?;
        let stream = HipStream::new_non_blocking()?;
        let d2h_ev = HipEvent::new_disable_timing()?;
        let kernels = HipKernels::load(hip.clone())?;
        let dev_info = hip.info()?;
        let mut staging = PinnedHostBuffer::<u8>::alloc(448 * 1024 * 1024)?;

        // 1. Load `tok_embd` & `output` in host-pinned UVA initially and pack compact 2-bit RDNA4 `ScreenedLmHead` (`~161 MiB`)
        //    in GDDR6 VRAM so maximum VRAM goes to permanent GPU MoE experts; promote `output` & `tok_embd` to VRAM post-MoE
        //    whenever 100% of routed experts fit on GPU.
        let mut tok_embd = HybridTensor::load_host_pinned(&gguf.req_tensor("token_embd.weight")?)?;
        let mut output = HybridTensor::load_host_pinned(&gguf.req_tensor("output.weight")?)?;
        let screened_head = ScreenedLmHead::build(&kernels, &stream, &output)?;
        let output_hc_norm = GpuTensor::upload_staged(&gguf.req_tensor("output_hc_norm.weight")?, &mut staging, &stream)?;
        let output_hc_down = GpuTensor::upload_staged(&gguf.req_tensor("output_hc_down.weight")?, &mut staging, &stream)?;
        let output_hc_up = GpuTensor::upload_staged(&gguf.req_tensor("output_hc_up.weight")?, &mut staging, &stream)?;

        let mut dense_bytes = tok_embd.vram_byte_len()
            + output.vram_byte_len()
            + output_hc_norm.buf.byte_len()
            + output_hc_down.buf.byte_len()
            + output_hc_up.buf.byte_len()
            + screened_head.as_ref().map_or(0, |s| s.vram_byte_len());

        let qsa_supported = cfg.enable_qsa
            && hp.indexer_n_head > 0
            && hp.indexer_head_size == 128
            && hp.indexer_top_k >= 4
            && cfg.page_size == 16;
        let has_qsa_tensors = |layer_il: usize| -> bool {
            qsa_supported
                && hp.compress_ratio(layer_il) == 4
                && gguf.tensor(&format!("blk.{layer_il}.indexer.q_proj.weight")).is_some()
                && gguf.tensor(&format!("blk.{layer_il}.indexer.k_proj.weight")).is_some()
                && gguf.tensor(&format!("blk.{layer_il}.indexer.q_norm.weight")).is_some()
                && gguf.tensor(&format!("blk.{layer_il}.indexer.k_norm.weight")).is_some()
        };

        let mut n_recr_layers = 0usize;
        let mut n_attn_layers = 0usize;
        let mut attn_has_qsa = Vec::new();
        for il in 0..hp.block_count {
            if hp.is_recurrent(il) {
                n_recr_layers += 1;
            } else {
                n_attn_layers += 1;
                attn_has_qsa.push(has_qsa_tensors(il));
            }
        }
        let mtp_il_probe = hp.block_count;
        let mtp_has_qsa = cfg.enable_mtp
            && hp.nextn_predict_layers > 0
            && gguf
                .tensor(&format!("blk.{mtp_il_probe}.nextn.eh_proj.weight"))
                .is_some()
            && has_qsa_tensors(mtp_il_probe);

        let conv_ch = hp.ssm_n_group * hp.ssm_d_state * 2 + hp.ssm_d_inner;
        let gdn_elems = hp.ssm_dt_rank * hp.ssm_d_state * hp.ssm_d_state;
        let conv_elems = hp.ssm_conv_kernel.saturating_sub(1) * conv_ch;
        let ple_elems = hp.ple_conv_kernel.saturating_sub(1) * hp.ple_ngram_size * hp.hc_count * hp.n_embd;

        let state_pool = SwarmStatePool::alloc_with_qsa(
            cfg.kv_pages,
            cfg.page_size,
            n_attn_layers,
            hp.n_head_kv,
            hp.key_length,
            n_recr_layers,
            gdn_elems,
            conv_elems,
            ple_elems,
            cfg.recr_slots,
            4,
            hp.indexer_head_size,
            &attn_has_qsa,
            mtp_has_qsa,
        )?;
        let scratch = ScratchBuffers::alloc(&hp, cfg.max_chunk_tokens, cfg.kv_pages, state_pool.any_qsa)?;
        // For all-VRAM Qwen4-35B-A3B (`<= 40` layers, `<= 256` experts), unlock adaptive `spec_k` up to 6
        // (or explicit `AIRIG_SPEC_K` up to 7); keep larger offloaded models (`Qwen3.8`) at `cfg.spec_k`
        // so extra GDN snapshots don't displace GPU MoE slots.
        let eff_spec_k_default = if std::env::var("AIRIG_SPEC_K").is_ok() {
            cfg.spec_k.min(7)
        } else if cfg.spec_k == 4 && hp.block_count <= 40 && hp.expert_count <= 256 {
            6
        } else {
            cfg.spec_k.min(7)
        };
        let default_all_vram_qwen4 = hp.block_count <= 40 && hp.expert_count <= 256;
        let max_snaps = if let Some(explicit) = std::env::var("AIRIG_MAX_SNAPS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
        {
            explicit.clamp(eff_spec_k_default.max(4), 15)
        } else if default_all_vram_qwen4 {
            eff_spec_k_default.max(11)
        } else {
            eff_spec_k_default.clamp(4, 7)
        };
        let spec_snaps = SpecSnapBuffers::alloc(
            max_snaps,
            n_recr_layers,
            gdn_elems,
            conv_elems,
            ple_elems,
            n_attn_layers,
            state_pool.any_qsa,
        )?;
        let kv_state_bytes = state_pool.total_vram_bytes() + spec_snaps.byte_len();

        let mut layers = Vec::with_capacity(hp.block_count);
        let mut cur_recr = 0usize;
        let mut cur_attn = 0usize;

        for il in 0..hp.block_count {
            let hc_attn_norm = GpuTensor::upload_staged(&gguf.req_tensor(&format!("blk.{il}.hc_attn_norm.weight"))?, &mut staging, &stream)?;
            let (hc_attn_down, hc_attn_inject) =
                if let Some(di_ref) = gguf.tensor(&format!("blk.{il}.hc_attn_down_inject.weight")) {
                    GpuTensor::upload_split_rows_staged(&di_ref, hp.hc_low_rank, hp.hc_count, &mut staging, &stream)?
                } else {
                    (
                        GpuTensor::upload_staged(&gguf.req_tensor(&format!("blk.{il}.hc_attn_down.weight"))?, &mut staging, &stream)?,
                        GpuTensor::upload_staged(&gguf.req_tensor(&format!("blk.{il}.hc_attn_inject.weight"))?, &mut staging, &stream)?,
                    )
                };
            let hc_attn_up = GpuTensor::upload_staged(&gguf.req_tensor(&format!("blk.{il}.hc_attn_up.weight"))?, &mut staging, &stream)?;
            let hc_ffn_norm = GpuTensor::upload_staged(&gguf.req_tensor(&format!("blk.{il}.hc_ffn_norm.weight"))?, &mut staging, &stream)?;
            let (hc_ffn_down, hc_ffn_inject) =
                if let Some(di_ref) = gguf.tensor(&format!("blk.{il}.hc_ffn_down_inject.weight")) {
                    GpuTensor::upload_split_rows_staged(&di_ref, hp.hc_low_rank, hp.hc_count, &mut staging, &stream)?
                } else {
                    (
                        GpuTensor::upload_staged(&gguf.req_tensor(&format!("blk.{il}.hc_ffn_down.weight"))?, &mut staging, &stream)?,
                        GpuTensor::upload_staged(&gguf.req_tensor(&format!("blk.{il}.hc_ffn_inject.weight"))?, &mut staging, &stream)?,
                    )
                };
            let hc_ffn_up = GpuTensor::upload_staged(&gguf.req_tensor(&format!("blk.{il}.hc_ffn_up.weight"))?, &mut staging, &stream)?;

            dense_bytes += hc_attn_norm.buf.byte_len()
                + hc_attn_down.buf.byte_len()
                + hc_attn_up.buf.byte_len()
                + hc_attn_inject.buf.byte_len()
                + hc_ffn_norm.buf.byte_len()
                + hc_ffn_down.buf.byte_len()
                + hc_ffn_up.buf.byte_len()
                + hc_ffn_inject.buf.byte_len();

            let ple_w = if hp.is_ple_layer(il) {
                let pw = PleLayerWeights {
                    key: GpuTensor::upload_staged(&gguf.req_tensor(&format!("blk.{il}.ple_key.weight"))?, &mut staging, &stream)?,
                    value: GpuTensor::upload_staged(&gguf.req_tensor(&format!("blk.{il}.ple_value.weight"))?, &mut staging, &stream)?,
                    norm_key: GpuTensor::upload_staged(&gguf.req_tensor(&format!("blk.{il}.ple_norm_key.weight"))?, &mut staging, &stream)?,
                    norm_query: GpuTensor::upload_staged(&gguf.req_tensor(&format!("blk.{il}.ple_norm_query.weight"))?, &mut staging, &stream)?,
                    norm_conv: GpuTensor::upload_staged(&gguf.req_tensor(&format!("blk.{il}.ple_norm_conv.weight"))?, &mut staging, &stream)?,
                    conv1d: GpuTensor::upload_staged(&gguf.req_tensor(&format!("blk.{il}.ple_conv1d.weight"))?, &mut staging, &stream)?,
                };
                dense_bytes += pw.key.buf.byte_len()
                    + pw.value.buf.byte_len()
                    + pw.norm_key.buf.byte_len()
                    + pw.norm_query.buf.byte_len()
                    + pw.norm_conv.buf.byte_len()
                    + pw.conv1d.buf.byte_len();
                Some(pw)
            } else {
                None
            };

            let attn = if hp.is_recurrent(il) {
                let recr_idx = cur_recr;
                cur_recr += 1;
                let ssm_ab = if let Some(ba_ref) = gguf.tensor(&format!("blk.{il}.ssm_beta_alpha.weight")) {
                    SsmAlphaBeta::Concat(GpuTensor::upload_swapped_halves_staged(
                        &ba_ref,
                        hp.ssm_dt_rank,
                        &mut staging,
                        &stream,
                    )?)
                } else {
                    let a_ref = gguf.req_tensor(&format!("blk.{il}.ssm_alpha.weight"))?;
                    let b_ref = gguf.req_tensor(&format!("blk.{il}.ssm_beta.weight"))?;
                    if a_ref.desc.quant == b_ref.desc.quant && a_ref.desc.ne0() == b_ref.desc.ne0() {
                        SsmAlphaBeta::Concat(GpuTensor::upload_concat_staged(&a_ref, &b_ref, &mut staging, &stream)?)
                    } else {
                        SsmAlphaBeta::Separate {
                            alpha: GpuTensor::upload_staged(&a_ref, &mut staging, &stream)?,
                            beta: GpuTensor::upload_staged(&b_ref, &mut staging, &stream)?,
                        }
                    }
                };
                let (qkv, gate) = if let Some(qg_ref) = gguf.tensor(&format!("blk.{il}.attn_qkv_gate.weight")) {
                    GpuTensor::upload_split_rows_staged(&qg_ref, conv_ch, hp.ssm_d_inner, &mut staging, &stream)?
                } else {
                    (
                        GpuTensor::upload_staged(&gguf.req_tensor(&format!("blk.{il}.attn_qkv.weight"))?, &mut staging, &stream)?,
                        GpuTensor::upload_staged(&gguf.req_tensor(&format!("blk.{il}.attn_gate.weight"))?, &mut staging, &stream)?,
                    )
                };
                let a = LayerAttnWeights::Recurrent {
                    recr_idx,
                    qkv,
                    gate,
                    ssm_conv1d: GpuTensor::upload_staged(&gguf.req_tensor(&format!("blk.{il}.ssm_conv1d.weight"))?, &mut staging, &stream)?,
                    ssm_dt: GpuTensor::upload_staged(&gguf.req_tensor(&format!("blk.{il}.ssm_dt.bias"))?, &mut staging, &stream)?,
                    ssm_a: GpuTensor::upload_staged(&gguf.req_tensor(&format!("blk.{il}.ssm_a"))?, &mut staging, &stream)?,
                    ssm_ab,
                    ssm_norm: GpuTensor::upload_staged(&gguf.req_tensor(&format!("blk.{il}.ssm_norm.weight"))?, &mut staging, &stream)?,
                    ssm_out: GpuTensor::upload_staged(&gguf.req_tensor(&format!("blk.{il}.ssm_out.weight"))?, &mut staging, &stream)?,
                };
                if let LayerAttnWeights::Recurrent {
                    qkv, gate, ssm_conv1d, ssm_dt, ssm_a, ssm_ab, ssm_norm, ssm_out, ..
                } = &a {
                    let ab_bytes = match ssm_ab {
                        SsmAlphaBeta::Concat(t) => t.buf.byte_len(),
                        SsmAlphaBeta::Separate { alpha, beta } => alpha.buf.byte_len() + beta.buf.byte_len(),
                    };
                    dense_bytes += qkv.buf.byte_len() + gate.buf.byte_len() + ssm_conv1d.buf.byte_len()
                        + ssm_dt.buf.byte_len() + ssm_a.buf.byte_len() + ab_bytes
                        + ssm_norm.buf.byte_len() + ssm_out.buf.byte_len();
                }
                a
            } else {
                let attn_idx = cur_attn;
                cur_attn += 1;
                let q = GpuTensor::upload_staged(&gguf.req_tensor(&format!("blk.{il}.attn_q.weight"))?, &mut staging, &stream)?;
                let k_ref = gguf.req_tensor(&format!("blk.{il}.attn_k.weight"))?;
                let v_ref = gguf.req_tensor(&format!("blk.{il}.attn_v.weight"))?;
                let (kv, kv_bytes) = if k_ref.desc.quant == v_ref.desc.quant && k_ref.desc.ne0() == v_ref.desc.ne0() {
                    let t = GpuTensor::upload_concat_staged(&k_ref, &v_ref, &mut staging, &stream)?;
                    let b = t.buf.byte_len();
                    (KvProjWeights::Concat(t), b)
                } else {
                    let kt = GpuTensor::upload_staged(&k_ref, &mut staging, &stream)?;
                    let vt = GpuTensor::upload_staged(&v_ref, &mut staging, &stream)?;
                    let b = kt.buf.byte_len() + vt.buf.byte_len();
                    (KvProjWeights::Separate { k: kt, v: vt }, b)
                };
                let q_norm = GpuTensor::upload_staged(&gguf.req_tensor(&format!("blk.{il}.attn_q_norm.weight"))?, &mut staging, &stream)?;
                let k_norm = GpuTensor::upload_staged(&gguf.req_tensor(&format!("blk.{il}.attn_k_norm.weight"))?, &mut staging, &stream)?;
                let output_w = GpuTensor::upload_staged(&gguf.req_tensor(&format!("blk.{il}.attn_output.weight"))?, &mut staging, &stream)?;
                let qsa = if attn_has_qsa.get(attn_idx).copied().unwrap_or(false) {
                    let qw = QsaIndexerWeights {
                        q_proj: GpuTensor::upload_staged(
                            &gguf.req_tensor(&format!("blk.{il}.indexer.q_proj.weight"))?,
                            &mut staging,
                            &stream,
                        )?,
                        k_proj: GpuTensor::upload_staged(
                            &gguf.req_tensor(&format!("blk.{il}.indexer.k_proj.weight"))?,
                            &mut staging,
                            &stream,
                        )?,
                        q_norm: GpuTensor::upload_staged(
                            &gguf.req_tensor(&format!("blk.{il}.indexer.q_norm.weight"))?,
                            &mut staging,
                            &stream,
                        )?,
                        k_norm: GpuTensor::upload_staged(
                            &gguf.req_tensor(&format!("blk.{il}.indexer.k_norm.weight"))?,
                            &mut staging,
                            &stream,
                        )?,
                    };
                    dense_bytes += qw.byte_len();
                    Some(qw)
                } else {
                    for idx_suf in ["q_proj", "k_proj", "q_norm", "k_norm"] {
                        if let Some(t) = gguf.tensor(&format!("blk.{il}.indexer.{idx_suf}.weight")) {
                            t.advise_dontneed();
                        }
                    }
                    None
                };
                dense_bytes += q.buf.byte_len() + kv_bytes
                    + q_norm.buf.byte_len() + k_norm.buf.byte_len() + output_w.buf.byte_len();
                LayerAttnWeights::FullAttn {
                    attn_idx,
                    q,
                    kv,
                    q_norm,
                    k_norm,
                    qsa,
                    output: output_w,
                }
            };

            let ffn_gate_inp = GpuTensor::upload_staged(&gguf.req_tensor(&format!("blk.{il}.ffn_gate_inp.weight"))?, &mut staging, &stream)?;
            let ffn_gate_inp_shexp = GpuTensor::upload_staged(&gguf.req_tensor(&format!("blk.{il}.ffn_gate_inp_shexp.weight"))?, &mut staging, &stream)?;
            let ffn_gate_shexp = GpuTensor::upload_staged(&gguf.req_tensor(&format!("blk.{il}.ffn_gate_shexp.weight"))?, &mut staging, &stream)?;
            let ffn_up_shexp = GpuTensor::upload_staged(&gguf.req_tensor(&format!("blk.{il}.ffn_up_shexp.weight"))?, &mut staging, &stream)?;
            let ffn_down_shexp = GpuTensor::upload_staged(&gguf.req_tensor(&format!("blk.{il}.ffn_down_shexp.weight"))?, &mut staging, &stream)?;
            dense_bytes += ffn_gate_inp.buf.byte_len()
                + ffn_gate_inp_shexp.buf.byte_len()
                + ffn_gate_shexp.buf.byte_len()
                + ffn_up_shexp.buf.byte_len()
                + ffn_down_shexp.buf.byte_len();

            let g_ref = gguf.req_tensor(&format!("blk.{il}.ffn_gate_exps.weight"))?;
            let u_ref = gguf.req_tensor(&format!("blk.{il}.ffn_up_exps.weight"))?;
            let d_ref = gguf.req_tensor(&format!("blk.{il}.ffn_down_exps.weight"))?;
            let cpu_moe = CpuMoeRef::from_trefs(&g_ref, &u_ref, &d_ref);

            layers.push(LayerWeights {
                hc_attn_norm,
                hc_attn_down,
                hc_attn_up,
                hc_attn_inject,
                hc_ffn_norm,
                hc_ffn_down,
                hc_ffn_up,
                hc_ffn_inject,
                ple: ple_w,
                attn,
                ffn_gate_inp,
                ffn_gate_inp_shexp,
                ffn_gate_shexp,
                ffn_up_shexp,
                ffn_down_shexp,
                gpu_moe: None,
                cpu_moe,
            });
        }
        stream.synchronize()?;

        // 2. Load 100%-GPU embedded `blk.{block_count}` MTP (or external `mtp-*.gguf`) BEFORE MoE hot-cache packing!
        let mtp = if cfg.enable_mtp {
            let mtp_il = hp.block_count;
            if hp.nextn_predict_layers > 0
                && gguf
                    .tensor(&format!("blk.{mtp_il}.nextn.eh_proj.weight"))
                    .is_some()
            {
                Some(MtpDraftEngine::load_embedded(
                    &gguf,
                    mtp_il,
                    &hp,
                    &mut staging,
                    &stream,
                    cfg.kv_pages,
                    cfg.enable_qsa,
                )?)
            } else if let Some(ref mtp_p) = cfg.mtp_path
                && mtp_p.exists()
            {
                let mtp_probe = GgufModelSet::open(&[mtp_p.as_path()])?;
                let compat = mtp_probe
                    .tensor(&format!("blk.{mtp_il}.nextn.eh_proj.weight"))
                    .is_some_and(|t| t.desc.ne1() == hp.n_embd)
                    || mtp_probe
                        .tensor("mtp.pre_fc_norm_embedding.weight")
                        .is_some_and(|t| t.desc.ne0() == hp.n_embd);
                drop(mtp_probe);
                if compat {
                    Some(MtpDraftEngine::load(
                        mtp_p,
                        &hp,
                        &mut staging,
                        &stream,
                        cfg.kv_pages,
                        cfg.enable_qsa,
                    )?)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        let mtp_vram_bytes = mtp.as_ref().map_or(0, |m| m.total_vram_bytes);
        stream.synchronize()?;

        // 3. Allocate bounded ColdMoeGpu buffer (`<= 63 MiB`), then pack hottest `(layer, expert)` slots across ALL 48 layers.
        let mut layer_exp_bytes = Vec::with_capacity(hp.block_count);
        for il in 0..hp.block_count {
            let g_eb = hp.n_ff_exp * layers[il].cpu_moe.qt_gate.row_bytes(hp.n_embd);
            let u_eb = hp.n_ff_exp * layers[il].cpu_moe.qt_up.row_bytes(hp.n_embd);
            let d_eb = hp.n_embd * layers[il].cpu_moe.qt_down.row_bytes(hp.n_ff_exp);
            layer_exp_bytes.push((g_eb, u_eb, d_eb, g_eb + u_eb + d_eb));
        }
        let shexp_xn_off = (2 * cfg.max_chunk_tokens * hp.n_ff_shexp * 4).div_ceil(256) * 256;
        let shexp_hcg_off = (cfg.max_chunk_tokens * hp.n_embd * 4).div_ceil(256) * 256;
        let cold_moe = ColdMoeGpu::alloc(
            hp.expert_count,
            &layer_exp_bytes,
            staging.as_slice().len(),
            spec_snaps.gdn_snaps.byte_len(),
            scratch.conv_out.byte_len(),
            scratch.attn_out.byte_len(),
            scratch.xn.byte_len(),
            scratch.hc_gate.byte_len(),
            shexp_xn_off,
            shexp_hcg_off,
        )?;

        let safety_bytes = cfg.vram_safety_margin_mb * 1024 * 1024;
        let free_now = hip.info()?.free_vram_bytes;
        let max_moe_layers = cfg.max_gpu_moe_layers.unwrap_or(hp.block_count);
        let budget = free_now.saturating_sub(safety_bytes);

        let mut selected: Vec<Vec<usize>> = vec![Vec::new(); hp.block_count];
        let mut selected_flags: Vec<Vec<bool>> = vec![vec![false; hp.expert_count]; hp.block_count];
        let mut init_ref: Vec<Vec<u8>> = vec![vec![1u8; hp.expert_count]; hp.block_count];
        let mut used_moe_bytes = hp.block_count * (hp.expert_count * 4 + 4096);
        let total_routed_exps = hp.total_routed_experts();
        let rank_table: Vec<ExpertRankEntry> = {
            let local_cand = cfg
                .model_shards
                .first()
                .and_then(|s| s.parent())
                .map(|d| d.join("expert_rank.bin"));
            if let Some(ref lp) = local_cand
                && lp.exists()
                && let Ok(t) = load_expert_rank_table(lp)
            {
                t
            } else if let Some(p) = cfg.expert_rank_path.as_deref()
                && p.exists()
                && let Ok((_, _, _, t)) = load_expert_rank_table_header(p)
                && t.len() == total_routed_exps
            {
                t
            } else {
                let mut fallback = Vec::with_capacity(total_routed_exps);
                for ex in 0..hp.expert_count {
                    for il in 0..hp.block_count {
                        if ex < hp.layer_expert_count(il) {
                            fallback.push(ExpertRankEntry {
                                layer: il as u16,
                                expert: ex as u16,
                            });
                        }
                    }
                }
                fallback
            }
        };

        if max_moe_layers > 0 {
            let max_exp_limit = if cfg.max_gpu_moe_layers.is_some() {
                max_moe_layers * hp.expert_count
            } else {
                usize::MAX
            };
            let min_per_layer = 195usize.min(hp.expert_count);
            let mut total_picked = 0usize;
            for entry in &rank_table {
                let il = entry.layer as usize;
                let ex = entry.expert as usize;
                let layer_n_exp = hp.layer_expert_count(il);
                if il >= hp.block_count || ex >= layer_n_exp || selected_flags[il][ex] {
                    continue;
                }
                if selected[il].len() >= min_per_layer.min(layer_n_exp)
                    || total_picked >= max_exp_limit
                {
                    continue;
                }
                let eb = layer_exp_bytes[il].3;
                if used_moe_bytes + eb <= budget {
                    if selected[il].len() < 64 {
                        init_ref[il][ex] = 2;
                    }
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
                if il >= hp.block_count || ex >= layer_n_exp || selected_flags[il][ex] {
                    continue;
                }
                if total_picked >= max_exp_limit {
                    break;
                }
                let eb = layer_exp_bytes[il].3;
                if used_moe_bytes + eb <= budget {
                    if selected[il].len() < 64 {
                        init_ref[il][ex] = 2;
                    }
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
        for il in 0..hp.block_count {
            if selected[il].is_empty() {
                continue;
            }
            selected[il].sort_unstable();
            let k_res = selected[il].len();
            let (g_eb, u_eb, d_eb, _) = layer_exp_bytes[il];
            let g_ref = gguf.req_tensor(&format!("blk.{il}.ffn_gate_exps.weight"))?;
            let u_ref = gguf.req_tensor(&format!("blk.{il}.ffn_up_exps.weight"))?;
            let d_ref = gguf.req_tensor(&format!("blk.{il}.ffn_down_exps.weight"))?;

            let mut e2s_host = vec![-1i32; hp.expert_count];
            let mut slot_to_exp = vec![0u16; k_res];
            let mut slot_ref = vec![1u8; k_res];
            for (slot, &ex) in selected[il].iter().enumerate() {
                e2s_host[ex] = slot as i32;
                slot_to_exp[slot] = ex as u16;
                slot_ref[slot] = init_ref[il][ex];
            }
            let exp_to_slot = DeviceBuffer::from_slice(&e2s_host, &stream)?;
            let gate = upload_selected_experts(&g_ref, &selected[il], g_eb, &mut staging, &stream)?;
            let up = upload_selected_experts(&u_ref, &selected[il], u_eb, &mut staging, &stream)?;
            let down = upload_selected_experts(&d_ref, &selected[il], d_eb, &mut staging, &stream)?;

            moe_vram_bytes +=
                gate.buf.byte_len() + up.buf.byte_len() + down.buf.byte_len() + exp_to_slot.byte_len();
            moe_gpu_layers += 1;
            moe_gpu_experts += k_res;
            layers[il].gpu_moe = Some(GpuMoeWeights {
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
        stream.synchronize()?;
        if moe_gpu_experts == total_routed_exps {
            let free_post_moe = hip.info()?.free_vram_bytes;
            if free_post_moe.saturating_sub(safety_bytes) >= output.byte_len() + (64 << 20) {
                dense_bytes += output.promote_to_device(&stream)?;
            }
            let free_post_out = hip.info()?.free_vram_bytes;
            if free_post_out.saturating_sub(safety_bytes) >= tok_embd.byte_len() + (64 << 20) {
                dense_bytes += tok_embd.promote_to_device(&stream)?;
            }
        }

        // 4. Sequentially pre-warm cold non-GPU CPU experts (`!selected_flags[il][ex]`) into the
        // Linux page cache without allocating duplicate anonymous RAM.
        for il in 0..hp.block_count {
            let layer_n_exp = hp.layer_expert_count(il);
            let (g_eb, u_eb, d_eb, _) = layer_exp_bytes[il];
            let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(layer_n_exp * 3);
            let g_base = layers[il].cpu_moe.gate_slice().as_ptr() as usize;
            let u_base = layers[il].cpu_moe.up_slice().as_ptr() as usize;
            let d_base = layers[il].cpu_moe.down_slice().as_ptr() as usize;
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

        let resolved_mmproj = if cfg.enable_vision {
            cfg.mmproj_path
                .clone()
                .or_else(|| discover_mmproj_for_shards(&cfg.model_shards, hp.n_embd))
        } else {
            None
        };
        let vision = if let Some(ref mp) = resolved_mmproj {
            match StreamedVisionEncoder::open(mp, hp.n_embd, false) {
                Ok(enc) => {
                    eprintln!(
                        "Qwen4Exp vision enabled: {} (projector={:?}, {} layers, proj_dim={})",
                        mp.display(),
                        enc.hp.projector_type,
                        enc.hp.n_layer,
                        enc.hp.projection_dim
                    );
                    Some(enc)
                }
                Err(e) => {
                    if cfg.mmproj_path.is_some() {
                        return Err(e);
                    }
                    eprintln!("Qwen4Exp vision mmproj skipped ({}): {e}", mp.display());
                    None
                }
            }
        } else {
            None
        };
        let mmproj_name = vision.as_ref().and_then(|v| {
            v.path()
                .file_name()
                .and_then(|n| n.to_str())
                .map(ToOwned::to_owned)
        });

        let after_info = hip.info()?;

        let mtp_enabled = mtp.is_some();
        let stats = EngineStats {
            device_name: dev_info.name,
            total_vram_mb: after_info.total_vram_bytes / (1024 * 1024),
            free_vram_mb: after_info.free_vram_bytes / (1024 * 1024),
            dense_vram_mb: dense_bytes / (1024 * 1024),
            mtp_vram_mb: mtp_vram_bytes / (1024 * 1024),
            moe_gpu_layers,
            moe_total_layers: hp.block_count,
            moe_gpu_experts,
            moe_total_experts: hp.total_routed_experts(),
            moe_vram_mb: moe_vram_bytes / (1024 * 1024),
            kv_state_vram_mb: kv_state_bytes / (1024 * 1024),
            mtp_enabled,
            qsa_enabled: state_pool.any_qsa,
            moe_lookups: 0,
            moe_hits: 0,
            moe_hit_rate: 1.0,
            drafts_proposed: 0,
            drafts_accepted: 0,
            draft_accept_rate: 0.0,
            vision_enabled: vision.is_some(),
            mmproj_name,
            vision_cache_hits: 0,
            vision_cache_misses: 0,
        };

        let mut lora = GpuLoraRegistry::default();
        if let Some(ref ap) = cfg.adapter_path {
            let key = ap
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("default");
            lora.load_and_activate(key, ap, hp.block_count, &stream)?;
        }

        Ok(Self {
            _gguf: gguf,
            all_cpu_e2s: vec![-1i32; hp.expert_count],
            hp,
            tokenizer,
            vocab_bytes,
            cpu_pool,
            ple,
            hip,
            stream,
            d2h_ev,
            kernels,
            state_pool,
            tok_embd,
            output,
            screened_head,
            output_hc_norm,
            output_hc_down,
            output_hc_up,
            layers,
            scratch,
            spec_snaps,
            cold_moe,
            staging,
            mtp,
            vision,
            active_prefill_spans: Vec::new(),
            max_chunk_tokens: cfg.max_chunk_tokens,
            spec_k_default: eff_spec_k_default,
            spec_min_p: cfg.spec_min_p,
            enable_qsa: cfg.enable_qsa,
            calib_stats: None,
            lora,
            host_pinned: false,
            scratch_prewarmed: false,
            session_gen_toks: std::collections::HashMap::new(),
            session_ngrams: std::collections::HashMap::new(),
            allow_decode_promo: false,
            stats,
        })
    }

    #[inline(always)]
    fn bind_host_thread_for_nt(&mut self, nt: usize) -> Result<(), ModelError> {
        self.hip.bind_thread()?;
        if !self.scratch_prewarmed {
            prewarm_cpu_moe_scratch(
                self.max_chunk_tokens,
                self.hp.expert_used_count,
                self.hp.n_embd,
                self.hp.n_ff_exp,
                &self.cpu_pool,
            );
            self.scratch_prewarmed = true;
        }
        let want_pin = nt <= 256;
        if want_pin && !self.host_pinned {
            let _ = pin_host_dispatch_thread();
            self.host_pinned = true;
        } else if !want_pin && self.host_pinned {
            let _ = unpin_host_dispatch_thread();
            self.host_pinned = false;
        }
        Ok(())
    }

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
        let free_mb = self
            .hip
            .info()
            .map(|i| i.free_vram_bytes / (1024 * 1024))
            .unwrap_or(self.stats.free_vram_mb);
        let mut s = self.stats_cached();
        s.free_vram_mb = free_mb;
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
        if let Some(ref v) = self.vision {
            let (hits, misses) = v.cache_stats();
            s.vision_cache_hits = hits;
            s.vision_cache_misses = misses;
        }
        s
    }

    #[inline]
    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    #[inline]
    pub fn vision_hparams(&self) -> Option<&MmprojHyperParams> {
        self.vision.as_ref().map(|v| &v.hp)
    }

    #[inline]
    pub fn session_media_spans(&self, id: &str) -> &[MediaSpanMeta] {
        self.state_pool
            .get_session(id)
            .map_or(&[], |s| s.media_spans.as_slice())
    }

    pub fn encode_vision_image(
        &mut self,
        img: &airig_media::RgbImageU8,
    ) -> Result<Arc<EncodedImageEmbeddings>, ModelError> {
        let Some(ref vis) = self.vision else {
            return Err(ModelError::Format(
                "Vision mmproj is not loaded for this Qwen4Exp model".into(),
            ));
        };
        self.hip.bind_thread()?;
        let pools = VisionScratchPools {
            pools: vec![
                (
                    self.scratch.res_hc.as_mut_ptr() as *mut u8,
                    self.scratch.res_hc.byte_len(),
                ),
                (
                    self.scratch.xn.as_mut_ptr() as *mut u8,
                    self.scratch.xn.byte_len(),
                ),
                (
                    self.scratch.hc_gate.as_mut_ptr() as *mut u8,
                    self.scratch.hc_gate.byte_len(),
                ),
                (
                    self.scratch.qkv_or_qfull.as_mut_ptr() as *mut u8,
                    self.scratch.qkv_or_qfull.byte_len(),
                ),
                (
                    self.scratch.moe_out.as_mut_ptr() as *mut u8,
                    self.scratch.moe_out.byte_len(),
                ),
                (
                    self.scratch.conv_out.as_mut_ptr() as *mut u8,
                    self.scratch.conv_out.byte_len(),
                ),
                (
                    self.scratch.attn_out.as_mut_ptr() as *mut u8,
                    self.scratch.attn_out.byte_len(),
                ),
            ],
        };
        vis.encode_image(img, &pools, &self.kernels, &self.stream)
    }

    pub fn quant_attestation(&self) -> airig_trace::QuantIntegrityAttestation {
        airig_trace::QuantIntegrityAttestation {
            arch: "qwen4exp".to_owned(),
            dense_vram_mb: self.stats.dense_vram_mb,
            dense_q8_intact: true,
            bank_a_mxfp4_experts: 0,
            bank_b_gpu_experts: self.stats.moe_gpu_experts,
            total_moe_experts: self.stats.moe_total_experts,
            screened_head_top512: self.screened_head.is_some(),
            free_vram_mb: self.stats.free_vram_mb,
            vm_swap_kb: airig_trace::sysfs::read_self_vm_swap_kb(),
        }
    }

    /// Execute one single-session chunk (`<= max_chunk_tokens`), compute output for the trailing
    /// `n_out` rows (always `1` during prefill), leave post-trunk `res_hc` live in `scratch.res_hc`.
    /// Also advances MTP KV (`process_accepted`) when `sync_mtp` is true.
    #[allow(clippy::too_many_arguments)]
    fn forward_trunk_single(
        &mut self,
        session_id: &str,
        tokens: &[u32],
        n_out: usize,
        head_mode: Option<HeadOutMode>,
        snap_slots_offset: Option<usize>,
        sync_mtp: bool,
    ) -> Result<Vec<u32>, ModelError> {
        let nt = tokens.len();
        assert!(nt > 0 && nt <= self.max_chunk_tokens);
        assert!(n_out > 0 && n_out <= nt && n_out <= self.scratch.max_out_logits);
        self.bind_host_thread_for_nt(nt)?;

        let history_prefix: Vec<u32> = self
            .state_pool
            .get_session(session_id)
            .ok_or_else(|| airig_scheduler::RadixKvError::SessionNotFound(session_id.to_owned()))?
            .tokens
            .iter()
            .rev()
            .take(self.hp.ple_ngram_size.saturating_sub(1))
            .copied()
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();

        let (pids, poffs, start_pos) = self
            .state_pool
            .prepare_append(session_id, tokens, &self.stream)?;
        let (recr_slot_idx, kv_pages_all, total_seq_len, sess_media_spans) = {
            let s = self.state_pool.get_session(session_id).unwrap();
            let spans = if s.media_spans.is_empty() {
                Vec::new()
            } else {
                s.media_spans.clone()
            };
            (s.recr_slot, s.kv_pages.clone(), s.tokens.len(), spans)
        };

        let ple_indices = compute_ple_indices(&self.hp, tokens, &history_prefix);
        self.ple.gather_f32(
            &ple_indices,
            &self.cpu_pool,
            &mut self.scratch.h_ple.as_mut_slice()[..nt * self.hp.n_embd],
        );
        self.scratch.ple_emb.copy_from_host(
            &self.scratch.h_ple.as_slice()[..nt * self.hp.n_embd],
            &self.stream,
        )?;

        assert_valid_kv_meta(
            &pids,
            &poffs,
            &kv_pages_all,
            self.state_pool.num_pages,
            self.state_pool.page_size,
        );
        let (mrope_is_3d, mrope_pos_opt) = if sess_media_spans.is_empty() {
            (false, None)
        } else {
            let (is_3d, v) = compute_qwen_mrope_positions(start_pos, nt, &sess_media_spans);
            (is_3d, Some(v))
        };
        let extra_mrope = mrope_pos_opt.as_ref().map_or(0, Vec::len);
        let np = kv_pages_all.len();
        let tbl_end = 4 * nt + np;
        let meta_total = tbl_end + extra_mrope;
        let meta_cap = self.scratch.h_meta.as_slice().len();
        let meta_off = reserve_meta_offset(
            &mut self.scratch.meta_cursor,
            meta_cap,
            meta_total,
            &self.stream,
        )?;
        {
            let hm = &mut self.scratch.h_meta.as_mut_slice()[meta_off..meta_off + meta_total];
            for (i, &t) in tokens.iter().enumerate() {
                hm[i] = t as i32;
            }
            for i in 0..nt {
                hm[nt + i] = (start_pos + i) as i32;
            }
            hm[2 * nt..3 * nt].copy_from_slice(&pids);
            hm[3 * nt..4 * nt].copy_from_slice(&poffs);
            hm[4 * nt..tbl_end].copy_from_slice(&kv_pages_all);
            if let Some(ref mp) = mrope_pos_opt {
                hm[tbl_end..meta_total].copy_from_slice(mp);
            }
        }
        self.scratch.d_meta.copy_chunk_from_host(
            meta_off,
            &self.scratch.h_meta.as_slice()[meta_off..meta_off + meta_total],
            &self.stream,
        )?;
        let d_tok = unsafe { self.scratch.d_meta.as_ptr().add(meta_off) };
        let d_pos = unsafe { d_tok.add(nt) };
        let d_pids = unsafe { d_tok.add(2 * nt) };
        let d_poffs = unsafe { d_tok.add(3 * nt) };
        let d_tbl = unsafe { d_tok.add(4 * nt) };
        let d_mrope_pos = if extra_mrope > 0 {
            unsafe { d_tok.add(tbl_end) }
        } else {
            d_pos
        };

        let k = &self.kernels;
        let stream = &self.stream;
        let n_embd = self.hp.n_embd as i32;
        let hc = self.hp.hc_count as i32;
        let eps = self.hp.rms_eps;
        let nt_u = nt as u32;
        let nt_i = nt as i32;

        k.embed_gather(
            stream,
            self.tok_embd.as_u8_ptr(),
            d_tok,
            self.scratch.attn_out.as_mut_ptr(),
            n_embd,
            self.tok_embd.qt,
            nt_i,
        )?;
        if !self.active_prefill_spans.is_empty() {
            let abs_span_refs: Vec<(usize, &EncodedImageEmbeddings)> = self
                .active_prefill_spans
                .iter()
                .map(|(off, arc)| (*off, arc.as_ref()))
                .collect();
            overwrite_chunk_media_spans(
                k,
                stream,
                self.scratch.attn_out.as_mut_ptr(),
                self.scratch.xn.as_mut_ptr() as *mut u16,
                start_pos,
                nt,
                self.hp.n_embd,
                &abs_span_refs,
            )?;
        }
        k.repeat_hc(
            stream,
            self.scratch.attn_out.as_ptr(),
            self.scratch.res_hc.as_mut_ptr(),
            n_embd,
            hc,
            nt_i,
        )?;

        let conv_ch = (self.hp.ssm_n_group * self.hp.ssm_d_state * 2 + self.hp.ssm_d_inner) as i32;
        let gdn_stride_per_layer = self.state_pool.gdn_elems_per_layer;
        let conv_stride_per_layer = self.state_pool.conv_elems_per_layer;

        let (snap_gdn_ptr, snap_conv_ptr, snap_ple_ptr, snap_qsa_ptr) = if let Some(s_off) = snap_slots_offset {
            assert!(s_off + nt - 1 <= self.spec_snaps.max_snaps);
            unsafe {
                (
                    self.spec_snaps
                        .gdn_snaps
                        .as_mut_ptr()
                        .add(s_off * self.spec_snaps.gdn_slot_stride),
                    self.spec_snaps
                        .conv_snaps
                        .as_mut_ptr()
                        .add(s_off * self.spec_snaps.conv_slot_stride),
                    self.spec_snaps
                        .ple_snaps
                        .as_mut_ptr()
                        .add(s_off * self.spec_snaps.ple_slot_stride),
                    if self.state_pool.any_qsa {
                        self.spec_snaps
                            .qsa_tail_snaps
                            .as_mut_ptr()
                            .add(s_off * self.spec_snaps.qsa_tail_slot_stride)
                    } else {
                        std::ptr::null_mut()
                    },
                )
            }
        } else {
            (
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };

        let mut xn_attn_ready = false;
        let mut staging_cursor = 0usize;
        for il in 0..self.hp.block_count {
            if let Some(ple_w) = &self.layers[il].ple {
                // Alias PLE temps cleanly onto dormant scratch buffers (`xn`, `hc_gate`, `cur`, `qkv_or_qfull`).
                k.gemm_quant(
                    stream,
                    ple_w.key.as_u8_ptr(),
                    self.scratch.ple_emb.as_ptr(),
                    self.scratch.xn.as_mut_ptr(),
                    ple_w.key.ne1 as i32,
                    ple_w.key.ne0 as i32,
                    ple_w.key.qt,
                    nt_u,
                )?;
                k.rmsnorm_grouped(
                    stream,
                    self.scratch.xn.as_ptr(),
                    ple_w.norm_key.as_f32_ptr(),
                    self.scratch.xn.as_mut_ptr(),
                    (nt * self.hp.hc_count) as u32,
                    n_embd,
                    hc,
                    eps,
                )?;
                k.rmsnorm_grouped(
                    stream,
                    self.scratch.res_hc.as_ptr(),
                    ple_w.norm_query.as_f32_ptr(),
                    self.scratch.hc_gate.as_mut_ptr(),
                    (nt * self.hp.hc_count) as u32,
                    n_embd,
                    hc,
                    eps,
                )?;
                k.gemm_quant(
                    stream,
                    ple_w.value.as_u8_ptr(),
                    self.scratch.ple_emb.as_ptr(),
                    self.scratch.cur.as_mut_ptr(),
                    ple_w.value.ne1 as i32,
                    ple_w.value.ne0 as i32,
                    ple_w.value.qt,
                    nt_u,
                )?;
                k.ple_gate_value(
                    stream,
                    self.scratch.xn.as_ptr(),
                    self.scratch.hc_gate.as_ptr(),
                    self.scratch.cur.as_ptr(),
                    self.scratch.qkv_or_qfull.as_mut_ptr(),
                    n_embd,
                    hc,
                    nt_i,
                )?;
                k.rmsnorm_grouped(
                    stream,
                    self.scratch.qkv_or_qfull.as_ptr(),
                    ple_w.norm_conv.as_f32_ptr(),
                    self.scratch.xn.as_mut_ptr(),
                    (nt * self.hp.hc_count) as u32,
                    n_embd,
                    hc,
                    eps,
                )?;
                let ple_state_ptr = self.state_pool.recr_slots[recr_slot_idx].ple_state.as_mut_ptr();
                k.ple_dilated_conv_silu_add_with_snap(
                    stream,
                    ple_state_ptr,
                    self.scratch.xn.as_ptr(),
                    ple_w.conv1d.as_u16_ptr(),
                    self.scratch.res_hc.as_ptr(),
                    self.scratch.qkv_or_qfull.as_ptr(),
                    self.scratch.hc_gate.as_mut_ptr(),
                    n_embd * hc,
                    self.hp.ple_conv_kernel as i32,
                    self.hp.ple_ngram_size as i32,
                    nt_i,
                    snap_ple_ptr,
                    self.spec_snaps.ple_slot_stride,
                    0,
                )?;
                std::mem::swap(&mut self.scratch.res_hc, &mut self.scratch.hc_gate);
                xn_attn_ready = false;
            }

            {
                let layer = &self.layers[il];
                run_hc_mix_opt(
                    k,
                    stream,
                    &self.scratch.res_hc,
                    &layer.hc_attn_norm,
                    &layer.hc_attn_down,
                    &layer.hc_attn_up,
                    Some(&layer.hc_attn_inject),
                    &mut self.scratch.xn,
                    &mut self.scratch.lo,
                    &mut self.scratch.hc_gate,
                    &mut self.scratch.cur,
                    Some(&mut self.scratch.inject),
                    n_embd,
                    hc,
                    nt_i,
                    eps,
                    xn_attn_ready,
                )?;

                match &layer.attn {
                    LayerAttnWeights::Recurrent {
                        recr_idx,
                        qkv,
                        gate,
                        ssm_conv1d,
                        ssm_dt,
                        ssm_a,
                        ssm_ab,
                        ssm_norm,
                        ssm_out,
                    } => {
                        k.gemm_quant_dual(
                            stream,
                            qkv.as_u8_ptr(),
                            self.scratch.qkv_or_qfull.as_mut_ptr(),
                            qkv.ne1 as i32,
                            qkv.qt,
                            gate.as_u8_ptr(),
                            self.scratch.hc_gate.as_mut_ptr(),
                            gate.ne1 as i32,
                            gate.qt,
                            self.scratch.cur.as_ptr(),
                            qkv.ne0 as i32,
                            nt_u,
                        )?;
                        let hv = self.hp.ssm_dt_rank;
                        let (alpha_ptr, beta_ptr, ab_stride) = match ssm_ab {
                            SsmAlphaBeta::Concat(ab_w) => {
                                k.gemm_quant(
                                    stream,
                                    ab_w.as_u8_ptr(),
                                    self.scratch.cur.as_ptr(),
                                    self.scratch.moe_out.as_mut_ptr(),
                                    ab_w.ne1 as i32,
                                    ab_w.ne0 as i32,
                                    ab_w.qt,
                                    nt_u,
                                )?;
                                let ap = self.scratch.moe_out.as_ptr();
                                (ap, unsafe { ap.add(hv) }, (hv * 2) as i32)
                            }
                            SsmAlphaBeta::Separate { alpha, beta } => {
                                let ap = self.scratch.moe_out.as_mut_ptr();
                                let bp = unsafe { ap.add(nt * hv) };
                                k.gemm_quant(
                                    stream,
                                    alpha.as_u8_ptr(),
                                    self.scratch.cur.as_ptr(),
                                    ap,
                                    alpha.ne1 as i32,
                                    alpha.ne0 as i32,
                                    alpha.qt,
                                    nt_u,
                                )?;
                                k.gemm_quant(
                                    stream,
                                    beta.as_u8_ptr(),
                                    self.scratch.cur.as_ptr(),
                                    bp,
                                    beta.ne1 as i32,
                                    beta.ne0 as i32,
                                    beta.qt,
                                    nt_u,
                                )?;
                                (ap as *const f32, bp as *const f32, hv as i32)
                            }
                        };

                        let conv_ptr = unsafe {
                            self.state_pool.recr_slots[recr_slot_idx]
                                .conv_states
                                .as_mut_ptr()
                                .add(recr_idx * conv_stride_per_layer)
                        };
                        let gdn_ptr = unsafe {
                            self.state_pool.recr_slots[recr_slot_idx]
                                .gdn_states
                                .as_mut_ptr()
                                .add(recr_idx * gdn_stride_per_layer)
                        };

                        k.ssm_conv1d_silu_with_snap(
                            stream,
                            conv_ptr,
                            self.scratch.qkv_or_qfull.as_ptr(),
                            ssm_conv1d.as_f32_ptr(),
                            self.scratch.conv_out.as_mut_ptr(),
                            conv_ch,
                            self.hp.ssm_conv_kernel as i32,
                            nt_i,
                            snap_conv_ptr,
                            self.spec_snaps.conv_slot_stride,
                            recr_idx * conv_stride_per_layer,
                        )?;
                        k.gdn_step_with_snap_strided(
                            stream,
                            self.scratch.conv_out.as_ptr(),
                            alpha_ptr,
                            ssm_dt.as_f32_ptr(),
                            ssm_a.as_f32_ptr(),
                            beta_ptr,
                            gdn_ptr,
                            self.scratch.attn_out.as_mut_ptr(),
                            self.hp.ssm_d_state as i32,
                            self.hp.ssm_n_group as i32,
                            self.hp.ssm_dt_rank as i32,
                            nt_i,
                            eps,
                            snap_gdn_ptr,
                            self.spec_snaps.gdn_slot_stride,
                            recr_idx * gdn_stride_per_layer,
                            ab_stride,
                        )?;
                        k.norm_gated_sigmoid(
                            stream,
                            self.scratch.attn_out.as_ptr(),
                            ssm_norm.as_f32_ptr(),
                            self.scratch.hc_gate.as_ptr(),
                            self.scratch.attn_out.as_mut_ptr(),
                            self.hp.ssm_d_state as i32,
                            (nt * self.hp.ssm_dt_rank) as i32,
                            eps,
                        )?;
                        k.gemm_quant(
                            stream,
                            ssm_out.as_u8_ptr(),
                            self.scratch.attn_out.as_ptr(),
                            self.scratch.moe_out.as_mut_ptr(),
                            ssm_out.ne1 as i32,
                            ssm_out.ne0 as i32,
                            ssm_out.qt,
                            nt_u,
                        )?;
                    }
                    LayerAttnWeights::FullAttn {
                        attn_idx,
                        q,
                        kv,
                        q_norm,
                        k_norm,
                        qsa,
                        output,
                    } => {
                        let hd = self.hp.key_length as i32;
                        let nh = self.hp.n_head as i32;
                        let nh_kv = self.hp.n_head_kv as i32;
                        let kv_s = self.hp.n_head_kv * self.hp.key_length;
                        let (k_ptr, v_ptr, kv_stride) = match kv {
                            KvProjWeights::Concat(kv_w) => {
                                k.gemm_quant_dual(
                                    stream,
                                    q.as_u8_ptr(),
                                    self.scratch.qkv_or_qfull.as_mut_ptr(),
                                    q.ne1 as i32,
                                    q.qt,
                                    kv_w.as_u8_ptr(),
                                    self.scratch.moe_out.as_mut_ptr(),
                                    kv_w.ne1 as i32,
                                    kv_w.qt,
                                    self.scratch.cur.as_ptr(),
                                    q.ne0 as i32,
                                    nt_u,
                                )?;
                                let kp = self.scratch.moe_out.as_ptr();
                                (kp, unsafe { kp.add(kv_s) }, (2 * kv_s) as i32)
                            }
                            KvProjWeights::Separate { k: k_w, v: v_w } => {
                                k.gemm_quant(
                                    stream,
                                    q.as_u8_ptr(),
                                    self.scratch.cur.as_ptr(),
                                    self.scratch.qkv_or_qfull.as_mut_ptr(),
                                    q.ne1 as i32,
                                    q.ne0 as i32,
                                    q.qt,
                                    nt_u,
                                )?;
                                let kp = self.scratch.moe_out.as_mut_ptr();
                                let vp = unsafe { kp.add(nt * kv_s) };
                                k.gemm_quant(
                                    stream,
                                    k_w.as_u8_ptr(),
                                    self.scratch.cur.as_ptr(),
                                    kp,
                                    k_w.ne1 as i32,
                                    k_w.ne0 as i32,
                                    k_w.qt,
                                    nt_u,
                                )?;
                                k.gemm_quant(
                                    stream,
                                    v_w.as_u8_ptr(),
                                    self.scratch.cur.as_ptr(),
                                    vp,
                                    v_w.ne1 as i32,
                                    v_w.ne0 as i32,
                                    v_w.qt,
                                    nt_u,
                                )?;
                                (kp as *const f32, vp as *const f32, kv_s as i32)
                            }
                        };

                        let num_pages_i = self.state_pool.num_pages as i32;
                        let kv_layer = &mut self.state_pool.kv_layers[*attn_idx];
                        if mrope_is_3d {
                            k.qkv_prep_mrope3d_kv_fp8_strided(
                                stream,
                                self.scratch.qkv_or_qfull.as_ptr(),
                                k_ptr,
                                v_ptr,
                                q_norm.as_f32_ptr(),
                                k_norm.as_f32_ptr(),
                                d_mrope_pos,
                                d_pids,
                                d_poffs,
                                self.scratch.conv_out.as_mut_ptr(),
                                self.scratch.hc_gate.as_mut_ptr(),
                                kv_layer.k_pages.as_mut_ptr(),
                                kv_layer.v_pages.as_mut_ptr(),
                                kv_layer.k_scales.as_mut_ptr(),
                                kv_layer.v_scales.as_mut_ptr(),
                                nh,
                                nh_kv,
                                hd,
                                self.hp.rope_dim_count as i32,
                                [
                                    self.hp.rope_sections[0],
                                    self.hp.rope_sections[1],
                                    self.hp.rope_sections[2],
                                ],
                                self.state_pool.page_size as i32,
                                self.hp.rope_freq_base,
                                eps,
                                nt_i,
                                kv_stride,
                                num_pages_i,
                            )?;
                        } else {
                            k.qkv_prep_rope_kv_fp8_strided(
                                stream,
                                self.scratch.qkv_or_qfull.as_ptr(),
                                k_ptr,
                                v_ptr,
                                q_norm.as_f32_ptr(),
                                k_norm.as_f32_ptr(),
                                d_mrope_pos,
                                d_pids,
                                d_poffs,
                                self.scratch.conv_out.as_mut_ptr(),
                                self.scratch.hc_gate.as_mut_ptr(),
                                kv_layer.k_pages.as_mut_ptr(),
                                kv_layer.v_pages.as_mut_ptr(),
                                kv_layer.k_scales.as_mut_ptr(),
                                kv_layer.v_scales.as_mut_ptr(),
                                nh,
                                nh_kv,
                                hd,
                                self.hp.rope_dim_count as i32,
                                self.state_pool.page_size as i32,
                                self.hp.rope_freq_base,
                                eps,
                                nt_i,
                                kv_stride,
                                num_pages_i,
                            )?;
                        }
                        let top_k_pools = (self.hp.indexer_top_k / 4).max(1);
                        let dense_cutoff = top_k_pools * 4 + 3;
                        let kq_scale = 1.0 / (self.hp.key_length as f32).sqrt();
                        if let Some(qsa_w) = qsa
                            && kv_layer.has_qsa
                        {
                            k.gemm_quant(
                                stream,
                                qsa_w.k_proj.as_u8_ptr(),
                                self.scratch.cur.as_ptr(),
                                self.scratch.qsa_kraw.as_mut_ptr(),
                                qsa_w.k_proj.ne1 as i32,
                                qsa_w.k_proj.ne0 as i32,
                                qsa_w.k_proj.qt,
                                nt_u,
                            )?;
                            let tail_ptr = unsafe {
                                self.state_pool.recr_slots[recr_slot_idx]
                                    .qsa_k_tail
                                    .as_mut_ptr()
                                    .add(*attn_idx * 384)
                            };
                            let (sq_ptr, k_snaps) = if !snap_qsa_ptr.is_null() && nt > 1 {
                                (unsafe { snap_qsa_ptr.add(*attn_idx * 384) }, (nt - 1) as i32)
                            } else {
                                (std::ptr::null_mut(), 0)
                            };
                            k.qsa_update_kpool(
                                stream,
                                self.scratch.qsa_kraw.as_ptr(),
                                qsa_w.k_norm.as_f32_ptr(),
                                tail_ptr,
                                d_pids,
                                kv_layer.kpool_pages.as_mut_ptr(),
                                start_pos as i32,
                                nt_i,
                                self.hp.rope_dim_count as i32,
                                self.hp.rope_freq_base,
                                eps,
                                sq_ptr,
                                self.spec_snaps.qsa_tail_slot_stride as i32,
                                k_snaps,
                                num_pages_i,
                            )?;
                        }
                        if let Some(qsa_w) = qsa
                            && kv_layer.has_qsa
                            && total_seq_len > dense_cutoff
                        {
                            let q_s = self.hp.n_head * self.hp.key_length;
                            let n_idx_h = self.hp.indexer_n_head as i32;
                            let mut q0 = 0usize;
                            while q0 < nt {
                                let q_cnt = (nt - q0).min(QSA_QUERY_CHUNK);
                                k.gemm_quant(
                                    stream,
                                    qsa_w.q_proj.as_u8_ptr(),
                                    unsafe { self.scratch.cur.as_ptr().add(q0 * self.hp.n_embd) },
                                    self.scratch.qsa_iq.as_mut_ptr(),
                                    qsa_w.q_proj.ne1 as i32,
                                    qsa_w.q_proj.ne0 as i32,
                                    qsa_w.q_proj.qt,
                                    q_cnt as u32,
                                )?;
                                k.qsa_prep_iq_rope(
                                    stream,
                                    self.scratch.qsa_iq.as_mut_ptr(),
                                    qsa_w.q_norm.as_f32_ptr(),
                                    unsafe { d_pos.add(q0) },
                                    n_idx_h,
                                    self.hp.rope_dim_count as i32,
                                    self.hp.rope_freq_base,
                                    eps,
                                    q_cnt as i32,
                                )?;
                                k.qsa_select_topk(
                                    stream,
                                    self.scratch.qsa_iq.as_ptr(),
                                    kv_layer.kpool_pages.as_ptr(),
                                    d_tbl,
                                    self.scratch.qsa_scores.as_mut_ptr(),
                                    self.scratch.qsa_score_stride as i32,
                                    self.scratch.qsa_sel_idx.as_mut_ptr(),
                                    self.scratch.qsa_sel_cnt.as_mut_ptr(),
                                    self.scratch.qsa_max_sel as i32,
                                    n_idx_h,
                                    top_k_pools as i32,
                                    (start_pos + q0) as i32,
                                    q_cnt as i32,
                                    num_pages_i,
                                )?;
                                k.attn_gqa_sparse_fp8(
                                    stream,
                                    unsafe { self.scratch.conv_out.as_ptr().add(q0 * q_s) },
                                    kv_layer.k_pages.as_ptr(),
                                    kv_layer.v_pages.as_ptr(),
                                    kv_layer.k_scales.as_ptr(),
                                    kv_layer.v_scales.as_ptr(),
                                    d_tbl,
                                    self.scratch.qsa_sel_idx.as_ptr(),
                                    self.scratch.qsa_sel_cnt.as_ptr(),
                                    self.scratch.qsa_max_sel as i32,
                                    total_seq_len as i32,
                                    nh,
                                    nh_kv,
                                    kq_scale,
                                    q_cnt as u32,
                                    num_pages_i,
                                    unsafe { self.scratch.attn_out.as_mut_ptr().add(q0 * q_s) },
                                )?;
                                q0 += q_cnt;
                            }
                        } else {
                            k.attn_dkq256_fp8(
                                stream,
                                self.scratch.conv_out.as_ptr(),
                                kv_layer.k_pages.as_ptr(),
                                kv_layer.v_pages.as_ptr(),
                                kv_layer.k_scales.as_ptr(),
                                kv_layer.v_scales.as_ptr(),
                                d_tbl,
                                std::ptr::null(),
                                total_seq_len as i32,
                                self.state_pool.page_size as i32,
                                nh,
                                nh_kv,
                                hd,
                                kq_scale,
                                start_pos as i32,
                                nt_u,
                                self.scratch.attn_out.as_mut_ptr(),
                            )?;
                        }
                        k.mul_sigmoid_gate(
                            stream,
                            self.scratch.attn_out.as_ptr(),
                            self.scratch.hc_gate.as_ptr(),
                            self.scratch.attn_out.as_mut_ptr(),
                            nt_i * nh * hd,
                        )?;
                        k.gemm_quant(
                            stream,
                            output.as_u8_ptr(),
                            self.scratch.attn_out.as_ptr(),
                            self.scratch.moe_out.as_mut_ptr(),
                            output.ne1 as i32,
                            output.ne0 as i32,
                            output.qt,
                            nt_u,
                        )?;
                    }
                }
                if let Some(lp) = self.lora.active().and_then(|a| a.layers[il].attn_out.as_ref()) {
                    lp.apply(
                        k,
                        stream,
                        self.scratch.attn_out.as_ptr(),
                        self.scratch.moe_out.as_mut_ptr(),
                        nt_i,
                    )?;
                }

                k.hc_post_combine_rmsnorm(
                    stream,
                    self.scratch.res_hc.as_ptr(),
                    self.scratch.moe_out.as_ptr(),
                    self.scratch.inject.as_ptr(),
                    layer.hc_ffn_norm.as_f32_ptr(),
                    self.scratch.res_hc.as_mut_ptr(),
                    self.scratch.xn.as_mut_ptr(),
                    n_embd,
                    hc,
                    nt_i,
                    eps,
                )?;

                let layer_all_gpu = self.calib_stats.is_none()
                    && self.layers[il]
                        .gpu_moe
                        .as_ref()
                        .is_some_and(|gm| gm.slot_to_exp.len() >= self.layers[il].ffn_gate_inp.ne1);
                run_hc_mix_opt_host_cur(
                    k,
                    stream,
                    &self.scratch.res_hc,
                    &layer.hc_ffn_norm,
                    &layer.hc_ffn_down,
                    &layer.hc_ffn_up,
                    Some(&layer.hc_ffn_inject),
                    &mut self.scratch.xn,
                    &mut self.scratch.lo,
                    &mut self.scratch.hc_gate,
                    &mut self.scratch.cur,
                    Some(&mut self.scratch.inject),
                    n_embd,
                    hc,
                    nt_i,
                    eps,
                    true,
                    if !layer_all_gpu && nt <= CPU_MOE_MAX_T {
                        Some(&mut self.scratch.h_cur.as_mut_slice()[..nt * self.hp.n_embd])
                    } else {
                        None
                    },
                )?;
            }
            let layer_all_gpu = self.calib_stats.is_none()
                && self.layers[il]
                    .gpu_moe
                    .as_ref()
                    .is_some_and(|gm| gm.slot_to_exp.len() >= self.layers[il].ffn_gate_inp.ne1);
            let cur_d2h_avail = !layer_all_gpu && nt > 256 && self.calib_stats.is_none();
            if cur_d2h_avail {
                self.cold_moe.cur_ready_ev.record(stream)?;
                self.cold_moe
                    .cur_d2h_stream
                    .wait_event(&self.cold_moe.cur_ready_ev)?;
                self.scratch.cur.copy_slice_to_host(
                    0,
                    &mut self.scratch.h_cur.as_mut_slice()[..nt * self.hp.n_embd],
                    &self.cold_moe.cur_d2h_stream,
                )?;
                self.cold_moe
                    .cur_d2h_ev
                    .record(&self.cold_moe.cur_d2h_stream)?;
            }

            Self::run_hybrid_moe_layer(
                k,
                stream,
                &self.d2h_ev,
                il,
                &mut self.layers[il],
                &mut self.cold_moe,
                self.spec_snaps.gdn_snaps.as_mut_ptr() as *mut u8,
                &mut self.staging,
                &mut self.scratch,
                &self.cpu_pool,
                &self.all_cpu_e2s,
                &self.hp,
                nt,
                cur_d2h_avail,
                self.allow_decode_promo,
                &mut staging_cursor,
                &mut self.stats.moe_lookups,
                &mut self.stats.moe_hits,
                self.calib_stats.as_deref_mut(),
            )?;

            if il + 1 < self.hp.block_count && self.layers[il + 1].ple.is_none() {
                k.hc_post_combine_rmsnorm(
                    stream,
                    self.scratch.res_hc.as_ptr(),
                    self.scratch.moe_out.as_ptr(),
                    self.scratch.inject.as_ptr(),
                    self.layers[il + 1].hc_attn_norm.as_f32_ptr(),
                    self.scratch.res_hc.as_mut_ptr(),
                    self.scratch.xn.as_mut_ptr(),
                    n_embd,
                    hc,
                    nt_i,
                    eps,
                )?;
                xn_attn_ready = true;
            } else {
                k.hc_post_combine(
                    stream,
                    self.scratch.res_hc.as_ptr(),
                    self.scratch.moe_out.as_ptr(),
                    self.scratch.inject.as_ptr(),
                    self.scratch.hc_gate.as_mut_ptr(),
                    n_embd,
                    hc,
                    nt_i,
                )?;
                std::mem::swap(&mut self.scratch.res_hc, &mut self.scratch.hc_gate);
                xn_attn_ready = false;
            }
        }

        // Compute final head on the trailing `n_out` rows of `self.scratch.res_hc`!
        let greedy_ids = if let Some(mode) = head_mode {
            self.eval_tail_output_head(nt, n_out, mode)?
        } else {
            Vec::new()
        };

        if sync_mtp && let Some(ref mut mtp_eng) = self.mtp {
            let large_scratch = (tokens.len() > mtp_eng.max_t()).then_some(MtpKvWorkBufs {
                max_t: self.max_chunk_tokens,
                h_in_and_res_hc: &mut self.scratch.qkv_or_qfull,
                tok_emb: &mut self.scratch.ple_emb,
                cur_and_enorm: &mut self.scratch.cur,
                fc_e_and_kv: &mut self.scratch.moe_out,
                xn_and_hnorm: &mut self.scratch.xn,
                hc_gate: &mut self.scratch.hc_gate,
                lo: &mut self.scratch.lo,
                inject: &mut self.scratch.inject,
                qsa_kraw: &mut self.scratch.qsa_kraw,
                d_meta: &mut self.scratch.d_meta,
                h_meta: &mut self.scratch.h_meta,
                meta_cursor: &mut self.scratch.meta_cursor,
            });
            let abs_span_refs: Vec<(usize, &EncodedImageEmbeddings)> =
                if self.active_prefill_spans.is_empty() {
                    Vec::new()
                } else {
                    self.active_prefill_spans
                        .iter()
                        .map(|(off, arc)| (*off, arc.as_ref()))
                        .collect()
                };
            mtp_eng.process_accepted(
                session_id,
                tokens,
                start_pos,
                &self.scratch.res_hc,
                0,
                false,
                &self.tok_embd,
                &mut self.state_pool,
                &self.kernels,
                &self.stream,
                large_scratch,
                &abs_span_refs,
            )?;
            self.stream.synchronize()?;
            self.scratch.meta_cursor = 0;
            mtp_eng.reset_meta_cursor();
        }
        if head_mode.is_none() {
            self.compute_tail_output_cur(nt, n_out)?;
        }

        Ok(greedy_ids)
    }
}

#[derive(Clone, Copy)]
struct ColdMoeScratchPtrs {
    conv_out: *mut u8,
    attn_out: *mut u8,
    xn: *mut u8,
    hc_gate: *mut u8,
    top_idx: *const i32,
    act_slots: *mut i32,
    bkt_offs: *mut i32,
    bkt_assigns: *mut i32,
    d_n_act: *mut i32,
    d_miss: *mut i32,
    cur: *const f32,
    qkv_or_qfull: *mut f32,
    top_wts: *const f32,
    moe_out: *mut f32,
}

impl ColdMoeScratchPtrs {
    fn from_scratch(scratch: &mut ScratchBuffers) -> Self {
        Self {
            conv_out: scratch.conv_out.as_mut_ptr() as *mut u8,
            attn_out: scratch.attn_out.as_mut_ptr() as *mut u8,
            xn: scratch.xn.as_mut_ptr() as *mut u8,
            hc_gate: scratch.hc_gate.as_mut_ptr() as *mut u8,
            top_idx: scratch.top_idx.as_ptr(),
            act_slots: scratch.act_slots.as_mut_ptr(),
            bkt_offs: scratch.bkt_offs.as_mut_ptr(),
            bkt_assigns: scratch.bkt_assigns.as_mut_ptr(),
            d_n_act: scratch.d_n_act.as_mut_ptr(),
            d_miss: scratch.d_miss.as_mut_ptr(),
            cur: scratch.cur.as_ptr(),
            qkv_or_qfull: scratch.qkv_or_qfull.as_mut_ptr(),
            top_wts: scratch.top_wts.as_ptr(),
            moe_out: scratch.moe_out.as_mut_ptr(),
        }
    }
}

struct ColdMoeChunkLayout {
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

impl ColdMoeChunkLayout {
    fn build(
        cold_moe: &mut ColdMoeGpu,
        gdn_snaps_ptr: *mut u8,
        staging: &PinnedHostBuffer<u8>,
        cpu_moe: &CpuMoeRef,
        cptrs: &ColdMoeScratchPtrs,
        hp: &Qwen4ExpHyperParams,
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
            for (i, slot_addr) in addrs[..10].iter_mut().enumerate() {
                *slot_addr = unsafe { gdn_snaps_ptr.add(i * slot_cap) as usize };
            }
            addrs[10] = cptrs.conv_out as usize;
            addrs[11] = cptrs.attn_out as usize;
            let xn_ptr = unsafe { cptrs.xn.add(cold_moe.shexp_xn_off) };
            let hcg_ptr = unsafe { cptrs.hc_gate.add(cold_moe.shexp_hcg_off) };
            addrs[12] = xn_ptr as usize;
            addrs[13] = unsafe { xn_ptr.add(slot_cap) as usize };
            addrs[14] = hcg_ptr as usize;
            addrs[15] = unsafe { hcg_ptr.add(slot_cap) as usize };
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

impl Qwen4ExpEngine {
    #[allow(clippy::too_many_arguments)]
    fn prime_cold_moe_chunk(
        layout: &ColdMoeChunkLayout,
        chunk: &[usize],
        slot: usize,
        cold: &mut ColdMoeGpu,
        staging: &mut PinnedHostBuffer<u8>,
        cpu_moe: &CpuMoeRef,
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

        let e2s_slice = unsafe {
            std::slice::from_raw_parts_mut(q_base as *mut i32, layout.n_exp_u)
        };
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
                std::ptr::copy_nonoverlapping(
                    u_src.as_ptr().add(ex * u_eb),
                    dst_ptr.add(g_eb),
                    u_eb,
                );
                std::ptr::copy_nonoverlapping(
                    d_src.as_ptr().add(ex * d_eb),
                    dst_ptr.add(g_eb + u_eb),
                    d_eb,
                );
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

        let stg_slice = unsafe {
            std::slice::from_raw_parts(q_base as *const u8, total_bytes)
        };
        unsafe {
            cold.h2d_stream
                .copy_htod_raw(layout.slot_addrs[slot] as *mut u8, stg_slice)?;
        }
        cold.h2d_ev[slot].record(&cold.h2d_stream)?;
        cold.slot_used[slot] = true;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_cold_moe_chunk(
        k: &HipKernels,
        stream: &HipStream,
        cold_moe: &mut ColdMoeGpu,
        layout: &ColdMoeChunkLayout,
        cpu_moe: &CpuMoeRef,
        cptrs: &ColdMoeScratchPtrs,
        hp: &Qwen4ExpHyperParams,
        nt: usize,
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
            k.moe_gate_up_bucketed(
                stream,
                g_ptr,
                exp_bytes,
                u_ptr,
                exp_bytes,
                cptrs.act_slots,
                cptrs.bkt_offs,
                cptrs.bkt_assigns,
                cptrs.d_n_act,
                cptrs.cur,
                cptrs.qkv_or_qfull,
                n_embd,
                n_ff,
                top_k,
                cpu_moe.qt_gate,
                cpu_moe.qt_up,
                max_buckets,
                i32::MAX,
            )?;
            k.moe_down_bucketed_atomic(
                stream,
                d_ptr,
                exp_bytes,
                cptrs.act_slots,
                cptrs.bkt_offs,
                cptrs.bkt_assigns,
                cptrs.d_n_act,
                cptrs.top_wts,
                cptrs.qkv_or_qfull,
                cptrs.moe_out,
                n_embd,
                n_ff,
                top_k,
                cpu_moe.qt_down,
                max_buckets,
                i32::MAX,
            )?;
        } else if min_f >= wmma_min_m as usize {
            k.moe_wmma_gate_up_bucketed(
                stream,
                g_ptr,
                exp_bytes,
                u_ptr,
                exp_bytes,
                cptrs.act_slots,
                cptrs.bkt_offs,
                cptrs.bkt_assigns,
                cptrs.d_n_act,
                cptrs.cur,
                cptrs.qkv_or_qfull,
                n_embd,
                n_ff,
                top_k,
                cpu_moe.qt_gate,
                cpu_moe.qt_up,
                max_buckets,
                1,
                (max_f as u32).max(1),
            )?;
            k.moe_wmma_down_bucketed_atomic(
                stream,
                d_ptr,
                exp_bytes,
                cptrs.act_slots,
                cptrs.bkt_offs,
                cptrs.bkt_assigns,
                cptrs.d_n_act,
                cptrs.top_wts,
                cptrs.qkv_or_qfull,
                cptrs.moe_out,
                n_embd,
                n_ff,
                top_k,
                cpu_moe.qt_down,
                max_buckets,
                1,
                (max_f as u32).max(1),
            )?;
        } else {
            k.moe_gate_up_bucketed(
                stream,
                g_ptr,
                exp_bytes,
                u_ptr,
                exp_bytes,
                cptrs.act_slots,
                cptrs.bkt_offs,
                cptrs.bkt_assigns,
                cptrs.d_n_act,
                cptrs.cur,
                cptrs.qkv_or_qfull,
                n_embd,
                n_ff,
                top_k,
                cpu_moe.qt_gate,
                cpu_moe.qt_up,
                max_buckets,
                simt_max_m,
            )?;
            k.moe_wmma_gate_up_bucketed(
                stream,
                g_ptr,
                exp_bytes,
                u_ptr,
                exp_bytes,
                cptrs.act_slots,
                cptrs.bkt_offs,
                cptrs.bkt_assigns,
                cptrs.d_n_act,
                cptrs.cur,
                cptrs.qkv_or_qfull,
                n_embd,
                n_ff,
                top_k,
                cpu_moe.qt_gate,
                cpu_moe.qt_up,
                max_buckets,
                wmma_min_m,
                (max_f as u32).max(1),
            )?;
            k.moe_down_bucketed_atomic(
                stream,
                d_ptr,
                exp_bytes,
                cptrs.act_slots,
                cptrs.bkt_offs,
                cptrs.bkt_assigns,
                cptrs.d_n_act,
                cptrs.top_wts,
                cptrs.qkv_or_qfull,
                cptrs.moe_out,
                n_embd,
                n_ff,
                top_k,
                cpu_moe.qt_down,
                max_buckets,
                simt_max_m,
            )?;
            k.moe_wmma_down_bucketed_atomic(
                stream,
                d_ptr,
                exp_bytes,
                cptrs.act_slots,
                cptrs.bkt_offs,
                cptrs.bkt_assigns,
                cptrs.d_n_act,
                cptrs.top_wts,
                cptrs.qkv_or_qfull,
                cptrs.moe_out,
                n_embd,
                n_ff,
                top_k,
                cpu_moe.qt_down,
                max_buckets,
                wmma_min_m,
                (max_f as u32).max(1),
            )?;
        }
        cold_moe.comp_ev[slot].record(stream)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn prime_and_enqueue_cold_moe_prefix(
        k: &HipKernels,
        stream: &HipStream,
        cold_moe: &mut ColdMoeGpu,
        gdn_snaps_ptr: *mut u8,
        staging: &mut PinnedHostBuffer<u8>,
        cpu_moe: &CpuMoeRef,
        cptrs: &ColdMoeScratchPtrs,
        cpu_pool: &PinnedPool,
        hp: &Qwen4ExpHyperParams,
        nt: usize,
        missed_experts: &[usize],
        miss_freq: Option<&[u16; 512]>,
        max_pre_prime: usize,
    ) -> Result<(ColdMoeChunkLayout, usize), ModelError> {
        let layout =
            ColdMoeChunkLayout::build(cold_moe, gdn_snaps_ptr, staging, cpu_moe, cptrs, hp);
        let chunks: Vec<&[usize]> = missed_experts.chunks(layout.layer_batch_exps).collect();
        let pre_prime = chunks.len().min(max_pre_prime);
        for (p, chunk) in chunks.iter().take(pre_prime).enumerate() {
            let slot = p & (COLD_MOE_SLOTS - 1);
            Self::prime_cold_moe_chunk(
                &layout,
                chunk,
                slot,
                cold_moe,
                staging,
                cpu_moe,
                Some(cpu_pool),
            )?;
            Self::enqueue_cold_moe_chunk(
                k, stream, cold_moe, &layout, cpu_moe, cptrs, hp, nt, chunk, slot, miss_freq,
            )?;
        }
        Ok((layout, pre_prime))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_cold_moe_chunks_with_ptrs(
        k: &HipKernels,
        stream: &HipStream,
        cold_moe: &mut ColdMoeGpu,
        layout: &ColdMoeChunkLayout,
        staging: &mut PinnedHostBuffer<u8>,
        cpu_moe: &CpuMoeRef,
        cptrs: &ColdMoeScratchPtrs,
        cpu_pool: Option<&PinnedPool>,
        hp: &Qwen4ExpHyperParams,
        nt: usize,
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
            Self::prime_cold_moe_chunk(
                layout,
                chunk,
                p & (COLD_MOE_SLOTS - 1),
                cold_moe,
                staging,
                cpu_moe,
                cpu_pool,
            )?;
        }

        for (ci, chunk) in chunks.iter().enumerate() {
            let next_ci = ci + eff_pre_prime;
            if next_ci < chunks.len() {
                Self::prime_cold_moe_chunk(
                    layout,
                    chunks[next_ci],
                    next_ci & (COLD_MOE_SLOTS - 1),
                    cold_moe,
                    staging,
                    cpu_moe,
                    cpu_pool,
                )?;
            }
            let cur = ci & (COLD_MOE_SLOTS - 1);
            Self::enqueue_cold_moe_chunk(
                k, stream, cold_moe, layout, cpu_moe, cptrs, hp, nt, chunk, cur, miss_freq,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_cold_moe_batches(
        k: &HipKernels,
        stream: &HipStream,
        cold_moe: &mut ColdMoeGpu,
        gdn_snaps_ptr: *mut u8,
        staging: &mut PinnedHostBuffer<u8>,
        cpu_moe: &CpuMoeRef,
        scratch: &mut ScratchBuffers,
        cpu_pool: &PinnedPool,
        hp: &Qwen4ExpHyperParams,
        nt: usize,
        missed_experts: &[usize],
        miss_freq: Option<&[u16; 512]>,
        use_pool_pack: bool,
    ) -> Result<(), ModelError> {
        if missed_experts.is_empty() {
            return Ok(());
        }
        let cptrs = ColdMoeScratchPtrs::from_scratch(scratch);
        let layout =
            ColdMoeChunkLayout::build(cold_moe, gdn_snaps_ptr, staging, cpu_moe, &cptrs, hp);
        Self::run_cold_moe_chunks_with_ptrs(
            k,
            stream,
            cold_moe,
            &layout,
            staging,
            cpu_moe,
            &cptrs,
            if use_pool_pack { Some(cpu_pool) } else { None },
            hp,
            nt,
            missed_experts,
            miss_freq,
            2,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn page_missed_experts(
        stream: &HipStream,
        gpu_moe: &mut GpuMoeWeights,
        cpu_moe: &CpuMoeRef,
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
                    std::ptr::copy_nonoverlapping(
                        (u_ptr as *const u8).add(ex * u_eb),
                        base_ptr.add(g_eb),
                        u_eb,
                    );
                    std::ptr::copy_nonoverlapping(
                        (d_ptr as *const u8).add(ex * d_eb),
                        base_ptr.add(g_eb + u_eb),
                        d_eb,
                    );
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
                gpu_moe
                    .gate
                    .buf
                    .copy_chunk_from_host(victim * g_eb, &stg[base..base + g_eb], stream)?;
                gpu_moe.up.buf.copy_chunk_from_host(
                    victim * u_eb,
                    &stg[base + g_eb..base + g_eb + u_eb],
                    stream,
                )?;
                gpu_moe.down.buf.copy_chunk_from_host(
                    victim * d_eb,
                    &stg[base + g_eb + u_eb..base + exp_total],
                    stream,
                )?;
            }
        }
        gpu_moe
            .exp_to_slot
            .copy_from_host(&gpu_moe.exp_to_slot_host, stream)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn page_missed_experts_cursor(
        stream: &HipStream,
        gpu_moe: &mut GpuMoeWeights,
        cpu_moe: &CpuMoeRef,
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
                    std::ptr::copy_nonoverlapping(
                        u_ptr.add(ex * u_eb),
                        dst.as_mut_ptr().add(g_eb),
                        u_eb,
                    );
                    std::ptr::copy_nonoverlapping(
                        d_ptr.add(ex * d_eb),
                        dst.as_mut_ptr().add(g_eb + u_eb),
                        d_eb,
                    );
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
            gpu_moe
                .gate
                .buf
                .copy_chunk_from_host(victim * g_eb, &stg[off..off + g_eb], stream)?;
            gpu_moe.up.buf.copy_chunk_from_host(
                victim * u_eb,
                &stg[off + g_eb..off + g_eb + u_eb],
                stream,
            )?;
            gpu_moe.down.buf.copy_chunk_from_host(
                victim * d_eb,
                &stg[off + g_eb + u_eb..off + exp_total],
                stream,
            )?;
        }
        gpu_moe
            .exp_to_slot
            .copy_from_host(&gpu_moe.exp_to_slot_host, stream)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_hybrid_moe_layer(
        k: &HipKernels,
        stream: &HipStream,
        d2h_ev: &HipEvent,
        il: usize,
        layer: &mut LayerWeights,
        cold_moe: &mut ColdMoeGpu,
        gdn_snaps_ptr: *mut u8,
        staging: &mut PinnedHostBuffer<u8>,
        scratch: &mut ScratchBuffers,
        cpu_pool: &PinnedPool,
        all_cpu_e2s: &[i32],
        hp: &Qwen4ExpHyperParams,
        nt: usize,
        cur_d2h_avail: bool,
        allow_decode_promo: bool,
        staging_cursor: &mut usize,
        stat_lookups: &mut u64,
        stat_hits: &mut u64,
        mut calib: Option<&mut CalibStats>,
    ) -> Result<(), ModelError> {
        let nt_u = nt as u32;
        let nt_i = nt as i32;
        let n_embd = hp.n_embd as i32;
        let n_ff = hp.n_ff_exp as i32;
        let top_k = hp.expert_used_count as i32;
        let layer_n_exp = layer.ffn_gate_inp.ne1;
        let n_exp = layer_n_exp as i32;

        k.gemm_quant(
            stream,
            layer.ffn_gate_inp.as_u8_ptr(),
            scratch.cur.as_ptr(),
            scratch.router_logits.as_mut_ptr(),
            layer.ffn_gate_inp.ne1 as i32,
            layer.ffn_gate_inp.ne0 as i32,
            layer.ffn_gate_inp.qt,
            nt_u,
        )?;
        let cur_len = nt * hp.n_embd;
        let topk_len = nt * hp.expert_used_count;
        let small_cpu_path = nt <= CPU_MOE_MAX_T;
        let fused_pack = layer.gpu_moe.is_some()
            && calib.is_none()
            && nt <= 16
            && layer_n_exp <= 512
            && hp.expert_used_count <= 16;

        if !fused_pack {
            k.moe_topk_softmax(
                stream,
                scratch.router_logits.as_ptr(),
                scratch.top_idx.as_mut_ptr(),
                scratch.top_wts.as_mut_ptr(),
                n_exp,
                top_k,
                nt_u,
            )?;
        }

        if let Some(gpu_moe) = &mut layer.gpu_moe {
            let max_buckets = gpu_moe.slot_to_exp.len().min(topk_len) as u32;
            let n_exp_u = layer_n_exp.min(512);
            let all_gpu = calib.is_none() && gpu_moe.slot_to_exp.len() >= layer_n_exp;

            if small_cpu_path {
                if fused_pack {
                    k.moe_topk_buckets_pack(
                        stream,
                        scratch.router_logits.as_ptr(),
                        gpu_moe.exp_to_slot.as_ptr(),
                        scratch.top_idx.as_mut_ptr(),
                        scratch.top_wts.as_mut_ptr(),
                        scratch.act_slots.as_mut_ptr(),
                        scratch.bkt_offs.as_mut_ptr(),
                        scratch.bkt_assigns.as_mut_ptr(),
                        scratch.d_n_act.as_mut_ptr(),
                        scratch.d_miss.as_mut_ptr(),
                        if all_gpu {
                            std::ptr::null_mut()
                        } else {
                            scratch.h_moe_xfer.as_mut_ptr()
                        },
                        n_exp,
                        top_k,
                        nt_i,
                    )?;
                } else {
                    // Regime B (17..=64 prefill): idempotently promote repeated prompt domain experts BEFORE MoE eval.
                    if !all_gpu && nt > 16 && calib.is_none() {
                        scratch.top_idx.copy_slice_to_host(
                            0,
                            &mut scratch.h_top_idx.as_mut_slice()[..topk_len],
                            stream,
                        )?;
                        d2h_ev.record(stream)?;
                        d2h_ev.synchronize()?;

                        gpu_moe.cur_stamp += 1;
                        let stamp = gpu_moe.cur_stamp;
                        let mut unique_hit_slots = 0usize;
                        let mut miss_freq = [0u16; 512];
                        let mut cand = Vec::with_capacity(64);
                        for &ex_i in &scratch.h_top_idx.as_slice()[..topk_len] {
                            if ex_i >= 0 && (ex_i as usize) < n_exp_u {
                                let ex = ex_i as usize;
                                let slot = gpu_moe.exp_to_slot_host[ex];
                                if slot >= 0 {
                                    let s = slot as usize;
                                    if gpu_moe.slot_stamp[s] != stamp {
                                        gpu_moe.slot_stamp[s] = stamp;
                                        unique_hit_slots += 1;
                                        if gpu_moe.slot_ref[s] < 3 {
                                            gpu_moe.slot_ref[s] += 1;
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
                        let avail = gpu_moe.slot_to_exp.len().saturating_sub(unique_hit_slots);
                        let promo: Vec<usize> = cand
                            .into_iter()
                            .filter(|&ex| miss_freq[ex] >= 2)
                            .take(avail)
                            .collect();
                        if !promo.is_empty() {
                            cold_moe.sync_h2d()?;
                            Self::page_missed_experts(
                                stream,
                                gpu_moe,
                                &layer.cpu_moe,
                                staging,
                                cpu_pool,
                                &promo,
                            )?;
                        }
                    }

                    // Regime A & B unified execution: queue GPU MoE + Shared Expert behind direct pinned D2H write!
                    k.moe_build_buckets(
                        stream,
                        scratch.top_idx.as_ptr(),
                        gpu_moe.exp_to_slot.as_ptr(),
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
                    }
                }
                if !all_gpu {
                    d2h_ev.record(stream)?;
                }

                k.moe_gate_up_bucketed(
                    stream,
                    gpu_moe.gate.as_u8_ptr(),
                    gpu_moe.gate_exp_stride,
                    gpu_moe.up.as_u8_ptr(),
                    gpu_moe.up_exp_stride,
                    scratch.act_slots.as_ptr(),
                    scratch.bkt_offs.as_ptr(),
                    scratch.bkt_assigns.as_ptr(),
                    scratch.d_n_act.as_ptr(),
                    scratch.cur.as_ptr(),
                    scratch.qkv_or_qfull.as_mut_ptr(),
                    n_embd,
                    n_ff,
                    top_k,
                    gpu_moe.gate.qt,
                    gpu_moe.up.qt,
                    max_buckets,
                    i32::MAX,
                )?;
                k.moe_down_bucketed_write(
                    stream,
                    gpu_moe.down.as_u8_ptr(),
                    gpu_moe.down_exp_stride,
                    scratch.act_slots.as_ptr(),
                    scratch.bkt_offs.as_ptr(),
                    scratch.bkt_assigns.as_ptr(),
                    scratch.d_n_act.as_ptr(),
                    scratch.top_wts.as_ptr(),
                    scratch.qkv_or_qfull.as_ptr(),
                    scratch.moe_out_tmp.as_mut_ptr(),
                    n_embd,
                    n_ff,
                    gpu_moe.down.qt,
                    max_buckets,
                )?;
                k.moe_reduce_topk(
                    stream,
                    scratch.moe_out_tmp.as_ptr(),
                    scratch.top_idx.as_ptr(),
                    gpu_moe.exp_to_slot.as_ptr(),
                    scratch.moe_out.as_mut_ptr(),
                    n_embd,
                    top_k,
                    nt_u,
                )?;
                let shexp_g_ptr = scratch.xn.as_mut_ptr();
                let shexp_u_ptr = unsafe { shexp_g_ptr.add(nt * hp.n_ff_shexp) };
                let shexp_o_ptr = scratch.hc_gate.as_mut_ptr();
                run_shared_expert(
                    k,
                    stream,
                    &layer.ffn_gate_shexp,
                    &layer.ffn_up_shexp,
                    &layer.ffn_down_shexp,
                    &layer.ffn_gate_inp_shexp,
                    &scratch.cur,
                    shexp_g_ptr,
                    shexp_u_ptr,
                    shexp_o_ptr,
                    &mut scratch.shexp_gate,
                    &mut scratch.moe_out,
                    n_embd,
                    nt_i,
                )?;

                if all_gpu {
                    *stat_lookups += topk_len as u64;
                    *stat_hits += topk_len as u64;
                } else {
                    d2h_ev.synchronize()?;

                    let h_u32 = scratch.h_moe_xfer.as_slice();
                    let miss_count = (h_u32[0] as i32).max(0) as usize;
                    let h_top_idx = unsafe {
                        std::slice::from_raw_parts(h_u32[1..].as_ptr() as *const i32, topk_len)
                    };
                    let h_top_wts = unsafe {
                        std::slice::from_raw_parts(
                            h_u32[1 + topk_len..].as_ptr() as *const f32,
                            topk_len,
                        )
                    };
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
                        gpu_moe.cur_stamp += 1;
                        let stamp = gpu_moe.cur_stamp;
                        for &ex_i in h_top_idx {
                            if ex_i >= 0 && (ex_i as usize) < n_exp_u {
                                let slot = gpu_moe.exp_to_slot_host[ex_i as usize];
                                if slot >= 0 {
                                    let s = slot as usize;
                                    if gpu_moe.slot_stamp[s] != stamp {
                                        gpu_moe.slot_stamp[s] = stamp;
                                        if gpu_moe.slot_ref[s] < 3 {
                                            gpu_moe.slot_ref[s] += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    *stat_lookups += topk_len as u64;
                    *stat_hits += topk_len.saturating_sub(miss_count) as u64;

                    if miss_count > 0 {
                        let cpu_moe = &layer.cpu_moe;
                        let n_eval = moe_ffn_cpu_missed_ext(
                            h_cur,
                            h_top_idx,
                            h_top_wts,
                            &gpu_moe.exp_to_slot_host,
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
                        );
                        if n_eval > 0 {
                            k.add(
                                stream,
                                scratch.moe_out.as_ptr(),
                                scratch.h_cpu_moe[il & 1].as_ptr(),
                                scratch.moe_out.as_mut_ptr(),
                                cur_len as i32,
                            )?;
                        }

                        // Adaptive decode-time MoE promotion (`nt <= 16`): promote recurring hot session
                        // experts (e.g. `<think>`, `<tool_call>`, language-specific experts) into VRAM
                        // once seen >= 3 times during decode so long interactive sessions converge to >90% hit rate.
                        if allow_decode_promo
                            && nt <= 16
                            && calib.is_none()
                            && gpu_moe.slot_to_exp.len() >= 64
                        {
                            gpu_moe.decode_steps += 1;
                            if (gpu_moe.decode_steps & 255) == 0 {
                                for c in &mut gpu_moe.miss_hits {
                                    *c >>= 1;
                                }
                            }
                            let mut step_seen = [0u64; 8];
                            let mut promo: Vec<usize> = Vec::new();
                            for &ex_i in h_top_idx {
                                if ex_i >= 0 && (ex_i as usize) < n_exp_u {
                                    let ex = ex_i as usize;
                                    if gpu_moe.exp_to_slot_host[ex] < 0 {
                                        let w = ex >> 6;
                                        let bit = 1u64 << (ex & 63);
                                        if (step_seen[w] & bit) == 0 {
                                            step_seen[w] |= bit;
                                            let hits = gpu_moe.miss_hits[ex].saturating_add(1);
                                            gpu_moe.miss_hits[ex] = hits;
                                            if hits >= 4 && promo.len() < 2 {
                                                gpu_moe.miss_hits[ex] = 0;
                                                promo.push(ex);
                                            }
                                        }
                                    }
                                }
                            }
                            if !promo.is_empty() {
                                cold_moe.sync_h2d()?;
                                Self::page_missed_experts_cursor(
                                    stream,
                                    gpu_moe,
                                    &layer.cpu_moe,
                                    staging,
                                    staging_cursor,
                                    &promo,
                                )?;
                            }
                        }
                    }
                }
            } else {
                // Regime C (nt > 64): promote freq >= 2 domain experts upfront for nt <= 256;
                // exact Resident MoE grid sizing + 16-slot ColdMoeGpu + bounded sparse CPU tail overlap.
                let mut did_promote = false;
                let mut miss_freq = [0u16; 512];
                let mut res_freq = [0u16; 512];
                let mut res_n_active = 0usize;
                let mut res_max_m = 0usize;
                let mut missed_vec: Option<Vec<usize>> = None;

                if !all_gpu && nt <= 256 && calib.is_none() {
                    scratch.top_idx.copy_slice_to_host(
                        0,
                        &mut scratch.h_top_idx.as_mut_slice()[..topk_len],
                        stream,
                    )?;
                    d2h_ev.record(stream)?;
                    d2h_ev.synchronize()?;

                    let k_res = gpu_moe.slot_to_exp.len();
                    gpu_moe.cur_stamp += 1;
                    let stamp = gpu_moe.cur_stamp;
                    let mut missed = Vec::with_capacity(n_exp_u);
                    let mut miss_count = 0usize;
                    let mut unique_hit_slots = 0usize;
                    for &ex_i in &scratch.h_top_idx.as_slice()[..topk_len] {
                        if ex_i >= 0 && (ex_i as usize) < n_exp_u {
                            let ex = ex_i as usize;
                            let slot = gpu_moe.exp_to_slot_host[ex];
                            if slot < 0 {
                                miss_count += 1;
                                if miss_freq[ex] == 0 {
                                    missed.push(ex);
                                }
                                miss_freq[ex] = miss_freq[ex].saturating_add(1);
                            } else {
                                let s = slot as usize;
                                if gpu_moe.slot_stamp[s] != stamp {
                                    gpu_moe.slot_stamp[s] = stamp;
                                    unique_hit_slots += 1;
                                    if gpu_moe.slot_ref[s] < 3 {
                                        gpu_moe.slot_ref[s] += 1;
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
                    let promo_exps: Vec<usize> =
                        promote.into_iter().take(24.min(avail)).map(|(_, e)| e).collect();
                    if !promo_exps.is_empty() {
                        cold_moe.sync_h2d()?;
                        Self::page_missed_experts(
                            stream,
                            gpu_moe,
                            &layer.cpu_moe,
                            staging,
                            cpu_pool,
                            &promo_exps,
                        )?;
                        // Record event so ColdMoeGpu won't overwrite staging before these H2Ds finish.
                        d2h_ev.record(stream)?;
                        did_promote = true;
                        let promoted_hits: usize = promo_exps
                            .iter()
                            .map(|&ex| miss_freq[ex] as usize)
                            .sum();
                        miss_count = miss_count.saturating_sub(promoted_hits);
                        for &ex in &promo_exps {
                            res_n_active += 1;
                            res_max_m = res_max_m.max(miss_freq[ex] as usize);
                        }
                        missed.retain(|&ex| gpu_moe.exp_to_slot_host[ex] < 0);
                    }
                    *stat_lookups += topk_len as u64;
                    *stat_hits += topk_len.saturating_sub(miss_count) as u64;
                    missed_vec = Some(missed);
                }

                k.moe_build_buckets(
                    stream,
                    scratch.top_idx.as_ptr(),
                    gpu_moe.exp_to_slot.as_ptr(),
                    scratch.act_slots.as_mut_ptr(),
                    scratch.bkt_offs.as_mut_ptr(),
                    scratch.bkt_assigns.as_mut_ptr(),
                    scratch.d_n_act.as_mut_ptr(),
                    scratch.d_miss.as_mut_ptr(),
                    topk_len as i32,
                    n_exp,
                )?;
                if !all_gpu && missed_vec.is_none() {
                    scratch.top_idx.copy_slice_to_host(
                        0,
                        &mut scratch.h_top_idx.as_mut_slice()[..topk_len],
                        stream,
                    )?;
                    if calib.is_some() || cur_d2h_avail {
                        scratch.top_wts.copy_slice_to_host(
                            0,
                            &mut scratch.h_top_wts.as_mut_slice()[..topk_len],
                            stream,
                        )?;
                    }
                    d2h_ev.record(stream)?;
                }

                // Keep GPU busy zeroing `moe_out` + running `SharedExpert` while CPU waits on `d2h_ev` and scans `top_idx`.
                scratch.moe_out.zero_async(stream)?;
                let shexp_g_ptr = scratch.xn.as_mut_ptr();
                let shexp_u_ptr = unsafe { shexp_g_ptr.add(nt * hp.n_ff_shexp) };
                let shexp_o_ptr = scratch.hc_gate.as_mut_ptr();
                run_shared_expert(
                    k,
                    stream,
                    &layer.ffn_gate_shexp,
                    &layer.ffn_up_shexp,
                    &layer.ffn_down_shexp,
                    &layer.ffn_gate_inp_shexp,
                    &scratch.cur,
                    shexp_g_ptr,
                    shexp_u_ptr,
                    shexp_o_ptr,
                    &mut scratch.shexp_gate,
                    &mut scratch.moe_out,
                    n_embd,
                    nt_i,
                )?;

                let mut missed = if all_gpu {
                    res_n_active = max_buckets as usize;
                    res_max_m = nt;
                    *stat_lookups += topk_len as u64;
                    *stat_hits += topk_len as u64;
                    Vec::new()
                } else if let Some(m) = missed_vec {
                    m
                } else {
                    d2h_ev.synchronize()?;

                    if let Some(cal) = calib.as_deref_mut()
                        && il < cal.counts.len()
                    {
                        let tk_u = hp.expert_used_count.max(1);
                        let wts = &scratch.h_top_wts.as_slice()[..topk_len];
                        for (i, &ex_i) in scratch.h_top_idx.as_slice()[..topk_len].iter().enumerate()
                        {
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
                            if gpu_moe.exp_to_slot_host[ex] < 0 {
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
                    k.moe_gate_up_bucketed(
                        stream,
                        gpu_moe.gate.as_u8_ptr(),
                        gpu_moe.gate_exp_stride,
                        gpu_moe.up.as_u8_ptr(),
                        gpu_moe.up_exp_stride,
                        scratch.act_slots.as_ptr(),
                        scratch.bkt_offs.as_ptr(),
                        scratch.bkt_assigns.as_ptr(),
                        scratch.d_n_act.as_ptr(),
                        scratch.cur.as_ptr(),
                        scratch.qkv_or_qfull.as_mut_ptr(),
                        n_embd,
                        n_ff,
                        top_k,
                        gpu_moe.gate.qt,
                        gpu_moe.up.qt,
                        res_buckets,
                        simt_max_m,
                    )?;
                    k.moe_wmma_gate_up_bucketed(
                        stream,
                        gpu_moe.gate.as_u8_ptr(),
                        gpu_moe.gate_exp_stride,
                        gpu_moe.up.as_u8_ptr(),
                        gpu_moe.up_exp_stride,
                        scratch.act_slots.as_ptr(),
                        scratch.bkt_offs.as_ptr(),
                        scratch.bkt_assigns.as_ptr(),
                        scratch.d_n_act.as_ptr(),
                        scratch.cur.as_ptr(),
                        scratch.qkv_or_qfull.as_mut_ptr(),
                        n_embd,
                        n_ff,
                        top_k,
                        gpu_moe.gate.qt,
                        gpu_moe.up.qt,
                        res_buckets,
                        wmma_min_m,
                        res_max_m_u,
                    )?;
                    let bf16_need_bytes = nt * hp.expert_used_count * hp.n_embd * 2;
                    let use_bf16_reduce = all_gpu
                        && bf16_need_bytes <= scratch.conv_out.byte_len()
                        && HipKernels::supports_moe_down_bf16_reduce(gpu_moe.down.qt, n_ff);
                    if use_bf16_reduce {
                        k.moe_down_prefill_bf16_reduce(
                            stream,
                            gpu_moe.down.as_u8_ptr(),
                            gpu_moe.down_exp_stride,
                            scratch.act_slots.as_ptr(),
                            scratch.bkt_offs.as_ptr(),
                            scratch.bkt_assigns.as_ptr(),
                            scratch.d_n_act.as_ptr(),
                            scratch.top_wts.as_ptr(),
                            scratch.qkv_or_qfull.as_ptr(),
                            scratch.conv_out.as_mut_ptr() as *mut u16,
                            scratch.moe_out.as_mut_ptr(),
                            n_embd,
                            n_ff,
                            top_k,
                            gpu_moe.down.qt,
                            res_buckets,
                            simt_max_m,
                            wmma_min_m,
                            res_max_m_u,
                            nt_u,
                        )?;
                    } else {
                        k.moe_down_bucketed_atomic(
                            stream,
                            gpu_moe.down.as_u8_ptr(),
                            gpu_moe.down_exp_stride,
                            scratch.act_slots.as_ptr(),
                            scratch.bkt_offs.as_ptr(),
                            scratch.bkt_assigns.as_ptr(),
                            scratch.d_n_act.as_ptr(),
                            scratch.top_wts.as_ptr(),
                            scratch.qkv_or_qfull.as_ptr(),
                            scratch.moe_out.as_mut_ptr(),
                            n_embd,
                            n_ff,
                            top_k,
                            gpu_moe.down.qt,
                            res_buckets,
                            simt_max_m,
                        )?;
                        k.moe_wmma_down_bucketed_atomic(
                            stream,
                            gpu_moe.down.as_u8_ptr(),
                            gpu_moe.down_exp_stride,
                            scratch.act_slots.as_ptr(),
                            scratch.bkt_offs.as_ptr(),
                            scratch.bkt_assigns.as_ptr(),
                            scratch.d_n_act.as_ptr(),
                            scratch.top_wts.as_ptr(),
                            scratch.qkv_or_qfull.as_ptr(),
                            scratch.moe_out.as_mut_ptr(),
                            n_embd,
                            n_ff,
                            top_k,
                            gpu_moe.down.qt,
                            res_buckets,
                            wmma_min_m,
                            res_max_m_u,
                        )?;
                    }
                }

                if !missed.is_empty() {
                    missed.sort_by(|&a, &b| miss_freq[b].cmp(&miss_freq[a]).then_with(|| a.cmp(&b)));
                    let mut is_cpu_exp = [false; 512];
                    let mut cpu_exp_cnt = 0usize;
                    let mut cpu_pair_sum = 0usize;
                    if cur_d2h_avail && missed.len() > 36 {
                        while missed.len() > 36 && cpu_exp_cnt < 96 {
                            let tail_ex = *missed.last().unwrap();
                            let mf = miss_freq[tail_ex] as usize;
                            if mf <= 5 && cpu_pair_sum + mf <= 190 {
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
                        let cptrs = ColdMoeScratchPtrs::from_scratch(scratch);
                        let primed = if !missed.is_empty() {
                            Some(Self::prime_and_enqueue_cold_moe_prefix(
                                k,
                                stream,
                                cold_moe,
                                gdn_snaps_ptr,
                                staging,
                                &layer.cpu_moe,
                                &cptrs,
                                cpu_pool,
                                hp,
                                nt,
                                &missed,
                                Some(&miss_freq),
                                2,
                            )?)
                        } else {
                            None
                        };
                        cold_moe.cur_d2h_ev.synchronize()?;
                        let cpu_moe = &layer.cpu_moe;
                        let ScratchBuffers {
                            h_cur,
                            h_top_idx,
                            h_top_wts,
                            h_sparse_toks,
                            h_sparse_out,
                            ..
                        } = scratch;
                        let (n_act_rows, host_res) = airig_cpu::moe_ffn_cpu_sparse_compact_with_host(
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
                            || -> Result<(), ModelError> {
                                if let Some((ref layout, pre_prime)) = primed {
                                    let chunks: Vec<&[usize]> =
                                        missed.chunks(layout.layer_batch_exps).collect();
                                    for (ci, chunk) in chunks.iter().enumerate().skip(pre_prime) {
                                        let slot = ci & (COLD_MOE_SLOTS - 1);
                                        Self::prime_cold_moe_chunk(
                                            layout,
                                            chunk,
                                            slot,
                                            cold_moe,
                                            staging,
                                            cpu_moe,
                                            None,
                                        )?;
                                        Self::enqueue_cold_moe_chunk(
                                            k,
                                            stream,
                                            cold_moe,
                                            layout,
                                            cpu_moe,
                                            &cptrs,
                                            hp,
                                            nt,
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
                                cptrs.moe_out,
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
                        Self::run_cold_moe_batches(
                            k,
                            stream,
                            cold_moe,
                            gdn_snaps_ptr,
                            staging,
                            &layer.cpu_moe,
                            scratch,
                            cpu_pool,
                            hp,
                            nt,
                            &missed,
                            Some(&miss_freq),
                            true,
                        )?;
                    }
                }
            }
        } else {
            // Fallback if `max_gpu_moe_layers == Some(0)`
            if small_cpu_path {
                k.moe_pack_meta_d2h(
                    stream,
                    scratch.d_miss.as_ptr(),
                    scratch.top_idx.as_ptr(),
                    scratch.top_wts.as_ptr(),
                    scratch.h_moe_xfer.as_mut_ptr(),
                    topk_len as i32,
                )?;
            } else {
                scratch.top_idx.copy_slice_to_host(
                    0,
                    &mut scratch.h_top_idx.as_mut_slice()[..topk_len],
                    stream,
                )?;
            }
            d2h_ev.record(stream)?;

            scratch.moe_out.zero_async(stream)?;
            let shexp_g_ptr = scratch.xn.as_mut_ptr();
            let shexp_u_ptr = unsafe { shexp_g_ptr.add(nt * hp.n_ff_shexp) };
            let shexp_o_ptr = scratch.hc_gate.as_mut_ptr();
            run_shared_expert(
                k,
                stream,
                &layer.ffn_gate_shexp,
                &layer.ffn_up_shexp,
                &layer.ffn_down_shexp,
                &layer.ffn_gate_inp_shexp,
                &scratch.cur,
                shexp_g_ptr,
                shexp_u_ptr,
                shexp_o_ptr,
                &mut scratch.shexp_gate,
                &mut scratch.moe_out,
                n_embd,
                nt_i,
            )?;

            d2h_ev.synchronize()?;
            *stat_lookups += topk_len as u64;

            if small_cpu_path {
                let h_u32 = scratch.h_moe_xfer.as_slice();
                let h_top_idx = unsafe {
                    std::slice::from_raw_parts(h_u32[1..].as_ptr() as *const i32, topk_len)
                };
                let h_top_wts = unsafe {
                    std::slice::from_raw_parts(
                        h_u32[1 + topk_len..].as_ptr() as *const f32,
                        topk_len,
                    )
                };
                let h_cur = &scratch.h_cur.as_slice()[..cur_len];
                let cpu_moe = &layer.cpu_moe;
                moe_ffn_cpu_missed_ext(
                    h_cur,
                    h_top_idx,
                    h_top_wts,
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
                );
                k.add(
                    stream,
                    scratch.moe_out.as_ptr(),
                    scratch.h_cpu_moe[il & 1].as_ptr(),
                    scratch.moe_out.as_mut_ptr(),
                    cur_len as i32,
                )?;
            } else {
                let cap = hp.expert_count.min(1024);
                let mut seen = [false; 1024];
                let mut missed = Vec::with_capacity(cap);
                for &ex_i in &scratch.h_top_idx.as_slice()[..topk_len] {
                    if ex_i >= 0 && (ex_i as usize) < cap {
                        let ex = ex_i as usize;
                        if !seen[ex] {
                            seen[ex] = true;
                            missed.push(ex);
                        }
                    }
                }
                if !missed.is_empty() {
                    missed.sort_unstable();
                    Self::run_cold_moe_batches(
                        k,
                        stream,
                        cold_moe,
                        gdn_snaps_ptr,
                        staging,
                        &layer.cpu_moe,
                        scratch,
                        cpu_pool,
                        hp,
                        nt,
                        &missed,
                        None,
                        true,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Evaluate the final HC mixer for the trailing `n_out` rows of `scratch.res_hc`,
    /// writing normalized embeddings `[n_out, n_embd]` into `scratch.cur`.
    fn compute_tail_output_cur(&mut self, nt: usize, n_out: usize) -> Result<(), ModelError> {
        let k = &self.kernels;
        let stream = &self.stream;
        let n_embd = self.hp.n_embd as i32;
        let hc = self.hp.hc_count as i32;
        let eps = self.hp.rms_eps;
        let n_out_i = n_out as i32;
        let n_out_u = n_out as u32;

        let tail_ptr = unsafe {
            self.scratch
                .res_hc
                .as_ptr()
                .add((nt - n_out) * self.hp.hc_count * self.hp.n_embd)
        };
        k.rmsnorm_grouped(
            stream,
            tail_ptr,
            self.output_hc_norm.as_f32_ptr(),
            self.scratch.xn.as_mut_ptr(),
            (n_out * self.hp.hc_count) as u32,
            n_embd,
            hc,
            eps,
        )?;
        let hc_lr = self.output_hc_down.ne1 as i32;
        let out_down_ok = (self.output_hc_down.qt == QuantType::BF16
            && (self.output_hc_down.ne0 % 8 == 0))
            || (self.output_hc_down.qt == QuantType::Q8_0
                && (self.output_hc_down.ne0 % 32 == 0));
        if n_out <= 8 && out_down_ok {
            k.hc_down_silu_inject(
                stream,
                self.output_hc_down.as_u8_ptr(),
                std::ptr::null(),
                self.scratch.xn.as_ptr(),
                self.scratch.lo.as_mut_ptr(),
                std::ptr::null_mut(),
                hc_lr,
                hc,
                self.output_hc_down.ne0 as i32,
                self.output_hc_down.qt,
                1.0 / (hc as f32),
                n_out_i,
            )?;
        } else {
            k.gemm_quant(
                stream,
                self.output_hc_down.as_u8_ptr(),
                self.scratch.xn.as_ptr(),
                self.scratch.lo.as_mut_ptr(),
                hc_lr,
                self.output_hc_down.ne0 as i32,
                self.output_hc_down.qt,
                n_out_u,
            )?;
            k.silu_scale_inplace(
                stream,
                self.scratch.lo.as_mut_ptr(),
                1.0 / (hc as f32),
                n_out_i * hc_lr,
            )?;
        }
        let out_up_ok = (self.output_hc_up.qt == QuantType::BF16 && (hc_lr % 8 == 0))
            || (self.output_hc_up.qt == QuantType::Q8_0 && (hc_lr % 32 == 0));
        if hc == 4 && n_out <= 16 && out_up_ok {
            k.hc_up_pregated_mt(
                stream,
                self.output_hc_up.as_u8_ptr(),
                self.scratch.lo.as_ptr(),
                self.scratch.xn.as_ptr(),
                self.scratch.cur.as_mut_ptr(),
                n_embd,
                hc,
                hc_lr,
                self.output_hc_up.qt,
                n_out_i,
            )?;
        } else {
            k.gemm_quant(
                stream,
                self.output_hc_up.as_u8_ptr(),
                self.scratch.lo.as_ptr(),
                self.scratch.hc_gate.as_mut_ptr(),
                self.output_hc_up.ne1 as i32,
                self.output_hc_up.ne0 as i32,
                self.output_hc_up.qt,
                n_out_u,
            )?;
            k.hc_pre_gated(
                stream,
                self.scratch.xn.as_ptr(),
                self.scratch.hc_gate.as_ptr(),
                self.scratch.cur.as_mut_ptr(),
                n_embd,
                hc,
                n_out_i,
            )?;
        }
        Ok(())
    }

    fn upload_penalties_packed(
        &mut self,
        rows: Vec<(usize, usize, usize, f32, f32, f32)>,
        total_pen: usize,
    ) -> Result<Vec<(usize, usize, usize, f32, f32, f32)>, ModelError> {
        if total_pen == 0 || rows.is_empty() {
            return Ok(Vec::new());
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
        Ok(rows)
    }

    fn apply_prepared_penalties(
        &mut self,
        rows: &[(usize, usize, usize, f32, f32, f32)],
    ) -> Result<(), ModelError> {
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

    fn prepare_single_row_penalties(
        &mut self,
        row_idx: usize,
        params: &SamplingParams,
    ) -> Result<Vec<(usize, usize, usize, f32, f32, f32)>, ModelError> {
        if !params.has_penalties() {
            return Ok(Vec::new());
        }
        let src = if params.penalty_tokens.len() > PENALTY_CAP_PER_ROW {
            &params.penalty_tokens[params.penalty_tokens.len() - PENALTY_CAP_PER_ROW..]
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
        let spec = vec![(
            row_idx,
            0usize,
            n,
            params.repetition_penalty,
            params.presence_penalty,
            params.frequency_penalty,
        )];
        self.upload_penalties_packed(spec, n)
    }

    fn prepare_batch_prefill_penalties(
        &mut self,
        reqs: &[BatchPrefillReq<'_>],
    ) -> Result<Vec<(usize, usize, usize, f32, f32, f32)>, ModelError> {
        let mut specs: Vec<(usize, usize, usize, f32, f32, f32)> = Vec::with_capacity(reqs.len());
        let mut cursor = 0usize;
        {
            let h_ids = self.scratch.h_pen_ids.as_mut_slice();
            let h_cnts = self.scratch.h_pen_cnts.as_mut_slice();
            for (bi, r) in reqs.iter().enumerate() {
                if !r.params.has_penalties() {
                    continue;
                }
                let src = if r.params.penalty_tokens.len() > PENALTY_CAP_PER_ROW {
                    &r.params.penalty_tokens[r.params.penalty_tokens.len() - PENALTY_CAP_PER_ROW..]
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
        self.upload_penalties_packed(specs, cursor)
    }

    fn prepare_swarm_penalties(
        &mut self,
        items: &[SwarmStepItem<'_>],
        row_slices: &[(usize, usize)],
        drafts_per_item: &[Vec<u32>],
    ) -> Result<Vec<(usize, usize, usize, f32, f32, f32)>, ModelError> {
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
                let base_src = if item.penalty_tokens.len() > PENALTY_CAP_PER_ROW.saturating_sub(16)
                {
                    &item.penalty_tokens
                        [item.penalty_tokens.len() - PENALTY_CAP_PER_ROW.saturating_sub(16)..]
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
        self.upload_penalties_packed(specs, cursor)
    }

    fn extract_screened_head_outputs(
        &mut self,
        n_out: usize,
        head_mode: HeadOutMode,
        use_pen_logits: bool,
    ) -> Result<Vec<u32>, ModelError> {
        let sh = self.screened_head.as_ref().expect("screened_head checked");
        let pen_ptr = if use_pen_logits {
            self.scratch.logits.as_ptr()
        } else {
            std::ptr::null()
        };
        let k = &self.kernels;
        let stream = &self.stream;
        let res = match head_mode {
            HeadOutMode::FullLogits => unreachable!("FullLogits handled outside screened path"),
            HeadOutMode::TopK(k_req) => {
                let k_top = k_req.clamp(1, airig_hip::ops::TOPK_LOGITS_MAX_K);
                k.head_topk_512(
                    stream,
                    sh.d_hot_rows.as_ptr(),
                    sh.d_rescored.as_ptr(),
                    pen_ptr,
                    self.scratch.d_topk_ids.as_mut_ptr(),
                    self.scratch.d_topk_vals.as_mut_ptr(),
                    self.hp.vocab_size as i32,
                    k_top as i32,
                    n_out as i32,
                )?;
                self.scratch.d_topk_ids.copy_slice_to_host(
                    0,
                    &mut self.scratch.h_topk_ids.as_mut_slice()[..n_out * k_top],
                    stream,
                )?;
                self.scratch.d_topk_vals.copy_slice_to_host(
                    0,
                    &mut self.scratch.h_topk_vals.as_mut_slice()[..n_out * k_top],
                    stream,
                )?;
                stream.synchronize()?;
                let ids_s = self.scratch.h_topk_ids.as_slice();
                (0..n_out).map(|r| ids_s[r * k_top].max(0) as u32).collect()
            }
            HeadOutMode::Greedy => {
                k.head_argmax_512(
                    stream,
                    sh.d_hot_rows.as_ptr(),
                    sh.d_rescored.as_ptr(),
                    pen_ptr,
                    self.scratch.argmax_out.as_mut_ptr(),
                    std::ptr::null_mut(),
                    self.hp.vocab_size as i32,
                    n_out as i32,
                )?;
                self.scratch.argmax_out.copy_slice_to_host(
                    0,
                    &mut self.scratch.h_argmax.as_mut_slice()[..n_out],
                    stream,
                )?;
                stream.synchronize()?;
                self.scratch.h_argmax.as_slice()[..n_out]
                    .iter()
                    .map(|&v| v as u32)
                    .collect()
            }
        };
        self.scratch.meta_cursor = 0;
        if let Some(ref mut mtp_eng) = self.mtp {
            mtp_eng.reset_meta_cursor();
        }
        Ok(res)
    }

    fn eval_cur_output_head(
        &mut self,
        n_out: usize,
        head_mode: HeadOutMode,
        pen_specs: &[(usize, usize, usize, f32, f32, f32)],
    ) -> Result<Vec<u32>, ModelError> {
        let can_screen = self.screened_head.is_some()
            && n_out > 0
            && n_out <= airig_hip::ops::HEAD_SCREEN_MAX_NT
            && !matches!(head_mode, HeadOutMode::FullLogits)
            && self
                .lora
                .active()
                .and_then(|a| a.output_head.as_ref())
                .is_none();
        if can_screen {
            let x_ptr = self.scratch.cur.as_ptr();
            if let Some(ref mut sh) = self.screened_head {
                sh.screen(
                    &self.kernels,
                    &self.stream,
                    x_ptr,
                    self.scratch.logits.as_mut_ptr(),
                    n_out,
                )?;
            }
            let has_pen = !pen_specs.is_empty();
            if has_pen {
                self.apply_prepared_penalties(pen_specs)?;
            }
            if let Some(ref mut sh) = self.screened_head {
                let scatter = if has_pen {
                    self.scratch.logits.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                };
                sh.pick_and_rescore(
                    &self.kernels,
                    &self.stream,
                    &self.output,
                    x_ptr,
                    self.scratch.logits.as_ptr(),
                    scatter,
                    n_out,
                )?;
            }
            if has_pen {
                self.apply_prepared_penalties(pen_specs)?;
            }
            self.extract_screened_head_outputs(n_out, head_mode, has_pen)
        } else {
            self.kernels.gemm_quant(
                &self.stream,
                self.output.as_u8_ptr(),
                self.scratch.cur.as_ptr(),
                self.scratch.logits.as_mut_ptr(),
                self.output.ne1 as i32,
                self.output.ne0 as i32,
                self.output.qt,
                n_out as u32,
            )?;
            if let Some(lp) = self.lora.active().and_then(|a| a.output_head.as_ref()) {
                lp.apply(
                    &self.kernels,
                    &self.stream,
                    self.scratch.cur.as_ptr(),
                    self.scratch.logits.as_mut_ptr(),
                    n_out as i32,
                )?;
            }
            if !pen_specs.is_empty() {
                self.apply_prepared_penalties(pen_specs)?;
            }
            self.extract_head_outputs(n_out, head_mode)
        }
    }

    /// Lazy Grammar Redraw slow-path: evaluate full vocab logits for a single hidden row `row_idx`
    /// in `self.scratch.cur` into `self.scratch.h_logits[0..vocab_size]` when an unconstrained
    /// screened candidate violates a `CompiledGrammar` DFA transition.
    fn eval_single_row_full_logits(
        &mut self,
        row_idx: usize,
        item: &SwarmStepItem<'_>,
        drafts: &[u32],
        local_idx: usize,
    ) -> Result<(), ModelError> {
        let vocab_sz = self.hp.vocab_size;
        let x_row = unsafe { self.scratch.cur.as_ptr().add(row_idx * self.hp.n_embd) };
        self.kernels.gemm_quant(
            &self.stream,
            self.output.as_u8_ptr(),
            x_row,
            self.scratch.logits.as_mut_ptr(),
            self.output.ne1 as i32,
            self.output.ne0 as i32,
            self.output.qt,
            1,
        )?;
        if let Some(lp) = self.lora.active().and_then(|a| a.output_head.as_ref()) {
            lp.apply(
                &self.kernels,
                &self.stream,
                x_row,
                self.scratch.logits.as_mut_ptr(),
                1,
            )?;
        }
        let has_pen = (item.repetition_penalty > 0.0
            && (item.repetition_penalty - 1.0).abs() > 1e-6)
            || item.presence_penalty.abs() > 1e-6
            || item.frequency_penalty.abs() > 1e-6;
        if has_pen {
            let mut counts: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
            for &(tid, cnt) in item.penalty_tokens {
                if (tid as usize) < vocab_sz && cnt > 0 {
                    *counts.entry(tid).or_insert(0) += cnt;
                }
            }
            for &t in &drafts[..local_idx.min(drafts.len())] {
                if (t as usize) < vocab_sz {
                    *counts.entry(t).or_insert(0) += 1;
                }
            }
            let n_pen = counts.len().min(1024);
            if n_pen > 0 {
                let ids_h = self.scratch.h_pen_ids.as_mut_slice();
                let cnts_h = self.scratch.h_pen_cnts.as_mut_slice();
                for (i, (&tid, &cnt)) in counts.iter().take(n_pen).enumerate() {
                    ids_h[i] = tid;
                    cnts_h[i] = cnt;
                }
                self.scratch
                    .d_pen_ids
                    .copy_chunk_from_host(0, &ids_h[..n_pen], &self.stream)?;
                self.scratch
                    .d_pen_cnts
                    .copy_chunk_from_host(0, &cnts_h[..n_pen], &self.stream)?;
                self.kernels.apply_token_penalties(
                    &self.stream,
                    self.scratch.logits.as_mut_ptr(),
                    self.scratch.d_pen_ids.as_ptr(),
                    self.scratch.d_pen_cnts.as_ptr(),
                    n_pen as i32,
                    vocab_sz as i32,
                    1,
                    item.repetition_penalty,
                    item.presence_penalty,
                    item.frequency_penalty,
                )?;
            }
        }
        self.scratch.logits.copy_slice_to_host(
            0,
            &mut self.scratch.h_logits.as_mut_slice()[..vocab_sz],
            &self.stream,
        )?;
        self.stream.synchronize()?;
        Ok(())
    }

    fn extract_head_outputs(
        &mut self,
        n_out: usize,
        head_mode: HeadOutMode,
    ) -> Result<Vec<u32>, ModelError> {
        let k = &self.kernels;
        let stream = &self.stream;
        let n_out_u = n_out as u32;
        let res = match head_mode {
            HeadOutMode::FullLogits => {
                self.scratch.logits.copy_slice_to_host(
                    0,
                    &mut self.scratch.h_logits.as_mut_slice()[..n_out * self.hp.vocab_size],
                    stream,
                )?;
                stream.synchronize()?;
                vec![0u32; n_out]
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
                self.scratch.d_topk_ids.copy_slice_to_host(
                    0,
                    &mut self.scratch.h_topk_ids.as_mut_slice()[..n_out * k_top],
                    stream,
                )?;
                self.scratch.d_topk_vals.copy_slice_to_host(
                    0,
                    &mut self.scratch.h_topk_vals.as_mut_slice()[..n_out * k_top],
                    stream,
                )?;
                stream.synchronize()?;
                let ids_s = self.scratch.h_topk_ids.as_slice();
                (0..n_out).map(|r| ids_s[r * k_top].max(0) as u32).collect()
            }
            HeadOutMode::Greedy => {
                k.argmax_batch(
                    stream,
                    self.scratch.logits.as_ptr(),
                    self.scratch.argmax_out.as_mut_ptr(),
                    self.hp.vocab_size as i32,
                    n_out_u,
                )?;
                self.scratch.argmax_out.copy_slice_to_host(
                    0,
                    &mut self.scratch.h_argmax.as_mut_slice()[..n_out],
                    stream,
                )?;
                stream.synchronize()?;
                self.scratch.h_argmax.as_slice()[..n_out]
                    .iter()
                    .map(|&v| v as u32)
                    .collect()
            }
        };
        self.scratch.meta_cursor = 0;
        if let Some(ref mut mtp_eng) = self.mtp {
            mtp_eng.reset_meta_cursor();
        }
        Ok(res)
    }

    fn eval_tail_output_head(
        &mut self,
        nt: usize,
        n_out: usize,
        head_mode: HeadOutMode,
    ) -> Result<Vec<u32>, ModelError> {
        self.compute_tail_output_cur(nt, n_out)?;
        self.eval_cur_output_head(n_out, head_mode, &[])
    }

    /// Execute one chunk (`<= max_chunk_tokens`) returning the argmax token of the last row.
    pub fn forward_chunk(
        &mut self,
        session_id: &str,
        tokens: &[u32],
        need_full_logits: bool,
    ) -> Result<u32, ModelError> {
        let mode = if need_full_logits {
            HeadOutMode::FullLogits
        } else {
            HeadOutMode::Greedy
        };
        let ids = self.forward_trunk_single(session_id, tokens, 1, Some(mode), None, true)?;
        Ok(ids[0])
    }

    /// Empirically rank all `(layer, expert)` slots over a general multi-domain corpus and write/return AREX entries.
    pub fn calibrate_expert_ranks(&mut self, corpus: &[&str]) -> Result<Vec<ExpertRankEntry>, ModelError> {
        let profiles = self.profile_reap_saliency(corpus, &[])?;
        let mut scored: Vec<(f64, u16, u16)> = Vec::with_capacity(self.hp.total_routed_experts());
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
        self.calib_stats = Some(Box::new(CalibStats {
            counts: vec![[0u64; 512]; self.hp.block_count],
            weights: vec![[0.0f64; 512]; self.hp.block_count],
            think_weights: vec![[0.0f64; 512]; self.hp.block_count],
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
                        self.forward_trunk_single(
                            sid,
                            chunk,
                            1,
                            Some(HeadOutMode::Greedy),
                            None,
                            false,
                        )?;
                    }
                }
            }
            Ok(())
        })();

        let cal = self.calib_stats.take().unwrap();
        self.state_pool.release_session(sid);
        res?;

        let mut out = Vec::with_capacity(self.hp.block_count);
        for il in 0..self.hp.block_count {
            let cm = &self.layers[il].cpu_moe;
            let n_exp = self.layers[il].ffn_gate_inp.ne1;
            let eb = self.hp.n_ff_exp * cm.qt_gate.row_bytes(self.hp.n_embd)
                + self.hp.n_ff_exp * cm.qt_up.row_bytes(self.hp.n_embd)
                + self.hp.n_embd * cm.qt_down.row_bytes(self.hp.n_ff_exp);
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
        save_expert_rank_table(out_path, self.hp.block_count, self.hp.expert_count, &entries)?;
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
                self.forward_trunk_single(
                    sid,
                    tokens,
                    k,
                    Some(HeadOutMode::FullLogits),
                    None,
                    false,
                )?;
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

    /// Prefill prompt into `session_id` (optionally resetting/creating the session), syncing MTP state
    /// and sampling the initial continuation token `next_tok`. Returns `(next_tok, prefill_ms)`.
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
            "qwen4_prefill_forward",
            None,
        );
        _prefill_span.add_work(0, prompt_tokens.len() as u32);
        if prompt_tokens.is_empty() && self.state_pool.get_session(session_id).is_none() {
            return Err(ModelError::EmptyPrompt);
        }
        if prompt_tokens.is_empty() {
            return Err(ModelError::EmptyPrompt);
        }
        self.hip.bind_thread()?;
        if reset_session || self.state_pool.get_session(session_id).is_none() {
            self.state_pool.create_session(session_id, &self.stream)?;
        }
        if reset_session {
            self.session_gen_toks.insert(session_id.to_owned(), 0);
        }
        if self.session_gen_toks.len() > 256 {
            self.session_gen_toks
                .retain(|sid, _| self.state_pool.get_session(sid).is_some());
        }
        if self.session_ngrams.len() > 256 {
            self.session_ngrams
                .retain(|sid, _| self.state_pool.get_session(sid).is_some());
        }
        self.allow_decode_promo = false;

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
            let mut res = self.forward_trunk_single(
                session_id,
                chunk,
                1,
                mode,
                None,
                true,
            )?;
            if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Acquire)) {
                return Err(ModelError::Cancelled);
            }
            if is_last {
                if has_pen {
                    let pen_specs = self.prepare_single_row_penalties(0, params)?;
                    res = self.eval_cur_output_head(1, last_mode, &pen_specs)?;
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
        *self
            .session_gen_toks
            .entry(session_id.to_owned())
            .or_insert(0) += 1;
        Ok((next_tok, t0.elapsed().as_secs_f64() * 1000.0))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prefill_session_multimodal_cancellable(
        &mut self,
        session_id: &str,
        prompt_tokens: &[u32],
        media_spans: &[PromptMediaSpan],
        reset_session: bool,
        params: &SamplingParams,
        grammar: Option<&mut CompiledGrammar>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<(u32, f64), ModelError> {
        if media_spans.is_empty() {
            return self.prefill_session_cancellable(
                session_id,
                prompt_tokens,
                reset_session,
                params,
                grammar,
                cancel,
            );
        }
        if prompt_tokens.is_empty() {
            return Err(ModelError::EmptyPrompt);
        }
        for sp in media_spans {
            if sp.encoded.n_embd != self.hp.n_embd {
                return Err(ModelError::Format(format!(
                    "media span n_embd={} does not match Qwen4Exp n_embd={}",
                    sp.encoded.n_embd, self.hp.n_embd
                )));
            }
            if sp
                .prompt_token_offset
                .checked_add(sp.encoded.n_tokens)
                .is_none_or(|end| end > prompt_tokens.len())
            {
                return Err(ModelError::Format(format!(
                    "media span [{}..+{}] exceeds prompt_tokens len={}",
                    sp.prompt_token_offset,
                    sp.encoded.n_tokens,
                    prompt_tokens.len()
                )));
            }
        }
        self.hip.bind_thread()?;
        if reset_session || self.state_pool.get_session(session_id).is_none() {
            self.state_pool.create_session(session_id, &self.stream)?;
        }
        if reset_session {
            self.session_gen_toks.insert(session_id.to_owned(), 0);
        }
        let existing_len = self
            .state_pool
            .get_session(session_id)
            .map_or(0, |s| s.tokens.len());
        let session_metas: Vec<MediaSpanMeta> = media_spans
            .iter()
            .map(|sp| sp.to_session_meta(existing_len))
            .collect();
        self.state_pool.append_media_spans(session_id, &session_metas);

        self.active_prefill_spans.clear();
        for sp in media_spans {
            self.active_prefill_spans.push((
                existing_len + sp.prompt_token_offset,
                Arc::clone(&sp.encoded),
            ));
        }

        let res = self.prefill_session_cancellable(
            session_id,
            prompt_tokens,
            false,
            params,
            grammar,
            cancel,
        );
        self.active_prefill_spans.clear();
        match res {
            Ok(out) => {
                self.state_pool.refresh_mrope_pos_delta(session_id);
                Ok(out)
            }
            Err(e) => {
                let cur_len = self
                    .state_pool
                    .get_session(session_id)
                    .map_or(0, |s| s.tokens.len());
                if cur_len >= existing_len {
                    self.state_pool
                        .rollback_tail(session_id, cur_len - existing_len);
                }
                Err(e)
            }
        }
    }

    /// Prefill `B` sessions (`2..=16`, summed `prompt_tokens <= max_chunk_tokens`) in one batched
    /// 48-layer weight read, including Regime C MoE expert promotion and per-session MTP KV sync.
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
            if r.reset_session {
                self.session_gen_toks.insert(r.session_id.to_owned(), 0);
            }
        }
        if self.session_gen_toks.len() > 256 {
            self.session_gen_toks
                .retain(|sid, _| self.state_pool.get_session(sid).is_some());
        }
        if self.session_ngrams.len() > 256 {
            self.session_ngrams
                .retain(|sid, _| self.state_pool.get_session(sid).is_some());
        }
        self.allow_decode_promo = false;

        let seqs: Vec<MultiSeqTrunkItem<'_>> = reqs
            .iter()
            .map(|r| MultiSeqTrunkItem {
                session_id: r.session_id,
                tokens: r.prompt_tokens,
                snap_off: None,
            })
            .collect();
        let (row_slices, start_positions, _) = self.forward_trunk_multi(&seqs)?;

        if let Some(ref mut mtp_eng) = self.mtp {
            for (bi, r) in reqs.iter().enumerate() {
                let use_large = r.prompt_tokens.len() > mtp_eng.max_t();
                let large_scratch = use_large.then_some(MtpKvWorkBufs {
                    max_t: self.max_chunk_tokens,
                    h_in_and_res_hc: &mut self.scratch.qkv_or_qfull,
                    tok_emb: &mut self.scratch.ple_emb,
                    cur_and_enorm: &mut self.scratch.cur,
                    fc_e_and_kv: &mut self.scratch.moe_out,
                    xn_and_hnorm: &mut self.scratch.xn,
                    hc_gate: &mut self.scratch.hc_gate,
                    lo: &mut self.scratch.lo,
                    inject: &mut self.scratch.inject,
                    qsa_kraw: &mut self.scratch.qsa_kraw,
                    d_meta: &mut self.scratch.d_meta,
                    h_meta: &mut self.scratch.h_meta,
                    meta_cursor: &mut self.scratch.meta_cursor,
                });
                mtp_eng.process_accepted(
                    r.session_id,
                    r.prompt_tokens,
                    start_positions[bi],
                    &self.scratch.res_hc,
                    row_slices[bi].0,
                    false,
                    &self.tok_embd,
                    &mut self.state_pool,
                    &self.kernels,
                    &self.stream,
                    large_scratch,
                    &[],
                )?;
                if use_large {
                    self.stream.synchronize()?;
                    self.scratch.meta_cursor = 0;
                    mtp_eng.reset_meta_cursor();
                }
            }
        }

        let hc_dim = self.hp.hc_count * self.hp.n_embd;
        for (bi, &(row_off, len)) in row_slices.iter().enumerate() {
            let src_off = (row_off + len - 1) * hc_dim;
            self.scratch.hc_gate.copy_slice_from_device(
                bi * hc_dim,
                &self.scratch.res_hc,
                src_off,
                hc_dim,
                &self.stream,
            )?;
        }
        self.scratch.res_hc.copy_slice_from_device(
            0,
            &self.scratch.hc_gate,
            0,
            b_cnt * hc_dim,
            &self.stream,
        )?;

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
        let greedy = if any_pen {
            self.compute_tail_output_cur(b_cnt, b_cnt)?;
            let pen_specs = self.prepare_batch_prefill_penalties(reqs)?;
            self.eval_cur_output_head(b_cnt, head_mode, &pen_specs)?
        } else {
            self.eval_tail_output_head(b_cnt, b_cnt, head_mode)?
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
        for r in reqs.iter() {
            *self
                .session_gen_toks
                .entry(r.session_id.to_owned())
                .or_insert(0) += 1;
        }
        Ok((next_toks, t0.elapsed().as_secs_f64() * 1000.0))
    }

    /// Execute one batched 48-layer trunk pass across multiple sessions, leaving trailing `res_hc`
    /// live in `self.scratch.res_hc`. Returns `(row_slices, start_positions, total_nt)`.
    fn forward_trunk_multi(
        &mut self,
        seqs: &[MultiSeqTrunkItem<'_>],
    ) -> Result<(Vec<(usize, usize)>, Vec<usize>, usize), ModelError> {
        let b_cnt = seqs.len();
        let total_nt: usize = seqs.iter().map(|s| s.tokens.len()).sum();
        assert!(total_nt > 0 && total_nt <= self.max_chunk_tokens);

        let mut row_slices: Vec<(usize, usize)> = Vec::with_capacity(b_cnt);
        let mut start_positions: Vec<usize> = Vec::with_capacity(b_cnt);
        let mut flat_toks: Vec<i32> = Vec::with_capacity(total_nt);
        let mut flat_pos: Vec<i32> = Vec::with_capacity(total_nt);
        let mut flat_mrope_pos: Vec<i32> = Vec::with_capacity(total_nt);
        let mut any_mrope_delta = false;
        let ple_heads = self.hp.ple_ngram_size.saturating_sub(1) * self.hp.ple_heads_per_ngram;
        let mut flat_ple_idx: Vec<u32> = Vec::with_capacity(total_nt * ple_heads);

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
        let mut metas: Vec<BatchSeqMeta> = Vec::with_capacity(b_cnt);
        let mut pids_vec: Vec<Vec<i32>> = Vec::with_capacity(b_cnt);
        let mut poffs_vec: Vec<Vec<i32>> = Vec::with_capacity(b_cnt);
        let mut pages_vec: Vec<Vec<i32>> = Vec::with_capacity(b_cnt);

        for item in seqs {
            let vtoks = item.tokens;
            let history_prefix: Vec<u32> = self
                .state_pool
                .get_session(item.session_id)
                .ok_or_else(|| {
                    airig_scheduler::RadixKvError::SessionNotFound(item.session_id.to_owned())
                })?
                .tokens
                .iter()
                .rev()
                .take(self.hp.ple_ngram_size.saturating_sub(1))
                .copied()
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            let (pids, poffs, start_pos) =
                self.state_pool
                    .prepare_append(item.session_id, vtoks, &self.stream)?;
            let (recr_slot, kv_pages, total_seq_len, mrope_delta) = {
                let s = self.state_pool.get_session(item.session_id).unwrap();
                (s.recr_slot, s.kv_pages.clone(), s.tokens.len(), s.mrope_pos_delta)
            };
            if mrope_delta != 0 {
                any_mrope_delta = true;
            }
            let off = flat_toks.len();
            for (i, &t) in vtoks.iter().enumerate() {
                flat_toks.push(t as i32);
                flat_pos.push((start_pos + i) as i32);
                flat_mrope_pos.push((start_pos + i) as i32 + mrope_delta);
            }
            let p_idx = compute_ple_indices(&self.hp, vtoks, &history_prefix);
            flat_ple_idx.extend_from_slice(&p_idx);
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

        let mut meta_len = 2 * total_nt;
        for bi in 0..b_cnt {
            assert_valid_kv_meta(
                &pids_vec[bi],
                &poffs_vec[bi],
                &pages_vec[bi],
                self.state_pool.num_pages,
                self.state_pool.page_size,
            );
            let pid_off = meta_len;
            let poff_off = pid_off + pids_vec[bi].len();
            let pg_off = poff_off + poffs_vec[bi].len();
            meta_len = pg_off + pages_vec[bi].len();
            metas[bi].pids_off = pid_off;
            metas[bi].poffs_off = poff_off;
            metas[bi].pages_off = pg_off;
        }
        let mrope_off = meta_len;
        if any_mrope_delta {
            meta_len += total_nt;
        }
        let meta_cap = self.scratch.h_meta.as_slice().len();
        let meta_base = reserve_meta_offset(
            &mut self.scratch.meta_cursor,
            meta_cap,
            meta_len,
            &self.stream,
        )?;
        {
            let hm = &mut self.scratch.h_meta.as_mut_slice()[meta_base..meta_base + meta_len];
            hm[..total_nt].copy_from_slice(&flat_toks);
            hm[total_nt..2 * total_nt].copy_from_slice(&flat_pos);
            for bi in 0..b_cnt {
                let m = &metas[bi];
                hm[m.pids_off..m.poffs_off].copy_from_slice(&pids_vec[bi]);
                hm[m.poffs_off..m.pages_off].copy_from_slice(&poffs_vec[bi]);
                hm[m.pages_off..m.pages_off + pages_vec[bi].len()].copy_from_slice(&pages_vec[bi]);
            }
            if any_mrope_delta {
                hm[mrope_off..mrope_off + total_nt].copy_from_slice(&flat_mrope_pos);
            }
        }

        self.ple.gather_f32(
            &flat_ple_idx,
            &self.cpu_pool,
            &mut self.scratch.h_ple.as_mut_slice()[..total_nt * self.hp.n_embd],
        );
        self.scratch.ple_emb.copy_from_host(
            &self.scratch.h_ple.as_slice()[..total_nt * self.hp.n_embd],
            &self.stream,
        )?;
        self.scratch.d_meta.copy_chunk_from_host(
            meta_base,
            &self.scratch.h_meta.as_slice()[meta_base..meta_base + meta_len],
            &self.stream,
        )?;
        let d_tok_base = unsafe { self.scratch.d_meta.as_ptr().add(meta_base) };
        let d_pos_base = unsafe { d_tok_base.add(total_nt) };
        let d_mrope_pos_base = if any_mrope_delta {
            unsafe { d_tok_base.add(mrope_off) }
        } else {
            d_pos_base
        };

        let k = &self.kernels;
        let stream = &self.stream;
        let n_embd = self.hp.n_embd as i32;
        let hc = self.hp.hc_count as i32;
        let eps = self.hp.rms_eps;
        let nt_u = total_nt as u32;
        let nt_i = total_nt as i32;
        let conv_ch =
            (self.hp.ssm_n_group * self.hp.ssm_d_state * 2 + self.hp.ssm_d_inner) as i32;
        let gdn_stride_per_layer = self.state_pool.gdn_elems_per_layer;
        let conv_stride_per_layer = self.state_pool.conv_elems_per_layer;

        k.embed_gather(
            stream,
            self.tok_embd.as_u8_ptr(),
            d_tok_base,
            self.scratch.attn_out.as_mut_ptr(),
            n_embd,
            self.tok_embd.qt,
            nt_i,
        )?;
        k.repeat_hc(
            stream,
            self.scratch.attn_out.as_ptr(),
            self.scratch.res_hc.as_mut_ptr(),
            n_embd,
            hc,
            nt_i,
        )?;

        let mut xn_attn_ready = false;
        let mut staging_cursor = 0usize;
        for il in 0..self.hp.block_count {
            if let Some(ple_w) = &self.layers[il].ple {
                k.gemm_quant(
                    stream,
                    ple_w.key.as_u8_ptr(),
                    self.scratch.ple_emb.as_ptr(),
                    self.scratch.xn.as_mut_ptr(),
                    ple_w.key.ne1 as i32,
                    ple_w.key.ne0 as i32,
                    ple_w.key.qt,
                    nt_u,
                )?;
                k.rmsnorm_grouped(
                    stream,
                    self.scratch.xn.as_ptr(),
                    ple_w.norm_key.as_f32_ptr(),
                    self.scratch.xn.as_mut_ptr(),
                    (total_nt * self.hp.hc_count) as u32,
                    n_embd,
                    hc,
                    eps,
                )?;
                k.rmsnorm_grouped(
                    stream,
                    self.scratch.res_hc.as_ptr(),
                    ple_w.norm_query.as_f32_ptr(),
                    self.scratch.hc_gate.as_mut_ptr(),
                    (total_nt * self.hp.hc_count) as u32,
                    n_embd,
                    hc,
                    eps,
                )?;
                k.gemm_quant(
                    stream,
                    ple_w.value.as_u8_ptr(),
                    self.scratch.ple_emb.as_ptr(),
                    self.scratch.cur.as_mut_ptr(),
                    ple_w.value.ne1 as i32,
                    ple_w.value.ne0 as i32,
                    ple_w.value.qt,
                    nt_u,
                )?;
                k.ple_gate_value(
                    stream,
                    self.scratch.xn.as_ptr(),
                    self.scratch.hc_gate.as_ptr(),
                    self.scratch.cur.as_ptr(),
                    self.scratch.qkv_or_qfull.as_mut_ptr(),
                    n_embd,
                    hc,
                    nt_i,
                )?;
                k.rmsnorm_grouped(
                    stream,
                    self.scratch.qkv_or_qfull.as_ptr(),
                    ple_w.norm_conv.as_f32_ptr(),
                    self.scratch.xn.as_mut_ptr(),
                    (total_nt * self.hp.hc_count) as u32,
                    n_embd,
                    hc,
                    eps,
                )?;
                for m in &metas {
                    let ple_ptr = self.state_pool.recr_slots[m.recr_slot].ple_state.as_mut_ptr();
                    let snap_p = m.snap_off.map_or(std::ptr::null_mut(), |so| unsafe {
                        self.spec_snaps
                            .ple_snaps
                            .as_mut_ptr()
                            .add(so * self.spec_snaps.ple_slot_stride)
                    });
                    k.ple_dilated_conv_silu_add_with_snap(
                        stream,
                        ple_ptr,
                        unsafe { self.scratch.xn.as_ptr().add(m.off * self.hp.hc_count * self.hp.n_embd) },
                        ple_w.conv1d.as_u16_ptr(),
                        unsafe { self.scratch.res_hc.as_ptr().add(m.off * self.hp.hc_count * self.hp.n_embd) },
                        unsafe { self.scratch.qkv_or_qfull.as_ptr().add(m.off * self.hp.hc_count * self.hp.n_embd) },
                        unsafe { self.scratch.hc_gate.as_mut_ptr().add(m.off * self.hp.hc_count * self.hp.n_embd) },
                        n_embd * hc,
                        self.hp.ple_conv_kernel as i32,
                        self.hp.ple_ngram_size as i32,
                        m.len as i32,
                        snap_p,
                        self.spec_snaps.ple_slot_stride,
                        0,
                    )?;
                }
                std::mem::swap(&mut self.scratch.res_hc, &mut self.scratch.hc_gate);
                xn_attn_ready = false;
            }

            {
                let layer = &self.layers[il];
                run_hc_mix_opt(
                    k,
                    stream,
                    &self.scratch.res_hc,
                    &layer.hc_attn_norm,
                    &layer.hc_attn_down,
                    &layer.hc_attn_up,
                    Some(&layer.hc_attn_inject),
                    &mut self.scratch.xn,
                    &mut self.scratch.lo,
                    &mut self.scratch.hc_gate,
                    &mut self.scratch.cur,
                    Some(&mut self.scratch.inject),
                    n_embd,
                    hc,
                    nt_i,
                    eps,
                    xn_attn_ready,
                )?;

                match &layer.attn {
                    LayerAttnWeights::Recurrent {
                        recr_idx,
                        qkv,
                        gate,
                        ssm_conv1d,
                        ssm_dt,
                        ssm_a,
                        ssm_ab,
                        ssm_norm,
                        ssm_out,
                    } => {
                        k.gemm_quant_dual(
                            stream,
                            qkv.as_u8_ptr(),
                            self.scratch.qkv_or_qfull.as_mut_ptr(),
                            qkv.ne1 as i32,
                            qkv.qt,
                            gate.as_u8_ptr(),
                            self.scratch.hc_gate.as_mut_ptr(),
                            gate.ne1 as i32,
                            gate.qt,
                            self.scratch.cur.as_ptr(),
                            qkv.ne0 as i32,
                            nt_u,
                        )?;
                        let hv_s = self.hp.ssm_dt_rank;
                        let sd_s = self.hp.ssm_d_state;
                        let (ab_is_concat, ab_base_ptr, ab_stride_i) = match ssm_ab {
                            SsmAlphaBeta::Concat(ab_w) => {
                                k.gemm_quant(
                                    stream,
                                    ab_w.as_u8_ptr(),
                                    self.scratch.cur.as_ptr(),
                                    self.scratch.moe_out.as_mut_ptr(),
                                    ab_w.ne1 as i32,
                                    ab_w.ne0 as i32,
                                    ab_w.qt,
                                    nt_u,
                                )?;
                                (true, self.scratch.moe_out.as_ptr(), (2 * hv_s) as i32)
                            }
                            SsmAlphaBeta::Separate { alpha, beta } => {
                                let ap = self.scratch.moe_out.as_mut_ptr();
                                let bp = unsafe { ap.add(total_nt * hv_s) };
                                k.gemm_quant(
                                    stream,
                                    alpha.as_u8_ptr(),
                                    self.scratch.cur.as_ptr(),
                                    ap,
                                    alpha.ne1 as i32,
                                    alpha.ne0 as i32,
                                    alpha.qt,
                                    nt_u,
                                )?;
                                k.gemm_quant(
                                    stream,
                                    beta.as_u8_ptr(),
                                    self.scratch.cur.as_ptr(),
                                    bp,
                                    beta.ne1 as i32,
                                    beta.ne0 as i32,
                                    beta.qt,
                                    nt_u,
                                )?;
                                (false, ap as *const f32, hv_s as i32)
                            }
                        };

                        for m in &metas {
                            let conv_ptr = unsafe {
                                self.state_pool.recr_slots[m.recr_slot]
                                    .conv_states
                                    .as_mut_ptr()
                                    .add(recr_idx * conv_stride_per_layer)
                            };
                            let gdn_ptr = unsafe {
                                self.state_pool.recr_slots[m.recr_slot]
                                    .gdn_states
                                    .as_mut_ptr()
                                    .add(recr_idx * gdn_stride_per_layer)
                            };
                            let (sc_p, sg_p) = m.snap_off.map_or(
                                (std::ptr::null_mut(), std::ptr::null_mut()),
                                |so| unsafe {
                                    (
                                        self.spec_snaps
                                            .conv_snaps
                                            .as_mut_ptr()
                                            .add(so * self.spec_snaps.conv_slot_stride),
                                        self.spec_snaps
                                            .gdn_snaps
                                            .as_mut_ptr()
                                            .add(so * self.spec_snaps.gdn_slot_stride),
                                    )
                                },
                            );
                            let cc_u = conv_ch as usize;
                            let (m_alpha_ptr, m_beta_ptr) = if ab_is_concat {
                                let a = unsafe { ab_base_ptr.add(m.off * 2 * hv_s) };
                                (a, unsafe { a.add(hv_s) })
                            } else {
                                unsafe {
                                    (
                                        ab_base_ptr.add(m.off * hv_s),
                                        ab_base_ptr.add(total_nt * hv_s + m.off * hv_s),
                                    )
                                }
                            };
                            k.ssm_conv1d_silu_with_snap(
                                stream,
                                conv_ptr,
                                unsafe { self.scratch.qkv_or_qfull.as_ptr().add(m.off * cc_u) },
                                ssm_conv1d.as_f32_ptr(),
                                unsafe { self.scratch.conv_out.as_mut_ptr().add(m.off * cc_u) },
                                conv_ch,
                                self.hp.ssm_conv_kernel as i32,
                                m.len as i32,
                                sc_p,
                                self.spec_snaps.conv_slot_stride,
                                recr_idx * conv_stride_per_layer,
                            )?;
                            k.gdn_step_with_snap_strided(
                                stream,
                                unsafe { self.scratch.conv_out.as_ptr().add(m.off * cc_u) },
                                m_alpha_ptr,
                                ssm_dt.as_f32_ptr(),
                                ssm_a.as_f32_ptr(),
                                m_beta_ptr,
                                gdn_ptr,
                                unsafe { self.scratch.attn_out.as_mut_ptr().add(m.off * hv_s * sd_s) },
                                sd_s as i32,
                                self.hp.ssm_n_group as i32,
                                hv_s as i32,
                                m.len as i32,
                                eps,
                                sg_p,
                                self.spec_snaps.gdn_slot_stride,
                                recr_idx * gdn_stride_per_layer,
                                ab_stride_i,
                            )?;
                        }
                        k.norm_gated_sigmoid(
                            stream,
                            self.scratch.attn_out.as_ptr(),
                            ssm_norm.as_f32_ptr(),
                            self.scratch.hc_gate.as_ptr(),
                            self.scratch.attn_out.as_mut_ptr(),
                            self.hp.ssm_d_state as i32,
                            (total_nt * self.hp.ssm_dt_rank) as i32,
                            eps,
                        )?;
                        k.gemm_quant(
                            stream,
                            ssm_out.as_u8_ptr(),
                            self.scratch.attn_out.as_ptr(),
                            self.scratch.moe_out.as_mut_ptr(),
                            ssm_out.ne1 as i32,
                            ssm_out.ne0 as i32,
                            ssm_out.qt,
                            nt_u,
                        )?;
                    }
                    LayerAttnWeights::FullAttn {
                        attn_idx,
                        q,
                        kv,
                        q_norm,
                        k_norm,
                        qsa,
                        output,
                    } => {
                        let hd = self.hp.key_length as i32;
                        let nh = self.hp.n_head as i32;
                        let nh_kv = self.hp.n_head_kv as i32;
                        k.gemm_quant(
                            stream,
                            q.as_u8_ptr(),
                            self.scratch.cur.as_ptr(),
                            self.scratch.qkv_or_qfull.as_mut_ptr(),
                            q.ne1 as i32,
                            q.ne0 as i32,
                            q.qt,
                            nt_u,
                        )?;
                        let qf_s = self.hp.n_head * self.hp.key_length * 2;
                        let q_s = self.hp.n_head * self.hp.key_length;
                        let kv_s = self.hp.n_head_kv * self.hp.key_length;
                        let (kv_is_concat, kv_base_ptr, kv_stride_i) = match kv {
                            KvProjWeights::Concat(kv_w) => {
                                k.gemm_quant(
                                    stream,
                                    kv_w.as_u8_ptr(),
                                    self.scratch.cur.as_ptr(),
                                    self.scratch.moe_out.as_mut_ptr(),
                                    kv_w.ne1 as i32,
                                    kv_w.ne0 as i32,
                                    kv_w.qt,
                                    nt_u,
                                )?;
                                (true, self.scratch.moe_out.as_ptr(), (2 * kv_s) as i32)
                            }
                            KvProjWeights::Separate { k: k_w, v: v_w } => {
                                let kp = self.scratch.moe_out.as_mut_ptr();
                                let vp = unsafe { kp.add(total_nt * kv_s) };
                                k.gemm_quant(
                                    stream,
                                    k_w.as_u8_ptr(),
                                    self.scratch.cur.as_ptr(),
                                    kp,
                                    k_w.ne1 as i32,
                                    k_w.ne0 as i32,
                                    k_w.qt,
                                    nt_u,
                                )?;
                                k.gemm_quant(
                                    stream,
                                    v_w.as_u8_ptr(),
                                    self.scratch.cur.as_ptr(),
                                    vp,
                                    v_w.ne1 as i32,
                                    v_w.ne0 as i32,
                                    v_w.qt,
                                    nt_u,
                                )?;
                                (false, kp as *const f32, kv_s as i32)
                            }
                        };

                        let layer_has_qsa =
                            qsa.is_some() && self.state_pool.kv_layers[*attn_idx].has_qsa;
                        if layer_has_qsa && let Some(qsa_w) = qsa {
                            k.gemm_quant(
                                stream,
                                qsa_w.k_proj.as_u8_ptr(),
                                self.scratch.cur.as_ptr(),
                                self.scratch.qsa_kraw.as_mut_ptr(),
                                qsa_w.k_proj.ne1 as i32,
                                qsa_w.k_proj.ne0 as i32,
                                qsa_w.k_proj.qt,
                                nt_u,
                            )?;
                        }
                        let top_k_pools = (self.hp.indexer_top_k / 4).max(1);
                        let dense_cutoff = top_k_pools * 4 + 3;
                        let kq_scale = 1.0 / (self.hp.key_length as f32).sqrt();
                        let idx_dim = self.hp.indexer_head_size.max(128);
                        let n_idx_h = self.hp.indexer_n_head as i32;

                        for m in &metas {
                            let kv_layer = &mut self.state_pool.kv_layers[*attn_idx];
                            let (m_k_ptr, m_v_ptr) = if kv_is_concat {
                                let kp = unsafe { kv_base_ptr.add(m.off * 2 * kv_s) };
                                (kp, unsafe { kp.add(kv_s) })
                            } else {
                                unsafe {
                                    (
                                        kv_base_ptr.add(m.off * kv_s),
                                        kv_base_ptr.add(total_nt * kv_s + m.off * kv_s),
                                    )
                                }
                            };
                            let num_pages_i = self.state_pool.num_pages as i32;
                            k.qkv_prep_rope_kv_fp8_strided(
                                stream,
                                unsafe { self.scratch.qkv_or_qfull.as_ptr().add(m.off * qf_s) },
                                m_k_ptr,
                                m_v_ptr,
                                q_norm.as_f32_ptr(),
                                k_norm.as_f32_ptr(),
                                unsafe { d_mrope_pos_base.add(m.off) },
                                unsafe { d_tok_base.add(m.pids_off) },
                                unsafe { d_tok_base.add(m.poffs_off) },
                                unsafe { self.scratch.conv_out.as_mut_ptr().add(m.off * q_s) },
                                unsafe { self.scratch.hc_gate.as_mut_ptr().add(m.off * q_s) },
                                kv_layer.k_pages.as_mut_ptr(),
                                kv_layer.v_pages.as_mut_ptr(),
                                kv_layer.k_scales.as_mut_ptr(),
                                kv_layer.v_scales.as_mut_ptr(),
                                nh,
                                nh_kv,
                                hd,
                                self.hp.rope_dim_count as i32,
                                self.state_pool.page_size as i32,
                                self.hp.rope_freq_base,
                                eps,
                                m.len as i32,
                                kv_stride_i,
                                num_pages_i,
                            )?;
                            if layer_has_qsa && let Some(qsa_w) = qsa {
                                let tail_ptr = unsafe {
                                    self.state_pool.recr_slots[m.recr_slot]
                                        .qsa_k_tail
                                        .as_mut_ptr()
                                        .add(*attn_idx * 384)
                                };
                                let (sq_ptr, k_snaps) = if let Some(so) = m.snap_off
                                    && m.len > 1
                                {
                                    (
                                        unsafe {
                                            self.spec_snaps
                                                .qsa_tail_snaps
                                                .as_mut_ptr()
                                                .add(
                                                    so * self.spec_snaps.qsa_tail_slot_stride
                                                        + *attn_idx * 384,
                                                )
                                        },
                                        (m.len - 1) as i32,
                                    )
                                } else {
                                    (std::ptr::null_mut(), 0)
                                };
                                k.qsa_update_kpool(
                                    stream,
                                    unsafe { self.scratch.qsa_kraw.as_ptr().add(m.off * idx_dim) },
                                    qsa_w.k_norm.as_f32_ptr(),
                                    tail_ptr,
                                    unsafe { d_tok_base.add(m.pids_off) },
                                    kv_layer.kpool_pages.as_mut_ptr(),
                                    m.start_pos as i32,
                                    m.len as i32,
                                    self.hp.rope_dim_count as i32,
                                    self.hp.rope_freq_base,
                                    eps,
                                    sq_ptr,
                                    self.spec_snaps.qsa_tail_slot_stride as i32,
                                    k_snaps,
                                    num_pages_i,
                                )?;
                            }
                            if layer_has_qsa
                                && m.total_seq_len > dense_cutoff
                                && let Some(qsa_w) = qsa
                            {
                                let d_tbl = unsafe { d_tok_base.add(m.pages_off) };
                                let mut q0 = 0usize;
                                while q0 < m.len {
                                    let q_cnt = (m.len - q0).min(QSA_QUERY_CHUNK);
                                    let r_off = m.off + q0;
                                    k.gemm_quant(
                                        stream,
                                        qsa_w.q_proj.as_u8_ptr(),
                                        unsafe {
                                            self.scratch.cur.as_ptr().add(r_off * self.hp.n_embd)
                                        },
                                        self.scratch.qsa_iq.as_mut_ptr(),
                                        qsa_w.q_proj.ne1 as i32,
                                        qsa_w.q_proj.ne0 as i32,
                                        qsa_w.q_proj.qt,
                                        q_cnt as u32,
                                    )?;
                                    k.qsa_prep_iq_rope(
                                        stream,
                                        self.scratch.qsa_iq.as_mut_ptr(),
                                        qsa_w.q_norm.as_f32_ptr(),
                                        unsafe { d_pos_base.add(r_off) },
                                        n_idx_h,
                                        self.hp.rope_dim_count as i32,
                                        self.hp.rope_freq_base,
                                        eps,
                                        q_cnt as i32,
                                    )?;
                                    k.qsa_select_topk(
                                        stream,
                                        self.scratch.qsa_iq.as_ptr(),
                                        kv_layer.kpool_pages.as_ptr(),
                                        d_tbl,
                                        self.scratch.qsa_scores.as_mut_ptr(),
                                        self.scratch.qsa_score_stride as i32,
                                        self.scratch.qsa_sel_idx.as_mut_ptr(),
                                        self.scratch.qsa_sel_cnt.as_mut_ptr(),
                                        self.scratch.qsa_max_sel as i32,
                                        n_idx_h,
                                        top_k_pools as i32,
                                        (m.start_pos + q0) as i32,
                                        q_cnt as i32,
                                        num_pages_i,
                                    )?;
                                    k.attn_gqa_sparse_fp8(
                                        stream,
                                        unsafe { self.scratch.conv_out.as_ptr().add(r_off * q_s) },
                                        kv_layer.k_pages.as_ptr(),
                                        kv_layer.v_pages.as_ptr(),
                                        kv_layer.k_scales.as_ptr(),
                                        kv_layer.v_scales.as_ptr(),
                                        d_tbl,
                                        self.scratch.qsa_sel_idx.as_ptr(),
                                        self.scratch.qsa_sel_cnt.as_ptr(),
                                        self.scratch.qsa_max_sel as i32,
                                        m.total_seq_len as i32,
                                        nh,
                                        nh_kv,
                                        kq_scale,
                                        q_cnt as u32,
                                        num_pages_i,
                                        unsafe {
                                            self.scratch.attn_out.as_mut_ptr().add(r_off * q_s)
                                        },
                                    )?;
                                    q0 += q_cnt;
                                }
                            } else {
                                k.attn_dkq256_fp8(
                                    stream,
                                    unsafe { self.scratch.conv_out.as_ptr().add(m.off * q_s) },
                                    kv_layer.k_pages.as_ptr(),
                                    kv_layer.v_pages.as_ptr(),
                                    kv_layer.k_scales.as_ptr(),
                                    kv_layer.v_scales.as_ptr(),
                                    unsafe { d_tok_base.add(m.pages_off) },
                                    std::ptr::null(),
                                    m.total_seq_len as i32,
                                    self.state_pool.page_size as i32,
                                    nh,
                                    nh_kv,
                                    hd,
                                    kq_scale,
                                    m.start_pos as i32,
                                    m.len as u32,
                                    unsafe { self.scratch.attn_out.as_mut_ptr().add(m.off * q_s) },
                                )?;
                            }
                        }
                        k.mul_sigmoid_gate(
                            stream,
                            self.scratch.attn_out.as_ptr(),
                            self.scratch.hc_gate.as_ptr(),
                            self.scratch.attn_out.as_mut_ptr(),
                            nt_i * nh * hd,
                        )?;
                        k.gemm_quant(
                            stream,
                            output.as_u8_ptr(),
                            self.scratch.attn_out.as_ptr(),
                            self.scratch.moe_out.as_mut_ptr(),
                            output.ne1 as i32,
                            output.ne0 as i32,
                            output.qt,
                            nt_u,
                        )?;
                    }
                }
                if let Some(lp) = self.lora.active().and_then(|a| a.layers[il].attn_out.as_ref()) {
                    lp.apply(
                        k,
                        stream,
                        self.scratch.attn_out.as_ptr(),
                        self.scratch.moe_out.as_mut_ptr(),
                        nt_i,
                    )?;
                }

                k.hc_post_combine_rmsnorm(
                    stream,
                    self.scratch.res_hc.as_ptr(),
                    self.scratch.moe_out.as_ptr(),
                    self.scratch.inject.as_ptr(),
                    layer.hc_ffn_norm.as_f32_ptr(),
                    self.scratch.res_hc.as_mut_ptr(),
                    self.scratch.xn.as_mut_ptr(),
                    n_embd,
                    hc,
                    nt_i,
                    eps,
                )?;

                let layer_all_gpu = self.calib_stats.is_none()
                    && self.layers[il]
                        .gpu_moe
                        .as_ref()
                        .is_some_and(|gm| gm.slot_to_exp.len() >= self.layers[il].ffn_gate_inp.ne1);
                run_hc_mix_opt_host_cur(
                    k,
                    stream,
                    &self.scratch.res_hc,
                    &layer.hc_ffn_norm,
                    &layer.hc_ffn_down,
                    &layer.hc_ffn_up,
                    Some(&layer.hc_ffn_inject),
                    &mut self.scratch.xn,
                    &mut self.scratch.lo,
                    &mut self.scratch.hc_gate,
                    &mut self.scratch.cur,
                    Some(&mut self.scratch.inject),
                    n_embd,
                    hc,
                    nt_i,
                    eps,
                    true,
                    if !layer_all_gpu && total_nt <= CPU_MOE_MAX_T {
                        Some(&mut self.scratch.h_cur.as_mut_slice()[..total_nt * self.hp.n_embd])
                    } else {
                        None
                    },
                )?;
            }

            Self::run_hybrid_moe_layer(
                k,
                stream,
                &self.d2h_ev,
                il,
                &mut self.layers[il],
                &mut self.cold_moe,
                self.spec_snaps.gdn_snaps.as_mut_ptr() as *mut u8,
                &mut self.staging,
                &mut self.scratch,
                &self.cpu_pool,
                &self.all_cpu_e2s,
                &self.hp,
                total_nt,
                false,
                self.allow_decode_promo,
                &mut staging_cursor,
                &mut self.stats.moe_lookups,
                &mut self.stats.moe_hits,
                self.calib_stats.as_deref_mut(),
            )?;

            if il + 1 < self.hp.block_count && self.layers[il + 1].ple.is_none() {
                k.hc_post_combine_rmsnorm(
                    stream,
                    self.scratch.res_hc.as_ptr(),
                    self.scratch.moe_out.as_ptr(),
                    self.scratch.inject.as_ptr(),
                    self.layers[il + 1].hc_attn_norm.as_f32_ptr(),
                    self.scratch.res_hc.as_mut_ptr(),
                    self.scratch.xn.as_mut_ptr(),
                    n_embd,
                    hc,
                    nt_i,
                    eps,
                )?;
                xn_attn_ready = true;
            } else {
                k.hc_post_combine(
                    stream,
                    self.scratch.res_hc.as_ptr(),
                    self.scratch.moe_out.as_ptr(),
                    self.scratch.inject.as_ptr(),
                    self.scratch.hc_gate.as_mut_ptr(),
                    n_embd,
                    hc,
                    nt_i,
                )?;
                std::mem::swap(&mut self.scratch.res_hc, &mut self.scratch.hc_gate);
                xn_attn_ready = false;
            }
        }

        Ok((row_slices, start_positions, total_nt))
    }

    /// Step `B` concurrent decoding sessions together (`sum_b (1 + k_b) <= 16`) in ONE shared weight read!
    pub fn step_swarm_batch(
        &mut self,
        items: &mut [SwarmStepItem<'_>],
    ) -> Result<Vec<SwarmStepOutput>, ModelError> {
        let b_cnt = items.len();
        if b_cnt == 0 {
            return Ok(Vec::new());
        }
        self.bind_host_thread_for_nt(b_cnt)?;
        let mut _step_span = airig_trace::SpanGuard::enter(
            airig_trace::TraceLane::GpuCompute,
            "qwen4_step_decode",
            None,
        );
        _step_span.add_work(0, b_cnt as u32);

        let eos = self.tokenizer.eos_token_id;
        let max_total = self.scratch.max_out_logits; // 16
        let per_slot_cap = (max_total / b_cnt).max(1);
        let snap_per_slot = self.spec_snaps.max_snaps / b_cnt;

        // 1. Draft speculative tokens per session using batched step0 MTP (for k=1) or per-item MTP + suffix extension
        let mut drafts_per_item: Vec<Vec<u32>> = Vec::with_capacity(b_cnt);
        let mut draft_dists_per_item: Vec<Option<Vec<TopKDist>>> = Vec::with_capacity(b_cnt);
        let mut tokens_per_item: Vec<Vec<u32>> = Vec::with_capacity(b_cnt);
        let mut snap_offsets: Vec<Option<usize>> = Vec::with_capacity(b_cnt);
        let mut step0_drafted: Vec<bool> = Vec::with_capacity(b_cnt);
        let mut snap_cursor = 0usize;
        let mut head_mode = HeadOutMode::Greedy;

        let lazy_grammar = self.screened_head.is_some()
            && !std::env::var("AIRIG_DISABLE_LAZY_GRAMMAR")
                .ok()
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));

        let mut k_budgets = Vec::with_capacity(b_cnt);
        let mut pos0s = Vec::with_capacity(b_cnt);
        let mut batch_step0_idxs = Vec::new();
        let mut copy_bypass_per_item: Vec<Option<Vec<u32>>> = vec![None; b_cnt];
        let mut copy_props_per_item: Vec<Vec<u32>> = vec![Vec::new(); b_cnt];
        let mut used_copy_per_item: Vec<bool> = vec![false; b_cnt];
        let has_mtp = self.mtp.is_some();
        for (bi, item) in items.iter().enumerate() {
            head_mode = head_mode.merge(HeadOutMode::for_single(
                self.hp.vocab_size,
                item.temperature,
                item.top_k,
                item.grammar.is_some() && !lazy_grammar,
            ));
            let max_drafts_by_rem = item.max_new_tokens.saturating_sub(1);
            let k_budget = item
                .spec_k
                .min(max_drafts_by_rem)
                .min(per_slot_cap.saturating_sub(1))
                .min(snap_per_slot);
            let wide_copy_cap = if b_cnt == 1 {
                snap_per_slot
                    .min(per_slot_cap.saturating_sub(1))
                    .min(max_drafts_by_rem)
            } else {
                k_budget
            };
            let sess_toks = &self
                .state_pool
                .get_session(&item.session_id)
                .ok_or_else(|| {
                    airig_scheduler::RadixKvError::SessionNotFound(item.session_id.clone())
                })?
                .tokens;
            let pos0 = sess_toks.len();
            if k_budget > 0 && item.grammar.is_none() {
                let ng = self
                    .session_ngrams
                    .entry(item.session_id.clone())
                    .or_default();
                ng.sync_history(sess_toks);
                let copy_cap = ng.copy_draft_cap(k_budget, wide_copy_cap);
                let (cvec, gram_len) =
                    ng.propose(sess_toks, item.anchor_tok, copy_cap, |t| t == eos);
                if !cvec.is_empty() {
                    copy_props_per_item[bi] = cvec.clone();
                    if ng.should_prefer_copy(cvec.len(), gram_len, has_mtp) {
                        copy_bypass_per_item[bi] = Some(cvec);
                    }
                }
            }
            if copy_bypass_per_item[bi].is_none()
                && k_budget == 1
                && item.grammar.is_none()
                && item.temperature <= 0.0
            {
                batch_step0_idxs.push(bi);
            }
            k_budgets.push(k_budget);
            pos0s.push(pos0);
        }

        let mut step0_map: Vec<Option<Vec<u32>>> = vec![None; b_cnt];
        if batch_step0_idxs.len() >= 2 && batch_step0_idxs.len() <= 8
            && let Some(mtp_eng) = self.mtp.as_mut()
        {
            let batch_reqs: Vec<(&str, u32, usize)> = batch_step0_idxs
                .iter()
                .map(|&bi| (items[bi].session_id.as_str(), items[bi].anchor_tok, pos0s[bi]))
                .collect();
            let drafted = mtp_eng.draft_step0_batch(
                &batch_reqs,
                eos,
                &self.tok_embd,
                &self.output,
                self.screened_head.as_mut(),
                &mut self.scratch.logits,
                &mut self.state_pool,
                &self.kernels,
                &self.stream,
            )?;
            for (k_i, &bi) in batch_step0_idxs.iter().enumerate() {
                step0_map[bi] = Some(drafted[k_i].into_iter().collect());
            }
        }

        for (bi, item) in items.iter_mut().enumerate() {
            let k_budget = k_budgets[bi];
            let pos0 = pos0s[bi];

            let (mut dvec, mut d_dists, ran_step0) =
                if let Some(cvec) = copy_bypass_per_item[bi].take() {
                    used_copy_per_item[bi] = true;
                    let cdists = (item.temperature > 0.0)
                        .then(|| cvec.iter().map(|&t| TopKDist::point_mass(t)).collect());
                    (cvec, cdists, false)
                } else if let Some(pre) = step0_map[bi].take() {
                    (pre, None, true)
                } else if k_budget > 0 && self.mtp.is_some() {
                let item_sp = SamplingParams {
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
                let mtp_eng = self.mtp.as_mut().unwrap();
                let res = mtp_eng.draft_tokens(
                    &item.session_id,
                    item.anchor_tok,
                    pos0,
                    k_budget,
                    self.spec_min_p,
                    eos,
                    (item.temperature > 0.0 && item.grammar.is_none()).then_some(&item_sp),
                    &self.tok_embd,
                    &self.output,
                    self.screened_head.as_mut(),
                    &mut self.scratch.logits,
                    &mut self.scratch.h_logits,
                    item.grammar.as_deref_mut(),
                    &self.vocab_bytes,
                    &mut self.state_pool,
                    &self.kernels,
                    &self.stream,
                )?;
                (res.tokens, res.dists, true)
            } else {
                (Vec::new(), None, false)
            };
            step0_drafted.push(ran_step0);

            if dvec.len() < k_budget && item.grammar.is_none() {
                if dvec.is_empty() && !copy_props_per_item[bi].is_empty() {
                    let ext = &copy_props_per_item[bi];
                    if item.temperature > 0.0 && d_dists.is_none() {
                        d_dists = Some(ext.iter().map(|&t| TopKDist::point_mass(t)).collect());
                    }
                    dvec.extend_from_slice(ext);
                } else if !dvec.is_empty() && d_dists.is_none() && item.temperature <= 0.0 {
                    let sess_toks = &self.state_pool.get_session(&item.session_id).unwrap().tokens;
                    if let Some(ng) = self.session_ngrams.get(&item.session_id) {
                        let mut tail = Vec::with_capacity(1 + dvec.len());
                        tail.push(item.anchor_tok);
                        tail.extend_from_slice(&dvec);
                        let (ext, _) = ng.propose_after_tail(
                            sess_toks,
                            &tail,
                            k_budget - dvec.len(),
                            |t| t == eos,
                        );
                        dvec.extend_from_slice(&ext);
                    }
                }
            }

            let k_len = dvec.len();
            if k_len > 0 && snap_cursor + k_len <= self.spec_snaps.max_snaps {
                snap_offsets.push(Some(snap_cursor));
                snap_cursor += k_len;
            } else if k_len > 0 {
                dvec.clear();
                snap_offsets.push(None);
            } else {
                snap_offsets.push(None);
            }

            let mut vtoks = Vec::with_capacity(1 + dvec.len());
            vtoks.push(item.anchor_tok);
            vtoks.extend_from_slice(&dvec);
            if d_dists.as_ref().is_some_and(|dd| dd.len() != dvec.len()) {
                d_dists = None;
            }
            drafts_per_item.push(dvec);
            draft_dists_per_item.push(d_dists);
            tokens_per_item.push(vtoks);
        }

        // 2. Run unified target trunk verification (`b_cnt == 1` uses clean single-seq fast path; `b_cnt > 1` batches!)
        self.allow_decode_promo = items.iter().any(|it| {
            self.session_gen_toks
                .get(&it.session_id)
                .copied()
                .unwrap_or(0)
                > 64
        });
        let any_pen = items.iter().any(|it| {
            (it.repetition_penalty > 0.0 && (it.repetition_penalty - 1.0).abs() > 1e-6)
                || it.presence_penalty.abs() > 1e-6
                || it.frequency_penalty.abs() > 1e-6
        });
        let mut row_slices: Vec<(usize, usize)> = Vec::with_capacity(b_cnt);
        let greedy_all: Vec<u32>;

        if b_cnt == 1 {
            let vtoks = &tokens_per_item[0];
            row_slices.push((0, vtoks.len()));
            if any_pen {
                self.forward_trunk_single(
                    &items[0].session_id,
                    vtoks,
                    vtoks.len(),
                    None,
                    snap_offsets[0],
                    false,
                )?;
                let pen_specs = self.prepare_swarm_penalties(items, &row_slices, &drafts_per_item)?;
                greedy_all = self.eval_cur_output_head(vtoks.len(), head_mode, &pen_specs)?;
            } else {
                greedy_all = self.forward_trunk_single(
                    &items[0].session_id,
                    vtoks,
                    vtoks.len(),
                    Some(head_mode),
                    snap_offsets[0],
                    false, // we sync MTP AFTER checking acceptance A!
                )?;
            }
        } else {
            let seqs: Vec<MultiSeqTrunkItem<'_>> = (0..b_cnt)
                .map(|bi| MultiSeqTrunkItem {
                    session_id: &items[bi].session_id,
                    tokens: &tokens_per_item[bi],
                    snap_off: snap_offsets[bi],
                })
                .collect();
            let (slices, _, total_nt) = self.forward_trunk_multi(&seqs)?;
            assert!(total_nt <= max_total);
            row_slices = slices;
            if any_pen {
                self.compute_tail_output_cur(total_nt, total_nt)?;
                let pen_specs = self.prepare_swarm_penalties(items, &row_slices, &drafts_per_item)?;
                greedy_all = self.eval_cur_output_head(total_nt, head_mode, &pen_specs)?;
            } else {
                greedy_all = self.eval_tail_output_head(total_nt, total_nt, head_mode)?;
            }
        }

        // 3. Verify each session's drafts, apply exact KV + GDN/PLE (+ QSA) rollback, and sync MTP KV!
        let mut outputs = Vec::with_capacity(b_cnt);
        let vocab_sz = self.hp.vocab_size;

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
            let item_needs_logits = (item.grammar.is_some() && !lazy_grammar)
                || item.temperature > 0.0
                || matches!(head_mode, HeadOutMode::FullLogits);

            let mut a = 0usize;
            let mut emitted = Vec::with_capacity(k_len + 1);
            let mut next_anchor = 0u32;
            let mut finished = false;

            if item.temperature > 0.0
                && item.grammar.is_none()
                && k_len > 0
                && let Some(ref q_dists) = draft_dists_per_item[bi]
                && q_dists.len() == k_len
            {
                let mut target_dists = Vec::with_capacity(w_len);
                for idx in 0..w_len {
                    let td = match head_mode {
                        HeadOutMode::TopK(k_stride) => {
                            let k_top = k_stride.clamp(1, airig_hip::ops::TOPK_LOGITS_MAX_K);
                            let k_item = if sp.top_k == 0 {
                                k_top
                            } else {
                                sp.top_k.min(k_top)
                            };
                            let base = (row_off + idx) * k_top;
                            TopKDist::from_topk_logits(
                                &self.scratch.h_topk_ids.as_slice()[base..base + k_item],
                                &self.scratch.h_topk_vals.as_slice()[base..base + k_item],
                                &sp,
                                eos,
                            )
                        }
                        _ => {
                            let row_start = (row_off + idx) * vocab_sz;
                            TopKDist::from_full_logits(
                                &self.scratch.h_logits.as_slice()[row_start..row_start + vocab_sz],
                                &sp,
                                eos,
                            )
                        }
                    };
                    target_dists.push(td);
                }
                let (a_raw, next_tok) =
                    verify_chain_traversal(dvec, q_dists, &target_dists, &mut next_u01);
                for &dtok in &dvec[..a_raw] {
                    if dtok == eos {
                        next_anchor = eos;
                        finished = true;
                        break;
                    }
                    emitted.push(dtok);
                    a += 1;
                    if emitted.len() >= item.max_new_tokens {
                        next_anchor = dtok;
                        finished = true;
                        break;
                    }
                }
                if !finished {
                    if next_tok == eos {
                        next_anchor = eos;
                        finished = true;
                    } else {
                        emitted.push(next_tok);
                        next_anchor = next_tok;
                        if emitted.len() >= item.max_new_tokens {
                            finished = true;
                        }
                    }
                }
            } else {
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
                                    &mut self.scratch.h_logits.as_mut_slice()
                                        [row_start..row_start + vocab_sz],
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

                    if pred == eos && item.grammar.is_none() {
                        next_anchor = eos;
                        finished = true;
                        break;
                    }
                    let mut final_pred = pred;
                    if item.grammar.is_some() {
                        let accepted_screened = {
                            let g = item.grammar.as_deref_mut().unwrap();
                            final_pred != eos && g.advance_token(&self.vocab_bytes, final_pred)
                        };
                        if !accepted_screened && !matches!(head_mode, HeadOutMode::FullLogits) {
                            // Lazy Grammar Redraw: recompute full logits ONLY for this single row.
                            self.eval_single_row_full_logits(row_off + idx, item, dvec, idx)?;
                            final_pred = verify_or_sample_from_logits(
                                &mut self.scratch.h_logits.as_mut_slice()[..vocab_sz],
                                draft_cand,
                                &sp,
                                item.grammar.as_deref_mut(),
                                &self.vocab_bytes,
                            );
                            if final_pred == eos {
                                next_anchor = eos;
                                finished = true;
                                break;
                            }
                            emitted.push(final_pred);
                            let g = item.grammar.as_deref_mut().unwrap();
                            let ok = g.advance_token(&self.vocab_bytes, final_pred);
                            next_anchor = final_pred;
                            if !ok || g.is_finished() || emitted.len() >= item.max_new_tokens {
                                finished = true;
                            }
                            break;
                        }
                        if final_pred == eos {
                            next_anchor = eos;
                            finished = true;
                            break;
                        }
                        emitted.push(final_pred);
                        let g = item.grammar.as_deref().unwrap();
                        if !accepted_screened || g.is_finished() {
                            next_anchor = final_pred;
                            finished = true;
                            if idx < k_len && final_pred == dvec[idx] {
                                a += 1;
                            }
                            break;
                        }
                    } else {
                        emitted.push(final_pred);
                    }
                    if idx < k_len && final_pred == dvec[idx] {
                        a += 1;
                    } else {
                        next_anchor = final_pred;
                        if emitted.len() >= item.max_new_tokens {
                            finished = true;
                        }
                        break;
                    }
                }
            }

            if a == k_len && !finished && emitted.len() < item.max_new_tokens {
                // Guarantee `next_anchor` is the final bonus prediction when all `k_len` drafts accepted
                next_anchor = *emitted.last().unwrap();
            }

            // Rollback rejected target draft tokens `(k_len - a)` from KV & GDN/PLE snapshots!
            let drop_cnt = k_len - a;
            if drop_cnt > 0 {
                self.state_pool.rollback_tail(&item.session_id, drop_cnt);
                if let Some(so) = snap_offsets[bi] {
                    let recr_slot = self.state_pool.get_session(&item.session_id).unwrap().recr_slot;
                    let slot = &mut self.state_pool.recr_slots[recr_slot];
                    let snap_idx = so + a;
                    slot.gdn_states.copy_slice_from_device(
                        0,
                        &self.spec_snaps.gdn_snaps,
                        snap_idx * self.spec_snaps.gdn_slot_stride,
                        self.spec_snaps.gdn_slot_stride,
                        &self.stream,
                    )?;
                    slot.conv_states.copy_slice_from_device(
                        0,
                        &self.spec_snaps.conv_snaps,
                        snap_idx * self.spec_snaps.conv_slot_stride,
                        self.spec_snaps.conv_slot_stride,
                        &self.stream,
                    )?;
                    slot.ple_state.copy_slice_from_device(
                        0,
                        &self.spec_snaps.ple_snaps,
                        snap_idx * self.spec_snaps.ple_slot_stride,
                        self.spec_snaps.ple_slot_stride,
                        &self.stream,
                    )?;
                    if self.state_pool.any_qsa && self.state_pool.n_attn_layers > 0 {
                        slot.qsa_k_tail.copy_slice_from_device(
                            0,
                            &self.spec_snaps.qsa_tail_snaps,
                            snap_idx * self.spec_snaps.qsa_tail_slot_stride,
                            self.state_pool.n_attn_layers * 384,
                            &self.stream,
                        )?;
                    }
                }
            }

            // Sync MTP KV over `[anchor_tok, d_0 .. d_{a-1}]` (`1 + a` accepted target tokens),
            // including turn-ending steps (`finished == true`) so multi-turn continuations stay 100% aligned!
            if let Some(ref mut mtp_eng) = self.mtp {
                let s_pos = self.state_pool.get_session(&item.session_id).unwrap().tokens.len() - (1 + a);
                mtp_eng.process_accepted(
                    &item.session_id,
                    &vtoks[..1 + a],
                    s_pos,
                    &self.scratch.res_hc,
                    row_off,
                    step0_drafted[bi],
                    &self.tok_embd,
                    &mut self.state_pool,
                    &self.kernels,
                    &self.stream,
                    None,
                    &[],
                )?;
            }

            if !copy_props_per_item[bi].is_empty()
                && let Some(ng) = self.session_ngrams.get_mut(&item.session_id)
            {
                ng.observe_outcome(
                    &copy_props_per_item[bi],
                    &emitted,
                    used_copy_per_item[bi],
                );
            }

            self.stats.drafts_proposed += k_len as u64;
            self.stats.drafts_accepted += a as u64;

            *self
                .session_gen_toks
                .entry(item.session_id.clone())
                .or_insert(0) += emitted.len();

            outputs.push(SwarmStepOutput {
                emitted_tokens: emitted,
                next_anchor_tok: next_anchor,
                drafts_proposed: k_len,
                drafts_accepted: a,
                finished,
            });
        }
        self.stream.synchronize()?;
        self.scratch.meta_cursor = 0;
        if let Some(ref mut mtp_eng) = self.mtp {
            mtp_eng.reset_meta_cursor();
        }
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

        if params.max_tokens > 0 && next_tok != self.tokenizer.eos_token_id {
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
                    spec_k: self.spec_k_default,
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
        let moe_hit_rate = if moe_lookups > 0 {
            moe_hits as f64 / moe_lookups as f64
        } else {
            1.0
        };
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
}

#[inline]
pub(crate) fn next_u01() -> f32 {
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

/// Lossless speculative rejection sampler (Chen et al. / Leviathan et al.) over GPU-extracted
/// sorted Top-K `(id, logit)` pairs (`K <= 64`, `< 1 KB` D2H instead of `5 MB`).
/// For deterministic draft `d` (`q(d) = 1`), accepts `d` with exact target probability `p(d)` and,
/// on rejection, samples from residual `p'(x != d) = p(x) / (1 - p(d))`, preserving `p` identically.
pub(crate) fn sample_or_verify_topk(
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

pub(crate) fn verify_or_sample_from_logits(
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

pub(crate) fn sample_from_logits(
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

    static RNG_STATE: std::sync::atomic::AtomicU64 =
        std::sync::atomic::AtomicU64::new(0x9E37_79B9_7F4A_7C15);
    let mut z = RNG_STATE
        .fetch_add(0x9E37_79B9_7F4A_7C15, std::sync::atomic::Ordering::Relaxed)
        .wrapping_add(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let r = ((z & 0x00ff_ffff) as f32) / (0x0100_0000 as f32) * params.top_p.clamp(0.05, 1.0);
    let mut cdf = 0.0f32;
    for (idx, p) in &probs {
        cdf += *p;
        if cdf >= r {
            return *idx as u32;
        }
    }
    probs[0].0 as u32
}
