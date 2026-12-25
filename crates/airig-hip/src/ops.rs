use crate::runtime::{DeviceBuffer, HipContext, HipError, HipFunction, HipStream};
use airig_gguf::QuantType;
use libc::c_void;
use std::sync::{Arc, OnceLock};

fn gdn_wy_disabled() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        std::env::var("AIRIG_DISABLE_GDN_WY")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

fn sparse_attn_wmma_disabled() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        std::env::var("AIRIG_DISABLE_SPARSE_WMMA")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

fn wmma_128_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("AIRIG_ENABLE_WMMA_128")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

const FLASH_DECODE_MAX_SPLITS: usize = 64;
const FLASH_DECODE_MAX_TOK_Q: usize = 16;
const FLASH_DECODE_MAX_SPLIT_TOK_PRODUCT: usize = 128;
const FLASH_DECODE_MAX_HEADS: usize = 24;
const MLA_FLASH_DECODE_MAX_SPLIT_TOK_PRODUCT: usize = 64;
const MLA_FLASH_DECODE_MAX_HEADS: usize = 64;
const TOPK_STAGE1_BLOCKS: usize = 32;
pub const TOPK_LOGITS_MAX_K: usize = 64;
pub const TOPK_LOGITS_MAX_NT: usize = 16;
pub const TOPK_LOGITS_MAX_VOCAB: usize = 262_144;
pub const HEAD_SCREEN_CANDIDATES: usize = 512;
pub const HEAD_SCREEN_MAX_NT: usize = 16;

pub struct FlashDecodeWorkspace {
    pub partial_acc: DeviceBuffer<f32>,
    pub partial_ml: DeviceBuffer<f32>,
}

pub struct MlaFlashDecodeWorkspace {
    pub partial_acc: DeviceBuffer<f32>,
    pub partial_ml: DeviceBuffer<f32>,
}

pub struct TopkLogitsWorkspace {
    pub s1_ids: DeviceBuffer<i32>,
    pub s1_vals: DeviceBuffer<f32>,
}

#[derive(Clone)]
pub struct HipKernels {
    pub ctx: Arc<HipContext>,
    pub rmsnorm_f32_grouped: HipFunction,
    pub hc_pre_gated_f32: HipFunction,
    pub hc_post_combine_f32: HipFunction,
    pub hc_post_combine_rmsnorm_f32: HipFunction,
    pub repeat_hc_f32: HipFunction,
    pub norm_gated_sigmoid_f32: HipFunction,
    pub silu_glu_f32: HipFunction,
    pub silu_glu_clamped_f32: HipFunction,
    pub silu_scale_inplace_f32: HipFunction,
    pub scale_sigmoid_mul_f32: HipFunction,
    pub add_f32: HipFunction,
    pub add_broadcast_hc_f32: HipFunction,
    pub hc_up_pregated_mt1_f32: HipFunction,
    pub hc_up_pregated_mt2_f32: HipFunction,
    pub hc_up_pregated_mt4_f32: HipFunction,
    pub hc_up_pregated_mt8_f32: HipFunction,
    pub hc_up_pregated_mt16_f32: HipFunction,
    pub hc_up_pregated_q8_0_mt1_f32: HipFunction,
    pub hc_up_pregated_q8_0_mt2_f32: HipFunction,
    pub hc_up_pregated_q8_0_mt4_f32: HipFunction,
    pub hc_up_pregated_q8_0_mt8_f32: HipFunction,
    pub hc_up_pregated_q8_0_mt16_f32: HipFunction,
    pub hc_up_pregated_wmma_bf16: HipFunction,
    pub hc_up_pregated_wmma_q8_0: HipFunction,
    pub shexp_gate_up_glu_mt1_f32: HipFunction,
    pub shexp_gate_up_glu_mt2_f32: HipFunction,
    pub shexp_gate_up_glu_mt4_f32: HipFunction,
    pub shexp_gate_up_glu_mt16_f32: HipFunction,
    pub shexp_gate_up_glu_q8_0_mt1_f32: HipFunction,
    pub shexp_gate_up_glu_q8_0_mt2_f32: HipFunction,
    pub shexp_gate_up_glu_q8_0_mt4_f32: HipFunction,
    pub shexp_gate_up_glu_q8_0_mt8_f32: HipFunction,
    pub shexp_gate_up_glu_q8_0_mt12_f32: HipFunction,
    pub shexp_down_sigmoid_acc_q6k_mt1: HipFunction,
    pub shexp_down_sigmoid_acc_q6k_mt4: HipFunction,
    pub shexp_down_sigmoid_acc_q6k_mt8: HipFunction,
    pub shexp_down_sigmoid_acc_q6k_mt12: HipFunction,
    pub shexp_down_sigmoid_acc_q8_0_mt1: HipFunction,
    pub shexp_down_sigmoid_acc_q8_0_mt4: HipFunction,
    pub shexp_down_sigmoid_acc_q8_0_mt8: HipFunction,
    pub shexp_down_sigmoid_acc_q8_0_mt12: HipFunction,
    pub shexp_down_sigmoid_acc_bf16_mt1: HipFunction,
    pub shexp_down_sigmoid_acc_bf16_mt4: HipFunction,
    pub shexp_down_sigmoid_acc_bf16_mt8: HipFunction,
    pub shexp_down_sigmoid_acc_bf16_mt12: HipFunction,
    pub hc_down_silu_inject_bf16_mt1: HipFunction,
    pub hc_down_silu_inject_bf16_mt2: HipFunction,
    pub hc_down_silu_inject_bf16_mt4: HipFunction,
    pub hc_down_silu_inject_bf16_mt8: HipFunction,
    pub hc_down_silu_inject_q8_0_mt1: HipFunction,
    pub hc_down_silu_inject_q8_0_mt2: HipFunction,
    pub hc_down_silu_inject_q8_0_mt4: HipFunction,
    pub hc_down_silu_inject_q8_0_mt8: HipFunction,
    pub ssm_conv1d_silu_f32: HipFunction,
    pub head_l2_norm_f32: HipFunction,
    pub gdn_step_decode_f32: HipFunction,
    pub gdn_prefill_wy_wmma_gfx12: HipFunction,
    pub gdn_step_f32: HipFunction,
    pub ple_gate_value_f32: HipFunction,
    pub ple_dilated_conv_silu_add_f32: HipFunction,
    pub imrope_neox_f32: HipFunction,
    pub split_q_gate_f32: HipFunction,
    pub mul_sigmoid_gate_f32: HipFunction,
    pub kv_fp8_append_f32: HipFunction,
    pub qkv_prep_rope_kv_fp8_f32: HipFunction,
    pub attn_dkq256_fp8_f32: HipFunction,
    pub attn_dkq256_fp8_wave32: HipFunction,
    pub attn_gqa_flash_decode_split_fp8_gfx12: HipFunction,
    pub attn_flash_decode_reduce_f32: HipFunction,
    pub attn_prefill_gqa_wmma_fp8_gfx12: HipFunction,
    pub flash_decode_ws: Arc<FlashDecodeWorkspace>,
    pub qsa_pool_keys_f32: HipFunction,
    pub qsa_select_mask_u8: HipFunction,
    pub gemm_quant_f32: HipFunction,
    pub gemm_f32_tiled_gfx12: HipFunction,
    pub gemm_quant_mt1_f32: HipFunction,
    pub gemm_quant_mt4_f32: HipFunction,
    pub gemm_quant_mt8_f32: HipFunction,
    pub gemm_quant_mt16_f32: HipFunction,
    pub gemm_quant_splitk_mt1_f32: HipFunction,
    pub gemm_quant_splitk_mt8_f32: HipFunction,
    pub gemm_q4k_mt1: HipFunction,
    pub gemm_q4k_mt2: HipFunction,
    pub gemm_q4k_mt4: HipFunction,
    pub gemm_q4k_mt8: HipFunction,
    pub gemm_q4k_mt12: HipFunction,
    pub gemm_q5k_mt1: HipFunction,
    pub gemm_q5k_mt2: HipFunction,
    pub gemm_q5k_mt4: HipFunction,
    pub gemm_q5k_mt8: HipFunction,
    pub gemm_q5k_mt12: HipFunction,
    pub gemm_q6k_mt1: HipFunction,
    pub gemm_q6k_mt2: HipFunction,
    pub gemm_q6k_mt4: HipFunction,
    pub gemm_q6k_mt8: HipFunction,
    pub gemm_q6k_mt12: HipFunction,
    pub gemm_q8_0_mt1: HipFunction,
    pub gemm_q8_0_mt2: HipFunction,
    pub gemm_q8_0_mt4: HipFunction,
    pub gemm_q8_0_mt8: HipFunction,
    pub gemm_q8_0_mt12: HipFunction,
    pub gemm_iq4xs_mt1: HipFunction,
    pub gemm_iq4xs_mt2: HipFunction,
    pub gemm_iq4xs_mt4: HipFunction,
    pub gemm_iq4xs_mt8: HipFunction,
    pub gemm_iq4xs_mt12: HipFunction,
    pub gemm_bf16_mt1: HipFunction,
    pub gemm_bf16_mt2: HipFunction,
    pub gemm_bf16_mt4: HipFunction,
    pub gemm_bf16_mt8: HipFunction,
    pub gemm_bf16_mt12: HipFunction,
    pub gemm_f32_mt1: HipFunction,
    pub gemm_f32_mt2: HipFunction,
    pub gemm_f32_mt4: HipFunction,
    pub gemm_f32_mt8: HipFunction,
    pub gemm_f32_mt12: HipFunction,
    pub gemm_dual_q4k_mt1: HipFunction,
    pub gemm_dual_q4k_mt4: HipFunction,
    pub gemm_dual_q4k_mt8: HipFunction,
    pub gemm_dual_q4k_mt12: HipFunction,
    pub gemm_dual_q5k_mt1: HipFunction,
    pub gemm_dual_q5k_mt4: HipFunction,
    pub gemm_dual_q5k_mt8: HipFunction,
    pub gemm_dual_q5k_mt12: HipFunction,
    pub gemm_dual_q6k_mt1: HipFunction,
    pub gemm_dual_q6k_mt4: HipFunction,
    pub gemm_dual_q6k_mt8: HipFunction,
    pub gemm_dual_q6k_mt12: HipFunction,
    pub gemm_dual_q8_0_mt1: HipFunction,
    pub gemm_dual_q8_0_mt4: HipFunction,
    pub gemm_dual_q8_0_mt8: HipFunction,
    pub gemm_dual_q8_0_mt12: HipFunction,
    pub gemm_dual_iq4xs_mt1: HipFunction,
    pub gemm_dual_iq4xs_mt4: HipFunction,
    pub gemm_dual_iq4xs_mt8: HipFunction,
    pub gemm_dual_iq4xs_mt12: HipFunction,
    pub gemm_dual_bf16_mt1: HipFunction,
    pub gemm_dual_bf16_mt4: HipFunction,
    pub gemm_dual_bf16_mt8: HipFunction,
    pub gemm_dual_bf16_mt12: HipFunction,
    pub gemm_splitk_bf16_mt1: HipFunction,
    pub gemm_splitk_bf16_mt2: HipFunction,
    pub gemm_splitk_bf16_mt4: HipFunction,
    pub gemm_splitk_bf16_mt8: HipFunction,
    pub gemm_splitk_bf16_mt12: HipFunction,
    pub gemm_splitk_q8_0_mt1: HipFunction,
    pub gemm_splitk_q8_0_mt2: HipFunction,
    pub gemm_splitk_q8_0_mt4: HipFunction,
    pub gemm_splitk_q8_0_mt8: HipFunction,
    pub gemm_splitk_q8_0_mt12: HipFunction,
    pub gemm_splitk_q6k_mt1: HipFunction,
    pub gemm_splitk_q6k_mt2: HipFunction,
    pub gemm_splitk_q6k_mt4: HipFunction,
    pub gemm_splitk_q6k_mt8: HipFunction,
    pub gemm_splitk_q6k_mt12: HipFunction,
    pub gemm_splitk_f32_mt1: HipFunction,
    pub gemm_splitk_f32_mt2: HipFunction,
    pub gemm_splitk_f32_mt4: HipFunction,
    pub gemm_splitk_f32_mt8: HipFunction,
    pub gemm_splitk_f32_mt12: HipFunction,
    pub gemm_quant_wmma_32x32: HipFunction,
    pub gemm_wmma_32x32_q8_0: HipFunction,
    pub gemm_quant_wmma_64x64: HipFunction,
    pub gemm_wmma_64x64_q4k: HipFunction,
    pub gemm_wmma_64x64_q5k: HipFunction,
    pub gemm_wmma_64x64_q6k: HipFunction,
    pub gemm_wmma_64x64_q8_0: HipFunction,
    pub gemm_wmma_64x64_iq4xs: HipFunction,
    pub gemm_wmma_64x64_bf16: HipFunction,
    pub gemm_wmma_128x128_q4k: HipFunction,
    pub gemm_wmma_128x128_q5k: HipFunction,
    pub gemm_wmma_128x128_q6k: HipFunction,
    pub gemm_wmma_128x128_q8_0: HipFunction,
    pub gemm_wmma_128x128_mxfp4: HipFunction,
    pub gemm_wmma_128x128_bf16: HipFunction,
    pub embed_gather_f32: HipFunction,
    pub moe_topk_softmax_f32: HipFunction,
    pub moe_topk_softmax_large_f32: HipFunction,
    pub moe_gate_up_resident_f32: HipFunction,
    pub moe_down_resident_accum_f32: HipFunction,
    pub moe_build_buckets_i32: HipFunction,
    pub moe_gate_up_bucketed_f32: HipFunction,
    pub moe_gate_up_bkt_iq3s: HipFunction,
    pub moe_gate_up_bkt_iq3xxs: HipFunction,
    pub moe_gate_up_bkt_iq2s: HipFunction,
    pub moe_gate_up_bkt_iq2xxs: HipFunction,
    pub moe_gate_up_bkt_q2_0: HipFunction,
    pub moe_gate_up_bkt_iq4xs: HipFunction,
    pub moe_gate_up_bkt_iq2xs: HipFunction,
    pub moe_gate_up_bkt_mxfp4: HipFunction,
    pub moe_gate_up_bkt_q4k: HipFunction,
    pub moe_gate_up_bkt_q5k: HipFunction,
    pub moe_gate_up_bkt_q6k: HipFunction,
    pub moe_gate_up_bkt_mb_mxfp4: HipFunction,
    pub moe_gate_up_bkt_mb_iq2xxs: HipFunction,
    pub moe_gate_up_bkt_mb_iq2s: HipFunction,
    pub moe_gate_up_bkt_mb_iq3s: HipFunction,
    pub moe_gate_up_bkt_mb10_mxfp4: HipFunction,
    pub moe_gate_up_bkt_mb10_iq2xxs: HipFunction,
    pub moe_gate_up_bkt_mb10_iq2s: HipFunction,
    pub moe_gate_up_bkt_mb10_iq3s: HipFunction,
    pub moe_wmma_gate_up_bucketed_gfx12: HipFunction,
    pub moe_wmma_gu_iq3xxs: HipFunction,
    pub moe_wmma_gu_iq2s: HipFunction,
    pub moe_wmma_gu_iq2xxs: HipFunction,
    pub moe_wmma_gu_iq3s: HipFunction,
    pub moe_wmma_gu_q2_0: HipFunction,
    pub moe_wmma_gu_iq4xs: HipFunction,
    pub moe_wmma_gu_iq2xs: HipFunction,
    pub moe_wmma_gu_mxfp4: HipFunction,
    pub moe_wmma_gu_q4k: HipFunction,
    pub moe_wmma_gu_q5k: HipFunction,
    pub moe_wmma_gu_q6k: HipFunction,
    pub moe_down_bucketed_write_f32: HipFunction,
    pub moe_down_bkt_w_iq3s: HipFunction,
    pub moe_down_bkt_w_iq4nl: HipFunction,
    pub moe_down_bkt_w_iq4xs: HipFunction,
    pub moe_down_bkt_w_q2_0: HipFunction,
    pub moe_down_bkt_w_iq3xxs: HipFunction,
    pub moe_down_bkt_w_iq2s: HipFunction,
    pub moe_down_bkt_w_iq2xxs: HipFunction,
    pub moe_down_bkt_w_iq2xs: HipFunction,
    pub moe_down_bkt_w_mxfp4: HipFunction,
    pub moe_down_bkt_w_q4k: HipFunction,
    pub moe_down_bkt_w_q5k: HipFunction,
    pub moe_down_bkt_w_q6k: HipFunction,
    pub moe_down_bkt_w_mb_mxfp4: HipFunction,
    pub moe_down_bkt_w_mb_iq2xxs: HipFunction,
    pub moe_down_bkt_w_mb_iq2s: HipFunction,
    pub moe_down_bkt_w_mb_iq3s: HipFunction,
    pub moe_down_bkt_w_mb10_mxfp4: HipFunction,
    pub moe_down_bkt_w_mb10_iq2xxs: HipFunction,
    pub moe_down_bkt_w_mb10_iq2s: HipFunction,
    pub moe_down_bkt_w_mb10_iq3s: HipFunction,
    pub moe_down_bkt_bf16_mxfp4: HipFunction,
    pub moe_down_bkt_bf16_q4k: HipFunction,
    pub moe_down_bkt_bf16_q5k: HipFunction,
    pub moe_down_bkt_bf16_q6k: HipFunction,
    pub moe_reduce_topk_f32: HipFunction,
    pub moe_reduce_topk_bf16_add_f32: HipFunction,
    pub moe_down_bucketed_atomic_f32: HipFunction,
    pub moe_down_bkt_a_iq3s: HipFunction,
    pub moe_down_bkt_a_iq4nl: HipFunction,
    pub moe_down_bkt_a_iq4xs: HipFunction,
    pub moe_down_bkt_a_q2_0: HipFunction,
    pub moe_down_bkt_a_iq3xxs: HipFunction,
    pub moe_down_bkt_a_iq2s: HipFunction,
    pub moe_down_bkt_a_iq2xxs: HipFunction,
    pub moe_down_bkt_a_iq2xs: HipFunction,
    pub moe_down_bkt_a_mxfp4: HipFunction,
    pub moe_down_bkt_a_q4k: HipFunction,
    pub moe_down_bkt_a_q5k: HipFunction,
    pub moe_down_bkt_a_q6k: HipFunction,
    pub moe_wmma_down_bucketed_atomic_gfx12: HipFunction,
    pub moe_wmma_dn_iq4nl: HipFunction,
    pub moe_wmma_dn_iq4xs: HipFunction,
    pub moe_wmma_dn_q2_0: HipFunction,
    pub moe_wmma_dn_iq3s: HipFunction,
    pub moe_wmma_dn_iq3xxs: HipFunction,
    pub moe_wmma_dn_iq2s: HipFunction,
    pub moe_wmma_dn_iq2xxs: HipFunction,
    pub moe_wmma_dn_iq2xs: HipFunction,
    pub moe_wmma_dn_mxfp4: HipFunction,
    pub moe_wmma_dn_q4k: HipFunction,
    pub moe_wmma_dn_q5k: HipFunction,
    pub moe_wmma_dn_q6k: HipFunction,
    pub moe_wmma_dn_bf16_mxfp4: HipFunction,
    pub moe_wmma_dn_bf16_q4k: HipFunction,
    pub moe_wmma_dn_bf16_q5k: HipFunction,
    pub moe_wmma_dn_bf16_q6k: HipFunction,
    pub argmax_f32: HipFunction,
    pub argmax_batch_f32: HipFunction,
    pub argmax_mapped_prob_f32: HipFunction,
    pub topk_logits_stage1_f32: HipFunction,
    pub topk_logits_stage2_f32: HipFunction,
    pub topk_logits_ws: Arc<TopkLogitsWorkspace>,
    pub moe_pack_d2h_f32: HipFunction,
    pub moe_pack_meta_d2h_i32: HipFunction,
    pub moe_topk_buckets_pack_f32: HipFunction,
    pub scatter_add_rows_f32: HipFunction,
    pub rmsnorm_noweight_f32: HipFunction,
    pub mhc_sinkhorn_pre_f32: HipFunction,
    pub mhc_post_combine_f32: HipFunction,
    pub mhc_post_combine_rmsnorm_noweight_f32: HipFunction,
    pub mailbox_ping_pong_u32: HipFunction,
    pub mhc_mean_4_f32: HipFunction,
    pub kda_gate_beta_f32: HipFunction,
    pub kda_step_decode_bf16: HipFunction,
    pub kda_step_prefill_bf16: HipFunction,
    pub moe_topk_sigmoid_bias_f32: HipFunction,
    pub batched_head_gemm_quant_f32: HipFunction,
    pub mla_kv_fp8_append_f32: HipFunction,
    pub layernorm_f32: HipFunction,
    pub kpool_compress_append_bf16: HipFunction,
    pub kpool_lightning_score_f32: HipFunction,
    pub kpool_topk_expand_i32: HipFunction,
    pub mla_nope_flash_decode_fp8_gfx12: HipFunction,
    pub mla_q_split_rope_interleave_f32: HipFunction,
    pub mla_split_kv_rope_append_bf16: HipFunction,
    pub dsa_idx_rope_append_bf16: HipFunction,
    pub dsa_lightning_score_f32: HipFunction,
    pub dsa_topk_select_i32: HipFunction,
    pub mla_rope_flash_decode_fp8_gfx12: HipFunction,
    pub mla_flash_decode_reduce_f32: HipFunction,
    pub mla_flash_decode_ws: Arc<std::sync::OnceLock<MlaFlashDecodeWorkspace>>,
    pub lora_down_bf16_f32: HipFunction,
    pub lora_up_add_bf16_f32: HipFunction,
    pub lora_u_ws: Arc<std::sync::OnceLock<DeviceBuffer<f32>>>,
    pub qsa_pool_paged_bf16: HipFunction,
    pub qsa_save_tail_f32: HipFunction,
    pub qsa_prep_iq_rope_f32: HipFunction,
    pub qsa_kpool_score_f32: HipFunction,
    pub attn_gqa_sparse_split_fp8_gfx12: HipFunction,
    pub attn_gqa_sparse_wmma_split_fp8_gfx12: HipFunction,
    pub apply_token_penalties_f32: HipFunction,
    pub moe_topk_sqrtsoftplus_bias_f32: HipFunction,
    pub moe_topk_sqrtsoftplus_buckets_pack_f32: HipFunction,
    pub moe_topk_sqrtsoftplus_psr_buckets_pack_f32: HipFunction,
    pub dsv41_hc_sinkhorn_f32: HipFunction,
    pub dsv41_hc_apply_pre_f32: HipFunction,
    pub dsv41_engram_inject_f32: HipFunction,
    pub dsv41_rope_tail_f32: HipFunction,
    pub dsv41_compressor_pool_r2_f32: HipFunction,
    pub dsv41_compressor_pool_r2_fp8_f32: HipFunction,
    pub dsv41_store_kv_fp16: HipFunction,
    pub dsv41_store_kv_fp8: HipFunction,
    pub dsv41_indexer_score_f32: HipFunction,
    pub dsv41_indexer_score_fp8_f32: HipFunction,
    pub dsv41_indexer_cand_pool_f32: HipFunction,
    pub dsv41_radix_topk_i32: HipFunction,
    pub dsv41_mla_attn_512_f32: HipFunction,
    pub dsv41_mla_attn_512_fp8_f32: HipFunction,
    pub dsv41_mla_attn_512_fp8_wmma_gfx12: HipFunction,
    pub dsv41_mla_attn_512_fp8_wmma_splitk_gfx12: HipFunction,
    pub dsv41_mla_splitk_reduce_f32: HipFunction,
    pub dsv41_rmsnorm_rope_store_kv_fp16_f32: HipFunction,
    pub batched_head_gemm_q8_0_mt1_f32: HipFunction,
    pub batched_head_gemm_q8_0_mt2_f32: HipFunction,
    pub batched_head_gemm_q8_0_mt4_f32: HipFunction,
    pub batched_head_gemm_q8_0_mt5_f32: HipFunction,
    pub batched_head_gemm_q8_0_mt8_f32: HipFunction,
    pub batched_head_gemm_q8_0_mt12_f32: HipFunction,
    pub cvt_f32_to_bf16_vec: HipFunction,
    pub cvt_bf16_to_f32_vec: HipFunction,
    pub dsv41_markov_add_bf16_f32: HipFunction,
    pub dsv41_dspark_conf_f32: HipFunction,
    pub pack_w2bit_quant_gfx12: HipFunction,
    pub quant_q8_1_screen_f32: HipFunction,
    pub head_screen_2bit_wmma_gfx12: HipFunction,
    pub head_pick_top4x128_f32: HipFunction,
    pub head_rescore_rows_f32: HipFunction,
    pub head_argmax_512_f32: HipFunction,
    pub head_topk_512_f32: HipFunction,
    pub batched_head_gemm_quant_mt5_f32: HipFunction,
    pub batched_head_gemm_quant_mt8_f32: HipFunction,
    pub batched_head_gemm_quant_mt16_f32: HipFunction,
    pub batched_head_gemm_wmma_32x32: HipFunction,
    pub vision_patch_linear_f32: HipFunction,
    pub vision_add_bias_f32: HipFunction,
    pub vision_gelu_f32: HipFunction,
    pub vision_qwen3_pos_embd_add_f32: HipFunction,
    pub vision_qkv_split_rope2d_f32: HipFunction,
    pub vision_full_attn_wmma_gfx12: HipFunction,
    pub vision_unfold_pad_f32: HipFunction,
    pub vision_dsv41_frame_tokens_f32: HipFunction,
    pub qkv_prep_mrope3d_kv_fp8_f32: HipFunction,
    pub moe_topk_sqrtsoftplus_bias_vl_f32: HipFunction,
}

impl HipKernels {
    pub fn load(ctx: Arc<HipContext>) -> Result<Self, HipError> {
        Ok(Self {
            rmsnorm_f32_grouped: ctx.function("rmsnorm_f32_grouped")?,
            hc_pre_gated_f32: ctx.function("hc_pre_gated_f32")?,
            hc_post_combine_f32: ctx.function("hc_post_combine_f32")?,
            hc_post_combine_rmsnorm_f32: ctx.function("hc_post_combine_rmsnorm_f32")?,
            repeat_hc_f32: ctx.function("repeat_hc_f32")?,
            norm_gated_sigmoid_f32: ctx.function("norm_gated_sigmoid_f32")?,
            silu_glu_f32: ctx.function("silu_glu_f32")?,
            silu_glu_clamped_f32: ctx.function("silu_glu_clamped_f32")?,
            silu_scale_inplace_f32: ctx.function("silu_scale_inplace_f32")?,
            scale_sigmoid_mul_f32: ctx.function("scale_sigmoid_mul_f32")?,
            add_f32: ctx.function("add_f32")?,
            add_broadcast_hc_f32: ctx.function("add_broadcast_hc_f32")?,
            hc_up_pregated_mt1_f32: ctx.function("hc_up_pregated_mt1_f32")?,
            hc_up_pregated_mt2_f32: ctx.function("hc_up_pregated_mt2_f32")?,
            hc_up_pregated_mt4_f32: ctx.function("hc_up_pregated_mt4_f32")?,
            hc_up_pregated_mt8_f32: ctx.function("hc_up_pregated_mt8_f32")?,
            hc_up_pregated_mt16_f32: ctx.function("hc_up_pregated_mt16_f32")?,
            hc_up_pregated_q8_0_mt1_f32: ctx.function("hc_up_pregated_q8_0_mt1_f32")?,
            hc_up_pregated_q8_0_mt2_f32: ctx.function("hc_up_pregated_q8_0_mt2_f32")?,
            hc_up_pregated_q8_0_mt4_f32: ctx.function("hc_up_pregated_q8_0_mt4_f32")?,
            hc_up_pregated_q8_0_mt8_f32: ctx.function("hc_up_pregated_q8_0_mt8_f32")?,
            hc_up_pregated_q8_0_mt16_f32: ctx.function("hc_up_pregated_q8_0_mt16_f32")?,
            hc_up_pregated_wmma_bf16: ctx.function("hc_up_pregated_wmma_bf16")?,
            hc_up_pregated_wmma_q8_0: ctx.function("hc_up_pregated_wmma_q8_0")?,
            shexp_gate_up_glu_mt1_f32: ctx.function("shexp_gate_up_glu_mt1_f32")?,
            shexp_gate_up_glu_mt2_f32: ctx.function("shexp_gate_up_glu_mt2_f32")?,
            shexp_gate_up_glu_mt4_f32: ctx.function("shexp_gate_up_glu_mt4_f32")?,
            shexp_gate_up_glu_mt16_f32: ctx.function("shexp_gate_up_glu_mt16_f32")?,
            shexp_gate_up_glu_q8_0_mt1_f32: ctx.function("shexp_gate_up_glu_q8_0_mt1_f32")?,
            shexp_gate_up_glu_q8_0_mt2_f32: ctx.function("shexp_gate_up_glu_q8_0_mt2_f32")?,
            shexp_gate_up_glu_q8_0_mt4_f32: ctx.function("shexp_gate_up_glu_q8_0_mt4_f32")?,
            shexp_gate_up_glu_q8_0_mt8_f32: ctx.function("shexp_gate_up_glu_q8_0_mt8_f32")?,
            shexp_gate_up_glu_q8_0_mt12_f32: ctx.function("shexp_gate_up_glu_q8_0_mt12_f32")?,
            shexp_down_sigmoid_acc_q6k_mt1: ctx.function("shexp_down_sigmoid_acc_q6k_mt1")?,
            shexp_down_sigmoid_acc_q6k_mt4: ctx.function("shexp_down_sigmoid_acc_q6k_mt4")?,
            shexp_down_sigmoid_acc_q6k_mt8: ctx.function("shexp_down_sigmoid_acc_q6k_mt8")?,
            shexp_down_sigmoid_acc_q6k_mt12: ctx.function("shexp_down_sigmoid_acc_q6k_mt12")?,
            shexp_down_sigmoid_acc_q8_0_mt1: ctx.function("shexp_down_sigmoid_acc_q8_0_mt1")?,
            shexp_down_sigmoid_acc_q8_0_mt4: ctx.function("shexp_down_sigmoid_acc_q8_0_mt4")?,
            shexp_down_sigmoid_acc_q8_0_mt8: ctx.function("shexp_down_sigmoid_acc_q8_0_mt8")?,
            shexp_down_sigmoid_acc_q8_0_mt12: ctx.function("shexp_down_sigmoid_acc_q8_0_mt12")?,
            shexp_down_sigmoid_acc_bf16_mt1: ctx.function("shexp_down_sigmoid_acc_bf16_mt1")?,
            shexp_down_sigmoid_acc_bf16_mt4: ctx.function("shexp_down_sigmoid_acc_bf16_mt4")?,
            shexp_down_sigmoid_acc_bf16_mt8: ctx.function("shexp_down_sigmoid_acc_bf16_mt8")?,
            shexp_down_sigmoid_acc_bf16_mt12: ctx.function("shexp_down_sigmoid_acc_bf16_mt12")?,
            hc_down_silu_inject_bf16_mt1: ctx.function("hc_down_silu_inject_bf16_mt1")?,
            hc_down_silu_inject_bf16_mt2: ctx.function("hc_down_silu_inject_bf16_mt2")?,
            hc_down_silu_inject_bf16_mt4: ctx.function("hc_down_silu_inject_bf16_mt4")?,
            hc_down_silu_inject_bf16_mt8: ctx.function("hc_down_silu_inject_bf16_mt8")?,
            hc_down_silu_inject_q8_0_mt1: ctx.function("hc_down_silu_inject_q8_0_mt1")?,
            hc_down_silu_inject_q8_0_mt2: ctx.function("hc_down_silu_inject_q8_0_mt2")?,
            hc_down_silu_inject_q8_0_mt4: ctx.function("hc_down_silu_inject_q8_0_mt4")?,
            hc_down_silu_inject_q8_0_mt8: ctx.function("hc_down_silu_inject_q8_0_mt8")?,
            ssm_conv1d_silu_f32: ctx.function("ssm_conv1d_silu_f32")?,
            head_l2_norm_f32: ctx.function("head_l2_norm_f32")?,
            gdn_step_decode_f32: ctx.function("gdn_step_decode_f32")?,
            gdn_prefill_wy_wmma_gfx12: ctx.function("gdn_prefill_wy_wmma_gfx12")?,
            gdn_step_f32: ctx.function("gdn_step_f32")?,
            ple_gate_value_f32: ctx.function("ple_gate_value_f32")?,
            ple_dilated_conv_silu_add_f32: ctx.function("ple_dilated_conv_silu_add_f32")?,
            imrope_neox_f32: ctx.function("imrope_neox_f32")?,
            split_q_gate_f32: ctx.function("split_q_gate_f32")?,
            mul_sigmoid_gate_f32: ctx.function("mul_sigmoid_gate_f32")?,
            kv_fp8_append_f32: ctx.function("kv_fp8_append_f32")?,
            qkv_prep_rope_kv_fp8_f32: ctx.function("qkv_prep_rope_kv_fp8_f32")?,
            attn_dkq256_fp8_f32: ctx.function("attn_dkq256_fp8_f32")?,
            attn_dkq256_fp8_wave32: ctx.function("attn_dkq256_fp8_wave32")?,
            attn_gqa_flash_decode_split_fp8_gfx12: ctx
                .function("attn_gqa_flash_decode_split_fp8_gfx12")?,
            attn_flash_decode_reduce_f32: ctx.function("attn_flash_decode_reduce_f32")?,
            attn_prefill_gqa_wmma_fp8_gfx12: ctx.function("attn_prefill_gqa_wmma_fp8_gfx12")?,
            flash_decode_ws: Arc::new(FlashDecodeWorkspace {
                partial_acc: DeviceBuffer::alloc(
                    FLASH_DECODE_MAX_SPLIT_TOK_PRODUCT * FLASH_DECODE_MAX_HEADS * 256,
                )?,
                partial_ml: DeviceBuffer::alloc(
                    FLASH_DECODE_MAX_SPLIT_TOK_PRODUCT * FLASH_DECODE_MAX_HEADS * 2,
                )?,
            }),
            qsa_pool_keys_f32: ctx.function("qsa_pool_keys_f32")?,
            qsa_select_mask_u8: ctx.function("qsa_select_mask_u8")?,
            gemm_quant_f32: ctx.function("gemm_quant_f32")?,
            gemm_f32_tiled_gfx12: ctx.function("gemm_f32_tiled_gfx12")?,
            gemm_quant_mt1_f32: ctx.function("gemm_quant_mt1_f32")?,
            gemm_quant_mt4_f32: ctx.function("gemm_quant_mt4_f32")?,
            gemm_quant_mt8_f32: ctx.function("gemm_quant_mt8_f32")?,
            gemm_quant_mt16_f32: ctx.function("gemm_quant_mt16_f32")?,
            gemm_quant_splitk_mt1_f32: ctx.function("gemm_quant_splitk_mt1_f32")?,
            gemm_quant_splitk_mt8_f32: ctx.function("gemm_quant_splitk_mt8_f32")?,
            gemm_q4k_mt1: ctx.function("gemm_q4k_mt1")?,
            gemm_q4k_mt2: ctx.function("gemm_q4k_mt2")?,
            gemm_q4k_mt4: ctx.function("gemm_q4k_mt4")?,
            gemm_q4k_mt8: ctx.function("gemm_q4k_mt8")?,
            gemm_q4k_mt12: ctx.function("gemm_q4k_mt12")?,
            gemm_q5k_mt1: ctx.function("gemm_q5k_mt1")?,
            gemm_q5k_mt2: ctx.function("gemm_q5k_mt2")?,
            gemm_q5k_mt4: ctx.function("gemm_q5k_mt4")?,
            gemm_q5k_mt8: ctx.function("gemm_q5k_mt8")?,
            gemm_q5k_mt12: ctx.function("gemm_q5k_mt12")?,
            gemm_q6k_mt1: ctx.function("gemm_q6k_mt1")?,
            gemm_q6k_mt2: ctx.function("gemm_q6k_mt2")?,
            gemm_q6k_mt4: ctx.function("gemm_q6k_mt4")?,
            gemm_q6k_mt8: ctx.function("gemm_q6k_mt8")?,
            gemm_q6k_mt12: ctx.function("gemm_q6k_mt12")?,
            gemm_q8_0_mt1: ctx.function("gemm_q8_0_mt1")?,
            gemm_q8_0_mt2: ctx.function("gemm_q8_0_mt2")?,
            gemm_q8_0_mt4: ctx.function("gemm_q8_0_mt4")?,
            gemm_q8_0_mt8: ctx.function("gemm_q8_0_mt8")?,
            gemm_q8_0_mt12: ctx.function("gemm_q8_0_mt12")?,
            gemm_iq4xs_mt1: ctx.function("gemm_iq4xs_mt1")?,
            gemm_iq4xs_mt2: ctx.function("gemm_iq4xs_mt2")?,
            gemm_iq4xs_mt4: ctx.function("gemm_iq4xs_mt4")?,
            gemm_iq4xs_mt8: ctx.function("gemm_iq4xs_mt8")?,
            gemm_iq4xs_mt12: ctx.function("gemm_iq4xs_mt12")?,
            gemm_bf16_mt1: ctx.function("gemm_bf16_mt1")?,
            gemm_bf16_mt2: ctx.function("gemm_bf16_mt2")?,
            gemm_bf16_mt4: ctx.function("gemm_bf16_mt4")?,
            gemm_bf16_mt8: ctx.function("gemm_bf16_mt8")?,
            gemm_bf16_mt12: ctx.function("gemm_bf16_mt12")?,
            gemm_f32_mt1: ctx.function("gemm_f32_mt1")?,
            gemm_f32_mt2: ctx.function("gemm_f32_mt2")?,
            gemm_f32_mt4: ctx.function("gemm_f32_mt4")?,
            gemm_f32_mt8: ctx.function("gemm_f32_mt8")?,
            gemm_f32_mt12: ctx.function("gemm_f32_mt12")?,
            gemm_dual_q4k_mt1: ctx.function("gemm_dual_q4k_mt1")?,
            gemm_dual_q4k_mt4: ctx.function("gemm_dual_q4k_mt4")?,
            gemm_dual_q4k_mt8: ctx.function("gemm_dual_q4k_mt8")?,
            gemm_dual_q4k_mt12: ctx.function("gemm_dual_q4k_mt12")?,
            gemm_dual_q5k_mt1: ctx.function("gemm_dual_q5k_mt1")?,
            gemm_dual_q5k_mt4: ctx.function("gemm_dual_q5k_mt4")?,
            gemm_dual_q5k_mt8: ctx.function("gemm_dual_q5k_mt8")?,
            gemm_dual_q5k_mt12: ctx.function("gemm_dual_q5k_mt12")?,
            gemm_dual_q6k_mt1: ctx.function("gemm_dual_q6k_mt1")?,
            gemm_dual_q6k_mt4: ctx.function("gemm_dual_q6k_mt4")?,
            gemm_dual_q6k_mt8: ctx.function("gemm_dual_q6k_mt8")?,
            gemm_dual_q6k_mt12: ctx.function("gemm_dual_q6k_mt12")?,
            gemm_dual_q8_0_mt1: ctx.function("gemm_dual_q8_0_mt1")?,
            gemm_dual_q8_0_mt4: ctx.function("gemm_dual_q8_0_mt4")?,
            gemm_dual_q8_0_mt8: ctx.function("gemm_dual_q8_0_mt8")?,
            gemm_dual_q8_0_mt12: ctx.function("gemm_dual_q8_0_mt12")?,
            gemm_dual_iq4xs_mt1: ctx.function("gemm_dual_iq4xs_mt1")?,
            gemm_dual_iq4xs_mt4: ctx.function("gemm_dual_iq4xs_mt4")?,
            gemm_dual_iq4xs_mt8: ctx.function("gemm_dual_iq4xs_mt8")?,
            gemm_dual_iq4xs_mt12: ctx.function("gemm_dual_iq4xs_mt12")?,
            gemm_dual_bf16_mt1: ctx.function("gemm_dual_bf16_mt1")?,
            gemm_dual_bf16_mt4: ctx.function("gemm_dual_bf16_mt4")?,
            gemm_dual_bf16_mt8: ctx.function("gemm_dual_bf16_mt8")?,
            gemm_dual_bf16_mt12: ctx.function("gemm_dual_bf16_mt12")?,
            gemm_splitk_bf16_mt1: ctx.function("gemm_splitk_bf16_mt1")?,
            gemm_splitk_bf16_mt2: ctx.function("gemm_splitk_bf16_mt2")?,
            gemm_splitk_bf16_mt4: ctx.function("gemm_splitk_bf16_mt4")?,
            gemm_splitk_bf16_mt8: ctx.function("gemm_splitk_bf16_mt8")?,
            gemm_splitk_bf16_mt12: ctx.function("gemm_splitk_bf16_mt12")?,
            gemm_splitk_q8_0_mt1: ctx.function("gemm_splitk_q8_0_mt1")?,
            gemm_splitk_q8_0_mt2: ctx.function("gemm_splitk_q8_0_mt2")?,
            gemm_splitk_q8_0_mt4: ctx.function("gemm_splitk_q8_0_mt4")?,
            gemm_splitk_q8_0_mt8: ctx.function("gemm_splitk_q8_0_mt8")?,
            gemm_splitk_q8_0_mt12: ctx.function("gemm_splitk_q8_0_mt12")?,
            gemm_splitk_q6k_mt1: ctx.function("gemm_splitk_q6k_mt1")?,
            gemm_splitk_q6k_mt2: ctx.function("gemm_splitk_q6k_mt2")?,
            gemm_splitk_q6k_mt4: ctx.function("gemm_splitk_q6k_mt4")?,
            gemm_splitk_q6k_mt8: ctx.function("gemm_splitk_q6k_mt8")?,
            gemm_splitk_q6k_mt12: ctx.function("gemm_splitk_q6k_mt12")?,
            gemm_splitk_f32_mt1: ctx.function("gemm_splitk_f32_mt1")?,
            gemm_splitk_f32_mt2: ctx.function("gemm_splitk_f32_mt2")?,
            gemm_splitk_f32_mt4: ctx.function("gemm_splitk_f32_mt4")?,
            gemm_splitk_f32_mt8: ctx.function("gemm_splitk_f32_mt8")?,
            gemm_splitk_f32_mt12: ctx.function("gemm_splitk_f32_mt12")?,
            gemm_quant_wmma_32x32: ctx.function("gemm_quant_wmma_32x32")?,
            gemm_wmma_32x32_q8_0: ctx.function("gemm_wmma_32x32_q8_0")?,
            gemm_quant_wmma_64x64: ctx.function("gemm_quant_wmma_64x64")?,
            gemm_wmma_64x64_q4k: ctx.function("gemm_wmma_64x64_q4k")?,
            gemm_wmma_64x64_q5k: ctx.function("gemm_wmma_64x64_q5k")?,
            gemm_wmma_64x64_q6k: ctx.function("gemm_wmma_64x64_q6k")?,
            gemm_wmma_64x64_q8_0: ctx.function("gemm_wmma_64x64_q8_0")?,
            gemm_wmma_64x64_iq4xs: ctx.function("gemm_wmma_64x64_iq4xs")?,
            gemm_wmma_64x64_bf16: ctx.function("gemm_wmma_64x64_bf16")?,
            gemm_wmma_128x128_q4k: ctx.function("gemm_wmma_128x128_q4k")?,
            gemm_wmma_128x128_q5k: ctx.function("gemm_wmma_128x128_q5k")?,
            gemm_wmma_128x128_q6k: ctx.function("gemm_wmma_128x128_q6k")?,
            gemm_wmma_128x128_q8_0: ctx.function("gemm_wmma_128x128_q8_0")?,
            gemm_wmma_128x128_mxfp4: ctx.function("gemm_wmma_128x128_mxfp4")?,
            gemm_wmma_128x128_bf16: ctx.function("gemm_wmma_128x128_bf16")?,
            embed_gather_f32: ctx.function("embed_gather_f32")?,
            moe_topk_softmax_f32: ctx.function("moe_topk_softmax_f32")?,
            moe_topk_softmax_large_f32: ctx.function("moe_topk_softmax_large_f32")?,
            moe_gate_up_resident_f32: ctx.function("moe_gate_up_resident_f32")?,
            moe_down_resident_accum_f32: ctx.function("moe_down_resident_accum_f32")?,
            moe_build_buckets_i32: ctx.function("moe_build_buckets_i32")?,
            moe_gate_up_bucketed_f32: ctx.function("moe_gate_up_bucketed_f32")?,
            moe_gate_up_bkt_iq3s: ctx.function("moe_gate_up_bkt_iq3s")?,
            moe_gate_up_bkt_iq3xxs: ctx.function("moe_gate_up_bkt_iq3xxs")?,
            moe_gate_up_bkt_iq2s: ctx.function("moe_gate_up_bkt_iq2s")?,
            moe_gate_up_bkt_iq2xxs: ctx.function("moe_gate_up_bkt_iq2xxs")?,
            moe_gate_up_bkt_q2_0: ctx.function("moe_gate_up_bkt_q2_0")?,
            moe_gate_up_bkt_iq4xs: ctx.function("moe_gate_up_bkt_iq4xs")?,
            moe_gate_up_bkt_iq2xs: ctx.function("moe_gate_up_bkt_iq2xs")?,
            moe_gate_up_bkt_mxfp4: ctx.function("moe_gate_up_bkt_mxfp4")?,
            moe_gate_up_bkt_q4k: ctx.function("moe_gate_up_bkt_q4k")?,
            moe_gate_up_bkt_q5k: ctx.function("moe_gate_up_bkt_q5k")?,
            moe_gate_up_bkt_q6k: ctx.function("moe_gate_up_bkt_q6k")?,
            moe_gate_up_bkt_mb_mxfp4: ctx.function("moe_gate_up_bkt_mb_mxfp4")?,
            moe_gate_up_bkt_mb_iq2xxs: ctx.function("moe_gate_up_bkt_mb_iq2xxs")?,
            moe_gate_up_bkt_mb_iq2s: ctx.function("moe_gate_up_bkt_mb_iq2s")?,
            moe_gate_up_bkt_mb_iq3s: ctx.function("moe_gate_up_bkt_mb_iq3s")?,
            moe_gate_up_bkt_mb10_mxfp4: ctx.function("moe_gate_up_bkt_mb10_mxfp4")?,
            moe_gate_up_bkt_mb10_iq2xxs: ctx.function("moe_gate_up_bkt_mb10_iq2xxs")?,
            moe_gate_up_bkt_mb10_iq2s: ctx.function("moe_gate_up_bkt_mb10_iq2s")?,
            moe_gate_up_bkt_mb10_iq3s: ctx.function("moe_gate_up_bkt_mb10_iq3s")?,
            moe_wmma_gate_up_bucketed_gfx12: ctx.function("moe_wmma_gate_up_bucketed_gfx12")?,
            moe_wmma_gu_iq3xxs: ctx.function("moe_wmma_gu_iq3xxs")?,
            moe_wmma_gu_iq2s: ctx.function("moe_wmma_gu_iq2s")?,
            moe_wmma_gu_iq2xxs: ctx.function("moe_wmma_gu_iq2xxs")?,
            moe_wmma_gu_iq3s: ctx.function("moe_wmma_gu_iq3s")?,
            moe_wmma_gu_q2_0: ctx.function("moe_wmma_gu_q2_0")?,
            moe_wmma_gu_iq4xs: ctx.function("moe_wmma_gu_iq4xs")?,
            moe_wmma_gu_iq2xs: ctx.function("moe_wmma_gu_iq2xs")?,
            moe_wmma_gu_mxfp4: ctx.function("moe_wmma_gu_mxfp4")?,
            moe_wmma_gu_q4k: ctx.function("moe_wmma_gu_q4k")?,
            moe_wmma_gu_q5k: ctx.function("moe_wmma_gu_q5k")?,
            moe_wmma_gu_q6k: ctx.function("moe_wmma_gu_q6k")?,
            moe_down_bucketed_write_f32: ctx.function("moe_down_bucketed_write_f32")?,
            moe_down_bkt_w_iq3s: ctx.function("moe_down_bkt_w_iq3s")?,
            moe_down_bkt_w_iq4nl: ctx.function("moe_down_bkt_w_iq4nl")?,
            moe_down_bkt_w_iq4xs: ctx.function("moe_down_bkt_w_iq4xs")?,
            moe_down_bkt_w_q2_0: ctx.function("moe_down_bkt_w_q2_0")?,
            moe_down_bkt_w_iq3xxs: ctx.function("moe_down_bkt_w_iq3xxs")?,
            moe_down_bkt_w_iq2s: ctx.function("moe_down_bkt_w_iq2s")?,
            moe_down_bkt_w_iq2xxs: ctx.function("moe_down_bkt_w_iq2xxs")?,
            moe_down_bkt_w_iq2xs: ctx.function("moe_down_bkt_w_iq2xs")?,
            moe_down_bkt_w_mxfp4: ctx.function("moe_down_bkt_w_mxfp4")?,
            moe_down_bkt_w_q4k: ctx.function("moe_down_bkt_w_q4k")?,
            moe_down_bkt_w_q5k: ctx.function("moe_down_bkt_w_q5k")?,
            moe_down_bkt_w_q6k: ctx.function("moe_down_bkt_w_q6k")?,
            moe_down_bkt_w_mb_mxfp4: ctx.function("moe_down_bkt_w_mb_mxfp4")?,
            moe_down_bkt_w_mb_iq2xxs: ctx.function("moe_down_bkt_w_mb_iq2xxs")?,
            moe_down_bkt_w_mb_iq2s: ctx.function("moe_down_bkt_w_mb_iq2s")?,
            moe_down_bkt_w_mb_iq3s: ctx.function("moe_down_bkt_w_mb_iq3s")?,
            moe_down_bkt_w_mb10_mxfp4: ctx.function("moe_down_bkt_w_mb10_mxfp4")?,
            moe_down_bkt_w_mb10_iq2xxs: ctx.function("moe_down_bkt_w_mb10_iq2xxs")?,
            moe_down_bkt_w_mb10_iq2s: ctx.function("moe_down_bkt_w_mb10_iq2s")?,
            moe_down_bkt_w_mb10_iq3s: ctx.function("moe_down_bkt_w_mb10_iq3s")?,
            moe_down_bkt_bf16_mxfp4: ctx.function("moe_down_bkt_bf16_mxfp4")?,
            moe_down_bkt_bf16_q4k: ctx.function("moe_down_bkt_bf16_q4k")?,
            moe_down_bkt_bf16_q5k: ctx.function("moe_down_bkt_bf16_q5k")?,
            moe_down_bkt_bf16_q6k: ctx.function("moe_down_bkt_bf16_q6k")?,
            moe_reduce_topk_f32: ctx.function("moe_reduce_topk_f32")?,
            moe_reduce_topk_bf16_add_f32: ctx.function("moe_reduce_topk_bf16_add_f32")?,
            moe_down_bucketed_atomic_f32: ctx.function("moe_down_bucketed_atomic_f32")?,
            moe_down_bkt_a_iq3s: ctx.function("moe_down_bkt_a_iq3s")?,
            moe_down_bkt_a_iq4nl: ctx.function("moe_down_bkt_a_iq4nl")?,
            moe_down_bkt_a_iq4xs: ctx.function("moe_down_bkt_a_iq4xs")?,
            moe_down_bkt_a_q2_0: ctx.function("moe_down_bkt_a_q2_0")?,
            moe_down_bkt_a_iq3xxs: ctx.function("moe_down_bkt_a_iq3xxs")?,
            moe_down_bkt_a_iq2s: ctx.function("moe_down_bkt_a_iq2s")?,
            moe_down_bkt_a_iq2xxs: ctx.function("moe_down_bkt_a_iq2xxs")?,
            moe_down_bkt_a_iq2xs: ctx.function("moe_down_bkt_a_iq2xs")?,
            moe_down_bkt_a_mxfp4: ctx.function("moe_down_bkt_a_mxfp4")?,
            moe_down_bkt_a_q4k: ctx.function("moe_down_bkt_a_q4k")?,
            moe_down_bkt_a_q5k: ctx.function("moe_down_bkt_a_q5k")?,
            moe_down_bkt_a_q6k: ctx.function("moe_down_bkt_a_q6k")?,
            moe_wmma_down_bucketed_atomic_gfx12: ctx.function("moe_wmma_down_bucketed_atomic_gfx12")?,
            moe_wmma_dn_iq4nl: ctx.function("moe_wmma_dn_iq4nl")?,
            moe_wmma_dn_iq4xs: ctx.function("moe_wmma_dn_iq4xs")?,
            moe_wmma_dn_q2_0: ctx.function("moe_wmma_dn_q2_0")?,
            moe_wmma_dn_iq3s: ctx.function("moe_wmma_dn_iq3s")?,
            moe_wmma_dn_iq3xxs: ctx.function("moe_wmma_dn_iq3xxs")?,
            moe_wmma_dn_iq2s: ctx.function("moe_wmma_dn_iq2s")?,
            moe_wmma_dn_iq2xxs: ctx.function("moe_wmma_dn_iq2xxs")?,
            moe_wmma_dn_iq2xs: ctx.function("moe_wmma_dn_iq2xs")?,
            moe_wmma_dn_mxfp4: ctx.function("moe_wmma_dn_mxfp4")?,
            moe_wmma_dn_q4k: ctx.function("moe_wmma_dn_q4k")?,
            moe_wmma_dn_q5k: ctx.function("moe_wmma_dn_q5k")?,
            moe_wmma_dn_q6k: ctx.function("moe_wmma_dn_q6k")?,
            moe_wmma_dn_bf16_mxfp4: ctx.function("moe_wmma_dn_bf16_mxfp4")?,
            moe_wmma_dn_bf16_q4k: ctx.function("moe_wmma_dn_bf16_q4k")?,
            moe_wmma_dn_bf16_q5k: ctx.function("moe_wmma_dn_bf16_q5k")?,
            moe_wmma_dn_bf16_q6k: ctx.function("moe_wmma_dn_bf16_q6k")?,
            argmax_f32: ctx.function("argmax_f32")?,
            argmax_batch_f32: ctx.function("argmax_batch_f32")?,
            argmax_mapped_prob_f32: ctx.function("argmax_mapped_prob_f32")?,
            topk_logits_stage1_f32: ctx.function("topk_logits_stage1_f32")?,
            topk_logits_stage2_f32: ctx.function("topk_logits_stage2_f32")?,
            topk_logits_ws: Arc::new(TopkLogitsWorkspace {
                s1_ids: DeviceBuffer::alloc(
                    TOPK_LOGITS_MAX_NT * TOPK_STAGE1_BLOCKS * TOPK_LOGITS_MAX_K,
                )?,
                s1_vals: DeviceBuffer::alloc(
                    TOPK_LOGITS_MAX_NT * TOPK_STAGE1_BLOCKS * TOPK_LOGITS_MAX_K,
                )?,
            }),
            moe_pack_d2h_f32: ctx.function("moe_pack_d2h_f32")?,
            moe_pack_meta_d2h_i32: ctx.function("moe_pack_meta_d2h_i32")?,
            moe_topk_buckets_pack_f32: ctx.function("moe_topk_buckets_pack_f32")?,
            scatter_add_rows_f32: ctx.function("scatter_add_rows_f32")?,
            rmsnorm_noweight_f32: ctx.function("rmsnorm_noweight_f32")?,
            mhc_sinkhorn_pre_f32: ctx.function("mhc_sinkhorn_pre_f32")?,
            mhc_post_combine_f32: ctx.function("mhc_post_combine_f32")?,
            mhc_post_combine_rmsnorm_noweight_f32: ctx
                .function("mhc_post_combine_rmsnorm_noweight_f32")?,
            mailbox_ping_pong_u32: ctx.function("mailbox_ping_pong_u32")?,
            mhc_mean_4_f32: ctx.function("mhc_mean_4_f32")?,
            kda_gate_beta_f32: ctx.function("kda_gate_beta_f32")?,
            kda_step_decode_bf16: ctx.function("kda_step_decode_bf16")?,
            kda_step_prefill_bf16: ctx.function("kda_step_prefill_bf16")?,
            moe_topk_sigmoid_bias_f32: ctx.function("moe_topk_sigmoid_bias_f32")?,
            batched_head_gemm_quant_f32: ctx.function("batched_head_gemm_quant_f32")?,
            mla_kv_fp8_append_f32: ctx.function("mla_kv_fp8_append_f32")?,
            layernorm_f32: ctx.function("layernorm_f32")?,
            kpool_compress_append_bf16: ctx.function("kpool_compress_append_bf16")?,
            kpool_lightning_score_f32: ctx.function("kpool_lightning_score_f32")?,
            kpool_topk_expand_i32: ctx.function("kpool_topk_expand_i32")?,
            mla_nope_flash_decode_fp8_gfx12: ctx.function("mla_nope_flash_decode_fp8_gfx12")?,
            mla_q_split_rope_interleave_f32: ctx.function("mla_q_split_rope_interleave_f32")?,
            mla_split_kv_rope_append_bf16: ctx.function("mla_split_kv_rope_append_bf16")?,
            dsa_idx_rope_append_bf16: ctx.function("dsa_idx_rope_append_bf16")?,
            dsa_lightning_score_f32: ctx.function("dsa_lightning_score_f32")?,
            dsa_topk_select_i32: ctx.function("dsa_topk_select_i32")?,
            mla_rope_flash_decode_fp8_gfx12: ctx.function("mla_rope_flash_decode_fp8_gfx12")?,
            mla_flash_decode_reduce_f32: ctx.function("mla_flash_decode_reduce_f32")?,
            mla_flash_decode_ws: Arc::new(std::sync::OnceLock::new()),
            lora_down_bf16_f32: ctx.function("lora_down_bf16_f32")?,
            lora_up_add_bf16_f32: ctx.function("lora_up_add_bf16_f32")?,
            lora_u_ws: Arc::new(std::sync::OnceLock::new()),
            qsa_pool_paged_bf16: ctx.function("qsa_pool_paged_bf16")?,
            qsa_save_tail_f32: ctx.function("qsa_save_tail_f32")?,
            qsa_prep_iq_rope_f32: ctx.function("qsa_prep_iq_rope_f32")?,
            qsa_kpool_score_f32: ctx.function("qsa_kpool_score_f32")?,
            attn_gqa_sparse_split_fp8_gfx12: ctx.function("attn_gqa_sparse_split_fp8_gfx12")?,
            attn_gqa_sparse_wmma_split_fp8_gfx12: ctx
                .function("attn_gqa_sparse_wmma_split_fp8_gfx12")?,
            apply_token_penalties_f32: ctx.function("apply_token_penalties_f32")?,
            moe_topk_sqrtsoftplus_bias_f32: ctx.function("moe_topk_sqrtsoftplus_bias_f32")?,
            moe_topk_sqrtsoftplus_buckets_pack_f32: ctx
                .function("moe_topk_sqrtsoftplus_buckets_pack_f32")?,
            moe_topk_sqrtsoftplus_psr_buckets_pack_f32: ctx
                .function("moe_topk_sqrtsoftplus_psr_buckets_pack_f32")?,
            dsv41_hc_sinkhorn_f32: ctx.function("dsv41_hc_sinkhorn_f32")?,
            dsv41_hc_apply_pre_f32: ctx.function("dsv41_hc_apply_pre_f32")?,
            dsv41_engram_inject_f32: ctx.function("dsv41_engram_inject_f32")?,
            dsv41_rope_tail_f32: ctx.function("dsv41_rope_tail_f32")?,
            dsv41_compressor_pool_r2_f32: ctx.function("dsv41_compressor_pool_r2_f32")?,
            dsv41_compressor_pool_r2_fp8_f32: ctx.function("dsv41_compressor_pool_r2_fp8_f32")?,
            dsv41_store_kv_fp16: ctx.function("dsv41_store_kv_fp16")?,
            dsv41_store_kv_fp8: ctx.function("dsv41_store_kv_fp8")?,
            dsv41_indexer_score_f32: ctx.function("dsv41_indexer_score_f32")?,
            dsv41_indexer_score_fp8_f32: ctx.function("dsv41_indexer_score_fp8_f32")?,
            dsv41_indexer_cand_pool_f32: ctx.function("dsv41_indexer_cand_pool_f32")?,
            dsv41_radix_topk_i32: ctx.function("dsv41_radix_topk_i32")?,
            dsv41_mla_attn_512_f32: ctx.function("dsv41_mla_attn_512_f32")?,
            dsv41_mla_attn_512_fp8_f32: ctx.function("dsv41_mla_attn_512_fp8_f32")?,
            dsv41_mla_attn_512_fp8_wmma_gfx12: ctx.function("dsv41_mla_attn_512_fp8_wmma_gfx12")?,
            dsv41_mla_attn_512_fp8_wmma_splitk_gfx12: ctx
                .function("dsv41_mla_attn_512_fp8_wmma_splitk_gfx12")?,
            dsv41_mla_splitk_reduce_f32: ctx.function("dsv41_mla_splitk_reduce_f32")?,
            dsv41_rmsnorm_rope_store_kv_fp16_f32: ctx
                .function("dsv41_rmsnorm_rope_store_kv_fp16_f32")?,
            batched_head_gemm_q8_0_mt1_f32: ctx.function("batched_head_gemm_q8_0_mt1_f32")?,
            batched_head_gemm_q8_0_mt2_f32: ctx.function("batched_head_gemm_q8_0_mt2_f32")?,
            batched_head_gemm_q8_0_mt4_f32: ctx.function("batched_head_gemm_q8_0_mt4_f32")?,
            batched_head_gemm_q8_0_mt5_f32: ctx.function("batched_head_gemm_q8_0_mt5_f32")?,
            batched_head_gemm_q8_0_mt8_f32: ctx.function("batched_head_gemm_q8_0_mt8_f32")?,
            batched_head_gemm_q8_0_mt12_f32: ctx.function("batched_head_gemm_q8_0_mt12_f32")?,
            cvt_f32_to_bf16_vec: ctx.function("cvt_f32_to_bf16_vec")?,
            cvt_bf16_to_f32_vec: ctx.function("cvt_bf16_to_f32_vec")?,
            dsv41_markov_add_bf16_f32: ctx.function("dsv41_markov_add_bf16_f32")?,
            dsv41_dspark_conf_f32: ctx.function("dsv41_dspark_conf_f32")?,
            pack_w2bit_quant_gfx12: ctx.function("pack_w2bit_quant_gfx12")?,
            quant_q8_1_screen_f32: ctx.function("quant_q8_1_screen_f32")?,
            head_screen_2bit_wmma_gfx12: ctx.function("head_screen_2bit_wmma_gfx12")?,
            head_pick_top4x128_f32: ctx.function("head_pick_top4x128_f32")?,
            head_rescore_rows_f32: ctx.function("head_rescore_rows_f32")?,
            head_argmax_512_f32: ctx.function("head_argmax_512_f32")?,
            head_topk_512_f32: ctx.function("head_topk_512_f32")?,
            batched_head_gemm_quant_mt5_f32: ctx.function("batched_head_gemm_quant_mt5_f32")?,
            batched_head_gemm_quant_mt8_f32: ctx.function("batched_head_gemm_quant_mt8_f32")?,
            batched_head_gemm_quant_mt16_f32: ctx.function("batched_head_gemm_quant_mt16_f32")?,
            batched_head_gemm_wmma_32x32: ctx.function("batched_head_gemm_wmma_32x32")?,
            vision_patch_linear_f32: ctx.function("vision_patch_linear_f32")?,
            vision_add_bias_f32: ctx.function("vision_add_bias_f32")?,
            vision_gelu_f32: ctx.function("vision_gelu_f32")?,
            vision_qwen3_pos_embd_add_f32: ctx.function("vision_qwen3_pos_embd_add_f32")?,
            vision_qkv_split_rope2d_f32: ctx.function("vision_qkv_split_rope2d_f32")?,
            vision_full_attn_wmma_gfx12: ctx.function("vision_full_attn_wmma_gfx12")?,
            vision_unfold_pad_f32: ctx.function("vision_unfold_pad_f32")?,
            vision_dsv41_frame_tokens_f32: ctx.function("vision_dsv41_frame_tokens_f32")?,
            qkv_prep_mrope3d_kv_fp8_f32: ctx.function("qkv_prep_mrope3d_kv_fp8_f32")?,
            moe_topk_sqrtsoftplus_bias_vl_f32: ctx.function("moe_topk_sqrtsoftplus_bias_vl_f32")?,
            ctx,
        })
    }

    fn ensure_mla_ws(&self) -> Result<&MlaFlashDecodeWorkspace, HipError> {
        if let Some(ws) = self.mla_flash_decode_ws.get() {
            return Ok(ws);
        }
        let ws = MlaFlashDecodeWorkspace {
            partial_acc: DeviceBuffer::alloc(
                MLA_FLASH_DECODE_MAX_SPLIT_TOK_PRODUCT * MLA_FLASH_DECODE_MAX_HEADS * 512,
            )?,
            partial_ml: DeviceBuffer::alloc(
                MLA_FLASH_DECODE_MAX_SPLIT_TOK_PRODUCT * MLA_FLASH_DECODE_MAX_HEADS * 2,
            )?,
        };
        let _ = self.mla_flash_decode_ws.set(ws);
        Ok(self.mla_flash_decode_ws.get().unwrap())
    }

    pub fn rmsnorm_grouped(
        &self,
        stream: &HipStream,
        x: *const f32,
        w: *const f32,
        out: *mut f32,
        n_rows: u32,
        norm_dim: i32,
        stride_w_cols: i32,
        eps: f32,
    ) -> Result<(), HipError> {
        if n_rows == 0 {
            return Ok(());
        }
        let stride_w_cols = stride_w_cols.max(1);
        let mut args: [*mut c_void; 6] = [
            &x as *const _ as *mut c_void,
            &w as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
            &norm_dim as *const _ as *mut c_void,
            &stride_w_cols as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
        ];
        unsafe {
            self.rmsnorm_f32_grouped
                .launch((n_rows, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn hc_pre_gated(
        &self,
        stream: &HipStream,
        xn: *const f32,
        gate: *const f32,
        out: *mut f32,
        n_embd: i32,
        hc: i32,
        n_tokens: i32,
    ) -> Result<(), HipError> {
        let total = (n_embd * n_tokens) as u32;
        let blocks = total.div_ceil(256);
        let mut args: [*mut c_void; 6] = [
            &xn as *const _ as *mut c_void,
            &gate as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &hc as *const _ as *mut c_void,
            &n_tokens as *const _ as *mut c_void,
        ];
        unsafe {
            self.hc_pre_gated_f32
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn hc_post_combine(
        &self,
        stream: &HipStream,
        res: *const f32,
        block_out: *const f32,
        inject: *const f32,
        out: *mut f32,
        n_embd: i32,
        hc: i32,
        n_tokens: i32,
    ) -> Result<(), HipError> {
        let total = (n_embd * hc * n_tokens) as u32;
        let blocks = total.div_ceil(256);
        let mut args: [*mut c_void; 7] = [
            &res as *const _ as *mut c_void,
            &block_out as *const _ as *mut c_void,
            &inject as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &hc as *const _ as *mut c_void,
            &n_tokens as *const _ as *mut c_void,
        ];
        unsafe {
            self.hc_post_combine_f32
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_post_combine_rmsnorm(
        &self,
        stream: &HipStream,
        res: *const f32,
        block_out: *const f32,
        inject: *const f32,
        norm_w: *const f32,
        res_out: *mut f32,
        xn_out: *mut f32,
        n_embd: i32,
        hc: i32,
        n_tokens: i32,
        eps: f32,
    ) -> Result<(), HipError> {
        let mut args: [*mut c_void; 10] = [
            &res as *const _ as *mut c_void,
            &block_out as *const _ as *mut c_void,
            &inject as *const _ as *mut c_void,
            &norm_w as *const _ as *mut c_void,
            &res_out as *const _ as *mut c_void,
            &xn_out as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &hc as *const _ as *mut c_void,
            &n_tokens as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
        ];
        unsafe {
            self.hc_post_combine_rmsnorm_f32.launch(
                ((n_tokens * hc) as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    pub fn repeat_hc(
        &self,
        stream: &HipStream,
        x: *const f32,
        out: *mut f32,
        n_embd: i32,
        hc: i32,
        n_tokens: i32,
    ) -> Result<(), HipError> {
        let blocks = ((n_embd * hc * n_tokens) as u32).div_ceil(256);
        let mut args: [*mut c_void; 5] = [
            &x as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &hc as *const _ as *mut c_void,
            &n_tokens as *const _ as *mut c_void,
        ];
        unsafe {
            self.repeat_hc_f32
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn norm_gated_sigmoid(
        &self,
        stream: &HipStream,
        x: *const f32,
        w: *const f32,
        z: *const f32,
        out: *mut f32,
        norm_dim: i32,
        total_rows: i32,
        eps: f32,
    ) -> Result<(), HipError> {
        let mut args: [*mut c_void; 7] = [
            &x as *const _ as *mut c_void,
            &w as *const _ as *mut c_void,
            &z as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
            &norm_dim as *const _ as *mut c_void,
            &total_rows as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
        ];
        unsafe {
            self.norm_gated_sigmoid_f32
                .launch((total_rows as u32, 1, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn silu_glu(
        &self,
        stream: &HipStream,
        gate: *const f32,
        up: *const f32,
        out: *mut f32,
        n: i32,
    ) -> Result<(), HipError> {
        let blocks = (n as u32).div_ceil(256);
        let mut args: [*mut c_void; 4] = [
            &gate as *const _ as *mut c_void,
            &up as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
            &n as *const _ as *mut c_void,
        ];
        unsafe {
            self.silu_glu_f32
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn silu_glu_clamped(
        &self,
        stream: &HipStream,
        gate: *const f32,
        up: *const f32,
        out: *mut f32,
        n: i32,
        limit: f32,
    ) -> Result<(), HipError> {
        let blocks = (n as u32).div_ceil(256);
        let mut args: [*mut c_void; 5] = [
            &gate as *const _ as *mut c_void,
            &up as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
            &n as *const _ as *mut c_void,
            &limit as *const _ as *mut c_void,
        ];
        unsafe {
            self.silu_glu_clamped_f32
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn silu_scale_inplace(
        &self,
        stream: &HipStream,
        x: *mut f32,
        scale: f32,
        n: i32,
    ) -> Result<(), HipError> {
        let blocks = (n as u32).div_ceil(256);
        let mut args: [*mut c_void; 3] = [
            &x as *const _ as *mut c_void,
            &scale as *const _ as *mut c_void,
            &n as *const _ as *mut c_void,
        ];
        unsafe {
            self.silu_scale_inplace_f32
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn scale_sigmoid_mul_acc(
        &self,
        stream: &HipStream,
        x: *const f32,
        gate_scalar: *const f32,
        acc: *mut f32,
        dim: i32,
        n_tokens: i32,
    ) -> Result<(), HipError> {
        let blocks = ((dim * n_tokens) as u32).div_ceil(256);
        let mut args: [*mut c_void; 5] = [
            &x as *const _ as *mut c_void,
            &gate_scalar as *const _ as *mut c_void,
            &acc as *const _ as *mut c_void,
            &dim as *const _ as *mut c_void,
            &n_tokens as *const _ as *mut c_void,
        ];
        unsafe {
            self.scale_sigmoid_mul_f32
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn add(
        &self,
        stream: &HipStream,
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        n: i32,
    ) -> Result<(), HipError> {
        let blocks = (n as u32).div_ceil(256);
        let mut args: [*mut c_void; 4] = [
            &a as *const _ as *mut c_void,
            &b as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
            &n as *const _ as *mut c_void,
        ];
        unsafe {
            self.add_f32
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn add_broadcast_hc(
        &self,
        stream: &HipStream,
        a_1d: *const f32,
        b_hc: *const f32,
        out: *mut f32,
        n_embd: i32,
        hc: i32,
        n_tokens: i32,
    ) -> Result<(), HipError> {
        let blocks = ((n_tokens * hc * n_embd) as u32).div_ceil(256);
        let mut args: [*mut c_void; 6] = [
            &a_1d as *const _ as *mut c_void,
            &b_hc as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &hc as *const _ as *mut c_void,
            &n_tokens as *const _ as *mut c_void,
        ];
        unsafe {
            self.add_broadcast_hc_f32
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_up_pregated_mt(
        &self,
        stream: &HipStream,
        w_up: *const u8,
        lo: *const f32,
        xn: *const f32,
        cur: *mut f32,
        n_embd: i32,
        hc: i32,
        hc_lr: i32,
        qt_up: QuantType,
        nt: i32,
    ) -> Result<(), HipError> {
        self.hc_up_pregated_mt_with_host_cur(
            stream,
            w_up,
            lo,
            xn,
            cur,
            std::ptr::null_mut(),
            n_embd,
            hc,
            hc_lr,
            qt_up,
            nt,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_up_pregated_mt_with_host_cur(
        &self,
        stream: &HipStream,
        w_up: *const u8,
        lo: *const f32,
        xn: *const f32,
        cur: *mut f32,
        host_cur: *mut f32,
        n_embd: i32,
        hc: i32,
        hc_lr: i32,
        qt_up: QuantType,
        nt: i32,
    ) -> Result<(), HipError> {
        let rb = qt_up.row_bytes(hc_lr as usize);
        let qt_c = qt_up as i32;
        let mut args: [*mut c_void; 11] = [
            &w_up as *const _ as *mut c_void,
            &lo as *const _ as *mut c_void,
            &xn as *const _ as *mut c_void,
            &cur as *const _ as *mut c_void,
            &host_cur as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &hc as *const _ as *mut c_void,
            &hc_lr as *const _ as *mut c_void,
            &rb as *const _ as *mut c_void,
            &qt_c as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        let func = match (qt_up, nt) {
            (QuantType::Q8_0, n) if n <= 1 => &self.hc_up_pregated_q8_0_mt1_f32,
            (QuantType::Q8_0, 2) => &self.hc_up_pregated_q8_0_mt2_f32,
            (QuantType::Q8_0, 3..=5) => &self.hc_up_pregated_q8_0_mt4_f32,
            (QuantType::Q8_0, 6..=8) => &self.hc_up_pregated_q8_0_mt8_f32,
            (QuantType::Q8_0, _) => &self.hc_up_pregated_q8_0_mt16_f32,
            (_, n) if n <= 1 => &self.hc_up_pregated_mt1_f32,
            (_, 2) => &self.hc_up_pregated_mt2_f32,
            (_, 3..=5) => &self.hc_up_pregated_mt4_f32,
            (_, 6..=8) => &self.hc_up_pregated_mt8_f32,
            (_, _) => &self.hc_up_pregated_mt16_f32,
        };
        unsafe { func.launch((n_embd as u32, 1, 1), (128, 1, 1), 0, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_up_pregated_wmma(
        &self,
        stream: &HipStream,
        w_up: *const u8,
        lo: *const f32,
        xn: *const f32,
        cur: *mut f32,
        n_embd: i32,
        hc_lr: i32,
        qt_up: QuantType,
        n_tokens: i32,
    ) -> Result<(), HipError> {
        let mut args: [*mut c_void; 7] = [
            &w_up as *const _ as *mut c_void,
            &lo as *const _ as *mut c_void,
            &xn as *const _ as *mut c_void,
            &cur as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &hc_lr as *const _ as *mut c_void,
            &n_tokens as *const _ as *mut c_void,
        ];
        let func = match qt_up {
            QuantType::Q8_0 => &self.hc_up_pregated_wmma_q8_0,
            _ => &self.hc_up_pregated_wmma_bf16,
        };
        unsafe {
            func.launch(
                ((n_embd as u32).div_ceil(64), (n_tokens as u32).div_ceil(64), 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_up_pregated_wmma_bf16(
        &self,
        stream: &HipStream,
        w_up: *const u8,
        lo: *const f32,
        xn: *const f32,
        cur: *mut f32,
        n_embd: i32,
        hc_lr: i32,
        n_tokens: i32,
    ) -> Result<(), HipError> {
        self.hc_up_pregated_wmma(
            stream,
            w_up,
            lo,
            xn,
            cur,
            n_embd,
            hc_lr,
            QuantType::BF16,
            n_tokens,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn shexp_gate_up_glu_mt(
        &self,
        stream: &HipStream,
        w_gate: *const u8,
        w_up: *const u8,
        x: *const f32,
        out_hid: *mut f32,
        n_ff: i32,
        n_embd: i32,
        qt_g: QuantType,
        qt_u: QuantType,
        nt: i32,
    ) -> Result<(), HipError> {
        self.shexp_gate_up_glu_mt_clamped(stream, w_gate, w_up, x, out_hid, n_ff, n_embd, qt_g, qt_u, nt, 0.0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn shexp_gate_up_glu_mt_clamped(
        &self,
        stream: &HipStream,
        w_gate: *const u8,
        w_up: *const u8,
        x: *const f32,
        out_hid: *mut f32,
        n_ff: i32,
        n_embd: i32,
        qt_g: QuantType,
        qt_u: QuantType,
        nt: i32,
        swiglu_limit: f32,
    ) -> Result<(), HipError> {
        self.shexp_gate_up_glu_mt_with_gate_clamped(
            stream,
            w_gate,
            w_up,
            x,
            out_hid,
            n_ff,
            n_embd,
            qt_g,
            qt_u,
            nt,
            std::ptr::null(),
            QuantType::F32,
            std::ptr::null_mut(),
            swiglu_limit,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn shexp_gate_up_glu_mt_with_gate(
        &self,
        stream: &HipStream,
        w_gate: *const u8,
        w_up: *const u8,
        x: *const f32,
        out_hid: *mut f32,
        n_ff: i32,
        n_embd: i32,
        qt_g: QuantType,
        qt_u: QuantType,
        nt: i32,
        w_ginp: *const u8,
        qt_ginp: QuantType,
        shexp_gate_out: *mut f32,
    ) -> Result<(), HipError> {
        self.shexp_gate_up_glu_mt_with_gate_clamped(
            stream,
            w_gate,
            w_up,
            x,
            out_hid,
            n_ff,
            n_embd,
            qt_g,
            qt_u,
            nt,
            w_ginp,
            qt_ginp,
            shexp_gate_out,
            0.0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn shexp_gate_up_glu_mt_with_gate_clamped(
        &self,
        stream: &HipStream,
        w_gate: *const u8,
        w_up: *const u8,
        x: *const f32,
        out_hid: *mut f32,
        n_ff: i32,
        n_embd: i32,
        qt_g: QuantType,
        qt_u: QuantType,
        nt: i32,
        w_ginp: *const u8,
        qt_ginp: QuantType,
        shexp_gate_out: *mut f32,
        swiglu_limit: f32,
    ) -> Result<(), HipError> {
        let rb_g = qt_g.row_bytes(n_embd as usize);
        let rb_u = qt_u.row_bytes(n_embd as usize);
        let cg = qt_g as i32;
        let cu = qt_u as i32;
        let cginp = qt_ginp as i32;
        let extra = if !w_ginp.is_null() && !shexp_gate_out.is_null() {
            1
        } else {
            0
        };
        let blocks = (n_ff as u32).div_ceil(4) + extra;
        let mut args: [*mut c_void; 15] = [
            &w_gate as *const _ as *mut c_void,
            &w_up as *const _ as *mut c_void,
            &x as *const _ as *mut c_void,
            &out_hid as *const _ as *mut c_void,
            &n_ff as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &rb_g as *const _ as *mut c_void,
            &rb_u as *const _ as *mut c_void,
            &cg as *const _ as *mut c_void,
            &cu as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
            &w_ginp as *const _ as *mut c_void,
            &cginp as *const _ as *mut c_void,
            &shexp_gate_out as *const _ as *mut c_void,
            &swiglu_limit as *const _ as *mut c_void,
        ];
        let func = if qt_g == QuantType::Q8_0 && qt_u == QuantType::Q8_0 && (n_embd % 32 == 0) && nt <= 12 {
            if nt <= 1 {
                &self.shexp_gate_up_glu_q8_0_mt1_f32
            } else if nt == 2 {
                &self.shexp_gate_up_glu_q8_0_mt2_f32
            } else if nt <= 5 {
                &self.shexp_gate_up_glu_q8_0_mt4_f32
            } else if nt <= 8 {
                &self.shexp_gate_up_glu_q8_0_mt8_f32
            } else {
                &self.shexp_gate_up_glu_q8_0_mt12_f32
            }
        } else if nt <= 1 {
            &self.shexp_gate_up_glu_mt1_f32
        } else if nt == 2 {
            &self.shexp_gate_up_glu_mt2_f32
        } else if nt <= 5 {
            &self.shexp_gate_up_glu_mt4_f32
        } else {
            &self.shexp_gate_up_glu_mt16_f32
        };
        unsafe { func.launch((blocks, 1, 1), (128, 1, 1), 0, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn shexp_down_sigmoid_acc_mt(
        &self,
        stream: &HipStream,
        w_down: *const u8,
        x_hid: *const f32,
        shexp_gate: *const f32,
        moe_out: *mut f32,
        n_rows: i32,
        n_cols: i32,
        qt: QuantType,
        nt: i32,
    ) -> Result<(), HipError> {
        let rb = qt.row_bytes(n_cols as usize);
        let blocks = (n_rows as u32).div_ceil(8);
        let mut args: [*mut c_void; 8] = [
            &w_down as *const _ as *mut c_void,
            &x_hid as *const _ as *mut c_void,
            &shexp_gate as *const _ as *mut c_void,
            &moe_out as *const _ as *mut c_void,
            &n_rows as *const _ as *mut c_void,
            &n_cols as *const _ as *mut c_void,
            &rb as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        let func = match (qt, nt) {
            (QuantType::Q8_0, n) if n <= 1 => &self.shexp_down_sigmoid_acc_q8_0_mt1,
            (QuantType::Q8_0, n) if n <= 5 => &self.shexp_down_sigmoid_acc_q8_0_mt4,
            (QuantType::Q8_0, n) if n <= 8 => &self.shexp_down_sigmoid_acc_q8_0_mt8,
            (QuantType::Q8_0, _) => &self.shexp_down_sigmoid_acc_q8_0_mt12,
            (QuantType::BF16, n) if n <= 1 => &self.shexp_down_sigmoid_acc_bf16_mt1,
            (QuantType::BF16, n) if n <= 5 => &self.shexp_down_sigmoid_acc_bf16_mt4,
            (QuantType::BF16, n) if n <= 8 => &self.shexp_down_sigmoid_acc_bf16_mt8,
            (QuantType::BF16, _) => &self.shexp_down_sigmoid_acc_bf16_mt12,
            (_, n) if n <= 1 => &self.shexp_down_sigmoid_acc_q6k_mt1,
            (_, n) if n <= 5 => &self.shexp_down_sigmoid_acc_q6k_mt4,
            (_, n) if n <= 8 => &self.shexp_down_sigmoid_acc_q6k_mt8,
            (_, _) => &self.shexp_down_sigmoid_acc_q6k_mt12,
        };
        unsafe { func.launch((blocks, 1, 1), (128, 1, 1), 0, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_down_silu_inject(
        &self,
        stream: &HipStream,
        w_down: *const u8,
        w_inject: *const u8,
        xn: *const f32,
        lo_out: *mut f32,
        inject_out: *mut f32,
        hc_lr: i32,
        hc: i32,
        n_cols: i32,
        qt: QuantType,
        scale: f32,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 {
            return Ok(());
        }
        let has_inject = !w_inject.is_null() && !inject_out.is_null();
        let blocks = (hc_lr + if has_inject { hc } else { 0 }) as u32;
        let mut args: [*mut c_void; 10] = [
            &w_down as *const _ as *mut c_void,
            &w_inject as *const _ as *mut c_void,
            &xn as *const _ as *mut c_void,
            &lo_out as *const _ as *mut c_void,
            &inject_out as *const _ as *mut c_void,
            &hc_lr as *const _ as *mut c_void,
            &hc as *const _ as *mut c_void,
            &n_cols as *const _ as *mut c_void,
            &scale as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        let func = match (qt, nt) {
            (QuantType::Q8_0, 1) => &self.hc_down_silu_inject_q8_0_mt1,
            (QuantType::Q8_0, 2) => &self.hc_down_silu_inject_q8_0_mt2,
            (QuantType::Q8_0, 3..=5) => &self.hc_down_silu_inject_q8_0_mt4,
            (QuantType::Q8_0, _) => &self.hc_down_silu_inject_q8_0_mt8,
            (_, 1) => &self.hc_down_silu_inject_bf16_mt1,
            (_, 2) => &self.hc_down_silu_inject_bf16_mt2,
            (_, 3..=5) => &self.hc_down_silu_inject_bf16_mt4,
            (_, _) => &self.hc_down_silu_inject_bf16_mt8,
        };
        unsafe { func.launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_down_silu_inject_bf16(
        &self,
        stream: &HipStream,
        w_down_bf16: *const u8,
        w_inject_bf16: *const u8,
        xn: *const f32,
        lo_out: *mut f32,
        inject_out: *mut f32,
        hc_lr: i32,
        hc: i32,
        n_cols: i32,
        scale: f32,
        nt: i32,
    ) -> Result<(), HipError> {
        self.hc_down_silu_inject(
            stream,
            w_down_bf16,
            w_inject_bf16,
            xn,
            lo_out,
            inject_out,
            hc_lr,
            hc,
            n_cols,
            QuantType::BF16,
            scale,
            nt,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ssm_conv1d_silu_with_snap(
        &self,
        stream: &HipStream,
        conv_state: *mut f32,
        qkv: *const f32,
        conv_w: *const f32,
        out: *mut f32,
        channels: i32,
        d_conv: i32,
        n_tokens: i32,
        snap_base: *mut f32,
        snap_slot_stride: usize,
        snap_conv_off: usize,
    ) -> Result<(), HipError> {
        let blocks = (channels as u32).div_ceil(256);
        let mut args: [*mut c_void; 10] = [
            &conv_state as *const _ as *mut c_void,
            &qkv as *const _ as *mut c_void,
            &conv_w as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
            &channels as *const _ as *mut c_void,
            &d_conv as *const _ as *mut c_void,
            &n_tokens as *const _ as *mut c_void,
            &snap_base as *const _ as *mut c_void,
            &snap_slot_stride as *const _ as *mut c_void,
            &snap_conv_off as *const _ as *mut c_void,
        ];
        unsafe {
            self.ssm_conv1d_silu_f32
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ssm_conv1d_silu(
        &self,
        stream: &HipStream,
        conv_state: *mut f32,
        qkv: *const f32,
        conv_w: *const f32,
        out: *mut f32,
        channels: i32,
        d_conv: i32,
        n_tokens: i32,
    ) -> Result<(), HipError> {
        self.ssm_conv1d_silu_with_snap(
            stream,
            conv_state,
            qkv,
            conv_w,
            out,
            channels,
            d_conv,
            n_tokens,
            std::ptr::null_mut(),
            0,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_step_with_snap(
        &self,
        stream: &HipStream,
        conv_out: *const f32,
        alpha_proj: *const f32,
        dt_bias: *const f32,
        ssm_a: *const f32,
        beta_proj: *const f32,
        state: *mut f32,
        out: *mut f32,
        s_v: i32,
        h_k: i32,
        h_v: i32,
        n_tokens: i32,
        eps_norm: f32,
        snap_base: *mut f32,
        snap_slot_stride: usize,
        snap_gdn_off: usize,
    ) -> Result<(), HipError> {
        self.gdn_step_with_snap_strided(
            stream,
            conv_out,
            alpha_proj,
            dt_bias,
            ssm_a,
            beta_proj,
            state,
            out,
            s_v,
            h_k,
            h_v,
            n_tokens,
            eps_norm,
            snap_base,
            snap_slot_stride,
            snap_gdn_off,
            h_v,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_step_with_snap_strided(
        &self,
        stream: &HipStream,
        conv_out: *const f32,
        alpha_proj: *const f32,
        dt_bias: *const f32,
        ssm_a: *const f32,
        beta_proj: *const f32,
        state: *mut f32,
        out: *mut f32,
        s_v: i32,
        h_k: i32,
        h_v: i32,
        n_tokens: i32,
        eps_norm: f32,
        snap_base: *mut f32,
        snap_slot_stride: usize,
        snap_gdn_off: usize,
        ab_stride: i32,
    ) -> Result<(), HipError> {
        assert_eq!(s_v, 128, "gdn_step_f32 Wave32 tiled kernel requires s_v == 128");
        let mut args: [*mut c_void; 16] = [
            &conv_out as *const _ as *mut c_void,
            &alpha_proj as *const _ as *mut c_void,
            &dt_bias as *const _ as *mut c_void,
            &ssm_a as *const _ as *mut c_void,
            &beta_proj as *const _ as *mut c_void,
            &state as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
            &s_v as *const _ as *mut c_void,
            &h_k as *const _ as *mut c_void,
            &h_v as *const _ as *mut c_void,
            &n_tokens as *const _ as *mut c_void,
            &eps_norm as *const _ as *mut c_void,
            &snap_base as *const _ as *mut c_void,
            &snap_slot_stride as *const _ as *mut c_void,
            &snap_gdn_off as *const _ as *mut c_void,
            &ab_stride as *const _ as *mut c_void,
        ];
        unsafe {
            if n_tokens <= 16 {
                self.gdn_step_decode_f32
                    .launch((h_v as u32, 32, 1), (128, 1, 1), 0, stream, &mut args)
            } else if snap_base.is_null() && !gdn_wy_disabled() {
                let mut wy_args: [*mut c_void; 12] = [
                    &conv_out as *const _ as *mut c_void,
                    &alpha_proj as *const _ as *mut c_void,
                    &dt_bias as *const _ as *mut c_void,
                    &ssm_a as *const _ as *mut c_void,
                    &beta_proj as *const _ as *mut c_void,
                    &state as *const _ as *mut c_void,
                    &out as *const _ as *mut c_void,
                    &h_k as *const _ as *mut c_void,
                    &h_v as *const _ as *mut c_void,
                    &n_tokens as *const _ as *mut c_void,
                    &eps_norm as *const _ as *mut c_void,
                    &ab_stride as *const _ as *mut c_void,
                ];
                self.gdn_prefill_wy_wmma_gfx12
                    .launch((h_v as u32, 2, 1), (128, 1, 1), 0, stream, &mut wy_args)
            } else {
                self.gdn_step_f32
                    .launch((h_v as u32, 4, 1), (128, 1, 1), 0, stream, &mut args)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_prefill_wy_wmma(
        &self,
        stream: &HipStream,
        conv_out: *const f32,
        alpha_proj: *const f32,
        dt_bias: *const f32,
        ssm_a: *const f32,
        beta_proj: *const f32,
        state: *mut f32,
        out: *mut f32,
        h_k: i32,
        h_v: i32,
        n_tokens: i32,
        eps_norm: f32,
        ab_stride: i32,
    ) -> Result<(), HipError> {
        if n_tokens <= 0 || h_v <= 0 {
            return Ok(());
        }
        let mut wy_args: [*mut c_void; 12] = [
            &conv_out as *const _ as *mut c_void,
            &alpha_proj as *const _ as *mut c_void,
            &dt_bias as *const _ as *mut c_void,
            &ssm_a as *const _ as *mut c_void,
            &beta_proj as *const _ as *mut c_void,
            &state as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
            &h_k as *const _ as *mut c_void,
            &h_v as *const _ as *mut c_void,
            &n_tokens as *const _ as *mut c_void,
            &eps_norm as *const _ as *mut c_void,
            &ab_stride as *const _ as *mut c_void,
        ];
        unsafe {
            self.gdn_prefill_wy_wmma_gfx12
                .launch((h_v as u32, 2, 1), (128, 1, 1), 0, stream, &mut wy_args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_step(
        &self,
        stream: &HipStream,
        conv_out: *const f32,
        alpha_proj: *const f32,
        dt_bias: *const f32,
        ssm_a: *const f32,
        beta_proj: *const f32,
        state: *mut f32,
        out: *mut f32,
        s_v: i32,
        h_k: i32,
        h_v: i32,
        n_tokens: i32,
        eps_norm: f32,
    ) -> Result<(), HipError> {
        self.gdn_step_with_snap(
            stream,
            conv_out,
            alpha_proj,
            dt_bias,
            ssm_a,
            beta_proj,
            state,
            out,
            s_v,
            h_k,
            h_v,
            n_tokens,
            eps_norm,
            std::ptr::null_mut(),
            0,
            0,
        )
    }

    pub fn ple_gate_value(
        &self,
        stream: &HipStream,
        key_norm: *const f32,
        query_norm: *const f32,
        value: *const f32,
        gated_out: *mut f32,
        n_embd: i32,
        hc: i32,
        n_tokens: i32,
    ) -> Result<(), HipError> {
        let mut args: [*mut c_void; 7] = [
            &key_norm as *const _ as *mut c_void,
            &query_norm as *const _ as *mut c_void,
            &value as *const _ as *mut c_void,
            &gated_out as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &hc as *const _ as *mut c_void,
            &n_tokens as *const _ as *mut c_void,
        ];
        unsafe {
            self.ple_gate_value_f32.launch(
                ((n_tokens * hc) as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ple_dilated_conv_silu_add_with_snap(
        &self,
        stream: &HipStream,
        ple_state: *mut f32,
        normalized: *const f32,
        conv_w_f16: *const u16,
        hidden: *const f32,
        gated: *const f32,
        out: *mut f32,
        hc_dim: i32,
        kern: i32,
        dil: i32,
        n_tokens: i32,
        snap_base: *mut f32,
        snap_slot_stride: usize,
        snap_ple_off: usize,
    ) -> Result<(), HipError> {
        let blocks = (hc_dim as u32).div_ceil(256);
        let mut args: [*mut c_void; 13] = [
            &ple_state as *const _ as *mut c_void,
            &normalized as *const _ as *mut c_void,
            &conv_w_f16 as *const _ as *mut c_void,
            &hidden as *const _ as *mut c_void,
            &gated as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
            &hc_dim as *const _ as *mut c_void,
            &kern as *const _ as *mut c_void,
            &dil as *const _ as *mut c_void,
            &n_tokens as *const _ as *mut c_void,
            &snap_base as *const _ as *mut c_void,
            &snap_slot_stride as *const _ as *mut c_void,
            &snap_ple_off as *const _ as *mut c_void,
        ];
        unsafe {
            self.ple_dilated_conv_silu_add_f32
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ple_dilated_conv_silu_add(
        &self,
        stream: &HipStream,
        ple_state: *mut f32,
        normalized: *const f32,
        conv_w_f16: *const u16,
        hidden: *const f32,
        gated: *const f32,
        out: *mut f32,
        hc_dim: i32,
        kern: i32,
        dil: i32,
        n_tokens: i32,
    ) -> Result<(), HipError> {
        self.ple_dilated_conv_silu_add_with_snap(
            stream,
            ple_state,
            normalized,
            conv_w_f16,
            hidden,
            gated,
            out,
            hc_dim,
            kern,
            dil,
            n_tokens,
            std::ptr::null_mut(),
            0,
            0,
        )
    }

    pub fn imrope_neox(
        &self,
        stream: &HipStream,
        x: *mut f32,
        positions: *const i32,
        n_heads: i32,
        head_dim: i32,
        rope_dim: i32,
        freq_base: f32,
        n_tokens: i32,
    ) -> Result<(), HipError> {
        let total = (n_tokens * n_heads * (rope_dim / 2)) as u32;
        let blocks = total.div_ceil(256);
        let mut args: [*mut c_void; 7] = [
            &x as *const _ as *mut c_void,
            &positions as *const _ as *mut c_void,
            &n_heads as *const _ as *mut c_void,
            &head_dim as *const _ as *mut c_void,
            &rope_dim as *const _ as *mut c_void,
            &freq_base as *const _ as *mut c_void,
            &n_tokens as *const _ as *mut c_void,
        ];
        unsafe {
            self.imrope_neox_f32
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn split_q_gate(
        &self,
        stream: &HipStream,
        q_full: *const f32,
        q_out: *mut f32,
        gate_out: *mut f32,
        n_head: i32,
        head_dim: i32,
        n_tokens: i32,
    ) -> Result<(), HipError> {
        let blocks = ((n_tokens * n_head * head_dim) as u32).div_ceil(256);
        let mut args: [*mut c_void; 6] = [
            &q_full as *const _ as *mut c_void,
            &q_out as *const _ as *mut c_void,
            &gate_out as *const _ as *mut c_void,
            &n_head as *const _ as *mut c_void,
            &head_dim as *const _ as *mut c_void,
            &n_tokens as *const _ as *mut c_void,
        ];
        unsafe {
            self.split_q_gate_f32
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn mul_sigmoid_gate(
        &self,
        stream: &HipStream,
        x: *const f32,
        gate: *const f32,
        out: *mut f32,
        n: i32,
    ) -> Result<(), HipError> {
        let blocks = (n as u32).div_ceil(256);
        let mut args: [*mut c_void; 4] = [
            &x as *const _ as *mut c_void,
            &gate as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
            &n as *const _ as *mut c_void,
        ];
        unsafe {
            self.mul_sigmoid_gate_f32
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_fp8_append(
        &self,
        stream: &HipStream,
        k_src: *const f32,
        v_src: *const f32,
        k_pages: *mut u8,
        v_pages: *mut u8,
        k_scales: *mut f32,
        v_scales: *mut f32,
        page_ids: *const i32,
        page_offs: *const i32,
        n_head_kv: i32,
        head_dim: i32,
        page_size: i32,
        n_tokens: i32,
    ) -> Result<(), HipError> {
        let mut args: [*mut c_void; 12] = [
            &k_src as *const _ as *mut c_void,
            &v_src as *const _ as *mut c_void,
            &k_pages as *const _ as *mut c_void,
            &v_pages as *const _ as *mut c_void,
            &k_scales as *const _ as *mut c_void,
            &v_scales as *const _ as *mut c_void,
            &page_ids as *const _ as *mut c_void,
            &page_offs as *const _ as *mut c_void,
            &n_head_kv as *const _ as *mut c_void,
            &head_dim as *const _ as *mut c_void,
            &page_size as *const _ as *mut c_void,
            &n_tokens as *const _ as *mut c_void,
        ];
        unsafe {
            self.kv_fp8_append_f32.launch(
                ((n_tokens * n_head_kv) as u32, 1, 1),
                (head_dim as u32, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qkv_prep_rope_kv_fp8(
        &self,
        stream: &HipStream,
        q_full: *const f32,
        k_proj: *const f32,
        v_proj: *const f32,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        pos_ids: *const i32,
        page_ids: *const i32,
        page_offs: *const i32,
        q_out: *mut f32,
        gate_out: *mut f32,
        k_pages: *mut u8,
        v_pages: *mut u8,
        k_scales: *mut f32,
        v_scales: *mut f32,
        nh: i32,
        nh_kv: i32,
        hd: i32,
        rope_dim: i32,
        page_size: i32,
        freq_base: f32,
        eps: f32,
        n_tokens: i32,
    ) -> Result<(), HipError> {
        self.qkv_prep_rope_kv_fp8_strided(
            stream,
            q_full,
            k_proj,
            v_proj,
            q_norm_w,
            k_norm_w,
            pos_ids,
            page_ids,
            page_offs,
            q_out,
            gate_out,
            k_pages,
            v_pages,
            k_scales,
            v_scales,
            nh,
            nh_kv,
            hd,
            rope_dim,
            page_size,
            freq_base,
            eps,
            n_tokens,
            nh_kv * hd,
            i32::MAX,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qkv_prep_rope_kv_fp8_strided(
        &self,
        stream: &HipStream,
        q_full: *const f32,
        k_proj: *const f32,
        v_proj: *const f32,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        pos_ids: *const i32,
        page_ids: *const i32,
        page_offs: *const i32,
        q_out: *mut f32,
        gate_out: *mut f32,
        k_pages: *mut u8,
        v_pages: *mut u8,
        k_scales: *mut f32,
        v_scales: *mut f32,
        nh: i32,
        nh_kv: i32,
        hd: i32,
        rope_dim: i32,
        page_size: i32,
        freq_base: f32,
        eps: f32,
        n_tokens: i32,
        kv_row_stride: i32,
        num_pages: i32,
    ) -> Result<(), HipError> {
        let mut args: [*mut c_void; 24] = [
            &q_full as *const _ as *mut c_void,
            &k_proj as *const _ as *mut c_void,
            &v_proj as *const _ as *mut c_void,
            &q_norm_w as *const _ as *mut c_void,
            &k_norm_w as *const _ as *mut c_void,
            &pos_ids as *const _ as *mut c_void,
            &page_ids as *const _ as *mut c_void,
            &page_offs as *const _ as *mut c_void,
            &q_out as *const _ as *mut c_void,
            &gate_out as *const _ as *mut c_void,
            &k_pages as *const _ as *mut c_void,
            &v_pages as *const _ as *mut c_void,
            &k_scales as *const _ as *mut c_void,
            &v_scales as *const _ as *mut c_void,
            &nh as *const _ as *mut c_void,
            &nh_kv as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
            &rope_dim as *const _ as *mut c_void,
            &page_size as *const _ as *mut c_void,
            &freq_base as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
            &n_tokens as *const _ as *mut c_void,
            &kv_row_stride as *const _ as *mut c_void,
            &num_pages as *const _ as *mut c_void,
        ];
        unsafe {
            self.qkv_prep_rope_kv_fp8_f32.launch(
                ((nh + nh_kv) as u32, n_tokens as u32, 1),
                (hd as u32, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_dkq256_fp8(
        &self,
        stream: &HipStream,
        q: *const f32,
        k_pages: *const u8,
        v_pages: *const u8,
        k_scales: *const f32,
        v_scales: *const f32,
        block_table: *const i32,
        active_mask: *const u8,
        seq_len: i32,
        page_size: i32,
        n_head: i32,
        n_head_kv: i32,
        head_dim: i32,
        kq_scale: f32,
        start_pos: i32,
        n_tokens_q: u32,
        out: *mut f32,
    ) -> Result<(), HipError> {
        let mut args: [*mut c_void; 15] = [
            &q as *const _ as *mut c_void,
            &k_pages as *const _ as *mut c_void,
            &v_pages as *const _ as *mut c_void,
            &k_scales as *const _ as *mut c_void,
            &v_scales as *const _ as *mut c_void,
            &block_table as *const _ as *mut c_void,
            &active_mask as *const _ as *mut c_void,
            &seq_len as *const _ as *mut c_void,
            &page_size as *const _ as *mut c_void,
            &n_head as *const _ as *mut c_void,
            &n_head_kv as *const _ as *mut c_void,
            &head_dim as *const _ as *mut c_void,
            &kq_scale as *const _ as *mut c_void,
            &start_pos as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
        ];
        if head_dim == 256 {
            if active_mask.is_null()
                && n_tokens_q >= 16
                && n_head_kv > 0
                && (n_head % n_head_kv == 0)
                && ((n_head / n_head_kv) % 4 == 0)
            {
                let nt_i = n_tokens_q as i32;
                let mut wmma_args: [*mut c_void; 14] = [
                    &q as *const _ as *mut c_void,
                    &k_pages as *const _ as *mut c_void,
                    &v_pages as *const _ as *mut c_void,
                    &k_scales as *const _ as *mut c_void,
                    &v_scales as *const _ as *mut c_void,
                    &block_table as *const _ as *mut c_void,
                    &seq_len as *const _ as *mut c_void,
                    &page_size as *const _ as *mut c_void,
                    &n_head as *const _ as *mut c_void,
                    &n_head_kv as *const _ as *mut c_void,
                    &kq_scale as *const _ as *mut c_void,
                    &start_pos as *const _ as *mut c_void,
                    &nt_i as *const _ as *mut c_void,
                    &out as *const _ as *mut c_void,
                ];
                return unsafe {
                    self.attn_prefill_gqa_wmma_fp8_gfx12.launch(
                        (n_tokens_q.div_ceil(16), (n_head as u32) / 4, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        &mut wmma_args,
                    )
                };
            }
            let gqa = if n_head_kv > 0 { n_head / n_head_kv } else { 0 };
            if active_mask.is_null()
                && page_size == 16
                && (1..=FLASH_DECODE_MAX_TOK_Q as u32).contains(&n_tokens_q)
                && n_head_kv > 0
                && n_head <= FLASH_DECODE_MAX_HEADS as i32
                && n_head == n_head_kv * gqa
                && (gqa == 8 || gqa == 12)
                && seq_len > 0
            {
                let total_pages = (seq_len as u32).div_ceil(16);
                let groups = ((n_head_kv as u32) * n_tokens_q).max(1);
                let prod_cap = (FLASH_DECODE_MAX_SPLIT_TOK_PRODUCT as u32) / n_tokens_q.max(1);
                let max_useful_splits = (128u32 / groups)
                    .clamp(8, FLASH_DECODE_MAX_SPLITS as u32)
                    .min(prod_cap.max(1));
                let pages_per_split = total_pages
                    .div_ceil(max_useful_splits)
                    .max(2);
                let num_splits = total_pages
                    .div_ceil(pages_per_split)
                    .clamp(1, prod_cap.max(1));
                let pages_per_split = total_pages.div_ceil(num_splits).max(1);
                let nt_i = n_tokens_q as i32;
                let pps_i = pages_per_split as i32;
                let ns_i = num_splits as i32;
                let p_acc = self.flash_decode_ws.partial_acc.as_ptr() as *mut f32;
                let p_ml = self.flash_decode_ws.partial_ml.as_ptr() as *mut f32;

                let mut split_args: [*mut c_void; 17] = [
                    &q as *const _ as *mut c_void,
                    &k_pages as *const _ as *mut c_void,
                    &v_pages as *const _ as *mut c_void,
                    &k_scales as *const _ as *mut c_void,
                    &v_scales as *const _ as *mut c_void,
                    &block_table as *const _ as *mut c_void,
                    &seq_len as *const _ as *mut c_void,
                    &n_head as *const _ as *mut c_void,
                    &n_head_kv as *const _ as *mut c_void,
                    &kq_scale as *const _ as *mut c_void,
                    &start_pos as *const _ as *mut c_void,
                    &nt_i as *const _ as *mut c_void,
                    &pps_i as *const _ as *mut c_void,
                    &ns_i as *const _ as *mut c_void,
                    &p_acc as *const _ as *mut c_void,
                    &p_ml as *const _ as *mut c_void,
                    &out as *const _ as *mut c_void,
                ];
                unsafe {
                    self.attn_gqa_flash_decode_split_fp8_gfx12.launch(
                        (num_splits, (n_head_kv as u32) * n_tokens_q, 1),
                        ((gqa as u32) * 32, 1, 1),
                        0,
                        stream,
                        &mut split_args,
                    )?;
                }
                if num_splits > 1 {
                    let p_acc_c = p_acc as *const f32;
                    let p_ml_c = p_ml as *const f32;
                    let mut red_args: [*mut c_void; 6] = [
                        &p_acc_c as *const _ as *mut c_void,
                        &p_ml_c as *const _ as *mut c_void,
                        &n_head as *const _ as *mut c_void,
                        &nt_i as *const _ as *mut c_void,
                        &ns_i as *const _ as *mut c_void,
                        &out as *const _ as *mut c_void,
                    ];
                    unsafe {
                        self.attn_flash_decode_reduce_f32.launch(
                            (n_head as u32, n_tokens_q, 1),
                            (32, 1, 1),
                            0,
                            stream,
                            &mut red_args,
                        )?;
                    }
                }
                return Ok(());
            }

            let block_x = if active_mask.is_null() { 128 } else { 32 };
            unsafe {
                self.attn_dkq256_fp8_wave32.launch(
                    (n_head as u32, n_tokens_q, 1),
                    (block_x, 1, 1),
                    0,
                    stream,
                    &mut args,
                )
            }
        } else {
            unsafe {
                self.attn_dkq256_fp8_f32.launch(
                    (n_head as u32, n_tokens_q, 1),
                    (head_dim as u32, 1, 1),
                    0,
                    stream,
                    &mut args,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_pool_keys(
        &self,
        stream: &HipStream,
        k_raw: *const f32,
        k_norm_w: *const f32,
        k_pooled: *mut f32,
        seq_len: i32,
        kpool: i32,
        idx_dim: i32,
        rope_dim: i32,
        freq_base: f32,
        eps: f32,
    ) -> Result<(), HipError> {
        let n_pool = (seq_len / kpool).max(1) as u32;
        let mut args: [*mut c_void; 9] = [
            &k_raw as *const _ as *mut c_void,
            &k_norm_w as *const _ as *mut c_void,
            &k_pooled as *const _ as *mut c_void,
            &seq_len as *const _ as *mut c_void,
            &kpool as *const _ as *mut c_void,
            &idx_dim as *const _ as *mut c_void,
            &rope_dim as *const _ as *mut c_void,
            &freq_base as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
        ];
        unsafe {
            self.qsa_pool_keys_f32
                .launch((n_pool, 1, 1), (idx_dim as u32, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_select_mask(
        &self,
        stream: &HipStream,
        q_idx: *const f32,
        k_pooled: *const f32,
        scores_scratch: *mut f32,
        active_mask: *mut u8,
        seq_len: i32,
        kpool: i32,
        n_pool: i32,
        n_idx_h: i32,
        idx_dim: i32,
        top_k_cells: i32,
        start_pos: i32,
        n_tokens_q: u32,
    ) -> Result<(), HipError> {
        let mut args: [*mut c_void; 11] = [
            &q_idx as *const _ as *mut c_void,
            &k_pooled as *const _ as *mut c_void,
            &scores_scratch as *const _ as *mut c_void,
            &active_mask as *const _ as *mut c_void,
            &seq_len as *const _ as *mut c_void,
            &kpool as *const _ as *mut c_void,
            &n_pool as *const _ as *mut c_void,
            &n_idx_h as *const _ as *mut c_void,
            &idx_dim as *const _ as *mut c_void,
            &top_k_cells as *const _ as *mut c_void,
            &start_pos as *const _ as *mut c_void,
        ];
        unsafe {
            self.qsa_select_mask_u8
                .launch((n_tokens_q, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_quant_simt(
        &self,
        stream: &HipStream,
        w: *const u8,
        x: *const f32,
        y: *mut f32,
        n_rows: i32,
        n_cols: i32,
        qt: QuantType,
        n_tokens: u32,
    ) -> Result<(), HipError> {
        let row_bytes = qt.row_bytes(n_cols as usize);
        let q_code = qt as i32;
        let blocks_x = (n_rows as u32).div_ceil(4);
        let mut args: [*mut c_void; 7] = [
            &w as *const _ as *mut c_void,
            &x as *const _ as *mut c_void,
            &y as *const _ as *mut c_void,
            &n_rows as *const _ as *mut c_void,
            &n_cols as *const _ as *mut c_void,
            &row_bytes as *const _ as *mut c_void,
            &q_code as *const _ as *mut c_void,
        ];
        unsafe {
            self.gemm_quant_f32
                .launch((blocks_x, n_tokens, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f32_tiled(
        &self,
        stream: &HipStream,
        w: *const f32,
        x: *const f32,
        y: *mut f32,
        n_rows: i32,
        n_cols: i32,
        n_tokens: u32,
    ) -> Result<(), HipError> {
        if n_tokens == 0 || n_rows <= 0 || n_cols <= 0 {
            return Ok(());
        }
        let nt_i = n_tokens as i32;
        let bx = (n_rows as u32).div_ceil(64);
        let by = n_tokens.div_ceil(64);
        let mut args: [*mut c_void; 6] = [
            &w as *const _ as *mut c_void,
            &x as *const _ as *mut c_void,
            &y as *const _ as *mut c_void,
            &n_rows as *const _ as *mut c_void,
            &n_cols as *const _ as *mut c_void,
            &nt_i as *const _ as *mut c_void,
        ];
        unsafe {
            self.gemm_f32_tiled_gfx12
                .launch((bx, by, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_quant_wmma(
        &self,
        stream: &HipStream,
        w: *const u8,
        x: *const f32,
        y: *mut f32,
        n_rows: i32,
        n_cols: i32,
        qt: QuantType,
        n_tokens: u32,
    ) -> Result<(), HipError> {
        let row_bytes = qt.row_bytes(n_cols as usize);
        let q_code = qt as i32;
        let nt_i = n_tokens as i32;
        let mut args: [*mut c_void; 8] = [
            &w as *const _ as *mut c_void,
            &x as *const _ as *mut c_void,
            &y as *const _ as *mut c_void,
            &n_rows as *const _ as *mut c_void,
            &n_cols as *const _ as *mut c_void,
            &row_bytes as *const _ as *mut c_void,
            &q_code as *const _ as *mut c_void,
            &nt_i as *const _ as *mut c_void,
        ];
        if n_tokens < 64 || n_rows < 64 {
            let bx = (n_rows as u32).div_ceil(32);
            let by = n_tokens.div_ceil(32);
            if qt == QuantType::Q8_0 && (n_cols % 32) == 0 {
                let mut sargs: [*mut c_void; 7] = [
                    &w as *const _ as *mut c_void,
                    &x as *const _ as *mut c_void,
                    &y as *const _ as *mut c_void,
                    &n_rows as *const _ as *mut c_void,
                    &n_cols as *const _ as *mut c_void,
                    &row_bytes as *const _ as *mut c_void,
                    &nt_i as *const _ as *mut c_void,
                ];
                return unsafe {
                    self.gemm_wmma_32x32_q8_0
                        .launch((bx, by, 1), (128, 1, 1), 0, stream, &mut sargs)
                };
            }
            unsafe {
                self.gemm_quant_wmma_32x32
                    .launch((bx, by, 1), (128, 1, 1), 0, stream, &mut args)
            }
        } else {
            let bx128 = (n_rows as u32).div_ceil(128);
            let by128 = n_tokens.div_ceil(128);
            if n_tokens >= 256
                && n_rows >= 256
                && bx128.saturating_mul(by128) >= 128
                && (n_cols % 32) == 0
                && wmma_128_enabled()
            {
                let spec128 = match qt {
                    QuantType::Q4_K => Some(&self.gemm_wmma_128x128_q4k),
                    QuantType::Q5_K => Some(&self.gemm_wmma_128x128_q5k),
                    QuantType::Q6_K => Some(&self.gemm_wmma_128x128_q6k),
                    QuantType::Q8_0 => Some(&self.gemm_wmma_128x128_q8_0),
                    QuantType::MXFP4 => Some(&self.gemm_wmma_128x128_mxfp4),
                    QuantType::BF16 => Some(&self.gemm_wmma_128x128_bf16),
                    _ => None,
                };
                if let Some(func) = spec128 {
                    let mut sargs: [*mut c_void; 7] = [
                        &w as *const _ as *mut c_void,
                        &x as *const _ as *mut c_void,
                        &y as *const _ as *mut c_void,
                        &n_rows as *const _ as *mut c_void,
                        &n_cols as *const _ as *mut c_void,
                        &row_bytes as *const _ as *mut c_void,
                        &nt_i as *const _ as *mut c_void,
                    ];
                    return unsafe {
                        func.launch((bx128, by128, 1), (256, 1, 1), 0, stream, &mut sargs)
                    };
                }
            }
            let bx = (n_rows as u32).div_ceil(64);
            let by = n_tokens.div_ceil(64);
            if (n_cols % 32) == 0 {
                let spec_func = match qt {
                    QuantType::Q4_K => Some(&self.gemm_wmma_64x64_q4k),
                    QuantType::Q5_K => Some(&self.gemm_wmma_64x64_q5k),
                    QuantType::Q6_K => Some(&self.gemm_wmma_64x64_q6k),
                    QuantType::Q8_0 => Some(&self.gemm_wmma_64x64_q8_0),
                    QuantType::IQ4_XS => Some(&self.gemm_wmma_64x64_iq4xs),
                    QuantType::BF16 => Some(&self.gemm_wmma_64x64_bf16),
                    _ => None,
                };
                if let Some(func) = spec_func {
                    let sby = if n_tokens > 128 {
                        n_tokens.div_ceil(128)
                    } else {
                        n_tokens.div_ceil(64)
                    };
                    let mut sargs: [*mut c_void; 7] = [
                        &w as *const _ as *mut c_void,
                        &x as *const _ as *mut c_void,
                        &y as *const _ as *mut c_void,
                        &n_rows as *const _ as *mut c_void,
                        &n_cols as *const _ as *mut c_void,
                        &row_bytes as *const _ as *mut c_void,
                        &nt_i as *const _ as *mut c_void,
                    ];
                    return unsafe { func.launch((bx, sby, 1), (256, 1, 1), 0, stream, &mut sargs) };
                }
            }
            unsafe {
                self.gemm_quant_wmma_64x64
                    .launch((bx, by, 1), (256, 1, 1), 0, stream, &mut args)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_quant(
        &self,
        stream: &HipStream,
        w: *const u8,
        x: *const f32,
        y: *mut f32,
        n_rows: i32,
        n_cols: i32,
        qt: QuantType,
        n_tokens: u32,
    ) -> Result<(), HipError> {
        if n_tokens == 0 || n_rows == 0 {
            return Ok(());
        }
        if n_tokens <= 12 && n_rows <= 256 && n_cols >= 2048 && (n_cols % 8 == 0) {
            let row_bytes = qt.row_bytes(n_cols as usize);
            let nt_i = n_tokens as i32;
            let spec_func = match qt {
                QuantType::BF16 => Some(match n_tokens {
                    1 => &self.gemm_splitk_bf16_mt1,
                    2 => &self.gemm_splitk_bf16_mt2,
                    3..=5 => &self.gemm_splitk_bf16_mt4,
                    6..=8 => &self.gemm_splitk_bf16_mt8,
                    _ => &self.gemm_splitk_bf16_mt12,
                }),
                QuantType::Q8_0 => Some(match n_tokens {
                    1 => &self.gemm_splitk_q8_0_mt1,
                    2 => &self.gemm_splitk_q8_0_mt2,
                    3..=5 => &self.gemm_splitk_q8_0_mt4,
                    6..=8 => &self.gemm_splitk_q8_0_mt8,
                    _ => &self.gemm_splitk_q8_0_mt12,
                }),
                QuantType::Q6_K => Some(match n_tokens {
                    1 => &self.gemm_splitk_q6k_mt1,
                    2 => &self.gemm_splitk_q6k_mt2,
                    3..=5 => &self.gemm_splitk_q6k_mt4,
                    6..=8 => &self.gemm_splitk_q6k_mt8,
                    _ => &self.gemm_splitk_q6k_mt12,
                }),
                QuantType::F32 => Some(match n_tokens {
                    1 => &self.gemm_splitk_f32_mt1,
                    2 => &self.gemm_splitk_f32_mt2,
                    3..=5 => &self.gemm_splitk_f32_mt4,
                    6..=8 => &self.gemm_splitk_f32_mt8,
                    _ => &self.gemm_splitk_f32_mt12,
                }),
                _ => None,
            };
            if let Some(func) = spec_func {
                let mut args: [*mut c_void; 7] = [
                    &w as *const _ as *mut c_void,
                    &x as *const _ as *mut c_void,
                    &y as *const _ as *mut c_void,
                    &n_rows as *const _ as *mut c_void,
                    &n_cols as *const _ as *mut c_void,
                    &row_bytes as *const _ as *mut c_void,
                    &nt_i as *const _ as *mut c_void,
                ];
                return unsafe { func.launch((n_rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut args) };
            }
            if n_tokens <= 8 {
                let q_code = qt as i32;
                let mut args: [*mut c_void; 8] = [
                    &w as *const _ as *mut c_void,
                    &x as *const _ as *mut c_void,
                    &y as *const _ as *mut c_void,
                    &n_rows as *const _ as *mut c_void,
                    &n_cols as *const _ as *mut c_void,
                    &row_bytes as *const _ as *mut c_void,
                    &q_code as *const _ as *mut c_void,
                    &nt_i as *const _ as *mut c_void,
                ];
                let func = if n_tokens == 1 {
                    &self.gemm_quant_splitk_mt1_f32
                } else {
                    &self.gemm_quant_splitk_mt8_f32
                };
                return unsafe { func.launch((n_rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut args) };
            }
        }
        if n_tokens <= 12 && n_rows > 256 && (n_cols % 8 == 0) {
            let spec_func = match (qt, n_tokens) {
                (QuantType::Q4_K, 1) => Some(&self.gemm_q4k_mt1),
                (QuantType::Q4_K, 2) => Some(&self.gemm_q4k_mt2),
                (QuantType::Q4_K, 3..=5) => Some(&self.gemm_q4k_mt4),
                (QuantType::Q4_K, 6..=8) => Some(&self.gemm_q4k_mt8),
                (QuantType::Q4_K, 9..=12) => Some(&self.gemm_q4k_mt12),
                (QuantType::Q5_K, 1) => Some(&self.gemm_q5k_mt1),
                (QuantType::Q5_K, 2) => Some(&self.gemm_q5k_mt2),
                (QuantType::Q5_K, 3..=5) => Some(&self.gemm_q5k_mt4),
                (QuantType::Q5_K, 6..=8) => Some(&self.gemm_q5k_mt8),
                (QuantType::Q5_K, 9..=12) => Some(&self.gemm_q5k_mt12),
                (QuantType::Q6_K, 1) => Some(&self.gemm_q6k_mt1),
                (QuantType::Q6_K, 2) => Some(&self.gemm_q6k_mt2),
                (QuantType::Q6_K, 3..=5) => Some(&self.gemm_q6k_mt4),
                (QuantType::Q6_K, 6..=8) => Some(&self.gemm_q6k_mt8),
                (QuantType::Q6_K, 9..=12) => Some(&self.gemm_q6k_mt12),
                (QuantType::Q8_0, 1) => Some(&self.gemm_q8_0_mt1),
                (QuantType::Q8_0, 2) => Some(&self.gemm_q8_0_mt2),
                (QuantType::Q8_0, 3..=5) => Some(&self.gemm_q8_0_mt4),
                (QuantType::Q8_0, 6..=8) => Some(&self.gemm_q8_0_mt8),
                (QuantType::Q8_0, 9..=12) => Some(&self.gemm_q8_0_mt12),
                (QuantType::IQ4_XS, 1) => Some(&self.gemm_iq4xs_mt1),
                (QuantType::IQ4_XS, 2) => Some(&self.gemm_iq4xs_mt2),
                (QuantType::IQ4_XS, 3..=5) => Some(&self.gemm_iq4xs_mt4),
                (QuantType::IQ4_XS, 6..=8) => Some(&self.gemm_iq4xs_mt8),
                (QuantType::IQ4_XS, 9..=12) => Some(&self.gemm_iq4xs_mt12),
                (QuantType::BF16, 1) => Some(&self.gemm_bf16_mt1),
                (QuantType::BF16, 2) => Some(&self.gemm_bf16_mt2),
                (QuantType::BF16, 3..=5) => Some(&self.gemm_bf16_mt4),
                (QuantType::BF16, 6..=8) => Some(&self.gemm_bf16_mt8),
                (QuantType::BF16, 9..=12) => Some(&self.gemm_bf16_mt12),
                (QuantType::F32, 1) => Some(&self.gemm_f32_mt1),
                (QuantType::F32, 2) => Some(&self.gemm_f32_mt2),
                (QuantType::F32, 3..=5) => Some(&self.gemm_f32_mt4),
                (QuantType::F32, 6..=8) => Some(&self.gemm_f32_mt8),
                (QuantType::F32, 9..=12) => Some(&self.gemm_f32_mt12),
                _ => None,
            };
            if let Some(func) = spec_func {
                let row_bytes = qt.row_bytes(n_cols as usize);
                let nt_i = n_tokens as i32;
                let blocks_x = (n_rows as u32).div_ceil(8);
                let mut args: [*mut c_void; 7] = [
                    &w as *const _ as *mut c_void,
                    &x as *const _ as *mut c_void,
                    &y as *const _ as *mut c_void,
                    &n_rows as *const _ as *mut c_void,
                    &n_cols as *const _ as *mut c_void,
                    &row_bytes as *const _ as *mut c_void,
                    &nt_i as *const _ as *mut c_void,
                ];
                return unsafe { func.launch((blocks_x, 1, 1), (128, 1, 1), 0, stream, &mut args) };
            }
        }
        if n_tokens <= 16 && (n_cols % 8 == 0) {
            let row_bytes = qt.row_bytes(n_cols as usize);
            let q_code = qt as i32;
            let nt_i = n_tokens as i32;
            let blocks_x = (n_rows as u32).div_ceil(4);
            let mut args: [*mut c_void; 8] = [
                &w as *const _ as *mut c_void,
                &x as *const _ as *mut c_void,
                &y as *const _ as *mut c_void,
                &n_rows as *const _ as *mut c_void,
                &n_cols as *const _ as *mut c_void,
                &row_bytes as *const _ as *mut c_void,
                &q_code as *const _ as *mut c_void,
                &nt_i as *const _ as *mut c_void,
            ];
            let func = if n_tokens == 1 {
                &self.gemm_quant_mt1_f32
            } else if n_tokens <= 5 {
                &self.gemm_quant_mt4_f32
            } else if n_tokens <= 8 {
                &self.gemm_quant_mt8_f32
            } else {
                &self.gemm_quant_mt16_f32
            };
            return unsafe { func.launch((blocks_x, 1, 1), (128, 1, 1), 0, stream, &mut args) };
        }
        if n_tokens > 16 && n_rows >= 1 && (n_cols & 31) == 0 {
            return self.gemm_quant_wmma(stream, w, x, y, n_rows, n_cols, qt, n_tokens);
        }
        self.gemm_quant_simt(stream, w, x, y, n_rows, n_cols, qt, n_tokens)
    }

    /// Fused dual-output quantized GEMM sharing input `x` (`y_a = W_a @ x`, `y_b = W_b @ x`).
    /// Launches 1 specialized 2-row/warp kernel for decode (`nt <= 8`, matching quant types) to eliminate
    /// launch overhead and keep `x` hot in L2; falls back transparently to two `gemm_quant` calls otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_quant_dual(
        &self,
        stream: &HipStream,
        w_a: *const u8,
        y_a: *mut f32,
        rows_a: i32,
        qt_a: QuantType,
        w_b: *const u8,
        y_b: *mut f32,
        rows_b: i32,
        qt_b: QuantType,
        x: *const f32,
        n_cols: i32,
        n_tokens: u32,
    ) -> Result<(), HipError> {
        if n_tokens == 0 {
            return Ok(());
        }
        if qt_a == qt_b && n_tokens <= 12 && rows_a > 256 && rows_b > 256 && (n_cols % 8 == 0) {
            let func = match (qt_a, n_tokens) {
                (QuantType::Q4_K, 1) => Some(&self.gemm_dual_q4k_mt1),
                (QuantType::Q4_K, 2..=5) => Some(&self.gemm_dual_q4k_mt4),
                (QuantType::Q4_K, 6..=8) => Some(&self.gemm_dual_q4k_mt8),
                (QuantType::Q4_K, 9..=12) => Some(&self.gemm_dual_q4k_mt12),
                (QuantType::Q5_K, 1) => Some(&self.gemm_dual_q5k_mt1),
                (QuantType::Q5_K, 2..=5) => Some(&self.gemm_dual_q5k_mt4),
                (QuantType::Q5_K, 6..=8) => Some(&self.gemm_dual_q5k_mt8),
                (QuantType::Q5_K, 9..=12) => Some(&self.gemm_dual_q5k_mt12),
                (QuantType::Q6_K, 1) => Some(&self.gemm_dual_q6k_mt1),
                (QuantType::Q6_K, 2..=5) => Some(&self.gemm_dual_q6k_mt4),
                (QuantType::Q6_K, 6..=8) => Some(&self.gemm_dual_q6k_mt8),
                (QuantType::Q6_K, 9..=12) => Some(&self.gemm_dual_q6k_mt12),
                (QuantType::Q8_0, 1) => Some(&self.gemm_dual_q8_0_mt1),
                (QuantType::Q8_0, 2..=5) => Some(&self.gemm_dual_q8_0_mt4),
                (QuantType::Q8_0, 6..=8) => Some(&self.gemm_dual_q8_0_mt8),
                (QuantType::Q8_0, 9..=12) => Some(&self.gemm_dual_q8_0_mt12),
                (QuantType::IQ4_XS, 1) => Some(&self.gemm_dual_iq4xs_mt1),
                (QuantType::IQ4_XS, 2..=5) => Some(&self.gemm_dual_iq4xs_mt4),
                (QuantType::IQ4_XS, 6..=8) => Some(&self.gemm_dual_iq4xs_mt8),
                (QuantType::IQ4_XS, 9..=12) => Some(&self.gemm_dual_iq4xs_mt12),
                (QuantType::BF16, 1) => Some(&self.gemm_dual_bf16_mt1),
                (QuantType::BF16, 2..=5) => Some(&self.gemm_dual_bf16_mt4),
                (QuantType::BF16, 6..=8) => Some(&self.gemm_dual_bf16_mt8),
                (QuantType::BF16, 9..=12) => Some(&self.gemm_dual_bf16_mt12),
                _ => None,
            };
            if let Some(f) = func {
                let row_bytes = qt_a.row_bytes(n_cols as usize);
                let nt_i = n_tokens as i32;
                let blocks = (rows_a as u32).div_ceil(8) + (rows_b as u32).div_ceil(8);
                let mut args: [*mut c_void; 10] = [
                    &w_a as *const _ as *mut c_void,
                    &y_a as *const _ as *mut c_void,
                    &rows_a as *const _ as *mut c_void,
                    &w_b as *const _ as *mut c_void,
                    &y_b as *const _ as *mut c_void,
                    &rows_b as *const _ as *mut c_void,
                    &x as *const _ as *mut c_void,
                    &n_cols as *const _ as *mut c_void,
                    &row_bytes as *const _ as *mut c_void,
                    &nt_i as *const _ as *mut c_void,
                ];
                return unsafe { f.launch((blocks, 1, 1), (128, 1, 1), 0, stream, &mut args) };
            }
        }
        self.gemm_quant(stream, w_a, x, y_a, rows_a, n_cols, qt_a, n_tokens)?;
        self.gemm_quant(stream, w_b, x, y_b, rows_b, n_cols, qt_b, n_tokens)
    }

    pub fn embed_gather(
        &self,
        stream: &HipStream,
        tok_embd: *const u8,
        token_ids: *const i32,
        out: *mut f32,
        n_embd: i32,
        qt: QuantType,
        n_tokens: i32,
    ) -> Result<(), HipError> {
        let row_bytes = qt.row_bytes(n_embd as usize);
        let q_code = qt as i32;
        let mut args: [*mut c_void; 7] = [
            &tok_embd as *const _ as *mut c_void,
            &token_ids as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &row_bytes as *const _ as *mut c_void,
            &q_code as *const _ as *mut c_void,
            &n_tokens as *const _ as *mut c_void,
        ];
        unsafe {
            self.embed_gather_f32
                .launch((n_tokens as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn moe_topk_softmax(
        &self,
        stream: &HipStream,
        logits: *const f32,
        top_idx: *mut i32,
        top_wts: *mut f32,
        n_experts: i32,
        top_k: i32,
        n_tokens: u32,
    ) -> Result<(), HipError> {
        let mut args: [*mut c_void; 5] = [
            &logits as *const _ as *mut c_void,
            &top_idx as *const _ as *mut c_void,
            &top_wts as *const _ as *mut c_void,
            &n_experts as *const _ as *mut c_void,
            &top_k as *const _ as *mut c_void,
        ];
        if n_experts <= 1024 && top_k <= 32 {
            unsafe {
                self.moe_topk_softmax_f32
                    .launch((n_tokens, 1, 1), (32, 1, 1), 0, stream, &mut args)
            }
        } else {
            unsafe {
                self.moe_topk_softmax_large_f32
                    .launch((n_tokens, 1, 1), (256, 1, 1), 0, stream, &mut args)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_gate_up_resident(
        &self,
        stream: &HipStream,
        w_gate_gpu: *const u8,
        w_up_gpu: *const u8,
        exp_to_slot: *const i32,
        top_idx: *const i32,
        x: *const f32,
        hidden_buf: *mut f32,
        n_embd: i32,
        n_ff: i32,
        top_k: i32,
        qt_gate: QuantType,
        qt_up: QuantType,
        n_tokens: u32,
    ) -> Result<(), HipError> {
        self.moe_gate_up_resident_clamped(
            stream, w_gate_gpu, w_up_gpu, exp_to_slot, top_idx, x, hidden_buf, n_embd, n_ff, top_k, qt_gate, qt_up,
            n_tokens, 0.0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_gate_up_resident_clamped(
        &self,
        stream: &HipStream,
        w_gate_gpu: *const u8,
        w_up_gpu: *const u8,
        exp_to_slot: *const i32,
        top_idx: *const i32,
        x: *const f32,
        hidden_buf: *mut f32,
        n_embd: i32,
        n_ff: i32,
        top_k: i32,
        qt_gate: QuantType,
        qt_up: QuantType,
        n_tokens: u32,
        swiglu_limit: f32,
    ) -> Result<(), HipError> {
        let rb_g = qt_gate.row_bytes(n_embd as usize);
        let rb_u = qt_up.row_bytes(n_embd as usize);
        let cg = qt_gate as i32;
        let cu = qt_up as i32;
        let blocks_x = (n_ff as u32).div_ceil(4);
        let mut args: [*mut c_void; 14] = [
            &w_gate_gpu as *const _ as *mut c_void,
            &w_up_gpu as *const _ as *mut c_void,
            &exp_to_slot as *const _ as *mut c_void,
            &top_idx as *const _ as *mut c_void,
            &x as *const _ as *mut c_void,
            &hidden_buf as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &n_ff as *const _ as *mut c_void,
            &top_k as *const _ as *mut c_void,
            &rb_g as *const _ as *mut c_void,
            &rb_u as *const _ as *mut c_void,
            &cg as *const _ as *mut c_void,
            &cu as *const _ as *mut c_void,
            &swiglu_limit as *const _ as *mut c_void,
        ];
        unsafe {
            self.moe_gate_up_resident_f32.launch(
                (blocks_x, top_k as u32, n_tokens),
                (128, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_resident_accum(
        &self,
        stream: &HipStream,
        w_down_gpu: *const u8,
        exp_to_slot: *const i32,
        top_idx: *const i32,
        top_wts: *const f32,
        hidden_buf: *const f32,
        moe_out: *mut f32,
        n_embd: i32,
        n_ff: i32,
        top_k: i32,
        qt_down: QuantType,
        n_tokens: u32,
    ) -> Result<(), HipError> {
        let rb_d = qt_down.row_bytes(n_ff as usize);
        let cd = qt_down as i32;
        let blocks_x = (n_embd as u32).div_ceil(4);
        let mut args: [*mut c_void; 11] = [
            &w_down_gpu as *const _ as *mut c_void,
            &exp_to_slot as *const _ as *mut c_void,
            &top_idx as *const _ as *mut c_void,
            &top_wts as *const _ as *mut c_void,
            &hidden_buf as *const _ as *mut c_void,
            &moe_out as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &n_ff as *const _ as *mut c_void,
            &top_k as *const _ as *mut c_void,
            &rb_d as *const _ as *mut c_void,
            &cd as *const _ as *mut c_void,
        ];
        unsafe {
            self.moe_down_resident_accum_f32.launch(
                (blocks_x, n_tokens, 1),
                (128, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_build_buckets(
        &self,
        stream: &HipStream,
        top_idx: *const i32,
        exp_to_slot: *const i32,
        active_slots: *mut i32,
        bucket_offsets: *mut i32,
        bucket_assigns: *mut i32,
        d_n_active: *mut i32,
        d_miss_count: *mut i32,
        n_assigns: i32,
        n_experts: i32,
    ) -> Result<(), HipError> {
        let mut args: [*mut c_void; 9] = [
            &top_idx as *const _ as *mut c_void,
            &exp_to_slot as *const _ as *mut c_void,
            &active_slots as *const _ as *mut c_void,
            &bucket_offsets as *const _ as *mut c_void,
            &bucket_assigns as *const _ as *mut c_void,
            &d_n_active as *const _ as *mut c_void,
            &d_miss_count as *const _ as *mut c_void,
            &n_assigns as *const _ as *mut c_void,
            &n_experts as *const _ as *mut c_void,
        ];
        unsafe {
            self.moe_build_buckets_i32
                .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_gate_up_bucketed(
        &self,
        stream: &HipStream,
        w_gate_gpu: *const u8,
        gate_exp_stride: usize,
        w_up_gpu: *const u8,
        up_exp_stride: usize,
        active_slots: *const i32,
        bucket_offsets: *const i32,
        bucket_assigns: *const i32,
        d_n_active: *const i32,
        x: *const f32,
        hidden_buf: *mut f32,
        n_embd: i32,
        n_ff: i32,
        top_k: i32,
        qt_gate: QuantType,
        qt_up: QuantType,
        max_buckets: u32,
        max_m: i32,
    ) -> Result<(), HipError> {
        self.moe_gate_up_bucketed_clamped(
            stream,
            w_gate_gpu,
            gate_exp_stride,
            w_up_gpu,
            up_exp_stride,
            active_slots,
            bucket_offsets,
            bucket_assigns,
            d_n_active,
            x,
            hidden_buf,
            n_embd,
            n_ff,
            top_k,
            qt_gate,
            qt_up,
            max_buckets,
            max_m,
            0.0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_gate_up_bucketed_clamped(
        &self,
        stream: &HipStream,
        w_gate_gpu: *const u8,
        gate_exp_stride: usize,
        w_up_gpu: *const u8,
        up_exp_stride: usize,
        active_slots: *const i32,
        bucket_offsets: *const i32,
        bucket_assigns: *const i32,
        d_n_active: *const i32,
        x: *const f32,
        hidden_buf: *mut f32,
        n_embd: i32,
        n_ff: i32,
        top_k: i32,
        qt_gate: QuantType,
        qt_up: QuantType,
        max_buckets: u32,
        max_m: i32,
        swiglu_limit: f32,
    ) -> Result<(), HipError> {
        let rb_g = qt_gate.row_bytes(n_embd as usize);
        let rb_u = qt_up.row_bytes(n_embd as usize);
        let blocks_x = (n_ff as u32).div_ceil(4);
        let spec_func = if qt_gate == qt_up && (n_embd % 8 == 0) {
            match qt_gate {
                QuantType::IQ3_S => Some(&self.moe_gate_up_bkt_iq3s),
                QuantType::IQ3_XXS => Some(&self.moe_gate_up_bkt_iq3xxs),
                QuantType::IQ2_S => Some(&self.moe_gate_up_bkt_iq2s),
                QuantType::IQ2_XXS => Some(&self.moe_gate_up_bkt_iq2xxs),
                QuantType::Q2_0 => Some(&self.moe_gate_up_bkt_q2_0),
                QuantType::IQ4_XS => Some(&self.moe_gate_up_bkt_iq4xs),
                QuantType::IQ2_XS => Some(&self.moe_gate_up_bkt_iq2xs),
                QuantType::MXFP4 => Some(&self.moe_gate_up_bkt_mxfp4),
                QuantType::Q4_K => Some(&self.moe_gate_up_bkt_q4k),
                QuantType::Q5_K => Some(&self.moe_gate_up_bkt_q5k),
                QuantType::Q6_K => Some(&self.moe_gate_up_bkt_q6k),
                _ => None,
            }
        } else {
            None
        };
        if let Some(func) = spec_func {
            let spec_bx = (n_ff as u32).div_ceil(8);
            let mut args: [*mut c_void; 17] = [
                &w_gate_gpu as *const _ as *mut c_void,
                &gate_exp_stride as *const _ as *mut c_void,
                &w_up_gpu as *const _ as *mut c_void,
                &up_exp_stride as *const _ as *mut c_void,
                &active_slots as *const _ as *mut c_void,
                &bucket_offsets as *const _ as *mut c_void,
                &bucket_assigns as *const _ as *mut c_void,
                &d_n_active as *const _ as *mut c_void,
                &x as *const _ as *mut c_void,
                &hidden_buf as *const _ as *mut c_void,
                &n_embd as *const _ as *mut c_void,
                &n_ff as *const _ as *mut c_void,
                &top_k as *const _ as *mut c_void,
                &rb_g as *const _ as *mut c_void,
                &rb_u as *const _ as *mut c_void,
                &max_m as *const _ as *mut c_void,
                &swiglu_limit as *const _ as *mut c_void,
            ];
            return unsafe { func.launch((spec_bx, max_buckets, 1), (128, 1, 1), 0, stream, &mut args) };
        }
        let cg = qt_gate as i32;
        let cu = qt_up as i32;
        let mut args: [*mut c_void; 19] = [
            &w_gate_gpu as *const _ as *mut c_void,
            &gate_exp_stride as *const _ as *mut c_void,
            &w_up_gpu as *const _ as *mut c_void,
            &up_exp_stride as *const _ as *mut c_void,
            &active_slots as *const _ as *mut c_void,
            &bucket_offsets as *const _ as *mut c_void,
            &bucket_assigns as *const _ as *mut c_void,
            &d_n_active as *const _ as *mut c_void,
            &x as *const _ as *mut c_void,
            &hidden_buf as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &n_ff as *const _ as *mut c_void,
            &top_k as *const _ as *mut c_void,
            &rb_g as *const _ as *mut c_void,
            &rb_u as *const _ as *mut c_void,
            &cg as *const _ as *mut c_void,
            &cu as *const _ as *mut c_void,
            &max_m as *const _ as *mut c_void,
            &swiglu_limit as *const _ as *mut c_void,
        ];
        unsafe {
            self.moe_gate_up_bucketed_f32
                .launch((blocks_x, max_buckets, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn supports_moe_multibank_gu(qt_gate: QuantType, qt_up: QuantType, qt_hot_gate: QuantType, qt_hot_up: QuantType, n_embd: i32) -> bool {
        qt_gate == qt_up
            && qt_hot_gate == QuantType::MXFP4
            && qt_hot_up == QuantType::MXFP4
            && (n_embd % 8 == 0)
            && matches!(qt_gate, QuantType::MXFP4 | QuantType::IQ2_XXS | QuantType::IQ2_S | QuantType::IQ3_S)
    }

    pub fn supports_moe_multibank_down(qt_down: QuantType, qt_hot_down: QuantType, n_ff: i32) -> bool {
        qt_hot_down == QuantType::MXFP4
            && (n_ff % 128 == 0)
            && matches!(qt_down, QuantType::MXFP4 | QuantType::IQ2_XXS | QuantType::IQ2_S | QuantType::IQ3_S)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_gate_up_bucketed_multibank_clamped(
        &self,
        stream: &HipStream,
        wg_b: *const u8,
        gs_b: usize,
        wu_b: *const u8,
        us_b: usize,
        qt_b: QuantType,
        wg_hot: *const u8,
        gs_hot: usize,
        wu_hot: *const u8,
        us_hot: usize,
        wg_lent: *const u8,
        wu_lent: *const u8,
        active_slots: *const i32,
        bucket_offsets: *const i32,
        bucket_assigns: *const i32,
        d_n_active: *const i32,
        x: *const f32,
        hidden_buf: *mut f32,
        n_embd: i32,
        n_ff: i32,
        top_k: i32,
        max_buckets: u32,
        max_m: i32,
        swiglu_limit: f32,
        wide_mc: bool,
    ) -> Result<(), HipError> {
        let func = match (qt_b, wide_mc) {
            (QuantType::MXFP4, false) => &self.moe_gate_up_bkt_mb_mxfp4,
            (QuantType::IQ2_XXS, false) => &self.moe_gate_up_bkt_mb_iq2xxs,
            (QuantType::IQ2_S, false) => &self.moe_gate_up_bkt_mb_iq2s,
            (QuantType::IQ3_S, false) => &self.moe_gate_up_bkt_mb_iq3s,
            (QuantType::MXFP4, true) => &self.moe_gate_up_bkt_mb10_mxfp4,
            (QuantType::IQ2_XXS, true) => &self.moe_gate_up_bkt_mb10_iq2xxs,
            (QuantType::IQ2_S, true) => &self.moe_gate_up_bkt_mb10_iq2s,
            (QuantType::IQ3_S, true) => &self.moe_gate_up_bkt_mb10_iq3s,
            _ => return Err(HipError::InvalidName(format!("unsupported multibank gate_up quant {qt_b:?}"))),
        };
        let rbg_b = qt_b.row_bytes(n_embd as usize);
        let rbu_b = rbg_b;
        let rbg_hot = QuantType::MXFP4.row_bytes(n_embd as usize);
        let rbu_hot = rbg_hot;
        let spec_bx = (n_ff as u32).div_ceil(8);
        let mut args: [*mut c_void; 25] = [
            &wg_b as *const _ as *mut c_void,
            &gs_b as *const _ as *mut c_void,
            &wu_b as *const _ as *mut c_void,
            &us_b as *const _ as *mut c_void,
            &rbg_b as *const _ as *mut c_void,
            &rbu_b as *const _ as *mut c_void,
            &wg_hot as *const _ as *mut c_void,
            &gs_hot as *const _ as *mut c_void,
            &wu_hot as *const _ as *mut c_void,
            &us_hot as *const _ as *mut c_void,
            &rbg_hot as *const _ as *mut c_void,
            &rbu_hot as *const _ as *mut c_void,
            &wg_lent as *const _ as *mut c_void,
            &wu_lent as *const _ as *mut c_void,
            &active_slots as *const _ as *mut c_void,
            &bucket_offsets as *const _ as *mut c_void,
            &bucket_assigns as *const _ as *mut c_void,
            &d_n_active as *const _ as *mut c_void,
            &x as *const _ as *mut c_void,
            &hidden_buf as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &n_ff as *const _ as *mut c_void,
            &top_k as *const _ as *mut c_void,
            &max_m as *const _ as *mut c_void,
            &swiglu_limit as *const _ as *mut c_void,
        ];
        unsafe { func.launch((spec_bx, max_buckets, 1), (128, 1, 1), 0, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_wmma_gate_up_bucketed(
        &self,
        stream: &HipStream,
        w_gate_gpu: *const u8,
        gate_exp_stride: usize,
        w_up_gpu: *const u8,
        up_exp_stride: usize,
        active_slots: *const i32,
        bucket_offsets: *const i32,
        bucket_assigns: *const i32,
        d_n_active: *const i32,
        x: *const f32,
        hidden_buf: *mut f32,
        n_embd: i32,
        n_ff: i32,
        top_k: i32,
        qt_gate: QuantType,
        qt_up: QuantType,
        max_buckets: u32,
        min_m: i32,
        max_m_cap: u32,
    ) -> Result<(), HipError> {
        self.moe_wmma_gate_up_bucketed_clamped(
            stream,
            w_gate_gpu,
            gate_exp_stride,
            w_up_gpu,
            up_exp_stride,
            active_slots,
            bucket_offsets,
            bucket_assigns,
            d_n_active,
            x,
            hidden_buf,
            n_embd,
            n_ff,
            top_k,
            qt_gate,
            qt_up,
            max_buckets,
            min_m,
            max_m_cap,
            0.0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_wmma_gate_up_bucketed_clamped(
        &self,
        stream: &HipStream,
        w_gate_gpu: *const u8,
        gate_exp_stride: usize,
        w_up_gpu: *const u8,
        up_exp_stride: usize,
        active_slots: *const i32,
        bucket_offsets: *const i32,
        bucket_assigns: *const i32,
        d_n_active: *const i32,
        x: *const f32,
        hidden_buf: *mut f32,
        n_embd: i32,
        n_ff: i32,
        top_k: i32,
        qt_gate: QuantType,
        qt_up: QuantType,
        max_buckets: u32,
        min_m: i32,
        max_m_cap: u32,
        swiglu_limit: f32,
    ) -> Result<(), HipError> {
        let rb_g = qt_gate.row_bytes(n_embd as usize);
        let rb_u = qt_up.row_bytes(n_embd as usize);
        let blocks_x = (n_ff as u32).div_ceil(32);
        let spec_func = if qt_gate == qt_up && (n_embd % 32 == 0) {
            match qt_gate {
                QuantType::IQ3_XXS => Some(&self.moe_wmma_gu_iq3xxs),
                QuantType::IQ2_S => Some(&self.moe_wmma_gu_iq2s),
                QuantType::IQ2_XXS => Some(&self.moe_wmma_gu_iq2xxs),
                QuantType::IQ3_S => Some(&self.moe_wmma_gu_iq3s),
                QuantType::Q2_0 => Some(&self.moe_wmma_gu_q2_0),
                QuantType::IQ4_XS => Some(&self.moe_wmma_gu_iq4xs),
                QuantType::IQ2_XS => Some(&self.moe_wmma_gu_iq2xs),
                QuantType::MXFP4 => Some(&self.moe_wmma_gu_mxfp4),
                QuantType::Q4_K => Some(&self.moe_wmma_gu_q4k),
                QuantType::Q5_K => Some(&self.moe_wmma_gu_q5k),
                QuantType::Q6_K => Some(&self.moe_wmma_gu_q6k),
                _ => None,
            }
        } else {
            None
        };
        if let Some(func) = spec_func {
            let spec_bx = (n_ff as u32).div_ceil(64);
            let tiles_z = max_m_cap.max(1).div_ceil(128);
            let mut sargs: [*mut c_void; 17] = [
                &w_gate_gpu as *const _ as *mut c_void,
                &gate_exp_stride as *const _ as *mut c_void,
                &w_up_gpu as *const _ as *mut c_void,
                &up_exp_stride as *const _ as *mut c_void,
                &active_slots as *const _ as *mut c_void,
                &bucket_offsets as *const _ as *mut c_void,
                &bucket_assigns as *const _ as *mut c_void,
                &d_n_active as *const _ as *mut c_void,
                &x as *const _ as *mut c_void,
                &hidden_buf as *const _ as *mut c_void,
                &n_embd as *const _ as *mut c_void,
                &n_ff as *const _ as *mut c_void,
                &top_k as *const _ as *mut c_void,
                &rb_g as *const _ as *mut c_void,
                &rb_u as *const _ as *mut c_void,
                &min_m as *const _ as *mut c_void,
                &swiglu_limit as *const _ as *mut c_void,
            ];
            return unsafe { func.launch((spec_bx, max_buckets, tiles_z), (256, 1, 1), 0, stream, &mut sargs) };
        }
        let cg = qt_gate as i32;
        let cu = qt_up as i32;
        let tiles_z = max_m_cap.max(1).div_ceil(32);
        let mut args: [*mut c_void; 19] = [
            &w_gate_gpu as *const _ as *mut c_void,
            &gate_exp_stride as *const _ as *mut c_void,
            &w_up_gpu as *const _ as *mut c_void,
            &up_exp_stride as *const _ as *mut c_void,
            &active_slots as *const _ as *mut c_void,
            &bucket_offsets as *const _ as *mut c_void,
            &bucket_assigns as *const _ as *mut c_void,
            &d_n_active as *const _ as *mut c_void,
            &x as *const _ as *mut c_void,
            &hidden_buf as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &n_ff as *const _ as *mut c_void,
            &top_k as *const _ as *mut c_void,
            &rb_g as *const _ as *mut c_void,
            &rb_u as *const _ as *mut c_void,
            &cg as *const _ as *mut c_void,
            &cu as *const _ as *mut c_void,
            &min_m as *const _ as *mut c_void,
            &swiglu_limit as *const _ as *mut c_void,
        ];
        unsafe {
            self.moe_wmma_gate_up_bucketed_gfx12
                .launch((blocks_x, max_buckets, tiles_z), (128, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_bucketed_write(
        &self,
        stream: &HipStream,
        w_down_gpu: *const u8,
        down_exp_stride: usize,
        active_slots: *const i32,
        bucket_offsets: *const i32,
        bucket_assigns: *const i32,
        d_n_active: *const i32,
        top_wts: *const f32,
        hidden_buf: *const f32,
        out_tmp: *mut f32,
        n_embd: i32,
        n_ff: i32,
        qt_down: QuantType,
        max_buckets: u32,
    ) -> Result<(), HipError> {
        let rb_d = qt_down.row_bytes(n_ff as usize);
        let blocks_x = (n_embd as u32).div_ceil(4);
        let spec_func = if (n_ff % 128) == 0 {
            match qt_down {
                QuantType::IQ3_S => Some(&self.moe_down_bkt_w_iq3s),
                QuantType::IQ4_NL => Some(&self.moe_down_bkt_w_iq4nl),
                QuantType::IQ4_XS => Some(&self.moe_down_bkt_w_iq4xs),
                QuantType::Q2_0 => Some(&self.moe_down_bkt_w_q2_0),
                QuantType::IQ3_XXS => Some(&self.moe_down_bkt_w_iq3xxs),
                QuantType::IQ2_S => Some(&self.moe_down_bkt_w_iq2s),
                QuantType::IQ2_XXS => Some(&self.moe_down_bkt_w_iq2xxs),
                QuantType::IQ2_XS => Some(&self.moe_down_bkt_w_iq2xs),
                QuantType::MXFP4 => Some(&self.moe_down_bkt_w_mxfp4),
                QuantType::Q4_K => Some(&self.moe_down_bkt_w_q4k),
                QuantType::Q5_K => Some(&self.moe_down_bkt_w_q5k),
                QuantType::Q6_K => Some(&self.moe_down_bkt_w_q6k),
                _ => None,
            }
        } else {
            None
        };
        if let Some(func) = spec_func {
            let spec_bx = (n_embd as u32).div_ceil(16);
            let mut args: [*mut c_void; 12] = [
                &w_down_gpu as *const _ as *mut c_void,
                &down_exp_stride as *const _ as *mut c_void,
                &active_slots as *const _ as *mut c_void,
                &bucket_offsets as *const _ as *mut c_void,
                &bucket_assigns as *const _ as *mut c_void,
                &d_n_active as *const _ as *mut c_void,
                &top_wts as *const _ as *mut c_void,
                &hidden_buf as *const _ as *mut c_void,
                &out_tmp as *const _ as *mut c_void,
                &n_embd as *const _ as *mut c_void,
                &n_ff as *const _ as *mut c_void,
                &rb_d as *const _ as *mut c_void,
            ];
            return unsafe { func.launch((spec_bx, max_buckets, 1), (128, 1, 1), 0, stream, &mut args) };
        }
        let cd = qt_down as i32;
        let mut args: [*mut c_void; 13] = [
            &w_down_gpu as *const _ as *mut c_void,
            &down_exp_stride as *const _ as *mut c_void,
            &active_slots as *const _ as *mut c_void,
            &bucket_offsets as *const _ as *mut c_void,
            &bucket_assigns as *const _ as *mut c_void,
            &d_n_active as *const _ as *mut c_void,
            &top_wts as *const _ as *mut c_void,
            &hidden_buf as *const _ as *mut c_void,
            &out_tmp as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &n_ff as *const _ as *mut c_void,
            &rb_d as *const _ as *mut c_void,
            &cd as *const _ as *mut c_void,
        ];
        unsafe {
            self.moe_down_bucketed_write_f32
                .launch((blocks_x, max_buckets, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_bucketed_write_multibank(
        &self,
        stream: &HipStream,
        wd_b: *const u8,
        ds_b: usize,
        qt_b: QuantType,
        wd_hot: *const u8,
        ds_hot: usize,
        wd_lent: *const u8,
        active_slots: *const i32,
        bucket_offsets: *const i32,
        bucket_assigns: *const i32,
        d_n_active: *const i32,
        top_wts: *const f32,
        hidden_buf: *const f32,
        out_tmp: *mut f32,
        n_embd: i32,
        n_ff: i32,
        max_buckets: u32,
        wide_mc: bool,
    ) -> Result<(), HipError> {
        let func = match (qt_b, wide_mc) {
            (QuantType::MXFP4, false) => &self.moe_down_bkt_w_mb_mxfp4,
            (QuantType::IQ2_XXS, false) => &self.moe_down_bkt_w_mb_iq2xxs,
            (QuantType::IQ2_S, false) => &self.moe_down_bkt_w_mb_iq2s,
            (QuantType::IQ3_S, false) => &self.moe_down_bkt_w_mb_iq3s,
            (QuantType::MXFP4, true) => &self.moe_down_bkt_w_mb10_mxfp4,
            (QuantType::IQ2_XXS, true) => &self.moe_down_bkt_w_mb10_iq2xxs,
            (QuantType::IQ2_S, true) => &self.moe_down_bkt_w_mb10_iq2s,
            (QuantType::IQ3_S, true) => &self.moe_down_bkt_w_mb10_iq3s,
            _ => return Err(HipError::InvalidName(format!("unsupported multibank down quant {qt_b:?}"))),
        };
        let rbd_b = qt_b.row_bytes(n_ff as usize);
        let rbd_hot = QuantType::MXFP4.row_bytes(n_ff as usize);
        let spec_bx = (n_embd as u32).div_ceil(16);
        let mut args: [*mut c_void; 16] = [
            &wd_b as *const _ as *mut c_void,
            &ds_b as *const _ as *mut c_void,
            &rbd_b as *const _ as *mut c_void,
            &wd_hot as *const _ as *mut c_void,
            &ds_hot as *const _ as *mut c_void,
            &rbd_hot as *const _ as *mut c_void,
            &wd_lent as *const _ as *mut c_void,
            &active_slots as *const _ as *mut c_void,
            &bucket_offsets as *const _ as *mut c_void,
            &bucket_assigns as *const _ as *mut c_void,
            &d_n_active as *const _ as *mut c_void,
            &top_wts as *const _ as *mut c_void,
            &hidden_buf as *const _ as *mut c_void,
            &out_tmp as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &n_ff as *const _ as *mut c_void,
        ];
        unsafe { func.launch((spec_bx, max_buckets, 1), (128, 1, 1), 0, stream, &mut args) }
    }

    pub fn moe_reduce_topk(
        &self,
        stream: &HipStream,
        out_tmp: *const f32,
        top_idx: *const i32,
        exp_to_slot: *const i32,
        moe_out: *mut f32,
        n_embd: i32,
        top_k: i32,
        n_tokens: u32,
    ) -> Result<(), HipError> {
        let blocks_x = (n_embd as u32).div_ceil(256);
        let mut args: [*mut c_void; 6] = [
            &out_tmp as *const _ as *mut c_void,
            &top_idx as *const _ as *mut c_void,
            &exp_to_slot as *const _ as *mut c_void,
            &moe_out as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &top_k as *const _ as *mut c_void,
        ];
        unsafe {
            self.moe_reduce_topk_f32
                .launch((blocks_x, n_tokens, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn supports_moe_down_bf16_reduce(qt_down: QuantType, n_ff: i32) -> bool {
        (n_ff % 128) == 0
            && matches!(
                qt_down,
                QuantType::MXFP4 | QuantType::Q4_K | QuantType::Q5_K | QuantType::Q6_K
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_prefill_bf16_reduce(
        &self,
        stream: &HipStream,
        w_down_gpu: *const u8,
        down_exp_stride: usize,
        active_slots: *const i32,
        bucket_offsets: *const i32,
        bucket_assigns: *const i32,
        d_n_active: *const i32,
        top_wts: *const f32,
        hidden_buf: *const f32,
        out_bf16: *mut u16,
        moe_out: *mut f32,
        n_embd: i32,
        n_ff: i32,
        top_k: i32,
        qt_down: QuantType,
        max_buckets: u32,
        simt_max_m: i32,
        wmma_min_m: i32,
        max_m_cap: u32,
        n_tokens: u32,
    ) -> Result<(), HipError> {
        let rb_d = qt_down.row_bytes(n_ff as usize);
        let (simt_fn, wmma_fn) = match qt_down {
            QuantType::MXFP4 => (&self.moe_down_bkt_bf16_mxfp4, &self.moe_wmma_dn_bf16_mxfp4),
            QuantType::Q4_K => (&self.moe_down_bkt_bf16_q4k, &self.moe_wmma_dn_bf16_q4k),
            QuantType::Q5_K => (&self.moe_down_bkt_bf16_q5k, &self.moe_wmma_dn_bf16_q5k),
            QuantType::Q6_K => (&self.moe_down_bkt_bf16_q6k, &self.moe_wmma_dn_bf16_q6k),
            _ => unreachable!("caller must check supports_moe_down_bf16_reduce"),
        };
        let simt_bx = (n_embd as u32).div_ceil(16);
        let mut sargs: [*mut c_void; 13] = [
            &w_down_gpu as *const _ as *mut c_void,
            &down_exp_stride as *const _ as *mut c_void,
            &active_slots as *const _ as *mut c_void,
            &bucket_offsets as *const _ as *mut c_void,
            &bucket_assigns as *const _ as *mut c_void,
            &d_n_active as *const _ as *mut c_void,
            &top_wts as *const _ as *mut c_void,
            &hidden_buf as *const _ as *mut c_void,
            &out_bf16 as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &n_ff as *const _ as *mut c_void,
            &rb_d as *const _ as *mut c_void,
            &simt_max_m as *const _ as *mut c_void,
        ];
        unsafe {
            simt_fn.launch((simt_bx, max_buckets, 1), (128, 1, 1), 0, stream, &mut sargs)?;
        }
        let wmma_bx = (n_embd as u32).div_ceil(64);
        let tiles_z = max_m_cap.max(1).div_ceil(128);
        let mut wargs: [*mut c_void; 14] = [
            &w_down_gpu as *const _ as *mut c_void,
            &down_exp_stride as *const _ as *mut c_void,
            &active_slots as *const _ as *mut c_void,
            &bucket_offsets as *const _ as *mut c_void,
            &bucket_assigns as *const _ as *mut c_void,
            &d_n_active as *const _ as *mut c_void,
            &top_wts as *const _ as *mut c_void,
            &hidden_buf as *const _ as *mut c_void,
            &out_bf16 as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &n_ff as *const _ as *mut c_void,
            &top_k as *const _ as *mut c_void,
            &rb_d as *const _ as *mut c_void,
            &wmma_min_m as *const _ as *mut c_void,
        ];
        unsafe {
            wmma_fn.launch((wmma_bx, max_buckets, tiles_z), (256, 1, 1), 0, stream, &mut wargs)?;
        }
        let red_bx = (n_embd as u32).div_ceil(256 * 8);
        let out_bf16_c = out_bf16 as *const u16;
        let mut rargs: [*mut c_void; 4] = [
            &out_bf16_c as *const _ as *mut c_void,
            &moe_out as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &top_k as *const _ as *mut c_void,
        ];
        unsafe {
            self.moe_reduce_topk_bf16_add_f32
                .launch((red_bx, n_tokens, 1), (256, 1, 1), 0, stream, &mut rargs)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_bucketed_atomic(
        &self,
        stream: &HipStream,
        w_down_gpu: *const u8,
        down_exp_stride: usize,
        active_slots: *const i32,
        bucket_offsets: *const i32,
        bucket_assigns: *const i32,
        d_n_active: *const i32,
        top_wts: *const f32,
        hidden_buf: *const f32,
        moe_out: *mut f32,
        n_embd: i32,
        n_ff: i32,
        top_k: i32,
        qt_down: QuantType,
        max_buckets: u32,
        max_m: i32,
    ) -> Result<(), HipError> {
        let rb_d = qt_down.row_bytes(n_ff as usize);
        let spec_func = if (n_ff % 128) == 0 {
            match qt_down {
                QuantType::IQ3_S => Some(&self.moe_down_bkt_a_iq3s),
                QuantType::IQ4_NL => Some(&self.moe_down_bkt_a_iq4nl),
                QuantType::IQ4_XS => Some(&self.moe_down_bkt_a_iq4xs),
                QuantType::Q2_0 => Some(&self.moe_down_bkt_a_q2_0),
                QuantType::IQ3_XXS => Some(&self.moe_down_bkt_a_iq3xxs),
                QuantType::IQ2_S => Some(&self.moe_down_bkt_a_iq2s),
                QuantType::IQ2_XXS => Some(&self.moe_down_bkt_a_iq2xxs),
                QuantType::IQ2_XS => Some(&self.moe_down_bkt_a_iq2xs),
                QuantType::MXFP4 => Some(&self.moe_down_bkt_a_mxfp4),
                QuantType::Q4_K => Some(&self.moe_down_bkt_a_q4k),
                QuantType::Q5_K => Some(&self.moe_down_bkt_a_q5k),
                QuantType::Q6_K => Some(&self.moe_down_bkt_a_q6k),
                _ => None,
            }
        } else {
            None
        };
        if let Some(func) = spec_func {
            let spec_bx = (n_embd as u32).div_ceil(16);
            let mut sargs: [*mut c_void; 14] = [
                &w_down_gpu as *const _ as *mut c_void,
                &down_exp_stride as *const _ as *mut c_void,
                &active_slots as *const _ as *mut c_void,
                &bucket_offsets as *const _ as *mut c_void,
                &bucket_assigns as *const _ as *mut c_void,
                &d_n_active as *const _ as *mut c_void,
                &top_wts as *const _ as *mut c_void,
                &hidden_buf as *const _ as *mut c_void,
                &moe_out as *const _ as *mut c_void,
                &n_embd as *const _ as *mut c_void,
                &n_ff as *const _ as *mut c_void,
                &top_k as *const _ as *mut c_void,
                &rb_d as *const _ as *mut c_void,
                &max_m as *const _ as *mut c_void,
            ];
            return unsafe { func.launch((spec_bx, max_buckets, 1), (128, 1, 1), 0, stream, &mut sargs) };
        }
        let cd = qt_down as i32;
        let blocks_x = (n_embd as u32).div_ceil(4);
        let mut args: [*mut c_void; 15] = [
            &w_down_gpu as *const _ as *mut c_void,
            &down_exp_stride as *const _ as *mut c_void,
            &active_slots as *const _ as *mut c_void,
            &bucket_offsets as *const _ as *mut c_void,
            &bucket_assigns as *const _ as *mut c_void,
            &d_n_active as *const _ as *mut c_void,
            &top_wts as *const _ as *mut c_void,
            &hidden_buf as *const _ as *mut c_void,
            &moe_out as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &n_ff as *const _ as *mut c_void,
            &top_k as *const _ as *mut c_void,
            &rb_d as *const _ as *mut c_void,
            &cd as *const _ as *mut c_void,
            &max_m as *const _ as *mut c_void,
        ];
        unsafe {
            self.moe_down_bucketed_atomic_f32
                .launch((blocks_x, max_buckets, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_wmma_down_bucketed_atomic(
        &self,
        stream: &HipStream,
        w_down_gpu: *const u8,
        down_exp_stride: usize,
        active_slots: *const i32,
        bucket_offsets: *const i32,
        bucket_assigns: *const i32,
        d_n_active: *const i32,
        top_wts: *const f32,
        hidden_buf: *const f32,
        moe_out: *mut f32,
        n_embd: i32,
        n_ff: i32,
        top_k: i32,
        qt_down: QuantType,
        max_buckets: u32,
        min_m: i32,
        max_m_cap: u32,
    ) -> Result<(), HipError> {
        let rb_d = qt_down.row_bytes(n_ff as usize);
        let blocks_x = (n_embd as u32).div_ceil(32);
        let spec_func = if (n_ff % 32) == 0 {
            match qt_down {
                QuantType::IQ4_NL => Some(&self.moe_wmma_dn_iq4nl),
                QuantType::IQ4_XS => Some(&self.moe_wmma_dn_iq4xs),
                QuantType::Q2_0 => Some(&self.moe_wmma_dn_q2_0),
                QuantType::IQ3_S => Some(&self.moe_wmma_dn_iq3s),
                QuantType::IQ3_XXS => Some(&self.moe_wmma_dn_iq3xxs),
                QuantType::IQ2_S => Some(&self.moe_wmma_dn_iq2s),
                QuantType::IQ2_XXS => Some(&self.moe_wmma_dn_iq2xxs),
                QuantType::IQ2_XS => Some(&self.moe_wmma_dn_iq2xs),
                QuantType::MXFP4 => Some(&self.moe_wmma_dn_mxfp4),
                QuantType::Q4_K => Some(&self.moe_wmma_dn_q4k),
                QuantType::Q5_K => Some(&self.moe_wmma_dn_q5k),
                QuantType::Q6_K => Some(&self.moe_wmma_dn_q6k),
                _ => None,
            }
        } else {
            None
        };
        if let Some(func) = spec_func {
            let spec_bx = (n_embd as u32).div_ceil(64);
            let tiles_z = max_m_cap.max(1).div_ceil(128);
            let mut sargs: [*mut c_void; 14] = [
                &w_down_gpu as *const _ as *mut c_void,
                &down_exp_stride as *const _ as *mut c_void,
                &active_slots as *const _ as *mut c_void,
                &bucket_offsets as *const _ as *mut c_void,
                &bucket_assigns as *const _ as *mut c_void,
                &d_n_active as *const _ as *mut c_void,
                &top_wts as *const _ as *mut c_void,
                &hidden_buf as *const _ as *mut c_void,
                &moe_out as *const _ as *mut c_void,
                &n_embd as *const _ as *mut c_void,
                &n_ff as *const _ as *mut c_void,
                &top_k as *const _ as *mut c_void,
                &rb_d as *const _ as *mut c_void,
                &min_m as *const _ as *mut c_void,
            ];
            return unsafe { func.launch((spec_bx, max_buckets, tiles_z), (256, 1, 1), 0, stream, &mut sargs) };
        }
        let cd = qt_down as i32;
        let tiles_z = max_m_cap.max(1).div_ceil(32);
        let mut args: [*mut c_void; 15] = [
            &w_down_gpu as *const _ as *mut c_void,
            &down_exp_stride as *const _ as *mut c_void,
            &active_slots as *const _ as *mut c_void,
            &bucket_offsets as *const _ as *mut c_void,
            &bucket_assigns as *const _ as *mut c_void,
            &d_n_active as *const _ as *mut c_void,
            &top_wts as *const _ as *mut c_void,
            &hidden_buf as *const _ as *mut c_void,
            &moe_out as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &n_ff as *const _ as *mut c_void,
            &top_k as *const _ as *mut c_void,
            &rb_d as *const _ as *mut c_void,
            &cd as *const _ as *mut c_void,
            &min_m as *const _ as *mut c_void,
        ];
        unsafe {
            self.moe_wmma_down_bucketed_atomic_gfx12
                .launch((blocks_x, max_buckets, tiles_z), (128, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn argmax(
        &self,
        stream: &HipStream,
        logits: *const f32,
        out_idx: *mut i32,
        vocab_size: i32,
    ) -> Result<(), HipError> {
        let mut args: [*mut c_void; 3] = [
            &logits as *const _ as *mut c_void,
            &out_idx as *const _ as *mut c_void,
            &vocab_size as *const _ as *mut c_void,
        ];
        unsafe {
            self.argmax_f32
                .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn argmax_batch(
        &self,
        stream: &HipStream,
        logits: *const f32,
        out_ids: *mut i32,
        vocab_size: i32,
        nt: u32,
    ) -> Result<(), HipError> {
        let mut args: [*mut c_void; 3] = [
            &logits as *const _ as *mut c_void,
            &out_ids as *const _ as *mut c_void,
            &vocab_size as *const _ as *mut c_void,
        ];
        unsafe {
            self.argmax_batch_f32
                .launch((nt, 1, 1), (1024, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn argmax_mapped_prob(
        &self,
        stream: &HipStream,
        logits: *const f32,
        map_ids: *const i32,
        out_ids: *mut i32,
        out_probs: *mut f32,
        vocab_size: i32,
        nt: u32,
    ) -> Result<(), HipError> {
        let mut args: [*mut c_void; 5] = [
            &logits as *const _ as *mut c_void,
            &map_ids as *const _ as *mut c_void,
            &out_ids as *const _ as *mut c_void,
            &out_probs as *const _ as *mut c_void,
            &vocab_size as *const _ as *mut c_void,
        ];
        unsafe {
            self.argmax_mapped_prob_f32
                .launch((nt, 1, 1), (1024, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn topk_logits(
        &self,
        stream: &HipStream,
        logits: *const f32,
        out_ids: *mut i32,
        out_vals: *mut f32,
        vocab_size: i32,
        top_k: i32,
        nt: u32,
    ) -> Result<(), HipError> {
        assert!(
            nt as usize <= TOPK_LOGITS_MAX_NT
                && (1..=TOPK_LOGITS_MAX_K as i32).contains(&top_k)
                && (1..=TOPK_LOGITS_MAX_VOCAB as i32).contains(&vocab_size),
            "topk_logits bounds violated: nt={nt}, top_k={top_k}, vocab_size={vocab_size}"
        );
        let s1_ids = self.topk_logits_ws.s1_ids.as_ptr() as *mut i32;
        let s1_vals = self.topk_logits_ws.s1_vals.as_ptr() as *mut f32;
        let mut args1: [*mut c_void; 5] = [
            &logits as *const _ as *mut c_void,
            &s1_ids as *const _ as *mut c_void,
            &s1_vals as *const _ as *mut c_void,
            &vocab_size as *const _ as *mut c_void,
            &top_k as *const _ as *mut c_void,
        ];
        unsafe {
            self.topk_logits_stage1_f32.launch(
                (TOPK_STAGE1_BLOCKS as u32, nt, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args1,
            )?;
        }
        let s1_ids_c = s1_ids as *const i32;
        let s1_vals_c = s1_vals as *const f32;
        let mut args2: [*mut c_void; 6] = [
            &s1_ids_c as *const _ as *mut c_void,
            &s1_vals_c as *const _ as *mut c_void,
            &out_ids as *const _ as *mut c_void,
            &out_vals as *const _ as *mut c_void,
            &vocab_size as *const _ as *mut c_void,
            &top_k as *const _ as *mut c_void,
        ];
        unsafe {
            self.topk_logits_stage2_f32
                .launch((nt, 1, 1), (256, 1, 1), 0, stream, &mut args2)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_pack_d2h(
        &self,
        stream: &HipStream,
        d_miss: *const i32,
        top_idx: *const i32,
        top_wts: *const f32,
        cur: *const f32,
        out_u32: *mut u32,
        topk_len: i32,
        cur_len: i32,
    ) -> Result<(), HipError> {
        let total = (1 + 2 * topk_len + cur_len) as u32;
        let blocks = total.div_ceil(256);
        let mut args: [*mut c_void; 7] = [
            &d_miss as *const _ as *mut c_void,
            &top_idx as *const _ as *mut c_void,
            &top_wts as *const _ as *mut c_void,
            &cur as *const _ as *mut c_void,
            &out_u32 as *const _ as *mut c_void,
            &topk_len as *const _ as *mut c_void,
            &cur_len as *const _ as *mut c_void,
        ];
        unsafe {
            self.moe_pack_d2h_f32
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn moe_pack_meta_d2h(
        &self,
        stream: &HipStream,
        d_miss: *const i32,
        top_idx: *const i32,
        top_wts: *const f32,
        out_u32: *mut u32,
        topk_len: i32,
    ) -> Result<(), HipError> {
        let total = (1 + 2 * topk_len) as u32;
        let blocks = total.div_ceil(256);
        let mut args: [*mut c_void; 5] = [
            &d_miss as *const _ as *mut c_void,
            &top_idx as *const _ as *mut c_void,
            &top_wts as *const _ as *mut c_void,
            &out_u32 as *const _ as *mut c_void,
            &topk_len as *const _ as *mut c_void,
        ];
        unsafe {
            self.moe_pack_meta_d2h_i32
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_topk_buckets_pack(
        &self,
        stream: &HipStream,
        logits: *const f32,
        exp_to_slot: *const i32,
        top_idx: *mut i32,
        top_wts: *mut f32,
        active_slots: *mut i32,
        bucket_offsets: *mut i32,
        bucket_assigns: *mut i32,
        d_n_active: *mut i32,
        d_miss_count: *mut i32,
        out_u32: *mut u32,
        n_experts: i32,
        top_k: i32,
        nt: i32,
    ) -> Result<(), HipError> {
        let mut args: [*mut c_void; 13] = [
            &logits as *const _ as *mut c_void,
            &exp_to_slot as *const _ as *mut c_void,
            &top_idx as *const _ as *mut c_void,
            &top_wts as *const _ as *mut c_void,
            &active_slots as *const _ as *mut c_void,
            &bucket_offsets as *const _ as *mut c_void,
            &bucket_assigns as *const _ as *mut c_void,
            &d_n_active as *const _ as *mut c_void,
            &d_miss_count as *const _ as *mut c_void,
            &out_u32 as *const _ as *mut c_void,
            &n_experts as *const _ as *mut c_void,
            &top_k as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        unsafe {
            self.moe_topk_buckets_pack_f32
                .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn scatter_add_rows(
        &self,
        stream: &HipStream,
        dst: *mut f32,
        src_rows: *const f32,
        tok_ids: *const i32,
        n_embd: i32,
        n_rows_compact: i32,
    ) -> Result<(), HipError> {
        if n_rows_compact <= 0 || n_embd <= 0 {
            return Ok(());
        }
        let blocks_x = (n_embd as u32).div_ceil(256);
        let mut args: [*mut c_void; 5] = [
            &dst as *const _ as *mut c_void,
            &src_rows as *const _ as *mut c_void,
            &tok_ids as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &n_rows_compact as *const _ as *mut c_void,
        ];
        unsafe {
            self.scatter_add_rows_f32
                .launch((blocks_x, n_rows_compact as u32, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn rmsnorm_noweight(
        &self,
        stream: &HipStream,
        x: *const f32,
        out: *mut f32,
        n_tokens: i32,
        dim: i32,
        eps: f32,
    ) -> Result<(), HipError> {
        if n_tokens <= 0 || dim <= 0 {
            return Ok(());
        }
        let mut args: [*mut c_void; 4] = [
            &x as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
            &dim as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
        ];
        unsafe {
            self.rmsnorm_noweight_f32
                .launch((n_tokens as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mhc_sinkhorn_pre(
        &self,
        stream: &HipStream,
        x_hc: *const f32,
        mixes: *const f32,
        hc_scale: *const f32,
        hc_base: *const f32,
        cur_out: *mut f32,
        post_out: *mut f32,
        comb_out: *mut f32,
        n_embd: i32,
        hc_eps: f32,
        sinkhorn_iters: i32,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 || n_embd <= 0 {
            return Ok(());
        }
        let blocks_x = (n_embd as u32).div_ceil(256);
        let mut args: [*mut c_void; 11] = [
            &x_hc as *const _ as *mut c_void,
            &mixes as *const _ as *mut c_void,
            &hc_scale as *const _ as *mut c_void,
            &hc_base as *const _ as *mut c_void,
            &cur_out as *const _ as *mut c_void,
            &post_out as *const _ as *mut c_void,
            &comb_out as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &hc_eps as *const _ as *mut c_void,
            &sinkhorn_iters as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        unsafe {
            self.mhc_sinkhorn_pre_f32
                .launch((blocks_x, nt as u32, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mhc_post_combine(
        &self,
        stream: &HipStream,
        cur: *const f32,
        residual: *const f32,
        post: *const f32,
        comb: *const f32,
        out_hc: *mut f32,
        n_embd: i32,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 || n_embd <= 0 {
            return Ok(());
        }
        let blocks_x = (n_embd as u32).div_ceil(256);
        let mut args: [*mut c_void; 7] = [
            &cur as *const _ as *mut c_void,
            &residual as *const _ as *mut c_void,
            &post as *const _ as *mut c_void,
            &comb as *const _ as *mut c_void,
            &out_hc as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        unsafe {
            self.mhc_post_combine_f32
                .launch((blocks_x, nt as u32, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mhc_post_combine_rmsnorm_noweight(
        &self,
        stream: &HipStream,
        cur: *const f32,
        residual: *const f32,
        post: *const f32,
        comb: *const f32,
        out_hc: *mut f32,
        out_norm: *mut f32,
        n_embd: i32,
        eps: f32,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 || n_embd <= 0 {
            return Ok(());
        }
        let mut args: [*mut c_void; 9] = [
            &cur as *const _ as *mut c_void,
            &residual as *const _ as *mut c_void,
            &post as *const _ as *mut c_void,
            &comb as *const _ as *mut c_void,
            &out_hc as *const _ as *mut c_void,
            &out_norm as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        unsafe {
            self.mhc_post_combine_rmsnorm_noweight_f32
                .launch((nt as u32, 1, 1), (512, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn mailbox_ping_pong(
        &self,
        stream: &HipStream,
        host_mail: *mut u32,
        req_val: u32,
        ack_val: u32,
        max_iters: u32,
        out_iters: *mut u32,
    ) -> Result<(), HipError> {
        let mut args: [*mut c_void; 5] = [
            &host_mail as *const _ as *mut c_void,
            &req_val as *const _ as *mut c_void,
            &ack_val as *const _ as *mut c_void,
            &max_iters as *const _ as *mut c_void,
            &out_iters as *const _ as *mut c_void,
        ];
        unsafe {
            self.mailbox_ping_pong_u32
                .launch((1, 1, 1), (32, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn mhc_mean_4(
        &self,
        stream: &HipStream,
        x_hc: *const f32,
        out: *mut f32,
        n_embd: i32,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 || n_embd <= 0 {
            return Ok(());
        }
        let blocks_x = (n_embd as u32).div_ceil(256);
        let mut args: [*mut c_void; 4] = [
            &x_hc as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        unsafe {
            self.mhc_mean_4_f32
                .launch((blocks_x, nt as u32, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kda_gate_beta(
        &self,
        stream: &HipStream,
        raw_f: *const f32,
        dt_bias: *const f32,
        ssm_a: *const f32,
        raw_beta: *const f32,
        g1_out: *mut f32,
        beta_out: *mut f32,
        n_head: i32,
        head_dim: i32,
        gate_lower_bound: f32,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 || n_head <= 0 || head_dim <= 0 {
            return Ok(());
        }
        let blocks_x = ((n_head * head_dim) as u32).div_ceil(256);
        let mut args: [*mut c_void; 10] = [
            &raw_f as *const _ as *mut c_void,
            &dt_bias as *const _ as *mut c_void,
            &ssm_a as *const _ as *mut c_void,
            &raw_beta as *const _ as *mut c_void,
            &g1_out as *const _ as *mut c_void,
            &beta_out as *const _ as *mut c_void,
            &n_head as *const _ as *mut c_void,
            &head_dim as *const _ as *mut c_void,
            &gate_lower_bound as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        unsafe {
            self.kda_gate_beta_f32
                .launch((blocks_x, nt as u32, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kda_step_decode_with_snap(
        &self,
        stream: &HipStream,
        q_conv: *const f32,
        k_conv: *const f32,
        v_conv: *const f32,
        g1: *const f32,
        beta: *const f32,
        state_bf16: *mut u16,
        out: *mut f32,
        n_head: i32,
        n_tokens: i32,
        eps_norm: f32,
        snap_bf16: *mut u16,
        snap_slot_stride_u16: usize,
        snap_kda_off_u16: usize,
    ) -> Result<(), HipError> {
        if n_tokens <= 0 || n_head <= 0 {
            return Ok(());
        }
        let mut args: [*mut c_void; 13] = [
            &q_conv as *const _ as *mut c_void,
            &k_conv as *const _ as *mut c_void,
            &v_conv as *const _ as *mut c_void,
            &g1 as *const _ as *mut c_void,
            &beta as *const _ as *mut c_void,
            &state_bf16 as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
            &n_head as *const _ as *mut c_void,
            &n_tokens as *const _ as *mut c_void,
            &eps_norm as *const _ as *mut c_void,
            &snap_bf16 as *const _ as *mut c_void,
            &snap_slot_stride_u16 as *const _ as *mut c_void,
            &snap_kda_off_u16 as *const _ as *mut c_void,
        ];
        unsafe {
            self.kda_step_decode_bf16
                .launch((n_head as u32, 32, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kda_step_prefill(
        &self,
        stream: &HipStream,
        q_conv: *const f32,
        k_conv: *const f32,
        v_conv: *const f32,
        g1: *const f32,
        beta: *const f32,
        state_bf16: *mut u16,
        out: *mut f32,
        n_head: i32,
        n_tokens: i32,
        eps_norm: f32,
    ) -> Result<(), HipError> {
        if n_tokens <= 0 || n_head <= 0 {
            return Ok(());
        }
        let mut args: [*mut c_void; 10] = [
            &q_conv as *const _ as *mut c_void,
            &k_conv as *const _ as *mut c_void,
            &v_conv as *const _ as *mut c_void,
            &g1 as *const _ as *mut c_void,
            &beta as *const _ as *mut c_void,
            &state_bf16 as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
            &n_head as *const _ as *mut c_void,
            &n_tokens as *const _ as *mut c_void,
            &eps_norm as *const _ as *mut c_void,
        ];
        unsafe {
            self.kda_step_prefill_bf16
                .launch((n_head as u32, 4, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kda_step(
        &self,
        stream: &HipStream,
        q_conv: *const f32,
        k_conv: *const f32,
        v_conv: *const f32,
        g1: *const f32,
        beta: *const f32,
        state_bf16: *mut u16,
        out: *mut f32,
        n_head: i32,
        n_tokens: i32,
        eps_norm: f32,
    ) -> Result<(), HipError> {
        if n_tokens <= 16 {
            self.kda_step_decode_with_snap(
                stream,
                q_conv,
                k_conv,
                v_conv,
                g1,
                beta,
                state_bf16,
                out,
                n_head,
                n_tokens,
                eps_norm,
                std::ptr::null_mut(),
                0,
                0,
            )
        } else {
            self.kda_step_prefill(
                stream, q_conv, k_conv, v_conv, g1, beta, state_bf16, out, n_head, n_tokens,
                eps_norm,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_topk_sigmoid_bias(
        &self,
        stream: &HipStream,
        logits: *const f32,
        bias: *const f32,
        top_idx: *mut i32,
        top_wts: *mut f32,
        nt: i32,
        n_experts: i32,
        top_k: i32,
        norm_weights: bool,
        routed_scale: f32,
    ) -> Result<(), HipError> {
        if nt <= 0 {
            return Ok(());
        }
        assert!(
            (1..=512).contains(&n_experts) && (1..=16).contains(&top_k) && top_k <= n_experts,
            "moe_topk_sigmoid_bias expects 1 <= top_k <= 16 and 1 <= n_experts <= 512, got k={top_k}, e={n_experts}"
        );
        let norm_i: i32 = if norm_weights { 1 } else { 0 };
        let mut args: [*mut c_void; 8] = [
            &logits as *const _ as *mut c_void,
            &bias as *const _ as *mut c_void,
            &top_idx as *const _ as *mut c_void,
            &top_wts as *const _ as *mut c_void,
            &n_experts as *const _ as *mut c_void,
            &top_k as *const _ as *mut c_void,
            &norm_i as *const _ as *mut c_void,
            &routed_scale as *const _ as *mut c_void,
        ];
        unsafe {
            self.moe_topk_sigmoid_bias_f32
                .launch((nt as u32, 1, 1), (32, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn batched_head_gemm_quant(
        &self,
        stream: &HipStream,
        w: *const u8,
        x: *const f32,
        y: *mut f32,
        nt: i32,
        n_head: i32,
        out_dim: i32,
        in_dim: i32,
        head_stride_bytes: usize,
        row_bytes: usize,
        qt: QuantType,
    ) -> Result<(), HipError> {
        if nt <= 0 || n_head <= 0 || out_dim <= 0 {
            return Ok(());
        }
        let q_code = qt as i32;
        if nt > 32 && (in_dim & 31) == 0 {
            let mut args: [*mut c_void; 10] = [
                &w as *const _ as *mut c_void,
                &x as *const _ as *mut c_void,
                &y as *const _ as *mut c_void,
                &n_head as *const _ as *mut c_void,
                &out_dim as *const _ as *mut c_void,
                &in_dim as *const _ as *mut c_void,
                &head_stride_bytes as *const _ as *mut c_void,
                &row_bytes as *const _ as *mut c_void,
                &q_code as *const _ as *mut c_void,
                &nt as *const _ as *mut c_void,
            ];
            let gx = (out_dim as u32).div_ceil(32);
            let gy = (nt as u32).div_ceil(32);
            return unsafe {
                self.batched_head_gemm_wmma_32x32.launch(
                    (gx, gy, n_head as u32),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut args,
                )
            };
        }
        if qt == QuantType::Q8_0 && (1..=32).contains(&nt) && (in_dim & 7) == 0 {
            let blocks_x = (out_dim as u32).div_ceil(8);
            let nt_u = nt as usize;
            let mut t0 = 0usize;
            while t0 < nt_u {
                let chunk = (nt_u - t0).min(12);
                let chunk_i = chunk as i32;
                let x_c = unsafe { x.add(t0 * (n_head as usize) * (in_dim as usize)) };
                let y_c = unsafe { y.add(t0 * (n_head as usize) * (out_dim as usize)) };
                let func = match chunk {
                    1 => &self.batched_head_gemm_q8_0_mt1_f32,
                    2 => &self.batched_head_gemm_q8_0_mt2_f32,
                    3 | 4 => &self.batched_head_gemm_q8_0_mt4_f32,
                    5 => &self.batched_head_gemm_q8_0_mt5_f32,
                    6..=8 => &self.batched_head_gemm_q8_0_mt8_f32,
                    _ => &self.batched_head_gemm_q8_0_mt12_f32,
                };
                let mut args: [*mut c_void; 9] = [
                    &w as *const _ as *mut c_void,
                    &x_c as *const _ as *mut c_void,
                    &y_c as *const _ as *mut c_void,
                    &n_head as *const _ as *mut c_void,
                    &out_dim as *const _ as *mut c_void,
                    &in_dim as *const _ as *mut c_void,
                    &head_stride_bytes as *const _ as *mut c_void,
                    &row_bytes as *const _ as *mut c_void,
                    &chunk_i as *const _ as *mut c_void,
                ];
                unsafe {
                    func.launch(
                        (blocks_x, n_head as u32, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        &mut args,
                    )?;
                }
                t0 += chunk;
            }
            return Ok(());
        }
        if (2..=32).contains(&nt) && (in_dim & 7) == 0 {
            let blocks_x = (out_dim as u32).div_ceil(4);
            let nt_u = nt as usize;
            let mut t0 = 0usize;
            while t0 < nt_u {
                let chunk = (nt_u - t0).min(16);
                let chunk_i = chunk as i32;
                let x_c = unsafe { x.add(t0 * (n_head as usize) * (in_dim as usize)) };
                let y_c = unsafe { y.add(t0 * (n_head as usize) * (out_dim as usize)) };
                if chunk == 1 {
                    let mut args: [*mut c_void; 9] = [
                        &w as *const _ as *mut c_void,
                        &x_c as *const _ as *mut c_void,
                        &y_c as *const _ as *mut c_void,
                        &n_head as *const _ as *mut c_void,
                        &out_dim as *const _ as *mut c_void,
                        &in_dim as *const _ as *mut c_void,
                        &head_stride_bytes as *const _ as *mut c_void,
                        &row_bytes as *const _ as *mut c_void,
                        &q_code as *const _ as *mut c_void,
                    ];
                    unsafe {
                        self.batched_head_gemm_quant_f32.launch(
                            (blocks_x, n_head as u32, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            &mut args,
                        )?;
                    }
                } else {
                    let func = if chunk <= 5 {
                        &self.batched_head_gemm_quant_mt5_f32
                    } else if chunk <= 8 {
                        &self.batched_head_gemm_quant_mt8_f32
                    } else {
                        &self.batched_head_gemm_quant_mt16_f32
                    };
                    let mut args: [*mut c_void; 10] = [
                        &w as *const _ as *mut c_void,
                        &x_c as *const _ as *mut c_void,
                        &y_c as *const _ as *mut c_void,
                        &n_head as *const _ as *mut c_void,
                        &out_dim as *const _ as *mut c_void,
                        &in_dim as *const _ as *mut c_void,
                        &head_stride_bytes as *const _ as *mut c_void,
                        &row_bytes as *const _ as *mut c_void,
                        &q_code as *const _ as *mut c_void,
                        &chunk_i as *const _ as *mut c_void,
                    ];
                    unsafe {
                        func.launch(
                            (blocks_x, n_head as u32, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            &mut args,
                        )?;
                    }
                }
                t0 += chunk;
            }
            return Ok(());
        }
        let blocks_x = (out_dim as u32).div_ceil(4);
        let mut args: [*mut c_void; 9] = [
            &w as *const _ as *mut c_void,
            &x as *const _ as *mut c_void,
            &y as *const _ as *mut c_void,
            &n_head as *const _ as *mut c_void,
            &out_dim as *const _ as *mut c_void,
            &in_dim as *const _ as *mut c_void,
            &head_stride_bytes as *const _ as *mut c_void,
            &row_bytes as *const _ as *mut c_void,
            &q_code as *const _ as *mut c_void,
        ];
        unsafe {
            self.batched_head_gemm_quant_f32.launch(
                (blocks_x, n_head as u32, nt as u32),
                (128, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mla_kv_fp8_append(
        &self,
        stream: &HipStream,
        kv_src: *const f32,
        c_pages: *mut u8,
        c_scales: *mut f32,
        page_ids: *const i32,
        page_offs: *const i32,
        kv_lora_rank: i32,
        page_size: i32,
        n_tokens: i32,
    ) -> Result<(), HipError> {
        if n_tokens <= 0 {
            return Ok(());
        }
        let mut args: [*mut c_void; 8] = [
            &kv_src as *const _ as *mut c_void,
            &c_pages as *const _ as *mut c_void,
            &c_scales as *const _ as *mut c_void,
            &page_ids as *const _ as *mut c_void,
            &page_offs as *const _ as *mut c_void,
            &kv_lora_rank as *const _ as *mut c_void,
            &page_size as *const _ as *mut c_void,
            &n_tokens as *const _ as *mut c_void,
        ];
        unsafe {
            self.mla_kv_fp8_append_f32
                .launch((n_tokens as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn layernorm(
        &self,
        stream: &HipStream,
        x: *const f32,
        w: *const f32,
        b: *const f32,
        out: *mut f32,
        dim: i32,
        nt: i32,
        eps: f32,
    ) -> Result<(), HipError> {
        if nt <= 0 || dim <= 0 {
            return Ok(());
        }
        let mut args: [*mut c_void; 7] = [
            &x as *const _ as *mut c_void,
            &w as *const _ as *mut c_void,
            &b as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
            &dim as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
        ];
        unsafe {
            self.layernorm_f32
                .launch((nt as u32, 1, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kpool_compress_append_with_snap(
        &self,
        stream: &HipStream,
        ik: *const f32,
        ig: *const f32,
        ape: *const f32,
        page_ids: *const i32,
        start_pos: i32,
        nt: i32,
        dim: i32,
        page_size: i32,
        tail_ik: *mut f32,
        tail_ig: *mut f32,
        kpool_pages: *mut u16,
        snap_tail_ik: *mut f32,
        snap_tail_ig: *mut f32,
        snap_stride_floats: usize,
        snap_off_floats: usize,
    ) -> Result<(), HipError> {
        if nt <= 0 || dim <= 0 {
            return Ok(());
        }
        assert!(dim <= 1024, "kpool_compress_append expects dim <= 1024, got {dim}");
        let mut args: [*mut c_void; 15] = [
            &ik as *const _ as *mut c_void,
            &ig as *const _ as *mut c_void,
            &ape as *const _ as *mut c_void,
            &page_ids as *const _ as *mut c_void,
            &start_pos as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
            &dim as *const _ as *mut c_void,
            &page_size as *const _ as *mut c_void,
            &tail_ik as *const _ as *mut c_void,
            &tail_ig as *const _ as *mut c_void,
            &kpool_pages as *const _ as *mut c_void,
            &snap_tail_ik as *const _ as *mut c_void,
            &snap_tail_ig as *const _ as *mut c_void,
            &snap_stride_floats as *const _ as *mut c_void,
            &snap_off_floats as *const _ as *mut c_void,
        ];
        unsafe {
            self.kpool_compress_append_bf16
                .launch((1, 1, 1), (dim as u32, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kpool_compress_append(
        &self,
        stream: &HipStream,
        ik: *const f32,
        ig: *const f32,
        ape: *const f32,
        page_ids: *const i32,
        start_pos: i32,
        nt: i32,
        dim: i32,
        page_size: i32,
        tail_ik: *mut f32,
        tail_ig: *mut f32,
        kpool_pages: *mut u16,
    ) -> Result<(), HipError> {
        self.kpool_compress_append_with_snap(
            stream,
            ik,
            ig,
            ape,
            page_ids,
            start_pos,
            nt,
            dim,
            page_size,
            tail_ik,
            tail_ig,
            kpool_pages,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            0,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kpool_lightning_score(
        &self,
        stream: &HipStream,
        iq: *const f32,
        weights: *const f32,
        kpool_pages: *const u16,
        block_table: *const i32,
        scores_out: *mut f32,
        score_stride: i32,
        n_indexer_head: i32,
        pools_per_page: i32,
        start_pos: i32,
        w_scale: f32,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 {
            return Ok(());
        }
        let max_vis_pools = (start_pos + nt) >> 2;
        if max_vis_pools <= 0 {
            return Ok(());
        }
        assert!(
            max_vis_pools <= score_stride,
            "kpool_lightning_score score_stride ({score_stride}) < max_vis_pools ({max_vis_pools})"
        );
        let blocks_x = (max_vis_pools as u32).div_ceil(4).max(1);
        let mut args: [*mut c_void; 11] = [
            &iq as *const _ as *mut c_void,
            &weights as *const _ as *mut c_void,
            &kpool_pages as *const _ as *mut c_void,
            &block_table as *const _ as *mut c_void,
            &scores_out as *const _ as *mut c_void,
            &score_stride as *const _ as *mut c_void,
            &n_indexer_head as *const _ as *mut c_void,
            &pools_per_page as *const _ as *mut c_void,
            &start_pos as *const _ as *mut c_void,
            &w_scale as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        unsafe {
            self.kpool_lightning_score_f32
                .launch((blocks_x, nt as u32, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kpool_topk_expand(
        &self,
        stream: &HipStream,
        scores: *const f32,
        score_stride: i32,
        sel_indices: *mut i32,
        sel_counts: *mut i32,
        max_sel: i32,
        top_k_pools: i32,
        start_pos: i32,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 {
            return Ok(());
        }
        let mut args: [*mut c_void; 8] = [
            &scores as *const _ as *mut c_void,
            &score_stride as *const _ as *mut c_void,
            &sel_indices as *const _ as *mut c_void,
            &sel_counts as *const _ as *mut c_void,
            &max_sel as *const _ as *mut c_void,
            &top_k_pools as *const _ as *mut c_void,
            &start_pos as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        unsafe {
            self.kpool_topk_expand_i32
                .launch((nt as u32, 1, 1), (1024, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kpool_lightning_select(
        &self,
        stream: &HipStream,
        iq: *const f32,
        weights: *const f32,
        kpool_pages: *const u16,
        block_table: *const i32,
        scores_scratch: *mut f32,
        score_stride: i32,
        sel_indices: *mut i32,
        sel_counts: *mut i32,
        max_sel: i32,
        n_indexer_head: i32,
        pools_per_page: i32,
        top_k_pools: i32,
        start_pos: i32,
        w_scale: f32,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 {
            return Ok(());
        }
        let max_vis_pools = (start_pos + nt) >> 2;
        if max_vis_pools > top_k_pools {
            self.kpool_lightning_score(
                stream,
                iq,
                weights,
                kpool_pages,
                block_table,
                scores_scratch,
                score_stride,
                n_indexer_head,
                pools_per_page,
                start_pos,
                w_scale,
                nt,
            )?;
        }
        self.kpool_topk_expand(
            stream,
            scores_scratch,
            score_stride,
            sel_indices,
            sel_counts,
            max_sel,
            top_k_pools,
            start_pos,
            nt,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mla_nope_flash_decode_with_splits(
        &self,
        stream: &HipStream,
        q_absorbed: *const f32,
        c_pages: *const u8,
        c_scales: *const f32,
        block_table: *const i32,
        sel_indices: *const i32,
        sel_counts: *const i32,
        max_sel: i32,
        seq_len: i32,
        page_size: i32,
        n_head: i32,
        kq_scale: f32,
        start_pos: i32,
        nt: i32,
        out: *mut f32,
        requested_splits: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 || n_head <= 0 {
            return Ok(());
        }
        let causal_max = seq_len.min(start_pos + nt).max(1);
        let max_items = if !sel_indices.is_null() && !sel_counts.is_null() && max_sel > 0 {
            causal_max.min(max_sel)
        } else {
            causal_max
        };
        let num_splits = if n_head <= MLA_FLASH_DECODE_MAX_HEADS as i32
            && nt <= MLA_FLASH_DECODE_MAX_SPLIT_TOK_PRODUCT as i32
        {
            let max_splits = (MLA_FLASH_DECODE_MAX_SPLIT_TOK_PRODUCT as i32 / nt).clamp(1, 32);
            if requested_splits > 0 {
                requested_splits.clamp(1, max_splits)
            } else if max_items <= 128 {
                1
            } else {
                ((max_items + 127) / 128).min(max_splits)
            }
        } else {
            1
        };
        let items_per_split = ((max_items + num_splits - 1) / num_splits).max(16);
        let (partial_acc, partial_ml) = if num_splits > 1 {
            let ws = self.ensure_mla_ws()?;
            (
                ws.partial_acc.as_ptr() as *mut f32,
                ws.partial_ml.as_ptr() as *mut f32,
            )
        } else {
            (std::ptr::null_mut(), std::ptr::null_mut())
        };

        let blocks_z = (n_head as u32).div_ceil(8);
        let mut args: [*mut c_void; 18] = [
            &q_absorbed as *const _ as *mut c_void,
            &c_pages as *const _ as *mut c_void,
            &c_scales as *const _ as *mut c_void,
            &block_table as *const _ as *mut c_void,
            &sel_indices as *const _ as *mut c_void,
            &sel_counts as *const _ as *mut c_void,
            &max_sel as *const _ as *mut c_void,
            &seq_len as *const _ as *mut c_void,
            &page_size as *const _ as *mut c_void,
            &n_head as *const _ as *mut c_void,
            &kq_scale as *const _ as *mut c_void,
            &start_pos as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
            &items_per_split as *const _ as *mut c_void,
            &num_splits as *const _ as *mut c_void,
            &partial_acc as *const _ as *mut c_void,
            &partial_ml as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
        ];
        unsafe {
            self.mla_nope_flash_decode_fp8_gfx12.launch(
                (num_splits as u32, nt as u32, blocks_z),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )?;
        }
        if num_splits > 1 {
            let p_acc_ro = partial_acc as *const f32;
            let p_ml_ro = partial_ml as *const f32;
            let mut rargs: [*mut c_void; 6] = [
                &p_acc_ro as *const _ as *mut c_void,
                &p_ml_ro as *const _ as *mut c_void,
                &n_head as *const _ as *mut c_void,
                &nt as *const _ as *mut c_void,
                &num_splits as *const _ as *mut c_void,
                &out as *const _ as *mut c_void,
            ];
            unsafe {
                self.mla_flash_decode_reduce_f32.launch(
                    (n_head as u32, nt as u32, 1),
                    (32, 1, 1),
                    0,
                    stream,
                    &mut rargs,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mla_nope_flash_decode(
        &self,
        stream: &HipStream,
        q_absorbed: *const f32,
        c_pages: *const u8,
        c_scales: *const f32,
        block_table: *const i32,
        sel_indices: *const i32,
        sel_counts: *const i32,
        max_sel: i32,
        seq_len: i32,
        page_size: i32,
        n_head: i32,
        kq_scale: f32,
        start_pos: i32,
        nt: i32,
        out: *mut f32,
    ) -> Result<(), HipError> {
        self.mla_nope_flash_decode_with_splits(
            stream,
            q_absorbed,
            c_pages,
            c_scales,
            block_table,
            sel_indices,
            sel_counts,
            max_sel,
            seq_len,
            page_size,
            n_head,
            kq_scale,
            start_pos,
            nt,
            out,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mla_q_split_rope_interleave(
        &self,
        stream: &HipStream,
        q_raw: *const f32,
        q_nope: *mut f32,
        q_pe_out: *mut f32,
        n_head: i32,
        d_nope: i32,
        rope_dim: i32,
        start_pos: i32,
        freq_base: f32,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 || n_head <= 0 {
            return Ok(());
        }
        let mut args: [*mut c_void; 9] = [
            &q_raw as *const _ as *mut c_void,
            &q_nope as *const _ as *mut c_void,
            &q_pe_out as *const _ as *mut c_void,
            &n_head as *const _ as *mut c_void,
            &d_nope as *const _ as *mut c_void,
            &rope_dim as *const _ as *mut c_void,
            &start_pos as *const _ as *mut c_void,
            &freq_base as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        unsafe {
            self.mla_q_split_rope_interleave_f32.launch(
                (n_head as u32, nt as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mla_split_kv_rope_append(
        &self,
        stream: &HipStream,
        kv_mqa: *const f32,
        kv_cmpr_out: *mut f32,
        k_pe_pages: *mut u16,
        page_ids: *const i32,
        page_offs: *const i32,
        kv_lora_rank: i32,
        rope_dim: i32,
        page_size: i32,
        start_pos: i32,
        freq_base: f32,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 {
            return Ok(());
        }
        let mut args: [*mut c_void; 11] = [
            &kv_mqa as *const _ as *mut c_void,
            &kv_cmpr_out as *const _ as *mut c_void,
            &k_pe_pages as *const _ as *mut c_void,
            &page_ids as *const _ as *mut c_void,
            &page_offs as *const _ as *mut c_void,
            &kv_lora_rank as *const _ as *mut c_void,
            &rope_dim as *const _ as *mut c_void,
            &page_size as *const _ as *mut c_void,
            &start_pos as *const _ as *mut c_void,
            &freq_base as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        unsafe {
            self.mla_split_kv_rope_append_bf16
                .launch((nt as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_idx_rope_append(
        &self,
        stream: &HipStream,
        iq: *mut f32,
        ik: *const f32,
        idx_k_pages: *mut u16,
        page_ids: *const i32,
        page_offs: *const i32,
        n_idx_head: i32,
        idx_dim: i32,
        rope_dim: i32,
        page_size: i32,
        start_pos: i32,
        freq_base: f32,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 {
            return Ok(());
        }
        let mut args: [*mut c_void; 12] = [
            &iq as *const _ as *mut c_void,
            &ik as *const _ as *mut c_void,
            &idx_k_pages as *const _ as *mut c_void,
            &page_ids as *const _ as *mut c_void,
            &page_offs as *const _ as *mut c_void,
            &n_idx_head as *const _ as *mut c_void,
            &idx_dim as *const _ as *mut c_void,
            &rope_dim as *const _ as *mut c_void,
            &page_size as *const _ as *mut c_void,
            &start_pos as *const _ as *mut c_void,
            &freq_base as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        unsafe {
            self.dsa_idx_rope_append_bf16
                .launch((nt as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsa_lightning_select(
        &self,
        stream: &HipStream,
        iq: *const f32,
        weights: *const f32,
        idx_k_pages: *const u16,
        block_table: *const i32,
        scores_scratch: *mut f32,
        score_stride: i32,
        sel_indices: *mut i32,
        sel_counts: *mut i32,
        max_sel: i32,
        n_indexer_head: i32,
        page_size: i32,
        top_k: i32,
        start_pos: i32,
        w_scale: f32,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 {
            return Ok(());
        }
        let max_vis = start_pos + nt;
        let k_lim = top_k.min(max_sel);
        if max_vis > k_lim {
            assert!(
                max_vis <= score_stride,
                "dsa_lightning_select score_stride ({score_stride}) < max_vis ({max_vis})"
            );
            let blocks_x = (max_vis as u32).div_ceil(4).max(1);
            let mut sargs: [*mut c_void; 11] = [
                &iq as *const _ as *mut c_void,
                &weights as *const _ as *mut c_void,
                &idx_k_pages as *const _ as *mut c_void,
                &block_table as *const _ as *mut c_void,
                &scores_scratch as *const _ as *mut c_void,
                &score_stride as *const _ as *mut c_void,
                &n_indexer_head as *const _ as *mut c_void,
                &page_size as *const _ as *mut c_void,
                &start_pos as *const _ as *mut c_void,
                &w_scale as *const _ as *mut c_void,
                &nt as *const _ as *mut c_void,
            ];
            unsafe {
                self.dsa_lightning_score_f32
                    .launch((blocks_x, nt as u32, 1), (128, 1, 1), 0, stream, &mut sargs)?;
            }
        }
        let mut targs: [*mut c_void; 8] = [
            &scores_scratch as *const _ as *mut c_void,
            &score_stride as *const _ as *mut c_void,
            &sel_indices as *const _ as *mut c_void,
            &sel_counts as *const _ as *mut c_void,
            &max_sel as *const _ as *mut c_void,
            &top_k as *const _ as *mut c_void,
            &start_pos as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        unsafe {
            self.dsa_topk_select_i32
                .launch((nt as u32, 1, 1), (1024, 1, 1), 0, stream, &mut targs)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mla_rope_flash_decode(
        &self,
        stream: &HipStream,
        q_absorbed: *const f32,
        q_pe: *const f32,
        c_pages: *const u8,
        c_scales: *const f32,
        k_pe_pages: *const u16,
        block_table: *const i32,
        sel_indices: *const i32,
        sel_counts: *const i32,
        max_sel: i32,
        seq_len: i32,
        page_size: i32,
        n_head: i32,
        kq_scale: f32,
        start_pos: i32,
        nt: i32,
        out: *mut f32,
    ) -> Result<(), HipError> {
        if nt <= 0 || n_head <= 0 {
            return Ok(());
        }
        let causal_max = seq_len.min(start_pos + nt).max(1);
        let max_items = if !sel_indices.is_null() && !sel_counts.is_null() && max_sel > 0 {
            causal_max.min(max_sel)
        } else {
            causal_max
        };
        let num_splits = if n_head <= MLA_FLASH_DECODE_MAX_HEADS as i32
            && nt <= MLA_FLASH_DECODE_MAX_SPLIT_TOK_PRODUCT as i32
        {
            let max_splits = (MLA_FLASH_DECODE_MAX_SPLIT_TOK_PRODUCT as i32 / nt).clamp(1, 32);
            if max_items <= 128 {
                1
            } else {
                ((max_items + 127) / 128).min(max_splits)
            }
        } else {
            1
        };
        let items_per_split = ((max_items + num_splits - 1) / num_splits).max(16);
        let (partial_acc, partial_ml) = if num_splits > 1 {
            let ws = self.ensure_mla_ws()?;
            (
                ws.partial_acc.as_ptr() as *mut f32,
                ws.partial_ml.as_ptr() as *mut f32,
            )
        } else {
            (std::ptr::null_mut(), std::ptr::null_mut())
        };

        let blocks_z = (n_head as u32).div_ceil(8);
        let mut args: [*mut c_void; 20] = [
            &q_absorbed as *const _ as *mut c_void,
            &q_pe as *const _ as *mut c_void,
            &c_pages as *const _ as *mut c_void,
            &c_scales as *const _ as *mut c_void,
            &k_pe_pages as *const _ as *mut c_void,
            &block_table as *const _ as *mut c_void,
            &sel_indices as *const _ as *mut c_void,
            &sel_counts as *const _ as *mut c_void,
            &max_sel as *const _ as *mut c_void,
            &seq_len as *const _ as *mut c_void,
            &page_size as *const _ as *mut c_void,
            &n_head as *const _ as *mut c_void,
            &kq_scale as *const _ as *mut c_void,
            &start_pos as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
            &items_per_split as *const _ as *mut c_void,
            &num_splits as *const _ as *mut c_void,
            &partial_acc as *const _ as *mut c_void,
            &partial_ml as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
        ];
        unsafe {
            self.mla_rope_flash_decode_fp8_gfx12.launch(
                (num_splits as u32, nt as u32, blocks_z),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )?;
        }
        if num_splits > 1 {
            let p_acc_ro = partial_acc as *const f32;
            let p_ml_ro = partial_ml as *const f32;
            let mut rargs: [*mut c_void; 6] = [
                &p_acc_ro as *const _ as *mut c_void,
                &p_ml_ro as *const _ as *mut c_void,
                &n_head as *const _ as *mut c_void,
                &nt as *const _ as *mut c_void,
                &num_splits as *const _ as *mut c_void,
                &out as *const _ as *mut c_void,
            ];
            unsafe {
                self.mla_flash_decode_reduce_f32.launch(
                    (n_head as u32, nt as u32, 1),
                    (32, 1, 1),
                    0,
                    stream,
                    &mut rargs,
                )?;
            }
        }
        Ok(())
    }

    fn ensure_lora_ws(&self) -> Result<&DeviceBuffer<f32>, HipError> {
        if let Some(ws) = self.lora_u_ws.get() {
            return Ok(ws);
        }
        // 2048 tokens * max rank 256 = 524,288 f32 (2 MiB), allocated lazily only on LoRA adapter activation.
        let ws = DeviceBuffer::<f32>::alloc(2048 * 256)?;
        let _ = self.lora_u_ws.set(ws);
        Ok(self.lora_u_ws.get().unwrap())
    }

    /// Apply fused BF16 low-rank adapter overlay `y[0..nt, 0..out_dim] += scale * (x @ A^T) @ B^T`.
    #[allow(clippy::too_many_arguments)]
    pub fn lora_apply_bf16(
        &self,
        stream: &HipStream,
        x: *const f32,
        a_bf16: *const u8,
        b_bf16: *const u8,
        y_inout: *mut f32,
        in_dim: i32,
        out_dim: i32,
        rank: i32,
        nt: i32,
        scale: f32,
    ) -> Result<(), HipError> {
        if nt <= 0 || rank <= 0 || in_dim <= 0 || out_dim <= 0 || scale == 0.0 {
            return Ok(());
        }
        let u_ws = self.ensure_lora_ws()?;
        let max_batch_t = (u_ws.len() / (rank as usize)).max(1) as i32;
        let mut t0 = 0i32;
        while t0 < nt {
            let cur_nt = (nt - t0).min(max_batch_t);
            let x_ptr = unsafe { x.add((t0 as usize) * (in_dim as usize)) };
            let y_ptr = unsafe { y_inout.add((t0 as usize) * (out_dim as usize)) };
            let u_ptr = u_ws.as_ptr() as *mut f32;

            if cur_nt >= 16 && (rank % 32 == 0) && (in_dim % 32 == 0) {
                self.gemm_quant(
                    stream,
                    a_bf16,
                    x_ptr,
                    u_ptr,
                    rank,
                    in_dim,
                    airig_gguf::QuantType::BF16,
                    cur_nt as u32,
                )?;
            } else {
                let gx = ((rank + 7) / 8) as u32;
                let gy = cur_nt as u32;
                let mut args_dn: [*mut c_void; 6] = [
                    &x_ptr as *const _ as *mut c_void,
                    &a_bf16 as *const _ as *mut c_void,
                    &u_ptr as *const _ as *mut c_void,
                    &in_dim as *const _ as *mut c_void,
                    &rank as *const _ as *mut c_void,
                    &cur_nt as *const _ as *mut c_void,
                ];
                unsafe {
                    self.lora_down_bf16_f32
                        .launch((gx, gy, 1), (256, 1, 1), 0, stream, &mut args_dn)?;
                }
            }

            let ux = ((out_dim + 255) / 256) as u32;
            let uy = ((cur_nt + 7) / 8) as u32;
            let u_const = u_ptr as *const f32;
            let mut args_up: [*mut c_void; 7] = [
                &u_const as *const _ as *mut c_void,
                &b_bf16 as *const _ as *mut c_void,
                &y_ptr as *const _ as *mut c_void,
                &rank as *const _ as *mut c_void,
                &out_dim as *const _ as *mut c_void,
                &cur_nt as *const _ as *mut c_void,
                &scale as *const _ as *mut c_void,
            ];
            unsafe {
                self.lora_up_add_bf16_f32
                    .launch((ux, uy, 1), (256, 1, 1), 0, stream, &mut args_up)?;
            }

            t0 += cur_nt;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_update_kpool(
        &self,
        stream: &HipStream,
        k_raw: *const f32,
        k_norm_w: *const f32,
        tail_inout: *mut f32,
        page_ids: *const i32,
        kpool_pages: *mut u16,
        start_pos: i32,
        nt: i32,
        rope_dim: i32,
        freq_base: f32,
        eps: f32,
        snap_out: *mut f32,
        snap_slot_stride: i32,
        k_snaps: i32,
        num_pages: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 || start_pos < 0 {
            return Ok(());
        }
        let p_first = start_pos >> 2;
        let p_end = (start_pos + nt) >> 2;
        let n_new_pools = p_end - p_first;
        if n_new_pools > 0 {
            let tail_ro = tail_inout as *const f32;
            let mut pargs: [*mut c_void; 12] = [
                &k_raw as *const _ as *mut c_void,
                &k_norm_w as *const _ as *mut c_void,
                &tail_ro as *const _ as *mut c_void,
                &page_ids as *const _ as *mut c_void,
                &kpool_pages as *const _ as *mut c_void,
                &p_first as *const _ as *mut c_void,
                &n_new_pools as *const _ as *mut c_void,
                &start_pos as *const _ as *mut c_void,
                &rope_dim as *const _ as *mut c_void,
                &freq_base as *const _ as *mut c_void,
                &eps as *const _ as *mut c_void,
                &num_pages as *const _ as *mut c_void,
            ];
            unsafe {
                self.qsa_pool_paged_bf16.launch(
                    (n_new_pools as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut pargs,
                )?;
            }
        }
        let mut targs: [*mut c_void; 7] = [
            &k_raw as *const _ as *mut c_void,
            &tail_inout as *const _ as *mut c_void,
            &snap_out as *const _ as *mut c_void,
            &snap_slot_stride as *const _ as *mut c_void,
            &k_snaps as *const _ as *mut c_void,
            &start_pos as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        unsafe {
            self.qsa_save_tail_f32
                .launch((1, 1, 1), (128, 1, 1), 0, stream, &mut targs)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_prep_iq_rope(
        &self,
        stream: &HipStream,
        iq: *mut f32,
        q_norm_w: *const f32,
        pos_ids: *const i32,
        n_idx_h: i32,
        rope_dim: i32,
        freq_base: f32,
        eps: f32,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 || n_idx_h <= 0 {
            return Ok(());
        }
        let mut args: [*mut c_void; 8] = [
            &iq as *const _ as *mut c_void,
            &q_norm_w as *const _ as *mut c_void,
            &pos_ids as *const _ as *mut c_void,
            &n_idx_h as *const _ as *mut c_void,
            &rope_dim as *const _ as *mut c_void,
            &freq_base as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        unsafe {
            self.qsa_prep_iq_rope_f32.launch(
                (n_idx_h as u32, nt as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_select_topk(
        &self,
        stream: &HipStream,
        iq: *const f32,
        kpool_pages: *const u16,
        block_table: *const i32,
        scores_scratch: *mut f32,
        score_stride: i32,
        sel_indices: *mut i32,
        sel_counts: *mut i32,
        max_sel: i32,
        n_idx_h: i32,
        top_k_pools: i32,
        start_pos: i32,
        nt: i32,
        num_pages: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 {
            return Ok(());
        }
        let max_vis_pools = (start_pos + nt) >> 2;
        if max_vis_pools > top_k_pools {
            assert!(
                max_vis_pools <= score_stride,
                "qsa_select_topk score_stride ({score_stride}) < max_vis_pools ({max_vis_pools})"
            );
            let blocks_x = (max_vis_pools as u32).div_ceil(4).max(1);
            let mut sargs: [*mut c_void; 9] = [
                &iq as *const _ as *mut c_void,
                &kpool_pages as *const _ as *mut c_void,
                &block_table as *const _ as *mut c_void,
                &scores_scratch as *const _ as *mut c_void,
                &score_stride as *const _ as *mut c_void,
                &n_idx_h as *const _ as *mut c_void,
                &start_pos as *const _ as *mut c_void,
                &nt as *const _ as *mut c_void,
                &num_pages as *const _ as *mut c_void,
            ];
            unsafe {
                self.qsa_kpool_score_f32.launch(
                    (blocks_x, nt as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut sargs,
                )?;
            }
        }
        self.kpool_topk_expand(
            stream,
            scores_scratch,
            score_stride,
            sel_indices,
            sel_counts,
            max_sel,
            top_k_pools,
            start_pos,
            nt,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_gqa_sparse_fp8(
        &self,
        stream: &HipStream,
        q: *const f32,
        k_pages: *const u8,
        v_pages: *const u8,
        k_scales: *const f32,
        v_scales: *const f32,
        block_table: *const i32,
        sel_indices: *const i32,
        sel_counts: *const i32,
        max_sel: i32,
        seq_len: i32,
        n_head: i32,
        n_head_kv: i32,
        kq_scale: f32,
        n_tokens_q: u32,
        num_pages: i32,
        out: *mut f32,
    ) -> Result<(), HipError> {
        if n_tokens_q == 0 || n_head <= 0 || n_head_kv <= 0 || seq_len <= 0 || max_sel <= 0 {
            return Ok(());
        }
        let gqa = n_head / n_head_kv;
        assert!(
            n_head == n_head_kv * gqa
                && (1..=12).contains(&gqa)
                && n_head <= FLASH_DECODE_MAX_HEADS as i32,
            "attn_gqa_sparse_fp8 unsupported head config: n_head={n_head}, n_head_kv={n_head_kv}"
        );
        let max_items = (seq_len.min(max_sel).max(1)) as u32;
        let use_wmma = gqa <= 16 && !sparse_attn_wmma_disabled();

        // Prefill fast path (`n_tokens_q >= 32`): `n_head_kv * n_tokens_q` already saturates the GPU,
        // so launch 1 split directly into `out` with native RDNA4 FP16 WMMA and zero reduce pass.
        if use_wmma && n_tokens_q >= 32 {
            let nt_i = n_tokens_q as i32;
            let ips_i = max_items as i32;
            let ns_i = 1i32;
            let p_acc_null: *mut f32 = std::ptr::null_mut();
            let p_ml_null: *mut f32 = std::ptr::null_mut();
            let mut wmma_args: [*mut c_void; 20] = [
                &q as *const _ as *mut c_void,
                &k_pages as *const _ as *mut c_void,
                &v_pages as *const _ as *mut c_void,
                &k_scales as *const _ as *mut c_void,
                &v_scales as *const _ as *mut c_void,
                &block_table as *const _ as *mut c_void,
                &sel_indices as *const _ as *mut c_void,
                &sel_counts as *const _ as *mut c_void,
                &max_sel as *const _ as *mut c_void,
                &seq_len as *const _ as *mut c_void,
                &n_head as *const _ as *mut c_void,
                &n_head_kv as *const _ as *mut c_void,
                &kq_scale as *const _ as *mut c_void,
                &nt_i as *const _ as *mut c_void,
                &ips_i as *const _ as *mut c_void,
                &ns_i as *const _ as *mut c_void,
                &num_pages as *const _ as *mut c_void,
                &p_acc_null as *const _ as *mut c_void,
                &p_ml_null as *const _ as *mut c_void,
                &out as *const _ as *mut c_void,
            ];
            return unsafe {
                self.attn_gqa_sparse_wmma_split_fp8_gfx12.launch(
                    (1, (n_head_kv as u32) * n_tokens_q, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut wmma_args,
                )
            };
        }

        let p_acc = self.flash_decode_ws.partial_acc.as_ptr() as *mut f32;
        let p_ml = self.flash_decode_ws.partial_ml.as_ptr() as *mut f32;

        let mut t0 = 0u32;
        while t0 < n_tokens_q {
            let slice_nt = (n_tokens_q - t0).min(FLASH_DECODE_MAX_TOK_Q as u32);
            let q_slice = unsafe { q.add((t0 as usize) * (n_head as usize) * 256) };
            let sel_idx_slice = unsafe { sel_indices.add((t0 as usize) * (max_sel as usize)) };
            let sel_cnt_slice = unsafe { sel_counts.add(t0 as usize) };
            let out_slice = unsafe { out.add((t0 as usize) * (n_head as usize) * 256) };

            // Use a query-count-invariant split stride (`272` tokens/split -> `8` splits at `max_sel = 2051`,
            // `8 * 16 = 128 <= FLASH_DECODE_MAX_SPLIT_TOK_PRODUCT`) so `spec_k = 4` (`nt = 5`) and `spec_k = 0` (`nt = 1`)
            // execute the exact bit-for-bit identical online softmax reduction tree!
            let prod_cap = (FLASH_DECODE_MAX_SPLIT_TOK_PRODUCT as u32) / slice_nt.max(1);
            let min_ips = ((max_items.div_ceil(prod_cap.max(1)) + 15) & !15).max(16);
            let items_per_split = 272u32.max(min_ips);
            let num_splits = max_items.div_ceil(items_per_split).clamp(1, prod_cap.max(1));

            let slice_nt_i = slice_nt as i32;
            let ips_i = items_per_split as i32;
            let ns_i = num_splits as i32;
            let mut split_args: [*mut c_void; 20] = [
                &q_slice as *const _ as *mut c_void,
                &k_pages as *const _ as *mut c_void,
                &v_pages as *const _ as *mut c_void,
                &k_scales as *const _ as *mut c_void,
                &v_scales as *const _ as *mut c_void,
                &block_table as *const _ as *mut c_void,
                &sel_idx_slice as *const _ as *mut c_void,
                &sel_cnt_slice as *const _ as *mut c_void,
                &max_sel as *const _ as *mut c_void,
                &seq_len as *const _ as *mut c_void,
                &n_head as *const _ as *mut c_void,
                &n_head_kv as *const _ as *mut c_void,
                &kq_scale as *const _ as *mut c_void,
                &slice_nt_i as *const _ as *mut c_void,
                &ips_i as *const _ as *mut c_void,
                &ns_i as *const _ as *mut c_void,
                &num_pages as *const _ as *mut c_void,
                &p_acc as *const _ as *mut c_void,
                &p_ml as *const _ as *mut c_void,
                &out_slice as *const _ as *mut c_void,
            ];
            unsafe {
                self.attn_gqa_sparse_split_fp8_gfx12.launch(
                    (num_splits, (n_head_kv as u32) * slice_nt, 1),
                    ((gqa as u32) * 32, 1, 1),
                    0,
                    stream,
                    &mut split_args,
                )?;
            }
            if num_splits > 1 {
                let p_acc_c = p_acc as *const f32;
                let p_ml_c = p_ml as *const f32;
                let mut red_args: [*mut c_void; 6] = [
                    &p_acc_c as *const _ as *mut c_void,
                    &p_ml_c as *const _ as *mut c_void,
                    &n_head as *const _ as *mut c_void,
                    &slice_nt_i as *const _ as *mut c_void,
                    &ns_i as *const _ as *mut c_void,
                    &out_slice as *const _ as *mut c_void,
                ];
                unsafe {
                    self.attn_flash_decode_reduce_f32.launch(
                        (n_head as u32, slice_nt, 1),
                        (32, 1, 1),
                        0,
                        stream,
                        &mut red_args,
                    )?;
                }
            }
            t0 += slice_nt;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_token_penalties(
        &self,
        stream: &HipStream,
        logits: *mut f32,
        pen_ids: *const u32,
        pen_counts: *const u32,
        n_pen: i32,
        vocab_size: i32,
        nt: i32,
        rep_penalty: f32,
        pres_penalty: f32,
        freq_penalty: f32,
    ) -> Result<(), HipError> {
        if n_pen <= 0 || nt <= 0 || vocab_size <= 0 {
            return Ok(());
        }
        let blocks_x = (n_pen as u32).div_ceil(256);
        let mut args: [*mut c_void; 9] = [
            &logits as *const _ as *mut c_void,
            &pen_ids as *const _ as *mut c_void,
            &pen_counts as *const _ as *mut c_void,
            &n_pen as *const _ as *mut c_void,
            &vocab_size as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
            &rep_penalty as *const _ as *mut c_void,
            &pres_penalty as *const _ as *mut c_void,
            &freq_penalty as *const _ as *mut c_void,
        ];
        unsafe {
            self.apply_token_penalties_f32.launch(
                (blocks_x, nt as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_topk_sqrtsoftplus_bias(
        &self,
        stream: &HipStream,
        logits: *const f32,
        bias: *const f32,
        top_idx: *mut i32,
        top_wts: *mut f32,
        nt: i32,
        n_experts: i32,
        top_k: i32,
        norm_weights: bool,
        routed_scale: f32,
    ) -> Result<(), HipError> {
        if nt <= 0 {
            return Ok(());
        }
        assert!(
            (1..=512).contains(&n_experts) && (1..=16).contains(&top_k) && top_k <= n_experts,
            "moe_topk_sqrtsoftplus_bias expects 1 <= top_k <= 16 and 1 <= n_experts <= 512, got k={top_k}, e={n_experts}"
        );
        let norm_i: i32 = if norm_weights { 1 } else { 0 };
        let mut args: [*mut c_void; 8] = [
            &logits as *const _ as *mut c_void,
            &bias as *const _ as *mut c_void,
            &top_idx as *const _ as *mut c_void,
            &top_wts as *const _ as *mut c_void,
            &n_experts as *const _ as *mut c_void,
            &top_k as *const _ as *mut c_void,
            &norm_i as *const _ as *mut c_void,
            &routed_scale as *const _ as *mut c_void,
        ];
        unsafe {
            self.moe_topk_sqrtsoftplus_bias_f32
                .launch((nt as u32, 1, 1), (32, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_topk_sqrtsoftplus_buckets_pack(
        &self,
        stream: &HipStream,
        logits: *const f32,
        bias: *const f32,
        exp_to_slot: *const i32,
        top_idx: *mut i32,
        top_wts: *mut f32,
        active_slots: *mut i32,
        bucket_offsets: *mut i32,
        bucket_assigns: *mut i32,
        d_n_active: *mut i32,
        d_miss_count: *mut i32,
        out_u32: *mut u32,
        n_experts: i32,
        top_k: i32,
        norm_weights: bool,
        routed_scale: f32,
        nt: i32,
    ) -> Result<(), HipError> {
        self.moe_topk_sqrtsoftplus_buckets_pack_seq(
            stream,
            logits,
            bias,
            exp_to_slot,
            top_idx,
            top_wts,
            active_slots,
            bucket_offsets,
            bucket_assigns,
            d_n_active,
            d_miss_count,
            out_u32,
            std::ptr::null_mut(),
            0,
            n_experts,
            top_k,
            norm_weights,
            routed_scale,
            nt,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_topk_sqrtsoftplus_buckets_pack_seq(
        &self,
        stream: &HipStream,
        logits: *const f32,
        bias: *const f32,
        exp_to_slot: *const i32,
        top_idx: *mut i32,
        top_wts: *mut f32,
        active_slots: *mut i32,
        bucket_offsets: *mut i32,
        bucket_assigns: *mut i32,
        d_n_active: *mut i32,
        d_miss_count: *mut i32,
        out_u32: *mut u32,
        host_seq_out: *mut u32,
        seq_val: u32,
        n_experts: i32,
        top_k: i32,
        norm_weights: bool,
        routed_scale: f32,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 || n_experts <= 0 || top_k <= 0 {
            return Ok(());
        }
        let norm_i = i32::from(norm_weights);
        let mut args: [*mut c_void; 18] = [
            &logits as *const _ as *mut c_void,
            &bias as *const _ as *mut c_void,
            &exp_to_slot as *const _ as *mut c_void,
            &top_idx as *const _ as *mut c_void,
            &top_wts as *const _ as *mut c_void,
            &active_slots as *const _ as *mut c_void,
            &bucket_offsets as *const _ as *mut c_void,
            &bucket_assigns as *const _ as *mut c_void,
            &d_n_active as *const _ as *mut c_void,
            &d_miss_count as *const _ as *mut c_void,
            &out_u32 as *const _ as *mut c_void,
            &host_seq_out as *const _ as *mut c_void,
            &seq_val as *const _ as *mut c_void,
            &n_experts as *const _ as *mut c_void,
            &top_k as *const _ as *mut c_void,
            &norm_i as *const _ as *mut c_void,
            &routed_scale as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        unsafe {
            self.moe_topk_sqrtsoftplus_buckets_pack_f32
                .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_topk_sqrtsoftplus_psr_buckets_pack(
        &self,
        stream: &HipStream,
        logits: *const f32,
        bias: *const f32,
        exp_to_slot: *const i32,
        combined_e2s: *const i32,
        host_res_bits: *const u64,
        probe_top_idx: *const i32,
        probe_top_wts: *const f32,
        top_idx: *mut i32,
        top_wts: *mut f32,
        active_slots: *mut i32,
        bucket_offsets: *mut i32,
        bucket_assigns: *mut i32,
        d_n_active: *mut i32,
        d_miss_count: *mut i32,
        out_u32: *mut u32,
        n_experts: i32,
        top_k: i32,
        norm_weights: bool,
        routed_scale: f32,
        nt: i32,
        psr_lambda_host: f32,
        psr_lambda_vram: f32,
        psr_draft_slope: f32,
        psr_cold_min_p_ratio: f32,
        psr_cold_skip_w: f32,
        psr_nvme_budget: i32,
        psr_pci_budget: i32,
        psr_protect_top_j: i32,
        psr_protect_rows: i32,
    ) -> Result<(), HipError> {
        self.moe_topk_sqrtsoftplus_psr_buckets_pack_seq(
            stream,
            logits,
            bias,
            exp_to_slot,
            combined_e2s,
            host_res_bits,
            probe_top_idx,
            probe_top_wts,
            top_idx,
            top_wts,
            active_slots,
            bucket_offsets,
            bucket_assigns,
            d_n_active,
            d_miss_count,
            out_u32,
            std::ptr::null_mut(),
            0,
            n_experts,
            top_k,
            norm_weights,
            routed_scale,
            nt,
            psr_lambda_host,
            psr_lambda_vram,
            psr_draft_slope,
            psr_cold_min_p_ratio,
            psr_cold_skip_w,
            psr_nvme_budget,
            psr_pci_budget,
            psr_protect_top_j,
            psr_protect_rows,
            0u64,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_topk_sqrtsoftplus_psr_buckets_pack_seq(
        &self,
        stream: &HipStream,
        logits: *const f32,
        bias: *const f32,
        exp_to_slot: *const i32,
        combined_e2s: *const i32,
        host_res_bits: *const u64,
        probe_top_idx: *const i32,
        probe_top_wts: *const f32,
        top_idx: *mut i32,
        top_wts: *mut f32,
        active_slots: *mut i32,
        bucket_offsets: *mut i32,
        bucket_assigns: *mut i32,
        d_n_active: *mut i32,
        d_miss_count: *mut i32,
        out_u32: *mut u32,
        host_seq_out: *mut u32,
        seq_val: u32,
        n_experts: i32,
        top_k: i32,
        norm_weights: bool,
        routed_scale: f32,
        nt: i32,
        psr_lambda_host: f32,
        psr_lambda_vram: f32,
        psr_draft_slope: f32,
        psr_cold_min_p_ratio: f32,
        psr_cold_skip_w: f32,
        psr_nvme_budget: i32,
        psr_pci_budget: i32,
        psr_protect_top_j: i32,
        psr_protect_rows: i32,
        row_local_pos_packed: u64,
    ) -> Result<(), HipError> {
        if nt <= 0 || n_experts <= 0 || top_k <= 0 {
            return Ok(());
        }
        let norm_i = i32::from(norm_weights);
        let mut args: [*mut c_void; 32] = [
            &logits as *const _ as *mut c_void,
            &bias as *const _ as *mut c_void,
            &exp_to_slot as *const _ as *mut c_void,
            &combined_e2s as *const _ as *mut c_void,
            &host_res_bits as *const _ as *mut c_void,
            &probe_top_idx as *const _ as *mut c_void,
            &probe_top_wts as *const _ as *mut c_void,
            &top_idx as *const _ as *mut c_void,
            &top_wts as *const _ as *mut c_void,
            &active_slots as *const _ as *mut c_void,
            &bucket_offsets as *const _ as *mut c_void,
            &bucket_assigns as *const _ as *mut c_void,
            &d_n_active as *const _ as *mut c_void,
            &d_miss_count as *const _ as *mut c_void,
            &out_u32 as *const _ as *mut c_void,
            &host_seq_out as *const _ as *mut c_void,
            &seq_val as *const _ as *mut c_void,
            &n_experts as *const _ as *mut c_void,
            &top_k as *const _ as *mut c_void,
            &norm_i as *const _ as *mut c_void,
            &routed_scale as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
            &psr_lambda_host as *const _ as *mut c_void,
            &psr_lambda_vram as *const _ as *mut c_void,
            &psr_draft_slope as *const _ as *mut c_void,
            &psr_cold_min_p_ratio as *const _ as *mut c_void,
            &psr_cold_skip_w as *const _ as *mut c_void,
            &psr_nvme_budget as *const _ as *mut c_void,
            &psr_pci_budget as *const _ as *mut c_void,
            &psr_protect_top_j as *const _ as *mut c_void,
            &psr_protect_rows as *const _ as *mut c_void,
            &row_local_pos_packed as *const _ as *mut c_void,
        ];
        unsafe {
            self.moe_topk_sqrtsoftplus_psr_buckets_pack_f32.launch(
                (1, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsv41_hc_sinkhorn(
        &self,
        stream: &HipStream,
        mixes: *const f32,
        hc_scale: *const f32,
        hc_base: *const f32,
        pre_out: *mut f32,
        post_out: *mut f32,
        comb_out: *mut f32,
        hc_eps: f32,
        sinkhorn_iters: i32,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 {
            return Ok(());
        }
        let blocks_x = (nt as u32).div_ceil(32);
        let mut args: [*mut c_void; 9] = [
            &mixes as *const _ as *mut c_void,
            &hc_scale as *const _ as *mut c_void,
            &hc_base as *const _ as *mut c_void,
            &pre_out as *const _ as *mut c_void,
            &post_out as *const _ as *mut c_void,
            &comb_out as *const _ as *mut c_void,
            &hc_eps as *const _ as *mut c_void,
            &sinkhorn_iters as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        unsafe {
            self.dsv41_hc_sinkhorn_f32
                .launch((blocks_x, 1, 1), (32, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsv41_hc_apply_pre(
        &self,
        stream: &HipStream,
        x_hc: *const f32,
        pre_prev: *const f32,
        norm_w: *const f32,
        out: *mut f32,
        n_embd: i32,
        eps: f32,
        nt: i32,
    ) -> Result<(), HipError> {
        self.dsv41_hc_apply_pre_dual(
            stream,
            x_hc,
            pre_prev,
            norm_w,
            out,
            std::ptr::null_mut(),
            n_embd,
            eps,
            nt,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsv41_hc_apply_pre_dual(
        &self,
        stream: &HipStream,
        x_hc: *const f32,
        pre_prev: *const f32,
        norm_w: *const f32,
        out: *mut f32,
        host_out: *mut f32,
        n_embd: i32,
        eps: f32,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 || n_embd <= 0 {
            return Ok(());
        }
        let mut args: [*mut c_void; 8] = [
            &x_hc as *const _ as *mut c_void,
            &pre_prev as *const _ as *mut c_void,
            &norm_w as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
            &host_out as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        unsafe {
            self.dsv41_hc_apply_pre_f32
                .launch((nt as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsv41_engram_inject(
        &self,
        stream: &HipStream,
        x_hc: *mut f32,
        kv_proj: *const f32,
        engram_gate: *const f32,
        n_embd: i32,
        eps: f32,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 || n_embd <= 0 {
            return Ok(());
        }
        let mut args: [*mut c_void; 6] = [
            &x_hc as *const _ as *mut c_void,
            &kv_proj as *const _ as *mut c_void,
            &engram_gate as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        unsafe {
            self.dsv41_engram_inject_f32
                .launch((nt as u32, 4, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsv41_rope_tail(
        &self,
        stream: &HipStream,
        x: *mut f32,
        pos_ids: *const i32,
        n_heads: i32,
        head_dim: i32,
        rope_dim: i32,
        freq_base: f32,
        yarn_scale: f32,
        orig_ctx: i32,
        beta_fast: f32,
        beta_slow: f32,
        inverse: bool,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 || n_heads <= 0 || rope_dim <= 0 {
            return Ok(());
        }
        assert!(rope_dim <= 64, "dsv41_rope_tail expects rope_dim <= 64");
        let total_vecs = (nt as u32) * (n_heads as u32);
        let blocks_x = total_vecs.div_ceil(8);
        let inv_i: i32 = if inverse { 1 } else { 0 };
        let mut args: [*mut c_void; 12] = [
            &x as *const _ as *mut c_void,
            &pos_ids as *const _ as *mut c_void,
            &n_heads as *const _ as *mut c_void,
            &head_dim as *const _ as *mut c_void,
            &rope_dim as *const _ as *mut c_void,
            &freq_base as *const _ as *mut c_void,
            &yarn_scale as *const _ as *mut c_void,
            &orig_ctx as *const _ as *mut c_void,
            &beta_fast as *const _ as *mut c_void,
            &beta_slow as *const _ as *mut c_void,
            &inv_i as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        unsafe {
            self.dsv41_rope_tail_f32
                .launch((blocks_x, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsv41_compressor_pool_r2(
        &self,
        stream: &HipStream,
        ckv: *const f32,
        cgate: *const f32,
        norm_w: *const f32,
        rem_ckv: *const f32,
        rem_cgate: *const f32,
        comp_latent_out: *mut f32,
        comp_k_cache: *mut u16,
        dim: i32,
        start_pos: i32,
        rope_dim: i32,
        freq_base: f32,
        yarn_scale: f32,
        orig_ctx: i32,
        beta_fast: f32,
        beta_slow: f32,
        eps: f32,
        n_new_blocks: i32,
    ) -> Result<(), HipError> {
        if n_new_blocks <= 0 {
            return Ok(());
        }
        assert!(dim <= 512, "dsv41_compressor_pool_r2 expects dim <= 512");
        let mut args: [*mut c_void; 17] = [
            &ckv as *const _ as *mut c_void,
            &cgate as *const _ as *mut c_void,
            &norm_w as *const _ as *mut c_void,
            &rem_ckv as *const _ as *mut c_void,
            &rem_cgate as *const _ as *mut c_void,
            &comp_latent_out as *const _ as *mut c_void,
            &comp_k_cache as *const _ as *mut c_void,
            &dim as *const _ as *mut c_void,
            &start_pos as *const _ as *mut c_void,
            &rope_dim as *const _ as *mut c_void,
            &freq_base as *const _ as *mut c_void,
            &yarn_scale as *const _ as *mut c_void,
            &orig_ctx as *const _ as *mut c_void,
            &beta_fast as *const _ as *mut c_void,
            &beta_slow as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
            &n_new_blocks as *const _ as *mut c_void,
        ];
        unsafe {
            self.dsv41_compressor_pool_r2_f32.launch(
                (n_new_blocks as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    pub fn cvt_f32_to_bf16(
        &self,
        stream: &HipStream,
        src: *const f32,
        dst: *mut u16,
        n: usize,
    ) -> Result<(), HipError> {
        if n == 0 {
            return Ok(());
        }
        let n_u64 = n as u64;
        let blocks_x = n_u64.div_ceil(4).div_ceil(256) as u32;
        let mut args: [*mut c_void; 3] = [
            &src as *const _ as *mut c_void,
            &dst as *const _ as *mut c_void,
            &n_u64 as *const _ as *mut c_void,
        ];
        unsafe {
            self.cvt_f32_to_bf16_vec
                .launch((blocks_x, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn cvt_bf16_to_f32(
        &self,
        stream: &HipStream,
        src: *const u16,
        dst: *mut f32,
        n: usize,
    ) -> Result<(), HipError> {
        if n == 0 {
            return Ok(());
        }
        let n_u64 = n as u64;
        let blocks_x = n_u64.div_ceil(4).div_ceil(256) as u32;
        let mut args: [*mut c_void; 3] = [
            &src as *const _ as *mut c_void,
            &dst as *const _ as *mut c_void,
            &n_u64 as *const _ as *mut c_void,
        ];
        unsafe {
            self.cvt_bf16_to_f32_vec
                .launch((blocks_x, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsv41_compressor_pool_r2_fp8(
        &self,
        stream: &HipStream,
        ckv: *const f32,
        cgate: *const f32,
        norm_w: *const f32,
        rem_ckv: *const f32,
        rem_cgate: *const f32,
        comp_latent_out: *mut f32,
        comp_k_fp8: *mut u8,
        comp_k_scale: *mut f32,
        dim: i32,
        start_pos: i32,
        rope_dim: i32,
        freq_base: f32,
        yarn_scale: f32,
        orig_ctx: i32,
        beta_fast: f32,
        beta_slow: f32,
        eps: f32,
        n_new_blocks: i32,
    ) -> Result<(), HipError> {
        if n_new_blocks <= 0 {
            return Ok(());
        }
        assert!(dim <= 512, "dsv41_compressor_pool_r2_fp8 expects dim <= 512");
        let mut args: [*mut c_void; 18] = [
            &ckv as *const _ as *mut c_void,
            &cgate as *const _ as *mut c_void,
            &norm_w as *const _ as *mut c_void,
            &rem_ckv as *const _ as *mut c_void,
            &rem_cgate as *const _ as *mut c_void,
            &comp_latent_out as *const _ as *mut c_void,
            &comp_k_fp8 as *const _ as *mut c_void,
            &comp_k_scale as *const _ as *mut c_void,
            &dim as *const _ as *mut c_void,
            &start_pos as *const _ as *mut c_void,
            &rope_dim as *const _ as *mut c_void,
            &freq_base as *const _ as *mut c_void,
            &yarn_scale as *const _ as *mut c_void,
            &orig_ctx as *const _ as *mut c_void,
            &beta_fast as *const _ as *mut c_void,
            &beta_slow as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
            &n_new_blocks as *const _ as *mut c_void,
        ];
        unsafe {
            self.dsv41_compressor_pool_r2_fp8_f32.launch(
                (n_new_blocks as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    pub fn dsv41_store_kv_fp8(
        &self,
        stream: &HipStream,
        src: *const f32,
        dst_fp8: *mut u8,
        dst_scale: *mut f32,
        start_idx: i32,
        dim: i32,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 || dim <= 0 {
            return Ok(());
        }
        let mut args: [*mut c_void; 6] = [
            &src as *const _ as *mut c_void,
            &dst_fp8 as *const _ as *mut c_void,
            &dst_scale as *const _ as *mut c_void,
            &start_idx as *const _ as *mut c_void,
            &dim as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        unsafe {
            self.dsv41_store_kv_fp8
                .launch((nt as u32, 1, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn dsv41_store_kv_fp16(
        &self,
        stream: &HipStream,
        src: *const f32,
        dst: *mut u16,
        start_idx: i32,
        dim: i32,
        ring_mask: i32,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 || dim <= 0 {
            return Ok(());
        }
        let blocks_x = (dim as u32).div_ceil(256);
        let mut args: [*mut c_void; 6] = [
            &src as *const _ as *mut c_void,
            &dst as *const _ as *mut c_void,
            &start_idx as *const _ as *mut c_void,
            &dim as *const _ as *mut c_void,
            &ring_mask as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        unsafe {
            self.dsv41_store_kv_fp16
                .launch((blocks_x, nt as u32, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsv41_indexer_score(
        &self,
        stream: &HipStream,
        iq: *const f32,
        iw: *const f32,
        idx_k: *const u16,
        cand_mask: *const u8,
        pos_ids: *const i32,
        scores_out: *mut f32,
        score_stride: i32,
        n_comp: i32,
        n_idx_head: i32,
        compress_ratio: i32,
        sliding_window: i32,
        cand_block_size: i32,
        n_cand_blocks: i32,
        w_scale: f32,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 || n_comp <= 0 {
            return Ok(());
        }
        let blocks_x = (n_comp as u32).div_ceil(4);
        let mut args: [*mut c_void; 15] = [
            &iq as *const _ as *mut c_void,
            &iw as *const _ as *mut c_void,
            &idx_k as *const _ as *mut c_void,
            &cand_mask as *const _ as *mut c_void,
            &pos_ids as *const _ as *mut c_void,
            &scores_out as *const _ as *mut c_void,
            &score_stride as *const _ as *mut c_void,
            &n_comp as *const _ as *mut c_void,
            &n_idx_head as *const _ as *mut c_void,
            &compress_ratio as *const _ as *mut c_void,
            &sliding_window as *const _ as *mut c_void,
            &cand_block_size as *const _ as *mut c_void,
            &n_cand_blocks as *const _ as *mut c_void,
            &w_scale as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        unsafe {
            self.dsv41_indexer_score_f32
                .launch((blocks_x, nt as u32, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsv41_indexer_score_fp8(
        &self,
        stream: &HipStream,
        iq: *const f32,
        iw: *const f32,
        idx_k_fp8: *const u8,
        idx_k_scale: *const f32,
        cand_mask: *const u8,
        pos_ids: *const i32,
        scores_out: *mut f32,
        score_stride: i32,
        n_comp: i32,
        n_idx_head: i32,
        compress_ratio: i32,
        sliding_window: i32,
        cand_block_size: i32,
        n_cand_blocks: i32,
        w_scale: f32,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 || n_comp <= 0 {
            return Ok(());
        }
        let blocks_x = (n_comp as u32).div_ceil(4);
        let mut args: [*mut c_void; 16] = [
            &iq as *const _ as *mut c_void,
            &iw as *const _ as *mut c_void,
            &idx_k_fp8 as *const _ as *mut c_void,
            &idx_k_scale as *const _ as *mut c_void,
            &cand_mask as *const _ as *mut c_void,
            &pos_ids as *const _ as *mut c_void,
            &scores_out as *const _ as *mut c_void,
            &score_stride as *const _ as *mut c_void,
            &n_comp as *const _ as *mut c_void,
            &n_idx_head as *const _ as *mut c_void,
            &compress_ratio as *const _ as *mut c_void,
            &sliding_window as *const _ as *mut c_void,
            &cand_block_size as *const _ as *mut c_void,
            &n_cand_blocks as *const _ as *mut c_void,
            &w_scale as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        unsafe {
            self.dsv41_indexer_score_fp8_f32
                .launch((blocks_x, nt as u32, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsv41_indexer_cand_pool(
        &self,
        stream: &HipStream,
        scores: *const f32,
        cand_scores: *mut f32,
        score_stride: i32,
        n_comp: i32,
        n_cand: i32,
        cand_block_size: i32,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 || n_cand <= 0 {
            return Ok(());
        }
        let blocks_x = (n_cand as u32).div_ceil(256);
        let mut args: [*mut c_void; 7] = [
            &scores as *const _ as *mut c_void,
            &cand_scores as *const _ as *mut c_void,
            &score_stride as *const _ as *mut c_void,
            &n_comp as *const _ as *mut c_void,
            &n_cand as *const _ as *mut c_void,
            &cand_block_size as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        unsafe {
            self.dsv41_indexer_cand_pool_f32.launch(
                (blocks_x, nt as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsv41_radix_topk(
        &self,
        stream: &HipStream,
        scores: *const f32,
        sel_indices: *mut i32,
        mask_out: *mut u8,
        score_stride: i32,
        n_items: i32,
        top_k: i32,
        nt: i32,
        min_valid: f32,
    ) -> Result<(), HipError> {
        if nt <= 0 {
            return Ok(());
        }
        let mut args: [*mut c_void; 8] = [
            &scores as *const _ as *mut c_void,
            &sel_indices as *const _ as *mut c_void,
            &mask_out as *const _ as *mut c_void,
            &score_stride as *const _ as *mut c_void,
            &n_items as *const _ as *mut c_void,
            &top_k as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
            &min_valid as *const _ as *mut c_void,
        ];
        unsafe {
            self.dsv41_radix_topk_i32
                .launch((nt as u32, 1, 1), (1024, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsv41_mla_attn_512(
        &self,
        stream: &HipStream,
        q: *const f32,
        raw_kv_ring: *const u16,
        raw_kv_batch: *const u16,
        comp_kv: *const u16,
        sel_idx: *const i32,
        attn_sinks: *const f32,
        out: *mut f32,
        n_head: i32,
        ring_cap: i32,
        start_pos: i32,
        sliding_window: i32,
        max_sel: i32,
        comp_cap: i32,
        kq_scale: f32,
        bidir_batch: bool,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 || n_head <= 0 {
            return Ok(());
        }
        let blocks_x = (n_head as u32).div_ceil(4);
        let bidir_i: i32 = if bidir_batch { 1 } else { 0 };
        let mut args: [*mut c_void; 16] = [
            &q as *const _ as *mut c_void,
            &raw_kv_ring as *const _ as *mut c_void,
            &raw_kv_batch as *const _ as *mut c_void,
            &comp_kv as *const _ as *mut c_void,
            &sel_idx as *const _ as *mut c_void,
            &attn_sinks as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
            &n_head as *const _ as *mut c_void,
            &ring_cap as *const _ as *mut c_void,
            &start_pos as *const _ as *mut c_void,
            &sliding_window as *const _ as *mut c_void,
            &max_sel as *const _ as *mut c_void,
            &comp_cap as *const _ as *mut c_void,
            &kq_scale as *const _ as *mut c_void,
            &bidir_i as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        unsafe {
            self.dsv41_mla_attn_512_f32
                .launch((blocks_x, nt as u32, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsv41_mla_attn_512_fp8(
        &self,
        stream: &HipStream,
        q: *const f32,
        raw_kv_ring: *const u16,
        raw_kv_batch: *const u16,
        comp_kv_fp8: *const u8,
        comp_kv_scale: *const f32,
        sel_idx: *const i32,
        attn_sinks: *const f32,
        out: *mut f32,
        n_head: i32,
        ring_cap: i32,
        start_pos: i32,
        sliding_window: i32,
        max_sel: i32,
        comp_cap: i32,
        kq_scale: f32,
        bidir_batch: bool,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 || n_head <= 0 {
            return Ok(());
        }
        static USE_MLA_WMMA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_wmma = *USE_MLA_WMMA.get_or_init(|| {
            std::env::var("AIRIG_DISABLE_MLA_WMMA")
                .map(|v| v != "1" && !v.eq_ignore_ascii_case("true"))
                .unwrap_or(true)
        });
        let bidir_i: i32 = if bidir_batch { 1 } else { 0 };
        let mut args: [*mut c_void; 17] = [
            &q as *const _ as *mut c_void,
            &raw_kv_ring as *const _ as *mut c_void,
            &raw_kv_batch as *const _ as *mut c_void,
            &comp_kv_fp8 as *const _ as *mut c_void,
            &comp_kv_scale as *const _ as *mut c_void,
            &sel_idx as *const _ as *mut c_void,
            &attn_sinks as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
            &n_head as *const _ as *mut c_void,
            &ring_cap as *const _ as *mut c_void,
            &start_pos as *const _ as *mut c_void,
            &sliding_window as *const _ as *mut c_void,
            &max_sel as *const _ as *mut c_void,
            &comp_cap as *const _ as *mut c_void,
            &kq_scale as *const _ as *mut c_void,
            &bidir_i as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        if use_wmma && n_head >= 16 {
            let blocks_x = (n_head as u32).div_ceil(16);
            return unsafe {
                self.dsv41_mla_attn_512_fp8_wmma_gfx12
                    .launch((blocks_x, nt as u32, 1), (128, 1, 1), 0, stream, &mut args)
            };
        }
        let blocks_x = (n_head as u32).div_ceil(4);
        unsafe {
            self.dsv41_mla_attn_512_fp8_f32
                .launch((blocks_x, nt as u32, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }

    /// Fused RMSNorm(512) + forward YaRN tail RoPE + FP16 batch KV store (`3 -> 1` launches/layer).
    #[allow(clippy::too_many_arguments)]
    pub fn dsv41_rmsnorm_rope_store_kv_fp16(
        &self,
        stream: &HipStream,
        kv_in: *const f32,
        weight: *const f32,
        pos_ids: *const i32,
        kv_norm_out: *mut f32,
        raw_kv_batch: *mut u16,
        rope_dim: i32,
        freq_base: f32,
        yarn_scale: f32,
        orig_ctx: i32,
        beta_fast: f32,
        beta_slow: f32,
        eps: f32,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 {
            return Ok(());
        }
        assert!(rope_dim <= 64, "dsv41_rmsnorm_rope_store_kv_fp16 expects rope_dim <= 64");
        let mut args: [*mut c_void; 13] = [
            &kv_in as *const _ as *mut c_void,
            &weight as *const _ as *mut c_void,
            &pos_ids as *const _ as *mut c_void,
            &kv_norm_out as *const _ as *mut c_void,
            &raw_kv_batch as *const _ as *mut c_void,
            &rope_dim as *const _ as *mut c_void,
            &freq_base as *const _ as *mut c_void,
            &yarn_scale as *const _ as *mut c_void,
            &orig_ctx as *const _ as *mut c_void,
            &beta_fast as *const _ as *mut c_void,
            &beta_slow as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        unsafe {
            self.dsv41_rmsnorm_rope_store_kv_fp16_f32.launch(
                (nt as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    /// Split-K FlashDecoding FP16-WMMA MLA (`D=512`) + exact log-sum-exp combine (with optional
    /// fused inverse tail RoPE when `pos_ids` is non-null). Reuses caller's scratch (`part_o` +
    /// `part_ml`) for zero extra permanent VRAM.
    #[allow(clippy::too_many_arguments)]
    pub fn dsv41_mla_attn_512_fp8_splitk(
        &self,
        stream: &HipStream,
        q: *const f32,
        raw_kv_ring: *const u16,
        raw_kv_batch: *const u16,
        comp_kv_fp8: *const u8,
        comp_kv_scale: *const f32,
        sel_idx: *const i32,
        attn_sinks: *const f32,
        part_o: *mut f32,
        part_ml: *mut f32,
        out: *mut f32,
        n_head: i32,
        ring_cap: i32,
        start_pos: i32,
        sliding_window: i32,
        max_sel: i32,
        comp_cap: i32,
        kq_scale: f32,
        bidir_batch: bool,
        nt: i32,
        n_splits: i32,
        derope_pos_ids: *const i32,
        rope_dim: i32,
        freq_base: f32,
        yarn_scale: f32,
        orig_ctx: i32,
        beta_fast: f32,
        beta_slow: f32,
    ) -> Result<(), HipError> {
        if nt <= 0 || n_head <= 0 {
            return Ok(());
        }
        let n_splits = n_splits.clamp(1, 8);
        let bidir_i: i32 = if bidir_batch { 1 } else { 0 };
        let mut s_args: [*mut c_void; 18] = [
            &q as *const _ as *mut c_void,
            &raw_kv_ring as *const _ as *mut c_void,
            &raw_kv_batch as *const _ as *mut c_void,
            &comp_kv_fp8 as *const _ as *mut c_void,
            &comp_kv_scale as *const _ as *mut c_void,
            &sel_idx as *const _ as *mut c_void,
            &part_o as *const _ as *mut c_void,
            &part_ml as *const _ as *mut c_void,
            &n_head as *const _ as *mut c_void,
            &ring_cap as *const _ as *mut c_void,
            &start_pos as *const _ as *mut c_void,
            &sliding_window as *const _ as *mut c_void,
            &max_sel as *const _ as *mut c_void,
            &comp_cap as *const _ as *mut c_void,
            &kq_scale as *const _ as *mut c_void,
            &bidir_i as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
            &n_splits as *const _ as *mut c_void,
        ];
        let blocks_x = (n_head as u32).div_ceil(16);
        unsafe {
            self.dsv41_mla_attn_512_fp8_wmma_splitk_gfx12.launch(
                (blocks_x, nt as u32, n_splits as u32),
                (128, 1, 1),
                0,
                stream,
                &mut s_args,
            )?;
        }
        let mut r_args: [*mut c_void; 14] = [
            &part_o as *const _ as *mut c_void,
            &part_ml as *const _ as *mut c_void,
            &attn_sinks as *const _ as *mut c_void,
            &derope_pos_ids as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
            &n_head as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
            &n_splits as *const _ as *mut c_void,
            &rope_dim as *const _ as *mut c_void,
            &freq_base as *const _ as *mut c_void,
            &yarn_scale as *const _ as *mut c_void,
            &orig_ctx as *const _ as *mut c_void,
            &beta_fast as *const _ as *mut c_void,
            &beta_slow as *const _ as *mut c_void,
        ];
        unsafe {
            self.dsv41_mla_splitk_reduce_f32.launch(
                (n_head as u32, nt as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut r_args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsv41_markov_add_bf16(
        &self,
        stream: &HipStream,
        markov_w1: *const u8,
        markov_w2: *const u8,
        d_prev_tok: *const i32,
        prev_tok_imm: i32,
        logits: *mut f32,
        vocab_size: i32,
        rank: i32,
    ) -> Result<(), HipError> {
        if vocab_size <= 0 || rank <= 0 {
            return Ok(());
        }
        let w1_u16 = markov_w1 as *const u16;
        let w2_u16 = markov_w2 as *const u16;
        let blocks_x = (vocab_size as u32).div_ceil(8);
        let mut args: [*mut c_void; 7] = [
            &w1_u16 as *const _ as *mut c_void,
            &w2_u16 as *const _ as *mut c_void,
            &d_prev_tok as *const _ as *mut c_void,
            &prev_tok_imm as *const _ as *mut c_void,
            &logits as *const _ as *mut c_void,
            &vocab_size as *const _ as *mut c_void,
            &rank as *const _ as *mut c_void,
        ];
        unsafe {
            self.dsv41_markov_add_bf16_f32
                .launch((blocks_x, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsv41_dspark_conf(
        &self,
        stream: &HipStream,
        h_norm: *const f32,
        markov_w1: *const u8,
        d_prev_tok: *const i32,
        prev_tok_imm: i32,
        conf_proj: *const f32,
        out_conf: *mut f32,
        n_embd: i32,
        rank: i32,
        vocab_size: i32,
    ) -> Result<(), HipError> {
        if n_embd <= 0 {
            return Ok(());
        }
        let w1_u16 = markov_w1 as *const u16;
        let mut args: [*mut c_void; 9] = [
            &h_norm as *const _ as *mut c_void,
            &w1_u16 as *const _ as *mut c_void,
            &d_prev_tok as *const _ as *mut c_void,
            &prev_tok_imm as *const _ as *mut c_void,
            &conf_proj as *const _ as *mut c_void,
            &out_conf as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &rank as *const _ as *mut c_void,
            &vocab_size as *const _ as *mut c_void,
        ];
        unsafe {
            self.dsv41_dspark_conf_f32
                .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[inline]
    pub fn w2bit_byte_len(n_rows: usize, n_cols: usize) -> usize {
        if n_rows == 0 || n_cols == 0 {
            return 0;
        }
        n_rows.div_ceil(128) * (n_cols / 128) * 4352
    }

    #[inline]
    pub fn x_q8_1_byte_len(nt: usize, n_cols: usize) -> usize {
        nt * (n_cols / 32) * 40
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pack_w2bit_quant(
        &self,
        stream: &HipStream,
        w_src: *const u8,
        w_2bit: *mut u8,
        n_rows: i32,
        n_cols: i32,
        row_bytes: usize,
        qt: QuantType,
    ) -> Result<(), HipError> {
        if n_rows <= 0 || n_cols <= 0 {
            return Ok(());
        }
        let q_code = qt as i32;
        let gx = (n_rows as u32).div_ceil(128);
        let gy = (n_cols as u32) >> 7;
        let mut args: [*mut c_void; 6] = [
            &w_src as *const _ as *mut c_void,
            &w_2bit as *const _ as *mut c_void,
            &n_rows as *const _ as *mut c_void,
            &n_cols as *const _ as *mut c_void,
            &row_bytes as *const _ as *mut c_void,
            &q_code as *const _ as *mut c_void,
        ];
        unsafe {
            self.pack_w2bit_quant_gfx12
                .launch((gx, gy, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn quant_q8_1_screen(
        &self,
        stream: &HipStream,
        x: *const f32,
        x_q8_1: *mut u8,
        n_cols: i32,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 || n_cols <= 0 {
            return Ok(());
        }
        let gx = (n_cols as u32) >> 5;
        let mut args: [*mut c_void; 4] = [
            &x as *const _ as *mut c_void,
            &x_q8_1 as *const _ as *mut c_void,
            &n_cols as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        unsafe {
            self.quant_q8_1_screen_f32
                .launch((gx, nt as u32, 1), (32, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn head_screen_2bit_wmma(
        &self,
        stream: &HipStream,
        w_2bit: *const u8,
        x_q8_1: *const u8,
        out_logits: *mut f32,
        n_rows: i32,
        n_cols: i32,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 || n_rows <= 0 || n_cols <= 0 {
            return Ok(());
        }
        let n_groups = n_cols >> 7;
        let x_stride_bytes = (n_cols >> 5) * 40;
        let gx = (n_rows as u32).div_ceil(128);
        let mut args: [*mut c_void; 7] = [
            &w_2bit as *const _ as *mut c_void,
            &x_q8_1 as *const _ as *mut c_void,
            &out_logits as *const _ as *mut c_void,
            &n_rows as *const _ as *mut c_void,
            &n_groups as *const _ as *mut c_void,
            &x_stride_bytes as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        unsafe {
            self.head_screen_2bit_wmma_gfx12
                .launch((gx, 1, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn head_pick_top4x128(
        &self,
        stream: &HipStream,
        screen_logits: *const f32,
        hot_rows: *mut i32,
        n_rows: i32,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 || n_rows <= 0 {
            return Ok(());
        }
        let mut args: [*mut c_void; 3] = [
            &screen_logits as *const _ as *mut c_void,
            &hot_rows as *const _ as *mut c_void,
            &n_rows as *const _ as *mut c_void,
        ];
        unsafe {
            self.head_pick_top4x128_f32
                .launch((128, nt as u32, 1), (64, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn head_rescore_rows(
        &self,
        stream: &HipStream,
        w_src: *const u8,
        x: *const f32,
        hot_rows: *const i32,
        rescored_vals: *mut f32,
        logits_scatter: *mut f32,
        markov_w1: *const u8,
        markov_w2: *const u8,
        d_prev_tok: *const i32,
        prev_tok_imm: i32,
        n_rows: i32,
        n_cols: i32,
        row_bytes: usize,
        qt: QuantType,
        markov_rank: i32,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 || n_rows <= 0 {
            return Ok(());
        }
        let w1_u16 = markov_w1 as *const u16;
        let w2_u16 = markov_w2 as *const u16;
        let q_code = qt as i32;
        let mut args: [*mut c_void; 14] = [
            &w_src as *const _ as *mut c_void,
            &x as *const _ as *mut c_void,
            &hot_rows as *const _ as *mut c_void,
            &rescored_vals as *const _ as *mut c_void,
            &logits_scatter as *const _ as *mut c_void,
            &w1_u16 as *const _ as *mut c_void,
            &w2_u16 as *const _ as *mut c_void,
            &d_prev_tok as *const _ as *mut c_void,
            &prev_tok_imm as *const _ as *mut c_void,
            &n_rows as *const _ as *mut c_void,
            &n_cols as *const _ as *mut c_void,
            &row_bytes as *const _ as *mut c_void,
            &q_code as *const _ as *mut c_void,
            &markov_rank as *const _ as *mut c_void,
        ];
        unsafe {
            self.head_rescore_rows_f32
                .launch((128, nt as u32, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn head_argmax_512(
        &self,
        stream: &HipStream,
        hot_rows: *const i32,
        rescored_vals: *const f32,
        penalized_logits: *const f32,
        out_argmax: *mut i32,
        out_id_prob_pairs: *mut u32,
        n_rows: i32,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 || n_rows <= 0 {
            return Ok(());
        }
        let mut args: [*mut c_void; 6] = [
            &hot_rows as *const _ as *mut c_void,
            &rescored_vals as *const _ as *mut c_void,
            &penalized_logits as *const _ as *mut c_void,
            &out_argmax as *const _ as *mut c_void,
            &out_id_prob_pairs as *const _ as *mut c_void,
            &n_rows as *const _ as *mut c_void,
        ];
        unsafe {
            self.head_argmax_512_f32
                .launch((nt as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn head_topk_512(
        &self,
        stream: &HipStream,
        hot_rows: *const i32,
        rescored_vals: *const f32,
        penalized_logits: *const f32,
        out_ids: *mut i32,
        out_vals: *mut f32,
        n_rows: i32,
        top_k: i32,
        nt: i32,
    ) -> Result<(), HipError> {
        if nt <= 0 || n_rows <= 0 || top_k <= 0 {
            return Ok(());
        }
        let mut args: [*mut c_void; 7] = [
            &hot_rows as *const _ as *mut c_void,
            &rescored_vals as *const _ as *mut c_void,
            &penalized_logits as *const _ as *mut c_void,
            &out_ids as *const _ as *mut c_void,
            &out_vals as *const _ as *mut c_void,
            &n_rows as *const _ as *mut c_void,
            &top_k as *const _ as *mut c_void,
        ];
        unsafe {
            self.head_topk_512_f32
                .launch((nt as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vision_patch_linear(
        &self,
        stream: &HipStream,
        w0: *const f32,
        w1_nullable: *const f32,
        bias_nullable: *const f32,
        patches: *const f32,
        out: *mut f32,
        out_dim: i32,
        patch_dim: i32,
        n_patches: i32,
    ) -> Result<(), HipError> {
        if out_dim <= 0 || patch_dim <= 0 || n_patches <= 0 {
            return Ok(());
        }
        let gx = (out_dim as u32).div_ceil(16);
        let gy = (n_patches as u32).div_ceil(16);
        let mut args: [*mut c_void; 8] = [
            &w0 as *const _ as *mut c_void,
            &w1_nullable as *const _ as *mut c_void,
            &bias_nullable as *const _ as *mut c_void,
            &patches as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
            &out_dim as *const _ as *mut c_void,
            &patch_dim as *const _ as *mut c_void,
            &n_patches as *const _ as *mut c_void,
        ];
        unsafe {
            self.vision_patch_linear_f32
                .launch((gx, gy, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn vision_add_bias(
        &self,
        stream: &HipStream,
        inp: *const f32,
        bias: *const f32,
        out: *mut f32,
        dim: i32,
        nt: i32,
    ) -> Result<(), HipError> {
        if dim <= 0 || nt <= 0 {
            return Ok(());
        }
        let total = (dim as u64) * (nt as u64);
        let blocks = total.div_ceil(256) as u32;
        let mut args: [*mut c_void; 5] = [
            &inp as *const _ as *mut c_void,
            &bias as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
            &dim as *const _ as *mut c_void,
            &nt as *const _ as *mut c_void,
        ];
        unsafe {
            self.vision_add_bias_f32
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn vision_gelu(
        &self,
        stream: &HipStream,
        inp: *const f32,
        out: *mut f32,
        total: i32,
        use_tanh: bool,
    ) -> Result<(), HipError> {
        if total <= 0 {
            return Ok(());
        }
        let blocks = (total as u32).div_ceil(256);
        let tanh_i = i32::from(use_tanh);
        let mut args: [*mut c_void; 4] = [
            &inp as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
            &total as *const _ as *mut c_void,
            &tanh_i as *const _ as *mut c_void,
        ];
        unsafe {
            self.vision_gelu_f32
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vision_qwen3_pos_embd_add(
        &self,
        stream: &HipStream,
        x: *mut f32,
        pos_embd: *const f32,
        pos_y: *const i32,
        pos_x: *const i32,
        patches_h: i32,
        patches_w: i32,
        grid_side: i32,
        n_embd: i32,
        n_patches: i32,
    ) -> Result<(), HipError> {
        if n_patches <= 0 || n_embd <= 0 {
            return Ok(());
        }
        let total = (n_patches as u64) * (n_embd as u64);
        let blocks = total.div_ceil(256) as u32;
        let mut args: [*mut c_void; 9] = [
            &x as *const _ as *mut c_void,
            &pos_embd as *const _ as *mut c_void,
            &pos_y as *const _ as *mut c_void,
            &pos_x as *const _ as *mut c_void,
            &patches_h as *const _ as *mut c_void,
            &patches_w as *const _ as *mut c_void,
            &grid_side as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &n_patches as *const _ as *mut c_void,
        ];
        unsafe {
            self.vision_qwen3_pos_embd_add_f32
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vision_qkv_split_rope2d(
        &self,
        stream: &HipStream,
        qkv: *const f32,
        qkv_bias_nullable: *const f32,
        pos_y: *const i32,
        pos_x: *const i32,
        q_out: *mut f32,
        k_out: *mut f32,
        v_out: *mut f32,
        n_patches: i32,
        n_head: i32,
        head_dim: i32,
        freq_base: f32,
    ) -> Result<(), HipError> {
        if n_patches <= 0 || n_head <= 0 || head_dim <= 0 {
            return Ok(());
        }
        let half_d = (head_dim / 2) as u64;
        let total = (n_patches as u64) * (n_head as u64) * half_d;
        let blocks = total.div_ceil(256) as u32;
        let mut args: [*mut c_void; 11] = [
            &qkv as *const _ as *mut c_void,
            &qkv_bias_nullable as *const _ as *mut c_void,
            &pos_y as *const _ as *mut c_void,
            &pos_x as *const _ as *mut c_void,
            &q_out as *const _ as *mut c_void,
            &k_out as *const _ as *mut c_void,
            &v_out as *const _ as *mut c_void,
            &n_patches as *const _ as *mut c_void,
            &n_head as *const _ as *mut c_void,
            &head_dim as *const _ as *mut c_void,
            &freq_base as *const _ as *mut c_void,
        ];
        unsafe {
            self.vision_qkv_split_rope2d_f32
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vision_full_attn_wmma(
        &self,
        stream: &HipStream,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        attn_out: *mut f32,
        n_patches: i32,
        n_head: i32,
        head_dim: i32,
        kq_scale: f32,
    ) -> Result<(), HipError> {
        if n_patches <= 0 || n_head <= 0 || head_dim <= 0 {
            return Ok(());
        }
        let gx = (n_patches as u32).div_ceil(64);
        let gy = n_head as u32;
        let mut args: [*mut c_void; 8] = [
            &q as *const _ as *mut c_void,
            &k as *const _ as *mut c_void,
            &v as *const _ as *mut c_void,
            &attn_out as *const _ as *mut c_void,
            &n_patches as *const _ as *mut c_void,
            &n_head as *const _ as *mut c_void,
            &head_dim as *const _ as *mut c_void,
            &kq_scale as *const _ as *mut c_void,
        ];
        unsafe {
            self.vision_full_attn_wmma_gfx12
                .launch((gx, gy, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vision_unfold_pad(
        &self,
        stream: &HipStream,
        vit_out: *const f32,
        unfolded: *mut f32,
        patches_h: i32,
        patches_w: i32,
        llm_h: i32,
        llm_w: i32,
        n_embd: i32,
        n_merge: i32,
    ) -> Result<(), HipError> {
        if llm_h <= 0 || llm_w <= 0 || n_embd <= 0 || n_merge <= 0 {
            return Ok(());
        }
        let total = (llm_h as u64)
            * (llm_w as u64)
            * (n_embd as u64)
            * (n_merge as u64)
            * (n_merge as u64);
        let blocks = total.div_ceil(256) as u32;
        let mut args: [*mut c_void; 8] = [
            &vit_out as *const _ as *mut c_void,
            &unfolded as *const _ as *mut c_void,
            &patches_h as *const _ as *mut c_void,
            &patches_w as *const _ as *mut c_void,
            &llm_h as *const _ as *mut c_void,
            &llm_w as *const _ as *mut c_void,
            &n_embd as *const _ as *mut c_void,
            &n_merge as *const _ as *mut c_void,
        ];
        unsafe {
            self.vision_unfold_pad_f32
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vision_dsv41_frame_tokens(
        &self,
        stream: &HipStream,
        aligner_out: *const f32,
        img_start: *const f32,
        img_newline: *const f32,
        img_end: *const f32,
        out: *mut f32,
        llm_h: i32,
        llm_w: i32,
        proj_dim: i32,
    ) -> Result<(), HipError> {
        if llm_h <= 0 || llm_w <= 0 || proj_dim <= 0 {
            return Ok(());
        }
        let n_out = (llm_h as u64) * ((llm_w + 1) as u64) + 2;
        let total = n_out * (proj_dim as u64);
        let blocks = total.div_ceil(256) as u32;
        let mut args: [*mut c_void; 8] = [
            &aligner_out as *const _ as *mut c_void,
            &img_start as *const _ as *mut c_void,
            &img_newline as *const _ as *mut c_void,
            &img_end as *const _ as *mut c_void,
            &out as *const _ as *mut c_void,
            &llm_h as *const _ as *mut c_void,
            &llm_w as *const _ as *mut c_void,
            &proj_dim as *const _ as *mut c_void,
        ];
        unsafe {
            self.vision_dsv41_frame_tokens_f32
                .launch((blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_topk_sqrtsoftplus_bias_vl(
        &self,
        stream: &HipStream,
        logits: *const f32,
        bias_tx: *const f32,
        bias_vl: *const f32,
        token_ids: *const i32,
        vl_token_id: i32,
        top_idx: *mut i32,
        top_wts: *mut f32,
        nt: i32,
        n_experts: i32,
        top_k: i32,
        norm_weights: bool,
        routed_scale: f32,
    ) -> Result<(), HipError> {
        if nt <= 0 {
            return Ok(());
        }
        assert!(
            (1..=512).contains(&n_experts) && (1..=16).contains(&top_k) && top_k <= n_experts,
            "moe_topk_sqrtsoftplus_bias_vl expects 1 <= top_k <= 16 and 1 <= n_experts <= 512, got k={top_k}, e={n_experts}"
        );
        let norm_i: i32 = if norm_weights { 1 } else { 0 };
        let mut args: [*mut c_void; 11] = [
            &logits as *const _ as *mut c_void,
            &bias_tx as *const _ as *mut c_void,
            &bias_vl as *const _ as *mut c_void,
            &token_ids as *const _ as *mut c_void,
            &vl_token_id as *const _ as *mut c_void,
            &top_idx as *const _ as *mut c_void,
            &top_wts as *const _ as *mut c_void,
            &n_experts as *const _ as *mut c_void,
            &top_k as *const _ as *mut c_void,
            &norm_i as *const _ as *mut c_void,
            &routed_scale as *const _ as *mut c_void,
        ];
        unsafe {
            self.moe_topk_sqrtsoftplus_bias_vl_f32
                .launch((nt as u32, 1, 1), (32, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qkv_prep_mrope3d_kv_fp8_strided(
        &self,
        stream: &HipStream,
        q_full: *const f32,
        k_proj: *const f32,
        v_proj: *const f32,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        pos_ids_3d: *const i32,
        page_ids: *const i32,
        page_offs: *const i32,
        q_out: *mut f32,
        gate_out: *mut f32,
        k_pages: *mut u8,
        v_pages: *mut u8,
        k_scales: *mut f32,
        v_scales: *mut f32,
        nh: i32,
        nh_kv: i32,
        hd: i32,
        rope_dim: i32,
        rope_sections: [usize; 3],
        page_size: i32,
        freq_base: f32,
        eps: f32,
        n_tokens: i32,
        kv_row_stride: i32,
        num_pages: i32,
    ) -> Result<(), HipError> {
        let sec0 = rope_sections[0] as i32;
        let sec1 = rope_sections[1] as i32;
        let sec2 = rope_sections[2] as i32;
        let mut args: [*mut c_void; 27] = [
            &q_full as *const _ as *mut c_void,
            &k_proj as *const _ as *mut c_void,
            &v_proj as *const _ as *mut c_void,
            &q_norm_w as *const _ as *mut c_void,
            &k_norm_w as *const _ as *mut c_void,
            &pos_ids_3d as *const _ as *mut c_void,
            &page_ids as *const _ as *mut c_void,
            &page_offs as *const _ as *mut c_void,
            &q_out as *const _ as *mut c_void,
            &gate_out as *const _ as *mut c_void,
            &k_pages as *const _ as *mut c_void,
            &v_pages as *const _ as *mut c_void,
            &k_scales as *const _ as *mut c_void,
            &v_scales as *const _ as *mut c_void,
            &nh as *const _ as *mut c_void,
            &nh_kv as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
            &rope_dim as *const _ as *mut c_void,
            &sec0 as *const _ as *mut c_void,
            &sec1 as *const _ as *mut c_void,
            &sec2 as *const _ as *mut c_void,
            &page_size as *const _ as *mut c_void,
            &freq_base as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
            &n_tokens as *const _ as *mut c_void,
            &kv_row_stride as *const _ as *mut c_void,
            &num_pages as *const _ as *mut c_void,
        ];
        unsafe {
            self.qkv_prep_mrope3d_kv_fp8_f32.launch(
                ((nh + nh_kv) as u32, n_tokens as u32, 1),
                (hd as u32, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }
}
