use crate::gguf::{GgufError, GgufModelSet};

#[derive(Debug, Clone)]
pub struct DeepSeekV41HyperParams {
    pub n_layer: usize,
    pub n_ctx_train: usize,
    pub n_embd: usize,
    pub n_embd_hc_out: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub n_ff_exp: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_expert_shared: usize,
    pub expert_gating_func: u32,
    pub expert_weights_scale: f32,
    pub expert_weights_norm: bool,
    pub swiglu_clamp_exp: Vec<f32>,
    pub swiglu_clamp_shexp: Vec<f32>,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub key_length: usize,
    pub value_length: usize,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub rope_freq_base_compress: f32,
    pub rope_yarn_scale: f32,
    pub rope_yarn_orig_ctx: usize,
    pub rope_yarn_beta_fast: f32,
    pub rope_yarn_beta_slow: f32,
    pub rms_norm_eps: f32,
    pub sliding_window: usize,
    pub attn_out_groups: usize,
    pub attn_out_lora_rank: usize,
    pub index_head_count: usize,
    pub index_key_length: usize,
    pub index_top_k: usize,
    pub index_source_layers: Vec<usize>,
    pub index_cand_source_layer: Option<usize>,
    pub index_cand_top_k_blocks: usize,
    pub index_cand_block_size: usize,
    pub kv_source_layers: Vec<usize>,
    pub compress_ratios: Vec<usize>,
    pub hc_count: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub kv_src_of_layer: Vec<usize>,
    pub topk_src_of_layer: Vec<Option<usize>>,
    pub ple_layers: Vec<usize>,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_head_dim: usize,
    pub ple_layer_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u64>,
    pub ple_head_vocab_sizes: Vec<u64>,
    pub engram_vocab_size: usize,
    pub engram_pad_token_id: i32,
    pub engram_compressed_vocab_size: usize,
    pub engram_token_map: Vec<i32>,
    pub dspark_noise_token_id: u32,
}

#[derive(Debug, Clone)]
pub struct DSparkHyperParams {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub key_length: usize,
    pub value_length: usize,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub rms_norm_eps: f32,
    pub q_lora_rank: usize,
    pub sliding_window: usize,
    pub n_ff_exp: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_expert_shared: usize,
    pub expert_gating_func: u32,
    pub expert_weights_scale: f32,
    pub expert_weights_norm: bool,
    pub swiglu_clamp_exp: Vec<f32>,
    pub swiglu_clamp_shexp: Vec<f32>,
    pub attn_out_groups: usize,
    pub attn_out_lora_rank: usize,
    pub compress_ratios: Vec<usize>,
    pub hc_count: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub hc_single_pass: bool,
    pub block_size: usize,
    pub target_layers: Vec<usize>,
    pub sample_from_anchor: bool,
    pub has_confidence_head: bool,
    pub noise_token_id: u32,
    pub markov_rank: usize,
}

fn req_u32(gguf: &GgufModelSet, key: &str) -> Result<usize, GgufError> {
    let v = gguf.req_meta(key)?;
    if let Some(x) = v.as_u32() {
        return Ok(x as usize);
    }
    if let Some(x) = v.as_i64()
        && x >= 0
    {
        return Ok(x as usize);
    }
    Err(GgufError::MissingMeta(key.to_owned()))
}

fn opt_usize(gguf: &GgufModelSet, key: &str, default: usize) -> usize {
    gguf.meta(key)
        .and_then(|v| v.as_u64())
        .map(|x| x as usize)
        .unwrap_or(default)
}

fn opt_f32(gguf: &GgufModelSet, key: &str, default: f32) -> f32 {
    gguf.meta(key).and_then(|v| v.as_f32()).unwrap_or(default)
}

fn opt_bool(gguf: &GgufModelSet, key: &str, default: bool) -> bool {
    gguf.meta(key).and_then(|v| v.as_bool()).unwrap_or(default)
}

fn opt_usize_vec(gguf: &GgufModelSet, key: &str) -> Vec<usize> {
    let Some(v) = gguf.meta(key) else {
        return Vec::new();
    };
    if let Some(u) = v.as_u32_vec() {
        return u.into_iter().map(|x| x as usize).collect();
    }
    if let Some(i) = v.as_i32_vec() {
        return i.into_iter().map(|x| x.max(0) as usize).collect();
    }
    if let Some(u) = v.as_u64_vec() {
        return u.into_iter().map(|x| x as usize).collect();
    }
    Vec::new()
}

fn per_layer_clamp(gguf: &GgufModelSet, key: &str, n_layer: usize, default: f32) -> Vec<f32> {
    if let Some(vals) = gguf.meta(key).and_then(|v| v.as_f32_vec())
        && !vals.is_empty()
    {
        let mut out = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            out.push(vals[l.min(vals.len() - 1)]);
        }
        return out;
    }
    vec![default; n_layer]
}

impl DeepSeekV41HyperParams {
    pub fn from_gguf(gguf: &GgufModelSet) -> Result<Self, GgufError> {
        let p = "deepseek41";
        let arch = gguf
            .meta("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown");
        if arch != "deepseek41" {
            return Err(GgufError::MissingMeta(format!(
                "general.architecture (expected deepseek41, got {arch})"
            )));
        }

        let n_layer = req_u32(gguf, &format!("{p}.block_count"))?;
        let n_embd = req_u32(gguf, &format!("{p}.embedding_length"))?;
        let hc_count = opt_usize(gguf, &format!("{p}.hyper_connection.count"), 4);

        let raw_ratios = opt_usize_vec(gguf, &format!("{p}.attention.compress_ratios"));
        let mut compress_ratios = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            compress_ratios.push(raw_ratios.get(l).copied().unwrap_or(0));
        }

        let mut kv_source_layers = opt_usize_vec(gguf, &format!("{p}.attention.kv_source_layers"));
        kv_source_layers.sort_unstable();
        let mut index_source_layers =
            opt_usize_vec(gguf, &format!("{p}.attention.indexer.source_layers"));
        index_source_layers.sort_unstable();

        let mut kv_src_of_layer = vec![0usize; n_layer];
        let mut topk_src_of_layer = vec![None; n_layer];
        for l in 0..n_layer {
            if compress_ratios[l] == 0 {
                kv_src_of_layer[l] = l;
                topk_src_of_layer[l] = None;
            } else {
                kv_src_of_layer[l] = kv_source_layers
                    .iter()
                    .copied()
                    .filter(|&s| s <= l)
                    .max()
                    .unwrap_or(l);
                topk_src_of_layer[l] = index_source_layers.iter().copied().filter(|&s| s <= l).max();
            }
        }

        let cand_raw = gguf
            .meta(&format!("{p}.attention.indexer.candidate_source_layer"))
            .and_then(|v| v.as_i64())
            .unwrap_or(-1);
        let index_cand_source_layer = (cand_raw >= 0).then_some(cand_raw as usize);

        let token_map = gguf
            .meta(&format!("{p}.engram.token_map"))
            .and_then(|v| v.as_i32_vec())
            .unwrap_or_default();

        Ok(Self {
            n_layer,
            n_ctx_train: opt_usize(gguf, &format!("{p}.context_length"), 1_048_576),
            n_embd,
            n_embd_hc_out: opt_usize(gguf, &format!("{p}.embedding_length_out"), hc_count * n_embd),
            n_head: req_u32(gguf, &format!("{p}.attention.head_count"))?,
            n_head_kv: opt_usize(gguf, &format!("{p}.attention.head_count_kv"), 1),
            n_ff_exp: req_u32(gguf, &format!("{p}.expert_feed_forward_length"))?,
            n_expert: req_u32(gguf, &format!("{p}.expert_count"))?,
            n_expert_used: req_u32(gguf, &format!("{p}.expert_used_count"))?,
            n_expert_shared: opt_usize(gguf, &format!("{p}.expert_shared_count"), 1),
            expert_gating_func: opt_usize(gguf, &format!("{p}.expert_gating_func"), 4) as u32,
            expert_weights_scale: opt_f32(gguf, &format!("{p}.expert_weights_scale"), 1.5),
            expert_weights_norm: opt_bool(gguf, &format!("{p}.expert_weights_norm"), true),
            swiglu_clamp_exp: per_layer_clamp(gguf, &format!("{p}.swiglu_clamp_exp"), n_layer, 10.0),
            swiglu_clamp_shexp: per_layer_clamp(
                gguf,
                &format!("{p}.swiglu_clamp_shexp"),
                n_layer,
                10.0,
            ),
            q_lora_rank: opt_usize(gguf, &format!("{p}.attention.q_lora_rank"), 1280),
            kv_lora_rank: opt_usize(gguf, &format!("{p}.attention.key_length"), 512),
            key_length: opt_usize(gguf, &format!("{p}.attention.key_length"), 512),
            value_length: opt_usize(gguf, &format!("{p}.attention.value_length"), 512),
            rope_dim: opt_usize(gguf, &format!("{p}.rope.dimension_count"), 64),
            rope_freq_base: opt_f32(gguf, &format!("{p}.rope.freq_base"), 10_000.0),
            rope_freq_base_compress: opt_f32(
                gguf,
                &format!("{p}.attention.compress_rope_freq_base"),
                160_000.0,
            ),
            rope_yarn_scale: opt_f32(gguf, &format!("{p}.rope.scaling.factor"), 16.0),
            rope_yarn_orig_ctx: opt_usize(
                gguf,
                &format!("{p}.rope.scaling.original_context_length"),
                65_536,
            ),
            rope_yarn_beta_fast: opt_f32(gguf, &format!("{p}.rope.scaling.yarn_beta_fast"), 32.0),
            rope_yarn_beta_slow: opt_f32(gguf, &format!("{p}.rope.scaling.yarn_beta_slow"), 1.0),
            rms_norm_eps: opt_f32(gguf, &format!("{p}.attention.layer_norm_rms_epsilon"), 1e-20),
            sliding_window: opt_usize(gguf, &format!("{p}.attention.sliding_window"), 128),
            attn_out_groups: opt_usize(gguf, &format!("{p}.attention.output_group_count"), 8),
            attn_out_lora_rank: opt_usize(gguf, &format!("{p}.attention.output_lora_rank"), 1024),
            index_head_count: opt_usize(gguf, &format!("{p}.attention.indexer.head_count"), 32),
            index_key_length: opt_usize(gguf, &format!("{p}.attention.indexer.key_length"), 128),
            index_top_k: opt_usize(gguf, &format!("{p}.attention.indexer.top_k"), 512),
            index_source_layers,
            index_cand_source_layer,
            index_cand_top_k_blocks: opt_usize(
                gguf,
                &format!("{p}.attention.indexer.candidate_top_k_blocks"),
                2048,
            ),
            index_cand_block_size: opt_usize(
                gguf,
                &format!("{p}.attention.indexer.candidate_block_size"),
                8,
            ),
            kv_source_layers,
            compress_ratios,
            hc_count,
            hc_sinkhorn_iters: opt_usize(
                gguf,
                &format!("{p}.hyper_connection.sinkhorn_iterations"),
                20,
            ),
            hc_eps: opt_f32(gguf, &format!("{p}.hyper_connection.epsilon"), 1e-6),
            kv_src_of_layer,
            topk_src_of_layer,
            ple_layers: opt_usize_vec(gguf, &format!("{p}.ple.layers")),
            ple_ngram_size: opt_usize(gguf, &format!("{p}.ple.ngram_size"), 4),
            ple_heads_per_ngram: opt_usize(gguf, &format!("{p}.ple.heads_per_ngram"), 8),
            ple_head_dim: opt_usize(
                gguf,
                &format!("{p}.embedding_length_per_layer_input"),
                256,
            ),
            ple_layer_multipliers: gguf
                .meta(&format!("{p}.ple.layer_multipliers"))
                .and_then(|v| v.as_u64_vec())
                .unwrap_or_default(),
            ple_head_offsets: gguf
                .meta(&format!("{p}.ple.head_offsets"))
                .and_then(|v| v.as_u64_vec())
                .unwrap_or_default(),
            ple_head_vocab_sizes: gguf
                .meta(&format!("{p}.ple.head_vocab_sizes"))
                .and_then(|v| v.as_u64_vec())
                .unwrap_or_default(),
            engram_vocab_size: opt_usize(gguf, &format!("{p}.engram.vocab_size"), 16_000_000),
            engram_pad_token_id: gguf
                .meta(&format!("{p}.engram.pad_token_id"))
                .and_then(|v| v.as_i64())
                .unwrap_or(2) as i32,
            engram_compressed_vocab_size: opt_usize(
                gguf,
                &format!("{p}.engram.compressed_vocab_size"),
                99_092,
            ),
            engram_token_map: token_map,
            dspark_noise_token_id: opt_usize(gguf, &format!("{p}.dspark.noise_token_id"), 128_799) as u32,
        })
    }

    #[inline]
    pub fn ple_layer_idx(&self, layer: usize) -> Option<usize> {
        self.ple_layers.iter().position(|&l| l == layer)
    }

    #[inline]
    pub fn ple_ngrams_per_layer(&self) -> usize {
        self.ple_ngram_size.saturating_sub(1)
    }

    #[inline]
    pub fn ple_cols_per_layer(&self) -> usize {
        self.ple_ngrams_per_layer() * self.ple_heads_per_ngram
    }

    #[inline]
    pub fn is_kv_producer(&self, layer: usize) -> bool {
        self.kv_source_layers.contains(&layer)
    }

    #[inline]
    pub fn is_index_producer(&self, layer: usize) -> bool {
        self.index_source_layers.contains(&layer)
    }
}

impl DSparkHyperParams {
    pub fn from_gguf(gguf: &GgufModelSet, trunk_hp: &DeepSeekV41HyperParams) -> Result<Self, GgufError> {
        let p = "dflash";
        let arch = gguf
            .meta("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown");
        if arch != "dflash" {
            return Err(GgufError::MissingMeta(format!(
                "general.architecture (expected dflash, got {arch})"
            )));
        }
        let n_layer = req_u32(gguf, &format!("{p}.block_count"))?;
        let mut compress_ratios = opt_usize_vec(gguf, &format!("{p}.attention.compress_ratios"));
        compress_ratios.resize(n_layer, 0);

        let markov_rank = gguf
            .tensor("markov_w1.weight")
            .map(|t| t.desc.ne0())
            .unwrap_or(256);

        Ok(Self {
            n_layer,
            n_embd: req_u32(gguf, &format!("{p}.embedding_length"))?,
            n_head: req_u32(gguf, &format!("{p}.attention.head_count"))?,
            n_head_kv: opt_usize(gguf, &format!("{p}.attention.head_count_kv"), 1),
            key_length: opt_usize(gguf, &format!("{p}.attention.key_length"), 512),
            value_length: opt_usize(gguf, &format!("{p}.attention.value_length"), 512),
            rope_dim: opt_usize(gguf, &format!("{p}.rope.dimension_count"), 64),
            rope_freq_base: opt_f32(gguf, &format!("{p}.rope.freq_base"), trunk_hp.rope_freq_base),
            rms_norm_eps: opt_f32(
                gguf,
                &format!("{p}.attention.layer_norm_rms_epsilon"),
                trunk_hp.rms_norm_eps,
            ),
            q_lora_rank: opt_usize(gguf, &format!("{p}.attention.q_lora_rank"), trunk_hp.q_lora_rank),
            sliding_window: opt_usize(gguf, &format!("{p}.attention.sliding_window"), 128),
            n_ff_exp: opt_usize(
                gguf,
                &format!("{p}.expert_feed_forward_length"),
                opt_usize(gguf, &format!("{p}.feed_forward_length"), trunk_hp.n_ff_exp),
            ),
            n_expert: req_u32(gguf, &format!("{p}.expert_count"))?,
            n_expert_used: req_u32(gguf, &format!("{p}.expert_used_count"))?,
            n_expert_shared: opt_usize(gguf, &format!("{p}.expert_shared_count"), 1),
            expert_gating_func: opt_usize(gguf, &format!("{p}.expert_gating_func"), 4) as u32,
            expert_weights_scale: opt_f32(gguf, &format!("{p}.expert_weights_scale"), 1.5),
            expert_weights_norm: opt_bool(gguf, &format!("{p}.expert_weights_norm"), true),
            swiglu_clamp_exp: per_layer_clamp(gguf, &format!("{p}.swiglu_clamp_exp"), n_layer, 10.0),
            swiglu_clamp_shexp: per_layer_clamp(
                gguf,
                &format!("{p}.swiglu_clamp_shexp"),
                n_layer,
                10.0,
            ),
            attn_out_groups: opt_usize(
                gguf,
                &format!("{p}.attention.output_group_count"),
                trunk_hp.attn_out_groups,
            ),
            attn_out_lora_rank: opt_usize(
                gguf,
                &format!("{p}.attention.output_lora_rank"),
                trunk_hp.attn_out_lora_rank,
            ),
            compress_ratios,
            hc_count: opt_usize(gguf, &format!("{p}.hyper_connection.count"), trunk_hp.hc_count),
            hc_sinkhorn_iters: opt_usize(
                gguf,
                &format!("{p}.hyper_connection.sinkhorn_iterations"),
                trunk_hp.hc_sinkhorn_iters,
            ),
            hc_eps: opt_f32(gguf, &format!("{p}.hyper_connection.epsilon"), trunk_hp.hc_eps),
            hc_single_pass: opt_bool(gguf, &format!("{p}.hyper_connection.single_pass"), true),
            block_size: opt_usize(gguf, &format!("{p}.block_size"), 5),
            target_layers: opt_usize_vec(gguf, &format!("{p}.target_layers")),
            sample_from_anchor: opt_bool(gguf, &format!("{p}.sample_from_anchor"), true),
            has_confidence_head: opt_bool(gguf, &format!("{p}.has_confidence_head"), true),
            noise_token_id: opt_usize(
                gguf,
                &format!("{p}.noise_token_id"),
                trunk_hp.dspark_noise_token_id as usize,
            ) as u32,
            markov_rank,
        })
    }
}
