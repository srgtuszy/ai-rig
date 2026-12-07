use crate::gguf::{GgufError, GgufModelSet};

#[derive(Debug, Clone)]
pub struct Qwen4ExpHyperParams {
    pub architecture: String,
    pub block_count: usize,
    pub nextn_predict_layers: usize,
    pub total_block_count: usize,
    pub context_length: usize,
    pub n_embd: usize,
    pub vocab_size: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub key_length: usize,
    pub value_length: usize,
    pub rms_eps: f32,
    pub rope_freq_base: f32,
    pub rope_dim_count: usize,
    pub rope_sections: [usize; 4],
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    pub full_attention_interval: usize,
    pub hc_count: usize,
    pub hc_low_rank: usize,
    pub ssm_conv_kernel: usize,
    pub ssm_d_inner: usize,
    pub ssm_d_state: usize,
    pub ssm_dt_rank: usize,
    pub ssm_n_group: usize,
    pub indexer_n_head: usize,
    pub indexer_head_size: usize,
    pub indexer_top_k: usize,
    pub compress_ratios: Vec<i32>,
    pub ple_layers: Vec<usize>,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_conv_kernel: usize,
    pub ple_eos_token_id: u32,
    pub ple_image_token_id: u32,
    pub ple_embd_dim: usize,
    pub ple_layer_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u64>,
    pub ple_head_vocab_sizes: Vec<u64>,
    pub layer_expert_counts: Vec<usize>,
    pub compact_to_orig: Vec<u32>,
}

impl Qwen4ExpHyperParams {
    pub fn from_gguf(gguf: &GgufModelSet) -> Result<Self, GgufError> {
        let arch = gguf
            .req_meta("general.architecture")?
            .as_str()
            .unwrap_or("qwen4exp")
            .to_owned();
        let p = &arch;

        let u32_k = |suf: &str| -> Result<usize, GgufError> {
            let key = format!("{p}.{suf}");
            gguf.req_meta(&key)?
                .as_u32()
                .map(|v| v as usize)
                .ok_or(GgufError::MissingMeta(key))
        };
        let f32_k = |suf: &str| -> Result<f32, GgufError> {
            let key = format!("{p}.{suf}");
            gguf.req_meta(&key)?
                .as_f32()
                .ok_or(GgufError::MissingMeta(key))
        };

        let total_block_count = u32_k("block_count")?;
        let nextn_predict_layers = gguf
            .meta(&format!("{p}.nextn_predict_layers"))
            .and_then(|m| m.as_u32())
            .unwrap_or(0) as usize;
        let block_count = total_block_count.saturating_sub(nextn_predict_layers);
        let context_length = u32_k("context_length")?;
        let n_embd = u32_k("embedding_length")?;
        let vocab_size = gguf
            .req_tensor("token_embd.weight")?
            .desc
            .ne1();

        let rope_sec_vec = gguf
            .req_meta(&format!("{p}.rope.dimension_sections"))?
            .as_u32_vec()
            .ok_or_else(|| GgufError::MissingMeta(format!("{p}.rope.dimension_sections")))?;
        let mut rope_sections = [0usize; 4];
        for (i, &v) in rope_sec_vec.iter().take(4).enumerate() {
            rope_sections[i] = v as usize;
        }

        let compress_ratios = gguf
            .meta(&format!("{p}.attention.compress_ratios"))
            .and_then(|m| m.as_i32_vec())
            .unwrap_or_else(|| vec![0; block_count]);

        let ple_layers = gguf
            .meta(&format!("{p}.ple.layers"))
            .and_then(|m| m.as_u32_vec())
            .map(|v| v.into_iter().map(|x| x as usize).collect())
            .unwrap_or_default();

        let ple_layer_multipliers = gguf
            .meta(&format!("{p}.ple.layer_multipliers"))
            .and_then(|m| m.as_u64_vec())
            .unwrap_or_default();
        let ple_head_offsets = gguf
            .meta(&format!("{p}.ple.head_offsets"))
            .and_then(|m| m.as_u64_vec())
            .unwrap_or_default();
        let ple_head_vocab_sizes = gguf
            .meta(&format!("{p}.ple.head_vocab_sizes"))
            .and_then(|m| m.as_u64_vec())
            .unwrap_or_default();

        let meta_expert_count = u32_k("expert_count")?;
        let mut layer_expert_counts = if let Some(arr) = gguf
            .meta("airig.moe.expert_counts")
            .and_then(|m| m.as_u32_vec())
        {
            arr.into_iter().map(|x| x as usize).collect::<Vec<_>>()
        } else {
            (0..block_count)
                .map(|il| {
                    gguf.tensor(&format!("blk.{il}.ffn_gate_inp.weight"))
                        .map(|t| t.desc.ne1())
                        .unwrap_or(meta_expert_count)
                })
                .collect()
        };
        if layer_expert_counts.len() < block_count {
            layer_expert_counts.resize(block_count, meta_expert_count);
        }
        let expert_count = layer_expert_counts
            .iter()
            .copied()
            .max()
            .unwrap_or(meta_expert_count)
            .max(1);

        let compact_to_orig = gguf
            .meta("airig.vocab.compact_to_orig")
            .and_then(|m| m.as_u32_vec())
            .unwrap_or_default();

        let hc_count = gguf
            .meta(&format!("{p}.hyper_connection.count"))
            .and_then(|m| m.as_u32())
            .unwrap_or(1) as usize;
        let hc_low_rank = gguf
            .meta(&format!("{p}.hyper_connection.low_rank"))
            .and_then(|m| m.as_u32())
            .unwrap_or(0) as usize;

        Ok(Self {
            architecture: arch.clone(),
            block_count,
            nextn_predict_layers,
            total_block_count,
            context_length,
            n_embd,
            vocab_size,
            n_head: u32_k("attention.head_count")?,
            n_head_kv: u32_k("attention.head_count_kv")?,
            key_length: u32_k("attention.key_length")?,
            value_length: u32_k("attention.value_length")?,
            rms_eps: f32_k("attention.layer_norm_rms_epsilon")?,
            rope_freq_base: f32_k("rope.freq_base")?,
            rope_dim_count: u32_k("rope.dimension_count")?,
            rope_sections,
            expert_count,
            expert_used_count: u32_k("expert_used_count")?,
            n_ff_exp: u32_k("expert_feed_forward_length")?,
            n_ff_shexp: u32_k("expert_shared_feed_forward_length")?,
            full_attention_interval: u32_k("full_attention_interval")?,
            hc_count,
            hc_low_rank,
            ssm_conv_kernel: u32_k("ssm.conv_kernel")?,
            ssm_d_inner: u32_k("ssm.inner_size")?,
            ssm_d_state: u32_k("ssm.state_size")?,
            ssm_dt_rank: u32_k("ssm.time_step_rank")?,
            ssm_n_group: u32_k("ssm.group_count")?,
            indexer_n_head: gguf
                .meta(&format!("{p}.attention.indexer.head_count"))
                .and_then(|m| m.as_u32())
                .unwrap_or(0) as usize,
            indexer_head_size: gguf
                .meta(&format!("{p}.attention.indexer.key_length"))
                .and_then(|m| m.as_u32())
                .unwrap_or(0) as usize,
            indexer_top_k: gguf
                .meta(&format!("{p}.attention.indexer.top_k"))
                .and_then(|m| m.as_u32())
                .unwrap_or(0) as usize,
            compress_ratios,
            ple_layers,
            ple_ngram_size: gguf
                .meta(&format!("{p}.ple.ngram_size"))
                .and_then(|m| m.as_u32())
                .unwrap_or(0) as usize,
            ple_heads_per_ngram: gguf
                .meta(&format!("{p}.ple.heads_per_ngram"))
                .and_then(|m| m.as_u32())
                .unwrap_or(0) as usize,
            ple_conv_kernel: gguf
                .meta(&format!("{p}.ple.conv_kernel"))
                .and_then(|m| m.as_u32())
                .unwrap_or(0) as usize,
            ple_eos_token_id: gguf
                .meta(&format!("{p}.ple.eos_token_id"))
                .and_then(|m| m.as_u32())
                .unwrap_or(248044),
            ple_image_token_id: gguf
                .meta(&format!("{p}.ple.image_token_id"))
                .and_then(|m| m.as_u32())
                .unwrap_or(248056),
            ple_embd_dim: gguf
                .meta(&format!("{p}.embedding_length_per_layer_input"))
                .and_then(|m| m.as_u32())
                .unwrap_or(0) as usize,
            ple_layer_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
            layer_expert_counts,
            compact_to_orig,
        })
    }

    #[inline]
    pub fn layer_expert_count(&self, layer: usize) -> usize {
        self.layer_expert_counts
            .get(layer)
            .copied()
            .unwrap_or(self.expert_count)
    }

    pub fn total_routed_experts(&self) -> usize {
        self.layer_expert_counts
            .iter()
            .take(self.block_count)
            .sum()
    }

    #[inline]
    pub fn is_recurrent(&self, layer: usize) -> bool {
        layer < self.block_count
            && self.full_attention_interval > 0
            && ((layer + 1) % self.full_attention_interval != 0)
    }

    #[inline]
    pub fn is_ple_layer(&self, layer: usize) -> bool {
        self.ple_layers.contains(&layer)
    }

    #[inline]
    pub fn compress_ratio(&self, layer: usize) -> i32 {
        self.compress_ratios.get(layer).copied().unwrap_or(0)
    }
}

#[derive(Debug, Clone)]
pub struct MtpHyperParams {
    pub architecture: String,
    pub expert_format: String,
    pub has_fc_embedding: bool,
    pub has_indexer: bool,
}

impl MtpHyperParams {
    pub fn from_gguf(gguf: &GgufModelSet) -> Result<Self, GgufError> {
        let architecture = gguf
            .req_meta("general.architecture")?
            .as_str()
            .unwrap_or("qwen4exp-mtp")
            .to_owned();
        // Support both `airig.mtp.expert_format` and existing `q2_0` MTP GGUF headers.
        let expert_format = gguf
            .meta("airig.mtp.expert_format")
            .or_else(|| gguf.meta("strata.mtp.expert_format"))
            .and_then(|m| m.as_str())
            .unwrap_or("q2_0")
            .to_owned();
        Ok(Self {
            architecture,
            expert_format,
            has_fc_embedding: gguf.tensor("mtp.fc_embedding.weight").is_some(),
            has_indexer: gguf
                .tensor("mtp.layers.0.self_attn.indexer.index_qk_proj.weight")
                .is_some(),
        })
    }
}
