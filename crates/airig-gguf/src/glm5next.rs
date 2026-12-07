use crate::gguf::{GgufError, GgufModelSet, MetaValue};

#[derive(Debug, Clone)]
pub struct Glm5NextHyperParams {
    pub architecture: String,
    pub block_count: usize,
    pub nextn_predict_layers: usize,
    pub trunk_block_count: usize,
    pub leading_dense_block_count: usize,
    pub context_length: usize,
    pub n_embd: usize,
    pub n_ff_dense: usize,
    pub vocab_size: usize,
    pub n_head: usize,
    pub head_count_kv: Vec<i32>,
    pub rms_eps: f32,
    pub ln_eps: f32,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub key_length_mla: usize,
    pub value_length_mla: usize,
    pub rope_dim_count: usize,
    pub rope_freq_base: f32,
    pub rope_interleave: bool,
    pub ssm_conv_kernel: usize,
    pub kda_head_dim: usize,
    pub kda_gate_lower_bound: f32,
    pub indexer_n_head: usize,
    pub indexer_head_size: usize,
    pub indexer_top_k: usize,
    pub indexer_kpool: usize,
    pub indexer_select_tail: bool,
    pub index_share_mtp: bool,
    pub is_indexer_full: Vec<bool>,
    pub hc_count: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub expert_shared_count: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    pub expert_weights_scale: f32,
    pub expert_weights_norm: bool,
    pub expert_gating_func: u32,
    pub swiglu_clamp_exp: Vec<f32>,
    pub swiglu_clamp_shexp: Vec<f32>,
    pub layer_expert_counts: Vec<usize>,
    pub compact_to_orig: Vec<u32>,
}

fn meta_bool(v: &MetaValue) -> Option<bool> {
    v.as_bool().or_else(|| v.as_u32().map(|x| x != 0))
}

impl Glm5NextHyperParams {
    pub fn from_gguf(gguf: &GgufModelSet) -> Result<Self, GgufError> {
        let arch = gguf
            .req_meta("general.architecture")?
            .as_str()
            .unwrap_or("glm5-next")
            .to_owned();
        let p = &arch;

        let req_u32 = |suf: &str| -> Result<usize, GgufError> {
            let key = format!("{p}.{suf}");
            gguf.req_meta(&key)?
                .as_u32()
                .map(|v| v as usize)
                .ok_or(GgufError::MissingMeta(key))
        };
        let opt_u32 = |sufs: &[&str], default: usize| -> usize {
            for suf in sufs {
                let key = format!("{p}.{suf}");
                if let Some(m) = gguf.meta(&key) {
                    if let Some(v) = m.as_u32() {
                        return v as usize;
                    }
                    if let Some(arr) = m.as_u32_vec()
                        && let Some(&first) = arr.first()
                    {
                        return first as usize;
                    }
                }
            }
            default
        };
        let opt_f32 = |sufs: &[&str], default: f32| -> f32 {
            for suf in sufs {
                let key = format!("{p}.{suf}");
                if let Some(v) = gguf.meta(&key).and_then(|m| m.as_f32()) {
                    return v;
                }
            }
            default
        };
        let opt_bool = |sufs: &[&str], default: bool| -> bool {
            for suf in sufs {
                let key = format!("{p}.{suf}");
                if let Some(v) = gguf.meta(&key).and_then(meta_bool) {
                    return v;
                }
            }
            default
        };

        let block_count = req_u32("block_count")?;
        let nextn_predict_layers = opt_u32(&["nextn_predict_layers"], 0);
        let trunk_block_count = block_count.saturating_sub(nextn_predict_layers);
        let leading_dense_block_count = opt_u32(&["leading_dense_block_count"], 3);
        let context_length = req_u32("context_length")?;
        let n_embd = req_u32("embedding_length")?;
        let n_ff_dense = opt_u32(&["feed_forward_length"], 12288);

        let vocab_size = match gguf.meta(&format!("{p}.vocab_size")).and_then(|m| m.as_u32()) {
            Some(v) => v as usize,
            None => gguf.req_tensor("token_embd.weight")?.desc.ne1(),
        };

        let n_head = req_u32("attention.head_count")?;
        let is_dsa_arch = matches!(arch.as_str(), "glm_moe_dsa" | "glm5_dsa" | "deepseek2");
        let head_count_kv = {
            let key = format!("{p}.attention.head_count_kv");
            if let Some(m) = gguf.meta(&key) {
                if let Some(v) = m.as_i32_vec() {
                    v
                } else if let Some(v) = m.as_u32_vec() {
                    v.into_iter().map(|x| x as i32).collect()
                } else if let Some(s) = m.as_u32() {
                    vec![s as i32; block_count]
                } else {
                    return Err(GgufError::MissingMeta(key));
                }
            } else if is_dsa_arch {
                vec![1; block_count]
            } else {
                return Err(GgufError::MissingMeta(key));
            }
        };

        let rms_eps = opt_f32(&["attention.layer_norm_rms_epsilon"], 1e-5);
        let ln_eps = opt_f32(&["attention.layer_norm_epsilon"], 1e-6);

        let q_lora_rank = req_u32("attention.q_lora_rank")?;
        let kv_lora_rank = req_u32("attention.kv_lora_rank")?;
        let key_length_mla = opt_u32(&["attention.key_length_mla"], 256);
        let value_length_mla = opt_u32(&["attention.value_length_mla"], 256);
        let rope_dim_count = opt_u32(
            &["rope.dimension_count", "attention.qk_rope_head_dim"],
            if is_dsa_arch { 64 } else { 0 },
        );
        let rope_freq_base = opt_f32(&["rope.freq_base"], 8_000_000.0);
        let rope_interleave = opt_bool(
            &["rope.interleave", "attention.indexer.rope_interleave"],
            true,
        );

        let ssm_conv_kernel = opt_u32(&["ssm.conv_kernel"], 4);
        let kda_head_dim = opt_u32(&["kda.head_dim"], 128);
        let kda_gate_lower_bound = opt_f32(&["kda.gate_lower_bound", "ssm.gate_lower_bound"], -5.0);

        let indexer_n_head = opt_u32(&["attention.indexer.head_count"], 32);
        let indexer_head_size = opt_u32(&["attention.indexer.key_length"], 128);
        let indexer_top_k = opt_u32(&["attention.indexer.top_k"], 2048);
        let indexer_kpool = opt_u32(
            &["attention.indexer.kpool"],
            if is_dsa_arch { 1 } else { 4 },
        )
        .max(1);
        let indexer_select_tail = opt_bool(&["attention.indexer.kpool_select_tail"], !is_dsa_arch);
        let index_share_mtp = opt_bool(&["attention.indexer.index_share_mtp"], true);

        let is_indexer_full = if let Some(m) = gguf.meta(&format!("{p}.attention.indexer_types")) {
            if let Some(arr) = m.as_u32_vec() {
                arr.into_iter().map(|x| x != 0).collect()
            } else if let Some(arr) = m.as_str_vec() {
                arr.into_iter()
                    .map(|s| !s.eq_ignore_ascii_case("shared"))
                    .collect()
            } else {
                vec![true; block_count]
            }
        } else {
            vec![true; block_count]
        };

        let hc_count = opt_u32(
            &["hyper_connection.count", "attention.hc.mult"],
            if is_dsa_arch { 1 } else { 4 },
        )
        .max(1);
        let hc_sinkhorn_iters = opt_u32(
            &[
                "hyper_connection.sinkhorn_iterations",
                "attention.hc.sinkhorn_iters",
            ],
            20,
        );
        let hc_eps = opt_f32(&["hyper_connection.epsilon", "attention.hc.eps"], 1e-6);

        let meta_expert_count = req_u32("expert_count")?;
        let mut layer_expert_counts = if let Some(arr) = gguf
            .meta("airig.moe.expert_counts")
            .and_then(|m| m.as_u32_vec())
        {
            arr.into_iter().map(|x| x as usize).collect::<Vec<_>>()
        } else {
            (0..block_count)
                .map(|il| {
                    if il < leading_dense_block_count {
                        0
                    } else {
                        gguf.tensor(&format!("blk.{il}.ffn_gate_inp.weight"))
                            .map(|t| t.desc.ne1())
                            .unwrap_or(meta_expert_count)
                    }
                })
                .collect()
        };
        if layer_expert_counts.len() < block_count {
            layer_expert_counts.resize(block_count, meta_expert_count);
        }
        let expert_count = layer_expert_counts[leading_dense_block_count..trunk_block_count]
            .iter()
            .copied()
            .max()
            .unwrap_or(meta_expert_count)
            .max(1);

        let compact_to_orig = gguf
            .meta("airig.vocab.compact_to_orig")
            .and_then(|m| m.as_u32_vec())
            .unwrap_or_default();

        let expert_used_count = req_u32("expert_used_count")?;
        let expert_shared_count = opt_u32(&["expert_shared_count"], 1);
        let n_ff_exp = opt_u32(&["expert_feed_forward_length"], 2048);
        let n_ff_shexp = opt_u32(
            &["expert_shared_feed_forward_length"],
            n_ff_exp * expert_shared_count,
        );
        let expert_weights_scale = opt_f32(&["expert_weights_scale"], 2.5);
        let expert_weights_norm = opt_bool(&["expert_weights_norm"], true);
        let expert_gating_func = opt_u32(&["expert_gating_func"], 2) as u32;

        let default_clamp = opt_f32(&["swiglu_limit"], if is_dsa_arch { 1.0e9 } else { 10.0 });
        let parse_clamp_arr = |suf: &str, fallback: Vec<f32>| -> Vec<f32> {
            let key = format!("{p}.{suf}");
            if let Some(m) = gguf.meta(&key) {
                if let Some(mut v) = m.as_f32_vec() {
                    if v.len() < block_count {
                        let fill = *v.last().unwrap_or(&default_clamp);
                        v.resize(block_count, fill);
                    }
                    return v;
                }
                if let Some(s) = m.as_f32() {
                    return vec![s; block_count];
                }
            }
            fallback
        };
        let swiglu_clamp_exp = parse_clamp_arr("swiglu_clamp_exp", vec![default_clamp; block_count]);
        let swiglu_clamp_shexp = parse_clamp_arr("swiglu_clamp_shexp", swiglu_clamp_exp.clone());

        Ok(Self {
            architecture: arch,
            block_count,
            nextn_predict_layers,
            trunk_block_count,
            leading_dense_block_count,
            context_length,
            n_embd,
            n_ff_dense,
            vocab_size,
            n_head,
            head_count_kv,
            rms_eps,
            ln_eps,
            q_lora_rank,
            kv_lora_rank,
            key_length_mla,
            value_length_mla,
            rope_dim_count,
            rope_freq_base,
            rope_interleave,
            ssm_conv_kernel,
            kda_head_dim,
            kda_gate_lower_bound,
            indexer_n_head,
            indexer_head_size,
            indexer_top_k,
            indexer_kpool,
            indexer_select_tail,
            index_share_mtp,
            is_indexer_full,
            hc_count,
            hc_sinkhorn_iters,
            hc_eps,
            expert_count,
            expert_used_count,
            expert_shared_count,
            n_ff_exp,
            n_ff_shexp,
            expert_weights_scale,
            expert_weights_norm,
            expert_gating_func,
            swiglu_clamp_exp,
            swiglu_clamp_shexp,
            layer_expert_counts,
            compact_to_orig,
        })
    }

    #[inline]
    pub fn layer_expert_count(&self, il: usize) -> usize {
        if il < self.leading_dense_block_count {
            0
        } else {
            self.layer_expert_counts
                .get(il)
                .copied()
                .unwrap_or(self.expert_count)
        }
    }

    pub fn total_trunk_routed_experts(&self) -> usize {
        (self.leading_dense_block_count..self.trunk_block_count)
            .map(|il| self.layer_expert_count(il))
            .sum()
    }

    #[inline]
    pub fn is_kda_layer(&self, il: usize) -> bool {
        self.head_count_kv.get(il).copied().unwrap_or(0) == 0
    }

    #[inline]
    pub fn is_dense_ffn(&self, il: usize) -> bool {
        il < self.leading_dense_block_count
    }
}
