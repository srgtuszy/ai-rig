use crate::common::{ModelError, ReapLayerProfile};
use crate::deepseek41::{DeepSeekV41Checkpoint, DeepSeekV41Engine};
use crate::glm5next::Glm5NextEngine;
use crate::qwen4exp::{
    BatchPrefillReq, EngineConfig, EngineStats, GenerationStats, Qwen4ExpEngine, SamplingParams,
    SwarmStepItem, SwarmStepOutput,
};
use crate::vision::{EncodedImageEmbeddings, PromptMediaSpan};
use airig_cpu::ExpertRankEntry;
use airig_gguf::{BpeTokenizer, GgufFile, MmprojHyperParams};
use airig_grammar::{CompiledGrammar, VocabBytes};
use airig_scheduler::MediaSpanMeta;
use std::path::Path;
use std::sync::Arc;

pub enum EngineCheckpoint {
    Qwen4Exp(airig_scheduler::RecurrentCheckpoint),
    Glm5Next(airig_scheduler::MlaRecurrentCheckpoint),
    DeepSeekV41(DeepSeekV41Checkpoint),
}

pub enum EngineBackend {
    Qwen4Exp(Box<Qwen4ExpEngine>),
    Glm5Next(Box<Glm5NextEngine>),
    DeepSeekV41(Box<DeepSeekV41Engine>),
}

impl From<DeepSeekV41Engine> for EngineBackend {
    fn from(engine: DeepSeekV41Engine) -> Self {
        Self::DeepSeekV41(Box::new(engine))
    }
}

impl From<Qwen4ExpEngine> for EngineBackend {
    fn from(engine: Qwen4ExpEngine) -> Self {
        Self::Qwen4Exp(Box::new(engine))
    }
}

impl From<Glm5NextEngine> for EngineBackend {
    fn from(engine: Glm5NextEngine) -> Self {
        Self::Glm5Next(Box::new(engine))
    }
}

impl EngineBackend {
    /// Auto-detect `general.architecture` from `cfg.model_shards[0]` and load the corresponding backend.
    pub fn load(cfg: EngineConfig) -> Result<Self, ModelError> {
        airig_cpu::unpin_host_dispatch_thread();
        let Some(first_shard) = cfg.model_shards.first() else {
            return Err(ModelError::Format("no model shards specified".into()));
        };
        let gf = GgufFile::open(first_shard)?;
        let arch = gf
            .metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("qwen4exp");
        if matches!(arch, "glm5-next" | "glm5_next" | "glm_moe_dsa" | "glm5_dsa") {
            Ok(Self::Glm5Next(Box::new(Glm5NextEngine::load(cfg)?)))
        } else if arch == "deepseek41" {
            Ok(Self::DeepSeekV41(Box::new(DeepSeekV41Engine::load(cfg)?)))
        } else {
            Ok(Self::Qwen4Exp(Box::new(Qwen4ExpEngine::load(cfg)?)))
        }
    }

    #[inline]
    pub fn is_deepseek41(&self) -> bool {
        matches!(self, Self::DeepSeekV41(_))
    }

    #[inline]
    pub fn is_glm5(&self) -> bool {
        matches!(self, Self::Glm5Next(_))
    }

    #[inline]
    pub fn is_qwen4(&self) -> bool {
        matches!(
            self,
            Self::Qwen4Exp(e) if e.hp.nextn_predict_layers > 0 || e.hp.block_count == 40
        )
    }

    pub fn arch_name(&self) -> &str {
        match self {
            Self::Qwen4Exp(e) => &e.hp.architecture,
            Self::Glm5Next(e) => &e.hp.architecture,
            Self::DeepSeekV41(_) => "deepseek41",
        }
    }

    pub fn tokenizer(&self) -> &BpeTokenizer {
        match self {
            Self::Qwen4Exp(e) => &e.tokenizer,
            Self::Glm5Next(e) => &e.tokenizer,
            Self::DeepSeekV41(e) => &e.tokenizer,
        }
    }

    pub fn vocab_bytes(&self) -> &VocabBytes {
        match self {
            Self::Qwen4Exp(e) => &e.vocab_bytes,
            Self::Glm5Next(e) => &e.vocab_bytes,
            Self::DeepSeekV41(e) => &e.vocab_bytes,
        }
    }

    pub fn cpu_workers(&self) -> usize {
        match self {
            Self::Qwen4Exp(e) => e.cpu_pool.num_workers(),
            Self::Glm5Next(e) => e.cpu_pool.num_workers(),
            Self::DeepSeekV41(e) => e.cpu_pool.num_workers(),
        }
    }

    pub fn vocab_size(&self) -> usize {
        match self {
            Self::Qwen4Exp(e) => e.hp.vocab_size,
            Self::Glm5Next(e) => e.hp.vocab_size,
            Self::DeepSeekV41(e) => e.vocab_size,
        }
    }

    pub fn block_count(&self) -> usize {
        match self {
            Self::Qwen4Exp(e) => e.hp.block_count,
            Self::Glm5Next(e) => e.hp.block_count,
            Self::DeepSeekV41(e) => e.hp.n_layer,
        }
    }

    pub fn default_spec_k(&self) -> usize {
        match self {
            Self::Qwen4Exp(e) => e.default_spec_k(),
            Self::Glm5Next(e) => e.default_spec_k(),
            Self::DeepSeekV41(e) => e.default_spec_k(),
        }
    }

    pub fn max_chunk_tokens(&self) -> usize {
        match self {
            Self::Qwen4Exp(e) => e.max_chunk_tokens(),
            Self::Glm5Next(e) => e.max_chunk_tokens(),
            Self::DeepSeekV41(e) => e.max_chunk_tokens(),
        }
    }

    pub fn stats(&self) -> EngineStats {
        match self {
            Self::Qwen4Exp(e) => e.stats(),
            Self::Glm5Next(e) => e.stats(),
            Self::DeepSeekV41(e) => e.stats(),
        }
    }

    pub fn stats_cached(&self) -> EngineStats {
        match self {
            Self::Qwen4Exp(e) => e.stats_cached(),
            Self::Glm5Next(e) => e.stats_cached(),
            Self::DeepSeekV41(e) => e.stats_cached(),
        }
    }

    pub fn quant_attestation(&self) -> airig_trace::QuantIntegrityAttestation {
        match self {
            Self::Qwen4Exp(e) => e.quant_attestation(),
            Self::Glm5Next(e) => e.quant_attestation(),
            Self::DeepSeekV41(e) => e.quant_attestation(),
        }
    }

    pub fn snapshot_cpu_cores(&self) -> Vec<airig_trace::CoreUtilization> {
        match self {
            Self::Qwen4Exp(e) => e.cpu_pool.snapshot_core_counters(),
            Self::Glm5Next(e) => e.cpu_pool.snapshot_core_counters(),
            Self::DeepSeekV41(e) => e.cpu_pool.snapshot_core_counters(),
        }
    }

    pub fn bind_hip_thread(&self) -> Result<(), ModelError> {
        match self {
            Self::Qwen4Exp(e) => e.hip.bind_thread().map_err(ModelError::from),
            Self::Glm5Next(e) => e.hip.bind_thread().map_err(ModelError::from),
            Self::DeepSeekV41(e) => e.hip.bind_thread().map_err(ModelError::from),
        }
    }

    pub fn disk_cache_signature(&self) -> [u64; 6] {
        match self {
            Self::Qwen4Exp(e) => {
                let gdn_b = e
                    .state_pool
                    .recr_slots
                    .first()
                    .map_or(0, |r| r.gdn_states.byte_len());
                let conv_b = e
                    .state_pool
                    .recr_slots
                    .first()
                    .map_or(0, |r| r.conv_states.byte_len());
                [
                    (e.hp.vocab_size as u64) ^ ((e.hp.total_routed_experts() as u64) << 32),
                    e.hp.block_count as u64,
                    e.state_pool.page_size as u64,
                    (e.state_pool.n_attn_layers as u64)
                        ^ (if e.state_pool.any_qsa {
                            0x5153_4134_u64
                        } else {
                            0
                        }),
                    gdn_b as u64,
                    (conv_b as u64) ^ e.lora.active_hash64(),
                ]
            }
            Self::Glm5Next(e) => {
                let kda_b = e
                    .state_pool
                    .recr_slots
                    .first()
                    .map_or(0, |r| r.kda_states.byte_len());
                let conv_b = e
                    .state_pool
                    .recr_slots
                    .first()
                    .map_or(0, |r| r.conv_states.byte_len());
                [
                    (e.hp.vocab_size as u64) ^ ((e.hp.total_trunk_routed_experts() as u64) << 32),
                    (e.hp.block_count as u64) ^ 0x676c_6d35,
                    e.state_pool.page_size as u64,
                    e.state_pool.n_mla_layers as u64,
                    kda_b as u64,
                    (conv_b as u64) ^ e.lora.active_hash64(),
                ]
            }
            Self::DeepSeekV41(e) => [
                (e.vocab_size as u64) ^ (((e.hp.n_layer * e.hp.n_expert) as u64) << 32),
                (e.hp.n_layer as u64) ^ 0x6473_7634_31_u64,
                16u64,
                e.hp.kv_source_layers.len() as u64,
                e.total_pages() as u64,
                e.lora.active_hash64(),
            ],
        }
    }

    pub fn used_pages(&self) -> usize {
        match self {
            Self::Qwen4Exp(e) => e.state_pool.used_pages(),
            Self::Glm5Next(e) => e.state_pool.used_pages(),
            Self::DeepSeekV41(e) => e.used_pages(),
        }
    }

    pub fn total_pages(&self) -> usize {
        match self {
            Self::Qwen4Exp(e) => e.state_pool.num_pages,
            Self::Glm5Next(e) => e.state_pool.num_pages,
            Self::DeepSeekV41(e) => e.total_pages(),
        }
    }

    pub fn min_free_pages(&self) -> usize {
        match self {
            Self::Qwen4Exp(e) => e.state_pool.min_free_pages(),
            Self::Glm5Next(e) => e.state_pool.min_free_pages(),
            Self::DeepSeekV41(e) => e.min_free_pages(),
        }
    }

    pub fn active_sessions(&self) -> usize {
        match self {
            Self::Qwen4Exp(e) => e.state_pool.active_sessions(),
            Self::Glm5Next(e) => e.state_pool.active_sessions(),
            Self::DeepSeekV41(e) => e.active_sessions(),
        }
    }

    pub fn free_recr_slots(&self) -> usize {
        match self {
            Self::Qwen4Exp(e) => e.state_pool.free_recr_slots(),
            Self::Glm5Next(e) => e.state_pool.free_recr_slots(),
            Self::DeepSeekV41(e) => e.free_recr_slots(),
        }
    }

    pub fn max_recr_slots(&self) -> usize {
        match self {
            Self::Qwen4Exp(e) => e.state_pool.recr_slots.len(),
            Self::Glm5Next(e) => e.state_pool.recr_slots.len(),
            Self::DeepSeekV41(e) => e.max_recr_slots(),
        }
    }

    pub fn capture_checkpoint(&self, session_id: &str) -> Result<EngineCheckpoint, ModelError> {
        match self {
            Self::Qwen4Exp(e) => e
                .state_pool
                .capture_checkpoint(session_id, &e.stream)
                .map(EngineCheckpoint::Qwen4Exp)
                .map_err(ModelError::from),
            Self::Glm5Next(e) => e
                .state_pool
                .capture_checkpoint(session_id, &e.stream)
                .map(EngineCheckpoint::Glm5Next)
                .map_err(ModelError::from),
            Self::DeepSeekV41(e) => e
                .capture_checkpoint(session_id)
                .map(EngineCheckpoint::DeepSeekV41),
        }
    }

    pub fn restore_checkpoint(
        &mut self,
        session_id: &str,
        ckpt: &EngineCheckpoint,
    ) -> Result<(), ModelError> {
        match (self, ckpt) {
            (Self::Qwen4Exp(e), EngineCheckpoint::Qwen4Exp(c)) => e
                .state_pool
                .restore_checkpoint(session_id, c, &e.stream)
                .map_err(ModelError::from),
            (Self::Glm5Next(e), EngineCheckpoint::Glm5Next(c)) => e
                .state_pool
                .restore_checkpoint(session_id, c, &e.stream)
                .map_err(ModelError::from),
            (Self::DeepSeekV41(e), EngineCheckpoint::DeepSeekV41(c)) => {
                e.restore_checkpoint(session_id, c)
            }
            _ => Err(ModelError::Format(
                "EngineCheckpoint variant mismatch".to_owned(),
            )),
        }
    }

    pub fn session_ids(&self) -> Vec<String> {
        match self {
            Self::Qwen4Exp(e) => e.state_pool.session_ids(),
            Self::Glm5Next(e) => e.state_pool.session_ids(),
            Self::DeepSeekV41(e) => e.session_ids(),
        }
    }

    pub fn session_tokens(&self, id: &str) -> Option<&[u32]> {
        match self {
            Self::Qwen4Exp(e) => e.state_pool.get_session(id).map(|s| s.tokens.as_slice()),
            Self::Glm5Next(e) => e.state_pool.get_session(id).map(|s| s.tokens.as_slice()),
            Self::DeepSeekV41(e) => e.session_tokens(id),
        }
    }

    #[inline]
    pub fn has_vision(&self) -> bool {
        match self {
            Self::Qwen4Exp(e) => e.has_vision(),
            Self::Glm5Next(_) => false,
            Self::DeepSeekV41(e) => e.has_vision(),
        }
    }

    #[inline]
    pub fn vision_hparams(&self) -> Option<&MmprojHyperParams> {
        match self {
            Self::Qwen4Exp(e) => e.vision_hparams(),
            Self::Glm5Next(_) => None,
            Self::DeepSeekV41(e) => e.vision_hparams(),
        }
    }

    #[inline]
    pub fn session_media_spans(&self, id: &str) -> &[MediaSpanMeta] {
        match self {
            Self::Qwen4Exp(e) => e.session_media_spans(id),
            Self::Glm5Next(_) => &[],
            Self::DeepSeekV41(e) => e.session_media_spans(id),
        }
    }

    pub fn encode_vision_image(
        &mut self,
        img: &airig_media::RgbImageU8,
    ) -> Result<Arc<EncodedImageEmbeddings>, ModelError> {
        match self {
            Self::Qwen4Exp(e) => e.encode_vision_image(img),
            Self::Glm5Next(_) => Err(ModelError::Format(
                "Vision mmproj is not supported on Glm5NextEngine".into(),
            )),
            Self::DeepSeekV41(e) => e.encode_vision_image(img),
        }
    }

    pub fn fork_session(&mut self, parent_id: &str, child_id: &str) -> Result<u64, ModelError> {
        match self {
            Self::Qwen4Exp(e) => e
                .state_pool
                .fork_session(parent_id, child_id, &e.stream)
                .map_err(ModelError::from),
            Self::Glm5Next(e) => e
                .state_pool
                .fork_session(parent_id, child_id, &e.stream)
                .map_err(ModelError::from),
            Self::DeepSeekV41(e) => e.fork_session(parent_id, child_id),
        }
    }

    pub fn release_session(&mut self, id: &str) {
        match self {
            Self::Qwen4Exp(e) => e.state_pool.release_session(id),
            Self::Glm5Next(e) => e.state_pool.release_session(id),
            Self::DeepSeekV41(e) => e.release_session(id),
        }
    }

    pub fn save_session_to_file(&self, session_id: &str, path: &Path) -> Result<(), ModelError> {
        match self {
            Self::Qwen4Exp(e) => e
                .state_pool
                .save_session_to_file(session_id, path, &e.stream)
                .map(|_| ())
                .map_err(ModelError::from),
            Self::Glm5Next(e) => e
                .state_pool
                .save_session_to_file(session_id, path, &e.stream)
                .map(|_| ())
                .map_err(ModelError::from),
            Self::DeepSeekV41(e) => e.save_session_to_file(session_id, path),
        }
    }

    pub fn load_session_from_file(&mut self, session_id: &str, path: &Path) -> Result<(), ModelError> {
        match self {
            Self::Qwen4Exp(e) => e
                .state_pool
                .load_session_from_file(session_id, path, &e.stream)
                .map(|_| ())
                .map_err(ModelError::from),
            Self::Glm5Next(e) => e
                .state_pool
                .load_session_from_file(session_id, path, &e.stream)
                .map(|_| ())
                .map_err(ModelError::from),
            Self::DeepSeekV41(e) => e.load_session_from_file(session_id, path),
        }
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

    pub fn prefill_session_cancellable(
        &mut self,
        session_id: &str,
        prompt_tokens: &[u32],
        reset_session: bool,
        params: &SamplingParams,
        grammar: Option<&mut CompiledGrammar>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<(u32, f64), ModelError> {
        match self {
            Self::Qwen4Exp(e) => e.prefill_session_cancellable(
                session_id,
                prompt_tokens,
                reset_session,
                params,
                grammar,
                cancel,
            ),
            Self::Glm5Next(e) => e.prefill_session_cancellable(
                session_id,
                prompt_tokens,
                reset_session,
                params,
                grammar,
                cancel,
            ),
            Self::DeepSeekV41(e) => e.prefill_session_cancellable(
                session_id,
                prompt_tokens,
                reset_session,
                params,
                grammar,
                cancel,
            ),
        }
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
        match self {
            Self::Qwen4Exp(e) => e.prefill_session_multimodal_cancellable(
                session_id,
                prompt_tokens,
                media_spans,
                reset_session,
                params,
                grammar,
                cancel,
            ),
            Self::Glm5Next(_) => Err(ModelError::Format(
                "Multimodal prefill is not supported on Glm5NextEngine".into(),
            )),
            Self::DeepSeekV41(e) => e.prefill_session_multimodal_cancellable(
                session_id,
                prompt_tokens,
                media_spans,
                reset_session,
                params,
                grammar,
                cancel,
            ),
        }
    }

    pub fn prefill_sessions_batch(
        &mut self,
        reqs: &mut [BatchPrefillReq<'_>],
    ) -> Result<(Vec<u32>, f64), ModelError> {
        match self {
            Self::Qwen4Exp(e) => e.prefill_sessions_batch(reqs),
            Self::Glm5Next(e) => e.prefill_sessions_batch(reqs),
            Self::DeepSeekV41(e) => e.prefill_sessions_batch(reqs),
        }
    }

    pub fn step_swarm_batch(
        &mut self,
        items: &mut [SwarmStepItem<'_>],
    ) -> Result<Vec<SwarmStepOutput>, ModelError> {
        match self {
            Self::Qwen4Exp(e) => e.step_swarm_batch(items),
            Self::Glm5Next(e) => e.step_swarm_batch(items),
            Self::DeepSeekV41(e) => e.step_swarm_batch(items),
        }
    }

    pub fn generate(
        &mut self,
        session_id: &str,
        prompt_tokens: &[u32],
        reset_session: bool,
        params: &SamplingParams,
        grammar: Option<&mut CompiledGrammar>,
    ) -> Result<(String, Vec<u32>, GenerationStats), ModelError> {
        match self {
            Self::Qwen4Exp(e) => {
                e.generate(session_id, prompt_tokens, reset_session, params, grammar)
            }
            Self::Glm5Next(e) => {
                e.generate(session_id, prompt_tokens, reset_session, params, grammar)
            }
            Self::DeepSeekV41(e) => {
                e.generate(session_id, prompt_tokens, reset_session, params, grammar)
            }
        }
    }

    pub fn save_calibrated_expert_ranks(
        &mut self,
        out_path: &Path,
        corpus: &[&str],
    ) -> Result<Vec<ExpertRankEntry>, ModelError> {
        match self {
            Self::Qwen4Exp(e) => e.save_calibrated_expert_ranks(out_path, corpus),
            Self::Glm5Next(e) => e.save_calibrated_expert_ranks(out_path, corpus),
            Self::DeepSeekV41(e) => e.save_calibrated_expert_ranks(out_path, corpus),
        }
    }

    pub fn profile_reap_saliency(
        &mut self,
        domain_corpus: &[&str],
        think_corpus: &[&str],
    ) -> Result<Vec<ReapLayerProfile>, ModelError> {
        match self {
            Self::Qwen4Exp(e) => e.profile_reap_saliency(domain_corpus, think_corpus),
            Self::Glm5Next(e) => e.profile_reap_saliency(domain_corpus, think_corpus),
            Self::DeepSeekV41(e) => e.profile_reap_saliency(domain_corpus, think_corpus),
        }
    }

    pub fn compact_to_orig(&self) -> &[u32] {
        match self {
            Self::Qwen4Exp(e) => e.compact_to_orig(),
            Self::Glm5Next(e) => e.compact_to_orig(),
            Self::DeepSeekV41(e) => e.compact_to_orig(),
        }
    }

    pub fn eval_tail_logits(
        &mut self,
        tokens: &[u32],
        n_out: usize,
    ) -> Result<Vec<f32>, ModelError> {
        match self {
            Self::Qwen4Exp(e) => e.eval_tail_logits(tokens, n_out),
            Self::Glm5Next(e) => e.eval_tail_logits(tokens, n_out),
            Self::DeepSeekV41(e) => e.eval_tail_logits(tokens, n_out),
        }
    }

    pub fn active_adapter_hash64(&self) -> u64 {
        match self {
            Self::Qwen4Exp(e) => e.lora.active_hash64(),
            Self::Glm5Next(e) => e.lora.active_hash64(),
            Self::DeepSeekV41(e) => e.lora.active_hash64(),
        }
    }

    pub fn last_radix_disk_hit_tokens(&self) -> usize {
        match self {
            Self::DeepSeekV41(e) => e.last_radix_disk_hit_tokens(),
            Self::Qwen4Exp(_) | Self::Glm5Next(_) => 0,
        }
    }

    pub fn active_adapter_name(&self) -> Option<&str> {
        match self {
            Self::Qwen4Exp(e) => e.lora.active().map(|a| a.name.as_str()),
            Self::Glm5Next(e) => e.lora.active().map(|a| a.name.as_str()),
            Self::DeepSeekV41(e) => e.lora.active().map(|a| a.name.as_str()),
        }
    }

    pub fn clear_active_adapter(&mut self) {
        match self {
            Self::Qwen4Exp(e) => e.lora.clear_active(),
            Self::Glm5Next(e) => e.lora.clear_active(),
            Self::DeepSeekV41(e) => e.lora.clear_active(),
        }
    }

    pub fn load_and_activate_adapter(
        &mut self,
        key: &str,
        path: &Path,
    ) -> Result<u64, ModelError> {
        match self {
            Self::Qwen4Exp(e) => {
                let a = e.lora.load_and_activate(key, path, e.hp.block_count, &e.stream)?;
                Ok(a.hash64)
            }
            Self::Glm5Next(e) => {
                let a = e
                    .lora
                    .load_and_activate(key, path, e.hp.trunk_block_count, &e.stream)?;
                Ok(a.hash64)
            }
            Self::DeepSeekV41(e) => {
                let a = e
                    .lora
                    .load_and_activate(key, path, e.hp.n_layer, &e.stream)?;
                Ok(a.hash64)
            }
        }
    }
}
