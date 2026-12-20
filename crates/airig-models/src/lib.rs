pub mod backend;
pub mod common;
pub mod deepseek41;
pub mod glm5next;
pub mod lora;
pub mod mtp;
pub mod qwen4exp;
pub mod spec_verify;
pub mod vision;

pub use backend::{EngineBackend, EngineCheckpoint};
pub use common::{ModelError, ReapLayerProfile};
pub use deepseek41::{DeepSeekV41Checkpoint, DeepSeekV41Engine, Dsv41CalibTapOut};
pub use glm5next::{
    Glm5NextEngine, GlmLayerHealSample, GlmStudentLayerEval, GlmTeacherHealCapture,
};
pub use lora::{GpuLoraAdapter, GpuLoraRegistry};
pub use qwen4exp::{
    BatchPrefillReq, EngineConfig, EngineStats, GenerationStats, Qwen4ExpEngine, SamplingParams,
    SwarmStepItem, SwarmStepOutput,
};
pub use vision::{
    EncodedImageEmbeddings, PromptMediaSpan, StreamedVisionEncoder, VisionScratchPools,
    overwrite_chunk_media_spans,
};
