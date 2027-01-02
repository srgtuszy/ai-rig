use crate::audio_router::LocalAudioRuntime;
use crate::auth::{PasskeyAuthStore, is_request_https};
use crate::config::{ColabCircuitBreaker, LocalModelConfig, SwarmConfig};
use crate::conversations::{ConversationRecord, LocalConversationStore};
use crate::dsv41_chat::{
    Dsv41PromptOptions, Dsv41StreamParser, extract_dsv41_options, format_dsv41_fork_delta,
    format_dsv41_prompt, format_dsv41_prompt_opens_think, format_dsv41_tail_messages,
};
use crate::glm_chat::{
    GlmPromptOptions, GlmStreamParser, append_glm5_generation_prompt, extract_glm_options,
    format_glm5_fork_delta, format_glm5_prompt, format_glm5_tail_messages,
};
use crate::media_router::{
    LocalFileStore, ingest_chat_messages, messages_need_media_ingest, parse_file_upload_request,
    resolve_delta_or_full_media_spans,
};
use crate::qwen_chat::{
    ParsedDelta, ParsedFullOutput, QwenPromptOptions, QwenStreamParser,
    canonical_assistant_output_digest, canonical_message_digest, canonical_tools_digest,
    detect_content_loop_with_exempt, detect_thinking_loop, extract_qwen_options_for_model,
    format_qwen4_fork_delta, format_qwen4_prompt, format_qwen4_tail_messages,
    format_qwen38_prompt, format_qwen38_tail_messages, is_rich_openai_request,
    is_think_quote_byte, render_message_text, sanitize_reasoning_text, tool_call_to_openai_json,
};
use crate::tls::{RouterStream, TlsRuntimeInfo, prepare_tls};
use crate::tools::{
    CustomToolDef, MAX_CONFIGURABLE_TOOL_ROUNDS, ToolRegistry, UNLIMITED_TOOL_ROUNDS_CEILING,
};
use crate::web_ui::{
    current_web_ui_version, infer_mime_type, resolve_web_asset, resolve_web_asset_for_host,
};
use airig_gguf::{ChatMessage, MmprojHyperParams, resolve_cache_home, resolve_data_home};
use airig_grammar::{CompiledGrammar, SchemaDfa};
use airig_media::RgbImageU8;
use airig_models::{
    BatchPrefillReq, EncodedImageEmbeddings, EngineBackend, EngineCheckpoint, EngineConfig,
    EngineStats, GenerationStats, ModelError, PromptMediaSpan, SamplingParams, SwarmStepItem,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet, VecDeque};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Mutex, Semaphore, broadcast, mpsc as tokio_mpsc, oneshot};

const MAX_ACTIVE_SLOTS: usize = 4;
const COALESCE_WINDOW: Duration = Duration::from_millis(5);
const IDLE_EVICT_TIMEOUT: Duration = Duration::from_secs(3600);
const IDLE_SWEEP_INTERVAL: Duration = Duration::from_secs(30);
const SYSCACHE_PREFIX: &str = "__syscache_";
const MAX_SYSCACHE_SLOTS: usize = 2;
const DEFAULT_DISK_CACHE_MB: u64 = 16 * 1024;
const HEADER_CAP_BYTES: usize = 256 * 1024;
const HEADER_READ_TIMEOUT: Duration = Duration::from_secs(15);
const DEFAULT_MAX_HTTP_BODY_MB: usize = 128;
const MEDIA_INGEST_CONCURRENCY: usize = 2;

struct DiskSessionCache {
    dir: PathBuf,
    max_bytes: u64,
}

impl DiskSessionCache {
    fn from_engine(eng: &EngineBackend) -> Self {
        let mb = std::env::var("AIRIG_DISK_CACHE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_DISK_CACHE_MB);
        let max_bytes = mb.saturating_mul(1024 * 1024);
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for v in eng.disk_cache_signature() {
            h ^= v;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        let dir = resolve_cache_home()
            .join("sessions")
            .join(format!("g_{h:016x}"));
        if max_bytes > 0 {
            let _ = std::fs::create_dir_all(&dir);
        }
        Self { dir, max_bytes }
    }

    fn file_path(&self, session_id: &str) -> PathBuf {
        let safe = !session_id.is_empty()
            && session_id.len() <= 80
            && session_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
        if safe {
            return self.dir.join(format!("{session_id}.airs"));
        }
        let mut hasher = Sha256::new();
        hasher.update(session_id.as_bytes());
        let digest = hasher.finalize();
        let mut hex = String::with_capacity(64);
        for b in digest {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{b:02x}");
        }
        if session_id.starts_with(SYSCACHE_PREFIX) {
            self.dir.join(format!("{SYSCACHE_PREFIX}{hex}.airs"))
        } else {
            self.dir.join(format!("sess_{hex}.airs"))
        }
    }

    fn has_session(&self, session_id: &str) -> bool {
        self.max_bytes > 0 && self.file_path(session_id).is_file()
    }

    fn spill_session(&self, eng: &EngineBackend, session_id: &str) {
        if self.max_bytes == 0 {
            return;
        }
        if !eng.session_tokens(session_id).is_some_and(|t| !t.is_empty()) {
            return;
        }
        let path = self.file_path(session_id);
        if eng.save_session_to_file(session_id, &path).is_ok() {
            self.enforce_budget();
        }
    }

    fn restore_file_as(&self, eng: &mut EngineBackend, disk_sid: &str, target_sid: &str) -> bool {
        if self.max_bytes == 0 {
            return false;
        }
        let path = self.file_path(disk_sid);
        if !path.is_file() {
            return false;
        }
        if eng.load_session_from_file(target_sid, &path).is_ok() {
            return true;
        }
        let _ = std::fs::remove_file(&path);
        false
    }

    fn remove_session(&self, session_id: &str) {
        if self.max_bytes > 0 {
            let _ = std::fs::remove_file(self.file_path(session_id));
        }
    }

    fn clear_user_sessions(&self) {
        if self.max_bytes == 0 {
            return;
        }
        let Ok(rd) = std::fs::read_dir(&self.dir) else {
            return;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.ends_with(".airs") && !name.starts_with(SYSCACHE_PREFIX) {
                let _ = std::fs::remove_file(p);
            }
        }
    }

    fn enforce_budget(&self) {
        if self.max_bytes == 0 {
            return;
        }
        let Ok(rd) = std::fs::read_dir(&self.dir) else {
            return;
        };
        let mut entries: Vec<(PathBuf, u64, u8, SystemTime)> = Vec::new();
        let mut total = 0u64;
        for entry in rd.flatten() {
            let p = entry.path();
            let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !name.ends_with(".airs") {
                continue;
            }
            if let Ok(meta) = entry.metadata() {
                let len = meta.len();
                let mtime = meta.modified().unwrap_or(UNIX_EPOCH);
                let is_sys = u8::from(name.starts_with(SYSCACHE_PREFIX));
                total = total.saturating_add(len);
                entries.push((p, len, is_sys, mtime));
            }
        }
        if total <= self.max_bytes {
            return;
        }
        entries.sort_by_key(|(_, _, is_sys, mtime)| (*is_sys, *mtime));
        for (p, len, _, _) in entries {
            if total <= self.max_bytes {
                break;
            }
            if std::fs::remove_file(&p).is_ok() {
                total = total.saturating_sub(len);
            }
        }
    }
}

pub struct RouterMetrics {
    pub requests_total: AtomicU64,
    pub tokens_generated_total: AtomicU64,
    pub forks_total: AtomicU64,
}

impl Default for RouterMetrics {
    fn default() -> Self {
        Self {
            requests_total: AtomicU64::new(0),
            tokens_generated_total: AtomicU64::new(0),
            forks_total: AtomicU64::new(0),
        }
    }
}

#[derive(Clone)]
pub struct TelemetrySnapshot {
    pub loaded_model: String,
    pub arch_name: String,
    pub is_glm5: bool,
    pub is_qwen4: bool,
    pub is_deepseek41: bool,
    pub active_adapter: Option<String>,
    pub swapping_to: Option<String>,
    pub estats: EngineStats,
    pub kv_pages_used: usize,
    pub kv_pages_total: usize,
    pub active_sessions: usize,
    pub max_recr_slots: usize,
    pub active_decode_slots: usize,
    pub cpu_pinned_workers: usize,
    pub default_spec_k: usize,
    pub vision_hp: Option<MmprojHyperParams>,
    pub quant: airig_trace::QuantIntegrityAttestation,
}

impl TelemetrySnapshot {
    fn from_engine(
        eng: &EngineBackend,
        loaded_model: &str,
        swapping_to: Option<String>,
        estats: EngineStats,
        active_decode_slots: usize,
    ) -> Self {
        Self {
            loaded_model: loaded_model.to_owned(),
            arch_name: eng.arch_name().to_owned(),
            is_glm5: eng.is_glm5(),
            is_qwen4: eng.is_qwen4(),
            is_deepseek41: eng.is_deepseek41(),
            active_adapter: eng.active_adapter_name().map(ToOwned::to_owned),
            swapping_to,
            estats,
            kv_pages_used: eng.used_pages(),
            kv_pages_total: eng.total_pages(),
            active_sessions: eng.active_sessions(),
            max_recr_slots: eng.max_recr_slots(),
            active_decode_slots,
            cpu_pinned_workers: eng.cpu_workers(),
            default_spec_k: eng.default_spec_k(),
            vision_hp: eng.vision_hparams().cloned(),
            quant: eng.quant_attestation(),
        }
    }
}

pub fn build_engine_config_for_model(base: &EngineConfig, m: &LocalModelConfig) -> EngineConfig {
    let mut cfg = base.clone();
    if !m.shards.is_empty() {
        cfg.model_shards = m.shards.iter().map(PathBuf::from).collect();
    }
    cfg.mtp_path = m.mtp_path.as_ref().map(PathBuf::from);
    if m.mmproj_path.is_some() {
        cfg.mmproj_path = m.mmproj_path.as_ref().map(PathBuf::from);
    }
    cfg.engram_path = m.engram_path.as_ref().map(PathBuf::from);
    cfg.expert_rank_path = m.expert_rank_path.as_ref().map(PathBuf::from);
    cfg.adapter_path = m.adapter_path.as_deref().and_then(|s| {
        let trimmed = s.trim();
        if trimmed.is_empty()
            || trimmed.eq_ignore_ascii_case("none")
            || trimmed.eq_ignore_ascii_case("base")
        {
            None
        } else {
            Some(resolve_adapter_path(trimmed).unwrap_or_else(|| PathBuf::from(trimmed)))
        }
    });
    if let Some(kv) = m.kv_pages {
        cfg.kv_pages = kv;
    }
    if let Some(rs) = m.recr_slots {
        cfg.recr_slots = rs;
    }
    if let Some(sk) = m.spec_k
        && base.enable_mtp
    {
        cfg.spec_k = sk;
        cfg.enable_mtp = sk > 0;
    }
    if let Some(smp) = m.spec_min_p {
        cfg.spec_min_p = smp;
    }
    cfg
}

fn can_fast_swap_adapter_only(cur: &EngineConfig, next: &EngineConfig) -> bool {
    !cur.model_shards.is_empty()
        && cur.model_shards == next.model_shards
        && cur.mtp_path == next.mtp_path
        && cur.mmproj_path == next.mmproj_path
        && cur.engram_path == next.engram_path
        && cur.expert_rank_path == next.expert_rank_path
        && cur.device_id == next.device_id
        && cur.kv_pages == next.kv_pages
        && cur.page_size == next.page_size
        && cur.recr_slots == next.recr_slots
        && cur.max_chunk_tokens == next.max_chunk_tokens
        && cur.vram_safety_margin_mb == next.vram_safety_margin_mb
        && cur.max_gpu_moe_layers == next.max_gpu_moe_layers
        && cur.enable_mtp == next.enable_mtp
        && cur.enable_vision == next.enable_vision
        && cur.spec_k == next.spec_k
        && (cur.spec_min_p - next.spec_min_p).abs() <= f32::EPSILON
        && cur.enable_qsa == next.enable_qsa
}

enum ChatStreamEvent {
    Delta(String),
    Finished {
        full_text: String,
        stats: GenerationStats,
        total_prompt_tokens: usize,
        cached_tokens: usize,
        stopped_by_eos: bool,
        trajectory_id: Option<String>,
    },
    Error(String),
}

#[derive(Clone)]
enum PromptInput {
    Legacy(Vec<ChatMessage>),
    RichQwen {
        messages: Vec<Value>,
        opts: QwenPromptOptions,
    },
    RichGlm {
        messages: Vec<Value>,
        opts: GlmPromptOptions,
    },
    RichDsv41 {
        messages: Vec<Value>,
        opts: Dsv41PromptOptions,
    },
}

struct ReleaseResult {
    released: Vec<String>,
    active_sessions: usize,
    kv_pages_used: usize,
}

struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

#[inline]
fn is_request_cancelled(
    cancel: &AtomicBool,
    event_tx: &tokio_mpsc::UnboundedSender<ChatStreamEvent>,
) -> bool {
    cancel.load(Ordering::Acquire) || event_tx.is_closed()
}

/// Resolves as soon as the remote TCP/TLS client closes (`FIN` -> `Ok(0)`) or resets (`Err(_)`)
/// the connection. Exposed `pub` for deterministic router integration tests.
pub async fn wait_client_disconnect(rd: &mut tokio::net::tcp::ReadHalf<'_>) {
    wait_client_disconnect_io(rd).await;
}

async fn wait_client_disconnect_io<R: AsyncRead + Unpin>(rd: &mut R) {
    let mut scratch = [0u8; 64];
    loop {
        match rd.read(&mut scratch).await {
            Ok(0) | Err(_) => return,
            Ok(_) => continue,
        }
    }
}

fn rollback_or_release_aborted(
    eng: &mut EngineBackend,
    last_used: &mut HashMap<String, Instant>,
    transcript_tracker: &mut HashMap<String, TrackedTranscript>,
    session_id: &str,
    ephemeral: bool,
    abort_ckpt: Option<(EngineCheckpoint, Option<TrackedTranscript>)>,
) {
    if ephemeral {
        eng.release_session(session_id);
        last_used.remove(session_id);
    } else if let Some((ckpt, prev_tr)) = abort_ckpt {
        let _ = eng.restore_checkpoint(session_id, &ckpt);
        if let Some(tr) = prev_tr {
            transcript_tracker.insert(session_id.to_owned(), tr);
        } else {
            transcript_tracker.remove(session_id);
        }
        last_used.insert(session_id.to_owned(), Instant::now());
    } else {
        eng.release_session(session_id);
        last_used.remove(session_id);
        transcript_tracker.remove(session_id);
    }
}

enum EngineCmd {
    EncodeVisionImage {
        image: Arc<RgbImageU8>,
        cancel: Arc<AtomicBool>,
        reply: oneshot::Sender<Result<Arc<EncodedImageEmbeddings>, String>>,
    },
    Chat {
        session_id: String,
        parent_id: Option<String>,
        adapter_spec: Option<String>,
        trace_tag: String,
        reset: bool,
        ephemeral: bool,
        is_stream: bool,
        prompt: PromptInput,
        media_images: Vec<Arc<EncodedImageEmbeddings>>,
        thinking_budget: usize,
        spec_k_override: Option<usize>,
        antiloop_streak: u32,
        sampling: SamplingParams,
        grammar: Option<CompiledGrammar>,
        cancel: Arc<AtomicBool>,
        event_tx: tokio_mpsc::UnboundedSender<ChatStreamEvent>,
    },
    Fork {
        parent_id: String,
        child_id: String,
        reply: oneshot::Sender<Result<(String, u64, usize), String>>,
    },
    Release {
        session_id: Option<String>,
        reply: oneshot::Sender<ReleaseResult>,
    },
    SwapModel {
        model_id: String,
        engine_cfg: EngineConfig,
        reply: oneshot::Sender<Result<String, String>>,
    },
    LoadAdapter {
        adapter_spec: Option<String>,
        reply: oneshot::Sender<Result<Option<String>, String>>,
    },
}

pub struct ActiveConvTurn {
    pub conv_id: String,
    pub msg_id: String,
    pub asst_index: usize,
    pub cancel: Arc<AtomicBool>,
    pub done: AtomicBool,
    pub events_tx: broadcast::Sender<String>,
    pub snapshot: std::sync::Mutex<Value>,
}

pub struct RouterState {
    pub config: SwarmConfig,
    pub base_engine_cfg: EngineConfig,
    pub swap_lock: Mutex<()>,
    pub colab_breaker: Mutex<ColabCircuitBreaker>,
    pub metrics: RouterMetrics,
    pub session_counter: AtomicU64,
    pub file_store: Arc<LocalFileStore>,
    pub audio_runtime: Arc<LocalAudioRuntime>,
    pub conversation_store: Arc<LocalConversationStore>,
    pub auth_store: Arc<PasskeyAuthStore>,
    pub tool_registry: Arc<ToolRegistry>,
    pub tls_info: TlsRuntimeInfo,
    pub tls_ca_pem: Option<String>,
    pub media_ingest_sem: Arc<Semaphore>,
    pub active_tokenizer: Arc<RwLock<Option<Arc<airig_gguf::BpeTokenizer>>>>,
    active_conv_turns: std::sync::Mutex<HashMap<String, Arc<ActiveConvTurn>>>,
    cmd_tx: mpsc::Sender<EngineCmd>,
    pub telemetry: Arc<RwLock<TelemetrySnapshot>>,
    pub trace_store: Arc<airig_trace::TrajectoryStore>,
    pub sse_tx: broadcast::Sender<String>,
    pub autopilot: Arc<airig_autopilot::scheduler::NightlyAutopilotScheduler>,
}

pub struct RouterHandle {
    pub local_addr: std::net::SocketAddr,
    pub state: Arc<RouterState>,
}

fn emit_sse_packet(sse_tx: &broadcast::Sender<String>, event_name: &str, payload: &Value) {
    if sse_tx.receiver_count() > 0 {
        let msg = format!("event: {event_name}\ndata: {payload}\n\n");
        let _ = sse_tx.send(msg);
    }
}

fn spawn_hw_sampler_task(
    trace_store: Arc<airig_trace::TrajectoryStore>,
    sse_tx: broadcast::Sender<String>,
) {
    tokio::spawn(async move {
        let mut sampler = airig_trace::SysfsSampler::new();
        let _ = sampler.sample();
        let mut interval = tokio::time::interval(Duration::from_millis(100));
        loop {
            interval.tick().await;
            let sample = sampler.sample();
            if let Ok(val) = serde_json::to_value(&sample) {
                emit_sse_packet(&sse_tx, "hw_sample", &val);
            }
            trace_store.push_hw_sample(sample);
        }
    });
}

fn spawn_engine_worker(
    engine: EngineBackend,
    init_model_id: String,
    init_engine_cfg: EngineConfig,
    trace_store: Arc<airig_trace::TrajectoryStore>,
    sse_tx: broadcast::Sender<String>,
) -> (
    mpsc::Sender<EngineCmd>,
    Arc<RwLock<TelemetrySnapshot>>,
    Arc<RwLock<Option<Arc<airig_gguf::BpeTokenizer>>>>,
) {
    let init_stats = engine.stats();
    let init_snap = TelemetrySnapshot::from_engine(&engine, &init_model_id, None, init_stats, 0);
    let telemetry = Arc::new(RwLock::new(init_snap));
    let telem_worker = Arc::clone(&telemetry);
    let active_tok = Arc::new(RwLock::new(Some(Arc::new(engine.tokenizer().clone()))));
    let tok_worker = Arc::clone(&active_tok);
    let (tx, rx) = mpsc::channel::<EngineCmd>();

    std::thread::Builder::new()
        .name("airig-engine-worker".into())
        .spawn(move || {
            engine_worker_loop(
                engine,
                init_model_id,
                init_engine_cfg,
                rx,
                telem_worker,
                tok_worker,
                trace_store,
                sse_tx,
            )
        })
        .expect("failed to spawn airig-engine-worker");

    (tx, telemetry, active_tok)
}

const PENALTY_WINDOW_TOKENS: usize = 256;
const PENALTY_ASSISTANT_HISTORY_TOKENS: usize = 256;
const PENALTY_POST_THINK_RECOVERY_TOKENS: usize = 192;
const PENALTY_PROMPT_TAIL_TOKENS: usize = 64;
const PENALTY_MAX_TOKEN_COUNT: u32 = 6;
const THINK_SOFT_LANDING_WINDOW: usize = 128;

/// Two-tier `<think>` soft-landing boundary detector evaluated on `(prev_bytes, cur_bytes)`
/// once `thinking_budget` is reached (`past_budget_tokens = current_think_tokens - budget`):
/// - Tier 1 (`0..128` tokens past budget): paragraph break (`\n\n`) or genuine sentence end
///   (`.`, `!`, `?` preceded by alphanumeric or closing quote/bracket/backtick, never `*`, `/`, `.`, `_`
///   so `*.uber.com`, `./path`, and `..` never chop mid-pattern).
/// - Tier 2 (`64..128` tokens past budget): line break (`\n`) or clause terminator (`;`, `:`)
///   so bulleted/code lists land cleanly at end-of-clause rather than hard-chopping mid-word.
pub fn is_think_soft_landing_boundary(
    prev_bytes: &[u8],
    cur_bytes: &[u8],
    past_budget_tokens: usize,
) -> bool {
    if cur_bytes.windows(2).any(|w| w == b"\n\n")
        || (prev_bytes.last() == Some(&b'\n') && cur_bytes.first() == Some(&b'\n'))
    {
        return true;
    }
    if let Some(pos) = cur_bytes
        .iter()
        .rposition(|&b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
    {
        let term = cur_bytes[pos];
        if matches!(term, b'.' | b'!' | b'?') {
            let before = if pos > 0 {
                Some(cur_bytes[pos - 1])
            } else {
                prev_bytes.last().copied()
            };
            let valid_sentence_prev = before.is_some_and(|c| {
                c.is_ascii_alphanumeric()
                    || matches!(c, b')' | b']' | b'}' | b'"' | b'\'' | b'`')
                    || c >= 0x80
            });
            if valid_sentence_prev {
                return true;
            }
        }
        if past_budget_tokens >= 64 && matches!(term, b';' | b':') {
            return true;
        }
    }
    if past_budget_tokens >= 64 && cur_bytes.last() == Some(&b'\n') {
        return true;
    }
    false
}

#[inline]
fn fnv1a_tokens(tokens: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &t in tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[derive(Clone, Debug)]
pub struct TrackedTranscript {
    pub tools_hash: u64,
    pub msg_digests: Vec<u64>,
    pub token_len: usize,
    pub token_hash: u64,
    pub assistant_tokens: Vec<u32>,
    pub recent_post_think_tokens: Vec<u32>,
    pub recent_think_body_sigs: Vec<u64>,
    pub recent_turn_sigs: Vec<(u64, u64, u64)>,
    pub repeat_streak: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreamParserKind {
    Qwen,
    Glm,
    Dsv41,
}

#[derive(Clone)]
struct TranscriptTurnMeta {
    parser_kind: StreamParserKind,
    prompt_opens_think: bool,
    tools: Vec<Value>,
    tools_hash: u64,
    input_msg_digests: Vec<u64>,
}

/// Returns `true` when `bytes` (`1..=8` bytes) consists strictly of ASCII whitespace and/or
/// ASCII punctuation delimiters (e.g. `,`, `),\n`, `    `, `{\n`, `;`, `->`) without a run of
/// `>= 4` identical punctuation characters (so horizontal-rule / banner loops like `----` or
/// `====` still incur repetition penalties).
pub fn is_syntax_delimiter_or_ws_token(bytes: &[u8]) -> bool {
    if bytes.is_empty() || bytes.len() > 8 {
        return false;
    }
    let mut prev_punct: u8 = 0;
    let mut punct_run: usize = 0;
    for &b in bytes {
        let is_ws = matches!(b, b' ' | b'\t' | b'\n' | b'\r');
        let is_punct = b.is_ascii_punctuation();
        if !is_ws && !is_punct {
            return false;
        }
        if is_punct {
            if b == prev_punct {
                punct_run += 1;
                if punct_run >= 4 {
                    return false;
                }
            } else {
                prev_punct = b;
                punct_run = 1;
            }
        } else {
            prev_punct = 0;
            punct_run = 0;
        }
    }
    true
}

/// Returns `true` when `bytes` (`1..=8` bytes) is a numeric, version, date, port, or hex-prefix
/// token (contains at least one ASCII digit `0..=9`, consists solely of ASCII digits and
/// numeric separators `.`, `-`, `/`, `:`, `_`, `+`, `' '`, or leading `v`/`x`, and has no run of
/// `>= 4` identical bytes) so repetition/presence penalties never corrupt numbers or `edit` lines.
pub fn is_numeric_or_version_token(bytes: &[u8]) -> bool {
    if bytes.is_empty() || bytes.len() > 8 || !bytes.iter().any(u8::is_ascii_digit) {
        return false;
    }
    let mut prev: u8 = 0;
    let mut run: usize = 0;
    for (idx, &b) in bytes.iter().enumerate() {
        let ok = b.is_ascii_digit()
            || matches!(b, b'.' | b'-' | b'/' | b':' | b'_' | b'+' | b' ')
            || (idx <= 1 && matches!(b, b'v' | b'V' | b'x' | b'X'));
        if !ok {
            return false;
        }
        if b == prev {
            run += 1;
            if run >= 4 {
                return false;
            }
        } else {
            prev = b;
            run = 1;
        }
    }
    true
}

pub fn collect_penalty_exempt_tokens(tok: &airig_gguf::BpeTokenizer) -> Vec<u32> {
    static CACHE: std::sync::OnceLock<
        std::sync::Mutex<HashMap<(usize, usize, u32, u32), Vec<u32>>>,
    > = std::sync::OnceLock::new();
    let key = (
        std::ptr::from_ref(tok) as usize,
        tok.vocab_size(),
        tok.eos_token_id,
        tok.bos_token_id,
    );
    let cache = CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(cached) = guard.get(&key)
    {
        return cached.clone();
    }

    let mut exempt = tok.special_token_ids();
    exempt.extend_from_slice(&tok.eos_token_ids);
    for literal in [
        "</think>",
        "<think>",
        "<｜end▁of▁sentence｜>",
        "<｜begin▁of▁sentence｜>",
        "｜DSML｜",
        "<|im_end|>",
        "<|im_start|>",
        "<tool_call>",
        "</tool_call>",
        " calls",
        "calls",
        " invoke",
        "invoke",
        " parameter",
        "parameter",
        " function_calls",
        "function_calls",
        " name",
        "name",
        " string",
        "string",
        "true",
        "false",
        "<function=",
        "</function>",
        "<parameter=",
        "</parameter>",
        "tool_result",
        "_result",
    ] {
        if let Some(id) = tok.token_id(literal) {
            exempt.push(id);
        }
        let encoded = tok.encode(literal, false);
        if encoded.len() == 1 {
            exempt.push(encoded[0]);
        }
    }
    let n_vocab = tok.vocab_size();
    for id in 0..n_vocab {
        let b = tok.decode_token_bytes(id as u32);
        if is_syntax_delimiter_or_ws_token(&b) || is_numeric_or_version_token(&b) {
            exempt.push(id as u32);
        }
    }
    exempt.sort_unstable();
    exempt.dedup();
    if let Ok(mut guard) = cache.lock() {
        if guard.len() >= 8 {
            guard.clear();
        }
        guard.insert(key, exempt.clone());
    }
    exempt
}

fn apply_repeat_streak_escalation(sampling: &mut SamplingParams, streak: u32) {
    if streak == 0 {
        return;
    }
    sampling.temperature = sampling
        .temperature
        .max(if streak >= 2 { 0.55 } else { 0.45 });
    sampling.min_p = sampling.min_p.max(0.05);
    sampling.presence_penalty = sampling
        .presence_penalty
        .max(if streak >= 2 { 0.35 } else { 0.25 });
    sampling.frequency_penalty = sampling
        .frequency_penalty
        .max(if streak >= 2 { 0.04 } else { 0.02 });
    sampling.repetition_penalty = sampling
        .repetition_penalty
        .max(if streak >= 2 { 1.03 } else { 1.02 });
}

fn resolve_dsv41_thinking_budget(
    raw_thinking_budget: Option<i64>,
    raw_effort: Option<&str>,
    prompt_opens_think: bool,
    high_cap_env: Option<&str>,
) -> usize {
    let mut thinking_budget = match raw_thinking_budget {
        Some(0) if prompt_opens_think => 1,
        Some(n) if n > 0 => n as usize,
        _ => 0,
    };
    if !prompt_opens_think {
        return thinking_budget;
    }
    let high_cap = match high_cap_env.and_then(|s| s.trim().parse::<usize>().ok()) {
        Some(0) => None,
        Some(n) => Some(n),
        None => Some(2560usize),
    };
    let eff_norm = raw_effort.map(|s| s.trim().to_ascii_lowercase());
    let dsv_cap = match eff_norm.as_deref() {
        Some("minimal") => Some(128usize),
        Some("low") => Some(384usize),
        Some("medium") => Some(640usize),
        Some("xhigh") => Some(3072usize),
        Some("max") => Some(4096usize),
        _ => high_cap,
    };
    if let Some(cap) = dsv_cap {
        thinking_budget = if thinking_budget == 0 {
            cap
        } else {
            thinking_budget.min(cap)
        };
    }
    thinking_budget
}

struct PenaltyTracker {
    active: bool,
    exempt: Vec<u32>,
    ring: VecDeque<u32>,
    raw_counts: Vec<(u32, u32)>,
    counts: Vec<(u32, u32)>,
}

impl PenaltyTracker {
    fn new(params: &SamplingParams, seed_tokens: &[u32], mut exempt: Vec<u32>) -> Self {
        let active = (params.repetition_penalty > 0.0
            && (params.repetition_penalty - 1.0).abs() > 1e-6)
            || params.presence_penalty.abs() > 1e-6
            || params.frequency_penalty.abs() > 1e-6;
        if !active {
            return Self {
                active: false,
                exempt: Vec::new(),
                ring: VecDeque::new(),
                raw_counts: Vec::new(),
                counts: Vec::new(),
            };
        }
        exempt.sort_unstable();
        exempt.dedup();
        let tail = &seed_tokens[seed_tokens.len().saturating_sub(PENALTY_WINDOW_TOKENS)..];
        let cap = tail.len().min(PENALTY_WINDOW_TOKENS);
        let mut tracker = Self {
            active: true,
            exempt,
            ring: VecDeque::with_capacity(PENALTY_WINDOW_TOKENS),
            raw_counts: Vec::with_capacity(cap),
            counts: Vec::with_capacity(cap),
        };
        for &tok in tail {
            tracker.push(tok);
        }
        tracker
    }

    #[inline]
    fn push(&mut self, tok: u32) {
        if !self.active || self.exempt.binary_search(&tok).is_ok() {
            return;
        }
        if self.ring.len() >= PENALTY_WINDOW_TOKENS
            && let Some(old) = self.ring.pop_front()
            && let Some(pos) = self.raw_counts.iter().position(|x| x.0 == old)
        {
            if self.raw_counts[pos].1 <= 1 {
                self.raw_counts.swap_remove(pos);
                self.counts.swap_remove(pos);
            } else {
                self.raw_counts[pos].1 -= 1;
                self.counts[pos].1 = self.raw_counts[pos].1.min(PENALTY_MAX_TOKEN_COUNT);
            }
        }
        self.ring.push_back(tok);
        if let Some(pos) = self.raw_counts.iter().position(|x| x.0 == tok) {
            self.raw_counts[pos].1 = self.raw_counts[pos].1.saturating_add(1);
            self.counts[pos].1 = self.raw_counts[pos].1.min(PENALTY_MAX_TOKEN_COUNT);
        } else {
            self.raw_counts.push((tok, 1));
            self.counts.push((tok, 1));
        }
    }
}

struct ActiveDecodeSlot {
    session_id: String,
    ephemeral: bool,
    is_stream: bool,
    keep_special_tokens: bool,
    closed_think: bool,
    think_loop_aborted: bool,
    last_think_byte: Option<u8>,
    pending_think_close: Option<(usize, u8)>,
    post_think_start: usize,
    thinking_budget: usize,
    spec_k_override: Option<usize>,
    anchor_tok: u32,
    sampling: SamplingParams,
    penalty_tracker: PenaltyTracker,
    recovery_post_think_penalties: Vec<u32>,
    injected_post_think_penalties: bool,
    turn_meta: Option<TranscriptTurnMeta>,
    abort_ckpt: Option<(EngineCheckpoint, Option<TrackedTranscript>)>,
    grammar: Option<CompiledGrammar>,
    generated: Vec<u32>,
    emitted_utf8_len: usize,
    prompt_tokens: usize,
    total_prompt_tokens: usize,
    cached_tokens: usize,
    prefill_ms: f64,
    t_start: Instant,
    t_decode: Instant,
    drafts_proposed: usize,
    drafts_accepted: usize,
    moe_lookups_start: u64,
    moe_hits_start: u64,
    traj: Option<airig_trace::TrajectoryCollector>,
    cpu_cores_start: Vec<airig_trace::CoreUtilization>,
    step_idx: u32,
    cancel: Arc<AtomicBool>,
    event_tx: tokio_mpsc::UnboundedSender<ChatStreamEvent>,
}

fn finalize_slot_trajectory(
    eng: &EngineBackend,
    mut slot_traj: Option<airig_trace::TrajectoryCollector>,
    cpu_cores_start: &[airig_trace::CoreUtilization],
    stats: &GenerationStats,
    total_prompt_tokens: usize,
    cached_tokens: usize,
    session_id: &str,
    trace_store: &airig_trace::TrajectoryStore,
    sse_tx: &broadcast::Sender<String>,
) -> Option<String> {
    let mut col = slot_traj.take()?;
    if col.level == airig_trace::TraceLevel::Off {
        return None;
    }
    col.prompt_tokens = total_prompt_tokens;
    col.cached_tokens = cached_tokens;
    col.generated_tokens = stats.generated_tokens;
    col.prefill_ms = stats.prefill_ms;
    col.decode_ms = stats.decode_ms;
    col.quant = eng.quant_attestation();

    let cores_end = eng.snapshot_cpu_cores();
    let mut core_deltas = Vec::with_capacity(cores_end.len());
    for (idx, end_c) in cores_end.iter().enumerate() {
        let st = cpu_cores_start.get(idx);
        core_deltas.push(airig_trace::CoreUtilization {
            core_id: end_c.core_id,
            busy_ns: end_c.busy_ns.saturating_sub(st.map_or(0, |x| x.busy_ns)),
            spin_idle_ns: end_c
                .spin_idle_ns
                .saturating_sub(st.map_or(0, |x| x.spin_idle_ns)),
            barrier_skew_ns: end_c
                .barrier_skew_ns
                .saturating_sub(st.map_or(0, |x| x.barrier_skew_ns)),
            parked_ns: end_c
                .parked_ns
                .saturating_sub(st.map_or(0, |x| x.parked_ns)),
            items_done: end_c
                .items_done
                .saturating_sub(st.map_or(0, |x| x.items_done)),
            est_bytes_read: 0,
        });
    }
    col.cores = core_deltas;
    let end_ms = airig_trace::unix_now_ms();
    col.hw_samples = trace_store.hw_samples_in_window(col.timestamp_ms, end_ms, 600);

    let rec = airig_trace::analyze_trajectory(col);
    let tid = rec.summary.id.clone();
    if let Ok(sum_val) = serde_json::to_value(&rec.summary) {
        emit_sse_packet(sse_tx, "trajectory_complete", &sum_val);
    }
    let ev = trace_store.push_event(
        "request_complete",
        Some(session_id.to_owned()),
        json!({
            "trajectory_id": tid,
            "tag": rec.summary.tag,
            "prompt_tokens": total_prompt_tokens,
            "cached_tokens": cached_tokens,
            "generated_tokens": stats.generated_tokens,
            "prefill_tok_s": rec.summary.prefill_tok_s,
            "decode_tok_s": rec.summary.decode_tok_s,
            "top_bottleneck": rec.summary.top_bottleneck,
        }),
    );
    if let Ok(ev_val) = serde_json::to_value(&ev) {
        emit_sse_packet(sse_tx, "engine_event", &ev_val);
    }
    trace_store.record_trajectory(rec);
    Some(tid)
}

fn record_completed_transcript(
    eng: &EngineBackend,
    transcript_tracker: &mut HashMap<String, TrackedTranscript>,
    slot: &ActiveDecodeSlot,
    full_text: &str,
) {
    if slot.ephemeral || slot.sampling.max_tokens == 0 {
        return;
    }
    let Some(ref meta) = slot.turn_meta else {
        return;
    };
    let Some(sess_tokens) = eng.session_tokens(&slot.session_id) else {
        return;
    };
    if sess_tokens.is_empty() {
        return;
    }
    let parsed = ActiveStreamParser::parse_full(
        meta.parser_kind,
        full_text,
        meta.prompt_opens_think,
        &meta.tools,
        0,
    );
    let out_digest = canonical_assistant_output_digest(&parsed);
    let non_empty_out_sig = if !parsed.tool_calls.is_empty() || !parsed.content.trim().is_empty() {
        out_digest
    } else {
        0
    };
    let mut digests = Vec::with_capacity(meta.input_msg_digests.len() + 1);
    digests.extend_from_slice(&meta.input_msg_digests);
    digests.push(out_digest);

    let (
        mut assistant_tokens,
        mut recent_post_think_tokens,
        mut recent_think_body_sigs,
        mut recent_turn_sigs,
        prev_streak,
    ) = if slot.cached_tokens > 0
        && let Some(prev) = transcript_tracker.get(&slot.session_id)
    {
        (
            prev.assistant_tokens.clone(),
            prev.recent_post_think_tokens.clone(),
            prev.recent_think_body_sigs.clone(),
            prev.recent_turn_sigs.clone(),
            prev.repeat_streak,
        )
    } else {
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0)
    };

    let full_sig = fnv1a_tokens(&slot.generated);
    let prefix_len = slot.generated.len().min(20);
    let prefix_sig = if prefix_len >= 12 {
        fnv1a_tokens(&slot.generated[..prefix_len])
    } else {
        full_sig
    };
    let think_end = if slot.closed_think && slot.post_think_start <= slot.generated.len() {
        slot.post_think_start
    } else {
        slot.generated.len()
    };
    // Fingerprint the interior `<think>` body (`tokens[24..min(think_end, 184)]`) so copying a
    // 1,500-token `<think>` monologue after a 1-sentence `"I keep hitting loop guard..."` preamble
    // immediately triggers `repeat_streak` escalation even when `has_tool_calls == true`.
    let think_body_sig = if think_end >= 88 {
        fnv1a_tokens(&slot.generated[24..think_end.min(184)])
    } else {
        0
    };
    let norm_sigs = crate::qwen_chat::normalized_reasoning_signatures(&parsed.reasoning);
    let has_tool_calls = !parsed.tool_calls.is_empty();
    let is_repeat = !slot.generated.is_empty()
        && (recent_turn_sigs.iter().rev().take(4).any(|&(f, p, o)| {
            f == full_sig
                || (!has_tool_calls && prefix_len >= 12 && p == prefix_sig)
                || (non_empty_out_sig != 0 && o == non_empty_out_sig)
        }) || (think_body_sig != 0
            && recent_think_body_sigs
                .iter()
                .rev()
                .take(8)
                .any(|&tb| tb == think_body_sig))
            || (!norm_sigs.is_empty()
                && recent_think_body_sigs
                    .iter()
                    .rev()
                    .take(20)
                    .any(|tb| norm_sigs.contains(tb))));
    let repeat_streak = if is_repeat {
        prev_streak.saturating_add(1)
    } else {
        0
    };

    // Dual-anchor assistant penalty history: keep BOTH the opening 128 `<think>` tokens (preventing
    // turn-0 `<think>` induction-head lock-in) AND the trailing 128 post-`</think>` tool/reply
    // tokens (preventing long `<think>` blocks from washing out tool-call token history).
    if slot.closed_think
        && slot.post_think_start < slot.generated.len()
        && slot.generated.len() > PENALTY_ASSISTANT_HISTORY_TOKENS
    {
        let head_cap = 128.min(think_end);
        let post_slice = &slot.generated[slot.post_think_start..];
        let post_keep = post_slice.len().min(128);
        assistant_tokens.extend_from_slice(&slot.generated[..head_cap]);
        assistant_tokens.extend_from_slice(&post_slice[post_slice.len() - post_keep..]);
    } else {
        assistant_tokens.extend_from_slice(&slot.generated);
    }
    if assistant_tokens.len() > PENALTY_ASSISTANT_HISTORY_TOKENS {
        let drop_n = assistant_tokens.len() - PENALTY_ASSISTANT_HISTORY_TOKENS;
        assistant_tokens.drain(..drop_n);
    }
    if slot.closed_think && slot.post_think_start < slot.generated.len() {
        let post_slice = &slot.generated[slot.post_think_start..];
        recent_post_think_tokens.extend_from_slice(post_slice);
        if recent_post_think_tokens.len() > PENALTY_POST_THINK_RECOVERY_TOKENS {
            let drop_n = recent_post_think_tokens.len() - PENALTY_POST_THINK_RECOVERY_TOKENS;
            recent_post_think_tokens.drain(..drop_n);
        }
    }
    if think_body_sig != 0 {
        recent_think_body_sigs.push(think_body_sig);
    }
    for sig in norm_sigs {
        if !recent_think_body_sigs.contains(&sig) {
            recent_think_body_sigs.push(sig);
        }
    }
    if recent_think_body_sigs.len() > 24 {
        let drop_n = recent_think_body_sigs.len() - 24;
        recent_think_body_sigs.drain(..drop_n);
    }
    if !slot.generated.is_empty() {
        recent_turn_sigs.push((full_sig, prefix_sig, non_empty_out_sig));
        if recent_turn_sigs.len() > 6 {
            let drop_n = recent_turn_sigs.len() - 6;
            recent_turn_sigs.drain(..drop_n);
        }
    }

    transcript_tracker.insert(
        slot.session_id.clone(),
        TrackedTranscript {
            tools_hash: meta.tools_hash,
            msg_digests: digests,
            token_len: sess_tokens.len(),
            token_hash: fnv1a_tokens(sess_tokens),
            assistant_tokens,
            recent_post_think_tokens,
            recent_think_body_sigs,
            recent_turn_sigs,
            repeat_streak,
        },
    );
}

#[inline]
pub fn eviction_priority_tier(sid: &str, has_nvme_snapshot: bool) -> u8 {
    if sid.starts_with(SYSCACHE_PREFIX) {
        if has_nvme_snapshot { 0 } else { 1 }
    } else {
        2
    }
}

pub fn select_eviction_victim<F>(
    session_ids: &[String],
    active_sids: &[&str],
    protected: &[&str],
    has_nvme_snapshot: F,
    last_used: &HashMap<String, Instant>,
    now: Instant,
) -> Option<String>
where
    F: Fn(&str) -> bool,
{
    session_ids
        .iter()
        .filter(|sid| !active_sids.contains(&sid.as_str()) && !protected.contains(&sid.as_str()))
        .min_by_key(|sid| {
            let tier = eviction_priority_tier(sid, has_nvme_snapshot(sid));
            (tier, last_used.get(sid.as_str()).copied().unwrap_or(now))
        })
        .cloned()
}

fn refresh_telemetry(
    eng: &EngineBackend,
    loaded_model: &str,
    swapping_to: Option<String>,
    telem: &RwLock<TelemetrySnapshot>,
    active_decode_slots: usize,
    query_hip: bool,
) {
    let estats = if query_hip {
        eng.stats()
    } else {
        eng.stats_cached()
    };
    let snap =
        TelemetrySnapshot::from_engine(eng, loaded_model, swapping_to, estats, active_decode_slots);
    if let Ok(mut w) = telem.write() {
        *w = snap;
    }
}

fn is_slot_active(active: &[ActiveDecodeSlot], sid: &str) -> bool {
    active.iter().any(|s| s.session_id == sid)
}

fn sweep_idle_and_lru(
    eng: &mut EngineBackend,
    disk_cache: &DiskSessionCache,
    last_used: &mut HashMap<String, Instant>,
    active: &[ActiveDecodeSlot],
    protected: &[&str],
    need_free_recr_slots: usize,
    min_free_pages_needed: usize,
) {
    let now = Instant::now();
    let existing = eng.session_ids();
    for sid in existing {
        if is_slot_active(active, &sid) || protected.contains(&sid.as_str()) {
            continue;
        }
        let stale = last_used
            .get(&sid)
            .is_some_and(|t| now.duration_since(*t) > IDLE_EVICT_TIMEOUT);
        if stale {
            if !(sid.starts_with(SYSCACHE_PREFIX) && disk_cache.has_session(&sid)) {
                disk_cache.spill_session(eng, &sid);
            }
            eng.release_session(&sid);
            last_used.remove(&sid);
        }
    }

    let high_watermark_free = if need_free_recr_slots > 0 {
        ((eng.total_pages() * 10) / 100).min(256)
    } else {
        0
    };
    let target_free_pages = min_free_pages_needed.max(high_watermark_free);
    if need_free_recr_slots == 0 && target_free_pages == 0 {
        return;
    }

    let active_sids: Vec<&str> = active.iter().map(|s| s.session_id.as_str()).collect();
    while (need_free_recr_slots > 0 && eng.free_recr_slots() < need_free_recr_slots)
        || (target_free_pages > 0 && eng.min_free_pages() < target_free_pages)
    {
        let cur_ids = eng.session_ids();
        let victim = select_eviction_victim(
            &cur_ids,
            &active_sids,
            protected,
            |sid| disk_cache.has_session(sid),
            last_used,
            now,
        );
        let Some(v) = victim else {
            break;
        };
        if !(v.starts_with(SYSCACHE_PREFIX) && disk_cache.has_session(&v)) {
            disk_cache.spill_session(eng, &v);
        }
        eng.release_session(&v);
        last_used.remove(&v);
    }
}

fn encode_full_prompt_ids(
    eng: &EngineBackend,
    prompt: &PromptInput,
    max_tokens: usize,
) -> Vec<u32> {
    let tok = eng.tokenizer();
    let add_gen = max_tokens > 0;
    let formatted = match prompt {
        PromptInput::Legacy(messages) => {
            if eng.is_deepseek41() {
                airig_gguf::format_deepseek41_chat_prompt(messages, add_gen, true, 50)
            } else if eng.is_glm5() {
                let msgs_val: Vec<Value> = messages
                    .iter()
                    .map(|m| json!({"role": m.role, "content": m.content}))
                    .collect();
                format_glm5_prompt(&msgs_val, &GlmPromptOptions::default(), add_gen)
            } else if eng.is_qwen4() {
                let msgs_val: Vec<Value> = messages
                    .iter()
                    .map(|m| json!({"role": m.role, "content": m.content}))
                    .collect();
                let opts = QwenPromptOptions {
                    reasoning_effort: "high".to_owned(),
                    ..QwenPromptOptions::default()
                };
                format_qwen4_prompt(&msgs_val, &opts, add_gen)
            } else {
                tok.format_chat_prompt(messages, add_gen)
            }
        }
        PromptInput::RichQwen { messages, opts } => {
            if eng.is_qwen4() {
                format_qwen4_prompt(messages, opts, add_gen)
            } else {
                format_qwen38_prompt(messages, opts, add_gen)
            }
        }
        PromptInput::RichGlm { messages, opts } => format_glm5_prompt(messages, opts, add_gen),
        PromptInput::RichDsv41 { messages, opts } => format_dsv41_prompt(messages, opts, add_gen),
    };
    tok.encode(&formatted, true)
}

fn build_prompt_ids_and_cache(
    eng: &EngineBackend,
    transcript_tracker: &HashMap<String, TrackedTranscript>,
    session_id: &str,
    did_fork: bool,
    reset: bool,
    prompt: &PromptInput,
    max_tokens: usize,
) -> (Vec<u32>, usize, usize, bool) {
    let tok = eng.tokenizer();
    let add_gen = max_tokens > 0;
    let max_ctx = eng.total_pages().saturating_mul(16);
    let session_ctx_limit = if max_ctx > 0 {
        let reserve_out = if max_tokens == 0 {
            0
        } else {
            max_tokens.clamp(256, 4096).min(max_ctx / 8)
        };
        max_ctx.saturating_sub(reserve_out)
    } else {
        usize::MAX
    };
    let session_open_turn = |sess_tokens: &[u32]| -> bool {
        let im_start = tok.token_id("<|im_start|>");
        let im_end = tok.token_id("<|im_end|>");
        let last_start = im_start.and_then(|id| sess_tokens.iter().rposition(|&t| t == id));
        let last_end = im_end.and_then(|id| sess_tokens.iter().rposition(|&t| t == id));
        match (last_start, last_end) {
            (Some(s), Some(e)) => s > e,
            (Some(_), None) => true,
            _ => false,
        }
    };
    let session_open_turn_dsv41 = |sess_tokens: &[u32]| -> bool {
        let asst = tok.token_id("<｜Assistant｜>");
        let eos = tok.token_id("<｜end▁of▁sentence｜>");
        let last_asst = asst.and_then(|id| sess_tokens.iter().rposition(|&t| t == id));
        let last_eos = eos.and_then(|id| sess_tokens.iter().rposition(|&t| t == id));
        match (last_asst, last_eos) {
            (Some(a), Some(e)) => a > e,
            (Some(_), None) => true,
            _ => false,
        }
    };

    match prompt {
        PromptInput::Legacy(messages) => {
            if eng.is_deepseek41() {
                let full_formatted =
                    airig_gguf::format_deepseek41_chat_prompt(messages, add_gen, true, 50);
                let full_ids = tok.encode(&full_formatted, true);
                if !reset
                    && let Some(sess_tokens) = eng.session_tokens(session_id)
                    && !sess_tokens.is_empty()
                    && full_ids.len() > sess_tokens.len()
                    && full_ids.starts_with(sess_tokens)
                {
                    let cached = sess_tokens.len();
                    return (full_ids[cached..].to_vec(), full_ids.len(), cached, false);
                }
                let total = full_ids.len();
                return (full_ids, total, 0, true);
            }
            if eng.is_glm5() {
                let msgs_val: Vec<Value> = messages
                    .iter()
                    .map(|m| json!({"role": m.role, "content": m.content}))
                    .collect();
                let opts = GlmPromptOptions::default();
                if let Some(sess_tokens) = (!reset || did_fork)
                    .then(|| eng.session_tokens(session_id))
                    .flatten()
                {
                    let tail: Vec<Value> = msgs_val.last().cloned().into_iter().collect();
                    let formatted = format_glm5_fork_delta(&tail, &opts, add_gen);
                    let ids = tok.encode(&formatted, true);
                    let id_len = ids.len();
                    let cached = sess_tokens.len();
                    return (ids, cached + id_len, cached, false);
                }
                let formatted = format_glm5_prompt(&msgs_val, &opts, add_gen);
                let ids = tok.encode(&formatted, true);
                let total = ids.len();
                return (ids, total, 0, true);
            }
            if eng.is_qwen4() {
                let msgs_val: Vec<Value> = messages
                    .iter()
                    .map(|m| json!({"role": m.role, "content": m.content}))
                    .collect();
                let opts = QwenPromptOptions {
                    reasoning_effort: "high".to_owned(),
                    ..QwenPromptOptions::default()
                };
                if let Some(sess_tokens) = (!reset || did_fork)
                    .then(|| eng.session_tokens(session_id))
                    .flatten()
                {
                    let tail: Vec<Value> = msgs_val.last().cloned().into_iter().collect();
                    let mut formatted = format_qwen4_fork_delta(&tail, &opts, add_gen);
                    if session_open_turn(sess_tokens) {
                        formatted = format!("<|im_end|>\n{formatted}");
                    }
                    let ids = tok.encode(&formatted, true);
                    let id_len = ids.len();
                    let cached = sess_tokens.len();
                    return (ids, cached + id_len, cached, false);
                }
                let formatted = format_qwen4_prompt(&msgs_val, &opts, add_gen);
                let ids = tok.encode(&formatted, true);
                let total = ids.len();
                return (ids, total, 0, true);
            }
            if did_fork || (!reset && eng.session_tokens(session_id).is_some()) {
                let tail: Vec<ChatMessage> = messages.last().cloned().into_iter().collect();
                let mut formatted = tok.format_chat_prompt(&tail, add_gen);
                let cached = if let Some(sess_tokens) = eng.session_tokens(session_id) {
                    if session_open_turn(sess_tokens) {
                        formatted = format!("<|im_end|>\n{formatted}");
                    }
                    sess_tokens.len()
                } else {
                    0
                };
                let ids = tok.encode(&formatted, true);
                let total = cached + ids.len();
                (ids, total, cached, false)
            } else {
                let formatted = tok.format_chat_prompt(messages, add_gen);
                let ids = tok.encode(&formatted, true);
                let total = ids.len();
                (ids, total, 0, true)
            }
        }
        PromptInput::RichQwen { messages, opts } => {
            let is_qwen4 = eng.is_qwen4();
            let full_formatted = if is_qwen4 {
                format_qwen4_prompt(messages, opts, add_gen)
            } else {
                format_qwen38_prompt(messages, opts, add_gen)
            };
            let full_ids = tok.encode(&full_formatted, true);

            if !reset
                && let Some(sess_tokens) = eng.session_tokens(session_id)
                && !sess_tokens.is_empty()
            {
                if full_ids.len() > sess_tokens.len() && full_ids.starts_with(sess_tokens) {
                    let cached = sess_tokens.len();
                    let delta = full_ids[cached..].to_vec();
                    return (delta, full_ids.len(), cached, false);
                }
                // Preserve 100% KV+GDN prefix reuse when the user toggles `/thinking` effort
                // (`off` <-> `low` <-> `medium`/`high` <-> `xhigh`) mid-conversation in Pi!
                if is_qwen4 {
                    for alt_effort in ["off", "low", "high", "xhigh"] {
                        let alt_think = alt_effort != "off";
                        if alt_think == opts.enable_thinking
                            && (!alt_think || alt_effort == opts.reasoning_effort)
                        {
                            continue;
                        }
                        let sys_opts = QwenPromptOptions {
                            enable_thinking: alt_think,
                            reasoning_effort: alt_effort.to_owned(),
                            ..opts.clone()
                        };
                        let mut alt_formatted = format_qwen4_prompt(messages, &sys_opts, false);
                        if add_gen {
                            alt_formatted.push_str("<|im_start|>assistant\n<think>");
                            if !opts.enable_thinking || opts.reasoning_effort == "off" {
                                alt_formatted.push_str("</think>");
                            }
                        }
                        let alt_ids = tok.encode(&alt_formatted, true);
                        if alt_ids.len() > sess_tokens.len() && alt_ids.starts_with(sess_tokens) {
                            let cached = sess_tokens.len();
                            let delta = alt_ids[cached..].to_vec();
                            return (delta, alt_ids.len(), cached, false);
                        }
                    }
                } else {
                    for alt_effort in ["low", "medium", "xhigh"] {
                        for alt_sys_think in [true, false] {
                            if alt_sys_think == opts.enable_thinking
                                && (!alt_sys_think || alt_effort == opts.reasoning_effort)
                            {
                                continue;
                            }
                            let sys_opts = QwenPromptOptions {
                                enable_thinking: alt_sys_think,
                                reasoning_effort: alt_effort.to_owned(),
                                ..opts.clone()
                            };
                            let mut alt_formatted =
                                format_qwen38_prompt(messages, &sys_opts, false);
                            if add_gen {
                                alt_formatted.push_str("<|im_start|>assistant\n");
                                if opts.enable_thinking {
                                    alt_formatted.push_str("<think>\n");
                                } else {
                                    alt_formatted.push_str("<think>\n\n</think>\n\n");
                                }
                            }
                            let alt_ids = tok.encode(&alt_formatted, true);
                            if alt_ids.len() > sess_tokens.len() && alt_ids.starts_with(sess_tokens)
                            {
                                let cached = sess_tokens.len();
                                let delta = alt_ids[cached..].to_vec();
                                return (delta, alt_ids.len(), cached, false);
                            }
                        }
                    }
                }
                let non_sys_msgs: Vec<Value> = messages
                    .iter()
                    .filter(|m| m.get("role").and_then(|r| r.as_str()) != Some("system"))
                    .cloned()
                    .collect();
                if did_fork && non_sys_msgs.len() == 1 {
                    let mut formatted = if is_qwen4 {
                        format_qwen4_fork_delta(&non_sys_msgs, opts, add_gen)
                    } else {
                        let tail_opts = QwenPromptOptions {
                            tools: Vec::new(),
                            ..opts.clone()
                        };
                        format_qwen38_prompt(&non_sys_msgs, &tail_opts, add_gen)
                    };
                    if session_open_turn(sess_tokens) {
                        formatted = format!("<|im_end|>\n{formatted}");
                    }
                    let delta = tok.encode(&formatted, true);
                    let delta_len = delta.len();
                    let cached = sess_tokens.len();
                    return (delta, cached + delta_len, cached, false);
                }
                // Semantic transcript delta reuse: survives `thinking_budget_tokens` cutoffs,
                // `<think>` newline stripping (`AfterThinkSkipNl`), historical `reasoning_content`
                // omission by Pi, and `.airs` NVMe spills/restores!
                if let Some(rec) = transcript_tracker.get(session_id)
                    && sess_tokens.len() == rec.token_len
                    && fnv1a_tokens(sess_tokens) == rec.token_hash
                    && canonical_tools_digest(&opts.tools) == rec.tools_hash
                    && messages.len() > rec.msg_digests.len()
                    && messages[..rec.msg_digests.len()]
                        .iter()
                        .zip(&rec.msg_digests)
                        .all(|(m, &d)| canonical_message_digest(m) == d)
                {
                    let tail = &messages[rec.msg_digests.len()..];
                    let mut formatted = if is_qwen4 {
                        format_qwen4_tail_messages(tail, opts, add_gen)
                    } else {
                        format_qwen38_tail_messages(tail, opts, add_gen)
                    };
                    if session_open_turn(sess_tokens) {
                        formatted = format!("<|im_end|>\n{formatted}");
                    }
                    let delta = tok.encode(&formatted, true);
                    if !delta.is_empty() {
                        let delta_len = delta.len();
                        let cached = sess_tokens.len();
                        if cached + delta_len <= session_ctx_limit || full_ids.len() >= cached + delta_len {
                            return (delta, cached + delta_len, cached, false);
                        }
                    }
                }
            }

            let total = full_ids.len();
            (full_ids, total, 0, true)
        }
        PromptInput::RichGlm { messages, opts } => {
            let full_formatted = format_glm5_prompt(messages, opts, add_gen);
            let full_ids = tok.encode(&full_formatted, true);

            if !reset
                && let Some(sess_tokens) = eng.session_tokens(session_id)
                && !sess_tokens.is_empty()
            {
                if full_ids.len() > sess_tokens.len() && full_ids.starts_with(sess_tokens) {
                    let cached = sess_tokens.len();
                    let delta = full_ids[cached..].to_vec();
                    return (delta, full_ids.len(), cached, false);
                }
                for alt_effort in ["low", "high", "max"] {
                    if alt_effort == opts.reasoning_effort {
                        continue;
                    }
                    let sys_opts = GlmPromptOptions {
                        reasoning_effort: alt_effort.to_owned(),
                        ..opts.clone()
                    };
                    let mut alt_formatted = format_glm5_prompt(messages, &sys_opts, false);
                    if add_gen {
                        append_glm5_generation_prompt(&mut alt_formatted, opts.enable_thinking);
                    }
                    let alt_ids = tok.encode(&alt_formatted, true);
                    if alt_ids.len() > sess_tokens.len() && alt_ids.starts_with(sess_tokens) {
                        let cached = sess_tokens.len();
                        let delta = alt_ids[cached..].to_vec();
                        return (delta, alt_ids.len(), cached, false);
                    }
                }
                let non_sys_msgs: Vec<Value> = messages
                    .iter()
                    .filter(|m| m.get("role").and_then(|r| r.as_str()) != Some("system"))
                    .cloned()
                    .collect();
                if did_fork && non_sys_msgs.len() == 1 {
                    let formatted = format_glm5_fork_delta(&non_sys_msgs, opts, add_gen);
                    let delta = tok.encode(&formatted, true);
                    let delta_len = delta.len();
                    let cached = sess_tokens.len();
                    return (delta, cached + delta_len, cached, false);
                }
                if let Some(rec) = transcript_tracker.get(session_id)
                    && sess_tokens.len() == rec.token_len
                    && fnv1a_tokens(sess_tokens) == rec.token_hash
                    && canonical_tools_digest(&opts.tools) == rec.tools_hash
                    && messages.len() > rec.msg_digests.len()
                    && messages[..rec.msg_digests.len()]
                        .iter()
                        .zip(&rec.msg_digests)
                        .all(|(m, &d)| canonical_message_digest(m) == d)
                {
                    let prev_asst = rec
                        .msg_digests
                        .len()
                        .checked_sub(1)
                        .and_then(|idx| messages.get(idx));
                    let tail = &messages[rec.msg_digests.len()..];
                    let formatted = format_glm5_tail_messages(prev_asst, tail, opts, add_gen);
                    let delta = tok.encode(&formatted, true);
                    if !delta.is_empty() {
                        let delta_len = delta.len();
                        let cached = sess_tokens.len();
                        if cached + delta_len <= session_ctx_limit || full_ids.len() >= cached + delta_len {
                            return (delta, cached + delta_len, cached, false);
                        }
                    }
                }
            }

            let total = full_ids.len();
            (full_ids, total, 0, true)
        }
        PromptInput::RichDsv41 { messages, opts } => {
            let full_formatted = format_dsv41_prompt(messages, opts, add_gen);
            let full_ids = tok.encode(&full_formatted, true);
            if !reset
                && let Some(sess_tokens) = eng.session_tokens(session_id)
                && !sess_tokens.is_empty()
            {
                if full_ids.len() > sess_tokens.len() && full_ids.starts_with(sess_tokens) {
                    let cached = sess_tokens.len();
                    return (full_ids[cached..].to_vec(), full_ids.len(), cached, false);
                }
                for alt_budget in [50u32, 75, 15, 65, 100, 20, 10, 25, 85] {
                    if alt_budget == opts.reasoning_budget {
                        continue;
                    }
                    let sys_opts = Dsv41PromptOptions {
                        reasoning_budget: alt_budget,
                        ..opts.clone()
                    };
                    let alt_formatted = format_dsv41_prompt(messages, &sys_opts, add_gen);
                    let alt_ids = tok.encode(&alt_formatted, true);
                    if alt_ids.len() > sess_tokens.len() && alt_ids.starts_with(sess_tokens) {
                        let cached = sess_tokens.len();
                        let delta = alt_ids[cached..].to_vec();
                        return (delta, alt_ids.len(), cached, false);
                    }
                }
                let non_sys_msgs: Vec<Value> = messages
                    .iter()
                    .filter(|m| m.get("role").and_then(|r| r.as_str()) != Some("system"))
                    .cloned()
                    .collect();
                if did_fork && non_sys_msgs.len() == 1 {
                    let mut formatted = format_dsv41_fork_delta(&non_sys_msgs, opts, add_gen);
                    if session_open_turn_dsv41(sess_tokens) {
                        formatted = format!("<｜end▁of▁sentence｜>{formatted}");
                    }
                    let delta = tok.encode(&formatted, true);
                    let delta_len = delta.len();
                    let cached = sess_tokens.len();
                    return (delta, cached + delta_len, cached, false);
                }
                if (!opts.drop_thinking || !opts.tools.is_empty())
                    && let Some(rec) = transcript_tracker.get(session_id)
                    && sess_tokens.len() == rec.token_len
                    && fnv1a_tokens(sess_tokens) == rec.token_hash
                    && canonical_tools_digest(&opts.tools) == rec.tools_hash
                    && messages.len() > rec.msg_digests.len()
                    && messages[..rec.msg_digests.len()]
                        .iter()
                        .zip(&rec.msg_digests)
                        .all(|(m, &d)| canonical_message_digest(m) == d)
                {
                    let prev_asst = rec
                        .msg_digests
                        .len()
                        .checked_sub(1)
                        .and_then(|idx| messages.get(idx));
                    let tail = &messages[rec.msg_digests.len()..];
                    let mut formatted =
                        format_dsv41_tail_messages(prev_asst, tail, opts, add_gen);
                    if session_open_turn_dsv41(sess_tokens) {
                        formatted = format!("<｜end▁of▁sentence｜>{formatted}");
                    }
                    let delta = tok.encode(&formatted, true);
                    if !delta.is_empty() {
                        let delta_len = delta.len();
                        let cached = sess_tokens.len();
                        if cached + delta_len <= session_ctx_limit || full_ids.len() >= cached + delta_len {
                            return (delta, cached + delta_len, cached, false);
                        }
                    }
                }
            }
            let total = full_ids.len();
            (full_ids, total, 0, true)
        }
    }
}

fn finish_slot_stats(eng: &EngineBackend, slot: &ActiveDecodeSlot) -> GenerationStats {
    let decode_ms = slot.t_decode.elapsed().as_secs_f64() * 1000.0;
    let total_ms = slot.t_start.elapsed().as_secs_f64() * 1000.0;
    let decode_tok_s = if decode_ms > 0.0 && slot.generated.len() > 1 {
        ((slot.generated.len() - 1) as f64) / (decode_ms / 1000.0)
    } else if decode_ms > 0.0 {
        (slot.generated.len() as f64) / (decode_ms / 1000.0)
    } else {
        0.0
    };
    let cur = eng.stats_cached();
    let moe_lookups = cur.moe_lookups.saturating_sub(slot.moe_lookups_start);
    let moe_hits = cur.moe_hits.saturating_sub(slot.moe_hits_start);
    let moe_hit_rate = if moe_lookups > 0 {
        moe_hits as f64 / moe_lookups as f64
    } else {
        1.0
    };
    let draft_accept_rate = if slot.drafts_proposed > 0 {
        slot.drafts_accepted as f64 / slot.drafts_proposed as f64
    } else {
        0.0
    };
    GenerationStats {
        prompt_tokens: slot.prompt_tokens,
        generated_tokens: slot.generated.len(),
        prefill_ms: slot.prefill_ms,
        decode_ms,
        decode_tok_s,
        total_ms,
        drafts_proposed: slot.drafts_proposed,
        drafts_accepted: slot.drafts_accepted,
        draft_accept_rate,
        moe_lookups,
        moe_hits,
        moe_hit_rate,
    }
}

fn emit_utf8_delta(
    eng: &EngineBackend,
    slot: &mut ActiveDecodeSlot,
    done: bool,
) -> String {
    let decoded = eng
        .tokenizer()
        .decode(&slot.generated, !slot.keep_special_tokens);
    let stable = if done {
        decoded.as_str()
    } else {
        decoded.trim_end_matches('\u{FFFD}')
    };
    if stable.len() > slot.emitted_utf8_len && stable.is_char_boundary(slot.emitted_utf8_len) {
        let delta = stable[slot.emitted_utf8_len..].to_owned();
        if !delta.is_empty() {
            let _ = slot.event_tx.send(ChatStreamEvent::Delta(delta));
        }
        slot.emitted_utf8_len = stable.len();
    }
    decoded
}

fn handle_fork_cmd(
    eng: &mut EngineBackend,
    disk_cache: &DiskSessionCache,
    last_used: &mut HashMap<String, Instant>,
    forked_sessions: &mut HashSet<String>,
    transcript_tracker: &mut HashMap<String, TrackedTranscript>,
    active_slots: &[ActiveDecodeSlot],
    parent_id: &str,
    child_id: &str,
) -> Result<(String, u64, usize), String> {
    if is_slot_active(active_slots, child_id) {
        return Err(format!("child session '{child_id}' is currently active"));
    }
    if eng.session_tokens(child_id).is_some() && parent_id != child_id {
        eng.release_session(child_id);
        last_used.remove(child_id);
    }
    if eng.session_tokens(parent_id).is_none() && disk_cache.has_session(parent_id) {
        sweep_idle_and_lru(
            eng,
            disk_cache,
            last_used,
            active_slots,
            &[parent_id, child_id],
            1,
            32,
        );
        let _ = disk_cache.restore_file_as(eng, parent_id, parent_id);
    }
    let need_slots = usize::from(eng.session_tokens(child_id).is_none());
    sweep_idle_and_lru(
        eng,
        disk_cache,
        last_used,
        active_slots,
        &[parent_id, child_id],
        need_slots,
        16,
    );
    let us = eng
        .fork_session(parent_id, child_id)
        .map_err(|e| e.to_string())?;
    let inherited = eng
        .session_tokens(child_id)
        .map(|t| t.len())
        .unwrap_or(0);
    let now = Instant::now();
    last_used.insert(parent_id.to_owned(), now);
    last_used.insert(child_id.to_owned(), now);
    forked_sessions.insert(child_id.to_owned());
    if parent_id != child_id {
        if let Some(parent_tr) = transcript_tracker.get(parent_id).cloned() {
            transcript_tracker.insert(child_id.to_owned(), parent_tr);
        } else {
            transcript_tracker.remove(child_id);
        }
    }
    Ok((child_id.to_owned(), us, inherited))
}

fn handle_release_cmd(
    eng: &mut EngineBackend,
    disk_cache: &DiskSessionCache,
    last_used: &mut HashMap<String, Instant>,
    forked_sessions: &mut HashSet<String>,
    transcript_tracker: &mut HashMap<String, TrackedTranscript>,
    active_slots: &[ActiveDecodeSlot],
    session_id: Option<String>,
) -> ReleaseResult {
    let mut released = Vec::new();
    match session_id {
        Some(sid) => {
            if !is_slot_active(active_slots, &sid) {
                disk_cache.remove_session(&sid);
                forked_sessions.remove(&sid);
                transcript_tracker.remove(&sid);
                if eng.session_tokens(&sid).is_some() {
                    eng.release_session(&sid);
                    last_used.remove(&sid);
                    released.push(sid);
                }
            }
        }
        None => {
            disk_cache.clear_user_sessions();
            transcript_tracker.retain(|sid, _| is_slot_active(active_slots, sid));
            for sid in eng.session_ids() {
                if !is_slot_active(active_slots, &sid) {
                    if sid.starts_with(SYSCACHE_PREFIX) && !disk_cache.has_session(&sid) {
                        disk_cache.spill_session(eng, &sid);
                    }
                    eng.release_session(&sid);
                    last_used.remove(&sid);
                    forked_sessions.remove(&sid);
                    released.push(sid);
                }
            }
        }
    }
    ReleaseResult {
        released,
        active_sessions: eng.active_sessions(),
        kv_pages_used: eng.used_pages(),
    }
}

struct PendingChat {
    session_id: String,
    parent_id: Option<String>,
    trace_tag: String,
    reset: bool,
    ephemeral: bool,
    is_stream: bool,
    prompt: PromptInput,
    media_images: Vec<Arc<EncodedImageEmbeddings>>,
    thinking_budget: usize,
    spec_k_override: Option<usize>,
    antiloop_streak: u32,
    sampling: SamplingParams,
    grammar: Option<CompiledGrammar>,
    cancel: Arc<AtomicBool>,
    event_tx: tokio_mpsc::UnboundedSender<ChatStreamEvent>,
}

struct PreparedChat {
    session_id: String,
    trace_tag: String,
    ephemeral: bool,
    is_stream: bool,
    keep_special_tokens: bool,
    prompt_opens_think: bool,
    thinking_budget: usize,
    effective_repeat_streak: u32,
    spec_k_override: Option<usize>,
    prompt_ids: Vec<u32>,
    media_spans: Vec<PromptMediaSpan>,
    total_prompt_tokens: usize,
    cached_tokens: usize,
    actual_reset: bool,
    sampling: SamplingParams,
    penalty_tracker: PenaltyTracker,
    recovery_post_think_penalties: Vec<u32>,
    turn_meta: Option<TranscriptTurnMeta>,
    abort_ckpt: Option<(EngineCheckpoint, Option<TrackedTranscript>)>,
    grammar: Option<CompiledGrammar>,
    t_start: Instant,
    moe_lookups_start: u64,
    moe_hits_start: u64,
    traj: Option<airig_trace::TrajectoryCollector>,
    cpu_cores_start: Vec<airig_trace::CoreUtilization>,
    cancel: Arc<AtomicBool>,
    event_tx: tokio_mpsc::UnboundedSender<ChatStreamEvent>,
}

fn extract_last_tool_call_tokens(
    tok: &airig_gguf::BpeTokenizer,
    prompt: &PromptInput,
) -> Vec<u32> {
    let msgs: &[Value] = match prompt {
        PromptInput::RichDsv41 { messages, .. }
        | PromptInput::RichQwen { messages, .. }
        | PromptInput::RichGlm { messages, .. } => messages,
        PromptInput::Legacy(_) => return Vec::new(),
    };
    for m in msgs.iter().rev() {
        if m.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        let Some(tcs) = m
            .get("tool_calls")
            .and_then(Value::as_array)
            .filter(|a| !a.is_empty())
        else {
            continue;
        };
        let mut buf = String::new();
        for tc in tcs {
            let func = tc.get("function").unwrap_or(tc);
            if let Some(n) = func.get("name").and_then(Value::as_str) {
                buf.push_str(n);
                buf.push(' ');
            }
            if let Some(a) = func.get("arguments") {
                match a {
                    Value::String(s) => buf.push_str(s),
                    other => buf.push_str(&other.to_string()),
                }
                buf.push('\n');
            }
        }
        if !buf.is_empty() {
            let mut encoded = tok.encode(&buf, false);
            if encoded.len() > PENALTY_POST_THINK_RECOVERY_TOKENS {
                let drop_n = encoded.len() - PENALTY_POST_THINK_RECOVERY_TOKENS;
                encoded.drain(..drop_n);
            }
            return encoded;
        }
    }
    Vec::new()
}

fn detect_syscache_prefix(eng: &EngineBackend, full_ids: &[u32]) -> Option<(String, usize)> {
    let tok = eng.tokenizer();
    let sys_len = if eng.is_glm5() {
        let user_tok = tok.token_id("<|user|>")?;
        full_ids.iter().position(|&t| t == user_tok)?
    } else if eng.is_deepseek41() {
        // DeepSeek-V4.1 uses its native 128-token NVMe Radix Block KV Cache
        // across arbitrary shared prefixes instead of reserving a second CoW slot.
        return None;
    } else {
        let sys_hdr = tok.encode("<|im_start|>system\n", true);
        if sys_hdr.is_empty() || !full_ids.starts_with(&sys_hdr) {
            return None;
        }
        let im_end = tok.token_id("<|im_end|>")?;
        let nl_ids = tok.encode("\n", false);
        let mut cursor = 0usize;
        while cursor < full_ids.len() && full_ids[cursor..].starts_with(&sys_hdr) {
            let rel_end = full_ids[cursor..].iter().position(|&t| t == im_end)?;
            cursor += rel_end + 1;
            if nl_ids.len() == 1 && full_ids.get(cursor) == Some(&nl_ids[0]) {
                cursor += 1;
            }
        }
        cursor
    };
    if sys_len < 256 || sys_len >= full_ids.len() {
        return None;
    }
    if let Some(vs) = tok.token_id("<|vision_start|>")
        && full_ids[..sys_len].contains(&vs)
    {
        return None;
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ eng.active_adapter_hash64();
    for &tok in &full_ids[..sys_len] {
        h ^= tok as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    Some((format!("{SYSCACHE_PREFIX}{h:016x}__"), sys_len))
}

fn resolve_adapter_path(spec: &str) -> Option<PathBuf> {
    let trimmed = spec.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("none") || trimmed.eq_ignore_ascii_case("base") {
        return None;
    }
    let direct = PathBuf::from(trimmed);
    if direct.is_file() || (direct.is_dir() && direct.join("adapter_model.safetensors").is_file()) {
        return Some(direct);
    }
    let clean = trimmed.strip_prefix("repo:").unwrap_or(trimmed);
    let data_home = resolve_data_home();
    let cand1 = data_home
        .join("adapters")
        .join(format!("{clean}.safetensors"));
    if cand1.is_file() {
        return Some(cand1);
    }
    let cand2 = data_home
        .join("adapters")
        .join(clean)
        .join("adapter_model.safetensors");
    if cand2.is_file() {
        return Some(cand2);
    }
    let cand3 = data_home.join("adapters").join(clean);
    if cand3.is_file() {
        return Some(cand3);
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn admit_chat_batch(
    eng: &mut EngineBackend,
    cur_loaded_model: &str,
    telem: &Arc<RwLock<TelemetrySnapshot>>,
    trace_store: &airig_trace::TrajectoryStore,
    sse_tx: &broadcast::Sender<String>,
    disk_cache: &DiskSessionCache,
    last_used: &mut HashMap<String, Instant>,
    forked_sessions: &mut HashSet<String>,
    transcript_tracker: &mut HashMap<String, TrackedTranscript>,
    active_slots: &mut Vec<ActiveDecodeSlot>,
    newly_admitted: &mut Vec<usize>,
    batch: Vec<PendingChat>,
) {
    if batch.is_empty() {
        return;
    }

    let mut protected_owned: Vec<String> = Vec::with_capacity(batch.len() * 2);
    for c in &batch {
        if is_request_cancelled(&c.cancel, &c.event_tx) {
            continue;
        }
        protected_owned.push(c.session_id.clone());
        if let Some(ref pid) = c.parent_id {
            protected_owned.push(pid.clone());
        }
    }
    let prot_refs: Vec<&str> = protected_owned.iter().map(|s| s.as_str()).collect();

    let estats_start = eng.stats_cached();
    let moe_lookups_start = estats_start.moe_lookups;
    let moe_hits_start = estats_start.moe_hits;

    let mut prepared: Vec<PreparedChat> = Vec::with_capacity(batch.len());
    for mut c in batch {
        if is_request_cancelled(&c.cancel, &c.event_tx) {
            continue;
        }
        let t_start = Instant::now();
        // Account for new recurrent slots already reserved by earlier `prepared` items in this batch
        // (whose slots are not allocated in `eng` until prefill runs below) so multi-request batches
        // always evict idle non-active sessions upfront instead of hitting `No free ... session slots`.
        let reserved_new_slots = prepared
            .iter()
            .filter(|p| eng.session_tokens(&p.session_id).is_none())
            .count();
        let mut iter_prot: Vec<&str> = prot_refs.clone();
        for p in &prepared {
            if !iter_prot.contains(&p.session_id.as_str()) {
                iter_prot.push(p.session_id.as_str());
            }
        }
        let need_one = reserved_new_slots + 1;
        let saved_post_think_for_recovery = transcript_tracker
            .get(&c.session_id)
            .map(|r| (r.repeat_streak, r.recent_post_think_tokens.clone()));
        let post_swarm_fork = if c.reset {
            forked_sessions.remove(&c.session_id);
            transcript_tracker.remove(&c.session_id);
            false
        } else {
            forked_sessions.remove(&c.session_id)
        };
        let mut did_fork = false;
        if let Some(ref pid) = c.parent_id
            && (c.reset || eng.session_tokens(&c.session_id).is_none())
        {
            if pid != &c.session_id && eng.session_tokens(&c.session_id).is_some() {
                eng.release_session(&c.session_id);
                last_used.remove(&c.session_id);
            }
            if eng.session_tokens(pid).is_none() && disk_cache.has_session(pid) {
                sweep_idle_and_lru(
                    eng,
                    disk_cache,
                    last_used,
                    active_slots,
                    &iter_prot,
                    need_one,
                    64,
                );
                if pid == &c.session_id {
                    if disk_cache.restore_file_as(eng, pid, &c.session_id) {
                        last_used.insert(c.session_id.clone(), t_start);
                        did_fork = true;
                    }
                } else {
                    let _ = disk_cache.restore_file_as(eng, pid, pid);
                }
            }
            if !did_fork {
                sweep_idle_and_lru(
                    eng,
                    disk_cache,
                    last_used,
                    active_slots,
                    &iter_prot,
                    need_one,
                    32,
                );
                if let Err(e) = eng.fork_session(pid, &c.session_id) {
                    let _ = c.event_tx.send(ChatStreamEvent::Error(e.to_string()));
                    continue;
                }
                last_used.insert(pid.clone(), t_start);
                if pid != &c.session_id
                    && let Some(parent_tr) = transcript_tracker.get(pid).cloned()
                {
                    transcript_tracker.insert(c.session_id.clone(), parent_tr);
                }
                did_fork = true;
            }
        } else if c.reset || eng.session_tokens(&c.session_id).is_none() {
            if c.reset {
                disk_cache.remove_session(&c.session_id);
                transcript_tracker.remove(&c.session_id);
                if eng.session_tokens(&c.session_id).is_some() {
                    eng.release_session(&c.session_id);
                    last_used.remove(&c.session_id);
                }
                sweep_idle_and_lru(
                    eng,
                    disk_cache,
                    last_used,
                    active_slots,
                    &iter_prot,
                    need_one,
                    64,
                );
            } else {
                sweep_idle_and_lru(
                    eng,
                    disk_cache,
                    last_used,
                    active_slots,
                    &iter_prot,
                    need_one,
                    64,
                );
                if !c.ephemeral && disk_cache.restore_file_as(eng, &c.session_id, &c.session_id) {
                    last_used.insert(c.session_id.clone(), t_start);
                }
            }
        } else {
            sweep_idle_and_lru(
                eng,
                disk_cache,
                last_used,
                active_slots,
                &iter_prot,
                reserved_new_slots,
                0,
            );
        }

        let (mut prompt_ids, mut total_prompt_tokens, mut cached_tokens, mut actual_reset) =
            build_prompt_ids_and_cache(
                eng,
                transcript_tracker,
                &c.session_id,
                did_fork || post_swarm_fork,
                c.reset,
                &c.prompt,
                c.sampling.max_tokens,
            );
        let mut media_spans: Vec<PromptMediaSpan> = Vec::new();
        if !c.media_images.is_empty()
            || (!actual_reset && !eng.session_media_spans(&c.session_id).is_empty())
        {
            let existing_spans = if actual_reset {
                Vec::new()
            } else {
                eng.session_media_spans(&c.session_id).to_vec()
            };
            match resolve_delta_or_full_media_spans(
                eng.tokenizer(),
                eng.is_deepseek41(),
                &existing_spans,
                &c.media_images,
                &mut prompt_ids,
                &mut total_prompt_tokens,
                &mut cached_tokens,
                &mut actual_reset,
                || encode_full_prompt_ids(eng, &c.prompt, c.sampling.max_tokens),
            ) {
                Ok(spans) => {
                    media_spans = spans;
                }
                Err(err) => {
                    let _ = c.event_tx.send(ChatStreamEvent::Error(err));
                    continue;
                }
            }
        }
        if actual_reset {
            transcript_tracker.remove(&c.session_id);
            if eng.session_tokens(&c.session_id).is_some() {
                disk_cache.remove_session(&c.session_id);
                eng.release_session(&c.session_id);
                last_used.remove(&c.session_id);
            }
        }

        let mut base_prot: Vec<&str> = prot_refs.clone();
        for p in &prepared {
            base_prot.push(p.session_id.as_str());
        }

        // Automatic System-Prefix CoW + NVMe Snapshot Cache (`__syscache_<hash>__`):
        // Caches large leading system+tools blocks in VRAM once AND persists `.airs` snapshots on NVMe.
        if actual_reset
            && !did_fork
            && let Some((sys_sid, sys_len)) = detect_syscache_prefix(eng, &prompt_ids)
        {
            let mut ext_prot: Vec<&str> = base_prot.clone();
            ext_prot.push(sys_sid.as_str());
            let sys_pages = sys_len.div_ceil(16) + 16;

            let mut restored_direct = false;
            if eng.session_tokens(&sys_sid).is_none() {
                let mut existing_sys: Vec<String> = eng
                    .session_ids()
                    .into_iter()
                    .filter(|s| s.starts_with(SYSCACHE_PREFIX) && !ext_prot.contains(&s.as_str()))
                    .collect();
                existing_sys.sort_by_key(|s| last_used.get(s).copied().unwrap_or(t_start));
                while existing_sys.len() >= MAX_SYSCACHE_SLOTS {
                    let old = existing_sys.remove(0);
                    if !disk_cache.has_session(&old) {
                        disk_cache.spill_session(eng, &old);
                    }
                    eng.release_session(&old);
                    last_used.remove(&old);
                }
                sweep_idle_and_lru(
                    eng,
                    disk_cache,
                    last_used,
                    active_slots,
                    &ext_prot,
                    2,
                    sys_pages,
                );
                if disk_cache.has_session(&sys_sid) {
                    if eng.free_recr_slots() >= 2 && eng.min_free_pages() >= sys_pages {
                        if disk_cache.restore_file_as(eng, &sys_sid, &sys_sid) {
                            last_used.insert(sys_sid.clone(), t_start);
                        }
                    } else if eng.free_recr_slots() >= 1
                        && eng.min_free_pages() >= sys_pages
                        && disk_cache.restore_file_as(eng, &sys_sid, &c.session_id)
                    {
                        restored_direct = true;
                        did_fork = true;
                        actual_reset = false;
                        cached_tokens = sys_len;
                        prompt_ids = prompt_ids[sys_len..].to_vec();
                        for sp in &mut media_spans {
                            sp.prompt_token_offset =
                                sp.prompt_token_offset.saturating_sub(sys_len);
                        }
                    }
                }
                if !restored_direct
                    && eng.session_tokens(&sys_sid).is_none()
                    && eng.free_recr_slots() >= 2
                    && eng.min_free_pages() >= sys_pages
                {
                    let sys_sp = SamplingParams {
                        max_tokens: 0,
                        temperature: 0.0,
                        top_k: 1,
                        top_p: 1.0,
                        ..SamplingParams::default()
                    };
                    refresh_telemetry(
                        eng,
                        cur_loaded_model,
                        None,
                        telem,
                        active_slots.len() + prepared.len() + 1,
                        false,
                    );
                    match eng.prefill_session_cancellable(
                        &sys_sid,
                        &prompt_ids[..sys_len],
                        true,
                        &sys_sp,
                        None,
                        Some(&c.cancel),
                    ) {
                        Ok(_) => {
                            disk_cache.spill_session(eng, &sys_sid);
                            last_used.insert(sys_sid.clone(), t_start);
                        }
                        Err(ModelError::Cancelled) => {
                            eng.release_session(&sys_sid);
                            last_used.remove(&sys_sid);
                            continue;
                        }
                        Err(_) => {
                            eng.release_session(&sys_sid);
                            last_used.remove(&sys_sid);
                        }
                    }
                }
            }

            if !restored_direct && eng.session_tokens(&sys_sid).is_some() {
                if eng.free_recr_slots() == 0 {
                    sweep_idle_and_lru(eng, disk_cache, last_used, active_slots, &ext_prot, 1, 16);
                }
                if eng.fork_session(&sys_sid, &c.session_id).is_ok() {
                    last_used.insert(sys_sid, t_start);
                    did_fork = true;
                    actual_reset = false;
                    cached_tokens = sys_len;
                    prompt_ids = prompt_ids[sys_len..].to_vec();
                    for sp in &mut media_spans {
                        sp.prompt_token_offset = sp.prompt_token_offset.saturating_sub(sys_len);
                    }
                }
            }
        }

        // Guarantee sufficient recurrent slots AND paged FP8 KV headroom (across trunk + MTP!)
        // for BOTH new and multi-turn continuation sessions before running batch prefill.
        let need_slot = usize::from(eng.session_tokens(&c.session_id).is_none());
        let pages_needed = prompt_ids.len().div_ceil(16)
            + c.sampling.max_tokens.min(256).div_ceil(16)
            + 8;
        sweep_idle_and_lru(
            eng,
            disk_cache,
            last_used,
            active_slots,
            &base_prot,
            need_slot,
            pages_needed,
        );

        let prev_tracked = (!actual_reset)
            .then(|| transcript_tracker.get(&c.session_id))
            .flatten();

        let effective_repeat_streak = c
            .antiloop_streak
            .max(prev_tracked.map_or(0, |r| r.repeat_streak))
            .max(saved_post_think_for_recovery.as_ref().map_or(0, |(s, _)| *s));

        // Cross-turn fixed-point breaker: if prior assistant turns on this session repeated their
        // `<think>` / `<tool_call>` token signature, apply bounded sampling nudges to break
        // induction-head lock-in without starving common words or punctuation.
        if c.grammar.is_none() && effective_repeat_streak > 0 {
            apply_repeat_streak_escalation(&mut c.sampling, effective_repeat_streak);
        }

        let recovery_post_think_penalties = if c.grammar.is_none() && effective_repeat_streak > 0 {
            let mut toks = prev_tracked
                .map(|r| r.recent_post_think_tokens.clone())
                .filter(|v| !v.is_empty())
                .or_else(|| {
                    saved_post_think_for_recovery
                        .as_ref()
                        .map(|(_, v)| v.clone())
                        .filter(|v| !v.is_empty())
                })
                .unwrap_or_default();
            if toks.is_empty() {
                toks = extract_last_tool_call_tokens(eng.tokenizer(), &c.prompt);
            }
            toks
        } else {
            Vec::new()
        };

        let penalty_tracker = {
            let mut seed: Vec<u32> = Vec::with_capacity(
                PENALTY_ASSISTANT_HISTORY_TOKENS + PENALTY_PROMPT_TAIL_TOKENS,
            );
            // Primary seed: session's own prior assistant-generated tokens (never wiped out by
            // large toolResult payloads!). Fall back to session token tail for untracked sessions.
            if let Some(rec) = prev_tracked
                && !rec.assistant_tokens.is_empty()
            {
                seed.extend_from_slice(&rec.assistant_tokens);
            } else if !recovery_post_think_penalties.is_empty() {
                seed.extend_from_slice(&recovery_post_think_penalties);
            } else if let Some(stoks) = (!actual_reset)
                .then(|| eng.session_tokens(&c.session_id))
                .flatten()
            {
                let keep_prev = PENALTY_ASSISTANT_HISTORY_TOKENS.min(stoks.len());
                seed.extend_from_slice(&stoks[stoks.len() - keep_prev..]);
            }
            seed.extend_from_slice(
                &prompt_ids[prompt_ids.len().saturating_sub(PENALTY_PROMPT_TAIL_TOKENS)..],
            );
            PenaltyTracker::new(
                &c.sampling,
                &seed,
                collect_penalty_exempt_tokens(eng.tokenizer()),
            )
        };
        if penalty_tracker.active {
            c.sampling.penalty_tokens = penalty_tracker.counts.clone();
        }

        let (keep_special_tokens, prompt_opens_think, turn_meta) = match &c.prompt {
            PromptInput::RichQwen { messages, opts } => {
                let meta = (!c.ephemeral && c.sampling.max_tokens > 0).then(|| {
                    TranscriptTurnMeta {
                        parser_kind: StreamParserKind::Qwen,
                        prompt_opens_think: opts.enable_thinking,
                        tools: opts.tools.clone(),
                        tools_hash: canonical_tools_digest(&opts.tools),
                        input_msg_digests: messages.iter().map(canonical_message_digest).collect(),
                    }
                });
                (true, opts.enable_thinking, meta)
            }
            PromptInput::RichGlm { messages, opts } => {
                let meta = (!c.ephemeral && c.sampling.max_tokens > 0).then(|| {
                    TranscriptTurnMeta {
                        parser_kind: StreamParserKind::Glm,
                        prompt_opens_think: opts.enable_thinking,
                        tools: opts.tools.clone(),
                        tools_hash: canonical_tools_digest(&opts.tools),
                        input_msg_digests: messages.iter().map(canonical_message_digest).collect(),
                    }
                });
                (true, opts.enable_thinking, meta)
            }
            PromptInput::RichDsv41 { messages, opts } => {
                let opens_think = format_dsv41_prompt_opens_think(messages, opts);
                let meta = (!c.ephemeral && c.sampling.max_tokens > 0).then(|| {
                    TranscriptTurnMeta {
                        parser_kind: StreamParserKind::Dsv41,
                        prompt_opens_think: opens_think,
                        tools: opts.tools.clone(),
                        tools_hash: canonical_tools_digest(&opts.tools),
                        input_msg_digests: messages.iter().map(canonical_message_digest).collect(),
                    }
                });
                (true, opens_think, meta)
            }
            PromptInput::Legacy(_) => {
                let structured = eng.is_glm5() || eng.is_qwen4() || eng.is_deepseek41();
                (structured, structured, None)
            }
        };

        let abort_ckpt = if !c.ephemeral
            && !actual_reset
            && eng
                .session_tokens(&c.session_id)
                .is_some_and(|t| !t.is_empty())
        {
            eng.capture_checkpoint(&c.session_id)
                .ok()
                .map(|ckpt| (ckpt, transcript_tracker.get(&c.session_id).cloned()))
        } else {
            None
        };

        if is_request_cancelled(&c.cancel, &c.event_tx) {
            if did_fork || c.ephemeral {
                eng.release_session(&c.session_id);
                last_used.remove(&c.session_id);
                transcript_tracker.remove(&c.session_id);
            }
            continue;
        }

        let cpu_cores_start = if airig_trace::trace_enabled() {
            eng.snapshot_cpu_cores()
        } else {
            Vec::new()
        };
        let traj = if airig_trace::trace_enabled() {
            Some(airig_trace::TrajectoryCollector::new(
                airig_trace::next_trajectory_id(&c.trace_tag),
                c.trace_tag.clone(),
                cur_loaded_model.to_owned(),
                eng.arch_name().to_owned(),
                eng.block_count(),
            ))
        } else {
            None
        };

        prepared.push(PreparedChat {
            session_id: c.session_id,
            trace_tag: c.trace_tag,
            ephemeral: c.ephemeral,
            is_stream: c.is_stream,
            keep_special_tokens,
            prompt_opens_think,
            thinking_budget: c.thinking_budget,
            effective_repeat_streak,
            spec_k_override: c.spec_k_override,
            prompt_ids,
            media_spans,
            total_prompt_tokens,
            cached_tokens,
            actual_reset,
            sampling: c.sampling,
            penalty_tracker,
            recovery_post_think_penalties,
            turn_meta,
            abort_ckpt,
            grammar: c.grammar,
            t_start,
            moe_lookups_start,
            moe_hits_start,
            traj,
            cpu_cores_start,
            cancel: c.cancel,
            event_tx: c.event_tx,
        });
    }

    if prepared.is_empty() {
        return;
    }

    // Reflect in-flight prefill slots in `/v1/status` immediately so long prefills are observable.
    refresh_telemetry(
        eng,
        cur_loaded_model,
        None,
        telem,
        active_slots.len() + prepared.len(),
        false,
    );

    let total_nt: usize = prepared.iter().map(|p| p.prompt_ids.len()).sum();
    let use_batched = prepared.len() > 1
        && total_nt <= eng.max_chunk_tokens()
        && prepared.iter().all(|p| p.media_spans.is_empty());
    let mut prefilled: Vec<(PreparedChat, u32, f64)> = Vec::with_capacity(prepared.len());

    if use_batched {
        let batch_new_slots = prepared
            .iter()
            .filter(|p| p.actual_reset || eng.session_tokens(&p.session_id).is_none())
            .count();
        let batch_pages = total_nt.div_ceil(16) + prepared.len() * 16;
        if batch_new_slots > 0 || eng.min_free_pages() < batch_pages {
            let batch_prot: Vec<&str> = prepared.iter().map(|p| p.session_id.as_str()).collect();
            sweep_idle_and_lru(
                eng,
                disk_cache,
                last_used,
                active_slots,
                &batch_prot,
                batch_new_slots,
                batch_pages,
            );
        }
        let prefill_res = {
            let mut reqs: Vec<BatchPrefillReq<'_>> = prepared
                .iter_mut()
                .map(|p| BatchPrefillReq {
                    session_id: &p.session_id,
                    prompt_tokens: &p.prompt_ids,
                    reset_session: p.actual_reset,
                    params: &p.sampling,
                    grammar: p.grammar.as_mut(),
                })
                .collect();
            eng.prefill_sessions_batch(&mut reqs)
        };
        match prefill_res {
            Ok((first_toks, prefill_ms)) => {
                for (p, first_tok) in prepared.into_iter().zip(first_toks) {
                    if is_request_cancelled(&p.cancel, &p.event_tx) {
                        rollback_or_release_aborted(
                            eng,
                            last_used,
                            transcript_tracker,
                            &p.session_id,
                            p.ephemeral,
                            p.abort_ckpt,
                        );
                        continue;
                    }
                    prefilled.push((p, first_tok, prefill_ms));
                }
            }
            Err(e) => {
                let msg = e.to_string();
                for p in prepared {
                    rollback_or_release_aborted(
                        eng,
                        last_used,
                        transcript_tracker,
                        &p.session_id,
                        p.ephemeral,
                        p.abort_ckpt,
                    );
                    let _ = p.event_tx.send(ChatStreamEvent::Error(msg.clone()));
                }
                return;
            }
        }
    } else {
        if prepared.len() > 1 {
            // BYIELD short-prompt skip-ahead: admit short uncached turns (< 2K tokens) ahead of
            // multi-second long prefills so interactive clients are not queued behind bulk reads.
            prepared.sort_by_key(|p| (p.prompt_ids.len() >= 2048, p.prompt_ids.len() / 512));
        }
        for mut p in prepared {
            if is_request_cancelled(&p.cancel, &p.event_tx) {
                rollback_or_release_aborted(
                    eng,
                    last_used,
                    transcript_tracker,
                    &p.session_id,
                    p.ephemeral,
                    p.abort_ckpt,
                );
                continue;
            }
            let need_slot = usize::from(p.actual_reset || eng.session_tokens(&p.session_id).is_none());
            let need_pages = p.prompt_ids.len().div_ceil(16) + 32;
            if (need_slot > 0 && eng.free_recr_slots() < need_slot)
                || eng.min_free_pages() < need_pages
            {
                let mut pf_prot: Vec<&str> = prot_refs.clone();
                if !pf_prot.contains(&p.session_id.as_str()) {
                    pf_prot.push(p.session_id.as_str());
                }
                for (done_p, _, _) in &prefilled {
                    if !pf_prot.contains(&done_p.session_id.as_str()) {
                        pf_prot.push(done_p.session_id.as_str());
                    }
                }
                sweep_idle_and_lru(
                    eng,
                    disk_cache,
                    last_used,
                    active_slots,
                    &pf_prot,
                    need_slot,
                    need_pages,
                );
            }
            let prev_col = airig_trace::swap_active_collector(p.traj.take());
            let pf_res = eng.prefill_session_multimodal_cancellable(
                &p.session_id,
                &p.prompt_ids,
                &p.media_spans,
                p.actual_reset,
                &p.sampling,
                p.grammar.as_mut(),
                Some(&p.cancel),
            );
            p.traj = airig_trace::swap_active_collector(prev_col);
            match pf_res {
                Ok((first_tok, prefill_ms)) => {
                    p.cached_tokens += eng.last_radix_disk_hit_tokens();
                    if is_request_cancelled(&p.cancel, &p.event_tx) {
                        rollback_or_release_aborted(
                            eng,
                            last_used,
                            transcript_tracker,
                            &p.session_id,
                            p.ephemeral,
                            p.abort_ckpt,
                        );
                        continue;
                    }
                    prefilled.push((p, first_tok, prefill_ms));
                }
                Err(ModelError::Cancelled) => {
                    rollback_or_release_aborted(
                        eng,
                        last_used,
                        transcript_tracker,
                        &p.session_id,
                        p.ephemeral,
                        p.abort_ckpt,
                    );
                }
                Err(e) => {
                    rollback_or_release_aborted(
                        eng,
                        last_used,
                        transcript_tracker,
                        &p.session_id,
                        p.ephemeral,
                        p.abort_ckpt,
                    );
                    let _ = p.event_tx.send(ChatStreamEvent::Error(e.to_string()));
                }
            }
        }
    }

    let end_think_tok = eng.tokenizer().token_id("</think>");
    let now_touch = Instant::now();
    for (mut prep, mut first_tok, prefill_ms) in prefilled {
        last_used.insert(prep.session_id.clone(), now_touch);
        // Prevent 0-token `<think></think>` reflex during loop recovery (`effective_repeat_streak > 0`):
        // if prefill immediately sampled `</think>` at token 0 despite `thinking_budget >= 32`,
        // forward a short natural reasoning opener so the model reasons through the recovery notice.
        let mut pre_nudge_ids: Vec<u32> = Vec::new();
        if prep.prompt_opens_think
            && prep.thinking_budget >= 32
            && prep.effective_repeat_streak > 0
            && prep.grammar.is_none()
            && end_think_tok == Some(first_tok)
        {
            let nudge = eng.tokenizer().encode("Let me check ", false);
            if !nudge.is_empty()
                && let Ok((next_tok, _)) = eng.prefill_session_cancellable(
                    &prep.session_id,
                    &nudge,
                    false,
                    &prep.sampling,
                    prep.grammar.as_mut(),
                    Some(&prep.cancel),
                )
            {
                pre_nudge_ids = nudge;
                first_tok = next_tok;
            }
        }
        let init_closed_think = !prep.prompt_opens_think || end_think_tok == Some(first_tok);
        let init_post_think_start = if !prep.prompt_opens_think {
            0
        } else if end_think_tok == Some(first_tok) {
            pre_nudge_ids.len() + 1
        } else {
            usize::MAX
        };

        let _ = prep.trace_tag;
        let init_last_think_byte = if !init_closed_think {
            eng.tokenizer().decode_token_bytes(first_tok).last().copied()
        } else {
            None
        };
        let mut slot = ActiveDecodeSlot {
            session_id: prep.session_id,
            ephemeral: prep.ephemeral,
            is_stream: prep.is_stream,
            keep_special_tokens: prep.keep_special_tokens,
            closed_think: init_closed_think,
            think_loop_aborted: false,
            last_think_byte: init_last_think_byte,
            pending_think_close: None,
            post_think_start: init_post_think_start,
            thinking_budget: prep.thinking_budget,
            spec_k_override: prep.spec_k_override,
            anchor_tok: first_tok,
            sampling: prep.sampling,
            penalty_tracker: prep.penalty_tracker,
            recovery_post_think_penalties: prep.recovery_post_think_penalties,
            injected_post_think_penalties: init_closed_think,
            turn_meta: prep.turn_meta,
            abort_ckpt: prep.abort_ckpt,
            grammar: prep.grammar,
            generated: Vec::new(),
            emitted_utf8_len: 0,
            prompt_tokens: prep.prompt_ids.len(),
            total_prompt_tokens: prep.total_prompt_tokens,
            cached_tokens: prep.cached_tokens,
            prefill_ms,
            t_start: prep.t_start,
            t_decode: Instant::now(),
            drafts_proposed: 0,
            drafts_accepted: 0,
            moe_lookups_start: prep.moe_lookups_start,
            moe_hits_start: prep.moe_hits_start,
            traj: prep.traj,
            cpu_cores_start: prep.cpu_cores_start,
            step_idx: 0,
            cancel: prep.cancel,
            event_tx: prep.event_tx,
        };

        if slot.sampling.max_tokens == 0 || eng.tokenizer().is_eos(first_tok) {
            record_completed_transcript(eng, transcript_tracker, &slot, "");
            let stats = finish_slot_stats(eng, &slot);
            let tid = finalize_slot_trajectory(
                eng,
                slot.traj.take(),
                &slot.cpu_cores_start,
                &stats,
                slot.total_prompt_tokens,
                slot.cached_tokens,
                &slot.session_id,
                trace_store,
                sse_tx,
            );
            let _ = slot.event_tx.send(ChatStreamEvent::Finished {
                full_text: String::new(),
                stats,
                total_prompt_tokens: slot.total_prompt_tokens,
                cached_tokens: slot.cached_tokens,
                stopped_by_eos: eng.tokenizer().is_eos(first_tok),
                trajectory_id: tid,
            });
            if slot.ephemeral {
                eng.release_session(&slot.session_id);
                last_used.remove(&slot.session_id);
            }
            continue;
        }

        for &nt in &pre_nudge_ids {
            slot.generated.push(nt);
            slot.penalty_tracker.push(nt);
        }
        slot.generated.push(first_tok);
        slot.penalty_tracker.push(first_tok);
        let grammar_done = if let Some(ref mut g) = slot.grammar {
            let ok = g.advance_token(eng.vocab_bytes(), first_tok);
            !ok || g.is_finished()
        } else {
            false
        };
        let done = grammar_done || slot.generated.len() >= slot.sampling.max_tokens;
        let decoded = if slot.is_stream {
            emit_utf8_delta(eng, &mut slot, done)
        } else if done {
            eng.tokenizer().decode(&slot.generated, !slot.keep_special_tokens)
        } else {
            String::new()
        };
        if done {
            record_completed_transcript(eng, transcript_tracker, &slot, &decoded);
            let stats = finish_slot_stats(eng, &slot);
            let tid = finalize_slot_trajectory(
                eng,
                slot.traj.take(),
                &slot.cpu_cores_start,
                &stats,
                slot.total_prompt_tokens,
                slot.cached_tokens,
                &slot.session_id,
                trace_store,
                sse_tx,
            );
            let _ = slot.event_tx.send(ChatStreamEvent::Finished {
                full_text: decoded,
                stats,
                total_prompt_tokens: slot.total_prompt_tokens,
                cached_tokens: slot.cached_tokens,
                stopped_by_eos: grammar_done,
                trajectory_id: tid,
            });
            if slot.ephemeral {
                eng.release_session(&slot.session_id);
                last_used.remove(&slot.session_id);
            }
            continue;
        }

        if is_request_cancelled(&slot.cancel, &slot.event_tx) {
            rollback_or_release_aborted(
                eng,
                last_used,
                transcript_tracker,
                &slot.session_id,
                slot.ephemeral,
                slot.abort_ckpt,
            );
            continue;
        }

        active_slots.push(slot);
        newly_admitted.push(active_slots.len() - 1);
    }
}

fn engine_worker_loop(
    init_eng: EngineBackend,
    init_model_id: String,
    init_engine_cfg: EngineConfig,
    rx: mpsc::Receiver<EngineCmd>,
    telem: Arc<RwLock<TelemetrySnapshot>>,
    active_tok: Arc<RwLock<Option<Arc<airig_gguf::BpeTokenizer>>>>,
    trace_store: Arc<airig_trace::TrajectoryStore>,
    sse_tx: broadcast::Sender<String>,
) {
    let _ = init_eng.bind_hip_thread();
    let mut disk_cache = DiskSessionCache::from_engine(&init_eng);
    let mut cur_adapter_spec: Option<String> = init_eng.active_adapter_name().map(|s| s.to_owned());
    let mut cur_loaded_model = init_model_id;
    let mut cur_engine_cfg = init_engine_cfg;
    let mut eng_opt: Option<EngineBackend> = Some(init_eng);
    let mut last_used: HashMap<String, Instant> = HashMap::new();
    let mut forked_sessions: HashSet<String> = HashSet::new();
    let mut transcript_tracker: HashMap<String, TrackedTranscript> = HashMap::new();
    let mut active_slots: Vec<ActiveDecodeSlot> = Vec::with_capacity(MAX_ACTIVE_SLOTS);
    let mut pending: VecDeque<EngineCmd> = VecDeque::new();
    let mut step_counter: u64 = 0;
    if let Some(ref eng) = eng_opt {
        refresh_telemetry(eng, &cur_loaded_model, None, &telem, 0, true);
    }

    loop {
        while let Ok(cmd) = rx.try_recv() {
            pending.push_back(cmd);
        }

        if active_slots.is_empty() && pending.is_empty() {
            match rx.recv_timeout(IDLE_SWEEP_INTERVAL) {
                Ok(cmd) => {
                    pending.push_back(cmd);
                    if matches!(pending.front(), Some(EngineCmd::Chat { .. })) {
                        let deadline = Instant::now() + COALESCE_WINDOW;
                        while pending.len() < MAX_ACTIVE_SLOTS {
                            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                                break;
                            };
                            match rx.recv_timeout(rem) {
                                Ok(next_cmd) => pending.push_back(next_cmd),
                                Err(mpsc::RecvTimeoutError::Timeout) => break,
                                Err(mpsc::RecvTimeoutError::Disconnected) => break,
                            }
                        }
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if let Some(ref mut eng) = eng_opt {
                        sweep_idle_and_lru(
                            eng,
                            &disk_cache,
                            &mut last_used,
                            &active_slots,
                            &[],
                            0,
                            0,
                        );
                        refresh_telemetry(eng, &cur_loaded_model, None, &telem, 0, true);
                    }
                    continue;
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }

        let mut state_mutated = false;
        let mut newly_admitted: Vec<usize> = Vec::new();
        let mut deferred = VecDeque::new();
        let mut chat_batch: Vec<PendingChat> = Vec::new();
        let mut swap_barrier = false;
        let mut encoded_vision_this_tick = false;

        while let Some(cmd) = pending.pop_front() {
            match cmd {
                EngineCmd::EncodeVisionImage {
                    image,
                    cancel,
                    reply,
                } => {
                    if cancel.load(Ordering::Acquire) {
                        let _ = reply.send(Err("vision encode cancelled".into()));
                        continue;
                    }
                    if swap_barrier || (!active_slots.is_empty() && encoded_vision_this_tick) {
                        deferred.push_back(EngineCmd::EncodeVisionImage {
                            image,
                            cancel,
                            reply,
                        });
                        continue;
                    }
                    let Some(ref mut eng) = eng_opt else {
                        let _ = reply.send(Err("no model loaded on GPU".into()));
                        continue;
                    };
                    trace_store.mark_request_activity();
                    let res = eng.encode_vision_image(&image).map_err(|e| e.to_string());
                    encoded_vision_this_tick = true;
                    state_mutated = true;
                    let _ = reply.send(res);
                }
                EngineCmd::SwapModel {
                    model_id,
                    engine_cfg,
                    reply,
                } => {
                    if !chat_batch.is_empty() {
                        if let Some(ref mut eng) = eng_opt {
                            admit_chat_batch(
                                eng,
                                &cur_loaded_model,
                                &telem,
                                &trace_store,
                                &sse_tx,
                                &disk_cache,
                                &mut last_used,
                                &mut forked_sessions,
                                &mut transcript_tracker,
                                &mut active_slots,
                                &mut newly_admitted,
                                std::mem::take(&mut chat_batch),
                            );
                            state_mutated = true;
                        } else {
                            for c in chat_batch.drain(..) {
                                let _ = c.event_tx.send(ChatStreamEvent::Error(
                                    "no model loaded on GPU".into(),
                                ));
                            }
                        }
                    }
                    if !active_slots.is_empty() {
                        swap_barrier = true;
                        deferred.push_back(EngineCmd::SwapModel {
                            model_id,
                            engine_cfg,
                            reply,
                        });
                        continue;
                    }
                    if cur_loaded_model == model_id && eng_opt.is_some() {
                        let _ = reply.send(Ok(cur_loaded_model.clone()));
                        continue;
                    }

                    if let Ok(mut w) = telem.write() {
                        w.swapping_to = Some(model_id.clone());
                    }
                    if let Some(ref mut old_eng) = eng_opt {
                        for sid in old_eng.session_ids() {
                            if !(sid.starts_with(SYSCACHE_PREFIX) && disk_cache.has_session(&sid)) {
                                disk_cache.spill_session(old_eng, &sid);
                            }
                            old_eng.release_session(&sid);
                        }
                    }
                    last_used.clear();
                    forked_sessions.clear();
                    transcript_tracker.clear();
                    cur_adapter_spec = None;

                    if can_fast_swap_adapter_only(&cur_engine_cfg, &engine_cfg)
                        && let Some(ref mut live_eng) = eng_opt
                    {
                        let t_fast = Instant::now();
                        let fast_res = match engine_cfg.adapter_path {
                            None => {
                                live_eng.clear_active_adapter();
                                Ok(())
                            }
                            Some(ref ap) => {
                                let key = ap
                                    .file_stem()
                                    .and_then(|s| s.to_str())
                                    .unwrap_or("model-adapter");
                                live_eng
                                    .load_and_activate_adapter(key, ap)
                                    .map(|_| ())
                                    .map_err(|e| {
                                        format!("failed to activate adapter '{}': {e}", ap.display())
                                    })
                            }
                        };
                        match fast_res {
                            Ok(()) => {
                                disk_cache = DiskSessionCache::from_engine(live_eng);
                                cur_adapter_spec =
                                    live_eng.active_adapter_name().map(|s| s.to_owned());
                                cur_loaded_model = model_id.clone();
                                cur_engine_cfg = engine_cfg;
                                eprintln!(
                                    "[airig-router] Fast-swapped GPU adapter model -> '{}' (active_adapter={:?}) in {:.2} ms",
                                    cur_loaded_model,
                                    cur_adapter_spec,
                                    t_fast.elapsed().as_secs_f64() * 1000.0,
                                );
                                refresh_telemetry(
                                    live_eng,
                                    &cur_loaded_model,
                                    None,
                                    &telem,
                                    0,
                                    false,
                                );
                                state_mutated = false;
                                let _ = reply.send(Ok(cur_loaded_model.clone()));
                                continue;
                            }
                            Err(err_msg) => {
                                cur_adapter_spec =
                                    live_eng.active_adapter_name().map(|s| s.to_owned());
                                refresh_telemetry(
                                    live_eng,
                                    &cur_loaded_model,
                                    None,
                                    &telem,
                                    0,
                                    false,
                                );
                                let _ = reply.send(Err(err_msg));
                                continue;
                            }
                        }
                    }

                    eprintln!(
                        "[airig-router] Hot-swapping GPU model: '{}' -> '{}'...",
                        cur_loaded_model, model_id
                    );
                    let t_swap = Instant::now();
                    // Strictly drop the old engine FIRST so all GPU VRAM is freed (< 200 MiB)
                    // before allocating weights and KV/GDN pools for the incoming model.
                    drop(eng_opt.take());

                    match EngineBackend::load(engine_cfg.clone()) {
                        Ok(new_eng) => {
                            let _ = new_eng.bind_hip_thread();
                            disk_cache = DiskSessionCache::from_engine(&new_eng);
                            cur_adapter_spec =
                                new_eng.active_adapter_name().map(|s| s.to_owned());
                            cur_loaded_model = model_id.clone();
                            cur_engine_cfg = engine_cfg;
                            let st = new_eng.stats();
                            eprintln!(
                                "[airig-router] Hot-swapped to '{}' [{}] in {:.2} s | VRAM free={}/{} MiB | MoE={}/{} layers ({}/{} experts) | MTP={}",
                                cur_loaded_model,
                                new_eng.arch_name(),
                                t_swap.elapsed().as_secs_f64(),
                                st.free_vram_mb,
                                st.total_vram_mb,
                                st.moe_gpu_layers,
                                st.moe_total_layers,
                                st.moe_gpu_experts,
                                st.moe_total_experts,
                                st.mtp_enabled,
                            );
                            refresh_telemetry(&new_eng, &cur_loaded_model, None, &telem, 0, false);
                            if let Ok(mut wt) = active_tok.write() {
                                *wt = Some(Arc::new(new_eng.tokenizer().clone()));
                            }
                            eng_opt = Some(new_eng);
                            state_mutated = false;
                            let _ = reply.send(Ok(cur_loaded_model.clone()));
                        }
                        Err(err) => {
                            let err_msg =
                                format!("failed to load model '{model_id}': {err}");
                            eprintln!(
                                "[airig-router] {err_msg}; restoring '{}'...",
                                cur_loaded_model
                            );
                            if !cur_engine_cfg.model_shards.is_empty()
                                && let Ok(restored) = EngineBackend::load(cur_engine_cfg.clone())
                            {
                                let _ = restored.bind_hip_thread();
                                disk_cache = DiskSessionCache::from_engine(&restored);
                                cur_adapter_spec =
                                    restored.active_adapter_name().map(|s| s.to_owned());
                                refresh_telemetry(
                                    &restored,
                                    &cur_loaded_model,
                                    None,
                                    &telem,
                                    0,
                                    true,
                                );
                                if let Ok(mut wt) = active_tok.write() {
                                    *wt = Some(Arc::new(restored.tokenizer().clone()));
                                }
                                eng_opt = Some(restored);
                            } else if let Ok(mut w) = telem.write() {
                                w.swapping_to = None;
                            }
                            let _ = reply.send(Err(err_msg));
                        }
                    }
                }
                EngineCmd::LoadAdapter {
                    adapter_spec,
                    reply,
                } => {
                    if !active_slots.is_empty() || !chat_batch.is_empty() {
                        swap_barrier = true;
                        deferred.push_back(EngineCmd::LoadAdapter {
                            adapter_spec,
                            reply,
                        });
                        continue;
                    }
                    let Some(ref mut eng) = eng_opt else {
                        let _ = reply.send(Err("no model loaded on GPU".into()));
                        continue;
                    };
                    for sid in eng.session_ids() {
                        if !(sid.starts_with(SYSCACHE_PREFIX) && disk_cache.has_session(&sid)) {
                            disk_cache.spill_session(eng, &sid);
                        }
                        eng.release_session(&sid);
                    }
                    last_used.clear();
                    transcript_tracker.clear();
                    let res = match adapter_spec {
                        None => {
                            eng.clear_active_adapter();
                            cur_adapter_spec = None;
                            Ok(None)
                        }
                        Some(ref s)
                            if s.trim().is_empty()
                                || s.eq_ignore_ascii_case("none")
                                || s.eq_ignore_ascii_case("base") =>
                        {
                            eng.clear_active_adapter();
                            cur_adapter_spec = None;
                            Ok(None)
                        }
                        Some(ref s) => match resolve_adapter_path(s) {
                            Some(ap) => match eng.load_and_activate_adapter(s, &ap) {
                                Ok(_hash64) => {
                                    cur_adapter_spec = Some(s.clone());
                                    let active_name =
                                        eng.active_adapter_name().unwrap_or(s).to_owned();
                                    Ok(Some(active_name))
                                }
                                Err(err) => Err(format!("failed to load adapter '{s}': {err}")),
                            },
                            None => Err(format!("adapter '{s}' not found")),
                        },
                    };
                    state_mutated = true;
                    let _ = reply.send(res);
                }
                EngineCmd::Fork {
                    parent_id,
                    child_id,
                    reply,
                } => {
                    if swap_barrier {
                        deferred.push_back(EngineCmd::Fork {
                            parent_id,
                            child_id,
                            reply,
                        });
                        continue;
                    }
                    let Some(ref mut eng) = eng_opt else {
                        let _ = reply.send(Err("no model loaded on GPU".into()));
                        continue;
                    };
                    if !chat_batch.is_empty() {
                        admit_chat_batch(
                            eng,
                            &cur_loaded_model,
                            &telem,
                            &trace_store,
                            &sse_tx,
                            &disk_cache,
                            &mut last_used,
                            &mut forked_sessions,
                            &mut transcript_tracker,
                            &mut active_slots,
                            &mut newly_admitted,
                            std::mem::take(&mut chat_batch),
                        );
                    }
                    let res = handle_fork_cmd(
                        eng,
                        &disk_cache,
                        &mut last_used,
                        &mut forked_sessions,
                        &mut transcript_tracker,
                        &active_slots,
                        &parent_id,
                        &child_id,
                    );
                    if let Ok((ref cid, fus, inh)) = res {
                        let ev = trace_store.push_event(
                            "cow_fork",
                            Some(cid.clone()),
                            json!({"parent_id": parent_id, "fork_latency_us": fus, "inherited_tokens": inh}),
                        );
                        if let Ok(v) = serde_json::to_value(&ev) {
                            emit_sse_packet(&sse_tx, "engine_event", &v);
                        }
                    }
                    state_mutated = true;
                    let _ = reply.send(res);
                }
                EngineCmd::Release { session_id, reply } => {
                    if swap_barrier {
                        deferred.push_back(EngineCmd::Release { session_id, reply });
                        continue;
                    }
                    let Some(ref mut eng) = eng_opt else {
                        let _ = reply.send(ReleaseResult {
                            released: Vec::new(),
                            active_sessions: 0,
                            kv_pages_used: 0,
                        });
                        continue;
                    };
                    if !chat_batch.is_empty() {
                        admit_chat_batch(
                            eng,
                            &cur_loaded_model,
                            &telem,
                            &trace_store,
                            &sse_tx,
                            &disk_cache,
                            &mut last_used,
                            &mut forked_sessions,
                            &mut transcript_tracker,
                            &mut active_slots,
                            &mut newly_admitted,
                            std::mem::take(&mut chat_batch),
                        );
                    }
                    let res = handle_release_cmd(
                        eng,
                        &disk_cache,
                        &mut last_used,
                        &mut forked_sessions,
                        &mut transcript_tracker,
                        &active_slots,
                        session_id,
                    );
                    state_mutated = true;
                    let _ = reply.send(res);
                }
                EngineCmd::Chat {
                    session_id,
                    parent_id,
                    adapter_spec,
                    trace_tag,
                    reset,
                    ephemeral,
                    is_stream,
                    prompt,
                    media_images,
                    thinking_budget,
                    spec_k_override,
                    antiloop_streak,
                    sampling,
                    grammar,
                    cancel,
                    event_tx,
                } => {
                    if is_request_cancelled(&cancel, &event_tx) {
                        continue;
                    }
                    if swap_barrier {
                        deferred.push_back(EngineCmd::Chat {
                            session_id,
                            parent_id,
                            adapter_spec,
                            trace_tag,
                            reset,
                            ephemeral,
                            is_stream,
                            prompt,
                            media_images,
                            thinking_budget,
                            spec_k_override,
                            antiloop_streak,
                            sampling,
                            grammar,
                            cancel,
                            event_tx,
                        });
                        continue;
                    }
                    let Some(ref mut eng) = eng_opt else {
                        let _ =
                            event_tx.send(ChatStreamEvent::Error("no model loaded on GPU".into()));
                        continue;
                    };
                    let target_adp = adapter_spec.clone().or_else(|| cur_adapter_spec.clone());
                    let adapter_mismatch = target_adp != cur_adapter_spec;
                    if adapter_mismatch && (!active_slots.is_empty() || !chat_batch.is_empty()) {
                        deferred.push_back(EngineCmd::Chat {
                            session_id,
                            parent_id,
                            adapter_spec,
                            trace_tag,
                            reset,
                            ephemeral,
                            is_stream,
                            prompt,
                            media_images,
                            thinking_budget,
                            spec_k_override,
                            antiloop_streak,
                            sampling,
                            grammar,
                            cancel,
                            event_tx,
                        });
                        continue;
                    }
                    if adapter_mismatch {
                        // Spill outgoing adapter's resident sessions before switching weight packs.
                        for sid in eng.session_ids() {
                            if !(sid.starts_with(SYSCACHE_PREFIX) && disk_cache.has_session(&sid)) {
                                disk_cache.spill_session(eng, &sid);
                            }
                            eng.release_session(&sid);
                            last_used.remove(&sid);
                            forked_sessions.remove(&sid);
                        }
                        transcript_tracker.clear();
                        if let Some(ref spec) = adapter_spec {
                            if spec.is_empty()
                                || spec.eq_ignore_ascii_case("none")
                                || spec.eq_ignore_ascii_case("base")
                            {
                                eng.clear_active_adapter();
                                cur_adapter_spec = None;
                            } else if let Some(ap) = resolve_adapter_path(spec) {
                                match eng.load_and_activate_adapter(spec, &ap) {
                                    Ok(_) => {
                                        cur_adapter_spec = Some(spec.clone());
                                    }
                                    Err(err) => {
                                        let _ = event_tx.send(ChatStreamEvent::Error(format!(
                                            "failed to load adapter '{spec}': {err}"
                                        )));
                                        continue;
                                    }
                                }
                            } else {
                                let _ = event_tx.send(ChatStreamEvent::Error(format!(
                                    "adapter '{spec}' not found"
                                )));
                                continue;
                            }
                        }
                        disk_cache = DiskSessionCache::from_engine(eng);
                    }

                    let slot_cap = eng.max_recr_slots().clamp(1, MAX_ACTIVE_SLOTS);
                    let dup_in_batch = chat_batch.iter().any(|c| c.session_id == session_id);
                    if active_slots.len() + chat_batch.len() >= slot_cap
                        || is_slot_active(&active_slots, &session_id)
                        || dup_in_batch
                    {
                        deferred.push_back(EngineCmd::Chat {
                            session_id,
                            parent_id,
                            adapter_spec,
                            trace_tag,
                            reset,
                            ephemeral,
                            is_stream,
                            prompt,
                            media_images,
                            thinking_budget,
                            spec_k_override,
                            antiloop_streak,
                            sampling,
                            grammar,
                            cancel,
                            event_tx,
                        });
                        continue;
                    }
                    chat_batch.push(PendingChat {
                        session_id,
                        parent_id,
                        trace_tag,
                        reset,
                        ephemeral,
                        is_stream,
                        prompt,
                        media_images,
                        thinking_budget,
                        spec_k_override,
                        antiloop_streak,
                        sampling,
                        grammar,
                        cancel,
                        event_tx,
                    });
                }
            }
        }
        let Some(ref mut eng) = eng_opt else {
            while let Some(c) = deferred.pop_front() {
                pending.push_back(c);
            }
            continue;
        };
        if !chat_batch.is_empty() {
            trace_store.mark_request_activity();
            admit_chat_batch(
                eng,
                &cur_loaded_model,
                &telem,
                &trace_store,
                &sse_tx,
                &disk_cache,
                &mut last_used,
                &mut forked_sessions,
                &mut transcript_tracker,
                &mut active_slots,
                &mut newly_admitted,
                chat_batch,
            );
            state_mutated = true;
            while let Ok(next_cmd) = rx.try_recv() {
                pending.push_back(next_cmd);
            }
        }
        while let Some(c) = deferred.pop_front() {
            pending.push_back(c);
        }

        if !newly_admitted.is_empty() {
            let now_decode = Instant::now();
            for idx in newly_admitted {
                active_slots[idx].t_decode = now_decode;
            }
        }

        if state_mutated && active_slots.is_empty() {
            refresh_telemetry(eng, &cur_loaded_model, None, &telem, 0, true);
        } else if state_mutated {
            refresh_telemetry(eng, &cur_loaded_model, None, &telem, active_slots.len(), false);
        }

        // Drop any slots whose HTTP client disconnected (e.g. interactive Ctrl+C / Escape abort),
        // rolling persistent sessions back cleanly to their pre-turn `EngineCheckpoint` (< 15 ms)
        // so half-generated `<think>` tokens never poison the next turn's KV+GDN cache.
        let mut dropped_any = false;
        for idx in (0..active_slots.len()).rev() {
            if is_request_cancelled(&active_slots[idx].cancel, &active_slots[idx].event_tx) {
                let slot = active_slots.remove(idx);
                rollback_or_release_aborted(
                    eng,
                    &mut last_used,
                    &mut transcript_tracker,
                    &slot.session_id,
                    slot.ephemeral,
                    slot.abort_ckpt,
                );
                dropped_any = true;
            }
        }
        if dropped_any {
            refresh_telemetry(
                eng,
                &cur_loaded_model,
                None,
                &telem,
                active_slots.len(),
                active_slots.is_empty(),
            );
        }

        if active_slots.is_empty() {
            continue;
        }

        // Proactively reclaim KV pages from idle cached sessions before active streams run low.
        let decode_pages_guard = active_slots.len() * 4 + 16;
        if eng.min_free_pages() < decode_pages_guard {
            sweep_idle_and_lru(
                eng,
                &disk_cache,
                &mut last_used,
                &active_slots,
                &[],
                0,
                decode_pages_guard,
            );
        }

        let d = eng.default_spec_k();
        let batch_spec_k = match active_slots.len() {
            1 => d,
            2 => {
                if let Some(ov) = std::env::var("AIRIG_BATCH2_SPEC_K")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                {
                    ov.min(d)
                } else if eng.is_deepseek41() {
                    // `mt12` (`Q8_0`/`F32` 4-token-prefetched + `gemm_splitk_f32_mt12` + `mb10`
                    // `MC_CHUNK=10` multi-bank MoE) runs fused batch=2 at full `spec_k = 4` +
                    // `OASD-5` (`<= 12` tokens) in a single weight-read pass (`143.8 ms/step`,
                    // beating staggered ping-pong's `172.4 ms/step` by `-16.6%`).
                    d
                } else {
                    d.min(2)
                }
            }
            _ => d.min(1),
        };

        let step_traj = active_slots
            .first_mut()
            .and_then(|s| {
                let st_idx = s.step_idx;
                s.step_idx = s.step_idx.saturating_add(1);
                let mut t = s.traj.take();
                if let Some(ref mut col) = t {
                    col.cur_step = Some(st_idx);
                }
                t
            });
        let prev_col = airig_trace::swap_active_collector(step_traj);
        let step_res = {
            let mut items: Vec<SwarmStepItem<'_>> = active_slots
                .iter_mut()
                .map(|slot| {
                    let base_sk = slot.spec_k_override.unwrap_or(batch_spec_k);
                    // Step 1 token at a time only inside the `<think>` soft-landing window so
                    // multi-token speculative bursts never jump past a sentence-ending `.` and
                    // force a hard chop mid-word; full `spec_k` resumes immediately after `</think>`.
                    let effective_sk = if !slot.closed_think
                        && slot.thinking_budget > 1
                        && slot.generated.len().saturating_add(base_sk) >= slot.thinking_budget
                    {
                        0
                    } else {
                        base_sk
                    };
                    SwarmStepItem {
                        session_id: slot.session_id.clone(),
                        anchor_tok: slot.anchor_tok,
                        max_new_tokens: slot.sampling.max_tokens.saturating_sub(slot.generated.len()),
                        spec_k: effective_sk,
                        temperature: slot.sampling.temperature,
                        top_k: slot.sampling.top_k,
                        top_p: slot.sampling.top_p,
                        min_p: slot.sampling.min_p,
                        presence_penalty: slot.sampling.presence_penalty,
                        frequency_penalty: slot.sampling.frequency_penalty,
                        repetition_penalty: slot.sampling.repetition_penalty,
                        penalty_tokens: &slot.penalty_tracker.counts,
                        grammar: slot.grammar.as_mut(),
                    }
                })
                .collect();
            eng.step_swarm_batch(&mut items)
        };
        let returned_traj = airig_trace::swap_active_collector(prev_col);
        if let Some(first_slot) = active_slots.first_mut() {
            first_slot.traj = returned_traj;
        }

        match step_res {
            Ok(outputs) => {
                let end_think_tok = eng.tokenizer().token_id("</think>");
                let mut tool_marker_ids: Vec<u32> = Vec::with_capacity(12);
                for lit in [
                    "｜DSML｜",
                    "<tool_call>",
                    "</tool_call>",
                    "<|call|>",
                    " invoke",
                    "invoke",
                    " parameter",
                    "parameter",
                    "<function=",
                ] {
                    if let Some(tid) = eng.tokenizer().token_id(lit) {
                        tool_marker_ids.push(tid);
                    }
                    let enc = eng.tokenizer().encode(lit, false);
                    if enc.len() == 1 && !tool_marker_ids.contains(&enc[0]) {
                        tool_marker_ids.push(enc[0]);
                    }
                }
                let close_think_ids = if eng.is_qwen4() || eng.is_deepseek41() {
                    eng.tokenizer().encode("</think>", true)
                } else if eng.is_glm5() {
                    eng.tokenizer().encode("\n</think>", true)
                } else {
                    eng.tokenizer().encode("\n</think>\n\n", true)
                };
                let close_think_ids_nl = if eng.is_qwen4() || eng.is_deepseek41() {
                    eng.tokenizer().encode("\n</think>", true)
                } else {
                    close_think_ids.clone()
                };
                let mut completed_indices: Vec<(usize, Option<(String, bool, bool)>)> = Vec::new();
                for (idx, out) in outputs.into_iter().enumerate() {
                    let slot = &mut active_slots[idx];
                    if is_request_cancelled(&slot.cancel, &slot.event_tx) {
                        completed_indices.push((idx, None));
                        continue;
                    }
                    slot.drafts_proposed += out.drafts_proposed;
                    slot.drafts_accepted += out.drafts_accepted;
                    for tok in out.emitted_tokens {
                        if slot.generated.len() >= slot.sampling.max_tokens {
                            break;
                        }
                        slot.generated.push(tok);
                        slot.penalty_tracker.push(tok);
                        if !slot.closed_think {
                            let tok_bytes = eng.tokenizer().decode_token_bytes(tok);
                            if let Some((close_pos, q)) = slot.pending_think_close.take() {
                                if tok_bytes.first() == Some(&q) {
                                    // Quoted `</think>`, "</think>", or '</think>': stay in <think>.
                                    if let Some(&last_b) = tok_bytes.last() {
                                        slot.last_think_byte = Some(last_b);
                                    }
                                } else {
                                    slot.closed_think = true;
                                    slot.post_think_start = close_pos;
                                }
                            }
                            if !slot.closed_think {
                                if end_think_tok == Some(tok) {
                                    if let Some(q) = slot
                                        .last_think_byte
                                        .filter(|&b| is_think_quote_byte(b))
                                    {
                                        slot.pending_think_close = Some((slot.generated.len(), q));
                                    } else {
                                        slot.closed_think = true;
                                        slot.post_think_start = slot.generated.len();
                                    }
                                } else if let Some(&last_b) = tok_bytes.last() {
                                    slot.last_think_byte = Some(last_b);
                                }
                            }
                        }
                    }
                    slot.anchor_tok = out.next_anchor_tok;
                    let mut done = out.finished || slot.generated.len() >= slot.sampling.max_tokens;
                    if done && !slot.closed_think && let Some((close_pos, _)) = slot.pending_think_close.take() {
                        slot.closed_think = true;
                        slot.post_think_start = close_pos;
                    }
                    let mut stopped_by_eos =
                        out.finished && eng.tokenizer().is_eos(out.next_anchor_tok);

                    // Enforce `thinking_budget_tokens` (with a +128-token 2-tier soft landing
                    // window evaluated on `slot.anchor_tok` — already the trailing element of
                    // `slot.generated` while awaiting its own forward pass into GPU KV — so
                    // `<think>` closes right on the sentence/paragraph/clause terminator without
                    // chopping mid-word or duplicating `slot.anchor_tok`) AND online `<think>` loop breaker:
                    let anchor_already_closes_think = end_think_tok == Some(slot.anchor_tok);
                    let cand_think_len = slot.generated.len();
                    let anchor_bytes = if !slot.closed_think && !anchor_already_closes_think {
                        eng.tokenizer().decode_token_bytes(slot.anchor_tok)
                    } else {
                        Vec::new()
                    };
                    let budget_hit = !slot.closed_think
                        && !anchor_already_closes_think
                        && slot.thinking_budget > 0
                        && cand_think_len >= slot.thinking_budget
                        && (slot.thinking_budget == 1
                            || cand_think_len
                                >= slot.thinking_budget + THINK_SOFT_LANDING_WINDOW
                            || {
                                let prev_bytes = if slot.generated.len() >= 2 {
                                    eng.tokenizer().decode_token_bytes(
                                        slot.generated[slot.generated.len() - 2],
                                    )
                                } else {
                                    Vec::new()
                                };
                                is_think_soft_landing_boundary(
                                    &prev_bytes,
                                    &anchor_bytes,
                                    cand_think_len - slot.thinking_budget,
                                )
                            });
                    let think_looped = !slot.closed_think
                        && !anchor_already_closes_think
                        && detect_thinking_loop(&slot.generated);
                    let premature_think_eos = stopped_by_eos && !slot.closed_think;
                    let last_byte_before_close = if !premature_think_eos {
                        anchor_bytes.last().copied().or(slot.last_think_byte)
                    } else {
                        slot.last_think_byte
                    };
                    let active_close_ids = if last_byte_before_close == Some(b'\n') {
                        &close_think_ids
                    } else {
                        &close_think_ids_nl
                    };
                    if ((!done && (budget_hit || think_looped)) || premature_think_eos)
                        && !is_request_cancelled(&slot.cancel, &slot.event_tx)
                        && slot.generated.len() + active_close_ids.len() + 2
                            < slot.sampling.max_tokens
                    {
                        if think_looped {
                            slot.think_loop_aborted = true;
                            if slot.grammar.is_none() {
                                apply_repeat_streak_escalation(&mut slot.sampling, 1);
                            }
                        }
                        let mut force_seq = Vec::with_capacity(1 + active_close_ids.len());
                        if !premature_think_eos {
                            // `slot.anchor_tok` is already in `slot.generated` and `slot.penalty_tracker`
                            // from `out.emitted_tokens`, while `eng`'s GPU KV still needs it forwarded.
                            force_seq.push(slot.anchor_tok);
                        }
                        force_seq.extend_from_slice(active_close_ids);
                        for &ct in active_close_ids {
                            slot.penalty_tracker.push(ct);
                        }
                        if !slot.injected_post_think_penalties
                            && !slot.recovery_post_think_penalties.is_empty()
                        {
                            for &pt in &slot.recovery_post_think_penalties {
                                slot.penalty_tracker.push(pt);
                            }
                            slot.injected_post_think_penalties = true;
                        }
                        if slot.penalty_tracker.active {
                            slot.sampling.penalty_tokens = slot.penalty_tracker.counts.clone();
                        }
                        if let Ok((after_think_tok, _)) = eng.prefill_session_cancellable(
                            &slot.session_id,
                            &force_seq,
                            false,
                            &slot.sampling,
                            slot.grammar.as_mut(),
                            Some(&slot.cancel),
                        ) {
                            slot.generated.extend_from_slice(active_close_ids);
                            slot.pending_think_close = None;
                            slot.closed_think = true;
                            slot.post_think_start = slot.generated.len();
                            slot.anchor_tok = after_think_tok;
                            if eng.tokenizer().is_eos(after_think_tok) {
                                done = true;
                                stopped_by_eos = true;
                            } else {
                                done = false;
                                stopped_by_eos = false;
                                slot.generated.push(after_think_tok);
                                slot.penalty_tracker.push(after_think_tok);
                                if slot.generated.len() >= slot.sampling.max_tokens {
                                    done = true;
                                }
                            }
                        }
                    }

                    // If `</think>` closed naturally during this decode step on a loop-recovery
                    // turn, re-inject the prior blocked tool-call tokens into `PenaltyTracker` now
                    // so a 1,500-token `<think>` cannot flush them out before `<｜DSML｜ calls>`.
                    if slot.closed_think
                        && !slot.injected_post_think_penalties
                        && !slot.recovery_post_think_penalties.is_empty()
                    {
                        for &pt in &slot.recovery_post_think_penalties {
                            slot.penalty_tracker.push(pt);
                        }
                        slot.injected_post_think_penalties = true;
                        if slot.penalty_tracker.active {
                            slot.sampling.penalty_tokens = slot.penalty_tracker.counts.clone();
                        }
                    }

                    if is_request_cancelled(&slot.cancel, &slot.event_tx) {
                        completed_indices.push((idx, None));
                        continue;
                    }

                    // Online post-`</think>` visible content loop breaker (exempting parallel
                    // tool-call boilerplate tags from non-adjacent shingle matching):
                    let mut content_loop_aborted = false;
                    if !done
                        && slot.closed_think
                        && slot.grammar.is_none()
                        && slot.post_think_start < slot.generated.len()
                        && detect_content_loop_with_exempt(
                            &slot.generated[slot.post_think_start..],
                            &tool_marker_ids,
                        )
                        .is_some()
                    {
                        content_loop_aborted = true;
                        done = true;
                        stopped_by_eos = true;
                    }

                    let decoded = if slot.is_stream {
                        emit_utf8_delta(eng, slot, done)
                    } else if done {
                        eng.tokenizer().decode(&slot.generated, !slot.keep_special_tokens)
                    } else {
                        String::new()
                    };
                    last_used.insert(slot.session_id.clone(), Instant::now());
                    if done {
                        completed_indices.push((
                            idx,
                            Some((decoded, stopped_by_eos, content_loop_aborted)),
                        ));
                    }
                }

                for (idx, finished_opt) in completed_indices.iter().rev() {
                    let mut slot = active_slots.remove(*idx);
                    match finished_opt {
                        Some((full_text, stopped_by_eos, content_loop_aborted)) => {
                            let parsed_meta = slot.turn_meta.as_ref().map(|meta| {
                                ActiveStreamParser::parse_full(
                                    meta.parser_kind,
                                    full_text,
                                    meta.prompt_opens_think,
                                    &meta.tools,
                                    0,
                                )
                            });
                            let unclosed_trunc_tool = parsed_meta
                                .as_ref()
                                .is_some_and(|p| p.truncated_tool_call && p.tool_calls.is_empty());
                            let norm_think_sigs = parsed_meta
                                .as_ref()
                                .map(|p| {
                                    crate::qwen_chat::normalized_reasoning_signatures(&p.reasoning)
                                })
                                .unwrap_or_default();
                            let duplicated_think = !norm_think_sigs.is_empty()
                                && slot
                                    .abort_ckpt
                                    .as_ref()
                                    .and_then(|(_, prev_tr)| prev_tr.as_ref())
                                    .is_some_and(|tr| {
                                        tr.recent_think_body_sigs
                                            .iter()
                                            .rev()
                                            .take(20)
                                            .any(|tb| norm_think_sigs.contains(tb))
                                    });
                            let evict_poisoned_think = !*content_loop_aborted
                                && !unclosed_trunc_tool
                                && (slot.think_loop_aborted || duplicated_think)
                                && parsed_meta.as_ref().is_some_and(|p| {
                                    !p.tool_calls.is_empty() || !p.content.trim().is_empty()
                                });
                            if !slot.ephemeral
                                && (*content_loop_aborted
                                    || unclosed_trunc_tool
                                    || evict_poisoned_think)
                            {
                                // Roll back persistent KV state to the pre-turn checkpoint so:
                                // (a) half-open looped `<｜DSML｜ calls>` tokens never corrupt VRAM KV, and
                                // (b) intra-`<think>` loop cutoffs or cross-turn duplicated `<think>`
                                //     monologues are physically evicted from GPU VRAM in < 50 us while
                                //     preserving 100% of the 100K-150K pre-turn KV prefix cache!
                                if let Some((ckpt, prev_tr)) = slot.abort_ckpt.take() {
                                    let _ = eng.restore_checkpoint(&slot.session_id, &ckpt);
                                    if let Some(mut tr) = prev_tr {
                                        if *content_loop_aborted
                                            || unclosed_trunc_tool
                                            || duplicated_think
                                        {
                                            tr.repeat_streak = tr.repeat_streak.saturating_add(1);
                                        }
                                        for sig in norm_think_sigs {
                                            if !tr.recent_think_body_sigs.contains(&sig) {
                                                tr.recent_think_body_sigs.push(sig);
                                            }
                                        }
                                        if tr.recent_think_body_sigs.len() > 24 {
                                            let drop_n = tr.recent_think_body_sigs.len() - 24;
                                            tr.recent_think_body_sigs.drain(..drop_n);
                                        }
                                        if (*content_loop_aborted || unclosed_trunc_tool)
                                            && slot.closed_think
                                            && slot.post_think_start < slot.generated.len()
                                        {
                                            tr.recent_post_think_tokens.extend_from_slice(
                                                &slot.generated[slot.post_think_start..],
                                            );
                                            if tr.recent_post_think_tokens.len()
                                                > PENALTY_POST_THINK_RECOVERY_TOKENS
                                            {
                                                let drop_n = tr.recent_post_think_tokens.len()
                                                    - PENALTY_POST_THINK_RECOVERY_TOKENS;
                                                tr.recent_post_think_tokens.drain(..drop_n);
                                            }
                                        }
                                        transcript_tracker.insert(slot.session_id.clone(), tr);
                                    } else {
                                        transcript_tracker.remove(&slot.session_id);
                                    }
                                    last_used.insert(slot.session_id.clone(), Instant::now());
                                } else {
                                    eng.release_session(&slot.session_id);
                                    last_used.remove(&slot.session_id);
                                    transcript_tracker.remove(&slot.session_id);
                                }
                            } else {
                                record_completed_transcript(
                                    eng,
                                    &mut transcript_tracker,
                                    &slot,
                                    full_text,
                                );
                            }
                            let stats = finish_slot_stats(eng, &slot);
                            let tid = finalize_slot_trajectory(
                                eng,
                                slot.traj.take(),
                                &slot.cpu_cores_start,
                                &stats,
                                slot.total_prompt_tokens,
                                slot.cached_tokens,
                                &slot.session_id,
                                &trace_store,
                                &sse_tx,
                            );
                            let _ = slot.event_tx.send(ChatStreamEvent::Finished {
                                full_text: full_text.clone(),
                                stats,
                                total_prompt_tokens: slot.total_prompt_tokens,
                                cached_tokens: slot.cached_tokens,
                                stopped_by_eos: *stopped_by_eos,
                                trajectory_id: tid,
                            });
                            if slot.ephemeral {
                                eng.release_session(&slot.session_id);
                                last_used.remove(&slot.session_id);
                            }
                        }
                        None => {
                            rollback_or_release_aborted(
                                eng,
                                &mut last_used,
                                &mut transcript_tracker,
                                &slot.session_id,
                                slot.ephemeral,
                                slot.abort_ckpt,
                            );
                        }
                    }
                }
                step_counter += 1;
                if !completed_indices.is_empty() || (step_counter & 15) == 0 {
                    refresh_telemetry(
                        eng,
                        &cur_loaded_model,
                        None,
                        &telem,
                        active_slots.len(),
                        active_slots.is_empty(),
                    );
                }
            }
            Err(e) => {
                let msg = e.to_string();
                for slot in active_slots.drain(..) {
                    let _ = slot.event_tx.send(ChatStreamEvent::Error(msg.clone()));
                    if slot.ephemeral {
                        eng.release_session(&slot.session_id);
                        last_used.remove(&slot.session_id);
                    } else if let Some((ckpt, prev_tr)) = slot.abort_ckpt {
                        let _ = eng.restore_checkpoint(&slot.session_id, &ckpt);
                        if let Some(tr) = prev_tr {
                            transcript_tracker.insert(slot.session_id.clone(), tr);
                        } else {
                            transcript_tracker.remove(&slot.session_id);
                        }
                    } else {
                        transcript_tracker.remove(&slot.session_id);
                    }
                }
                refresh_telemetry(eng, &cur_loaded_model, None, &telem, 0, true);
            }
        }
    }
}

fn resolve_initial_model_id(config: &SwarmConfig, base_cfg: &EngineConfig) -> (String, EngineConfig) {
    if let Some(first_shard) = base_cfg.model_shards.first()
        && let Some(m) = config.models.iter().find(|m| {
            m.shards
                .first()
                .is_some_and(|s| PathBuf::from(s) == *first_shard)
        })
    {
        return (m.id.clone(), build_engine_config_for_model(base_cfg, m));
    }
    if let Some(m) = config.find_local_model(&config.gateway.default_model) {
        let init_cfg = if base_cfg.model_shards.is_empty() {
            build_engine_config_for_model(base_cfg, m)
        } else {
            base_cfg.clone()
        };
        return (m.id.clone(), init_cfg);
    }
    (config.gateway.default_model.clone(), base_cfg.clone())
}

pub async fn serve(engine: impl Into<EngineBackend>, config: SwarmConfig) -> std::io::Result<()> {
    serve_with_base_config(engine, config, EngineConfig::default()).await
}

pub async fn serve_with_base_config(
    engine: impl Into<EngineBackend>,
    config: SwarmConfig,
    base_engine_cfg: EngineConfig,
) -> std::io::Result<()> {
    let engine = engine.into();
    let listener = TcpListener::bind(&config.gateway.listen).await?;
    let prepared_tls = if let Some(ref tls_addr) = config.gateway.tls_listen {
        match prepare_tls(
            tls_addr,
            config.gateway.tls_cert.as_deref(),
            config.gateway.tls_key.as_deref(),
            config.gateway.tls_auto_self_signed,
            &config.gateway.auth_rp_ids,
        ) {
            Ok(p) => {
                eprintln!(
                    "[airig-tls] Native HTTPS enabled on {} (mode={}, cert={})",
                    tls_addr,
                    p.info.mode,
                    p.info.cert_path.as_deref().unwrap_or("-")
                );
                Some((tls_addr.clone(), p))
            }
            Err(e) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("TLS setup failed: {e}"),
                ));
            }
        }
    } else {
        None
    };

    let tls_info = prepared_tls
        .as_ref()
        .map(|(_, p)| p.info.clone())
        .unwrap_or_default();
    let tls_ca_pem = prepared_tls
        .as_ref()
        .and_then(|(_, p)| p.ca_cert_pem.clone());

    let auth_store = Arc::new(PasskeyAuthStore::new(
        config.gateway.auth_passkey_enabled,
        config.gateway.auth_allow_loopback,
        config.gateway.auth_rp_ids.clone(),
        None,
    ));
    let tool_registry = Arc::new(ToolRegistry::from_env());

    let colab = ColabCircuitBreaker::from_config(&config);
    let (init_model_id, init_engine_cfg) = resolve_initial_model_id(&config, &base_engine_cfg);
    let trace_store = Arc::new(airig_trace::TrajectoryStore::default());
    let (sse_tx, _) = broadcast::channel(512);
    spawn_hw_sampler_task(Arc::clone(&trace_store), sse_tx.clone());
    let (cmd_tx, telemetry, active_tokenizer) = spawn_engine_worker(
        engine,
        init_model_id,
        init_engine_cfg,
        Arc::clone(&trace_store),
        sse_tx.clone(),
    );
    let autopilot = airig_autopilot::scheduler::NightlyAutopilotScheduler::new(
        resolve_repo_root_hint(),
        format!("http://{}", config.gateway.listen),
        true,
    );
    autopilot.start_background_ticker();
    {
        let mut ap_rx = autopilot.subscribe_events();
        let sse_fwd = sse_tx.clone();
        tokio::spawn(async move {
            while let Ok(ev) = ap_rx.recv().await {
                if let Ok(val) = serde_json::to_value(&ev) {
                    emit_sse_packet(&sse_fwd, "autopilot_event", &val);
                }
            }
        });
    }
    let state = Arc::new(RouterState {
        config,
        base_engine_cfg,
        swap_lock: Mutex::new(()),
        colab_breaker: Mutex::new(colab),
        metrics: RouterMetrics::default(),
        session_counter: AtomicU64::new(1),
        file_store: Arc::new(LocalFileStore::from_env()),
        audio_runtime: Arc::new(LocalAudioRuntime::from_env()),
        conversation_store: Arc::new(LocalConversationStore::from_env()),
        auth_store,
        tool_registry,
        tls_info,
        tls_ca_pem,
        media_ingest_sem: Arc::new(Semaphore::new(MEDIA_INGEST_CONCURRENCY)),
        active_tokenizer,
        active_conv_turns: std::sync::Mutex::new(HashMap::new()),
        cmd_tx,
        telemetry,
        trace_store,
        sse_tx,
        autopilot,
    });

    if let Some((tls_addr, prep)) = prepared_tls {
        let tls_listener = TcpListener::bind(&tls_addr).await?;
        let acceptor = prep.acceptor;
        let st_tls = Arc::clone(&state);
        tokio::spawn(async move {
            loop {
                match tls_listener.accept().await {
                    Ok((tcp_stream, peer_addr)) => {
                        let _ = tcp_stream.set_nodelay(true);
                        let acc = acceptor.clone();
                        let st = Arc::clone(&st_tls);
                        tokio::spawn(async move {
                            if let Ok(tls_stream) = acc.accept(tcp_stream).await {
                                let _ = handle_conn(
                                    RouterStream::Tls(Box::new(tls_stream)),
                                    peer_addr,
                                    true,
                                    st,
                                )
                                .await;
                            }
                        });
                    }
                    Err(_) => break,
                }
            }
        });
    }

    loop {
        let (stream, peer_addr) = listener.accept().await?;
        let _ = stream.set_nodelay(true);
        let st = Arc::clone(&state);
        tokio::spawn(async move {
            let _ = handle_conn(RouterStream::Plain(stream), peer_addr, false, st).await;
        });
    }
}

fn dummy_telemetry_snapshot() -> TelemetrySnapshot {
    TelemetrySnapshot {
        loaded_model: "tools-only".into(),
        arch_name: "tools-only".into(),
        is_glm5: false,
        is_qwen4: false,
        is_deepseek41: false,
        active_adapter: None,
        swapping_to: None,
        estats: EngineStats {
            device_name: "tools-only".into(),
            total_vram_mb: 0,
            free_vram_mb: 0,
            dense_vram_mb: 0,
            mtp_vram_mb: 0,
            moe_gpu_layers: 0,
            moe_total_layers: 0,
            moe_gpu_experts: 0,
            moe_total_experts: 0,
            moe_vram_mb: 0,
            kv_state_vram_mb: 0,
            mtp_enabled: false,
            qsa_enabled: false,
            moe_lookups: 0,
            moe_hits: 0,
            moe_hit_rate: 0.0,
            drafts_proposed: 0,
            drafts_accepted: 0,
            draft_accept_rate: 0.0,
            vision_enabled: false,
            mmproj_name: None,
            vision_cache_hits: 0,
            vision_cache_misses: 0,
        },
        kv_pages_used: 0,
        kv_pages_total: 0,
        active_sessions: 0,
        max_recr_slots: 0,
        active_decode_slots: 0,
        cpu_pinned_workers: 0,
        default_spec_k: 0,
        vision_hp: None,
        quant: airig_trace::QuantIntegrityAttestation::default(),
    }
}

/// Serve only the tool registry endpoints (`/v1/tools*`) without loading a model.
/// This is intended for offline tool verification and skill discovery checks.
pub async fn serve_tools_only(config: SwarmConfig) -> std::io::Result<()> {
    let listener = TcpListener::bind(&config.gateway.listen).await?;
    let auth_store = Arc::new(PasskeyAuthStore::new(
        config.gateway.auth_passkey_enabled,
        config.gateway.auth_allow_loopback,
        config.gateway.auth_rp_ids.clone(),
        None,
    ));
    let tool_registry = Arc::new(ToolRegistry::from_env());
    let colab = ColabCircuitBreaker::from_config(&config);
    let trace_store = Arc::new(airig_trace::TrajectoryStore::default());
    let (sse_tx, _) = broadcast::channel(512);
    let (cmd_tx, _rx) = mpsc::channel::<EngineCmd>();
    let telemetry = Arc::new(RwLock::new(dummy_telemetry_snapshot()));
    let autopilot = airig_autopilot::scheduler::NightlyAutopilotScheduler::new(
        resolve_repo_root_hint(),
        format!("http://{}", config.gateway.listen),
        true,
    );
    let state = Arc::new(RouterState {
        config,
        base_engine_cfg: EngineConfig::default(),
        swap_lock: Mutex::new(()),
        colab_breaker: Mutex::new(colab),
        metrics: RouterMetrics::default(),
        session_counter: AtomicU64::new(1),
        file_store: Arc::new(LocalFileStore::from_env()),
        audio_runtime: Arc::new(LocalAudioRuntime::from_env()),
        conversation_store: Arc::new(LocalConversationStore::from_env()),
        auth_store,
        tool_registry,
        tls_info: TlsRuntimeInfo::default(),
        tls_ca_pem: None,
        media_ingest_sem: Arc::new(Semaphore::new(MEDIA_INGEST_CONCURRENCY)),
        active_tokenizer: Arc::new(RwLock::new(None)),
        active_conv_turns: std::sync::Mutex::new(HashMap::new()),
        cmd_tx,
        telemetry,
        trace_store,
        sse_tx,
        autopilot,
    });
    loop {
        let (stream, peer_addr) = listener.accept().await?;
        let _ = stream.set_nodelay(true);
        let st = Arc::clone(&state);
        tokio::spawn(async move {
            let _ = handle_conn(RouterStream::Plain(stream), peer_addr, false, st).await;
        });
    }
}

pub async fn start_background(
    engine: impl Into<EngineBackend>,
    config: SwarmConfig,
) -> std::io::Result<(RouterHandle, tokio::task::JoinHandle<()>)> {
    let engine = engine.into();
    let base_engine_cfg = EngineConfig::default();
    let listener = TcpListener::bind(&config.gateway.listen).await?;
    let local_addr = listener.local_addr()?;
    let colab = ColabCircuitBreaker::from_config(&config);
    let (init_model_id, init_engine_cfg) = resolve_initial_model_id(&config, &base_engine_cfg);
    let trace_store = Arc::new(airig_trace::TrajectoryStore::default());
    let (sse_tx, _) = broadcast::channel(512);
    spawn_hw_sampler_task(Arc::clone(&trace_store), sse_tx.clone());
    let (cmd_tx, telemetry, active_tokenizer) = spawn_engine_worker(
        engine,
        init_model_id,
        init_engine_cfg,
        Arc::clone(&trace_store),
        sse_tx.clone(),
    );
    let auth_store = Arc::new(PasskeyAuthStore::new(
        config.gateway.auth_passkey_enabled,
        config.gateway.auth_allow_loopback,
        config.gateway.auth_rp_ids.clone(),
        None,
    ));
    let tool_registry = Arc::new(ToolRegistry::from_env());
    let autopilot = airig_autopilot::scheduler::NightlyAutopilotScheduler::new(
        resolve_repo_root_hint(),
        format!("http://{}", local_addr),
        true,
    );
    let state = Arc::new(RouterState {
        config,
        base_engine_cfg,
        swap_lock: Mutex::new(()),
        colab_breaker: Mutex::new(colab),
        metrics: RouterMetrics::default(),
        session_counter: AtomicU64::new(1),
        file_store: Arc::new(LocalFileStore::from_env()),
        audio_runtime: Arc::new(LocalAudioRuntime::from_env()),
        conversation_store: Arc::new(LocalConversationStore::from_env()),
        auth_store,
        tool_registry,
        tls_info: TlsRuntimeInfo::default(),
        tls_ca_pem: None,
        media_ingest_sem: Arc::new(Semaphore::new(MEDIA_INGEST_CONCURRENCY)),
        active_tokenizer,
        active_conv_turns: std::sync::Mutex::new(HashMap::new()),
        cmd_tx,
        telemetry,
        trace_store,
        sse_tx,
        autopilot,
    });
    let st_loop = Arc::clone(&state);
    let join = tokio::spawn(async move {
        loop {
            match listener.accept().await {
                Ok((stream, peer_addr)) => {
                    let _ = stream.set_nodelay(true);
                    let st = Arc::clone(&st_loop);
                    tokio::spawn(async move {
                        let _ =
                            handle_conn(RouterStream::Plain(stream), peer_addr, false, st).await;
                    });
                }
                Err(_) => break,
            }
        }
    });
    Ok((RouterHandle { local_addr, state }, join))
}

enum HttpReadResult {
    Request((String, String, HashMap<String, String>, Vec<u8>)),
    BadRequest(&'static str),
    PayloadTooLarge(usize),
    Eof,
}

/// Fast-reject non-HTTP/TLS prefixes (such as a browser HTTPS-First TLS `ClientHello`
/// starting with `0x16 0x03`) before waiting indefinitely for `\r\n\r\n`.
pub fn classify_http_request_prefix(buf: &[u8]) -> Option<&'static str> {
    if buf.is_empty() {
        return None;
    }
    if buf[0] == 0x16 || (buf.len() >= 3 && buf[0] == 0x80 && buf[2] == 0x01) {
        return Some(
            "Plain HTTP server received an HTTPS/TLS handshake; use http:// or terminate TLS via a local proxy (e.g. tailscale serve).",
        );
    }
    if !buf[0].is_ascii_uppercase() {
        return Some("Malformed HTTP request line (expected plain HTTP/1.x).");
    }
    let req_line_end = buf
        .windows(2)
        .position(|w| w == b"\r\n")
        .unwrap_or(buf.len());
    if buf[..req_line_end]
        .iter()
        .any(|&b| b < 0x20 || b == 0x7f)
    {
        return Some("Malformed HTTP request line (invalid control bytes).");
    }
    None
}

fn max_http_body_bytes() -> usize {
    std::env::var("AIRIG_MAX_BODY_MB")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&mb| mb > 0)
        .unwrap_or(DEFAULT_MAX_HTTP_BODY_MB)
        .saturating_mul(1024 * 1024)
}

async fn read_http_request<S: AsyncRead + AsyncWrite + Unpin>(
    stream: &mut S,
) -> std::io::Result<HttpReadResult> {
    let max_body = max_http_body_bytes();
    let mut buf = Vec::with_capacity(8192);
    let mut tmp = vec![0u8; 64 * 1024];
    let header_end = match tokio::time::timeout(HEADER_READ_TIMEOUT, async {
        loop {
            let n = stream.read(&mut tmp).await?;
            if n == 0 {
                return Ok::<Result<usize, HttpReadResult>, std::io::Error>(Err(
                    HttpReadResult::Eof,
                ));
            }
            buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                return Ok(Ok(pos + 4));
            }
            if let Some(reason) = classify_http_request_prefix(&buf) {
                return Ok(Err(HttpReadResult::BadRequest(reason)));
            }
            if buf.len() > HEADER_CAP_BYTES {
                return Ok(Err(HttpReadResult::Eof));
            }
        }
    })
    .await
    {
        Ok(Ok(Ok(end))) => end,
        Ok(Ok(Err(early))) => return Ok(early),
        Ok(Err(e)) => return Err(e),
        Err(_) => return Ok(HttpReadResult::Eof),
    };

    let head_str = String::from_utf8_lossy(&buf[..header_end]);
    let mut lines = head_str.lines();
    let req_line = match lines.next() {
        Some(l) => l,
        None => return Ok(HttpReadResult::Eof),
    };
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_owned();
    let path = parts.next().unwrap_or("").to_owned();

    let mut content_len = 0usize;
    let mut is_chunked = false;
    let mut headers = HashMap::new();
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_owned();
            if key == "content-length" {
                content_len = val.parse().unwrap_or(0);
            } else if key == "transfer-encoding"
                && val.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            }
            headers.insert(key, val);
        }
    }

    if !is_chunked && content_len > max_body {
        return Ok(HttpReadResult::PayloadTooLarge(max_body));
    }

    // RFC 9110 Section 10.1.1 `Expect: 100-continue`: reply immediately after validating
    // `Content-Length <= max_body` so `curl`, `httpx`, and SDK uploads avoid the 1,000 ms stall.
    if headers
        .get("expect")
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("100-continue"))
        && (is_chunked || buf.len().saturating_sub(header_end) < content_len)
    {
        stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").await?;
        stream.flush().await?;
    }

    if is_chunked {
        let mut raw = buf[header_end..].to_vec();
        let mut body = Vec::new();
        let mut cursor = 0usize;
        loop {
            let line_end = loop {
                if let Some(rel) = raw[cursor..].windows(2).position(|w| w == b"\r\n") {
                    break cursor + rel;
                }
                let n = stream.read(&mut tmp).await?;
                if n == 0 {
                    return Ok(HttpReadResult::Request((method, path, headers, body)));
                }
                raw.extend_from_slice(&tmp[..n]);
            };
            let size_line = String::from_utf8_lossy(&raw[cursor..line_end]);
            let hex_part = size_line.split(';').next().unwrap_or("").trim();
            let Ok(chunk_len) = usize::from_str_radix(hex_part, 16) else {
                return Ok(HttpReadResult::Eof);
            };
            cursor = line_end + 2;
            if chunk_len == 0 {
                break;
            }
            if body.len().saturating_add(chunk_len) > max_body {
                return Ok(HttpReadResult::PayloadTooLarge(max_body));
            }
            while raw.len() < cursor + chunk_len + 2 {
                let n = stream.read(&mut tmp).await?;
                if n == 0 {
                    break;
                }
                raw.extend_from_slice(&tmp[..n]);
            }
            let avail = raw.len().saturating_sub(cursor).min(chunk_len);
            body.extend_from_slice(&raw[cursor..cursor + avail]);
            cursor = (cursor + chunk_len + 2).min(raw.len());
            if cursor > 256 * 1024 {
                raw.drain(..cursor);
                cursor = 0;
            }
        }
        return Ok(HttpReadResult::Request((method, path, headers, body)));
    }

    let mut body = buf[header_end..].to_vec();
    if content_len > body.len() {
        body.reserve(content_len - body.len());
    }
    while body.len() < content_len {
        let n = stream.read(&mut tmp).await?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(content_len);
    Ok(HttpReadResult::Request((method, path, headers, body)))
}

async fn write_http_response<W: AsyncWrite + Unpin>(
    stream: &mut W,
    status: &str,
    content_type: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, PUT, DELETE, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, Expect, X-Airig-Trace-Tag, X-File-Name, X-File-Purpose\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes()).await?;
    stream.write_all(body).await?;
    stream.flush().await
}

async fn write_http_response_with_headers<W: AsyncWrite + Unpin>(
    stream: &mut W,
    status: &str,
    content_type: &str,
    extra_headers: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, PUT, DELETE, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, Expect, X-Airig-Trace-Tag, X-File-Name, X-File-Purpose\r\n{extra_headers}Content-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes()).await?;
    stream.write_all(body).await?;
    stream.flush().await
}

fn parse_query_param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == key
        {
            return Some(v);
        }
    }
    None
}

fn percent_decode_query_val(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(v) = u8::from_str_radix(&raw[i + 1..i + 3], 16)
        {
            out.push(v);
            i += 3;
            continue;
        } else if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn parse_query_param_decoded(query: &str, key: &str) -> Option<String> {
    parse_query_param(query, key).map(percent_decode_query_val)
}

fn is_unauthenticated_route(method: &str, route_path: &str) -> bool {
    if method == "OPTIONS" {
        return true;
    }
    if (method == "GET" || method == "HEAD")
        && (resolve_web_asset(route_path).is_some()
            || route_path == "/health"
            || route_path == "/v1/auth/status"
            || route_path == "/v1/tls/ca.crt")
    {
        return true;
    }
    matches!(
        (method, route_path),
        ("POST", "/v1/auth/login/options")
            | ("POST", "/v1/auth/login/verify")
            | ("POST", "/v1/auth/register/options")
            | ("POST", "/v1/auth/register/verify")
            | ("POST", "/v1/auth/logout")
    )
}

fn infer_request_origin(headers: &HashMap<String, String>, is_native_tls: bool) -> String {
    if let Some(o) = headers.get("origin") {
        let trimmed = o.trim();
        if !trimmed.is_empty() && trimmed != "null" {
            return trimmed.to_owned();
        }
    }
    let scheme = if is_request_https(is_native_tls, headers) {
        "https"
    } else {
        "http"
    };
    let host = headers
        .get("host")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .unwrap_or("localhost");
    format!("{scheme}://{host}")
}

pub fn verify_same_origin_post(headers: &HashMap<String, String>) -> Result<(), &'static str> {
    if let Some(origin) = headers.get("origin") {
        let trimmed = origin.trim();
        if !trimmed.is_empty() {
            if trimmed.eq_ignore_ascii_case("null") {
                return Err("Null Origin POST rejected");
            }
            let parsed = reqwest::Url::parse(trimmed).map_err(|_| "Malformed Origin header")?;
            let host_part = parsed.host_str().ok_or("Malformed Origin header")?;
            let orig_host = match parsed.port() {
                Some(p) => format!("{host_part}:{p}"),
                None => host_part.to_owned(),
            };
            if let Some(req_host) = headers.get("host").map(|s| s.trim()).filter(|s| !s.is_empty())
                && !orig_host.eq_ignore_ascii_case(req_host)
            {
                return Err("Cross-origin POST rejected");
            }
        }
    }
    Ok(())
}

fn http_status_line(code: u16) -> &'static str {
    match code {
        200 => "200 OK",
        201 => "201 Created",
        202 => "202 Accepted",
        204 => "204 No Content",
        400 => "400 Bad Request",
        401 => "401 Unauthorized",
        403 => "403 Forbidden",
        404 => "404 Not Found",
        409 => "409 Conflict",
        429 => "429 Too Many Requests",
        502 => "502 Bad Gateway",
        503 => "503 Service Unavailable",
        _ => "500 Internal Server Error",
    }
}

fn resolve_repo_root_hint() -> PathBuf {
    airig_autopilot::resolve_autopilot_repo_root(None)
}

fn build_control_status_json(state: &RouterState) -> Value {
    let snap = state.telemetry.read().unwrap().clone();
    let est = &snap.estats;
    json!({
        "status": "ok",
        "engine": "ai-rig",
        "model": snap.loaded_model,
        "arch": snap.arch_name,
        "swapping_to": snap.swapping_to,
        "gpu": {
            "device": est.device_name,
            "total_vram_mb": est.total_vram_mb,
            "free_vram_mb": est.free_vram_mb,
            "dense_vram_mb": est.dense_vram_mb,
            "mtp_vram_mb": est.mtp_vram_mb,
            "moe_gpu_layers": est.moe_gpu_layers,
            "moe_total_layers": est.moe_total_layers,
            "moe_gpu_experts": est.moe_gpu_experts,
            "moe_total_experts": est.moe_total_experts,
            "moe_vram_mb": est.moe_vram_mb,
            "kv_state_vram_mb": est.kv_state_vram_mb,
            "mtp_enabled": est.mtp_enabled,
            "qsa_enabled": est.qsa_enabled,
        },
        "moe": {
            "lookups": est.moe_lookups,
            "hits": est.moe_hits,
            "hit_rate": est.moe_hit_rate,
        },
        "speculative": {
            "mtp_enabled": est.mtp_enabled,
            "default_spec_k": snap.default_spec_k,
            "drafts_proposed": est.drafts_proposed,
            "drafts_accepted": est.drafts_accepted,
            "accept_rate": est.draft_accept_rate,
        },
        "scheduler": {
            "kv_pages_used": snap.kv_pages_used,
            "kv_pages_total": snap.kv_pages_total,
            "max_active_slots": MAX_ACTIVE_SLOTS,
            "max_recr_slots": snap.max_recr_slots,
            "active_sessions": snap.active_sessions,
            "active_decode_slots": snap.active_decode_slots,
        },
        "quant_integrity": snap.quant,
        "trace_level": airig_trace::trace_level().as_str(),
    })
}

async fn handle_control_plane_route(
    mut stream: RouterStream,
    method: &str,
    route_path: &str,
    headers: &HashMap<String, String>,
    body: &[u8],
    state: &RouterState,
) -> std::io::Result<()> {
    if method == "POST"
        && let Err(reason) = verify_same_origin_post(headers)
    {
        return write_http_response(
            &mut stream,
            "403 Forbidden",
            "application/json",
            json!({ "error": reason }).to_string().as_bytes(),
        )
        .await;
    }

    if method == "GET" && route_path == "/v1/control/stream" {
        let (mut rd, mut wr) = tokio::io::split(stream);
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache, no-transform\r\nX-Accel-Buffering: no\r\nConnection: keep-alive\r\n\r\n";
        wr.write_all(hdr.as_bytes()).await?;
        wr.write_all(b"event: control_plane_status\ndata: {\"online\":true}\n\n")
            .await?;
        let init_status = json!({
            "online": true,
            "mode": "online",
            "status": build_control_status_json(state),
        });
        wr.write_all(format!("event: airig_status\ndata: {init_status}\n\n").as_bytes())
            .await?;
        wr.flush().await?;

        let mut sse_rx = state.sse_tx.subscribe();
        let disconnect = wait_client_disconnect_io(&mut rd);
        tokio::pin!(disconnect);
        loop {
            tokio::select! {
                biased;
                _ = &mut disconnect => break,
                msg_res = sse_rx.recv() => match msg_res {
                    Ok(pkt) => {
                        if wr.write_all(pkt.as_bytes()).await.is_err() || wr.flush().await.is_err() {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
        }
        return Ok(());
    }

    if method == "GET" && route_path == "/v1/control/bootstrap" {
        let payload = airig_autopilot::build_in_process_bootstrap(
            &state.autopilot,
            build_control_status_json(state),
            json!(state.trace_store.recent_hw_samples(120)),
            json!(state.trace_store.list_summaries(40, None)),
            json!(state.trace_store.summarize_workload_shapes(100)),
        );
        return write_http_response_with_headers(
            &mut stream,
            "200 OK",
            "application/json",
            "Cache-Control: no-store\r\n",
            payload.to_string().as_bytes(),
        )
        .await;
    }

    if let Some((status_code, resp_json)) =
        airig_autopilot::handle_in_process_control_action(&state.autopilot, method, route_path, body)
            .await
    {
        return write_http_response_with_headers(
            &mut stream,
            http_status_line(status_code),
            "application/json",
            "Cache-Control: no-store\r\n",
            resp_json.to_string().as_bytes(),
        )
        .await;
    }

    write_http_response(
        &mut stream,
        "404 Not Found",
        "application/json",
        br#"{"error":"control_route_not_found"}"#,
    )
    .await
}

async fn handle_conn(
    mut stream: RouterStream,
    peer_addr: SocketAddr,
    is_native_tls: bool,
    state: Arc<RouterState>,
) -> std::io::Result<()> {
    let (method, path, headers, body) = match read_http_request(&mut stream).await? {
        HttpReadResult::Request(r) => r,
        HttpReadResult::BadRequest(reason) => {
            return write_http_response(
                &mut stream,
                "400 Bad Request",
                "text/plain; charset=utf-8",
                reason.as_bytes(),
            )
            .await;
        }
        HttpReadResult::PayloadTooLarge(max_b) => {
            let msg = json!({
                "error": format!(
                    "request payload exceeds maximum body limit ({} MiB; set AIRIG_MAX_BODY_MB to increase)",
                    max_b / (1024 * 1024)
                )
            });
            return write_http_response(
                &mut stream,
                "413 Payload Too Large",
                "application/json",
                msg.to_string().as_bytes(),
            )
            .await;
        }
        HttpReadResult::Eof => return Ok(()),
    };
    if method == "OPTIONS" {
        return write_http_response(&mut stream, "204 No Content", "text/plain", b"").await;
    }
    let (route_path, query_str) = path.split_once('?').unwrap_or((path.as_str(), ""));
    let auth_check = state.auth_store.check_request(peer_addr, &headers);
    let is_https = is_request_https(is_native_tls, &headers);

    if !auth_check.authenticated && !is_unauthenticated_route(method.as_str(), route_path) {
        let msg = json!({
            "error": "Passkey authentication required",
            "auth_required": true,
            "mode": "passkey_only",
        });
        return write_http_response(
            &mut stream,
            "401 Unauthorized",
            "application/json",
            msg.to_string().as_bytes(),
        )
        .await;
    }

    if (method == "GET" || method == "HEAD") && route_path == "/health" && !auth_check.authenticated {
        let msg = json!({
            "status": "ok",
            "auth_required": true,
            "mode": "passkey_only",
            "ui_version": current_web_ui_version(),
        });
        return write_http_response(
            &mut stream,
            "200 OK",
            "application/json",
            msg.to_string().as_bytes(),
        )
        .await;
    }

    match (method.as_str(), route_path) {
        ("GET", "/v1/tls/ca.crt") => {
            if let Some(ref pem) = state.tls_ca_pem {
                write_http_response_with_headers(
                    &mut stream,
                    "200 OK",
                    "application/x-x509-ca-cert",
                    "Content-Disposition: attachment; filename=\"airig-local-ca.crt\"\r\nCache-Control: no-store\r\n",
                    pem.as_bytes(),
                )
                .await?;
            } else {
                write_http_response(
                    &mut stream,
                    "404 Not Found",
                    "application/json",
                    br#"{"error":"local_ca_not_configured"}"#,
                )
                .await?;
            }
        }
        ("GET", "/v1/auth/status") => {
            let mut payload = state
                .auth_store
                .status_json(&auth_check, &headers, is_native_tls, &state.tls_info);
            if let Some(obj) = payload.as_object_mut() {
                obj.insert("ui_version".into(), Value::String(current_web_ui_version()));
            }
            write_http_response_with_headers(
                &mut stream,
                "200 OK",
                "application/json",
                "Cache-Control: no-store\r\n",
                payload.to_string().as_bytes(),
            )
            .await?;
        }
        ("POST", "/v1/auth/register/options") => {
            let req: Value = serde_json::from_slice(&body).unwrap_or_else(|_| json!({}));
            let origin = infer_request_origin(&headers, is_native_tls);
            let label = req.get("label").and_then(Value::as_str);
            let invite_token = req.get("invite_token").and_then(Value::as_str);
            match state.auth_store.begin_registration(
                &origin,
                label,
                invite_token,
                auth_check.authenticated,
            ) {
                Ok(opts) => {
                    write_http_response_with_headers(
                        &mut stream,
                        "200 OK",
                        "application/json",
                        "Cache-Control: no-store\r\n",
                        opts.to_string().as_bytes(),
                    )
                    .await?;
                }
                Err(e) => {
                    write_http_response(
                        &mut stream,
                        "403 Forbidden",
                        "application/json",
                        json!({"error": e}).to_string().as_bytes(),
                    )
                    .await?;
                }
            }
        }
        ("POST", "/v1/auth/register/verify") => {
            let req: Value = match serde_json::from_slice(&body) {
                Ok(v) => v,
                Err(e) => {
                    return write_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        json!({"error": format!("Invalid JSON: {e}")}).to_string().as_bytes(),
                    )
                    .await;
                }
            };
            let origin = infer_request_origin(&headers, is_native_tls);
            match state.auth_store.finish_registration(&origin, &req) {
                Ok((passkey, cookie_val)) => {
                    let set_cookie = state.auth_store.format_set_cookie(&cookie_val, is_https);
                    let extra = format!("Cache-Control: no-store\r\n{set_cookie}");
                    let resp = json!({ "ok": true, "passkey": passkey });
                    write_http_response_with_headers(
                        &mut stream,
                        "200 OK",
                        "application/json",
                        &extra,
                        resp.to_string().as_bytes(),
                    )
                    .await?;
                }
                Err(e) => {
                    write_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        json!({"error": e}).to_string().as_bytes(),
                    )
                    .await?;
                }
            }
        }
        ("POST", "/v1/auth/login/options") => {
            let origin = infer_request_origin(&headers, is_native_tls);
            match state.auth_store.begin_login(&origin) {
                Ok(opts) => {
                    write_http_response_with_headers(
                        &mut stream,
                        "200 OK",
                        "application/json",
                        "Cache-Control: no-store\r\n",
                        opts.to_string().as_bytes(),
                    )
                    .await?;
                }
                Err(e) => {
                    write_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        json!({"error": e}).to_string().as_bytes(),
                    )
                    .await?;
                }
            }
        }
        ("POST", "/v1/auth/login/verify") => {
            let req: Value = match serde_json::from_slice(&body) {
                Ok(v) => v,
                Err(e) => {
                    return write_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        json!({"error": format!("Invalid JSON: {e}")}).to_string().as_bytes(),
                    )
                    .await;
                }
            };
            let origin = infer_request_origin(&headers, is_native_tls);
            match state.auth_store.finish_login(&origin, &req) {
                Ok((passkey, cookie_val)) => {
                    let set_cookie = state.auth_store.format_set_cookie(&cookie_val, is_https);
                    let extra = format!("Cache-Control: no-store\r\n{set_cookie}");
                    let resp = json!({ "ok": true, "passkey": passkey });
                    write_http_response_with_headers(
                        &mut stream,
                        "200 OK",
                        "application/json",
                        &extra,
                        resp.to_string().as_bytes(),
                    )
                    .await?;
                }
                Err(e) => {
                    write_http_response(
                        &mut stream,
                        "401 Unauthorized",
                        "application/json",
                        json!({"error": e}).to_string().as_bytes(),
                    )
                    .await?;
                }
            }
        }
        ("POST", "/v1/auth/logout") => {
            state.auth_store.logout_session(&headers);
            let clear = state.auth_store.format_clear_cookie(is_https);
            let extra = format!("Cache-Control: no-store\r\n{clear}");
            write_http_response_with_headers(
                &mut stream,
                "200 OK",
                "application/json",
                &extra,
                br#"{"ok":true}"#,
            )
            .await?;
        }
        ("GET", "/v1/auth/passkeys") => {
            let list = state.auth_store.list_passkeys();
            let resp = json!({ "data": list });
            write_http_response_with_headers(
                &mut stream,
                "200 OK",
                "application/json",
                "Cache-Control: no-store\r\n",
                resp.to_string().as_bytes(),
            )
            .await?;
        }
        ("DELETE", p) if p.starts_with("/v1/auth/passkeys/") => {
            let pid = p["/v1/auth/passkeys/".len()..].trim();
            let force = parse_query_param(query_str, "force")
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
            match state.auth_store.revoke_passkey(pid, force) {
                Ok(revoked_sessions) => {
                    let resp = json!({
                        "deleted": true,
                        "id": pid,
                        "revoked_sessions": revoked_sessions,
                    });
                    write_http_response(
                        &mut stream,
                        "200 OK",
                        "application/json",
                        resp.to_string().as_bytes(),
                    )
                    .await?;
                }
                Err(e) => {
                    write_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        json!({"error": e}).to_string().as_bytes(),
                    )
                    .await?;
                }
            }
        }
        ("POST", "/v1/auth/invite") => {
            let req: Value = serde_json::from_slice(&body).unwrap_or_else(|_| json!({}));
            let label = req.get("label").and_then(Value::as_str);
            let inv = state.auth_store.create_invite(label);
            write_http_response_with_headers(
                &mut stream,
                "200 OK",
                "application/json",
                "Cache-Control: no-store\r\n",
                inv.to_string().as_bytes(),
            )
            .await?;
        }
        ("GET", "/v1/tools") => {
            let cwd_param = parse_query_param_decoded(query_str, "cwd");
            let eff_cwd = state.tool_registry.effective_cwd(cwd_param.as_deref());
            let tools_list = state
                .tool_registry
                .list_tools_for_cwd(cwd_param.as_deref())
                .await;
            let mcp_servers = state
                .tool_registry
                .mcp_manager()
                .status_snapshot(Some(&eff_cwd), false)
                .await;
            let skills_count = crate::skills::discover_skills_for_cwd(Some(&eff_cwd)).len();
            let resp = json!({
                "object": "list",
                "cwd": eff_cwd.display().to_string(),
                "data": tools_list,
                "mcp_servers": mcp_servers,
                "skills_count": skills_count,
                "settings": state.tool_registry.settings_public_json(),
            });
            write_http_response(
                &mut stream,
                "200 OK",
                "application/json",
                resp.to_string().as_bytes(),
            )
            .await?;
        }
        ("POST", "/v1/tools") => {
            if let Err(reason) = verify_same_origin_post(&headers) {
                return write_http_response(
                    &mut stream,
                    "403 Forbidden",
                    "application/json",
                    json!({"error": reason}).to_string().as_bytes(),
                )
                .await;
            }
            let def: CustomToolDef = match serde_json::from_slice(&body) {
                Ok(d) => d,
                Err(e) => {
                    return write_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        json!({"error": format!("Invalid tool JSON: {e}")}).to_string().as_bytes(),
                    )
                    .await;
                }
            };
            match state.tool_registry.upsert_custom_tool(def) {
                Ok(desc) => {
                    write_http_response(
                        &mut stream,
                        "200 OK",
                        "application/json",
                        serde_json::to_string(&desc).unwrap_or_default().as_bytes(),
                    )
                    .await?;
                }
                Err(e) => {
                    write_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        json!({"error": e}).to_string().as_bytes(),
                    )
                    .await?;
                }
            }
        }
        ("GET", "/v1/tools/settings") => {
            let resp = state.tool_registry.settings_public_json();
            write_http_response(
                &mut stream,
                "200 OK",
                "application/json",
                resp.to_string().as_bytes(),
            )
            .await?;
        }
        ("PUT", "/v1/tools/settings") => {
            if let Err(reason) = verify_same_origin_post(&headers) {
                return write_http_response(
                    &mut stream,
                    "403 Forbidden",
                    "application/json",
                    json!({"error": reason}).to_string().as_bytes(),
                )
                .await;
            }
            let patch: Value = match serde_json::from_slice(&body) {
                Ok(v) => v,
                Err(e) => {
                    return write_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        json!({"error": format!("Invalid JSON: {e}")}).to_string().as_bytes(),
                    )
                    .await;
                }
            };
            match state.tool_registry.update_settings(&patch) {
                Ok(updated) => {
                    write_http_response(
                        &mut stream,
                        "200 OK",
                        "application/json",
                        updated.to_string().as_bytes(),
                    )
                    .await?;
                }
                Err(e) => {
                    write_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        json!({"error": e}).to_string().as_bytes(),
                    )
                    .await?;
                }
            }
        }
        ("POST", "/v1/tools/execute") => {
            if let Err(reason) = verify_same_origin_post(&headers) {
                return write_http_response(
                    &mut stream,
                    "403 Forbidden",
                    "application/json",
                    json!({"error": reason}).to_string().as_bytes(),
                )
                .await;
            }
            let req: Value = match serde_json::from_slice(&body) {
                Ok(v) => v,
                Err(e) => {
                    return write_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        json!({"error": format!("Invalid JSON: {e}")}).to_string().as_bytes(),
                    )
                    .await;
                }
            };
            let name = req
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if name.is_empty() {
                return write_http_response(
                    &mut stream,
                    "400 Bad Request",
                    "application/json",
                    br#"{"error":"Missing tool name"}"#,
                )
                .await;
            }
            let args = req
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            let req_cwd = req
                .get("cwd")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let res = state
                .tool_registry
                .execute_tool_in_cwd(name, &args, req_cwd)
                .await;
            write_http_response(
                &mut stream,
                "200 OK",
                "application/json",
                serde_json::to_string(&res).unwrap_or_default().as_bytes(),
            )
            .await?;
        }
        ("POST", p) if p.starts_with("/v1/tools/") && p.ends_with("/test") => {
            if let Err(reason) = verify_same_origin_post(&headers) {
                return write_http_response(
                    &mut stream,
                    "403 Forbidden",
                    "application/json",
                    json!({"error": reason}).to_string().as_bytes(),
                )
                .await;
            }
            let name = p
                .trim_start_matches("/v1/tools/")
                .trim_end_matches("/test")
                .trim_end_matches('/');
            let req: Value = serde_json::from_slice(&body).unwrap_or_else(|_| json!({}));
            let req_cwd = req
                .get("cwd")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let args = req
                .get("arguments")
                .cloned()
                .unwrap_or(req);
            let res = state
                .tool_registry
                .execute_tool_in_cwd(name, &args, req_cwd.as_deref())
                .await;
            write_http_response(
                &mut stream,
                "200 OK",
                "application/json",
                serde_json::to_string(&res).unwrap_or_default().as_bytes(),
            )
            .await?;
        }
        ("DELETE", p) if p.starts_with("/v1/tools/") => {
            if let Err(reason) = verify_same_origin_post(&headers) {
                return write_http_response(
                    &mut stream,
                    "403 Forbidden",
                    "application/json",
                    json!({"error": reason}).to_string().as_bytes(),
                )
                .await;
            }
            let name = p["/v1/tools/".len()..].trim();
            match state.tool_registry.delete_custom_tool(name) {
                Ok(true) => {
                    let resp = json!({ "deleted": true, "name": name });
                    write_http_response(
                        &mut stream,
                        "200 OK",
                        "application/json",
                        resp.to_string().as_bytes(),
                    )
                    .await?;
                }
                Ok(false) => {
                    write_http_response(
                        &mut stream,
                        "404 Not Found",
                        "application/json",
                        br#"{"error":"tool_not_found"}"#,
                    )
                    .await?;
                }
                Err(e) => {
                    write_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        json!({"error": e}).to_string().as_bytes(),
                    )
                    .await?;
                }
            }
        }
        ("GET", "/v1/mcp") => {
            let cwd_param = parse_query_param_decoded(query_str, "cwd");
            let discover = matches!(
                parse_query_param(query_str, "discover"),
                Some("1" | "true" | "yes")
            );
            let eff_cwd = state.tool_registry.effective_cwd(cwd_param.as_deref());
            let mcp_mgr = state.tool_registry.mcp_manager();
            let servers = mcp_mgr.status_snapshot(Some(&eff_cwd), discover).await;
            let cfg_path = mcp_mgr
                .global_config_write_path()
                .ok()
                .map(|p| p.display().to_string())
                .unwrap_or_default();
            let resp = json!({
                "object": "list",
                "cwd": eff_cwd.display().to_string(),
                "config_path": cfg_path,
                "data": servers,
            });
            write_http_response(
                &mut stream,
                "200 OK",
                "application/json",
                resp.to_string().as_bytes(),
            )
            .await?;
        }
        ("POST", "/v1/mcp") => {
            if let Err(reason) = verify_same_origin_post(&headers) {
                return write_http_response(
                    &mut stream,
                    "403 Forbidden",
                    "application/json",
                    json!({"error": reason}).to_string().as_bytes(),
                )
                .await;
            }
            let req: Value = match serde_json::from_slice(&body) {
                Ok(v) => v,
                Err(e) => {
                    return write_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        json!({"error": format!("Invalid JSON: {e}")}).to_string().as_bytes(),
                    )
                    .await;
                }
            };
            let name = req
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            let scope = req
                .get("scope")
                .and_then(Value::as_str)
                .unwrap_or("global");
            let cwd_opt = req.get("cwd").and_then(Value::as_str);
            let eff_cwd = state.tool_registry.effective_cwd(cwd_opt);
            let cfg_val = req.get("config").cloned().unwrap_or(Value::Null);
            let parsed_cfg: crate::mcp::McpServerConfig = match serde_json::from_value(cfg_val) {
                Ok(c) => c,
                Err(e) => {
                    return write_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        json!({"error": format!("Invalid MCP server config: {e}")})
                            .to_string()
                            .as_bytes(),
                    )
                    .await;
                }
            };
            let mcp_mgr = state.tool_registry.mcp_manager();
            let target_path = if scope == "project" {
                eff_cwd.join(".pi").join("mcp.json")
            } else {
                match mcp_mgr.global_config_write_path() {
                    Ok(p) => p,
                    Err(e) => {
                        return write_http_response(
                            &mut stream,
                            "500 Internal Server Error",
                            "application/json",
                            json!({"error": e}).to_string().as_bytes(),
                        )
                        .await;
                    }
                }
            };
            match crate::mcp::upsert_mcp_server_in_file(&target_path, &name, &parsed_cfg) {
                Ok(()) => {
                    mcp_mgr.invalidate_server(&name).await;
                    let servers = mcp_mgr.status_snapshot(Some(&eff_cwd), false).await;
                    write_http_response(
                        &mut stream,
                        "200 OK",
                        "application/json",
                        json!({
                            "ok": true,
                            "name": name,
                            "saved_to": target_path.display().to_string(),
                            "data": servers,
                        })
                        .to_string()
                        .as_bytes(),
                    )
                    .await?;
                }
                Err(e) => {
                    write_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        json!({"error": e}).to_string().as_bytes(),
                    )
                    .await?;
                }
            }
        }
        ("POST", p) if p.starts_with("/v1/mcp/") && p.ends_with("/reconnect") => {
            if let Err(reason) = verify_same_origin_post(&headers) {
                return write_http_response(
                    &mut stream,
                    "403 Forbidden",
                    "application/json",
                    json!({"error": reason}).to_string().as_bytes(),
                )
                .await;
            }
            let name = p
                .trim_start_matches("/v1/mcp/")
                .trim_end_matches("/reconnect")
                .trim_end_matches('/');
            let req: Value = serde_json::from_slice(&body).unwrap_or_else(|_| json!({}));
            let eff_cwd = state
                .tool_registry
                .effective_cwd(req.get("cwd").and_then(Value::as_str));
            let mcp_mgr = state.tool_registry.mcp_manager();
            mcp_mgr.invalidate_server(name).await;
            let servers = mcp_mgr.status_snapshot(Some(&eff_cwd), true).await;
            write_http_response(
                &mut stream,
                "200 OK",
                "application/json",
                json!({ "ok": true, "name": name, "data": servers })
                    .to_string()
                    .as_bytes(),
            )
            .await?;
        }
        ("DELETE", p) if p.starts_with("/v1/mcp/") => {
            if let Err(reason) = verify_same_origin_post(&headers) {
                return write_http_response(
                    &mut stream,
                    "403 Forbidden",
                    "application/json",
                    json!({"error": reason}).to_string().as_bytes(),
                )
                .await;
            }
            let name = p["/v1/mcp/".len()..].trim();
            let scope = parse_query_param(query_str, "scope").unwrap_or("global");
            let cwd_param = parse_query_param_decoded(query_str, "cwd");
            let eff_cwd = state.tool_registry.effective_cwd(cwd_param.as_deref());
            let mcp_mgr = state.tool_registry.mcp_manager();
            let target_path = if scope == "project" {
                eff_cwd.join(".pi").join("mcp.json")
            } else {
                mcp_mgr
                    .global_config_write_path()
                    .unwrap_or_else(|_| eff_cwd.join(".pi").join("mcp.json"))
            };
            match crate::mcp::remove_mcp_server_from_file(&target_path, name) {
                Ok(true) => {
                    mcp_mgr.invalidate_server(name).await;
                    write_http_response(
                        &mut stream,
                        "200 OK",
                        "application/json",
                        json!({ "deleted": true, "name": name }).to_string().as_bytes(),
                    )
                    .await?;
                }
                Ok(false) => {
                    write_http_response(
                        &mut stream,
                        "404 Not Found",
                        "application/json",
                        br#"{"error":"mcp_server_not_found"}"#,
                    )
                    .await?;
                }
                Err(e) => {
                    write_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        json!({"error": e}).to_string().as_bytes(),
                    )
                    .await?;
                }
            }
        }
        ("GET", "/v1/skills") => {
            let cwd_param = parse_query_param_decoded(query_str, "cwd");
            let eff_cwd = state.tool_registry.effective_cwd(cwd_param.as_deref());
            let roots: Vec<String> = crate::skills::default_skill_roots_for_cwd(Some(&eff_cwd))
                .into_iter()
                .map(|p| p.display().to_string())
                .collect();
            let list = crate::skills::discover_skills_for_cwd(Some(&eff_cwd));
            let resp = json!({
                "object": "list",
                "cwd": eff_cwd.display().to_string(),
                "roots": roots,
                "data": list,
            });
            write_http_response(
                &mut stream,
                "200 OK",
                "application/json",
                resp.to_string().as_bytes(),
            )
            .await?;
        }
        ("POST", "/v1/skills/read") => {
            if let Err(reason) = verify_same_origin_post(&headers) {
                return write_http_response(
                    &mut stream,
                    "403 Forbidden",
                    "application/json",
                    json!({"error": reason}).to_string().as_bytes(),
                )
                .await;
            }
            let req: Value = serde_json::from_slice(&body).unwrap_or_else(|_| json!({}));
            let name = req.get("name").and_then(Value::as_str).unwrap_or("").trim();
            let file = req.get("file").and_then(Value::as_str);
            let eff_cwd = state
                .tool_registry
                .effective_cwd(req.get("cwd").and_then(Value::as_str));
            match crate::skills::load_skill_file_for_cwd(name, file, Some(&eff_cwd)) {
                Ok((content, truncated)) => {
                    write_http_response(
                        &mut stream,
                        "200 OK",
                        "application/json",
                        json!({
                            "ok": true,
                            "name": name,
                            "content": content,
                            "truncated": truncated,
                            "metadata": crate::skills::skill_metadata_for_cwd(name, Some(&eff_cwd)),
                        })
                        .to_string()
                        .as_bytes(),
                    )
                    .await?;
                }
                Err(e) => {
                    write_http_response(
                        &mut stream,
                        "404 Not Found",
                        "application/json",
                        json!({ "ok": false, "error": e }).to_string().as_bytes(),
                    )
                    .await?;
                }
            }
        }
        ("GET", "/v1/status") | ("GET", "/health") => {
            let snap = state.telemetry.read().unwrap().clone();
            let est = &snap.estats;
            let available_models: Vec<Value> = if state.config.models.is_empty() {
                vec![json!({
                    "id": snap.loaded_model,
                    "aliases": [],
                    "loaded": true,
                })]
            } else {
                state
                    .config
                    .models
                    .iter()
                    .map(|m| {
                        json!({
                            "id": m.id,
                            "aliases": m.aliases,
                            "loaded": m.id == snap.loaded_model,
                        })
                    })
                    .collect()
            };
            let mut val = json!({
                "status": "ok",
                "engine": "ai-rig",
                "model": snap.loaded_model,
                "active_adapter": snap.active_adapter,
                "default_model": state.config.gateway.default_model,
                "arch": snap.arch_name,
                "swapping_to": snap.swapping_to,
                "available_models": available_models,
                "gpu": {
                    "device": est.device_name,
                    "total_vram_mb": est.total_vram_mb,
                    "free_vram_mb": est.free_vram_mb,
                    "dense_vram_mb": est.dense_vram_mb,
                    "mtp_vram_mb": est.mtp_vram_mb,
                    "moe_gpu_layers": est.moe_gpu_layers,
                    "moe_total_layers": est.moe_total_layers,
                    "moe_gpu_experts": est.moe_gpu_experts,
                    "moe_total_experts": est.moe_total_experts,
                    "moe_vram_mb": est.moe_vram_mb,
                    "kv_state_vram_mb": est.kv_state_vram_mb,
                    "mtp_enabled": est.mtp_enabled,
                    "qsa_enabled": est.qsa_enabled,
                },
                "moe": {
                    "lookups": est.moe_lookups,
                    "hits": est.moe_hits,
                    "hit_rate": est.moe_hit_rate,
                },
                "speculative": {
                    "mtp_enabled": est.mtp_enabled,
                    "default_spec_k": snap.default_spec_k,
                    "drafts_proposed": est.drafts_proposed,
                    "drafts_accepted": est.drafts_accepted,
                    "accept_rate": est.draft_accept_rate,
                },
                "vision": {
                    "enabled": est.vision_enabled,
                    "mmproj": est.mmproj_name,
                    "projector_type": snap.vision_hp.as_ref().map(|h| format!("{:?}", h.projector_type)),
                    "cache_hits": est.vision_cache_hits,
                    "cache_misses": est.vision_cache_misses,
                },
                "audio": state.audio_runtime.status_json(),
                "scheduler": {
                    "kv_pages_used": snap.kv_pages_used,
                    "kv_pages_total": snap.kv_pages_total,
                    "kv_page_size": 16,
                    "max_context_tokens": snap.kv_pages_total * 16,
                    "max_active_slots": MAX_ACTIVE_SLOTS,
                    "max_recr_slots": snap.max_recr_slots,
                    "active_sessions": snap.active_sessions,
                    "active_decode_slots": snap.active_decode_slots,
                    "cpu_pinned_workers": snap.cpu_pinned_workers,
                },
                "nodes": state.config.nodes,
            });
            val["colab_budget"] = json!(*state.colab_breaker.lock().await);
            val["quant_integrity"] = json!(snap.quant);
            val["trace_level"] = json!(airig_trace::trace_level().as_str());
            val["last_request_ms"] = json!(state.trace_store.last_request_ms());
            val["ui_version"] = json!(current_web_ui_version());
            write_http_response(
                &mut stream,
                "200 OK",
                "application/json",
                serde_json::to_string_pretty(&val).unwrap().as_bytes(),
            )
            .await?;
        }
        ("GET", "/v1/models") => {
            let snap = state.telemetry.read().unwrap().clone();
            let now = unix_ts();
            let mut data = Vec::new();
            if state.config.models.is_empty() {
                data.push(json!({
                    "id": snap.loaded_model,
                    "object": "model",
                    "created": now,
                    "owned_by": "ai-rig",
                    "loaded": true,
                }));
            } else {
                for m in &state.config.models {
                    data.push(json!({
                        "id": m.id,
                        "object": "model",
                        "created": now,
                        "owned_by": "ai-rig",
                        "aliases": m.aliases,
                        "loaded": m.id == snap.loaded_model,
                    }));
                }
                if !state.config.models.iter().any(|m| m.id == snap.loaded_model) {
                    data.push(json!({
                        "id": snap.loaded_model,
                        "object": "model",
                        "created": now,
                        "owned_by": "ai-rig",
                        "loaded": true,
                    }));
                }
            }
            for alias in ["default", "architect", "worker"] {
                data.push(json!({
                    "id": alias,
                    "object": "model",
                    "created": now,
                    "owned_by": "ai-rig",
                }));
            }
            let resp = json!({
                "object": "list",
                "data": data,
            });
            write_http_response(
                &mut stream,
                "200 OK",
                "application/json",
                resp.to_string().as_bytes(),
            )
            .await?;
        }
        ("GET", "/metrics") => {
            let snap = state.telemetry.read().unwrap().clone();
            let est = &snap.estats;
            let txt = format!(
                "# TYPE airig_vram_total_mb gauge\nairig_vram_total_mb {}\n\
                 # TYPE airig_vram_free_mb gauge\nairig_vram_free_mb {}\n\
                 # TYPE airig_kv_pages_used gauge\nairig_kv_pages_used {}\n\
                 # TYPE airig_kv_pages_total gauge\nairig_kv_pages_total {}\n\
                 # TYPE airig_active_sessions gauge\nairig_active_sessions {}\n\
                 # TYPE airig_max_recr_slots gauge\nairig_max_recr_slots {}\n\
                 # TYPE airig_active_decode_slots gauge\nairig_active_decode_slots {}\n\
                 # TYPE airig_moe_gpu_experts gauge\nairig_moe_gpu_experts {}\n\
                 # TYPE airig_moe_lookups_total counter\nairig_moe_lookups_total {}\n\
                 # TYPE airig_moe_hits_total counter\nairig_moe_hits_total {}\n\
                 # TYPE airig_moe_hit_rate gauge\nairig_moe_hit_rate {:.6}\n\
                 # TYPE airig_mtp_drafts_proposed_total counter\nairig_mtp_drafts_proposed_total {}\n\
                 # TYPE airig_mtp_drafts_accepted_total counter\nairig_mtp_drafts_accepted_total {}\n\
                 # TYPE airig_mtp_accept_rate gauge\nairig_mtp_accept_rate {:.6}\n\
                 # TYPE airig_requests_total counter\nairig_requests_total {}\n\
                 # TYPE airig_tokens_generated_total counter\nairig_tokens_generated_total {}\n\
                 # TYPE airig_forks_total counter\nairig_forks_total {}\n",
                est.total_vram_mb,
                est.free_vram_mb,
                snap.kv_pages_used,
                snap.kv_pages_total,
                snap.active_sessions,
                snap.max_recr_slots,
                snap.active_decode_slots,
                est.moe_gpu_experts,
                est.moe_lookups,
                est.moe_hits,
                est.moe_hit_rate,
                est.drafts_proposed,
                est.drafts_accepted,
                est.draft_accept_rate,
                state.metrics.requests_total.load(Ordering::Relaxed),
                state.metrics.tokens_generated_total.load(Ordering::Relaxed),
                state.metrics.forks_total.load(Ordering::Relaxed),
            );
            write_http_response(&mut stream, "200 OK", "text/plain; version=0.0.4", txt.as_bytes()).await?;
        }
        ("POST", "/v1/swarm/fork") => {
            let req: Value = match serde_json::from_slice(&body) {
                Ok(v) => v,
                Err(e) => {
                    return write_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        json!({"error": e.to_string()}).to_string().as_bytes(),
                    )
                    .await;
                }
            };
            let parent = req["parent_session_id"].as_str().unwrap_or("default").to_owned();
            let child = req["child_session_id"]
                .as_str()
                .map(|s| s.to_owned())
                .unwrap_or_else(|| {
                    format!(
                        "fork-{}",
                        state.session_counter.fetch_add(1, Ordering::Relaxed)
                    )
                });
            let (reply_tx, reply_rx) = oneshot::channel();
            if state
                .cmd_tx
                .send(EngineCmd::Fork {
                    parent_id: parent,
                    child_id: child,
                    reply: reply_tx,
                })
                .is_err()
            {
                return write_http_response(
                    &mut stream,
                    "503 Service Unavailable",
                    "application/json",
                    br#"{"error":"engine worker stopped"}"#,
                )
                .await;
            }
            match reply_rx.await {
                Ok(Ok((child_id, fork_us, inherited))) => {
                    state.metrics.forks_total.fetch_add(1, Ordering::Relaxed);
                    let resp = json!({
                        "child_session_id": child_id,
                        "fork_latency_us": fork_us,
                        "inherited_tokens": inherited,
                    });
                    write_http_response(
                        &mut stream,
                        "200 OK",
                        "application/json",
                        resp.to_string().as_bytes(),
                    )
                    .await?;
                }
                Ok(Err(msg)) => {
                    write_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        json!({"error": msg}).to_string().as_bytes(),
                    )
                    .await?;
                }
                Err(_) => {
                    write_http_response(
                        &mut stream,
                        "503 Service Unavailable",
                        "application/json",
                        br#"{"error":"engine worker dropped fork"}"#,
                    )
                    .await?;
                }
            }
        }
        ("POST", "/v1/swarm/release") => {
            let req: Value = if body.is_empty() {
                json!({})
            } else {
                match serde_json::from_slice(&body) {
                    Ok(v) => v,
                    Err(e) => {
                        return write_http_response(
                            &mut stream,
                            "400 Bad Request",
                            "application/json",
                            json!({"error": e.to_string()}).to_string().as_bytes(),
                        )
                        .await;
                    }
                }
            };
            let release_all = req.get("all").and_then(|v| v.as_bool()).unwrap_or(false);
            let session_id = if release_all {
                None
            } else {
                req.get("session_id").and_then(|v| v.as_str()).map(|s| s.to_owned())
            };
            if !release_all && session_id.is_none() {
                return write_http_response(
                    &mut stream,
                    "400 Bad Request",
                    "application/json",
                    br#"{"error":"specify session_id or all=true"}"#,
                )
                .await;
            }
            let (reply_tx, reply_rx) = oneshot::channel();
            if state
                .cmd_tx
                .send(EngineCmd::Release {
                    session_id,
                    reply: reply_tx,
                })
                .is_err()
            {
                return write_http_response(
                    &mut stream,
                    "503 Service Unavailable",
                    "application/json",
                    br#"{"error":"engine worker stopped"}"#,
                )
                .await;
            }
            match reply_rx.await {
                Ok(res) => {
                    let resp = json!({
                        "released": res.released,
                        "released_count": res.released.len(),
                        "active_sessions": res.active_sessions,
                        "kv_pages_used": res.kv_pages_used,
                    });
                    write_http_response(
                        &mut stream,
                        "200 OK",
                        "application/json",
                        resp.to_string().as_bytes(),
                    )
                    .await?;
                }
                Err(_) => {
                    write_http_response(
                        &mut stream,
                        "503 Service Unavailable",
                        "application/json",
                        br#"{"error":"engine worker dropped release"}"#,
                    )
                    .await?;
                }
            }
        }
        ("POST", "/v1/models/load") => {
            let req: Value = match serde_json::from_slice(&body) {
                Ok(v) => v,
                Err(e) => {
                    return write_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        json!({"error": e.to_string()}).to_string().as_bytes(),
                    )
                    .await;
                }
            };
            let Some(requested) = req.get("model").and_then(|v| v.as_str()) else {
                return write_http_response(
                    &mut stream,
                    "400 Bad Request",
                    "application/json",
                    br#"{"error":"missing 'model' field"}"#,
                )
                .await;
            };
            let t0 = Instant::now();
            match ensure_local_model_loaded(&state, Some(requested)).await {
                Ok(snap) => {
                    let resp = json!({
                        "status": "ok",
                        "loaded_model": snap.loaded_model,
                        "arch": snap.arch_name,
                        "swap_ms": t0.elapsed().as_secs_f64() * 1000.0,
                        "free_vram_mb": snap.estats.free_vram_mb,
                    });
                    write_http_response(
                        &mut stream,
                        "200 OK",
                        "application/json",
                        resp.to_string().as_bytes(),
                    )
                    .await?;
                }
                Err(err) => {
                    write_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        json!({"error": err}).to_string().as_bytes(),
                    )
                    .await?;
                }
            }
        }
        ("POST", "/v1/adapters/load") => {
            let req: Value = match serde_json::from_slice(&body) {
                Ok(v) => v,
                Err(e) => {
                    return write_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        json!({"error": e.to_string()}).to_string().as_bytes(),
                    )
                    .await;
                }
            };
            let adapter_spec = req
                .get("adapter")
                .and_then(|v| v.as_str())
                .map(|s| s.to_owned());
            let (tx, rx) = oneshot::channel();
            if state
                .cmd_tx
                .send(EngineCmd::LoadAdapter {
                    adapter_spec,
                    reply: tx,
                })
                .is_err()
            {
                return write_http_response(
                    &mut stream,
                    "503 Service Unavailable",
                    "application/json",
                    br#"{"error":"engine worker unavailable"}"#,
                )
                .await;
            }
            match rx.await {
                Ok(Ok(active)) => {
                    let resp = json!({
                        "status": "ok",
                        "active_adapter": active,
                    });
                    write_http_response(
                        &mut stream,
                        "200 OK",
                        "application/json",
                        resp.to_string().as_bytes(),
                    )
                    .await?;
                }
                Ok(Err(err)) => {
                    write_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        json!({"error": err}).to_string().as_bytes(),
                    )
                    .await?;
                }
                Err(_) => {
                    write_http_response(
                        &mut stream,
                        "500 Internal Server Error",
                        "application/json",
                        br#"{"error":"adapter load channel closed"}"#,
                    )
                    .await?;
                }
            }
        }
        ("GET", "/v1/trace/config") => {
            let resp = json!({
                "level": airig_trace::trace_level().as_str(),
                "trajectory_dir": state.trace_store.dir().display().to_string(),
            });
            write_http_response(&mut stream, "200 OK", "application/json", resp.to_string().as_bytes()).await?;
        }
        ("POST", "/v1/trace/config") => {
            let req: Value = serde_json::from_slice(&body).unwrap_or_else(|_| json!({}));
            if let Some(lv) = req.get("level").and_then(|v| v.as_str()) {
                airig_trace::set_trace_level(airig_trace::TraceLevel::from_str_loose(lv));
            }
            let cur = airig_trace::trace_level().as_str();
            let ev = state.trace_store.push_event("trace_level_changed", None, json!({"level": cur}));
            if let Ok(ev_val) = serde_json::to_value(&ev) {
                emit_sse_packet(&state.sse_tx, "engine_event", &ev_val);
            }
            let resp = json!({ "status": "ok", "level": cur });
            write_http_response(&mut stream, "200 OK", "application/json", resp.to_string().as_bytes()).await?;
        }
        ("GET", "/v1/telemetry/recent") => {
            let hw_limit = parse_query_param(query_str, "hw_limit")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(240)
                .min(1800);
            let after_seq = parse_query_param(query_str, "after_seq")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            let resp = json!({
                "trace_level": airig_trace::trace_level().as_str(),
                "last_request_ms": state.trace_store.last_request_ms(),
                "hw_samples": state.trace_store.recent_hw_samples(hw_limit),
                "events": state.trace_store.recent_events_since(after_seq, 120),
            });
            write_http_response(&mut stream, "200 OK", "application/json", resp.to_string().as_bytes()).await?;
        }
        ("GET", "/v1/telemetry/stream") => {
            let mut rx = state.sse_tx.subscribe();
            let (mut rd, mut wr) = tokio::io::split(stream);
            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache, no-transform\r\nX-Accel-Buffering: no\r\nAccess-Control-Allow-Origin: *\r\nConnection: keep-alive\r\n\r\n";
            wr.write_all(hdr.as_bytes()).await?;
            if let Some(hw) = state.trace_store.latest_hw_sample()
                && let Ok(v) = serde_json::to_value(&hw)
            {
                wr.write_all(format!("event: hw_sample\ndata: {v}\n\n").as_bytes()).await?;
            }
            wr.flush().await?;
            let disconnect = wait_client_disconnect_io(&mut rd);
            tokio::pin!(disconnect);
            loop {
                tokio::select! {
                    biased;
                    _ = &mut disconnect => break,
                    msg = rx.recv() => match msg {
                        Ok(pkt) => {
                            if wr.write_all(pkt.as_bytes()).await.is_err() || wr.flush().await.is_err() {
                                break;
                            }
                        }
                        Err(broadcast::error::RecvError::Lagged(_)) => continue,
                        Err(broadcast::error::RecvError::Closed) => break,
                    }
                }
            }
        }
        ("GET", "/v1/workload/shapes") => {
            let limit = parse_query_param(query_str, "limit")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(100)
                .clamp(1, 500);
            let summary = state.trace_store.summarize_workload_shapes(limit);
            write_http_response(
                &mut stream,
                "200 OK",
                "application/json",
                summary.to_string().as_bytes(),
            )
            .await?;
        }
        ("GET", "/v1/trajectories") => {
            let limit = parse_query_param(query_str, "limit")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(40)
                .clamp(1, 200);
            let tag = parse_query_param(query_str, "tag");
            let list = state.trace_store.list_summaries(limit, tag);
            let resp = json!({ "trajectories": list });
            write_http_response(&mut stream, "200 OK", "application/json", resp.to_string().as_bytes()).await?;
        }
        ("GET", "/v1/trajectories/compare") => {
            let a = parse_query_param(query_str, "a").unwrap_or("");
            let b = parse_query_param(query_str, "b").unwrap_or("");
            if let Some(diff) = state.trace_store.compare(a, b) {
                write_http_response(
                    &mut stream,
                    "200 OK",
                    "application/json",
                    serde_json::to_vec(&diff).unwrap().as_slice(),
                )
                .await?;
            } else {
                write_http_response(
                    &mut stream,
                    "404 Not Found",
                    "application/json",
                    br#"{"error":"trajectory_not_found"}"#,
                )
                .await?;
            }
        }
        ("GET", p) if p.starts_with("/v1/trajectories/") => {
            let rest = &p["/v1/trajectories/".len()..];
            if let Some(id) = rest.strip_suffix("/perfetto") {
                if let Some(rec) = state.trace_store.get_trajectory(id) {
                    let pf = airig_trace::to_perfetto_json(&rec);
                    write_http_response(
                        &mut stream,
                        "200 OK",
                        "application/json",
                        pf.to_string().as_bytes(),
                    )
                    .await?;
                } else {
                    write_http_response(
                        &mut stream,
                        "404 Not Found",
                        "application/json",
                        br#"{"error":"trajectory_not_found"}"#,
                    )
                    .await?;
                }
            } else if let Some(rec) = state.trace_store.get_trajectory(rest) {
                write_http_response(
                    &mut stream,
                    "200 OK",
                    "application/json",
                    serde_json::to_vec(&rec).unwrap().as_slice(),
                )
                .await?;
            } else {
                write_http_response(
                    &mut stream,
                    "404 Not Found",
                    "application/json",
                    br#"{"error":"trajectory_not_found"}"#,
                )
                .await?;
            }
        }
        (m, p) if (m == "GET" || m == "POST") && p.starts_with("/v1/control/") => {
            return handle_control_plane_route(stream, m, p, &headers, &body, &state).await;
        }
        ("POST", "/v1/files") => {
            let store = Arc::clone(&state.file_store);
            let res = tokio::task::spawn_blocking(move || {
                let (bytes, fname, purpose, mime) = parse_file_upload_request(&headers, &body)?;
                store.store_bytes(&bytes, fname.as_deref(), purpose.as_deref(), mime.as_deref())
            })
            .await
            .map_err(|e| std::io::Error::other(e.to_string()))?;
            match res {
                Ok(meta) => {
                    write_http_response(
                        &mut stream,
                        "200 OK",
                        "application/json",
                        serde_json::to_string(&meta).unwrap().as_bytes(),
                    )
                    .await?;
                }
                Err(err) => {
                    write_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        json!({"error": err}).to_string().as_bytes(),
                    )
                    .await?;
                }
            }
        }
        ("GET", "/v1/files") => {
            let list = state.file_store.list_files();
            let resp = json!({
                "object": "list",
                "data": list,
            });
            write_http_response(
                &mut stream,
                "200 OK",
                "application/json",
                resp.to_string().as_bytes(),
            )
            .await?;
        }
        ("GET", p) if p.starts_with("/v1/files/") => {
            let rest = &p["/v1/files/".len()..];
            if let Some(fid) = rest.strip_suffix("/content") {
                let store = Arc::clone(&state.file_store);
                let fid_owned = fid.to_owned();
                let res = tokio::task::spawn_blocking(move || store.read_file(&fid_owned))
                    .await
                    .map_err(|e| std::io::Error::other(e.to_string()))?;
                match res {
                    Ok((meta, bytes)) => {
                        let ctype = infer_mime_type(meta.mime_type.as_deref(), &meta.filename);
                        let safe_name: String = meta
                            .filename
                            .chars()
                            .filter(|c| c.is_ascii_graphic() && !matches!(c, '"' | '\\' | ';'))
                            .take(120)
                            .collect();
                        let disp_name = if safe_name.is_empty() {
                            "file.bin"
                        } else {
                            safe_name.as_str()
                        };
                        let extra = if ctype.starts_with("image/") && ctype != "image/svg+xml" {
                            format!(
                                "Cache-Control: public, max-age=31536000, immutable\r\nX-Content-Type-Options: nosniff\r\nContent-Disposition: inline; filename=\"{disp_name}\"\r\n"
                            )
                        } else {
                            format!(
                                "Cache-Control: public, max-age=31536000, immutable\r\nX-Content-Type-Options: nosniff\r\nContent-Security-Policy: sandbox\r\nContent-Disposition: inline; filename=\"{disp_name}\"\r\n"
                            )
                        };
                        write_http_response_with_headers(
                            &mut stream,
                            "200 OK",
                            ctype,
                            &extra,
                            &bytes,
                        )
                        .await?;
                    }
                    Err(_) => {
                        write_http_response(
                            &mut stream,
                            "404 Not Found",
                            "application/json",
                            json!({"error": format!("file '{fid}' not found")})
                                .to_string()
                                .as_bytes(),
                        )
                        .await?;
                    }
                }
            } else if let Some(meta) = state.file_store.get_meta(rest) {
                write_http_response(
                    &mut stream,
                    "200 OK",
                    "application/json",
                    serde_json::to_string(&meta).unwrap().as_bytes(),
                )
                .await?;
            } else {
                write_http_response(
                    &mut stream,
                    "404 Not Found",
                    "application/json",
                    json!({"error": format!("file '{rest}' not found")})
                        .to_string()
                        .as_bytes(),
                )
                .await?;
            }
        }
        ("DELETE", p) if p.starts_with("/v1/files/") => {
            let fid = &p["/v1/files/".len()..];
            if let Some(deleted_id) = state.file_store.delete_file(fid) {
                let resp = json!({
                    "id": deleted_id,
                    "object": "file",
                    "deleted": true,
                });
                write_http_response(
                    &mut stream,
                    "200 OK",
                    "application/json",
                    resp.to_string().as_bytes(),
                )
                .await?;
            } else {
                write_http_response(
                    &mut stream,
                    "404 Not Found",
                    "application/json",
                    json!({"error": format!("file '{fid}' not found")})
                        .to_string()
                        .as_bytes(),
                )
                .await?;
            }
        }
        ("GET", "/v1/conversations") => {
            let store = Arc::clone(&state.conversation_store);
            let list = tokio::task::spawn_blocking(move || store.list())
                .await
                .map_err(|e| std::io::Error::other(e.to_string()))?;
            let resp = json!({
                "object": "list",
                "data": list,
            });
            write_http_response(
                &mut stream,
                "200 OK",
                "application/json",
                resp.to_string().as_bytes(),
            )
            .await?;
        }
        ("POST", "/v1/conversations") => {
            let mut rec: ConversationRecord = match serde_json::from_slice(&body) {
                Ok(r) => r,
                Err(e) => {
                    return write_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        json!({"error": e.to_string()}).to_string().as_bytes(),
                    )
                    .await;
                }
            };
            let allow_truncate = parse_query_param(query_str, "truncate") == Some("true");
            let store = Arc::clone(&state.conversation_store);
            let cid_for_get = rec.id.clone();
            let res = tokio::task::spawn_blocking(move || {
                if !cid_for_get.is_empty()
                    && let Some(existing) = store.get(&cid_for_get)
                {
                    reconcile_incoming_conversation_with_disk(&existing, &mut rec, allow_truncate);
                }
                store.upsert(rec)
            })
            .await
            .map_err(|e| std::io::Error::other(e.to_string()))?;
            match res {
                Ok(saved) => {
                    write_http_response(
                        &mut stream,
                        "200 OK",
                        "application/json",
                        serde_json::to_string(&saved).unwrap().as_bytes(),
                    )
                    .await?;
                }
                Err(err) => {
                    write_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        json!({"error": err}).to_string().as_bytes(),
                    )
                    .await?;
                }
            }
        }
        ("DELETE", "/v1/conversations") => {
            let include_pinned = parse_query_param(query_str, "all") == Some("true");
            let store = Arc::clone(&state.conversation_store);
            let deleted_count =
                tokio::task::spawn_blocking(move || store.clear(include_pinned))
                    .await
                    .map_err(|e| std::io::Error::other(e.to_string()))?;
            let resp = json!({
                "object": "list",
                "deleted_count": deleted_count,
            });
            write_http_response(
                &mut stream,
                "200 OK",
                "application/json",
                resp.to_string().as_bytes(),
            )
            .await?;
        }
        ("POST", p)
            if p.starts_with("/v1/conversations/") && p.ends_with("/turn") =>
        {
            if let Err(reason) = verify_same_origin_post(&headers) {
                return write_http_response(
                    &mut stream,
                    "403 Forbidden",
                    "application/json",
                    json!({"error": reason}).to_string().as_bytes(),
                )
                .await;
            }
            let cid = p
                .trim_start_matches("/v1/conversations/")
                .trim_end_matches("/turn")
                .trim_end_matches('/')
                .to_owned();
            handle_start_conversation_turn(&mut stream, Arc::clone(&state), cid, &headers, &body)
                .await?;
        }
        ("GET", p)
            if p.starts_with("/v1/conversations/") && p.ends_with("/turn/stream") =>
        {
            let cid = p
                .trim_start_matches("/v1/conversations/")
                .trim_end_matches("/turn/stream")
                .trim_end_matches('/')
                .to_owned();
            handle_stream_conversation_turn(&mut stream, Arc::clone(&state), cid).await?;
        }
        ("POST", p)
            if p.starts_with("/v1/conversations/") && p.ends_with("/turn/stop") =>
        {
            if let Err(reason) = verify_same_origin_post(&headers) {
                return write_http_response(
                    &mut stream,
                    "403 Forbidden",
                    "application/json",
                    json!({"error": reason}).to_string().as_bytes(),
                )
                .await;
            }
            let cid = p
                .trim_start_matches("/v1/conversations/")
                .trim_end_matches("/turn/stop")
                .trim_end_matches('/');
            let stopped = if let Some(active) = state
                .active_conv_turns
                .lock()
                .unwrap()
                .get(cid)
                .cloned()
            {
                active.cancel.store(true, Ordering::Release);
                !active.done.load(Ordering::Acquire)
            } else {
                false
            };
            write_http_response(
                &mut stream,
                "200 OK",
                "application/json",
                json!({ "ok": true, "stopped": stopped }).to_string().as_bytes(),
            )
            .await?;
        }
        ("GET", p) if p.starts_with("/v1/conversations/") => {
            let cid = p["/v1/conversations/".len()..].to_owned();
            let store = Arc::clone(&state.conversation_store);
            let cid_lookup = cid.clone();
            let found = tokio::task::spawn_blocking(move || store.get(&cid_lookup))
                .await
                .map_err(|e| std::io::Error::other(e.to_string()))?;
            if let Some(mut rec) = found {
                let mut turn_active = false;
                if let Some(active) = state
                    .active_conv_turns
                    .lock()
                    .unwrap()
                    .get(&cid)
                    .cloned()
                    && !active.done.load(Ordering::Acquire)
                {
                    turn_active = true;
                    let snap_msg = active.snapshot.lock().unwrap().clone();
                    if let Some(pos) = rec.messages.iter().position(|m| {
                        m.get("id").and_then(Value::as_str) == Some(active.msg_id.as_str())
                    }) {
                        rec.messages[pos] = snap_msg;
                    } else if active.asst_index < rec.messages.len() {
                        rec.messages[active.asst_index] = snap_msg;
                    } else {
                        rec.messages.push(snap_msg);
                    }
                }
                let mut out_val = serde_json::to_value(&rec).unwrap_or_else(|_| json!({}));
                if turn_active && let Some(obj) = out_val.as_object_mut() {
                    obj.insert("turn_active".into(), Value::Bool(true));
                }
                write_http_response_with_headers(
                    &mut stream,
                    "200 OK",
                    "application/json",
                    "Cache-Control: no-store\r\n",
                    out_val.to_string().as_bytes(),
                )
                .await?;
            } else {
                write_http_response(
                    &mut stream,
                    "404 Not Found",
                    "application/json",
                    br#"{"error":"conversation_not_found"}"#,
                )
                .await?;
            }
        }
        ("PUT", p) if p.starts_with("/v1/conversations/") => {
            let cid = p["/v1/conversations/".len()..].to_owned();
            let mut rec: ConversationRecord = match serde_json::from_slice(&body) {
                Ok(r) => r,
                Err(e) => {
                    return write_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        json!({"error": e.to_string()}).to_string().as_bytes(),
                    )
                    .await;
                }
            };
            rec.id = cid.clone();
            let allow_truncate = parse_query_param(query_str, "truncate") == Some("true");
            // Capture any active turn snapshot so it overlays cleanly AFTER reconciling stale-tab
            // message lists against disk (preventing a stale shorter tab from dropping newer turns
            // or pushing duplicate `active.msg_id` entries onto a truncated prefix).
            let active_snap_opt = state
                .active_conv_turns
                .lock()
                .unwrap()
                .get(&cid)
                .cloned()
                .and_then(|active| {
                    if !active.done.load(Ordering::Acquire) {
                        let snap_msg = active.snapshot.lock().unwrap().clone();
                        Some((active.msg_id.clone(), active.asst_index, snap_msg))
                    } else {
                        None
                    }
                });
            let store = Arc::clone(&state.conversation_store);
            let cid_for_get = cid.clone();
            let res = tokio::task::spawn_blocking(move || {
                if let Some(existing) = store.get(&cid_for_get) {
                    reconcile_incoming_conversation_with_disk(&existing, &mut rec, allow_truncate);
                }
                if let Some((active_msg_id, active_asst_index, snap_msg)) = active_snap_opt {
                    if let Some(pos) = rec
                        .messages
                        .iter()
                        .position(|m| m.get("id").and_then(Value::as_str) == Some(active_msg_id.as_str()))
                    {
                        rec.messages[pos] = snap_msg;
                    } else if active_asst_index < rec.messages.len() {
                        rec.messages[active_asst_index] = snap_msg;
                    } else {
                        rec.messages.push(snap_msg);
                    }
                }
                store.upsert(rec)
            })
            .await
            .map_err(|e| std::io::Error::other(e.to_string()))?;
            match res {
                Ok(saved) => {
                    write_http_response(
                        &mut stream,
                        "200 OK",
                        "application/json",
                        serde_json::to_string(&saved).unwrap().as_bytes(),
                    )
                    .await?;
                }
                Err(err) => {
                    write_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        json!({"error": err}).to_string().as_bytes(),
                    )
                    .await?;
                }
            }
        }
        ("DELETE", p) if p.starts_with("/v1/conversations/") => {
            let cid = p["/v1/conversations/".len()..].to_owned();
            let store = Arc::clone(&state.conversation_store);
            let deleted = tokio::task::spawn_blocking(move || store.delete(&cid))
                .await
                .map_err(|e| std::io::Error::other(e.to_string()))?;
            if let Some(deleted_id) = deleted {
                let resp = json!({
                    "id": deleted_id,
                    "object": "conversation",
                    "deleted": true,
                });
                write_http_response(
                    &mut stream,
                    "200 OK",
                    "application/json",
                    resp.to_string().as_bytes(),
                )
                .await?;
            } else {
                write_http_response(
                    &mut stream,
                    "404 Not Found",
                    "application/json",
                    br#"{"error":"conversation_not_found"}"#,
                )
                .await?;
            }
        }
        ("POST", "/v1/tokenize" | "/tokenize") => {
            handle_tokenize(&mut stream, &state, &body).await?
        }
        ("POST", "/v1/detokenize" | "/detokenize") => {
            handle_detokenize(&mut stream, &state, &body).await?
        }
        ("GET", "/v1/audio/status") => {
            let payload = state.audio_runtime.status_json();
            write_http_response_with_headers(
                &mut stream,
                "200 OK",
                "application/json",
                "Cache-Control: no-store\r\n",
                payload.to_string().as_bytes(),
            )
            .await?;
        }
        ("GET", "/v1/audio/voices") => {
            let payload = state.audio_runtime.voices_catalog_json();
            write_http_response_with_headers(
                &mut stream,
                "200 OK",
                "application/json",
                "Cache-Control: no-store\r\n",
                payload.to_string().as_bytes(),
            )
            .await?;
        }
        ("POST", "/v1/audio/voices") => {
            match state
                .audio_runtime
                .handle_enroll_voice_profile(&headers, &body)
                .await
            {
                Ok(profile) => {
                    write_http_response_with_headers(
                        &mut stream,
                        "200 OK",
                        "application/json",
                        "Cache-Control: no-store\r\n",
                        serde_json::to_string(&profile).unwrap_or_default().as_bytes(),
                    )
                    .await?;
                }
                Err((code, err_msg)) => {
                    write_http_response(
                        &mut stream,
                        http_status_line(code),
                        "application/json",
                        json!({"error": err_msg}).to_string().as_bytes(),
                    )
                    .await?;
                }
            }
        }
        ("GET", p) if p.starts_with("/v1/audio/voices/") && p.ends_with("/sample") => {
            let vid = p
                .trim_start_matches("/v1/audio/voices/")
                .trim_end_matches("/sample")
                .trim_end_matches('/');
            let store = Arc::clone(&state.audio_runtime.voice_store);
            let vid_owned = vid.to_owned();
            let res = tokio::task::spawn_blocking(move || store.read_reference_wav(&vid_owned))
                .await
                .map_err(|e| std::io::Error::other(e.to_string()))?;
            match res {
                Ok(wav_bytes) => {
                    write_http_response_with_headers(
                        &mut stream,
                        "200 OK",
                        "audio/wav",
                        "Cache-Control: no-store\r\n",
                        &wav_bytes,
                    )
                    .await?;
                }
                Err(err_msg) => {
                    write_http_response(
                        &mut stream,
                        "404 Not Found",
                        "application/json",
                        json!({"error": err_msg}).to_string().as_bytes(),
                    )
                    .await?;
                }
            }
        }
        ("GET", p) if p.starts_with("/v1/audio/voices/") => {
            let vid = p["/v1/audio/voices/".len()..].trim_end_matches('/');
            if let Some(prof) = state.audio_runtime.voice_store.get(vid) {
                write_http_response_with_headers(
                    &mut stream,
                    "200 OK",
                    "application/json",
                    "Cache-Control: no-store\r\n",
                    serde_json::to_string(&prof).unwrap_or_default().as_bytes(),
                )
                .await?;
            } else {
                write_http_response(
                    &mut stream,
                    "404 Not Found",
                    "application/json",
                    br#"{"error":"voice_profile_not_found"}"#,
                )
                .await?;
            }
        }
        ("PUT", p) if p.starts_with("/v1/audio/voices/") && p.ends_with("/embedding") => {
            let vid = p
                .trim_start_matches("/v1/audio/voices/")
                .trim_end_matches("/embedding")
                .trim_end_matches('/')
                .to_owned();
            let ext = parse_query_param(query_str, "format").unwrap_or("safetensors").to_owned();
            let hint = parse_query_param(query_str, "engine").map(ToOwned::to_owned);
            let store = Arc::clone(&state.audio_runtime.voice_store);
            let payload = body.clone();
            let res = tokio::task::spawn_blocking(move || {
                store.attach_speaker_embedding(&vid, &payload, &ext, hint)
            })
            .await
            .map_err(|e| std::io::Error::other(e.to_string()))?;
            match res {
                Ok(updated) => {
                    write_http_response(
                        &mut stream,
                        "200 OK",
                        "application/json",
                        serde_json::to_string(&updated).unwrap_or_default().as_bytes(),
                    )
                    .await?;
                }
                Err(err_msg) => {
                    write_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        json!({"error": err_msg}).to_string().as_bytes(),
                    )
                    .await?;
                }
            }
        }
        ("DELETE", p) if p.starts_with("/v1/audio/voices/") => {
            let vid = p["/v1/audio/voices/".len()..].trim_end_matches('/').to_owned();
            let store = Arc::clone(&state.audio_runtime.voice_store);
            let deleted = tokio::task::spawn_blocking(move || store.delete(&vid))
                .await
                .map_err(|e| std::io::Error::other(e.to_string()))?;
            if deleted {
                write_http_response(
                    &mut stream,
                    "200 OK",
                    "application/json",
                    br#"{"deleted":true}"#,
                )
                .await?;
            } else {
                write_http_response(
                    &mut stream,
                    "404 Not Found",
                    "application/json",
                    br#"{"error":"voice_profile_not_found"}"#,
                )
                .await?;
            }
        }
        ("POST", "/v1/audio/transcriptions") => {
            match state
                .audio_runtime
                .handle_transcribe(&headers, query_str, &body)
                .await
            {
                Ok((ctype, bytes)) => {
                    write_http_response_with_headers(
                        &mut stream,
                        "200 OK",
                        ctype,
                        "Cache-Control: no-store\r\n",
                        &bytes,
                    )
                    .await?;
                }
                Err((code, err_msg)) => {
                    write_http_response(
                        &mut stream,
                        http_status_line(code),
                        "application/json",
                        json!({"error": err_msg}).to_string().as_bytes(),
                    )
                    .await?;
                }
            }
        }
        ("POST", "/v1/audio/speech") => {
            match state.audio_runtime.handle_speech(&body).await {
                Ok(out) => {
                    let mut extra = format!(
                        "Cache-Control: no-store\r\nX-Airig-Voice-Mode: {}\r\n",
                        out.voice_mode
                    );
                    if let Some(ref pid) = out.profile_id {
                        extra.push_str(&format!("X-Airig-Voice-Profile: {pid}\r\n"));
                    }
                    write_http_response_with_headers(
                        &mut stream,
                        "200 OK",
                        "audio/wav",
                        &extra,
                        &out.wav_bytes,
                    )
                    .await?;
                }
                Err((code, err_msg)) => {
                    write_http_response(
                        &mut stream,
                        http_status_line(code),
                        "application/json",
                        json!({"error": err_msg}).to_string().as_bytes(),
                    )
                    .await?;
                }
            }
        }
        ("POST", "/v1/chat/completions") => {
            handle_chat_completions(&mut stream, state, &headers, &body).await?
        }
        ("POST", "/v1/messages") => handle_anthropic_messages(&mut stream, state, &body).await?,
        ("GET" | "HEAD", p) => {
            let req_host = headers.get("host").map(String::as_str);
            if let Some(asset) = resolve_web_asset_for_host(p, req_host) {
                let extra = format!(
                    "Cache-Control: {}\r\nX-Airig-UI-Version: {}\r\n{}",
                    asset.cache_control,
                    current_web_ui_version(),
                    asset.extra_headers
                );
                let body_ref: &[u8] = if method == "HEAD" {
                    &[]
                } else {
                    asset.body.as_ref()
                };
                write_http_response_with_headers(
                    &mut stream,
                    "200 OK",
                    asset.content_type,
                    &extra,
                    body_ref,
                )
                .await?;
            } else {
                write_http_response(
                    &mut stream,
                    "404 Not Found",
                    "application/json",
                    br#"{"error":"not_found"}"#,
                )
                .await?;
            }
        }
        _ => {
            write_http_response(
                &mut stream,
                "404 Not Found",
                "application/json",
                br#"{"error":"not_found"}"#,
            )
            .await?;
        }
    }
    Ok(())
}

fn build_grammar_from_openai(req: &Value) -> Result<Option<CompiledGrammar>, String> {
    if req.get("compact_grammar").and_then(|v| v.as_bool()) == Some(true) {
        let dfa = SchemaDfa::compact_v1_schema().map_err(|e| e.to_string())?;
        return Ok(Some(CompiledGrammar::new(dfa)));
    }
    let Some(rf) = req.get("response_format") else {
        return Ok(None);
    };
    let rtype = rf.get("type").and_then(|v| v.as_str()).unwrap_or("");
    match rtype {
        "json_schema" => {
            let schema = rf
                .pointer("/json_schema/schema")
                .or_else(|| rf.get("schema"))
                .ok_or_else(|| "response_format.json_schema missing schema".to_owned())?;
            let dfa = SchemaDfa::from_json_schema(schema).map_err(|e| e.to_string())?;
            Ok(Some(CompiledGrammar::new(dfa)))
        }
        "json_object" => {
            let dfa = SchemaDfa::from_json_schema(&json!({"type": "object"}))
                .map_err(|e| e.to_string())?;
            Ok(Some(CompiledGrammar::new(dfa)))
        }
        _ => Ok(None),
    }
}

fn airig_stats_json(
    session_id: &str,
    stats: &GenerationStats,
    trajectory_id: Option<&str>,
) -> Value {
    json!({
        "session_id": session_id,
        "trajectory_id": trajectory_id,
        "prefill_ms": stats.prefill_ms,
        "decode_ms": stats.decode_ms,
        "decode_tok_s": stats.decode_tok_s,
        "total_ms": stats.total_ms,
        "drafts_proposed": stats.drafts_proposed,
        "drafts_accepted": stats.drafts_accepted,
        "draft_accept_rate": stats.draft_accept_rate,
        "moe_lookups": stats.moe_lookups,
        "moe_hits": stats.moe_hits,
        "moe_hit_rate": stats.moe_hit_rate,
    })
}

enum ActiveStreamParser {
    Qwen(QwenStreamParser),
    Glm(GlmStreamParser),
    Dsv41(Dsv41StreamParser),
}

impl ActiveStreamParser {
    fn new(kind: StreamParserKind, prompt_opens_think: bool, tools: &[Value], seed: u64) -> Self {
        match kind {
            StreamParserKind::Qwen => {
                Self::Qwen(QwenStreamParser::new(prompt_opens_think, tools, seed))
            }
            StreamParserKind::Glm => {
                Self::Glm(GlmStreamParser::new(prompt_opens_think, tools, seed))
            }
            StreamParserKind::Dsv41 => {
                Self::Dsv41(Dsv41StreamParser::new(prompt_opens_think, tools, seed))
            }
        }
    }

    fn push(&mut self, delta: &str) -> Vec<ParsedDelta> {
        match self {
            Self::Qwen(p) => p.push(delta),
            Self::Glm(p) => p.push(delta),
            Self::Dsv41(p) => p.push(delta),
        }
    }

    fn finish(&mut self) -> Vec<ParsedDelta> {
        match self {
            Self::Qwen(p) => p.finish(),
            Self::Glm(p) => p.finish(),
            Self::Dsv41(p) => p.finish(),
        }
    }

    fn tool_call_count(&self) -> usize {
        match self {
            Self::Qwen(p) => p.tool_call_count(),
            Self::Glm(p) => p.tool_call_count(),
            Self::Dsv41(p) => p.tool_call_count(),
        }
    }

    fn had_truncated_tool_call(&self) -> bool {
        match self {
            Self::Qwen(p) => p.had_truncated_tool_call(),
            Self::Glm(p) => p.had_truncated_tool_call(),
            Self::Dsv41(p) => p.had_truncated_tool_call(),
        }
    }

    fn parse_full(
        kind: StreamParserKind,
        raw: &str,
        prompt_opens_think: bool,
        tools: &[Value],
        seed: u64,
    ) -> ParsedFullOutput {
        match kind {
            StreamParserKind::Qwen => {
                QwenStreamParser::parse_full(raw, prompt_opens_think, tools, seed)
            }
            StreamParserKind::Glm => {
                GlmStreamParser::parse_full(raw, prompt_opens_think, tools, seed)
            }
            StreamParserKind::Dsv41 => {
                Dsv41StreamParser::parse_full(raw, prompt_opens_think, tools, seed)
            }
        }
    }
}

async fn ingest_and_encode_request_media(
    state: &Arc<RouterState>,
    snap: &TelemetrySnapshot,
    raw_msgs: Vec<Value>,
    cancel: &Arc<AtomicBool>,
) -> Result<(Vec<Value>, Vec<Arc<EncodedImageEmbeddings>>), String> {
    if !messages_need_media_ingest(&raw_msgs) {
        return Ok((raw_msgs, Vec::new()));
    }
    let _permit = state
        .media_ingest_sem
        .acquire()
        .await
        .map_err(|_| "media ingest semaphore closed".to_owned())?;
    let store = Arc::clone(&state.file_store);
    let vision_hp = snap.vision_hp.clone();
    let is_dsv41 = snap.is_deepseek41;
    let (norm_msgs, pending_imgs) = tokio::task::spawn_blocking(move || {
        ingest_chat_messages(&raw_msgs, &store, vision_hp.as_ref(), is_dsv41)
    })
    .await
    .map_err(|e| format!("media ingestion task failed: {e}"))??;
    drop(_permit);

    if pending_imgs.is_empty() {
        return Ok((norm_msgs, Vec::new()));
    }
    let mut encoded = Vec::with_capacity(pending_imgs.len());
    for img in pending_imgs {
        if cancel.load(Ordering::Acquire) {
            return Err("request cancelled during vision encoding".into());
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        state
            .cmd_tx
            .send(EngineCmd::EncodeVisionImage {
                image: img,
                cancel: Arc::clone(cancel),
                reply: reply_tx,
            })
            .map_err(|_| "engine worker stopped".to_owned())?;
        let enc = reply_rx
            .await
            .map_err(|_| "engine worker dropped vision encode".to_owned())??;
        encoded.push(enc);
    }
    Ok((norm_msgs, encoded))
}

const UNIFIED_TOOL_GUIDELINES_BLOCK: &str = "\
Guidelines:
- Operate like a ruthless staff engineer: verify every symbol, path, and claim against live files, git history, or tool output before acting.
- Execute multi-step tasks autonomously end-to-end: continue calling tools across rounds to implement, test, debug, and verify until the user's requested outcome is complete or genuinely blocked on missing external credentials or destructive confirmation. Do not stop mid-task just to announce your next step.
- Check <available_skills> before starting work. When a skill matches, call `skill` (or `read` on its <location>) on your first turn and follow it.
- Reach for `code_intel` (`explore`, `call_graph`, `ast`, `symbols`, `outline`, `refs`) before blind grep/read when navigating source repositories, and use `tool_search` or `codemode` to discover and batch MCP server tools.
- For web pages, JavaScript SPAs, Web Component Shadow-DOM apps, or bot-protected sites (Cloudflare, DataDome, Turnstile), call `web_browse` (`wait_ms`, `wait_for_selector`, `evaluate`) directly. `web_browse` runs AI-Rig's built-in non-headless stealth Chromium under Xvfb and pierces open Shadow DOM automatically; do not spawn manual `Xvfb` or `chromium --remote-debugging-port` scripts in `bash`.
- Read target files before calling `edit`, use structured `edit` instead of `bash` text patching, batch independent reads, and run real build or test verification before reporting completion.
- Write user-facing prose in ASD-STE100 Simplified Technical English: active voice, simple tense, short sentences (<=20-25 words), explicit subjects and verbs, and lists for 3+ items.";

fn inject_skills_into_messages(messages: Vec<Value>) -> Vec<Value> {
    inject_skills_and_guidelines_into_messages(messages, None, false)
}

fn inject_skills_and_guidelines_into_messages(
    mut messages: Vec<Value>,
    cwd: Option<&std::path::Path>,
    has_tools: bool,
) -> Vec<Value> {
    messages = inject_skills_catalog_into_messages(
        messages,
        crate::skills::available_skills_block_for_cwd(cwd),
    );
    if !has_tools {
        return messages;
    }
    let already_has_guidelines = messages.iter().any(|m| {
        m.get("content")
            .map(|c| match c {
                Value::String(s) => s.contains("Operate like a ruthless staff engineer"),
                Value::Array(arr) => arr.iter().any(|b| {
                    b.get("text")
                        .and_then(Value::as_str)
                        .is_some_and(|t| t.contains("Operate like a ruthless staff engineer"))
                }),
                _ => false,
            })
            .unwrap_or(false)
    });
    if already_has_guidelines {
        return messages;
    }
    let mut addendum = UNIFIED_TOOL_GUIDELINES_BLOCK.to_owned();
    if let Some(dir) = cwd {
        addendum.push_str(&format!("\nCurrent workspace cwd: {}", dir.display()));
    }
    if let Some(first) = messages.first_mut()
        && first.get("role").and_then(Value::as_str) == Some("system")
    {
        match first.get_mut("content") {
            Some(Value::String(s)) => {
                s.push_str("\n\n");
                s.push_str(&addendum);
            }
            Some(Value::Array(arr)) => {
                arr.push(json!({"type": "text", "text": addendum}));
            }
            _ => {
                first["content"] = Value::String(addendum);
            }
        }
        return messages;
    }
    messages.insert(0, json!({"role": "system", "content": addendum}));
    messages
}

fn inject_skills_catalog_into_messages(mut messages: Vec<Value>, catalog: Option<String>) -> Vec<Value> {
    let Some(catalog) = catalog else {
        return messages;
    };
    let already_present = messages.iter().any(|m| {
        m.get("content")
            .map(|c| match c {
                Value::String(s) => s.contains("<available_skills>"),
                Value::Array(arr) => arr.iter().any(|b| {
                    b.get("text")
                        .and_then(Value::as_str)
                        .is_some_and(|t| t.contains("<available_skills>"))
                }),
                _ => false,
            })
            .unwrap_or(false)
    });
    if already_present {
        return messages;
    }
    if let Some(first) = messages.first_mut()
        && first.get("role").and_then(Value::as_str) == Some("system")
    {
        match first.get_mut("content") {
            Some(Value::String(s)) => {
                s.push_str("\n\n");
                s.push_str(&catalog);
            }
            Some(Value::Array(arr)) => {
                arr.push(json!({"type": "text", "text": catalog}));
            }
            _ => {
                first["content"] = Value::String(catalog);
            }
        }
        return messages;
    }
    messages.insert(0, json!({"role": "system", "content": catalog}));
    messages
}

async fn handle_chat_completions(
    stream: &mut RouterStream,
    state: Arc<RouterState>,
    headers: &HashMap<String, String>,
    body: &[u8],
) -> std::io::Result<()> {
    let req: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            return write_http_response(
                stream,
                "400 Bad Request",
                "application/json",
                json!({"error": e.to_string()}).to_string().as_bytes(),
            )
            .await;
        }
    };
    state.metrics.requests_total.fetch_add(1, Ordering::Relaxed);

    let raw_model_opt = req.get("model").and_then(|v| v.as_str());
    let requested_model = raw_model_opt
        .unwrap_or(&state.config.gateway.default_model)
        .to_owned();
    let is_stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let role_hint = req
        .get("role")
        .or_else(|| req.pointer("/extra_body/role"))
        .and_then(|v| v.as_str())
        .unwrap_or("default")
        .to_owned();

    // Optional Google Colab Tailscale burst if role or model explicitly targets enabled burst node.
    if let Some(node) = state
        .config
        .nodes
        .iter()
        .find(|n| n.enabled && n.kind == "colab_tailscale_openai" && (n.model == requested_model || n.route_roles.contains(&role_hint)))
        && state.colab_breaker.lock().await.allow_burst(10.0)
        && let Ok(remote_resp) = forward_http_post(&node.endpoint, "/chat/completions", body).await
    {
        return write_http_response(stream, "200 OK", "application/json", &remote_resp).await;
    }

    let snap = match ensure_local_model_loaded(&state, raw_model_opt).await {
        Ok(s) => s,
        Err(err) => {
            return write_http_response(
                stream,
                "400 Bad Request",
                "application/json",
                json!({"error": err}).to_string().as_bytes(),
            )
            .await;
        }
    };
    let is_glm5 = snap.is_glm5;
    let is_qwen4 = snap.is_qwen4;
    let is_deepseek41 = snap.is_deepseek41;
    let model = match raw_model_opt {
        Some(m) if !is_generic_model_alias(m) => m.to_owned(),
        _ => snap.loaded_model.clone(),
    };

    let grammar = match build_grammar_from_openai(&req) {
        Ok(g) => g,
        Err(e) => {
            return write_http_response(
                stream,
                "400 Bad Request",
                "application/json",
                json!({"error": e}).to_string().as_bytes(),
            )
            .await;
        }
    };

    let raw_msgs_val = req
        .get("messages")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let req_cwd_opt = req
        .get("cwd")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let resolved_chat_cwd = state.tool_registry.effective_cwd(req_cwd_opt);
    let has_req_tools = req
        .get("tools")
        .and_then(|v| v.as_array())
        .is_some_and(|arr| !arr.is_empty());
    let antiloop_streak = req
        .get("antiloop_streak")
        .or_else(|| req.pointer("/extra_body/antiloop_streak"))
        .and_then(Value::as_u64)
        .unwrap_or(0) as u32;
    let raw_msgs_val = sanitize_messages_for_inference_with_antiloop(raw_msgs_val, antiloop_streak);
    let mut raw_msgs_val = inject_skills_and_guidelines_into_messages(
        raw_msgs_val,
        Some(&resolved_chat_cwd),
        has_req_tools,
    );
    let req_max_for_fit = req
        .get("max_tokens")
        .or_else(|| req.get("max_completion_tokens"))
        .and_then(|v| v.as_u64())
        .map(|n| n as usize)
        .unwrap_or(1024);
    fit_request_messages_to_model_context(
        &state,
        &snap,
        &req,
        grammar.is_some(),
        &mut raw_msgs_val,
        req_max_for_fit,
        1024,
    );
    let cancel = Arc::new(AtomicBool::new(false));
    let _cancel_guard = CancelOnDrop(Arc::clone(&cancel));
    let (msgs_val, media_images) =
        match ingest_and_encode_request_media(&state, &snap, raw_msgs_val, &cancel).await {
            Ok(res) => res,
            Err(err) => {
                return write_http_response(
                    stream,
                    "400 Bad Request",
                    "application/json",
                    json!({"error": err}).to_string().as_bytes(),
                )
                .await;
            }
        };

    let parser_kind = if is_glm5 {
        StreamParserKind::Glm
    } else if is_deepseek41 {
        StreamParserKind::Dsv41
    } else {
        StreamParserKind::Qwen
    };
    let (prompt, prompt_opens_think, tools_for_parser, rich_mode) = if is_glm5 {
        let opts = extract_glm_options(&req, grammar.is_some());
        let opens_think = opts.enable_thinking;
        let tools = opts.tools.clone();
        (
            PromptInput::RichGlm {
                messages: msgs_val,
                opts,
            },
            opens_think,
            tools,
            true,
        )
    } else if is_deepseek41 {
        let opts = extract_dsv41_options(&req, grammar.is_some());
        let opens_think = format_dsv41_prompt_opens_think(&msgs_val, &opts);
        let tools = opts.tools.clone();
        (
            PromptInput::RichDsv41 {
                messages: msgs_val,
                opts,
            },
            opens_think,
            tools,
            true,
        )
    } else if is_qwen4 || is_rich_openai_request(&req) {
        let opts = extract_qwen_options_for_model(&req, grammar.is_some(), is_qwen4);
        let opens_think = opts.enable_thinking;
        let tools = opts.tools.clone();
        (
            PromptInput::RichQwen {
                messages: msgs_val,
                opts,
            },
            opens_think,
            tools,
            true,
        )
    } else {
        let messages: Vec<ChatMessage> = msgs_val
            .iter()
            .map(|m| ChatMessage {
                role: m["role"].as_str().unwrap_or("user").to_owned(),
                content: render_message_text(m.get("content").unwrap_or(&Value::Null)),
            })
            .collect();
        (PromptInput::Legacy(messages), false, Vec::new(), false)
    };

    let default_max = match role_hint.as_str() {
        "scout" => 256,
        "architect" | "leader" => 1024,
        _ => 512,
    };
    let max_tokens = req
        .get("max_tokens")
        .or_else(|| req.get("max_completion_tokens"))
        .and_then(|v| v.as_u64())
        .map(|n| n as usize)
        .unwrap_or(default_max);
    let sampling = build_chat_sampling_params(
        &req,
        max_tokens,
        is_qwen4,
        is_deepseek41,
        has_req_tools,
        grammar.is_some(),
        antiloop_streak,
    );

    let header_sid = headers
        .get("x-session-affinity")
        .or_else(|| headers.get("x-session-id"))
        .or_else(|| headers.get("session_id"))
        .filter(|s| !s.is_empty())
        .cloned();
    let explicit_sid = req
        .get("session_id")
        .or_else(|| req.pointer("/extra_body/session_id"))
        .or_else(|| req.get("prompt_cache_key"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_owned())
        .or(header_sid);
    let has_explicit_sid = explicit_sid.is_some();
    let req_seq = state.session_counter.fetch_add(1, Ordering::Relaxed);
    let session_id = explicit_sid.unwrap_or_else(|| format!("req-{req_seq}"));
    let ephemeral_from_compat = req
        .get("airig_ephemeral")
        .or_else(|| req.pointer("/extra_body/airig_ephemeral"))
        .and_then(|v| v.as_bool());
    let ephemeral = req
        .get("ephemeral")
        .or_else(|| req.pointer("/extra_body/ephemeral"))
        .and_then(|v| v.as_bool())
        .or(ephemeral_from_compat)
        .unwrap_or(!has_explicit_sid);
    let parent_id = req
        .get("parent_session_id")
        .or_else(|| req.pointer("/extra_body/parent_session_id"))
        .and_then(|v| v.as_str())
        .map(|s| s.to_owned());
    let reset = req
        .get("reset_session")
        .or_else(|| req.pointer("/extra_body/reset_session"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let raw_thinking_budget = req
        .get("thinking_budget_tokens")
        .or_else(|| req.get("thinking_budget"))
        .or_else(|| req.get("thinking_token_budget"))
        .or_else(|| req.get("reasoning_budget_tokens"))
        .or_else(|| req.pointer("/extra_body/thinking_budget_tokens"))
        .or_else(|| req.pointer("/extra_body/thinking_budget"))
        .and_then(|v| v.as_i64());
    let thinking_budget = if is_deepseek41 {
        let raw_eff = req
            .get("reasoning_effort")
            .or_else(|| req.pointer("/reasoning/effort"))
            .or_else(|| req.pointer("/extra_body/reasoning_effort"))
            .or_else(|| req.pointer("/chat_template_kwargs/reasoning_effort"))
            .or_else(|| req.pointer("/extra_body/chat_template_kwargs/reasoning_effort"))
            .and_then(|v| v.as_str());
        let high_cap_env = std::env::var("AIRIG_DSV41_HIGH_THINK_CAP").ok();
        resolve_dsv41_thinking_budget(
            raw_thinking_budget,
            raw_eff,
            prompt_opens_think,
            high_cap_env.as_deref(),
        )
    } else {
        match raw_thinking_budget {
            Some(0) if prompt_opens_think => 1,
            Some(n) if n > 0 => n as usize,
            _ => 0,
        }
    };

    let spec_k_override = req
        .get("spec_k")
        .or_else(|| req.pointer("/extra_body/spec_k"))
        .and_then(|v| v.as_u64())
        .map(|n| (n as usize).min(8));

    let adapter_spec = req
        .get("airig_adapter")
        .or_else(|| req.get("adapter"))
        .or_else(|| req.pointer("/extra_body/airig_adapter"))
        .and_then(|v| v.as_str())
        .map(|s| s.to_owned())
        .or_else(|| {
            req.get("model")
                .and_then(|v| v.as_str())
                .and_then(|m| m.split_once('+').map(|(_, a)| a.to_owned()))
        });

    let trace_tag = req
        .get("trajectory_tag")
        .or_else(|| req.pointer("/extra_body/trajectory_tag"))
        .and_then(|v| v.as_str())
        .or_else(|| headers.get("x-airig-trace-tag").map(|s| s.as_str()))
        .unwrap_or("live")
        .to_owned();

    const MAX_TRUNC_TOOL_RETRIES: u32 = 2;
    let has_grammar = grammar.is_some();
    let stop_sequences = parse_openai_stop_sequences(&req);

    let (event_tx, mut event_rx) = tokio_mpsc::unbounded_channel();
    if state
        .cmd_tx
        .send(EngineCmd::Chat {
            session_id: session_id.clone(),
            parent_id: parent_id.clone(),
            adapter_spec: adapter_spec.clone(),
            trace_tag: trace_tag.clone(),
            reset,
            ephemeral,
            is_stream,
            prompt: prompt.clone(),
            media_images: media_images.clone(),
            thinking_budget,
            spec_k_override,
            antiloop_streak,
            sampling,
            grammar,
            cancel: Arc::clone(&cancel),
            event_tx,
        })
        .is_err()
    {
        return write_http_response(
            stream,
            "503 Service Unavailable",
            "application/json",
            br#"{"error":"engine worker stopped"}"#,
        )
        .await;
    }

    let now = unix_ts();
    let cmpl_id = format!("chatcmpl-{now}-{req_seq}");
    let (mut rd, mut wr) = tokio::io::split(stream);
    let disconnect = wait_client_disconnect_io(&mut rd);
    tokio::pin!(disconnect);

    if is_stream {
        const SSE_HEADERS: &[u8] = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache, no-transform\r\nX-Accel-Buffering: no\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
        let mut headers_sent = false;
        let mut role_sent = false;
        let mut content_emitted = false;
        let mut reasoning_emitted = false;
        let mut need_reasoning_sep = false;
        let mut accum_generated_tokens = 0usize;
        let mut trunc_retries = 0u32;
        let stop_on_tool_call = stop_sequences
            .iter()
            .any(|s| s.contains("DSML") || s.contains("<tool_call>") || s.contains("<function="));
        let mut stop_scanner = StopSequenceScanner::new(stop_sequences.clone());
        let mut stopped_by_stop_seq = false;
        let mut parser = rich_mode.then(|| {
            ActiveStreamParser::new(parser_kind, prompt_opens_think, &tools_for_parser, req_seq)
        });
        let mut keepalive = tokio::time::interval_at(
            tokio::time::Instant::now() + std::time::Duration::from_secs(5),
            std::time::Duration::from_secs(5),
        );
        keepalive.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

        let write_sse_delta = |delta_obj: Value| -> String {
            let chunk = json!({
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": now,
                "model": model,
                "choices": [{"index": 0, "delta": delta_obj, "finish_reason": null}]
            });
            format!("data: {chunk}\n\n")
        };

        loop {
            let ev = tokio::select! {
                biased;
                _ = &mut disconnect => {
                    return Ok(());
                }
                ev = event_rx.recv() => match ev {
                    Some(ev) => ev,
                    None => break,
                },
                _ = keepalive.tick() => {
                    if !headers_sent {
                        wr.write_all(SSE_HEADERS).await?;
                        headers_sent = true;
                    }
                    wr.write_all(b": keepalive\n\n").await?;
                    wr.flush().await?;
                    continue;
                }
            };
            match ev {
                ChatStreamEvent::Delta(delta) => {
                    if stopped_by_stop_seq {
                        continue;
                    }
                    if let Some(ref mut p) = parser {
                        let parsed = p.push(&delta);
                        for item in parsed {
                            if stopped_by_stop_seq {
                                break;
                            }
                            let emit_item = match item {
                                ParsedDelta::Content(c) => {
                                    let (visible, hit_stop) = stop_scanner.push(&c);
                                    if hit_stop {
                                        stopped_by_stop_seq = true;
                                        cancel.store(true, Ordering::Release);
                                    }
                                    if visible.is_empty() {
                                        continue;
                                    }
                                    ParsedDelta::Content(visible)
                                }
                                ParsedDelta::ToolCall(_) if stop_on_tool_call => {
                                    stopped_by_stop_seq = true;
                                    cancel.store(true, Ordering::Release);
                                    break;
                                }
                                other => other,
                            };
                            if !headers_sent {
                                wr.write_all(SSE_HEADERS).await?;
                                headers_sent = true;
                            }
                            let mut delta_obj = serde_json::Map::new();
                            if !role_sent {
                                role_sent = true;
                                delta_obj.insert("role".into(), json!("assistant"));
                            }
                            match emit_item {
                                ParsedDelta::Reasoning(r) => {
                                    let r_out = if need_reasoning_sep {
                                        need_reasoning_sep = false;
                                        format!("\n\n{r}")
                                    } else {
                                        r
                                    };
                                    reasoning_emitted = true;
                                    delta_obj.insert("reasoning_content".into(), json!(r_out));
                                }
                                ParsedDelta::Content(c) => {
                                    content_emitted = true;
                                    delta_obj.insert("content".into(), json!(c));
                                }
                                ParsedDelta::ToolCall(tc) => {
                                    delta_obj.insert(
                                        "tool_calls".into(),
                                        json!([tool_call_to_openai_json(&tc)]),
                                    );
                                }
                            }
                            wr.write_all(write_sse_delta(Value::Object(delta_obj)).as_bytes())
                                .await?;
                            wr.flush().await?;
                            keepalive.reset();
                        }
                    } else {
                        let (visible, hit_stop) = stop_scanner.push(&delta);
                        if hit_stop {
                            stopped_by_stop_seq = true;
                            cancel.store(true, Ordering::Release);
                        }
                        if visible.is_empty() {
                            continue;
                        }
                        if !headers_sent {
                            wr.write_all(SSE_HEADERS).await?;
                            headers_sent = true;
                        }
                        content_emitted = true;
                        let delta_obj = if !role_sent {
                            role_sent = true;
                            json!({"role": "assistant", "content": visible})
                        } else {
                            json!({"content": visible})
                        };
                        wr.write_all(write_sse_delta(delta_obj).as_bytes()).await?;
                        wr.flush().await?;
                        keepalive.reset();
                    }
                }
                ChatStreamEvent::Finished {
                    stats,
                    total_prompt_tokens,
                    cached_tokens,
                    stopped_by_eos,
                    trajectory_id,
                    ..
                } => {
                    state
                        .metrics
                        .tokens_generated_total
                        .fetch_add(stats.generated_tokens as u64, Ordering::Relaxed);
                    let finished_items = parser
                        .as_mut()
                        .map(ActiveStreamParser::finish)
                        .unwrap_or_default();
                    let tool_calls_emitted = parser
                        .as_ref()
                        .map_or(0, ActiveStreamParser::tool_call_count);
                    let had_trunc_tc = parser
                        .as_ref()
                        .is_some_and(ActiveStreamParser::had_truncated_tool_call);

                    if !has_grammar
                        && had_trunc_tc
                        && tool_calls_emitted == 0
                        && !content_emitted
                        && !stopped_by_stop_seq
                        && trunc_retries < MAX_TRUNC_TOOL_RETRIES
                    {
                        trunc_retries += 1;
                        let retry_streak = antiloop_streak.saturating_add(trunc_retries);
                        let retry_sampling = build_chat_sampling_params(
                            &req,
                            max_tokens,
                            is_qwen4,
                            is_deepseek41,
                            has_req_tools,
                            false,
                            retry_streak,
                        );
                        let retry_tb = if prompt_opens_think {
                            if thinking_budget == 0 {
                                512
                            } else {
                                thinking_budget.min(512)
                            }
                        } else {
                            0
                        };
                        let (retry_tx, retry_rx) = tokio_mpsc::unbounded_channel();
                        if state
                            .cmd_tx
                            .send(EngineCmd::Chat {
                                session_id: session_id.clone(),
                                parent_id: None,
                                adapter_spec: adapter_spec.clone(),
                                trace_tag: trace_tag.clone(),
                                reset: ephemeral,
                                ephemeral,
                                is_stream: true,
                                prompt: prompt.clone(),
                                media_images: media_images.clone(),
                                thinking_budget: retry_tb,
                                spec_k_override,
                                antiloop_streak: retry_streak,
                                sampling: retry_sampling,
                                grammar: None,
                                cancel: Arc::clone(&cancel),
                                event_tx: retry_tx,
                            })
                            .is_ok()
                        {
                            accum_generated_tokens =
                                accum_generated_tokens.saturating_add(stats.generated_tokens);
                            parser = rich_mode.then(|| {
                                ActiveStreamParser::new(
                                    parser_kind,
                                    prompt_opens_think,
                                    &tools_for_parser,
                                    req_seq.wrapping_add(u64::from(trunc_retries) * 1000),
                                )
                            });
                            stop_scanner = StopSequenceScanner::new(stop_sequences.clone());
                            if reasoning_emitted {
                                need_reasoning_sep = true;
                            }
                            event_rx = retry_rx;
                            keepalive.reset();
                            continue;
                        }
                    }

                    if !headers_sent {
                        wr.write_all(SSE_HEADERS).await?;
                    }
                    for item in finished_items {
                        if stopped_by_stop_seq {
                            break;
                        }
                        let emit_item = match item {
                            ParsedDelta::Content(c) => {
                                let (visible, hit_stop) = stop_scanner.push(&c);
                                if hit_stop {
                                    stopped_by_stop_seq = true;
                                }
                                if visible.is_empty() {
                                    continue;
                                }
                                ParsedDelta::Content(visible)
                            }
                            ParsedDelta::ToolCall(_) if stop_on_tool_call => {
                                stopped_by_stop_seq = true;
                                break;
                            }
                            other => other,
                        };
                        let mut delta_obj = serde_json::Map::new();
                        if !role_sent {
                            role_sent = true;
                            delta_obj.insert("role".into(), json!("assistant"));
                        }
                        match emit_item {
                            ParsedDelta::Reasoning(r) => {
                                let r_out = if need_reasoning_sep {
                                    need_reasoning_sep = false;
                                    format!("\n\n{r}")
                                } else {
                                    r
                                };
                                delta_obj.insert("reasoning_content".into(), json!(r_out));
                            }
                            ParsedDelta::Content(c) => {
                                delta_obj.insert("content".into(), json!(c));
                            }
                            ParsedDelta::ToolCall(tc) => {
                                delta_obj.insert(
                                    "tool_calls".into(),
                                    json!([tool_call_to_openai_json(&tc)]),
                                );
                            }
                        }
                        wr.write_all(write_sse_delta(Value::Object(delta_obj)).as_bytes())
                            .await?;
                    }
                    if !stopped_by_stop_seq {
                        let tail_visible = stop_scanner.finish();
                        if !tail_visible.is_empty() {
                            let mut delta_obj = serde_json::Map::new();
                            if !role_sent {
                                role_sent = true;
                                delta_obj.insert("role".into(), json!("assistant"));
                            }
                            delta_obj.insert("content".into(), json!(tail_visible));
                            wr.write_all(write_sse_delta(Value::Object(delta_obj)).as_bytes())
                                .await?;
                        }
                    }
                    if !role_sent {
                        wr.write_all(
                            write_sse_delta(json!({"role": "assistant", "content": ""})).as_bytes(),
                        )
                        .await?;
                    }
                    let finish_reason = resolve_chat_finish_reason(
                        tool_calls_emitted,
                        stopped_by_stop_seq,
                        stopped_by_eos,
                        stats.generated_tokens,
                        max_tokens,
                    );
                    let total_completion_tokens =
                        accum_generated_tokens.saturating_add(stats.generated_tokens);
                    let chunk_end = json!({
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": now,
                        "model": model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        "usage": {
                            "prompt_tokens": total_prompt_tokens,
                            "completion_tokens": total_completion_tokens,
                            "total_tokens": total_prompt_tokens + total_completion_tokens,
                            "prompt_tokens_details": {
                                "cached_tokens": cached_tokens
                            }
                        },
                        "airig_stats": airig_stats_json(&session_id, &stats, trajectory_id.as_deref())
                    });
                    wr.write_all(format!("data: {chunk_end}\n\ndata: [DONE]\n\n").as_bytes())
                        .await?;
                    return wr.flush().await;
                }
                ChatStreamEvent::Error(msg) => {
                    if !headers_sent {
                        return write_http_response(
                            &mut wr,
                            "500 Internal Server Error",
                            "application/json",
                            json!({"error": msg}).to_string().as_bytes(),
                        )
                        .await;
                    }
                    let mut delta_obj = serde_json::Map::new();
                    if !role_sent {
                        delta_obj.insert("role".into(), json!("assistant"));
                    }
                    delta_obj.insert("content".into(), json!(format!("\n\n[airig error: {msg}]")));
                    let err_chunk = json!({
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": now,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": Value::Object(delta_obj),
                            "finish_reason": "stop"
                        }],
                        "error": {"message": msg}
                    });
                    wr.write_all(format!("data: {err_chunk}\n\ndata: [DONE]\n\n").as_bytes())
                        .await?;
                    return wr.flush().await;
                }
            }
        }
        if stopped_by_stop_seq {
            if !headers_sent {
                wr.write_all(SSE_HEADERS).await?;
            }
            if !role_sent {
                wr.write_all(
                    write_sse_delta(json!({"role": "assistant", "content": ""})).as_bytes(),
                )
                .await?;
            }
            let chunk_end = json!({
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": now,
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            });
            wr.write_all(format!("data: {chunk_end}\n\ndata: [DONE]\n\n").as_bytes())
                .await?;
            return wr.flush().await;
        }
        Ok(())
    } else {
        let mut accum_generated_tokens = 0usize;
        let mut trunc_retries = 0u32;
        loop {
            let ev = tokio::select! {
                biased;
                _ = &mut disconnect => {
                    return Ok(());
                }
                ev = event_rx.recv() => match ev {
                    Some(ev) => ev,
                    None => break,
                },
            };
            match ev {
                ChatStreamEvent::Delta(_) => {}
                ChatStreamEvent::Finished {
                    full_text,
                    stats,
                    total_prompt_tokens,
                    cached_tokens,
                    stopped_by_eos,
                    trajectory_id,
                } => {
                    state
                        .metrics
                        .tokens_generated_total
                        .fetch_add(stats.generated_tokens as u64, Ordering::Relaxed);

                    let (message_val, finish_reason) = if rich_mode {
                        let mut parsed = ActiveStreamParser::parse_full(
                            parser_kind,
                            &full_text,
                            prompt_opens_think,
                            &tools_for_parser,
                            req_seq.wrapping_add(u64::from(trunc_retries) * 1000),
                        );
                        let hit_stop =
                            truncate_at_earliest_stop(&mut parsed.content, &stop_sequences);
                        if !has_grammar
                            && parsed.truncated_tool_call
                            && parsed.tool_calls.is_empty()
                            && !hit_stop
                            && trunc_retries < MAX_TRUNC_TOOL_RETRIES
                        {
                            trunc_retries += 1;
                            let retry_streak = antiloop_streak.saturating_add(trunc_retries);
                            let retry_sampling = build_chat_sampling_params(
                                &req,
                                max_tokens,
                                is_qwen4,
                                is_deepseek41,
                                has_req_tools,
                                false,
                                retry_streak,
                            );
                            let retry_tb = if prompt_opens_think {
                                if thinking_budget == 0 {
                                    512
                                } else {
                                    thinking_budget.min(512)
                                }
                            } else {
                                0
                            };
                            let (retry_tx, retry_rx) = tokio_mpsc::unbounded_channel();
                            if state
                                .cmd_tx
                                .send(EngineCmd::Chat {
                                    session_id: session_id.clone(),
                                    parent_id: None,
                                    adapter_spec: adapter_spec.clone(),
                                    trace_tag: trace_tag.clone(),
                                    reset: ephemeral,
                                    ephemeral,
                                    is_stream: false,
                                    prompt: prompt.clone(),
                                    media_images: media_images.clone(),
                                    thinking_budget: retry_tb,
                                    spec_k_override,
                                    antiloop_streak: retry_streak,
                                    sampling: retry_sampling,
                                    grammar: None,
                                    cancel: Arc::clone(&cancel),
                                    event_tx: retry_tx,
                                })
                                .is_ok()
                            {
                                accum_generated_tokens =
                                    accum_generated_tokens.saturating_add(stats.generated_tokens);
                                event_rx = retry_rx;
                                continue;
                            }
                        }
                        let mut msg = serde_json::Map::new();
                        msg.insert("role".into(), json!("assistant"));
                        if parsed.content.is_empty() && !parsed.tool_calls.is_empty() {
                            msg.insert("content".into(), Value::Null);
                        } else {
                            msg.insert("content".into(), json!(parsed.content));
                        }
                        if !parsed.reasoning.is_empty() {
                            let (clean_r, _) = sanitize_reasoning_text(&parsed.reasoning);
                            msg.insert("reasoning_content".into(), json!(clean_r));
                        }
                        if !parsed.tool_calls.is_empty() {
                            let tcs: Vec<Value> = parsed
                                .tool_calls
                                .iter()
                                .map(tool_call_to_openai_json)
                                .collect();
                            msg.insert("tool_calls".into(), Value::Array(tcs));
                        }
                        let fr = resolve_chat_finish_reason(
                            parsed.tool_calls.len(),
                            hit_stop,
                            stopped_by_eos,
                            stats.generated_tokens,
                            max_tokens,
                        );
                        (Value::Object(msg), fr)
                    } else {
                        let mut text_out = full_text;
                        let hit_stop = truncate_at_earliest_stop(&mut text_out, &stop_sequences);
                        let fr = resolve_chat_finish_reason(
                            0,
                            hit_stop,
                            stopped_by_eos,
                            stats.generated_tokens,
                            max_tokens,
                        );
                        (json!({"role": "assistant", "content": text_out}), fr)
                    };

                    let total_completion_tokens =
                        accum_generated_tokens.saturating_add(stats.generated_tokens);
                    let resp = json!({
                        "id": cmpl_id,
                        "object": "chat.completion",
                        "created": now,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "message": message_val,
                            "finish_reason": finish_reason
                        }],
                        "usage": {
                            "prompt_tokens": total_prompt_tokens,
                            "completion_tokens": total_completion_tokens,
                            "total_tokens": total_prompt_tokens + total_completion_tokens,
                            "prompt_tokens_details": {
                                "cached_tokens": cached_tokens
                            }
                        },
                        "airig_stats": airig_stats_json(&session_id, &stats, trajectory_id.as_deref())
                    });
                    return write_http_response(
                        &mut wr,
                        "200 OK",
                        "application/json",
                        resp.to_string().as_bytes(),
                    )
                    .await;
                }
                ChatStreamEvent::Error(msg) => {
                    return write_http_response(
                        &mut wr,
                        "500 Internal Server Error",
                        "application/json",
                        json!({"error": msg}).to_string().as_bytes(),
                    )
                    .await;
                }
            }
        }
        write_http_response(
            &mut wr,
            "503 Service Unavailable",
            "application/json",
            br#"{"error":"engine worker terminated"}"#,
        )
        .await
    }
}

async fn handle_anthropic_messages(
    stream: &mut RouterStream,
    state: Arc<RouterState>,
    body: &[u8],
) -> std::io::Result<()> {
    let req: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            return write_http_response(
                stream,
                "400 Bad Request",
                "application/json",
                json!({"error": {"type": "invalid_request_error", "message": e.to_string()}})
                    .to_string()
                    .as_bytes(),
            )
            .await;
        }
    };
    state.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
    let mut raw_msgs = Vec::new();
    if let Some(sys) = req.get("system") {
        if let Some(s) = sys.as_str() {
            raw_msgs.push(json!({"role": "system", "content": s}));
        } else if sys.is_array() {
            raw_msgs.push(json!({"role": "system", "content": sys}));
        }
    }
    if let Some(arr) = req.get("messages").and_then(|v| v.as_array()) {
        raw_msgs.extend(arr.iter().cloned());
    }
    let raw_msgs = sanitize_messages_for_inference(raw_msgs);
    let raw_msgs = inject_skills_into_messages(raw_msgs);
    let sampling = SamplingParams {
        max_tokens: req.get("max_tokens").and_then(|v| v.as_u64()).unwrap_or(512) as usize,
        temperature: req.get("temperature").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
        top_k: 20,
        top_p: 0.95,
        ..SamplingParams::default()
    };
    let raw_model_opt = req.get("model").and_then(|v| v.as_str());
    let snap = match ensure_local_model_loaded(&state, raw_model_opt).await {
        Ok(s) => s,
        Err(err) => {
            return write_http_response(
                stream,
                "400 Bad Request",
                "application/json",
                json!({"error": {"type": "invalid_request_error", "message": err}})
                    .to_string()
                    .as_bytes(),
            )
            .await;
        }
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let _cancel_guard = CancelOnDrop(Arc::clone(&cancel));
    let (norm_msgs, media_images) =
        match ingest_and_encode_request_media(&state, &snap, raw_msgs, &cancel).await {
            Ok(res) => res,
            Err(err) => {
                return write_http_response(
                    stream,
                    "400 Bad Request",
                    "application/json",
                    json!({"error": {"type": "invalid_request_error", "message": err}})
                        .to_string()
                        .as_bytes(),
                )
                .await;
            }
        };
    let messages: Vec<ChatMessage> = norm_msgs
        .iter()
        .map(|m| ChatMessage {
            role: m["role"].as_str().unwrap_or("user").to_owned(),
            content: render_message_text(m.get("content").unwrap_or(&Value::Null)),
        })
        .collect();
    let model = match raw_model_opt {
        Some(m) if !is_generic_model_alias(m) => m.to_owned(),
        _ => snap.loaded_model.clone(),
    };
    let sid = format!(
        "msg-{}",
        state.session_counter.fetch_add(1, Ordering::Relaxed)
    );
    let adapter_spec = req
        .get("airig_adapter")
        .or_else(|| req.get("adapter"))
        .and_then(|v| v.as_str())
        .map(|s| s.to_owned())
        .or_else(|| model.split_once('+').map(|(_, a)| a.to_owned()));
    let (event_tx, mut event_rx) = tokio_mpsc::unbounded_channel();
    if state
        .cmd_tx
        .send(EngineCmd::Chat {
            session_id: sid,
            parent_id: None,
            adapter_spec,
            trace_tag: "messages".to_owned(),
            reset: true,
            ephemeral: true,
            is_stream: false,
            prompt: PromptInput::Legacy(messages),
            media_images,
            thinking_budget: 0,
            spec_k_override: None,
            antiloop_streak: 0,
            sampling,
            grammar: None,
            cancel,
            event_tx,
        })
        .is_err()
    {
        return write_http_response(
            stream,
            "503 Service Unavailable",
            "application/json",
            br#"{"error":{"type":"api_error","message":"engine worker stopped"}}"#,
        )
        .await;
    }

    let (mut rd, mut wr) = tokio::io::split(stream);
    let disconnect = wait_client_disconnect_io(&mut rd);
    tokio::pin!(disconnect);

    loop {
        let ev = tokio::select! {
            biased;
            _ = &mut disconnect => {
                return Ok(());
            }
            ev = event_rx.recv() => match ev {
                Some(ev) => ev,
                None => break,
            },
        };
        match ev {
            ChatStreamEvent::Delta(_) => {}
            ChatStreamEvent::Finished {
                full_text, stats, ..
            } => {
                state
                    .metrics
                    .tokens_generated_total
                    .fetch_add(stats.generated_tokens as u64, Ordering::Relaxed);
                let visible_text = if snap.is_glm5 {
                    GlmStreamParser::parse_full(&full_text, true, &[], 0).content
                } else if snap.is_deepseek41 {
                    Dsv41StreamParser::parse_full(&full_text, true, &[], 0).content
                } else if snap.is_qwen4 {
                    QwenStreamParser::parse_full(&full_text, true, &[], 0).content
                } else {
                    full_text
                };
                let resp = json!({
                    "id": format!("msg_{}", unix_ts()),
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [{"type": "text", "text": visible_text}],
                    "stop_reason": "end_turn",
                    "usage": {
                        "input_tokens": stats.prompt_tokens,
                        "output_tokens": stats.generated_tokens
                    }
                });
                return write_http_response(
                    &mut wr,
                    "200 OK",
                    "application/json",
                    resp.to_string().as_bytes(),
                )
                .await;
            }
            ChatStreamEvent::Error(msg) => {
                return write_http_response(
                    &mut wr,
                    "500 Internal Server Error",
                    "application/json",
                    json!({"error": {"type": "api_error", "message": msg}})
                        .to_string()
                        .as_bytes(),
                )
                .await;
            }
        }
    }
    write_http_response(
        &mut wr,
        "503 Service Unavailable",
        "application/json",
        br#"{"error":{"type":"api_error","message":"engine worker terminated"}}"#,
    )
    .await
}

fn parse_openai_stop_sequences(req: &Value) -> Vec<String> {
    let raw = req.get("stop").or_else(|| req.get("stop_sequences"));
    let mut out = Vec::new();
    match raw {
        Some(Value::String(s)) if !s.is_empty() => {
            out.push(s.clone());
        }
        Some(Value::Array(arr)) => {
            for v in arr.iter().take(8) {
                if let Some(s) = v.as_str()
                    && !s.is_empty()
                    && !out.iter().any(|x| x == s)
                {
                    out.push(s.to_owned());
                }
            }
        }
        _ => {}
    }
    out
}

#[inline]
fn floor_utf8_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

#[inline]
fn find_earliest_stop_from(haystack: &str, stops: &[String], from_byte: usize) -> Option<usize> {
    if stops.is_empty() || haystack.is_empty() {
        return None;
    }
    let start = floor_utf8_boundary(haystack, from_byte);
    let tail = &haystack[start..];
    let mut best: Option<usize> = None;
    for st in stops {
        if let Some(rel) = tail.find(st.as_str()) {
            let abs = start + rel;
            best = Some(best.map_or(abs, |b| b.min(abs)));
        }
    }
    best
}

fn truncate_at_earliest_stop(text: &mut String, stops: &[String]) -> bool {
    if let Some(pos) = find_earliest_stop_from(text, stops, 0) {
        text.truncate(pos);
        true
    } else {
        false
    }
}

/// UTF-8 boundary-safe incremental `O(L)` stop-sequence scanner for SSE token streaming.
///
/// Scans only across newly appended bytes (`prev_len - (max_stop_len - 1)`) instead of
/// quadratically rescanning `0..L`, and holds back at most `max_stop_len - 1` trailing bytes
/// aligned backward to a valid UTF-8 character boundary so partial stop prefixes or multi-byte
/// UTF-8 codepoints never leak or panic.
struct StopSequenceScanner {
    stops: Vec<String>,
    max_stop_len: usize,
    accum: String,
    flushed_len: usize,
    stopped: bool,
}

impl StopSequenceScanner {
    fn new(stops: Vec<String>) -> Self {
        let max_stop_len = stops.iter().map(String::len).max().unwrap_or(0);
        Self {
            stops,
            max_stop_len,
            accum: String::new(),
            flushed_len: 0,
            stopped: false,
        }
    }

    fn push(&mut self, delta: &str) -> (String, bool) {
        if self.stopped || delta.is_empty() {
            return (String::new(), self.stopped);
        }
        if self.stops.is_empty() {
            return (delta.to_owned(), false);
        }
        let prev_len = self.accum.len();
        self.accum.push_str(delta);
        let lookback = self.max_stop_len.saturating_sub(1);
        let search_from = prev_len.saturating_sub(lookback).max(self.flushed_len);
        if let Some(hit_pos) = find_earliest_stop_from(&self.accum, &self.stops, search_from) {
            self.stopped = true;
            let emit = if hit_pos > self.flushed_len {
                self.accum[self.flushed_len..hit_pos].to_owned()
            } else {
                String::new()
            };
            self.accum.truncate(hit_pos);
            self.flushed_len = hit_pos;
            return (emit, true);
        }

        let safe_raw = self.accum.len().saturating_sub(lookback);
        let safe_end = floor_utf8_boundary(&self.accum, safe_raw);
        if safe_end > self.flushed_len {
            let emit = self.accum[self.flushed_len..safe_end].to_owned();
            self.flushed_len = safe_end;
            (emit, false)
        } else {
            (String::new(), false)
        }
    }

    fn finish(&mut self) -> String {
        if self.stopped || self.stops.is_empty() || self.flushed_len >= self.accum.len() {
            return String::new();
        }
        let emit = self.accum[self.flushed_len..].to_owned();
        self.flushed_len = self.accum.len();
        emit
    }
}

async fn handle_tokenize(
    stream: &mut RouterStream,
    state: &Arc<RouterState>,
    body: &[u8],
) -> std::io::Result<()> {
    let req: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            return write_http_response(
                stream,
                "400 Bad Request",
                "application/json",
                json!({"error": e.to_string()}).to_string().as_bytes(),
            )
            .await;
        }
    };
    let Some(tok) = state.active_tokenizer.read().unwrap().clone() else {
        return write_http_response(
            stream,
            "503 Service Unavailable",
            "application/json",
            br#"{"error":"no model tokenizer loaded"}"#,
        )
        .await;
    };
    let snap = state.telemetry.read().unwrap().clone();
    let max_model_len = snap.kv_pages_total * 16;
    let add_special = req
        .get("add_special_tokens")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let add_gen = req
        .get("add_generation_prompt")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let return_token_strs = req
        .get("return_token_strs")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let (text_to_encode, use_special) = if let Some(p) = req
        .get("prompt")
        .or_else(|| req.get("text"))
        .and_then(Value::as_str)
    {
        (p.to_owned(), add_special)
    } else if let Some(msgs_arr) = req.get("messages").and_then(Value::as_array) {
        let mut msgs_val = sanitize_messages_for_inference(msgs_arr.clone());
        if req
            .get("inject_skills")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            msgs_val = inject_skills_into_messages(msgs_val);
        }
        let has_grammar = req.get("response_format").is_some()
            || req.get("compact_grammar").and_then(Value::as_bool) == Some(true);
        let formatted = if snap.is_glm5 {
            let opts = extract_glm_options(&req, has_grammar);
            format_glm5_prompt(&msgs_val, &opts, add_gen)
        } else if snap.is_deepseek41 {
            let opts = extract_dsv41_options(&req, has_grammar);
            format_dsv41_prompt(&msgs_val, &opts, add_gen)
        } else if snap.is_qwen4 || is_rich_openai_request(&req) {
            let opts = extract_qwen_options_for_model(&req, has_grammar, snap.is_qwen4);
            if snap.is_qwen4 {
                format_qwen4_prompt(&msgs_val, &opts, add_gen)
            } else {
                format_qwen38_prompt(&msgs_val, &opts, add_gen)
            }
        } else {
            let legacy: Vec<ChatMessage> = msgs_val
                .iter()
                .map(|m| ChatMessage {
                    role: m["role"].as_str().unwrap_or("user").to_owned(),
                    content: render_message_text(m.get("content").unwrap_or(&Value::Null)),
                })
                .collect();
            tok.format_chat_prompt(&legacy, add_gen)
        };
        (formatted, true)
    } else {
        return write_http_response(
            stream,
            "400 Bad Request",
            "application/json",
            br#"{"error":"request must provide 'prompt', 'text', or 'messages'"}"#,
        )
        .await;
    };

    let (tokens, token_strs_opt) = if text_to_encode.len() >= 16 * 1024 {
        let tok_bg = Arc::clone(&tok);
        tokio::task::spawn_blocking(move || {
            let ids = tok_bg.encode(&text_to_encode, use_special);
            let strs = return_token_strs.then(|| {
                ids.iter()
                    .map(|&id| tok_bg.token_str(id).unwrap_or("").to_owned())
                    .collect::<Vec<String>>()
            });
            (ids, strs)
        })
        .await
        .map_err(|e| std::io::Error::other(e.to_string()))?
    } else {
        let ids = tok.encode(&text_to_encode, use_special);
        let strs = return_token_strs.then(|| {
            ids.iter()
                .map(|&id| tok.token_str(id).unwrap_or("").to_owned())
                .collect::<Vec<String>>()
        });
        (ids, strs)
    };

    let mut resp = serde_json::Map::new();
    resp.insert("count".into(), json!(tokens.len()));
    resp.insert("max_model_len".into(), json!(max_model_len));
    resp.insert("tokens".into(), json!(tokens));
    if let Some(strs) = token_strs_opt {
        resp.insert("token_strs".into(), json!(strs));
    }
    write_http_response(
        stream,
        "200 OK",
        "application/json",
        Value::Object(resp).to_string().as_bytes(),
    )
    .await
}

async fn handle_detokenize(
    stream: &mut RouterStream,
    state: &Arc<RouterState>,
    body: &[u8],
) -> std::io::Result<()> {
    let req: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            return write_http_response(
                stream,
                "400 Bad Request",
                "application/json",
                json!({"error": e.to_string()}).to_string().as_bytes(),
            )
            .await;
        }
    };
    let Some(tok) = state.active_tokenizer.read().unwrap().clone() else {
        return write_http_response(
            stream,
            "503 Service Unavailable",
            "application/json",
            br#"{"error":"no model tokenizer loaded"}"#,
        )
        .await;
    };
    let Some(arr) = req.get("tokens").and_then(Value::as_array) else {
        return write_http_response(
            stream,
            "400 Bad Request",
            "application/json",
            br#"{"error":"request must provide integer array 'tokens'"}"#,
        )
        .await;
    };
    let mut ids = Vec::with_capacity(arr.len());
    for v in arr {
        let Some(n) = v.as_u64().and_then(|u| u32::try_from(u).ok()) else {
            return write_http_response(
                stream,
                "400 Bad Request",
                "application/json",
                br#"{"error":"all entries in 'tokens' must be valid u32 token IDs"}"#,
            )
            .await;
        };
        ids.push(n);
    }
    let skip_special = req
        .get("skip_special_tokens")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let prompt = tok.decode(&ids, skip_special);
    write_http_response(
        stream,
        "200 OK",
        "application/json",
        json!({"prompt": prompt}).to_string().as_bytes(),
    )
    .await
}

async fn forward_http_post(base_endpoint: &str, suffix: &str, body: &[u8]) -> Result<Vec<u8>, String> {
    let url = format!("{}{}", base_endpoint.trim_end_matches('/'), suffix);
    let rest = url
        .strip_prefix("http://")
        .ok_or_else(|| "only http:// endpoints supported directly".to_owned())?;
    let (host_port, req_path) = rest.split_once('/').unwrap_or((rest, ""));
    let mut conn = TcpStream::connect(host_port)
        .await
        .map_err(|e| format!("connect {host_port}: {e}"))?;
    let req = format!(
        "POST /{req_path} HTTP/1.1\r\nHost: {host_port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    conn.write_all(req.as_bytes()).await.map_err(|e| e.to_string())?;
    conn.write_all(body).await.map_err(|e| e.to_string())?;
    conn.flush().await.map_err(|e| e.to_string())?;
    let mut resp = Vec::new();
    conn.read_to_end(&mut resp).await.map_err(|e| e.to_string())?;
    if let Some(pos) = resp.windows(4).position(|w| w == b"\r\n\r\n") {
        Ok(resp[pos + 4..].to_vec())
    } else {
        Ok(resp)
    }
}

fn is_generic_model_alias(name: &str) -> bool {
    let base = name.split_once('+').map_or(name, |(b, _)| b).trim();
    base.is_empty()
        || matches!(
            base,
            "default" | "architect" | "worker" | "scout" | "leader" | "analyst" | "reviewer"
        )
}

async fn ensure_local_model_loaded(
    state: &RouterState,
    requested: Option<&str>,
) -> Result<TelemetrySnapshot, String> {
    let cur_snap = state.telemetry.read().unwrap().clone();
    let Some(raw_req) = requested else {
        return Ok(cur_snap);
    };
    if is_generic_model_alias(raw_req) {
        return Ok(cur_snap);
    }
    let base_req = raw_req.split_once('+').map_or(raw_req, |(b, _)| b).trim();
    if base_req == cur_snap.loaded_model && cur_snap.swapping_to.is_none() {
        return Ok(cur_snap);
    }
    let Some(target_cfg) = state.config.find_local_model(raw_req).cloned() else {
        if state.config.models.is_empty() || base_req == state.config.gateway.default_model {
            return Ok(cur_snap);
        }
        let avail: Vec<&str> = state.config.models.iter().map(|m| m.id.as_str()).collect();
        return Err(format!(
            "unknown local model '{base_req}'; registered models: {}",
            avail.join(", ")
        ));
    };
    if target_cfg.id == cur_snap.loaded_model && cur_snap.swapping_to.is_none() {
        return Ok(cur_snap);
    }

    let _guard = state.swap_lock.lock().await;
    let snap_locked = state.telemetry.read().unwrap().clone();
    if target_cfg.id == snap_locked.loaded_model && snap_locked.swapping_to.is_none() {
        return Ok(snap_locked);
    }
    let engine_cfg = build_engine_config_for_model(&state.base_engine_cfg, &target_cfg);
    let (reply_tx, reply_rx) = oneshot::channel();
    state
        .cmd_tx
        .send(EngineCmd::SwapModel {
            model_id: target_cfg.id.clone(),
            engine_cfg,
            reply: reply_tx,
        })
        .map_err(|_| "engine worker stopped".to_owned())?;
    let _loaded = reply_rx
        .await
        .map_err(|_| "engine worker dropped model swap".to_owned())??;
    Ok(state.telemetry.read().unwrap().clone())
}

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn unix_ms_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn is_ui_stop_banner_line(s: &str) -> bool {
    let t = s.trim();
    t == "*Generation stopped.*"
        || t == "*Generation stopped. Click **Resume** to continue from the completed tool steps.*"
        || (t.starts_with("*Reached the tool round limit (") && t.ends_with('*'))
}

fn is_ui_error_banner_line(s: &str) -> bool {
    let t = s.trim();
    if t.contains('\n') {
        return false;
    }
    if let Some(rest) = t.strip_prefix("**Error:**") {
        let msg = rest.trim();
        return !msg.is_empty() && msg.len() <= 320;
    }
    t.starts_with("[airig error:") && t.ends_with(']')
}

/// Strips unexecuted trailing DSML / XML tool-call markup (such as hybrid
/// `<bash>\n<parameter name="command">...</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>`)
/// so malformed or truncated tool blocks never pollute visible `assistant.content` or poison
/// subsequent prompt prefixes.
pub fn strip_leaked_tool_call_markup(raw: &str) -> (String, bool) {
    const LEAKED_CLOSERS: &[&str] = &[
        "</｜DSML｜ calls>",
        "</｜DSML｜calls>",
        "</｜DSML｜ function_calls>",
        "</｜DSML｜function_calls>",
        "</｜DSML｜ invoke>",
        "</｜DSML｜invoke>",
        "</｜DSML｜ parameter>",
        "</｜DSML｜parameter>",
        "</function_calls>",
        "</tool_call>",
    ];
    let trimmed_end = raw.trim_end();
    if trimmed_end.is_empty() {
        return (raw.to_owned(), false);
    }
    if raw.matches("```").count() % 2 != 0 {
        return (raw.to_owned(), false);
    }
    let search_start = raw
        .rfind("```")
        .map(|p| p + 3)
        .unwrap_or(0)
        .min(trimmed_end.len());
    let unfenced = &trimmed_end[search_start..];
    if !LEAKED_CLOSERS.iter().any(|c| unfenced.ends_with(c)) {
        return (raw.to_owned(), false);
    }

    let mut earliest_cut: Option<usize> = None;
    for opener in [
        "<｜DSML｜",
        "<function_calls>",
        "<tool_call>",
        "<invoke ",
        "<invoke\t",
        "<function=",
    ] {
        if let Some(rel) = unfenced.find(opener) {
            let abs = search_start + rel;
            if earliest_cut.is_none_or(|c| abs < c) {
                earliest_cut = Some(abs);
            }
        }
    }

    let mut off = 0usize;
    while let Some(rel_lt) = unfenced[off..].find('<') {
        let lt = off + rel_lt;
        let tail = &unfenced[lt..];
        let bytes = tail.as_bytes();
        if bytes.len() >= 3 && (bytes[1].is_ascii_alphabetic() || bytes[1] == b'_') {
            let mut end = 2usize;
            while end < bytes.len()
                && end <= 65
                && (bytes[end].is_ascii_alphanumeric()
                    || matches!(bytes[end], b'_' | b'-' | b'.' | b':'))
            {
                end += 1;
            }
            if end <= 65 && bytes.get(end) == Some(&b'>') {
                let after_ws =
                    tail[end + 1..].trim_start_matches(|c: char| c.is_ascii_whitespace());
                if after_ws.starts_with("<parameter")
                    || after_ws.starts_with("<｜DSML｜")
                    || after_ws.starts_with("</｜DSML｜")
                {
                    let abs = search_start + lt;
                    if earliest_cut.is_none_or(|c| abs < c) {
                        earliest_cut = Some(abs);
                    }
                    break;
                }
            }
        }
        off = lt + 1;
    }

    if let Some(cut) = earliest_cut {
        (trimmed_end[..cut].trim_end().to_owned(), true)
    } else {
        (raw.to_owned(), false)
    }
}

/// Strip UI-injected error/stop banners (`**Error:** Failed to fetch`, `*Generation stopped.*`,
/// `[airig error: ...]`) and unexecuted leaked DSML/XML tool blocks from an `assistant` message's
/// text so transient client/network errors or malformed tool tags never poison future prompts.
pub fn strip_ui_error_or_stop_placeholder(raw: &str) -> (String, bool) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return (String::new(), false);
    }
    if is_ui_stop_banner_line(trimmed) || is_ui_error_banner_line(trimmed) {
        return (String::new(), true);
    }
    let (mut cur, mut changed) = strip_leaked_tool_call_markup(raw);
    if cur.trim().is_empty() && changed {
        return (String::new(), true);
    }
    loop {
        let t = cur.trim_end();
        if let Some(pos) = t.rfind("\n\n") {
            let tail = t[pos + 2..].trim();
            if is_ui_stop_banner_line(tail) || is_ui_error_banner_line(tail) {
                cur.truncate(pos);
                changed = true;
                continue;
            }
        }
        break;
    }
    let (cur2, changed2) = strip_leaked_tool_call_markup(&cur);
    if changed2 {
        cur = cur2;
        changed = true;
    }
    if changed {
        (cur.trim_end().to_owned(), true)
    } else {
        (raw.to_owned(), false)
    }
}

fn strip_persisted_turn_notice(raw: &str) -> Option<String> {
    const NOTICE_PREFIXES: &[&str] = &[
        "[AI-RIG NOTICE: Reached automatic tool round checkpoint",
        "[AI-RIG NOTICE: Repeated unrecoverable tool loop paused",
        "[AI-RIG AGENT GUARD:",
    ];
    let mut earliest: Option<usize> = None;
    for pat in NOTICE_PREFIXES {
        if let Some(pos) = raw.find(pat) {
            earliest = Some(earliest.map_or(pos, |cur| cur.min(pos)));
        }
    }
    earliest.map(|pos| raw[..pos].trim_end().to_owned())
}

fn strip_checkpoint_no_tools_footer(raw: &str) -> (String, bool) {
    let mut lines: Vec<&str> = raw.lines().collect();
    let mut changed = false;
    loop {
        while lines.last().is_some_and(|l| l.trim().is_empty()) {
            lines.pop();
        }
        let Some(&last) = lines.last() else {
            break;
        };
        let lc = last.trim().to_ascii_lowercase();
        if lc.contains("no tool calls were made on this checkpoint step")
            || lc.contains("no tools were invoked on this checkpoint step")
        {
            lines.pop();
            changed = true;
        } else {
            break;
        }
    }
    if changed {
        (lines.join("\n").trim_end().to_owned(), true)
    } else {
        (raw.to_owned(), false)
    }
}

/// Computes a spec-compliant OpenAI `/v1/chat/completions` `finish_reason`.
/// Never reports `"length"` when `generated_tokens < max_tokens` (e.g. after a mid-turn content-loop
/// breaker or premature EOS), because `"length"` signals context-window / `max_tokens` exhaustion
/// and causes OpenAI coding clients (Pi, OpenCode) to trigger destructive emergency compaction.
pub fn resolve_chat_finish_reason(
    tool_calls_emitted: usize,
    stopped_by_stop_seq: bool,
    stopped_by_eos: bool,
    generated_tokens: usize,
    max_tokens: usize,
) -> &'static str {
    if tool_calls_emitted > 0 {
        "tool_calls"
    } else if stopped_by_stop_seq {
        "stop"
    } else if !stopped_by_eos && max_tokens > 0 && generated_tokens >= max_tokens {
        "length"
    } else {
        "stop"
    }
}

pub fn build_chat_sampling_params(
    req: &Value,
    max_tokens: usize,
    is_qwen4: bool,
    _is_deepseek41: bool,
    _has_req_tools: bool,
    has_grammar: bool,
    antiloop_streak: u32,
) -> SamplingParams {
    let raw_temp = req
        .get("temperature")
        .and_then(Value::as_f64)
        .unwrap_or(0.0) as f32;
    let qwen4_antiloop_floor = is_qwen4 && !has_grammar && raw_temp > 0.0;
    let default_min_p = if qwen4_antiloop_floor { 0.05 } else { 0.0 };
    let default_presence = if qwen4_antiloop_floor { 0.60 } else { 0.0 };
    let default_rep = if qwen4_antiloop_floor { 1.05 } else { 1.0 };

    let min_p = req
        .get("min_p")
        .or_else(|| req.pointer("/extra_body/min_p"))
        .and_then(Value::as_f64)
        .unwrap_or(default_min_p)
        .clamp(0.0, 1.0) as f32;
    let presence_penalty = req
        .get("presence_penalty")
        .or_else(|| req.pointer("/extra_body/presence_penalty"))
        .and_then(Value::as_f64)
        .unwrap_or(default_presence)
        .clamp(-2.0, 2.0) as f32;
    let frequency_penalty = req
        .get("frequency_penalty")
        .or_else(|| req.pointer("/extra_body/frequency_penalty"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
        .clamp(-2.0, 2.0) as f32;
    let repetition_penalty = req
        .get("repetition_penalty")
        .or_else(|| req.pointer("/extra_body/repetition_penalty"))
        .and_then(Value::as_f64)
        .unwrap_or(default_rep)
        .clamp(0.5, 2.0) as f32;

    let mut sampling = SamplingParams {
        max_tokens,
        temperature: raw_temp,
        top_k: req
            .get("top_k")
            .or_else(|| req.pointer("/extra_body/top_k"))
            .and_then(Value::as_u64)
            .unwrap_or(20) as usize,
        top_p: req
            .get("top_p")
            .or_else(|| req.pointer("/extra_body/top_p"))
            .and_then(Value::as_f64)
            .unwrap_or(0.95) as f32,
        min_p,
        presence_penalty,
        frequency_penalty,
        repetition_penalty,
        penalty_tokens: Vec::new(),
    };
    if !has_grammar && antiloop_streak > 0 {
        apply_repeat_streak_escalation(&mut sampling, antiloop_streak);
    }
    sampling
}

fn is_loop_guard_blocked_tool_msg(msg: &Value) -> bool {
    msg.get("role").and_then(Value::as_str) == Some("tool")
        && msg
            .get("content")
            .and_then(Value::as_str)
            .is_some_and(|c| {
                c.contains("[AI-RIG LOOP GUARD") || c.contains("[AI-RIG CIRCUIT BREAKER]")
            })
}

fn is_failed_edit_or_blocked_tool_msg(msg: &Value) -> bool {
    is_loop_guard_blocked_tool_msg(msg)
        || (msg.get("role").and_then(Value::as_str) == Some("tool")
            && msg
                .get("content")
                .and_then(Value::as_str)
                .is_some_and(|c| {
                    c.contains("exact 'oldText' was not found")
                        || c.contains("Could not find the exact text")
                        || c.starts_with("Edit failed:")
                }))
}

fn extract_assistant_reasoning_str(msg: &Value) -> Option<&str> {
    for r_key in ["reasoning_content", "reasoning", "reasoning_text", "thinking"] {
        if let Some(s) = msg.get(r_key).and_then(Value::as_str)
            && !s.trim().is_empty()
        {
            return Some(s);
        }
    }
    None
}

/// Causally strips cross-turn duplicate `reasoning_content` across assistant messages using an
/// 8-turn rolling digit-invariant signature window. The first occurrence is never modified,
/// preserving 100% KV prefix cache invariance while preventing 2-copy `<think>` induction loops.
/// Causally condenses cross-turn duplicate `reasoning_content` across assistant messages using an
/// 8-turn rolling digit-invariant signature window. The first occurrence is never modified
/// (preserving 100% KV prefix cache invariance), while duplicate copies are condensed to 1 short
/// sentence instead of empty `""` so DeepSeek never sees `<think></think>` 0-token examples.
fn deduplicate_cross_turn_reasoning(messages: &mut [Value]) {
    let mut recent: VecDeque<Vec<u64>> = VecDeque::with_capacity(8);
    for msg in messages.iter_mut() {
        if msg.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        let raw_opt = extract_assistant_reasoning_str(msg).map(str::to_owned);
        let sigs = raw_opt
            .as_deref()
            .map(crate::qwen_chat::normalized_reasoning_signatures)
            .unwrap_or_default();
        if sigs.is_empty() {
            continue;
        }
        let is_dup = recent
            .iter()
            .any(|prev| sigs.iter().any(|s| prev.contains(s)));
        if is_dup {
            let condensed =
                crate::qwen_chat::condense_duplicate_reasoning(raw_opt.as_deref().unwrap_or(""));
            strip_assistant_reasoning_fields(msg);
            if let Some(obj) = msg.as_object_mut() {
                obj.insert("reasoning_content".into(), Value::String(condensed));
            }
        } else {
            if recent.len() >= 8 {
                recent.pop_front();
            }
            recent.push_back(sigs);
        }
    }
}

fn strip_assistant_reasoning_fields(msg: &mut Value) {
    if let Some(obj) = msg.as_object_mut() {
        obj.remove("reasoning_content");
        obj.remove("reasoning");
        obj.remove("reasoning_text");
        obj.remove("thinking");
    }
}

/// Sanitize historical OpenAI-format chat messages before prompt formatting so UI-level
/// disconnect/abort placeholders, ephemeral checkpoint synthesis notices, and degenerated `<think>`
/// repetition tails never enter the LLM context as model instructions or completions.
pub fn sanitize_messages_for_inference(messages: Vec<Value>) -> Vec<Value> {
    sanitize_messages_for_inference_with_antiloop(messages, 0)
}

/// Extended inference message sanitizer that, when `antiloop_streak >= 2` (escalated duplicate
/// tool-loop recovery paired with `reset_session`), also strips stale historical
/// `reasoning_content` attractors and collapses earlier blocked `[AI-RIG LOOP GUARD]` retry groups
/// so the clean Radix-KV re-prefill cannot re-lock onto poisoned `<think>` copies.
pub fn sanitize_messages_for_inference_with_antiloop(
    messages: Vec<Value>,
    antiloop_streak: u32,
) -> Vec<Value> {
    let n = messages.len();
    let mut out: Vec<Value> = Vec::with_capacity(n);
    for idx in 0..n {
        let mut msg = messages[idx].clone();
        let role = msg
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        if role == "tool" {
            if let Some(cleaned_tool) = msg
                .get("content")
                .and_then(Value::as_str)
                .and_then(strip_persisted_turn_notice)
                && let Some(obj) = msg.as_object_mut()
            {
                obj.insert("content".into(), Value::String(cleaned_tool));
            }
            out.push(msg);
            continue;
        }
        if role != "assistant" {
            out.push(msg);
            continue;
        }
        for r_key in ["reasoning_content", "reasoning", "reasoning_text", "thinking"] {
            if let Some(raw_r) = msg.get(r_key).and_then(Value::as_str) {
                let (clean_r, changed_r) = sanitize_reasoning_text(raw_r);
                if changed_r && let Some(obj) = msg.as_object_mut() {
                    obj.insert(r_key.into(), Value::String(clean_r));
                }
            }
        }
        let has_tool_calls = msg
            .get("tool_calls")
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty());
        let explicit_err = msg
            .get("error")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty());
        let (step1_content, had_ui_artifact) = match msg.get("content").and_then(Value::as_str) {
            Some(s) => strip_ui_error_or_stop_placeholder(s),
            None => (String::new(), false),
        };
        let (cleaned_content, had_ckpt_footer) = strip_checkpoint_no_tools_footer(&step1_content);
        if had_ui_artifact || had_ckpt_footer {
            if let Some(obj) = msg.as_object_mut() {
                obj.insert("content".into(), Value::String(cleaned_content.clone()));
            }
        }
        let prev_is_tool = out
            .last()
            .and_then(|m| m.get("role"))
            .and_then(Value::as_str)
            == Some("tool");
        let is_incomplete = msg
            .get("incomplete")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let is_empty_post_tool =
            cleaned_content.trim().is_empty() && !has_tool_calls && prev_is_tool;
        if ((had_ui_artifact || explicit_err || is_incomplete)
            && cleaned_content.is_empty()
            && !has_tool_calls)
            || is_empty_post_tool
        {
            let next_role = messages
                .get(idx + 1)
                .and_then(|m| m.get("role"))
                .and_then(Value::as_str);
            if prev_is_tool && next_role == Some("user") {
                // Keep valid `tool -> assistant -> user` alternation while stripping orphaned
                // reasoning and `**Error:** ...` text so the model uses the completed tool results.
                out.push(json!({
                    "role": "assistant",
                    "content": "[Previous turn disconnected before final summary; all tool outputs above completed.]"
                }));
            }
            // Otherwise drop the empty aborted/errored assistant stub completely.
            continue;
        }
        out.push(msg);
    }

    deduplicate_cross_turn_reasoning(&mut out);

    if antiloop_streak < 2 {
        return out;
    }

    // Escalated loop-recovery purge (`antiloop_streak >= 2`), strictly bounded to the trailing
    // `<= 10` messages (`tail_start`) so deep 100K-150K KV prefixes stay 100% cache-hit across
    // both the recovery turn and subsequent turns when `antiloop_streak` decays back to `< 2`:
    // 1. Drop earlier blocked `[AI-RIG LOOP GUARD]` / `[AI-RIG CIRCUIT BREAKER]` assistant+tool
    //    groups inside the tail window (keeping only a trailing blocked group at the very end of
    //    `out`, with its poisoned `reasoning_content` removed, so the model sees what was blocked).
    // 2. Strip historical `reasoning_content` inside the tail window except the single most recent
    //    non-blocked assistant turn so MLA attention cannot copy stale `<think>` loops.
    let mut tail_start = out.len().saturating_sub(10);
    while tail_start > 0 && out[tail_start].get("role").and_then(Value::as_str) == Some("tool") {
        tail_start -= 1;
    }
    let mut collapsed: Vec<Value> = Vec::with_capacity(out.len());
    collapsed.extend_from_slice(&out[..tail_start]);
    let mut i = tail_start;
    while i < out.len() {
        let is_asst_tc = out[i].get("role").and_then(Value::as_str) == Some("assistant")
            && out[i]
                .get("tool_calls")
                .and_then(Value::as_array)
                .is_some_and(|a| !a.is_empty());
        if is_asst_tc {
            let mut j = i + 1;
            while j < out.len() && out[j].get("role").and_then(Value::as_str) == Some("tool") {
                j += 1;
            }
            let has_tools_after = j > i + 1;
            let all_blocked = has_tools_after
                && out[i + 1..j].iter().all(is_loop_guard_blocked_tool_msg);
            if all_blocked {
                let is_trailing_group = j == out.len();
                if is_trailing_group {
                    let mut clean_asst = out[i].clone();
                    strip_assistant_reasoning_fields(&mut clean_asst);
                    collapsed.push(clean_asst);
                    collapsed.extend_from_slice(&out[i + 1..j]);
                }
                i = j;
                continue;
            }
        }
        collapsed.push(out[i].clone());
        i += 1;
    }

    let last_clean_asst_idx = collapsed
        .iter()
        .enumerate()
        .skip(tail_start)
        .rev()
        .find_map(|(idx, m)| {
            if m.get("role").and_then(Value::as_str) != Some("assistant") {
                return None;
            }
            let next_blocked = collapsed
                .get(idx + 1)
                .is_some_and(is_failed_edit_or_blocked_tool_msg);
            (!next_blocked).then_some(idx)
        });
    for (idx, m) in collapsed.iter_mut().enumerate().skip(tail_start) {
        if m.get("role").and_then(Value::as_str) == Some("assistant")
            && Some(idx) != last_clean_asst_idx
        {
            strip_assistant_reasoning_fields(m);
        }
    }
    collapsed
}

fn canonicalize_heredoc_header_line(collapsed: &str) -> Option<(String, String)> {
    let bytes = collapsed.as_bytes();
    let mut quote: Option<u8> = None;
    let mut i = 0usize;
    while i + 1 < bytes.len() {
        let b = bytes[i];
        match quote {
            Some(b'\'') => {
                if b == b'\'' {
                    quote = None;
                }
                i += 1;
                continue;
            }
            Some(b'"') => {
                if b == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if b == b'"' {
                    quote = None;
                }
                i += 1;
                continue;
            }
            _ => {}
        }
        if b == b'\\' && i + 1 < bytes.len() {
            i += 2;
            continue;
        }
        if b == b'\'' || b == b'"' {
            quote = Some(b);
            i += 1;
            continue;
        }
        if b == b'<' && bytes[i + 1] == b'<' && bytes.get(i + 2) != Some(&b'<') {
            let prefix = &collapsed[..i];
            let mut j = i + 2;
            if bytes.get(j) == Some(&b'-') {
                j += 1;
            }
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            let delim_quote = match bytes.get(j) {
                Some(&q @ (b'\'' | b'"')) => {
                    j += 1;
                    Some(q)
                }
                _ => None,
            };
            let d_start = j;
            if j < bytes.len() && (bytes[j].is_ascii_alphabetic() || bytes[j] == b'_') {
                j += 1;
                while j < bytes.len()
                    && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_')
                {
                    j += 1;
                }
                let delim = collapsed[d_start..j].to_owned();
                if let Some(q) = delim_quote {
                    if bytes.get(j) != Some(&q) {
                        i += 1;
                        continue;
                    }
                    j += 1;
                }
                let rest = &collapsed[j..];
                return Some((format!("{prefix}<<'__AIRIG_EOF__'{rest}"), delim));
            }
        }
        i += 1;
    }
    None
}

/// Strips decorative `echo "===="` / `echo "---"` separator lines, `#` comments, redundant
/// whitespace, and arbitrary heredoc delimiter renames (`<<'END11'` -> `<<'END12'`) from a `bash`
/// command so minor formatting tweaks around an identical command share one loop-guard signature.
pub fn normalize_bash_core_command(command: &str) -> String {
    let mut active_heredoc: Option<String> = None;
    let mut kept: Vec<String> = Vec::new();
    for raw_line in command.lines() {
        let trimmed = raw_line.trim();
        if let Some(ref delim) = active_heredoc {
            if trimmed == delim {
                kept.push("__AIRIG_EOF__".to_owned());
                active_heredoc = None;
            } else {
                kept.push(trimmed.to_owned());
            }
            continue;
        }
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut collapsed = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");
        if let Some((canon_hdr, delim)) = canonicalize_heredoc_header_line(&collapsed) {
            collapsed = canon_hdr;
            active_heredoc = Some(delim);
        }
        let is_banner_echo = collapsed.eq_ignore_ascii_case("echo")
            || collapsed
                .strip_prefix("echo ")
                .map(str::trim)
                .is_some_and(|rest| {
                    let unq = rest.trim_matches(|c| c == '"' || c == '\'').trim();
                    unq.is_empty()
                        || (unq.len() >= 3
                            && unq.bytes().all(|b| matches!(b, b'=' | b'-' | b' ')))
                });
        if is_banner_echo {
            continue;
        }
        kept.push(collapsed);
    }
    if kept.is_empty() {
        command.split_whitespace().collect::<Vec<_>>().join(" ")
    } else {
        kept.join(" ; ")
    }
}

fn is_ephemeral_tmp_path(path: &str) -> bool {
    let p = path.trim();
    p.is_empty()
        || p == "/dev/null"
        || p.starts_with("/tmp/")
        || p.starts_with("/var/tmp/")
        || p.starts_with("/dev/shm/")
}

/// Extracts the primary target file path mutated by `write`, `edit`, or file-writing `bash`
/// commands (redirections `> path`, `>> path`, `tee path`, `sed -i ... path`) so repeated
/// single-file overwrites cannot endlessly reset the turn-level loop guard.
pub fn extract_mutation_target_path(tool_name: &str, args: &Value) -> Option<String> {
    let clean = tool_name.strip_prefix("tools.").unwrap_or(tool_name);
    match clean {
        "write" | "edit" => args
            .get("path")
            .or_else(|| args.get("file_path"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned),
        "bash" => {
            let cmd = args.get("command").and_then(Value::as_str)?;
            if is_readonly_bash_command(cmd) {
                return None;
            }
            let mut active_heredoc: Option<String> = None;
            for raw_line in cmd.lines() {
                let trimmed = raw_line.trim();
                if let Some(ref delim) = active_heredoc {
                    if trimmed == delim {
                        active_heredoc = None;
                    }
                    continue;
                }
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                if let Some((_, delim)) = canonicalize_heredoc_header_line(trimmed) {
                    active_heredoc = Some(delim);
                }
                let bytes = trimmed.as_bytes();
                let mut quote: Option<u8> = None;
                let mut i = 0usize;
                while i < bytes.len() {
                    let b = bytes[i];
                    match quote {
                        Some(b'\'') => {
                            if b == b'\'' {
                                quote = None;
                            }
                            i += 1;
                            continue;
                        }
                        Some(b'"') => {
                            if b == b'\\' && i + 1 < bytes.len() {
                                i += 2;
                                continue;
                            }
                            if b == b'"' {
                                quote = None;
                            }
                            i += 1;
                            continue;
                        }
                        _ => {}
                    }
                    if b == b'\\' && i + 1 < bytes.len() {
                        i += 2;
                        continue;
                    }
                    if b == b'\'' || b == b'"' {
                        quote = Some(b);
                        i += 1;
                        continue;
                    }
                    if b == b'<' && bytes.get(i + 1) == Some(&b'<') {
                        i += 2;
                        continue;
                    }
                    if b == b'>' {
                        i += 1;
                        if bytes.get(i) == Some(&b'>') {
                            i += 1;
                        }
                        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                            i += 1;
                        }
                        if bytes.get(i) == Some(&b'&') || bytes.get(i) == Some(&b'(') {
                            i += 1;
                            continue;
                        }
                        let mut target = String::new();
                        let mut tq: Option<u8> = None;
                        while i < bytes.len() {
                            let c = bytes[i];
                            if let Some(q) = tq {
                                if c == q {
                                    tq = None;
                                } else {
                                    target.push(c as char);
                                }
                                i += 1;
                                continue;
                            }
                            if c == b'\'' || c == b'"' {
                                tq = Some(c);
                                i += 1;
                                continue;
                            }
                            if c.is_ascii_whitespace()
                                || matches!(c, b';' | b'|' | b'&' | b'<' | b'>' | b'(' | b')')
                            {
                                break;
                            }
                            target.push(c as char);
                            i += 1;
                        }
                        if !target.is_empty()
                            && target != "/dev/null"
                            && !target.starts_with('&')
                        {
                            return Some(target);
                        }
                        continue;
                    }
                    i += 1;
                }
                let toks: Vec<&str> = trimmed.split_whitespace().collect();
                for (ti, &t) in toks.iter().enumerate() {
                    let verb = t.rsplit('/').next().unwrap_or(t);
                    if verb == "tee" {
                        for &arg in &toks[ti + 1..] {
                            if matches!(arg, ";" | "|" | "||" | "&&") || arg.starts_with('<') {
                                break;
                            }
                            let clean_arg = arg.trim_matches(|c| c == '\'' || c == '"');
                            if !clean_arg.starts_with('-')
                                && !clean_arg.is_empty()
                                && clean_arg != "/dev/null"
                            {
                                return Some(clean_arg.to_owned());
                            }
                        }
                    }
                }
            }
            None
        }
        _ => None,
    }
}

/// Classifies whether a `bash` command is strictly read-only inspection (e.g. `cd`, `grep`, `rg`,
/// `sed -n`, `cat`, `head`, `tail`, `ls`, `find` without `-delete`/`-exec`, `git log|show|diff|status`)
/// with no file-writing redirections, in-place edits, command substitutions, or build/script runners.
pub fn is_readonly_bash_command(cmd: &str) -> bool {
    let trimmed = cmd.trim();
    if trimmed.is_empty() {
        return false;
    }

    let bytes = trimmed.as_bytes();
    let mut quote: Option<u8> = None;
    let mut segments: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        match quote {
            Some(b'\'') => {
                cur.push(b as char);
                if b == b'\'' {
                    quote = None;
                }
                i += 1;
                continue;
            }
            Some(b'"') => {
                if b == b'\\' && i + 1 < bytes.len() {
                    cur.push('\\');
                    cur.push(bytes[i + 1] as char);
                    i += 2;
                    continue;
                }
                if b == b'`' || (b == b'$' && bytes.get(i + 1) == Some(&b'(')) {
                    return false;
                }
                cur.push(b as char);
                if b == b'"' {
                    quote = None;
                }
                i += 1;
                continue;
            }
            _ => {}
        }

        if b == b'\\' && i + 1 < bytes.len() {
            cur.push('\\');
            cur.push(bytes[i + 1] as char);
            i += 2;
            continue;
        }
        if b == b'\'' || b == b'"' {
            quote = Some(b);
            cur.push(b as char);
            i += 1;
            continue;
        }
        // Reject unquoted command/process substitutions and heredocs.
        if b == b'`'
            || (b == b'$' && bytes.get(i + 1) == Some(&b'('))
            || (b == b'<' && matches!(bytes.get(i + 1), Some(b'<' | b'(')))
        {
            return false;
        }
        // Segment delimiters: `;`, `\n`, `&&`, `||`, `|`.
        if b == b';' || b == b'\n' {
            segments.push(std::mem::take(&mut cur));
            i += 1;
            continue;
        }
        if (b == b'&' && bytes.get(i + 1) == Some(&b'&'))
            || (b == b'|' && bytes.get(i + 1) == Some(&b'|'))
        {
            segments.push(std::mem::take(&mut cur));
            i += 2;
            continue;
        }
        if b == b'|' {
            segments.push(std::mem::take(&mut cur));
            i += 1;
            continue;
        }
        // Allow `&>/dev/null`; reject background `&` job spawning.
        if b == b'&' {
            let after_amp = &trimmed[i + 1..];
            if let Some(after_gt) = after_amp.strip_prefix('>') {
                let target = after_gt.trim_start();
                if let Some(rest) = target.strip_prefix("/dev/null")
                    && rest.bytes().next().is_none_or(|c| {
                        c.is_ascii_whitespace() || matches!(c, b';' | b'|' | b'&')
                    })
                {
                    i = trimmed.len() - rest.len();
                    continue;
                }
            }
            return false;
        }
        // Inspect output redirections `>`: allow ONLY `2>&1`, `1>&2`, `>&2`, `[1|2]>/dev/null`.
        if b == b'>' {
            if bytes.get(i + 1) == Some(&b'>') || bytes.get(i + 1) == Some(&b'(') {
                return false;
            }
            if cur.ends_with('1') || cur.ends_with('2') {
                let prev_idx = cur.len() - 1;
                if prev_idx == 0 || cur.as_bytes()[prev_idx - 1].is_ascii_whitespace() {
                    cur.pop();
                }
            }
            let after_gt = &trimmed[i + 1..];
            if let Some(rest) = after_gt
                .strip_prefix("&1")
                .or_else(|| after_gt.strip_prefix("&2"))
                && rest
                    .bytes()
                    .next()
                    .is_none_or(|c| c.is_ascii_whitespace() || matches!(c, b';' | b'|' | b'&'))
            {
                i = trimmed.len() - rest.len();
                continue;
            }
            let target = after_gt.trim_start();
            if let Some(rest) = target.strip_prefix("/dev/null")
                && rest
                    .bytes()
                    .next()
                    .is_none_or(|c| c.is_ascii_whitespace() || matches!(c, b';' | b'|' | b'&'))
            {
                i = trimmed.len() - rest.len();
                continue;
            }
            return false;
        }

        cur.push(b as char);
        i += 1;
    }
    if quote.is_some() {
        return false;
    }
    segments.push(cur);

    let tokenize_segment = |seg: &str| -> Vec<String> {
        let sb = seg.as_bytes();
        let mut out_toks = Vec::new();
        let mut tok = String::new();
        let mut in_tok = false;
        let mut q: Option<u8> = None;
        let mut j = 0usize;
        while j < sb.len() {
            let c = sb[j];
            match q {
                Some(b'\'') => {
                    if c == b'\'' {
                        q = None;
                    } else {
                        tok.push(c as char);
                    }
                    j += 1;
                    continue;
                }
                Some(b'"') => {
                    if c == b'\\' && j + 1 < sb.len() {
                        tok.push(sb[j + 1] as char);
                        j += 2;
                        continue;
                    }
                    if c == b'"' {
                        q = None;
                    } else {
                        tok.push(c as char);
                    }
                    j += 1;
                    continue;
                }
                _ => {}
            }
            if c.is_ascii_whitespace() {
                if in_tok {
                    out_toks.push(std::mem::take(&mut tok));
                    in_tok = false;
                }
                j += 1;
                continue;
            }
            in_tok = true;
            if c == b'\'' || c == b'"' {
                q = Some(c);
                j += 1;
                continue;
            }
            if c == b'\\' && j + 1 < sb.len() {
                tok.push(sb[j + 1] as char);
                j += 2;
                continue;
            }
            tok.push(c as char);
            j += 1;
        }
        if in_tok {
            out_toks.push(tok);
        }
        out_toks
    };

    let mut saw_any_cmd = false;
    for seg in &segments {
        let s = seg.trim();
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        let toks = tokenize_segment(s);
        if toks.is_empty() {
            continue;
        }
        let mut idx = 0usize;
        while idx < toks.len() {
            let t = toks[idx].as_str();
            let is_env_assign = t.find('=').is_some_and(|eq| {
                eq > 0
                    && t.as_bytes()[..eq]
                        .iter()
                        .enumerate()
                        .all(|(k, &ch)| {
                            if k == 0 {
                                ch.is_ascii_alphabetic() || ch == b'_'
                            } else {
                                ch.is_ascii_alphanumeric() || ch == b'_'
                            }
                        })
            });
            if is_env_assign || matches!(t, "time" | "env") {
                idx += 1;
                continue;
            }
            if t == "timeout" {
                idx += 1;
                while idx < toks.len() && toks[idx].starts_with('-') {
                    if matches!(toks[idx].as_str(), "-k" | "-s") {
                        idx = (idx + 2).min(toks.len());
                    } else {
                        idx += 1;
                    }
                }
                if idx < toks.len() {
                    idx += 1; // duration
                }
                continue;
            }
            break;
        }
        if idx >= toks.len() {
            continue;
        }
        saw_any_cmd = true;
        let verb = toks[idx]
            .rsplit('/')
            .next()
            .unwrap_or(toks[idx].as_str());
        let args = &toks[idx + 1..];

        match verb {
            "cd" | "pwd" | "echo" | "printf" | "true" | "false" | "cat" | "head" | "tail"
            | "less" | "more" | "nl" | "od" | "xxd" | "hexdump" | "strings" | "file" | "stat"
            | "wc" | "du" | "df" | "ls" | "tree" | "realpath" | "readlink" | "dirname"
            | "basename" | "which" | "whereis" | "type" | "uname" | "id" | "whoami"
            | "hostname" | "date" | "ps" | "pgrep" | "lsof" | "ss" | "free" | "vmstat"
            | "amd-smi" | "grep" | "egrep" | "fgrep" | "rg" | "awk" | "gawk" | "mawk" | "cut"
            | "tr" | "sort" | "uniq" | "comm" | "diff" | "cmp" | "jq" | "yq" | "column"
            | "fold" | "fmt" | "rev" | "tac" | "nm" | "objdump" | "llvm-objdump" | "readelf"
            | "llvm-readelf" | "size" | "ldd" | "code-intel" => {}
            "sed" => {
                if args.iter().any(|a| {
                    a == "-i"
                        || a.starts_with("-i")
                        || a == "--in-place"
                        || a.starts_with("--in-place=")
                }) {
                    return false;
                }
            }
            "find" => {
                if args.iter().any(|a| {
                    matches!(
                        a.as_str(),
                        "-delete"
                            | "-exec"
                            | "-execdir"
                            | "-ok"
                            | "-okdir"
                            | "-fls"
                            | "-fprint"
                            | "-fprint0"
                            | "-fprintf"
                    )
                }) {
                    return false;
                }
            }
            "git" => {
                let mut g = 0usize;
                let mut sub: Option<&str> = None;
                while g < args.len() {
                    let ga = args[g].as_str();
                    if matches!(ga, "-C" | "-c" | "--git-dir" | "--work-tree") {
                        g += 2;
                        continue;
                    }
                    if ga.starts_with('-') {
                        g += 1;
                        continue;
                    }
                    sub = Some(ga);
                    g += 1;
                    break;
                }
                let rem = if g <= args.len() { &args[g..] } else { &[] };
                match sub {
                    Some(
                        "status" | "log" | "show" | "diff" | "grep" | "rev-parse" | "ls-files"
                        | "ls-tree" | "cat-file" | "describe" | "shortlog" | "blame" | "reflog",
                    ) => {}
                    Some("branch") => {
                        if rem.iter().any(|a| {
                            !a.starts_with('-')
                                || matches!(
                                    a.as_str(),
                                    "-d" | "-D" | "-m" | "-M" | "-c" | "-C" | "--delete" | "--move"
                                )
                        }) {
                            return false;
                        }
                    }
                    Some("remote") => {
                        if !rem.is_empty()
                            && rem != ["-v"]
                            && rem != ["--verbose"]
                            && rem.first().map(String::as_str) != Some("get-url")
                        {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
            _ => return false,
        }
    }
    saw_any_cmd
}

pub fn is_state_mutating_tool_call(tool_name: &str, args: &Value) -> bool {
    let clean = tool_name.strip_prefix("tools.").unwrap_or(tool_name);
    if clean == "bash" {
        let cmd = args.get("command").and_then(Value::as_str).unwrap_or("");
        return !is_readonly_bash_command(cmd);
    }
    matches!(
        clean,
        "edit" | "write" | "subagent" | "codemode" | "update_state"
    ) || clean.starts_with("mcp__")
}

fn canonical_server_tool_sig(name: &str, args: &Value) -> String {
    let clean = name.strip_prefix("tools.").unwrap_or(name);
    if clean == "bash"
        && let Some(cmd) = args.get("command").and_then(Value::as_str)
    {
        return format!("bash:{}", normalize_bash_core_command(cmd));
    }
    let norm = match args {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut sorted = serde_json::Map::new();
            for k in keys {
                sorted.insert(k.clone(), map[k].clone());
            }
            Value::Object(sorted).to_string()
        }
        other => other.to_string(),
    };
    format!("{clean}:{norm}")
}

fn is_adhoc_browser_probe_bash(cmd: &str) -> bool {
    if crate::workspace_tools::is_adhoc_raw_cdp_browser_launch(cmd) {
        return true;
    }
    let lc = cmd.to_ascii_lowercase();
    (lc.contains("/tmp/") && (lc.contains("cdp_probe") || lc.contains("devtoolsactiveport")))
        || (lc.contains("xvfb :") && lc.contains("websocket"))
}

async fn checkpoint_turn_conversation(
    store: &Arc<LocalConversationStore>,
    conv: &mut ConversationRecord,
    asst_index: usize,
    asst_msg: &Value,
) {
    if asst_index < conv.messages.len() {
        conv.messages[asst_index] = asst_msg.clone();
    } else {
        conv.messages.push(asst_msg.clone());
    }
    conv.updated_at = unix_ms_now();
    let snap = conv.clone();
    let st = Arc::clone(store);
    let _ = tokio::task::spawn_blocking(move || st.upsert(snap)).await;
}

struct SingleModelRoundOutput {
    model: String,
    reasoning: String,
    content: String,
    tool_calls: Vec<Value>,
    usage: Value,
    stats: Value,
    stopped_on_tool_call: bool,
    truncated_tool_call: bool,
}

async fn execute_single_agent_model_round<F>(
    state: &Arc<RouterState>,
    req: &Value,
    headers: &HashMap<String, String>,
    turn_cancel: &Arc<AtomicBool>,
    mut on_delta: F,
) -> Result<SingleModelRoundOutput, String>
where
    F: FnMut(&ParsedDelta),
{
    state.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
    let raw_model_opt = req.get("model").and_then(Value::as_str);
    let snap = ensure_local_model_loaded(state, raw_model_opt).await?;
    let is_glm5 = snap.is_glm5;
    let is_qwen4 = snap.is_qwen4;
    let is_deepseek41 = snap.is_deepseek41;
    let model = match raw_model_opt {
        Some(m) if !is_generic_model_alias(m) => m.to_owned(),
        _ => snap.loaded_model.clone(),
    };
    let grammar = build_grammar_from_openai(req)?;

    let raw_msgs_val = req
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let req_cwd_opt = req
        .get("cwd")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let resolved_chat_cwd = state.tool_registry.effective_cwd(req_cwd_opt);
    let has_req_tools = req
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|arr| !arr.is_empty());
    let antiloop_streak = req
        .get("antiloop_streak")
        .or_else(|| req.pointer("/extra_body/antiloop_streak"))
        .and_then(Value::as_u64)
        .unwrap_or(0) as u32;
    let raw_msgs_val = sanitize_messages_for_inference_with_antiloop(raw_msgs_val, antiloop_streak);
    let mut raw_msgs_val = inject_skills_and_guidelines_into_messages(
        raw_msgs_val,
        Some(&resolved_chat_cwd),
        has_req_tools,
    );
    let req_max_for_fit = req
        .get("max_tokens")
        .or_else(|| req.get("max_completion_tokens"))
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .unwrap_or(4096);
    fit_request_messages_to_model_context(
        state,
        &snap,
        req,
        grammar.is_some(),
        &mut raw_msgs_val,
        req_max_for_fit,
        1024,
    );
    let (msgs_val, media_images) =
        ingest_and_encode_request_media(state, &snap, raw_msgs_val, turn_cancel).await?;

    let parser_kind = if is_glm5 {
        StreamParserKind::Glm
    } else if is_deepseek41 {
        StreamParserKind::Dsv41
    } else {
        StreamParserKind::Qwen
    };
    let (prompt, prompt_opens_think, tools_for_parser, rich_mode) = if is_glm5 {
        let opts = extract_glm_options(req, grammar.is_some());
        let opens_think = opts.enable_thinking;
        let tools = opts.tools.clone();
        (
            PromptInput::RichGlm {
                messages: msgs_val,
                opts,
            },
            opens_think,
            tools,
            true,
        )
    } else if is_deepseek41 {
        let opts = extract_dsv41_options(req, grammar.is_some());
        let opens_think = format_dsv41_prompt_opens_think(&msgs_val, &opts);
        let tools = opts.tools.clone();
        (
            PromptInput::RichDsv41 {
                messages: msgs_val,
                opts,
            },
            opens_think,
            tools,
            true,
        )
    } else if is_qwen4 || is_rich_openai_request(req) {
        let opts = extract_qwen_options_for_model(req, grammar.is_some(), is_qwen4);
        let opens_think = opts.enable_thinking;
        let tools = opts.tools.clone();
        (
            PromptInput::RichQwen {
                messages: msgs_val,
                opts,
            },
            opens_think,
            tools,
            true,
        )
    } else {
        let messages: Vec<ChatMessage> = msgs_val
            .iter()
            .map(|m| ChatMessage {
                role: m["role"].as_str().unwrap_or("user").to_owned(),
                content: render_message_text(m.get("content").unwrap_or(&Value::Null)),
            })
            .collect();
        (PromptInput::Legacy(messages), false, Vec::new(), false)
    };

    let max_tokens = req
        .get("max_tokens")
        .or_else(|| req.get("max_completion_tokens"))
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .unwrap_or(4096);
    let sampling = build_chat_sampling_params(
        req,
        max_tokens,
        is_qwen4,
        is_deepseek41,
        has_req_tools,
        grammar.is_some(),
        antiloop_streak,
    );

    let explicit_sid = req
        .get("session_id")
        .or_else(|| req.pointer("/extra_body/session_id"))
        .or_else(|| req.get("prompt_cache_key"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let has_explicit_sid = explicit_sid.is_some();
    let req_seq = state.session_counter.fetch_add(1, Ordering::Relaxed);
    let session_id = explicit_sid.unwrap_or_else(|| format!("req-{req_seq}"));
    let ephemeral = req
        .get("ephemeral")
        .or_else(|| req.pointer("/extra_body/ephemeral"))
        .and_then(Value::as_bool)
        .unwrap_or(!has_explicit_sid);
    let parent_id = req
        .get("parent_session_id")
        .or_else(|| req.pointer("/extra_body/parent_session_id"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    let reset = req
        .get("reset_session")
        .or_else(|| req.pointer("/extra_body/reset_session"))
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let raw_thinking_budget = req
        .get("thinking_budget_tokens")
        .or_else(|| req.get("thinking_budget"))
        .or_else(|| req.get("thinking_token_budget"))
        .or_else(|| req.get("reasoning_budget_tokens"))
        .and_then(Value::as_i64);
    let thinking_budget = if is_deepseek41 {
        let raw_eff = req
            .get("reasoning_effort")
            .or_else(|| req.pointer("/reasoning/effort"))
            .and_then(Value::as_str);
        let high_cap_env = std::env::var("AIRIG_DSV41_HIGH_THINK_CAP").ok();
        resolve_dsv41_thinking_budget(
            raw_thinking_budget,
            raw_eff,
            prompt_opens_think,
            high_cap_env.as_deref(),
        )
    } else {
        match raw_thinking_budget {
            Some(0) if prompt_opens_think => 1,
            Some(n) if n > 0 => n as usize,
            _ => 0,
        }
    };
    let spec_k_override = req
        .get("spec_k")
        .and_then(Value::as_u64)
        .map(|n| (n as usize).min(8));
    let adapter_spec = req
        .get("airig_adapter")
        .or_else(|| req.get("adapter"))
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| {
            req.get("model")
                .and_then(Value::as_str)
                .and_then(|m| m.split_once('+').map(|(_, a)| a.to_owned()))
        });
    let trace_tag = req
        .get("trajectory_tag")
        .and_then(Value::as_str)
        .or_else(|| headers.get("x-airig-trace-tag").map(String::as_str))
        .unwrap_or("live")
        .to_owned();
    let stop_sequences = parse_openai_stop_sequences(req);

    let (event_tx, mut event_rx) = tokio_mpsc::unbounded_channel();
    let local_cancel = Arc::new(AtomicBool::new(false));
    state
        .cmd_tx
        .send(EngineCmd::Chat {
            session_id: session_id.clone(),
            parent_id,
            adapter_spec,
            trace_tag,
            reset,
            ephemeral,
            is_stream: true,
            prompt,
            media_images,
            thinking_budget,
            spec_k_override,
            antiloop_streak,
            sampling,
            grammar,
            cancel: Arc::clone(&local_cancel),
            event_tx,
        })
        .map_err(|_| "engine worker stopped".to_owned())?;

    let stop_on_tool_call = stop_sequences
        .iter()
        .any(|s| s.contains("DSML") || s.contains("<tool_call>") || s.contains("<function="));
    let mut stop_scanner = StopSequenceScanner::new(stop_sequences);
    let mut stopped_by_stop_seq = false;
    let mut stopped_on_tool_call = false;
    let mut parser = rich_mode.then(|| {
        ActiveStreamParser::new(parser_kind, prompt_opens_think, &tools_for_parser, req_seq)
    });
    let mut reasoning_acc = String::new();
    let mut content_acc = String::new();
    let mut tool_calls_acc: Vec<Value> = Vec::new();

    let mut cancel_poll = tokio::time::interval(Duration::from_millis(80));
    cancel_poll.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

    loop {
        if turn_cancel.load(Ordering::Acquire) {
            local_cancel.store(true, Ordering::Release);
            return Err("__TURN_ABORTED__".into());
        }
        let ev_opt = tokio::select! {
            biased;
            ev = event_rx.recv() => ev,
            _ = cancel_poll.tick() => {
                if turn_cancel.load(Ordering::Acquire) {
                    local_cancel.store(true, Ordering::Release);
                    return Err("__TURN_ABORTED__".into());
                }
                continue;
            }
        };
        let Some(ev) = ev_opt else {
            if stopped_by_stop_seq {
                return Ok(SingleModelRoundOutput {
                    model,
                    reasoning: reasoning_acc,
                    content: content_acc,
                    tool_calls: tool_calls_acc,
                    usage: json!({
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "prompt_tokens_details": { "cached_tokens": 0 }
                    }),
                    stats: json!({
                        "session_id": session_id,
                        "stopped_by_stop_sequence": true
                    }),
                    stopped_on_tool_call,
                    truncated_tool_call: false,
                });
            }
            return Err("engine worker channel closed".into());
        };
        match ev {
            ChatStreamEvent::Delta(delta) => {
                if stopped_by_stop_seq {
                    continue;
                }
                if let Some(ref mut p) = parser {
                    for item in p.push(&delta) {
                        if stopped_by_stop_seq {
                            break;
                        }
                        match item {
                            ParsedDelta::Reasoning(r) => {
                                if !r.is_empty() {
                                    reasoning_acc.push_str(&r);
                                    on_delta(&ParsedDelta::Reasoning(r));
                                }
                            }
                            ParsedDelta::Content(c) => {
                                let (visible, hit_stop) = stop_scanner.push(&c);
                                if hit_stop {
                                    stopped_by_stop_seq = true;
                                    local_cancel.store(true, Ordering::Release);
                                }
                                if !visible.is_empty() {
                                    content_acc.push_str(&visible);
                                    on_delta(&ParsedDelta::Content(visible));
                                }
                            }
                            ParsedDelta::ToolCall(tc) => {
                                if stop_on_tool_call {
                                    stopped_by_stop_seq = true;
                                    stopped_on_tool_call = true;
                                    local_cancel.store(true, Ordering::Release);
                                    break;
                                }
                                tool_calls_acc.push(tool_call_to_openai_json(&tc));
                                on_delta(&ParsedDelta::ToolCall(tc));
                            }
                        }
                    }
                } else {
                    let (visible, hit_stop) = stop_scanner.push(&delta);
                    if hit_stop {
                        stopped_by_stop_seq = true;
                        local_cancel.store(true, Ordering::Release);
                    }
                    if !visible.is_empty() {
                        content_acc.push_str(&visible);
                        on_delta(&ParsedDelta::Content(visible));
                    }
                }
            }
            ChatStreamEvent::Finished {
                stats,
                total_prompt_tokens,
                cached_tokens,
                trajectory_id,
                ..
            } => {
                state
                    .metrics
                    .tokens_generated_total
                    .fetch_add(stats.generated_tokens as u64, Ordering::Relaxed);
                if let Some(ref mut p) = parser {
                    for item in p.finish() {
                        if stopped_by_stop_seq {
                            break;
                        }
                        match item {
                            ParsedDelta::Reasoning(r) => {
                                if !r.is_empty() {
                                    reasoning_acc.push_str(&r);
                                    on_delta(&ParsedDelta::Reasoning(r));
                                }
                            }
                            ParsedDelta::Content(c) => {
                                let (visible, hit_stop) = stop_scanner.push(&c);
                                if hit_stop {
                                    stopped_by_stop_seq = true;
                                }
                                if !visible.is_empty() {
                                    content_acc.push_str(&visible);
                                    on_delta(&ParsedDelta::Content(visible));
                                }
                            }
                            ParsedDelta::ToolCall(tc) => {
                                if stop_on_tool_call {
                                    stopped_by_stop_seq = true;
                                    stopped_on_tool_call = true;
                                    break;
                                }
                                tool_calls_acc.push(tool_call_to_openai_json(&tc));
                                on_delta(&ParsedDelta::ToolCall(tc));
                            }
                        }
                    }
                }
                if !stopped_by_stop_seq {
                    let tail_vis = stop_scanner.finish();
                    if !tail_vis.is_empty() {
                        content_acc.push_str(&tail_vis);
                        on_delta(&ParsedDelta::Content(tail_vis));
                    }
                }
                let truncated_tool_call = parser
                    .as_ref()
                    .is_some_and(ActiveStreamParser::had_truncated_tool_call);
                let usage = json!({
                    "prompt_tokens": total_prompt_tokens,
                    "completion_tokens": stats.generated_tokens,
                    "total_tokens": total_prompt_tokens + stats.generated_tokens,
                    "prompt_tokens_details": {
                        "cached_tokens": cached_tokens
                    }
                });
                let stats_val =
                    airig_stats_json(&session_id, &stats, trajectory_id.as_deref());
                return Ok(SingleModelRoundOutput {
                    model,
                    reasoning: reasoning_acc,
                    content: content_acc,
                    tool_calls: tool_calls_acc,
                    usage,
                    stats: stats_val,
                    stopped_on_tool_call,
                    truncated_tool_call,
                });
            }
            ChatStreamEvent::Error(msg) => {
                return Err(msg);
            }
        }
    }
}

const RECENT_DUP_TOOL_WINDOW: usize = 24;

/// Resolves the effective automatic tool-round budget for a turn.
/// `0` enables unlimited autonomous execution (bounded by `UNLIMITED_TOOL_ROUNDS_CEILING`),
/// while `1..=MAX_CONFIGURABLE_TOOL_ROUNDS` enforces an explicit round limit.
pub fn resolve_effective_max_tool_rounds(
    requested: Option<u64>,
    settings_default: usize,
) -> (usize, bool) {
    let raw = requested
        .map(|n| (n as usize).min(MAX_CONFIGURABLE_TOOL_ROUNDS))
        .unwrap_or_else(|| settings_default.min(MAX_CONFIGURABLE_TOOL_ROUNDS));
    if raw == 0 {
        (UNLIMITED_TOOL_ROUNDS_CEILING, true)
    } else {
        (raw, false)
    }
}

/// Injects tool-call-opener stop sequences onto a forced-synthesis request WITHOUT removing
/// `tools` from the payload so `<｜System｜>` stays byte-identical and hits 100% KV prefix cache.
pub fn inject_tool_call_stop_sequences(req_obj: &mut serde_json::Map<String, Value>) {
    const SYNTH_STOPS: &[&str] = &[
        "<｜DSML｜",
        "<tool_call>",
        "<function=",
        "<function_calls>",
        "<invoke ",
    ];
    let mut merged = parse_openai_stop_sequences(&Value::Object(req_obj.clone()));
    for &st in SYNTH_STOPS {
        if !merged.iter().any(|existing| existing == st) {
            merged.push(st.to_owned());
        }
    }
    req_obj.insert(
        "stop".into(),
        Value::Array(merged.into_iter().map(Value::String).collect()),
    );
    let cur_think = req_obj
        .get("thinking_budget_tokens")
        .and_then(Value::as_i64)
        .unwrap_or(0);
    if cur_think <= 0 || cur_think > 384 {
        let thinking_off = req_obj
            .get("enable_thinking")
            .and_then(Value::as_bool)
            == Some(false)
            || req_obj
                .get("reasoning_effort")
                .and_then(Value::as_str)
                .is_some_and(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "off" | "none"));
        if !thinking_off {
            req_obj.insert("thinking_budget_tokens".into(), json!(384));
        }
    }
}

/// Compacts stale historical tool outputs and old assistant `reasoning_content` ONLY when a long
/// autonomous trajectory approaches the model's context ceiling, preserving 100% KV prefix hits
/// on all normal rounds while preventing 256K context-overflow stalls on 50–100+ round runs.
pub fn compact_messages_for_context_headroom(messages: &mut [Value], keep_recent_tail: usize) -> usize {
    let len = messages.len();
    let cutoff = len.saturating_sub(keep_recent_tail.max(4));
    let mut chars_saved = 0usize;
    for (idx, msg) in messages.iter_mut().enumerate() {
        if idx == 0 || idx >= cutoff {
            continue;
        }
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
        if role == "assistant" {
            if let Some(obj) = msg.as_object_mut()
                && let Some(prev_r) = obj.remove("reasoning_content")
            {
                chars_saved += prev_r.as_str().map(str::len).unwrap_or(0);
            }
        } else if role == "tool"
            && let Some(raw) = msg.get("content").and_then(Value::as_str)
            && raw.len() > 800
        {
            let head_end = floor_utf8_boundary(raw, 320);
            let tail_start = {
                let mut i = raw.len().saturating_sub(320);
                while i < raw.len() && !raw.is_char_boundary(i) {
                    i += 1;
                }
                i
            };
            if tail_start > head_end + 96 {
                let omitted = tail_start - head_end;
                let compacted = format!(
                    "{}\n...[{} chars compacted from older tool output to preserve autonomous context window]...\n{}",
                    &raw[..head_end],
                    omitted,
                    &raw[tail_start..],
                );
                chars_saved += raw.len().saturating_sub(compacted.len());
                msg["content"] = Value::String(compacted);
            }
        }
    }
    chars_saved
}

/// Compacts middle-window tool outputs and old reasoning FIRST while leaving the leading
/// `preserve_prefix_msgs` messages byte-identical so VRAM and NVMe Radix KV prefix blocks stay warm.
/// Falls back to full-prefix compaction only if the middle window reclaims `< min_chars_target`.
pub fn compact_messages_preserving_prefix(
    messages: &mut [Value],
    preserve_prefix_msgs: usize,
    keep_recent_tail: usize,
    min_chars_target: usize,
) -> usize {
    let len = messages.len();
    let tail = keep_recent_tail.max(4);
    let anchor = preserve_prefix_msgs.max(1);
    if len > anchor + tail + 1 {
        // Slice starting at `anchor - 1` because `compact_messages_for_context_headroom` skips index 0.
        let saved_mid = compact_messages_for_context_headroom(&mut messages[anchor - 1..], tail);
        if saved_mid >= min_chars_target {
            return saved_mid;
        }
        return saved_mid + compact_messages_for_context_headroom(messages, tail);
    }
    compact_messages_for_context_headroom(messages, tail)
}

fn compact_text_middle_slice(
    raw: &str,
    min_len: usize,
    head_chars: usize,
    tail_chars: usize,
    label: &str,
) -> Option<String> {
    if raw.len() <= min_len {
        return None;
    }
    if head_chars >= 200 && raw.contains(" chars compacted from older ") {
        return None;
    }
    let head_end = floor_utf8_boundary(raw, head_chars);
    let tail_start = {
        let mut i = raw.len().saturating_sub(tail_chars);
        while i < raw.len() && !raw.is_char_boundary(i) {
            i += 1;
        }
        i
    };
    if tail_start <= head_end + 64 {
        return None;
    }
    let omitted = tail_start - head_end;
    Some(format!(
        "{}\n...[{} chars compacted from older {label} to preserve autonomous context window]...\n{}",
        &raw[..head_end],
        omitted,
        &raw[tail_start..],
    ))
}

/// Multi-tier OpenAI `messages` context-fit guarantor:
/// 1. Prefix-preserving middle-window compaction (keeps leading KV/Radix prefix warm),
/// 2. Full-prefix tool-output (`320+320`) & historical `reasoning_content` compaction,
/// 3. Tight tool-output (`120+120`) + older assistant prose (`900+900`) compaction,
/// 4. Oldest middle message-group eviction (preserving `assistant(tool_calls) -> tool*` pairing)
/// so `count_tokens(messages) <= target_prompt_limit` is guaranteed before `EngineCmd::Chat`.
pub fn ensure_messages_fit_context_window<F>(
    messages: &mut Vec<Value>,
    max_ctx_tokens: usize,
    reserve_output_tokens: usize,
    soft_headroom_tokens: usize,
    count_tokens: F,
) -> bool
where
    F: Fn(&[Value]) -> usize,
{
    if max_ctx_tokens < 4_096 || messages.is_empty() {
        return false;
    }
    let reserve_out = reserve_output_tokens
        .clamp(256, 8_192)
        .min(max_ctx_tokens / 4);
    let headroom = soft_headroom_tokens.min(max_ctx_tokens / 4);
    let target_limit = max_ctx_tokens
        .saturating_sub(reserve_out)
        .saturating_sub(headroom)
        .max(2_048);

    // Fast byte upper-bound check: 1 UTF-8 byte <= 1 BPE token (+ 40K cushion for tool schemas).
    let approx_bytes: usize = messages
        .iter()
        .map(|m| {
            m.get("content").map_or(0, |v| match v {
                Value::String(s) => s.len(),
                other => other.to_string().len(),
            }) + m
                .get("reasoning_content")
                .and_then(Value::as_str)
                .map_or(0, str::len)
                + m.get("tool_calls")
                    .map_or(0, |tc| tc.to_string().len())
                + 64
        })
        .sum();
    if approx_bytes.saturating_add(40_960) <= target_limit {
        return false;
    }

    let mut cur_toks = count_tokens(messages);
    if cur_toks <= target_limit {
        return false;
    }

    // Tier 1: Prefix-preserving middle-window compaction.
    let anchor = (messages.len() / 3).max(4);
    compact_messages_preserving_prefix(messages, anchor, 8, 16_000);
    cur_toks = count_tokens(messages);
    if cur_toks <= target_limit {
        return true;
    }

    // Tier 2: Full-history tool-output (320+320) & reasoning compaction.
    compact_messages_for_context_headroom(messages, 6);
    cur_toks = count_tokens(messages);
    if cur_toks <= target_limit {
        return true;
    }

    // Tier 3: Tight tool-output (120+120) & older assistant prose (900+900) compaction.
    let cutoff = messages.len().saturating_sub(2);
    for (idx, msg) in messages.iter_mut().enumerate() {
        if idx == 0 {
            continue;
        }
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
        if role == "assistant" {
            if let Some(obj) = msg.as_object_mut() {
                obj.remove("reasoning_content");
            }
            if idx < cutoff
                && let Some(raw) = msg.get("content").and_then(Value::as_str)
                && let Some(comp) = compact_text_middle_slice(raw, 2_400, 900, 900, "assistant response")
            {
                msg["content"] = Value::String(comp);
            }
        } else if role == "tool"
            && idx < cutoff
            && let Some(raw) = msg.get("content").and_then(Value::as_str)
            && let Some(comp) = compact_text_middle_slice(raw, 320, 120, 120, "tool output")
        {
            msg["content"] = Value::String(comp);
        }
    }
    cur_toks = count_tokens(messages);
    if cur_toks <= target_limit {
        return true;
    }

    // Tier 4: Evict oldest post-system message groups while keeping valid assistant/tool pairing.
    let start_idx = usize::from(
        messages
            .first()
            .and_then(|m| m.get("role"))
            .and_then(Value::as_str)
            == Some("system"),
    );
    let mut dropped_groups = 0usize;
    while cur_toks > target_limit && messages.len() > start_idx + 2 {
        let drop_start = start_idx
            + usize::from(
                messages
                    .get(start_idx)
                    .and_then(|m| m.get("content"))
                    .and_then(Value::as_str)
                    .is_some_and(|s| s.starts_with("[AI-RIG AUTO-COMPACTION:")),
            );
        if drop_start + 1 >= messages.len() {
            break;
        }
        let mut drop_end = drop_start + 1;
        let first_role = messages[drop_start]
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("");
        if first_role == "assistant" {
            while drop_end < messages.len().saturating_sub(1)
                && messages[drop_end].get("role").and_then(Value::as_str) == Some("tool")
            {
                drop_end += 1;
            }
        } else if first_role == "user"
            && drop_end < messages.len().saturating_sub(1)
            && messages[drop_end].get("role").and_then(Value::as_str) == Some("assistant")
        {
            let has_tc = messages[drop_end]
                .get("tool_calls")
                .and_then(Value::as_array)
                .is_some_and(|a| !a.is_empty());
            drop_end += 1;
            if has_tc {
                while drop_end < messages.len().saturating_sub(1)
                    && messages[drop_end].get("role").and_then(Value::as_str) == Some("tool")
                {
                    drop_end += 1;
                }
            }
        }
        messages.drain(drop_start..drop_end);
        dropped_groups += 1;
        let marker = format!(
            "[AI-RIG AUTO-COMPACTION: {dropped_groups} oldest conversation segment(s) archived to stay within the {max_ctx_tokens}-token model context window.]"
        );
        if messages
            .get(start_idx)
            .and_then(|m| m.get("content"))
            .and_then(Value::as_str)
            .is_some_and(|s| s.starts_with("[AI-RIG AUTO-COMPACTION:"))
        {
            messages[start_idx]["content"] = Value::String(marker);
        } else {
            messages.insert(
                start_idx,
                json!({
                    "role": "user",
                    "content": marker,
                }),
            );
        }
        cur_toks = count_tokens(messages);
    }
    true
}

fn estimate_messages_token_upper_bound(messages: &[Value], tools: &[Value]) -> usize {
    let msg_chars: usize = messages
        .iter()
        .map(|m| {
            m.get("content").map_or(0, |v| match v {
                Value::String(s) => s.len(),
                other => other.to_string().len(),
            }) + m
                .get("reasoning_content")
                .and_then(Value::as_str)
                .map_or(0, str::len)
                + m.get("tool_calls").map_or(0, |tc| tc.to_string().len())
                + 48
        })
        .sum();
    let tools_chars: usize = tools.iter().map(|t| t.to_string().len() + 32).sum();
    // Conservative fallback when no live tokenizer is loaded in unit tests (~2.2 chars/token).
    (msg_chars + tools_chars) / 2 + 256
}

fn count_formatted_request_tokens(
    state: &RouterState,
    snap: &TelemetrySnapshot,
    req: &Value,
    has_grammar: bool,
    messages: &[Value],
) -> usize {
    let tok_opt = state.active_tokenizer.read().ok().and_then(|g| g.clone());
    let Some(tok) = tok_opt else {
        let tools = req
            .get("tools")
            .and_then(Value::as_array)
            .map_or(&[][..], Vec::as_slice);
        return estimate_messages_token_upper_bound(messages, tools);
    };
    let formatted = if snap.is_glm5 {
        let opts = extract_glm_options(req, has_grammar);
        format_glm5_prompt(messages, &opts, true)
    } else if snap.is_deepseek41 {
        let opts = extract_dsv41_options(req, has_grammar);
        format_dsv41_prompt(messages, &opts, true)
    } else if snap.is_qwen4 || is_rich_openai_request(req) {
        let opts = extract_qwen_options_for_model(req, has_grammar, snap.is_qwen4);
        if snap.is_qwen4 {
            format_qwen4_prompt(messages, &opts, true)
        } else {
            format_qwen38_prompt(messages, &opts, true)
        }
    } else {
        let legacy: Vec<ChatMessage> = messages
            .iter()
            .map(|m| ChatMessage {
                role: m["role"].as_str().unwrap_or("user").to_owned(),
                content: render_message_text(m.get("content").unwrap_or(&Value::Null)),
            })
            .collect();
        tok.format_chat_prompt(&legacy, true)
    };
    tok.encode(&formatted, true).len()
}

fn fit_request_messages_to_model_context(
    state: &RouterState,
    snap: &TelemetrySnapshot,
    req: &Value,
    has_grammar: bool,
    messages: &mut Vec<Value>,
    reserve_output_tokens: usize,
    soft_headroom_tokens: usize,
) -> bool {
    let max_ctx = snap.kv_pages_total.saturating_mul(16);
    if max_ctx == 0 {
        return false;
    }
    ensure_messages_fit_context_window(
        messages,
        max_ctx,
        reserve_output_tokens,
        soft_headroom_tokens,
        |msgs| count_formatted_request_tokens(state, snap, req, has_grammar, msgs),
    )
}

fn extract_assistant_final_reasoning(msg: &Value) -> Option<String> {
    if let Some(fr) = msg
        .get("final_reasoning")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        return Some(fr.to_owned());
    }
    let rounds = msg.get("tool_rounds").and_then(Value::as_array)?;
    let full = msg.get("reasoning").and_then(Value::as_str).unwrap_or("");
    if rounds.is_empty() || full.is_empty() {
        return None;
    }
    let mut cursor = 0usize;
    for r in rounds {
        let rt = r.get("reasoning").and_then(Value::as_str).unwrap_or("");
        if !rt.is_empty() {
            if full[cursor..].starts_with(rt) {
                cursor += rt.len();
            } else if let Some(rel) = full[cursor..].find(rt).filter(|&d| d <= 8) {
                cursor += rel + rt.len();
            } else {
                return None;
            }
            if full[cursor..].starts_with("\n\n") {
                cursor += 2;
            } else if full[cursor..].starts_with("\r\n\r\n") {
                cursor += 4;
            }
        }
    }
    (cursor < full.len() && !full[cursor..].trim().is_empty()).then(|| full[cursor..].to_owned())
}

/// Rebuilds the OpenAI-format `messages` array from a persisted `ConversationRecord` up to
/// `asst_index` (including any already-completed `tool_rounds` on `conv.messages[asst_index]`
/// during Resume), matching `buildApiMessages` in `web/app.js`.
pub fn build_api_messages_from_conversation(
    conv: &ConversationRecord,
    asst_index: usize,
) -> Vec<Value> {
    let mut out = Vec::new();
    let sys = conv.system_prompt.trim();
    if !sys.is_empty() {
        out.push(json!({ "role": "system", "content": sys }));
    }
    let end = asst_index.min(conv.messages.len());
    for m in &conv.messages[..end] {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("");
        if role == "user" {
            let atts = m
                .get("attachments")
                .and_then(Value::as_array)
                .filter(|a| !a.is_empty());
            if let Some(arr) = atts {
                let mut parts = Vec::with_capacity(arr.len() + 1);
                for att in arr {
                    let mime = att
                        .get("mime_type")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    let fname = att
                        .get("filename")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let flc = fname.to_ascii_lowercase();
                    let file_id = att.get("file_id").and_then(Value::as_str).unwrap_or("");
                    let is_img = mime.starts_with("image/")
                        || [".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".svg"]
                            .iter()
                            .any(|ext| flc.ends_with(ext));
                    let is_pdf = mime == "application/pdf" || flc.ends_with(".pdf");
                    if is_img {
                        parts.push(json!({
                            "type": "image_url",
                            "image_url": { "file_id": file_id }
                        }));
                    } else {
                        let mut fobj = json!({
                            "file_id": file_id,
                            "filename": fname,
                        });
                        if is_pdf && let Some(fo) = fobj.as_object_mut() {
                            if let Some(pm) = att.get("pdf_mode").and_then(Value::as_str) {
                                fo.insert("pdf_mode".into(), json!(pm));
                            }
                            if let Some(pg) = att
                                .get("pages")
                                .and_then(Value::as_str)
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                            {
                                fo.insert("pages".into(), json!(pg));
                            }
                            if let Some(mvp) = att.get("max_visual_pages").and_then(Value::as_u64)
                                && mvp > 0
                            {
                                fo.insert("max_visual_pages".into(), json!(mvp));
                            }
                        }
                        parts.push(json!({ "type": "file", "file": fobj }));
                    }
                }
                let text = m.get("content").and_then(Value::as_str).unwrap_or("");
                if !text.trim().is_empty() {
                    parts.push(json!({ "type": "text", "text": text }));
                }
                out.push(json!({ "role": "user", "content": parts }));
            } else {
                out.push(json!({
                    "role": "user",
                    "content": m.get("content").and_then(Value::as_str).unwrap_or(""),
                }));
            }
        } else if role == "assistant" {
            let rounds_opt = m
                .get("tool_rounds")
                .and_then(Value::as_array)
                .filter(|a| !a.is_empty());
            let has_rounds = rounds_opt.is_some();
            let halted_by_loop =
                m.get("halt_reason").and_then(Value::as_str) == Some("loop_guard");
            let mut emitted_rounds = 0usize;
            if let Some(rounds) = rounds_opt {
                for r in rounds {
                    let results_slice = r
                        .get("results")
                        .and_then(Value::as_array)
                        .map_or(&[][..], Vec::as_slice);
                    let all_loop_guard_blocked = !results_slice.is_empty()
                        && results_slice.iter().all(|tr| {
                            tr.get("content")
                                .and_then(Value::as_str)
                                .is_some_and(|c| c.contains("LOOP GUARD]"))
                        });
                    if all_loop_guard_blocked {
                        continue;
                    }
                    let mut rmsg = json!({
                        "role": "assistant",
                        "content": r.get("content").and_then(Value::as_str).unwrap_or(""),
                        "tool_calls": r.get("tool_calls").cloned().unwrap_or_else(|| json!([])),
                    });
                    if !halted_by_loop
                        && let Some(reas) = r
                            .get("reasoning")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                    {
                        let (clean_r, _) = sanitize_reasoning_text(reas);
                        rmsg["reasoning_content"] = Value::String(clean_r);
                    }
                    out.push(rmsg);
                    emitted_rounds += 1;
                    for tr in results_slice {
                        out.push(json!({
                            "role": "tool",
                            "tool_call_id": tr.get("tool_call_id").cloned().unwrap_or(Value::Null),
                            "name": tr.get("name").cloned().unwrap_or(Value::Null),
                            "content": tr.get("content").cloned().unwrap_or_else(|| json!("")),
                        }));
                    }
                }
            }
            let raw_content = m.get("content").and_then(Value::as_str).unwrap_or("");
            let (clean_content, stripped_changed) = strip_ui_error_or_stop_placeholder(raw_content);
            let direct_calls = m
                .get("tool_calls")
                .and_then(Value::as_array)
                .filter(|a| !a.is_empty() && !has_rounds);
            let was_interrupted = m
                .get("error")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty())
                || m.get("incomplete").and_then(Value::as_bool).unwrap_or(false)
                || stripped_changed;
            if clean_content.is_empty() && direct_calls.is_none() && was_interrupted {
                if emitted_rounds > 0 {
                    out.push(json!({
                        "role": "assistant",
                        "content": "[Previous turn disconnected before final summary; all tool outputs above completed.]",
                    }));
                }
                continue;
            }
            let mut obj = json!({
                "role": "assistant",
                "content": clean_content,
            });
            if !was_interrupted && !halted_by_loop {
                if !has_rounds {
                    if let Some(reas) = m
                        .get("reasoning")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        let (clean_r, _) = sanitize_reasoning_text(reas);
                        obj["reasoning_content"] = Value::String(clean_r);
                    }
                } else if let Some(fr) = extract_assistant_final_reasoning(m) {
                    let (clean_fr, _) = sanitize_reasoning_text(&fr);
                    obj["reasoning_content"] = Value::String(clean_fr);
                }
            }
            if let Some(dc) = direct_calls {
                obj["tool_calls"] = Value::Array(dc.clone());
            }
            out.push(obj);
        }
    }

    // Append any completed non-blocked `tool_rounds` already present on `conv.messages[asst_index]` (Resume).
    if let Some(active_asst) = conv.messages.get(asst_index)
        && active_asst.get("role").and_then(Value::as_str) == Some("assistant")
        && let Some(rounds) = active_asst.get("tool_rounds").and_then(Value::as_array)
    {
        for r in rounds {
            let results_slice = r
                .get("results")
                .and_then(Value::as_array)
                .map_or(&[][..], Vec::as_slice);
            let all_loop_guard_blocked = !results_slice.is_empty()
                && results_slice.iter().all(|tr| {
                    tr.get("content")
                        .and_then(Value::as_str)
                        .is_some_and(|c| c.contains("LOOP GUARD]"))
                });
            if all_loop_guard_blocked {
                continue;
            }
            let mut rmsg = json!({
                "role": "assistant",
                "content": r.get("content").and_then(Value::as_str).unwrap_or(""),
                "tool_calls": r.get("tool_calls").cloned().unwrap_or_else(|| json!([])),
            });
            if let Some(reas) = r
                .get("reasoning")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                let (clean_r, _) = sanitize_reasoning_text(reas);
                rmsg["reasoning_content"] = Value::String(clean_r);
            }
            out.push(rmsg);
            for tr in results_slice {
                out.push(json!({
                    "role": "tool",
                    "tool_call_id": tr.get("tool_call_id").cloned().unwrap_or(Value::Null),
                    "name": tr.get("name").cloned().unwrap_or(Value::Null),
                    "content": tr.get("content").cloned().unwrap_or_else(|| json!("")),
                }));
            }
        }
    }
    out
}

/// Persistently compacts historical `tool_rounds`, `tool_steps`, and old `reasoning` directly
/// inside `ConversationRecord.messages` (marking compacted messages `"compacted": true`) so
/// subsequent turns reuse the compacted VRAM/Radix KV cache instead of ping-ponging back to
/// uncompacted 250K+ payloads on the next user message.
pub fn compact_conversation_record(
    conv: &mut ConversationRecord,
    active_asst_index: usize,
    tier: u8,
) -> usize {
    let (preserve_prefix_chars, keep_recent_rounds, keep_recent_turns, min_tool_len, head_c, tail_c, compact_prose) =
        match tier {
            1 => (220_000usize, 6usize, 2usize, 800usize, 320usize, 320usize, false),
            2 => (0usize, 4usize, 2usize, 640usize, 280usize, 280usize, false),
            _ => (0usize, 2usize, 1usize, 320usize, 120usize, 120usize, true),
        };
    let end_idx = active_asst_index.min(conv.messages.len().saturating_sub(1));
    if conv.messages.is_empty() {
        return 0;
    }

    let total_rounds: usize = conv.messages[..=end_idx]
        .iter()
        .map(|m| {
            m.get("tool_rounds")
                .and_then(Value::as_array)
                .map_or(0, Vec::len)
        })
        .sum();
    let round_keep_start = total_rounds.saturating_sub(keep_recent_rounds);
    let recent_msg_cutoff = end_idx.saturating_sub(keep_recent_turns.saturating_mul(2));

    let mut cum_chars = conv.system_prompt.len();
    let mut global_round_idx = 0usize;
    let mut chars_saved = 0usize;

    for (msg_idx, msg) in conv.messages[..=end_idx].iter_mut().enumerate() {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
        if role != "assistant" {
            cum_chars += msg
                .get("content")
                .and_then(Value::as_str)
                .map_or(64, str::len);
            continue;
        }

        let mut msg_mutated = false;
        let mut compacted_by_id: HashMap<String, String> = HashMap::new();
        let has_rounds = msg
            .get("tool_rounds")
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty());

        if let Some(rounds) = msg.get_mut("tool_rounds").and_then(Value::as_array_mut) {
            for r in rounds.iter_mut() {
                let r_chars = r
                    .get("reasoning")
                    .and_then(Value::as_str)
                    .map_or(0, str::len)
                    + r.get("content").and_then(Value::as_str).map_or(0, str::len)
                    + r.get("results")
                        .and_then(Value::as_array)
                        .map_or(0, |arr| {
                            arr.iter()
                                .map(|tr| {
                                    tr.get("content")
                                        .and_then(Value::as_str)
                                        .map_or(0, str::len)
                                })
                                .sum()
                        });
                let in_prefix_anchor = cum_chars < preserve_prefix_chars;
                let in_recent_tail = global_round_idx >= round_keep_start;
                cum_chars = cum_chars.saturating_add(r_chars);
                global_round_idx += 1;

                if in_prefix_anchor || in_recent_tail {
                    continue;
                }

                if let Some(prev_r) = r
                    .get("reasoning")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::len)
                {
                    r["reasoning"] = Value::String(String::new());
                    chars_saved += prev_r;
                    msg_mutated = true;
                }
                if let Some(results) = r.get_mut("results").and_then(Value::as_array_mut) {
                    for tr in results.iter_mut() {
                        if let Some(raw) = tr.get("content").and_then(Value::as_str)
                            && let Some(comp) = compact_text_middle_slice(
                                raw,
                                min_tool_len,
                                head_c,
                                tail_c,
                                "tool output",
                            )
                        {
                            chars_saved += raw.len().saturating_sub(comp.len());
                            if let Some(cid) = tr
                                .get("tool_call_id")
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                            {
                                compacted_by_id.insert(cid.to_owned(), comp.clone());
                            }
                            tr["content"] = Value::String(comp);
                            msg_mutated = true;
                        }
                    }
                }
            }
        }

        if !compacted_by_id.is_empty()
            && let Some(steps) = msg.get_mut("tool_steps").and_then(Value::as_array_mut)
        {
            for st in steps.iter_mut() {
                if let Some(sid) = st.get("id").and_then(Value::as_str)
                    && let Some(comp) = compacted_by_id.get(sid)
                {
                    st["output"] = Value::String(comp.clone());
                    st["truncated"] = Value::Bool(true);
                }
            }
        }

        let content_len = msg
            .get("content")
            .and_then(Value::as_str)
            .map_or(0, str::len);
        let in_prefix_anchor = cum_chars < preserve_prefix_chars;
        cum_chars = cum_chars.saturating_add(content_len);
        let msg_in_recent_tail = msg_idx >= recent_msg_cutoff || msg_idx >= active_asst_index;

        if !in_prefix_anchor && !msg_in_recent_tail {
            if has_rounds {
                if let Some(fr_len) = msg
                    .get("final_reasoning")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::len)
                {
                    if let Some(obj) = msg.as_object_mut() {
                        obj.remove("final_reasoning");
                    }
                    chars_saved += fr_len;
                    msg_mutated = true;
                }
            } else if let Some(r_len) = msg
                .get("reasoning")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::len)
            {
                msg["reasoning"] = Value::String(String::new());
                chars_saved += r_len;
                msg_mutated = true;
            }
            if compact_prose
                && let Some(raw_c) = msg.get("content").and_then(Value::as_str)
                && let Some(comp_c) =
                    compact_text_middle_slice(raw_c, 2_400, 900, 900, "assistant response")
            {
                chars_saved += raw_c.len().saturating_sub(comp_c.len());
                msg["content"] = Value::String(comp_c);
                msg_mutated = true;
            }
        }

        if msg_mutated {
            if has_rounds && msg_idx < active_asst_index {
                let mut parts: Vec<String> = msg
                    .get("tool_rounds")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(|r| r.get("reasoning").and_then(Value::as_str))
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_owned)
                    .collect();
                if let Some(fr) = msg
                    .get("final_reasoning")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                {
                    parts.push(fr.to_owned());
                }
                msg["reasoning"] = Value::String(parts.join("\n\n"));
            }
            msg["compacted"] = Value::Bool(true);
        }
    }

    chars_saved
}

/// Prevents an un-reloaded browser tab from overwriting already-compacted historical messages on
/// disk with stale uncompacted `tool_rounds` / `tool_steps` copies when calling `PUT` or `/turn`.
pub fn preserve_compacted_messages_from_disk(
    existing: &ConversationRecord,
    incoming: &mut ConversationRecord,
) -> bool {
    let mut compacted_by_id: HashMap<&str, &Value> = HashMap::new();
    for m in &existing.messages {
        if m.get("compacted").and_then(Value::as_bool) == Some(true)
            && m.get("in_progress").and_then(Value::as_bool) != Some(true)
            && let Some(id) = m.get("id").and_then(Value::as_str).filter(|s| !s.is_empty())
        {
            compacted_by_id.insert(id, m);
        }
    }
    if compacted_by_id.is_empty() {
        return false;
    }
    let mut restored_any = false;
    for m in &mut incoming.messages {
        if m.get("compacted").and_then(Value::as_bool) != Some(true)
            && let Some(id) = m.get("id").and_then(Value::as_str)
            && let Some(saved_compacted) = compacted_by_id.get(id)
        {
            *m = (*saved_compacted).clone();
            restored_any = true;
        }
    }
    restored_any
}

/// Reconciles an incoming `PUT` / `POST /v1/conversations` payload against the authoritative record
/// on disk:
/// 1. Preserves `"compacted": true` messages so un-reloaded tabs never revert compacted history.
/// 2. Deduplicates consecutive identical message `"id"` entries (keeping the later/richer entry).
/// 3. When `!allow_truncate` and `existing.messages.len() > incoming.messages.len()`, if every
///    non-empty message `"id"` in `incoming.messages` already exists in `existing.messages`
///    (i.e. `incoming` comes from a stale second tab/device that added zero new messages and is
///    missing newer turns saved on disk), restores `existing.messages` so stale tabs never clobber
///    newer turns.
pub fn reconcile_incoming_conversation_with_disk(
    existing: &ConversationRecord,
    incoming: &mut ConversationRecord,
    allow_truncate: bool,
) -> bool {
    let mut changed = preserve_compacted_messages_from_disk(existing, incoming);

    let mut deduped: Vec<Value> = Vec::with_capacity(incoming.messages.len());
    for msg in incoming.messages.drain(..) {
        let cur_id = msg.get("id").and_then(Value::as_str).filter(|s| !s.is_empty());
        let same_as_prev = cur_id.is_some()
            && deduped
                .last()
                .and_then(|p| p.get("id").and_then(Value::as_str))
                == cur_id;
        if same_as_prev {
            if let Some(prev) = deduped.last_mut() {
                let prev_len = prev.get("content").and_then(Value::as_str).map_or(0, str::len);
                let cur_len = msg.get("content").and_then(Value::as_str).map_or(0, str::len);
                if cur_len >= prev_len {
                    *prev = msg;
                }
                changed = true;
            }
        } else {
            deduped.push(msg);
        }
    }
    incoming.messages = deduped;

    if !allow_truncate && existing.messages.len() > incoming.messages.len() {
        let existing_ids: HashSet<&str> = existing
            .messages
            .iter()
            .filter_map(|m| m.get("id").and_then(Value::as_str).filter(|s| !s.is_empty()))
            .collect();
        let incoming_is_stale_subset = !existing_ids.is_empty()
            && incoming.messages.iter().all(|m| {
                m.get("id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .is_none_or(|id| existing_ids.contains(id))
            });
        if incoming_is_stale_subset {
            incoming.messages = existing.messages.clone();
            changed = true;
        }
    }

    changed
}

fn push_step_into_loop_guard_ring(sigs: &mut VecDeque<String>, step: &Value) {
    let raw_name = step.get("name").and_then(Value::as_str).unwrap_or("");
    let clean_name = raw_name.strip_prefix("tools.").unwrap_or(raw_name);
    if clean_name.is_empty() || step.get("status").and_then(Value::as_str) != Some("ok") {
        return;
    }
    let parsed_args = step
        .get("arguments")
        .cloned()
        .or_else(|| {
            step.get("arguments_raw")
                .and_then(Value::as_str)
                .and_then(|s| serde_json::from_str::<Value>(s).ok())
        })
        .unwrap_or_else(|| json!({}));
    if is_state_mutating_tool_call(clean_name, &parsed_args) {
        sigs.clear();
    }
    let sig = canonical_server_tool_sig(clean_name, &parsed_args);
    if !sigs.iter().any(|existing| existing == &sig) {
        if sigs.len() >= RECENT_DUP_TOOL_WINDOW {
            sigs.pop_front();
        }
        sigs.push_back(sig);
    }
}

/// Rebuilds the recent read-only tool-call signature ring and initial duplicate-round counter
/// from prior `tool_steps` when resuming an interrupted or loop-halted assistant message.
pub fn seed_loop_guard_from_prior_steps(tool_steps: &[Value]) -> (VecDeque<String>, usize) {
    let mut sigs: VecDeque<String> = VecDeque::with_capacity(RECENT_DUP_TOOL_WINDOW);
    let mut rounds: Vec<(u64, usize, usize)> = Vec::new();
    for step in tool_steps {
        let raw_name = step.get("name").and_then(Value::as_str).unwrap_or("");
        let clean_name = raw_name.strip_prefix("tools.").unwrap_or(raw_name);
        if clean_name.is_empty() {
            continue;
        }
        let out = step.get("output").and_then(Value::as_str).unwrap_or("");
        let is_lg = out.contains("LOOP GUARD]");
        let r_num = step.get("round").and_then(Value::as_u64).unwrap_or(0);
        if let Some(last) = rounds.last_mut().filter(|(rn, _, _)| *rn == r_num && r_num > 0) {
            last.1 += 1;
            if is_lg {
                last.2 += 1;
            }
        } else if r_num > 0 {
            rounds.push((r_num, 1, usize::from(is_lg)));
        }

        push_step_into_loop_guard_ring(&mut sigs, step);
    }
    let trailing_blocked = rounds
        .iter()
        .rev()
        .take_while(|(_, total, lg)| *total > 0 && *lg == *total)
        .count();
    (sigs, trailing_blocked.min(1))
}

/// Seeds the read-only duplicate tool-call ring from uncompacted (`truncated != true`) steps
/// in the 2 most recent prior assistant messages (clearing across any state-mutating tool step)
/// plus all completed steps on `conv.messages[asst_index]` during Resume.
pub fn seed_loop_guard_from_conversation(
    conv: &ConversationRecord,
    asst_index: usize,
) -> (VecDeque<String>, usize) {
    let mut sigs: VecDeque<String> = VecDeque::with_capacity(RECENT_DUP_TOOL_WINDOW);
    let end = asst_index.min(conv.messages.len());
    let prior_asst_indices: Vec<usize> = conv.messages[..end]
        .iter()
        .enumerate()
        .filter(|(_, m)| m.get("role").and_then(Value::as_str) == Some("assistant"))
        .map(|(i, _)| i)
        .rev()
        .take(2)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();

    for idx in prior_asst_indices {
        if let Some(steps) = conv.messages[idx].get("tool_steps").and_then(Value::as_array) {
            for step in steps {
                let parsed_args = step
                    .get("arguments")
                    .cloned()
                    .or_else(|| {
                        step.get("arguments_raw")
                            .and_then(Value::as_str)
                            .and_then(|s| serde_json::from_str::<Value>(s).ok())
                    })
                    .unwrap_or_else(|| json!({}));
                let raw_name = step.get("name").and_then(Value::as_str).unwrap_or("");
                if step.get("status").and_then(Value::as_str) == Some("ok")
                    && is_state_mutating_tool_call(raw_name, &parsed_args)
                {
                    sigs.clear();
                } else if step.get("truncated").and_then(Value::as_bool) != Some(true) {
                    push_step_into_loop_guard_ring(&mut sigs, step);
                }
            }
        }
    }

    let cur_steps = conv
        .messages
        .get(asst_index)
        .and_then(|m| m.get("tool_steps"))
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice);
    let (cur_sigs, init_blocked) = seed_loop_guard_from_prior_steps(cur_steps);
    for step in cur_steps {
        push_step_into_loop_guard_ring(&mut sigs, step);
    }
    if cur_steps.is_empty() {
        (sigs, 0)
    } else if sigs.is_empty() {
        (cur_sigs, init_blocked)
    } else {
        (sigs, init_blocked)
    }
}

/// Updates the consecutive blocked-duplicate round streak without letting a single-parameter
/// tweak on one sibling call reset an active duplicate-call loop back to zero.
pub fn advance_blocked_dup_rounds(
    prev_streak: usize,
    total_calls: usize,
    blocked_dup_calls: usize,
    any_unblocked_success: bool,
) -> usize {
    if total_calls == 0 {
        return prev_streak;
    }
    if blocked_dup_calls == total_calls {
        prev_streak + 1
    } else if blocked_dup_calls > 0 {
        if prev_streak >= 1 && blocked_dup_calls.saturating_mul(2) >= total_calls {
            prev_streak + 1
        } else {
            prev_streak
        }
    } else if any_unblocked_success {
        0
    } else {
        prev_streak
    }
}

/// Ensures an early-halted turn (`loop_guard`, `max_rounds`, `safety_ceiling`, `empty_response`)
/// always delivers a factual checkpoint summary instead of an empty string or a truncated pre-tool
/// announcement (`"I'll research..."`) whose `<｜DSML｜` block was cancelled.
pub fn synthesize_halted_turn_fallback(
    halt_reason: Option<&str>,
    current_content: &str,
    stopped_on_tool_call: bool,
    attempted_tool_calls: bool,
    tool_steps: &[Value],
) -> String {
    let trimmed = current_content.trim();
    let looks_like_aborted_tool_preamble =
        (stopped_on_tool_call || attempted_tool_calls) && trimmed.len() < 360;
    if !trimmed.is_empty() && !looks_like_aborted_tool_preamble {
        return current_content.to_owned();
    }

    let ok_steps: Vec<&str> = tool_steps
        .iter()
        .filter(|s| s.get("status").and_then(Value::as_str) == Some("ok"))
        .filter_map(|s| s.get("name").and_then(Value::as_str))
        .collect();
    let blocked_tools: Vec<&str> = tool_steps
        .iter()
        .filter(|s| {
            s.get("output")
                .and_then(Value::as_str)
                .is_some_and(|o| o.contains("LOOP GUARD]"))
        })
        .filter_map(|s| s.get("name").and_then(Value::as_str))
        .collect();
    let mut unique_blocked: Vec<&str> = Vec::new();
    for &b in &blocked_tools {
        if !unique_blocked.contains(&b) {
            unique_blocked.push(b);
        }
    }

    let heading = match halt_reason {
        Some("loop_guard") => "## Paused: duplicate tool loop stopped",
        Some("max_rounds") | Some("safety_ceiling") => "## Paused: tool-round checkpoint reached",
        Some("empty_response") => "## Paused: model ended thinking without a visible reply",
        Some("truncated_tool_call") => "## Paused: repeated truncated tool-call blocks",
        _ => "## Paused: autonomous turn halted early",
    };
    let mut summary = format!("{heading}\n\n");
    if halt_reason == Some("loop_guard") {
        let blocked_desc = if unique_blocked.is_empty() {
            "the same read-only tool calls".to_owned()
        } else {
            format!("`{}`", unique_blocked.join("`, `"))
        };
        summary.push_str(&format!(
            "Execution paused because the model repeatedly invoked {blocked_desc} with identical arguments ({} blocked duplicate calls).\n\n",
            blocked_tools.len().max(1)
        ));
    } else {
        summary.push_str(
            "Execution paused at an automatic safety checkpoint before the final summary completed.\n\n",
        );
    }
    summary.push_str(&format!(
        "- **Completed tool steps**: `{}` succeeded out of `{}` total calls.\n",
        ok_steps.len(),
        tool_steps.len()
    ));
    summary.push_str(
        "- **Next step**: Reply with specific constraints (or ask to summarize using only the evidence already gathered without calling tools).",
    );
    summary
}

fn reasoning_boundary_fingerprints(reasoning: &str) -> Option<(u64, u64)> {
    let norm: Vec<u8> = reasoning
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .map(|b| b.to_ascii_lowercase())
        .collect();
    if norm.len() < 240 {
        return None;
    }
    let fnv = |slice: &[u8]| -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in slice {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    };
    let head = fnv(&norm[..240]);
    let tail = fnv(&norm[norm.len() - 240..]);
    Some((head, tail))
}

async fn run_server_conversation_turn(
    state: Arc<RouterState>,
    active: Arc<ActiveConvTurn>,
    mut conv: ConversationRecord,
    base_payload: Value,
    headers: HashMap<String, String>,
    max_rounds: usize,
    is_unlimited_rounds: bool,
) {
    let asst_index = active.asst_index;
    let mut asst_msg = active.snapshot.lock().unwrap().clone();
    let turn_cwd = conv
        .cwd
        .clone()
        .or_else(|| {
            base_payload
                .get("cwd")
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .filter(|s| !s.trim().is_empty());

    let publish_snapshot = |msg_val: &Value, running: bool| {
        *active.snapshot.lock().unwrap() = msg_val.clone();
        let pkt = json!({
            "type": "snapshot",
            "asst_index": asst_index,
            "running": running,
            "message": msg_val,
        });
        let _ = active.events_tx.send(pkt.to_string());
    };

    let mut live_messages = base_payload
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut active_tools = base_payload
        .get("tools")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut loaded_mcp_tools: Vec<Value> = Vec::new();
    let server_tool_list = state
        .tool_registry
        .list_tools_for_cwd(turn_cwd.as_deref())
        .await;
    let mut executable_names: HashSet<String> =
        server_tool_list.into_iter().map(|t| t.name).collect();
    for td in &active_tools {
        if let Some(n) = td.pointer("/function/name").and_then(Value::as_str)
            && n.starts_with("mcp__")
        {
            executable_names.insert(n.to_owned());
        }
    }

    let prior_rounds_count = asst_msg
        .get("tool_rounds")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    let req_max_tokens = base_payload
        .get("max_tokens")
        .or_else(|| base_payload.get("max_completion_tokens"))
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .unwrap_or(4096);
    if asst_index < conv.messages.len() {
        conv.messages[asst_index] = asst_msg.clone();
    }
    let (mut recent_tool_sigs, mut blocked_dup_rounds) =
        seed_loop_guard_from_conversation(&conv, asst_index);
    let mut total_blocked_dup_rounds = blocked_dup_rounds;
    let mut recent_reasoning_sigs: VecDeque<(u64, u64)> = VecDeque::with_capacity(8);
    let mut repeated_reasoning_streak = 0usize;
    let mut tool_rounds_executed = 0usize;
    let mut consecutive_failed_rounds = 0usize;
    let mut browser_probe_streak = 0usize;
    let mut empty_post_think_recoveries = 0usize;
    let mut truncated_tool_recoveries = 0usize;
    let mut file_mutation_counts: HashMap<String, usize> = HashMap::new();
    let mut force_synthesis = false;
    let mut halt_reason: Option<&'static str> = None;
    let mut did_compact_conv = false;
    let mut last_clean_reasoning = asst_msg
        .get("reasoning")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let mut accum_think_ms = asst_msg
        .get("think_ms")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);

    for round in 0..=(max_rounds + 3) {
        if active.cancel.load(Ordering::Acquire) {
            if !last_clean_reasoning.is_empty() {
                asst_msg["reasoning"] = Value::String(last_clean_reasoning);
            }
            asst_msg["incomplete"] = Value::Bool(true);
            asst_msg["in_progress"] = Value::Bool(false);
            break;
        }

        // Proactively compact BEFORE Round 0 AND every subsequent round, persisting the
        // compaction directly into `conv.messages` so future user turns hit the compacted KV
        // cache instead of re-expanding uncompacted history past `max_ctx`.
        let telem_snap = state.telemetry.read().ok().map(|t| t.clone());
        let max_ctx_tokens = telem_snap
            .as_ref()
            .map(|t| t.kv_pages_total.saturating_mul(16))
            .unwrap_or(0);
        if !force_synthesis
            && max_ctx_tokens >= 16_384
            && let Some(ref snap) = telem_snap
        {
            let reserve_out = req_max_tokens.clamp(512, 8_192).min(max_ctx_tokens / 4);
            let soft_limit = max_ctx_tokens
                .saturating_sub(reserve_out)
                .saturating_sub(16_384);
            let mut probe_req = base_payload.clone();
            if !active_tools.is_empty()
                && let Some(obj) = probe_req.as_object_mut()
            {
                obj.insert("tools".into(), Value::Array(active_tools.clone()));
            }
            let approx_b: usize = live_messages
                .iter()
                .map(|m| {
                    m.get("content").map_or(0, |v| match v {
                        Value::String(s) => s.len(),
                        other => other.to_string().len(),
                    }) + m
                        .get("reasoning_content")
                        .and_then(Value::as_str)
                        .map_or(0, str::len)
                        + m.get("tool_calls").map_or(0, |tc| tc.to_string().len())
                        + 64
                })
                .sum();
            if approx_b.saturating_add(40_960) > soft_limit {
                let has_grammar = build_grammar_from_openai(&probe_req)
                    .ok()
                    .flatten()
                    .is_some();
                let mut cur_toks = count_formatted_request_tokens(
                    &state,
                    snap,
                    &probe_req,
                    has_grammar,
                    &live_messages,
                );
                if cur_toks > soft_limit {
                    if asst_index < conv.messages.len() {
                        conv.messages[asst_index] = asst_msg.clone();
                    }
                    for tier in 1..=3 {
                        let saved = compact_conversation_record(&mut conv, asst_index, tier);
                        if saved > 0 {
                            did_compact_conv = true;
                            if let Some(updated_asst) = conv.messages.get(asst_index).cloned() {
                                asst_msg = updated_asst;
                                if let Some(r_str) = asst_msg.get("reasoning").and_then(Value::as_str)
                                {
                                    last_clean_reasoning = r_str.to_owned();
                                }
                            }
                            live_messages = build_api_messages_from_conversation(&conv, asst_index);
                            cur_toks = count_formatted_request_tokens(
                                &state,
                                snap,
                                &probe_req,
                                has_grammar,
                                &live_messages,
                            );
                            if cur_toks <= soft_limit {
                                break;
                            }
                        }
                    }
                    if cur_toks > soft_limit {
                        ensure_messages_fit_context_window(
                            &mut live_messages,
                            max_ctx_tokens,
                            reserve_out,
                            4_096,
                            |msgs| {
                                count_formatted_request_tokens(
                                    &state,
                                    snap,
                                    &probe_req,
                                    has_grammar,
                                    msgs,
                                )
                            },
                        );
                    }
                    if did_compact_conv {
                        publish_snapshot(&asst_msg, true);
                        checkpoint_turn_conversation(
                            &state.conversation_store,
                            &mut conv,
                            asst_index,
                            &asst_msg,
                        )
                        .await;
                    }
                }
            }
        }

        let mut req_payload = base_payload.clone();
        if let Some(obj) = req_payload.as_object_mut() {
            obj.insert("messages".into(), Value::Array(live_messages.clone()));
            if round > 0 || prior_rounds_count > 0 {
                obj.remove("reset_session");
            }
            if !active_tools.is_empty() {
                obj.insert("tools".into(), Value::Array(active_tools.clone()));
            }
            let loop_recovery_active = halt_reason == Some("loop_guard")
                || blocked_dup_rounds > 0
                || total_blocked_dup_rounds >= 2
                || repeated_reasoning_streak > 0
                || consecutive_failed_rounds >= 2;
            if loop_recovery_active {
                let streak = if halt_reason == Some("loop_guard")
                    || blocked_dup_rounds >= 2
                    || total_blocked_dup_rounds >= 3
                    || repeated_reasoning_streak >= 2
                {
                    2u64
                } else {
                    1u64
                };
                obj.insert("antiloop_streak".into(), json!(streak));
            }
            if (blocked_dup_rounds > 0
                || total_blocked_dup_rounds >= 2
                || repeated_reasoning_streak > 0)
                && !force_synthesis
            {
                let cap = if blocked_dup_rounds >= 2 || repeated_reasoning_streak >= 2 {
                    768i64
                } else {
                    1024i64
                };
                let cur_tb = obj
                    .get("thinking_budget_tokens")
                    .and_then(Value::as_i64)
                    .unwrap_or(0);
                let thinking_off = obj.get("enable_thinking").and_then(Value::as_bool)
                    == Some(false)
                    || obj
                        .get("reasoning_effort")
                        .and_then(Value::as_str)
                        .is_some_and(|s| {
                            matches!(s.trim().to_ascii_lowercase().as_str(), "off" | "none")
                        });
                if !thinking_off && (cur_tb <= 0 || cur_tb > cap) {
                    obj.insert("thinking_budget_tokens".into(), json!(cap));
                }
            }
            if force_synthesis {
                // Keep `tools` intact in `<｜System｜>` so the KV prefix hits 100% cache, while
                // stopping before any `<｜DSML｜` / `<tool_call>` block so prose summarizes cleanly.
                inject_tool_call_stop_sequences(obj);
            }
        }

        let base_reasoning_for_round = last_clean_reasoning.clone();
        let base_think_ms_for_round = accum_think_ms;
        let mut round_think_t0: Option<Instant> = None;
        let mut round_has_reasoning = false;
        let mut streamed_content = String::new();
        let mut streamed_reasoning = base_reasoning_for_round.clone();

        let round_res = execute_single_agent_model_round(
            &state,
            &req_payload,
            &headers,
            &active.cancel,
            |delta| match delta {
                ParsedDelta::Reasoning(r) => {
                    let t0 = *round_think_t0.get_or_insert_with(Instant::now);
                    if !round_has_reasoning
                        && !streamed_reasoning.is_empty()
                        && !streamed_reasoning.ends_with('\n')
                    {
                        streamed_reasoning.push_str("\n\n");
                    }
                    round_has_reasoning = true;
                    streamed_reasoning.push_str(r);
                    let cur_ms = base_think_ms_for_round + t0.elapsed().as_secs_f64() * 1000.0;
                    let mut snap = active.snapshot.lock().unwrap();
                    snap["reasoning"] = Value::String(streamed_reasoning.clone());
                    snap["think_ms"] = json!(cur_ms);
                    drop(snap);
                    let _ = active.events_tx.send(
                        json!({
                            "type": "delta",
                            "asst_index": asst_index,
                            "reasoning_delta": r,
                            "think_ms": cur_ms,
                        })
                        .to_string(),
                    );
                }
                ParsedDelta::Content(c) => {
                    streamed_content.push_str(c);
                    let cur_ms = match round_think_t0 {
                        Some(t0) => base_think_ms_for_round + t0.elapsed().as_secs_f64() * 1000.0,
                        None => base_think_ms_for_round,
                    };
                    let mut snap = active.snapshot.lock().unwrap();
                    snap["content"] = Value::String(streamed_content.clone());
                    snap["think_ms"] = json!(cur_ms);
                    drop(snap);
                    let _ = active.events_tx.send(
                        json!({
                            "type": "delta",
                            "asst_index": asst_index,
                            "content_delta": c,
                            "think_ms": cur_ms,
                        })
                        .to_string(),
                    );
                }
                ParsedDelta::ToolCall(_) => {}
            },
        )
        .await;

        let mut out = match round_res {
            Ok(o) => o,
            Err(err_msg) => {
                if let Some(t0) = round_think_t0 {
                    accum_think_ms = base_think_ms_for_round + t0.elapsed().as_secs_f64() * 1000.0;
                    asst_msg["think_ms"] = json!(accum_think_ms);
                }
                let preserved_reasoning = if !streamed_reasoning.trim().is_empty() {
                    streamed_reasoning
                } else {
                    last_clean_reasoning
                };
                asst_msg["reasoning"] = Value::String(preserved_reasoning);
                if asst_msg
                    .get("content")
                    .and_then(Value::as_str)
                    .is_none_or(|s| s.trim().is_empty())
                    && !streamed_content.trim().is_empty()
                {
                    asst_msg["content"] = Value::String(streamed_content);
                }
                asst_msg["incomplete"] = Value::Bool(true);
                asst_msg["in_progress"] = Value::Bool(false);
                if err_msg != "__TURN_ABORTED__" && !active.cancel.load(Ordering::Acquire) {
                    // Store error in dedicated `error` field — NEVER inside `content`!
                    asst_msg["error"] = Value::String(err_msg);
                }
                break;
            }
        };

        if let Some(t0) = round_think_t0 {
            accum_think_ms = base_think_ms_for_round + t0.elapsed().as_secs_f64() * 1000.0;
        }
        if !out.reasoning.is_empty() {
            let (clean_r, _) = sanitize_reasoning_text(&out.reasoning);
            out.reasoning = clean_r;
            if !last_clean_reasoning.is_empty() && !last_clean_reasoning.ends_with('\n') {
                last_clean_reasoning.push_str("\n\n");
            }
            last_clean_reasoning.push_str(&out.reasoning);
        }
        let round_pt = out
            .usage
            .get("prompt_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        if round_pt > 0 {
            asst_msg["usage"] = out.usage;
            asst_msg["stats"] = out.stats;
        }
        asst_msg["model"] = Value::String(out.model);
        asst_msg["reasoning"] = Value::String(last_clean_reasoning.clone());
        asst_msg["think_ms"] = json!(accum_think_ms);

        // Defense-in-depth recovery: if any malformed DSML/XML tool markup slipped into
        // `out.content` without producing `out.tool_calls`, re-parse `out.content` and strip any
        // unclosed DSML fragments so raw `</｜DSML｜ calls>` tags never land in `assistant.content`.
        if out.tool_calls.is_empty() && !force_synthesis && out.content.contains("｜DSML｜") {
            let reparsed = Dsv41StreamParser::parse_full(
                &out.content,
                false,
                &active_tools,
                (round as u64).wrapping_add(10_000),
            );
            if !reparsed.tool_calls.is_empty() {
                out.content = reparsed.content;
                out.tool_calls = reparsed
                    .tool_calls
                    .iter()
                    .map(tool_call_to_openai_json)
                    .collect();
            } else {
                let (cleaned_c, did_strip) = strip_leaked_tool_call_markup(&out.content);
                if did_strip {
                    out.content = cleaned_c;
                }
            }
        }

        if let Some((r_head, r_tail)) = reasoning_boundary_fingerprints(&out.reasoning) {
            let matches_prior = recent_reasoning_sigs
                .iter()
                .any(|&(ph, pt)| ph == r_head || pt == r_tail);
            if matches_prior {
                repeated_reasoning_streak += 1;
            } else {
                repeated_reasoning_streak = 0;
            }
            if recent_reasoning_sigs.len() >= 8 {
                recent_reasoning_sigs.pop_front();
            }
            recent_reasoning_sigs.push_back((r_head, r_tail));
        }

        let has_any_tool_calls = !out.tool_calls.is_empty();

        if !force_synthesis && !has_any_tool_calls && out.truncated_tool_call {
            if truncated_tool_recoveries < 3 && tool_rounds_executed < max_rounds {
                truncated_tool_recoveries += 1;
                live_messages.push(json!({
                    "role": "assistant",
                    "content": "[Previous tool call truncated before closing tag; no tool was executed.]",
                }));
                live_messages.push(json!({
                    "role": "user",
                    "content": "[AI-RIG RECOVERY: Your previous tool call was cut off before its closing tag (due to token limit or repetitive lines), so NO tool was executed. Re-issue the tool call cleanly now with complete closing tags and concise, non-repetitive content.]"
                }));
                publish_snapshot(&asst_msg, true);
                continue;
            }
            halt_reason = Some("truncated_tool_call");
        }

        if !force_synthesis
            && !has_any_tool_calls
            && out.content.trim().is_empty()
            && !out.reasoning.trim().is_empty()
            && halt_reason.is_none()
        {
            if empty_post_think_recoveries < 2 && tool_rounds_executed < max_rounds {
                empty_post_think_recoveries += 1;
                live_messages.push(json!({
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": out.reasoning,
                }));
                live_messages.push(json!({
                    "role": "user",
                    "content": "[AI-RIG CONTINUATION: Your previous step ended after <think> without invoking a tool or writing a visible reply. Invoke the next tool call now to continue executing the task autonomously, or write your complete final response if the task is finished.]"
                }));
                publish_snapshot(&asst_msg, true);
                continue;
            }
            halt_reason = Some("empty_response");
        }

        if force_synthesis || !has_any_tool_calls {
            let was_halted_early = force_synthesis || halt_reason.is_some();
            let (clean_out_content, _) = strip_leaked_tool_call_markup(&out.content);
            let final_content = if was_halted_early {
                let steps_slice = asst_msg
                    .get("tool_steps")
                    .and_then(Value::as_array)
                    .map_or(&[][..], Vec::as_slice);
                synthesize_halted_turn_fallback(
                    halt_reason,
                    &clean_out_content,
                    out.stopped_on_tool_call,
                    !out.tool_calls.is_empty(),
                    steps_slice,
                )
            } else {
                clean_out_content
            };
            asst_msg["content"] = Value::String(final_content);
            asst_msg["tool_calls"] = json!([]);
            asst_msg["incomplete"] = Value::Bool(was_halted_early);
            if !was_halted_early && !out.reasoning.is_empty() {
                asst_msg["final_reasoning"] = Value::String(out.reasoning);
            } else if let Some(obj) = asst_msg.as_object_mut() {
                obj.remove("final_reasoning");
            }
            if let Some(reason) = halt_reason {
                asst_msg["halt_reason"] = Value::String(reason.into());
            } else if let Some(obj) = asst_msg.as_object_mut() {
                obj.remove("halt_reason");
            }
            asst_msg["in_progress"] = Value::Bool(false);
            asst_msg.as_object_mut().map(|o| o.remove("error"));
            break;
        }
        empty_post_think_recoveries = 0;
        truncated_tool_recoveries = 0;

        let normalized_calls: Vec<Value> = out
            .tool_calls
            .iter()
            .enumerate()
            .map(|(ci, tc)| {
                let id = tc
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("call_{}_{}", round + 1, ci));
                let raw_name = tc
                    .pointer("/function/name")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let clean_name = raw_name.strip_prefix("tools.").unwrap_or(raw_name);
                let args_str = match tc.pointer("/function/arguments") {
                    Some(Value::String(s)) => s.clone(),
                    Some(other) => other.to_string(),
                    None => "{}".into(),
                };
                json!({
                    "id": id,
                    "type": "function",
                    "function": {
                        "name": clean_name,
                        "arguments": args_str,
                    }
                })
            })
            .collect();

        let mut round_results: Vec<Value> = Vec::with_capacity(normalized_calls.len());
        let mut round_blocked_dup_count = 0usize;
        let mut round_had_any_success = false;
        let mut round_had_browser_probe_issue = false;
        let mut round_thrash_file: Option<(String, usize)> = None;

        for tc in &normalized_calls {
            if active.cancel.load(Ordering::Acquire) {
                break;
            }
            let call_id = tc["id"].as_str().unwrap_or("call").to_owned();
            let tool_name = tc["function"]["name"].as_str().unwrap_or("").to_owned();
            let args_raw = tc["function"]["arguments"].as_str().unwrap_or("{}").to_owned();
            let parsed_args: Value =
                serde_json::from_str(&args_raw).unwrap_or_else(|_| json!({ "raw": args_raw }));
            let call_sig = canonical_server_tool_sig(&tool_name, &parsed_args);

            let current_round_num = prior_rounds_count + tool_rounds_executed + 1;
            let running_step = json!({
                "id": call_id,
                "name": tool_name,
                "round": current_round_num,
                "arguments_raw": args_raw,
                "arguments": parsed_args,
                "status": "running",
                "output": "",
                "duration_ms": 0,
                "truncated": false,
            });
            if !asst_msg.get("tool_steps").is_some_and(Value::is_array) {
                asst_msg["tool_steps"] = json!([]);
            }
            let step_idx = {
                let arr = asst_msg["tool_steps"].as_array_mut().unwrap();
                arr.push(running_step);
                arr.len() - 1
            };
            publish_snapshot(&asst_msg, true);

            let (step_status, exec_out, dur_ms, truncated, meta_opt) =
                if recent_tool_sigs.iter().any(|s| s == &call_sig) {
                    round_blocked_dup_count += 1;
                    let msg = format!(
                        "[AI-RIG LOOP GUARD] Blocked duplicate '{tool_name}' call with identical arguments. Do NOT repeat the same reasoning preamble or call '{tool_name}' with these arguments again — synthesize directly from the outputs already in context, or invoke a different tool/target."
                    );
                    ("error", msg, 0u64, false, None)
                } else if executable_names.contains(&tool_name) || tool_name.starts_with("mcp__") {
                    let res = state
                        .tool_registry
                        .execute_tool_in_cwd(&tool_name, &parsed_args, turn_cwd.as_deref())
                        .await;
                    if tool_name == "bash" {
                        let cmd_str = parsed_args
                            .get("command")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        let blocked_browser = res
                            .metadata
                            .as_ref()
                            .and_then(|m| m.get("blocked_adhoc_browser_probe"))
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        let browser_hint = res
                            .metadata
                            .as_ref()
                            .and_then(|m| m.get("recovery_hint"))
                            .and_then(Value::as_str)
                            .is_some_and(|h| h.contains("web_browse"));
                        if is_adhoc_browser_probe_bash(cmd_str) || blocked_browser || (!res.ok && browser_hint) {
                            round_had_browser_probe_issue = true;
                        }
                    }
                    if res.ok {
                        round_had_any_success = true;
                        if tool_name == "web_browse" {
                            browser_probe_streak = 0;
                        }
                        if is_state_mutating_tool_call(&tool_name, &parsed_args) {
                            if let Some(raw_target) =
                                extract_mutation_target_path(&tool_name, &parsed_args)
                            {
                                let norm_target = {
                                    let trimmed_t =
                                        raw_target.trim_start_matches("./").to_owned();
                                    if std::path::Path::new(&trimmed_t).is_relative()
                                        && let Some(ref cwd) = turn_cwd
                                    {
                                        std::path::Path::new(cwd)
                                            .join(&trimmed_t)
                                            .to_string_lossy()
                                            .into_owned()
                                    } else {
                                        trimmed_t
                                    }
                                };
                                if is_ephemeral_tmp_path(&norm_target) {
                                    recent_tool_sigs.clear();
                                } else {
                                    let m_count = {
                                        let entry = file_mutation_counts
                                            .entry(norm_target.clone())
                                            .or_insert(0);
                                        *entry += 1;
                                        *entry
                                    };
                                    if m_count <= 3 {
                                        recent_tool_sigs.clear();
                                        total_blocked_dup_rounds = 0;
                                        repeated_reasoning_streak = 0;
                                    } else {
                                        let drop_n = recent_tool_sigs.len() / 2;
                                        for _ in 0..drop_n {
                                            recent_tool_sigs.pop_front();
                                        }
                                        if round_thrash_file
                                            .as_ref()
                                            .is_none_or(|(_, prev_c)| m_count >= *prev_c)
                                        {
                                            round_thrash_file = Some((norm_target, m_count));
                                        }
                                    }
                                }
                            } else {
                                recent_tool_sigs.clear();
                                if file_mutation_counts.values().copied().max().unwrap_or(0) < 4 {
                                    total_blocked_dup_rounds = 0;
                                    repeated_reasoning_streak = 0;
                                }
                            }
                        }
                        if recent_tool_sigs.len() >= RECENT_DUP_TOOL_WINDOW {
                            recent_tool_sigs.pop_front();
                        }
                        recent_tool_sigs.push_back(call_sig);
                        if tool_name == "tool_search"
                            && let Some(defs) = res
                                .metadata
                                .as_ref()
                                .and_then(|m| m.get("loaded_definitions"))
                                .and_then(Value::as_array)
                        {
                            for def in defs {
                                if let Some(fn_name) =
                                    def.pointer("/function/name").and_then(Value::as_str)
                                {
                                    executable_names.insert(fn_name.to_owned());
                                    if !loaded_mcp_tools.iter().any(|d| {
                                        d.pointer("/function/name").and_then(Value::as_str)
                                            == Some(fn_name)
                                    }) {
                                        loaded_mcp_tools.push(def.clone());
                                    }
                                    if !active_tools.iter().any(|d| {
                                        d.pointer("/function/name").and_then(Value::as_str)
                                            == Some(fn_name)
                                    }) {
                                        active_tools.push(def.clone());
                                    }
                                }
                            }
                        }
                    }
                    (
                        if res.ok { "ok" } else { "error" },
                        res.output,
                        res.duration_ms,
                        res.truncated,
                        res.metadata,
                    )
                } else {
                    (
                        "error",
                        format!("Tool '{tool_name}' is not registered on the server."),
                        0u64,
                        false,
                        None,
                    )
                };

            if let Some(arr) = asst_msg["tool_steps"].as_array_mut()
                && let Some(slot) = arr.get_mut(step_idx)
            {
                slot["status"] = Value::String(step_status.into());
                slot["output"] = Value::String(exec_out.clone());
                slot["duration_ms"] = json!(dur_ms);
                slot["truncated"] = Value::Bool(truncated);
                if let Some(m) = meta_opt {
                    slot["metadata"] = m;
                }
            }
            round_results.push(json!({
                "tool_call_id": call_id,
                "name": tool_name,
                "content": exec_out,
            }));
            publish_snapshot(&asst_msg, true);
            checkpoint_turn_conversation(&state.conversation_store, &mut conv, asst_index, &asst_msg)
                .await;
        }

        if active.cancel.load(Ordering::Acquire) {
            asst_msg["incomplete"] = Value::Bool(true);
            asst_msg["in_progress"] = Value::Bool(false);
            break;
        }

        tool_rounds_executed += 1;
        if round_blocked_dup_count > 0 {
            total_blocked_dup_rounds += 1;
        }
        blocked_dup_rounds = advance_blocked_dup_rounds(
            blocked_dup_rounds,
            normalized_calls.len(),
            round_blocked_dup_count,
            round_had_any_success,
        );
        if !round_had_any_success {
            consecutive_failed_rounds += 1;
        } else {
            consecutive_failed_rounds = 0;
        }
        if round_had_browser_probe_issue {
            browser_probe_streak += 1;
        } else if round_had_any_success {
            browser_probe_streak = 0;
        }

        let same_file_thrash_halt = round_thrash_file.as_ref().is_some_and(|(_, cnt)| {
            *cnt >= 10
                || (*cnt >= 7 && (total_blocked_dup_rounds >= 2 || repeated_reasoning_streak >= 2))
        });
        let mut ephemeral_last_tool_suffix = String::new();
        if !round_results.is_empty() {
            if browser_probe_streak >= 2 && tool_rounds_executed < max_rounds {
                ephemeral_last_tool_suffix.push_str(
                    "\n\n[AI-RIG AGENT GUARD: Repeated ad-hoc Chromium/Xvfb bash probes failed. Stop writing `/tmp/*.mjs` CDP bash scripts immediately. Call `web_browse` (`wait_ms: 6000`, `wait_for_selector`, `evaluate`) or synthesize your answer from the evidence already gathered.]",
                );
            } else if consecutive_failed_rounds >= 4 && tool_rounds_executed < max_rounds {
                ephemeral_last_tool_suffix.push_str(
                    "\n\n[AI-RIG AGENT GUARD: 4 consecutive tool rounds failed without recovery. Diagnose the root cause and switch approach, or explain the observed external blocker.]",
                );
            } else if !same_file_thrash_halt
                && tool_rounds_executed < max_rounds
                && let Some((ref thrash_path, cnt)) = round_thrash_file
                && (cnt == 5 || cnt == 7)
            {
                ephemeral_last_tool_suffix.push_str(&format!(
                    "\n\n[AI-RIG AGENT GUARD: You have mutated '{thrash_path}' {cnt} times in this turn. Stop piecemeal patching or renaming heredoc delimiters — read the file once if needed, write the complete verified file in one clean call, and compile/test it.]"
                ));
            }
            if tool_rounds_executed >= max_rounds {
                force_synthesis = true;
                halt_reason = Some(if is_unlimited_rounds {
                    "safety_ceiling"
                } else {
                    "max_rounds"
                });
                ephemeral_last_tool_suffix.push_str(&format!(
                    "\n\n[AI-RIG NOTICE: Reached automatic tool round checkpoint ({tool_rounds_executed}/{max_rounds}). Do not invoke any tool on this step; write a concise checkpoint summary of completed actions, current state, and the next action so execution can resume cleanly.]"
                ));
            } else if blocked_dup_rounds >= 3
                || total_blocked_dup_rounds >= 4
                || (repeated_reasoning_streak >= 3 && total_blocked_dup_rounds >= 2)
                || browser_probe_streak >= 3
                || same_file_thrash_halt
            {
                force_synthesis = true;
                halt_reason = Some("loop_guard");
                ephemeral_last_tool_suffix.push_str(
                    "\n\n[AI-RIG NOTICE: Repeated unrecoverable tool loop paused to preserve progress. Do not invoke any tool on this step; write a concise summary of completed work and the exact blocker.]",
                );
            }
        }

        if !asst_msg.get("tool_rounds").is_some_and(Value::is_array) {
            asst_msg["tool_rounds"] = json!([]);
        }
        if let Some(rounds_arr) = asst_msg["tool_rounds"].as_array_mut() {
            rounds_arr.push(json!({
                "reasoning": out.reasoning,
                "content": out.content,
                "tool_calls": normalized_calls,
                "results": round_results,
            }));
        }

        let mut asst_round_msg = json!({
            "role": "assistant",
            "content": out.content,
            "tool_calls": normalized_calls,
        });
        if !out.reasoning.is_empty() {
            asst_round_msg["reasoning_content"] = Value::String(out.reasoning);
        }
        live_messages.push(asst_round_msg);
        let last_rr_idx = round_results.len().saturating_sub(1);
        for (ri, r) in round_results.iter().enumerate() {
            let mut live_tool_content = r
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            if ri == last_rr_idx && !ephemeral_last_tool_suffix.is_empty() {
                live_tool_content.push_str(&ephemeral_last_tool_suffix);
            }
            live_messages.push(json!({
                "role": "tool",
                "tool_call_id": r["tool_call_id"],
                "name": r["name"],
                "content": live_tool_content,
            }));
        }

        asst_msg["content"] = Value::String(String::new());
        asst_msg["tool_calls"] = json!([]);
        publish_snapshot(&asst_msg, true);
        checkpoint_turn_conversation(&state.conversation_store, &mut conv, asst_index, &asst_msg)
            .await;
    }

    asst_msg["in_progress"] = Value::Bool(false);
    checkpoint_turn_conversation(&state.conversation_store, &mut conv, asst_index, &asst_msg).await;
    *active.snapshot.lock().unwrap() = asst_msg.clone();
    active.done.store(true, Ordering::Release);
    let done_pkt = json!({
        "type": "done",
        "asst_index": asst_index,
        "message": asst_msg,
        "loaded_mcp_tools": loaded_mcp_tools,
        "compacted": did_compact_conv,
        "conversation_messages": conv.messages,
    });
    let _ = active.events_tx.send(done_pkt.to_string());
    let mut map = state.active_conv_turns.lock().unwrap();
    if map
        .get(&active.conv_id)
        .is_some_and(|cur| Arc::ptr_eq(cur, &active))
    {
        map.remove(&active.conv_id);
    }
}

async fn stream_active_turn_sse(
    stream: &mut RouterStream,
    active: Arc<ActiveConvTurn>,
) -> std::io::Result<()> {
    const SSE_HEADERS: &[u8] = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache, no-transform\r\nX-Accel-Buffering: no\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
    let mut rx = active.events_tx.subscribe();
    let (mut rd, mut wr) = tokio::io::split(stream);
    let disconnect = wait_client_disconnect_io(&mut rd);
    tokio::pin!(disconnect);

    wr.write_all(SSE_HEADERS).await?;
    let init_done = active.done.load(Ordering::Acquire);
    let init_msg = active.snapshot.lock().unwrap().clone();
    if init_done {
        let done_pkt = json!({
            "type": "done",
            "asst_index": active.asst_index,
            "message": init_msg,
        });
        wr.write_all(format!("data: {done_pkt}\n\ndata: [DONE]\n\n").as_bytes())
            .await?;
        return wr.flush().await;
    }

    let snap_pkt = json!({
        "type": "snapshot",
        "asst_index": active.asst_index,
        "running": true,
        "message": init_msg,
    });
    wr.write_all(format!("data: {snap_pkt}\n\n").as_bytes())
        .await?;
    wr.flush().await?;

    let mut keepalive =
        tokio::time::interval_at(tokio::time::Instant::now() + Duration::from_secs(5), Duration::from_secs(5));
    keepalive.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

    loop {
        tokio::select! {
            biased;
            // Disconnecting the SSE socket (e.g. mobile screen lock) deliberately does NOT
            // cancel `active.cancel` so the background agent turn completes and persists cleanly!
            _ = &mut disconnect => return Ok(()),
            ev = rx.recv() => match ev {
                Ok(pkt_str) => {
                    let is_done = pkt_str.contains("\"type\":\"done\"");
                    wr.write_all(format!("data: {pkt_str}\n\n").as_bytes()).await?;
                    if is_done {
                        wr.write_all(b"data: [DONE]\n\n").await?;
                        return wr.flush().await;
                    }
                    wr.flush().await?;
                    keepalive.reset();
                }
                Err(broadcast::error::RecvError::Lagged(_)) => {
                    let cur_done = active.done.load(Ordering::Acquire);
                    let cur_msg = active.snapshot.lock().unwrap().clone();
                    if cur_done {
                        let done_pkt = json!({
                            "type": "done",
                            "asst_index": active.asst_index,
                            "message": cur_msg,
                        });
                        wr.write_all(format!("data: {done_pkt}\n\ndata: [DONE]\n\n").as_bytes()).await?;
                        return wr.flush().await;
                    }
                    let catchup = json!({
                        "type": "snapshot",
                        "asst_index": active.asst_index,
                        "running": true,
                        "message": cur_msg,
                    });
                    wr.write_all(format!("data: {catchup}\n\n").as_bytes()).await?;
                    wr.flush().await?;
                }
                Err(broadcast::error::RecvError::Closed) => {
                    let cur_msg = active.snapshot.lock().unwrap().clone();
                    let done_pkt = json!({
                        "type": "done",
                        "asst_index": active.asst_index,
                        "message": cur_msg,
                    });
                    wr.write_all(format!("data: {done_pkt}\n\ndata: [DONE]\n\n").as_bytes()).await?;
                    return wr.flush().await;
                }
            },
            _ = keepalive.tick() => {
                if active.done.load(Ordering::Acquire) {
                    let cur_msg = active.snapshot.lock().unwrap().clone();
                    let done_pkt = json!({
                        "type": "done",
                        "asst_index": active.asst_index,
                        "message": cur_msg,
                    });
                    wr.write_all(format!("data: {done_pkt}\n\ndata: [DONE]\n\n").as_bytes()).await?;
                    return wr.flush().await;
                }
                wr.write_all(b": keepalive\n\n").await?;
                wr.flush().await?;
            }
        }
    }
}

async fn handle_start_conversation_turn(
    stream: &mut RouterStream,
    state: Arc<RouterState>,
    cid: String,
    headers: &HashMap<String, String>,
    body: &[u8],
) -> std::io::Result<()> {
    let req: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            return write_http_response(
                stream,
                "400 Bad Request",
                "application/json",
                json!({"error": format!("Invalid JSON: {e}")}).to_string().as_bytes(),
            )
            .await;
        }
    };
    let Some(conv_val) = req.get("conversation") else {
        return write_http_response(
            stream,
            "400 Bad Request",
            "application/json",
            br#"{"error":"Missing 'conversation' record"}"#,
        )
        .await;
    };
    let mut conv: ConversationRecord = match serde_json::from_value(conv_val.clone()) {
        Ok(c) => c,
        Err(e) => {
            return write_http_response(
                stream,
                "400 Bad Request",
                "application/json",
                json!({"error": format!("Invalid conversation record: {e}")})
                    .to_string()
                    .as_bytes(),
            )
            .await;
        }
    };
    conv.id = cid.clone();
    let mut payload = req.get("payload").cloned().unwrap_or_else(|| json!({}));
    let asst_index = req
        .get("asst_index")
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .unwrap_or_else(|| conv.messages.len().saturating_sub(1));
    if conv.messages.is_empty() || asst_index >= conv.messages.len() {
        return write_http_response(
            stream,
            "400 Bad Request",
            "application/json",
            br#"{"error":"Invalid 'asst_index' for conversation messages"}"#,
        )
        .await;
    }

    // Reconcile any server-compacted historical messages on disk before launching the turn so an
    // un-reloaded mobile tab sending stale uncompacted `conversation` / `payload.messages`
    // keeps hitting the compacted VRAM/Radix KV prefix without overflowing `max_ctx`.
    {
        let store_chk = Arc::clone(&state.conversation_store);
        let cid_chk = cid.clone();
        let had_prior_loop_halt = conv.messages[..=asst_index].iter().any(|m| {
            m.get("halt_reason").and_then(Value::as_str) == Some("loop_guard")
                || m.get("tool_rounds")
                    .and_then(Value::as_array)
                    .is_some_and(|rounds| {
                        rounds.iter().any(|r| {
                            r.get("results")
                                .and_then(Value::as_array)
                                .is_some_and(|res| {
                                    !res.is_empty()
                                        && res.iter().all(|tr| {
                                            tr.get("content")
                                                .and_then(Value::as_str)
                                                .is_some_and(|c| c.contains("LOOP GUARD]"))
                                        })
                                })
                        })
                    })
        });
        let restored_compacted = if let Ok(Some(existing)) =
            tokio::task::spawn_blocking(move || store_chk.get(&cid_chk)).await
        {
            preserve_compacted_messages_from_disk(&existing, &mut conv)
        } else {
            false
        };
        if (restored_compacted || had_prior_loop_halt)
            && let Some(p_obj) = payload.as_object_mut()
        {
            p_obj.insert(
                "messages".into(),
                Value::Array(build_api_messages_from_conversation(&conv, asst_index)),
            );
            if had_prior_loop_halt {
                p_obj.insert("reset_session".into(), Value::Bool(true));
            }
        }
    }

    let (max_rounds, is_unlimited_rounds) = resolve_effective_max_tool_rounds(
        req.get("max_tool_rounds").and_then(Value::as_u64),
        state.tool_registry.get_settings().max_tool_rounds,
    );

    let mut init_asst = conv.messages[asst_index].clone();
    init_asst["in_progress"] = Value::Bool(true);
    init_asst["incomplete"] = Value::Bool(false);
    if let Some(obj) = init_asst.as_object_mut() {
        obj.remove("error");
        obj.remove("halt_reason");
    }
    let msg_id = init_asst
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("msg_turn")
        .to_owned();
    conv.messages[asst_index] = init_asst.clone();

    // Persist the user message + in-progress assistant placeholder before starting generation.
    let store = Arc::clone(&state.conversation_store);
    let init_conv = conv.clone();
    if let Err(err) = tokio::task::spawn_blocking(move || store.upsert(init_conv))
        .await
        .map_err(|e| e.to_string())
        .and_then(|r| r)
    {
        return write_http_response(
            stream,
            "400 Bad Request",
            "application/json",
            json!({"error": err}).to_string().as_bytes(),
        )
        .await;
    }

    let (events_tx, _) = broadcast::channel(512);
    let active = Arc::new(ActiveConvTurn {
        conv_id: cid.clone(),
        msg_id,
        asst_index,
        cancel: Arc::new(AtomicBool::new(false)),
        done: AtomicBool::new(false),
        events_tx,
        snapshot: std::sync::Mutex::new(init_asst),
    });

    {
        let mut map = state.active_conv_turns.lock().unwrap();
        if let Some(prev) = map.insert(cid, Arc::clone(&active)) {
            prev.cancel.store(true, Ordering::Release);
        }
    }

    tokio::spawn(run_server_conversation_turn(
        Arc::clone(&state),
        Arc::clone(&active),
        conv,
        payload,
        headers.clone(),
        max_rounds,
        is_unlimited_rounds,
    ));

    stream_active_turn_sse(stream, active).await
}

async fn handle_stream_conversation_turn(
    stream: &mut RouterStream,
    state: Arc<RouterState>,
    cid: String,
) -> std::io::Result<()> {
    let active_opt = state
        .active_conv_turns
        .lock()
        .unwrap()
        .get(&cid)
        .cloned();
    if let Some(active) = active_opt {
        return stream_active_turn_sse(stream, active).await;
    }

    let store = Arc::clone(&state.conversation_store);
    let found = tokio::task::spawn_blocking(move || store.get(&cid))
        .await
        .map_err(|e| std::io::Error::other(e.to_string()))?;
    if let Some(rec) = found {
        const SSE_HEADERS: &[u8] = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache, no-transform\r\nX-Accel-Buffering: no\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
        let pkt = json!({
            "type": "completed",
            "conversation": rec,
        });
        stream.write_all(SSE_HEADERS).await?;
        stream
            .write_all(format!("data: {pkt}\n\ndata: [DONE]\n\n").as_bytes())
            .await?;
        stream.flush().await
    } else {
        write_http_response(
            stream,
            "404 Not Found",
            "application/json",
            br#"{"error":"conversation_not_found"}"#,
        )
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn penalty_tracker_exempts_special_tokens_clamps_counts_and_rolls_window() {
        let sp = SamplingParams {
            presence_penalty: 0.3,
            frequency_penalty: 0.05,
            repetition_penalty: 1.02,
            ..SamplingParams::default()
        };
        let exempt = vec![999, 1000];
        let mut tracker = PenaltyTracker::new(&sp, &[999, 42, 42, 1000], exempt);
        assert!(tracker.active);
        assert!(!tracker.counts.iter().any(|&(id, _)| id == 999 || id == 1000));
        assert_eq!(tracker.counts.iter().find(|&&(id, _)| id == 42).map(|x| x.1), Some(2));

        // Push 20 occurrences of token 42: raw tracks 22, GPU count clamps at PENALTY_MAX_TOKEN_COUNT (6).
        for _ in 0..20 {
            tracker.push(42);
        }
        assert_eq!(
            tracker.counts.iter().find(|&&(id, _)| id == 42).map(|x| x.1),
            Some(PENALTY_MAX_TOKEN_COUNT)
        );
        // Exempt token pushes never enter counts.
        tracker.push(999);
        assert!(!tracker.counts.iter().any(|&(id, _)| id == 999));

        // Evict all 22 copies of token 42 by pushing PENALTY_WINDOW_TOKENS distinct tokens.
        for tok in 2000..(2000 + PENALTY_WINDOW_TOKENS as u32) {
            tracker.push(tok);
        }
        assert!(!tracker.counts.iter().any(|&(id, _)| id == 42));
        assert_eq!(tracker.ring.len(), PENALTY_WINDOW_TOKENS);
    }

    #[test]
    fn repeat_streak_escalation_stays_bounded() {
        let mut sp1 = SamplingParams {
            temperature: 0.4,
            min_p: 0.05,
            presence_penalty: 0.2,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            ..SamplingParams::default()
        };
        apply_repeat_streak_escalation(&mut sp1, 1);
        assert!((sp1.temperature - 0.45).abs() < 1e-6);
        assert!((sp1.presence_penalty - 0.25).abs() < 1e-6);
        assert!((sp1.frequency_penalty - 0.02).abs() < 1e-6);
        assert!((sp1.repetition_penalty - 1.02).abs() < 1e-6);

        let mut sp2 = sp1.clone();
        apply_repeat_streak_escalation(&mut sp2, 2);
        assert!((sp2.temperature - 0.55).abs() < 1e-6);
        assert!((sp2.presence_penalty - 0.35).abs() < 1e-6);
        assert!((sp2.frequency_penalty - 0.04).abs() < 1e-6);
        assert!((sp2.repetition_penalty - 1.03).abs() < 1e-6);
    }

    #[test]
    fn dsv41_thinking_budget_caps_all_effort_tiers() {
        assert_eq!(resolve_dsv41_thinking_budget(Some(2048), Some("minimal"), true, None), 128);
        assert_eq!(resolve_dsv41_thinking_budget(Some(2048), Some("low"), true, None), 384);
        assert_eq!(resolve_dsv41_thinking_budget(Some(4096), Some("medium"), true, None), 640);
        assert_eq!(resolve_dsv41_thinking_budget(Some(8192), Some("high"), true, None), 2560);
        assert_eq!(resolve_dsv41_thinking_budget(None, Some("high"), true, None), 2560);
        assert_eq!(resolve_dsv41_thinking_budget(Some(512), Some("high"), true, None), 512);
        assert_eq!(resolve_dsv41_thinking_budget(Some(16384), Some("xhigh"), true, None), 3072);
        assert_eq!(resolve_dsv41_thinking_budget(Some(16384), Some("max"), true, None), 4096);
        // Explicit AIRIG_DSV41_HIGH_THINK_CAP override & 0 (uncapped) opt-out:
        assert_eq!(resolve_dsv41_thinking_budget(Some(8192), Some("high"), true, Some("2048")), 2048);
        assert_eq!(resolve_dsv41_thinking_budget(Some(8192), Some("high"), true, Some("0")), 8192);
        assert_eq!(resolve_dsv41_thinking_budget(Some(0), Some("high"), true, None), 1);
        assert_eq!(resolve_dsv41_thinking_budget(Some(8192), Some("high"), false, None), 8192);
    }

    #[test]
    fn injects_skill_catalog_into_system_string_and_array_messages() {
        let catalog = Some("<available_skills>\n<skill>demo</skill>\n</available_skills>".to_owned());
        let msgs = vec![json!({"role": "system", "content": "base prompt"})];
        let out = inject_skills_catalog_into_messages(msgs.clone(), catalog.clone());
        let content = out[0]["content"].as_str().unwrap();
        assert!(content.starts_with("base prompt"));
        assert!(content.contains("<available_skills>"));
        assert!(content.contains("demo"));

        let arr_msgs = vec![json!({"role": "system", "content": [{"type": "text", "text": "base"}]})];
        let out_arr = inject_skills_catalog_into_messages(arr_msgs, catalog.clone());
        let arr = out_arr[0]["content"].as_array().unwrap();
        assert_eq!(arr.len(), 2);
        assert!(arr[1]["text"].as_str().unwrap().contains("<available_skills>"));

        let msgs_no_system = vec![json!({"role": "user", "content": "hello"})];
        let out = inject_skills_catalog_into_messages(msgs_no_system, catalog.clone());
        assert_eq!(out[0]["role"], "system");
        assert!(out[0]["content"].as_str().unwrap().contains("<available_skills>"));
        assert_eq!(out.len(), 2);

        let already = vec![json!({"role": "system", "content": "<available_skills>existing</available_skills>"})];
        let out_same = inject_skills_catalog_into_messages(already, catalog);
        assert_eq!(out_same.len(), 1);
        assert_eq!(out_same[0]["content"].as_str().unwrap(), "<available_skills>existing</available_skills>");

        let out_none = inject_skills_catalog_into_messages(msgs.clone(), None);
        assert_eq!(out_none.len(), 1);
        assert_eq!(out_none[0]["content"], "base prompt");
    }

    #[tokio::test]
    async fn expect_100_continue_handshakes_immediately_before_body_upload() {
        let (mut client, mut server) = tokio::io::duplex(64 * 1024);
        let payload = b"{\"prompt\":\"hello expect 100-continue\"}";
        let server_task = tokio::spawn(async move { read_http_request(&mut server).await });

        let req_head = format!(
            "POST /v1/tokenize HTTP/1.1\r\nHost: 127.0.0.1:8091\r\nExpect: 100-continue\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            payload.len()
        );
        client.write_all(req_head.as_bytes()).await.unwrap();
        client.flush().await.unwrap();

        // Client waits for `HTTP/1.1 100 Continue` BEFORE sending a single byte of `payload`.
        let mut interim = [0u8; 64];
        let n = tokio::time::timeout(Duration::from_millis(200), client.read(&mut interim))
            .await
            .expect("server must emit 100 Continue without stalling")
            .unwrap();
        assert_eq!(&interim[..n], b"HTTP/1.1 100 Continue\r\n\r\n");

        client.write_all(payload).await.unwrap();
        client.flush().await.unwrap();

        match server_task.await.unwrap().unwrap() {
            HttpReadResult::Request((method, path, _hdrs, body)) => {
                assert_eq!(method, "POST");
                assert_eq!(path, "/v1/tokenize");
                assert_eq!(body.as_slice(), payload);
            }
            other => panic!("expected parsed HTTP request, got unexpected variant: {}", match other {
                HttpReadResult::BadRequest(r) => r,
                HttpReadResult::PayloadTooLarge(_) => "413",
                HttpReadResult::Eof => "eof",
                HttpReadResult::Request(_) => unreachable!(),
            }),
        }
    }

    #[test]
    fn incremental_stop_scanner_preserves_utf8_boundaries_and_earliest_match() {
        let mut scanner = StopSequenceScanner::new(vec!["</stop>".into(), "END🚀".into()]);
        let mut emitted = String::new();

        // Multi-byte UTF-8 CJK/emoji straddling the holdback window without matching:
        for chunk in ["Hello 世界", "🌍! Partial </st", "ill going ", "now E", "ND🚀after"] {
            let (vis, hit) = scanner.push(chunk);
            emitted.push_str(&vis);
            if hit {
                break;
            }
        }
        emitted.push_str(&scanner.finish());
        assert_eq!(emitted, "Hello 世界🌍! Partial </still going now ");

        // Non-match tail flush must emit the entire held-back suffix intact:
        let mut clean = StopSequenceScanner::new(vec!["STOP_HERE".into()]);
        let mut out2 = String::new();
        for chunk in ["alpha ", "beta 🚀", "STOP_NOPE"] {
            let (vis, hit) = clean.push(chunk);
            assert!(!hit);
            out2.push_str(&vis);
        }
        out2.push_str(&clean.finish());
        assert_eq!(out2, "alpha beta 🚀STOP_NOPE");
    }

    #[test]
    fn adapter_fast_swap_matches_identical_trunk_configs() {
        let base = EngineConfig {
            model_shards: vec![PathBuf::from("/path/to/s1.gguf")],
            mtp_path: Some(PathBuf::from("/path/to/dspark.gguf")),
            mmproj_path: Some(PathBuf::from("/path/to/mmproj.gguf")),
            engram_path: Some(PathBuf::from("/path/to/engram.gguf")),
            expert_rank_path: Some(PathBuf::from("/path/to/rank.bin")),
            adapter_path: Some(PathBuf::from("/path/to/cli_override.safetensors")),
            kv_pages: 16384,
            recr_slots: 2,
            spec_k: 4,
            spec_min_p: 0.0,
            ..EngineConfig::default()
        };
        let m_stock = LocalModelConfig {
            id: "dsv41-stock".into(),
            shards: vec!["/path/to/s1.gguf".into()],
            mtp_path: Some("/path/to/dspark.gguf".into()),
            mmproj_path: Some("/path/to/mmproj.gguf".into()),
            engram_path: Some("/path/to/engram.gguf".into()),
            expert_rank_path: Some("/path/to/rank.bin".into()),
            adapter_path: None,
            kv_pages: Some(16384),
            recr_slots: Some(2),
            spec_k: Some(4),
            spec_min_p: Some(0.0),
            ..LocalModelConfig::default()
        };
        let mut m_ablit = m_stock.clone();
        m_ablit.id = "dsv41-uncensored".into();
        m_ablit.adapter_path = Some("/path/to/dsv41-openuncensored.safetensors".into());

        let cfg_stock = build_engine_config_for_model(&base, &m_stock);
        let cfg_ablit = build_engine_config_for_model(&base, &m_ablit);
        assert_eq!(cfg_stock.adapter_path, None);
        assert_eq!(
            cfg_ablit.adapter_path,
            Some(PathBuf::from("/path/to/dsv41-openuncensored.safetensors"))
        );
        assert!(can_fast_swap_adapter_only(&cfg_stock, &cfg_ablit));
        assert!(can_fast_swap_adapter_only(&cfg_ablit, &cfg_stock));

        let mut cfg_other = cfg_ablit.clone();
        cfg_other.model_shards = vec![PathBuf::from("/path/to/other.gguf")];
        assert!(!can_fast_swap_adapter_only(&cfg_stock, &cfg_other));
    }
}
