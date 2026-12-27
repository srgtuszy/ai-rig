//! Local Speech-to-Text (`POST /v1/audio/transcriptions`, Pure-Rust `WhisperEngine`),
//! Local Text-to-Speech (`POST /v1/audio/speech`), and future-proof Voice Profile / Cloner &
//! Reference Sample Replayer infrastructure (`/v1/audio/voices*`) for AI-Rig Studio.

use airig_gguf::resolve_data_home;
use airig_media::{
    CLONER_REF_SAMPLE_RATE, WhisperEngine, WhisperTranscribeOpts, canonicalize_voice_reference_wav,
    decode_data_uri_or_base64, decode_wav_to_mono_16khz, discover_whisper_model_dir,
};
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::Semaphore;

const MAX_TTS_INPUT_CHARS: usize = 2_400;
const MAX_AUDIO_UPLOAD_BYTES: usize = 32 * 1024 * 1024;
const MAX_VOICE_PROFILES: usize = 256;

fn default_one_f32() -> f32 {
    1.0
}

fn default_fallback_voice() -> String {
    "slt".to_owned()
}

/// Persistent enrolled Voice Profile for zero-shot / fine-tuned neural voice cloning & replay.
/// Stored on disk at `${AIRIG_DATA_DIR:-~/.local/share/ai-rig}/voices/<id>/{profile.json,reference.wav}`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VoiceProfile {
    pub id: String,
    pub name: String,
    pub language: String,
    /// Verbatim transcript of `reference.wav` (auto-transcribed via Pure-Rust Whisper if omitted).
    pub ref_text: String,
    /// Canonical conditioning sample rate (`24,000 Hz` 16-bit mono PCM WAV).
    pub sample_rate: u32,
    pub duration_sec: f32,
    pub rms_dbfs: f32,
    pub sha256: String,
    #[serde(default = "default_fallback_voice")]
    pub fallback_base_voice: String,
    #[serde(default = "default_one_f32")]
    pub speaking_rate: f32,
    /// Optional precomputed speaker latent / codec conditioning file (`speaker.safetensors` / `speaker.bin`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker_embedding_file: Option<String>,
    /// Optional target cloner architecture tag (e.g. `"f5-tts"`, `"cosyvoice2"`, `"gfx1201-flow"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cloner_engine_hint: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    pub created_at: u64,
    pub updated_at: u64,
}

pub struct SpeechSynthesisOutput {
    pub wav_bytes: Vec<u8>,
    pub voice_mode: &'static str, // "cloned" | "base" | "base_fallback"
    pub profile_id: Option<String>,
}

pub struct LocalVoiceProfileStore {
    root_dir: PathBuf,
}

impl LocalVoiceProfileStore {
    pub fn from_env() -> Self {
        let dir = std::env::var("AIRIG_VOICES_DIR")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| resolve_data_home().join("voices"));
        let _ = std::fs::create_dir_all(&dir);
        Self { root_dir: dir }
    }

    pub fn with_dir(root_dir: PathBuf) -> Self {
        let _ = std::fs::create_dir_all(&root_dir);
        Self { root_dir }
    }

    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    pub fn sanitize_id(raw: &str) -> Option<&str> {
        let t = raw.trim();
        if t.len() < 4 || t.len() > 64 || !t.starts_with("voice_") {
            return None;
        }
        if !t
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return None;
        }
        Some(t)
    }

    fn profile_dir(&self, id: &str) -> PathBuf {
        self.root_dir.join(id)
    }

    pub fn reference_wav_path(&self, id: &str) -> Option<PathBuf> {
        let clean = Self::sanitize_id(id)?;
        let p = self.profile_dir(clean).join("reference.wav");
        p.is_file().then_some(p)
    }

    pub fn embedding_path(&self, profile: &VoiceProfile) -> Option<PathBuf> {
        let clean = Self::sanitize_id(&profile.id)?;
        let fname = profile.speaker_embedding_file.as_deref()?;
        if fname.contains('/') || fname.contains('\\') || fname.contains("..") {
            return None;
        }
        let p = self.profile_dir(clean).join(fname);
        p.is_file().then_some(p)
    }

    pub fn list(&self) -> Vec<VoiceProfile> {
        let Ok(rd) = std::fs::read_dir(&self.root_dir) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for entry in rd.flatten() {
            let p = entry.path().join("profile.json");
            if p.is_file()
                && let Ok(raw) = std::fs::read(&p)
                && let Ok(prof) = serde_json::from_slice::<VoiceProfile>(&raw)
            {
                out.push(prof);
            }
        }
        out.sort_by(|a, b| b.updated_at.cmp(&a.updated_at).then_with(|| a.id.cmp(&b.id)));
        out
    }

    pub fn get(&self, id: &str) -> Option<VoiceProfile> {
        let clean = Self::sanitize_id(id)?;
        let raw = std::fs::read(self.profile_dir(clean).join("profile.json")).ok()?;
        serde_json::from_slice(&raw).ok()
    }

    pub fn read_reference_wav(&self, id: &str) -> Result<Vec<u8>, String> {
        let p = self
            .reference_wav_path(id)
            .ok_or_else(|| format!("voice profile '{id}' not found"))?;
        std::fs::read(&p).map_err(|e| format!("read reference WAV: {e}"))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create_profile(
        &self,
        name: &str,
        language: &str,
        ref_text: String,
        canonical_wav_24k: &[u8],
        duration_sec: f32,
        rms_dbfs: f32,
        fallback_base_voice: &str,
        speaking_rate: f32,
        cloner_engine_hint: Option<String>,
        tags: Vec<String>,
    ) -> Result<VoiceProfile, String> {
        if self.list().len() >= MAX_VOICE_PROFILES {
            return Err(format!(
                "maximum voice profiles ({MAX_VOICE_PROFILES}) reached; delete unused profiles first"
            ));
        }
        let now_ms = unix_ms();
        let mut hasher = Sha256::new();
        hasher.update(canonical_wav_24k);
        let digest: [u8; 32] = hasher.finalize().into();
        let sha_hex = hex_lower(&digest);
        let id = format!("voice_{}_{:x}", &sha_hex[..10], now_ms & 0xfffff);

        let dir = self.profile_dir(&id);
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("create voice profile dir '{}': {e}", dir.display()))?;

        let wav_path = dir.join("reference.wav");
        std::fs::write(&wav_path, canonical_wav_24k)
            .map_err(|e| format!("write reference.wav: {e}"))?;

        let clean_name = {
            let t = name.trim();
            if t.is_empty() {
                "Custom Voice".to_owned()
            } else {
                t.chars().take(72).collect()
            }
        };
        let profile = VoiceProfile {
            id: id.clone(),
            name: clean_name,
            language: if language.trim().is_empty() {
                "auto".into()
            } else {
                language.trim().to_ascii_lowercase()
            },
            ref_text: ref_text.trim().to_owned(),
            sample_rate: CLONER_REF_SAMPLE_RATE,
            duration_sec,
            rms_dbfs,
            sha256: sha_hex,
            fallback_base_voice: map_flite_voice(fallback_base_voice).to_owned(),
            speaking_rate: speaking_rate.clamp(0.6, 1.8),
            speaker_embedding_file: None,
            cloner_engine_hint,
            tags,
            created_at: now_ms,
            updated_at: now_ms,
        };

        self.save_profile_meta(&profile)?;
        Ok(profile)
    }

    pub fn attach_speaker_embedding(
        &self,
        id: &str,
        bytes: &[u8],
        ext: &str,
        engine_hint: Option<String>,
    ) -> Result<VoiceProfile, String> {
        let mut prof = self
            .get(id)
            .ok_or_else(|| format!("voice profile '{id}' not found"))?;
        let safe_ext = match ext.trim_start_matches('.').to_ascii_lowercase().as_str() {
            "safetensors" => "safetensors",
            _ => "bin",
        };
        let fname = format!("speaker.{safe_ext}");
        let dst = self.profile_dir(&prof.id).join(&fname);
        std::fs::write(&dst, bytes).map_err(|e| format!("write speaker embedding: {e}"))?;
        prof.speaker_embedding_file = Some(fname);
        if engine_hint.is_some() {
            prof.cloner_engine_hint = engine_hint;
        }
        prof.updated_at = unix_ms();
        self.save_profile_meta(&prof)?;
        Ok(prof)
    }

    fn save_profile_meta(&self, profile: &VoiceProfile) -> Result<(), String> {
        let dir = self.profile_dir(&profile.id);
        let json_bytes = serde_json::to_vec_pretty(profile)
            .map_err(|e| format!("serialize VoiceProfile: {e}"))?;
        let tmp = dir.join("profile.json.tmp");
        let dst = dir.join("profile.json");
        std::fs::write(&tmp, &json_bytes).map_err(|e| format!("write profile.json: {e}"))?;
        std::fs::rename(&tmp, &dst).map_err(|e| format!("commit profile.json: {e}"))?;
        Ok(())
    }

    pub fn delete(&self, id: &str) -> bool {
        let Some(clean) = Self::sanitize_id(id) else {
            return false;
        };
        let dir = self.profile_dir(clean);
        dir.is_dir() && std::fs::remove_dir_all(&dir).is_ok()
    }
}

#[derive(Clone, Debug)]
enum LocalTtsBackend {
    Piper { bin: PathBuf, model: PathBuf },
    Espeak { bin: PathBuf },
    FfmpegFlite { ffmpeg_bin: PathBuf },
    Unavailable,
}

#[derive(Clone, Debug)]
enum VoiceClonerBackend {
    HttpEndpoint { url: String },
    CliCommand { program: PathBuf },
    NoneConfigured,
}

#[derive(Clone, Debug)]
struct AudioCapabilitiesProbe {
    ffmpeg_bin: Option<PathBuf>,
    tts: LocalTtsBackend,
}

fn find_in_path(binary_name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(binary_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn resolve_cloner_backend() -> VoiceClonerBackend {
    if let Ok(url) = std::env::var("AIRIG_VOICE_CLONER_URL") {
        let trimmed = url.trim();
        if !trimmed.is_empty() {
            return VoiceClonerBackend::HttpEndpoint {
                url: trimmed.to_owned(),
            };
        }
    }
    if let Ok(cmd) = std::env::var("AIRIG_VOICE_CLONER_CMD") {
        let trimmed = cmd.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_file() {
                return VoiceClonerBackend::CliCommand { program: p };
            }
            if let Some(found) = find_in_path(trimmed) {
                return VoiceClonerBackend::CliCommand { program: found };
            }
        }
    }
    VoiceClonerBackend::NoneConfigured
}

fn probe_host_audio_tools() -> &'static AudioCapabilitiesProbe {
    static PROBE: OnceLock<AudioCapabilitiesProbe> = OnceLock::new();
    PROBE.get_or_init(|| {
        let ffmpeg_bin = find_in_path("ffmpeg");

        if let Some(piper_bin) = find_in_path("piper") {
            let explicit_model = std::env::var("AIRIG_PIPER_MODEL")
                .ok()
                .map(|s| PathBuf::from(s.trim()))
                .filter(|p| p.is_file());
            let discovered_model = explicit_model.or_else(|| {
                let tts_dir = resolve_data_home().join("tts");
                std::fs::read_dir(tts_dir).ok()?.flatten().find_map(|e| {
                    let p = e.path();
                    (p.extension().and_then(|x| x.to_str()) == Some("onnx")).then_some(p)
                })
            });
            if let Some(model) = discovered_model {
                return AudioCapabilitiesProbe {
                    ffmpeg_bin,
                    tts: LocalTtsBackend::Piper {
                        bin: piper_bin,
                        model,
                    },
                };
            }
        }

        if std::env::var("AIRIG_PREFER_FLITE").ok().as_deref() != Some("1")
            && let Some(espeak_bin) = find_in_path("espeak-ng").or_else(|| find_in_path("espeak"))
        {
            return AudioCapabilitiesProbe {
                ffmpeg_bin,
                tts: LocalTtsBackend::Espeak { bin: espeak_bin },
            };
        }

        if let Some(ref ff) = ffmpeg_bin
            && let Ok(out) = Command::new(ff)
                .args(["-nostdin", "-hide_banner", "-filters"])
                .output()
            && out.status.success()
            && String::from_utf8_lossy(&out.stdout).contains(" flite ")
        {
            return AudioCapabilitiesProbe {
                ffmpeg_bin: Some(ff.clone()),
                tts: LocalTtsBackend::FfmpegFlite {
                    ffmpeg_bin: ff.clone(),
                },
            };
        }

        AudioCapabilitiesProbe {
            ffmpeg_bin,
            tts: LocalTtsBackend::Unavailable,
        }
    })
}

pub struct LocalAudioRuntime {
    whisper_dir: Option<PathBuf>,
    whisper_model_hint: Option<String>,
    whisper_engine: StdMutex<Option<Arc<WhisperEngine>>>,
    pub voice_store: Arc<LocalVoiceProfileStore>,
    stt_sem: Semaphore,
    tts_sem: Semaphore,
    tmp_seq: AtomicU64,
}

impl Default for LocalAudioRuntime {
    fn default() -> Self {
        Self::from_env()
    }
}

impl LocalAudioRuntime {
    pub fn from_env() -> Self {
        Self::with_voice_store(Arc::new(LocalVoiceProfileStore::from_env()))
    }

    pub fn with_voice_store(voice_store: Arc<LocalVoiceProfileStore>) -> Self {
        let whisper_dir = discover_whisper_model_dir();
        let whisper_model_hint = whisper_dir.as_deref().map(infer_dir_model_label);
        Self {
            whisper_dir,
            whisper_model_hint,
            whisper_engine: StdMutex::new(None),
            voice_store,
            stt_sem: Semaphore::new(1),
            tts_sem: Semaphore::new(2),
            tmp_seq: AtomicU64::new(1),
        }
    }

    pub fn builtin_voices_json(&self) -> Vec<Value> {
        let probe = probe_host_audio_tools();
        match &probe.tts {
            LocalTtsBackend::Piper { model, .. } => {
                let name = model
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("piper");
                vec![json!({"id": "piper", "label": format!("Piper ({name})"), "lang": "multi", "kind": "builtin"})]
            }
            LocalTtsBackend::Espeak { .. } => vec![
                json!({"id": "en", "label": "English (eSpeak)", "lang": "en", "kind": "builtin"}),
                json!({"id": "pl", "label": "Polski (eSpeak)", "lang": "pl", "kind": "builtin"}),
                json!({"id": "de", "label": "Deutsch (eSpeak)", "lang": "de", "kind": "builtin"}),
                json!({"id": "es", "label": "Español (eSpeak)", "lang": "es", "kind": "builtin"}),
            ],
            LocalTtsBackend::FfmpegFlite { .. } => vec![
                json!({"id": "slt", "label": "SLT (Crisp Female)", "lang": "en", "kind": "builtin"}),
                json!({"id": "kal16", "label": "KAL16 (Clear Male)", "lang": "en", "kind": "builtin"}),
                json!({"id": "rms", "label": "RMS (Deep Male)", "lang": "en", "kind": "builtin"}),
                json!({"id": "awb", "label": "AWB (Scottish Male)", "lang": "en", "kind": "builtin"}),
            ],
            LocalTtsBackend::Unavailable => Vec::new(),
        }
    }

    pub fn voices_catalog_json(&self) -> Value {
        let builtin = self.builtin_voices_json();
        let profiles = self.voice_store.list();
        let cloner = resolve_cloner_backend();
        json!({
            "object": "list",
            "builtin": builtin,
            "profiles": profiles,
            "cloner_active": !matches!(cloner, VoiceClonerBackend::NoneConfigured),
            "ref_sample_rate": CLONER_REF_SAMPLE_RATE,
        })
    }

    pub fn status_json(&self) -> Value {
        let probe = probe_host_audio_tools();
        let loaded_name = self
            .whisper_engine
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|e| e.model_name().to_owned()));
        let stt_enabled = self.whisper_dir.is_some() || loaded_name.is_some();
        let stt_model = loaded_name
            .clone()
            .or_else(|| self.whisper_model_hint.clone());

        let (base_tts_enabled, tts_backend) = match &probe.tts {
            LocalTtsBackend::Piper { .. } => (true, "piper"),
            LocalTtsBackend::Espeak { .. } => (true, "espeak-ng"),
            LocalTtsBackend::FfmpegFlite { .. } => (true, "flite"),
            LocalTtsBackend::Unavailable => (false, "none"),
        };

        let cloner = resolve_cloner_backend();
        let (cloner_active, cloner_kind) = match cloner {
            VoiceClonerBackend::HttpEndpoint { .. } => (true, "http_endpoint"),
            VoiceClonerBackend::CliCommand { .. } => (true, "cli_command"),
            VoiceClonerBackend::NoneConfigured => (false, "ready_for_plugin"),
        };

        let profiles = self.voice_store.list();
        let mut tts_voices = self.builtin_voices_json();
        for p in &profiles {
            tts_voices.push(json!({
                "id": p.id,
                "label": format!("{} ({:.1}s ref)", p.name, p.duration_sec),
                "lang": p.language,
                "kind": "profile",
            }));
        }

        json!({
            "stt_enabled": stt_enabled,
            "stt_backend": if stt_enabled { "pure_rust_whisper" } else { "none" },
            "stt_model": stt_model,
            "stt_loaded": loaded_name.is_some(),
            "tts_enabled": base_tts_enabled || cloner_active,
            "tts_backend": if cloner_active { cloner_kind } else { tts_backend },
            "tts_voices": tts_voices,
            "voice_cloner": {
                "active": cloner_active,
                "backend": cloner_kind,
                "enrolled_profiles": profiles.len(),
                "ref_sample_rate": CLONER_REF_SAMPLE_RATE,
            },
            "ffmpeg_container_decode": probe.ffmpeg_bin.is_some(),
        })
    }

    fn get_or_load_whisper(&self) -> Result<Arc<WhisperEngine>, String> {
        {
            let guard = self
                .whisper_engine
                .lock()
                .map_err(|_| "Whisper mutex poisoned".to_owned())?;
            if let Some(ref eng) = *guard {
                return Ok(Arc::clone(eng));
            }
        }
        let dir = self
            .whisper_dir
            .clone()
            .or_else(discover_whisper_model_dir)
            .ok_or_else(|| {
                "Local Whisper STT model not found; place faster-whisper-base/small in ~/.cache/huggingface/hub or set AIRIG_WHISPER_DIR".to_owned()
            })?;
        let loaded = Arc::new(
            WhisperEngine::load_from_dir(&dir)
                .map_err(|e| format!("failed to load Whisper model '{}': {e}", dir.display()))?,
        );
        let mut guard = self
            .whisper_engine
            .lock()
            .map_err(|_| "Whisper mutex poisoned".to_owned())?;
        if let Some(ref existing) = *guard {
            return Ok(Arc::clone(existing));
        }
        *guard = Some(Arc::clone(&loaded));
        Ok(loaded)
    }

    /// Enroll a new `VoiceProfile` (`POST /v1/audio/voices`), normalizing the audio into canonical
    /// `24,000 Hz` PCM16 mono `reference.wav` and auto-transcribing `ref_text` via Whisper if omitted.
    pub async fn handle_enroll_voice_profile(
        self: &Arc<Self>,
        headers: &HashMap<String, String>,
        body: &[u8],
    ) -> Result<VoiceProfile, (u16, String)> {
        if body.is_empty() {
            return Err((400, "empty voice enrollment payload".into()));
        }
        if body.len() > MAX_AUDIO_UPLOAD_BYTES {
            return Err((413, "voice sample exceeds 32 MiB limit".into()));
        }
        let enroll = parse_voice_enroll_request(headers, body).map_err(|e| (400, e))?;
        let rt = Arc::clone(self);

        tokio::task::spawn_blocking(move || -> Result<VoiceProfile, (u16, String)> {
            let wav_bytes = ensure_riff_wav_bytes(&enroll.audio_bytes).map_err(|e| (400, e))?;
            let (canon_24k, samples_16k, duration_sec, rms_dbfs) =
                canonicalize_voice_reference_wav(&wav_bytes).map_err(|e| (400, e.to_string()))?;

            let mut ref_text = enroll.ref_text.unwrap_or_default().trim().to_owned();
            let mut lang = enroll
                .language
                .unwrap_or_else(|| "auto".to_owned())
                .trim()
                .to_ascii_lowercase();

            if ref_text.is_empty()
                && let Ok(eng) = rt.get_or_load_whisper()
            {
                let opts = WhisperTranscribeOpts {
                    language: (lang != "auto" && !lang.is_empty()).then(|| lang.clone()),
                    translate_to_english: false,
                };
                if let Ok(tr) = eng.transcribe_samples_16k(&samples_16k, &opts) {
                    ref_text = tr.text;
                    if lang == "auto" || lang.is_empty() {
                        lang = tr.language;
                    }
                }
            }

            rt.voice_store
                .create_profile(
                    &enroll.name,
                    &lang,
                    ref_text,
                    &canon_24k,
                    duration_sec,
                    rms_dbfs,
                    &enroll.fallback_base_voice,
                    enroll.speaking_rate,
                    enroll.cloner_engine_hint,
                    enroll.tags,
                )
                .map_err(|e| (400, e))
        })
        .await
        .map_err(|e| (500, format!("voice enrollment worker failed: {e}")))?
    }

    /// Handle `POST /v1/audio/transcriptions` (multipart/form-data, JSON, or raw `audio/wav`).
    pub async fn handle_transcribe(
        self: &Arc<Self>,
        headers: &HashMap<String, String>,
        query_str: &str,
        body: &[u8],
    ) -> Result<(&'static str, Vec<u8>), (u16, String)> {
        if body.is_empty() {
            return Err((400, "empty audio payload".into()));
        }
        if body.len() > MAX_AUDIO_UPLOAD_BYTES {
            return Err((
                413,
                format!(
                    "audio payload exceeds {} MiB limit",
                    MAX_AUDIO_UPLOAD_BYTES / (1024 * 1024)
                ),
            ));
        }

        let parsed = parse_audio_transcription_request(headers, query_str, body)
            .map_err(|e| (400, e))?;

        let _permit = self
            .stt_sem
            .acquire()
            .await
            .map_err(|_| (503, "audio STT shutting down".to_owned()))?;

        let rt = Arc::clone(self);
        let result = tokio::task::spawn_blocking(move || -> Result<_, String> {
            let samples_16k = decode_any_audio_to_16khz(&parsed.audio_bytes)?;
            let eng = rt.get_or_load_whisper()?;
            let opts = WhisperTranscribeOpts {
                language: parsed.language,
                translate_to_english: parsed.translate,
            };
            eng.transcribe_samples_16k(&samples_16k, &opts)
                .map_err(|e| format!("Whisper transcription error: {e}"))
        })
        .await
        .map_err(|e| (500, format!("audio STT worker panicked: {e}")))?
        .map_err(|e| (400, e))?;

        if parsed.response_format.eq_ignore_ascii_case("text") {
            Ok(("text/plain; charset=utf-8", result.text.into_bytes()))
        } else {
            let payload = json!({
                "text": result.text,
                "language": result.language,
                "duration": result.duration_sec,
                "inference_ms": result.inference_ms,
                "model": result.model_name,
            });
            Ok(("application/json", payload.to_string().into_bytes()))
        }
    }

    /// Handle `POST /v1/audio/speech` returning `audio/wav` (supports built-in voices, enrolled
    /// `voice_<id>` profiles, inline `reference_audio` + `reference_text`, and pluggable voice cloners).
    pub async fn handle_speech(
        self: &Arc<Self>,
        body: &[u8],
    ) -> Result<SpeechSynthesisOutput, (u16, String)> {
        let req: Value = serde_json::from_slice(body)
            .map_err(|e| (400, format!("invalid JSON speech body: {e}")))?;
        let raw_text = req
            .get("input")
            .or_else(|| req.get("text"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let clean_text = sanitize_tts_text(raw_text);
        if clean_text.is_empty() {
            return Err((400, "speech 'input' contains no speakable text".into()));
        }

        let requested_voice = req
            .get("voice")
            .or_else(|| req.get("voice_id"))
            .and_then(Value::as_str)
            .unwrap_or("slt")
            .trim()
            .to_owned();
        let req_speed = req
            .get("speed")
            .and_then(Value::as_f64)
            .unwrap_or(1.0)
            .clamp(0.55, 1.85);
        let req_lang = req
            .get("language")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();

        // Optional inline zero-shot reference audio/text
        let inline_ref_audio = req
            .get("reference_audio")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let inline_ref_text = req
            .get("reference_text")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);

        let _permit = self
            .tts_sem
            .acquire()
            .await
            .map_err(|_| (503, "audio TTS shutting down".to_owned()))?;
        let seq = self.tmp_seq.fetch_add(1, Ordering::Relaxed);
        let store = Arc::clone(&self.voice_store);

        let profile = if requested_voice.starts_with("voice_") {
            store.get(&requested_voice)
        } else {
            None
        };

        // 1. Check if a VoiceClonerBackend is configured and we have either an enrolled profile or inline reference
        let cloner = resolve_cloner_backend();
        if !matches!(cloner, VoiceClonerBackend::NoneConfigured)
            && (profile.is_some() || inline_ref_audio.is_some())
        {
            let cloned_res = run_configured_voice_cloner(
                &cloner,
                &store,
                profile.as_ref(),
                inline_ref_audio.as_deref(),
                inline_ref_text.as_deref(),
                &clean_text,
                &req_lang,
                req_speed,
                seq,
            )
            .await;
            if let Ok(wav_bytes) = cloned_res {
                return Ok(SpeechSynthesisOutput {
                    wav_bytes,
                    voice_mode: "cloned",
                    profile_id: profile.map(|p| p.id),
                });
            }
        }

        // 2. Base local synthesis (or profile fallback while neural cloner plugin is not yet attached)
        let (effective_voice, effective_lang, effective_speed, voice_mode, profile_id) =
            if let Some(p) = profile {
                let l = if !req_lang.is_empty() {
                    req_lang
                } else {
                    p.language.clone()
                };
                (
                    p.fallback_base_voice.clone(),
                    l,
                    (req_speed * (p.speaking_rate as f64)).clamp(0.55, 1.85),
                    "base_fallback",
                    Some(p.id),
                )
            } else {
                let l = if req_lang.is_empty() {
                    "en".to_owned()
                } else {
                    req_lang
                };
                (
                    requested_voice.to_ascii_lowercase(),
                    l,
                    req_speed,
                    "base",
                    None,
                )
            };

        let wav_bytes = tokio::task::spawn_blocking(move || {
            synthesize_local_wav(
                &clean_text,
                &effective_voice,
                &effective_lang,
                effective_speed,
                seq,
            )
        })
        .await
        .map_err(|e| (500, format!("audio TTS worker failed: {e}")))?
        .map_err(|e| (503, e))?;

        Ok(SpeechSynthesisOutput {
            wav_bytes,
            voice_mode,
            profile_id,
        })
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_configured_voice_cloner(
    cloner: &VoiceClonerBackend,
    store: &LocalVoiceProfileStore,
    profile: Option<&VoiceProfile>,
    inline_ref_audio: Option<&str>,
    inline_ref_text: Option<&str>,
    text: &str,
    req_lang: &str,
    speed: f64,
    seq: u64,
) -> Result<Vec<u8>, String> {
    let ref_wav_bytes = if let Some(p) = profile {
        store.read_reference_wav(&p.id)?
    } else if let Some(raw_b64) = inline_ref_audio {
        let (_, raw) =
            decode_data_uri_or_base64(raw_b64).map_err(|e| format!("ref audio base64: {e}"))?;
        let wav = ensure_riff_wav_bytes(&raw)?;
        let (canon, _, _, _) =
            canonicalize_voice_reference_wav(&wav).map_err(|e| e.to_string())?;
        canon
    } else {
        return Err("missing reference voice sample".into());
    };

    let ref_text = inline_ref_text
        .map(ToOwned::to_owned)
        .or_else(|| profile.map(|p| p.ref_text.clone()))
        .unwrap_or_default();
    let lang = if !req_lang.is_empty() {
        req_lang.to_owned()
    } else {
        profile
            .map(|p| p.language.clone())
            .unwrap_or_else(|| "en".into())
    };
    let emb_path = profile.and_then(|p| store.embedding_path(p));

    match cloner {
        VoiceClonerBackend::HttpEndpoint { url } => {
            let ref_b64 = base64::engine::general_purpose::STANDARD.encode(&ref_wav_bytes);
            let client = reqwest::Client::builder()
                .timeout(Duration::from_secs(30))
                .build()
                .map_err(|e| format!("cloner HTTP client: {e}"))?;
            let resp = client
                .post(url)
                .json(&json!({
                    "text": text,
                    "input": text,
                    "voice_id": profile.map(|p| p.id.as_str()),
                    "ref_audio_b64": ref_b64,
                    "ref_sample_rate": CLONER_REF_SAMPLE_RATE,
                    "ref_text": ref_text,
                    "speaker_embedding_path": emb_path.as_ref().map(|p| p.to_string_lossy()),
                    "language": lang,
                    "speed": speed,
                    "response_format": "wav",
                }))
                .send()
                .await
                .map_err(|e| format!("cloner HTTP request failed: {e}"))?;
            if !resp.status().is_success() {
                return Err(format!("cloner HTTP {}", resp.status()));
            }
            let bytes = resp
                .bytes()
                .await
                .map_err(|e| format!("cloner HTTP body: {e}"))?;
            Ok(bytes.to_vec())
        }
        VoiceClonerBackend::CliCommand { program } => {
            let prog = program.clone();
            let txt = text.to_owned();
            let voice_id = profile.map(|p| p.id.clone()).unwrap_or_default();
            tokio::task::spawn_blocking(move || {
                let txt_tmp = create_ephemeral_file(txt.as_bytes(), "txt", seq)?;
                let ref_tmp = create_ephemeral_file(&ref_wav_bytes, "ref.wav", seq)?;
                let out_tmp = create_ephemeral_file(&[], "out.wav", seq)?;
                let mut cmd = Command::new(&prog);
                cmd.env("AIRIG_TTS_TEXT_FILE", &txt_tmp.0)
                    .env("AIRIG_TTS_REF_WAV", &ref_tmp.0)
                    .env("AIRIG_TTS_REF_TEXT", &ref_text)
                    .env("AIRIG_TTS_VOICE_ID", &voice_id)
                    .env("AIRIG_TTS_LANGUAGE", &lang)
                    .env("AIRIG_TTS_SPEED", format!("{speed:.3}"))
                    .env("AIRIG_TTS_OUT_WAV", &out_tmp.0);
                if let Some(ref ep) = emb_path {
                    cmd.env("AIRIG_TTS_SPEAKER_EMBEDDING", ep);
                }
                let out = cmd
                    .output()
                    .map_err(|e| format!("spawn AIRIG_VOICE_CLONER_CMD: {e}"))?;
                if !out.status.success() {
                    return Err(format!(
                        "cloner CLI failed: {}",
                        String::from_utf8_lossy(&out.stderr).trim()
                    ));
                }
                let wav = std::fs::read(&out_tmp.0).unwrap_or(out.stdout);
                if wav.len() < 44 {
                    return Err("cloner CLI produced empty WAV output".into());
                }
                Ok(wav)
            })
            .await
            .map_err(|e| format!("cloner CLI join: {e}"))?
        }
        VoiceClonerBackend::NoneConfigured => Err("no voice cloner configured".into()),
    }
}

struct ParsedVoiceEnroll {
    name: String,
    audio_bytes: Vec<u8>,
    ref_text: Option<String>,
    language: Option<String>,
    fallback_base_voice: String,
    speaking_rate: f32,
    cloner_engine_hint: Option<String>,
    tags: Vec<String>,
}

fn parse_voice_enroll_request(
    headers: &HashMap<String, String>,
    body: &[u8],
) -> Result<ParsedVoiceEnroll, String> {
    let ctype = headers
        .get("content-type")
        .map(String::as_str)
        .unwrap_or("");
    let ctype_lc = ctype.to_ascii_lowercase();

    if ctype_lc.starts_with("multipart/form-data") {
        let boundary = extract_boundary(ctype)
            .ok_or_else(|| "multipart/form-data missing boundary".to_owned())?;
        return parse_multipart_voice_enroll(body, &boundary);
    }

    let v: Value =
        serde_json::from_slice(body).map_err(|e| format!("invalid voice enroll JSON: {e}"))?;
    let raw_audio = v
        .get("audio")
        .or_else(|| v.get("reference_audio"))
        .or_else(|| v.get("data"))
        .and_then(Value::as_str)
        .ok_or_else(|| "voice enrollment missing 'audio' / 'reference_audio' base64 field".to_owned())?;
    let (_, audio_bytes) = decode_data_uri_or_base64(raw_audio)
        .map_err(|e| format!("invalid voice sample base64: {e}"))?;
    let name = v
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("Custom Voice")
        .to_owned();
    let ref_text = v
        .get("ref_text")
        .or_else(|| v.get("reference_text"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let language = v
        .get("language")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let fallback_base_voice = v
        .get("fallback_base_voice")
        .and_then(Value::as_str)
        .unwrap_or("slt")
        .to_owned();
    let speaking_rate = v
        .get("speaking_rate")
        .and_then(Value::as_f64)
        .unwrap_or(1.0) as f32;
    let cloner_engine_hint = v
        .get("cloner_engine_hint")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let tags = v
        .get("tags")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(ToOwned::to_owned)
                .collect()
        })
        .unwrap_or_default();
    Ok(ParsedVoiceEnroll {
        name,
        audio_bytes,
        ref_text,
        language,
        fallback_base_voice,
        speaking_rate,
        cloner_engine_hint,
        tags,
    })
}

fn parse_multipart_voice_enroll(body: &[u8], boundary: &str) -> Result<ParsedVoiceEnroll, String> {
    let parts = split_multipart_parts(body, boundary)?;
    let mut audio_bytes: Option<Vec<u8>> = None;
    let mut name = "Custom Voice".to_owned();
    let mut ref_text: Option<String> = None;
    let mut language: Option<String> = None;
    let mut fallback_base_voice = "slt".to_owned();
    let mut speaking_rate = 1.0f32;

    for (field_name, has_filename, payload) in parts {
        match field_name.as_deref() {
            Some("name") => {
                let s = String::from_utf8_lossy(payload).trim().to_owned();
                if !s.is_empty() {
                    name = s;
                }
            }
            Some("ref_text") | Some("reference_text") => {
                let s = String::from_utf8_lossy(payload).trim().to_owned();
                if !s.is_empty() {
                    ref_text = Some(s);
                }
            }
            Some("language") => {
                let s = String::from_utf8_lossy(payload).trim().to_owned();
                if !s.is_empty() {
                    language = Some(s);
                }
            }
            Some("fallback_base_voice") => {
                let s = String::from_utf8_lossy(payload).trim().to_owned();
                if !s.is_empty() {
                    fallback_base_voice = s;
                }
            }
            Some("speaking_rate") => {
                if let Ok(v) = String::from_utf8_lossy(payload).trim().parse::<f32>() {
                    speaking_rate = v;
                }
            }
            Some("file") | Some("audio") | Some("reference_audio") => {
                audio_bytes = Some(payload.to_vec());
            }
            _ if has_filename && audio_bytes.is_none() => {
                audio_bytes = Some(payload.to_vec());
            }
            _ => {}
        }
    }

    let audio_bytes =
        audio_bytes.ok_or_else(|| "multipart voice enroll missing 'file' audio sample".to_owned())?;
    Ok(ParsedVoiceEnroll {
        name,
        audio_bytes,
        ref_text,
        language,
        fallback_base_voice,
        speaking_rate,
        cloner_engine_hint: None,
        tags: Vec::new(),
    })
}

struct ParsedAudioReq {
    audio_bytes: Vec<u8>,
    language: Option<String>,
    translate: bool,
    response_format: String,
}

fn parse_query_field<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == key
            && !v.is_empty()
        {
            return Some(v);
        }
    }
    None
}

fn parse_audio_transcription_request(
    headers: &HashMap<String, String>,
    query_str: &str,
    body: &[u8],
) -> Result<ParsedAudioReq, String> {
    let ctype = headers
        .get("content-type")
        .map(String::as_str)
        .unwrap_or("");
    let ctype_lc = ctype.to_ascii_lowercase();

    if ctype_lc.starts_with("multipart/form-data") {
        let boundary = extract_boundary(ctype)
            .ok_or_else(|| "multipart/form-data missing boundary".to_owned())?;
        return parse_multipart_audio(body, &boundary);
    }

    if ctype_lc.starts_with("application/json") || (ctype.is_empty() && body.first() == Some(&b'{'))
    {
        let v: Value =
            serde_json::from_slice(body).map_err(|e| format!("invalid audio JSON: {e}"))?;
        let raw_b64 = v
            .get("audio")
            .or_else(|| v.get("file_data"))
            .or_else(|| v.get("data"))
            .and_then(Value::as_str)
            .ok_or_else(|| "JSON audio request missing 'audio' base64 field".to_owned())?;
        let (_, audio_bytes) = decode_data_uri_or_base64(raw_b64)
            .map_err(|e| format!("invalid audio base64: {e}"))?;
        let language = v
            .get("language")
            .and_then(Value::as_str)
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        let translate = v
            .get("translate")
            .and_then(Value::as_bool)
            .unwrap_or(false)
            || v.get("task").and_then(Value::as_str) == Some("translate");
        let response_format = v
            .get("response_format")
            .and_then(Value::as_str)
            .unwrap_or("json")
            .to_owned();
        return Ok(ParsedAudioReq {
            audio_bytes,
            language,
            translate,
            response_format,
        });
    }

    let language = headers
        .get("x-audio-language")
        .map(|s| s.trim().to_owned())
        .or_else(|| parse_query_field(query_str, "language").map(ToOwned::to_owned))
        .filter(|s| !s.is_empty());
    let translate = headers
        .get("x-audio-translate")
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        || parse_query_field(query_str, "translate") == Some("true");
    let response_format = parse_query_field(query_str, "response_format")
        .unwrap_or("json")
        .to_owned();
    Ok(ParsedAudioReq {
        audio_bytes: body.to_vec(),
        language,
        translate,
        response_format,
    })
}

fn extract_boundary(content_type: &str) -> Option<String> {
    for part in content_type.split(';').skip(1) {
        if let Some((k, v)) = part.trim().split_once('=')
            && k.trim().eq_ignore_ascii_case("boundary")
        {
            let b = v.trim().trim_matches('"').trim_matches('\'');
            if !b.is_empty() {
                return Some(b.to_owned());
            }
        }
    }
    None
}

fn split_multipart_parts<'a>(
    body: &'a [u8],
    boundary: &str,
) -> Result<Vec<(Option<String>, bool, &'a [u8])>, String> {
    let delim = format!("--{boundary}");
    let delim_b = delim.as_bytes();
    let mut positions = Vec::new();
    let mut i = 0usize;
    while i + delim_b.len() <= body.len() {
        if &body[i..i + delim_b.len()] == delim_b
            && (i == 0 || (i >= 2 && &body[i - 2..i] == b"\r\n") || body[i - 1] == b'\n')
        {
            positions.push(i);
            i += delim_b.len();
        } else {
            i += 1;
        }
    }
    if positions.len() < 2 {
        return Err("malformed multipart/form-data upload".into());
    }

    let mut out = Vec::new();
    for w in positions.windows(2) {
        let mut start = w[0] + delim_b.len();
        if body.get(start..start + 2) == Some(b"--") {
            break;
        }
        if body.get(start..start + 2) == Some(b"\r\n") {
            start += 2;
        } else if body.get(start) == Some(&b'\n') {
            start += 1;
        }
        let mut end = w[1];
        if end >= 2 && &body[end - 2..end] == b"\r\n" {
            end -= 2;
        } else if end >= 1 && body[end - 1] == b'\n' {
            end -= 1;
        }
        if start >= end {
            continue;
        }
        let part = &body[start..end];
        let (hdr_end, sep_len) = if let Some(p) = part.windows(4).position(|x| x == b"\r\n\r\n") {
            (p, 4)
        } else if let Some(p) = part.windows(2).position(|x| x == b"\n\n") {
            (p, 2)
        } else {
            continue;
        };
        let hdr_str = String::from_utf8_lossy(&part[..hdr_end]);
        let payload = &part[hdr_end + sep_len..];

        let mut field_name: Option<String> = None;
        let mut has_filename = false;
        for line in hdr_str.lines() {
            let Some((hk, hv)) = line.split_once(':') else {
                continue;
            };
            if hk.trim().eq_ignore_ascii_case("content-disposition") {
                for attr in hv.trim().split(';').skip(1) {
                    if let Some((ak, av)) = attr.trim().split_once('=') {
                        let ak_lc = ak.trim().to_ascii_lowercase();
                        let val = av.trim().trim_matches('"').trim_matches('\'').to_owned();
                        if ak_lc == "name" {
                            field_name = Some(val);
                        } else if ak_lc == "filename" {
                            has_filename = true;
                        }
                    }
                }
            }
        }
        out.push((field_name, has_filename, payload));
    }
    Ok(out)
}

fn parse_multipart_audio(body: &[u8], boundary: &str) -> Result<ParsedAudioReq, String> {
    let parts = split_multipart_parts(body, boundary)?;
    let mut audio_bytes: Option<Vec<u8>> = None;
    let mut language: Option<String> = None;
    let mut translate = false;
    let mut response_format = "json".to_owned();

    for (field_name, has_filename, payload) in parts {
        match field_name.as_deref() {
            Some("language") => {
                let s = String::from_utf8_lossy(payload).trim().to_owned();
                if !s.is_empty() {
                    language = Some(s);
                }
            }
            Some("response_format") => {
                let s = String::from_utf8_lossy(payload).trim().to_owned();
                if !s.is_empty() {
                    response_format = s;
                }
            }
            Some("translate") | Some("task") => {
                let s = String::from_utf8_lossy(payload).trim().to_ascii_lowercase();
                if s == "true" || s == "1" || s == "translate" {
                    translate = true;
                }
            }
            Some("file") | Some("audio") => {
                audio_bytes = Some(payload.to_vec());
            }
            _ if has_filename && audio_bytes.is_none() => {
                audio_bytes = Some(payload.to_vec());
            }
            _ => {}
        }
    }

    let audio_bytes =
        audio_bytes.ok_or_else(|| "multipart audio upload missing 'file' field".to_owned())?;
    Ok(ParsedAudioReq {
        audio_bytes,
        language,
        translate,
        response_format,
    })
}

fn ensure_riff_wav_bytes(bytes: &[u8]) -> Result<Vec<u8>, String> {
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        return Ok(bytes.to_vec());
    }
    let probe = probe_host_audio_tools();
    let Some(ref ffmpeg) = probe.ffmpeg_bin else {
        return Err(
            "compressed audio container requires WAV PCM16 input (or ffmpeg on host)".into(),
        );
    };
    let mut child = Command::new(ffmpeg)
        .args([
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-ar",
            "24000",
            "-ac",
            "1",
            "-f",
            "wav",
            "pipe:1",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn ffmpeg audio decode: {e}"))?;

    if let Some(mut stdin) = child.stdin.take() {
        let input = bytes.to_vec();
        std::thread::spawn(move || {
            let _ = stdin.write_all(&input);
        });
    }
    let out = child
        .wait_with_output()
        .map_err(|e| format!("wait ffmpeg audio decode: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("ffmpeg audio decode failed: {}", stderr.trim()));
    }
    Ok(out.stdout)
}

fn decode_any_audio_to_16khz(bytes: &[u8]) -> Result<Vec<f32>, String> {
    let wav = ensure_riff_wav_bytes(bytes)?;
    decode_wav_to_mono_16khz(&wav).map_err(|e| e.to_string())
}

pub fn sanitize_tts_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(MAX_TTS_INPUT_CHARS));
    let mut prev_space = true;
    for ch in raw.chars() {
        if out.len() >= MAX_TTS_INPUT_CHARS {
            break;
        }
        if ch.is_control() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
            continue;
        }
        if matches!(ch, '*' | '`' | '#' | '_' | '~') {
            continue;
        }
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out.trim().to_owned()
}

fn map_flite_voice(voice: &str) -> &'static str {
    match voice {
        "rms" | "onyx" | "male_deep" => "rms",
        "kal16" | "kal" | "echo" | "fable" => "kal16",
        "awb" | "ash" => "awb",
        _ => "slt",
    }
}

struct TempEphemeralFile(PathBuf);

impl Drop for TempEphemeralFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn create_ephemeral_file(bytes: &[u8], suffix: &str, seq: u64) -> Result<TempEphemeralFile, String> {
    let base_dir = if Path::new("/dev/shm").is_dir() {
        PathBuf::from("/dev/shm")
    } else {
        std::env::temp_dir()
    };
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or(Duration::ZERO)
        .as_nanos();
    let path = base_dir.join(format!(
        "airig_audio_{}_{}_{}.{}",
        std::process::id(),
        seq,
        nanos,
        suffix
    ));
    std::fs::write(&path, bytes).map_err(|e| format!("write ephemeral audio file: {e}"))?;
    Ok(TempEphemeralFile(path))
}

fn synthesize_local_wav(
    text: &str,
    voice: &str,
    lang: &str,
    speed: f64,
    seq: u64,
) -> Result<Vec<u8>, String> {
    let probe = probe_host_audio_tools();
    match &probe.tts {
        LocalTtsBackend::Piper { bin, model } => {
            let tmp_wav = create_ephemeral_file(&[], "piper.wav", seq)?;
            let length_scale = (1.0 / speed).clamp(0.5, 1.9);
            let mut child = Command::new(bin)
                .arg("--model")
                .arg(model)
                .arg("--length_scale")
                .arg(format!("{length_scale:.3}"))
                .arg("--output_file")
                .arg(&tmp_wav.0)
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .spawn()
                .map_err(|e| format!("spawn piper TTS: {e}"))?;
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(text.as_bytes());
            }
            let out = child
                .wait_with_output()
                .map_err(|e| format!("wait piper TTS: {e}"))?;
            if !out.status.success() {
                return Err(format!(
                    "piper TTS failed: {}",
                    String::from_utf8_lossy(&out.stderr).trim()
                ));
            }
            std::fs::read(&tmp_wav.0).map_err(|e| format!("read piper WAV: {e}"))
        }
        LocalTtsBackend::Espeak { bin } => {
            let wpm = ((175.0 * speed).round() as u32).clamp(90, 340);
            let espeak_voice = if !lang.is_empty() && lang != "auto" {
                lang.split(['-', '_']).next().unwrap_or("en")
            } else if matches!(voice, "pl" | "de" | "es" | "fr" | "en") {
                voice
            } else {
                "en"
            };
            let mut child = Command::new(bin)
                .args(["--stdout", "-s", &wpm.to_string(), "-v", espeak_voice, "--stdin"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .map_err(|e| format!("spawn espeak TTS: {e}"))?;
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(text.as_bytes());
            }
            let out = child
                .wait_with_output()
                .map_err(|e| format!("wait espeak TTS: {e}"))?;
            if !out.status.success() || out.stdout.len() < 44 {
                return Err(format!(
                    "espeak TTS failed: {}",
                    String::from_utf8_lossy(&out.stderr).trim()
                ));
            }
            Ok(out.stdout)
        }
        LocalTtsBackend::FfmpegFlite { ffmpeg_bin } => {
            let tmp = create_ephemeral_file(text.as_bytes(), "txt", seq)?;
            let flite_voice = map_flite_voice(voice);
            let path_str = tmp.0.to_string_lossy();
            let lavfi_spec = format!("flite=textfile={path_str}:voice={flite_voice}");
            let mut cmd = Command::new(ffmpeg_bin);
            cmd.args([
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                &lavfi_spec,
            ]);
            if (speed - 1.0).abs() > 0.02 {
                cmd.args(["-af", &format!("atempo={speed:.3}")]);
            }
            cmd.args(["-ar", "22050", "-ac", "1", "-f", "wav", "pipe:1"]);
            let out = cmd
                .output()
                .map_err(|e| format!("spawn ffmpeg flite TTS: {e}"))?;
            if !out.status.success() || out.stdout.len() < 44 {
                return Err(format!(
                    "flite TTS failed: {}",
                    String::from_utf8_lossy(&out.stderr).trim()
                ));
            }
            Ok(out.stdout)
        }
        LocalTtsBackend::Unavailable => Err(
            "local server TTS unavailable (use browser Web Speech Synthesis or install piper / espeak-ng / ffmpeg-flite)"
                .into(),
        ),
    }
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn infer_dir_model_label(dir: &Path) -> String {
    let s = dir.to_string_lossy();
    for tag in [
        "faster-whisper-large-v3-turbo",
        "faster-whisper-large-v3",
        "faster-whisper-medium",
        "faster-whisper-small.en",
        "faster-whisper-small",
        "faster-whisper-base.en",
        "faster-whisper-base",
        "faster-whisper-tiny.en",
        "faster-whisper-tiny",
    ] {
        if s.contains(tag) {
            return tag.replace("faster-", "");
        }
    }
    dir.file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("whisper")
        .to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn audio_runtime_tts_stt_and_voice_profile_cloner_roundtrip() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "airig_voices_test_{}_{}",
            std::process::id(),
            unix_ms()
        ));
        let store = Arc::new(LocalVoiceProfileStore::with_dir(tmp_dir.clone()));
        let rt = Arc::new(LocalAudioRuntime::with_voice_store(Arc::clone(&store)));
        let st = rt.status_json();
        assert!(st.get("stt_enabled").is_some());
        assert!(st.get("voice_cloner").is_some());

        if st["tts_enabled"].as_bool() == Some(true) {
            let speech_body = br#"{"input":"Testing colons: quotes 'ok' and brackets [live]!","voice":"slt","speed":1.05}"#;
            let synth = rt
                .handle_speech(speech_body)
                .await
                .expect("synthesize WAV via /v1/audio/speech");
            assert_eq!(&synth.wav_bytes[0..4], b"RIFF");
            assert_eq!(&synth.wav_bytes[8..12], b"WAVE");
            assert_eq!(synth.voice_mode, "base");

            // Enroll a custom VoiceProfile from the synthesized WAV (auto-transcribing ref_text via Whisper!)
            let b64 = base64::engine::general_purpose::STANDARD.encode(&synth.wav_bytes);
            let enroll_json = json!({
                "name": "Test Speaker Alpha",
                "audio": b64,
                "fallback_base_voice": "kal16",
                "speaking_rate": 1.02,
                "tags": ["en", "reference"],
            })
            .to_string();
            let headers = HashMap::from([("content-type".into(), "application/json".into())]);
            let profile = rt
                .handle_enroll_voice_profile(&headers, enroll_json.as_bytes())
                .await
                .expect("enroll VoiceProfile");
            assert!(profile.id.starts_with("voice_"));
            assert_eq!(profile.sample_rate, CLONER_REF_SAMPLE_RATE);
            assert!(profile.duration_sec > 1.0);

            // Replay enrolled 24 kHz canonical reference WAV
            let sample_wav = store
                .read_reference_wav(&profile.id)
                .expect("read canonical reference.wav");
            assert_eq!(&sample_wav[0..4], b"RIFF");

            // Attach precomputed speaker embedding (.safetensors) for future cloner pipeline
            let updated = store
                .attach_speaker_embedding(
                    &profile.id,
                    b"MOCK_SPEAKER_LATENTS",
                    "safetensors",
                    Some("f5-tts".into()),
                )
                .expect("attach speaker embedding");
            assert_eq!(
                updated.speaker_embedding_file.as_deref(),
                Some("speaker.safetensors")
            );

            // Synthesize using enrolled VoiceProfile ID
            let prof_speech = json!({
                "input": "Speaking with enrolled voice profile.",
                "voice": profile.id,
            })
            .to_string();
            let prof_out = rt
                .handle_speech(prof_speech.as_bytes())
                .await
                .expect("synthesize with profile");
            assert_eq!(prof_out.voice_mode, "base_fallback");
            assert_eq!(prof_out.profile_id.as_deref(), Some(profile.id.as_str()));

            if st["stt_enabled"].as_bool() == Some(true) {
                println!(
                    "[audio_router_test] auto_ref_text={:?} lang={}",
                    profile.ref_text, profile.language
                );
                assert!(
                    profile.ref_text.to_ascii_lowercase().contains("testing")
                        || profile.ref_text.to_ascii_lowercase().contains("live"),
                    "expected auto-transcribed ref_text, got {:?}",
                    profile.ref_text
                );
            }

            assert!(store.delete(&profile.id));
        }
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
