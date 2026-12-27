//! Pure-Rust, zero-VRAM Whisper Speech-to-Text (`WhisperSpec` CTranslate2 `model.bin` v6 `mmap` +
//! x86_64 F16C/AVX2/FMA encoder-decoder). Zero external C++ or Python inference runtimes.

use crate::MediaError;
use crate::audio::{
    WHISPER_N_FRAMES, WHISPER_N_MELS, WHISPER_SAMPLE_RATE, compute_whisper_log_mel_80,
};
use half::f16;
use memmap2::Mmap;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::Instant;

const SOT_TOKEN: u32 = 50258;
const EOT_TOKEN: u32 = 50257;
const TRANSCRIBE_TOKEN: u32 = 50359;
const TRANSLATE_TOKEN: u32 = 50358;
const NO_TIMESTAMPS_TOKEN: u32 = 50363;
const MAX_DECODE_TOKENS: usize = 224;

#[derive(Clone, Debug)]
pub struct WhisperTranscript {
    pub text: String,
    pub language: String,
    pub duration_sec: f32,
    pub inference_ms: u64,
    pub model_name: String,
}

#[derive(Clone, Debug, Default)]
pub struct WhisperTranscribeOpts {
    /// Optional ISO-639-1 language code (`"en"`, `"pl"`, `"de"`, `"es"`, ...). `None` or `"auto"`
    /// runs single-step Whisper language auto-detection across all 99 multilingual tokens.
    pub language: Option<String>,
    /// Translate speech to English (`<|translate|>`) instead of transcribing in source language.
    pub translate_to_english: bool,
}

#[derive(Clone, Copy)]
struct TensorSlice {
    offset: usize,
    len_elems: usize,
    dtype: u8,
}

struct EncoderLayer {
    attn_ln_gamma: TensorSlice,
    attn_ln_beta: TensorSlice,
    attn_qkv_w: TensorSlice,
    attn_qkv_b: TensorSlice,
    attn_out_w: TensorSlice,
    attn_out_b: TensorSlice,
    ffn_ln_gamma: TensorSlice,
    ffn_ln_beta: TensorSlice,
    ffn_0_w: TensorSlice,
    ffn_0_b: TensorSlice,
    ffn_1_w: TensorSlice,
    ffn_1_b: TensorSlice,
}

struct DecoderLayer {
    self_ln_gamma: TensorSlice,
    self_ln_beta: TensorSlice,
    self_qkv_w: TensorSlice,
    self_qkv_b: TensorSlice,
    self_out_w: TensorSlice,
    self_out_b: TensorSlice,
    cross_ln_gamma: TensorSlice,
    cross_ln_beta: TensorSlice,
    cross_q_w: TensorSlice,
    cross_q_b: TensorSlice,
    cross_kv_w: TensorSlice,
    cross_kv_b: TensorSlice,
    cross_out_w: TensorSlice,
    cross_out_b: TensorSlice,
    ffn_ln_gamma: TensorSlice,
    ffn_ln_beta: TensorSlice,
    ffn_0_w: TensorSlice,
    ffn_0_b: TensorSlice,
    ffn_1_w: TensorSlice,
    ffn_1_b: TensorSlice,
}

#[derive(Deserialize)]
struct Ct2WhisperConfig {
    #[serde(default)]
    lang_ids: Vec<u32>,
    #[serde(default)]
    suppress_ids: Vec<u32>,
    #[serde(default)]
    suppress_ids_begin: Vec<u32>,
}

#[derive(Deserialize)]
struct HfTokenizerJson {
    #[serde(default)]
    added_tokens: Vec<HfAddedToken>,
    model: HfTokenizerModel,
}

#[derive(Deserialize)]
struct HfAddedToken {
    id: u32,
    content: String,
}

#[derive(Deserialize)]
struct HfTokenizerModel {
    vocab: HashMap<String, u32>,
}

pub struct WhisperEngine {
    model_name: String,
    model_dir: PathBuf,
    mmap: Mmap,
    d_model: usize,
    d_ff: usize,
    n_heads: usize,
    vocab_size: usize,
    enc_ctx: usize,
    dec_max_pos: usize,
    conv1_w: TensorSlice,
    conv1_b: TensorSlice,
    conv2_w: TensorSlice,
    conv2_b: TensorSlice,
    enc_pos: TensorSlice,
    enc_ln_gamma: TensorSlice,
    enc_ln_beta: TensorSlice,
    enc_layers: Vec<EncoderLayer>,
    dec_emb: TensorSlice,
    dec_pos: TensorSlice,
    dec_ln_gamma: TensorSlice,
    dec_ln_beta: TensorSlice,
    dec_layers: Vec<DecoderLayer>,
    id_to_piece: Vec<String>,
    lang_code_to_id: HashMap<String, u32>,
    id_to_lang_code: HashMap<u32, String>,
    lang_ids: Vec<u32>,
    suppress_ids: Vec<u32>,
    suppress_ids_begin: Vec<u32>,
    byte_decoder: HashMap<char, u8>,
}

/// Discover a local `WhisperSpec` (`faster-whisper-*`) snapshot directory on disk without network I/O.
///
/// Search order:
/// 1. `AIRIG_WHISPER_DIR` environment variable (direct dir or HuggingFace cache repo dir).
/// 2. `${AIRIG_DATA_DIR:-~/.local/share/ai-rig}/whisper`
/// 3. `~/models/whisper*` / `~/models/faster-whisper*`
/// 4. `~/.cache/huggingface/hub/models--Systran--faster-whisper-{base,small,tiny,medium}*`
///    (defaults to `base` for `< 150 ms` real-time CPU latency; set `AIRIG_WHISPER_MODEL=small` to prefer `small`).
pub fn discover_whisper_model_dir() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("AIRIG_WHISPER_DIR") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty()
            && let Some(resolved) = resolve_snapshot_or_dir(Path::new(trimmed))
        {
            return Some(resolved);
        }
    }

    let prefer = std::env::var("AIRIG_WHISPER_MODEL")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "base".to_owned());

    let home = std::env::var_os("HOME").map(PathBuf::from)?;
    let data_dir = std::env::var("AIRIG_DATA_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join(".local/share/ai-rig"));

    for direct in [
        data_dir.join("whisper"),
        data_dir.join(format!("whisper-{prefer}")),
        home.join("models").join(format!("faster-whisper-{prefer}")),
        home.join("models").join("whisper"),
    ] {
        if let Some(p) = resolve_snapshot_or_dir(&direct) {
            return Some(p);
        }
    }

    let hf_hub = std::env::var("HF_HOME")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(|p| PathBuf::from(p).join("hub"))
        .unwrap_or_else(|| home.join(".cache/huggingface/hub"));

    let mut tiers = vec![
        prefer.as_str(),
        "base",
        "base.en",
        "small",
        "small.en",
        "tiny",
        "medium",
    ];
    tiers.dedup();
    for tier in tiers {
        let repo = hf_hub.join(format!("models--Systran--faster-whisper-{tier}"));
        if let Some(p) = resolve_snapshot_or_dir(&repo) {
            return Some(p);
        }
    }
    None
}

fn resolve_snapshot_or_dir(dir: &Path) -> Option<PathBuf> {
    if dir.join("model.bin").is_file() && dir.join("tokenizer.json").is_file() {
        return Some(dir.to_path_buf());
    }
    let snaps = dir.join("snapshots");
    if snaps.is_dir() {
        if let Ok(main_ref) = std::fs::read_to_string(dir.join("refs/main")) {
            let rev = main_ref.trim();
            if !rev.is_empty() {
                let candidate = snaps.join(rev);
                if candidate.join("model.bin").is_file()
                    && candidate.join("tokenizer.json").is_file()
                {
                    return Some(candidate);
                }
            }
        }
        if let Ok(rd) = std::fs::read_dir(&snaps) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.join("model.bin").is_file() && p.join("tokenizer.json").is_file() {
                    return Some(p);
                }
            }
        }
    }
    None
}

fn infer_whisper_display_name(dir: &Path, d_model: usize, n_layers: usize) -> String {
    let full = dir.to_string_lossy();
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
        if full.contains(tag) {
            return tag.replace("faster-", "");
        }
    }
    match (d_model, n_layers) {
        (384, 4) => "whisper-tiny".into(),
        (512, 6) => "whisper-base".into(),
        (768, 12) => "whisper-small".into(),
        (1024, 24) => "whisper-medium".into(),
        (1280, _) => "whisper-large".into(),
        _ => format!("whisper-{d_model}d-{n_layers}l"),
    }
}

fn build_gpt2_byte_decoder() -> HashMap<char, u8> {
    let mut bs: Vec<u8> = (b'!'..=b'~').collect();
    bs.extend(0xA1u8..=0xACu8);
    bs.extend(0xAEu8..=0xFFu8);
    let present: HashSet<u8> = bs.iter().copied().collect();
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !present.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut map = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        if let Some(ch) = char::from_u32(c) {
            map.insert(ch, b);
        }
    }
    map
}

impl WhisperEngine {
    pub fn load_auto() -> Result<Self, MediaError> {
        let dir = discover_whisper_model_dir().ok_or_else(|| {
            MediaError::Unsupported(
                "no local Whisper model found (set AIRIG_WHISPER_DIR or place faster-whisper-base/small in ~/.cache/huggingface/hub)"
                    .into(),
            )
        })?;
        Self::load_from_dir(&dir)
    }

    pub fn load_from_dir(dir: &Path) -> Result<Self, MediaError> {
        let bin_path = dir.join("model.bin");
        let tok_path = dir.join("tokenizer.json");
        let cfg_path = dir.join("config.json");

        let file = File::open(&bin_path).map_err(|e| {
            MediaError::Document(format!("open Whisper '{}': {e}", bin_path.display()))
        })?;
        // SAFETY: Read-only model weights archive; AI-Rig never modifies or truncates model files.
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|e| MediaError::Document(format!("mmap Whisper model.bin: {e}")))?;

        let (tensors, shapes, scalars_i16) = parse_ct2_whisper_archive(&mmap)?;

        let get_t = |name: &str| -> Result<TensorSlice, MediaError> {
            tensors
                .get(name)
                .copied()
                .ok_or_else(|| MediaError::Document(format!("Whisper missing tensor '{name}'")))
        };
        let get_shape = |name: &str| -> Result<&[usize], MediaError> {
            shapes
                .get(name)
                .map(Vec::as_slice)
                .ok_or_else(|| MediaError::Document(format!("Whisper missing shape '{name}'")))
        };

        let conv1_shape = get_shape("encoder/conv1/weight")?;
        if conv1_shape.len() != 3 || conv1_shape[1] != WHISPER_N_MELS || conv1_shape[2] != 3 {
            return Err(MediaError::Unsupported(format!(
                "unsupported Whisper conv1 shape {conv1_shape:?} (expected [D, 80, 3])"
            )));
        }
        let d_model = conv1_shape[0];
        let ffn0_shape = get_shape("encoder/layer_0/ffn/linear_0/weight")?;
        let d_ff = ffn0_shape[0];
        let emb_shape = get_shape("decoder/embeddings/weight")?;
        let vocab_size = emb_shape[0];
        let enc_pos_shape = get_shape("encoder/position_encodings/encodings")?;
        let enc_ctx = enc_pos_shape[0];
        let dec_pos_shape = get_shape("decoder/position_encodings/encodings")?;
        let dec_max_pos = dec_pos_shape[0];

        let n_heads = (*scalars_i16.get("encoder/num_heads").unwrap_or(&8)).max(1) as usize;
        if d_model % n_heads != 0 {
            return Err(MediaError::Document(format!(
                "invalid Whisper d_model={d_model} n_heads={n_heads}"
            )));
        }

        let mut enc_layers = Vec::new();
        for l in 0..64 {
            let probe = format!("encoder/layer_{l}/self_attention/linear_0/weight");
            if !tensors.contains_key(&probe) {
                break;
            }
            enc_layers.push(EncoderLayer {
                attn_ln_gamma: get_t(&format!(
                    "encoder/layer_{l}/self_attention/layer_norm/gamma"
                ))?,
                attn_ln_beta: get_t(&format!("encoder/layer_{l}/self_attention/layer_norm/beta"))?,
                attn_qkv_w: get_t(&probe)?,
                attn_qkv_b: get_t(&format!("encoder/layer_{l}/self_attention/linear_0/bias"))?,
                attn_out_w: get_t(&format!("encoder/layer_{l}/self_attention/linear_1/weight"))?,
                attn_out_b: get_t(&format!("encoder/layer_{l}/self_attention/linear_1/bias"))?,
                ffn_ln_gamma: get_t(&format!("encoder/layer_{l}/ffn/layer_norm/gamma"))?,
                ffn_ln_beta: get_t(&format!("encoder/layer_{l}/ffn/layer_norm/beta"))?,
                ffn_0_w: get_t(&format!("encoder/layer_{l}/ffn/linear_0/weight"))?,
                ffn_0_b: get_t(&format!("encoder/layer_{l}/ffn/linear_0/bias"))?,
                ffn_1_w: get_t(&format!("encoder/layer_{l}/ffn/linear_1/weight"))?,
                ffn_1_b: get_t(&format!("encoder/layer_{l}/ffn/linear_1/bias"))?,
            });
        }

        let mut dec_layers = Vec::new();
        for l in 0..64 {
            let probe = format!("decoder/layer_{l}/self_attention/linear_0/weight");
            if !tensors.contains_key(&probe) {
                break;
            }
            dec_layers.push(DecoderLayer {
                self_ln_gamma: get_t(&format!(
                    "decoder/layer_{l}/self_attention/layer_norm/gamma"
                ))?,
                self_ln_beta: get_t(&format!("decoder/layer_{l}/self_attention/layer_norm/beta"))?,
                self_qkv_w: get_t(&probe)?,
                self_qkv_b: get_t(&format!("decoder/layer_{l}/self_attention/linear_0/bias"))?,
                self_out_w: get_t(&format!("decoder/layer_{l}/self_attention/linear_1/weight"))?,
                self_out_b: get_t(&format!("decoder/layer_{l}/self_attention/linear_1/bias"))?,
                cross_ln_gamma: get_t(&format!("decoder/layer_{l}/attention/layer_norm/gamma"))?,
                cross_ln_beta: get_t(&format!("decoder/layer_{l}/attention/layer_norm/beta"))?,
                cross_q_w: get_t(&format!("decoder/layer_{l}/attention/linear_0/weight"))?,
                cross_q_b: get_t(&format!("decoder/layer_{l}/attention/linear_0/bias"))?,
                cross_kv_w: get_t(&format!("decoder/layer_{l}/attention/linear_1/weight"))?,
                cross_kv_b: get_t(&format!("decoder/layer_{l}/attention/linear_1/bias"))?,
                cross_out_w: get_t(&format!("decoder/layer_{l}/attention/linear_2/weight"))?,
                cross_out_b: get_t(&format!("decoder/layer_{l}/attention/linear_2/bias"))?,
                ffn_ln_gamma: get_t(&format!("decoder/layer_{l}/ffn/layer_norm/gamma"))?,
                ffn_ln_beta: get_t(&format!("decoder/layer_{l}/ffn/layer_norm/beta"))?,
                ffn_0_w: get_t(&format!("decoder/layer_{l}/ffn/linear_0/weight"))?,
                ffn_0_b: get_t(&format!("decoder/layer_{l}/ffn/linear_0/bias"))?,
                ffn_1_w: get_t(&format!("decoder/layer_{l}/ffn/linear_1/weight"))?,
                ffn_1_b: get_t(&format!("decoder/layer_{l}/ffn/linear_1/bias"))?,
            });
        }

        if enc_layers.is_empty() || dec_layers.is_empty() {
            return Err(MediaError::Document(
                "Whisper archive missing encoder/decoder layers".into(),
            ));
        }

        let tok_raw = std::fs::read(&tok_path)
            .map_err(|e| MediaError::Document(format!("read tokenizer.json: {e}")))?;
        let tok_json: HfTokenizerJson = serde_json::from_slice(&tok_raw)
            .map_err(|e| MediaError::Document(format!("parse tokenizer.json: {e}")))?;

        let mut id_to_piece = vec![String::new(); vocab_size.max(51866)];
        for (piece, id) in tok_json.model.vocab {
            if (id as usize) < id_to_piece.len() {
                id_to_piece[id as usize] = piece;
            }
        }
        let mut lang_code_to_id = HashMap::new();
        let mut id_to_lang_code = HashMap::new();
        for added in tok_json.added_tokens {
            if (added.id as usize) < id_to_piece.len() {
                id_to_piece[added.id as usize] = added.content.clone();
            }
            if let Some(code) = added
                .content
                .strip_prefix("<|")
                .and_then(|s| s.strip_suffix("|>"))
                && (2..=4).contains(&code.len())
                && code.bytes().all(|b| b.is_ascii_lowercase())
            {
                lang_code_to_id.insert(code.to_owned(), added.id);
                id_to_lang_code.insert(added.id, code.to_owned());
            }
        }

        let cfg: Ct2WhisperConfig = std::fs::read(&cfg_path)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or(Ct2WhisperConfig {
                lang_ids: (50259..=50357).collect(),
                suppress_ids: Vec::new(),
                suppress_ids_begin: vec![220, EOT_TOKEN],
            });

        let model_name = infer_whisper_display_name(dir, d_model, enc_layers.len());
        Ok(Self {
            model_name,
            model_dir: dir.to_path_buf(),
            mmap,
            d_model,
            d_ff,
            n_heads,
            vocab_size,
            enc_ctx,
            dec_max_pos,
            conv1_w: get_t("encoder/conv1/weight")?,
            conv1_b: get_t("encoder/conv1/bias")?,
            conv2_w: get_t("encoder/conv2/weight")?,
            conv2_b: get_t("encoder/conv2/bias")?,
            enc_pos: get_t("encoder/position_encodings/encodings")?,
            enc_ln_gamma: get_t("encoder/layer_norm/gamma")?,
            enc_ln_beta: get_t("encoder/layer_norm/beta")?,
            enc_layers,
            dec_emb: get_t("decoder/embeddings/weight")?,
            dec_pos: get_t("decoder/position_encodings/encodings")?,
            dec_ln_gamma: get_t("decoder/layer_norm/gamma")?,
            dec_ln_beta: get_t("decoder/layer_norm/beta")?,
            dec_layers,
            id_to_piece,
            lang_code_to_id,
            id_to_lang_code,
            lang_ids: cfg.lang_ids,
            suppress_ids: cfg.suppress_ids,
            suppress_ids_begin: cfg.suppress_ids_begin,
            byte_decoder: build_gpt2_byte_decoder(),
        })
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    #[inline]
    fn tensor_bytes(&self, s: TensorSlice) -> &[u8] {
        let elem_bytes = match s.dtype {
            0 => 4,
            4 => 2,
            2 => 2,
            _ => 1,
        };
        &self.mmap[s.offset..s.offset + s.len_elems * elem_bytes]
    }

    fn tensor_to_f32(&self, s: TensorSlice) -> Vec<f32> {
        let raw = self.tensor_bytes(s);
        let mut out = vec![0.0f32; s.len_elems];
        match s.dtype {
            4 => cvt_f16_bytes_to_f32(raw, &mut out),
            0 => {
                for (i, dst) in out.iter_mut().enumerate() {
                    let off = i * 4;
                    *dst =
                        f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                }
            }
            _ => {}
        }
        out
    }

    /// Linear layer `Y[m, n] = sum_k X[m, k] * W[n, k] + B[n]` where `X` is `[m_rows, k_cols]`
    /// `f32` and `W` is `[n_rows, k_cols]` stored in `f16` (`dtype=4`) or `f32` (`dtype=0`).
    fn linear_into(
        &self,
        x: &[f32],
        m_rows: usize,
        k_cols: usize,
        w_slice: TensorSlice,
        b_slice: Option<TensorSlice>,
        out: &mut [f32],
        n_rows: usize,
    ) {
        debug_assert_eq!(x.len(), m_rows * k_cols);
        debug_assert_eq!(out.len(), m_rows * n_rows);
        debug_assert_eq!(w_slice.len_elems, n_rows * k_cols);
        let w_raw = self.tensor_bytes(w_slice);
        let bias = b_slice.map(|b| self.tensor_to_f32(b));
        let bias_ref = bias.as_deref();

        // Parallelize large encoder / vocab GEMMs across up to 4 scoped OS threads (leaves room for
        // main engine & avoids spawning overhead on single-token small GEMMs).
        let total_macs = m_rows * n_rows * k_cols;
        if total_macs >= 8_000_000 && m_rows >= 4 {
            let n_workers = 4usize.min(m_rows);
            let rows_per = m_rows.div_ceil(n_workers);
            std::thread::scope(|scope| {
                for (chunk_idx, out_chunk) in out.chunks_mut(rows_per * n_rows).enumerate() {
                    let r_start = chunk_idx * rows_per;
                    let r_cnt = out_chunk.len() / n_rows;
                    let x_chunk = &x[r_start * k_cols..(r_start + r_cnt) * k_cols];
                    scope.spawn(move || {
                        gemm_x_wt(
                            x_chunk,
                            r_cnt,
                            k_cols,
                            w_raw,
                            w_slice.dtype,
                            bias_ref,
                            out_chunk,
                            n_rows,
                        );
                    });
                }
            });
        } else if total_macs >= 12_000_000 && m_rows == 1 && n_rows >= 4096 {
            // Parallelize 51,865-row vocabulary projection across 4 workers.
            let n_workers = 4usize;
            let cols_per = n_rows.div_ceil(n_workers);
            std::thread::scope(|scope| {
                for (chunk_idx, out_chunk) in out.chunks_mut(cols_per).enumerate() {
                    let n_start = chunk_idx * cols_per;
                    let n_cnt = out_chunk.len();
                    let elem_sz = if w_slice.dtype == 4 { 2 } else { 4 };
                    let w_sub = &w_raw
                        [n_start * k_cols * elem_sz..(n_start + n_cnt) * k_cols * elem_sz];
                    let b_sub = bias_ref.map(|b| &b[n_start..n_start + n_cnt]);
                    scope.spawn(move || {
                        gemm_x_wt(x, 1, k_cols, w_sub, w_slice.dtype, b_sub, out_chunk, n_cnt);
                    });
                }
            });
        } else {
            gemm_x_wt(
                x,
                m_rows,
                k_cols,
                w_raw,
                w_slice.dtype,
                bias_ref,
                out,
                n_rows,
            );
        }
    }

    /// Transcribe mono `16,000 Hz` `[-1.0, 1.0]` audio samples (`<= 30 s` per chunk; longer clips
    /// are automatically segmented into 28-second windows and joined).
    pub fn transcribe_samples_16k(
        &self,
        samples_16k: &[f32],
        opts: &WhisperTranscribeOpts,
    ) -> Result<WhisperTranscript, MediaError> {
        let t0 = Instant::now();
        let duration_sec = (samples_16k.len() as f32) / (WHISPER_SAMPLE_RATE as f32);

        // Fast energy silence gate (< -56 dBFS RMS -> empty speech, skip 84 GFLOPs).
        if samples_16k.len() < 800 {
            return Ok(WhisperTranscript {
                text: String::new(),
                language: opts
                    .language
                    .clone()
                    .unwrap_or_else(|| "en".to_owned()),
                duration_sec,
                inference_ms: 0,
                model_name: self.model_name.clone(),
            });
        }
        let energy_sum: f32 = samples_16k.iter().map(|&x| x * x).sum();
        let rms = (energy_sum / (samples_16k.len() as f32)).sqrt();
        if rms < 0.0008 {
            return Ok(WhisperTranscript {
                text: String::new(),
                language: opts
                    .language
                    .clone()
                    .unwrap_or_else(|| "en".to_owned()),
                duration_sec,
                inference_ms: t0.elapsed().as_millis() as u64,
                model_name: self.model_name.clone(),
            });
        }

        let window_samples = 28 * (WHISPER_SAMPLE_RATE as usize);
        let mut pieces = Vec::new();
        let mut detected_lang = String::new();
        let mut offset = 0usize;
        while offset < samples_16k.len() {
            let end = (offset + 30 * (WHISPER_SAMPLE_RATE as usize)).min(samples_16k.len());
            let (seg_text, seg_lang) = self.transcribe_single_30s(&samples_16k[offset..end], opts)?;
            if detected_lang.is_empty() {
                detected_lang = seg_lang;
            }
            let trimmed = seg_text.trim();
            if !trimmed.is_empty() {
                pieces.push(trimmed.to_owned());
            }
            if end == samples_16k.len() {
                break;
            }
            offset += window_samples;
        }

        Ok(WhisperTranscript {
            text: pieces.join(" "),
            language: if detected_lang.is_empty() {
                "en".into()
            } else {
                detected_lang
            },
            duration_sec,
            inference_ms: t0.elapsed().as_millis() as u64,
            model_name: self.model_name.clone(),
        })
    }

    fn transcribe_single_30s(
        &self,
        samples_16k: &[f32],
        opts: &WhisperTranscribeOpts,
    ) -> Result<(String, String), MediaError> {
        let mel = compute_whisper_log_mel_80(samples_16k);
        let enc_out = self.forward_encoder(&mel);

        // Precompute cross-attention K and V `[enc_ctx, d_model]` per decoder layer once.
        let d = self.d_model;
        let t_enc = self.enc_ctx;
        let n_dec = self.dec_layers.len();
        let mut cross_k = vec![vec![0.0f32; t_enc * d]; n_dec];
        let mut cross_v = vec![vec![0.0f32; t_enc * d]; n_dec];
        let mut kv_buf = vec![0.0f32; t_enc * 2 * d];
        for (l, layer) in self.dec_layers.iter().enumerate() {
            self.linear_into(
                &enc_out,
                t_enc,
                d,
                layer.cross_kv_w,
                Some(layer.cross_kv_b),
                &mut kv_buf,
                2 * d,
            );
            for t in 0..t_enc {
                let src = &kv_buf[t * 2 * d..(t + 1) * 2 * d];
                cross_k[l][t * d..(t + 1) * d].copy_from_slice(&src[..d]);
                cross_v[l][t * d..(t + 1) * d].copy_from_slice(&src[d..]);
            }
        }

        let mut self_k_cache = vec![vec![0.0f32; self.dec_max_pos * d]; n_dec];
        let mut self_v_cache = vec![vec![0.0f32; self.dec_max_pos * d]; n_dec];
        let mut cur_pos = 0usize;
        let mut logits = vec![0.0f32; self.vocab_size];

        // Resolve language token (explicit hint or 1-step Whisper auto-detection).
        let is_english_only = self.vocab_size <= 51864 || self.lang_ids.is_empty();
        let requested_lang = opts
            .language
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty() && s != "auto");
        let requested_short = requested_lang
            .as_deref()
            .map(|s| s.split(['-', '_']).next().unwrap_or(s));

        let mut prompt_tokens = Vec::with_capacity(4);
        let lang_code: String;

        if is_english_only {
            prompt_tokens.push(SOT_TOKEN);
            prompt_tokens.push(50362); // <|notimestamps|> in .en models
            lang_code = "en".into();
        } else if let Some(lang_id) =
            requested_short.and_then(|c| self.lang_code_to_id.get(c).copied())
        {
            lang_code = requested_short.unwrap_or("en").to_owned();
            prompt_tokens.push(SOT_TOKEN);
            prompt_tokens.push(lang_id);
            prompt_tokens.push(if opts.translate_to_english {
                TRANSLATE_TOKEN
            } else {
                TRANSCRIBE_TOKEN
            });
            prompt_tokens.push(NO_TIMESTAMPS_TOKEN);
        } else {
            // Auto-detect language from SOT logits across `lang_ids`.
            self.forward_decoder_step(
                SOT_TOKEN,
                cur_pos,
                &mut self_k_cache,
                &mut self_v_cache,
                &cross_k,
                &cross_v,
                Some(&mut logits),
            );
            cur_pos += 1;
            let mut best_lang = 50259u32; // <|en|>
            let mut best_score = f32::NEG_INFINITY;
            for &lid in &self.lang_ids {
                if (lid as usize) < logits.len() && logits[lid as usize] > best_score {
                    best_score = logits[lid as usize];
                    best_lang = lid;
                }
            }
            lang_code = self
                .id_to_lang_code
                .get(&best_lang)
                .cloned()
                .unwrap_or_else(|| "en".to_owned());
            prompt_tokens.push(best_lang);
            prompt_tokens.push(if opts.translate_to_english {
                TRANSLATE_TOKEN
            } else {
                TRANSCRIBE_TOKEN
            });
            prompt_tokens.push(NO_TIMESTAMPS_TOKEN);
        }

        for (pi, &tok) in prompt_tokens.iter().enumerate() {
            let need_logits = pi + 1 == prompt_tokens.len();
            self.forward_decoder_step(
                tok,
                cur_pos,
                &mut self_k_cache,
                &mut self_v_cache,
                &cross_k,
                &cross_v,
                if need_logits { Some(&mut logits) } else { None },
            );
            cur_pos += 1;
        }

        let mut generated: Vec<u32> = Vec::with_capacity(64);
        for step in 0..MAX_DECODE_TOKENS {
            if cur_pos >= self.dec_max_pos {
                break;
            }
            if step == 0 {
                for &sid in &self.suppress_ids_begin {
                    if (sid as usize) < logits.len() {
                        logits[sid as usize] = f32::NEG_INFINITY;
                    }
                }
            }
            for &sid in &self.suppress_ids {
                if (sid as usize) < logits.len() {
                    logits[sid as usize] = f32::NEG_INFINITY;
                }
            }
            // Suppress all control/timestamp tokens above EOT (`50258..vocab_size`).
            for v in logits.iter_mut().skip(SOT_TOKEN as usize) {
                *v = f32::NEG_INFINITY;
            }

            let mut next_tok = EOT_TOKEN;
            let mut best = f32::NEG_INFINITY;
            for (idx, &val) in logits.iter().enumerate() {
                if val > best {
                    best = val;
                    next_tok = idx as u32;
                }
            }
            if next_tok == EOT_TOKEN {
                break;
            }
            generated.push(next_tok);

            // Guard against silent/noise repetition loops (4 identical consecutive tokens or
            // 3 consecutive identical 3-grams).
            let g_len = generated.len();
            if g_len >= 5 && generated[g_len - 5..].iter().all(|&t| t == next_tok) {
                generated.truncate(g_len - 4);
                break;
            }
            if g_len >= 9
                && generated[g_len - 3..] == generated[g_len - 6..g_len - 3]
                && generated[g_len - 3..] == generated[g_len - 9..g_len - 6]
            {
                generated.truncate(g_len - 6);
                break;
            }

            self.forward_decoder_step(
                next_tok,
                cur_pos,
                &mut self_k_cache,
                &mut self_v_cache,
                &cross_k,
                &cross_v,
                Some(&mut logits),
            );
            cur_pos += 1;
        }

        let text = self.decode_bpe_tokens(&generated);
        Ok((text, lang_code))
    }

    fn forward_encoder(&self, mel_80x3000: &[f32]) -> Vec<f32> {
        let d = self.d_model;
        let ff = self.d_ff;
        let t_mel = WHISPER_N_FRAMES; // 3000
        let t_enc = self.enc_ctx; // 1500

        // Conv1: [80, 3000] -> [3000, D] (kernel=3, pad=1, stride=1) + exact ERF GELU.
        // Weight layout in CTranslate2: [D, 80, 3].
        let conv1_w = self.tensor_to_f32(self.conv1_w);
        let conv1_b = self.tensor_to_f32(self.conv1_b);
        let mut c1_time_major = vec![0.0f32; t_mel * d];
        for t in 0..t_mel {
            let out_row = &mut c1_time_major[t * d..(t + 1) * d];
            out_row.copy_from_slice(&conv1_b);
            for k in 0..3usize {
                let src_t = (t + k) as isize - 1;
                if src_t < 0 || (src_t as usize) >= t_mel {
                    continue;
                }
                let st = src_t as usize;
                for ic in 0..WHISPER_N_MELS {
                    let x_val = mel_80x3000[ic * t_mel + st];
                    if x_val == 0.0 {
                        continue;
                    }
                    let w_off = ic * 3 + k;
                    for oc in 0..d {
                        out_row[oc] += x_val * conv1_w[oc * (WHISPER_N_MELS * 3) + w_off];
                    }
                }
            }
            for v in out_row.iter_mut() {
                *v = gelu_erf(*v);
            }
        }

        // Conv2: [3000, D] -> [1500, D] (kernel=3, pad=1, stride=2) + GELU + position_encodings.
        // Weight layout in CTranslate2: [D, D, 3]. Transpose to `[3, D_in, D_out]` or `[D_out, 3*D_in]` GEMM!
        let conv2_w_raw = self.tensor_to_f32(self.conv2_w);
        // Pack `[D_out, D_in, 3]` into `[D_out, 3 * D_in]` (`k_tap * D_in + ic`) and gather
        // `[1500, 3 * D_in]` patch matrix so Conv2 executes as a single fast cache-friendly GEMM!
        let mut conv2_w_mat = vec![0.0f32; d * (3 * d)];
        for oc in 0..d {
            for ic in 0..d {
                for k in 0..3 {
                    conv2_w_mat[oc * (3 * d) + k * d + ic] = conv2_w_raw[(oc * d + ic) * 3 + k];
                }
            }
        }
        let mut conv2_patches = vec![0.0f32; t_enc * (3 * d)];
        for ot in 0..t_enc {
            let center = ot * 2;
            let dst = &mut conv2_patches[ot * (3 * d)..(ot + 1) * (3 * d)];
            for k in 0..3usize {
                let st = (center + k) as isize - 1;
                if st >= 0 && (st as usize) < t_mel {
                    let s = st as usize;
                    dst[k * d..(k + 1) * d].copy_from_slice(&c1_time_major[s * d..(s + 1) * d]);
                }
            }
        }
        let conv2_b = self.tensor_to_f32(self.conv2_b);
        let enc_pos = self.tensor_to_f32(self.enc_pos);
        let mut x = vec![0.0f32; t_enc * d];
        let conv2_w_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(
                conv2_w_mat.as_ptr() as *const u8,
                conv2_w_mat.len() * std::mem::size_of::<f32>(),
            )
        };
        std::thread::scope(|scope| {
            let rows_per = t_enc.div_ceil(4);
            for (ci, out_chunk) in x.chunks_mut(rows_per * d).enumerate() {
                let r0 = ci * rows_per;
                let rc = out_chunk.len() / d;
                let in_chunk = &conv2_patches[r0 * 3 * d..(r0 + rc) * 3 * d];
                let b_ref = conv2_b.as_slice();
                scope.spawn(move || {
                    gemm_x_wt(
                        in_chunk,
                        rc,
                        3 * d,
                        conv2_w_bytes,
                        0,
                        Some(b_ref),
                        out_chunk,
                        d,
                    );
                });
            }
        });
        for i in 0..(t_enc * d) {
            x[i] = gelu_erf(x[i]) + enc_pos[i];
        }

        let mut ln_buf = vec![0.0f32; t_enc * d];
        let mut qkv = vec![0.0f32; t_enc * 3 * d];
        let mut attn_ctx = vec![0.0f32; t_enc * d];
        let mut proj_buf = vec![0.0f32; t_enc * d];
        let mut ffn_mid = vec![0.0f32; t_enc * ff];

        for layer in &self.enc_layers {
            let g1 = self.tensor_to_f32(layer.attn_ln_gamma);
            let b1 = self.tensor_to_f32(layer.attn_ln_beta);
            layer_norm_rows(&x, &g1, &b1, d, &mut ln_buf);

            self.linear_into(
                &ln_buf,
                t_enc,
                d,
                layer.attn_qkv_w,
                Some(layer.attn_qkv_b),
                &mut qkv,
                3 * d,
            );
            multi_head_full_self_attention(&qkv, t_enc, d, self.n_heads, &mut attn_ctx);
            self.linear_into(
                &attn_ctx,
                t_enc,
                d,
                layer.attn_out_w,
                Some(layer.attn_out_b),
                &mut proj_buf,
                d,
            );
            for (dst, &delta) in x.iter_mut().zip(proj_buf.iter()) {
                *dst += delta;
            }

            let g2 = self.tensor_to_f32(layer.ffn_ln_gamma);
            let b2 = self.tensor_to_f32(layer.ffn_ln_beta);
            layer_norm_rows(&x, &g2, &b2, d, &mut ln_buf);
            self.linear_into(
                &ln_buf,
                t_enc,
                d,
                layer.ffn_0_w,
                Some(layer.ffn_0_b),
                &mut ffn_mid,
                ff,
            );
            for v in &mut ffn_mid {
                *v = gelu_erf(*v);
            }
            self.linear_into(
                &ffn_mid,
                t_enc,
                ff,
                layer.ffn_1_w,
                Some(layer.ffn_1_b),
                &mut proj_buf,
                d,
            );
            for (dst, &delta) in x.iter_mut().zip(proj_buf.iter()) {
                *dst += delta;
            }
        }

        let gf = self.tensor_to_f32(self.enc_ln_gamma);
        let bf = self.tensor_to_f32(self.enc_ln_beta);
        layer_norm_rows(&x, &gf, &bf, d, &mut ln_buf);
        ln_buf
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_decoder_step(
        &self,
        token_id: u32,
        pos: usize,
        self_k_cache: &mut [Vec<f32>],
        self_v_cache: &mut [Vec<f32>],
        cross_k: &[Vec<f32>],
        cross_v: &[Vec<f32>],
        logits_out: Option<&mut [f32]>,
    ) {
        let d = self.d_model;
        let ff = self.d_ff;
        let hd = d / self.n_heads;
        let scale = 1.0f32 / (hd as f32).sqrt();

        // Gather token embedding + positional encoding (`[d]`).
        let mut x = vec![0.0f32; d];
        read_tensor_row_f32(
            self.tensor_bytes(self.dec_emb),
            self.dec_emb.dtype,
            token_id as usize,
            d,
            &mut x,
        );
        let mut pos_vec = vec![0.0f32; d];
        read_tensor_row_f32(
            self.tensor_bytes(self.dec_pos),
            self.dec_pos.dtype,
            pos,
            d,
            &mut pos_vec,
        );
        for i in 0..d {
            x[i] += pos_vec[i];
        }

        let mut ln = vec![0.0f32; d];
        let mut qkv = vec![0.0f32; 3 * d];
        let mut q = vec![0.0f32; d];
        let mut ctx = vec![0.0f32; d];
        let mut proj = vec![0.0f32; d];
        let mut ffn_mid = vec![0.0f32; ff];
        let seq_len = pos + 1;
        let mut scores = vec![0.0f32; self.enc_ctx.max(seq_len)];

        for (l, layer) in self.dec_layers.iter().enumerate() {
            // 1. Causal Self-Attention
            let g1 = self.tensor_to_f32(layer.self_ln_gamma);
            let b1 = self.tensor_to_f32(layer.self_ln_beta);
            layer_norm_rows(&x, &g1, &b1, d, &mut ln);
            self.linear_into(
                &ln,
                1,
                d,
                layer.self_qkv_w,
                Some(layer.self_qkv_b),
                &mut qkv,
                3 * d,
            );
            q.copy_from_slice(&qkv[..d]);
            self_k_cache[l][pos * d..(pos + 1) * d].copy_from_slice(&qkv[d..2 * d]);
            self_v_cache[l][pos * d..(pos + 1) * d].copy_from_slice(&qkv[2 * d..3 * d]);

            ctx.fill(0.0);
            for h in 0..self.n_heads {
                let h_off = h * hd;
                let qh = &q[h_off..h_off + hd];
                let sc = &mut scores[..seq_len];
                let mut m_val = f32::NEG_INFINITY;
                for (t, sc_t) in sc.iter_mut().enumerate() {
                    let kh = &self_k_cache[l][t * d + h_off..t * d + h_off + hd];
                    let s = dot_f32_fast(qh, kh) * scale;
                    *sc_t = s;
                    if s > m_val {
                        m_val = s;
                    }
                }
                let mut sum_e = 0.0f32;
                for sc_t in sc.iter_mut() {
                    let e = (*sc_t - m_val).exp();
                    *sc_t = e;
                    sum_e += e;
                }
                let inv_e = 1.0 / sum_e.max(1e-20);
                let out_h = &mut ctx[h_off..h_off + hd];
                for (t, &e) in sc.iter().enumerate() {
                    let p = e * inv_e;
                    let vh = &self_v_cache[l][t * d + h_off..t * d + h_off + hd];
                    for c in 0..hd {
                        out_h[c] += p * vh[c];
                    }
                }
            }
            self.linear_into(
                &ctx,
                1,
                d,
                layer.self_out_w,
                Some(layer.self_out_b),
                &mut proj,
                d,
            );
            for i in 0..d {
                x[i] += proj[i];
            }

            // 2. Encoder-Decoder Cross-Attention
            let g2 = self.tensor_to_f32(layer.cross_ln_gamma);
            let b2 = self.tensor_to_f32(layer.cross_ln_beta);
            layer_norm_rows(&x, &g2, &b2, d, &mut ln);
            self.linear_into(
                &ln,
                1,
                d,
                layer.cross_q_w,
                Some(layer.cross_q_b),
                &mut q,
                d,
            );
            ctx.fill(0.0);
            for h in 0..self.n_heads {
                let h_off = h * hd;
                let qh = &q[h_off..h_off + hd];
                let sc = &mut scores[..self.enc_ctx];
                let mut m_val = f32::NEG_INFINITY;
                for (t, sc_t) in sc.iter_mut().enumerate() {
                    let kh = &cross_k[l][t * d + h_off..t * d + h_off + hd];
                    let s = dot_f32_fast(qh, kh) * scale;
                    *sc_t = s;
                    if s > m_val {
                        m_val = s;
                    }
                }
                let mut sum_e = 0.0f32;
                for sc_t in sc.iter_mut() {
                    let e = (*sc_t - m_val).exp();
                    *sc_t = e;
                    sum_e += e;
                }
                let inv_e = 1.0 / sum_e.max(1e-20);
                let out_h = &mut ctx[h_off..h_off + hd];
                for (t, &e) in sc.iter().enumerate() {
                    let p = e * inv_e;
                    let vh = &cross_v[l][t * d + h_off..t * d + h_off + hd];
                    for c in 0..hd {
                        out_h[c] += p * vh[c];
                    }
                }
            }
            self.linear_into(
                &ctx,
                1,
                d,
                layer.cross_out_w,
                Some(layer.cross_out_b),
                &mut proj,
                d,
            );
            for i in 0..d {
                x[i] += proj[i];
            }

            // 3. FFN
            let g3 = self.tensor_to_f32(layer.ffn_ln_gamma);
            let b3 = self.tensor_to_f32(layer.ffn_ln_beta);
            layer_norm_rows(&x, &g3, &b3, d, &mut ln);
            self.linear_into(
                &ln,
                1,
                d,
                layer.ffn_0_w,
                Some(layer.ffn_0_b),
                &mut ffn_mid,
                ff,
            );
            for v in &mut ffn_mid {
                *v = gelu_erf(*v);
            }
            self.linear_into(
                &ffn_mid,
                1,
                ff,
                layer.ffn_1_w,
                Some(layer.ffn_1_b),
                &mut proj,
                d,
            );
            for i in 0..d {
                x[i] += proj[i];
            }
        }

        if let Some(logits_out) = logits_out {
            let gf = self.tensor_to_f32(self.dec_ln_gamma);
            let bf = self.tensor_to_f32(self.dec_ln_beta);
            layer_norm_rows(&x, &gf, &bf, d, &mut ln);
            self.linear_into(
                &ln,
                1,
                d,
                self.dec_emb,
                None,
                logits_out,
                self.vocab_size,
            );
        }
    }

    fn decode_bpe_tokens(&self, ids: &[u32]) -> String {
        let mut raw_pieces = String::new();
        for &id in ids {
            if id >= EOT_TOKEN {
                continue;
            }
            if let Some(piece) = self.id_to_piece.get(id as usize) {
                raw_pieces.push_str(piece);
            }
        }
        let mut bytes = Vec::with_capacity(raw_pieces.len());
        for ch in raw_pieces.chars() {
            if let Some(&b) = self.byte_decoder.get(&ch) {
                bytes.push(b);
            } else {
                let mut tmp = [0u8; 4];
                bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
            }
        }
        String::from_utf8_lossy(&bytes).trim().to_owned()
    }
}

type ParsedArchive = (
    HashMap<String, TensorSlice>,
    HashMap<String, Vec<usize>>,
    HashMap<String, i16>,
);

fn parse_ct2_whisper_archive(buf: &[u8]) -> Result<ParsedArchive, MediaError> {
    let mut p = 0usize;
    let read_u8 = |p: &mut usize| -> Result<u8, MediaError> {
        if *p + 1 > buf.len() {
            return Err(MediaError::Document("truncated Whisper archive (u8)".into()));
        }
        let v = buf[*p];
        *p += 1;
        Ok(v)
    };
    let read_u16 = |p: &mut usize| -> Result<u16, MediaError> {
        if *p + 2 > buf.len() {
            return Err(MediaError::Document("truncated Whisper archive (u16)".into()));
        }
        let v = u16::from_le_bytes([buf[*p], buf[*p + 1]]);
        *p += 2;
        Ok(v)
    };
    let read_u32 = |p: &mut usize| -> Result<u32, MediaError> {
        if *p + 4 > buf.len() {
            return Err(MediaError::Document("truncated Whisper archive (u32)".into()));
        }
        let v = u32::from_le_bytes([buf[*p], buf[*p + 1], buf[*p + 2], buf[*p + 3]]);
        *p += 4;
        Ok(v)
    };
    let read_str = |p: &mut usize| -> Result<String, MediaError> {
        let len = read_u16(p)? as usize;
        if len == 0 || *p + len > buf.len() {
            return Err(MediaError::Document("invalid string in Whisper archive".into()));
        }
        let s = std::str::from_utf8(&buf[*p..*p + len - 1])
            .map_err(|e| MediaError::Document(format!("Whisper UTF-8 name error: {e}")))?
            .to_owned();
        *p += len;
        Ok(s)
    };

    let binary_version = read_u32(&mut p)?;
    if !(4..=8).contains(&binary_version) {
        return Err(MediaError::Unsupported(format!(
            "unsupported CTranslate2 binary_version={binary_version}"
        )));
    }
    let spec = read_str(&mut p)?;
    if spec != "WhisperSpec" {
        return Err(MediaError::Unsupported(format!(
            "expected CTranslate2 'WhisperSpec', got '{spec}'"
        )));
    }
    let _spec_revision = read_u32(&mut p)?;
    let num_vars = read_u32(&mut p)? as usize;

    let mut tensors = HashMap::with_capacity(num_vars);
    let mut shapes = HashMap::with_capacity(num_vars);
    let mut scalars_i16 = HashMap::new();

    for _ in 0..num_vars {
        let name = read_str(&mut p)?;
        let rank = read_u8(&mut p)? as usize;
        let mut dims = Vec::with_capacity(rank);
        let mut elems = 1usize;
        for _ in 0..rank {
            let d = read_u32(&mut p)? as usize;
            dims.push(d);
            elems = elems.saturating_mul(d);
        }
        let dtype = read_u8(&mut p)?;
        let num_bytes = read_u32(&mut p)? as usize;
        if p + num_bytes > buf.len() {
            return Err(MediaError::Document(format!(
                "truncated tensor '{name}' in Whisper archive"
            )));
        }
        if rank == 0 && dtype == 2 && num_bytes == 2 {
            let v = i16::from_le_bytes([buf[p], buf[p + 1]]);
            scalars_i16.insert(name.clone(), v);
        }
        tensors.insert(
            name.clone(),
            TensorSlice {
                offset: p,
                len_elems: elems,
                dtype,
            },
        );
        shapes.insert(name, dims);
        p += num_bytes;
    }

    if p + 4 <= buf.len() {
        let n_aliases = read_u32(&mut p)? as usize;
        for _ in 0..n_aliases {
            let alias = read_str(&mut p)?;
            let target = read_str(&mut p)?;
            if let Some(&ts) = tensors.get(&target) {
                tensors.insert(alias.clone(), ts);
            }
            if let Some(sh) = shapes.get(&target).cloned() {
                shapes.insert(alias, sh);
            }
        }
    }

    Ok((tensors, shapes, scalars_i16))
}

#[inline]
fn gelu_erf(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26 rational approximation to `erf(z)` (`|err| <= 1.5e-7`).
    let z = x * std::f32::consts::FRAC_1_SQRT_2;
    let sign = if z < 0.0 { -1.0f32 } else { 1.0f32 };
    let az = z.abs().min(10.0);
    let t = 1.0 / (1.0 + 0.3275911 * az);
    let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    let erf_z = sign * (1.0 - poly * (-az * az).exp());
    0.5 * x * (1.0 + erf_z)
}

fn layer_norm_rows(x: &[f32], gamma: &[f32], beta: &[f32], d: usize, out: &mut [f32]) {
    let inv_d = 1.0f32 / (d as f32);
    for (row_in, row_out) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
        let mean = row_in.iter().sum::<f32>() * inv_d;
        let mut var = 0.0f32;
        for &v in row_in {
            let diff = v - mean;
            var += diff * diff;
        }
        let inv_std = 1.0f32 / (var * inv_d + 1e-5).sqrt();
        for i in 0..d {
            row_out[i] = (row_in[i] - mean) * inv_std * gamma[i] + beta[i];
        }
    }
}

fn multi_head_full_self_attention(
    qkv: &[f32],
    seq_len: usize,
    d_model: usize,
    n_heads: usize,
    out: &mut [f32],
) {
    let hd = d_model / n_heads;
    let scale = 1.0f32 / (hd as f32).sqrt();

    // Extract per-head contiguous `[n_heads, seq_len, hd]` Q, K, V so each head runs fast
    // cache-local dot products across 4 parallel head workers.
    let mut q_heads = vec![0.0f32; n_heads * seq_len * hd];
    let mut k_heads = vec![0.0f32; n_heads * seq_len * hd];
    let mut v_heads = vec![0.0f32; n_heads * seq_len * hd];
    for t in 0..seq_len {
        let row = &qkv[t * 3 * d_model..(t + 1) * 3 * d_model];
        let qr = &row[..d_model];
        let kr = &row[d_model..2 * d_model];
        let vr = &row[2 * d_model..];
        for h in 0..n_heads {
            let dst_off = (h * seq_len + t) * hd;
            q_heads[dst_off..dst_off + hd].copy_from_slice(&qr[h * hd..(h + 1) * hd]);
            k_heads[dst_off..dst_off + hd].copy_from_slice(&kr[h * hd..(h + 1) * hd]);
            v_heads[dst_off..dst_off + hd].copy_from_slice(&vr[h * hd..(h + 1) * hd]);
        }
    }

    let mut ctx_heads = vec![0.0f32; n_heads * seq_len * hd];
    let heads_per_worker = n_heads.div_ceil(4).max(1);
    std::thread::scope(|scope| {
        for (wi, ctx_chunk) in ctx_heads
            .chunks_mut(heads_per_worker * seq_len * hd)
            .enumerate()
        {
            let h_start = wi * heads_per_worker;
            let h_cnt = ctx_chunk.len() / (seq_len * hd);
            let q_sub = &q_heads[h_start * seq_len * hd..(h_start + h_cnt) * seq_len * hd];
            let k_sub = &k_heads[h_start * seq_len * hd..(h_start + h_cnt) * seq_len * hd];
            let v_sub = &v_heads[h_start * seq_len * hd..(h_start + h_cnt) * seq_len * hd];
            scope.spawn(move || {
                run_attention_heads_chunk(q_sub, k_sub, v_sub, ctx_chunk, h_cnt, seq_len, hd, scale);
            });
        }
    });

    for t in 0..seq_len {
        let out_row = &mut out[t * d_model..(t + 1) * d_model];
        for h in 0..n_heads {
            let src_off = (h * seq_len + t) * hd;
            out_row[h * hd..(h + 1) * hd].copy_from_slice(&ctx_heads[src_off..src_off + hd]);
        }
    }
}

fn read_tensor_row_f32(raw: &[u8], dtype: u8, row: usize, cols: usize, dst: &mut [f32]) {
    match dtype {
        4 => {
            let start = row * cols * 2;
            cvt_f16_bytes_to_f32(&raw[start..start + cols * 2], dst);
        }
        0 => {
            let start = row * cols * 4;
            for (i, out) in dst.iter_mut().enumerate() {
                let off = start + i * 4;
                *out = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
            }
        }
        _ => dst.fill(0.0),
    }
}

fn cvt_f16_bytes_to_f32(raw: &[u8], dst: &mut [f32]) {
    debug_assert_eq!(raw.len(), dst.len() * 2);
    for (i, out) in dst.iter_mut().enumerate() {
        let bits = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
        *out = f16::from_bits(bits).to_f32();
    }
}

fn gemm_x_wt(
    x: &[f32],
    m_rows: usize,
    k_cols: usize,
    w_raw: &[u8],
    w_dtype: u8,
    bias: Option<&[f32]>,
    out: &mut [f32],
    n_rows: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if w_dtype == 4
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
            && k_cols.is_multiple_of(16)
        {
            // SAFETY: Runtime CPUID checked avx2 + fma + f16c; slice bounds verified by callers.
            unsafe {
                gemm_x_wt_f16_avx2(x, m_rows, k_cols, w_raw, bias, out, n_rows);
            }
            return;
        }
        if w_dtype == 0
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && k_cols.is_multiple_of(8)
        {
            // SAFETY: Runtime CPUID checked avx2 + fma.
            unsafe {
                gemm_x_wt_f32_avx2(x, m_rows, k_cols, w_raw, bias, out, n_rows);
            }
            return;
        }
    }

    // Portable scalar fallback
    for m in 0..m_rows {
        let xm = &x[m * k_cols..(m + 1) * k_cols];
        let om = &mut out[m * n_rows..(m + 1) * n_rows];
        for (n, out_val) in om.iter_mut().enumerate() {
            let mut acc = bias.map_or(0.0, |b| b[n]);
            if w_dtype == 4 {
                let w_off = n * k_cols * 2;
                for (k, &xv) in xm.iter().enumerate() {
                    let bits = u16::from_le_bytes([w_raw[w_off + k * 2], w_raw[w_off + k * 2 + 1]]);
                    acc += xv * f16::from_bits(bits).to_f32();
                }
            } else {
                let w_off = n * k_cols * 4;
                for (k, &xv) in xm.iter().enumerate() {
                    let b0 = w_off + k * 4;
                    let wv = f32::from_le_bytes([
                        w_raw[b0],
                        w_raw[b0 + 1],
                        w_raw[b0 + 2],
                        w_raw[b0 + 3],
                    ]);
                    acc += xv * wv;
                }
            }
            *out_val = acc;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_attention_heads_chunk(
    q_sub: &[f32],
    k_sub: &[f32],
    v_sub: &[f32],
    ctx_chunk: &mut [f32],
    h_cnt: usize,
    seq_len: usize,
    hd: usize,
    scale: f32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && hd.is_multiple_of(8)
        {
            // SAFETY: CPUID checked once per head-worker thread; slice bounds match `[h_cnt, seq_len, hd]`.
            unsafe {
                run_attention_heads_chunk_avx2(
                    q_sub, k_sub, v_sub, ctx_chunk, h_cnt, seq_len, hd, scale,
                );
            }
            return;
        }
    }
    let mut scores = vec![0.0f32; seq_len];
    for lh in 0..h_cnt {
        let qh = &q_sub[lh * seq_len * hd..(lh + 1) * seq_len * hd];
        let kh = &k_sub[lh * seq_len * hd..(lh + 1) * seq_len * hd];
        let vh = &v_sub[lh * seq_len * hd..(lh + 1) * seq_len * hd];
        let oh = &mut ctx_chunk[lh * seq_len * hd..(lh + 1) * seq_len * hd];
        for qi in 0..seq_len {
            let q_vec = &qh[qi * hd..(qi + 1) * hd];
            let mut max_s = f32::NEG_INFINITY;
            for ki in 0..seq_len {
                let s: f32 = q_vec
                    .iter()
                    .zip(&kh[ki * hd..(ki + 1) * hd])
                    .map(|(&a, &b)| a * b)
                    .sum::<f32>()
                    * scale;
                scores[ki] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_e = 0.0f32;
            for s in &mut scores {
                let e = (*s - max_s).exp();
                *s = e;
                sum_e += e;
            }
            let inv_e = 1.0f32 / sum_e.max(1e-20);
            let o_vec = &mut oh[qi * hd..(qi + 1) * hd];
            o_vec.fill(0.0);
            for (ki, &e) in scores.iter().enumerate() {
                let p = e * inv_e;
                let v_vec = &vh[ki * hd..(ki + 1) * hd];
                for c in 0..hd {
                    o_vec[c] += p * v_vec[c];
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_attention_heads_chunk_avx2(
    q_sub: &[f32],
    k_sub: &[f32],
    v_sub: &[f32],
    ctx_chunk: &mut [f32],
    h_cnt: usize,
    seq_len: usize,
    hd: usize,
    scale: f32,
) {
    use std::arch::x86_64::*;
    unsafe {
        let mut scores = vec![0.0f32; seq_len];
        for lh in 0..h_cnt {
            let qh = q_sub.as_ptr().add(lh * seq_len * hd);
            let kh = k_sub.as_ptr().add(lh * seq_len * hd);
            let vh = v_sub.as_ptr().add(lh * seq_len * hd);
            let oh = ctx_chunk.as_mut_ptr().add(lh * seq_len * hd);

            for qi in 0..seq_len {
                let q_ptr = qh.add(qi * hd);
                let mut max_s = f32::NEG_INFINITY;
                for (ki, sc_slot) in scores.iter_mut().enumerate() {
                    let k_ptr = kh.add(ki * hd);
                    let mut acc0 = _mm256_setzero_ps();
                    let mut acc1 = _mm256_setzero_ps();
                    let mut c = 0usize;
                    while c + 16 <= hd {
                        acc0 = _mm256_fmadd_ps(
                            _mm256_loadu_ps(q_ptr.add(c)),
                            _mm256_loadu_ps(k_ptr.add(c)),
                            acc0,
                        );
                        acc1 = _mm256_fmadd_ps(
                            _mm256_loadu_ps(q_ptr.add(c + 8)),
                            _mm256_loadu_ps(k_ptr.add(c + 8)),
                            acc1,
                        );
                        c += 16;
                    }
                    let mut acc = _mm256_add_ps(acc0, acc1);
                    while c < hd {
                        acc = _mm256_fmadd_ps(
                            _mm256_loadu_ps(q_ptr.add(c)),
                            _mm256_loadu_ps(k_ptr.add(c)),
                            acc,
                        );
                        c += 8;
                    }
                    let s = hsum256_ps(acc) * scale;
                    *sc_slot = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_e = 0.0f32;
                for s in &mut scores {
                    let e = (*s - max_s).exp();
                    *s = e;
                    sum_e += e;
                }
                let inv_e = 1.0f32 / sum_e.max(1e-20);
                let o_ptr = oh.add(qi * hd);
                if hd == 64 {
                    let mut o0 = _mm256_setzero_ps();
                    let mut o1 = _mm256_setzero_ps();
                    let mut o2 = _mm256_setzero_ps();
                    let mut o3 = _mm256_setzero_ps();
                    let mut o4 = _mm256_setzero_ps();
                    let mut o5 = _mm256_setzero_ps();
                    let mut o6 = _mm256_setzero_ps();
                    let mut o7 = _mm256_setzero_ps();
                    for (ki, &e) in scores.iter().enumerate() {
                        let vp = _mm256_set1_ps(e * inv_e);
                        let v_ptr = vh.add(ki * 64);
                        o0 = _mm256_fmadd_ps(vp, _mm256_loadu_ps(v_ptr), o0);
                        o1 = _mm256_fmadd_ps(vp, _mm256_loadu_ps(v_ptr.add(8)), o1);
                        o2 = _mm256_fmadd_ps(vp, _mm256_loadu_ps(v_ptr.add(16)), o2);
                        o3 = _mm256_fmadd_ps(vp, _mm256_loadu_ps(v_ptr.add(24)), o3);
                        o4 = _mm256_fmadd_ps(vp, _mm256_loadu_ps(v_ptr.add(32)), o4);
                        o5 = _mm256_fmadd_ps(vp, _mm256_loadu_ps(v_ptr.add(40)), o5);
                        o6 = _mm256_fmadd_ps(vp, _mm256_loadu_ps(v_ptr.add(48)), o6);
                        o7 = _mm256_fmadd_ps(vp, _mm256_loadu_ps(v_ptr.add(56)), o7);
                    }
                    _mm256_storeu_ps(o_ptr, o0);
                    _mm256_storeu_ps(o_ptr.add(8), o1);
                    _mm256_storeu_ps(o_ptr.add(16), o2);
                    _mm256_storeu_ps(o_ptr.add(24), o3);
                    _mm256_storeu_ps(o_ptr.add(32), o4);
                    _mm256_storeu_ps(o_ptr.add(40), o5);
                    _mm256_storeu_ps(o_ptr.add(48), o6);
                    _mm256_storeu_ps(o_ptr.add(56), o7);
                } else {
                    std::slice::from_raw_parts_mut(o_ptr, hd).fill(0.0);
                    for (ki, &e) in scores.iter().enumerate() {
                        let vp = _mm256_set1_ps(e * inv_e);
                        let v_ptr = vh.add(ki * hd);
                        let mut c = 0usize;
                        while c < hd {
                            let cur = _mm256_loadu_ps(o_ptr.add(c));
                            _mm256_storeu_ps(
                                o_ptr.add(c),
                                _mm256_fmadd_ps(vp, _mm256_loadu_ps(v_ptr.add(c)), cur),
                            );
                            c += 8;
                        }
                    }
                }
            }
        }
    }
}

#[inline]
fn dot_f32_fast(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && a.len() == b.len()
            && a.len().is_multiple_of(8)
        {
            // SAFETY: Runtime feature guard + equal multiple-of-8 length checked above.
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let mut acc = _mm256_setzero_ps();
        let n = a.len();
        let mut k = 0usize;
        while k < n {
            let va = _mm256_loadu_ps(a.as_ptr().add(k));
            let vb = _mm256_loadu_ps(b.as_ptr().add(k));
            acc = _mm256_fmadd_ps(va, vb, acc);
            k += 8;
        }
        hsum256_ps(acc)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_x_wt_f16_avx2(
    x: &[f32],
    m_rows: usize,
    k_cols: usize,
    w_raw: &[u8],
    bias: Option<&[f32]>,
    out: &mut [f32],
    n_rows: usize,
) {
    use std::arch::x86_64::*;
    unsafe {
        let w_u16 = w_raw.as_ptr() as *const __m128i;
        let k_vec8 = k_cols / 8;

        for m in 0..m_rows {
            let xm_ptr = x.as_ptr().add(m * k_cols);
            let om = &mut out[m * n_rows..(m + 1) * n_rows];
            let mut n = 0usize;
            // 4-output-row register blocking reuses `xm` loads 4x from L1.
            while n + 4 <= n_rows {
                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut acc2 = _mm256_setzero_ps();
                let mut acc3 = _mm256_setzero_ps();
                let w0 = w_u16.add(n * k_vec8);
                let w1 = w_u16.add((n + 1) * k_vec8);
                let w2 = w_u16.add((n + 2) * k_vec8);
                let w3 = w_u16.add((n + 3) * k_vec8);

                for kv in 0..k_vec8 {
                    let vx = _mm256_loadu_ps(xm_ptr.add(kv * 8));
                    let vw0 = _mm256_cvtph_ps(_mm_loadu_si128(w0.add(kv)));
                    let vw1 = _mm256_cvtph_ps(_mm_loadu_si128(w1.add(kv)));
                    let vw2 = _mm256_cvtph_ps(_mm_loadu_si128(w2.add(kv)));
                    let vw3 = _mm256_cvtph_ps(_mm_loadu_si128(w3.add(kv)));
                    acc0 = _mm256_fmadd_ps(vx, vw0, acc0);
                    acc1 = _mm256_fmadd_ps(vx, vw1, acc1);
                    acc2 = _mm256_fmadd_ps(vx, vw2, acc2);
                    acc3 = _mm256_fmadd_ps(vx, vw3, acc3);
                }

                om[n] = hsum256_ps(acc0) + bias.map_or(0.0, |b| b[n]);
                om[n + 1] = hsum256_ps(acc1) + bias.map_or(0.0, |b| b[n + 1]);
                om[n + 2] = hsum256_ps(acc2) + bias.map_or(0.0, |b| b[n + 2]);
                om[n + 3] = hsum256_ps(acc3) + bias.map_or(0.0, |b| b[n + 3]);
                n += 4;
            }
            while n < n_rows {
                let mut acc0 = _mm256_setzero_ps();
                let w0 = w_u16.add(n * k_vec8);
                for kv in 0..k_vec8 {
                    let vx = _mm256_loadu_ps(xm_ptr.add(kv * 8));
                    let vw0 = _mm256_cvtph_ps(_mm_loadu_si128(w0.add(kv)));
                    acc0 = _mm256_fmadd_ps(vx, vw0, acc0);
                }
                om[n] = hsum256_ps(acc0) + bias.map_or(0.0, |b| b[n]);
                n += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_x_wt_f32_avx2(
    x: &[f32],
    m_rows: usize,
    k_cols: usize,
    w_raw: &[u8],
    bias: Option<&[f32]>,
    out: &mut [f32],
    n_rows: usize,
) {
    use std::arch::x86_64::*;
    unsafe {
        let w_f32 = w_raw.as_ptr() as *const f32;
        for m in 0..m_rows {
            let xm_ptr = x.as_ptr().add(m * k_cols);
            let om = &mut out[m * n_rows..(m + 1) * n_rows];
            let mut n = 0usize;
            while n + 4 <= n_rows {
                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut acc2 = _mm256_setzero_ps();
                let mut acc3 = _mm256_setzero_ps();
                let w0 = w_f32.add(n * k_cols);
                let w1 = w_f32.add((n + 1) * k_cols);
                let w2 = w_f32.add((n + 2) * k_cols);
                let w3 = w_f32.add((n + 3) * k_cols);
                let mut k = 0usize;
                while k < k_cols {
                    let vx = _mm256_loadu_ps(xm_ptr.add(k));
                    acc0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w0.add(k)), acc0);
                    acc1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w1.add(k)), acc1);
                    acc2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w2.add(k)), acc2);
                    acc3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w3.add(k)), acc3);
                    k += 8;
                }
                om[n] = hsum256_ps(acc0) + bias.map_or(0.0, |b| b[n]);
                om[n + 1] = hsum256_ps(acc1) + bias.map_or(0.0, |b| b[n + 1]);
                om[n + 2] = hsum256_ps(acc2) + bias.map_or(0.0, |b| b[n + 2]);
                om[n + 3] = hsum256_ps(acc3) + bias.map_or(0.0, |b| b[n + 3]);
                n += 4;
            }
            while n < n_rows {
                let mut acc0 = _mm256_setzero_ps();
                let w0 = w_f32.add(n * k_cols);
                let mut k = 0usize;
                while k < k_cols {
                    let vx = _mm256_loadu_ps(xm_ptr.add(k));
                    acc0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w0.add(k)), acc0);
                    k += 8;
                }
                om[n] = hsum256_ps(acc0) + bias.map_or(0.0, |b| b[n]);
                n += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::decode_wav_to_mono_16khz;
    use std::process::Command;

    #[test]
    fn pure_rust_whisper_roundtrip_if_model_and_flite_present() {
        let Some(dir) = discover_whisper_model_dir() else {
            return;
        };
        let eng = WhisperEngine::load_from_dir(&dir).expect("load WhisperEngine");
        let out = Command::new("ffmpeg")
            .args([
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "flite=text='Hello world, testing live camera chat.':voice=slt",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-f",
                "wav",
                "pipe:1",
            ])
            .output();
        let Ok(out) = out else {
            return;
        };
        if !out.status.success() || out.stdout.len() < 1000 {
            return;
        }
        let samples = decode_wav_to_mono_16khz(&out.stdout).expect("decode synthesized wav");
        let res = eng
            .transcribe_samples_16k(
                &samples,
                &WhisperTranscribeOpts {
                    language: Some("en".into()),
                    translate_to_english: false,
                },
            )
            .expect("transcribe");
        let lower = res.text.to_ascii_lowercase();
        println!(
            "[whisper_test] model={} ms={} lang={} text={:?}",
            res.model_name, res.inference_ms, res.language, res.text
        );
        assert!(
            lower.contains("hello") && lower.contains("live"),
            "unexpected Whisper transcription: {:?}",
            res.text
        );
    }
}
