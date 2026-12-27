use crate::MediaError;
use std::f32::consts::PI;
use std::sync::OnceLock;

pub const WHISPER_SAMPLE_RATE: u32 = 16_000;
pub const CLONER_REF_SAMPLE_RATE: u32 = 24_000;
pub const WHISPER_N_FFT: usize = 400;
pub const WHISPER_HOP_LENGTH: usize = 160;
pub const WHISPER_N_MELS: usize = 80;
pub const WHISPER_CHUNK_SECONDS: usize = 30;
pub const WHISPER_N_SAMPLES: usize = WHISPER_CHUNK_SECONDS * (WHISPER_SAMPLE_RATE as usize); // 480_000
pub const WHISPER_N_FRAMES: usize = WHISPER_N_SAMPLES / WHISPER_HOP_LENGTH; // 3_000
const WHISPER_N_FREQS: usize = WHISPER_N_FFT / 2 + 1; // 201

/// Encode 16-bit signed mono PCM samples into a standard 44-byte RIFF WAVE container.
pub fn encode_pcm16_mono_wav(samples: &[i16], sample_rate: u32) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let byte_rate = sample_rate.saturating_mul(2);
    let mut out = Vec::with_capacity(44 + samples.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // 1 channel (mono)
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// Decode a RIFF/WAVE payload (8/16/24/32-bit integer PCM or 32-bit IEEE float PCM, mono or
/// multi-channel) into normalized `[-1.0, 1.0]` mono `f32` samples resampled to `16,000 Hz`.
pub fn decode_wav_to_mono_16khz(bytes: &[u8]) -> Result<Vec<f32>, MediaError> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(MediaError::Unsupported(
            "expected RIFF/WAVE audio container".into(),
        ));
    }

    let mut pos = 12usize;
    let mut audio_format: u16 = 0;
    let mut channels: u16 = 0;
    let mut sample_rate: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_sz = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        let chunk_end = pos.saturating_add(chunk_sz).min(bytes.len());
        let chunk = &bytes[pos..chunk_end];

        if chunk_id == b"fmt " {
            if chunk.len() < 16 {
                return Err(MediaError::Unsupported("truncated WAV fmt chunk".into()));
            }
            audio_format = u16::from_le_bytes([chunk[0], chunk[1]]);
            channels = u16::from_le_bytes([chunk[2], chunk[3]]);
            sample_rate = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            bits_per_sample = u16::from_le_bytes([chunk[14], chunk[15]]);
            // WAVE_FORMAT_EXTENSIBLE (0xFFFE) stores subformat GUID at offset 24..40.
            if audio_format == 0xFFFE && chunk.len() >= 26 {
                audio_format = u16::from_le_bytes([chunk[24], chunk[25]]);
            }
        } else if chunk_id == b"data" {
            data_slice = Some(chunk);
            if channels > 0 && sample_rate > 0 {
                break;
            }
        }
        // RIFF chunks are word-aligned (padded to even byte boundary).
        pos = chunk_end + (chunk_sz & 1);
    }

    let raw = data_slice.ok_or_else(|| MediaError::Unsupported("WAV missing data chunk".into()))?;
    if channels == 0 || sample_rate == 0 {
        return Err(MediaError::Unsupported(
            "WAV missing valid fmt header".into(),
        ));
    }

    let ch = channels as usize;
    let mono: Vec<f32> = match (audio_format, bits_per_sample) {
        (1, 8) => {
            let frames = raw.len() / ch;
            let mut out = Vec::with_capacity(frames);
            for f in 0..frames {
                let mut sum = 0.0f32;
                for c in 0..ch {
                    sum += ((raw[f * ch + c] as f32) - 128.0) / 128.0;
                }
                out.push(sum / (ch as f32));
            }
            out
        }
        (1, 16) => {
            let stride = 2 * ch;
            let frames = raw.len() / stride;
            let mut out = Vec::with_capacity(frames);
            for f in 0..frames {
                let base = f * stride;
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let off = base + c * 2;
                    let s = i16::from_le_bytes([raw[off], raw[off + 1]]);
                    sum += (s as f32) / 32768.0;
                }
                out.push(sum / (ch as f32));
            }
            out
        }
        (1, 24) => {
            let stride = 3 * ch;
            let frames = raw.len() / stride;
            let mut out = Vec::with_capacity(frames);
            for f in 0..frames {
                let base = f * stride;
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let off = base + c * 3;
                    let v = ((raw[off] as i32)
                        | ((raw[off + 1] as i32) << 8)
                        | ((raw[off + 2] as i32) << 16))
                        << 8
                        >> 8;
                    sum += (v as f32) / 8_388_608.0;
                }
                out.push(sum / (ch as f32));
            }
            out
        }
        (1, 32) => {
            let stride = 4 * ch;
            let frames = raw.len() / stride;
            let mut out = Vec::with_capacity(frames);
            for f in 0..frames {
                let base = f * stride;
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let off = base + c * 4;
                    let s =
                        i32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                    sum += (s as f32) / 2_147_483_648.0;
                }
                out.push(sum / (ch as f32));
            }
            out
        }
        (3, 32) => {
            let stride = 4 * ch;
            let frames = raw.len() / stride;
            let mut out = Vec::with_capacity(frames);
            for f in 0..frames {
                let base = f * stride;
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let off = base + c * 4;
                    let s =
                        f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                    sum += if s.is_finite() {
                        s.clamp(-1.0, 1.0)
                    } else {
                        0.0
                    };
                }
                out.push(sum / (ch as f32));
            }
            out
        }
        _ => {
            return Err(MediaError::Unsupported(format!(
                "unsupported WAV PCM format={audio_format} bits={bits_per_sample}"
            )));
        }
    };

    Ok(resample_mono(&mono, sample_rate, WHISPER_SAMPLE_RATE))
}

/// Resample mono `f32` audio from `src_rate` to `dst_rate` using windowed-sinc anti-aliased
/// interpolation (prevents high-frequency aliasing when downsampling 44.1/48 kHz browser mic audio).
pub fn resample_mono(samples: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if samples.is_empty() || src_rate == 0 || dst_rate == 0 {
        return Vec::new();
    }
    if src_rate == dst_rate {
        return samples.to_vec();
    }
    let ratio = (dst_rate as f64) / (src_rate as f64);
    let out_len = ((samples.len() as f64) * ratio).round() as usize;
    if out_len == 0 {
        return Vec::new();
    }

    let cutoff = ratio.min(1.0);
    let half_taps: isize = 8;
    let support = (half_taps as f64) / cutoff;
    let max_rad = support.ceil() as isize;
    let mut out = Vec::with_capacity(out_len);
    let n_in = samples.len() as isize;

    for i in 0..out_len {
        let center = (i as f64) / ratio;
        let c_idx = center.floor() as isize;
        let mut acc = 0.0f64;
        let mut wsum = 0.0f64;
        let k_start = (c_idx - max_rad).max(0);
        let k_end = (c_idx + max_rad + 1).min(n_in);
        for k in k_start..k_end {
            let d = (k as f64) - center;
            let x = d * cutoff;
            if x.abs() >= half_taps as f64 {
                continue;
            }
            let sinc = if x.abs() < 1e-7 {
                1.0
            } else {
                let pix = std::f64::consts::PI * x;
                pix.sin() / pix
            };
            // Hann window over [-half_taps, half_taps]
            let win = 0.5 * (1.0 + (std::f64::consts::PI * x / (half_taps as f64)).cos());
            let w = sinc * win;
            acc += (samples[k as usize] as f64) * w;
            wsum += w;
        }
        let v = if wsum.abs() > 1e-9 { acc / wsum } else { 0.0 };
        out.push((v as f32).clamp(-1.0, 1.0));
    }
    out
}

struct WhisperFrontendTables {
    /// Windowed DFT cosine table `[WHISPER_N_FREQS, WHISPER_N_FFT]`: `hann[n] * cos(2*pi*k*n/N)`.
    dft_cos: Vec<f32>,
    /// Windowed DFT sine table `[WHISPER_N_FREQS, WHISPER_N_FFT]`: `-hann[n] * sin(2*pi*k*n/N)`.
    dft_sin: Vec<f32>,
    /// Slaney-normalized 80-mel triangular filterbank `[WHISPER_N_MELS, WHISPER_N_FREQS]`.
    mel_filters: Vec<f32>,
}

fn whisper_tables() -> &'static WhisperFrontendTables {
    static TABLES: OnceLock<WhisperFrontendTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut hann = [0.0f64; WHISPER_N_FFT];
        for (n, h) in hann.iter_mut().enumerate() {
            *h = 0.5 * (1.0 - (2.0 * std::f64::consts::PI * (n as f64) / (WHISPER_N_FFT as f64)).cos());
        }

        let mut dft_cos = vec![0.0f32; WHISPER_N_FREQS * WHISPER_N_FFT];
        let mut dft_sin = vec![0.0f32; WHISPER_N_FREQS * WHISPER_N_FFT];
        for k in 0..WHISPER_N_FREQS {
            for n in 0..WHISPER_N_FFT {
                let angle =
                    2.0 * std::f64::consts::PI * (k as f64) * (n as f64) / (WHISPER_N_FFT as f64);
                dft_cos[k * WHISPER_N_FFT + n] = (hann[n] * angle.cos()) as f32;
                dft_sin[k * WHISPER_N_FFT + n] = (-hann[n] * angle.sin()) as f32;
            }
        }

        // Exact Slaney mel scale matching `librosa.filters.mel(sr=16000, n_fft=400, n_mels=80)`.
        let f_sp = 200.0f64 / 3.0;
        let min_log_hz = 1000.0f64;
        let min_log_mel = min_log_hz / f_sp; // 15.0
        let logstep = (6.4f64).ln() / 27.0;

        let hz_to_mel = |hz: f64| -> f64 {
            if hz < min_log_hz {
                hz / f_sp
            } else {
                min_log_mel + (hz / min_log_hz).ln() / logstep
            }
        };
        let mel_to_hz = |mel: f64| -> f64 {
            if mel < min_log_mel {
                f_sp * mel
            } else {
                min_log_hz * (logstep * (mel - min_log_mel)).exp()
            }
        };

        let mel_min = hz_to_mel(0.0);
        let mel_max = hz_to_mel((WHISPER_SAMPLE_RATE as f64) * 0.5);
        let n_pts = WHISPER_N_MELS + 2;
        let mut f_pts = vec![0.0f64; n_pts];
        for (i, fp) in f_pts.iter_mut().enumerate() {
            let m = mel_min + (mel_max - mel_min) * (i as f64) / ((n_pts - 1) as f64);
            *fp = mel_to_hz(m);
        }

        let mut fftfreqs = [0.0f64; WHISPER_N_FREQS];
        for (k, ff) in fftfreqs.iter_mut().enumerate() {
            *ff = (k as f64) * (WHISPER_SAMPLE_RATE as f64) / (WHISPER_N_FFT as f64);
        }

        let mut mel_filters = vec![0.0f32; WHISPER_N_MELS * WHISPER_N_FREQS];
        for m in 0..WHISPER_N_MELS {
            let f_left = f_pts[m];
            let f_center = f_pts[m + 1];
            let f_right = f_pts[m + 2];
            let enorm = 2.0 / (f_right - f_left);
            for k in 0..WHISPER_N_FREQS {
                let freq = fftfreqs[k];
                let lower = (freq - f_left) / (f_center - f_left);
                let upper = (f_right - freq) / (f_right - f_center);
                let weight = lower.min(upper).max(0.0) * enorm;
                mel_filters[m * WHISPER_N_FREQS + k] = weight as f32;
            }
        }

        WhisperFrontendTables {
            dft_cos,
            dft_sin,
            mel_filters,
        }
    })
}

#[inline]
fn dot_f32_slice(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let chunks = a.len() / 4;
    for i in 0..chunks {
        let idx = i * 4;
        s0 += a[idx] * b[idx];
        s1 += a[idx + 1] * b[idx + 1];
        s2 += a[idx + 2] * b[idx + 2];
        s3 += a[idx + 3] * b[idx + 3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for i in (chunks * 4)..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

/// Compute OpenAI Whisper's `[80, 3000]` channel-major log-mel spectrogram for up to 30 seconds
/// of `16,000 Hz` mono audio (`samples_16k`). Silent padding frames skip redundant DFT work.
pub fn compute_whisper_log_mel_80(samples_16k: &[f32]) -> Vec<f32> {
    let tables = whisper_tables();
    let pad = WHISPER_N_FFT / 2; // 200
    let active_samples = samples_16k.len().min(WHISPER_N_SAMPLES);

    // Build reflect-padded 30-second buffer of length `480_000 + 400`.
    let total_padded = WHISPER_N_SAMPLES + 2 * pad;
    let mut padded = vec![0.0f32; total_padded];
    padded[pad..pad + active_samples].copy_from_slice(&samples_16k[..active_samples]);

    // Left reflect pad (`padded[pad - k] = padded[pad + k]`).
    if active_samples > 1 {
        for k in 1..=pad {
            let src_idx = k.min(active_samples - 1);
            padded[pad - k] = samples_16k[src_idx];
        }
    }
    // Right reflect pad only applies when the clip fills the full 30-second window.
    if active_samples == WHISPER_N_SAMPLES && active_samples > 1 {
        for k in 1..=pad {
            padded[pad + WHISPER_N_SAMPLES + k - 1] = samples_16k[WHISPER_N_SAMPLES - 1 - k];
        }
    }

    // Frames beyond `(active_samples + pad) / HOP + 1` have all-zero windows -> mel energy = 0.
    let active_frames = if active_samples == 0 {
        0
    } else {
        ((active_samples + 2 * pad).div_ceil(WHISPER_HOP_LENGTH) + 1).min(WHISPER_N_FRAMES)
    };

    let mut mel = vec![0.0f32; WHISPER_N_MELS * WHISPER_N_FRAMES];
    let mut power = [0.0f32; WHISPER_N_FREQS];

    for t in 0..active_frames {
        let start = t * WHISPER_HOP_LENGTH;
        let win = &padded[start..start + WHISPER_N_FFT];
        for k in 0..WHISPER_N_FREQS {
            let cos_row = &tables.dft_cos[k * WHISPER_N_FFT..(k + 1) * WHISPER_N_FFT];
            let sin_row = &tables.dft_sin[k * WHISPER_N_FFT..(k + 1) * WHISPER_N_FFT];
            let re = dot_f32_slice(win, cos_row);
            let im = dot_f32_slice(win, sin_row);
            power[k] = re * re + im * im;
        }
        for m in 0..WHISPER_N_MELS {
            let filt = &tables.mel_filters[m * WHISPER_N_FREQS..(m + 1) * WHISPER_N_FREQS];
            mel[m * WHISPER_N_FRAMES + t] = dot_f32_slice(filt, &power);
        }
    }

    let mut max_log = f32::NEG_INFINITY;
    for v in &mut mel {
        let lv = v.max(1e-10).log10();
        *v = lv;
        if lv > max_log {
            max_log = lv;
        }
    }
    let floor_log = max_log - 8.0;
    for v in &mut mel {
        *v = ((*v).max(floor_log) + 4.0) * 0.25;
    }
    let _ = PI;
    mel
}

/// Canonicalize an arbitrary RIFF/WAVE voice sample into DC-centered, gently peak-normalized
/// `24,000 Hz` mono 16-bit PCM WAV suitable for zero-shot neural voice cloning & replay,
/// returning `(wav_bytes_24k, samples_16k_for_whisper, duration_sec, rms_dbfs)`.
pub fn canonicalize_voice_reference_wav(
    wav_bytes: &[u8],
) -> Result<(Vec<u8>, Vec<f32>, f32, f32), MediaError> {
    // Decode at 16 kHz for optional Whisper reference transcription AND decode native rate -> 24 kHz.
    let samples_16k = decode_wav_to_mono_16khz(wav_bytes)?;
    if samples_16k.len() < (WHISPER_SAMPLE_RATE as usize) / 2 {
        return Err(MediaError::Unsupported(
            "voice reference clip must be at least 0.5 seconds long".into(),
        ));
    }
    // Cap reference audio to 30 seconds so cloner conditioning stays bounded.
    let capped_16k = &samples_16k[..samples_16k.len().min(30 * (WHISPER_SAMPLE_RATE as usize))];
    let duration_sec = (capped_16k.len() as f32) / (WHISPER_SAMPLE_RATE as f32);

    // Upsample/resample to canonical 24 kHz codec rate, remove DC offset, and normalize peak to -1.5 dBFS (0.84).
    let mut ref_24k = resample_mono(capped_16k, WHISPER_SAMPLE_RATE, CLONER_REF_SAMPLE_RATE);
    let mean = ref_24k.iter().sum::<f32>() / (ref_24k.len().max(1) as f32);
    let mut peak = 0.0f32;
    let mut sq_sum = 0.0f32;
    for s in &mut ref_24k {
        *s -= mean;
        let a = s.abs();
        if a > peak {
            peak = a;
        }
        sq_sum += (*s) * (*s);
    }
    let rms = (sq_sum / (ref_24k.len().max(1) as f32)).sqrt();
    if rms < 0.0008 {
        return Err(MediaError::Unsupported(
            "voice reference clip appears silent; record clear speech".into(),
        ));
    }
    let gain = if peak > 0.01 {
        (0.84 / peak).clamp(0.25, 6.0)
    } else {
        1.0
    };
    let pcm16: Vec<i16> = ref_24k
        .iter()
        .map(|&s| ((s * gain).clamp(-1.0, 1.0) * 32767.0).round() as i16)
        .collect();
    let rms_norm = (rms * gain).max(1e-6);
    let rms_dbfs = 20.0 * rms_norm.log10();
    let out_wav = encode_pcm16_mono_wav(&pcm16, CLONER_REF_SAMPLE_RATE);
    Ok((out_wav, capped_16k.to_vec(), duration_sec, rms_dbfs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_roundtrip_and_resample_to_16khz() {
        let sr = 48_000u32;
        let n = (sr as usize) / 2; // 0.5 s
        let pcm: Vec<i16> = (0..n)
            .map(|i| {
                let t = (i as f32) / (sr as f32);
                ((2.0 * PI * 440.0 * t).sin() * 16000.0) as i16
            })
            .collect();
        let wav = encode_pcm16_mono_wav(&pcm, sr);
        let mono_16k = decode_wav_to_mono_16khz(&wav).expect("decode 48k wav");
        assert_eq!(mono_16k.len(), 8_000);
        let peak = mono_16k.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        assert!(peak > 0.42 && peak < 0.56, "unexpected peak={peak}");

        let mel = compute_whisper_log_mel_80(&mono_16k);
        assert_eq!(mel.len(), WHISPER_N_MELS * WHISPER_N_FRAMES);
        assert!(mel.iter().all(|v| v.is_finite()));
    }
}
