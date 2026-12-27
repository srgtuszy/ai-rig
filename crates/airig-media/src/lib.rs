pub mod audio;
pub mod office;
pub mod pdf;
pub mod preprocess;
pub mod whisper;

use sha2::{Digest, Sha256};
use std::sync::Arc;
use thiserror::Error;

pub use audio::{
    CLONER_REF_SAMPLE_RATE, WHISPER_SAMPLE_RATE, canonicalize_voice_reference_wav,
    compute_whisper_log_mel_80, decode_wav_to_mono_16khz, encode_pcm16_mono_wav, resample_mono,
};
pub use pdf::{PageRange, PdfIngestOptions, PdfMode};
pub use preprocess::{
    PreprocessedImage, compute_media_span_sha256, estimate_image_llm_tokens,
    preprocess_image_for_mmproj,
};
pub use whisper::{
    WhisperEngine, WhisperTranscribeOpts, WhisperTranscript, discover_whisper_model_dir,
};

#[derive(Debug, Error)]
pub enum MediaError {
    #[error("empty media payload")]
    EmptyInput,
    #[error("invalid base64 or data URI: {0}")]
    Base64(String),
    #[error("image decode error: {0}")]
    ImageDecode(String),
    #[error("SVG render error: {0}")]
    Svg(String),
    #[error("PDF parse/render error: {0}")]
    Pdf(String),
    #[error("document parse error: {0}")]
    Document(String),
    #[error("unsupported media type or corrupted file ({0})")]
    Unsupported(String),
}

/// Decoded 8-bit sRGB image (alpha premultiplied/composited over white, EXIF-oriented)
/// together with its canonical content SHA-256 digest (`width || height || rgb`).
#[derive(Clone, Debug)]
pub struct RgbImageU8 {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
    pub sha256: [u8; 32],
}

impl RgbImageU8 {
    pub fn from_rgb(width: u32, height: u32, rgb: Vec<u8>) -> Result<Self, MediaError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| MediaError::ImageDecode("image dimensions overflow".into()))?;
        if width == 0 || height == 0 || rgb.len() != expected {
            return Err(MediaError::ImageDecode(format!(
                "invalid RGB buffer len {} for {}x{}",
                rgb.len(),
                width,
                height
            )));
        }
        let mut hasher = Sha256::new();
        hasher.update(b"AIRIG_RGB8_V1");
        hasher.update(width.to_le_bytes());
        hasher.update(height.to_le_bytes());
        hasher.update(&rgb);
        let sha256: [u8; 32] = hasher.finalize().into();
        Ok(Self {
            width,
            height,
            rgb,
            sha256,
        })
    }

    #[inline]
    pub fn get_pixel(&self, x: u32, y: u32) -> [u8; 3] {
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 3;
        [self.rgb[idx], self.rgb[idx + 1], self.rgb[idx + 2]]
    }
}

/// Multimodal prompt segment emitted by document, PDF, or image ingestion.
#[derive(Clone, Debug)]
pub enum IngestedSegment {
    Text(String),
    Image(Arc<RgbImageU8>),
}

/// Parse either a `data:[<mediatype>][;base64],<payload>` URI or raw base64 bytes.
pub fn decode_data_uri_or_base64(raw: &str) -> Result<(Option<String>, Vec<u8>), MediaError> {
    use base64::Engine as _;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(MediaError::EmptyInput);
    }
    if let Some(rest) = trimmed.strip_prefix("data:") {
        let Some((meta, payload)) = rest.split_once(',') else {
            return Err(MediaError::Base64("malformed data: URI (missing ',')".into()));
        };
        let mut mime: Option<String> = None;
        let mut is_b64 = false;
        for (idx, part) in meta.split(';').enumerate() {
            let p = part.trim();
            if idx == 0 && !p.is_empty() && !p.eq_ignore_ascii_case("base64") {
                mime = Some(p.to_ascii_lowercase());
            } else if p.eq_ignore_ascii_case("base64") {
                is_b64 = true;
            }
        }
        if is_b64 {
            let clean: Vec<u8> = payload
                .bytes()
                .filter(|b| !b.is_ascii_whitespace())
                .collect();
            let decoded = base64::engine::general_purpose::STANDARD
                .decode(&clean)
                .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(&clean))
                .or_else(|_| base64::engine::general_purpose::URL_SAFE.decode(&clean))
                .or_else(|_| base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(&clean))
                .map_err(|e| MediaError::Base64(e.to_string()))?;
            return Ok((mime, decoded));
        }
        return Ok((mime, url_percent_decode(payload.as_bytes())));
    }

    let clean: Vec<u8> = trimmed
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(&clean)
        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(&clean))
        .or_else(|_| base64::engine::general_purpose::URL_SAFE.decode(&clean))
        .or_else(|_| base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(&clean))
        .map_err(|e| MediaError::Base64(e.to_string()))?;
    Ok((None, decoded))
}

fn url_percent_decode(src: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len());
    let mut i = 0;
    while i < src.len() {
        if src[i] == b'%'
            && i + 2 < src.len()
            && let (Some(hi), Some(lo)) = (hex_nibble(src[i + 1]), hex_nibble(src[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(src[i]);
        i += 1;
    }
    out
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Decode raster (`PNG`, `JPEG`, `WebP`, `GIF`, `BMP`, `TIFF`) or vector (`SVG`) bytes into `RgbImageU8`.
pub fn decode_image_bytes(bytes: &[u8], mime_hint: Option<&str>) -> Result<RgbImageU8, MediaError> {
    if bytes.is_empty() {
        return Err(MediaError::EmptyInput);
    }
    if is_svg_payload(bytes, mime_hint) {
        return render_svg_to_rgb(bytes);
    }

    let dyn_img = image::load_from_memory(bytes)
        .map_err(|e| MediaError::ImageDecode(e.to_string()))?;
    let oriented = match read_jpeg_exif_orientation(bytes) {
        2 => dyn_img.fliph(),
        3 => dyn_img.rotate180(),
        4 => dyn_img.flipv(),
        5 => dyn_img.rotate90().fliph(),
        6 => dyn_img.rotate90(),
        7 => dyn_img.rotate270().fliph(),
        8 => dyn_img.rotate270(),
        _ => dyn_img,
    };

    if oriented.color().has_alpha() {
        let rgba = oriented.to_rgba8();
        let (w, h) = rgba.dimensions();
        let raw = rgba.into_raw();
        let mut rgb = Vec::with_capacity((w as usize) * (h as usize) * 3);
        for px in raw.chunks_exact(4) {
            let a = px[3] as u32;
            if a == 255 {
                rgb.extend_from_slice(&px[..3]);
            } else if a == 0 {
                rgb.extend_from_slice(&[255, 255, 255]);
            } else {
                let inv = 255 - a;
                let r = ((px[0] as u32 * a + 255 * inv + 127) / 255) as u8;
                let g = ((px[1] as u32 * a + 255 * inv + 127) / 255) as u8;
                let b = ((px[2] as u32 * a + 255 * inv + 127) / 255) as u8;
                rgb.extend_from_slice(&[r, g, b]);
            }
        }
        RgbImageU8::from_rgb(w, h, rgb)
    } else {
        let rgb8 = oriented.to_rgb8();
        let (w, h) = rgb8.dimensions();
        RgbImageU8::from_rgb(w, h, rgb8.into_raw())
    }
}

fn is_svg_payload(bytes: &[u8], mime_hint: Option<&str>) -> bool {
    if mime_hint.is_some_and(|m| m.contains("svg")) {
        return true;
    }
    let prefix_len = bytes.len().min(512);
    if let Ok(s) = std::str::from_utf8(&bytes[..prefix_len]) {
        let t = s.trim_start_matches('\u{feff}').trim_start();
        return t.starts_with("<svg")
            || (t.starts_with("<?xml") && s.contains("<svg"))
            || (t.starts_with("<!DOCTYPE svg"));
    }
    false
}

fn render_svg_to_rgb(bytes: &[u8]) -> Result<RgbImageU8, MediaError> {
    let opts = resvg::usvg::Options::default();
    let tree = resvg::usvg::Tree::from_data(bytes, &opts)
        .map_err(|e| MediaError::Svg(e.to_string()))?;
    let sz = tree.size();
    let orig_w = sz.width().max(1.0);
    let orig_h = sz.height().max(1.0);
    // Target crisp diagram legibility (~1024 px long edge, bounded to 2048 px).
    let long_edge = orig_w.max(orig_h);
    let scale = if long_edge < 768.0 {
        (1024.0 / long_edge).min(4.0)
    } else if long_edge > 2048.0 {
        2048.0 / long_edge
    } else {
        1.0
    };
    let out_w = ((orig_w * scale).round() as u32).clamp(16, 2048);
    let out_h = ((orig_h * scale).round() as u32).clamp(16, 2048);
    let mut pixmap = resvg::tiny_skia::Pixmap::new(out_w, out_h)
        .ok_or_else(|| MediaError::Svg("failed to allocate SVG pixmap".into()))?;
    pixmap.fill(resvg::tiny_skia::Color::WHITE);
    let sx = out_w as f32 / orig_w;
    let sy = out_h as f32 / orig_h;
    resvg::render(
        &tree,
        resvg::tiny_skia::Transform::from_scale(sx, sy),
        &mut pixmap.as_mut(),
    );
    let data = pixmap.data();
    let mut rgb = Vec::with_capacity((out_w as usize) * (out_h as usize) * 3);
    for px in data.chunks_exact(4) {
        // Premultiplied RGBA over opaque WHITE -> alpha is 255.
        rgb.extend_from_slice(&[px[0], px[1], px[2]]);
    }
    RgbImageU8::from_rgb(out_w, out_h, rgb)
}

/// Pure-Rust JPEG APP1 EXIF orientation tag (`0x0112`) reader (`1..=8`, defaults to `1`).
fn read_jpeg_exif_orientation(bytes: &[u8]) -> u8 {
    if bytes.len() < 14 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return 1;
    }
    let mut pos = 2usize;
    while pos + 4 <= bytes.len() {
        if bytes[pos] != 0xFF {
            break;
        }
        let marker = bytes[pos + 1];
        if marker == 0xFF {
            pos += 1;
            continue;
        }
        if marker == 0xDA || marker == 0xD9 {
            break;
        }
        let seg_len = u16::from_be_bytes([bytes[pos + 2], bytes[pos + 3]]) as usize;
        if seg_len < 2 || pos + 2 + seg_len > bytes.len() {
            break;
        }
        if marker == 0xE1 && seg_len >= 16 {
            let seg = &bytes[pos + 4..pos + 2 + seg_len];
            if seg.starts_with(b"Exif\0\0") {
                let tiff = &seg[6..];
                if tiff.len() >= 8 {
                    let le = match &tiff[0..2] {
                        b"II" => true,
                        b"MM" => false,
                        _ => return 1,
                    };
                    let rd16 = |o: usize| -> Option<u16> {
                        let b = tiff.get(o..o + 2)?;
                        Some(if le {
                            u16::from_le_bytes([b[0], b[1]])
                        } else {
                            u16::from_be_bytes([b[0], b[1]])
                        })
                    };
                    let rd32 = |o: usize| -> Option<u32> {
                        let b = tiff.get(o..o + 4)?;
                        Some(if le {
                            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
                        } else {
                            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
                        })
                    };
                    if rd16(2) == Some(42)
                        && let Some(ifd_off) = rd32(4).map(|x| x as usize)
                        && let Some(n_entries) = rd16(ifd_off).map(|x| x as usize)
                    {
                        for i in 0..n_entries.min(64) {
                            let e_off = ifd_off + 2 + i * 12;
                            if rd16(e_off) == Some(0x0112)
                                && let Some(v) = rd16(e_off + 8)
                                && (1..=8).contains(&v)
                            {
                                return v as u8;
                            }
                        }
                    }
                }
            }
        }
        pos += 2 + seg_len;
    }
    1
}

/// Universal media & document ingestion dispatcher.
/// Converts raw bytes (image, SVG, PDF, DOCX, PPTX, XLSX, ODT, ODP, ODS, EPUB, CSV/TSV, HTML,
/// RTF, Markdown, or UTF-8 text/code) into an ordered list of `IngestedSegment`s.
pub fn ingest_bytes(
    bytes: &[u8],
    mime_hint: Option<&str>,
    filename_hint: Option<&str>,
    pdf_opts: &PdfIngestOptions,
) -> Result<Vec<IngestedSegment>, MediaError> {
    if bytes.is_empty() {
        return Err(MediaError::EmptyInput);
    }

    let mime_lc = mime_hint.map(|s| s.trim().to_ascii_lowercase());
    let ext_lc = filename_hint
        .and_then(|f| f.rsplit_once('.').map(|(_, e)| e.trim().to_ascii_lowercase()));

    // 1. PDF (%PDF- magic or MIME/ext)
    if bytes.starts_with(b"%PDF-")
        || mime_lc.as_deref() == Some("application/pdf")
        || ext_lc.as_deref() == Some("pdf")
    {
        return pdf::ingest_pdf(bytes, filename_hint, pdf_opts);
    }

    // 2. Raster or Vector Images (magic bytes or image/* MIME)
    if is_raster_magic(bytes)
        || is_svg_payload(bytes, mime_lc.as_deref())
        || mime_lc.as_deref().is_some_and(|m| m.starts_with("image/"))
        || matches!(
            ext_lc.as_deref(),
            Some("png" | "jpg" | "jpeg" | "webp" | "gif" | "bmp" | "tif" | "tiff" | "svg")
        )
    {
        let img = decode_image_bytes(bytes, mime_lc.as_deref())?;
        return Ok(vec![IngestedSegment::Image(Arc::new(img))]);
    }

    // 3. ZIP-backed Office / OpenDocument / EPUB / XLSX archives & legacy XLS (OLE2 magic)
    if bytes.starts_with(b"PK\x03\x04")
        || bytes.starts_with(&[0xD0, 0xCF, 0x11, 0xE0])
        || matches!(
            ext_lc.as_deref(),
            Some("docx" | "pptx" | "xlsx" | "xls" | "odt" | "odp" | "ods" | "epub")
        )
        || mime_lc.as_deref().is_some_and(|m| {
            m.contains("officedocument")
                || m.contains("opendocument")
                || m.contains("ms-excel")
                || m.contains("epub")
        })
    {
        return office::ingest_office_or_archive(
            bytes,
            mime_lc.as_deref(),
            ext_lc.as_deref(),
            filename_hint,
        );
    }

    // 4. CSV / TSV / HTML / RTF / Plain Text / Markdown / Code
    if let Ok(text) = std::str::from_utf8(bytes) {
        let title = filename_hint.unwrap_or("document");
        if matches!(ext_lc.as_deref(), Some("csv"))
            || mime_lc.as_deref() == Some("text/csv")
        {
            return Ok(vec![IngestedSegment::Text(office::format_delimited_table(
                text, b',', title,
            ))]);
        }
        if matches!(ext_lc.as_deref(), Some("tsv"))
            || mime_lc.as_deref() == Some("text/tab-separated-values")
        {
            return Ok(vec![IngestedSegment::Text(office::format_delimited_table(
                text, b'\t', title,
            ))]);
        }
        if matches!(ext_lc.as_deref(), Some("html" | "htm" | "xhtml"))
            || mime_lc.as_deref().is_some_and(|m| m.contains("html"))
        {
            return Ok(vec![IngestedSegment::Text(format!(
                "[Document: {title}]\n{}",
                office::extract_html_text(text)
            ))]);
        }
        if matches!(ext_lc.as_deref(), Some("rtf"))
            || mime_lc.as_deref().is_some_and(|m| m.contains("rtf"))
            || text.trim_start().starts_with("{\\rtf")
        {
            return Ok(vec![IngestedSegment::Text(format!(
                "[Document: {title}]\n{}",
                office::strip_rtf(text)
            ))]);
        }
        return Ok(vec![IngestedSegment::Text(format!(
            "[Document: {title}]\n{text}"
        ))]);
    }

    Err(MediaError::Unsupported(
        filename_hint
            .or(mime_hint)
            .unwrap_or("binary payload")
            .to_owned(),
    ))
}

fn is_raster_magic(bytes: &[u8]) -> bool {
    bytes.starts_with(b"\x89PNG\r\n\x1a\n")
        || bytes.starts_with(&[0xFF, 0xD8, 0xFF])
        || (bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP")
        || bytes.starts_with(b"GIF87a")
        || bytes.starts_with(b"GIF89a")
        || bytes.starts_with(b"BM")
        || bytes.starts_with(b"II*\0")
        || bytes.starts_with(b"MM\0*")
}

#[cfg(test)]
mod tests {
    use super::*;
    use airig_gguf::{GgufFile, MmprojHyperParams, MmprojProjectorType};
    use lopdf::dictionary;
    use std::io::{Cursor, Write};
    use std::path::PathBuf;

    fn make_synthetic_png(w: u32, h: u32) -> Vec<u8> {
        let mut img = image::RgbaImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let r = ((x * 255) / w.max(1)) as u8;
                let g = ((y * 255) / h.max(1)) as u8;
                img.put_pixel(x, y, image::Rgba([r, g, 128, 255]));
            }
        }
        let mut out = Vec::new();
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut Cursor::new(&mut out), image::ImageFormat::Png)
            .expect("encode png");
        out
    }

    fn make_minimal_pdf(text: &str) -> Vec<u8> {
        let mut doc = lopdf::Document::with_version("1.5");
        let pages_id = doc.new_object_id();
        let font_id = doc.add_object(lopdf::dictionary! {
            "Type" => "Font",
            "Subtype" => "Type1",
            "BaseFont" => "Helvetica",
        });
        let resources_id = doc.add_object(lopdf::dictionary! {
            "Font" => lopdf::dictionary! {
                "F1" => font_id,
            },
        });
        let content = lopdf::content::Content {
            operations: vec![
                lopdf::content::Operation::new("BT", vec![]),
                lopdf::content::Operation::new("Tf", vec!["F1".into(), 18.into()]),
                lopdf::content::Operation::new("Td", vec![50.into(), 700.into()]),
                lopdf::content::Operation::new("Tj", vec![lopdf::Object::string_literal(text)]),
                lopdf::content::Operation::new("ET", vec![]),
            ],
        };
        let content_id = doc.add_object(lopdf::Stream::new(
            lopdf::dictionary! {},
            content.encode().unwrap(),
        ));
        let page_id = doc.add_object(lopdf::dictionary! {
            "Type" => "Page",
            "Parent" => pages_id,
            "Contents" => content_id,
        });
        let pages = lopdf::dictionary! {
            "Type" => "Pages",
            "Kids" => vec![page_id.into()],
            "Count" => 1,
            "Resources" => resources_id,
            "MediaBox" => vec![0.into(), 0.into(), 595.into(), 842.into()],
        };
        doc.objects.insert(pages_id, lopdf::Object::Dictionary(pages));
        let catalog_id = doc.add_object(lopdf::dictionary! {
            "Type" => "Catalog",
            "Pages" => pages_id,
        });
        doc.trailer.set("Root", catalog_id);
        let mut buf = Vec::new();
        doc.save_to(&mut buf).expect("save pdf");
        buf
    }

    #[test]
    fn test_png_svg_data_uri_and_mmproj_preprocess() {
        let png = make_synthetic_png(640, 480);
        let b64 = {
            use base64::Engine as _;
            format!(
                "data:image/png;base64,{}",
                base64::engine::general_purpose::STANDARD.encode(&png)
            )
        };
        let (mime, raw) = decode_data_uri_or_base64(&b64).expect("decode data uri");
        assert_eq!(mime.as_deref(), Some("image/png"));
        let rgb = decode_image_bytes(&raw, mime.as_deref()).expect("decode png");
        assert_eq!((rgb.width, rgb.height), (640, 480));

        // SVG rendering
        let svg = br##"<svg xmlns="http://www.w3.org/2000/svg" width="200" height="100"><rect width="200" height="100" fill="#2266cc"/></svg>"##;
        let svg_img = decode_image_bytes(svg, Some("image/svg+xml")).expect("render svg");
        assert!(svg_img.width >= 200 && svg_img.height >= 100);

        // Preprocess against real local mmproj headers if available, else synthetic hparams
        let dsv41_hp = std::env::var_os("HOME")
            .map(|h| PathBuf::from(h).join("models/deepseek-v4.1-flash-1214/mmproj-BF16.gguf"));
        let hp_ds = if let Some(dsv41_hp) = dsv41_hp.filter(|p| p.is_file()) {
            MmprojHyperParams::from_gguf(&GgufFile::open(&dsv41_hp).unwrap()).unwrap()
        } else {
            MmprojHyperParams {
                name: "dsv41".into(),
                projector_type: MmprojProjectorType::DeepSeek41V,
                projection_dim: 5120,
                image_size: 672,
                patch_size: 14,
                n_embd: 1024,
                n_ff: 2816,
                n_layer: 32,
                n_head: 16,
                head_dim: 64,
                ln_eps: 1e-6,
                rope_theta: 10_000.0,
                use_silu: true,
                use_gelu: false,
                n_merge: 3,
                image_mean: [0.5; 3],
                image_std: [0.5; 3],
                image_min_pixels: 295_936,
                image_max_pixels: 1024 * 14 * 14 * 9,
                max_image_tokens: 1024,
                is_deepstack_layers: vec![false; 32],
                has_temporal_patch_1: false,
                has_position_embd: false,
                pos_embd_grid_side: 0,
            }
        };
        let prep_ds = preprocess_image_for_mmproj(&rgb, &hp_ds);
        assert_eq!(
            prep_ds.n_llm_tokens,
            prep_ds.llm_h * (prep_ds.llm_w + 1) + 2
        );
        assert!(prep_ds.n_llm_tokens <= 1024);
        assert_eq!(
            prep_ds.patches_f32.len(),
            prep_ds.patches_w * prep_ds.patches_h * 3 * 14 * 14
        );

        let hp_qw = MmprojHyperParams {
            name: "qwen38".into(),
            projector_type: MmprojProjectorType::Qwen3VlMerger,
            projection_dim: 2560,
            image_size: 768,
            patch_size: 16,
            n_embd: 1152,
            n_ff: 4304,
            n_layer: 27,
            n_head: 16,
            head_dim: 72,
            ln_eps: 1e-6,
            rope_theta: 10_000.0,
            use_silu: false,
            use_gelu: true,
            n_merge: 2,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            image_min_pixels: 64 * 16 * 16 * 4,
            image_max_pixels: 1280 * 16 * 16 * 4,
            max_image_tokens: 1280,
            is_deepstack_layers: vec![false; 27],
            has_temporal_patch_1: true,
            has_position_embd: true,
            pos_embd_grid_side: 48,
        };
        let prep_qw = preprocess_image_for_mmproj(&rgb, &hp_qw);
        assert_eq!(prep_qw.patches_w % 2, 0);
        assert_eq!(prep_qw.patches_h % 2, 0);
        assert_eq!(prep_qw.n_llm_tokens, prep_qw.llm_w * prep_qw.llm_h);
        assert_eq!(
            prep_qw.patches_f32.len(),
            prep_qw.patches_w * prep_qw.patches_h * 3 * 16 * 16
        );
    }

    #[test]
    fn test_pdf_hybrid_and_docx_with_inline_image() {
        let pdf_bytes = make_minimal_pdf("AI-Rig RDNA4 Multimodal Test");
        let segs = ingest_bytes(
            &pdf_bytes,
            Some("application/pdf"),
            Some("spec.pdf"),
            &PdfIngestOptions::default(),
        )
        .expect("ingest pdf");
        let has_img = segs.iter().any(|s| matches!(s, IngestedSegment::Image(_)));
        let combined_txt: String = segs
            .iter()
            .filter_map(|s| match s {
                IngestedSegment::Text(t) => Some(t.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(has_img, "hybrid PDF mode must emit rendered page image");
        assert!(
            combined_txt.contains("AI-Rig RDNA4 Multimodal Test"),
            "hybrid PDF mode must extract digital text: got {combined_txt}"
        );

        // Synthetic DOCX containing text + embedded word/media/image1.png
        let png = make_synthetic_png(64, 64);
        let mut docx_buf = Cursor::new(Vec::new());
        {
            let mut zw = zip::ZipWriter::new(&mut docx_buf);
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("word/_rels/document.xml.rels", opts).unwrap();
            zw.write_all(
                br#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId7" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/image1.png"/>
</Relationships>"#,
            )
            .unwrap();
            zw.start_file("word/document.xml", opts).unwrap();
            zw.write_all(
                br#"<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
            xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
            xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <w:body>
    <w:p><w:r><w:t>Architecture Diagram Below:</w:t></w:r></w:p>
    <w:p><w:r><w:drawing><a:blip r:embed="rId7"/></w:drawing></w:r></w:p>
    <w:p><w:r><w:t>Post-figure summary paragraph.</w:t></w:r></w:p>
  </w:body>
</w:document>"#,
            )
            .unwrap();
            zw.start_file("word/media/image1.png", opts).unwrap();
            zw.write_all(&png).unwrap();
            zw.finish().unwrap();
        }
        let docx_segs = ingest_bytes(
            docx_buf.get_ref(),
            None,
            Some("design.docx"),
            &PdfIngestOptions::default(),
        )
        .expect("ingest docx");
        assert_eq!(
            docx_segs
                .iter()
                .filter(|s| matches!(s, IngestedSegment::Image(_)))
                .count(),
            1,
            "DOCX inline embedded image should be extracted"
        );
        let docx_txt: String = docx_segs
            .iter()
            .filter_map(|s| match s {
                IngestedSegment::Text(t) => Some(t.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(docx_txt.contains("Architecture Diagram Below:"));
        assert!(docx_txt.contains("Post-figure summary paragraph."));
    }
}
