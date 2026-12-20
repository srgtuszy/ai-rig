use crate::dsv41_chat::DSV41_IMG;
use airig_gguf::{BpeTokenizer, MmprojHyperParams, resolve_cache_home};
use airig_media::{
    IngestedSegment, PageRange, PdfIngestOptions, PdfMode, RgbImageU8, compute_media_span_sha256,
    decode_data_uri_or_base64, estimate_image_llm_tokens, ingest_bytes,
};
use airig_models::{EncodedImageEmbeddings, PromptMediaSpan};
use airig_scheduler::MediaSpanMeta;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

const DEFAULT_FILE_STORE_MB: u64 = 2048;
const DEFAULT_MAX_PDF_VISUAL_PAGES: usize = 16;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StoredFileMeta {
    pub id: String,
    pub object: String,
    pub bytes: u64,
    pub created_at: u64,
    pub filename: String,
    pub purpose: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
}

pub struct LocalFileStore {
    dir: PathBuf,
    max_bytes: u64,
}

impl LocalFileStore {
    pub fn from_env() -> Self {
        let dir = std::env::var("AIRIG_FILE_STORE_DIR")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| resolve_cache_home().join("files"));
        let mb = std::env::var("AIRIG_FILE_STORE_MB")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_FILE_STORE_MB);
        let max_bytes = mb.saturating_mul(1024 * 1024);
        if max_bytes > 0 {
            let _ = std::fs::create_dir_all(&dir);
        }
        Self { dir, max_bytes }
    }

    pub fn with_dir(dir: PathBuf, max_bytes: u64) -> Self {
        if max_bytes > 0 {
            let _ = std::fs::create_dir_all(&dir);
        }
        Self { dir, max_bytes }
    }

    fn sanitize_id(file_id: &str) -> Option<&str> {
        let trimmed = file_id.trim();
        if !trimmed.starts_with("file_") || trimmed.len() > 96 || trimmed.len() < 12 {
            return None;
        }
        if !trimmed[5..].bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        Some(trimmed)
    }

    fn bin_path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.bin"))
    }

    fn meta_path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.json"))
    }

    pub fn store_bytes(
        &self,
        bytes: &[u8],
        filename: Option<&str>,
        purpose: Option<&str>,
        mime_type: Option<&str>,
    ) -> Result<StoredFileMeta, String> {
        if bytes.is_empty() {
            return Err("uploaded file payload is empty".into());
        }
        if self.max_bytes > 0 && (bytes.len() as u64) > self.max_bytes {
            return Err(format!(
                "uploaded file ({} B) exceeds AIRIG_FILE_STORE_MB budget ({} B)",
                bytes.len(),
                self.max_bytes
            ));
        }
        std::fs::create_dir_all(&self.dir).map_err(|e| format!("create file store dir: {e}"))?;

        let mut hasher = Sha256::new();
        hasher.update(bytes);
        let hex = hex_encode(&hasher.finalize());
        let id = format!("file_{hex}");
        let created_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let clean_name = filename
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .and_then(|s| Path::new(s).file_name().and_then(|n| n.to_str()))
            .unwrap_or("upload.bin")
            .to_owned();
        let meta = StoredFileMeta {
            id: id.clone(),
            object: "file".to_owned(),
            bytes: bytes.len() as u64,
            created_at,
            filename: clean_name,
            purpose: purpose
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("user_data")
                .to_owned(),
            mime_type: mime_type
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_ascii_lowercase),
        };

        let bp = self.bin_path(&id);
        if !bp.is_file() {
            let tmp_b = self.dir.join(format!("{id}.bin.tmp.{}", std::process::id()));
            std::fs::write(&tmp_b, bytes).map_err(|e| format!("write file payload: {e}"))?;
            std::fs::rename(&tmp_b, &bp).map_err(|e| format!("commit file payload: {e}"))?;
        }
        let mp = self.meta_path(&id);
        let meta_json =
            serde_json::to_vec_pretty(&meta).map_err(|e| format!("serialize file meta: {e}"))?;
        let tmp_m = self
            .dir
            .join(format!("{id}.json.tmp.{}", std::process::id()));
        std::fs::write(&tmp_m, &meta_json).map_err(|e| format!("write file meta: {e}"))?;
        std::fs::rename(&tmp_m, &mp).map_err(|e| format!("commit file meta: {e}"))?;

        self.enforce_budget(Some(&id));
        Ok(meta)
    }

    pub fn get_meta(&self, file_id: &str) -> Option<StoredFileMeta> {
        let id = Self::sanitize_id(file_id)?;
        if !self.bin_path(id).is_file() {
            return None;
        }
        let raw = std::fs::read(self.meta_path(id)).ok()?;
        serde_json::from_slice(&raw).ok()
    }

    pub fn read_file(&self, file_id: &str) -> Result<(StoredFileMeta, Vec<u8>), String> {
        let Some(id) = Self::sanitize_id(file_id) else {
            return Err(format!("invalid file_id '{file_id}'"));
        };
        let meta = self
            .get_meta(id)
            .ok_or_else(|| format!("file '{id}' not found in local store"))?;
        let bytes = std::fs::read(self.bin_path(id))
            .map_err(|e| format!("failed to read '{id}': {e}"))?;
        Ok((meta, bytes))
    }

    pub fn delete_file(&self, file_id: &str) -> Option<String> {
        let id = Self::sanitize_id(file_id)?;
        let bp = self.bin_path(id);
        let mp = self.meta_path(id);
        let existed = bp.is_file() || mp.is_file();
        let _ = std::fs::remove_file(bp);
        let _ = std::fs::remove_file(mp);
        existed.then(|| id.to_owned())
    }

    pub fn list_files(&self) -> Vec<StoredFileMeta> {
        let Ok(rd) = std::fs::read_dir(&self.dir) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for entry in rd.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            if let Ok(raw) = std::fs::read(&p)
                && let Ok(meta) = serde_json::from_slice::<StoredFileMeta>(&raw)
                && self.bin_path(&meta.id).is_file()
            {
                out.push(meta);
            }
        }
        out.sort_by(|a, b| b.created_at.cmp(&a.created_at).then_with(|| a.id.cmp(&b.id)));
        out
    }

    fn enforce_budget(&self, keep_id: Option<&str>) {
        if self.max_bytes == 0 {
            return;
        }
        let Ok(rd) = std::fs::read_dir(&self.dir) else {
            return;
        };
        let mut bins: Vec<(String, PathBuf, u64, SystemTime)> = Vec::new();
        let mut total = 0u64;
        for entry in rd.flatten() {
            let p = entry.path();
            let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let Some(stem) = name.strip_suffix(".bin") else {
                continue;
            };
            if let Ok(md) = entry.metadata() {
                let len = md.len();
                let mtime = md.modified().unwrap_or(UNIX_EPOCH);
                total = total.saturating_add(len);
                bins.push((stem.to_owned(), p, len, mtime));
            }
        }
        if total <= self.max_bytes {
            return;
        }
        bins.sort_by_key(|(_, _, _, mtime)| *mtime);
        for (id, bp, len, _) in bins {
            if total <= self.max_bytes {
                break;
            }
            if keep_id == Some(id.as_str()) {
                continue;
            }
            if std::fs::remove_file(&bp).is_ok() {
                let _ = std::fs::remove_file(self.meta_path(&id));
                total = total.saturating_sub(len);
            }
        }
    }
}

pub fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Parse `POST /v1/files` payload supporting `multipart/form-data`, `application/json`,
/// or raw binary uploads (`X-File-Name` / `Content-Type`).
pub fn parse_file_upload_request(
    headers: &HashMap<String, String>,
    body: &[u8],
) -> Result<(Vec<u8>, Option<String>, Option<String>, Option<String>), String> {
    if body.is_empty() {
        return Err("empty upload body".into());
    }
    let ctype = headers
        .get("content-type")
        .map(String::as_str)
        .unwrap_or("");
    let ctype_lc = ctype.to_ascii_lowercase();

    if ctype_lc.starts_with("multipart/form-data") {
        let boundary = extract_multipart_boundary(ctype)
            .ok_or_else(|| "multipart/form-data missing boundary parameter".to_owned())?;
        return parse_multipart_file_upload(body, &boundary);
    }

    if ctype_lc.starts_with("application/json") || (ctype.is_empty() && body.first() == Some(&b'{'))
    {
        let v: Value =
            serde_json::from_slice(body).map_err(|e| format!("invalid JSON upload: {e}"))?;
        let raw_data = v
            .get("data")
            .or_else(|| v.get("file_data"))
            .or_else(|| v.get("content"))
            .and_then(Value::as_str)
            .ok_or_else(|| "JSON file upload missing 'data' or 'file_data' field".to_owned())?;
        let (uri_mime, bytes) =
            decode_data_uri_or_base64(raw_data).map_err(|e| format!("invalid base64 data: {e}"))?;
        let filename = v
            .get("filename")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let purpose = v
            .get("purpose")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let mime = v
            .get("mime_type")
            .or_else(|| v.get("media_type"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned)
            .or(uri_mime);
        return Ok((bytes, filename, purpose, mime));
    }

    let filename = headers
        .get("x-file-name")
        .or_else(|| headers.get("x-filename"))
        .cloned();
    let purpose = headers.get("x-file-purpose").cloned();
    let mime = (!ctype.is_empty())
        .then(|| ctype.split(';').next().unwrap_or(ctype).trim().to_owned())
        .filter(|m| !m.eq_ignore_ascii_case("application/octet-stream"));
    Ok((body.to_vec(), filename, purpose, mime))
}

fn extract_multipart_boundary(content_type: &str) -> Option<String> {
    for part in content_type.split(';').skip(1) {
        let trimmed = part.trim();
        if let Some((k, v)) = trimmed.split_once('=')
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

fn parse_multipart_file_upload(
    body: &[u8],
    boundary: &str,
) -> Result<(Vec<u8>, Option<String>, Option<String>, Option<String>), String> {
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
        return Err("malformed multipart/form-data payload (missing boundary markers)".into());
    }

    let mut file_bytes: Option<Vec<u8>> = None;
    let mut filename: Option<String> = None;
    let mut mime_type: Option<String> = None;
    let mut purpose: Option<String> = None;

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
        let mut part_filename: Option<String> = None;
        let mut part_ctype: Option<String> = None;
        for line in hdr_str.lines() {
            let Some((hk, hv)) = line.split_once(':') else {
                continue;
            };
            let hk_lc = hk.trim().to_ascii_lowercase();
            let hv_tr = hv.trim();
            if hk_lc == "content-disposition" {
                for attr in hv_tr.split(';').skip(1) {
                    if let Some((ak, av)) = attr.trim().split_once('=') {
                        let ak_lc = ak.trim().to_ascii_lowercase();
                        let val = av.trim().trim_matches('"').trim_matches('\'').to_owned();
                        if ak_lc == "name" {
                            field_name = Some(val);
                        } else if ak_lc == "filename" {
                            part_filename = Some(val);
                        }
                    }
                }
            } else if hk_lc == "content-type" {
                let ct = hv_tr.split(';').next().unwrap_or(hv_tr).trim();
                if !ct.is_empty() && !ct.eq_ignore_ascii_case("application/octet-stream") {
                    part_ctype = Some(ct.to_ascii_lowercase());
                }
            }
        }

        match field_name.as_deref() {
            Some("purpose") => {
                purpose = Some(String::from_utf8_lossy(payload).trim().to_owned());
            }
            Some("file") | _ if part_filename.is_some() && file_bytes.is_none() => {
                file_bytes = Some(payload.to_vec());
                filename = part_filename;
                mime_type = part_ctype;
            }
            _ => {}
        }
    }

    let bytes =
        file_bytes.ok_or_else(|| "multipart/form-data missing 'file' field".to_owned())?;
    Ok((bytes, filename, purpose, mime_type))
}

/// Zero-allocation fast-path scan: returns `false` on 100% of pure-text chat requests.
pub fn messages_need_media_ingest(messages: &[Value]) -> bool {
    for m in messages {
        if let Some(c) = m.get("content")
            && value_contains_media_block(c)
        {
            return true;
        }
        if let Some(cb) = m.get("content_blocks")
            && value_contains_media_block(cb)
        {
            return true;
        }
    }
    false
}

fn value_contains_media_block(val: &Value) -> bool {
    let Some(arr) = val.as_array() else {
        return false;
    };
    for item in arr {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let ty = obj.get("type").and_then(Value::as_str).unwrap_or("");
        if matches!(
            ty,
            "image"
                | "image_url"
                | "input_image"
                | "file"
                | "input_file"
                | "document"
                | "airig_vision_span"
        ) || obj.contains_key("image")
            || obj.contains_key("image_url")
            || obj.contains_key("file")
            || obj.contains_key("file_id")
            || obj.contains_key("file_data")
        {
            return true;
        }
        if ty == "tool_result"
            && let Some(nested) = obj.get("content")
            && value_contains_media_block(nested)
        {
            return true;
        }
    }
    false
}

/// Expand all image, PDF, and Office/document blocks across `messages` into normalized
/// `text` and `airig_vision_span` blocks plus ordered `Arc<RgbImageU8>` buffers ready for ViT encoding.
pub fn ingest_chat_messages(
    messages: &[Value],
    file_store: &LocalFileStore,
    vision_hp: Option<&MmprojHyperParams>,
    is_deepseek41: bool,
) -> Result<(Vec<Value>, Vec<Arc<RgbImageU8>>), String> {
    let mut out_msgs = Vec::with_capacity(messages.len());
    let mut pending_images: Vec<Arc<RgbImageU8>> = Vec::new();
    let default_max_pages = std::env::var("AIRIG_MAX_PDF_VISUAL_PAGES")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_MAX_PDF_VISUAL_PAGES);

    for msg in messages {
        let Some(obj) = msg.as_object() else {
            out_msgs.push(msg.clone());
            continue;
        };
        let mut new_obj = obj.clone();
        if let Some(c) = obj.get("content")
            && value_contains_media_block(c)
        {
            let expanded = expand_content_array(
                c,
                file_store,
                vision_hp,
                is_deepseek41,
                default_max_pages,
                &mut pending_images,
            )?;
            new_obj.insert("content".to_owned(), expanded);
        }
        if let Some(cb) = obj.get("content_blocks")
            && value_contains_media_block(cb)
        {
            let expanded = expand_content_array(
                cb,
                file_store,
                vision_hp,
                is_deepseek41,
                default_max_pages,
                &mut pending_images,
            )?;
            new_obj.insert("content_blocks".to_owned(), expanded);
        }
        out_msgs.push(Value::Object(new_obj));
    }

    Ok((out_msgs, pending_images))
}

fn expand_content_array(
    val: &Value,
    file_store: &LocalFileStore,
    vision_hp: Option<&MmprojHyperParams>,
    is_deepseek41: bool,
    default_max_pages: usize,
    pending_images: &mut Vec<Arc<RgbImageU8>>,
) -> Result<Value, String> {
    let Some(arr) = val.as_array() else {
        return Ok(val.clone());
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(obj) = item.as_object() else {
            out.push(item.clone());
            continue;
        };
        let ty = obj.get("type").and_then(Value::as_str).unwrap_or("");
        if ty == "tool_result" {
            let mut tr = obj.clone();
            if let Some(nested) = obj.get("content")
                && value_contains_media_block(nested)
            {
                let exp = expand_content_array(
                    nested,
                    file_store,
                    vision_hp,
                    is_deepseek41,
                    default_max_pages,
                    pending_images,
                )?;
                tr.insert("content".to_owned(), exp);
            }
            out.push(Value::Object(tr));
            continue;
        }

        if matches!(ty, "image" | "image_url" | "input_image")
            || obj.contains_key("image")
            || obj.contains_key("image_url")
        {
            let (bytes, mime_hint, filename_hint) = resolve_image_block_bytes(item, file_store)?;
            let mut pdf_opts = PdfIngestOptions {
                mode: if vision_hp.is_some() {
                    PdfMode::Hybrid
                } else {
                    PdfMode::Text
                },
                pages: None,
                max_visual_pages: default_max_pages,
                ..PdfIngestOptions::default()
            };
            apply_block_pdf_overrides(item, &mut pdf_opts, vision_hp.is_some())?;
            let segs = ingest_bytes(
                &bytes,
                mime_hint.as_deref(),
                filename_hint.as_deref(),
                &pdf_opts,
            )
            .map_err(|e| format!("failed to decode media attachment: {e}"))?;
            append_ingested_segments(
                segs,
                vision_hp,
                is_deepseek41,
                &mut out,
                pending_images,
            )?;
            continue;
        }

        if matches!(ty, "file" | "input_file" | "document")
            || obj.contains_key("file")
            || obj.contains_key("file_id")
            || obj.contains_key("file_data")
        {
            if let Some(inline_text) = extract_inline_document_text(item) {
                let title = item
                    .get("title")
                    .or_else(|| item.get("filename"))
                    .and_then(Value::as_str)
                    .unwrap_or("document");
                out.push(json!({
                    "type": "text",
                    "text": format!("[Document: {title}]\n{inline_text}")
                }));
                continue;
            }
            let (bytes, mime_hint, filename_hint) = resolve_document_block_bytes(item, file_store)?;
            let mut pdf_opts = PdfIngestOptions {
                mode: if vision_hp.is_some() {
                    PdfMode::Hybrid
                } else {
                    PdfMode::Text
                },
                pages: None,
                max_visual_pages: default_max_pages,
                ..PdfIngestOptions::default()
            };
            apply_block_pdf_overrides(item, &mut pdf_opts, vision_hp.is_some())?;
            let segs = ingest_bytes(
                &bytes,
                mime_hint.as_deref(),
                filename_hint.as_deref(),
                &pdf_opts,
            )
            .map_err(|e| format!("failed to decode document attachment: {e}"))?;
            append_ingested_segments(
                segs,
                vision_hp,
                is_deepseek41,
                &mut out,
                pending_images,
            )?;
            continue;
        }

        out.push(item.clone());
    }
    Ok(Value::Array(out))
}

fn append_ingested_segments(
    segs: Vec<IngestedSegment>,
    vision_hp: Option<&MmprojHyperParams>,
    is_deepseek41: bool,
    out_blocks: &mut Vec<Value>,
    pending_images: &mut Vec<Arc<RgbImageU8>>,
) -> Result<(), String> {
    for seg in segs {
        match seg {
            IngestedSegment::Text(text) => {
                if !text.is_empty() {
                    out_blocks.push(json!({
                        "type": "text",
                        "text": text,
                    }));
                }
            }
            IngestedSegment::Image(img) => {
                let Some(hp) = vision_hp else {
                    return Err(
                        "loaded model does not have a vision mmproj adapter enabled; load DeepSeek-V4.1 or Qwen with mmproj to process images or rasterized PDF pages"
                            .into(),
                    );
                };
                let (llm_w, llm_h, n_llm_tokens) =
                    estimate_image_llm_tokens(img.width, img.height, hp);
                let factor = hp.patch_size * hp.n_merge;
                let span_digest = compute_media_span_sha256(
                    hp,
                    llm_w * factor,
                    llm_h * factor,
                    &img.sha256,
                );
                let placeholder = if is_deepseek41 {
                    DSV41_IMG.repeat(n_llm_tokens)
                } else {
                    let mut s =
                        String::with_capacity(30 + n_llm_tokens * "<|image_pad|>".len());
                    s.push_str("<|vision_start|>");
                    for _ in 0..n_llm_tokens {
                        s.push_str("<|image_pad|>");
                    }
                    s.push_str("<|vision_end|>");
                    s
                };
                out_blocks.push(json!({
                    "type": "airig_vision_span",
                    "placeholder": placeholder,
                    "sha256": hex_encode(&span_digest),
                }));
                pending_images.push(img);
            }
        }
    }
    Ok(())
}

fn apply_block_pdf_overrides(
    block: &Value,
    opts: &mut PdfIngestOptions,
    has_vision: bool,
) -> Result<(), String> {
    let sub = block.get("file").unwrap_or(block);
    if let Some(raw_pages) = sub
        .get("pages")
        .or_else(|| block.get("pages"))
        .and_then(Value::as_str)
        && !raw_pages.trim().is_empty()
    {
        let pr = PageRange::parse(raw_pages).map_err(|e| format!("invalid pages range: {e}"))?;
        opts.pages = Some(pr);
    }
    if let Some(mvp) = sub
        .get("max_visual_pages")
        .or_else(|| block.get("max_visual_pages"))
        .and_then(Value::as_u64)
        && mvp > 0
    {
        opts.max_visual_pages = (mvp as usize).min(64);
    }
    if let Some(raw_mode) = sub
        .get("pdf_mode")
        .or_else(|| block.get("pdf_mode"))
        .and_then(Value::as_str)
    {
        match raw_mode.trim().to_ascii_lowercase().as_str() {
            "hybrid" => {
                opts.mode = if has_vision {
                    PdfMode::Hybrid
                } else {
                    PdfMode::Text
                };
            }
            "vision" => {
                if !has_vision {
                    return Err(
                        "pdf_mode='vision' requested, but loaded model has no vision mmproj adapter"
                            .into(),
                    );
                }
                opts.mode = PdfMode::Vision;
            }
            "text" => opts.mode = PdfMode::Text,
            other => {
                return Err(format!(
                    "unsupported pdf_mode '{other}' (expected 'hybrid', 'vision', or 'text')"
                ));
            }
        }
    }
    Ok(())
}

fn extract_inline_document_text(block: &Value) -> Option<String> {
    let src = block.get("source")?;
    if src.get("type").and_then(Value::as_str) == Some("text") {
        return src
            .get("data")
            .or_else(|| src.get("text"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
    }
    None
}

fn resolve_image_block_bytes(
    block: &Value,
    file_store: &LocalFileStore,
) -> Result<(Vec<u8>, Option<String>, Option<String>), String> {
    // 1. Explicit `file_id`
    if let Some(fid) = block
        .get("file_id")
        .or_else(|| block.pointer("/image_url/file_id"))
        .or_else(|| block.pointer("/source/file_id"))
        .and_then(Value::as_str)
    {
        let (meta, bytes) = file_store.read_file(fid)?;
        return Ok((bytes, meta.mime_type, Some(meta.filename)));
    }

    // 2. Anthropic `source: { type: "base64"|"url", media_type, data, url }`
    if let Some(src) = block.get("source") {
        let mime = src
            .get("media_type")
            .or_else(|| src.get("mime_type"))
            .or_else(|| src.get("mimeType"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        if let Some(data) = src.get("data").and_then(Value::as_str) {
            let (uri_mime, bytes) = decode_data_uri_or_base64(data)
                .map_err(|e| format!("invalid image base64: {e}"))?;
            return Ok((bytes, mime.or(uri_mime), None));
        }
        if let Some(u) = src.get("url").and_then(Value::as_str) {
            return resolve_url_or_ref(u, mime, None, file_store);
        }
    }

    // 3. Pi `{ type: "image", data: "<base64>", mimeType: "image/png" }`
    if let Some(data) = block.get("data").and_then(Value::as_str) {
        let mime = block
            .get("mimeType")
            .or_else(|| block.get("mime_type"))
            .or_else(|| block.get("media_type"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let (uri_mime, bytes) =
            decode_data_uri_or_base64(data).map_err(|e| format!("invalid image base64: {e}"))?;
        return Ok((bytes, mime.or(uri_mime), None));
    }

    // 4. OpenAI `image_url: { url: "..." }` or `image_url: "..."` or `image: "..."`
    let url_str = block
        .pointer("/image_url/url")
        .or_else(|| block.get("image_url"))
        .or_else(|| block.get("image"))
        .or_else(|| block.get("url"))
        .and_then(Value::as_str)
        .ok_or_else(|| "image block missing 'image_url', 'source', 'data', or 'file_id'".to_owned())?;
    resolve_url_or_ref(url_str, None, None, file_store)
}

fn resolve_document_block_bytes(
    block: &Value,
    file_store: &LocalFileStore,
) -> Result<(Vec<u8>, Option<String>, Option<String>), String> {
    let sub = block.get("file").unwrap_or(block);
    let filename = sub
        .get("filename")
        .or_else(|| block.get("filename"))
        .or_else(|| block.get("title"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let explicit_mime = sub
        .get("mime_type")
        .or_else(|| sub.get("media_type"))
        .or_else(|| block.get("mime_type"))
        .or_else(|| block.get("media_type"))
        .or_else(|| block.pointer("/source/media_type"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);

    if let Some(fid) = sub
        .get("file_id")
        .or_else(|| block.get("file_id"))
        .or_else(|| block.pointer("/source/file_id"))
        .and_then(Value::as_str)
    {
        let (meta, bytes) = file_store.read_file(fid)?;
        return Ok((
            bytes,
            explicit_mime.or(meta.mime_type),
            filename.or(Some(meta.filename)),
        ));
    }

    if let Some(fd) = sub
        .get("file_data")
        .or_else(|| block.get("file_data"))
        .or_else(|| block.pointer("/source/data"))
        .or_else(|| block.get("data"))
        .and_then(Value::as_str)
    {
        if fd.starts_with("file_") && !fd.contains('/') && !fd.contains(';') {
            let (meta, bytes) = file_store.read_file(fd)?;
            return Ok((
                bytes,
                explicit_mime.or(meta.mime_type),
                filename.or(Some(meta.filename)),
            ));
        }
        let (uri_mime, bytes) = decode_data_uri_or_base64(fd)
            .map_err(|e| format!("invalid document base64/data URI: {e}"))?;
        return Ok((bytes, explicit_mime.or(uri_mime), filename));
    }

    if let Some(u) = sub
        .get("file_url")
        .or_else(|| block.get("url"))
        .or_else(|| block.pointer("/source/url"))
        .and_then(Value::as_str)
    {
        return resolve_url_or_ref(u, explicit_mime, filename, file_store);
    }

    Err("document/file block missing 'file_id', 'file_data', or 'source'".into())
}

fn resolve_url_or_ref(
    raw: &str,
    mime_hint: Option<String>,
    filename_hint: Option<String>,
    file_store: &LocalFileStore,
) -> Result<(Vec<u8>, Option<String>, Option<String>), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("empty media URL".into());
    }
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return Err(
            "remote http(s):// media URLs are disabled on local AI-Rig (SSRF guard); pass a data: URI or upload to POST /v1/files"
                .into(),
        );
    }
    if let Some(file_path_raw) = trimmed.strip_prefix("file://") {
        if std::env::var("AIRIG_ALLOW_LOCAL_FILE_URLS").ok().as_deref() != Some("1") {
            return Err(
                "local file:// media URLs are disabled by default; upload to POST /v1/files, pass a data: URI, or set AIRIG_ALLOW_LOCAL_FILE_URLS=1"
                    .into(),
            );
        }
        let p = PathBuf::from(file_path_raw);
        let bytes = std::fs::read(&p)
            .map_err(|e| format!("failed to read local file '{}': {e}", p.display()))?;
        let fname = filename_hint.or_else(|| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(ToOwned::to_owned)
        });
        return Ok((bytes, mime_hint, fname));
    }
    if trimmed.starts_with("file_") && !trimmed.contains(',') && !trimmed.contains('/') {
        let (meta, bytes) = file_store.read_file(trimmed)?;
        return Ok((
            bytes,
            mime_hint.or(meta.mime_type),
            filename_hint.or(Some(meta.filename)),
        ));
    }
    let (uri_mime, bytes) =
        decode_data_uri_or_base64(trimmed).map_err(|e| format!("invalid data URI/base64: {e}"))?;
    Ok((bytes, mime_hint.or(uri_mime), filename_hint))
}

#[derive(Clone, Copy, Debug)]
pub enum VisionPlaceholderTokens {
    DeepSeek41 { img_tok: u32 },
    Qwen3Vl { v_start: u32, img_pad: u32, v_end: u32 },
}

impl VisionPlaceholderTokens {
    pub fn from_tokenizer(tok: &BpeTokenizer, is_deepseek41: bool) -> Result<Self, String> {
        if is_deepseek41 {
            let img_tok = tok
                .token_id(DSV41_IMG)
                .ok_or_else(|| format!("tokenizer missing {DSV41_IMG} token"))?;
            Ok(Self::DeepSeek41 { img_tok })
        } else {
            let v_start = tok
                .token_id("<|vision_start|>")
                .ok_or_else(|| "tokenizer missing <|vision_start|>".to_owned())?;
            let img_pad = tok
                .token_id("<|image_pad|>")
                .ok_or_else(|| "tokenizer missing <|image_pad|>".to_owned())?;
            let v_end = tok
                .token_id("<|vision_end|>")
                .ok_or_else(|| "tokenizer missing <|vision_end|>".to_owned())?;
            Ok(Self::Qwen3Vl {
                v_start,
                img_pad,
                v_end,
            })
        }
    }
}

pub fn locate_media_spans_by_ids(
    ph: VisionPlaceholderTokens,
    full_ids: &[u32],
    encoded_images: &[Arc<EncodedImageEmbeddings>],
) -> Result<Vec<(usize, Arc<EncodedImageEmbeddings>)>, String> {
    if encoded_images.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(encoded_images.len());
    match ph {
        VisionPlaceholderTokens::DeepSeek41 { img_tok } => {
            let mut cursor = 0usize;
            for (idx, enc) in encoded_images.iter().enumerate() {
                let need = enc.n_tokens;
                let mut found: Option<usize> = None;
                let mut pos = cursor;
                while pos + need <= full_ids.len() {
                    if full_ids[pos] == img_tok {
                        let mut run_end = pos + 1;
                        while run_end < full_ids.len() && full_ids[run_end] == img_tok {
                            run_end += 1;
                        }
                        if run_end - pos >= need {
                            found = Some(pos);
                            break;
                        }
                        pos = run_end;
                    } else {
                        pos += 1;
                    }
                }
                let start = found.ok_or_else(|| {
                    format!(
                        "failed to align DeepSeek-V4.1 image #{idx} ({need} tokens) in prompt tokens"
                    )
                })?;
                out.push((start, Arc::clone(enc)));
                cursor = start + need;
            }
        }
        VisionPlaceholderTokens::Qwen3Vl {
            v_start,
            img_pad,
            v_end,
        } => {
            let mut cursor = 0usize;
            for (idx, enc) in encoded_images.iter().enumerate() {
                let need = enc.n_tokens;
                let mut found: Option<usize> = None;
                let mut pos = cursor;
                while pos + need + 2 <= full_ids.len() {
                    if full_ids[pos] == v_start && full_ids[pos + 1] == img_pad {
                        let pad_start = pos + 1;
                        let mut pad_end = pad_start + 1;
                        while pad_end < full_ids.len() && full_ids[pad_end] == img_pad {
                            pad_end += 1;
                        }
                        if pad_end - pad_start == need && full_ids.get(pad_end) == Some(&v_end) {
                            found = Some(pad_start);
                            break;
                        }
                        pos = pad_end;
                    } else {
                        pos += 1;
                    }
                }
                let start = found.ok_or_else(|| {
                    format!(
                        "failed to align Qwen vision image #{idx} ({need} tokens) in prompt tokens"
                    )
                })?;
                out.push((start, Arc::clone(enc)));
                cursor = start + need + 1;
            }
        }
    }
    Ok(out)
}

fn count_trailing_media_runs_by_ids(
    ph: VisionPlaceholderTokens,
    token_ids: &[u32],
    all_images: &[Arc<EncodedImageEmbeddings>],
) -> Option<usize> {
    if all_images.is_empty() {
        return Some(0);
    }
    match ph {
        VisionPlaceholderTokens::DeepSeek41 { img_tok } => {
            let total_img_toks: usize = token_ids.iter().filter(|&&t| t == img_tok).count();
            if total_img_toks == 0 {
                return Some(0);
            }
            let mut acc = 0usize;
            let mut m = 0usize;
            for enc in all_images.iter().rev() {
                acc += enc.n_tokens;
                m += 1;
                if acc == total_img_toks {
                    return Some(m);
                }
                if acc > total_img_toks {
                    return None;
                }
            }
            None
        }
        VisionPlaceholderTokens::Qwen3Vl {
            v_start, img_pad, ..
        } => {
            let mut runs = 0usize;
            let mut i = 0usize;
            while i + 1 < token_ids.len() {
                if token_ids[i] == v_start && token_ids[i + 1] == img_pad {
                    runs += 1;
                    i += 2;
                    while i < token_ids.len() && token_ids[i] == img_pad {
                        i += 1;
                    }
                } else {
                    i += 1;
                }
            }
            (runs <= all_images.len()).then_some(runs)
        }
    }
}

pub fn resolve_delta_or_full_media_spans_by_ids<F>(
    ph: Option<VisionPlaceholderTokens>,
    existing_session_spans: &[MediaSpanMeta],
    encoded_images: &[Arc<EncodedImageEmbeddings>],
    prompt_ids: &mut Vec<u32>,
    total_prompt_tokens: &mut usize,
    cached_tokens: &mut usize,
    actual_reset: &mut bool,
    build_full_ids: F,
) -> Result<Vec<PromptMediaSpan>, String>
where
    F: FnOnce() -> Vec<u32>,
{
    if encoded_images.is_empty() {
        if !*actual_reset && !existing_session_spans.is_empty() {
            let full_ids = build_full_ids();
            *total_prompt_tokens = full_ids.len();
            *cached_tokens = 0;
            *actual_reset = true;
            *prompt_ids = full_ids;
        }
        return Ok(Vec::new());
    }
    let ph = ph.ok_or_else(|| "vision placeholder token IDs unavailable".to_owned())?;
    let k = encoded_images.len();
    if !*actual_reset && *cached_tokens > 0 {
        if let Some(m) = count_trailing_media_runs_by_ids(ph, prompt_ids, encoded_images) {
            let hist_k = k - m;
            let prefix_ok = existing_session_spans.len() == hist_k
                && existing_session_spans
                    .iter()
                    .zip(&encoded_images[..hist_k])
                    .all(|(meta, enc)| {
                        meta.content_sha256 == enc.span_sha256 && meta.token_len == enc.n_tokens
                    });
            if prefix_ok {
                if m == 0 {
                    return Ok(Vec::new());
                }
                if let Ok(delta_located) =
                    locate_media_spans_by_ids(ph, prompt_ids, &encoded_images[hist_k..])
                {
                    return Ok(delta_located
                        .into_iter()
                        .map(|(off, encoded)| PromptMediaSpan {
                            prompt_token_offset: off,
                            encoded,
                        })
                        .collect());
                }
            }
        }
        let full_ids = build_full_ids();
        *total_prompt_tokens = full_ids.len();
        *cached_tokens = 0;
        *actual_reset = true;
        *prompt_ids = full_ids;
    }

    let full_located = locate_media_spans_by_ids(ph, prompt_ids, encoded_images)?;
    Ok(full_located
        .into_iter()
        .map(|(off, encoded)| PromptMediaSpan {
            prompt_token_offset: off,
            encoded,
        })
        .collect())
}

/// Verify cached prefix media-span integrity (immune to historical `<think>` token length drift!)
/// and extract delta `PromptMediaSpan`s relative to `prompt_ids[0]`.
pub fn resolve_delta_or_full_media_spans<F>(
    tok: &BpeTokenizer,
    is_deepseek41: bool,
    existing_session_spans: &[MediaSpanMeta],
    encoded_images: &[Arc<EncodedImageEmbeddings>],
    prompt_ids: &mut Vec<u32>,
    total_prompt_tokens: &mut usize,
    cached_tokens: &mut usize,
    actual_reset: &mut bool,
    build_full_ids: F,
) -> Result<Vec<PromptMediaSpan>, String>
where
    F: FnOnce() -> Vec<u32>,
{
    let ph = if encoded_images.is_empty() {
        None
    } else {
        Some(VisionPlaceholderTokens::from_tokenizer(tok, is_deepseek41)?)
    };
    resolve_delta_or_full_media_spans_by_ids(
        ph,
        existing_session_spans,
        encoded_images,
        prompt_ids,
        total_prompt_tokens,
        cached_tokens,
        actual_reset,
        build_full_ids,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use airig_gguf::MmprojProjectorType;

    fn dummy_qwen_hp() -> MmprojHyperParams {
        MmprojHyperParams {
            name: "qwen3vl-test".to_owned(),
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
            rope_theta: 10000.0,
            use_silu: false,
            use_gelu: true,
            n_merge: 2,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            image_min_pixels: 65536,
            image_max_pixels: 2097152,
            max_image_tokens: 0,
            is_deepstack_layers: vec![false; 27],
            has_temporal_patch_1: true,
            has_position_embd: true,
            pos_embd_grid_side: 48,
        }
    }

    fn dummy_dsv41_hp() -> MmprojHyperParams {
        MmprojHyperParams {
            name: "dsv41v-test".to_owned(),
            projector_type: MmprojProjectorType::DeepSeek41V,
            projection_dim: 5120,
            image_size: 1024,
            patch_size: 14,
            n_embd: 1024,
            n_ff: 2816,
            n_layer: 32,
            n_head: 16,
            head_dim: 64,
            ln_eps: 1e-5,
            rope_theta: 10000.0,
            use_silu: true,
            use_gelu: false,
            n_merge: 3,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            image_min_pixels: 12096,
            image_max_pixels: 2152080,
            max_image_tokens: 1221,
            is_deepstack_layers: Vec::new(),
            has_temporal_patch_1: false,
            has_position_embd: false,
            pos_embd_grid_side: 0,
        }
    }

    #[test]
    fn multipart_file_store_and_ingestion_roundtrip() {
        let dir = PathBuf::from(format!(
            "/tmp/airig_filestore_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let store = LocalFileStore::with_dir(dir.clone(), 32 * 1024 * 1024);

        let svg = br##"<svg xmlns="http://www.w3.org/2000/svg" width="128" height="96"><rect width="128" height="96" fill="#114488"/></svg>"##;
        let boundary = "----AirigTestBoundary99";
        let mut body = Vec::new();
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nuser_data\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"chart.svg\"\r\nContent-Type: image/svg+xml\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(svg);
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

        let mut headers = HashMap::new();
        headers.insert(
            "content-type".to_owned(),
            format!("multipart/form-data; boundary={boundary}"),
        );
        let (parsed_bytes, fname, purpose, mime) =
            parse_file_upload_request(&headers, &body).expect("parse multipart");
        assert_eq!(parsed_bytes, svg);
        assert_eq!(fname.as_deref(), Some("chart.svg"));
        assert_eq!(purpose.as_deref(), Some("user_data"));
        assert_eq!(mime.as_deref(), Some("image/svg+xml"));

        let meta = store
            .store_bytes(
                &parsed_bytes,
                fname.as_deref(),
                purpose.as_deref(),
                mime.as_deref(),
            )
            .expect("store");
        assert!(meta.id.starts_with("file_"));
        assert_eq!(store.list_files().len(), 1);

        // Text-only fast path must return false
        let text_msgs = vec![json!({"role": "user", "content": "Hello rig!"})];
        assert!(!messages_need_media_ingest(&text_msgs));

        // SSRF check must block remote URLs
        let remote_msgs = vec![json!({
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]
        })];
        assert!(messages_need_media_ingest(&remote_msgs));
        let err = ingest_chat_messages(&remote_msgs, &store, Some(&dummy_qwen_hp()), false)
            .unwrap_err();
        assert!(err.contains("SSRF"));

        // File-ID image ingestion for both Qwen3VL and DeepSeek41V
        let mm_msgs = vec![json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "Inspect this SVG diagram:"},
                {"type": "image_url", "image_url": {"url": meta.id.clone()}}
            ]
        })];
        let (q_msgs, q_imgs) =
            ingest_chat_messages(&mm_msgs, &store, Some(&dummy_qwen_hp()), false)
                .expect("ingest qwen");
        assert_eq!(q_imgs.len(), 1);
        let q_span = &q_msgs[0]["content"][1];
        assert_eq!(q_span["type"], "airig_vision_span");
        assert!(
            q_span["placeholder"]
                .as_str()
                .unwrap()
                .starts_with("<|vision_start|><|image_pad|>")
        );

        let (d_msgs, d_imgs) =
            ingest_chat_messages(&mm_msgs, &store, Some(&dummy_dsv41_hp()), true)
                .expect("ingest dsv41");
        assert_eq!(d_imgs.len(), 1);
        let d_span = &d_msgs[0]["content"][1];
        assert!(
            d_span["placeholder"]
                .as_str()
                .unwrap()
                .starts_with(DSV41_IMG)
        );

        assert_eq!(store.delete_file(&meta.id).as_deref(), Some(meta.id.as_str()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prefix_media_span_reconciliation_guards_edited_images() {
        let enc_a = Arc::new(EncodedImageEmbeddings {
            span_sha256: [0x11; 32],
            n_tokens: 4,
            n_embd: 2560,
            llm_h: 2,
            llm_w: 2,
            embd_bf16: vec![0u16; 4 * 2560],
        });
        let enc_b = Arc::new(EncodedImageEmbeddings {
            span_sha256: [0x22; 32],
            n_tokens: 4,
            n_embd: 2560,
            llm_h: 2,
            llm_w: 2,
            embd_bf16: vec![0u16; 4 * 2560],
        });
        let existing = vec![MediaSpanMeta {
            token_start: 2,
            token_len: 4,
            llm_h: 2,
            llm_w: 2,
            content_sha256: [0x11; 32],
        }];
        let ph = Some(VisionPlaceholderTokens::Qwen3Vl {
            v_start: 248053,
            img_pad: 248056,
            v_end: 248054,
        });
        let full_ids = vec![
            10, 11, 248053, 248056, 248056, 248056, 248056, 248054, 12, 13, 20, 21,
        ];

        // Case 1: Turn 1 image matches `enc_a` (even when GPU cached=150 due to <think> tokens!);
        // Turn 2 adds pure text `[20, 21]`
        let imgs_ok = vec![Arc::clone(&enc_a)];
        let mut prompt_ids = vec![20, 21];
        let mut total = 152usize;
        let mut cached = 150usize;
        let mut reset = false;
        let delta_spans = resolve_delta_or_full_media_spans_by_ids(
            ph,
            &existing,
            &imgs_ok,
            &mut prompt_ids,
            &mut total,
            &mut cached,
            &mut reset,
            || full_ids.clone(),
        )
        .expect("reconcile ok");
        assert!(!reset);
        assert_eq!(cached, 150);
        assert_eq!(prompt_ids, vec![20, 21]);
        assert!(delta_spans.is_empty());

        // Case 2: Turn 1 image edited to `enc_b` (`0x22` != `0x11`) -> forces full reset!
        let imgs_edited = vec![Arc::clone(&enc_b)];
        let mut prompt_ids2 = vec![20, 21];
        let mut total2 = 152usize;
        let mut cached2 = 150usize;
        let mut reset2 = false;
        let delta_spans2 = resolve_delta_or_full_media_spans_by_ids(
            ph,
            &existing,
            &imgs_edited,
            &mut prompt_ids2,
            &mut total2,
            &mut cached2,
            &mut reset2,
            || full_ids.clone(),
        )
        .expect("reconcile edited");
        assert!(reset2);
        assert_eq!(cached2, 0);
        assert_eq!(total2, full_ids.len());
        assert_eq!(prompt_ids2, full_ids);
        assert_eq!(delta_spans2.len(), 1);
        assert_eq!(delta_spans2[0].prompt_token_offset, 3);
    }
}
