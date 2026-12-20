use crate::quant::QuantType;
use ahash::AHashMap;
use memmap2::{Advice, Mmap};
use std::fs::File;
use std::io;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use thiserror::Error;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: u64 = 32;

#[derive(Debug, Error)]
pub enum GgufError {
    #[error("I/O error on {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("Invalid GGUF magic bytes")]
    InvalidMagic,
    #[error("Unsupported GGUF version {0}")]
    UnsupportedVersion(u32),
    #[error("Unsupported metadata value type tag {0}")]
    UnsupportedMetaType(u32),
    #[error("Unsupported GGML tensor dtype {0} for tensor {1}")]
    UnsupportedQuantType(u32, String),
    #[error("Unexpected EOF while parsing GGUF header")]
    UnexpectedEof,
    #[error("Invalid UTF-8 string in GGUF header")]
    InvalidUtf8,
    #[error("Missing required metadata key: {0}")]
    MissingMeta(String),
    #[error("Missing required tensor: {0}")]
    MissingTensor(String),
    #[error("Tensor {0} extends past end of file ({1} > {2})")]
    TensorOutOfBounds(String, usize, usize),
}

#[derive(Debug, Clone)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<MetaValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl MetaValue {
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::U32(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u32),
            Self::U16(v) => Some(v as u32),
            Self::U64(v) => u32::try_from(v).ok(),
            Self::I64(v) if v >= 0 => u32::try_from(v as u64).ok(),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U64(v) => Some(v),
            Self::I64(v) if v >= 0 => Some(v as u64),
            Self::U32(v) => Some(v as u64),
            Self::I32(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::I64(v) => Some(v),
            Self::U64(v) => i64::try_from(v).ok(),
            Self::I32(v) => Some(v as i64),
            Self::U32(v) => Some(v as i64),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            Self::U32(v) => Some(v as f32),
            Self::I32(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u32_vec(&self) -> Option<Vec<u32>> {
        match self {
            Self::Array(arr) => arr.iter().map(|m| m.as_u32()).collect(),
            _ => None,
        }
    }

    pub fn as_i32_vec(&self) -> Option<Vec<i32>> {
        match self {
            Self::Array(arr) => arr
                .iter()
                .map(|m| match *m {
                    Self::I32(v) => Some(v),
                    Self::U32(v) => i32::try_from(v).ok(),
                    Self::I64(v) => i32::try_from(v).ok(),
                    Self::U64(v) => i32::try_from(v).ok(),
                    _ => None,
                })
                .collect(),
            _ => None,
        }
    }

    pub fn as_u64_vec(&self) -> Option<Vec<u64>> {
        match self {
            Self::Array(arr) => arr.iter().map(|m| m.as_u64()).collect(),
            _ => None,
        }
    }

    pub fn as_f32_vec(&self) -> Option<Vec<f32>> {
        match self {
            Self::Array(arr) => arr.iter().map(|m| m.as_f32()).collect(),
            _ => None,
        }
    }

    pub fn as_str_vec(&self) -> Option<Vec<&str>> {
        match self {
            Self::Array(arr) => arr.iter().map(|m| m.as_str()).collect(),
            _ => None,
        }
    }

    pub fn as_bool_vec(&self) -> Option<Vec<bool>> {
        match self {
            Self::Array(arr) => arr.iter().map(|m| m.as_bool()).collect(),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorDesc {
    pub name: String,
    pub dims: Vec<u64>,
    pub quant: QuantType,
    pub rel_offset: u64,
    pub abs_offset: usize,
    pub byte_len: usize,
}

impl TensorDesc {
    pub fn ne0(&self) -> usize {
        self.dims.first().copied().unwrap_or(0) as usize
    }

    pub fn ne1(&self) -> usize {
        self.dims.get(1).copied().unwrap_or(1) as usize
    }

    pub fn ne2(&self) -> usize {
        self.dims.get(2).copied().unwrap_or(1) as usize
    }

    pub fn rows_total(&self) -> usize {
        if self.dims.len() <= 1 {
            1
        } else {
            self.dims[1..].iter().map(|&d| d as usize).product()
        }
    }
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], GgufError> {
        let end = self.pos.checked_add(n).ok_or(GgufError::UnexpectedEof)?;
        if end > self.bytes.len() {
            return Err(GgufError::UnexpectedEof);
        }
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, GgufError> {
        Ok(self.take(1)?[0])
    }

    fn i8(&mut self) -> Result<i8, GgufError> {
        Ok(self.u8()? as i8)
    }

    fn u16(&mut self) -> Result<u16, GgufError> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn i16(&mut self) -> Result<i16, GgufError> {
        Ok(i16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn i32(&mut self) -> Result<i32, GgufError> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn f32(&mut self) -> Result<f32, GgufError> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn i64(&mut self) -> Result<i64, GgufError> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn f64(&mut self) -> Result<f64, GgufError> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn string(&mut self) -> Result<String, GgufError> {
        let len = usize::try_from(self.u64()?).map_err(|_| GgufError::UnexpectedEof)?;
        let raw = self.take(len)?;
        std::str::from_utf8(raw)
            .map(|s| s.to_owned())
            .map_err(|_| GgufError::InvalidUtf8)
    }

    fn meta_val(&mut self, tag: u32) -> Result<MetaValue, GgufError> {
        match tag {
            0 => Ok(MetaValue::U8(self.u8()?)),
            1 => Ok(MetaValue::I8(self.i8()?)),
            2 => Ok(MetaValue::U16(self.u16()?)),
            3 => Ok(MetaValue::I16(self.i16()?)),
            4 => Ok(MetaValue::U32(self.u32()?)),
            5 => Ok(MetaValue::I32(self.i32()?)),
            6 => Ok(MetaValue::F32(self.f32()?)),
            7 => Ok(MetaValue::Bool(self.u8()? != 0)),
            8 => Ok(MetaValue::Str(self.string()?)),
            9 => {
                let elem_tag = self.u32()?;
                let len = usize::try_from(self.u64()?).map_err(|_| GgufError::UnexpectedEof)?;
                let mut out = Vec::with_capacity(len.min(1 << 20));
                for _ in 0..len {
                    out.push(self.meta_val(elem_tag)?);
                }
                Ok(MetaValue::Array(out))
            }
            10 => Ok(MetaValue::U64(self.u64()?)),
            11 => Ok(MetaValue::I64(self.i64()?)),
            12 => Ok(MetaValue::F64(self.f64()?)),
            other => Err(GgufError::UnsupportedMetaType(other)),
        }
    }
}

pub struct GgufFile {
    path: PathBuf,
    file: File,
    mmap: Arc<Mmap>,
    pub version: u32,
    pub alignment: u64,
    pub data_offset: usize,
    pub metadata: AHashMap<String, MetaValue>,
    pub tensors: Vec<TensorDesc>,
    tensor_index: AHashMap<String, usize>,
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).map_err(|source| GgufError::Io {
            path: path.clone(),
            source,
        })?;
        // Read-only mmap over static GGUF weight files.
        let mmap = Arc::new(unsafe { Mmap::map(&file) }.map_err(|source| GgufError::Io {
            path: path.clone(),
            source,
        })?);

        let mut cur = Cursor::new(&mmap);
        if cur.take(4)? != GGUF_MAGIC {
            return Err(GgufError::InvalidMagic);
        }
        let version = cur.u32()?;
        if !(2..=3).contains(&version) {
            return Err(GgufError::UnsupportedVersion(version));
        }
        let n_tensors = usize::try_from(cur.u64()?).map_err(|_| GgufError::UnexpectedEof)?;
        if n_tensors == 1 {
            // Single massive PLE embedding shard behaves purely random-access.
            let _ = mmap.advise(Advice::Random);
        }
        let n_kv = usize::try_from(cur.u64()?).map_err(|_| GgufError::UnexpectedEof)?;

        let mut metadata = AHashMap::with_capacity(n_kv);
        for _ in 0..n_kv {
            let key = cur.string()?;
            let tag = cur.u32()?;
            let val = cur.meta_val(tag)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .filter(|&a| a.is_power_of_two())
            .unwrap_or(DEFAULT_ALIGNMENT);

        struct RawDesc {
            name: String,
            dims: Vec<u64>,
            quant: QuantType,
            rel_offset: u64,
        }
        let mut raw_descs = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = cur.string()?;
            let n_dims = usize::try_from(cur.u32()?).map_err(|_| GgufError::UnexpectedEof)?;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cur.u64()?);
            }
            let raw_ty = cur.u32()?;
            let quant = QuantType::from_u32(raw_ty)
                .ok_or_else(|| GgufError::UnsupportedQuantType(raw_ty, name.clone()))?;
            let rel_offset = cur.u64()?;
            raw_descs.push(RawDesc {
                name,
                dims,
                quant,
                rel_offset,
            });
        }

        let header_end = cur.pos as u64;
        let align_mask = alignment - 1;
        let data_offset = ((header_end + align_mask) & !align_mask) as usize;
        let file_len = mmap.len();

        let mut tensors = Vec::with_capacity(n_tensors);
        let mut tensor_index = AHashMap::with_capacity(n_tensors);
        for (idx, r) in raw_descs.into_iter().enumerate() {
            let abs_offset = data_offset
                .checked_add(usize::try_from(r.rel_offset).map_err(|_| GgufError::UnexpectedEof)?)
                .ok_or(GgufError::UnexpectedEof)?;
            let byte_len = r.quant.tensor_bytes(&r.dims);
            let end = abs_offset
                .checked_add(byte_len)
                .ok_or(GgufError::UnexpectedEof)?;
            if end > file_len {
                return Err(GgufError::TensorOutOfBounds(r.name, end, file_len));
            }
            tensor_index.insert(r.name.clone(), idx);
            tensors.push(TensorDesc {
                name: r.name,
                dims: r.dims,
                quant: r.quant,
                rel_offset: r.rel_offset,
                abs_offset,
                byte_len,
            });
        }

        Ok(Self {
            path,
            file,
            mmap,
            version,
            alignment,
            data_offset,
            metadata,
            tensors,
            tensor_index,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn file(&self) -> &File {
        &self.file
    }

    pub fn mmap_arc(&self) -> Arc<Mmap> {
        Arc::clone(&self.mmap)
    }

    /// Release clean Linux page-cache pages for `[abs_offset, abs_offset + byte_len)` after a tensor
    /// (or run of MoE experts) has been uploaded to GPU VRAM. Uses inward 4 KiB page alignment so
    /// boundary pages shared with adjacent CPU-resident tensors are never evicted.
    pub fn advise_dontneed_range(&self, abs_offset: usize, byte_len: usize) {
        const PAGE_SIZE: usize = 4096;
        let end = abs_offset.saturating_add(byte_len).min(self.mmap.len());
        let aligned_start = (abs_offset.saturating_add(PAGE_SIZE - 1)) & !(PAGE_SIZE - 1);
        let aligned_end = end & !(PAGE_SIZE - 1);
        if aligned_end <= aligned_start {
            return;
        }
        let aligned_len = aligned_end - aligned_start;
        unsafe {
            let _ = libc::madvise(
                self.mmap.as_ptr().add(aligned_start) as *mut libc::c_void,
                aligned_len,
                libc::MADV_DONTNEED,
            );
            let _ = libc::posix_fadvise(
                self.file.as_raw_fd(),
                aligned_start as libc::off_t,
                aligned_len as libc::off_t,
                libc::POSIX_FADV_DONTNEED,
            );
        }
    }

    /// Release all clean Linux page-cache pages for this shard (used for 100%-GPU sidecars like MTP).
    pub fn advise_dontneed_all(&self) {
        if self.mmap.is_empty() {
            return;
        }
        unsafe {
            let _ = libc::madvise(
                self.mmap.as_ptr() as *mut libc::c_void,
                self.mmap.len(),
                libc::MADV_DONTNEED,
            );
            let _ = libc::posix_fadvise(
                self.file.as_raw_fd(),
                0,
                0,
                libc::POSIX_FADV_DONTNEED,
            );
        }
    }

    /// Hint `MADV_RANDOM` and `POSIX_FADV_RANDOM` on this shard so sparse expert/Engram faults
    /// do not trigger speculative 128 KiB VFS readahead that evicts warm DDR5 pages.
    pub fn advise_random_all(&self) {
        if self.mmap.is_empty() {
            return;
        }
        unsafe {
            let _ = libc::madvise(
                self.mmap.as_ptr() as *mut libc::c_void,
                self.mmap.len(),
                libc::MADV_RANDOM,
            );
            let _ = libc::posix_fadvise(
                self.file.as_raw_fd(),
                0,
                0,
                libc::POSIX_FADV_RANDOM,
            );
        }
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorDesc> {
        self.tensor_index.get(name).map(|&i| &self.tensors[i])
    }

    pub fn tensor_bytes(&self, desc: &TensorDesc) -> &[u8] {
        &self.mmap[desc.abs_offset..desc.abs_offset + desc.byte_len]
    }
}

pub struct TensorRef<'a> {
    pub shard_idx: usize,
    pub shard: &'a GgufFile,
    pub desc: &'a TensorDesc,
}

impl<'a> TensorRef<'a> {
    pub fn as_bytes(&self) -> &'a [u8] {
        self.shard.tensor_bytes(self.desc)
    }

    pub fn dequantize_all_f32(&self) -> Vec<f32> {
        let cols = self.desc.ne0();
        let rows = self.desc.rows_total();
        let rb = self.desc.quant.row_bytes(cols);
        let bytes = self.as_bytes();
        let mut out = vec![0.0f32; cols * rows];
        for r in 0..rows {
            crate::quant::dequantize_row(
                self.desc.quant,
                &bytes[r * rb..(r + 1) * rb],
                &mut out[r * cols..(r + 1) * cols],
            );
        }
        out
    }

    pub fn row_slice(&self, row: usize) -> &'a [u8] {
        let rb = self.desc.quant.row_bytes(self.desc.ne0());
        let start = row * rb;
        &self.as_bytes()[start..start + rb]
    }

    /// Hint the OS kernel to drop clean host page-cache pages for this tensor once resident in VRAM.
    pub fn advise_dontneed(&self) {
        self.shard
            .advise_dontneed_range(self.desc.abs_offset, self.desc.byte_len);
    }
}

pub struct GgufModelSet {
    pub shards: Vec<GgufFile>,
    lookup: AHashMap<String, (usize, usize)>,
}

impl GgufModelSet {
    pub fn open<P: AsRef<Path>>(paths: &[P]) -> Result<Self, GgufError> {
        let mut shards = Vec::with_capacity(paths.len());
        let mut lookup = AHashMap::new();
        for (sidx, p) in paths.iter().enumerate() {
            let f = GgufFile::open(p)?;
            for (tidx, t) in f.tensors.iter().enumerate() {
                lookup.insert(t.name.clone(), (sidx, tidx));
            }
            shards.push(f);
        }
        Ok(Self { shards, lookup })
    }

    pub fn meta(&self, key: &str) -> Option<&MetaValue> {
        self.shards.iter().find_map(|s| s.metadata.get(key))
    }

    pub fn req_meta(&self, key: &str) -> Result<&MetaValue, GgufError> {
        self.meta(key).ok_or_else(|| GgufError::MissingMeta(key.to_owned()))
    }

    pub fn tensor(&self, name: &str) -> Option<TensorRef<'_>> {
        let &(sidx, tidx) = self.lookup.get(name)?;
        let shard = &self.shards[sidx];
        Some(TensorRef {
            shard_idx: sidx,
            shard,
            desc: &shard.tensors[tidx],
        })
    }

    pub fn req_tensor(&self, name: &str) -> Result<TensorRef<'_>, GgufError> {
        self.tensor(name)
            .ok_or_else(|| GgufError::MissingTensor(name.to_owned()))
    }

    pub fn total_tensors(&self) -> usize {
        self.lookup.len()
    }

    /// Hint `MADV_RANDOM` and `POSIX_FADV_RANDOM` across every shard once warmup completes.
    pub fn advise_random_all(&self) {
        for shard in &self.shards {
            shard.advise_random_all();
        }
    }
}

/// Resolve the XDG/default data directory (`AIRIG_DATA_DIR` -> `$XDG_DATA_HOME/ai-rig` -> `~/.local/share/ai-rig`).
pub fn resolve_data_home() -> std::path::PathBuf {
    if let Ok(dir) = std::env::var("AIRIG_DATA_DIR")
        && !dir.trim().is_empty()
    {
        return std::path::PathBuf::from(dir);
    }
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME")
        && !xdg.trim().is_empty()
    {
        return std::path::PathBuf::from(xdg).join("ai-rig");
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return std::path::PathBuf::from(home).join(".local/share/ai-rig");
    }
    std::path::PathBuf::from(".local/share/ai-rig")
}

/// Resolve the XDG/default cache directory (`AIRIG_CACHE_DIR` -> `$XDG_CACHE_HOME/ai-rig` -> `~/.cache/ai-rig`).
pub fn resolve_cache_home() -> std::path::PathBuf {
    if let Ok(dir) = std::env::var("AIRIG_CACHE_DIR")
        && !dir.trim().is_empty()
    {
        return std::path::PathBuf::from(dir);
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
        && !xdg.trim().is_empty()
    {
        return std::path::PathBuf::from(xdg).join("ai-rig");
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return std::path::PathBuf::from(home).join(".cache/ai-rig");
    }
    std::path::PathBuf::from(".cache/ai-rig")
}

fn collect_gguf_files(dir: &Path, skip_aux: bool) -> Vec<std::path::PathBuf> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<std::path::PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        })
        .filter(|p| {
            if !skip_aux {
                return true;
            }
            let name = p
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            !name.starts_with("mmproj") && !name.starts_with("mtp")
        })
        .collect();
    files.sort();
    files
}

/// Discover default GGUF model shards from `AIRIG_MODEL_SHARDS` (colon-separated) or by scanning
/// `${AIRIG_DATA_DIR:-~/.local/share/ai-rig}/models/` (skipping `mmproj*` and `mtp*` sidecars).
pub fn discover_model_shards() -> Vec<std::path::PathBuf> {
    if let Ok(raw) = std::env::var("AIRIG_MODEL_SHARDS") {
        let shards: Vec<std::path::PathBuf> = raw
            .split(':')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(std::path::PathBuf::from)
            .collect();
        if !shards.is_empty() {
            return shards;
        }
    }
    let models_dir = resolve_data_home().join("models");
    let direct = collect_gguf_files(&models_dir, true);
    if !direct.is_empty() {
        return direct;
    }
    if let Ok(rd) = std::fs::read_dir(&models_dir) {
        let mut subdirs: Vec<std::path::PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        subdirs.sort();
        let mut first_found: Option<Vec<std::path::PathBuf>> = None;
        for sub in subdirs {
            let found = collect_gguf_files(&sub, true);
            if found.is_empty() {
                continue;
            }
            if let Ok(f) = GgufFile::open(&found[0])
                && f.metadata.get("general.architecture").and_then(|v| v.as_str()) == Some("qwen4exp")
            {
                return found;
            }
            if first_found.is_none() {
                first_found = Some(found);
            }
        }
        if let Some(found) = first_found {
            return found;
        }
    }
    Vec::new()
}

/// Discover an optional MTP draft GGUF from `AIRIG_MTP_PATH` or `${AIRIG_DATA_DIR:-~/.local/share/ai-rig}/mtp/`.
pub fn discover_mtp_path() -> Option<std::path::PathBuf> {
    if let Ok(raw) = std::env::var("AIRIG_MTP_PATH") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let p = std::path::PathBuf::from(trimmed);
            return if p.exists() { Some(p) } else { None };
        }
    }
    let mtp_dir = resolve_data_home().join("mtp");
    collect_gguf_files(&mtp_dir, false).into_iter().next()
}

/// Discover a matching multimodal vision `mmproj*.gguf` sidecar for `model_shards` whose
/// `clip.vision.projection_dim` equals `expected_projection_dim`.
///
/// Honors `AIRIG_MMPROJ_PATH`:
/// - `"none" | "off" | "0" | "false"` disables automatic `mmproj` discovery.
/// - A valid file path returns that `mmproj` directly.
/// Otherwise scans `model_shards[0]`'s directory, its parent directory, and `${AIRIG_DATA_DIR}/models/`.
pub fn discover_mmproj_for_shards(
    model_shards: &[std::path::PathBuf],
    expected_projection_dim: usize,
) -> Option<std::path::PathBuf> {
    if let Ok(raw) = std::env::var("AIRIG_MMPROJ_PATH") {
        let trimmed = raw.trim();
        if matches!(
            trimmed.to_ascii_lowercase().as_str(),
            "none" | "off" | "0" | "false"
        ) {
            return None;
        }
        if !trimmed.is_empty() {
            let p = std::path::PathBuf::from(trimmed);
            return if p.is_file() { Some(p) } else { None };
        }
    }

    let mut search_dirs: Vec<std::path::PathBuf> = Vec::with_capacity(4);
    if let Some(first) = model_shards.first()
        && let Some(parent) = first.parent()
    {
        search_dirs.push(parent.to_path_buf());
        if let Some(grand) = parent.parent() {
            search_dirs.push(grand.to_path_buf());
        }
    }
    let default_models = resolve_data_home().join("models");
    if !search_dirs.iter().any(|d| d == &default_models) {
        search_dirs.push(default_models);
    }

    for dir in search_dirs {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut candidates: Vec<std::path::PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.to_ascii_lowercase().starts_with("mmproj"))
            })
            .collect();
        // Prefer BF16 over F16/quantized when multiple mmproj files sit in the same directory.
        candidates.sort_by(|a, b| {
            let a_bf16 = a
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|s| s.to_ascii_lowercase().contains("bf16"));
            let b_bf16 = b
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|s| s.to_ascii_lowercase().contains("bf16"));
            b_bf16.cmp(&a_bf16).then_with(|| a.cmp(b))
        });

        for cand in candidates {
            let Ok(gf) = GgufFile::open(&cand) else {
                continue;
            };
            let is_clip = gf
                .metadata
                .get("general.architecture")
                .and_then(|v| v.as_str())
                == Some("clip");
            let has_vis = gf
                .metadata
                .get("clip.has_vision_encoder")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let proj_dim = gf
                .metadata
                .get("clip.vision.projection_dim")
                .and_then(|v| v.as_u32())
                .unwrap_or(0) as usize;
            if is_clip && has_vis && proj_dim == expected_projection_dim {
                return Some(cand);
            }
        }
    }
    None
}
