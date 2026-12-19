use crate::gguf::{GgufError, GgufModelSet, MetaValue};
use crate::quant::QuantType;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
pub const GGUF_VERSION: u32 = 3;
pub const DEFAULT_COPY_CHUNK_BYTES: usize = 8 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct PlannedWriteTensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub quant: QuantType,
    pub byte_len: usize,
    pub rel_offset: u64,
}

impl PlannedWriteTensor {
    pub fn new(name: impl Into<String>, dims: Vec<u64>, quant: QuantType) -> Self {
        let byte_len = quant.tensor_bytes(&dims);
        Self {
            name: name.into(),
            dims,
            quant,
            byte_len,
            rel_offset: 0,
        }
    }
}

#[inline]
pub const fn align_up_u64(val: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    (val + mask) & !mask
}

pub fn meta_type_tag(val: &MetaValue) -> u32 {
    match val {
        MetaValue::U8(_) => 0,
        MetaValue::I8(_) => 1,
        MetaValue::U16(_) => 2,
        MetaValue::I16(_) => 3,
        MetaValue::U32(_) => 4,
        MetaValue::I32(_) => 5,
        MetaValue::F32(_) => 6,
        MetaValue::Bool(_) => 7,
        MetaValue::Str(_) => 8,
        MetaValue::Array(_) => 9,
        MetaValue::U64(_) => 10,
        MetaValue::I64(_) => 11,
        MetaValue::F64(_) => 12,
    }
}

pub fn write_gguf_str<W: Write>(w: &mut W, s: &str) -> io::Result<()> {
    let b = s.as_bytes();
    w.write_all(&(b.len() as u64).to_le_bytes())?;
    w.write_all(b)
}

pub fn write_meta_payload<W: Write>(w: &mut W, val: &MetaValue) -> io::Result<()> {
    match val {
        MetaValue::U8(v) => w.write_all(&[*v]),
        MetaValue::I8(v) => w.write_all(&[*v as u8]),
        MetaValue::U16(v) => w.write_all(&v.to_le_bytes()),
        MetaValue::I16(v) => w.write_all(&v.to_le_bytes()),
        MetaValue::U32(v) => w.write_all(&v.to_le_bytes()),
        MetaValue::I32(v) => w.write_all(&v.to_le_bytes()),
        MetaValue::F32(v) => w.write_all(&v.to_le_bytes()),
        MetaValue::Bool(v) => w.write_all(&[u8::from(*v)]),
        MetaValue::Str(s) => write_gguf_str(w, s),
        MetaValue::U64(v) => w.write_all(&v.to_le_bytes()),
        MetaValue::I64(v) => w.write_all(&v.to_le_bytes()),
        MetaValue::F64(v) => w.write_all(&v.to_le_bytes()),
        MetaValue::Array(items) => {
            let elem_tag = items.first().map(meta_type_tag).unwrap_or(8);
            for item in items {
                if meta_type_tag(item) != elem_tag {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "GGUF metadata array contains heterogeneous element types",
                    ));
                }
            }
            w.write_all(&elem_tag.to_le_bytes())?;
            w.write_all(&(items.len() as u64).to_le_bytes())?;
            for item in items {
                write_meta_payload(w, item)?;
            }
            Ok(())
        }
    }
}

pub fn write_gguf_kv<W: Write>(w: &mut W, key: &str, val: &MetaValue) -> io::Result<()> {
    write_gguf_str(w, key)?;
    w.write_all(&meta_type_tag(val).to_le_bytes())?;
    write_meta_payload(w, val)
}

pub fn write_zero_padding<W: Write>(w: &mut W, bytes: usize) -> io::Result<()> {
    const ZEROS: [u8; 64] = [0u8; 64];
    let mut rem = bytes;
    while rem > 0 {
        let step = rem.min(ZEROS.len());
        w.write_all(&ZEROS[..step])?;
        rem -= step;
    }
    Ok(())
}

/// Merge metadata across all shards in `model` (shard 0 takes precedence), stripping `split.*` keys.
pub fn collect_merged_metadata(model: &GgufModelSet) -> BTreeMap<String, MetaValue> {
    let mut merged: BTreeMap<String, MetaValue> = BTreeMap::new();
    for shard in &model.shards {
        for (k, v) in &shard.metadata {
            if k == "split.no" || k == "split.count" || k.starts_with("split.tensors.") {
                continue;
            }
            merged.entry(k.clone()).or_insert_with(|| v.clone());
        }
    }
    merged
}

/// Partition `planned` tensors into shards whose aligned payload stays `<= max_shard_bytes`
/// (single tensors exceeding `max_shard_bytes` occupy their own shard).
pub fn partition_tensors_into_shards(
    planned: Vec<PlannedWriteTensor>,
    max_shard_bytes: u64,
    align: u64,
) -> Vec<Vec<PlannedWriteTensor>> {
    let cap = max_shard_bytes.max(1);
    let mut shards: Vec<Vec<PlannedWriteTensor>> = vec![Vec::new()];
    let mut cur_bytes = 0u64;
    for mut pt in planned {
        let aligned_len = align_up_u64(pt.byte_len as u64, align);
        if !shards.last().unwrap().is_empty() && cur_bytes + aligned_len > cap {
            shards.push(Vec::new());
            cur_bytes = 0;
        }
        pt.rel_offset = cur_bytes;
        cur_bytes += aligned_len;
        shards.last_mut().unwrap().push(pt);
    }
    if shards.len() > 1 && shards.last().unwrap().is_empty() {
        shards.pop();
    }
    shards
}

/// Serialize a GGUF v3 header + KV map + tensor table padded to `align`.
pub fn serialize_gguf_header(
    kv_entries: &[(String, MetaValue)],
    tensors: &[PlannedWriteTensor],
    align: u64,
) -> io::Result<Vec<u8>> {
    let mut hdr = Vec::with_capacity(4096);
    hdr.extend_from_slice(GGUF_MAGIC);
    hdr.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(kv_entries.len() as u64).to_le_bytes());
    for (k, v) in kv_entries {
        write_gguf_kv(&mut hdr, k, v)?;
    }
    for pt in tensors {
        write_gguf_str(&mut hdr, &pt.name)?;
        hdr.extend_from_slice(&(pt.dims.len() as u32).to_le_bytes());
        for &d in &pt.dims {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&(pt.quant as u32).to_le_bytes());
        hdr.extend_from_slice(&pt.rel_offset.to_le_bytes());
    }
    let aligned_hdr = align_up_u64(hdr.len() as u64, align) as usize;
    hdr.resize(aligned_hdr, 0);
    Ok(hdr)
}

/// Write a single shard `sidx` (out of `n_shards`, with `total_tensors` across the split)
/// of a GGUF v3 model set via streaming `emit_tensor` callbacks.
/// Unlinks any pre-existing `out_path` before creating a fresh inode so hardlinked source shards
/// can never be truncated in place.
#[allow(clippy::too_many_arguments)]
pub fn write_gguf_single_shard_streaming<F>(
    out_dir: &Path,
    file_stem: &str,
    merged_meta: &BTreeMap<String, MetaValue>,
    mut tensors: Vec<PlannedWriteTensor>,
    sidx: usize,
    n_shards: usize,
    total_tensors: usize,
    align: u64,
    mut emit_tensor: F,
) -> Result<PathBuf, GgufError>
where
    F: FnMut(&PlannedWriteTensor, &mut BufWriter<File>) -> Result<usize, GgufError>,
{
    let align = if align.is_power_of_two() { align } else { 32 };
    let mut cur_bytes = 0u64;
    for pt in &mut tensors {
        pt.rel_offset = cur_bytes;
        cur_bytes += align_up_u64(pt.byte_len as u64, align);
    }

    fs::create_dir_all(out_dir).map_err(|source| GgufError::Io {
        path: out_dir.to_path_buf(),
        source,
    })?;

    let file_name = if n_shards == 1 {
        format!("{file_stem}.gguf")
    } else {
        format!("{file_stem}-{:05}-of-{:05}.gguf", sidx + 1, n_shards)
    };
    let out_path = out_dir.join(file_name);
    if out_path.exists() {
        fs::remove_file(&out_path).map_err(|source| GgufError::Io {
            path: out_path.clone(),
            source,
        })?;
    }
    let file = File::create(&out_path).map_err(|source| GgufError::Io {
        path: out_path.clone(),
        source,
    })?;
    let mut w = BufWriter::with_capacity(DEFAULT_COPY_CHUNK_BYTES, file);

    let mut kv_entries: Vec<(String, MetaValue)> = if sidx == 0 {
        merged_meta
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    } else {
        let mut v = Vec::new();
        if let Some(arch) = merged_meta.get("general.architecture") {
            v.push(("general.architecture".to_owned(), arch.clone()));
        }
        if let Some(al) = merged_meta.get("general.alignment") {
            v.push(("general.alignment".to_owned(), al.clone()));
        }
        v
    };
    if n_shards > 1 {
        kv_entries.push(("split.no".to_owned(), MetaValue::U16(sidx as u16)));
        kv_entries.push(("split.count".to_owned(), MetaValue::U16(n_shards as u16)));
        kv_entries.push((
            "split.tensors.count".to_owned(),
            MetaValue::I32(total_tensors as i32),
        ));
    }

    let hdr = serialize_gguf_header(&kv_entries, &tensors, align).map_err(|source| {
        GgufError::Io {
            path: out_path.clone(),
            source,
        }
    })?;
    w.write_all(&hdr).map_err(|source| GgufError::Io {
        path: out_path.clone(),
        source,
    })?;

    for pt in &tensors {
        let written = emit_tensor(pt, &mut w)?;
        if written != pt.byte_len {
            return Err(GgufError::Io {
                path: out_path.clone(),
                source: io::Error::other(format!(
                    "tensor {} wrote {written} bytes, expected {}",
                    pt.name, pt.byte_len
                )),
            });
        }
        let padded = align_up_u64(written as u64, align) as usize;
        write_zero_padding(&mut w, padded - written).map_err(|source| GgufError::Io {
            path: out_path.clone(),
            source,
        })?;
    }

    w.flush().map_err(|source| GgufError::Io {
        path: out_path.clone(),
        source,
    })?;
    let file = w.into_inner().map_err(|e| GgufError::Io {
        path: out_path.clone(),
        source: e.into_error(),
    })?;
    #[cfg(target_os = "linux")]
    if let Ok(md) = file.metadata()
        && md.len() >= (128 << 20)
    {
        use std::os::fd::AsRawFd;
        let _ = file.sync_data();
        unsafe {
            let _ = libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
        }
    }
    drop(file);
    Ok(out_path)
}

/// Write a multi-shard (or single-file) GGUF v3 model set via streaming `emit_tensor` callbacks.
/// Keeps host RSS bounded to `DEFAULT_COPY_CHUNK_BYTES` + per-tensor working buffers.
pub fn write_gguf_shards_streaming<F>(
    out_dir: &Path,
    file_stem: &str,
    merged_meta: &BTreeMap<String, MetaValue>,
    planned: Vec<PlannedWriteTensor>,
    max_shard_bytes: u64,
    align: u64,
    mut emit_tensor: F,
) -> Result<Vec<PathBuf>, GgufError>
where
    F: FnMut(&PlannedWriteTensor, &mut BufWriter<File>) -> Result<usize, GgufError>,
{
    let align = if align.is_power_of_two() { align } else { 32 };
    let total_tensors = planned.len();
    let shard_plans = partition_tensors_into_shards(planned, max_shard_bytes, align);
    let n_shards = shard_plans.len();

    fs::create_dir_all(out_dir).map_err(|source| GgufError::Io {
        path: out_dir.to_path_buf(),
        source,
    })?;

    let mut out_paths = Vec::with_capacity(n_shards);
    for (sidx, tensors) in shard_plans.into_iter().enumerate() {
        let out_path = write_gguf_single_shard_streaming(
            out_dir,
            file_stem,
            merged_meta,
            tensors,
            sidx,
            n_shards,
            total_tensors,
            align,
            &mut emit_tensor,
        )?;
        out_paths.push(out_path);
    }

    Ok(out_paths)
}
