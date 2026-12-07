use crate::gguf::GgufError;
use half::bf16;
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

pub const AIRW_MAGIC: &[u8; 4] = b"AIRW";
pub const AIRW_VERSION: u32 = 1;
const AIRW_ALIGN: usize = 64;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AirwTensorMeta {
    pub target_tensor: String,
    pub in_features: usize,
    pub out_features: usize,
    pub rank: usize,
    pub scale: f32,
    pub a_offset: u64,
    pub a_bytes: usize,
    pub b_offset: u64,
    pub b_bytes: usize,
    #[serde(default)]
    pub dora_mag_offset: Option<u64>,
    #[serde(default)]
    pub dora_mag_bytes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AirwHeader {
    pub name: String,
    pub arch: String,
    #[serde(default)]
    pub base_sha256: String,
    pub default_rank: usize,
    pub default_alpha: f32,
    #[serde(default)]
    pub trigger_tag: Option<String>,
    #[serde(default)]
    pub layer_routed_scales: Vec<f32>,
    pub tensors: Vec<AirwTensorMeta>,
}

pub struct AirwPack {
    pub path: PathBuf,
    pub header: AirwHeader,
    pub sha256_hex: String,
    pub hash64: u64,
    mmap: Mmap,
    data_offset: usize,
    by_target: HashMap<String, usize>,
}

impl AirwPack {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        let path_buf = path.as_ref().to_path_buf();
        let file = File::open(&path_buf).map_err(|source| GgufError::Io {
            path: path_buf.clone(),
            source,
        })?;
        let mmap = unsafe { Mmap::map(&file) }.map_err(|source| GgufError::Io {
            path: path_buf.clone(),
            source,
        })?;
        if mmap.len() < 16 || &mmap[0..4] != AIRW_MAGIC {
            return Err(GgufError::InvalidMagic);
        }
        let ver = u32::from_le_bytes(mmap[4..8].try_into().unwrap());
        if ver != AIRW_VERSION {
            return Err(GgufError::UnsupportedVersion(ver));
        }
        let hdr_json_len = u64::from_le_bytes(mmap[8..16].try_into().unwrap()) as usize;
        let json_end = 16usize
            .checked_add(hdr_json_len)
            .ok_or(GgufError::UnexpectedEof)?;
        if json_end > mmap.len() {
            return Err(GgufError::UnexpectedEof);
        }
        let header: AirwHeader = serde_json::from_slice(&mmap[16..json_end]).map_err(|e| {
            GgufError::Io {
                path: path_buf.clone(),
                source: io::Error::new(io::ErrorKind::InvalidData, format!("AIRW JSON header: {e}")),
            }
        })?;
        let data_offset = align_up(json_end, AIRW_ALIGN);
        if data_offset > mmap.len() {
            return Err(GgufError::UnexpectedEof);
        }

        let mut by_target = HashMap::with_capacity(header.tensors.len());
        for (idx, t) in header.tensors.iter().enumerate() {
            let a_end = data_offset + (t.a_offset as usize) + t.a_bytes;
            let b_end = data_offset + (t.b_offset as usize) + t.b_bytes;
            if a_end > mmap.len() || b_end > mmap.len() {
                return Err(GgufError::TensorOutOfBounds(
                    t.target_tensor.clone(),
                    a_end.max(b_end),
                    mmap.len(),
                ));
            }
            if let Some(d_off) = t.dora_mag_offset {
                let d_end = data_offset + (d_off as usize) + t.dora_mag_bytes;
                if d_end > mmap.len() {
                    return Err(GgufError::TensorOutOfBounds(
                        t.target_tensor.clone(),
                        d_end,
                        mmap.len(),
                    ));
                }
            }
            by_target.insert(t.target_tensor.clone(), idx);
        }

        let mut hasher = Sha256::new();
        hasher.update(&mmap[..]);
        let digest = hasher.finalize();
        let mut sha256_hex = String::with_capacity(64);
        for b in digest {
            use std::fmt::Write as _;
            let _ = write!(&mut sha256_hex, "{b:02x}");
        }
        let hash64 = u64::from_le_bytes(digest[0..8].try_into().unwrap());

        Ok(Self {
            path: path_buf,
            header,
            sha256_hex,
            hash64,
            mmap,
            data_offset,
            by_target,
        })
    }

    pub fn entry(&self, target_tensor: &str) -> Option<&AirwTensorMeta> {
        let &idx = self.by_target.get(target_tensor)?;
        self.header.tensors.get(idx)
    }

    pub fn a_bytes(&self, meta: &AirwTensorMeta) -> &[u8] {
        let start = self.data_offset + (meta.a_offset as usize);
        &self.mmap[start..start + meta.a_bytes]
    }

    pub fn b_bytes(&self, meta: &AirwTensorMeta) -> &[u8] {
        let start = self.data_offset + (meta.b_offset as usize);
        &self.mmap[start..start + meta.b_bytes]
    }

    pub fn dora_mag_f32(&self, meta: &AirwTensorMeta) -> Option<Vec<f32>> {
        let off = meta.dora_mag_offset? as usize;
        let start = self.data_offset + off;
        let raw = &self.mmap[start..start + meta.dora_mag_bytes];
        let mut out = Vec::with_capacity(raw.len() / 4);
        for ch in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes(ch.try_into().unwrap()));
        }
        Some(out)
    }
}

pub struct AirwWriteEntry<'a> {
    pub target_tensor: String,
    pub in_features: usize,
    pub out_features: usize,
    pub rank: usize,
    pub scale: f32,
    /// Row-major `[rank, in_features]` F32 weights converted to BF16 on write.
    pub a_f32: &'a [f32],
    /// Row-major `[out_features, rank]` F32 weights converted to BF16 on write.
    pub b_f32: &'a [f32],
    /// Optional DoRA output magnitude vector `[out_features]`.
    pub dora_mag_f32: Option<&'a [f32]>,
}

#[inline]
const fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

pub fn write_airw_pack(
    out_path: &Path,
    name: &str,
    arch: &str,
    base_sha256: &str,
    default_rank: usize,
    default_alpha: f32,
    trigger_tag: Option<String>,
    entries: &[AirwWriteEntry<'_>],
) -> io::Result<()> {
    write_airw_pack_with_scales(
        out_path,
        name,
        arch,
        base_sha256,
        default_rank,
        default_alpha,
        trigger_tag,
        &[],
        entries,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn write_airw_pack_with_scales(
    out_path: &Path,
    name: &str,
    arch: &str,
    base_sha256: &str,
    default_rank: usize,
    default_alpha: f32,
    trigger_tag: Option<String>,
    layer_routed_scales: &[f32],
    entries: &[AirwWriteEntry<'_>],
) -> io::Result<()> {
    let mut metas = Vec::with_capacity(entries.len());
    let mut cur_off = 0u64;

    for e in entries {
        assert_eq!(e.a_f32.len(), e.rank * e.in_features);
        assert_eq!(e.b_f32.len(), e.out_features * e.rank);
        let a_bytes = e.a_f32.len() * 2;
        let b_bytes = e.b_f32.len() * 2;
        let a_offset = cur_off;
        cur_off = align_up((cur_off as usize) + a_bytes, AIRW_ALIGN) as u64;
        let b_offset = cur_off;
        cur_off = align_up((cur_off as usize) + b_bytes, AIRW_ALIGN) as u64;

        let (dora_mag_offset, dora_mag_bytes) = if let Some(dm) = e.dora_mag_f32 {
            assert_eq!(dm.len(), e.out_features);
            let db = dm.len() * 4;
            let doff = cur_off;
            cur_off = align_up((cur_off as usize) + db, AIRW_ALIGN) as u64;
            (Some(doff), db)
        } else {
            (None, 0)
        };

        metas.push(AirwTensorMeta {
            target_tensor: e.target_tensor.clone(),
            in_features: e.in_features,
            out_features: e.out_features,
            rank: e.rank,
            scale: e.scale,
            a_offset,
            a_bytes,
            b_offset,
            b_bytes,
            dora_mag_offset,
            dora_mag_bytes,
        });
    }

    let hdr = AirwHeader {
        name: name.to_owned(),
        arch: arch.to_owned(),
        base_sha256: base_sha256.to_owned(),
        default_rank,
        default_alpha,
        trigger_tag,
        layer_routed_scales: layer_routed_scales.to_vec(),
        tensors: metas,
    };
    let hdr_json = serde_json::to_vec(&hdr)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let file = File::create(out_path)?;
    let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);

    w.write_all(AIRW_MAGIC)?;
    w.write_all(&AIRW_VERSION.to_le_bytes())?;
    w.write_all(&(hdr_json.len() as u64).to_le_bytes())?;
    w.write_all(&hdr_json)?;
    let hdr_total = 16 + hdr_json.len();
    let pad0 = align_up(hdr_total, AIRW_ALIGN) - hdr_total;
    if pad0 > 0 {
        w.write_all(&vec![0u8; pad0])?;
    }

    let mut written_data = 0usize;
    let mut bf_buf = Vec::new();
    for (e, m) in entries.iter().zip(hdr.tensors.iter()) {
        debug_assert_eq!(written_data as u64, m.a_offset);
        bf_buf.clear();
        bf_buf.reserve(m.a_bytes);
        for &v in e.a_f32 {
            bf_buf.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        w.write_all(&bf_buf)?;
        written_data += m.a_bytes;
        let pad_a = align_up(written_data, AIRW_ALIGN) - written_data;
        if pad_a > 0 {
            w.write_all(&vec![0u8; pad_a])?;
            written_data += pad_a;
        }

        debug_assert_eq!(written_data as u64, m.b_offset);
        bf_buf.clear();
        bf_buf.reserve(m.b_bytes);
        for &v in e.b_f32 {
            bf_buf.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        w.write_all(&bf_buf)?;
        written_data += m.b_bytes;
        let pad_b = align_up(written_data, AIRW_ALIGN) - written_data;
        if pad_b > 0 {
            w.write_all(&vec![0u8; pad_b])?;
            written_data += pad_b;
        }

        if let (Some(dm), Some(doff)) = (e.dora_mag_f32, m.dora_mag_offset) {
            debug_assert_eq!(written_data as u64, doff);
            for &v in dm {
                w.write_all(&v.to_le_bytes())?;
            }
            written_data += m.dora_mag_bytes;
            let pad_d = align_up(written_data, AIRW_ALIGN) - written_data;
            if pad_d > 0 {
                w.write_all(&vec![0u8; pad_d])?;
                written_data += pad_d;
            }
        }
    }
    w.flush()
}
