use crate::gguf::GgufError;
use half::{bf16, f16};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SafetensorDtype {
    BF16,
    F16,
    F32,
}

impl SafetensorDtype {
    fn from_str(s: &str) -> Option<Self> {
        match s {
            "BF16" => Some(Self::BF16),
            "F16" => Some(Self::F16),
            "F32" => Some(Self::F32),
            _ => None,
        }
    }

    fn elem_bytes(self) -> usize {
        match self {
            Self::BF16 | Self::F16 => 2,
            Self::F32 => 4,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LoraTensorMeta {
    pub target_tensor: String,
    pub in_features: usize,
    pub out_features: usize,
    pub rank: usize,
    pub scale: f32,
    pub a_offset: u64,
    pub a_bytes: usize,
    pub a_dtype: SafetensorDtype,
    pub b_offset: u64,
    pub b_bytes: usize,
    pub b_dtype: SafetensorDtype,
    pub dora_mag_offset: Option<u64>,
    pub dora_mag_bytes: usize,
    pub dora_mag_dtype: Option<SafetensorDtype>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoraHeader {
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
}

pub struct LoraSafetensors {
    pub path: PathBuf,
    pub header: LoraHeader,
    pub tensors: Vec<LoraTensorMeta>,
    pub sha256_hex: String,
    pub hash64: u64,
    mmap: Mmap,
    data_offset: usize,
    by_target: HashMap<String, usize>,
}

#[derive(Clone, Copy)]
struct RawTensorInfo {
    dtype: SafetensorDtype,
    shape: [usize; 2],
    ndim: usize,
    start: usize,
    end: usize,
}

fn strip_lora_key(key: &str) -> Option<(String, &'static str)> {
    for (suffix, kind) in [
        (".lora_A.weight", "A"),
        (".lora_a.weight", "A"),
        (".lora_A", "A"),
        (".lora_a", "A"),
        (".lora_B.weight", "B"),
        (".lora_b.weight", "B"),
        (".lora_B", "B"),
        (".lora_b", "B"),
        (".dora_mag.weight", "D"),
        (".dora_mag", "D"),
    ] {
        if let Some(prefix) = key.strip_suffix(suffix) {
            let norm = prefix
                .strip_prefix("base_model.model.")
                .or_else(|| prefix.strip_prefix("model."))
                .unwrap_or(prefix);
            return Some((norm.to_owned(), kind));
        }
    }
    None
}

fn convert_to_bf16_bytes(raw: &[u8], dtype: SafetensorDtype) -> Cow<'_, [u8]> {
    match dtype {
        SafetensorDtype::BF16 => Cow::Borrowed(raw),
        SafetensorDtype::F32 => {
            let mut out = Vec::with_capacity((raw.len() / 4) * 2);
            for ch in raw.chunks_exact(4) {
                let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            Cow::Owned(out)
        }
        SafetensorDtype::F16 => {
            let mut out = Vec::with_capacity(raw.len());
            for ch in raw.chunks_exact(2) {
                let v = f16::from_le_bytes([ch[0], ch[1]]).to_f32();
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            Cow::Owned(out)
        }
    }
}

fn decode_to_f32_vec(raw: &[u8], dtype: SafetensorDtype) -> Vec<f32> {
    match dtype {
        SafetensorDtype::F32 => raw
            .chunks_exact(4)
            .map(|ch| f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]))
            .collect(),
        SafetensorDtype::BF16 => raw
            .chunks_exact(2)
            .map(|ch| bf16::from_le_bytes([ch[0], ch[1]]).to_f32())
            .collect(),
        SafetensorDtype::F16 => raw
            .chunks_exact(2)
            .map(|ch| f16::from_le_bytes([ch[0], ch[1]]).to_f32())
            .collect(),
    }
}

fn read_peft_adapter_config(safetensors_path: &Path) -> Option<(Option<usize>, Option<f32>)> {
    let cfg_path = safetensors_path.parent()?.join("adapter_config.json");
    let raw = fs::read_to_string(cfg_path).ok()?;
    let val: Value = serde_json::from_str(&raw).ok()?;
    let r = val.get("r").and_then(|v| v.as_u64()).map(|v| v as usize);
    let alpha = val
        .get("lora_alpha")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32);
    Some((r, alpha))
}

impl LoraSafetensors {
    /// Open a standard `.safetensors` LoRA adapter file (or a PEFT directory containing `adapter_model.safetensors`).
    pub fn open(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        let mut path_buf = path.as_ref().to_path_buf();
        if path_buf.is_dir() {
            let peft_file = path_buf.join("adapter_model.safetensors");
            if peft_file.is_file() {
                path_buf = peft_file;
            }
        }
        let file = File::open(&path_buf).map_err(|source| GgufError::Io {
            path: path_buf.clone(),
            source,
        })?;
        let mmap = unsafe { Mmap::map(&file) }.map_err(|source| GgufError::Io {
            path: path_buf.clone(),
            source,
        })?;
        if mmap.len() < 8 {
            return Err(GgufError::UnexpectedEof);
        }
        let hdr_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let data_offset = 8usize
            .checked_add(hdr_len)
            .ok_or(GgufError::UnexpectedEof)?;
        if data_offset > mmap.len() {
            return Err(GgufError::UnexpectedEof);
        }

        let hdr_val: Value = serde_json::from_slice(&mmap[8..data_offset]).map_err(|e| {
            GgufError::Io {
                path: path_buf.clone(),
                source: io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("safetensors JSON header: {e}"),
                ),
            }
        })?;
        let hdr_obj = hdr_val.as_object().ok_or_else(|| GgufError::Io {
            path: path_buf.clone(),
            source: io::Error::new(io::ErrorKind::InvalidData, "safetensors header is not an object"),
        })?;

        let meta_map = hdr_obj
            .get("__metadata__")
            .and_then(|v| v.as_object());
        let meta_str = |k: &str| -> Option<String> {
            meta_map
                .and_then(|m| m.get(k))
                .and_then(|v| v.as_str())
                .map(|s| s.to_owned())
        };

        let peft_cfg = read_peft_adapter_config(&path_buf);
        let default_rank = meta_str("default_rank")
            .and_then(|s| s.parse::<usize>().ok())
            .or_else(|| peft_cfg.and_then(|(r, _)| r))
            .unwrap_or(0);
        let default_alpha = meta_str("default_alpha")
            .and_then(|s| s.parse::<f32>().ok())
            .or_else(|| peft_cfg.and_then(|(_, a)| a))
            .unwrap_or(if default_rank > 0 {
                default_rank as f32
            } else {
                1.0
            });
        let name = meta_str("name").unwrap_or_else(|| {
            path_buf
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("adapter")
                .to_owned()
        });
        let arch = meta_str("arch").unwrap_or_default();
        let base_sha256 = meta_str("base_sha256").unwrap_or_default();
        let trigger_tag = meta_str("trigger_tag").filter(|s| !s.is_empty());
        let layer_routed_scales: Vec<f32> = meta_str("layer_routed_scales")
            .and_then(|s| serde_json::from_str::<Vec<f32>>(&s).ok())
            .unwrap_or_default();
        let tensor_scales: HashMap<String, f32> = meta_str("tensor_scales")
            .and_then(|s| serde_json::from_str::<HashMap<String, f32>>(&s).ok())
            .unwrap_or_default();

        let mut grouped: BTreeMap<
            String,
            (
                Option<RawTensorInfo>,
                Option<RawTensorInfo>,
                Option<RawTensorInfo>,
            ),
        > = BTreeMap::new();

        for (k, v) in hdr_obj {
            if k == "__metadata__" {
                continue;
            }
            let Some((target, kind)) = strip_lora_key(k) else {
                continue;
            };
            let Some(obj) = v.as_object() else {
                continue;
            };
            let dtype_str = obj.get("dtype").and_then(|x| x.as_str()).unwrap_or("");
            let Some(dtype) = SafetensorDtype::from_str(dtype_str) else {
                return Err(GgufError::Io {
                    path: path_buf.clone(),
                    source: io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("unsupported safetensors dtype '{dtype_str}' for {k}"),
                    ),
                });
            };
            let shape_arr = obj
                .get("shape")
                .and_then(|x| x.as_array())
                .ok_or_else(|| GgufError::Io {
                    path: path_buf.clone(),
                    source: io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("missing shape for {k}"),
                    ),
                })?;
            let offsets = obj
                .get("data_offsets")
                .and_then(|x| x.as_array())
                .ok_or_else(|| GgufError::Io {
                    path: path_buf.clone(),
                    source: io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("missing data_offsets for {k}"),
                    ),
                })?;
            if offsets.len() != 2 {
                return Err(GgufError::Io {
                    path: path_buf.clone(),
                    source: io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("invalid data_offsets for {k}"),
                    ),
                });
            }
            let start = offsets[0].as_u64().unwrap_or(0) as usize;
            let end = offsets[1].as_u64().unwrap_or(0) as usize;
            if end < start || data_offset + end > mmap.len() {
                return Err(GgufError::TensorOutOfBounds(
                    k.clone(),
                    data_offset + end,
                    mmap.len(),
                ));
            }
            let mut shape = [0usize; 2];
            let ndim = shape_arr.len();
            if ndim == 0 || ndim > 2 {
                return Err(GgufError::Io {
                    path: path_buf.clone(),
                    source: io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("unexpected ndim={ndim} for {k}"),
                    ),
                });
            }
            for (di, dv) in shape_arr.iter().enumerate() {
                shape[di] = dv.as_u64().unwrap_or(0) as usize;
            }
            let expected_bytes = if ndim == 1 {
                shape[0] * dtype.elem_bytes()
            } else {
                shape[0] * shape[1] * dtype.elem_bytes()
            };
            if end - start != expected_bytes {
                return Err(GgufError::Io {
                    path: path_buf.clone(),
                    source: io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "byte size mismatch for {k}: offsets give {}, shape expects {expected_bytes}",
                            end - start
                        ),
                    ),
                });
            }
            let info = RawTensorInfo {
                dtype,
                shape,
                ndim,
                start,
                end,
            };
            let entry = grouped.entry(target).or_insert((None, None, None));
            match kind {
                "A" => entry.0 = Some(info),
                "B" => entry.1 = Some(info),
                "D" => entry.2 = Some(info),
                _ => {}
            }
        }

        let mut tensors = Vec::with_capacity(grouped.len());
        let mut by_target = HashMap::with_capacity(grouped.len());
        let mut inferred_rank = default_rank;

        for (target, (a_opt, b_opt, d_opt)) in grouped {
            let (Some(a), Some(b)) = (a_opt, b_opt) else {
                continue;
            };
            if a.ndim != 2 || b.ndim != 2 || a.shape[0] != b.shape[1] {
                return Err(GgufError::Io {
                    path: path_buf.clone(),
                    source: io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "LoRA shape mismatch for {target}: A={:?}, B={:?}",
                            a.shape, b.shape
                        ),
                    ),
                });
            }
            let rank = a.shape[0];
            let in_features = a.shape[1];
            let out_features = b.shape[0];
            if inferred_rank == 0 {
                inferred_rank = rank;
            }
            let scale = tensor_scales.get(&target).copied().unwrap_or_else(|| {
                if rank > 0 {
                    default_alpha / (rank as f32)
                } else {
                    1.0
                }
            });
            let (dora_mag_offset, dora_mag_bytes, dora_mag_dtype) = if let Some(d) = d_opt {
                if d.ndim != 1 || d.shape[0] != out_features {
                    return Err(GgufError::Io {
                        path: path_buf.clone(),
                        source: io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "DoRA mag shape mismatch for {target}: {:?} vs out_features={out_features}",
                                d.shape
                            ),
                        ),
                    });
                }
                (Some(d.start as u64), d.end - d.start, Some(d.dtype))
            } else {
                (None, 0, None)
            };

            let idx = tensors.len();
            by_target.insert(target.clone(), idx);
            tensors.push(LoraTensorMeta {
                target_tensor: target,
                in_features,
                out_features,
                rank,
                scale,
                a_offset: a.start as u64,
                a_bytes: a.end - a.start,
                a_dtype: a.dtype,
                b_offset: b.start as u64,
                b_bytes: b.end - b.start,
                b_dtype: b.dtype,
                dora_mag_offset,
                dora_mag_bytes,
                dora_mag_dtype,
            });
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
            header: LoraHeader {
                name,
                arch,
                base_sha256,
                default_rank: inferred_rank,
                default_alpha,
                trigger_tag,
                layer_routed_scales,
            },
            tensors,
            sha256_hex,
            hash64,
            mmap,
            data_offset,
            by_target,
        })
    }

    pub fn entry(&self, target_tensor: &str) -> Option<&LoraTensorMeta> {
        let &idx = self.by_target.get(target_tensor)?;
        self.tensors.get(idx)
    }

    /// Raw BF16 bytes for `[rank, in_features]` (zero-copy when stored as `BF16`).
    pub fn a_bf16_bytes(&self, meta: &LoraTensorMeta) -> Cow<'_, [u8]> {
        let start = self.data_offset + (meta.a_offset as usize);
        convert_to_bf16_bytes(&self.mmap[start..start + meta.a_bytes], meta.a_dtype)
    }

    /// Raw BF16 bytes for `[out_features, rank]` (zero-copy when stored as `BF16`).
    pub fn b_bf16_bytes(&self, meta: &LoraTensorMeta) -> Cow<'_, [u8]> {
        let start = self.data_offset + (meta.b_offset as usize);
        convert_to_bf16_bytes(&self.mmap[start..start + meta.b_bytes], meta.b_dtype)
    }

    pub fn a_f32(&self, meta: &LoraTensorMeta) -> Vec<f32> {
        let start = self.data_offset + (meta.a_offset as usize);
        decode_to_f32_vec(&self.mmap[start..start + meta.a_bytes], meta.a_dtype)
    }

    pub fn b_f32(&self, meta: &LoraTensorMeta) -> Vec<f32> {
        let start = self.data_offset + (meta.b_offset as usize);
        decode_to_f32_vec(&self.mmap[start..start + meta.b_bytes], meta.b_dtype)
    }

    pub fn dora_mag_f32(&self, meta: &LoraTensorMeta) -> Option<Vec<f32>> {
        let off = meta.dora_mag_offset? as usize;
        let dtype = meta.dora_mag_dtype?;
        let start = self.data_offset + off;
        Some(decode_to_f32_vec(
            &self.mmap[start..start + meta.dora_mag_bytes],
            dtype,
        ))
    }
}

pub struct LoraWriteEntry<'a> {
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

#[allow(clippy::too_many_arguments)]
pub fn write_lora_safetensors(
    out_path: &Path,
    name: &str,
    arch: &str,
    base_sha256: &str,
    default_rank: usize,
    default_alpha: f32,
    trigger_tag: Option<String>,
    entries: &[LoraWriteEntry<'_>],
) -> io::Result<()> {
    write_lora_safetensors_with_scales(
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
pub fn write_lora_safetensors_with_scales(
    out_path: &Path,
    name: &str,
    arch: &str,
    base_sha256: &str,
    default_rank: usize,
    default_alpha: f32,
    trigger_tag: Option<String>,
    layer_routed_scales: &[f32],
    entries: &[LoraWriteEntry<'_>],
) -> io::Result<()> {
    let mut header_map = Map::new();
    let mut metadata_map = Map::new();
    metadata_map.insert("format".into(), Value::String("pt".into()));
    metadata_map.insert("name".into(), Value::String(name.to_owned()));
    metadata_map.insert("arch".into(), Value::String(arch.to_owned()));
    if !base_sha256.is_empty() {
        metadata_map.insert("base_sha256".into(), Value::String(base_sha256.to_owned()));
    }
    metadata_map.insert("default_rank".into(), Value::String(default_rank.to_string()));
    metadata_map.insert(
        "default_alpha".into(),
        Value::String(format!("{default_alpha}")),
    );
    if let Some(ref tag) = trigger_tag {
        metadata_map.insert("trigger_tag".into(), Value::String(tag.clone()));
    }
    if !layer_routed_scales.is_empty()
        && let Ok(js) = serde_json::to_string(layer_routed_scales)
    {
        metadata_map.insert("layer_routed_scales".into(), Value::String(js));
    }

    let mut tensor_scales = BTreeMap::new();
    let mut cur_off = 0usize;
    for e in entries {
        assert_eq!(e.a_f32.len(), e.rank * e.in_features);
        assert_eq!(e.b_f32.len(), e.out_features * e.rank);
        tensor_scales.insert(e.target_tensor.clone(), e.scale);

        let a_bytes = e.a_f32.len() * 2;
        header_map.insert(
            format!("{}.lora_A", e.target_tensor),
            json!({
                "dtype": "BF16",
                "shape": [e.rank, e.in_features],
                "data_offsets": [cur_off, cur_off + a_bytes]
            }),
        );
        cur_off += a_bytes;

        let b_bytes = e.b_f32.len() * 2;
        header_map.insert(
            format!("{}.lora_B", e.target_tensor),
            json!({
                "dtype": "BF16",
                "shape": [e.out_features, e.rank],
                "data_offsets": [cur_off, cur_off + b_bytes]
            }),
        );
        cur_off += b_bytes;

        if let Some(dm) = e.dora_mag_f32 {
            assert_eq!(dm.len(), e.out_features);
            let d_bytes = dm.len() * 4;
            header_map.insert(
                format!("{}.dora_mag", e.target_tensor),
                json!({
                    "dtype": "F32",
                    "shape": [e.out_features],
                    "data_offsets": [cur_off, cur_off + d_bytes]
                }),
            );
            cur_off += d_bytes;
        }
    }

    if !tensor_scales.is_empty()
        && let Ok(js) = serde_json::to_string(&tensor_scales)
    {
        metadata_map.insert("tensor_scales".into(), Value::String(js));
    }
    header_map.insert("__metadata__".into(), Value::Object(metadata_map));

    let mut hdr_bytes = serde_json::to_vec(&Value::Object(header_map))
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    while !hdr_bytes.len().is_multiple_of(8) {
        hdr_bytes.push(b' ');
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let file = File::create(out_path)?;
    let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);
    w.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
    w.write_all(&hdr_bytes)?;

    let mut bf_buf = Vec::new();
    for e in entries {
        bf_buf.clear();
        bf_buf.reserve(e.a_f32.len() * 2);
        for &v in e.a_f32 {
            bf_buf.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        w.write_all(&bf_buf)?;

        bf_buf.clear();
        bf_buf.reserve(e.b_f32.len() * 2);
        for &v in e.b_f32 {
            bf_buf.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        w.write_all(&bf_buf)?;

        if let Some(dm) = e.dora_mag_f32 {
            for &v in dm {
                w.write_all(&v.to_le_bytes())?;
            }
        }
    }
    w.flush()
}
