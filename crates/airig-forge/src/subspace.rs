use airig_cpu::PinnedPool;
use airig_gguf::quant::dequantize_row;
use airig_gguf::{GgufModelSet, LoraWriteEntry, write_lora_safetensors};
use half::{bf16, f16};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

const ADVISE_THRESHOLD_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubspaceImportReport {
    pub adapter_name: String,
    pub arch: String,
    pub edit_format: String,
    pub rank: usize,
    pub out_features: usize,
    pub tensors_projected: usize,
    pub total_lora_params: usize,
    pub vram_bf16_bytes: usize,
    pub out_path: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum SubspaceTargetKind {
    AttnOut,
    FfnDown,
}

impl SubspaceTargetKind {
    fn from_raw_target(raw: &str) -> Option<Self> {
        let norm = raw.trim().strip_suffix(".weight").unwrap_or(raw.trim());
        match norm {
            "attn.wo_b"
            | "attn_output_b"
            | "attn.wo"
            | "attn_output"
            | "self_attn.o_proj"
            | "attn.o_proj"
            | "ssm_out" => Some(Self::AttnOut),
            "ffn.shared_experts.w2"
            | "ffn_down_shexp"
            | "shared_experts.down_proj"
            | "ffn.w2"
            | "ffn_down"
            | "mlp.down_proj" => Some(Self::FfnDown),
            _ => None,
        }
    }

    fn resolve_gguf_tensor_name(self, model: &GgufModelSet, layer: usize) -> Option<String> {
        let candidates: &[&str] = match self {
            Self::AttnOut => &["attn_output_b.weight", "attn_output.weight", "ssm_out.weight"],
            Self::FfnDown => &["ffn_down_shexp.weight", "ffn_down.weight"],
        };
        for suf in candidates {
            let name = format!("blk.{layer}.{suf}");
            if model.tensor(&name).is_some() {
                return Some(name);
            }
        }
        None
    }
}

struct ParsedSubspaceSpec {
    edit_format: String,
    rank: usize,
    out_features: usize,
    /// Orthonormal (or subspace) basis `[out_features, rank]` row-major per `(layer, target)` or layer.
    default_basis: Option<Vec<f32>>,
    layer_basis: BTreeMap<usize, Vec<f32>>,
    target_basis: BTreeMap<(usize, SubspaceTargetKind), Vec<f32>>,
    /// Positive removal strength `s` in `W' = W - s * B * B^T * W`.
    strengths: BTreeMap<(usize, SubspaceTargetKind), f32>,
}

impl ParsedSubspaceSpec {
    fn basis_for(&self, layer: usize, kind: SubspaceTargetKind) -> Option<&[f32]> {
        if let Some(b) = self.target_basis.get(&(layer, kind)) {
            return Some(b.as_slice());
        }
        if let Some(b) = self.layer_basis.get(&layer) {
            return Some(b.as_slice());
        }
        self.default_basis.as_deref()
    }
}

fn decode_safetensor_f32(raw: &[u8], dtype_str: &str) -> Result<Vec<f32>, String> {
    match dtype_str {
        "F32" => Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        "BF16" => Ok(raw
            .chunks_exact(2)
            .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()),
        "F16" => Ok(raw
            .chunks_exact(2)
            .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()),
        _ => Err(format!("unsupported safetensors dtype '{dtype_str}'")),
    }
}

fn parse_layer_prefix(rest: &str) -> Option<(usize, &str)> {
    let after_layer = rest.strip_prefix("layer")?;
    if let Some((l_str, tail)) = after_layer.split_once('.') {
        let l = l_str.parse::<usize>().ok()?;
        Some((l, tail))
    } else {
        let l = after_layer.parse::<usize>().ok()?;
        Some((l, ""))
    }
}

fn parse_subspace_safetensors(path: &Path) -> Result<ParsedSubspaceSpec, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.len() < 8 {
        return Err(format!("safetensors file too short: {}", path.display()));
    }
    let hdr_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    let data_off = 8usize
        .checked_add(hdr_len)
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| format!("safetensors header out of bounds in {}", path.display()))?;
    let hdr: Value = serde_json::from_slice(&bytes[8..data_off])
        .map_err(|e| format!("parse safetensors JSON in {}: {e}", path.display()))?;
    let obj = hdr
        .as_object()
        .ok_or_else(|| format!("safetensors header is not an object in {}", path.display()))?;

    let mut rank = 0usize;
    let mut out_features = 0usize;
    let mut default_basis: Option<Vec<f32>> = None;
    let mut layer_basis: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
    let mut target_basis: BTreeMap<(usize, SubspaceTargetKind), Vec<f32>> = BTreeMap::new();
    let mut strengths: BTreeMap<(usize, SubspaceTargetKind), f32> = BTreeMap::new();

    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        let info = v
            .as_object()
            .ok_or_else(|| format!("invalid tensor entry '{k}'"))?;
        let dtype_str = info
            .get("dtype")
            .and_then(|x| x.as_str())
            .ok_or_else(|| format!("missing dtype for '{k}'"))?;
        let shape_arr = info
            .get("shape")
            .and_then(|x| x.as_array())
            .ok_or_else(|| format!("missing shape for '{k}'"))?;
        let shape: Vec<usize> = shape_arr
            .iter()
            .map(|x| x.as_u64().unwrap_or(0) as usize)
            .collect();
        let offs = info
            .get("data_offsets")
            .and_then(|x| x.as_array())
            .filter(|a| a.len() == 2)
            .ok_or_else(|| format!("invalid data_offsets for '{k}'"))?;
        let s = offs[0].as_u64().unwrap_or(0) as usize;
        let e = offs[1].as_u64().unwrap_or(0) as usize;
        if e < s || data_off + e > bytes.len() {
            return Err(format!("tensor '{k}' data_offsets out of bounds"));
        }
        let raw_slice = &bytes[data_off + s..data_off + e];

        if k == "basis" || k.starts_with("basis.") {
            if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
                return Err(format!("expected 2D [out_dim, rank] basis for '{k}', got {shape:?}"));
            }
            if out_features == 0 {
                out_features = shape[0];
                rank = shape[1];
            } else if shape[0] != out_features || shape[1] != rank {
                return Err(format!(
                    "inconsistent basis shape on '{k}': got {shape:?}, expected [{out_features}, {rank}]"
                ));
            }
            let vals = decode_safetensor_f32(raw_slice, dtype_str)?;
            if vals.len() != out_features * rank {
                return Err(format!("element count mismatch on '{k}'"));
            }
            if k == "basis" {
                default_basis = Some(vals);
            } else if let Some(rest) = k.strip_prefix("basis.")
                && let Some((layer, tail)) = parse_layer_prefix(rest)
            {
                if tail.is_empty() {
                    layer_basis.insert(layer, vals);
                } else if let Some(kind) = SubspaceTargetKind::from_raw_target(tail) {
                    target_basis.insert((layer, kind), vals);
                }
            }
        } else if let Some(rest) = k.strip_prefix("strength.")
            && let Some((layer, tail)) = parse_layer_prefix(rest)
            && let Some(kind) = SubspaceTargetKind::from_raw_target(tail)
        {
            let vals = decode_safetensor_f32(raw_slice, dtype_str)?;
            if vals.len() != 1 {
                return Err(format!("expected scalar strength for '{k}', got len={}", vals.len()));
            }
            let sv = vals[0];
            if sv.is_finite() && sv.abs() > 0.0 {
                strengths.insert((layer, kind), sv);
            }
        }
    }

    if rank == 0 || out_features == 0 {
        return Err(format!("no valid 2D basis tensors found in {}", path.display()));
    }
    if strengths.is_empty() {
        return Err(format!("no non-zero strength.* entries found in {}", path.display()));
    }

    Ok(ParsedSubspaceSpec {
        edit_format: "safetensors".into(),
        rank,
        out_features,
        default_basis,
        layer_basis,
        target_basis,
        strengths,
    })
}

struct NpyArrayF32 {
    shape: Vec<usize>,
    c_data: Vec<f32>,
}

fn parse_npy_f32(raw: &[u8], entry_name: &str) -> Result<NpyArrayF32, String> {
    if raw.len() < 10 || &raw[0..6] != b"\x93NUMPY" {
        return Err(format!("{entry_name}: invalid .npy magic"));
    }
    let major = raw[6];
    let (hdr_start, hdr_len) = match major {
        1 => (
            10usize,
            u16::from_le_bytes([raw[8], raw[9]]) as usize,
        ),
        2 | 3 => {
            if raw.len() < 12 {
                return Err(format!("{entry_name}: truncated .npy v{major} header"));
            }
            (
                12usize,
                u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize,
            )
        }
        other => return Err(format!("{entry_name}: unsupported .npy version {other}")),
    };
    let data_off = hdr_start
        .checked_add(hdr_len)
        .filter(|&end| end <= raw.len())
        .ok_or_else(|| format!("{entry_name}: .npy header exceeds buffer"))?;
    let hdr_txt = std::str::from_utf8(&raw[hdr_start..data_off])
        .map_err(|e| format!("{entry_name}: non-utf8 .npy header: {e}"))?;

    let descr = extract_py_dict_str(hdr_txt, "descr")
        .ok_or_else(|| format!("{entry_name}: missing 'descr' in {hdr_txt}"))?;
    let fortran_order = extract_py_dict_bool(hdr_txt, "fortran_order").unwrap_or(false);
    let shape = extract_py_dict_shape(hdr_txt)
        .ok_or_else(|| format!("{entry_name}: missing 'shape' in {hdr_txt}"))?;
    let n_elems: usize = shape.iter().copied().product::<usize>();
    let body = &raw[data_off..];

    let raw_vals: Vec<f32> = match descr.as_str() {
        "<f4" | "|f4" => {
            if body.len() != n_elems * 4 {
                return Err(format!("{entry_name}: byte len {} != {}*4", body.len(), n_elems));
            }
            body.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }
        "<f2" => {
            if body.len() != n_elems * 2 {
                return Err(format!("{entry_name}: byte len {} != {}*2", body.len(), n_elems));
            }
            body.chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()
        }
        "<f8" => {
            if body.len() != n_elems * 8 {
                return Err(format!("{entry_name}: byte len {} != {}*8", body.len(), n_elems));
            }
            body.chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32)
                .collect()
        }
        other => return Err(format!("{entry_name}: unsupported .npy float descr '{other}'")),
    };

    let c_data = if !fortran_order || shape.len() <= 1 {
        raw_vals
    } else if shape.len() == 2 {
        let (d0, d1) = (shape[0], shape[1]);
        let mut out = vec![0.0f32; d0 * d1];
        for i0 in 0..d0 {
            for i1 in 0..d1 {
                out[i0 * d1 + i1] = raw_vals[i0 + i1 * d0];
            }
        }
        out
    } else if shape.len() == 3 {
        let (d0, d1, d2) = (shape[0], shape[1], shape[2]);
        let mut out = vec![0.0f32; d0 * d1 * d2];
        for i0 in 0..d0 {
            for i1 in 0..d1 {
                for i2 in 0..d2 {
                    out[(i0 * d1 + i1) * d2 + i2] = raw_vals[i0 + d0 * (i1 + d1 * i2)];
                }
            }
        }
        out
    } else {
        return Err(format!(
            "{entry_name}: fortran_order=True unsupported for ndim={}",
            shape.len()
        ));
    };

    Ok(NpyArrayF32 { shape, c_data })
}

fn extract_py_dict_str(hdr: &str, key: &str) -> Option<String> {
    for q in ['\'', '"'] {
        let pat = format!("{q}{key}{q}");
        if let Some(pos) = hdr.find(&pat) {
            let after = &hdr[pos + pat.len()..];
            let colon = after.find(':')?;
            let val_part = after[colon + 1..].trim_start();
            let vq = val_part.chars().next()?;
            if vq == '\'' || vq == '"' {
                let inner = &val_part[1..];
                let end = inner.find(vq)?;
                return Some(inner[..end].to_owned());
            }
        }
    }
    None
}

fn extract_py_dict_bool(hdr: &str, key: &str) -> Option<bool> {
    for q in ['\'', '"'] {
        let pat = format!("{q}{key}{q}");
        if let Some(pos) = hdr.find(&pat) {
            let after = &hdr[pos + pat.len()..];
            let colon = after.find(':')?;
            let val_part = after[colon + 1..].trim_start();
            if val_part.starts_with("True") {
                return Some(true);
            }
            if val_part.starts_with("False") {
                return Some(false);
            }
        }
    }
    None
}

fn extract_py_dict_shape(hdr: &str) -> Option<Vec<usize>> {
    for q in ['\'', '"'] {
        let pat = format!("{q}shape{q}");
        if let Some(pos) = hdr.find(&pat) {
            let after = &hdr[pos + pat.len()..];
            let lp = after.find('(')?;
            let rp = after[lp + 1..].find(')')?;
            let tuple_body = &after[lp + 1..lp + 1 + rp];
            let mut dims = Vec::new();
            for part in tuple_body.split(',') {
                let t = part.trim();
                if t.is_empty() {
                    continue;
                }
                dims.push(t.parse::<usize>().ok()?);
            }
            return Some(dims);
        }
    }
    None
}

fn parse_subspace_npz(path: &Path) -> Result<ParsedSubspaceSpec, String> {
    let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut archive =
        zip::ZipArchive::new(file).map_err(|e| format!("open npz {}: {e}", path.display()))?;

    let mut q_bytes: Option<Vec<u8>> = None;
    let mut scales_bytes: Option<Vec<u8>> = None;
    for idx in 0..archive.len() {
        let mut zf = archive
            .by_index(idx)
            .map_err(|e| format!("read npz entry {idx}: {e}"))?;
        let nm = zf.name().to_owned();
        if nm == "Q.npy" || nm == "basis.npy" {
            let mut buf = Vec::with_capacity(zf.size() as usize);
            zf.read_to_end(&mut buf)
                .map_err(|e| format!("read {nm}: {e}"))?;
            q_bytes = Some(buf);
        } else if nm == "scales.npy" || nm == "strengths.npy" {
            let mut buf = Vec::with_capacity(zf.size() as usize);
            zf.read_to_end(&mut buf)
                .map_err(|e| format!("read {nm}: {e}"))?;
            scales_bytes = Some(buf);
        }
    }

    let qb = q_bytes.ok_or_else(|| format!("missing Q.npy in {}", path.display()))?;
    let sb = scales_bytes.ok_or_else(|| format!("missing scales.npy in {}", path.display()))?;
    let q_arr = parse_npy_f32(&qb, "Q.npy")?;
    let s_arr = parse_npy_f32(&sb, "scales.npy")?;

    if s_arr.shape.len() != 2 || s_arr.shape[1] != 2 {
        return Err(format!(
            "expected scales.npy shape [n_layer, 2], got {:?}",
            s_arr.shape
        ));
    }
    let n_layers = s_arr.shape[0];

    let mut default_basis = None;
    let mut layer_basis = BTreeMap::new();
    let (out_features, rank) = if q_arr.shape.len() == 2 {
        default_basis = Some(q_arr.c_data);
        (q_arr.shape[0], q_arr.shape[1])
    } else if q_arr.shape.len() == 3 && q_arr.shape[0] == n_layers {
        let d = q_arr.shape[1];
        let r = q_arr.shape[2];
        for l in 0..n_layers {
            layer_basis.insert(l, q_arr.c_data[l * d * r..(l + 1) * d * r].to_vec());
        }
        (d, r)
    } else {
        return Err(format!("unsupported Q.npy shape {:?}", q_arr.shape));
    };

    let mut strengths = BTreeMap::new();
    for l in 0..n_layers {
        let s_attn = s_arr.c_data[l * 2];
        let s_shexp = s_arr.c_data[l * 2 + 1];
        if s_attn.is_finite() && s_attn.abs() > 0.0 {
            strengths.insert((l, SubspaceTargetKind::AttnOut), s_attn);
        }
        if s_shexp.is_finite() && s_shexp.abs() > 0.0 {
            strengths.insert((l, SubspaceTargetKind::FfnDown), s_shexp);
        }
    }
    if strengths.is_empty() {
        return Err(format!("no non-zero scales in {}", path.display()));
    }

    Ok(ParsedSubspaceSpec {
        edit_format: "npz".into(),
        rank,
        out_features,
        default_basis,
        layer_basis,
        target_basis: BTreeMap::new(),
        strengths,
    })
}

/// Convert a directional subspace removal spec (`W' = W - s * B * B^T * W`, from either
/// `.safetensors` like OpenUncensored `edit.safetensors` or `.npz` like Lucid `abliteration-edit.npz`)
/// into a zero-requantization AI-Rig `.safetensors` GPU LoRA adapter (`W + (-s) * B @ (B^T @ W)`),
/// reading read-only GGUF base tensors without modifying any model shard.
pub fn import_subspace_as_lora(
    in_shards: &[PathBuf],
    edit_path: &Path,
    out_lora: &Path,
    adapter_name: Option<&str>,
    scale_mult: f32,
) -> Result<SubspaceImportReport, String> {
    if in_shards.is_empty() {
        return Err("no input GGUF shards provided".into());
    }
    if !scale_mult.is_finite() || scale_mult == 0.0 {
        return Err(format!("invalid scale_mult={scale_mult}"));
    }

    let ext = edit_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let spec = if ext == "npz" {
        parse_subspace_npz(edit_path)?
    } else {
        parse_subspace_safetensors(edit_path)?
    };

    let model = GgufModelSet::open(in_shards).map_err(|e| format!("open base GGUF: {e}"))?;
    let arch = model
        .meta("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("deepseek41")
        .to_owned();
    let resolved_name = adapter_name
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| {
            out_lora
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("subspace-abliterated")
                .to_owned()
        });

    let pool = PinnedPool::default_ryzen7700();
    let rank = spec.rank;
    let out_dim = spec.out_features;

    struct ComputedPair {
        target_tensor: String,
        in_dim: usize,
        scale: f32,
        a_f32: Vec<f32>,
        b_f32: Vec<f32>,
    }

    let mut computed: Vec<ComputedPair> = Vec::with_capacity(spec.strengths.len());
    let mut total_lora_params = 0usize;

    for (&(layer, kind), &raw_s) in &spec.strengths {
        let Some(target_tensor) = kind.resolve_gguf_tensor_name(&model, layer) else {
            return Err(format!(
                "base GGUF is missing target tensor for layer {layer} ({kind:?})"
            ));
        };
        let basis = spec
            .basis_for(layer, kind)
            .ok_or_else(|| format!("missing subspace basis for layer {layer} ({kind:?})"))?;
        if basis.iter().any(|v| !v.is_finite()) {
            return Err(format!("non-finite basis entry at layer {layer}"));
        }

        let tref = model
            .req_tensor(&target_tensor)
            .map_err(|e| format!("req_tensor {target_tensor}: {e}"))?;
        let in_dim = tref.desc.ne0();
        let rows = tref.desc.rows_total();
        if rows != out_dim {
            return Err(format!(
                "row count mismatch on {target_tensor}: GGUF rows={rows} vs basis out_features={out_dim}"
            ));
        }

        let src_qt = tref.desc.quant;
        let src_rb = src_qt.row_bytes(in_dim);
        let src_bytes = tref.as_bytes();

        let n_chunks = (pool.num_workers() + 1).min(out_dim.max(1));
        let chunk_rows = out_dim.div_ceil(n_chunks);
        let partials: Vec<Mutex<Vec<f64>>> = (0..n_chunks)
            .map(|_| Mutex::new(vec![0.0f64; rank * in_dim]))
            .collect();

        pool.dispatch(n_chunks, |cidx| {
            let r0 = cidx * chunk_rows;
            let r1 = ((cidx + 1) * chunk_rows).min(out_dim);
            if r0 >= r1 {
                return;
            }
            let mut local_a = vec![0.0f64; rank * in_dim];
            let mut w_row = vec![0.0f32; in_dim];
            for r in r0..r1 {
                dequantize_row(src_qt, &src_bytes[r * src_rb..(r + 1) * src_rb], &mut w_row);
                let b_row = &basis[r * rank..(r + 1) * rank];
                for k_idx in 0..rank {
                    let b_rk = b_row[k_idx] as f64;
                    if b_rk == 0.0 {
                        continue;
                    }
                    let dst = &mut local_a[k_idx * in_dim..(k_idx + 1) * in_dim];
                    for (d, &wv) in dst.iter_mut().zip(w_row.iter()) {
                        *d += b_rk * (wv as f64);
                    }
                }
            }
            *partials[cidx].lock().unwrap() = local_a;
        });

        if tref.desc.byte_len >= ADVISE_THRESHOLD_BYTES {
            tref.advise_dontneed();
        }

        let mut a_f64 = vec![0.0f64; rank * in_dim];
        for p in partials {
            let chunk_a = p.into_inner().unwrap();
            for (acc, &v) in a_f64.iter_mut().zip(chunk_a.iter()) {
                *acc += v;
            }
        }
        let a_f32: Vec<f32> = a_f64.into_iter().map(|v| v as f32).collect();
        let b_f32: Vec<f32> = basis.to_vec();

        total_lora_params += a_f32.len() + b_f32.len();
        computed.push(ComputedPair {
            target_tensor,
            in_dim,
            scale: -(raw_s * scale_mult),
            a_f32,
            b_f32,
        });
    }

    let entries: Vec<LoraWriteEntry<'_>> = computed
        .iter()
        .map(|c| LoraWriteEntry {
            target_tensor: c.target_tensor.clone(),
            in_features: c.in_dim,
            out_features: out_dim,
            rank,
            scale: c.scale,
            a_f32: &c.a_f32,
            b_f32: &c.b_f32,
            dora_mag_f32: None,
        })
        .collect();

    write_lora_safetensors(
        out_lora,
        &resolved_name,
        &arch,
        "",
        rank,
        rank as f32,
        None,
        &entries,
    )
    .map_err(|e| format!("write {}: {e}", out_lora.display()))?;

    Ok(SubspaceImportReport {
        adapter_name: resolved_name,
        arch,
        edit_format: spec.edit_format,
        rank,
        out_features: out_dim,
        tensors_projected: computed.len(),
        total_lora_params,
        vram_bf16_bytes: total_lora_params * 2,
        out_path: out_lora.to_string_lossy().into_owned(),
    })
}
