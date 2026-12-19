use crate::surgeon::validate_safe_output_dir;
use airig_cpu::PinnedPool;
use airig_gguf::quant::{dequantize_row, quantize_row_with_imatrix};
use airig_gguf::writer::{
    DEFAULT_COPY_CHUNK_BYTES, PlannedWriteTensor, collect_merged_metadata,
    write_gguf_shards_streaming,
};
use airig_gguf::{AirwPack, GgufError, GgufModelSet, MetaValue, QuantType};
use half::bf16;
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

const ADVISE_THRESHOLD_BYTES: usize = 4 * 1024 * 1024;

#[inline]
fn decode_bf16_slice(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for ch in bytes.chunks_exact(2) {
        out.push(bf16::from_le_bytes([ch[0], ch[1]]).to_f32());
    }
    out
}

fn target_merge_quant(src_qt: QuantType) -> QuantType {
    match src_qt {
        QuantType::F32
        | QuantType::F16
        | QuantType::BF16
        | QuantType::Q4_0
        | QuantType::Q8_0
        | QuantType::Q2_0
        | QuantType::Q4_K
        | QuantType::IQ2_S
        | QuantType::IQ3_S
        | QuantType::IQ4_NL
        | QuantType::MXFP4 => src_qt,
        // Upgrade exotic sub-3-bit/K quants without direct encoders cleanly to IQ3_S or Q4_K on merged layers
        QuantType::IQ2_XXS | QuantType::IQ2_XS | QuantType::IQ1_S | QuantType::Q2_K => {
            QuantType::IQ2_S
        }
        QuantType::IQ3_XXS | QuantType::Q3_K => QuantType::IQ3_S,
        QuantType::IQ4_XS => QuantType::Q4_K,
        QuantType::Q5_1 | QuantType::Q5_K | QuantType::Q6_K | QuantType::MXFP8 => QuantType::Q8_0,
    }
}

/// Permanently fuse an `AIRW` v1 LoRA/DoRA weight pack (`W' = dora_scale * (W + scale * B @ A)`)
/// into read-only base GGUF shards, emitting new standalone shards under `out_dir`.
pub fn merge_airw_into_gguf(
    in_shards: &[PathBuf],
    airw_path: &Path,
    out_dir: &Path,
    file_stem: &str,
    max_shard_gb: usize,
    imatrix_by_tensor: Option<&BTreeMap<String, Vec<f32>>>,
) -> Result<Vec<PathBuf>, String> {
    validate_safe_output_dir(in_shards, out_dir)?;
    let model = GgufModelSet::open(in_shards).map_err(|e| format!("open base GGUF: {e}"))?;
    let pack = AirwPack::open(airw_path).map_err(|e| format!("open AIRW pack: {e}"))?;
    let pool = PinnedPool::default_ryzen7700();

    let mut merged_meta = collect_merged_metadata(&model);
    merged_meta.insert(
        "airig.forge.merged_adapter".into(),
        MetaValue::Str(pack.header.name.clone()),
    );
    merged_meta.insert(
        "airig.forge.merged_adapter_sha256".into(),
        MetaValue::Str(pack.sha256_hex.clone()),
    );

    let mut planned = Vec::with_capacity(model.total_tensors());
    for shard in &model.shards {
        for desc in &shard.tensors {
            let dst_qt = if pack.entry(&desc.name).is_some() {
                target_merge_quant(desc.quant)
            } else {
                desc.quant
            };
            planned.push(PlannedWriteTensor::new(&desc.name, desc.dims.clone(), dst_qt));
        }
    }

    let align = model
        .meta("general.alignment")
        .and_then(|v| v.as_u64())
        .filter(|&a| a.is_power_of_two())
        .unwrap_or(32);
    let max_shard_bytes = (max_shard_gb.max(1) as u64) * 1024 * 1024 * 1024;

    if out_dir.exists()
        && let Ok(rd) = fs::read_dir(out_dir)
    {
        for e in rd.flatten() {
            if e.path()
                .extension()
                .and_then(|x| x.to_str())
                .is_some_and(|ext| ext == "gguf")
            {
                let _ = fs::remove_file(e.path());
            }
        }
    }

    let out_paths = write_gguf_shards_streaming(
        out_dir,
        file_stem,
        &merged_meta,
        planned,
        max_shard_bytes,
        align,
        |pt, w| {
            let tref = model.req_tensor(&pt.name)?;
            let src_bytes = tref.as_bytes();
            let Some(meta) = pack.entry(&pt.name) else {
                for chunk in src_bytes.chunks(DEFAULT_COPY_CHUNK_BYTES) {
                    w.write_all(chunk).map_err(|source| GgufError::Io {
                        path: out_dir.to_path_buf(),
                        source,
                    })?;
                }
                if tref.desc.byte_len >= ADVISE_THRESHOLD_BYTES {
                    tref.advise_dontneed();
                }
                return Ok(src_bytes.len());
            };

            let in_dim = meta.in_features;
            let out_dim = meta.out_features;
            let rank = meta.rank;
            let scale = meta.scale;
            if tref.desc.ne0() != in_dim || tref.desc.rows_total() != out_dim {
                return Err(GgufError::Io {
                    path: out_dir.to_path_buf(),
                    source: io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "AIRW dim mismatch on {}: GGUF ({}, {}) vs AIRW ({in_dim}, {out_dim})",
                            pt.name,
                            tref.desc.ne0(),
                            tref.desc.rows_total()
                        ),
                    ),
                });
            }

            let a_f32 = decode_bf16_slice(pack.a_bytes(meta)); // [rank, in_dim]
            let b_f32 = decode_bf16_slice(pack.b_bytes(meta)); // [out_dim, rank]
            let dora_mag = pack.dora_mag_f32(meta);
            let imat = imatrix_by_tensor.and_then(|m| m.get(&pt.name).map(|v| v.as_slice()));

            let src_qt = tref.desc.quant;
            let dst_qt = pt.quant;
            let src_rb = src_qt.row_bytes(in_dim);
            let dst_rb = dst_qt.row_bytes(in_dim);

            let n_chunks = (pool.num_workers() + 1).min(out_dim.max(1));
            let chunk_rows = out_dim.div_ceil(n_chunks);
            let chunks_out: Vec<Mutex<Result<Vec<u8>, String>>> =
                (0..n_chunks).map(|_| Mutex::new(Ok(Vec::new()))).collect();

            pool.dispatch(n_chunks, |cidx| {
                let r0 = cidx * chunk_rows;
                let r1 = ((cidx + 1) * chunk_rows).min(out_dim);
                if r0 >= r1 {
                    return;
                }
                let mut buf = vec![0u8; (r1 - r0) * dst_rb];
                let mut w_row = vec![0.0f32; in_dim];
                for (lr, r) in (r0..r1).enumerate() {
                    dequantize_row(src_qt, &src_bytes[r * src_rb..(r + 1) * src_rb], &mut w_row);
                    let b_row = &b_f32[r * rank..(r + 1) * rank];
                    for k_idx in 0..rank {
                        let bk = scale * b_row[k_idx];
                        if bk == 0.0 {
                            continue;
                        }
                        let a_row = &a_f32[k_idx * in_dim..(k_idx + 1) * in_dim];
                        for j in 0..in_dim {
                            w_row[j] += bk * a_row[j];
                        }
                    }
                    if let Some(ref dm) = dora_mag {
                        let norm: f32 = w_row.iter().map(|v| v * v).sum::<f32>().sqrt();
                        if norm > 1e-12 {
                            let mult = dm[r] / norm;
                            for v in &mut w_row {
                                *v *= mult;
                            }
                        }
                    }
                    if let Err(err) = quantize_row_with_imatrix(
                        dst_qt,
                        &w_row,
                        imat,
                        &mut buf[lr * dst_rb..(lr + 1) * dst_rb],
                    ) {
                        *chunks_out[cidx].lock().unwrap() = Err(err);
                        return;
                    }
                }
                *chunks_out[cidx].lock().unwrap() = Ok(buf);
            });

            let mut written = 0usize;
            for ch_res in chunks_out {
                let ch = ch_res.into_inner().unwrap().map_err(|e| GgufError::Io {
                    path: out_dir.to_path_buf(),
                    source: io::Error::other(e),
                })?;
                w.write_all(&ch).map_err(|source| GgufError::Io {
                    path: out_dir.to_path_buf(),
                    source,
                })?;
                written += ch.len();
            }
            if tref.desc.byte_len >= ADVISE_THRESHOLD_BYTES {
                tref.advise_dontneed();
            }
            Ok(written)
        },
    )
    .map_err(|e| format!("merge_airw_into_gguf failed: {e}"))?;

    // Copy `expert_rank.bin` from source directory if present
    if let Some(s0) = in_shards.first().and_then(|p| p.parent()) {
        let src_rank = s0.join("expert_rank.bin");
        if src_rank.is_file() {
            let _ = fs::copy(src_rank, out_dir.join("expert_rank.bin"));
        }
    }

    Ok(out_paths)
}
