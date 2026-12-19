use airig_gguf::quant::quantize_row_with_imatrix;
use airig_gguf::{MetaValue, PlannedWriteTensor, QuantType, write_gguf_shards_streaming};
use half::bf16;
use memmap2::Mmap;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Debug, Deserialize)]
struct Manifest {
    prefix: String,
    out_dir: String,
    max_shard_bytes: u64,
    #[serde(default = "default_alignment")]
    alignment: u64,
    #[serde(default)]
    unlink_after_write: bool,
    meta: Vec<MetaItem>,
    tensors: Vec<TensorItem>,
}

fn default_alignment() -> u64 {
    32
}

#[derive(Debug, Deserialize)]
struct MetaItem {
    key: String,
    kind: String,
    value: serde_json::Value,
}

#[derive(Debug, Deserialize)]
struct TensorItem {
    name: String,
    dims: Vec<u64>,
    quant: String,
    /// `"f32"` or `"bf16"` raw row-major input file.
    src_dtype: String,
    src_path: String,
    #[serde(default)]
    imatrix_path: Option<String>,
}

fn parse_quant(s: &str) -> Result<QuantType, String> {
    match s.to_ascii_uppercase().as_str() {
        "F32" => Ok(QuantType::F32),
        "F16" => Ok(QuantType::F16),
        "BF16" => Ok(QuantType::BF16),
        "Q4_0" => Ok(QuantType::Q4_0),
        "Q8_0" => Ok(QuantType::Q8_0),
        "Q2_0" => Ok(QuantType::Q2_0),
        "Q4_K" => Ok(QuantType::Q4_K),
        "IQ2_XXS" => Ok(QuantType::IQ2_XXS),
        "IQ2_S" => Ok(QuantType::IQ2_S),
        "IQ3_S" => Ok(QuantType::IQ3_S),
        "IQ4_NL" => Ok(QuantType::IQ4_NL),
        "MXFP4" => Ok(QuantType::MXFP4),
        other => Err(format!("unsupported quant '{other}'")),
    }
}

fn parse_meta_item(item: &MetaItem) -> Result<MetaValue, String> {
    match item.kind.as_str() {
        "str" => Ok(MetaValue::Str(
            item.value.as_str().ok_or("expected str")?.to_owned(),
        )),
        "u32" => Ok(MetaValue::U32(
            item.value.as_u64().ok_or("expected u32")? as u32,
        )),
        "u64" => Ok(MetaValue::U64(item.value.as_u64().ok_or("expected u64")?)),
        "i32" => Ok(MetaValue::I32(
            item.value.as_i64().ok_or("expected i32")? as i32,
        )),
        "f32" => Ok(MetaValue::F32(
            item.value.as_f64().ok_or("expected f32")? as f32,
        )),
        "bool" => Ok(MetaValue::Bool(
            item.value.as_bool().ok_or("expected bool")?,
        )),
        "arr_str" => {
            let arr = item.value.as_array().ok_or("expected arr_str")?;
            Ok(MetaValue::Array(
                arr.iter()
                    .map(|v| MetaValue::Str(v.as_str().unwrap_or("").to_owned()))
                    .collect(),
            ))
        }
        "arr_u32" => {
            let arr = item.value.as_array().ok_or("expected arr_u32")?;
            Ok(MetaValue::Array(
                arr.iter()
                    .map(|v| MetaValue::U32(v.as_u64().unwrap_or(0) as u32))
                    .collect(),
            ))
        }
        "arr_i32" => {
            let arr = item.value.as_array().ok_or("expected arr_i32")?;
            Ok(MetaValue::Array(
                arr.iter()
                    .map(|v| MetaValue::I32(v.as_i64().unwrap_or(0) as i32))
                    .collect(),
            ))
        }
        "arr_f32" => {
            let arr = item.value.as_array().ok_or("expected arr_f32")?;
            Ok(MetaValue::Array(
                arr.iter()
                    .map(|v| MetaValue::F32(v.as_f64().unwrap_or(0.0) as f32))
                    .collect(),
            ))
        }
        other => Err(format!("unsupported meta kind '{other}' for key '{}'", item.key)),
    }
}

fn load_imatrix_f32(path: &Path, expected_len: usize) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read imatrix {}: {e}", path.display()))?;
    if bytes.len() != expected_len * 4 {
        return Err(format!(
            "imatrix {} byte len {} != expected {}",
            path.display(),
            bytes.len(),
            expected_len * 4
        ));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--dry-check") {
        println!("airig-gguf-quant multi-threaded streaming encoder OK");
        return Ok(());
    }
    let wait_ready = args.iter().any(|a| a == "--wait-ready");
    let pos_args: Vec<&String> = args
        .iter()
        .skip(1)
        .filter(|a| !a.starts_with("--"))
        .collect();
    if pos_args.len() != 1 {
        return Err("usage: airig-gguf-quant <manifest.json> [--wait-ready]".into());
    }
    let manifest_bytes =
        std::fs::read(pos_args[0]).map_err(|e| format!("read {}: {e}", pos_args[0]))?;
    let manifest: Manifest =
        serde_json::from_slice(&manifest_bytes).map_err(|e| format!("parse manifest: {e}"))?;

    let mut meta = BTreeMap::new();
    for m in &manifest.meta {
        meta.insert(m.key.clone(), parse_meta_item(m)?);
    }

    let mut planned = Vec::with_capacity(manifest.tensors.len());
    let mut item_map: BTreeMap<String, &TensorItem> = BTreeMap::new();
    for t in &manifest.tensors {
        let qt = parse_quant(&t.quant)?;
        planned.push(PlannedWriteTensor::new(t.name.clone(), t.dims.clone(), qt));
        item_map.insert(t.name.clone(), t);
    }

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .clamp(1, 32);

    let out_dir = PathBuf::from(&manifest.out_dir);
    let shards = write_gguf_shards_streaming(
        &out_dir,
        &manifest.prefix,
        &meta,
        planned,
        manifest.max_shard_bytes,
        manifest.alignment,
        |pt, writer| {
            let item = item_map[&pt.name];
            let src_path = Path::new(&item.src_path);
            let ready_path = PathBuf::from(format!("{}.ready", item.src_path));
            let abort_path = out_dir.join(".producer_failed");
            if wait_ready {
                while !ready_path.exists() {
                    if abort_path.exists() {
                        panic!("producer signaled failure via {}", abort_path.display());
                    }
                    std::thread::sleep(std::time::Duration::from_millis(15));
                }
            }
            let file = File::open(src_path).unwrap_or_else(|e| {
                panic!("failed to open tensor source {}: {e}", src_path.display())
            });
            let mmap = unsafe { Mmap::map(&file).expect("mmap tensor source") };

            let cols = pt.dims[0] as usize;
            let total_elems: usize = pt.dims.iter().map(|&d| d as usize).product();
            let rows = total_elems / cols.max(1);
            let is_bf16 = item.src_dtype.eq_ignore_ascii_case("bf16");
            let elem_bytes = if is_bf16 { 2usize } else { 4usize };
            assert_eq!(
                mmap.len(),
                total_elems * elem_bytes,
                "tensor {} file size mismatch",
                pt.name
            );

            let imat = item
                .imatrix_path
                .as_deref()
                .map(|p| load_imatrix_f32(Path::new(p), cols).expect("load imatrix"));
            let imat_ref = imat.as_deref();
            let row_out_bytes = pt.quant.row_bytes(cols);
            let batch_rows = (n_threads * 16).max(64).min(rows.max(1));
            let mut out_buf = vec![0u8; batch_rows * row_out_bytes];

            let mut r0 = 0usize;
            let mut written_total = 0usize;
            while r0 < rows {
                let cnt = (rows - r0).min(batch_rows);
                let cur_out = &mut out_buf[..cnt * row_out_bytes];
                let chunk_rows = cnt.div_ceil(n_threads).max(1);

                std::thread::scope(|s| {
                    for (ti, out_slice) in cur_out.chunks_mut(chunk_rows * row_out_bytes).enumerate()
                    {
                        let row_start = r0 + ti * chunk_rows;
                        let row_cnt = out_slice.len() / row_out_bytes;
                        let mmap_ref = &mmap[..];
                        s.spawn(move || {
                            let mut f32_row = vec![0.0f32; cols];
                            for local_r in 0..row_cnt {
                                let gr = row_start + local_r;
                                let byte_off = gr * cols * elem_bytes;
                                if is_bf16 {
                                    let src_b = &mmap_ref[byte_off..byte_off + cols * 2];
                                    for (j, c2) in src_b.chunks_exact(2).enumerate() {
                                        f32_row[j] =
                                            bf16::from_bits(u16::from_le_bytes([c2[0], c2[1]]))
                                                .to_f32();
                                    }
                                } else {
                                    let src_b = &mmap_ref[byte_off..byte_off + cols * 4];
                                    for (j, c4) in src_b.chunks_exact(4).enumerate() {
                                        f32_row[j] =
                                            f32::from_le_bytes([c4[0], c4[1], c4[2], c4[3]]);
                                    }
                                }
                                let dst =
                                    &mut out_slice[local_r * row_out_bytes..(local_r + 1) * row_out_bytes];
                                quantize_row_with_imatrix(pt.quant, &f32_row, imat_ref, dst)
                                    .expect("quantize_row_with_imatrix");
                            }
                        });
                    }
                });

                writer.write_all(cur_out).expect("write gguf chunk");
                written_total += cur_out.len();
                r0 += cnt;
            }

            drop(mmap);
            drop(file);
            if manifest.unlink_after_write {
                let _ = std::fs::remove_file(src_path);
                let _ = std::fs::remove_file(&ready_path);
            }
            Ok(written_total)
        },
    )
    .map_err(|e| format!("write_gguf_shards_streaming: {e}"))?;

    println!(
        "[PASS] airig-gguf-quant wrote {} shard(s): {:?}",
        shards.len(),
        shards
    );
    Ok(())
}
