use airig_cpu::PinnedPool;
use airig_gguf::quant::{dequantize_row, quantize_row_iq2_s, quantize_row_q2_0};
use airig_gguf::{GgufModelSet, Glm5NextHyperParams, MetaValue, QuantType, resolve_data_home};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_VERSION: u32 = 3;
const COPY_CHUNK_BYTES: usize = 8 * 1024 * 1024;
const ADVISE_THRESHOLD_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct RepackConfig {
    pub in_dir: PathBuf,
    pub out_dir: PathBuf,
    pub max_shard_gb: usize,
    pub keep_down_layers: Vec<usize>,
    pub overwrite: bool,
}

impl RepackConfig {
    pub fn default_with_dirs(in_dir: PathBuf, out_dir: PathBuf) -> Self {
        Self {
            in_dir,
            out_dir,
            max_shard_gb: 45,
            keep_down_layers: vec![3, 4, 5, 6, 7, 40, 41, 42, 43, 44],
            overwrite: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RepackAction {
    CopyRaw,
    ToIq2S,
    ToQ2_0,
}

struct PlannedTensor {
    name: String,
    dims: Vec<u64>,
    src_quant: QuantType,
    dst_quant: QuantType,
    src_bytes: usize,
    dst_bytes: usize,
    action: RepackAction,
    rel_offset: u64,
}

fn align_up_u64(val: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    (val + mask) & !mask
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(out.components().next_back(), Some(Component::Normal(_))) {
                    out.pop();
                } else if !out.has_root() {
                    out.push(comp);
                }
            }
            other => out.push(other),
        }
    }
    out
}

fn resolve_best_effort(path: &Path) -> Result<PathBuf, String> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| format!("getcwd: {e}"))?
            .join(path)
    };
    let lex = normalize_lexical(&abs);
    if let Ok(c) = fs::canonicalize(&lex) {
        return Ok(c);
    }
    let mut missing = Vec::new();
    let mut cur = lex.as_path();
    while !cur.exists() {
        let Some(name) = cur.file_name() else {
            return Ok(lex);
        };
        missing.push(name.to_os_string());
        let Some(parent) = cur.parent() else {
            return Ok(lex);
        };
        cur = parent;
    }
    let mut base = fs::canonicalize(cur).unwrap_or_else(|_| cur.to_path_buf());
    for seg in missing.into_iter().rev() {
        base.push(seg);
    }
    Ok(base)
}

fn collect_gguf_shards(dir: &Path) -> Vec<PathBuf> {
    let Ok(rd) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        })
        .filter(|p| {
            let name = p
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            !name.starts_with("mmproj") && !name.starts_with('.')
        })
        .collect();
    files.sort();
    files
}

fn discover_input_shards(in_dir: &Path) -> Result<Vec<PathBuf>, String> {
    if !in_dir.is_dir() {
        return Err(format!("input directory does not exist: {}", in_dir.display()));
    }
    let direct = collect_gguf_shards(in_dir);
    if !direct.is_empty() {
        return Ok(direct);
    }
    let rd = fs::read_dir(in_dir).map_err(|e| format!("read {}: {e}", in_dir.display()))?;
    let mut subdirs: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|s| !s.starts_with('.'))
        })
        .collect();
    subdirs.sort();
    for sub in subdirs {
        let found = collect_gguf_shards(&sub);
        if !found.is_empty() {
            return Ok(found);
        }
    }
    Err(format!("no .gguf shards found under {}", in_dir.display()))
}

fn validate_paths(cfg: &RepackConfig) -> Result<(), String> {
    let in_res = resolve_best_effort(&cfg.in_dir)?;
    let out_res = resolve_best_effort(&cfg.out_dir)?;
    let out_raw_str = cfg.out_dir.to_string_lossy();
    let out_res_str = out_res.to_string_lossy();

    if out_res == in_res || out_res.starts_with(&in_res) || in_res.starts_with(&out_res) {
        return Err(format!(
            "refusing overlapping input/output dirs: in={}, out={}",
            in_res.display(),
            out_res.display()
        ));
    }
    if out_raw_str.contains("IQ3_S_uncensored") || out_res_str.contains("IQ3_S_uncensored") {
        return Err("refusing to write into protected IQ3_S_uncensored directory".into());
    }
    if let Ok(mtp_res) = resolve_best_effort(&resolve_data_home().join("mtp"))
        && (out_res == mtp_res || out_res.starts_with(&mtp_res))
    {
        return Err(format!(
            "refusing to write into protected MTP directory: {}",
            mtp_res.display()
        ));
    }
    if cfg.out_dir.exists() && !cfg.overwrite {
        let existing = collect_gguf_shards(&cfg.out_dir);
        if !existing.is_empty() {
            return Err(format!(
                "output directory {} already contains {} .gguf file(s); pass --overwrite to replace",
                cfg.out_dir.display(),
                existing.len()
            ));
        }
    }
    Ok(())
}

fn parse_block_tensor(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let dot = rest.find('.')?;
    let il = rest[..dot].parse::<usize>().ok()?;
    Some((il, &rest[dot + 1..]))
}

fn decide_tensor_action(
    name: &str,
    src_quant: QuantType,
    hparams: &Glm5NextHyperParams,
    keep_down_layers: &BTreeSet<usize>,
) -> (QuantType, RepackAction) {
    let Some((il, suf)) = parse_block_tensor(name) else {
        return (src_quant, RepackAction::CopyRaw);
    };
    if il >= hparams.trunk_block_count {
        if matches!(
            suf,
            "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight"
        ) && src_quant != QuantType::Q2_0
        {
            return (QuantType::Q2_0, RepackAction::ToQ2_0);
        }
        return (src_quant, RepackAction::CopyRaw);
    }
    if il >= hparams.leading_dense_block_count
        && suf == "ffn_down_exps.weight"
        && !keep_down_layers.contains(&il)
        && !matches!(
            src_quant,
            QuantType::IQ2_S | QuantType::IQ2_XXS | QuantType::Q2_0
        )
    {
        return (QuantType::IQ2_S, RepackAction::ToIq2S);
    }
    (src_quant, RepackAction::CopyRaw)
}

fn meta_type_tag(val: &MetaValue) -> u32 {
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

fn write_gguf_str<W: Write>(w: &mut W, s: &str) -> Result<(), String> {
    let b = s.as_bytes();
    w.write_all(&(b.len() as u64).to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(b).map_err(|e| e.to_string())
}

fn write_meta_payload<W: Write>(w: &mut W, val: &MetaValue) -> Result<(), String> {
    match val {
        MetaValue::U8(v) => w.write_all(&[*v]).map_err(|e| e.to_string()),
        MetaValue::I8(v) => w.write_all(&[*v as u8]).map_err(|e| e.to_string()),
        MetaValue::U16(v) => w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string()),
        MetaValue::I16(v) => w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string()),
        MetaValue::U32(v) => w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string()),
        MetaValue::I32(v) => w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string()),
        MetaValue::F32(v) => w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string()),
        MetaValue::Bool(v) => w.write_all(&[u8::from(*v)]).map_err(|e| e.to_string()),
        MetaValue::Str(s) => write_gguf_str(w, s),
        MetaValue::U64(v) => w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string()),
        MetaValue::I64(v) => w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string()),
        MetaValue::F64(v) => w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string()),
        MetaValue::Array(items) => {
            let elem_tag = items.first().map(meta_type_tag).unwrap_or(8);
            for item in items {
                if meta_type_tag(item) != elem_tag {
                    return Err("GGUF array contains heterogeneous element types".into());
                }
            }
            w.write_all(&elem_tag.to_le_bytes())
                .map_err(|e| e.to_string())?;
            w.write_all(&(items.len() as u64).to_le_bytes())
                .map_err(|e| e.to_string())?;
            for item in items {
                write_meta_payload(w, item)?;
            }
            Ok(())
        }
    }
}

fn write_kv<W: Write>(w: &mut W, key: &str, val: &MetaValue) -> Result<(), String> {
    write_gguf_str(w, key)?;
    w.write_all(&meta_type_tag(val).to_le_bytes())
        .map_err(|e| e.to_string())?;
    write_meta_payload(w, val)
}

fn requantize_tensor_parallel(
    pool: &PinnedPool,
    src_bytes: &[u8],
    src_quant: QuantType,
    dst_quant: QuantType,
    cols: usize,
    rows: usize,
    action: RepackAction,
) -> Result<Vec<Vec<u8>>, String> {
    let block = dst_quant.block_size();
    if cols == 0 || cols % block != 0 {
        return Err(format!(
            "cannot re-quantize col dim {cols} to {:?} (requires multiple of {block})",
            dst_quant
        ));
    }
    let src_rb = src_quant.row_bytes(cols);
    let dst_rb = dst_quant.row_bytes(cols);
    if src_bytes.len() != rows * src_rb {
        return Err(format!(
            "tensor source byte mismatch: got {}, expected {}",
            src_bytes.len(),
            rows * src_rb
        ));
    }
    let n_chunks = (pool.num_workers() + 1).min(rows.max(1));
    let chunk_rows = rows.div_ceil(n_chunks);
    let results: Vec<Mutex<Option<Vec<u8>>>> = (0..n_chunks).map(|_| Mutex::new(None)).collect();

    pool.dispatch(n_chunks, |cidx| {
        let r0 = cidx * chunk_rows;
        let r1 = ((cidx + 1) * chunk_rows).min(rows);
        if r0 >= r1 {
            return;
        }
        let n_r = r1 - r0;
        let mut out_chunk = vec![0u8; n_r * dst_rb];
        let mut row_f32 = vec![0.0f32; cols];
        for (local_r, r) in (r0..r1).enumerate() {
            dequantize_row(
                src_quant,
                &src_bytes[r * src_rb..(r + 1) * src_rb],
                &mut row_f32,
            );
            let dst_slice = &mut out_chunk[local_r * dst_rb..(local_r + 1) * dst_rb];
            match action {
                RepackAction::ToQ2_0 => quantize_row_q2_0(&row_f32, dst_slice),
                RepackAction::ToIq2S => quantize_row_iq2_s(&row_f32, dst_slice),
                RepackAction::CopyRaw => unreachable!(),
            }
        }
        *results[cidx].lock().unwrap() = Some(out_chunk);
    });

    Ok(results
        .into_iter()
        .filter_map(|m| m.into_inner().unwrap())
        .collect())
}

fn write_padding<W: Write>(w: &mut W, bytes: usize) -> Result<(), String> {
    const ZEROS: [u8; 64] = [0u8; 64];
    let mut rem = bytes;
    while rem > 0 {
        let step = rem.min(ZEROS.len());
        w.write_all(&ZEROS[..step]).map_err(|e| e.to_string())?;
        rem -= step;
    }
    Ok(())
}

pub fn run_repack(cfg: &RepackConfig) -> Result<Vec<PathBuf>, String> {
    let t0 = Instant::now();
    validate_paths(cfg)?;
    let in_paths = discover_input_shards(&cfg.in_dir)?;
    let model = GgufModelSet::open(&in_paths).map_err(|e| format!("open input shards: {e}"))?;
    let hparams = Glm5NextHyperParams::from_gguf(&model)
        .map_err(|e| format!("parse glm5-next metadata: {e}"))?;

    let keep_set: BTreeSet<usize> = cfg.keep_down_layers.iter().copied().collect();
    let align: u64 = model
        .meta("general.alignment")
        .and_then(|v| v.as_u64())
        .filter(|&a| a.is_power_of_two())
        .unwrap_or(32);

    // Collect merged non-split metadata while preserving shard 0 precedence.
    let mut merged_meta: BTreeMap<String, MetaValue> = BTreeMap::new();
    for shard in &model.shards {
        for (k, v) in &shard.metadata {
            if k == "split.no" || k == "split.count" || k.starts_with("split.tensors.") {
                continue;
            }
            merged_meta.entry(k.clone()).or_insert_with(|| v.clone());
        }
    }

    // Enumerate tensors in physical input shard order and plan repacking.
    let mut planned = Vec::with_capacity(model.total_tensors());
    let mut raw_in_bytes: u64 = 0;
    let mut repacked_out_bytes: u64 = 0;
    let mut count_iq2s = 0usize;
    let mut count_q2_0 = 0usize;

    for shard in &model.shards {
        for desc in &shard.tensors {
            let (dst_quant, action) =
                decide_tensor_action(&desc.name, desc.quant, &hparams, &keep_set);
            let dst_bytes = dst_quant.tensor_bytes(&desc.dims);
            match action {
                RepackAction::ToIq2S => {
                    if desc.dims.first().copied().unwrap_or(0) % 256 != 0 {
                        return Err(format!(
                            "tensor {} ne0={} not divisible by 256 for IQ2_S",
                            desc.name,
                            desc.dims.first().copied().unwrap_or(0)
                        ));
                    }
                    count_iq2s += 1;
                }
                RepackAction::ToQ2_0 => {
                    if desc.dims.first().copied().unwrap_or(0) % 64 != 0 {
                        return Err(format!(
                            "tensor {} ne0={} not divisible by 64 for Q2_0",
                            desc.name,
                            desc.dims.first().copied().unwrap_or(0)
                        ));
                    }
                    count_q2_0 += 1;
                }
                RepackAction::CopyRaw => {}
            }
            raw_in_bytes += desc.byte_len as u64;
            repacked_out_bytes += dst_bytes as u64;
            planned.push(PlannedTensor {
                name: desc.name.clone(),
                dims: desc.dims.clone(),
                src_quant: desc.quant,
                dst_quant,
                src_bytes: desc.byte_len,
                dst_bytes,
                action,
                rel_offset: 0,
            });
        }
    }

    let total_tensors = planned.len();
    let max_payload = (cfg.max_shard_gb.max(1) as u64) * 1024 * 1024 * 1024;
    let mut shard_plans: Vec<Vec<PlannedTensor>> = vec![Vec::new()];
    let mut cur_bytes = 0u64;
    for mut pt in planned {
        let aligned_len = align_up_u64(pt.dst_bytes as u64, align);
        if !shard_plans.last().unwrap().is_empty() && cur_bytes + aligned_len > max_payload {
            shard_plans.push(Vec::new());
            cur_bytes = 0;
        }
        pt.rel_offset = cur_bytes;
        cur_bytes += aligned_len;
        shard_plans.last_mut().unwrap().push(pt);
    }

    let n_out_shards = shard_plans.len();
    fs::create_dir_all(&cfg.out_dir)
        .map_err(|e| format!("create output dir {}: {e}", cfg.out_dir.display()))?;
    if cfg.overwrite {
        for old in collect_gguf_shards(&cfg.out_dir) {
            let _ = fs::remove_file(old);
        }
    }

    println!(
        "repack-glm5: {} input shard(s) ({total_tensors} tensors, {:.2} GiB payload) -> {n_out_shards} shard(s) ({:.2} GiB payload) | down->IQ2_S={count_iq2s}, mtp->Q2_0={count_q2_0}",
        in_paths.len(),
        raw_in_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        repacked_out_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    let pool = PinnedPool::default_ryzen7700();
    let mut out_paths = Vec::with_capacity(n_out_shards);

    for (sidx, tensors) in shard_plans.iter().enumerate() {
        let file_name = format!(
            "GLM-5.3-Flash-repacked-{:05}-of-{:05}.gguf",
            sidx + 1,
            n_out_shards
        );
        let out_path = cfg.out_dir.join(file_name);
        let file = File::create(&out_path)
            .map_err(|e| format!("create {}: {e}", out_path.display()))?;
        let mut w = BufWriter::with_capacity(COPY_CHUNK_BYTES, file);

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
        kv_entries.push(("split.no".to_owned(), MetaValue::U16(sidx as u16)));
        kv_entries.push(("split.count".to_owned(), MetaValue::U16(n_out_shards as u16)));
        kv_entries.push((
            "split.tensors.count".to_owned(),
            MetaValue::I32(total_tensors as i32),
        ));

        // Write GGUF v3 header + KV pairs + tensor table into an exact byte-counted buffer so data_offset alignment is guaranteed.
        let mut hdr = Vec::with_capacity(4096);
        hdr.extend_from_slice(GGUF_MAGIC);
        hdr.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&(kv_entries.len() as u64).to_le_bytes());
        for (k, v) in &kv_entries {
            write_kv(&mut hdr, k, v)?;
        }
        for pt in tensors {
            write_gguf_str(&mut hdr, &pt.name)?;
            hdr.extend_from_slice(&(pt.dims.len() as u32).to_le_bytes());
            for &d in &pt.dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&(pt.dst_quant as u32).to_le_bytes());
            hdr.extend_from_slice(&pt.rel_offset.to_le_bytes());
        }
        let aligned_hdr = align_up_u64(hdr.len() as u64, align) as usize;
        hdr.resize(aligned_hdr, 0);
        w.write_all(&hdr).map_err(|e| e.to_string())?;

        for pt in tensors {
            let tref = model.req_tensor(&pt.name).map_err(|e| e.to_string())?;
            let src_bytes = tref.as_bytes();
            let cols = pt.dims.first().copied().unwrap_or(0) as usize;
            let rows = pt.src_bytes / pt.src_quant.row_bytes(cols).max(1);
            let mut written = 0usize;
            match pt.action {
                RepackAction::CopyRaw => {
                    for chunk in src_bytes.chunks(COPY_CHUNK_BYTES) {
                        w.write_all(chunk).map_err(|e| e.to_string())?;
                    }
                    written = src_bytes.len();
                }
                RepackAction::ToQ2_0 | RepackAction::ToIq2S => {
                    let chunks = requantize_tensor_parallel(
                        &pool,
                        src_bytes,
                        pt.src_quant,
                        pt.dst_quant,
                        cols,
                        rows,
                        pt.action,
                    )?;
                    for ch in chunks {
                        written += ch.len();
                        w.write_all(&ch).map_err(|e| e.to_string())?;
                    }
                }
            }
            debug_assert_eq!(written, pt.dst_bytes);
            let padded = align_up_u64(written as u64, align) as usize;
            write_padding(&mut w, padded - written)?;
            if pt.src_bytes >= ADVISE_THRESHOLD_BYTES {
                tref.advise_dontneed();
            }
        }
        w.flush().map_err(|e| e.to_string())?;
        drop(w);
        println!(
            "  wrote {} ({} tensors, {:.2} GiB)",
            out_path.file_name().unwrap().to_string_lossy(),
            tensors.len(),
            fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0) as f64
                / (1024.0 * 1024.0 * 1024.0)
        );
        out_paths.push(out_path);
    }

    drop(model);
    let verify = GgufModelSet::open(&out_paths)
        .map_err(|e| format!("re-open repacked output shards failed: {e}"))?;
    let _ = Glm5NextHyperParams::from_gguf(&verify)
        .map_err(|e| format!("verify glm5-next hparams on output shards failed: {e}"))?;
    if verify.total_tensors() != total_tensors {
        return Err(format!(
            "tensor count mismatch after repack: expected {total_tensors}, got {}",
            verify.total_tensors()
        ));
    }
    for s in &verify.shards {
        s.advise_dontneed_all();
    }
    println!(
        "repack-glm5 verified {} tensors across {n_out_shards} shard(s) in {:.1}s",
        verify.total_tensors(),
        t0.elapsed().as_secs_f64()
    );
    Ok(out_paths)
}

pub fn run_cli(args: &[String]) -> Result<(), String> {
    let mut in_dir: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut max_shard_gb: usize = 45;
    let mut keep_down_layers: Vec<usize> = vec![3, 4, 5, 6, 7, 40, 41, 42, 43, 44];
    let mut overwrite = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--in-dir" if i + 1 < args.len() => {
                in_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--out-dir" if i + 1 < args.len() => {
                out_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--max-shard-gb" if i + 1 < args.len() => {
                max_shard_gb = args[i + 1]
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --max-shard-gb: {e}"))?;
                i += 2;
            }
            "--keep-down-layers" if i + 1 < args.len() => {
                keep_down_layers = args[i + 1]
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse::<usize>().map_err(|e| format!("invalid layer id {s}: {e}")))
                    .collect::<Result<Vec<usize>, String>>()?;
                i += 2;
            }
            "--overwrite" => {
                overwrite = true;
                i += 1;
            }
            other => {
                return Err(format!("unknown repack-glm5 argument: {other}"));
            }
        }
    }

    let mut cfg = RepackConfig::default_with_dirs(
        in_dir.ok_or_else(|| "--in-dir is required".to_owned())?,
        out_dir.ok_or_else(|| "--out-dir is required".to_owned())?,
    );
    cfg.max_shard_gb = max_shard_gb;
    cfg.keep_down_layers = keep_down_layers;
    cfg.overwrite = overwrite;
    run_repack(&cfg)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_test_gguf(
        path: &Path,
        meta: &[(String, MetaValue)],
        tensors: &[(&str, Vec<u64>, QuantType, Vec<u8>)],
    ) {
        let file = File::create(path).unwrap();
        let mut w = BufWriter::new(file);
        let mut hdr = Vec::new();
        hdr.extend_from_slice(GGUF_MAGIC);
        hdr.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&(meta.len() as u64).to_le_bytes());
        for (k, v) in meta {
            write_kv(&mut hdr, k, v).unwrap();
        }
        let mut rel = 0u64;
        for (name, dims, qt, data) in tensors {
            write_gguf_str(&mut hdr, name).unwrap();
            hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&(*qt as u32).to_le_bytes());
            hdr.extend_from_slice(&rel.to_le_bytes());
            rel += align_up_u64(data.len() as u64, 32);
        }
        let aligned_hdr = align_up_u64(hdr.len() as u64, 32) as usize;
        hdr.resize(aligned_hdr, 0);
        w.write_all(&hdr).unwrap();
        for (_, _, _, data) in tensors {
            w.write_all(data).unwrap();
            let padded = align_up_u64(data.len() as u64, 32) as usize;
            write_padding(&mut w, padded - data.len()).unwrap();
        }
        w.flush().unwrap();
    }

    fn make_f32_tensor(rows: usize, cols: usize, seed: usize) -> (Vec<f32>, Vec<u8>) {
        let mut f32_all = vec![0.0f32; rows * cols];
        let mut bytes = Vec::with_capacity(rows * cols * 4);
        for r in 0..rows {
            for c in 0..cols {
                let v = (((r * 19 + c * 7 + seed) % 31) as f32 - 15.0) * 0.05;
                f32_all[r * cols + c] = v;
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        (f32_all, bytes)
    }

    fn cos_sim(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-12)
    }

    #[test]
    fn test_repack_glm5_multishard_roundtrip() {
        let base = std::env::temp_dir().join(format!("airig_repack_test_{}", std::process::id()));
        let in_dir = base.join("in");
        let out_dir = base.join("out");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&in_dir).unwrap();

        let cols = 256usize;
        let rows_exp = 2usize;
        let n_exp = 4usize;

        // 0-tensor metadata shard 1 (matches Unsloth/Huihui shard layout)
        let meta0 = vec![
            ("general.architecture".to_owned(), MetaValue::Str("glm5-next".into())),
            ("glm5-next.block_count".to_owned(), MetaValue::U32(6)),
            ("glm5-next.nextn_predict_layers".to_owned(), MetaValue::U32(1)),
            ("glm5-next.leading_dense_block_count".to_owned(), MetaValue::U32(3)),
            ("glm5-next.context_length".to_owned(), MetaValue::U32(8192)),
            ("glm5-next.embedding_length".to_owned(), MetaValue::U32(cols as u32)),
            ("glm5-next.vocab_size".to_owned(), MetaValue::U32(32)),
            ("glm5-next.attention.head_count".to_owned(), MetaValue::U32(4)),
            (
                "glm5-next.attention.head_count_kv".to_owned(),
                MetaValue::Array(vec![
                    MetaValue::I32(0),
                    MetaValue::I32(0),
                    MetaValue::I32(0),
                    MetaValue::I32(1),
                    MetaValue::I32(0),
                    MetaValue::I32(1),
                ]),
            ),
            ("glm5-next.attention.q_lora_rank".to_owned(), MetaValue::U32(128)),
            ("glm5-next.attention.kv_lora_rank".to_owned(), MetaValue::U32(64)),
            ("glm5-next.expert_count".to_owned(), MetaValue::U32(n_exp as u32)),
            ("glm5-next.expert_used_count".to_owned(), MetaValue::U32(2)),
            (
                "glm5-next.swiglu_clamp_exp".to_owned(),
                MetaValue::Array(vec![MetaValue::F32(10.0); 6]),
            ),
            ("split.no".to_owned(), MetaValue::U16(0)),
            ("split.count".to_owned(), MetaValue::U16(2)),
            ("split.tensors.count".to_owned(), MetaValue::I32(6)),
        ];
        write_test_gguf(&in_dir.join("00001-of-00002.gguf"), &meta0, &[]);

        // Shard 2 carries tensors: dense blk.1, kept blk.3 down, cold blk.4 down, blk.4 gate_exps, blk.5 MTP down+gate
        let (_dense_f, dense_b) = make_f32_tensor(2, cols, 1);
        let (_keep3_f, keep3_b) = make_f32_tensor(rows_exp * n_exp, cols, 2);
        let (cold4_f, cold4_b) = make_f32_tensor(rows_exp * n_exp, cols, 3);
        let (_gate4_f, gate4_b) = make_f32_tensor(rows_exp * n_exp, cols, 4);
        let (mtp_d_f, mtp_d_b) = make_f32_tensor(rows_exp * n_exp, cols, 5);
        let (mtp_g_f, mtp_g_b) = make_f32_tensor(rows_exp * n_exp, cols, 6);

        let meta1 = vec![
            ("split.no".to_owned(), MetaValue::U16(1)),
            ("split.count".to_owned(), MetaValue::U16(2)),
            ("split.tensors.count".to_owned(), MetaValue::I32(6)),
        ];
        let dims3 = vec![cols as u64, rows_exp as u64, n_exp as u64];
        write_test_gguf(
            &in_dir.join("00002-of-00002.gguf"),
            &meta1,
            &[
                ("blk.1.ffn_down.weight", vec![cols as u64, 2], QuantType::F32, dense_b.clone()),
                ("blk.3.ffn_down_exps.weight", dims3.clone(), QuantType::F32, keep3_b.clone()),
                ("blk.4.ffn_down_exps.weight", dims3.clone(), QuantType::F32, cold4_b),
                ("blk.4.ffn_gate_exps.weight", dims3.clone(), QuantType::F32, gate4_b.clone()),
                ("blk.5.ffn_down_exps.weight", dims3.clone(), QuantType::F32, mtp_d_b),
                ("blk.5.ffn_gate_exps.weight", dims3, QuantType::F32, mtp_g_b),
            ],
        );

        let cfg = RepackConfig {
            in_dir: in_dir.clone(),
            out_dir: out_dir.clone(),
            max_shard_gb: 1,
            keep_down_layers: vec![3],
            overwrite: false,
        };
        let out_shards = run_repack(&cfg).expect("repack_glm5");
        assert_eq!(out_shards.len(), 1);

        // Safety guard must block writing without --overwrite or overlapping input
        assert!(run_repack(&cfg).is_err());
        assert!(run_repack(&RepackConfig::default_with_dirs(in_dir.clone(), in_dir.clone())).is_err());

        let reopened = GgufModelSet::open(&out_shards).expect("open repacked shards");
        let hp = Glm5NextHyperParams::from_gguf(&reopened).expect("parse repacked hparams");
        assert_eq!(hp.trunk_block_count, 5);
        assert_eq!(hp.swiglu_clamp_exp.len(), 6);

        // Unchanged raw-copied tensors must stay byte-identical and F32
        let r_dense = reopened.req_tensor("blk.1.ffn_down.weight").unwrap();
        assert_eq!(r_dense.desc.quant, QuantType::F32);
        assert_eq!(r_dense.as_bytes(), dense_b.as_slice());

        let r_keep3 = reopened.req_tensor("blk.3.ffn_down_exps.weight").unwrap();
        assert_eq!(r_keep3.desc.quant, QuantType::F32);
        assert_eq!(r_keep3.as_bytes(), keep3_b.as_slice());

        let r_gate4 = reopened.req_tensor("blk.4.ffn_gate_exps.weight").unwrap();
        assert_eq!(r_gate4.desc.quant, QuantType::F32);
        assert_eq!(r_gate4.as_bytes(), gate4_b.as_slice());

        // Cold blk.4 down -> IQ2_S with high cosine similarity
        let r_cold4 = reopened.req_tensor("blk.4.ffn_down_exps.weight").unwrap();
        assert_eq!(r_cold4.desc.quant, QuantType::IQ2_S);
        let cos_cold4 = cos_sim(&cold4_f, &r_cold4.dequantize_all_f32());
        println!("  blk.4.ffn_down_exps -> IQ2_S cos={cos_cold4:.4}");
        assert!(cos_cold4 > 0.94);

        // MTP blk.5 -> Q2_0
        let r_mtp_d = reopened.req_tensor("blk.5.ffn_down_exps.weight").unwrap();
        let r_mtp_g = reopened.req_tensor("blk.5.ffn_gate_exps.weight").unwrap();
        assert_eq!(r_mtp_d.desc.quant, QuantType::Q2_0);
        assert_eq!(r_mtp_g.desc.quant, QuantType::Q2_0);
        let cos_md = cos_sim(&mtp_d_f, &r_mtp_d.dequantize_all_f32());
        let cos_mg = cos_sim(&mtp_g_f, &r_mtp_g.dequantize_all_f32());
        println!("  blk.5 MTP -> Q2_0 cos_down={cos_md:.4}, cos_gate={cos_mg:.4}");
        assert!(cos_md > 0.90 && cos_mg > 0.90);

        let _ = fs::remove_dir_all(&base);
    }
}
