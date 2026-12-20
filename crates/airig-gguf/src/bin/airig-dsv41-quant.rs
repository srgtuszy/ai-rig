use airig_gguf::quant::{dequantize_row, quantize_row_with_imatrix};
use airig_gguf::writer::align_up_u64;
use airig_gguf::{
    BpeTokenizer, DeepSeekV41HyperParams, GgufError, GgufFile, GgufModelSet, MetaValue,
    PlannedWriteTensor, QuantType, collect_merged_metadata, write_gguf_shards_streaming,
    write_gguf_single_shard_streaming,
};
use rayon_compat::scope_par;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

mod rayon_compat {
    pub fn scope_par<F>(n_items: usize, n_threads: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        let nt = n_threads.max(1).min(n_items.max(1));
        if nt <= 1 {
            f(0, n_items);
            return;
        }
        let chunk = n_items.div_ceil(nt);
        std::thread::scope(|s| {
            for t in 0..nt {
                let start = t * chunk;
                let end = (start + chunk).min(n_items);
                if start < end {
                    let f_ref = &f;
                    s.spawn(move || f_ref(start, end));
                }
            }
        });
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ArexEntry {
    layer: u16,
    expert: u16,
}

fn write_arex_v1(
    path: &Path,
    n_layers: usize,
    n_experts: usize,
    entries: &[ArexEntry],
) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("create dir {}: {e}", parent.display()))?;
    }
    let mut buf = Vec::with_capacity(16 + entries.len() * 4);
    buf.extend_from_slice(b"AREX");
    buf.extend_from_slice(&1u32.to_le_bytes());
    buf.extend_from_slice(&(n_layers as u32).to_le_bytes());
    buf.extend_from_slice(&(n_experts as u32).to_le_bytes());
    for e in entries {
        buf.extend_from_slice(&e.layer.to_le_bytes());
        buf.extend_from_slice(&e.expert.to_le_bytes());
    }
    fs::write(path, &buf).map_err(|e| format!("write {}: {e}", path.display()))
}

fn load_arex_table(path: &Path) -> Result<(usize, usize, Vec<ArexEntry>), String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.len() < 16 || &bytes[0..4] != b"AREX" {
        return Err(format!("invalid AREX header in {}", path.display()));
    }
    let ver = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    let n_layers = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let field3 = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    if ver != 1 && ver != 2 {
        return Err(format!("unsupported AREX version {ver}"));
    }
    let mut entries = Vec::with_capacity((bytes.len() - 16) / 4);
    for ch in bytes[16..].chunks_exact(4) {
        entries.push(ArexEntry {
            layer: u16::from_le_bytes([ch[0], ch[1]]),
            expert: u16::from_le_bytes([ch[2], ch[3]]),
        });
    }
    Ok((n_layers, field3, entries))
}

fn discover_input_shards(spec: &str) -> Result<Vec<PathBuf>, String> {
    let p = Path::new(spec);
    if p.is_dir() {
        let rd = fs::read_dir(p).map_err(|e| format!("read_dir {}: {e}", p.display()))?;
        let mut files: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|f| {
                f.is_file()
                    && f.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                    && ! {
                        let nm = f
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("")
                            .to_ascii_lowercase();
                        nm.starts_with("mmproj") || nm.contains("engram")
                    }
            })
            .collect();
        files.sort();
        if files.is_empty() {
            return Err(format!("no .gguf shards found in {}", p.display()));
        }
        return Ok(files);
    }
    let paths: Vec<PathBuf> = spec
        .split(':')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .collect();
    if paths.is_empty() {
        return Err("empty --shards specification".into());
    }
    Ok(paths)
}

fn validate_safe_output_dir(in_shards: &[PathBuf], out_dir: &Path) -> Result<(), String> {
    if out_dir.exists() {
        let out_canon = fs::canonicalize(out_dir)
            .map_err(|e| format!("canonicalize {}: {e}", out_dir.display()))?;
        for s in in_shards {
            if let Some(parent) = s.parent()
                && let Ok(p_canon) = fs::canonicalize(parent)
                && p_canon == out_canon
            {
                return Err(format!(
                    "refusing to write into read-only source directory {}",
                    out_dir.display()
                ));
            }
        }
    }
    Ok(())
}

fn f32_from_tensor_bytes(tref: &airig_gguf::TensorRef<'_>) -> Vec<f32> {
    if tref.desc.quant == QuantType::F32 {
        let b = tref.as_bytes();
        return b
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
    }
    tref.dequantize_all_f32()
}

fn extract_imatrix_vector(imat: &GgufFile, tensor_name: &str) -> Option<(Vec<f32>, Vec<f32>)> {
    let sum2_name = format!("{tensor_name}.in_sum2");
    let cnt_name = format!("{tensor_name}.counts");
    let sum2_t = imat.tensors.iter().find(|t| t.name == sum2_name)?;
    let cnt_t = imat.tensors.iter().find(|t| t.name == cnt_name)?;
    let s2_bytes = imat.tensor_bytes(sum2_t);
    let cnt_bytes = imat.tensor_bytes(cnt_t);
    let sum2: Vec<f32> = s2_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let cnt: Vec<f32> = cnt_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    Some((sum2, cnt))
}

fn calibrate_ranks_dsv41(
    model: &GgufModelSet,
    hp: &DeepSeekV41HyperParams,
    imatrix_opt: Option<&GgufFile>,
) -> Result<(Vec<ArexEntry>, Vec<f64>), String> {
    let n_layers = hp.n_layer;
    let n_exp = hp.n_expert;
    let mut scores = vec![0.0f64; n_layers * n_exp];

    if let Some(imat) = imatrix_opt {
        for l in 0..n_layers {
            let dn_name = format!("blk.{l}.ffn_down_exps.weight");
            let bias_opt = model
                .tensor(&format!("blk.{l}.exp_probs_b.bias"))
                .map(|t| f32_from_tensor_bytes(&t));
            if let Some((sum2, counts)) = extract_imatrix_vector(imat, &dn_name) {
                let n_ff = sum2.len() / n_exp.max(1);
                let total_hits: f64 = counts.iter().map(|&c| c.max(0.0) as f64).sum::<f64>().max(1.0);
                for e in 0..n_exp {
                    let hits = counts.get(e).copied().unwrap_or(0.0).max(0.0) as f64;
                    let energy: f64 = if n_ff > 0 && (e + 1) * n_ff <= sum2.len() {
                        sum2[e * n_ff..(e + 1) * n_ff]
                            .iter()
                            .map(|&v| v.max(0.0) as f64)
                            .sum::<f64>()
                            / (n_ff as f64)
                    } else {
                        0.0
                    };
                    let b_bonus = bias_opt
                        .as_ref()
                        .and_then(|b| b.get(e).copied())
                        .unwrap_or(0.0) as f64;
                    // Primary score: empirical Unsloth activation share across 3.24M tokens +
                    // small intermediate activation energy tie-breaker + router bias tie-breaker.
                    let hit_share = hits / total_hits;
                    scores[l * n_exp + e] =
                        hit_share + 1e-4 * (1.0 + energy).ln() + 1e-6 * b_bonus.max(-1.0);
                }
            }
        }
    } else {
        // Zero-VRAM CPU router proxy when no imatrix file is provided.
        let tok = BpeTokenizer::from_gguf(model).map_err(|e| format!("tokenizer: {e}"))?;
        let emb_t = model
            .req_tensor("token_embd.weight")
            .map_err(|e| format!("{e}"))?;
        let cols = emb_t.desc.ne0();
        let corpus = [
            "fn main() { let mut v: Vec<i32> = (0..16).collect(); v.sort(); }",
            "async fn serve(req: Request) -> Response { match req.method() { _ => todo!() } }",
            "struct KVPage { ptr: usize, len: usize } impl Drop for KVPage { fn drop(&mut self) {} }",
            "Use git status and cargo test --release before creating a final diff.",
        ];
        let mut x_mean = vec![0.0f64; cols];
        let mut n_tok = 0usize;
        let mut row_f32 = vec![0.0f32; cols];
        for text in corpus {
            for id in tok.encode(text, false) {
                if (id as usize) < emb_t.desc.ne1() {
                    dequantize_row(emb_t.desc.quant, emb_t.row_slice(id as usize), &mut row_f32);
                    for j in 0..cols {
                        x_mean[j] += row_f32[j] as f64;
                    }
                    n_tok += 1;
                }
            }
        }
        let inv = 1.0 / (n_tok.max(1) as f64);
        let rms: f64 = (x_mean.iter().map(|v| (v * inv) * (v * inv)).sum::<f64>() / cols as f64
            + hp.rms_norm_eps as f64)
            .sqrt();
        let x_unit: Vec<f32> = x_mean.iter().map(|v| ((v * inv) / rms) as f32).collect();

        for l in 0..n_layers {
            let inp_t = model
                .req_tensor(&format!("blk.{l}.ffn_gate_inp.weight"))
                .map_err(|e| format!("{e}"))?;
            let inp = f32_from_tensor_bytes(&inp_t);
            let bias_t = model.tensor(&format!("blk.{l}.exp_probs_b.bias"));
            let bias = bias_t.map(|t| f32_from_tensor_bytes(&t));
            for e in 0..n_exp {
                let row = &inp[e * cols..(e + 1) * cols];
                let dot: f32 = row.iter().zip(x_unit.iter()).map(|(a, b)| a * b).sum();
                let sp = if dot > 20.0 {
                    dot.sqrt()
                } else {
                    (1.0 + dot.exp()).ln().sqrt()
                };
                let b = bias.as_ref().and_then(|v| v.get(e).copied()).unwrap_or(0.0);
                scores[l * n_exp + e] = (sp + b) as f64;
            }
        }
    }

    let mut ranked: Vec<(usize, f64)> = scores.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| {
        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
    });

    let entries: Vec<ArexEntry> = ranked
        .into_iter()
        .map(|(idx, _)| ArexEntry {
            layer: (idx / n_exp) as u16,
            expert: (idx % n_exp) as u16,
        })
        .collect();
    Ok((entries, scores))
}

fn per_layer_expert_order(
    n_layers: usize,
    n_experts: usize,
    entries: &[ArexEntry],
) -> Vec<Vec<usize>> {
    let mut per_layer = vec![Vec::with_capacity(n_experts); n_layers];
    let mut seen = vec![vec![false; n_experts]; n_layers];
    for e in entries {
        let l = e.layer as usize;
        let x = e.expert as usize;
        if l < n_layers && x < n_experts && !seen[l][x] {
            seen[l][x] = true;
            per_layer[l].push(x);
        }
    }
    for l in 0..n_layers {
        for x in 0..n_experts {
            if !seen[l][x] {
                per_layer[l].push(x);
            }
        }
    }
    per_layer
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QuantProfile {
    TargetGib,
    RigTiered,
    ArexLossless,
    ArexLosslessQ8Dense,
    Path1Hybrid,
    Path1Fast,
}

fn should_quant_bf16_dense_to_q8(t: &airig_gguf::TensorDesc) -> bool {
    t.quant == QuantType::BF16
        && t.dims.len() == 2
        && t.ne0().is_multiple_of(32)
        && t.byte_len >= (1 << 20)
        && !t.name.ends_with("ffn_gate_inp.weight")
}

fn plan_quant_overrides(
    model: &GgufModelSet,
    hp: &DeepSeekV41HyperParams,
    layer_orders: &[Vec<usize>],
    target_gib: Option<f64>,
    profile: QuantProfile,
) -> BTreeMap<String, QuantType> {
    let mut overrides = BTreeMap::new();
    match profile {
        QuantProfile::ArexLossless => {
            // 100.0% bit-exact lossless upstream preservation: zero re-quantization,
            // pure physical AREX permutation of routed experts + router rows/biases.
            return overrides;
        }
        QuantProfile::ArexLosslessQ8Dense => {
            // Keep 100.0% of native MXFP4 routed experts + F32 routers/mHC/norms untouched,
            // while single-pass quantizing upcast BF16 2D dense tensors (15.24 GiB in UD-Q8_K_XL)
            // back to 8-bit Q8_0 (0.99998 cosine, matching upstream FP8 and freeing ~6.6 GiB VRAM).
            for shard in &model.shards {
                for t in &shard.tensors {
                    if should_quant_bf16_dense_to_q8(t) {
                        overrides.insert(t.name.clone(), QuantType::Q8_0);
                    }
                }
            }
            return overrides;
        }
        QuantProfile::Path1Hybrid => {
            // Path 1 Hybrid (~235 GiB, 3.71 bpw experts + Q8_0 dense):
            // - Convert upcast BF16 2D dense tensors -> Q8_0 (saves ~6.6 GiB VRAM).
            // - Keep L00..01 gate/up and ALL 40 layers of ffn_down_exps untouched in native MXFP4
            //   (or single-pass quantize to IQ4_XS only if source is wide BF16/F16/Q8_0).
            // - Single-pass quantize L02..39 ffn_gate_exps + ffn_up_exps to IQ3_S (with imatrix).
            for shard in &model.shards {
                for t in &shard.tensors {
                    if should_quant_bf16_dense_to_q8(t) {
                        overrides.insert(t.name.clone(), QuantType::Q8_0);
                        continue;
                    }
                    let Some((l, suffix)) = parse_blk_layer_suffix(&t.name) else {
                        continue;
                    };
                    if l >= hp.n_layer || !t.ne0().is_multiple_of(256) {
                        continue;
                    }
                    let want = match suffix {
                        "ffn_gate_exps.weight" | "ffn_up_exps.weight" => {
                            if l >= 2 && t.quant.type_size() * 256 / t.quant.block_size() > 110 {
                                QuantType::IQ3_S
                            } else {
                                t.quant
                            }
                        }
                        "ffn_down_exps.weight" => {
                            if matches!(
                                t.quant,
                                QuantType::F32 | QuantType::F16 | QuantType::BF16 | QuantType::Q8_0
                            ) {
                                QuantType::IQ4_XS
                            } else {
                                t.quant
                            }
                        }
                        _ => t.quant,
                    };
                    if want != t.quant {
                        overrides.insert(t.name.clone(), want);
                    }
                }
            }
            return overrides;
        }
        QuantProfile::Path1Fast => {
            // Path 1 Fast (~202 GiB, 3.19 bpw experts + Q8_0 dense):
            // - Convert upcast BF16 2D dense tensors -> Q8_0 (saves ~6.6 GiB VRAM).
            // - Keep L00..01 gate/up at IQ3_S; L02..39 gate/up -> IQ3_XXS; all 40 ffn_down_exps -> IQ3_S.
            for shard in &model.shards {
                for t in &shard.tensors {
                    if should_quant_bf16_dense_to_q8(t) {
                        overrides.insert(t.name.clone(), QuantType::Q8_0);
                        continue;
                    }
                    let Some((l, suffix)) = parse_blk_layer_suffix(&t.name) else {
                        continue;
                    };
                    if l >= hp.n_layer || !t.ne0().is_multiple_of(256) {
                        continue;
                    }
                    let src_b256 = t.quant.type_size() * 256 / t.quant.block_size();
                    let want = match suffix {
                        "ffn_gate_exps.weight" | "ffn_up_exps.weight" => {
                            if l < 2 {
                                if src_b256 > 110 {
                                    QuantType::IQ3_S
                                } else {
                                    t.quant
                                }
                            } else if src_b256 > 98 {
                                QuantType::IQ3_XXS
                            } else {
                                t.quant
                            }
                        }
                        "ffn_down_exps.weight" => {
                            if src_b256 > 110 {
                                QuantType::IQ3_S
                            } else {
                                t.quant
                            }
                        }
                        _ => t.quant,
                    };
                    if want != t.quant {
                        overrides.insert(t.name.clone(), want);
                    }
                }
            }
            return overrides;
        }
        QuantProfile::RigTiered => {
            for shard in &model.shards {
                for t in &shard.tensors {
                    let Some((l, suffix)) = parse_blk_layer_suffix(&t.name) else {
                        continue;
                    };
                    if l >= hp.n_layer {
                        continue;
                    }
                    let want = match suffix {
                        "ffn_gate_exps.weight" | "ffn_up_exps.weight" => match l {
                            0..=1 | 2..=14 => t.quant,
                            15..=39 => QuantType::IQ2_XXS,
                            _ => t.quant,
                        },
                        "ffn_down_exps.weight" => match l {
                            0..=1 => QuantType::IQ3_S,
                            2..=4 | 14 => t.quant,
                            5..=13 | 25..=36 => QuantType::IQ2_XXS,
                            15..=24 | 37..=39 => QuantType::IQ2_S,
                            _ => t.quant,
                        },
                        "attn_output_a.weight"
                        | "attn_output_b.weight"
                        | "attn_q_b.weight"
                        | "ffn_gate_shexp.weight"
                        | "ffn_up_shexp.weight"
                        | "ffn_down_shexp.weight"
                            if t.quant == QuantType::Q8_0
                                && t.dims.len() == 2
                                && t.ne0().is_multiple_of(256) =>
                        {
                            QuantType::Q4_K
                        }
                        _ => t.quant,
                    };
                    if want != t.quant {
                        overrides.insert(t.name.clone(), want);
                    }
                }
            }
            return overrides;
        }
        QuantProfile::TargetGib => {}
    }

    let Some(tgt_gib) = target_gib else {
        return overrides;
    };
    let tgt_bytes = (tgt_gib * (1024.0 * 1024.0 * 1024.0)) as u64;

    // Start from source quant types across all tensors.
    let mut cur_bytes: u64 = 0;
    for shard in &model.shards {
        for t in &shard.tensors {
            cur_bytes += t.byte_len as u64;
        }
    }
    if cur_bytes <= tgt_bytes {
        return overrides;
    }

    // Score each layer's gate/up/down MoE tensors for graceful step-down compression:
    // keep earlier SWA/Engram layers + hottest layers untouched longest; compress upper MoE
    // gate/up tensors (IQ3_S -> IQ2_S -> IQ2_XXS -> Q2_0) before down projections.
    struct Cand {
        name: String,
        new_qt: QuantType,
        saved_bytes: u64,
        priority: i32,
    }
    let mut cands = Vec::new();
    let mut cur_qts: BTreeMap<String, QuantType> = BTreeMap::new();
    for shard in &model.shards {
        for t in &shard.tensors {
            cur_qts.insert(t.name.clone(), t.quant);
        }
    }

    for l in (0..hp.n_layer).rev() {
        let is_early_sensitive = l < 4 || hp.ple_layers.contains(&l);
        for suffix in ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"] {
            let name = format!("blk.{l}.{suffix}");
            let Some(tref) = model.tensor(&name) else {
                continue;
            };
            let src_qt = tref.desc.quant;
            let is_down = suffix.starts_with("ffn_down");
            let step_qt = match src_qt {
                QuantType::MXFP4 | QuantType::IQ4_NL | QuantType::IQ3_S if !is_down => {
                    Some(QuantType::IQ2_S)
                }
                QuantType::IQ3_XXS | QuantType::IQ2_S => Some(QuantType::IQ2_XXS),
                QuantType::IQ2_XS => Some(QuantType::Q2_0),
                QuantType::IQ2_XXS => Some(QuantType::Q2_0),
                _ => None,
            };
            let Some(new_qt) = step_qt else {
                continue;
            };
            let new_bytes = new_qt.tensor_bytes(&tref.desc.dims) as u64;
            let old_bytes = tref.desc.byte_len as u64;
            if new_bytes < old_bytes {
                let mut prio = (l as i32) * 10;
                if is_down {
                    prio -= 500;
                }
                if is_early_sensitive {
                    prio -= 1000;
                }
                // Slight bonus if layer has concentrated hot experts
                if !layer_orders[l].is_empty() {
                    prio += 1;
                }
                cands.push(Cand {
                    name,
                    new_qt,
                    saved_bytes: old_bytes - new_bytes,
                    priority: prio,
                });
            }
        }
    }
    cands.sort_by(|a, b| b.priority.cmp(&a.priority));

    for c in cands {
        if cur_bytes <= tgt_bytes {
            break;
        }
        cur_bytes = cur_bytes.saturating_sub(c.saved_bytes);
        overrides.insert(c.name, c.new_qt);
    }
    overrides
}

fn link_or_copy_unchanged_shard(src_path: &Path, out_path: &Path) -> Result<bool, GgufError> {
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| GgufError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    if out_path.exists() {
        fs::remove_file(out_path).map_err(|source| GgufError::Io {
            path: out_path.to_path_buf(),
            source,
        })?;
    }
    match fs::hard_link(src_path, out_path) {
        Ok(()) => Ok(true),
        Err(e) if e.raw_os_error() == Some(libc::EXDEV) => {
            fs::copy(src_path, out_path).map_err(|source| GgufError::Io {
                path: out_path.to_path_buf(),
                source,
            })?;
            Ok(false)
        }
        Err(source) => Err(GgufError::Io {
            path: out_path.to_path_buf(),
            source,
        }),
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_dsv41_customize_tensor(
    pt: &PlannedWriteTensor,
    w: &mut BufWriter<File>,
    model: &GgufModelSet,
    hp: &DeepSeekV41HyperParams,
    layer_orders: &[Vec<usize>],
    imat: Option<&GgufFile>,
    n_threads: usize,
    out_dir: &Path,
) -> Result<usize, GgufError> {
    let io_err = |e: std::io::Error| GgufError::Io {
        path: out_dir.to_path_buf(),
        source: e,
    };
    let tref = model.req_tensor(&pt.name)?;
    let cols = tref.desc.ne0();
    let dst_qt = pt.quant;
    let src_qt = tref.desc.quant;
    let parsed = parse_blk_layer_suffix(&pt.name);

    if let Some((l, suffix)) = parsed
        && l < hp.n_layer
    {
        let order = &layer_orders[l];
        // 1D expert biases [384]
        if matches!(suffix, "exp_probs_b.bias" | "exp_probs_b_vl.bias")
            && cols == hp.n_expert
            && src_qt == QuantType::F32
            && dst_qt == QuantType::F32
        {
            let src = f32_from_tensor_bytes(&tref);
            let mut perm = Vec::with_capacity(src.len() * 4);
            for &orig_e in order {
                perm.extend_from_slice(&src[orig_e].to_le_bytes());
            }
            w.write_all(&perm).map_err(io_err)?;
            return Ok(perm.len());
        }

        // 2D router weights [n_embd, 384]
        if suffix == "ffn_gate_inp.weight"
            && tref.desc.dims.get(1).copied().unwrap_or(0) as usize == hp.n_expert
            && src_qt == dst_qt
        {
            let rb = src_qt.row_bytes(cols);
            let raw = tref.as_bytes();
            let mut written = 0usize;
            for &orig_e in order {
                let s = orig_e * rb;
                w.write_all(&raw[s..s + rb]).map_err(io_err)?;
                written += rb;
            }
            return Ok(written);
        }

        // 3D routed experts [cols, rows_per_exp, 384]
        if matches!(
            suffix,
            "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight"
        ) && tref.desc.dims.get(2).copied().unwrap_or(0) as usize == hp.n_expert
        {
            let rows_per_exp = tref.desc.dims[1] as usize;
            let src_rb = src_qt.row_bytes(cols);
            let dst_rb = dst_qt.row_bytes(cols);
            let raw = tref.as_bytes();
            let mut written = 0usize;

            if src_qt == dst_qt {
                let exp_bytes = rows_per_exp * src_rb;
                for &orig_e in order {
                    let s = orig_e * exp_bytes;
                    w.write_all(&raw[s..s + exp_bytes]).map_err(io_err)?;
                    written += exp_bytes;
                }
                if tref.desc.byte_len >= (32 << 20) {
                    tref.advise_dontneed();
                }
                return Ok(written);
            } else {
                let tensor_imat = imat.and_then(|im| extract_imatrix_vector(im, &pt.name));
                let imat_scaled: Option<Vec<f32>> = tensor_imat.and_then(|(sum2, counts)| {
                    if sum2.len() == cols * hp.n_expert {
                        let mut v = vec![0.0f32; cols * hp.n_expert];
                        for e in 0..hp.n_expert {
                            let inv = 1.0f32 / counts.get(e).copied().unwrap_or(1.0).max(1.0);
                            let src_sl = &sum2[e * cols..(e + 1) * cols];
                            let dst_sl = &mut v[e * cols..(e + 1) * cols];
                            for j in 0..cols {
                                dst_sl[j] = (src_sl[j] * inv).max(1e-8);
                            }
                        }
                        Some(v)
                    } else {
                        None
                    }
                });
                eprintln!(
                    "  [L{l:02}] requant {} ({src_qt:?} -> {dst_qt:?})...",
                    pt.name
                );
                let src_exp_bytes = rows_per_exp * src_rb;
                let dst_exp_bytes = rows_per_exp * dst_rb;
                let im_addr = imat_scaled.as_ref().map_or(0usize, |v| v.as_ptr() as usize);
                let raw_ptr = raw.as_ptr() as usize;
                let mut dst_batch = vec![0u8; 16 * dst_exp_bytes];
                for batch in order.chunks(16) {
                    let b_len = batch.len();
                    let total_rows = b_len * rows_per_exp;
                    let batch_buf = &mut dst_batch[..b_len * dst_exp_bytes];
                    let dst_ptr = batch_buf.as_mut_ptr() as usize;
                    let batch_ptr = batch.as_ptr() as usize;
                    rayon_compat::scope_par(total_rows, n_threads, |r0, r1| {
                        let mut f32_row = vec![0.0f32; cols];
                        for gr in r0..r1 {
                            let bi = gr / rows_per_exp;
                            let r = gr % rows_per_exp;
                            let orig_e = unsafe { *(batch_ptr as *const usize).add(bi) };
                            let src_row = unsafe {
                                std::slice::from_raw_parts(
                                    (raw_ptr as *const u8)
                                        .add(orig_e * src_exp_bytes + r * src_rb),
                                    src_rb,
                                )
                            };
                            dequantize_row(src_qt, src_row, &mut f32_row);
                            let imat_ref = if im_addr != 0 {
                                Some(unsafe {
                                    std::slice::from_raw_parts(
                                        (im_addr as *const f32).add(orig_e * cols),
                                        cols,
                                    )
                                })
                            } else {
                                None
                            };
                            let out_slice = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (dst_ptr as *mut u8).add(bi * dst_exp_bytes + r * dst_rb),
                                    dst_rb,
                                )
                            };
                            quantize_row_with_imatrix(dst_qt, &f32_row, imat_ref, out_slice)
                                .expect("quantize expert row");
                        }
                    });
                    w.write_all(batch_buf).map_err(io_err)?;
                    written += batch_buf.len();
                }
                if tref.desc.byte_len >= (32 << 20) {
                    tref.advise_dontneed();
                }
                return Ok(written);
            }
        }
    }

    // Any unchanged tensor (including 1D norms/scales/etc.)
    if src_qt == dst_qt {
        let raw = tref.as_bytes();
        w.write_all(raw).map_err(io_err)?;
        let len = raw.len();
        if len >= (32 << 20) {
            tref.advise_dontneed();
        }
        return Ok(len);
    }

    // Re-quantized non-expert tensor fallback
    let rows = tref.desc.rows_total();
    let src_rb = src_qt.row_bytes(cols);
    let dst_rb = dst_qt.row_bytes(cols);
    let raw = tref.as_bytes();
    let imat_row = build_dense_imatrix_row(imat, &pt.name, cols);
    let imat_ref = imat_row.as_deref();
    let mut dst_buf = vec![0u8; rows * dst_rb];
    let dst_ptr = dst_buf.as_mut_ptr() as usize;
    scope_par(rows, n_threads, |r0, r1| {
        let mut f32_row = vec![0.0f32; cols];
        for r in r0..r1 {
            dequantize_row(src_qt, &raw[r * src_rb..(r + 1) * src_rb], &mut f32_row);
            let out_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    (dst_ptr as *mut u8).add(r * dst_rb),
                    dst_rb,
                )
            };
            quantize_row_with_imatrix(dst_qt, &f32_row, imat_ref, out_slice)
                .expect("quantize dense row");
        }
    });
    w.write_all(&dst_buf).map_err(io_err)?;
    if tref.desc.byte_len >= (32 << 20) {
        tref.advise_dontneed();
    }
    Ok(dst_buf.len())
}
fn parse_blk_layer_suffix(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let (num_str, suffix) = rest.split_once('.')?;
    let l = num_str.parse::<usize>().ok()?;
    Some((l, suffix))
}

fn build_dense_imatrix_row(imat: Option<&GgufFile>, tname: &str, cols: usize) -> Option<Vec<f32>> {
    let im = imat?;
    let (sum2, counts) = extract_imatrix_vector(im, tname)?;
    if sum2.len() != cols {
        return None;
    }
    let cnt = counts.first().copied().unwrap_or(1.0).max(1.0);
    let inv = 1.0 / cnt;
    Some(sum2.iter().map(|&v| (v * inv).max(1e-8)).collect())
}

#[allow(clippy::too_many_arguments)]
fn execute_customize(
    model: &GgufModelSet,
    hp: &DeepSeekV41HyperParams,
    ranks_path: &Path,
    imat: Option<&GgufFile>,
    target_gib: Option<f64>,
    profile: QuantProfile,
    exclude_engram: bool,
    out_dir: Option<&Path>,
    max_shard_gb: usize,
    dry_run: bool,
) -> Result<(), String> {
    let (n_l, _f3, entries) = load_arex_table(ranks_path)?;
    if n_l != hp.n_layer {
        return Err(format!(
            "AREX layer count {n_l} != model n_layer {}",
            hp.n_layer
        ));
    }
    let layer_orders = per_layer_expert_order(hp.n_layer, hp.n_expert, &entries);
    let quant_overrides = plan_quant_overrides(model, hp, &layer_orders, target_gib, profile);

    let mut total_src_bytes = 0u64;
    let mut total_dst_bytes = 0u64;
    let mut planned = Vec::new();
    let mut seen_names = std::collections::HashSet::new();

    for shard in &model.shards {
        for desc in &shard.tensors {
            if exclude_engram && desc.name == "per_layer_token_embd.weight" {
                continue;
            }
            if !seen_names.insert(desc.name.clone()) {
                continue;
            }
            let out_qt = quant_overrides.get(&desc.name).copied().unwrap_or(desc.quant);
            let src_b = desc.byte_len as u64;
            let dst_b = out_qt.tensor_bytes(&desc.dims) as u64;
            total_src_bytes += src_b;
            total_dst_bytes += dst_b;
            planned.push(PlannedWriteTensor::new(&desc.name, desc.dims.clone(), out_qt));
        }
    }

    let gib = 1024.0 * 1024.0 * 1024.0;
    println!(
        "DeepSeek-V4.1 Plan: {} tensors | source={:.2} GiB -> planned={:.2} GiB | requant_tensors={} | arex_sorted=true | dry_run={dry_run}",
        planned.len(),
        (total_src_bytes as f64) / gib,
        (total_dst_bytes as f64) / gib,
        quant_overrides.len(),
    );
    if !quant_overrides.is_empty() {
        for (k, qt) in &quant_overrides {
            let src_qt = model.req_tensor(k).unwrap().desc.quant;
            println!("  requant {k}: {src_qt:?} -> {qt:?}");
        }
    }
    if dry_run {
        return Ok(());
    }
    let out_dir = out_dir.ok_or_else(|| "missing --out-dir when not using --dry-run".to_string())?;
    let mut meta = collect_merged_metadata(model);
    meta.insert("deepseek41.arex_sorted".into(), MetaValue::Bool(true));

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .min(16);

    let max_shard_bytes = (max_shard_gb.max(1) as u64) * 1024 * 1024 * 1024;
    let total_input_tensors: usize = model.shards.iter().map(|s| s.tensors.len()).sum();
    let already_arex_sorted = matches!(
        model.meta("deepseek41.arex_sorted"),
        Some(MetaValue::Bool(true))
    );
    let is_identity_perm = layer_orders.iter().all(|ord| {
        ord.len() == hp.n_expert && ord.iter().enumerate().all(|(i, &x)| i == x)
    });
    let n_shards = model.shards.len();
    let valid_split_headers = if n_shards <= 1 {
        n_shards == 1
    } else {
        model.shards.iter().enumerate().all(|(sidx, sh)| {
            sh.metadata.get("split.no").and_then(|v| v.as_u32()) == Some(sidx as u32)
                && sh.metadata.get("split.count").and_then(|v| v.as_u32()) == Some(n_shards as u32)
                && sh
                    .metadata
                    .get("split.tensors.count")
                    .and_then(|v| v.as_i64())
                    == Some(planned.len() as i64)
        })
    };
    let all_shards_within_cap = model.shards.iter().all(|sh| {
        let dst_aligned: u64 = sh
            .tensors
            .iter()
            .map(|d| {
                let qt = quant_overrides.get(&d.name).copied().unwrap_or(d.quant);
                align_up_u64(qt.tensor_bytes(&d.dims) as u64, 32)
            })
            .sum();
        dst_aligned <= max_shard_bytes || sh.tensors.len() == 1
    });
    let has_unchanged_shard = model
        .shards
        .iter()
        .any(|sh| !sh.tensors.iter().any(|t| quant_overrides.contains_key(&t.name)));
    let preserve_input_shards = already_arex_sorted
        && is_identity_perm
        && planned.len() == total_input_tensors
        && valid_split_headers
        && all_shards_within_cap
        && has_unchanged_shard;

    let file_stem = "DeepSeek-V4.1-Flash-1214-AREX";
    let emit_paths = if preserve_input_shards {
        let mut paths = Vec::with_capacity(n_shards);
        for (sidx, shard) in model.shards.iter().enumerate() {
            let shard_has_overrides = shard
                .tensors
                .iter()
                .any(|t| quant_overrides.contains_key(&t.name));
            if !shard_has_overrides {
                let file_name = if n_shards == 1 {
                    format!("{file_stem}.gguf")
                } else {
                    format!("{file_stem}-{:05}-of-{:05}.gguf", sidx + 1, n_shards)
                };
                let out_path = out_dir.join(file_name);
                let hardlinked = link_or_copy_unchanged_shard(shard.path(), &out_path)
                    .map_err(|e| format!("link shard {}: {e}", sidx + 1))?;
                println!(
                    "  [Shard {:05}/{:05}] {} unchanged {} ({} tensors)",
                    sidx + 1,
                    n_shards,
                    if hardlinked { "hardlinked" } else { "copied" },
                    out_path.display(),
                    shard.tensors.len(),
                );
                paths.push(out_path);
            } else {
                let shard_planned: Vec<PlannedWriteTensor> = shard
                    .tensors
                    .iter()
                    .map(|desc| {
                        let out_qt = quant_overrides.get(&desc.name).copied().unwrap_or(desc.quant);
                        PlannedWriteTensor::new(&desc.name, desc.dims.clone(), out_qt)
                    })
                    .collect();
                let n_ov = shard
                    .tensors
                    .iter()
                    .filter(|t| quant_overrides.contains_key(&t.name))
                    .count();
                println!(
                    "  [Shard {:05}/{:05}] re-encoding {} ({} overridden / {} tensors)...",
                    sidx + 1,
                    n_shards,
                    file_stem,
                    n_ov,
                    shard.tensors.len(),
                );
                let out_path = write_gguf_single_shard_streaming(
                    out_dir,
                    file_stem,
                    &meta,
                    shard_planned,
                    sidx,
                    n_shards,
                    planned.len(),
                    32,
                    |pt, w| {
                        emit_dsv41_customize_tensor(
                            pt,
                            w,
                            model,
                            hp,
                            &layer_orders,
                            imat,
                            n_threads,
                            out_dir,
                        )
                    },
                )
                .map_err(|e| format!("write shard {}: {e}", sidx + 1))?;
                paths.push(out_path);
            }
        }
        paths
    } else {
        write_gguf_shards_streaming(
            out_dir,
            file_stem,
            &meta,
            planned,
            max_shard_bytes,
            32,
            |pt, w| {
                emit_dsv41_customize_tensor(
                    pt,
                    w,
                    model,
                    hp,
                    &layer_orders,
                    imat,
                    n_threads,
                    out_dir,
                )
            },
        )
        .map_err(|e| format!("write shards: {e}"))?
    };

    let mut inv_orders = vec![vec![0usize; hp.n_expert]; hp.n_layer];
    for (l, order) in layer_orders.iter().enumerate() {
        for (new_idx, &orig_e) in order.iter().enumerate() {
            if orig_e < hp.n_expert {
                inv_orders[l][orig_e] = new_idx;
            }
        }
    }
    let remapped_entries: Vec<ArexEntry> = entries
        .iter()
        .map(|e| ArexEntry {
            layer: e.layer,
            expert: inv_orders[e.layer as usize][e.expert as usize] as u16,
        })
        .collect();
    let out_ranks_path = out_dir.join("expert_rank.bin");
    write_arex_v1(&out_ranks_path, hp.n_layer, hp.n_expert, &remapped_entries)?;
    println!("Wrote post-permutation AREX ranks: {}", out_ranks_path.display());

    println!("Wrote {} shard(s):", emit_paths.len());
    for p in emit_paths {
        println!("  {}", p.display());
    }
    Ok(())
}

fn parse_dspark_moe_quant(spec: &str) -> Result<QuantType, String> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "mxfp4" => Ok(QuantType::MXFP4),
        "iq2_s" | "iq2s" => Ok(QuantType::IQ2_S),
        "iq2_xxs" | "iq2xxs" => Ok(QuantType::IQ2_XXS),
        "q2_0" | "q20" => Ok(QuantType::Q2_0),
        "iq3_xxs" | "iq3xxs" => Ok(QuantType::IQ3_XXS),
        "iq3_s" | "iq3s" => Ok(QuantType::IQ3_S),
        other => Err(format!(
            "unsupported --dspark-quant '{other}'; choose mxfp4, iq2_s, iq2_xxs, q2_0, iq3_xxs, or iq3_s"
        )),
    }
}

fn parse_dspark_blk_layer(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let (num, _) = rest.split_once('.')?;
    num.parse::<usize>().ok()
}

fn parse_dspark_keep_spec(spec: &str) -> Result<Vec<Vec<usize>>, String> {
    let mut layers = Vec::new();
    for (li, part) in spec.split(';').enumerate() {
        let mut ids = Vec::new();
        for tok in part.split(',') {
            let t = tok.trim();
            if t.is_empty() {
                continue;
            }
            let id = t
                .parse::<usize>()
                .map_err(|_| format!("invalid expert id '{t}' in layer {li} of --dspark-keep-spec"))?;
            ids.push(id);
        }
        if ids.is_empty() {
            return Err(format!("empty expert list in layer {li} of --dspark-keep-spec"));
        }
        layers.push(ids);
    }
    if layers.is_empty() {
        return Err("empty --dspark-keep-spec".to_string());
    }
    let k0 = layers[0].len();
    for (li, l) in layers.iter().enumerate() {
        if l.len() != k0 {
            return Err(format!(
                "uniform expert count required across DSpark layers: layer 0 has {k0}, layer {li} has {}",
                l.len()
            ));
        }
    }
    Ok(layers)
}

fn execute_dspark_compact(
    in_path: &Path,
    out_file: &Path,
    moe_qt: QuantType,
    keep_dense_q8: bool,
    keep_spec: Option<&[Vec<usize>]>,
    imat: Option<&GgufFile>,
    dry_run: bool,
) -> Result<(), String> {
    let in_canon = fs::canonicalize(in_path)
        .map_err(|e| format!("canonicalize {}: {e}", in_path.display()))?;
    let out_parent = out_file
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if !out_parent.exists() {
        fs::create_dir_all(out_parent)
            .map_err(|e| format!("create dir {}: {e}", out_parent.display()))?;
    }
    let out_parent_canon = fs::canonicalize(out_parent)
        .map_err(|e| format!("canonicalize {}: {e}", out_parent.display()))?;
    let out_name = out_file
        .file_name()
        .ok_or_else(|| format!("invalid --out-file {}", out_file.display()))?;
    if out_parent_canon.join(out_name) == in_canon {
        return Err(format!(
            "refusing to overwrite read-only source file {}",
            in_path.display()
        ));
    }
    if out_file.exists()
        && let Ok(out_canon) = fs::canonicalize(out_file)
        && out_canon == in_canon
    {
        return Err(format!(
            "refusing to overwrite read-only source file {}",
            in_path.display()
        ));
    }

    let model = GgufModelSet::open(&[in_path.to_path_buf()])
        .map_err(|e| format!("open DSpark {}: {e}", in_path.display()))?;
    let mut meta = collect_merged_metadata(&model);
    let preserve_dense = keep_dense_q8 || moe_qt == QuantType::MXFP4;
    if let Some(ks) = keep_spec {
        let keep_k = ks[0].len();
        meta.insert("dflash.expert_count".into(), MetaValue::U32(keep_k as u32));
        meta.insert(
            "general.size_label".into(),
            MetaValue::Str(format!("{keep_k}x742M-AREX-{moe_qt:?}")),
        );
    }

    let mut overrides: BTreeMap<String, QuantType> = BTreeMap::new();
    let mut planned = Vec::new();
    let mut src_bytes_total = 0u64;
    let mut dst_bytes_total = 0u64;

    for shard in &model.shards {
        for desc in &shard.tensors {
            let is_moe_exp = desc.name.ends_with(".ffn_gate_exps.weight")
                || desc.name.ends_with(".ffn_up_exps.weight")
                || desc.name.ends_with(".ffn_down_exps.weight");
            let is_router_w = desc.name.ends_with(".ffn_gate_inp.weight");
            let is_router_b = desc.name.ends_with(".exp_probs_b.bias");

            let mut out_dims = desc.dims.clone();
            if let Some(ks) = keep_spec
                && let Some(dl) = parse_dspark_blk_layer(&desc.name)
            {
                let layer_ids = ks.get(dl).ok_or_else(|| {
                    format!("--dspark-keep-spec missing layer {dl} for {}", desc.name)
                })?;
                let keep_k = layer_ids.len() as u64;
                if is_moe_exp && out_dims.len() == 3 {
                    let orig_e = out_dims[2] as usize;
                    if let Some(&bad) = layer_ids.iter().find(|&&e| e >= orig_e) {
                        return Err(format!(
                            "expert id {bad} out of bounds {orig_e} on {}",
                            desc.name
                        ));
                    }
                    out_dims[2] = keep_k;
                } else if is_router_w && out_dims.len() == 2 {
                    out_dims[1] = keep_k;
                } else if is_router_b && out_dims.len() == 1 {
                    out_dims[0] = keep_k;
                }
            }

            let new_qt = if is_moe_exp {
                if matches!(
                    desc.quant,
                    QuantType::IQ2_XXS | QuantType::IQ2_XS | QuantType::IQ2_S | QuantType::Q2_0
                ) && desc.quant != moe_qt
                {
                    return Err(format!(
                        "refusing to double-quantize already 2-bit DSpark tensor {} ({:?} -> {:?}); pass Q8_0/MXFP4/BF16 source DSpark",
                        desc.name, desc.quant, moe_qt
                    ));
                }
                if desc.ne0().is_multiple_of(moe_qt.block_size()) {
                    moe_qt
                } else {
                    desc.quant
                }
            } else if !preserve_dense
                && desc.quant == QuantType::Q8_0
                && desc.dims.len() == 2
                && desc.ne0().is_multiple_of(256)
            {
                QuantType::Q4_K
            } else {
                desc.quant
            };
            if new_qt != desc.quant || out_dims != desc.dims {
                overrides.insert(desc.name.clone(), new_qt);
            }
            src_bytes_total += desc.byte_len as u64;
            dst_bytes_total += new_qt.tensor_bytes(&out_dims) as u64;
            planned.push(PlannedWriteTensor::new(&desc.name, out_dims, new_qt));
        }
    }

    let gib = 1024.0 * 1024.0 * 1024.0;
    println!(
        "DSpark Compact Plan ({moe_qt:?}, preserve_dense_q8={preserve_dense}, carved={}): {} tensors | source={:.2} GiB -> planned={:.2} GiB | modified={} | dry_run={dry_run}",
        keep_spec.map_or(0, |k| k[0].len()),
        planned.len(),
        (src_bytes_total as f64) / gib,
        (dst_bytes_total as f64) / gib,
        overrides.len(),
    );
    if dry_run {
        return Ok(());
    }

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .min(16);
    let tmp_stem = format!(".tmp_dspark_compact_{}", std::process::id());
    let tmp_expected = out_parent.join(format!("{tmp_stem}.gguf"));
    let _ = fs::remove_file(&tmp_expected);

    let io_err = |e: std::io::Error| GgufError::Io {
        path: out_file.to_path_buf(),
        source: e,
    };
    let res = write_gguf_shards_streaming(
        out_parent,
        &tmp_stem,
        &meta,
        planned,
        u64::MAX,
        32,
        |pt, w| {
            let tref = model.req_tensor(&pt.name)?;
            let src_qt = tref.desc.quant;
            let dst_qt = pt.quant;
            let raw = tref.as_bytes();

            if let Some(ks) = keep_spec
                && let Some(dl) = parse_dspark_blk_layer(&pt.name)
            {
                let kept_ids = &ks[dl];
                let is_moe_exp = pt.name.ends_with(".ffn_gate_exps.weight")
                    || pt.name.ends_with(".ffn_up_exps.weight")
                    || pt.name.ends_with(".ffn_down_exps.weight");
                if is_moe_exp {
                    let cols = tref.desc.ne0();
                    let rows_per_exp = tref.desc.ne1();
                    let src_rb = src_qt.row_bytes(cols);
                    let dst_rb = dst_qt.row_bytes(cols);
                    let out_rows = kept_ids.len() * rows_per_exp;
                    let mut dst_buf = vec![0u8; out_rows * dst_rb];
                    let dst_ptr = dst_buf.as_mut_ptr() as usize;
                    let imat_row = build_dense_imatrix_row(imat, &pt.name, cols);
                    let imat_ref = imat_row.as_deref();
                    eprintln!(
                        "  carve+quant {} ({src_qt:?} -> {dst_qt:?}, {} -> {} experts)...",
                        pt.name,
                        tref.desc.dims[2],
                        kept_ids.len()
                    );
                    scope_par(out_rows, n_threads, |r0, r1| {
                        let mut f32_row = vec![0.0f32; cols];
                        for r_out in r0..r1 {
                            let ki = r_out / rows_per_exp;
                            let r_in_exp = r_out % rows_per_exp;
                            let src_e = kept_ids[ki];
                            let src_r = src_e * rows_per_exp + r_in_exp;
                            let out_slice = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (dst_ptr as *mut u8).add(r_out * dst_rb),
                                    dst_rb,
                                )
                            };
                            if src_qt == dst_qt {
                                out_slice.copy_from_slice(&raw[src_r * src_rb..(src_r + 1) * src_rb]);
                            } else {
                                dequantize_row(
                                    src_qt,
                                    &raw[src_r * src_rb..(src_r + 1) * src_rb],
                                    &mut f32_row,
                                );
                                quantize_row_with_imatrix(dst_qt, &f32_row, imat_ref, out_slice)
                                    .expect("quantize carved dspark row");
                            }
                        }
                    });
                    w.write_all(&dst_buf).map_err(io_err)?;
                    if tref.desc.byte_len >= (32 << 20) {
                        tref.advise_dontneed();
                    }
                    return Ok(dst_buf.len());
                } else if pt.name.ends_with(".ffn_gate_inp.weight") {
                    let rb = src_qt.row_bytes(tref.desc.ne0());
                    let mut dst_buf = Vec::with_capacity(kept_ids.len() * rb);
                    for &src_e in kept_ids {
                        dst_buf.extend_from_slice(&raw[src_e * rb..(src_e + 1) * rb]);
                    }
                    w.write_all(&dst_buf).map_err(io_err)?;
                    return Ok(dst_buf.len());
                } else if pt.name.ends_with(".exp_probs_b.bias") {
                    let elem_b = 4usize;
                    let mut dst_buf = Vec::with_capacity(kept_ids.len() * elem_b);
                    for &src_e in kept_ids {
                        dst_buf.extend_from_slice(&raw[src_e * elem_b..(src_e + 1) * elem_b]);
                    }
                    w.write_all(&dst_buf).map_err(io_err)?;
                    return Ok(dst_buf.len());
                }
            }

            if src_qt == dst_qt {
                w.write_all(raw).map_err(io_err)?;
                return Ok(raw.len());
            }
            let cols = tref.desc.ne0();
            let rows = tref.desc.rows_total();
            let src_rb = src_qt.row_bytes(cols);
            let dst_rb = dst_qt.row_bytes(cols);
            let mut dst_buf = vec![0u8; rows * dst_rb];
            let dst_ptr = dst_buf.as_mut_ptr() as usize;
            let imat_row = build_dense_imatrix_row(imat, &pt.name, cols);
            let imat_ref = imat_row.as_deref();
            eprintln!("  requant {} ({src_qt:?} -> {dst_qt:?}, [{cols}, {rows}])...", pt.name);
            scope_par(rows, n_threads, |r0, r1| {
                let mut f32_row = vec![0.0f32; cols];
                for r in r0..r1 {
                    dequantize_row(src_qt, &raw[r * src_rb..(r + 1) * src_rb], &mut f32_row);
                    let out_slice = unsafe {
                        std::slice::from_raw_parts_mut(
                            (dst_ptr as *mut u8).add(r * dst_rb),
                            dst_rb,
                        )
                    };
                    quantize_row_with_imatrix(dst_qt, &f32_row, imat_ref, out_slice)
                        .expect("quantize dspark row");
                }
            });
            w.write_all(&dst_buf).map_err(io_err)?;
            if tref.desc.byte_len >= (32 << 20) {
                tref.advise_dontneed();
            }
            Ok(dst_buf.len())
        },
    );
    match res {
        Ok(paths) if paths.len() == 1 => {
            fs::rename(&paths[0], out_file).map_err(|e| {
                format!("rename {} -> {}: {e}", paths[0].display(), out_file.display())
            })?;
            println!("Wrote compact DSpark GGUF: {}", out_file.display());
            Ok(())
        }
        Ok(paths) => Err(format!("expected 1 DSpark shard, got {}", paths.len())),
        Err(e) => {
            let _ = fs::remove_file(&tmp_expected);
            Err(format!("write compact DSpark: {e}"))
        }
    }
}

fn execute_blend_arex(
    primary: &Path,
    secondary: &Path,
    weight: f64,
    out_path: &Path,
) -> Result<(), String> {
    let (nl1, ne1, entries1) = load_arex_table(primary)?;
    let (nl2, ne2, entries2) = load_arex_table(secondary)?;
    if nl1 != nl2 || ne1 != ne2 {
        return Err(format!(
            "AREX dimension mismatch: {}x{} vs {}x{}",
            nl1, ne1, nl2, ne2
        ));
    }
    let total = nl1 * ne1;
    let w = weight.clamp(0.0, 1.0);
    let mut rank_a = vec![total; total];
    let mut rank_b = vec![total; total];
    for (pos, e) in entries1.iter().enumerate() {
        let idx = (e.layer as usize) * ne1 + (e.expert as usize);
        if idx < total && rank_a[idx] == total {
            rank_a[idx] = pos;
        }
    }
    for (pos, e) in entries2.iter().enumerate() {
        let idx = (e.layer as usize) * ne1 + (e.expert as usize);
        if idx < total && rank_b[idx] == total {
            rank_b[idx] = pos;
        }
    }
    let decay = |r: usize| -> f64 { (-5.0 * (r as f64) / (total.max(1) as f64)).exp() };
    let mut scored: Vec<(f64, usize, u16, u16)> = Vec::with_capacity(total);
    for l in 0..nl1 {
        for x in 0..ne1 {
            let idx = l * ne1 + x;
            let score = w * decay(rank_a[idx]) + (1.0 - w) * decay(rank_b[idx]);
            scored.push((score, rank_a[idx], l as u16, x as u16));
        }
    }
    scored.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });
    let blended: Vec<ArexEntry> = scored
        .into_iter()
        .map(|(_, _, layer, expert)| ArexEntry { layer, expert })
        .collect();
    write_arex_v1(out_path, nl1, ne1, &blended)?;
    println!(
        "Blended {} AREX entries ({}x{}, weight={:.2}) -> {}",
        blended.len(),
        nl1,
        ne1,
        w,
        out_path.display()
    );
    Ok(())
}

struct SafetensorsEntry {
    dtype: String,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

struct SafetensorsFile {
    raw: Vec<u8>,
    data_base: usize,
    tensors: BTreeMap<String, SafetensorsEntry>,
}

impl SafetensorsFile {
    fn open(path: &Path) -> Result<Self, String> {
        let raw = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        if raw.len() < 8 {
            return Err(format!("safetensors file too short: {}", path.display()));
        }
        let hdr_len = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
        let data_base = 8usize
            .checked_add(hdr_len)
            .filter(|&end| end <= raw.len())
            .ok_or_else(|| format!("invalid safetensors header length in {}", path.display()))?;
        let hdr_val: serde_json::Value = serde_json::from_slice(&raw[8..data_base])
            .map_err(|e| format!("parse safetensors JSON {}: {e}", path.display()))?;
        let obj = hdr_val
            .as_object()
            .ok_or_else(|| format!("safetensors header not object in {}", path.display()))?;
        let mut tensors = BTreeMap::new();
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            let tobj = v
                .as_object()
                .ok_or_else(|| format!("invalid tensor entry {k} in {}", path.display()))?;
            let dtype = tobj
                .get("dtype")
                .and_then(|x| x.as_str())
                .ok_or_else(|| format!("missing dtype for {k}"))?
                .to_string();
            let shape: Vec<usize> = tobj
                .get("shape")
                .and_then(|x| x.as_array())
                .ok_or_else(|| format!("missing shape for {k}"))?
                .iter()
                .map(|d| d.as_u64().unwrap_or(0) as usize)
                .collect();
            let offs = tobj
                .get("data_offsets")
                .and_then(|x| x.as_array())
                .filter(|a| a.len() == 2)
                .ok_or_else(|| format!("missing data_offsets for {k}"))?;
            let start = offs[0].as_u64().unwrap_or(0) as usize;
            let end = offs[1].as_u64().unwrap_or(0) as usize;
            if start > end || data_base + end > raw.len() {
                return Err(format!("out-of-bounds offsets for {k} in {}", path.display()));
            }
            tensors.insert(
                k.clone(),
                SafetensorsEntry {
                    dtype,
                    shape,
                    start,
                    end,
                },
            );
        }
        Ok(Self {
            raw,
            data_base,
            tensors,
        })
    }

    fn read_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        let ent = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}' in safetensors"))?;
        let bytes = &self.raw[self.data_base + ent.start..self.data_base + ent.end];
        let numel: usize = ent.shape.iter().product();
        let out: Vec<f32> = match ent.dtype.as_str() {
            "F32" => {
                if bytes.len() != numel * 4 {
                    return Err(format!("F32 size mismatch on '{name}'"));
                }
                bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect()
            }
            "BF16" => {
                if bytes.len() != numel * 2 {
                    return Err(format!("BF16 size mismatch on '{name}'"));
                }
                bytes
                    .chunks_exact(2)
                    .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                    .collect()
            }
            "F16" => {
                if bytes.len() != numel * 2 {
                    return Err(format!("F16 size mismatch on '{name}'"));
                }
                bytes
                    .chunks_exact(2)
                    .map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                    .collect()
            }
            other => return Err(format!("unsupported safetensors dtype '{other}' on '{name}'")),
        };
        Ok((ent.shape.clone(), out))
    }
}

#[derive(Clone, Copy)]
enum MoeProjKind {
    Gate,
    Up,
    Down,
}

struct PhaseBLayerDelta {
    gate_inp: Vec<f32>,
    exp_probs_b: Vec<f32>,
    gate_shexp: Vec<f32>,
    up_shexp: Vec<f32>,
    down_shexp: Vec<f32>,
    lora_gate_a: Vec<f32>,
    lora_gate_b: Vec<f32>,
    lora_up_a: Vec<f32>,
    lora_up_b: Vec<f32>,
    lora_down_a: Vec<f32>,
    lora_down_b: Vec<f32>,
    k_lora: usize,
    lora_rank: usize,
    lora_scale: f32,
    hit_counts: Vec<f32>,
    post_order: Vec<usize>,
    n_embd: usize,
    n_ff: usize,
}

impl PhaseBLayerDelta {
    fn load(path: &Path, n_expert: usize, n_embd: usize, n_ff: usize) -> Result<Self, String> {
        let st = SafetensorsFile::open(path)?;
        let (gi_sh, gate_inp) = st.read_f32("ffn_gate_inp.weight")?;
        if gi_sh != [n_expert, n_embd] {
            return Err(format!(
                "ffn_gate_inp.weight shape {:?} != [{n_expert}, {n_embd}] in {}",
                gi_sh,
                path.display()
            ));
        }
        let (eb_sh, exp_probs_b) = st.read_f32("exp_probs_b.bias")?;
        if eb_sh != [n_expert] {
            return Err(format!("exp_probs_b.bias shape {:?} != [{n_expert}]", eb_sh));
        }
        let (gs_sh, gate_shexp) = st.read_f32("ffn_gate_shexp.weight")?;
        let (us_sh, up_shexp) = st.read_f32("ffn_up_shexp.weight")?;
        let (ds_sh, down_shexp) = st.read_f32("ffn_down_shexp.weight")?;
        if gs_sh != [n_ff, n_embd] || us_sh != [n_ff, n_embd] || ds_sh != [n_embd, n_ff] {
            return Err(format!(
                "unexpected shared expert shapes in {}: {:?} {:?} {:?}",
                path.display(),
                gs_sh,
                us_sh,
                ds_sh
            ));
        }

        let (lga_sh, lora_gate_a) = st.read_f32("lora_gate_A")?;
        let (lgb_sh, lora_gate_b) = st.read_f32("lora_gate_B")?;
        let (lua_sh, lora_up_a) = st.read_f32("lora_up_A")?;
        let (lub_sh, lora_up_b) = st.read_f32("lora_up_B")?;
        let (lda_sh, lora_down_a) = st.read_f32("lora_down_A")?;
        let (ldb_sh, lora_down_b) = st.read_f32("lora_down_B")?;
        if lga_sh.len() != 3 || lgb_sh.len() != 3 {
            return Err(format!("invalid LoRA rank dims in {}", path.display()));
        }
        let k_lora = lga_sh[0];
        let lora_rank = lga_sh[1];
        if k_lora > n_expert
            || lga_sh != [k_lora, lora_rank, n_embd]
            || lgb_sh != [k_lora, n_ff, lora_rank]
            || lua_sh != [k_lora, lora_rank, n_embd]
            || lub_sh != [k_lora, n_ff, lora_rank]
            || lda_sh != [k_lora, lora_rank, n_ff]
            || ldb_sh != [k_lora, n_embd, lora_rank]
        {
            return Err(format!("LoRA tensor shape mismatch in {}", path.display()));
        }
        let (_, sc_vec) = st.read_f32("lora_scale")?;
        let lora_scale = sc_vec.first().copied().unwrap_or(1.0 / (lora_rank as f32).sqrt());
        let (hc_sh, hit_counts) = st.read_f32("expert_hit_counts")?;
        if hc_sh != [n_expert] {
            return Err(format!("expert_hit_counts shape {:?} != [{n_expert}]", hc_sh));
        }

        // Preserve the 3.24M-token AREX intra-layer coordinate system `0..n_expert` that Phase B
        // trained against so 100% of Rank-64 LoRA-healed `[0..k_lora)` experts remain inside
        // `exps_hot.weight` Bank A and 0 general-purpose warm DDR5 experts get evicted to NVMe
        // due to 32K-token sample sparsity.
        let post_order: Vec<usize> = (0..n_expert).collect();

        Ok(Self {
            gate_inp,
            exp_probs_b,
            gate_shexp,
            up_shexp,
            down_shexp,
            lora_gate_a,
            lora_gate_b,
            lora_up_a,
            lora_up_b,
            lora_down_a,
            lora_down_b,
            k_lora,
            lora_rank,
            lora_scale,
            hit_counts,
            post_order,
            n_embd,
            n_ff,
        })
    }

    fn lora_slices(&self, src_e: usize, kind: MoeProjKind) -> Option<(&[f32], &[f32])> {
        if src_e >= self.k_lora || self.lora_scale == 0.0 {
            return None;
        }
        let r = self.lora_rank;
        let (a_all, b_all, in_d, out_d) = match kind {
            MoeProjKind::Gate => (&self.lora_gate_a, &self.lora_gate_b, self.n_embd, self.n_ff),
            MoeProjKind::Up => (&self.lora_up_a, &self.lora_up_b, self.n_embd, self.n_ff),
            MoeProjKind::Down => (&self.lora_down_a, &self.lora_down_b, self.n_ff, self.n_embd),
        };
        let a_stride = r * in_d;
        let b_stride = out_d * r;
        let a_sl = &a_all[src_e * a_stride..(src_e + 1) * a_stride];
        let b_sl = &b_all[src_e * b_stride..(src_e + 1) * b_stride];
        if b_sl.iter().any(|&v| v != 0.0) {
            Some((a_sl, b_sl))
        } else {
            None
        }
    }
}

fn load_phase_b_deltas_dir(
    deltas_dir: &Path,
    hp: &DeepSeekV41HyperParams,
) -> Result<BTreeMap<usize, PhaseBLayerDelta>, String> {
    let mut map = BTreeMap::new();
    for il in 0..hp.n_layer {
        let p = deltas_dir.join(format!("layer_{il:02}_delta.safetensors"));
        if p.is_file() {
            let d = PhaseBLayerDelta::load(&p, hp.n_expert, hp.n_embd, hp.n_ff_exp)?;
            map.insert(il, d);
        }
    }
    if map.is_empty() {
        return Err(format!(
            "no layer_XX_delta.safetensors found in {}",
            deltas_dir.display()
        ));
    }
    Ok(map)
}

fn default_rig_tiered_moe_quant(il: usize, kind: MoeProjKind, fallback: QuantType) -> QuantType {
    match kind {
        MoeProjKind::Gate | MoeProjKind::Up => match il {
            0..=14 => QuantType::IQ2_S,
            _ => QuantType::IQ2_XXS,
        },
        MoeProjKind::Down => match il {
            0..=1 => QuantType::IQ3_S,
            2..=4 | 14..=24 | 37..=39 => QuantType::IQ2_S,
            5..=13 | 25..=36 => QuantType::IQ2_XXS,
            _ => fallback,
        },
    }
}

fn parse_moe_exps_suffix(suffix: &str) -> Option<(MoeProjKind, bool, &'static str)> {
    match suffix {
        "ffn_gate_exps.weight" => Some((MoeProjKind::Gate, false, "ffn_gate_exps.weight")),
        "ffn_up_exps.weight" => Some((MoeProjKind::Up, false, "ffn_up_exps.weight")),
        "ffn_down_exps.weight" => Some((MoeProjKind::Down, false, "ffn_down_exps.weight")),
        "ffn_gate_exps_hot.weight" => Some((MoeProjKind::Gate, true, "ffn_gate_exps.weight")),
        "ffn_up_exps_hot.weight" => Some((MoeProjKind::Up, true, "ffn_up_exps.weight")),
        "ffn_down_exps_hot.weight" => Some((MoeProjKind::Down, true, "ffn_down_exps.weight")),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_phase_b_merge(
    model: &GgufModelSet,
    shard_paths: &[PathBuf],
    hp: &DeepSeekV41HyperParams,
    deltas_dir: &Path,
    fast_tail_opt: Option<&GgufModelSet>,
    base_arex_opt: Option<&Path>,
    imat: Option<&GgufFile>,
    emit_harex_hot: usize,
    exclude_engram: bool,
    out_dir: Option<&Path>,
    max_shard_gb: usize,
    dry_run: bool,
) -> Result<(), String> {
    let deltas = load_phase_b_deltas_dir(deltas_dir, hp)?;
    let k_hot_emit = emit_harex_hot.min(hp.n_expert);

    if let Some(tail) = fast_tail_opt {
        for il in 0..hp.n_layer {
            let b_name = format!("blk.{il}.exp_probs_b.bias");
            let g_name = format!("blk.{il}.ffn_gate_inp.weight");
            let pb = model.req_tensor(&b_name).map_err(|e| format!("{e}"))?;
            let cb = tail.req_tensor(&b_name).map_err(|e| format!("fast-tail {e}"))?;
            let pg = model.req_tensor(&g_name).map_err(|e| format!("{e}"))?;
            let cg = tail.req_tensor(&g_name).map_err(|e| format!("fast-tail {e}"))?;
            if pb.as_bytes() != cb.as_bytes() || pg.as_bytes() != cg.as_bytes() {
                return Err(format!(
                    "--fast-tail-shards router/AREX mismatch vs --shards at layer {il}"
                ));
            }
        }
    }

    let base_orders: Vec<Vec<usize>> = if let Some(bp) = base_arex_opt {
        let (nl, _, entries) = load_arex_table(bp)?;
        if nl != hp.n_layer {
            return Err(format!("--base-arex layer count {nl} != {}", hp.n_layer));
        }
        per_layer_expert_order(hp.n_layer, hp.n_expert, &entries)
    } else {
        vec![(0..hp.n_expert).collect(); hp.n_layer]
    };
    let is_src_arex_sorted = model
        .shards
        .iter()
        .any(|s| matches!(s.metadata.get("deepseek41.arex_sorted"), Some(MetaValue::Bool(true))));
    if imat.is_some()
        && is_src_arex_sorted
        && hp.n_expert > 4
        && base_orders
            .iter()
            .all(|row| row.iter().enumerate().all(|(idx, &v)| idx == v))
    {
        return Err(
            "--shards has deepseek41.arex_sorted=true, so --base-arex must point to the original pre-AREX permutation table (e.g. config/expert_rank_deepseek41_coding.bin), not an already-permuted identity expert_rank.bin".to_string(),
        );
    }

    let post_orders: Vec<Vec<usize>> = (0..hp.n_layer)
        .map(|il| {
            deltas
                .get(&il)
                .map_or_else(|| (0..hp.n_expert).collect(), |d| d.post_order.clone())
        })
        .collect();

    let mut planned = Vec::new();
    let mut seen_names = std::collections::HashSet::new();
    let mut total_src_bytes = 0u64;
    let mut total_dst_bytes = 0u64;

    for shard in &model.shards {
        for desc in &shard.tensors {
            if exclude_engram && desc.name == "per_layer_token_embd.weight" {
                continue;
            }
            if desc.name.ends_with("_exps_hot.weight") {
                continue;
            }
            if !seen_names.insert(desc.name.clone()) {
                continue;
            }
            total_src_bytes += desc.byte_len as u64;

            if let Some((il, suffix)) = parse_blk_layer_suffix(&desc.name)
                && il < hp.n_layer
            {
                if let Some((kind, false, _)) = parse_moe_exps_suffix(suffix) {
                    if k_hot_emit > 0 {
                        let hot_name = match kind {
                            MoeProjKind::Gate => format!("blk.{il}.ffn_gate_exps_hot.weight"),
                            MoeProjKind::Up => format!("blk.{il}.ffn_up_exps_hot.weight"),
                            MoeProjKind::Down => format!("blk.{il}.ffn_down_exps_hot.weight"),
                        };
                        let hot_dims = vec![desc.dims[0], desc.dims[1], k_hot_emit as u64];
                        let hot_qt = if matches!(
                            desc.quant,
                            QuantType::MXFP4 | QuantType::IQ4_XS | QuantType::IQ4_NL
                        ) {
                            desc.quant
                        } else {
                            QuantType::MXFP4
                        };
                        total_dst_bytes += hot_qt.tensor_bytes(&hot_dims) as u64;
                        planned.push(PlannedWriteTensor::new(&hot_name, hot_dims, hot_qt));
                    }

                    let dst_qt = if let Some(tail) = fast_tail_opt {
                        let tt = tail
                            .req_tensor(&desc.name)
                            .map_err(|e| format!("fast-tail {e}"))?;
                        if deltas.contains_key(&il) && tt.desc.quant == QuantType::IQ2_XS {
                            // `quantize_row_with_imatrix` encodes IQ2_S (higher fidelity than IQ2_XS)
                            QuantType::IQ2_S
                        } else {
                            tt.desc.quant
                        }
                    } else if k_hot_emit > 0 {
                        default_rig_tiered_moe_quant(il, kind, desc.quant)
                    } else if desc.quant == QuantType::IQ2_XS && deltas.contains_key(&il) {
                        QuantType::IQ2_S
                    } else {
                        desc.quant
                    };
                    total_dst_bytes += dst_qt.tensor_bytes(&desc.dims) as u64;
                    planned.push(PlannedWriteTensor::new(&desc.name, desc.dims.clone(), dst_qt));
                    continue;
                }

                if matches!(
                    suffix,
                    "ffn_gate_shexp.weight" | "ffn_up_shexp.weight" | "ffn_down_shexp.weight"
                ) && deltas.contains_key(&il)
                {
                    let sh_qt = if should_quant_bf16_dense_to_q8(desc)
                        || desc.quant == QuantType::BF16
                    {
                        QuantType::Q8_0
                    } else {
                        desc.quant
                    };
                    total_dst_bytes += sh_qt.tensor_bytes(&desc.dims) as u64;
                    planned.push(PlannedWriteTensor::new(&desc.name, desc.dims.clone(), sh_qt));
                    continue;
                }
            }

            let out_qt = if should_quant_bf16_dense_to_q8(desc) {
                QuantType::Q8_0
            } else {
                desc.quant
            };
            total_dst_bytes += out_qt.tensor_bytes(&desc.dims) as u64;
            planned.push(PlannedWriteTensor::new(&desc.name, desc.dims.clone(), out_qt));
        }
    }

    let gib = 1024.0 * 1024.0 * 1024.0;
    let avg_hot_hit_pct: f64 = if deltas.is_empty() || k_hot_emit == 0 {
        0.0
    } else {
        deltas
            .values()
            .map(|d| {
                let tot: f64 = d.hit_counts.iter().map(|&v| v.max(0.0) as f64).sum::<f64>().max(1.0);
                let hot: f64 = d.hit_counts[..k_hot_emit.min(d.hit_counts.len())]
                    .iter()
                    .map(|&v| v.max(0.0) as f64)
                    .sum();
                100.0 * hot / tot
            })
            .sum::<f64>()
            / (deltas.len() as f64)
    };
    println!(
        "Phase B Merge Plan: {} layers modified | k_hot_emit={} (avg_hot_hit={:.1}%) | {} tensors | src={:.2} GiB -> planned={:.2} GiB | dry_run={dry_run}",
        deltas.len(),
        k_hot_emit,
        avg_hot_hit_pct,
        planned.len(),
        (total_src_bytes as f64) / gib,
        (total_dst_bytes as f64) / gib,
    );
    if dry_run {
        return Ok(());
    }

    let out_dir =
        out_dir.ok_or_else(|| "missing --out-dir when not using --dry-run".to_string())?;
    let mut meta = collect_merged_metadata(model);
    meta.insert("deepseek41.arex_sorted".into(), MetaValue::Bool(true));
    if k_hot_emit > 0 {
        meta.insert(
            "deepseek41.harex_hot_experts".into(),
            MetaValue::U32(k_hot_emit as u32),
        );
    }

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .min(16);
    let max_shard_bytes = (max_shard_gb.max(1) as u64) * 1024 * 1024 * 1024;
    let file_stem = "DeepSeek-V4.1-Flash-1214-HAREX";

    let emit_paths = write_gguf_shards_streaming(
        out_dir,
        file_stem,
        &meta,
        planned,
        max_shard_bytes,
        32,
        |pt, w| {
            let io_err = |e: std::io::Error| GgufError::Io {
                path: out_dir.to_path_buf(),
                source: e,
            };

            if let Some((il, suffix)) = parse_blk_layer_suffix(&pt.name)
                && il < hp.n_layer
            {
                let order = &post_orders[il];
                let delta_opt = deltas.get(&il);

                if suffix == "exp_probs_b.bias" && pt.quant == QuantType::F32 {
                    let src_vec = if let Some(d) = delta_opt {
                        d.exp_probs_b.clone()
                    } else {
                        f32_from_tensor_bytes(&model.req_tensor(&pt.name)?)
                    };
                    let mut buf = Vec::with_capacity(hp.n_expert * 4);
                    for &src_e in order {
                        buf.extend_from_slice(&src_vec[src_e].to_le_bytes());
                    }
                    w.write_all(&buf).map_err(io_err)?;
                    return Ok(buf.len());
                }

                if suffix == "exp_probs_b_vl.bias" && pt.quant == QuantType::F32 {
                    let src_vec = f32_from_tensor_bytes(&model.req_tensor(&pt.name)?);
                    let mut buf = Vec::with_capacity(hp.n_expert * 4);
                    for &src_e in order {
                        buf.extend_from_slice(&src_vec[src_e].to_le_bytes());
                    }
                    w.write_all(&buf).map_err(io_err)?;
                    return Ok(buf.len());
                }

                if suffix == "ffn_gate_inp.weight" && pt.quant == QuantType::F32 {
                    let cols = hp.n_embd;
                    if let Some(d) = delta_opt {
                        let mut buf = Vec::with_capacity(hp.n_expert * cols * 4);
                        for &src_e in order {
                            for &v in &d.gate_inp[src_e * cols..(src_e + 1) * cols] {
                                buf.extend_from_slice(&v.to_le_bytes());
                            }
                        }
                        w.write_all(&buf).map_err(io_err)?;
                        return Ok(buf.len());
                    } else {
                        let tref = model.req_tensor(&pt.name)?;
                        let rb = tref.desc.quant.row_bytes(cols);
                        let raw = tref.as_bytes();
                        let mut written = 0usize;
                        for &src_e in order {
                            w.write_all(&raw[src_e * rb..(src_e + 1) * rb])
                                .map_err(io_err)?;
                            written += rb;
                        }
                        return Ok(written);
                    }
                }

                if matches!(
                    suffix,
                    "ffn_gate_shexp.weight" | "ffn_up_shexp.weight" | "ffn_down_shexp.weight"
                ) && let Some(d) = delta_opt
                {
                    let (src_f32, cols, rows) = match suffix {
                        "ffn_gate_shexp.weight" => (&d.gate_shexp, hp.n_embd, hp.n_ff_exp),
                        "ffn_up_shexp.weight" => (&d.up_shexp, hp.n_embd, hp.n_ff_exp),
                        _ => (&d.down_shexp, hp.n_ff_exp, hp.n_embd),
                    };
                    let dst_qt = pt.quant;
                    let dst_rb = dst_qt.row_bytes(cols);
                    let imat_row = build_dense_imatrix_row(imat, &pt.name, cols);
                    let imat_ref = imat_row.as_deref();
                    let mut dst_buf = vec![0u8; rows * dst_rb];
                    let dst_ptr = dst_buf.as_mut_ptr() as usize;
                    scope_par(rows, n_threads, |r0, r1| {
                        for r in r0..r1 {
                            let row_sl = &src_f32[r * cols..(r + 1) * cols];
                            let out_sl = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (dst_ptr as *mut u8).add(r * dst_rb),
                                    dst_rb,
                                )
                            };
                            quantize_row_with_imatrix(dst_qt, row_sl, imat_ref, out_sl)
                                .expect("quantize Phase B shared expert row");
                        }
                    });
                    w.write_all(&dst_buf).map_err(io_err)?;
                    return Ok(dst_buf.len());
                }

                if let Some((kind, is_hot_bank, base_suffix)) = parse_moe_exps_suffix(suffix) {
                    let base_name = format!("blk.{il}.{base_suffix}");
                    let src_tref = model.req_tensor(&base_name)?;
                    let tail_tref = if !is_hot_bank {
                        fast_tail_opt.and_then(|tm| tm.tensor(&base_name))
                    } else {
                        None
                    };
                    let cols = src_tref.desc.ne0();
                    let rows_per_exp = src_tref.desc.dims[1] as usize;
                    let n_emit = pt.dims[2] as usize;
                    let src_qt = src_tref.desc.quant;
                    let dst_qt = pt.quant;
                    let src_rb = src_qt.row_bytes(cols);
                    let dst_rb = dst_qt.row_bytes(cols);
                    let src_exp_bytes = rows_per_exp * src_rb;
                    let dst_exp_bytes = rows_per_exp * dst_rb;
                    let src_raw = src_tref.as_bytes();

                    // Lazily build imatrix vector only if at least one expert in `0..n_emit` needs quantization.
                    let any_needs_quant = (0..n_emit).any(|new_e| {
                        let src_e = order[new_e];
                        let has_lora = delta_opt
                            .and_then(|d| d.lora_slices(src_e, kind))
                            .is_some();
                        if has_lora {
                            return true;
                        }
                        if is_hot_bank {
                            src_qt != dst_qt
                        } else if let Some(ref tt) = tail_tref {
                            tt.desc.quant != dst_qt && src_qt != dst_qt
                        } else {
                            src_qt != dst_qt
                        }
                    });

                    let imat_scaled: Option<Vec<f32>> = if any_needs_quant {
                        eprintln!(
                            "  [L{il:02}] encoding {} ({n_emit} experts -> {dst_qt:?})...",
                            pt.name
                        );
                        imat.and_then(|im| extract_imatrix_vector(im, &base_name))
                            .and_then(|(sum2, counts)| {
                                if sum2.len() == cols * hp.n_expert {
                                    let mut v = vec![0.0f32; cols * hp.n_expert];
                                    for e in 0..hp.n_expert {
                                        let inv =
                                            1.0f32 / counts.get(e).copied().unwrap_or(1.0).max(1.0);
                                        let s_sl = &sum2[e * cols..(e + 1) * cols];
                                        let d_sl = &mut v[e * cols..(e + 1) * cols];
                                        for j in 0..cols {
                                            d_sl[j] = (s_sl[j] * inv).max(1e-8);
                                        }
                                    }
                                    Some(v)
                                } else {
                                    None
                                }
                            })
                    } else {
                        None
                    };

                    let mut written = 0usize;
                    let mut one_exp_buf = if any_needs_quant {
                        vec![0u8; dst_exp_bytes]
                    } else {
                        Vec::new()
                    };

                    for &src_e in &order[..n_emit] {
                        let lora_opt = delta_opt.and_then(|d| d.lora_slices(src_e, kind));
                        if lora_opt.is_none() {
                            if !is_hot_bank
                                && let Some(ref tt) = tail_tref
                                && tt.desc.quant == dst_qt
                            {
                                let tr = tt.as_bytes();
                                let s = src_e * dst_exp_bytes;
                                w.write_all(&tr[s..s + dst_exp_bytes]).map_err(io_err)?;
                                written += dst_exp_bytes;
                                continue;
                            }
                            if src_qt == dst_qt {
                                let s = src_e * src_exp_bytes;
                                w.write_all(&src_raw[s..s + src_exp_bytes])
                                    .map_err(io_err)?;
                                written += src_exp_bytes;
                                continue;
                            }
                        }

                        let orig_unsloth_e = base_orders[il][src_e];
                        let im_slice = imat_scaled
                            .as_ref()
                            .map(|v| &v[orig_unsloth_e * cols..(orig_unsloth_e + 1) * cols]);
                        let im_addr = im_slice.map_or(0usize, |s| s.as_ptr() as usize);
                        let src_exp_sl =
                            &src_raw[src_e * src_exp_bytes..(src_e + 1) * src_exp_bytes];
                        let src_ptr = src_exp_sl.as_ptr() as usize;
                        let dst_ptr = one_exp_buf.as_mut_ptr() as usize;
                        let lora_rank = delta_opt.map_or(0, |d| d.lora_rank);
                        let lora_scale = delta_opt.map_or(0.0, |d| d.lora_scale);
                        let (a_addr, b_addr) = lora_opt
                            .map_or((0usize, 0usize), |(a, b)| (a.as_ptr() as usize, b.as_ptr() as usize));

                        scope_par(rows_per_exp, n_threads, |r0, r1| {
                            let mut f32_row = vec![0.0f32; cols];
                            for r in r0..r1 {
                                let s_row = unsafe {
                                    std::slice::from_raw_parts(
                                        (src_ptr as *const u8).add(r * src_rb),
                                        src_rb,
                                    )
                                };
                                dequantize_row(src_qt, s_row, &mut f32_row);
                                if a_addr != 0 && b_addr != 0 {
                                    let b_row = unsafe {
                                        std::slice::from_raw_parts(
                                            (b_addr as *const f32).add(r * lora_rank),
                                            lora_rank,
                                        )
                                    };
                                    for (k, &bv) in b_row.iter().enumerate() {
                                        let bk = bv * lora_scale;
                                        if bk != 0.0 {
                                            let a_row = unsafe {
                                                std::slice::from_raw_parts(
                                                    (a_addr as *const f32).add(k * cols),
                                                    cols,
                                                )
                                            };
                                            for c in 0..cols {
                                                f32_row[c] += bk * a_row[c];
                                            }
                                        }
                                    }
                                }
                                let im_ref = if im_addr != 0 {
                                    Some(unsafe {
                                        std::slice::from_raw_parts(im_addr as *const f32, cols)
                                    })
                                } else {
                                    None
                                };
                                let out_row = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (dst_ptr as *mut u8).add(r * dst_rb),
                                        dst_rb,
                                    )
                                };
                                quantize_row_with_imatrix(dst_qt, &f32_row, im_ref, out_row)
                                    .expect("quantize Phase B expert row");
                            }
                        });
                        w.write_all(&one_exp_buf).map_err(io_err)?;
                        written += one_exp_buf.len();
                    }

                    if src_tref.desc.byte_len >= (32 << 20) {
                        src_tref.advise_dontneed();
                    }
                    if let Some(ref tt) = tail_tref
                        && tt.desc.byte_len >= (32 << 20)
                    {
                        tt.advise_dontneed();
                    }
                    return Ok(written);
                }
            }

            let tref = model.req_tensor(&pt.name)?;
            let src_qt = tref.desc.quant;
            let dst_qt = pt.quant;
            if src_qt == dst_qt {
                let raw = tref.as_bytes();
                w.write_all(raw).map_err(io_err)?;
                let len = raw.len();
                if len >= (32 << 20) {
                    tref.advise_dontneed();
                }
                return Ok(len);
            }

            let cols = tref.desc.ne0();
            let rows = tref.desc.rows_total();
            let src_rb = src_qt.row_bytes(cols);
            let dst_rb = dst_qt.row_bytes(cols);
            let raw = tref.as_bytes();
            let imat_row = build_dense_imatrix_row(imat, &pt.name, cols);
            let imat_ref = imat_row.as_deref();
            let mut dst_buf = vec![0u8; rows * dst_rb];
            let dst_ptr = dst_buf.as_mut_ptr() as usize;
            scope_par(rows, n_threads, |r0, r1| {
                let mut f32_row = vec![0.0f32; cols];
                for r in r0..r1 {
                    dequantize_row(src_qt, &raw[r * src_rb..(r + 1) * src_rb], &mut f32_row);
                    let out_sl = unsafe {
                        std::slice::from_raw_parts_mut(
                            (dst_ptr as *mut u8).add(r * dst_rb),
                            dst_rb,
                        )
                    };
                    quantize_row_with_imatrix(dst_qt, &f32_row, imat_ref, out_sl)
                        .expect("quantize dense tensor row");
                }
            });
            w.write_all(&dst_buf).map_err(io_err)?;
            if tref.desc.byte_len >= (32 << 20) {
                tref.advise_dontneed();
            }
            Ok(dst_buf.len())
        },
    )
    .map_err(|e| format!("write Phase B merged shards: {e}"))?;

    // Build post-Phase-B `expert_rank.bin` preserving strict intra-layer `0..n_expert` monotonicity.
    let total_exps = hp.n_layer * hp.n_expert;
    let src_ranks_opt = shard_paths
        .first()
        .and_then(|s| s.parent())
        .map(|d| d.join("expert_rank.bin"))
        .filter(|p| p.is_file())
        .and_then(|p| load_arex_table(&p).ok())
        .filter(|(nl, _, ents)| *nl == hp.n_layer && ents.len() == total_exps);

    let mut base_slot_pos = vec![vec![total_exps; hp.n_expert]; hp.n_layer];
    if let Some((_, _, ref ents)) = src_ranks_opt {
        let mut seen_per_l = vec![0usize; hp.n_layer];
        for (gpos, ent) in ents.iter().enumerate() {
            let il = ent.layer as usize;
            if il < hp.n_layer && seen_per_l[il] < hp.n_expert {
                base_slot_pos[il][seen_per_l[il]] = gpos;
                seen_per_l[il] += 1;
            }
        }
    } else {
        for ex in 0..hp.n_expert {
            for il in 0..hp.n_layer {
                base_slot_pos[il][ex] = ex * hp.n_layer + il;
            }
        }
    }

    // Preserve the 3.24M-token global AREX rank schedule (`src_ranks_opt`) when present so all
    // 5,551 VRAM + DDR5 slots match the exact `[0..64)` / `[64..200)` tiers Phase B concentrated into.
    let out_entries: Vec<ArexEntry> = if let Some((_, _, ents)) = src_ranks_opt {
        let _ = &deltas;
        ents
    } else {
        let mut slots: Vec<(usize, usize, usize)> = Vec::with_capacity(total_exps);
        for (il, row) in base_slot_pos.iter().enumerate() {
            for (new_e, &gpos) in row.iter().enumerate() {
                slots.push((gpos, new_e, il));
            }
        }
        slots.sort_unstable();
        slots
            .into_iter()
            .map(|(_, new_e, il)| ArexEntry {
                layer: il as u16,
                expert: new_e as u16,
            })
            .collect()
    };

    let out_ranks_path = out_dir.join("expert_rank.bin");
    write_arex_v1(&out_ranks_path, hp.n_layer, hp.n_expert, &out_entries)?;
    println!(
        "Wrote post-Phase-B AREX ranks: {} ({} entries)",
        out_ranks_path.display(),
        out_entries.len()
    );
    println!("Wrote {} shard(s):", emit_paths.len());
    for p in emit_paths {
        println!("  {}", p.display());
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut shards_spec: Option<String> = None;
    let mut imatrix_path: Option<PathBuf> = None;
    let mut calibrate_out: Option<PathBuf> = None;
    let mut arex_in: Option<PathBuf> = None;
    let mut target_gib: Option<f64> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut dspark_in: Option<PathBuf> = None;
    let mut out_file: Option<PathBuf> = None;
    let mut blend_paths: Option<(PathBuf, PathBuf)> = None;
    let mut blend_weight = 0.65f64;
    let mut blend_out: Option<PathBuf> = None;
    let mut max_shard_gb = 46usize;
    let mut dry_run = false;
    let mut profile = QuantProfile::TargetGib;
    let mut exclude_engram = true;
    let mut dspark_moe_qt = QuantType::IQ2_S;
    let mut dspark_keep_dense_q8 = false;
    let mut dspark_keep_spec: Option<Vec<Vec<usize>>> = None;
    let mut phase_b_deltas_dir: Option<PathBuf> = None;
    let mut fast_tail_spec: Option<String> = None;
    let mut base_arex_path: Option<PathBuf> = None;
    let mut emit_harex_hot = 0usize;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--shards" => {
                i += 1;
                shards_spec = args.get(i).cloned();
            }
            "--imatrix" => {
                i += 1;
                imatrix_path = args.get(i).map(PathBuf::from);
            }
            "--calibrate-ranks" => {
                i += 1;
                calibrate_out = args.get(i).map(PathBuf::from);
            }
            "--sort-experts-by-arex" => {
                i += 1;
                arex_in = args.get(i).map(PathBuf::from);
            }
            "--target-gib" => {
                i += 1;
                target_gib = args.get(i).and_then(|s| s.parse::<f64>().ok());
            }
            "--out-dir" => {
                i += 1;
                out_dir = args.get(i).map(PathBuf::from);
            }
            "--dspark-compact" => {
                i += 1;
                dspark_in = args.get(i).map(PathBuf::from);
            }
            "--out-file" => {
                i += 1;
                out_file = args.get(i).map(PathBuf::from);
            }
            "--blend-arex" => {
                let p1 = args.get(i + 1).map(PathBuf::from).ok_or_else(|| {
                    "missing <primary.bin> <secondary.bin> after --blend-arex".to_string()
                })?;
                let p2 = args.get(i + 2).map(PathBuf::from).ok_or_else(|| {
                    "missing <secondary.bin> after --blend-arex".to_string()
                })?;
                blend_paths = Some((p1, p2));
                i += 2;
            }
            "--weight" => {
                i += 1;
                blend_weight = args
                    .get(i)
                    .and_then(|s| s.parse::<f64>().ok())
                    .ok_or_else(|| "invalid --weight".to_string())?;
            }
            "--out-arex" => {
                i += 1;
                blend_out = args.get(i).map(PathBuf::from);
            }
            "--max-shard-gb" => {
                i += 1;
                max_shard_gb = args
                    .get(i)
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(46);
            }
            "--dry-run" => dry_run = true,
            "--rig-tiered" => profile = QuantProfile::RigTiered,
            "--arex-lossless" => profile = QuantProfile::ArexLossless,
            "--arex-lossless-q8" => profile = QuantProfile::ArexLosslessQ8Dense,
            "--path1-hybrid" => profile = QuantProfile::Path1Hybrid,
            "--path1-fast" => profile = QuantProfile::Path1Fast,
            "--exclude-engram" => exclude_engram = true,
            "--include-engram" => exclude_engram = false,
            "--dspark-quant" => {
                i += 1;
                let spec = args
                    .get(i)
                    .ok_or_else(|| "missing value after --dspark-quant".to_string())?;
                dspark_moe_qt = parse_dspark_moe_quant(spec)?;
            }
            "--dspark-keep-dense-q8" => {
                dspark_keep_dense_q8 = true;
            }
            "--dspark-keep-spec" => {
                i += 1;
                let spec = args
                    .get(i)
                    .ok_or_else(|| "missing value after --dspark-keep-spec".to_string())?;
                dspark_keep_spec = Some(parse_dspark_keep_spec(spec)?);
            }
            "--apply-phase-b-deltas" => {
                i += 1;
                phase_b_deltas_dir = args.get(i).map(PathBuf::from);
            }
            "--fast-tail-shards" => {
                i += 1;
                fast_tail_spec = args.get(i).cloned();
            }
            "--base-arex" => {
                i += 1;
                base_arex_path = args.get(i).map(PathBuf::from);
            }
            "--emit-self-contained-harex" => {
                i += 1;
                emit_harex_hot = args
                    .get(i)
                    .and_then(|s| s.parse::<usize>().ok())
                    .ok_or_else(|| {
                        "invalid <k_hot> after --emit-self-contained-harex".to_string()
                    })?;
            }
            other => return Err(format!("unknown flag: {other}")),
        }
        i += 1;
    }

    if let Some((ref p1, ref p2)) = blend_paths {
        let out = blend_out.ok_or_else(|| "missing --out-arex for --blend-arex".to_string())?;
        return execute_blend_arex(p1, p2, blend_weight, &out);
    }

    if let Some(ref dp) = dspark_in {
        let of = out_file.ok_or_else(|| "missing --out-file for --dspark-compact".to_string())?;
        let imat = if let Some(ref p) = imatrix_path {
            Some(GgufFile::open(p).map_err(|e| format!("open imatrix {}: {e}", p.display()))?)
        } else {
            None
        };
        return execute_dspark_compact(
            dp,
            &of,
            dspark_moe_qt,
            dspark_keep_dense_q8,
            dspark_keep_spec.as_deref(),
            imat.as_ref(),
            dry_run,
        );
    }

    let shards_spec = shards_spec.ok_or_else(|| {
        "usage: airig-dsv41-quant [--dspark-compact <in.gguf> --out-file <out.gguf> [--dspark-quant iq2_s|iq2_xxs|q2_0]] | [--blend-arex <a.bin> <b.bin> --weight <w> --out-arex <out.bin>] | [--shards <dir_or_list> [--imatrix <path>] [--calibrate-ranks <out.bin>] [--sort-experts-by-arex <ranks.bin> [--arex-lossless | --path1-hybrid | --path1-fast | --rig-tiered | --target-gib <G>] (--dry-run | --out-dir <dir>)]]".to_string()
    })?;
    let shard_paths = discover_input_shards(&shards_spec)?;
    if let Some(ref od) = out_dir {
        validate_safe_output_dir(&shard_paths, od)?;
    }
    let fast_tail_paths = if let Some(ref fts) = fast_tail_spec {
        let paths = discover_input_shards(fts)?;
        if let Some(ref od) = out_dir {
            validate_safe_output_dir(&paths, od)?;
        }
        Some(paths)
    } else {
        None
    };

    let model = GgufModelSet::open(&shard_paths).map_err(|e| format!("open shards: {e}"))?;
    let fast_tail_model = if let Some(ref ftp) = fast_tail_paths {
        Some(GgufModelSet::open(ftp).map_err(|e| format!("open fast-tail shards: {e}"))?)
    } else {
        None
    };
    let hp = DeepSeekV41HyperParams::from_gguf(&model).map_err(|e| format!("hparams: {e}"))?;
    let imat = if let Some(ref p) = imatrix_path {
        Some(GgufFile::open(p).map_err(|e| format!("open imatrix {}: {e}", p.display()))?)
    } else {
        None
    };

    if let Some(ref deltas_dir) = phase_b_deltas_dir {
        return execute_phase_b_merge(
            &model,
            &shard_paths,
            &hp,
            deltas_dir,
            fast_tail_model.as_ref(),
            base_arex_path.as_deref(),
            imat.as_ref(),
            emit_harex_hot,
            exclude_engram,
            out_dir.as_deref(),
            max_shard_gb,
            dry_run,
        );
    }

    if let Some(ref cal_path) = calibrate_out {
        let (entries, scores) = calibrate_ranks_dsv41(&model, &hp, imat.as_ref())?;
        write_arex_v1(cal_path, hp.n_layer, hp.n_expert, &entries)?;
        // Report per-layer top-64 / top-128 activation concentration when imatrix is available.
        let top64_share: f64 = (0..hp.n_layer)
            .map(|l| {
                let mut row = scores[l * hp.n_expert..(l + 1) * hp.n_expert].to_vec();
                row.sort_by(|a, b| b.total_cmp(a));
                let tot: f64 = row.iter().sum::<f64>().max(1e-12);
                row[..hp.n_expert.min(64)].iter().sum::<f64>() / tot
            })
            .sum::<f64>()
            / (hp.n_layer as f64);
        println!(
            "Wrote {} AREX entries ({}x{}) to {} (avg top-64/384 concentration={:.1}%)",
            entries.len(),
            hp.n_layer,
            hp.n_expert,
            cal_path.display(),
            top64_share * 100.0
        );
    }

    if let Some(ref ranks_path) = arex_in {
        execute_customize(
            &model,
            &hp,
            ranks_path,
            imat.as_ref(),
            target_gib,
            profile,
            exclude_engram,
            out_dir.as_deref(),
            max_shard_gb,
            dry_run,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_synthetic_dsv41(dir: &Path) -> (Vec<PathBuf>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let n_embd = 32usize;
        let n_ff = 32usize;
        let n_exp = 4usize;
        let n_layer = 2usize;

        let mut meta = BTreeMap::new();
        meta.insert("general.architecture".into(), MetaValue::Str("deepseek41".into()));
        meta.insert("deepseek41.block_count".into(), MetaValue::U32(n_layer as u32));
        meta.insert("deepseek41.embedding_length".into(), MetaValue::U32(n_embd as u32));
        meta.insert("deepseek41.attention.head_count".into(), MetaValue::U32(4));
        meta.insert("deepseek41.expert_feed_forward_length".into(), MetaValue::U32(n_ff as u32));
        meta.insert("deepseek41.expert_count".into(), MetaValue::U32(n_exp as u32));
        meta.insert("deepseek41.expert_used_count".into(), MetaValue::U32(2));
        meta.insert(
            "deepseek41.attention.compress_ratios".into(),
            MetaValue::Array(vec![MetaValue::I32(0), MetaValue::I32(0)]),
        );
        meta.insert("deepseek41.engram.token_map".into(), MetaValue::Array(vec![MetaValue::I32(0)]));

        let mut gate_inp = vec![0.0f32; n_embd * n_exp];
        let mut biases = [0.01f32, -0.02, 0.05, -0.04];
        let mut exp_gate = vec![0.0f32; n_embd * n_ff * n_exp];
        for e in 0..n_exp {
            for c in 0..n_embd {
                gate_inp[e * n_embd + c] = ((e + 1) as f32) * 0.1 * ((c as f32 * 0.2).sin());
                for r in 0..n_ff {
                    exp_gate[(e * n_ff + r) * n_embd + c] =
                        ((e + 1) as f32) * 0.05 * (((r * 7 + c) as f32).cos());
                }
            }
        }
        let f32_bytes = |v: &[f32]| -> Vec<u8> {
            let mut b = Vec::with_capacity(v.len() * 4);
            for &x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            b
        };

        let mut planned = Vec::new();
        let mut payloads: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        for l in 0..n_layer {
            for (nm, dims, data) in [
                (
                    format!("blk.{l}.ffn_gate_inp.weight"),
                    vec![n_embd as u64, n_exp as u64],
                    f32_bytes(&gate_inp),
                ),
                (
                    format!("blk.{l}.exp_probs_b.bias"),
                    vec![n_exp as u64],
                    f32_bytes(&biases),
                ),
                (
                    format!("blk.{l}.ffn_gate_exps.weight"),
                    vec![n_embd as u64, n_ff as u64, n_exp as u64],
                    f32_bytes(&exp_gate),
                ),
            ] {
                planned.push(PlannedWriteTensor::new(&nm, dims, QuantType::F32));
                payloads.insert(nm, data);
            }
            biases.reverse();
        }
        let paths = write_gguf_shards_streaming(
            dir,
            "synth",
            &meta,
            planned,
            1 << 20,
            32,
            |pt, w| {
                let p = &payloads[&pt.name];
                w.write_all(p).unwrap();
                Ok(p.len())
            },
        )
        .unwrap();
        (paths, gate_inp, biases.to_vec(), exp_gate)
    }

    #[test]
    fn test_arex_permutation_preserves_router_and_expert_outputs() {
        let tmp = std::env::temp_dir().join(format!("airig_dsv41_quant_test_{}", std::process::id()));
        let src_dir = tmp.join("src");
        let dst_dir = tmp.join("dst");
        let _ = fs::remove_dir_all(&tmp);
        let (src_shards, _, _, _) = mk_synthetic_dsv41(&src_dir);

        // Reject writing directly into source directory
        assert!(validate_safe_output_dir(&src_shards, &src_dir).is_err());

        // Write reversed/permuted AREX table for layer 0: [3, 1, 2, 0]
        let arex_path = tmp.join("arex.bin");
        let entries = vec![
            ArexEntry { layer: 0, expert: 3 },
            ArexEntry { layer: 0, expert: 1 },
            ArexEntry { layer: 0, expert: 2 },
            ArexEntry { layer: 0, expert: 0 },
            ArexEntry { layer: 1, expert: 2 },
            ArexEntry { layer: 1, expert: 0 },
            ArexEntry { layer: 1, expert: 3 },
            ArexEntry { layer: 1, expert: 1 },
        ];
        write_arex_v1(&arex_path, 2, 4, &entries).unwrap();
        let (nl, ne, loaded) = load_arex_table(&arex_path).unwrap();
        assert_eq!((nl, ne, loaded), (2, 4, entries));

        let model = GgufModelSet::open(&src_shards).unwrap();
        let hp = DeepSeekV41HyperParams::from_gguf(&model).unwrap();
        execute_customize(
            &model,
            &hp,
            &arex_path,
            None,
            None,
            QuantProfile::ArexLossless,
            true,
            Some(&dst_dir),
            1,
            false,
        )
        .unwrap();

        let (perm_nl, perm_ne, perm_entries) = load_arex_table(&dst_dir.join("expert_rank.bin")).unwrap();
        assert_eq!((perm_nl, perm_ne, perm_entries.len()), (2, 4, 8));
        assert_eq!(perm_entries[0], ArexEntry { layer: 0, expert: 0 });
        assert_eq!(perm_entries[4], ArexEntry { layer: 1, expert: 0 });

        let out_shards = discover_input_shards(dst_dir.to_str().unwrap()).unwrap();
        let perm_model = GgufModelSet::open(&out_shards).unwrap();
        let orig_inp = f32_from_tensor_bytes(&model.req_tensor("blk.0.ffn_gate_inp.weight").unwrap());
        let perm_inp = f32_from_tensor_bytes(&perm_model.req_tensor("blk.0.ffn_gate_inp.weight").unwrap());
        let orig_gate = f32_from_tensor_bytes(&model.req_tensor("blk.0.ffn_gate_exps.weight").unwrap());
        let perm_gate = f32_from_tensor_bytes(&perm_model.req_tensor("blk.0.ffn_gate_exps.weight").unwrap());
        let orig_b = f32_from_tensor_bytes(&model.req_tensor("blk.0.exp_probs_b.bias").unwrap());
        let perm_b = f32_from_tensor_bytes(&perm_model.req_tensor("blk.0.exp_probs_b.bias").unwrap());

        let x: Vec<f32> = (0..32).map(|i| (i as f32 * 0.13).sin()).collect();
        let eval = |inp: &[f32], b: &[f32], gate: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f32; 32];
            for e in 0..4 {
                let dot: f32 = inp[e * 32..(e + 1) * 32].iter().zip(x.iter()).map(|(a, b)| a * b).sum();
                let w = dot.exp() + b[e];
                for r in 0..32 {
                    let gdot: f32 = gate[(e * 32 + r) * 32..(e * 32 + r + 1) * 32]
                        .iter()
                        .zip(x.iter())
                        .map(|(a, b)| a * b)
                        .sum();
                    out[r] += w * gdot;
                }
            }
            out
        };
        let o0 = eval(&orig_inp, &orig_b, &orig_gate);
        let o1 = eval(&perm_inp, &perm_b, &perm_gate);
        let max_diff = o0.iter().zip(o1.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "AREX permutation broke mathematical invariance: diff={max_diff}");
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_path1_profiles_and_dspark_double_quant_guard() {
        let tmp = std::env::temp_dir().join(format!("airig_dsv41_path1_test_{}", std::process::id()));
        let src_dir = tmp.join("src");
        let _ = fs::remove_dir_all(&tmp);

        let n_embd = 256usize;
        let n_ff = 256usize;
        let n_exp = 2usize;
        let n_layer = 3usize;
        let mut meta = BTreeMap::new();
        meta.insert("general.architecture".into(), MetaValue::Str("deepseek41".into()));
        meta.insert("deepseek41.block_count".into(), MetaValue::U32(n_layer as u32));
        meta.insert("deepseek41.embedding_length".into(), MetaValue::U32(n_embd as u32));
        meta.insert("deepseek41.attention.head_count".into(), MetaValue::U32(4));
        meta.insert("deepseek41.expert_feed_forward_length".into(), MetaValue::U32(n_ff as u32));
        meta.insert("deepseek41.expert_count".into(), MetaValue::U32(n_exp as u32));
        meta.insert("deepseek41.expert_used_count".into(), MetaValue::U32(1));
        meta.insert(
            "deepseek41.attention.compress_ratios".into(),
            MetaValue::Array(vec![MetaValue::I32(0); n_layer]),
        );
        meta.insert("deepseek41.engram.token_map".into(), MetaValue::Array(vec![MetaValue::I32(0)]));

        let mxfp4_gu = vec![0u8; QuantType::MXFP4.tensor_bytes(&[n_embd as u64, n_ff as u64, n_exp as u64])];
        let q8_dense = vec![0u8; QuantType::Q8_0.tensor_bytes(&[n_embd as u64, n_embd as u64])];
        let mut planned = Vec::new();
        let mut payloads: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        for l in 0..n_layer {
            for (nm, dims, qt, buf) in [
                (
                    format!("blk.{l}.attn_q_b.weight"),
                    vec![n_embd as u64, n_embd as u64],
                    QuantType::Q8_0,
                    q8_dense.clone(),
                ),
                (
                    format!("blk.{l}.ffn_gate_exps.weight"),
                    vec![n_embd as u64, n_ff as u64, n_exp as u64],
                    QuantType::MXFP4,
                    mxfp4_gu.clone(),
                ),
                (
                    format!("blk.{l}.ffn_up_exps.weight"),
                    vec![n_embd as u64, n_ff as u64, n_exp as u64],
                    QuantType::MXFP4,
                    mxfp4_gu.clone(),
                ),
                (
                    format!("blk.{l}.ffn_down_exps.weight"),
                    vec![n_ff as u64, n_embd as u64, n_exp as u64],
                    QuantType::MXFP4,
                    mxfp4_gu.clone(),
                ),
            ] {
                planned.push(PlannedWriteTensor::new(&nm, dims, qt));
                payloads.insert(nm, buf);
            }
        }
        let paths = write_gguf_shards_streaming(
            &src_dir,
            "path1_synth",
            &meta,
            planned,
            1 << 24,
            32,
            |pt, w| {
                let p = &payloads[&pt.name];
                w.write_all(p).unwrap();
                Ok(p.len())
            },
        )
        .unwrap();
        let model = GgufModelSet::open(&paths).unwrap();
        let hp = DeepSeekV41HyperParams::from_gguf(&model).unwrap();
        let orders = vec![vec![0, 1]; n_layer];

        // 1. ArexLossless touches 0 tensors
        let ov_lossless = plan_quant_overrides(&model, &hp, &orders, None, QuantProfile::ArexLossless);
        assert!(ov_lossless.is_empty());

        // 2. Path1Hybrid keeps all Q8_0 dense + L0..1 gate/up + ALL ffn_down_exps MXFP4,
        //    only quantizing L2 gate/up -> IQ3_S
        let ov_hybrid = plan_quant_overrides(&model, &hp, &orders, None, QuantProfile::Path1Hybrid);
        assert_eq!(ov_hybrid.len(), 2);
        assert_eq!(ov_hybrid.get("blk.2.ffn_gate_exps.weight"), Some(&QuantType::IQ3_S));
        assert_eq!(ov_hybrid.get("blk.2.ffn_up_exps.weight"), Some(&QuantType::IQ3_S));
        assert!(!ov_hybrid.contains_key("blk.2.ffn_down_exps.weight"));
        assert!(!ov_hybrid.contains_key("blk.0.attn_q_b.weight"));

        // 3. Path1Fast keeps all Q8_0 dense, L0..1 gate/up -> IQ3_S, L2 gate/up -> IQ3_XXS, all down -> IQ3_S
        let ov_fast = plan_quant_overrides(&model, &hp, &orders, None, QuantProfile::Path1Fast);
        assert_eq!(ov_fast.get("blk.0.ffn_gate_exps.weight"), Some(&QuantType::IQ3_S));
        assert_eq!(ov_fast.get("blk.2.ffn_gate_exps.weight"), Some(&QuantType::IQ3_XXS));
        assert_eq!(ov_fast.get("blk.2.ffn_down_exps.weight"), Some(&QuantType::IQ3_S));
        assert!(!ov_fast.contains_key("blk.1.attn_q_b.weight"));

        // 4. parse_dspark_moe_quant supports iq2_xxs & iq2_s
        assert_eq!(parse_dspark_moe_quant("iq2_xxs").unwrap(), QuantType::IQ2_XXS);
        assert_eq!(parse_dspark_moe_quant("iq2_s").unwrap(), QuantType::IQ2_S);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_fast_hardlink_unchanged_shards_on_arex_sorted_q8_dense() {
        use std::os::unix::fs::MetadataExt;

        let tmp = std::env::temp_dir().join(format!(
            "airig_dsv41_hardlink_q8_test_{}",
            std::process::id()
        ));
        let src_dir = tmp.join("arex_src");
        let dst_dir = tmp.join("arex_q8_dst");
        let _ = fs::remove_dir_all(&tmp);

        let n_embd = 1024usize;
        let n_ff = 256usize;
        let n_exp = 2usize;
        let n_layer = 1usize;
        let mut meta = BTreeMap::new();
        meta.insert(
            "general.architecture".into(),
            MetaValue::Str("deepseek41".into()),
        );
        meta.insert("deepseek41.arex_sorted".into(), MetaValue::Bool(true));
        meta.insert(
            "deepseek41.block_count".into(),
            MetaValue::U32(n_layer as u32),
        );
        meta.insert(
            "deepseek41.embedding_length".into(),
            MetaValue::U32(n_embd as u32),
        );
        meta.insert("deepseek41.attention.head_count".into(), MetaValue::U32(4));
        meta.insert(
            "deepseek41.expert_feed_forward_length".into(),
            MetaValue::U32(n_ff as u32),
        );
        meta.insert(
            "deepseek41.expert_count".into(),
            MetaValue::U32(n_exp as u32),
        );
        meta.insert("deepseek41.expert_used_count".into(), MetaValue::U32(1));
        meta.insert(
            "deepseek41.attention.compress_ratios".into(),
            MetaValue::Array(vec![MetaValue::I32(0); n_layer]),
        );
        meta.insert(
            "deepseek41.engram.token_map".into(),
            MetaValue::Array(vec![MetaValue::I32(0)]),
        );

        let mxfp4_len =
            QuantType::MXFP4.tensor_bytes(&[n_embd as u64, n_ff as u64, n_exp as u64]);
        let mxfp4_bytes: Vec<u8> = (0..mxfp4_len).map(|i| (i * 37 % 251) as u8).collect();

        // 1024x1024 BF16 = 2 MiB (>= 1 MiB threshold in should_quant_bf16_dense_to_q8)
        let dense_elems = n_embd * n_embd;
        let mut dense_bf16 = Vec::with_capacity(dense_elems * 2);
        let mut dense_f32_ref = Vec::with_capacity(dense_elems);
        for i in 0..dense_elems {
            let v = ((i as f32) * 0.017).sin() * 0.75;
            let bf = half::bf16::from_f32(v);
            dense_f32_ref.push(bf.to_f32());
            dense_bf16.extend_from_slice(&bf.to_bits().to_le_bytes());
        }

        // Write a 2-shard already-arex-sorted model:
        // Shard 0: MXFP4 3D experts only (~295 KiB)
        // Shard 1: BF16 2D dense (2 MiB) + F32 router
        let f32_router = vec![0u8; n_embd * n_exp * 4];
        let shard0_plan = vec![PlannedWriteTensor::new(
            "blk.0.ffn_gate_exps.weight",
            vec![n_embd as u64, n_ff as u64, n_exp as u64],
            QuantType::MXFP4,
        )];
        let shard1_plan = vec![
            PlannedWriteTensor::new(
                "blk.0.attn_q_b.weight",
                vec![n_embd as u64, n_embd as u64],
                QuantType::BF16,
            ),
            PlannedWriteTensor::new(
                "blk.0.ffn_gate_inp.weight",
                vec![n_embd as u64, n_exp as u64],
                QuantType::F32,
            ),
        ];
        let p0 = write_gguf_single_shard_streaming(
            &src_dir,
            "DeepSeek-V4.1-Flash-1214-AREX",
            &meta,
            shard0_plan,
            0,
            2,
            3,
            32,
            |_pt, w| {
                w.write_all(&mxfp4_bytes).unwrap();
                Ok(mxfp4_bytes.len())
            },
        )
        .unwrap();
        let p1 = write_gguf_single_shard_streaming(
            &src_dir,
            "DeepSeek-V4.1-Flash-1214-AREX",
            &meta,
            shard1_plan,
            1,
            2,
            3,
            32,
            |pt, w| {
                let b = if pt.name == "blk.0.attn_q_b.weight" {
                    &dense_bf16
                } else {
                    &f32_router
                };
                w.write_all(b).unwrap();
                Ok(b.len())
            },
        )
        .unwrap();

        let arex_path = src_dir.join("expert_rank.bin");
        write_arex_v1(
            &arex_path,
            1,
            2,
            &[
                ArexEntry {
                    layer: 0,
                    expert: 0,
                },
                ArexEntry {
                    layer: 0,
                    expert: 1,
                },
            ],
        )
        .unwrap();

        let src_model = GgufModelSet::open(&[p0.clone(), p1.clone()]).unwrap();
        let hp = DeepSeekV41HyperParams::from_gguf(&src_model).unwrap();
        execute_customize(
            &src_model,
            &hp,
            &arex_path,
            None,
            None,
            QuantProfile::ArexLosslessQ8Dense,
            false,
            Some(&dst_dir),
            46,
            false,
        )
        .unwrap();

        let out_shards = discover_input_shards(dst_dir.to_str().unwrap()).unwrap();
        assert_eq!(out_shards.len(), 2);
        // Unchanged Shard 0 MUST share the exact hardlink inode; Shard 1 MUST have a distinct new inode.
        assert_eq!(
            fs::metadata(&p0).unwrap().ino(),
            fs::metadata(&out_shards[0]).unwrap().ino(),
            "unchanged MXFP4 shard should be hardlinked"
        );
        assert_ne!(
            fs::metadata(&p1).unwrap().ino(),
            fs::metadata(&out_shards[1]).unwrap().ino(),
            "re-encoded Q8_0 dense shard must allocate a fresh inode"
        );

        let dst_model = GgufModelSet::open(&out_shards).unwrap();
        assert_eq!(
            dst_model.req_tensor("blk.0.ffn_gate_exps.weight").unwrap().as_bytes(),
            mxfp4_bytes.as_slice()
        );
        let q8_t = dst_model.req_tensor("blk.0.attn_q_b.weight").unwrap();
        assert_eq!(q8_t.desc.quant, QuantType::Q8_0);
        let deq = q8_t.dequantize_all_f32();
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&a, &b) in dense_f32_ref.iter().zip(deq.iter()) {
            dot += (a as f64) * (b as f64);
            na += (a as f64) * (a as f64);
            nb += (b as f64) * (b as f64);
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(cos > 0.9999, "Q8_0 dense cosine={cos}");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_phase_b_delta_merge_and_self_contained_harex() {
        let tmp = std::env::temp_dir().join(format!(
            "airig_dsv41_phase_b_merge_test_{}",
            std::process::id()
        ));
        let src_dir = tmp.join("src");
        let deltas_dir = tmp.join("deltas");
        let dst_dir = tmp.join("dst_harex");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&deltas_dir).unwrap();

        let n_embd = 256usize;
        let n_ff = 256usize;
        let n_exp = 3usize;
        let n_layer = 2usize;

        let mut meta = BTreeMap::new();
        meta.insert("general.architecture".into(), MetaValue::Str("deepseek41".into()));
        meta.insert("deepseek41.arex_sorted".into(), MetaValue::Bool(true));
        meta.insert("deepseek41.block_count".into(), MetaValue::U32(n_layer as u32));
        meta.insert("deepseek41.embedding_length".into(), MetaValue::U32(n_embd as u32));
        meta.insert("deepseek41.attention.head_count".into(), MetaValue::U32(4));
        meta.insert("deepseek41.expert_feed_forward_length".into(), MetaValue::U32(n_ff as u32));
        meta.insert("deepseek41.expert_count".into(), MetaValue::U32(n_exp as u32));
        meta.insert("deepseek41.expert_used_count".into(), MetaValue::U32(1));
        meta.insert(
            "deepseek41.attention.compress_ratios".into(),
            MetaValue::Array(vec![MetaValue::I32(0); n_layer]),
        );
        meta.insert("deepseek41.engram.token_map".into(), MetaValue::Array(vec![MetaValue::I32(0)]));

        let f32_bytes = |v: &[f32]| -> Vec<u8> {
            let mut b = Vec::with_capacity(v.len() * 4);
            for &x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            b
        };
        let quant_rows = |qt: QuantType, cols: usize, f32_all: &[f32]| -> Vec<u8> {
            let rows = f32_all.len() / cols;
            let rb = qt.row_bytes(cols);
            let mut out = vec![0u8; rows * rb];
            for r in 0..rows {
                quantize_row_with_imatrix(
                    qt,
                    &f32_all[r * cols..(r + 1) * cols],
                    None,
                    &mut out[r * rb..(r + 1) * rb],
                )
                .unwrap();
            }
            out
        };

        let base_gate_f32: Vec<f32> = (0..(n_embd * n_ff * n_exp))
            .map(|i| ((i as f32) * 0.031).sin() * 0.5)
            .collect();
        let base_mxfp4 = quant_rows(QuantType::MXFP4, n_embd, &base_gate_f32);
        let shexp_q8 = quant_rows(QuantType::Q8_0, n_embd, &vec![0.1f32; n_embd * n_ff]);

        let mut planned = Vec::new();
        let mut payloads: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        for l in 0..n_layer {
            for (nm, dims, qt, data) in [
                (
                    format!("blk.{l}.ffn_gate_inp.weight"),
                    vec![n_embd as u64, n_exp as u64],
                    QuantType::F32,
                    f32_bytes(&vec![0.25f32; n_embd * n_exp]),
                ),
                (
                    format!("blk.{l}.exp_probs_b.bias"),
                    vec![n_exp as u64],
                    QuantType::F32,
                    f32_bytes(&[0.1, 0.2, 0.3]),
                ),
                (
                    format!("blk.{l}.ffn_gate_shexp.weight"),
                    vec![n_embd as u64, n_ff as u64],
                    QuantType::Q8_0,
                    shexp_q8.clone(),
                ),
                (
                    format!("blk.{l}.ffn_up_shexp.weight"),
                    vec![n_embd as u64, n_ff as u64],
                    QuantType::Q8_0,
                    shexp_q8.clone(),
                ),
                (
                    format!("blk.{l}.ffn_down_shexp.weight"),
                    vec![n_ff as u64, n_embd as u64],
                    QuantType::Q8_0,
                    shexp_q8.clone(),
                ),
                (
                    format!("blk.{l}.ffn_gate_exps.weight"),
                    vec![n_embd as u64, n_ff as u64, n_exp as u64],
                    QuantType::MXFP4,
                    base_mxfp4.clone(),
                ),
                (
                    format!("blk.{l}.ffn_up_exps.weight"),
                    vec![n_embd as u64, n_ff as u64, n_exp as u64],
                    QuantType::MXFP4,
                    base_mxfp4.clone(),
                ),
                (
                    format!("blk.{l}.ffn_down_exps.weight"),
                    vec![n_ff as u64, n_embd as u64, n_exp as u64],
                    QuantType::MXFP4,
                    base_mxfp4.clone(),
                ),
            ] {
                planned.push(PlannedWriteTensor::new(&nm, dims, qt));
                payloads.insert(nm, data);
            }
        }
        let src_paths = write_gguf_shards_streaming(&src_dir, "synth", &meta, planned, 1 << 24, 32, |pt, w| {
            let b = &payloads[&pt.name];
            w.write_all(b).unwrap();
            Ok(b.len())
        })
        .unwrap();

        // Write a synthetic Phase B delta ONLY for layer 1 (`Pilot`-style window) where expert 1 becomes hottest!
        let k_lora = 2usize;
        let r = 4usize;
        let mut st_hdr = serde_json::Map::new();
        let mut st_data = Vec::<u8>::new();
        let mut push_f32 = |name: &str, shape: &[usize], vals: &[f32]| {
            let start = st_data.len();
            st_data.extend_from_slice(&f32_bytes(vals));
            let end = st_data.len();
            st_hdr.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        };
        let mut new_gi = vec![0.0f32; n_exp * n_embd];
        for e in 0..n_exp {
            for c in 0..n_embd {
                new_gi[e * n_embd + c] = (e + 10) as f32;
            }
        }
        push_f32("ffn_gate_inp.weight", &[n_exp, n_embd], &new_gi);
        push_f32("exp_probs_b.bias", &[n_exp], &[-0.5, 1.25, -0.1]);
        push_f32("ffn_gate_shexp.weight", &[n_ff, n_embd], &vec![0.4f32; n_ff * n_embd]);
        push_f32("ffn_up_shexp.weight", &[n_ff, n_embd], &vec![0.3f32; n_ff * n_embd]);
        push_f32("ffn_down_shexp.weight", &[n_embd, n_ff], &vec![0.2f32; n_embd * n_ff]);
        let mut lg_a = vec![0.0f32; k_lora * r * n_embd];
        let mut lg_b = vec![0.0f32; k_lora * n_ff * r];
        // Give expert 1 a distinct rank-1 LoRA boost `+0.5` across all entries
        for c in 0..n_embd {
            lg_a[(1 * r) * n_embd + c] = 1.0;
        }
        for row in 0..n_ff {
            lg_b[(1 * n_ff + row) * r] = 1.0;
        }
        push_f32("lora_gate_A", &[k_lora, r, n_embd], &lg_a);
        push_f32("lora_gate_B", &[k_lora, n_ff, r], &lg_b);
        push_f32("lora_up_A", &[k_lora, r, n_embd], &vec![0.0; k_lora * r * n_embd]);
        push_f32("lora_up_B", &[k_lora, n_ff, r], &vec![0.0; k_lora * n_ff * r]);
        push_f32("lora_down_A", &[k_lora, r, n_ff], &vec![0.0; k_lora * r * n_ff]);
        push_f32("lora_down_B", &[k_lora, n_embd, r], &vec![0.0; k_lora * n_embd * r]);
        push_f32("lora_scale", &[1], &[0.5]);
        // Hit counts make expert 1 hottest (`900`), then expert 2 (`50`), then expert 0 (`10`) -> post_order = [1, 2, 0]
        push_f32("expert_hit_counts", &[n_exp], &[10.0, 900.0, 50.0]);

        let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(st_hdr)).unwrap();
        let mut st_file = Vec::with_capacity(8 + hdr_bytes.len() + st_data.len());
        st_file.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        st_file.extend_from_slice(&hdr_bytes);
        st_file.extend_from_slice(&st_data);
        fs::write(deltas_dir.join("layer_01_delta.safetensors"), &st_file).unwrap();

        let src_model = GgufModelSet::open(&src_paths).unwrap();
        let hp = DeepSeekV41HyperParams::from_gguf(&src_model).unwrap();
        execute_phase_b_merge(
            &src_model,
            &src_paths,
            &hp,
            &deltas_dir,
            None,
            None,
            None,
            2, // emit 2 hot MXFP4 experts/layer (`ffn_*_exps_hot.weight`)
            false,
            Some(&dst_dir),
            1,
            false,
        )
        .unwrap();

        let out_shards = discover_input_shards(dst_dir.to_str().unwrap()).unwrap();
        let merged = GgufModelSet::open(&out_shards).unwrap();
        // Verify hot companion tensor exists with `dims = [256, 256, 2]` in `MXFP4`
        let l1_hot = merged.req_tensor("blk.1.ffn_gate_exps_hot.weight").unwrap();
        assert_eq!(l1_hot.desc.quant, QuantType::MXFP4);
        assert_eq!(l1_hot.desc.dims, vec![n_embd as u64, n_ff as u64, 2]);
        // Verify layer 1 biases preserved exact intra-layer `[0..k_lora)` tier alignment `[-0.5, 1.25, -0.1]`
        // (never evicting LoRA-healed expert 0 out of `exps_hot.weight` behind un-LoRA'd expert 2!)
        let l1_b = f32_from_tensor_bytes(&merged.req_tensor("blk.1.exp_probs_b.bias").unwrap());
        assert_eq!(l1_b, vec![-0.5, 1.25, -0.1]);
        // Verify layer 1 expert 1 (`hot_deq[1]`) absorbed the `+0.5` LoRA shift while expert 0 stayed untouched!
        let src_deq = src_model
            .req_tensor("blk.1.ffn_gate_exps.weight")
            .unwrap()
            .dequantize_all_f32();
        let hot_deq = l1_hot.dequantize_all_f32();
        let exp_elems = n_embd * n_ff;
        let orig_e0_mean: f32 =
            src_deq[0..exp_elems].iter().sum::<f32>() / (exp_elems as f32);
        let merged_e0_mean: f32 =
            hot_deq[0..exp_elems].iter().sum::<f32>() / (exp_elems as f32);
        assert!(
            (merged_e0_mean - orig_e0_mean).abs() < 0.02,
            "Untouched hot expert 0 drifted: orig={orig_e0_mean} merged={merged_e0_mean}"
        );
        let orig_e1_mean: f32 =
            src_deq[exp_elems..2 * exp_elems].iter().sum::<f32>() / (exp_elems as f32);
        let merged_e1_mean: f32 =
            hot_deq[exp_elems..2 * exp_elems].iter().sum::<f32>() / (exp_elems as f32);
        assert!(
            (merged_e1_mean - (orig_e1_mean + 0.5)).abs() < 0.08,
            "LoRA fold mismatch: orig_e1_mean={orig_e1_mean} merged_e1_mean={merged_e1_mean}"
        );
        // Verify untouched layer 0 biases stayed `[0.1, 0.2, 0.3]`
        let l0_b = f32_from_tensor_bytes(&merged.req_tensor("blk.0.exp_probs_b.bias").unwrap());
        assert_eq!(l0_b, vec![0.1, 0.2, 0.3]);

        let _ = fs::remove_dir_all(&tmp);
    }
}
