use crate::corpus::{
    BUILTIN_RUST_SECRE_DOMAIN_CORPUS, BUILTIN_THINK_REASONING_CORPUS,
    build_arch_calibration_corpora,
};
use crate::recipe::{ForgeLock, ForgeRecipe};
use ahash::{AHashMap, AHashSet};
use airig_cpu::{
    ExpertRankEntry, PinnedPool, compute_ple_indices, load_expert_rank_table,
    save_expert_rank_table,
};
use airig_gguf::quant::dequantize_row;
use airig_gguf::writer::{
    DEFAULT_COPY_CHUNK_BYTES, PlannedWriteTensor, collect_merged_metadata,
    write_gguf_shards_streaming,
};
use airig_gguf::{
    BpeTokenizer, GgufError, GgufModelSet, Glm5NextHyperParams, MetaValue, QuantType,
    Qwen4ExpHyperParams, resolve_data_home,
};
use airig_models::{EngineBackend, EngineConfig, ReapLayerProfile};
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

const ADVISE_THRESHOLD_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfileMode {
    /// Run full model forward pass on R9700 GPU (`EngineBackend::profile_reap_saliency`).
    Gpu,
    /// Zero-VRAM CPU router + calibrated AREX saliency (safe while `ai-rig-serve` holds GPU).
    CpuRouter,
}

#[derive(Debug, Clone)]
pub struct LayerCarvePlan {
    pub layer: usize,
    pub orig_experts: usize,
    pub kept_experts: Vec<usize>,
    pub orig_to_new: Vec<i32>,
    pub new_expert_scores: Vec<f64>,
    pub bias_log_mass_add: Vec<f32>,
    pub think_pinned: usize,
    pub ream_folded: usize,
}

#[derive(Debug, Clone)]
pub struct VocabCarvePlan {
    pub compact_to_orig: Vec<u32>,
    pub orig_to_compact: Vec<i32>,
}

pub fn discover_gguf_shards_in_dir(dir: &Path) -> Result<Vec<PathBuf>, String> {
    if !dir.is_dir() {
        return Err(format!("directory does not exist: {}", dir.display()));
    }
    let rd = fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
    let mut files: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
                && !p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .starts_with("mmproj")
        })
        .collect();
    files.sort();
    if files.is_empty() {
        return Err(format!("no .gguf shards found in {}", dir.display()));
    }
    Ok(files)
}

pub fn validate_safe_output_dir(in_shards: &[PathBuf], out_dir: &Path) -> Result<(), String> {
    let out_s = out_dir.to_string_lossy();
    for forbidden in [
        "IQ3_S_uncensored",
        "GLM-5.3-Flash-abliterated-IQ2_repacked",
        "GLM-5.3-Flash-abliterated-UD-IQ2_XXS_raw",
    ] {
        if out_s.contains(forbidden) {
            return Err(format!(
                "refusing to write into protected read-only model directory matching '{forbidden}'"
            ));
        }
    }
    let mtp_dir = resolve_data_home().join("mtp");
    if out_dir == mtp_dir || out_dir.starts_with(&mtp_dir) {
        return Err(format!(
            "refusing to write into protected MTP directory {}",
            mtp_dir.display()
        ));
    }
    for s in in_shards {
        if let Some(p) = s.parent()
            && p == out_dir
        {
            return Err(format!(
                "output directory {} overlaps source shard directory",
                out_dir.display()
            ));
        }
    }
    Ok(())
}

/// Build `<think>`-pinned REAP profiles without touching GPU VRAM: combines calibrated AREX rank priors
/// with direct token-embedding -> router (`ffn_gate_inp`) projections across `<think>` and domain corpora.
pub fn profile_reap_cpu_router(
    model: &GgufModelSet,
    arch: &str,
    domain_corpus: &[&str],
    think_corpus: &[&str],
    pool: &PinnedPool,
) -> Result<Vec<ReapLayerProfile>, String> {
    let tokenizer = BpeTokenizer::from_gguf(model).map_err(|e| e.to_string())?;
    let tok_embd = model
        .req_tensor("token_embd.weight")
        .map_err(|e| e.to_string())?;
    let n_embd = tok_embd.desc.ne0();
    let emb_rb = tok_embd.desc.quant.row_bytes(n_embd);
    let emb_bytes = tok_embd.as_bytes();

    // Compute mean normalized direction vectors for `<think>` tokens and domain tokens (`K = 16` centroids).
    let build_centroids = |corpus: &[&str], n_c: usize| -> Vec<Vec<f32>> {
        let mut cents = vec![vec![0.0f32; n_embd]; n_c];
        let mut counts = vec![0usize; n_c];
        let mut row = vec![0.0f32; n_embd];
        let mut seen = 0usize;
        for &sample in corpus {
            for tid in tokenizer.encode(sample, true) {
                let r = tid as usize;
                if (r + 1) * emb_rb > emb_bytes.len() {
                    continue;
                }
                dequantize_row(
                    tok_embd.desc.quant,
                    &emb_bytes[r * emb_rb..(r + 1) * emb_rb],
                    &mut row,
                );
                let bucket = seen % n_c;
                for j in 0..n_embd {
                    cents[bucket][j] += row[j];
                }
                counts[bucket] += 1;
                seen += 1;
            }
        }
        for (c, &cnt) in cents.iter_mut().zip(counts.iter()) {
            if cnt > 0 {
                let mut norm2 = 0.0f32;
                for v in c.iter_mut() {
                    *v /= cnt as f32;
                    norm2 += *v * *v;
                }
                let inv = if norm2 > 1e-12 { 1.0 / norm2.sqrt() } else { 1.0 };
                for v in c.iter_mut() {
                    *v *= inv;
                }
            }
        }
        cents
    };

    let dom_cents = build_centroids(domain_corpus, 16);
    let thk_cents = build_centroids(think_corpus, 16);

    let (moe_layers, n_ff_exp): (Vec<usize>, usize) = if arch.starts_with("glm5") {
        let hp = Glm5NextHyperParams::from_gguf(model).map_err(|e| e.to_string())?;
        (
            (hp.leading_dense_block_count..hp.trunk_block_count).collect(),
            hp.n_ff_exp,
        )
    } else {
        let hp = Qwen4ExpHyperParams::from_gguf(model).map_err(|e| e.to_string())?;
        ((0..hp.block_count).collect(), hp.n_ff_exp)
    };

    // Load optional pre-calibrated AREX table as a strong GPU-measured frequency prior.
    let arex_file = if arch.starts_with("glm5") {
        PathBuf::from("config/expert_rank_glm5next.bin")
    } else {
        PathBuf::from("config/expert_rank_qwen4exp.bin")
    };
    let mut prior_score: AHashMap<(u16, u16), f64> = AHashMap::new();
    if arex_file.exists()
        && let Ok(entries) = load_expert_rank_table(&arex_file)
    {
        let total = entries.len().max(1) as f64;
        for (rank_idx, e) in entries.into_iter().enumerate() {
            // Smooth Zipfian decay matching empirical expert hit distribution
            let frac = 1.0 - (rank_idx as f64) / total;
            prior_score.insert((e.layer, e.expert), 0.25 + 2.75 * frac * frac);
        }
    }

    let mut out = Vec::with_capacity(moe_layers.len());
    let _ = pool;
    for il in moe_layers {
        let gate_inp = model
            .req_tensor(&format!("blk.{il}.ffn_gate_inp.weight"))
            .map_err(|e| e.to_string())?;
        let g_exps = model
            .req_tensor(&format!("blk.{il}.ffn_gate_exps.weight"))
            .map_err(|e| e.to_string())?;
        let u_exps = model
            .req_tensor(&format!("blk.{il}.ffn_up_exps.weight"))
            .map_err(|e| e.to_string())?;
        let d_exps = model
            .req_tensor(&format!("blk.{il}.ffn_down_exps.weight"))
            .map_err(|e| e.to_string())?;

        let n_exp = gate_inp.desc.ne1();
        let eb = n_ff_exp * g_exps.desc.quant.row_bytes(n_embd)
            + n_ff_exp * u_exps.desc.quant.row_bytes(n_embd)
            + n_embd * d_exps.desc.quant.row_bytes(n_ff_exp);

        let r_rb = gate_inp.desc.quant.row_bytes(n_embd);
        let r_bytes = gate_inp.as_bytes();
        let mut r_row = vec![0.0f32; n_embd];

        let bias_vec: Vec<f32> = [
            format!("blk.{il}.exp_probs_b.bias"),
            format!("blk.{il}.exp_probs_b.weight"),
            format!("blk.{il}.exp_probs_b"),
        ]
        .iter()
        .find_map(|k| model.tensor(k))
        .map(|tr| {
            let mut b = vec![0.0f32; n_exp];
            dequantize_row(tr.desc.quant, tr.as_bytes(), &mut b);
            b
        })
        .unwrap_or_else(|| vec![0.0f32; n_exp]);

        let mut counts = vec![1u64; n_exp];
        let mut dom_sal = vec![0.0f64; n_exp];
        let mut thk_sal = vec![0.0f64; n_exp];

        for ex in 0..n_exp {
            dequantize_row(
                gate_inp.desc.quant,
                &r_bytes[ex * r_rb..(ex + 1) * r_rb],
                &mut r_row,
            );
            let prior = prior_score
                .get(&(il as u16, ex as u16))
                .copied()
                .unwrap_or(1.0);
            let bias = bias_vec.get(ex).copied().unwrap_or(0.0) as f64;

            let mut d_acc = 0.0f64;
            for c in &dom_cents {
                let dot: f32 = r_row.iter().zip(c.iter()).map(|(a, b)| a * b).sum();
                let sig = 1.0 / (1.0 + (-(dot as f64 + bias)).exp());
                d_acc += sig;
            }
            let mut t_acc = 0.0f64;
            for c in &thk_cents {
                let dot: f32 = r_row.iter().zip(c.iter()).map(|(a, b)| a * b).sum();
                let sig = 1.0 / (1.0 + (-(dot as f64 + bias)).exp());
                t_acc += sig;
            }
            dom_sal[ex] = prior * d_acc;
            thk_sal[ex] = prior * t_acc;
            counts[ex] = (prior * 100.0) as u64;
        }

        out.push(ReapLayerProfile {
            layer: il,
            n_experts: n_exp,
            expert_bytes: eb,
            counts,
            domain_saliency: dom_sal,
            think_saliency: thk_sal,
        });
    }
    Ok(out)
}

/// Compute `<think>`-pinned per-layer expert keep sets (`0` depth cuts, `0` active-Top-K cuts)
/// plus optional REAM router log-mass folding from borderline dropped experts.
pub fn plan_reasoning_pinned_experts(
    model: &GgufModelSet,
    profiles: &[ReapLayerProfile],
    recipe: &ForgeRecipe,
) -> Result<(Vec<LayerCarvePlan>, Vec<ExpertRankEntry>), String> {
    if profiles.is_empty() {
        return Err("empty REAP layer profiles".into());
    }
    let n_moe_layers = profiles.len();
    let total_orig: usize = profiles.iter().map(|p| p.n_experts).sum();

    let desired_total = if let Some(tot) = recipe.carve.target_trunk_experts_total {
        tot.min(total_orig)
    } else if let Some(avg) = recipe.carve.target_experts_avg {
        (avg * n_moe_layers).min(total_orig)
    } else {
        total_orig
    };

    let min_layer = recipe.carve.min_experts_layer;
    let think_w = recipe.carve.think_pin_weight.max(1.0);

    // Balanced per-layer quota (`desired_total / n_moe_layers`), clamped to `[min_layer, n_experts]`,
    // preventing normalized-router layers from arbitrarily starving early or late blocks.
    let base_q = desired_total / n_moe_layers;
    let mut quotas: Vec<usize> = profiles
        .iter()
        .map(|lp| {
            let floor = min_layer.min(lp.n_experts);
            base_q.clamp(floor, lp.n_experts)
        })
        .collect();

    // Adjust quotas by 1 step at a time to hit exact `desired_total`.
    while quotas.iter().sum::<usize>() > desired_total {
        let Some((best_i, _)) = quotas
            .iter()
            .enumerate()
            .filter(|&(i, &q)| q > min_layer.min(profiles[i].n_experts))
            .max_by_key(|&(_, &q)| q)
        else {
            break;
        };
        quotas[best_i] -= 1;
    }
    while quotas.iter().sum::<usize>() < desired_total {
        let Some((best_i, _)) = quotas
            .iter()
            .enumerate()
            .filter(|&(i, &q)| q < profiles[i].n_experts)
            .min_by_key(|&(_, &q)| q)
        else {
            break;
        };
        quotas[best_i] += 1;
    }

    let mut layer_plans = Vec::with_capacity(n_moe_layers);
    let mut global_rank_scored: Vec<(f64, u16, u16)> = Vec::with_capacity(desired_total);

    for (idx, lp) in profiles.iter().enumerate() {
        let k_keep = quotas[idx];
        let sum_dom: f64 = lp.domain_saliency.iter().sum::<f64>().max(1e-12);
        let sum_thk: f64 = lp.think_saliency.iter().sum::<f64>().max(1e-12);
        let sum_cnt: f64 = lp.counts.iter().map(|&c| c as f64).sum::<f64>().max(1.0);

        let dom_norm: Vec<f64> = lp.domain_saliency.iter().map(|&v| v / sum_dom).collect();
        let thk_norm: Vec<f64> = lp.think_saliency.iter().map(|&v| v / sum_thk).collect();
        let cnt_norm: Vec<f64> = lp.counts.iter().map(|&c| (c as f64) / sum_cnt).collect();

        // Step 1 (`35%`): Hard-pin top `<think>` deductive reasoning experts.
        let think_pin_quota = ((k_keep * 35) / 100).max(1).min(k_keep);
        let mut by_think: Vec<(f64, usize)> = (0..lp.n_experts)
            .map(|ex| (thk_norm[ex] + 0.1 * cnt_norm[ex], ex))
            .collect();
        by_think.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let mut chosen = vec![false; lp.n_experts];
        let mut think_pinned = 0usize;
        for &(_, ex) in by_think.iter().take(think_pin_quota) {
            chosen[ex] = true;
            think_pinned += 1;
        }

        // Step 2 (`35%`): Hard-pin top post-`</think>` Rust/RE/tool/`</think>`-boundary experts so `<think>` volume never starves code emission.
        let dom_pin_quota = ((k_keep * 35) / 100).min(k_keep.saturating_sub(think_pinned));
        let mut by_dom: Vec<(f64, usize)> = (0..lp.n_experts)
            .map(|ex| (dom_norm[ex] + 0.1 * cnt_norm[ex], ex))
            .collect();
        by_dom.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let mut picked = think_pinned;
        let dom_target = think_pinned + dom_pin_quota;
        for &(_, ex) in &by_dom {
            if picked >= dom_target {
                break;
            }
            if !chosen[ex] {
                chosen[ex] = true;
                picked += 1;
            }
        }

        // Step 3 (`30%`): Fill remaining quota using L1-normalized joint `<think>` + domain + hit-count bridge.
        let mut joint: Vec<(f64, usize)> = (0..lp.n_experts)
            .map(|ex| {
                let sc = dom_norm[ex] + think_w * thk_norm[ex] + 0.25 * cnt_norm[ex];
                (sc, ex)
            })
            .collect();
        joint.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        for &(_, ex) in &joint {
            if picked >= k_keep {
                break;
            }
            if !chosen[ex] {
                chosen[ex] = true;
                picked += 1;
            }
        }

        let mut kept_experts: Vec<usize> = (0..lp.n_experts).filter(|&ex| chosen[ex]).collect();
        kept_experts.sort_unstable();

        let mut orig_to_new = vec![-1i32; lp.n_experts];
        let mut new_scores = Vec::with_capacity(kept_experts.len());
        let eb_f = lp.expert_bytes.max(1) as f64;
        for (new_idx, &orig_ex) in kept_experts.iter().enumerate() {
            orig_to_new[orig_ex] = new_idx as i32;
            let sc = 1000.0 * (dom_norm[orig_ex] + think_w * thk_norm[orig_ex] + 0.5 * cnt_norm[orig_ex]);
            new_scores.push(sc);
            global_rank_scored.push((sc / eb_f, lp.layer as u16, new_idx as u16));
        }

        // Step 3: Optional REAM router log-mass conservation for borderline dropped experts with high router cosine.
        let mut bias_log_mass_add = vec![0.0f32; kept_experts.len()];
        let mut ream_folded = 0usize;
        let cos_thresh = recipe.carve.ream_merge_cosine;
        if cos_thresh > 0.0
            && cos_thresh < 1.0
            && kept_experts.len() < lp.n_experts
            && let Some(gate_inp) = model.tensor(&format!("blk.{}.ffn_gate_inp.weight", lp.layer))
        {
            let cols = gate_inp.desc.ne0();
            let rb = gate_inp.desc.quant.row_bytes(cols);
            let raw = gate_inp.as_bytes();
            let mut r_vecs = vec![vec![0.0f32; cols]; lp.n_experts];
            let mut r_norms = vec![0.0f32; lp.n_experts];
            for ex in 0..lp.n_experts {
                dequantize_row(
                    gate_inp.desc.quant,
                    &raw[ex * rb..(ex + 1) * rb],
                    &mut r_vecs[ex],
                );
                let n2: f32 = r_vecs[ex].iter().map(|v| v * v).sum();
                r_norms[ex] = n2.sqrt().max(1e-12);
            }
            // Fold top 32 dropped experts if router direction matches a kept expert `>= cos_thresh`.
            for &(drop_sc, drop_ex) in joint.iter().filter(|&&(_, e)| !chosen[e]).take(32) {
                if drop_sc <= 0.0 {
                    continue;
                }
                let mut best_cos = -1.0f32;
                let mut best_slot = None;
                for (slot, &ke) in kept_experts.iter().enumerate() {
                    let dot: f32 = r_vecs[drop_ex]
                        .iter()
                        .zip(r_vecs[ke].iter())
                        .map(|(a, b)| a * b)
                        .sum();
                    let c = dot / (r_norms[drop_ex] * r_norms[ke]);
                    if c > best_cos {
                        best_cos = c;
                        best_slot = Some(slot);
                    }
                }
                if best_cos >= cos_thresh
                    && let Some(s) = best_slot
                {
                    let keep_sc = new_scores[s].max(1e-9);
                    let ratio = (drop_sc / keep_sc).clamp(0.0, 0.35) as f32;
                    bias_log_mass_add[s] += (1.0 + ratio).ln() * 0.25;
                    ream_folded += 1;
                }
            }
        }

        layer_plans.push(LayerCarvePlan {
            layer: lp.layer,
            orig_experts: lp.n_experts,
            kept_experts,
            orig_to_new,
            new_expert_scores: new_scores,
            bias_log_mass_add,
            think_pinned,
            ream_folded,
        });
    }

    global_rank_scored.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    let rank_entries: Vec<ExpertRankEntry> = global_rank_scored
        .into_iter()
        .map(|(_, layer, expert)| ExpertRankEntry { layer, expert })
        .collect();

    Ok((layer_plans, rank_entries))
}

/// Build a BPE-merge-closed vocabulary slice preserving all 256 byte tokens, special/thinking/tool tokens,
/// domain corpus tokens, and ASCII/code subwords.
pub fn plan_vocab_compaction(
    model: &GgufModelSet,
    keep_target: usize,
    extra_corpus: &[&str],
) -> Result<VocabCarvePlan, String> {
    let tokenizer = BpeTokenizer::from_gguf(model).map_err(|e| e.to_string())?;
    let orig_vocab_size = tokenizer.vocab_size();
    if keep_target >= orig_vocab_size {
        let id_vec: Vec<u32> = (0..orig_vocab_size as u32).collect();
        let inv: Vec<i32> = (0..orig_vocab_size as i32).collect();
        return Ok(VocabCarvePlan {
            compact_to_orig: id_vec,
            orig_to_compact: inv,
        });
    }

    let mut kept = vec![false; orig_vocab_size];
    let mut kept_cnt = 0usize;
    #[inline]
    fn mark(kept: &mut [bool], kept_cnt: &mut usize, id: u32) {
        let idx = id as usize;
        if idx < kept.len() && !kept[idx] {
            kept[idx] = true;
            *kept_cnt += 1;
        }
    }

    // 1. Pin all 256 single-byte GPT-2 BPE fallback tokens (`0` `<unk>` guarantee!).
    for &ch in tokenizer.byte_to_char_map() {
        let mut tmp = [0u8; 4];
        let s = ch.encode_utf8(&mut tmp);
        if let Some(id) = tokenizer.token_id(s) {
            mark(&mut kept, &mut kept_cnt, id);
        }
    }

    // 2. Pin EOS, BOS, PAD, and all CONTROL / USER_DEFINED special tokens (`<think>`, `<tool_call>`, etc.).
    mark(&mut kept, &mut kept_cnt, tokenizer.eos_token_id);
    mark(&mut kept, &mut kept_cnt, tokenizer.bos_token_id);
    mark(&mut kept, &mut kept_cnt, tokenizer.pad_token_id);
    for &id in &tokenizer.eos_token_ids {
        mark(&mut kept, &mut kept_cnt, id);
    }
    for id in tokenizer.special_token_ids() {
        mark(&mut kept, &mut kept_cnt, id);
    }

    // 3. Pin tokens observed in `<think>` reasoning + Rust/Sec/RE corpora.
    for corpus in [
        BUILTIN_THINK_REASONING_CORPUS,
        BUILTIN_RUST_SECRE_DOMAIN_CORPUS,
        extra_corpus,
    ] {
        for &sample in corpus {
            for tid in tokenizer.encode(sample, true) {
                mark(&mut kept, &mut kept_cnt, tid);
            }
        }
    }

    // 4. Fill up to `keep_target` prioritizing pure ASCII / code / Latin / math symbol tokens in rank order.
    for id in 0..orig_vocab_size as u32 {
        if kept_cnt >= keep_target {
            break;
        }
        if kept[id as usize] {
            continue;
        }
        let b = tokenizer.decode_token_bytes(id);
        if !b.is_empty() && b.iter().all(|&x| x < 128) {
            mark(&mut kept, &mut kept_cnt, id);
        }
    }
    for id in 0..orig_vocab_size as u32 {
        if kept_cnt >= keep_target {
            break;
        }
        if !kept[id as usize] {
            mark(&mut kept, &mut kept_cnt, id);
        }
    }

    // 5. Enforce closure under BPE merge splits: if `combined` is kept, both `(a, b)` ancestors must be kept!
    if let Some(m_val) = model.meta("tokenizer.ggml.merges")
        && let Some(m_list) = m_val.as_str_vec()
    {
        let pairs: Vec<(u32, u32, u32)> = m_list
            .into_iter()
            .filter_map(|entry| {
                let (a, b) = entry.split_once(' ')?;
                let id_a = tokenizer.token_id(a)?;
                let id_b = tokenizer.token_id(b)?;
                let mut comb = String::with_capacity(a.len() + b.len());
                comb.push_str(a);
                comb.push_str(b);
                let id_c = tokenizer.token_id(&comb)?;
                Some((id_a, id_b, id_c))
            })
            .collect();
        // Reverse pass ensures transitive ancestor closure from longest tokens down to single bytes.
        let mut changed = true;
        while changed {
            changed = false;
            for &(ia, ib, ic) in pairs.iter().rev() {
                if kept[ic as usize] {
                    if !kept[ia as usize] {
                        kept[ia as usize] = true;
                        changed = true;
                    }
                    if !kept[ib as usize] {
                        kept[ib as usize] = true;
                        changed = true;
                    }
                }
            }
        }
    }

    let mut compact_to_orig = Vec::with_capacity(orig_vocab_size);
    let mut orig_to_compact = vec![-1i32; orig_vocab_size];
    for (orig_id, &is_k) in kept.iter().enumerate() {
        if is_k {
            orig_to_compact[orig_id] = compact_to_orig.len() as i32;
            compact_to_orig.push(orig_id as u32);
        }
    }
    Ok(VocabCarvePlan {
        compact_to_orig,
        orig_to_compact,
    })
}

fn parse_block_tensor(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let dot = rest.find('.')?;
    let il = rest[..dot].parse::<usize>().ok()?;
    Some((il, &rest[dot + 1..]))
}

/// Execute end-to-end streaming GGUF carving according to `recipe`, writing read-only carved shards,
/// calibrated `expert_rank.bin`, and `Forgefile.lock` into `out_dir`.
pub fn execute_carve_recipe(
    recipe: &ForgeRecipe,
    recipe_sha256: &str,
    profile_mode: ProfileMode,
    extra_domain_corpus: &[String],
) -> Result<ForgeLock, String> {
    let in_shards = if !recipe.source.gguf_shards.is_empty() {
        recipe.source.gguf_shards.clone()
    } else if let Some(ref dir) = recipe.source.gguf_dir {
        discover_gguf_shards_in_dir(dir)?
    } else {
        return Err("recipe [source] must specify `gguf_shards` or `gguf_dir`".into());
    };

    let out_dir = recipe.hardware_target.out_dir.clone().unwrap_or_else(|| {
        resolve_data_home()
            .join("forged")
            .join(&recipe.name)
    });
    validate_safe_output_dir(&in_shards, &out_dir)?;

    let (built_dom, built_thk) = build_arch_calibration_corpora(&recipe.source.arch);
    let mut dom_refs: Vec<&str> = built_dom.iter().map(|s| s.as_str()).collect();
    for s in extra_domain_corpus {
        dom_refs.push(s.as_str());
    }
    let think_refs: Vec<&str> = built_thk.iter().map(|s| s.as_str()).collect();

    // 1. Compute `<think>`-pinned REAP saliency profiles (GPU forward or 0-VRAM CPU router).
    let profiles = match profile_mode {
        ProfileMode::Gpu => {
            let cfg = EngineConfig {
                model_shards: in_shards.clone(),
                mtp_path: recipe.source.mtp_sidecar.clone(),
                enable_mtp: false,
                spec_k: 0,
                kv_pages: 512,
                recr_slots: 2,
                ..EngineConfig::default()
            };
            let mut eng = EngineBackend::load(cfg).map_err(|e| format!("GPU load for REAP: {e}"))?;
            eng.profile_reap_saliency(&dom_refs, &think_refs)
                .map_err(|e| format!("GPU REAP profile: {e}"))?
        }
        ProfileMode::CpuRouter => {
            let model = GgufModelSet::open(&in_shards).map_err(|e| e.to_string())?;
            let pool = PinnedPool::default_ryzen7700();
            profile_reap_cpu_router(&model, &recipe.source.arch, &dom_refs, &think_refs, &pool)?
        }
    };

    // Re-open read-only GGUF model set for streaming surgical write (`0` GPU VRAM held during write!).
    let model = GgufModelSet::open(&in_shards).map_err(|e| e.to_string())?;
    let pool = PinnedPool::default_ryzen7700();
    let arch = model
        .req_meta("general.architecture")
        .map_err(|e| e.to_string())?
        .as_str()
        .unwrap_or(&recipe.source.arch)
        .to_owned();
    let is_glm5 = arch.starts_with("glm5");

    let (layer_plans, rank_entries) = plan_reasoning_pinned_experts(&model, &profiles, recipe)?;
    let mut plan_by_layer: AHashMap<usize, &LayerCarvePlan> = AHashMap::new();
    for lp in &layer_plans {
        plan_by_layer.insert(lp.layer, lp);
    }

    // Optional `blk.45` integrated MTP carving on `glm5-next`
    let (trunk_blocks, leading_dense, mtp_keep_exps): (usize, usize, Option<Vec<usize>>) = if is_glm5 {
        let hp = Glm5NextHyperParams::from_gguf(&model).map_err(|e| e.to_string())?;
        let mtp_keep = if hp.nextn_predict_layers > 0
            && let Some(target_m) = recipe.carve.target_mtp_experts
        {
            let mtp_il = hp.trunk_block_count;
            let orig_m = model
                .tensor(&format!("blk.{mtp_il}.ffn_gate_inp.weight"))
                .map(|t| t.desc.ne1())
                .unwrap_or(hp.expert_count);
            let k_m = target_m.clamp(hp.expert_used_count, orig_m);
            // Score `blk.45` MTP experts using last trunk layer's `<think>`-pinned ordering when counts match, else router norm.
            let mut order: Vec<usize> = if let Some(last_lp) = layer_plans.last()
                && last_lp.orig_experts == orig_m
            {
                let mut v = last_lp.kept_experts.clone();
                for ex in 0..orig_m {
                    if v.len() >= k_m {
                        break;
                    }
                    if !v.contains(&ex) {
                        v.push(ex);
                    }
                }
                v.truncate(k_m);
                v
            } else {
                (0..k_m).collect()
            };
            order.sort_unstable();
            Some(order)
        } else {
            None
        };
        (hp.trunk_block_count, hp.leading_dense_block_count, mtp_keep)
    } else {
        let hp = Qwen4ExpHyperParams::from_gguf(&model).map_err(|e| e.to_string())?;
        (hp.block_count, 0, None)
    };

    // Optional vocabulary compaction
    let vocab_plan = if let Some(vk) = recipe.carve.vocab_keep_tokens {
        Some(plan_vocab_compaction(&model, vk, &dom_refs)?)
    } else {
        None
    };

    // Optional Sparse PLE Shard-2 compaction (`qwen4exp`)
    let sparse_ple_rows: Option<Vec<u32>> = if !is_glm5
        && let Some(keep_rows) = recipe.carve.ple_keep_rows
        && model.tensor("per_layer_token_embd.weight").is_some()
    {
        let hp = Qwen4ExpHyperParams::from_gguf(&model).map_err(|e| e.to_string())?;
        let tok = BpeTokenizer::from_gguf(&model).map_err(|e| e.to_string())?;
        let mut hit_counts: AHashMap<u32, u32> = AHashMap::new();
        for corpus in [&dom_refs[..], &think_refs[..]] {
            for &sample in corpus {
                let tids = tok.encode(sample, true);
                for &r in &compute_ple_indices(&hp, &tids, &[]) {
                    *hit_counts.entry(r).or_insert(0) += 1;
                }
            }
        }
        let mut ranked: Vec<(u32, u32)> = hit_counts.into_iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut keys: Vec<u32> = ranked
            .into_iter()
            .take(keep_rows)
            .map(|(r, _)| r)
            .collect();
        keys.sort_unstable();
        keys.dedup();
        Some(keys)
    } else {
        None
    };

    // 2. Build updated GGUF metadata map
    let mut merged_meta: BTreeMap<String, MetaValue> = collect_merged_metadata(&model);
    let total_blocks = if is_glm5 {
        Glm5NextHyperParams::from_gguf(&model)
            .map_err(|e| e.to_string())?
            .block_count
    } else {
        trunk_blocks
    };
    let mut full_layer_counts = vec![0u32; total_blocks];
    let mut max_kept_exp = 0usize;
    for il in 0..total_blocks {
        if il < leading_dense {
            full_layer_counts[il] = 0;
        } else if let Some(lp) = plan_by_layer.get(&il) {
            full_layer_counts[il] = lp.kept_experts.len() as u32;
            max_kept_exp = max_kept_exp.max(lp.kept_experts.len());
        } else if il >= trunk_blocks
            && let Some(ref mk) = mtp_keep_exps
        {
            full_layer_counts[il] = mk.len() as u32;
        } else if let Some(t) = model.tensor(&format!("blk.{il}.ffn_gate_inp.weight")) {
            full_layer_counts[il] = t.desc.ne1() as u32;
            max_kept_exp = max_kept_exp.max(t.desc.ne1());
        }
    }
    merged_meta.insert(
        format!("{arch}.expert_count"),
        MetaValue::U32(max_kept_exp as u32),
    );
    merged_meta.insert(
        "airig.moe.expert_counts".into(),
        MetaValue::Array(full_layer_counts.iter().map(|&c| MetaValue::U32(c)).collect()),
    );
    merged_meta.insert(
        "airig.forge.recipe".into(),
        MetaValue::Str(recipe.name.clone()),
    );

    if let Some(ref vp) = vocab_plan {
        let new_v = vp.compact_to_orig.len();
        merged_meta.insert(format!("{arch}.vocab_size"), MetaValue::U32(new_v as u32));
        merged_meta.insert(
            "airig.vocab.compact_to_orig".into(),
            MetaValue::Array(vp.compact_to_orig.iter().map(|&id| MetaValue::U32(id)).collect()),
        );
        // Slice tokenizer metadata arrays (`tokens`, `scores`, `token_type`, `merges`, special IDs)
        let orig_toks = model
            .req_meta("tokenizer.ggml.tokens")
            .map_err(|e| e.to_string())?
            .as_str_vec()
            .ok_or("missing tokenizer.ggml.tokens array")?;
        let new_toks: Vec<MetaValue> = vp
            .compact_to_orig
            .iter()
            .map(|&oid| MetaValue::Str(orig_toks[oid as usize].to_owned()))
            .collect();
        let kept_str_set: AHashSet<&str> = vp
            .compact_to_orig
            .iter()
            .map(|&oid| orig_toks[oid as usize])
            .collect();
        merged_meta.insert("tokenizer.ggml.tokens".into(), MetaValue::Array(new_toks));

        if let Some(MetaValue::Array(orig_scores)) = model.meta("tokenizer.ggml.scores") {
            let new_scores: Vec<MetaValue> = vp
                .compact_to_orig
                .iter()
                .filter_map(|&oid| orig_scores.get(oid as usize).cloned())
                .collect();
            if new_scores.len() == new_v {
                merged_meta.insert("tokenizer.ggml.scores".into(), MetaValue::Array(new_scores));
            }
        }
        if let Some(MetaValue::Array(orig_tt)) = model.meta("tokenizer.ggml.token_type") {
            let new_tt: Vec<MetaValue> = vp
                .compact_to_orig
                .iter()
                .filter_map(|&oid| orig_tt.get(oid as usize).cloned())
                .collect();
            if new_tt.len() == new_v {
                merged_meta.insert("tokenizer.ggml.token_type".into(), MetaValue::Array(new_tt));
            }
        }
        if let Some(m_list) = model
            .meta("tokenizer.ggml.merges")
            .and_then(|m| m.as_str_vec())
        {
            let mut new_merges = Vec::new();
            for entry in m_list {
                if let Some((a, b)) = entry.split_once(' ') {
                    let mut comb = String::with_capacity(a.len() + b.len());
                    comb.push_str(a);
                    comb.push_str(b);
                    if kept_str_set.contains(a)
                        && kept_str_set.contains(b)
                        && kept_str_set.contains(comb.as_str())
                    {
                        new_merges.push(MetaValue::Str(entry.to_owned()));
                    }
                }
            }
            merged_meta.insert("tokenizer.ggml.merges".into(), MetaValue::Array(new_merges));
        }
        for id_key in [
            "tokenizer.ggml.eos_token_id",
            "tokenizer.ggml.bos_token_id",
            "tokenizer.ggml.padding_token_id",
        ] {
            if let Some(old_id) = model.meta(id_key).and_then(|m| m.as_u32())
                && let Some(&mapped) = vp.orig_to_compact.get(old_id as usize)
                && mapped >= 0
            {
                merged_meta.insert(id_key.into(), MetaValue::U32(mapped as u32));
            }
        }
    }

    // 3. Plan output tensor table in physical shard order
    let strip_vision = recipe.carve.strip_modalities.iter().any(|m| m == "vision");
    let mut planned = Vec::with_capacity(model.total_tensors() + 3);
    let mut source_total_bytes = 0u64;

    for shard in &model.shards {
        source_total_bytes += fs::metadata(shard.path()).map(|m| m.len()).unwrap_or(0);
        for desc in &shard.tensors {
            if strip_vision && (desc.name.starts_with("v.") || desc.name.starts_with("mmproj.")) {
                continue;
            }
            if desc.name == "per_layer_token_embd.weight" && sparse_ple_rows.is_some() {
                let keys = sparse_ple_rows.as_ref().unwrap();
                planned.push(PlannedWriteTensor::new(
                    "per_layer_token_embd.sparse.weight",
                    vec![desc.dims[0], keys.len() as u64],
                    desc.quant,
                ));
                planned.push(PlannedWriteTensor::new(
                    "per_layer_token_embd.sparse_keys",
                    vec![keys.len() as u64],
                    QuantType::F32,
                ));
                continue;
            }
            if let Some(ref vp) = vocab_plan
                && matches!(desc.name.as_str(), "token_embd.weight" | "output.weight")
            {
                planned.push(PlannedWriteTensor::new(
                    &desc.name,
                    vec![desc.dims[0], vp.compact_to_orig.len() as u64],
                    desc.quant,
                ));
                continue;
            }
            if let Some((il, suf)) = parse_block_tensor(&desc.name) {
                let active_keep: Option<&[usize]> = if let Some(lp) = plan_by_layer.get(&il) {
                    Some(lp.kept_experts.as_slice())
                } else if il >= trunk_blocks {
                    mtp_keep_exps.as_deref()
                } else {
                    None
                };
                if let Some(kept) = active_keep {
                    let k_cnt = kept.len() as u64;
                    match suf {
                        "ffn_gate_inp.weight" => {
                            planned.push(PlannedWriteTensor::new(
                                &desc.name,
                                vec![desc.dims[0], k_cnt],
                                desc.quant,
                            ));
                            continue;
                        }
                        "exp_probs_b.bias" | "exp_probs_b.weight" | "exp_probs_b" => {
                            planned.push(PlannedWriteTensor::new(
                                &desc.name,
                                vec![k_cnt],
                                QuantType::F32,
                            ));
                            continue;
                        }
                        "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight" => {
                            planned.push(PlannedWriteTensor::new(
                                &desc.name,
                                vec![desc.dims[0], desc.dims[1], k_cnt],
                                desc.quant,
                            ));
                            continue;
                        }
                        _ => {}
                    }
                }
            }
            planned.push(PlannedWriteTensor::new(
                &desc.name,
                desc.dims.clone(),
                desc.quant,
            ));
        }
    }

    let align = model
        .meta("general.alignment")
        .and_then(|v| v.as_u64())
        .filter(|&a| a.is_power_of_two())
        .unwrap_or(32);
    let max_shard_bytes =
        (recipe.hardware_target.max_shard_gb.max(1) as u64) * 1024 * 1024 * 1024;

    if out_dir.exists() {
        if let Ok(rd) = fs::read_dir(&out_dir) {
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
    }

    // 4. Stream carved shards to NVMe (`< 2 GiB` RSS, zero double-quantization on kept blocks!)
    let _ = &pool;
    let out_paths = write_gguf_shards_streaming(
        &out_dir,
        &recipe.name,
        &merged_meta,
        planned,
        max_shard_bytes,
        align,
        |pt, w| {
            if pt.name == "per_layer_token_embd.sparse.weight" {
                let tref = model.req_tensor("per_layer_token_embd.weight")?;
                let src = tref.as_bytes();
                let rb = tref.desc.quant.row_bytes(tref.desc.ne0());
                let keys = sparse_ple_rows.as_ref().unwrap();
                let mut written = 0usize;
                for &r in keys {
                    let off = (r as usize) * rb;
                    w.write_all(&src[off..off + rb]).map_err(|source| GgufError::Io {
                        path: out_dir.clone(),
                        source,
                    })?;
                    written += rb;
                }
                tref.advise_dontneed();
                return Ok(written);
            }
            if pt.name == "per_layer_token_embd.sparse_keys" {
                let keys = sparse_ple_rows.as_ref().unwrap();
                let mut written = 0usize;
                for &k in keys {
                    w.write_all(&k.to_le_bytes()).map_err(|source| GgufError::Io {
                        path: out_dir.clone(),
                        source,
                    })?;
                    written += 4;
                }
                return Ok(written);
            }
            if let Some(ref vp) = vocab_plan
                && matches!(pt.name.as_str(), "token_embd.weight" | "output.weight")
            {
                let tref = model.req_tensor(&pt.name)?;
                let src = tref.as_bytes();
                let rb = tref.desc.quant.row_bytes(tref.desc.ne0());
                let mut written = 0usize;
                for &oid in &vp.compact_to_orig {
                    let off = (oid as usize) * rb;
                    w.write_all(&src[off..off + rb]).map_err(|source| GgufError::Io {
                        path: out_dir.clone(),
                        source,
                    })?;
                    written += rb;
                }
                tref.advise_dontneed();
                return Ok(written);
            }
            if let Some((il, suf)) = parse_block_tensor(&pt.name) {
                let lp_opt = plan_by_layer.get(&il).copied();
                let active_keep: Option<&[usize]> = if let Some(lp) = lp_opt {
                    Some(lp.kept_experts.as_slice())
                } else if il >= trunk_blocks {
                    mtp_keep_exps.as_deref()
                } else {
                    None
                };
                if let Some(kept) = active_keep {
                    match suf {
                        "ffn_gate_inp.weight" => {
                            let tref = model.req_tensor(&pt.name)?;
                            let src = tref.as_bytes();
                            let rb = tref.desc.quant.row_bytes(tref.desc.ne0());
                            let mut written = 0usize;
                            for &ex in kept {
                                let off = ex * rb;
                                w.write_all(&src[off..off + rb]).map_err(|source| GgufError::Io {
                                    path: out_dir.clone(),
                                    source,
                                })?;
                                written += rb;
                            }
                            return Ok(written);
                        }
                        "exp_probs_b.bias" | "exp_probs_b.weight" | "exp_probs_b" => {
                            let tref = model.req_tensor(&pt.name)?;
                            let mut orig_b = vec![0.0f32; tref.desc.ne0()];
                            dequantize_row(tref.desc.quant, tref.as_bytes(), &mut orig_b);
                            let mut written = 0usize;
                            for (slot, &ex) in kept.iter().enumerate() {
                                let add = lp_opt
                                    .and_then(|lp| lp.bias_log_mass_add.get(slot).copied())
                                    .unwrap_or(0.0);
                                let val = orig_b[ex] + add;
                                w.write_all(&val.to_le_bytes()).map_err(|source| GgufError::Io {
                                    path: out_dir.clone(),
                                    source,
                                })?;
                                written += 4;
                            }
                            return Ok(written);
                        }
                        "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight" => {
                            let tref = model.req_tensor(&pt.name)?;
                            let src = tref.as_bytes();
                            let eb = (tref.desc.ne1()) * tref.desc.quant.row_bytes(tref.desc.ne0());
                            let mut written = 0usize;
                            let mut i = 0usize;
                            while i < kept.len() {
                                let ex0 = kept[i];
                                let mut run = 1usize;
                                while i + run < kept.len() && kept[i + run] == ex0 + run {
                                    run += 1;
                                }
                                let byte_slice = &src[ex0 * eb..(ex0 + run) * eb];
                                for chunk in byte_slice.chunks(DEFAULT_COPY_CHUNK_BYTES) {
                                    w.write_all(chunk).map_err(|source| GgufError::Io {
                                        path: out_dir.clone(),
                                        source,
                                    })?;
                                }
                                written += byte_slice.len();
                                i += run;
                            }
                            if tref.desc.byte_len >= ADVISE_THRESHOLD_BYTES {
                                tref.advise_dontneed();
                            }
                            return Ok(written);
                        }
                        _ => {}
                    }
                }
            }

            let tref = model.req_tensor(&pt.name)?;
            let src = tref.as_bytes();
            for chunk in src.chunks(DEFAULT_COPY_CHUNK_BYTES) {
                w.write_all(chunk).map_err(|source| GgufError::Io {
                    path: out_dir.clone(),
                    source,
                })?;
            }
            if tref.desc.byte_len >= ADVISE_THRESHOLD_BYTES {
                tref.advise_dontneed();
            }
            Ok(src.len())
        },
    )
    .map_err(|e| format!("streaming carve write failed: {e}"))?;

    // 5. Save post-carve calibrated `expert_rank.bin` next to the carved shards
    let rank_path = out_dir.join("expert_rank.bin");
    save_expert_rank_table(&rank_path, layer_plans.len(), max_kept_exp, &rank_entries)
        .map_err(|e| format!("write expert_rank.bin: {e}"))?;

    // 6. Verify carved shards reopen cleanly
    let verify = GgufModelSet::open(&out_paths)
        .map_err(|e| format!("reopen verification of carved shards failed: {e}"))?;
    let final_vocab = if is_glm5 {
        let hp = Glm5NextHyperParams::from_gguf(&verify).map_err(|e| e.to_string())?;
        hp.vocab_size
    } else {
        let hp = Qwen4ExpHyperParams::from_gguf(&verify).map_err(|e| e.to_string())?;
        hp.vocab_size
    };

    let output_total_bytes: u64 = out_paths
        .iter()
        .map(|p| fs::metadata(p).map(|m| m.len()).unwrap_or(0))
        .sum();
    let think_pinned_total: usize = layer_plans.iter().map(|lp| lp.think_pinned).sum();
    let ream_merged_total: usize = layer_plans.iter().map(|lp| lp.ream_folded).sum();

    let lock = ForgeLock {
        recipe_name: recipe.name.clone(),
        recipe_version: recipe.version.clone(),
        recipe_sha256: recipe_sha256.to_owned(),
        arch,
        source_shards: in_shards
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect(),
        source_total_bytes,
        output_artifacts: out_paths
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect(),
        output_total_bytes,
        compression_ratio: if output_total_bytes > 0 {
            source_total_bytes as f64 / output_total_bytes as f64
        } else {
            1.0
        },
        preserve_all_layers: recipe.carve.preserve_all_layers,
        preserve_active_topk: recipe.carve.preserve_active_topk,
        layer_expert_counts: full_layer_counts.into_iter().map(|x| x as usize).collect(),
        think_pinned_experts: think_pinned_total,
        ream_merged_experts: ream_merged_total,
        vocab_kept_tokens: final_vocab,
        ple_sparse_rows: sparse_ple_rows.map(|v| v.len()),
        verification_passed: 0,
        verification_rejected: 0,
        eval_summary: None,
    };
    lock.save(&out_dir.join("Forgefile.lock"))?;
    Ok(lock)
}
