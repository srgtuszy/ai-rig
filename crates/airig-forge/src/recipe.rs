use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForgeRecipe {
    pub name: String,
    pub version: String,
    /// `"merged_gguf"` (Tier 1 Core Base) or `"lora_safetensors"` (Tier 2 Repo Pack)
    pub output_kind: String,
    pub source: SourceSpec,
    pub hardware_target: HardwareTargetSpec,
    pub carve: CarveSpec,
    pub knowledge: KnowledgeSpec,
    pub verification: VerificationSpec,
    pub distill: DistillSpec,
    pub gates: GateSpec,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceSpec {
    pub arch: String,
    pub gguf_dir: Option<PathBuf>,
    pub gguf_shards: Vec<PathBuf>,
    pub mtp_sidecar: Option<PathBuf>,
    pub hf_repo: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareTargetSpec {
    pub profile: String,
    pub max_vram_mb: usize,
    pub max_host_ple_mb: usize,
    pub max_shard_gb: usize,
    pub out_dir: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CarveSpec {
    /// Hard invariant: keep 100% of sequential transformer blocks (`0` depth cuts).
    pub preserve_all_layers: bool,
    /// Hard invariant: keep 100% of `expert_used_count` active compute per token.
    pub preserve_active_topk: bool,
    pub moe_method: String,
    pub think_pin_weight: f64,
    pub ream_merge_cosine: f32,
    pub target_trunk_experts_total: Option<usize>,
    pub target_experts_avg: Option<usize>,
    pub min_experts_layer: usize,
    pub target_mtp_experts: Option<usize>,
    pub vocab_keep_tokens: Option<usize>,
    pub ple_keep_rows: Option<usize>,
    pub strip_modalities: Vec<String>,
    pub align_mtp: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnowledgeSpec {
    pub domains: Vec<String>,
    pub reasoning_anchors: Vec<String>,
    pub repo_path: Option<PathBuf>,
    pub internalize_docs: Vec<String>,
    pub replay_general_ratio: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerificationSpec {
    pub rust_compiler_gate: Vec<String>,
    pub rea_binary_profiles: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistillSpec {
    pub compute: String,
    pub teacher_provider: String,
    pub adapter_kind: String,
    pub rank: usize,
    pub alpha: f32,
    pub steps: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateSpec {
    pub require_100pct_gpu_moe: bool,
    pub max_reasoning_bench_drop_pct: f64,
    pub min_solo_decode_tps: f64,
    pub min_mtp_accept_rate: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalSummaryLock {
    pub baseline_label: String,
    pub kl_think_nats: f64,
    pub kl_code_nats: f64,
    pub js_divergence_nats: f64,
    pub top1_agreement_pct: f64,
    pub top5_agreement_pct: f64,
    pub retained_vocab_mass_pct: f64,
    pub reasoning_passed: usize,
    pub reasoning_total: usize,
    pub rust_passed: usize,
    pub rust_total: usize,
    pub re_sec_passed: usize,
    pub re_sec_total: usize,
    pub pi_tool_passed: usize,
    pub pi_tool_total: usize,
    #[serde(default)]
    pub long_ctx_passed: usize,
    #[serde(default)]
    pub long_ctx_total: usize,
    #[serde(default)]
    pub general_passed: usize,
    #[serde(default)]
    pub general_total: usize,
    pub avg_decode_tps: f64,
    pub avg_mtp_accept_pct: f64,
    pub parity_gate_passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForgeLock {
    pub recipe_name: String,
    pub recipe_version: String,
    pub recipe_sha256: String,
    pub arch: String,
    pub source_shards: Vec<String>,
    pub source_total_bytes: u64,
    pub output_artifacts: Vec<String>,
    pub output_total_bytes: u64,
    pub compression_ratio: f64,
    pub preserve_all_layers: bool,
    pub preserve_active_topk: bool,
    pub layer_expert_counts: Vec<usize>,
    pub think_pinned_experts: usize,
    pub ream_merged_experts: usize,
    pub vocab_kept_tokens: usize,
    pub ple_sparse_rows: Option<usize>,
    pub verification_passed: usize,
    pub verification_rejected: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_summary: Option<EvalSummaryLock>,
}

impl Default for ForgeRecipe {
    fn default() -> Self {
        Self {
            name: "unnamed-forge-recipe".into(),
            version: "0.1.0".into(),
            output_kind: "merged_gguf".into(),
            source: SourceSpec {
                arch: "glm5-next".into(),
                gguf_dir: None,
                gguf_shards: Vec::new(),
                mtp_sidecar: None,
                hf_repo: None,
            },
            hardware_target: HardwareTargetSpec {
                profile: "vram_zeromiss".into(),
                max_vram_mb: 29500,
                max_host_ple_mb: 2400,
                max_shard_gb: 45,
                out_dir: None,
            },
            carve: CarveSpec {
                preserve_all_layers: true,
                preserve_active_topk: true,
                moe_method: "reasoning_pinned_reap_ream".into(),
                think_pin_weight: 1.75,
                ream_merge_cosine: 0.82,
                target_trunk_experts_total: None,
                target_experts_avg: None,
                min_experts_layer: 48,
                target_mtp_experts: None,
                vocab_keep_tokens: None,
                ple_keep_rows: None,
                strip_modalities: vec!["vision".into()],
                align_mtp: true,
            },
            knowledge: KnowledgeSpec {
                domains: vec![
                    "rust-systems".into(),
                    "security-audit".into(),
                    "defensive-re".into(),
                ],
                reasoning_anchors: vec![
                    "aime-olympiad-math".into(),
                    "sat-smt-logic".into(),
                    "rust-soundness-proofs".into(),
                ],
                repo_path: None,
                internalize_docs: vec!["AGENTS.md".into()],
                replay_general_ratio: 0.15,
            },
            verification: VerificationSpec {
                rust_compiler_gate: vec![
                    "cargo check --message-format=json".into(),
                    "cargo clippy -- -D warnings".into(),
                    "cargo test".into(),
                ],
                rea_binary_profiles: vec![
                    "O1-stripped".into(),
                    "O2-stripped".into(),
                    "O3-lto-stripped".into(),
                ],
            },
            distill: DistillSpec {
                compute: "colab_h100_80gb".into(),
                teacher_provider: "frontier_api".into(),
                adapter_kind: "dora".into(),
                rank: 64,
                alpha: 128.0,
                steps: 1500,
            },
            gates: GateSpec {
                require_100pct_gpu_moe: true,
                max_reasoning_bench_drop_pct: 0.0,
                min_solo_decode_tps: 50.0,
                min_mtp_accept_rate: 0.42,
            },
        }
    }
}

fn expand_env_vars(s: &str) -> String {
    let mut out = s.to_owned();
    let data_dir = airig_gguf::resolve_data_home().to_string_lossy().into_owned();
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
    out = out.replace("${AIRIG_DATA_DIR}", &data_dir);
    out = out.replace("${HOME}", &home);
    out
}

fn strip_inline_comment(line: &str) -> &str {
    let mut in_quotes = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_quotes {
            escaped = true;
            continue;
        }
        if ch == '"' {
            in_quotes = !in_quotes;
            continue;
        }
        if ch == '#' && !in_quotes {
            return line[..idx].trim();
        }
    }
    line.trim()
}

fn unquote(val: &str) -> String {
    let t = val.trim();
    if t.len() >= 2 && t.starts_with('"') && t.ends_with('"') {
        expand_env_vars(&t[1..t.len() - 1])
    } else {
        expand_env_vars(t)
    }
}

fn parse_str_array(val: &str) -> Vec<String> {
    let t = val.trim();
    let inner = t
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(t);
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    for ch in inner.chars() {
        if ch == '"' {
            in_quotes = !in_quotes;
            continue;
        }
        if ch == ',' && !in_quotes {
            let item = expand_env_vars(cur.trim());
            if !item.is_empty() {
                out.push(item);
            }
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    let tail = expand_env_vars(cur.trim());
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

fn parse_num_usize(val: &str) -> Option<usize> {
    val.trim().replace('_', "").parse::<usize>().ok()
}

impl ForgeRecipe {
    pub fn load_toml(path: &Path) -> Result<(Self, String), String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("read Forgefile {}: {e}", path.display()))?;
        let mut hasher = Sha256::new();
        hasher.update(raw.as_bytes());
        let digest = hasher.finalize();
        let mut sha_hex = String::with_capacity(64);
        for b in digest {
            use std::fmt::Write as _;
            let _ = write!(&mut sha_hex, "{b:02x}");
        }
        let recipe = Self::parse_toml_str(&raw)?;
        if !recipe.carve.preserve_all_layers {
            return Err(
                "Reasoning invariant violation: `preserve_all_layers` must be true (`0` depth cuts allowed)"
                    .into(),
            );
        }
        if !recipe.carve.preserve_active_topk {
            return Err(
                "Reasoning invariant violation: `preserve_active_topk` must be true (`0` active Top-K cuts allowed)"
                    .into(),
            );
        }
        Ok((recipe, sha_hex))
    }

    pub fn parse_toml_str(raw: &str) -> Result<Self, String> {
        let mut r = Self::default();
        let mut section = String::new();
        let mut accum_key: Option<String> = None;
        let mut accum_val = String::new();
        let mut bracket_depth = 0i32;

        let mut entries: Vec<(String, String, String)> = Vec::new();
        for raw_line in raw.lines() {
            let line = strip_inline_comment(raw_line);
            if line.is_empty() {
                continue;
            }
            if let Some(ref k) = accum_key {
                accum_val.push(' ');
                accum_val.push_str(line);
                for ch in line.chars() {
                    if ch == '[' {
                        bracket_depth += 1;
                    } else if ch == ']' {
                        bracket_depth -= 1;
                    }
                }
                if bracket_depth <= 0 {
                    entries.push((section.clone(), k.clone(), accum_val.trim().to_owned()));
                    accum_key = None;
                    accum_val.clear();
                }
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                section = line[1..line.len() - 1].trim().to_owned();
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                return Err(format!("Malformed TOML line: {line}"));
            };
            let key = k.trim().to_owned();
            let val = v.trim().to_owned();
            let opens = val.chars().filter(|&c| c == '[').count() as i32;
            let closes = val.chars().filter(|&c| c == ']').count() as i32;
            if opens > closes {
                bracket_depth = opens - closes;
                accum_key = Some(key);
                accum_val = val;
            } else {
                entries.push((section.clone(), key, val));
            }
        }

        let mut map: BTreeMap<(String, String), String> = BTreeMap::new();
        for (sec, k, v) in entries {
            map.insert((sec, k), v);
        }

        for ((sec, key), val) in map {
            match (sec.as_str(), key.as_str()) {
                ("recipe", "name") => r.name = unquote(&val),
                ("recipe", "version") => r.version = unquote(&val),
                ("recipe", "output_kind") => r.output_kind = unquote(&val),
                ("source", "arch") => r.source.arch = unquote(&val),
                ("source", "gguf_dir") => r.source.gguf_dir = Some(PathBuf::from(unquote(&val))),
                ("source", "gguf_shards") => {
                    r.source.gguf_shards =
                        parse_str_array(&val).into_iter().map(PathBuf::from).collect();
                }
                ("source", "mtp_sidecar") => {
                    r.source.mtp_sidecar = Some(PathBuf::from(unquote(&val)));
                }
                ("source", "hf_repo") => r.source.hf_repo = Some(unquote(&val)),
                ("hardware_target", "profile") => r.hardware_target.profile = unquote(&val),
                ("hardware_target", "max_vram_mb") => {
                    if let Some(n) = parse_num_usize(&val) {
                        r.hardware_target.max_vram_mb = n;
                    }
                }
                ("hardware_target", "max_host_ple_mb") => {
                    if let Some(n) = parse_num_usize(&val) {
                        r.hardware_target.max_host_ple_mb = n;
                    }
                }
                ("hardware_target", "max_shard_gb") => {
                    if let Some(n) = parse_num_usize(&val) {
                        r.hardware_target.max_shard_gb = n;
                    }
                }
                ("hardware_target", "out_dir") => {
                    r.hardware_target.out_dir = Some(PathBuf::from(unquote(&val)));
                }
                ("carve", "preserve_all_layers") => {
                    r.carve.preserve_all_layers = val.trim() == "true";
                }
                ("carve", "preserve_active_topk") => {
                    r.carve.preserve_active_topk = val.trim() == "true";
                }
                ("carve", "moe_method") => r.carve.moe_method = unquote(&val),
                ("carve", "think_pin_weight") => {
                    if let Ok(f) = val.trim().parse::<f64>() {
                        r.carve.think_pin_weight = f;
                    }
                }
                ("carve", "ream_merge_cosine") => {
                    if let Ok(f) = val.trim().parse::<f32>() {
                        r.carve.ream_merge_cosine = f;
                    }
                }
                ("carve", "target_trunk_experts_total") => {
                    r.carve.target_trunk_experts_total = parse_num_usize(&val);
                }
                ("carve", "target_experts_avg") => {
                    r.carve.target_experts_avg = parse_num_usize(&val);
                }
                ("carve", "min_experts_layer") => {
                    if let Some(n) = parse_num_usize(&val) {
                        r.carve.min_experts_layer = n;
                    }
                }
                ("carve", "target_mtp_experts") => {
                    r.carve.target_mtp_experts = parse_num_usize(&val);
                }
                ("carve", "vocab_keep_tokens") => {
                    r.carve.vocab_keep_tokens = parse_num_usize(&val);
                }
                ("carve", "ple_keep_rows") => {
                    r.carve.ple_keep_rows = parse_num_usize(&val);
                }
                ("carve", "strip_modalities") => {
                    r.carve.strip_modalities = parse_str_array(&val);
                }
                ("carve", "align_mtp") => {
                    r.carve.align_mtp = val.trim() == "true";
                }
                ("knowledge", "domains") => r.knowledge.domains = parse_str_array(&val),
                ("knowledge", "reasoning_anchors") => {
                    r.knowledge.reasoning_anchors = parse_str_array(&val);
                }
                ("knowledge", "repo_path") => {
                    r.knowledge.repo_path = Some(PathBuf::from(unquote(&val)));
                }
                ("knowledge", "internalize_docs") => {
                    r.knowledge.internalize_docs = parse_str_array(&val);
                }
                ("knowledge", "replay_general_ratio") => {
                    if let Ok(f) = val.trim().parse::<f64>() {
                        r.knowledge.replay_general_ratio = f;
                    }
                }
                ("verification", "rust_compiler_gate") => {
                    r.verification.rust_compiler_gate = parse_str_array(&val);
                }
                ("verification", "rea_binary_profiles") => {
                    r.verification.rea_binary_profiles = parse_str_array(&val);
                }
                ("distill", "compute") => r.distill.compute = unquote(&val),
                ("distill", "teacher_provider") => r.distill.teacher_provider = unquote(&val),
                ("distill", "adapter_kind") => r.distill.adapter_kind = unquote(&val),
                ("distill", "rank") => {
                    if let Some(n) = parse_num_usize(&val) {
                        r.distill.rank = n;
                    }
                }
                ("distill", "alpha") => {
                    if let Ok(f) = val.trim().parse::<f32>() {
                        r.distill.alpha = f;
                    }
                }
                ("distill", "steps") => {
                    if let Some(n) = parse_num_usize(&val) {
                        r.distill.steps = n;
                    }
                }
                ("gates", "require_100pct_gpu_moe") => {
                    r.gates.require_100pct_gpu_moe = val.trim() == "true";
                }
                ("gates", "max_reasoning_bench_drop_pct") => {
                    if let Ok(f) = val.trim().parse::<f64>() {
                        r.gates.max_reasoning_bench_drop_pct = f;
                    }
                }
                ("gates", "min_solo_decode_tps") => {
                    if let Ok(f) = val.trim().parse::<f64>() {
                        r.gates.min_solo_decode_tps = f;
                    }
                }
                ("gates", "min_mtp_accept_rate") => {
                    if let Ok(f) = val.trim().parse::<f64>() {
                        r.gates.min_mtp_accept_rate = f;
                    }
                }
                _ => {}
            }
        }
        Ok(r)
    }
}

impl ForgeLock {
    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("read lockfile {}: {e}", path.display()))?;
        serde_json::from_str(&raw)
            .map_err(|e| format!("parse lockfile {}: {e}", path.display()))
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let json = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        fs::write(path, json).map_err(|e| format!("write lockfile {}: {e}", path.display()))
    }
}
