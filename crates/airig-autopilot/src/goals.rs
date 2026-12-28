use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutopilotGoalProfile {
    pub name: String,
    pub description: String,
    pub decode_weight: f64,
    pub prefill_weight: f64,
    pub mxfp4_headroom_weight: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScheduleConfig {
    pub enabled: bool,
    pub window_start_local: String,
    pub window_cutoff_local: String,
    pub window_end_local: String,
    pub model_scout_local: String,
    pub min_idle_minutes: u64,
    pub max_iterations_per_night: usize,
    pub max_consecutive_failures: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PromotionConfig {
    pub mode: String,
    pub target_branch: String,
    pub promote_to_main: bool,
    pub staging_branch: String,
    pub min_primary_improvement_pct: f64,
    pub max_secondary_regression_pct: f64,
    pub measured_trials: usize,
    pub warmup_trials: usize,
    pub require_live_chat_probe: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InvariantsConfig {
    pub target_model: String,
    pub require_q8_dense_trunk: bool,
    pub min_dense_vram_mb: u64,
    pub min_bank_a_mxfp4_experts: usize,
    pub require_screened_lm_head_exact_top512: bool,
    pub require_greedy_spec_parity: bool,
    pub max_ppl_delta: f64,
    pub require_rust_codegen_pass: bool,
    pub min_free_vram_mb: u64,
    pub max_vm_swap_kb: u64,
    pub max_fork_latency_us: f64,
    pub require_zero_kv_leak_on_release: bool,
    pub require_zero_compiler_warnings: bool,
    pub max_static_lds_bytes: u32,
    pub max_scratch_spill_bytes: u32,
    pub max_gpu_edge_temp_c: f64,
    pub max_gpu_vram_temp_c: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SandboxConfig {
    pub no_builtin_bash: bool,
    pub cargo_offline_locked: bool,
    pub max_files_changed: usize,
    pub max_lines_changed: usize,
    pub max_turns_per_phase: usize,
    pub max_compile_retries: usize,
    pub writable_globs: Vec<String>,
    pub immutable_denylist: Vec<String>,
    pub forbidden_diff_patterns: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelScoutConfig {
    pub enabled: bool,
    pub advisory_only: bool,
    pub allowed_api_hosts: Vec<String>,
    pub watched_orgs: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LearningConfig {
    pub mode: String,
    pub consolidate_knowledge_nightly: bool,
    pub consolidation_local: String,
    pub lookback_days: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutopilotGoalsConfig {
    pub active_profile: String,
    pub schedule: ScheduleConfig,
    pub promotion: PromotionConfig,
    pub invariants: InvariantsConfig,
    pub sandbox: SandboxConfig,
    pub profiles: BTreeMap<String, AutopilotGoalProfile>,
    pub model_scout: ModelScoutConfig,
    pub learning: LearningConfig,
}

impl AutopilotGoalsConfig {
    pub fn active_goal_profile(&self) -> AutopilotGoalProfile {
        self.profiles
            .get(&self.active_profile)
            .cloned()
            .or_else(|| self.profiles.get("max_speed_preserve_quant").cloned())
            .unwrap_or(AutopilotGoalProfile {
                name: "max_speed_preserve_quant".into(),
                description: "Maximize decode and prefill tok/s while preserving quant floors."
                    .into(),
                decode_weight: 0.55,
                prefill_weight: 0.35,
                mxfp4_headroom_weight: 0.1,
            })
    }
}

pub fn default_goals_config() -> AutopilotGoalsConfig {
    let mut profiles = BTreeMap::new();
    profiles.insert(
        "max_speed_preserve_quant".into(),
        AutopilotGoalProfile {
            name: "max_speed_preserve_quant".into(),
            description: "Maximize cold/warm decode tok/s and 32K/Radix prefill tok/s while preserving 100% Q8_0 dense trunk and >= 380 MXFP4 Bank A experts.".into(),
            decode_weight: 0.55,
            prefill_weight: 0.35,
            mxfp4_headroom_weight: 0.1,
        },
    );
    profiles.insert(
        "decode_focus".into(),
        AutopilotGoalProfile {
            name: "decode_focus".into(),
            description: "Prioritize single-stream and DSML tool-calling decode tok/s.".into(),
            decode_weight: 0.8,
            prefill_weight: 0.15,
            mxfp4_headroom_weight: 0.05,
        },
    );
    profiles.insert(
        "prefill_ttft_focus".into(),
        AutopilotGoalProfile {
            name: "prefill_ttft_focus".into(),
            description: "Prioritize 32K BF16 Mega-Slab prefill tok/s and Radix KV TTFT.".into(),
            decode_weight: 0.2,
            prefill_weight: 0.75,
            mxfp4_headroom_weight: 0.05,
        },
    );
    profiles.insert(
        "expand_mxfp4_headroom".into(),
        AutopilotGoalProfile {
            name: "expand_mxfp4_headroom".into(),
            description: "Reclaim scratch VRAM without losing speed to pin more native MXFP4 experts in Bank A.".into(),
            decode_weight: 0.35,
            prefill_weight: 0.2,
            mxfp4_headroom_weight: 0.45,
        },
    );

    AutopilotGoalsConfig {
        active_profile: "max_speed_preserve_quant".into(),
        schedule: ScheduleConfig {
            enabled: true,
            window_start_local: "01:00".into(),
            window_cutoff_local: "05:30".into(),
            window_end_local: "06:00".into(),
            model_scout_local: "05:45".into(),
            min_idle_minutes: 15,
            max_iterations_per_night: 6,
            max_consecutive_failures: 3,
        },
        promotion: PromotionConfig {
            mode: "auto_promote".into(),
            target_branch: "main".into(),
            promote_to_main: true,
            staging_branch: "autopilot/staging".into(),
            min_primary_improvement_pct: 1.5,
            max_secondary_regression_pct: 1.0,
            measured_trials: 3,
            warmup_trials: 1,
            require_live_chat_probe: true,
        },
        invariants: InvariantsConfig {
            target_model: "deepseek-v4.1-flash-1214-harex-h100-v1".into(),
            require_q8_dense_trunk: true,
            min_dense_vram_mb: 7500,
            min_bank_a_mxfp4_experts: 380,
            require_screened_lm_head_exact_top512: true,
            require_greedy_spec_parity: true,
            max_ppl_delta: 0.01,
            require_rust_codegen_pass: true,
            min_free_vram_mb: 512,
            max_vm_swap_kb: 0,
            max_fork_latency_us: 2000.0,
            require_zero_kv_leak_on_release: true,
            require_zero_compiler_warnings: true,
            max_static_lds_bytes: 16_384,
            max_scratch_spill_bytes: 0,
            max_gpu_edge_temp_c: 95.0,
            max_gpu_vram_temp_c: 92.0,
        },
        sandbox: SandboxConfig {
            no_builtin_bash: true,
            cargo_offline_locked: true,
            max_files_changed: 4,
            max_lines_changed: 300,
            max_turns_per_phase: 24,
            max_compile_retries: 4,
            writable_globs: vec![
                "crates/airig-models/src/**".into(),
                "crates/airig-cpu/src/**".into(),
                "crates/airig-hip/src/**".into(),
                "crates/airig-hip/kernels/**".into(),
                "crates/airig-scheduler/src/**".into(),
                "crates/airig-router/src/**".into(),
                "crates/airig-grammar/src/**".into(),
                "crates/airig-trace/src/**".into(),
            ],
            immutable_denylist: vec![
                "Cargo.toml".into(),
                "Cargo.lock".into(),
                "**/Cargo.toml".into(),
                "**/build.rs".into(),
                "crates/*/tests/**".into(),
                "bins/**".into(),
                "autopilot/**".into(),
                "crates/airig-autopilot/**".into(),
                "crates/airig-intel/**".into(),
                "dashboard/**".into(),
                "crates/airig-router/web/**".into(),
                "crates/airig-router/src/web_ui.rs".into(),
                "crates/airig-router/src/auth.rs".into(),
                "sys/**".into(),
                "config/**".into(),
                "scripts/**".into(),
                "knowledge/experiments.jsonl".into(),
                ".pi/**".into(),
                ".git/**".into(),
            ],
            forbidden_diff_patterns: vec![
                "std::process::Command".into(),
                "tokio::process::Command".into(),
                "TcpStream::connect".into(),
                "UdpSocket::bind".into(),
                "remove_dir_all".into(),
                "libc::system".into(),
                "libc::exec".into(),
                "AIRIG_DISABLE_HAREX".into(),
            ],
        },
        profiles,
        model_scout: ModelScoutConfig {
            enabled: true,
            advisory_only: true,
            allowed_api_hosts: vec!["huggingface.co".into(), "api.github.com".into()],
            watched_orgs: vec![
                "deepseek-ai".into(),
                "Qwen".into(),
                "THUDM".into(),
                "zai-org".into(),
                "moonshotai".into(),
                "MiniMaxAI".into(),
                "unsloth".into(),
            ],
        },
        learning: LearningConfig {
            mode: "engine_perf".into(),
            consolidate_knowledge_nightly: true,
            consolidation_local: "05:35".into(),
            lookback_days: 14,
        },
    }
}

fn strip_toml_inline_comment(raw: &str) -> &str {
    let mut in_quotes = false;
    let mut quote_ch = '"';
    let bytes = raw.as_bytes();
    for i in 0..bytes.len() {
        let ch = bytes[i] as char;
        if (ch == '"' || ch == '\'') && (i == 0 || bytes[i - 1] != b'\\') {
            if !in_quotes {
                in_quotes = true;
                quote_ch = ch;
            } else if ch == quote_ch {
                in_quotes = false;
            }
        } else if !in_quotes && ch == '#' && i > 0 && bytes[i - 1].is_ascii_whitespace() {
            return raw[..i].trim();
        }
    }
    raw.trim()
}

fn unquote_scalar(s: &str) -> &str {
    let t = s.trim();
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')))
    {
        &t[1..t.len() - 1]
    } else {
        t
    }
}

pub fn load_goals_config(repo_root: &Path) -> AutopilotGoalsConfig {
    let mut cfg = default_goals_config();
    let toml_path = repo_root.join("config/autopilot_goals.toml");
    if let Ok(txt) = fs::read_to_string(&toml_path) {
        let mut section = String::new();
        for raw_line in txt.lines() {
            let line = strip_toml_inline_comment(raw_line);
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                section = line[1..line.len() - 1].trim().to_owned();
                continue;
            }
            let Some((k_raw, v_raw)) = line.split_once('=') else {
                continue;
            };
            let key = k_raw.trim();
            let val_trim = v_raw.trim();
            if val_trim.starts_with('[') {
                continue;
            }
            let val_str = unquote_scalar(val_trim);

            if section.is_empty() && key == "active_profile" {
                cfg.active_profile = val_str.to_owned();
            } else if section == "schedule" {
                match key {
                    "enabled" => {
                        if let Ok(b) = val_str.parse::<bool>() {
                            cfg.schedule.enabled = b;
                        }
                    }
                    "window_start_local" => cfg.schedule.window_start_local = val_str.to_owned(),
                    "window_cutoff_local" => cfg.schedule.window_cutoff_local = val_str.to_owned(),
                    "window_end_local" => cfg.schedule.window_end_local = val_str.to_owned(),
                    "model_scout_local" => cfg.schedule.model_scout_local = val_str.to_owned(),
                    "min_idle_minutes" => {
                        if let Ok(n) = val_str.parse::<u64>() {
                            cfg.schedule.min_idle_minutes = n;
                        }
                    }
                    "max_iterations_per_night" => {
                        if let Ok(n) = val_str.parse::<usize>() {
                            cfg.schedule.max_iterations_per_night = n;
                        }
                    }
                    "max_consecutive_failures" => {
                        if let Ok(n) = val_str.parse::<usize>() {
                            cfg.schedule.max_consecutive_failures = n;
                        }
                    }
                    _ => {}
                }
            } else if section == "promotion" {
                match key {
                    "mode" if matches!(val_str, "auto_promote" | "staging_branch") => {
                        cfg.promotion.mode = val_str.to_owned();
                    }
                    "target_branch" if !val_str.is_empty() => {
                        cfg.promotion.target_branch = val_str.to_owned();
                    }
                    "promote_to_main" => {
                        if let Ok(b) = val_str.parse::<bool>() {
                            cfg.promotion.promote_to_main = b;
                        }
                    }
                    "staging_branch" if !val_str.is_empty() => {
                        cfg.promotion.staging_branch = val_str.to_owned();
                    }
                    "min_primary_improvement_pct" => {
                        if let Ok(n) = val_str.parse::<f64>() {
                            cfg.promotion.min_primary_improvement_pct = n;
                        }
                    }
                    "max_secondary_regression_pct" => {
                        if let Ok(n) = val_str.parse::<f64>() {
                            cfg.promotion.max_secondary_regression_pct = n;
                        }
                    }
                    "measured_trials" => {
                        if let Ok(n) = val_str.parse::<usize>() {
                            cfg.promotion.measured_trials = n;
                        }
                    }
                    "warmup_trials" => {
                        if let Ok(n) = val_str.parse::<usize>() {
                            cfg.promotion.warmup_trials = n;
                        }
                    }
                    "require_live_chat_probe" => {
                        if let Ok(b) = val_str.parse::<bool>() {
                            cfg.promotion.require_live_chat_probe = b;
                        }
                    }
                    _ => {}
                }
            } else if section == "invariants" {
                match key {
                    "target_model" => cfg.invariants.target_model = val_str.to_owned(),
                    "min_bank_a_mxfp4_experts" => {
                        if let Ok(n) = val_str.parse::<usize>() {
                            cfg.invariants.min_bank_a_mxfp4_experts = n.max(380);
                        }
                    }
                    "max_ppl_delta" => {
                        if let Ok(n) = val_str.parse::<f64>() {
                            cfg.invariants.max_ppl_delta = n;
                        }
                    }
                    "min_free_vram_mb" => {
                        if let Ok(n) = val_str.parse::<u64>() {
                            cfg.invariants.min_free_vram_mb = n.max(400);
                        }
                    }
                    _ => {}
                }
            } else if section == "learning" {
                match key {
                    "mode" if matches!(val_str, "engine_perf" | "knowledge_only") => {
                        cfg.learning.mode = val_str.to_owned();
                    }
                    "consolidate_knowledge_nightly" => {
                        if let Ok(b) = val_str.parse::<bool>() {
                            cfg.learning.consolidate_knowledge_nightly = b;
                        }
                    }
                    "consolidation_local" => {
                        cfg.learning.consolidation_local = val_str.to_owned();
                    }
                    "lookback_days" => {
                        if let Ok(n) = val_str.parse::<u64>() {
                            cfg.learning.lookback_days = n.clamp(1, 90);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let override_path = repo_root.join("knowledge/goals_override.json");
    if let Ok(raw) = fs::read_to_string(&override_path)
        && let Ok(ov) = serde_json::from_str::<Value>(&raw)
    {
        if let Some(ap) = ov.get("activeProfile").and_then(Value::as_str)
            && cfg.profiles.contains_key(ap)
        {
            cfg.active_profile = ap.to_owned();
        }
        if let Some(sched) = ov.get("schedule").and_then(Value::as_object) {
            if let Some(b) = sched.get("enabled").and_then(Value::as_bool) {
                cfg.schedule.enabled = b;
            }
            if let Some(s) = sched.get("windowStartLocal").and_then(Value::as_str) {
                cfg.schedule.window_start_local = s.to_owned();
            }
            if let Some(s) = sched.get("windowCutoffLocal").and_then(Value::as_str) {
                cfg.schedule.window_cutoff_local = s.to_owned();
            }
            if let Some(s) = sched.get("windowEndLocal").and_then(Value::as_str) {
                cfg.schedule.window_end_local = s.to_owned();
            }
            if let Some(n) = sched.get("minIdleMinutes").and_then(Value::as_u64) {
                cfg.schedule.min_idle_minutes = n.max(1);
            }
            if let Some(n) = sched.get("maxIterationsPerNight").and_then(Value::as_u64) {
                cfg.schedule.max_iterations_per_night = (n as usize).clamp(1, 20);
            }
        }
        if let Some(mode) = ov
            .pointer("/promotion/mode")
            .and_then(Value::as_str)
            .filter(|m| matches!(*m, "auto_promote" | "staging_branch"))
        {
            cfg.promotion.mode = mode.to_owned();
        }
        if let Some(lrn) = ov.get("learning").and_then(Value::as_object) {
            if let Some(m) = lrn
                .get("mode")
                .and_then(Value::as_str)
                .filter(|m| matches!(*m, "engine_perf" | "knowledge_only"))
            {
                cfg.learning.mode = m.to_owned();
            }
            if let Some(b) = lrn
                .get("consolidateKnowledgeNightly")
                .and_then(Value::as_bool)
            {
                cfg.learning.consolidate_knowledge_nightly = b;
            }
        }
    }

    // Re-assert immutable security floors
    cfg.sandbox.no_builtin_bash = true;
    cfg.sandbox.cargo_offline_locked = true;
    cfg.model_scout.advisory_only = true;
    cfg
}

pub fn save_goals_override(repo_root: &Path, patch: &Value) -> AutopilotGoalsConfig {
    let override_path = repo_root.join("knowledge/goals_override.json");
    if let Some(parent) = override_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let mut cur = fs::read_to_string(&override_path)
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .filter(Value::is_object)
        .unwrap_or_else(|| serde_json::json!({}));

    if let (Some(cur_obj), Some(patch_obj)) = (cur.as_object_mut(), patch.as_object()) {
        if let Some(ap) = patch_obj.get("activeProfile") {
            cur_obj.insert("activeProfile".into(), ap.clone());
        }
        for sub_key in ["schedule", "promotion", "learning"] {
            if let Some(sub_patch) = patch_obj.get(sub_key).and_then(Value::as_object) {
                let entry = cur_obj
                    .entry(sub_key.to_owned())
                    .or_insert_with(|| serde_json::json!({}));
                if let Some(entry_obj) = entry.as_object_mut() {
                    for (k, v) in sub_patch {
                        entry_obj.insert(k.clone(), v.clone());
                    }
                }
            }
        }
    }

    if let Ok(pretty) = serde_json::to_string_pretty(&cur) {
        let _ = fs::write(&override_path, pretty);
    }
    load_goals_config(repo_root)
}
