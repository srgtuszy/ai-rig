use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelWatchCandidate {
    pub model_id: String,
    pub author: String,
    pub downloads: u64,
    pub likes: u64,
    pub last_modified: String,
    pub url: String,
    pub estimated_total_params_b: Option<f64>,
    pub estimated_active_params_b: Option<f64>,
    pub is_moe: bool,
    pub backend_compatibility: String,
    pub rig_fit_tier: String,
    pub est_decode_tok_s: String,
    pub recommendation_score: u32,
    pub rationale: String,
    pub user_state: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelWatchState {
    pub last_scan_timestamp: Option<String>,
    pub advisory_only: bool,
    pub candidates: Vec<ModelWatchCandidate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

fn sanitize_plain_text(input: &str, max_len: usize) -> String {
    input
        .chars()
        .filter(|&c| ('\x20'..='\x7E').contains(&c))
        .take(max_len)
        .collect()
}

fn parse_param_scale_from_name(id: &str) -> (Option<f64>, Option<f64>, bool) {
    let re_tot = Regex::new(r"(\d+(?:\.\d+)?)\s*[Bb]").unwrap();
    let re_act = Regex::new(r"-[Aa](\d+(?:\.\d+)?)[Bb]").unwrap();
    let re_moe = Regex::new(r"(?i)moe|deepseek-v[34]|qwen[34].*-a\d|glm-5").unwrap();

    let total_b = re_tot
        .captures(id)
        .and_then(|c| c[1].parse::<f64>().ok());
    let active_b = re_act
        .captures(id)
        .and_then(|c| c[1].parse::<f64>().ok());
    let is_moe = active_b.is_some() || re_moe.is_match(id);
    (total_b, active_b, is_moe)
}

#[allow(clippy::type_complexity)]
fn evaluate_gigachad_roofline(
    model_id: &str,
    tags: &[String],
) -> (Option<f64>, Option<f64>, bool, String, String, String, u32, String) {
    let id_low = model_id.to_ascii_lowercase();
    let tag_str = tags.join(" ").to_ascii_lowercase();
    let (total_b, active_b, is_moe) = parse_param_scale_from_name(model_id);

    let backend_compatibility = if id_low.contains("deepseek-v4") || tag_str.contains("deepseek41")
    {
        "native_deepseek41"
    } else if id_low.contains("qwen4")
        || id_low.contains("qwen3.8")
        || id_low.contains("qwen3_next")
    {
        "native_qwen4exp"
    } else if id_low.contains("glm-5") || id_low.contains("glm5") {
        "native_glm5next"
    } else {
        "new_backend_required"
    };

    let eff_total_b = total_b.or_else(|| id_low.contains("deepseek-v4").then_some(685.0));
    let eff_active_b = active_b.or_else(|| {
        if is_moe {
            eff_total_b.map(|t| (t * 0.055).round().max(3.0))
        } else {
            eff_total_b
        }
    });

    let mut rig_fit_tier = "harex_hybrid_vram_ddr5_nvme";
    let mut est_decode_tok_s = "18-30 tok/s (spec_k=4)";
    let mut score: i32 = 50;

    if let Some(tot) = eff_total_b {
        if tot <= 42.0 {
            rig_fit_tier = "100pct_vram";
            est_decode_tok_s = if eff_active_b.is_some_and(|a| a <= 4.0) {
                "125-155 tok/s (100% VRAM)"
            } else {
                "28-55 tok/s (100% VRAM)"
            };
            score += 25;
        } else if tot <= 120.0 {
            rig_fit_tier = "ddr5_warm_fit";
            est_decode_tok_s = "55-90 tok/s (VRAM + 64GiB DDR5)";
            score += 22;
        } else if tot <= 800.0 && is_moe {
            rig_fit_tier = "harex_hybrid_vram_ddr5_nvme";
            est_decode_tok_s = "22-32 tok/s (H-AREX Q8_0 + MXFP4 + 2xNVMe)";
            score += 20;
        } else if tot > 800.0 {
            rig_fit_tier = "exceeds_single_node_sweet_spot";
            est_decode_tok_s = "< 12 tok/s (NVMe-bound)";
            score -= 15;
        }
    }

    if backend_compatibility != "new_backend_required" {
        score += 20;
    }
    let re_code = Regex::new(r"(?i)coder|code|flash|instruct|r1|v4|qwen4|glm-5").unwrap();
    let re_quant = Regex::new(r"(?i)gguf|mxfp4|imatrix").unwrap();
    if re_code.is_match(model_id) {
        score += 10;
    }
    if re_quant.is_match(&format!("{model_id} {tag_str}")) {
        score += 8;
    }

    let compat_note = if backend_compatibility == "new_backend_required" {
        "Requires new EngineBackend / GGUF arch wiring".to_owned()
    } else {
        format!(
            "Compatible with existing {} backend",
            backend_compatibility.trim_start_matches("native_")
        )
    };
    let scale_note = match (eff_total_b, eff_active_b) {
        (Some(tot), Some(act)) => format!("~{tot}B total (~{act}B active)"),
        (Some(tot), None) => format!("~{tot}B total"),
        _ => "Param count unspecified in ID".into(),
    };
    let rationale = format!(
        "{compat_note} | {scale_note} | Fit: {} ({est_decode_tok_s})",
        rig_fit_tier.replace('_', " ")
    );

    (
        eff_total_b,
        eff_active_b,
        is_moe,
        backend_compatibility.into(),
        rig_fit_tier.into(),
        est_decode_tok_s.into(),
        score.clamp(0, 100) as u32,
        rationale,
    )
}

pub fn load_model_watch_state(repo_root: &Path) -> ModelWatchState {
    let p = repo_root.join("knowledge/model_watch.json");
    fs::read_to_string(&p)
        .ok()
        .and_then(|s| serde_json::from_str::<ModelWatchState>(&s).ok())
        .map(|mut st| {
            st.advisory_only = true;
            st
        })
        .unwrap_or(ModelWatchState {
            last_scan_timestamp: None,
            advisory_only: true,
            candidates: Vec::new(),
            last_error: None,
        })
}

pub fn update_model_watch_item_status(
    repo_root: &Path,
    model_id: &str,
    user_state: &str,
) -> ModelWatchState {
    let mut st = load_model_watch_state(repo_root);
    for c in &mut st.candidates {
        if c.model_id == model_id {
            c.user_state = user_state.to_owned();
        }
    }
    let p = repo_root.join("knowledge/model_watch.json");
    if let Some(parent) = p.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(pretty) = serde_json::to_string_pretty(&st) {
        let _ = fs::write(&p, pretty);
    }
    st
}

fn iso_timestamp_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("{secs}")
}

pub async fn run_advisory_model_scout_scan(
    repo_root: &Path,
    orgs: &[String],
) -> ModelWatchState {
    let prev = load_model_watch_state(repo_root);
    let mut prev_status: HashMap<String, String> = HashMap::new();
    for c in &prev.candidates {
        prev_status.insert(c.model_id.clone(), c.user_state.clone());
    }

    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(8))
        .user_agent("ai-rig-advisory-model-scout/0.2")
        .build()
        .unwrap_or_default();

    let re_skip = Regex::new(r"(?i)whisper|tts|asr|rerank|embed|clip|vae|flux|sdxl").unwrap();
    let mut found: HashMap<String, ModelWatchCandidate> = HashMap::new();
    let mut last_error: Option<String> = None;

    for org in orgs {
        let safe_org: String = org
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
            .collect();
        if safe_org.is_empty() {
            continue;
        }
        let url = format!(
            "https://huggingface.co/api/models?author={safe_org}&sort=lastModified&direction=-1&limit=12"
        );
        match client
            .get(&url)
            .header("Accept", "application/json")
            .send()
            .await
        {
            Ok(resp) if resp.status().is_success() => {
                let Ok(bytes) = resp.bytes().await else {
                    continue;
                };
                if bytes.len() > 2 * 1024 * 1024 {
                    continue;
                }
                let Ok(Value::Array(items)) = serde_json::from_slice::<Value>(&bytes) else {
                    continue;
                };
                for item in items {
                    let raw_id = item
                        .get("id")
                        .or_else(|| item.get("modelId"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let model_id = sanitize_plain_text(raw_id, 120);
                    if model_id.is_empty()
                        || !model_id.contains('/')
                        || re_skip.is_match(&model_id)
                    {
                        continue;
                    }
                    let tags: Vec<String> = item
                        .get("tags")
                        .and_then(Value::as_array)
                        .map(|arr| {
                            arr.iter()
                                .take(20)
                                .filter_map(Value::as_str)
                                .map(|t| sanitize_plain_text(t, 40))
                                .collect()
                        })
                        .unwrap_or_default();
                    let (
                        est_tot,
                        est_act,
                        is_moe,
                        backend_compat,
                        fit_tier,
                        est_dec,
                        rec_score,
                        rationale,
                    ) = evaluate_gigachad_roofline(&model_id, &tags);
                    let slug = model_id.split('/').nth(1).unwrap_or("");
                    let model_url = format!("https://huggingface.co/{safe_org}/{slug}");
                    let user_state = prev_status
                        .get(&model_id)
                        .cloned()
                        .unwrap_or_else(|| "new".into());
                    found.insert(
                        model_id.clone(),
                        ModelWatchCandidate {
                            model_id,
                            author: safe_org.clone(),
                            downloads: item
                                .get("downloads")
                                .and_then(Value::as_u64)
                                .unwrap_or(0),
                            likes: item.get("likes").and_then(Value::as_u64).unwrap_or(0),
                            last_modified: sanitize_plain_text(
                                item.get("lastModified")
                                    .and_then(Value::as_str)
                                    .unwrap_or(""),
                                40,
                            ),
                            url: model_url,
                            estimated_total_params_b: est_tot,
                            estimated_active_params_b: est_act,
                            is_moe,
                            backend_compatibility: backend_compat,
                            rig_fit_tier: fit_tier,
                            est_decode_tok_s: est_dec,
                            recommendation_score: rec_score,
                            rationale,
                            user_state,
                        },
                    );
                }
            }
            Ok(_) => {}
            Err(e) => {
                last_error = Some(sanitize_plain_text(&e.to_string(), 120));
            }
        }
    }

    let mut merged: Vec<ModelWatchCandidate> = if found.is_empty() {
        prev.candidates
    } else {
        found.into_values().collect()
    };
    merged.sort_by(|a, b| {
        b.recommendation_score
            .cmp(&a.recommendation_score)
            .then_with(|| b.likes.cmp(&a.likes))
    });
    merged.truncate(40);

    let next_state = ModelWatchState {
        last_scan_timestamp: Some(iso_timestamp_now()),
        advisory_only: true,
        last_error: if merged.is_empty() { last_error } else { None },
        candidates: merged,
    };
    let out_path = repo_root.join("knowledge/model_watch.json");
    if let Some(parent) = out_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(pretty) = serde_json::to_string_pretty(&next_state) {
        let _ = fs::write(&out_path, pretty);
    }
    next_state
}
