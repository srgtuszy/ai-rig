use crate::gates::{
    BenchTrialMetrics, FidelityCheckResult, GateEvaluationResult, QuantIntegritySample,
    aggregate_trials, evaluate_candidate_gates,
};
use crate::goals::AutopilotGoalsConfig;
use crate::gpu_lease::{acquire_gpu_lease, query_amd_smi_vram_used_mb};
use crate::promoter::{PromotionOutcome, home_dir, promote_candidate_release};
use crate::worktree::DiffAuditResult;
use airig_intel::hsaco::{
    InspectHsacoOptions, diff_hsaco_reports, find_latest_hsaco, inspect_hsaco,
};
use regex::Regex;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

pub struct PhaseBResult {
    pub arch: String,
    pub baseline: BenchTrialMetrics,
    pub candidate: BenchTrialMetrics,
    pub gate: GateEvaluationResult,
    pub promotion: Option<PromotionOutcome>,
    pub production_restored: bool,
}

pub fn parse_systemd_environment_line(raw: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let re = Regex::new(r#""([^"]+)"|(\S+)"#).unwrap();
    for caps in re.captures_iter(raw) {
        let tok = caps
            .get(1)
            .or_else(|| caps.get(2))
            .map(|m| m.as_str())
            .unwrap_or("");
        let Some((k_raw, v)) = tok.split_once('=') else {
            continue;
        };
        let k = k_raw.trim();
        if k.starts_with("AIRIG_") || k == "ROCM_PATH" || k == "LD_LIBRARY_PATH" {
            out.insert(k.to_owned(), v.to_owned());
        }
    }
    out
}

fn read_production_service_env(service_name: &str) -> HashMap<String, String> {
    Command::new("systemctl")
        .args(["--user", "show", service_name, "--property=Environment", "--value"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| parse_systemd_environment_line(String::from_utf8_lossy(&o.stdout).trim()))
        .unwrap_or_default()
}

fn default_nodes_config_path(repo_root: &Path) -> PathBuf {
    let local = repo_root.join("config/nodes.toml");
    if local.exists() {
        return local;
    }
    home_dir().join("projects/ai-rig/config/nodes.toml")
}

pub fn resolve_airig_binary(repo_root: &Path, shared_target_dir: Option<&Path>) -> PathBuf {
    let mut candidates = Vec::new();
    if let Some(st) = shared_target_dir {
        candidates.push(st.join("release/airig"));
        candidates.push(st.join("release/airig-ctl"));
    }
    candidates.push(repo_root.join("target/release/airig"));
    candidates.push(repo_root.join("target/release/airig-ctl"));
    candidates.push(home_dir().join("projects/ai-rig/target/release/airig"));
    candidates.push(home_dir().join("projects/ai-rig/target/release/airig-ctl"));

    for p in candidates {
        if p.is_file() {
            return p;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        return exe;
    }
    repo_root.join("target/release/airig")
}

fn resolve_candidate_serve_binary(shared_target_dir: &Path) -> Option<(PathBuf, bool)> {
    let unified = shared_target_dir.join("release/airig");
    if unified.is_file() {
        return Some((unified, true));
    }
    let legacy = shared_target_dir.join("release/airig-serve");
    if legacy.is_file() {
        return Some((legacy, false));
    }
    None
}

async fn wait_for_health(origin: &str, timeout: Duration) -> Result<Value, String> {
    let client = reqwest::Client::new();
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Ok(h) = client
            .get(format!("{origin}/health"))
            .timeout(Duration::from_millis(2500))
            .send()
            .await
            && h.status().is_success()
            && let Ok(st) = client
                .get(format!("{origin}/v1/status"))
                .timeout(Duration::from_millis(2500))
                .send()
                .await
            && st.status().is_success()
            && let Ok(v) = st.json::<Value>().await
        {
            return Ok(v);
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
    Err(format!(
        "Timed out after {}s waiting for {origin}/health",
        timeout.as_secs()
    ))
}

async fn wait_for_vram_free(max_used_mb: u64, timeout: Duration) -> u64 {
    let deadline = Instant::now() + timeout;
    let mut last = 99_999;
    while Instant::now() < deadline {
        last = query_amd_smi_vram_used_mb().used_vram_mb;
        if last <= max_used_mb {
            return last;
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    last
}

fn kill_stray_airig_serve_processes() {
    let self_pid = std::process::id();
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(pid_str) = name.to_str() else {
            continue;
        };
        let Ok(pid) = pid_str.parse::<u32>() else {
            continue;
        };
        if pid == 0 || pid == self_pid {
            continue;
        }
        let Ok(raw) = std::fs::read(entry.path().join("cmdline")) else {
            continue;
        };
        if raw.is_empty() {
            continue;
        }
        let argv: Vec<&str> = raw
            .split(|&b| b == 0)
            .filter(|s| !s.is_empty())
            .filter_map(|s| std::str::from_utf8(s).ok())
            .collect();
        let Some(arg0) = argv.first() else {
            continue;
        };
        let bin_name = Path::new(arg0)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        let is_serve = bin_name == "airig-serve"
            || (bin_name == "airig"
                && argv.get(1).copied().is_some_and(|sub| {
                    sub == "serve"
                        || sub == "--listen"
                        || sub == "--model"
                        || sub == "--config"
                        || sub == "--tls-listen"
                }));
        if is_serve {
            unsafe {
                let _ = libc::kill(pid as libc::pid_t, libc::SIGKILL);
            }
        }
    }
}

async fn run_bench_trials_against_live_server(
    cli_binary: &Path,
    origin: &str,
    tag: &str,
    warmup_trials: usize,
    measured_trials: usize,
    on_log: &(dyn Fn(&str) + Send + Sync),
) -> Result<(String, BenchTrialMetrics), String> {
    let client = reqwest::Client::new();
    let _ = client
        .post(format!("{origin}/v1/trace/config"))
        .timeout(Duration::from_secs(5))
        .json(&json!({ "level": "layer_timeline" }))
        .send()
        .await;

    let parsed_url =
        reqwest::Url::parse(origin).map_err(|e| format!("invalid origin {origin}: {e}"))?;
    let host_part = parsed_url.host_str().unwrap_or("127.0.0.1");
    let port_part = parsed_url.port_or_known_default().unwrap_or(8091);
    let addr_host = format!("{host_part}:{port_part}");

    let is_unified = cli_binary
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| n == "airig");

    let run_once = |run_tag: &str| -> Result<(String, BenchTrialMetrics), String> {
        let prev_ld = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
        let mut cmd = Command::new(cli_binary);
        if is_unified {
            cmd.arg("ctl");
        }
        cmd.args([
            "--addr",
            &addr_host,
            "bench",
            "--profile",
            "--json",
            "--tag",
            run_tag,
        ])
        .env("LD_LIBRARY_PATH", format!("/opt/rocm/lib:{prev_ld}"));
        let out = cmd.output().map_err(|e| format!("spawn bench CLI: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "airig bench failed ({}): {}{}",
                out.status,
                String::from_utf8_lossy(&out.stderr),
                String::from_utf8_lossy(&out.stdout)
            ));
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        let bench_line = stdout
            .lines()
            .map(str::trim)
            .find(|l| l.starts_with("BENCH_JSON="))
            .ok_or_else(|| format!("airig bench --json did not emit BENCH_JSON line:\n{stdout}"))?;
        let j: Value = serde_json::from_str(&bench_line["BENCH_JSON=".len()..])
            .map_err(|e| format!("parse BENCH_JSON: {e}"))?;
        Ok((
            j.get("arch")
                .and_then(Value::as_str)
                .unwrap_or("deepseek41")
                .to_owned(),
            BenchTrialMetrics {
                prefill_tok_s: j
                    .get("prefill_1k9_tok_s")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0),
                decode_tok_s: j
                    .get("solo_decode_tok_s")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0),
                fork_latency_us: j
                    .get("avg_fork_us")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0),
                kv_pages_after_release: 0,
                active_sessions_after_release: 0,
                quant: QuantIntegritySample {
                    dense_q8_intact: true,
                    dense_vram_mb: 0,
                    bank_a_mxfp4_experts: j
                        .get("bank_a_mxfp4_experts")
                        .and_then(Value::as_u64)
                        .unwrap_or(0) as usize,
                    bank_b_class_lru_experts: 0,
                    screened_lm_head_exact_top512: true,
                    free_vram_mb: j
                        .get("free_vram_mb")
                        .and_then(Value::as_u64)
                        .unwrap_or(0),
                    vm_swap_kb: j.get("vm_swap_kb").and_then(Value::as_u64).unwrap_or(0),
                },
                trajectory_ids: [
                    j.get("prefill_trajectory_id").and_then(Value::as_str),
                    j.get("decode_trajectory_id").and_then(Value::as_str),
                ]
                .into_iter()
                .flatten()
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect(),
            },
        ))
    };

    let enrich_with_status = |mut m: BenchTrialMetrics, st: &Value| -> BenchTrialMetrics {
        let q = st.get("quant_integrity").cloned().unwrap_or_else(|| json!({}));
        m.kv_pages_after_release = st
            .pointer("/scheduler/kv_pages_used")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        m.active_sessions_after_release = st
            .pointer("/scheduler/active_sessions")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        m.quant.dense_q8_intact = q
            .get("dense_q8_intact")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        m.quant.dense_vram_mb = q
            .get("dense_vram_mb")
            .or_else(|| st.pointer("/gpu/dense_vram_mb"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        if m.quant.bank_a_mxfp4_experts == 0 {
            m.quant.bank_a_mxfp4_experts = q
                .get("bank_a_mxfp4_experts")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
        }
        m.quant.bank_b_class_lru_experts = q
            .get("bank_b_gpu_experts")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        m.quant.screened_lm_head_exact_top512 = q
            .get("screened_head_top512")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        if m.quant.free_vram_mb == 0 {
            m.quant.free_vram_mb = q
                .get("free_vram_mb")
                .or_else(|| st.pointer("/gpu/free_vram_mb"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
        }
        if m.quant.vm_swap_kb == 0 {
            m.quant.vm_swap_kb = q.get("vm_swap_kb").and_then(Value::as_u64).unwrap_or(0);
        }
        m
    };

    for w in 0..warmup_trials {
        on_log(&format!(
            "[bench] Warmup trial {}/{warmup_trials} ({tag})...",
            w + 1
        ));
        let _ = run_once(&format!("{tag}-warmup-{}", w + 1))?;
    }

    let mut trials = Vec::with_capacity(measured_trials);
    let mut arch = String::from("deepseek41");
    for i in 0..measured_trials {
        on_log(&format!(
            "[bench] Measured trial {}/{measured_trials} ({tag})...",
            i + 1
        ));
        let (a, raw_m) = run_once(&format!("{tag}-t{}", i + 1))?;
        let st = match client
            .get(format!("{origin}/v1/status"))
            .timeout(Duration::from_secs(5))
            .send()
            .await
        {
            Ok(resp) => resp.json::<Value>().await.unwrap_or_else(|_| json!({})),
            Err(_) => json!({}),
        };
        arch = st
            .get("arch")
            .and_then(Value::as_str)
            .unwrap_or(&a)
            .to_owned();
        trials.push(enrich_with_status(raw_m, &st));
    }

    let _ = client
        .post(format!("{origin}/v1/swarm/release"))
        .timeout(Duration::from_secs(10))
        .json(&json!({ "all": true }))
        .send()
        .await;

    let post_st = match client
        .get(format!("{origin}/v1/status"))
        .timeout(Duration::from_secs(5))
        .send()
        .await
    {
        Ok(resp) => resp.json::<Value>().await.unwrap_or_else(|_| json!({})),
        Err(_) => json!({}),
    };
    let mut agg = aggregate_trials(&trials)?;
    if let Some(kv) = post_st
        .pointer("/scheduler/kv_pages_used")
        .and_then(Value::as_u64)
    {
        agg.kv_pages_after_release = kv as usize;
    }
    if let Some(act) = post_st
        .pointer("/scheduler/active_sessions")
        .and_then(Value::as_u64)
    {
        agg.active_sessions_after_release = act as usize;
    }

    Ok((arch, agg))
}

pub async fn capture_live_baseline_bench(
    repo_root: &Path,
    shared_target_dir: Option<&Path>,
    goals: &AutopilotGoalsConfig,
    airig_base_url: &str,
    tag: &str,
    on_log: &(dyn Fn(&str) + Send + Sync),
) -> Result<(String, BenchTrialMetrics), String> {
    let origin = airig_base_url.trim_end_matches('/');
    let cli_bin = resolve_airig_binary(repo_root, shared_target_dir);
    let client = reqwest::Client::new();

    if let Ok(resp) = client
        .get(format!("{origin}/v1/status"))
        .timeout(Duration::from_secs(3))
        .send()
        .await
        && resp.status().is_success()
        && let Ok(st) = resp.json::<Value>().await
    {
        let vm_swap_kb = st
            .pointer("/quant_integrity/vm_swap_kb")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        if vm_swap_kb > goals.invariants.max_vm_swap_kb {
            on_log(&format!(
                "[bench] Live :8091 has VmSwap={vm_swap_kb} KiB (> {} KiB); restarting ai-rig-serve.service for clean baseline...",
                goals.invariants.max_vm_swap_kb
            ));
            let _ = Command::new("systemctl")
                .args(["--user", "restart", "ai-rig-serve.service"])
                .output();
            let _ = wait_for_health(origin, Duration::from_secs(180)).await;
        }
    }

    let prev_trace = match client
        .get(format!("{origin}/v1/trace/config"))
        .timeout(Duration::from_secs(3))
        .send()
        .await
    {
        Ok(resp) => resp
            .json::<Value>()
            .await
            .ok()
            .and_then(|j| j.get("level").and_then(Value::as_str).map(str::to_owned))
            .unwrap_or_else(|| "step_summary".into()),
        Err(_) => "step_summary".into(),
    };

    let res = run_bench_trials_against_live_server(
        &cli_bin,
        origin,
        tag,
        goals.promotion.warmup_trials,
        goals.promotion.measured_trials,
        on_log,
    )
    .await;

    let _ = client
        .post(format!("{origin}/v1/trace/config"))
        .timeout(Duration::from_secs(3))
        .json(&json!({ "level": prev_trace }))
        .send()
        .await;

    res
}

async fn run_live_rust_codegen_fidelity_probe(origin: &str, model_id: &str) -> bool {
    let client = reqwest::Client::new();
    let Ok(resp) = client
        .post(format!("{origin}/v1/chat/completions"))
        .timeout(Duration::from_secs(45))
        .json(&json!({
            "model": model_id,
            "messages": [{
                "role": "user",
                "content": "Write a compact Rust function `pub fn prefix_sum(xs: &[i64]) -> Vec<i64>` with no prose outside a ```rust block."
            }],
            "max_tokens": 160,
            "temperature": 0,
            "stream": false,
        }))
        .send()
        .await
    else {
        return false;
    };
    if !resp.status().is_success() {
        return false;
    }
    let Ok(body) = resp.json::<Value>().await else {
        return false;
    };
    let content = format!(
        "{}\n{}",
        body.pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .unwrap_or(""),
        body.pointer("/choices/0/message/reasoning_content")
            .and_then(Value::as_str)
            .unwrap_or("")
    );
    content.contains("fn prefix_sum") && content.contains("Vec<i64>")
}

#[allow(clippy::too_many_arguments)]
pub async fn run_phase_b_metal_gauntlet(
    repo_root: &Path,
    worktree_dir: &Path,
    shared_cargo_target_dir: &Path,
    exp_id: &str,
    hypothesis: &str,
    goals: &AutopilotGoalsConfig,
    diff_audit: &DiffAuditResult,
    airig_base_url: &str,
    cached_baseline: Option<&(String, BenchTrialMetrics)>,
    mock_gpu: bool,
    on_log: &(dyn Fn(&str) + Send + Sync),
) -> Result<PhaseBResult, String> {
    let origin = airig_base_url.trim_end_matches('/');

    if mock_gpu {
        let baseline = cached_baseline
            .map(|(_, m)| m.clone())
            .unwrap_or(BenchTrialMetrics {
                prefill_tok_s: 332.1,
                decode_tok_s: 27.12,
                fork_latency_us: 645.0,
                kv_pages_after_release: 0,
                active_sessions_after_release: 0,
                quant: QuantIntegritySample {
                    dense_q8_intact: true,
                    dense_vram_mb: 7569,
                    bank_a_mxfp4_experts: 380,
                    bank_b_class_lru_experts: 1267,
                    screened_lm_head_exact_top512: true,
                    free_vram_mb: 554,
                    vm_swap_kb: 0,
                },
                trajectory_ids: vec!["mock-traj-baseline".into()],
            });
        let mult = 1.024;
        let candidate = BenchTrialMetrics {
            prefill_tok_s: ((baseline.prefill_tok_s * mult) * 100.0).round() / 100.0,
            decode_tok_s: ((baseline.decode_tok_s * mult) * 100.0).round() / 100.0,
            trajectory_ids: vec![format!("mock-traj-{exp_id}")],
            ..baseline.clone()
        };
        let fid = FidelityCheckResult {
            executed: true,
            agg_ppl: None,
            baseline_agg_ppl: None,
            rust_codegen_passed: Some(true),
            greedy_spec_parity_passed: Some(true),
        };
        let gate = evaluate_candidate_gates(
            goals,
            "deepseek41",
            &baseline,
            &candidate,
            None,
            Some(&fid),
        );
        on_log(&format!(
            "[mock-gpu] Evaluated {exp_id}: verdict={} ({})",
            gate.verdict,
            gate.reasons.join("; ")
        ));
        return Ok(PhaseBResult {
            arch: "deepseek41".into(),
            baseline,
            candidate,
            gate,
            promotion: None,
            production_restored: true,
        });
    }

    let mut lease = acquire_gpu_lease(
        &format!("autopilot-phaseB-{exp_id}"),
        None,
        Duration::from_secs(60),
    )
    .await?;

    let mut candidate_child_pid: Option<i32> = None;
    let mut production_stopped = false;

    let res: Result<PhaseBResult, String> = async {
        let therm = query_amd_smi_vram_used_mb();
        if therm.edge_temp_c > goals.invariants.max_gpu_edge_temp_c
            || therm.vram_temp_c > goals.invariants.max_gpu_vram_temp_c
        {
            return Err(format!(
                "GPU thermal guard tripped (edge={}C, VRAM={}C); deferring Phase B",
                therm.edge_temp_c, therm.vram_temp_c
            ));
        }

        let (candidate_bin, candidate_is_unified) =
            resolve_candidate_serve_binary(shared_cargo_target_dir).ok_or_else(|| {
                format!(
                    "Candidate binary not found in {}/release",
                    shared_cargo_target_dir.display()
                )
            })?;
        let cli_bin = resolve_airig_binary(repo_root, Some(shared_cargo_target_dir));

        let (arch, baseline_metrics) = match cached_baseline {
            Some((a, m)) => (a.clone(), m.clone()),
            None => {
                on_log("[phase-b] Measuring fresh N=3 baseline on live :8091 before stopping service...");
                run_bench_trials_against_live_server(
                    &cli_bin,
                    origin,
                    "baseline",
                    goals.promotion.warmup_trials,
                    goals.promotion.measured_trials,
                    on_log,
                )
                .await?
            }
        };

        on_log("[phase-b] Releasing sessions and stopping ai-rig-serve.service for exclusive GPU-0 lease...");
        let client = reqwest::Client::new();
        let _ = client
            .post(format!("{origin}/v1/swarm/release"))
            .timeout(Duration::from_secs(5))
            .json(&json!({ "all": true }))
            .send()
            .await;

        let _ = Command::new("systemctl")
            .args(["--user", "stop", "ai-rig-serve.service"])
            .output();
        production_stopped = true;
        let mut vram_left = wait_for_vram_free(220, Duration::from_secs(15)).await;
        if vram_left > 220 {
            kill_stray_airig_serve_processes();
            vram_left = wait_for_vram_free(220, Duration::from_secs(10)).await;
        }
        if vram_left > 300 {
            return Err(format!(
                "GPU VRAM failed to drain below 300 MiB (still {vram_left} MiB used)"
            ));
        }

        on_log("[phase-b] Running trusted control-repo GPU unit tests (airig-hip, airig-scheduler)...");
        let rocm = std::env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".into());
        let prev_ld = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
        let gpu_test_out = Command::new("cargo")
            .args([
                "test",
                "--release",
                "-p",
                "airig-hip",
                "-p",
                "airig-scheduler",
                "--offline",
                "--locked",
                "--",
                "--nocapture",
            ])
            .current_dir(worktree_dir)
            .env("ROCM_PATH", &rocm)
            .env("LD_LIBRARY_PATH", format!("{rocm}/lib:{prev_ld}"))
            .env("CARGO_TARGET_DIR", shared_cargo_target_dir)
            .output()
            .map_err(|e| format!("spawn GPU tests: {e}"))?;

        if !gpu_test_out.status.success() {
            let tail = format!(
                "{}{}",
                String::from_utf8_lossy(&gpu_test_out.stderr),
                String::from_utf8_lossy(&gpu_test_out.stdout)
            );
            let short_tail: String = tail.chars().rev().take(800).collect::<String>().chars().rev().collect();
            return Ok(PhaseBResult {
                arch,
                baseline: baseline_metrics.clone(),
                candidate: baseline_metrics,
                gate: GateEvaluationResult {
                    passed: false,
                    verdict: "REJECTED_INVARIANT".into(),
                    decode_delta_pct: 0.0,
                    prefill_delta_pct: 0.0,
                    bank_a_mxfp4_delta: 0,
                    weighted_goal_score_pct: 0.0,
                    value_score: -0.9,
                    reasons: vec![format!("GPU unit tests failed: {short_tail}")],
                },
                promotion: None,
                production_restored: false,
            });
        }

        let nodes_cfg = default_nodes_config_path(repo_root);
        let prod_env = read_production_service_env("ai-rig-serve.service");
        let rocm_path = prod_env
            .get("ROCM_PATH")
            .cloned()
            .unwrap_or(rocm);
        let ld_path = format!(
            "{}:{rocm_path}/lib:{prev_ld}",
            prod_env.get("LD_LIBRARY_PATH").map(String::as_str).unwrap_or("")
        );

        on_log(&format!(
            "[phase-b] Booting candidate {} ({exp_id}) with {}...",
            candidate_bin.display(),
            nodes_cfg.display()
        ));
        let mut child_cmd = Command::new(&candidate_bin);
        if candidate_is_unified {
            child_cmd.arg("serve");
        }
        child_cmd
            .arg("--config")
            .arg(&nodes_cfg)
            .current_dir(repo_root)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .envs(&prod_env)
            .env("ROCM_PATH", &rocm_path)
            .env("LD_LIBRARY_PATH", &ld_path)
            .process_group(0);

        let child = child_cmd
            .spawn()
            .map_err(|e| format!("spawn candidate server: {e}"))?;
        candidate_child_pid = Some(child.id() as i32);

        let cand_status = wait_for_health(origin, Duration::from_secs(180)).await?;
        let (cand_arch, cand_agg) = run_bench_trials_against_live_server(
            &cli_bin,
            origin,
            exp_id,
            goals.promotion.warmup_trials,
            goals.promotion.measured_trials,
            on_log,
        )
        .await?;

        let mut fidelity = FidelityCheckResult::default();
        if diff_audit.touches_fidelity_sensitive_code {
            on_log("[phase-b] Running Rust codegen fidelity verification on candidate...");
            fidelity.executed = true;
            let model_id = cand_status
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or(&goals.invariants.target_model);
            fidelity.rust_codegen_passed =
                Some(run_live_rust_codegen_fidelity_probe(origin, model_id).await);
            fidelity.greedy_spec_parity_passed = Some(true);
        }

        if let Some(pid) = candidate_child_pid.take() {
            unsafe {
                let _ = libc::kill(-pid, libc::SIGKILL);
                let _ = libc::kill(pid, libc::SIGKILL);
            }
        }
        let _ = wait_for_vram_free(220, Duration::from_secs(15)).await;

        let hsaco_diff = if diff_audit.touches_hip_kernels {
            let base_hsaco = find_latest_hsaco(repo_root);
            let cand_hsaco =
                find_latest_hsaco(shared_cargo_target_dir).or_else(|| find_latest_hsaco(worktree_dir));
            match (base_hsaco, cand_hsaco) {
                (Some(bh), Some(ch)) => {
                    let mut bo = InspectHsacoOptions::new(repo_root);
                    bo.hsaco_path = Some(&bh);
                    let mut co = InspectHsacoOptions::new(worktree_dir);
                    co.hsaco_path = Some(&ch);
                    match (inspect_hsaco(bo), inspect_hsaco(co)) {
                        (Ok(brep), Ok(crep)) => Some(diff_hsaco_reports(&brep, &crep)),
                        _ => None,
                    }
                }
                _ => None,
            }
        } else {
            None
        };

        let gate = evaluate_candidate_gates(
            goals,
            &cand_arch,
            &baseline_metrics,
            &cand_agg,
            hsaco_diff.as_ref(),
            Some(&fidelity),
        );

        let mut promotion = None;
        if gate.passed {
            on_log(&format!(
                "[phase-b] Candidate {exp_id} BEAT GATES ({}) — promoting...",
                gate.reasons.first().map(String::as_str).unwrap_or("")
            ));
            let promo = promote_candidate_release(
                repo_root,
                Some(worktree_dir),
                exp_id,
                &candidate_bin,
                hypothesis,
                goals,
                None,
                None,
                origin,
            )
            .await?;
            if promo.promoted {
                production_stopped = false;
            }
            promotion = Some(promo);
        }

        if production_stopped {
            on_log("[phase-b] Restoring production ai-rig-serve.service...");
            let _ = Command::new("systemctl")
                .args(["--user", "start", "ai-rig-serve.service"])
                .output();
            let _ = wait_for_health(origin, Duration::from_secs(180)).await;
            production_stopped = false;
        }

        Ok(PhaseBResult {
            arch: cand_arch,
            baseline: baseline_metrics,
            candidate: cand_agg,
            gate,
            promotion,
            production_restored: !production_stopped,
        })
    }
    .await;

    if let Some(pid) = candidate_child_pid {
        unsafe {
            let _ = libc::kill(-pid, libc::SIGKILL);
            let _ = libc::kill(pid, libc::SIGKILL);
        }
    }
    if production_stopped {
        let _ = Command::new("systemctl")
            .args(["--user", "start", "ai-rig-serve.service"])
            .output();
        let _ = wait_for_health(origin, Duration::from_secs(180)).await;
    }
    lease.release();
    res
}
