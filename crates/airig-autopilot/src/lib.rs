pub mod bench_runner;
pub mod gates;
pub mod goals;
pub mod gpu_lease;
pub mod learning_runner;
pub mod loop_runner;
pub mod model_scout;
pub mod promoter;
pub mod scheduler;
pub mod tools;
pub mod worktree;

use crate::goals::{load_goals_config, save_goals_override};
use crate::learning_runner::{get_learning_status, run_knowledge_consolidation};
use crate::loop_runner::{AutopilotEvent, run_autopilot_iteration};
use crate::model_scout::{
    load_model_watch_state, run_advisory_model_scout_scan, update_model_watch_item_status,
};
use crate::promoter::{inspect_binary_lineage, rollback_to_last_known_good};
use crate::scheduler::NightlyAutopilotScheduler;
use airig_intel::code_intel::resolve_project_root;
use airig_intel::knowledge::load_experiment_history;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub fn build_in_process_bootstrap(
    scheduler: &NightlyAutopilotScheduler,
    status: Value,
    hw_samples: Value,
    trajectories: Value,
    workload_shapes: Value,
) -> Value {
    let repo_root = scheduler.repo_root();
    let lineage = inspect_binary_lineage(None, None);
    let sched_state = scheduler.get_state();
    json!({
        "controlPlaneOnline": true,
        "airigOnline": true,
        "airigMode": "online",
        "status": status,
        "hwSamples": hw_samples,
        "trajectories": trajectories,
        "workloadShapes": workload_shapes,
        "experiments": load_experiment_history(repo_root),
        "modelWatch": load_model_watch_state(repo_root),
        "learningStatus": get_learning_status(repo_root, None),
        "goals": load_goals_config(repo_root),
        "autopilotState": {
            "running": sched_state.running,
            "phase": sched_state.phase,
            "iterationsTonight": sched_state.iterations_tonight,
            "consecutiveFailuresTonight": sched_state.consecutive_failures_tonight,
            "recentLogs": sched_state.recent_logs,
            "currentBinary": lineage.current_release_dir,
            "lastKnownGoodBinary": lineage.last_known_good_release_dir,
        }
    })
}

/// Handles `/v1/control/*` routes natively in-process without any `:8092` Node.js daemon.
pub async fn handle_in_process_control_action(
    scheduler: &Arc<NightlyAutopilotScheduler>,
    method: &str,
    route_path: &str,
    body: &[u8],
) -> Option<(u16, Value)> {
    let repo_root = scheduler.repo_root();
    let parse_body = || -> Value {
        if body.is_empty() {
            json!({})
        } else {
            serde_json::from_slice(body).unwrap_or_else(|_| json!({}))
        }
    };

    match (method, route_path) {
        ("GET", "/v1/control/health") => Some((
            200,
            json!({
                "ok": true,
                "service": "airig-control-plane-native",
                "controlPlaneOnline": true,
                "airigOnline": true,
            }),
        )),
        ("GET", "/v1/control/goals") => Some((200, json!(load_goals_config(repo_root)))),
        ("POST", "/v1/control/goals") => {
            let patch = parse_body();
            let updated = save_goals_override(repo_root, &patch);
            Some((200, json!(updated)))
        }
        ("POST", "/v1/control/autopilot/trigger") => {
            let b = parse_body();
            let mock_gpu = b.get("mockGpu").and_then(Value::as_bool).unwrap_or(false);
            match scheduler.trigger_manual_iteration(mock_gpu).await {
                Ok(()) => Some((
                    202,
                    json!({ "ok": true, "started": true, "mockGpu": mock_gpu }),
                )),
                Err(e) => Some((409, json!({ "error": e }))),
            }
        }
        ("POST", "/v1/control/autopilot/abort") => {
            scheduler.abort_active_run();
            Some((200, json!({ "ok": true })))
        }
        ("POST", "/v1/control/autopilot/rollback") => {
            let repo_owned = repo_root.to_path_buf();
            let _ = repo_owned;
            let out = tokio::task::spawn_blocking(|| rollback_to_last_known_good(None, None))
                .await
                .unwrap_or(crate::promoter::RollbackOutcome {
                    ok: false,
                    restored_from: None,
                    reason: "rollback task panicked".into(),
                });
            let code = if out.ok { 200 } else { 400 };
            Some((code, json!(out)))
        }
        ("GET", "/v1/control/learning/status") => {
            Some((200, get_learning_status(repo_root, None)))
        }
        ("POST", "/v1/control/learning/consolidate") => {
            match scheduler.trigger_knowledge_consolidation().await {
                Ok(report) => Some((200, json!({ "ok": true, "report": report }))),
                Err(e) => Some((500, json!({ "ok": false, "error": e }))),
            }
        }
        ("GET", "/v1/control/model-watch") => {
            Some((200, json!(load_model_watch_state(repo_root))))
        }
        ("POST", "/v1/control/model-watch/scan") => {
            let goals = load_goals_config(repo_root);
            let st = run_advisory_model_scout_scan(repo_root, &goals.model_scout.watched_orgs).await;
            Some((200, json!(st)))
        }
        ("POST", "/v1/control/model-watch/status") => {
            let b = parse_body();
            let model_id = b.get("modelId").and_then(Value::as_str).unwrap_or("");
            let user_state = b.get("userState").and_then(Value::as_str).unwrap_or("");
            if model_id.is_empty() || !matches!(user_state, "new" | "bookmarked" | "dismissed") {
                return Some((400, json!({ "error": "Invalid modelId or userState" })));
            }
            let st = update_model_watch_item_status(repo_root, model_id, user_state);
            Some((200, json!(st)))
        }
        _ => None,
    }
}

pub fn resolve_autopilot_repo_root(hint: Option<&Path>) -> PathBuf {
    if let Ok(raw) = std::env::var("AIRIG_REPO_ROOT")
        && !raw.trim().is_empty()
    {
        return PathBuf::from(raw.trim());
    }
    if let Some(h) = hint {
        let r = resolve_project_root(h);
        if r.join("knowledge").is_dir() {
            return r;
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let r = resolve_project_root(&cwd);
        if r.join("knowledge").is_dir() {
            return r;
        }
    }
    let manifest_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    if let Ok(canon) = std::fs::canonicalize(&manifest_root) {
        return canon;
    }
    manifest_root
}

pub async fn run_autopilot_cli(args: &[String]) -> i32 {
    let cmd = args.first().map(String::as_str).unwrap_or("run-once");
    let mock_gpu = args.iter().any(|a| a == "--mock-gpu");
    let repo_root = resolve_autopilot_repo_root(None);
    let airig_url = std::env::var("AIRIG_URL").unwrap_or_else(|_| "http://127.0.0.1:8091".into());

    match cmd {
        "run-once" => {
            let ev_cb = |ev: AutopilotEvent| {
                if let Some(m) = ev.message {
                    println!("{m}");
                }
            };
            match run_autopilot_iteration(
                &repo_root,
                None,
                &airig_url,
                None,
                None,
                mock_gpu,
                None,
                None,
                &ev_cb,
            )
            .await
            {
                Ok(out) => {
                    println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
                    0
                }
                Err(e) => {
                    eprintln!("autopilot run-once failed: {e}");
                    1
                }
            }
        }
        "scout" => {
            let goals = load_goals_config(&repo_root);
            let st =
                run_advisory_model_scout_scan(&repo_root, &goals.model_scout.watched_orgs).await;
            println!(
                "[scout] Advisory scan complete ({} candidates cached in knowledge/model_watch.json)",
                st.candidates.len()
            );
            for c in st.candidates.iter().take(8) {
                println!(
                    "  - [{}] {}: {}",
                    c.recommendation_score, c.model_id, c.rationale
                );
            }
            0
        }
        "consolidate" => {
            let goals = load_goals_config(&repo_root);
            match run_knowledge_consolidation(
                &repo_root,
                goals.learning.lookback_days,
                None,
                None,
                true,
            )
            .await
            {
                Ok((rep, _)) => {
                    println!("{}", serde_json::to_string_pretty(&rep).unwrap_or_default());
                    0
                }
                Err(e) => {
                    eprintln!("autopilot consolidate failed: {e}");
                    1
                }
            }
        }
        "rollback" => {
            let out = rollback_to_last_known_good(None, None);
            println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
            if out.ok { 0 } else { 1 }
        }
        "status" | "goals" => {
            let goals = load_goals_config(&repo_root);
            println!(
                "{}",
                serde_json::to_string_pretty(&goals).unwrap_or_default()
            );
            0
        }
        other => {
            eprintln!(
                "Unknown autopilot command '{other}'. Expected: run-once [--mock-gpu] | scout | consolidate | rollback | goals (Note: live Control Plane now runs natively inside `airig serve` on :8091)"
            );
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::bench_runner::parse_systemd_environment_line;
    use crate::gates::{
        BenchTrialMetrics, FidelityCheckResult, QuantIntegritySample, evaluate_candidate_gates,
    };
    use crate::goals::default_goals_config;
    use crate::loop_runner::compute_phase_a_steer_message;
    use crate::scheduler::{is_server_idle_for_autopilot, is_within_local_window_minutes};
    use crate::worktree::{audit_diff_text, is_path_writable_in_sandbox};

    fn sample_metrics(decode: f64, prefill: f64, bank_a: usize) -> BenchTrialMetrics {
        BenchTrialMetrics {
            prefill_tok_s: prefill,
            decode_tok_s: decode,
            fork_latency_us: 600.0,
            kv_pages_after_release: 0,
            active_sessions_after_release: 0,
            quant: QuantIntegritySample {
                dense_q8_intact: true,
                dense_vram_mb: 7569,
                bank_a_mxfp4_experts: bank_a,
                bank_b_class_lru_experts: 1381,
                screened_lm_head_exact_top512: true,
                free_vram_mb: 530,
                vm_swap_kb: 0,
            },
            trajectory_ids: vec!["traj-1".into()],
        }
    }

    #[test]
    fn test_sandbox_globs_and_diff_audit() {
        let cfg = default_goals_config();
        assert!(is_path_writable_in_sandbox(
            "crates/airig-cpu/src/kernels.rs",
            &cfg.sandbox
        ));
        assert!(!is_path_writable_in_sandbox("Cargo.toml", &cfg.sandbox));
        assert!(!is_path_writable_in_sandbox(
            "crates/airig-router/src/auth.rs",
            &cfg.sandbox
        ));
        assert!(!is_path_writable_in_sandbox(
            "crates/airig-autopilot/src/lib.rs",
            &cfg.sandbox
        ));

        let bad_diff = "+++ b/crates/airig-cpu/src/kernels.rs\n+std::process::Command::new(\"sh\");\n";
        let res = audit_diff_text(
            bad_diff,
            &["crates/airig-cpu/src/kernels.rs".into()],
            &cfg.sandbox,
        );
        assert!(!res.ok);
        assert!(res.violations.iter().any(|v| v.contains("Forbidden pattern")));
    }

    #[test]
    fn test_gates_quant_floor_and_speedup() {
        let cfg = default_goals_config();
        let base = sample_metrics(28.0, 485.0, 380);
        let fast = sample_metrics(29.2, 495.0, 380);
        let fid = FidelityCheckResult {
            executed: true,
            agg_ppl: Some(2.538),
            baseline_agg_ppl: Some(2.537),
            rust_codegen_passed: Some(true),
            greedy_spec_parity_passed: Some(true),
        };
        let pass = evaluate_candidate_gates(
            &cfg,
            "deepseek41",
            &base,
            &fast,
            None,
            Some(&fid),
        );
        assert!(pass.passed);
        assert_eq!(pass.verdict, "PROMOTED");

        let dropped_bank_a = sample_metrics(32.0, 520.0, 370);
        let fail_q = evaluate_candidate_gates(
            &cfg,
            "deepseek41",
            &base,
            &dropped_bank_a,
            None,
            None,
        );
        assert!(!fail_q.passed);
        assert_eq!(fail_q.verdict, "REJECTED_QUANT_FLOOR");
    }

    #[test]
    fn test_scheduler_windows_idle_and_steering() {
        assert!(is_within_local_window_minutes(120, "01:00", "05:30"));
        assert!(!is_within_local_window_minutes(360, "01:00", "05:30"));
        assert!(is_within_local_window_minutes(30, "23:30", "05:30"));
        assert!(is_server_idle_for_autopilot(0, 100_000, 102_000, 15, 100_000, 5_000));
        assert!(!is_server_idle_for_autopilot(1, 0, 999_999, 15, 0, 5_000));

        let steer = compute_phase_a_steer_message(12, 24, 0, false, false);
        assert!(steer.is_some());

        let env = parse_systemd_environment_line(
            r#"LD_LIBRARY_PATH=/opt/rocm/lib "AIRIG_DSV41_PSR=balanced" OTHER=1"#,
        );
        assert_eq!(env.get("AIRIG_DSV41_PSR").map(String::as_str), Some("balanced"));
        assert!(!env.contains_key("OTHER"));
    }
}
