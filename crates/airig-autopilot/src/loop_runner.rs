use crate::bench_runner::{capture_live_baseline_bench, run_phase_b_metal_gauntlet};
use crate::gates::{BenchTrialMetrics, GateEvaluationResult};
use crate::goals::{AutopilotGoalsConfig, load_goals_config};
use crate::tools::{
    AutopilotToolSessionState, CandidateSubmission, autopilot_openai_tool_schemas,
    execute_autopilot_tool,
};
use crate::worktree::{
    audit_worktree_diff, create_experiment_worktree, remove_experiment_worktree,
};
use airig_intel::knowledge::{
    ExperimentRecord, append_experiment_record, load_experiment_history,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutopilotEvent {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iteration_label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub experiments_updated: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutopilotIterationOutcome {
    pub exp_id: String,
    pub submitted: Option<CandidateSubmission>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate: Option<GateEvaluationResult>,
    pub promoted: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub record: Option<ExperimentRecord>,
    #[serde(skip)]
    pub next_baseline: Option<(String, BenchTrialMetrics)>,
}

pub fn compute_phase_a_steer_message(
    turn_count: usize,
    max_turns: usize,
    edits_applied: usize,
    last_cpu_checks_passed: bool,
    submitted: bool,
) -> Option<String> {
    if submitted {
        return None;
    }
    let mt = max_turns.max(6);
    let edit_deadline = 4.max(mt / 2);
    let final_edit = (mt - 4).min(edit_deadline + 3);
    let check_turn = (edit_deadline + 2).max(mt - 4);
    let submit_turn = (check_turn + 1).max(mt - 2);

    if edits_applied == 0 && turn_count == edit_deadline {
        return Some(format!(
            "PHASE A BUDGET CHECK (turn {turn_count}/{mt}): 0 edits applied so far. Stop broad code/trajectory exploration, commit to your strongest concrete hypothesis, and call edit_worktree_file within the next 1-2 turns."
        ));
    }
    if edits_applied == 0 && turn_count == final_edit && final_edit != edit_deadline {
        return Some(format!(
            "FINAL EDIT WARNING (turn {turn_count}/{mt}): Still 0 edits applied. Apply one minimal surgical edit via edit_worktree_file on THIS turn so you have remaining turns for run_cpu_checks and submit_candidate_experiment."
        ));
    }
    if edits_applied > 0 && !last_cpu_checks_passed && turn_count == check_turn {
        return Some(format!(
            "PHASE A CHECKPOINT (turn {turn_count}/{mt}): You have {edits_applied} edit(s) applied but run_cpu_checks has not passed yet. Call run_cpu_checks now."
        ));
    }
    if edits_applied > 0 && last_cpu_checks_passed && turn_count == submit_turn {
        return Some(format!(
            "PHASE A SUBMIT NOW (turn {turn_count}/{mt}): run_cpu_checks is green. Call submit_candidate_experiment immediately."
        ));
    }
    None
}

fn next_experiment_id(repo_root: &Path) -> String {
    let hist = load_experiment_history(repo_root);
    let num = format!("{:03}", hist.len() + 1);
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    // Civil YYYYMMDD from Unix epoch seconds (Howard Hinnant algorithm)
    let days = (secs / 86_400) as i64 + 719_468;
    let era = if days >= 0 { days } else { days - 146_096 } / 146_097;
    let doe = (days - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("exp-{num}-{year:04}{m:02}{d:02}")
}

fn iso_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let tod = secs % 86_400;
    let hh = tod / 3600;
    let mm = (tod % 3600) / 60;
    let ss = tod % 60;
    let days = (secs / 86_400) as i64 + 719_468;
    let era = if days >= 0 { days } else { days - 146_096 } / 146_097;
    let doe = (days - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}Z")
}

fn load_frozen_tier0_system_prompt(repo_root: &Path, goals: &AutopilotGoalsConfig) -> String {
    let tier0 = fs::read_to_string(repo_root.join("knowledge/tier0_core.md"))
        .unwrap_or_default()
        .trim()
        .to_owned();
    let profile = goals.active_goal_profile();
    let max_turns = goals.sandbox.max_turns_per_phase;
    let edit_by = 4.max(max_turns / 2);
    format!(
        "{tier0}\n\n## Unattended Autopilot Contract (FROZEN PREFIX — DO NOT VIOLATE)\n\
         - Active Goal Profile: `{}` — {}\n\
         - Goal Weights: decode={}, prefill={}, mxfp4_headroom={}\n\
         - Hard Quant Floors: 100% Q8_0+F32 dense trunk (>= {} MiB), >= {} Bank A native MXFP4 experts, ScreenedLmHead Top-512 exact rescoring, VmSwap == 0, free VRAM >= {} MiB.\n\
         - Sandbox Rules: Modify ONLY writable engine crates (<= {} files, <= {} changed lines). Tests, Cargo.toml, build.rs, bins, config, and autopilot are strictly read-only.\n\
         - Hard Turn Budget ({max_turns} turns max — DO NOT EXHAUST IT READING):\n\
           - Turns 1-{}: Diagnose quickly (inspect_trajectories, query_trajectory_detail, search_rig_knowledge, code_intel, read_worktree_file).\n\
           - By Turn {edit_by}: Commit to ONE surgical hypothesis and apply it via edit_worktree_file.\n\
           - Turns {}-{max_turns}: Run run_cpu_checks, fix any warnings/errors, and call submit_candidate_experiment.",
        profile.name,
        profile.description,
        profile.decode_weight,
        profile.prefill_weight,
        profile.mxfp4_headroom_weight,
        goals.invariants.min_dense_vram_mb,
        goals.invariants.min_bank_a_mxfp4_experts,
        goals.invariants.min_free_vram_mb,
        goals.sandbox.max_files_changed,
        goals.sandbox.max_lines_changed,
        3.max(edit_by.saturating_sub(2)),
        edit_by + 1
    )
}

fn append_transcript_line(transcript_path: &Path, entry: &Value) {
    if let Some(parent) = transcript_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(mut f) = OpenOptions::new()
        .create(true)
        .append(true)
        .open(transcript_path)
        && let Ok(line) = serde_json::to_string(entry)
    {
        let _ = writeln!(f, "{line}");
    }
}

pub type SyntheticDriverFn =
    Box<dyn FnOnce(&Path, &[String], &mut dyn FnMut(CandidateSubmission)) -> Result<(), String> + Send>;

#[allow(clippy::too_many_arguments)]
pub async fn run_autopilot_iteration(
    repo_root: &Path,
    exp_id_opt: Option<&str>,
    airig_base_url: &str,
    goals_opt: Option<AutopilotGoalsConfig>,
    cached_baseline: Option<(String, BenchTrialMetrics)>,
    mock_gpu: bool,
    abort_flag: Option<Arc<AtomicBool>>,
    synthetic_driver: Option<SyntheticDriverFn>,
    on_event: &(dyn Fn(AutopilotEvent) + Send + Sync),
) -> Result<AutopilotIterationOutcome, String> {
    let goals = goals_opt.unwrap_or_else(|| load_goals_config(repo_root));
    let exp_id = exp_id_opt
        .map(str::to_owned)
        .unwrap_or_else(|| next_experiment_id(repo_root));
    let origin = airig_base_url.trim_end_matches('/');
    let shared_cargo_target_dir = repo_root.join(".airig-lab/target-shared");
    let _ = fs::create_dir_all(&shared_cargo_target_dir);

    let worktree = create_experiment_worktree(
        repo_root,
        &exp_id,
        &goals.sandbox,
        Some(&goals.promotion.staging_branch),
    )?;

    let mut tool_state = AutopilotToolSessionState::default();
    let mut turn_count = 0usize;
    let mut turn_budget_reached = false;
    let session_log_dir = repo_root.join(".airig-lab/logs").join(&exp_id);
    let _ = fs::create_dir_all(&session_log_dir);
    let transcript_path = session_log_dir.join("transcript.jsonl");

    let is_aborted = || -> bool {
        abort_flag
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Relaxed))
    };

    let outcome_res: Result<AutopilotIterationOutcome, String> = async {
        let mut resolved_baseline = cached_baseline;
        if resolved_baseline.is_none() && !mock_gpu && synthetic_driver.is_none() {
            on_event(AutopilotEvent {
                phase: Some("PHASE_A_DIAGNOSE_EDIT".into()),
                iteration_label: Some(exp_id.clone()),
                message: Some(format!(
                    "[{exp_id}] Capturing fresh N={} layer_timeline baseline trajectories on {origin} before Phase A...",
                    goals.promotion.measured_trials
                )),
                experiments_updated: None,
            });
            let log_cb = |m: &str| {
                on_event(AutopilotEvent {
                    phase: None,
                    iteration_label: Some(exp_id.clone()),
                    message: Some(format!("[{exp_id}] {m}")),
                    experiments_updated: None,
                });
            };
            let base = capture_live_baseline_bench(
                repo_root,
                Some(&shared_cargo_target_dir),
                &goals,
                origin,
                "baseline",
                &log_cb,
            )
            .await?;
            log_cb(&format!(
                "Baseline ready: decode={:.2} tok/s, prefill={:.1} tok/s, trajectories=[{}]",
                base.1.decode_tok_s,
                base.1.prefill_tok_s,
                base.1.trajectory_ids.join(", ")
            ));
            resolved_baseline = Some(base);
        }

        let baseline_traj_ids: Vec<String> = resolved_baseline
            .as_ref()
            .map(|(_, m)| m.trajectory_ids.clone())
            .unwrap_or_default();

        on_event(AutopilotEvent {
            phase: Some("PHASE_A_DIAGNOSE_EDIT".into()),
            iteration_label: Some(exp_id.clone()),
            message: Some(format!(
                "[{exp_id}] Phase A started in isolated worktree {}",
                worktree.worktree_dir.display()
            )),
            experiments_updated: None,
        });

        if let Some(driver) = synthetic_driver {
            let mut submit_cb = |sub: CandidateSubmission| {
                tool_state.last_cpu_checks_passed = true;
                tool_state.submitted = Some(sub);
            };
            driver(&worktree.worktree_dir, &baseline_traj_ids, &mut submit_cb)?;
        } else {
            // Native Pure-Rust OpenAI tool-calling Phase A loop against `:8091/v1/chat/completions`
            let client = reqwest::Client::new();
            let system_prompt = load_frozen_tier0_system_prompt(repo_root, &goals);
            let baseline_hint = if baseline_traj_ids.is_empty() {
                String::new()
            } else {
                format!(
                    " Fresh layer_timeline baseline trajectories captured for this run: [{}] — inspect them with query_trajectory_detail alongside daytime workload_shapes.",
                    baseline_traj_ids.join(", ")
                )
            };
            let edit_by = 4.max(goals.sandbox.max_turns_per_phase / 2);
            let initial_user = format!(
                "Begin experiment {exp_id}.{baseline_hint} Inspect recent AI-Rig trajectories and workload shapes, consult the playbooks and experiments.jsonl, identify one concrete exposed bottleneck with room on the hardware SOL% roofline, apply a surgical edit via edit_worktree_file by turn {edit_by} (budget: {} turns total), verify 0 warnings via run_cpu_checks, and call submit_candidate_experiment.",
                goals.sandbox.max_turns_per_phase
            );

            let tools_schema = autopilot_openai_tool_schemas();
            let mut messages: Vec<Value> = vec![
                json!({ "role": "system", "content": system_prompt }),
                json!({ "role": "user", "content": initial_user }),
            ];
            let mut nudges_used = 0usize;

            while turn_count < goals.sandbox.max_turns_per_phase && tool_state.submitted.is_none() {
                if is_aborted() {
                    break;
                }
                turn_count += 1;
                on_event(AutopilotEvent {
                    phase: None,
                    iteration_label: Some(exp_id.clone()),
                    message: Some(format!(
                        "[{exp_id}] Phase A turn {turn_count}/{}",
                        goals.sandbox.max_turns_per_phase
                    )),
                    experiments_updated: None,
                });

                if let Some(steer) = compute_phase_a_steer_message(
                    turn_count,
                    goals.sandbox.max_turns_per_phase,
                    tool_state.edits_applied,
                    tool_state.last_cpu_checks_passed,
                    tool_state.submitted.is_some(),
                ) {
                    messages.push(json!({ "role": "user", "content": steer }));
                }

                let req_body = json!({
                    "model": goals.invariants.target_model,
                    "messages": messages,
                    "tools": tools_schema,
                    "max_tokens": 4096,
                    "temperature": 0.2,
                    "reasoning_effort": "high",
                    "stream": false,
                });
                append_transcript_line(&transcript_path, &json!({ "turn": turn_count, "request_tail": messages.last() }));

                let resp = client
                    .post(format!("{origin}/v1/chat/completions"))
                    .timeout(Duration::from_secs(240))
                    .json(&req_body)
                    .send()
                    .await
                    .map_err(|e| format!("Phase A completion HTTP error: {e}"))?;
                if !resp.status().is_success() {
                    return Err(format!("Phase A completion returned HTTP {}", resp.status()));
                }
                let resp_json: Value = resp
                    .json()
                    .await
                    .map_err(|e| format!("Phase A completion JSON error: {e}"))?;
                append_transcript_line(&transcript_path, &json!({ "turn": turn_count, "response": resp_json }));

                let Some(assistant_msg) = resp_json.pointer("/choices/0/message").cloned() else {
                    break;
                };
                let tool_calls = assistant_msg
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                messages.push(assistant_msg);

                if tool_calls.is_empty() {
                    if nudges_used >= 2 || turn_count >= goals.sandbox.max_turns_per_phase {
                        break;
                    }
                    nudges_used += 1;
                    let nudge = if tool_state.edits_applied == 0 {
                        format!(
                            "Your last turn ended without a tool call (0 edits applied so far, turn {turn_count}/{}). Do NOT write prose explanations — call edit_worktree_file NOW with one minimal surgical optimization, then run run_cpu_checks and submit_candidate_experiment.",
                            goals.sandbox.max_turns_per_phase
                        )
                    } else if !tool_state.last_cpu_checks_passed {
                        format!(
                            "Your last turn ended with {} edit(s) applied but unverified. Call run_cpu_checks NOW.",
                            tool_state.edits_applied
                        )
                    } else {
                        "run_cpu_checks passed. Call submit_candidate_experiment NOW.".into()
                    };
                    messages.push(json!({ "role": "user", "content": nudge }));
                    continue;
                }

                for tc in tool_calls {
                    let tc_id = tc
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or("call_0")
                        .to_owned();
                    let fn_name = tc
                        .pointer("/function/name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    let raw_args = tc
                        .pointer("/function/arguments")
                        .and_then(Value::as_str)
                        .unwrap_or("{}");
                    let parsed_args: Value =
                        serde_json::from_str(raw_args).unwrap_or_else(|_| json!({}));

                    on_event(AutopilotEvent {
                        phase: None,
                        iteration_label: Some(exp_id.clone()),
                        message: Some(format!("[{exp_id}] Tool -> {fn_name}")),
                        experiments_updated: None,
                    });

                    let log_cb = |m: &str| {
                        on_event(AutopilotEvent {
                            phase: None,
                            iteration_label: Some(exp_id.clone()),
                            message: Some(format!("[{exp_id}] {m}")),
                            experiments_updated: None,
                        });
                    };
                    let tool_out = execute_autopilot_tool(
                        &fn_name,
                        &parsed_args,
                        repo_root,
                        &worktree.worktree_dir,
                        &exp_id,
                        origin,
                        &goals,
                        &shared_cargo_target_dir,
                        mock_gpu,
                        turn_count,
                        &mut tool_state,
                        &log_cb,
                    )
                    .await;
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": fn_name,
                        "content": tool_out,
                    }));
                    if tool_state.submitted.is_some() {
                        break;
                    }
                }
            }
            if turn_count >= goals.sandbox.max_turns_per_phase && tool_state.submitted.is_none() {
                turn_budget_reached = true;
            }
        }

        if is_aborted() {
            on_event(AutopilotEvent {
                phase: Some("ABORTED".into()),
                iteration_label: Some(exp_id.clone()),
                message: Some(format!("[{exp_id}] Aborted before Phase B.")),
                experiments_updated: None,
            });
            return Ok(AutopilotIterationOutcome {
                exp_id,
                submitted: None,
                gate: None,
                promoted: false,
                record: None,
                next_baseline: resolved_baseline,
            });
        }

        let diff_audit = audit_worktree_diff(&worktree.worktree_dir, &goals.sandbox);
        let Some(submitted) = tool_state.submitted.clone() else {
            let verdict = if turn_budget_reached {
                "ABORTED_TURN_BUDGET"
            } else {
                "REJECTED_UNSUBMITTED"
            };
            let why = if turn_budget_reached {
                format!(
                    "Phase A hit turn budget ({} turns, {} edits, {} read calls) without submitting a verified candidate",
                    goals.sandbox.max_turns_per_phase, tool_state.edits_applied, tool_state.read_calls
                )
            } else {
                format!(
                    "Agent finished Phase A without submitting a verified candidate ({} edits, {} read calls)",
                    tool_state.edits_applied, tool_state.read_calls
                )
            };
            let rec = ExperimentRecord {
                id: exp_id.clone(),
                timestamp: iso_now(),
                commit: worktree.base_commit.chars().take(8).collect(),
                model: goals.invariants.target_model.clone(),
                category: "unsubmitted".into(),
                stage: Some("bootstrap_compile".into()),
                value_score: Some(-0.3),
                applicability_tags: Some(diff_audit.files_changed.clone()),
                hypothesis: "Unsubmitted Phase A exploration".into(),
                files_changed: diff_audit.files_changed,
                verdict: verdict.into(),
                metrics: Some(json!({
                    "turns_used": turn_count,
                    "edits_applied": tool_state.edits_applied,
                    "read_calls": tool_state.read_calls,
                    "transcript_path": transcript_path
                        .strip_prefix(repo_root)
                        .unwrap_or(&transcript_path)
                        .display()
                        .to_string(),
                })),
                lesson: format!(
                    "{why}. {}",
                    tool_state
                        .last_cpu_check_summary
                        .chars()
                        .take(240)
                        .collect::<String>()
                )
                .trim()
                .to_owned(),
            };
            let _ = append_experiment_record(repo_root, &rec);
            on_event(AutopilotEvent {
                phase: Some("IDLE".into()),
                iteration_label: Some(exp_id.clone()),
                message: Some(format!("[{exp_id}] Recorded {}", rec.verdict)),
                experiments_updated: Some(true),
            });
            return Ok(AutopilotIterationOutcome {
                exp_id,
                submitted: None,
                gate: None,
                promoted: false,
                record: Some(rec),
                next_baseline: resolved_baseline,
            });
        };

        if !diff_audit.ok || diff_audit.files_changed.is_empty() {
            let verdict = if !diff_audit.ok {
                "REJECTED_POLICY"
            } else {
                "REJECTED_UNSUBMITTED"
            };
            let why = if !diff_audit.ok {
                format!("Diff policy failed ({})", diff_audit.violations.join("; "))
            } else {
                "Worktree had 0 changed files after submission".into()
            };
            let rec = ExperimentRecord {
                id: exp_id.clone(),
                timestamp: iso_now(),
                commit: worktree.base_commit.chars().take(8).collect(),
                model: goals.invariants.target_model.clone(),
                category: submitted.category.clone(),
                stage: Some("bootstrap_compile".into()),
                value_score: Some(-0.3),
                applicability_tags: Some(diff_audit.files_changed.clone()),
                hypothesis: submitted.hypothesis.clone(),
                files_changed: diff_audit.files_changed,
                verdict: verdict.into(),
                metrics: Some(json!({ "turns_used": turn_count })),
                lesson: why,
            };
            let _ = append_experiment_record(repo_root, &rec);
            return Ok(AutopilotIterationOutcome {
                exp_id,
                submitted: Some(submitted),
                gate: None,
                promoted: false,
                record: Some(rec),
                next_baseline: resolved_baseline,
            });
        }

        on_event(AutopilotEvent {
            phase: Some("PHASE_B_METAL_BENCH".into()),
            iteration_label: Some(exp_id.clone()),
            message: Some(format!(
                "[{exp_id}] Phase B starting exclusive GPU-0 benchmark gauntlet..."
            )),
            experiments_updated: None,
        });

        let log_cb = |m: &str| {
            on_event(AutopilotEvent {
                phase: None,
                iteration_label: Some(exp_id.clone()),
                message: Some(format!("[{exp_id}] {m}")),
                experiments_updated: None,
            });
        };
        let phase_b = run_phase_b_metal_gauntlet(
            repo_root,
            &worktree.worktree_dir,
            &shared_cargo_target_dir,
            &exp_id,
            &submitted.hypothesis,
            &goals,
            &diff_audit,
            origin,
            resolved_baseline.as_ref(),
            mock_gpu,
            &log_cb,
        )
        .await?;

        on_event(AutopilotEvent {
            phase: Some("PHASE_C_POSTMORTEM".into()),
            iteration_label: Some(exp_id.clone()),
            message: Some(format!(
                "[{exp_id}] Phase C recording post-mortem ({})...",
                phase_b.gate.verdict
            )),
            experiments_updated: None,
        });

        let promoted = phase_b.gate.passed
            && phase_b
                .promotion
                .as_ref()
                .map_or(mock_gpu, |p| p.ok);
        let final_verdict = if phase_b.gate.passed
            && phase_b.promotion.as_ref().is_some_and(|p| !p.ok)
        {
            "REJECTED_INVARIANT".to_owned()
        } else {
            phase_b.gate.verdict.clone()
        };

        let promo_note = phase_b
            .promotion
            .as_ref()
            .map(|p| format!(" {}", p.reason))
            .unwrap_or_default();
        let default_lesson = format!(
            "{final_verdict}: {}. Baseline decode={:.2} tok/s, prefill={:.1} tok/s -> Candidate decode={:.2} tok/s ({:+.2}%), prefill={:.1} tok/s ({:+.2}%), Bank A MXFP4={}.{promo_note}",
            phase_b.gate.reasons.join("; "),
            phase_b.baseline.decode_tok_s,
            phase_b.baseline.prefill_tok_s,
            phase_b.candidate.decode_tok_s,
            phase_b.gate.decode_delta_pct,
            phase_b.candidate.prefill_tok_s,
            phase_b.gate.prefill_delta_pct,
            phase_b.candidate.quant.bank_a_mxfp4_experts
        );

        let mapped_stage = match submitted.stage.as_str() {
            "coarse" => "bootstrap_compile",
            _ => "latency_refine",
        };
        let commit_sha: String = phase_b
            .promotion
            .as_ref()
            .and_then(|p| p.main_commit.as_ref().or(p.staging_commit.as_ref()))
            .unwrap_or(&worktree.base_commit)
            .chars()
            .take(8)
            .collect();

        let mut tags = vec![submitted.category.clone(), submitted.stage.clone()];
        for f in &diff_audit.files_changed {
            if let Some(base) = Path::new(f).file_name().and_then(|n| n.to_str()) {
                tags.push(base.to_owned());
            }
        }

        let record = ExperimentRecord {
            id: exp_id.clone(),
            timestamp: iso_now(),
            commit: commit_sha,
            model: goals.invariants.target_model.clone(),
            category: submitted.category.clone(),
            stage: Some(mapped_stage.into()),
            value_score: Some((phase_b.gate.value_score * 1000.0).round() / 1000.0),
            applicability_tags: Some(tags),
            hypothesis: submitted.hypothesis.clone(),
            files_changed: diff_audit.files_changed,
            verdict: final_verdict.clone(),
            metrics: Some(json!({
                "baseline_decode_tok_s": phase_b.baseline.decode_tok_s,
                "candidate_decode_tok_s": phase_b.candidate.decode_tok_s,
                "decode_delta_pct": (phase_b.gate.decode_delta_pct * 100.0).round() / 100.0,
                "baseline_prefill_tok_s": phase_b.baseline.prefill_tok_s,
                "candidate_prefill_tok_s": phase_b.candidate.prefill_tok_s,
                "prefill_delta_pct": (phase_b.gate.prefill_delta_pct * 100.0).round() / 100.0,
                "bank_a_mxfp4_experts": phase_b.candidate.quant.bank_a_mxfp4_experts,
                "weighted_goal_score_pct": (phase_b.gate.weighted_goal_score_pct * 100.0).round() / 100.0,
                "trajectory_ids": phase_b.candidate.trajectory_ids,
                "mock_gpu": mock_gpu,
                "promoted_to_main": phase_b.promotion.as_ref().and_then(|p| p.promoted_to_main).unwrap_or(false),
                "transcript_path": transcript_path
                    .strip_prefix(repo_root)
                    .unwrap_or(&transcript_path)
                    .display()
                    .to_string(),
            })),
            lesson: tool_state.recorded_lesson.unwrap_or(default_lesson),
        };
        let _ = append_experiment_record(repo_root, &record);

        let next_baseline = Some(if promoted {
            (phase_b.arch, phase_b.candidate)
        } else {
            (phase_b.arch, phase_b.baseline)
        });

        on_event(AutopilotEvent {
            phase: Some("IDLE".into()),
            iteration_label: Some(exp_id.clone()),
            message: Some(format!(
                "[{exp_id}] Completed: {final_verdict} ({})",
                record.lesson
            )),
            experiments_updated: Some(true),
        });

        Ok(AutopilotIterationOutcome {
            exp_id,
            submitted: Some(submitted),
            gate: Some(phase_b.gate),
            promoted,
            record: Some(record),
            next_baseline,
        })
    }
    .await;

    remove_experiment_worktree(repo_root, &worktree);
    if !mock_gpu {
        let client = reqwest::Client::new();
        let _ = client
            .post(format!("{origin}/v1/swarm/release"))
            .timeout(Duration::from_secs(3))
            .json(&json!({ "all": true }))
            .send()
            .await;
    }
    outcome_res
}
