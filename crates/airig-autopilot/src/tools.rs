use crate::goals::AutopilotGoalsConfig;
use crate::promoter::home_dir;
use crate::worktree::{audit_worktree_diff, validate_worktree_path};
use airig_intel::code_intel::{
    bridge_hip_kernels, explore_symbols_ast, format_explore_report, outline_file_ast, rg_search,
};
use airig_intel::ast_engine::{
    format_call_graph_report, inspect_file_ast_tree, query_project_call_graph,
};
use airig_intel::hsaco::{
    InspectHsacoOptions, diff_hsaco_reports, find_latest_hsaco, inspect_hsaco,
};
use airig_intel::knowledge::search_rig_knowledge;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CandidateSubmission {
    pub hypothesis: String,
    pub bottleneck_evidence: String,
    pub roofline_math: String,
    pub prior_experiments_checked: Vec<String>,
    pub category: String,
    pub stage: String,
}

#[derive(Debug, Clone, Default)]
pub struct AutopilotToolSessionState {
    pub last_cpu_checks_passed: bool,
    pub last_cpu_check_summary: String,
    pub compile_attempts: usize,
    pub edits_applied: usize,
    pub read_calls: usize,
    pub submitted: Option<CandidateSubmission>,
    pub recorded_lesson: Option<String>,
}

pub fn trajectories_dir() -> PathBuf {
    std::env::var("AIRIG_TRAJECTORY_DIR")
        .or_else(|_| std::env::var("AIRIG_TRACE_DIR"))
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| home_dir().join(".cache/ai-rig/trajectories"))
}

pub fn read_trajectories_fallback_from_disk(limit: usize) -> Vec<Value> {
    let dir = trajectories_dir();
    let Ok(rd) = fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut summaries = Vec::new();
    for ent in rd.flatten() {
        let p = ent.path();
        if p.extension().and_then(|e| e.to_str()) == Some("json")
            && let Ok(raw) = fs::read_to_string(&p)
            && let Ok(parsed) = serde_json::from_str::<Value>(&raw)
            && let Some(s) = parsed.get("summary")
        {
            summaries.push(s.clone());
        }
    }
    summaries.sort_by_key(|s| {
        std::cmp::Reverse(
            s.get("timestamp_ms")
                .or_else(|| s.get("created_unix_ms"))
                .and_then(Value::as_u64)
                .unwrap_or(0),
        )
    });
    summaries.truncate(limit);
    summaries
}

pub fn read_single_trajectory_from_disk(id: &str) -> Option<Value> {
    let safe: String = id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let fp = trajectories_dir().join(format!("{safe}.json"));
    let raw = fs::read_to_string(fp).ok()?;
    serde_json::from_str::<Value>(&raw).ok()
}

pub fn autopilot_openai_tool_schemas() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "inspect_trajectories",
                "description": "List recent profiled AI-Rig trajectories (wall_ms, prefill/decode tok/s, critical_lane, top_bottleneck, quant integrity) and aggregated daytime workload shapes.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "limit": { "type": "integer", "description": "Max trajectories to return (default 12)" }
                    },
                    "required": []
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "query_trajectory_detail",
                "description": "Inspect a specific trajectory's 6-lane SOL% & exposed critical-path table, ranked bottleneck findings, 40-layer timings, 16-core barrier skew, or compare two trajectories.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "trajectory_id": { "type": "string", "description": "Trajectory ID to inspect" },
                        "compare_against_id": { "type": "string", "description": "Optional baseline trajectory ID for diff" }
                    },
                    "required": ["trajectory_id"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "search_rig_knowledge",
                "description": "Search RDNA4 gfx1201, Zen 4 AVX-512, DeepSeek-V4.1 H-AREX/GTT/io_uring playbooks, official ISA references, and value-ranked past experiments (including REJECTED_* dead-end warnings).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Technical keywords, kernel name, bottleneck code, or subsystem" },
                        "max_results": { "type": "integer", "description": "Max hits (default 6)" }
                    },
                    "required": ["query"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "code_intel",
                "description": "Explore Tree-sitter AST symbol definitions + AST callers/callees (`explore`), trace multi-hop call graphs (`call_graph`), inspect syntax trees (`ast`), outline file symbols (`symbols`), cross-reference Rust launch sites -> ops.rs -> gfx1201_ops.hip -> HSACO ELF VGPR/LDS (`bridge_kernel`), or run ripgrep (`rg_search`) inside the worktree.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["explore", "call_graph", "ast", "symbols", "bridge_kernel", "rg_search"]
                        },
                        "target": { "type": "string" },
                        "path_filter": { "type": "string" }
                    },
                    "required": ["action", "target"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "inspect_hsaco",
                "description": "GPU-free static analysis of compiled `gfx1201_ops.hsaco`: VGPR/SGPR counts, static LDS bytes (<= 16,384 B rule), scratch spill bytes, occupancy, baseline diff, or RDNA4 ISA disassembly.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "kernel_filter": { "type": "string" },
                        "disassemble_symbol": { "type": "string" }
                    },
                    "required": []
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "read_worktree_file",
                "description": "Read line-numbered source lines from a file inside the isolated experiment worktree.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "start_line": { "type": "integer" },
                        "end_line": { "type": "integer" }
                    },
                    "required": ["path"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "edit_worktree_file",
                "description": "Replace an exact unique `target` snippet with `replacement` inside a writable engine source file (`crates/*/src/**` or `crates/airig-hip/kernels/**`).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "target": { "type": "string" },
                        "replacement": { "type": "string" }
                    },
                    "required": ["path", "target", "replacement"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "run_cpu_checks",
                "description": "Run `cargo build --release --workspace --offline --locked`, `cargo test --release --workspace --no-run --offline --locked`, GPU-free unit tests, and HSACO LDS/spill regression checks without touching the live GPU.",
                "parameters": { "type": "object", "properties": {}, "required": [] }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "submit_candidate_experiment",
                "description": "Submit the compiled, 0-warning worktree candidate to Phase B (exclusive GPU-0 benchmark + quant preservation + auto hot-swap gate).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "hypothesis": { "type": "string" },
                        "bottleneck_evidence": { "type": "string" },
                        "roofline_math": { "type": "string" },
                        "prior_experiments_checked": { "type": "array", "items": { "type": "string" } },
                        "category": { "type": "string" },
                        "stage": { "type": "string", "enum": ["coarse", "structural", "micro_polish"] }
                    },
                    "required": [
                        "hypothesis",
                        "bottleneck_evidence",
                        "roofline_math",
                        "prior_experiments_checked",
                        "category",
                        "stage"
                    ]
                }
            }
        }),
    ]
}

fn check_read_budget_lock(
    state: &AutopilotToolSessionState,
    turn_count: usize,
    max_turns: usize,
) -> Option<String> {
    if state.edits_applied == 0 {
        let edit_deadline = 4.max(max_turns / 2);
        let hard_lock = (max_turns.saturating_sub(4)).min(edit_deadline + 2);
        if (turn_count >= hard_lock && state.read_calls >= 8) || state.read_calls >= 28 {
            return Some(format!(
                "[PHASE A READ-LOCK: turn {turn_count}/{max_turns}, {} read calls, edits_applied=0]\nRead-only exploration tools are temporarily locked so you do not exhaust your {max_turns}-turn budget without submitting.\nCall edit_worktree_file NOW with your surgical optimization based on the files you already read (read tools unlock automatically once edits_applied >= 1).",
                state.read_calls
            ));
        }
    }
    None
}

fn wrap_read_result(
    text: String,
    state: &mut AutopilotToolSessionState,
    turn_count: usize,
    max_turns: usize,
) -> String {
    state.read_calls += 1;
    let edit_deadline = 4.max(max_turns / 2);
    if turn_count >= edit_deadline && state.edits_applied == 0 {
        format!(
            "{text}\n\n[PHASE A BUDGET: turn {turn_count}/{max_turns}, edits_applied=0 — stop exploring and apply one concrete surgical edit via edit_worktree_file now so you have turns left for run_cpu_checks and submit_candidate_experiment.]"
        )
    } else {
        text
    }
}

#[allow(clippy::too_many_arguments)]
pub async fn execute_autopilot_tool(
    tool_name: &str,
    args: &Value,
    repo_root: &Path,
    worktree_dir: &Path,
    exp_id: &str,
    airig_base_url: &str,
    goals: &AutopilotGoalsConfig,
    shared_cargo_target_dir: &Path,
    mock_gpu: bool,
    turn_count: usize,
    state: &mut AutopilotToolSessionState,
    on_log: &(dyn Fn(&str) + Send + Sync),
) -> String {
    let origin = airig_base_url.trim_end_matches('/');
    let max_turns = goals.sandbox.max_turns_per_phase;
    let client = reqwest::Client::new();

    match tool_name {
        "inspect_trajectories" => {
            let limit = args
                .get("limit")
                .and_then(Value::as_u64)
                .unwrap_or(12)
                .clamp(1, 40) as usize;
            let mut trajectories: Vec<Value> = Vec::new();
            let mut shapes = Value::Null;
            if let Ok(r) = client
                .get(format!("{origin}/v1/trajectories"))
                .timeout(Duration::from_secs(3))
                .send()
                .await
                && r.status().is_success()
                && let Ok(j) = r.json::<Value>().await
                && let Some(arr) = j.get("trajectories").and_then(Value::as_array)
            {
                trajectories = arr.iter().take(limit).cloned().collect();
            }
            if let Ok(sr) = client
                .get(format!("{origin}/v1/workload/shapes"))
                .timeout(Duration::from_secs(3))
                .send()
                .await
                && sr.status().is_success()
                && let Ok(j) = sr.json::<Value>().await
            {
                shapes = j;
            }
            if trajectories.is_empty() {
                trajectories = read_trajectories_fallback_from_disk(limit);
            }
            let out = serde_json::to_string_pretty(&json!({
                "count": trajectories.len(),
                "workload_shapes": shapes,
                "trajectories": trajectories,
            }))
            .unwrap_or_default();
            wrap_read_result(out, state, turn_count, max_turns)
        }
        "query_trajectory_detail" => {
            let tid = args
                .get("trajectory_id")
                .and_then(Value::as_str)
                .unwrap_or("");
            if let Some(cmp) = args
                .get("compare_against_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                && let Ok(r) = client
                    .get(format!("{origin}/v1/trajectories/compare?a={cmp}&b={tid}"))
                    .timeout(Duration::from_secs(4))
                    .send()
                    .await
                && r.status().is_success()
                && let Ok(j) = r.json::<Value>().await
            {
                return serde_json::to_string_pretty(&j).unwrap_or_default();
            }
            let mut traj = match client
                .get(format!("{origin}/v1/trajectories/{tid}"))
                .timeout(Duration::from_secs(4))
                .send()
                .await
            {
                Ok(r) if r.status().is_success() => r.json::<Value>().await.ok(),
                _ => None,
            };
            if traj.is_none() {
                traj = read_single_trajectory_from_disk(tid);
            }
            let Some(tv) = traj else {
                return format!("Trajectory '{tid}' not found.");
            };
            let mut layers = tv
                .get("layers")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            layers.sort_by_key(|l| {
                let g = l.get("gpu_ns").and_then(Value::as_u64).unwrap_or(0);
                let n = l.get("nvme_wait_ns").and_then(Value::as_u64).unwrap_or(0);
                let c = l.get("cpu_phase1a_ns").and_then(Value::as_u64).unwrap_or(0);
                std::cmp::Reverse(g + n + c)
            });
            layers.truncate(10);
            let compact = json!({
                "summary": tv.get("summary"),
                "components": tv.get("components"),
                "bottlenecks": tv.get("bottlenecks"),
                "cores": tv.get("cores"),
                "slowest_layers": layers,
                "span_count": tv.get("spans").and_then(Value::as_array).map_or(0, Vec::len),
            });
            wrap_read_result(
                serde_json::to_string_pretty(&compact).unwrap_or_default(),
                state,
                turn_count,
                max_turns,
            )
        }
        "search_rig_knowledge" => {
            let q = args.get("query").and_then(Value::as_str).unwrap_or("");
            let cap = args
                .get("max_results")
                .and_then(Value::as_u64)
                .unwrap_or(6)
                .clamp(1, 12) as usize;
            let res = search_rig_knowledge(repo_root, q, cap);
            wrap_read_result(
                serde_json::to_string_pretty(&res).unwrap_or_default(),
                state,
                turn_count,
                max_turns,
            )
        }
        "code_intel" => {
            if let Some(locked) = check_read_budget_lock(state, turn_count, max_turns) {
                return locked;
            }
            let act = args
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("explore");
            let target = args.get("target").and_then(Value::as_str).unwrap_or("");
            let pf = args
                .get("path_filter")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty());
            let out = match act {
                "explore" => {
                    let rep = explore_symbols_ast(worktree_dir, target, pf, None, None);
                    format_explore_report(&rep)
                }
                "call_graph" => {
                    let cg =
                        query_project_call_graph(worktree_dir, target, None, 2, "both", pf, 3);
                    format_call_graph_report(&cg)
                }
                "ast" => match validate_worktree_path(worktree_dir, target, false, &goals.sandbox) {
                    Err(reason) => return format!("BLOCKED: {reason}"),
                    Ok(v) => {
                        let nums: Vec<usize> = pf
                            .unwrap_or("")
                            .split(|c: char| !c.is_ascii_digit())
                            .filter_map(|s| s.parse::<usize>().ok())
                            .collect();
                        let s_ln = nums.first().copied();
                        let e_ln = nums.get(1).copied().or_else(|| s_ln.map(|s| s + 60));
                        inspect_file_ast_tree(worktree_dir, &v.normalized_rel, s_ln, e_ln, 6, 250)
                            .unwrap_or_else(|e| e)
                    }
                },
                "symbols" => {
                    match validate_worktree_path(worktree_dir, target, false, &goals.sandbox) {
                        Err(reason) => return format!("BLOCKED: {reason}"),
                        Ok(v) => {
                            let rep = outline_file_ast(worktree_dir, &v.normalized_rel);
                            serde_json::to_string_pretty(&json!({
                                "file": v.normalized_rel,
                                "language": rep.language,
                                "count": rep.symbols.len(),
                                "symbols": rep.symbols.into_iter().take(80).collect::<Vec<_>>(),
                            }))
                            .unwrap_or_default()
                        }
                    }
                }
                "bridge_kernel" => {
                    let b = bridge_hip_kernels(worktree_dir, target, true, 20);
                    serde_json::to_string_pretty(&json!({
                        "query": target,
                        "count": b.len(),
                        "bridges": b,
                    }))
                    .unwrap_or_default()
                }
                _ => rg_search(worktree_dir, target, pf, 40),
            };
            wrap_read_result(out, state, turn_count, max_turns)
        }
        "inspect_hsaco" => {
            let base_hsaco = find_latest_hsaco(repo_root);
            let cand_hsaco =
                find_latest_hsaco(shared_cargo_target_dir).or_else(|| find_latest_hsaco(worktree_dir));
            let Some(active_hsaco) = cand_hsaco.clone().or_else(|| base_hsaco.clone()) else {
                return "No compiled gfx1201_ops.hsaco found yet. Run `run_cpu_checks` to build one.".into();
            };
            let kf = args
                .get("kernel_filter")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty());
            let ds = args
                .get("disassemble_symbol")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty());
            let rep = match inspect_hsaco(InspectHsacoOptions {
                repo_root: worktree_dir,
                hsaco_path: Some(&active_hsaco),
                compile_fresh: false,
                filter: kf,
                disasm_kernel: ds,
                max_lds_bytes: None,
                disasm_max_lines: Some(220),
            }) {
                Ok(r) => r,
                Err(e) => return format!("inspect_hsaco failed: {e}"),
            };
            let diff = match (base_hsaco, cand_hsaco) {
                (Some(bh), Some(ch)) if bh != ch => {
                    let mut bo = InspectHsacoOptions::new(repo_root);
                    bo.hsaco_path = Some(&bh);
                    let mut co = InspectHsacoOptions::new(worktree_dir);
                    co.hsaco_path = Some(&ch);
                    match (inspect_hsaco(bo), inspect_hsaco(co)) {
                        (Ok(b), Ok(c)) => Some(diff_hsaco_reports(&b, &c)),
                        _ => None,
                    }
                }
                _ => None,
            };
            serde_json::to_string_pretty(&json!({
                "hsacoPath": rep.hsaco_path,
                "totalKernels": rep.total_kernels,
                "diffAgainstBaseline": diff,
                "disasm": rep.disasm,
                "kernels": rep.kernels.into_iter().take(60).collect::<Vec<_>>(),
            }))
            .unwrap_or_default()
        }
        "read_worktree_file" => {
            if let Some(locked) = check_read_budget_lock(state, turn_count, max_turns) {
                return locked;
            }
            let rel = args.get("path").and_then(Value::as_str).unwrap_or("");
            let check = match validate_worktree_path(worktree_dir, rel, false, &goals.sandbox) {
                Ok(v) => v,
                Err(reason) => return format!("BLOCKED: {reason}"),
            };
            let Ok(raw) = fs::read_to_string(&check.abs_path) else {
                return format!("File not found: {}", check.normalized_rel);
            };
            let lines: Vec<&str> = raw.split('\n').collect();
            let s = args
                .get("start_line")
                .and_then(Value::as_u64)
                .unwrap_or(1)
                .max(1) as usize;
            let s = s.min(lines.len().max(1));
            let default_end = s + 119;
            let req_end = args
                .get("end_line")
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .unwrap_or(default_end);
            let e = lines.len().min((s + 199).min(req_end.max(s)));
            let numbered = lines[s.saturating_sub(1)..e]
                .iter()
                .enumerate()
                .map(|(idx, ln)| format!("{:>5} | {ln}", s + idx))
                .collect::<Vec<_>>()
                .join("\n");
            wrap_read_result(
                format!(
                    "File: {} (lines {s}..{e} of {})\n{numbered}",
                    check.normalized_rel,
                    lines.len()
                ),
                state,
                turn_count,
                max_turns,
            )
        }
        "edit_worktree_file" => {
            let rel = args.get("path").and_then(Value::as_str).unwrap_or("");
            let target = args.get("target").and_then(Value::as_str).unwrap_or("");
            let replacement = args
                .get("replacement")
                .and_then(Value::as_str)
                .unwrap_or("");
            let check = match validate_worktree_path(worktree_dir, rel, true, &goals.sandbox) {
                Ok(v) => v,
                Err(reason) => return format!("SANDBOX DENY: {reason}"),
            };
            let Ok(original) = fs::read_to_string(&check.abs_path) else {
                return format!("File does not exist: {}", check.normalized_rel);
            };
            if target == replacement {
                return format!(
                    "Edit rejected: target and replacement are identical (0-line no-op in {}). Provide an actual code change.",
                    check.normalized_rel
                );
            }
            let Some(first_idx) = original.find(target) else {
                return format!(
                    "Edit failed: exact target snippet not found in {}. Read surrounding lines first.",
                    check.normalized_rel
                );
            };
            if original[first_idx + target.len()..].contains(target) {
                return format!(
                    "Edit failed: target snippet matches multiple locations in {}; include more surrounding context.",
                    check.normalized_rel
                );
            }
            let updated = format!(
                "{}{}{}",
                &original[..first_idx],
                replacement,
                &original[first_idx + target.len()..]
            );
            let _ = fs::write(&check.abs_path, &updated);

            let audit = audit_worktree_diff(worktree_dir, &goals.sandbox);
            if !audit.ok {
                let _ = fs::write(&check.abs_path, &original);
                return format!(
                    "DIFF POLICY VIOLATION (edit auto-reverted):\n- {}",
                    audit.violations.join("\n- ")
                );
            }
            state.last_cpu_checks_passed = false;
            state.edits_applied += 1;
            on_log(&format!(
                "[edit] Updated {} (+{}/-{} across {} file(s))",
                check.normalized_rel,
                audit.lines_added,
                audit.lines_removed,
                audit.files_changed.len()
            ));
            format!(
                "Updated {}. Current worktree diff: {} file(s), +{}/-{} lines. Run `run_cpu_checks` next.",
                check.normalized_rel,
                audit.files_changed.len(),
                audit.lines_added,
                audit.lines_removed
            )
        }
        "run_cpu_checks" => {
            state.compile_attempts += 1;
            if state.compile_attempts > goals.sandbox.max_compile_retries + 2 {
                return format!(
                    "ABORT: Exceeded maxCompileRetries ({}). Revert or abandon candidate.",
                    goals.sandbox.max_compile_retries
                );
            }
            let audit = audit_worktree_diff(worktree_dir, &goals.sandbox);
            if !audit.ok {
                state.last_cpu_checks_passed = false;
                return format!("Diff policy failed:\n- {}", audit.violations.join("\n- "));
            }
            if mock_gpu {
                state.last_cpu_checks_passed = true;
                state.last_cpu_check_summary =
                    "MOCK_GPU_OK: diff policy clean, 0 warnings, CPU unit tests green.".into();
                return state.last_cpu_check_summary.clone();
            }

            let rocm = std::env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".into());
            let home = home_dir();
            let path_env = format!(
                "{}/.cargo/bin:{}/.local/bin:{rocm}/bin:{}",
                home.display(),
                home.display(),
                std::env::var("PATH").unwrap_or_default()
            );
            let ld_env = format!(
                "{rocm}/lib:{}",
                std::env::var("LD_LIBRARY_PATH").unwrap_or_default()
            );
            let offline_flags: &[&str] = if goals.sandbox.cargo_offline_locked {
                &["--offline", "--locked"]
            } else {
                &[]
            };

            let steps: Vec<(&str, Vec<&str>)> = vec![
                (
                    "cargo build --release --workspace",
                    [&["build", "--release", "--workspace"][..], offline_flags].concat(),
                ),
                (
                    "cargo test --release --workspace --no-run",
                    [
                        &["test", "--release", "--workspace", "--no-run"][..],
                        offline_flags,
                    ]
                    .concat(),
                ),
                (
                    "CPU & router fast unit tests",
                    [
                        &[
                            "test",
                            "--release",
                            "-p",
                            "airig-trace",
                            "-p",
                            "airig-gguf",
                            "-p",
                            "airig-cpu",
                            "-p",
                            "airig-grammar",
                            "-p",
                            "airig-intel",
                            "-p",
                            "airig-router",
                        ][..],
                        offline_flags,
                    ]
                    .concat(),
                ),
            ];

            for (label, cargs) in steps {
                on_log(&format!("[cpu-check] Running {label}..."));
                let out = Command::new("cargo")
                    .args(&cargs)
                    .current_dir(worktree_dir)
                    .env("ROCM_PATH", &rocm)
                    .env("PATH", &path_env)
                    .env("LD_LIBRARY_PATH", &ld_env)
                    .env("CARGO_TARGET_DIR", shared_cargo_target_dir)
                    .env(
                        "CARGO_BUILD_JOBS",
                        std::env::var("CARGO_BUILD_JOBS").unwrap_or_else(|_| "6".into()),
                    )
                    .env("RUSTFLAGS", "-D warnings")
                    .output();
                match out {
                    Ok(o) if o.status.success() => {}
                    Ok(o) => {
                        state.last_cpu_checks_passed = false;
                        let combined = format!(
                            "{}\n{}",
                            String::from_utf8_lossy(&o.stdout),
                            String::from_utf8_lossy(&o.stderr)
                        );
                        let tail: String = combined
                            .chars()
                            .rev()
                            .take(6000)
                            .collect::<String>()
                            .chars()
                            .rev()
                            .collect();
                        state.last_cpu_check_summary =
                            format!("FAILED at '{label}' ({}):\n{tail}", o.status);
                        return state.last_cpu_check_summary.clone();
                    }
                    Err(e) => {
                        state.last_cpu_checks_passed = false;
                        state.last_cpu_check_summary = format!("FAILED spawning cargo: {e}");
                        return state.last_cpu_check_summary.clone();
                    }
                }
            }

            if audit.touches_hip_kernels
                && let (Some(bh), Some(ch)) = (
                    find_latest_hsaco(repo_root),
                    find_latest_hsaco(shared_cargo_target_dir),
                )
            {
                let mut bo = InspectHsacoOptions::new(repo_root);
                bo.hsaco_path = Some(&bh);
                let mut co = InspectHsacoOptions::new(worktree_dir);
                co.hsaco_path = Some(&ch);
                if let (Ok(brep), Ok(crep)) = (inspect_hsaco(bo), inspect_hsaco(co)) {
                    let hdiff = diff_hsaco_reports(&brep, &crep);
                    if !hdiff.passed {
                        state.last_cpu_checks_passed = false;
                        let mut msgs: Vec<String> = hdiff
                            .new_lds_violations
                            .iter()
                            .map(|v| format!("{}: LDS {}B > {}B", v.name, v.candidate_lds, v.limit))
                            .collect();
                        msgs.extend(hdiff.new_spill_violations.iter().map(|v| {
                            format!(
                                "{}: scratch={}B spills={}",
                                v.name, v.candidate_scratch, v.candidate_vgpr_spills
                            )
                        }));
                        state.last_cpu_check_summary =
                            format!("HSACO GATE FAILED:\n- {}", msgs.join("\n- "));
                        return state.last_cpu_check_summary.clone();
                    }
                }
            }

            state.last_cpu_checks_passed = true;
            state.last_cpu_check_summary = format!(
                "ALL CPU & STATIC GATES GREEN (0 warnings, unit tests passed, {} file(s) modified). Ready for submit_candidate_experiment.",
                audit.files_changed.len()
            );
            on_log(&format!("[cpu-check] {}", state.last_cpu_check_summary));
            state.last_cpu_check_summary.clone()
        }
        "submit_candidate_experiment" => {
            let audit = audit_worktree_diff(worktree_dir, &goals.sandbox);
            if !audit.ok {
                return format!(
                    "REJECTED: Worktree diff violates sandbox policy:\n- {}",
                    audit.violations.join("\n- ")
                );
            }
            if audit.files_changed.is_empty() {
                return "REJECTED: No files were modified in the worktree.".into();
            }
            if !state.last_cpu_checks_passed {
                return "REJECTED: You must run `run_cpu_checks` and pass with 0 warnings before submitting.".into();
            }
            let priors: Vec<String> = args
                .get("prior_experiments_checked")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default();
            if priors.is_empty() {
                return "REJECTED: Check `search_rig_knowledge` first and pass at least one ID in `prior_experiments_checked`.".into();
            }
            let sub = CandidateSubmission {
                hypothesis: args
                    .get("hypothesis")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_owned(),
                bottleneck_evidence: args
                    .get("bottleneck_evidence")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_owned(),
                roofline_math: args
                    .get("roofline_math")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_owned(),
                prior_experiments_checked: priors,
                category: args
                    .get("category")
                    .and_then(Value::as_str)
                    .unwrap_or("engine")
                    .trim()
                    .to_owned(),
                stage: args
                    .get("stage")
                    .and_then(Value::as_str)
                    .unwrap_or("micro_polish")
                    .trim()
                    .to_owned(),
            };
            let msg = format!(
                "SUBMITTED {exp_id} ({} / {}) for Phase B exclusive GPU-0 benchmark evaluation. End your turn now.",
                sub.category, sub.stage
            );
            on_log(&format!("Candidate submitted: {}", sub.hypothesis));
            state.submitted = Some(sub);
            msg
        }
        other => format!("Unknown tool '{other}'"),
    }
}
