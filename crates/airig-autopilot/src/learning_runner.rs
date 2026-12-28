use crate::promoter::home_dir;
use airig_intel::knowledge::ExperimentRecord;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::process::Command;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdatedSkillSummary {
    pub name: String,
    pub repo: String,
    pub path: String,
    pub sessions: usize,
    pub tool_calls: usize,
    pub verified_cmds: usize,
    pub recoveries: usize,
    pub lines: usize,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnowledgeConsolidationReport {
    pub timestamp: String,
    pub lookback_days: u64,
    pub sessions_scanned: usize,
    pub global_errors: BTreeMap<String, usize>,
    pub skills_updated: Vec<UpdatedSkillSummary>,
}

pub fn learning_work_dir() -> PathBuf {
    home_dir().join(".local/share/ai-rig/learning")
}

pub async fn run_knowledge_consolidation(
    repo_root: &Path,
    lookback_days: u64,
    work_dir_opt: Option<&Path>,
    skills_root_opt: Option<&Path>,
    append_experiment: bool,
) -> Result<(KnowledgeConsolidationReport, ExperimentRecord), String> {
    let script = repo_root.join("scripts/rl/consolidate_knowledge.py");
    let work_dir = work_dir_opt
        .map(Path::to_path_buf)
        .unwrap_or_else(learning_work_dir);

    let mut cmd = Command::new("python3");
    cmd.arg(&script)
        .arg("--repo-root")
        .arg(repo_root)
        .arg("--work-dir")
        .arg(&work_dir)
        .arg("--lookback-days")
        .arg(lookback_days.to_string())
        .current_dir(repo_root)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    if let Some(sr) = skills_root_opt {
        cmd.arg("--skills-root").arg(sr);
    }
    if append_experiment {
        cmd.arg("--append-experiment");
    }

    let out = cmd
        .output()
        .await
        .map_err(|e| format!("spawn consolidate_knowledge.py: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "consolidate_knowledge.py exited with {}: {}",
            out.status,
            err.trim()
        ));
    }

    let report_path = work_dir.join("consolidation_latest.json");
    let raw = fs::read_to_string(&report_path)
        .map_err(|e| format!("read {}: {e}", report_path.display()))?;
    let report: KnowledgeConsolidationReport =
        serde_json::from_str(&raw).map_err(|e| format!("parse consolidation report: {e}"))?;

    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let record = ExperimentRecord {
        id: format!("consol-{now_ms}"),
        timestamp: report.timestamp.clone(),
        commit: "runtime".into(),
        model: "deepseek-v4.1-flash-1214-harex-h100-v1".into(),
        category: "knowledge_consolidation".into(),
        stage: None,
        value_score: Some(report.skills_updated.len() as f64),
        applicability_tags: Some(vec![
            "skills".into(),
            "memory".into(),
            "pi_sessions".into(),
        ]),
        hypothesis:
            "Consolidate verified daytime Pi session fixes and git lessons into local private SKILL.md playbooks."
                .into(),
        files_changed: Vec::new(),
        verdict: "PROMOTED".into(),
        metrics: Some(json!({
            "sessions_scanned": report.sessions_scanned,
            "skills_updated": report.skills_updated.len(),
        })),
        lesson: format!(
            "Updated {} private local skills from {} Pi sessions.",
            report.skills_updated.len(),
            report.sessions_scanned
        ),
    };
    Ok((report, record))
}

pub fn get_learning_status(repo_root: &Path, work_dir_opt: Option<&Path>) -> Value {
    let work_dir = work_dir_opt
        .map(Path::to_path_buf)
        .unwrap_or_else(learning_work_dir);
    let consol_path = work_dir.join("consolidation_latest.json");
    let consolidation_latest = fs::read_to_string(consol_path)
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .unwrap_or(Value::Null);

    let skills_root = home_dir().join(".agents/skills");
    let mut learned_skills: Vec<String> = Vec::new();
    if let Ok(rd) = fs::read_dir(&skills_root) {
        for ent in rd.flatten() {
            let name = ent.file_name().to_string_lossy().into_owned();
            if name.starts_with("airig-learned-") && ent.path().join("SKILL.md").is_file() {
                learned_skills.push(name);
            }
        }
    }
    learned_skills.sort();

    json!({
        "repoRoot": repo_root.display().to_string(),
        "consolidationLatest": consolidation_latest,
        "learnedSkills": learned_skills,
    })
}
