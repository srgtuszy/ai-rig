use crate::goals::SandboxConfig;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorktreeHandle {
    pub exp_id: String,
    pub repo_root: PathBuf,
    pub worktree_dir: PathBuf,
    pub branch_name: String,
    pub base_commit: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiffAuditResult {
    pub ok: bool,
    pub files_changed: Vec<String>,
    pub lines_added: usize,
    pub lines_removed: usize,
    pub total_lines_changed: usize,
    pub touches_fidelity_sensitive_code: bool,
    pub touches_hip_kernels: bool,
    pub violations: Vec<String>,
    pub unified_diff: String,
}

fn glob_to_regex(glob: &str) -> Option<Regex> {
    let mut out = String::from("^");
    let bytes = glob.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let ch = bytes[i] as char;
        if ch == '*' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                if i + 2 < bytes.len() && bytes[i + 2] == b'/' {
                    out.push_str("(?:.*/)?");
                    i += 3;
                    continue;
                }
                out.push_str(".*");
                i += 2;
                continue;
            }
            out.push_str("[^/]*");
        } else if ".+?^${}()|[]\\".contains(ch) {
            out.push('\\');
            out.push(ch);
        } else {
            out.push(ch);
        }
        i += 1;
    }
    out.push('$');
    Regex::new(&out).ok()
}

fn glob_matches(glob: &str, target: &str) -> bool {
    glob_to_regex(glob).is_some_and(|re| re.is_match(target))
}

pub fn normalize_repo_relative_path(rel_path: &str) -> String {
    let cleaned = rel_path
        .replace('\\', "/")
        .trim()
        .trim_start_matches("./")
        .to_owned();
    let mut parts: Vec<&str> = Vec::new();
    for seg in cleaned.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            if parts.last().is_some_and(|&p| p != "..") {
                parts.pop();
            } else {
                parts.push("..");
            }
        } else {
            parts.push(seg);
        }
    }
    if parts.is_empty() {
        ".".into()
    } else {
        parts.join("/")
    }
}

pub fn is_path_writable_in_sandbox(rel_path: &str, sandbox: &SandboxConfig) -> bool {
    let norm = normalize_repo_relative_path(rel_path);
    if norm.is_empty()
        || norm == "."
        || norm == ".."
        || norm.starts_with("../")
        || norm.contains("/../")
    {
        return false;
    }
    for deny in &sandbox.immutable_denylist {
        if glob_matches(deny, &norm) {
            return false;
        }
    }
    sandbox
        .writable_globs
        .iter()
        .any(|g| glob_matches(g, &norm))
}

#[derive(Debug, Clone)]
pub struct ValidatedWorktreePath {
    pub abs_path: PathBuf,
    pub normalized_rel: String,
}

pub fn validate_worktree_path(
    worktree_dir: &Path,
    rel_path: &str,
    write_mode: bool,
    sandbox: &SandboxConfig,
) -> Result<ValidatedWorktreePath, String> {
    if rel_path.trim().is_empty() {
        return Err("Empty file path".into());
    }
    if Path::new(rel_path).is_absolute() {
        return Err(format!(
            "Absolute paths are forbidden ({rel_path}); pass a worktree-relative path"
        ));
    }
    if Path::new(rel_path)
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(format!(
            "Path traversal outside worktree is forbidden ({rel_path})"
        ));
    }

    let normalized_rel = normalize_repo_relative_path(rel_path);
    if normalized_rel == "."
        || normalized_rel == ".."
        || normalized_rel.starts_with("../")
        || normalized_rel.contains("/../")
    {
        return Err(format!(
            "Path traversal outside worktree is forbidden ({rel_path})"
        ));
    }

    let canon_root = fs::canonicalize(worktree_dir)
        .map_err(|e| format!("canonicalize worktree root: {e}"))?;
    let candidate_abs = canon_root.join(&normalized_rel);
    if !candidate_abs.starts_with(&canon_root) {
        return Err(format!("Resolved path escapes worktree root ({rel_path})"));
    }

    let mut probe = candidate_abs.as_path();
    while !probe.exists() {
        match probe.parent() {
            Some(p) if p != probe => probe = p,
            _ => break,
        }
    }
    if probe.exists() {
        let real_probe =
            fs::canonicalize(probe).map_err(|e| format!("canonicalize {rel_path}: {e}"))?;
        if !real_probe.starts_with(&canon_root) {
            return Err(format!(
                "Symlink target escapes worktree sandbox ({rel_path})"
            ));
        }
    }

    if !write_mode {
        if normalized_rel == ".git" || normalized_rel.starts_with(".git/") {
            return Err("Reading raw .git internals is disallowed".into());
        }
        return Ok(ValidatedWorktreePath {
            abs_path: candidate_abs,
            normalized_rel,
        });
    }

    for deny in &sandbox.immutable_denylist {
        if glob_matches(deny, &normalized_rel) {
            return Err(format!(
                "Path '{normalized_rel}' matches immutable security denylist '{deny}' (tests, build.rs, Cargo.toml, bins, autopilot, config are read-only)"
            ));
        }
    }

    let allowed = sandbox
        .writable_globs
        .iter()
        .any(|g| glob_matches(g, &normalized_rel));
    if !allowed {
        return Err(format!(
            "Path '{normalized_rel}' is outside writable engine crates ({})",
            sandbox.writable_globs.join(", ")
        ));
    }

    Ok(ValidatedWorktreePath {
        abs_path: candidate_abs,
        normalized_rel,
    })
}

pub fn audit_diff_text(
    unified_diff: &str,
    changed_paths: &[String],
    sandbox: &SandboxConfig,
) -> DiffAuditResult {
    let mut violations = Vec::new();
    let normalized_files: Vec<String> = changed_paths
        .iter()
        .map(|s| normalize_repo_relative_path(s))
        .filter(|s| !s.is_empty() && s != ".")
        .collect();

    if normalized_files.len() > sandbox.max_files_changed {
        violations.push(format!(
            "Blast-radius cap exceeded: {} files modified (maxFilesChanged = {})",
            normalized_files.len(),
            sandbox.max_files_changed
        ));
    }

    for f in &normalized_files {
        for deny in &sandbox.immutable_denylist {
            if glob_matches(deny, f) {
                violations.push(format!(
                    "Modified file '{f}' violates immutable denylist '{deny}'"
                ));
            }
        }
        if !sandbox.writable_globs.iter().any(|g| glob_matches(g, f)) {
            violations.push(format!("Modified file '{f}' is outside writableGlobs"));
        }
    }

    let mut lines_added = 0usize;
    let mut lines_removed = 0usize;
    let mut current_file = String::new();

    for line in unified_diff.lines() {
        if let Some(rest) = line.strip_prefix("+++ b/") {
            current_file = normalize_repo_relative_path(rest);
            continue;
        }
        if line.starts_with("--- ") {
            continue;
        }
        if let Some(added_code) = line.strip_prefix('+') {
            lines_added += 1;
            for pat in &sandbox.forbidden_diff_patterns {
                if added_code.contains(pat.as_str()) {
                    let loc = if current_file.is_empty() {
                        "diff"
                    } else {
                        current_file.as_str()
                    };
                    violations.push(format!("Forbidden pattern '{pat}' added in '{loc}'"));
                }
            }
        } else if line.starts_with('-') {
            lines_removed += 1;
        }
    }

    let total_lines_changed = lines_added + lines_removed;
    if total_lines_changed > sandbox.max_lines_changed {
        violations.push(format!(
            "Blast-radius cap exceeded: {total_lines_changed} lines added+removed (maxLinesChanged = {})",
            sandbox.max_lines_changed
        ));
    }

    let touches_hip_kernels = normalized_files
        .iter()
        .any(|f| f.starts_with("crates/airig-hip/"));
    let touches_fidelity_sensitive_code = normalized_files.iter().any(|f| {
        f.starts_with("crates/airig-hip/")
            || f.starts_with("crates/airig-models/")
            || f == "crates/airig-cpu/src/kernels.rs"
    });

    DiffAuditResult {
        ok: violations.is_empty(),
        files_changed: normalized_files,
        lines_added,
        lines_removed,
        total_lines_changed,
        touches_fidelity_sensitive_code,
        touches_hip_kernels,
        violations,
        unified_diff: unified_diff.to_owned(),
    }
}

pub fn audit_worktree_diff(worktree_dir: &Path, sandbox: &SandboxConfig) -> DiffAuditResult {
    let mut changed_paths = Vec::new();
    if let Ok(out) = Command::new("git")
        .args(["status", "--porcelain", "-uall"])
        .current_dir(worktree_dir)
        .output()
        && out.status.success()
    {
        for raw in String::from_utf8_lossy(&out.stdout).lines() {
            if raw.len() < 4 {
                continue;
            }
            let file_part = raw[3..].trim();
            if let Some((_, dst)) = file_part.split_once(" -> ") {
                changed_paths.push(dst.to_owned());
            } else {
                changed_paths.push(file_part.to_owned());
            }
        }
    }

    let unified_diff = Command::new("git")
        .args(["diff", "--no-ext-diff", "HEAD"])
        .current_dir(worktree_dir)
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default();

    audit_diff_text(&unified_diff, &changed_paths, sandbox)
}

pub fn create_experiment_worktree(
    repo_root: &Path,
    exp_id: &str,
    sandbox: &SandboxConfig,
    staging_branch: Option<&str>,
) -> Result<WorktreeHandle, String> {
    let safe_id: String = exp_id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
        .collect();
    if safe_id.is_empty() {
        return Err(format!("Invalid experiment ID: {exp_id}"));
    }

    let lab_root = repo_root.join(".airig-lab/worktrees");
    fs::create_dir_all(&lab_root).map_err(|e| format!("create worktrees dir: {e}"))?;
    let worktree_dir = lab_root.join(&safe_id);
    let branch_name = format!("autopilot/exp-{safe_id}");

    if worktree_dir.exists() {
        remove_experiment_worktree(
            repo_root,
            &WorktreeHandle {
                exp_id: safe_id.clone(),
                repo_root: repo_root.to_path_buf(),
                worktree_dir: worktree_dir.clone(),
                branch_name: branch_name.clone(),
                base_commit: "HEAD".into(),
            },
        );
    }

    let head_out = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(repo_root)
        .output()
        .map_err(|e| format!("git rev-parse HEAD: {e}"))?;
    if !head_out.status.success() {
        return Err(format!(
            "Failed to resolve git HEAD in {}: {}",
            repo_root.display(),
            String::from_utf8_lossy(&head_out.stderr).trim()
        ));
    }
    let mut base_commit = String::from_utf8_lossy(&head_out.stdout).trim().to_owned();

    if let Some(sb) = staging_branch.map(str::trim).filter(|s| !s.is_empty()) {
        let staging_ref = format!("refs/heads/{sb}");
        if let Ok(st_out) = Command::new("git")
            .args(["rev-parse", "--verify", &staging_ref])
            .current_dir(repo_root)
            .output()
            && st_out.status.success()
        {
            let st_sha = String::from_utf8_lossy(&st_out.stdout).trim().to_owned();
            if !st_sha.is_empty() && st_sha != base_commit {
                let ahead = Command::new("git")
                    .args(["merge-base", "--is-ancestor", &base_commit, &st_sha])
                    .current_dir(repo_root)
                    .status()
                    .is_ok_and(|s| s.success());
                if ahead {
                    base_commit = st_sha;
                }
            }
        }
    }

    let _ = Command::new("git")
        .args(["branch", "-D", &branch_name])
        .current_dir(repo_root)
        .output();

    let add_out = Command::new("git")
        .args([
            "worktree",
            "add",
            "-b",
            &branch_name,
            &worktree_dir.display().to_string(),
            &base_commit,
        ])
        .current_dir(repo_root)
        .output()
        .map_err(|e| format!("git worktree add: {e}"))?;
    if !add_out.status.success() {
        return Err(format!(
            "git worktree add failed: {}",
            String::from_utf8_lossy(&add_out.stderr).trim()
        ));
    }

    if let Ok(dirty_out) = Command::new("git")
        .args(["diff", "--name-only", "HEAD"])
        .current_dir(repo_root)
        .output()
        && dirty_out.status.success()
    {
        for rel in String::from_utf8_lossy(&dirty_out.stdout)
            .lines()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if !is_path_writable_in_sandbox(rel, sandbox) {
                continue;
            }
            let src = repo_root.join(rel);
            let dst = worktree_dir.join(rel);
            if src.is_file() {
                if let Some(parent) = dst.parent() {
                    let _ = fs::create_dir_all(parent);
                }
                let _ = fs::copy(&src, &dst);
            }
        }
    }

    Ok(WorktreeHandle {
        exp_id: safe_id,
        repo_root: repo_root.to_path_buf(),
        worktree_dir,
        branch_name,
        base_commit,
    })
}

pub fn remove_experiment_worktree(repo_root: &Path, handle: &WorktreeHandle) {
    let _ = Command::new("git")
        .args([
            "worktree",
            "remove",
            "--force",
            &handle.worktree_dir.display().to_string(),
        ])
        .current_dir(repo_root)
        .output();
    if handle.worktree_dir.exists() {
        let _ = fs::remove_dir_all(&handle.worktree_dir);
    }
    let _ = Command::new("git")
        .args(["worktree", "prune"])
        .current_dir(repo_root)
        .output();
    let _ = Command::new("git")
        .args(["branch", "-D", &handle.branch_name])
        .current_dir(repo_root)
        .output();
}
