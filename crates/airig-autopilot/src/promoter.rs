use crate::goals::AutopilotGoalsConfig;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BinaryLineageState {
    pub releases_root: String,
    pub live_binary_path: String,
    pub current_release_dir: Option<String>,
    pub last_known_good_release_dir: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PromotionOutcome {
    pub ok: bool,
    pub promoted: bool,
    pub rolled_back: bool,
    pub release_dir: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub staging_commit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub main_commit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub promoted_to_main: Option<bool>,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RollbackOutcome {
    pub ok: bool,
    pub restored_from: Option<String>,
    pub reason: String,
}

pub fn home_dir() -> PathBuf {
    std::env::var("HOME")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"))
}

pub fn default_releases_root() -> PathBuf {
    std::env::var("AIRIG_DATA_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| home_dir().join(".local/share/ai-rig"))
}

pub fn default_live_binary_path() -> PathBuf {
    if let Ok(explicit) = std::env::var("AIRIG_LIVE_SERVE_BIN")
        && !explicit.trim().is_empty()
    {
        return PathBuf::from(explicit.trim());
    }
    let rel_dir = home_dir().join("projects/ai-rig/target/release");
    let unified = rel_dir.join("airig");
    if unified.exists() {
        return unified;
    }
    rel_dir.join("airig-serve")
}

fn read_symlink_target_or_null(link_path: &Path) -> Option<PathBuf> {
    fs::canonicalize(link_path).ok()
}

pub fn inspect_binary_lineage(
    releases_root: Option<&Path>,
    live_binary_path: Option<&Path>,
) -> BinaryLineageState {
    let root = releases_root
        .map(Path::to_path_buf)
        .unwrap_or_else(default_releases_root);
    let bin_dir = root.join("bin");
    let live = live_binary_path
        .map(Path::to_path_buf)
        .unwrap_or_else(default_live_binary_path);
    BinaryLineageState {
        releases_root: root.display().to_string(),
        live_binary_path: live.display().to_string(),
        current_release_dir: read_symlink_target_or_null(&bin_dir.join("current"))
            .map(|p| p.display().to_string()),
        last_known_good_release_dir: read_symlink_target_or_null(&bin_dir.join("last_known_good"))
            .map(|p| p.display().to_string()),
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn atomic_symlink_swap(target: &Path, link_path: &Path) -> Result<(), String> {
    if let Some(parent) = link_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create dir: {e}"))?;
    }
    let tmp_link = link_path.with_extension(format!("tmp.{}.{}", std::process::id(), now_ms()));
    let _ = fs::remove_file(&tmp_link);
    symlink(target, &tmp_link).map_err(|e| format!("symlink {}: {e}", tmp_link.display()))?;
    fs::rename(&tmp_link, link_path).map_err(|e| format!("rename {}: {e}", link_path.display()))
}

fn atomic_copy_executable(src_bin: &Path, dst_bin: &Path) -> Result<(), String> {
    if let Some(parent) = dst_bin.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create dir: {e}"))?;
    }
    let tmp_dst = dst_bin.with_extension(format!("tmp.{}.{}", std::process::id(), now_ms()));
    fs::copy(src_bin, &tmp_dst).map_err(|e| {
        format!(
            "copy {} -> {}: {e}",
            src_bin.display(),
            tmp_dst.display()
        )
    })?;
    let mut perms = fs::metadata(&tmp_dst)
        .map_err(|e| e.to_string())?
        .permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&tmp_dst, perms).map_err(|e| e.to_string())?;
    fs::rename(&tmp_dst, dst_bin).map_err(|e| format!("rename {}: {e}", dst_bin.display()))
}

fn sha256_file(path: &Path) -> Option<String> {
    let bytes = fs::read(path).ok()?;
    let mut h = Sha256::new();
    h.update(&bytes);
    Some(
        h.finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>(),
    )
}

pub fn default_restart_production_service() -> Result<(), String> {
    let out = Command::new("systemctl")
        .args(["--user", "restart", "ai-rig-serve.service"])
        .output()
        .map_err(|e| format!("spawn systemctl: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "systemctl --user restart ai-rig-serve.service failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(())
}

pub async fn default_health_and_chat_probe(
    base_url: &str,
    goals: &AutopilotGoalsConfig,
) -> Result<(), String> {
    let origin = base_url.trim_end_matches('/');
    let client = reqwest::Client::new();
    let deadline = Instant::now() + Duration::from_secs(180);
    let mut status_json: Option<Value> = None;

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
            && let Ok(j) = st.json::<Value>().await
        {
            status_json = Some(j);
            break;
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }

    let Some(st_val) = status_json else {
        return Err("Timed out waiting for /health and /v1/status after binary hot-swap".into());
    };

    if st_val.get("arch").and_then(Value::as_str) == Some("deepseek41") {
        let q = st_val.get("quant_integrity").cloned().unwrap_or_else(|| json!({}));
        if goals.invariants.require_q8_dense_trunk
            && q.get("dense_q8_intact").and_then(Value::as_bool) == Some(false)
        {
            return Err("Post-swap /v1/status failed dense_q8_intact attestation".into());
        }
        if let Some(bank_a) = q.get("bank_a_mxfp4_experts").and_then(Value::as_u64)
            && (bank_a as usize) < goals.invariants.min_bank_a_mxfp4_experts
        {
            return Err(format!(
                "Post-swap Bank A MXFP4 experts ({bank_a}) < {}",
                goals.invariants.min_bank_a_mxfp4_experts
            ));
        }
    }

    if goals.promotion.require_live_chat_probe {
        let model_id = st_val
            .get("model")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(&goals.invariants.target_model);
        let resp = client
            .post(format!("{origin}/v1/chat/completions"))
            .timeout(Duration::from_secs(30))
            .json(&json!({
                "model": model_id,
                "messages": [{ "role": "user", "content": "Reply with the exact single word READY." }],
                "max_tokens": 16,
                "temperature": 0,
                "stream": false,
            }))
            .send()
            .await
            .map_err(|e| format!("Post-swap live chat probe threw: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!(
                "Post-swap live chat probe returned HTTP {}",
                resp.status()
            ));
        }
        let body: Value = resp
            .json()
            .await
            .map_err(|e| format!("Post-swap live chat JSON: {e}"))?;
        let text = body
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .unwrap_or("");
        let reasoning = body
            .pointer("/choices/0/message/reasoning_content")
            .and_then(Value::as_str)
            .unwrap_or("");
        if text.trim().is_empty() && reasoning.trim().is_empty() {
            return Err("Post-swap live chat probe returned empty completion".into());
        }
    }

    Ok(())
}

fn record_winning_diff_on_staging_branch(
    repo_root: &Path,
    worktree_dir: &Path,
    staging_branch: &str,
    exp_id: &str,
    hypothesis: &str,
) -> Option<String> {
    let _ = Command::new("git")
        .args(["add", "-u"])
        .current_dir(worktree_dir)
        .output();
    let short_hyp: String = hypothesis.chars().take(100).collect();
    let commit_out = Command::new("git")
        .args(["commit", "-m", &format!("autopilot({exp_id}): {short_hyp}")])
        .current_dir(worktree_dir)
        .env("GIT_AUTHOR_NAME", "AI-Rig Autopilot")
        .env("GIT_AUTHOR_EMAIL", "autopilot@ai-rig.local")
        .env("GIT_COMMITTER_NAME", "AI-Rig Autopilot")
        .env("GIT_COMMITTER_EMAIL", "autopilot@ai-rig.local")
        .output()
        .ok()?;
    if !commit_out.status.success() {
        return None;
    }
    let sha_out = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(worktree_dir)
        .output()
        .ok()?;
    let sha = String::from_utf8_lossy(&sha_out.stdout).trim().to_owned();
    if sha.is_empty() {
        return None;
    }
    let _ = Command::new("git")
        .args(["branch", "-f", staging_branch, &sha])
        .current_dir(repo_root)
        .output();
    Some(sha)
}

pub fn promote_commit_to_target_branch(
    repo_root: &Path,
    staging_commit: &str,
    target_branch: &str,
    staging_branch: Option<&str>,
) -> (bool, Option<String>, String) {
    let target_ref = format!("refs/heads/{target_branch}");
    let Ok(target_rev) = Command::new("git")
        .args(["rev-parse", "--verify", &target_ref])
        .current_dir(repo_root)
        .output()
    else {
        return (
            false,
            None,
            format!("target branch '{target_branch}' does not exist"),
        );
    };
    let old_target_sha = String::from_utf8_lossy(&target_rev.stdout).trim().to_owned();
    if !target_rev.status.success() || old_target_sha.is_empty() {
        return (
            false,
            None,
            format!("target branch '{target_branch}' does not exist"),
        );
    }
    if old_target_sha == staging_commit {
        let short: String = old_target_sha.chars().take(8).collect();
        return (
            true,
            Some(old_target_sha),
            format!("{target_branch} already at {short}"),
        );
    }

    let changed_files: Vec<String> = Command::new("git")
        .args(["diff-tree", "--no-commit-id", "--name-only", "-r", staging_commit])
        .current_dir(repo_root)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| {
            String::from_utf8_lossy(&o.stdout)
                .lines()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();

    let current_branch = Command::new("git")
        .args(["symbolic-ref", "--short", "HEAD"])
        .current_dir(repo_root)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .unwrap_or_default();

    if current_branch == target_branch {
        if !changed_files.is_empty() {
            let mut st_cmd = Command::new("git");
            st_cmd.args(["status", "--porcelain", "--"]).args(&changed_files);
            let conflict_out = st_cmd.current_dir(repo_root).output();
            if conflict_out
                .map(|o| !o.status.success() || !String::from_utf8_lossy(&o.stdout).trim().is_empty())
                .unwrap_or(true)
            {
                return (
                    false,
                    None,
                    format!(
                        "local uncommitted edits in {target_branch} overlap candidate files ({})",
                        changed_files.join(", ")
                    ),
                );
            }
        }

        let is_ancestor = Command::new("git")
            .args(["merge-base", "--is-ancestor", "HEAD", staging_commit])
            .current_dir(repo_root)
            .status()
            .is_ok_and(|s| s.success());

        if is_ancestor {
            let ff_out = Command::new("git")
                .args(["merge", "--ff-only", staging_commit])
                .current_dir(repo_root)
                .output();
            match ff_out {
                Ok(o) if o.status.success() => {}
                Ok(o) => {
                    return (
                        false,
                        None,
                        format!(
                            "fast-forward merge into {target_branch} failed: {}",
                            String::from_utf8_lossy(&o.stderr).trim()
                        ),
                    );
                }
                Err(e) => {
                    return (
                        false,
                        None,
                        format!("fast-forward merge into {target_branch} failed: {e}"),
                    );
                }
            }
        } else {
            let cp_out = Command::new("git")
                .args(["cherry-pick", "--no-edit", staging_commit])
                .current_dir(repo_root)
                .env("GIT_AUTHOR_NAME", "AI-Rig Autopilot")
                .env("GIT_AUTHOR_EMAIL", "autopilot@ai-rig.local")
                .env("GIT_COMMITTER_NAME", "AI-Rig Autopilot")
                .env("GIT_COMMITTER_EMAIL", "autopilot@ai-rig.local")
                .output();
            if !cp_out.is_ok_and(|o| o.status.success()) {
                let _ = Command::new("git")
                    .args(["cherry-pick", "--abort"])
                    .current_dir(repo_root)
                    .output();
                return (
                    false,
                    None,
                    format!(
                        "cherry-pick into {target_branch} conflicted; kept safely on {}",
                        staging_branch.unwrap_or("staging")
                    ),
                );
            }
        }

        let new_head = Command::new("git")
            .args(["rev-parse", "HEAD"])
            .current_dir(repo_root)
            .output()
            .ok()
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| staging_commit.to_owned());
        if let Some(sb) = staging_branch {
            let _ = Command::new("git")
                .args(["branch", "-f", sb, &new_head])
                .current_dir(repo_root)
                .output();
        }
        let short: String = new_head.chars().take(8).collect();
        return (
            true,
            Some(new_head),
            format!("promoted commit {short} to {target_branch}"),
        );
    }

    if let Ok(wt_out) = Command::new("git")
        .args(["worktree", "list", "--porcelain"])
        .current_dir(repo_root)
        .output()
        && wt_out.status.success()
        && String::from_utf8_lossy(&wt_out.stdout).contains(&format!("branch {target_ref}"))
    {
        return (
            false,
            None,
            format!("target branch '{target_branch}' is checked out in another worktree"),
        );
    }

    let is_ancestor = Command::new("git")
        .args(["merge-base", "--is-ancestor", &target_ref, staging_commit])
        .current_dir(repo_root)
        .status()
        .is_ok_and(|s| s.success());
    if !is_ancestor {
        return (
            false,
            None,
            format!(
                "target branch '{target_branch}' diverged while '{}' is checked out",
                if current_branch.is_empty() {
                    "detached HEAD"
                } else {
                    &current_branch
                }
            ),
        );
    }

    let upd_out = Command::new("git")
        .args(["update-ref", &target_ref, staging_commit, &old_target_sha])
        .current_dir(repo_root)
        .output();
    match upd_out {
        Ok(o) if o.status.success() => {
            let short: String = staging_commit.chars().take(8).collect();
            (
                true,
                Some(staging_commit.to_owned()),
                format!("fast-forwarded {target_branch} to {short}"),
            )
        }
        Ok(o) => (
            false,
            None,
            format!(
                "git update-ref {target_ref} failed: {}",
                String::from_utf8_lossy(&o.stderr).trim()
            ),
        ),
        Err(e) => (false, None, format!("git update-ref failed: {e}")),
    }
}

#[allow(clippy::too_many_arguments)]
pub async fn promote_candidate_release(
    repo_root: &Path,
    worktree_dir: Option<&Path>,
    exp_id: &str,
    candidate_binary: &Path,
    hypothesis: &str,
    goals: &AutopilotGoalsConfig,
    releases_root_opt: Option<&Path>,
    live_binary_opt: Option<&Path>,
    airig_base_url: &str,
) -> Result<PromotionOutcome, String> {
    let root = releases_root_opt
        .map(Path::to_path_buf)
        .unwrap_or_else(default_releases_root);
    let releases_dir = root.join("releases");
    let bin_dir = root.join("bin");
    let live_bin = live_binary_opt
        .map(Path::to_path_buf)
        .unwrap_or_else(default_live_binary_path);

    fs::create_dir_all(&releases_dir).map_err(|e| e.to_string())?;
    fs::create_dir_all(&bin_dir).map_err(|e| e.to_string())?;

    let current_link = bin_dir.join("current");
    let lkg_link = bin_dir.join("last_known_good");

    let mut prev_good_dir =
        read_symlink_target_or_null(&current_link).or_else(|| read_symlink_target_or_null(&lkg_link));
    let live_sha = sha256_file(&live_bin);
    let prev_sha = prev_good_dir
        .as_ref()
        .and_then(|d| sha256_file(&d.join("airig")).or_else(|| sha256_file(&d.join("airig-serve"))));

    if let Some(ref lsha) = live_sha
        && (prev_good_dir.is_none() || prev_sha.as_deref() != Some(lsha.as_str()))
    {
        let snap_dir = releases_dir.join(format!("baseline-pre-{exp_id}-{}", now_ms()));
        fs::create_dir_all(&snap_dir).map_err(|e| e.to_string())?;
        let snap_bin = snap_dir.join("airig");
        atomic_copy_executable(&live_bin, &snap_bin)?;
        let _ = atomic_symlink_swap(Path::new("airig"), &snap_dir.join("airig-serve"));
        atomic_symlink_swap(&snap_dir, &lkg_link)?;
        prev_good_dir = Some(snap_dir);
    } else if let Some(ref pdir) = prev_good_dir {
        atomic_symlink_swap(pdir, &lkg_link)?;
    }
    let _ = prev_good_dir;

    let release_dir = releases_dir.join(exp_id);
    fs::create_dir_all(&release_dir).map_err(|e| e.to_string())?;
    let staged_bin = release_dir.join("airig");
    atomic_copy_executable(candidate_binary, &staged_bin)?;
    let _ = atomic_symlink_swap(Path::new("airig"), &release_dir.join("airig-serve"));
    let _ = atomic_symlink_swap(Path::new("airig"), &release_dir.join("airig-ctl"));

    if goals.promotion.mode == "staging_branch" {
        let staging_commit = worktree_dir.and_then(|wt| {
            record_winning_diff_on_staging_branch(
                repo_root,
                wt,
                &goals.promotion.staging_branch,
                exp_id,
                hypothesis,
            )
        });
        return Ok(PromotionOutcome {
            ok: true,
            promoted: false,
            rolled_back: false,
            release_dir: release_dir.display().to_string(),
            staging_commit,
            main_commit: None,
            promoted_to_main: Some(false),
            reason: format!(
                "Staged release in {} and branch {} (staging_branch mode)",
                release_dir.display(),
                goals.promotion.staging_branch
            ),
        });
    }

    atomic_symlink_swap(&release_dir, &current_link)?;
    atomic_copy_executable(&staged_bin, &live_bin)?;

    let swap_verify: Result<(), String> = async {
        default_restart_production_service()?;
        default_health_and_chat_probe(airig_base_url, goals).await
    }
    .await;

    match swap_verify {
        Ok(()) => {
            let staging_commit = worktree_dir.and_then(|wt| {
                record_winning_diff_on_staging_branch(
                    repo_root,
                    wt,
                    &goals.promotion.staging_branch,
                    exp_id,
                    hypothesis,
                )
            });
            let mut main_commit = None;
            let mut promoted_to_main = false;
            let mut git_note = String::new();
            if let Some(ref sc) = staging_commit
                && goals.promotion.promote_to_main
            {
                let tb = if goals.promotion.target_branch.is_empty() {
                    "main"
                } else {
                    &goals.promotion.target_branch
                };
                let (ok, mc, msg) = promote_commit_to_target_branch(
                    repo_root,
                    sc,
                    tb,
                    Some(&goals.promotion.staging_branch),
                );
                if ok && mc.is_some() {
                    main_commit = mc;
                    promoted_to_main = true;
                    git_note = format!("; {msg}");
                } else {
                    git_note = format!("; git main promotion skipped ({msg})");
                }
            }
            Ok(PromotionOutcome {
                ok: true,
                promoted: true,
                rolled_back: false,
                release_dir: release_dir.display().to_string(),
                staging_commit,
                main_commit,
                promoted_to_main: Some(promoted_to_main),
                reason: format!(
                    "Hot-swapped live airig binary to {exp_id} and verified /health + quant floor + live chat probe{git_note}"
                ),
            })
        }
        Err(err_msg) => {
            let rb = rollback_to_last_known_good(Some(&root), Some(&live_bin));
            Ok(PromotionOutcome {
                ok: false,
                promoted: false,
                rolled_back: rb.ok,
                release_dir: release_dir.display().to_string(),
                staging_commit: None,
                main_commit: None,
                promoted_to_main: Some(false),
                reason: format!(
                    "Hot-swap probe failed ({err_msg}); auto-rollback={}",
                    if rb.ok { "RESTORED" } else { &rb.reason }
                ),
            })
        }
    }
}

pub fn rollback_to_last_known_good(
    releases_root_opt: Option<&Path>,
    live_binary_opt: Option<&Path>,
) -> RollbackOutcome {
    let root = releases_root_opt
        .map(Path::to_path_buf)
        .unwrap_or_else(default_releases_root);
    let bin_dir = root.join("bin");
    let live_bin = live_binary_opt
        .map(Path::to_path_buf)
        .unwrap_or_else(default_live_binary_path);

    let Some(lkg_dir) = read_symlink_target_or_null(&bin_dir.join("last_known_good")) else {
        return RollbackOutcome {
            ok: false,
            restored_from: None,
            reason: "No last_known_good symlink found".into(),
        };
    };
    let lkg_bin = if lkg_dir.join("airig").is_file() {
        lkg_dir.join("airig")
    } else {
        lkg_dir.join("airig-serve")
    };
    if !lkg_bin.is_file() {
        return RollbackOutcome {
            ok: false,
            restored_from: Some(lkg_dir.display().to_string()),
            reason: format!("Missing binary at {}", lkg_bin.display()),
        };
    }

    if let Err(e) = atomic_symlink_swap(&lkg_dir, &bin_dir.join("current")) {
        return RollbackOutcome {
            ok: false,
            restored_from: Some(lkg_dir.display().to_string()),
            reason: e,
        };
    }
    if let Err(e) = atomic_copy_executable(&lkg_bin, &live_bin) {
        return RollbackOutcome {
            ok: false,
            restored_from: Some(lkg_dir.display().to_string()),
            reason: e,
        };
    }
    if let Err(e) = default_restart_production_service() {
        return RollbackOutcome {
            ok: false,
            restored_from: Some(lkg_dir.display().to_string()),
            reason: e,
        };
    }
    RollbackOutcome {
        ok: true,
        restored_from: Some(lkg_dir.display().to_string()),
        reason: format!("Restored live airig binary from {}", lkg_dir.display()),
    }
}
