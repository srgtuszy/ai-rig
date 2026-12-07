use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnowledgeSeed {
    pub kind: String,
    pub repo_or_domain: String,
    pub path: String,
    pub symbols: Vec<String>,
    pub unsafe_invariants: Vec<String>,
    /// Context provided ONLY to the Frontier/Colab Teacher (stripped from Student prompt!).
    pub teacher_context: String,
    /// System rulebook provided ONLY to Teacher (`AGENTS.md`, `DESIGN.md`), internalized into weights.
    pub internalized_rules: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReBinarySeed {
    pub opt_profile: String,
    pub symbol_name: String,
    pub stripped_disasm: String,
    pub ground_truth_rust_source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerificationOutcome {
    pub passed: bool,
    pub exit_code: i32,
    pub compiler_errors: Vec<String>,
}

fn should_skip_dir(name: &str) -> bool {
    matches!(
        name,
        ".git" | "target" | "node_modules" | ".venv" | "__pycache__" | "backups" | ".rocprofv3"
    )
}

fn extract_rust_symbols_and_unsafe(src: &str) -> (Vec<String>, Vec<String>) {
    let mut symbols = Vec::new();
    let mut unsafe_notes = Vec::new();
    let lines: Vec<&str> = src.lines().collect();
    for (idx, &raw) in lines.iter().enumerate() {
        let t = raw.trim();
        for kw in ["pub fn ", "fn ", "pub struct ", "struct ", "pub enum ", "pub trait "] {
            if let Some(rest) = t.strip_prefix(kw) {
                let ident: String = rest
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                if !ident.is_empty() && symbols.len() < 64 {
                    symbols.push(ident);
                }
                break;
            }
        }
        if (t.contains("unsafe ") || t.contains("SAFETY:")) && unsafe_notes.len() < 16 {
            let start = idx.saturating_sub(1);
            let end = (idx + 3).min(lines.len());
            unsafe_notes.push(lines[start..end].join("\n"));
        }
    }
    (symbols, unsafe_notes)
}

/// Walk a target repository (`repo_root`), extracting structural code slices, symbol graphs,
/// safety invariants, recent git commit diffs, and `internalize_docs` (`AGENTS.md` / `DESIGN.md`)
/// into a JSONL seed bundle for Frontier/Colab Context-Distillation synthesis.
pub fn ingest_repository_to_jsonl(
    repo_root: &Path,
    internalize_docs: &[String],
    out_jsonl: &Path,
) -> Result<usize, String> {
    if !repo_root.is_dir() {
        return Err(format!("repository root does not exist: {}", repo_root.display()));
    }
    let repo_name = repo_root
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("repo")
        .to_owned();

    let mut rules_blob = String::new();
    for doc_name in internalize_docs {
        let p = repo_root.join(doc_name);
        if p.is_file()
            && let Ok(txt) = fs::read_to_string(&p)
        {
            rules_blob.push_str(&format!("### {doc_name}\n"));
            let cap = txt.len().min(24_000);
            rules_blob.push_str(&txt[..cap]);
            rules_blob.push('\n');
        }
    }

    let mut files = Vec::new();
    let mut stack = vec![repo_root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        entries.sort();
        for path in entries {
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if path.is_dir() {
                if !should_skip_dir(name) {
                    stack.push(path);
                }
            } else if path.is_file() {
                let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
                if matches!(ext, "rs" | "hip" | "c" | "h" | "cpp" | "py" | "ts" | "toml" | "md") {
                    files.push(path);
                }
            }
        }
    }

    if let Some(parent) = out_jsonl.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let f = File::create(out_jsonl).map_err(|e| e.to_string())?;
    let mut w = BufWriter::new(f);
    let mut count = 0usize;

    for path in files {
        let Ok(txt) = fs::read_to_string(&path) else {
            continue;
        };
        if txt.trim().is_empty() {
            continue;
        }
        let rel = path
            .strip_prefix(repo_root)
            .unwrap_or(&path)
            .to_string_lossy()
            .into_owned();
        let (symbols, unsafe_invariants) = extract_rust_symbols_and_unsafe(&txt);

        // Chunk large files (`> 16 KB`) into overlapping structural windows so full logic stays intact.
        let bytes = txt.as_bytes();
        let win = 16_384usize;
        let mut off = 0usize;
        while off < bytes.len() {
            let mut end = (off + win).min(bytes.len());
            while end < bytes.len() && !txt.is_char_boundary(end) {
                end += 1;
            }
            let slice = &txt[off..end];
            let seed = KnowledgeSeed {
                kind: "repo_module".into(),
                repo_or_domain: repo_name.clone(),
                path: rel.clone(),
                symbols: symbols.clone(),
                unsafe_invariants: unsafe_invariants.clone(),
                teacher_context: slice.to_owned(),
                internalized_rules: rules_blob.clone(),
            };
            let line = serde_json::to_string(&seed).map_err(|e| e.to_string())?;
            writeln!(w, "{line}").map_err(|e| e.to_string())?;
            count += 1;
            if end == bytes.len() {
                break;
            }
            off = end.saturating_sub(1024);
            while off > 0 && !txt.is_char_boundary(off) {
                off -= 1;
            }
        }
    }

    // Also harvest recent git commit diffs (`parent -> patch`) for real bugfix/refactor replay!
    if let Ok(out) = Command::new("git")
        .args(["-C", &repo_root.to_string_lossy(), "log", "-n", "25", "-p", "--no-color"])
        .output()
        && out.status.success()
    {
        let log_txt = String::from_utf8_lossy(&out.stdout);
        for commit_chunk in log_txt.split("\ncommit ").take(25) {
            let trimmed = commit_chunk.trim();
            if trimmed.len() < 64 {
                continue;
            }
            let cap = trimmed.char_indices().nth(12_000).map_or(trimmed.len(), |(i, _)| i);
            let seed = KnowledgeSeed {
                kind: "git_commit_replay".into(),
                repo_or_domain: repo_name.clone(),
                path: "git_history".into(),
                symbols: Vec::new(),
                unsafe_invariants: Vec::new(),
                teacher_context: trimmed[..cap].to_owned(),
                internalized_rules: rules_blob.clone(),
            };
            let line = serde_json::to_string(&seed).map_err(|e| e.to_string())?;
            writeln!(w, "{line}").map_err(|e| e.to_string())?;
            count += 1;
        }
    }

    w.flush().map_err(|e| e.to_string())?;
    Ok(count)
}

/// Deterministic Rust compiler & test verification gate: compiles `rust_snippet` in an isolated
/// temporary crate (`rustc --edition 2024 --crate-type lib` + optional `--test`) and extracts structured errors.
pub fn verify_rust_snippet_standalone(
    rust_code: &str,
    run_tests: bool,
) -> Result<VerificationOutcome, String> {
    let tmp_dir = std::env::temp_dir().join(format!(
        "airig_verify_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    fs::create_dir_all(&tmp_dir).map_err(|e| e.to_string())?;
    let src_path = tmp_dir.join("lib.rs");
    let bin_path = tmp_dir.join("out_bin");
    fs::write(&src_path, rust_code).map_err(|e| e.to_string())?;

    let mut cmd = Command::new("rustc");
    cmd.arg("--edition=2024")
        .arg("--error-format=json")
        .arg("-Dwarnings");
    if run_tests {
        cmd.arg("--test");
    } else {
        cmd.arg("--crate-type=lib");
    }
    cmd.arg(&src_path).arg("-o").arg(&bin_path);

    let out = cmd.output().map_err(|e| format!("invoke rustc: {e}"))?;
    let mut errors = Vec::new();
    let stderr_str = String::from_utf8_lossy(&out.stderr);
    for line in stderr_str.lines() {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(line)
            && val.get("level").and_then(|l| l.as_str()) == Some("error")
            && let Some(msg) = val.get("message").and_then(|m| m.as_str())
        {
            errors.push(msg.to_owned());
        }
    }

    let mut passed = out.status.success();
    let mut code = out.status.code().unwrap_or(-1);
    if passed && run_tests {
        let test_run = Command::new(&bin_path)
            .output()
            .map_err(|e| format!("run compiled test binary: {e}"))?;
        passed = test_run.status.success();
        code = test_run.status.code().unwrap_or(-1);
        if !passed {
            errors.push(String::from_utf8_lossy(&test_run.stdout).into_owned());
        }
    }

    let _ = fs::remove_dir_all(&tmp_dir);
    Ok(VerificationOutcome {
        passed,
        exit_code: code,
        compiler_errors: errors,
    })
}

/// Automated Stripped-to-Source Ground-Truth Factory for Security & Defensive Reverse Engineering:
/// Compiles `rust_source` at `-C opt-level={1,2,3}`, strips symbols, and disassembles via `objdump -d -M intel`
/// to yield mathematically verified `(stripped_asm <-> original_source)` training pairs.
pub fn build_verified_stripped_re_pairs(
    symbol_name: &str,
    rust_source: &str,
    opt_levels: &[&str],
) -> Result<Vec<ReBinarySeed>, String> {
    let tmp_dir = std::env::temp_dir().join(format!(
        "airig_refactory_{}_{}",
        std::process::id(),
        symbol_name
    ));
    fs::create_dir_all(&tmp_dir).map_err(|e| e.to_string())?;
    let src_path = tmp_dir.join("re_target.rs");
    fs::write(&src_path, rust_source).map_err(|e| e.to_string())?;

    let mut pairs = Vec::new();
    for &opt in opt_levels {
        let so_path = tmp_dir.join(format!("libtarget_{opt}.so"));
        let status = Command::new("rustc")
            .args([
                "--edition=2024",
                "--crate-type=cdylib",
                "-C",
                &format!("opt-level={opt}"),
                "-C",
                "strip=symbols",
            ])
            .arg(&src_path)
            .arg("-o")
            .arg(&so_path)
            .output()
            .map_err(|e| format!("rustc cdylib: {e}"))?;
        if !status.status.success() {
            let _ = fs::remove_dir_all(&tmp_dir);
            return Err(format!(
                "RE factory rustc failed: {}",
                String::from_utf8_lossy(&status.stderr)
            ));
        }
        let dis = Command::new("objdump")
            .args(["-d", "-M", "intel", "--no-show-raw-insn"])
            .arg(&so_path)
            .output()
            .map_err(|e| format!("objdump: {e}"))?;
        if dis.status.success() {
            let asm = String::from_utf8_lossy(&dis.stdout).into_owned();
            pairs.push(ReBinarySeed {
                opt_profile: format!("O{opt}-stripped"),
                symbol_name: symbol_name.to_owned(),
                stripped_disasm: asm,
                ground_truth_rust_source: rust_source.to_owned(),
            });
        }
    }

    let _ = fs::remove_dir_all(&tmp_dir);
    Ok(pairs)
}
