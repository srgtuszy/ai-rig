use crate::tools::{ToolDescriptor, ToolKind};
use base64::Engine;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::io::AsyncReadExt;
use tokio::process::Command;

pub const DEFAULT_READ_MAX_LINES: usize = 2_000;
pub const DEFAULT_READ_MAX_BYTES: usize = 50 * 1024;
pub const MAX_IMAGE_READ_BYTES: u64 = 10 * 1024 * 1024;
pub const DEFAULT_BASH_TIMEOUT_SECS: f64 = 120.0;
pub const MAX_BASH_TIMEOUT_SECS: f64 = 1_800.0;
pub const BASH_MODEL_MAX_BYTES: usize = 20 * 1024;
pub const BASH_MODEL_MAX_LINES: usize = 500;
pub const BASH_STRUCTURED_MAX_BYTES: usize = 1024 * 1024;
pub const DEFAULT_GREP_LIMIT: usize = 100;
pub const MAX_GREP_LINE_CHARS: usize = 500;
pub const DEFAULT_FIND_LIMIT: usize = 1_000;
pub const DEFAULT_LS_LIMIT: usize = 500;
pub const MAX_WORKING_STATE_BYTES: usize = 2_048;

pub const WORKSPACE_TOOL_NAMES: &[&str] = &[
    "read",
    "write",
    "edit",
    "bash",
    "grep",
    "find",
    "ls",
    "update_state",
];

#[derive(Default)]
pub struct FileMutationLocks {
    map: Mutex<HashMap<PathBuf, Arc<tokio::sync::Mutex<()>>>>,
}

impl FileMutationLocks {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn lock_for(&self, path: &Path) -> Arc<tokio::sync::Mutex<()>> {
        let key = std::fs::canonicalize(path).unwrap_or_else(|_| normalize_lexical_path(path));
        let mut guard = self.map.lock().unwrap();
        if guard.len() > 2_048 {
            guard.retain(|_, arc| Arc::strong_count(arc) > 1);
        }
        Arc::clone(
            guard
                .entry(key)
                .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(()))),
        )
    }
}

#[derive(Debug)]
pub struct WorkspaceToolFailure {
    pub message: String,
    pub metadata: Option<Value>,
}

impl From<String> for WorkspaceToolFailure {
    fn from(message: String) -> Self {
        Self {
            message,
            metadata: None,
        }
    }
}

impl From<&str> for WorkspaceToolFailure {
    fn from(message: &str) -> Self {
        Self {
            message: message.to_owned(),
            metadata: None,
        }
    }
}

pub fn normalize_lexical_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push("..");
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

pub fn resolve_workspace_path(raw: &str, cwd: &Path) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    let cleaned = trimmed.strip_prefix('@').unwrap_or(trimmed).trim();
    if cleaned.is_empty() {
        return Err("Path cannot be empty".into());
    }
    if cleaned == "~" {
        let home = std::env::var("HOME")
            .ok()
            .filter(|h| !h.trim().is_empty())
            .ok_or("HOME environment variable is not set")?;
        return Ok(PathBuf::from(home));
    }
    if let Some(rest) = cleaned.strip_prefix("~/") {
        let home = std::env::var("HOME")
            .ok()
            .filter(|h| !h.trim().is_empty())
            .ok_or("HOME environment variable is not set")?;
        return Ok(normalize_lexical_path(&PathBuf::from(home).join(rest)));
    }
    let p = Path::new(cleaned);
    if p.is_absolute() {
        Ok(normalize_lexical_path(p))
    } else {
        Ok(normalize_lexical_path(&cwd.join(p)))
    }
}

fn display_rel_or_abs(target: &Path, cwd: &Path) -> String {
    target
        .strip_prefix(cwd)
        .map(|rel| {
            let s = rel.to_string_lossy().replace('\\', "/");
            if s.is_empty() { ".".into() } else { s }
        })
        .unwrap_or_else(|_| target.display().to_string())
}

pub fn ensure_pi_gitignore(cwd: &Path) {
    let pi_dir = cwd.join(".pi");
    if std::fs::create_dir_all(&pi_dir).is_ok() {
        let gi = pi_dir.join(".gitignore");
        if !gi.exists() {
            let _ = std::fs::write(&gi, "scratch/\nstate.md\ncontinuity.md\n");
        }
    }
}

pub fn workspace_tool_descriptors(is_on: impl Fn(&str) -> bool) -> Vec<ToolDescriptor> {
    vec![
        ToolDescriptor {
            name: "read".into(),
            description: "Read the contents of a file (text or image). Output for text files is 1-indexed and capped to 2000 lines or 50 KB per call; pass offset and limit to paginate large files. Use read instead of cat or sed.".into(),
            kind: ToolKind::Builtin,
            source: "builtin".into(),
            enabled: is_on("read"),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file to read (relative to workspace cwd or absolute)."
                    },
                    "offset": {
                        "type": "integer",
                        "description": "1-indexed line number to start reading from (default 1)."
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of lines to read (default 2000)."
                    }
                },
                "required": ["path"]
            }),
            http: None,
            command: None,
        },
        ToolDescriptor {
            name: "write".into(),
            description: "Create a new file or overwrite an existing file with complete contents. Automatically creates parent directories if needed. Use edit instead of write for surgical modifications to existing files.".into(),
            kind: ToolKind::Builtin,
            source: "builtin".into(),
            enabled: is_on("write"),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file to write (relative to workspace cwd or absolute)."
                    },
                    "content": {
                        "type": "string",
                        "description": "Full text content to write to the file."
                    }
                },
                "required": ["path", "content"]
            }),
            http: None,
            command: None,
        },
        ToolDescriptor {
            name: "edit".into(),
            description: "Edit a single file using exact text replacement. Every edits[].oldText must match a unique, non-overlapping region of the original file. Merge nearby changes into one edit instead of emitting overlapping edits.".into(),
            kind: ToolKind::Builtin,
            source: "builtin".into(),
            enabled: is_on("edit"),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file to edit (relative to workspace cwd or absolute)."
                    },
                    "edits": {
                        "type": "array",
                        "description": "One or more targeted replacements matched against the original file.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "oldText": {
                                    "type": "string",
                                    "description": "Exact existing text to replace (must occur uniquely and not overlap other edits)."
                                },
                                "newText": {
                                    "type": "string",
                                    "description": "Replacement text."
                                }
                            },
                            "required": ["oldText", "newText"]
                        }
                    }
                },
                "required": ["path", "edits"]
            }),
            http: None,
            command: None,
        },
        ToolDescriptor {
            name: "bash".into(),
            description: "Execute a bash command in the workspace working directory. Captures combined stdout and stderr, kills child process groups on timeout, and offloads outputs over 20 KB to .pi/scratch/tool-outputs/. For web pages, SPAs, Shadow-DOM apps, or bot-protected sites, call `web_browse` instead of spawning manual Xvfb/Chromium CDP scripts.".into(),
            kind: ToolKind::Builtin,
            source: "builtin".into(),
            enabled: is_on("bash"),
            parameters: json!({
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command to execute via /bin/bash."
                    },
                    "timeout": {
                        "type": "number",
                        "description": "Optional timeout in seconds (default 120, max 1800)."
                    }
                },
                "required": ["command"]
            }),
            http: None,
            command: None,
        },
        ToolDescriptor {
            name: "grep".into(),
            description: "Search file contents for regex or literal patterns using ripgrep (respects .gitignore).".into(),
            kind: ToolKind::Builtin,
            source: "builtin".into(),
            enabled: is_on("grep"),
            parameters: json!({
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Regex or literal search pattern."
                    },
                    "path": {
                        "type": "string",
                        "description": "Directory or file to search (default workspace cwd)."
                    },
                    "glob": {
                        "type": "string",
                        "description": "Optional file glob filter, e.g. '*.rs' or 'crates/**'."
                    },
                    "ignoreCase": {
                        "type": "boolean",
                        "description": "Case-insensitive search (default false)."
                    },
                    "literal": {
                        "type": "boolean",
                        "description": "Treat pattern as literal string rather than regex (default false)."
                    },
                    "context": {
                        "type": "integer",
                        "description": "Number of context lines before and after each match (default 0)."
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of matches to return (default 100)."
                    }
                },
                "required": ["pattern"]
            }),
            http: None,
            command: None,
        },
        ToolDescriptor {
            name: "find".into(),
            description: "Find files by glob or substring pattern in the workspace (respects .gitignore).".into(),
            kind: ToolKind::Builtin,
            source: "builtin".into(),
            enabled: is_on("find"),
            parameters: json!({
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Glob pattern to match files, e.g. '*.rs' or '*router*'."
                    },
                    "path": {
                        "type": "string",
                        "description": "Directory to search in (default workspace cwd)."
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of paths to return (default 1000)."
                    }
                },
                "required": ["pattern"]
            }),
            http: None,
            command: None,
        },
        ToolDescriptor {
            name: "ls".into(),
            description: "List directory contents (entries sorted alphabetically, directories suffixed with '/').".into(),
            kind: ToolKind::Builtin,
            source: "builtin".into(),
            enabled: is_on("ls"),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory to list (default workspace cwd)."
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of entries to return (default 500)."
                    }
                },
                "required": []
            }),
            http: None,
            command: None,
        },
        ToolDescriptor {
            name: "update_state".into(),
            description: "Update the compact <=2 KB working state ledger (.pi/state.md) with goal, confirmed facts, ruled-out dead ends, and next step. Preserved across compactions and shared between Pi, Web UI, and subagents.".into(),
            kind: ToolKind::Builtin,
            source: "builtin".into(),
            enabled: is_on("update_state"),
            parameters: json!({
                "type": "object",
                "properties": {
                    "goal": {
                        "type": "string",
                        "description": "Concise current goal."
                    },
                    "confirmed": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Verified facts with exact paths and symbols."
                    },
                    "dead_ends": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Hypotheses or approaches confirmed not to work."
                    },
                    "next_step": {
                        "type": "string",
                        "description": "Immediate concrete next action."
                    }
                },
                "required": []
            }),
            http: None,
            command: None,
        },
    ]
}

fn detect_image_mime(path: &Path, bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() >= 8 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" {
        return Some("image/png");
    }
    if bytes.len() >= 3 && &bytes[..3] == b"\xff\xd8\xff" {
        return Some("image/jpeg");
    }
    if bytes.len() >= 6 && (&bytes[..6] == b"GIF87a" || &bytes[..6] == b"GIF89a") {
        return Some("image/gif");
    }
    if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Some("image/webp");
    }
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("png") => Some("image/png"),
        Some("jpg" | "jpeg") => Some("image/jpeg"),
        Some("gif") => Some("image/gif"),
        Some("webp") => Some("image/webp"),
        _ => None,
    }
}

pub async fn exec_read(
    cwd: &Path,
    args: &Value,
) -> Result<(String, bool, Option<Value>), WorkspaceToolFailure> {
    let raw_path = args
        .get("path")
        .or_else(|| args.get("file_path"))
        .and_then(Value::as_str)
        .ok_or_else(|| WorkspaceToolFailure::from("Missing required string parameter 'path'"))?;
    let target = resolve_workspace_path(raw_path, cwd)?;
    let meta = std::fs::metadata(&target)
        .map_err(|e| WorkspaceToolFailure::from(format!("Cannot access '{}': {e}", target.display())))?;
    if meta.is_dir() {
        return Err(WorkspaceToolFailure::from(format!(
            "'{}' is a directory. Use `ls` to list directory contents.",
            display_rel_or_abs(&target, cwd)
        )));
    }

    let raw_bytes = std::fs::read(&target)
        .map_err(|e| WorkspaceToolFailure::from(format!("Failed to read '{}': {e}", target.display())))?;

    if let Some(mime) = detect_image_mime(&target, &raw_bytes) {
        if (raw_bytes.len() as u64) > MAX_IMAGE_READ_BYTES {
            return Err(WorkspaceToolFailure::from(format!(
                "Image '{}' is too large ({} bytes > {} bytes max)",
                display_rel_or_abs(&target, cwd),
                raw_bytes.len(),
                MAX_IMAGE_READ_BYTES
            )));
        }
        let b64 = base64::engine::general_purpose::STANDARD.encode(&raw_bytes);
        let note = format!(
            "Read image file {} [{} · {} bytes]",
            display_rel_or_abs(&target, cwd),
            mime,
            raw_bytes.len()
        );
        let md = json!({
            "kind": "image",
            "path": target.display().to_string(),
            "mime_type": mime,
            "bytes": raw_bytes.len(),
            "data_base64": b64,
            "structured_content": {
                "type": "image",
                "data": b64,
                "mimeType": mime,
                "note": note,
            }
        });
        return Ok((note, false, Some(md)));
    }

    let probe_len = raw_bytes.len().min(8_192);
    if raw_bytes[..probe_len].contains(&0) {
        return Err(WorkspaceToolFailure::from(format!(
            "Cannot read binary file '{}' ({} bytes).",
            display_rel_or_abs(&target, cwd),
            raw_bytes.len()
        )));
    }

    let text = String::from_utf8_lossy(&raw_bytes);
    let text_clean = text.strip_prefix('\u{feff}').unwrap_or(&text);
    let all_lines: Vec<&str> = if text_clean.is_empty() {
        Vec::new()
    } else {
        text_clean
            .split('\n')
            .map(|l| l.strip_suffix('\r').unwrap_or(l))
            .collect()
    };
    let total_lines = all_lines.len();

    let offset = args
        .get("offset")
        .and_then(Value::as_i64)
        .unwrap_or(1)
        .max(1) as usize;
    let limit = args
        .get("limit")
        .and_then(Value::as_u64)
        .map(|n| (n as usize).clamp(1, 20_000))
        .unwrap_or(DEFAULT_READ_MAX_LINES);

    if total_lines == 0 {
        let md = json!({
            "path": target.display().to_string(),
            "total_lines": 0,
            "start_line": 1,
            "end_line": 0,
            "structured_content": "",
        });
        return Ok((String::new(), false, Some(md)));
    }

    if offset > total_lines {
        return Err(WorkspaceToolFailure::from(format!(
            "Offset {offset} is beyond end of file ({total_lines} lines total in '{}').",
            display_rel_or_abs(&target, cwd)
        )));
    }

    let start_idx = offset - 1;
    let max_end_idx = total_lines.min(start_idx.saturating_add(limit));
    let mut out = String::new();
    let mut bytes_used = 0usize;
    let mut end_idx = start_idx;
    let mut hit_byte_cap = false;

    for (idx, line) in all_lines[start_idx..max_end_idx].iter().enumerate() {
        let add_bytes = line.len() + usize::from(idx > 0);
        if idx > 0 && bytes_used + add_bytes > DEFAULT_READ_MAX_BYTES {
            hit_byte_cap = true;
            break;
        }
        if idx > 0 {
            out.push('\n');
        }
        if line.len() > DEFAULT_READ_MAX_BYTES && idx == 0 {
            let mut cut = DEFAULT_READ_MAX_BYTES;
            while cut > 0 && !line.is_char_boundary(cut) {
                cut -= 1;
            }
            out.push_str(&line[..cut]);
            hit_byte_cap = true;
            end_idx = start_idx + 1;
            break;
        }
        out.push_str(line);
        bytes_used += add_bytes;
        end_idx = start_idx + idx + 1;
    }

    let truncated = hit_byte_cap || end_idx < total_lines && (args.get("limit").is_none() || hit_byte_cap);
    if end_idx < total_lines {
        let next_offset = end_idx + 1;
        out.push_str(&format!(
            "\n\n[Showing lines {offset}-{end_idx} of {total_lines}. Use offset={next_offset} to continue.]"
        ));
    }

    let md = json!({
        "path": target.display().to_string(),
        "total_lines": total_lines,
        "start_line": offset,
        "end_line": end_idx,
        "truncated": truncated,
        "structured_content": out,
    });
    Ok((out, truncated, Some(md)))
}

pub async fn exec_write(
    locks: &FileMutationLocks,
    cwd: &Path,
    args: &Value,
) -> Result<(String, bool, Option<Value>), WorkspaceToolFailure> {
    let raw_path = args
        .get("path")
        .or_else(|| args.get("file_path"))
        .and_then(Value::as_str)
        .ok_or_else(|| WorkspaceToolFailure::from("Missing required string parameter 'path'"))?;
    let content = args
        .get("content")
        .and_then(Value::as_str)
        .ok_or_else(|| WorkspaceToolFailure::from("Missing required string parameter 'content'"))?;

    let target = resolve_workspace_path(raw_path, cwd)?;
    let file_lock = locks.lock_for(&target);
    let _guard = file_lock.lock().await;

    if let Some(parent) = target.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| {
            WorkspaceToolFailure::from(format!(
                "Failed to create parent directory '{}': {e}",
                parent.display()
            ))
        })?;
    }

    std::fs::write(&target, content.as_bytes())
        .map_err(|e| WorkspaceToolFailure::from(format!("Failed to write '{}': {e}", target.display())))?;

    let bytes = content.len();
    let lines = if content.is_empty() {
        0
    } else {
        content.lines().count()
    };
    let disp = display_rel_or_abs(&target, cwd);
    let msg = format!("Successfully wrote {bytes} bytes ({lines} lines) to {disp}");
    let md = json!({
        "path": target.display().to_string(),
        "bytes": bytes,
        "lines": lines,
    });
    Ok((msg, false, Some(md)))
}

#[derive(Debug, Clone)]
struct EditHunk {
    old_text: String,
    new_text: String,
}

fn parse_edit_hunks(args: &Value) -> Result<Vec<EditHunk>, String> {
    let extract_one = |obj: &Value| -> Option<EditHunk> {
        let old_t = obj
            .get("oldText")
            .or_else(|| obj.get("old_text"))
            .or_else(|| obj.get("target"))
            .and_then(Value::as_str)?;
        let new_t = obj
            .get("newText")
            .or_else(|| obj.get("new_text"))
            .or_else(|| obj.get("replacement"))
            .and_then(Value::as_str)?;
        Some(EditHunk {
            old_text: old_t.to_owned(),
            new_text: new_t.to_owned(),
        })
    };

    let mut hunks = Vec::new();
    if let Some(edits_val) = args.get("edits") {
        match edits_val {
            Value::Array(arr) => {
                for item in arr {
                    let h = extract_one(item).ok_or(
                        "Each entry in 'edits' must be an object with string 'oldText' and 'newText'",
                    )?;
                    hunks.push(h);
                }
            }
            Value::Object(_) => {
                let h = extract_one(edits_val)
                    .ok_or("Object 'edits' must contain string 'oldText' and 'newText'")?;
                hunks.push(h);
            }
            Value::String(s) => {
                let parsed: Value = serde_json::from_str(s)
                    .map_err(|e| format!("Invalid JSON string in 'edits': {e}"))?;
                if let Some(arr) = parsed.as_array() {
                    for item in arr {
                        let h = extract_one(item).ok_or(
                            "Each entry in 'edits' must contain string 'oldText' and 'newText'",
                        )?;
                        hunks.push(h);
                    }
                } else if let Some(h) = extract_one(&parsed) {
                    hunks.push(h);
                } else {
                    return Err("Parsed 'edits' must be a non-empty array of {oldText, newText}".into());
                }
            }
            _ => return Err("'edits' must be an array of {oldText, newText} objects".into()),
        }
    }

    if let Some(top_hunk) = extract_one(args) {
        hunks.push(top_hunk);
    }

    if hunks.is_empty() {
        return Err(
            "Edit tool requires non-empty 'edits' array of {oldText, newText} replacements.".into(),
        );
    }
    Ok(hunks)
}

fn normalize_to_lf(s: &str) -> String {
    if s.contains("\r\n") {
        s.replace("\r\n", "\n")
    } else {
        s.to_owned()
    }
}

fn generate_compact_diff(
    rel_path: &str,
    before_lf: &str,
    after_lf: &str,
) -> (String, usize, usize, Option<usize>) {
    let old_lines: Vec<&str> = before_lf.split('\n').collect();
    let new_lines: Vec<&str> = after_lf.split('\n').collect();

    let mut prefix = 0usize;
    while prefix < old_lines.len()
        && prefix < new_lines.len()
        && old_lines[prefix] == new_lines[prefix]
    {
        prefix += 1;
    }

    let mut old_end = old_lines.len();
    let mut new_end = new_lines.len();
    while old_end > prefix
        && new_end > prefix
        && old_lines[old_end - 1] == new_lines[new_end - 1]
    {
        old_end -= 1;
        new_end -= 1;
    }

    let removed = old_end.saturating_sub(prefix);
    let added = new_end.saturating_sub(prefix);
    let first_changed_line = if removed > 0 || added > 0 {
        Some(prefix + 1)
    } else {
        None
    };

    let ctx_before = prefix.saturating_sub(3);
    let old_ctx_after = (old_end + 3).min(old_lines.len());
    let new_ctx_after = (new_end + 3).min(new_lines.len());

    let mut diff = String::new();
    diff.push_str(&format!("--- a/{rel_path}\n+++ b/{rel_path}\n"));
    diff.push_str(&format!(
        "@@ -{},{} +{},{} @@\n",
        ctx_before + 1,
        old_ctx_after.saturating_sub(ctx_before),
        ctx_before + 1,
        new_ctx_after.saturating_sub(ctx_before),
    ));
    for l in &old_lines[ctx_before..prefix] {
        diff.push(' ');
        diff.push_str(l);
        diff.push('\n');
    }
    for l in &old_lines[prefix..old_end] {
        diff.push('-');
        diff.push_str(l);
        diff.push('\n');
    }
    for l in &new_lines[prefix..new_end] {
        diff.push('+');
        diff.push_str(l);
        diff.push('\n');
    }
    for l in &new_lines[new_end..new_ctx_after] {
        diff.push(' ');
        diff.push_str(l);
        diff.push('\n');
    }
    let (clipped_diff, _) = truncate_chars(&diff, 12_000);
    (clipped_diff, added, removed, first_changed_line)
}

pub async fn exec_edit(
    locks: &FileMutationLocks,
    cwd: &Path,
    args: &Value,
) -> Result<(String, bool, Option<Value>), WorkspaceToolFailure> {
    let raw_path = args
        .get("path")
        .or_else(|| args.get("file_path"))
        .and_then(Value::as_str)
        .ok_or_else(|| WorkspaceToolFailure::from("Missing required string parameter 'path'"))?;
    let hunks = parse_edit_hunks(args)?;

    let target = resolve_workspace_path(raw_path, cwd)?;
    let disp = display_rel_or_abs(&target, cwd);
    let file_lock = locks.lock_for(&target);
    let _guard = file_lock.lock().await;

    let raw_bytes = std::fs::read(&target).map_err(|e| {
        WorkspaceToolFailure::from(format!("Cannot read file '{disp}' for edit: {e}"))
    })?;
    let raw_str = std::str::from_utf8(&raw_bytes).map_err(|_| {
        WorkspaceToolFailure::from(format!("Cannot edit non-UTF-8 file '{disp}'."))
    })?;

    let (bom, without_bom) = if let Some(rest) = raw_str.strip_prefix('\u{feff}') {
        ("\u{feff}", rest)
    } else {
        ("", raw_str)
    };
    let uses_crlf = without_bom.contains("\r\n");
    let orig_lf = normalize_to_lf(without_bom);

    let mut matched_spans: Vec<(usize, usize, String)> = Vec::with_capacity(hunks.len());
    let mut any_effective_change = false;

    for (idx, h) in hunks.iter().enumerate() {
        let needle = normalize_to_lf(&h.old_text);
        let repl = normalize_to_lf(&h.new_text);
        if needle.is_empty() {
            return Err(WorkspaceToolFailure::from(format!(
                "Edit #{}: 'oldText' cannot be empty in '{disp}'.",
                idx + 1
            )));
        }
        if needle != repl {
            any_effective_change = true;
        }
        let first = orig_lf.find(&needle).ok_or_else(|| {
            WorkspaceToolFailure::from(format!(
                "Edit #{}: exact 'oldText' was not found in '{disp}'. Read the target lines first and copy exact whitespace.",
                idx + 1
            ))
        })?;
        let after_first = first + needle.len();
        if orig_lf[after_first..].contains(&needle) {
            let count = orig_lf.matches(&needle).count();
            return Err(WorkspaceToolFailure::from(format!(
                "Edit #{}: found {count} occurrences of 'oldText' in '{disp}'. Include more surrounding context lines so it matches uniquely.",
                idx + 1
            )));
        }
        matched_spans.push((first, after_first, repl));
    }

    if !any_effective_change {
        return Err(WorkspaceToolFailure::from(format!(
            "Edit rejected: 'oldText' and 'newText' are identical (0-line no-op in '{disp}' — that exact text is already present verbatim in '{disp}', so no further edit or diff check is needed on those lines)."
        )));
    }

    matched_spans.sort_by_key(|(start, _, _)| *start);
    for w in matched_spans.windows(2) {
        let (s1, e1, _) = &w[0];
        let (s2, e2, _) = &w[1];
        if *e1 > *s2 {
            return Err(WorkspaceToolFailure::from(format!(
                "Edit failed: overlapping edits in '{disp}' (byte spans {s1}..{e1} and {s2}..{e2}). Merge nearby changes into a single edit."
            )));
        }
    }

    let mut updated_lf = orig_lf.clone();
    for (start, end, repl) in matched_spans.iter().rev() {
        updated_lf.replace_range(*start..*end, repl);
    }

    if updated_lf == orig_lf {
        return Err(WorkspaceToolFailure::from(format!(
            "Edit rejected: resulting content of '{disp}' is unchanged."
        )));
    }

    let final_body = if uses_crlf {
        updated_lf.replace('\n', "\r\n")
    } else {
        updated_lf.clone()
    };
    let mut final_full = String::with_capacity(bom.len() + final_body.len());
    final_full.push_str(bom);
    final_full.push_str(&final_body);

    std::fs::write(&target, final_full.as_bytes())
        .map_err(|e| WorkspaceToolFailure::from(format!("Failed to write '{disp}': {e}")))?;

    let (diff, added, removed, first_changed_line) =
        generate_compact_diff(&disp, &orig_lf, &updated_lf);
    let out = format!(
        "Successfully applied {} edit(s) to {disp} (+{added}/-{removed} lines).\n\n{diff}",
        hunks.len()
    );
    let md = json!({
        "path": target.display().to_string(),
        "edits_applied": hunks.len(),
        "lines_added": added,
        "lines_removed": removed,
        "first_changed_line": first_changed_line,
        "diff": diff,
        "patch": diff,
    });
    Ok((out, false, Some(md)))
}

fn build_shell_path() -> String {
    let existing = std::env::var("PATH").unwrap_or_else(|_| "/usr/local/bin:/usr/bin:/bin".into());
    let mut parts: Vec<String> = Vec::new();
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        let h = PathBuf::from(&home);
        let nvm_vers = h.join(".nvm/versions/node");
        if let Ok(rd) = std::fs::read_dir(&nvm_vers) {
            let mut bins: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path().join("bin"))
                .filter(|p| p.is_dir())
                .collect();
            bins.sort();
            if let Some(latest) = bins.pop() {
                parts.push(latest.display().to_string());
            }
        }
        for rel in [".cargo/bin", ".local/bin"] {
            let p = h.join(rel);
            if p.is_dir() {
                parts.push(p.display().to_string());
            }
        }
    }
    let rocm = std::env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".into());
    let rocm_bin = Path::new(&rocm).join("bin");
    if rocm_bin.is_dir() {
        parts.push(rocm_bin.display().to_string());
    }
    for seg in existing.split(':') {
        if !seg.is_empty() && !parts.iter().any(|p| p == seg) {
            parts.push(seg.to_owned());
        }
    }
    parts.join(":")
}

fn offload_large_bash_output(cwd: &Path, raw: &str) -> (String, bool, Option<String>) {
    let line_count = raw.lines().count();
    if raw.len() <= BASH_MODEL_MAX_BYTES && line_count <= BASH_MODEL_MAX_LINES {
        return (raw.to_owned(), false, None);
    }

    ensure_pi_gitignore(cwd);
    let out_dir = cwd.join(".pi").join("scratch").join("tool-outputs");
    let mut saved_path: Option<String> = None;
    if std::fs::create_dir_all(&out_dir).is_ok() {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let fp = out_dir.join(format!("bash-{ts}-{}.log", std::process::id()));
        if std::fs::write(&fp, raw.as_bytes()).is_ok() {
            saved_path = Some(fp.display().to_string());
        }
    }

    let lines: Vec<&str> = raw.lines().collect();
    let head_lines = 120.min(lines.len());
    let tail_lines = 120.min(lines.len().saturating_sub(head_lines));
    let mut head = lines[..head_lines].join("\n");
    let (head_clipped, _) = truncate_chars(&head, 8_500);
    head = head_clipped;

    let tail_start = lines.len().saturating_sub(tail_lines);
    let mut tail = lines[tail_start..].join("\n");
    let (tail_clipped, _) = truncate_chars(&tail, 8_500);
    tail = tail_clipped;

    let omitted_lines = lines.len().saturating_sub(head_lines + tail_lines);
    let saved_note = saved_path
        .as_deref()
        .map(|p| format!(" Full output ({} bytes, {} lines) saved to {p}.", raw.len(), lines.len()))
        .unwrap_or_default();

    let mut summary = String::new();
    summary.push_str(&head);
    summary.push_str(&format!(
        "\n\n... [{omitted_lines} lines omitted to protect context window.{saved_note} Use `read` with offset/limit or `grep` on the saved file if needed.] ...\n\n"
    ));
    summary.push_str(&tail);
    (summary, true, saved_path)
}

#[cfg(unix)]
fn kill_process_tree_and_group(root_pid: u32) {
    if root_pid == 0 {
        return;
    }
    // Walk `/proc` to catch grandchildren that called `setsid()` / `{ detached: true }`
    // (such as ad-hoc `chromium` or `Xvfb` processes) in addition to the bash process group.
    let mut parent_to_children: std::collections::HashMap<u32, Vec<(u32, i32)>> =
        std::collections::HashMap::new();
    if let Ok(rd) = std::fs::read_dir("/proc") {
        for entry in rd.flatten() {
            let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() else {
                continue;
            };
            let stat_path = entry.path().join("stat");
            let Ok(stat_raw) = std::fs::read_to_string(&stat_path) else {
                continue;
            };
            if let Some(rparen) = stat_raw.rfind(')') {
                let tail = stat_raw[rparen + 1..].trim();
                let mut fields = tail.split_whitespace();
                let _state = fields.next();
                let ppid = fields.next().and_then(|s| s.parse::<u32>().ok());
                let pgrp = fields.next().and_then(|s| s.parse::<i32>().ok()).unwrap_or(0);
                if let Some(pp) = ppid {
                    parent_to_children.entry(pp).or_default().push((pid, pgrp));
                }
            }
        }
    }

    let mut queue = std::collections::VecDeque::new();
    let mut seen = std::collections::HashSet::new();
    let mut pgrps = std::collections::HashSet::new();
    queue.push_back(root_pid);
    seen.insert(root_pid);
    pgrps.insert(root_pid as i32);

    while let Some(cur) = queue.pop_front() {
        if let Some(children) = parent_to_children.get(&cur) {
            for &(cpid, cpgrp) in children {
                if cpgrp > 1 {
                    pgrps.insert(cpgrp);
                }
                if seen.insert(cpid) {
                    queue.push_back(cpid);
                }
            }
        }
    }

    unsafe {
        for pg in pgrps {
            let _ = libc::kill(-pg, libc::SIGKILL);
        }
        for pid in seen {
            let _ = libc::kill(pid as i32, libc::SIGKILL);
        }
    }
}

pub fn is_adhoc_raw_cdp_browser_launch(command: &str) -> bool {
    if std::env::var("AIRIG_ALLOW_RAW_BROWSER_BASH")
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    {
        return false;
    }
    let lc = command.to_ascii_lowercase();
    if lc.contains("probe_browser.mjs") || (lc.contains("airig") && lc.contains("browser-probe")) {
        return false;
    }
    let has_browser_bin = lc.contains("chromium") || lc.contains("google-chrome");
    let has_cdp_launch = lc.contains("--remote-debugging-port")
        || (lc.contains("--user-data-dir") && lc.contains("devtoolsactiveport"))
        || (lc.contains("page.navigate") && lc.contains("runtime.evaluate"));
    let has_xvfb_cdp_runner =
        lc.contains("xvfb :") && (lc.contains("cdp") || has_browser_bin);
    (has_browser_bin && has_cdp_launch) || has_xvfb_cdp_runner
}

fn diagnose_bash_failure_hint(
    command: &str,
    output: &str,
    exit_code: i32,
    timed_out: bool,
) -> Option<&'static str> {
    let lc_cmd = command.to_ascii_lowercase();
    let lc_out = output.to_ascii_lowercase();

    if lc_out.contains("devtoolsactiveport")
        || (lc_out.contains("econnrefused") && (lc_cmd.contains("chromium") || lc_cmd.contains("chrome") || lc_cmd.contains("devtools")))
        || lc_out.contains("no page target found on devtools port")
    {
        return Some(
            "[AI-RIG RECOVERY HINT: Snap-confined Chromium cannot write `--user-data-dir` in `/tmp` or when `HOME` points to `/tmp`, and reusing an existing profile without deleting `DevToolsActivePort` reads stale dead ports. Stop writing raw CDP bash scripts — call `web_browse` directly with `wait_ms` (e.g. 6000), `wait_for_selector`, or `evaluate`, or load `chrome-devtools` MCP tools via `tool_search`.]",
        );
    }
    if timed_out && (lc_cmd.contains("xvfb") || lc_cmd.contains("chromium") || lc_cmd.contains("chrome")) {
        return Some(
            "[AI-RIG RECOVERY HINT: Spawning `Xvfb` or `chromium` inside `bash` timed out (all orphaned descendant processes were terminated). Do not debug raw CDP sockets in `bash`; call `web_browse` (`wait_ms`, `wait_for_selector`, `evaluate`) or `tool_search` (`chrome-devtools` MCP) instead.]",
        );
    }
    if timed_out && command.contains('&') {
        return Some(
            "[AI-RIG RECOVERY HINT: Background `&` commands inside `bash` block until exit if they inherit stdout/stderr pipes, and all descendants are killed when the call finishes or times out.]",
        );
    }
    if exit_code == 2 && lc_out.contains("syntax error near unexpected token `&'") {
        return Some(
            "[AI-RIG RECOVERY HINT: Unquoted `&` in a URL was parsed as a shell background operator. Wrap URLs containing `?` or `&` in single quotes (`'https://example.com/?a=1&b=2'`) or use `web_fetch` (`urls: [...]`).]",
        );
    }
    None
}

pub async fn exec_bash(
    cwd: &Path,
    args: &Value,
) -> Result<(String, bool, Option<Value>), WorkspaceToolFailure> {
    let command = args
        .get("command")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| WorkspaceToolFailure::from("Missing required string parameter 'command'"))?;

    if is_adhoc_raw_cdp_browser_launch(command) {
        let redirect_hint = "[AI-RIG TOOL REDIRECT] Direct ad-hoc `Xvfb` / `chromium --remote-debugging-port` CDP scripts in `bash` are blocked by default because they duplicate AI-Rig's built-in stealth browser, trigger Snap `/tmp` confinement faults, or miss Web Component Shadow DOM.\nCall the built-in `web_browse` tool instead:\n- `web_browse` runs a real non-headless desktop Chromium session under Xvfb with anti-bot stealth (bypasses Cloudflare, DataDome, Turnstile), isolated Snap-safe profiles, SPA hydration wait, recursive Shadow-DOM text + interactive form-controls extraction, and live CDP JS `evaluate`.\n- Example: `{\"url\": \"https://example.com\", \"wait_ms\": 6000, \"wait_for_selector\": \"input\", \"evaluate\": \"document.title\"}`\n(Set `AIRIG_ALLOW_RAW_BROWSER_BASH=1` only when intentionally testing raw Chromium CLI flags.)";
        let structured = build_bash_structured(redirect_hint, false, None, 2, 0.0);
        return Err(WorkspaceToolFailure {
            message: redirect_hint.to_owned(),
            metadata: Some(json!({
                "exit_code": 2,
                "blocked_adhoc_browser_probe": true,
                "wall_time_seconds": 0.0,
                "truncated": false,
                "recovery_hint": redirect_hint,
                "structured_content": structured,
            })),
        });
    }

    let timeout_secs = if let Some(v) = args.get("timeout") {
        let secs = v
            .as_f64()
            .ok_or_else(|| WorkspaceToolFailure::from("'timeout' must be a positive number of seconds"))?;
        if !secs.is_finite() || secs <= 0.0 {
            return Err(WorkspaceToolFailure::from(
                "Invalid timeout: must be a positive number of seconds",
            ));
        }
        secs.min(MAX_BASH_TIMEOUT_SECS)
    } else if let Some(ms) = args.get("timeout_ms").and_then(Value::as_u64) {
        ((ms as f64) / 1000.0).clamp(0.5, MAX_BASH_TIMEOUT_SECS)
    } else {
        DEFAULT_BASH_TIMEOUT_SECS
    };

    let t0 = Instant::now();
    let rocm = std::env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".into());
    let ld_lib = match std::env::var("LD_LIBRARY_PATH") {
        Ok(cur) if !cur.is_empty() => format!("{rocm}/lib:{cur}"),
        _ => format!("{rocm}/lib"),
    };

    let mut cmd = Command::new("/bin/bash");
    cmd.arg("-c")
        .arg(command)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("PATH", build_shell_path())
        .env("ROCM_PATH", &rocm)
        .env("LD_LIBRARY_PATH", ld_lib);

    #[cfg(unix)]
    {
        cmd.process_group(0);
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| WorkspaceToolFailure::from(format!("Failed to spawn /bin/bash: {e}")))?;
    let child_pid = child.id().unwrap_or(0);

    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();

    let out_task = tokio::spawn(async move {
        let mut buf = Vec::new();
        if let Some(ref mut s) = stdout_pipe {
            let _ = s.read_to_end(&mut buf).await;
        }
        buf
    });
    let err_task = tokio::spawn(async move {
        let mut buf = Vec::new();
        if let Some(ref mut s) = stderr_pipe {
            let _ = s.read_to_end(&mut buf).await;
        }
        buf
    });

    let wait_res = tokio::time::timeout(Duration::from_secs_f64(timeout_secs), child.wait()).await;
    let wall_secs = t0.elapsed().as_secs_f64();

    match wait_res {
        Err(_) => {
            #[cfg(unix)]
            kill_process_tree_and_group(child_pid);
            let _ = child.kill().await;
            let stdout_b = tokio::time::timeout(Duration::from_millis(250), out_task)
                .await
                .ok()
                .and_then(Result::ok)
                .unwrap_or_default();
            let stderr_b = tokio::time::timeout(Duration::from_millis(250), err_task)
                .await
                .ok()
                .and_then(Result::ok)
                .unwrap_or_default();
            let partial = combine_stdout_stderr(&stdout_b, &stderr_b);
            let (model_out, truncated, saved_path) = offload_large_bash_output(cwd, &partial);
            let hint = diagnose_bash_failure_hint(command, &partial, 124, true);
            let mut msg = if model_out.is_empty() {
                format!("Command timed out after {timeout_secs:.1}s")
            } else {
                format!("{model_out}\n\nCommand timed out after {timeout_secs:.1}s")
            };
            if let Some(h) = hint {
                msg.push_str("\n\n");
                msg.push_str(h);
            }
            let structured = build_bash_structured(&partial, truncated, saved_path.as_deref(), 124, wall_secs);
            Err(WorkspaceToolFailure {
                message: msg,
                metadata: Some(json!({
                    "exit_code": 124,
                    "timed_out": true,
                    "wall_time_seconds": wall_secs,
                    "truncated": truncated,
                    "full_output_path": saved_path,
                    "recovery_hint": hint,
                    "structured_content": structured,
                })),
            })
        }
        Ok(Err(e)) => {
            #[cfg(unix)]
            kill_process_tree_and_group(child_pid);
            Err(WorkspaceToolFailure::from(format!("Failed waiting on bash process: {e}")))
        }
        Ok(Ok(status)) => {
            // Ensure no background grandchild keeps pipes hanging forever after main shell exit.
            let stdout_b = tokio::time::timeout(Duration::from_millis(250), out_task)
                .await
                .ok()
                .and_then(Result::ok)
                .unwrap_or_default();
            let stderr_b = tokio::time::timeout(Duration::from_millis(250), err_task)
                .await
                .ok()
                .and_then(Result::ok)
                .unwrap_or_default();
            #[cfg(unix)]
            if child_pid > 1 {
                unsafe {
                    let _ = libc::kill(-(child_pid as i32), libc::SIGKILL);
                }
            }
            let exit_code = status.code().unwrap_or(1);
            let combined = combine_stdout_stderr(&stdout_b, &stderr_b);
            let (model_out, truncated, saved_path) = offload_large_bash_output(cwd, &combined);
            // Also detect masked failures (e.g. `node probe.mjs 2>&1 | head -30` or `...; true`)
            let hint = diagnose_bash_failure_hint(command, &combined, exit_code, false);
            let structured = build_bash_structured(
                &combined,
                truncated,
                saved_path.as_deref(),
                exit_code,
                wall_secs,
            );
            let md = json!({
                "exit_code": exit_code,
                "wall_time_seconds": wall_secs,
                "truncated": truncated,
                "full_output_path": saved_path,
                "recovery_hint": hint,
                "structured_content": structured,
            });
            if exit_code != 0 {
                let mut err_msg = if model_out.is_empty() {
                    format!("Command exited with code {exit_code}")
                } else {
                    format!("{model_out}\n\nCommand exited with code {exit_code}")
                };
                if let Some(h) = hint {
                    err_msg.push_str("\n\n");
                    err_msg.push_str(h);
                }
                return Err(WorkspaceToolFailure {
                    message: err_msg,
                    metadata: Some(md),
                });
            }
            let mut display = if model_out.is_empty() {
                "(no output)".to_owned()
            } else {
                model_out
            };
            if let Some(h) = hint {
                display.push_str("\n\n");
                display.push_str(h);
            }
            Ok((display, truncated, Some(md)))
        }
    }
}

fn combine_stdout_stderr(stdout: &[u8], stderr: &[u8]) -> String {
    let mut combined = String::from_utf8_lossy(stdout).into_owned();
    if !stderr.is_empty() {
        if !combined.is_empty() && !combined.ends_with('\n') {
            combined.push('\n');
        }
        combined.push_str(&String::from_utf8_lossy(stderr));
    }
    combined
}

fn build_bash_structured(
    raw: &str,
    truncated: bool,
    saved_path: Option<&str>,
    exit_code: i32,
    wall_secs: f64,
) -> Value {
    let mut cut = raw.len().min(BASH_STRUCTURED_MAX_BYTES);
    while cut > 0 && !raw.is_char_boundary(cut) {
        cut -= 1;
    }
    let mut obj = json!({
        "output": &raw[..cut],
        "truncated": truncated || cut < raw.len(),
        "exit_code": exit_code,
        "wall_time_seconds": wall_secs,
    });
    if let Some(p) = saved_path
        && let Some(map) = obj.as_object_mut()
    {
        map.insert("full_output_path".into(), Value::String(p.to_owned()));
    }
    obj
}

pub async fn exec_grep(
    cwd: &Path,
    args: &Value,
) -> Result<(String, bool, Option<Value>), WorkspaceToolFailure> {
    let pattern = args
        .get("pattern")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| WorkspaceToolFailure::from("Missing required string parameter 'pattern'"))?;
    let search_target = match args.get("path").and_then(Value::as_str) {
        Some(p) if !p.trim().is_empty() => resolve_workspace_path(p, cwd)?,
        _ => cwd.to_path_buf(),
    };
    if !search_target.exists() {
        return Err(WorkspaceToolFailure::from(format!(
            "Search path '{}' does not exist.",
            search_target.display()
        )));
    }
    let glob = args
        .get("glob")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let ignore_case = args
        .get("ignoreCase")
        .or_else(|| args.get("ignore_case"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let literal = args
        .get("literal")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let context = args
        .get("context")
        .and_then(Value::as_u64)
        .unwrap_or(0)
        .min(10) as usize;
    let limit = args
        .get("limit")
        .and_then(Value::as_u64)
        .map(|n| (n as usize).clamp(1, 2_000))
        .unwrap_or(DEFAULT_GREP_LIMIT);

    let mut cmd = Command::new("rg");
    cmd.arg("--line-number")
        .arg("--color=never")
        .arg("--no-heading")
        .arg("--with-filename")
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if ignore_case {
        cmd.arg("-i");
    }
    if literal {
        cmd.arg("-F");
    }
    if context > 0 {
        cmd.arg("-C").arg(context.to_string());
    }
    if let Some(g) = glob {
        cmd.arg("--glob").arg(g);
    }
    cmd.arg("--").arg(pattern).arg(&search_target);

    let output = tokio::time::timeout(Duration::from_secs(20), cmd.output())
        .await
        .map_err(|_| WorkspaceToolFailure::from("grep timed out after 20s"))?
        .map_err(|e| WorkspaceToolFailure::from(format!("Failed to execute ripgrep ('rg'): {e}")))?;

    let code = output.status.code().unwrap_or(2);
    if code == 1 && output.stdout.is_empty() {
        return Ok((
            "No matches found.".into(),
            false,
            Some(json!({ "matches": 0 })),
        ));
    }
    if code >= 2 {
        let err = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        return Err(WorkspaceToolFailure::from(format!("grep error: {err}")));
    }

    let raw = String::from_utf8_lossy(&output.stdout);
    let cwd_prefix = format!("{}/", cwd.display());
    let mut lines_out = Vec::new();
    let mut lines_truncated = false;
    let mut total_lines = 0usize;

    for line in raw.lines() {
        total_lines += 1;
        if lines_out.len() >= limit {
            continue;
        }
        let rel = line.strip_prefix(&cwd_prefix).unwrap_or(line);
        let (clipped, was_clip) = truncate_chars(rel, MAX_GREP_LINE_CHARS);
        if was_clip {
            lines_truncated = true;
        }
        lines_out.push(clipped);
    }

    let truncated = total_lines > limit;
    let mut out = if lines_out.is_empty() {
        "No matches found.".to_owned()
    } else {
        lines_out.join("\n")
    };
    if truncated {
        out.push_str(&format!(
            "\n\n[Match limit reached: showing {limit} of {total_lines} lines. Narrow 'pattern', 'path', or 'glob'.]"
        ));
    }
    let md = json!({
        "matches": lines_out.len(),
        "total_lines": total_lines,
        "truncated": truncated,
        "lines_truncated": lines_truncated,
    });
    Ok((out, truncated, Some(md)))
}

pub async fn exec_find(
    cwd: &Path,
    args: &Value,
) -> Result<(String, bool, Option<Value>), WorkspaceToolFailure> {
    let pattern = args
        .get("pattern")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| WorkspaceToolFailure::from("Missing required string parameter 'pattern'"))?;
    let search_root = match args.get("path").and_then(Value::as_str) {
        Some(p) if !p.trim().is_empty() => resolve_workspace_path(p, cwd)?,
        _ => cwd.to_path_buf(),
    };
    if !search_root.exists() {
        return Err(WorkspaceToolFailure::from(format!(
            "Path '{}' does not exist.",
            search_root.display()
        )));
    }
    let limit = args
        .get("limit")
        .and_then(Value::as_u64)
        .map(|n| (n as usize).clamp(1, 5_000))
        .unwrap_or(DEFAULT_FIND_LIMIT);

    // Use `rg --files --glob <glob>` which respects .gitignore and supports standard globs across platforms.
    let rg_glob = if pattern.contains('/') || pattern.contains('*') || pattern.contains('?') {
        if pattern.contains('/') {
            pattern.to_owned()
        } else {
            format!("**/{pattern}")
        }
    } else {
        format!("**/*{pattern}*")
    };

    let mut cmd = Command::new("rg");
    cmd.arg("--files")
        .arg("--hidden")
        .arg("--glob")
        .arg("!.git")
        .arg("--glob")
        .arg(&rg_glob)
        .current_dir(&search_root)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let output = tokio::time::timeout(Duration::from_secs(15), cmd.output())
        .await
        .map_err(|_| WorkspaceToolFailure::from("find timed out after 15s"))?
        .map_err(|e| WorkspaceToolFailure::from(format!("Failed to execute file search: {e}")))?;

    let raw = String::from_utf8_lossy(&output.stdout);
    let mut entries: Vec<String> = raw
        .lines()
        .map(|l| l.trim().replace('\\', "/"))
        .filter(|l| !l.is_empty())
        .collect();
    entries.sort();

    let total = entries.len();
    let truncated = total > limit;
    entries.truncate(limit);

    let mut out = if entries.is_empty() {
        "No files found matching pattern.".into()
    } else {
        entries.join("\n")
    };
    if truncated {
        out.push_str(&format!(
            "\n\n[Showing {limit} of {total} matching files. Narrow 'pattern' or 'path'.]"
        ));
    }
    let md = json!({
        "count": entries.len(),
        "total": total,
        "truncated": truncated,
    });
    Ok((out, truncated, Some(md)))
}

pub async fn exec_ls(
    cwd: &Path,
    args: &Value,
) -> Result<(String, bool, Option<Value>), WorkspaceToolFailure> {
    let dir = match args.get("path").and_then(Value::as_str) {
        Some(p) if !p.trim().is_empty() => resolve_workspace_path(p, cwd)?,
        _ => cwd.to_path_buf(),
    };
    let meta = std::fs::metadata(&dir).map_err(|e| {
        WorkspaceToolFailure::from(format!("Cannot access '{}': {e}", dir.display()))
    })?;
    if !meta.is_dir() {
        return Err(WorkspaceToolFailure::from(format!(
            "'{}' is not a directory.",
            display_rel_or_abs(&dir, cwd)
        )));
    }
    let limit = args
        .get("limit")
        .and_then(Value::as_u64)
        .map(|n| (n as usize).clamp(1, 5_000))
        .unwrap_or(DEFAULT_LS_LIMIT);

    let rd = std::fs::read_dir(&dir).map_err(|e| {
        WorkspaceToolFailure::from(format!("Failed to read directory '{}': {e}", dir.display()))
    })?;
    let mut items = Vec::new();
    for entry in rd.flatten() {
        let mut name = entry.file_name().to_string_lossy().into_owned();
        if entry.file_type().is_ok_and(|ft| ft.is_dir()) {
            name.push('/');
        }
        items.push(name);
    }
    items.sort_by_key(|a| a.to_ascii_lowercase());

    let total = items.len();
    let truncated = total > limit;
    items.truncate(limit);

    let mut out = if items.is_empty() {
        "(empty directory)".into()
    } else {
        items.join("\n")
    };
    if truncated {
        out.push_str(&format!(
            "\n\n[Entry limit reached: showing {limit} of {total} entries.]"
        ));
    }
    let md = json!({
        "path": dir.display().to_string(),
        "count": items.len(),
        "total": total,
        "truncated": truncated,
    });
    Ok((out, truncated, Some(md)))
}

#[derive(Default)]
struct ParsedWorkingState {
    goal: String,
    confirmed: Vec<String>,
    dead_ends: Vec<String>,
    next_step: String,
}

pub fn read_working_state(cwd: &Path) -> Option<String> {
    let p = cwd.join(".pi").join("state.md");
    let raw = std::fs::read_to_string(p).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

fn parse_working_state(raw: &str) -> ParsedWorkingState {
    let mut out = ParsedWorkingState::default();
    let mut section = "";
    for line in raw.lines() {
        let trimmed = line.trim();
        let lc = trimmed.to_ascii_lowercase();
        if lc.starts_with("## goal") {
            section = "goal";
            continue;
        }
        if lc.starts_with("## confirmed") {
            section = "confirmed";
            continue;
        }
        if lc.starts_with("## ruled-out dead ends") || lc.starts_with("## dead ends") {
            section = "dead_ends";
            continue;
        }
        if lc.starts_with("## next step") {
            section = "next_step";
            continue;
        }
        if trimmed.is_empty() || section.is_empty() {
            continue;
        }
        let bullet = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
            .unwrap_or(trimmed)
            .trim();
        if bullet.is_empty() {
            continue;
        }
        match section {
            "goal" => {
                if !out.goal.is_empty() {
                    out.goal.push(' ');
                }
                out.goal.push_str(trimmed);
            }
            "next_step" => {
                if !out.next_step.is_empty() {
                    out.next_step.push(' ');
                }
                out.next_step.push_str(trimmed);
            }
            "confirmed" => {
                if !out.confirmed.iter().any(|c| c == bullet) {
                    out.confirmed.push(bullet.to_owned());
                }
            }
            "dead_ends" => {
                if !out.dead_ends.iter().any(|d| d == bullet) {
                    out.dead_ends.push(bullet.to_owned());
                }
            }
            _ => {}
        }
    }
    out
}

fn render_working_state(st: &ParsedWorkingState) -> String {
    let mut lines: Vec<String> = Vec::new();
    if !st.goal.is_empty() {
        lines.push("## Goal".into());
        lines.push(st.goal.clone());
        lines.push(String::new());
    }
    if !st.confirmed.is_empty() {
        lines.push("## Confirmed Facts".into());
        for c in &st.confirmed {
            lines.push(format!("- {c}"));
        }
        lines.push(String::new());
    }
    if !st.dead_ends.is_empty() {
        lines.push("## Ruled-Out Dead Ends".into());
        for d in &st.dead_ends {
            lines.push(format!("- {d}"));
        }
        lines.push(String::new());
    }
    if !st.next_step.is_empty() {
        lines.push("## Next Step".into());
        lines.push(st.next_step.clone());
        lines.push(String::new());
    }
    format!("{}\n", lines.join("\n").trim())
}

fn collapse_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub async fn exec_update_state(
    cwd: &Path,
    args: &Value,
) -> Result<(String, bool, Option<Value>), WorkspaceToolFailure> {
    ensure_pi_gitignore(cwd);
    let mut state = read_working_state(cwd)
        .map(|raw| parse_working_state(&raw))
        .unwrap_or_default();

    if let Some(goal) = args.get("goal").and_then(Value::as_str) {
        state.goal = collapse_ws(goal);
    }
    if let Some(arr) = args.get("confirmed").and_then(Value::as_array) {
        for item in arr.iter().filter_map(Value::as_str) {
            let clean = collapse_ws(item);
            if !clean.is_empty() && !state.confirmed.contains(&clean) {
                state.confirmed.push(clean);
            }
        }
    }
    if let Some(arr) = args.get("dead_ends").and_then(Value::as_array) {
        for item in arr.iter().filter_map(Value::as_str) {
            let clean = collapse_ws(item);
            if !clean.is_empty() && !state.dead_ends.contains(&clean) {
                state.dead_ends.push(clean);
            }
        }
    }
    if let Some(next) = args.get("next_step").and_then(Value::as_str) {
        state.next_step = collapse_ws(next);
    }

    let mut rendered = render_working_state(&state);
    while rendered.len() > MAX_WORKING_STATE_BYTES {
        if state.confirmed.len() > state.dead_ends.len() && state.confirmed.len() > 1 {
            state.confirmed.remove(0);
        } else if state.dead_ends.len() > 1 {
            state.dead_ends.remove(0);
        } else if !state.confirmed.is_empty() {
            state.confirmed.remove(0);
        } else if !state.dead_ends.is_empty() {
            state.dead_ends.remove(0);
        } else {
            break;
        }
        rendered = render_working_state(&state);
    }
    if rendered.len() > MAX_WORKING_STATE_BYTES {
        let mut end = MAX_WORKING_STATE_BYTES - 1;
        while end > 0 && !rendered.is_char_boundary(end) {
            end -= 1;
        }
        rendered = format!("{}\n", rendered[..end].trim_end());
    }

    let state_path = cwd.join(".pi").join("state.md");
    if let Some(parent) = state_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    std::fs::write(&state_path, rendered.as_bytes())
        .map_err(|e| WorkspaceToolFailure::from(format!("Failed to write .pi/state.md: {e}")))?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&state_path, std::fs::Permissions::from_mode(0o600));
    }

    let bytes = rendered.len();
    let msg = format!("Updated .pi/state.md ({bytes} bytes)\n\n{}", rendered.trim());
    let md = json!({
        "path": state_path.display().to_string(),
        "bytes": bytes,
    });
    Ok((msg, false, Some(md)))
}

fn truncate_chars(s: &str, max_chars: usize) -> (String, bool) {
    let mut end_byte = s.len();
    let mut truncated = false;
    for (idx, (byte_idx, _)) in s.char_indices().enumerate() {
        if idx == max_chars {
            end_byte = byte_idx;
            truncated = true;
            break;
        }
    }
    let mut out = s[..end_byte].to_owned();
    if truncated {
        out.push_str("...[truncated]");
    }
    (out, truncated)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_temp_workspace(tag: &str) -> PathBuf {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "airig_ws_tools_{}_{}_{}",
            std::process::id(),
            ts,
            tag
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[tokio::test]
    async fn read_write_edit_grep_find_ls_and_state_roundtrip() {
        let ws = make_temp_workspace("roundtrip");
        let locks = FileMutationLocks::new();

        // 1. write
        let (w_out, _, _) = exec_write(
            &locks,
            &ws,
            &json!({
                "path": "src/demo.rs",
                "content": "fn alpha() -> i32 {\n    1\n}\n\nfn beta() -> i32 {\n    2\n}\n"
            }),
        )
        .await
        .expect("write");
        assert!(w_out.contains("src/demo.rs"));

        // 2. read with offset & limit
        let (r_out, _, _) = exec_read(&ws, &json!({ "path": "@src/demo.rs", "offset": 5, "limit": 3 }))
            .await
            .expect("read");
        assert!(r_out.contains("fn beta()"));
        assert!(!r_out.contains("fn alpha()"));

        // 3. multi-hunk edit + 0-line no-op rejection + overlap rejection
        let noop_err = exec_edit(
            &locks,
            &ws,
            &json!({
                "path": "src/demo.rs",
                "edits": [{ "oldText": "fn alpha()", "newText": "fn alpha()" }]
            }),
        )
        .await
        .err()
        .expect("noop must fail");
        assert!(noop_err.message.contains("no-op"));

        let overlap_err = exec_edit(
            &locks,
            &ws,
            &json!({
                "path": "src/demo.rs",
                "edits": [
                    { "oldText": "fn alpha() -> i32 {\n    1", "newText": "fn alpha() -> i32 {\n    10" },
                    { "oldText": "    1\n}", "newText": "    11\n}" }
                ]
            }),
        )
        .await
        .err()
        .expect("overlap must fail");
        assert!(overlap_err.message.contains("overlapping"));

        let (e_out, _, e_meta) = exec_edit(
            &locks,
            &ws,
            &json!({
                "path": "src/demo.rs",
                "edits": [
                    { "oldText": "fn alpha() -> i32 {\n    1\n}", "newText": "fn alpha() -> i32 {\n    10\n}" },
                    { "oldText": "fn beta() -> i32 {\n    2\n}", "newText": "fn beta() -> i32 {\n    20\n}" }
                ]
            }),
        )
        .await
        .expect("disjoint edit");
        assert!(e_out.contains("2 edit(s)"));
        assert_eq!(e_meta.unwrap()["first_changed_line"], 2);

        // 4. ls, find, grep
        let (ls_out, _, _) = exec_ls(&ws, &json!({})).await.expect("ls");
        assert!(ls_out.contains("src/"));

        let (find_out, _, _) = exec_find(&ws, &json!({ "pattern": "*.rs" }))
            .await
            .expect("find");
        assert!(find_out.contains("src/demo.rs"));

        let (grep_out, _, _) = exec_grep(&ws, &json!({ "pattern": "20", "path": "src" }))
            .await
            .expect("grep");
        assert!(grep_out.contains("demo.rs:6:    20"));

        // 5. bash success, exit code failure, and >20KB offload
        let (b_out, _, b_md) = exec_bash(&ws, &json!({ "command": "printf 'ok_from_bash'" }))
            .await
            .expect("bash ok");
        assert_eq!(b_out, "ok_from_bash");
        assert_eq!(b_md.unwrap()["structured_content"]["exit_code"], 0);

        let b_fail = exec_bash(&ws, &json!({ "command": "echo 'boom' >&2; exit 7" }))
            .await
            .err()
            .expect("bash non-zero");
        assert!(b_fail.message.contains("boom"));
        assert!(b_fail.message.contains("code 7"));
        assert_eq!(b_fail.metadata.unwrap()["structured_content"]["exit_code"], 7);

        let (big_out, big_trunc, big_md) = exec_bash(
            &ws,
            &json!({ "command": "seq 1 900" }),
        )
        .await
        .expect("bash offload");
        assert!(big_trunc);
        assert!(big_out.contains("lines omitted"));
        assert!(big_md.unwrap()["full_output_path"].as_str().is_some());

        // 6. update_state
        let (st_out, _, _) = exec_update_state(
            &ws,
            &json!({
                "goal": "Unify Web UI and Pi tools",
                "confirmed": ["crates/airig-router/src/workspace_tools.rs"],
                "dead_ends": ["Duplicate divergent TS-only web tools"],
                "next_step": "Wire MCP client"
            }),
        )
        .await
        .expect("update_state");
        assert!(st_out.contains("## Goal"));
        assert!(read_working_state(&ws).unwrap().contains("Wire MCP client"));

        // 7. Masked CDP/DevToolsActivePort failure recovery hint (even with `| head` exit 0)
        let (masked_out, _, masked_md) = exec_bash(
            &ws,
            &json!({
                "command": "printf 'probe_browser failed: No page target found on DevTools port\\n' | head -5"
            }),
        )
        .await
        .expect("masked exit 0");
        assert!(masked_out.contains("[AI-RIG RECOVERY HINT:"));
        assert!(masked_out.contains("web_browse"));
        assert!(masked_md.unwrap()["recovery_hint"].is_string());

        // 8. Timeout kills detached (`setsid`) grandchild processes cleanly + emits hint
        let pid_file = ws.join("detached.pid");
        let timeout_cmd = format!(
            "setsid sleep 30 >/dev/null 2>&1 </dev/null & echo $! > '{}' ; exec sleep 10",
            pid_file.display()
        );
        let to_err = exec_bash(&ws, &json!({ "command": timeout_cmd, "timeout": 0.6 }))
            .await
            .err()
            .expect("must timeout");
        assert!(to_err.message.contains("timed out"));
        assert!(to_err.message.contains("[AI-RIG RECOVERY HINT:"));
        if let Ok(raw_pid) = std::fs::read_to_string(&pid_file)
            && let Ok(dpid) = raw_pid.trim().parse::<i32>()
        {
            // Give kernel up to 100ms to reap SIGKILLed detached child
            for _ in 0..10 {
                let alive = std::path::Path::new(&format!("/proc/{dpid}")).exists();
                if !alive {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(15)).await;
            }
            let status_txt = std::fs::read_to_string(format!("/proc/{dpid}/status")).unwrap_or_default();
            let is_alive_non_zombie = !status_txt.is_empty() && !status_txt.contains("State:\tZ");
            assert!(
                !is_alive_non_zombie,
                "detached setsid child {dpid} should be killed on timeout"
            );
        }

        // 9. Ad-hoc Xvfb / Chromium `--remote-debugging-port` CDP bash probes are intercepted immediately
        //    and redirected to `web_browse`, while normal `ps | grep` or `probe_browser.mjs` commands pass.
        let cdp_err = exec_bash(
            &ws,
            &json!({
                "command": "Xvfb :95 -screen 0 1920x1080x24 & /usr/bin/chromium-browser --remote-debugging-port=0 --user-data-dir=/tmp/p about:blank"
            }),
        )
        .await
        .err()
        .expect("ad-hoc cdp bash launch must redirect to web_browse");
        assert!(cdp_err.message.contains("[AI-RIG TOOL REDIRECT]"));
        assert!(cdp_err.message.contains("web_browse"));
        assert_eq!(
            cdp_err.metadata.unwrap()["blocked_adhoc_browser_probe"],
            Value::Bool(true)
        );
        assert!(
            !is_adhoc_raw_cdp_browser_launch("ps -ef | grep -iE 'chromium|Xvfb'"),
            "diagnostic ps/grep must never be mistaken for a raw CDP launch"
        );
        assert!(
            !is_adhoc_raw_cdp_browser_launch("node .agents/skills/web-browser-bot-bypass/scripts/probe_browser.mjs https://example.com"),
            "sanctioned skill probe_browser.mjs must be allowed"
        );
        assert!(
            !is_adhoc_raw_cdp_browser_launch("./target/release/airig browser-probe https://example.com"),
            "native airig browser-probe must be allowed"
        );

        let _ = std::fs::remove_dir_all(&ws);
    }
}
