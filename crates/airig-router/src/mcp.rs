use crate::tools::{ToolDescriptor, ToolKind};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

pub const MAX_MCP_TOOL_NAME_LEN: usize = 64;
pub const DEFAULT_MCP_TIMEOUT_MS: u64 = 30_000;
pub const MCP_DISCOVER_TIMEOUT_MS: u64 = 12_000;
pub const MCP_OUTPUT_MAX_BYTES: usize = 20 * 1024;
pub const DEFAULT_TOOL_SEARCH_LIMIT: usize = 8;

pub const LIST_MCP_RESOURCES_TOOL: &str = "list_mcp_resources";
pub const LIST_MCP_RESOURCE_TEMPLATES_TOOL: &str = "list_mcp_resource_templates";
pub const READ_MCP_RESOURCE_TOOL: &str = "read_mcp_resource";
pub const TOOL_SEARCH_TOOL_NAME: &str = "tool_search";
pub const CODEMODE_TOOL_NAME: &str = "codemode";

pub const MCP_BUILTIN_ORCHESTRATION_TOOLS: &[&str] = &[
    TOOL_SEARCH_TOOL_NAME,
    CODEMODE_TOOL_NAME,
    LIST_MCP_RESOURCES_TOOL,
    LIST_MCP_RESOURCE_TEMPLATES_TOOL,
    READ_MCP_RESOURCE_TOOL,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum McpExposure {
    Codemode,
    Deferred,
    Direct,
    Hidden,
}

impl McpExposure {
    pub fn parse_opt(raw: Option<&str>) -> Self {
        match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("direct") => Self::Direct,
            Some("deferred") => Self::Deferred,
            Some("hidden") => Self::Hidden,
            Some("codemode" | "codemode-deferred") | None => Self::Codemode,
            _ => Self::Codemode,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Codemode => "codemode",
            Self::Deferred => "deferred",
            Self::Direct => "direct",
            Self::Hidden => "hidden",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpServerConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r#type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub env: HashMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub headers: HashMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposure: Option<String>,
    #[serde(
        default,
        rename = "toolExposure",
        skip_serializing_if = "HashMap::is_empty"
    )]
    pub tool_exposure: HashMap<String, String>,
}

fn default_true() -> bool {
    true
}

impl McpServerConfig {
    pub fn is_http(&self) -> bool {
        self.url
            .as_deref()
            .is_some_and(|u| !u.trim().is_empty())
    }

    pub fn is_stdio(&self) -> bool {
        !self.is_http()
            && self
                .command
                .as_deref()
                .is_some_and(|c| !c.trim().is_empty())
    }

    pub fn effective_exposure(&self) -> McpExposure {
        McpExposure::parse_opt(self.exposure.as_deref())
    }

    pub fn tool_exposure_for(&self, raw_tool_name: &str, full_mcp_name: &str) -> McpExposure {
        if let Some(exp) = self
            .tool_exposure
            .get(raw_tool_name)
            .or_else(|| self.tool_exposure.get(full_mcp_name))
        {
            return McpExposure::parse_opt(Some(exp));
        }
        for (pat, exp) in &self.tool_exposure {
            if pat.contains('*')
                && (wildcard_match(pat, raw_tool_name) || wildcard_match(pat, full_mcp_name))
            {
                return McpExposure::parse_opt(Some(exp));
            }
        }
        self.effective_exposure()
    }

    pub fn timeout_ms(&self) -> u64 {
        self.timeout
            .map(|t| if t < 1_000 { t * 1_000 } else { t })
            .unwrap_or(DEFAULT_MCP_TIMEOUT_MS)
            .clamp(1_000, 180_000)
    }

    pub fn fingerprint(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }
}

fn wildcard_match(pattern: &str, candidate: &str) -> bool {
    let parts: Vec<&str> = pattern.split('*').collect();
    if parts.len() == 1 {
        return pattern == candidate;
    }
    let mut rem = candidate;
    for (idx, part) in parts.iter().enumerate() {
        if part.is_empty() {
            continue;
        }
        if idx == 0 {
            let Some(after) = rem.strip_prefix(part) else {
                return false;
            };
            rem = after;
        } else if idx + 1 == parts.len() && !pattern.ends_with('*') {
            return rem.ends_with(part);
        } else if let Some(pos) = rem.find(part) {
            rem = &rem[pos + part.len()..];
        } else {
            return false;
        }
    }
    true
}

#[derive(Debug, Clone, Serialize)]
pub struct McpServerEntry {
    pub name: String,
    pub namespace: String,
    pub scope: String,
    pub source: String,
    pub config: McpServerConfig,
}

#[derive(Debug, Clone, Serialize)]
pub struct DiscoveredMcpTool {
    pub server: String,
    pub namespace: String,
    pub raw_name: String,
    pub full_name: String,
    pub description: String,
    pub input_schema: Value,
    pub exposure: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct McpServerStatus {
    pub name: String,
    pub namespace: String,
    pub scope: String,
    pub source: String,
    pub enabled: bool,
    pub transport: String,
    pub exposure: String,
    pub state: String,
    pub tool_count: usize,
    pub has_resources: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub config: McpServerConfig,
}

/// Exact parity with `@earendil-works/pi-mcp` `createMcpToolName`.
pub fn create_mcp_tool_name(server: &str, tool: &str) -> String {
    let raw = format!("mcp__{server}__{tool}");
    let sanitized: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if sanitized.len() <= MAX_MCP_TOOL_NAME_LEN {
        return sanitized;
    }
    let mut hasher = Sha256::new();
    hasher.update(server.as_bytes());
    hasher.update([0u8]);
    hasher.update(tool.as_bytes());
    let digest = hasher.finalize();
    let hash8 = format!(
        "{:02x}{:02x}{:02x}{:02x}",
        digest[0], digest[1], digest[2], digest[3]
    );
    let prefix_len = MAX_MCP_TOOL_NAME_LEN - hash8.len() - 1;
    format!("{}_{}", &sanitized[..prefix_len], hash8)
}

pub fn mcp_namespace(server: &str) -> String {
    format!("mcp__{}", server.replace('-', "_"))
}

pub fn is_mcp_tool_name(name: &str) -> bool {
    name.starts_with("mcp__")
        || matches!(
            name,
            LIST_MCP_RESOURCES_TOOL | LIST_MCP_RESOURCE_TEMPLATES_TOOL | READ_MCP_RESOURCE_TOOL
        )
}

fn expand_env_vars(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(idx) = rest.find("${") {
        out.push_str(&rest[..idx]);
        let after = &rest[idx + 2..];
        if let Some(end) = after.find('}') {
            let var_name = after[..end].trim();
            if !var_name.is_empty()
                && let Ok(val) = std::env::var(var_name)
            {
                out.push_str(&val);
            }
            rest = &after[end + 1..];
        } else {
            out.push_str("${");
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

pub fn pi_global_mcp_config_path() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("AIRIG_MCP_CONFIG")
        && !explicit.trim().is_empty()
    {
        return Some(PathBuf::from(explicit.trim()));
    }
    std::env::var("HOME")
        .ok()
        .filter(|h| !h.trim().is_empty())
        .map(|h| PathBuf::from(h).join(".pi").join("agent").join("mcp.json"))
}

pub fn airig_secondary_mcp_config_path() -> Option<PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME")
        && !xdg.trim().is_empty()
    {
        return Some(PathBuf::from(xdg.trim()).join("ai-rig").join("mcp.json"));
    }
    std::env::var("HOME")
        .ok()
        .filter(|h| !h.trim().is_empty())
        .map(|h| PathBuf::from(h).join(".config").join("ai-rig").join("mcp.json"))
}

pub fn load_mcp_servers_for_cwd(
    cwd: Option<&Path>,
    custom_global_override: Option<&Path>,
) -> Vec<McpServerEntry> {
    let mut merged: BTreeMap<String, McpServerEntry> = BTreeMap::new();

    let mut files: Vec<(PathBuf, &'static str)> = Vec::new();
    if let Some(explicit) = custom_global_override {
        files.push((explicit.to_path_buf(), "global"));
    } else {
        if let Some(pi_mcp) = pi_global_mcp_config_path() {
            files.push((pi_mcp, "global"));
        }
        if let Some(airig_mcp) = airig_secondary_mcp_config_path() {
            files.push((airig_mcp, "global"));
        }
    }
    if let Some(dir) = cwd {
        files.push((dir.join(".pi").join("mcp.json"), "project"));
        files.push((dir.join(".mcp.json"), "project"));
    }

    for (path, scope) in files {
        let Ok(raw) = std::fs::read_to_string(&path) else {
            continue;
        };
        let Ok(doc) = serde_json::from_str::<Value>(&raw) else {
            continue;
        };
        let Some(servers_obj) = doc.get("mcpServers").and_then(Value::as_object) else {
            continue;
        };
        for (name, val) in servers_obj {
            if name.trim().is_empty() || !val.is_object() {
                continue;
            }
            let has_transport = val.get("command").is_some() || val.get("url").is_some();
            if scope == "project" && !has_transport {
                // Project override entry (`enabled`, `exposure`, `toolExposure`) on existing global server
                if let Some(existing) = merged.get_mut(name) {
                    if let Some(en) = val.get("enabled").and_then(Value::as_bool) {
                        existing.config.enabled = en;
                    }
                    if let Some(exp) = val.get("exposure").and_then(Value::as_str) {
                        existing.config.exposure = Some(exp.to_owned());
                    }
                    if let Some(te) = val.get("toolExposure").and_then(Value::as_object) {
                        for (tk, tv) in te {
                            if let Some(tvs) = tv.as_str() {
                                existing.config.tool_exposure.insert(tk.clone(), tvs.to_owned());
                            }
                        }
                    }
                }
                continue;
            }

            if let Ok(cfg) = serde_json::from_value::<McpServerConfig>(val.clone())
                && (cfg.is_stdio() || cfg.is_http())
            {
                merged.insert(
                    name.clone(),
                    McpServerEntry {
                        name: name.clone(),
                        namespace: mcp_namespace(name),
                        scope: scope.to_owned(),
                        source: path.display().to_string(),
                        config: cfg,
                    },
                );
            }
        }
    }

    merged.into_values().collect()
}

pub fn upsert_mcp_server_in_file(
    target_file: &Path,
    name: &str,
    config: &McpServerConfig,
) -> Result<(), String> {
    let trimmed = name.trim();
    if trimmed.is_empty()
        || trimmed.len() > 48
        || !trimmed
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return Err("MCP server name must be 1-48 chars using [a-zA-Z0-9_-]".into());
    }
    if !config.is_stdio() && !config.is_http() {
        return Err("MCP server requires either a non-empty 'command' (stdio) or 'url' (http)".into());
    }
    if let Some(parent) = target_file.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
    }
    let mut doc: Value = std::fs::read_to_string(target_file)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .filter(Value::is_object)
        .unwrap_or_else(|| json!({ "mcpServers": {} }));
    if !doc.get("mcpServers").is_some_and(Value::is_object) {
        doc["mcpServers"] = json!({});
    }
    let val = serde_json::to_value(config).map_err(|e| format!("serialize MCP config: {e}"))?;
    doc["mcpServers"][trimmed] = val;
    let pretty = serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())?;
    std::fs::write(target_file, format!("{pretty}\n"))
        .map_err(|e| format!("write {}: {e}", target_file.display()))?;
    Ok(())
}

pub fn remove_mcp_server_from_file(target_file: &Path, name: &str) -> Result<bool, String> {
    let Ok(raw) = std::fs::read_to_string(target_file) else {
        return Ok(false);
    };
    let Ok(mut doc) = serde_json::from_str::<Value>(&raw) else {
        return Ok(false);
    };
    let Some(servers) = doc.get_mut("mcpServers").and_then(Value::as_object_mut) else {
        return Ok(false);
    };
    if servers.remove(name).is_none() {
        return Ok(false);
    }
    let pretty = serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())?;
    std::fs::write(target_file, format!("{pretty}\n"))
        .map_err(|e| format!("write {}: {e}", target_file.display()))?;
    Ok(true)
}

struct StdioMcpProcess {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    use_content_length: bool,
    next_id: u64,
}

impl StdioMcpProcess {
    async fn spawn_and_init(
        server_name: &str,
        cfg: &McpServerConfig,
        fallback_cwd: &Path,
    ) -> Result<(Self, Option<String>, bool), String> {
        let program = expand_env_vars(cfg.command.as_deref().unwrap_or("").trim());
        if program.is_empty() {
            return Err(format!("MCP server '{server_name}' has empty command"));
        }
        let args: Vec<String> = cfg.args.iter().map(|a| expand_env_vars(a)).collect();
        let mut cmd = Command::new(&program);
        cmd.args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);

        if let Some(ref custom_cwd) = cfg.cwd
            && !custom_cwd.trim().is_empty()
        {
            cmd.current_dir(expand_env_vars(custom_cwd.trim()));
        } else if fallback_cwd.is_dir() {
            cmd.current_dir(fallback_cwd);
        }

        for (k, v) in &cfg.env {
            cmd.env(k, expand_env_vars(v));
        }

        #[cfg(unix)]
        {
            cmd.process_group(0);
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("spawn MCP server '{server_name}' ('{program}'): {e}"))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| format!("MCP server '{server_name}' missing stdin"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| format!("MCP server '{server_name}' missing stdout"))?;

        let mut proc = Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
            use_content_length: false,
            next_id: 1,
        };

        let init_res = proc
            .request(
                "initialize",
                json!({
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {
                        "name": "ai-rig",
                        "version": "0.1.0"
                    }
                }),
                Duration::from_millis(cfg.timeout_ms().min(20_000)),
            )
            .await?;

        proc.notify("notifications/initialized", json!({})).await?;

        let instructions = init_res
            .get("instructions")
            .and_then(Value::as_str)
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        let has_resources = init_res
            .pointer("/capabilities/resources")
            .is_some_and(|v| !v.is_null());

        Ok((proc, instructions, has_resources))
    }

    fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    async fn write_message(&mut self, msg: &Value) -> Result<(), String> {
        let serialized = serde_json::to_string(msg).map_err(|e| e.to_string())?;
        if self.use_content_length {
            let frame = format!("Content-Length: {}\r\n\r\n{}", serialized.len(), serialized);
            self.stdin
                .write_all(frame.as_bytes())
                .await
                .map_err(|e| format!("MCP stdin write failed: {e}"))?;
        } else {
            self.stdin
                .write_all(serialized.as_bytes())
                .await
                .map_err(|e| format!("MCP stdin write failed: {e}"))?;
            self.stdin
                .write_all(b"\n")
                .await
                .map_err(|e| format!("MCP stdin newline write failed: {e}"))?;
        }
        self.stdin
            .flush()
            .await
            .map_err(|e| format!("MCP stdin flush failed: {e}"))
    }

    async fn notify(&mut self, method: &str, params: Value) -> Result<(), String> {
        let msg = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        });
        self.write_message(&msg).await
    }

    async fn read_one_frame(&mut self) -> Result<Value, String> {
        let mut line = String::new();
        loop {
            line.clear();
            let n = self
                .stdout
                .read_line(&mut line)
                .await
                .map_err(|e| format!("MCP stdout read error: {e}"))?;
            if n == 0 {
                return Err("MCP server closed stdout".into());
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(rest) = trimmed
                .strip_prefix("Content-Length:")
                .or_else(|| trimmed.strip_prefix("content-length:"))
            {
                self.use_content_length = true;
                let len: usize = rest
                    .trim()
                    .parse()
                    .map_err(|e| format!("invalid MCP Content-Length: {e}"))?;
                let mut hdr_line = String::new();
                loop {
                    hdr_line.clear();
                    let hn = self
                        .stdout
                        .read_line(&mut hdr_line)
                        .await
                        .map_err(|e| format!("MCP header read error: {e}"))?;
                    if hn == 0 || hdr_line.trim().is_empty() {
                        break;
                    }
                }
                let mut body = vec![0u8; len];
                self.stdout
                    .read_exact(&mut body)
                    .await
                    .map_err(|e| format!("MCP body read error: {e}"))?;
                return serde_json::from_slice(&body)
                    .map_err(|e| format!("invalid MCP JSON frame: {e}"));
            }
            if trimmed.starts_with('{') {
                return serde_json::from_str(trimmed)
                    .map_err(|e| format!("invalid MCP JSON line: {e}"));
            }
        }
    }

    async fn request(
        &mut self,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value, String> {
        let req_id = self.next_id;
        self.next_id += 1;
        let msg = json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params,
        });
        self.write_message(&msg).await?;

        let fut = async {
            loop {
                let frame = self.read_one_frame().await?;
                let Some(id_val) = frame.get("id") else {
                    // Server notification or request; respond with empty result if server sent a method+id, else ignore.
                    continue;
                };
                let matches_id = id_val.as_u64() == Some(req_id)
                    || id_val.as_str().and_then(|s| s.parse::<u64>().ok()) == Some(req_id);
                if !matches_id {
                    continue;
                }
                if let Some(err) = frame.get("error") {
                    let msg = err
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("MCP JSON-RPC error");
                    return Err(format!("{method}: {msg}"));
                }
                return Ok(frame.get("result").cloned().unwrap_or(Value::Null));
            }
        };

        tokio::time::timeout(timeout, fut)
            .await
            .map_err(|_| format!("MCP request '{method}' timed out after {}ms", timeout.as_millis()))?
    }
}

struct CachedServerSession {
    fingerprint: String,
    stdio: Option<StdioMcpProcess>,
    http_session_id: Option<String>,
    http_initialized: bool,
    tools: Vec<DiscoveredMcpTool>,
    tools_loaded: bool,
    has_resources: bool,
    instructions: Option<String>,
    last_error: Option<String>,
    last_used: Instant,
}

pub struct McpManager {
    custom_global_config: Option<PathBuf>,
    http_client: reqwest::Client,
    http_req_seq: AtomicU64,
    sessions: Mutex<HashMap<String, Arc<tokio::sync::Mutex<CachedServerSession>>>>,
}

impl McpManager {
    pub fn new(custom_global_config: Option<PathBuf>, http_client: reqwest::Client) -> Self {
        Self {
            custom_global_config,
            http_client,
            http_req_seq: AtomicU64::new(1),
            sessions: Mutex::new(HashMap::new()),
        }
    }

    pub fn global_config_write_path(&self) -> Result<PathBuf, String> {
        if let Some(ref p) = self.custom_global_config {
            return Ok(p.clone());
        }
        pi_global_mcp_config_path()
            .ok_or_else(|| "Cannot determine ~/.pi/agent/mcp.json path (HOME unset)".into())
    }

    pub fn list_configured_servers(&self, cwd: Option<&Path>) -> Vec<McpServerEntry> {
        load_mcp_servers_for_cwd(cwd, self.custom_global_config.as_deref())
    }

    fn session_lock_for(&self, entry: &McpServerEntry) -> Arc<tokio::sync::Mutex<CachedServerSession>> {
        let fp = entry.config.fingerprint();
        let mut map = self.sessions.lock().unwrap();
        if let Some(existing) = map.get(&entry.name) {
            return Arc::clone(existing);
        }
        let arc = Arc::new(tokio::sync::Mutex::new(CachedServerSession {
            fingerprint: fp,
            stdio: None,
            http_session_id: None,
            http_initialized: false,
            tools: Vec::new(),
            tools_loaded: false,
            has_resources: false,
            instructions: None,
            last_error: None,
            last_used: Instant::now(),
        }));
        map.insert(entry.name.clone(), Arc::clone(&arc));
        arc
    }

    pub async fn invalidate_server(&self, name: &str) {
        let removed = self.sessions.lock().unwrap().remove(name);
        if let Some(arc) = removed {
            let mut guard = arc.lock().await;
            if let Some(mut proc) = guard.stdio.take() {
                let _ = proc.child.kill().await;
            }
        }
    }

    pub async fn status_snapshot(
        &self,
        cwd: Option<&Path>,
        discover_live: bool,
    ) -> Vec<McpServerStatus> {
        let entries = self.list_configured_servers(cwd);
        let fallback_cwd = cwd
            .map(Path::to_path_buf)
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));

        let mut out = Vec::with_capacity(entries.len());
        for entry in entries {
            let transport = if entry.config.is_http() {
                "http"
            } else {
                "stdio"
            };
            if !entry.config.enabled {
                out.push(McpServerStatus {
                    name: entry.name.clone(),
                    namespace: entry.namespace.clone(),
                    scope: entry.scope.clone(),
                    source: entry.source.clone(),
                    enabled: false,
                    transport: transport.into(),
                    exposure: entry.config.effective_exposure().as_str().into(),
                    state: "disabled".into(),
                    tool_count: 0,
                    has_resources: false,
                    instructions: None,
                    error: None,
                    config: redact_mcp_config(&entry.config),
                });
                continue;
            }

            if discover_live {
                let _ = self
                    .ensure_server_discovered(&entry, &fallback_cwd, Duration::from_millis(MCP_DISCOVER_TIMEOUT_MS))
                    .await;
            }

            let arc = self.session_lock_for(&entry);
            let guard = arc.lock().await;
            let state = if let Some(ref err) = guard.last_error {
                let _ = err;
                "failed"
            } else if guard.tools_loaded {
                "connected"
            } else {
                "idle"
            };
            out.push(McpServerStatus {
                name: entry.name.clone(),
                namespace: entry.namespace.clone(),
                scope: entry.scope.clone(),
                source: entry.source.clone(),
                enabled: true,
                transport: transport.into(),
                exposure: entry.config.effective_exposure().as_str().into(),
                state: state.into(),
                tool_count: guard.tools.len(),
                has_resources: guard.has_resources,
                instructions: guard.instructions.clone(),
                error: guard.last_error.clone(),
                config: redact_mcp_config(&entry.config),
            });
        }
        out
    }

    /// Returns already-cached tools plus discovers tools from any enabled `direct` servers immediately.
    pub async fn cached_or_direct_tools(&self, cwd: Option<&Path>) -> Vec<DiscoveredMcpTool> {
        let entries = self.list_configured_servers(cwd);
        let fallback_cwd = cwd
            .map(Path::to_path_buf)
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
        let mut all = Vec::new();
        for entry in entries {
            if !entry.config.enabled {
                continue;
            }
            let needs_eager = entry.config.effective_exposure() == McpExposure::Direct
                || entry
                    .config
                    .tool_exposure
                    .values()
                    .any(|v| McpExposure::parse_opt(Some(v)) == McpExposure::Direct);
            if needs_eager {
                let _ = self
                    .ensure_server_discovered(&entry, &fallback_cwd, Duration::from_millis(MCP_DISCOVER_TIMEOUT_MS))
                    .await;
            }
            let arc = self.session_lock_for(&entry);
            let guard = arc.lock().await;
            for t in &guard.tools {
                if t.exposure != "hidden" {
                    all.push(t.clone());
                }
            }
        }
        all
    }

    /// Connects and discovers tools across ALL enabled MCP servers (used by `tool_search`, `codemode`, and `/v1/mcp?discover=1`).
    pub async fn discover_all_tools(&self, cwd: Option<&Path>) -> Vec<DiscoveredMcpTool> {
        let entries: Vec<McpServerEntry> = self
            .list_configured_servers(cwd)
            .into_iter()
            .filter(|e| e.config.enabled)
            .collect();
        let fallback_cwd = cwd
            .map(Path::to_path_buf)
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));

        let mut handles = Vec::with_capacity(entries.len());
        for entry in entries {
            let arc = self.session_lock_for(&entry);
            let http_client = self.http_client.clone();
            let wd = fallback_cwd.clone();
            let req_id_base = self.http_req_seq.fetch_add(10, Ordering::Relaxed);
            handles.push(tokio::spawn(async move {
                let mut sess = arc.lock().await;
                let _ = discover_into_session(
                    &mut sess,
                    &entry,
                    &wd,
                    &http_client,
                    req_id_base,
                    Duration::from_millis(MCP_DISCOVER_TIMEOUT_MS),
                )
                .await;
                sess.tools
                    .iter()
                    .filter(|t| t.exposure != "hidden")
                    .cloned()
                    .collect::<Vec<_>>()
            }));
        }

        let mut all = Vec::new();
        for h in handles {
            if let Ok(mut vec_t) = h.await {
                all.append(&mut vec_t);
            }
        }
        all.sort_by(|a, b| a.full_name.cmp(&b.full_name));
        all
    }

    async fn ensure_server_discovered(
        &self,
        entry: &McpServerEntry,
        fallback_cwd: &Path,
        timeout: Duration,
    ) -> Result<Vec<DiscoveredMcpTool>, String> {
        let arc = self.session_lock_for(entry);
        let mut sess = arc.lock().await;
        let req_id_base = self.http_req_seq.fetch_add(10, Ordering::Relaxed);
        discover_into_session(
            &mut sess,
            entry,
            fallback_cwd,
            &self.http_client,
            req_id_base,
            timeout,
        )
        .await?;
        Ok(sess.tools.clone())
    }

    pub async fn execute_mcp_tool(
        &self,
        full_tool_name: &str,
        arguments: &Value,
        cwd: Option<&Path>,
    ) -> Result<(String, bool, Option<Value>), String> {
        let entries: Vec<McpServerEntry> = self
            .list_configured_servers(cwd)
            .into_iter()
            .filter(|e| e.config.enabled)
            .collect();
        let fallback_cwd = cwd
            .map(Path::to_path_buf)
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));

        // Match candidate server by `mcp__<server_ns>__` prefix first to avoid waking unrelated servers.
        let mut candidates: Vec<&McpServerEntry> = entries
            .iter()
            .filter(|e| full_tool_name.starts_with(&format!("{}__", e.namespace)))
            .collect();
        if candidates.is_empty() {
            candidates = entries.iter().collect();
        }

        for entry in candidates {
            let tools = self
                .ensure_server_discovered(
                    entry,
                    &fallback_cwd,
                    Duration::from_millis(entry.config.timeout_ms()),
                )
                .await?;
            let Some(found) = tools.iter().find(|t| t.full_name == full_tool_name) else {
                continue;
            };
            if found.exposure == "hidden" {
                return Err(format!("MCP tool '{full_tool_name}' has hidden exposure"));
            }

            let raw_name = found.raw_name.clone();
            let timeout = Duration::from_millis(entry.config.timeout_ms());
            let call_res = self
                .send_server_request(
                    entry,
                    &fallback_cwd,
                    "tools/call",
                    json!({
                        "name": raw_name,
                        "arguments": if arguments.is_object() { arguments.clone() } else { json!({}) },
                    }),
                    timeout,
                )
                .await?;

            return format_mcp_call_result(&entry.name, &found.raw_name, &call_res, &fallback_cwd);
        }

        Err(format!(
            "Unknown MCP tool '{full_tool_name}'. Call `tool_search` to discover available MCP tools."
        ))
    }

    pub async fn list_resources(
        &self,
        method: &str,
        result_key: &str,
        args: &Value,
        cwd: Option<&Path>,
    ) -> Result<(String, bool, Option<Value>), String> {
        let filter_server = args
            .get("server")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let cursor = args
            .get("cursor")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let fallback_cwd = cwd
            .map(Path::to_path_buf)
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));

        let entries: Vec<McpServerEntry> = self
            .list_configured_servers(cwd)
            .into_iter()
            .filter(|e| e.config.enabled)
            .filter(|e| filter_server.is_none_or(|s| s == e.name))
            .collect();

        let mut items: Vec<Value> = Vec::new();
        let mut errors: Vec<Value> = Vec::new();
        let mut next_cursor_out: Option<String> = None;

        for entry in entries {
            let params = if let Some(c) = cursor {
                json!({ "cursor": c })
            } else {
                json!({})
            };
            match self
                .send_server_request(
                    &entry,
                    &fallback_cwd,
                    method,
                    params,
                    Duration::from_millis(MCP_DISCOVER_TIMEOUT_MS),
                )
                .await
            {
                Ok(res) => {
                    if let Some(arr) = res.get(result_key).and_then(Value::as_array) {
                        for item in arr {
                            let uri = item
                                .get("uri")
                                .or_else(|| item.get("uriTemplate"))
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            if uri.starts_with("ui://") {
                                continue;
                            }
                            let mut tagged = item.clone();
                            if let Some(obj) = tagged.as_object_mut() {
                                obj.remove("_meta");
                                obj.remove("icons");
                                obj.insert("server".into(), Value::String(entry.name.clone()));
                            }
                            items.push(tagged);
                        }
                    }
                    if filter_server.is_some()
                        && let Some(nc) = res.get("nextCursor").and_then(Value::as_str)
                        && !nc.is_empty()
                    {
                        next_cursor_out = Some(nc.to_owned());
                    }
                }
                Err(err) => {
                    // Method not supported (-32601) simply means server has no resources
                    if !err.contains("Method not found") && !err.contains("-32601") {
                        errors.push(json!({ "server": entry.name, "error": err }));
                    }
                }
            }
        }

        let mut payload = json!({
            result_key: items,
        });
        if let Some(s) = filter_server {
            payload["server"] = Value::String(s.to_owned());
        }
        if let Some(nc) = next_cursor_out {
            payload["nextCursor"] = Value::String(nc);
        }
        if !errors.is_empty() {
            payload["errors"] = Value::Array(errors);
        }
        let pretty = serde_json::to_string_pretty(&payload).unwrap_or_else(|_| "{}".into());
        Ok((
            pretty,
            false,
            Some(json!({ "structured_content": payload })),
        ))
    }

    pub async fn read_resource(
        &self,
        args: &Value,
        cwd: Option<&Path>,
    ) -> Result<(String, bool, Option<Value>), String> {
        let server = args
            .get("server")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or("Missing required string parameter 'server'")?;
        let uri = args
            .get("uri")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or("Missing required string parameter 'uri'")?;
        let fallback_cwd = cwd
            .map(Path::to_path_buf)
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));

        let entry = self
            .list_configured_servers(cwd)
            .into_iter()
            .find(|e| e.name == server && e.config.enabled)
            .ok_or_else(|| format!("MCP server '{server}' is not configured or is disabled"))?;

        let res = self
            .send_server_request(
                &entry,
                &fallback_cwd,
                "resources/read",
                json!({ "uri": uri }),
                Duration::from_millis(entry.config.timeout_ms()),
            )
            .await?;

        let mut text_parts = Vec::new();
        if let Some(contents) = res.get("contents").and_then(Value::as_array) {
            for c in contents {
                if let Some(t) = c.get("text").and_then(Value::as_str) {
                    text_parts.push(t.to_owned());
                } else if let Some(blob) = c.get("blob").and_then(Value::as_str) {
                    text_parts.push(format!("[Binary resource blob ({} base64 chars)]", blob.len()));
                }
            }
        }
        let joined = if text_parts.is_empty() {
            serde_json::to_string_pretty(&res).unwrap_or_default()
        } else {
            text_parts.join("\n\n")
        };
        let (out, truncated, saved_path) = cap_mcp_text_output(&joined, &fallback_cwd, server, "resource");
        Ok((
            out,
            truncated,
            Some(json!({
                "server": server,
                "uri": uri,
                "full_output_path": saved_path,
                "structured_content": res,
            })),
        ))
    }

    async fn send_server_request(
        &self,
        entry: &McpServerEntry,
        fallback_cwd: &Path,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value, String> {
        let arc = self.session_lock_for(entry);
        let mut sess = arc.lock().await;
        let fp = entry.config.fingerprint();
        if sess.fingerprint != fp {
            if let Some(mut old) = sess.stdio.take() {
                let _ = old.child.kill().await;
            }
            sess.fingerprint = fp;
            sess.tools.clear();
            sess.tools_loaded = false;
            sess.http_initialized = false;
            sess.http_session_id = None;
        }
        sess.last_used = Instant::now();

        if entry.config.is_http() {
            return send_http_mcp_request(
                &self.http_client,
                &mut sess,
                entry,
                method,
                params,
                self.http_req_seq.fetch_add(2, Ordering::Relaxed),
                timeout,
            )
            .await;
        }

        // Stdio request with one automatic reconnect if child exited
        for attempt in 0..2 {
            let needs_spawn = match sess.stdio.as_mut() {
                Some(p) => !p.is_alive(),
                None => true,
            };
            if needs_spawn {
                sess.stdio = None;
                let (proc, instructions, has_resources) =
                    StdioMcpProcess::spawn_and_init(&entry.name, &entry.config, fallback_cwd).await?;
                sess.instructions = instructions;
                sess.has_resources = has_resources;
                sess.stdio = Some(proc);
            }
            let res = sess
                .stdio
                .as_mut()
                .unwrap()
                .request(method, params.clone(), timeout)
                .await;
            match res {
                Ok(val) => {
                    sess.last_error = None;
                    return Ok(val);
                }
                Err(err) => {
                    let pipe_died = err.contains("closed stdout")
                        || err.contains("stdin")
                        || sess.stdio.as_mut().is_none_or(|p| !p.is_alive());
                    if pipe_died && attempt == 0 {
                        if let Some(mut dead) = sess.stdio.take() {
                            let _ = dead.child.kill().await;
                        }
                        continue;
                    }
                    sess.last_error = Some(err.clone());
                    return Err(err);
                }
            }
        }
        Err(format!("MCP server '{}' failed to respond", entry.name))
    }
}

async fn discover_into_session(
    sess: &mut CachedServerSession,
    entry: &McpServerEntry,
    fallback_cwd: &Path,
    http_client: &reqwest::Client,
    req_id_base: u64,
    timeout: Duration,
) -> Result<(), String> {
    let fp = entry.config.fingerprint();
    if sess.fingerprint != fp {
        if let Some(mut old) = sess.stdio.take() {
            let _ = old.child.kill().await;
        }
        sess.fingerprint = fp;
        sess.tools.clear();
        sess.tools_loaded = false;
        sess.http_initialized = false;
        sess.http_session_id = None;
    }
    if sess.tools_loaded
        && (entry.config.is_http() || sess.stdio.as_mut().is_some_and(StdioMcpProcess::is_alive))
    {
        return Ok(());
    }

    let mut raw_tools: Vec<Value> = Vec::new();
    let mut cursor: Option<String> = None;

    for page in 0..16 {
        let params = match cursor {
            Some(ref c) => json!({ "cursor": c }),
            None => json!({}),
        };
        let list_res = if entry.config.is_http() {
            send_http_mcp_request(
                http_client,
                sess,
                entry,
                "tools/list",
                params,
                req_id_base + (page as u64) * 2,
                timeout,
            )
            .await
        } else {
            if sess.stdio.as_mut().is_none_or(|p| !p.is_alive()) {
                match StdioMcpProcess::spawn_and_init(&entry.name, &entry.config, fallback_cwd).await
                {
                    Ok((proc, instructions, has_res)) => {
                        sess.instructions = instructions;
                        sess.has_resources = has_res;
                        sess.stdio = Some(proc);
                    }
                    Err(e) => {
                        sess.last_error = Some(e.clone());
                        return Err(e);
                    }
                }
            }
            sess.stdio
                .as_mut()
                .unwrap()
                .request("tools/list", params, timeout)
                .await
        };

        let res_val = match list_res {
            Ok(v) => v,
            Err(e) => {
                sess.last_error = Some(e.clone());
                return Err(e);
            }
        };

        if let Some(arr) = res_val.get("tools").and_then(Value::as_array) {
            raw_tools.extend(arr.iter().cloned());
        }
        cursor = res_val
            .get("nextCursor")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        if cursor.is_none() {
            break;
        }
    }

    let mut discovered = Vec::with_capacity(raw_tools.len());
    for t in raw_tools {
        let Some(raw_name) = t.get("name").and_then(Value::as_str).map(str::trim) else {
            continue;
        };
        if raw_name.is_empty() {
            continue;
        }
        let full_name = create_mcp_tool_name(&entry.name, raw_name);
        let exposure = entry.config.tool_exposure_for(raw_name, &full_name);
        let desc = t
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned();
        let schema = t
            .get("inputSchema")
            .or_else(|| t.get("parameters"))
            .cloned()
            .filter(Value::is_object)
            .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
        discovered.push(DiscoveredMcpTool {
            server: entry.name.clone(),
            namespace: entry.namespace.clone(),
            raw_name: raw_name.to_owned(),
            full_name,
            description: if desc.is_empty() {
                format!("MCP tool '{raw_name}' on server '{}'", entry.name)
            } else {
                desc
            },
            input_schema: schema,
            exposure: exposure.as_str().to_owned(),
        });
    }

    sess.tools = discovered;
    sess.tools_loaded = true;
    sess.last_error = None;
    sess.last_used = Instant::now();
    Ok(())
}

async fn send_http_mcp_request(
    http_client: &reqwest::Client,
    sess: &mut CachedServerSession,
    entry: &McpServerEntry,
    method: &str,
    params: Value,
    req_id: u64,
    timeout: Duration,
) -> Result<Value, String> {
    let url = expand_env_vars(entry.config.url.as_deref().unwrap_or("").trim());
    if url.is_empty() {
        return Err(format!("HTTP MCP server '{}' missing url", entry.name));
    }

    if !sess.http_initialized {
        let init_body = json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": { "name": "ai-rig", "version": "0.1.0" }
            }
        });
        let (init_res, sid) =
            post_http_jsonrpc(http_client, &url, &entry.config.headers, None, &init_body, timeout)
                .await?;
        sess.http_session_id = sid;
        sess.instructions = init_res
            .get("instructions")
            .and_then(Value::as_str)
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        sess.has_resources = init_res
            .pointer("/capabilities/resources")
            .is_some_and(|v| !v.is_null());

        let notif = json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
            "params": {}
        });
        let _ = post_http_jsonrpc(
            http_client,
            &url,
            &entry.config.headers,
            sess.http_session_id.as_deref(),
            &notif,
            timeout,
        )
        .await;
        sess.http_initialized = true;
    }

    let body = json!({
        "jsonrpc": "2.0",
        "id": req_id + 1,
        "method": method,
        "params": params,
    });
    let (res, new_sid) = post_http_jsonrpc(
        http_client,
        &url,
        &entry.config.headers,
        sess.http_session_id.as_deref(),
        &body,
        timeout,
    )
    .await?;
    if new_sid.is_some() {
        sess.http_session_id = new_sid;
    }
    Ok(res)
}

async fn post_http_jsonrpc(
    http_client: &reqwest::Client,
    url: &str,
    headers: &HashMap<String, String>,
    session_id: Option<&str>,
    payload: &Value,
    timeout: Duration,
) -> Result<(Value, Option<String>), String> {
    let mut req = http_client
        .post(url)
        .timeout(timeout)
        .header("Content-Type", "application/json")
        .header("Accept", "application/json, text/event-stream");
    for (k, v) in headers {
        req = req.header(k.as_str(), expand_env_vars(v));
    }
    if let Some(sid) = session_id {
        req = req.header("Mcp-Session-Id", sid);
    }
    let resp = req
        .json(payload)
        .send()
        .await
        .map_err(|e| format!("HTTP MCP request to {url} failed: {e}"))?;
    let status = resp.status();
    let sid_out = resp
        .headers()
        .get("mcp-session-id")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    if status.as_u16() == 202 || status.as_u16() == 204 {
        return Ok((Value::Null, sid_out));
    }
    let ct = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    let text = resp
        .text()
        .await
        .map_err(|e| format!("HTTP MCP read body failed: {e}"))?;
    if !status.is_success() {
        let preview: String = text.chars().take(240).collect();
        return Err(format!("HTTP {status} from MCP server: {preview}"));
    }

    let frame: Value = if ct.contains("text/event-stream") {
        let mut last_json = None;
        for line in text.lines() {
            if let Some(data) = line.trim().strip_prefix("data:") {
                let d = data.trim();
                if d.starts_with('{')
                    && let Ok(v) = serde_json::from_str::<Value>(d)
                {
                    if v.get("id").is_some() {
                        last_json = Some(v);
                        break;
                    }
                    last_json = Some(v);
                }
            }
        }
        last_json.ok_or("No JSON-RPC frame found in HTTP MCP SSE stream")?
    } else if text.trim().is_empty() {
        return Ok((Value::Null, sid_out));
    } else {
        serde_json::from_str(&text).map_err(|e| format!("Invalid HTTP MCP JSON: {e}"))?
    };

    if let Some(err) = frame.get("error") {
        let msg = err
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("MCP JSON-RPC error");
        return Err(msg.to_owned());
    }
    Ok((frame.get("result").cloned().unwrap_or(Value::Null), sid_out))
}

fn format_mcp_call_result(
    server: &str,
    tool: &str,
    call_res: &Value,
    cwd: &Path,
) -> Result<(String, bool, Option<Value>), String> {
    let is_error = call_res
        .get("isError")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let mut parts: Vec<String> = Vec::new();
    let mut image_block: Option<Value> = None;

    if let Some(arr) = call_res.get("content").and_then(Value::as_array) {
        for block in arr {
            match block.get("type").and_then(Value::as_str) {
                Some("text") => {
                    if let Some(t) = block.get("text").and_then(Value::as_str) {
                        parts.push(t.to_owned());
                    }
                }
                Some("image") => {
                    let mime = block
                        .get("mimeType")
                        .and_then(Value::as_str)
                        .unwrap_or("image/png");
                    let data = block.get("data").and_then(Value::as_str).unwrap_or("");
                    parts.push(format!("[MCP image output: {mime}, {} base64 chars]", data.len()));
                    if image_block.is_none() && !data.is_empty() {
                        image_block = Some(json!({
                            "mime_type": mime,
                            "data_base64": data,
                        }));
                    }
                }
                Some("resource" | "resource_link") => {
                    if let Some(t) = block.pointer("/resource/text").and_then(Value::as_str) {
                        parts.push(t.to_owned());
                    } else if let Some(uri) = block
                        .get("uri")
                        .or_else(|| block.pointer("/resource/uri"))
                        .and_then(Value::as_str)
                    {
                        parts.push(format!(
                            "[MCP resource: {uri} — call `{READ_MCP_RESOURCE_TOOL}` with server=\"{server}\" and uri=\"{uri}\" to inspect]"
                        ));
                    }
                }
                _ => {
                    parts.push(block.to_string());
                }
            }
        }
    } else if let Some(sc) = call_res.get("structuredContent") {
        parts.push(serde_json::to_string_pretty(sc).unwrap_or_default());
    } else {
        parts.push(serde_json::to_string_pretty(call_res).unwrap_or_default());
    }

    let raw_text = parts.join("\n\n");
    let (out_text, truncated, saved_path) = cap_mcp_text_output(&raw_text, cwd, server, tool);

    let mut clean_structured = call_res.clone();
    if let Some(obj) = clean_structured.as_object_mut() {
        obj.remove("_meta");
    }

    let mut md = json!({
        "server": server,
        "tool": tool,
        "full_output_path": saved_path,
        "structured_content": clean_structured,
    });
    if let Some(img) = image_block
        && let Some(obj) = md.as_object_mut()
    {
        obj.insert("kind".into(), Value::String("image".into()));
        obj.insert("mime_type".into(), img["mime_type"].clone());
        obj.insert("data_base64".into(), img["data_base64"].clone());
    }

    if is_error {
        return Err(if out_text.is_empty() {
            format!("MCP tool {server}/{tool} returned an error")
        } else {
            out_text
        });
    }
    Ok((out_text, truncated, Some(md)))
}

fn cap_mcp_text_output(
    raw: &str,
    cwd: &Path,
    server: &str,
    tool: &str,
) -> (String, bool, Option<String>) {
    if raw.len() <= MCP_OUTPUT_MAX_BYTES {
        return (raw.to_owned(), false, None);
    }
    crate::workspace_tools::ensure_pi_gitignore(cwd);
    let out_dir = cwd.join(".pi").join("scratch").join("tool-outputs");
    let mut saved_path = None;
    if std::fs::create_dir_all(&out_dir).is_ok() {
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let safe_srv: String = server
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let safe_tool: String = tool
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let fp = out_dir.join(format!("mcp-{safe_srv}-{safe_tool}-{ts}.txt"));
        if std::fs::write(&fp, raw.as_bytes()).is_ok() {
            saved_path = Some(fp.display().to_string());
        }
    }

    let half = MCP_OUTPUT_MAX_BYTES / 2;
    let mut head_end = half.min(raw.len());
    while head_end > 0 && !raw.is_char_boundary(head_end) {
        head_end -= 1;
    }
    let mut tail_start = raw.len().saturating_sub(half);
    while tail_start < raw.len() && !raw.is_char_boundary(tail_start) {
        tail_start += 1;
    }
    let omitted = tail_start.saturating_sub(head_end);
    let note = saved_path
        .as_deref()
        .map(|p| format!(" Full output saved to {p}."))
        .unwrap_or_default();
    let combined = format!(
        "{}\n\n... [{omitted} bytes omitted.{note}] ...\n\n{}",
        &raw[..head_end],
        &raw[tail_start..]
    );
    (combined, true, saved_path)
}

fn redact_mcp_config(cfg: &McpServerConfig) -> McpServerConfig {
    let mut c = cfg.clone();
    let is_secret = |k: &str| {
        let lc = k.to_ascii_lowercase();
        lc.contains("key")
            || lc.contains("token")
            || lc.contains("secret")
            || lc.contains("password")
            || lc.contains("authorization")
    };
    for (k, v) in &mut c.env {
        if is_secret(k) && !v.starts_with("${") && !v.is_empty() {
            *v = "[REDACTED]".into();
        }
    }
    for (k, v) in &mut c.headers {
        if is_secret(k) && !v.starts_with("${") && !v.is_empty() {
            *v = "[REDACTED]".into();
        }
    }
    c
}

fn tokenize_bm25(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            cur.push(ch.to_ascii_lowercase());
        } else if !cur.is_empty() {
            tokens.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

pub struct SearchableToolDoc {
    pub name: String,
    pub server: Option<String>,
    pub exposure: String,
    pub description: String,
    pub parameters: Value,
}

/// BM25 tool search across deferred MCP tools and registered tools (matches Pi's `tool_search` ranker).
pub fn rank_tools_bm25<'a>(
    docs: &'a [SearchableToolDoc],
    query: &str,
    limit: usize,
) -> Vec<&'a SearchableToolDoc> {
    let q_terms = tokenize_bm25(query);
    if q_terms.is_empty() || docs.is_empty() {
        return docs.iter().take(limit).collect();
    }

    let doc_tokens: Vec<Vec<String>> = docs
        .iter()
        .map(|d| {
            let mut toks = Vec::new();
            // Boost tool name and server tokens 3x
            let name_toks = tokenize_bm25(&d.name);
            for _ in 0..3 {
                toks.extend(name_toks.iter().cloned());
            }
            if let Some(ref srv) = d.server {
                let st = tokenize_bm25(srv);
                for _ in 0..2 {
                    toks.extend(st.iter().cloned());
                }
            }
            toks.extend(tokenize_bm25(&d.description));
            if let Some(props) = d.parameters.get("properties").and_then(Value::as_object) {
                for (pk, pv) in props {
                    toks.extend(tokenize_bm25(pk));
                    if let Some(pd) = pv.get("description").and_then(Value::as_str) {
                        toks.extend(tokenize_bm25(pd));
                    }
                }
            }
            toks
        })
        .collect();

    let n_docs = docs.len() as f64;
    let avg_dl = (doc_tokens.iter().map(Vec::len).sum::<usize>() as f64 / n_docs).max(1.0);
    let k1 = 1.2f64;
    let b = 0.75f64;

    let mut df: HashMap<&str, usize> = HashMap::new();
    for term in &q_terms {
        let count = doc_tokens
            .iter()
            .filter(|dt| dt.iter().any(|t| t == term || t.contains(term.as_str())))
            .count();
        df.insert(term.as_str(), count);
    }

    let q_lc = query.trim().to_ascii_lowercase();
    let mut scored: Vec<(f64, usize)> = Vec::new();

    for (idx, dt) in doc_tokens.iter().enumerate() {
        let dl = dt.len() as f64;
        let mut score = 0.0f64;
        for term in &q_terms {
            let tf_exact = dt.iter().filter(|t| *t == term).count() as f64;
            let tf_sub = dt
                .iter()
                .filter(|t| *t != term && t.contains(term.as_str()))
                .count() as f64
                * 0.45;
            let tf = tf_exact + tf_sub;
            if tf <= 0.0 {
                continue;
            }
            let doc_freq = *df.get(term.as_str()).unwrap_or(&0) as f64;
            let idf = (((n_docs - doc_freq + 0.5) / (doc_freq + 0.5)) + 1.0).ln();
            let denom = tf + k1 * (1.0 - b + b * (dl / avg_dl));
            score += idf * ((tf * (k1 + 1.0)) / denom);
        }
        if !q_lc.is_empty() && docs[idx].name.to_ascii_lowercase().contains(&q_lc) {
            score += 4.0;
        }
        if score > 0.0 {
            scored.push((score, idx));
        }
    }

    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| docs[a.1].name.cmp(&docs[b.1].name))
    });
    scored
        .into_iter()
        .take(limit)
        .map(|(_, idx)| &docs[idx])
        .collect()
}

pub fn mcp_orchestration_tool_descriptors(
    is_on: impl Fn(&str) -> bool,
    has_any_mcp_servers: bool,
) -> Vec<ToolDescriptor> {
    let mut out = vec![
        ToolDescriptor {
            name: TOOL_SEARCH_TOOL_NAME.into(),
            description: "Search over deferred MCP server tools and registered tools using BM25 ranking, and load matching tools so they can be called directly on the next turn. Always use `tool_search` to discover MCP tools (e.g. `rea`, `chrome-devtools`, or project MCP servers).".into(),
            kind: ToolKind::Builtin,
            source: "builtin".into(),
            enabled: is_on(TOOL_SEARCH_TOOL_NAME),
            parameters: json!({
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Keywords, capability, or MCP server name to search for."
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum matching tools to return and activate (1-24, default 8)."
                    }
                },
                "required": ["query"]
            }),
            http: None,
            command: None,
        },
        ToolDescriptor {
            name: CODEMODE_TOOL_NAME.into(),
            description: "Run an async JavaScript script that batches, chains, or filters calls across any active or deferred/MCP tool (`await tools.read({path})`, `await tools.mcp__<server>__<tool>(args)`, `await tools.<server>.<tool>(args)`, `searchTools(query)`, `api(namespace)`, `store(k,v)` / `load(k)`). Ideal for parallel `Promise.allSettled` probes and filtering large MCP outputs.".into(),
            kind: ToolKind::Builtin,
            source: "builtin".into(),
            enabled: is_on(CODEMODE_TOOL_NAME),
            parameters: json!({
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Async JavaScript body using `tools.*`, `ALL_TOOLS`, `searchTools()`, `api()`, `store()`, `load()`, `console.log()`, and `return`."
                    }
                },
                "required": ["code"]
            }),
            http: None,
            command: None,
        },
    ];

    if has_any_mcp_servers {
        out.push(ToolDescriptor {
            name: LIST_MCP_RESOURCES_TOOL.into(),
            description: "List resources exposed by connected MCP servers.".into(),
            kind: ToolKind::Builtin,
            source: "builtin".into(),
            enabled: is_on(LIST_MCP_RESOURCES_TOOL),
            parameters: json!({
                "type": "object",
                "properties": {
                    "server": {
                        "type": "string",
                        "description": "Optional MCP server name. Omit to list every server with resources."
                    },
                    "cursor": {
                        "type": "string",
                        "description": "Optional pagination cursor from a previous call."
                    }
                },
                "required": []
            }),
            http: None,
            command: None,
        });
        out.push(ToolDescriptor {
            name: LIST_MCP_RESOURCE_TEMPLATES_TOOL.into(),
            description: "List RFC 6570 URI resource templates exposed by connected MCP servers.".into(),
            kind: ToolKind::Builtin,
            source: "builtin".into(),
            enabled: is_on(LIST_MCP_RESOURCE_TEMPLATES_TOOL),
            parameters: json!({
                "type": "object",
                "properties": {
                    "server": {
                        "type": "string",
                        "description": "Optional MCP server name."
                    },
                    "cursor": {
                        "type": "string",
                        "description": "Optional pagination cursor."
                    }
                },
                "required": []
            }),
            http: None,
            command: None,
        });
        out.push(ToolDescriptor {
            name: READ_MCP_RESOURCE_TOOL.into(),
            description: "Read a specific resource URI from a configured MCP server.".into(),
            kind: ToolKind::Builtin,
            source: "builtin".into(),
            enabled: is_on(READ_MCP_RESOURCE_TOOL),
            parameters: json!({
                "type": "object",
                "properties": {
                    "server": {
                        "type": "string",
                        "description": "Configured MCP server name."
                    },
                    "uri": {
                        "type": "string",
                        "description": "Resource URI from `list_mcp_resources`."
                    }
                },
                "required": ["server", "uri"]
            }),
            http: None,
            command: None,
        });
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_tool_naming_matches_pi_mcp_contract() {
        assert_eq!(
            create_mcp_tool_name("chrome-devtools", "list_pages"),
            "mcp__chrome_devtools__list_pages"
        );
        assert_eq!(
            create_mcp_tool_name("rea", "binary_overview"),
            "mcp__rea__binary_overview"
        );
        let very_long = create_mcp_tool_name(
            "enterprise-observability-server",
            "fetch_distributed_trace_waterfall_with_span_annotations",
        );
        assert_eq!(very_long.len(), 64);
        assert!(very_long.starts_with("mcp__enterprise_observability_server__"));
    }

    #[tokio::test]
    async fn stdio_mcp_discovery_tool_call_resources_and_bm25_search() {
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp = std::env::temp_dir().join(format!("airig_mcp_test_{}_{}", std::process::id(), ts));
        std::fs::create_dir_all(&tmp).unwrap();

        let mock_server_py = tmp.join("mock_mcp.py");
        std::fs::write(
            &mock_server_py,
            r#"import json, sys

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method", "")
    params = msg.get("params") or {}
    if mid is None:
        continue
    if method == "initialize":
        resp = {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}, "resources": {}},
            "serverInfo": {"name": "mock-demo", "version": "1.0.0"},
            "instructions": "Mock reverse engineering and calculator server"
        }
    elif method == "tools/list":
        resp = {
            "tools": [
                {
                    "name": "add_numbers",
                    "description": "Add two integers a and b accurately.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                        "required": ["a", "b"]
                    }
                }
            ]
        }
    elif method == "tools/call":
        args = params.get("arguments") or {}
        total = int(args.get("a", 0)) + int(args.get("b", 0))
        resp = {"content": [{"type": "text", "text": f"sum={total}"}], "isError": False}
    elif method == "resources/list":
        resp = {"resources": [{"uri": "demo://notes/readme", "name": "Demo Readme"}]}
    elif method == "resources/read":
        resp = {"contents": [{"uri": params.get("uri"), "text": "hello_from_mcp_resource"}]}
    else:
        resp = {}
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": resp}) + "\n")
    sys.stdout.flush()
"#,
        )
        .unwrap();

        let mcp_json = tmp.join("mcp.json");
        upsert_mcp_server_in_file(
            &mcp_json,
            "mock-demo",
            &McpServerConfig {
                enabled: true,
                r#type: Some("stdio".into()),
                command: Some("python3".into()),
                args: vec!["-u".into(), mock_server_py.display().to_string()],
                env: HashMap::new(),
                cwd: None,
                url: None,
                headers: HashMap::new(),
                description: Some("Mock MCP test server".into()),
                timeout: Some(5_000),
                exposure: Some("deferred".into()),
                tool_exposure: HashMap::new(),
            },
        )
        .expect("write mcp.json");

        let client = reqwest::Client::new();
        let mgr = McpManager::new(Some(mcp_json.clone()), client);

        let discovered = mgr.discover_all_tools(Some(&tmp)).await;
        assert_eq!(discovered.len(), 1);
        assert_eq!(discovered[0].full_name, "mcp__mock_demo__add_numbers");

        let docs = vec![SearchableToolDoc {
            name: discovered[0].full_name.clone(),
            server: Some(discovered[0].server.clone()),
            exposure: discovered[0].exposure.clone(),
            description: discovered[0].description.clone(),
            parameters: discovered[0].input_schema.clone(),
        }];
        let ranked = rank_tools_bm25(&docs, "add integers", 5);
        assert_eq!(ranked.len(), 1);

        let (call_out, _, _) = mgr
            .execute_mcp_tool(
                "mcp__mock_demo__add_numbers",
                &json!({ "a": 19, "b": 23 }),
                Some(&tmp),
            )
            .await
            .expect("call mcp tool");
        assert_eq!(call_out, "sum=42");

        let (res_list, _, _) = mgr
            .list_resources("resources/list", "resources", &json!({}), Some(&tmp))
            .await
            .expect("list_mcp_resources");
        assert!(res_list.contains("demo://notes/readme"));

        let (res_read, _, _) = mgr
            .read_resource(
                &json!({ "server": "mock-demo", "uri": "demo://notes/readme" }),
                Some(&tmp),
            )
            .await
            .expect("read_mcp_resource");
        assert_eq!(res_read, "hello_from_mcp_resource");

        mgr.invalidate_server("mock-demo").await;
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
