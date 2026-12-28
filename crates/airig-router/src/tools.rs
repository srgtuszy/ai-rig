use crate::browser::StealthBrowseOptions;
use crate::mcp::{
    CODEMODE_TOOL_NAME, LIST_MCP_RESOURCE_TEMPLATES_TOOL, LIST_MCP_RESOURCES_TOOL, McpExposure,
    McpManager, READ_MCP_RESOURCE_TOOL, SearchableToolDoc, TOOL_SEARCH_TOOL_NAME,
    is_mcp_tool_name, mcp_orchestration_tool_descriptors, rank_tools_bm25,
};
use crate::skills;
use crate::workspace_tools::{
    FileMutationLocks, WorkspaceToolFailure, exec_bash, exec_edit, exec_find, exec_grep, exec_ls,
    exec_read, exec_update_state, exec_write, normalize_lexical_path, resolve_workspace_path,
    workspace_tool_descriptors,
};
use airig_gguf::{resolve_cache_home, resolve_data_home};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;
use tokio::sync::Semaphore;

const DEFAULT_HTTP_TIMEOUT_MS: u64 = 15_000;
const MAX_TOOL_TIMEOUT_MS: u64 = 60_000;
const MAX_FETCH_BODY_BYTES: usize = 4 * 1024 * 1024;
const MAX_CUSTOM_OUTPUT_BYTES: usize = 128 * 1024;
const BROWSER_CONCURRENCY: usize = 1;
const DDG_MIN_SPACING_MS: u64 = 1_100;
const DDG_COOLDOWN_SECS: u64 = 60;
const SEARCH_CACHE_TTL_SECS: u64 = 300;
const SEARCH_CACHE_MAX_ENTRIES: usize = 64;
const EXA_DEFAULT_BASE_URL: &str = "https://api.exa.ai";
const EXA_TIMEOUT_MS: u64 = 25_000;

const DESKTOP_CHROME_UA: &str = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36";

pub const BUILTIN_TOOL_NAMES: &[&str] = &[
    "read",
    "write",
    "edit",
    "bash",
    "grep",
    "find",
    "ls",
    "update_state",
    "code_intel",
    "subagent",
    "inspect_trajectories",
    "search_rig_knowledge",
    "inspect_hsaco",
    "web_search",
    "web_fetch",
    "web_browse",
    "skill",
    "tool_search",
    "codemode",
    "list_mcp_resources",
    "list_mcp_resource_templates",
    "read_mcp_resource",
];

pub const AIRIG_ONLY_BUILTIN_TOOLS: &[&str] = &[
    "inspect_trajectories",
    "search_rig_knowledge",
    "inspect_hsaco",
];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ToolKind {
    Builtin,
    Mcp,
    Http,
    Command,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HttpToolConfig {
    #[serde(default = "default_http_method")]
    pub method: String,
    pub url: String,
    #[serde(default)]
    pub headers: HashMap<String, String>,
    #[serde(default)]
    pub body_template: Option<String>,
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    #[serde(default)]
    pub allow_private_net: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommandToolConfig {
    pub program: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub working_dir: Option<String>,
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
}

fn default_http_method() -> String {
    "GET".into()
}

fn default_timeout_ms() -> u64 {
    DEFAULT_HTTP_TIMEOUT_MS
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CustomToolDef {
    pub name: String,
    pub description: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    pub kind: ToolKind,
    #[serde(default = "default_parameters_schema")]
    pub parameters: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub http: Option<HttpToolConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<CommandToolConfig>,
}

fn default_parameters_schema() -> Value {
    json!({
        "type": "object",
        "properties": {},
        "required": []
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDescriptor {
    pub name: String,
    pub description: String,
    pub kind: ToolKind,
    pub source: String,
    pub enabled: bool,
    pub parameters: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub http: Option<HttpToolConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub command: Option<CommandToolConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolsSettings {
    #[serde(default = "default_search_provider")]
    pub search_provider: String,
    #[serde(default)]
    pub search_url: String,
    #[serde(default)]
    pub search_api_key: String,
    #[serde(default = "default_max_tool_rounds")]
    pub max_tool_rounds: usize,
    #[serde(default = "default_true")]
    pub browser_persist_profile: bool,
    #[serde(default)]
    pub default_cwd: String,
    #[serde(default = "default_builtin_enabled")]
    pub builtin_enabled: HashMap<String, bool>,
}

#[derive(Debug, Default, Clone)]
struct PiExaConfig {
    provider: Option<String>,
    exa_api_key: Option<String>,
    exa_base_url: Option<String>,
    exa_search_type: Option<String>,
}

fn pi_web_search_config_path() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("AIRIG_PI_WEB_SEARCH_CONFIG")
        && !explicit.trim().is_empty()
    {
        return Some(PathBuf::from(explicit.trim()));
    }
    std::env::var("HOME")
        .ok()
        .filter(|h| !h.trim().is_empty())
        .map(|h| PathBuf::from(h).join(".pi").join("web-search.json"))
}

fn read_pi_exa_config_from(path: &Path) -> PiExaConfig {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return PiExaConfig::default();
    };
    let Ok(v) = serde_json::from_str::<Value>(&raw) else {
        return PiExaConfig::default();
    };
    let str_field = |k: &str| -> Option<String> {
        v.get(k)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    };
    let raw_key = str_field("exaApiKey").and_then(|s| {
        if let Some(env_name) = s.strip_prefix('$') {
            std::env::var(env_name)
                .ok()
                .map(|ev| ev.trim().to_owned())
                .filter(|ev| !ev.is_empty())
        } else {
            Some(s)
        }
    });
    let search_type = str_field("exaSearchType").filter(|s| {
        matches!(s.as_str(), "auto" | "lite" | "deep-lite" | "deep")
    });
    PiExaConfig {
        provider: str_field("provider").map(|s| s.to_ascii_lowercase()),
        exa_api_key: raw_key,
        exa_base_url: str_field("exaBaseUrl"),
        exa_search_type: search_type,
    }
}

fn load_pi_exa_config() -> PiExaConfig {
    pi_web_search_config_path()
        .map(|p| read_pi_exa_config_from(&p))
        .unwrap_or_default()
}

fn resolve_exa_api_key(settings: &ToolsSettings) -> Option<String> {
    if !settings.search_api_key.trim().is_empty() {
        return Some(settings.search_api_key.trim().to_owned());
    }
    if let Ok(env_key) = std::env::var("EXA_API_KEY")
        && !env_key.trim().is_empty()
    {
        return Some(env_key.trim().to_owned());
    }
    load_pi_exa_config().exa_api_key
}

fn resolve_exa_base_url(settings: &ToolsSettings) -> String {
    if !settings.search_url.trim().is_empty() {
        return settings.search_url.trim().trim_end_matches('/').to_owned();
    }
    if let Ok(env_url) = std::env::var("EXA_BASE_URL")
        && !env_url.trim().is_empty()
    {
        return env_url.trim().trim_end_matches('/').to_owned();
    }
    load_pi_exa_config()
        .exa_base_url
        .map(|u| u.trim_end_matches('/').to_owned())
        .unwrap_or_else(|| EXA_DEFAULT_BASE_URL.to_owned())
}

fn default_search_provider() -> String {
    if let Ok(p) = std::env::var("AIRIG_SEARCH_PROVIDER") {
        let clean = p.trim().to_ascii_lowercase();
        if !clean.is_empty() {
            return clean;
        }
    }
    if std::env::var("EXA_API_KEY")
        .ok()
        .is_some_and(|k| !k.trim().is_empty())
    {
        return "exa".into();
    }
    let pi_cfg = load_pi_exa_config();
    if pi_cfg.exa_api_key.is_some()
        && pi_cfg.provider.as_deref().is_none_or(|p| p == "exa")
    {
        return "exa".into();
    }
    "duckduckgo".into()
}

pub const DEFAULT_MAX_TOOL_ROUNDS: usize = 128;
pub const MAX_CONFIGURABLE_TOOL_ROUNDS: usize = 512;
pub const UNLIMITED_TOOL_ROUNDS_CEILING: usize = 1024;
const DEFAULT_SUBAGENT_TIMEOUT_SECS: u64 = 420;

fn default_max_tool_rounds() -> usize {
    if let Ok(raw) = std::env::var("AIRIG_MAX_TOOL_ROUNDS")
        && let Ok(n) = raw.trim().parse::<usize>()
    {
        return n.min(MAX_CONFIGURABLE_TOOL_ROUNDS);
    }
    DEFAULT_MAX_TOOL_ROUNDS
}

fn default_builtin_enabled() -> HashMap<String, bool> {
    let mut m = HashMap::new();
    for &name in BUILTIN_TOOL_NAMES {
        m.insert(name.to_owned(), true);
    }
    m
}

impl Default for ToolsSettings {
    fn default() -> Self {
        Self {
            search_provider: default_search_provider(),
            search_url: std::env::var("AIRIG_SEARCH_URL").unwrap_or_default(),
            search_api_key: std::env::var("AIRIG_SEARCH_API_KEY").unwrap_or_default(),
            max_tool_rounds: default_max_tool_rounds(),
            browser_persist_profile: true,
            default_cwd: std::env::var("AIRIG_WORKSPACE_CWD").unwrap_or_default(),
            builtin_enabled: default_builtin_enabled(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ToolExecutionResult {
    pub ok: bool,
    pub tool: String,
    pub output: String,
    pub duration_ms: u64,
    pub truncated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
}

pub struct ToolRegistry {
    tools_dir: PathBuf,
    settings_path: PathBuf,
    browser_profile_dir: PathBuf,
    http_client: reqwest::Client,
    browser_sem: Arc<Semaphore>,
    ddg_gate: Arc<tokio::sync::Mutex<Option<Instant>>>,
    ddg_cooldown_until: Arc<Mutex<Option<Instant>>>,
    search_cache: Arc<Mutex<HashMap<String, (Instant, Vec<SearchResultItem>)>>>,
    file_locks: FileMutationLocks,
    mcp: Arc<McpManager>,
    settings: Mutex<ToolsSettings>,
}

pub fn default_tools_dir() -> PathBuf {
    if let Ok(explicit) = std::env::var("AIRIG_TOOLS_DIR")
        && !explicit.trim().is_empty()
    {
        return PathBuf::from(explicit.trim());
    }
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME")
        && !xdg.trim().is_empty()
    {
        return PathBuf::from(xdg.trim()).join("ai-rig").join("tools.d");
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home)
            .join(".config")
            .join("ai-rig")
            .join("tools.d");
    }
    resolve_data_home().join("tools.d")
}

pub fn default_browser_profile_dir() -> PathBuf {
    if let Ok(explicit) = std::env::var("AIRIG_BROWSER_PROFILE_DIR")
        && !explicit.trim().is_empty()
    {
        return PathBuf::from(explicit.trim());
    }
    // Snap-confined Chromium on Ubuntu requires profile dirs inside ~/snap/chromium/common
    // (dot-directories like ~/.local/share are denied by snap.chromium AppArmor policy).
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        let snap_common = PathBuf::from(home).join("snap").join("chromium").join("common");
        if snap_common.is_dir() {
            return snap_common.join("airig-browser-profile");
        }
    }
    resolve_data_home().join("browser-profile")
}

impl ToolRegistry {
    pub fn from_env() -> Self {
        let tools_dir = default_tools_dir();
        let settings_path = tools_dir
            .parent()
            .unwrap_or(Path::new("."))
            .join("tools_settings.json");
        let browser_profile_dir = default_browser_profile_dir();
        Self::with_paths_and_mcp(tools_dir, settings_path, browser_profile_dir, None)
    }

    pub fn with_paths(
        tools_dir: PathBuf,
        settings_path: PathBuf,
        browser_profile_dir: PathBuf,
    ) -> Self {
        let isolated_mcp = settings_path
            .parent()
            .unwrap_or(Path::new("."))
            .join("mcp.json");
        Self::with_paths_and_mcp(
            tools_dir,
            settings_path,
            browser_profile_dir,
            Some(isolated_mcp),
        )
    }

    pub fn with_paths_and_mcp(
        tools_dir: PathBuf,
        settings_path: PathBuf,
        browser_profile_dir: PathBuf,
        custom_mcp_config: Option<PathBuf>,
    ) -> Self {
        let _ = std::fs::create_dir_all(&tools_dir);
        if let Some(parent) = settings_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut settings = std::fs::read_to_string(&settings_path)
            .ok()
            .and_then(|raw| serde_json::from_str::<ToolsSettings>(&raw).ok())
            .unwrap_or_default();
        for &bname in BUILTIN_TOOL_NAMES {
            settings
                .builtin_enabled
                .entry(bname.to_owned())
                .or_insert(true);
        }

        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let http_client = reqwest::Client::builder()
            .user_agent(DESKTOP_CHROME_UA)
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_millis(DEFAULT_HTTP_TIMEOUT_MS))
            .build()
            .expect("build reqwest client");
        let mcp = Arc::new(McpManager::new(custom_mcp_config, http_client.clone()));

        Self {
            tools_dir,
            settings_path,
            browser_profile_dir,
            http_client,
            browser_sem: Arc::new(Semaphore::new(BROWSER_CONCURRENCY)),
            ddg_gate: Arc::new(tokio::sync::Mutex::new(None)),
            ddg_cooldown_until: Arc::new(Mutex::new(None)),
            search_cache: Arc::new(Mutex::new(HashMap::new())),
            file_locks: FileMutationLocks::new(),
            mcp,
            settings: Mutex::new(settings),
        }
    }

    pub fn tools_dir(&self) -> &Path {
        &self.tools_dir
    }

    pub fn mcp_manager(&self) -> &Arc<McpManager> {
        &self.mcp
    }

    pub fn effective_cwd(&self, override_cwd: Option<&str>) -> PathBuf {
        let base = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        if let Some(raw) = override_cwd
            && !raw.trim().is_empty()
            && let Ok(resolved) = resolve_workspace_path(raw, &base)
            && ensure_workspace_dir_exists(&resolved)
        {
            return resolved;
        }
        let configured = self.get_settings().default_cwd;
        if !configured.trim().is_empty()
            && let Ok(resolved) = resolve_workspace_path(&configured, &base)
            && ensure_workspace_dir_exists(&resolved)
        {
            return resolved;
        }
        base
    }

    pub fn get_settings(&self) -> ToolsSettings {
        self.settings.lock().unwrap().clone()
    }

    /// Returns a sanitized view of settings safe for the browser UI (hides raw API key value).
    pub fn settings_public_json(&self) -> Value {
        let s = self.get_settings();
        let has_key = !s.search_api_key.trim().is_empty()
            || (s.search_provider == "exa" && resolve_exa_api_key(&s).is_some());
        let eff_cwd = self.effective_cwd(None);
        let mcp_path = self
            .mcp
            .global_config_write_path()
            .ok()
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        json!({
            "search_provider": s.search_provider,
            "search_url": s.search_url,
            "has_search_api_key": has_key,
            "max_tool_rounds": s.max_tool_rounds,
            "browser_persist_profile": s.browser_persist_profile,
            "default_cwd": s.default_cwd,
            "effective_cwd": eff_cwd.display().to_string(),
            "mcp_config_path": mcp_path,
            "builtin_enabled": s.builtin_enabled,
            "tools_dir": self.tools_dir.display().to_string(),
            "chromium_available": find_chromium_binary().is_some(),
        })
    }

    pub fn update_settings(&self, patch: &Value) -> Result<Value, String> {
        let mut s = self.settings.lock().unwrap();
        if let Some(p) = patch.get("search_provider").and_then(Value::as_str) {
            let clean = p.trim().to_ascii_lowercase();
            if !matches!(clean.as_str(), "exa" | "duckduckgo" | "searxng" | "brave" | "tavily") {
                return Err(format!(
                    "Unsupported search_provider '{clean}' (use exa, duckduckgo, searxng, brave, or tavily)"
                ));
            }
            s.search_provider = clean;
        }
        if let Some(u) = patch.get("search_url").and_then(Value::as_str) {
            s.search_url = u.trim().to_owned();
        }
        if let Some(k) = patch.get("search_api_key").and_then(Value::as_str) {
            // Only overwrite if explicitly non-empty or empty string passed intentionally
            s.search_api_key = k.trim().to_owned();
        }
        if let Some(r) = patch.get("max_tool_rounds").and_then(Value::as_u64) {
            // 0 = unlimited autonomous rounds (bounded by UNLIMITED_TOOL_ROUNDS_CEILING); 1..=512 = explicit cap
            s.max_tool_rounds = (r as usize).min(MAX_CONFIGURABLE_TOOL_ROUNDS);
        }
        if let Some(bp) = patch.get("browser_persist_profile").and_then(Value::as_bool) {
            s.browser_persist_profile = bp;
        }
        if let Some(cwd_raw) = patch.get("default_cwd").and_then(Value::as_str) {
            let trimmed = cwd_raw.trim();
            if trimmed.is_empty() {
                s.default_cwd.clear();
            } else {
                let base = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
                let resolved = resolve_workspace_path(trimmed, &base)?;
                if !ensure_workspace_dir_exists(&resolved) {
                    return Err(format!(
                        "Workspace directory '{}' does not exist and could not be created",
                        resolved.display()
                    ));
                }
                s.default_cwd = resolved.display().to_string();
            }
        }
        if let Some(obj) = patch.get("builtin_enabled").and_then(Value::as_object) {
            for (k, v) in obj {
                if BUILTIN_TOOL_NAMES.contains(&k.as_str())
                    && let Some(b) = v.as_bool()
                {
                    s.builtin_enabled.insert(k.clone(), b);
                }
            }
        }
        if let Ok(json_str) = serde_json::to_string_pretty(&*s) {
            let _ = std::fs::write(&self.settings_path, json_str);
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(
                    &self.settings_path,
                    std::fs::Permissions::from_mode(0o600),
                );
            }
        }
        drop(s);
        Ok(self.settings_public_json())
    }

    pub fn list_tools(&self) -> Vec<ToolDescriptor> {
        let cwd = self.effective_cwd(None);
        self.list_non_mcp_tools(Some(&cwd))
    }

    fn list_non_mcp_tools(&self, cwd: Option<&Path>) -> Vec<ToolDescriptor> {
        let settings = self.get_settings();
        let in_airig = cwd.and_then(find_airig_repo_root).is_some();
        let has_mcp = !self.mcp.list_configured_servers(cwd).is_empty();
        let mut out = builtin_tool_descriptors_for_context(&settings, in_airig, has_mcp);

        let mut custom = self.load_custom_tools_from_disk();
        custom.sort_by(|a, b| a.name.cmp(&b.name));
        for ct in custom {
            out.push(ToolDescriptor {
                name: ct.name,
                description: ct.description,
                kind: ct.kind,
                source: "custom".into(),
                enabled: ct.enabled,
                parameters: ct.parameters,
                http: ct.http,
                command: ct.command,
            });
        }
        out
    }

    /// Context-aware tool list for `cwd`, including built-in coding/intel/web/skill tools,
    /// custom tools, and `direct` (or already discovered) MCP tools.
    pub async fn list_tools_for_cwd(&self, override_cwd: Option<&str>) -> Vec<ToolDescriptor> {
        let cwd = self.effective_cwd(override_cwd);
        let mut out = self.list_non_mcp_tools(Some(&cwd));
        let mcp_tools = self.mcp.cached_or_direct_tools(Some(&cwd)).await;
        for mt in mcp_tools {
            let direct = mt.exposure == McpExposure::Direct.as_str();
            out.push(ToolDescriptor {
                name: mt.full_name,
                description: mt.description,
                kind: ToolKind::Mcp,
                source: format!("mcp:{}:{}", mt.server, mt.exposure),
                enabled: direct,
                parameters: mt.input_schema,
                http: None,
                command: None,
            });
        }
        out
    }

    pub fn openai_tool_definitions(&self, filter_names: Option<&[String]>) -> Vec<Value> {
        self.list_tools()
            .into_iter()
            .filter(|t| {
                if let Some(names) = filter_names {
                    names.iter().any(|n| n == &t.name)
                } else {
                    t.enabled
                }
            })
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    }
                })
            })
            .collect()
    }

    fn load_custom_tools_from_disk(&self) -> Vec<CustomToolDef> {
        let mut out = Vec::new();
        let Ok(rd) = std::fs::read_dir(&self.tools_dir) else {
            return out;
        };
        for entry in rd.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            if let Ok(raw) = std::fs::read_to_string(&path)
                && let Ok(def) = serde_json::from_str::<CustomToolDef>(&raw)
                && validate_custom_tool_def(&def).is_ok()
            {
                out.push(def);
            }
        }
        out
    }

    pub fn upsert_custom_tool(&self, def: CustomToolDef) -> Result<ToolDescriptor, String> {
        validate_custom_tool_def(&def)?;
        let _ = std::fs::create_dir_all(&self.tools_dir);
        let path = self.tools_dir.join(format!("{}.json", def.name));
        let json_str = serde_json::to_string_pretty(&def)
            .map_err(|e| format!("serialize tool {}: {e}", def.name))?;
        std::fs::write(&path, json_str)
            .map_err(|e| format!("write tool file {}: {e}", path.display()))?;
        Ok(ToolDescriptor {
            name: def.name,
            description: def.description,
            kind: def.kind,
            source: "custom".into(),
            enabled: def.enabled,
            parameters: def.parameters,
            http: def.http,
            command: def.command,
        })
    }

    pub fn delete_custom_tool(&self, name: &str) -> Result<bool, String> {
        if BUILTIN_TOOL_NAMES.contains(&name) {
            return Err(format!(
                "Cannot delete built-in tool '{name}'; disable it in settings instead."
            ));
        }
        if !is_valid_tool_name(name) {
            return Err(format!("Invalid tool name '{name}'"));
        }
        let path = self.tools_dir.join(format!("{name}.json"));
        if !path.exists() {
            return Ok(false);
        }
        std::fs::remove_file(&path).map_err(|e| format!("delete {}: {e}", path.display()))?;
        Ok(true)
    }

    pub async fn execute_tool(&self, name: &str, arguments: &Value) -> ToolExecutionResult {
        self.execute_tool_in_cwd(name, arguments, None).await
    }

    pub async fn execute_tool_in_cwd(
        &self,
        name: &str,
        arguments: &Value,
        override_cwd: Option<&str>,
    ) -> ToolExecutionResult {
        let clean_name = name.trim().strip_prefix("tools.").unwrap_or(name.trim());
        let cwd = self.effective_cwd(override_cwd);
        let t0 = Instant::now();
        let res = if clean_name == CODEMODE_TOOL_NAME {
            self.exec_codemode(&cwd, arguments)
                .await
                .map_err(WorkspaceToolFailure::from)
        } else {
            self.execute_non_codemode_tool(clean_name, arguments, &cwd)
                .await
        };
        let duration_ms = t0.elapsed().as_millis() as u64;
        match res {
            Ok((output, truncated, metadata)) => ToolExecutionResult {
                ok: true,
                tool: clean_name.to_owned(),
                output,
                duration_ms,
                truncated,
                error: None,
                metadata,
            },
            Err(fail) => {
                // Keep raw tool output without repeating "Tool error (bash):" prefix on shell exit codes
                let formatted = if clean_name == "bash" && fail.metadata.is_some() {
                    fail.message.clone()
                } else {
                    format!("Tool error ({clean_name}): {}", fail.message)
                };
                let is_trunc = fail
                    .metadata
                    .as_ref()
                    .and_then(|m| m.get("truncated"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                ToolExecutionResult {
                    ok: false,
                    tool: clean_name.to_owned(),
                    output: formatted,
                    duration_ms,
                    truncated: is_trunc,
                    error: Some(fail.message),
                    metadata: fail.metadata,
                }
            }
        }
    }

    async fn execute_non_codemode_tool(
        &self,
        name: &str,
        arguments: &Value,
        cwd: &Path,
    ) -> Result<(String, bool, Option<Value>), WorkspaceToolFailure> {
        match name {
            "read" => exec_read(cwd, arguments).await,
            "write" => exec_write(&self.file_locks, cwd, arguments).await,
            "edit" => exec_edit(&self.file_locks, cwd, arguments).await,
            "bash" => exec_bash(cwd, arguments).await,
            "grep" => exec_grep(cwd, arguments).await,
            "find" => exec_find(cwd, arguments).await,
            "ls" => exec_ls(cwd, arguments).await,
            "update_state" => exec_update_state(cwd, arguments).await,
            "code_intel" => self
                .exec_code_intel(cwd, arguments)
                .await
                .map_err(WorkspaceToolFailure::from),
            "subagent" => self
                .exec_subagent(cwd, arguments)
                .await
                .map_err(WorkspaceToolFailure::from),
            "inspect_trajectories" => self
                .exec_inspect_trajectories(arguments)
                .await
                .map_err(WorkspaceToolFailure::from),
            "search_rig_knowledge" => self
                .exec_search_rig_knowledge(cwd, arguments)
                .await
                .map_err(WorkspaceToolFailure::from),
            "inspect_hsaco" => self
                .exec_inspect_hsaco(cwd, arguments)
                .await
                .map_err(WorkspaceToolFailure::from),
            "web_search" => self
                .exec_web_search(arguments)
                .await
                .map_err(WorkspaceToolFailure::from),
            "web_fetch" => self
                .exec_web_fetch(arguments)
                .await
                .map_err(WorkspaceToolFailure::from),
            "web_browse" => self
                .exec_web_browse(arguments)
                .await
                .map_err(WorkspaceToolFailure::from),
            "skill" => self
                .exec_skill_in_cwd(cwd, arguments)
                .await
                .map_err(WorkspaceToolFailure::from),
            TOOL_SEARCH_TOOL_NAME => self
                .exec_tool_search(cwd, arguments)
                .await
                .map_err(WorkspaceToolFailure::from),
            LIST_MCP_RESOURCES_TOOL => self
                .mcp
                .list_resources("resources/list", "resources", arguments, Some(cwd))
                .await
                .map_err(WorkspaceToolFailure::from),
            LIST_MCP_RESOURCE_TEMPLATES_TOOL => self
                .mcp
                .list_resources(
                    "resources/templates/list",
                    "resourceTemplates",
                    arguments,
                    Some(cwd),
                )
                .await
                .map_err(WorkspaceToolFailure::from),
            READ_MCP_RESOURCE_TOOL => self
                .mcp
                .read_resource(arguments, Some(cwd))
                .await
                .map_err(WorkspaceToolFailure::from),
            _ if is_mcp_tool_name(name) => self
                .mcp
                .execute_mcp_tool(name, arguments, Some(cwd))
                .await
                .map_err(WorkspaceToolFailure::from),
            _ => {
                let custom = self
                    .load_custom_tools_from_disk()
                    .into_iter()
                    .find(|t| t.name == name);
                match custom {
                    Some(def) => match def.kind {
                        ToolKind::Http => self
                            .exec_custom_http(&def, arguments)
                            .await
                            .map_err(WorkspaceToolFailure::from),
                        ToolKind::Command => self
                            .exec_custom_command_in_cwd(&def, arguments, Some(cwd))
                            .await
                            .map_err(WorkspaceToolFailure::from),
                        ToolKind::Builtin | ToolKind::Mcp => Err(WorkspaceToolFailure::from(
                            "Invalid custom tool kind",
                        )),
                    },
                    None => Err(WorkspaceToolFailure::from(format!("Unknown tool '{name}'"))),
                }
            }
        }
    }

    async fn exec_web_search(
        &self,
        args: &Value,
    ) -> Result<(String, bool, Option<Value>), String> {
        let max_results = args
            .get("max_results")
            .or_else(|| args.get("numResults"))
            .and_then(Value::as_u64)
            .unwrap_or(6)
            .clamp(1, 12) as usize;

        if let Some(arr) = args.get("queries").and_then(Value::as_array) {
            let queries: Vec<&str> = arr
                .iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .take(5)
                .collect();
            if !queries.is_empty() && args.get("query").and_then(Value::as_str).is_none_or(|s| s.trim().is_empty()) {
                let mut sections = Vec::with_capacity(queries.len());
                let mut meta_queries = Vec::with_capacity(queries.len());
                for q in queries {
                    let single = json!({ "query": q, "max_results": max_results });
                    let (md, _, m) = self.exec_web_search_single(&single, max_results).await?;
                    sections.push(md);
                    if let Some(mv) = m {
                        meta_queries.push(mv);
                    }
                }
                return Ok((
                    sections.join("\n---\n\n"),
                    false,
                    Some(json!({ "queries": meta_queries })),
                ));
            }
        }
        self.exec_web_search_single(args, max_results).await
    }

    async fn exec_web_search_single(
        &self,
        args: &Value,
        max_results: usize,
    ) -> Result<(String, bool, Option<Value>), String> {
        let query = args
            .get("query")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or("Missing required string parameter 'query' (or non-empty 'queries' array)")?;

        let settings = self.get_settings();
        let cache_key = format!(
            "{}\0{}",
            settings.search_provider,
            query.to_ascii_lowercase()
        );
        let cached_items = {
            let mut cache = self.search_cache.lock().unwrap();
            let now = Instant::now();
            cache.retain(|_, (ts, _)| now.duration_since(*ts) < Duration::from_secs(SEARCH_CACHE_TTL_SECS));
            cache
                .get(&cache_key)
                .filter(|(_, items)| !items.is_empty())
                .map(|(_, items)| items.iter().take(max_results).cloned().collect::<Vec<_>>())
        };
        let items = if let Some(hit) = cached_items {
            hit
        } else {
            let fetched = match settings.search_provider.as_str() {
                "exa" => {
                    let api_key = resolve_exa_api_key(&settings).ok_or(
                        "search_provider is 'exa' but no API key was found (set search_api_key, EXA_API_KEY, or exaApiKey in ~/.pi/web-search.json)",
                    )?;
                    let base_url = resolve_exa_base_url(&settings);
                    let search_type = load_pi_exa_config()
                        .exa_search_type
                        .unwrap_or_else(|| "auto".into());
                    self.search_exa(&api_key, &base_url, &search_type, query, max_results)
                        .await?
                }
                "searxng" => {
                    let base = settings.search_url.trim().trim_end_matches('/');
                    if base.is_empty() {
                        return Err("search_provider is 'searxng' but search_url is empty".into());
                    }
                    self.search_searxng(base, query, max_results).await?
                }
                "brave" => {
                    if settings.search_api_key.trim().is_empty() {
                        return Err("search_provider is 'brave' but search_api_key is empty".into());
                    }
                    self.search_brave(settings.search_api_key.trim(), query, max_results)
                        .await?
                }
                "tavily" => {
                    if settings.search_api_key.trim().is_empty() {
                        return Err("search_provider is 'tavily' but search_api_key is empty".into());
                    }
                    self.search_tavily(settings.search_api_key.trim(), query, max_results)
                        .await?
                }
                _ => self.search_duckduckgo(query, max_results).await?,
            };
            if !fetched.is_empty() {
                let mut cache = self.search_cache.lock().unwrap();
                if cache.len() >= SEARCH_CACHE_MAX_ENTRIES
                    && let Some(oldest_k) = cache
                        .iter()
                        .min_by_key(|(_, (ts, _))| *ts)
                        .map(|(k, _)| k.clone())
                {
                    cache.remove(&oldest_k);
                }
                cache.insert(cache_key, (Instant::now(), fetched.clone()));
            }
            fetched
        };

        let mut md = format!("Search results for \"{query}\" ({} results):\n\n", items.len());
        if items.is_empty() {
            md.push_str("(No search results returned. Try rephrasing the query or configuring SearXNG/Brave/Tavily in Tools settings.)\n");
        } else {
            for (i, item) in items.iter().enumerate() {
                md.push_str(&format!(
                    "{}. **{}**\n   URL: {}\n",
                    i + 1,
                    item.title,
                    item.url
                ));
                if !item.snippet.is_empty() {
                    md.push_str(&format!("   {}\n", item.snippet));
                }
                md.push('\n');
            }
        }
        let meta = json!({
            "provider": settings.search_provider,
            "query": query,
            "results": items,
        });
        Ok((md, false, Some(meta)))
    }

    async fn search_duckduckgo(
        &self,
        query: &str,
        max_results: usize,
    ) -> Result<Vec<SearchResultItem>, String> {
        {
            let mut cd = self.ddg_cooldown_until.lock().unwrap();
            if let Some(until) = *cd {
                let now = Instant::now();
                if now < until {
                    let rem = until.duration_since(now).as_secs().max(1);
                    return Err(format!(
                        "DuckDuckGo web_search is temporarily rate-limited ({rem}s cooldown remaining). Do not retry DuckDuckGo web_search right now; use web_fetch on direct URLs or configure SearXNG/Brave/Tavily in Tools settings."
                    ));
                }
                *cd = None;
            }
        }

        let mut last_req = self.ddg_gate.lock().await;
        if let Some(prev) = *last_req {
            let min_gap = Duration::from_millis(DDG_MIN_SPACING_MS);
            let elapsed = prev.elapsed();
            if elapsed < min_gap {
                tokio::time::sleep(min_gap - elapsed).await;
            }
        }

        let encoded = url_encode(query);
        let html_url = format!("https://html.duckduckgo.com/html/?q={encoded}");
        let resp = self
            .http_client
            .get(&html_url)
            .header("Accept", "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8")
            .header("Accept-Language", "en-US,en;q=0.9")
            .header("Referer", "https://duckduckgo.com/")
            .send()
            .await
            .map_err(|e| format!("DuckDuckGo request failed: {e}"))?;
        *last_req = Some(Instant::now());

        let status = resp.status().as_u16();
        let body = resp
            .text()
            .await
            .map_err(|e| format!("DuckDuckGo read failed: {e}"))?;
        let mut results = parse_ddg_html_results(&body, max_results);
        let html_rate_limit = detect_ddg_rate_limit(status, &body);

        if results.is_empty() {
            // Fallback to DuckDuckGo Lite endpoint after a brief pause.
            tokio::time::sleep(Duration::from_millis(350)).await;
            let lite_url = format!("https://lite.duckduckgo.com/lite/?q={encoded}");
            let mut lite_rate_limit = None;
            if let Ok(resp2) = self
                .http_client
                .get(&lite_url)
                .header("Accept", "text/html,application/xhtml+xml")
                .header("Accept-Language", "en-US,en;q=0.9")
                .send()
                .await
            {
                *last_req = Some(Instant::now());
                let status2 = resp2.status().as_u16();
                if let Ok(body2) = resp2.text().await {
                    let lite_results = parse_ddg_lite_results(&body2, max_results);
                    if !lite_results.is_empty() {
                        results = lite_results;
                    } else {
                        lite_rate_limit = detect_ddg_rate_limit(status2, &body2);
                    }
                }
            }
            if results.is_empty()
                && let Some(reason) = html_rate_limit.or(lite_rate_limit)
            {
                *self.ddg_cooldown_until.lock().unwrap() =
                    Some(Instant::now() + Duration::from_secs(DDG_COOLDOWN_SECS));
                return Err(format!(
                    "DuckDuckGo web_search was rate-limited ({reason}). Do not keep retrying DuckDuckGo web_search; pivot to web_fetch on known URLs or configure SearXNG/Brave/Tavily in Tools settings."
                ));
            }
        }
        Ok(results)
    }

    async fn search_exa(
        &self,
        api_key: &str,
        base_url: &str,
        search_type: &str,
        query: &str,
        max_results: usize,
    ) -> Result<Vec<SearchResultItem>, String> {
        let url = format!("{}/search", base_url.trim_end_matches('/'));
        let resp = self
            .http_client
            .post(&url)
            .timeout(Duration::from_millis(EXA_TIMEOUT_MS))
            .header("x-api-key", api_key)
            .header("Accept", "application/json")
            .header("Content-Type", "application/json")
            .header("x-exa-integration", "ai-rig")
            .json(&json!({
                "query": query,
                "type": search_type,
                "numResults": max_results,
                "contents": {
                    "highlights": true
                }
            }))
            .send()
            .await
            .map_err(|e| {
                let msg = e.to_string().replace(api_key, "[REDACTED]");
                format!("Exa search request failed: {msg}")
            })?;

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            let safe = body.replace(api_key, "[REDACTED]");
            let preview: String = safe.chars().take(240).collect();
            return Err(format!("Exa returned HTTP {status}: {preview}"));
        }

        let v: Value = resp
            .json()
            .await
            .map_err(|e| format!("Exa invalid JSON: {e}"))?;
        Ok(parse_exa_search_results(&v, max_results))
    }

    async fn search_searxng(
        &self,
        base_url: &str,
        query: &str,
        max_results: usize,
    ) -> Result<Vec<SearchResultItem>, String> {
        let url = format!("{base_url}/search?q={}&format=json", url_encode(query));
        let resp = self
            .http_client
            .get(&url)
            .header("Accept", "application/json")
            .send()
            .await
            .map_err(|e| format!("SearXNG request failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("SearXNG returned HTTP {}", resp.status()));
        }
        let v: Value = resp
            .json()
            .await
            .map_err(|e| format!("SearXNG invalid JSON: {e}"))?;
        let mut out = Vec::new();
        if let Some(arr) = v.get("results").and_then(Value::as_array) {
            for item in arr.iter().take(max_results) {
                let title = item
                    .get("title")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_owned();
                let link = item
                    .get("url")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_owned();
                let snippet = item
                    .get("content")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_owned();
                if !link.is_empty() {
                    out.push(SearchResultItem {
                        title: if title.is_empty() { link.clone() } else { title },
                        url: link,
                        snippet,
                    });
                }
            }
        }
        Ok(out)
    }

    async fn search_brave(
        &self,
        api_key: &str,
        query: &str,
        max_results: usize,
    ) -> Result<Vec<SearchResultItem>, String> {
        let url = format!(
            "https://api.search.brave.com/res/v1/web/search?q={}&count={}",
            url_encode(query),
            max_results
        );
        let resp = self
            .http_client
            .get(&url)
            .header("Accept", "application/json")
            .header("X-Subscription-Token", api_key)
            .send()
            .await
            .map_err(|e| format!("Brave Search request failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("Brave Search returned HTTP {}", resp.status()));
        }
        let v: Value = resp
            .json()
            .await
            .map_err(|e| format!("Brave Search invalid JSON: {e}"))?;
        let mut out = Vec::new();
        if let Some(arr) = v.pointer("/web/results").and_then(Value::as_array) {
            for item in arr.iter().take(max_results) {
                let title = item
                    .get("title")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_owned();
                let link = item
                    .get("url")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_owned();
                let snippet = item
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_owned();
                if !link.is_empty() {
                    out.push(SearchResultItem { title, url: link, snippet });
                }
            }
        }
        Ok(out)
    }

    async fn search_tavily(
        &self,
        api_key: &str,
        query: &str,
        max_results: usize,
    ) -> Result<Vec<SearchResultItem>, String> {
        let resp = self
            .http_client
            .post("https://api.tavily.com/search")
            .json(&json!({
                "api_key": api_key,
                "query": query,
                "max_results": max_results,
            }))
            .send()
            .await
            .map_err(|e| format!("Tavily request failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("Tavily returned HTTP {}", resp.status()));
        }
        let v: Value = resp
            .json()
            .await
            .map_err(|e| format!("Tavily invalid JSON: {e}"))?;
        let mut out = Vec::new();
        if let Some(arr) = v.get("results").and_then(Value::as_array) {
            for item in arr.iter().take(max_results) {
                let title = item
                    .get("title")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_owned();
                let link = item
                    .get("url")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_owned();
                let snippet = item
                    .get("content")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_owned();
                if !link.is_empty() {
                    out.push(SearchResultItem { title, url: link, snippet });
                }
            }
        }
        Ok(out)
    }

    async fn exec_web_fetch(
        &self,
        args: &Value,
    ) -> Result<(String, bool, Option<Value>), String> {
        let render_js = args
            .get("render_js")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if let Some(arr) = args.get("urls").and_then(Value::as_array) {
            let urls: Vec<&str> = arr
                .iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .take(5)
                .collect();
            if !urls.is_empty() && args.get("url").and_then(Value::as_str).is_none_or(|s| s.trim().is_empty()) {
                let mut outs = Vec::with_capacity(urls.len());
                let mut any_trunc = false;
                for u in urls {
                    let mut single = args.clone();
                    single["url"] = Value::String(u.to_owned());
                    let res = if render_js {
                        self.exec_web_browse(&single).await
                    } else {
                        self.exec_web_fetch_http(&single).await
                    };
                    match res {
                        Ok((o, t, _)) => {
                            any_trunc |= t;
                            outs.push(o);
                        }
                        Err(e) => outs.push(format!("Error fetching {u}: {e}")),
                    }
                }
                return Ok((outs.join("\n\n---\n\n"), any_trunc, None));
            }
        }
        if render_js {
            return self.exec_web_browse(args).await;
        }
        self.exec_web_fetch_http(args).await
    }

    async fn exec_web_fetch_http(
        &self,
        args: &Value,
    ) -> Result<(String, bool, Option<Value>), String> {
        let url_str = args
            .get("url")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or("Missing required string parameter 'url'")?;
        let max_chars = args
            .get("max_chars")
            .and_then(Value::as_u64)
            .unwrap_or(16_000)
            .clamp(500, 64_000) as usize;
        let include_links = args
            .get("include_links")
            .and_then(Value::as_bool)
            .unwrap_or(true);

        let (final_url, status, content_type, raw_bytes) = self
            .fetch_http_with_ssrf_redirects(url_str, false, Duration::from_millis(DEFAULT_HTTP_TIMEOUT_MS))
            .await?;

        let text = String::from_utf8_lossy(&raw_bytes);
        let ct_lc = content_type.to_ascii_lowercase();
        let is_html = ct_lc.contains("text/html")
            || ct_lc.contains("application/xhtml")
            || text.trim_start().starts_with("<!DOCTYPE html")
            || text.trim_start().starts_with("<html");

        if is_html {
            let challenge = detect_bot_challenge(status, &text);
            let extracted = html_to_markdown(&text, &final_url, include_links);
            let (body, truncated) = truncate_str_chars(&extracted.markdown, max_chars);
            let mut out = String::new();
            if !extracted.title.is_empty() {
                out.push_str(&format!("# {}\n", extracted.title));
            }
            out.push_str(&format!("Source: {final_url} (HTTP {status})\n"));
            if let Some(ref reason) = challenge {
                out.push_str(&format!(
                    "\n> Note: Page appears gated by an anti-bot/human-verification challenge ({reason}).\n"
                ));
            }
            out.push('\n');
            out.push_str(&body);
            let meta = json!({
                "url": final_url,
                "status": status,
                "content_type": content_type,
                "title": extracted.title,
                "blocked_by_challenge": challenge.is_some(),
                "challenge_reason": challenge,
                "renderer": "http",
            });
            Ok((out, truncated, Some(meta)))
        } else {
            let (body, truncated) = truncate_str_chars(&text, max_chars);
            let out = format!("Source: {final_url} (HTTP {status}, {content_type})\n\n{body}");
            let meta = json!({
                "url": final_url,
                "status": status,
                "content_type": content_type,
                "blocked_by_challenge": false,
                "renderer": "http",
            });
            Ok((out, truncated, Some(meta)))
        }
    }

    async fn exec_skill_in_cwd(
        &self,
        cwd: &Path,
        args: &Value,
    ) -> Result<(String, bool, Option<Value>), String> {
        let name = args
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or("Missing required string parameter 'name'")?;
        let file = args.get("file").and_then(Value::as_str);
        let (content, truncated) = skills::load_skill_file_for_cwd(name, file, Some(cwd))?;
        let meta = skills::skill_metadata_for_cwd(name, Some(cwd));
        Ok((content, truncated, meta))
    }

    async fn exec_web_browse(
        &self,
        args: &Value,
    ) -> Result<(String, bool, Option<Value>), String> {
        let url_str = args
            .get("url")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or("Missing required string parameter 'url'")?;
        let wait_ms = args
            .get("wait_ms")
            .and_then(Value::as_u64)
            .unwrap_or(2500)
            .clamp(500, 20_000);
        let max_chars = args
            .get("max_chars")
            .and_then(Value::as_u64)
            .unwrap_or(20_000)
            .clamp(500, 64_000) as usize;
        let include_links = args
            .get("include_links")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let wait_for_selector = args
            .get("wait_for_selector")
            .or_else(|| args.get("selector"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let evaluate = args
            .get("evaluate")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);

        validate_url_and_ssrf(url_str, false).await?;

        let Some(chrome_bin) = find_chromium_binary() else {
            // Graceful fallback to web_fetch_http if Chromium is not installed.
            return self.exec_web_fetch_http(args).await;
        };

        let _permit = self
            .browser_sem
            .acquire()
            .await
            .map_err(|_| "browser semaphore closed")?;

        let persist_profile = self.get_settings().browser_persist_profile;
        let profile_dir = if persist_profile {
            let _ = std::fs::create_dir_all(&self.browser_profile_dir);
            Some(self.browser_profile_dir.clone())
        } else {
            None
        };

        let locale = std::env::var("AIRIG_BROWSER_LOCALE")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "pl-PL".into());
        let accept_lang = std::env::var("AIRIG_BROWSER_ACCEPT_LANG")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "pl-PL,pl,en-US,en".into());
        let window_size = std::env::var("AIRIG_BROWSER_WINDOW_SIZE")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "1440,900".into());
        let opts = StealthBrowseOptions {
            chrome_bin,
            url: url_str.to_owned(),
            wait_ms,
            wait_for_selector,
            evaluate,
            max_wait_ms: wait_ms.saturating_add(6000),
            profile_dir,
            persist_profile,
            locale,
            accept_lang,
            window_size,
        };

        let result = tokio::time::timeout(
            Duration::from_secs(45),
            tokio::task::spawn_blocking(move || crate::browser::run_stealth_browse(opts)),
        )
        .await
        .map_err(|_| "web_browse timed out after 45s waiting for stealth Chromium")?
        .map_err(|e| format!("browser task join error: {e}"))??;

        let challenge = if result.blocked_by_challenge {
            result.challenge_reason.clone()
        } else {
            detect_bot_challenge(200, &result.html)
        };
        let extracted = html_to_markdown(&result.html, &result.final_url, include_links);
        let md_trimmed = extracted.markdown.trim();
        let vis_trimmed = result.visible_text.trim();
        let mut combined_body = if md_trimmed.is_empty()
            || (vis_trimmed.len() > md_trimmed.len().saturating_mul(2) && md_trimmed.len() < 400)
        {
            if md_trimmed.is_empty() || vis_trimmed.contains(md_trimmed) {
                vis_trimmed.to_owned()
            } else {
                format!("{md_trimmed}\n\n## Rendered Visible Text\n{vis_trimmed}")
            }
        } else {
            extracted.markdown.clone()
        };
        if !result.controls.is_empty() && (md_trimmed.len() < 1200 || result.eval_output.is_some()) {
            combined_body.push_str("\n\n## Interactive DOM Controls\n");
            for ctrl in result.controls.iter().take(30) {
                combined_body.push_str("- `");
                combined_body.push_str(ctrl);
                combined_body.push_str("`\n");
            }
        }
        if let Some(ref ev) = result.eval_output {
            combined_body.push_str("\n\n## JS Evaluate Output\n");
            combined_body.push_str(ev);
            combined_body.push('\n');
        }
        let (body, truncated) = truncate_str_chars(&combined_body, max_chars);
        let title = if result.title.trim().is_empty() {
            extracted.title.clone()
        } else {
            result.title.clone()
        };

        let mut out = String::new();
        if !title.is_empty() {
            out.push_str(&format!("# {}\n", title));
        }
        out.push_str(&format!("Source (rendered via stealth Chromium/Xvfb): {url_str}\n"));
        if result.final_url != url_str && !result.final_url.is_empty() {
            out.push_str(&format!("Resolved URL: {}\n", result.final_url));
        }
        if let Some(ref reason) = challenge {
            out.push_str(&format!(
                "\n> Note: Page appears gated by an anti-bot/human-verification challenge ({reason}).\n"
            ));
        }
        out.push('\n');
        out.push_str(&body);

        let meta = json!({
            "url": url_str,
            "resolved_url": result.final_url,
            "title": title,
            "blocked_by_challenge": challenge.is_some(),
            "challenge_reason": challenge,
            "controls_count": result.controls.len(),
            "visible_text_chars": vis_trimmed.len(),
            "renderer": "stealth-chromium-xvfb",
            "persistent_profile": persist_profile,
        });
        Ok((out, truncated, Some(meta)))
    }

    async fn fetch_http_with_ssrf_redirects(
        &self,
        initial_url: &str,
        allow_private_net: bool,
        timeout: Duration,
    ) -> Result<(String, u16, String, Vec<u8>), String> {
        let mut current_url = initial_url.to_owned();
        for _hop in 0..=5 {
            validate_url_and_ssrf(&current_url, allow_private_net).await?;
            let resp = self
                .http_client
                .get(&current_url)
                .timeout(timeout)
                .header(
                    "Accept",
                    "text/html,application/xhtml+xml,application/xml;q=0.9,text/plain;q=0.8,*/*;q=0.7",
                )
                .header("Accept-Language", "en-US,en;q=0.9")
                .header("Sec-Fetch-Dest", "document")
                .header("Sec-Fetch-Mode", "navigate")
                .header("Sec-Fetch-Site", "none")
                .header("Upgrade-Insecure-Requests", "1")
                .send()
                .await
                .map_err(|e| format!("HTTP fetch failed for {current_url}: {e}"))?;

            let status = resp.status();
            if status.is_redirection()
                && let Some(loc) = resp.headers().get(reqwest::header::LOCATION)
                && let Ok(loc_str) = loc.to_str()
            {
                let base = reqwest::Url::parse(&current_url)
                    .map_err(|e| format!("invalid URL {current_url}: {e}"))?;
                let next = base
                    .join(loc_str)
                    .map_err(|e| format!("invalid redirect '{loc_str}': {e}"))?;
                current_url = next.to_string();
                continue;
            }

            let ct = resp
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("application/octet-stream")
                .to_owned();

            let mut bytes = Vec::new();
            let mut stream_resp = resp;
            while let Some(chunk) = stream_resp
                .chunk()
                .await
                .map_err(|e| format!("read response chunk: {e}"))?
            {
                let remaining = MAX_FETCH_BODY_BYTES.saturating_sub(bytes.len());
                if remaining == 0 {
                    break;
                }
                let take = chunk.len().min(remaining);
                bytes.extend_from_slice(&chunk[..take]);
            }
            return Ok((current_url, status.as_u16(), ct, bytes));
        }
        Err("Too many HTTP redirects (> 5)".into())
    }

    async fn exec_custom_http(
        &self,
        def: &CustomToolDef,
        args: &Value,
    ) -> Result<(String, bool, Option<Value>), String> {
        let cfg = def
            .http
            .as_ref()
            .ok_or("Custom HTTP tool missing 'http' configuration")?;
        let rendered_url = render_template(&cfg.url, args, true);
        validate_url_and_ssrf(&rendered_url, cfg.allow_private_net).await?;

        let method = reqwest::Method::from_bytes(cfg.method.trim().to_ascii_uppercase().as_bytes())
            .map_err(|_| format!("Invalid HTTP method '{}'", cfg.method))?;
        let timeout = Duration::from_millis(cfg.timeout_ms.clamp(500, MAX_TOOL_TIMEOUT_MS));

        let mut req = self.http_client.request(method.clone(), &rendered_url).timeout(timeout);
        for (k, v) in &cfg.headers {
            req = req.header(k.as_str(), render_template(v, args, false));
        }
        if matches!(
            method,
            reqwest::Method::POST | reqwest::Method::PUT | reqwest::Method::PATCH
        ) {
            if let Some(ref tmpl) = cfg.body_template {
                req = req.body(render_template(tmpl, args, false));
                if !cfg
                    .headers
                    .keys()
                    .any(|k| k.eq_ignore_ascii_case("content-type"))
                {
                    req = req.header("Content-Type", "application/json");
                }
            } else {
                req = req.json(args);
            }
        }

        let resp = req
            .send()
            .await
            .map_err(|e| format!("HTTP custom tool '{}' failed: {e}", def.name))?;
        let status = resp.status().as_u16();
        let bytes = resp
            .bytes()
            .await
            .map_err(|e| format!("read response: {e}"))?;
        let truncated = bytes.len() > MAX_CUSTOM_OUTPUT_BYTES;
        let slice = &bytes[..bytes.len().min(MAX_CUSTOM_OUTPUT_BYTES)];
        let text = String::from_utf8_lossy(slice).into_owned();
        let meta = json!({
            "url": rendered_url,
            "status": status,
            "kind": "http",
        });
        if status >= 400 {
            return Err(format!("HTTP {status}: {text}"));
        }
        Ok((text, truncated, Some(meta)))
    }

    async fn exec_custom_command_in_cwd(
        &self,
        def: &CustomToolDef,
        args: &Value,
        default_cwd: Option<&Path>,
    ) -> Result<(String, bool, Option<Value>), String> {
        let cfg = def
            .command
            .as_ref()
            .ok_or("Custom command tool missing 'command' configuration")?;
        let program = cfg.program.trim();
        if program.is_empty() {
            return Err("Custom command tool 'program' cannot be empty".into());
        }
        let timeout = Duration::from_millis(cfg.timeout_ms.clamp(500, MAX_TOOL_TIMEOUT_MS));
        let args_json = serde_json::to_string(args).unwrap_or_else(|_| "{}".into());

        let mut cmd = Command::new(program);
        cmd.kill_on_drop(true)
            .args(&cfg.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .env("AIRIG_TOOL_NAME", &def.name)
            .env("AIRIG_TOOL_ARGS", &args_json);

        if let Some(obj) = args.as_object() {
            for (k, v) in obj {
                let env_key: String = k
                    .chars()
                    .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .map(|c| c.to_ascii_uppercase())
                    .collect();
                if !env_key.is_empty() {
                    let val_str = match v {
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    cmd.env(format!("AIRIG_ARG_{env_key}"), val_str);
                }
            }
        }
        if let Some(ref wd) = cfg.working_dir
            && !wd.trim().is_empty()
        {
            cmd.current_dir(wd.trim());
        } else if let Some(cwd) = default_cwd
            && cwd.is_dir()
        {
            cmd.current_dir(cwd);
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn '{}': {e}", program))?;
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(args_json.as_bytes()).await;
            let _ = stdin.shutdown().await;
        }

        let output = tokio::time::timeout(timeout, child.wait_with_output())
            .await
            .map_err(|_| format!("command '{}' timed out after {}ms", program, timeout.as_millis()))?
            .map_err(|e| format!("command '{}' failed: {e}", program))?;

        let mut combined = output.stdout;
        if !output.stderr.is_empty() {
            if !combined.is_empty() && !combined.ends_with(b"\n") {
                combined.push(b'\n');
            }
            combined.extend_from_slice(b"[stderr]\n");
            combined.extend_from_slice(&output.stderr);
        }
        let truncated = combined.len() > MAX_CUSTOM_OUTPUT_BYTES;
        let slice = &combined[..combined.len().min(MAX_CUSTOM_OUTPUT_BYTES)];
        let text = String::from_utf8_lossy(slice).into_owned();
        let exit_code = output.status.code().unwrap_or(-1);
        let meta = json!({
            "program": program,
            "exit_code": exit_code,
            "kind": "command",
        });
        if !output.status.success() {
            return Err(format!("exit code {exit_code}: {text}"));
        }
        Ok((text, truncated, Some(meta)))
    }

    async fn exec_code_intel(
        &self,
        cwd: &Path,
        args: &Value,
    ) -> Result<(String, bool, Option<Value>), String> {
        let action = args
            .get("action")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("explore");
        let target = args
            .get("target")
            .or_else(|| args.get("query"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or("Missing required string parameter 'target' (or 'query')")?;

        let project_dir = match args
            .get("project_path")
            .or_else(|| args.get("projectPath"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(p) => resolve_workspace_path(p, cwd)?,
            None => cwd.to_path_buf(),
        };

        let scripts_root = find_airig_scripts_root(cwd)
            .ok_or("Could not locate AI-Rig scripts/code-intel.mjs on this host")?;
        let script_path = scripts_root.join("scripts").join("code-intel.mjs");
        if !script_path.is_file() {
            return Err(format!("Missing script {}", script_path.display()));
        }
        let node_bin = find_node_binary().ok_or("Node.js v22+ binary not found on host")?;

        let sub_cmd = match action {
            "bridge_kernel" | "bridge-kernel" => "bridge-kernel",
            "call_graph" | "call-graph" => "call-graph",
            "rg_search" => "refs",
            other => other,
        };

        let mut cli_args: Vec<String> = vec![
            "--experimental-strip-types".into(),
            script_path.display().to_string(),
            sub_cmd.into(),
            target.to_owned(),
            "--project".into(),
            project_dir.display().to_string(),
        ];

        if let Some(to_sym) = args
            .get("to_symbol")
            .or_else(|| args.get("toSymbol"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cli_args.push("--to".into());
            cli_args.push(to_sym.to_owned());
        }
        if let Some(dir) = args
            .get("direction")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cli_args.push("--direction".into());
            cli_args.push(dir.to_owned());
        }
        if let Some(depth) = args.get("depth").and_then(Value::as_u64) {
            cli_args.push("--depth".into());
            cli_args.push(depth.to_string());
        }
        if let Some(lines) = args
            .get("lines")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cli_args.push("--lines".into());
            cli_args.push(lines.to_owned());
        }
        if let Some(ff) = args
            .get("file_filter")
            .or_else(|| args.get("fileFilter"))
            .or_else(|| args.get("path_filter"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cli_args.push(if sub_cmd == "refs" { "--glob" } else { "--file" }.into());
            cli_args.push(ff.to_owned());
        }
        if let Some(ms) = args
            .get("max_symbols")
            .or_else(|| args.get("maxSymbols"))
            .and_then(Value::as_u64)
        {
            cli_args.push("--max".into());
            cli_args.push(ms.to_string());
        }

        let output = tokio::time::timeout(
            Duration::from_secs(30),
            Command::new(&node_bin)
                .args(&cli_args)
                .current_dir(&project_dir)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true)
                .output(),
        )
        .await
        .map_err(|_| "code_intel timed out after 30s".to_owned())?
        .map_err(|e| format!("spawn code-intel.mjs failed: {e}"))?;

        if !output.status.success() {
            let err = String::from_utf8_lossy(&output.stderr).trim().to_owned();
            let out = String::from_utf8_lossy(&output.stdout).trim().to_owned();
            return Err(if !err.is_empty() { err } else { out });
        }
        let raw = String::from_utf8_lossy(&output.stdout).trim().to_owned();
        let (clipped, truncated) = truncate_str_chars(&raw, 48_000);
        Ok((
            clipped,
            truncated,
            Some(json!({
                "action": sub_cmd,
                "target": target,
                "project_dir": project_dir.display().to_string(),
            })),
        ))
    }

    async fn exec_inspect_trajectories(
        &self,
        args: &Value,
    ) -> Result<(String, bool, Option<Value>), String> {
        let origin = std::env::var("AIRIG_URL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "http://127.0.0.1:8091".into());
        let origin = origin.trim_end_matches('/');
        let tid = args
            .get("trajectory_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let cmp_id = args
            .get("compare_against_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());

        if let (Some(t), Some(base)) = (tid, cmp_id) {
            let url = format!(
                "{origin}/v1/trajectories/compare?a={}&b={}",
                url_encode(base),
                url_encode(t)
            );
            if let Ok(resp) = self
                .http_client
                .get(&url)
                .timeout(Duration::from_secs(4))
                .send()
                .await
                && resp.status().is_success()
                && let Ok(v) = resp.json::<Value>().await
            {
                return Ok((
                    serde_json::to_string_pretty(&v).unwrap_or_default(),
                    false,
                    Some(json!({ "structured_content": v })),
                ));
            }
        }

        if let Some(t) = tid {
            let url = format!("{origin}/v1/trajectories/{}", url_encode(t));
            let mut traj_opt: Option<Value> = None;
            if let Ok(resp) = self
                .http_client
                .get(&url)
                .timeout(Duration::from_secs(4))
                .send()
                .await
                && resp.status().is_success()
            {
                traj_opt = resp.json::<Value>().await.ok();
            }
            if traj_opt.is_none() {
                let safe: String = t
                    .chars()
                    .map(|c| {
                        if c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-') {
                            c
                        } else {
                            '_'
                        }
                    })
                    .collect();
                let disk_fp = trajectories_cache_dir().join(format!("{safe}.json"));
                if let Ok(raw) = std::fs::read_to_string(&disk_fp) {
                    traj_opt = serde_json::from_str::<Value>(&raw).ok();
                }
            }
            let traj = traj_opt.ok_or_else(|| format!("Trajectory '{t}' not found"))?;
            let mut layers = traj
                .get("layers")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            layers.sort_by_key(|l| {
                let g = l.get("gpu_ns").and_then(Value::as_u64).unwrap_or(0);
                let n = l.get("nvme_wait_ns").and_then(Value::as_u64).unwrap_or(0);
                std::cmp::Reverse(g + n)
            });
            layers.truncate(10);
            let compact = json!({
                "summary": traj.get("summary"),
                "components": traj.get("components"),
                "bottlenecks": traj.get("bottlenecks"),
                "cores": traj.get("cores"),
                "slowest_layers": layers,
            });
            return Ok((
                serde_json::to_string_pretty(&compact).unwrap_or_default(),
                false,
                Some(json!({ "structured_content": compact })),
            ));
        }

        // Summary list + workload shapes (live HTTP with offline disk fallback)
        let mut summaries: Vec<Value> = Vec::new();
        let mut shapes: Value = Value::Null;
        if let Ok(resp) = self
            .http_client
            .get(format!("{origin}/v1/trajectories"))
            .timeout(Duration::from_secs(3))
            .send()
            .await
            && resp.status().is_success()
            && let Ok(v) = resp.json::<Value>().await
            && let Some(arr) = v.get("trajectories").and_then(Value::as_array)
        {
            summaries = arr.iter().take(15).cloned().collect();
        }
        if let Ok(resp) = self
            .http_client
            .get(format!("{origin}/v1/workload/shapes"))
            .timeout(Duration::from_secs(3))
            .send()
            .await
            && resp.status().is_success()
            && let Ok(v) = resp.json::<Value>().await
        {
            shapes = v;
        }
        if summaries.is_empty()
            && let Ok(rd) = std::fs::read_dir(trajectories_cache_dir())
        {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension().and_then(|e| e.to_str()) == Some("json")
                    && let Ok(raw) = std::fs::read_to_string(&p)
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
            summaries.truncate(15);
        }
        let payload = json!({
            "workload_shapes": shapes,
            "trajectories": summaries,
        });
        Ok((
            serde_json::to_string_pretty(&payload).unwrap_or_default(),
            false,
            Some(json!({ "structured_content": payload })),
        ))
    }

    async fn exec_search_rig_knowledge(
        &self,
        cwd: &Path,
        args: &Value,
    ) -> Result<(String, bool, Option<Value>), String> {
        let query = args
            .get("query")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or("Missing required string parameter 'query'")?;
        let repo = find_airig_repo_root(cwd)
            .or_else(|| find_airig_scripts_root(cwd))
            .ok_or("Not inside an AI-Rig repository containing knowledge/tier0_core.md")?;
        run_airig_tools_cli(&repo, &["search-knowledge", query]).await
    }

    async fn exec_inspect_hsaco(
        &self,
        cwd: &Path,
        args: &Value,
    ) -> Result<(String, bool, Option<Value>), String> {
        let repo = find_airig_repo_root(cwd)
            .or_else(|| find_airig_scripts_root(cwd))
            .ok_or("Not inside an AI-Rig repository")?;
        let mut cli: Vec<&str> = vec!["inspect-hsaco"];
        if let Some(kf) = args
            .get("kernel_filter")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cli.push("--filter");
            cli.push(kf);
        }
        if let Some(ds) = args
            .get("disassemble_symbol")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cli.push("--disasm");
            cli.push(ds);
        }
        run_airig_tools_cli(&repo, &cli).await
    }

    async fn exec_subagent(
        &self,
        cwd: &Path,
        args: &Value,
    ) -> Result<(String, bool, Option<Value>), String> {
        // Supports single `{ agent, task }`, parallel `{ tasks: [{ agent, task }] }`, or `{ chain: [{ agent, task }] }`
        let pi_bin = find_pi_binary();
        let working_state = crate::workspace_tools::read_working_state(cwd);

        let mut mode = "single";
        let mut items: Vec<(String, String, PathBuf)> = Vec::new();
        let resolve_item_cwd = |item: &Value| -> PathBuf {
            item.get("cwd")
                .and_then(Value::as_str)
                .and_then(|s| resolve_workspace_path(s, cwd).ok())
                .filter(|p| p.is_dir())
                .unwrap_or_else(|| cwd.to_path_buf())
        };

        if let Some(chain_arr) = args.get("chain").and_then(Value::as_array)
            && !chain_arr.is_empty()
        {
            mode = "chain";
            for it in chain_arr.iter().take(6) {
                let ag = it
                    .get("agent")
                    .and_then(Value::as_str)
                    .unwrap_or("scout")
                    .trim()
                    .to_owned();
                let t = it
                    .get("task")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_owned();
                if !t.is_empty() {
                    items.push((ag, t, resolve_item_cwd(it)));
                }
            }
        } else if let Some(tasks_arr) = args.get("tasks").and_then(Value::as_array)
            && !tasks_arr.is_empty()
        {
            mode = "parallel";
            for it in tasks_arr.iter().take(8) {
                let ag = it
                    .get("agent")
                    .and_then(Value::as_str)
                    .unwrap_or("scout")
                    .trim()
                    .to_owned();
                let t = it
                    .get("task")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_owned();
                if !t.is_empty() {
                    items.push((ag, t, resolve_item_cwd(it)));
                }
            }
        } else {
            let ag = args
                .get("agent")
                .and_then(Value::as_str)
                .unwrap_or("scout")
                .trim()
                .to_owned();
            let t = args
                .get("task")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("subagent requires 'task' (single), 'tasks' (parallel), or 'chain'")?
                .to_owned();
            items.push((ag, t, resolve_item_cwd(args)));
        }

        if items.is_empty() {
            return Err("No valid subagent tasks provided".into());
        }

        let origin = std::env::var("AIRIG_URL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "http://127.0.0.1:8091".into());
        let origin = origin.trim_end_matches('/').to_owned();

        // Query live AI-Rig telemetry to clamp parallel concurrency safely
        let max_conc = if mode == "parallel" {
            let mut slots_avail = 2usize;
            if let Ok(resp) = self
                .http_client
                .get(format!("{origin}/v1/status"))
                .timeout(Duration::from_millis(800))
                .send()
                .await
                && resp.status().is_success()
                && let Ok(st) = resp.json::<Value>().await
            {
                let max_slots = st
                    .pointer("/scheduler/max_active_slots")
                    .and_then(Value::as_u64)
                    .unwrap_or(4) as usize;
                let busy = st
                    .pointer("/scheduler/active_decode_slots")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as usize;
                let max_recr = st
                    .pointer("/scheduler/max_recr_slots")
                    .and_then(Value::as_u64)
                    .unwrap_or(4) as usize;
                slots_avail = max_slots
                    .saturating_sub(busy)
                    .min(max_recr.saturating_sub(1).max(1))
                    .clamp(1, 4);
            }
            slots_avail.min(items.len())
        } else {
            1
        };

        let mut results: Vec<(String, bool, String)> = Vec::with_capacity(items.len());
        if mode == "chain" || max_conc <= 1 {
            let mut prev_out = String::new();
            for (agent_name, task_raw, item_cwd) in items {
                let prompt_task = if mode == "chain" && !prev_out.is_empty() {
                    task_raw.replace("{previous}", &prev_out)
                } else {
                    task_raw
                };
                let (ok, text) = run_one_subagent_child(
                    &self.http_client,
                    pi_bin.as_deref(),
                    &origin,
                    &agent_name,
                    &prompt_task,
                    working_state.as_deref(),
                    &item_cwd,
                )
                .await;
                if mode == "chain" {
                    prev_out = text.clone();
                }
                let stop = mode == "chain" && !ok;
                results.push((agent_name, ok, text));
                if stop {
                    break;
                }
            }
        } else {
            let sem = Arc::new(Semaphore::new(max_conc));
            let mut handles = Vec::with_capacity(items.len());
            for (agent_name, task_raw, item_cwd) in items {
                let sem_c = Arc::clone(&sem);
                let client_c = self.http_client.clone();
                let pi_c = pi_bin.clone();
                let orig_c = origin.clone();
                let ws_c = working_state.clone();
                handles.push(tokio::spawn(async move {
                    let _permit = sem_c.acquire().await;
                    let (ok, text) = run_one_subagent_child(
                        &client_c,
                        pi_c.as_deref(),
                        &orig_c,
                        &agent_name,
                        &task_raw,
                        ws_c.as_deref(),
                        &item_cwd,
                    )
                    .await;
                    (agent_name, ok, text)
                }));
            }
            for h in handles {
                if let Ok(r) = h.await {
                    results.push(r);
                }
            }
        }

        let ok_count = results.iter().filter(|(_, ok, _)| *ok).count();
        let mut formatted = Vec::with_capacity(results.len() + 1);
        if results.len() > 1 {
            formatted.push(format!(
                "Subagent {mode}: {ok_count}/{} succeeded (concurrency={max_conc})",
                results.len()
            ));
        }
        for (idx, (ag, ok, body)) in results.iter().enumerate() {
            let status = if *ok { "ok" } else { "failed" };
            formatted.push(format!("### [{status}] #{}: {ag}\n{body}", idx + 1));
        }
        let all_ok = ok_count == results.len();
        let joined = formatted.join("\n\n");
        if !all_ok && ok_count == 0 {
            return Err(joined);
        }
        Ok((
            joined,
            false,
            Some(json!({
                "mode": mode,
                "succeeded": ok_count,
                "total": results.len(),
                "concurrency": max_conc,
            })),
        ))
    }

    async fn exec_tool_search(
        &self,
        cwd: &Path,
        args: &Value,
    ) -> Result<(String, bool, Option<Value>), String> {
        let query = args
            .get("query")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or("Missing required string parameter 'query'")?;
        let limit = args
            .get("limit")
            .and_then(Value::as_u64)
            .unwrap_or(8)
            .clamp(1, 24) as usize;

        let mcp_tools = self.mcp.discover_all_tools(Some(cwd)).await;
        let non_mcp = self.list_non_mcp_tools(Some(cwd));

        let mut docs: Vec<SearchableToolDoc> = Vec::with_capacity(mcp_tools.len() + non_mcp.len());
        for mt in &mcp_tools {
            docs.push(SearchableToolDoc {
                name: mt.full_name.clone(),
                server: Some(mt.server.clone()),
                exposure: mt.exposure.clone(),
                description: mt.description.clone(),
                parameters: mt.input_schema.clone(),
            });
        }
        for bt in &non_mcp {
            if bt.enabled && bt.name != TOOL_SEARCH_TOOL_NAME {
                docs.push(SearchableToolDoc {
                    name: bt.name.clone(),
                    server: None,
                    exposure: "direct".into(),
                    description: bt.description.clone(),
                    parameters: bt.parameters.clone(),
                });
            }
        }

        let matches = rank_tools_bm25(&docs, query, limit);
        if matches.is_empty() {
            return Ok((
                format!("No matching tools found for \"{query}\"."),
                false,
                Some(json!({
                    "query": query,
                    "loaded": [],
                    "loaded_definitions": [],
                    "matches": [],
                })),
            ));
        }

        let mut md = format!(
            "Loaded {} matching tool(s) for \"{query}\" (now callable directly):\n\n",
            matches.len()
        );
        let mut loaded_names: Vec<String> = Vec::with_capacity(matches.len());
        let mut loaded_defs: Vec<Value> = Vec::with_capacity(matches.len());
        let mut match_summaries: Vec<Value> = Vec::with_capacity(matches.len());

        for (idx, m) in matches.iter().enumerate() {
            let srv_note = m
                .server
                .as_deref()
                .map(|s| format!(" [MCP: {s}]"))
                .unwrap_or_default();
            let props: Vec<String> = m
                .parameters
                .get("properties")
                .and_then(Value::as_object)
                .map(|obj| obj.keys().cloned().collect())
                .unwrap_or_default();
            let args_hint = if props.is_empty() {
                "{}".to_owned()
            } else {
                format!("{{{}}}", props.join(", "))
            };
            md.push_str(&format!(
                "{}. `{}`{} — {}\n   Parameters: `{}`\n",
                idx + 1,
                m.name,
                srv_note,
                m.description,
                args_hint
            ));
            loaded_names.push(m.name.clone());
            loaded_defs.push(json!({
                "type": "function",
                "function": {
                    "name": m.name,
                    "description": m.description,
                    "parameters": m.parameters,
                }
            }));
            match_summaries.push(json!({
                "name": m.name,
                "server": m.server,
                "exposure": m.exposure,
                "description": m.description,
            }));
        }

        Ok((
            md,
            false,
            Some(json!({
                "query": query,
                "loaded": loaded_names,
                "loaded_definitions": loaded_defs,
                "matches": match_summaries,
            })),
        ))
    }

    async fn exec_codemode(
        &self,
        cwd: &Path,
        args: &Value,
    ) -> Result<(String, bool, Option<Value>), String> {
        let code = args
            .get("code")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or("Missing required string parameter 'code'")?;

        let scripts_root = find_airig_scripts_root(cwd)
            .ok_or("Could not locate AI-Rig scripts/codemode-runner.mjs on host")?;
        let runner_script = scripts_root.join("scripts").join("codemode-runner.mjs");
        if !runner_script.is_file() {
            return Err(format!("Missing runner script {}", runner_script.display()));
        }
        let node_bin = find_node_binary().ok_or("Node.js v22+ binary not found on host")?;

        // Build full callable tool catalog (built-in + custom + all discovered MCP tools)
        let non_mcp = self.list_non_mcp_tools(Some(cwd));
        let mcp_tools = self.mcp.discover_all_tools(Some(cwd)).await;
        let mut all_tools_json: Vec<Value> = Vec::with_capacity(non_mcp.len() + mcp_tools.len());
        for bt in non_mcp {
            if bt.enabled && bt.name != CODEMODE_TOOL_NAME {
                all_tools_json.push(json!({
                    "name": bt.name,
                    "server": Value::Null,
                    "exposure": "direct",
                    "description": bt.description,
                    "parameters": bt.parameters,
                }));
            }
        }
        for mt in mcp_tools {
            all_tools_json.push(json!({
                "name": mt.full_name,
                "server": mt.server,
                "exposure": mt.exposure,
                "description": mt.description,
                "parameters": mt.input_schema,
            }));
        }

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .map_err(|e| format!("bind codemode callback socket: {e}"))?;
        let addr = listener
            .local_addr()
            .map_err(|e| format!("codemode socket addr: {e}"))?;
        let rand_bytes: [u8; 16] = rand::random();
        let token: String = rand_bytes.iter().map(|b| format!("{b:02x}")).collect();

        crate::workspace_tools::ensure_pi_gitignore(cwd);
        let store_path = cwd
            .join(".pi")
            .join("scratch")
            .join("codemode-store.json");

        let runner_input = json!({
            "code": code,
            "callbackUrl": format!("http://{addr}/call"),
            "token": token,
            "cwd": cwd.display().to_string(),
            "storePath": store_path.display().to_string(),
            "allTools": all_tools_json,
        });
        let runner_stdin = serde_json::to_vec(&runner_input).map_err(|e| e.to_string())?;

        let mut child = Command::new(&node_bin)
            .arg(&runner_script)
            .current_dir(cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| format!("spawn codemode runner: {e}"))?;

        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(&runner_stdin).await;
            let _ = stdin.shutdown().await;
        }
        let mut child_stdout = child.stdout.take();
        let mut child_stderr = child.stderr.take();
        let out_task = tokio::spawn(async move {
            let mut b = Vec::new();
            if let Some(ref mut s) = child_stdout {
                let _ = s.read_to_end(&mut b).await;
            }
            b
        });
        let err_task = tokio::spawn(async move {
            let mut b = Vec::new();
            if let Some(ref mut s) = child_stderr {
                let _ = s.read_to_end(&mut b).await;
            }
            b
        });

        let deadline = tokio::time::Instant::now() + Duration::from_secs(90);
        loop {
            tokio::select! {
                _ = tokio::time::sleep_until(deadline) => {
                    let _ = child.kill().await;
                    return Err("codemode script timed out after 90s".into());
                }
                status_res = child.wait() => {
                    let _ = status_res.map_err(|e| format!("codemode wait error: {e}"))?;
                    break;
                }
                accept_res = listener.accept() => {
                    if let Ok((mut sock, _)) = accept_res {
                        let _ = self.handle_codemode_callback_conn(&mut sock, &token, cwd).await;
                    }
                }
            }
        }

        let stdout_bytes = out_task.await.unwrap_or_default();
        let stderr_bytes = err_task.await.unwrap_or_default();
        let parsed: Value = serde_json::from_slice(&stdout_bytes).map_err(|_| {
            let err_txt = String::from_utf8_lossy(&stderr_bytes);
            let out_txt = String::from_utf8_lossy(&stdout_bytes);
            format!("codemode runner exited without JSON response: {err_txt} {out_txt}")
        })?;

        let ok = parsed.get("ok").and_then(Value::as_bool).unwrap_or(false);
        let raw_out = parsed
            .get("output")
            .and_then(Value::as_str)
            .unwrap_or("Script completed")
            .to_owned();
        let calls = parsed.get("calls").cloned().unwrap_or_else(|| json!([]));
        let (clipped, truncated) = truncate_str_chars(&raw_out, 32_000);
        if !ok {
            return Err(clipped);
        }
        Ok((clipped, truncated, Some(json!({ "calls": calls }))))
    }

    async fn handle_codemode_callback_conn(
        &self,
        sock: &mut tokio::net::TcpStream,
        expected_token: &str,
        default_cwd: &Path,
    ) -> Result<(), String> {
        let mut buf = Vec::with_capacity(4096);
        let mut tmp = [0u8; 4096];
        let header_end;
        let content_len;
        loop {
            let n = sock
                .read(&mut tmp)
                .await
                .map_err(|e| format!("read callback socket: {e}"))?;
            if n == 0 {
                return Err("eof".into());
            }
            buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                header_end = pos + 4;
                let hdr_str = String::from_utf8_lossy(&buf[..pos]);
                let mut auth_ok = false;
                let mut clen = 0usize;
                for line in hdr_str.lines() {
                    if let Some((k, v)) = line.split_once(':') {
                        if k.trim().eq_ignore_ascii_case("authorization")
                            && v.trim() == format!("Bearer {expected_token}")
                        {
                            auth_ok = true;
                        } else if k.trim().eq_ignore_ascii_case("content-length") {
                            clen = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
                if !auth_ok {
                    let _ = sock
                        .write_all(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 2\r\n\r\n{}")
                        .await;
                    return Err("unauthorized".into());
                }
                content_len = clen;
                break;
            }
            if buf.len() > 64 * 1024 {
                return Err("header too large".into());
            }
        }
        while buf.len() < header_end + content_len {
            let n = sock
                .read(&mut tmp)
                .await
                .map_err(|e| format!("read body: {e}"))?;
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&tmp[..n]);
        }
        let body = &buf[header_end..(header_end + content_len).min(buf.len())];
        let req: Value = serde_json::from_slice(body).unwrap_or_else(|_| json!({}));
        let tname = req
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .strip_prefix("tools.")
            .unwrap_or_else(|| req.get("name").and_then(Value::as_str).unwrap_or("").trim());
        let targs = req.get("arguments").cloned().unwrap_or_else(|| json!({}));
        let call_cwd = req
            .get("cwd")
            .and_then(Value::as_str)
            .and_then(|s| resolve_workspace_path(s, default_cwd).ok())
            .filter(|p| p.is_dir())
            .unwrap_or_else(|| default_cwd.to_path_buf());

        let t0 = Instant::now();
        let exec_res = if tname == CODEMODE_TOOL_NAME || tname.is_empty() {
            Err(WorkspaceToolFailure::from("Nested codemode calls are not allowed"))
        } else {
            self.execute_non_codemode_tool(tname, &targs, &call_cwd).await
        };
        let duration_ms = t0.elapsed().as_millis() as u64;
        let resp_obj = match exec_res {
            Ok((output, truncated, metadata)) => ToolExecutionResult {
                ok: true,
                tool: tname.to_owned(),
                output,
                duration_ms,
                truncated,
                error: None,
                metadata,
            },
            Err(fail) => ToolExecutionResult {
                ok: false,
                tool: tname.to_owned(),
                output: fail.message.clone(),
                duration_ms,
                truncated: false,
                error: Some(fail.message),
                metadata: fail.metadata,
            },
        };
        let resp_bytes = serde_json::to_vec(&resp_obj).unwrap_or_else(|_| b"{}".to_vec());
        let http_hdr = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            resp_bytes.len()
        );
        let _ = sock.write_all(http_hdr.as_bytes()).await;
        let _ = sock.write_all(&resp_bytes).await;
        let _ = sock.flush().await;
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SearchResultItem {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

pub fn find_airig_repo_root(start_cwd: &Path) -> Option<PathBuf> {
    let mut cur = normalize_lexical_path(start_cwd);
    loop {
        if cur.join("scripts").join("airig-tools.mjs").is_file()
            && cur.join("knowledge").join("tier0_core.md").is_file()
        {
            return Some(cur);
        }
        if !cur.pop() {
            return None;
        }
    }
}

fn find_airig_scripts_root(start_cwd: &Path) -> Option<PathBuf> {
    let repo_root = find_airig_repo_root(start_cwd);
    let explicit = std::env::var("AIRIG_REPO_ROOT")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(|s| PathBuf::from(s.trim()));
    let compile_root = normalize_lexical_path(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."));
    let home_root = std::env::var("HOME")
        .ok()
        .map(|h| PathBuf::from(h).join("projects").join("ai-rig"));
    let candidates: Vec<&PathBuf> = repo_root
        .iter()
        .chain(explicit.iter())
        .chain(std::iter::once(&compile_root))
        .chain(home_root.iter())
        .collect();
    for cand in &candidates {
        if cand.join("scripts").join("code-intel.mjs").is_file()
            && cand.join("autopilot").join("node_modules").is_dir()
        {
            return Some((*cand).clone());
        }
    }
    if let Some(r) = repo_root {
        return Some(r);
    }
    if let Some(p) = explicit {
        if p.join("scripts").join("code-intel.mjs").is_file() {
            return Some(p);
        }
    }
    if compile_root.join("scripts").join("code-intel.mjs").is_file() {
        return Some(compile_root);
    }
    if let Some(p) = home_root {
        if p.join("scripts").join("code-intel.mjs").is_file() {
            return Some(p);
        }
    }
    None
}

fn find_node_binary() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("AIRIG_NODE_BIN")
        && !explicit.trim().is_empty()
    {
        let p = PathBuf::from(explicit.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let nvm_dir = PathBuf::from(&home).join(".nvm/versions/node");
        if let Ok(rd) = std::fs::read_dir(&nvm_dir) {
            let mut candidates: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path().join("bin").join("node"))
                .filter(|p| p.is_file())
                .collect();
            candidates.sort();
            if let Some(best) = candidates.pop() {
                return Some(best);
            }
        }
    }
    if let Ok(path_env) = std::env::var("PATH") {
        for seg in path_env.split(':') {
            let cand = Path::new(seg).join("node");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    for cand in ["/usr/local/bin/node", "/usr/bin/node"] {
        let p = PathBuf::from(cand);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn find_pi_binary() -> Option<PathBuf> {
    if let Ok(home) = std::env::var("HOME") {
        for rel in [".local/bin/pi", ".pi/agent/bin/pi"] {
            let p = PathBuf::from(&home).join(rel);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    if let Ok(path_env) = std::env::var("PATH") {
        for seg in path_env.split(':') {
            let cand = Path::new(seg).join("pi");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

fn trajectories_cache_dir() -> PathBuf {
    std::env::var("AIRIG_TRAJECTORY_DIR")
        .or_else(|_| std::env::var("AIRIG_TRACE_DIR"))
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| resolve_cache_home().join("trajectories"))
}

async fn run_airig_tools_cli(
    repo_root: &Path,
    sub_args: &[&str],
) -> Result<(String, bool, Option<Value>), String> {
    let node_bin = find_node_binary().ok_or("Node.js v22+ binary not found on host")?;
    let script = repo_root.join("scripts").join("airig-tools.mjs");
    if !script.is_file() {
        return Err(format!("Missing {}", script.display()));
    }
    let output = tokio::time::timeout(
        Duration::from_secs(30),
        Command::new(&node_bin)
            .arg("--experimental-strip-types")
            .arg(&script)
            .args(sub_args)
            .current_dir(repo_root)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .output(),
    )
    .await
    .map_err(|_| "airig-tools.mjs timed out after 30s".to_owned())?
    .map_err(|e| format!("spawn airig-tools.mjs failed: {e}"))?;

    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        let out = String::from_utf8_lossy(&output.stdout).trim().to_owned();
        return Err(if !err.is_empty() { err } else { out });
    }
    let raw = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    let (clipped, truncated) = truncate_str_chars(&raw, 48_000);
    Ok((clipped, truncated, None))
}

async fn run_one_subagent_child(
    http_client: &reqwest::Client,
    pi_bin: Option<&Path>,
    origin: &str,
    agent_name: &str,
    task: &str,
    working_state: Option<&str>,
    cwd: &Path,
) -> (bool, String) {
    let rand_id: u64 = rand::random();
    let sub_session_id = format!("sub-{agent_name}-{rand_id:016x}");
    let full_prompt = match working_state {
        Some(ws) if !ws.is_empty() => {
            format!("<parent-working-state>\n{ws}\n</parent-working-state>\n\n## Subagent Task ({agent_name})\n{task}")
        }
        _ => format!("## Subagent Task ({agent_name})\n{task}"),
    };

    let result = if let Some(pi) = pi_bin {
        let tools_flag = match agent_name {
            "scout" | "reviewer" | "analyst" => "read,grep,find,ls,code_intel",
            "researcher" => "web_search,web_fetch,web_browse,read,grep",
            _ => "read,write,edit,bash,grep,find,ls,code_intel,web_search,web_fetch",
        };
        let subagent_timeout_secs = std::env::var("AIRIG_SUBAGENT_TIMEOUT_SECS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .filter(|&n| n >= 30)
            .unwrap_or(DEFAULT_SUBAGENT_TIMEOUT_SECS);
        let child_res = tokio::time::timeout(
            Duration::from_secs(subagent_timeout_secs),
            Command::new(pi)
                .args([
                    "--mode",
                    "text",
                    "-p",
                    "--no-session",
                    "--no-mcp",
                    "--tools",
                    tools_flag,
                    &full_prompt,
                ])
                .current_dir(cwd)
                .env("PI_AIRIG_SUBAGENT", "1")
                .env("PI_AIRIG_SESSION_ID", &sub_session_id)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true)
                .output(),
        )
        .await;
        match child_res {
            Ok(Ok(out)) if out.status.success() => {
                let txt = String::from_utf8_lossy(&out.stdout).trim().to_owned();
                let (clipped, _) = truncate_str_chars(&txt, 16_000);
                (true, if clipped.is_empty() { "(no output)".into() } else { clipped })
            }
            Ok(Ok(out)) => {
                let err = String::from_utf8_lossy(&out.stderr).trim().to_owned();
                let txt = String::from_utf8_lossy(&out.stdout).trim().to_owned();
                (false, if !err.is_empty() { err } else { txt })
            }
            Ok(Err(e)) => (false, format!("spawn pi subagent failed: {e}")),
            Err(_) => (false, format!("subagent timed out after {subagent_timeout_secs}s")),
        }
    } else {
        // Fallback: direct ephemeral completion on AI-Rig gateway
        let resp = http_client
            .post(format!("{origin}/v1/chat/completions"))
            .timeout(Duration::from_secs(90))
            .json(&json!({
                "model": "default",
                "ephemeral": true,
                "reasoning_effort": "low",
                "max_tokens": 1536,
                "messages": [
                    {
                        "role": "system",
                        "content": format!("You are the '{agent_name}' subagent. Provide a concise, verified technical answer in ASD-STE100 style.")
                    },
                    {
                        "role": "user",
                        "content": full_prompt
                    }
                ]
            }))
            .send()
            .await;
        match resp {
            Ok(r) if r.status().is_success() => {
                let v = r.json::<Value>().await.unwrap_or_default();
                let content = v
                    .pointer("/choices/0/message/content")
                    .and_then(Value::as_str)
                    .unwrap_or("(no output)")
                    .trim()
                    .to_owned();
                (true, content)
            }
            Ok(r) => (false, format!("HTTP {} from subagent completion", r.status())),
            Err(e) => (false, format!("subagent completion failed: {e}")),
        }
    };

    // Release isolated subagent KV + recurrent slot immediately
    let _ = http_client
        .post(format!("{origin}/v1/swarm/release"))
        .timeout(Duration::from_secs(2))
        .json(&json!({ "session_id": sub_session_id }))
        .send()
        .await;

    result
}

fn builtin_tool_descriptors_for_context(
    settings: &ToolsSettings,
    in_airig_repo: bool,
    has_mcp_servers: bool,
) -> Vec<ToolDescriptor> {
    let is_on = |name: &str| settings.builtin_enabled.get(name).copied().unwrap_or(true);
    let mut out = workspace_tool_descriptors(is_on);

    out.push(ToolDescriptor {
        name: "code_intel".into(),
        description: "Universal Tree-sitter AST & static Call-Graph code intelligence across 33+ languages (Rust, C/C++, HIP/CUDA, TypeScript/JS, Python, Go, Java, Kotlin, Swift, Zig, Bash, etc.) with zero daemon. Use `explore` for AST symbol definitions + callers/callees, `call_graph` for multi-hop call trees & shortest paths (`fnA -> fnB`), `ast` for syntax trees, `symbols` to search declarations, `outline` for file outlines, `refs` for ripgrep references, or `bridge_kernel` for AI-Rig Rust<->HIP<->HSACO bridges.".into(),
        kind: ToolKind::Builtin,
        source: "builtin".into(),
        enabled: is_on("code_intel"),
        parameters: json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["explore", "call_graph", "ast", "symbols", "outline", "refs", "bridge_kernel"],
                    "description": "Code intelligence operation to perform."
                },
                "target": {
                    "type": "string",
                    "description": "Symbol names (`explore`/`symbols`), function or `caller -> callee` (`call_graph`), file path (`ast`/`outline`), regex (`refs`), or HIP kernel substring (`bridge_kernel`)."
                },
                "to_symbol": {
                    "type": "string",
                    "description": "Optional destination symbol for `call_graph` shortest path BFS."
                },
                "direction": {
                    "type": "string",
                    "enum": ["both", "callers", "callees"],
                    "description": "Traversal direction for `call_graph` (default 'both')."
                },
                "depth": {
                    "type": "integer",
                    "description": "Traversal depth for `call_graph` (1..5, default 2) or `ast` (default 6)."
                },
                "lines": {
                    "type": "string",
                    "description": "Optional line range `start-end` (e.g. `50-120`) for `ast`."
                },
                "file_filter": {
                    "type": "string",
                    "description": "Optional file path substring (`explore`/`symbols`/`call_graph`) or glob (`refs`)."
                },
                "project_path": {
                    "type": "string",
                    "description": "Optional target repository/directory path (defaults to workspace cwd)."
                }
            },
            "required": ["action", "target"]
        }),
        http: None,
        command: None,
    });

    out.push(ToolDescriptor {
        name: "subagent".into(),
        description: "Delegate isolated subtasks to telemetry-budgeted subagents (`scout`, `analyst`, `reviewer`, `worker`, `researcher`, `runner`, `mcp-analyst`) in single (`agent` + `task`), parallel (`tasks` array), or sequential (`chain` array with `{previous}`) mode. Automatically shares `.pi/state.md` and releases KV sessions on completion.".into(),
        kind: ToolKind::Builtin,
        source: "builtin".into(),
        enabled: is_on("subagent"),
        parameters: json!({
            "type": "object",
            "properties": {
                "agent": {
                    "type": "string",
                    "description": "Agent role for single mode (`scout`, `analyst`, `reviewer`, `worker`, `researcher`, `runner`)."
                },
                "task": {
                    "type": "string",
                    "description": "Self-contained task prompt for single mode."
                },
                "tasks": {
                    "type": "array",
                    "description": "Parallel subagent tasks (up to 8, auto-clamped to free AI-Rig KV/decode slots).",
                    "items": {
                        "type": "object",
                        "properties": {
                            "agent": { "type": "string" },
                            "task": { "type": "string" },
                            "cwd": { "type": "string" }
                        },
                        "required": ["agent", "task"]
                    }
                },
                "chain": {
                    "type": "array",
                    "description": "Sequential pipeline tasks where `{previous}` expands to prior step output.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "agent": { "type": "string" },
                            "task": { "type": "string" },
                            "cwd": { "type": "string" }
                        },
                        "required": ["agent", "task"]
                    }
                }
            },
            "required": []
        }),
        http: None,
        command: None,
    });

    if in_airig_repo {
        out.push(ToolDescriptor {
            name: "inspect_trajectories".into(),
            description: "Fetch recent 6-lane profiled AI-Rig hardware trajectories (SOL%, critical lane, bottlenecks, quant integrity) or inspect/compare specific trajectory IDs.".into(),
            kind: ToolKind::Builtin,
            source: "builtin".into(),
            enabled: is_on("inspect_trajectories"),
            parameters: json!({
                "type": "object",
                "properties": {
                    "trajectory_id": {
                        "type": "string",
                        "description": "Optional specific trajectory ID to inspect in detail."
                    },
                    "compare_against_id": {
                        "type": "string",
                        "description": "Optional baseline trajectory ID to diff against `trajectory_id`."
                    }
                },
                "required": []
            }),
            http: None,
            command: None,
        });
        out.push(ToolDescriptor {
            name: "search_rig_knowledge".into(),
            description: "Search RDNA4 gfx1201, Zen 4 AVX-512, and DeepSeek-V4.1 H-AREX/GTT/io_uring silicon playbooks, official ISA audits, and past experiments.jsonl (including REJECTED_* dead-end warnings).".into(),
            kind: ToolKind::Builtin,
            source: "builtin".into(),
            enabled: is_on("search_rig_knowledge"),
            parameters: json!({
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Keywords, kernel name, bottleneck code, or subsystem."
                    }
                },
                "required": ["query"]
            }),
            http: None,
            command: None,
        });
        out.push(ToolDescriptor {
            name: "inspect_hsaco".into(),
            description: "GPU-free static analysis of compiled `gfx1201_ops.hsaco`: VGPR/SGPR counts, static LDS bytes (<= 16,384 B rule), scratch spills, occupancy, or RDNA4 ISA disassembly.".into(),
            kind: ToolKind::Builtin,
            source: "builtin".into(),
            enabled: is_on("inspect_hsaco"),
            parameters: json!({
                "type": "object",
                "properties": {
                    "kernel_filter": {
                        "type": "string",
                        "description": "Optional kernel name substring filter."
                    },
                    "disassemble_symbol": {
                        "type": "string",
                        "description": "Optional exact kernel symbol to disassemble."
                    }
                },
                "required": []
            }),
            http: None,
            command: None,
        });
    }

    out.extend([
        ToolDescriptor {
            name: "web_search".into(),
            description: "Search the web for up-to-date information, documentation, news, or facts. Supports a single `query` or batch `queries` array and returns titles, URLs, and snippets.".into(),
            kind: ToolKind::Builtin,
            source: "builtin".into(),
            enabled: is_on("web_search"),
            parameters: json!({
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query."
                    },
                    "queries": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional batch of up to 5 search queries."
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results per query (1-12, default 6)."
                    }
                },
                "required": []
            }),
            http: None,
            command: None,
        },
        ToolDescriptor {
            name: "web_fetch".into(),
            description: "Fetch one or more web pages or HTTP resources (`url` or `urls`) and extract clean readable Markdown text. Set render_js=true or use web_browse for JS-heavy or bot-protected sites.".into(),
            kind: ToolKind::Builtin,
            source: "builtin".into(),
            enabled: is_on("web_fetch"),
            parameters: json!({
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The http:// or https:// URL to fetch."
                    },
                    "urls": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional batch of up to 5 URLs to fetch."
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "Maximum characters to return (500-64000, default 16000)."
                    },
                    "include_links": {
                        "type": "boolean",
                        "description": "Keep inline markdown hyperlinks (default true)."
                    },
                    "render_js": {
                        "type": "boolean",
                        "description": "Render with stealth Chromium/Xvfb for JavaScript-driven pages (default false)."
                    }
                },
                "required": []
            }),
            http: None,
            command: None,
        },
        ToolDescriptor {
            name: "web_browse".into(),
            description: "Built-in anti-bot stealth browser: open a URL in a real non-headless desktop Chromium session under Xvfb (bypasses Cloudflare, DataDome, and Turnstile headless detection; supports JS SPA hydration, recursive Web Component Shadow-DOM text and form-controls extraction, live CDP `evaluate`, and isolated Snap-safe profiles). Always prefer `web_browse` over manual Xvfb/Chromium scripts in `bash`.".into(),
            kind: ToolKind::Builtin,
            source: "builtin".into(),
            enabled: is_on("web_browse"),
            parameters: json!({
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The http:// or https:// URL to open in Chromium."
                    },
                    "wait_ms": {
                        "type": "integer",
                        "description": "Milliseconds to allow JS/SPA rendering to hydrate (500-20000, default 2500; use 5000-8000 for heavy SPAs)."
                    },
                    "wait_for_selector": {
                        "type": "string",
                        "description": "Optional CSS selector to wait for before extracting DOM (e.g. 'input[type=password]' or '.login-form')."
                    },
                    "evaluate": {
                        "type": "string",
                        "description": "Optional JavaScript expression evaluated in the live page via CDP after hydration (e.g. inspecting SPA state or DOM fields)."
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "Maximum characters to return (500-64000, default 20000)."
                    },
                    "include_links": {
                        "type": "boolean",
                        "description": "Keep inline markdown hyperlinks (default true)."
                    }
                },
                "required": ["url"]
            }),
            http: None,
            command: None,
        },
        ToolDescriptor {
            name: "skill".into(),
            description: "Load an Agent Skill's instructions or supporting file. Use when a task matches an available skill from <available_skills>; call with the skill name to read its SKILL.md before acting, or pass a relative `file` path to read a bundled reference or script.".into(),
            kind: ToolKind::Builtin,
            source: "builtin".into(),
            enabled: is_on("skill"),
            parameters: skills::skill_tool_descriptor(),
            http: None,
            command: None,
        },
    ]);

    out.extend(mcp_orchestration_tool_descriptors(is_on, has_mcp_servers));
    out
}

/// Ensure an explicit workspace `cwd` exists when its parent/ancestor is a normal user/temp
/// directory (for example `/path/to/projects/new_app` where `/path/to/projects` already exists),
/// so starting a conversation in a brand-new project directory creates the workspace instead of
/// silently falling back to `airig-serve`'s own process directory.
fn ensure_workspace_dir_exists(path: &Path) -> bool {
    if path.is_dir() {
        return true;
    }
    if path.exists() {
        return false;
    }
    let s = path.to_string_lossy();
    if s.starts_with("/proc") || s.starts_with("/sys") || s.starts_with("/dev") {
        return false;
    }
    let ancestor_ok = path
        .parent()
        .is_some_and(|p| p.is_dir() || p.parent().is_some_and(Path::is_dir));
    if !ancestor_ok {
        return false;
    }
    std::fs::create_dir_all(path).is_ok() && path.is_dir()
}

pub fn is_valid_tool_name(name: &str) -> bool {
    if name.is_empty() || name.len() > 64 {
        return false;
    }
    let mut chars = name.chars();
    let first_ok = chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_');
    first_ok && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

pub fn validate_custom_tool_def(def: &CustomToolDef) -> Result<(), String> {
    if !is_valid_tool_name(&def.name) {
        return Err(
            "Tool name must be 1-64 chars starting with a letter/underscore and using only [a-zA-Z0-9_-]."
                .into(),
        );
    }
    if BUILTIN_TOOL_NAMES.contains(&def.name.as_str()) {
        return Err(format!(
            "Tool name '{}' is reserved for a built-in tool.",
            def.name
        ));
    }
    if def.description.trim().is_empty() {
        return Err("Tool description cannot be empty.".into());
    }
    if !def.parameters.is_object() {
        return Err("Tool parameters must be a JSON Schema object.".into());
    }
    match def.kind {
        ToolKind::Http => {
            let cfg = def
                .http
                .as_ref()
                .ok_or("HTTP tool requires 'http' configuration object.")?;
            if !(cfg.url.starts_with("http://") || cfg.url.starts_with("https://")) {
                return Err("HTTP tool URL must start with http:// or https://.".into());
            }
        }
        ToolKind::Command => {
            let cfg = def
                .command
                .as_ref()
                .ok_or("Command tool requires 'command' configuration object.")?;
            if cfg.program.trim().is_empty() {
                return Err("Command tool 'program' cannot be empty.".into());
            }
        }
        ToolKind::Builtin | ToolKind::Mcp => {
            return Err("Custom tool kind must be 'http' or 'command'.".into());
        }
    }
    Ok(())
}

fn find_chromium_binary() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("AIRIG_CHROMIUM_BIN")
        && !explicit.trim().is_empty()
    {
        let p = PathBuf::from(explicit.trim());
        if p.exists() {
            return Some(p);
        }
    }
    for candidate in [
        "/usr/bin/chromium-browser",
        "/usr/bin/chromium",
        "/usr/bin/google-chrome",
        "/usr/bin/google-chrome-stable",
        "/snap/bin/chromium",
    ] {
        let p = PathBuf::from(candidate);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

/// Reject non-HTTP(S) schemes, cloud metadata endpoints, and (unless allowed) private/loopback IPs.
pub async fn validate_url_and_ssrf(url_str: &str, allow_private_net: bool) -> Result<(), String> {
    let parsed = reqwest::Url::parse(url_str).map_err(|e| format!("Invalid URL '{url_str}': {e}"))?;
    let scheme = parsed.scheme();
    if scheme != "http" && scheme != "https" {
        return Err(format!("Unsupported URL scheme '{scheme}' (only http/https allowed)"));
    }
    let host = parsed
        .host_str()
        .ok_or("URL missing host")?
        .trim_matches(|c| c == '[' || c == ']');
    let port = parsed.port_or_known_default().unwrap_or(80);

    if host.eq_ignore_ascii_case("metadata.google.internal")
        || host.eq_ignore_ascii_case("metadata")
    {
        return Err("Blocked access to cloud metadata host".into());
    }

    if let Ok(ip) = host.parse::<IpAddr>() {
        return check_ip_ssrf(ip, allow_private_net);
    }

    let addrs = tokio::net::lookup_host((host, port))
        .await
        .map_err(|e| format!("DNS resolution failed for '{host}': {e}"))?;
    let mut resolved_any = false;
    for sa in addrs {
        resolved_any = true;
        check_ip_ssrf(sa.ip(), allow_private_net)?;
    }
    if !resolved_any {
        return Err(format!("DNS returned no addresses for '{host}'"));
    }
    Ok(())
}

pub fn check_ip_ssrf(ip: IpAddr, allow_private_net: bool) -> Result<(), String> {
    match ip {
        IpAddr::V4(v4) => {
            // Always block cloud metadata IP 169.254.169.254 and unspecified 0.0.0.0.
            if v4 == Ipv4Addr::new(169, 254, 169, 254) || v4.is_unspecified() {
                return Err(format!("Blocked restricted IP address {v4}"));
            }
            if !allow_private_net
                && (v4.is_loopback()
                    || v4.is_private()
                    || v4.is_link_local()
                    || v4.is_multicast()
                    || v4.is_broadcast()
                    || (v4.octets()[0] == 100 && (v4.octets()[1] & 0xc0) == 64))
            {
                return Err(format!(
                    "Blocked private/local IP address {v4} (SSRF protection)"
                ));
            }
        }
        IpAddr::V6(v6) => {
            if let Some(mapped) = v6.to_ipv4_mapped() {
                return check_ip_ssrf(IpAddr::V4(mapped), allow_private_net);
            }
            if v6.is_unspecified() {
                return Err(format!("Blocked restricted IPv6 address {v6}"));
            }
            let is_ula = (v6.segments()[0] & 0xfe00) == 0xfc00;
            let is_link_local = (v6.segments()[0] & 0xffc0) == 0xfe80;
            if !allow_private_net
                && (v6.is_loopback() || v6.is_multicast() || is_ula || is_link_local || v6 == Ipv6Addr::LOCALHOST)
            {
                return Err(format!(
                    "Blocked private/local IPv6 address {v6} (SSRF protection)"
                ));
            }
        }
    }
    Ok(())
}

fn render_template(template: &str, args: &Value, url_encode_vals: bool) -> String {
    let mut out = template.to_owned();
    if let Some(obj) = args.as_object() {
        for (k, v) in obj {
            let placeholder = format!("{{{{{k}}}}}");
            if out.contains(&placeholder) {
                let raw = match v {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                let replacement = if url_encode_vals {
                    url_encode(&raw)
                } else {
                    raw
                };
                out = out.replace(&placeholder, &replacement);
            }
        }
    }
    out
}

fn url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else if b == b' ' {
            out.push('+');
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn url_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(val) = u8::from_str_radix(&s[i + 1..i + 3], 16)
        {
            out.push(val);
            i += 3;
            continue;
        } else if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub fn detect_ddg_rate_limit(status: u16, html: &str) -> Option<String> {
    if status == 202 || status == 403 || status == 429 || status == 503 {
        return Some(format!("HTTP {status} bot-challenge / rate limit"));
    }
    let sample_end = html.len().min(32_768);
    let mut boundary = sample_end;
    while boundary > 0 && !html.is_char_boundary(boundary) {
        boundary -= 1;
    }
    let lc = html[..boundary].to_ascii_lowercase();
    if lc.contains("anomaly.js")
        || lc.contains("bots use duckduckgo")
        || lc.contains("please complete the following challenge")
        || lc.contains("cc=botnet")
        || lc.contains("anomaly-modal")
    {
        return Some("DuckDuckGo anti-bot challenge page".into());
    }
    detect_bot_challenge(status, html)
}

pub fn detect_bot_challenge(status: u16, html: &str) -> Option<String> {
    let sample_end = html.len().min(32_768);
    let mut boundary = sample_end;
    while boundary > 0 && !html.is_char_boundary(boundary) {
        boundary -= 1;
    }
    let lc = html[..boundary].to_ascii_lowercase();
    if lc.contains("cf-turnstile") || lc.contains("challenges.cloudflare.com") {
        return Some("Cloudflare Turnstile verification".into());
    }
    if lc.contains("just a moment...") && lc.contains("cloudflare") {
        return Some("Cloudflare browser verification".into());
    }
    if lc.contains("g-recaptcha") || lc.contains("www.google.com/recaptcha") {
        return Some("reCAPTCHA verification".into());
    }
    if lc.contains("h-captcha") || lc.contains("js.hcaptcha.com") {
        return Some("hCaptcha verification".into());
    }
    if (status == 403 || status == 429 || status == 503)
        && (lc.contains("verify you are human")
            || lc.contains("are you a robot")
            || lc.contains("access denied")
            || lc.contains("bot detection"))
    {
        return Some(format!("HTTP {status} anti-bot / human verification gate"));
    }
    None
}

pub struct ExtractedHtml {
    pub title: String,
    pub markdown: String,
}

/// Dependency-free, clean HTML-to-Markdown extractor suitable for LLM consumption.
pub fn html_to_markdown(html: &str, base_url: &str, include_links: bool) -> ExtractedHtml {
    let base = reqwest::Url::parse(base_url).ok();
    let title = extract_tag_text(html, "title");

    let mut out = String::with_capacity(html.len().min(32_768));
    let bytes = html.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut skip_depth: usize = 0;
    let mut skip_tag = String::new();
    let mut in_pre = false;
    let mut pending_href: Option<String> = None;
    let mut link_text = String::new();

    while i < len {
        if bytes[i] == b'<' {
            // HTML comment <!-- ... -->
            if html[i..].starts_with("<!--") {
                if let Some(end_rel) = html[i + 4..].find("-->") {
                    i = i + 4 + end_rel + 3;
                    continue;
                } else {
                    break;
                }
            }
            let Some(gt_rel) = html[i + 1..].find('>') else {
                break;
            };
            let raw_tag = &html[i + 1..i + 1 + gt_rel];
            i = i + 1 + gt_rel + 1;

            let trimmed = raw_tag.trim();
            if trimmed.is_empty() || trimmed.starts_with('!') || trimmed.starts_with('?') {
                continue;
            }
            let is_closing = trimmed.starts_with('/');
            let tag_body = trimmed.trim_start_matches('/').trim_end_matches('/').trim();
            let tag_name = tag_body
                .split(|c: char| c.is_ascii_whitespace() || c == '/')
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();

            if skip_depth > 0 {
                if tag_name == skip_tag {
                    if is_closing {
                        skip_depth = skip_depth.saturating_sub(1);
                        if skip_depth == 0 {
                            skip_tag.clear();
                        }
                    } else if !trimmed.ends_with('/') {
                        skip_depth += 1;
                    }
                }
                continue;
            }

            if !is_closing
                && matches!(
                    tag_name.as_str(),
                    "script" | "style" | "noscript" | "svg" | "template" | "head"
                )
            {
                if !trimmed.ends_with('/') {
                    skip_depth = 1;
                    skip_tag = tag_name;
                }
                continue;
            }

            match tag_name.as_str() {
                "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                    if !is_closing {
                        let lvl = tag_name[1..].parse::<usize>().unwrap_or(2).clamp(1, 6);
                        ensure_blank_line(&mut out);
                        for _ in 0..lvl {
                            out.push('#');
                        }
                        out.push(' ');
                    } else {
                        ensure_blank_line(&mut out);
                    }
                }
                "p" | "div" | "section" | "article" | "main" | "header" | "tr" => {
                    if !out.ends_with('\n') && !out.is_empty() {
                        out.push('\n');
                    }
                    if tag_name == "p" && is_closing {
                        ensure_blank_line(&mut out);
                    }
                }
                "br" => out.push('\n'),
                "hr" => {
                    ensure_blank_line(&mut out);
                    out.push_str("---\n\n");
                }
                "li" => {
                    if !is_closing {
                        if !out.ends_with('\n') && !out.is_empty() {
                            out.push('\n');
                        }
                        out.push_str("- ");
                    } else if !out.ends_with('\n') {
                        out.push('\n');
                    }
                }
                "blockquote" => {
                    if !is_closing {
                        ensure_blank_line(&mut out);
                        out.push_str("> ");
                    } else {
                        ensure_blank_line(&mut out);
                    }
                }
                "pre" => {
                    if !is_closing {
                        ensure_blank_line(&mut out);
                        out.push_str("```\n");
                        in_pre = true;
                    } else {
                        if !out.ends_with('\n') {
                            out.push('\n');
                        }
                        out.push_str("```\n\n");
                        in_pre = false;
                    }
                }
                "code" if !in_pre => {
                    out.push('`');
                }
                "td" | "th" => {
                    if !is_closing && !out.ends_with('\n') && !out.ends_with("| ") {
                        out.push_str(" | ");
                    }
                }
                "a" if include_links => {
                    if !is_closing {
                        if let Some(href) = extract_attr(tag_body, "href") {
                            let href_clean = decode_html_entities(href.trim());
                            if !href_clean.is_empty()
                                && !href_clean.starts_with('#')
                                && !href_clean.to_ascii_lowercase().starts_with("javascript:")
                            {
                                let resolved = base
                                    .as_ref()
                                    .and_then(|b| b.join(&href_clean).ok())
                                    .map(|u| u.to_string())
                                    .unwrap_or(href_clean);
                                pending_href = Some(resolved);
                                link_text.clear();
                            }
                        }
                    } else if let Some(href) = pending_href.take() {
                        let label = link_text.split_whitespace().collect::<Vec<_>>().join(" ");
                        if !label.is_empty() {
                            out.push_str(&format!("[{label}]({href})"));
                        }
                        link_text.clear();
                    }
                }
                _ => {}
            }
        } else {
            let next_lt = html[i..].find('<').map(|rel| i + rel).unwrap_or(len);
            let raw_text = &html[i..next_lt];
            i = next_lt;
            if skip_depth > 0 {
                continue;
            }
            let decoded = decode_html_entities(raw_text);
            if pending_href.is_some() {
                link_text.push_str(&decoded);
            } else if in_pre {
                out.push_str(&decoded);
            } else {
                let collapsed = collapse_inline_ws(&decoded);
                if !collapsed.is_empty() {
                    if !out.is_empty()
                        && !out.ends_with('\n')
                        && !out.ends_with(' ')
                        && !out.ends_with('(')
                        && !out.ends_with('[')
                        && !out.ends_with('`')
                        && !collapsed.starts_with(['.', ',', ';', ':', '!', '?', ')', ']'])
                    {
                        out.push(' ');
                    }
                    out.push_str(&collapsed);
                }
            }
        }
    }

    // Flush any dangling anchor text.
    if let Some(href) = pending_href.take() {
        let label = link_text.split_whitespace().collect::<Vec<_>>().join(" ");
        if !label.is_empty() {
            out.push_str(&format!("[{label}]({href})"));
        }
    }

    let cleaned = normalize_blank_lines(&out);
    ExtractedHtml {
        title,
        markdown: cleaned,
    }
}

fn ensure_blank_line(out: &mut String) {
    if out.is_empty() {
        return;
    }
    if out.ends_with("\n\n") {
        return;
    }
    if out.ends_with('\n') {
        out.push('\n');
    } else {
        out.push_str("\n\n");
    }
}

fn collapse_inline_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn normalize_blank_lines(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut blank_run = 0usize;
    for line in s.lines() {
        let trimmed = line.trim_end();
        if trimmed.trim().is_empty() {
            blank_run += 1;
            if blank_run <= 1 && !out.is_empty() {
                out.push('\n');
            }
        } else {
            blank_run = 0;
            out.push_str(trimmed);
            out.push('\n');
        }
    }
    out.trim().to_owned()
}

fn extract_tag_text(html: &str, tag: &str) -> String {
    let lc = html.to_ascii_lowercase();
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    if let Some(start) = lc.find(&open)
        && let Some(gt) = lc[start..].find('>')
        && let Some(end) = lc[start + gt + 1..].find(&close)
    {
        let raw = &html[start + gt + 1..start + gt + 1 + end];
        return collapse_inline_ws(&decode_html_entities(raw));
    }
    String::new()
}

fn extract_attr<'a>(tag_body: &'a str, attr: &str) -> Option<&'a str> {
    let lc = tag_body.to_ascii_lowercase();
    let pat = format!("{attr}=");
    let pos = lc.find(&pat)?;
    let rest = tag_body[pos + pat.len()..].trim_start();
    if let Some(after_q) = rest.strip_prefix('"') {
        let end = after_q.find('"')?;
        Some(&after_q[..end])
    } else if let Some(after_q) = rest.strip_prefix('\'') {
        let end = after_q.find('\'')?;
        Some(&after_q[..end])
    } else {
        let end = rest
            .find(|c: char| c.is_ascii_whitespace() || c == '>')
            .unwrap_or(rest.len());
        Some(&rest[..end])
    }
}

fn decode_html_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        rest = &rest[amp + 1..];
        if let Some(semi) = rest.find(';')
            && semi <= 10
        {
            let ent = &rest[..semi];
            let decoded = match ent {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" | "#39" | "#x27" => Some('\''),
                "nbsp" => Some(' '),
                "mdash" => Some('—'),
                "ndash" => Some('–'),
                "hellip" => Some('…'),
                "copy" => Some('©'),
                _ if ent.starts_with("#x") || ent.starts_with("#X") => {
                    u32::from_str_radix(&ent[2..], 16).ok().and_then(char::from_u32)
                }
                _ if ent.starts_with('#') => ent[1..].parse::<u32>().ok().and_then(char::from_u32),
                _ => None,
            };
            if let Some(ch) = decoded {
                out.push(ch);
                rest = &rest[semi + 1..];
                continue;
            }
        }
        out.push('&');
    }
    out.push_str(rest);
    out
}

fn strip_html_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    for ch in s.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    collapse_inline_ws(&decode_html_entities(&out))
}

fn unwrap_ddg_url(raw: &str) -> String {
    let decoded_ent = decode_html_entities(raw.trim());
    if let Some(idx) = decoded_ent.find("uddg=") {
        let rest = &decoded_ent[idx + 5..];
        let end = rest.find('&').unwrap_or(rest.len());
        return url_decode(&rest[..end]);
    }
    if decoded_ent.starts_with("//") {
        return format!("https:{decoded_ent}");
    }
    decoded_ent
}

pub fn parse_exa_search_results(v: &Value, max_results: usize) -> Vec<SearchResultItem> {
    let mut out = Vec::new();
    let Some(arr) = v.get("results").and_then(Value::as_array) else {
        return out;
    };
    for item in arr.iter().take(max_results) {
        let link = item
            .get("url")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned();
        if link.is_empty() {
            continue;
        }
        let raw_title = item
            .get("title")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let title = if raw_title.is_empty() {
            link.clone()
        } else {
            raw_title.to_owned()
        };

        let mut snippet_parts: Vec<String> = Vec::new();
        if let Some(date) = item
            .get("publishedDate")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|d| !d.is_empty())
        {
            let short_date: String = date.chars().take(10).collect();
            snippet_parts.push(format!("[Published: {short_date}]"));
        }
        let highlights: Vec<String> = item
            .get("highlights")
            .and_then(Value::as_array)
            .map(|hs| {
                hs.iter()
                    .filter_map(Value::as_str)
                    .map(collapse_inline_ws)
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        if !highlights.is_empty() {
            let joined = highlights.join(" ... ");
            let (clipped, _) = truncate_str_chars(&joined, 700);
            snippet_parts.push(clipped);
        } else if let Some(text) = item
            .get("text")
            .and_then(Value::as_str)
            .map(collapse_inline_ws)
            .filter(|s| !s.is_empty())
        {
            let (clipped, _) = truncate_str_chars(&text, 700);
            snippet_parts.push(clipped);
        }

        out.push(SearchResultItem {
            title,
            url: link,
            snippet: snippet_parts.join(" "),
        });
    }
    out
}

pub fn parse_ddg_html_results(html: &str, max_results: usize) -> Vec<SearchResultItem> {
    let mut results = Vec::new();
    let marker = "class=\"result__a\"";
    let mut cursor = 0usize;
    while results.len() < max_results {
        let Some(pos_rel) = html[cursor..].find(marker) else {
            break;
        };
        let pos = cursor + pos_rel;
        let tag_start = html[..pos].rfind('<').unwrap_or(pos);
        let Some(tag_end_rel) = html[pos..].find('>') else {
            break;
        };
        let tag_end = pos + tag_end_rel;
        let tag_body = &html[tag_start + 1..tag_end];
        let href = extract_attr(tag_body, "href").unwrap_or("");
        let url = unwrap_ddg_url(href);

        let close_rel = html[tag_end + 1..].find("</a>").unwrap_or(0);
        let title = strip_html_tags(&html[tag_end + 1..tag_end + 1 + close_rel]);

        // Look ahead up to 1600 bytes for result__snippet
        let after = tag_end + 1 + close_rel;
        let mut snippet_end = (after + 1800).min(html.len());
        while snippet_end > after && !html.is_char_boundary(snippet_end) {
            snippet_end -= 1;
        }
        let window = &html[after..snippet_end];
        let snippet = if let Some(sp) = window.find("result__snippet")
            && let Some(gt) = window[sp..].find('>')
        {
            let s_start = sp + gt + 1;
            let s_end = window[s_start..]
                .find("</a>")
                .or_else(|| window[s_start..].find("</div>"))
                .unwrap_or(0);
            strip_html_tags(&window[s_start..s_start + s_end])
        } else {
            String::new()
        };

        if (url.starts_with("http://") || url.starts_with("https://"))
            && !title.is_empty()
            && !url.contains("duckduckgo.com/y.js")
        {
            results.push(SearchResultItem {
                title,
                url,
                snippet,
            });
        }
        cursor = after.max(pos + marker.len());
    }
    results
}

fn parse_ddg_lite_results(html: &str, max_results: usize) -> Vec<SearchResultItem> {
    let mut results = Vec::new();
    let marker = "class=\"result-link\"";
    let mut cursor = 0usize;
    while results.len() < max_results {
        let Some(pos_rel) = html[cursor..].find(marker) else {
            break;
        };
        let pos = cursor + pos_rel;
        let tag_start = html[..pos].rfind('<').unwrap_or(pos);
        let Some(tag_end_rel) = html[pos..].find('>') else {
            break;
        };
        let tag_end = pos + tag_end_rel;
        let tag_body = &html[tag_start + 1..tag_end];
        let href = extract_attr(tag_body, "href").unwrap_or("");
        let url = unwrap_ddg_url(href);
        let close_rel = html[tag_end + 1..].find("</a>").unwrap_or(0);
        let title = strip_html_tags(&html[tag_end + 1..tag_end + 1 + close_rel]);

        let after = tag_end + 1 + close_rel;
        let mut win_end = (after + 1400).min(html.len());
        while win_end > after && !html.is_char_boundary(win_end) {
            win_end -= 1;
        }
        let window = &html[after..win_end];
        let snippet = if let Some(sp) = window.find("result-snippet")
            && let Some(gt) = window[sp..].find('>')
        {
            let s_start = sp + gt + 1;
            let s_end = window[s_start..].find("</td>").unwrap_or(0);
            strip_html_tags(&window[s_start..s_start + s_end])
        } else {
            String::new()
        };

        if (url.starts_with("http://") || url.starts_with("https://")) && !title.is_empty() {
            results.push(SearchResultItem {
                title,
                url,
                snippet,
            });
        }
        cursor = after.max(pos + marker.len());
    }
    results
}

fn truncate_str_chars(s: &str, max_chars: usize) -> (String, bool) {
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
        out.push_str("\n\n...[truncated]");
    }
    (out, truncated)
}

pub async fn run_cli_tool_list(cwd: Option<&str>) -> String {
    let reg = ToolRegistry::from_env();
    let eff_cwd = reg.effective_cwd(cwd);
    let tools = reg.list_tools_for_cwd(cwd).await;
    let mcp = reg
        .mcp_manager()
        .status_snapshot(Some(&eff_cwd), false)
        .await;
    let skills = crate::skills::discover_skills_for_cwd(Some(&eff_cwd));
    let out = json!({
        "cwd": eff_cwd.display().to_string(),
        "data": tools,
        "mcp_servers": mcp,
        "skills": skills,
        "settings": reg.settings_public_json(),
    });
    serde_json::to_string(&out).unwrap_or_default()
}

pub async fn run_cli_tool_exec(name: &str, raw_args: &str, cwd: Option<&str>) -> (bool, String) {
    let parsed_args: Value = match serde_json::from_str(raw_args) {
        Ok(v) => v,
        Err(e) => {
            let err_out = json!({
                "ok": false,
                "tool": name,
                "output": format!("Invalid tool arguments JSON: {e}"),
                "duration_ms": 0,
                "truncated": false,
                "error": format!("Invalid tool arguments JSON: {e}"),
            });
            return (false, err_out.to_string());
        }
    };
    let reg = ToolRegistry::from_env();
    let res = reg.execute_tool_in_cwd(name, &parsed_args, cwd).await;
    (true, serde_json::to_string(&res).unwrap_or_default())
}
