use crate::browser::StealthBrowseOptions;
use crate::skills;
use airig_gguf::resolve_data_home;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::AsyncWriteExt;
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

pub const BUILTIN_TOOL_NAMES: &[&str] = &["web_search", "web_fetch", "web_browse", "skill"];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ToolKind {
    Builtin,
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

fn default_max_tool_rounds() -> usize {
    10
}

fn default_builtin_enabled() -> HashMap<String, bool> {
    let mut m = HashMap::new();
    m.insert("web_search".into(), true);
    m.insert("web_fetch".into(), true);
    m.insert("web_browse".into(), true);
    m.insert("skill".into(), true);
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
        Self::with_paths(tools_dir, settings_path, browser_profile_dir)
    }

    pub fn with_paths(
        tools_dir: PathBuf,
        settings_path: PathBuf,
        browser_profile_dir: PathBuf,
    ) -> Self {
        let _ = std::fs::create_dir_all(&tools_dir);
        if let Some(parent) = settings_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let settings = std::fs::read_to_string(&settings_path)
            .ok()
            .and_then(|raw| serde_json::from_str::<ToolsSettings>(&raw).ok())
            .unwrap_or_default();

        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let http_client = reqwest::Client::builder()
            .user_agent(DESKTOP_CHROME_UA)
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_millis(DEFAULT_HTTP_TIMEOUT_MS))
            .build()
            .expect("build reqwest client");

        Self {
            tools_dir,
            settings_path,
            browser_profile_dir,
            http_client,
            browser_sem: Arc::new(Semaphore::new(BROWSER_CONCURRENCY)),
            ddg_gate: Arc::new(tokio::sync::Mutex::new(None)),
            ddg_cooldown_until: Arc::new(Mutex::new(None)),
            search_cache: Arc::new(Mutex::new(HashMap::new())),
            settings: Mutex::new(settings),
        }
    }

    pub fn tools_dir(&self) -> &Path {
        &self.tools_dir
    }

    pub fn get_settings(&self) -> ToolsSettings {
        self.settings.lock().unwrap().clone()
    }

    /// Returns a sanitized view of settings safe for the browser UI (hides raw API key value).
    pub fn settings_public_json(&self) -> Value {
        let s = self.get_settings();
        let has_key = !s.search_api_key.trim().is_empty()
            || (s.search_provider == "exa" && resolve_exa_api_key(&s).is_some());
        json!({
            "search_provider": s.search_provider,
            "search_url": s.search_url,
            "has_search_api_key": has_key,
            "max_tool_rounds": s.max_tool_rounds,
            "browser_persist_profile": s.browser_persist_profile,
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
            s.max_tool_rounds = (r as usize).clamp(1, 24);
        }
        if let Some(bp) = patch.get("browser_persist_profile").and_then(Value::as_bool) {
            s.browser_persist_profile = bp;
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
        let settings = self.get_settings();
        let mut out = builtin_tool_descriptors(&settings);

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
        let t0 = Instant::now();
        let res = match name {
            "web_search" => self.exec_web_search(arguments).await,
            "web_fetch" => self.exec_web_fetch(arguments).await,
            "web_browse" => self.exec_web_browse(arguments).await,
            "skill" => self.exec_skill(arguments).await,
            _ => {
                let custom = self
                    .load_custom_tools_from_disk()
                    .into_iter()
                    .find(|t| t.name == name);
                match custom {
                    Some(def) => match def.kind {
                        ToolKind::Http => self.exec_custom_http(&def, arguments).await,
                        ToolKind::Command => self.exec_custom_command(&def, arguments).await,
                        ToolKind::Builtin => Err("Invalid custom tool kind 'builtin'".into()),
                    },
                    None => Err(format!("Unknown tool '{name}'")),
                }
            }
        };
        let duration_ms = t0.elapsed().as_millis() as u64;
        match res {
            Ok((output, truncated, metadata)) => ToolExecutionResult {
                ok: true,
                tool: name.to_owned(),
                output,
                duration_ms,
                truncated,
                error: None,
                metadata,
            },
            Err(err) => ToolExecutionResult {
                ok: false,
                tool: name.to_owned(),
                output: format!("Tool error ({name}): {err}"),
                duration_ms,
                truncated: false,
                error: Some(err),
                metadata: None,
            },
        }
    }

    async fn exec_web_search(
        &self,
        args: &Value,
    ) -> Result<(String, bool, Option<Value>), String> {
        let query = args
            .get("query")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or("Missing required string parameter 'query'")?;
        let max_results = args
            .get("max_results")
            .and_then(Value::as_u64)
            .unwrap_or(6)
            .clamp(1, 12) as usize;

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

    async fn exec_skill(
        &self,
        args: &Value,
    ) -> Result<(String, bool, Option<Value>), String> {
        let name = args
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or("Missing required string parameter 'name'")?;
        let file = args.get("file").and_then(Value::as_str);
        let (content, truncated) = skills::load_skill_file(name, file)?;
        let meta = skills::skill_metadata(name);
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
            .clamp(500, 10_000);
        let max_chars = args
            .get("max_chars")
            .and_then(Value::as_u64)
            .unwrap_or(20_000)
            .clamp(500, 64_000) as usize;
        let include_links = args
            .get("include_links")
            .and_then(Value::as_bool)
            .unwrap_or(true);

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
            max_wait_ms: wait_ms.saturating_add(5000),
            profile_dir,
            persist_profile,
            locale,
            accept_lang,
            window_size,
        };

        let result = tokio::time::timeout(
            Duration::from_secs(35),
            tokio::task::spawn_blocking(move || crate::browser::run_stealth_browse(opts)),
        )
        .await
        .map_err(|_| "web_browse timed out after 30s waiting for stealth Chromium")?
        .map_err(|e| format!("browser task join error: {e}"))??;

        let challenge = if result.blocked_by_challenge {
            result.challenge_reason.clone()
        } else {
            detect_bot_challenge(200, &result.html)
        };
        let extracted = html_to_markdown(&result.html, &result.final_url, include_links);
        let (body, truncated) = truncate_str_chars(&extracted.markdown, max_chars);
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

    async fn exec_custom_command(
        &self,
        def: &CustomToolDef,
        args: &Value,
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
}

#[derive(Debug, Clone, Serialize)]
pub struct SearchResultItem {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

fn builtin_tool_descriptors(settings: &ToolsSettings) -> Vec<ToolDescriptor> {
    let is_on = |name: &str| settings.builtin_enabled.get(name).copied().unwrap_or(true);
    vec![
        ToolDescriptor {
            name: "web_search".into(),
            description: "Search the web for up-to-date information, documentation, news, or facts. Returns titles, URLs, and snippets.".into(),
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
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results to return (1-12, default 6)."
                    }
                },
                "required": ["query"]
            }),
            http: None,
            command: None,
        },
        ToolDescriptor {
            name: "web_fetch".into(),
            description: "Fetch a web page or HTTP resource and extract clean readable Markdown text. Fast for articles, docs, JSON, and static pages. Set render_js=true or use web_browse for JS-heavy sites.".into(),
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
                        "description": "Render with headless Chromium for JavaScript-driven pages (default false)."
                    }
                },
                "required": ["url"]
            }),
            http: None,
            command: None,
        },
        ToolDescriptor {
            name: "web_browse".into(),
            description: "Open a URL in a real desktop Chromium browser session (with JS execution and persistent session profile), wait for the page to render, and extract clean readable Markdown.".into(),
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
                        "description": "Milliseconds to allow JS rendering to settle (500-10000, default 2500)."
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
    ]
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
        ToolKind::Builtin => {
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
