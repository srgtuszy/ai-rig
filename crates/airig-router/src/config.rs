use serde::Serialize;
use std::fs;
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone, Serialize)]
pub struct GatewayConfig {
    pub listen: String,
    pub max_concurrent_prefill: usize,
    pub default_model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tls_listen: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tls_cert: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tls_key: Option<String>,
    pub tls_auto_self_signed: bool,
    pub auth_passkey_enabled: bool,
    pub auth_allow_loopback: bool,
    pub auth_rp_ids: Vec<String>,
}

impl Default for GatewayConfig {
    fn default() -> Self {
        Self {
            listen: "127.0.0.1:8091".into(),
            max_concurrent_prefill: 1,
            default_model: "qwen3.8-flash-next".into(),
            tls_listen: None,
            tls_cert: None,
            tls_key: None,
            tls_auto_self_signed: true,
            auth_passkey_enabled: false,
            auth_allow_loopback: true,
            auth_rp_ids: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct NodeConfig {
    pub id: String,
    pub enabled: bool,
    pub kind: String,
    pub device_id: i32,
    pub endpoint: String,
    pub model: String,
    pub vram_gb: usize,
    pub idle_shutdown_min: usize,
    pub max_units_per_day: f64,
    pub estimated_units_per_hour: f64,
    pub route_roles: Vec<String>,
}

impl Default for NodeConfig {
    fn default() -> Self {
        Self {
            id: String::new(),
            enabled: false,
            kind: "openai_http".into(),
            device_id: 0,
            endpoint: String::new(),
            model: String::new(),
            vram_gb: 0,
            idle_shutdown_min: 15,
            max_units_per_day: 80.0,
            estimated_units_per_hour: 6.5,
            route_roles: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct LocalModelConfig {
    pub id: String,
    pub aliases: Vec<String>,
    pub shards: Vec<String>,
    pub mtp_path: Option<String>,
    pub mmproj_path: Option<String>,
    pub engram_path: Option<String>,
    pub expert_rank_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter_path: Option<String>,
    pub kv_pages: Option<usize>,
    pub recr_slots: Option<usize>,
    pub spec_k: Option<usize>,
    pub spec_min_p: Option<f32>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct SwarmConfig {
    pub gateway: GatewayConfig,
    pub nodes: Vec<NodeConfig>,
    pub models: Vec<LocalModelConfig>,
}

impl SwarmConfig {
    pub fn load_toml(path: impl AsRef<Path>) -> Result<Self, String> {
        let raw = fs::read_to_string(path.as_ref())
            .map_err(|e| format!("failed to read {}: {e}", path.as_ref().display()))?;
        Ok(Self::parse_toml_str(&raw))
    }

    /// Look up a configured local model by ID or alias (stripping optional `+adapter` suffix).
    pub fn find_local_model(&self, requested: &str) -> Option<&LocalModelConfig> {
        let base = requested
            .split_once('+')
            .map_or(requested, |(b, _)| b)
            .trim();
        if base.is_empty() {
            return None;
        }
        self.models
            .iter()
            .find(|m| m.id == base || m.aliases.iter().any(|a| a == base))
    }

    /// Clean, dependency-free TOML parser tailored to `[gateway]`, `[[nodes]]`, and `[[models]]`.
    pub fn parse_toml_str(raw: &str) -> Self {
        let mut cfg = Self::default();
        enum Section {
            None,
            Gateway,
            Node(usize),
            Model(usize),
        }
        let mut sec = Section::None;
        let mut array_acc: Option<(String, String)> = None;

        let apply_kv = |cfg: &mut Self, sec: &Section, key: &str, val: &str| match sec {
            Section::Gateway => match key {
                "listen" => cfg.gateway.listen = unquote(val),
                "max_concurrent_prefill" => {
                    if let Ok(n) = val.parse() {
                        cfg.gateway.max_concurrent_prefill = n;
                    }
                }
                "default_model" => cfg.gateway.default_model = unquote(val),
                "tls_listen" => {
                    let s = unquote(val);
                    cfg.gateway.tls_listen = if s.is_empty() { None } else { Some(s) };
                }
                "tls_cert" => {
                    let s = unquote(val);
                    cfg.gateway.tls_cert = if s.is_empty() { None } else { Some(s) };
                }
                "tls_key" => {
                    let s = unquote(val);
                    cfg.gateway.tls_key = if s.is_empty() { None } else { Some(s) };
                }
                "tls_auto_self_signed" => cfg.gateway.tls_auto_self_signed = val == "true",
                "auth_passkey_enabled" => cfg.gateway.auth_passkey_enabled = val == "true",
                "auth_allow_loopback" => cfg.gateway.auth_allow_loopback = val == "true",
                "auth_rp_ids" => cfg.gateway.auth_rp_ids = parse_str_array(val),
                _ => {}
            },
            Section::Node(idx) => {
                let node = &mut cfg.nodes[*idx];
                match key {
                    "id" => node.id = unquote(val),
                    "enabled" => node.enabled = val == "true",
                    "kind" => node.kind = unquote(val),
                    "device_id" => {
                        if let Ok(n) = val.parse() {
                            node.device_id = n;
                        }
                    }
                    "endpoint" => node.endpoint = unquote(val),
                    "model" => node.model = unquote(val),
                    "vram_gb" => {
                        if let Ok(n) = val.parse() {
                            node.vram_gb = n;
                        }
                    }
                    "idle_shutdown_min" => {
                        if let Ok(n) = val.parse() {
                            node.idle_shutdown_min = n;
                        }
                    }
                    "max_units_per_day" => {
                        if let Ok(n) = val.parse() {
                            node.max_units_per_day = n;
                        }
                    }
                    "estimated_units_per_hour" => {
                        if let Ok(n) = val.parse() {
                            node.estimated_units_per_hour = n;
                        }
                    }
                    "route_roles" => {
                        node.route_roles = parse_str_array(val);
                    }
                    _ => {}
                }
            }
            Section::Model(idx) => {
                let m = &mut cfg.models[*idx];
                match key {
                    "id" => m.id = unquote(val),
                    "aliases" => m.aliases = parse_str_array(val),
                    "shards" => m.shards = parse_str_array(val),
                    "mtp_path" => {
                        let s = unquote(val);
                        m.mtp_path = if s.is_empty() { None } else { Some(s) };
                    }
                    "mmproj_path" => {
                        let s = unquote(val);
                        m.mmproj_path = if s.is_empty() { None } else { Some(s) };
                    }
                    "engram_path" => {
                        let s = unquote(val);
                        m.engram_path = if s.is_empty() { None } else { Some(s) };
                    }
                    "expert_rank_path" => {
                        let s = unquote(val);
                        m.expert_rank_path = if s.is_empty() { None } else { Some(s) };
                    }
                    "adapter_path" | "adapter" => {
                        let s = unquote(val);
                        m.adapter_path = if s.is_empty() { None } else { Some(s) };
                    }
                    "kv_pages" => {
                        if let Ok(n) = val.parse() {
                            m.kv_pages = Some(n);
                        }
                    }
                    "recr_slots" => {
                        if let Ok(n) = val.parse() {
                            m.recr_slots = Some(n);
                        }
                    }
                    "spec_k" => {
                        if let Ok(n) = val.parse() {
                            m.spec_k = Some(n);
                        }
                    }
                    "spec_min_p" => {
                        if let Ok(p) = val.parse::<f32>()
                            && p.is_finite()
                        {
                            m.spec_min_p = Some(p);
                        }
                    }
                    _ => {}
                }
            }
            Section::None => {}
        };

        for line_raw in raw.lines() {
            let line = match line_raw.split('#').next() {
                Some(s) => s.trim(),
                None => continue,
            };
            if line.is_empty() {
                continue;
            }
            if let Some((ref k, ref mut buf)) = array_acc {
                buf.push(' ');
                buf.push_str(line);
                if line.ends_with(']') {
                    let key_done = k.clone();
                    let val_done = buf.clone();
                    array_acc = None;
                    apply_kv(&mut cfg, &sec, &key_done, &val_done);
                }
                continue;
            }
            if line == "[gateway]" {
                sec = Section::Gateway;
                continue;
            }
            if line == "[[nodes]]" {
                cfg.nodes.push(NodeConfig::default());
                sec = Section::Node(cfg.nodes.len() - 1);
                continue;
            }
            if line == "[[models]]" {
                cfg.models.push(LocalModelConfig::default());
                sec = Section::Model(cfg.models.len() - 1);
                continue;
            }
            if let Some((k, v)) = line.split_once('=') {
                let key = k.trim();
                let val = v.trim();
                if val.starts_with('[') && !val.ends_with(']') {
                    array_acc = Some((key.to_owned(), val.to_owned()));
                    continue;
                }
                apply_kv(&mut cfg, &sec, key, val);
            }
        }
        cfg
    }
}

fn unquote(s: &str) -> String {
    s.trim().trim_matches('"').trim_matches('\'').to_owned()
}

fn parse_str_array(s: &str) -> Vec<String> {
    let trimmed = s.trim();
    if !trimmed.starts_with('[') || !trimmed.ends_with(']') {
        return Vec::new();
    }
    trimmed[1..trimmed.len() - 1]
        .split(',')
        .map(unquote)
        .filter(|x| !x.is_empty())
        .collect()
}

#[derive(Debug, Clone, Serialize)]
pub struct ColabCircuitBreaker {
    pub enabled: bool,
    pub max_units_per_day: f64,
    pub estimated_units_per_hour: f64,
    pub units_used_today: f64,
    pub idle_shutdown_min: usize,
    #[serde(skip)]
    day_start: Instant,
    #[serde(skip)]
    last_used: Option<Instant>,
}

impl ColabCircuitBreaker {
    pub fn from_config(cfg: &SwarmConfig) -> Self {
        let colab = cfg
            .nodes
            .iter()
            .find(|n| n.kind == "colab_tailscale_openai");
        match colab {
            Some(c) => Self {
                enabled: c.enabled,
                max_units_per_day: c.max_units_per_day,
                estimated_units_per_hour: c.estimated_units_per_hour,
                units_used_today: 0.0,
                idle_shutdown_min: c.idle_shutdown_min,
                day_start: Instant::now(),
                last_used: None,
            },
            None => Self {
                enabled: false,
                max_units_per_day: 80.0,
                estimated_units_per_hour: 6.5,
                units_used_today: 0.0,
                idle_shutdown_min: 15,
                day_start: Instant::now(),
                last_used: None,
            },
        }
    }

    pub fn allow_burst(&mut self, duration_sec: f64) -> bool {
        if !self.enabled {
            return false;
        }
        if self.day_start.elapsed().as_secs() >= 86_400 {
            self.units_used_today = 0.0;
            self.day_start = Instant::now();
        }
        let est = (duration_sec / 3600.0) * self.estimated_units_per_hour;
        if self.units_used_today + est > self.max_units_per_day {
            return false;
        }
        self.units_used_today += est;
        self.last_used = Some(Instant::now());
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_model_adapter_path_and_strip_plus_suffix() {
        let toml = r#"
[gateway]
default_model = "dsv41-base"

[[models]]
id = "dsv41-base"
aliases = ["dsv41"]
shards = ["/path/to/s1.gguf", "/path/to/s2.gguf"]

[[models]]
id = "dsv41-uncensored"
aliases = ["dsv41-ablit"]
shards = ["/path/to/s1.gguf", "/path/to/s2.gguf"]
adapter_path = "dsv41-openuncensored"
"#;
        let cfg = SwarmConfig::parse_toml_str(toml);
        assert_eq!(cfg.models.len(), 2);
        assert_eq!(cfg.models[0].adapter_path, None);
        assert_eq!(
            cfg.models[1].adapter_path.as_deref(),
            Some("dsv41-openuncensored")
        );
        assert_eq!(
            cfg.find_local_model("dsv41-ablit").map(|m| m.id.as_str()),
            Some("dsv41-uncensored")
        );
        assert_eq!(
            cfg.find_local_model("dsv41-base+custom").map(|m| m.id.as_str()),
            Some("dsv41-base")
        );
    }
}
