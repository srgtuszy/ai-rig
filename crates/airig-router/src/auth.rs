use airig_gguf::resolve_data_home;
use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use ciborium::Value as CborValue;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

const CHALLENGE_TTL_MS: u64 = 5 * 60 * 1000;
const INVITE_TTL_MS: u64 = 10 * 60 * 1000;
const SESSION_TTL_MS: u64 = 30 * 24 * 60 * 60 * 1000;
const MAX_ACTIVE_SESSIONS: usize = 64;
pub const SESSION_COOKIE_NAME: &str = "airig_session";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PasskeyRecord {
    pub id: String,
    pub credential_id_b64: String,
    pub label: String,
    pub rp_id: String,
    pub algorithm: i64,
    pub public_key_cose_b64: String,
    pub sign_count: u32,
    #[serde(default)]
    pub transports: Vec<String>,
    pub created_at: u64,
    pub last_used_at: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct PasskeyPublicInfo {
    pub id: String,
    pub label: String,
    pub rp_id: String,
    pub algorithm: i64,
    pub transports: Vec<String>,
    pub created_at: u64,
    pub last_used_at: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedSession {
    id: String,
    token_hash: String,
    credential_id: String,
    label: String,
    created_at: u64,
    last_seen_at: u64,
    expires_at: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedAuthState {
    user_id_b64: String,
    hmac_secret_hex: String,
    #[serde(default)]
    credentials: Vec<PasskeyRecord>,
    #[serde(default)]
    sessions: Vec<PersistedSession>,
}

#[derive(Debug, Clone)]
struct PendingChallenge {
    kind: ChallengeKind,
    rp_id: String,
    origin: String,
    label: Option<String>,
    invite_token: Option<String>,
    expires_at: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChallengeKind {
    Register,
    Login,
}

#[derive(Debug, Clone)]
struct PendingInvite {
    token: String,
    label: String,
    expires_at: u64,
    bootstrap: bool,
}

#[derive(Debug, Clone)]
pub struct AuthCheckResult {
    pub authenticated: bool,
    pub via_loopback: bool,
    pub session_id: Option<String>,
    pub session_label: Option<String>,
    pub credential_id: Option<String>,
}

struct AuthInner {
    state: PersistedAuthState,
    challenges: HashMap<String, PendingChallenge>,
    invites: HashMap<String, PendingInvite>,
}

pub struct PasskeyAuthStore {
    enabled: bool,
    allow_loopback: bool,
    allowed_rp_ids: Vec<String>,
    state_path: PathBuf,
    enroll_token_path: PathBuf,
    inner: Mutex<AuthInner>,
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn random_bytes<const N: usize>() -> [u8; N] {
    let mut out = [0u8; N];
    rand::rngs::OsRng.fill_bytes(&mut out);
    out
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize().into()
}

fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut k_block = [0u8; 64];
    if key.len() > 64 {
        let d = sha256_bytes(key);
        k_block[..32].copy_from_slice(&d);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k_block[i];
        opad[i] ^= k_block[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(msg);
    let inner_digest = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_digest);
    outer.finalize().into()
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn set_owner_only_perms(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
}

fn parse_origin_host(origin: &str) -> Option<(String, String)> {
    let (scheme, rest) = origin.split_once("://")?;
    if scheme != "https" && scheme != "http" {
        return None;
    }
    let authority = rest.split('/').next()?;
    if authority.is_empty() || authority.contains('@') {
        return None;
    }
    let host = if authority.starts_with('[') {
        authority.split(']').next()?.trim_start_matches('[')
    } else {
        authority.split(':').next()?
    };
    let host_lc = host.trim().to_ascii_lowercase();
    if host_lc.is_empty() {
        return None;
    }
    // WebAuthn only allows https:// origins OR http://localhost (and 127.0.0.1 is not a valid RP ID).
    if scheme == "http" && host_lc != "localhost" {
        return None;
    }
    // WebAuthn RP IDs cannot be raw IP addresses.
    if host_lc.parse::<IpAddr>().is_ok() {
        return None;
    }
    Some((scheme.to_owned(), host_lc))
}

/// Extract host without port from an HTTP `Host` header.
pub fn extract_host_without_port(host_hdr: &str) -> String {
    let trimmed = host_hdr.trim().to_ascii_lowercase();
    if trimmed.starts_with('[') {
        trimmed
            .split(']')
            .next()
            .unwrap_or("")
            .trim_start_matches('[')
            .to_owned()
    } else {
        trimmed.split(':').next().unwrap_or("").to_owned()
    }
}

/// Returns true ONLY for direct local loopback connections with no proxy forwarding headers
/// and a loopback `Host` header. Proxied requests (such as `tailscale serve` forwarding over
/// 127.0.0.1 with `X-Forwarded-For` / `Tailscale-User-Login` / external `Host`) return false.
pub fn is_direct_loopback_request(
    peer_addr: SocketAddr,
    headers: &HashMap<String, String>,
) -> bool {
    if !peer_addr.ip().is_loopback() {
        return false;
    }
    for proxy_hdr in [
        "x-forwarded-for",
        "x-forwarded-host",
        "x-forwarded-proto",
        "forwarded",
        "x-real-ip",
        "tailscale-user-login",
        "tailscale-user-name",
        "cf-connecting-ip",
    ] {
        if headers.contains_key(proxy_hdr) {
            return false;
        }
    }
    if let Some(host_hdr) = headers.get("host") {
        let host = extract_host_without_port(host_hdr);
        if host != "localhost" && host != "127.0.0.1" && host != "::1" {
            return false;
        }
    }
    true
}

pub fn is_request_https(is_native_tls: bool, headers: &HashMap<String, String>) -> bool {
    if is_native_tls {
        return true;
    }
    headers
        .get("x-forwarded-proto")
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("https"))
}

pub fn extract_cookie_value(headers: &HashMap<String, String>, name: &str) -> Option<String> {
    let cookie_hdr = headers.get("cookie")?;
    for part in cookie_hdr.split(';') {
        let trimmed = part.trim();
        if let Some((k, v)) = trimmed.split_once('=')
            && k.trim() == name
        {
            let val = v.trim();
            if !val.is_empty() {
                return Some(val.to_owned());
            }
        }
    }
    None
}

impl PasskeyAuthStore {
    pub fn new(
        enabled: bool,
        allow_loopback: bool,
        configured_rp_ids: Vec<String>,
        data_dir: Option<PathBuf>,
    ) -> Self {
        let base_dir = data_dir.unwrap_or_else(resolve_data_home);
        let _ = std::fs::create_dir_all(&base_dir);
        let state_path = base_dir.join("auth.json");
        let enroll_token_path = base_dir.join("enroll_token");

        let mut rp_ids = Vec::new();
        for r in configured_rp_ids {
            let clean = r.trim().trim_end_matches('.').to_ascii_lowercase();
            if !clean.is_empty() && clean.parse::<IpAddr>().is_err() && !rp_ids.contains(&clean) {
                rp_ids.push(clean);
            }
        }
        if !rp_ids.iter().any(|x| x == "localhost") {
            rp_ids.push("localhost".into());
        }
        let (discovered_dns, _) = crate::tls::discover_local_hostnames_and_ips();
        for d in discovered_dns {
            if d.parse::<IpAddr>().is_err() && !rp_ids.contains(&d) {
                rp_ids.push(d);
            }
        }

        let state = Self::load_or_init_state(&state_path);
        let mut invites = HashMap::new();
        if enabled && state.credentials.is_empty() {
            // Create a single-use bootstrap enrollment token persisted only in a 0600 local file
            // so the machine owner can enroll their first passkey remotely over HTTPS.
            let token = format!("airig_setup_{}", URL_SAFE_NO_PAD.encode(random_bytes::<24>()));
            let now = unix_ms();
            invites.insert(
                token.clone(),
                PendingInvite {
                    token: token.clone(),
                    label: "Primary Passkey".into(),
                    expires_at: now.saturating_add(24 * 60 * 60 * 1000),
                    bootstrap: true,
                },
            );
            if std::fs::write(&enroll_token_path, format!("{token}\n")).is_ok() {
                set_owner_only_perms(&enroll_token_path);
            }
            eprintln!(
                "[airig-auth] Passkey auth enabled with 0 passkeys registered. First-passkey bootstrap token saved to {}",
                enroll_token_path.display()
            );
        } else {
            let _ = std::fs::remove_file(&enroll_token_path);
        }

        Self {
            enabled,
            allow_loopback,
            allowed_rp_ids: rp_ids,
            state_path,
            enroll_token_path,
            inner: Mutex::new(AuthInner {
                state,
                challenges: HashMap::new(),
                invites,
            }),
        }
    }

    fn load_or_init_state(path: &Path) -> PersistedAuthState {
        if let Ok(raw) = std::fs::read_to_string(path)
            && let Ok(parsed) = serde_json::from_str::<PersistedAuthState>(&raw)
            && !parsed.hmac_secret_hex.is_empty()
            && !parsed.user_id_b64.is_empty()
        {
            return parsed;
        }
        let fresh = PersistedAuthState {
            user_id_b64: URL_SAFE_NO_PAD.encode(random_bytes::<32>()),
            hmac_secret_hex: hex_encode(&random_bytes::<32>()),
            credentials: Vec::new(),
            sessions: Vec::new(),
        };
        if let Ok(json) = serde_json::to_string_pretty(&fresh)
            && std::fs::write(path, json).is_ok()
        {
            set_owner_only_perms(path);
        }
        fresh
    }

    fn persist_locked(&self, state: &PersistedAuthState) {
        let tmp = self.state_path.with_extension("json.tmp");
        if let Ok(json) = serde_json::to_string_pretty(state)
            && std::fs::write(&tmp, json).is_ok()
        {
            set_owner_only_perms(&tmp);
            let _ = std::fs::rename(&tmp, &self.state_path);
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn allow_loopback(&self) -> bool {
        self.allow_loopback
    }

    pub fn allowed_rp_ids(&self) -> &[String] {
        &self.allowed_rp_ids
    }

    pub fn enroll_token_path(&self) -> &Path {
        &self.enroll_token_path
    }

    pub fn check_request(
        &self,
        peer_addr: SocketAddr,
        headers: &HashMap<String, String>,
    ) -> AuthCheckResult {
        if !self.enabled {
            return AuthCheckResult {
                authenticated: true,
                via_loopback: true,
                session_id: None,
                session_label: None,
                credential_id: None,
            };
        }

        if self.allow_loopback && is_direct_loopback_request(peer_addr, headers) {
            return AuthCheckResult {
                authenticated: true,
                via_loopback: true,
                session_id: None,
                session_label: Some("local loopback".into()),
                credential_id: None,
            };
        }

        if let Some(cookie) = extract_cookie_value(headers, SESSION_COOKIE_NAME)
            && let Some((sid, label, cred_id)) = self.verify_session_cookie(&cookie)
        {
            return AuthCheckResult {
                authenticated: true,
                via_loopback: false,
                session_id: Some(sid),
                session_label: Some(label),
                credential_id: Some(cred_id),
            };
        }

        AuthCheckResult {
            authenticated: false,
            via_loopback: false,
            session_id: None,
            session_label: None,
            credential_id: None,
        }
    }

    fn verify_session_cookie(&self, raw_cookie: &str) -> Option<(String, String, String)> {
        let (token_part, sig_part) = raw_cookie.split_once('.')?;
        if token_part.len() < 16 || sig_part.len() < 16 {
            return None;
        }
        let mut inner = self.inner.lock().unwrap();
        let expected_sig = URL_SAFE_NO_PAD.encode(hmac_sha256(
            inner.state.hmac_secret_hex.as_bytes(),
            token_part.as_bytes(),
        ));
        if !ct_eq(sig_part.as_bytes(), expected_sig.as_bytes()) {
            return None;
        }
        let token_hash = hex_encode(&sha256_bytes(token_part.as_bytes()));
        let now = unix_ms();
        let mut found = None;
        inner.state.sessions.retain_mut(|s| {
            if s.expires_at <= now {
                return false;
            }
            if ct_eq(s.token_hash.as_bytes(), token_hash.as_bytes()) {
                s.last_seen_at = now;
                found = Some((s.id.clone(), s.label.clone(), s.credential_id.clone()));
            }
            true
        });
        found
    }

    fn issue_session_locked(&self, inner: &mut AuthInner, cred_id: &str, label: &str) -> String {
        let now = unix_ms();
        inner.state.sessions.retain(|s| s.expires_at > now);
        while inner.state.sessions.len() >= MAX_ACTIVE_SESSIONS {
            inner.state.sessions.remove(0);
        }
        let token = URL_SAFE_NO_PAD.encode(random_bytes::<32>());
        let sig = URL_SAFE_NO_PAD.encode(hmac_sha256(
            inner.state.hmac_secret_hex.as_bytes(),
            token.as_bytes(),
        ));
        let session_id = format!("sess_{}", &hex_encode(&random_bytes::<8>()));
        inner.state.sessions.push(PersistedSession {
            id: session_id,
            token_hash: hex_encode(&sha256_bytes(token.as_bytes())),
            credential_id: cred_id.to_owned(),
            label: label.to_owned(),
            created_at: now,
            last_seen_at: now,
            expires_at: now.saturating_add(SESSION_TTL_MS),
        });
        self.persist_locked(&inner.state);
        format!("{token}.{sig}")
    }

    pub fn format_set_cookie(&self, cookie_val: &str, secure: bool) -> String {
        let max_age = SESSION_TTL_MS / 1000;
        let sec = if secure { "; Secure" } else { "" };
        format!(
            "Set-Cookie: {SESSION_COOKIE_NAME}={cookie_val}; Path=/; HttpOnly; SameSite=Lax; Max-Age={max_age}{sec}\r\n"
        )
    }

    pub fn format_clear_cookie(&self, secure: bool) -> String {
        let sec = if secure { "; Secure" } else { "" };
        format!(
            "Set-Cookie: {SESSION_COOKIE_NAME}=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0{sec}\r\n"
        )
    }

    pub fn logout_session(&self, headers: &HashMap<String, String>) -> bool {
        let Some(cookie) = extract_cookie_value(headers, SESSION_COOKIE_NAME) else {
            return false;
        };
        let Some((token_part, _)) = cookie.split_once('.') else {
            return false;
        };
        let token_hash = hex_encode(&sha256_bytes(token_part.as_bytes()));
        let mut inner = self.inner.lock().unwrap();
        let before = inner.state.sessions.len();
        inner
            .state
            .sessions
            .retain(|s| !ct_eq(s.token_hash.as_bytes(), token_hash.as_bytes()));
        let removed = inner.state.sessions.len() != before;
        if removed {
            self.persist_locked(&inner.state);
        }
        removed
    }

    pub fn resolve_rp_id(&self, origin: &str) -> Result<String, String> {
        let Some((_scheme, host)) = parse_origin_host(origin) else {
            return Err(format!(
                "Origin '{origin}' is not a valid WebAuthn secure domain origin (use HTTPS with a domain name like https://<host>.ts.net or https://ai-rig.example.com, or http://localhost)."
            ));
        };
        for allowed in &self.allowed_rp_ids {
            if host == *allowed || host.ends_with(&format!(".{allowed}")) {
                return Ok(allowed.clone());
            }
        }
        // If the host is a Tailscale MagicDNS domain (*.ts.net) or .local domain, allow it cleanly.
        if host.ends_with(".ts.net") || host.ends_with(".local") || host == "localhost" {
            return Ok(host);
        }
        Err(format!(
            "Origin host '{host}' is not in auth_rp_ids ({:?}). Add it to [gateway] auth_rp_ids in config/nodes.toml.",
            self.allowed_rp_ids
        ))
    }

    pub fn create_invite(&self, label: Option<&str>) -> Value {
        let mut inner = self.inner.lock().unwrap();
        let now = unix_ms();
        inner.invites.retain(|_, v| v.expires_at > now);
        let token = format!("airig_inv_{}", URL_SAFE_NO_PAD.encode(random_bytes::<24>()));
        let clean_label = label
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("New Device Passkey")
            .chars()
            .take(64)
            .collect::<String>();
        let expires_at = now.saturating_add(INVITE_TTL_MS);
        inner.invites.insert(
            token.clone(),
            PendingInvite {
                token: token.clone(),
                label: clean_label.clone(),
                expires_at,
                bootstrap: false,
            },
        );
        json!({
            "invite_token": token,
            "label": clean_label,
            "expires_at": expires_at,
            "expires_in_secs": INVITE_TTL_MS / 1000,
        })
    }

    pub fn status_json(
        &self,
        check: &AuthCheckResult,
        headers: &HashMap<String, String>,
        is_native_tls: bool,
        tls_info: &crate::tls::TlsRuntimeInfo,
    ) -> Value {
        let inner = self.inner.lock().unwrap();
        let creds_count = inner.state.credentials.len();
        let host = headers
            .get("host")
            .map(|h| extract_host_without_port(h))
            .unwrap_or_default();
        let is_https = is_request_https(is_native_tls, headers);
        let webauthn_capable_origin =
            (is_https && host.parse::<IpAddr>().is_err() && !host.is_empty()) || host == "localhost";
        json!({
            "enabled": self.enabled,
            "mode": "passkey_only",
            "authenticated": check.authenticated,
            "via_loopback": check.via_loopback,
            "allow_loopback": self.allow_loopback,
            "has_passkeys": creds_count > 0,
            "needs_setup": self.enabled && creds_count == 0,
            "credentials_count": creds_count,
            "session_label": check.session_label,
            "allowed_rp_ids": self.allowed_rp_ids,
            "request_host": host,
            "is_https": is_https,
            "webauthn_capable_origin": webauthn_capable_origin,
            "tls": tls_info,
        })
    }

    pub fn list_passkeys(&self) -> Vec<PasskeyPublicInfo> {
        let inner = self.inner.lock().unwrap();
        inner
            .state
            .credentials
            .iter()
            .map(|c| PasskeyPublicInfo {
                id: c.id.clone(),
                label: c.label.clone(),
                rp_id: c.rp_id.clone(),
                algorithm: c.algorithm,
                transports: c.transports.clone(),
                created_at: c.created_at,
                last_used_at: c.last_used_at,
            })
            .collect()
    }

    pub fn revoke_passkey(&self, id: &str, force: bool) -> Result<usize, String> {
        let mut inner = self.inner.lock().unwrap();
        if !force && inner.state.credentials.len() <= 1 {
            return Err(
                "Refusing to remove the last passkey without force=true (would lock out remote access)."
                    .into(),
            );
        }
        let Some(pos) = inner.state.credentials.iter().position(|c| c.id == id) else {
            return Err(format!("Passkey '{id}' not found."));
        };
        let removed = inner.state.credentials.remove(pos);
        let before_sessions = inner.state.sessions.len();
        inner
            .state
            .sessions
            .retain(|s| s.credential_id != removed.credential_id_b64);
        let revoked_sessions = before_sessions.saturating_sub(inner.state.sessions.len());
        self.persist_locked(&inner.state);
        Ok(revoked_sessions)
    }

    pub fn begin_registration(
        &self,
        origin: &str,
        label: Option<&str>,
        invite_token: Option<&str>,
        already_authenticated: bool,
    ) -> Result<Value, String> {
        let rp_id = self.resolve_rp_id(origin)?;
        let mut inner = self.inner.lock().unwrap();
        let now = unix_ms();
        inner.challenges.retain(|_, c| c.expires_at > now);
        inner.invites.retain(|_, v| v.expires_at > now);

        let mut verified_invite: Option<String> = None;
        let mut default_label = "Passkey".to_owned();
        if !already_authenticated {
            let Some(tok) = invite_token.map(str::trim).filter(|s| !s.is_empty()) else {
                return Err(if inner.state.credentials.is_empty() {
                    "First-time passkey setup requires the one-time setup token (see `airig-ctl auth invite` or ~/.local/share/ai-rig/enroll_token)."
                        .into()
                } else {
                    "Adding a new passkey requires an active passkey session or a single-use invite token (`airig-ctl auth invite`)."
                        .into()
                });
            };
            let matched = inner
                .invites
                .values()
                .find(|inv| ct_eq(inv.token.as_bytes(), tok.as_bytes()))
                .cloned();
            let Some(inv) = matched else {
                return Err("Invalid or expired passkey setup/invite token.".into());
            };
            if inv.bootstrap && !inner.state.credentials.is_empty() {
                return Err("Bootstrap token is no longer valid because a passkey is already registered.".into());
            }
            default_label = inv.label;
            verified_invite = Some(inv.token);
        }

        let clean_label = label
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.chars().take(64).collect::<String>())
            .unwrap_or(default_label);

        let challenge_b64 = URL_SAFE_NO_PAD.encode(random_bytes::<32>());
        let exclude_credentials: Vec<Value> = inner
            .state
            .credentials
            .iter()
            .filter(|c| c.rp_id == rp_id)
            .map(|c| {
                json!({
                    "type": "public-key",
                    "id": c.credential_id_b64,
                })
            })
            .collect();

        inner.challenges.insert(
            challenge_b64.clone(),
            PendingChallenge {
                kind: ChallengeKind::Register,
                rp_id: rp_id.clone(),
                origin: origin.to_owned(),
                label: Some(clean_label.clone()),
                invite_token: verified_invite,
                expires_at: now.saturating_add(CHALLENGE_TTL_MS),
            },
        );

        Ok(json!({
            "publicKey": {
                "challenge": challenge_b64,
                "rp": {
                    "name": "AI-Rig Local Inference",
                    "id": rp_id,
                },
                "user": {
                    "id": inner.state.user_id_b64,
                    "name": "owner@ai-rig.local",
                    "displayName": "AI-Rig Owner",
                },
                "pubKeyCredParams": [
                    { "type": "public-key", "alg": -7 },
                    { "type": "public-key", "alg": -257 },
                    { "type": "public-key", "alg": -8 },
                ],
                "timeout": 120000,
                "attestation": "none",
                "excludeCredentials": exclude_credentials,
                "authenticatorSelection": {
                    "residentKey": "preferred",
                    "requireResidentKey": false,
                    "userVerification": "preferred",
                }
            }
        }))
    }

    pub fn finish_registration(
        &self,
        origin: &str,
        payload: &Value,
    ) -> Result<(PasskeyPublicInfo, String), String> {
        let client_data_b64 = payload
            .pointer("/response/clientDataJSON")
            .and_then(Value::as_str)
            .ok_or("Missing response.clientDataJSON")?;
        let attestation_b64 = payload
            .pointer("/response/attestationObject")
            .and_then(Value::as_str)
            .ok_or("Missing response.attestationObject")?;

        let client_data_bytes = decode_b64url(client_data_b64)?;
        let client_data: Value = serde_json::from_slice(&client_data_bytes)
            .map_err(|e| format!("Invalid clientDataJSON: {e}"))?;
        let cd_type = client_data.get("type").and_then(Value::as_str).unwrap_or("");
        if cd_type != "webauthn.create" {
            return Err(format!("Unexpected clientData.type '{cd_type}'"));
        }
        let challenge_b64 = client_data
            .get("challenge")
            .and_then(Value::as_str)
            .ok_or("Missing challenge in clientDataJSON")?;
        let cd_origin = client_data
            .get("origin")
            .and_then(Value::as_str)
            .ok_or("Missing origin in clientDataJSON")?;

        let mut inner = self.inner.lock().unwrap();
        let now = unix_ms();
        let Some(pending) = inner.challenges.remove(challenge_b64) else {
            return Err("Unknown or expired registration challenge.".into());
        };
        if pending.expires_at <= now || pending.kind != ChallengeKind::Register {
            return Err("Registration challenge expired or invalid.".into());
        }
        if cd_origin != pending.origin || cd_origin != origin {
            return Err(format!(
                "Origin mismatch: expected '{}', got '{}'",
                pending.origin, cd_origin
            ));
        }

        let attestation_bytes = decode_b64url(attestation_b64)?;
        let parsed = parse_attestation_object(&attestation_bytes)?;

        let expected_rp_hash = sha256_bytes(pending.rp_id.as_bytes());
        if !ct_eq(&parsed.rp_id_hash, &expected_rp_hash) {
            return Err("Authenticator rpIdHash does not match expected RP ID.".into());
        }
        // UP (bit 0) must be set; AT (bit 6) must be set.
        if (parsed.flags & 0x01) == 0 {
            return Err("Authenticator did not confirm user presence (UP=0).".into());
        }
        if (parsed.flags & 0x40) == 0 {
            return Err("Attestation missing attested credential data (AT=0).".into());
        }

        // Validate that the COSE key is actually parseable and supported before storing it.
        let alg = validate_cose_public_key(&parsed.cose_key_bytes)?;
        let cred_id_b64 = URL_SAFE_NO_PAD.encode(&parsed.credential_id);

        if inner
            .state
            .credentials
            .iter()
            .any(|c| c.credential_id_b64 == cred_id_b64)
        {
            return Err("This passkey is already registered.".into());
        }

        // Consume invite token if one was used.
        if let Some(inv_tok) = pending.invite_token {
            inner.invites.remove(&inv_tok);
            let _ = std::fs::remove_file(&self.enroll_token_path);
        }

        let explicit_label = payload
            .get("label")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.chars().take(64).collect::<String>());
        let label = explicit_label
            .or(pending.label)
            .unwrap_or_else(|| "Passkey".to_owned());

        let transports: Vec<String> = payload
            .pointer("/response/transports")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default();

        let rec = PasskeyRecord {
            id: format!("pk_{}", hex_encode(&random_bytes::<6>())),
            credential_id_b64: cred_id_b64.clone(),
            label: label.clone(),
            rp_id: pending.rp_id,
            algorithm: alg,
            public_key_cose_b64: URL_SAFE_NO_PAD.encode(&parsed.cose_key_bytes),
            sign_count: parsed.sign_count,
            transports: transports.clone(),
            created_at: now,
            last_used_at: now,
        };
        let pub_info = PasskeyPublicInfo {
            id: rec.id.clone(),
            label: rec.label.clone(),
            rp_id: rec.rp_id.clone(),
            algorithm: rec.algorithm,
            transports: rec.transports.clone(),
            created_at: rec.created_at,
            last_used_at: rec.last_used_at,
        };
        inner.state.credentials.push(rec);
        let cookie_val = self.issue_session_locked(&mut inner, &cred_id_b64, &label);
        let _ = std::fs::remove_file(&self.enroll_token_path);
        Ok((pub_info, cookie_val))
    }

    pub fn begin_login(&self, origin: &str) -> Result<Value, String> {
        let rp_id = self.resolve_rp_id(origin)?;
        let mut inner = self.inner.lock().unwrap();
        let now = unix_ms();
        inner.challenges.retain(|_, c| c.expires_at > now);

        let allow_credentials: Vec<Value> = inner
            .state
            .credentials
            .iter()
            .filter(|c| c.rp_id == rp_id)
            .map(|c| {
                let mut obj = json!({
                    "type": "public-key",
                    "id": c.credential_id_b64,
                });
                if !c.transports.is_empty() {
                    obj["transports"] = json!(c.transports);
                }
                obj
            })
            .collect();

        if allow_credentials.is_empty() {
            return Err(format!(
                "No passkeys registered for '{rp_id}'. Enroll a passkey first using a setup or invite token."
            ));
        }

        let challenge_b64 = URL_SAFE_NO_PAD.encode(random_bytes::<32>());
        inner.challenges.insert(
            challenge_b64.clone(),
            PendingChallenge {
                kind: ChallengeKind::Login,
                rp_id: rp_id.clone(),
                origin: origin.to_owned(),
                label: None,
                invite_token: None,
                expires_at: now.saturating_add(CHALLENGE_TTL_MS),
            },
        );

        Ok(json!({
            "publicKey": {
                "challenge": challenge_b64,
                "rpId": rp_id,
                "timeout": 120000,
                "allowCredentials": allow_credentials,
                "userVerification": "preferred",
            }
        }))
    }

    pub fn finish_login(
        &self,
        origin: &str,
        payload: &Value,
    ) -> Result<(PasskeyPublicInfo, String), String> {
        let cred_id_b64 = payload
            .get("rawId")
            .or_else(|| payload.get("id"))
            .and_then(Value::as_str)
            .ok_or("Missing credential id")?;
        let client_data_b64 = payload
            .pointer("/response/clientDataJSON")
            .and_then(Value::as_str)
            .ok_or("Missing response.clientDataJSON")?;
        let auth_data_b64 = payload
            .pointer("/response/authenticatorData")
            .and_then(Value::as_str)
            .ok_or("Missing response.authenticatorData")?;
        let sig_b64 = payload
            .pointer("/response/signature")
            .and_then(Value::as_str)
            .ok_or("Missing response.signature")?;

        let client_data_bytes = decode_b64url(client_data_b64)?;
        let client_data: Value = serde_json::from_slice(&client_data_bytes)
            .map_err(|e| format!("Invalid clientDataJSON: {e}"))?;
        let cd_type = client_data.get("type").and_then(Value::as_str).unwrap_or("");
        if cd_type != "webauthn.get" {
            return Err(format!("Unexpected clientData.type '{cd_type}'"));
        }
        let challenge_b64 = client_data
            .get("challenge")
            .and_then(Value::as_str)
            .ok_or("Missing challenge in clientDataJSON")?;
        let cd_origin = client_data
            .get("origin")
            .and_then(Value::as_str)
            .ok_or("Missing origin in clientDataJSON")?;

        let mut inner = self.inner.lock().unwrap();
        let now = unix_ms();
        let Some(pending) = inner.challenges.remove(challenge_b64) else {
            return Err("Unknown or expired login challenge.".into());
        };
        if pending.expires_at <= now || pending.kind != ChallengeKind::Login {
            return Err("Login challenge expired or invalid.".into());
        }
        if cd_origin != pending.origin || cd_origin != origin {
            return Err(format!(
                "Origin mismatch: expected '{}', got '{}'",
                pending.origin, cd_origin
            ));
        }

        let auth_data = decode_b64url(auth_data_b64)?;
        if auth_data.len() < 37 {
            return Err("authenticatorData too short.".into());
        }
        let expected_rp_hash = sha256_bytes(pending.rp_id.as_bytes());
        if !ct_eq(&auth_data[0..32], &expected_rp_hash) {
            return Err("Authenticator rpIdHash mismatch.".into());
        }
        let flags = auth_data[32];
        if (flags & 0x01) == 0 {
            return Err("Authenticator did not confirm user presence (UP=0).".into());
        }
        let sign_count = u32::from_be_bytes([
            auth_data[33],
            auth_data[34],
            auth_data[35],
            auth_data[36],
        ]);

        let sig_bytes = decode_b64url(sig_b64)?;
        let client_data_hash = sha256_bytes(&client_data_bytes);
        let mut signed_msg = Vec::with_capacity(auth_data.len() + 32);
        signed_msg.extend_from_slice(&auth_data);
        signed_msg.extend_from_slice(&client_data_hash);

        let Some(cred_idx) = inner
            .state
            .credentials
            .iter()
            .position(|c| c.credential_id_b64 == cred_id_b64 && c.rp_id == pending.rp_id)
        else {
            return Err("Passkey credential not recognized for this RP ID.".into());
        };

        let cose_bytes = decode_b64url(&inner.state.credentials[cred_idx].public_key_cose_b64)?;
        verify_cose_signature(&cose_bytes, &signed_msg, &sig_bytes)?;

        // WebAuthn signCount rollback check (ignore when both are 0, e.g. synced iCloud/Google passkeys).
        let stored_count = inner.state.credentials[cred_idx].sign_count;
        if stored_count > 0 && sign_count > 0 && sign_count <= stored_count {
            return Err(format!(
                "Passkey signCount regression ({sign_count} <= {stored_count}); rejecting possible cloned authenticator."
            ));
        }

        let (pub_info, label, cred_b64) = {
            let c = &mut inner.state.credentials[cred_idx];
            if sign_count > 0 {
                c.sign_count = sign_count;
            }
            c.last_used_at = now;
            (
                PasskeyPublicInfo {
                    id: c.id.clone(),
                    label: c.label.clone(),
                    rp_id: c.rp_id.clone(),
                    algorithm: c.algorithm,
                    transports: c.transports.clone(),
                    created_at: c.created_at,
                    last_used_at: c.last_used_at,
                },
                c.label.clone(),
                c.credential_id_b64.clone(),
            )
        };
        let cookie_val = self.issue_session_locked(&mut inner, &cred_b64, &label);
        Ok((pub_info, cookie_val))
    }
}

fn decode_b64url(s: &str) -> Result<Vec<u8>, String> {
    let trimmed = s.trim().trim_end_matches('=');
    URL_SAFE_NO_PAD
        .decode(trimmed)
        .map_err(|e| format!("invalid base64url: {e}"))
}

struct ParsedAttestation {
    rp_id_hash: [u8; 32],
    flags: u8,
    sign_count: u32,
    credential_id: Vec<u8>,
    cose_key_bytes: Vec<u8>,
}

fn parse_attestation_object(bytes: &[u8]) -> Result<ParsedAttestation, String> {
    let val: CborValue = ciborium::from_reader(bytes)
        .map_err(|e| format!("failed to decode CBOR attestationObject: {e}"))?;
    let map = val
        .as_map()
        .ok_or("attestationObject CBOR root is not a map")?;
    let auth_data = map
        .iter()
        .find_map(|(k, v)| match (k.as_text(), v.as_bytes()) {
            (Some("authData"), Some(b)) => Some(b.as_slice()),
            _ => None,
        })
        .ok_or("attestationObject missing authData bytes")?;

    if auth_data.len() < 55 {
        return Err("attestation authData too short".into());
    }
    let mut rp_id_hash = [0u8; 32];
    rp_id_hash.copy_from_slice(&auth_data[0..32]);
    let flags = auth_data[32];
    let sign_count = u32::from_be_bytes([auth_data[33], auth_data[34], auth_data[35], auth_data[36]]);
    // Bytes 37..53 are AAGUID (16 bytes); 53..55 are credIdLen (big-endian u16).
    let cred_len = u16::from_be_bytes([auth_data[53], auth_data[54]]) as usize;
    let cred_end = 55usize
        .checked_add(cred_len)
        .ok_or("credentialId length overflow")?;
    if auth_data.len() <= cred_end {
        return Err("authData truncated before COSE public key".into());
    }
    let credential_id = auth_data[55..cred_end].to_vec();
    let cose_slice = &auth_data[cred_end..];
    // Re-serialize only the COSE key CBOR map (ignoring trailing WebAuthn extensions if any).
    let mut cursor = std::io::Cursor::new(cose_slice);
    let cose_val: CborValue = ciborium::from_reader(&mut cursor)
        .map_err(|e| format!("failed to parse COSE public key CBOR: {e}"))?;
    let mut cose_key_bytes = Vec::new();
    ciborium::into_writer(&cose_val, &mut cose_key_bytes)
        .map_err(|e| format!("failed to re-encode COSE public key: {e}"))?;

    Ok(ParsedAttestation {
        rp_id_hash,
        flags,
        sign_count,
        credential_id,
        cose_key_bytes,
    })
}

fn cose_map_get_int(entries: &[(CborValue, CborValue)], key: i128) -> Option<i128> {
    entries.iter().find_map(|(k, v)| {
        let ki = k.as_integer().map(i128::from)?;
        if ki == key {
            v.as_integer().map(i128::from)
        } else {
            None
        }
    })
}

fn cose_map_get_bytes<'a>(entries: &'a [(CborValue, CborValue)], key: i128) -> Option<&'a [u8]> {
    entries.iter().find_map(|(k, v)| {
        let ki = k.as_integer().map(i128::from)?;
        if ki == key {
            v.as_bytes().map(Vec::as_slice)
        } else {
            None
        }
    })
}

fn validate_cose_public_key(cose_bytes: &[u8]) -> Result<i64, String> {
    let val: CborValue = ciborium::from_reader(cose_bytes)
        .map_err(|e| format!("invalid COSE key CBOR: {e}"))?;
    let entries = val.as_map().ok_or("COSE key is not a CBOR map")?;
    let kty = cose_map_get_int(entries, 1).ok_or("COSE key missing kty (1)")?;
    let alg = cose_map_get_int(entries, 3).ok_or("COSE key missing alg (3)")?;
    match (kty, alg) {
        // EC2 + ES256 (P-256)
        (2, -7) => {
            let crv = cose_map_get_int(entries, -1).ok_or("ES256 COSE key missing crv")?;
            if crv != 1 {
                return Err(format!("Unsupported EC curve {crv}; expected P-256 (1)"));
            }
            let x = cose_map_get_bytes(entries, -2).ok_or("ES256 COSE key missing x")?;
            let y = cose_map_get_bytes(entries, -3).ok_or("ES256 COSE key missing y")?;
            if x.len() != 32 || y.len() != 32 {
                return Err("ES256 coordinates must be 32 bytes each".into());
            }
            let mut sec1 = [0u8; 65];
            sec1[0] = 0x04;
            sec1[1..33].copy_from_slice(x);
            sec1[33..65].copy_from_slice(y);
            p256::ecdsa::VerifyingKey::from_sec1_bytes(&sec1)
                .map_err(|e| format!("invalid P-256 public key: {e}"))?;
            Ok(-7)
        }
        // RSA + RS256
        (3, -257) => {
            let n = cose_map_get_bytes(entries, -1).ok_or("RS256 COSE key missing n")?;
            let e = cose_map_get_bytes(entries, -2).ok_or("RS256 COSE key missing e")?;
            rsa::RsaPublicKey::new(
                rsa::BigUint::from_bytes_be(n),
                rsa::BigUint::from_bytes_be(e),
            )
            .map_err(|err| format!("invalid RSA public key: {err}"))?;
            Ok(-257)
        }
        // OKP + EdDSA (Ed25519)
        (1, -8) => {
            let crv = cose_map_get_int(entries, -1).ok_or("EdDSA COSE key missing crv")?;
            if crv != 6 {
                return Err(format!("Unsupported OKP curve {crv}; expected Ed25519 (6)"));
            }
            let x = cose_map_get_bytes(entries, -2).ok_or("Ed25519 COSE key missing x")?;
            let arr: [u8; 32] = x
                .try_into()
                .map_err(|_| "Ed25519 public key must be 32 bytes")?;
            ed25519_dalek::VerifyingKey::from_bytes(&arr)
                .map_err(|e| format!("invalid Ed25519 public key: {e}"))?;
            Ok(-8)
        }
        _ => Err(format!(
            "Unsupported COSE key type/algorithm (kty={kty}, alg={alg}); supported: ES256 (-7), RS256 (-257), EdDSA (-8)."
        )),
    }
}

fn verify_cose_signature(cose_bytes: &[u8], signed_msg: &[u8], sig_bytes: &[u8]) -> Result<(), String> {
    let val: CborValue = ciborium::from_reader(cose_bytes)
        .map_err(|e| format!("invalid stored COSE key: {e}"))?;
    let entries = val.as_map().ok_or("stored COSE key is not a map")?;
    let kty = cose_map_get_int(entries, 1).ok_or("COSE key missing kty")?;
    let alg = cose_map_get_int(entries, 3).ok_or("COSE key missing alg")?;

    match (kty, alg) {
        (2, -7) => {
            use p256::ecdsa::{Signature, VerifyingKey, signature::Verifier};
            let x = cose_map_get_bytes(entries, -2).ok_or("ES256 missing x")?;
            let y = cose_map_get_bytes(entries, -3).ok_or("ES256 missing y")?;
            let mut sec1 = [0u8; 65];
            sec1[0] = 0x04;
            sec1[1..33].copy_from_slice(x);
            sec1[33..65].copy_from_slice(y);
            let vk = VerifyingKey::from_sec1_bytes(&sec1)
                .map_err(|e| format!("invalid P-256 key: {e}"))?;
            let sig = Signature::from_der(sig_bytes)
                .or_else(|_| Signature::from_slice(sig_bytes))
                .map_err(|e| format!("invalid ES256 signature encoding: {e}"))?;
            vk.verify(signed_msg, &sig)
                .map_err(|_| "Passkey ES256 signature verification failed.".to_owned())
        }
        (3, -257) => {
            use rsa::pkcs1v15::{Signature, VerifyingKey};
            use rsa::signature::Verifier;
            let n = cose_map_get_bytes(entries, -1).ok_or("RS256 missing n")?;
            let e = cose_map_get_bytes(entries, -2).ok_or("RS256 missing e")?;
            let pub_key = rsa::RsaPublicKey::new(
                rsa::BigUint::from_bytes_be(n),
                rsa::BigUint::from_bytes_be(e),
            )
            .map_err(|err| format!("invalid RSA key: {err}"))?;
            let vk = VerifyingKey::<Sha256>::new(pub_key);
            let sig = Signature::try_from(sig_bytes)
                .map_err(|err| format!("invalid RS256 signature: {err}"))?;
            vk.verify(signed_msg, &sig)
                .map_err(|_| "Passkey RS256 signature verification failed.".to_owned())
        }
        (1, -8) => {
            use ed25519_dalek::{Signature, Verifier, VerifyingKey};
            let x = cose_map_get_bytes(entries, -2).ok_or("Ed25519 missing x")?;
            let arr: [u8; 32] = x.try_into().map_err(|_| "Ed25519 key len != 32")?;
            let vk = VerifyingKey::from_bytes(&arr)
                .map_err(|e| format!("invalid Ed25519 key: {e}"))?;
            let sig = Signature::from_slice(sig_bytes)
                .map_err(|e| format!("invalid Ed25519 signature: {e}"))?;
            vk.verify(signed_msg, &sig)
                .map_err(|_| "Passkey Ed25519 signature verification failed.".to_owned())
        }
        _ => Err(format!("Unsupported COSE alg {alg}")),
    }
}
