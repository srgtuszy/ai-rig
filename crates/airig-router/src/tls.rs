use airig_gguf::resolve_data_home;
use rcgen::{
    BasicConstraints, CertificateParams, DnType, ExtendedKeyUsagePurpose, IsCa, KeyPair,
    KeyUsagePurpose, SanType, date_time_ymd,
};
use serde::Serialize;
use std::io::BufReader;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::TcpStream;
use tokio_rustls::TlsAcceptor;
use tokio_rustls::server::TlsStream;

/// Unified transport stream so HTTP/1.1 handlers and SSE streams work identically
/// over both plain TCP (`http://`) and native rustls TLS (`https://`).
pub enum RouterStream {
    Plain(TcpStream),
    Tls(Box<TlsStream<TcpStream>>),
}

impl AsyncRead for RouterStream {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        match self.get_mut() {
            RouterStream::Plain(s) => Pin::new(s).poll_read(cx, buf),
            RouterStream::Tls(s) => Pin::new(s.as_mut()).poll_read(cx, buf),
        }
    }
}

impl AsyncWrite for RouterStream {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        match self.get_mut() {
            RouterStream::Plain(s) => Pin::new(s).poll_write(cx, buf),
            RouterStream::Tls(s) => Pin::new(s.as_mut()).poll_write(cx, buf),
        }
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        match self.get_mut() {
            RouterStream::Plain(s) => Pin::new(s).poll_flush(cx),
            RouterStream::Tls(s) => Pin::new(s.as_mut()).poll_flush(cx),
        }
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        match self.get_mut() {
            RouterStream::Plain(s) => Pin::new(s).poll_shutdown(cx),
            RouterStream::Tls(s) => Pin::new(s.as_mut()).poll_shutdown(cx),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TlsRuntimeInfo {
    pub enabled: bool,
    pub listen: Option<String>,
    pub mode: String,
    pub cert_path: Option<String>,
    pub ca_cert_path: Option<String>,
    pub ca_downloadable: bool,
    pub dns_names: Vec<String>,
}

impl Default for TlsRuntimeInfo {
    fn default() -> Self {
        Self {
            enabled: false,
            listen: None,
            mode: "disabled".into(),
            cert_path: None,
            ca_cert_path: None,
            ca_downloadable: false,
            dns_names: Vec::new(),
        }
    }
}

pub struct PreparedTls {
    pub acceptor: TlsAcceptor,
    pub info: TlsRuntimeInfo,
    pub ca_cert_pem: Option<String>,
}

pub fn default_tls_dir() -> PathBuf {
    std::env::var("AIRIG_TLS_DIR")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| resolve_data_home().join("tls"))
}

/// Best-effort discovery of local hostname, `.local`, Tailscale MagicDNS name, and local IPs
/// for SAN entries in auto-generated local certificates and default WebAuthn RP IDs.
pub fn discover_local_hostnames_and_ips() -> (Vec<String>, Vec<IpAddr>) {
    let mut dns = vec!["localhost".to_owned()];
    let mut ips: Vec<IpAddr> = vec![
        "127.0.0.1".parse().unwrap(),
        "::1".parse().unwrap(),
    ];

    if let Ok(raw_host) = std::fs::read_to_string("/etc/hostname") {
        let host = raw_host.trim().to_ascii_lowercase();
        if !host.is_empty() && host != "localhost" {
            push_unique(&mut dns, host.clone());
            if !host.contains('.') {
                push_unique(&mut dns, format!("{host}.local"));
            }
        }
    }

    // Best-effort Tailscale MagicDNS + IP discovery via `tailscale status --json` (fast local UNIX socket).
    if let Ok(out) = std::process::Command::new("tailscale")
        .args(["status", "--json"])
        .output()
        && out.status.success()
        && let Ok(v) = serde_json::from_slice::<serde_json::Value>(&out.stdout)
        && let Some(self_obj) = v.get("Self")
    {
        if let Some(name) = self_obj.get("DNSName").and_then(|s| s.as_str()) {
            let trimmed = name.trim().trim_end_matches('.').to_ascii_lowercase();
            if !trimmed.is_empty() {
                push_unique(&mut dns, trimmed);
            }
        }
        if let Some(arr) = self_obj.get("TailscaleIPs").and_then(|a| a.as_array()) {
            for ip_val in arr {
                if let Some(ip_str) = ip_val.as_str()
                    && let Ok(ip) = ip_str.parse::<IpAddr>()
                    && !ips.contains(&ip)
                {
                    ips.push(ip);
                }
            }
        }
    }

    // Best-effort LAN IP discovery via `hostname -I`.
    if let Ok(out) = std::process::Command::new("hostname").arg("-I").output()
        && out.status.success()
    {
        for tok in String::from_utf8_lossy(&out.stdout).split_whitespace() {
            if let Ok(ip) = tok.parse::<IpAddr>()
                && !ips.contains(&ip)
            {
                ips.push(ip);
            }
        }
    }

    (dns, ips)
}

fn push_unique(vec: &mut Vec<String>, val: String) {
    if !val.is_empty() && !vec.iter().any(|x| x.eq_ignore_ascii_case(&val)) {
        vec.push(val);
    }
}

fn set_owner_only_perms(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
}

fn load_acceptor_from_pem(cert_pem: &str, key_pem: &str) -> Result<TlsAcceptor, String> {
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let mut cert_reader = BufReader::new(cert_pem.as_bytes());
    let certs: Vec<_> = rustls_pemfile::certs(&mut cert_reader)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("failed to parse TLS certificate PEM: {e}"))?;
    if certs.is_empty() {
        return Err("TLS certificate PEM contains no certificates".into());
    }

    let mut key_reader = BufReader::new(key_pem.as_bytes());
    let key = rustls_pemfile::private_key(&mut key_reader)
        .map_err(|e| format!("failed to parse TLS private key PEM: {e}"))?
        .ok_or_else(|| "TLS private key PEM contains no private key".to_owned())?;

    let mut cfg = rustls::ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| format!("failed to configure TLS protocol versions: {e}"))?
        .with_no_client_auth()
        .with_single_cert(certs, key)
        .map_err(|e| format!("failed to build rustls ServerConfig: {e}"))?;
    cfg.alpn_protocols = vec![b"http/1.1".to_vec()];
    Ok(TlsAcceptor::from(Arc::new(cfg)))
}

/// Generate a persistent local Root CA (`ca.crt`/`ca.key`) and CA-signed leaf cert (`server.crt`/`server.key`)
/// covering `localhost`, `.local`, Tailscale MagicDNS, LAN IPs, and Tailscale IPs.
pub fn ensure_local_ca_and_leaf(
    tls_dir: &Path,
    extra_dns: &[String],
) -> Result<(PathBuf, PathBuf, PathBuf, String, Vec<String>), String> {
    std::fs::create_dir_all(tls_dir)
        .map_err(|e| format!("create TLS dir {}: {e}", tls_dir.display()))?;

    let ca_cert_path = tls_dir.join("ca.crt");
    let ca_key_path = tls_dir.join("ca.key");
    let leaf_cert_path = tls_dir.join("server.crt");
    let leaf_key_path = tls_dir.join("server.key");
    let manifest_path = tls_dir.join("sans.json");

    let (mut dns_names, ips) = discover_local_hostnames_and_ips();
    for d in extra_dns {
        let trimmed = d.trim().to_ascii_lowercase();
        if !trimmed.is_empty() {
            push_unique(&mut dns_names, trimmed);
        }
    }

    let desired_sans = serde_json::json!({
        "v": 2,
        "leaf_max_days": 391,
        "dns": dns_names,
        "ips": ips.iter().map(|i| i.to_string()).collect::<Vec<_>>(),
    });
    let desired_sans_str = desired_sans.to_string();

    if ca_cert_path.exists()
        && leaf_cert_path.exists()
        && leaf_key_path.exists()
        && std::fs::read_to_string(&manifest_path)
            .ok()
            .is_some_and(|s| s.trim() == desired_sans_str)
    {
        let ca_pem = std::fs::read_to_string(&ca_cert_path)
            .map_err(|e| format!("read {}: {e}", ca_cert_path.display()))?;
        return Ok((leaf_cert_path, leaf_key_path, ca_cert_path, ca_pem, dns_names));
    }

    // Build or load local Root CA.
    let (ca_cert, ca_key, ca_pem) = if ca_cert_path.exists() && ca_key_path.exists() {
        let ca_key_pem = std::fs::read_to_string(&ca_key_path)
            .map_err(|e| format!("read {}: {e}", ca_key_path.display()))?;
        let kp = KeyPair::from_pem(&ca_key_pem)
            .map_err(|e| format!("parse {}: {e}", ca_key_path.display()))?;
        let mut p = CertificateParams::default();
        p.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        p.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign];
        p.distinguished_name
            .push(DnType::CommonName, "AI-Rig Local Root CA");
        p.distinguished_name
            .push(DnType::OrganizationName, "AI-Rig Local");
        p.not_before = date_time_ymd(2025, 1, 1);
        p.not_after = date_time_ymd(2035, 12, 31);
        let cert = p
            .self_signed(&kp)
            .map_err(|e| format!("reconstruct CA cert: {e}"))?;
        let pem = std::fs::read_to_string(&ca_cert_path).unwrap_or_else(|_| cert.pem());
        (cert, kp, pem)
    } else {
        let kp = KeyPair::generate().map_err(|e| format!("generate CA key: {e}"))?;
        let mut p = CertificateParams::default();
        p.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        p.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign];
        p.distinguished_name
            .push(DnType::CommonName, "AI-Rig Local Root CA");
        p.distinguished_name
            .push(DnType::OrganizationName, "AI-Rig Local");
        p.not_before = date_time_ymd(2025, 1, 1);
        p.not_after = date_time_ymd(2035, 12, 31);
        let cert = p
            .self_signed(&kp)
            .map_err(|e| format!("self-sign CA cert: {e}"))?;
        let pem = cert.pem();
        std::fs::write(&ca_cert_path, &pem)
            .map_err(|e| format!("write {}: {e}", ca_cert_path.display()))?;
        std::fs::write(&ca_key_path, kp.serialize_pem())
            .map_err(|e| format!("write {}: {e}", ca_key_path.display()))?;
        set_owner_only_perms(&ca_key_path);
        (cert, kp, pem)
    };

    // Build CA-signed server leaf certificate with Apple/Chrome-compliant <= 398-day validity
    // (macOS/iOS reject TLS leaf certificates longer than 825 days even for trusted custom CAs).
    let leaf_key = KeyPair::generate().map_err(|e| format!("generate leaf key: {e}"))?;
    let mut leaf_params = CertificateParams::default();
    leaf_params.is_ca = IsCa::NoCa;
    leaf_params.key_usages = vec![
        KeyUsagePurpose::DigitalSignature,
        KeyUsagePurpose::KeyEncipherment,
    ];
    leaf_params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ServerAuth];
    leaf_params.use_authority_key_identifier_extension = true;
    let now = std::time::SystemTime::now();
    let one_day = std::time::Duration::from_secs(24 * 3600);
    let valid_days = std::time::Duration::from_secs(390 * 24 * 3600);
    leaf_params.not_before = now.checked_sub(one_day).unwrap_or(now).into();
    leaf_params.not_after = now.checked_add(valid_days).unwrap_or(now).into();
    let cn = dns_names
        .iter()
        .find(|d| d.contains('.'))
        .cloned()
        .unwrap_or_else(|| "localhost".to_owned());
    leaf_params
        .distinguished_name
        .push(DnType::CommonName, cn);
    leaf_params
        .distinguished_name
        .push(DnType::OrganizationName, "AI-Rig Local");

    for d in &dns_names {
        if let Ok(ia5) = d.clone().try_into() {
            leaf_params.subject_alt_names.push(SanType::DnsName(ia5));
        }
    }
    for ip in &ips {
        leaf_params.subject_alt_names.push(SanType::IpAddress(*ip));
    }

    let leaf_cert = leaf_params
        .signed_by(&leaf_key, &ca_cert, &ca_key)
        .map_err(|e| format!("sign leaf cert: {e}"))?;
    // Full chain: leaf + CA so clients that trust CA can verify immediately.
    let full_chain = format!("{}\n{}", leaf_cert.pem(), ca_pem);
    std::fs::write(&leaf_cert_path, &full_chain)
        .map_err(|e| format!("write {}: {e}", leaf_cert_path.display()))?;
    std::fs::write(&leaf_key_path, leaf_key.serialize_pem())
        .map_err(|e| format!("write {}: {e}", leaf_key_path.display()))?;
    set_owner_only_perms(&leaf_key_path);
    let _ = std::fs::write(&manifest_path, desired_sans_str);

    Ok((leaf_cert_path, leaf_key_path, ca_cert_path, ca_pem, dns_names))
}

/// Prepare a `TlsAcceptor` from explicit cert/key files, an auto-discovered Tailscale cert pair
/// (`~/.local/share/ai-rig/tls/tailscale.{crt,key}`), or an auto-generated local CA + leaf cert.
pub fn prepare_tls(
    listen_addr: &str,
    cert_path: Option<&str>,
    key_path: Option<&str>,
    auto_self_signed: bool,
    extra_dns: &[String],
) -> Result<PreparedTls, String> {
    if let (Some(cp), Some(kp)) = (cert_path, key_path) {
        let cert_pem =
            std::fs::read_to_string(cp).map_err(|e| format!("read TLS cert {cp}: {e}"))?;
        let key_pem = std::fs::read_to_string(kp).map_err(|e| format!("read TLS key {kp}: {e}"))?;
        let acceptor = load_acceptor_from_pem(&cert_pem, &key_pem)?;
        let (dns_names, _) = discover_local_hostnames_and_ips();
        return Ok(PreparedTls {
            acceptor,
            info: TlsRuntimeInfo {
                enabled: true,
                listen: Some(listen_addr.to_owned()),
                mode: "custom_pem".into(),
                cert_path: Some(cp.to_owned()),
                ca_cert_path: None,
                ca_downloadable: false,
                dns_names,
            },
            ca_cert_pem: None,
        });
    }

    let tls_dir = default_tls_dir();
    let ts_cert = tls_dir.join("tailscale.crt");
    let ts_key = tls_dir.join("tailscale.key");
    if ts_cert.exists() && ts_key.exists() {
        let cert_pem = std::fs::read_to_string(&ts_cert)
            .map_err(|e| format!("read {}: {e}", ts_cert.display()))?;
        let key_pem = std::fs::read_to_string(&ts_key)
            .map_err(|e| format!("read {}: {e}", ts_key.display()))?;
        let acceptor = load_acceptor_from_pem(&cert_pem, &key_pem)?;
        let (dns_names, _) = discover_local_hostnames_and_ips();
        return Ok(PreparedTls {
            acceptor,
            info: TlsRuntimeInfo {
                enabled: true,
                listen: Some(listen_addr.to_owned()),
                mode: "tailscale_cert".into(),
                cert_path: Some(ts_cert.display().to_string()),
                ca_cert_path: None,
                ca_downloadable: false,
                dns_names,
            },
            ca_cert_pem: None,
        });
    }

    if !auto_self_signed {
        return Err(
            "tls_listen is set but neither tls_cert/tls_key nor tls_auto_self_signed is configured"
                .into(),
        );
    }

    let (leaf_cert, leaf_key, ca_cert, ca_pem, dns_names) =
        ensure_local_ca_and_leaf(&tls_dir, extra_dns)?;
    let cert_pem = std::fs::read_to_string(&leaf_cert)
        .map_err(|e| format!("read {}: {e}", leaf_cert.display()))?;
    let key_pem = std::fs::read_to_string(&leaf_key)
        .map_err(|e| format!("read {}: {e}", leaf_key.display()))?;
    let acceptor = load_acceptor_from_pem(&cert_pem, &key_pem)?;

    Ok(PreparedTls {
        acceptor,
        info: TlsRuntimeInfo {
            enabled: true,
            listen: Some(listen_addr.to_owned()),
            mode: "local_ca".into(),
            cert_path: Some(leaf_cert.display().to_string()),
            ca_cert_path: Some(ca_cert.display().to_string()),
            ca_downloadable: true,
            dns_names,
        },
        ca_cert_pem: Some(ca_pem),
    })
}
