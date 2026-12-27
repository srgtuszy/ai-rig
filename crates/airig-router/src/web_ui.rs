use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::path::PathBuf;
use std::sync::OnceLock;

pub struct WebAsset {
    pub content_type: &'static str,
    pub cache_control: &'static str,
    pub extra_headers: &'static str,
    pub body: Cow<'static, [u8]>,
}

const INDEX_HTML: &[u8] = include_bytes!("../web/index.html");
const STYLES_CSS: &[u8] = include_bytes!("../web/styles.css");
const APP_JS: &[u8] = include_bytes!("../web/app.js");
const LIVE_JS: &[u8] = include_bytes!("../web/live.js");
const DASHBOARD_JS: &[u8] = include_bytes!("../web/dashboard.js");
const MARKDOWN_JS: &[u8] = include_bytes!("../web/markdown.js");
const MANIFEST_JSON: &[u8] = include_bytes!("../web/manifest.webmanifest");
const SW_JS: &[u8] = include_bytes!("../web/sw.js");
const ICON_SVG: &[u8] = include_bytes!("../web/icon.svg");
const ICON_192_PNG: &[u8] = include_bytes!("../web/icon-192.png");
const ICON_512_PNG: &[u8] = include_bytes!("../web/icon-512.png");

fn load_dev_override(rel_name: &str) -> Option<Vec<u8>> {
    let dir = std::env::var("AIRIG_WEB_DIR").ok()?;
    let trimmed = dir.trim();
    if trimmed.is_empty() {
        return None;
    }
    let path = PathBuf::from(trimmed).join(rel_name);
    std::fs::read(path).ok()
}

fn asset_bytes(rel_name: &str, embedded: &'static [u8]) -> Cow<'static, [u8]> {
    if let Some(live) = load_dev_override(rel_name) {
        Cow::Owned(live)
    } else {
        Cow::Borrowed(embedded)
    }
}

fn embedded_base_digest() -> [u8; 32] {
    static DIGEST: OnceLock<[u8; 32]> = OnceLock::new();
    *DIGEST.get_or_init(|| {
        let mut h = Sha256::new();
        for chunk in [
            INDEX_HTML,
            STYLES_CSS,
            APP_JS,
            LIVE_JS,
            DASHBOARD_JS,
            MARKDOWN_JS,
            MANIFEST_JSON,
            SW_JS,
        ] {
            h.update((chunk.len() as u64).to_le_bytes());
            h.update(chunk);
        }
        h.finalize().into()
    })
}

pub fn current_web_ui_version() -> String {
    let mut h = Sha256::new();
    let has_dev_dir = std::env::var("AIRIG_WEB_DIR")
        .ok()
        .is_some_and(|d| !d.trim().is_empty());
    if has_dev_dir {
        for (name, emb) in [
            ("index.html", INDEX_HTML),
            ("styles.css", STYLES_CSS),
            ("app.js", APP_JS),
            ("live.js", LIVE_JS),
            ("dashboard.js", DASHBOARD_JS),
            ("markdown.js", MARKDOWN_JS),
            ("manifest.webmanifest", MANIFEST_JSON),
            ("sw.js", SW_JS),
        ] {
            let b = asset_bytes(name, emb);
            h.update((b.len() as u64).to_le_bytes());
            h.update(b.as_ref());
        }
    } else {
        h.update(embedded_base_digest());
    }
    if let Some(theme_dir) = resolve_custom_theme_dir()
        && let Ok(meta) = std::fs::metadata(theme_dir.join("custom.css"))
    {
        h.update(meta.len().to_le_bytes());
        if let Ok(mtime) = meta.modified()
            && let Ok(dur) = mtime.duration_since(std::time::UNIX_EPOCH)
        {
            h.update(dur.as_nanos().to_le_bytes());
        }
    }
    let digest: [u8; 32] = h.finalize().into();
    let mut hex = String::with_capacity(12);
    for &b in &digest[..6] {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

fn stamp_ui_version(raw: Cow<'static, [u8]>, ver: &str) -> Cow<'static, [u8]> {
    if let Ok(text) = std::str::from_utf8(raw.as_ref())
        && text.contains("__AIRIG_UI_VERSION__")
    {
        return Cow::Owned(text.replace("__AIRIG_UI_VERSION__", ver).into_bytes());
    }
    raw
}

const MAX_CUSTOM_CSS_BYTES: u64 = 2 * 1024 * 1024;
const MAX_CUSTOM_ASSET_BYTES: u64 = 16 * 1024 * 1024;

pub fn resolve_custom_theme_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("AIRIG_THEME_DIR") {
        let trimmed = dir.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed).join("ai-rig").join("theme"));
        }
    }
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config").join("ai-rig").join("theme"))
}

fn load_custom_theme_file(dir: &std::path::Path, rel_name: &str, max_bytes: u64) -> Option<Vec<u8>> {
    if rel_name.is_empty()
        || rel_name.starts_with('.')
        || rel_name.contains('/')
        || rel_name.contains('\\')
        || rel_name.contains("..")
        || rel_name.contains('\0')
    {
        return None;
    }
    let canon_dir = std::fs::canonicalize(dir).ok()?;
    let candidate = canon_dir.join(rel_name);
    let canon_file = std::fs::canonicalize(&candidate).ok()?;
    if !canon_file.starts_with(&canon_dir) {
        return None;
    }
    let meta = std::fs::metadata(&canon_file).ok()?;
    if !meta.is_file() || meta.len() > max_bytes {
        return None;
    }
    std::fs::read(&canon_file).ok()
}

fn custom_asset_mime(filename: &str) -> &'static str {
    let ext = filename
        .rsplit('.')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "css" => "text/css; charset=utf-8",
        "woff2" => "font/woff2",
        "woff" => "font/woff",
        "ttf" => "font/ttf",
        "otf" => "font/otf",
        "ico" => "image/x-icon",
        _ => infer_mime_type(None, filename),
    }
}

pub fn resolve_custom_web_asset_from_dir(
    route_path: &str,
    theme_dir: Option<&std::path::Path>,
) -> Option<WebAsset> {
    if route_path == "/custom/theme.css" {
        let body: Cow<'static, [u8]> = theme_dir
            .and_then(|d| load_custom_theme_file(d, "custom.css", MAX_CUSTOM_CSS_BYTES))
            .map(Cow::Owned)
            .unwrap_or(Cow::Borrowed(&[]));
        return Some(WebAsset {
            content_type: "text/css; charset=utf-8",
            cache_control: "no-cache",
            extra_headers: "",
            body,
        });
    }
    let rel_name = route_path.strip_prefix("/custom/")?;
    let dir = theme_dir?;
    let bytes = load_custom_theme_file(dir, rel_name, MAX_CUSTOM_ASSET_BYTES)?;
    let content_type = custom_asset_mime(rel_name);
    let cache_control = if rel_name.to_ascii_lowercase().ends_with(".css") {
        "no-cache"
    } else {
        "public, max-age=3600"
    };
    Some(WebAsset {
        content_type,
        cache_control,
        extra_headers: "",
        body: Cow::Owned(bytes),
    })
}

fn sanitize_host_key(raw_host: &str) -> Option<String> {
    let trimmed = raw_host.trim().to_ascii_lowercase();
    let host = if trimmed.starts_with('[') {
        trimmed.split(']').next()?.trim_start_matches('[')
    } else {
        trimmed.split(':').next()?
    };
    let host = host.trim_end_matches('.');
    if host.is_empty()
        || host.starts_with('.')
        || host.contains("..")
        || !host
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'.')
    {
        return None;
    }
    Some(host.to_owned())
}

fn load_host_brand_override(
    theme_dir: Option<&std::path::Path>,
    host: Option<&str>,
    filename: &str,
) -> Option<Vec<u8>> {
    let dir = theme_dir?;
    if let Some(clean_host) = host.and_then(sanitize_host_key) {
        let hosts_dir = dir.join("hosts");
        if let Some(bytes) =
            load_custom_theme_file(&hosts_dir.join(&clean_host), filename, MAX_CUSTOM_ASSET_BYTES)
        {
            return Some(bytes);
        }
        if let Some((first_label, _)) = clean_host.split_once('.')
            && !first_label.is_empty()
            && let Some(bytes) = load_custom_theme_file(
                &hosts_dir.join(first_label),
                filename,
                MAX_CUSTOM_ASSET_BYTES,
            )
        {
            return Some(bytes);
        }
    }
    load_custom_theme_file(dir, filename, MAX_CUSTOM_ASSET_BYTES)
}

pub fn resolve_web_asset(route_path: &str) -> Option<WebAsset> {
    resolve_web_asset_for_host(route_path, None)
}

pub fn resolve_web_asset_for_host(route_path: &str, host: Option<&str>) -> Option<WebAsset> {
    let dir = resolve_custom_theme_dir();
    resolve_web_asset_from_theme_dir(route_path, host, dir.as_deref())
}

pub fn resolve_web_asset_from_theme_dir(
    route_path: &str,
    host: Option<&str>,
    theme_dir: Option<&std::path::Path>,
) -> Option<WebAsset> {
    let route_path = route_path.split('?').next().unwrap_or(route_path);
    if route_path.starts_with("/custom/") {
        return resolve_custom_web_asset_from_dir(route_path, theme_dir);
    }
    let ui_ver = current_web_ui_version();
    match route_path {
        "/" | "/index.html" | "/chat" | "/chat/" | "/dashboard" | "/dashboard/" => Some(WebAsset {
            content_type: "text/html; charset=utf-8",
            cache_control: "no-store, must-revalidate",
            extra_headers: "",
            body: stamp_ui_version(asset_bytes("index.html", INDEX_HTML), &ui_ver),
        }),
        "/styles.css" => Some(WebAsset {
            content_type: "text/css; charset=utf-8",
            cache_control: "no-store, must-revalidate",
            extra_headers: "",
            body: asset_bytes("styles.css", STYLES_CSS),
        }),
        "/app.js" => Some(WebAsset {
            content_type: "application/javascript; charset=utf-8",
            cache_control: "no-store, must-revalidate",
            extra_headers: "",
            body: stamp_ui_version(asset_bytes("app.js", APP_JS), &ui_ver),
        }),
        "/live.js" => Some(WebAsset {
            content_type: "application/javascript; charset=utf-8",
            cache_control: "no-store, must-revalidate",
            extra_headers: "",
            body: stamp_ui_version(asset_bytes("live.js", LIVE_JS), &ui_ver),
        }),
        "/dashboard.js" => Some(WebAsset {
            content_type: "application/javascript; charset=utf-8",
            cache_control: "no-store, must-revalidate",
            extra_headers: "",
            body: asset_bytes("dashboard.js", DASHBOARD_JS),
        }),
        "/markdown.js" => Some(WebAsset {
            content_type: "application/javascript; charset=utf-8",
            cache_control: "no-store, must-revalidate",
            extra_headers: "",
            body: asset_bytes("markdown.js", MARKDOWN_JS),
        }),
        "/manifest.webmanifest" => {
            let body = load_host_brand_override(theme_dir, host, "manifest.webmanifest")
                .map(Cow::Owned)
                .unwrap_or_else(|| asset_bytes("manifest.webmanifest", MANIFEST_JSON));
            Some(WebAsset {
                content_type: "application/manifest+json; charset=utf-8",
                cache_control: "no-store, must-revalidate",
                extra_headers: "",
                body,
            })
        }
        "/sw.js" => Some(WebAsset {
            content_type: "application/javascript; charset=utf-8",
            cache_control: "no-store, must-revalidate",
            extra_headers: "Service-Worker-Allowed: /\r\n",
            body: stamp_ui_version(asset_bytes("sw.js", SW_JS), &ui_ver),
        }),
        "/icon.svg" | "/favicon.ico" => {
            if let Some(bytes) = load_host_brand_override(theme_dir, host, "icon.svg") {
                return Some(WebAsset {
                    content_type: "image/svg+xml",
                    cache_control: "no-cache",
                    extra_headers: "",
                    body: Cow::Owned(bytes),
                });
            }
            if let Some(bytes) = load_host_brand_override(theme_dir, host, "icon-192.png") {
                return Some(WebAsset {
                    content_type: "image/png",
                    cache_control: "no-cache",
                    extra_headers: "",
                    body: Cow::Owned(bytes),
                });
            }
            Some(WebAsset {
                content_type: "image/svg+xml",
                cache_control: "public, max-age=86400",
                extra_headers: "",
                body: asset_bytes("icon.svg", ICON_SVG),
            })
        }
        "/icon-192.png" => {
            if let Some(bytes) = load_host_brand_override(theme_dir, host, "icon-192.png") {
                return Some(WebAsset {
                    content_type: "image/png",
                    cache_control: "no-cache",
                    extra_headers: "",
                    body: Cow::Owned(bytes),
                });
            }
            Some(WebAsset {
                content_type: "image/png",
                cache_control: "public, max-age=86400",
                extra_headers: "",
                body: asset_bytes("icon-192.png", ICON_192_PNG),
            })
        }
        "/icon-512.png" => {
            if let Some(bytes) = load_host_brand_override(theme_dir, host, "icon-512.png") {
                return Some(WebAsset {
                    content_type: "image/png",
                    cache_control: "no-cache",
                    extra_headers: "",
                    body: Cow::Owned(bytes),
                });
            }
            Some(WebAsset {
                content_type: "image/png",
                cache_control: "public, max-age=86400",
                extra_headers: "",
                body: asset_bytes("icon-512.png", ICON_512_PNG),
            })
        }
        _ => None,
    }
}

pub fn infer_mime_type(explicit: Option<&str>, filename: &str) -> &'static str {
    if let Some(m) = explicit {
        match m.trim().to_ascii_lowercase().as_str() {
            "image/png" => return "image/png",
            "image/jpeg" | "image/jpg" => return "image/jpeg",
            "image/webp" => return "image/webp",
            "image/gif" => return "image/gif",
            "image/bmp" => return "image/bmp",
            "image/tiff" => return "image/tiff",
            "image/svg+xml" => return "image/svg+xml",
            "application/pdf" => return "application/pdf",
            "text/plain" => return "text/plain; charset=utf-8",
            "text/markdown" => return "text/markdown; charset=utf-8",
            "text/csv" => return "text/csv; charset=utf-8",
            "application/json" => return "application/json; charset=utf-8",
            "audio/wav" | "audio/wave" | "audio/x-wav" => return "audio/wav",
            "audio/webm" => return "audio/webm",
            "audio/ogg" => return "audio/ogg",
            "audio/mpeg" | "audio/mp3" => return "audio/mpeg",
            "audio/mp4" | "audio/m4a" | "audio/x-m4a" => return "audio/mp4",
            "audio/flac" => return "audio/flac",
            _ => {}
        }
    }
    let ext = filename
        .rsplit('.')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "bmp" => "image/bmp",
        "tif" | "tiff" => "image/tiff",
        "svg" => "image/svg+xml",
        "pdf" => "application/pdf",
        "wav" => "audio/wav",
        "webm" => "audio/webm",
        "ogg" | "opus" => "audio/ogg",
        "mp3" => "audio/mpeg",
        "m4a" | "mp4" => "audio/mp4",
        "flac" => "audio/flac",
        "txt" | "rs" | "py" | "js" | "ts" | "toml" | "yaml" | "yml" | "sh" | "c" | "cpp" | "h" => {
            "text/plain; charset=utf-8"
        }
        "md" => "text/markdown; charset=utf-8",
        "csv" => "text/csv; charset=utf-8",
        "json" => "application/json; charset=utf-8",
        _ => "application/octet-stream",
    }
}
