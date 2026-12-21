use std::borrow::Cow;
use std::path::PathBuf;

pub struct WebAsset {
    pub content_type: &'static str,
    pub cache_control: &'static str,
    pub extra_headers: &'static str,
    pub body: Cow<'static, [u8]>,
}

const INDEX_HTML: &[u8] = include_bytes!("../web/index.html");
const STYLES_CSS: &[u8] = include_bytes!("../web/styles.css");
const APP_JS: &[u8] = include_bytes!("../web/app.js");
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

pub fn resolve_web_asset(route_path: &str) -> Option<WebAsset> {
    match route_path {
        "/" | "/index.html" | "/chat" | "/chat/" => Some(WebAsset {
            content_type: "text/html; charset=utf-8",
            cache_control: "no-cache",
            extra_headers: "",
            body: asset_bytes("index.html", INDEX_HTML),
        }),
        "/styles.css" => Some(WebAsset {
            content_type: "text/css; charset=utf-8",
            cache_control: "no-cache",
            extra_headers: "",
            body: asset_bytes("styles.css", STYLES_CSS),
        }),
        "/app.js" => Some(WebAsset {
            content_type: "application/javascript; charset=utf-8",
            cache_control: "no-cache",
            extra_headers: "",
            body: asset_bytes("app.js", APP_JS),
        }),
        "/markdown.js" => Some(WebAsset {
            content_type: "application/javascript; charset=utf-8",
            cache_control: "no-cache",
            extra_headers: "",
            body: asset_bytes("markdown.js", MARKDOWN_JS),
        }),
        "/manifest.webmanifest" => Some(WebAsset {
            content_type: "application/manifest+json; charset=utf-8",
            cache_control: "no-cache",
            extra_headers: "",
            body: asset_bytes("manifest.webmanifest", MANIFEST_JSON),
        }),
        "/sw.js" => Some(WebAsset {
            content_type: "application/javascript; charset=utf-8",
            cache_control: "no-cache",
            extra_headers: "Service-Worker-Allowed: /\r\n",
            body: asset_bytes("sw.js", SW_JS),
        }),
        "/icon.svg" | "/favicon.ico" => Some(WebAsset {
            content_type: "image/svg+xml",
            cache_control: "public, max-age=86400",
            extra_headers: "",
            body: asset_bytes("icon.svg", ICON_SVG),
        }),
        "/icon-192.png" => Some(WebAsset {
            content_type: "image/png",
            cache_control: "public, max-age=86400",
            extra_headers: "",
            body: asset_bytes("icon-192.png", ICON_192_PNG),
        }),
        "/icon-512.png" => Some(WebAsset {
            content_type: "image/png",
            cache_control: "public, max-age=86400",
            extra_headers: "",
            body: asset_bytes("icon-512.png", ICON_512_PNG),
        }),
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
        "txt" | "rs" | "py" | "js" | "ts" | "toml" | "yaml" | "yml" | "sh" | "c" | "cpp" | "h" => {
            "text/plain; charset=utf-8"
        }
        "md" => "text/markdown; charset=utf-8",
        "csv" => "text/csv; charset=utf-8",
        "json" => "application/json; charset=utf-8",
        _ => "application/octet-stream",
    }
}
