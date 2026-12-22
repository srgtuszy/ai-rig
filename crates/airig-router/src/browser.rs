use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::{Ipv4Addr, TcpStream};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};
use tungstenite::{Message, connect};

pub struct StealthBrowseOptions {
    pub chrome_bin: PathBuf,
    pub url: String,
    pub wait_ms: u64,
    pub profile_dir: Option<PathBuf>,
    pub persist_profile: bool,
    pub locale: String,
    pub accept_lang: String,
    pub window_size: String,
    pub max_wait_ms: u64,
}

pub struct StealthBrowseResult {
    pub html: String,
    pub final_url: String,
    pub title: String,
    pub blocked_by_challenge: bool,
    pub challenge_reason: Option<String>,
}

struct ChildGuard {
    child: Option<Child>,
    kill_group: bool,
}

impl ChildGuard {
    fn new(child: Child, kill_group: bool) -> Self {
        Self {
            child: Some(child),
            kill_group,
        }
    }

    fn try_wait(&mut self) -> std::io::Result<Option<std::process::ExitStatus>> {
        match self.child.as_mut() {
            Some(child) => child.try_wait(),
            None => Ok(None),
        }
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            if self.kill_group {
                let pid = child.id();
                unsafe {
                    libc::kill(-(pid as i32), libc::SIGKILL);
                }
            }
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

struct XvfbGuard {
    _child: ChildGuard,
    display: u32,
}

impl XvfbGuard {
    fn new(child: ChildGuard, display: u32) -> Self {
        Self {
            _child: child,
            display,
        }
    }
}

impl Drop for XvfbGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(format!("/tmp/.X11-unix/X{}", self.display));
    }
}

struct ProfileDir {
    path: PathBuf,
    temp: bool,
}

impl ProfileDir {
    fn new(path: PathBuf, temp: bool) -> Self {
        Self { path, temp }
    }
}

impl Drop for ProfileDir {
    fn drop(&mut self) {
        if self.temp {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}

fn find_xvfb() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("AIRIG_XVFB_BIN") {
        let p = PathBuf::from(explicit.trim());
        if p.exists() {
            return Some(p);
        }
    }
    for candidate in ["/usr/bin/Xvfb", "/usr/local/bin/Xvfb"] {
        let p = PathBuf::from(candidate);
        if p.exists() {
            return Some(p);
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let p = dir.join("Xvfb");
            if p.exists() {
                return Some(p);
            }
        }
    }
    None
}

fn start_xvfb() -> Result<(XvfbGuard, u32), String> {
    let xvfb_bin = find_xvfb().ok_or("Xvfb is not installed (install xvfb or set AIRIG_XVFB_BIN)")?;
    for n in 90..=120 {
        let socket = PathBuf::from(format!("/tmp/.X11-unix/X{n}"));
        if socket.exists() {
            continue;
        }
        let mut cmd = Command::new(&xvfb_bin);
        cmd.arg(format!(":{n}"))
            .arg("-screen")
            .arg("0")
            .arg("1920x1080x24")
            .arg("-nolisten")
            .arg("tcp")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        cmd.process_group(0);
        let child = cmd
            .spawn()
            .map_err(|e| format!("failed to launch Xvfb ({}): {e}", xvfb_bin.display()))?;
        let guard = XvfbGuard::new(ChildGuard::new(child, true), n);
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if socket.exists() {
                return Ok((guard, n));
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        drop(guard);
    }
    Err("Could not start Xvfb on displays :90..=:120".into())
}

fn prepare_profile_dir(persistent: Option<&Path>) -> Result<(PathBuf, bool), String> {
    if let Some(dir) = persistent {
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("create browser profile dir {}: {e}", dir.display()))?;
        return Ok((dir.to_path_buf(), false));
    }
    let home = std::env::var("HOME").ok();
    let snap_common = home
        .as_ref()
        .map(|h| PathBuf::from(h).join("snap").join("chromium").join("common"));
    let base = match snap_common {
        Some(ref p) if p.is_dir() => p.clone(),
        _ => std::env::temp_dir(),
    };
    let unique = format!(
        "airig-browser-profile-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    );
    let path = snap_common
        .as_ref()
        .filter(|p| p.is_dir())
        .map(|p| p.join(&unique))
        .unwrap_or_else(|| base.join(&unique));
    std::fs::create_dir_all(&base)
        .map_err(|e| format!("create browser profile base {}: {e}", base.display()))?;
    std::fs::create_dir_all(&path)
        .map_err(|e| format!("create temp browser profile {}: {e}", path.display()))?;
    Ok((path, true))
}

fn http_get_json(port: u16, path: &str) -> Result<Value, String> {
    let mut stream = TcpStream::connect((Ipv4Addr::LOCALHOST, port))
        .map_err(|e| format!("connect to DevTools port {port}: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let req = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write DevTools HTTP request: {e}"))?;
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        let n = stream
            .read(&mut chunk)
            .map_err(|e| format!("read DevTools HTTP response: {e}"))?;
        if n == 0 {
            return Err("DevTools HTTP connection closed before headers".into());
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
    };
    let header_text = String::from_utf8_lossy(&buf[..header_end]);
    let mut content_length: Option<usize> = None;
    for line in header_text.lines() {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse::<usize>().ok();
            }
        }
    }
    let mut body = buf[header_end..].to_vec();
    if let Some(len) = content_length {
        while body.len() < len {
            let n = stream
                .read(&mut chunk)
                .map_err(|e| format!("read DevTools HTTP body: {e}"))?;
            if n == 0 {
                break;
            }
            body.extend_from_slice(&chunk[..n]);
        }
        if body.len() > len {
            body.truncate(len);
        }
    } else {
        loop {
            let n = stream
                .read(&mut chunk)
                .map_err(|e| format!("read DevTools HTTP body: {e}"))?;
            if n == 0 {
                break;
            }
            body.extend_from_slice(&chunk[..n]);
        }
    }
    serde_json::from_slice(&body).map_err(|e| format!("parse DevTools JSON: {e}"))
}

fn find_page_target(port: u16) -> Result<Value, String> {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let err = match http_get_json(port, "/json") {
            Ok(targets) => {
                if let Some(arr) = targets.as_array() {
                    if let Some(page) = arr.iter().find(|t| {
                        t.get("type").and_then(Value::as_str) == Some("page")
                            && t.get("webSocketDebuggerUrl").and_then(Value::as_str).is_some()
                    }) {
                        return Ok(page.clone());
                    }
                    format!("/json returned {} targets, no page target", arr.len())
                } else {
                    format!("DevTools /json returned non-array: {targets}")
                }
            }
            Err(e) => e,
        };
        if Instant::now() >= deadline {
            return Err(format!(
                "No page target found on DevTools port (last error: {err})"
            ));
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

struct CdpClient {
    ws: tungstenite::WebSocket<tungstenite::stream::MaybeTlsStream<TcpStream>>,
    next_id: u64,
}

impl CdpClient {
    fn connect(ws_url: &str) -> Result<Self, String> {
        let (ws, _resp) =
            connect(ws_url).map_err(|e| format!("CDP WebSocket connect failed: {e}"))?;
        Ok(Self { ws, next_id: 1 })
    }

    fn send(&mut self, method: &str, params: Value) -> Result<Value, String> {
        let id = self.next_id;
        self.next_id += 1;
        let cmd = json!({"id": id, "method": method, "params": params});
        let text = serde_json::to_string(&cmd).map_err(|e| format!("serialize CDP command: {e}"))?;
        self.ws
            .send(Message::text(text))
            .map_err(|e| format!("CDP send failed: {e}"))?;
        loop {
            let msg = self
                .ws
                .read()
                .map_err(|e| format!("CDP read failed: {e}"))?;
            match msg {
                Message::Text(text) => {
                    let v: Value = serde_json::from_str(&text)
                        .map_err(|e| format!("CDP JSON parse failed: {e}"))?;
                    if v.get("id").and_then(Value::as_u64) == Some(id) {
                        if let Some(err) = v.get("error") {
                            return Err(format!("CDP error for {method}: {err}"));
                        }
                        return Ok(v.get("result").cloned().unwrap_or(Value::Null));
                    }
                }
                Message::Ping(payload) => {
                    let _ = self.ws.send(Message::Pong(payload));
                }
                Message::Close(_) => return Err(format!("CDP closed while waiting for {method}")),
                _ => {}
            }
        }
    }
}

fn evaluate_value(client: &mut CdpClient, expression: &str) -> Result<Value, String> {
    let res = client.send(
        "Runtime.evaluate",
        json!({
            "expression": expression,
            "returnByValue": true,
            "awaitPromise": false,
        }),
    )?;
    Ok(res
        .get("result")
        .and_then(|r| r.get("value"))
        .cloned()
        .unwrap_or(Value::Null))
}

fn status_expression() -> &'static str {
    r#"(() => {
      const title = document.title || "";
      const href = location.href || "";
      const ready = document.readyState || "";
      const html = document.documentElement ? document.documentElement.outerHTML : "";
      const bodyText = document.body ? document.body.innerText : "";
      const lcHtml = html.toLowerCase();
      const lcBody = bodyText.toLowerCase();
      const challenge = lcHtml.includes('geo.captcha-delivery.com')
        || lcHtml.includes('captcha-delivery')
        || lcHtml.includes('cf-turnstile')
        || lcHtml.includes('challenges.cloudflare.com')
        || lcHtml.includes('g-recaptcha')
        || lcHtml.includes('h-captcha')
        || lcBody.includes('verify you are human')
        || lcBody.includes('are you a robot')
        || lcBody.includes('access denied')
        || lcBody.includes('bot detection');
      return { title, url: href, readyState: ready, challenge };
    })()"#
}

fn run_chromium_session(
    opts: &StealthBrowseOptions,
    display: u32,
    profile_dir: &Path,
) -> Result<StealthBrowseResult, String> {
    let port_file = profile_dir.join("DevToolsActivePort");
    let _ = std::fs::remove_file(&port_file);
    for lock in ["SingletonLock", "SingletonCookie", "SingletonSocket"] {
        let _ = std::fs::remove_file(profile_dir.join(lock));
    }
    let mut cmd = Command::new(&opts.chrome_bin);
    cmd.env("DISPLAY", format!(":{display}"))
        .arg("--remote-debugging-port=0")
        .arg(format!("--user-data-dir={}", profile_dir.display()))
        .arg(format!("--window-size={}", opts.window_size))
        .arg(format!("--lang={}", opts.locale))
        .arg(format!("--accept-lang={}", opts.accept_lang))
        .arg("--disable-blink-features=AutomationControlled")
        .arg("--disable-gpu")
        .arg("--no-first-run")
        .arg("--no-default-browser-check")
        .arg("--disable-background-networking")
        .arg("--disable-sync")
        .arg("--metrics-recording-only")
        .arg("--mute-audio")
        .arg("--disable-dev-shm-usage")
        .arg("about:blank")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    cmd.process_group(0);
    let child = cmd
        .spawn()
        .map_err(|e| format!("failed to launch Chromium ({}): {e}", opts.chrome_bin.display()))?;
    let mut guard = ChildGuard::new(child, true);

    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Some(status) = guard
            .try_wait()
            .map_err(|e| format!("wait Chromium: {e}"))?
        {
            return Err(format!("Chromium exited early (status={status:?})"));
        }
        if port_file.exists() {
            break;
        }
        if Instant::now() >= deadline {
            return Err("Chromium did not write DevToolsActivePort within 10s".into());
        }
        std::thread::sleep(Duration::from_millis(100));
    }

    let raw = std::fs::read_to_string(&port_file)
        .map_err(|e| format!("read DevToolsActivePort: {e}"))?;
    let port: u16 = raw
        .lines()
        .next()
        .unwrap_or("")
        .trim()
        .parse()
        .map_err(|e| format!("invalid DevTools port '{}': {e}", raw.lines().next().unwrap_or("")))?;

    let target = find_page_target(port)?;
    let ws_url = target
        .get("webSocketDebuggerUrl")
        .and_then(Value::as_str)
        .ok_or("page target missing webSocketDebuggerUrl")?;
    let mut client = CdpClient::connect(ws_url)?;

    client.send("Page.enable", json!({}))?;
    client.send("Runtime.enable", json!({}))?;
    let nav = client.send("Page.navigate", json!({"url": opts.url}))?;
    if let Some(err) = nav.get("errorText").and_then(Value::as_str)
        && !err.is_empty()
    {
        return Err(format!("Page.navigate failed: {err}"));
    }

    let status_expr = status_expression();
    let deadline = Instant::now() + Duration::from_millis(opts.max_wait_ms);
    loop {
        let value = evaluate_value(&mut client, status_expr)?;
        if !value.is_null() {
            let ready = value.get("readyState").and_then(Value::as_str).unwrap_or("");
            let url = value.get("url").and_then(Value::as_str).unwrap_or("");
            let challenge = value.get("challenge").and_then(Value::as_bool).unwrap_or(false);
            if ready == "complete" && !challenge && url != "about:blank" {
                break;
            }
        }
        if Instant::now() >= deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(250));
    }

    // Give the page a short settle window after the challenge clears.
    std::thread::sleep(Duration::from_millis(500));
    let dom = evaluate_value(
        &mut client,
        r##"(() => {
          const html = document.documentElement ? document.documentElement.outerHTML : "";
          const title = document.title || "";
          const href = location.href || "";
          return { html, title, url: href };
        })()"##,
    )?;
    let html = dom
        .get("html")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let title = dom
        .get("title")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let final_url = dom
        .get("url")
        .and_then(Value::as_str)
        .unwrap_or(&opts.url)
        .to_owned();

    if html.trim().is_empty() {
        return Err("Chromium returned empty DOM".into());
    }

    let challenge_reason = detect_challenge(&html);
    let blocked_by_challenge = challenge_reason.is_some();
    Ok(StealthBrowseResult {
        html,
        final_url,
        title,
        blocked_by_challenge,
        challenge_reason,
    })
}

fn detect_challenge(html: &str) -> Option<String> {
    let sample_end = html.len().min(32_768);
    let mut boundary = sample_end;
    while boundary > 0 && !html.is_char_boundary(boundary) {
        boundary -= 1;
    }
    let lc = html[..boundary].to_ascii_lowercase();
    if lc.contains("geo.captcha-delivery.com") || lc.contains("captcha-delivery.com") {
        return Some("DataDome interstitial / captcha-delivery challenge".into());
    }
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
    None
}

pub fn run_stealth_browse(opts: StealthBrowseOptions) -> Result<StealthBrowseResult, String> {
    let (_xvfb_guard, display) = start_xvfb()?;
    let mut last_err = String::new();
    if let Some(ref pdir) = opts.profile_dir {
        let (path, temp) = prepare_profile_dir(Some(pdir))?;
        let _profile_guard = ProfileDir::new(path.clone(), temp);
        match run_chromium_session(&opts, display, &path) {
            Ok(res) => return Ok(res),
            Err(e) => {
                last_err = e;
            }
        }
    }
    let (temp_path, temp) = prepare_profile_dir(None)?;
    let _profile_guard = ProfileDir::new(temp_path.clone(), temp);
    run_chromium_session(&opts, display, &temp_path).map_err(|e| {
        if last_err.is_empty() {
            e
        } else {
            format!("{last_err}; fallback: {e}")
        }
    })
}
