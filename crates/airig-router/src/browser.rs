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
    pub wait_for_selector: Option<String>,
    pub evaluate: Option<String>,
    pub profile_dir: Option<PathBuf>,
    pub persist_profile: bool,
    pub locale: String,
    pub accept_lang: String,
    pub window_size: String,
    pub max_wait_ms: u64,
}

pub struct StealthBrowseResult {
    pub html: String,
    pub visible_text: String,
    pub controls: Vec<String>,
    pub eval_output: Option<String>,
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

fn real_user_home_dir() -> Option<PathBuf> {
    #[cfg(unix)]
    {
        let uid = unsafe { libc::getuid() };
        if let Ok(passwd) = std::fs::read_to_string("/etc/passwd") {
            let uid_str = uid.to_string();
            for line in passwd.lines() {
                let mut cols = line.split(':');
                let _name = cols.next();
                let _pw = cols.next();
                let pw_uid = cols.next();
                let _gid = cols.next();
                let _gecos = cols.next();
                let dir = cols.next();
                if pw_uid == Some(uid_str.as_str())
                    && let Some(d) = dir
                    && !d.trim().is_empty()
                {
                    let p = PathBuf::from(d.trim());
                    if p.is_dir() {
                        return Some(p);
                    }
                }
            }
        }
    }
    std::env::var("HOME")
        .ok()
        .map(|h| PathBuf::from(h.trim()))
        .filter(|p| p.is_dir())
}

fn snap_chromium_common_dir() -> Option<PathBuf> {
    if let Ok(sc) = std::env::var("SNAP_USER_COMMON") {
        let p = PathBuf::from(sc.trim());
        if p.is_dir() {
            return Some(p);
        }
    }
    real_user_home_dir()
        .map(|h| h.join("snap").join("chromium").join("common"))
        .filter(|p| p.is_dir())
}

fn persistent_profile_mutex() -> &'static std::sync::Mutex<()> {
    static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| std::sync::Mutex::new(()))
}

fn prepare_profile_dir(persistent: Option<&Path>) -> Result<(PathBuf, bool), String> {
    let snap_common = snap_chromium_common_dir();
    if let Some(dir) = persistent {
        // Snap-confined Chromium cannot write outside the real user's home / ~/snap/chromium/common.
        let usable = if let Some(ref sc) = snap_common {
            let real_home = real_user_home_dir();
            real_home
                .as_ref()
                .is_some_and(|rh| dir.starts_with(rh))
                || dir.starts_with(sc)
        } else {
            true
        };
        if usable {
            std::fs::create_dir_all(dir)
                .map_err(|e| format!("create browser profile dir {}: {e}", dir.display()))?;
            return Ok((dir.to_path_buf(), false));
        }
    }
    let base = snap_common.clone().unwrap_or_else(std::env::temp_dir);
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let unique = format!(
        "airig-browser-profile-{}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0),
        SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    );
    let path = base.join(&unique);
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

fn evaluate_value_ext(
    client: &mut CdpClient,
    expression: &str,
    await_promise: bool,
) -> Result<Value, String> {
    let res = client.send(
        "Runtime.evaluate",
        json!({
            "expression": expression,
            "returnByValue": true,
            "awaitPromise": await_promise,
        }),
    )?;
    if let Some(exc) = res.get("exceptionDetails") {
        let desc = exc
            .pointer("/exception/description")
            .or_else(|| exc.get("text"))
            .and_then(Value::as_str)
            .unwrap_or("JS evaluation threw an exception");
        return Err(desc.to_owned());
    }
    Ok(res
        .get("result")
        .and_then(|r| r.get("value"))
        .cloned()
        .unwrap_or_else(|| {
            res.get("result")
                .and_then(|r| r.get("description"))
                .cloned()
                .unwrap_or(Value::Null)
        }))
}

fn evaluate_value(client: &mut CdpClient, expression: &str) -> Result<Value, String> {
    evaluate_value_ext(client, expression, false)
}

fn build_status_expression(selector: Option<&str>) -> String {
    let sel_json = serde_json::to_string(&selector.unwrap_or("")).unwrap_or_else(|_| "\"\"".into());
    format!(
        r#"(() => {{
      const sel = {sel_json};
      const title = document.title || "";
      const href = location.href || "";
      const ready = document.readyState || "";
      const html = document.documentElement ? document.documentElement.outerHTML : "";
      const bodyText = document.body ? (document.body.innerText || "") : "";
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
      let shadowTextLen = 0;
      let controlsCount = 0;
      let selectorFound = false;
      const walkStatus = (root) => {{
        if (!root || !root.querySelectorAll) return;
        controlsCount += root.querySelectorAll('input, button, select, textarea, [role="button"], iframe').length;
        if (sel && !selectorFound) {{
          try {{ if (root.querySelector(sel)) selectorFound = true; }} catch (_) {{}}
        }}
        for (const el of root.querySelectorAll('*')) {{
          if (el.shadowRoot) {{
            for (const child of el.shadowRoot.children || []) {{
              const ctag = (child.tagName || '').toLowerCase();
              if (ctag === 'style' || ctag === 'script' || ctag === 'noscript' || ctag === 'template') continue;
              shadowTextLen += ((child.innerText || child.textContent || '').trim()).length;
            }}
            walkStatus(el.shadowRoot);
          }}
        }}
      }};
      walkStatus(document);
      return {{
        title,
        url: href,
        readyState: ready,
        challenge,
        textLen: bodyText.trim().length + shadowTextLen,
        controlsCount,
        selectorFound,
      }};
    }})()"#
    )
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

    let has_selector = opts
        .wait_for_selector
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty());
    let status_expr = build_status_expression(opts.wait_for_selector.as_deref());
    let nav_start = Instant::now();
    let requested_wait = Duration::from_millis(opts.wait_ms);
    // When caller explicitly sets wait_ms > 2500 (e.g. 6000-10000ms for JS SPAs), honor it;
    // for default wait_ms (<= 2500), allow fast exit once >=200 chars of DOM/Shadow-DOM text or >=3
    // interactive controls have stabilized, while giving sparse <200-char SPA shells up to 6500ms to hydrate.
    let explicit_long_wait = opts.wait_ms > 2500;
    let spa_hydration_budget = if explicit_long_wait {
        requested_wait
    } else {
        requested_wait.max(Duration::from_millis(6500))
    };
    let hard_deadline = nav_start + Duration::from_millis(opts.max_wait_ms);
    let mut prev_sig: Option<(u64, u64)> = None;
    let mut stable_ticks = 0u32;

    loop {
        let elapsed = nav_start.elapsed();
        let value = evaluate_value(&mut client, &status_expr).unwrap_or(Value::Null);
        if !value.is_null() {
            let ready = value.get("readyState").and_then(Value::as_str).unwrap_or("");
            let url = value.get("url").and_then(Value::as_str).unwrap_or("");
            let challenge = value.get("challenge").and_then(Value::as_bool).unwrap_or(false);
            let text_len = value.get("textLen").and_then(Value::as_u64).unwrap_or(0);
            let controls_cnt = value.get("controlsCount").and_then(Value::as_u64).unwrap_or(0);
            let selector_found = value
                .get("selectorFound")
                .and_then(Value::as_bool)
                .unwrap_or(false);

            if ready == "complete" && !challenge && url != "about:blank" {
                let sig = (text_len, controls_cnt);
                if prev_sig == Some(sig) {
                    stable_ticks += 1;
                } else {
                    prev_sig = Some(sig);
                    stable_ticks = 0;
                }

                if has_selector {
                    if selector_found && elapsed >= Duration::from_millis(400) {
                        break;
                    }
                    if elapsed >= spa_hydration_budget {
                        break;
                    }
                } else if explicit_long_wait {
                    // Honor explicit caller wait_ms, or exit slightly early if rich SPA DOM already hydrated & stabilized
                    if elapsed >= requested_wait
                        || (elapsed >= Duration::from_millis(2500)
                            && (text_len >= 400 || controls_cnt >= 3)
                            && stable_ticks >= 3)
                    {
                        break;
                    }
                } else if (text_len >= 200 || controls_cnt >= 3)
                    && elapsed >= Duration::from_millis(900)
                    && stable_ticks >= 1
                {
                    break;
                } else if elapsed >= spa_hydration_budget {
                    break;
                }
            }
        }
        if Instant::now() >= hard_deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(250));
    }

    // Extract HTML, visible text (including open Shadow DOM roots), and interactive form/UI controls.
    let dom = evaluate_value(
        &mut client,
        r##"(() => {
          const html = document.documentElement ? document.documentElement.outerHTML : "";
          const title = document.title || "";
          const href = location.href || "";
          const textChunks = [];
          const controls = [];
          const seenCtrl = new Set();
          const pushCtrl = (desc) => {
            const clean = String(desc || "").replace(/\s+/g, " ").trim();
            if (clean && !seenCtrl.has(clean) && controls.length < 40) {
              seenCtrl.add(clean);
              controls.push(clean);
            }
          };
          const inspectRoot = (root) => {
            if (!root || !root.querySelectorAll) return;
            const els = root.querySelectorAll('input, textarea, select, button, [role="button"], iframe, form');
            for (const el of els) {
              const tag = (el.tagName || "").toLowerCase();
              if (tag === "iframe") {
                const src = el.getAttribute("src") || "";
                if (src) pushCtrl(`iframe[src="${src.slice(0, 140)}"]`);
                continue;
              }
              if (tag === "form") {
                const act = el.getAttribute("action") || "";
                const id = el.id ? `#${el.id}` : "";
                if (act || id) pushCtrl(`form${id}${act ? `[action="${act.slice(0, 100)}"]` : ""}`);
                continue;
              }
              const type = el.getAttribute("type") || "";
              const name = el.getAttribute("name") || el.id || "";
              const ph = el.getAttribute("placeholder") || el.getAttribute("aria-label") || "";
              const txt = (el.innerText || el.value || "").replace(/\s+/g, " ").trim().slice(0, 80);
              const attrs = [
                type ? `type=${type}` : "",
                name ? `name="${name.slice(0, 50)}"` : "",
                ph ? `placeholder="${ph.slice(0, 60)}"` : "",
              ].filter(Boolean).join(" ");
              pushCtrl(`${tag}${attrs ? `[${attrs}]` : ""}${txt ? ` "${txt}"` : ""}`);
            }
            const all = root.querySelectorAll("*");
            for (const el of all) {
              if (el.shadowRoot) {
                for (const child of el.shadowRoot.children || []) {
                  const ctag = (child.tagName || "").toLowerCase();
                  if (ctag === "style" || ctag === "script" || ctag === "noscript" || ctag === "template") continue;
                  const ct = (child.innerText || child.textContent || "").trim();
                  if (ct) textChunks.push(ct);
                }
                inspectRoot(el.shadowRoot);
              }
            }
          };
          if (document.body && document.body.innerText) {
            textChunks.push(document.body.innerText);
          }
          inspectRoot(document);
          return {
            html,
            title,
            url: href,
            visibleText: textChunks.join("\n").trim().slice(0, 64000),
            controls,
          };
        })()"##,
    )?;
    let html = dom
        .get("html")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let visible_text = dom
        .get("visibleText")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let controls: Vec<String> = dom
        .get("controls")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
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

    let eval_output = if let Some(ref expr) = opts.evaluate
        && !expr.trim().is_empty()
    {
        match evaluate_value_ext(&mut client, expr, true) {
            Ok(Value::String(s)) => Some(s),
            Ok(v) => Some(serde_json::to_string_pretty(&v).unwrap_or_else(|_| v.to_string())),
            Err(err) => Some(format!("JS evaluate error: {err}")),
        }
    } else {
        None
    };

    if html.trim().is_empty() {
        return Err("Chromium returned empty DOM".into());
    }

    let challenge_reason = detect_challenge(&html);
    let blocked_by_challenge = challenge_reason.is_some();
    Ok(StealthBrowseResult {
        html,
        visible_text,
        controls,
        eval_output,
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
    // Serialize access to the shared persistent profile; if another concurrent `web_browse` call
    // already holds the persistent profile, fall through immediately to an isolated temp profile
    // so parallel calls never race on `DevToolsActivePort` or `SingletonLock`.
    if let Some(ref pdir) = opts.profile_dir
        && let Ok(_lock_guard) = persistent_profile_mutex().try_lock()
    {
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
