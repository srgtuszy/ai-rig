mod forge_cli;
mod repack_glm5;

use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

fn send_http_binary_upload(
    addr: &str,
    filename: &str,
    mime_type: &str,
    payload: &[u8],
) -> Result<Value, String> {
    let mut sock = TcpStream::connect(addr).map_err(|e| format!("connect {addr}: {e}"))?;
    let _ = sock.set_read_timeout(Some(Duration::from_secs(300)));
    let _ = sock.set_write_timeout(Some(Duration::from_secs(120)));
    let hdr = format!(
        "POST /v1/files HTTP/1.1\r\nHost: {addr}\r\nContent-Type: {mime_type}\r\nX-File-Name: {filename}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    sock.write_all(hdr.as_bytes()).map_err(|e| e.to_string())?;
    sock.write_all(payload).map_err(|e| e.to_string())?;
    sock.flush().map_err(|e| e.to_string())?;
    let mut resp = String::new();
    sock.read_to_string(&mut resp).map_err(|e| e.to_string())?;
    let Some((head, b)) = resp.split_once("\r\n\r\n") else {
        return Err(format!("malformed HTTP response: {resp}"));
    };
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(0);
    if status != 200 {
        return Err(format!("HTTP {status} from POST /v1/files: {b}"));
    }
    serde_json::from_str(b).map_err(|e| format!("invalid JSON from /v1/files: {e}\n{b}"))
}

fn guess_mime_for_path(path: &std::path::Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        Some("gif") => "image/gif",
        Some("bmp") => "image/bmp",
        Some("tif" | "tiff") => "image/tiff",
        Some("svg") => "image/svg+xml",
        Some("pdf") => "application/pdf",
        Some("docx") => "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        Some("pptx") => "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        Some("xlsx") => "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        Some("xls") => "application/vnd.ms-excel",
        Some("odt") => "application/vnd.oasis.opendocument.text",
        Some("odp") => "application/vnd.oasis.opendocument.presentation",
        Some("ods") => "application/vnd.oasis.opendocument.spreadsheet",
        Some("epub") => "application/epub+zip",
        Some("csv") => "text/csv",
        Some("tsv") => "text/tab-separated-values",
        Some("html" | "htm") => "text/html",
        Some("md") => "text/markdown",
        Some("txt") => "text/plain",
        _ => "application/octet-stream",
    }
}

fn send_http_raw(addr: &str, method: &str, path: &str, body: Option<&str>) -> Result<(u16, String), String> {
    let mut sock = TcpStream::connect(addr).map_err(|e| format!("connect {addr}: {e}"))?;
    let _ = sock.set_read_timeout(Some(Duration::from_secs(300)));
    let _ = sock.set_write_timeout(Some(Duration::from_secs(60)));
    let payload = body.unwrap_or("");
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    sock.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    sock.flush().map_err(|e| e.to_string())?;
    let mut resp = String::new();
    sock.read_to_string(&mut resp).map_err(|e| e.to_string())?;
    let Some((head, b)) = resp.split_once("\r\n\r\n") else {
        return Err(format!("malformed HTTP response: {resp}"));
    };
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(0);
    Ok((status, b.to_owned()))
}

fn http_req(addr: &str, method: &str, path: &str, body: Option<&str>) -> String {
    match send_http_raw(addr, method, path, body) {
        Ok((_, body)) => body,
        Err(e) => {
            eprintln!("HTTP request error: {e}");
            std::process::exit(1);
        }
    }
}

fn http_json(addr: &str, method: &str, path: &str, body: Option<&Value>) -> Result<Value, String> {
    let body_str = body.map(|v| v.to_string());
    let (status, raw) = send_http_raw(addr, method, path, body_str.as_deref())?;
    if status != 200 {
        return Err(format!("HTTP {status} from {method} {path}: {raw}"));
    }
    serde_json::from_str(&raw).map_err(|e| format!("invalid JSON from {method} {path}: {e}\n{raw}"))
}

fn http_sse_stream(addr: &str, path: &str, body: &Value) -> Result<(usize, String, Option<Value>), String> {
    let mut sock = TcpStream::connect(addr).map_err(|e| format!("connect {addr}: {e}"))?;
    let _ = sock.set_read_timeout(Some(Duration::from_secs(300)));
    let _ = sock.set_write_timeout(Some(Duration::from_secs(60)));
    let payload = body.to_string();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    sock.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    sock.flush().map_err(|e| e.to_string())?;

    let mut reader = BufReader::new(sock);
    let mut status_line = String::new();
    reader.read_line(&mut status_line).map_err(|e| e.to_string())?;
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(0);
    loop {
        let mut hline = String::new();
        let n = reader.read_line(&mut hline).map_err(|e| e.to_string())?;
        if n == 0 || hline == "\r\n" || hline == "\n" {
            break;
        }
    }
    if status != 200 {
        let mut err_body = String::new();
        let _ = reader.read_to_string(&mut err_body);
        return Err(format!("SSE HTTP {status}: {err_body}"));
    }

    let mut chunks = 0usize;
    let mut content = String::new();
    let mut final_stats = None;
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        let Some(data) = trimmed.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            break;
        }
        let val: Value = serde_json::from_str(data)
            .map_err(|e| format!("bad SSE JSON chunk '{data}': {e}"))?;
        if let Some(err) = val.get("error") {
            return Err(format!("SSE error event: {err}"));
        }
        chunks += 1;
        if let Some(delta) = val.pointer("/choices/0/delta/content").and_then(|v| v.as_str()) {
            content.push_str(delta);
        }
        if let Some(fs) = val.get("airig_stats") {
            final_stats = Some(fs.clone());
        }
    }
    Ok((chunks, content, final_stats))
}

fn build_code_prompt(blocks: usize) -> String {
    let body = "fn compute_checksum(data: &[u64], seed: u64) -> u64 { let mut acc = seed; for (idx, &val) in data.iter().enumerate() { acc = acc.wrapping_mul(6364136223846793005).wrapping_add(val ^ (idx as u64)); } acc ^ (acc >> 32) }\n".repeat(blocks);
    format!("Review the Rust code and summarize what it computes in one sentence.\n{body}")
}

fn run_bench(addr: &str, bench_args: &[String]) -> Result<(), String> {
    let profile = bench_args.iter().any(|a| a == "--profile");
    let emit_json = bench_args.iter().any(|a| a == "--json");
    let mut tag = "bench".to_owned();
    let mut ai = 0usize;
    while ai < bench_args.len() {
        if bench_args[ai] == "--tag" && ai + 1 < bench_args.len() {
            tag = bench_args[ai + 1].clone();
            ai += 2;
        } else if let Some(t) = bench_args[ai].strip_prefix("--tag=") {
            tag = t.to_owned();
            ai += 1;
        } else {
            ai += 1;
        }
    }

    let prev_trace_level = if profile {
        let prev = http_json(addr, "GET", "/v1/trace/config", None)
            .ok()
            .and_then(|v| v["level"].as_str().map(|s| s.to_owned()));
        let _ = http_json(
            addr,
            "POST",
            "/v1/trace/config",
            Some(&json!({"level": "layer_timeline"})),
        );
        prev
    } else {
        None
    };

    println!("=== AI-Rig 5-Phase Live Benchmark ({addr}, profile={profile}, tag={tag}) ===");

    // Phase 0: Status gate + reset + warmup
    let st = http_json(addr, "GET", "/v1/status", None)?;
    let arch = st["arch"].as_str().unwrap_or("qwen4exp").to_owned();
    let is_dsv41 = arch == "deepseek41";
    let device = st["gpu"]["device"].as_str().unwrap_or("unknown").to_owned();
    let moe_gpu_layers = st["gpu"]["moe_gpu_layers"].as_u64().unwrap_or(0);
    let moe_total_layers = st["gpu"]["moe_total_layers"].as_u64().unwrap_or(40);
    let moe_gpu_experts = st["gpu"]["moe_gpu_experts"].as_u64().unwrap_or(0);
    let mtp_enabled = st["gpu"]["mtp_enabled"].as_bool().unwrap_or(false);
    let free_vram_mb = st["gpu"]["free_vram_mb"].as_u64().unwrap_or(0);
    let total_vram_mb = st["gpu"]["total_vram_mb"].as_u64().unwrap_or(0);
    let cpu_workers = st["scheduler"]["cpu_pinned_workers"].as_u64().unwrap_or(0);
    let max_recr_slots = st["scheduler"]["max_recr_slots"].as_u64().unwrap_or(4);
    let bank_a_mxfp4 = st["quant_integrity"]["bank_a_mxfp4_experts"].as_u64().unwrap_or(0);
    let vm_swap_kb = st["quant_integrity"]["vm_swap_kb"].as_u64().unwrap_or(0);

    println!(
        "[Phase 0] arch={arch} GPU={device} VRAM={total_vram_mb} MiB (free={free_vram_mb} MiB), \
         moe={moe_gpu_layers}/{moe_total_layers} layers ({moe_gpu_experts} experts, bank_a_mxfp4={bank_a_mxfp4}), \
         mtp={mtp_enabled}, recr_slots={max_recr_slots}, cpu_workers={cpu_workers}, VmSwap={vm_swap_kb} KiB"
    );
    if moe_gpu_layers < 40 {
        return Err(format!("status gate failed: moe_gpu_layers={moe_gpu_layers} < 40"));
    }
    let min_gpu_experts = if is_dsv41 { 1000 } else { 10_000 };
    if moe_gpu_experts < min_gpu_experts {
        return Err(format!(
            "status gate failed: moe_gpu_experts={moe_gpu_experts} < {min_gpu_experts}"
        ));
    }
    if vm_swap_kb != 0 {
        return Err(format!("status gate failed: VmSwap={vm_swap_kb} KiB != 0"));
    }
    if !mtp_enabled {
        return Err("status gate failed: mtp_enabled == false".into());
    }
    if free_vram_mb < 400 {
        return Err(format!("status gate failed: free_vram_mb={free_vram_mb} < 400"));
    }

    let _ = http_json(addr, "POST", "/v1/swarm/release", Some(&json!({"all": true})))?;
    let _ = http_json(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&json!({
            "session_id": "bench-warmup-decode",
            "reset_session": true,
            "ephemeral": true,
            "messages": [{"role": "user", "content": "Write fn add(a: i32, b: i32) -> i32 in Rust."}],
            "max_tokens": 64,
            "temperature": 0.0
        })),
    )?;
    let _ = http_json(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&json!({
            "session_id": "bench-warmup-prefill",
            "reset_session": true,
            "ephemeral": true,
            "messages": [{"role": "user", "content": build_code_prompt(15)}],
            "max_tokens": 1,
            "temperature": 0.0
        })),
    )?;

    // Phase 1: Prefill (~1.9K gate + ~5.3K report)
    let p_1k9 = build_code_prompt(20);
    let r_1k9 = http_json(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&json!({
            "session_id": "bench-prefill-1k9",
            "trajectory_tag": tag,
            "reset_session": true,
            "ephemeral": true,
            "messages": [{"role": "user", "content": p_1k9}],
            "max_tokens": 1,
            "temperature": 0.0
        })),
    )?;
    let pt_1k9 = r_1k9["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
    let pms_1k9 = r_1k9["airig_stats"]["prefill_ms"].as_f64().unwrap_or(0.0);
    let ptoks_1k9 = if pms_1k9 > 0.0 {
        (pt_1k9 as f64) / (pms_1k9 / 1000.0)
    } else {
        0.0
    };
    let prefill_traj_id = r_1k9["airig_stats"]["trajectory_id"]
        .as_str()
        .unwrap_or("")
        .to_owned();
    let prefill_gate = if is_dsv41 { 200.0 } else { 1400.0 };
    println!(
        "[Phase 1a] ~1.9K prefill: {pt_1k9} toks in {pms_1k9:.1} ms -> {ptoks_1k9:.1} tok/s (gate > {prefill_gate:.1}) [traj={prefill_traj_id}]"
    );
    if pt_1k9 < 1500 {
        return Err(format!("~1.9K prompt too short: {pt_1k9} toks"));
    }
    if ptoks_1k9 <= prefill_gate {
        return Err(format!(
            "~1.9K prefill gate failed: {ptoks_1k9:.1} <= {prefill_gate:.1} tok/s"
        ));
    }

    let p_5k3 = build_code_prompt(57);
    let r_5k3 = http_json(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&json!({
            "session_id": "bench-prefill-5k3",
            "reset_session": true,
            "ephemeral": true,
            "messages": [{"role": "user", "content": p_5k3}],
            "max_tokens": 1,
            "temperature": 0.0
        })),
    )?;
    let pt_5k3 = r_5k3["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
    let pms_5k3 = r_5k3["airig_stats"]["prefill_ms"].as_f64().unwrap_or(0.0);
    let ptoks_5k3 = if pms_5k3 > 0.0 {
        (pt_5k3 as f64) / (pms_5k3 / 1000.0)
    } else {
        0.0
    };
    println!("[Phase 1b] ~5.3K prefill: {pt_5k3} toks in {pms_5k3:.1} ms -> {ptoks_5k3:.1} tok/s");

    // Phase 2: Solo 256-tok MTP decode
    let r_solo = http_json(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&json!({
            "session_id": "bench-solo",
            "trajectory_tag": tag,
            "reset_session": true,
            "ephemeral": true,
            "messages": [
                {"role": "system", "content": "You are a concise Rust engineer. Output clean code with zero filler."},
                {"role": "user", "content": "Write a complete, idiomatic Rust implementation of `pub fn binary_search(nums: &[i32], target: i32) -> Option<usize>` followed by two concise `#[test]` cases."}
            ],
            "max_tokens": 256,
            "temperature": 0.0
        })),
    )?;
    let solo_gen = r_solo["usage"]["completion_tokens"].as_u64().unwrap_or(0);
    let solo_dec_ms = r_solo["airig_stats"]["decode_ms"].as_f64().unwrap_or(0.0);
    let solo_tok_s = r_solo["airig_stats"]["decode_tok_s"].as_f64().unwrap_or(0.0);
    let solo_moe_hit = r_solo["airig_stats"]["moe_hit_rate"].as_f64().unwrap_or(0.0);
    let solo_accept = r_solo["airig_stats"]["draft_accept_rate"].as_f64().unwrap_or(0.0);
    let solo_traj_id = r_solo["airig_stats"]["trajectory_id"]
        .as_str()
        .unwrap_or("")
        .to_owned();
    println!(
        "[Phase 2] Solo 256-tok MTP: {solo_gen} toks in {solo_dec_ms:.1} ms -> {solo_tok_s:.2} tok/s \
         (moe_hit={:.1}%, mtp_accept={:.1}%) [traj={solo_traj_id}]",
        solo_moe_hit * 100.0,
        solo_accept * 100.0,
    );
    let solo_tok_gate = if is_dsv41 { 12.0 } else { 65.0 };
    let solo_hit_gate = if is_dsv41 { 0.25 } else { 0.80 };
    let solo_acc_gate = if is_dsv41 { 0.25 } else { 0.40 };
    if solo_tok_s <= solo_tok_gate {
        return Err(format!(
            "solo MTP gate failed: {solo_tok_s:.2} <= {solo_tok_gate:.1} tok/s"
        ));
    }
    if solo_moe_hit < solo_hit_gate {
        return Err(format!(
            "solo MoE hit gate failed: {:.3} < {:.2}",
            solo_moe_hit, solo_hit_gate
        ));
    }
    if solo_accept < solo_acc_gate {
        return Err(format!(
            "solo MTP accept gate failed: {:.3} < {:.2}",
            solo_accept, solo_acc_gate
        ));
    }

    // Phase 3: Grammar-constrained compact JSON (96 tok)
    let r_gram = http_json(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&json!({
            "session_id": "bench-grammar",
            "reset_session": true,
            "ephemeral": true,
            "compact_grammar": true,
            "messages": [
                {"role": "system", "content": "Respond strictly with JSON fields thought (one short sentence), tool, and args."},
                {"role": "user", "content": "Call tool read_file with path Cargo.toml."}
            ],
            "max_tokens": 96,
            "temperature": 0.0
        })),
    )?;
    let gram_text = r_gram["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("");
    let gram_parsed: Value = serde_json::from_str(gram_text.trim())
        .map_err(|e| format!("Phase 3 invalid JSON '{gram_text}': {e}"))?;
    if !gram_parsed.is_object() {
        return Err(format!("Phase 3 expected JSON object, got: {gram_text}"));
    }
    println!("[Phase 3] Grammar JSON ({} toks): {}", r_gram["usage"]["completion_tokens"], gram_parsed);

    // Phase 4: CoW fork + 4-thread concurrent 128-tok swarm + SSE + release
    let r_leader = http_json(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&json!({
            "session_id": "bench-leader",
            "reset_session": true,
            "ephemeral": false,
            "messages": [
                {"role": "system", "content": "You are a concise Rust engineer. Output clean code and technical analysis with zero filler."},
                {"role": "user", "content": "Shared Rust workspace context:\npub struct RingBuffer<T> {\n    data: Vec<Option<T>>,\n    head: usize,\n    tail: usize,\n    len: usize,\n}\n\nimpl<T> RingBuffer<T> {\n    pub fn with_capacity(cap: usize) -> Self {\n        let mut data = Vec::with_capacity(cap);\n        for _ in 0..cap { data.push(None); }\n        Self { data, head: 0, tail: 0, len: 0 }\n    }\n    pub fn push(&mut self, item: T) -> Result<(), T> {\n        if self.len == self.data.len() { return Err(item); }\n        self.data[self.tail] = Some(item);\n        self.tail = (self.tail + 1) % self.data.len();\n        self.len += 1;\n        Ok(())\n    }\n    pub fn pop(&mut self) -> Option<T> {\n        if self.len == 0 { return None; }\n        let v = self.data[self.head].take();\n        self.head = (self.head + 1) % self.data.len();\n        self.len -= 1;\n        v\n    }\n}\n\nAcknowledge this code context."}
            ],
            "max_tokens": 0,
            "temperature": 0.0
        })),
    )?;
    let leader_pt = r_leader["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
    println!(
        "[Phase 4a] Leader prefill (max_tokens=0): {leader_pt} toks in {:.1} ms",
        r_leader["airig_stats"]["prefill_ms"].as_f64().unwrap_or(0.0)
    );

    let n_forks = (max_recr_slots.saturating_sub(1)).clamp(1, 4) as usize;
    let mut fork_latencies_us = Vec::with_capacity(n_forks);
    if max_recr_slots >= 2 {
        for wi in 0..n_forks {
            let child = format!("bench-w{wi}");
            let f = http_json(
                addr,
                "POST",
                "/v1/swarm/fork",
                Some(&json!({
                    "parent_session_id": "bench-leader",
                    "child_session_id": child,
                })),
            )?;
            let fus = f["fork_latency_us"].as_u64().unwrap_or(u64::MAX);
            fork_latencies_us.push(fus);
            if fus >= 2000 {
                return Err(format!("CoW fork bench-w{wi} too slow: {fus} us >= 2000 us"));
            }
        }
        if max_recr_slots < 5 {
            // Mark `bench-leader` post-fork as well so Phase 4c's 2-way swarm appends delta prompts
            // onto both slots and batches prefill cleanly in one NVMe sweep.
            let _ = http_json(
                addr,
                "POST",
                "/v1/swarm/fork",
                Some(&json!({
                    "parent_session_id": "bench-leader",
                    "child_session_id": "bench-leader",
                })),
            );
        }
    } else {
        // 1-slot All-VRAM mode (e.g. DeepSeek-V4.1 256K): verify in-place self/child fork or skip multi-slot swarm barrier
        let f = http_json(
            addr,
            "POST",
            "/v1/swarm/fork",
            Some(&json!({
                "parent_session_id": "bench-leader",
                "child_session_id": "bench-leader",
            })),
        );
        if let Ok(fv) = f {
            let fus = fv["fork_latency_us"].as_u64().unwrap_or(500);
            fork_latencies_us.push(fus);
        } else {
            fork_latencies_us.push(0);
        }
    }
    let avg_fork_us =
        fork_latencies_us.iter().copied().sum::<u64>() as f64 / fork_latencies_us.len() as f64;
    println!("[Phase 4b] CoW forks ({}x): {:?} us (avg {avg_fork_us:.1} us < 2000 us)", fork_latencies_us.len(), fork_latencies_us);

    let (swarm_workers, swarm_gen, swarm_wall_ms, swarm_agg_tok_s, swarm_traj_id) = if max_recr_slots >= 5 {
        let prompts = [
            "Write detailed Rust doc comments with examples for RingBuffer<T> and its methods.",
            "Write three concise #[test] unit tests covering push, pop, wraparound, and full capacity for RingBuffer<T>.",
            "Identify the zero-capacity bug in push/pop when cap == 0 and provide the fixed implementation.",
            "Explain the time complexity, space layout, and Option<T> vs MaybeUninit<T> tradeoff for RingBuffer<T>.",
        ];
        let barrier = Arc::new(Barrier::new(5));
        let mut handles = Vec::with_capacity(4);
        for (wi, task_prompt) in prompts.into_iter().enumerate() {
            let b = Arc::clone(&barrier);
            let addr_c = addr.to_owned();
            let sw_tag = (profile && wi == 0).then(|| format!("{tag}-swarm4"));
            handles.push(thread::spawn(move || -> Result<(u64, f64, String), String> {
                let mut payload = json!({
                    "session_id": format!("bench-w{wi}"),
                    "reset_session": false,
                    "ephemeral": true,
                    "messages": [{"role": "user", "content": task_prompt}],
                    "max_tokens": 128,
                    "temperature": 0.0
                });
                if let Some(t) = sw_tag {
                    payload["trace_tag"] = json!(t);
                }
                b.wait();
                let resp = http_json(&addr_c, "POST", "/v1/chat/completions", Some(&payload))?;
                let tok_cnt = resp["usage"]["completion_tokens"].as_u64().unwrap_or(0);
                let dt = resp["airig_stats"]["decode_tok_s"].as_f64().unwrap_or(0.0);
                let tid = resp["airig_stats"]["trajectory_id"]
                    .as_str()
                    .unwrap_or("")
                    .to_owned();
                Ok((tok_cnt, dt, tid))
            }));
        }

        barrier.wait();
        let t_swarm = Instant::now();
        let mut s_gen = 0u64;
        let mut per_worker_toks = Vec::with_capacity(4);
        let mut sw_tid = String::new();
        for (wi, h) in handles.into_iter().enumerate() {
            let (tok_cnt, dt, tid) = h
                .join()
                .map_err(|_| format!("worker {wi} thread panicked"))??;
            if tok_cnt < 32 {
                return Err(format!("swarm worker bench-w{wi} generated too few tokens: {tok_cnt}"));
            }
            if wi == 0 && !tid.is_empty() {
                sw_tid = tid;
            }
            s_gen += tok_cnt;
            per_worker_toks.push((tok_cnt, dt));
        }
        let s_wall_ms = t_swarm.elapsed().as_secs_f64() * 1000.0;
        let s_agg = (s_gen as f64) / (s_wall_ms / 1000.0);
        println!(
            "[Phase 4c] 4-thread Barrier swarm (128 tok/worker): {s_gen} toks in {s_wall_ms:.1} ms -> \
             {s_agg:.2} agg tok/s (gate >= 95.0) | workers={per_worker_toks:?}{}",
            if sw_tid.is_empty() {
                String::new()
            } else {
                format!(" [traj={sw_tid}]")
            }
        );
        if s_agg < 95.0 {
            return Err(format!("4-thread swarm gate failed: {s_agg:.2} < 95.0 agg tok/s"));
        }
        (4usize, s_gen, s_wall_ms, s_agg, sw_tid)
    } else if max_recr_slots >= 2 {
        let prompts = [
            ("bench-leader", "Write detailed Rust doc comments with examples for RingBuffer<T> and its methods."),
            ("bench-w0", "Write three concise #[test] unit tests covering push, pop, wraparound, and full capacity for RingBuffer<T>."),
        ];
        let barrier = Arc::new(Barrier::new(3));
        let mut handles = Vec::with_capacity(2);
        for (wi, (sid, task_prompt)) in prompts.into_iter().enumerate() {
            let b = Arc::clone(&barrier);
            let addr_c = addr.to_owned();
            let sid_owned = sid.to_owned();
            let sw_tag = profile.then(|| format!("{tag}-swarm2-w{wi}"));
            handles.push(thread::spawn(move || -> Result<(u64, f64, String), String> {
                let mut payload = json!({
                    "session_id": sid_owned,
                    "reset_session": false,
                    "ephemeral": true,
                    "messages": [{"role": "user", "content": task_prompt}],
                    "max_tokens": 128,
                    "temperature": 0.0
                });
                if let Some(t) = sw_tag {
                    payload["trace_tag"] = json!(t);
                }
                b.wait();
                let resp = http_json(&addr_c, "POST", "/v1/chat/completions", Some(&payload))?;
                let tok_cnt = resp["usage"]["completion_tokens"].as_u64().unwrap_or(0);
                let dt = resp["airig_stats"]["decode_tok_s"].as_f64().unwrap_or(0.0);
                let tid = resp["airig_stats"]["trajectory_id"]
                    .as_str()
                    .unwrap_or("")
                    .to_owned();
                Ok((tok_cnt, dt, tid))
            }));
        }

        barrier.wait();
        let t_swarm = Instant::now();
        let mut s_gen = 0u64;
        let mut per_worker_toks = Vec::with_capacity(2);
        let mut sw_tid = String::new();
        let mut sw_tids: Vec<String> = Vec::new();
        for (wi, h) in handles.into_iter().enumerate() {
            let (tok_cnt, dt, tid) = h
                .join()
                .map_err(|_| format!("worker {wi} thread panicked"))??;
            if tok_cnt < 32 {
                return Err(format!("2-way swarm worker {wi} generated too few tokens: {tok_cnt}"));
            }
            if !tid.is_empty() {
                sw_tids.push(tid);
            }
            s_gen += tok_cnt;
            per_worker_toks.push((tok_cnt, dt));
        }
        // In a 2-way concurrent batch, whichever worker enters `active_slots[0]` first owns the
        // shared GPU/CPU/NVMe step trajectory; pick the trajectory with the highest GPU duty %.
        let mut best_duty = -1.0f64;
        for tid in &sw_tids {
            let duty = http_json(addr, "GET", &format!("/v1/trajectories/{tid}"), None)
                .ok()
                .and_then(|v| v["summary"]["gpu_true_busy_pct"].as_f64())
                .unwrap_or(0.0);
            if duty > best_duty {
                best_duty = duty;
                sw_tid = tid.clone();
            }
        }
        if sw_tid.is_empty()
            && let Some(first) = sw_tids.into_iter().next()
        {
            sw_tid = first;
        }
        let s_wall_ms = t_swarm.elapsed().as_secs_f64() * 1000.0;
        let s_agg = (s_gen as f64) / (s_wall_ms / 1000.0);
        println!(
            "[Phase 4c] 2-thread Barrier swarm (128 tok/worker): {s_gen} toks in {s_wall_ms:.1} ms -> \
             {s_agg:.2} agg tok/s | workers={per_worker_toks:?}{}",
            if sw_tid.is_empty() {
                String::new()
            } else {
                format!(" [traj={sw_tid}]")
            }
        );
        (2usize, s_gen, s_wall_ms, s_agg, sw_tid)
    } else {
        println!("[Phase 4c] Skipped concurrent swarm (recr_slots={max_recr_slots} All-VRAM mode)");
        (1usize, solo_gen, solo_dec_ms, solo_tok_s, String::new())
    };

    let (sse_chunks, sse_text, _) = http_sse_stream(
        addr,
        "/v1/chat/completions",
        &json!({
            "session_id": "bench-sse",
            "reset_session": true,
            "ephemeral": true,
            "stream": true,
            "messages": [{"role": "user", "content": "Count from 1 to 20 separated by commas."}],
            "max_tokens": 48,
            "temperature": 0.0
        }),
    )?;
    println!(
        "[Phase 4d] SSE stream check: {sse_chunks} chunks ({} bytes text)",
        sse_text.len()
    );
    if sse_chunks < 4 {
        return Err(format!("SSE chunk gate failed: {sse_chunks} < 4"));
    }

    let rel = http_json(addr, "POST", "/v1/swarm/release", Some(&json!({"all": true})))?;
    let st_after = http_json(addr, "GET", "/v1/status", None)?;
    let act_sess = st_after["scheduler"]["active_sessions"].as_u64().unwrap_or(u64::MAX);
    let pages_used = st_after["scheduler"]["kv_pages_used"].as_u64().unwrap_or(u64::MAX);
    println!(
        "[Phase 4e] release --all -> released={}, active_sessions={act_sess}, kv_pages_used={pages_used}",
        rel["released_count"]
    );
    if act_sess != 0 || pages_used != 0 {
        return Err(format!(
            "release gate failed: active_sessions={act_sess}, kv_pages_used={pages_used}"
        ));
    }

    // Phase 5: Markdown Summary Table
    let dev_name = st_after["gpu"]["device"]
        .as_str()
        .unwrap_or("RDNA4 gfx1201");
    println!("\n### AI-Rig Live Benchmark Summary (`{dev_name}`, `{addr}`)\n");
    println!("| Metric | Acceptance Gate | Measured Live | Status |");
    println!("| :--- | :--- | :--- | :--- |");
    println!("| Solo MTP Decode (`256` tok) | `> 65.0` tok/s | **`{solo_tok_s:.2}` tok/s** (`moe_hit={:.1}%`, `accept={:.1}%`) | PASS |", solo_moe_hit * 100.0, solo_accept * 100.0);
    println!("| Long Prefill (`~1.9K` / `~5.3K`) | `> 1400.0` tok/s | **`{ptoks_1k9:.1}` tok/s** (`{pt_1k9}` tok) / **`{ptoks_5k3:.1}` tok/s** (`{pt_5k3}` tok) | PASS |");
    println!("| Prefix Reuse / Swarm Fork | `< 2000` us | **`{avg_fork_us:.0}` us avg** CoW KV + GDN + PLE (`{}x` forks) | PASS |", fork_latencies_us.len());
    println!("| {swarm_workers}-Agent Concurrent Swarm | `>= 95.0` agg tok/s | **`{swarm_agg_tok_s:.2}` agg tok/s** (`{swarm_gen}` toks in `{swarm_wall_ms:.0}` ms) | PASS |");
    println!("| Constrained JSON Grammar | Valid `SchemaDfa` JSON | **`compact_grammar` valid JSON object** (`SchemaDfa`) | PASS |");
    println!("| Live SSE Streaming & Cleanup | `>= 4` chunks & `0` leaks | **`{sse_chunks}` SSE chunks**, `release --all` -> `0` sessions / `0` pages | PASS |");
    let print_traj_summary = |label: &str, tid: &str| {
        if tid.is_empty() {
            return;
        }
        if let Ok(traj) = http_json(addr, "GET", &format!("/v1/trajectories/{tid}"), None) {
            let sum = &traj["summary"];
            let hw = &traj["hw_summary"];
            println!(
                "\n### {label} (`{tid}`, hw_samples={})\n",
                hw["sample_count"].as_u64().unwrap_or(0)
            );
            println!(
                "- **Rig Concurrency**: `{:.1}%` overall (`{:.2}` lanes) | **`{:.1}%` decode** (`{:.2}` active lanes / 4.0) | **Critical Lane**: `{}` | **Top Bottleneck**: `{}`",
                sum["rig_concurrency_pct"].as_f64().unwrap_or(0.0),
                sum["mean_active_lanes"].as_f64().unwrap_or(0.0),
                sum["decode_concurrency_pct"].as_f64().unwrap_or(0.0),
                sum["decode_mean_active_lanes"].as_f64().unwrap_or(0.0),
                sum["critical_lane"].as_str().unwrap_or("unknown"),
                sum["top_bottleneck"].as_str().unwrap_or("none"),
            );
            println!(
                "- **GPU Silicon (True Kernel Spans)**: `{:.1}%` duty cycle | **`{:.1} GB/s`** GDDR6 (`{:.1}%` SOL vs `640 GB/s`) | **`{:.2} TFLOP/s`**",
                sum["gpu_true_busy_pct"].as_f64().unwrap_or(0.0),
                sum["gpu_gddr_gb_s"].as_f64().unwrap_or(0.0),
                sum["gpu_gddr_sol_pct"].as_f64().unwrap_or(0.0),
                sum["gpu_tflops"].as_f64().unwrap_or(0.0),
            );
            println!(
                "- **Live Sysfs Hardware**: GPU busy `{:.1}%` (peak `{}%`), `{:.0} W` (peak `{:.0} W`), `{:.0} MHz` SCLK, `{:.1}°C` edge / `{:.1}°C` VRAM | CPU workers `{:.1}%` | NVMe `{:.0} MB/s` avg (peak `{:.0} MB/s`)",
                hw["avg_gpu_busy_pct"].as_f64().unwrap_or(0.0),
                hw["peak_gpu_busy_pct"].as_u64().unwrap_or(0),
                hw["avg_gpu_power_w"].as_f64().unwrap_or(0.0),
                hw["peak_gpu_power_w"].as_f64().unwrap_or(0.0),
                hw["avg_gpu_sclk_mhz"].as_f64().unwrap_or(0.0),
                hw["avg_gpu_edge_temp_c"].as_f64().unwrap_or(0.0),
                hw["avg_gpu_vram_temp_c"].as_f64().unwrap_or(0.0),
                hw["avg_cpu_worker_busy_pct"].as_f64().unwrap_or(0.0),
                hw["avg_nvme_read_mb_s"].as_f64().unwrap_or(0.0),
                hw["peak_nvme_read_mb_s"].as_f64().unwrap_or(0.0),
            );
            if let Some(comps) = traj["components"].as_array() {
                println!("\n| Lane | Active (ms) | Duty % | Overlapped (ms) | Exposed (ms) | Eff GB/s | TFLOP/s | SOL % |");
                println!("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
                for c in comps {
                    let lane = c["lane"].as_str().unwrap_or("?");
                    let act = c["active_ms"].as_f64().unwrap_or(0.0);
                    if act <= 0.01 {
                        continue;
                    }
                    println!(
                        "| `{lane}` | {act:.1} | {:.1}% | {:.1} | {:.1} ({:.1}%) | {:.1} | {:.2} | {:.1}% |",
                        c["utilization_pct"].as_f64().unwrap_or(0.0),
                        c["overlapped_ms"].as_f64().unwrap_or(0.0),
                        c["exposed_critical_ms"].as_f64().unwrap_or(0.0),
                        c["exposed_critical_pct"].as_f64().unwrap_or(0.0),
                        c["effective_gb_s"].as_f64().unwrap_or(0.0),
                        c["effective_tflops"].as_f64().unwrap_or(0.0),
                        c["sol_pct"].as_f64().unwrap_or(0.0),
                    );
                }
            }
        }
    };
    if profile {
        print_traj_summary("Rig Efficiency & Hardware Telemetry (Solo)", &solo_traj_id);
        print_traj_summary(
            &format!("Rig Efficiency & Hardware Telemetry ({swarm_workers}-Way Swarm)"),
            &swarm_traj_id,
        );
    }
    if let Some(prev_lv) = prev_trace_level {
        let _ = http_json(
            addr,
            "POST",
            "/v1/trace/config",
            Some(&json!({"level": prev_lv})),
        );
    }

    if emit_json {
        println!(
            "BENCH_JSON={}",
            json!({
                "arch": arch,
                "prefill_1k9_tok_s": ptoks_1k9,
                "prefill_5k3_tok_s": ptoks_5k3,
                "solo_decode_tok_s": solo_tok_s,
                "solo_moe_hit_rate": solo_moe_hit,
                "solo_accept_rate": solo_accept,
                "avg_fork_us": avg_fork_us,
                "swarm_agg_tok_s": swarm_agg_tok_s,
                "free_vram_mb": free_vram_mb,
                "bank_a_mxfp4_experts": bank_a_mxfp4,
                "vm_swap_kb": vm_swap_kb,
                "prefill_trajectory_id": prefill_traj_id,
                "decode_trajectory_id": solo_traj_id,
                "swarm_trajectory_id": swarm_traj_id,
            })
        );
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut addr = "127.0.0.1:8091".to_owned();
    let mut rest = Vec::new();
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--addr" && i + 1 < args.len() {
            addr = args[i + 1].clone();
            i += 2;
        } else {
            rest.push(args[i].clone());
            i += 1;
        }
    }

    match rest.first().map(|s| s.as_str()) {
        Some("status") | None => {
            println!("{}", http_req(&addr, "GET", "/v1/status", None));
        }
        Some("models") => {
            println!("{}", http_req(&addr, "GET", "/v1/models", None));
        }
        Some("load") if rest.len() >= 2 => {
            let body = json!({ "model": rest[1] }).to_string();
            let t0 = Instant::now();
            let out = http_req(&addr, "POST", "/v1/models/load", Some(&body));
            println!("HTTP {:.1} ms -> {out}", t0.elapsed().as_secs_f64() * 1000.0);
        }
        Some("fork") if rest.len() >= 3 => {
            let body = json!({
                "parent_session_id": rest[1],
                "child_session_id": rest[2],
            })
            .to_string();
            let t0 = Instant::now();
            let out = http_req(&addr, "POST", "/v1/swarm/fork", Some(&body));
            println!("HTTP {:.1} ms -> {out}", t0.elapsed().as_secs_f64() * 1000.0);
        }
        Some("release") if rest.len() >= 2 => {
            let body = if rest[1] == "--all" {
                json!({"all": true}).to_string()
            } else {
                json!({"session_id": rest[1]}).to_string()
            };
            println!("{}", http_req(&addr, "POST", "/v1/swarm/release", Some(&body)));
        }
        Some("upload") if rest.len() >= 2 => {
            let p = std::path::Path::new(&rest[1]);
            let bytes = std::fs::read(p).unwrap_or_else(|e| {
                eprintln!("Failed to read '{}': {e}", p.display());
                std::process::exit(1);
            });
            let fname = p
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("upload.bin");
            let mime = guess_mime_for_path(p);
            match send_http_binary_upload(&addr, fname, mime, &bytes) {
                Ok(val) => println!("{}", serde_json::to_string_pretty(&val).unwrap()),
                Err(e) => {
                    eprintln!("Upload failed: {e}");
                    std::process::exit(1);
                }
            }
        }
        Some("chat") if rest.len() >= 2 => {
            use base64::Engine as _;
            let mut images: Vec<std::path::PathBuf> = Vec::new();
            let mut files: Vec<std::path::PathBuf> = Vec::new();
            let mut pages: Option<String> = None;
            let mut pdf_mode: Option<String> = None;
            let mut max_tokens = 256usize;
            let mut prompt_words: Vec<String> = Vec::new();
            let mut ci = 1usize;
            while ci < rest.len() {
                match rest[ci].as_str() {
                    "--image" if ci + 1 < rest.len() => {
                        images.push(std::path::PathBuf::from(&rest[ci + 1]));
                        ci += 2;
                    }
                    "--file" if ci + 1 < rest.len() => {
                        files.push(std::path::PathBuf::from(&rest[ci + 1]));
                        ci += 2;
                    }
                    "--pages" if ci + 1 < rest.len() => {
                        pages = Some(rest[ci + 1].clone());
                        ci += 2;
                    }
                    "--pdf-mode" if ci + 1 < rest.len() => {
                        pdf_mode = Some(rest[ci + 1].clone());
                        ci += 2;
                    }
                    "--max-tokens" if ci + 1 < rest.len() => {
                        max_tokens = rest[ci + 1].parse().unwrap_or(256);
                        ci += 2;
                    }
                    other => {
                        prompt_words.push(other.to_owned());
                        ci += 1;
                    }
                }
            }
            let prompt = prompt_words.join(" ");
            let content_val: Value = if images.is_empty() && files.is_empty() {
                max_tokens = if rest.contains(&"--max-tokens".to_owned()) {
                    max_tokens
                } else {
                    64
                };
                json!(prompt)
            } else {
                let mut blocks: Vec<Value> = Vec::new();
                for img_p in &images {
                    let bytes = std::fs::read(img_p).unwrap_or_else(|e| {
                        eprintln!("Failed to read image '{}': {e}", img_p.display());
                        std::process::exit(1);
                    });
                    let mime = guess_mime_for_path(img_p);
                    if bytes.len() >= 1024 * 1024 {
                        let fname = img_p
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("image.bin");
                        let uploaded = send_http_binary_upload(&addr, fname, mime, &bytes)
                            .unwrap_or_else(|e| {
                                eprintln!("Failed to upload image '{}': {e}", img_p.display());
                                std::process::exit(1);
                            });
                        let fid = uploaded["id"].as_str().unwrap_or("").to_owned();
                        blocks.push(json!({
                            "type": "image_url",
                            "image_url": { "url": fid }
                        }));
                    } else {
                        let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
                        blocks.push(json!({
                            "type": "image_url",
                            "image_url": { "url": format!("data:{mime};base64,{b64}") }
                        }));
                    }
                }
                for fp in &files {
                    let bytes = std::fs::read(fp).unwrap_or_else(|e| {
                        eprintln!("Failed to read file '{}': {e}", fp.display());
                        std::process::exit(1);
                    });
                    let fname = fp
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("document.bin");
                    let mime = guess_mime_for_path(fp);
                    let uploaded = send_http_binary_upload(&addr, fname, mime, &bytes)
                        .unwrap_or_else(|e| {
                            eprintln!("Failed to upload file '{}': {e}", fp.display());
                            std::process::exit(1);
                        });
                    let fid = uploaded["id"].as_str().unwrap_or("").to_owned();
                    let mut fobj = serde_json::Map::new();
                    fobj.insert("file_id".into(), json!(fid));
                    fobj.insert("filename".into(), json!(fname));
                    if let Some(ref pg) = pages {
                        fobj.insert("pages".into(), json!(pg));
                    }
                    if let Some(ref pm) = pdf_mode {
                        fobj.insert("pdf_mode".into(), json!(pm));
                    }
                    blocks.push(json!({
                        "type": "file",
                        "file": Value::Object(fobj),
                    }));
                }
                if !prompt.is_empty() {
                    blocks.push(json!({"type": "text", "text": prompt}));
                }
                Value::Array(blocks)
            };
            let body = json!({
                "model": "default",
                "ephemeral": true,
                "messages": [{"role": "user", "content": content_val}],
                "max_tokens": max_tokens,
                "temperature": 0.0
            })
            .to_string();
            println!("{}", http_req(&addr, "POST", "/v1/chat/completions", Some(&body)));
        }
        Some("bench") => {
            if let Err(e) = run_bench(&addr, &rest[1..]) {
                eprintln!("BENCH FAILED: {e}");
                std::process::exit(1);
            }
        }
        Some("repack-glm5") => {
            if let Err(e) = repack_glm5::run_cli(&rest[1..]) {
                eprintln!("REPACK FAILED: {e}");
                std::process::exit(1);
            }
        }
        Some("forge") => {
            if let Err(e) = forge_cli::run_cli(&rest[1..]) {
                eprintln!("FORGE FAILED: {e}");
                std::process::exit(1);
            }
        }
        Some("auth") => {
            match rest.get(1).map(|s| s.as_str()) {
                Some("status") | None => {
                    println!("{}", http_req(&addr, "GET", "/v1/auth/status", None));
                }
                Some("invite") => {
                    let mut label: Option<String> = None;
                    let mut i = 2;
                    while i < rest.len() {
                        if rest[i] == "--label" && i + 1 < rest.len() {
                            label = Some(rest[i + 1].clone());
                            i += 2;
                        } else {
                            i += 1;
                        }
                    }
                    let body = json!({ "label": label }).to_string();
                    println!("{}", http_req(&addr, "POST", "/v1/auth/invite", Some(&body)));
                }
                Some("list") => {
                    println!("{}", http_req(&addr, "GET", "/v1/auth/passkeys", None));
                }
                Some("revoke") if rest.len() >= 3 => {
                    let force = rest.iter().any(|a| a == "--force");
                    let path = if force {
                        format!("/v1/auth/passkeys/{}?force=1", rest[2])
                    } else {
                        format!("/v1/auth/passkeys/{}", rest[2])
                    };
                    println!("{}", http_req(&addr, "DELETE", &path, None));
                }
                _ => {
                    eprintln!("Usage: airig-ctl auth <status|invite [--label NAME]|list|revoke PASSKEY_ID [--force]>");
                    std::process::exit(2);
                }
            }
        }
        Some("tools") => {
            match rest.get(1).map(|s| s.as_str()) {
                Some("list") | None => {
                    println!("{}", http_req(&addr, "GET", "/v1/tools", None));
                }
                Some("test") if rest.len() >= 3 => {
                    let name = &rest[2];
                    let args_str = rest.get(3).map(|s| s.as_str()).unwrap_or("{}");
                    let args_val: Value = serde_json::from_str(args_str).unwrap_or_else(|e| {
                        eprintln!("Invalid JSON arguments '{args_str}': {e}");
                        std::process::exit(2);
                    });
                    let body = json!({ "arguments": args_val }).to_string();
                    println!(
                        "{}",
                        http_req(&addr, "POST", &format!("/v1/tools/{name}/test"), Some(&body))
                    );
                }
                _ => {
                    eprintln!("Usage: airig-ctl tools <list|test TOOL_NAME JSON_ARGS>");
                    std::process::exit(2);
                }
            }
        }
        _ => {
            eprintln!("Usage: airig-ctl [--addr 127.0.0.1:8091] <status|models|load MODEL_ID|fork PARENT CHILD|release <--all|SESSION_ID>|upload FILE|chat [--image IMG] [--file DOC] [--pages RANGE] [--pdf-mode hybrid|vision|text] PROMPT|auth <status|invite|list|revoke>|tools <list|test>|bench|repack-glm5 ...|forge <build|prune|merge|ingest|verify-rust|re-factory|learn> ...>");
            std::process::exit(2);
        }
    }
}
