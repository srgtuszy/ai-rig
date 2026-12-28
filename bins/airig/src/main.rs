mod ctl_cmd;
mod dsv41_quant;
mod forge_cli;
mod gguf_quant;
mod repack_glm5;
mod serve_cmd;

use airig_router::browser::{StealthBrowseOptions, run_stealth_browse};
use serde_json::json;
use std::path::{Path, PathBuf};

fn find_chromium_binary() -> Result<PathBuf, String> {
    if let Ok(explicit) = std::env::var("AIRIG_CHROMIUM_BIN")
        && !explicit.trim().is_empty()
    {
        let p = PathBuf::from(explicit.trim());
        if p.exists() {
            return Ok(p);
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
            return Ok(p);
        }
    }
    Err("Chromium binary not found on host".into())
}

fn run_browser_probe_cli(args: &[String]) -> i32 {
    let mut target_url = String::new();
    let mut wait_ms = 4500u64;
    let mut wait_selector: Option<String> = None;
    let mut eval_expr: Option<String> = None;
    let mut explicit_profile: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--wait-ms" if i + 1 < args.len() => {
                wait_ms = args[i + 1].parse::<u64>().unwrap_or(4500).clamp(500, 25_000);
                i += 2;
            }
            "--selector" if i + 1 < args.len() => {
                wait_selector = Some(args[i + 1].clone());
                i += 2;
            }
            "--eval" if i + 1 < args.len() => {
                eval_expr = Some(args[i + 1].clone());
                i += 2;
            }
            "--profile" if i + 1 < args.len() => {
                explicit_profile = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            other if !other.starts_with('-') && target_url.is_empty() => {
                target_url = other.to_owned();
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    if target_url.is_empty() {
        eprintln!(
            "Usage: airig browser-probe <url> [--wait-ms 5000] [--selector \"<css>\"] [--eval \"<js>\"] [--profile <dir>]"
        );
        return 2;
    }

    let chrome_bin = match find_chromium_binary() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("browser-probe failed: {e}");
            return 1;
        }
    };
    let locale = std::env::var("AIRIG_BROWSER_LOCALE").unwrap_or_else(|_| "en-US".into());
    let accept_lang =
        std::env::var("AIRIG_BROWSER_ACCEPT_LANG").unwrap_or_else(|_| "en-US,en".into());
    let persist = explicit_profile.is_some();

    match run_stealth_browse(StealthBrowseOptions {
        chrome_bin,
        url: target_url,
        wait_ms,
        wait_for_selector: wait_selector,
        evaluate: eval_expr,
        profile_dir: explicit_profile,
        persist_profile: persist,
        locale,
        accept_lang,
        window_size: "1440,900".into(),
        max_wait_ms: wait_ms + 8000,
    }) {
        Ok(res) => {
            let preview: String = res.visible_text.chars().take(2000).collect();
            let mut out = json!({
                "title": res.title,
                "url": res.final_url,
                "bodyLen": res.visible_text.len(),
                "htmlLen": res.html.len(),
                "challenge": res.blocked_by_challenge,
                "challengeReason": res.challenge_reason,
                "readyState": "complete",
                "controls": res.controls,
                "textPreview": preview,
            });
            if let Some(ev) = res.eval_output
                && let Some(obj) = out.as_object_mut()
            {
                obj.insert("evalResult".into(), json!(ev));
            }
            println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
            0
        }
        Err(e) => {
            eprintln!("browser-probe failed: {e}");
            1
        }
    }
}

fn print_unified_help() {
    eprintln!(
        "AI-Rig Unified Pure-Rust Single Binary (`airig`)\n\
         \n\
         Usage:\n\
           airig serve [SERVE_OPTIONS]                  Start AI-Rig inference gateway, Web Studio, & native Control Plane (:8091)\n\
           airig [--addr HOST:PORT] <CTL_CMD> [ARGS]    Control & benchmark live server:\n\
                                                          status | models | load | fork | release | upload | chat |\n\
                                                          bench | forge | repack-glm5 | auth | tools\n\
           airig autopilot <SUBCMD> [FLAGS]             Run self-improving loop & model watch:\n\
                                                          run-once [--mock-gpu] | scout | consolidate | rollback | goals\n\
           airig code-intel <ACTION> [ARGS]             Tree-sitter AST, Call-Graph & MCP stdio server:\n\
                                                          explore | call-graph | ast | symbols | outline | refs | bridge-kernel | mcp\n\
           airig inspect-hsaco [--filter F] [--disasm K] [--fresh]\n\
                                                        Static RDNA4 gfx1201 HSACO VGPR/LDS/spill/ISA audit\n\
           airig search-knowledge <QUERY...>            Search silicon playbooks & experiments.jsonl\n\
           airig browser-probe <URL> [OPTIONS]          Stealth non-headless Chromium/Xvfb CDP probe\n\
           airig dsv41-quant [OPTIONS]                  DeepSeek-V4.1 AREX / H-AREX / DSpark GGUF quantizer\n\
           airig gguf-quant <manifest.json> [OPTIONS]   Streaming multi-threaded GGUF shard quantizer\n\
         \n\
         Multi-call `argv[0]` aliases supported automatically: `airig-serve`, `airig-ctl`, `code-intel`, `airig-dsv41-quant`, `airig-gguf-quant`."
    );
}

fn is_serve_flag(arg: &str) -> bool {
    matches!(
        arg,
        "--listen"
            | "--tls-listen"
            | "--tls-cert"
            | "--tls-key"
            | "--auth-passkey"
            | "--no-auth"
            | "--auth-rp-id"
            | "--config"
            | "--model"
            | "--shard"
            | "--mtp"
            | "--mmproj"
            | "--no-mmproj"
            | "--engram"
            | "--expert-ranks"
            | "--adapter"
            | "--kv-pages"
            | "--recr-slots"
            | "--max-gpu-moe-layers"
            | "--spec-k"
            | "--spec-min-p"
            | "--no-mtp"
            | "--calibrate-experts"
            | "--tools-only"
            | "--tool-list"
            | "--tool-exec"
    )
}

#[tokio::main(flavor = "multi_thread", worker_threads = 4)]
async fn main() {
    let args: Vec<String> = std::env::args().collect();
    let argv0_name = args
        .first()
        .and_then(|s| Path::new(s).file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("airig");

    match argv0_name {
        "airig-serve" => {
            serve_cmd::run_serve(args).await;
            return;
        }
        "airig-ctl" => {
            ctl_cmd::run_ctl(args);
            return;
        }
        "code-intel" => {
            std::process::exit(airig_intel::code_intel::run_code_intel_cli(&args[1..]));
        }
        "airig-dsv41-quant" => {
            if let Err(e) = dsv41_quant::run_dsv41_quant(args[1..].to_vec()) {
                eprintln!("Error: {e}");
                std::process::exit(1);
            }
            return;
        }
        "airig-gguf-quant" => {
            if let Err(e) = gguf_quant::run_gguf_quant(args) {
                eprintln!("Error: {e}");
                std::process::exit(1);
            }
            return;
        }
        _ => {}
    }

    let Some(sub) = args.get(1).map(String::as_str) else {
        print_unified_help();
        return;
    };

    match sub {
        "-h" | "--help" | "help" => {
            print_unified_help();
        }
        "serve" => {
            let mut serve_args = Vec::with_capacity(args.len() - 1);
            serve_args.push(args[0].clone());
            serve_args.extend_from_slice(&args[2..]);
            serve_cmd::run_serve(serve_args).await;
        }
        _ if is_serve_flag(sub) => {
            serve_cmd::run_serve(args).await;
        }
        "ctl" => {
            let mut ctl_args = Vec::with_capacity(args.len() - 1);
            ctl_args.push(args[0].clone());
            ctl_args.extend_from_slice(&args[2..]);
            ctl_cmd::run_ctl(ctl_args);
        }
        "autopilot" => {
            let code = airig_autopilot::run_autopilot_cli(&args[2..]).await;
            std::process::exit(code);
        }
        "code-intel" | "code_intel" => {
            let code = airig_intel::code_intel::run_code_intel_cli(&args[2..]);
            std::process::exit(code);
        }
        "inspect-hsaco" => {
            let mut ci = vec!["inspect-hsaco".to_owned()];
            ci.extend_from_slice(&args[2..]);
            std::process::exit(airig_intel::code_intel::run_code_intel_cli(&ci));
        }
        "search-knowledge" => {
            let mut ci = vec!["search-knowledge".to_owned()];
            ci.extend_from_slice(&args[2..]);
            std::process::exit(airig_intel::code_intel::run_code_intel_cli(&ci));
        }
        "browser-probe" => {
            std::process::exit(run_browser_probe_cli(&args[2..]));
        }
        "dsv41-quant" => {
            if let Err(e) = dsv41_quant::run_dsv41_quant(args[2..].to_vec()) {
                eprintln!("Error: {e}");
                std::process::exit(1);
            }
        }
        "gguf-quant" => {
            let mut qargs = vec![args[0].clone()];
            qargs.extend_from_slice(&args[2..]);
            if let Err(e) = gguf_quant::run_gguf_quant(qargs) {
                eprintln!("Error: {e}");
                std::process::exit(1);
            }
        }
        "quant" => match args.get(2).map(String::as_str) {
            Some("dsv41") => {
                if let Err(e) = dsv41_quant::run_dsv41_quant(args[3..].to_vec()) {
                    eprintln!("Error: {e}");
                    std::process::exit(1);
                }
            }
            Some("gguf") => {
                let mut qargs = vec![args[0].clone()];
                qargs.extend_from_slice(&args[3..]);
                if let Err(e) = gguf_quant::run_gguf_quant(qargs) {
                    eprintln!("Error: {e}");
                    std::process::exit(1);
                }
            }
            _ => {
                eprintln!("Usage: airig quant <dsv41|gguf> [OPTIONS]");
                std::process::exit(2);
            }
        },
        // All top-level airig-ctl commands work directly on `airig <cmd>`!
        _ => {
            ctl_cmd::run_ctl(args);
        }
    }
}
