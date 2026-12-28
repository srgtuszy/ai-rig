use airig_models::{EngineBackend, EngineConfig};
use airig_router::SwarmConfig;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

static PGO_TERM_REQUESTED: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn pgo_sigterm_handler(_sig: libc::c_int) {
    PGO_TERM_REQUESTED.store(true, Ordering::Relaxed);
}

fn maybe_install_pgo_flush_watcher() {
    if std::env::var("AIRIG_PGO_FLUSH_ON_TERM").ok().as_deref() != Some("1") {
        return;
    }
    #[cfg(unix)]
    unsafe {
        libc::signal(
            libc::SIGTERM,
            pgo_sigterm_handler as *const () as libc::sighandler_t,
        );
        libc::signal(
            libc::SIGINT,
            pgo_sigterm_handler as *const () as libc::sighandler_t,
        );
    }
    let _ = std::thread::Builder::new()
        .name("airig-pgo-exit".into())
        .spawn(|| {
            while !PGO_TERM_REQUESTED.load(Ordering::Relaxed) {
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            std::process::exit(0);
        });
}

pub async fn run_serve(args: Vec<String>) {
    maybe_install_pgo_flush_watcher();
    let mut listen: Option<String> = None;
    let mut tls_listen: Option<String> = std::env::var("AIRIG_TLS_LISTEN")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    let mut tls_cert: Option<String> = std::env::var("AIRIG_TLS_CERT")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    let mut tls_key: Option<String> = std::env::var("AIRIG_TLS_KEY")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    let mut auth_passkey_override: Option<bool> = std::env::var("AIRIG_AUTH_PASSKEY")
        .ok()
        .map(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"));
    let mut auth_rp_ids_extra: Vec<String> = std::env::var("AIRIG_AUTH_RP_IDS")
        .ok()
        .map(|s| {
            s.split(',')
                .map(|x| x.trim().to_owned())
                .filter(|x| !x.is_empty())
                .collect()
        })
        .unwrap_or_default();
    let mut model_override: Option<String> = None;
    let mut config_path = PathBuf::from("config/nodes.toml");
    let mut calibrate_out: Option<PathBuf> = None;
    let mut tools_only = false;
    let mut tool_list_cli = false;
    let mut tool_exec_name: Option<String> = None;
    let mut tool_cli_cwd: Option<String> = None;
    let mut tool_cli_args: Option<String> = None;
    let mut eng_cfg = EngineConfig::default();
    let mut explicit_shards = std::env::var("AIRIG_MODEL_SHARDS")
        .ok()
        .is_some_and(|s| !s.trim().is_empty());
    let mut explicit_mtp = std::env::var("AIRIG_MTP_PATH").is_ok();
    let mut explicit_mmproj = std::env::var("AIRIG_MMPROJ_PATH")
        .ok()
        .is_some_and(|s| !s.trim().is_empty())
        || std::env::var("AIRIG_DISABLE_VISION").ok().as_deref() == Some("1");
    let mut explicit_engram = std::env::var("AIRIG_ENGRAM_PATH").is_ok();
    let mut explicit_ranks = std::env::var("AIRIG_EXPERT_RANK_PATH")
        .ok()
        .is_some_and(|s| !s.trim().is_empty());
    let mut explicit_adapter = false;
    let mut explicit_kv_pages = false;
    let mut explicit_recr_slots = false;
    let mut explicit_spec_k = false;
    let mut explicit_spec_min_p = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--listen" if i + 1 < args.len() => {
                listen = Some(args[i + 1].clone());
                i += 2;
            }
            "--tls-listen" if i + 1 < args.len() => {
                tls_listen = Some(args[i + 1].clone());
                i += 2;
            }
            "--tls-cert" if i + 1 < args.len() => {
                tls_cert = Some(args[i + 1].clone());
                i += 2;
            }
            "--tls-key" if i + 1 < args.len() => {
                tls_key = Some(args[i + 1].clone());
                i += 2;
            }
            "--auth-passkey" => {
                auth_passkey_override = Some(true);
                i += 1;
            }
            "--no-auth" => {
                auth_passkey_override = Some(false);
                i += 1;
            }
            "--auth-rp-id" if i + 1 < args.len() => {
                auth_rp_ids_extra.push(args[i + 1].clone());
                i += 2;
            }
            "--model" if i + 1 < args.len() => {
                model_override = Some(args[i + 1].clone());
                i += 2;
            }
            "--config" if i + 1 < args.len() => {
                config_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--kv-pages" if i + 1 < args.len() => {
                eng_cfg.kv_pages = args[i + 1].parse().expect("invalid --kv-pages");
                explicit_kv_pages = true;
                i += 2;
            }
            "--recr-slots" if i + 1 < args.len() => {
                eng_cfg.recr_slots = args[i + 1].parse().expect("invalid --recr-slots");
                explicit_recr_slots = true;
                i += 2;
            }
            "--max-gpu-moe-layers" if i + 1 < args.len() => {
                eng_cfg.max_gpu_moe_layers =
                    Some(args[i + 1].parse().expect("invalid --max-gpu-moe-layers"));
                i += 2;
            }
            "--no-mtp" => {
                eng_cfg.enable_mtp = false;
                eng_cfg.spec_k = 0;
                explicit_spec_k = true;
                i += 1;
            }
            "--spec-k" if i + 1 < args.len() => {
                let k: usize = args[i + 1].parse().expect("invalid --spec-k");
                eng_cfg.spec_k = k;
                if k == 0 {
                    eng_cfg.enable_mtp = false;
                }
                explicit_spec_k = true;
                i += 2;
            }
            "--spec-min-p" if i + 1 < args.len() => {
                let p: f32 = args[i + 1].parse().expect("invalid --spec-min-p");
                eng_cfg.spec_min_p = p;
                explicit_spec_min_p = true;
                i += 2;
            }
            "--calibrate-experts" if i + 1 < args.len() => {
                calibrate_out = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--tools-only" => {
                tools_only = true;
                i += 1;
            }
            "--tool-list" => {
                tool_list_cli = true;
                i += 1;
            }
            "--tool-exec" if i + 1 < args.len() => {
                tool_exec_name = Some(args[i + 1].clone());
                i += 2;
            }
            "--cwd" if i + 1 < args.len() => {
                tool_cli_cwd = Some(args[i + 1].clone());
                i += 2;
            }
            "--args" if i + 1 < args.len() => {
                tool_cli_args = Some(args[i + 1].clone());
                i += 2;
            }
            "--shard" if i + 1 < args.len() => {
                if !explicit_shards || args.iter().take(i).all(|a| a != "--shard") {
                    eng_cfg.model_shards.clear();
                }
                eng_cfg.model_shards.push(PathBuf::from(&args[i + 1]));
                explicit_shards = true;
                i += 2;
            }
            "--mtp" if i + 1 < args.len() => {
                let s = args[i + 1].trim();
                eng_cfg.mtp_path = if s.is_empty() {
                    None
                } else {
                    Some(PathBuf::from(s))
                };
                explicit_mtp = true;
                i += 2;
            }
            "--mmproj" if i + 1 < args.len() => {
                let s = args[i + 1].trim();
                if s.is_empty() {
                    eng_cfg.mmproj_path = None;
                } else {
                    eng_cfg.mmproj_path = Some(PathBuf::from(s));
                    eng_cfg.enable_vision = true;
                }
                explicit_mmproj = true;
                i += 2;
            }
            "--no-mmproj" => {
                eng_cfg.enable_vision = false;
                eng_cfg.mmproj_path = None;
                explicit_mmproj = true;
                i += 1;
            }
            "--engram" if i + 1 < args.len() => {
                let s = args[i + 1].trim();
                eng_cfg.engram_path = if s.is_empty() {
                    None
                } else {
                    Some(PathBuf::from(s))
                };
                explicit_engram = true;
                i += 2;
            }
            "--expert-ranks" if i + 1 < args.len() => {
                eng_cfg.expert_rank_path = Some(PathBuf::from(&args[i + 1]));
                explicit_ranks = true;
                i += 2;
            }
            "--adapter" if i + 1 < args.len() => {
                eng_cfg.adapter_path = Some(PathBuf::from(&args[i + 1]));
                explicit_adapter = true;
                i += 2;
            }
            "--help" | "-h" => {
                eprintln!(
                    "Usage: airig-serve [OPTIONS]\n\
                     \n\
                     Options:\n\
                       --listen <HOST:PORT>         Bind HTTP address (default: config/nodes.toml or 127.0.0.1:8091)\n\
                       --tls-listen <HOST:PORT>     Optional native HTTPS/TLS bind address (e.g. 0.0.0.0:8443)\n\
                       --tls-cert <PATH>            TLS certificate PEM path (auto local CA / tailscale.crt if omitted)\n\
                       --tls-key <PATH>             TLS private key PEM path\n\
                       --auth-passkey               Enable Passkey-only (WebAuthn) auth for remote/proxied requests\n\
                       --no-auth                    Disable Passkey auth\n\
                       --auth-rp-id <DOMAIN>        Additional allowed WebAuthn RP ID domain (repeatable)\n\
                       --config <PATH>              Swarm TOML config path (default: config/nodes.toml)\n\
                       --model <ID>                 Initial local model ID/alias from [[models]] in config\n\
                       --shard <PATH>               GGUF shard path (repeatable; overrides AIRIG_MODEL_SHARDS)\n\
                       --mtp <PATH>                 MTP/DSpark draft GGUF path (overrides AIRIG_MTP_PATH)\n\
                       --mmproj <PATH>              Multimodal vision projector GGUF path (overrides AIRIG_MMPROJ_PATH)\n\
                       --no-mmproj                  Disable multimodal vision projector discovery/loading\n\
                       --engram <PATH>              Engram GGUF table path (overrides AIRIG_ENGRAM_PATH)\n\
                       --expert-ranks <PATH>        Calibrated AREX expert rank table path\n\
                       --adapter <PATH>             Startup .safetensors LoRA adapter path\n\
                       --kv-pages <N>               Paged FP8 KV pool pages (16 tok/page; default: 8192 = 131K)\n\
                       --recr-slots <N>             Recurrent GDN/Conv/PLE slot count (default: 5)\n\
                       --max-gpu-moe-layers <N>     Cap resident GPU MoE layer count\n\
                       --spec-k <K>                 Speculative draft length (default: 4; 0 disables MTP)\n\
                       --spec-min-p <P>             Speculative draft confidence threshold (default model-specific)\n\
                       --no-mtp                     Disable Multi-Token Prediction drafting\n\
                       --calibrate-experts <OUT>    Run offline AREX expert calibration and write binary table\n\
                       --tools-only                 Serve only /v1/tools* without loading a model (offline tool/skill checks)\n\
                       --tool-list [--cwd <DIR>]    Print unified ToolRegistry JSON catalog and exit (no GPU load)\n\
                       --tool-exec <NAME> [--cwd <DIR>] [--args <JSON>]\n\
                                                    Execute one unified tool directly (reads JSON from stdin if --args omitted)"
                );
                return;
            }
            other => {
                eprintln!("Unknown flag: {other}");
                std::process::exit(2);
            }
        }
    }

    if calibrate_out.is_some() {
        eng_cfg.enable_mtp = false;
        eng_cfg.spec_k = 0;
    }

    let mut swarm_cfg = if config_path.exists() {
        SwarmConfig::load_toml(&config_path).expect("load config")
    } else {
        SwarmConfig::default()
    };
    if let Some(repo_root) = config_path
        .canonicalize()
        .ok()
        .and_then(|p| p.parent().and_then(|c| c.parent()).map(|r| r.to_path_buf()))
    {
        let resolve_rel = |raw: &str| -> String {
            let p = PathBuf::from(raw);
            if p.is_relative() && !p.exists() {
                repo_root.join(p).to_string_lossy().into_owned()
            } else {
                raw.to_owned()
            }
        };
        for m in &mut swarm_cfg.models {
            for s in &mut m.shards {
                *s = resolve_rel(s);
            }
            if let Some(ref mut mp) = m.mtp_path {
                *mp = resolve_rel(mp);
            }
            if let Some(ref mut mmp) = m.mmproj_path {
                *mmp = resolve_rel(mmp);
            }
            if let Some(ref mut ep) = m.engram_path {
                *ep = resolve_rel(ep);
            }
            if let Some(ref mut rp) = m.expert_rank_path {
                *rp = resolve_rel(rp);
            }
            if let Some(ref mut ap) = m.adapter_path {
                let cand = PathBuf::from(ap.as_str());
                if cand.is_relative() && !cand.exists() && repo_root.join(&cand).exists() {
                    *ap = repo_root.join(cand).to_string_lossy().into_owned();
                }
            }
        }
    }
    if let Some(l) = listen {
        swarm_cfg.gateway.listen = l;
    }
    if let Some(tl) = tls_listen {
        swarm_cfg.gateway.tls_listen = Some(tl);
    }
    if let Some(tc) = tls_cert {
        swarm_cfg.gateway.tls_cert = Some(tc);
    }
    if let Some(tk) = tls_key {
        swarm_cfg.gateway.tls_key = Some(tk);
    }
    if let Some(ap) = auth_passkey_override {
        swarm_cfg.gateway.auth_passkey_enabled = ap;
    }
    for rp in auth_rp_ids_extra {
        if !swarm_cfg.gateway.auth_rp_ids.contains(&rp) {
            swarm_cfg.gateway.auth_rp_ids.push(rp);
        }
    }
    if let Some(ref m_id) = model_override {
        if let Some(reg) = swarm_cfg.find_local_model(m_id) {
            swarm_cfg.gateway.default_model = reg.id.clone();
        } else {
            swarm_cfg.gateway.default_model = m_id.clone();
        }
    }

    if tool_list_cli {
        println!("{}", airig_router::tools::run_cli_tool_list(tool_cli_cwd.as_deref()).await);
        return;
    }

    if let Some(ref tname) = tool_exec_name {
        use std::io::Read;
        let raw_args = match tool_cli_args {
            Some(s) => s,
            None => {
                let mut stdin_buf = String::new();
                let _ = std::io::stdin().read_to_string(&mut stdin_buf);
                if stdin_buf.trim().is_empty() {
                    "{}".to_owned()
                } else {
                    stdin_buf
                }
            }
        };
        let (valid_json, json_out) =
            airig_router::tools::run_cli_tool_exec(tname, &raw_args, tool_cli_cwd.as_deref()).await;
        println!("{json_out}");
        if !valid_json {
            std::process::exit(1);
        }
        return;
    }

    if tools_only {
        eprintln!(
            "AI-Rig tools-only mode on {} (no model load)",
            swarm_cfg.gateway.listen
        );
        airig_router::serve_tools_only(swarm_cfg)
            .await
            .expect("airig-serve tools-only failed");
        return;
    }

    let mut base_eng_cfg = eng_cfg.clone();
    if !explicit_shards
        && let Some(reg) = swarm_cfg
            .find_local_model(&swarm_cfg.gateway.default_model)
            .cloned()
    {
        let cli_mtp = eng_cfg.mtp_path.clone();
        let cli_mmproj = eng_cfg.mmproj_path.clone();
        let cli_enable_vision = eng_cfg.enable_vision;
        let cli_engram = eng_cfg.engram_path.clone();
        let cli_ranks = eng_cfg.expert_rank_path.clone();
        let cli_adapter = eng_cfg.adapter_path.clone();
        let cli_kv = eng_cfg.kv_pages;
        let cli_recr = eng_cfg.recr_slots;
        let cli_spec_k = eng_cfg.spec_k;
        let cli_spec_min_p = eng_cfg.spec_min_p;
        eng_cfg = airig_router::build_engine_config_for_model(&base_eng_cfg, &reg);
        if explicit_mtp {
            eng_cfg.mtp_path = cli_mtp;
        }
        if explicit_mmproj {
            eng_cfg.mmproj_path = cli_mmproj;
            eng_cfg.enable_vision = cli_enable_vision;
        }
        if explicit_engram {
            eng_cfg.engram_path = cli_engram;
        }
        if explicit_ranks {
            eng_cfg.expert_rank_path = cli_ranks;
        }
        if explicit_adapter {
            eng_cfg.adapter_path = cli_adapter;
        }
        if explicit_kv_pages {
            eng_cfg.kv_pages = cli_kv;
        }
        if explicit_recr_slots {
            eng_cfg.recr_slots = cli_recr;
        }
        if explicit_spec_k {
            eng_cfg.spec_k = cli_spec_k;
        }
        if explicit_spec_min_p {
            eng_cfg.spec_min_p = cli_spec_min_p;
        }
        base_eng_cfg.model_shards = eng_cfg.model_shards.clone();
    }

    if eng_cfg.model_shards.is_empty() {
        eprintln!(
            "No GGUF model shards found.\n\
             Pass --shard <PATH> (repeatable), configure [[models]] in config/nodes.toml,\n\
             set AIRIG_MODEL_SHARDS=<p1>:<p2>, or place/symlink your .gguf shards under ${{AIRIG_DATA_DIR:-~/.local/share/ai-rig}}/models/."
        );
        std::process::exit(2);
    }

    eprintln!(
        "AI-Rig starting on {} (model='{}', loading {} shards)...",
        swarm_cfg.gateway.listen,
        swarm_cfg.gateway.default_model,
        eng_cfg.model_shards.len()
    );
    let t0 = std::time::Instant::now();
    let mut engine = EngineBackend::load(eng_cfg).expect("load EngineBackend");
    if engine.is_glm5() && swarm_cfg.gateway.default_model == "qwen3.8-flash-next" {
        swarm_cfg.gateway.default_model = "huihui-glm-5.3-flash-abliterated-iq2".to_owned();
        for n in &mut swarm_cfg.nodes {
            if n.kind == "hip_gfx1201" && n.model == "qwen3.8-flash-next" {
                n.model = "huihui-glm-5.3-flash-abliterated-iq2".to_owned();
            }
        }
    }
    let st = engine.stats();
    eprintln!(
        "Loaded [{}] in {:.2} s on {} | VRAM free={}/{} MiB | GPU MoE={}/{} layers ({}/{} experts, {} MiB) | MTP={} ({} MiB, spec_k={}) | CPU workers={}",
        engine.arch_name(),
        t0.elapsed().as_secs_f64(),
        st.device_name,
        st.free_vram_mb,
        st.total_vram_mb,
        st.moe_gpu_layers,
        st.moe_total_layers,
        st.moe_gpu_experts,
        st.moe_total_experts,
        st.moe_vram_mb,
        st.mtp_enabled,
        st.mtp_vram_mb,
        engine.default_spec_k(),
        engine.cpu_workers()
    );

    if let Some(out_path) = calibrate_out {
        let t_cal = std::time::Instant::now();
        let corpus = if engine.is_glm5() {
            GLM5_CALIBRATION_CORPUS
        } else if engine.is_deepseek41() {
            DSV41_CALIBRATION_CORPUS
        } else if engine.is_qwen4() {
            QWEN4_CALIBRATION_CORPUS
        } else {
            CALIBRATION_CORPUS
        };
        let entries = engine
            .save_calibrated_expert_ranks(&out_path, corpus)
            .expect("calibrate expert ranks");
        eprintln!(
            "Calibrated {} AREX entries to {} in {:.2} s",
            entries.len(),
            out_path.display(),
            t_cal.elapsed().as_secs_f64()
        );
        return;
    }

    airig_router::serve_with_base_config(engine, swarm_cfg, base_eng_cfg)
        .await
        .expect("airig-serve failed");
}

const CALIBRATION_CORPUS: &[&str] = &[
    "<|im_start|>system\nYou are a software systems engineer.<|im_end|>\n<|im_start|>user\nExplain the design of a lock-free multi-producer ring buffer in C++20 with cache-line padding to prevent false sharing, memory_order_acquire/release semantics, and a short benchmark harness.<|im_end|>\n<|im_start|>assistant\n<think>\nWe need a single-consumer/multi-producer or MPMC bounded ring buffer using std::atomic sequence numbers per slot, alignas(64) head/tail indices, and explicit acquire/release barriers.\n</think>\n```cpp\n#include <atomic>\n#include <cstddef>\n#include <vector>\ntemplate <typename T>\nclass MpmcQueue {\n  struct Slot { std::atomic<size_t> seq; T val; };\n  alignas(64) std::atomic<size_t> head_{0};\n  alignas(64) std::atomic<size_t> tail_{0};\n  std::vector<Slot> buf_;\n  size_t mask_;\npublic:\n  explicit MpmcQueue(size_t pow2) : buf_(pow2), mask_(pow2 - 1) {\n    for (size_t i = 0; i < pow2; ++i) buf_[i].seq.store(i, std::memory_order_relaxed);\n  }\n};\n```<|im_end|>",
    "<|im_start|>user\nWrite an async Python FastAPI + SQLAlchemy Core service that batches webhook deliveries with exponential backoff, idempotency keys in PostgreSQL, and Prometheus latency histograms.<|im_end|>\n<|im_start|>assistant\nWe can model deliveries in a Postgres `webhook_outbox` table indexed by `(status, next_attempt_at)` using `SELECT ... FOR UPDATE SKIP LOCKED` inside an async worker loop:\n```python\nimport asyncio, random\nasync def dispatch_batch(pool, client):\n    async with pool.acquire() as conn:\n        rows = await conn.fetch(\"\"\"\n            SELECT id, endpoint, payload, attempt\n            FROM webhook_outbox\n            WHERE status = 'pending' AND next_attempt_at <= now()\n            ORDER BY next_attempt_at LIMIT 64 FOR UPDATE SKIP LOCKED\n        \"\"\")\n        return len(rows)\n```<|im_end|>",
    "<|im_start|>user\nGiven a TypeScript AST transformer using the compiler API, rewrite deprecated React class components to functional hooks while preserving ref forwarding and strict props interfaces.<|im_end|>\n<|im_start|>assistant\n```ts\nimport ts from 'typescript';\nexport function transformFile(sf: ts.SourceFile): ts.SourceFile {\n  const factory = ts.factory;\n  const visit: ts.Visitor = (node) => {\n    if (ts.isClassDeclaration(node) && node.heritageClauses) {\n      return factory.createVariableStatement(undefined, factory.createVariableDeclarationList([], ts.NodeFlags.Const));\n    }\n    return ts.visitEachChild(node, visit, undefined);\n  };\n  return ts.visitNode(sf, visit) as ts.SourceFile;\n}\n```<|im_end|>",
    "<|im_start|>user\nDerive the closed-form solution for ridge regression `(X^T X + lambda I)^{-1} X^T y`, prove why the matrix `X^T X + lambda I` is strictly positive definite for `lambda > 0`, and implement QR decomposition via Householder reflections.<|im_end|>\n<|im_start|>assistant\nFor any nonzero vector `v`, `v^T (X^T X + lambda I) v = ||Xv||_2^2 + lambda ||v||_2^2 >= lambda ||v||_2^2 > 0`, establishing strict positive definiteness and invertibility. Householder QR avoids squaring the condition number `kappa(X)` during Cholesky factorization.<|im_end|>",
    "<|im_start|>user\nDebug a Linux kernel eBPF verifier failure `R1 offset is outside of the packet` when parsing nested VLAN 802.1Q tags inside an XDP program.<|im_end|>\n<|im_start|>assistant\nThe verifier requires explicit bounds checks against `data_end` after reloading `data` and advancing `nh.pos` per header layer: `if ((void *)(eth + 1) > data_end) return XDP_PASS;`. Also ensure signed 32-bit offsets are zero-extended before pointer arithmetic.<|im_end|>",
    "<|im_start|>user\nDesign a strict OpenAPI 3.1 JSON Schema contract for distributed task scheduling with DAG dependencies, cron expressions, retry policies, and artifact URIs.<|im_end|>\n<|im_start|>assistant\n```json\n{\"task_id\":\"dag-etl-01\",\"schedule\":\"*/15 * * * *\",\"dependencies\":[\"extract-s3\",\"validate-parquet\"],\"retry\":{\"max_attempts\":4,\"backoff_sec\":30},\"artifacts\":[{\"name\":\"summary\",\"uri\":\"s3://bucket/out.json\"}]}\n```<|im_end|>",
    "<|im_start|>user\nWrite SQLite window-function queries to compute 7-day rolling retention cohorts, session funnel drop-off rates, and p95 latency per endpoint.<|im_end|>\n<|im_start|>assistant\n```sql\nWITH cohorts AS (\n  SELECT user_id, date(min(created_at)) AS cohort_day FROM events GROUP BY user_id\n)\nSELECT c.cohort_day, count(DISTINCT e.user_id) AS active_users\nFROM cohorts c JOIN events e ON e.user_id = c.user_id\nGROUP BY c.cohort_day ORDER BY c.cohort_day;\n```<|im_end|>",
    "<|im_start|>user\nExplain the trade-offs between Raft leader lease reads, ReadIndex heartbeats, and follower reads in geo-distributed key-value stores under asymmetric network partitions.<|im_end|>\n<|im_start|>assistant\nReadIndex avoids clock-skew dependence by forcing a round of AppendEntries heartbeats to confirm leadership before serving linearizable reads at `commitIndex`, whereas lease reads cut read latency in half inside a single datacenter at the cost of bounded monotonic clock assumptions.<|im_end|>",
    "<|im_start|>user\nSummarize best practices for optimizing AMD RDNA4 wave32 compute shaders: occupancy vs VGPR pressure, LDS bank conflict avoidance, and coalesced 128-bit vector loads.<|im_end|>\n<|im_start|>assistant\nPrefer wave32 subgroup reductions (`__shfl_xor`) over shared-memory barriers when data stays within 32 lanes, align LDS structs or pad strides to avoid 32-bank conflicts, and vectorize global memory accesses via `float4`/`uint4` (`global_load_b128`).<|im_end|>",
    "<|im_start|>user\nWrite a concise analysis comparing HTTP/2 HPACK stream multiplexing head-of-line blocking vs HTTP/3 QUIC independent stream recovery over lossy mobile links.<|im_end|>\n<|im_start|>assistant\nBecause HTTP/2 multiplexes all logical streams over a single TCP byte sequence, losing one packet stalls delivery of every active stream at the kernel socket buffer. QUIC places each stream's frames independently inside UDP datagrams so packet loss affects only the stream carried in that datagram, while 0-RTT connection migration via Connection IDs keeps uploads intact across Wi-Fi to LTE handoffs.<|im_end|>",
    "<|im_start|>user\nImplement a bounded worker pool in Go using context cancellation, buffered job channels, error propagation with errgroup semantics, and graceful drain on SIGTERM.<|im_end|>\n<|im_start|>assistant\n```go\npackage pool\nimport (\n  \"context\"\n  \"sync\"\n)\nfunc RunPool[T any](ctx context.Context, workers int, jobs <-chan T, fn func(context.Context, T) error) error {\n  ctx, cancel := context.WithCancel(ctx)\n  defer cancel()\n  var wg sync.WaitGroup\n  var once sync.Once\n  var firstErr error\n  for i := 0; i < workers; i++ {\n    wg.Add(1)\n    go func() {\n      defer wg.Done()\n      for j := range jobs {\n        if err := fn(ctx, j); err != nil {\n          once.Do(func() { firstErr = err; cancel() })\n        }\n      }\n    }()\n  }\n  wg.Wait()\n  return firstErr\n}\n```<|im_end|>",
    "<|im_start|>user\nExplain Linux virtual memory page fault handling for read-only mmap files: page cache hit vs major fault, transparent hugepages with MADV_HUGEPAGE, and why vm.swappiness=1 prevents anonymous buffer eviction.<|im_end|>\n<|im_start|>assistant\nWhen user space accesses an unmapped virtual address inside an `mmap(..., PROT_READ, MAP_SHARED)` region, the MMU raises a minor page fault if the corresponding 4 KiB folio is already resident in the Linux page cache (or major fault if NVMe I/O is needed to populate it). Setting `vm.swappiness=1` instructs kswapd to reclaim clean page-cache folios strongly ahead of swappable anonymous pages, keeping latency-critical worker memory resident.<|im_end|>",
    "<|im_start|>user\nWrite an async Tokio TCP frame codec in Rust returning `Result<Option<Frame>, CodecError>` with zero-copy slicing over `&mut BytesMut` and pattern matching.<|im_end|>\n<|im_start|>assistant\n```rust\nuse std::io;\n#[derive(Debug, PartialEq, Eq)]\npub enum Frame { Ping, Data(Vec<u8>) }\npub fn decode_frame(buf: &mut Vec<u8>) -> Result<Option<Frame>, io::Error> {\n    if buf.len() < 4 { return Ok(None); }\n    let len = u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;\n    if buf.len() < 4 + len { return Ok(None); }\n    if len == 0 { buf.drain(..4); return Ok(Some(Frame::Ping)); }\n    let payload = buf[4..4 + len].to_vec();\n    buf.drain(..4 + len);\n    Ok(Some(Frame::Data(payload)))\n}\n```<|im_end|>",
    "<|im_start|>user\nImplement an iterative arithmetic expression lexer and parser in Rust using enums, slices, `Ordering`, and two `#[test]` cases.<|im_end|>\n<|im_start|>assistant\n```rust\n#[derive(Debug, Clone, Copy, PartialEq, Eq)]\nenum Tok { Num(i64), Plus, Minus, Star }\nfn lex(s: &str) -> Vec<Tok> {\n    let mut out = Vec::new();\n    let mut cur = 0i64;\n    let mut in_num = false;\n    for b in s.bytes() {\n        match b {\n            b'0'..=b'9' => { cur = cur * 10 + (b - b'0') as i64; in_num = true; }\n            b'+' | b'-' | b'*' => {\n                if in_num { out.push(Tok::Num(cur)); cur = 0; in_num = false; }\n                out.push(match b { b'+' => Tok::Plus, b'-' => Tok::Minus, _ => Tok::Star });\n            }\n            _ => if in_num { out.push(Tok::Num(cur)); cur = 0; in_num = false; }\n        }\n    }\n    if in_num { out.push(Tok::Num(cur)); }\n    out\n}\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test] fn test_lex() { assert_eq!(lex(\"12 + 3 * 4\"), vec![Tok::Num(12), Tok::Plus, Tok::Num(3), Tok::Star, Tok::Num(4)]); }\n}\n```<|im_end|>",
    "<|im_start|>user\nDesign a sharded concurrent hash map in Rust using generic bounds, `RwLock`, `Option` lookup, and a custom `Drop` implementation.<|im_end|>\n<|im_start|>assistant\n```rust\nuse std::collections::HashMap;\nuse std::hash::{BuildHasher, Hash, RandomState};\nuse std::sync::RwLock;\npub struct ShardedMap<K, V, S = RandomState> {\n    shards: Vec<RwLock<HashMap<K, V>>>,\n    hasher: S,\n}\nimpl<K: Eq + Hash, V: Clone, S: BuildHasher> ShardedMap<K, V, S> {\n    pub fn get(&self, key: &K) -> Option<V> {\n        let idx = (self.hasher.hash_one(key) as usize) % self.shards.len();\n        self.shards[idx].read().ok()?.get(key).cloned()\n    }\n    pub fn insert(&self, key: K, val: V) -> Option<V> {\n        let idx = (self.hasher.hash_one(&key) as usize) % self.shards.len();\n        self.shards[idx].write().ok()?.insert(key, val)\n    }\n}\n```<|im_end|>",
    "<|im_start|>system\nReasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n{\"type\":\"function\",\"function\":{\"name\":\"read\",\"description\":\"Read file contents\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"offset\":{\"type\":\"integer\"},\"limit\":{\"type\":\"integer\"}},\"required\":[\"path\"]}}}\n{\"type\":\"function\",\"function\":{\"name\":\"edit\",\"description\":\"Edit existing file\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"oldText\":{\"type\":\"string\"},\"newText\":{\"type\":\"string\"}},\"required\":[\"path\",\"oldText\",\"newText\"]}}}\n{\"type\":\"function\",\"function\":{\"name\":\"write\",\"description\":\"Write file\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"path\",\"content\"]}}}\n{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"description\":\"Execute shell command\",\"parameters\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"}},\"required\":[\"command\"]}}}\n{\"type\":\"function\",\"function\":{\"name\":\"grep\",\"description\":\"Search file contents\",\"parameters\":{\"type\":\"object\",\"properties\":{\"pattern\":{\"type\":\"string\"},\"path\":{\"type\":\"string\"}},\"required\":[\"pattern\"]}}}\n{\"type\":\"function\",\"function\":{\"name\":\"subagent\",\"description\":\"Delegate tasks to scout, analyst, reviewer, or worker subagents\",\"parameters\":{\"type\":\"object\",\"properties\":{\"agent\":{\"type\":\"string\"},\"task\":{\"type\":\"string\"},\"tasks\":{\"type\":\"array\"},\"chain\":{\"type\":\"array\"}}}}}\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n</tool_call>\n\nYou are Pi running on AI-Rig (http://127.0.0.1:8091, 131K context).<|im_end|>\n<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\nThe user greeted me casually. Respond concisely without invoking tools.\n</think>\n\nHello! Ready when you are — what are we building or debugging today?<|im_end|>\n<|im_start|>user\nwhat is the meaning of life, consciousness, and human purpose from philosophical, biological, and existential perspectives?<|im_end|>\n<|im_start|>assistant\n<think>\nOpen-ended philosophical question with tools available in context; no tool call is needed. Provide a crisp, structured synthesis covering biology, existentialism, absurdism, and practical meaning.\n</think>\n\nDepends on the lens you use:\n- **Biology**: self-replication, homeostasis, and passing genetic and cultural information forward.\n- **Existentialism (Sartre, Frankl)**: existence precedes essence — meaning isn't pre-installed; you author it through commitments, craft, and responsibility.\n- **Absurdism (Camus)**: the universe is silent, yet engaging fully in the struggle itself is enough.\n- **Pragmatically**: agency, curiosity, deep relationships, and leaving things slightly better than you found them.<|im_end|>\n<|im_start|>user\nInspect Cargo.toml and dispatch 2 parallel scout subagents to map the router and HIP kernels.<|im_end|>\n<|im_start|>assistant\n<think>\nLet's read Cargo.toml and spawn two parallel scout tasks via the subagent tool.\n</think>\n\n<tool_call>\n<function=read>\n<parameter=path>\nCargo.toml\n</parameter>\n<parameter=offset>\n1\n</parameter>\n<parameter=limit>\n40\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=subagent>\n<parameter=tasks>\n[{\"agent\":\"scout\",\"task\":\"Inspect crates/airig-router/src/server.rs\"},{\"agent\":\"scout\",\"task\":\"Inspect crates/airig-hip/kernels/gfx1201_ops.hip\"}]\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n[workspace]\nresolver = \"2\"\n</tool_response>\n<tool_response>\nParallel: 2/2 succeeded (slots=4)\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\nBoth scouts completed cleanly. Synthesize a concise technical summary.\n</think>\n\nHere is the architecture summary across `airig-router` and `airig-hip`.<|im_end|>",
];

const GLM5_CALIBRATION_CORPUS: &[&str] = &[
    "[gMASK]<sop><|system|>Reasoning Effort: Max<|system|>You are a software systems engineer.<|user|>Explain the design of a lock-free multi-producer ring buffer in C++20 with cache-line padding to prevent false sharing, memory_order_acquire/release semantics, and a short benchmark harness.<|assistant|><think>We need an MPMC bounded ring buffer using std::atomic sequence numbers per slot, alignas(64) head/tail indices, and explicit acquire/release barriers.</think>```cpp\n#include <atomic>\n#include <cstddef>\n#include <vector>\ntemplate <typename T>\nclass MpmcQueue {\n  struct Slot { std::atomic<size_t> seq; T val; };\n  alignas(64) std::atomic<size_t> head_{0};\n  alignas(64) std::atomic<size_t> tail_{0};\n  std::vector<Slot> buf_;\n};\n```",
    "[gMASK]<sop><|system|>Reasoning Effort: High<|user|>Write an async Python FastAPI + SQLAlchemy Core service that batches webhook deliveries with exponential backoff, idempotency keys in PostgreSQL, and Prometheus latency histograms.<|assistant|><think>Model deliveries in a webhook_outbox table using SELECT ... FOR UPDATE SKIP LOCKED inside an async worker loop.</think>```python\nasync def dispatch_batch(pool):\n    async with pool.acquire() as conn:\n        rows = await conn.fetch(\"SELECT id, endpoint, payload FROM webhook_outbox WHERE status = 'pending' FOR UPDATE SKIP LOCKED\")\n        return len(rows)\n```",
    "[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>Derive the closed-form solution for ridge regression `(X^T X + lambda I)^{-1} X^T y`, prove why `X^T X + lambda I` is strictly positive definite for `lambda > 0`, and summarize Householder QR.<|assistant|><think>Evaluate v^T (X^T X + lambda I) v = ||Xv||^2 + lambda ||v||^2 > 0 for nonzero v.</think>For any nonzero vector `v`, `v^T (X^T X + lambda I) v = ||Xv||_2^2 + lambda ||v||_2^2 >= lambda ||v||_2^2 > 0`. Householder QR computes orthogonal Q via reflections to preserve conditioning.",
    "[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>Summarize best practices for optimizing AMD RDNA4 wave32 compute shaders: occupancy vs VGPR pressure, LDS bank conflict avoidance, and coalesced 128-bit vector loads.<|assistant|><think>Cover wave32 reductions, LDS XOR swizzling, and global_load_b128 coalescing.</think>Prefer wave32 subgroup reductions (`__shfl_xor`) over shared-memory barriers, use XOR-swizzled LDS tiles to avoid 32-bank conflicts, and vectorize loads via `float4`/`uint4`.",
    "[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>Write SQL window-function queries to compute 7-day rolling retention cohorts and p95 latency per endpoint, plus an async Rust TCP frame codec.<|assistant|><think>Combine SQL CTEs with Rust Buf decoding.</think>```sql\nWITH cohorts AS (SELECT user_id, date(min(created_at)) AS d FROM events GROUP BY user_id) SELECT d, count(*) FROM cohorts GROUP BY d;\n```\n```rust\npub fn decode_len(buf: &[u8]) -> Option<usize> { if buf.len() < 4 { None } else { Some(u32::from_be_bytes(buf[..4].try_into().unwrap()) as usize) } }\n```",
    "[gMASK]<sop><|system|>Reasoning Effort: Low<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"read\", \"description\": \"Read file contents\", \"parameters\": {\"type\": \"object\", \"properties\": {\"path\": {\"type\": \"string\"}, \"offset\": {\"type\": \"integer\"}, \"limit\": {\"type\": \"integer\"}}, \"required\": [\"path\"]}}}\n{\"type\": \"function\", \"function\": {\"name\": \"bash\", \"description\": \"Execute shell command\", \"parameters\": {\"type\": \"object\", \"properties\": {\"command\": {\"type\": \"string\"}}, \"required\": [\"command\"]}}}\n</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value></tool_call><|user|>Inspect Cargo.toml lines 1-20.<|assistant|><think>Call read on Cargo.toml.</think><tool_call>read<arg_key>path</arg_key><arg_value>Cargo.toml</arg_value><arg_key>offset</arg_key><arg_value>1</arg_value><arg_key>limit</arg_key><arg_value>20</arg_value></tool_call><|observation|><tool_response>[workspace]\nresolver = \"2\"\n</tool_response><|assistant|><think>Got workspace header, respond concisely.</think>The root `Cargo.toml` uses Cargo workspace resolver v2.",
];

const QWEN4_CALIBRATION_CORPUS: &[&str] = &[
    "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nYou are a software systems engineer.<|im_end|>\n<|im_start|>user\nExplain the design of a lock-free multi-producer ring buffer in C++20 with cache-line padding to prevent false sharing, memory_order_acquire/release semantics, and a short benchmark harness.<|im_end|>\n<|im_start|>assistant\n<think>We need an MPMC bounded ring buffer using std::atomic sequence numbers per slot, alignas(64) head/tail indices, and explicit acquire/release barriers.</think>```cpp\n#include <atomic>\n#include <cstddef>\n#include <vector>\ntemplate <typename T>\nclass MpmcQueue {\n  struct Slot { std::atomic<size_t> seq; T val; };\n  alignas(64) std::atomic<size_t> head_{0};\n  alignas(64) std::atomic<size_t> tail_{0};\n  std::vector<Slot> buf_;\n};\n```<|im_end|>\n",
    "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nWrite an async Tokio TCP frame codec in Rust returning `Result<Option<Frame>, io::Error>` and an iterative expression parser with `#[test]` cases.<|im_end|>\n<|im_start|>assistant\n<think>Implement length-prefixed framing plus a byte-scanning lexer.</think>```rust\nuse std::io;\n#[derive(Debug, PartialEq, Eq)]\npub enum Frame { Ping, Data(Vec<u8>) }\npub fn decode_frame(buf: &mut Vec<u8>) -> Result<Option<Frame>, io::Error> {\n    if buf.len() < 4 { return Ok(None); }\n    let len = u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;\n    if buf.len() < 4 + len { return Ok(None); }\n    let payload = buf[4..4 + len].to_vec();\n    buf.drain(..4 + len);\n    Ok(Some(Frame::Data(payload)))\n}\n```<|im_end|>\n",
    "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nDerive the closed-form solution for ridge regression `(X^T X + lambda I)^{-1} X^T y`, prove strict positive definiteness for `lambda > 0`, and summarize AMD RDNA4 wave32 compute shader optimization.<|im_end|>\n<|im_start|>assistant\n<think>Show v^T (X^T X + lambda I) v = ||Xv||_2^2 + lambda ||v||_2^2 > 0 for v != 0, then cover wave32 subgroup reductions and XOR-swizzled LDS tiles.</think>For any nonzero vector `v`, `v^T (X^T X + lambda I) v = ||Xv||_2^2 + lambda ||v||_2^2 >= lambda ||v||_2^2 > 0`, proving strict positive definiteness. On RDNA4 wave32, prefer `__shfl_xor` subgroup reductions, XOR-swizzled LDS tiles (`col ^ (row & 31)`) to avoid 32-bank conflicts, and 128-bit `float4` coalesced loads.<|im_end|>\n",
    "<|im_start|>system\nReasoning effort is set to low.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\":\"function\",\"function\":{\"name\":\"read\",\"description\":\"Read file contents\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"offset\":{\"type\":\"integer\"},\"limit\":{\"type\":\"integer\"}},\"required\":[\"path\"]}}}\n{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"description\":\"Execute shell command\",\"parameters\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"}},\"required\":[\"command\"]}}}\n{\"type\":\"function\",\"function\":{\"name\":\"subagent\",\"description\":\"Delegate tasks to scout, analyst, reviewer, or worker subagents\",\"parameters\":{\"type\":\"object\",\"properties\":{\"agent\":{\"type\":\"string\"},\"task\":{\"type\":\"string\"},\"tasks\":{\"type\":\"array\"}}}}}\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>system\nYou are Pi running on AI-Rig (http://127.0.0.1:8091, 131K context).<|im_end|>\n<|im_start|>user\nInspect Cargo.toml and dispatch 2 parallel scout subagents to map the router and HIP kernels.<|im_end|>\n<|im_start|>assistant\n<think>Read Cargo.toml and fan out two parallel scout subagents.</think><tool_call>\n<function=read>\n<parameter=path>\nCargo.toml\n</parameter>\n<parameter=offset>\n1\n</parameter>\n<parameter=limit>\n40\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=subagent>\n<parameter=tasks>\n[{\"agent\":\"scout\",\"task\":\"Inspect crates/airig-router/src/server.rs\"},{\"agent\":\"scout\",\"task\":\"Inspect crates/airig-hip/kernels/gfx1201_ops.hip\"}]\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\n[workspace]\nresolver = \"2\"\n<|im_end|>\n<|im_start|>tool\nParallel: 2/2 succeeded (slots=4)\n<|im_end|>\n<|im_start|>assistant\n<think>Synthesize a concise technical summary from both tool results.</think>Here is the architecture summary across `airig-router` and `airig-hip`.<|im_end|>\n",
];

const DSV41_CALIBRATION_CORPUS: &[&str] = &[
    "<｜begin▁of▁sentence｜><｜User｜>Implement a generic Rust ring buffer `RingBuf<T, const N: usize>` with `push`, `pop`, `len`, and iterator support without heap allocation.<｜Assistant｜></think>```rust\npub struct RingBuf<T, const N: usize> {\n    buf: [Option<T>; N],\n    head: usize,\n    len: usize,\n}\nimpl<T, const N: usize> RingBuf<T, const N: usize> {\n    pub fn new() -> Self { Self { buf: std::array::from_fn(|_| None), head: 0, len: 0 } }\n    pub fn push(&mut self, val: T) -> Option<T> {\n        if N == 0 { return Some(val); }\n        let tail = (self.head + self.len) % N;\n        if self.len == N {\n            let evicted = self.buf[self.head].replace(val);\n            self.head = (self.head + 1) % N;\n            evicted\n        } else {\n            self.buf[tail] = Some(val);\n            self.len += 1;\n            None\n        }\n    }\n    pub fn pop(&mut self) -> Option<T> {\n        if self.len == 0 { return None; }\n        let val = self.buf[self.head].take();\n        self.head = (self.head + 1) % N;\n        self.len -= 1;\n        val\n    }\n}\n```<｜end▁of▁sentence｜>",
    "<｜begin▁of▁sentence｜><｜User｜>Write an async Tokio length-prefixed TCP frame codec in Rust returning `Result<Option<Frame>, io::Error>` plus retry with exponential backoff.<｜Assistant｜><think>Decode 4-byte big-endian frame lengths from a growing byte buffer and handle partial reads cleanly.</think>```rust\nuse std::io;\n#[derive(Debug, PartialEq, Eq)]\npub enum Frame { Heartbeat, Payload(Vec<u8>) }\npub fn try_decode_frame(buf: &mut Vec<u8>) -> Result<Option<Frame>, io::Error> {\n    if buf.len() < 4 { return Ok(None); }\n    let len = u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;\n    if len > 16 * 1024 * 1024 { return Err(io::Error::new(io::ErrorKind::InvalidData, \"frame too large\")); }\n    if buf.len() < 4 + len { return Ok(None); }\n    if len == 0 { buf.drain(..4); return Ok(Some(Frame::Heartbeat)); }\n    let body = buf[4..4 + len].to_vec();\n    buf.drain(..4 + len);\n    Ok(Some(Frame::Payload(body)))\n}\n```<｜end▁of▁sentence｜>",
    "<｜begin▁of▁sentence｜><｜User｜>Implement a sharded thread-safe Rust symbol interner mapping `&str` to compact `u32` IDs with `RwLock`, `HashMap`, and `Vec<Box<str>>`.<｜Assistant｜></think>```rust\nuse std::collections::HashMap;\nuse std::sync::RwLock;\n#[derive(Default)]\npub struct Interner {\n    inner: RwLock<(HashMap<String, u32>, Vec<Box<str>>)>,\n}\nimpl Interner {\n    pub fn intern(&self, s: &str) -> u32 {\n        if let Some(&id) = self.inner.read().unwrap().0.get(s) { return id; }\n        let mut g = self.inner.write().unwrap();\n        if let Some(&id) = g.0.get(s) { return id; }\n        let id = g.1.len() as u32;\n        g.1.push(s.into());\n        g.0.insert(s.to_owned(), id);\n        id\n    }\n    pub fn resolve(&self, id: u32) -> Option<String> {\n        self.inner.read().unwrap().1.get(id as usize).map(|s| s.to_string())\n    }\n}\n```<｜end▁of▁sentence｜>",
    "<｜begin▁of▁sentence｜><｜User｜>Write a Rust iterative arithmetic lexer and recursive-descent parser using enums, slices, `Result<i64, ParseErr>`, and unit tests.<｜Assistant｜><think>Scan numbers and operators into a token slice, then parse term and factor precedence.</think>```rust\n#[derive(Debug, Clone, Copy, PartialEq, Eq)]\npub enum Tok { Num(i64), Plus, Minus, Star, Slash }\npub fn tokenize(src: &str) -> Result<Vec<Tok>, &'static str> {\n    let mut out = Vec::new();\n    let mut iter = src.bytes().peekable();\n    while let Some(&b) = iter.peek() {\n        match b {\n            b' ' | b'\\t' | b'\\n' => { iter.next(); }\n            b'0'..=b'9' => {\n                let mut v = 0i64;\n                while let Some(&d) = iter.peek().filter(|c| c.is_ascii_digit()) {\n                    v = v.saturating_mul(10).saturating_add((d - b'0') as i64);\n                    iter.next();\n                }\n                out.push(Tok::Num(v));\n            }\n            b'+' => { iter.next(); out.push(Tok::Plus); }\n            b'-' => { iter.next(); out.push(Tok::Minus); }\n            b'*' => { iter.next(); out.push(Tok::Star); }\n            b'/' => { iter.next(); out.push(Tok::Slash); }\n            _ => return Err(\"unexpected token\"),\n        }\n    }\n    Ok(out)\n}\n```<｜end▁of▁sentence｜>",
    "<｜begin▁of▁sentence｜><｜User｜>Explain the design of a lock-free MPMC bounded ring buffer in C++20 with `alignas(64)` slot padding and `memory_order_acquire`/`release`.<｜Assistant｜><think>Each slot stores a monotonic atomic sequence counter matching producer enqueue and consumer dequeue turns.</think>```cpp\n#include <atomic>\n#include <cstddef>\n#include <vector>\ntemplate <typename T>\nclass BoundedMpmc {\n  struct Slot { alignas(64) std::atomic<size_t> seq; T val; };\n  alignas(64) std::atomic<size_t> head_{0};\n  alignas(64) std::atomic<size_t> tail_{0};\n  std::vector<Slot> ring_;\n  size_t mask_;\npublic:\n  explicit BoundedMpmc(size_t cap_pow2) : ring_(cap_pow2), mask_(cap_pow2 - 1) {\n    for (size_t i = 0; i < cap_pow2; ++i) ring_[i].seq.store(i, std::memory_order_relaxed);\n  }\n};\n```<｜end▁of▁sentence｜>",
    "<｜begin▁of▁sentence｜><｜User｜>Write an async Python FastAPI + PostgreSQL webhook dispatcher using `SELECT ... FOR UPDATE SKIP LOCKED`, exponential backoff, and idempotency keys.<｜Assistant｜><think>Query pending outbox rows safely across multiple worker replicas without row lock contention.</think>```python\nimport asyncio, random\nasync def poll_outbox(pool, limit: int = 64):\n    async with pool.acquire() as conn:\n        async with conn.transaction():\n            rows = await conn.fetch(\n                \"\"\"\n                SELECT id, endpoint, payload, attempt, idempotency_key\n                FROM webhook_outbox\n                WHERE status = 'pending' AND next_attempt_at <= now()\n                ORDER BY next_attempt_at\n                LIMIT $1 FOR UPDATE SKIP LOCKED\n                \"\"\",\n                limit,\n            )\n            return [dict(r) for r in rows]\n```<｜end▁of▁sentence｜>",
    "<｜begin▁of▁sentence｜><｜User｜>Write a TypeScript compiler API transformer converting discriminated union switch statements into exhaustive handler maps while preserving strict generic types.<｜Assistant｜></think>```ts\nimport ts from \"typescript\";\nexport type HandlerMap<U extends { kind: string }, R> = {\n  [K in U[\"kind\"]]: (item: Extract<U, { kind: K }>) => R;\n};\nexport function dispatch<U extends { kind: string }, R>(item: U, map: HandlerMap<U, R>): R {\n  return map[item.kind as U[\"kind\"]](item as Extract<U, { kind: U[\"kind\"] }>);\n}\nexport function hasDefaultExport(sf: ts.SourceFile): boolean {\n  return sf.statements.some((st) => ts.canHaveModifiers(st) && !!ts.getModifiers(st)?.some((m) => m.kind === ts.SyntaxKind.DefaultKeyword));\n}\n```<｜end▁of▁sentence｜>",
    "<｜begin▁of▁sentence｜><｜User｜>Implement a Go context-aware bounded worker pool with `errgroup` semantics, ordered result slices, and graceful drain on `SIGTERM`.<｜Assistant｜></think>```go\npackage worker\nimport (\n\t\"context\"\n\t\"sync\"\n)\nfunc MapPar[T any, R any](ctx context.Context, workers int, items []T, fn func(context.Context, T) (R, error)) ([]R, error) {\n\tctx, cancel := context.WithCancel(ctx)\n\tdefer cancel()\n\tout := make([]R, len(items))\n\tch := make(chan int, len(items))\n\tfor i := range items { ch <- i }\n\tclose(ch)\n\tvar wg sync.WaitGroup\n\tvar once sync.Once\n\tvar firstErr error\n\tfor w := 0; w < workers; w++ {\n\t\twg.Add(1)\n\t\tgo func() {\n\t\t\tdefer wg.Done()\n\t\t\tfor idx := range ch {\n\t\t\t\tif ctx.Err() != nil { return }\n\t\t\t\tres, err := fn(ctx, items[idx])\n\t\t\t\tif err != nil { once.Do(func() { firstErr = err; cancel() }); return }\n\t\t\t\tout[idx] = res\n\t\t\t}\n\t\t}()\n\t}\n\twg.Wait()\n\treturn out, firstErr\n}\n```<｜end▁of▁sentence｜>",
    "<｜begin▁of▁sentence｜><｜User｜>Write SQLite window-function queries computing 7-day rolling retention cohorts and p95 latency per HTTP route.<｜Assistant｜></think>```sql\nWITH cohorts AS (\n  SELECT user_id, date(min(created_at)) AS cohort_day FROM events GROUP BY user_id\n),\nranked AS (\n  SELECT route, latency_ms,\n         row_number() OVER (PARTITION BY route ORDER BY latency_ms) AS rn,\n         count(*) OVER (PARTITION BY route) AS cnt\n  FROM request_logs\n)\nSELECT route, max(latency_ms) AS p95_ms\nFROM ranked WHERE rn = CAST((cnt * 95 + 99) / 100 AS INTEGER)\nGROUP BY route;\n```<｜end▁of▁sentence｜>",
    "<｜begin▁of▁sentence｜><｜User｜>Summarize AMD RDNA4 wave32 shader optimization (LDS XOR swizzling, `__shfl_xor`, `uint4` loads) and Linux eBPF XDP verifier bounds checks.<｜Assistant｜><think>Connect GPU LDS bank avoidance with XDP packet pointer bounds verification cleanly.</think>On RDNA4 (`gfx1201`), XOR-swizzle shared-memory tile columns (`col ^ (row & 31)`) to eliminate 32-bank conflicts, use `warp_reduce_sum` via `__shfl_xor`, and coalesce 128-bit `float4`/`uint4` global loads. In Linux XDP eBPF programs, always reload `data`/`data_end` after `bpf_xdp_adjust_head` and compare `(void *)(hdr + 1) <= data_end` on a zero-extended offset before dereferencing.<｜end▁of▁sentence｜>",
    "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 25 (range 1-100, the higher the value, the more thorough the reasoning)\n\n# Tools\nYou may call `read_file` and `run_command` to inspect a Rust repository.<｜User｜>Check `Cargo.toml` dependencies and outline how `airig-gguf` and `airig-models` split responsibility.<｜Assistant｜><think>Call read_file on Cargo.toml first.</think><tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"Cargo.toml\",\"start_line\":1,\"end_line\":60}}</tool_call><｜end▁of▁sentence｜>",
    "<｜begin▁of▁sentence｜><｜User｜>Explain Raft `ReadIndex` linearizable reads vs lease reads under asymmetric network partitions, and how a B+tree write-ahead log recovers committed pages.<｜Assistant｜><think>Contrast heartbeat quorum confirmation against bounded clock drift, then cover redo/undo WAL recovery phases.</think>`ReadIndex` records `commitIndex` from the leader and exchanges a heartbeat round with a majority to prove it has not been deposed before waiting for `lastApplied >= readIndex` and serving reads without clock-skew assumptions. A B+tree WAL replays committed LSN records from the last checkpoint forward (Analysis → Redo → Undo) to restore dirty pages deterministically.<｜end▁of▁sentence｜>",
];
