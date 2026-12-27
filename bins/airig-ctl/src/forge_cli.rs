use airig_forge::{
    Dsv41TapOptions, EvalConfig, ForgeLock, ForgeRecipe, HealConfig, ModelEvalRun, ProfileMode,
    build_eval_lock_summary, build_verified_stripped_re_pairs,
    capture_dsv41_teacher_bundles_with_opts, discover_gguf_shards_in_dir, evaluate_shard_dir,
    execute_carve_recipe, heal_glm5_specialist, import_subspace_as_lora,
    ingest_repository_to_jsonl, merge_lora_into_gguf, render_scorecard_markdown,
    verify_rust_snippet_standalone,
};
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

pub fn run_cli(args: &[String]) -> Result<(), String> {
    match args.first().map(|s| s.as_str()) {
        Some("build") | Some("prune") => run_prune_or_build(&args[1..]),
        Some("merge") => run_merge(&args[1..]),
        Some("import-subspace") => run_import_subspace(&args[1..]),
        Some("ingest") => run_ingest(&args[1..]),
        Some("verify-rust") => run_verify_rust(&args[1..]),
        Some("re-factory") => run_re_factory(&args[1..]),
        Some("learn") => run_learn(&args[1..]),
        Some("heal") => run_heal(&args[1..]),
        Some("eval") => run_eval(&args[1..]),
        Some("dsv41-tap") => run_dsv41_tap(&args[1..]),
        _ => Err(
            "Usage: airig-ctl forge <build|prune|heal|merge|import-subspace|ingest|verify-rust|re-factory|learn|eval|dsv41-tap> [OPTIONS]\n\
             \n\
             Subcommands:\n\
               build <Forgefile.toml> [--mode gpu|cpu] [--out-dir DIR]   Run reproducible Forgefile recipe\n\
               prune --recipe <Forgefile.toml> [--mode gpu|cpu]          Carve giant model into specialist shards\n\
               heal --forged-dir DIR --out ADAPTER.safetensors [--base-dir DIR] Stage-5 teacher-aligned post-prune healer\n\
               merge --in-dir DIR --adapter ADAPTER.safetensors --out-dir DIR   Fuse .safetensors LoRA into standalone GGUF\n\
               import-subspace --in-dir DIR --edit EDIT.{safetensors|npz} --out ADAPTER.safetensors [--scale-mult 1.0]\n\
               ingest --repo DIR --out SEEDS.jsonl                       Extract repo AST, unsafe & git-commit seeds\n\
               verify-rust --src FILE.rs [--test]                        Run deterministic rustc -Dwarnings gate\n\
               re-factory --symbol NAME --src FILE.rs --out RE.jsonl     Build stripped-ASM <-> source RE pairs\n\
               learn --repo DIR --out ADAPTER.safetensors [--offline-synth] End-to-end repo weight-encoding pipeline\n\
               eval --base-dir DIR --forged-dir DIR [--baseline-cache F] Head-to-head KL + 6-pillar parity bench\n\
               dsv41-tap --teacher-dir DIR --out-dir DIR [--n-seqs 64]   Capture chunked DeepSeek-V4.1 teacher taps"
                .into(),
        ),
    }
}

fn run_prune_or_build(args: &[String]) -> Result<(), String> {
    let mut recipe_path: Option<PathBuf> = None;
    let mut mode = ProfileMode::CpuRouter;
    let mut out_override: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--recipe" if i + 1 < args.len() => {
                recipe_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--mode" if i + 1 < args.len() => {
                mode = match args[i + 1].as_str() {
                    "gpu" => ProfileMode::Gpu,
                    "cpu" | "cpu-router" => ProfileMode::CpuRouter,
                    other => return Err(format!("unknown --mode '{other}' (expected gpu or cpu)")),
                };
                i += 2;
            }
            "--out-dir" if i + 1 < args.len() => {
                out_override = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            s if !s.starts_with('-') && recipe_path.is_none() => {
                recipe_path = Some(PathBuf::from(s));
                i += 1;
            }
            other => return Err(format!("unknown forge build/prune argument: {other}")),
        }
    }
    let rpath = recipe_path.ok_or("missing <Forgefile.toml> path")?;
    let t0 = Instant::now();
    let (mut recipe, sha256) = ForgeRecipe::load_toml(&rpath)?;
    if let Some(od) = out_override {
        recipe.hardware_target.out_dir = Some(od);
    }
    println!(
        "forge: executing recipe '{}' (arch={}, mode={:?}, preserve_all_layers={}, preserve_active_topk={})...",
        recipe.name,
        recipe.source.arch,
        mode,
        recipe.carve.preserve_all_layers,
        recipe.carve.preserve_active_topk,
    );
    let lock = execute_carve_recipe(&recipe, &sha256, mode, &[])?;
    println!(
        "forge: completed in {:.2}s | {:.2} GiB -> {:.2} GiB ({:.2}x smaller) | think_pinned={} | ream_folded={} | vocab={} | artifacts={}",
        t0.elapsed().as_secs_f64(),
        lock.source_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        lock.output_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        lock.compression_ratio,
        lock.think_pinned_experts,
        lock.ream_merged_experts,
        lock.vocab_kept_tokens,
        lock.output_artifacts.len(),
    );
    Ok(())
}

fn run_merge(args: &[String]) -> Result<(), String> {
    let mut in_dir: Option<PathBuf> = None;
    let mut adapter: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut stem = "merged-specialist".to_owned();
    let mut max_shard_gb = 45usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--in-dir" if i + 1 < args.len() => {
                in_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--adapter" if i + 1 < args.len() => {
                adapter = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--out-dir" if i + 1 < args.len() => {
                out_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--stem" if i + 1 < args.len() => {
                stem = args[i + 1].clone();
                i += 2;
            }
            "--max-shard-gb" if i + 1 < args.len() => {
                max_shard_gb = args[i + 1].parse().map_err(|_| "invalid --max-shard-gb")?;
                i += 2;
            }
            other => return Err(format!("unknown forge merge flag: {other}")),
        }
    }
    let in_d = in_dir.ok_or("missing --in-dir")?;
    let adp = adapter.ok_or("missing --adapter")?;
    let out_d = out_dir.ok_or("missing --out-dir")?;
    let shards = discover_gguf_shards_in_dir(&in_d)?;
    let t0 = Instant::now();
    let out_paths = merge_lora_into_gguf(&shards, &adp, &out_d, &stem, max_shard_gb, None)?;
    println!(
        "forge merge: fused {} into {} shard(s) in {:.2}s -> {}",
        adp.display(),
        out_paths.len(),
        t0.elapsed().as_secs_f64(),
        out_d.display()
    );
    Ok(())
}

fn run_import_subspace(args: &[String]) -> Result<(), String> {
    let mut in_dir: Option<PathBuf> = None;
    let mut explicit_shards: Vec<PathBuf> = Vec::new();
    let mut edit_path: Option<PathBuf> = None;
    let mut out_lora: Option<PathBuf> = None;
    let mut name: Option<String> = None;
    let mut scale_mult = 1.0f32;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--in-dir" if i + 1 < args.len() => {
                in_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--shard" if i + 1 < args.len() => {
                explicit_shards.push(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--edit" if i + 1 < args.len() => {
                edit_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_lora = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--name" if i + 1 < args.len() => {
                name = Some(args[i + 1].clone());
                i += 2;
            }
            "--scale-mult" if i + 1 < args.len() => {
                scale_mult = args[i + 1]
                    .parse::<f32>()
                    .map_err(|_| "invalid --scale-mult")?;
                i += 2;
            }
            other => return Err(format!("unknown forge import-subspace flag: {other}")),
        }
    }
    let shards = if !explicit_shards.is_empty() {
        explicit_shards
    } else {
        let dir = in_dir.ok_or("missing --in-dir or --shard")?;
        discover_gguf_shards_in_dir(&dir)?
    };
    let ep = edit_path.ok_or("missing --edit <edit.safetensors|edit.npz>")?;
    let out_p = out_lora.ok_or("missing --out <ADAPTER.safetensors>")?;
    let t0 = Instant::now();
    let rep = import_subspace_as_lora(&shards, &ep, &out_p, name.as_deref(), scale_mult)?;
    println!(
        "forge import-subspace: projected {} tensors (rank={}, out_dim={}, format={}) in {:.2}s -> {} ({:.2} MiB BF16 VRAM)",
        rep.tensors_projected,
        rep.rank,
        rep.out_features,
        rep.edit_format,
        t0.elapsed().as_secs_f64(),
        rep.out_path,
        rep.vram_bf16_bytes as f64 / (1024.0 * 1024.0),
    );
    Ok(())
}

fn run_ingest(args: &[String]) -> Result<(), String> {
    let mut repo: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut docs = vec!["AGENTS.md".to_owned(), "DESIGN.md".to_owned()];
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--repo" if i + 1 < args.len() => {
                repo = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--doc" if i + 1 < args.len() => {
                docs.push(args[i + 1].clone());
                i += 2;
            }
            other => return Err(format!("unknown forge ingest flag: {other}")),
        }
    }
    let repo_p = repo.ok_or("missing --repo")?;
    let out_p = out.ok_or("missing --out")?;
    let n = ingest_repository_to_jsonl(&repo_p, &docs, &out_p)?;
    println!("forge ingest: wrote {n} structural & git-history seeds -> {}", out_p.display());
    Ok(())
}

fn run_verify_rust(args: &[String]) -> Result<(), String> {
    let mut src: Option<PathBuf> = None;
    let mut run_tests = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--src" if i + 1 < args.len() => {
                src = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--test" => {
                run_tests = true;
                i += 1;
            }
            other => return Err(format!("unknown verify-rust flag: {other}")),
        }
    }
    let src_p = src.ok_or("missing --src")?;
    let code = fs::read_to_string(&src_p).map_err(|e| format!("read {}: {e}", src_p.display()))?;
    let res = verify_rust_snippet_standalone(&code, run_tests)?;
    println!("{}", serde_json::to_string_pretty(&res).unwrap());
    if !res.passed {
        return Err(format!("rustc verification failed (exit={})", res.exit_code));
    }
    Ok(())
}

fn run_re_factory(args: &[String]) -> Result<(), String> {
    let mut symbol = "target_fn".to_owned();
    let mut src: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--symbol" if i + 1 < args.len() => {
                symbol = args[i + 1].clone();
                i += 2;
            }
            "--src" if i + 1 < args.len() => {
                src = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            other => return Err(format!("unknown re-factory flag: {other}")),
        }
    }
    let src_p = src.ok_or("missing --src")?;
    let out_p = out.ok_or("missing --out")?;
    let code = fs::read_to_string(&src_p).map_err(|e| format!("read {}: {e}", src_p.display()))?;
    let pairs = build_verified_stripped_re_pairs(&symbol, &code, &["1", "2", "3"])?;
    let mut jsonl = String::new();
    for p in &pairs {
        jsonl.push_str(&serde_json::to_string(p).map_err(|e| e.to_string())?);
        jsonl.push('\n');
    }
    if let Some(parent) = out_p.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    fs::write(&out_p, jsonl).map_err(|e| e.to_string())?;
    println!("forge re-factory: wrote {} stripped-binary ground-truth pairs -> {}", pairs.len(), out_p.display());
    Ok(())
}

fn run_learn(args: &[String]) -> Result<(), String> {
    let mut repo: Option<PathBuf> = None;
    let mut out_lora: Option<PathBuf> = None;
    let mut teacher_url = std::env::var("AIRIG_TEACHER_URL")
        .unwrap_or_else(|_| "http://127.0.0.1:8091/v1".into());
    let mut base_hf: Option<String> = None;
    let mut offline_synth = false;
    let mut synth_only = false;
    let mut limit = 0usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--repo" if i + 1 < args.len() => {
                repo = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_lora = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--teacher-url" if i + 1 < args.len() => {
                teacher_url = args[i + 1].clone();
                i += 2;
            }
            "--base-hf" if i + 1 < args.len() => {
                base_hf = Some(args[i + 1].clone());
                i += 2;
            }
            "--offline-synth" => {
                offline_synth = true;
                i += 1;
            }
            "--synth-only" => {
                synth_only = true;
                i += 1;
            }
            "--limit" if i + 1 < args.len() => {
                limit = args[i + 1].parse().map_err(|_| "invalid --limit")?;
                i += 2;
            }
            other => return Err(format!("unknown forge learn flag: {other}")),
        }
    }
    let repo_p = repo.ok_or("missing --repo")?;
    let out_p = out_lora.ok_or("missing --out")?;
    let work_dir = out_p.with_extension("forge_work");
    fs::create_dir_all(&work_dir).map_err(|e| e.to_string())?;
    let seeds_jsonl = work_dir.join("seeds.jsonl");
    let synth_jsonl = work_dir.join("verified_distill.jsonl");

    let n_seeds = ingest_repository_to_jsonl(
        &repo_p,
        &["AGENTS.md".into(), "DESIGN.md".into()],
        &seeds_jsonl,
    )?;
    println!("[1/3] ingested {n_seeds} structural seeds from {}", repo_p.display());

    let mut synth_cmd = Command::new("uv");
    synth_cmd
        .args(["run", "--no-project", "python3", "forge/synth.py"])
        .arg("--seeds")
        .arg(&seeds_jsonl)
        .arg("--out")
        .arg(&synth_jsonl)
        .arg("--teacher-url")
        .arg(&teacher_url);
    if offline_synth {
        synth_cmd.arg("--offline-template");
    }
    if limit > 0 {
        synth_cmd.arg("--limit").arg(limit.to_string());
    }
    let st = synth_cmd.status().map_err(|e| format!("invoke uv synth.py: {e}"))?;
    if !st.success() {
        return Err("forge/synth.py failed".into());
    }
    println!("[2/3] synthesized & rustc-verified Context-Distillation dataset -> {}", synth_jsonl.display());

    if synth_only || base_hf.is_none() {
        println!(
            "[3/3] dataset ready at {} (pass --base-hf <HF_ID> or submit to colab/forge_worker.py to compile {})",
            synth_jsonl.display(),
            out_p.display()
        );
        return Ok(());
    }

    let name = out_p
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("repo");
    let st_tr = Command::new("uv")
        .args(["run", "--project", "forge", "python3", "forge/train.py"])
        .arg("--dataset")
        .arg(&synth_jsonl)
        .arg("--base-hf")
        .arg(base_hf.as_ref().unwrap())
        .arg("--name")
        .arg(name)
        .arg("--out")
        .arg(&out_p)
        .status()
        .map_err(|e| format!("invoke uv train.py: {e}"))?;
    if !st_tr.success() {
        return Err("forge/train.py failed".into());
    }
    Ok(())
}

fn run_heal(args: &[String]) -> Result<(), String> {
    let mut base_dir: Option<PathBuf> = None;
    let mut teacher_cache: Option<PathBuf> = None;
    let mut refresh_teacher = false;
    let mut forged_dir: Option<PathBuf> = None;
    let mut out_lora: Option<PathBuf> = None;
    let mut cfg = HealConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--base-dir" if i + 1 < args.len() => {
                base_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--teacher-cache" if i + 1 < args.len() => {
                teacher_cache = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--refresh-teacher" => {
                refresh_teacher = true;
                i += 1;
            }
            "--forged-dir" if i + 1 < args.len() => {
                forged_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_lora = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--rank-shexp" if i + 1 < args.len() => {
                cfg.rank_shexp = args[i + 1].parse().map_err(|_| "invalid --rank-shexp")?;
                i += 2;
            }
            "--rank-res" if i + 1 < args.len() => {
                cfg.rank_res = args[i + 1].parse().map_err(|_| "invalid --rank-res")?;
                i += 2;
            }
            "--rank-head" if i + 1 < args.len() => {
                cfg.rank_head = args[i + 1].parse().map_err(|_| "invalid --rank-head")?;
                i += 2;
            }
            "--no-res-lora" => {
                cfg.enable_res_lora = false;
                i += 1;
            }
            "--no-head-lora" => {
                cfg.enable_head_lora = false;
                i += 1;
            }
            other => return Err(format!("unknown forge heal argument: {other}")),
        }
    }

    let fdir = forged_dir.ok_or("missing --forged-dir")?;
    let out_p = out_lora.unwrap_or_else(|| fdir.join("healed.safetensors"));
    let tcache = teacher_cache.unwrap_or_else(|| {
        fdir.parent()
            .unwrap_or(&fdir)
            .join("heal_teacher_glm53.bin")
    });

    let rep = heal_glm5_specialist(
        base_dir.as_deref(),
        &tcache,
        refresh_teacher,
        &fdir,
        &out_p,
        &cfg,
    )?;
    println!("\n{}", serde_json::to_string_pretty(&rep).unwrap());
    Ok(())
}

fn run_eval(args: &[String]) -> Result<(), String> {
    let mut base_dir: Option<PathBuf> = None;
    let mut base_label = String::from("Base");
    let mut baseline_cache: Option<PathBuf> = None;
    let mut refresh_baseline = false;
    let mut forged_dirs: Vec<PathBuf> = Vec::new();
    let mut forged_labels: Vec<String> = Vec::new();
    let mut forged_adapters: Vec<Option<PathBuf>> = Vec::new();
    let mut report_out: Option<PathBuf> = None;
    let mut eval_cfg = EvalConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--base-dir" if i + 1 < args.len() => {
                base_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--base-label" if i + 1 < args.len() => {
                base_label = args[i + 1].clone();
                i += 2;
            }
            "--baseline-cache" if i + 1 < args.len() => {
                baseline_cache = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--refresh-baseline" => {
                refresh_baseline = true;
                i += 1;
            }
            "--forged-dir" if i + 1 < args.len() => {
                forged_dirs.push(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--label" if i + 1 < args.len() => {
                forged_labels.push(args[i + 1].clone());
                i += 2;
            }
            "--adapter" if i + 1 < args.len() => {
                let raw = args[i + 1].as_str();
                if raw.is_empty() || raw.eq_ignore_ascii_case("none") {
                    forged_adapters.push(None);
                } else {
                    forged_adapters.push(Some(PathBuf::from(raw)));
                }
                i += 2;
            }
            "--report-out" if i + 1 < args.len() => {
                report_out = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--kl-only" => {
                eval_cfg.kl_only = true;
                i += 1;
            }
            "--thinking-budget" if i + 1 < args.len() => {
                eval_cfg.thinking_budget = args[i + 1]
                    .parse()
                    .map_err(|_| "invalid --thinking-budget")?;
                i += 2;
            }
            "--answer-budget" if i + 1 < args.len() => {
                eval_cfg.answer_budget = args[i + 1]
                    .parse()
                    .map_err(|_| "invalid --answer-budget")?;
                i += 2;
            }
            "--task" if i + 1 < args.len() => {
                eval_cfg.task_filter = Some(args[i + 1].clone());
                i += 2;
            }
            "--mtp-path" if i + 1 < args.len() => {
                eval_cfg.mtp_override = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--no-mtp" => {
                eval_cfg.disable_mtp = true;
                i += 1;
            }
            other => return Err(format!("unknown forge eval argument: {other}")),
        }
    }

    let opt_base_run: Option<ModelEvalRun> = if let Some(ref cp) = baseline_cache
        && cp.exists()
        && !refresh_baseline
    {
        println!("forge eval: loading cached baseline from {}", cp.display());
        let raw = fs::read_to_string(cp).map_err(|e| format!("read baseline cache: {e}"))?;
        Some(serde_json::from_str(&raw).map_err(|e| format!("parse baseline cache: {e}"))?)
    } else if let Some(bd) = base_dir {
        if base_label == "Base"
            && let Some(n) = bd.file_name().and_then(|s| s.to_str())
        {
            base_label = format!("Base ({n})");
        }
        let run = evaluate_shard_dir(&bd, &base_label, None, &eval_cfg)?;
        if let Some(ref cp) = baseline_cache {
            if let Some(parent) = cp.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            let js = serde_json::to_string_pretty(&run).map_err(|e| e.to_string())?;
            fs::write(cp, js).map_err(|e| format!("write baseline cache: {e}"))?;
            println!("forge eval: saved baseline cache -> {}", cp.display());
        }
        Some(run)
    } else {
        if forged_dirs.is_empty() {
            return Err("missing --forged-dir (and no --base-dir / --baseline-cache)".into());
        }
        None
    };

    let mut cand_runs = Vec::with_capacity(forged_dirs.len());
    for (idx, fdir) in forged_dirs.iter().enumerate() {
        let lbl = forged_labels.get(idx).cloned().unwrap_or_else(|| {
            fdir.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("forged")
                .to_owned()
        });
        let adp = if forged_adapters.len() == 1 && forged_dirs.len() == 1 {
            forged_adapters[0].clone()
        } else {
            forged_adapters.get(idx).cloned().flatten()
        };
        let run = evaluate_shard_dir(fdir, &lbl, adp, &eval_cfg)?;
        cand_runs.push(run);
    }

    let base_run: ModelEvalRun = opt_base_run.unwrap_or_else(|| cand_runs[0].clone());
    if !eval_cfg.kl_only && eval_cfg.task_filter.is_none() {
        for (fdir, run) in forged_dirs.iter().zip(cand_runs.iter()) {
            let lock_path = fdir.join("Forgefile.lock");
            if lock_path.exists()
                && let Ok(mut lock) = ForgeLock::load(&lock_path)
            {
                let summary = build_eval_lock_summary(&base_run, run);
                let passed = run.tasks.iter().filter(|t| t.passed).count();
                let failed = run.tasks.len().saturating_sub(passed);
                lock.verification_passed = passed;
                lock.verification_rejected = failed;
                lock.eval_summary = Some(summary);
                let _ = lock.save(&lock_path);
                println!("forge eval: updated lockfile -> {}", lock_path.display());
            }
        }
    }

    let scorecard = render_scorecard_markdown(&base_run, &cand_runs);
    println!("\n{scorecard}");
    if let Some(ref rp) = report_out {
        if let Some(parent) = rp.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        fs::write(rp, &scorecard).map_err(|e| format!("write report {}: {e}", rp.display()))?;
        println!("forge eval: wrote scorecard -> {}", rp.display());
    }
    Ok(())
}

fn run_dsv41_tap(args: &[String]) -> Result<(), String> {
    let mut repo_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut teacher_dir: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut n_seqs = 64usize;
    let mut seq_len = 512usize;
    let mut batch_seqs = 8usize;
    let mut top_k = 64usize;
    let mut tap_opts = Dsv41TapOptions::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--repo" if i + 1 < args.len() => {
                repo_root = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--teacher-dir" if i + 1 < args.len() => {
                teacher_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--out-dir" if i + 1 < args.len() => {
                out_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--n-seqs" if i + 1 < args.len() => {
                n_seqs = args[i + 1].parse().map_err(|_| "invalid --n-seqs")?;
                i += 2;
            }
            "--seq-len" if i + 1 < args.len() => {
                seq_len = args[i + 1].parse().map_err(|_| "invalid --seq-len")?;
                i += 2;
            }
            "--batch-seqs" if i + 1 < args.len() => {
                batch_seqs = args[i + 1].parse().map_err(|_| "invalid --batch-seqs")?;
                i += 2;
            }
            "--top-k" if i + 1 < args.len() => {
                top_k = args[i + 1].parse().map_err(|_| "invalid --top-k")?;
                i += 2;
            }
            "--keep-harex" => {
                tap_opts.keep_harex = true;
                i += 1;
            }
            "--dspark-only" => {
                tap_opts.dspark_only = true;
                i += 1;
            }
            "--on-policy" => {
                tap_opts.on_policy_rollouts = true;
                i += 1;
            }
            "--rollouts-jsonl" if i + 1 < args.len() => {
                tap_opts.rollouts_jsonl = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--mtp-path" if i + 1 < args.len() => {
                tap_opts.mtp_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--val-batches" if i + 1 < args.len() => {
                tap_opts.val_batch_count =
                    args[i + 1].parse().map_err(|_| "invalid --val-batches")?;
                i += 2;
            }
            "--tap-start-layer" if i + 1 < args.len() => {
                tap_opts.tap_start_layer =
                    args[i + 1].parse().map_err(|_| "invalid --tap-start-layer")?;
                i += 2;
            }
            other => return Err(format!("unknown forge dsv41-tap argument: {other}")),
        }
    }

    let tdir = teacher_dir.ok_or("missing --teacher-dir")?;
    let odir = out_dir.ok_or("missing --out-dir")?;
    let mf = capture_dsv41_teacher_bundles_with_opts(
        &repo_root,
        &tdir,
        &odir,
        n_seqs,
        seq_len,
        batch_seqs,
        top_k,
        &tap_opts,
    )?;
    println!(
        "dsv41-tap complete: {} sequences x {} tokens ({:.1}s) | parity {}/{} Top-1 | shards={}",
        mf.n_seqs,
        mf.seq_len,
        mf.capture_wall_seconds,
        mf.parity_top1_matches,
        mf.parity_checked,
        mf.shards.len(),
    );
    Ok(())
}
