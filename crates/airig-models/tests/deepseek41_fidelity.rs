use std::path::{Path, PathBuf};
use std::process::Command;

use airig_gguf::{ChatMessage, format_deepseek41_chat_prompt};
use airig_models::{DeepSeekV41Engine, EngineConfig, SamplingParams};

struct TmpDirGuard(PathBuf);

impl Drop for TmpDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn discover_shards_in_dir(dir: &Path) -> Option<Vec<PathBuf>> {
    let rd = std::fs::read_dir(dir).ok()?;
    let mut files: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                && !p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase()
                    .contains("engram")
        })
        .collect();
    files.sort();
    (!files.is_empty()).then_some(files)
}

fn extract_rust_code(reply: &str) -> String {
    let body = if let Some((_, after_think)) = reply.split_once("</think>") {
        after_think.trim()
    } else {
        reply.trim()
    };
    let take_until_closing_fence = |rest: &str| -> String {
        let mut out = String::new();
        for (idx, line) in rest.lines().enumerate() {
            if idx == 0 && line.trim().is_empty() {
                continue;
            }
            if line.trim_start().starts_with("```") {
                break;
            }
            out.push_str(line);
            out.push('\n');
        }
        out.trim().to_owned()
    };
    if let Some((_, rest)) = body.split_once("```rust") {
        return take_until_closing_fence(rest);
    }
    if let Some((_, rest)) = body.split_once("```\n") {
        return take_until_closing_fence(rest);
    }
    body.to_owned()
}

fn compile_and_run_rust(work_dir: &Path, tag: &str, code: &str, test_harness: &str) -> Result<(), String> {
    let src_path = work_dir.join(format!("{tag}.rs"));
    let bin_path = work_dir.join(format!("{tag}_bin"));
    let full_src = format!("{code}\n\n{test_harness}\n");
    std::fs::write(&src_path, full_src).map_err(|e| format!("write src: {e}"))?;
    let comp = Command::new("rustc")
        .arg("--edition=2021")
        .arg("--test")
        .arg("-O")
        .arg(&src_path)
        .arg("-o")
        .arg(&bin_path)
        .output()
        .map_err(|e| format!("spawn rustc: {e}"))?;
    if !comp.status.success() {
        return Err(format!(
            "rustc compile failed:\n{}",
            String::from_utf8_lossy(&comp.stderr)
        ));
    }
    let run = Command::new(&bin_path)
        .output()
        .map_err(|e| format!("run test binary: {e}"))?;
    if !run.status.success() {
        return Err(format!(
            "unit tests failed:\n{}\n{}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        ));
    }
    Ok(())
}

fn compute_tail_nll(logits: &[f32], vocab_size: usize, targets: &[u32]) -> (f64, usize) {
    let k = targets.len();
    let mut sum_nll = 0.0f64;
    let mut top1_hits = 0usize;
    for (i, &tgt) in targets.iter().enumerate() {
        let row = &logits[i * vocab_size..(i + 1) * vocab_size];
        let mut max_v = f32::NEG_INFINITY;
        let mut argmax = 0usize;
        for (idx, &v) in row.iter().enumerate() {
            if v > max_v {
                max_v = v;
                argmax = idx;
            }
        }
        if argmax == tgt as usize {
            top1_hits += 1;
        }
        let mut sum_exp = 0.0f64;
        for &v in row {
            sum_exp += ((v - max_v) as f64).exp();
        }
        let log_z = (max_v as f64) + sum_exp.ln();
        let tgt_logit = row.get(tgt as usize).copied().unwrap_or(max_v - 50.0) as f64;
        sum_nll += log_z - tgt_logit;
    }
    (sum_nll / (k.max(1) as f64), top1_hits)
}

#[test]
#[ignore = "live R9700 GPU + DeepSeek-V4.1 fidelity & throughput scorecard; run with -- --ignored --nocapture"]
fn test_deepseek41_fidelity_and_speed_scorecard() {
    let base_dir = std::env::var("AIRIG_DSV41_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = std::env::var("HOME").unwrap_or_default();
            PathBuf::from(home).join("models/deepseek-v4.1-flash-1214")
        });

    let shards: Vec<PathBuf> = if let Ok(raw) = std::env::var("AIRIG_MODEL_SHARDS")
        && !raw.trim().is_empty()
    {
        raw.split(':')
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .collect()
    } else {
        [
            "AREX-MXFP4_Q8_DENSE",
            "AREX-MXFP4_LOSSLESS",
            "AREX-PATH1_HYBRID",
            "AREX-PATH1_FAST",
            "AREX-IQ2_TIERED",
        ]
        .into_iter()
        .find_map(|sub| discover_shards_in_dir(&base_dir.join(sub)))
        .unwrap_or_default()
    };

    let engram = base_dir.join("engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file");
    let dspark = std::env::var("AIRIG_MTP_PATH")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            [
                "dspark-DeepSeek-V4.1-Flash-1214-IQ2_XXS.gguf",
                "dspark-DeepSeek-V4.1-Flash-1214-IQ2_S.gguf",
                "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf",
            ]
            .into_iter()
            .map(|f| base_dir.join(f))
            .find(|p| p.exists())
        });
    let oracle_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("airig-gguf/tests/fixtures/dsv41_oracle.json");

    if shards.is_empty() || shards.iter().any(|p| !p.exists()) || !engram.exists() || dspark.is_none() {
        eprintln!("skipping DeepSeek-V4.1 fidelity scorecard (model shards, engram, or dspark absent)");
        return;
    }
    let pack_label = shards[0]
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("custom")
        .to_owned();
    let rank_path = shards[0]
        .parent()
        .map(|d| d.join("expert_rank.bin"))
        .filter(|p| p.exists())
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .unwrap()
                .parent()
                .unwrap()
                .join("config/expert_rank_deepseek41.bin")
        });

    let scratch_dir = std::env::temp_dir().join(format!("airig_dsv41_fidelity_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&scratch_dir);
    std::fs::create_dir_all(&scratch_dir).unwrap();
    let _guard = TmpDirGuard(scratch_dir.clone());
    unsafe {
        std::env::set_var("AIRIG_RADIX_KV_DIR", scratch_dir.join("radix"));
    }

    let cfg = EngineConfig {
        model_shards: shards,
        mtp_path: dspark,
        engram_path: Some(engram),
        expert_rank_path: Some(rank_path),
        kv_pages: 2048,
        page_size: 16,
        recr_slots: 1,
        max_chunk_tokens: 512,
        enable_mtp: true,
        spec_k: 4,
        spec_min_p: 0.0,
        ..EngineConfig::default()
    };

    let mut engine = DeepSeekV41Engine::load(cfg).expect("load DeepSeekV41Engine");
    let st = engine.stats();
    println!(
        "\n=== DeepSeek-V4.1 Fidelity & Speed Scorecard [{pack_label}] ===\n  GPU: {} | free={} MiB | dense={} MiB | dspark={} MiB | moe_gpu={}/{} ({} MiB) | kv_state={} MiB",
        st.device_name,
        st.free_vram_mb,
        st.dense_vram_mb,
        st.mtp_vram_mb,
        st.moe_gpu_experts,
        st.moe_total_experts,
        st.moe_vram_mb,
        st.kv_state_vram_mb,
    );
    assert!(st.free_vram_mb >= 512, "VRAM headroom < 512 MiB: {}", st.free_vram_mb);

    // --- Suite 1: ScreenedLmHead vs FullLogits Top-1 parity + Held-out Tail NLL / PPL ---
    let held_out_corpora = [
        (
            "RustSystems",
            "pub fn align_up_pow2(addr: usize, align: usize) -> Option<usize> {\n    if !align.is_power_of_two() {\n        return None;\n    }\n    let mask = align - 1;\n    addr.checked_add(mask).map(|v| v & !mask)\n}\n",
        ),
        (
            "NumberTheory",
            "By Fermat's Little Theorem, since 13 is prime and gcd(7, 13) = 1, we have 7^12 ≡ 1 (mod 13). Dividing 100 by 12 gives 100 = 12 * 8 + 4, so 7^100 ≡ 7^4 = 49^2 ≡ (-3)^2 = 9 (mod 13).",
        ),
        (
            "Rdna4Hip",
            "extern \"C\" __global__ void rmsnorm_f32(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int n, float eps) {\n    float ss = 0.0f;\n    for (int i = threadIdx.x; i < n; i += blockDim.x) { ss += x[i] * x[i]; }\n",
        ),
    ];

    let mut total_nll = 0.0f64;
    let mut total_top1 = 0usize;
    let mut total_eval_toks = 0usize;
    let mut screened_parity = 0usize;
    let greedy_p = SamplingParams {
        max_tokens: 1,
        temperature: 0.0,
        ..SamplingParams::default()
    };

    for (domain, text) in held_out_corpora {
        let ids = engine.tokenizer.encode(text, true);
        assert!(ids.len() > 17);
        let k = 16usize;
        // Predict ids[len-k..len] from prefixes ending at len-k-1 .. len-2:
        // eval_tail_logits(&ids[..len-1], k) returns logits for the last `k` positions of `ids[..len-1]`.
        let logits = engine
            .eval_tail_logits(&ids[..ids.len() - 1], k)
            .expect("eval_tail_logits");
        let targets = &ids[ids.len() - 1 - k + 1..];
        let (nll, hits) = compute_tail_nll(&logits, engine.vocab_size, targets);
        let ppl = nll.exp();
        total_nll += nll * (k as f64);
        total_top1 += hits;
        total_eval_toks += k;

        // Compare ScreenedLmHead vs FullLogits on an identical deterministic Regime-B (`<= 60` tok,
        // zero mid-prefill expert promotion / atomicAdd) prefix so hidden states are bit-identical.
        let det_len = (ids.len() - 1).min(60);
        let det_logit = engine
            .eval_tail_logits(&ids[..det_len], 1)
            .expect("eval_tail_logits det");
        let full_argmax = det_logit[..engine.vocab_size]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(idx, _)| idx as u32)
            .unwrap();
        let (scr_tok, _) = engine
            .prefill_session("scr-check", &ids[..det_len], true, &greedy_p, None)
            .expect("prefill scr-check");
        engine.release_session("scr-check");
        if scr_tok == full_argmax {
            screened_parity += 1;
        }
        println!(
            "  [Held-Out {domain:12}] NLL={nll:.4} | PPL={ppl:6.3} | Top-1={hits:2}/{k} | Screened==Full={}",
            scr_tok == full_argmax
        );
    }
    let agg_nll = total_nll / (total_eval_toks as f64);
    println!(
        "  [Aggregate Held-Out] NLL={agg_nll:.4} | PPL={:.3} | Top-1={total_top1}/{total_eval_toks} | ScreenedHead Top-1 Parity={screened_parity}/3",
        agg_nll.exp()
    );
    assert_eq!(screened_parity, 3, "ScreenedLmHead Top-1 diverged from FullLogits");

    // --- Suite 2: Upstream Oracle Greedy Prefix + spec_k=4 == spec_k=0 Lockstep Parity ---
    if oracle_path.exists() {
        let oracle_val: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&oracle_path).unwrap()).unwrap();
        let gc = &oracle_val["greedy_chat"];
        let user_prompt = gc["user_prompt"].as_str().unwrap();
        let oracle_toks: Vec<u32> = gc["content_tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let prompt = format_deepseek41_chat_prompt(
            &[ChatMessage {
                role: "user".into(),
                content: user_prompt.to_owned(),
            }],
            true,
            false,
            75,
        );
        let p_ids = engine.tokenizer.encode(&prompt, true);
        let p32 = SamplingParams {
            max_tokens: oracle_toks.len(),
            temperature: 0.0,
            ..SamplingParams::default()
        };
        engine.set_default_spec_k(0);
        let (_, gen_k0, st_k0) = engine
            .generate("oracle-k0", &p_ids, true, &p32, None)
            .expect("generate k0");
        engine.release_session("oracle-k0");

        engine.set_default_spec_k(4);
        let (_, gen_k4, st_k4) = engine
            .generate("oracle-k4", &p_ids, true, &p32, None)
            .expect("generate k4");
        engine.release_session("oracle-k4");

        assert_eq!(gen_k4, gen_k0, "DSpark spec_k=4 diverged from greedy spec_k=0");
        let prefix_match = gen_k4
            .iter()
            .zip(oracle_toks.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let tok_overlap = gen_k4
            .iter()
            .zip(oracle_toks.iter())
            .filter(|(a, b)| a == b)
            .count();
        println!(
            "  [Upstream Oracle] prefix={prefix_match}/{} | pos_match={tok_overlap}/{} | spec_k=0: {:.2} tok/s | spec_k=4: {:.2} tok/s (accept={:.1}%, moe_hit={:.1}%)",
            oracle_toks.len(),
            oracle_toks.len(),
            st_k0.decode_tok_s,
            st_k4.decode_tok_s,
            st_k4.draft_accept_rate * 100.0,
            st_k4.moe_hit_rate * 100.0,
        );
    }

    // --- Suite 3: Verifiable Compile-and-Test Rust + Number Theory Benchmark ---
    let rust_tasks: [(&str, &str, &str); 3] = [
        (
            "uleb128_u64",
            "Write only a standalone Rust function `pub fn decode_uleb128_u64(buf: &[u8]) -> Result<(u64, usize), &'static str>` inside a ```rust block (no main, no extra crates). Return `(value, bytes_consumed)`. Reject empty/truncated input AND reject any encoding that overflows `u64` (including a 10th byte `>= 0x02`).",
            r#"
#[cfg(test)]
mod verify_tests {
    use super::*;
    #[test]
    fn check_uleb() {
        assert_eq!(decode_uleb128_u64(&[0x00]).unwrap(), (0, 1));
        assert_eq!(decode_uleb128_u64(&[0xE5, 0x8E, 0x26]).unwrap(), (624485, 3));
        assert_eq!(
            decode_uleb128_u64(&[0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01]).unwrap(),
            (u64::MAX, 10)
        );
        assert!(decode_uleb128_u64(&[]).is_err());
        assert!(decode_uleb128_u64(&[0x80]).is_err());
        assert!(decode_uleb128_u64(&[0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x02]).is_err());
    }
}
"#,
        ),
        (
            "sanitize_path",
            "Write only a standalone Rust function `pub fn sanitize_archive_path(raw: &str) -> Result<String, &'static str>` inside a ```rust block (no main, no extra crates). Normalize `/` components (collapse empty/`.` segments), reject absolute paths (starting with `/` or `\\`), reject Windows drive prefixes (like `C:`), reject backslashes `\\` or NUL bytes, reject `..` traversal, and reject paths whose normalized result is empty.",
            r#"
#[cfg(test)]
mod verify_tests {
    use super::*;
    #[test]
    fn check_sanitize() {
        assert_eq!(sanitize_archive_path("a/./b//c.txt").unwrap(), "a/b/c.txt");
        assert!(sanitize_archive_path("/etc/passwd").is_err());
        assert!(sanitize_archive_path("a/../../b").is_err());
        assert!(sanitize_archive_path("C:foo").is_err());
        assert!(sanitize_archive_path("a\\b").is_err());
        assert!(sanitize_archive_path("").is_err());
        assert!(sanitize_archive_path("./.").is_err());
    }
}
"#,
        ),
        (
            "fenwick_tree",
            "Write only a standalone Rust struct `pub struct Fenwick` inside a ```rust block (no main, no extra crates) with `pub fn new(n: usize) -> Self`, `pub fn add(&mut self, idx: usize, delta: i64)` (0-indexed), and `pub fn prefix_sum(&self, len: usize) -> i64` (sum of `0..len`, so `prefix_sum(0) == 0`).",
            r#"
#[cfg(test)]
mod verify_tests {
    use super::*;
    #[test]
    fn check_fenwick() {
        let mut fw = Fenwick::new(8);
        for i in 0..8 {
            fw.add(i, (i as i64) + 1);
        }
        assert_eq!(fw.prefix_sum(0), 0);
        assert_eq!(fw.prefix_sum(4), 10);
        assert_eq!(fw.prefix_sum(8), 36);
        fw.add(2, -5);
        assert_eq!(fw.prefix_sum(4), 5);
    }
}
"#,
        ),
    ];

    engine.set_default_spec_k(4);
    let code_params = SamplingParams {
        max_tokens: 768,
        temperature: 0.0,
        ..SamplingParams::default()
    };
    let mut passed = 0usize;
    let total_tasks = rust_tasks.len() + 1;

    for (tag, prompt_body, harness) in rust_tasks {
        let chat = format_deepseek41_chat_prompt(
            &[ChatMessage {
                role: "user".into(),
                content: prompt_body.to_owned(),
            }],
            true,
            false,
            75,
        );
        let ids = engine.tokenizer.encode(&chat, true);
        let (reply, _, gs) = engine
            .generate(tag, &ids, true, &code_params, None)
            .expect("generate rust task");
        engine.release_session(tag);
        let code = extract_rust_code(&reply);
        match compile_and_run_rust(&scratch_dir, tag, &code, harness) {
            Ok(()) => {
                passed += 1;
                println!(
                    "  [Task {tag:14}] PASS | {:.2} tok/s | accept={:.1}% | moe_hit={:.1}%",
                    gs.decode_tok_s,
                    gs.draft_accept_rate * 100.0,
                    gs.moe_hit_rate * 100.0
                );
            }
            Err(err) => {
                let first_line = err.lines().take(3).collect::<Vec<_>>().join(" | ");
                println!(
                    "  [Task {tag:14}] FAIL | {:.2} tok/s | accept={:.1}% | moe_hit={:.1}% | {first_line}",
                    gs.decode_tok_s,
                    gs.draft_accept_rate * 100.0,
                    gs.moe_hit_rate * 100.0
                );
            }
        }
    }

    // Task 4: Exact modular arithmetic (7^100 mod 13 == 9)
    let math_chat = format_deepseek41_chat_prompt(
        &[ChatMessage {
            role: "user".into(),
            content: "Compute 7^100 mod 13. End your answer with `ANSWER: <integer>`.".into(),
        }],
        true,
        false,
        75,
    );
    let math_ids = engine.tokenizer.encode(&math_chat, true);
    let (math_reply, _, math_gs) = engine
        .generate("mod_pow_13", &math_ids, true, &code_params, None)
        .expect("generate math task");
    engine.release_session("mod_pow_13");
    let math_ok = math_reply
        .rsplit_once("ANSWER:")
        .and_then(|(_, rhs)| {
            rhs.trim()
                .trim_matches(|c: char| !c.is_ascii_digit())
                .parse::<u64>()
                .ok()
        })
        == Some(9);
    if math_ok {
        passed += 1;
    }
    println!(
        "  [Task {:14}] {} | {:.2} tok/s | accept={:.1}% | moe_hit={:.1}%",
        "7^100_mod_13",
        if math_ok { "PASS" } else { "FAIL" },
        math_gs.decode_tok_s,
        math_gs.draft_accept_rate * 100.0,
        math_gs.moe_hit_rate * 100.0
    );
    println!("=== Verifiable Task Score [{pack_label}]: {passed}/{total_tasks} ===");
    assert_eq!(engine.active_sessions(), 0);
}
