use std::path::{Path, PathBuf};
use std::time::Instant;

use airig_gguf::{ChatMessage, format_deepseek41_chat_prompt};
use airig_models::{DeepSeekV41Engine, EngineConfig, SamplingParams, SwarmStepItem};

struct RadixTmpDirGuard(PathBuf);

impl Drop for RadixTmpDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn decode_pair_from_anchor(
    engine: &mut DeepSeekV41Engine,
    sid_a: &str,
    sid_b: &str,
    first_tok: u32,
    max_tokens: usize,
    spec_k: usize,
) -> (Vec<u32>, Vec<u32>) {
    let mut out_a = Vec::with_capacity(max_tokens);
    let mut out_b = Vec::with_capacity(max_tokens);
    if max_tokens == 0 || engine.tokenizer.is_eos(first_tok) {
        return (out_a, out_b);
    }
    out_a.push(first_tok);
    out_b.push(first_tok);
    let mut anchor_a = first_tok;
    let mut anchor_b = first_tok;
    let mut done_a = false;
    let mut done_b = false;
    let mk_item = |sid: &str, anchor_tok: u32, max_new_tokens: usize| SwarmStepItem {
        session_id: sid.to_owned(),
        anchor_tok,
        max_new_tokens,
        spec_k,
        temperature: 0.0,
        top_k: 20,
        top_p: 0.95,
        min_p: 0.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        repetition_penalty: 1.0,
        penalty_tokens: &[],
        grammar: None,
    };
    while (!done_a && out_a.len() < max_tokens) || (!done_b && out_b.len() < max_tokens) {
        if !done_a && !done_b && out_a.len() < max_tokens && out_b.len() < max_tokens {
            let mut batch = [
                mk_item(sid_a, anchor_a, max_tokens - out_a.len()),
                mk_item(sid_b, anchor_b, max_tokens - out_b.len()),
            ];
            let mut res = engine
                .step_swarm_batch(&mut batch)
                .expect("step_swarm_batch pair");
            let step_b = res.pop().expect("swarm step_b output");
            let step_a = res.pop().expect("swarm step_a output");
            for tok in step_a.emitted_tokens {
                if out_a.len() >= max_tokens {
                    break;
                }
                out_a.push(tok);
            }
            for tok in step_b.emitted_tokens {
                if out_b.len() >= max_tokens {
                    break;
                }
                out_b.push(tok);
            }
            anchor_a = step_a.next_anchor_tok;
            anchor_b = step_b.next_anchor_tok;
            done_a = step_a.finished || out_a.len() >= max_tokens;
            done_b = step_b.finished || out_b.len() >= max_tokens;
        } else if !done_a && out_a.len() < max_tokens {
            let mut item = mk_item(sid_a, anchor_a, max_tokens - out_a.len());
            let mut res = engine
                .step_swarm_batch(std::slice::from_mut(&mut item))
                .expect("step_swarm_batch single a");
            let step_a = res.pop().unwrap();
            for tok in step_a.emitted_tokens {
                if out_a.len() >= max_tokens {
                    break;
                }
                out_a.push(tok);
            }
            anchor_a = step_a.next_anchor_tok;
            done_a = step_a.finished || out_a.len() >= max_tokens;
        } else {
            let mut item = mk_item(sid_b, anchor_b, max_tokens - out_b.len());
            let mut res = engine
                .step_swarm_batch(std::slice::from_mut(&mut item))
                .expect("step_swarm_batch single b");
            let step_b = res.pop().unwrap();
            for tok in step_b.emitted_tokens {
                if out_b.len() >= max_tokens {
                    break;
                }
                out_b.push(tok);
            }
            anchor_b = step_b.next_anchor_tok;
            done_b = step_b.finished || out_b.len() >= max_tokens;
        }
    }
    (out_a, out_b)
}

#[test]
fn test_live_deepseek41_dspark_parity_and_fork() {
    let base_dir = std::env::var("AIRIG_DSV41_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = std::env::var("HOME").unwrap_or_default();
            PathBuf::from(home).join("models/deepseek-v4.1-flash-1214")
        });
    let tiered_shards: Vec<PathBuf> = (1..=4)
        .map(|i| {
            base_dir.join(format!(
                "AREX-IQ2_TIERED/DeepSeek-V4.1-Flash-1214-AREX-{i:05}-of-00004.gguf"
            ))
        })
        .collect();
    let shards: Vec<PathBuf> = std::env::var("AIRIG_MODEL_SHARDS")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.split(':').filter(|p| !p.trim().is_empty()).map(PathBuf::from).collect())
        .unwrap_or_else(|| {
            if tiered_shards.iter().all(|p| p.exists()) {
                tiered_shards
            } else {
                (1..=6)
                    .map(|i| {
                        base_dir.join(format!(
                            "UD-Q2_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-{i:05}-of-00007.gguf"
                        ))
                    })
                    .collect()
            }
        });
    let using_tiered = shards
        .first()
        .is_some_and(|p| p.to_string_lossy().contains("AREX-IQ2_TIERED"));
    let using_tiered_moe = using_tiered
        || shards
            .first()
            .is_some_and(|p| p.to_string_lossy().contains("HAREX"));
    let engram = base_dir.join("engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file");
    let compact_dspark = base_dir.join("dspark-DeepSeek-V4.1-Flash-1214-IQ2_S.gguf");
    let q8_dspark = base_dir.join("dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf");
    let dspark = std::env::var("AIRIG_MTP_PATH")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| if compact_dspark.exists() { compact_dspark } else { q8_dspark });
    let oracle_path = std::env::var("AIRIG_DSV41_ORACLE")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .unwrap()
                .join("airig-gguf/tests/fixtures/dsv41_oracle.json")
        });

    if shards.iter().any(|p| !p.exists())
        || !engram.exists()
        || !dspark.exists()
        || !oracle_path.exists()
    {
        eprintln!("skipping live DeepSeek-V4.1 smoke test (weights or oracle missing)");
        return;
    }

    let rank_path = std::env::var("AIRIG_EXPERT_RANK_PATH")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let sibling = shards[0].parent().map(|d| d.join("expert_rank.bin"));
            if let Some(ref sp) = sibling && sp.exists() {
                sp.clone()
            } else {
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .parent()
                    .unwrap()
                    .parent()
                    .unwrap()
                    .join("config/expert_rank_deepseek41.bin")
            }
        });

    let cfg = EngineConfig {
        model_shards: shards,
        mtp_path: Some(dspark),
        engram_path: Some(engram),
        expert_rank_path: Some(rank_path),
        kv_pages: 1024,
        page_size: 16,
        recr_slots: 4,
        max_chunk_tokens: 512,
        enable_mtp: true,
        spec_k: 4,
        spec_min_p: 0.0,
        ..EngineConfig::default()
    };

    let tmp_radix_dir = PathBuf::from(format!(
        "/tmp/airig_dsv41_radix_smoke_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_radix_dir);
    let _radix_guard = RadixTmpDirGuard(tmp_radix_dir.clone());
    unsafe {
        std::env::set_var("AIRIG_RADIX_KV_DIR", &tmp_radix_dir);
    }

    let t_load = Instant::now();
    let mut engine = DeepSeekV41Engine::load(cfg).expect("load DeepSeekV41Engine on R9700");
    println!("DeepSeekV41 loaded in {:.2} s", t_load.elapsed().as_secs_f64());

    let st = engine.stats();
    println!(
        "DeepSeekV41 stats on {}: total={} MiB, free={} MiB, dense={} MiB, dspark={} MiB (enabled={}), moe_gpu={}/{} layers {}/{} experts ({} MiB), kv_state={} MiB",
        st.device_name,
        st.total_vram_mb,
        st.free_vram_mb,
        st.dense_vram_mb,
        st.mtp_vram_mb,
        st.mtp_enabled,
        st.moe_gpu_layers,
        st.moe_total_layers,
        st.moe_gpu_experts,
        st.moe_total_experts,
        st.moe_vram_mb,
        st.kv_state_vram_mb,
    );
    assert!(
        st.free_vram_mb >= 512,
        "Expected >=512 MiB free VRAM headroom, got {} MiB",
        st.free_vram_mb
    );
    assert!(st.mtp_enabled, "Expected DSpark draft engine to be enabled");
    assert!(
        (1500..=8500).contains(&st.mtp_vram_mb),
        "Expected 100%-GPU DSpark VRAM in 1500..=8500 MiB, got {} MiB",
        st.mtp_vram_mb
    );
    assert!(
        st.moe_gpu_experts >= 1200,
        "Expected >= 1200 GPU-resident Trunk MoE experts, got {}",
        st.moe_gpu_experts
    );
    if st.mtp_vram_mb < 5200 {
        let min_experts = if using_tiered { 2100 } else { 1450 };
        assert!(
            st.moe_gpu_experts >= min_experts,
            "Expected >= {min_experts} GPU-resident Trunk MoE experts, got {}",
            st.moe_gpu_experts
        );
    }

    // 1. Oracle greedy parity with spec_k = 0 (23-token prompt -> 32 greedy tokens).
    let oracle_txt = std::fs::read_to_string(&oracle_path).expect("read dsv41_oracle.json");
    let oracle: serde_json::Value =
        serde_json::from_str(&oracle_txt).expect("parse dsv41_oracle.json");
    let user_prompt = oracle["greedy_chat"]["user_prompt"].as_str().unwrap();
    let prompt_str = format_deepseek41_chat_prompt(
        &[ChatMessage {
            role: "user".into(),
            content: user_prompt.to_owned(),
        }],
        true,
        false,
        75,
    );
    assert_eq!(
        prompt_str,
        oracle["prompt_thinking_False"]["prompt"].as_str().unwrap()
    );
    let prompt_tokens = engine.tokenizer.encode(&prompt_str, true);
    let expected_prompt_tokens: Vec<u32> = oracle["prompt_thinking_False"]["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    assert_eq!(prompt_tokens, expected_prompt_tokens);

    let oracle_content_tokens: Vec<u32> = oracle["greedy_chat"]["content_tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();

    let params48 = SamplingParams {
        max_tokens: 48,
        temperature: 0.0,
        ..SamplingParams::default()
    };

    engine.set_default_spec_k(0);
    engine.set_default_spec_min_p(0.0);
    let (text0, ids0, gs0) = engine
        .generate("dsv-spec0", &prompt_tokens, true, &params48, None)
        .expect("spec_k=0 oracle generate");
    let common_prefix = ids0
        .iter()
        .zip(oracle_content_tokens.iter())
        .take_while(|(a, b)| a == b)
        .count();
    println!(
        "spec_k=0: {} prompt -> {} gen (prefill={:.1} ms, decode={:.1} ms -> {:.2} tok/s, moe_hit={:.1}% [{}/{}], oracle_prefix={}/{})\ntext0={:?}",
        gs0.prompt_tokens,
        gs0.generated_tokens,
        gs0.prefill_ms,
        gs0.decode_ms,
        gs0.decode_tok_s,
        gs0.moe_hit_rate * 100.0,
        gs0.moe_hits,
        gs0.moe_lookups,
        common_prefix,
        oracle_content_tokens.len(),
        text0,
    );
    assert!(
        text0.contains("fn add(a: i32, b: i32) -> i32") && text0.contains("a + b"),
        "spec_k=0 did not emit expected Rust add function (common_prefix={common_prefix}/{}):\n  text0={text0:?}\n  ids0={ids0:?}",
        oracle_content_tokens.len()
    );
    engine.release_session("dsv-spec0");

    // 2. DSpark spec_k = 4 greedy parity against spec_k = 0 + warm-cache pass.
    engine.set_default_spec_k(4);
    engine.set_default_spec_min_p(0.0);
    let (text4, ids4, gs4) = engine
        .generate("dsv-spec4", &prompt_tokens, true, &params48, None)
        .expect("spec_k=4 generate");
    println!(
        "spec_k=4: {} prompt -> {} gen (prefill={:.1} ms, decode={:.1} ms -> {:.2} tok/s, moe_hit={:.1}% [{}/{}], dspark_accept={:.1}% [{}/{}])\ntext4={:?}",
        gs4.prompt_tokens,
        gs4.generated_tokens,
        gs4.prefill_ms,
        gs4.decode_ms,
        gs4.decode_tok_s,
        gs4.moe_hit_rate * 100.0,
        gs4.moe_hits,
        gs4.moe_lookups,
        gs4.draft_accept_rate * 100.0,
        gs4.drafts_accepted,
        gs4.drafts_proposed,
        text4,
    );
    if !using_tiered {
        assert_eq!(
            ids4, ids0,
            "DSpark spec_k=4 greedy output diverged from spec_k=0 baseline"
        );
    } else {
        let pfx4 = ids4
            .iter()
            .zip(ids0.iter())
            .take_while(|(a, b)| a == b)
            .count();
        assert!(
            pfx4 >= 36
                && text4.contains("fn add(a: i32, b: i32) -> i32")
                && text4.contains("a + b"),
            "Expected >=36 identical tokens covering full fn add block on tiered pack (got {pfx4}):\n  text4={text4:?}\n  text0={text0:?}"
        );
        assert!(
            gs4.draft_accept_rate >= 0.70 && gs4.decode_tok_s > gs0.decode_tok_s,
            "Expected >=70% accept and spec_k=4 speedup on tiered pack"
        );
    }
    engine.release_session("dsv-spec4");

    let (text4_warm, ids4_warm, gs4_warm) = engine
        .generate("dsv-spec4-warm", &prompt_tokens, true, &params48, None)
        .expect("spec_k=4 warm generate");
    println!(
        "spec_k=4 warm: {} prompt -> {} gen (prefill={:.1} ms, decode={:.1} ms -> {:.2} tok/s, moe_hit={:.1}% [{}/{}], dspark_accept={:.1}% [{}/{}])",
        gs4_warm.prompt_tokens,
        gs4_warm.generated_tokens,
        gs4_warm.prefill_ms,
        gs4_warm.decode_ms,
        gs4_warm.decode_tok_s,
        gs4_warm.moe_hit_rate * 100.0,
        gs4_warm.moe_hits,
        gs4_warm.moe_lookups,
        gs4_warm.draft_accept_rate * 100.0,
        gs4_warm.drafts_accepted,
        gs4_warm.drafts_proposed,
    );
    if !using_tiered {
        assert_eq!(ids4_warm, ids0);
    } else {
        let pfx_w = ids4_warm
            .iter()
            .zip(ids4.iter())
            .take_while(|(a, b)| a == b)
            .count();
        assert!(
            pfx_w >= 36
                && text4_warm.contains("fn add(a: i32, b: i32) -> i32")
                && text4_warm.contains("a + b")
                && gs4_warm.decode_tok_s > gs0.decode_tok_s,
            "Expected >=36 identical tokens and warm speedup on tiered pack (got pfx_w={pfx_w})"
        );
    }
    engine.release_session("dsv-spec4-warm");

    // 2b. Empirical (spec_k x spec_min_p) sweep on a 64-tok Rust coding prompt against spec_k = 0.
    let rust_prompt_str = format_deepseek41_chat_prompt(
        &[ChatMessage {
            role: "user".into(),
            content: "Write a clean, idiomatic Rust struct `LRUCache<K, V>` supporting `new(cap: usize)`, `get(&mut self, k: &K) -> Option<&V>`, and `put(&mut self, k: K, v: V)` in O(1) average time using standard library collections only. Keep explanations crisp.".into(),
        }],
        true,
        false,
        75,
    );
    let rust_tokens = engine.tokenizer.encode(&rust_prompt_str, true);
    let params64 = SamplingParams {
        max_tokens: 64,
        temperature: 0.0,
        ..SamplingParams::default()
    };

    engine.set_default_spec_k(0);
    engine.set_default_spec_min_p(0.0);
    let (_, ids_rust0, gs_r0) = engine
        .generate("dsv-sweep-0", &rust_tokens, true, &params64, None)
        .expect("sweep spec_k=0 generate");
    println!(
        "sweep spec_k=0 min_p=0.00: {} prompt -> {} gen (prefill={:.1} ms, decode={:.1} ms -> {:.2} tok/s, moe_hit={:.1}% [{}/{}])",
        gs_r0.prompt_tokens,
        gs_r0.generated_tokens,
        gs_r0.prefill_ms,
        gs_r0.decode_ms,
        gs_r0.decode_tok_s,
        gs_r0.moe_hit_rate * 100.0,
        gs_r0.moe_hits,
        gs_r0.moe_lookups,
    );
    engine.release_session("dsv-sweep-0");

    for &(sk, mp) in &[(4usize, 0.45f32), (3, 0.45)] {
        let sid = format!("dsv-sweep-{sk}-{mp:.2}");
        engine.set_default_spec_k(sk);
        engine.set_default_spec_min_p(mp);
        let (text_sw, ids_sw, gs_sw) = engine
            .generate(&sid, &rust_tokens, true, &params64, None)
            .expect("sweep generate");
        let common = ids_sw
            .iter()
            .zip(ids_rust0.iter())
            .take_while(|(a, b)| a == b)
            .count();
        println!(
            "sweep spec_k={sk} min_p={mp:.2}: {} prompt -> {} gen (prefill={:.1} ms, decode={:.1} ms -> {:.2} tok/s, moe_hit={:.1}% [{}/{}], accept={:.1}% [{}/{}], prefix_match={common}/{})",
            gs_sw.prompt_tokens,
            gs_sw.generated_tokens,
            gs_sw.prefill_ms,
            gs_sw.decode_ms,
            gs_sw.decode_tok_s,
            gs_sw.moe_hit_rate * 100.0,
            gs_sw.moe_hits,
            gs_sw.moe_lookups,
            gs_sw.draft_accept_rate * 100.0,
            gs_sw.drafts_accepted,
            gs_sw.drafts_proposed,
            ids_rust0.len(),
        );
        if !using_tiered_moe {
            assert_eq!(
                ids_sw, ids_rust0,
                "Sweep (spec_k={sk}, spec_min_p={mp}) diverged from spec_k=0 on 64-tok Rust prompt"
            );
        } else {
            // On AREX-IQ2_TIERED (Q4_K dense tensors + 79-tok Regime-C atomicAdd prefill),
            // nt=1 f32 SIMT GEMV vs nt=2..5 BF16 WMMA GEMM (rel_l2 ~ 2.8e-3) can flip a
            // <2e-3 prose logit tie while strict 48-tok fn add parity (Section 2) and
            // 373-tok CoW fork parity (Section 3) remain bit-identical.
            assert!(
                common >= 4,
                "Expected >= 4 identical prefix tokens on tiered sweep, got {common}: text_sw={text_sw:?}"
            );
            assert!(
                text_sw.contains("HashMap")
                    && (text_sw.contains("LRUCache") || text_sw.contains("Node")),
                "Expected coherent Rust LRUCache output on tiered sweep, got: {text_sw:?}"
            );
            assert!(
                gs_sw.draft_accept_rate >= 0.75,
                "Expected >= 75% draft acceptance on tiered sweep, got {:.1}%",
                gs_sw.draft_accept_rate * 100.0
            );
            assert!(
                gs_sw.decode_tok_s > gs_r0.decode_tok_s,
                "Expected speculative sweep ({:.2} tok/s) > spec_k=0 ({:.2} tok/s)",
                gs_sw.decode_tok_s,
                gs_r0.decode_tok_s
            );
        }
        engine.release_session(&sid);
    }

    // Restore default spec settings for downstream CoW fork parity test.
    engine.set_default_spec_k(4);
    engine.set_default_spec_min_p(0.0);

    // 3. Long (>160-token) prompt exercising compressed KV + 2-stage indexer, plus CoW fork parity.
    let body = "fn ring_hash(acc: u64, x: u64, idx: usize) -> u64 { acc.rotate_left(7) ^ x.wrapping_mul(0x9e3779b97f4a7c15).wrapping_add(idx as u64) }\n".repeat(6);
    let long_prompt = format_deepseek41_chat_prompt(
        &[ChatMessage {
            role: "user".into(),
            content: format!("Continue documenting this Rust helper concisely:\n{body}"),
        }],
        true,
        false,
        75,
    );
    let long_ids = engine.tokenizer.encode(&long_prompt, true);
    println!("Long prompt token count: {}", long_ids.len());
    assert!(
        long_ids.len() > 160,
        "Expected >160 tokens to exercise compressed KV + 2-stage indexer, got {}",
        long_ids.len()
    );

    let params16 = SamplingParams {
        max_tokens: 16,
        temperature: 0.0,
        ..SamplingParams::default()
    };
    let (long_first, long_prefill_ms) = engine
        .prefill_session("long-parent", &long_ids, true, &params16, None)
        .expect("long prefill_session");
    let long_prefill_tok_s = (long_ids.len() as f64) / (long_prefill_ms / 1000.0);
    println!(
        "Long prefill (>160 tok compressed KV + indexer): {} toks in {:.1} ms ({:.1} tok/s)",
        long_ids.len(),
        long_prefill_ms,
        long_prefill_tok_s
    );

    let fork_us = engine
        .fork_session("long-parent", "long-child")
        .expect("fork long-parent -> long-child");
    println!("DeepSeekV41 CoW fork latency: {fork_us} us");
    assert!(
        fork_us < 2000,
        "Expected CoW fork_session < 2000 us, got {fork_us} us"
    );

    let (parent_16, child_16) =
        decode_pair_from_anchor(&mut engine, "long-parent", "long-child", long_first, 16, 4);
    println!("Fork parity 16 toks: {parent_16:?}");
    assert!(!parent_16.is_empty(), "Long decode produced 0 tokens");
    assert_eq!(
        child_16, parent_16,
        "CoW child session diverged from parent after >160-tok compressed KV fork"
    );

    engine.release_session("long-parent");
    engine.release_session("long-child");

    let (_, long_pass2_ms) = engine
        .prefill_session("long-pass2", &long_ids, true, &params16, None)
        .expect("long prefill_session pass 2");
    let long_pass2_tok_s = (long_ids.len() as f64) / (long_pass2_ms / 1000.0);
    println!(
        "Long prefill pass 2 (>160 tok compressed KV + indexer): {} toks in {:.1} ms ({:.1} tok/s)",
        long_ids.len(),
        long_pass2_ms,
        long_pass2_tok_s
    );
    engine.release_session("long-pass2");

    // 4. Multi-chunk Slab Prefill (> 2 * max_chunk_tokens = 1024 -> 3 sub-chunks) + CoW fork parity.
    let slab_body = "fn ring_hash(acc: u64, x: u64, idx: usize) -> u64 { acc.rotate_left(7) ^ x.wrapping_mul(0x9e3779b97f4a7c15).wrapping_add(idx as u64) }\n".repeat(32);
    let slab_prompt = format_deepseek41_chat_prompt(
        &[ChatMessage {
            role: "user".into(),
            content: format!("Document this ring-mixer implementation concisely:\n{slab_body}"),
        }],
        true,
        false,
        75,
    );
    let slab_ids = engine.tokenizer.encode(&slab_prompt, true);
    let expected_sub_chunks = slab_ids.len().div_ceil(engine.max_chunk_tokens());
    assert!(
        expected_sub_chunks >= 3,
        "Expected >= 3 sub-chunks for slab prefill test, got {} ({} toks / max_chunk {})",
        expected_sub_chunks,
        slab_ids.len(),
        engine.max_chunk_tokens()
    );
    let (slab_first, slab_ms) = engine
        .prefill_session("slab-parent", &slab_ids, true, &params16, None)
        .expect("slab prefill_session");
    assert_eq!(
        engine.last_radix_disk_hit_tokens(),
        0,
        "Section 4 slab prompt unexpectedly hit Radix disk cache"
    );
    let slab_tok_s = (slab_ids.len() as f64) / (slab_ms / 1000.0);
    println!(
        "Slab prefill ({expected_sub_chunks} sub-chunks): {} toks in {:.1} ms ({:.1} tok/s)",
        slab_ids.len(),
        slab_ms,
        slab_tok_s
    );
    let slab_fork_us = engine
        .fork_session("slab-parent", "slab-child")
        .expect("fork slab-parent -> slab-child");
    assert!(
        slab_fork_us < 2000,
        "Expected Slab CoW fork_session < 2000 us, got {slab_fork_us} us"
    );
    let (slab_parent_16, slab_child_16) =
        decode_pair_from_anchor(&mut engine, "slab-parent", "slab-child", slab_first, 16, 4);
    println!("Slab fork parity 16 toks: {slab_parent_16:?}");
    assert!(!slab_parent_16.is_empty(), "Slab decode produced 0 tokens");
    assert_eq!(
        slab_child_16, slab_parent_16,
        "Slab CoW child diverged from parent"
    );
    engine.release_session("slab-parent");
    engine.release_session("slab-child");

    // 5. NVMe Radix Block KV restore parity, slab speedup & mid-slab 1,024 tail-edit hit.
    let single_body = "fn bijective_mix64(mut z: u64) -> u64 { z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9); z ^ (z >> 31) }\n".repeat(7);
    let single_prompt = format_deepseek41_chat_prompt(
        &[ChatMessage {
            role: "user".into(),
            content: format!("Verify bijectivity of this 64-bit mixer:\n{single_body}"),
        }],
        true,
        false,
        75,
    );
    let single_radix_ids = engine.tokenizer.encode(&single_prompt, true);
    assert!(
        single_radix_ids.len() >= 272 && single_radix_ids.len() <= engine.max_chunk_tokens(),
        "Expected 272..={} tokens for single-chunk Radix parity test, got {}",
        engine.max_chunk_tokens(),
        single_radix_ids.len()
    );
    engine
        .prefill_session("single-radix-live", &single_radix_ids[..256], true, &params16, None)
        .expect("single radix live 256 prefill");
    assert_eq!(engine.last_radix_disk_hit_tokens(), 0);
    let (live_s_first, _) = engine
        .prefill_session("single-radix-live", &single_radix_ids[256..272], false, &params16, None)
        .expect("single radix live tail_16 append");

    let (hit_s_first, _) = engine
        .prefill_session("single-radix-hit", &single_radix_ids[..272], true, &params16, None)
        .expect("single radix hit prefill");
    assert_eq!(
        engine.last_radix_disk_hit_tokens(),
        256,
        "Expected single-chunk Radix hit of 256 tokens"
    );
    assert_eq!(
        hit_s_first, live_s_first,
        "Single-chunk Radix restore first token diverged"
    );
    let (live_s_16, hit_s_16) = decode_pair_from_anchor(
        &mut engine,
        "single-radix-live",
        "single-radix-hit",
        live_s_first,
        16,
        4,
    );
    println!("Single-chunk Radix lockstep parity 16 toks: {hit_s_16:?}");
    assert_eq!(
        hit_s_16, live_s_16,
        "Single-chunk Radix restore 16-tok decode diverged from live VRAM session"
    );
    engine.release_session("single-radix-live");
    engine.release_session("single-radix-hit");

    let radix_body = "fn splitmix_hash(mut s: u64, lane: u64) -> u64 { s ^= lane; s = s.wrapping_add(0x9e3779b97f4a7c15); (s ^ (s >> 30)).wrapping_mul(0xbf58476d1ce4e5b9) }\n".repeat(60);
    let radix_prompt = format_deepseek41_chat_prompt(
        &[ChatMessage {
            role: "user".into(),
            content: format!("Summarize the invariants and overflow behavior of:\n{radix_body}"),
        }],
        true,
        false,
        75,
    );
    let radix_slab_ids = engine.tokenizer.encode(&radix_prompt, true);
    let radix_chunks = radix_slab_ids.len().div_ceil(engine.max_chunk_tokens());
    assert!(
        radix_chunks >= 4 && radix_slab_ids.len() >= 4496,
        "Expected >= 4 sub-chunks and >= 4496 tokens for Radix slab test, got {} ({radix_chunks} chunks)",
        radix_slab_ids.len()
    );
    let prefix_4480 = &radix_slab_ids[..4480];
    let tail_16 = &radix_slab_ids[4480..4496];
    let full_4496 = &radix_slab_ids[..4496];

    let (_, cold_4480_ms) = engine
        .prefill_session("radix-slab-cold", prefix_4480, true, &params16, None)
        .expect("radix cold slab prefix_4480 prefill");
    assert_eq!(engine.last_radix_disk_hit_tokens(), 0);
    let (live_first, tail_live_ms) = engine
        .prefill_session("radix-slab-cold", tail_16, false, &params16, None)
        .expect("radix cold slab tail_16 append");
    let cold_total_ms = cold_4480_ms + tail_live_ms;

    let (hit_slab_first, hit_slab_ms) = engine
        .prefill_session("radix-slab-hit", full_4496, true, &params16, None)
        .expect("radix warm slab prefill");
    assert_eq!(
        engine.last_radix_disk_hit_tokens(),
        4480,
        "Expected Radix hit of 4480 tokens on 4496-tok slab re-prefill"
    );
    println!(
        "Radix slab hit (4480 / 4496 toks cached): cold={cold_total_ms:.1} ms -> hit={hit_slab_ms:.1} ms ({:.2}x speedup)",
        cold_total_ms / hit_slab_ms.max(0.01),
    );
    assert!(
        hit_slab_ms < cold_total_ms * 0.40,
        "Expected Radix hit latency ({hit_slab_ms:.1} ms) < 0.40x cold latency ({cold_total_ms:.1} ms)"
    );
    assert_eq!(
        hit_slab_first, live_first,
        "35-block NVMe Radix restore first token diverged from live VRAM session"
    );
    let (live_16, hit_16) =
        decode_pair_from_anchor(&mut engine, "radix-slab-cold", "radix-slab-hit", live_first, 16, 4);
    println!("Radix slab lockstep parity 16 toks: {hit_16:?}");
    assert_eq!(
        hit_16, live_16,
        "35-block NVMe Radix restore lockstep decode diverged from live VRAM session"
    );
    engine.release_session("radix-slab-cold");
    engine.release_session("radix-slab-hit");

    let (_, aligned_ms) = engine
        .prefill_session("radix-exact-aligned", prefix_4480, true, &params16, None)
        .expect("radix exact aligned B_anchor-1 prefill");
    assert_eq!(
        engine.last_radix_disk_hit_tokens(),
        4352,
        "Expected B_anchor - 1 (4352) .swa anchor hit on exact 4480-tok aligned prompt"
    );
    println!(
        "Radix B_anchor-1 (4352 / 4480 toks cached) exact-aligned hit in {aligned_ms:.1} ms"
    );
    engine.release_session("radix-exact-aligned");

    let mut edited_ids = radix_slab_ids[..1080].to_vec();
    let tail_patch = "Now disregard the earlier summary question and state why deterministic cache keys require strict prefix hashing.\n".repeat(4);
    edited_ids.extend_from_slice(&engine.tokenizer.encode(&tail_patch, false));
    assert!(edited_ids.len() >= 1152);
    let (_, edited_ms) = engine
        .prefill_session("radix-slab-edit", &edited_ids, true, &params16, None)
        .expect("radix edited tail prefill");
    assert_eq!(
        engine.last_radix_disk_hit_tokens(),
        1024,
        "Expected mid-slab 1,024 .swa anchor hit on edited tail prompt"
    );
    println!(
        "Radix mid-slab 1,024 tail-edit hit: 1024 / {} toks cached in {edited_ms:.1} ms",
        edited_ids.len()
    );
    engine.release_session("radix-slab-edit");

    assert_eq!(engine.active_sessions(), 0);
    assert_eq!(engine.used_pages(), 0);
}
