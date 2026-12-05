use std::time::Instant;

use airig_gguf::ChatMessage;
use airig_grammar::{CompiledGrammar, SchemaDfa};
use airig_models::{EngineConfig, Qwen4ExpEngine, SamplingParams, SwarmStepItem};

fn generate_with_spec_k(
    engine: &mut Qwen4ExpEngine,
    session_id: &str,
    prompt_tokens: &[u32],
    reset_session: bool,
    params: &SamplingParams,
    spec_k: usize,
) -> (Vec<u32>, f64, f64) {
    let (mut next_tok, prefill_ms) = engine
        .prefill_session(session_id, prompt_tokens, reset_session, params, None)
        .expect("prefill_session");
    let mut generated = Vec::with_capacity(params.max_tokens);
    let t_decode = Instant::now();
    if params.max_tokens > 0 && next_tok != engine.tokenizer.eos_token_id {
        generated.push(next_tok);
        let mut done = false;
        while !done && generated.len() < params.max_tokens {
            let rem = params.max_tokens - generated.len();
            let mut item = SwarmStepItem {
                session_id: session_id.to_owned(),
                anchor_tok: next_tok,
                max_new_tokens: rem,
                spec_k,
                temperature: params.temperature,
                top_k: params.top_k,
                top_p: params.top_p,
                grammar: None,
            };
            let mut step_out = engine
                .step_swarm_batch(std::slice::from_mut(&mut item))
                .expect("step_swarm_batch");
            let out = step_out.pop().unwrap();
            for tok in out.emitted_tokens {
                if generated.len() >= params.max_tokens {
                    break;
                }
                generated.push(tok);
            }
            next_tok = out.next_anchor_tok;
            done = out.finished || generated.len() >= params.max_tokens;
        }
    }
    let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
    (generated, prefill_ms, decode_ms)
}

#[test]
fn test_live_qwen4exp_generation_and_fork() {
    let t_load = Instant::now();
    let mut engine =
        Qwen4ExpEngine::load(EngineConfig::default()).expect("load Qwen4Exp model onto R9700");
    println!("Loaded in {:.2} s", t_load.elapsed().as_secs_f64());

    let st = engine.stats();
    println!(
        "Engine loaded on {}: total={} MiB, free={} MiB, dense={} MiB, mtp={} MiB (enabled={}), moe_gpu={}/{} layers {}/{} experts ({} MiB), kv_state={} MiB",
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
        st.moe_gpu_layers >= 40,
        "Expected >=40 GPU MoE layers on 32GB R9700, got {}",
        st.moe_gpu_layers
    );
    assert!(
        st.moe_gpu_experts >= 10_000,
        "Expected >=10000 ranked GPU experts, got {}",
        st.moe_gpu_experts
    );
    assert!(st.mtp_enabled, "Expected MTP draft engine to be enabled");
    assert!(
        st.free_vram_mb >= 512,
        "Expected >=512 MiB free VRAM headroom, got {} MiB",
        st.free_vram_mb
    );

    // 1. Greedy coding decode with MTP (spec_k=4) + hot expert cache telemetry.
    let coding_prompt = engine.tokenizer.format_chat_prompt(
        &[
            ChatMessage {
                role: "system".into(),
                content: "You are a concise Rust engineer. Output clean code with zero filler."
                    .into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "Write a complete, idiomatic Rust implementation of `pub fn binary_search(nums: &[i32], target: i32) -> Option<usize>` followed by two concise `#[test]` cases.".into(),
            },
        ],
        true,
    );
    let ids = engine.tokenizer.encode(&coding_prompt, true);
    let params = SamplingParams {
        max_tokens: 256,
        temperature: 0.0,
        top_k: 20,
        top_p: 0.95,
    };

    let (text, gen_ids, gstats) = engine
        .generate("leader", &ids, true, &params, None)
        .expect("greedy generation");
    println!(
        "Greedy MTP output ({} prompt toks, {} gen toks, prefill={:.1} ms, decode={:.1} ms -> {:.2} tok/s, moe_hit={:.1}% [{}/{}], mtp_accept={:.1}% [{}/{}]):\n{}",
        gstats.prompt_tokens,
        gstats.generated_tokens,
        gstats.prefill_ms,
        gstats.decode_ms,
        gstats.decode_tok_s,
        gstats.moe_hit_rate * 100.0,
        gstats.moe_hits,
        gstats.moe_lookups,
        gstats.draft_accept_rate * 100.0,
        gstats.drafts_accepted,
        gstats.drafts_proposed,
        text,
    );
    assert!(!gen_ids.is_empty(), "Generated zero tokens");
    assert!(!text.trim().is_empty(), "Decoded text is empty");
    assert!(
        gstats.moe_hit_rate >= 0.80,
        "Expected MoE hit rate >= 80%, got {:.2}%",
        gstats.moe_hit_rate * 100.0
    );
    assert!(
        gstats.draft_accept_rate >= 0.45,
        "Expected MTP accept rate >= 45%, got {:.2}%",
        gstats.draft_accept_rate * 100.0
    );
    assert!(
        gstats.decode_tok_s > 65.0,
        "Expected MTP solo decode > 65 tok/s, got {:.2} tok/s",
        gstats.decode_tok_s
    );

    // 2. Exact greedy parity check: spec_k=0 vs spec_k=4 on a 64-token prompt.
    let parity_prompt = engine.tokenizer.format_chat_prompt(
        &[
            ChatMessage {
                role: "system".into(),
                content: "You are a concise Rust engineer.".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "Implement a generic `RingBuffer<T, const N: usize>` struct in Rust with `new`, `push`, and `pop` methods.".into(),
            },
        ],
        true,
    );
    let parity_ids = engine.tokenizer.encode(&parity_prompt, true);
    let parity_params = SamplingParams {
        max_tokens: 64,
        temperature: 0.0,
        top_k: 20,
        top_p: 0.95,
    };
    let (spec0_ids, _p0_ms, d0_ms) =
        generate_with_spec_k(&mut engine, "parity-spec0", &parity_ids, true, &parity_params, 0);
    let (_, spec4_ids, p4_stats) = engine
        .generate("parity-spec4", &parity_ids, true, &parity_params, None)
        .expect("spec4 parity generate");
    println!(
        "Greedy parity: spec_k=0 produced {} toks ({:.2} tok/s) vs spec_k=4 produced {} toks ({:.2} tok/s, accept={:.1}%)",
        spec0_ids.len(),
        if d0_ms > 0.0 {
            ((spec0_ids.len().saturating_sub(1)) as f64) / (d0_ms / 1000.0)
        } else {
            0.0
        },
        spec4_ids.len(),
        p4_stats.decode_tok_s,
        p4_stats.draft_accept_rate * 100.0,
    );
    assert_eq!(
        spec4_ids, spec0_ids,
        "MTP spec_k=4 greedy output diverged from spec_k=0 baseline!"
    );
    engine.state_pool.release_session("parity-spec0");
    engine.state_pool.release_session("parity-spec4");

    // 3. Long prefill benchmark (~1,800–2,000 tokens in 1 chunk, assert > 1,400 tok/s with gfx1201 WMMA + ColdMoeGpu).
    let long_body = "fn compute_checksum(data: &[u64], seed: u64) -> u64 { let mut acc = seed; for (idx, &val) in data.iter().enumerate() { acc = acc.wrapping_mul(6364136223846793005).wrapping_add(val ^ (idx as u64)); } acc ^ (acc >> 32) }\n".repeat(20);
    let long_prompt = engine.tokenizer.format_chat_prompt(
        &[
            ChatMessage {
                role: "system".into(),
                content: "Review the Rust code and summarize what it computes in one sentence."
                    .into(),
            },
            ChatMessage {
                role: "user".into(),
                content: long_body,
            },
        ],
        true,
    );
    let long_ids = engine.tokenizer.encode(&long_prompt, true);
    assert!(
        long_ids.len() >= 1500,
        "Expected >=1500 tokens for long prefill test, got {}",
        long_ids.len()
    );
    let (_long_first, long_prefill_ms) = engine
        .prefill_session(
            "long-prefill",
            &long_ids,
            true,
            &SamplingParams {
                max_tokens: 16,
                temperature: 0.0,
                top_k: 20,
                top_p: 0.95,
            },
            None,
        )
        .expect("long prefill");
    let long_prefill_tok_s = (long_ids.len() as f64) / (long_prefill_ms / 1000.0);
    println!(
        "Long prefill: {} toks in {:.1} ms -> {:.1} tok/s",
        long_ids.len(),
        long_prefill_ms,
        long_prefill_tok_s
    );
    assert!(
        long_prefill_tok_s > 1400.0,
        "Expected WMMA long prefill > 1400 tok/s, got {:.1} tok/s",
        long_prefill_tok_s
    );
    engine.state_pool.release_session("long-prefill");

    // 4. CoW Fork from leader session + constrained JSON under SchemaDfa.
    let fork_us = engine
        .state_pool
        .fork_session("leader", "worker-json", &engine.stream)
        .expect("fork leader -> worker-json");
    println!("Live full-session CoW fork latency: {fork_us} us");
    assert!(fork_us < 2000, "Fork exceeded sub-ms budget: {fork_us} us");

    let child_prompt = "\nNow output JSON matching schema.";
    let child_ids = engine.tokenizer.encode(child_prompt, false);
    let dfa = SchemaDfa::from_json_schema(&serde_json::json!({
        "type": "object",
        "properties": {
            "lang": { "type": "string" },
            "ok": { "type": "boolean" }
        },
        "required": ["lang", "ok"]
    }))
    .unwrap();
    let mut grammar = CompiledGrammar::new(dfa);
    let (json_out, _, jstats) = engine
        .generate(
            "worker-json",
            &child_ids,
            false,
            &SamplingParams {
                max_tokens: 24,
                temperature: 0.0,
                top_k: 20,
                top_p: 0.95,
            },
            Some(&mut grammar),
        )
        .expect("constrained fork generation");
    println!(
        "Forked JSON constrained output ({} toks, {:.2} tok/s): {json_out:?}",
        jstats.generated_tokens, jstats.decode_tok_s
    );
    let parsed: serde_json::Value =
        serde_json::from_str(json_out.trim()).expect("valid JSON output under SchemaDfa");
    assert!(parsed.get("lang").and_then(|v| v.as_str()).is_some());
    assert!(parsed.get("ok").and_then(|v| v.as_bool()).is_some());
    engine.state_pool.release_session("worker-json");

    // 5. Batched 2-agent swarm step (CoW fork w0, w1 from leader, distinct prompts, step_swarm_batch).
    engine
        .state_pool
        .fork_session("leader", "w0", &engine.stream)
        .expect("fork leader -> w0");
    engine
        .state_pool
        .fork_session("leader", "w1", &engine.stream)
        .expect("fork leader -> w1");

    let w_params = SamplingParams {
        max_tokens: 32,
        temperature: 0.0,
        top_k: 20,
        top_p: 0.95,
    };
    let c_w0 = format!(
        "\n```\n<|im_end|>\n{}",
        engine.tokenizer.format_chat_prompt(
            &[airig_gguf::ChatMessage {
                role: "user".into(),
                content: "Now add a short doc comment for it.".into(),
            }],
            true,
        )
    );
    let c_w1 = format!(
        "\n```\n<|im_end|>\n{}",
        engine.tokenizer.format_chat_prompt(
            &[airig_gguf::ChatMessage {
                role: "user".into(),
                content: "Now state its time complexity in one sentence.".into(),
            }],
            true,
        )
    );
    let p_w0 = engine.tokenizer.encode(&c_w0, true);
    let p_w1 = engine.tokenizer.encode(&c_w1, true);
    let (mut anchor0, _) = engine
        .prefill_session("w0", &p_w0, false, &w_params, None)
        .expect("prefill w0");
    let (mut anchor1, _) = engine
        .prefill_session("w1", &p_w1, false, &w_params, None)
        .expect("prefill w1");

    let eos = engine.tokenizer.eos_token_id;
    let mut toks0 = if anchor0 != eos { vec![anchor0] } else { vec![] };
    let mut toks1 = if anchor1 != eos { vec![anchor1] } else { vec![] };
    let mut done0 = anchor0 == eos;
    let mut done1 = anchor1 == eos;

    let t_batch = Instant::now();
    for _ in 0..32 {
        let mut batch_items = Vec::new();
        let mut active_idx = Vec::new();
        if !done0 && toks0.len() < 32 {
            batch_items.push(SwarmStepItem {
                session_id: "w0".to_owned(),
                anchor_tok: anchor0,
                max_new_tokens: 32 - toks0.len(),
                spec_k: 3,
                temperature: 0.0,
                top_k: 20,
                top_p: 0.95,
                grammar: None,
            });
            active_idx.push(0usize);
        }
        if !done1 && toks1.len() < 32 {
            batch_items.push(SwarmStepItem {
                session_id: "w1".to_owned(),
                anchor_tok: anchor1,
                max_new_tokens: 32 - toks1.len(),
                spec_k: 3,
                temperature: 0.0,
                top_k: 20,
                top_p: 0.95,
                grammar: None,
            });
            active_idx.push(1usize);
        }
        if batch_items.is_empty() {
            break;
        }
        let outs = engine
            .step_swarm_batch(&mut batch_items)
            .expect("batched step_swarm_batch");
        for (slot_id, out) in active_idx.into_iter().zip(outs.into_iter()) {
            if slot_id == 0 {
                for t in out.emitted_tokens {
                    if toks0.len() < 32 {
                        toks0.push(t);
                    }
                }
                anchor0 = out.next_anchor_tok;
                done0 = out.finished || toks0.len() >= 32;
            } else {
                for t in out.emitted_tokens {
                    if toks1.len() < 32 {
                        toks1.push(t);
                    }
                }
                anchor1 = out.next_anchor_tok;
                done1 = out.finished || toks1.len() >= 32;
            }
        }
    }
    let batch_ms = t_batch.elapsed().as_secs_f64() * 1000.0;
    let total_batch_toks = toks0.len() + toks1.len();
    let agg_tok_s = (total_batch_toks as f64) / (batch_ms / 1000.0).max(1e-6);
    let text0 = engine.tokenizer.decode(&toks0, true);
    let text1 = engine.tokenizer.decode(&toks1, true);
    println!(
        "2-agent batched swarm ({} + {} = {} toks in {:.1} ms -> {:.1} agg tok/s):\n  [w0]: {:?}\n  [w1]: {:?}",
        toks0.len(),
        toks1.len(),
        total_batch_toks,
        batch_ms,
        agg_tok_s,
        text0,
        text1,
    );
    assert!(toks0.len() >= 4 && !text0.trim().is_empty());
    assert!(toks1.len() >= 4 && !text1.trim().is_empty());
    engine.state_pool.release_session("w0");
    engine.state_pool.release_session("w1");
    engine.state_pool.release_session("leader");
}
