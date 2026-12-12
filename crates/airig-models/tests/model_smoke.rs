use std::time::Instant;

use airig_gguf::ChatMessage;
use airig_grammar::{CompiledGrammar, SchemaDfa};
use airig_models::{BatchPrefillReq, EngineConfig, Qwen4ExpEngine, SamplingParams, SwarmStepItem};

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
        let track_pen = (params.repetition_penalty > 0.0
            && (params.repetition_penalty - 1.0).abs() > 1e-6)
            || params.presence_penalty.abs() > 1e-6
            || params.frequency_penalty.abs() > 1e-6;
        let mut pen_vec: Vec<(u32, u32)> = if track_pen {
            let mut v = params.penalty_tokens.clone();
            if v.is_empty() {
                let tail = &prompt_tokens[prompt_tokens.len().saturating_sub(512)..];
                for &pt in tail {
                    if let Some(e) = v.iter_mut().find(|x| x.0 == pt) {
                        e.1 = e.1.saturating_add(1);
                    } else {
                        v.push((pt, 1));
                    }
                }
            }
            if let Some(e) = v.iter_mut().find(|x| x.0 == next_tok) {
                e.1 = e.1.saturating_add(1);
            } else {
                v.push((next_tok, 1));
            }
            v
        } else {
            Vec::new()
        };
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
                min_p: params.min_p,
                presence_penalty: params.presence_penalty,
                frequency_penalty: params.frequency_penalty,
                repetition_penalty: params.repetition_penalty,
                penalty_tokens: &pen_vec,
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
                if track_pen {
                    if let Some(e) = pen_vec.iter_mut().find(|x| x.0 == tok) {
                        e.1 = e.1.saturating_add(1);
                    } else {
                        pen_vec.push((tok, 1));
                    }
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
        ..SamplingParams::default()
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
        ..SamplingParams::default()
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
                ..SamplingParams::default()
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
                ..SamplingParams::default()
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
        ..SamplingParams::default()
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
                min_p: 0.0,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                repetition_penalty: 1.0,
                penalty_tokens: &[],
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
                min_p: 0.0,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                repetition_penalty: 1.0,
                penalty_tokens: &[],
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
    {
        let sw0 = engine.state_pool.get_session("w0").unwrap();
        let sw1 = engine.state_pool.get_session("w1").unwrap();
        assert_eq!(
            sw0.mtp_seq_len,
            sw0.tokens.len(),
            "w0 mtp_seq_len desynced from tokens.len() on turn end"
        );
        assert_eq!(
            sw1.mtp_seq_len,
            sw1.tokens.len(),
            "w1 mtp_seq_len desynced from tokens.len() on turn end"
        );
    }

    // Turn 2 continuation on `w0` & `w1`: batched `prefill_sessions_batch` with penalties + batched `step_swarm_batch`
    let mut t2_w0 = vec![anchor0];
    t2_w0.extend(engine.tokenizer.encode("\nAnd is it zero-allocation?", false));
    let mut t2_w1 = vec![anchor1];
    t2_w1.extend(engine.tokenizer.encode("\nAnd what is its space complexity?", false));
    let pen_w0 = SamplingParams {
        max_tokens: 12,
        temperature: 0.0,
        presence_penalty: 0.4,
        frequency_penalty: 0.2,
        repetition_penalty: 1.05,
        penalty_tokens: vec![(t2_w0[0], 2)],
        ..SamplingParams::default()
    };
    let pen_w1 = SamplingParams {
        max_tokens: 12,
        temperature: 0.0,
        presence_penalty: 0.5,
        frequency_penalty: 0.1,
        repetition_penalty: 1.05,
        penalty_tokens: vec![(t2_w1[0], 3)],
        ..SamplingParams::default()
    };
    let mut prefill_reqs = [
        BatchPrefillReq {
            session_id: "w0",
            prompt_tokens: &t2_w0,
            reset_session: false,
            params: &pen_w0,
            grammar: None,
        },
        BatchPrefillReq {
            session_id: "w1",
            prompt_tokens: &t2_w1,
            reset_session: false,
            params: &pen_w1,
            grammar: None,
        },
    ];
    let (t2_first, _) = engine
        .prefill_sessions_batch(&mut prefill_reqs)
        .expect("Turn 2 batched prefill with penalties");
    let mut t2_items = [
        SwarmStepItem {
            session_id: "w0".to_owned(),
            anchor_tok: t2_first[0],
            max_new_tokens: 8,
            spec_k: 2,
            temperature: 0.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            presence_penalty: 0.4,
            frequency_penalty: 0.2,
            repetition_penalty: 1.05,
            penalty_tokens: &pen_w0.penalty_tokens,
            grammar: None,
        },
        SwarmStepItem {
            session_id: "w1".to_owned(),
            anchor_tok: t2_first[1],
            max_new_tokens: 8,
            spec_k: 2,
            temperature: 0.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            presence_penalty: 0.5,
            frequency_penalty: 0.1,
            repetition_penalty: 1.05,
            penalty_tokens: &pen_w1.penalty_tokens,
            grammar: None,
        },
    ];
    let t2_outs = engine
        .step_swarm_batch(&mut t2_items)
        .expect("Turn 2 batched step_swarm_batch");
    assert_eq!(t2_outs.len(), 2);
    {
        let sw0 = engine.state_pool.get_session("w0").unwrap();
        let sw1 = engine.state_pool.get_session("w1").unwrap();
        assert_eq!(sw0.mtp_seq_len, sw0.tokens.len());
        assert_eq!(sw1.mtp_seq_len, sw1.tokens.len());
    }
    engine.state_pool.release_session("w0");
    engine.state_pool.release_session("w1");
    engine.state_pool.release_session("leader");

    // 6. Long-context (> 2,200 tokens, past QSA 2,051 dense cutoff) + GPU penalties speculative parity.
    if engine.hp.nextn_predict_layers > 0 || engine.hp.block_count == 40 {
        assert!(
            st.qsa_enabled,
            "Expected QSA sparse attention indexer enabled on Qwen4"
        );
    }
    let qsa_body = "fn rolling_fnv1a(chunks: &[&[u8]], init: u64) -> u64 { let mut h = init ^ 0xcbf29ce484222325; for c in chunks { for &b in *c { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); } } h }\n".repeat(38);
    let qsa_prompt = engine.tokenizer.format_chat_prompt(
        &[
            ChatMessage {
                role: "system".into(),
                content: "You are a concise Rust engineer.".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: format!(
                    "{qsa_body}\nSummarize what `rolling_fnv1a` computes and name its prime multiplier."
                ),
            },
        ],
        true,
    );
    let qsa_ids = engine.tokenizer.encode(&qsa_prompt, true);
    assert!(
        qsa_ids.len() > 2200,
        "Expected >2200 tokens to exercise QSA sparse GQA path (>2051), got {}",
        qsa_ids.len()
    );
    // Prefill the >2.2K prefix once into `qsa-base` (Regime C WMMA MoE uses `atomicAdd`),
    // CoW-fork `qsa-spec0` and `qsa-spec4` from `qsa-base`, and decode the 11-token tail + 32
    // tokens with GPU penalties under `spec_k=0` vs `spec_k=4` to verify exact speculative parity!
    let split_at = qsa_ids.len() - 11;
    let base_sp = SamplingParams {
        max_tokens: 0,
        ..SamplingParams::default()
    };
    engine
        .prefill_session("qsa-base", &qsa_ids[..split_at], true, &base_sp, None)
        .expect("prefill qsa-base");
    engine
        .state_pool
        .fork_session("qsa-base", "qsa-spec0", &engine.stream)
        .expect("fork qsa-base -> qsa-spec0");
    engine
        .state_pool
        .fork_session("qsa-base", "qsa-spec4", &engine.stream)
        .expect("fork qsa-base -> qsa-spec4");
    engine.state_pool.release_session("qsa-base");

    let tail_ids = &qsa_ids[split_at..];
    let mut pen_seed = Vec::new();
    for &pt in &qsa_ids[qsa_ids.len().saturating_sub(512)..] {
        if let Some(e) = pen_seed.iter_mut().find(|x: &&mut (u32, u32)| x.0 == pt) {
            e.1 += 1;
        } else {
            pen_seed.push((pt, 1));
        }
    }
    let qsa_pen_params = SamplingParams {
        max_tokens: 32,
        temperature: 0.0,
        top_k: 20,
        top_p: 0.95,
        presence_penalty: 0.6,
        frequency_penalty: 0.2,
        repetition_penalty: 1.05,
        penalty_tokens: pen_seed,
        ..SamplingParams::default()
    };
    let (qsa_spec0, _, _) =
        generate_with_spec_k(&mut engine, "qsa-spec0", tail_ids, false, &qsa_pen_params, 0);
    let (qsa_text, qsa_spec4, qsa_st) = engine
        .generate("qsa-spec4", tail_ids, false, &qsa_pen_params, None)
        .expect("qsa + penalty spec4 generate");
    println!(
        "QSA + GPU penalty parity ({} prompt toks, qsa_enabled={}): spec_k=4 {:.2} tok/s (accept={:.1}%) -> {:?}",
        qsa_ids.len(),
        st.qsa_enabled,
        qsa_st.decode_tok_s,
        qsa_st.draft_accept_rate * 100.0,
        qsa_text,
    );
    assert_eq!(
        qsa_spec4, qsa_spec0,
        "QSA >2.2K + GPU penalties spec_k=4 greedy output diverged from spec_k=0!"
    );
    engine.state_pool.release_session("qsa-spec0");
    engine.state_pool.release_session("qsa-spec4");
}
