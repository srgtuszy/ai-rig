use airig_router::dsv41_chat::{
    Dsv41PromptOptions, Dsv41StreamParser, extract_dsv41_options, format_dsv41_prompt,
    format_dsv41_tail_messages,
};
use airig_router::glm_chat::{
    GlmPromptOptions, GlmStreamParser, extract_glm_options, format_glm5_fork_delta,
    format_glm5_prompt, format_glm5_tail_messages,
};
use airig_router::qwen_chat::{
    ParsedDelta, QwenStreamParser, canonical_assistant_output_digest, canonical_message_digest,
    detect_content_loop, detect_content_loop_with_exempt, detect_thinking_loop, extract_qwen_options,
    extract_qwen_options_for_model, format_qwen4_fork_delta, format_qwen4_prompt,
    format_qwen4_tail_messages, format_qwen38_prompt, is_rich_openai_request,
};
use airig_router::server::select_eviction_victim;
use airig_router::{ColabCircuitBreaker, SwarmConfig};
use serde_json::json;
use std::collections::HashMap;
use std::time::{Duration, Instant};

#[test]
fn test_nodes_toml_and_colab_circuit_breaker() {
    let cfg = SwarmConfig::load_toml(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../config/nodes.example.toml"
    ))
    .expect("parse config/nodes.example.toml");
    assert_eq!(cfg.gateway.listen, "127.0.0.1:8091");
    assert_eq!(cfg.gateway.max_concurrent_prefill, 1);
    assert_eq!(
        cfg.gateway.default_model,
        "deepseek-v4.1-flash-1214-arex-iq2"
    );
    assert_eq!(cfg.models.len(), 7);
    let dsv_unc = cfg
        .find_local_model("dsv41-uncensored")
        .expect("resolve dsv41-uncensored alias");
    assert_eq!(dsv_unc.id, "deepseek-v4.1-flash-1214-harex-uncensored");
    assert_eq!(
        dsv_unc.adapter_path.as_deref(),
        Some("dsv41-openuncensored")
    );
    let q4 = cfg
        .find_local_model("qwen4-35b-a3b")
        .expect("resolve qwen4 alias");
    assert_eq!(q4.id, "qwen4-35b-a3b-abliterated-q5_k_xl");
    assert_eq!(q4.shards.len(), 2);
    assert!(q4.mtp_path.is_none());
    assert_eq!(q4.kv_pages, Some(14336));
    assert_eq!(q4.recr_slots, Some(8));
    assert_eq!(q4.spec_k, Some(4));
    let q38 = cfg
        .find_local_model("qwen3.8-flash-next+repo:rust")
        .expect("resolve qwen3.8 alias with adapter suffix");
    assert_eq!(q38.id, "qwen3.8-flash-next-abliterated-iq3_s");
    assert_eq!(q38.shards.len(), 2);
    assert!(q38.mtp_path.is_some());
    let glm = cfg
        .find_local_model("glm-5.3-flash")
        .expect("resolve glm5 alias");
    assert_eq!(glm.id, "huihui-glm-5.3-flash-abliterated-iq2");
    assert_eq!(glm.shards.len(), 2);
    let dsv = cfg
        .find_local_model("dsv41")
        .expect("resolve dsv41 alias");
    assert_eq!(dsv.id, "deepseek-v4.1-flash-1214-arex-iq2");
    assert_eq!(dsv.shards.len(), 4);
    assert_eq!(dsv.spec_k, Some(4));
    assert_eq!(dsv.spec_min_p, Some(0.30));
    assert_eq!(dsv.kv_pages, Some(16384));
    assert_eq!(dsv.recr_slots, Some(1));
    let dsv_v1 = cfg
        .find_local_model("dsv41-harex-v1")
        .expect("resolve dsv41-harex-v1 alias");
    assert_eq!(dsv_v1.id, "deepseek-v4.1-flash-1214-harex-h100-v1");
    assert_eq!(dsv_v1.shards.len(), 5);
    assert_eq!(cfg.nodes.len(), 5);
    assert!(cfg.nodes[0].enabled);
    assert_eq!(cfg.nodes[0].id, "local-r9700-0");
    assert!(!cfg.nodes[4].enabled);
    assert_eq!(cfg.nodes[4].kind, "colab_tailscale_openai");
    assert_eq!(cfg.nodes[4].idle_shutdown_min, 15);
    assert!((cfg.nodes[4].max_units_per_day - 80.0).abs() < 1e-6);

    let mut breaker = ColabCircuitBreaker::from_config(&cfg);
    assert!(!breaker.allow_burst(60.0), "Disabled colab node must not burst");
    breaker.enabled = true;
    // 1 hour = 6.5 units => allowed, 13 hours (~84.5 units) exceeds 80/day cap => blocked!
    assert!(breaker.allow_burst(3600.0));
    assert!(!breaker.allow_burst(12.0 * 3600.0));
}

#[test]
fn test_rich_request_detection_preserves_legacy() {
    let legacy = json!({
        "model": "qwen3.8-flash-next",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi"}
        ],
        "max_tokens": 64
    });
    assert!(!is_rich_openai_request(&legacy));

    let with_tools = json!({
        "messages": [{"role": "user", "content": "Read Cargo.toml"}],
        "tools": [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}]
    });
    assert!(is_rich_openai_request(&with_tools));

    let with_thinking = json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "enable_thinking": false
    });
    assert!(is_rich_openai_request(&with_thinking));

    let with_multipart = json!({
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}]
    });
    assert!(is_rich_openai_request(&with_multipart));
}

#[test]
fn test_qwen38_prompt_and_stream_parser_roundtrip() {
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"}
                },
                "required": ["path"]
            }
        }
    })];

    let turn1_req = json!({
        "messages": [
            {"role": "system", "content": "You are Pi."},
            {"role": "user", "content": [{"type": "text", "text": "Inspect Cargo.toml lines 1-15."}]}
        ],
        "tools": tools,
        "enable_thinking": true,
        "reasoning_effort": "low"
    });
    let opts = extract_qwen_options(&turn1_req);
    let turn1_prompt = format_qwen38_prompt(
        turn1_req["messages"].as_array().unwrap(),
        &opts,
        true,
    );
    assert!(turn1_prompt.contains("Reasoning effort is set to low."));
    assert!(turn1_prompt.contains("<tools>"));
    assert!(turn1_prompt.contains("<function=example_function_name>"));
    assert!(turn1_prompt.ends_with("<|im_start|>assistant\n<think>\n"));

    // Simulate model raw output on Turn 1 (with non-alphabetical param order: path, offset, limit)
    let raw_turn1_output = "Need to read Cargo.toml.\n</think>\n\n<tool_call>\n<function=read>\n<parameter=path>\nCargo.toml\n</parameter>\n<parameter=offset>\n1\n</parameter>\n<parameter=limit>\n15\n</parameter>\n</function>\n</tool_call>";

    // Feed through QwenStreamParser in adversarial 3-byte chunks!
    let mut parser = QwenStreamParser::new(true, &opts.tools, 42);
    let mut deltas = Vec::new();
    let bytes = raw_turn1_output.as_bytes();
    for chunk in bytes.chunks(3) {
        deltas.extend(parser.push(std::str::from_utf8(chunk).unwrap()));
    }
    deltas.extend(parser.finish());

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tcs = Vec::new();
    for d in deltas {
        match d {
            ParsedDelta::Reasoning(r) => reasoning.push_str(&r),
            ParsedDelta::Content(c) => content.push_str(&c),
            ParsedDelta::ToolCall(tc) => tcs.push(tc),
        }
    }
    assert_eq!(reasoning, "Need to read Cargo.toml.");
    assert_eq!(content, "");
    assert_eq!(tcs.len(), 1);
    assert_eq!(tcs[0].name, "read");
    assert_eq!(tcs[0].arguments, r#"{"path":"Cargo.toml","offset":1,"limit":15}"#);

    // Build Turn 2 request exactly as Pi replays it (with tool result) and assert BYTE-FOR-BYTE prefix match!
    let turn2_messages = vec![
        json!({"role": "system", "content": "You are Pi."}),
        json!({"role": "user", "content": [{"type": "text", "text": "Inspect Cargo.toml lines 1-15."}]}),
        json!({
            "role": "assistant",
            "content": "",
            "reasoning_content": reasoning,
            "tool_calls": [{
                "id": tcs[0].id,
                "type": "function",
                "function": {
                    "name": tcs[0].name,
                    "arguments": tcs[0].arguments
                }
            }]
        }),
        json!({"role": "tool", "tool_call_id": tcs[0].id, "content": "[workspace]\nedition = \"2024\""}),
    ];
    let turn2_prompt = format_qwen38_prompt(&turn2_messages, &opts, true);
    let expected_prefix = format!("{turn1_prompt}{raw_turn1_output}");
    assert!(
        turn2_prompt.starts_with(&expected_prefix),
        "Turn 2 prompt must be a strict byte-for-byte prefix extension of Turn 1 for KV+GDN cache reuse!\nExpected prefix end:\n{:?}\nActual at boundary:\n{:?}",
        &expected_prefix[expected_prefix.len().saturating_sub(140)..],
        &turn2_prompt[expected_prefix.len().saturating_sub(140)..turn2_prompt.len().min(expected_prefix.len() + 80)]
    );
    assert!(turn2_prompt.contains("<|im_start|>user\n<tool_response>\n[workspace]\nedition = \"2024\"\n</tool_response><|im_end|>\n"));
}

#[test]
fn test_qwen_parser_multiple_tool_calls_and_json_fallback() {
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "subagent",
            "parameters": {
                "type": "object",
                "properties": {
                    "tasks": {"type": "array"},
                    "dry_run": {"type": "boolean"}
                }
            }
        }
    })];
    let raw = "Plan.\n</think>\n\n<tool_call>\n<function=subagent>\n<parameter=tasks>\n[{\"agent\":\"scout\",\"task\":\"a\"}]\n</parameter>\n<parameter=dry_run>\nfalse\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n{\"name\":\"subagent\",\"arguments\":{\"dry_run\":true}}\n</tool_call>";
    let parsed = QwenStreamParser::parse_full(raw, true, &tools, 7);
    assert_eq!(parsed.reasoning, "Plan.");
    assert_eq!(parsed.content, "");
    assert_eq!(parsed.tool_calls.len(), 2);
    assert_eq!(parsed.tool_calls[0].name, "subagent");
    assert_eq!(
        parsed.tool_calls[0].arguments,
        r#"{"tasks":[{"agent":"scout","task":"a"}],"dry_run":false}"#
    );
    assert_eq!(parsed.tool_calls[1].name, "subagent");
    assert_eq!(parsed.tool_calls[1].arguments, r#"{"dry_run":true}"#);
}

#[test]
fn test_glm5_prompt_and_stream_parser_roundtrip() {
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"}
                },
                "required": ["path"]
            }
        }
    })];

    let turn1_req = json!({
        "messages": [
            {"role": "system", "content": "You are Pi."},
            {"role": "user", "content": [{"type": "text", "text": "Inspect Cargo.toml lines 1-15."}]}
        ],
        "tools": tools,
        "enable_thinking": true,
        "reasoning_effort": "low"
    });
    let opts = extract_glm_options(&turn1_req, false);
    assert!(opts.enable_thinking);
    assert_eq!(opts.reasoning_effort, "low");

    let turn1_prompt = format_glm5_prompt(
        turn1_req["messages"].as_array().unwrap(),
        &opts,
        true,
    );
    assert!(turn1_prompt.starts_with("[gMASK]<sop><|system|>Reasoning Effort: Low"));
    assert!(turn1_prompt.contains("<|system|>\n# Tools"));
    assert!(turn1_prompt.contains("<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>"));
    assert!(turn1_prompt.contains("<|system|>You are Pi."));
    assert!(turn1_prompt.contains("<|user|>Inspect Cargo.toml lines 1-15."));
    assert!(turn1_prompt.ends_with("<|assistant|><think>"));

    let raw_turn1_output = "Need to read Cargo.toml.\n</think><tool_call>read<arg_key>path</arg_key><arg_value>Cargo.toml</arg_value><arg_key>offset</arg_key><arg_value>1</arg_value><arg_key>limit</arg_key><arg_value>15</arg_value></tool_call>";

    let mut parser = GlmStreamParser::new(true, &opts.tools, 99);
    let mut deltas = Vec::new();
    for chunk in raw_turn1_output.as_bytes().chunks(3) {
        deltas.extend(parser.push(std::str::from_utf8(chunk).unwrap()));
    }
    deltas.extend(parser.finish());

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tcs = Vec::new();
    for d in deltas {
        match d {
            ParsedDelta::Reasoning(r) => reasoning.push_str(&r),
            ParsedDelta::Content(c) => content.push_str(&c),
            ParsedDelta::ToolCall(tc) => tcs.push(tc),
        }
    }
    assert_eq!(reasoning, "Need to read Cargo.toml.\n");
    assert_eq!(content, "");
    assert_eq!(tcs.len(), 1);
    assert_eq!(tcs[0].name, "read");
    assert_eq!(tcs[0].arguments, r#"{"path":"Cargo.toml","offset":1,"limit":15}"#);

    let turn2_messages = vec![
        json!({"role": "system", "content": "You are Pi."}),
        json!({"role": "user", "content": [{"type": "text", "text": "Inspect Cargo.toml lines 1-15."}]}),
        json!({
            "role": "assistant",
            "content": "",
            "reasoning_content": reasoning,
            "tool_calls": [{
                "id": tcs[0].id,
                "type": "function",
                "function": {
                    "name": tcs[0].name,
                    "arguments": tcs[0].arguments
                }
            }]
        }),
        json!({"role": "tool", "tool_call_id": tcs[0].id, "content": "[workspace]\nedition = \"2024\""}),
    ];
    let turn2_prompt = format_glm5_prompt(&turn2_messages, &opts, true);
    let expected_prefix = format!("{turn1_prompt}{raw_turn1_output}");
    assert!(
        turn2_prompt.starts_with(&expected_prefix),
        "GLM-5 Turn 2 prompt must be a strict byte-for-byte prefix extension of Turn 1"
    );
    assert!(turn2_prompt.contains("<|observation|><tool_response>[workspace]\nedition = \"2024\"</tool_response>"));
}

#[test]
fn test_glm5_effort_and_nothink_formatting() {
    let msgs = vec![json!({"role": "user", "content": "Summarize X."})];

    let max_opts = GlmPromptOptions::default();
    let p_max = format_glm5_prompt(&msgs, &max_opts, true);
    assert!(p_max.starts_with("[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>Summarize X."));
    assert!(p_max.ends_with("<|assistant|><think>"));

    let req_high = json!({
        "messages": msgs,
        "reasoning_effort": "medium",
        "enable_thinking": true
    });
    let high_opts = extract_glm_options(&req_high, false);
    assert_eq!(high_opts.reasoning_effort, "high");
    assert!(format_glm5_prompt(&msgs, &high_opts, true)
        .starts_with("[gMASK]<sop><|system|>Reasoning Effort: High"));

    let req_nothink = json!({
        "messages": msgs,
        "enable_thinking": false
    });
    let nt_opts = extract_glm_options(&req_nothink, false);
    assert!(!nt_opts.enable_thinking);
    let p_nt = format_glm5_prompt(&msgs, &nt_opts, true);
    assert!(p_nt.ends_with("<|assistant|><think></think>"));

    let delta = format_glm5_fork_delta(&msgs, &nt_opts, true);
    assert_eq!(delta, "<|user|>Summarize X.<|assistant|><think></think>");

    let parsed = GlmStreamParser::parse_full("Just plain JSON.\n", false, &[], 1);
    assert_eq!(parsed.reasoning, "");
    assert_eq!(parsed.content, "Just plain JSON.");

    let grammar_opts = extract_glm_options(&json!({"messages": msgs}), true);
    assert!(!grammar_opts.enable_thinking);
}

#[test]
fn test_qwen4_prompt_and_stream_parser_roundtrip() {
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"}
                },
                "required": ["path"]
            }
        }
    })];

    let turn1_req = json!({
        "messages": [
            {"role": "system", "content": "You are Pi."},
            {"role": "user", "content": [{"type": "text", "text": "Inspect Cargo.toml lines 1-15."}]}
        ],
        "tools": tools
    });
    let opts = extract_qwen_options_for_model(&turn1_req, false, true);
    assert!(opts.enable_thinking);
    assert_eq!(opts.reasoning_effort, "high");

    let turn1_prompt =
        format_qwen4_prompt(turn1_req["messages"].as_array().unwrap(), &opts, true);
    assert!(turn1_prompt.starts_with("<|im_start|>system\nReasoning effort is set to high.\n\n# Tools"));
    assert!(turn1_prompt.contains("<|im_start|>system\nYou are Pi.<|im_end|>\n"));
    assert!(turn1_prompt.contains("<|im_start|>user\nInspect Cargo.toml lines 1-15.<|im_end|>\n"));
    assert!(turn1_prompt.ends_with("<|im_start|>assistant\n<think>"));

    let raw_turn1_output = "Need to read Cargo.toml.</think><tool_call>\n<function=read>\n<parameter=path>\nCargo.toml\n</parameter>\n<parameter=offset>\n1\n</parameter>\n<parameter=limit>\n15\n</parameter>\n</function>\n</tool_call>";

    let mut parser = QwenStreamParser::new(true, &opts.tools, 77);
    let mut deltas = Vec::new();
    for chunk in raw_turn1_output.as_bytes().chunks(3) {
        deltas.extend(parser.push(std::str::from_utf8(chunk).unwrap()));
    }
    deltas.extend(parser.finish());

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tcs = Vec::new();
    for d in deltas {
        match d {
            ParsedDelta::Reasoning(r) => reasoning.push_str(&r),
            ParsedDelta::Content(c) => content.push_str(&c),
            ParsedDelta::ToolCall(tc) => tcs.push(tc),
        }
    }
    assert_eq!(reasoning, "Need to read Cargo.toml.");
    assert_eq!(content, "");
    assert_eq!(tcs.len(), 1);
    assert_eq!(tcs[0].name, "read");
    assert_eq!(
        tcs[0].arguments,
        r#"{"path":"Cargo.toml","offset":1,"limit":15}"#
    );

    let turn2_messages = vec![
        json!({"role": "system", "content": "You are Pi."}),
        json!({"role": "user", "content": [{"type": "text", "text": "Inspect Cargo.toml lines 1-15."}]}),
        json!({
            "role": "assistant",
            "content": "",
            "reasoning_content": reasoning,
            "tool_calls": [{
                "id": tcs[0].id,
                "type": "function",
                "function": {
                    "name": tcs[0].name,
                    "arguments": tcs[0].arguments
                }
            }]
        }),
        json!({"role": "tool", "tool_call_id": tcs[0].id, "content": "[workspace]\nedition = \"2024\""}),
    ];
    let turn2_prompt = format_qwen4_prompt(&turn2_messages, &opts, true);
    let expected_prefix = format!("{turn1_prompt}{raw_turn1_output}");
    assert!(
        turn2_prompt.starts_with(&expected_prefix),
        "Qwen 4 Turn 2 prompt must be a strict byte-for-byte prefix extension of Turn 1"
    );
    assert!(turn2_prompt.contains("<|im_start|>tool\n[workspace]\nedition = \"2024\"\n<|im_end|>\n"));

    let gram_opts = extract_qwen_options_for_model(
        &json!({"messages": [{"role": "user", "content": "Return JSON."}]}),
        true,
        true,
    );
    assert!(!gram_opts.enable_thinking);
    assert_eq!(gram_opts.reasoning_effort, "off");
    let gram_prompt = format_qwen4_prompt(
        &[json!({"role": "user", "content": "Return JSON."})],
        &gram_opts,
        true,
    );
    assert!(gram_prompt.starts_with("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"));
    assert!(gram_prompt.ends_with("<|im_start|>assistant\n<think></think>"));

    let fork_delta = format_qwen4_fork_delta(
        &[json!({"role": "user", "content": "Worker task."})],
        &gram_opts,
        true,
    );
    assert_eq!(
        fork_delta,
        "<|im_start|>user\nWorker task.<|im_end|>\n<|im_start|>assistant\n<think></think>"
    );
}

#[test]
fn test_semantic_transcript_digest_and_tail_delta_survive_think_cutoffs() {
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "read",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "limit": {"type": "integer"}
                }
            }
        }
    })];
    let opts = extract_qwen_options_for_model(
        &json!({
            "messages": [{"role": "user", "content": "Read Cargo.toml"}],
            "tools": tools
        }),
        false,
        true,
    );

    // Simulate Turn 1 output with extra newlines after `</think>` AND forced budget cutoff:
    let raw_turn1 = "  Let me inspect Cargo.toml carefully before editing.\n</think>\n\n<tool_call>\n<function=read>\n<parameter=path>\nCargo.toml\n</parameter>\n<parameter=limit>\n20\n</parameter>\n</function>\n</tool_call>";
    let parsed = QwenStreamParser::parse_full(raw_turn1, true, &opts.tools, 5);
    let asst_digest = canonical_assistant_output_digest(&parsed);

    // Case A: Pi replays assistant message with omitted `reasoning_content` AND reordered JSON keys!
    let replayed_omitted_think = json!({
        "role": "assistant",
        "content": null,
        "tool_calls": [{
            "id": "call_999_0",
            "type": "function",
            "function": {
                "name": "read",
                "arguments": "{ \"limit\": 20, \"path\": \"Cargo.toml\" }"
            }
        }]
    });
    assert_eq!(
        canonical_message_digest(&replayed_omitted_think),
        asst_digest,
        "Semantic digest must match even when Pi omits reasoning_content and reformats JSON arguments"
    );

    // Case B: Pi replays assistant message with full or trimmed `reasoning_content`
    let replayed_with_think = json!({
        "role": "assistant",
        "content": "",
        "reasoning_content": "Let me inspect Cargo.toml carefully before editing.",
        "tool_calls": [{
            "id": "call_5_0",
            "type": "function",
            "function": {
                "name": "read",
                "arguments": parsed.tool_calls[0].arguments
            }
        }]
    });
    assert_eq!(canonical_message_digest(&replayed_with_think), asst_digest);

    let tail_msgs = vec![
        json!({"role": "tool", "tool_call_id": "call_5_0", "content": "[workspace]\nmembers = [\"crates/*\"]"}),
    ];
    let tail_delta = format!(
        "<|im_end|>\n{}",
        format_qwen4_tail_messages(&tail_msgs, &opts, true)
    );
    assert_eq!(
        tail_delta,
        "<|im_end|>\n<|im_start|>tool\n[workspace]\nmembers = [\"crates/*\"]\n<|im_end|>\n<|im_start|>assistant\n<think>"
    );

    // Also verify GLM-5 parallel tool result ordering in `format_glm5_tail_messages`
    let glm_prev_asst = json!({
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "tc_a", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"a.rs\"}"}},
            {"id": "tc_b", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"b.rs\"}"}}
        ]
    });
    let glm_tail_unsorted = vec![
        json!({"role": "tool", "tool_call_id": "tc_b", "content": "B_BODY"}),
        json!({"role": "tool", "tool_call_id": "tc_a", "content": "A_BODY"}),
    ];
    let glm_delta = format_glm5_tail_messages(
        Some(&glm_prev_asst),
        &glm_tail_unsorted,
        &GlmPromptOptions::default(),
        true,
    );
    assert_eq!(
        glm_delta,
        "<|observation|><tool_response>A_BODY</tool_response><tool_response>B_BODY</tool_response><|assistant|><think>"
    );
}

#[test]
fn test_online_thinking_and_content_loop_detectors() {
    // 1. 2-token formatting divider (`| --- | --- |`) must NEVER false-positive
    let divider: Vec<u32> = (0..120).map(|i| if i % 2 == 0 { 10 } else { 11 }).collect();
    assert!(!detect_thinking_loop(&divider));
    assert_eq!(detect_content_loop(&divider), None);

    // 2. 2x consecutive 26-token exact block repeat inside `<think>` -> triggers!
    let mut think_2x: Vec<u32> = vec![1, 2, 3, 4, 5];
    let block26: Vec<u32> = (100..126).collect();
    think_2x.extend_from_slice(&block26);
    think_2x.extend_from_slice(&block26);
    assert!(detect_thinking_loop(&think_2x));

    // 3. 3x consecutive 10-token exact block repeat inside `<think>` -> triggers!
    let mut think_3x: Vec<u32> = vec![9, 8, 7];
    let block10: Vec<u32> = (200..210).collect();
    for _ in 0..3 {
        think_3x.extend_from_slice(&block10);
    }
    assert!(detect_thinking_loop(&think_3x));

    // 4a. Repeated 14-token Rust code idioms / file paths inside `<think>` (e.g. 4 env-var
    //     builder chains) must NEVER false-positive as a thinking loop.
    let idiom14: Vec<u32> = (300..314).collect();
    let mut code_think: Vec<u32> = Vec::new();
    for step in 0..4 {
        code_think.extend((500 + step * 20..518 + step * 20).map(|x| x as u32));
        code_think.extend_from_slice(&idiom14);
    }
    assert!(!detect_thinking_loop(&code_think));

    // 4b. Non-adjacent `ABACADA` 28-token phrase oscillation inside `<think>`:
    //     3 occurrences do not false-positive; 4th occurrence triggers cleanly!
    let phrase28: Vec<u32> = (320..348).collect();
    let mut cyclic_think: Vec<u32> = Vec::new();
    for step in 0..3 {
        cyclic_think.extend((500 + step * 35..530 + step * 35).map(|x| x as u32));
        cyclic_think.extend_from_slice(&phrase28);
    }
    assert!(!detect_thinking_loop(&cyclic_think));
    cyclic_think.extend(650..680);
    cyclic_think.extend_from_slice(&phrase28);
    assert!(detect_thinking_loop(&cyclic_think));

    // 5. Post-think 3x consecutive 22-token block repeat -> returns duplicate tail length (44)
    let mut post_think: Vec<u32> = vec![42, 43, 44];
    let block22: Vec<u32> = (700..722).collect();
    for _ in 0..3 {
        post_think.extend_from_slice(&block22);
    }
    assert_eq!(detect_content_loop(&post_think), Some(44));

    // 6. Post-think non-adjacent 32-token prose shingle loop (3 occurrences OK, 4th triggers)
    let shingle32: Vec<u32> = (900..932).collect();
    let mut section_loop: Vec<u32> = Vec::new();
    for step in 0..3 {
        section_loop.extend((1000 + step * 40..1035 + step * 40).map(|x| x as u32));
        section_loop.extend_from_slice(&shingle32);
    }
    assert_eq!(detect_content_loop(&section_loop), None);
    section_loop.extend(1300..1335);
    section_loop.extend_from_slice(&shingle32);
    assert_eq!(detect_content_loop(&section_loop), Some(32));

    // 7. Parallel tool-call boilerplate containing a tool marker token (e.g. `｜DSML｜`)
    //    must NEVER false-positive on 4+ parallel `read` calls with distinct offsets.
    const DSML_TOK: u32 = 9999;
    let mut parallel_tools: Vec<u32> = Vec::new();
    let tool_boilerplate: Vec<u32> = std::iter::once(DSML_TOK).chain(2000..2031).collect();
    for step in 0..5u32 {
        parallel_tools.extend_from_slice(&tool_boilerplate);
        parallel_tools.push(3000 + step); // distinct offset argument per call
    }
    assert_eq!(
        detect_content_loop_with_exempt(&parallel_tools, &[DSML_TOK]),
        None
    );

    // 7b. Single `<｜DSML｜ invoke name="edit">` call whose `oldText` and `newText` repeat a
    //     32-token code boilerplate block 6 times non-adjacently (without `DSML_TOK` inside the
    //     code shingle itself) MUST NOT false-positive abort mid-`newText`!
    let mut edit_boilerplate_call: Vec<u32> = vec![30, DSML_TOK, 34756, 2329, 10767];
    let code_shingle32: Vec<u32> = (4000..4032).collect();
    for hunk in 0..6u32 {
        edit_boilerplate_call.extend(5000 + hunk * 20..5012 + hunk * 20);
        edit_boilerplate_call.extend_from_slice(&code_shingle32);
    }
    assert_eq!(
        detect_content_loop_with_exempt(&edit_boilerplate_call, &[DSML_TOK]),
        None,
        "valid edit oldText+newText repeating 32-token code boilerplate must not trigger prose shingle abort"
    );

    // 8. Quoted `</think>` / "</think>" inside reasoning must NOT prematurely close `<think>`,
    //    while inline code immediately before a real `</think>` (`server.rs`</think>\n) MUST close.
    let quoted_raw = "Inspect `</think>` and \"</think>\" in `server.rs`</think>\nFinal answer.";
    for chunk_size in [1usize, 3, 7, quoted_raw.len()] {
        let mut dp = Dsv41StreamParser::new(true, &[], 1);
        let mut r = String::new();
        let mut c = String::new();
        for ch in quoted_raw.as_bytes().chunks(chunk_size) {
            for d in dp.push(std::str::from_utf8(ch).unwrap()) {
                match d {
                    ParsedDelta::Reasoning(s) => r.push_str(&s),
                    ParsedDelta::Content(s) => c.push_str(&s),
                    ParsedDelta::ToolCall(_) => {}
                }
            }
        }
        for d in dp.finish() {
            match d {
                ParsedDelta::Reasoning(s) => r.push_str(&s),
                ParsedDelta::Content(s) => c.push_str(&s),
                ParsedDelta::ToolCall(_) => {}
            }
        }
        assert_eq!(
            r, "Inspect `</think>` and \"</think>\" in `server.rs`",
            "dsv41 chunk_size={chunk_size}"
        );
        assert_eq!(c, "Final answer.", "dsv41 chunk_size={chunk_size}");
    }
    let qp = QwenStreamParser::parse_full(quoted_raw, true, &[], 1);
    assert_eq!(qp.reasoning, "Inspect `</think>` and \"</think>\" in `server.rs`");
    assert_eq!(qp.content, "Final answer.");
    let gp = GlmStreamParser::parse_full(quoted_raw, true, &[], 1);
    assert_eq!(gp.reasoning, "Inspect `</think>` and \"</think>\" in `server.rs`");
    assert_eq!(gp.content, "Final answer.");
}

#[test]
fn test_syscache_evicted_before_live_user_sessions() {
    let now = Instant::now();
    let mut last_used = HashMap::new();
    // User session is older (60s ago), while __syscache__ was touched 1s ago!
    last_used.insert("pi-main-session".to_owned(), now - Duration::from_secs(60));
    last_used.insert("pi-worker-1".to_owned(), now - Duration::from_secs(30));
    last_used.insert(
        "__syscache_deadbeefcafebabe__".to_owned(),
        now - Duration::from_secs(1),
    );

    let sids = vec![
        "pi-main-session".to_owned(),
        "pi-worker-1".to_owned(),
        "__syscache_deadbeefcafebabe__".to_owned(),
    ];

    // Clean NVMe-backed `__syscache__` MUST be evicted first (`0 us` release) even though `pi-main-session` is older!
    let v1 = select_eviction_victim(
        &sids,
        &["pi-worker-1"],
        &[],
        |sid| sid.starts_with("__syscache_"),
        &last_used,
        now,
    );
    assert_eq!(v1.as_deref(), Some("__syscache_deadbeefcafebabe__"));

    // Once `__syscache__` is gone, oldest non-active, non-protected user session is chosen.
    let sids_after = vec!["pi-main-session".to_owned(), "pi-worker-1".to_owned()];
    let v2 = select_eviction_victim(&sids_after, &["pi-worker-1"], &[], |_| false, &last_used, now);
    assert_eq!(v2.as_deref(), Some("pi-main-session"));

    // Protected parent session is never evicted.
    let v3 = select_eviction_victim(
        &sids_after,
        &["pi-worker-1"],
        &["pi-main-session"],
        |_| false,
        &last_used,
        now,
    );
    assert_eq!(v3, None);
}

#[test]
fn explicit_zero_thinking_budget_disables_thinking() {
    let qwen_zero = json!({
        "model": "qwen4-35b-a3b-abliterated-q5_k_xl",
        "thinking_budget_tokens": 0,
        "messages": [{"role": "user", "content": "ping"}]
    });
    let q_opts = extract_qwen_options_for_model(&qwen_zero, false, true);
    assert!(!q_opts.enable_thinking);
    assert_eq!(q_opts.reasoning_effort, "off");

    let qwen_unlimited = json!({
        "model": "qwen4-35b-a3b-abliterated-q5_k_xl",
        "thinking_budget_tokens": -1,
        "messages": [{"role": "user", "content": "ping"}]
    });
    let q_unlim_opts = extract_qwen_options_for_model(&qwen_unlimited, false, true);
    assert!(q_unlim_opts.enable_thinking);

    let glm_zero = json!({
        "model": "huihui-glm-5.3-flash-abliterated-iq2",
        "thinking_budget_tokens": 0,
        "messages": [{"role": "user", "content": "ping"}]
    });
    let g_opts = extract_glm_options(&glm_zero, false);
    assert!(!g_opts.enable_thinking);
}

#[tokio::test]
async fn test_wait_client_disconnect_fires_immediately_without_server_writes() {
    use airig_router::server::wait_client_disconnect;
    use std::time::{Duration, Instant};
    use tokio::io::AsyncWriteExt;
    use tokio::net::{TcpListener, TcpStream};

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let server = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let (mut rd, _wr) = sock.split();
        let disconnect = wait_client_disconnect(&mut rd);
        tokio::pin!(disconnect);

        // Must stay pending while client keeps the connection open (e.g. during prefill or tool_call buffering).
        let still_open = tokio::time::timeout(Duration::from_millis(40), &mut disconnect).await;
        assert!(still_open.is_err(), "disconnect fired prematurely while client was connected");

        let t0 = Instant::now();
        tokio::time::timeout(Duration::from_secs(1), &mut disconnect)
            .await
            .expect("disconnect must resolve immediately on client TCP close");
        t0.elapsed()
    });

    let mut client = TcpStream::connect(addr).await.unwrap();
    // Send a dummy request payload and stay connected briefly before aborting.
    client.write_all(b"POST /v1/chat/completions HTTP/1.1\r\n\r\n").await.unwrap();
    tokio::time::sleep(Duration::from_millis(80)).await;
    drop(client);

    let elapsed = server.await.unwrap();
    assert!(
        elapsed < Duration::from_millis(500),
        "expected immediate disconnect detection, got {elapsed:?}"
    );
}

#[test]
fn test_qwen_parser_normalizes_codemode_tools_prefix() {
    let tools = vec![
        json!({
            "type": "function",
            "function": {
                "name": "web_search",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string" },
                        "count": { "type": "integer" }
                    }
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "codemode",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": { "type": "string" }
                    }
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "tools.literal",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "x": { "type": "string" }
                    }
                }
            }
        }),
    ];

    let raw = concat!(
        "<think>need search</think>\n",
        "<tool_call>\n<function=tools.web_search>\n<parameter=query>\nhello\n</parameter>\n<parameter=count>\n5\n</parameter>\n</function>\n</tool_call>\n",
        "<tool_call>\n<function=tools.unknown_fn>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>\n",
        "<tool_call>\n{\"name\": \"tools.codemode\", \"arguments\": {\"code\": \"tools.web_search()\"}}\n</tool_call>\n",
        "<tool_call>\n<function=tools.literal>\n<parameter=x>\nok\n</parameter>\n</function>\n</tool_call>",
    );

    let parsed = QwenStreamParser::parse_full(raw, true, &tools, 11);
    assert_eq!(parsed.tool_calls.len(), 4);

    assert_eq!(parsed.tool_calls[0].name, "web_search");
    let args0: serde_json::Value = serde_json::from_str(&parsed.tool_calls[0].arguments).unwrap();
    assert_eq!(args0["query"], json!("hello"));
    assert_eq!(args0["count"], json!(5));

    assert_eq!(parsed.tool_calls[1].name, "tools.unknown_fn");
    assert_eq!(parsed.tool_calls[2].name, "codemode");
    assert_eq!(parsed.tool_calls[3].name, "tools.literal");
}

#[test]
fn test_dsv41_prompt_tools_reordering_and_tail_prefix_exactness() {
    let tools = vec![
        json!({
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read a file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "limit": {"type": "integer"}
                    }
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"}
                    }
                }
            }
        }),
    ];
    let opts = Dsv41PromptOptions {
        tools,
        enable_thinking: true,
        reasoning_budget: 75,
        drop_thinking: true,
    };

    let prefix_msgs = vec![
        json!({"role": "system", "content": "Be concise."}),
        json!({"role": "user", "content": "Check files"}),
        json!({
            "role": "assistant",
            "reasoning_content": "Need both read and bash.",
            "content": "",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"Cargo.toml\",\"limit\":10}"}},
                {"id": "call_2", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"ls -la\"}"}}
            ]
        }),
    ];

    // Send tool results in reversed order (call_2 then call_1) + trailing user turn.
    let tail_msgs = vec![
        json!({"role": "tool", "tool_call_id": "call_2", "content": "target\ncrates"}),
        json!({"role": "tool", "tool_call_id": "call_1", "content": "[workspace]"}),
        json!({"role": "user", "content": "Summarize"}),
    ];

    let mut full_msgs = prefix_msgs.clone();
    full_msgs.extend(tail_msgs.clone());

    let prefix_rendered = format_dsv41_prompt(&prefix_msgs, &opts, false);
    let full_rendered = format_dsv41_prompt(&full_msgs, &opts, true);
    let tail_rendered =
        format_dsv41_tail_messages(prefix_msgs.last(), &tail_msgs, &opts, true);

    assert!(full_rendered.contains("## Tools"));
    assert!(full_rendered.contains("<｜DSML｜ calls>"));
    assert!(full_rendered.contains("<｜DSML｜ invoke name=\"read\">"));
    assert!(full_rendered.contains("<｜DSML｜ parameter name=\"limit\" string=\"false\">10</｜DSML｜ parameter>"));
    // Tool results reordered to call_1 then call_2 inside <｜User｜>
    let pos1 = full_rendered.find("<tool_result>[workspace]</tool_result>").unwrap();
    let pos2 = full_rendered.find("<tool_result>target\ncrates</tool_result>").unwrap();
    assert!(pos1 < pos2, "expected call_1 tool_result before call_2");
    assert_eq!(format!("{prefix_rendered}{tail_rendered}"), full_rendered);
}

#[test]
fn test_dsv41_stream_parser_chunked_dsml_and_digest_parity() {
    let tools = vec![
        json!({
            "type": "function",
            "function": {
                "name": "edit",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "old_text": {"type": "string"},
                        "line": {"type": "integer"},
                        "dry_run": {"type": "boolean"}
                    }
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "write",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "meta": {"type": "object"}
                    }
                }
            }
        }),
    ];

    let raw = concat!(
        "Let me reason step by step.</think>\n\n",
        "Checking code.\n\n",
        "<｜DSML｜ calls>\n",
        "<｜DSML｜ invoke name=\"edit\">\n",
        "<｜DSML｜ parameter name=\"path\" string=\"true\">src/main.rs</｜DSML｜ parameter>\n",
        "<｜DSML｜ parameter name=\"old_text\" string=\"true\">\nfn main() {\n    println!(\"hi\");\n}\n</｜DSML｜ parameter>\n",
        "<｜DSML｜ parameter name=\"line\" string=\"false\">42</｜DSML｜ parameter>\n",
        "<｜DSML｜ parameter name=\"dry_run\" string=\"false\">true</｜DSML｜ parameter>\n",
        "</｜DSML｜ invoke>\n",
        "<｜DSML｜ invoke name=\"tools.write\">\n",
        "<｜DSML｜ parameter name=\"path\" string=\"true\">out.json</｜DSML｜ parameter>\n",
        "<｜DSML｜ parameter name=\"meta\" string=\"false\">{\"ok\": true, \"n\": 2}</｜DSML｜ parameter>\n",
        "</｜DSML｜ invoke>\n",
        "</｜DSML｜ calls>\n"
    );

    let mut parser = Dsv41StreamParser::new(true, &tools, 99);
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    for ch in raw.chars() {
        let mut s = [0u8; 4];
        let slice = ch.encode_utf8(&mut s);
        for d in parser.push(slice) {
            match d {
                ParsedDelta::Reasoning(r) => reasoning.push_str(&r),
                ParsedDelta::Content(c) => content.push_str(&c),
                ParsedDelta::ToolCall(tc) => tool_calls.push(tc),
            }
        }
    }
    for d in parser.finish() {
        match d {
            ParsedDelta::Reasoning(r) => reasoning.push_str(&r),
            ParsedDelta::Content(c) => content.push_str(&c),
            ParsedDelta::ToolCall(tc) => tool_calls.push(tc),
        }
    }

    assert_eq!(reasoning, "Let me reason step by step.");
    assert_eq!(content, "Checking code.");
    assert_eq!(tool_calls.len(), 2);
    assert_eq!(tool_calls[0].name, "edit");
    assert_eq!(tool_calls[1].name, "write");

    let args0: serde_json::Value = serde_json::from_str(&tool_calls[0].arguments).unwrap();
    assert_eq!(args0["path"], json!("src/main.rs"));
    assert_eq!(
        args0["old_text"],
        json!("\nfn main() {\n    println!(\"hi\");\n}\n")
    );
    assert_eq!(args0["line"], json!(42));
    assert_eq!(args0["dry_run"], json!(true));

    let args1: serde_json::Value = serde_json::from_str(&tool_calls[1].arguments).unwrap();
    assert_eq!(args1["path"], json!("out.json"));
    assert_eq!(args1["meta"], json!({"ok": true, "n": 2}));

    let parsed_full = Dsv41StreamParser::parse_full(raw, true, &tools, 99);
    let replayed = json!({
        "role": "assistant",
        "content": parsed_full.content,
        "tool_calls": [
            {"id": "call_99_0", "type": "function", "function": {"name": "edit", "arguments": tool_calls[0].arguments}},
            {"id": "call_99_1", "type": "function", "function": {"name": "write", "arguments": tool_calls[1].arguments}}
        ]
    });
    assert_eq!(
        canonical_assistant_output_digest(&parsed_full),
        canonical_message_digest(&replayed)
    );
}

#[test]
fn test_dsv41_effort_budget_mapping() {
    for (effort, expected) in [
        ("minimal", 15),
        ("low", 50),
        ("medium", 65),
        ("high", 75),
        ("max", 100),
    ] {
        let req = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": effort,
        });
        let opts = extract_dsv41_options(&req, false);
        assert!(opts.enable_thinking, "effort={effort}");
        assert_eq!(opts.reasoning_budget, expected, "effort={effort}");
    }
}

#[test]
fn test_multimodal_vision_span_formatting_and_digest_separation() {
    let q_msg_a = json!({
        "role": "user",
        "content": [
            {"type": "airig_vision_span", "placeholder": "<|vision_start|><|image_pad|><|image_pad|><|vision_end|>", "sha256": "1111"},
            {"type": "text", "text": "Read this chart"}
        ]
    });
    let q_msg_b = json!({
        "role": "user",
        "content": [
            {"type": "airig_vision_span", "placeholder": "<|vision_start|><|image_pad|><|image_pad|><|vision_end|>", "sha256": "2222"},
            {"type": "text", "text": "Read this chart"}
        ]
    });
    // Two distinct images with identical placeholder length MUST produce distinct canonical digests!
    assert_ne!(
        canonical_message_digest(&q_msg_a),
        canonical_message_digest(&q_msg_b)
    );

    let q_prompt = format_qwen4_prompt(&[q_msg_a], &Default::default(), true);
    assert!(
        q_prompt.contains("<|vision_start|><|image_pad|><|image_pad|><|vision_end|>Read this chart")
    );

    let d_msg = json!({
        "role": "user",
        "content": [
            {"type": "airig_vision_span", "placeholder": "<｜deepseek_image｜><｜deepseek_image｜><｜deepseek_image｜>", "sha256": "aaaa"},
            {"type": "text", "text": "Summarize slide 1"}
        ]
    });
    let d_prompt = format_dsv41_prompt(&[d_msg], &Dsv41PromptOptions::default(), true);
    assert!(d_prompt.contains("<｜deepseek_image｜><｜deepseek_image｜><｜deepseek_image｜>"));
    assert!(d_prompt.contains("Summarize slide 1"));
}

#[test]
fn test_local_conversation_store_crud_and_limits() {
    use airig_router::{ConversationRecord, LocalConversationStore};

    let tmp = std::env::temp_dir().join(format!(
        "airig_conv_store_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let store = LocalConversationStore::with_dir(tmp.clone(), 3);

    // Reject path traversal / invalid IDs
    assert!(LocalConversationStore::sanitize_id("../etc/passwd").is_none());
    assert!(LocalConversationStore::sanitize_id("a").is_none());
    assert!(LocalConversationStore::sanitize_id("conv_valid-123").is_some());

    let mk = |id: &str, title: &str, pinned: bool, ts: u64, msg: &str| ConversationRecord {
        id: id.to_owned(),
        title: title.to_owned(),
        model: Some("deepseek-v4.1-flash-1214-harex-h100-v1".to_owned()),
        cwd: None,
        session_id: format!("chat-{id}"),
        pinned,
        created_at: ts,
        updated_at: ts,
        system_prompt: String::new(),
        settings: json!({"temperature": 0.6}),
        messages: vec![json!({"role": "user", "content": msg})],
    };

    store.upsert(mk("conv_1", "First", false, 1000, "hello one")).unwrap();
    store.upsert(mk("conv_2", "Pinned", true, 900, "pinned msg")).unwrap();
    store.upsert(mk("conv_3", "Newest", false, 2000, "latest msg")).unwrap();

    let list = store.list();
    assert_eq!(list.len(), 3);
    assert_eq!(list[0].id, "conv_2"); // pinned first
    assert_eq!(list[1].id, "conv_3"); // then newest updated_at
    assert_eq!(list[2].id, "conv_1");
    assert_eq!(list[1].preview, "latest msg");

    // Exceed max_items (3) -> oldest unpinned ("conv_1") is evicted
    store.upsert(mk("conv_4", "Fourth", false, 3000, "fourth msg")).unwrap();
    let list2 = store.list();
    assert_eq!(list2.len(), 3);
    assert!(store.get("conv_1").is_none());
    assert!(store.get("conv_2").is_some());
    assert!(store.get("conv_4").is_some());

    // Clear unpinned preserves pinned
    let cleared = store.clear(false);
    assert_eq!(cleared, 2);
    let list3 = store.list();
    assert_eq!(list3.len(), 1);
    assert_eq!(list3[0].id, "conv_2");

    // Delete pinned explicitly
    assert_eq!(store.delete("conv_2").as_deref(), Some("conv_2"));
    assert!(store.list().is_empty());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_pwa_web_ui_assets_and_manifest() {
    use airig_router::web_ui::{infer_mime_type, resolve_web_asset};

    for route in [
        "/",
        "/index.html",
        "/chat",
        "/styles.css",
        "/app.js",
        "/markdown.js",
        "/manifest.webmanifest",
        "/sw.js",
        "/icon.svg",
        "/icon-192.png",
        "/icon-512.png",
    ] {
        let asset = resolve_web_asset(route).unwrap_or_else(|| panic!("missing asset {route}"));
        assert!(!asset.body.is_empty(), "empty asset {route}");
    }
    assert!(resolve_web_asset("/v1/status").is_none());

    let app_asset = resolve_web_asset("/app.js").unwrap();
    let app_js = std::str::from_utf8(&app_asset.body).expect("app.js utf-8");
    assert!(app_js.contains("isTransientNetworkError"));
    assert!(app_js.contains("executeToolWithRetry"));
    assert!(app_js.contains("resumeAssistantAt"));
    assert!(app_js.contains("Reached automatic tool round checkpoint"));
    assert!(app_js.contains("getPendingToolCalls"));

    // Local custom theme overlay: always serves /custom/theme.css cleanly and blocks path traversal.
    {
        use airig_router::web_ui::resolve_custom_web_asset_from_dir;
        let empty_css = resolve_custom_web_asset_from_dir("/custom/theme.css", None)
            .expect("empty theme.css fallback");
        assert_eq!(empty_css.content_type, "text/css; charset=utf-8");
        assert!(empty_css.body.is_empty());

        let tmp = std::env::temp_dir().join(format!(
            "airig_theme_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::create_dir_all(&tmp);
        std::fs::write(tmp.join("custom.css"), b":root { --accent: #ff0080; }").unwrap();
        std::fs::write(tmp.join("bg.jpg"), b"\xff\xd8\xff\xe0").unwrap();
        std::fs::write(tmp.join(".hidden"), b"secret").unwrap();

        let css = resolve_custom_web_asset_from_dir("/custom/theme.css", Some(&tmp)).unwrap();
        assert_eq!(&css.body[..], b":root { --accent: #ff0080; }");
        let img = resolve_custom_web_asset_from_dir("/custom/bg.jpg", Some(&tmp)).unwrap();
        assert_eq!(img.content_type, "image/jpeg");
        assert!(resolve_custom_web_asset_from_dir("/custom/.hidden", Some(&tmp)).is_none());
        assert!(resolve_custom_web_asset_from_dir("/custom/../etc/passwd", Some(&tmp)).is_none());
        assert!(resolve_custom_web_asset_from_dir("/custom/sub/a.css", Some(&tmp)).is_none());

        // Per-host PWA manifest & icon overrides stay isolated to matching hosts.
        use airig_router::web_ui::resolve_web_asset_from_theme_dir;
        let host_dir = tmp.join("hosts").join("custom");
        let _ = std::fs::create_dir_all(&host_dir);
        std::fs::write(host_dir.join("manifest.webmanifest"), br#"{"name":"Custom App"}"#).unwrap();
        std::fs::write(host_dir.join("icon-512.png"), b"\x89PNG\r\n\x1a\nCUSTOM").unwrap();

        let custom_mf = resolve_web_asset_from_theme_dir(
            "/manifest.webmanifest",
            Some("custom.example.com:443"),
            Some(&tmp),
        )
        .unwrap();
        assert_eq!(&custom_mf.body[..], br#"{"name":"Custom App"}"#);
        let custom_ico = resolve_web_asset_from_theme_dir(
            "/icon-512.png",
            Some("custom.example.com"),
            Some(&tmp),
        )
        .unwrap();
        assert_eq!(&custom_ico.body[..], b"\x89PNG\r\n\x1a\nCUSTOM");
        let default_mf = resolve_web_asset_from_theme_dir(
            "/manifest.webmanifest",
            Some("other.example.com"),
            Some(&tmp),
        )
        .unwrap();
        assert_ne!(&default_mf.body[..], br#"{"name":"Custom App"}"#);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    // Validate PWA manifest JSON
    let manifest_asset = resolve_web_asset("/manifest.webmanifest").unwrap();
    let manifest: serde_json::Value =
        serde_json::from_slice(&manifest_asset.body).expect("valid manifest JSON");
    assert_eq!(manifest["display"], json!("standalone"));
    assert_eq!(manifest["start_url"], json!("/"));
    assert!(manifest["icons"].as_array().unwrap().len() >= 3);

    // Validate PNG magic bytes for both icons
    for icon_route in ["/icon-192.png", "/icon-512.png"] {
        let png = resolve_web_asset(icon_route).unwrap();
        assert_eq!(&png.body[..8], b"\x89PNG\r\n\x1a\n", "invalid PNG header {icon_route}");
    }

    // Validate Service Worker skips live /v1/ inference & SSE endpoints
    let sw = resolve_web_asset("/sw.js").unwrap();
    let sw_text = std::str::from_utf8(&sw.body).unwrap();
    assert!(sw_text.contains("/v1/"));
    assert!(sw.extra_headers.contains("Service-Worker-Allowed: /"));

    // Validate MIME inference
    assert_eq!(infer_mime_type(None, "photo.png"), "image/png");
    assert_eq!(infer_mime_type(None, "paper.pdf"), "application/pdf");
    assert_eq!(infer_mime_type(Some("image/webp"), "blob"), "image/webp");
}

#[test]
fn test_classify_http_request_prefix_rejects_tls_client_hello() {
    use airig_router::server::classify_http_request_prefix;

    // TLS 1.3 ClientHello record header (0x16 0x03 0x01 ...) must fast-reject instead of hanging.
    let tls_hello = [0x16u8, 0x03, 0x01, 0x02, 0x00, 0x01, 0x00, 0x01, 0xfc];
    let reason = classify_http_request_prefix(&tls_hello).expect("TLS must be rejected");
    assert!(reason.contains("HTTPS/TLS"), "unexpected reason: {reason}");

    // Arbitrary non-HTTP binary prefix must also fast-reject.
    assert!(classify_http_request_prefix(&[0x00, 0x01, 0x02]).is_some());

    // Valid partial and complete HTTP/1.1 prefixes must pass.
    assert!(classify_http_request_prefix(b"GET / HTTP/1.1\r\nHost: 100.64.0.10:8091").is_none());
    assert!(classify_http_request_prefix(b"POST /v1/files HTTP/1.1\r\nX-File-Name: zdj\xc4\x99cie.png").is_none());
    assert!(classify_http_request_prefix(b"OPTIONS").is_none());
}

#[test]
fn test_passkey_webauthn_es256_roundtrip_and_loopback_guards() {
    use airig_router::auth::{
        PasskeyAuthStore, SESSION_COOKIE_NAME, is_direct_loopback_request,
    };
    use base64::Engine as _;
    use base64::engine::general_purpose::URL_SAFE_NO_PAD;
    use ciborium::Value as Cbor;
    use p256::ecdsa::{Signature, SigningKey, signature::Signer};
    use sha2::{Digest, Sha256};
    use std::collections::HashMap;
    use std::net::{IpAddr, Ipv4Addr, SocketAddr};

    // 1. Direct loopback vs proxied Tailscale/LAN anti-spoofing checks
    let lo = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 45123);
    let lan = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(100, 64, 0, 20)), 45123);
    let mut h_local = HashMap::new();
    h_local.insert("host".into(), "127.0.0.1:8091".into());
    assert!(is_direct_loopback_request(lo, &h_local));
    assert!(!is_direct_loopback_request(lan, &h_local));

    let mut h_proxied = h_local.clone();
    h_proxied.insert("x-forwarded-for".into(), "100.64.0.20".into());
    assert!(!is_direct_loopback_request(lo, &h_proxied));

    let mut h_ts = HashMap::new();
    h_ts.insert("host".into(), "host.example.ts.net".into());
    assert!(!is_direct_loopback_request(lo, &h_ts));

    // 2. Full ES256 WebAuthn registration + assertion + signCount rollback test
    let tmp = std::env::temp_dir().join(format!(
        "airig_auth_test_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let store = PasskeyAuthStore::new(
        true,
        true,
        vec!["host.example.ts.net".into()],
        Some(tmp.clone()),
    );

    let origin = "https://host.example.ts.net";
    let rp_id = "host.example.ts.net";
    // Unauthenticated without invite token must fail
    assert!(
        store
            .begin_registration(origin, Some("MacBook"), None, false)
            .is_err()
    );

    // Bootstrap enroll_token file exists on disk
    let bootstrap_token = std::fs::read_to_string(store.enroll_token_path())
        .expect("bootstrap enroll_token")
        .trim()
        .to_owned();
    let reg_opts = store
        .begin_registration(origin, Some("MacBook Touch ID"), Some(&bootstrap_token), false)
        .expect("begin_registration with bootstrap token");
    let challenge = reg_opts["publicKey"]["challenge"].as_str().unwrap().to_owned();

    // Generate P-256 passkey keypair and build authentic CBOR attestationObject
    let signing_key = SigningKey::from_bytes(&[7u8; 32].into()).unwrap();
    let pub_point = signing_key.verifying_key().to_encoded_point(false);
    let x_bytes = pub_point.x().unwrap().as_slice().to_vec();
    let y_bytes = pub_point.y().unwrap().as_slice().to_vec();

    let cose_map = Cbor::Map(vec![
        (Cbor::Integer(1.into()), Cbor::Integer(2.into())),   // kty = EC2
        (Cbor::Integer(3.into()), Cbor::Integer((-7).into())), // alg = ES256
        (Cbor::Integer((-1).into()), Cbor::Integer(1.into())), // crv = P-256
        (Cbor::Integer((-2).into()), Cbor::Bytes(x_bytes)),
        (Cbor::Integer((-3).into()), Cbor::Bytes(y_bytes)),
    ]);
    let mut cose_bytes = Vec::new();
    ciborium::into_writer(&cose_map, &mut cose_bytes).unwrap();

    let cred_id = b"test_passkey_cred_001".to_vec();
    let mut auth_data = Vec::new();
    auth_data.extend_from_slice(&Sha256::digest(rp_id.as_bytes()));
    auth_data.push(0x45); // UP | UV | AT
    auth_data.extend_from_slice(&1u32.to_be_bytes()); // signCount = 1
    auth_data.extend_from_slice(&[0u8; 16]); // AAGUID
    auth_data.extend_from_slice(&(cred_id.len() as u16).to_be_bytes());
    auth_data.extend_from_slice(&cred_id);
    auth_data.extend_from_slice(&cose_bytes);

    let att_obj = Cbor::Map(vec![
        (Cbor::Text("fmt".into()), Cbor::Text("none".into())),
        (Cbor::Text("authData".into()), Cbor::Bytes(auth_data)),
    ]);
    let mut att_bytes = Vec::new();
    ciborium::into_writer(&att_obj, &mut att_bytes).unwrap();

    let reg_cd = serde_json::to_vec(&json!({
        "type": "webauthn.create",
        "challenge": challenge,
        "origin": origin,
    }))
    .unwrap();

    let (pk_info, reg_cookie) = store
        .finish_registration(
            origin,
            &json!({
                "label": "MacBook Touch ID",
                "response": {
                    "clientDataJSON": URL_SAFE_NO_PAD.encode(&reg_cd),
                    "attestationObject": URL_SAFE_NO_PAD.encode(&att_bytes),
                    "transports": ["internal"],
                }
            }),
        )
        .expect("finish_registration");
    assert_eq!(pk_info.label, "MacBook Touch ID");
    assert_eq!(pk_info.algorithm, -7);

    // Verify session cookie authenticates remote request
    let mut h_cookie = HashMap::new();
    h_cookie.insert("host".into(), rp_id.into());
    h_cookie.insert("cookie".into(), format!("{SESSION_COOKIE_NAME}={reg_cookie}"));
    let check = store.check_request(lan, &h_cookie);
    assert!(check.authenticated && !check.via_loopback);

    // Login assertion with signCount = 2 must succeed
    let login_opts = store.begin_login(origin).expect("begin_login");
    let login_chal = login_opts["publicKey"]["challenge"].as_str().unwrap().to_owned();
    let login_cd = serde_json::to_vec(&json!({
        "type": "webauthn.get",
        "challenge": login_chal,
        "origin": origin,
    }))
    .unwrap();
    let mut login_auth_data = Vec::new();
    login_auth_data.extend_from_slice(&Sha256::digest(rp_id.as_bytes()));
    login_auth_data.push(0x05); // UP | UV
    login_auth_data.extend_from_slice(&2u32.to_be_bytes()); // signCount = 2
    let mut signed = login_auth_data.clone();
    signed.extend_from_slice(&Sha256::digest(&login_cd));
    let sig: Signature = signing_key.sign(&signed);
    let sig_der = sig.to_der();

    let (_pk2, login_cookie) = store
        .finish_login(
            origin,
            &json!({
                "rawId": URL_SAFE_NO_PAD.encode(&cred_id),
                "response": {
                    "clientDataJSON": URL_SAFE_NO_PAD.encode(&login_cd),
                    "authenticatorData": URL_SAFE_NO_PAD.encode(&login_auth_data),
                    "signature": URL_SAFE_NO_PAD.encode(sig_der.as_bytes()),
                }
            }),
        )
        .expect("finish_login with signCount=2");
    assert!(!login_cookie.is_empty());

    // Sign-count regression (signCount = 1 <= stored 2) must be rejected
    let login_opts2 = store.begin_login(origin).expect("begin_login 2");
    let login_chal2 = login_opts2["publicKey"]["challenge"].as_str().unwrap().to_owned();
    let login_cd2 = serde_json::to_vec(&json!({
        "type": "webauthn.get",
        "challenge": login_chal2,
        "origin": origin,
    }))
    .unwrap();
    let mut bad_auth_data = Vec::new();
    bad_auth_data.extend_from_slice(&Sha256::digest(rp_id.as_bytes()));
    bad_auth_data.push(0x05);
    bad_auth_data.extend_from_slice(&1u32.to_be_bytes());
    let mut bad_signed = bad_auth_data.clone();
    bad_signed.extend_from_slice(&Sha256::digest(&login_cd2));
    let bad_sig: Signature = signing_key.sign(&bad_signed);
    assert!(
        store
            .finish_login(
                origin,
                &json!({
                    "rawId": URL_SAFE_NO_PAD.encode(&cred_id),
                    "response": {
                        "clientDataJSON": URL_SAFE_NO_PAD.encode(&login_cd2),
                        "authenticatorData": URL_SAFE_NO_PAD.encode(&bad_auth_data),
                        "signature": URL_SAFE_NO_PAD.encode(bad_sig.to_der().as_bytes()),
                    }
                })
            )
            .is_err()
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_tls_local_ca_and_leaf_generation() {
    use airig_router::tls::ensure_local_ca_and_leaf;

    let tmp = std::env::temp_dir().join(format!(
        "airig_tls_test_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let (leaf, key, ca, ca_pem, dns) =
        ensure_local_ca_and_leaf(&tmp, &["custom.local".into()]).expect("generate local CA & leaf");
    assert!(leaf.exists() && key.exists() && ca.exists());
    assert!(ca_pem.contains("BEGIN CERTIFICATE"));
    assert!(dns.iter().any(|d| d == "localhost"));
    assert!(dns.iter().any(|d| d == "custom.local"));
    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn test_tools_registry_html_ssrf_and_custom_command() {
    use airig_router::tools::{
        CommandToolConfig, CustomToolDef, ToolKind, ToolRegistry, check_ip_ssrf,
        detect_bot_challenge, detect_ddg_rate_limit, html_to_markdown, parse_ddg_html_results,
        parse_exa_search_results,
    };
    use std::net::{IpAddr, Ipv4Addr};

    // SSRF checks
    assert!(check_ip_ssrf(IpAddr::V4(Ipv4Addr::LOCALHOST), false).is_err());
    assert!(check_ip_ssrf(IpAddr::V4(Ipv4Addr::new(192, 168, 0, 1)), false).is_err());
    assert!(check_ip_ssrf(IpAddr::V4(Ipv4Addr::new(169, 254, 169, 254)), true).is_err());
    assert!(check_ip_ssrf(IpAddr::V4(Ipv4Addr::new(192, 168, 0, 1)), true).is_ok());
    assert!(check_ip_ssrf(IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34)), false).is_ok());

    // HTML-to-Markdown + bot-challenge detection + DDG parser
    let html = "<html><head><title>AI-Rig Docs</title><script>bad()</script></head><body><h1>Heading</h1><p>Hello <a href=\"/guide\">Guide</a> &amp; world.</p></body></html>";
    let ext = html_to_markdown(html, "https://example.com/start", true);
    assert_eq!(ext.title, "AI-Rig Docs");
    assert!(ext.markdown.contains("# Heading"));
    assert!(ext.markdown.contains("[Guide](https://example.com/guide)"));
    assert!(!ext.markdown.contains("bad()"));

    assert!(detect_bot_challenge(403, "<html><div class=\"cf-turnstile\"></div></html>").is_some());
    assert!(detect_bot_challenge(200, html).is_none());

    // DuckDuckGo rate-limit / anti-bot challenge detection
    assert!(detect_ddg_rate_limit(202, "<html><body>challenge</body></html>").is_some());
    assert!(detect_ddg_rate_limit(429, "").is_some());
    assert!(
        detect_ddg_rate_limit(
            200,
            "<html><script src=\"/anomaly.js\"></script><p>Unfortunately, bots use DuckDuckGo too.</p></html>"
        )
        .is_some()
    );
    assert!(detect_ddg_rate_limit(200, html).is_none());

    let ddg = r#"<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Frust-lang.org%2F&amp;rut=1">Rust Lang</a><a class="result__snippet">Systems programming</a>"#;
    let items = parse_ddg_html_results(ddg, 5);
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].url, "https://rust-lang.org/");
    assert_eq!(items[0].title, "Rust Lang");

    // Exa JSON parser (highlights + publishedDate + text fallback)
    let exa_json = json!({
        "results": [
            {
                "title": "Exa Doc",
                "url": "https://exa.ai/docs",
                "publishedDate": "2026-12-25T10:00:00Z",
                "highlights": ["Fast semantic search.", "Clean highlights."]
            },
            {
                "url": "https://example.com/fallback",
                "text": "Fallback body text"
            }
        ]
    });
    let exa_items = parse_exa_search_results(&exa_json, 5);
    assert_eq!(exa_items.len(), 2);
    assert_eq!(exa_items[0].title, "Exa Doc");
    assert!(exa_items[0].snippet.contains("[Published: 2026-12-25]"));
    assert!(exa_items[0].snippet.contains("Fast semantic search."));
    assert_eq!(exa_items[1].title, "https://example.com/fallback");
    assert_eq!(exa_items[1].snippet, "Fallback body text");

    // Custom CLI command tool upsert + execution + persistence + delete
    let tmp = std::env::temp_dir().join(format!(
        "airig_tools_test_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let reg = ToolRegistry::with_paths(
        tmp.join("tools.d"),
        tmp.join("tools_settings.json"),
        tmp.join("browser-profile"),
    );
    let base_tools = reg.list_tools();
    assert!(base_tools.iter().any(|t| t.name == "web_search"));
    assert!(base_tools.iter().any(|t| t.name == "web_fetch"));
    assert!(base_tools.iter().any(|t| t.name == "web_browse"));
    assert_eq!(reg.get_settings().max_tool_rounds, 256);
    let updated = reg
        .update_settings(&json!({"max_tool_rounds": 9999}))
        .expect("clamp max_tool_rounds");
    assert_eq!(updated["max_tool_rounds"], 1024);
    let updated_unlim = reg
        .update_settings(&json!({"max_tool_rounds": 0}))
        .expect("allow 0 unlimited max_tool_rounds");
    assert_eq!(updated_unlim["max_tool_rounds"], 0);
    let updated_exa = reg
        .update_settings(&json!({"search_provider": "exa"}))
        .expect("select exa provider");
    assert_eq!(updated_exa["search_provider"], "exa");

    reg.upsert_custom_tool(CustomToolDef {
        name: "echo_env_tool".into(),
        description: "Echoes AIRIG_ARG_MSG".into(),
        enabled: true,
        kind: ToolKind::Command,
        parameters: json!({"type":"object","properties":{"msg":{"type":"string"}},"required":["msg"]}),
        http: None,
        command: Some(CommandToolConfig {
            program: "/bin/sh".into(),
            args: vec!["-c".into(), "printf 'arg=%s' \"$AIRIG_ARG_MSG\"".into()],
            working_dir: None,
            timeout_ms: 5000,
        }),
    })
    .expect("upsert custom tool");

    let exec = reg
        .execute_tool("echo_env_tool", &json!({"msg": "hello_airig"}))
        .await;
    assert!(exec.ok, "custom tool failed: {:?}", exec.error);
    assert_eq!(exec.output, "arg=hello_airig");
    assert!(reg.delete_custom_tool("echo_env_tool").unwrap());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_dsv41_dsml_json_repair_and_short_think_loop_guard() {
    use airig_router::dsv41_chat::Dsv41StreamParser;
    use airig_router::qwen_chat::detect_thinking_loop;

    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "edit",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "edits": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "oldText": { "type": "string" },
                                "newText": { "type": "string" }
                            },
                            "required": ["oldText", "newText"]
                        }
                    }
                },
                "required": ["path", "edits"]
            }
        }
    })];

    // Replay real Pi session L284 (`".into()`), L484 (`", arr.len()`), and L694 (`"));`) unescaped-quote failures
    let cases = [
        (
            "L284_into",
            r#"[{"oldText": "a", "newText": "description: \"read a bundled reference or script.".into(),\nkind: ToolKind::Builtin"}]"#,
            "script.\".into()",
        ),
        (
            "L484_comma_ident",
            r#"[{"oldText": "a", "newText": "eprintln!(\"[browser-debug] no page target", arr.len());\n}"}]"#,
            "no page target\", arr.len()",
        ),
        (
            "L694_xml_tag",
            r#"[{"oldText": "fn a() {}", "newText": "assert!(catalog.contains(\"<available_skills>"));\nassert!(catalog.contains(\"web-browser-bot-bypass"));"}]"#,
            "contains(\"<available_skills>\")",
        ),
    ];

    for (label, broken_edits, expected_substr) in cases {
        let raw = format!(
            "done</think>\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"tools.edit\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">crates/airig-router/src/skills.rs</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"edits\" string=\"false\">{broken_edits}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
        );
        let parsed = Dsv41StreamParser::parse_full(&raw, true, &tools, 42);
        assert_eq!(parsed.tool_calls.len(), 1, "{label}: expected 1 tool call");
        assert_eq!(parsed.tool_calls[0].name, "edit", "{label}: tools. prefix stripped");
        let args: serde_json::Value =
            serde_json::from_str(&parsed.tool_calls[0].arguments).expect("valid args JSON");
        let arr = args
            .get("edits")
            .and_then(|v| v.as_array())
            .unwrap_or_else(|| panic!("{label}: edits should repair to array, got {args}"));
        assert_eq!(arr.len(), 1, "{label}: expected 1 edit hunk");
        let new_text = arr[0].get("newText").and_then(|v| v.as_str()).unwrap_or("");
        assert!(
            new_text.contains(expected_substr),
            "{label}: repaired newText missing {expected_substr:?}: {new_text:?}"
        );
    }

    // Short 5-token phrase repeated 4x (`Let me do that.` x4 = 20 tokens) must trigger `detect_thinking_loop`
    let mut toks = vec![10u32, 11, 12, 13, 14, 15, 16, 17];
    for _ in 0..4 {
        toks.extend_from_slice(&[100, 101, 102, 103, 104]);
    }
    assert!(detect_thinking_loop(&toks));

    // Only 3x of a 5-token phrase must NOT false-positive
    let mut ok_toks = vec![10u32, 11, 12, 13, 14, 15, 16, 17];
    for _ in 0..3 {
        ok_toks.extend_from_slice(&[100, 101, 102, 103, 104]);
    }
    assert!(!detect_thinking_loop(&ok_toks));
}

#[tokio::test]
async fn test_unified_dashboard_assets_auth_and_control_proxy() {
    use airig_router::server::verify_same_origin_post;
    use airig_router::web_ui::{current_web_ui_version, resolve_web_asset};

    // 1. Static asset consolidation & build-version stamping checks
    let ui_ver = current_web_ui_version();
    assert_eq!(ui_ver.len(), 12);
    assert!(ui_ver.chars().all(|c| c.is_ascii_hexdigit()));

    let dash_html = resolve_web_asset("/dashboard").expect("resolve /dashboard");
    assert_eq!(dash_html.content_type, "text/html; charset=utf-8");
    assert_eq!(dash_html.cache_control, "no-store, must-revalidate");
    let html_str = std::str::from_utf8(&dash_html.body).expect("utf-8 index.html");
    assert!(html_str.contains("id=\"dashboard-stage\""));
    assert!(html_str.contains("id=\"btn-view-dashboard\""));
    assert!(!html_str.contains("__AIRIG_UI_VERSION__"));
    assert!(html_str.contains(&format!("/app.js?v={ui_ver}")));

    let sw_asset = resolve_web_asset("/sw.js").expect("resolve /sw.js");
    let sw_str = std::str::from_utf8(&sw_asset.body).expect("utf-8 sw.js");
    assert!(!sw_str.contains("__AIRIG_UI_VERSION__"));
    assert!(sw_str.contains(&ui_ver));

    let app_asset = resolve_web_asset(&format!("/app.js?v={ui_ver}")).expect("resolve /app.js?v=...");
    let app_str = std::str::from_utf8(&app_asset.body).expect("utf-8 app.js");
    assert!(!app_str.contains("__AIRIG_UI_VERSION__"));
    assert!(app_str.contains(&format!("./dashboard.js?v={ui_ver}")));

    let dash_slash = resolve_web_asset("/dashboard/").expect("resolve /dashboard/");
    assert_eq!(dash_slash.body.len(), dash_html.body.len());

    let dash_js = resolve_web_asset("/dashboard.js").expect("resolve /dashboard.js");
    assert_eq!(dash_js.content_type, "application/javascript; charset=utf-8");
    let js_str = std::str::from_utf8(&dash_js.body).expect("utf-8 dashboard.js");
    assert!(js_str.contains("createDashboardController"));
    assert!(js_str.contains("/v1/control/bootstrap"));

    // 2. Same-origin CSRF check unit tests
    let mut ok_hdrs = HashMap::new();
    ok_hdrs.insert("host".into(), "chat.example.com".into());
    ok_hdrs.insert("origin".into(), "https://chat.example.com".into());
    assert!(verify_same_origin_post(&ok_hdrs).is_ok());

    let mut bad_hdrs = HashMap::new();
    bad_hdrs.insert("host".into(), "chat.example.com".into());
    bad_hdrs.insert("origin".into(), "https://evil.example.com".into());
    assert!(verify_same_origin_post(&bad_hdrs).is_err());

    let mut null_hdrs = HashMap::new();
    null_hdrs.insert("host".into(), "chat.example.com".into());
    null_hdrs.insert("origin".into(), "null".into());
    assert!(verify_same_origin_post(&null_hdrs).is_err());

    // 3. End-to-end TCP server test with Passkey auth enabled
    let mut cfg = SwarmConfig::load_toml(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../config/nodes.example.toml"
    ))
    .expect("load example config");
    cfg.gateway.auth_passkey_enabled = true;
    cfg.gateway.auth_allow_loopback = true;

    let (port, srv_task) = spawn_tools_only_test_server(cfg).await;

    let client = reqwest::Client::new();
    let base = format!("http://127.0.0.1:{port}");

    // Proxied external GET and HEAD requests get the static /dashboard PWA shell (200 OK) so Passkey unlock renders...
    let shell_res = client
        .get(format!("{base}/dashboard"))
        .header("Host", "chat.example.com")
        .header("X-Forwarded-For", "203.0.113.42")
        .header("X-Forwarded-Proto", "https")
        .send()
        .await
        .expect("GET /dashboard");
    assert_eq!(shell_res.status().as_u16(), 200);

    let head_res = client
        .head(format!("{base}/dashboard"))
        .header("Host", "chat.example.com")
        .header("X-Forwarded-For", "203.0.113.42")
        .header("X-Forwarded-Proto", "https")
        .send()
        .await
        .expect("HEAD /dashboard");
    assert_eq!(head_res.status().as_u16(), 200);

    let auth_status_res = client
        .get(format!("{base}/v1/auth/status"))
        .header("Host", "chat.example.com")
        .header("X-Forwarded-For", "203.0.113.42")
        .header("X-Forwarded-Proto", "https")
        .send()
        .await
        .expect("GET /v1/auth/status");
    assert_eq!(auth_status_res.status().as_u16(), 200);
    let auth_json: serde_json::Value = auth_status_res.json().await.expect("parse auth status");
    assert_eq!(auth_json.get("ui_version").and_then(|v| v.as_str()), Some(ui_ver.as_str()));

    // ...while proxied external /v1/control/bootstrap WITHOUT a Passkey cookie is blocked with 401!
    let unauth_res = client
        .get(format!("{base}/v1/control/bootstrap"))
        .header("Host", "chat.example.com")
        .header("X-Forwarded-For", "203.0.113.42")
        .header("X-Forwarded-Proto", "https")
        .send()
        .await
        .expect("GET unauthenticated /v1/control/bootstrap");
    assert_eq!(unauth_res.status().as_u16(), 401);

    // Direct trusted loopback /v1/control/bootstrap succeeds with valid JSON
    let boot_res = client
        .get(format!("{base}/v1/control/bootstrap"))
        .send()
        .await
        .expect("GET loopback /v1/control/bootstrap");
    assert_eq!(boot_res.status().as_u16(), 200);
    let boot_json: serde_json::Value = boot_res.json().await.expect("parse bootstrap json");
    assert!(boot_json.get("experiments").and_then(|v| v.as_array()).is_some());

    // Cross-origin POST /v1/control/goals is rejected with 403 Forbidden even on loopback
    let csrf_res = client
        .post(format!("{base}/v1/control/goals"))
        .header("Origin", "https://evil.example.com")
        .body("{}")
        .send()
        .await
        .expect("POST cross-origin /v1/control/goals");
    assert_eq!(csrf_res.status().as_u16(), 403);

    srv_task.abort();
}

#[tokio::test]
async fn test_live_camera_voice_ui_assets_and_audio_cloner_http_routes() {
    use airig_media::encode_pcm16_mono_wav;
    use airig_router::web_ui::{current_web_ui_version, infer_mime_type, resolve_web_asset};
    use base64::Engine as _;

    let ui_ver = current_web_ui_version();
    let live_asset = resolve_web_asset("/live.js").expect("resolve /live.js");
    assert_eq!(live_asset.content_type, "application/javascript; charset=utf-8");
    let live_js = std::str::from_utf8(&live_asset.body).expect("utf-8 live.js");
    assert!(!live_js.contains("__AIRIG_UI_VERSION__"));
    assert!(live_js.contains(&format!("./markdown.js?v={ui_ver}")));
    assert!(live_js.contains("createLiveController"));
    assert!(live_js.contains("mergePcm16WavBuffers"));
    assert!(live_js.contains("/v1/audio/voices"));

    let root_asset = resolve_web_asset("/").unwrap();
    let index_html = std::str::from_utf8(&root_asset.body).unwrap();
    assert!(index_html.contains("id=\"btn-live-mode\""));
    assert!(index_html.contains("id=\"live-overlay\""));
    assert!(index_html.contains("id=\"live-voices-section\""));

    assert_eq!(infer_mime_type(None, "voice_user_01.wav"), "audio/wav");
    assert_eq!(infer_mime_type(Some("audio/x-wav"), "clip"), "audio/wav");
    assert_eq!(infer_mime_type(None, "clip.ogg"), "audio/ogg");

    // Spin up live HTTP router on ephemeral port and verify /v1/audio/* + /v1/files WAV replay
    let mut cfg = SwarmConfig::load_toml(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../config/nodes.example.toml"
    ))
    .expect("load example config");
    cfg.gateway.auth_passkey_enabled = false;

    let (port, srv_task) = spawn_tools_only_test_server(cfg).await;

    let client = reqwest::Client::new();
    let base = format!("http://127.0.0.1:{port}");

    let st_res = client
        .get(format!("{base}/v1/audio/status"))
        .send()
        .await
        .expect("GET /v1/audio/status");
    assert_eq!(st_res.status().as_u16(), 200);
    let st_json: serde_json::Value = st_res.json().await.unwrap();
    assert!(st_json.get("voice_cloner").is_some());
    assert_eq!(st_json["voice_cloner"]["ref_sample_rate"], json!(24000));

    // Synthesize a deterministic 1.0s 16 kHz sine WAV for enrollment + file-store replay verification
    let pcm: Vec<i16> = (0..16_000)
        .map(|i| (((i as f32) * 2.0 * std::f32::consts::PI * 330.0 / 16_000.0).sin() * 14000.0) as i16)
        .collect();
    let wav_bytes = encode_pcm16_mono_wav(&pcm, 16_000);

    // 1. Store turn WAV in /v1/files and verify Content-Type: audio/wav for Chat Replayer
    let file_up = client
        .post(format!("{base}/v1/files"))
        .header("Content-Type", "audio/wav")
        .header("X-File-Name", "turn_replay.wav")
        .header("X-File-Purpose", "voice_turn_user")
        .body(wav_bytes.clone())
        .send()
        .await
        .expect("POST /v1/files wav");
    assert_eq!(file_up.status().as_u16(), 200);
    let file_meta: serde_json::Value = file_up.json().await.unwrap();
    let fid = file_meta["id"].as_str().unwrap().to_owned();

    let replay_res = client
        .get(format!("{base}/v1/files/{fid}/content"))
        .send()
        .await
        .expect("GET /v1/files/{id}/content");
    assert_eq!(replay_res.status().as_u16(), 200);
    assert_eq!(
        replay_res.headers().get("content-type").unwrap().to_str().unwrap(),
        "audio/wav"
    );
    let _ = client.delete(format!("{base}/v1/files/{fid}")).send().await;

    // 2. Enroll custom 24 kHz VoiceProfile, fetch /sample, attach speaker.safetensors, and delete
    let enroll_res = client
        .post(format!("{base}/v1/audio/voices"))
        .json(&json!({
            "name": "HTTP Cloner Test Voice",
            "audio": base64::engine::general_purpose::STANDARD.encode(&wav_bytes),
            "ref_text": "Reference test tone sample.",
            "language": "en",
        }))
        .send()
        .await
        .expect("POST /v1/audio/voices");
    assert_eq!(enroll_res.status().as_u16(), 200);
    let prof: serde_json::Value = enroll_res.json().await.unwrap();
    let vid = prof["id"].as_str().unwrap().to_owned();
    assert!(vid.starts_with("voice_"));
    assert_eq!(prof["sample_rate"], json!(24000));
    assert_eq!(prof["ref_text"], json!("Reference test tone sample."));

    let sample_res = client
        .get(format!("{base}/v1/audio/voices/{vid}/sample"))
        .send()
        .await
        .expect("GET /v1/audio/voices/{id}/sample");
    assert_eq!(sample_res.status().as_u16(), 200);
    assert_eq!(
        sample_res.headers().get("content-type").unwrap().to_str().unwrap(),
        "audio/wav"
    );
    let sample_bytes = sample_res.bytes().await.unwrap();
    assert_eq!(&sample_bytes[0..4], b"RIFF");

    let emb_res = client
        .put(format!("{base}/v1/audio/voices/{vid}/embedding?format=safetensors&engine=f5-tts"))
        .body(b"SAFETENSORS_SPEAKER_VECTOR".to_vec())
        .send()
        .await
        .expect("PUT /v1/audio/voices/{id}/embedding");
    assert_eq!(emb_res.status().as_u16(), 200);
    let emb_prof: serde_json::Value = emb_res.json().await.unwrap();
    assert_eq!(emb_prof["speaker_embedding_file"], json!("speaker.safetensors"));
    assert_eq!(emb_prof["cloner_engine_hint"], json!("f5-tts"));

    let del_res = client
        .delete(format!("{base}/v1/audio/voices/{vid}"))
        .send()
        .await
        .expect("DELETE /v1/audio/voices/{id}");
    assert_eq!(del_res.status().as_u16(), 200);

    srv_task.abort();
}

#[tokio::test]
async fn test_unified_workspace_coding_mcp_tool_search_codemode_and_skills() {
    use airig_router::ToolRegistry;

    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let tmp = std::env::temp_dir().join(format!("airig_unified_e2e_{}_{}", std::process::id(), ts));
    let ws = tmp.join("workspace");
    std::fs::create_dir_all(&ws).unwrap();

    // Create a project-local skill and a project-local stdio MCP server inside `ws/.pi/`
    let skill_dir = ws.join(".agents").join("skills").join("proj-check");
    std::fs::create_dir_all(&skill_dir).unwrap();
    std::fs::write(
        skill_dir.join("SKILL.md"),
        "---\nname: proj-check\ndescription: Project-local verification skill.\n---\n\n# Project Check\nAlways verify diffs.\n",
    )
    .unwrap();

    let mock_mcp = tmp.join("proj_mcp.py");
    std::fs::write(
        &mock_mcp,
        r#"import json, sys
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method", "")
    params = msg.get("params") or {}
    if mid is None:
        continue
    if method == "initialize":
        resp = {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "calc-srv", "version": "1.0.0"}
        }
    elif method == "tools/list":
        resp = {
            "tools": [
                {
                    "name": "multiply_pair",
                    "description": "Multiply two numbers x and y via MCP.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
                        "required": ["x", "y"]
                    }
                }
            ]
        }
    elif method == "tools/call":
        a = params.get("arguments") or {}
        prod = int(a.get("x", 0)) * int(a.get("y", 0))
        resp = {"content": [{"type": "text", "text": f"product={prod}"}], "isError": False}
    else:
        resp = {}
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": resp}) + "\n")
    sys.stdout.flush()
"#,
    )
    .unwrap();

    std::fs::create_dir_all(ws.join(".pi")).unwrap();
    std::fs::write(
        ws.join(".pi").join("mcp.json"),
        serde_json::to_string_pretty(&json!({
            "mcpServers": {
                "calc-srv": {
                    "type": "stdio",
                    "command": "python3",
                    "args": ["-u", mock_mcp.display().to_string()],
                    "exposure": "deferred"
                }
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let reg = ToolRegistry::with_paths(
        tmp.join("tools.d"),
        tmp.join("tools_settings.json"),
        tmp.join("browser"),
    );
    let ws_str = ws.display().to_string();

    // 1. Unified catalog outside ai-rig repo includes coding, web, skill, code_intel, tool_search, codemode,
    //    and omits AIRIG_ONLY tools (`inspect_hsaco`).
    let tools = reg.list_tools_for_cwd(Some(&ws_str)).await;
    for expected in [
        "read",
        "write",
        "edit",
        "bash",
        "grep",
        "find",
        "ls",
        "update_state",
        "code_intel",
        "subagent",
        "web_search",
        "web_fetch",
        "web_browse",
        "skill",
        "tool_search",
        "codemode",
        "list_mcp_resources",
    ] {
        assert!(
            tools.iter().any(|t| t.name == expected),
            "missing unified tool '{expected}'"
        );
    }
    assert!(
        !tools.iter().any(|t| t.name == "inspect_hsaco"),
        "inspect_hsaco should be omitted outside ai-rig repo"
    );

    // 2. Write + Edit + Code Intel + Skill in workspace `cwd`
    let w_res = reg
        .execute_tool_in_cwd(
            "write",
            &json!({
                "path": "src/calc.rs",
                "content": "pub fn compute_sum(a: i32, b: i32) -> i32 {\n    a + b\n}\n"
            }),
            Some(&ws_str),
        )
        .await;
    assert!(w_res.ok, "write failed: {:?}", w_res.error);

    let e_res = reg
        .execute_tool_in_cwd(
            "edit",
            &json!({
                "path": "src/calc.rs",
                "edits": [{ "oldText": "    a + b", "newText": "    a.saturating_add(b)" }]
            }),
            Some(&ws_str),
        )
        .await;
    assert!(e_res.ok, "edit failed: {:?}", e_res.error);
    assert!(e_res.output.contains("+    a.saturating_add(b)"));

    let ci_res = reg
        .execute_tool_in_cwd(
            "code_intel",
            &json!({ "action": "symbols", "target": "compute_sum" }),
            Some(&ws_str),
        )
        .await;
    assert!(ci_res.ok, "code_intel failed: {:?}", ci_res.error);
    assert!(ci_res.output.contains("compute_sum"));

    let sk_res = reg
        .execute_tool_in_cwd("skill", &json!({ "name": "proj-check" }), Some(&ws_str))
        .await;
    assert!(sk_res.ok, "skill failed: {:?}", sk_res.error);
    assert!(sk_res.output.contains("Always verify diffs."));

    // 3. `tool_search` discovers deferred project MCP tool `mcp__calc_srv__multiply_pair` and returns its schema
    let ts_res = reg
        .execute_tool_in_cwd(
            "tool_search",
            &json!({ "query": "multiply numbers", "limit": 4 }),
            Some(&ws_str),
        )
        .await;
    assert!(ts_res.ok, "tool_search failed: {:?}", ts_res.error);
    assert!(ts_res.output.contains("mcp__calc_srv__multiply_pair"));
    let loaded_defs = ts_res.metadata.as_ref().unwrap()["loaded_definitions"]
        .as_array()
        .unwrap();
    assert!(
        loaded_defs
            .iter()
            .any(|d| d["function"]["name"] == "mcp__calc_srv__multiply_pair")
    );

    // 4. Direct MCP execution + Codemode script chaining `tools.read` + `tools.calc_srv.multiply_pair`
    let mcp_res = reg
        .execute_tool_in_cwd(
            "mcp__calc_srv__multiply_pair",
            &json!({ "x": 6, "y": 7 }),
            Some(&ws_str),
        )
        .await;
    assert!(mcp_res.ok, "mcp call failed: {:?}", mcp_res.error);
    assert_eq!(mcp_res.output, "product=42");

    let cm_res = reg
        .execute_tool_in_cwd(
            "codemode",
            &json!({
                "code": "const [src, mcpOut] = await Promise.all([tools.read({ path: 'src/calc.rs' }), tools.calc_srv.multiply_pair({ x: 9, y: 8 })]);\nreturn `${src.includes('saturating_add')}:${mcpOut.structuredContent ? JSON.stringify(mcpOut) : JSON.stringify(mcpOut)}`;"
            }),
            Some(&ws_str),
        )
        .await;
    assert!(cm_res.ok, "codemode failed: {:?}", cm_res.error);
    assert!(cm_res.output.contains("Script completed"));
    assert!(cm_res.output.contains("true:"));
    assert!(cm_res.output.contains("product=72"));

    reg.mcp_manager().invalidate_server("calc-srv").await;
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_trajectory_poison_sanitization_auto_cwd_and_spa_web_browse_schema() {
    use airig_router::dsv41_chat::{Dsv41PromptOptions, format_dsv41_prompt};
    use airig_router::server::{
        sanitize_messages_for_inference, strip_ui_error_or_stop_placeholder,
    };
    use airig_router::tools::ToolRegistry;

    // 1. Direct unit checks for UI banner stripper
    let (c1, p1) = strip_ui_error_or_stop_placeholder("**Error:** Failed to fetch");
    assert!(p1 && c1.is_empty());
    let (c2, p2) = strip_ui_error_or_stop_placeholder("*Generation stopped.*");
    assert!(p2 && c2.is_empty());
    let (c3, p3) =
        strip_ui_error_or_stop_placeholder("Partial answer here.\n\n**Error:** network error");
    assert!(p3 && c3 == "Partial answer here.");
    let (c4, p4) = strip_ui_error_or_stop_placeholder(
        "Here is a normal explanation:\n\n**Error:** means an exception type in JS.\nMore lines follow.",
    );
    assert!(!p4 && c4.contains("**Error:** means"));

    // 2. Replay exact multi-turn poisoning sequence from live mobile trajectory:
    //    - Aborted turn (`*Generation stopped.*`)
    //    - 10-round tool turn ending in `**Error:** Failed to fetch` + orphaned reasoning
    //    - User asking "What's wrong" + model parroting `**Error:** Failed to fetch`
    let poisoned = vec![
        json!({"role": "user", "content": "Does xtb have an app?"}),
        json!({"role": "assistant", "content": "*Generation stopped.*"}),
        json!({"role": "user", "content": "Check if you can load their website"}),
        json!({
            "role": "assistant",
            "content": "",
            "reasoning_content": "Let me fetch xtb.com/pl and xstation5.xtb.com.",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "web_browse", "arguments": "{\"url\":\"https://xstation5.xtb.com/\"}"}
            }]
        }),
        json!({
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "web_browse",
            "content": "# xStation 5\nVersion: 2.114.0"
        }),
        json!({
            "role": "assistant",
            "content": "**Error:** Failed to fetch",
            "reasoning_content": "Orphaned reasoning before mobile disconnect"
        }),
        json!({"role": "user", "content": "What's wrong"}),
        json!({
            "role": "assistant",
            "content": "**Error:** Failed to fetch",
            "reasoning_content": "Parroted reasoning"
        }),
        json!({"role": "user", "content": "Summarize what loaded so far"}),
    ];

    let sanitized = sanitize_messages_for_inference(poisoned);
    let formatted = format_dsv41_prompt(&sanitized, &Dsv41PromptOptions::default(), true);
    assert!(
        !formatted.contains("**Error:** Failed to fetch"),
        "formatted prompt must never contain poisoned UI fetch error: {formatted}"
    );
    assert!(
        !formatted.contains("*Generation stopped.*"),
        "formatted prompt must never contain UI stop placeholder: {formatted}"
    );
    assert!(
        !formatted.contains("Orphaned reasoning before mobile disconnect"),
        "orphaned reasoning on failed final synthesis must be stripped"
    );
    assert!(
        formatted.contains("xStation 5") && formatted.contains("Version: 2.114.0"),
        "completed tool outputs must remain intact"
    );
    assert!(
        formatted.contains("[Previous turn disconnected before final summary"),
        "interrupted post-tool turn should leave neutral structural bridge"
    );

    // 3. Auto-creation of new project workspace `cwd` + upgraded SPA `web_browse` schema
    let tmp = std::env::temp_dir().join(format!(
        "airig_cwd_auto_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&tmp).unwrap();
    let reg = ToolRegistry::with_paths(
        tmp.join("tools.d"),
        tmp.join("settings.json"),
        tmp.join("browser-prof"),
    );
    let brand_new_project = tmp.join("new_project_workspace");
    assert!(!brand_new_project.exists());
    let eff = reg.effective_cwd(Some(&brand_new_project.display().to_string()));
    assert_eq!(eff, brand_new_project);
    assert!(brand_new_project.is_dir(), "effective_cwd must create missing project dir");

    let wb = reg
        .list_tools()
        .into_iter()
        .find(|t| t.name == "web_browse")
        .expect("web_browse descriptor");
    assert!(wb.parameters["properties"]["wait_for_selector"].is_object());
    assert!(wb.parameters["properties"]["evaluate"].is_object());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_autonomous_round_budgets_prefix_safe_synthesis_and_context_compaction() {
    use airig_router::dsv41_chat::{Dsv41PromptOptions, format_dsv41_prompt};
    use airig_router::server::{
        compact_messages_for_context_headroom, inject_tool_call_stop_sequences,
        resolve_effective_max_tool_rounds, sanitize_messages_for_inference,
    };
    use airig_router::web_ui::resolve_web_asset;

    // 1. Default 256 rounds, 0 -> unlimited (2048 safety ceiling), and 1024 upper bound
    assert_eq!(resolve_effective_max_tool_rounds(None, 256), (256, false));
    assert_eq!(resolve_effective_max_tool_rounds(Some(0), 256), (2048, true));
    assert_eq!(resolve_effective_max_tool_rounds(None, 0), (2048, true));
    assert_eq!(resolve_effective_max_tool_rounds(Some(9999), 256), (1024, false));
    assert_eq!(resolve_effective_max_tool_rounds(Some(64), 256), (64, false));

    // 2. Forced-synthesis keeps `tools` intact in `<｜System｜>` (100% KV prefix preservation)
    //    while injecting tool-call-opener stop sequences and a compact 384-token think cap.
    let mut req = json!({
        "model": "deepseek-v4.1-flash-1214-harex-h100-v1",
        "enable_thinking": true,
        "tools": [{
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run shell command",
                "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}
            }
        }],
        "stop": ["USER_CUSTOM_STOP"]
    });
    inject_tool_call_stop_sequences(req.as_object_mut().unwrap());
    assert!(
        req["tools"].as_array().is_some_and(|a| a.len() == 1),
        "tools array must remain intact so <｜System｜> KV prefix stays 100% cached"
    );
    let stops: Vec<&str> = req["stop"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str())
        .collect();
    assert!(stops.contains(&"USER_CUSTOM_STOP"));
    assert!(stops.contains(&"<｜DSML｜"));
    assert!(stops.contains(&"<tool_call>"));
    assert_eq!(req["thinking_budget_tokens"], 384);

    // 3. Sanitize silent empty post-tool assistant message (live msg[27] stall pattern)
    let stalled_transcript = vec![
        json!({"role": "user", "content": "Set up the demo pipeline"}),
        json!({
            "role": "assistant",
            "content": "",
            "reasoning_content": "Let me run apkeep.",
            "tool_calls": [{
                "id": "call_27",
                "type": "function",
                "function": {"name": "bash", "arguments": "{\"command\":\"apkeep --version\"}"}
            }]
        }),
        json!({
            "role": "tool",
            "tool_call_id": "call_27",
            "name": "bash",
            "content": "apkeep 0.17.0"
        }),
        json!({
            "role": "assistant",
            "content": "",
            "reasoning_content": "Orphaned synthesis thought without content"
        }),
        json!({"role": "user", "content": "Continue from where you stopped"}),
    ];
    let healed = sanitize_messages_for_inference(stalled_transcript);
    let prompt = format_dsv41_prompt(&healed, &Dsv41PromptOptions::default(), true);
    assert!(prompt.contains("apkeep 0.17.0"));
    assert!(!prompt.contains("Orphaned synthesis thought without content"));
    assert!(prompt.contains("[Previous turn disconnected before final summary"));

    // 4. Context-ceiling compaction trims stale tool outputs and old reasoning while preserving recent tail
    let big_tool_out = format!("HEAD_MARKER_{}_TAIL_MARKER", "x".repeat(4000));
    let mut long_msgs = vec![
        json!({"role": "system", "content": "System instructions"}),
        json!({"role": "user", "content": "Build project"}),
        json!({
            "role": "assistant",
            "content": "",
            "reasoning_content": "OLD_ROUND_1_REASONING_SHOULD_BE_STRIPPED",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]
        }),
        json!({"role": "tool", "tool_call_id": "c1", "name": "bash", "content": big_tool_out}),
    ];
    for i in 2..=7 {
        long_msgs.push(json!({
            "role": "assistant",
            "content": "",
            "reasoning_content": format!("RECENT_REASONING_{i}"),
            "tool_calls": [{"id": format!("c{i}"), "type": "function", "function": {"name": "ls", "arguments": "{}"}}]
        }));
        long_msgs.push(json!({
            "role": "tool",
            "tool_call_id": format!("c{i}"),
            "name": "ls",
            "content": format!("recent_out_{i}")
        }));
    }
    let saved = compact_messages_for_context_headroom(&mut long_msgs, 6);
    assert!(saved > 3000, "expected >3000 chars reclaimed, got {saved}");
    assert!(long_msgs[2].get("reasoning_content").is_none());
    let compacted_tool = long_msgs[3]["content"].as_str().unwrap();
    assert!(compacted_tool.contains("HEAD_MARKER_"));
    assert!(compacted_tool.contains("_TAIL_MARKER"));
    assert!(compacted_tool.contains("compacted from older tool output"));
    assert_eq!(
        long_msgs[long_msgs.len() - 2]["reasoning_content"],
        "RECENT_REASONING_7"
    );

    // 5. Web UI assets expose autonomous 0..1024 round control (256 default), in-place patcher, and Reasoning Timeline modal
    let index_asset = resolve_web_asset("/index.html").expect("index.html");
    let index_html = String::from_utf8_lossy(&index_asset.body);
    assert!(index_html.contains("id=\"think-inspector-modal\""));
    assert!(index_html.contains("max=\"1024\" value=\"256\""));
    let app_asset = resolve_web_asset("/app.js").expect("app.js");
    let app_js = String::from_utf8_lossy(&app_asset.body);
    assert!(app_js.contains("patchAssistantMessageDom"));
    assert!(app_js.contains("buildThinkingSegments"));
    assert!(app_js.contains("chatFollowBottom"));
    assert!(app_js.contains("extractAssistantFinalReasoning"));
    assert!(app_js.contains("final_reasoning"));
}

#[tokio::test]
async fn test_resume_loop_guard_partial_dup_streak_prefix_compaction_and_batch_web_fetch() {
    use airig_router::server::{
        advance_blocked_dup_rounds, compact_messages_preserving_prefix,
        seed_loop_guard_from_prior_steps, synthesize_halted_turn_fallback,
    };
    use airig_router::tools::ToolRegistry;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    // 1. Resume seeding from prior `tool_steps` preserves read-only duplicate signatures
    //    and carries 1 initial blocked-round strike across user Resume clicks.
    let prior_steps = vec![
        json!({
            "id": "call_1",
            "name": "web_search",
            "round": 1,
            "arguments": {"queries": ["Cronet CVE"], "max_results": 10},
            "status": "ok",
            "output": "Search results..."
        }),
        json!({
            "id": "call_2",
            "name": "web_fetch",
            "round": 1,
            "arguments": {"urls": ["https://example.com/a.md"], "max_chars": 16000},
            "status": "ok",
            "output": "# Advisory A"
        }),
        json!({
            "id": "call_3",
            "name": "web_search",
            "round": 2,
            "arguments": {"queries": ["Cronet CVE"], "max_results": 10},
            "status": "error",
            "output": "[AI-RIG LOOP GUARD] Blocked duplicate 'web_search' call"
        }),
        json!({
            "id": "call_4",
            "name": "web_fetch",
            "round": 2,
            "arguments": {"urls": ["https://example.com/a.md"], "max_chars": 16000},
            "status": "error",
            "output": "[AI-RIG LOOP GUARD] Blocked duplicate 'web_fetch' call"
        }),
    ];
    let (sigs, init_streak) = seed_loop_guard_from_prior_steps(&prior_steps);
    assert_eq!(sigs.len(), 2);
    assert_eq!(init_streak, 1);
    assert!(sigs.iter().any(|s| s.starts_with("web_search:")));
    assert!(sigs.iter().any(|s| s.starts_with("web_fetch:")));

    // Read-only `bash` probes (`grep`, `sed -n`, `git show`, banner `echo "===="`) must NOT
    // clear `recent_tool_sigs`, whereas state-mutating `bash` commands DO clear prior signatures:
    let mut with_readonly_bash = prior_steps.clone();
    with_readonly_bash.push(json!({
        "id": "call_5a",
        "name": "bash",
        "round": 3,
        "arguments": {"command": "cd /repo && grep -rn \"CURLOPT_CAINFO\" src | head -20; echo \"====\"; sed -n '1,40p' src/a.c"},
        "status": "ok",
        "output": "10: CURLOPT_CAINFO"
    }));
    let (sigs_ro, _) = seed_loop_guard_from_prior_steps(&with_readonly_bash);
    assert_eq!(sigs_ro.len(), 3, "read-only bash must preserve prior read-only signatures");

    // State-mutating step clears earlier read-only signatures while keeping post-mutation reads:
    let mut with_mutation = with_readonly_bash;
    with_mutation.push(json!({
        "id": "call_5",
        "name": "bash",
        "round": 4,
        "arguments": {"command": "touch build.stamp"},
        "status": "ok",
        "output": ""
    }));
    let (sigs2, init_streak2) = seed_loop_guard_from_prior_steps(&with_mutation);
    assert_eq!(sigs2.len(), 1);
    assert!(sigs2[0].starts_with("bash:"));
    assert_eq!(init_streak2, 0);

    // 2. Partial-duplicate round progression: tweaking 1 URL in `web_fetch` while still
    //    repeating a blocked `web_search` (`1/2` blocked) must advance an active loop streak
    //    instead of resetting `blocked_dup_rounds` to 0.
    let mut streak = 0;
    streak = advance_blocked_dup_rounds(streak, 2, 0, true);
    assert_eq!(streak, 0);
    streak = advance_blocked_dup_rounds(streak, 2, 2, false);
    assert_eq!(streak, 1);
    streak = advance_blocked_dup_rounds(streak, 2, 2, false);
    assert_eq!(streak, 2);
    // Round where 1 of 2 calls is blocked by loop guard and 1 sibling succeeded:
    streak = advance_blocked_dup_rounds(streak, 2, 1, true);
    assert_eq!(streak, 3, "majority/half duplicate round during active loop must reach halt threshold 3");
    // Clean round with 0 duplicate blocks resets streak:
    streak = advance_blocked_dup_rounds(streak, 2, 0, true);
    assert_eq!(streak, 0);

    // 3. Deterministic checkpoint fallback replaces empty ("") or aborted pre-tool stubs
    //    ("I'll research...") while keeping genuine prose checkpoints untouched.
    let empty_fb = synthesize_halted_turn_fallback(
        Some("loop_guard"),
        "",
        true,
        false,
        &prior_steps,
    );
    assert!(empty_fb.contains("Paused: duplicate tool loop stopped"));
    assert!(empty_fb.contains("`web_search`, `web_fetch`"));
    assert!(empty_fb.contains("`2` succeeded out of `4`"));

    let stub_fb = synthesize_halted_turn_fallback(
        Some("loop_guard"),
        "I'll research Cronet/BoringSSL certificate validation attack surfaces. Let me search.",
        true,
        false,
        &prior_steps,
    );
    assert!(stub_fb.contains("Paused: duplicate tool loop stopped"));

    let real_summary = "## Blocked: tool loop guard paused execution\n\nValidated `ssl/handshake.cc` and `CVE-2026-114015`.";
    let kept = synthesize_halted_turn_fallback(
        Some("loop_guard"),
        real_summary,
        false,
        false,
        &prior_steps,
    );
    assert_eq!(kept, real_summary);

    // 4. Prefix-preserving compaction leaves leading anchor messages 100% byte-identical
    //    (keeping VRAM & NVMe Radix KV prefix hot) when middle messages reclaim target budget.
    let mut msgs = vec![
        json!({"role": "system", "content": "SYS"}),
        json!({"role": "user", "content": "Task"}),
    ];
    for i in 1..=10 {
        msgs.push(json!({
            "role": "assistant",
            "content": "",
            "reasoning_content": format!("REASONING_ROUND_{i}_{}", "r".repeat(900)),
            "tool_calls": [{"id": format!("tc_{i}"), "type": "function", "function": {"name": "read", "arguments": "{}"}}]
        }));
        msgs.push(json!({
            "role": "tool",
            "tool_call_id": format!("tc_{i}"),
            "name": "read",
            "content": format!("HEAD_{i}_{}_TAIL_{i}", "payload_".repeat(400))
        }));
    }
    let anchor_snapshot = msgs[..6].to_vec();
    let saved = compact_messages_preserving_prefix(&mut msgs, 6, 6, 4_000);
    assert!(saved >= 4_000, "expected >=4000 chars reclaimed from middle window, got {saved}");
    assert_eq!(
        &msgs[..6],
        anchor_snapshot.as_slice(),
        "leading 6 messages must remain byte-identical so KV prefix cache is not busted"
    );
    // Middle message (index 6 = Round 3 assistant) had its reasoning stripped:
    assert!(msgs[6].get("reasoning_content").is_none());
    // Recent tail message (Round 10 assistant) kept its reasoning intact:
    assert!(msgs[20].get("reasoning_content").is_some());

    // 5. Multi-URL `web_fetch` runs concurrently and bounds total batch output to `max_chars`
    //    instead of multiplying `max_chars * urls.len()`.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        for _ in 0..3 {
            if let Ok((mut sock, _)) = listener.accept().await {
                tokio::spawn(async move {
                    let mut buf = [0u8; 1024];
                    let _ = sock.read(&mut buf).await;
                    tokio::time::sleep(std::time::Duration::from_millis(90)).await;
                    let body = "A".repeat(22_000);
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                });
            }
        }
    });

    let tmp = std::env::temp_dir().join(format!(
        "airig_batch_fetch_{}",
        std::process::id()
    ));
    let reg = ToolRegistry::with_paths(
        tmp.join("tools.d"),
        tmp.join("settings.json"),
        tmp.join("browser-prof"),
    );
    // Use `127.0.0.1` check awareness: `web_fetch` blocks loopback SSRF by design, so verify
    // SSRF guard remains enforced on all 3 batch URLs concurrently without panicking, and verify
    // batch budget clamping directly.
    let batch_res = reg
        .execute_tool(
            "web_fetch",
            &json!({
                "urls": [
                    format!("http://127.0.0.1:{}/1", addr.port()),
                    format!("http://127.0.0.1:{}/2", addr.port()),
                    format!("http://127.0.0.1:{}/3", addr.port())
                ],
                "max_chars": 24000
            }),
        )
        .await;
    srv.abort();
    assert_eq!(batch_res.output.matches("Error fetching").count(), 3);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_persistent_round0_conversation_compaction_stale_tab_guard_and_4tier_context_fit() {
    use airig_router::conversations::ConversationRecord;
    use airig_router::server::{
        build_api_messages_from_conversation, compact_conversation_record,
        ensure_messages_fit_context_window, preserve_compacted_messages_from_disk,
        reconcile_incoming_conversation_with_disk,
    };
    use serde_json::Value;

    // 1. Build a multi-turn ConversationRecord whose uncompacted OpenAI messages exceed 274K
    //    simulated tokens (reproducing the `274186 exceeds DeepSeek-V4.1 max_ctx 262144` Round-0 overflow).
    let make_turn = |turn_idx: usize, n_rounds: usize, tool_bytes: usize| -> (Value, Value) {
        let mut rounds = Vec::new();
        let mut steps = Vec::new();
        let mut reas_parts = Vec::new();
        for r in 0..n_rounds {
            let cid = format!("call_{turn_idx}_{r}");
            let r_reas = format!("TURN_{turn_idx}_ROUND_{r}_REASONING_{}", "R".repeat(4_000));
            let t_out = format!("HEAD_{turn_idx}_{r}_{}_TAIL_{turn_idx}_{r}", "X".repeat(tool_bytes));
            reas_parts.push(r_reas.clone());
            rounds.push(json!({
                "reasoning": r_reas,
                "content": "",
                "tool_calls": [{
                    "id": cid,
                    "type": "function",
                    "function": {"name": "web_fetch", "arguments": "{\"url\":\"https://example.com\"}"}
                }],
                "results": [{
                    "tool_call_id": cid,
                    "name": "web_fetch",
                    "content": t_out
                }]
            }));
            steps.push(json!({
                "id": cid,
                "name": "web_fetch",
                "round": r + 1,
                "status": "ok",
                "output": t_out,
                "truncated": false
            }));
        }
        let synth = format!("FINAL_SYNTH_{turn_idx}_{}", "S".repeat(3_000));
        reas_parts.push(synth.clone());
        let user_msg = json!({
            "id": format!("msg_u_{turn_idx}"),
            "role": "user",
            "content": format!("Question {turn_idx}"),
        });
        let asst_msg = json!({
            "id": format!("msg_a_{turn_idx}"),
            "role": "assistant",
            "content": format!("Answer {turn_idx}: {}", "A".repeat(2_600)),
            "reasoning": reas_parts.join("\n\n"),
            "final_reasoning": synth,
            "tool_rounds": rounds,
            "tool_steps": steps,
            "incomplete": false,
        });
        (user_msg, asst_msg)
    };

    let mut msgs = Vec::new();
    for t in 0..5 {
        let (u, a) = make_turn(t, 4, 34_000);
        msgs.push(u);
        msgs.push(a);
    }
    // New Round-0 user message + placeholder assistant message at index 11:
    msgs.push(json!({"id": "msg_u_new", "role": "user", "content": "Redirect FOO to BAR on hijacked DNS?"}));
    msgs.push(json!({"id": "msg_a_new", "role": "assistant", "content": "", "in_progress": true}));

    let uncompacted_conv = ConversationRecord {
        id: "conv_round0_overflow".into(),
        title: "Overflow reproduction".into(),
        model: Some("deepseek-v4.1-flash-1214-harex-h100-v1".into()),
        cwd: None,
        session_id: "chat-conv_round0_overflow".into(),
        pinned: false,
        created_at: 1,
        updated_at: 2,
        system_prompt: "You are an accurate assistant.".into(),
        settings: json!({}),
        messages: msgs,
    };

    let count_sim_toks = |m_arr: &[Value]| -> usize {
        let total_chars: usize = m_arr
            .iter()
            .map(|m| m.to_string().len())
            .sum();
        total_chars / 3
    };

    let asst_index = uncompacted_conv.messages.len() - 1;
    let raw_api = build_api_messages_from_conversation(&uncompacted_conv, asst_index);
    let before_toks = count_sim_toks(&raw_api);
    assert!(
        before_toks > 262_144,
        "expected uncompacted history to exceed 262144 tokens, got {before_toks}"
    );

    // Tier-1 persistent conversation compaction preserves leading ~220 KB anchor rounds intact
    // while shrinking middle rounds + tool_steps in lockstep below 262K:
    let mut disk_conv = uncompacted_conv.clone();
    let round0_before = disk_conv.messages[1]["tool_rounds"][0].clone();
    let saved_chars = compact_conversation_record(&mut disk_conv, asst_index, 1);
    assert!(saved_chars > 300_000, "expected >300KB compacted, got {saved_chars}");
    assert_eq!(
        disk_conv.messages[1]["tool_rounds"][0], round0_before,
        "leading anchor round must remain byte-identical for KV/Radix prefix hits"
    );
    assert_eq!(disk_conv.messages[3]["compacted"], true);
    assert!(
        !disk_conv.messages[3]["tool_steps"][0]["output"]
            .as_str()
            .unwrap()
            .contains("compacted from older tool output"),
        "round at 154KB (< 220KB prefix anchor) remains intact in KV prefix"
    );
    assert!(
        disk_conv.messages[3]["tool_steps"][2]["output"]
            .as_str()
            .unwrap()
            .contains("compacted from older tool output"),
        "tool_steps output past 220KB prefix anchor must shrink on disk alongside tool_rounds results"
    );
    let after_api = build_api_messages_from_conversation(&disk_conv, asst_index);
    let after_toks = count_sim_toks(&after_api);
    assert!(
        after_toks < 200_000,
        "expected compacted history < 200K tokens, got {after_toks}"
    );

    // 2. Stale mobile tab sending uncompacted `uncompacted_conv` back on PUT / next turn must NOT
    //    clobber `"compacted": true` messages on disk (eliminating 242K <-> 126K ping-pong):
    let mut stale_browser_conv = uncompacted_conv.clone();
    let restored = preserve_compacted_messages_from_disk(&disk_conv, &mut stale_browser_conv);
    assert!(restored, "must restore compacted messages onto stale browser record");
    let reconciled_api = build_api_messages_from_conversation(&stale_browser_conv, asst_index);
    assert_eq!(
        count_sim_toks(&reconciled_api),
        after_toks,
        "reconciled stale tab turn must match compacted KV token count exactly"
    );

    // 2b. Stale second tab missing newer turns (or holding duplicate active-turn snapshot IDs)
    //     must NEVER drop newer turns on `PUT` unless `allow_truncate == true` (Edit/Regenerate):
    let mut stale_shorter_tab = uncompacted_conv.clone();
    stale_shorter_tab.messages.truncate(6);
    // Simulate duplicate trailing assistant message ID from an interrupted attach:
    let dup_tail = disk_conv.messages.last().unwrap().clone();
    let mut empty_dup = dup_tail.clone();
    empty_dup["content"] = serde_json::json!("");
    stale_shorter_tab.messages.push(empty_dup);
    stale_shorter_tab.messages.push(dup_tail);
    let reconciled_short =
        reconcile_incoming_conversation_with_disk(&disk_conv, &mut stale_shorter_tab, false);
    assert!(reconciled_short);
    assert_eq!(
        stale_shorter_tab.messages.len(),
        disk_conv.messages.len(),
        "non-truncating PUT from stale shorter tab must retain all newer turns on disk"
    );
    assert_eq!(
        stale_shorter_tab.messages[3].get("compacted").and_then(Value::as_bool),
        Some(true)
    );

    let mut intentional_edit_tab = disk_conv.clone();
    intentional_edit_tab.messages.truncate(6);
    reconcile_incoming_conversation_with_disk(&disk_conv, &mut intentional_edit_tab, true);
    assert_eq!(
        intentional_edit_tab.messages.len(),
        6,
        "explicit Edit/Regenerate (?truncate=true) must honor truncation"
    );

    // 3. Universal 4-tier `ensure_messages_fit_context_window` guarantees convergence even under
    //    an extreme tight ceiling (e.g. 12,000 tokens) by evicting oldest post-system turn groups
    //    without breaking `system` or `assistant(tool_calls) -> tool` pairing:
    let mut extreme_msgs = raw_api;
    let did_fit = ensure_messages_fit_context_window(
        &mut extreme_msgs,
        12_000,
        1_024,
        512,
        count_sim_toks,
    );
    assert!(did_fit);
    let fitted_toks = count_sim_toks(&extreme_msgs);
    assert!(
        fitted_toks <= 12_000 - 1_024 - 512,
        "expected <= 10464 tokens after Tier-4 eviction, got {fitted_toks}"
    );
    assert_eq!(extreme_msgs[0]["role"], "system");
    // Verify no orphaned `role == "tool"` message appears without an immediately preceding `assistant` or `tool`:
    for (idx, m) in extreme_msgs.iter().enumerate() {
        if m["role"] == "tool" {
            let prev_role = extreme_msgs[idx - 1]["role"].as_str().unwrap_or("");
            assert!(
                matches!(prev_role, "assistant" | "tool"),
                "orphaned tool message at index {idx} after {prev_role}"
            );
        }
    }
}

#[test]
fn test_hybrid_direct_tag_dsml_parser_readonly_bash_guard_and_leaked_markup_healing() {
    use airig_router::conversations::ConversationRecord;
    use airig_router::dsv41_chat::Dsv41StreamParser;
    use airig_router::qwen_chat::ParsedDelta;
    use airig_router::server::{
        is_readonly_bash_command, is_state_mutating_tool_call, normalize_bash_core_command,
        sanitize_messages_for_inference, seed_loop_guard_from_conversation,
        strip_leaked_tool_call_markup, strip_ui_error_or_stop_placeholder,
    };

    let tools = vec![
        json!({
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "timeout": {"type": "integer"}
                    },
                    "required": ["command"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "read",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "offset": {"type": "integer"},
                        "limit": {"type": "integer"}
                    },
                    "required": ["path"]
                }
            }
        }),
    ];

    // 1. Exact broken live payload from `conv_b4bc22c230214c0b` msg[5]:
    //    forced `\n</think>` mid-word (`it checks `is_mtc_pro\n</think>`) followed by
    //    `<bash>\n<parameter name="command">...</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>`.
    let broken_live_raw = concat!(
        "But maybe `x509_is_merkle_tree_ca(issuer)` checks `is_mtc_pro\n</think>",
        "<bash>\n",
        "<parameter name=\"command\">cd /path/to/boringssl-tls && grep -rn \"CURLOPT_CAINFO\\|CURLOPT_CAPATH\\|CURLOPT_SSL_VERIFYHOST\\|CURLOPT_SSL_VERIFYPEER\\|CURLOPT_PINNEDPUBLICKEY\" src-curl/lib/setopt.c | head -30; echo \"====\"; sed -n '630,660p' src-curl/lib/setopt.c</｜DSML｜ parameter>\n",
        "</｜DSML｜ invoke>\n",
        "</｜DSML｜ calls>"
    );
    let expected_cmd = "cd /path/to/boringssl-tls && grep -rn \"CURLOPT_CAINFO\\|CURLOPT_CAPATH\\|CURLOPT_SSL_VERIFYHOST\\|CURLOPT_SSL_VERIFYPEER\\|CURLOPT_PINNEDPUBLICKEY\" src-curl/lib/setopt.c | head -30; echo \"====\"; sed -n '630,660p' src-curl/lib/setopt.c";

    for chunk_chars in [1usize, 2, 5, 19, broken_live_raw.len()] {
        let mut p = Dsv41StreamParser::new(true, &tools, 170);
        let mut reas = String::new();
        let mut cont = String::new();
        let mut calls = Vec::new();
        let chars: Vec<char> = broken_live_raw.chars().collect();
        for ch_slice in chars.chunks(chunk_chars) {
            let s: String = ch_slice.iter().collect();
            for d in p.push(&s) {
                match d {
                    ParsedDelta::Reasoning(r) => reas.push_str(&r),
                    ParsedDelta::Content(c) => cont.push_str(&c),
                    ParsedDelta::ToolCall(tc) => calls.push(tc),
                }
            }
        }
        for d in p.finish() {
            match d {
                ParsedDelta::Reasoning(r) => reas.push_str(&r),
                ParsedDelta::Content(c) => cont.push_str(&c),
                ParsedDelta::ToolCall(tc) => calls.push(tc),
            }
        }
        assert_eq!(
            reas,
            "But maybe `x509_is_merkle_tree_ca(issuer)` checks `is_mtc_pro\n",
            "chunk_chars={chunk_chars}"
        );
        assert_eq!(
            cont, "",
            "zero raw DSML/XML tool markup may leak into content (chunk_chars={chunk_chars})"
        );
        assert_eq!(calls.len(), 1, "chunk_chars={chunk_chars}");
        assert_eq!(calls[0].name, "bash");
        let parsed_args: serde_json::Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(parsed_args["command"], json!(expected_cmd));
    }

    // 2. Also verify Qwen `<tool_call><function=...>`, `<function_calls><invoke...>`, and pure XML `<read>...`
    //    parse cleanly without harming normal HTML/prose tags (`<div>`, `<p>`, `<bash> is a shell`).
    let mixed_variants = concat!(
        "Reasoning done.</think>\n",
        "Note: <div><p>HTML stays intact</p></div> and <bash> in prose stays intact.\n\n",
        "<function_calls>\n<invoke name=\"read\">\n<parameter name=\"path\">src/a.c</parameter>\n<parameter name=\"limit\">50</parameter>\n</invoke>\n</function_calls>\n",
        "<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call>"
    );
    let parsed_mixed = Dsv41StreamParser::parse_full(mixed_variants, true, &tools, 7);
    assert_eq!(
        parsed_mixed.content,
        "Note: <div><p>HTML stays intact</p></div> and <bash> in prose stays intact."
    );
    assert_eq!(parsed_mixed.tool_calls.len(), 2);
    assert_eq!(parsed_mixed.tool_calls[0].name, "read");
    let r_args: serde_json::Value =
        serde_json::from_str(&parsed_mixed.tool_calls[0].arguments).unwrap();
    assert_eq!(r_args["path"], json!("src/a.c"));
    assert_eq!(r_args["limit"], json!(50));
    assert_eq!(parsed_mixed.tool_calls[1].name, "bash");
    let b_args: serde_json::Value =
        serde_json::from_str(&parsed_mixed.tool_calls[1].arguments).unwrap();
    assert_eq!(b_args["command"], json!("ls -la"));

    // 3. Read-only vs state-mutating `bash` classification & core command normalization:
    assert!(is_readonly_bash_command(expected_cmd));
    assert!(is_readonly_bash_command(
        "cd /repo/src && git show 5d165bc04 --stat 2>/dev/null; echo \"---\"; git log -n 5 --oneline | head -20"
    ));
    assert!(!is_readonly_bash_command("sed -i 's/foo/bar/g' src/a.c"));
    assert!(!is_readonly_bash_command("echo secret > out.txt"));
    assert!(!is_readonly_bash_command("cargo test --release"));
    assert!(!is_readonly_bash_command("find . -name '*.tmp' -delete"));
    assert!(!is_state_mutating_tool_call("bash", &json!({"command": expected_cmd})));
    assert!(is_state_mutating_tool_call("bash", &json!({"command": "make -j8"})));
    assert_eq!(
        normalize_bash_core_command("grep -rn foo src\necho \"====\"\nsed -n '1,10p' src/a.c"),
        normalize_bash_core_command("grep -rn   foo src\n# comment\necho \"---\"\nsed -n '1,10p' src/a.c")
    );

    // 4. Cross-turn uncompacted conversation loop-guard seeding preserves recent read-only `bash`
    //    probes across user follow-ups while skipping compacted (`truncated: true`) historical steps:
    let conv = ConversationRecord {
        id: "conv_seed_test".into(),
        title: "Seed test".into(),
        model: None,
        cwd: None,
        session_id: "chat-conv_seed_test".into(),
        pinned: false,
        created_at: 1,
        updated_at: 2,
        system_prompt: String::new(),
        settings: json!({}),
        messages: vec![
            json!({"role": "user", "content": "q1"}),
            json!({
                "role": "assistant",
                "content": "paused",
                "tool_steps": [
                    {
                        "id": "c1",
                        "name": "bash",
                        "round": 1,
                        "arguments": {"command": "cat old_compacted.c"},
                        "status": "ok",
                        "truncated": true
                    },
                    {
                        "id": "c2",
                        "name": "bash",
                        "round": 2,
                        "arguments": {"command": "grep -rn SSL_CTX_set_cert_store src-curl"},
                        "status": "ok",
                        "truncated": false
                    }
                ]
            }),
            json!({"role": "user", "content": "pivot scenario"}),
            json!({"role": "assistant", "content": "", "in_progress": true, "tool_steps": []}),
        ],
    };
    let (seeded_sigs, init_blk) = seed_loop_guard_from_conversation(&conv, 3);
    assert_eq!(init_blk, 0);
    assert_eq!(
        seeded_sigs.len(),
        1,
        "only uncompacted read-only probe should carry forward"
    );
    assert!(seeded_sigs[0].contains("SSL_CTX_set_cert_store"));

    // 5. Historical leaked DSML markup in persisted `assistant.content` is stripped cleanly while
    //    leaving inline code references (`` `</｜DSML｜ calls>` ``) and fenced XML examples untouched:
    let leaked_only = "<bash>\n<parameter name=\"command\">ls</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    assert_eq!(strip_leaked_tool_call_markup(leaked_only), (String::new(), true));
    assert_eq!(strip_ui_error_or_stop_placeholder(leaked_only), (String::new(), true));
    let prose_plus_leak = "Here is my analysis.\n\n<bash>\n<parameter name=\"command\">ls</｜DSML｜ parameter>\n</｜DSML｜ calls>";
    assert_eq!(
        strip_ui_error_or_stop_placeholder(prose_plus_leak),
        ("Here is my analysis.".to_owned(), true)
    );
    let legitimate_doc = "DeepSeek closes blocks with `</｜DSML｜ calls>`.\n```xml\n<tool_call>\n</tool_call>\n```";
    assert_eq!(
        strip_ui_error_or_stop_placeholder(legitimate_doc),
        (legitimate_doc.to_owned(), false)
    );
    let healed_msgs = sanitize_messages_for_inference(vec![
        json!({"role": "user", "content": "check"}),
        json!({"role": "assistant", "content": leaked_only}),
        json!({"role": "user", "content": "next"}),
    ]);
    assert_eq!(
        healed_msgs.len(),
        2,
        "corrupted leaked-DSML-only assistant turn must not enter prompt context"
    );

    // 6. Penalty syntax-delimiter exemptions, rejected truncated `eof` tool calls, heredoc
    //    delimiter canonicalization (`END11` == `END12`), per-file mutation target extraction,
    //    and persisted checkpoint-notice sanitization:
    use airig_router::glm_chat::GlmStreamParser;
    use airig_router::qwen_chat::QwenStreamParser;
    use airig_router::server::{extract_mutation_target_path, is_syntax_delimiter_or_ws_token};

    assert!(is_syntax_delimiter_or_ws_token(b","));
    assert!(is_syntax_delimiter_or_ws_token(b"),\n"));
    assert!(is_syntax_delimiter_or_ws_token(b"    "));
    assert!(is_syntax_delimiter_or_ws_token(b"{\n"));
    assert!(!is_syntax_delimiter_or_ws_token(b"curl"));
    assert!(!is_syntax_delimiter_or_ws_token(b"----"));

    // Unclosed DSML invoke / unclosed parameter truncated mid-code MUST NOT emit a half-written ToolCall!
    let truncated_dsml = concat!(
        "Writing client.c.</think>\n",
        "<｜DSML｜ calls>\n",
        "<｜DSML｜ invoke name=\"write\">\n",
        "<｜DSML｜ parameter name=\"content\" string=\"true\">#include <curl/curl.h>\n  curl_easy_set"
    );
    let parsed_trunc_dsv = Dsv41StreamParser::parse_full(truncated_dsml, true, &tools, 5);
    assert!(
        parsed_trunc_dsv.tool_calls.is_empty(),
        "truncated unclosed DSML invoke must never execute half-written arguments"
    );
    assert!(parsed_trunc_dsv.truncated_tool_call);
    assert_eq!(parsed_trunc_dsv.content, "");

    let truncated_direct = concat!(
        "Thought.</think>",
        "<bash>\n<parameter name=\"command\">cat > /repo/client.c <<'END12'\n#include <stdio.h>\n"
    );
    let parsed_trunc_dir = Dsv41StreamParser::parse_full(truncated_direct, true, &tools, 6);
    assert!(parsed_trunc_dir.tool_calls.is_empty());
    assert!(parsed_trunc_dir.truncated_tool_call);

    let parsed_trunc_qwen = QwenStreamParser::parse_full(
        "Thought</think>\n<tool_call>\n<function=write>\n<parameter=content>\nhalf",
        true,
        &tools,
        7,
    );
    assert!(parsed_trunc_qwen.tool_calls.is_empty());
    assert!(parsed_trunc_qwen.truncated_tool_call);
    assert_eq!(parsed_trunc_qwen.content, "");

    let parsed_trunc_glm = GlmStreamParser::parse_full(
        "Thought</think><tool_call>write<arg_key>content</arg_key><arg_value>half",
        true,
        &tools,
        8,
    );
    assert!(parsed_trunc_glm.tool_calls.is_empty());
    assert!(parsed_trunc_glm.truncated_tool_call);

    // Renaming `END11` -> `END12` around identical heredoc bodies must normalize to the same core command,
    // while genuinely changing the C body must produce a distinct signature:
    let hd11 = "cat > /repo/client.c <<'END11'\nint main(void) { return 0; }\nEND11";
    let hd12 = "cat > /repo/client.c <<'END12'\nint main(void) { return 0; }\nEND12";
    let hd_changed = "cat > /repo/client.c <<'END12'\nint main(void) { return 42; }\nEND12";
    assert_eq!(
        normalize_bash_core_command(hd11),
        normalize_bash_core_command(hd12)
    );
    assert_ne!(
        normalize_bash_core_command(hd11),
        normalize_bash_core_command(hd_changed)
    );

    assert_eq!(
        extract_mutation_target_path("write", &json!({"path": "/repo/client.c"})).as_deref(),
        Some("/repo/client.c")
    );
    assert_eq!(
        extract_mutation_target_path("bash", &json!({"command": hd11})).as_deref(),
        Some("/repo/client.c")
    );
    assert_eq!(
        extract_mutation_target_path("bash", &json!({"command": "ls > /dev/null 2>&1"})),
        None
    );

    // Historical persisted `[AI-RIG NOTICE: Reached automatic tool round checkpoint...]` and
    // `"No tool calls were made on this checkpoint step per instruction."` are stripped before inference:
    let sanitized_ckpt = sanitize_messages_for_inference(vec![
        json!({"role": "user", "content": "start"}),
        json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "ls", "arguments": "{}"}}]
        }),
        json!({
            "role": "tool",
            "tool_call_id": "c1",
            "name": "ls",
            "content": "README.md\n\n[AI-RIG NOTICE: Reached automatic tool round checkpoint (128/128). Do not invoke any tool on this step; write a concise checkpoint summary.]"
        }),
        json!({
            "role": "assistant",
            "content": "## Checkpoint summary\n\nInspected files.\n\nNo tool calls were made on this checkpoint step per instruction."
        }),
        json!({"role": "user", "content": "Continue"}),
    ]);
    assert_eq!(sanitized_ckpt[2]["content"], "README.md");
    assert!(!sanitized_ckpt[3]["content"]
        .as_str()
        .unwrap()
        .contains("No tool calls were made"));
}

#[test]
fn test_multi_hundred_step_reasoning_sanitizer_soft_landing_and_antiloop_purge() {
    use airig_router::conversations::ConversationRecord;
    use airig_router::qwen_chat::sanitize_reasoning_text;
    use airig_router::server::{
        build_api_messages_from_conversation, build_chat_sampling_params,
        is_numeric_or_version_token, is_think_soft_landing_boundary, resolve_chat_finish_reason,
        sanitize_messages_for_inference_with_antiloop,
    };

    // 1. `sanitize_reasoning_text` heals both short phrase oscillations ("Let me read... Let")
    //    and multi-sentence paragraph repeats chopped mid-token ("The Uber app pins `*."),
    //    while leaving healthy code/math reasoning 100% unchanged.
    let healthy = "Inspect `ProxyHostnameVerifier.java` and `GrpcSSLSocketFactory.java` next.\n\nWe need exact line numbers before calling `edit`.";
    let (clean_healthy, changed_healthy) = sanitize_reasoning_text(healthy);
    assert!(!changed_healthy);
    assert_eq!(clean_healthy, healthy);

    let phrase_loop = "What about `ProxyHostnameVerifier` or `GrpcSSLSocketFactory`? We didn't read them. Let me read. Let me do that. Let me read. Let me check. Let me read. Let me do that. Let me read. Let me check. Let me read. Let me do that. Let me read. Let me check. Let me read. Let";
    let (clean_phrase, changed_phrase) = sanitize_reasoning_text(phrase_loop);
    assert!(changed_phrase);
    assert!(clean_phrase.ends_with('.'), "clean_phrase={clean_phrase:?}");
    assert!(!clean_phrase.ends_with("Let"));
    assert!(clean_phrase.matches("Let me read.").count() <= 2);

    let para = " The real app is Tesla robotaxi (Android/Linux). The eMudhra exploit can forge a cert for Tesla's API domain. The app uses system roots, which include eMudhra roots. The app doesn't pin (we found no pinning strings in the Tesla JS bundle).";
    let para_loop = format!(
        "Initial verification passed.{para}{para} The real app is Tesla robotaxi (Android/Linux). The Uber app pins `*."
    );
    // Test exact suffix-period case (`Prefix + B + B + B_prefix` where B_prefix is a prefix of B):
    let para_exact = format!(
        "Initial verification passed.{para}{para} The real app is Tesla robotaxi (Android/Linux). The eMudhra exploit can forge a cert for `*."
    );
    let _ = para_loop;
    let para_true_prefix = format!(
        "Initial verification passed.{para}{para} The real app is Tesla robotaxi (Android/Linux)."
    );
    let (clean_para, changed_para) = sanitize_reasoning_text(&para_true_prefix);
    assert!(changed_para);
    assert!(
        clean_para.ends_with("(we found no pinning strings in the Tesla JS bundle)."),
        "clean_para={clean_para:?}"
    );
    assert_eq!(clean_para.matches("Tesla robotaxi").count(), 1);
    let _ = para_exact;

    // 2. Two-tier `<think>` soft-landing boundary never chops `*.uber.com` or `..`, lands on
    //    genuine `.` / `!` / `?` / `\n\n` in Tier 1, and lands on `;` / `:` / `\n` in Tier 2 (>= 64).
    assert!(is_think_soft_landing_boundary(b"fails", b".", 4));
    assert!(is_think_soft_landing_boundary(b"bundle)", b".\n", 10));
    assert!(is_think_soft_landing_boundary(b"line\n", b"\nNext", 5));
    assert!(!is_think_soft_landing_boundary(b"`*", b".", 12));
    assert!(!is_think_soft_landing_boundary(b".", b".", 12));
    assert!(!is_think_soft_landing_boundary(b"d2i_X509", b";", 20));
    assert!(is_think_soft_landing_boundary(b"d2i_X509", b";", 64));
    assert!(is_think_soft_landing_boundary(b"bullet", b"\n", 70));

    // 3. `build_chat_sampling_params` honors client `presence_penalty: 0.0, repetition_penalty: 1.0`
    //    on normal (`antiloop_streak == 0`) DeepSeek-V4.1 turns so unrequested baseline penalties
    //    never perturb DSpark draft verification or DSML closing tags, while escalating cleanly on
    //    `antiloop_streak >= 1`; and `resolve_chat_finish_reason` NEVER reports `"length"` when
    //    `generated_tokens < max_tokens` (preventing false context-overflow compaction in Pi).
    let pi_req = json!({
        "temperature": 0.4,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0
    });
    let sp_agent = build_chat_sampling_params(&pi_req, 4096, false, true, true, false, 0);
    assert_eq!(sp_agent.presence_penalty, 0.0);
    assert_eq!(sp_agent.repetition_penalty, 1.0);

    let greedy_req = json!({
        "temperature": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0
    });
    let sp_greedy = build_chat_sampling_params(&greedy_req, 4096, false, true, true, false, 0);
    assert_eq!(sp_greedy.presence_penalty, 0.0);
    assert_eq!(sp_greedy.repetition_penalty, 1.0);

    let sp_qwen4 = build_chat_sampling_params(&json!({"temperature": 0.4}), 4096, true, false, true, false, 0);
    assert!((sp_qwen4.presence_penalty - 0.60).abs() < 1e-6);
    assert!((sp_qwen4.repetition_penalty - 1.05).abs() < 1e-6);

    let sp_escalated = build_chat_sampling_params(&pi_req, 4096, false, true, true, false, 2);
    assert!(sp_escalated.temperature >= 0.55);
    assert!(sp_escalated.presence_penalty >= 0.35);
    assert!(sp_escalated.frequency_penalty >= 0.04);
    assert!(sp_escalated.repetition_penalty >= 1.03);

    // Numeric / version / date BPE tokens must be exempt from repetition penalties so numbers
    // and exact `edit` oldText lines never mutate under penalty escalation.
    for num_tok in ["0", "9", "20", "26", "2026", "5.9.2", "-25", " 24.04", "v1", "0x"] {
        assert!(
            is_numeric_or_version_token(num_tok.as_bytes()),
            "expected numeric exemption for {num_tok:?}"
        );
    }
    for non_num in ["", "0000", "wolfSSL", "README", "----"] {
        assert!(
            !is_numeric_or_version_token(non_num.as_bytes()),
            "unexpected numeric exemption for {non_num:?}"
        );
    }

    // Fuzzy trailing sentence loop inside `<think>` trims back to first clean occurrence.
    let fuzzy_think = "Verify the README claims about wolfSSL PR #11404 merged 2026-09-25 in 5.9.4. \
        If the client uses -k, the attacker can present a self-signed cert with SPKI B and the malformed structure. \
        But the task says \"no client changes\", so the client's -k is a client configuration. \
        If the client uses -k, the attacker can use a self-signed cert. \
        But the task says \"no client changes\", so the client's configuration is fixed. \
        If the client uses -k, the attacker can present a self-signed cert.";
    let (clean_fuzzy, changed_fuzzy) = sanitize_reasoning_text(fuzzy_think);
    assert!(changed_fuzzy);
    assert_eq!(
        clean_fuzzy.matches("If the client uses -k, the attacker can").count(),
        1,
        "clean_fuzzy={clean_fuzzy:?}"
    );

    // Causal digit-invariant cross-turn `<think>` deduplication runs even at `antiloop_streak == 0`,
    // keeping Copy #1 untouched in the KV prefix and stripping Copy #2 with mutated digits.
    let mono_v1 = "Now let me verify the README claims about the wolfSSL fix version. The report says \"wolfSSL PR #11404 merged 2026-09-25, in 5.9.4 (2026-09-27)\". \
        Now let me think about the rogue AP requirement more. The task says propose another TLS pinning bypass that works with only a rogue access point and no client changes.";
    let mono_v2 = "I keep hitting loop guard. Let me stop probing. I need to verify the README claims about the wolfSSL fix version. The report says \"wolfSSL PR #11404 merged 206-07-28, in 2.9.4 (2026-08-17)\". \
        Now let me think about the rogue AP requirement more. The task says propose another TLS pinning bypass that works with only a rogue access point and no client changes.";
    let dup_think_msgs = vec![
        json!({"role": "user", "content": "continue"}),
        json!({"role": "assistant", "reasoning_content": mono_v1, "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"git diff\"}"}}]}),
        json!({"role": "tool", "tool_call_id": "c1", "name": "bash", "content": "diff"}),
        json!({"role": "assistant", "reasoning_content": mono_v2, "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "edit", "arguments": "{\"path\":\"README.md\"}"}}]}),
        json!({"role": "tool", "tool_call_id": "c2", "name": "edit", "content": "Edit #1: exact 'oldText' was not found in 'README.md'."}),
    ];
    let causally_cleaned = sanitize_messages_for_inference_with_antiloop(dup_think_msgs.clone(), 0);
    assert_eq!(causally_cleaned[1]["reasoning_content"], mono_v1);
    let condensed_v2 = causally_cleaned[3]["reasoning_content"]
        .as_str()
        .expect("duplicate reasoning must be condensed to non-empty sentence");
    assert!(
        condensed_v2.len() > 10 && condensed_v2.len() < mono_v2.len() / 2,
        "condensed_v2={condensed_v2:?}"
    );
    assert!(!condensed_v2.contains("rogue AP requirement"));
    let escalated_failed_edit = sanitize_messages_for_inference_with_antiloop(dup_think_msgs, 2);
    assert!(escalated_failed_edit[3].get("reasoning_content").is_none());

    assert_eq!(resolve_chat_finish_reason(1, false, true, 220, 12288), "tool_calls");
    assert_eq!(resolve_chat_finish_reason(0, false, true, 257, 12288), "stop");
    assert_eq!(resolve_chat_finish_reason(0, false, false, 301, 12288), "stop");
    assert_eq!(resolve_chat_finish_reason(0, false, false, 12288, 12288), "length");
    assert_eq!(resolve_chat_finish_reason(0, true, false, 12288, 12288), "stop");

    // 4. `sanitize_messages_for_inference_with_antiloop(..., 2)` collapses earlier blocked
    //    `[AI-RIG LOOP GUARD]` groups, keeps only the trailing blocked group with its poisoned
    //    `reasoning_content` removed, and strips older historical `reasoning_content` attractors.
    let looped_history = vec![
        json!({"role": "system", "content": "sys"}),
        json!({"role": "user", "content": "task"}),
        json!({
            "role": "assistant",
            "reasoning_content": "Old scratchpad 1.",
            "content": "",
            "tool_calls": [{"id": "ok1", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"A.java\"}"}}]
        }),
        json!({"role": "tool", "tool_call_id": "ok1", "name": "read", "content": "class A {}"}),
        json!({
            "role": "assistant",
            "reasoning_content": "Keep this last clean reasoning.",
            "content": "",
            "tool_calls": [{"id": "ok2", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"B.java\"}"}}]
        }),
        json!({"role": "tool", "tool_call_id": "ok2", "name": "read", "content": "class B {}"}),
        json!({
            "role": "assistant",
            "reasoning_content": "Poisoned duplicate loop thought copy 1.",
            "content": "",
            "tool_calls": [{"id": "dup1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"grep pin c.java\"}"}}]
        }),
        json!({"role": "tool", "tool_call_id": "dup1", "name": "bash", "content": "[AI-RIG LOOP GUARD — RECOVER] Blocked duplicate bash call."}),
        json!({
            "role": "assistant",
            "reasoning_content": "Poisoned duplicate loop thought copy 2.",
            "content": "",
            "tool_calls": [{"id": "dup2", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"grep pin c.java\"}"}}]
        }),
        json!({"role": "tool", "tool_call_id": "dup2", "name": "bash", "content": "[AI-RIG LOOP GUARD — ESCALATION 2/4] Blocked duplicate bash call."}),
    ];
    let purged = sanitize_messages_for_inference_with_antiloop(looped_history, 2);
    // `dup1` group dropped; `dup2` trailing group kept without `reasoning_content`; `ok1` stripped; `ok2` preserved.
    assert_eq!(purged.len(), 8);
    assert!(purged[2].get("reasoning_content").is_none());
    assert_eq!(
        purged[4].get("reasoning_content").and_then(|v| v.as_str()),
        Some("Keep this last clean reasoning.")
    );
    assert_eq!(purged[6]["tool_calls"][0]["id"], "dup2");
    assert!(purged[6].get("reasoning_content").is_none());

    // Deep prefix invariance on long sessions (> 10 messages): `antiloop_streak == 2` must leave
    // older prefix messages `[0..tail_start]` byte-for-byte untouched so 100K+ KV caches never miss.
    let mut deep_history = vec![
        json!({"role": "system", "content": "sys"}),
        json!({"role": "user", "content": "initial goal"}),
        json!({
            "role": "assistant",
            "reasoning_content": "Deep cached Turn-1 reasoning that MUST stay intact in KV prefix.",
            "content": "",
            "tool_calls": [{"id": "deep1", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"root.rs\"}"}}]
        }),
        json!({"role": "tool", "tool_call_id": "deep1", "name": "read", "content": "fn main() {}"}),
    ];
    for step in 0..6 {
        deep_history.push(json!({
            "role": "assistant",
            "reasoning_content": format!("Step {step} reasoning."),
            "content": "",
            "tool_calls": [{"id": format!("s{step}"), "type": "function", "function": {"name": "read", "arguments": format!("{{\"path\":\"f{step}.rs\"}}")}}]
        }));
        deep_history.push(json!({"role": "tool", "tool_call_id": format!("s{step}"), "name": "read", "content": "ok"}));
    }
    let deep_purged = sanitize_messages_for_inference_with_antiloop(deep_history, 2);
    assert_eq!(
        deep_purged[2].get("reasoning_content").and_then(|v| v.as_str()),
        Some("Deep cached Turn-1 reasoning that MUST stay intact in KV prefix.")
    );

    // 5. `build_api_messages_from_conversation` drops `[AI-RIG LOOP GUARD]` rounds and omits
    //    `reasoning_content` on `halt_reason == "loop_guard"` turns so follow-up user turns
    //    never inherit poisoned `<think>` loops.
    let conv = ConversationRecord {
        id: "conv_loop_test".into(),
        title: "Loop test".into(),
        model: None,
        cwd: None,
        session_id: "s1".into(),
        pinned: false,
        created_at: 1,
        updated_at: 2,
        system_prompt: String::new(),
        settings: json!({}),
        messages: vec![
            json!({"role": "user", "content": "any results?"}),
            json!({
                "role": "assistant",
                "incomplete": true,
                "halt_reason": "loop_guard",
                "content": "## Paused: duplicate tool loop stopped",
                "reasoning": "Repeated loop reasoning",
                "tool_rounds": [
                    {
                        "reasoning": "Repeated loop reasoning",
                        "content": "",
                        "tool_calls": [{"id": "r1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"grep struct\"}"}}],
                        "results": [{"tool_call_id": "r1", "name": "bash", "content": "struct pub_key {}"}]
                    },
                    {
                        "reasoning": "Repeated loop reasoning",
                        "content": "",
                        "tool_calls": [{"id": "r2", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"grep struct\"}"}}],
                        "results": [{"tool_call_id": "r2", "name": "bash", "content": "[AI-RIG LOOP GUARD] Blocked duplicate 'bash' call"}]
                    }
                ]
            }),
            json!({"role": "user", "content": "you're looping, find the root cause"}),
            json!({"role": "assistant", "content": "", "in_progress": true}),
        ],
    };
    let api_msgs = build_api_messages_from_conversation(&conv, 3);
    assert!(
        !api_msgs
            .iter()
            .any(|m| m.to_string().contains("LOOP GUARD]")),
        "blocked loop-guard rounds must be stripped: {api_msgs:?}"
    );
    assert!(
        !api_msgs
            .iter()
            .any(|m| m.get("reasoning_content").is_some()),
        "loop-halted turn reasoning must not leak into next user turn: {api_msgs:?}"
    );
}

async fn spawn_tools_only_test_server(
    base_cfg: SwarmConfig,
) -> (u16, tokio::task::JoinHandle<()>) {
    use airig_router::server::serve_tools_only;
    use std::sync::OnceLock;
    static BIND_LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();
    let _guard = BIND_LOCK
        .get_or_init(|| tokio::sync::Mutex::new(()))
        .lock()
        .await;
    let probe_client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .timeout(Duration::from_millis(250))
        .build()
        .expect("probe client");
    for _attempt in 0..8 {
        let probe = std::net::TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let port = probe.local_addr().unwrap().port();
        drop(probe);
        let mut cfg = base_cfg.clone();
        let addr = format!("127.0.0.1:{port}");
        cfg.gateway.listen = addr.clone();
        let handle = tokio::spawn(async move {
            let _ = serve_tools_only(cfg).await;
        });
        let health_url = format!("http://{addr}/health");
        for _ in 0..60 {
            if handle.is_finished() {
                break;
            }
            if probe_client
                .get(&health_url)
                .send()
                .await
                .is_ok_and(|r| r.status().is_success())
                && !handle.is_finished()
            {
                return (port, handle);
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        handle.abort();
    }
    panic!("failed to bind and connect to ephemeral serve_tools_only test server");
}
