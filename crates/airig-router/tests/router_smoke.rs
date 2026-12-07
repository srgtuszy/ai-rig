use airig_router::glm_chat::{
    GlmPromptOptions, GlmStreamParser, extract_glm_options, format_glm5_fork_delta,
    format_glm5_prompt,
};
use airig_router::qwen_chat::{
    ParsedDelta, QwenStreamParser, extract_qwen_options, extract_qwen_options_for_model,
    format_qwen4_fork_delta, format_qwen4_prompt, format_qwen38_prompt, is_rich_openai_request,
};
use airig_router::{ColabCircuitBreaker, SwarmConfig};
use serde_json::json;

#[test]
fn test_nodes_toml_and_colab_circuit_breaker() {
    let cfg = SwarmConfig::load_toml(concat!(env!("CARGO_MANIFEST_DIR"), "/../../config/nodes.toml"))
        .expect("parse config/nodes.toml");
    assert_eq!(cfg.gateway.listen, "127.0.0.1:8091");
    assert_eq!(cfg.gateway.max_concurrent_prefill, 1);
    assert_eq!(
        cfg.gateway.default_model,
        "qwen4-35b-a3b-abliterated-q5_k_xl"
    );
    assert_eq!(cfg.models.len(), 3);
    let q4 = cfg
        .find_local_model("qwen4-35b-a3b")
        .expect("resolve qwen4 alias");
    assert_eq!(q4.id, "qwen4-35b-a3b-abliterated-q5_k_xl");
    assert_eq!(q4.shards.len(), 2);
    assert!(q4.mtp_path.is_none());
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
